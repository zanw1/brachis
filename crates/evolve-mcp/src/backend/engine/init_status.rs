//! Run initialization, status queries, archive search, insight recording,
//! Fork-and-Flush handoff briefs, and `evolve://` resource reads.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use chrono::Utc;
use evolve_core::config::{EvolutionConfig, SandboxMode};
use evolve_core::governor::EngineHandle;
use evolve_core::model::*;
use evolve_core::storage::sqlite::{CandidateAcceptanceFilter, CandidateQuery};
use serde_json::Value;
use uuid::Uuid;

use super::{
    AttachedRunMeta, EngineMcpBackend, PreEvalCommit, ProposalDraft, read_workspace_files,
};
use crate::backend::{BackendError, compute_multifile_diff, fitness_score, is_builtin_feature_dim};
use crate::resources::{
    EVALUATOR_CONTRACT_MARKDOWN, ResourceTarget, parse_resource_uri, slice_lines,
};
use crate::types::*;

impl EngineMcpBackend {
    pub(super) async fn run_init_impl(
        &self,
        params: RunInitParams,
    ) -> Result<RunInitOutput, BackendError> {
        Self::reject_ser(&params)?;
        let ws = PathBuf::from(&params.workspace_dir);
        let mut cfg = EvolutionConfig {
            workspace_dir: ws.clone(),
            state_dir: self.state_dir.clone(),
            run_name: params.run_name.clone(),
            language: params.language.clone(),
            ..Default::default()
        };
        if let Some(p) = params.preset {
            cfg.apply_preset(p.into_preset());
        }
        let seed_paths: Vec<String> = if !params.candidate_paths.is_empty() {
            params
                .candidate_paths
                .iter()
                .map(|p| sanitize_relative_path(p).map_err(BackendError::InvalidInput))
                .collect::<Result<_, _>>()?
        } else if let Some(ref rel) = params.initial_program_path {
            vec![sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?]
        } else {
            Vec::new()
        };
        if let Some(first) = seed_paths.first() {
            cfg.initial_program = Some(PathBuf::from(first));
        }
        if !seed_paths.is_empty() {
            cfg.candidate_paths = seed_paths.iter().map(PathBuf::from).collect();
        }
        if let Some(ref eval_p) = params.evaluator_path {
            let p = PathBuf::from(eval_p);
            cfg.evaluator_file = Some(if !p.is_absolute() && ws.join(&p).exists() {
                ws.join(p)
            } else {
                p
            });
        }
        if !params.feature_dimensions.is_empty() {
            cfg.database.feature_dimensions = params.feature_dimensions.clone();
        }
        if let Some(n) = params.num_islands {
            cfg.database.num_islands = n.max(1);
        }
        if let Some(m) = params.max_iterations {
            cfg.max_iterations = m.max(1);
        }
        if let Some(ps) = params.parent_strategy {
            cfg.database.parent_strategy = Some(ps);
        }
        if !params.lexicase_cases.is_empty() {
            cfg.database.lexicase_cases = params.lexicase_cases;
        }
        cfg.prompt.max_code_length = params
            .max_code_length
            .unwrap_or(DEFAULT_MCP_MAX_CODE_LENGTH);
        cfg.evaluator.sandbox_mode = params
            .sandbox_mode
            .map(SandboxModeArg::into_core)
            .unwrap_or(SandboxMode::Local);
        if let Some(img) = params.docker_image {
            cfg.evaluator.docker_image = Some(img);
        }
        if let Some(plat) = params.docker_platform {
            cfg.evaluator.docker_platform = Some(plat);
        }
        if !params.docker_extra_mounts.is_empty() {
            cfg.evaluator.docker_extra_mounts = params.docker_extra_mounts;
        }
        if !params.docker_env.is_empty() {
            cfg.evaluator.docker_env = params.docker_env;
        }
        if !params.allow_unix_sockets.is_empty() {
            cfg.evaluator.allow_unix_sockets = params
                .allow_unix_sockets
                .into_iter()
                .map(PathBuf::from)
                .collect();
        }
        if let Some(t) = params.timeout_secs {
            cfg.evaluator.timeout_secs = t.max(1);
        }
        if let Some(r) = params.max_retries {
            cfg.evaluator.max_retries = r;
        }
        cfg.evaluator.exclusive_benchmark = params.exclusive_benchmark.unwrap_or(true);
        if let Some(py) = params.python_bin {
            cfg.evaluator.python_bin = Some(py);
        }
        if let Some(w) = params.branch_width {
            cfg.dream.branch_width = w.max(1);
        }
        if let Some(r) = params.refine_steps {
            cfg.dream.refine_steps = r;
        }
        if let Some(bm) = params.baseline_mode {
            cfg.dream.baseline_mode = bm.into_core();
        }
        if let Some(use_shared) = params.use_shared_trace_pool {
            cfg.dream.use_shared_trace_pool = use_shared;
        }
        if let Some(pool_dir) = params.shared_trace_pool_dir {
            if params.use_shared_trace_pool.is_none() {
                cfg.dream.use_shared_trace_pool = true;
            }
            cfg.dream.shared_trace_pool_dir = Some(PathBuf::from(pool_dir));
        }

        let (dims, preset, sandbox_mode_str) = (
            cfg.database.feature_dimensions.clone(),
            cfg.preset.to_string(),
            cfg.evaluator.sandbox_mode.as_str().to_owned(),
        );
        let has_evaluator_path = cfg.evaluator_file.is_some();
        let handle = EngineHandle::init_run(cfg.clone()).await?;
        if let Some(cadence) = params.pivot_cadence {
            handle.set_pivot_cadence(cadence).await;
        }
        // Attach evaluator FIRST before any seed auto-evaluation runs.
        if let Some(ref eval) = self.default_evaluator {
            handle.set_evaluator(Arc::clone(eval)).await;
        }
        let run_id = handle.run_id().as_str().to_owned();
        let should_eval_seed = params
            .evaluate_seed
            .unwrap_or(has_evaluator_path && params.seed_metrics.is_none());
        let mut seed_evaluated = false;

        let seed_id = if !seed_paths.is_empty() {
            let files = read_workspace_files(&ws, &seed_paths)?;
            let ep = seed_paths[0].clone();
            let entry_code = files.get(&ep).cloned().unwrap_or_default();
            let candidate_files = if seed_paths.len() > 1 || !params.candidate_paths.is_empty() {
                files
            } else {
                BTreeMap::new()
            };
            let desc = if seed_paths.len() > 1 {
                format!("seed from {} files ({ep})", seed_paths.len())
            } else {
                format!("seed from {ep}")
            };
            let prop = Self::make_proposal(ProposalDraft {
                parent_id: None,
                secondary_parent_ids: Vec::new(),
                island: 0,
                op: VariationOpKind::Seed,
                code: entry_code,
                desc: desc.clone(),
                candidate_files,
                entrypoint_path: Some(ep),
                paradigm: None,
                search_mode: None,
                ticket_id: None,
                branch_index: None,
                mcts_node_id: None,
                tpe_trial_id: None,
                require_structural_change: false,
                thought: None,
                metadata: BTreeMap::new(),
            });
            if should_eval_seed {
                let res = handle
                    .evaluate_and_commit_with_tier(prop, None, Some(EvalTier::Full))
                    .await?;
                seed_evaluated = true;
                Some(res.candidate_id.to_string())
            } else {
                let metrics = params.seed_metrics.unwrap_or_default();
                let missing_custom_dim = dims
                    .iter()
                    .any(|d| !is_builtin_feature_dim(d) && !metrics.contains_key(d));
                let score = (!metrics.is_empty()).then(|| fitness_score(&metrics, &dims));
                let status = if missing_custom_dim {
                    EvalStatus::Pending
                } else {
                    EvalStatus::Passed
                };
                Some(
                    Self::commit_pre_eval(
                        &handle,
                        PreEvalCommit {
                            proposal: prop,
                            status,
                            score,
                            metrics,
                            artifacts: BTreeMap::new(),
                            trace: desc,
                        },
                    )
                    .await?
                    .candidate_id
                    .to_string(),
                )
            }
        } else {
            None
        };

        let num_islands = handle.island_count().await;
        let name = params.run_name.unwrap_or_else(|| run_id.clone());
        self.attach_with_config(
            handle,
            AttachedRunMeta {
                workspace_dir: ws,
                output_dir: self.state_dir.join("runs").join(&run_id),
                feature_dimensions: dims.clone(),
                num_islands,
                name,
            },
            cfg,
            false,
        )
        .await;
        Ok(RunInitOutput {
            summary_uri: format!("evolve://runs/{run_id}/summary"),
            run_id,
            preset,
            sandbox_mode: sandbox_mode_str,
            num_islands,
            feature_dimensions: dims,
            seed_id,
            seed_evaluated,
            workspace_modified: false,
            binary_stale_warning: crate::server::check_binary_staleness(),
        })
    }

    pub(super) async fn record_insight_impl(
        &self,
        params: RecordInsightParams,
    ) -> Result<RecordInsightOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let has_insight = params
            .summary
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || !params.recommendations.is_empty()
            || !params.avoid_patterns.is_empty()
            || !params.promising_patterns.is_empty()
            || !params.short_term_notes.is_empty()
            || !params.long_term_notes.is_empty();
        let paradigm_name = params
            .paradigm
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if !has_insight && paradigm_name.is_none() {
            return Err(BackendError::InvalidInput(
                "evolve_record_insight requires insight fields (summary/patterns/notes) or paradigm"
                    .to_owned(),
            ));
        }

        if has_insight {
            let iter = run.handle.status().await?.iteration;
            let summary = params
                .summary
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "updated meta-scratchpad".to_owned());
            run.handle
                .record_insight(InsightSnapshot {
                    iteration: iter,
                    summary,
                    recommendations: params.recommendations,
                    avoid_patterns: params.avoid_patterns,
                    promising_patterns: params.promising_patterns,
                    short_term_notes: params.short_term_notes,
                    long_term_notes: params.long_term_notes,
                    updated_at: Utc::now(),
                })
                .await?;
        }

        let (paradigm_attempt_id, paradigm_status) = if let Some(pname) = paradigm_name {
            let status_arg = params.status.unwrap_or(ParadigmStatusArg::Proposed);
            let id = format!("par_{}", Uuid::now_v7().simple());
            let hypothesis = params
                .hypothesis
                .or(params.summary)
                .unwrap_or_else(|| pname.to_owned());
            run.handle
                .record_paradigm_attempt(ParadigmAttempt {
                    id: id.clone(),
                    run_id: params.run_id.clone(),
                    paradigm: pname.to_owned(),
                    search_mode: params.search_mode.map(SearchModeArg::into_core),
                    hypothesis,
                    candidate_id: params.candidate_id,
                    status: status_arg.into_core(),
                    baseline_score: params.baseline_score,
                    achieved_score: params.achieved_score,
                    bottleneck_delta: params.bottleneck_delta,
                    failure_reason: params.failure_reason,
                    evidence_summary: params.evidence_summary,
                    created_at: Utc::now(),
                })
                .await?;
            (Some(id), Some(status_arg))
        } else {
            (None, None)
        };

        let dead_end_count = run.handle.list_dead_ends(20).await.map_or(0, |v| v.len());
        Ok(RecordInsightOutput {
            summary_uri: format!("evolve://runs/{}/summary", params.run_id),
            run_id: params.run_id,
            insight_recorded: has_insight,
            paradigm_attempt_id,
            paradigm_status,
            dead_end_count,
        })
    }

    pub(super) async fn status_impl(
        &self,
        params: StatusParams,
    ) -> Result<StatusOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let p = run.handle.status().await?;
        let run_id = p.run_id.as_str().to_owned();
        let best = match p.best_candidate_id {
            Some(bid) => run
                .handle
                .inspect_program(bid)
                .await?
                .map(|prog| Self::program_meta(&run_id, &prog, &run.feature_dimensions)),
            None => None,
        };
        let num_programs = Self::stored_count(&run.handle, p.total_evaluations).await;
        Ok(StatusOutput {
            session_id: run_id.clone(),
            summary_uri: format!("evolve://runs/{run_id}/summary"),
            run_id,
            name: run.name,
            iteration: p.iteration,
            num_programs,
            current_island: 0,
            island_generations: p.islands.iter().map(|i| i.generation).collect(),
            island_sizes: p.islands.iter().map(|i| i.size).collect(),
            feature_dimensions: run.feature_dimensions,
            accepted_count: p.accepted_count,
            rejected_count: p.rejected_count,
            stagnation_steps: p.stagnation_steps,
            best_score: p.best_score,
            best,
            binary_stale_warning: crate::server::check_binary_staleness(),
        })
    }

    pub(super) async fn search_archive_impl(
        &self,
        params: SearchArchiveParams,
    ) -> Result<SearchArchiveOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let limit = params.limit.clamp(1, 20);
        let status = params
            .status
            .as_deref()
            .map(|raw| match raw.to_ascii_lowercase().as_str() {
                "pending" => Ok(EvalStatus::Pending),
                "passed" => Ok(EvalStatus::Passed),
                "failed" => Ok(EvalStatus::Failed),
                "timed_out" | "timedout" => Ok(EvalStatus::TimedOut),
                "rejected" => Ok(EvalStatus::Rejected),
                "skipped" => Ok(EvalStatus::Skipped),
                "error" => Ok(EvalStatus::Error),
                other => Err(BackendError::InvalidInput(format!(
                    "unknown status filter {other:?}"
                ))),
            })
            .transpose()?;
        let acceptance = match params.accepted_only {
            Some(true) => CandidateAcceptanceFilter::AcceptedOnly,
            Some(false) => CandidateAcceptanceFilter::All,
            None => match status {
                Some(EvalStatus::Passed) => CandidateAcceptanceFilter::AcceptedOnly,
                _ => CandidateAcceptanceFilter::All,
            },
        };
        let rows = run
            .handle
            .search_archive(CandidateQuery {
                island_id: params.island_id.map(IslandId::new),
                status,
                acceptance,
                min_score: params.min_score,
                variation_op: None,
                text_contains: params.text_contains,
                limit: limit + 1,
                offset: params.offset,
                ..Default::default()
            })
            .await?;
        let has_more = rows.len() > limit;
        let items: Vec<ProgramMeta> = rows
            .into_iter()
            .take(limit)
            .map(|p| Self::program_meta(&params.run_id, &p, &run.feature_dimensions))
            .collect();
        Ok(SearchArchiveOutput {
            total: params.offset + items.len() + usize::from(has_more),
            next_offset: has_more.then_some(params.offset + items.len()),
            run_id: params.run_id,
            offset: params.offset,
            limit,
            items,
        })
    }

    pub(super) async fn handoff_brief_impl(
        &self,
        params: HandoffBriefParams,
    ) -> Result<HandoffBriefOutput, BackendError> {
        let raw = self
            .get_run(&params.run_id)
            .await?
            .handle
            .handoff_brief()
            .await?;
        let (brief, _) = truncate_utf8_bytes(&raw, MAX_HANDOFF_BRIEF_BYTES);
        Ok(HandoffBriefOutput {
            byte_len: brief.len(),
            summary_uri: format!("evolve://runs/{}/summary", params.run_id),
            run_id: params.run_id,
            brief,
        })
    }

    pub(super) async fn read_resource_impl(
        &self,
        uri: &str,
    ) -> Result<(String, String), BackendError> {
        let target = parse_resource_uri(uri).map_err(BackendError::InvalidInput)?;
        if matches!(target, ResourceTarget::DocsEvaluatorContract) {
            return Ok((
                "text/markdown".to_owned(),
                EVALUATOR_CONTRACT_MARKDOWN.to_owned(),
            ));
        }
        let run_id = target
            .run_id()
            .ok_or_else(|| BackendError::InvalidInput(format!("missing run_id in {uri:?}")))?;
        let handle = self.get_run(run_id).await?.handle;
        let load = |pid: &str| {
            let (h, pid) = (handle.clone(), pid.to_owned());
            async move {
                h.inspect_program(Self::parse_cid(&pid)?)
                    .await?
                    .ok_or_else(|| BackendError::NotFound(format!("program {pid:?} not found")))
            }
        };
        let to_json = |v: &Value| {
            serde_json::to_string_pretty(v).map_err(|e| BackendError::Internal(e.to_string()))
        };
        match target {
            ResourceTarget::DocsEvaluatorContract => unreachable!("handled above"),
            ResourceTarget::Summary { .. } => Ok((
                "application/json".to_owned(),
                serde_json::to_string_pretty(&handle.status().await?)
                    .map_err(|e| BackendError::Internal(e.to_string()))?,
            )),
            ResourceTarget::ProgramSource {
                program_id, lines, ..
            } => Ok((
                "text/plain".to_owned(),
                slice_lines(&load(&program_id).await?.code, lines),
            )),
            ResourceTarget::ProgramDiff { program_id, .. } => {
                let cand = load(&program_id).await?;
                if !cand.candidate_files.is_empty() {
                    let parent = match cand.parent_id {
                        Some(pid) => handle.inspect_program(pid).await?,
                        None => None,
                    };
                    let (udiff, _, _) =
                        compute_multifile_diff(parent.as_ref(), &cand.candidate_files, &cand.code);
                    Ok(("text/x-diff".to_owned(), udiff))
                } else {
                    Ok((
                        "text/x-diff".to_owned(),
                        handle.get_diff(cand.id, None).await?.unified_diff,
                    ))
                }
            }
            ResourceTarget::ProgramProfile { program_id, .. } => Ok((
                "application/json".to_owned(),
                to_json(&serde_json::json!({
                    "hotspots": Self::extract_hotspots(&load(&program_id).await?)
                }))?,
            )),
            ResourceTarget::ProgramLog { program_id, .. } => {
                let prog = load(&program_id).await?;
                let text = prog.eval_report.map_or_else(String::new, |r| {
                    let scalars = serde_json::to_string_pretty(&r.measurements.scalar_scores)
                        .unwrap_or_else(|_| "{}".to_owned());
                    let phases = serde_json::to_string_pretty(&r.measurements.phase_breakdown_ms)
                        .unwrap_or_else(|_| "{}".to_owned());
                    let artifacts = serde_json::to_string_pretty(&r.evidence.artifacts)
                        .unwrap_or_else(|_| "{}".to_owned());
                    let raw = r
                        .evidence
                        .raw_json
                        .as_ref()
                        .map(|v| {
                            serde_json::to_string_pretty(v).unwrap_or_else(|_| "null".to_owned())
                        })
                        .unwrap_or_else(|| "null".to_owned());
                    format!(
                        "=== STDOUT ===\n{}\n=== STDERR ===\n{}\n=== ERROR ===\n{}\n=== SCALAR_SCORES ===\n{scalars}\n=== PHASE_BREAKDOWN_MS ===\n{phases}\n=== ARTIFACTS ===\n{artifacts}\n=== RAW_JSON ===\n{raw}\n",
                        r.evidence.stdout,
                        r.evidence.stderr,
                        r.error_message.unwrap_or_default(),
                    )
                });
                Ok(("text/plain".to_owned(), text))
            }
            ResourceTarget::ProgramArtifacts { program_id, .. } => {
                let prog = load(&program_id).await?;
                let payload = match prog.eval_report {
                    Some(r) => serde_json::json!({
                        "artifacts": r.evidence.artifacts,
                        "phase_breakdown_ms": r.measurements.phase_breakdown_ms,
                        "per_task_scores": r.measurements.per_task_scores,
                        "raw_json": r.evidence.raw_json,
                    }),
                    None => serde_json::json!({
                        "artifacts": {},
                        "phase_breakdown_ms": {},
                        "per_task_scores": {},
                        "raw_json": null,
                    }),
                };
                Ok(("application/json".to_owned(), to_json(&payload)?))
            }
        }
    }
}
