//! Workspace/worktree candidate evaluation (`evolve_evaluate`), cancellable evaluator
//! construction, 3-layer acceptance reporting, and paradigm outcome recording.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::time::Duration;

use chrono::Utc;
use evolve_core::archive::compute_code_size_metrics;
use evolve_core::config::{EvolutionConfig, SandboxMode};
use evolve_core::eval::{DockerEvalConfig, DockerEvaluator, PythonBridgeEvaluator, SandboxProfile};
use evolve_core::governor::{CommitResult, EngineHandle};
use evolve_core::model::*;
use evolve_core::selection::compute_amdahl_attribution;
use evolve_core::storage::sqlite::CandidateQuery;
use evolve_core::traits::EvalPipeline;
use serde_json::Value;
use uuid::Uuid;

use super::{
    EngineMcpBackend, ProposalDraft, bottleneck_dtos, gate_reason, read_workspace_files, round_dp,
};
use crate::backend::{BackendError, canonical_files_sha256, compute_multifile_diff};
use crate::types::*;

struct EvalParadigmContext<'a> {
    handle: &'a EngineHandle,
    run_id: &'a str,
    paradigm: Option<String>,
    search_mode: Option<SearchMode>,
    hypothesis: String,
    candidate_id: &'a str,
    res: &'a CommitResult,
    prev_best: Option<f64>,
    branch_incubating: bool,
}

/// Builds a per-invocation Python/Docker evaluator wired to a cooperative cancellation flag.
fn build_cancellable_evaluator(
    config: &EvolutionConfig,
    cancel_flag: Option<Arc<AtomicBool>>,
) -> Option<Arc<dyn EvalPipeline>> {
    let eval_file = config.evaluator_file.as_ref()?;
    if eval_file.extension().and_then(|e| e.to_str()) != Some("py")
        || config.evaluator.command.is_some()
    {
        return None;
    }
    let mut writable_dirs = vec![config.workspace_dir.clone()];
    writable_dirs.extend(config.evaluator.sandbox_writable_dirs.iter().cloned());
    let local_sandbox = SandboxProfile::restricted(writable_dirs)
        .with_unix_sockets(config.evaluator.allow_unix_sockets.iter().cloned());
    let suffix = config
        .file_suffix
        .as_deref()
        .map(|ext| {
            if ext.starts_with('.') {
                ext.to_owned()
            } else {
                format!(".{ext}")
            }
        })
        .or_else(|| {
            config
                .initial_program
                .as_ref()
                .and_then(|p| p.extension())
                .and_then(|e| e.to_str())
                .map(|e| format!(".{e}"))
        })
        .unwrap_or_else(|| ".py".to_owned());

    match config.evaluator.sandbox_mode {
        SandboxMode::Docker => {
            let image = config
                .evaluator
                .docker_image
                .clone()
                .unwrap_or_else(|| "python:3.12-slim".to_owned());
            let mut dcfg = DockerEvalConfig::new(
                image,
                vec!["python3".into(), eval_file.to_string_lossy().into_owned()],
            );
            dcfg.timeout = Duration::from_secs(config.evaluator.timeout_secs);
            dcfg.max_parallel = config.evaluator.parallel_evaluations.max(1);
            if let Some(mb) = config.evaluator.memory_limit_mb {
                dcfg.memory_mb = mb;
            }
            dcfg.platform = config.evaluator.docker_platform.clone();
            dcfg.extra_mounts = config.evaluator.docker_extra_mounts.clone();
            dcfg.env_vars = config.evaluator.docker_env.clone();
            dcfg.pids_limit = config
                .evaluator
                .max_processes
                .or(config.evaluator.docker_pids_limit);
            dcfg.read_only_root = config.evaluator.docker_read_only;
            dcfg.python_bridge = true;
            dcfg.evaluator_file = Some(eval_file.clone());
            dcfg.cascade = config.evaluator.cascade_evaluation;
            dcfg.cascade_thresholds = config.evaluator.cascade_thresholds.clone();
            dcfg.feature_dimensions = config.database.feature_dimensions.clone();
            dcfg.evaluator_args = config.evaluator.evaluator_args.clone();
            dcfg.enable_artifacts = config.evaluator.enable_artifacts;
            dcfg.program_suffix = suffix;
            dcfg.cancel_flag = cancel_flag;
            if let Some(ref py) = config.evaluator.python_bin {
                dcfg.python_bin = py.clone();
            }
            Some(Arc::new(DockerEvaluator::new(dcfg)))
        }
        SandboxMode::Local | SandboxMode::TrustedHost => {
            let is_trusted = config.evaluator.sandbox_mode == SandboxMode::TrustedHost;
            let mut bridge = PythonBridgeEvaluator::new(
                eval_file,
                Duration::from_secs(config.evaluator.timeout_secs),
            )
            .with_cascade(
                config.evaluator.cascade_evaluation,
                config.evaluator.cascade_thresholds.clone(),
            )
            .with_feature_dimensions(config.database.feature_dimensions.clone())
            .with_parallel_evaluations(config.evaluator.parallel_evaluations)
            .with_memory_limit_mb(config.evaluator.memory_limit_mb)
            .with_max_processes(config.evaluator.max_processes)
            .with_evaluator_args(config.evaluator.evaluator_args.clone())
            .with_max_retries(config.evaluator.max_retries)
            .with_enable_artifacts(config.evaluator.enable_artifacts)
            .with_suffix(suffix)
            .with_sandbox_mode_label(config.evaluator.sandbox_mode.as_str())
            .with_python_isolated_flags(if is_trusted {
                config.evaluator.python_isolated_flags.or(Some(false))
            } else {
                config.evaluator.python_isolated_flags
            });
            if !is_trusted {
                bridge = bridge.with_sandbox(local_sandbox);
            }
            if let Some(ref py) = config.evaluator.python_bin {
                bridge = bridge.with_python_bin(py.clone());
            }
            if let Some(flag) = cancel_flag {
                bridge = bridge.with_cancel_flag(flag);
            }
            Some(Arc::new(bridge))
        }
    }
}

/// Selects up to [`MAX_EVAL_SCALARS`] finite non-size metrics for inline `EvaluateOutput`.
fn top_eval_scalars(scores: &BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    let skip = ["code_bytes", "code_kb", "main_kb", "file_count"];
    let mut out = BTreeMap::new();
    if let Some(&cs) = scores.get("combined_score").filter(|v| v.is_finite()) {
        out.insert("combined_score".to_owned(), round_dp(cs, 4));
    }
    for (k, &v) in scores {
        if out.len() >= MAX_EVAL_SCALARS {
            break;
        }
        if k == "combined_score" || skip.contains(&k.as_str()) || !v.is_finite() {
            continue;
        }
        out.insert(k.clone(), round_dp(v, 4));
    }
    out
}

/// Persists a `ParadigmAttempt` record reflecting evaluation & incubation outcomes.
async fn record_eval_paradigm_outcome(ctx: EvalParadigmContext<'_>) {
    if ctx.paradigm.is_none() && ctx.search_mode != Some(SearchMode::ArchitecturalPivot) {
        return;
    }
    let accepted = matches!(ctx.res.decision, GateDecision::Accept { .. })
        || ctx.res.acceptance.stepping_stone_admitted;
    let score = ctx.res.report.primary_score;
    let improved = match (score, ctx.prev_best) {
        (Some(s), Some(b)) => s > b,
        (Some(_), None) => accepted,
        _ => false,
    };
    let pre_gate_rejected = matches!(ctx.res.pre_gate, PreGateVerdict::Reject { .. });
    if pre_gate_rejected {
        // Never pollute the Dead-End Ledger with pre-gate syntax/size/anti-version rejections.
        return;
    }
    let p_status = if ctx.res.acceptance.champion_promoted || (accepted && improved) {
        ParadigmStatus::Won
    } else if ctx.branch_incubating || ctx.res.acceptance.stepping_stone_admitted {
        // Protect incubating branches / valid stepping stones from premature refutation.
        ParadigmStatus::Proposed
    } else {
        ParadigmStatus::Refuted
    };
    let failure_reason = (p_status == ParadigmStatus::Refuted).then(|| {
        ctx.res
            .report
            .error_message
            .as_deref()
            .map(|e| compact_excerpt(e, 200))
            .unwrap_or_else(|| compact_excerpt(&gate_reason(&ctx.res.decision), 200))
    });
    if let Err(err) = ctx
        .handle
        .record_paradigm_attempt(ParadigmAttempt {
            id: format!("par_{}", Uuid::now_v7().simple()),
            run_id: ctx.run_id.to_owned(),
            paradigm: ctx
                .paradigm
                .unwrap_or_else(|| "architectural_pivot".to_owned()),
            search_mode: ctx.search_mode,
            hypothesis: ctx.hypothesis,
            candidate_id: Some(ctx.candidate_id.to_owned()),
            status: p_status,
            baseline_score: ctx.prev_best,
            achieved_score: score,
            bottleneck_delta: None,
            failure_reason,
            evidence_summary: Some(format!(
                "status={:?} accepted={accepted} state={:?}",
                ctx.res.report.status,
                if ctx.res.acceptance.champion_promoted {
                    "champion"
                } else if ctx.res.acceptance.stepping_stone_admitted {
                    "stepping_stone"
                } else {
                    "rejected"
                }
            )),
            created_at: Utc::now(),
        })
        .await
    {
        tracing::warn!(error = %err, "failed persisting paradigm attempt from evaluate");
    }
}

impl EngineMcpBackend {
    pub(super) async fn evaluate_files_cancellable_impl(
        &self,
        params: EvaluateParams,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<EvaluateOutput, BackendError> {
        Self::reject_ser(&params)?;
        if params.candidate_paths.is_empty() {
            return Err(BackendError::InvalidInput(
                "candidate_paths must contain at least one file".to_owned(),
            ));
        }
        if cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(AtomicOrdering::SeqCst))
        {
            return Err(BackendError::Internal(
                "evaluation cancelled before start".to_owned(),
            ));
        }
        let sanitized: Vec<String> = params
            .candidate_paths
            .iter()
            .map(|p| sanitize_relative_path(p).map_err(BackendError::InvalidInput))
            .collect::<Result<_, _>>()?;
        let run = self.get_run(&params.run_id).await?;
        let _exclusive_guard = if run.exclusive_benchmark {
            Some(run.exclusive_eval_lock.lock().await)
        } else {
            None
        };
        if cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(AtomicOrdering::SeqCst))
        {
            return Err(BackendError::Internal(
                "evaluation cancelled before execution".to_owned(),
            ));
        }

        let issued_ticket = match params.ticket_id.as_deref() {
            Some(tid) => run.handle.resolve_ticket(tid).await,
            None => None,
        };
        let branch_index = params
            .branch_index
            .or_else(|| issued_ticket.as_ref().and_then(|t| t.branch_index));
        let branch_grid = run.handle.branch_grid_state().await;
        let active_branch_slot = branch_index.and_then(|idx| branch_grid.get(idx).cloned());

        let source_root = active_branch_slot
            .as_ref()
            .and_then(|slot| slot.worktree_path.as_ref())
            .filter(|dir| {
                sanitized.iter().all(|rel| dir.join(rel).is_file())
                    || !sanitized
                        .iter()
                        .all(|rel| run.workspace_dir.join(rel).is_file())
            })
            .cloned()
            .unwrap_or_else(|| run.workspace_dir.clone());

        // Dynamic multi-file staging: read every requested file strictly within source_root
        // (supporting newly added module files inside an active branch worktree or workspace).
        let canonical_root =
            std::fs::canonicalize(&source_root).unwrap_or_else(|_| source_root.clone());
        for rel in &sanitized {
            let full = source_root.join(rel);
            if full.is_file() {
                let canon_file = std::fs::canonicalize(&full).map_err(|e| {
                    BackendError::InvalidInput(format!("failed resolving {}: {e}", full.display()))
                })?;
                if !canon_file.starts_with(&canonical_root) {
                    return Err(BackendError::InvalidInput(format!(
                        "candidate path {rel:?} escapes active root {}",
                        source_root.display()
                    )));
                }
            }
        }
        let candidate_files = read_workspace_files(&source_root, &sanitized)?;
        let entrypoint = sanitized[0].clone();
        let entry_code = candidate_files
            .get(&entrypoint)
            .cloned()
            .unwrap_or_default();
        let sha = canonical_files_sha256(&candidate_files, &entry_code);
        let prev = run.handle.status().await?;
        let explicit_parent_id = params
            .parent_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let secondary_parent_ids: Vec<CandidateId> = params
            .secondary_parent_ids
            .iter()
            .map(|raw| Self::parse_cid(raw))
            .collect::<Result<_, _>>()?;
        let parent_id = match explicit_parent_id {
            Some(pid) => Some(pid),
            None => issued_ticket
                .as_ref()
                .and_then(|t| t.parent_id)
                .or_else(|| {
                    active_branch_slot
                        .as_ref()
                        .and_then(|s| s.head_candidate_id)
                })
                .or(prev.best_candidate_id)
                .or(run
                    .handle
                    .search_archive(CandidateQuery {
                        order_by_recent: true,
                        limit: 1,
                        ..Default::default()
                    })
                    .await?
                    .into_iter()
                    .next()
                    .map(|p| p.id)),
        };
        let parent = match parent_id {
            Some(pid) => run.handle.inspect_program(pid).await?,
            None => None,
        };
        let (_, added_lines, removed_lines) =
            compute_multifile_diff(parent.as_ref(), &candidate_files, &entry_code);

        let (_code_bytes, code_kb_raw, main_kb_raw, file_count_raw) =
            compute_code_size_metrics(&entry_code, &candidate_files, Some(&entrypoint));
        let parent_main_kb = parent.as_ref().map(|p| {
            compute_code_size_metrics(&p.code, &p.candidate_files, p.entrypoint_path.as_deref()).2
        });
        let compile_tax_warning = parent_main_kb.is_some_and(|pm| main_kb_raw - pm > 2.0);

        let tier_override = params.tier.map(TierArg::into_eval_tier);
        let live_islands = run.handle.island_count().await;
        let island = params
            .island_id
            .or_else(|| issued_ticket.as_ref().map(|t| t.island_id.index()))
            .or_else(|| active_branch_slot.as_ref().map(|s| s.island_id.index()))
            .unwrap_or(0)
            .min(live_islands.saturating_sub(1));
        let variation_op = issued_ticket
            .as_ref()
            .map_or(VariationOpKind::Manual, |t| t.variation_op);
        let search_mode_core = params
            .search_mode
            .map(SearchModeArg::into_core)
            .or_else(|| issued_ticket.as_ref().map(|t| t.search_mode));
        let parsed_mcts_id = params
            .mcts_node_id
            .as_deref()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .or_else(|| issued_ticket.as_ref().and_then(|t| t.mcts_node_id));

        let mut metadata = BTreeMap::new();
        if let Some(t_arg) = params.tier {
            metadata.insert(
                "tier".to_owned(),
                Value::String(format!("{:?}", t_arg.into_eval_tier())),
            );
            if t_arg == TierArg::Medium {
                metadata.insert(
                    "requested_tier".to_owned(),
                    Value::String("medium".to_owned()),
                );
            }
        }
        if let Some(ref th) = params.thought {
            metadata.insert("thought".to_owned(), Value::String(th.clone()));
        }

        let prop = Self::make_proposal(ProposalDraft {
            parent_id,
            secondary_parent_ids,
            island,
            op: variation_op,
            code: entry_code,
            desc: params.hypothesis.clone(),
            candidate_files,
            entrypoint_path: Some(entrypoint),
            paradigm: params.paradigm.clone(),
            search_mode: search_mode_core,
            ticket_id: params.ticket_id.clone(),
            branch_index,
            mcts_node_id: parsed_mcts_id,
            tpe_trial_id: params.tpe_trial_id,
            require_structural_change: params.require_structural_change.unwrap_or(false),
            thought: params.thought.clone(),
            metadata,
        });

        let cancellable_override = if run.uses_default_config_evaluator
            && let Some(ref flag) = cancel_flag
        {
            build_cancellable_evaluator(&run.base_config, Some(Arc::clone(flag)))
        } else {
            None
        };

        let res = run
            .handle
            .evaluate_and_commit_with_evaluator(prop, None, tier_override, cancellable_override)
            .await?;

        if let Some(ref th) = params.thought {
            let _updated = run.handle.update_mcts_thought(res.candidate_id, th).await;
        }

        let (cid, score) = (res.candidate_id.to_string(), res.report.primary_score);
        let accepted = matches!(res.decision, GateDecision::Accept { .. })
            || res.acceptance.stepping_stone_admitted;
        let is_new_best = res.acceptance.champion_promoted;
        let acceptance_state = if res.acceptance.champion_promoted {
            "champion"
        } else if res.acceptance.stepping_stone_admitted {
            "stepping_stone"
        } else {
            "rejected"
        }
        .to_owned();

        // Re-query branch slot AFTER commit so completed/retired branches are not misclassified.
        let post_grid = run.handle.branch_grid_state().await;
        let branch_incubating = branch_index
            .and_then(|idx| post_grid.get(idx))
            .is_some_and(|slot| slot.is_incubating());
        record_eval_paradigm_outcome(EvalParadigmContext {
            handle: &run.handle,
            run_id: &params.run_id,
            paradigm: params.paradigm,
            search_mode: search_mode_core,
            hypothesis: params.hypothesis,
            candidate_id: &cid,
            res: &res,
            prev_best: prev.best_score,
            branch_incubating,
        })
        .await;

        let (bottlenecks, compile_tax_pct) = compute_amdahl_attribution(
            &res.report.measurements.phase_breakdown_ms,
            res.report.measurements.compile_tax_ms,
        );

        Ok(EvaluateOutput {
            diff_uri: format!("evolve://runs/{}/programs/{cid}/diff", params.run_id),
            profile_uri: format!("evolve://runs/{}/programs/{cid}/profile", params.run_id),
            log_uri: format!("evolve://runs/{}/programs/{cid}/log", params.run_id),
            artifacts_uri: format!("evolve://runs/{}/programs/{cid}/artifacts", params.run_id),
            run_id: params.run_id,
            candidate_id: cid,
            status: format!("{:?}", res.report.status).to_ascii_lowercase(),
            accepted,
            is_new_best,
            acceptance_state,
            valid_measurement: res.acceptance.valid_measurement,
            stepping_stone: res.acceptance.stepping_stone_admitted,
            champion_promoted: res.acceptance.champion_promoted,
            score,
            delta_vs_parent: score
                .zip(
                    parent
                        .as_ref()
                        .and_then(|p| p.eval_report.as_ref())
                        .and_then(|r| r.primary_score),
                )
                .map(|(s, p)| s - p),
            delta_vs_best: score.zip(prev.best_score).map(|(s, b)| s - b),
            metrics: top_eval_scalars(&res.report.measurements.scalar_scores),
            top_bottlenecks: bottleneck_dtos(&bottlenecks, MAX_BOTTLENECKS),
            compile_tax_pct: compile_tax_pct.map(|v| round_dp(v, 1)),
            compile_tax_warning,
            file_count: file_count_raw as usize,
            code_kb: round_dp(code_kb_raw, 2),
            main_kb: round_dp(main_kb_raw, 2),
            sha256: sha,
            added_lines,
            removed_lines,
            error_excerpt: res
                .report
                .error_message
                .as_deref()
                .map(|e| compact_excerpt(e, MAX_ERROR_EXCERPT_CHARS)),
        })
    }
}
