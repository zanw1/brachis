//! Stateful session & checkpoint primitives (`evolve_init`, `evolve_propose`, `evolve_commit`,
//! `evolve_apply_diff`, `evolve_migrate`, `evolve_checkpoint`, `evolve_resume`, `evolve_best`,
//! `evolve_inspect_program`, `evolve_list_sessions`, `evolve_close`).

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use evolve_core::config::{EvolutionConfig, Preset};
use evolve_core::governor::{EngineHandle, TaskTicket};
use evolve_core::model::*;
use evolve_core::storage::WriteAccessCategory;
use evolve_core::storage::sqlite::{CandidateQuery, SqliteStore};
use serde_json::Value;

use super::{AttachedRunMeta, EngineMcpBackend, ManagedRun, PreEvalCommit, ProposalDraft};
use crate::backend::{
    BackendError, apply_search_replace_diff, changes_description_of, compat_program_view,
    fitness_score, is_builtin_feature_dim, validate_numeric_metrics,
};
use crate::types::*;

/// Applies supported JSON config overrides onto an [`EvolutionConfig`].
fn apply_overrides(cfg: &mut EvolutionConfig, val: &Value) {
    let Some(o) = val.as_object() else { return };
    let u = |k| o.get(k).and_then(Value::as_u64);
    if let Some(n) = u("num_islands") {
        cfg.database.num_islands = n.max(1) as usize;
    }
    if let Some(n) = u("migration_interval") {
        cfg.database.migration_interval = n;
    }
    if let Some(r) = o
        .get("migration_rate")
        .and_then(Value::as_f64)
        .filter(|r| r.is_finite())
    {
        cfg.database.migration_rate = r;
    }
    if let Some(n) = u("population_size") {
        cfg.database.population_size = n.max(1) as usize;
    }
    if let Some(n) = u("archive_size") {
        cfg.database.archive_size = n.max(1) as usize;
    }
    if let Some(n) = u("feature_bins") {
        cfg.database.feature_bins = n.max(1) as usize;
    }
    if let Some(s) = u("random_seed") {
        cfg.random_seed = s;
    }
    if let Some(m) = u("max_iterations") {
        cfg.max_iterations = m;
    }
}

/// Renders a bounded preview prompt for `evolve_propose(include_rendered_prompt=true)`.
fn render_propose_prompt(
    run_id: &str,
    ticket: &TaskTicket,
    parent: &Program,
    dims: &[String],
    max_insp: usize,
) -> String {
    let (snippet, clipped) = truncate_utf8_bytes(&parent.code, 1024);
    let mut out = format!(
        "Session: {run_id} | Iter: {} | Island: {} | Op: {:?} | Tier: {:?}\nFeature dims: {}\n\nParent `{}` (gen {}, metrics={:?}):\n```{}\n{}{}\n```\n",
        ticket.iteration,
        ticket.island_id.index(),
        ticket.selection.variation_op,
        ticket.recommended_tier,
        dims.join(", "),
        parent.id,
        parent.generation,
        parent.metrics,
        parent.language,
        snippet,
        if clipped {
            "\n# see source_uri for full file"
        } else {
            ""
        },
    );
    let insp: Vec<String> = ticket
        .inspirations
        .iter()
        .take(max_insp)
        .map(|p| {
            format!(
                "- `{}` (gen {}, score={:?}) evolve://runs/{run_id}/programs/{}/source",
                p.id,
                p.generation,
                p.eval_report.as_ref().and_then(|r| r.primary_score),
                p.id
            )
        })
        .collect();
    if !insp.is_empty() {
        out.push_str(&format!("\nInspirations:\n{}\n", insp.join("\n")));
    }
    let hs = EngineMcpBackend::extract_hotspots(parent);
    if !hs.is_empty() {
        out.push_str("\nTop Hotspots:\n");
        for h in hs {
            out.push_str(&format!(
                "- {} ({}) {:.1}%\n",
                h.function, h.location, h.pct_time
            ));
        }
    }
    if let Some(ref ins) = ticket.insights {
        out.push_str(&format!(
            "\nInsights: {}\n",
            compact_excerpt(&ins.summary, 240)
        ));
    }
    out.push_str("\nPropose a targeted improvement via SEARCH/REPLACE diff (`evolve_apply_diff`) and submit with `evolve_commit`.");
    truncate_utf8_bytes(&out, COMPAT_INLINE_CODE_CAP_BYTES).0
}

impl EngineMcpBackend {
    fn resolve_resume_location(
        &self,
        ckpt: &Path,
        explicit_name: Option<&str>,
    ) -> Result<(PathBuf, String), BackendError> {
        if let Some(explicit) = explicit_name {
            return Ok((ckpt.to_path_buf(), explicit.to_owned()));
        }
        if ckpt.join("evolve.db").is_file() {
            if ckpt
                .parent()
                .and_then(Path::file_name)
                .and_then(|s| s.to_str())
                == Some("runs")
                && let Some(slug) = ckpt.file_name().and_then(|s| s.to_str())
            {
                return Ok((
                    ckpt.parent()
                        .and_then(Path::parent)
                        .unwrap_or(&self.state_dir)
                        .to_path_buf(),
                    slug.to_owned(),
                ));
            }
            let db = SqliteStore::open_read_only(ckpt.join("evolve.db"))?;
            let latest = db.list_runs(1)?.into_iter().next().ok_or_else(|| {
                BackendError::NotFound(format!("no runs found in checkpoint {}", ckpt.display()))
            })?;
            return Ok((ckpt.to_path_buf(), latest.id.as_str().to_owned()));
        }
        let slug = ckpt.file_name().and_then(|s| s.to_str()).ok_or_else(|| {
            BackendError::InvalidInput("cannot infer run_id from checkpoint_path".to_owned())
        })?;
        Ok((
            ckpt.parent().unwrap_or(&self.state_dir).to_path_buf(),
            slug.to_owned(),
        ))
    }

    pub(super) async fn compat_init_impl(
        &self,
        params: CompatInitParams,
    ) -> Result<CompatInitOutput, BackendError> {
        if let Some(ref c) = params.config {
            reject_secret_keys(c).map_err(BackendError::InvalidInput)?;
        }
        if let Some(ref sm) = params.seed_metrics {
            Self::reject_ser(sm)?;
        }
        if params.feature_dimensions.is_empty() {
            return Err(BackendError::InvalidInput(
                "feature_dimensions must not be empty".to_owned(),
            ));
        }
        let init_path = PathBuf::from(&params.initial_program_path);
        let ws_dir = init_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let mut cfg = match params.config_yaml_path.as_deref() {
            Some(y) => EvolutionConfig::from_openevolve_yaml_file(y)?,
            None => EvolutionConfig::default(),
        };
        if let Some(ref v) = params.config {
            apply_overrides(&mut cfg, v);
        }
        cfg.preset = Preset::OpenEvolve;
        cfg.workspace_dir = ws_dir.clone();
        cfg.state_dir = params
            .output_dir
            .as_ref()
            .map(PathBuf::from)
            .unwrap_or_else(|| self.state_dir.clone());
        cfg.run_name = params.session_name.clone();
        cfg.initial_program = Some(init_path.clone());
        cfg.language = Some(params.language.clone());
        cfg.database.feature_dimensions = params.feature_dimensions.clone();

        let seed_code = fs::read_to_string(&init_path).map_err(|e| {
            BackendError::InvalidInput(format!(
                "failed to read initial program {}: {e}",
                init_path.display()
            ))
        })?;
        let output_dir = cfg.state_dir.clone();
        let handle = EngineHandle::init_run(cfg.clone()).await?;
        let session_id = handle.run_id().as_str().to_owned();
        let name = params.session_name.unwrap_or_else(|| session_id.clone());
        let metrics = params.seed_metrics.unwrap_or_default();
        let missing_custom_dim = params
            .feature_dimensions
            .iter()
            .any(|d| !is_builtin_feature_dim(d) && !metrics.contains_key(d));
        let score =
            (!metrics.is_empty()).then(|| fitness_score(&metrics, &params.feature_dimensions));
        let status = if missing_custom_dim {
            EvalStatus::Pending
        } else {
            EvalStatus::Passed
        };
        let prop = Self::make_proposal(ProposalDraft {
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island: 0,
            op: VariationOpKind::Seed,
            code: seed_code,
            desc: "initial program".to_owned(),
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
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
        Self::commit_pre_eval(
            &handle,
            PreEvalCommit {
                proposal: prop,
                status,
                score,
                metrics,
                artifacts: BTreeMap::new(),
                trace: "initial program".to_owned(),
            },
        )
        .await?;
        let num_islands = handle.island_count().await;
        self.attach_with_config(
            handle,
            AttachedRunMeta {
                workspace_dir: ws_dir,
                output_dir: output_dir.clone(),
                feature_dimensions: params.feature_dimensions.clone(),
                num_islands,
                name: name.clone(),
            },
            cfg,
            true,
        )
        .await;
        Ok(CompatInitOutput {
            session_id,
            name,
            iteration: 0,
            num_islands,
            feature_dimensions: params.feature_dimensions,
            output_dir: output_dir.display().to_string(),
        })
    }

    pub(super) async fn compat_propose_impl(
        &self,
        params: CompatProposeParams,
    ) -> Result<CompatProposeOutput, BackendError> {
        let run = self.get_run(&params.session_id).await?;
        Self::ensure_not_strict_external(&run, "evolve_propose").await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::NewTicketOrTrial,
            None,
            None,
            None,
        )
        .await?;
        let ticket = run
            .handle
            .next_task_for_island(params.island_idx.map(IslandId::new))
            .await?;
        // Compat clients submit via `evolve_commit` without `ticket_id`; release the issued
        // ticket immediately so active_tickets and MCTS virtual visits never leak.
        let _released = run.handle.release_ticket(&ticket.ticket_id, false).await;
        let parent = ticket.parent.as_ref().ok_or_else(|| {
            BackendError::InvalidInput("session has no parent program yet".to_owned())
        })?;
        let island_idx = ticket.island_id.index();
        let island_gen = run
            .handle
            .status()
            .await
            .ok()
            .and_then(|st| {
                st.islands
                    .iter()
                    .find(|i| i.island_id.index() == island_idx)
                    .map(|i| i.generation)
            })
            .unwrap_or(0);
        let top_programs: Vec<ProgramMeta> = run
            .handle
            .search_archive(CandidateQuery {
                limit: params.num_top_programs,
                ..Default::default()
            })
            .await?
            .iter()
            .map(|p| Self::program_meta(&params.session_id, p, &run.feature_dimensions))
            .collect();
        let rendered_prompt = params.include_rendered_prompt.then(|| {
            render_propose_prompt(
                &params.session_id,
                &ticket,
                parent,
                &run.feature_dimensions,
                params.num_inspirations,
            )
        });
        Ok(CompatProposeOutput {
            session_id: params.session_id.clone(),
            iteration: ticket.iteration,
            island_idx,
            current_island_generation: island_gen,
            parent: compat_program_view(&params.session_id, parent),
            inspirations: ticket
                .inspirations
                .iter()
                .take(params.num_inspirations)
                .map(|p| compat_program_view(&params.session_id, p))
                .collect(),
            current_best: top_programs.first().cloned(),
            top_programs,
            feature_dimensions: run.feature_dimensions,
            rendered_prompt,
        })
    }

    pub(super) async fn compat_commit_impl(
        &self,
        params: CompatCommitParams,
    ) -> Result<CompatCommitOutput, BackendError> {
        Self::reject_ser(&params.metrics)?;
        if let Some(ref arts) = params.artifacts {
            Self::reject_ser(arts)?;
        }
        let run = self.get_run(&params.session_id).await?;
        Self::ensure_not_strict_external(&run, "evolve_commit").await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::ResearchMutation,
            None,
            None,
            None,
        )
        .await?;
        let parent_id = Self::parse_cid(&params.parent_id)?;
        let parent = run
            .handle
            .inspect_program(parent_id)
            .await?
            .ok_or_else(|| {
                BackendError::NotFound(format!("Parent program {:?} not found", params.parent_id))
            })?;
        let metrics = validate_numeric_metrics(&params.metrics, &run.feature_dimensions)?;
        let artifacts = params.artifacts.unwrap_or_default();
        if !artifacts.is_empty() {
            let len = serde_json::to_string(&artifacts)
                .map_err(|e| BackendError::InvalidInput(format!("invalid artifacts JSON: {e}")))?
                .len();
            if len > ARTIFACT_SIZE_CAP_BYTES {
                return Err(BackendError::InvalidInput(format!(
                    "Artifacts payload is {len} bytes, exceeding {ARTIFACT_SIZE_CAP_BYTES}-byte cap"
                )));
            }
        }
        let live_islands = run.handle.island_count().await;
        let target_island = params
            .target_island
            .unwrap_or(parent.island_id.index())
            .min(live_islands.saturating_sub(1));
        let prop = Self::make_proposal(ProposalDraft {
            parent_id: Some(parent_id),
            secondary_parent_ids: Vec::new(),
            island: target_island,
            op: VariationOpKind::Diff,
            code: params.child_code,
            desc: params.change_description.clone(),
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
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
        let res = Self::commit_pre_eval(
            &run.handle,
            PreEvalCommit {
                proposal: prop,
                status: EvalStatus::Passed,
                score: Some(fitness_score(&metrics, &run.feature_dimensions)),
                metrics,
                artifacts,
                trace: params.change_description,
            },
        )
        .await?;
        let cid = res.candidate_id.to_string();
        Ok(CompatCommitOutput {
            source_uri: format!("evolve://runs/{}/programs/{cid}/source", params.session_id),
            child_id: cid,
            stored: res.admit.as_ref().is_some_and(|a| a.accepted),
            is_new_best: res.acceptance.champion_promoted,
            iteration: res.progress.iteration,
            generation: parent.generation + 1,
            island_idx: Some(target_island),
            migrated: !res.migrations.is_empty(),
            num_programs: Self::stored_count(&run.handle, res.progress.total_evaluations).await,
        })
    }

    pub(super) async fn compat_apply_diff_impl(
        &self,
        params: CompatApplyDiffParams,
    ) -> Result<CompatApplyDiffOutput, BackendError> {
        let handle = self.get_run(&params.session_id).await?.handle;
        let parent = handle
            .inspect_program(Self::parse_cid(&params.parent_id)?)
            .await?
            .ok_or_else(|| {
                BackendError::NotFound(format!("Parent program {:?} not found", params.parent_id))
            })?;
        let (raw, num_blocks_parsed, num_blocks_applied) =
            apply_search_replace_diff(&parent.code, &params.diff_text)?;
        let (child_code, truncated) = truncate_utf8_bytes(&raw, COMPAT_INLINE_CODE_CAP_BYTES);
        Ok(CompatApplyDiffOutput {
            child_code,
            truncated,
            num_blocks_parsed,
            num_blocks_applied,
            parent_source_uri: format!(
                "evolve://runs/{}/programs/{}/source",
                params.session_id, parent.id
            ),
        })
    }

    pub(super) async fn compat_migrate_impl(
        &self,
        params: CompatMigrateParams,
    ) -> Result<CompatMigrateOutput, BackendError> {
        let run = self.get_run(&params.session_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::ResearchMutation,
            None,
            None,
            None,
        )
        .await?;
        let handle = run.handle;
        let before = handle.status().await?;
        let moves = handle.migrate(Some(0)).await?;
        let after = handle.status().await?;
        Ok(CompatMigrateOutput {
            migrated: !moves.is_empty(),
            island_sizes_before: before.islands.iter().map(|i| i.size).collect(),
            island_sizes_after: after.islands.iter().map(|i| i.size).collect(),
            island_generations: after.islands.iter().map(|i| i.generation).collect(),
        })
    }

    pub(super) async fn compat_checkpoint_impl(
        &self,
        params: CompatCheckpointParams,
    ) -> Result<CompatCheckpointOutput, BackendError> {
        let run = self.get_run(&params.session_id).await?;
        run.handle.checkpoint().await?;
        let st = run.handle.status().await?;
        Ok(CompatCheckpointOutput {
            checkpoint_path: run.output_dir.display().to_string(),
            iteration: st.iteration,
            num_programs: Self::stored_count(&run.handle, st.total_evaluations).await,
        })
    }

    pub(super) async fn compat_resume_impl(
        &self,
        params: CompatResumeParams,
    ) -> Result<CompatResumeOutput, BackendError> {
        let ckpt = PathBuf::from(&params.checkpoint_path);
        let (state_dir, slug) =
            self.resolve_resume_location(&ckpt, params.session_name.as_deref())?;
        let handle = EngineHandle::open_run(&state_dir, RunId::from_slug(slug.clone())).await?;
        let rec = handle
            .persistence()
            .get_run(handle.run_id().clone())
            .await?;
        let dims = rec
            .as_ref()
            .map(|r| r.config.database.feature_dimensions.clone())
            .filter(|d| !d.is_empty())
            .unwrap_or_else(|| vec!["complexity".to_owned(), "diversity".to_owned()]);
        let ws = rec
            .as_ref()
            .map(|r| PathBuf::from(&r.workspace_dir))
            .unwrap_or_else(|| ckpt.clone());
        let cfg = rec.map(|r| r.config).unwrap_or_else(|| EvolutionConfig {
            workspace_dir: ws.clone(),
            state_dir: state_dir.clone(),
            ..Default::default()
        });
        let name = params
            .session_name
            .or_else(|| cfg.run_name.clone())
            .unwrap_or(slug);
        let st = handle.status().await?;
        let session_id = handle.run_id().as_str().to_owned();
        let num_islands = handle.island_count().await;
        let num_programs = Self::stored_count(&handle, st.total_evaluations).await;
        self.attach_with_config(
            handle,
            AttachedRunMeta {
                workspace_dir: ws,
                output_dir: ckpt.clone(),
                feature_dimensions: dims.clone(),
                num_islands,
                name: name.clone(),
            },
            cfg,
            true,
        )
        .await;
        Ok(CompatResumeOutput {
            session_id,
            name,
            iteration: st.iteration,
            num_programs,
            num_islands,
            feature_dimensions: dims,
            output_dir: ckpt.display().to_string(),
        })
    }

    pub(super) async fn compat_best_impl(
        &self,
        params: CompatBestParams,
    ) -> Result<CompatBestOutput, BackendError> {
        let run = self.get_run(&params.session_id).await?;
        let best = if let Some(ref metric) = params.metric {
            run.handle
                .persistence()
                .list_candidates(run.handle.run_id().clone())
                .await?
                .into_iter()
                .filter(Program::is_accepted)
                .filter_map(|p| {
                    p.metrics
                        .get(metric)
                        .copied()
                        .filter(|x| x.is_finite())
                        .map(|v| (v, p))
                })
                .max_by(|(a, _), (b, _)| a.partial_cmp(b).unwrap_or(Ordering::Equal))
                .map(|(_, p)| p)
        } else {
            match run.handle.status().await?.best_candidate_id {
                Some(bid) => run.handle.inspect_program(bid).await?,
                None => run
                    .handle
                    .persistence()
                    .list_candidates(run.handle.run_id().clone())
                    .await?
                    .into_iter()
                    .filter(|p| p.is_accepted() && !p.metrics.is_empty())
                    .max_by(|a, b| {
                        fitness_score(&a.metrics, &run.feature_dimensions)
                            .partial_cmp(&fitness_score(&b.metrics, &run.feature_dimensions))
                            .unwrap_or(Ordering::Equal)
                    }),
            }
        };
        let Some(b) = best else {
            return Ok(CompatBestOutput {
                found: false,
                id: None,
                code: None,
                code_truncated: false,
                metrics: None,
                generation: None,
                parent_id: None,
                iteration_found: None,
                changes_description: None,
                source_uri: None,
            });
        };
        let (code, code_truncated) = truncate_utf8_bytes(&b.code, COMPAT_INLINE_CODE_CAP_BYTES);
        Ok(CompatBestOutput {
            found: true,
            id: Some(b.id.to_string()),
            code: Some(code),
            code_truncated,
            metrics: Some(b.metrics.clone()),
            generation: Some(b.generation),
            parent_id: b.parent_id.map(|id| id.to_string()),
            iteration_found: Some(b.iteration_found),
            changes_description: Some(changes_description_of(&b).to_owned()),
            source_uri: Some(format!(
                "evolve://runs/{}/programs/{}/source",
                params.session_id, b.id
            )),
        })
    }

    pub(super) async fn compat_inspect_program_impl(
        &self,
        params: CompatInspectProgramParams,
    ) -> Result<CompatInspectProgramOutput, BackendError> {
        let handle = self.get_run(&params.session_id).await?.handle;
        let p = handle
            .inspect_program(Self::parse_cid(&params.program_id)?)
            .await?
            .ok_or_else(|| {
                BackendError::NotFound(format!("Program {:?} not found", params.program_id))
            })?;
        let program = compat_program_view(&params.session_id, &p);
        let artifacts = p
            .eval_report
            .map(|r| r.evidence.artifacts)
            .unwrap_or_default();
        let artifacts_truncated = serde_json::to_string(&artifacts).unwrap_or_default().len()
            > COMPAT_INLINE_CODE_CAP_BYTES;
        Ok(CompatInspectProgramOutput {
            program,
            artifacts_truncated,
            artifacts: if artifacts_truncated {
                BTreeMap::new()
            } else {
                artifacts
            },
        })
    }

    pub(super) async fn compat_list_sessions_impl(
        &self,
    ) -> Result<ListSessionsOutput, BackendError> {
        let runs: Vec<ManagedRun> = self.runs.read().await.values().cloned().collect();
        let closed = self.closed_runs.read().await.clone();
        let mut seen = std::collections::BTreeSet::new();
        let mut sessions = Vec::with_capacity(runs.len());
        for r in runs {
            let sid = r.handle.run_id().as_str().to_owned();
            seen.insert(sid.clone());
            let st = r.handle.status().await?;
            let num_islands = r.handle.island_count().await;
            sessions.push(SessionSummary {
                session_id: sid,
                name: r.name,
                iteration: st.iteration,
                num_programs: Self::stored_count(&r.handle, st.total_evaluations).await,
                num_islands,
                feature_dimensions: r.feature_dimensions,
                output_dir: r.output_dir.display().to_string(),
            });
        }
        // Also surface persisted runs from SQLite so freshly restarted servers discover them immediately.
        let db_path = self.state_dir.join("evolve.db");
        if db_path.is_file()
            && let Ok(store) = SqliteStore::open_read_only(&db_path)
            && let Ok(records) = store.list_runs(200)
        {
            for rec in records {
                let sid = rec.id.as_str().to_owned();
                if seen.contains(&sid) || closed.contains(&sid) {
                    continue;
                }
                let num_programs = store
                    .list_candidates_for_run(&rec.id, None)
                    .map_or(rec.total_evaluations as usize, |v| v.len());
                sessions.push(SessionSummary {
                    session_id: sid.clone(),
                    name: rec.name.unwrap_or_else(|| sid.clone()),
                    iteration: rec.iteration,
                    num_programs,
                    num_islands: rec.config.database.num_islands.max(1),
                    feature_dimensions: rec.config.database.feature_dimensions,
                    output_dir: self.state_dir.join("runs").join(&sid).display().to_string(),
                });
            }
        }
        Ok(ListSessionsOutput { sessions })
    }

    pub(super) async fn compat_close_impl(
        &self,
        params: CompatCloseParams,
    ) -> Result<CompatCloseOutput, BackendError> {
        let entry = self
            .runs
            .write()
            .await
            .remove(&params.session_id)
            .ok_or_else(|| {
                BackendError::NotFound(format!("session {:?} not found", params.session_id))
            })?;
        self.closed_runs
            .write()
            .await
            .insert(params.session_id.clone());
        let checkpoint_path = if params.checkpoint {
            entry.handle.checkpoint().await?;
            Some(entry.output_dir.display().to_string())
        } else {
            None
        };
        Ok(CompatCloseOutput { checkpoint_path })
    }
}
