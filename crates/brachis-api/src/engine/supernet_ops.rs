//! Backend handlers for `brachis_workspace(action="list_runs")`, `brachis_evaluate(action="profile_task")`, `brachis_evaluate(action="precheck")`,
//! `brachis_evolve(action="submit_observations")`, and `brachis_evolve(action="supernet_op")` (`Brachis` Workspace-First control plane).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use chrono::{DateTime, Utc};

use brachis_core::eval::FinalRegimeSpec;
use brachis_core::eval::contract::canonical_payload_hash;
use brachis_core::governor::ProfileTaskRequest;
use brachis_core::model::{Proposal, SearchMode, VariationOpKind};
use brachis_core::storage::WriteAccessCategory;
use brachis_core::storage::sqlite::SqliteStore;
use brachis_core::supernet::{SupernetActionKind, SupernetActionRequest};
use uuid::Uuid;

use super::{EngineBackend, ManagedRun, read_workspace_files};
use crate::error::ApiError;
use crate::types::*;

impl EngineBackend {
    pub(super) async fn list_runs_impl(&self) -> Result<ListRunsOutput, ApiError> {
        let runs: Vec<ManagedRun> = self.runs.read().await.values().cloned().collect();
        let closed = self.closed_runs.read().await.clone();
        let mut seen = BTreeSet::new();
        let mut summaries = Vec::with_capacity(runs.len());
        for r in runs {
            let rid = r.handle.run_id().as_str().to_owned();
            seen.insert(rid.clone());
            let st = r.handle.status().await?;
            let num_islands = r.handle.island_count().await;
            summaries.push(RunSummaryDto {
                run_id: rid.clone(),
                session_id: rid,
                name: r.name,
                iteration: st.iteration,
                num_programs: Self::stored_count(&r.handle, st.total_evaluations).await,
                num_islands,
                feature_dimensions: r.feature_dimensions,
                output_dir: r.output_dir.display().to_string(),
            });
        }
        let mut db_candidates: Vec<(PathBuf, Option<PathBuf>)> = vec![
            (self.state_dir.join("brachis.db"), None),
            (self.state_dir.join("evolve.db"), None),
        ];
        let runs_dir = self.state_dir.join("runs");
        if let Ok(entries) = fs::read_dir(&runs_dir) {
            for entry in entries.flatten() {
                let subdir = entry.path();
                if subdir.is_dir() {
                    for db_name in ["brachis.db", "evolve.db"] {
                        let sub_db = subdir.join(db_name);
                        if sub_db.is_file() {
                            db_candidates.push((sub_db, Some(subdir.clone())));
                        }
                    }
                }
            }
        }
        let mut discovered: BTreeMap<String, (DateTime<Utc>, RunSummaryDto)> = BTreeMap::new();
        for (db_path, explicit_output_dir) in db_candidates {
            if !db_path.is_file() {
                continue;
            }
            let Ok(store) = SqliteStore::open_read_only(&db_path) else {
                continue;
            };
            let Ok(records) = store.list_runs(200) else {
                continue;
            };
            for rec in records {
                let rid = rec.id.as_str().to_owned();
                if seen.contains(&rid) || closed.contains(&rid) {
                    continue;
                }
                if discovered
                    .get(&rid)
                    .is_some_and(|(existing_ts, _)| *existing_ts >= rec.updated_at)
                {
                    continue;
                }
                let num_programs = store
                    .list_candidates_for_run(&rec.id, None)
                    .map_or(rec.total_evaluations as usize, |v| v.len());
                let output_dir = explicit_output_dir
                    .clone()
                    .unwrap_or_else(|| self.state_dir.join("runs").join(&rid));
                let dto = RunSummaryDto {
                    run_id: rid.clone(),
                    session_id: rid.clone(),
                    name: rec.name.unwrap_or_else(|| rid.clone()),
                    iteration: rec.iteration,
                    num_programs,
                    num_islands: rec.config.database.num_islands.max(1),
                    feature_dimensions: rec.config.database.feature_dimensions,
                    output_dir: output_dir.display().to_string(),
                };
                discovered.insert(rid, (rec.updated_at, dto));
            }
        }
        let mut discovered_vec: Vec<(DateTime<Utc>, RunSummaryDto)> =
            discovered.into_values().collect();
        discovered_vec.sort_by_key(|a| std::cmp::Reverse(a.0));
        summaries.extend(discovered_vec.into_iter().map(|(_, dto)| dto));
        Ok(ListRunsOutput { runs: summaries })
    }

    pub(super) async fn profile_task_impl(
        &self,
        params: ProfileTaskParams,
    ) -> Result<ProfileTaskOutput, ApiError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::ResearchMutation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        let source_files = if params.candidate_paths.is_empty() {
            BTreeMap::new()
        } else {
            let safe: Vec<String> = params
                .candidate_paths
                .iter()
                .map(|p| sanitize_relative_path(p).map_err(ApiError::InvalidInput))
                .collect::<Result<_, _>>()?;
            read_workspace_files(&run.workspace_dir, &safe)?
        };
        let has_cloud_scale = params.gvisor_multiplier.is_some()
            || params.dev_invocations.is_some()
            || params.dev_instances_per_file.is_some()
            || params.final_invocations.is_some()
            || params.final_instances_per_file.is_some()
            || params.compile_load_ms_per_proc.is_some()
            || params.solve_ms_per_instance.is_some();
        let has_calibration = params.relative_cv.is_some()
            || params.session_drift_ms.is_some()
            || params.machine_interaction_cv.is_some()
            || params.gvisor_tick_ms.is_some()
            || params.final_rounds.is_some();
        let final_regime = if has_cloud_scale || has_calibration {
            let mut spec = if has_cloud_scale {
                FinalRegimeSpec::default()
            } else {
                // Calibration-only calls paired with incumbent_steady_ms / target_steady_ms
                // stay apples-to-apples (1x / 1.0) rather than silently switching to cloud scale.
                FinalRegimeSpec {
                    dev_invocations: 1,
                    dev_instances_per_file: 1,
                    final_invocations: 1,
                    final_instances_per_file: 1,
                    gvisor_multiplier: 1.0,
                    ..FinalRegimeSpec::default()
                }
            };
            if let Some(m) = params.gvisor_multiplier {
                spec.gvisor_multiplier = m.max(0.1);
            }
            if let Some(d) = params.dev_invocations {
                spec.dev_invocations = d.max(1);
            }
            if let Some(di) = params.dev_instances_per_file {
                spec.dev_instances_per_file = di.max(1);
            }
            if let Some(f) = params.final_invocations {
                spec.final_invocations = f.max(1);
            }
            if let Some(fi) = params.final_instances_per_file {
                spec.final_instances_per_file = fi.max(1);
            }
            if let Some(cv) = params.relative_cv.filter(|v| v.is_finite() && *v >= 0.0) {
                spec.relative_cv = cv;
            }
            if let Some(dr) = params
                .session_drift_ms
                .filter(|v| v.is_finite() && *v >= 0.0)
            {
                spec.session_drift_ms = dr;
            }
            if let Some(icv) = params
                .machine_interaction_cv
                .filter(|v| v.is_finite() && *v >= 0.0)
            {
                spec.machine_interaction_cv = icv;
            }
            if let Some(t) = params.gvisor_tick_ms.filter(|v| v.is_finite() && *v >= 0.0) {
                spec.gvisor_tick_ms = t;
            }
            if let Some(r) = params.final_rounds {
                spec.final_rounds = r.max(3);
            }
            Some(spec)
        } else {
            None
        };
        let out = run
            .handle
            .profile_task(ProfileTaskRequest {
                problem_keywords: params.problem_keywords,
                incumbent_steady_ms: params.incumbent_steady_ms,
                target_steady_ms: params.target_steady_ms,
                rival_final_cloud_ms: params.rival_final_cloud_ms,
                compile_load_ms_per_proc: params.compile_load_ms_per_proc,
                solve_ms_per_instance: params.solve_ms_per_instance,
                max_integer_bits: params.max_integer_bits,
                rival_submitted_earlier: params.rival_submitted_earlier,
                source_files,
                final_regime,
            })
            .await?;
        let is_compiled_ext = |p: &str| {
            let ext = std::path::Path::new(p)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or_else(|| p.trim_start_matches('.'))
                .to_ascii_lowercase();
            matches!(
                ext.as_str(),
                "c" | "cc"
                    | "cpp"
                    | "c++"
                    | "cxx"
                    | "h"
                    | "hpp"
                    | "cu"
                    | "cuh"
                    | "cuda"
                    | "rs"
                    | "rust"
                    | "go"
            )
        };
        let target_is_compiled = params.candidate_paths.iter().any(|p| is_compiled_ext(p))
            || run
                .base_config
                .language
                .as_deref()
                .is_some_and(is_compiled_ext)
            || run
                .base_config
                .file_suffix
                .as_deref()
                .is_some_and(is_compiled_ext)
            || run
                .base_config
                .initial_program
                .as_deref()
                .and_then(|p| p.to_str())
                .is_some_and(is_compiled_ext);
        let mut task_profile = TaskProfileDto::from(&out.task_profile);
        if target_is_compiled {
            for note in &mut task_profile.notes {
                if note.contains("enforce lean <=12KB source and 64KiB chunked I/O") {
                    *note = format!(
                        "compile_tax_pct={:.1}% exceeds 25%: minimize build/link compile overhead (incremental/cached builds, precompiled headers, or fast T1 flags)",
                        task_profile.compile_tax_pct
                    );
                }
            }
        }
        Ok(ProfileTaskOutput {
            run_id: params.run_id,
            task_profile,
            bytecode_audit: out
                .bytecode_audit
                .as_ref()
                .map(BytecodeAuditSummaryDto::from),
            bytecode_warnings: out.bytecode_warnings,
            final_sim: out.final_sim.as_ref().map(FinalSimMcpDto::from),
            matched_cards: out.matched_cards,
        })
    }

    pub(super) async fn precheck_impl(
        &self,
        params: PrecheckParams,
    ) -> Result<PrecheckOutput, ApiError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        if params.candidate_paths.is_empty() {
            return Err(ApiError::InvalidInput(
                "brachis_evaluate(action=\"precheck\") requires at least one workspace-relative candidate_paths entry"
                    .to_owned(),
            ));
        }
        let safe_paths: Vec<String> = params
            .candidate_paths
            .iter()
            .map(|p| sanitize_relative_path(p).map_err(ApiError::InvalidInput))
            .collect::<Result<_, _>>()?;
        let root_dir = if let Some(bidx) = params.branch_index {
            let grid = run.handle.branch_grid_state().await;
            grid.get(bidx)
                .and_then(|s| s.worktree_path.clone())
                .filter(|p| p.is_dir())
                .ok_or_else(|| {
                    ApiError::InvalidInput(format!(
                        "branch b{bidx} is not checked out; call brachis_evolve(action=\"checkout_branch\") first"
                    ))
                })?
        } else {
            run.workspace_dir.clone()
        };
        let search_mode = match params
            .search_mode
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            None | Some("") => None,
            Some("diagnose") => Some(SearchMode::Diagnose),
            Some("architectural_pivot") => Some(SearchMode::ArchitecturalPivot),
            Some("structural_refactor") => Some(SearchMode::StructuralRefactor),
            Some("merge_specialists") => Some(SearchMode::MergeSpecialists),
            Some("local_tune") => Some(SearchMode::LocalTune),
            Some(other) => {
                return Err(ApiError::InvalidInput(format!(
                    "invalid search_mode {other:?}; expected diagnose, architectural_pivot, structural_refactor, merge_specialists, or local_tune"
                )));
            }
        };
        let files = read_workspace_files(&root_dir, &safe_paths)?;
        let entry = params
            .entrypoint_path
            .clone()
            .or_else(|| safe_paths.first().cloned());
        let code = entry
            .as_deref()
            .and_then(|ep| files.get(ep).cloned())
            .or_else(|| files.values().next().cloned())
            .unwrap_or_default();
        let parent_id = params
            .parent_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let mut metadata = BTreeMap::new();
        let mut manifest_errs = Vec::new();
        if let Some(cm) = params.change_manifest {
            match cm.into_core_with_polarity(true) {
                Ok(valid) => {
                    if let Ok(v) = serde_json::to_value(valid) {
                        metadata.insert("change_manifest".to_owned(), v);
                    }
                }
                Err(msg) => manifest_errs.push(msg),
            }
        }
        if let Some(sd) = params.semantic_delta
            && let Ok(v) = serde_json::to_value(sd.into_core())
        {
            metadata.insert("semantic_delta".to_owned(), v);
        }
        let proposal = Proposal {
            id: brachis_core::model::CandidateId::from_uuid(Uuid::now_v7()),
            parent_id,
            secondary_parent_ids: Vec::new(),
            island_id: brachis_core::model::IslandId::new(0),
            variation_op: VariationOpKind::Diff,
            proposed_code: code,
            diff_patch: None,
            rationale: Some("zero-budget precheck".to_owned()),
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: files,
            entrypoint_path: entry,
            paradigm: None,
            search_mode,
            ticket_id: params.ticket_id,
            branch_index: params.branch_index,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: params.require_structural_change.unwrap_or(false),
            metadata,
        };
        let mut out = run.handle.precheck_proposal(proposal).await?;
        if !manifest_errs.is_empty() {
            out.hard_rejections.extend(manifest_errs);
            out.ok = false;
        }
        Ok(PrecheckOutput {
            run_id: params.run_id,
            ok: out.ok,
            budget_burned: false,
            hard_rejections: out.hard_rejections,
            warnings: out.warnings,
            gate_diagnostics: out
                .diagnostics
                .iter()
                .map(GateDiagnosticDto::from)
                .collect(),
            bytecode_audit: out
                .bytecode_audit
                .as_ref()
                .map(BytecodeAuditSummaryDto::from),
        })
    }

    pub(super) async fn submit_observations_impl(
        &self,
        params: SubmitObservationsParams,
    ) -> Result<SubmitObservationsOutput, ApiError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::ResearchMutation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        let obs = params
            .observations
            .into_iter()
            .map(ObservationInput::into_core)
            .collect();
        let tree = run
            .handle
            .submit_observations(obs, params.max_sketches.clamp(1, 24))
            .await?;
        let sketches = tree
            .sketches
            .into_iter()
            .map(|s| CompositeSketchDto {
                sketch_id: s.sketch_id,
                observation_ids: s.observation_ids,
                combined_plan: s.combined_plan,
                dispatched_count: s.dispatched_count,
            })
            .collect();
        Ok(SubmitObservationsOutput {
            run_id: params.run_id,
            observations_accepted: tree.observations.len(),
            sketches,
            next_phase: "implementation".to_owned(),
            metadata: BTreeMap::new(),
        })
    }

    pub(super) async fn supernet_impl(
        &self,
        params: SupernetToolParams,
    ) -> Result<SupernetToolOutput, ApiError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let action = params.action.into_core();
        let req_hash = canonical_payload_hash(&serde_json::json!({
            "action": params.action,
            "slot": params.slot,
            "payload": params.payload,
        }));
        if let Some(ref req_id) = params.request_id
            && let Some(replayed) =
                Self::try_replay_receipt::<SupernetToolOutput>(&run, req_id, &req_hash).await?
        {
            return Ok(replayed);
        }
        if action != SupernetActionKind::Inspect {
            let _guard = Self::verify_mcp_write_guard(
                &run,
                WriteAccessCategory::ResearchMutation,
                params.client_id.as_deref(),
                params.lease_epoch,
                None,
            )
            .await?;
        }
        let receipt = run
            .handle
            .execute_supernet_action(SupernetActionRequest {
                action,
                run_id: Some(params.run_id.clone()),
                slot: params.slot,
                payload: params.payload,
            })
            .await?;
        let out = SupernetToolOutput::from_receipt(params.run_id, receipt);
        if let Some(req_id) = params.request_id {
            Self::persist_receipt(&run, req_id, params.client_id, req_hash, &out).await?;
        }
        Ok(out)
    }
}
