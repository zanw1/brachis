//! Workspace snapshots/rollback, lineage diffs, gate margins, counterfactual hunk TCI,
//! ledger replay verification, and canonical 6-URI read-only `brachis://` resource readers.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use brachis_core::governor::{compute_empirical_counterfactual_tci, extract_diff_hunks};
use brachis_core::model::{CandidateId, EvalStatus, EvalTier, GitOid, Proposal, SandboxHandle};
use brachis_core::storage::blobs::sanitize_segment;
use brachis_core::storage::ledger::JsonlLedger;
use brachis_core::storage::{FullRunSnapshot, list_run_events_since, lookup_receipt_flexible};
use chrono::Utc;
use serde_json::{Value, json};
use uuid::Uuid;

use super::EngineBackend;
use crate::backend::compute_multifile_diff;
use crate::error::ApiError;
use crate::idempotency::blake3_hex;
use crate::projections::{
    CounterfactualTciDto, GateMarginsDto, HunkAttributionDto, LedgerReplayDto, LineageDiffDto,
    RollbackReceiptDto, SnapshotReceiptDto,
};
use crate::resources::{ResourceTarget, slice_lines};
use crate::types::{StatusParams, SupernetActionArg, SupernetToolParams};

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn snapshots_dir(output_dir: &std::path::Path) -> PathBuf {
    output_dir.join("snapshots")
}

impl EngineBackend {
    /// Writes a BLAKE3-checksummed atomic full-state SQLite + Git snapshot for `run_id`.
    pub(super) async fn snapshot_run_impl(
        &self,
        run_id: &str,
    ) -> Result<SnapshotReceiptDto, ApiError> {
        let run = self.get_run(run_id).await?;
        let rid = run.handle.run_id().clone();
        let snapshot = run
            .handle
            .persistence()
            .export_full_run_snapshot(rid)
            .await?;
        let created_at = Utc::now().to_rfc3339();
        let snapshot_id = format!("snap_{}", Uuid::now_v7().simple());
        let dir = snapshots_dir(&run.output_dir);
        fs::create_dir_all(&dir).map_err(|e| {
            ApiError::Internal(format!("create snapshots dir {}: {e}", dir.display()))
        })?;
        let snapshot_path = dir.join(format!("{snapshot_id}.json"));
        let checksum_path = dir.join(format!("{snapshot_id}.blake3"));

        let snapshot_val = serde_json::to_value(&snapshot)
            .map_err(|e| ApiError::Internal(format!("serialize full snapshot: {e}")))?;
        let canonical_snap = crate::idempotency::canonicalize_json(&snapshot_val);
        let snapshot_bytes = serde_json::to_vec(&canonical_snap)
            .map_err(|e| ApiError::Internal(format!("serialize canonical snapshot: {e}")))?;
        let snapshot_blake3 = blake3_hex(&snapshot_bytes);
        let meta_json = serde_json::to_string(&json!({
            "snapshot_id": snapshot_id,
            "run_id": run_id,
            "created_at": created_at,
            "snapshot_blake3": snapshot_blake3,
        }))
        .map_err(|e| ApiError::Internal(format!("serialize snapshot header: {e}")))?;
        // Splice exact canonical snapshot bytes so inner BLAKE3 verification is immune to
        // non-roundtrip float re-parsing and HashMap iteration order.
        let mut raw = Vec::with_capacity(meta_json.len() + snapshot_bytes.len() + 16);
        raw.extend_from_slice(&meta_json.as_bytes()[..meta_json.len().saturating_sub(1)]);
        raw.extend_from_slice(b",\"snapshot\":");
        raw.extend_from_slice(&snapshot_bytes);
        raw.push(b'}');
        let digest = blake3_hex(&raw);
        fs::write(&snapshot_path, &raw).map_err(|e| {
            ApiError::Internal(format!("write snapshot {}: {e}", snapshot_path.display()))
        })?;
        fs::write(&checksum_path, &digest).map_err(|e| {
            ApiError::Internal(format!(
                "write snapshot checksum {}: {e}",
                checksum_path.display()
            ))
        })?;

        Ok(SnapshotReceiptDto {
            run_id: run_id.to_owned(),
            snapshot_id,
            path: snapshot_path.display().to_string(),
            blake3_hex: digest,
            created_at,
            total_evaluations: snapshot.run_row.total_evaluations,
            best_score: snapshot.run_row.best_score,
        })
    }

    /// Verifies BLAKE3 integrity, atomically restores all SQLite tables + Git accepted ref
    /// from `snapshot_id`, and reloads the live [`Governor`] from SQLite.
    pub(super) async fn rollback_run_impl(
        &self,
        run_id: &str,
        snapshot_id: &str,
    ) -> Result<RollbackReceiptDto, ApiError> {
        let run = self.get_run(run_id).await?;
        let safe_id = sanitize_segment(snapshot_id);
        if safe_id.is_empty() || safe_id != snapshot_id {
            return Err(ApiError::InvalidInput(format!(
                "invalid snapshot_id {snapshot_id:?}"
            )));
        }
        let dir = snapshots_dir(&run.output_dir);
        let path = dir.join(format!("{safe_id}.json"));
        if !path.is_file() {
            return Err(ApiError::NotFound(format!(
                "snapshot {snapshot_id:?} not found for run {run_id:?}"
            )));
        }
        let raw = fs::read(&path)
            .map_err(|e| ApiError::Internal(format!("read snapshot {}: {e}", path.display())))?;
        let file_digest = blake3_hex(&raw);
        let checksum_path = dir.join(format!("{safe_id}.blake3"));
        if checksum_path.is_file() {
            let expected = fs::read_to_string(&checksum_path).map_err(|e| {
                ApiError::Internal(format!(
                    "read snapshot checksum {}: {e}",
                    checksum_path.display()
                ))
            })?;
            if expected.trim() != file_digest {
                return Err(ApiError::InvalidInput(format!(
                    "snapshot {snapshot_id:?} failed BLAKE3 integrity check (expected {}, got {file_digest})",
                    expected.trim()
                )));
            }
        }
        let payload: Value = serde_json::from_slice(&raw)
            .map_err(|e| ApiError::InvalidInput(format!("corrupt snapshot JSON: {e}")))?;
        let snapshot_val = payload.get("snapshot").unwrap_or(&payload);
        let snapshot: FullRunSnapshot =
            serde_json::from_value(snapshot_val.clone()).map_err(|e| {
                ApiError::InvalidInput(format!(
                    "snapshot {snapshot_id:?} is missing valid FullRunSnapshot payload: {e}"
                ))
            })?;
        if let Some(expected_snap_hex) = payload.get("snapshot_blake3").and_then(Value::as_str) {
            let actual_snap_hex = extract_raw_top_level_json_field(&raw, b"snapshot")
                .map(blake3_hex)
                .unwrap_or_else(|| crate::idempotency::canonical_json_blake3(snapshot_val));
            if expected_snap_hex != actual_snap_hex {
                return Err(ApiError::InvalidInput(format!(
                    "snapshot {snapshot_id:?} payload failed BLAKE3 check (expected {expected_snap_hex}, got {actual_snap_hex})"
                )));
            }
        }

        let rid = run.handle.run_id().clone();
        let git_oid = snapshot.git_accepted_oid.clone();
        let compact_summary = serde_json::json!({
            "snapshot_id": snapshot_id,
            "blake3_hex": file_digest,
            "created_at": payload.get("created_at").cloned().unwrap_or(Value::Null),
            "best_score": snapshot.run_row.best_score,
            "total_evaluations": snapshot.run_row.total_evaluations,
            "git_accepted_oid": snapshot.git_accepted_oid,
            "restored_counts": {
                "programs": snapshot.programs.len(),
                "measurements": snapshot.measurements.len(),
                "islands": snapshot.islands.len(),
                "map_elites": snapshot.map_elites.len(),
                "pareto_frontier": snapshot.pareto_frontier.len(),
                "bandit_states": snapshot.bandit_states.len(),
                "tpe_trials": snapshot.tpe_trials.len(),
                "tpe_trial_metadata": snapshot.tpe_trial_metadata.len(),
                "portfolio_specialists": snapshot.portfolio_specialists.len(),
                "counterexample_archive": snapshot.counterexample_archive.len(),
                "verified_primitives": snapshot.verified_primitives.len(),
                "export_receipts": snapshot.export_receipts.len(),
                "request_receipts": snapshot.request_receipts.len(),
                "evaluation_attempts": snapshot.evaluation_attempts.len(),
                "measurement_reviews": snapshot.measurement_reviews.len(),
                "outbox": snapshot.outbox.len(),
                "usage_events": snapshot.usage_events.len(),
            },
        });
        let hard_stop_state = snapshot
            .bandit_states
            .iter()
            .find(|b| b.name == "hard_stop_state")
            .map(|b| b.state.clone());
        let restored_rev = run
            .handle
            .persistence()
            .restore_full_run_snapshot(rid, snapshot)
            .await?;

        // Synchronize on-disk `hard_stops.json` so `reload_from_db` does not merge stale post-snapshot counters.
        let hs_path = run.output_dir.join("hard_stops.json");
        if let Some(hs_val) = hard_stop_state {
            if let Ok(raw_hs) = serde_json::to_vec_pretty(&hs_val)
                && let Err(err) = fs::write(&hs_path, raw_hs)
            {
                tracing::warn!(
                    path = %hs_path.display(),
                    error = %err,
                    "failed restoring hard_stops.json during rollback"
                );
            }
        } else if hs_path.is_file()
            && let Err(err) = fs::remove_file(&hs_path)
        {
            tracing::warn!(
                path = %hs_path.display(),
                error = %err,
                "failed removing stale hard_stops.json during rollback"
            );
        }

        // Restore Git `refs/evo/accepted` when present in snapshot and workspace is a git repo.
        if let Some(ref oid) = git_oid
            && !oid.trim().is_empty()
            && run.workspace_dir.join(".git").exists()
        {
            match Command::new("git")
                .arg("-C")
                .arg(&run.workspace_dir)
                .args(["update-ref", "refs/evo/accepted", oid.trim()])
                .output()
            {
                Ok(out) if out.status.success() => {}
                Ok(out) => {
                    tracing::warn!(
                        oid = %oid,
                        stderr = %String::from_utf8_lossy(&out.stderr),
                        "git update-ref refs/evo/accepted failed during rollback"
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        oid = %oid,
                        error = %err,
                        "failed spawning git update-ref during rollback"
                    );
                }
            }
        }

        run.handle.reload_from_db().await?;
        let include_raw = super::ROLLBACK_INCLUDE_PAYLOAD
            .try_with(|v| *v)
            .unwrap_or(false);
        Ok(RollbackReceiptDto {
            run_id: run_id.to_owned(),
            snapshot_id: snapshot_id.to_owned(),
            restored_revision: Some(restored_rev),
            message: format!(
                "atomically restored full SQLite state and reloaded live governor from snapshot {snapshot_id} (blake3={file_digest})"
            ),
            snapshot_payload: if include_raw {
                payload
            } else {
                compact_summary
            },
        })
    }

    /// Computes a unified diff and score delta between two archived candidates.
    pub(super) async fn lineage_diff_impl(
        &self,
        run_id: &str,
        from_id: &str,
        to_id: &str,
    ) -> Result<LineageDiffDto, ApiError> {
        let run = self.get_run(run_id).await?;
        let from_cid = Self::parse_cid(from_id)?;
        let to_cid = Self::parse_cid(to_id)?;
        let from_prog = run
            .handle
            .inspect_program(from_cid)
            .await?
            .ok_or_else(|| ApiError::NotFound(format!("program {from_id:?} not found")))?;
        let to_prog = run
            .handle
            .inspect_program(to_cid)
            .await?
            .ok_or_else(|| ApiError::NotFound(format!("program {to_id:?} not found")))?;
        let (unified, added_lines, removed_lines) =
            compute_multifile_diff(Some(&from_prog), &to_prog.candidate_files, &to_prog.code);
        let score_delta = match (
            from_prog.eval_report.as_ref().and_then(|r| r.primary_score),
            to_prog.eval_report.as_ref().and_then(|r| r.primary_score),
        ) {
            (Some(a), Some(b)) => Some(b - a),
            _ => None,
        };
        Ok(LineageDiffDto {
            run_id: run_id.to_owned(),
            from_id: from_id.to_owned(),
            to_id: to_id.to_owned(),
            added_lines,
            removed_lines,
            score_delta,
            unified_diff: unified,
        })
    }

    /// Returns gate attribution, Takahama-Sakai soft margins, recent `GateReceipt`s, and margins.
    pub(super) async fn gate_margins_impl(&self, run_id: &str) -> Result<GateMarginsDto, ApiError> {
        let run = self.get_run(run_id).await?;
        let status = self
            .status_impl(StatusParams {
                run_id: run_id.to_owned(),
            })
            .await?;
        let bandits = run.handle.list_bandit_states().await?;
        let find_state = |key: &str| {
            bandits
                .iter()
                .find(|row| row.name == key)
                .map(|row| row.state.clone())
        };
        let mirage = run.handle.proxy_mirage_state().await;
        let margins = run.handle.gate_margins(None).await?;
        let receipt_limit = super::GATE_MARGINS_LIMIT
            .try_with(|v| *v)
            .ok()
            .flatten()
            .unwrap_or(3)
            .clamp(1, 64);
        let recent_gate_receipts = run.handle.recent_gate_receipts(receipt_limit).await?;
        Ok(GateMarginsDto {
            run_id: run_id.to_owned(),
            gate_attribution: status.gate_attribution_summary,
            guard_metrics: run.base_config.evaluator.guard_metrics.clone(),
            proxy_mirage_detected: mirage.mirage_detected,
            proxy_mirage_events: mirage.mirage_events,
            last_mirage_candidate_id: mirage.last_mirage_candidate_id,
            pending_confirm_ids: status.pending_confirm_ids,
            online_fdr_state: find_state("online_fdr_state"),
            e_detector_state: find_state("e_detector_state"),
            epsilon_t: normalize_zero(margins.epsilon_t),
            epsilon_0: margins.epsilon_0.map(normalize_zero),
            total_violation_phi: normalize_zero(margins.total_violation_phi),
            soft_margins: margins.margins,
            recent_gate_receipts,
            cel_predicate_result: None,
        })
    }

    /// Computes counterfactual block-level `TCI(h_k)` attribution (automatically escalating to
    /// fast Tier-1 empirical single-hunk evaluations when static `phi <= 1e-12`, an evaluator is
    /// available, and diff hunks `<= 8`, unless `empirical=false`).
    pub(super) async fn counterfactual_tci_impl(
        &self,
        run_id: &str,
        candidate_id: &str,
    ) -> Result<CounterfactualTciDto, ApiError> {
        let run = self.get_run(run_id).await?;
        let cid = Self::parse_cid(candidate_id)?;
        let empirical_opt = super::EMPIRICAL_TCI_OVERRIDE
            .try_with(|v| *v)
            .ok()
            .flatten();
        let mut report = run.handle.counterfactual_tci(cid).await?;
        let cand = run.handle.inspect_program(cid).await?;
        let parent_prog = match report.parent_id {
            Some(pid) => run.handle.inspect_program(pid).await?,
            None => None,
        };
        let parent_score = parent_prog
            .as_ref()
            .and_then(|p| p.eval_report.as_ref().and_then(|r| r.primary_score));
        let cand_score = cand
            .as_ref()
            .and_then(|p| p.eval_report.as_ref().and_then(|r| r.primary_score));
        let score_delta = match (parent_score, cand_score) {
            (Some(a), Some(b)) => Some(b - a),
            _ => None,
        };

        // Run empirical Tier-1 counterfactual single-hunk evaluations when requested or defaulted,
        // supporting multi-file `candidate_files` diffs, branch worktree resolution, and exclusive
        // benchmark serialization.
        if let (Some(cand_ref), Some(parent_ref), Some(c_score)) = (
            cand.as_ref(),
            parent_prog.as_ref(),
            cand_score.filter(|s| s.is_finite()),
        ) {
            let entry_path = cand_ref
                .entrypoint_path
                .as_deref()
                .unwrap_or("main.py")
                .to_owned();
            let mut parent_files = parent_ref.candidate_files.clone();
            if parent_files.is_empty() {
                parent_files.insert(entry_path.clone(), parent_ref.code.clone());
            }
            let mut cand_files = cand_ref.candidate_files.clone();
            if cand_files.is_empty() {
                cand_files.insert(entry_path.clone(), cand_ref.code.clone());
            }
            let mut all_paths: std::collections::BTreeSet<String> =
                parent_files.keys().cloned().collect();
            all_paths.extend(cand_files.keys().cloned());
            let mut modified_files: Vec<(String, String, String, usize)> = Vec::new();
            let mut total_hunks = 0usize;
            for path in all_paths {
                let p_src = parent_files.get(&path).cloned().unwrap_or_default();
                let c_src = cand_files.get(&path).cloned().unwrap_or_default();
                if p_src == c_src {
                    continue;
                }
                let h_count = extract_diff_hunks(&path, &p_src, &c_src).len();
                if h_count > 0 {
                    total_hunks += h_count;
                    modified_files.push((path, p_src, c_src, h_count));
                }
            }
            let want_empirical = match empirical_opt {
                Some(explicit) => explicit,
                None => report.total_violation_phi <= 1e-12 && total_hunks <= 8,
            };
            if want_empirical
                && total_hunks > 0
                && total_hunks <= 8
                && let Some(evaluator) = self.resolve_run_evaluator(&run)
            {
                let worktree_dir = match cand_ref.branch_index {
                    Some(bidx) => run
                        .handle
                        .branch_grid_state()
                        .await
                        .get(bidx)
                        .and_then(|slot| slot.worktree_path.clone())
                        .filter(|p| p.is_dir())
                        .unwrap_or_else(|| run.workspace_dir.clone()),
                    None => run.workspace_dir.clone(),
                };
                let _eval_guard = run.exclusive_eval_lock.lock().await;
                let rt_handle = tokio::runtime::Handle::current();
                let cand_clone = cand_ref.clone();
                let parent_id = parent_ref.id;
                let parent_files_base = parent_files.clone();
                let cand_files_base = cand_files.clone();
                let entry_for_cf = entry_path.clone();
                let empirical_res = tokio::task::spawn_blocking(move || {
                    let mut merged_hunks = Vec::new();
                    let mut merged_salvageable = Vec::new();
                    let mut offset = 0usize;
                    for (file_path, parent_src, cand_src, _) in modified_files {
                        let ev = std::sync::Arc::clone(&evaluator);
                        let rt = rt_handle.clone();
                        let cand_m = cand_clone.clone();
                        let p_files = parent_files_base.clone();
                        let c_files = cand_files_base.clone();
                        let ep = entry_for_cf.clone();
                        let wt = worktree_dir.clone();
                        let fp = file_path.clone();
                        let p_src_ref = parent_src.clone();
                        let c_src_ref = cand_src.clone();
                        let file_hunks = extract_diff_hunks(&fp, &p_src_ref, &c_src_ref);
                        let backward_set: std::collections::BTreeSet<String> = file_hunks
                            .iter()
                            .map(|h| brachis_core::governor::revert_hunk(&c_src_ref, h))
                            .collect();
                        let sub = compute_empirical_counterfactual_tci(
                            cid,
                            Some(parent_id),
                            &file_path,
                            &parent_src,
                            &cand_src,
                            c_score,
                            move |cf_src| {
                                // Backward revert uses candidate's other files; forward single-hunk
                                // fallback uses parent's other files so cross-file coupling resolves cleanly.
                                let is_backward = backward_set.contains(cf_src);
                                let mut cf_files = if is_backward {
                                    c_files.clone()
                                } else {
                                    p_files.clone()
                                };
                                cf_files.insert(fp.clone(), cf_src.to_owned());
                                let proposed_code = if fp == ep {
                                    cf_src.to_owned()
                                } else {
                                    cf_files
                                        .get(&ep)
                                        .cloned()
                                        .unwrap_or_else(|| cand_m.code.clone())
                                };
                                let cf_prop = Proposal {
                                    id: CandidateId::new(),
                                    parent_id: Some(parent_id),
                                    secondary_parent_ids: Vec::new(),
                                    island_id: cand_m.island_id,
                                    variation_op: cand_m
                                        .variation_op
                                        .unwrap_or(brachis_core::model::VariationOpKind::Manual),
                                    proposed_code,
                                    diff_patch: None,
                                    rationale: Some(
                                        "empirical counterfactual TCI probe".to_owned(),
                                    ),
                                    thought: None,
                                    model: None,
                                    cost_usd: Some(0.0),
                                    latency_ms: None,
                                    tpe_trial: None,
                                    candidate_files: cf_files,
                                    entrypoint_path: cand_m.entrypoint_path.clone(),
                                    paradigm: cand_m.paradigm.clone(),
                                    search_mode: cand_m.search_mode,
                                    ticket_id: None,
                                    branch_index: cand_m.branch_index,
                                    mcts_node_id: None,
                                    tpe_trial_id: None,
                                    tokens_used: Some(0),
                                    require_structural_change: false,
                                    metadata: BTreeMap::new(),
                                };
                                let sb = SandboxHandle {
                                    id: format!("tci-cf-{}", cf_prop.id),
                                    worktree_path: wt.clone(),
                                    branch: None,
                                    base_oid: GitOid::new("HEAD"),
                                    created_at: Utc::now(),
                                };
                                let eval_rep = rt
                                    .block_on(ev.evaluate(&cf_prop, &sb, EvalTier::Fast))
                                    .ok()?;
                                if eval_rep.status != EvalStatus::Passed {
                                    return None;
                                }
                                let score = eval_rep.primary_score.filter(|s| s.is_finite())?;
                                Some((score, eval_rep.measurements.phase_breakdown_ms))
                            },
                        );
                        let sub_count = sub.hunks.len();
                        for mut h in sub.hunks {
                            h.hunk_index += offset;
                            merged_hunks.push(h);
                        }
                        for s_idx in sub.salvageable_hunks {
                            merged_salvageable.push(s_idx + offset);
                        }
                        offset += sub_count;
                    }
                    merged_hunks.sort_by(|a, b| {
                        b.tci_score
                            .total_cmp(&a.tci_score)
                            .then_with(|| a.hunk_index.cmp(&b.hunk_index))
                    });
                    let dominant_hunk = merged_hunks
                        .first()
                        .filter(|h| h.tci_score > 1e-9)
                        .map(|h| h.hunk_index);
                    brachis_core::governor::TciAttributionReport {
                        candidate_id: cid,
                        parent_id: Some(parent_id),
                        total_violation_phi: 0.0,
                        dominant_hunk,
                        attribution_note: None,
                        hunks: merged_hunks,
                        salvageable_hunks: merged_salvageable,
                        empirical_mode: true,
                    }
                })
                .await
                .map_err(|e| ApiError::Internal(format!("empirical TCI join error: {e}")))?;
                report = empirical_res;
            }
        }

        let gate_receipt = run.handle.gate_receipt(&cid.to_string()).await?;
        let dominant_hunk_index = report.dominant_hunk.or_else(|| {
            report
                .hunks
                .first()
                .filter(|h| h.tci_score > 1e-9)
                .map(|h| h.hunk_index)
        });
        let empirical_mode = report.empirical_mode;
        let salvageable_hunks = report.salvageable_hunks;
        let hunks = report
            .hunks
            .into_iter()
            .map(|h| HunkAttributionDto {
                hunk_index: h.hunk_index,
                file: h.file_path,
                header: format!(
                    "@@ lines {}-{} @@ {}",
                    h.line_range.0, h.line_range.1, h.hunk_summary
                ),
                added_lines: h.line_range.1.saturating_sub(h.line_range.0) + 1,
                removed_lines: 0,
                estimated_contribution: (h.tci_score * 10_000.0).round() / 10_000.0,
                repair_hint: h.minimal_repair_hint.clone(),
                minimal_repair_hint: Some(h.minimal_repair_hint),
                empirical_score_delta: h
                    .empirical_score_delta
                    .map(|d| (d * 10_000.0).round() / 10_000.0),
                phase_deltas_ms: h.phase_deltas_ms,
            })
            .collect::<Vec<_>>();
        let total_violation_phi = normalize_zero(report.total_violation_phi);
        let summary = format!(
            "computed counterfactual TCI across {} hunk(s) for candidate {candidate_id} (empirical_mode={empirical_mode}, total_phi={:.4}, dominant_hunk={:?}, salvageable={:?}, score_delta={:?})",
            hunks.len(),
            total_violation_phi,
            dominant_hunk_index,
            salvageable_hunks,
            score_delta
        );
        Ok(CounterfactualTciDto {
            run_id: run_id.to_owned(),
            candidate_id: candidate_id.to_owned(),
            parent_id: report.parent_id.map(|p| p.to_string()),
            score_delta,
            hunks,
            summary,
            total_violation_phi,
            dominant_hunk_index,
            gate_receipt,
            salvageable_hunks,
            empirical_mode,
        })
    }

    /// Triggers deferred Dream-RSI & primitive-bank consolidation off the online eval hot-path.
    pub(super) async fn consolidate_dream_impl(
        &self,
        run_id: &str,
        force: bool,
    ) -> Result<brachis_core::governor::DreamConsolidationReport, ApiError> {
        let run = self.get_run(run_id).await?;
        Ok(run.handle.consolidate_dream(force).await?)
    }

    /// Replays and verifies the tamper-evident JSONL forensic ledger hash chain for `run_id`.
    pub(super) async fn replay_ledger_impl(
        &self,
        run_id: &str,
    ) -> Result<LedgerReplayDto, ApiError> {
        let run = self.get_run(run_id).await?;
        let ledger_path = run.output_dir.join("ledger.jsonl");
        if !ledger_path.is_file() {
            return Ok(LedgerReplayDto {
                run_id: run_id.to_owned(),
                ledger_path: ledger_path.display().to_string(),
                ok: false,
                event_count: 0,
                detail: "ledger.jsonl not found for run".to_owned(),
            });
        }
        let rid = run.handle.run_id().clone();
        match JsonlLedger::replay_file(&ledger_path, &rid) {
            Ok(state) => Ok(LedgerReplayDto {
                run_id: run_id.to_owned(),
                ledger_path: ledger_path.display().to_string(),
                ok: true,
                event_count: state.event_count as usize,
                detail: format!(
                    "verified {} event(s), last_seq={:?}, total_evaluations={}",
                    state.event_count, state.last_seq, state.total_evaluations
                ),
            }),
            Err(err) => Ok(LedgerReplayDto {
                run_id: run_id.to_owned(),
                ledger_path: ledger_path.display().to_string(),
                ok: false,
                event_count: 0,
                detail: err.to_string(),
            }),
        }
    }

    /// Reads one of the 6 canonical read-only `brachis://` resources.
    pub(super) async fn read_canonical_resource_impl(
        &self,
        target: ResourceTarget,
    ) -> Result<(String, String), ApiError> {
        let to_json = |v: &Value| {
            serde_json::to_string_pretty(v).map_err(|e| ApiError::Internal(e.to_string()))
        };
        match target {
            ResourceTarget::WorkspaceConfig => {
                let caps = self.capabilities_impl(Default::default()).await?;
                let runs = self.list_runs_impl().await?;
                let rendered = to_json(&json!({
                    "state_dir": self.state_dir.display().to_string(),
                    "capabilities": caps,
                    "runs": runs.runs,
                }))?;
                Ok(("application/json".to_owned(), rendered))
            }
            ResourceTarget::RunStatus { run_id, lines } => {
                let status = self.status_impl(StatusParams { run_id }).await?;
                let rendered = serde_json::to_string_pretty(&status)
                    .map_err(|e| ApiError::Internal(e.to_string()))?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::SupernetDag { run_id, lines } => {
                let insp = self
                    .supernet_impl(SupernetToolParams {
                        action: SupernetActionArg::Inspect,
                        run_id,
                        slot: None,
                        request_id: None,
                        client_id: None,
                        lease_epoch: None,
                        payload: json!({}),
                    })
                    .await?;
                let rendered = serde_json::to_string_pretty(&insp)
                    .map_err(|e| ApiError::Internal(e.to_string()))?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::IslandPareto {
                run_id,
                island,
                lines,
            } => {
                let run = self.get_run(&run_id).await?;
                let rid = run.handle.run_id().clone();
                let rows = run
                    .handle
                    .persistence()
                    .query_store(move |store, _| store.list_pareto_frontier(&rid, None))
                    .await?;
                let rendered = to_json(&json!({
                    "run_id": run_id,
                    "island": island,
                    "entries": rows,
                }))?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::LedgerReceipt {
                run_id,
                ticket_id,
                lines,
            } => {
                let run = self.get_run(&run_id).await?;
                let rid = run.handle.run_id().clone();
                let key = ticket_id.clone();
                let receipt = run
                    .handle
                    .persistence()
                    .query_store(move |store, _| {
                        lookup_receipt_flexible(
                            store.connection(),
                            &rid,
                            Some(&key),
                            Some(&key),
                            Some(&key),
                        )
                    })
                    .await?;
                let rendered = to_json(&json!({
                    "run_id": run_id,
                    "ticket_id": ticket_id,
                    "receipt": receipt,
                }))?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::RunEvents {
                run_id,
                after_event_seq,
                limit,
                lines,
            } => {
                let run = self.get_run(&run_id).await?;
                let rid = run.handle.run_id().clone();
                let events = run
                    .handle
                    .persistence()
                    .query_store(move |store, _| {
                        list_run_events_since(store.connection(), &rid, after_event_seq, limit)
                    })
                    .await?;
                let rendered = to_json(&json!({
                    "run_id": run_id,
                    "after_event_seq": after_event_seq,
                    "events": events,
                }))?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            other => Err(ApiError::InvalidInput(format!(
                "unexpected non-canonical resource target: {other:?}"
            ))),
        }
    }
}

/// Extracts the exact verbatim JSON value byte slice for a top-level object field `key`
/// without re-parsing floating-point numbers.
fn extract_raw_top_level_json_field<'a>(raw: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
    let mut i = skip_ws(raw, 0);
    if raw.get(i).copied() != Some(b'{') {
        return None;
    }
    i += 1;
    loop {
        i = skip_ws(raw, i);
        match raw.get(i).copied()? {
            b'}' => return None,
            b',' => {
                i += 1;
                continue;
            }
            b'"' => {
                let (k_start, k_end, next_i) = scan_json_string(raw, i)?;
                let field_key = &raw[k_start..k_end];
                i = skip_ws(raw, next_i);
                if raw.get(i).copied() != Some(b':') {
                    return None;
                }
                i = skip_ws(raw, i + 1);
                let v_start = i;
                let v_end = scan_json_value(raw, v_start)?;
                if field_key == key {
                    return Some(&raw[v_start..v_end]);
                }
                i = v_end;
            }
            _ => return None,
        }
    }
}

fn skip_ws(raw: &[u8], mut i: usize) -> usize {
    while let Some(&b) = raw.get(i) {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        } else {
            break;
        }
    }
    i
}

fn scan_json_string(raw: &[u8], start: usize) -> Option<(usize, usize, usize)> {
    if raw.get(start).copied() != Some(b'"') {
        return None;
    }
    let mut i = start + 1;
    while let Some(&b) = raw.get(i) {
        match b {
            b'\\' => i = i.checked_add(2)?,
            b'"' => return Some((start + 1, i, i + 1)),
            _ => i += 1,
        }
    }
    None
}

fn scan_json_value(raw: &[u8], start: usize) -> Option<usize> {
    match raw.get(start).copied()? {
        b'"' => scan_json_string(raw, start).map(|(_, _, end)| end),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut i = start;
            while let Some(&b) = raw.get(i) {
                match b {
                    b'"' => {
                        let (_, _, end) = scan_json_string(raw, i)?;
                        i = end;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.checked_sub(1)?;
                        i += 1;
                        if depth == 0 {
                            return Some(i);
                        }
                    }
                    _ => i += 1,
                }
            }
            None
        }
        _ => {
            let mut i = start;
            while let Some(&b) = raw.get(i) {
                if matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                    break;
                }
                i += 1;
            }
            (i > start).then_some(i)
        }
    }
}
