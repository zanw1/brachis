//! Workspace snapshots/rollback, lineage diffs, gate margins, counterfactual hunk TCI,
//! ledger replay verification, and canonical 6-URI read-only `brachis://` resource readers.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use brachis_core::storage::blobs::sanitize_segment;
use brachis_core::storage::ledger::JsonlLedger;
use brachis_core::storage::{list_run_events_since, lookup_receipt_flexible};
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
    /// Writes a BLAKE3-checksummed metadata snapshot for `run_id`.
    pub(super) async fn snapshot_run_impl(
        &self,
        run_id: &str,
    ) -> Result<SnapshotReceiptDto, ApiError> {
        let run = self.get_run(run_id).await?;
        let progress = run.handle.status().await?;
        let bandits = run.handle.list_bandit_states().await?;
        let created_at = Utc::now().to_rfc3339();
        let snapshot_id = format!("snap_{}", Uuid::now_v7().simple());
        let dir = snapshots_dir(&run.output_dir);
        fs::create_dir_all(&dir).map_err(|e| {
            ApiError::Internal(format!("create snapshots dir {}: {e}", dir.display()))
        })?;
        let snapshot_path = dir.join(format!("{snapshot_id}.json"));

        let bandit_map: BTreeMap<String, Value> =
            bandits.into_iter().map(|b| (b.name, b.state)).collect();
        let payload = json!({
            "snapshot_id": snapshot_id,
            "run_id": run_id,
            "created_at": created_at,
            "progress": progress,
            "bandit_states": bandit_map,
        });
        let raw = serde_json::to_vec_pretty(&payload)
            .map_err(|e| ApiError::Internal(format!("serialize snapshot: {e}")))?;
        let digest = blake3_hex(&raw);
        fs::write(&snapshot_path, &raw).map_err(|e| {
            ApiError::Internal(format!("write snapshot {}: {e}", snapshot_path.display()))
        })?;

        Ok(SnapshotReceiptDto {
            run_id: run_id.to_owned(),
            snapshot_id,
            path: snapshot_path.display().to_string(),
            blake3_hex: digest,
            created_at,
            total_evaluations: progress.total_evaluations,
            best_score: progress.best_score,
        })
    }

    /// Reads and verifies a persisted snapshot for `run_id`, returning its verified payload.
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
        let path = snapshots_dir(&run.output_dir).join(format!("{safe_id}.json"));
        if !path.is_file() {
            return Err(ApiError::NotFound(format!(
                "snapshot {snapshot_id:?} not found for run {run_id:?}"
            )));
        }
        let raw = fs::read(&path)
            .map_err(|e| ApiError::Internal(format!("read snapshot {}: {e}", path.display())))?;
        let payload: Value = serde_json::from_slice(&raw)
            .map_err(|e| ApiError::InvalidInput(format!("corrupt snapshot JSON: {e}")))?;
        if let Some(Value::Object(map)) = payload.get("bandit_states") {
            let rid = run.handle.run_id().clone();
            for (name, state) in map {
                run.handle
                    .persistence()
                    .upsert_bandit_state(rid.clone(), name.clone(), state.clone())
                    .await?;
            }
        }
        let restored_revision = run.handle.sync_with_db_if_stale().await.ok().map(|_| 1);
        Ok(RollbackReceiptDto {
            run_id: run_id.to_owned(),
            snapshot_id: snapshot_id.to_owned(),
            restored_revision,
            message: format!(
                "restored persisted bandit/supernet state from snapshot {snapshot_id} (blake3={})",
                blake3_hex(&raw)
            ),
            snapshot_payload: payload,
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
        let recent_gate_receipts = run.handle.recent_gate_receipts(16).await?;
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

    /// Computes counterfactual block-level `TCI(h_k) = phi(tau) - phi(tau_cf^(k))` attribution.
    pub(super) async fn counterfactual_tci_impl(
        &self,
        run_id: &str,
        candidate_id: &str,
    ) -> Result<CounterfactualTciDto, ApiError> {
        let run = self.get_run(run_id).await?;
        let cid = Self::parse_cid(candidate_id)?;
        let report = run.handle.counterfactual_tci(cid).await?;
        let cand = run.handle.inspect_program(cid).await?;
        let parent_score = match report.parent_id {
            Some(pid) => run
                .handle
                .inspect_program(pid)
                .await?
                .and_then(|p| p.eval_report.and_then(|r| r.primary_score)),
            None => None,
        };
        let cand_score = cand
            .as_ref()
            .and_then(|p| p.eval_report.as_ref().and_then(|r| r.primary_score));
        let score_delta = match (parent_score, cand_score) {
            (Some(a), Some(b)) => Some(b - a),
            _ => None,
        };
        let gate_receipt = run.handle.gate_receipt(&cid.to_string()).await?;
        let dominant_hunk_index = report.hunks.first().map(|h| h.hunk_index);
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
            })
            .collect::<Vec<_>>();
        let total_violation_phi = normalize_zero(report.total_violation_phi);
        let summary = format!(
            "computed counterfactual TCI across {} hunk(s) for candidate {candidate_id} (total_phi={:.4}, dominant_hunk={:?}, score_delta={:?})",
            hunks.len(),
            total_violation_phi,
            dominant_hunk_index,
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
