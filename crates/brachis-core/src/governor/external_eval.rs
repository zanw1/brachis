//! Single-transaction external evidence verification and 3-layer acceptance judgment
//! (`brachis_evolve(action="commit_external")`, `Plan 03 Sections 2.2, 2.3 & 3.1–3.2`, `R02`, `R04–R08`, `R11`).

use std::collections::{BTreeMap, BTreeSet};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::error::{BrachisError, Result};
use crate::eval::compute_sample_stats;
use crate::eval::contract::{
    ExternalManifestEntryWire, canonical_payload_hash, parse_wire_manifest_entries,
};
use crate::eval::manifest::{
    ArtifactManifest, ManifestVerificationVerdict, verify_runtime_manifest,
};
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, GateDecision, IntegrityChecks,
    MeasurementTensor, PreGateVerdict, Program, Proposal, VariationOpKind,
};
use crate::storage::actor::{LedgerSettlementCommit, PendingReceiptCommit};
use crate::storage::blobs::BlobStore;
use crate::storage::sqlite_external::{
    WriteAccessCategory, WriteAccessRequest, find_settled_receipt_by_attempt_evidence,
    semantic_request_hash, update_attempt_settlement_refs, verify_run_write_access,
};
use crate::storage::sqlite_ledger::{
    EvaluationAttemptRow, ExternalJobState, MeasurementLifecycleState, NewRunEvent,
    RequestReceiptRow, RunLifecycleState, append_run_event, check_and_advance_revision,
    insert_request_receipt, list_evaluation_attempts, lookup_or_verify_receipt,
    upsert_evaluation_attempt,
};

use super::EngineHandle;
use super::commit::SettlementBuilder;

/// Single paired execution round record submitted by an external executor (`Section 3.2`, `R11`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalPairedRoundSample {
    pub round_index: u32,
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(default)]
    pub baseline_id: Option<String>,
    pub candidate_value: f64,
    #[serde(default)]
    pub baseline_value: Option<f64>,
    #[serde(default)]
    pub null_value: Option<f64>,
    #[serde(default)]
    pub invocation_id: Option<String>,
    #[serde(default)]
    pub warmup: bool,
}

/// Request payload for [`EngineHandle::commit_external_result`] (`Section 2.2`, `3.1–3.2`, `R04–R11`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitExternalResultRequest {
    pub request_id: Option<String>,
    pub client_id: Option<String>,
    pub lease_epoch: Option<u64>,
    pub expected_revision: Option<u64>,
    pub attempt_id: String,
    pub evaluation_id: Option<String>,
    pub job_id: Option<String>,
    pub job_status: ExternalJobState,
    pub requested_tier: Option<EvalTier>,
    pub stage_reached: Option<u32>,
    pub effective_tier: Option<EvalTier>,
    pub stop_reason: Option<String>,
    pub protocol_hash: String,
    pub baseline_id: Option<CandidateId>,
    pub primary_score: Option<f64>,
    pub score_unit: Option<String>,
    #[serde(default)]
    pub scalar_scores: BTreeMap<String, f64>,
    #[serde(default)]
    pub per_task_scores: BTreeMap<String, f64>,
    #[serde(default)]
    pub phase_breakdown_ms: BTreeMap<String, f64>,
    pub compile_tax_ms: Option<f64>,
    #[serde(default)]
    pub duration_ms: u64,
    pub correctness_passed: Option<bool>,
    pub determinism_passed: Option<bool>,
    pub resource_limits_passed: Option<bool>,
    pub candidate_runtime_hash: Option<String>,
    pub candidate_runtime_entries: Option<Vec<ExternalManifestEntryWire>>,
    pub baseline_runtime_hash: Option<String>,
    pub baseline_runtime_entries: Option<Vec<ExternalManifestEntryWire>>,
    #[serde(default)]
    pub paired_rounds: Vec<ExternalPairedRoundSample>,
    #[serde(default)]
    pub candidate_samples: Vec<f64>,
    #[serde(default)]
    pub baseline_samples: Vec<f64>,
    pub null_model_delta: Option<f64>,
    pub holdout_authorization_id: Option<String>,
    #[serde(default)]
    pub linked_usage_ids: Vec<String>,
    pub error_message: Option<String>,
    #[serde(default)]
    pub raw_evidence: Value,
}

/// Receipt returned by [`EngineHandle::commit_external_result`] (`Section 3.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalResultReceipt {
    pub receipt_id: String,
    pub request_id: Option<String>,
    pub engine_run_id: String,
    pub evaluation_id: String,
    pub attempt_id: String,
    pub candidate_id: CandidateId,
    pub baseline_id: Option<CandidateId>,
    pub ticket_id: Option<String>,
    pub trial_id: Option<u64>,
    pub trial_state: Option<String>,
    pub measurement_id: Option<String>,
    pub protocol_hash: String,
    pub evidence_hash: String,
    pub requested_tier: String,
    pub stage_reached: Option<u32>,
    pub effective_tier: String,
    pub primary_score: Option<f64>,
    pub score_unit: Option<String>,
    pub ablation_unverified: bool,
    pub measurement_verdict: String,
    pub promotion_verdict: String,
    pub reject_or_hold_reasons: Vec<String>,
    pub linked_usage_ids: Vec<String>,
    pub committed_revision: u64,
    pub event_seq: u64,
    pub idempotent_replay: bool,
}

struct NonPromotingOutcomeCtx<'a> {
    req: &'a CommitExternalResultRequest,
    attempt: &'a EvaluationAttemptRow,
    req_hash: &'a str,
    evidence_hash: &'a str,
    receipt_key: &'a str,
    effective_baseline_id: Option<CandidateId>,
    requested_tier: EvalTier,
    effective_tier: EvalTier,
    measurement_state: MeasurementLifecycleState,
    settled: bool,
    measurement_verdict: &'a str,
    promotion_verdict: &'a str,
    reasons: Vec<String>,
    event_type: &'a str,
}

struct ExternalCommitReportCtx<'a> {
    candidate_prog: &'a Program,
    attempt: &'a EvaluationAttemptRow,
    req: &'a CommitExternalResultRequest,
    req_hash: &'a str,
    evidence_hash: &'a str,
    receipt_key: &'a str,
    effective_baseline_id: Option<CandidateId>,
    requested_tier: EvalTier,
    report: EvalReport,
    verified_exec_hash: Option<String>,
    base_verdict: &'a str,
    initial_reasons: Vec<String>,
}

fn tier_name(t: EvalTier) -> String {
    format!("{t:?}").to_ascii_lowercase()
}

fn compute_external_evidence_hash(req: &CommitExternalResultRequest) -> String {
    canonical_payload_hash(&serde_json::json!({
        "baseline_runtime_entries": req.baseline_runtime_entries,
        "baseline_runtime_hash": req.baseline_runtime_hash,
        "baseline_samples": req.baseline_samples,
        "candidate_runtime_entries": req.candidate_runtime_entries,
        "candidate_runtime_hash": req.candidate_runtime_hash,
        "candidate_samples": req.candidate_samples,
        "compile_tax_ms": req.compile_tax_ms,
        "correctness_passed": req.correctness_passed,
        "determinism_passed": req.determinism_passed,
        "error_message": req.error_message,
        "holdout_authorization_id": req.holdout_authorization_id,
        "job_status": req.job_status.as_str(),
        "null_model_delta": req.null_model_delta,
        "paired_rounds": req.paired_rounds,
        "per_task_scores": req.per_task_scores,
        "phase_breakdown_ms": req.phase_breakdown_ms,
        "primary_score": req.primary_score,
        "raw_evidence": req.raw_evidence,
        "resource_limits_passed": req.resource_limits_passed,
        "scalar_scores": req.scalar_scores,
        "score_unit": req.score_unit,
    }))
}

fn compute_commit_external_request_hash(
    run_id: &str,
    req: &CommitExternalResultRequest,
    evidence_hash: &str,
) -> String {
    semantic_request_hash(&serde_json::json!({
        "attempt_id": req.attempt_id,
        "baseline_id": req.baseline_id,
        "candidate_runtime_hash": req.candidate_runtime_hash,
        "effective_tier": req.effective_tier.map(tier_name),
        "evaluation_id": req.evaluation_id,
        "evidence_hash": evidence_hash,
        "job_id": req.job_id,
        "job_status": req.job_status.as_str(),
        "operation": "commit_external_result",
        "protocol_hash": req.protocol_hash,
        "requested_tier": req.requested_tier.map(tier_name),
        "run_id": run_id,
        "stage_reached": req.stage_reached,
        "stop_reason": req.stop_reason,
    }))
}

impl EngineHandle {
    /// Commits externally collected remote execution evidence (`brachis_evolve(action="commit_external")`)
    /// through the unified 3-layer acceptance core in a single SQLite transaction (`Section 2.2`, `3.1–3.2`, `R04–R11`).
    pub async fn commit_external_result(
        &self,
        req: CommitExternalResultRequest,
    ) -> Result<ExternalResultReceipt> {
        if matches!(
            req.job_status,
            ExternalJobState::Queued | ExternalJobState::Running | ExternalJobState::Unknown
        ) {
            return Err(BrachisError::Validation(format!(
                "job_not_terminal: external job status '{}' cannot be committed as a measurement",
                req.job_status.as_str()
            )));
        }

        let evidence_hash = compute_external_evidence_hash(&req);
        let req_hash =
            compute_commit_external_request_hash(self.run_id.as_str(), &req, &evidence_hash);

        // 1. Check idempotent `request_id` receipt OR duplicate `(attempt_id, evidence_hash)` settlement (`Section 2.3 item 2`, `R02`, `R05`).
        {
            let rid = self.run_id.clone();
            let req_id_opt = req.request_id.clone();
            let req_hash_cl = req_hash.clone();
            let att_id_cl = req.attempt_id.clone();
            let ev_hash_cl = evidence_hash.clone();
            let existing = self
                .persistence
                .query_store(move |s, _| {
                    let conn = s.connection();
                    if let Some(ref req_id) = req_id_opt
                        && let Some(rec) =
                            lookup_or_verify_receipt(conn, &rid, req_id, &req_hash_cl)?
                    {
                        return Ok(Some(rec));
                    }
                    find_settled_receipt_by_attempt_evidence(conn, &rid, &att_id_cl, &ev_hash_cl)
                })
                .await?;
            if let Some(rec) = existing {
                let mut out: ExternalResultReceipt = serde_json::from_value(rec.response)?;
                out.idempotent_replay = true;
                return Ok(out);
            }
        }

        let mut gov = self.inner.lock().await;
        let has_suspect = !gov.trust_state.suspect_candidates.is_empty();

        let (attempt, access, candidate_prog, baseline_prog_opt, other_settled) = {
            let rid = self.run_id.clone();
            let att_id_cl = req.attempt_id.clone();
            let caller_cl = req.client_id.clone();
            let lease_ep = req.lease_epoch;
            let exp_rev = req.expected_revision;
            let req_base = req.baseline_id;
            self.persistence
                .query_store(move |store, state_dir| {
                    let conn = store.connection();
                    let access = verify_run_write_access(
                        conn,
                        &rid,
                        &WriteAccessRequest {
                            category: Some(WriteAccessCategory::FactReconciliation),
                            caller_id: caller_cl.as_deref(),
                            lease_epoch: lease_ep,
                            expected_revision: exp_rev,
                            has_suspect_measurements: has_suspect,
                        },
                    )?;
                    let attempts = list_evaluation_attempts(conn, &rid)?;
                    let att = attempts
                        .iter()
                        .find(|a| a.attempt_id == att_id_cl)
                        .cloned()
                        .ok_or_else(|| {
                            BrachisError::NotFound(format!("attempt '{att_id_cl}' not found"))
                        })?;
                    let other_settled = attempts.iter().any(|a| {
                        a.evaluation_id == att.evaluation_id
                            && a.attempt_id != att.attempt_id
                            && ((a.settled
                                && matches!(
                                    a.measurement_state,
                                    MeasurementLifecycleState::Valid
                                        | MeasurementLifecycleState::Suspect
                                ))
                                || a.created_at > att.created_at)
                    });
                    let blobs = BlobStore::for_run_lazy(state_dir, &rid);
                    let cand = store
                        .get_candidate(att.candidate_id, Some(&blobs))?
                        .ok_or_else(|| {
                            BrachisError::NotFound(format!(
                                "frozen candidate '{}' for attempt '{att_id_cl}' not found",
                                att.candidate_id
                            ))
                        })?;
                    let base_id = req_base.or(att.baseline_id);
                    let base_prog = match base_id {
                        Some(bid) => store.get_candidate(bid, Some(&blobs))?,
                        None => None,
                    };
                    Ok((att, access, cand, base_prog, other_settled))
                })
                .await?
        };

        if let Some(ref eval_id) = req.evaluation_id
            && eval_id != &attempt.evaluation_id
        {
            return Err(BrachisError::Validation(format!(
                "evaluation_id mismatch: attempt '{}' belongs to '{}', got '{eval_id}'",
                attempt.attempt_id, attempt.evaluation_id
            )));
        }

        let effective_baseline_id = req.baseline_id.or(attempt.baseline_id);
        let requested_tier = req.requested_tier.unwrap_or(attempt.requested_tier);
        let mut effective_tier = req.effective_tier.unwrap_or(requested_tier);
        if requested_tier == EvalTier::Full
            && req.stage_reached.is_some_and(|st| st <= 2)
            && req.stop_reason.is_some()
        {
            effective_tier = EvalTier::Fast;
        }
        let receipt_key = req
            .request_id
            .clone()
            .unwrap_or_else(|| format!("rec_{}", Uuid::now_v7().simple()));

        // 2. Late / stale-lease / cancelled / superseded attempt -> audit-only archive (`Section 3.1`, `R07`, `R08`).
        let is_invalidated_cand = gov
            .trust_state
            .invalidated_candidates
            .contains(&attempt.candidate_id);
        let is_terminal_run = matches!(
            access.control.lifecycle_state,
            RunLifecycleState::Cancelled | RunLifecycleState::Completed
        );
        if access.stale_lease
            || is_terminal_run
            || is_invalidated_cand
            || other_settled
            || attempt.settled
        {
            let reason = if access.stale_lease {
                "stale_lease_epoch_archived_only"
            } else if other_settled || attempt.settled {
                "superseded_or_already_settled_evaluation"
            } else if is_invalidated_cand {
                "candidate_already_invalidated"
            } else {
                "run_already_terminated"
            };
            return self
                .persist_non_promoting_external_outcome(NonPromotingOutcomeCtx {
                    req: &req,
                    attempt: &attempt,
                    req_hash: &req_hash,
                    evidence_hash: &evidence_hash,
                    receipt_key: &receipt_key,
                    effective_baseline_id,
                    requested_tier,
                    effective_tier,
                    measurement_state: MeasurementLifecycleState::Invalid,
                    settled: false,
                    measurement_verdict: "late_audit_only",
                    promotion_verdict: "not_evaluated",
                    reasons: vec![reason.to_owned()],
                    event_type: "late_external_evidence_archived",
                })
                .await;
        }

        // 3. Paused run -> archive incoming evidence without running promotion (`Section 4.2`, `R06`).
        if access.control.lifecycle_state == RunLifecycleState::Paused {
            return self
                .persist_non_promoting_external_outcome(NonPromotingOutcomeCtx {
                    req: &req,
                    attempt: &attempt,
                    req_hash: &req_hash,
                    evidence_hash: &evidence_hash,
                    receipt_key: &receipt_key,
                    effective_baseline_id,
                    requested_tier,
                    effective_tier,
                    measurement_state: MeasurementLifecycleState::EvidencePending,
                    settled: false,
                    measurement_verdict: "evidence_pending",
                    promotion_verdict: "not_evaluated",
                    reasons: vec!["run_paused_evidence_archived_pending_resume".to_owned()],
                    event_type: "paused_external_evidence_archived",
                })
                .await;
        }

        // 4. Failed / TimedOut / Cancelled remote execution -> settle as failed execution (`score = None`).
        if req.job_status != ExternalJobState::Succeeded {
            let eval_status = match req.job_status {
                ExternalJobState::TimedOut => EvalStatus::TimedOut,
                _ => EvalStatus::Failed,
            };
            let err_msg = req
                .error_message
                .clone()
                .or_else(|| req.stop_reason.clone())
                .unwrap_or_else(|| format!("external job {}", req.job_status.as_str()));
            let mut report = EvalReport {
                candidate_id: attempt.candidate_id,
                status: eval_status,
                tier: effective_tier,
                primary_score: None,
                measurements: MeasurementTensor {
                    scalar_scores: req.scalar_scores.clone(),
                    per_task_scores: req.per_task_scores.clone(),
                    phase_breakdown_ms: req.phase_breakdown_ms.clone(),
                    compile_tax_ms: req.compile_tax_ms,
                    ..Default::default()
                },
                evidence: EvalEvidence {
                    raw_json: Some(req.raw_evidence.clone()),
                    ..Default::default()
                },
                integrity: IntegrityChecks {
                    ablation_unverified: true,
                    ..Default::default()
                },
                duration_ms: req.duration_ms,
                evaluated_at: Utc::now(),
                error_message: Some(err_msg.clone()),
            };
            report.set_tier_execution_metadata(
                requested_tier,
                req.stage_reached,
                effective_tier,
                req.stop_reason.clone(),
            );
            return self
                .commit_report_with_external_receipt(
                    &mut gov,
                    ExternalCommitReportCtx {
                        candidate_prog: &candidate_prog,
                        attempt: &attempt,
                        req: &req,
                        req_hash: &req_hash,
                        evidence_hash: &evidence_hash,
                        receipt_key: &receipt_key,
                        effective_baseline_id,
                        requested_tier,
                        report,
                        verified_exec_hash: None,
                        base_verdict: "execution_failed",
                        initial_reasons: vec![err_msg],
                    },
                )
                .await;
        }

        // 5. Succeeded job: check evidence completeness, protocol, pairing, and holdout auth BEFORE settling (`Section 3.1–3.2`, `R04`, `R11`).
        let is_seed_eval = candidate_prog.variation_op == Some(VariationOpKind::Seed)
            || (candidate_prog.parent_id.is_none() && gov.progress.total_evaluations == 0);
        let mut hold_reasons = Vec::new();

        if req.protocol_hash != attempt.protocol_hash {
            hold_reasons.push(format!(
                "protocol_mismatch: attempt bound to '{}', got '{}'",
                attempt.protocol_hash, req.protocol_hash
            ));
        }
        if let (Some(att_base), Some(req_base)) = (attempt.baseline_id, req.baseline_id)
            && att_base != req_base
        {
            hold_reasons.push(format!(
                "baseline_mismatch: attempt bound to baseline '{att_base}', got '{req_base}'"
            ));
        }
        if !is_seed_eval
            && gov.trusted_comparison_baseline().is_some()
            && effective_baseline_id.is_none()
        {
            hold_reasons.push(
                "missing_baseline_id: non-seed evaluation requires an explicit comparison baseline_id"
                    .to_owned(),
            );
        }
        if !req.primary_score.is_some_and(f64::is_finite) {
            hold_reasons
                .push("missing_or_non_finite_primary_score: primary_score is required".to_owned());
        }
        if matches!(effective_tier, EvalTier::Holdout | EvalTier::Final)
            && req
                .holdout_authorization_id
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
            hold_reasons.push(format!(
                "missing_holdout_authorization: tier '{}' requires explicit holdout_authorization_id",
                tier_name(effective_tier)
            ));
        }

        let cand_entries_raw = req.candidate_runtime_entries.as_deref().unwrap_or(&[]);
        if cand_entries_raw.is_empty() {
            hold_reasons.push(
                "missing_candidate_runtime_manifest: independent per-file candidate_runtime_entries are required (hash echo alone is insufficient)"
                    .to_owned(),
            );
        }
        if effective_baseline_id.is_some()
            && req
                .baseline_runtime_entries
                .as_deref()
                .is_none_or(<[ExternalManifestEntryWire]>::is_empty)
        {
            hold_reasons.push(
                "missing_baseline_runtime_manifest: independent per-file baseline_runtime_entries are required when baseline_id is bound"
                    .to_owned(),
            );
        }

        // Extract and validate paired / single-run samples (`Section 3.2`, `R04`, `R11`).
        let mut cand_samples = Vec::new();
        let mut base_samples = Vec::new();
        let mut invocation_ids = BTreeSet::new();

        if !req.paired_rounds.is_empty() {
            let mut seen_rounds = BTreeSet::new();
            let mut prev_round: Option<u32> = None;
            let exp_cand_str = attempt.candidate_id.to_string();
            let exp_base_str = effective_baseline_id.map(|b| b.to_string());

            for r in &req.paired_rounds {
                if let Some(ref r_cid) = r.candidate_id
                    && r_cid != &exp_cand_str
                {
                    hold_reasons.push(format!(
                        "paired_round_candidate_mismatch: round {} reported candidate_id '{r_cid}', expected '{exp_cand_str}'",
                        r.round_index
                    ));
                }
                if let (Some(exp_b), Some(r_bid)) =
                    (exp_base_str.as_deref(), r.baseline_id.as_deref())
                    && r_bid != exp_b
                {
                    hold_reasons.push(format!(
                        "paired_round_baseline_mismatch: round {} mixed baseline_id '{r_bid}', expected '{exp_b}'",
                        r.round_index
                    ));
                }
                if r.warmup {
                    continue;
                }
                if !seen_rounds.insert(r.round_index) {
                    hold_reasons.push(format!(
                        "duplicate_paired_round: round_index {} appeared multiple times",
                        r.round_index
                    ));
                }
                if let Some(prev) = prev_round
                    && r.round_index < prev
                {
                    hold_reasons.push(format!(
                        "out_of_order_paired_round: round_index {} followed {prev}",
                        r.round_index
                    ));
                }
                prev_round = Some(r.round_index);
                if !r.candidate_value.is_finite() {
                    hold_reasons.push(format!(
                        "non_finite_candidate_sample: round {}",
                        r.round_index
                    ));
                } else {
                    cand_samples.push(r.candidate_value);
                }
                if effective_baseline_id.is_some() {
                    match r.baseline_value {
                        Some(bv) if bv.is_finite() => base_samples.push(bv),
                        _ => hold_reasons.push(format!(
                            "missing_or_non_finite_baseline_sample: round {}",
                            r.round_index
                        )),
                    }
                }
                if let Some(ref inv) = r.invocation_id {
                    invocation_ids.insert(inv.clone());
                } else {
                    invocation_ids.insert(format!("cand_r{}", r.round_index));
                    if effective_baseline_id.is_some() {
                        invocation_ids.insert(format!("base_r{}", r.round_index));
                    }
                }
            }
        } else {
            if req.candidate_samples.is_empty() {
                hold_reasons.push(
                    "empty_sample_results: paired_rounds or candidate_samples must be non-empty"
                        .to_owned(),
                );
            } else if !req.candidate_samples.iter().all(|v| v.is_finite()) {
                hold_reasons
                    .push("non_finite_candidate_samples: all samples must be finite".to_owned());
            } else {
                cand_samples = req.candidate_samples.clone();
            }
            if effective_baseline_id.is_some() {
                if req.baseline_samples.is_empty() {
                    hold_reasons.push(
                        "missing_baseline_samples: baseline_samples required for paired comparison"
                            .to_owned(),
                    );
                } else if req.baseline_samples.len() != req.candidate_samples.len()
                    || !req.baseline_samples.iter().all(|v| v.is_finite())
                {
                    hold_reasons.push(
                        "misaligned_or_non_finite_baseline_samples: baseline_samples must match candidate_samples length"
                            .to_owned(),
                    );
                } else {
                    base_samples = req.baseline_samples.clone();
                }
            }
        }

        if cand_samples.is_empty() && hold_reasons.is_empty() {
            hold_reasons
                .push("empty_non_warmup_samples: zero non-warmup samples recorded".to_owned());
        }

        if !hold_reasons.is_empty() {
            return self
                .persist_non_promoting_external_outcome(NonPromotingOutcomeCtx {
                    req: &req,
                    attempt: &attempt,
                    req_hash: &req_hash,
                    evidence_hash: &evidence_hash,
                    receipt_key: &receipt_key,
                    effective_baseline_id,
                    requested_tier,
                    effective_tier,
                    measurement_state: MeasurementLifecycleState::EvidencePending,
                    settled: false,
                    measurement_verdict: "evidence_pending",
                    promotion_verdict: "not_evaluated",
                    reasons: hold_reasons,
                    event_type: "external_evidence_pending",
                })
                .await;
        }

        // 6. Verify candidate and baseline runtime manifests against frozen expectations (`Section 3.2`).
        let cand_ep = candidate_prog.entrypoint_path.as_deref();
        let parsed_cand_manifest = match parse_wire_manifest_entries(cand_entries_raw, cand_ep) {
            Ok(m) => m,
            Err(e) => {
                return self
                    .persist_non_promoting_external_outcome(NonPromotingOutcomeCtx {
                        req: &req,
                        attempt: &attempt,
                        req_hash: &req_hash,
                        evidence_hash: &evidence_hash,
                        receipt_key: &receipt_key,
                        effective_baseline_id,
                        requested_tier,
                        effective_tier,
                        measurement_state: MeasurementLifecycleState::Quarantined,
                        settled: false,
                        measurement_verdict: "quarantined",
                        promotion_verdict: "rejected",
                        reasons: vec![format!("invalid_candidate_manifest: {e}")],
                        event_type: "external_manifest_quarantined",
                    })
                    .await;
            }
        };

        let expected_cand_manifest: Option<ArtifactManifest> = candidate_prog
            .metadata
            .get("expected_execution_manifest")
            .and_then(|v| serde_json::from_value(v.clone()).ok());
        let cand_manifest_mismatch = if let Some(ref exp_mf) = expected_cand_manifest {
            match verify_runtime_manifest(
                exp_mf,
                req.candidate_runtime_hash.as_deref(),
                Some(&parsed_cand_manifest.entries),
            ) {
                ManifestVerificationVerdict::VerifiedMatch { .. } => None,
                ManifestVerificationVerdict::Mismatch {
                    expected_hash,
                    actual_hash,
                    diff_paths,
                } => Some(format!(
                    "candidate_runtime_manifest_mismatch: expected={expected_hash}, actual={actual_hash}, diff={diff_paths:?}"
                )),
                ManifestVerificationVerdict::UnverifiedEcho { reason, .. } => {
                    Some(format!("candidate_runtime_manifest_unverified: {reason}"))
                }
            }
        } else if parsed_cand_manifest.manifest_hash != attempt.expected_execution_hash {
            Some(format!(
                "candidate_execution_hash_mismatch: expected={}, actual={}",
                attempt.expected_execution_hash, parsed_cand_manifest.manifest_hash
            ))
        } else {
            None
        };

        if let Some(mismatch) = cand_manifest_mismatch {
            return self
                .persist_non_promoting_external_outcome(NonPromotingOutcomeCtx {
                    req: &req,
                    attempt: &attempt,
                    req_hash: &req_hash,
                    evidence_hash: &evidence_hash,
                    receipt_key: &receipt_key,
                    effective_baseline_id,
                    requested_tier,
                    effective_tier,
                    measurement_state: MeasurementLifecycleState::Quarantined,
                    settled: false,
                    measurement_verdict: "quarantined",
                    promotion_verdict: "rejected",
                    reasons: vec![mismatch],
                    event_type: "external_manifest_quarantined",
                })
                .await;
        }

        if let Some(bid) = effective_baseline_id {
            let Some(ref base_prog) = baseline_prog_opt else {
                return self
                    .persist_non_promoting_external_outcome(NonPromotingOutcomeCtx {
                        req: &req,
                        attempt: &attempt,
                        req_hash: &req_hash,
                        evidence_hash: &evidence_hash,
                        receipt_key: &receipt_key,
                        effective_baseline_id,
                        requested_tier,
                        effective_tier,
                        measurement_state: MeasurementLifecycleState::Quarantined,
                        settled: false,
                        measurement_verdict: "quarantined",
                        promotion_verdict: "rejected",
                        reasons: vec![format!("baseline_candidate_not_found: {bid}")],
                        event_type: "external_manifest_quarantined",
                    })
                    .await;
            };
            if gov.is_candidate_untrusted(bid) {
                return self
                    .persist_non_promoting_external_outcome(NonPromotingOutcomeCtx {
                        req: &req,
                        attempt: &attempt,
                        req_hash: &req_hash,
                        evidence_hash: &evidence_hash,
                        receipt_key: &receipt_key,
                        effective_baseline_id,
                        requested_tier,
                        effective_tier,
                        measurement_state: MeasurementLifecycleState::Quarantined,
                        settled: false,
                        measurement_verdict: "quarantined",
                        promotion_verdict: "rejected",
                        reasons: vec![format!(
                            "tainted_baseline_candidate: baseline {bid} is suspect or invalidated"
                        )],
                        event_type: "external_manifest_quarantined",
                    })
                    .await;
            }
            let base_raw = req.baseline_runtime_entries.as_deref().unwrap_or(&[]);
            let parsed_base =
                match parse_wire_manifest_entries(base_raw, base_prog.entrypoint_path.as_deref()) {
                    Ok(m) => m,
                    Err(e) => {
                        return self
                            .persist_non_promoting_external_outcome(NonPromotingOutcomeCtx {
                                req: &req,
                                attempt: &attempt,
                                req_hash: &req_hash,
                                evidence_hash: &evidence_hash,
                                receipt_key: &receipt_key,
                                effective_baseline_id,
                                requested_tier,
                                effective_tier,
                                measurement_state: MeasurementLifecycleState::Quarantined,
                                settled: false,
                                measurement_verdict: "quarantined",
                                promotion_verdict: "rejected",
                                reasons: vec![format!("invalid_baseline_manifest: {e}")],
                                event_type: "external_manifest_quarantined",
                            })
                            .await;
                    }
                };
            if let Some(exp_base_mf) = base_prog
                .metadata
                .get("expected_execution_manifest")
                .and_then(|v| serde_json::from_value::<ArtifactManifest>(v.clone()).ok())
            {
                if let ManifestVerificationVerdict::Mismatch {
                    expected_hash,
                    actual_hash,
                    diff_paths,
                } = verify_runtime_manifest(
                    &exp_base_mf,
                    req.baseline_runtime_hash.as_deref(),
                    Some(&parsed_base.entries),
                ) {
                    return self
                        .persist_non_promoting_external_outcome(NonPromotingOutcomeCtx {
                            req: &req,
                            attempt: &attempt,
                            req_hash: &req_hash,
                            evidence_hash: &evidence_hash,
                            receipt_key: &receipt_key,
                            effective_baseline_id,
                            requested_tier,
                            effective_tier,
                            measurement_state: MeasurementLifecycleState::Quarantined,
                            settled: false,
                            measurement_verdict: "quarantined",
                            promotion_verdict: "rejected",
                            reasons: vec![format!(
                                "baseline_runtime_manifest_mismatch: expected={expected_hash}, actual={actual_hash}, diff={diff_paths:?}"
                            )],
                            event_type: "external_manifest_quarantined",
                        })
                        .await;
                }
            } else if let Some(rep_bh) = req.baseline_runtime_hash.as_deref()
                && rep_bh != parsed_base.manifest_hash
            {
                return self
                    .persist_non_promoting_external_outcome(NonPromotingOutcomeCtx {
                        req: &req,
                        attempt: &attempt,
                        req_hash: &req_hash,
                        evidence_hash: &evidence_hash,
                        receipt_key: &receipt_key,
                        effective_baseline_id,
                        requested_tier,
                        effective_tier,
                        measurement_state: MeasurementLifecycleState::Quarantined,
                        settled: false,
                        measurement_verdict: "quarantined",
                        promotion_verdict: "rejected",
                        reasons: vec![format!(
                            "baseline_runtime_hash_mismatch: reported={rep_bh}, recomputed={}",
                            parsed_base.manifest_hash
                        )],
                        event_type: "external_manifest_quarantined",
                    })
                    .await;
            }
        }

        // 7. Independent correctness, determinism, and resource limit gates (`Section 3.2`).
        let mut compliance_fail_reasons = Vec::new();
        if req.correctness_passed == Some(false) {
            compliance_fail_reasons.push("correctness_gate_failed".to_owned());
        }
        if req.determinism_passed == Some(false) {
            compliance_fail_reasons.push("determinism_gate_failed".to_owned());
        }
        if req.resource_limits_passed == Some(false) {
            compliance_fail_reasons.push("resource_limit_gate_failed".to_owned());
        }

        let primary_score = req.primary_score.expect("checked finite above");
        let mut scalar_scores = req.scalar_scores.clone();
        scalar_scores
            .entry("combined_score".to_owned())
            .or_insert(primary_score);

        let mut sample_stats = BTreeMap::new();
        let c_stats = compute_sample_stats(&cand_samples);
        sample_stats.insert("samples".to_owned(), c_stats.clone());
        if !base_samples.is_empty() {
            sample_stats.insert("paired_candidate_samples".to_owned(), c_stats);
        }

        let mut raw_ev = if req.raw_evidence.is_object() {
            req.raw_evidence.clone()
        } else {
            serde_json::json!({ "payload": req.raw_evidence })
        };
        if let Some(obj) = raw_ev.as_object_mut() {
            obj.insert(
                "actual_execution_hash".to_owned(),
                Value::String(parsed_cand_manifest.manifest_hash.clone()),
            );
            obj.insert(
                "actual_execution_entries".to_owned(),
                serde_json::to_value(&parsed_cand_manifest.entries)?,
            );
            if !invocation_ids.is_empty() {
                obj.insert(
                    "evaluator_invocations".to_owned(),
                    serde_json::json!(invocation_ids.len()),
                );
            }
        }

        let eval_status = if compliance_fail_reasons.is_empty() {
            EvalStatus::Passed
        } else {
            EvalStatus::Rejected
        };
        let err_msg = if !compliance_fail_reasons.is_empty() {
            Some(compliance_fail_reasons.join("; "))
        } else {
            req.error_message.clone()
        };

        let mut report = EvalReport {
            candidate_id: attempt.candidate_id,
            status: eval_status,
            tier: effective_tier,
            primary_score: compliance_fail_reasons.is_empty().then_some(primary_score),
            measurements: MeasurementTensor {
                scalar_scores,
                per_task_scores: req.per_task_scores.clone(),
                sample_stats,
                paired_baseline_samples: base_samples,
                phase_breakdown_ms: req.phase_breakdown_ms.clone(),
                compile_tax_ms: req.compile_tax_ms,
                ..Default::default()
            },
            evidence: EvalEvidence {
                raw_json: Some(raw_ev),
                ..Default::default()
            },
            integrity: IntegrityChecks {
                null_model_delta: req.null_model_delta,
                ablation_unverified: req.null_model_delta.is_none(),
                ..Default::default()
            },
            duration_ms: req.duration_ms,
            evaluated_at: Utc::now(),
            error_message: err_msg,
        };
        report.set_tier_execution_metadata(
            requested_tier,
            req.stage_reached,
            effective_tier,
            req.stop_reason.clone(),
        );

        self.commit_report_with_external_receipt(
            &mut gov,
            ExternalCommitReportCtx {
                candidate_prog: &candidate_prog,
                attempt: &attempt,
                req: &req,
                req_hash: &req_hash,
                evidence_hash: &evidence_hash,
                receipt_key: &receipt_key,
                effective_baseline_id,
                requested_tier,
                report,
                verified_exec_hash: Some(parsed_cand_manifest.manifest_hash),
                base_verdict: "committed",
                initial_reasons: compliance_fail_reasons,
            },
        )
        .await
    }

    async fn persist_non_promoting_external_outcome(
        &self,
        ctx: NonPromotingOutcomeCtx<'_>,
    ) -> Result<ExternalResultReceipt> {
        let mut updated_att = ctx.attempt.clone();
        if ctx.req.job_id.is_some() {
            updated_att.job_id = ctx.req.job_id.clone();
        }
        updated_att.job_status = ctx.req.job_status;
        updated_att.baseline_id = ctx.effective_baseline_id;
        updated_att.stage_reached = ctx.req.stage_reached;
        updated_att.effective_tier = Some(ctx.effective_tier);
        updated_att.stop_reason = ctx
            .req
            .stop_reason
            .clone()
            .or_else(|| ctx.reasons.first().cloned());
        updated_att.measurement_state = ctx.measurement_state;
        updated_att.settled = ctx.settled;
        updated_att.updated_at = Utc::now();

        let trial_state = ctx.attempt.trial_id.map(|_| "pending".to_owned());
        let rid = self.run_id.clone();
        let exp_rev = ctx.req.expected_revision;
        let req_id_opt = ctx.req.request_id.clone();
        let caller_id = ctx.req.client_id.clone();
        let req_hash_owned = ctx.req_hash.to_owned();
        let ev_hash_owned = ctx.evidence_hash.to_owned();
        let rec_key_owned = ctx.receipt_key.to_owned();
        let meas_verdict_owned = ctx.measurement_verdict.to_owned();
        let promo_verdict_owned = ctx.promotion_verdict.to_owned();
        let ev_type_owned = ctx.event_type.to_owned();
        let proto_owned = ctx.req.protocol_hash.clone();
        let score_unit_owned = ctx.req.score_unit.clone();
        let linked_usage = ctx.req.linked_usage_ids.clone();
        let ablation_unv = ctx.req.null_model_delta.is_none();
        let stage_reached = ctx.req.stage_reached;
        let effective_baseline_id = ctx.effective_baseline_id;
        let requested_tier = ctx.requested_tier;
        let effective_tier = ctx.effective_tier;
        let reasons = ctx.reasons;
        let update_attempt_row = ctx.measurement_verdict != "late_audit_only";

        self.persistence
            .execute_tx(move |store, _| {
                let conn = store.connection();
                if let Some(ref r_id) = req_id_opt
                    && let Some(existing) =
                        lookup_or_verify_receipt(conn, &rid, r_id, &req_hash_owned)?
                {
                    let mut out: ExternalResultReceipt = serde_json::from_value(existing.response)?;
                    out.idempotent_replay = true;
                    return Ok(out);
                }
                let (new_rev, _) = check_and_advance_revision(conn, &rid, exp_rev)?;
                if update_attempt_row {
                    upsert_evaluation_attempt(conn, &updated_att)?;
                    update_attempt_settlement_refs(
                        conn,
                        &rid,
                        &updated_att.attempt_id,
                        &ev_hash_owned,
                        None,
                        &rec_key_owned,
                    )?;
                }

                let mut receipt = ExternalResultReceipt {
                    receipt_id: rec_key_owned.clone(),
                    request_id: req_id_opt.clone(),
                    engine_run_id: rid.as_str().to_owned(),
                    evaluation_id: updated_att.evaluation_id.clone(),
                    attempt_id: updated_att.attempt_id.clone(),
                    candidate_id: updated_att.candidate_id,
                    baseline_id: effective_baseline_id,
                    ticket_id: updated_att.ticket_id.clone(),
                    trial_id: updated_att.trial_id,
                    trial_state,
                    measurement_id: None,
                    protocol_hash: proto_owned,
                    evidence_hash: ev_hash_owned,
                    requested_tier: tier_name(requested_tier),
                    stage_reached,
                    effective_tier: tier_name(effective_tier),
                    primary_score: None,
                    score_unit: score_unit_owned,
                    ablation_unverified: ablation_unv,
                    measurement_verdict: meas_verdict_owned,
                    promotion_verdict: promo_verdict_owned,
                    reject_or_hold_reasons: reasons.clone(),
                    linked_usage_ids: linked_usage,
                    committed_revision: new_rev,
                    event_seq: 0,
                    idempotent_replay: false,
                };
                let ev_payload = serde_json::to_value(&receipt)?;
                let ev = append_run_event(
                    conn,
                    new_rev,
                    NewRunEvent {
                        run_id: &rid,
                        event_type: &ev_type_owned,
                        object_id: Some(&updated_att.attempt_id),
                        request_id: req_id_opt.as_deref(),
                        payload: &ev_payload,
                        reason: reasons.first().map(String::as_str),
                        operator: caller_id.as_deref(),
                    },
                )?;
                receipt.event_seq = ev.event_seq;
                insert_request_receipt(
                    conn,
                    &RequestReceiptRow {
                        run_id: rid,
                        request_id: rec_key_owned,
                        caller_id,
                        request_hash: req_hash_owned,
                        response: serde_json::to_value(&receipt)?,
                        committed_revision: new_rev,
                        created_at: Utc::now(),
                    },
                )?;
                Ok(receipt)
            })
            .await
    }

    async fn commit_report_with_external_receipt(
        &self,
        gov: &mut super::Governor,
        ctx: ExternalCommitReportCtx<'_>,
    ) -> Result<ExternalResultReceipt> {
        let bound_tpe_trial = if let Some(tid) = ctx.attempt.trial_id {
            self.persistence
                .list_tpe_trials(self.run_id.clone())
                .await?
                .into_iter()
                .find(|t| t.trial_id == tid)
        } else {
            None
        };
        let is_secondary_eval = ctx.candidate_prog.eval_report.is_some()
            || matches!(
                ctx.report.effective_eval_tier(),
                EvalTier::Holdout | EvalTier::Final
            );
        let trial_already_settled = bound_tpe_trial
            .as_ref()
            .is_some_and(|t| t.state == EvalStatus::Passed && t.score.is_some());
        let bind_tpe_to_proposal = !is_secondary_eval && !trial_already_settled;
        let mut metadata = ctx.candidate_prog.metadata.clone();
        if !bind_tpe_to_proposal {
            metadata.remove("tpe_trial_id");
        }
        if let Some(bid) = ctx.effective_baseline_id {
            metadata.insert(
                "paired_baseline_id".to_owned(),
                Value::String(bid.to_string()),
            );
        }
        let proposal = Proposal {
            id: ctx.candidate_prog.id,
            parent_id: ctx.candidate_prog.parent_id,
            secondary_parent_ids: ctx.candidate_prog.secondary_parent_ids.clone(),
            island_id: ctx.candidate_prog.island_id,
            variation_op: ctx
                .candidate_prog
                .variation_op
                .unwrap_or(VariationOpKind::Manual),
            proposed_code: ctx.candidate_prog.code.clone(),
            diff_patch: None,
            rationale: ctx.candidate_prog.changes_description.clone(),
            thought: metadata
                .get("thought")
                .and_then(Value::as_str)
                .map(str::to_owned),
            model: None,
            cost_usd: None,
            latency_ms: Some(ctx.req.duration_ms),
            tpe_trial: if bind_tpe_to_proposal {
                bound_tpe_trial
            } else {
                None
            },
            candidate_files: ctx.candidate_prog.candidate_files.clone(),
            entrypoint_path: ctx.candidate_prog.entrypoint_path.clone(),
            paradigm: ctx.candidate_prog.paradigm.clone(),
            search_mode: ctx.candidate_prog.search_mode,
            ticket_id: ctx.attempt.ticket_id.clone(),
            branch_index: ctx.candidate_prog.branch_index,
            mcts_node_id: metadata
                .get("mcts_node_id")
                .and_then(Value::as_u64)
                .map(|v| v as usize),
            tpe_trial_id: if bind_tpe_to_proposal {
                ctx.attempt.trial_id
            } else {
                None
            },
            tokens_used: ctx.candidate_prog.tokens_used,
            require_structural_change: false,
            metadata,
        };

        let run_id_str = self.run_id.as_str().to_owned();
        let att_base = ctx.attempt.clone();
        let job_id_opt = ctx
            .req
            .job_id
            .clone()
            .or_else(|| ctx.attempt.job_id.clone());
        let job_status = ctx.req.job_status;
        let stage_reached = ctx.req.stage_reached;
        let stop_reason = ctx.req.stop_reason.clone();
        let exp_rev = ctx.req.expected_revision;
        let req_id_opt = ctx.req.request_id.clone();
        let caller_id = ctx.req.client_id.clone();
        let req_hash_owned = ctx.req_hash.to_owned();
        let ev_hash_owned = ctx.evidence_hash.to_owned();
        let rec_key_owned = ctx.receipt_key.to_owned();
        let proto_owned = ctx.req.protocol_hash.clone();
        let score_unit_owned = ctx.req.score_unit.clone();
        let linked_usage = ctx.req.linked_usage_ids.clone();
        let base_verdict_owned = ctx.base_verdict.to_owned();
        let effective_baseline_id = ctx.effective_baseline_id;
        let requested_tier = ctx.requested_tier;
        let verified_exec_hash = ctx.verified_exec_hash;
        let initial_reasons = ctx.initial_reasons;
        let shared_receipt = std::sync::Arc::new(std::sync::Mutex::new(None));
        let shared_receipt_cl = std::sync::Arc::clone(&shared_receipt);

        let builder: SettlementBuilder =
            Box::new(move |prog, final_rep, decision, acceptance, _| {
                let reason_text = match decision {
                    GateDecision::Accept { reason, .. }
                    | GateDecision::Reject { reason, .. }
                    | GateDecision::Defer { reason, .. }
                    | GateDecision::Rollback { reason, .. } => reason.clone(),
                };
                let is_retest = prog
                    .metadata
                    .get("is_artifact_retest")
                    .and_then(Value::as_bool)
                    == Some(true);
                let is_guard_blocked = prog
                    .metadata
                    .get("promotion_blocked_by_regression")
                    .and_then(Value::as_bool)
                    == Some(true);
                let is_inconclusive = matches!(decision, GateDecision::Defer { .. })
                    || reason_text.starts_with("insufficient_evidence:")
                    || reason_text.starts_with("invalid_pairing:");

                let (meas_verdict, promo_verdict) = if base_verdict_owned == "execution_failed" {
                    ("execution_failed".to_owned(), "rejected".to_owned())
                } else if !acceptance.valid_measurement {
                    ("rejected_invalid".to_owned(), "rejected".to_owned())
                } else if is_retest {
                    (
                        "artifact_retest".to_owned(),
                        "not_promoted_retest".to_owned(),
                    )
                } else if acceptance.champion_promoted {
                    ("committed".to_owned(), "promoted_champion".to_owned())
                } else if is_guard_blocked && acceptance.stepping_stone_admitted {
                    (
                        "specialist_archived".to_owned(),
                        "archived_distribution_specialist".to_owned(),
                    )
                } else if is_inconclusive {
                    (
                        "measured_inconclusive".to_owned(),
                        "inconclusive".to_owned(),
                    )
                } else if acceptance.stepping_stone_admitted {
                    ("committed".to_owned(), "admitted_stepping_stone".to_owned())
                } else {
                    ("committed".to_owned(), "rejected".to_owned())
                };

                let mut reasons = initial_reasons;
                if !acceptance.champion_promoted && !reason_text.is_empty() {
                    reasons.push(reason_text);
                }

                let valid_score = acceptance
                    .valid_measurement
                    .then_some(final_rep.primary_score)
                    .flatten()
                    .filter(|s| s.is_finite());
                let trial_state = att_base.trial_id.map(|_| {
                    if valid_score.is_some() {
                        "passed".to_owned()
                    } else if job_status == ExternalJobState::TimedOut {
                        "timed_out".to_owned()
                    } else {
                        "rejected".to_owned()
                    }
                });
                let att_suffix = att_base
                    .attempt_id
                    .strip_prefix("att_")
                    .unwrap_or(&att_base.attempt_id);
                let measurement_id = Some(format!("meas_{att_suffix}"));

                let mut settled_att = att_base;
                settled_att.job_id = job_id_opt;
                settled_att.job_status = job_status;
                settled_att.baseline_id = effective_baseline_id;
                settled_att.actual_execution_hash = verified_exec_hash;
                settled_att.manifest_verified = settled_att.actual_execution_hash.is_some();
                settled_att.is_retest = is_retest;
                settled_att.stage_reached = stage_reached;
                settled_att.effective_tier = Some(final_rep.effective_eval_tier());
                settled_att.stop_reason = stop_reason;
                settled_att.measurement_state = if acceptance.valid_measurement {
                    MeasurementLifecycleState::Valid
                } else {
                    MeasurementLifecycleState::Invalid
                };
                settled_att.settled = true;
                settled_att.evidence = serde_json::json!({
                    "primary_score": valid_score,
                    "measurement_verdict": meas_verdict,
                    "promotion_verdict": promo_verdict,
                });
                settled_att.updated_at = Utc::now();

                let template = ExternalResultReceipt {
                    receipt_id: rec_key_owned.clone(),
                    request_id: req_id_opt,
                    engine_run_id: run_id_str,
                    evaluation_id: settled_att.evaluation_id.clone(),
                    attempt_id: settled_att.attempt_id.clone(),
                    candidate_id: prog.id,
                    baseline_id: effective_baseline_id,
                    ticket_id: settled_att.ticket_id.clone(),
                    trial_id: settled_att.trial_id,
                    trial_state,
                    measurement_id: measurement_id.clone(),
                    protocol_hash: proto_owned,
                    evidence_hash: ev_hash_owned.clone(),
                    requested_tier: tier_name(requested_tier),
                    stage_reached,
                    effective_tier: tier_name(final_rep.effective_eval_tier()),
                    primary_score: valid_score,
                    score_unit: score_unit_owned,
                    ablation_unverified: final_rep.integrity.ablation_unverified,
                    measurement_verdict: meas_verdict,
                    promotion_verdict: promo_verdict,
                    reject_or_hold_reasons: reasons,
                    linked_usage_ids: linked_usage,
                    committed_revision: 0,
                    event_seq: 0,
                    idempotent_replay: false,
                };
                let template_val =
                    serde_json::to_value(&template).unwrap_or(serde_json::Value::Null);
                if let Ok(mut slot) = shared_receipt_cl.lock() {
                    *slot = Some(template);
                }

                LedgerSettlementCommit {
                    expected_revision: exp_rev,
                    attempt_row: Some(settled_att.clone()),
                    evidence_hash: Some(ev_hash_owned),
                    measurement_id,
                    receipt_id_for_attempt: Some(rec_key_owned.clone()),
                    event_type: Some("external_result_committed".to_owned()),
                    event_object_id: Some(settled_att.attempt_id),
                    event_payload: Some(template_val.clone()),
                    request_receipt: Some(PendingReceiptCommit {
                        request_id: rec_key_owned,
                        caller_id,
                        request_hash: req_hash_owned,
                        response_template: template_val,
                    }),
                }
            });

        let (_commit_res, bundle_rec) = gov
            .commit_evaluated_with_settlement(
                proposal,
                PreGateVerdict::Pass,
                None,
                ctx.report,
                Some(builder),
            )
            .await?;

        let mut final_receipt = shared_receipt
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .ok_or_else(|| {
                BrachisError::Internal("external settlement receipt template missing".to_owned())
            })?;
        final_receipt.committed_revision = bundle_rec.committed_revision;
        final_receipt.event_seq = bundle_rec.run_event_seq;
        Ok(final_receipt)
    }
}
