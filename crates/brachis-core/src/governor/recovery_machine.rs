//! Machine-readable recovery snapshot (`brachis_recovery_state`), write-lease arbitration,
//! external job reconciliation, mechanism-aware failure retrieval, and deterministic
//! next-action state machine (`Section 5.1–5.3`, `E05–E09`, `E13`).

use std::collections::BTreeSet;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::code::params::is_valid_param_identifier;
use crate::error::{BrachisError, Result};
use crate::eval::contract::runtime_process_identity;
use crate::eval::manifest::{CONTRACT_VERSION, engine_build_id, sha256_hex};
use crate::model::{CandidateId, EvalStatus, EvalTier, RunId, TpeTrial};
use crate::storage::sqlite::InsightHistoryRow;
use crate::storage::sqlite_external::{
    WriteAccessCategory, WriteAccessRequest, adopt_in_flight_attempts,
    assert_pinned_snapshot_revision, find_active_or_settled_attempt_for_eval,
    get_run_external_binding, semantic_request_hash, set_run_external_binding,
    verify_run_write_access,
};
use crate::storage::sqlite_ledger::{
    CostBasis, EvaluationAttemptRow, ExternalJobState, LeaseClaimOutcome,
    MeasurementLifecycleState, NewRunEvent, RequestReceiptRow, RunLifecycleState, UsageEventRow,
    UsageLedgerSummary, append_run_event, check_and_advance_revision, claim_write_lease,
    insert_request_receipt, list_evaluation_attempts, list_pending_outbox, list_run_events_since,
    lookup_or_verify_receipt, record_usage_event_idempotent, set_run_lifecycle_state,
    summarize_usage_events, upsert_evaluation_attempt,
};

use super::EngineHandle;

/// Deterministic next action prescribed by the recovery state machine (`Section 5.1–5.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NextRecoveryAction {
    /// Wait in read-only mode because another live client holds the active write lease (`E07`).
    ReadOnlyWaitLease,
    /// Review and resolve a suspect/mismatched champion measurement before continuing (`E04`, `5.3`).
    ReviewSuspectMeasurement,
    /// Query or reconcile an external job whose status is `running` or `unknown` (`E08`, `5.3`).
    ReconcileExternalJob,
    /// Collect and settle a finished attempt that has not yet been closed (`5.2`).
    CollectSettledAttempt,
    /// Dispatch a frozen prepared evaluation using its existing `evaluation_id` (`5.3`).
    DispatchPreparedEvaluation,
    /// Close a malformed/invalid pending TPE trial before continuing (`5.3`, `E15`).
    CloseInvalidTrial,
    /// Apply a valid pending TPE trial (`trial_id`) without requesting a duplicate trial (`E06`, `5.3`).
    ApplyPendingTrial,
    /// Complete an already-issued active ticket without issuing a new ticket (`E05`).
    CompleteActiveTicket,
    /// Organize existing results only because budget is exhausted or paused (`5.1`).
    OrganizeResultsOnly,
    /// Safe to request a new task ticket (`5.2`).
    RequestTicket,
}

impl NextRecoveryAction {
    /// Canonical snake_case action label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnlyWaitLease => "read_only_wait_lease",
            Self::ReviewSuspectMeasurement => "review_suspect_measurement",
            Self::ReconcileExternalJob => "reconcile_external_job",
            Self::CollectSettledAttempt => "collect_settled_attempt",
            Self::DispatchPreparedEvaluation => "dispatch_prepared_evaluation",
            Self::CloseInvalidTrial => "close_invalid_trial",
            Self::ApplyPendingTrial => "apply_trial",
            Self::CompleteActiveTicket => "complete_active_ticket",
            Self::OrganizeResultsOnly => "organize_existing_results",
            Self::RequestTicket => "request_ticket",
        }
    }
}

/// Read-only query options for [`EngineHandle::recovery_state`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecoveryStateQuery {
    pub after_event_seq: u64,
    pub client_id: Option<String>,
    pub mechanism_query: Option<String>,
    pub parent_id_filter: Option<CandidateId>,
    pub page_limit: usize,
    pub insight_offset: usize,
    #[serde(default)]
    pub expected_snapshot_revision: Option<u64>,
}

/// Identity field group in [`RecoveryStateSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryIdentityGroup {
    pub contract_version: u32,
    pub run_id: RunId,
    pub revision: u64,
    pub last_event_seq: u64,
    pub engine_build_id: String,
    pub config_hash: String,
    pub protocol_hash: String,
    pub lifecycle_state: RunLifecycleState,
    pub read_only_mode: bool,
    #[serde(default)]
    pub execution_mode: String,
    #[serde(default)]
    pub external_run_id: Option<String>,
    #[serde(default)]
    pub competition_id: Option<String>,
    #[serde(default)]
    pub process_instance_id: String,
    #[serde(default)]
    pub executable_sha256: Option<String>,
}

/// In-flight work field group in [`RecoveryStateSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryInFlightGroup {
    pub active_ticket_ids: Vec<String>,
    #[serde(default)]
    pub frozen_unprepared_candidates: Vec<CandidateId>,
    pub prepared_attempts: Vec<EvaluationAttemptRow>,
    pub running_or_unknown_attempts: Vec<EvaluationAttemptRow>,
    pub pending_valid_trials: Vec<TpeTrial>,
    pub invalid_pending_trials: Vec<TpeTrial>,
    pub lease_owner: Option<String>,
    pub lease_epoch: u64,
    #[serde(default)]
    pub lease_expires_at: Option<String>,
    pub has_write_lease: bool,
}

/// Completed-but-unprocessed field group in [`RecoveryStateSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryUnprocessedGroup {
    pub unsettled_completed_attempts: Vec<EvaluationAttemptRow>,
    pub suspect_candidates: Vec<CandidateId>,
    pub needs_retest_candidates: Vec<CandidateId>,
    pub pending_outbox_count: usize,
    pub delta_events: Vec<crate::storage::RunEventRow>,
}

/// Mechanism-matched historical failure or insight entry (`Section 5.1`, `E06`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchedHistoricalFailure {
    pub source_kind: String,
    pub object_id: String,
    pub paradigm: Option<String>,
    pub summary: String,
    pub avoid_patterns: Vec<String>,
    pub match_reasons: Vec<String>,
}

/// Judgment basis field group in [`RecoveryStateSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryJudgmentGroup {
    pub verified_champion_id: Option<CandidateId>,
    pub verified_champion_score: Option<f64>,
    pub comparison_baseline_id: Option<CandidateId>,
    pub comparison_baseline_score: Option<f64>,
    pub distribution_specialists: Vec<CandidateId>,
    pub matched_failures: Vec<MatchedHistoricalFailure>,
    #[serde(default)]
    pub paradigm_attempts: Vec<crate::model::ParadigmAttempt>,
}

/// Resource & budget accounting field group in [`RecoveryStateSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryResourceGroup {
    pub pause_reason: Option<String>,
    pub usage: UsageLedgerSummary,
    pub max_cost_usd: Option<f64>,
    pub remaining_budget_usd: Option<f64>,
    #[serde(default)]
    pub max_authorized_trials: Option<u64>,
    #[serde(default)]
    pub consumed_or_pending_trials: u64,
    pub budget_authorized: bool,
}

/// Actionable next-step prescription in [`RecoveryStateSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryNextStepGroup {
    pub next_action: NextRecoveryAction,
    pub target_object_id: Option<String>,
    pub preconditions: Vec<String>,
    pub reason: String,
    pub allowed_actions: Vec<String>,
    pub forbidden_actions: Vec<String>,
    pub expected_revision: u64,
}

/// Pagination cursors attached to [`RecoveryStateSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryCursors {
    #[serde(default)]
    pub pinned_revision: u64,
    pub next_event_seq: u64,
    pub has_more_events: bool,
    pub insights_total: usize,
    pub next_insight_offset: usize,
    pub has_more_insights: bool,
}

/// Complete machine-readable recovery snapshot (`brachis_recovery_state`, `Section 5.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryStateSnapshot {
    pub identity: RecoveryIdentityGroup,
    pub in_flight: RecoveryInFlightGroup,
    pub unprocessed: RecoveryUnprocessedGroup,
    pub judgment: RecoveryJudgmentGroup,
    pub resources: RecoveryResourceGroup,
    pub next_step: RecoveryNextStepGroup,
    pub cursors: RecoveryCursors,
}

/// Request to prepare and freeze an evaluation attempt before dispatch (`Section 2.1`, `3.2`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrepareAttemptRequest {
    pub request_id: Option<String>,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
    pub expected_revision: Option<u64>,
    pub evaluation_id: Option<String>,
    pub ticket_id: Option<String>,
    pub candidate_id: CandidateId,
    pub baseline_id: Option<CandidateId>,
    pub trial_id: Option<u64>,
    pub source_hash: String,
    pub build_hash: Option<String>,
    pub expected_execution_hash: String,
    pub protocol_hash: String,
    pub requested_tier: EvalTier,
}

/// Request to bind an external remote job ID or update job execution status (`Section 2.1`, `E08`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconcileJobRequest {
    pub request_id: Option<String>,
    #[serde(default)]
    pub client_id: Option<String>,
    pub expected_revision: Option<u64>,
    pub attempt_id: String,
    pub job_id: Option<String>,
    pub lease_epoch: Option<u64>,
    pub job_status: ExternalJobState,
    pub actual_execution_hash: Option<String>,
    pub manifest_verified: Option<bool>,
    pub stage_reached: Option<u32>,
    pub effective_tier: Option<EvalTier>,
    pub stop_reason: Option<String>,
    pub settle: bool,
    #[serde(default)]
    pub evidence: serde_json::Value,
}

/// Extended options for [`EngineHandle::claim_write_lease_with_options`] (`R08`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimLeaseRequest {
    pub request_id: Option<String>,
    pub client_id: String,
    pub ttl_secs: i64,
    pub force_takeover: bool,
    #[serde(default)]
    pub adopt_in_flight: bool,
}

/// Receipt returned by [`EngineHandle::claim_write_lease_with_options`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimLeaseReceipt {
    pub outcome: LeaseClaimOutcome,
    pub adopted_attempt_ids: Vec<String>,
    pub idempotent_replay: bool,
}

/// Request payload for explicit run lifecycle transitions (`pause`, `resume`, `drain`, `cancel`, `complete`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetLifecycleRequest {
    pub request_id: Option<String>,
    pub client_id: Option<String>,
    pub lease_epoch: Option<u64>,
    pub expected_revision: Option<u64>,
    pub state: RunLifecycleState,
    pub reason: Option<String>,
    pub max_authorized_trials: Option<u64>,
    pub max_authorized_tickets: Option<u64>,
}

/// Receipt returned by [`EngineHandle::set_lifecycle_with_options`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetLifecycleReceipt {
    pub lifecycle_state: RunLifecycleState,
    pub pause_reason: Option<String>,
    pub committed_revision: u64,
    pub event_seq: u64,
    pub idempotent_replay: bool,
}

/// Outcome returned when reconciling or updating an external evaluation attempt (`E07`, `E08`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconcileJobOutcome {
    pub attempt: EvaluationAttemptRow,
    pub stale_lease_archived: bool,
    pub committed_revision: u64,
    pub idempotent_replay: bool,
}

/// Input payload for recording external or internal model/compute usage (`Section 6.3`, `E13`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordUsageRequest {
    pub request_id: Option<String>,
    pub usage_id: String,
    pub source: String,
    pub candidate_id: Option<CandidateId>,
    pub attempt_id: Option<String>,
    pub model: Option<String>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub actual_cost_usd: Option<f64>,
    pub list_cost_usd: Option<f64>,
    pub cost_basis: Option<CostBasis>,
    pub missing_reason: Option<String>,
    pub execution_ms: Option<u64>,
    pub credibility: Option<String>,
}

/// Receipt returned by [`EngineHandle::record_usage`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordUsageReceipt {
    pub run_id: RunId,
    pub usage_id: String,
    pub newly_recorded: bool,
    pub resolved_cost_basis: CostBasis,
    pub summary: UsageLedgerSummary,
}

impl EngineHandle {
    /// Claims or renews an exclusive write lease for `client_id` (`Section 5.2`, `E07`).
    pub async fn claim_write_lease(
        &self,
        client_id: String,
        ttl_secs: i64,
        force_takeover: bool,
    ) -> Result<LeaseClaimOutcome> {
        Ok(self
            .claim_write_lease_with_options(ClaimLeaseRequest {
                request_id: None,
                client_id,
                ttl_secs,
                force_takeover,
                adopt_in_flight: false,
            })
            .await?
            .outcome)
    }

    /// Claims, renews, or explicitly takes over the run write lease, optionally adopting verified
    /// in-flight attempts into the new epoch (`Section 4.1`, `R08`).
    pub async fn claim_write_lease_with_options(
        &self,
        req: ClaimLeaseRequest,
    ) -> Result<ClaimLeaseReceipt> {
        let req_hash = semantic_request_hash(&serde_json::json!({
            "adopt_in_flight": req.adopt_in_flight,
            "client_id": req.client_id,
            "force_takeover": req.force_takeover,
            "operation": "claim_lease",
            "run_id": self.run_id.as_str(),
            "ttl_secs": req.ttl_secs,
        }));
        let rid = self.run_id.clone();
        self.persistence
            .execute_tx(move |store, _| {
                let conn = store.connection();
                if let Some(ref req_id) = req.request_id
                    && let Some(rec) = lookup_or_verify_receipt(conn, &rid, req_id, &req_hash)?
                {
                    let mut out: ClaimLeaseReceipt = serde_json::from_value(rec.response)?;
                    out.idempotent_replay = true;
                    return Ok(out);
                }
                let outcome = claim_write_lease(
                    conn,
                    &rid,
                    &req.client_id,
                    req.ttl_secs,
                    req.force_takeover,
                )?;
                let mut adopted = Vec::new();
                if outcome.granted {
                    if req.adopt_in_flight {
                        adopted = adopt_in_flight_attempts(
                            conn,
                            &rid,
                            &req.client_id,
                            outcome.lease_epoch,
                            outcome.revision,
                            None,
                            req.request_id.as_deref(),
                        )?;
                    }
                    let ev_payload = serde_json::json!({
                        "lease_owner": outcome.active_owner,
                        "lease_epoch": outcome.lease_epoch,
                        "expires_at": outcome.expires_at,
                        "force_takeover": req.force_takeover,
                        "adopted_attempts": adopted,
                    });
                    let _ev = append_run_event(
                        conn,
                        outcome.revision,
                        NewRunEvent {
                            run_id: &rid,
                            event_type: if req.force_takeover {
                                "lease_taken_over"
                            } else {
                                "lease_claimed"
                            },
                            object_id: Some(&req.client_id),
                            request_id: req.request_id.as_deref(),
                            payload: &ev_payload,
                            reason: None,
                            operator: Some(&req.client_id),
                        },
                    )?;
                }
                let receipt = ClaimLeaseReceipt {
                    outcome,
                    adopted_attempt_ids: adopted,
                    idempotent_replay: false,
                };
                if let Some(req_id) = req.request_id {
                    insert_request_receipt(
                        conn,
                        &RequestReceiptRow {
                            run_id: rid,
                            request_id: req_id,
                            caller_id: Some(req.client_id),
                            request_hash: req_hash,
                            response: serde_json::to_value(&receipt)?,
                            committed_revision: receipt.outcome.revision,
                            created_at: Utc::now(),
                        },
                    )?;
                }
                Ok(receipt)
            })
            .await
    }

    /// Explicitly adopts a verified in-flight external attempt into the active lease epoch (`R08`).
    pub async fn adopt_in_flight_attempt(
        &self,
        attempt_id: Option<String>,
        client_id: String,
        lease_epoch: Option<u64>,
        request_id: Option<String>,
    ) -> Result<Vec<String>> {
        let rid = self.run_id.clone();
        self.persistence
            .execute_tx(move |store, _| {
                let conn = store.connection();
                let access = verify_run_write_access(
                    conn,
                    &rid,
                    &WriteAccessRequest {
                        category: Some(WriteAccessCategory::ControlOrReview),
                        caller_id: Some(&client_id),
                        lease_epoch,
                        expected_revision: None,
                        has_suspect_measurements: false,
                    },
                )?;
                let (new_rev, active_ep) = check_and_advance_revision(conn, &rid, None)?;
                adopt_in_flight_attempts(
                    conn,
                    &rid,
                    &client_id,
                    active_ep.max(access.control.lease_epoch),
                    new_rev,
                    attempt_id.as_deref(),
                    request_id.as_deref(),
                )
            })
            .await
    }

    /// Transitions the persisted run lifecycle state (e.g. `Reconciling`, `Paused`, `Running`).
    pub async fn set_lifecycle_state(
        &self,
        state: RunLifecycleState,
        pause_reason: Option<String>,
    ) -> Result<u64> {
        Ok(self
            .set_lifecycle_with_options(SetLifecycleRequest {
                request_id: None,
                client_id: None,
                lease_epoch: None,
                expected_revision: None,
                state,
                reason: pause_reason,
                max_authorized_trials: None,
                max_authorized_tickets: None,
            })
            .await?
            .committed_revision)
    }

    /// Transitions run lifecycle (`Paused`, `Running`, `Draining`, `Cancelled`, `Completed`)
    /// and/or updates authorized trial/ticket caps with lease and receipt guarantees (`R06`, `R13`).
    pub async fn set_lifecycle_with_options(
        &self,
        req: SetLifecycleRequest,
    ) -> Result<SetLifecycleReceipt> {
        let req_hash = semantic_request_hash(&serde_json::json!({
            "max_authorized_tickets": req.max_authorized_tickets,
            "max_authorized_trials": req.max_authorized_trials,
            "operation": "set_lifecycle",
            "reason": req.reason,
            "run_id": self.run_id.as_str(),
            "state": req.state.as_str(),
        }));
        let rid = self.run_id.clone();
        self.persistence
            .execute_tx(move |store, _| {
                let conn = store.connection();
                if let Some(ref req_id) = req.request_id
                    && let Some(rec) = lookup_or_verify_receipt(conn, &rid, req_id, &req_hash)?
                {
                    let mut out: SetLifecycleReceipt = serde_json::from_value(rec.response)?;
                    out.idempotent_replay = true;
                    return Ok(out);
                }
                let access = verify_run_write_access(
                    conn,
                    &rid,
                    &WriteAccessRequest {
                        category: Some(WriteAccessCategory::ControlOrReview),
                        caller_id: req.client_id.as_deref(),
                        lease_epoch: req.lease_epoch,
                        expected_revision: req.expected_revision,
                        has_suspect_measurements: false,
                    },
                )?;
                let ctrl = set_run_lifecycle_state(conn, &rid, req.state, req.reason.as_deref())?;
                if req.max_authorized_trials.is_some() || req.max_authorized_tickets.is_some() {
                    let mut binding = access.binding;
                    if req.max_authorized_trials.is_some() {
                        binding.max_authorized_trials = req.max_authorized_trials;
                    }
                    if req.max_authorized_tickets.is_some() {
                        binding.max_authorized_tickets = req.max_authorized_tickets;
                    }
                    set_run_external_binding(conn, &rid, &binding)?;
                }
                let mut out = SetLifecycleReceipt {
                    lifecycle_state: ctrl.lifecycle_state,
                    pause_reason: ctrl.pause_reason,
                    committed_revision: ctrl.revision,
                    event_seq: 0,
                    idempotent_replay: false,
                };
                let ev_payload = serde_json::to_value(&out)?;
                let ev = append_run_event(
                    conn,
                    ctrl.revision,
                    NewRunEvent {
                        run_id: &rid,
                        event_type: "lifecycle_changed",
                        object_id: Some(ctrl.lifecycle_state.as_str()),
                        request_id: req.request_id.as_deref(),
                        payload: &ev_payload,
                        reason: req.reason.as_deref(),
                        operator: req.client_id.as_deref(),
                    },
                )?;
                out.event_seq = ev.event_seq;
                if let Some(req_id) = req.request_id {
                    insert_request_receipt(
                        conn,
                        &RequestReceiptRow {
                            run_id: rid,
                            request_id: req_id,
                            caller_id: req.client_id,
                            request_hash: req_hash,
                            response: serde_json::to_value(&out)?,
                            committed_revision: ctrl.revision,
                            created_at: Utc::now(),
                        },
                    )?;
                }
                Ok(out)
            })
            .await
    }

    /// Prepares and persists a frozen [`EvaluationAttemptRow`] prior to external dispatch (`Section 2.2–2.3`, `R02`, `R07`).
    pub async fn prepare_evaluation_attempt(
        &self,
        req: PrepareAttemptRequest,
    ) -> Result<EvaluationAttemptRow> {
        let tier_str = format!("{:?}", req.requested_tier).to_ascii_lowercase();
        let req_hash = semantic_request_hash(&serde_json::json!({
            "baseline_id": req.baseline_id,
            "build_hash": req.build_hash,
            "candidate_id": req.candidate_id,
            "evaluation_id": req.evaluation_id,
            "expected_execution_hash": req.expected_execution_hash,
            "operation": "prepare_attempt",
            "protocol_hash": req.protocol_hash,
            "requested_tier": tier_str,
            "run_id": self.run_id.as_str(),
            "source_hash": req.source_hash,
            "ticket_id": req.ticket_id,
            "trial_id": req.trial_id,
        }));
        if let Some(ref req_id) = req.request_id {
            let rid = self.run_id.clone();
            let req_id_cl = req_id.clone();
            let req_hash_cl = req_hash.clone();
            if let Some(rec) = self
                .persistence
                .query_store(move |s, _| {
                    lookup_or_verify_receipt(s.connection(), &rid, &req_id_cl, &req_hash_cl)
                })
                .await?
            {
                return Ok(serde_json::from_value(rec.response)?);
            }
        }
        let (has_suspect, base_untrusted) = {
            let gov = self.inner.lock().await;
            (
                !gov.trust_state.suspect_candidates.is_empty(),
                req.baseline_id
                    .is_some_and(|b| gov.is_candidate_untrusted(b)),
            )
        };
        if base_untrusted {
            return Err(BrachisError::InvalidState(format!(
                "tainted_baseline_candidate: baseline {:?} is marked suspect or invalidated",
                req.baseline_id
            )));
        }

        let rid = self.run_id.clone();
        self.persistence
            .execute_tx(move |store, state_dir| {
                let conn = store.connection();
                if let Some(ref req_id) = req.request_id
                    && let Some(rec) = lookup_or_verify_receipt(conn, &rid, req_id, &req_hash)?
                {
                    return Ok(serde_json::from_value(rec.response)?);
                }
                let access = verify_run_write_access(
                    conn,
                    &rid,
                    &WriteAccessRequest {
                        category: Some(WriteAccessCategory::ResearchMutation),
                        caller_id: req.client_id.as_deref(),
                        lease_epoch: req.lease_epoch,
                        expected_revision: req.expected_revision,
                        has_suspect_measurements: has_suspect,
                    },
                )?;

                if access.binding.execution_mode.is_external() {
                    let blobs = crate::storage::BlobStore::for_run_lazy(state_dir, &rid);
                    if store.get_candidate(req.candidate_id, Some(&blobs))?.is_none() {
                        return Err(BrachisError::NotFound(format!(
                            "candidate '{}' is not frozen in run '{}'; call brachis_freeze_proposal first",
                            req.candidate_id,
                            rid.as_str()
                        )));
                    }
                    if let Some(bid) = req.baseline_id
                        && store.get_candidate(bid, Some(&blobs))?.is_none()
                    {
                        return Err(BrachisError::NotFound(format!(
                            "baseline candidate '{bid}' not found in run '{}'",
                            rid.as_str()
                        )));
                    }
                }

                let eval_id = req
                    .evaluation_id
                    .clone()
                    .unwrap_or_else(|| format!("eval_{}", Uuid::now_v7().simple()));

                // If an active or settled valid attempt already exists for `(run_id, evaluation_id)`,
                // return the existing attempt without minting a duplicate (`Section 2.2`, `R07`).
                if let Some(existing_att) =
                    find_active_or_settled_attempt_for_eval(conn, &rid, &eval_id)?
                {
                    let compatible = existing_att.candidate_id == req.candidate_id
                        && existing_att.protocol_hash == req.protocol_hash
                        && existing_att.expected_execution_hash == req.expected_execution_hash
                        && (req.baseline_id.is_none() || existing_att.baseline_id == req.baseline_id);
                    if !compatible {
                        return Err(BrachisError::Validation(format!(
                            "REQUEST_CONFLICT: evaluation_id '{eval_id}' already has active/settled attempt '{}' with different candidate, baseline, or protocol",
                            existing_att.attempt_id
                        )));
                    }
                    if let Some(req_id) = req.request_id {
                        insert_request_receipt(
                            conn,
                            &RequestReceiptRow {
                                run_id: rid,
                                request_id: req_id,
                                caller_id: req.client_id,
                                request_hash: req_hash,
                                response: serde_json::to_value(&existing_att)?,
                                committed_revision: access.control.revision,
                                created_at: Utc::now(),
                            },
                        )?;
                    }
                    return Ok(existing_att);
                }

                let (new_rev, lease_epoch) =
                    check_and_advance_revision(conn, &rid, req.expected_revision)?;
                let now = Utc::now();
                let attempt_id = format!("att_{}", Uuid::now_v7().simple());
                let row = EvaluationAttemptRow {
                    attempt_id: attempt_id.clone(),
                    evaluation_id: eval_id,
                    run_id: rid.clone(),
                    ticket_id: req.ticket_id,
                    candidate_id: req.candidate_id,
                    baseline_id: req.baseline_id,
                    trial_id: req.trial_id,
                    source_hash: req.source_hash,
                    build_hash: req.build_hash,
                    expected_execution_hash: req.expected_execution_hash,
                    actual_execution_hash: None,
                    manifest_verified: false,
                    is_retest: false,
                    protocol_hash: req.protocol_hash,
                    job_id: None,
                    lease_epoch,
                    requested_tier: req.requested_tier,
                    stage_reached: None,
                    effective_tier: None,
                    stop_reason: None,
                    job_status: ExternalJobState::Queued,
                    measurement_state: MeasurementLifecycleState::Pending,
                    settled: false,
                    evidence: serde_json::json!({}),
                    created_at: now,
                    updated_at: now,
                };
                upsert_evaluation_attempt(conn, &row)?;
                let payload = serde_json::to_value(&row)?;
                let _ev = append_run_event(
                    conn,
                    new_rev,
                    NewRunEvent {
                        run_id: &rid,
                        event_type: "evaluation_prepared",
                        object_id: Some(&attempt_id),
                        request_id: req.request_id.as_deref(),
                        payload: &payload,
                        reason: None,
                        operator: req.client_id.as_deref(),
                    },
                )?;
                if let Some(req_id) = req.request_id {
                    insert_request_receipt(
                        conn,
                        &RequestReceiptRow {
                            run_id: rid,
                            request_id: req_id,
                            caller_id: req.client_id,
                            request_hash: req_hash,
                            response: payload,
                            committed_revision: new_rev,
                            created_at: now,
                        },
                    )?;
                }
                Ok(row)
            })
            .await
    }

    /// Binds or reconciles an external job / attempt status, archiving stale-lease results
    /// without allowing them to settle as valid promotions (`E07`, `E08`, `R02`, `R04`, `R06`).
    pub async fn reconcile_external_job(
        &self,
        req: ReconcileJobRequest,
    ) -> Result<ReconcileJobOutcome> {
        let eff_tier_str = req
            .effective_tier
            .map(|t| format!("{t:?}").to_ascii_lowercase());
        let req_hash = semantic_request_hash(&serde_json::json!({
            "actual_execution_hash": req.actual_execution_hash,
            "attempt_id": req.attempt_id,
            "effective_tier": eff_tier_str,
            "evidence": req.evidence,
            "job_id": req.job_id,
            "job_status": req.job_status.as_str(),
            "manifest_verified": req.manifest_verified,
            "operation": "reconcile_job",
            "run_id": self.run_id.as_str(),
            "settle": req.settle,
            "stage_reached": req.stage_reached,
            "stop_reason": req.stop_reason,
        }));
        if let Some(ref req_id) = req.request_id {
            let rid = self.run_id.clone();
            let req_id_cl = req_id.clone();
            let req_hash_cl = req_hash.clone();
            if let Some(rec) = self
                .persistence
                .query_store(move |s, _| {
                    lookup_or_verify_receipt(s.connection(), &rid, &req_id_cl, &req_hash_cl)
                })
                .await?
            {
                let mut out: ReconcileJobOutcome = serde_json::from_value(rec.response)?;
                out.idempotent_replay = true;
                return Ok(out);
            }
        }

        let rid = self.run_id.clone();
        self.persistence
            .execute_tx(move |store, _| {
                let conn = store.connection();
                if let Some(ref req_id) = req.request_id
                    && let Some(rec) = lookup_or_verify_receipt(conn, &rid, req_id, &req_hash)?
                {
                    let mut out: ReconcileJobOutcome = serde_json::from_value(rec.response)?;
                    out.idempotent_replay = true;
                    return Ok(out);
                }
                let access = verify_run_write_access(
                    conn,
                    &rid,
                    &WriteAccessRequest {
                        category: Some(WriteAccessCategory::FactReconciliation),
                        caller_id: req.client_id.as_deref(),
                        lease_epoch: req.lease_epoch,
                        expected_revision: req.expected_revision,
                        has_suspect_measurements: false,
                    },
                )?;
                if access.binding.execution_mode.is_external()
                    && req.settle
                    && req.job_status == ExternalJobState::Succeeded
                {
                    return Err(BrachisError::Validation(
                        "strict_external_mode: reconcile_job updates remote execution facts only; submit verified measurements via brachis_commit_external_result"
                            .to_owned(),
                    ));
                }

                let ctrl = access.control;
                let all = list_evaluation_attempts(conn, &rid)?;
                let mut row = all
                    .into_iter()
                    .find(|a| a.attempt_id == req.attempt_id)
                    .ok_or_else(|| {
                        BrachisError::NotFound(format!("attempt '{}' not found", req.attempt_id))
                    })?;

                if let (Some(existing_job), Some(incoming_job)) =
                    (row.job_id.as_deref(), req.job_id.as_deref())
                    && existing_job != incoming_job
                {
                    return Err(BrachisError::Validation(format!(
                        "job_id mapping conflict for attempt '{}': bound to '{existing_job}', got '{incoming_job}'",
                        row.attempt_id
                    )));
                }

                let (new_rev, active_epoch) =
                    check_and_advance_revision(conn, &rid, req.expected_revision)?;
                let caller_epoch = req.lease_epoch.unwrap_or(row.lease_epoch);
                let stale_lease = access.stale_lease || caller_epoch < active_epoch.max(ctrl.lease_epoch);

                if req.job_id.is_some() {
                    row.job_id = req.job_id.clone();
                }
                row.job_status = req.job_status;
                if req.actual_execution_hash.is_some() {
                    row.actual_execution_hash = req.actual_execution_hash;
                }
                if let Some(mv) = req.manifest_verified {
                    row.manifest_verified = mv;
                }
                if req.stage_reached.is_some() {
                    row.stage_reached = req.stage_reached;
                }
                if req.effective_tier.is_some() {
                    row.effective_tier = req.effective_tier;
                }
                if !req.evidence.is_null() {
                    row.evidence = req.evidence;
                }
                row.updated_at = Utc::now();

                if stale_lease && req.settle {
                    row.measurement_state = MeasurementLifecycleState::Invalid;
                    row.stop_reason = Some(format!(
                        "stale_lease_archived: attempt_epoch={caller_epoch} < active_epoch={active_epoch}"
                    ));
                    row.settled = false;
                } else if req.settle {
                    row.settled = true;
                    row.measurement_state = if req.job_status == ExternalJobState::Succeeded {
                        MeasurementLifecycleState::Valid
                    } else {
                        MeasurementLifecycleState::Invalid
                    };
                    if req.stop_reason.is_some() {
                        row.stop_reason = req.stop_reason;
                    }
                } else if req.stop_reason.is_some() {
                    row.stop_reason = req.stop_reason;
                }

                upsert_evaluation_attempt(conn, &row)?;
                let outcome = ReconcileJobOutcome {
                    attempt: row.clone(),
                    stale_lease_archived: stale_lease && req.settle,
                    committed_revision: new_rev,
                    idempotent_replay: false,
                };
                let payload = serde_json::to_value(&outcome)?;
                let _ev = append_run_event(
                    conn,
                    new_rev,
                    NewRunEvent {
                        run_id: &rid,
                        event_type: if stale_lease && req.settle {
                            "stale_lease_result_archived"
                        } else {
                            "attempt_reconciled"
                        },
                        object_id: Some(&row.attempt_id),
                        request_id: req.request_id.as_deref(),
                        payload: &payload,
                        reason: row.stop_reason.as_deref(),
                        operator: req.client_id.as_deref(),
                    },
                )?;
                if let Some(req_id) = req.request_id {
                    insert_request_receipt(
                        conn,
                        &RequestReceiptRow {
                            run_id: rid,
                            request_id: req_id,
                            caller_id: req.client_id,
                            request_hash: req_hash,
                            response: payload,
                            committed_revision: new_rev,
                            created_at: Utc::now(),
                        },
                    )?;
                }
                Ok(outcome)
            })
            .await
    }

    /// Closes an invalid/malformed pending TPE trial into an auditable terminal `Rejected` state
    /// without treating it as a negative performance observation (`Section 6.2`, `5.3`, `E15`).
    pub async fn close_invalid_tpe_trial(&self, trial_id: u64, reason: String) -> Result<TpeTrial> {
        let trials = self.list_tpe_trials().await?;
        let mut target = trials
            .into_iter()
            .find(|t| t.trial_id == trial_id)
            .ok_or_else(|| BrachisError::NotFound(format!("TPE trial {trial_id} not found")))?;
        if target.state == EvalStatus::Passed && target.score.is_some() {
            return Err(BrachisError::InvalidState(format!(
                "completed valid TPE trial {trial_id} cannot be closed as invalid"
            )));
        }
        target.state = EvalStatus::Rejected;
        target.score = None;
        let rid = self.run_id.clone();
        let updated = target.clone();
        self.persistence
            .execute_tx(move |store, _| {
                let conn = store.connection();
                let (new_rev, _) = check_and_advance_revision(conn, &rid, None)?;
                store.upsert_tpe_trial(&rid, &updated, None)?;
                let payload = serde_json::json!({
                    "trial_id": trial_id,
                    "state": "rejected",
                    "reason": reason,
                });
                let tid_str = trial_id.to_string();
                let _ev = append_run_event(
                    conn,
                    new_rev,
                    NewRunEvent {
                        run_id: &rid,
                        event_type: "invalid_tpe_trial_closed",
                        object_id: Some(&tid_str),
                        request_id: None,
                        payload: &payload,
                        reason: Some(&reason),
                        operator: None,
                    },
                )?;
                Ok(())
            })
            .await?;
        Ok(target)
    }

    /// Records external or internal model/compute resource usage idempotently by `usage_id`,
    /// preserving `unknown` costs separately from verified `$0.00` (`Section 6.3`, `E13`).
    pub async fn record_usage(&self, req: RecordUsageRequest) -> Result<RecordUsageReceipt> {
        if req.usage_id.trim().is_empty() {
            return Err(BrachisError::Validation(
                "usage_id must not be empty".to_owned(),
            ));
        }
        let resolved_basis = match req.cost_basis {
            Some(b) => b,
            None if req
                .actual_cost_usd
                .is_some_and(|c| c.is_finite() && c > 0.0) =>
            {
                CostBasis::Actual
            }
            None if req.list_cost_usd.is_some_and(|c| c.is_finite() && c > 0.0) => {
                CostBasis::Estimated
            }
            None if req.actual_cost_usd == Some(0.0) && req.missing_reason.is_none() => {
                CostBasis::Zero
            }
            None => CostBasis::Unknown,
        };
        let total_tokens =
            req.total_tokens
                .or_else(|| match (req.input_tokens, req.output_tokens) {
                    (Some(i), Some(o)) => Some(i.saturating_add(o)),
                    (Some(i), None) => Some(i),
                    (None, Some(o)) => Some(o),
                    (None, None) => None,
                });
        let row = UsageEventRow {
            run_id: self.run_id.clone(),
            usage_id: req.usage_id.clone(),
            source: req.source,
            candidate_id: req.candidate_id,
            attempt_id: req.attempt_id,
            model: req.model,
            input_tokens: req.input_tokens,
            output_tokens: req.output_tokens,
            total_tokens,
            actual_cost_usd: req.actual_cost_usd,
            list_cost_usd: req.list_cost_usd,
            cost_basis: resolved_basis,
            missing_reason: if resolved_basis == CostBasis::Unknown {
                Some(
                    req.missing_reason
                        .unwrap_or_else(|| "external provider omitted cost".to_owned()),
                )
            } else {
                req.missing_reason
            },
            execution_ms: req.execution_ms,
            credibility: req.credibility.unwrap_or_else(|| "reported".to_owned()),
            created_at: Utc::now(),
        };

        let mut gov = self.inner.lock().await;
        if let Err(err) = Self::sync_if_stale_locked(&mut gov).await {
            tracing::warn!(error = %err, "failed syncing stale DB state before record_usage");
        }
        let rid = self.run_id.clone();
        let row_for_tx = row.clone();
        let (newly_recorded, summary) = self
            .persistence
            .execute_tx(move |store, _| {
                let conn = store.connection();
                let inserted = record_usage_event_idempotent(conn, &row_for_tx)?;
                let sum = summarize_usage_events(conn, &rid)?;
                Ok((inserted, sum))
            })
            .await?;

        if newly_recorded {
            let delta_usd = match resolved_basis {
                CostBasis::Actual => row.actual_cost_usd.unwrap_or(0.0),
                CostBasis::Estimated => row.list_cost_usd.or(row.actual_cost_usd).unwrap_or(0.0),
                CostBasis::Zero | CostBasis::Unknown => 0.0,
            };
            if delta_usd > 0.0 {
                gov.progress.total_cost_usd += delta_usd;
                gov.hard_stops.total_usd =
                    gov.hard_stops.total_usd.max(gov.progress.total_cost_usd);
            }
            if let Some(toks) = total_tokens {
                gov.hard_stops.total_tokens = gov.hard_stops.total_tokens.saturating_add(toks);
            }
            let max_tok = gov.config.max_total_tokens;
            gov.hard_stops.check_token_limit(max_tok);
            if !gov.hard_stops.halted
                && let Some(cap) = gov.config.max_cost_usd
                && cap > 0.0
                && gov.hard_stops.total_usd >= cap
            {
                gov.hard_stops.halted = true;
                gov.hard_stops.halt_reason = Some(format!("max_cost_usd reached ({cap:.4})"));
            }
            let status = self.preserved_run_status(gov.hard_stops.halted).await;
            let hs_json = serde_json::to_value(&gov.hard_stops).ok();
            let run_rec = gov.to_run_record(status);
            let run_dir = gov.run_dir();
            if let Err(err) = gov.hard_stops.save(&run_dir) {
                tracing::warn!(error = %err, "failed saving HardStopState file during record_usage");
            }
            if let Some(val) = hs_json
                && let Err(err) = self
                    .persistence
                    .upsert_bandit_state(
                        self.run_id.clone(),
                        super::types::HARD_STOP_STATE_KEY,
                        val,
                    )
                    .await
            {
                tracing::warn!(error = %err, "failed persisting HardStopState to SQLite during record_usage");
            }
            if let Err(err) = self.persistence.upsert_run(run_rec).await {
                tracing::warn!(error = %err, "failed persisting updated run cost during record_usage");
            }
            if let Ok(stamp) =
                super::Governor::query_db_stamp(&self.persistence, &self.run_id).await
            {
                gov.loaded_db_stamp = stamp;
            }
        }
        drop(gov);

        Ok(RecordUsageReceipt {
            run_id: self.run_id.clone(),
            usage_id: req.usage_id,
            newly_recorded,
            resolved_cost_basis: resolved_basis,
            summary,
        })
    }

    /// Computes a strictly read-only, paginated [`RecoveryStateSnapshot`] without minting
    /// tickets or mutating search state (`Section 5.1–5.3`, `E05–E09`, `Plan 03 Section 4.2`).
    pub async fn recovery_state(&self, query: RecoveryStateQuery) -> Result<RecoveryStateSnapshot> {
        let page_limit = query.page_limit.clamp(1, 50);
        let gov = self.inner.lock().await;
        let rid = self.run_id.clone();
        let after_seq = query.after_event_seq;
        let pinned_rev_check = query.expected_snapshot_revision;

        let (
            ctrl_opt,
            binding,
            attempts,
            delta_events,
            pending_outbox,
            usage,
            trials,
            insights,
            dead_ends,
            pending_cands,
        ) = self
            .persistence
            .query_store(move |store, _| {
                let conn = store.connection();
                let ctrl = assert_pinned_snapshot_revision(conn, &rid, pinned_rev_check)?;
                let bind = get_run_external_binding(conn, &rid)?;
                let atts = list_evaluation_attempts(conn, &rid)?;
                let evs = list_run_events_since(conn, &rid, after_seq, page_limit + 1)?;
                let ob = list_pending_outbox(conn, &rid)?;
                let usg = summarize_usage_events(conn, &rid)?;
                let trs = store.list_tpe_trials(&rid)?;
                let ins = store.list_insights(&rid, 200)?;
                let des = store.list_paradigm_attempts(&rid, 100)?;
                let mut stmt = conn.prepare_cached(
                    "SELECT id FROM candidates WHERE run_id = ?1 AND status = 'pending' AND migrant = 0 ORDER BY created_at ASC",
                )?;
                let cids = stmt
                    .query_map(rusqlite::params![rid.as_str()], |r| r.get::<_, String>(0))?
                    .collect::<rusqlite::Result<Vec<_>>>()?
                    .into_iter()
                    .filter_map(|s| s.parse::<CandidateId>().ok())
                    .collect::<Vec<_>>();
                Ok((ctrl, bind, atts, evs, ob, usg, trs, ins, des, cids))
            })
            .await?;

        let revision = ctrl_opt
            .as_ref()
            .map_or(gov.progress.iteration, |c| c.revision);
        let last_event_seq = ctrl_opt.as_ref().map_or(0, |c| c.last_event_seq);
        let lifecycle_state = ctrl_opt
            .as_ref()
            .map_or(RunLifecycleState::Running, |c| c.lifecycle_state);
        let lease_owner = ctrl_opt.as_ref().and_then(|c| c.lease_owner.clone());
        let lease_epoch = ctrl_opt.as_ref().map_or(1, |c| c.lease_epoch);
        let lease_expires_dt = ctrl_opt.as_ref().and_then(|c| c.lease_expires_at);
        let lease_expires_at = lease_expires_dt.map(|d| d.to_rfc3339());
        let now = Utc::now();
        let lease_unexpired = lease_expires_dt.is_some_and(|exp| exp > now);
        let has_write_lease = match (&lease_owner, &query.client_id) {
            (Some(owner), Some(caller)) if owner != caller => !lease_unexpired,
            (Some(owner), Some(caller)) if owner == caller => {
                if binding.execution_mode.is_external() {
                    lease_unexpired
                } else {
                    true
                }
            }
            (None, Some(_)) if binding.execution_mode.is_external() => false,
            _ => true,
        };

        let config_hash = sha256_hex(gov.config.to_toml_string().unwrap_or_default().as_bytes());
        let protocol_hash = binding.protocol_hash.clone().unwrap_or_else(|| {
            sha256_hex(
                format!(
                    "{}:{}:{:?}",
                    gov.config.early_stopping_metric,
                    gov.config.evaluator.paired_interleaved_eval,
                    gov.config.evaluator.guard_metrics
                )
                .as_bytes(),
            )
        });

        let active_ticket_ids: Vec<String> = gov.active_tickets.keys().cloned().collect();
        let mut cands_with_attempts = BTreeSet::new();
        let mut prepared_attempts = Vec::new();
        let mut running_or_unknown_attempts = Vec::new();
        let mut unsettled_completed_attempts = Vec::new();
        for att in attempts {
            cands_with_attempts.insert(att.candidate_id);
            if att.settled
                || att.measurement_state == MeasurementLifecycleState::Quarantined
                || (matches!(
                    att.job_status,
                    ExternalJobState::Failed
                        | ExternalJobState::TimedOut
                        | ExternalJobState::Cancelled
                ) && att.measurement_state == MeasurementLifecycleState::Invalid)
            {
                continue;
            }
            match att.job_status {
                ExternalJobState::Queued if att.job_id.is_none() => prepared_attempts.push(att),
                ExternalJobState::Queued
                | ExternalJobState::Running
                | ExternalJobState::Unknown => {
                    running_or_unknown_attempts.push(att);
                }
                ExternalJobState::Succeeded
                | ExternalJobState::Failed
                | ExternalJobState::TimedOut
                | ExternalJobState::Cancelled => {
                    unsettled_completed_attempts.push(att);
                }
            }
        }

        let frozen_unprepared_candidates: Vec<CandidateId> = pending_cands
            .into_iter()
            .filter(|cid| !cands_with_attempts.contains(cid) && !gov.is_candidate_untrusted(*cid))
            .collect();

        let mut consumed_or_pending_trials = 0u64;
        let mut pending_valid_trials = Vec::new();
        let mut invalid_pending_trials = Vec::new();
        for t in trials {
            if matches!(t.state, EvalStatus::Pending | EvalStatus::Passed) {
                consumed_or_pending_trials += 1;
            }
            if t.state == EvalStatus::Pending {
                let already_has_attempt = prepared_attempts
                    .iter()
                    .chain(running_or_unknown_attempts.iter())
                    .chain(unsettled_completed_attempts.iter())
                    .any(|a| a.trial_id == Some(t.trial_id));
                let names_ok = !t.params.is_empty()
                    && t.params.keys().all(|k| is_valid_param_identifier(k))
                    && t.params.values().all(|v| {
                        v.as_f64().is_some_and(f64::is_finite) || v.is_string() || v.is_boolean()
                    });
                if names_ok {
                    if !already_has_attempt {
                        pending_valid_trials.push(t);
                    }
                } else {
                    invalid_pending_trials.push(t);
                }
            }
        }

        let suspect_candidates: Vec<CandidateId> =
            gov.trust_state.suspect_candidates.iter().copied().collect();
        let needs_retest_candidates: Vec<CandidateId> = gov
            .trust_state
            .needs_retest_candidates
            .iter()
            .copied()
            .collect();

        let baseline = gov.trusted_comparison_baseline();
        let champ_untrusted = gov
            .progress
            .best_candidate_id
            .is_some_and(|id| gov.is_candidate_untrusted(id));
        let (verified_champion_id, verified_champion_score) = if champ_untrusted {
            (None, None)
        } else {
            (gov.progress.best_candidate_id, gov.progress.best_score)
        };

        let distribution_specialists: Vec<CandidateId> = gov
            .portfolio
            .members()
            .iter()
            .filter_map(|m| m.candidate_id.parse::<CandidateId>().ok())
            .filter(|cid| !gov.is_candidate_untrusted(*cid) && Some(*cid) != verified_champion_id)
            .collect();

        let matched_failures = match_historical_failures(
            &insights,
            &dead_ends,
            &gov.recent_failures,
            query.mechanism_query.as_deref(),
            query.parent_id_filter,
            query.insight_offset,
            page_limit,
        );

        let max_cost_usd = gov.config.max_cost_usd;
        let spent = usage.known_total_cost_usd.max(gov.progress.total_cost_usd);
        let remaining_budget_usd = max_cost_usd.map(|cap| (cap - spent).max(0.0));
        let pause_reason = ctrl_opt
            .as_ref()
            .and_then(|c| c.pause_reason.clone())
            .or_else(|| gov.hard_stops.halt_reason.clone());
        let trial_cap_reached = binding
            .max_authorized_trials
            .is_some_and(|cap| consumed_or_pending_trials >= cap);
        let budget_authorized = !gov.hard_stops.halted
            && lifecycle_state == RunLifecycleState::Running
            && remaining_budget_usd.is_none_or(|rem| rem > 0.0)
            && !trial_cap_reached;

        let next_step = compute_next_recovery_step(NextStepInputs {
            revision,
            lifecycle_state,
            has_write_lease,
            lease_owner: lease_owner.as_deref(),
            champ_untrusted,
            best_candidate_id: gov.progress.best_candidate_id,
            suspect_candidates: &suspect_candidates,
            running_or_unknown_attempts: &running_or_unknown_attempts,
            unsettled_completed_attempts: &unsettled_completed_attempts,
            prepared_attempts: &prepared_attempts,
            frozen_unprepared_candidates: &frozen_unprepared_candidates,
            invalid_pending_trials: &invalid_pending_trials,
            pending_valid_trials: &pending_valid_trials,
            active_ticket_ids: &active_ticket_ids,
            budget_authorized,
        });

        let has_more_events = delta_events.len() > page_limit;
        let mut page_events = delta_events;
        if has_more_events {
            page_events.truncate(page_limit);
        }
        let next_event_seq = page_events
            .last()
            .map_or(query.after_event_seq, |e| e.event_seq);
        let insights_total = insights.len();
        let next_insight_offset = (query.insight_offset + page_limit).min(insights_total);
        let proc_id = runtime_process_identity();

        Ok(RecoveryStateSnapshot {
            identity: RecoveryIdentityGroup {
                contract_version: CONTRACT_VERSION,
                run_id: gov.run_id.clone(),
                revision,
                last_event_seq,
                engine_build_id: engine_build_id().to_owned(),
                config_hash,
                protocol_hash,
                lifecycle_state,
                read_only_mode: !has_write_lease,
                execution_mode: binding.execution_mode.as_str().to_owned(),
                external_run_id: binding.external_run_id,
                competition_id: binding.competition_id,
                process_instance_id: proc_id.process_instance_id.clone(),
                executable_sha256: proc_id.executable_sha256.clone(),
            },
            in_flight: RecoveryInFlightGroup {
                active_ticket_ids,
                frozen_unprepared_candidates,
                prepared_attempts,
                running_or_unknown_attempts,
                pending_valid_trials,
                invalid_pending_trials,
                lease_owner,
                lease_epoch,
                lease_expires_at,
                has_write_lease,
            },
            unprocessed: RecoveryUnprocessedGroup {
                unsettled_completed_attempts,
                suspect_candidates,
                needs_retest_candidates,
                pending_outbox_count: pending_outbox.len(),
                delta_events: page_events,
            },
            judgment: RecoveryJudgmentGroup {
                verified_champion_id,
                verified_champion_score,
                comparison_baseline_id: baseline.map(|(id, _)| id),
                comparison_baseline_score: baseline.map(|(_, sc)| sc),
                distribution_specialists,
                matched_failures,
                paradigm_attempts: dead_ends,
            },
            resources: RecoveryResourceGroup {
                pause_reason,
                usage,
                max_cost_usd,
                remaining_budget_usd,
                max_authorized_trials: binding.max_authorized_trials,
                consumed_or_pending_trials,
                budget_authorized,
            },
            next_step,
            cursors: RecoveryCursors {
                pinned_revision: revision,
                next_event_seq,
                has_more_events,
                insights_total,
                next_insight_offset,
                has_more_insights: next_insight_offset < insights_total,
            },
        })
    }
}

struct NextStepInputs<'a> {
    revision: u64,
    lifecycle_state: RunLifecycleState,
    has_write_lease: bool,
    lease_owner: Option<&'a str>,
    champ_untrusted: bool,
    best_candidate_id: Option<CandidateId>,
    suspect_candidates: &'a [CandidateId],
    running_or_unknown_attempts: &'a [EvaluationAttemptRow],
    unsettled_completed_attempts: &'a [EvaluationAttemptRow],
    prepared_attempts: &'a [EvaluationAttemptRow],
    frozen_unprepared_candidates: &'a [CandidateId],
    invalid_pending_trials: &'a [TpeTrial],
    pending_valid_trials: &'a [TpeTrial],
    active_ticket_ids: &'a [String],
    budget_authorized: bool,
}

fn compute_next_recovery_step(inp: NextStepInputs<'_>) -> RecoveryNextStepGroup {
    if !inp.has_write_lease {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::ReadOnlyWaitLease,
            target_object_id: inp.lease_owner.map(str::to_owned),
            preconditions: vec!["acquire_or_renew_exclusive_write_lease".to_owned()],
            reason: "no active unexpired write lease held by caller".to_owned(),
            allowed_actions: vec![
                "brachis_recovery_state".to_owned(),
                "brachis_status".to_owned(),
                "brachis_search_archive".to_owned(),
                "brachis_get_receipt".to_owned(),
                "brachis_events_since".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_next_task".to_owned(),
                "brachis_evaluate".to_owned(),
                "brachis_freeze_proposal".to_owned(),
                "brachis_tpe_suggest".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if inp.champ_untrusted || !inp.suspect_candidates.is_empty() {
        let target = inp
            .suspect_candidates
            .first()
            .copied()
            .or(inp.best_candidate_id)
            .map(|c| c.to_string());
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::ReviewSuspectMeasurement,
            target_object_id: target,
            preconditions: vec!["isolate_or_invalidate_suspect_champion".to_owned()],
            reason: "anomalous/suspect measurement blocks champion-dependent selection and export"
                .to_owned(),
            allowed_actions: vec![
                "brachis_review_measurement".to_owned(),
                "brachis_recovery_state".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_export_champion".to_owned(),
                "propagate_suspect_champion_score".to_owned(),
                "brachis_next_task".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    // Control lifecycle directives (`Paused`, `Cancelled`, `Completed`, `Failed`) take precedence over new research (`Section 4.2`, `R06`).
    if matches!(
        inp.lifecycle_state,
        RunLifecycleState::Paused
            | RunLifecycleState::Cancelled
            | RunLifecycleState::Completed
            | RunLifecycleState::Failed
    ) {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::OrganizeResultsOnly,
            target_object_id: None,
            preconditions: vec![format!("lifecycle_state={}", inp.lifecycle_state.as_str())],
            reason: format!(
                "run is '{}'; new dispatches and research mutations are halted while reconciliation/read queries remain available",
                inp.lifecycle_state.as_str()
            ),
            allowed_actions: vec![
                "brachis_status".to_owned(),
                "brachis_recovery_state".to_owned(),
                "brachis_search_archive".to_owned(),
                "brachis_export_champion".to_owned(),
                "reconcile_external_job".to_owned(),
                "brachis_record_usage".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_next_task".to_owned(),
                "brachis_tpe_suggest".to_owned(),
                "brachis_freeze_proposal".to_owned(),
                "brachis_evaluate".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(att) = inp.running_or_unknown_attempts.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::ReconcileExternalJob,
            target_object_id: Some(att.attempt_id.clone()),
            preconditions: vec![format!("reconcile_job_status={}", att.job_status.as_str())],
            reason: format!(
                "external attempt '{}' (job={:?}) is '{}' and must be reconciled before new work",
                att.attempt_id,
                att.job_id,
                att.job_status.as_str()
            ),
            allowed_actions: vec![
                "brachis_eval_poll".to_owned(),
                "reconcile_external_job".to_owned(),
                "brachis_commit_external_result".to_owned(),
            ],
            forbidden_actions: vec![
                "spawn_duplicate_remote_job".to_owned(),
                "brachis_next_task".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(att) = inp.unsettled_completed_attempts.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::CollectSettledAttempt,
            target_object_id: Some(att.attempt_id.clone()),
            preconditions: vec!["verify_manifest_and_settle_result".to_owned()],
            reason: format!(
                "completed attempt '{}' (state={}) awaits verified evidence settlement",
                att.attempt_id,
                att.measurement_state.as_str()
            ),
            allowed_actions: vec![
                "brachis_commit_external_result".to_owned(),
                "brachis_get_receipt".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_next_task".to_owned(),
                "double_score_attempt".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(att) = inp.prepared_attempts.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::DispatchPreparedEvaluation,
            target_object_id: Some(att.evaluation_id.clone()),
            preconditions: vec![format!(
                "verify_frozen_execution_hash={}",
                att.expected_execution_hash
            )],
            reason: format!(
                "frozen candidate '{}' is already prepared under '{}' and awaits dispatch",
                att.candidate_id, att.evaluation_id
            ),
            allowed_actions: vec!["dispatch_prepared_evaluation".to_owned()],
            forbidden_actions: vec![
                "mutate_frozen_candidate_source".to_owned(),
                "brachis_tpe_suggest".to_owned(),
                "brachis_next_task".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(bad_trial) = inp.invalid_pending_trials.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::CloseInvalidTrial,
            target_object_id: Some(format!("trial_{}", bad_trial.trial_id)),
            preconditions: vec!["audit_and_close_malformed_trial".to_owned()],
            reason: format!(
                "pending trial {} has malformed parameter identifiers and must be closed cleanly",
                bad_trial.trial_id
            ),
            allowed_actions: vec!["close_invalid_tpe_trial".to_owned()],
            forbidden_actions: vec![
                "train_tpe_on_invalid_trial".to_owned(),
                "brachis_tpe_suggest".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(trial) = inp.pending_valid_trials.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::ApplyPendingTrial,
            target_object_id: Some(format!("trial_{}", trial.trial_id)),
            preconditions: vec!["validate_skeleton_and_apply_suggested_params".to_owned()],
            reason: format!(
                "pending TPE trial {} is already suggested and must be applied before requesting new trials",
                trial.trial_id
            ),
            allowed_actions: vec![
                "brachis_freeze_proposal".to_owned(),
                "brachis_evaluate".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_tpe_suggest".to_owned(),
                "reread_full_history".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(&frozen_cid) = inp.frozen_unprepared_candidates.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::CompleteActiveTicket,
            target_object_id: Some(frozen_cid.to_string()),
            preconditions: vec!["prepare_evaluation_attempt_for_frozen_candidate".to_owned()],
            reason: format!(
                "candidate '{frozen_cid}' is already frozen and awaits prepare_attempt before dispatch"
            ),
            allowed_actions: vec!["brachis_review_measurement".to_owned()],
            forbidden_actions: vec![
                "brachis_next_task".to_owned(),
                "brachis_freeze_proposal".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if !inp.budget_authorized || inp.lifecycle_state == RunLifecycleState::Draining {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::OrganizeResultsOnly,
            target_object_id: None,
            preconditions: vec!["budget_or_trial_cap_exhausted".to_owned()],
            reason: "run is draining or authorized budget/trial ceiling reached; only read/export operations allowed"
                .to_owned(),
            allowed_actions: vec![
                "brachis_status".to_owned(),
                "brachis_search_archive".to_owned(),
                "brachis_export_champion".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_next_task".to_owned(),
                "brachis_tpe_suggest".to_owned(),
                "brachis_evaluate".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(tid) = inp.active_ticket_ids.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::CompleteActiveTicket,
            target_object_id: Some(tid.clone()),
            preconditions: vec!["submit_or_release_existing_ticket".to_owned()],
            reason: format!(
                "active ticket '{tid}' is unconsumed; resume it instead of issuing a duplicate ticket"
            ),
            allowed_actions: vec![
                "brachis_freeze_proposal".to_owned(),
                "brachis_evaluate".to_owned(),
            ],
            forbidden_actions: vec!["brachis_next_task".to_owned()],
            expected_revision: inp.revision,
        };
    }

    RecoveryNextStepGroup {
        next_action: NextRecoveryAction::RequestTicket,
        target_object_id: None,
        preconditions: Vec::new(),
        reason: "no blocking anomalies, in-flight jobs, pending trials, or unconsumed tickets"
            .to_owned(),
        allowed_actions: vec![
            "brachis_next_task".to_owned(),
            "brachis_tpe_suggest".to_owned(),
        ],
        forbidden_actions: Vec::new(),
        expected_revision: inp.revision,
    }
}

/// Retrieves mechanism-matched failures across ALL historical `insights`, `paradigm_ledger`,
/// and `recent_failures` rather than only inspecting `latest_insight` (`Section 5.1`, `E06`).
fn match_historical_failures(
    insights: &[InsightHistoryRow],
    paradigms: &[crate::model::ParadigmAttempt],
    recent_failures: &[super::FailedAttemptSummary],
    mechanism_query: Option<&str>,
    parent_filter: Option<CandidateId>,
    offset: usize,
    limit: usize,
) -> Vec<MatchedHistoricalFailure> {
    let tokens: Vec<String> = mechanism_query
        .map(|q| {
            q.split(|c: char| !c.is_alphanumeric() && c != '_')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| s.len() >= 2)
                .collect()
        })
        .unwrap_or_default();

    let mut scored: Vec<(usize, MatchedHistoricalFailure)> = Vec::new();

    for p in paradigms {
        if p.status == crate::model::ParadigmStatus::Won {
            continue;
        }
        let hay = format!(
            "{} {} {}",
            p.paradigm,
            p.hypothesis,
            p.failure_reason.as_deref().unwrap_or("")
        )
        .to_ascii_lowercase();
        let mut reasons = Vec::new();
        for tok in &tokens {
            if hay.contains(tok) {
                reasons.push(format!("keyword:{tok}"));
            }
        }
        if let Some(pid) = parent_filter
            && p.candidate_id.as_deref() == Some(&pid.to_string())
        {
            reasons.push("lineage_match".to_owned());
        }
        if tokens.is_empty() && parent_filter.is_none() {
            reasons.push("dead_end_ledger".to_owned());
        }
        if !reasons.is_empty() {
            scored.push((
                reasons.len() * 10 + 2,
                MatchedHistoricalFailure {
                    source_kind: "paradigm_ledger".to_owned(),
                    object_id: p.id.clone(),
                    paradigm: Some(p.paradigm.clone()),
                    summary: p
                        .failure_reason
                        .clone()
                        .unwrap_or_else(|| p.hypothesis.clone()),
                    avoid_patterns: Vec::new(),
                    match_reasons: reasons,
                },
            ));
        }
    }

    for row in insights {
        let avoid_joined = row.insight.avoid_patterns.join(" ");
        let hay = format!("{} {}", row.insight.summary, avoid_joined).to_ascii_lowercase();
        let mut reasons = Vec::new();
        for tok in &tokens {
            if hay.contains(tok) {
                reasons.push(format!("keyword:{tok}"));
            }
        }
        if tokens.is_empty() && !row.insight.avoid_patterns.is_empty() {
            reasons.push("avoid_pattern".to_owned());
        }
        if !reasons.is_empty() {
            let bonus = usize::from(!row.insight.avoid_patterns.is_empty()) * 3;
            scored.push((
                reasons.len() * 10 + bonus,
                MatchedHistoricalFailure {
                    source_kind: "insight".to_owned(),
                    object_id: format!("insight_{}", row.id),
                    paradigm: None,
                    summary: row.insight.summary.clone(),
                    avoid_patterns: row.insight.avoid_patterns.clone(),
                    match_reasons: reasons,
                },
            ));
        }
    }

    for rf in recent_failures {
        let hay = format!(
            "{} {} {}",
            rf.paradigm.as_deref().unwrap_or(""),
            rf.rationale.as_deref().unwrap_or(""),
            rf.error_excerpt.as_deref().unwrap_or("")
        )
        .to_ascii_lowercase();
        let mut reasons = Vec::new();
        for tok in &tokens {
            if hay.contains(tok) {
                reasons.push(format!("keyword:{tok}"));
            }
        }
        if tokens.is_empty() && scored.len() < limit {
            reasons.push("recent_failure".to_owned());
        }
        if !reasons.is_empty() {
            scored.push((
                reasons.len() * 10 + 1,
                MatchedHistoricalFailure {
                    source_kind: "recent_failure".to_owned(),
                    object_id: rf.candidate_id.to_string(),
                    paradigm: rf.paradigm.clone(),
                    summary: rf
                        .error_excerpt
                        .clone()
                        .or_else(|| rf.rationale.clone())
                        .unwrap_or_else(|| format!("status={:?}", rf.status)),
                    avoid_patterns: Vec::new(),
                    match_reasons: reasons,
                },
            ));
        }
    }

    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    let mut seen = BTreeSet::new();
    scored
        .into_iter()
        .map(|(_, item)| item)
        .filter(|item| seen.insert((item.source_kind.clone(), item.object_id.clone())))
        .skip(offset)
        .take(limit)
        .collect()
}
