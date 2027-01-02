//! Public DTOs and request/receipt contracts for the recovery state machine (`brachis_diagnose(action="recovery_state")`).

use serde::{Deserialize, Serialize};

use crate::model::{CandidateId, EvalTier, RunId, TpeTrial};
use crate::storage::sqlite_ledger::{
    CostBasis, EvaluationAttemptRow, ExternalJobState, LeaseClaimOutcome, RunLifecycleState,
    UsageLedgerSummary,
};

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

/// Read-only query options for [`crate::governor::EngineHandle::recovery_state`].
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_receipt: Option<super::super::gate_receipt::GateReceipt>,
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

/// Complete machine-readable recovery snapshot (`brachis_diagnose(action="recovery_state")`, `Section 5.1`).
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

/// Extended options for [`crate::governor::EngineHandle::claim_write_lease_with_options`] (`R08`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimLeaseRequest {
    pub request_id: Option<String>,
    pub client_id: String,
    pub ttl_secs: i64,
    pub force_takeover: bool,
    #[serde(default)]
    pub adopt_in_flight: bool,
}

/// Receipt returned by [`crate::governor::EngineHandle::claim_write_lease_with_options`].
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

/// Receipt returned by [`crate::governor::EngineHandle::set_lifecycle_with_options`].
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

/// Receipt returned by [`crate::governor::EngineHandle::record_usage`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordUsageReceipt {
    pub run_id: RunId,
    pub usage_id: String,
    pub newly_recorded: bool,
    pub resolved_cost_basis: CostBasis,
    pub summary: UsageLedgerSummary,
}
