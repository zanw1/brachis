//! Typed DTOs for `brachis_diagnose(action="recovery_state")`, `brachis_evaluate(action="review_measurement")`,
//! `brachis_evolve(action="record_usage")`, and `ExportKindArg` (`Plan 01 Sections 2–7`).

use brachis_core::governor::{ExportKind, ReviewAction};
use brachis_core::storage::{CostBasis, ExternalJobState};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::types::TierArg;
use crate::types::external::{ExternalTierArg, RunLifecycleStateArg, SourceUsageSummaryDto};

const fn default_recovery_page_limit() -> usize {
    20
}

const fn default_lease_ttl_secs() -> i64 {
    300
}

/// Export mode schema enum (`verified_deployment` vs `research_snapshot`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExportKindArg {
    #[default]
    VerifiedDeployment,
    ResearchSnapshot,
}

impl ExportKindArg {
    /// Converts into [`ExportKind`].
    #[must_use]
    pub const fn into_core(self) -> ExportKind {
        match self {
            Self::VerifiedDeployment => ExportKind::VerifiedDeployment,
            Self::ResearchSnapshot => ExportKind::ResearchSnapshot,
        }
    }
}

/// Review action schema enum (`mark_suspect`, `confirm_invalidated`, `restore_valid`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReviewActionArg {
    MarkSuspect,
    ConfirmInvalidated,
    RestoreValid,
}

impl ReviewActionArg {
    /// Converts into [`ReviewAction`].
    #[must_use]
    pub const fn into_core(self) -> ReviewAction {
        match self {
            Self::MarkSuspect => ReviewAction::MarkSuspect,
            Self::ConfirmInvalidated => ReviewAction::ConfirmInvalidated,
            Self::RestoreValid => ReviewAction::RestoreValid,
        }
    }
}

/// Operation selector for `brachis_evaluate(action="review_measurement")`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReviewOperationArg {
    #[default]
    ReviewMeasurement,
    ClaimLease,
    PrepareAttempt,
    ReconcileJob,
    CloseInvalidTrial,
    SetLifecycle,
    AdoptAttempt,
}

/// External job lifecycle status schema enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExternalJobStateArg {
    #[default]
    Queued,
    Running,
    Succeeded,
    Failed,
    TimedOut,
    Cancelled,
    Unknown,
}

impl ExternalJobStateArg {
    /// Converts into [`ExternalJobState`].
    #[must_use]
    pub const fn into_core(self) -> ExternalJobState {
        match self {
            Self::Queued => ExternalJobState::Queued,
            Self::Running => ExternalJobState::Running,
            Self::Succeeded => ExternalJobState::Succeeded,
            Self::Failed => ExternalJobState::Failed,
            Self::TimedOut => ExternalJobState::TimedOut,
            Self::Cancelled => ExternalJobState::Cancelled,
            Self::Unknown => ExternalJobState::Unknown,
        }
    }
}

/// Cost basis schema enum (`actual`, `estimated`, `zero`, `unknown`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CostBasisArg {
    Actual,
    Estimated,
    Zero,
    Unknown,
}

impl CostBasisArg {
    /// Converts into [`CostBasis`].
    #[must_use]
    pub const fn into_core(self) -> CostBasis {
        match self {
            Self::Actual => CostBasis::Actual,
            Self::Estimated => CostBasis::Estimated,
            Self::Zero => CostBasis::Zero,
            Self::Unknown => CostBasis::Unknown,
        }
    }
}

/// Input parameters for read-only `brachis_diagnose(action="recovery_state")`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryStateParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub after_event_seq: u64,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub mechanism_query: Option<String>,
    #[serde(default)]
    pub parent_id_filter: Option<String>,
    #[serde(default = "default_recovery_page_limit")]
    pub page_limit: usize,
    #[serde(default)]
    pub insight_offset: usize,
    #[serde(default)]
    pub expected_snapshot_revision: Option<u64>,
}

/// Identity field group in `RecoveryStateOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryIdentityDto {
    pub contract_version: u32,
    pub run_id: String,
    pub revision: u64,
    pub last_event_seq: u64,
    pub engine_build_id: String,
    pub config_hash: String,
    pub protocol_hash: String,
    pub lifecycle_state: String,
    pub read_only_mode: bool,
    #[serde(default)]
    pub execution_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub competition_id: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub process_instance_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executable_sha256: Option<String>,
}

/// Compact summary of an evaluation attempt surfaced in recovery snapshots.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EvaluationAttemptDto {
    pub attempt_id: String,
    pub evaluation_id: String,
    pub candidate_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trial_id: Option<u64>,
    pub source_hash: String,
    pub expected_execution_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_execution_hash: Option<String>,
    pub manifest_verified: bool,
    pub is_retest: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    pub lease_epoch: u64,
    pub job_status: String,
    pub measurement_state: String,
    pub settled: bool,
}

/// Pending hyperparameter trial surfaced in recovery snapshots.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PendingTrialDto {
    pub trial_id: u64,
    pub params: std::collections::BTreeMap<String, Value>,
    pub state: String,
}

/// In-flight field group in `RecoveryStateOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryInFlightDto {
    pub active_ticket_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frozen_unprepared_candidates: Vec<String>,
    pub prepared_attempts: Vec<EvaluationAttemptDto>,
    pub running_or_unknown_attempts: Vec<EvaluationAttemptDto>,
    pub pending_valid_trials: Vec<PendingTrialDto>,
    pub invalid_pending_trials: Vec<PendingTrialDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_owner: Option<String>,
    pub lease_epoch: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<String>,
    pub has_write_lease: bool,
}

/// Compact ordered event delta entry in `RecoveryUnprocessedDto`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RunEventDto {
    pub event_seq: u64,
    pub revision: u64,
    pub event_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    pub payload_hash: String,
}

/// Completed-but-unprocessed field group in `RecoveryStateOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryUnprocessedDto {
    pub unsettled_completed_attempts: Vec<EvaluationAttemptDto>,
    pub suspect_candidates: Vec<String>,
    pub needs_retest_candidates: Vec<String>,
    pub pending_outbox_count: usize,
    pub delta_events: Vec<RunEventDto>,
}

/// Mechanism-matched historical failure entry in `RecoveryJudgmentDto`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MatchedFailureDto {
    pub source_kind: String,
    pub object_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paradigm: Option<String>,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_patterns: Vec<String>,
    pub match_reasons: Vec<String>,
}

/// Tracked algorithmic paradigm attempt entry in `RecoveryJudgmentDto`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ParadigmAttemptDto {
    pub id: String,
    pub run_id: String,
    pub paradigm: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_mode: Option<String>,
    pub hypothesis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub achieved_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bottleneck_delta: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence_summary: Option<String>,
    pub created_at: String,
}

/// Judgment basis field group in `RecoveryStateOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryJudgmentDto {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_champion_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_champion_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comparison_baseline_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comparison_baseline_score: Option<f64>,
    pub distribution_specialists: Vec<String>,
    pub matched_failures: Vec<MatchedFailureDto>,
    #[serde(default)]
    pub paradigm_attempts: Vec<ParadigmAttemptDto>,
}

/// Usage accounting summary DTO (`E13`, `R14`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct UsageSummaryDto {
    pub known_total_cost_usd: f64,
    pub actual_cost_usd: f64,
    pub estimated_cost_usd: f64,
    #[serde(default)]
    pub list_cost_usd: f64,
    #[serde(default)]
    pub failed_attempt_cost_usd: f64,
    #[serde(default)]
    pub failed_attempt_events: u64,
    pub zero_cost_events: u64,
    pub unknown_cost_events: u64,
    pub total_tokens: u64,
    pub total_events: u64,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub by_source: std::collections::BTreeMap<String, SourceUsageSummaryDto>,
}

/// Resource & budget field group in `RecoveryStateOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryResourceDto {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pause_reason: Option<String>,
    pub usage: UsageSummaryDto,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remaining_budget_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_authorized_trials: Option<u64>,
    #[serde(default)]
    pub consumed_or_pending_trials: u64,
    pub budget_authorized: bool,
}

/// Actionable next-step prescription in `RecoveryStateOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryNextStepDto {
    pub next_action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_object_id: Option<String>,
    pub preconditions: Vec<String>,
    pub reason: String,
    pub allowed_actions: Vec<String>,
    pub forbidden_actions: Vec<String>,
    pub expected_revision: u64,
}

/// Pagination cursors in `RecoveryStateOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryCursorsDto {
    #[serde(default)]
    pub pinned_revision: u64,
    pub next_event_seq: u64,
    pub has_more_events: bool,
    pub insights_total: usize,
    pub next_insight_offset: usize,
    pub has_more_insights: bool,
}

/// Machine-readable recovery snapshot returned by `brachis_diagnose(action="recovery_state")` (`Section 5.1`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryStateOutput {
    pub identity: RecoveryIdentityDto,
    pub in_flight: RecoveryInFlightDto,
    pub unprocessed: RecoveryUnprocessedDto,
    pub judgment: RecoveryJudgmentDto,
    pub resources: RecoveryResourceDto,
    pub next_step: RecoveryNextStepDto,
    pub cursors: RecoveryCursorsDto,
}

/// Input parameters for `brachis_evaluate(action="review_measurement")` (covering measurement review/invalidation,
/// write-lease claims, prepared attempt freezing, external job reconciliation, and invalid trial close).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ReviewMeasurementParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub operation: ReviewOperationArg,
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub expected_revision: Option<u64>,
    // --- ReviewMeasurement fields ---
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(default)]
    pub measurement_id: Option<String>,
    #[serde(default)]
    pub action: Option<ReviewActionArg>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub evidence: Option<Value>,
    #[serde(default)]
    pub replacement_measurement_id: Option<String>,
    #[serde(default)]
    pub reviewer: Option<String>,
    // --- ClaimLease / SetLifecycle / AdoptAttempt fields ---
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default = "default_lease_ttl_secs")]
    pub ttl_secs: i64,
    #[serde(default)]
    pub force_takeover: bool,
    #[serde(default)]
    pub adopt_in_flight: bool,
    #[serde(default)]
    pub lifecycle_state: Option<RunLifecycleStateArg>,
    #[serde(default)]
    pub max_authorized_trials: Option<u64>,
    #[serde(default)]
    pub max_authorized_tickets: Option<u64>,
    // --- PrepareAttempt / ReconcileJob fields ---
    #[serde(default)]
    pub attempt_id: Option<String>,
    #[serde(default)]
    pub evaluation_id: Option<String>,
    #[serde(default)]
    pub ticket_id: Option<String>,
    #[serde(default)]
    pub baseline_id: Option<String>,
    #[serde(default)]
    pub trial_id: Option<u64>,
    #[serde(default)]
    pub source_hash: Option<String>,
    #[serde(default)]
    pub build_hash: Option<String>,
    #[serde(default)]
    pub expected_execution_hash: Option<String>,
    #[serde(default)]
    pub protocol_hash: Option<String>,
    #[serde(default)]
    pub requested_tier: Option<TierArg>,
    #[serde(default)]
    pub requested_external_tier: Option<ExternalTierArg>,
    #[serde(default)]
    pub job_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
    #[serde(default)]
    pub job_status: Option<ExternalJobStateArg>,
    #[serde(default)]
    pub actual_execution_hash: Option<String>,
    #[serde(default)]
    pub manifest_verified: Option<bool>,
    #[serde(default)]
    pub stage_reached: Option<u32>,
    #[serde(default)]
    pub effective_tier: Option<TierArg>,
    #[serde(default)]
    pub effective_external_tier: Option<ExternalTierArg>,
    #[serde(default)]
    pub stop_reason: Option<String>,
    #[serde(default)]
    pub settle: bool,
}

/// Output returned by `brachis_evaluate(action="review_measurement")`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ReviewMeasurementOutput {
    pub run_id: String,
    pub operation: String,
    pub committed_revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_seq: Option<u64>,
    #[serde(default)]
    pub idempotent_replay: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub review_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_state: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_state: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rebuilt_derived_state: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restored_champion_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restored_best_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baseline_dependent_retest_candidates: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preserved_descendant_candidates: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub invalidated_export_receipt_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_granted: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_owner: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_epoch: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adopted_attempt_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lifecycle_state: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pause_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attempt: Option<EvaluationAttemptDto>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stale_lease_archived: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub closed_trial_id: Option<u64>,
}

/// Input parameters for `brachis_evolve(action="record_usage")` (`Section 6.3`, `E13`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct RecordUsageParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    pub usage_id: String,
    pub source: String,
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(default)]
    pub attempt_id: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub input_tokens: Option<u64>,
    #[serde(default)]
    pub output_tokens: Option<u64>,
    #[serde(default)]
    pub total_tokens: Option<u64>,
    #[serde(default)]
    pub actual_cost_usd: Option<f64>,
    #[serde(default)]
    pub list_cost_usd: Option<f64>,
    #[serde(default)]
    pub cost_basis: Option<CostBasisArg>,
    #[serde(default)]
    pub missing_reason: Option<String>,
    #[serde(default)]
    pub execution_ms: Option<u64>,
    #[serde(default)]
    pub credibility: Option<String>,
}

/// Output returned by `brachis_evolve(action="record_usage")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecordUsageOutput {
    pub run_id: String,
    pub usage_id: String,
    pub newly_recorded: bool,
    pub resolved_cost_basis: String,
    pub summary: UsageSummaryDto,
}
