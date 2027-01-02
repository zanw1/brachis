//! Typed DTOs for `brachis_workspace(action="capabilities")`, `brachis_evolve(action="freeze_proposal")`,
//! `brachis_evolve(action="commit_external")`, `brachis_diagnose(action="receipt")`, `brachis_diagnose(action="events_since")`,
//! and shared `external_evidence_v1` protocol schemas (`Plan 03 Sections 1–4`, `R01–R14`).

use std::collections::BTreeMap;

use brachis_core::eval::contract::{
    ExecutionMode, ExternalManifestEntryWire, ProtocolContractSpec,
};
use brachis_core::governor::ExternalPairedRoundSample;
use brachis_core::model::EvalTier;
use brachis_core::storage::{RunLifecycleState, SourceUsageSummary};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::types::SearchModeArg;
use crate::types::recovery::ExternalJobStateArg;

const fn default_events_limit() -> usize {
    50
}

/// Execution mode schema enum (`internal` vs strict `external`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionModeArg {
    #[default]
    Internal,
    External,
}

impl ExecutionModeArg {
    /// Converts into [`ExecutionMode`].
    #[must_use]
    pub const fn into_core(self) -> ExecutionMode {
        match self {
            Self::Internal => ExecutionMode::Internal,
            Self::External => ExecutionMode::External,
        }
    }
}

/// Full 5-tier external evaluation cascade tier schema enum (`smoke`, `fast`, `full`, `holdout`, `final`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExternalTierArg {
    Smoke,
    #[serde(alias = "screen", alias = "medium")]
    Fast,
    #[serde(alias = "dev")]
    Full,
    Holdout,
    Final,
}

impl ExternalTierArg {
    /// Converts into [`EvalTier`].
    #[must_use]
    pub const fn into_eval_tier(self) -> EvalTier {
        match self {
            Self::Smoke => EvalTier::Smoke,
            Self::Fast => EvalTier::Fast,
            Self::Full => EvalTier::Full,
            Self::Holdout => EvalTier::Holdout,
            Self::Final => EvalTier::Final,
        }
    }
}

/// Run lifecycle state schema enum for explicit lifecycle governance (`pause`, `resume`, `drain`, `cancel`, `complete`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunLifecycleStateArg {
    Created,
    #[serde(alias = "resume")]
    Running,
    #[serde(alias = "drain")]
    Draining,
    #[serde(alias = "complete")]
    Completed,
    #[serde(alias = "pause")]
    Paused,
    Reconciling,
    Failed,
    #[serde(alias = "cancel")]
    Cancelled,
}

impl RunLifecycleStateArg {
    /// Converts into [`RunLifecycleState`].
    #[must_use]
    pub const fn into_core(self) -> RunLifecycleState {
        match self {
            Self::Created => RunLifecycleState::Created,
            Self::Running => RunLifecycleState::Running,
            Self::Draining => RunLifecycleState::Draining,
            Self::Completed => RunLifecycleState::Completed,
            Self::Paused => RunLifecycleState::Paused,
            Self::Reconciling => RunLifecycleState::Reconciling,
            Self::Failed => RunLifecycleState::Failed,
            Self::Cancelled => RunLifecycleState::Cancelled,
        }
    }
}

const fn default_protocol_contract_ver() -> u32 {
    1
}

/// Portable evaluation protocol fingerprint specification (`Section 2.1`).
/// Rejects machine-specific absolute paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtocolContractDto {
    #[serde(default = "default_protocol_contract_ver")]
    pub contract_version: u32,
    pub dataset_splits: BTreeMap<String, String>,
    pub environment_id: String,
    #[serde(default)]
    pub timing_config: BTreeMap<String, Value>,
    pub primary_metric: String,
    #[serde(default)]
    pub maximize: bool,
    pub metric_unit: String,
    #[serde(default)]
    pub required_metrics: Vec<String>,
    pub statistical_method: String,
    #[serde(default)]
    pub require_verified_manifest: bool,
    #[serde(default)]
    pub require_null_ablation: bool,
}

impl ProtocolContractDto {
    /// Converts into [`ProtocolContractSpec`].
    #[must_use]
    pub fn into_core(self) -> ProtocolContractSpec {
        ProtocolContractSpec {
            contract_version: self.contract_version,
            dataset_splits: self.dataset_splits,
            environment_id: self.environment_id,
            timing_config: self.timing_config,
            primary_metric: self.primary_metric,
            maximize: self.maximize,
            metric_unit: self.metric_unit,
            required_metrics: self.required_metrics,
            statistical_method: self.statistical_method,
            require_verified_manifest: self.require_verified_manifest,
            require_null_ablation: self.require_null_ablation,
        }
    }
}

/// Cross-process manifest entry DTO accepting both `Brachis` (`relative_path`, `file_kind`,
/// `executable`, `byte_len`, `sha256`) and `makefun-ops` (`path`, `type`, `exec` (`0|1|bool`), `bytes`, `sha256`) wire keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExternalManifestEntryDto {
    #[serde(alias = "path")]
    pub relative_path: String,
    #[serde(default, alias = "type")]
    pub file_kind: Option<String>,
    #[serde(default, alias = "exec")]
    pub executable: Option<Value>,
    #[serde(alias = "bytes")]
    pub byte_len: u64,
    pub sha256: String,
}

impl ExternalManifestEntryDto {
    /// Converts into [`ExternalManifestEntryWire`].
    #[must_use]
    pub fn into_wire(self) -> ExternalManifestEntryWire {
        ExternalManifestEntryWire {
            relative_path: self.relative_path,
            file_kind: self.file_kind,
            executable: self.executable,
            byte_len: self.byte_len,
            sha256: self.sha256,
        }
    }
}

/// Per-source usage accounting breakdown DTO (`R14`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SourceUsageSummaryDto {
    pub events: u64,
    pub actual_cost_usd: f64,
    pub estimated_cost_usd: f64,
    pub list_cost_usd: f64,
    pub unknown_cost_events: u64,
    pub total_tokens: u64,
    pub execution_ms: u64,
}

impl From<&SourceUsageSummary> for SourceUsageSummaryDto {
    fn from(s: &SourceUsageSummary) -> Self {
        Self {
            events: s.events as u64,
            actual_cost_usd: s.actual_cost_usd,
            estimated_cost_usd: s.estimated_cost_usd,
            list_cost_usd: s.list_cost_usd,
            unknown_cost_events: s.unknown_cost_events as u64,
            total_tokens: s.total_tokens,
            execution_ms: s.execution_ms,
        }
    }
}

/// Input parameters for read-only `brachis_workspace(action="capabilities")` (`Section 1`, `R01`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CapabilitiesParams {
    #[serde(default)]
    pub min_contract_version: Option<u32>,
    #[serde(default)]
    pub required_capabilities: Vec<String>,
    #[serde(default)]
    pub required_optimizers: Vec<String>,
    #[serde(default)]
    pub fail_on_incompatible: bool,
}

/// Authoritative build, process, feature, and capability handshake payload returned by `brachis_workspace(action="capabilities")` (`R01`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CapabilitiesOutput {
    pub contract_version: u32,
    pub package_version: String,
    pub engine_build_id: String,
    pub git_head: String,
    pub git_dirty: bool,
    pub source_tree_sha256: String,
    pub build_profile: String,
    pub target_triple: String,
    pub compiled_features: Vec<String>,
    pub capabilities: Vec<String>,
    pub supported_optimizers: Vec<String>,
    pub supported_execution_modes: Vec<String>,
    pub tool_count: usize,
    pub tool_names: Vec<String>,
    pub tools_schema_sha256: String,
    pub process_pid: u32,
    pub process_instance_id: String,
    pub started_at_utc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub executable_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub executable_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binary_stale_warning: Option<String>,
    pub compatible: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_optimizers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incompatibility_reasons: Vec<String>,
}

/// Input parameters for `brachis_evolve(action="freeze_proposal")` (`Section 2.2`, `R02`, `R03`, `R10`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct FreezeProposalParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
    #[serde(default)]
    pub expected_revision: Option<u64>,
    #[serde(default)]
    pub ticket_id: Option<String>,
    #[serde(default)]
    pub tpe_trial_id: Option<u64>,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub secondary_parent_ids: Vec<String>,
    #[serde(default)]
    pub island_id: Option<usize>,
    #[serde(default)]
    pub branch_index: Option<usize>,
    #[serde(default)]
    pub entrypoint_path: Option<String>,
    #[serde(default)]
    pub candidate_files: BTreeMap<String, String>,
    #[serde(default)]
    pub candidate_paths: Vec<String>,
    #[serde(default)]
    pub generated_runtime_entries: Vec<ExternalManifestEntryDto>,
    #[serde(default)]
    pub build_hash: Option<String>,
    #[serde(default)]
    pub protocol_hash: Option<String>,
    #[serde(default)]
    pub paradigm: Option<String>,
    #[serde(default)]
    pub search_mode: Option<SearchModeArg>,
    pub hypothesis: String,
    #[serde(default)]
    pub is_seed: bool,
    #[serde(default)]
    pub thought: Option<String>,
}

/// Output receipt returned by `brachis_evolve(action="freeze_proposal")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FreezeProposalOutput {
    pub run_id: String,
    pub candidate_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_tpe_trial_id: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tpe_param_rebound: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub closed_original_trial_id: Option<u64>,
    pub source_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build_hash: Option<String>,
    pub expected_execution_hash: String,
    pub protocol_hash: String,
    pub committed_revision: u64,
    pub event_seq: u64,
    #[serde(default)]
    pub idempotent_replay: bool,
    pub source_uri: String,
}

/// Paired execution round sample DTO submitted inside `brachis_evolve(action="commit_external")` (`Section 3.2`, `R11`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PairedRoundSampleDto {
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

impl PairedRoundSampleDto {
    /// Converts into [`ExternalPairedRoundSample`].
    #[must_use]
    pub fn into_core(self) -> ExternalPairedRoundSample {
        ExternalPairedRoundSample {
            round_index: self.round_index,
            candidate_id: self.candidate_id,
            baseline_id: self.baseline_id,
            candidate_value: self.candidate_value,
            baseline_value: self.baseline_value,
            null_value: self.null_value,
            invocation_id: self.invocation_id,
            warmup: self.warmup,
        }
    }
}

/// Input parameters for single-transaction `brachis_evolve(action="commit_external")` (`Section 2.2`, `3.1–3.2`, `R04–R11`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CommitExternalResultParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
    #[serde(default)]
    pub expected_revision: Option<u64>,
    pub attempt_id: String,
    #[serde(default)]
    pub evaluation_id: Option<String>,
    #[serde(default)]
    pub job_id: Option<String>,
    pub job_status: ExternalJobStateArg,
    #[serde(default)]
    pub requested_tier: Option<ExternalTierArg>,
    #[serde(default)]
    pub stage_reached: Option<u32>,
    #[serde(default)]
    pub effective_tier: Option<ExternalTierArg>,
    #[serde(default)]
    pub stop_reason: Option<String>,
    pub protocol_hash: String,
    #[serde(default)]
    pub baseline_id: Option<String>,
    #[serde(default)]
    pub primary_score: Option<f64>,
    #[serde(default)]
    pub score_unit: Option<String>,
    #[serde(default)]
    pub scalar_scores: BTreeMap<String, f64>,
    #[serde(default)]
    pub per_task_scores: BTreeMap<String, f64>,
    #[serde(default)]
    pub phase_breakdown_ms: BTreeMap<String, f64>,
    #[serde(default)]
    pub compile_tax_ms: Option<f64>,
    #[serde(default)]
    pub duration_ms: u64,
    #[serde(default)]
    pub correctness_passed: Option<bool>,
    #[serde(default)]
    pub determinism_passed: Option<bool>,
    #[serde(default)]
    pub resource_limits_passed: Option<bool>,
    #[serde(default)]
    pub candidate_runtime_hash: Option<String>,
    #[serde(default)]
    pub candidate_runtime_entries: Option<Vec<ExternalManifestEntryDto>>,
    #[serde(default)]
    pub baseline_runtime_hash: Option<String>,
    #[serde(default)]
    pub baseline_runtime_entries: Option<Vec<ExternalManifestEntryDto>>,
    #[serde(default)]
    pub paired_rounds: Vec<PairedRoundSampleDto>,
    #[serde(default)]
    pub candidate_samples: Vec<f64>,
    #[serde(default)]
    pub baseline_samples: Vec<f64>,
    #[serde(default)]
    pub null_model_delta: Option<f64>,
    #[serde(default)]
    pub holdout_authorization_id: Option<String>,
    #[serde(default)]
    pub linked_usage_ids: Vec<String>,
    #[serde(default)]
    pub error_message: Option<String>,
    #[serde(default)]
    pub raw_evidence: Value,
}

/// Persisted judgment receipt returned by `brachis_evolve(action="commit_external")` (`Section 3.1`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CommitExternalResultOutput {
    pub receipt_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    pub engine_run_id: String,
    pub evaluation_id: String,
    pub attempt_id: String,
    pub candidate_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trial_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trial_state: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measurement_id: Option<String>,
    pub protocol_hash: String,
    pub evidence_hash: String,
    pub requested_tier: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage_reached: Option<u32>,
    pub effective_tier: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_unit: Option<String>,
    #[serde(default)]
    pub ablation_unverified: bool,
    pub measurement_verdict: String,
    pub promotion_verdict: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reject_or_hold_reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub linked_usage_ids: Vec<String>,
    pub committed_revision: u64,
    pub event_seq: u64,
    #[serde(default)]
    pub idempotent_replay: bool,
}

/// Input parameters for read-only `brachis_diagnose(action="receipt")` (`Section 2.2`, `R05`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct GetReceiptParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub attempt_id: Option<String>,
    #[serde(default)]
    pub evaluation_id: Option<String>,
}

/// Read-only receipt lookup result returned by `brachis_diagnose(action="receipt")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GetReceiptOutput {
    pub run_id: String,
    pub found: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caller_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub committed_revision: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response: Option<Value>,
}

/// Full append-only run event entry returned by `brachis_diagnose(action="events_since")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EventDetailDto {
    pub event_seq: u64,
    pub revision: u64,
    pub event_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    pub payload_hash: String,
    #[serde(default)]
    pub payload: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub operator: Option<String>,
    pub created_at: String,
}

/// Input parameters for read-only `brachis_diagnose(action="events_since")` (`Section 2.2`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct EventsSinceParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub after_event_seq: u64,
    #[serde(default = "default_events_limit")]
    pub limit: usize,
    #[serde(default)]
    pub include_payload: bool,
}

/// Paginated event stream delta returned by `brachis_diagnose(action="events_since")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EventsSinceOutput {
    pub run_id: String,
    pub current_revision: u64,
    pub last_event_seq: u64,
    pub next_event_seq: u64,
    pub has_more: bool,
    pub events: Vec<EventDetailDto>,
}
