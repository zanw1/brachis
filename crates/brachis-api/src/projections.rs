//! Unified projection DTOs shared across `brachis-api`, `brachis-mcp`, `brachis-cli`, and `brachis-ui`.
//!
//! Replaces duplicated DTO definitions previously split between `brachis-mcp/src/types*.rs`
//! and `brachis-ui/src/state/{dtos,architecture}.rs`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use crate::types::*;

/// Actionable saturation diagnostics distinguishing true stagnation from pre-gate stalls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaturationViewDto {
    pub valid_evals_since_champion: u64,
    pub pregate_rejected_streak: u64,
    #[serde(default)]
    pub valid_evaluations: u64,
    #[serde(default)]
    pub total_evaluations: u64,
    pub effective_eval_ratio: f64,
    pub recent_best_rel_gain: f64,
    pub advice: String,
    pub reason: String,
}

/// Persisted domain & supernet task profile surfaced across API and UI views.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskProfileViewDto {
    pub problem_keywords: Vec<String>,
    pub compile_tax_pct: f64,
    pub instance_count: usize,
    pub instance_cost_cv: f64,
    pub is_grid_or_gf2: bool,
    pub is_sparse_graph: bool,
    pub max_integer_bits: usize,
    pub incumbent_steady_ms: Option<f64>,
    pub target_steady_ms: Option<f64>,
    pub gap_ratio_eta: Option<f64>,
    pub supernet_tier: String,
    pub recommended_mode: String,
    pub matched_card_ids: Vec<String>,
    pub notes: Vec<String>,
}

/// AHE 2-Bit falsifiable `ChangeManifest` attribution summary for a candidate or run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttributionViewDto {
    pub outcome: String,
    pub score_improved: bool,
    pub prediction_hit: Option<bool>,
    pub observed_metric: String,
    pub baseline_value: Option<f64>,
    pub candidate_value: Option<f64>,
    pub observed_delta_pct: Option<f64>,
    pub reason: String,
}

/// Compact summary of persisted `true_supernet_state` (EBR, SXM, ASG, MaAS DAG, strategy space).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SupernetSummaryViewDto {
    pub ebr_updates: u64,
    pub ebr_delta_conv: f64,
    pub asg_state_count: usize,
    pub asg_last_state: Option<String>,
    pub dag_policy_updates: u64,
    pub last_active_operator: Option<String>,
    pub strategy_candidate_count: usize,
    pub sxm_assigned_count: usize,
}

/// Single recorded problem-regime transition returned in architecture views.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchTransitionViewDto {
    pub iteration: u64,
    pub from_regime: String,
    pub to_regime: String,
    pub reason: String,
    pub trigger_signals: BTreeMap<String, f64>,
}

/// Latest PES (`Plan-Execute-Evaluate-Summarize`) digest rendered across API and UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PesSummaryViewDto {
    pub iteration: u64,
    pub outcome_nature: String,
    pub causal_factor: String,
    pub sibling_rank: Option<usize>,
    pub lineage_weight: f64,
    pub recommended_next_action: String,
}

/// Island telemetry combined with its functional specialization role and migration counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IslandRoleViewDto {
    pub island_id: usize,
    pub role: String,
    pub size: usize,
    pub generation: u64,
    pub best_score: Option<f64>,
    pub mean_score: Option<f64>,
    pub diversity: f64,
    pub stagnation_steps: u64,
    pub inbound_migrations: usize,
    pub outbound_migrations: usize,
}

/// Snapshot of one physical `BranchGrid` slot (`b0..b{W-1}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchSlotViewDto {
    pub branch_index: usize,
    pub island_id: usize,
    pub origin: String,
    pub direction_id: Option<String>,
    pub baseline_mode: String,
    pub refine_step: usize,
    pub max_refine_steps: usize,
    pub head_score: Option<f64>,
    pub status: String,
}

/// Summary row for one tracked direction inside the 9-state `DirectionCatalog`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectionSummaryViewDto {
    pub id: String,
    pub title: String,
    pub status: String,
    pub total_attempts: usize,
    pub valid_attempts: usize,
    pub improvements: usize,
    pub stall_streak: usize,
    pub best_score: Option<f64>,
    pub target_bottleneck: String,
}

/// Single specialist member inside the persisted Hydra portfolio.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortfolioMemberViewDto {
    pub candidate_id: String,
    pub label: String,
    pub instance_count: usize,
    pub total_cost_ms: f64,
    pub shapley_share: f64,
}

/// Aggregated Hydra specialist portfolio metrics (VBS vs single best + Shapley shares).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PortfolioSummaryViewDto {
    pub member_count: usize,
    pub vbs_total_cost_ms: f64,
    pub single_best_cost_ms: f64,
    pub vbs_gap_pct: f64,
    pub members: Vec<PortfolioMemberViewDto>,
}

/// Summary row for one extracted (and optionally AST-verified) MDL primitive.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrimitiveSummaryViewDto {
    pub id: String,
    pub name: String,
    pub language: String,
    pub arity: usize,
    pub occurrence_count: usize,
    pub mdl_utility: i64,
    pub verified: bool,
    pub verification_note: Option<String>,
    pub snippet: String,
}

/// Block-level hunk diagnostic returned by `DiagnoseCommand::CounterfactualTci`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HunkAttributionDto {
    pub hunk_index: usize,
    pub file: String,
    pub header: String,
    pub added_lines: usize,
    pub removed_lines: usize,
    pub estimated_contribution: f64,
    pub repair_hint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimal_repair_hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empirical_score_delta: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub phase_deltas_ms: BTreeMap<String, f64>,
}

/// Response returned by `WorkspaceCommand::Snapshot`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotReceiptDto {
    pub run_id: String,
    pub snapshot_id: String,
    pub path: String,
    pub blake3_hex: String,
    pub created_at: String,
    pub total_evaluations: u64,
    pub best_score: Option<f64>,
}

/// Response returned by `WorkspaceCommand::Rollback`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollbackReceiptDto {
    pub run_id: String,
    pub snapshot_id: String,
    pub restored_revision: Option<u64>,
    pub message: String,
    pub snapshot_payload: Value,
}

/// Response returned by `DiagnoseCommand::LineageDiff`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageDiffDto {
    pub run_id: String,
    pub from_id: String,
    pub to_id: String,
    pub added_lines: usize,
    pub removed_lines: usize,
    pub score_delta: Option<f64>,
    pub unified_diff: String,
}

/// Response returned by `DiagnoseCommand::GateMargins`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateMarginsDto {
    pub run_id: String,
    pub gate_attribution: BTreeMap<String, GateCountSummaryDto>,
    pub guard_metrics: BTreeMap<String, f64>,
    pub proxy_mirage_detected: bool,
    pub proxy_mirage_events: u64,
    pub last_mirage_candidate_id: Option<String>,
    pub pending_confirm_ids: Vec<String>,
    pub online_fdr_state: Option<Value>,
    pub e_detector_state: Option<Value>,
    #[serde(default)]
    pub epsilon_t: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon_0: Option<f64>,
    #[serde(default)]
    pub total_violation_phi: f64,
    #[serde(default)]
    pub soft_margins: Vec<brachis_core::eval::SignedMargin>,
    #[serde(default)]
    pub recent_gate_receipts: Vec<brachis_core::governor::GateReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cel_predicate_result: Option<bool>,
}

/// Response returned by `DiagnoseCommand::CounterfactualTci`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CounterfactualTciDto {
    pub run_id: String,
    pub candidate_id: String,
    pub parent_id: Option<String>,
    pub score_delta: Option<f64>,
    pub hunks: Vec<HunkAttributionDto>,
    pub summary: String,
    #[serde(default)]
    pub total_violation_phi: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dominant_hunk_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_receipt: Option<brachis_core::governor::GateReceipt>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub salvageable_hunks: Vec<usize>,
    #[serde(default)]
    pub empirical_mode: bool,
}

/// Response returned by `DiagnoseCommand::Replay`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerReplayDto {
    pub run_id: String,
    pub ledger_path: String,
    pub ok: bool,
    pub event_count: usize,
    pub detail: String,
}

/// 5-check anti-reward-hacking audit attached when `robust_audit=true`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RobustAuditReportDto {
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    pub checks_run: usize,
    #[serde(default)]
    pub checks_skipped: Vec<String>,
    #[serde(default)]
    pub check_details: Vec<String>,
    pub findings: Vec<String>,
}
