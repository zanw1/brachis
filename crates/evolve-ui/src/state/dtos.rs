//! Serializable DTO types returned by `/api/*` REST endpoints.

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use evolve_core::storage::StrategyHistoryRow;
use evolve_core::{InsightSnapshot, ParadigmAttempt, TpeTrial};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use evolve_core::storage::{
    IslandStateRow as IslandDto, MeasurementDetailRow as MeasurementRowDto,
    ParetoRow as ParetoEntryDto,
};

use super::finite_opt;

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

/// Persisted domain & supernet task profile surfaced in Evolve-Next views.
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

/// High-level summary of one persisted evolution run listed in the dashboard sidebar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummaryDto {
    pub id: String,
    pub name: Option<String>,
    pub preset: String,
    pub status: String,
    pub baseline_score: Option<f64>,
    pub best_score: Option<f64>,
    pub best_candidate_id: Option<String>,
    pub iteration: u64,
    pub max_iterations: u64,
    pub total_evaluations: u64,
    pub accepted_count: u64,
    pub rejected_count: u64,
    pub stagnation_steps: u64,
    pub total_cost_usd: f64,
    pub max_cost_usd: Option<f64>,
    pub num_islands: usize,
    pub db_path: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Single evaluation point plotted along the score / CPU progression curve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurvePointDto {
    pub candidate_id: String,
    pub iteration: u64,
    pub generation: u64,
    pub island_id: usize,
    pub score: Option<f64>,
    pub incumbent_score: Option<f64>,
    pub cpu_us: Option<f64>,
    pub incumbent_cpu_us: Option<f64>,
    pub status: String,
    pub accepted: bool,
    pub gate_label: String,
    pub variation_op: Option<String>,
    pub migrant: bool,
    pub is_new_best: bool,
    pub created_at: DateTime<Utc>,
}

/// Compact row summarizing one candidate program in ranked leaderboard tables.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateSummaryDto {
    pub id: String,
    pub parent_id: Option<String>,
    pub island_id: usize,
    pub generation: u64,
    pub iteration_found: u64,
    pub score: Option<f64>,
    pub cpu_us: Option<f64>,
    pub status: String,
    pub accepted: bool,
    pub variation_op: Option<String>,
    pub migrant: bool,
    pub offspring_count: u64,
    pub language: String,
    pub created_at: DateTime<Utc>,
}

/// Cumulative USD and token consumption gauges for the run budget panel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetDto {
    pub total_cost_usd: f64,
    pub max_cost_usd: Option<f64>,
    pub total_tokens: u64,
    pub max_total_tokens: Option<u64>,
    pub cost_ratio: Option<f64>,
    pub token_ratio: Option<f64>,
}

/// Single profiler hotspot entry displayed in the candidate inspection drawer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HotspotDto {
    pub function: String,
    pub location: String,
    pub pct_time: Option<f64>,
    pub self_time_ms: Option<f64>,
}

/// Full inspection payload for one candidate program (source, metrics, logs, hotspots).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgramDetailDto {
    pub id: String,
    pub run_id: String,
    pub parent_id: Option<String>,
    pub secondary_parent_ids: Vec<String>,
    pub island_id: usize,
    pub generation: u64,
    pub iteration_found: u64,
    pub language: String,
    pub code_hash: String,
    pub git_oid: Option<String>,
    pub code: String,
    pub code_truncated: bool,
    pub score: Option<f64>,
    pub cpu_us: Option<f64>,
    pub status: String,
    pub accepted: bool,
    pub gate_label: String,
    pub variation_op: Option<String>,
    pub migrant: bool,
    pub offspring_count: u64,
    #[serde(default)]
    pub candidate_files: BTreeMap<String, String>,
    #[serde(default)]
    pub entrypoint_path: Option<String>,
    #[serde(default)]
    pub paradigm: Option<String>,
    #[serde(default)]
    pub search_mode: Option<String>,
    #[serde(default)]
    pub branch_index: Option<usize>,
    #[serde(default)]
    pub acceptance: String,
    #[serde(default)]
    pub stepping_stone_reason: Option<String>,
    #[serde(default)]
    pub promotion_reason: Option<String>,
    #[serde(default)]
    pub ast_tokens: Option<f64>,
    #[serde(default)]
    pub per_instance_cost_ms: BTreeMap<String, f64>,
    pub metrics: BTreeMap<String, Value>,
    pub features: BTreeMap<String, Value>,
    pub per_task_scores: BTreeMap<String, Value>,
    pub scalar_scores: BTreeMap<String, Value>,
    pub metadata: BTreeMap<String, Value>,
    pub error_message: Option<String>,
    pub stdout_excerpt: String,
    pub stderr_excerpt: String,
    pub trace_summary: Option<String>,
    pub hotspots: Vec<HotspotDto>,
    pub measurements: Vec<MeasurementRowDto>,
    #[serde(default)]
    pub attribution: Option<AttributionViewDto>,
    pub created_at: DateTime<Utc>,
}

/// One line inside a structured unified diff rendered in the diff viewer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffLineDto {
    pub kind: String,
    pub old_line: Option<usize>,
    pub new_line: Option<usize>,
    pub text: String,
}

/// Structured diff comparing a candidate against its parent program.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffResponseDto {
    pub candidate_id: String,
    pub parent_id: Option<String>,
    pub secondary_parent_ids: Vec<String>,
    pub is_seed: bool,
    pub added: usize,
    pub removed: usize,
    pub truncated: bool,
    pub unified: String,
    pub lines: Vec<DiffLineDto>,
}

/// Single occupied MAP-Elites grid cell returned by `/api/runs/{id}/map-elites`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapEliteCellDto {
    pub island_id: usize,
    pub cell_key: String,
    pub candidate_id: String,
    pub score: Option<f64>,
    pub cpu_us: Option<f64>,
    pub features: BTreeMap<String, f64>,
    pub variation_op: Option<String>,
    pub status: String,
    pub generation: u64,
    pub migrant: bool,
    pub updated_at: DateTime<Utc>,
}

/// Observed `[min, max]` range for one behavioral feature dimension.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureBoundDto {
    pub name: String,
    pub min: f64,
    pub max: f64,
}

/// Complete MAP-Elites archive snapshot for the heatmap visualization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapElitesDto {
    pub run_id: String,
    pub feature_dimensions: Vec<String>,
    pub available_dimensions: Vec<String>,
    pub feature_bins: usize,
    pub scaling: String,
    pub selected_island: Option<usize>,
    pub islands: Vec<usize>,
    pub total_capacity: usize,
    pub occupied_cells: usize,
    pub fill_rate: f64,
    pub bounds: Vec<FeatureBoundDto>,
    pub cells: Vec<MapEliteCellDto>,
}

/// Candidate plotted in the multi-objective / per-task Pareto scatter plot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParetoCandidateDto {
    pub candidate_id: String,
    pub island_id: usize,
    pub generation: u64,
    pub score: Option<f64>,
    pub cpu_us: Option<f64>,
    pub status: String,
    pub variation_op: Option<String>,
    pub is_frontier: bool,
    pub frontier_keys: Vec<String>,
    pub values: BTreeMap<String, f64>,
}

/// Pareto frontier snapshot combining persisted frontier rows and candidate coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParetoDto {
    pub run_id: String,
    pub source: String,
    pub frontier_types: Vec<String>,
    pub selected_type: Option<String>,
    pub dimensions: Vec<String>,
    #[serde(default)]
    pub objective_directions: BTreeMap<String, String>,
    pub frontier_count: usize,
    pub dominated_count: usize,
    pub entries: Vec<ParetoEntryDto>,
    pub candidates: Vec<ParetoCandidateDto>,
}

/// Node in the evolutionary lineage DAG visualization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeNodeDto {
    pub id: String,
    pub parent_id: Option<String>,
    pub secondary_parent_ids: Vec<String>,
    pub island_id: usize,
    pub generation: u64,
    pub iteration_found: u64,
    pub score: Option<f64>,
    pub cpu_us: Option<f64>,
    pub status: String,
    pub accepted: bool,
    pub variation_op: Option<String>,
    pub migrant: bool,
    pub offspring_count: u64,
    pub is_best: bool,
    pub created_at: DateTime<Utc>,
}

/// Directed parent-to-child or merge edge in the lineage DAG.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeEdgeDto {
    pub from: String,
    pub to: String,
    pub kind: String,
}

/// Complete lineage tree payload backing the interactive ancestry graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageTreeDto {
    pub run_id: String,
    pub nodes: Vec<TreeNodeDto>,
    pub edges: Vec<TreeEdgeDto>,
    pub max_generation: u64,
}

/// Per-arm statistics rendered in the multi-armed bandit diagnostics panel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BanditArmDto {
    pub name: String,
    pub score: Option<f64>,
    pub n_submitted: f64,
    pub n_completed: f64,
    pub effective_n: f64,
    pub virtual_loss: f64,
    pub n_failed: f64,
    pub failure_ema: f64,
    pub mean_cost: Option<f64>,
    pub total_cost: f64,
    pub raw_extra: BTreeMap<String, Value>,
}

/// Decoded state of one named bandit/scheduler checkpoint row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BanditStateDto {
    pub name: String,
    pub format: String,
    pub non_finite_fields: Vec<String>,
    pub baseline: Option<f64>,
    pub obs_min: Option<f64>,
    pub obs_max: Option<f64>,
    pub arms: Vec<BanditArmDto>,
    pub raw_state: Value,
    pub updated_at: DateTime<Utc>,
}

/// Combined budget and bandit scheduler telemetry for a run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BanditDto {
    pub run_id: String,
    pub budget: BudgetDto,
    pub schedulers: Vec<BanditStateDto>,
}

/// Single cross-island migration or island-spawn timeline event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigrationEventDto {
    pub seq: Option<u64>,
    pub kind: String,
    pub candidate_id: Option<String>,
    pub from_island: Option<usize>,
    pub to_island: Option<usize>,
    pub reason: String,
    pub timestamp: DateTime<Utc>,
}

/// Island state summary and cross-island migration history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigrationsDto {
    pub run_id: String,
    pub islands: Vec<IslandDto>,
    pub migrations: Vec<MigrationEventDto>,
}

/// Aggregated snapshot payload backing the Overview & Curves view.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSnapshotDto {
    pub run: RunSummaryDto,
    pub data_version: i64,
    pub archive_fill_ratio: f64,
    pub map_elites_occupied: usize,
    pub map_elites_capacity: usize,
    pub pareto_count: usize,
    pub best_cpu_us: Option<f64>,
    pub baseline_cpu_us: Option<f64>,
    pub feature_dimensions: Vec<String>,
    pub feature_bins: usize,
    pub budget: BudgetDto,
    pub curve: Vec<CurvePointDto>,
    pub top_candidates: Vec<CandidateSummaryDto>,
    pub islands: Vec<IslandDto>,
    pub latest_insight: Option<InsightSnapshot>,
    #[serde(default)]
    pub search_mode: Option<String>,
    #[serde(default)]
    pub phase_breakdown_ms: BTreeMap<String, f64>,
    #[serde(default)]
    pub compile_tax_pct: Option<f64>,
    #[serde(default)]
    pub available_presets: Vec<String>,
    #[serde(default)]
    pub task_profile: Option<TaskProfileViewDto>,
    #[serde(default)]
    pub supernet_tier: Option<String>,
    #[serde(default)]
    pub gap_ratio_eta: Option<f64>,
    #[serde(default)]
    pub final_win_prob: Option<f64>,
    #[serde(default)]
    pub roi_ms_per_usd: Option<f64>,
    #[serde(default)]
    pub attribution: Option<AttributionViewDto>,
    #[serde(default)]
    pub saturation_status: Option<SaturationViewDto>,
    #[serde(default)]
    pub supernet_summary: Option<SupernetSummaryViewDto>,
    #[serde(default)]
    pub online_fdr_discoveries: Option<u64>,
    #[serde(default)]
    pub online_fdr_alpha_t: Option<f64>,
    #[serde(default)]
    pub online_fdr_tests_run: Option<u64>,
    #[serde(default)]
    pub drift_triggers: Option<u64>,
    #[serde(default)]
    pub anchor_ref_ms: Option<f64>,
}

/// Persisted paradigm attempt row formatted for the Dead-End Paradigm Ledger table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParadigmAttemptDto {
    pub id: String,
    pub paradigm: String,
    #[serde(default)]
    pub search_mode: Option<String>,
    pub status: String,
    #[serde(default)]
    pub baseline_score: Option<f64>,
    #[serde(default)]
    pub achieved_score: Option<f64>,
    #[serde(default)]
    pub delta: Option<f64>,
    pub hypothesis: String,
    #[serde(default)]
    pub failure_reason: Option<String>,
    #[serde(default)]
    pub evidence_summary: Option<String>,
    pub created_at: DateTime<Utc>,
}

impl From<ParadigmAttempt> for ParadigmAttemptDto {
    fn from(a: ParadigmAttempt) -> Self {
        let baseline_score = finite_opt(a.baseline_score);
        let achieved_score = finite_opt(a.achieved_score);
        let delta = match (achieved_score, baseline_score) {
            (Some(ach), Some(base)) => finite_opt(Some(ach - base)),
            _ => None,
        };
        Self {
            id: a.id,
            paradigm: a.paradigm,
            search_mode: a.search_mode.map(|m| m.as_str().to_owned()),
            status: a.status.as_str().to_owned(),
            baseline_score,
            achieved_score,
            delta,
            hypothesis: a.hypothesis,
            failure_reason: a.failure_reason,
            evidence_summary: a.evidence_summary,
            created_at: a.created_at,
        }
    }
}

/// Insights, strategy history, TPE trials, and refuted/abandoned paradigm attempts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsightsDto {
    pub run_id: String,
    pub latest: Option<InsightRowDto>,
    pub history: Vec<InsightRowDto>,
    pub strategies: Vec<StrategyHistoryRow>,
    pub tpe_trials: Vec<TpeTrial>,
    #[serde(default)]
    pub dead_ends: Vec<ParadigmAttemptDto>,
}

/// Persisted insight history row flattened for backwards-compatible JSON wire format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsightRowDto {
    pub id: i64,
    #[serde(flatten)]
    pub insight: InsightSnapshot,
}
