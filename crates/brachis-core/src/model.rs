//! Frozen core domain models shared across all `Brachis` crates.

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

macro_rules! impl_display_inner {
    ($($t:ty),+ $(,)?) => {
        $(impl fmt::Display for $t {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(&self.0, f) }
        })+
    };
}

/// Identifier for an evolution run (UUIDv7 by default, accepts custom slugs).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RunId(pub String);
impl RunId {
    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::now_v7().to_string())
    }
    #[must_use]
    pub fn from_slug(slug: impl Into<String>) -> Self {
        Self(slug.into())
    }
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}
impl Default for RunId {
    fn default() -> Self {
        Self::new()
    }
}
impl From<String> for RunId {
    fn from(v: String) -> Self {
        Self(v)
    }
}
impl From<&str> for RunId {
    fn from(v: &str) -> Self {
        Self(v.to_owned())
    }
}

/// Time-ordered UUIDv7 identifier for a candidate program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CandidateId(pub Uuid);
impl CandidateId {
    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::now_v7())
    }
    #[must_use]
    pub const fn from_uuid(uuid: Uuid) -> Self {
        Self(uuid)
    }
    #[must_use]
    pub const fn as_uuid(&self) -> Uuid {
        self.0
    }
}
impl Default for CandidateId {
    fn default() -> Self {
        Self::new()
    }
}
impl FromStr for CandidateId {
    type Err = uuid::Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self(Uuid::parse_str(s)?))
    }
}

/// Zero-based index identifying an evolutionary island/population.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct IslandId(pub usize);
impl IslandId {
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}
impl From<usize> for IslandId {
    fn from(v: usize) -> Self {
        Self(v)
    }
}

/// Git object identifier (SHA-1 or SHA-256 hex digest).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GitOid(pub String);
impl GitOid {
    #[must_use]
    pub fn new(oid: impl Into<String>) -> Self {
        Self(oid.into())
    }
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Monotonic sequence number in the append-only forensic ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EventSeq(pub u64);
impl EventSeq {
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

impl_display_inner!(RunId, CandidateId, IslandId, GitOid, EventSeq);

/// Scope selector targeting one island, a subset of islands, or the global run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IslandScope {
    Single(IslandId),
    Subset(Vec<IslandId>),
    Global,
}

/// Evaluation cascade tier from fast smoke checks to full/holdout verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalTier {
    Smoke,
    Fast,
    Full,
    Holdout,
    Final,
}

/// Execution status of a candidate evaluation or TPE trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalStatus {
    Pending,
    Passed,
    Failed,
    TimedOut,
    Rejected,
    Skipped,
    Error,
}

/// Variation operator family used to synthesize a proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VariationOpKind {
    Seed,
    Diff,
    FullRewrite,
    Crossover,
    Merge3Way,
    GepaMerge,
    Reflection,
    E1Explore,
    E2Common,
    M1Modify,
    M2Parameter,
    M3Simplify,
    ReEvoShort,
    ReEvoLong,
    MctsExpand,
    TpeSample,
    Manual,
}

/// Summary statistics for repeated benchmark/evaluation samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SampleStats {
    pub mean: f64,
    pub median: f64,
    pub std_dev: f64,
    pub min: f64,
    pub max: f64,
    pub mad: f64,
    pub iqr: f64,
    pub p95: f64,
    pub count: usize,
    #[serde(default)]
    pub samples: Vec<f64>,
}

/// Ledger event kind string recorded when a paradigm hypothesis attempt is persisted.
pub const EVENT_PARADIGM_RECORDED: &str = "paradigm_recorded";
/// Ledger event kind string recorded when a cross-island migrant clone is applied.
pub const EVENT_MIGRATION_APPLIED: &str = "migration_applied";
/// Ledger event kind string recorded when an offline Dream-RSI policy is promoted.
pub const EVENT_DREAM_POLICY_PROMOTED: &str = "dream_policy_promoted";

/// Orthogonal 3-layer acceptance outcome persisted with an evaluated candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceptanceState {
    /// Candidate has not yet completed evaluation.
    #[default]
    Pending,
    /// Candidate failed validation or did not qualify as stepping stone or champion.
    Rejected,
    /// Candidate passed Layer 1 and Layer 2 (stepping stone / incubating branch / MAP-Elites / Pareto).
    SteppingStone,
    /// Candidate passed Layer 1, Layer 2, and Layer 3 (`EvalTier::Full` champion promotion).
    Champion,
}

impl AcceptanceState {
    /// Returns `true` when the candidate was admitted as either a stepping stone or champion.
    #[must_use]
    pub const fn is_accepted(self) -> bool {
        matches!(self, Self::SteppingStone | Self::Champion)
    }

    /// Returns `true` only when the candidate was promoted to global champion.
    #[must_use]
    pub const fn is_champion(self) -> bool {
        matches!(self, Self::Champion)
    }
}

/// Summary of the 3 orthogonal acceptance layers evaluated for one candidate.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AcceptanceLayers {
    /// Layer 1: evaluation passed integrity and finite-score checks (valid bandit measurement).
    pub valid_measurement: bool,
    /// Layer 2: admitted as a stepping stone (parent gain, incubation, MAP-Elites, or Pareto).
    pub stepping_stone_admitted: bool,
    /// Layer 3: promoted to global champion (`EvalTier::Full` + statistical promotion).
    pub champion_promoted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stepping_stone_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promotion_reason: Option<String>,
}

/// Strategic search mode guiding the current evolutionary step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    Diagnose,
    ArchitecturalPivot,
    StructuralRefactor,
    MergeSpecialists,
    LocalTune,
}

impl SearchMode {
    /// Returns the canonical snake_case identifier for this search mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Diagnose => "diagnose",
            Self::ArchitecturalPivot => "architectural_pivot",
            Self::StructuralRefactor => "structural_refactor",
            Self::MergeSpecialists => "merge_specialists",
            Self::LocalTune => "local_tune",
        }
    }
}

/// Lifecycle status of a tracked algorithmic paradigm attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParadigmStatus {
    Proposed,
    Won,
    Refuted,
    Abandoned,
}

impl ParadigmStatus {
    /// Returns the canonical snake_case identifier for this status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::Won => "won",
            Self::Refuted => "refuted",
            Self::Abandoned => "abandoned",
        }
    }
}

fn default_paradigm_attempt_id() -> String {
    Uuid::now_v7().to_string()
}

/// Forensic record of an algorithmic paradigm hypothesis and its empirical outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParadigmAttempt {
    #[serde(default = "default_paradigm_attempt_id")]
    pub id: String,
    pub run_id: String,
    pub paradigm: String,
    #[serde(default)]
    pub search_mode: Option<SearchMode>,
    pub hypothesis: String,
    #[serde(default)]
    pub candidate_id: Option<String>,
    pub status: ParadigmStatus,
    #[serde(default)]
    pub baseline_score: Option<f64>,
    #[serde(default)]
    pub achieved_score: Option<f64>,
    #[serde(default)]
    pub bottleneck_delta: Option<String>,
    #[serde(default)]
    pub failure_reason: Option<String>,
    #[serde(default)]
    pub evidence_summary: Option<String>,
    #[serde(default = "Utc::now")]
    pub created_at: DateTime<Utc>,
}

/// Multi-dimensional measurement bundle emitted by an evaluation pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MeasurementTensor {
    #[serde(default)]
    pub scalar_scores: BTreeMap<String, f64>,
    #[serde(default)]
    pub per_task_scores: BTreeMap<String, f64>,
    #[serde(default)]
    pub sample_stats: BTreeMap<String, SampleStats>,
    pub runtime_ms: Option<f64>,
    pub cost_usd: Option<f64>,
    #[serde(default)]
    pub artifacts: BTreeMap<String, String>,
    #[serde(default)]
    pub phase_breakdown_ms: BTreeMap<String, f64>,
    #[serde(default)]
    pub compile_tax_ms: Option<f64>,
    #[serde(default)]
    pub per_instance_cost_ms: BTreeMap<String, f64>,
    #[serde(default)]
    pub instance_features: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub instance_feature_names: Vec<String>,
    #[serde(default)]
    pub paired_baseline_samples: Vec<f64>,
    #[serde(default)]
    pub proxy_stage_score: Option<f64>,
}

/// Raw diagnostic evidence collected alongside candidate metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct EvalEvidence {
    #[serde(default)]
    pub stdout: String,
    #[serde(default)]
    pub stderr: String,
    pub trace_summary: Option<String>,
    #[serde(default)]
    pub artifacts: BTreeMap<String, String>,
    pub raw_json: Option<serde_json::Value>,
}

/// Integrity and anti-cheat verification results for an evaluated candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntegrityChecks {
    pub syntax_ok: bool,
    pub blocks_preserved: bool,
    pub scope_ok: bool,
    pub no_forbidden_edits: bool,
    pub deterministic_check: Option<bool>,
    pub null_model_delta: Option<f64>,
    #[serde(default)]
    pub ablation_unverified: bool,
    #[serde(default)]
    pub notes: Vec<String>,
}

impl Default for IntegrityChecks {
    fn default() -> Self {
        Self {
            syntax_ok: true,
            blocks_preserved: true,
            scope_ok: true,
            no_forbidden_edits: true,
            deterministic_check: None,
            null_model_delta: None,
            ablation_unverified: false,
            notes: Vec::new(),
        }
    }
}

/// Full report produced by evaluating a candidate at a given [`EvalTier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub candidate_id: CandidateId,
    pub status: EvalStatus,
    pub tier: EvalTier,
    pub primary_score: Option<f64>,
    #[serde(default)]
    pub measurements: MeasurementTensor,
    #[serde(default)]
    pub evidence: EvalEvidence,
    #[serde(default)]
    pub integrity: IntegrityChecks,
    pub duration_ms: u64,
    pub evaluated_at: DateTime<Utc>,
    pub error_message: Option<String>,
}

impl EvalReport {
    /// Requested evaluation tier before any cascade early stop (`Section 7.1`, `E10`).
    #[must_use]
    pub fn requested_eval_tier(&self) -> EvalTier {
        self.evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("requested_tier"))
            .and_then(|v| serde_json::from_value::<EvalTier>(v.clone()).ok())
            .unwrap_or(self.tier)
    }

    /// Highest cascade stage actually executed (`1`-indexed), if reported.
    #[must_use]
    pub fn stage_reached(&self) -> Option<u32> {
        self.evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("stage_reached"))
            .and_then(serde_json::Value::as_u64)
            .filter(|&s| s > 0)
            .map(|s| s as u32)
    }

    /// Actual effective evaluation tier earned after accounting for cascade early stops (`E10`).
    #[must_use]
    pub fn effective_eval_tier(&self) -> EvalTier {
        if let Some(eff) = self
            .evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("effective_tier"))
            .and_then(|v| serde_json::from_value::<EvalTier>(v.clone()).ok())
        {
            return eff;
        }
        if self
            .measurements
            .artifacts
            .contains_key("cascade_stopped_at")
            && matches!(
                self.tier,
                EvalTier::Full | EvalTier::Holdout | EvalTier::Final
            )
        {
            return match self.stage_reached() {
                Some(0 | 1) => EvalTier::Smoke,
                _ => EvalTier::Fast,
            };
        }
        self.tier
    }

    /// Early-stop or cascade termination reason, if evaluation halted before completing `requested_tier`.
    #[must_use]
    pub fn stop_reason(&self) -> Option<String> {
        self.evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("stop_reason"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .or_else(|| {
                self.measurements
                    .artifacts
                    .get("cascade_stopped_at")
                    .cloned()
            })
    }

    /// Records explicit `(requested_tier, stage_reached, effective_tier, stop_reason)` metadata.
    pub fn set_tier_execution_metadata(
        &mut self,
        requested: EvalTier,
        stage_reached: Option<u32>,
        effective: EvalTier,
        stop_reason: Option<String>,
    ) {
        self.tier = effective;
        let mut obj = match self.evidence.raw_json.take() {
            Some(serde_json::Value::Object(m)) => m,
            _ => serde_json::Map::new(),
        };
        if let Ok(req_v) = serde_json::to_value(requested) {
            obj.insert("requested_tier".to_owned(), req_v);
        }
        if let Some(stg) = stage_reached {
            obj.insert("stage_reached".to_owned(), serde_json::json!(stg));
        }
        if let Ok(eff_v) = serde_json::to_value(effective) {
            obj.insert("effective_tier".to_owned(), eff_v);
        }
        if let Some(reason) = stop_reason {
            obj.insert("stop_reason".to_owned(), serde_json::Value::String(reason));
        }
        self.evidence.raw_json = Some(serde_json::Value::Object(obj));
    }
}

/// Outcome returned by a pre-evaluation gate before running expensive evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreGateVerdict {
    Pass,
    Warn { warnings: Vec<String> },
    Reject { reasons: Vec<String> },
}

/// Decision produced by the acceptance gate after evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateDecision {
    Accept {
        reason: String,
        score: f64,
        is_new_best: bool,
    },
    Reject {
        reason: String,
        hard_stop: bool,
    },
    Defer {
        reason: String,
        next_tier: EvalTier,
    },
    Rollback {
        reason: String,
        restore_to: Option<GitOid>,
    },
}

/// Stored candidate program with lineage, scores, behavioral features, and provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Program {
    pub id: CandidateId,
    pub run_id: RunId,
    pub parent_id: Option<CandidateId>,
    #[serde(default)]
    pub secondary_parent_ids: Vec<CandidateId>,
    pub island_id: IslandId,
    pub generation: u64,
    pub iteration_found: u64,
    pub code: String,
    pub language: String,
    pub code_hash: String,
    pub git_oid: Option<GitOid>,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
    #[serde(default)]
    pub features: BTreeMap<String, f64>,
    pub eval_report: Option<EvalReport>,
    pub variation_op: Option<VariationOpKind>,
    #[serde(default)]
    pub migrant: bool,
    #[serde(default)]
    pub offspring_count: u64,
    #[serde(default)]
    pub candidate_files: BTreeMap<String, String>,
    #[serde(default)]
    pub entrypoint_path: Option<String>,
    #[serde(default)]
    pub paradigm: Option<String>,
    #[serde(default)]
    pub search_mode: Option<SearchMode>,
    #[serde(default)]
    pub branch_index: Option<usize>,
    #[serde(default)]
    pub acceptance: AcceptanceState,
    #[serde(default)]
    pub tokens_used: Option<u64>,
    #[serde(default)]
    pub changes_description: Option<String>,
    #[serde(default)]
    pub tpe_params: Option<BTreeMap<String, serde_json::Value>>,
    #[serde(default)]
    pub migrated_from_island: Option<IslandId>,
    #[serde(default)]
    pub migration_reason: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
    pub created_at: DateTime<Utc>,
}

impl Program {
    /// Returns whether this program was accepted (checking typed [`AcceptanceState`] first,
    /// then legacy `metadata["accepted"]`).
    #[must_use]
    pub fn is_accepted(&self) -> bool {
        match self.acceptance {
            AcceptanceState::SteppingStone | AcceptanceState::Champion => true,
            AcceptanceState::Rejected => false,
            AcceptanceState::Pending => self
                .metadata
                .get("accepted")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or_else(|| {
                    self.eval_report
                        .as_ref()
                        .is_some_and(|r| r.status == EvalStatus::Passed)
                }),
        }
    }

    /// Returns LLM tokens consumed generating this program, checking the typed field first
    /// then legacy metadata keys (`tokens_used`, `total_tokens`, `usage.total_tokens`).
    #[must_use]
    pub fn effective_tokens_used(&self) -> Option<u64> {
        self.tokens_used.or_else(|| {
            self.metadata
                .get("tokens_used")
                .or_else(|| self.metadata.get("total_tokens"))
                .or_else(|| {
                    self.metadata
                        .get("usage")
                        .and_then(|u| u.get("total_tokens"))
                })
                .and_then(serde_json::Value::as_u64)
        })
    }

    /// Returns the human-readable changes description from the typed field or legacy metadata.
    #[must_use]
    pub fn effective_changes_description(&self) -> Option<&str> {
        self.changes_description.as_deref().or_else(|| {
            self.metadata
                .get("changes_description")
                .and_then(serde_json::Value::as_str)
        })
    }

    /// Returns recorded TPE parameter values from the typed field or legacy `metadata["tpe_params"]`.
    #[must_use]
    pub fn effective_tpe_params(&self) -> Option<BTreeMap<String, serde_json::Value>> {
        self.tpe_params.clone().or_else(|| {
            self.metadata
                .get("tpe_params")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
        })
    }

    /// Returns the source island ID for migrated clones from the typed field or legacy metadata.
    #[must_use]
    pub fn effective_migrated_from_island(&self) -> Option<IslandId> {
        self.migrated_from_island.or_else(|| {
            self.metadata
                .get("from_island")
                .and_then(serde_json::Value::as_u64)
                .map(|i| IslandId::new(i as usize))
        })
    }

    /// Returns the migration reason from the typed field or legacy metadata.
    #[must_use]
    pub fn effective_migration_reason(&self) -> Option<&str> {
        self.migration_reason.as_deref().or_else(|| {
            self.metadata
                .get("migration_reason")
                .and_then(serde_json::Value::as_str)
        })
    }
}

/// Planned cross-island migration move for an elite candidate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationMove {
    pub candidate_id: CandidateId,
    pub from_island: IslandId,
    pub to_island: IslandId,
    pub reason: String,
}

/// Summary descriptor of a single island population.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopulationDescriptor {
    pub island_id: IslandId,
    pub size: usize,
    pub generation: u64,
    pub best_score: Option<f64>,
    pub mean_score: Option<f64>,
    pub diversity: Option<f64>,
    pub stagnation_steps: u64,
    pub archive_fill_ratio: f64,
}

/// Plan returned by a [`crate::traits::ParentSelector`] describing the next variation step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionPlan {
    pub island_id: IslandId,
    pub parent_id: Option<CandidateId>,
    #[serde(default)]
    pub inspirations: Vec<CandidateId>,
    #[serde(default)]
    pub secondary_parents: Vec<CandidateId>,
    pub variation_op: VariationOpKind,
    #[serde(default)]
    pub prompt_context: BTreeMap<String, serde_json::Value>,
    pub tpe_trial: Option<TpeTrial>,
    pub strategy_id: Option<String>,
    #[serde(default)]
    pub mcts_node_id: Option<usize>,
    #[serde(default)]
    pub branch_index: Option<usize>,
    #[serde(default)]
    pub heterogeneous_genesis: bool,
    #[serde(default)]
    pub operator_weights: BTreeMap<VariationOpKind, f64>,
}

/// Candidate proposal emitted by a [`crate::traits::VariationOperator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Proposal {
    pub id: CandidateId,
    pub parent_id: Option<CandidateId>,
    #[serde(default)]
    pub secondary_parent_ids: Vec<CandidateId>,
    pub island_id: IslandId,
    pub variation_op: VariationOpKind,
    pub proposed_code: String,
    pub diff_patch: Option<String>,
    pub rationale: Option<String>,
    pub thought: Option<String>,
    pub model: Option<String>,
    pub cost_usd: Option<f64>,
    pub latency_ms: Option<u64>,
    pub tpe_trial: Option<TpeTrial>,
    #[serde(default)]
    pub candidate_files: BTreeMap<String, String>,
    #[serde(default)]
    pub entrypoint_path: Option<String>,
    #[serde(default)]
    pub paradigm: Option<String>,
    #[serde(default)]
    pub search_mode: Option<SearchMode>,
    #[serde(default)]
    pub ticket_id: Option<String>,
    #[serde(default)]
    pub branch_index: Option<usize>,
    #[serde(default)]
    pub mcts_node_id: Option<usize>,
    #[serde(default)]
    pub tpe_trial_id: Option<u64>,
    #[serde(default)]
    pub tokens_used: Option<u64>,
    #[serde(default)]
    pub require_structural_change: bool,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

impl Proposal {
    /// Returns the target/entrypoint file path from typed `entrypoint_path` or legacy `metadata["target_file"]`.
    #[must_use]
    pub fn effective_target_file(&self) -> Option<&str> {
        self.entrypoint_path.as_deref().or_else(|| {
            self.metadata
                .get("target_file")
                .and_then(serde_json::Value::as_str)
        })
    }

    /// Returns LLM tokens consumed generating this proposal from typed `tokens_used` or legacy metadata.
    #[must_use]
    pub fn effective_tokens_used(&self) -> Option<u64> {
        self.tokens_used.or_else(|| {
            self.metadata
                .get("tokens_used")
                .or_else(|| self.metadata.get("total_tokens"))
                .and_then(serde_json::Value::as_u64)
        })
    }

    /// Returns the effective MCTS arena node ID from the typed field or legacy metadata fallback.
    #[must_use]
    pub fn effective_mcts_node_id(&self) -> Option<usize> {
        self.mcts_node_id.or_else(|| {
            self.metadata.get("mcts_node_id").and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
                    .map(|n| n as usize)
            })
        })
    }

    /// Returns the effective TPE trial ID from `tpe_trial`, typed `tpe_trial_id`, or legacy metadata.
    #[must_use]
    pub fn effective_tpe_trial_id(&self) -> Option<u64> {
        self.tpe_trial
            .as_ref()
            .map(|t| t.trial_id)
            .or(self.tpe_trial_id)
            .or_else(|| {
                self.metadata.get("tpe_trial_id").and_then(|v| {
                    v.as_u64()
                        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
                })
            })
    }

    /// Returns whether structural change enforcement is requested via typed field, search mode, or legacy metadata.
    #[must_use]
    pub fn effective_require_structural_change(&self) -> bool {
        self.require_structural_change
            || self.search_mode == Some(SearchMode::ArchitecturalPivot)
            || self
                .metadata
                .get("require_structural_change")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
    }
}

/// Append-only hash-chained entry stored in the forensic ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LedgerEvent {
    pub seq: EventSeq,
    pub run_id: RunId,
    pub timestamp: DateTime<Utc>,
    pub kind: String,
    pub candidate_id: Option<CandidateId>,
    pub island_id: Option<IslandId>,
    #[serde(default)]
    pub payload: serde_json::Value,
    pub prev_hash: Option<String>,
    pub hash: String,
}

/// Adaptive search signal driving exploration, migration, and bandit decay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct AdaptiveSignal {
    pub island_id: Option<IslandId>,
    pub iteration: u64,
    pub improvement_rate: f64,
    pub global_progress: f64,
    pub diversity: f64,
    pub stagnation_steps: u64,
    pub exploration_temperature: f64,
    pub migration_urgency: f64,
    #[serde(default)]
    pub metadata: BTreeMap<String, f64>,
}

/// Distilled meta-reflection insights accumulated across iterations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InsightSnapshot {
    pub iteration: u64,
    pub summary: String,
    #[serde(default)]
    pub recommendations: Vec<String>,
    #[serde(default)]
    pub avoid_patterns: Vec<String>,
    #[serde(default)]
    pub promising_patterns: Vec<String>,
    #[serde(default)]
    pub short_term_notes: Vec<String>,
    #[serde(default)]
    pub long_term_notes: Vec<String>,
    pub updated_at: DateTime<Utc>,
}

/// Feedback observation submitted to an [`crate::traits::ArmScheduler`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmOutcome {
    pub reward: f64,
    pub success: bool,
    pub cost: f64,
    pub latency_ms: u64,
    pub iteration: u64,
    #[serde(default)]
    pub parent_baseline: Option<f64>,
    #[serde(default)]
    pub metadata: BTreeMap<String, f64>,
}

/// Rolling-window performance summary used by meta-strategy evolution (e.g., EvoX).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct WindowMetrics {
    pub window_start: u64,
    pub window_end: u64,
    pub evaluations: u64,
    pub accepted: u64,
    pub rejected: u64,
    pub best_score: Option<f64>,
    pub score_delta: f64,
    pub mean_reward: f64,
    pub cost_usd: f64,
    pub diversity: Option<f64>,
}

/// Evolvable search/prompt strategy policy evaluated across windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyPolicy {
    pub id: String,
    pub name: String,
    pub version: u64,
    pub prompt_template: Option<String>,
    #[serde(default)]
    pub operator_weights: BTreeMap<VariationOpKind, f64>,
    pub exploration_coeff: f64,
    pub rhai_script: Option<String>,
    #[serde(default)]
    pub parameters: BTreeMap<String, f64>,
    pub score: Option<f64>,
}

impl StrategyPolicy {
    /// Returns the effective `prune_ratio` from `parameters`, clamped to `[0.0, 0.9]`.
    #[must_use]
    pub fn effective_prune_ratio(&self) -> f64 {
        self.parameters
            .get("prune_ratio")
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 0.9)
    }

    /// Sets the `prune_ratio` parameter clamped to `[0.0, 0.9]`.
    pub fn set_prune_ratio(&mut self, ratio: f64) {
        if ratio.is_finite() {
            self.parameters
                .insert("prune_ratio".to_owned(), ratio.clamp(0.0, 0.9));
        }
    }
}

/// Calibration report comparing low-fidelity and high-fidelity evaluation tiers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FidelityReport {
    pub tier_low: EvalTier,
    pub tier_high: EvalTier,
    pub rank_correlation: f64,
    pub sample_count: usize,
    pub bias: f64,
    pub rmse: f64,
    pub recommended_promotion_threshold: Option<f64>,
    pub is_reliable: bool,
}

/// File and block edit constraints enforced by pre-evaluation and acceptance gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScopePolicy {
    #[serde(default)]
    pub allowed_paths: Vec<String>,
    #[serde(default)]
    pub forbidden_paths: Vec<String>,
    #[serde(default = "default_true")]
    pub enforce_evolve_blocks: bool,
    pub max_changed_lines: Option<usize>,
    pub max_diff_ratio: Option<f64>,
}

impl Default for ScopePolicy {
    fn default() -> Self {
        Self {
            allowed_paths: Vec::new(),
            forbidden_paths: Vec::new(),
            enforce_evolve_blocks: true,
            max_changed_lines: None,
            max_diff_ratio: None,
        }
    }
}

const fn default_true() -> bool {
    true
}

/// Handle referencing an isolated candidate sandbox workspace (e.g., git worktree).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxHandle {
    pub id: String,
    pub worktree_path: PathBuf,
    pub branch: Option<String>,
    pub base_oid: GitOid,
    pub created_at: DateTime<Utc>,
}

/// Structural diff summary checked against [`ScopePolicy`] and `EVOLVE-BLOCK` markers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DiffReport {
    pub added_lines: usize,
    pub removed_lines: usize,
    #[serde(default)]
    pub changed_files: Vec<String>,
    #[serde(default)]
    pub unified_diff: String,
    #[serde(default)]
    pub outside_scope_paths: Vec<String>,
    pub blocks_intact: bool,
}

/// Metadata attached to a committed candidate snapshot in the workspace store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitMeta {
    pub run_id: RunId,
    pub candidate_id: Option<CandidateId>,
    pub island_id: Option<IslandId>,
    pub iteration: u64,
    pub score: Option<f64>,
    pub message: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Result of attempting to admit an evaluated program into the archive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmitOutcome {
    pub accepted: bool,
    pub replaced_id: Option<CandidateId>,
    pub cell_key: Option<String>,
    pub island_id: IslandId,
    pub is_island_best: bool,
    pub is_global_best: bool,
    pub reason: String,
}

/// Snapshot of overall run progress across all islands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlobalProgress {
    pub run_id: RunId,
    pub iteration: u64,
    pub max_iterations: u64,
    pub total_evaluations: u64,
    pub accepted_count: u64,
    pub rejected_count: u64,
    pub best_score: Option<f64>,
    pub best_candidate_id: Option<CandidateId>,
    #[serde(default)]
    pub best_observed_score: Option<f64>,
    #[serde(default)]
    pub best_observed_candidate_id: Option<CandidateId>,
    pub baseline_score: Option<f64>,
    pub stagnation_steps: u64,
    pub total_cost_usd: f64,
    #[serde(default)]
    pub islands: Vec<PopulationDescriptor>,
}

/// Parameter specification inside a Bayesian/TPE search space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TpeParamSpec {
    Float {
        name: String,
        low: f64,
        high: f64,
        #[serde(default)]
        log_scale: bool,
    },
    Int {
        name: String,
        low: i64,
        high: i64,
        step: Option<i64>,
    },
    Categorical {
        name: String,
        choices: Vec<String>,
    },
}

/// Collection of parameter specifications for TPE / surrogate optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TpeSpace {
    #[serde(default)]
    pub params: Vec<TpeParamSpec>,
}

/// Concrete hyperparameter assignment and observed score for a TPE trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TpeTrial {
    pub trial_id: u64,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    pub score: Option<f64>,
    pub state: EvalStatus,
}
