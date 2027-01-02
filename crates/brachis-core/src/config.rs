//! Configuration schema, presets, and TOML/OpenEvolve-YAML loaders.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};
use crate::model::ScopePolicy;

/// Orthogonal evolutionary search modes (accepting legacy preset aliases on load).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    #[default]
    Adaptive,
    Breakthrough,
    MicroKernel,
    Portfolio,
}

impl<'de> Deserialize<'de> for Preset {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::from_str(&raw).map_err(serde::de::Error::custom)
    }
}

impl Preset {
    /// Returns all 4 orthogonal modes in canonical order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::Adaptive,
            Self::Breakthrough,
            Self::MicroKernel,
            Self::Portfolio,
        ]
    }
}

impl fmt::Display for Preset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Adaptive => "adaptive",
            Self::Breakthrough => "breakthrough",
            Self::MicroKernel => "micro_kernel",
            Self::Portfolio => "portfolio",
        })
    }
}

impl FromStr for Preset {
    type Err = BrachisError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "adaptive" | "hybrid" | "openevolve" | "open_evolve" | "shinka" | "shinkaevolve"
            | "shinka_evolve" | "adaevolve" | "ada_evolve" | "evox" | "evo_x" | "skyopt"
            | "sky_opt" => Ok(Self::Adaptive),
            "breakthrough" | "eoh" | "eo_h" | "reevo" | "re_evo" | "mcts_ahd" | "mctsahd" => {
                Ok(Self::Breakthrough)
            }
            "micro_kernel" | "microkernel" | "autoresearch" | "auto_research"
            | "evolution_kernel" | "evolutionkernel" => Ok(Self::MicroKernel),
            "portfolio" | "gepa" => Ok(Self::Portfolio),
            other => Err(BrachisError::Config(format!("unknown preset: {other}"))),
        }
    }
}

/// Feature scaling strategy for MAP-Elites archive binning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FeatureScaling {
    #[default]
    MinMax,
    ZScore,
    Percentile,
}

/// Execution sandbox backend used by [`crate::governor::Governor`]'s default evaluator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SandboxMode {
    #[default]
    Local,
    Docker,
    #[serde(alias = "host_unsandboxed", alias = "none")]
    TrustedHost,
}

impl SandboxMode {
    /// Returns the canonical snake_case identifier recorded in telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Docker => "docker",
            Self::TrustedHost => "trusted_host",
        }
    }
}

/// MAP-Elites bin configuration accepting either a uniform integer or per-dimension map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FeatureBinsSpec {
    Uniform(usize),
    PerDim(BTreeMap<String, usize>),
}

impl FeatureBinsSpec {
    /// Returns the uniform bin count or the maximum per-dimension bin count (defaulting to `10` when empty).
    #[must_use]
    pub fn default_bins(&self) -> usize {
        match self {
            Self::Uniform(n) => *n,
            Self::PerDim(map) => map.values().copied().max().unwrap_or(10),
        }
    }

    /// Returns the per-dimension bin map when specified as a mapping.
    #[must_use]
    pub fn per_dim(&self) -> Option<&BTreeMap<String, usize>> {
        match self {
            Self::Uniform(_) => None,
            Self::PerDim(map) => Some(map),
        }
    }
}

/// Database / island archive configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DatabaseConfig {
    pub num_islands: usize,
    pub population_size: usize,
    pub archive_size: usize,
    pub feature_dimensions: Vec<String>,
    pub feature_bins: usize,
    #[serde(default)]
    pub feature_bins_per_dim: BTreeMap<String, usize>,
    pub feature_scaling: FeatureScaling,
    pub migration_interval: u64,
    pub migration_rate: f64,
    pub elite_selection_ratio: f64,
    pub exploitation_ratio: f64,
    pub exploration_ratio: f64,
    pub db_path: Option<PathBuf>,
    pub parent_strategy: Option<String>,
    pub lexicase_cases: Vec<String>,
    pub embedding_model: Option<String>,
    pub similarity_threshold: Option<f64>,
    /// Disables the local novelty pre-gate (including exact SHA-256 deduplication and similarity checks).
    #[serde(default)]
    pub disable_novelty_gate: bool,
    /// When `true` (default), non-exact novelty/alpha triggers emit soft warnings instead of hard
    /// rejections (exact SHA-256 duplicates remain hard-rejected).
    #[serde(default = "default_true")]
    pub soft_novelty_gate: bool,
    /// Maximum number of recent archived candidates inspected by the alpha-skeleton clone check
    /// alongside direct parent, global champion, and active branch head.
    #[serde(default = "default_novelty_alpha_window")]
    pub novelty_alpha_window: usize,
}

const fn default_novelty_alpha_window() -> usize {
    16
}

impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            num_islands: 5,
            population_size: 1000,
            archive_size: 100,
            feature_dimensions: vec!["complexity".to_owned(), "diversity".to_owned()],
            feature_bins: 10,
            feature_bins_per_dim: BTreeMap::new(),
            feature_scaling: FeatureScaling::MinMax,
            migration_interval: 50,
            migration_rate: 0.1,
            elite_selection_ratio: 0.1,
            exploitation_ratio: 0.7,
            exploration_ratio: 0.2,
            db_path: None,
            parent_strategy: None,
            lexicase_cases: Vec::new(),
            embedding_model: None,
            similarity_threshold: None,
            disable_novelty_gate: false,
            soft_novelty_gate: true,
            novelty_alpha_window: default_novelty_alpha_window(),
        }
    }
}

/// LLM model endpoint metadata (transport lives in `brachis-llm`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelEndpointConfig {
    pub name: String,
    pub weight: f64,
    pub provider: Option<String>,
    pub api_base: Option<String>,
    pub api_key_env: Option<String>,
    pub api_type: Option<String>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: Option<u32>,
    #[serde(alias = "timeout")]
    pub timeout_secs: Option<u64>,
    pub reasoning_effort: Option<String>,
    pub max_budget_usd: Option<f64>,
}

impl Default for ModelEndpointConfig {
    fn default() -> Self {
        Self {
            name: "default".to_owned(),
            weight: 1.0,
            provider: None,
            api_base: None,
            api_key_env: None,
            api_type: None,
            temperature: Some(0.7),
            top_p: Some(0.95),
            max_tokens: Some(4096),
            timeout_secs: Some(120),
            reasoning_effort: None,
            max_budget_usd: None,
        }
    }
}

/// High-level LLM settings parsed from TOML or OpenEvolve YAML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmSectionConfig {
    pub api_base: Option<String>,
    pub api_key_env: Option<String>,
    pub temperature: f64,
    pub top_p: f64,
    pub max_tokens: u32,
    pub timeout_secs: u64,
    pub retries: u32,
    pub models: Vec<ModelEndpointConfig>,
    pub evaluator_models: Vec<ModelEndpointConfig>,
}

impl Default for LlmSectionConfig {
    fn default() -> Self {
        Self {
            api_base: None,
            api_key_env: None,
            temperature: 0.7,
            top_p: 0.95,
            max_tokens: 4096,
            timeout_secs: 120,
            retries: 3,
            models: Vec::new(),
            evaluator_models: Vec::new(),
        }
    }
}

/// Policy controlling Make.fun authorship and packed-blob pre-gate enforcement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ComplianceMode {
    /// Enforce authorship/blob guard automatically when Make.fun rules are detected; otherwise warn.
    #[default]
    Auto,
    /// Strictly reject marshal/compressed-blob candidates with low authored-code ratio.
    MakefunStrict,
    /// Disable authorship/blob pre-gate checks (still records static audit notes if relevant).
    Off,
}

impl ComplianceMode {
    /// Returns canonical snake_case string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::MakefunStrict => "makefun_strict",
            Self::Off => "off",
        }
    }
}

/// Adaptive problem-regime architecture routing and island specialization settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AdaptiveArchConfig {
    /// Automatically detect problem regime and adapt strategy/operator weights.
    pub enabled: bool,
    /// Valid evaluations without champion promotion before advising `stop_saturated`.
    pub saturation_patience: u64,
    /// Minimum iterations between adaptive urgency/divergence cross-island migrations.
    pub urgent_migration_cooldown: u64,
    /// Differentiate islands into ChampionRefinement / OrthogonalExploration / SynergisticFusion.
    pub role_specialized_islands: bool,
}

impl Default for AdaptiveArchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            saturation_patience: 24,
            urgent_migration_cooldown: 4,
            role_specialized_islands: true,
        }
    }
}

/// Evaluation pipeline configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EvaluatorConfig {
    pub command: Option<String>,
    pub timeout_secs: u64,
    pub max_retries: u32,
    pub parallel_evaluations: usize,
    pub cascade_evaluation: bool,
    pub cascade_thresholds: Vec<f64>,
    pub use_llm_feedback: bool,
    pub llm_feedback_weight: f64,
    pub llm_score_bounds: Option<[f64; 2]>,
    pub llm_feedback_strip_comments: bool,
    #[serde(default)]
    pub evaluator_args: BTreeMap<String, serde_json::Value>,
    pub enable_artifacts: bool,
    pub python_bin: Option<String>,
    pub warmup_runs: usize,
    pub timing_repeats: usize,
    pub sandbox_mode: SandboxMode,
    pub docker_image: Option<String>,
    #[serde(default)]
    pub docker_platform: Option<String>,
    #[serde(default)]
    pub docker_extra_mounts: Vec<String>,
    #[serde(default)]
    pub docker_env: BTreeMap<String, String>,
    #[serde(default = "default_docker_pids_limit")]
    pub docker_pids_limit: Option<u32>,
    #[serde(default = "default_true")]
    pub docker_read_only: bool,
    #[serde(default)]
    pub allow_unix_sockets: Vec<PathBuf>,
    #[serde(default)]
    pub sandbox_writable_dirs: Vec<PathBuf>,
    #[serde(default = "default_true")]
    pub exclusive_benchmark: bool,
    #[serde(default)]
    pub python_isolated_flags: Option<bool>,
    pub makefun_manifest: Option<PathBuf>,
    pub enable_profiler: bool,
    pub memory_limit_mb: Option<u64>,
    pub max_processes: Option<u32>,
    /// Run paired interleaved baseline/candidate timing within the same evaluator invocation.
    #[serde(default = "default_true")]
    pub paired_interleaved_eval: bool,
    /// Number of engine-managed ABBA paired interleaving blocks (each block runs 2 paired samples;
    /// `0` disables bridge-managed ABBA while still exporting `BRACHIS_BASELINE_DIR`).
    #[serde(default = "default_paired_abba_repeats")]
    pub paired_abba_repeats: usize,
    /// Authorship & packed-blob pre-gate policy (`auto`, `makefun_strict`, `off`).
    #[serde(default)]
    pub compliance_mode: ComplianceMode,
    /// Maximum tolerated relative AST token growth over parent/champion without `>= 0.5%` gain.
    #[serde(default = "default_max_ast_bloat_ratio")]
    pub max_ast_bloat_ratio: f64,
    /// Secondary regression guard metrics mapping metric name to maximum allowed relative
    /// regression tolerance (oriented automatically for minimize vs. maximize metrics).
    #[serde(default)]
    pub guard_metrics: BTreeMap<String, f64>,
    /// Mandatory finite scalar metrics required before any candidate can promote to Champion (`E10`).
    #[serde(default)]
    pub required_metrics: Vec<String>,
    /// Require externally supplied same-round paired baseline samples for Champion promotion
    /// (forbidding silent fallback to unpaired scalar promotion; `Section 7.3`, `E12`).
    #[serde(default)]
    pub require_external_pairing: bool,
    /// Minimum paired replicate observations required for statistical promotion (`default = 2`).
    #[serde(default = "default_min_paired_samples")]
    pub min_paired_samples: usize,
}

const fn default_docker_pids_limit() -> Option<u32> {
    Some(128)
}

const fn default_true() -> bool {
    true
}

const fn default_paired_abba_repeats() -> usize {
    2
}

const fn default_min_paired_samples() -> usize {
    2
}

const fn default_max_ast_bloat_ratio() -> f64 {
    0.25
}

const fn default_stepping_stone_min_score_ratio() -> f64 {
    0.85
}

const fn default_pareto_rel_margin() -> f64 {
    0.005
}

impl Default for EvaluatorConfig {
    fn default() -> Self {
        Self {
            command: None,
            timeout_secs: 300,
            max_retries: 2,
            parallel_evaluations: 1,
            cascade_evaluation: true,
            cascade_thresholds: vec![0.5, 0.75, 0.9],
            use_llm_feedback: false,
            llm_feedback_weight: 0.1,
            llm_score_bounds: None,
            llm_feedback_strip_comments: false,
            evaluator_args: BTreeMap::new(),
            enable_artifacts: true,
            python_bin: None,
            warmup_runs: 1,
            timing_repeats: 3,
            sandbox_mode: SandboxMode::Local,
            docker_image: None,
            docker_platform: None,
            docker_extra_mounts: Vec::new(),
            docker_env: BTreeMap::new(),
            docker_pids_limit: default_docker_pids_limit(),
            docker_read_only: true,
            allow_unix_sockets: Vec::new(),
            sandbox_writable_dirs: Vec::new(),
            exclusive_benchmark: true,
            python_isolated_flags: None,
            makefun_manifest: None,
            enable_profiler: false,
            memory_limit_mb: None,
            max_processes: None,
            paired_interleaved_eval: true,
            paired_abba_repeats: default_paired_abba_repeats(),
            compliance_mode: ComplianceMode::Auto,
            max_ast_bloat_ratio: default_max_ast_bloat_ratio(),
            guard_metrics: BTreeMap::new(),
            required_metrics: Vec::new(),
            require_external_pairing: false,
            min_paired_samples: default_min_paired_samples(),
        }
    }
}

/// Prompt assembly and evolution-diff controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PromptConfig {
    pub system_message: Option<String>,
    pub evaluator_system_message: Option<String>,
    pub template_dir: Option<PathBuf>,
    pub num_top_programs: usize,
    pub num_diverse_programs: usize,
    pub num_inspirations: Option<usize>,
    pub num_previous_attempts: usize,
    pub use_template_stochasticity: bool,
    pub include_artifacts: bool,
    pub max_artifact_bytes: usize,
    pub artifact_security_filter: bool,
    pub diff_based_evolution: bool,
    pub full_rewrite_probability: f64,
    pub max_code_length: usize,
}

impl Default for PromptConfig {
    fn default() -> Self {
        Self {
            system_message: None,
            evaluator_system_message: None,
            template_dir: None,
            num_top_programs: 3,
            num_diverse_programs: 2,
            num_inspirations: None,
            num_previous_attempts: 3,
            use_template_stochasticity: true,
            include_artifacts: true,
            max_artifact_bytes: 20_480,
            artifact_security_filter: true,
            diff_based_evolution: true,
            full_rewrite_probability: 0.0,
            max_code_length: 20_000,
        }
    }
}

/// Starting-state policy for newly opened exploration branches (Dream-RSI baseline toggle).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BaselineMode {
    /// Start new branches from clean seed while supplying champion history as context.
    #[default]
    CleanWithChampionHistory,
    /// Start new branches directly from the current global champion state.
    RatchetChampion,
}

/// Multi-branch worktree grid (`W x R`) and Dream-RSI offline policy dreaming settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DreamConfig {
    /// Number of parallel branch slots (`W`) in the branch grid.
    pub branch_width: usize,
    /// Protected incubation refinement steps (`R`) per branch before refutation.
    pub refine_steps: usize,
    /// Baseline starting-state mode for newly opened branches.
    pub baseline_mode: BaselineMode,
    /// Minimum normalized structural token change ratio required during `ArchitecturalPivot`.
    pub min_structural_change_ratio: f64,
    /// Enables Dream-RSI offline replay gating before promoting candidate strategies.
    #[serde(alias = "enabled")]
    pub enable_dream_replay: bool,
    /// Enables reading/mirroring traces against the cross-run shared trace pool (`~/.local/share/evolve/trace_pool`).
    pub use_shared_trace_pool: bool,
    /// Optional shared cross-run trace pool directory (defaults to `~/.local/share/evolve/trace_pool`).
    pub shared_trace_pool_dir: Option<PathBuf>,
    /// Worker concurrency cap `W` assumed during offline replay parallelism scoring.
    pub replay_max_workers: usize,
    /// Sequential-round penalty weight `lambda` in replay reward `mean_auc - lambda * parallel_penalty`.
    pub replay_parallelism_penalty: f64,
    /// Minimum score ratio relative to champion/baseline required for stepping-stone admission
    /// during branch incubation (unless entering an instance Pareto bucket).
    #[serde(default = "default_stepping_stone_min_score_ratio")]
    pub stepping_stone_min_score_ratio: f64,
    /// Minimum relative improvement margin required to enter or displace a Pareto frontier bucket.
    #[serde(default = "default_pareto_rel_margin")]
    pub pareto_rel_margin: f64,
}

impl Default for DreamConfig {
    fn default() -> Self {
        Self {
            branch_width: 4,
            refine_steps: 3,
            baseline_mode: BaselineMode::CleanWithChampionHistory,
            min_structural_change_ratio: 0.20,
            enable_dream_replay: true,
            use_shared_trace_pool: false,
            shared_trace_pool_dir: None,
            replay_max_workers: 4,
            replay_parallelism_penalty: 0.05,
            stepping_stone_min_score_ratio: default_stepping_stone_min_score_ratio(),
            pareto_rel_margin: default_pareto_rel_margin(),
        }
    }
}

impl DreamConfig {
    /// Returns `true` when cross-run shared trace pooling is enabled explicitly or via a custom path.
    #[must_use]
    pub const fn shared_pool_enabled(&self) -> bool {
        self.use_shared_trace_pool || self.shared_trace_pool_dir.is_some()
    }
}

/// Orthogonal metrology, sequential testing, Final-regime simulation, and AHE attribution config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MetrologyConfig {
    /// Optional Final competition regime parameters for compile-tax dilution & Yuen win-prob simulation.
    pub final_regime: Option<crate::eval::final_sim::FinalRegimeSpec>,
    /// Optional steady-state cloud runtime (ms) of the target/rival to compute gap-ratio `eta_rival`.
    pub rival_steady_ms: Option<f64>,
    /// Optional advisory aspiration runtime target (ms) for computing `eta_aspiration` notes.
    /// Strictly advisory: never triggers `ConceptDiscovery` lockdown.
    #[serde(default)]
    pub aspiration_target_ms: Option<f64>,
    /// Whether the target rival submitted earlier (triggering timestamp tie-break loss on statistical ties).
    pub rival_submitted_earlier: bool,
    /// Require typed AHE `ChangeManifest` before evaluation dispatch and block `AccidentalNoiseWin` promotion.
    pub enforce_change_manifest: bool,
    /// Hard maximum paired ABBA comparison pairs before inconclusive stop (`DEFAULT_MAX_ABBA_PAIRS` = 12
    /// pairs = 6 blocks = 24 timing evaluations; strictly bounded, never expanding silently).
    pub max_abba_pairs: usize,
    /// Anytime-valid miscoverage level `alpha` for Hedged-EB confidence sequences.
    pub hedged_eb_alpha: f64,
    /// Maximum free zero-budget PreGate retries allowed per issued ticket before rotation.
    pub max_pregate_retries: u32,
    /// Optional compile-tax byte budget enforced by the CPython bytecode auditor.
    pub max_compile_tax_bytes: Option<usize>,
    /// Enables advisory hot-loop bytecode quota diagnostics and `bytecode_quotas_active` ticket flags.
    /// Non-syntax bytecode breaches are demoted to soft warnings and `SignedMargin`s under
    /// Takahama-Sakai `epsilon_t` gating (syntax errors remain unconditional hard rejects).
    #[serde(default)]
    pub enforce_bytecode_quotas: bool,
    /// Soft warning threshold for inner-loop hot local slots (default `16`).
    #[serde(default = "default_bytecode_warn_hot_locals")]
    pub bytecode_warn_hot_locals: usize,
    /// Band threshold above which hot-loop local pressure warns and requires measured gain (default `24`).
    #[serde(default = "default_bytecode_require_bench_hot_locals")]
    pub bytecode_require_bench_hot_locals: usize,
    /// Hard-rejection threshold for inner-loop hot local slots when `enforce_bytecode_quotas = true` (default `32`).
    #[serde(default = "default_bytecode_hard_max_hot_locals")]
    pub bytecode_hard_max_hot_locals: usize,
    /// Consecutive literal-only tweaks permitted during `ConceptDiscovery` before enforcing a structural pivot (default `3`).
    #[serde(default = "default_concept_literal_quota")]
    pub concept_literal_quota: u32,
    /// When `true`, require explicit structural `semantic_delta` metadata during `ConceptDiscovery`;
    /// when `false` (default), missing or malformed `semantic_delta` emits a soft warning instead.
    #[serde(default)]
    pub require_semantic_delta: bool,
    /// Enable arbitrary-dependence online FDR control (`e-LOND`) at Layer-3 promotion.
    ///
    /// Defaults to `false` because standard 12-pair (6-block) ABBA racing uses the single primary
    /// sequential e-process gate (`e >= 1/alpha = 20.0`, `hl_shift > 0`). Enable for high-budget
    /// confirmatory runs (`max_abba_pairs >= 16` or fixed-sample `p_value_to_mixture_e_value`).
    #[serde(default)]
    pub enable_online_fdr: bool,
    /// Target online FDR significance level `alpha` for `e-LOND` promotion gating.
    #[serde(default = "default_online_fdr_alpha")]
    pub online_fdr_alpha: f64,
    /// Spending schedule mode for `e-LOND` (defaults to `EpochFlatTop { epoch_horizon: 40 }`
    /// to prevent classic power-decay alpha-wealth starvation; `ClassicPowerDecay` and
    /// `ELordWealth` remain selectable via config).
    #[serde(default = "default_online_fdr_mode")]
    pub online_fdr_mode: crate::eval::ELondMode,
    /// Takahama-Sakai dynamic `epsilon_t` soft-constraint annealing settings.
    #[serde(default)]
    pub soft_gate: crate::eval::SoftGateConfig,
    /// Futility early-stopping significance level for paired ABBA racing (default `0.05`).
    #[serde(default = "default_futility_alpha")]
    pub futility_alpha: f64,
    /// Remaining-time reserve multiple before launching another ABBA block (default `2.2`).
    #[serde(default = "default_abba_deadline_reserve_ratio")]
    pub abba_deadline_reserve_ratio: f64,
    /// Enable Shiryaev-Roberts and CUSUM changepoint e-detectors for baseline anchor drift.
    #[serde(default = "default_true")]
    pub enable_drift_detector: bool,
    /// Load and persist cross-run ASG/FSM-D supernet priors under `<state_dir>/supernet_priors.db`.
    #[serde(default = "default_true")]
    pub enable_supernet_priors: bool,
}

fn default_online_fdr_alpha() -> f64 {
    0.05
}

const fn default_online_fdr_mode() -> crate::eval::ELondMode {
    crate::eval::ELondMode::EpochFlatTop {
        epoch_horizon: crate::eval::DEFAULT_EPOCH_HORIZON,
    }
}

fn default_futility_alpha() -> f64 {
    crate::eval::tiered_racing::DEFAULT_FUTILITY_ALPHA
}

fn default_abba_deadline_reserve_ratio() -> f64 {
    crate::eval::tiered_racing::DEFAULT_DEADLINE_RESERVE_RATIO
}

const fn default_bytecode_warn_hot_locals() -> usize {
    16
}

const fn default_bytecode_require_bench_hot_locals() -> usize {
    24
}

const fn default_bytecode_hard_max_hot_locals() -> usize {
    32
}

const fn default_concept_literal_quota() -> u32 {
    3
}

impl Default for MetrologyConfig {
    fn default() -> Self {
        Self {
            final_regime: None,
            rival_steady_ms: None,
            aspiration_target_ms: None,
            rival_submitted_earlier: false,
            enforce_change_manifest: false,
            max_abba_pairs: crate::eval::tiered_racing::DEFAULT_MAX_ABBA_PAIRS,
            hedged_eb_alpha: 0.05,
            max_pregate_retries: 5,
            max_compile_tax_bytes: None,
            enforce_bytecode_quotas: false,
            bytecode_warn_hot_locals: default_bytecode_warn_hot_locals(),
            bytecode_require_bench_hot_locals: default_bytecode_require_bench_hot_locals(),
            bytecode_hard_max_hot_locals: default_bytecode_hard_max_hot_locals(),
            concept_literal_quota: default_concept_literal_quota(),
            require_semantic_delta: false,
            enable_online_fdr: false,
            online_fdr_alpha: default_online_fdr_alpha(),
            online_fdr_mode: default_online_fdr_mode(),
            soft_gate: crate::eval::SoftGateConfig::default(),
            futility_alpha: default_futility_alpha(),
            abba_deadline_reserve_ratio: default_abba_deadline_reserve_ratio(),
            enable_drift_detector: true,
            enable_supernet_priors: true,
        }
    }
}

/// Top-level `Brachis` configuration shared across CLI, core, UI, and MCP.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EvolutionConfig {
    pub run_name: Option<String>,
    pub preset: Preset,
    pub max_iterations: u64,
    pub checkpoint_interval: u64,
    pub random_seed: u64,
    pub language: Option<String>,
    pub file_suffix: Option<String>,
    pub initial_program: Option<PathBuf>,
    #[serde(default)]
    pub candidate_paths: Vec<PathBuf>,
    pub evaluator_file: Option<PathBuf>,
    pub workspace_dir: PathBuf,
    pub state_dir: PathBuf,
    pub target_score: Option<f64>,
    pub early_stopping_patience: Option<u64>,
    pub convergence_threshold: f64,
    pub early_stopping_metric: String,
    pub max_cost_usd: Option<f64>,
    pub max_total_tokens: Option<u64>,
    pub database: DatabaseConfig,
    pub llm: LlmSectionConfig,
    pub evaluator: EvaluatorConfig,
    pub prompt: PromptConfig,
    pub scope: ScopePolicy,
    pub dream: DreamConfig,
    pub adaptive_arch: AdaptiveArchConfig,
    pub metrology: MetrologyConfig,
    pub isolation: crate::eval::isolation::IsolationConfig,
}

impl Default for EvolutionConfig {
    fn default() -> Self {
        Self {
            run_name: None,
            preset: Preset::Adaptive,
            max_iterations: 100,
            checkpoint_interval: 10,
            random_seed: 42,
            language: None,
            file_suffix: None,
            initial_program: None,
            candidate_paths: Vec::new(),
            evaluator_file: None,
            workspace_dir: PathBuf::from("."),
            state_dir: PathBuf::from(".brachis"),
            target_score: None,
            early_stopping_patience: None,
            convergence_threshold: 0.001,
            early_stopping_metric: "combined_score".to_owned(),
            max_cost_usd: None,
            max_total_tokens: None,
            database: DatabaseConfig::default(),
            llm: LlmSectionConfig::default(),
            evaluator: EvaluatorConfig::default(),
            prompt: PromptConfig::default(),
            scope: ScopePolicy::default(),
            dream: DreamConfig::default(),
            adaptive_arch: AdaptiveArchConfig::default(),
            metrology: MetrologyConfig::default(),
            isolation: crate::eval::isolation::IsolationConfig::default(),
        }
    }
}

impl EvolutionConfig {
    /// Constructs a default configuration with `preset` defaults applied.
    #[must_use]
    pub fn with_preset(preset: Preset) -> Self {
        let mut cfg = Self::default();
        cfg.apply_preset(preset);
        cfg
    }

    pub fn from_toml_str(input: &str) -> Result<Self> {
        Self::from_toml_str_with_preset_override(input, None)
    }

    /// Parses TOML using two-pass preset expansion so explicit keys override preset defaults.
    pub fn from_toml_str_with_preset_override(
        input: &str,
        preset_override: Option<Preset>,
    ) -> Result<Self> {
        // Parse into `serde_json::Value` rather than `toml::Value` so `u64` values above
        // `i64::MAX` (e.g. arbitrary `random_seed`) survive two-pass merging intact.
        let mut raw_val: serde_json::Value = toml::from_str(input)?;
        normalize_flat_toml_aliases(&mut raw_val);
        let base_preset = preset_override
            .or_else(|| {
                raw_val
                    .get("preset")
                    .and_then(serde_json::Value::as_str)
                    .and_then(|s| s.parse::<Preset>().ok())
            })
            .unwrap_or(Preset::Adaptive);
        let mut merged = serde_json::to_value(Self::with_preset(base_preset)).map_err(|e| {
            BrachisError::Config(format!("failed serializing base preset config: {e}"))
        })?;
        merge_json_values(&mut merged, raw_val);
        if preset_override.is_some()
            && let Some(obj) = merged.as_object_mut()
        {
            obj.insert(
                "preset".to_owned(),
                serde_json::Value::String(base_preset.to_string()),
            );
        }
        let cfg: Self = serde_json::from_value(merged)
            .map_err(|e| BrachisError::Config(format!("invalid merged config: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::from_toml_str(&fs::read_to_string(path).map_err(|e| BrachisError::io_path(path, e))?)
    }

    pub fn to_toml_string(&self) -> Result<String> {
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn from_openevolve_yaml_str(input: &str) -> Result<Self> {
        let cfg = serde_yaml_ng::from_str::<OpenEvolveYaml>(input)?.into_evolution_config();
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_openevolve_yaml_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = fs::read_to_string(path).map_err(|e| BrachisError::io_path(path, e))?;
        let mut cfg = serde_yaml_ng::from_str::<OpenEvolveYaml>(&raw)?.into_evolution_config();
        if let Some(tpl) = cfg.prompt.template_dir.clone()
            && tpl.is_relative()
        {
            let base = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let joined = base.join(tpl);
            cfg.prompt.template_dir = Some(fs::canonicalize(&joined).unwrap_or(joined));
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads configuration from `.toml`, `.yaml`, or `.yml` based on file extension.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_with_preset_override(path, None)
    }

    /// Loads configuration from `.toml`, `.yaml`, or `.yml`, optionally overriding the base preset.
    pub fn from_file_with_preset_override(
        path: impl AsRef<Path>,
        preset_override: Option<Preset>,
    ) -> Result<Self> {
        let path = path.as_ref();
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("toml") => {
                let raw = fs::read_to_string(path).map_err(|e| BrachisError::io_path(path, e))?;
                Self::from_toml_str_with_preset_override(&raw, preset_override)
            }
            Some("yaml" | "yml") => {
                let mut cfg = Self::from_openevolve_yaml_file(path)?;
                if let Some(p) = preset_override {
                    cfg.apply_preset(p);
                    cfg.validate()?;
                }
                Ok(cfg)
            }
            other => Err(BrachisError::Config(format!(
                "unsupported config file extension {other:?} for {}",
                path.display()
            ))),
        }
    }

    /// Applies orthogonal mode defaults while preserving explicit paths, endpoints, and user racing overrides.
    pub fn apply_preset(&mut self, preset: Preset) {
        let prev_racing = crate::governor::PresetRacingDefaults::for_preset(self.preset);
        let next_racing = crate::governor::PresetRacingDefaults::for_preset(preset);
        let default_abba = EvaluatorConfig::default().paired_abba_repeats;
        let default_pairs = MetrologyConfig::default().max_abba_pairs;
        if self.evaluator.paired_abba_repeats == prev_racing.paired_abba_repeats
            || self.evaluator.paired_abba_repeats == default_abba
        {
            self.evaluator.paired_abba_repeats = next_racing.paired_abba_repeats;
        }
        if self.metrology.max_abba_pairs == prev_racing.max_abba_pairs
            || self.metrology.max_abba_pairs == default_pairs
        {
            self.metrology.max_abba_pairs = next_racing.max_abba_pairs;
        }
        self.preset = preset;
        match preset {
            Preset::Adaptive => {
                self.database.num_islands = 4;
                self.database.migration_interval = 8;
                self.database.migration_rate = 0.2;
                self.prompt.diff_based_evolution = true;
                self.prompt.full_rewrite_probability = 0.15;
                self.dream.branch_width = 4;
                self.dream.refine_steps = 3;
                self.evaluator.paired_interleaved_eval = true;
            }
            Preset::Breakthrough => {
                self.database.num_islands = 4;
                self.database.migration_interval = 8;
                self.database.migration_rate = 0.2;
                self.prompt.diff_based_evolution = false;
                self.prompt.full_rewrite_probability = 0.35;
                self.dream.branch_width = 4;
                self.dream.refine_steps = 2;
                self.evaluator.paired_interleaved_eval = true;
            }
            Preset::MicroKernel => {
                self.database.num_islands = 3;
                self.database.migration_interval = 10;
                self.database.migration_rate = 0.15;
                self.prompt.diff_based_evolution = true;
                self.prompt.full_rewrite_probability = 0.10;
                self.evaluator.paired_interleaved_eval = true;
                self.metrology.enforce_bytecode_quotas = true;
            }
            Preset::Portfolio => {
                self.database.num_islands = 4;
                self.database.migration_interval = 8;
                self.database.migration_rate = 0.2;
                self.prompt.diff_based_evolution = true;
                self.prompt.full_rewrite_probability = 0.20;
                self.evaluator.paired_interleaved_eval = true;
            }
        }
    }

    /// Validates numeric invariants and bounds across configuration sections.
    pub fn validate(&self) -> Result<()> {
        let positive = [
            (self.max_iterations == 0, "max_iterations"),
            (self.database.num_islands == 0, "database.num_islands"),
            (
                self.database.population_size == 0,
                "database.population_size",
            ),
            (self.database.archive_size == 0, "database.archive_size"),
            (self.database.feature_bins == 0, "database.feature_bins"),
            (
                self.evaluator.parallel_evaluations == 0,
                "evaluator.parallel_evaluations",
            ),
            (self.evaluator.timeout_secs == 0, "evaluator.timeout_secs"),
        ];
        for (bad, name) in positive {
            if bad {
                return Err(BrachisError::Validation(format!(
                    "{name} must be greater than 0"
                )));
            }
        }
        for (dim, &bins) in &self.database.feature_bins_per_dim {
            if bins == 0 {
                return Err(BrachisError::Validation(format!(
                    "database.feature_bins_per_dim[{dim}] must be greater than 0"
                )));
            }
        }
        if let Some([lo, hi]) = self.evaluator.llm_score_bounds
            && (!lo.is_finite() || !hi.is_finite() || lo > hi)
        {
            return Err(BrachisError::Validation(
                "evaluator.llm_score_bounds must be finite with lo <= hi".to_owned(),
            ));
        }
        if let Some(t) = self.target_score
            && !t.is_finite()
        {
            return Err(BrachisError::Validation(
                "target_score must be finite".to_owned(),
            ));
        }
        if !self.convergence_threshold.is_finite() || self.convergence_threshold < 0.0 {
            return Err(BrachisError::Validation(
                "convergence_threshold must be finite and non-negative".to_owned(),
            ));
        }
        if !self.prompt.full_rewrite_probability.is_finite()
            || !(0.0..=1.0).contains(&self.prompt.full_rewrite_probability)
        {
            return Err(BrachisError::Validation(
                "prompt.full_rewrite_probability must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&self.database.migration_rate) {
            return Err(BrachisError::Validation(
                "database.migration_rate must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if !self.metrology.online_fdr_alpha.is_finite()
            || !(1e-6..=0.5).contains(&self.metrology.online_fdr_alpha)
        {
            return Err(BrachisError::Validation(
                "metrology.online_fdr_alpha must be finite within [1e-6, 0.5]".to_owned(),
            ));
        }
        self.metrology
            .soft_gate
            .validate()
            .map_err(BrachisError::Validation)?;
        if !self.metrology.futility_alpha.is_finite()
            || !(1e-6..=0.5).contains(&self.metrology.futility_alpha)
        {
            return Err(BrachisError::Validation(
                "metrology.futility_alpha must be finite within [1e-6, 0.5]".to_owned(),
            ));
        }
        if !self.metrology.abba_deadline_reserve_ratio.is_finite()
            || self.metrology.abba_deadline_reserve_ratio < 1.0
        {
            return Err(BrachisError::Validation(
                "metrology.abba_deadline_reserve_ratio must be finite and >= 1.0".to_owned(),
            ));
        }
        if let Some(b) = self.max_cost_usd
            && (!b.is_finite() || b <= 0.0)
        {
            return Err(BrachisError::Validation(
                "max_cost_usd must be finite and positive".to_owned(),
            ));
        }
        if let Some(r) = self.scope.max_diff_ratio
            && (!r.is_finite() || !(0.0..=1.0).contains(&r))
        {
            return Err(BrachisError::Validation(
                "scope.max_diff_ratio must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if self.dream.branch_width == 0 {
            return Err(BrachisError::Validation(
                "dream.branch_width must be greater than 0".to_owned(),
            ));
        }
        if !self.dream.min_structural_change_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.dream.min_structural_change_ratio)
        {
            return Err(BrachisError::Validation(
                "dream.min_structural_change_ratio must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if self.dream.replay_max_workers == 0 {
            return Err(BrachisError::Validation(
                "dream.replay_max_workers must be greater than 0".to_owned(),
            ));
        }
        if !self.dream.replay_parallelism_penalty.is_finite()
            || self.dream.replay_parallelism_penalty < 0.0
        {
            return Err(BrachisError::Validation(
                "dream.replay_parallelism_penalty must be finite and non-negative".to_owned(),
            ));
        }
        if !self.dream.stepping_stone_min_score_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.dream.stepping_stone_min_score_ratio)
        {
            return Err(BrachisError::Validation(
                "dream.stepping_stone_min_score_ratio must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if !self.dream.pareto_rel_margin.is_finite()
            || !(0.0..1.0).contains(&self.dream.pareto_rel_margin)
        {
            return Err(BrachisError::Validation(
                "dream.pareto_rel_margin must be within [0.0, 1.0)".to_owned(),
            ));
        }
        for (metric, &tol) in &self.evaluator.guard_metrics {
            if !tol.is_finite() || tol < 0.0 {
                return Err(BrachisError::Validation(format!(
                    "evaluator.guard_metrics[{metric}] must be finite and non-negative"
                )));
            }
        }
        if let Some(thr) = self.database.similarity_threshold
            && (!thr.is_finite() || !(0.0..=1.0).contains(&thr))
        {
            return Err(BrachisError::Validation(
                "database.similarity_threshold must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if !self.evaluator.max_ast_bloat_ratio.is_finite()
            || !(0.0..=5.0).contains(&self.evaluator.max_ast_bloat_ratio)
        {
            return Err(BrachisError::Validation(
                "evaluator.max_ast_bloat_ratio must be finite within [0.0, 5.0]".to_owned(),
            ));
        }
        if self.adaptive_arch.saturation_patience == 0 {
            return Err(BrachisError::Validation(
                "adaptive_arch.saturation_patience must be greater than 0".to_owned(),
            ));
        }
        if self.adaptive_arch.urgent_migration_cooldown == 0 {
            return Err(BrachisError::Validation(
                "adaptive_arch.urgent_migration_cooldown must be greater than 0".to_owned(),
            ));
        }
        if self.metrology.max_abba_pairs == 0 {
            return Err(BrachisError::Validation(
                "metrology.max_abba_pairs must be greater than 0".to_owned(),
            ));
        }
        if !self.metrology.hedged_eb_alpha.is_finite()
            || !(0.001..=0.5).contains(&self.metrology.hedged_eb_alpha)
        {
            return Err(BrachisError::Validation(
                "metrology.hedged_eb_alpha must be within [0.001, 0.5]".to_owned(),
            ));
        }
        if let Some(asp) = self.metrology.aspiration_target_ms
            && (!asp.is_finite() || asp <= 0.0)
        {
            return Err(BrachisError::Validation(
                "metrology.aspiration_target_ms must be finite and positive".to_owned(),
            ));
        }
        if self.metrology.bytecode_warn_hot_locals == 0 {
            return Err(BrachisError::Validation(
                "metrology.bytecode_warn_hot_locals must be greater than 0".to_owned(),
            ));
        }
        if self.metrology.bytecode_warn_hot_locals
            > self.metrology.bytecode_require_bench_hot_locals
        {
            return Err(BrachisError::Validation(
                "metrology.bytecode_warn_hot_locals must be <= metrology.bytecode_require_bench_hot_locals"
                    .to_owned(),
            ));
        }
        if self.metrology.bytecode_require_bench_hot_locals
            > self.metrology.bytecode_hard_max_hot_locals
        {
            return Err(BrachisError::Validation(
                "metrology.bytecode_require_bench_hot_locals must be <= metrology.bytecode_hard_max_hot_locals"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

macro_rules! assign_some {
    ($dst:expr, $src:expr, $($field:ident),+ $(,)?) => {
        $(if let Some(v) = $src.$field { $dst.$field = v; })+
    };
}

macro_rules! assign_opt {
    ($dst:expr, $src:expr, $($field:ident),+ $(,)?) => {
        $(if $src.$field.is_some() { $dst.$field = $src.$field; })+
    };
}

fn extract_env_var(raw: Option<&str>) -> Option<String> {
    let s = raw?.strip_prefix('$')?;
    let name = s.trim_matches(['{', '}']);
    (!name.is_empty()).then(|| name.to_owned())
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct OpenEvolveYaml {
    max_iterations: Option<u64>,
    checkpoint_interval: Option<u64>,
    random_seed: Option<u64>,
    language: Option<String>,
    file_suffix: Option<String>,
    diff_based_evolution: Option<bool>,
    full_rewrite_probability: Option<f64>,
    enforce_evolve_blocks: Option<bool>,
    max_code_length: Option<usize>,
    target_score: Option<f64>,
    early_stopping_patience: Option<u64>,
    convergence_threshold: Option<f64>,
    early_stopping_metric: Option<String>,
    max_total_tokens: Option<u64>,
    llm: Option<OpenEvolveLlmYaml>,
    prompt: Option<OpenEvolvePromptYaml>,
    database: Option<OpenEvolveDatabaseYaml>,
    evaluator: Option<OpenEvolveEvaluatorYaml>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct OpenEvolveModelYaml {
    name: Option<String>,
    weight: Option<f64>,
    provider: Option<String>,
    api_base: Option<String>,
    api_key: Option<String>,
    api_key_env: Option<String>,
    api_type: Option<String>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    max_tokens: Option<u32>,
    timeout: Option<u64>,
    timeout_secs: Option<u64>,
    reasoning_effort: Option<String>,
    max_budget_usd: Option<f64>,
}

struct SharedLlmDefaults {
    provider: Option<String>,
    api_base: Option<String>,
    api_key_env: Option<String>,
    api_type: Option<String>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    max_tokens: Option<u32>,
    timeout_secs: Option<u64>,
    reasoning_effort: Option<String>,
    max_budget_usd: Option<f64>,
}

impl OpenEvolveModelYaml {
    fn into_endpoint(self, shared: &SharedLlmDefaults) -> ModelEndpointConfig {
        let key_env = self
            .api_key_env
            .or_else(|| extract_env_var(self.api_key.as_deref()))
            .or_else(|| shared.api_key_env.clone());
        ModelEndpointConfig {
            name: self.name.unwrap_or_else(|| "default".to_owned()),
            weight: self.weight.unwrap_or(1.0),
            provider: self.provider.or_else(|| shared.provider.clone()),
            api_base: self.api_base.or_else(|| shared.api_base.clone()),
            api_key_env: key_env,
            api_type: self.api_type.or_else(|| shared.api_type.clone()),
            temperature: self.temperature.or(shared.temperature),
            top_p: self.top_p.or(shared.top_p),
            max_tokens: self.max_tokens.or(shared.max_tokens),
            timeout_secs: self.timeout.or(self.timeout_secs).or(shared.timeout_secs),
            reasoning_effort: self
                .reasoning_effort
                .or_else(|| shared.reasoning_effort.clone()),
            max_budget_usd: self.max_budget_usd.or(shared.max_budget_usd),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct OpenEvolveLlmYaml {
    provider: Option<String>,
    api_base: Option<String>,
    api_key: Option<String>,
    api_key_env: Option<String>,
    api_type: Option<String>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    max_tokens: Option<u32>,
    timeout: Option<u64>,
    retries: Option<u32>,
    reasoning_effort: Option<String>,
    max_budget_usd: Option<f64>,
    primary_model: Option<String>,
    primary_model_weight: Option<f64>,
    secondary_model: Option<String>,
    secondary_model_weight: Option<f64>,
    models: Vec<OpenEvolveModelYaml>,
    evaluator_models: Vec<OpenEvolveModelYaml>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct OpenEvolvePromptYaml {
    system_message: Option<String>,
    evaluator_system_message: Option<String>,
    template_dir: Option<PathBuf>,
    num_top_programs: Option<usize>,
    num_diverse_programs: Option<usize>,
    num_inspirations: Option<usize>,
    num_previous_attempts: Option<usize>,
    use_template_stochasticity: Option<bool>,
    include_artifacts: Option<bool>,
    max_artifact_bytes: Option<usize>,
    artifact_security_filter: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum LexicaseCaseYaml {
    Name(String),
    Obj { metric: String },
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct OpenEvolveLexicaseYaml {
    enabled: Option<bool>,
    cases: Vec<LexicaseCaseYaml>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct OpenEvolveDatabaseYaml {
    num_islands: Option<usize>,
    population_size: Option<usize>,
    archive_size: Option<usize>,
    feature_dimensions: Option<Vec<String>>,
    feature_bins: Option<FeatureBinsSpec>,
    migration_interval: Option<u64>,
    migration_rate: Option<f64>,
    elite_selection_ratio: Option<f64>,
    exploitation_ratio: Option<f64>,
    exploration_ratio: Option<f64>,
    db_path: Option<PathBuf>,
    embedding_model: Option<String>,
    similarity_threshold: Option<f64>,
    parent_strategy: Option<String>,
    lexicase_cases: Option<Vec<String>>,
    lexicase_selection: Option<OpenEvolveLexicaseYaml>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct OpenEvolveEvaluatorYaml {
    timeout: Option<u64>,
    max_retries: Option<u32>,
    parallel_evaluations: Option<usize>,
    cascade_evaluation: Option<bool>,
    cascade_thresholds: Option<Vec<f64>>,
    use_llm_feedback: Option<bool>,
    memory_limit_mb: Option<u64>,
    llm_feedback_weight: Option<f64>,
    llm_score_bounds: Option<[f64; 2]>,
    llm_feedback_strip_comments: Option<bool>,
    evaluator_args: Option<BTreeMap<String, serde_json::Value>>,
    enable_artifacts: Option<bool>,
    python_bin: Option<String>,
}

impl OpenEvolveYaml {
    fn into_evolution_config(self) -> EvolutionConfig {
        let mut cfg = EvolutionConfig::default();
        cfg.apply_preset(Preset::Adaptive);
        assign_some!(
            cfg,
            self,
            max_iterations,
            checkpoint_interval,
            random_seed,
            convergence_threshold,
            early_stopping_metric
        );
        assign_opt!(
            cfg,
            self,
            language,
            file_suffix,
            target_score,
            early_stopping_patience,
            max_total_tokens
        );
        assign_some!(
            cfg.prompt,
            self,
            diff_based_evolution,
            full_rewrite_probability,
            max_code_length
        );
        assign_some!(cfg.scope, self, enforce_evolve_blocks);

        if let Some(llm) = self.llm {
            let shared_api_base = llm.api_base.clone();
            let shared_api_key_env = llm
                .api_key_env
                .clone()
                .or_else(|| extract_env_var(llm.api_key.as_deref()));
            if shared_api_base.is_some() {
                cfg.llm.api_base = shared_api_base.clone();
            }
            if shared_api_key_env.is_some() {
                cfg.llm.api_key_env = shared_api_key_env.clone();
            }
            assign_some!(cfg.llm, llm, temperature, top_p, max_tokens, retries);
            if let Some(v) = llm.timeout {
                cfg.llm.timeout_secs = v;
            }

            let mut raw_models = llm.models;
            if raw_models.is_empty() {
                if let Some(primary) = llm.primary_model {
                    raw_models.push(OpenEvolveModelYaml {
                        name: Some(primary),
                        weight: Some(llm.primary_model_weight.unwrap_or(1.0)),
                        ..OpenEvolveModelYaml::default()
                    });
                }
                if let Some(secondary) = llm.secondary_model
                    && llm.secondary_model_weight.is_none_or(|w| w > 0.0)
                {
                    raw_models.push(OpenEvolveModelYaml {
                        name: Some(secondary),
                        weight: Some(llm.secondary_model_weight.unwrap_or(0.2)),
                        ..OpenEvolveModelYaml::default()
                    });
                }
            }
            let shared = SharedLlmDefaults {
                provider: llm.provider,
                api_base: shared_api_base,
                api_key_env: shared_api_key_env,
                api_type: llm.api_type,
                temperature: llm.temperature.or(Some(cfg.llm.temperature)),
                top_p: llm.top_p.or(Some(cfg.llm.top_p)),
                max_tokens: llm.max_tokens.or(Some(cfg.llm.max_tokens)),
                timeout_secs: llm.timeout.or(Some(cfg.llm.timeout_secs)),
                reasoning_effort: llm.reasoning_effort,
                max_budget_usd: llm.max_budget_usd,
            };
            cfg.llm.models = raw_models
                .into_iter()
                .map(|m| m.into_endpoint(&shared))
                .collect();
            cfg.llm.evaluator_models = if llm.evaluator_models.is_empty() {
                cfg.llm.models.clone()
            } else {
                llm.evaluator_models
                    .into_iter()
                    .map(|m| m.into_endpoint(&shared))
                    .collect()
            };
        }
        if let Some(p) = self.prompt {
            assign_opt!(
                cfg.prompt,
                p,
                system_message,
                evaluator_system_message,
                template_dir,
                num_inspirations
            );
            assign_some!(
                cfg.prompt,
                p,
                num_top_programs,
                num_diverse_programs,
                num_previous_attempts,
                use_template_stochasticity,
                include_artifacts,
                max_artifact_bytes,
                artifact_security_filter
            );
        }
        if let Some(db) = self.database {
            assign_some!(
                cfg.database,
                db,
                num_islands,
                population_size,
                archive_size,
                feature_dimensions,
                migration_interval,
                migration_rate,
                elite_selection_ratio,
                exploitation_ratio,
                exploration_ratio
            );
            assign_opt!(
                cfg.database,
                db,
                db_path,
                embedding_model,
                similarity_threshold,
                parent_strategy
            );
            if let Some(cases) = db.lexicase_cases {
                cfg.database.lexicase_cases = cases;
            }
            if let Some(spec) = db.feature_bins {
                cfg.database.feature_bins = spec.default_bins();
                if let Some(map) = spec.per_dim() {
                    cfg.database.feature_bins_per_dim = map.clone();
                }
            }
            if let Some(lex) = db.lexicase_selection
                && lex.enabled.unwrap_or(!lex.cases.is_empty())
            {
                cfg.database.parent_strategy = Some("lexicase".to_owned());
                cfg.database.lexicase_cases = lex
                    .cases
                    .into_iter()
                    .map(|c| match c {
                        LexicaseCaseYaml::Name(s) => s,
                        LexicaseCaseYaml::Obj { metric } => metric,
                    })
                    .collect();
            }
        }
        if let Some(ev) = self.evaluator {
            if let Some(v) = ev.timeout {
                cfg.evaluator.timeout_secs = v;
            }
            assign_opt!(
                cfg.evaluator,
                ev,
                memory_limit_mb,
                llm_score_bounds,
                python_bin
            );
            assign_some!(
                cfg.evaluator,
                ev,
                max_retries,
                parallel_evaluations,
                cascade_evaluation,
                cascade_thresholds,
                use_llm_feedback,
                llm_feedback_weight,
                llm_feedback_strip_comments,
                evaluator_args,
                enable_artifacts
            );
        }
        cfg
    }
}

/// Migrates flat top-level `brachis_workspace(action="init")`-style TOML aliases into their canonical sections
/// only when the canonical field is absent, preventing silent drops of `evaluator_path`,
/// `compliance_mode`, `cascade_thresholds`, `feature_dimensions`, and related keys.
fn normalize_flat_toml_aliases(val: &mut serde_json::Value) {
    let Some(root) = val.as_object_mut() else {
        return;
    };
    let top_aliases = [
        ("evaluator_path", "evaluator_file"),
        ("initial_program_path", "initial_program"),
    ];
    for (alias, canonical) in top_aliases {
        if !root.contains_key(canonical)
            && let Some(v) = root.remove(alias)
        {
            root.insert(canonical.to_owned(), v);
        }
    }
    let section_aliases: [(&str, &[&str]); 4] = [
        (
            "evaluator",
            &[
                "sandbox_mode",
                "timeout_secs",
                "paired_interleaved_eval",
                "paired_abba_repeats",
                "cascade_evaluation",
                "cascade_thresholds",
                "max_ast_bloat_ratio",
                "compliance_mode",
                "exclusive_benchmark",
                "python_bin",
                "guard_metrics",
            ],
        ),
        (
            "database",
            &["feature_dimensions", "num_islands", "parent_strategy"],
        ),
        ("dream", &["branch_width", "refine_steps", "baseline_mode"]),
        (
            "metrology",
            &[
                "rival_steady_ms",
                "aspiration_target_ms",
                "enforce_bytecode_quotas",
                "bytecode_warn_hot_locals",
                "bytecode_require_bench_hot_locals",
                "bytecode_hard_max_hot_locals",
                "max_abba_pairs",
                "futility_alpha",
                "futility_se_z",
                "enable_online_fdr",
                "enforce_change_manifest",
                "max_compile_tax_bytes",
            ],
        ),
    ];
    for (section, keys) in section_aliases {
        let mut moved = Vec::new();
        for &key in keys {
            if let Some(v) = root.remove(key) {
                moved.push((key, v));
            }
        }
        if moved.is_empty() {
            continue;
        }
        let sec = root
            .entry(section.to_owned())
            .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
        if let Some(sec_obj) = sec.as_object_mut() {
            for (key, v) in moved {
                sec_obj.entry(key.to_owned()).or_insert(v);
            }
        }
    }
}

/// Recursively merges explicit keys from `overlay` over `base`.
fn merge_json_values(base: &mut serde_json::Value, overlay: serde_json::Value) {
    match (base, overlay) {
        (serde_json::Value::Object(base_obj), serde_json::Value::Object(overlay_obj)) => {
            for (k, v) in overlay_obj {
                match base_obj.get_mut(&k) {
                    Some(existing) if existing.is_object() && v.is_object() => {
                        merge_json_values(existing, v);
                    }
                    _ => {
                        base_obj.insert(k, v);
                    }
                }
            }
        }
        (slot, val) => *slot = val,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_pass_preset_loading_and_override() {
        let bt = EvolutionConfig::from_toml_str("preset = \"breakthrough\"\n")
            .expect("parse breakthrough preset");
        assert_eq!(bt.preset, Preset::Breakthrough);
        assert!(!bt.prompt.diff_based_evolution);
        assert!((bt.prompt.full_rewrite_probability - 0.35).abs() < 1e-12);
        assert_eq!(bt.dream.refine_steps, 2);

        let mk = EvolutionConfig::from_toml_str_with_preset_override(
            "[database]\nnum_islands = 7\n",
            Some(Preset::MicroKernel),
        )
        .expect("parse micro_kernel override");
        assert_eq!(mk.preset, Preset::MicroKernel);
        assert_eq!(mk.database.num_islands, 7);
        assert_eq!(mk.database.migration_interval, 10);
        assert!((mk.database.migration_rate - 0.15).abs() < 1e-12);
        assert!((mk.prompt.full_rewrite_probability - 0.10).abs() < 1e-12);
        assert!(mk.metrology.enforce_bytecode_quotas);
        assert_eq!(mk.evaluator.paired_abba_repeats, 3);
        assert_eq!(
            mk.metrology.max_abba_pairs,
            crate::eval::tiered_racing::DEFAULT_MAX_ABBA_PAIRS
        );
        assert_eq!(MetrologyConfig::default().max_abba_pairs, 12);

        // Explicit user racing overrides must survive both TOML two-pass merge and apply_preset.
        let mk_override = EvolutionConfig::from_toml_str(
            "preset = \"micro_kernel\"\n[evaluator]\npaired_abba_repeats = 4\n[metrology]\nmax_abba_pairs = 16\n",
        )
        .expect("parse micro_kernel racing override");
        assert_eq!(mk_override.evaluator.paired_abba_repeats, 4);
        assert_eq!(mk_override.metrology.max_abba_pairs, 16);
        let prof_override = crate::governor::preset_profile(Preset::MicroKernel, &mk_override);
        assert_eq!(prof_override.racing_defaults.paired_abba_repeats, 4);
        assert_eq!(prof_override.racing_defaults.max_abba_pairs, 16);

        let mut manual = EvolutionConfig::default();
        manual.evaluator.paired_abba_repeats = 0;
        manual.metrology.max_abba_pairs = 8;
        manual.apply_preset(Preset::MicroKernel);
        assert_eq!(manual.evaluator.paired_abba_repeats, 0);
        assert_eq!(manual.metrology.max_abba_pairs, 8);
    }

    #[test]
    fn sandbox_mode_trusted_host_aliases_and_evaluator_defaults() {
        for raw in ["\"trusted_host\"", "\"host_unsandboxed\"", "\"none\""] {
            let parsed: SandboxMode = serde_json::from_str(raw).expect("parse sandbox mode");
            assert_eq!(parsed, SandboxMode::TrustedHost);
            assert_eq!(parsed.as_str(), "trusted_host");
        }
        let cfg = EvolutionConfig::from_toml_str("").expect("default toml");
        assert_eq!(cfg.evaluator.docker_pids_limit, Some(128));
        assert!(cfg.evaluator.docker_read_only);
        assert!(cfg.evaluator.exclusive_benchmark);
        assert_eq!(cfg.evaluator.python_isolated_flags, None);
        assert!(cfg.evaluator.allow_unix_sockets.is_empty());
        assert!(cfg.evaluator.sandbox_writable_dirs.is_empty());
        assert_eq!(cfg.prompt.max_code_length, 20_000);
    }

    #[test]
    fn flat_toml_aliases_normalize_to_canonical_fields() {
        let raw = r#"
evaluator_path = "/tmp/eval.py"
initial_program_path = "main.py"
sandbox_mode = "trusted_host"
timeout_secs = 180
paired_interleaved_eval = true
paired_abba_repeats = 3
cascade_evaluation = true
cascade_thresholds = [0.2, 0.4]
max_ast_bloat_ratio = 0.75
compliance_mode = "makefun_strict"
feature_dimensions = ["code_kb", "complexity"]
num_islands = 5
branch_width = 3
refine_steps = 4
"#;
        let cfg = EvolutionConfig::from_toml_str(raw).expect("parse flat toml");
        assert_eq!(
            cfg.evaluator_file.as_deref(),
            Some(Path::new("/tmp/eval.py"))
        );
        assert_eq!(cfg.initial_program.as_deref(), Some(Path::new("main.py")));
        assert_eq!(cfg.evaluator.sandbox_mode, SandboxMode::TrustedHost);
        assert_eq!(cfg.evaluator.timeout_secs, 180);
        assert!(cfg.evaluator.paired_interleaved_eval);
        assert_eq!(cfg.evaluator.paired_abba_repeats, 3);
        assert!(cfg.evaluator.cascade_evaluation);
        assert_eq!(cfg.evaluator.cascade_thresholds, vec![0.2, 0.4]);
        assert!((cfg.evaluator.max_ast_bloat_ratio - 0.75).abs() < 1e-12);
        assert_eq!(cfg.evaluator.compliance_mode, ComplianceMode::MakefunStrict);
        assert_eq!(
            cfg.database.feature_dimensions,
            vec!["code_kb", "complexity"]
        );
        assert_eq!(cfg.database.num_islands, 5);
        assert_eq!(cfg.dream.branch_width, 3);
        assert_eq!(cfg.dream.refine_steps, 4);
    }
}
