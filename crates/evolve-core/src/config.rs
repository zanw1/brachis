//! Configuration schema, presets, and TOML/OpenEvolve-YAML loaders.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{EvolveError, Result};
use crate::model::ScopePolicy;

/// Built-in evolutionary algorithm presets unifying upstream methodologies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    #[default]
    Hybrid,
    #[serde(rename = "openevolve", alias = "open_evolve")]
    OpenEvolve,
    #[serde(alias = "shinkaevolve", alias = "shinka_evolve")]
    Shinka,
    Gepa,
    #[serde(alias = "adaevolve")]
    AdaEvolve,
    #[serde(alias = "evox")]
    EvoX,
    #[serde(alias = "skyopt")]
    SkyOpt,
    #[serde(rename = "eoh", alias = "eo_h")]
    EoH,
    #[serde(alias = "reevo")]
    ReEvo,
    #[serde(alias = "mctsahd")]
    MctsAhd,
    #[serde(alias = "auto_research")]
    Autoresearch,
    #[serde(alias = "evolutionkernel")]
    EvolutionKernel,
}

impl Preset {
    /// Returns all 12 supported presets in canonical order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::Hybrid,
            Self::OpenEvolve,
            Self::Shinka,
            Self::Gepa,
            Self::AdaEvolve,
            Self::EvoX,
            Self::SkyOpt,
            Self::EoH,
            Self::ReEvo,
            Self::MctsAhd,
            Self::Autoresearch,
            Self::EvolutionKernel,
        ]
    }
}

impl fmt::Display for Preset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Hybrid => "hybrid",
            Self::OpenEvolve => "openevolve",
            Self::Shinka => "shinka",
            Self::Gepa => "gepa",
            Self::AdaEvolve => "ada_evolve",
            Self::EvoX => "evo_x",
            Self::SkyOpt => "sky_opt",
            Self::EoH => "eoh",
            Self::ReEvo => "re_evo",
            Self::MctsAhd => "mcts_ahd",
            Self::Autoresearch => "autoresearch",
            Self::EvolutionKernel => "evolution_kernel",
        })
    }
}

impl FromStr for Preset {
    type Err = EvolveError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "hybrid" => Ok(Self::Hybrid),
            "openevolve" | "open_evolve" => Ok(Self::OpenEvolve),
            "shinka" | "shinkaevolve" | "shinka_evolve" => Ok(Self::Shinka),
            "gepa" => Ok(Self::Gepa),
            "adaevolve" | "ada_evolve" => Ok(Self::AdaEvolve),
            "evox" | "evo_x" => Ok(Self::EvoX),
            "skyopt" | "sky_opt" => Ok(Self::SkyOpt),
            "eoh" => Ok(Self::EoH),
            "reevo" | "re_evo" => Ok(Self::ReEvo),
            "mcts_ahd" | "mctsahd" => Ok(Self::MctsAhd),
            "autoresearch" | "auto_research" => Ok(Self::Autoresearch),
            "evolution_kernel" | "evolutionkernel" => Ok(Self::EvolutionKernel),
            other => Err(EvolveError::Config(format!("unknown preset: {other}"))),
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
    /// Disables the local novelty similarity pre-gate while retaining exact SHA-256 deduplication.
    #[serde(default)]
    pub disable_novelty_gate: bool,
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
        }
    }
}

/// LLM model endpoint metadata (transport lives in `evolve-llm`).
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
    #[serde(default)]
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
    /// `0` disables bridge-managed ABBA while still exporting `EVOLVE_BASELINE_DIR`).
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
            exclusive_benchmark: false,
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

/// Top-level `evolve-rs` configuration shared across CLI, core, UI, and MCP.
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
}

impl Default for EvolutionConfig {
    fn default() -> Self {
        Self {
            run_name: None,
            preset: Preset::Hybrid,
            max_iterations: 100,
            checkpoint_interval: 10,
            random_seed: 42,
            language: None,
            file_suffix: None,
            initial_program: None,
            candidate_paths: Vec::new(),
            evaluator_file: None,
            workspace_dir: PathBuf::from("."),
            state_dir: PathBuf::from(".evolve"),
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
        }
    }
}

impl EvolutionConfig {
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let cfg: Self = toml::from_str(input)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::from_toml_str(&fs::read_to_string(path).map_err(|e| EvolveError::io_path(path, e))?)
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
        let raw = fs::read_to_string(path).map_err(|e| EvolveError::io_path(path, e))?;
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
        let path = path.as_ref();
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("toml") => Self::from_toml_file(path),
            Some("yaml" | "yml") => Self::from_openevolve_yaml_file(path),
            other => Err(EvolveError::Config(format!(
                "unsupported config file extension {other:?} for {}",
                path.display()
            ))),
        }
    }

    /// Applies preset defaults while preserving explicit paths and endpoints.
    pub fn apply_preset(&mut self, preset: Preset) {
        self.preset = preset;
        match preset {
            Preset::Hybrid => {
                self.database.num_islands = 4;
                self.database.migration_interval = 8;
                self.database.migration_rate = 0.2;
                self.prompt.diff_based_evolution = true;
                self.prompt.full_rewrite_probability = 0.15;
                self.dream.branch_width = 4;
                self.dream.refine_steps = 3;
            }
            Preset::OpenEvolve => {
                self.database.num_islands = 5;
                self.database.migration_interval = 50;
                self.database.migration_rate = 0.1;
                self.prompt.diff_based_evolution = true;
            }
            Preset::Shinka => {
                self.database.num_islands = 4;
                self.database.migration_interval = 10;
                self.database.migration_rate = 0.15;
                self.prompt.diff_based_evolution = true;
                self.prompt.full_rewrite_probability = 0.10;
            }
            Preset::Gepa => {
                self.database.num_islands = 3;
                self.database.migration_interval = 12;
                self.database.migration_rate = 0.15;
                self.prompt.diff_based_evolution = false;
            }
            Preset::AdaEvolve => {
                self.database.num_islands = 4;
                self.database.migration_interval = 6;
                self.database.migration_rate = 0.2;
                self.prompt.full_rewrite_probability = 0.15;
            }
            Preset::EvoX => {
                self.database.num_islands = 4;
                self.database.migration_interval = 8;
                self.database.migration_rate = 0.2;
                self.prompt.full_rewrite_probability = 0.12;
            }
            Preset::SkyOpt => {
                self.database.num_islands = 4;
                self.database.migration_interval = 8;
                self.database.migration_rate = 0.2;
                self.prompt.full_rewrite_probability = 0.15;
                self.evaluator.paired_interleaved_eval = true;
            }
            Preset::EoH => {
                self.database.num_islands = 3;
                self.database.migration_interval = 10;
                self.database.migration_rate = 0.15;
                self.prompt.diff_based_evolution = false;
            }
            Preset::ReEvo => {
                self.database.num_islands = 3;
                self.database.migration_interval = 10;
                self.database.migration_rate = 0.15;
                self.prompt.diff_based_evolution = false;
            }
            Preset::MctsAhd => {
                self.database.num_islands = 2;
                self.database.migration_interval = 12;
                self.database.migration_rate = 0.15;
                self.prompt.full_rewrite_probability = 0.20;
            }
            Preset::Autoresearch => {
                self.database.num_islands = 1;
                self.database.migration_interval = 50;
                self.evaluator.parallel_evaluations = 1;
                self.evaluator.cascade_evaluation = false;
            }
            Preset::EvolutionKernel => {
                self.database.num_islands = 4;
                self.database.migration_interval = 8;
                self.database.migration_rate = 0.2;
                self.prompt.diff_based_evolution = true;
                self.prompt.full_rewrite_probability = 0.10;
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
                return Err(EvolveError::Validation(format!(
                    "{name} must be greater than 0"
                )));
            }
        }
        for (dim, &bins) in &self.database.feature_bins_per_dim {
            if bins == 0 {
                return Err(EvolveError::Validation(format!(
                    "database.feature_bins_per_dim[{dim}] must be greater than 0"
                )));
            }
        }
        if let Some([lo, hi]) = self.evaluator.llm_score_bounds
            && (!lo.is_finite() || !hi.is_finite() || lo > hi)
        {
            return Err(EvolveError::Validation(
                "evaluator.llm_score_bounds must be finite with lo <= hi".to_owned(),
            ));
        }
        if let Some(t) = self.target_score
            && !t.is_finite()
        {
            return Err(EvolveError::Validation(
                "target_score must be finite".to_owned(),
            ));
        }
        if !self.convergence_threshold.is_finite() || self.convergence_threshold < 0.0 {
            return Err(EvolveError::Validation(
                "convergence_threshold must be finite and non-negative".to_owned(),
            ));
        }
        if !self.prompt.full_rewrite_probability.is_finite()
            || !(0.0..=1.0).contains(&self.prompt.full_rewrite_probability)
        {
            return Err(EvolveError::Validation(
                "prompt.full_rewrite_probability must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&self.database.migration_rate) {
            return Err(EvolveError::Validation(
                "database.migration_rate must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if let Some(b) = self.max_cost_usd
            && (!b.is_finite() || b <= 0.0)
        {
            return Err(EvolveError::Validation(
                "max_cost_usd must be finite and positive".to_owned(),
            ));
        }
        if let Some(r) = self.scope.max_diff_ratio
            && (!r.is_finite() || !(0.0..=1.0).contains(&r))
        {
            return Err(EvolveError::Validation(
                "scope.max_diff_ratio must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if self.dream.branch_width == 0 {
            return Err(EvolveError::Validation(
                "dream.branch_width must be greater than 0".to_owned(),
            ));
        }
        if !self.dream.min_structural_change_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.dream.min_structural_change_ratio)
        {
            return Err(EvolveError::Validation(
                "dream.min_structural_change_ratio must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if self.dream.replay_max_workers == 0 {
            return Err(EvolveError::Validation(
                "dream.replay_max_workers must be greater than 0".to_owned(),
            ));
        }
        if !self.dream.replay_parallelism_penalty.is_finite()
            || self.dream.replay_parallelism_penalty < 0.0
        {
            return Err(EvolveError::Validation(
                "dream.replay_parallelism_penalty must be finite and non-negative".to_owned(),
            ));
        }
        if !self.dream.stepping_stone_min_score_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.dream.stepping_stone_min_score_ratio)
        {
            return Err(EvolveError::Validation(
                "dream.stepping_stone_min_score_ratio must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if !self.dream.pareto_rel_margin.is_finite()
            || !(0.0..1.0).contains(&self.dream.pareto_rel_margin)
        {
            return Err(EvolveError::Validation(
                "dream.pareto_rel_margin must be within [0.0, 1.0)".to_owned(),
            ));
        }
        for (metric, &tol) in &self.evaluator.guard_metrics {
            if !tol.is_finite() || tol < 0.0 {
                return Err(EvolveError::Validation(format!(
                    "evaluator.guard_metrics[{metric}] must be finite and non-negative"
                )));
            }
        }
        if let Some(thr) = self.database.similarity_threshold
            && (!thr.is_finite() || !(0.0..=1.0).contains(&thr))
        {
            return Err(EvolveError::Validation(
                "database.similarity_threshold must be within [0.0, 1.0]".to_owned(),
            ));
        }
        if !self.evaluator.max_ast_bloat_ratio.is_finite()
            || !(0.0..=5.0).contains(&self.evaluator.max_ast_bloat_ratio)
        {
            return Err(EvolveError::Validation(
                "evaluator.max_ast_bloat_ratio must be finite within [0.0, 5.0]".to_owned(),
            ));
        }
        if self.adaptive_arch.saturation_patience == 0 {
            return Err(EvolveError::Validation(
                "adaptive_arch.saturation_patience must be greater than 0".to_owned(),
            ));
        }
        if self.adaptive_arch.urgent_migration_cooldown == 0 {
            return Err(EvolveError::Validation(
                "adaptive_arch.urgent_migration_cooldown must be greater than 0".to_owned(),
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
        cfg.apply_preset(Preset::OpenEvolve);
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(!cfg.evaluator.exclusive_benchmark);
        assert_eq!(cfg.evaluator.python_isolated_flags, None);
        assert!(cfg.evaluator.allow_unix_sockets.is_empty());
        assert!(cfg.evaluator.sandbox_writable_dirs.is_empty());
        assert_eq!(cfg.prompt.max_code_length, 20_000);
    }
}
