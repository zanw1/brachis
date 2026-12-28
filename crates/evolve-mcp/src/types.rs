//! Shared typed tool schemas, Reference-over-Value helpers, and secret guards for `evolve-mcp`.

use std::collections::BTreeMap;
use std::sync::Arc;

use evolve_core::config::{Preset, SandboxMode};
use evolve_core::model::{EvalTier, ParadigmStatus, SearchMode};
use rmcp::model::{ContentBlock, JsonObject, Resource};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

pub const ARTIFACT_SIZE_CAP_BYTES: usize = 32 * 1024;
pub const MAX_ERROR_EXCERPT_CHARS: usize = 800;
pub const MAX_HANDOFF_BRIEF_BYTES: usize = evolve_core::governor::MAX_HANDOFF_BRIEF_BYTES;
pub const COMPAT_INLINE_CODE_CAP_BYTES: usize = 4096;
pub const DEFAULT_MCP_MAX_CODE_LENGTH: usize = 262_144;
pub const MAX_RECENT_FAILURES: usize = 5;
pub const MAX_INSPIRATIONS: usize = 2;
pub const MAX_HOTSPOTS: usize = 3;
pub const MAX_BOTTLENECKS: usize = 3;
pub const MAX_DEAD_ENDS: usize = 5;
pub const MAX_EVAL_SCALARS: usize = 8;

const FORBIDDEN_SECRET_KEYS: &[&str] = &[
    "api_key", "apikey", "access_token", "auth_token", "authorization", "bearer",
    "client_secret", "credential", "credentials", "password", "private_key", "secret", "secret_key",
];

/// Generates an `Arc<JsonObject>` JSON Schema 2020-12 object via `schemars 1.2`.
pub fn schema_for_object<T: JsonSchema>() -> Arc<JsonObject> {
    match serde_json::to_value(schemars::schema_for!(T)) {
        Ok(Value::Object(map)) => Arc::new(map),
        _ => Arc::new(JsonObject::new()),
    }
}

/// Builds a typed MCP `resource_link` content block referencing an `evolve://` URI.
pub fn make_resource_link(uri: impl Into<String>, name: impl Into<String>, description: impl Into<String>, mime_type: impl Into<String>) -> ContentBlock {
    ContentBlock::resource_link(Resource::new(uri, name).with_description(description).with_mime_type(mime_type))
}

/// Truncates `text` to at most `max_chars` Unicode scalar values with a concise suffix.
pub fn compact_excerpt(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars { return text.to_owned(); }
    let end = text.char_indices().nth(max_chars.saturating_sub(14)).map_or(text.len(), |(i, _)| i);
    format!("{}...[truncated]", &text[..end])
}

/// Truncates `text` to at most `max_bytes` UTF-8 bytes on a char boundary.
pub fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes { return (text.to_owned(), false); }
    let marker = "\n...[truncated]";
    let mut cut = max_bytes.saturating_sub(marker.len()).min(text.len());
    while cut > 0 && !text.is_char_boundary(cut) { cut -= 1; }
    (format!("{}{marker}", &text[..cut]), true)
}

/// Conservative token estimate (`ceil(bytes / 4)`) used for budget verification.
pub fn estimate_tokens(text: &str) -> usize { text.len().div_ceil(4) }

/// Rejects JSON objects containing credential or API key field names (zero-secret policy).
pub fn reject_secret_keys(value: &Value) -> Result<(), String> {
    match value {
        Value::Object(map) => map.iter().try_for_each(|(k, v)| {
            let norm = k.to_ascii_lowercase().replace('-', "_");
            if FORBIDDEN_SECRET_KEYS.iter().any(|bad| norm == *bad || norm.ends_with(&format!("_{bad}"))) {
                return Err(format!("Refusing credential/secret field {k:?} in MCP parameters (zero-secret policy)"));
            }
            reject_secret_keys(v)
        }),
        Value::Array(items) => items.iter().try_for_each(reject_secret_keys),
        _ => Ok(()),
    }
}

/// Rejects path traversal segments (`..`) and absolute paths, returning a normalized relative path.
pub fn sanitize_relative_path(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().replace('\\', "/");
    if trimmed.is_empty() { return Err("path must not be empty".to_owned()); }
    let mut s = trimmed.as_str();
    while let Some(rest) = s.strip_prefix("./") { s = rest; }
    if s.starts_with('/') { return Err(format!("absolute path {raw:?} is not allowed; pass workspace-relative path")); }
    if s.split('/').any(|seg| seg == "..") { return Err(format!("path traversal '..' rejected in {raw:?}")); }
    Ok(s.to_owned())
}

/// Accepts either a JSON string or unsigned integer for optional ID fields such as `mcts_node_id`.
fn deserialize_opt_id<'de, D>(de: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<Value>::deserialize(de)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(Value::Number(n)) => Ok(Some(n.to_string())),
        Some(other) => Err(serde::de::Error::custom(format!("expected string or integer id, got {other}"))),
    }
}

/// Accepts either a JSON unsigned integer or numeric string for optional `tpe_trial_id`.
fn deserialize_opt_u64<'de, D>(de: D) -> Result<Option<u64>, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<Value>::deserialize(de)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom(format!("expected unsigned integer, got {n}"))),
        Some(Value::String(s)) => s
            .trim()
            .parse::<u64>()
            .map(Some)
            .map_err(|_| serde::de::Error::custom(format!("invalid integer string {s:?}"))),
        Some(other) => Err(serde::de::Error::custom(format!("expected integer trial id, got {other}"))),
    }
}

const fn default_page_limit() -> usize { 5 }
const fn default_five() -> usize { 5 }
const fn default_three() -> usize { 3 }
const fn default_true() -> bool { true }
fn default_python() -> String { "python".to_owned() }

/// Strong schema enum covering all 12 built-in evolutionary presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PresetArg {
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

impl PresetArg {
    /// Converts this schema enum into `evolve_core::config::Preset`.
    pub const fn into_preset(self) -> Preset {
        match self {
            Self::Hybrid => Preset::Hybrid,
            Self::OpenEvolve => Preset::OpenEvolve,
            Self::Shinka => Preset::Shinka,
            Self::Gepa => Preset::Gepa,
            Self::AdaEvolve => Preset::AdaEvolve,
            Self::EvoX => Preset::EvoX,
            Self::SkyOpt => Preset::SkyOpt,
            Self::EoH => Preset::EoH,
            Self::ReEvo => Preset::ReEvo,
            Self::MctsAhd => Preset::MctsAhd,
            Self::Autoresearch => Preset::Autoresearch,
            Self::EvolutionKernel => Preset::EvolutionKernel,
        }
    }
}

/// Strong schema enum for evaluator execution sandbox backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SandboxModeArg {
    Local,
    #[serde(alias = "host_unsandboxed", alias = "none")]
    TrustedHost,
    Docker,
}

impl SandboxModeArg {
    /// Converts this schema enum into `evolve_core::config::SandboxMode`.
    pub const fn into_core(self) -> SandboxMode {
        match self {
            Self::Local => SandboxMode::Local,
            Self::TrustedHost => SandboxMode::TrustedHost,
            Self::Docker => SandboxMode::Docker,
        }
    }
}

/// Strong schema enum for evaluation tiers (`fast`, `medium`, `full`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TierArg {
    #[serde(alias = "smoke")]
    Fast,
    Medium,
    #[serde(alias = "holdout", alias = "final")]
    Full,
}

impl TierArg {
    /// Maps the MCP tier onto `evolve_core::model::EvalTier` (`medium` executes full stages).
    pub const fn into_eval_tier(self) -> EvalTier {
        match self {
            Self::Fast => EvalTier::Fast,
            Self::Medium | Self::Full => EvalTier::Full,
        }
    }
}

/// Strong schema enum for strategic paradigm search modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SearchModeArg {
    Diagnose,
    ArchitecturalPivot,
    StructuralRefactor,
    MergeSpecialists,
    LocalTune,
}

impl SearchModeArg {
    /// Converts this schema enum into `evolve_core::model::SearchMode`.
    pub const fn into_core(self) -> SearchMode {
        match self {
            Self::Diagnose => SearchMode::Diagnose,
            Self::ArchitecturalPivot => SearchMode::ArchitecturalPivot,
            Self::StructuralRefactor => SearchMode::StructuralRefactor,
            Self::MergeSpecialists => SearchMode::MergeSpecialists,
            Self::LocalTune => SearchMode::LocalTune,
        }
    }

    /// Converts from `evolve_core::model::SearchMode`.
    pub const fn from_core(mode: SearchMode) -> Self {
        match mode {
            SearchMode::Diagnose => Self::Diagnose,
            SearchMode::ArchitecturalPivot => Self::ArchitecturalPivot,
            SearchMode::StructuralRefactor => Self::StructuralRefactor,
            SearchMode::MergeSpecialists => Self::MergeSpecialists,
            SearchMode::LocalTune => Self::LocalTune,
        }
    }
}

/// Strong schema enum selecting `evolve_probe` mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProbeModeArg {
    Decompose,
    AbBench,
    RecordOnly,
}

/// Strong schema enum for tracked paradigm attempt lifecycle status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParadigmStatusArg {
    Proposed,
    Won,
    Refuted,
    Abandoned,
}

impl ParadigmStatusArg {
    /// Converts this schema enum into `evolve_core::model::ParadigmStatus`.
    pub const fn into_core(self) -> ParadigmStatus {
        match self {
            Self::Proposed => ParadigmStatus::Proposed,
            Self::Won => ParadigmStatus::Won,
            Self::Refuted => ParadigmStatus::Refuted,
            Self::Abandoned => ParadigmStatus::Abandoned,
        }
    }
}

macro_rules! dto {
    ($( $(#[$m:meta])* pub struct $name:ident { $($body:tt)* } )*) => {
        $(
            $(#[$m])*
            #[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
            pub struct $name { $($body)* }
        )*
    };
}

dto! {
    pub struct ProgramMeta {
        pub id: String, pub parent_id: Option<String>, pub island_id: usize, pub generation: u64,
        pub score: Option<f64>, pub status: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub variation_op: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")] pub metrics: BTreeMap<String, f64>,
        pub source_uri: String,
    }
    pub struct HotspotSummary { pub function: String, pub location: String, pub pct_time: f64 }
    pub struct BottleneckSummary {
        pub name: String,
        pub ms: f64,
        pub pct: f64,
        pub is_compile_tax: bool,
    }
    pub struct DeadEndSummary {
        pub paradigm: String,
        pub status: String,
        pub reason: String,
    }
    pub struct SpecialistPairSummary {
        pub primary_id: String,
        pub secondary_id: String,
        pub primary_wins: Vec<String>,
        pub secondary_wins: Vec<String>,
    }
    pub struct ContrastPairSummary {
        pub better_id: String,
        pub worse_id: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub score_delta: Option<f64>,
        pub better_source_uri: String,
        pub worse_source_uri: String,
    }
    pub struct FailureSummary {
        pub id: String,
        pub status: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub hypothesis: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub paradigm: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub score_delta: Option<f64>,
        pub error_excerpt: String,
        pub log_uri: String,
    }
    pub struct TpeSuggestion { pub trial_id: u64, pub params: BTreeMap<String, Value>, pub algorithm: String }

    pub struct RunInitParams {
        pub workspace_dir: String,
        #[serde(default)] pub run_name: Option<String>,
        #[serde(default)] pub preset: Option<PresetArg>,
        #[serde(default)] pub initial_program_path: Option<String>,
        #[serde(default)] pub candidate_paths: Vec<String>,
        #[serde(default)] pub evaluator_path: Option<String>,
        #[serde(default)] pub feature_dimensions: Vec<String>,
        #[serde(default)] pub num_islands: Option<usize>,
        #[serde(default)] pub max_iterations: Option<u64>,
        #[serde(default)] pub seed_metrics: Option<BTreeMap<String, f64>>,
        #[serde(default)] pub evaluate_seed: Option<bool>,
        #[serde(default)] pub language: Option<String>,
        #[serde(default)] pub sandbox_mode: Option<SandboxModeArg>,
        #[serde(default)] pub docker_image: Option<String>,
        #[serde(default)] pub docker_platform: Option<String>,
        #[serde(default)] pub docker_extra_mounts: Vec<String>,
        #[serde(default)] pub docker_env: BTreeMap<String, String>,
        #[serde(default)] pub allow_unix_sockets: Vec<String>,
        #[serde(default)] pub max_code_length: Option<usize>,
        #[serde(default)] pub timeout_secs: Option<u64>,
        #[serde(default)] pub max_retries: Option<u32>,
        #[serde(default)] pub exclusive_benchmark: Option<bool>,
        #[serde(default)] pub python_bin: Option<String>,
        #[serde(default)] pub parent_strategy: Option<String>,
        #[serde(default)] pub lexicase_cases: Vec<String>,
        #[serde(default)] pub pivot_cadence: Option<u64>,
    }
    pub struct RunInitOutput {
        pub run_id: String, pub preset: String, pub sandbox_mode: String, pub num_islands: usize,
        pub feature_dimensions: Vec<String>, pub seed_id: Option<String>,
        pub seed_evaluated: bool, pub summary_uri: String, pub workspace_modified: bool,
    }
    pub struct NextTaskParams {
        #[serde(alias = "session_id")] pub run_id: String,
        #[serde(default)] pub island_id: Option<usize>,
        #[serde(default)] pub include_tpe: bool,
    }
    pub struct NextTaskOutput {
        pub run_id: String, pub iteration: u64, pub island_id: usize, pub variation_op: String,
        pub recommended_tier: String,
        pub search_mode: SearchModeArg,
        pub mode_directive: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub parent: Option<ProgramMeta>,
        pub inspirations: Vec<ProgramMeta>, pub hotspots: Vec<HotspotSummary>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub bottleneck_attribution: Vec<BottleneckSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub compile_tax_pct: Option<f64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub dead_ends: Vec<DeadEndSummary>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub specialist_pairs: Vec<SpecialistPairSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub contrast_pair: Option<ContrastPairSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub mcts_node_id: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub evox_needs_strategy_evolution: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub ada_exploration_intensity: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub tpe_trial_id: Option<u64>,
        pub recent_failures: Vec<FailureSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub tpe_suggestion: Option<TpeSuggestion>,
        #[serde(skip_serializing_if = "Option::is_none")] pub insight_excerpt: Option<String>,
        pub workspace_modified: bool,
    }
    pub struct EvaluateParams {
        #[serde(alias = "session_id")] pub run_id: String,
        pub candidate_paths: Vec<String>,
        #[serde(default)] pub parent_id: Option<String>,
        pub hypothesis: String,
        #[serde(default)] pub tier: Option<TierArg>,
        #[serde(default)] pub island_id: Option<usize>,
        #[serde(default)] pub async_mode: bool,
        #[serde(default)] pub paradigm: Option<String>,
        #[serde(default)] pub search_mode: Option<SearchModeArg>,
        #[serde(default)] pub require_structural_change: Option<bool>,
        #[serde(default, deserialize_with = "deserialize_opt_id")] pub mcts_node_id: Option<String>,
        #[serde(default)] pub thought: Option<String>,
        #[serde(default, deserialize_with = "deserialize_opt_u64")] pub tpe_trial_id: Option<u64>,
    }
    pub struct EvaluateOutput {
        pub run_id: String, pub candidate_id: String, pub status: String, pub accepted: bool, pub is_new_best: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub score: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub delta_vs_parent: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub delta_vs_best: Option<f64>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")] pub metrics: BTreeMap<String, f64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub top_bottlenecks: Vec<BottleneckSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub compile_tax_pct: Option<f64>,
        pub compile_tax_warning: bool,
        pub file_count: usize,
        pub code_kb: f64,
        pub main_kb: f64,
        pub sha256: String, pub added_lines: usize, pub removed_lines: usize,
        #[serde(skip_serializing_if = "Option::is_none")] pub error_excerpt: Option<String>,
        pub diff_uri: String, pub profile_uri: String, pub log_uri: String, pub artifacts_uri: String,
    }
    pub struct EvaluateQueuedOutput { pub run_id: String, pub job_id: String, pub status: String, pub poll_tool: String }
    pub struct EvalPollParams { pub job_id: String, #[serde(default)] pub cancel: bool }
    pub struct EvalPollOutput {
        pub job_id: String, pub status: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub message: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub result: Option<EvaluateOutput>,
        #[serde(skip_serializing_if = "Option::is_none")] pub error_excerpt: Option<String>,
    }
    pub struct RecordInsightParams {
        #[serde(alias = "session_id")] pub run_id: String,
        #[serde(default)] pub summary: Option<String>,
        #[serde(default)] pub recommendations: Vec<String>,
        #[serde(default)] pub avoid_patterns: Vec<String>,
        #[serde(default)] pub promising_patterns: Vec<String>,
        #[serde(default)] pub short_term_notes: Vec<String>,
        #[serde(default)] pub long_term_notes: Vec<String>,
        #[serde(default)] pub paradigm: Option<String>,
        #[serde(default)] pub search_mode: Option<SearchModeArg>,
        #[serde(default)] pub status: Option<ParadigmStatusArg>,
        #[serde(default)] pub hypothesis: Option<String>,
        #[serde(default)] pub candidate_id: Option<String>,
        #[serde(default)] pub baseline_score: Option<f64>,
        #[serde(default)] pub achieved_score: Option<f64>,
        #[serde(default)] pub bottleneck_delta: Option<String>,
        #[serde(default)] pub failure_reason: Option<String>,
        #[serde(default)] pub evidence_summary: Option<String>,
    }
    pub struct RecordInsightOutput {
        pub run_id: String,
        pub insight_recorded: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub paradigm_attempt_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub paradigm_status: Option<ParadigmStatusArg>,
        pub dead_end_count: usize,
        pub summary_uri: String,
    }
    pub struct ProbeParams {
        #[serde(alias = "session_id")] pub run_id: String,
        pub mode: ProbeModeArg,
        #[serde(default)] pub target_path: Option<String>,
        #[serde(default)] pub compare_path: Option<String>,
        #[serde(default)] pub input_path: Option<String>,
        #[serde(default)] pub warmup: Option<usize>,
        #[serde(default)] pub repeats: Option<usize>,
        #[serde(default)] pub null_repeats: Option<usize>,
        #[serde(default)] pub alpha: Option<f64>,
        #[serde(default)] pub timeout_secs: Option<u64>,
        #[serde(default)] pub persist_breakdown: Option<bool>,
        #[serde(default)] pub paradigm: Option<String>,
        #[serde(default)] pub status: Option<ParadigmStatusArg>,
        #[serde(default)] pub hypothesis: Option<String>,
        #[serde(default)] pub evidence_summary: Option<String>,
        #[serde(default)] pub failure_reason: Option<String>,
        #[serde(default)] pub baseline_score: Option<f64>,
        #[serde(default)] pub achieved_score: Option<f64>,
    }
    pub struct DecomposeReportDto {
        pub null_entry_ms: f64,
        pub imports_only_ms: f64,
        pub compile_load_ms: f64,
        pub full_solve_ms: f64,
        pub compile_tax_pct: f64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub notes: Vec<String>,
    }
    pub struct AbBenchStats {
        pub target_mean_ms: f64,
        pub compare_mean_ms: f64,
        pub target_median_ms: f64,
        pub compare_median_ms: f64,
        pub speedup: f64,
        #[serde(skip_serializing_if = "Option::is_none")] pub p_value: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub mann_whitney_p_value: Option<f64>,
        pub significant: bool,
        pub null_entry_ms: f64,
        pub repeats: usize,
        pub target_samples_ms: Vec<f64>,
        pub compare_samples_ms: Vec<f64>,
    }
    pub struct ProbeOutput {
        pub run_id: String,
        pub mode: ProbeModeArg,
        pub archive_modified: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub decompose: Option<DecomposeReportDto>,
        #[serde(skip_serializing_if = "Option::is_none")] pub breakdown_persisted: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")] pub ab_bench: Option<AbBenchStats>,
        #[serde(skip_serializing_if = "Option::is_none")] pub paradigm_attempt_id: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub notes: Vec<String>,
    }
    pub struct TpeSuggestParams {
        #[serde(alias = "session_id")] pub run_id: String,
        #[serde(default)] pub source_path: Option<String>,
        #[serde(default)] pub algorithm: Option<String>,
        #[serde(default)] pub params: Option<Vec<TpeParamInput>>,
    }
    pub struct TpeParamInput {
        pub name: String, pub kind: String,
        #[serde(default)] pub low: Option<f64>,
        #[serde(default)] pub high: Option<f64>,
        #[serde(default)] pub log_scale: bool,
        #[serde(default)] pub choices: Vec<String>,
    }
    pub struct TpeSuggestOutput {
        pub run_id: String, pub trial_id: u64, pub algorithm: String,
        pub params: BTreeMap<String, Value>, pub note: String,
    }
    pub struct StatusParams { #[serde(alias = "session_id")] pub run_id: String }
    pub struct StatusOutput {
        pub session_id: String, pub run_id: String, pub name: String, pub iteration: u64, pub num_programs: usize,
        pub current_island: usize, pub island_generations: Vec<u64>, pub island_sizes: Vec<usize>,
        pub feature_dimensions: Vec<String>, pub accepted_count: u64, pub rejected_count: u64,
        pub stagnation_steps: u64, pub best_score: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub best: Option<ProgramMeta>,
        pub summary_uri: String,
    }
    pub struct SearchArchiveParams {
        #[serde(alias = "session_id")] pub run_id: String,
        #[serde(default)] pub island_id: Option<usize>,
        #[serde(default)] pub status: Option<String>,
        #[serde(default)] pub min_score: Option<f64>,
        #[serde(default)] pub text_contains: Option<String>,
        #[serde(default = "default_page_limit")] pub limit: usize,
        #[serde(default)] pub offset: usize,
    }
    pub struct SearchArchiveOutput {
        pub run_id: String, pub total: usize, pub offset: usize, pub limit: usize,
        pub items: Vec<ProgramMeta>,
        #[serde(skip_serializing_if = "Option::is_none")] pub next_offset: Option<usize>,
    }
    pub struct HandoffBriefOutput { pub run_id: String, pub byte_len: usize, pub brief: String, pub summary_uri: String }

    // --- OpenEvolve-MCP compatibility DTOs ---
    pub struct CompatInitParams {
        pub initial_program_path: String, pub feature_dimensions: Vec<String>,
        #[serde(default)] pub output_dir: Option<String>,
        #[serde(default)] pub config: Option<Value>,
        #[serde(default)] pub config_yaml_path: Option<String>,
        #[serde(default)] pub session_name: Option<String>,
        #[serde(default = "default_python")] pub language: String,
        #[serde(default)] pub seed_metrics: Option<BTreeMap<String, f64>>,
    }
    pub struct CompatInitOutput {
        pub session_id: String, pub name: String, pub iteration: u64,
        pub num_islands: usize, pub feature_dimensions: Vec<String>, pub output_dir: String,
    }
    pub struct CompatProposeParams {
        pub session_id: String,
        #[serde(default)] pub island_idx: Option<usize>,
        #[serde(default = "default_five")] pub num_inspirations: usize,
        #[serde(default = "default_three")] pub num_top_programs: usize,
        #[serde(default)] pub include_rendered_prompt: bool,
    }
    pub struct CompatProgramView {
        pub id: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub code: Option<String>,
        pub code_truncated: bool, pub metrics: BTreeMap<String, f64>, pub generation: u64,
        pub parent_id: Option<String>, pub iteration_found: u64, pub changes_description: String,
        pub language: String, pub source_uri: String,
    }
    pub struct CompatProposeOutput {
        pub session_id: String, pub iteration: u64, pub island_idx: usize, pub current_island_generation: u64,
        pub parent: CompatProgramView, pub inspirations: Vec<CompatProgramView>, pub top_programs: Vec<ProgramMeta>,
        pub current_best: Option<ProgramMeta>, pub feature_dimensions: Vec<String>, pub rendered_prompt: Option<String>,
    }
    pub struct CompatCommitParams {
        pub session_id: String, pub parent_id: String, pub child_code: String,
        pub metrics: BTreeMap<String, Value>,
        #[serde(default)] pub artifacts: Option<BTreeMap<String, String>>,
        #[serde(default)] pub change_description: String,
        #[serde(default)] pub target_island: Option<usize>,
    }
    pub struct CompatCommitOutput {
        pub child_id: String, pub stored: bool, pub is_new_best: bool, pub iteration: u64,
        pub generation: u64, pub island_idx: Option<usize>, pub migrated: bool, pub num_programs: usize,
        pub source_uri: String,
    }
    pub struct CompatApplyDiffParams { pub session_id: String, pub parent_id: String, pub diff_text: String }
    pub struct CompatApplyDiffOutput {
        pub child_code: String, pub truncated: bool, pub num_blocks_parsed: usize,
        pub num_blocks_applied: usize, pub parent_source_uri: String,
    }
    pub struct CompatMigrateParams { pub session_id: String }
    pub struct CompatMigrateOutput {
        pub migrated: bool, pub island_sizes_before: Vec<usize>,
        pub island_sizes_after: Vec<usize>, pub island_generations: Vec<u64>,
    }
    pub struct CompatCheckpointOutput { pub checkpoint_path: String, pub iteration: u64, pub num_programs: usize }
    pub struct CompatResumeParams { pub checkpoint_path: String, #[serde(default)] pub session_name: Option<String> }
    pub struct CompatResumeOutput {
        pub session_id: String, pub name: String, pub iteration: u64, pub num_programs: usize,
        pub num_islands: usize, pub feature_dimensions: Vec<String>, pub output_dir: String,
    }
    pub struct CompatBestParams { pub session_id: String, #[serde(default)] pub metric: Option<String> }
    pub struct CompatBestOutput {
        pub found: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub code: Option<String>,
        #[serde(default)] pub code_truncated: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub metrics: Option<BTreeMap<String, f64>>,
        #[serde(skip_serializing_if = "Option::is_none")] pub generation: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub parent_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub iteration_found: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub changes_description: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub source_uri: Option<String>,
    }
    pub struct CompatInspectProgramParams { pub session_id: String, pub program_id: String }
    pub struct CompatInspectProgramOutput {
        pub program: CompatProgramView, pub artifacts_truncated: bool,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")] pub artifacts: BTreeMap<String, String>,
    }
    #[derive(Default)]
    pub struct EmptyParams {}
    pub struct SessionSummary {
        pub session_id: String, pub name: String, pub iteration: u64, pub num_programs: usize,
        pub num_islands: usize, pub feature_dimensions: Vec<String>, pub output_dir: String,
    }
    pub struct ListSessionsOutput { pub sessions: Vec<SessionSummary> }
    pub struct CompatCloseParams { pub session_id: String, #[serde(default = "default_true")] pub checkpoint: bool }
    pub struct CompatCloseOutput { pub checkpoint_path: Option<String> }
}

pub type HandoffBriefParams = StatusParams;
pub type CompatCheckpointParams = CompatMigrateParams;
