//! Shared typed tool schemas, Reference-over-Value helpers, and secret guards for `brachis-mcp`.

use std::collections::BTreeMap;
use std::sync::Arc;

use brachis_core::config::{BaselineMode, Preset, SandboxMode};
use brachis_core::dream::BranchOrigin;
use brachis_core::model::{EvalTier, ParadigmStatus, SearchMode};
use rmcp::model::{ContentBlock, JsonObject, Resource};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

pub use crate::types_adaptive::*;
pub use crate::types_external::*;
pub use crate::types_recovery::*;
pub use crate::types_supernet::*;
pub use crate::types_synthesis::*;

/// Maximum serialized size in bytes accepted for `evolve_commit` artifacts.
pub const ARTIFACT_SIZE_CAP_BYTES: usize = 32 * 1024;
/// Maximum character length for inline error excerpts returned by tools.
pub const MAX_ERROR_EXCERPT_CHARS: usize = 700;
/// Maximum UTF-8 byte length for Fork-and-Flush handoff briefs.
pub const MAX_HANDOFF_BRIEF_BYTES: usize = brachis_core::governor::MAX_HANDOFF_BRIEF_BYTES;
/// Maximum inline source/artifact byte length returned by compatibility tools before truncation.
pub const COMPAT_INLINE_CODE_CAP_BYTES: usize = 4096;
/// Default maximum staged candidate size (256 KiB) for `brachis_run_init`.
pub const DEFAULT_MCP_MAX_CODE_LENGTH: usize = 262_144;
/// Maximum number of recent failure summaries included in `brachis_next_task`.
pub const MAX_RECENT_FAILURES: usize = 5;
/// Maximum number of inspiration metadata entries included in `brachis_next_task`.
pub const MAX_INSPIRATIONS: usize = 2;
/// Maximum number of profiler hotspot summaries surfaced inline.
pub const MAX_HOTSPOTS: usize = 3;
/// Maximum number of Amdahl phase bottlenecks surfaced inline.
pub const MAX_BOTTLENECKS: usize = 3;
/// Maximum number of refuted/abandoned paradigm entries surfaced inline.
pub const MAX_DEAD_ENDS: usize = 5;
/// Maximum number of scalar metrics echoed inline in `EvaluateOutput`.
pub const MAX_EVAL_SCALARS: usize = 8;

const FORBIDDEN_SECRET_KEYS: &[&str] = &[
    "api_key",
    "apikey",
    "access_token",
    "auth_token",
    "authorization",
    "bearer",
    "client_secret",
    "credential",
    "credentials",
    "password",
    "private_key",
    "secret",
    "secret_key",
];

/// Generates an `Arc<JsonObject>` JSON Schema 2020-12 object via `schemars 1.2`.
#[must_use]
pub fn schema_for_object<T: JsonSchema>() -> Arc<JsonObject> {
    match serde_json::to_value(schemars::schema_for!(T)) {
        Ok(Value::Object(map)) => Arc::new(map),
        _ => Arc::new(JsonObject::new()),
    }
}

/// Builds a typed MCP `resource_link` content block referencing an `brachis://` URI.
#[must_use]
pub fn make_resource_link(
    uri: impl Into<String>,
    name: impl Into<String>,
    description: impl Into<String>,
    mime_type: impl Into<String>,
) -> ContentBlock {
    ContentBlock::resource_link(
        Resource::new(uri, name)
            .with_description(description)
            .with_mime_type(mime_type),
    )
}

/// Truncates `text` to at most `max_chars` Unicode scalar values with a concise suffix.
#[must_use]
pub fn compact_excerpt(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let end = text
        .char_indices()
        .nth(max_chars.saturating_sub(14))
        .map_or(text.len(), |(i, _)| i);
    format!("{}...[truncated]", &text[..end])
}

/// Truncates `text` to at most `max_bytes` UTF-8 bytes on a char boundary.
#[must_use]
pub fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let marker = "\n...[truncated]";
    let mut cut = max_bytes.saturating_sub(marker.len()).min(text.len());
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    (format!("{}{marker}", &text[..cut]), true)
}

/// Conservative token estimate (`ceil(bytes / 4)`) used for budget verification.
#[must_use]
pub fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

/// Rejects JSON objects containing credential or API key field names (zero-secret policy).
/// Scans string values for well-known leaked API key / bearer token prefixes.
fn contains_secret_token_literal(text: &str) -> bool {
    const PREFIXES: &[(&str, usize)] = &[
        ("sk-", 20),
        ("ghp_", 20),
        ("gho_", 20),
        ("github_pat_", 24),
        ("AKIA", 20),
        ("AIza", 24),
        ("xoxb-", 20),
    ];
    for &(prefix, min_len) in PREFIXES {
        let mut offset = 0;
        while let Some(rel) = text[offset..].find(prefix) {
            let pos = offset + rel;
            let starts_token = pos == 0 || !text.as_bytes()[pos - 1].is_ascii_alphanumeric();
            if starts_token {
                let token_len = text[pos..]
                    .bytes()
                    .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
                    .count();
                if token_len >= min_len {
                    return true;
                }
            }
            offset = pos + prefix.len();
        }
    }
    false
}

/// Recursively rejects forbidden secret/credential keys and embedded API token literals (S14).
pub fn reject_secret_keys(value: &Value) -> Result<(), String> {
    match value {
        Value::Object(map) => map.iter().try_for_each(|(k, v)| {
            let norm = k.to_ascii_lowercase().replace('-', "_");
            if FORBIDDEN_SECRET_KEYS
                .iter()
                .any(|bad| norm == *bad || norm.ends_with(&format!("_{bad}")))
            {
                return Err(format!(
                    "Refusing credential/secret field {k:?} in MCP parameters (zero-secret policy)"
                ));
            }
            reject_secret_keys(v)
        }),
        Value::Array(items) => items.iter().try_for_each(reject_secret_keys),
        Value::String(s) if contains_secret_token_literal(s) => Err(
            "Refusing embedded API key/token literal in MCP parameters (zero-secret policy)"
                .to_owned(),
        ),
        _ => Ok(()),
    }
}

/// Rejects path traversal segments (`..`), NUL bytes, empty/`.` paths, and absolute paths,
/// returning a normalized workspace-relative path.
pub fn sanitize_relative_path(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().replace('\\', "/");
    if trimmed.is_empty() {
        return Err("path must not be empty".to_owned());
    }
    if trimmed.contains('\0') {
        return Err(format!("NUL byte rejected in path {raw:?}"));
    }
    let mut s = trimmed.as_str();
    while let Some(rest) = s.strip_prefix("./") {
        s = rest;
    }
    let s = s.trim_end_matches('/');
    if s.is_empty() || s == "." {
        return Err(format!("path {raw:?} must reference a workspace file"));
    }
    if s.starts_with('/') {
        return Err(format!(
            "absolute path {raw:?} is not allowed; pass workspace-relative path"
        ));
    }
    if s.split('/').any(|seg| seg == "..") {
        return Err(format!("path traversal '..' rejected in {raw:?}"));
    }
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
        Some(other) => Err(serde::de::Error::custom(format!(
            "expected string or integer id, got {other}"
        ))),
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
        Some(other) => Err(serde::de::Error::custom(format!(
            "expected integer trial id, got {other}"
        ))),
    }
}

const fn default_page_limit() -> usize {
    5
}

/// Strong schema enum covering the 4 orthogonal modes (accepting all 12 legacy preset aliases).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PresetArg {
    #[serde(
        alias = "hybrid",
        alias = "openevolve",
        alias = "open_evolve",
        alias = "shinka",
        alias = "shinkaevolve",
        alias = "shinka_evolve",
        alias = "adaevolve",
        alias = "ada_evolve",
        alias = "evox",
        alias = "evo_x",
        alias = "skyopt",
        alias = "sky_opt"
    )]
    Adaptive,
    #[serde(
        alias = "eoh",
        alias = "eo_h",
        alias = "reevo",
        alias = "re_evo",
        alias = "mcts_ahd",
        alias = "mctsahd"
    )]
    Breakthrough,
    #[serde(
        alias = "autoresearch",
        alias = "auto_research",
        alias = "evolution_kernel",
        alias = "evolutionkernel"
    )]
    MicroKernel,
    #[serde(alias = "gepa")]
    Portfolio,
}

impl PresetArg {
    /// Converts this schema enum into `brachis_core::config::Preset`.
    #[must_use]
    pub const fn into_preset(self) -> Preset {
        match self {
            Self::Adaptive => Preset::Adaptive,
            Self::Breakthrough => Preset::Breakthrough,
            Self::MicroKernel => Preset::MicroKernel,
            Self::Portfolio => Preset::Portfolio,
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
    /// Converts this schema enum into `brachis_core::config::SandboxMode`.
    #[must_use]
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
    /// Maps the MCP tier onto `brachis_core::model::EvalTier` (`medium` executes full stages).
    #[must_use]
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
    /// Converts this schema enum into `brachis_core::model::SearchMode`.
    #[must_use]
    pub const fn into_core(self) -> SearchMode {
        match self {
            Self::Diagnose => SearchMode::Diagnose,
            Self::ArchitecturalPivot => SearchMode::ArchitecturalPivot,
            Self::StructuralRefactor => SearchMode::StructuralRefactor,
            Self::MergeSpecialists => SearchMode::MergeSpecialists,
            Self::LocalTune => SearchMode::LocalTune,
        }
    }

    /// Converts from `brachis_core::model::SearchMode`.
    #[must_use]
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

/// Strong schema enum selecting `brachis_probe` mode.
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
    /// Converts this schema enum into `brachis_core::model::ParadigmStatus`.
    #[must_use]
    pub const fn into_core(self) -> ParadigmStatus {
        match self {
            Self::Proposed => ParadigmStatus::Proposed,
            Self::Won => ParadigmStatus::Won,
            Self::Refuted => ParadigmStatus::Refuted,
            Self::Abandoned => ParadigmStatus::Abandoned,
        }
    }
}

/// Strong schema enum selecting a Dream-RSI branch origin (`new`, `underexplored`, `combination`, `repair`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BranchOriginArg {
    #[default]
    New,
    Underexplored,
    Combination,
    Repair,
}

impl BranchOriginArg {
    /// Converts this schema enum into `brachis_core::dream::BranchOrigin`.
    #[must_use]
    pub const fn into_core(self) -> BranchOrigin {
        match self {
            Self::New => BranchOrigin::New,
            Self::Underexplored => BranchOrigin::Underexplored,
            Self::Combination => BranchOrigin::Combination,
            Self::Repair => BranchOrigin::Repair,
        }
    }

    /// Converts from `brachis_core::dream::BranchOrigin`.
    #[must_use]
    pub const fn from_core(origin: BranchOrigin) -> Self {
        match origin {
            BranchOrigin::New => Self::New,
            BranchOrigin::Underexplored => Self::Underexplored,
            BranchOrigin::Combination => Self::Combination,
            BranchOrigin::Repair => Self::Repair,
        }
    }
}

/// Strong schema enum selecting branch baseline mode (`clean_with_champion_history` vs `ratchet_champion`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BaselineModeArg {
    CleanWithChampionHistory,
    RatchetChampion,
}

impl BaselineModeArg {
    /// Converts this schema enum into `brachis_core::config::BaselineMode`.
    #[must_use]
    pub const fn into_core(self) -> BaselineMode {
        match self {
            Self::CleanWithChampionHistory => BaselineMode::CleanWithChampionHistory,
            Self::RatchetChampion => BaselineMode::RatchetChampion,
        }
    }

    /// Converts from `brachis_core::config::BaselineMode`.
    #[must_use]
    pub const fn from_core(mode: BaselineMode) -> Self {
        match mode {
            BaselineMode::CleanWithChampionHistory => Self::CleanWithChampionHistory,
            BaselineMode::RatchetChampion => Self::RatchetChampion,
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

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

dto! {
    /// Aggregated per-gate diagnostic counters exposed by `brachis_status`.
    #[derive(Default, PartialEq, Eq)]
    pub struct GateCountSummaryDto {
        #[serde(default, skip_serializing_if = "is_zero_u64")] pub hard_rejects: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")] pub defers: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")] pub warnings: u64,
    }
    /// Measured champion runtime speedup relative to the seed baseline.
    pub struct SpeedupVsSeedDto {
        pub speedup: f64,
        pub seed_ms: f64,
        pub best_ms: f64,
    }
    /// Compact stepping-stone parent summary surfaced for recombination and branching.
    pub struct SteppingStoneSummary {
        pub id: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub score: Option<f64>,
        pub generation: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub paradigm: Option<String>,
        pub source_uri: String,
    }
    /// Compact metadata summary for one archived candidate program with `brachis://` source URI.
    pub struct ProgramMeta {
        pub id: String, pub parent_id: Option<String>, pub island_id: usize, pub generation: u64,
        pub score: Option<f64>, pub status: String,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub acceptance_state: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub is_migrant: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub variation_op: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")] pub metrics: BTreeMap<String, f64>,
        pub source_uri: String,
    }
    /// Profiler hotspot entry summarizing CPU time concentrated in a function.
    pub struct HotspotSummary { pub function: String, pub location: String, pub pct_time: f64 }
    /// Amdahl phase bottleneck summary highlighting time share and compile-tax status.
    pub struct BottleneckSummary {
        pub name: String,
        pub ms: f64,
        pub pct: f64,
        pub is_compile_tax: bool,
    }
    /// Refuted or abandoned paradigm summary injected to prevent repeating dead ends.
    pub struct DeadEndSummary {
        pub paradigm: String,
        pub status: String,
        pub reason: String,
    }
    /// Dream-RSI direction recommendation returned inside `brachis_next_task`.
    pub struct DreamCandidateSummary {
        pub id: String,
        pub origin: BranchOriginArg,
        pub priority: f64,
        pub instruction: String,
        pub reason: String,
    }
    /// Disjoint per-task specialist pair eligible for `MergeSpecialists` recombination.
    pub struct SpecialistPairSummary {
        pub primary_id: String,
        pub secondary_id: String,
        pub primary_wins: Vec<String>,
        pub secondary_wins: Vec<String>,
    }
    /// ReEvo better-vs-worse contrast pair referencing full sources via `brachis://` URIs.
    pub struct ContrastPairSummary {
        pub better_id: String,
        pub worse_id: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub score_delta: Option<f64>,
        pub better_source_uri: String,
        pub worse_source_uri: String,
    }
    /// Compact summary of a recent failed or rejected candidate evaluation.
    pub struct FailureSummary {
        pub id: String,
        pub status: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub hypothesis: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub paradigm: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub score_delta: Option<f64>,
        pub error_excerpt: String,
        pub log_uri: String,
    }
    /// Constant-tuner hyperparameter trial suggestion bundled with a task ticket.
    pub struct TpeSuggestion { pub trial_id: u64, pub params: BTreeMap<String, Value>, pub algorithm: String }

    /// Input parameters for `brachis_run_init`.
    #[derive(Default)]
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
        #[serde(default)] pub branch_width: Option<usize>,
        #[serde(default)] pub refine_steps: Option<usize>,
        #[serde(default)] pub baseline_mode: Option<BaselineModeArg>,
        #[serde(default)] pub use_shared_trace_pool: Option<bool>,
        #[serde(default)] pub shared_trace_pool_dir: Option<String>,
        #[serde(default)] pub config_path: Option<String>,
        #[serde(default)] pub if_exists: Option<IfExistsPolicyArg>,
        #[serde(default)] pub paired_interleaved_eval: Option<bool>,
        #[serde(default)] pub paired_abba_repeats: Option<usize>,
        #[serde(default)] pub guard_metrics: BTreeMap<String, f64>,
        #[serde(default)] pub migration_interval: Option<u64>,
        #[serde(default)] pub migration_rate: Option<f64>,
        #[serde(default)] pub population_size: Option<usize>,
        #[serde(default)] pub archive_size: Option<usize>,
        #[serde(default)] pub feature_bins: Option<usize>,
        #[serde(default)] pub cascade_evaluation: Option<bool>,
        #[serde(default)] pub cascade_thresholds: Vec<f64>,
        #[serde(default)] pub timing_repeats: Option<usize>,
        #[serde(default)] pub warmup_runs: Option<usize>,
        #[serde(default)] pub early_stopping_patience: Option<u64>,
        #[serde(default)] pub convergence_threshold: Option<f64>,
        #[serde(default)] pub random_seed: Option<u64>,
        #[serde(default)] pub full_rewrite_probability: Option<f64>,
        #[serde(default)] pub stepping_stone_min_score_ratio: Option<f64>,
        #[serde(default)] pub pareto_rel_margin: Option<f64>,
        #[serde(default)] pub novelty_threshold: Option<f64>,
        #[serde(default)] pub disable_novelty_gate: Option<bool>,
        #[serde(default)] pub compliance_mode: Option<ComplianceModeArg>,
        #[serde(default)] pub max_ast_bloat_ratio: Option<f64>,
        #[serde(default)] pub adaptive_arch_enabled: Option<bool>,
        #[serde(default)] pub saturation_patience: Option<u64>,
        #[serde(default)] pub enforce_change_manifest: Option<bool>,
        #[serde(default)] pub execution_mode: Option<ExecutionModeArg>,
        #[serde(default)] pub external_run_id: Option<String>,
        #[serde(default)] pub competition_id: Option<String>,
        #[serde(default)] pub protocol_hash: Option<String>,
        #[serde(default)] pub protocol_spec: Option<ProtocolContractDto>,
        #[serde(default)] pub max_authorized_trials: Option<u64>,
        #[serde(default)] pub max_authorized_tickets: Option<u64>,
        #[serde(default)] pub request_id: Option<String>,
    }
    /// Output returned by `brachis_run_init` summarizing the initialized run and optional seed.
    pub struct RunInitOutput {
        pub run_id: String, pub preset: String, pub sandbox_mode: String, pub num_islands: usize,
        pub feature_dimensions: Vec<String>, pub seed_id: Option<String>,
        pub seed_evaluated: bool, pub summary_uri: String, pub workspace_modified: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub loaded_config_file: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub collision_action: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub effective_config: Option<EffectiveRunConfigSummary>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub binary_stale_warning: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub execution_mode: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub external_run_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub competition_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub protocol_hash: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub engine_build_id: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub warnings: Vec<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub idempotent_replay: bool,
    }
    /// Input parameters for `brachis_next_task`.
    #[derive(Default)]
    pub struct NextTaskParams {
        #[serde(alias = "session_id")] pub run_id: String,
        #[serde(default)] pub island_id: Option<usize>,
        #[serde(default)] pub include_tpe: bool,
        #[serde(default)] pub request_id: Option<String>,
        #[serde(default)] pub client_id: Option<String>,
        #[serde(default)] pub lease_epoch: Option<u64>,
        #[serde(default)] pub expected_revision: Option<u64>,
        #[serde(default)] pub abandon_ticket_id: Option<String>,
        #[serde(default)] pub abandon_reason: Option<String>,
        #[serde(default)] pub detail: Option<String>,
    }
    /// Compact Reference-over-Value task ticket returned by `brachis_next_task`.
    pub struct NextTaskOutput {
        pub ticket_id: String,
        pub run_id: String, pub iteration: u64, pub island_id: usize,
        #[serde(skip_serializing_if = "Option::is_none")] pub branch_index: Option<usize>,
        pub variation_op: String,
        pub recommended_tier: String,
        pub search_mode: SearchModeArg,
        pub mode_directive: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub parent: Option<ProgramMeta>,
        pub inspirations: Vec<ProgramMeta>, pub hotspots: Vec<HotspotSummary>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub bottleneck_attribution: Vec<BottleneckSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub compile_tax_pct: Option<f64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub dead_ends: Vec<DeadEndSummary>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub dream_candidates: Vec<DreamCandidateSummary>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub specialist_pairs: Vec<SpecialistPairSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub evaluator_contract_digest: Option<EvaluatorDigestSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub top_residual_cluster: Option<ResidualClusterSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub recommended_morphism: Option<MorphismRecommendationSummary>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub sibling_tabu: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub slowest_instances: Vec<SlowInstanceSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub contrast_pair: Option<ContrastPairSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub mcts_node_id: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub evox_needs_strategy_evolution: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub ada_exploration_intensity: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub tpe_trial_id: Option<u64>,
        pub recent_failures: Vec<FailureSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub tpe_suggestion: Option<TpeSuggestion>,
        #[serde(skip_serializing_if = "Option::is_none")] pub insight_excerpt: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub active_regime: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub regime_reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub island_role: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub saturation_advice: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub phase: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub bound_sketch: Option<CompositeSketchDto>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub task_profile: Option<TaskProfileDto>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub gap_ratio_eta: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub active_operator: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub sampled_dag_nodes: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub ebr_energy: Option<f64>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub ebr_converged: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub asg_state: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub asg_minimal: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub recommended_compute_tier: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub bytecode_quotas_active: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub progressive_disclosure_summary: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub primitive_digest: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub pending_confirm_ids: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub recommended_recombination: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub ada_needs_meta_guidance: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub top_cegis_counterexample: Option<CegisCounterexampleDto>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub proxy_mirage_detected: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub proxy_mirage_events: Option<u64>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub idempotent_replay: bool,
        pub workspace_modified: bool,
    }
    /// Input parameters for `brachis_evaluate`.
    #[derive(Default)]
    pub struct EvaluateParams {
        #[serde(alias = "session_id")] pub run_id: String,
        pub candidate_paths: Vec<String>,
        #[serde(default)] pub parent_id: Option<String>,
        #[serde(default)] pub secondary_parent_ids: Vec<String>,
        #[serde(default)] pub ticket_id: Option<String>,
        #[serde(default)] pub branch_index: Option<usize>,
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
        #[serde(default)] pub request_id: Option<String>,
        #[serde(default)] pub expected_revision: Option<u64>,
        #[serde(default)] pub client_id: Option<String>,
        #[serde(default)] pub lease_epoch: Option<u64>,
        #[serde(default)] pub entrypoint_path: Option<String>,
        #[serde(default)] pub external_runtime_dir: Option<String>,
        #[serde(default)] pub require_verified_manifest: bool,
        #[serde(default)] pub is_artifact_retest: bool,
        #[serde(default)] pub change_manifest: Option<ChangeManifestInput>,
        #[serde(default)] pub semantic_delta: Option<SemanticDeltaInput>,
        #[serde(default)] pub executed_operator: Option<String>,
    }
    /// Structured 3-layer acceptance, score, and resource-URI summary returned by `brachis_evaluate`.
    pub struct EvaluateOutput {
        pub run_id: String, pub candidate_id: String, pub status: String, pub accepted: bool, pub is_new_best: bool,
        pub acceptance_state: String,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub valid_measurement: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub stepping_stone: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub champion_promoted: bool,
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
        #[serde(default, skip_serializing_if = "Option::is_none")] pub stepping_stone_reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub promotion_reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub gate_reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub active_regime: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub island_role: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub pes_summary: Option<PesSummaryMcpDto>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub saturation_status: Option<SaturationStatusMcpDto>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub compliance_warnings: Vec<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub bloat_warning: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub source_root: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub requested_tier: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub stage_reached: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub effective_tier: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub stop_reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub source_hash: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub expected_execution_hash: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub actual_execution_hash: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub is_artifact_retest: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub stale_lease_archived: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub idempotent_replay: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub committed_revision: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub resolved_tpe_trial_id: Option<u64>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub tpe_param_rebound: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub attribution: Option<AttributionMcpDto>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub final_sim: Option<FinalSimMcpDto>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub roi_ms_per_usd: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub sequential_e_value: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub runtime_ms: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub abba_pairs: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub timing_evals: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub futility_stop: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub gap_ratio_eta: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub pregate_retries_remaining: Option<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub top_stepping_stones: Vec<SteppingStoneSummary>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub recommended_recombination: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub pregate_warnings: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub gate_diagnostics: Vec<GateDiagnosticDto>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub pending_confirm_ids: Vec<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub proxy_mirage_detected: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub proxy_mirage_events: Option<u64>,
        pub diff_uri: String, pub profile_uri: String, pub log_uri: String, pub artifacts_uri: String,
    }
    /// Immediate receipt returned when `brachis_evaluate` is invoked with `async_mode = true`.
    pub struct EvaluateQueuedOutput { pub run_id: String, pub job_id: String, pub status: String, pub poll_tool: String }
    /// Input parameters for `brachis_eval_poll`.
    pub struct EvalPollParams { pub job_id: String, #[serde(default)] pub cancel: bool }
    /// Status and optional completed result returned by `brachis_eval_poll`.
    pub struct EvalPollOutput {
        pub job_id: String, pub status: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub message: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub result: Option<EvaluateOutput>,
        #[serde(skip_serializing_if = "Option::is_none")] pub error_excerpt: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub attempt_id: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub reconcile_required: bool,
    }
    /// Input parameters for `brachis_record_insight`.
    #[derive(Default)]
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
        #[serde(default)] pub client_id: Option<String>,
        #[serde(default)] pub lease_epoch: Option<u64>,
    }
    /// Output returned by `brachis_record_insight` confirming insight and dead-end persistence.
    pub struct RecordInsightOutput {
        pub run_id: String,
        pub insight_recorded: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub paradigm_attempt_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub paradigm_status: Option<ParadigmStatusArg>,
        pub dead_end_count: usize,
        pub summary_uri: String,
    }
    /// Input parameters for `brachis_probe` (4-phase decompose, A/B timing, or evidence recording).
    pub struct ProbeParams {
        #[serde(alias = "session_id")] pub run_id: String,
        pub mode: ProbeModeArg,
        #[serde(default)] pub target_path: Option<String>,
        #[serde(default)] pub compare_path: Option<String>,
        #[serde(default)] pub target_branch_index: Option<usize>,
        #[serde(default)] pub compare_branch_index: Option<usize>,
        #[serde(default)] pub target_candidate_id: Option<String>,
        #[serde(default)] pub compare_candidate_id: Option<String>,
        #[serde(default)] pub input_path: Option<String>,
        #[serde(default)] pub input_dir: Option<String>,
        #[serde(default)] pub io_protocol: Option<ProbeIoProtocolArg>,
        #[serde(default)] pub env: BTreeMap<String, String>,
        #[serde(default)] pub docker_image: Option<String>,
        #[serde(default)] pub platforms: Vec<String>,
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
        #[serde(default)] pub client_id: Option<String>,
        #[serde(default)] pub lease_epoch: Option<u64>,
    }
    /// Serialized 4-phase Python compile/load-tax decomposition report.
    pub struct DecomposeReportDto {
        pub null_entry_ms: f64,
        pub imports_only_ms: f64,
        pub compile_load_ms: f64,
        pub full_solve_ms: f64,
        pub imports_delta_ms: f64,
        pub compile_delta_ms: f64,
        pub solve_net_ms: f64,
        pub compile_tax_pct: f64,
        pub valid: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub notes: Vec<String>,
    }
    /// Paired A/B CPU timing comparison and Welch/Mann-Whitney significance statistics.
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
        #[serde(default, skip_serializing_if = "Option::is_none")] pub output_parity_ok: Option<bool>,
    }
    /// Output returned by `brachis_probe` without mutating the candidate archive.
    pub struct ProbeOutput {
        pub run_id: String,
        pub mode: ProbeModeArg,
        pub archive_modified: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub decompose: Option<DecomposeReportDto>,
        #[serde(skip_serializing_if = "Option::is_none")] pub breakdown_persisted: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")] pub ab_bench: Option<AbBenchStats>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub platform_results: Vec<PlatformAbResult>,
        #[serde(skip_serializing_if = "Option::is_none")] pub paradigm_attempt_id: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub notes: Vec<String>,
    }
    /// Input parameters for `brachis_tpe_suggest`.
    #[derive(Default)]
    pub struct TpeSuggestParams {
        #[serde(alias = "session_id")] pub run_id: String,
        #[serde(default)] pub source_path: Option<String>,
        #[serde(default)] pub branch_index: Option<usize>,
        #[serde(default)] pub candidate_id: Option<String>,
        #[serde(default)] pub algorithm: Option<String>,
        #[serde(default)] pub params: Option<Vec<TpeParamInput>>,
        #[serde(default)] pub request_id: Option<String>,
        #[serde(default)] pub client_id: Option<String>,
        #[serde(default)] pub lease_epoch: Option<u64>,
        #[serde(default)] pub expected_revision: Option<u64>,
        #[serde(default)] pub protocol_hash: Option<String>,
        #[serde(default)] pub baseline_id: Option<String>,
        #[serde(default)] pub dataset_version: Option<String>,
        #[serde(default)] pub n_startup_trials: Option<usize>,
        #[serde(default)] pub return_patched_source: Option<bool>,
        #[serde(default)] pub apply_to_branch: bool,
    }
    /// Inline hyperparameter dimension specification passed to `brachis_tpe_suggest`.
    pub struct TpeParamInput {
        pub name: String, pub kind: String,
        #[serde(default)] pub low: Option<f64>,
        #[serde(default)] pub high: Option<f64>,
        #[serde(default)] pub log_scale: bool,
        #[serde(default)] pub choices: Vec<String>,
    }
    /// Next hyperparameter trial suggestion returned by `brachis_tpe_suggest`.
    pub struct TpeSuggestOutput {
        pub run_id: String, pub trial_id: u64, pub algorithm: String,
        pub params: BTreeMap<String, Value>, pub note: String,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub requested_algorithm: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub resolved_algorithm: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub sampling_phase: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub valid_observations: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub space_hash: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub skeleton_hash: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub rng_state_digest: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub committed_revision: Option<u64>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub idempotent_replay: bool,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")] pub patched_files: BTreeMap<String, String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub patched_source: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub applied_branch_paths: Vec<String>,
    }
    /// Input parameters for `brachis_status` and `brachis_handoff_brief`.
    pub struct StatusParams { #[serde(alias = "session_id")] pub run_id: String }
    /// Compact progress and island-population status returned by `brachis_status`.
    pub struct StatusOutput {
        pub session_id: String, pub run_id: String, pub name: String, pub iteration: u64, pub num_programs: usize,
        pub current_island: usize, pub island_generations: Vec<u64>, pub island_sizes: Vec<usize>,
        pub feature_dimensions: Vec<String>, pub accepted_count: u64, pub rejected_count: u64,
        pub stagnation_steps: u64, pub best_score: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub best_candidate_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub best: Option<ProgramMeta>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub max_iterations: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub total_evaluations: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub valid_evaluations: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub effective_eval_ratio: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub active_regime: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub regime_reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub saturation_status: Option<SaturationStatusMcpDto>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub gap_ratio_eta: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub total_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub total_cost_usd: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub elapsed_wall_secs: Option<u64>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub halted: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub halt_reason: Option<String>,
        #[serde(default)] pub status: String,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub lifecycle_state: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")] pub gate_attribution_summary: BTreeMap<String, GateCountSummaryDto>,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub speedup_vs_seed: Option<SpeedupVsSeedDto>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")] pub operator_bandit_weights: BTreeMap<String, BTreeMap<String, f64>>,
        #[serde(default, skip_serializing_if = "is_zero_usize")] pub pending_confirm_count: usize,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub pending_confirm_ids: Vec<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub proxy_mirage_detected: bool,
        #[serde(default, skip_serializing_if = "is_zero_u64")] pub proxy_mirage_events: u64,
        #[serde(default, skip_serializing_if = "is_zero_usize")] pub latched_cegis_count: usize,
        pub summary_uri: String,
        #[serde(default, skip_serializing_if = "Option::is_none")] pub binary_stale_warning: Option<String>,
    }
    /// Paginated search filter input for `brachis_search_archive`.
    pub struct SearchArchiveParams {
        #[serde(alias = "session_id")] pub run_id: String,
        #[serde(default)] pub island_id: Option<usize>,
        #[serde(default)] pub status: Option<String>,
        #[serde(default)] pub accepted_only: Option<bool>,
        #[serde(default)] pub min_score: Option<f64>,
        #[serde(default)] pub text_contains: Option<String>,
        #[serde(default = "default_page_limit")] pub limit: usize,
        #[serde(default)] pub offset: usize,
    }
    /// Paginated archive search results returned by `brachis_search_archive`.
    pub struct SearchArchiveOutput {
        pub run_id: String, pub total: usize, pub offset: usize, pub limit: usize,
        pub items: Vec<ProgramMeta>,
        #[serde(skip_serializing_if = "Option::is_none")] pub next_offset: Option<usize>,
    }
    /// Compact markdown resume brief (<=2.5 KB) returned by `brachis_handoff_brief`.
    pub struct HandoffBriefOutput { pub run_id: String, pub byte_len: usize, pub brief: String, pub summary_uri: String }

    // --- Dream-RSI & Multi-Branch Worktree DTOs ---
    /// Input parameters for `brachis_checkout_branch`.
    #[derive(Default)]
    pub struct CheckoutBranchParams {
        #[serde(alias = "session_id")] pub run_id: String,
        pub branch_index: usize,
        #[serde(default)] pub island_id: Option<usize>,
        #[serde(default)] pub origin: BranchOriginArg,
        #[serde(default)] pub direction_id: Option<String>,
        #[serde(default)] pub baseline_mode: Option<BaselineModeArg>,
        #[serde(default)] pub parent_candidate_id: Option<String>,
        #[serde(default)] pub reset_to_base: bool,
        #[serde(default)] pub client_id: Option<String>,
        #[serde(default)] pub lease_epoch: Option<u64>,
    }
    /// Materialized branch worktree path and incubation state returned by `brachis_checkout_branch`.
    pub struct CheckoutBranchOutput {
        pub run_id: String,
        pub branch_index: usize,
        pub island_id: usize,
        pub origin: BranchOriginArg,
        #[serde(skip_serializing_if = "Option::is_none")] pub direction_id: Option<String>,
        pub baseline_mode: BaselineModeArg,
        #[serde(skip_serializing_if = "Option::is_none")] pub base_candidate_id: Option<String>,
        pub worktree_path: String,
        pub refine_step: usize,
        pub max_refine_steps: usize,
        pub status: String,
    }
    /// Candidate strategy policy payload accepted by Dream-RSI replay and promotion tools.
    pub struct DreamPolicyInput {
        pub id: String,
        #[serde(default)] pub name: Option<String>,
        #[serde(default)] pub exploration_coeff: Option<f64>,
        #[serde(default)] pub rhai_script: Option<String>,
        #[serde(default)] pub operator_weights: BTreeMap<String, f64>,
        #[serde(default)] pub parameters: BTreeMap<String, f64>,
    }
    /// Input parameters for `brachis_dream_replay`.
    pub struct DreamReplayParams {
        #[serde(alias = "session_id")] pub run_id: String,
        pub policy: DreamPolicyInput,
        #[serde(default)] pub include_shared_pool: bool,
        #[serde(default)] pub archive_current_trace: bool,
        #[serde(default)] pub client_id: Option<String>,
        #[serde(default)] pub lease_epoch: Option<u64>,
        #[serde(default)] pub request_id: Option<String>,
    }
    /// One point on the offline 5-point `beta` sweep curve returned by `brachis_dream_replay`.
    pub struct DreamBetaPointDto {
        pub beta: f64,
        pub mean_budget: f64,
        pub mean_attainment: f64,
        pub mean_sequential_rounds: f64,
        pub n_reached: usize,
        pub n_traces: usize,
    }
    /// Offline 5-point beta-sweep comparison output returned by `brachis_dream_replay`.
    pub struct DreamReplayOutput {
        pub run_id: String,
        pub candidate_policy_id: String,
        pub incumbent_policy_id: String,
        pub candidate_reward: f64,
        pub incumbent_reward: f64,
        pub reward_delta: f64,
        pub candidate_mean_auc: f64,
        pub candidate_parallel_penalty: f64,
        pub n_traces_scored: usize,
        pub should_promote: bool,
        pub reason: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub beta_curve: Vec<DreamBetaPointDto>,
    }
    /// Input parameters for `brachis_promote_policy`.
    pub struct PromotePolicyParams {
        #[serde(alias = "session_id")] pub run_id: String,
        pub policy: DreamPolicyInput,
        #[serde(default)] pub include_shared_pool: bool,
        #[serde(default)] pub force: bool,
        #[serde(default)] pub client_id: Option<String>,
        #[serde(default)] pub lease_epoch: Option<u64>,
    }
    /// Promotion decision and replay delta returned by `brachis_promote_policy`.
    pub struct PromotePolicyOutput {
        pub run_id: String,
        pub policy_id: String,
        pub promoted: bool,
        pub candidate_reward: f64,
        pub incumbent_reward: f64,
        pub reward_delta: f64,
        pub n_traces_scored: usize,
        pub reason: String,
    }

}

pub type HandoffBriefParams = StatusParams;

impl From<&brachis_core::governor::GateCountSummary> for GateCountSummaryDto {
    fn from(c: &brachis_core::governor::GateCountSummary) -> Self {
        Self {
            hard_rejects: c.hard_rejects,
            defers: c.defers,
            warnings: c.warnings,
        }
    }
}
