//! Shared typed tool schemas, Reference-over-Value helpers, and secret guards for `evolve-mcp`.

use std::collections::BTreeMap;
use std::sync::Arc;

use rmcp::model::{ContentBlock, JsonObject, Resource};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const ARTIFACT_SIZE_CAP_BYTES: usize = 32 * 1024;
pub const MAX_ERROR_EXCERPT_CHARS: usize = 800;
pub const MAX_HANDOFF_BRIEF_BYTES: usize = 2048;
pub const COMPAT_INLINE_CODE_CAP_BYTES: usize = 4096;
pub const MAX_RECENT_FAILURES: usize = 5;
pub const MAX_INSPIRATIONS: usize = 2;
pub const MAX_HOTSPOTS: usize = 3;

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

const fn default_page_limit() -> usize { 5 }
const fn default_five() -> usize { 5 }
const fn default_three() -> usize { 3 }
const fn default_true() -> bool { true }
fn default_python() -> String { "python".to_owned() }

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
    pub struct FailureSummary { pub id: String, pub reason: String, pub log_uri: String }
    pub struct TpeSuggestion { pub trial_id: u64, pub params: BTreeMap<String, Value>, pub algorithm: String }

    pub struct RunInitParams {
        pub workspace_dir: String,
        #[serde(default)] pub run_name: Option<String>,
        #[serde(default)] pub preset: Option<String>,
        #[serde(default)] pub initial_program_path: Option<String>,
        #[serde(default)] pub evaluator_path: Option<String>,
        #[serde(default)] pub feature_dimensions: Vec<String>,
        #[serde(default)] pub num_islands: Option<usize>,
        #[serde(default)] pub max_iterations: Option<u64>,
        #[serde(default)] pub seed_metrics: Option<BTreeMap<String, f64>>,
        #[serde(default)] pub language: Option<String>,
    }
    pub struct RunInitOutput {
        pub run_id: String, pub preset: String, pub num_islands: usize, pub feature_dimensions: Vec<String>,
        pub seed_id: Option<String>, pub summary_uri: String, pub workspace_modified: bool,
    }
    pub struct NextTaskParams {
        #[serde(alias = "session_id")] pub run_id: String,
        #[serde(default)] pub island_id: Option<usize>,
        #[serde(default)] pub include_tpe: bool,
    }
    pub struct NextTaskOutput {
        pub run_id: String, pub iteration: u64, pub island_id: usize, pub variation_op: String,
        pub recommended_tier: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub parent: Option<ProgramMeta>,
        pub inspirations: Vec<ProgramMeta>, pub hotspots: Vec<HotspotSummary>, pub recent_failures: Vec<FailureSummary>,
        #[serde(skip_serializing_if = "Option::is_none")] pub tpe_suggestion: Option<TpeSuggestion>,
        #[serde(skip_serializing_if = "Option::is_none")] pub insight_excerpt: Option<String>,
        pub workspace_modified: bool,
    }
    pub struct EvaluateParams {
        #[serde(alias = "session_id")] pub run_id: String,
        pub candidate_paths: Vec<String>,
        #[serde(default)] pub parent_id: Option<String>,
        pub hypothesis: String,
        #[serde(default)] pub tier: Option<String>,
        #[serde(default)] pub island_id: Option<usize>,
        #[serde(default)] pub async_mode: bool,
    }
    pub struct EvaluateOutput {
        pub run_id: String, pub candidate_id: String, pub status: String, pub accepted: bool, pub is_new_best: bool,
        #[serde(skip_serializing_if = "Option::is_none")] pub score: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub delta_vs_parent: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub delta_vs_best: Option<f64>,
        pub sha256: String, pub added_lines: usize, pub removed_lines: usize,
        #[serde(skip_serializing_if = "Option::is_none")] pub error_excerpt: Option<String>,
        pub diff_uri: String, pub profile_uri: String, pub log_uri: String,
    }
    pub struct EvaluateQueuedOutput { pub run_id: String, pub job_id: String, pub status: String, pub poll_tool: String }
    pub struct EvalPollParams { pub job_id: String, #[serde(default)] pub cancel: bool }
    pub struct EvalPollOutput {
        pub job_id: String, pub status: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub message: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub result: Option<EvaluateOutput>,
        #[serde(skip_serializing_if = "Option::is_none")] pub error_excerpt: Option<String>,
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
