//! Pluggable backend trait decoupling `EvolveMcpServer` from runtime storage.
//!
//! Both production and tests use [`engine::EngineMcpBackend`], backed by
//! `evolve_core::governor::EngineHandle` (`EngineMcpBackend::in_memory()` uses a real tempdir).

pub mod engine;

use std::collections::BTreeMap;

use async_trait::async_trait;
use evolve_core::code::{apply_diff_blocks, extract_diffs};
use evolve_core::model::Program;
use rmcp::ErrorData as McpError;

use crate::types::*;

/// Errors produced by an [`McpBackend`], rendered cleanly as MCP tool errors.
#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("{0}")] InvalidInput(String),
    #[error("{0}")] NotFound(String),
    #[error("{0}")] Core(#[from] evolve_core::EvolveError),
    #[error("{0}")] Internal(String),
}

impl BackendError {
    /// Converts a backend error into a protocol error.
    pub fn into_mcp_error(self) -> McpError {
        match self {
            Self::InvalidInput(msg) => McpError::invalid_params(msg, None),
            Self::NotFound(msg) => McpError::resource_not_found(msg, None),
            Self::Core(err) => McpError::internal_error(err.to_string(), None),
            Self::Internal(msg) => McpError::internal_error(msg, None),
        }
    }
}

/// Async service contract backing all 19 MCP tools and 5 `evolve://` resource templates.
#[async_trait]
pub trait McpBackend: Send + Sync + 'static {
    async fn list_run_ids(&self) -> Vec<String>;
    async fn run_init(&self, params: RunInitParams) -> Result<RunInitOutput, BackendError>;
    async fn next_task(&self, params: NextTaskParams) -> Result<NextTaskOutput, BackendError>;
    async fn evaluate_files(&self, params: EvaluateParams) -> Result<EvaluateOutput, BackendError>;
    async fn tpe_suggest(&self, params: TpeSuggestParams) -> Result<TpeSuggestOutput, BackendError>;
    async fn status(&self, params: StatusParams) -> Result<StatusOutput, BackendError>;
    async fn search_archive(&self, params: SearchArchiveParams) -> Result<SearchArchiveOutput, BackendError>;
    async fn handoff_brief(&self, params: HandoffBriefParams) -> Result<HandoffBriefOutput, BackendError>;
    async fn compat_init(&self, params: CompatInitParams) -> Result<CompatInitOutput, BackendError>;
    async fn compat_propose(&self, params: CompatProposeParams) -> Result<CompatProposeOutput, BackendError>;
    async fn compat_commit(&self, params: CompatCommitParams) -> Result<CompatCommitOutput, BackendError>;
    async fn compat_apply_diff(&self, params: CompatApplyDiffParams) -> Result<CompatApplyDiffOutput, BackendError>;
    async fn compat_migrate(&self, params: CompatMigrateParams) -> Result<CompatMigrateOutput, BackendError>;
    async fn compat_checkpoint(&self, params: CompatCheckpointParams) -> Result<CompatCheckpointOutput, BackendError>;
    async fn compat_resume(&self, params: CompatResumeParams) -> Result<CompatResumeOutput, BackendError>;
    async fn compat_best(&self, params: CompatBestParams) -> Result<CompatBestOutput, BackendError>;
    async fn compat_inspect_program(&self, params: CompatInspectProgramParams) -> Result<CompatInspectProgramOutput, BackendError>;
    async fn compat_list_sessions(&self) -> Result<ListSessionsOutput, BackendError>;
    async fn compat_close(&self, params: CompatCloseParams) -> Result<CompatCloseOutput, BackendError>;
    async fn read_resource(&self, uri: &str) -> Result<(String, String), BackendError>;
}

/// Validates OpenEvolve-style `metrics`: rejects bools, non-numbers, non-finite values, and missing dims.
pub(crate) fn validate_numeric_metrics(raw: &BTreeMap<String, serde_json::Value>, dims: &[String]) -> Result<BTreeMap<String, f64>, BackendError> {
    if let Some(dim) = dims.iter().find(|d| !raw.contains_key(*d)) {
        let got: Vec<&str> = raw.keys().map(String::as_str).collect();
        return Err(BackendError::InvalidInput(format!("Committed metrics are missing required feature dimension {dim:?}; required={dims:?}, got={got:?}")));
    }
    raw.iter().map(|(k, v)| {
        let f = v.as_f64().filter(|n| n.is_finite()).ok_or_else(|| BackendError::InvalidInput(format!("Metric {k:?} must be a finite number, got {v}")))?;
        Ok((k.clone(), f))
    }).collect()
}

/// Computes OpenEvolve-compatible fitness score from numeric metrics (higher is better).
pub(crate) fn fitness_score(metrics: &BTreeMap<String, f64>, dims: &[String]) -> f64 {
    if let Some(&cs) = metrics.get("combined_score") { return if cs.is_nan() { f64::NEG_INFINITY } else { cs }; }
    let mean = |vals: Vec<f64>| (!vals.is_empty()).then(|| vals.iter().sum::<f64>() / vals.len() as f64);
    mean(metrics.iter().filter(|(k, v)| !dims.contains(k) && v.is_finite()).map(|(_, &v)| v).collect())
        .or_else(|| mean(metrics.values().copied().filter(|v| v.is_finite()).collect()))
        .unwrap_or(0.0)
}

/// Formats a language-appropriate section header when concatenating multiple candidate files.
pub(crate) fn file_section_header(language: &str, rel_path: &str) -> String {
    let prefix = match language.to_ascii_lowercase().as_str() {
        "rust" | "rs" | "c" | "cpp" | "cc" | "cxx" | "h" | "hpp" | "cuda" | "cu" | "js" | "javascript" | "ts" | "typescript" | "tsx" | "jsx" | "go" | "java" | "swift" | "zig" | "csharp" | "cs" => "//",
        "sql" | "lua" | "haskell" | "hs" => "--",
        _ => "#",
    };
    format!("{prefix} === {rel_path} ===\n")
}

/// Applies `SEARCH/REPLACE` diff blocks using `evolve-core`'s canonical parser.
pub(crate) fn apply_search_replace_diff(parent_code: &str, diff_text: &str) -> Result<(String, usize, usize), BackendError> {
    let blocks = extract_diffs(diff_text).map_err(|e| BackendError::InvalidInput(format!("failed to parse SEARCH/REPLACE diff: {e}")))?;
    if blocks.is_empty() {
        return Err(BackendError::InvalidInput("No SEARCH/REPLACE blocks parsed from diff_text. Expected <<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE".to_owned()));
    }
    let (child_code, applied) = apply_diff_blocks(parent_code, &blocks);
    if applied == 0 { return Err(BackendError::InvalidInput("None of the SEARCH blocks matched the parent code.".to_owned())); }
    Ok((child_code, blocks.len(), applied))
}

/// Extracts a human-readable change description from a program's metadata or eval trace.
pub(crate) fn changes_description_of(p: &Program) -> &str {
    p.metadata.get("changes_description").and_then(|v| v.as_str())
        .or_else(|| p.eval_report.as_ref().and_then(|r| r.evidence.trace_summary.as_deref()))
        .unwrap_or("")
}

/// Builds a [`CompatProgramView`], truncating oversized code with a `resource_link` URI.
pub(crate) fn compat_program_view(run_id: &str, p: &Program) -> CompatProgramView {
    let (clipped, code_truncated) = truncate_utf8_bytes(&p.code, COMPAT_INLINE_CODE_CAP_BYTES);
    CompatProgramView {
        id: p.id.to_string(), code: Some(clipped), code_truncated, metrics: p.metrics.clone(),
        generation: p.generation, parent_id: p.parent_id.map(|id| id.to_string()),
        iteration_found: p.iteration_found, changes_description: changes_description_of(p).to_owned(),
        language: p.language.clone(), source_uri: format!("evolve://runs/{run_id}/programs/{}/source", p.id),
    }
}
