//! Pluggable backend trait decoupling `EvolveMcpServer` from runtime storage.
//!
//! Both production and tests use [`engine::EngineMcpBackend`], backed by
//! `evolve_core::governor::EngineHandle` (`EngineMcpBackend::in_memory()` uses a real tempdir).

pub mod engine;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use async_trait::async_trait;
use evolve_core::code::{apply_diff_blocks, code_sha256, diff_stats, extract_diffs, unified_diff};
use evolve_core::model::Program;
use rmcp::ErrorData as McpError;

use crate::types::*;

/// Errors produced by an [`McpBackend`], rendered cleanly as MCP tool errors.
#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("{0}")]
    InvalidInput(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Core(#[from] evolve_core::EvolveError),
    #[error("{0}")]
    Internal(String),
}

impl BackendError {
    /// Converts a backend error into a protocol error.
    #[must_use]
    pub fn into_mcp_error(self) -> McpError {
        match self {
            Self::InvalidInput(msg) => McpError::invalid_params(msg, None),
            Self::NotFound(msg) => McpError::resource_not_found(msg, None),
            Self::Core(err) => McpError::internal_error(err.to_string(), None),
            Self::Internal(msg) => McpError::internal_error(msg, None),
        }
    }
}

/// Async service contract backing all 37 MCP tools and 7 `evolve://` resource templates.
#[async_trait]
pub trait McpBackend: Send + Sync + 'static {
    async fn list_run_ids(&self) -> Vec<String>;
    async fn capabilities(
        &self,
        params: CapabilitiesParams,
    ) -> Result<CapabilitiesOutput, BackendError>;
    async fn freeze_proposal(
        &self,
        params: FreezeProposalParams,
    ) -> Result<FreezeProposalOutput, BackendError>;
    async fn commit_external_result(
        &self,
        params: CommitExternalResultParams,
    ) -> Result<CommitExternalResultOutput, BackendError>;
    async fn get_receipt(&self, params: GetReceiptParams)
    -> Result<GetReceiptOutput, BackendError>;
    async fn events_since(
        &self,
        params: EventsSinceParams,
    ) -> Result<EventsSinceOutput, BackendError>;
    async fn run_init(&self, params: RunInitParams) -> Result<RunInitOutput, BackendError>;
    async fn next_task(&self, params: NextTaskParams) -> Result<NextTaskOutput, BackendError>;
    async fn evaluate_files(&self, params: EvaluateParams) -> Result<EvaluateOutput, BackendError>;
    async fn evaluate_files_cancellable(
        &self,
        params: EvaluateParams,
        _cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<EvaluateOutput, BackendError> {
        self.evaluate_files(params).await
    }
    async fn register_async_job(&self, _run_id: &str, _job_id: &str) {}
    async fn poll_persisted_job(
        &self,
        params: EvalPollParams,
    ) -> Result<EvalPollOutput, BackendError> {
        Err(BackendError::NotFound(format!(
            "unknown job_id or task_id {:?}",
            params.job_id
        )))
    }
    async fn recovery_state(
        &self,
        params: RecoveryStateParams,
    ) -> Result<RecoveryStateOutput, BackendError>;
    async fn review_measurement(
        &self,
        params: ReviewMeasurementParams,
    ) -> Result<ReviewMeasurementOutput, BackendError>;
    async fn record_usage(
        &self,
        params: RecordUsageParams,
    ) -> Result<RecordUsageOutput, BackendError>;
    async fn record_insight(
        &self,
        params: RecordInsightParams,
    ) -> Result<RecordInsightOutput, BackendError>;
    async fn probe(&self, params: ProbeParams) -> Result<ProbeOutput, BackendError>;
    async fn tpe_suggest(&self, params: TpeSuggestParams)
    -> Result<TpeSuggestOutput, BackendError>;
    async fn checkout_branch(
        &self,
        params: CheckoutBranchParams,
    ) -> Result<CheckoutBranchOutput, BackendError>;
    async fn dream_replay(
        &self,
        params: DreamReplayParams,
    ) -> Result<DreamReplayOutput, BackendError>;
    async fn promote_policy(
        &self,
        params: PromotePolicyParams,
    ) -> Result<PromotePolicyOutput, BackendError>;
    async fn portfolio_dispatch(
        &self,
        params: PortfolioDispatchParams,
    ) -> Result<PortfolioDispatchOutput, BackendError>;
    async fn adversarial_cegis(
        &self,
        params: AdversarialCegisParams,
    ) -> Result<AdversarialCegisOutput, BackendError>;
    async fn extract_primitives(
        &self,
        params: ExtractPrimitivesParams,
    ) -> Result<ExtractPrimitivesOutput, BackendError>;
    async fn eqsat_optimize(
        &self,
        params: EqSatOptimizeParams,
    ) -> Result<EqSatOptimizeOutput, BackendError>;
    async fn export_champion(
        &self,
        params: ExportChampionParams,
    ) -> Result<ExportChampionOutput, BackendError>;
    async fn status(&self, params: StatusParams) -> Result<StatusOutput, BackendError>;
    async fn search_archive(
        &self,
        params: SearchArchiveParams,
    ) -> Result<SearchArchiveOutput, BackendError>;
    async fn handoff_brief(
        &self,
        params: HandoffBriefParams,
    ) -> Result<HandoffBriefOutput, BackendError>;
    async fn compat_init(&self, params: CompatInitParams)
    -> Result<CompatInitOutput, BackendError>;
    async fn compat_propose(
        &self,
        params: CompatProposeParams,
    ) -> Result<CompatProposeOutput, BackendError>;
    async fn compat_commit(
        &self,
        params: CompatCommitParams,
    ) -> Result<CompatCommitOutput, BackendError>;
    async fn compat_apply_diff(
        &self,
        params: CompatApplyDiffParams,
    ) -> Result<CompatApplyDiffOutput, BackendError>;
    async fn compat_migrate(
        &self,
        params: CompatMigrateParams,
    ) -> Result<CompatMigrateOutput, BackendError>;
    async fn compat_checkpoint(
        &self,
        params: CompatCheckpointParams,
    ) -> Result<CompatCheckpointOutput, BackendError>;
    async fn compat_resume(
        &self,
        params: CompatResumeParams,
    ) -> Result<CompatResumeOutput, BackendError>;
    async fn compat_best(&self, params: CompatBestParams)
    -> Result<CompatBestOutput, BackendError>;
    async fn compat_inspect_program(
        &self,
        params: CompatInspectProgramParams,
    ) -> Result<CompatInspectProgramOutput, BackendError>;
    async fn compat_list_sessions(&self) -> Result<ListSessionsOutput, BackendError>;
    async fn compat_close(
        &self,
        params: CompatCloseParams,
    ) -> Result<CompatCloseOutput, BackendError>;
    async fn read_resource(&self, uri: &str) -> Result<(String, String), BackendError>;
}

/// Returns `true` for built-in MAP-Elites feature dimensions computed without evaluator metrics.
pub(crate) fn is_builtin_feature_dim(dim: &str) -> bool {
    matches!(
        dim,
        "complexity" | "code_bytes" | "code_kb" | "main_kb" | "file_count" | "diversity" | "score"
    )
}

/// Computes a canonical SHA-256 over a single file's bytes or a length-prefixed sorted multi-file manifest.
pub(crate) fn canonical_files_sha256(
    candidate_files: &BTreeMap<String, String>,
    fallback_code: &str,
) -> String {
    if candidate_files.is_empty() {
        return code_sha256(fallback_code);
    }
    if candidate_files.len() == 1
        && let Some(only) = candidate_files.values().next()
    {
        return code_sha256(only);
    }
    let mut manifest = String::new();
    for (rel, content) in candidate_files {
        manifest.push_str(rel);
        manifest.push('\0');
        manifest.push_str(&content.len().to_string());
        manifest.push('\0');
        manifest.push_str(content);
        manifest.push('\n');
    }
    code_sha256(&manifest)
}

/// Computes `(unified_diff, added_lines, removed_lines)` per file when `candidate_files` is present,
/// falling back to single-file diff when neither side has multi-file entries or when diffing a
/// single-file candidate against a parent stored only in `Program::code`.
pub(crate) fn compute_multifile_diff(
    parent: Option<&Program>,
    child_files: &BTreeMap<String, String>,
    child_code: &str,
) -> (String, usize, usize) {
    let parent_files = parent.map(|p| &p.candidate_files);
    let parent_has_files = parent_files.is_some_and(|m| !m.is_empty());
    let child_has_files = !child_files.is_empty();
    if (!child_has_files && !parent_has_files) || (!parent_has_files && child_files.len() == 1) {
        let old = parent.map_or("", |p| p.code.as_str());
        let label = child_files
            .keys()
            .next()
            .map(String::as_str)
            .unwrap_or("program");
        let (added, removed) = diff_stats(old, child_code);
        return (
            unified_diff(
                old,
                child_code,
                &format!("a/{label}"),
                &format!("b/{label}"),
            ),
            added,
            removed,
        );
    }

    let mut keys = BTreeSet::new();
    if let Some(pm) = parent_files {
        keys.extend(pm.keys().cloned());
    }
    keys.extend(child_files.keys().cloned());

    let mut full_diff = String::new();
    let (mut added_total, mut removed_total) = (0usize, 0usize);
    for rel in keys {
        let old = parent_files
            .and_then(|pm| pm.get(&rel))
            .map(String::as_str)
            .or_else(|| {
                let p = parent?;
                if p.candidate_files.is_empty()
                    && p.entrypoint_path.as_deref() == Some(rel.as_str())
                {
                    Some(p.code.as_str())
                } else {
                    None
                }
            })
            .unwrap_or("");
        let new = child_files.get(&rel).map_or("", String::as_str);
        if old == new {
            continue;
        }
        let (add, rem) = diff_stats(old, new);
        added_total += add;
        removed_total += rem;
        full_diff.push_str(&unified_diff(
            old,
            new,
            &format!("a/{rel}"),
            &format!("b/{rel}"),
        ));
    }
    (full_diff, added_total, removed_total)
}

/// Validates OpenEvolve-style `metrics`: rejects bools, non-numbers, non-finite values, and missing dims.
pub(crate) fn validate_numeric_metrics(
    raw: &BTreeMap<String, serde_json::Value>,
    dims: &[String],
) -> Result<BTreeMap<String, f64>, BackendError> {
    if let Some(dim) = dims.iter().find(|d| !raw.contains_key(*d)) {
        let got: Vec<&str> = raw.keys().map(String::as_str).collect();
        return Err(BackendError::InvalidInput(format!(
            "Committed metrics are missing required feature dimension {dim:?}; required={dims:?}, got={got:?}"
        )));
    }
    raw.iter()
        .map(|(k, v)| {
            let f = v.as_f64().filter(|n| n.is_finite()).ok_or_else(|| {
                BackendError::InvalidInput(format!("Metric {k:?} must be a finite number, got {v}"))
            })?;
            Ok((k.clone(), f))
        })
        .collect()
}

/// Computes OpenEvolve-compatible fitness score from numeric metrics (higher is better).
pub(crate) fn fitness_score(metrics: &BTreeMap<String, f64>, dims: &[String]) -> f64 {
    if let Some(&cs) = metrics.get("combined_score") {
        return if cs.is_nan() { f64::NEG_INFINITY } else { cs };
    }
    let mean =
        |vals: Vec<f64>| (!vals.is_empty()).then(|| vals.iter().sum::<f64>() / vals.len() as f64);
    mean(
        metrics
            .iter()
            .filter(|(k, v)| !dims.contains(k) && v.is_finite())
            .map(|(_, &v)| v)
            .collect(),
    )
    .or_else(|| {
        mean(
            metrics
                .values()
                .copied()
                .filter(|v| v.is_finite())
                .collect(),
        )
    })
    .unwrap_or(0.0)
}

/// Applies `SEARCH/REPLACE` diff blocks using `evolve-core`'s canonical parser.
pub(crate) fn apply_search_replace_diff(
    parent_code: &str,
    diff_text: &str,
) -> Result<(String, usize, usize), BackendError> {
    let blocks = extract_diffs(diff_text).map_err(|e| {
        BackendError::InvalidInput(format!("failed to parse SEARCH/REPLACE diff: {e}"))
    })?;
    if blocks.is_empty() {
        return Err(BackendError::InvalidInput("No SEARCH/REPLACE blocks parsed from diff_text. Expected <<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE".to_owned()));
    }
    let (child_code, applied) = apply_diff_blocks(parent_code, &blocks);
    if applied == 0 {
        return Err(BackendError::InvalidInput(
            "None of the SEARCH blocks matched the parent code.".to_owned(),
        ));
    }
    Ok((child_code, blocks.len(), applied))
}

/// Extracts a human-readable change description from a program's typed field, metadata, or eval trace.
pub(crate) fn changes_description_of(p: &Program) -> &str {
    p.effective_changes_description()
        .or_else(|| {
            p.eval_report
                .as_ref()
                .and_then(|r| r.evidence.trace_summary.as_deref())
        })
        .unwrap_or("")
}

/// Builds a [`CompatProgramView`], truncating oversized code with a `resource_link` URI.
pub(crate) fn compat_program_view(run_id: &str, p: &Program) -> CompatProgramView {
    let (clipped, code_truncated) = truncate_utf8_bytes(&p.code, COMPAT_INLINE_CODE_CAP_BYTES);
    CompatProgramView {
        id: p.id.to_string(),
        code: Some(clipped),
        code_truncated,
        metrics: p.metrics.clone(),
        generation: p.generation,
        parent_id: p.parent_id.map(|id| id.to_string()),
        iteration_found: p.iteration_found,
        changes_description: changes_description_of(p).to_owned(),
        language: p.language.clone(),
        source_uri: format!("evolve://runs/{run_id}/programs/{}/source", p.id),
    }
}
