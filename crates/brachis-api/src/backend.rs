//! Service backend trait decoupling [`crate::BrachisService`] from runtime storage.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use async_trait::async_trait;
use brachis_core::code::{code_sha256, diff_stats, unified_diff};
use brachis_core::model::Program;

use crate::error::ApiError;
use crate::types::*;

/// Async service contract backing all 6 domain commands and `brachis://` resources.
#[async_trait]
pub trait ServiceBackend: Send + Sync + 'static {
    async fn list_run_ids(&self) -> Vec<String>;
    async fn capabilities(
        &self,
        params: CapabilitiesParams,
    ) -> Result<CapabilitiesOutput, ApiError>;
    async fn freeze_proposal(
        &self,
        params: FreezeProposalParams,
    ) -> Result<FreezeProposalOutput, ApiError>;
    async fn commit_external_result(
        &self,
        params: CommitExternalResultParams,
    ) -> Result<CommitExternalResultOutput, ApiError>;
    async fn get_receipt(&self, params: GetReceiptParams) -> Result<GetReceiptOutput, ApiError>;
    async fn events_since(&self, params: EventsSinceParams) -> Result<EventsSinceOutput, ApiError>;
    async fn run_init(&self, params: RunInitParams) -> Result<RunInitOutput, ApiError>;
    async fn next_task(&self, params: NextTaskParams) -> Result<NextTaskOutput, ApiError>;
    async fn evaluate_files(&self, params: EvaluateParams) -> Result<EvaluateOutput, ApiError>;
    async fn evaluate_files_cancellable(
        &self,
        params: EvaluateParams,
        _cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<EvaluateOutput, ApiError> {
        self.evaluate_files(params).await
    }
    async fn register_async_job(&self, _run_id: &str, _job_id: &str) {}
    async fn poll_persisted_job(&self, params: EvalPollParams) -> Result<EvalPollOutput, ApiError> {
        Err(ApiError::NotFound(format!(
            "unknown job_id or task_id {:?}",
            params.job_id
        )))
    }
    async fn recovery_state(
        &self,
        params: RecoveryStateParams,
    ) -> Result<RecoveryStateOutput, ApiError>;
    async fn review_measurement(
        &self,
        params: ReviewMeasurementParams,
    ) -> Result<ReviewMeasurementOutput, ApiError>;
    async fn record_usage(&self, params: RecordUsageParams) -> Result<RecordUsageOutput, ApiError>;
    async fn record_insight(
        &self,
        params: RecordInsightParams,
    ) -> Result<RecordInsightOutput, ApiError>;
    async fn probe(&self, params: ProbeParams) -> Result<ProbeOutput, ApiError>;
    async fn tpe_suggest(&self, params: TpeSuggestParams) -> Result<TpeSuggestOutput, ApiError>;
    async fn checkout_branch(
        &self,
        params: CheckoutBranchParams,
    ) -> Result<CheckoutBranchOutput, ApiError>;
    async fn dream_replay(&self, params: DreamReplayParams) -> Result<DreamReplayOutput, ApiError>;
    async fn promote_policy(
        &self,
        params: PromotePolicyParams,
    ) -> Result<PromotePolicyOutput, ApiError>;
    async fn portfolio_dispatch(
        &self,
        params: PortfolioDispatchParams,
    ) -> Result<PortfolioDispatchOutput, ApiError>;
    async fn adversarial_cegis(
        &self,
        params: AdversarialCegisParams,
    ) -> Result<AdversarialCegisOutput, ApiError>;
    async fn extract_primitives(
        &self,
        params: ExtractPrimitivesParams,
    ) -> Result<ExtractPrimitivesOutput, ApiError>;
    async fn eqsat_optimize(
        &self,
        params: EqSatOptimizeParams,
    ) -> Result<EqSatOptimizeOutput, ApiError>;
    async fn export_champion(
        &self,
        params: ExportChampionParams,
    ) -> Result<ExportChampionOutput, ApiError>;
    async fn status(&self, params: StatusParams) -> Result<StatusOutput, ApiError>;
    async fn search_archive(
        &self,
        params: SearchArchiveParams,
    ) -> Result<SearchArchiveOutput, ApiError>;
    async fn handoff_brief(
        &self,
        params: HandoffBriefParams,
    ) -> Result<HandoffBriefOutput, ApiError>;
    async fn list_runs(&self) -> Result<ListRunsOutput, ApiError>;
    async fn profile_task(&self, params: ProfileTaskParams) -> Result<ProfileTaskOutput, ApiError>;
    async fn precheck(&self, params: PrecheckParams) -> Result<PrecheckOutput, ApiError>;
    async fn submit_observations(
        &self,
        params: SubmitObservationsParams,
    ) -> Result<SubmitObservationsOutput, ApiError>;
    async fn supernet(&self, params: SupernetToolParams) -> Result<SupernetToolOutput, ApiError>;
    async fn read_resource(&self, uri: &str) -> Result<(String, String), ApiError>;
    async fn snapshot_run(
        &self,
        run_id: &str,
    ) -> Result<crate::projections::SnapshotReceiptDto, ApiError>;
    async fn rollback_run(
        &self,
        run_id: &str,
        snapshot_id: &str,
    ) -> Result<crate::projections::RollbackReceiptDto, ApiError>;
    async fn lineage_diff(
        &self,
        run_id: &str,
        from_id: &str,
        to_id: &str,
    ) -> Result<crate::projections::LineageDiffDto, ApiError>;
    async fn gate_margins(
        &self,
        run_id: &str,
    ) -> Result<crate::projections::GateMarginsDto, ApiError>;
    async fn counterfactual_tci(
        &self,
        run_id: &str,
        candidate_id: &str,
    ) -> Result<crate::projections::CounterfactualTciDto, ApiError>;
    async fn replay_ledger(
        &self,
        run_id: &str,
    ) -> Result<crate::projections::LedgerReplayDto, ApiError>;
    async fn consolidate_dream(
        &self,
        _run_id: &str,
        _force: bool,
    ) -> Result<brachis_core::governor::DreamConsolidationReport, ApiError> {
        Err(ApiError::InvalidInput(
            "consolidate_dream is not supported by this backend".to_owned(),
        ))
    }
    /// Returns the run's configured entrypoint/candidate path (if known) for language inference.
    async fn run_entrypoint_path(&self, _run_id: &str) -> Option<String> {
        None
    }
    fn state_dir(&self) -> &std::path::Path;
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

/// Computes `(unified_diff, added_lines, removed_lines)` per file when `candidate_files` is present.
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
