//! [`McpBackend`] backed directly by `evolve_core::governor::EngineHandle` (SQLite WAL +
//! JSONL forensic ledger + Git worktree DAG + sandboxed evaluator + profiler + TPE tuner).

mod compat;
mod dream;
mod evaluate;
mod external_ops;
mod init_status;
mod next_task;
mod probe_docker;
mod probe_tpe;
mod recovery_ops;
mod synthesis;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use async_trait::async_trait;
use chrono::Utc;
use evolve_core::config::{EvolutionConfig, SandboxMode};
use evolve_core::governor::{CommitResult, EngineHandle};
use evolve_core::model::*;
use evolve_core::selection::BottleneckItem;
use evolve_core::traits::EvalPipeline;
use serde_json::Value;
use tokio::sync::{Mutex, RwLock};
use uuid::Uuid;

use crate::backend::{BackendError, McpBackend, fitness_score};
use crate::types::*;

struct TempStateGuard(PathBuf);
impl Drop for TempStateGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(
                path = %self.0.display(),
                error = %err,
                "failed removing temp MCP state dir"
            );
        }
    }
}

pub(super) struct ProposalDraft {
    pub(super) parent_id: Option<CandidateId>,
    pub(super) secondary_parent_ids: Vec<CandidateId>,
    pub(super) island: usize,
    pub(super) op: VariationOpKind,
    pub(super) code: String,
    pub(super) desc: String,
    pub(super) candidate_files: BTreeMap<String, String>,
    pub(super) entrypoint_path: Option<String>,
    pub(super) paradigm: Option<String>,
    pub(super) search_mode: Option<SearchMode>,
    pub(super) ticket_id: Option<String>,
    pub(super) branch_index: Option<usize>,
    pub(super) mcts_node_id: Option<usize>,
    pub(super) tpe_trial_id: Option<u64>,
    pub(super) require_structural_change: bool,
    pub(super) thought: Option<String>,
    pub(super) metadata: BTreeMap<String, Value>,
}

pub(super) struct PreEvalCommit {
    pub(super) proposal: Proposal,
    pub(super) status: EvalStatus,
    pub(super) score: Option<f64>,
    pub(super) metrics: BTreeMap<String, f64>,
    pub(super) artifacts: BTreeMap<String, String>,
    pub(super) trace: String,
}

/// Metadata supplied when attaching an existing [`EngineHandle`] to [`EngineMcpBackend`].
#[derive(Debug, Clone)]
pub struct AttachedRunMeta {
    /// Workspace directory containing client-editable candidate files.
    pub workspace_dir: PathBuf,
    /// Directory storing persisted SQLite/ledger/checkpoint artifacts for the run.
    pub output_dir: PathBuf,
    /// MAP-Elites feature dimensions tracked for this run.
    pub feature_dimensions: Vec<String>,
    /// Number of evolutionary islands configured for the run.
    pub num_islands: usize,
    /// Human-readable run or session name.
    pub name: String,
}

#[derive(Clone)]
pub(super) struct ManagedRun {
    pub(super) handle: EngineHandle,
    pub(super) workspace_dir: PathBuf,
    pub(super) output_dir: PathBuf,
    pub(super) feature_dimensions: Vec<String>,
    pub(super) name: String,
    pub(super) sandbox_mode: SandboxMode,
    pub(super) python_bin: String,
    pub(super) timeout_secs: u64,
    pub(super) exclusive_benchmark: bool,
    pub(super) allow_unix_sockets: Vec<PathBuf>,
    pub(super) sandbox_writable_dirs: Vec<PathBuf>,
    pub(super) base_config: EvolutionConfig,
    pub(super) exclusive_eval_lock: Arc<Mutex<()>>,
}

/// Production and test [`McpBackend`] delegating all state, evaluation, and persistence to
/// [`EngineHandle`]. Zero dependency on `evolve-llm`.
#[derive(Clone)]
pub struct EngineMcpBackend {
    pub(super) state_dir: PathBuf,
    _temp_guard: Option<Arc<TempStateGuard>>,
    pub(super) runs: Arc<RwLock<BTreeMap<String, ManagedRun>>>,
    pub(super) closed_runs: Arc<RwLock<BTreeSet<String>>>,
    pub(super) default_evaluator: Option<Arc<dyn EvalPipeline>>,
}

/// Rounds a finite float to `places` decimal places, returning `0.0` for non-finite inputs.
pub(super) fn round_dp(val: f64, places: i32) -> f64 {
    if !val.is_finite() {
        return 0.0;
    }
    let factor = 10_f64.powi(places);
    (val * factor).round() / factor
}

/// Extracts the human-readable reason string from any [`GateDecision`] variant.
pub(super) fn gate_reason(decision: &GateDecision) -> String {
    match decision {
        GateDecision::Accept { reason, .. }
        | GateDecision::Reject { reason, .. }
        | GateDecision::Defer { reason, .. }
        | GateDecision::Rollback { reason, .. } => reason.clone(),
    }
}

/// Converts top Amdahl bottleneck items into compact MCP DTOs capped at `limit`.
pub(super) fn bottleneck_dtos(items: &[BottleneckItem], limit: usize) -> Vec<BottleneckSummary> {
    items
        .iter()
        .take(limit)
        .map(|b| BottleneckSummary {
            name: b.name.clone(),
            ms: round_dp(b.ms, 2),
            pct: round_dp(b.pct, 1),
            is_compile_tax: b.is_compile_tax,
        })
        .collect()
}

/// Reads workspace-relative files from `ws` without modifying any file on disk.
pub(super) fn read_workspace_files(
    ws: &Path,
    paths: &[String],
) -> Result<BTreeMap<String, String>, BackendError> {
    let mut files = BTreeMap::new();
    for rel in paths {
        let full = ws.join(rel);
        let content = fs::read_to_string(&full).map_err(|e| {
            BackendError::InvalidInput(format!("failed to read {}: {e}", full.display()))
        })?;
        files.insert(rel.clone(), content);
    }
    Ok(files)
}

impl EngineMcpBackend {
    /// Creates an engine backend storing SQLite/ledger state under `state_dir`.
    #[must_use]
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        Self {
            state_dir: state_dir.into(),
            _temp_guard: None,
            runs: Arc::new(RwLock::new(BTreeMap::new())),
            closed_runs: Arc::new(RwLock::new(BTreeSet::new())),
            default_evaluator: None,
        }
    }

    /// Creates a real tempdir-backed [`EngineHandle`] backend (auto-cleaned on drop) for tests.
    #[must_use]
    pub fn in_memory() -> Self {
        let dir = std::env::temp_dir().join(format!("evolve-mcp-mem-{}", Uuid::now_v7().simple()));
        if let Err(err) = fs::create_dir_all(&dir) {
            tracing::warn!(
                path = %dir.display(),
                error = %err,
                "failed creating temporary MCP state directory"
            );
        }
        Self {
            state_dir: dir.clone(),
            _temp_guard: Some(Arc::new(TempStateGuard(dir))),
            runs: Arc::new(RwLock::new(BTreeMap::new())),
            closed_runs: Arc::new(RwLock::new(BTreeSet::new())),
            default_evaluator: None,
        }
    }

    /// Injects a default [`EvalPipeline`] attached to every run initialized or resumed here.
    #[must_use]
    pub fn with_evaluator(mut self, evaluator: Arc<dyn EvalPipeline>) -> Self {
        self.default_evaluator = Some(evaluator);
        self
    }

    /// Registers an already-opened [`EngineHandle`] (e.g., shared with `evolve run --with-ui`).
    pub async fn attach_handle(&self, handle: EngineHandle, meta: AttachedRunMeta) {
        let cfg = handle
            .persistence()
            .get_run(handle.run_id().clone())
            .await
            .ok()
            .flatten()
            .map(|r| r.config)
            .unwrap_or_else(|| EvolutionConfig {
                workspace_dir: meta.workspace_dir.clone(),
                state_dir: self.state_dir.clone(),
                ..Default::default()
            });
        self.attach_with_config(handle, meta, cfg, false).await;
    }

    pub(super) async fn attach_with_config(
        &self,
        handle: EngineHandle,
        meta: AttachedRunMeta,
        base_config: EvolutionConfig,
        attach_default_eval: bool,
    ) {
        if attach_default_eval && let Some(ref eval) = self.default_evaluator {
            handle.set_evaluator(Arc::clone(eval)).await;
        }
        let key = handle.run_id().as_str().to_owned();
        let entry = ManagedRun {
            handle,
            workspace_dir: meta.workspace_dir,
            output_dir: meta.output_dir,
            feature_dimensions: meta.feature_dimensions,
            name: meta.name,
            sandbox_mode: base_config.evaluator.sandbox_mode,
            python_bin: base_config
                .evaluator
                .python_bin
                .clone()
                .unwrap_or_else(|| "python3".to_owned()),
            timeout_secs: base_config.evaluator.timeout_secs.max(1),
            exclusive_benchmark: base_config.evaluator.exclusive_benchmark,
            allow_unix_sockets: base_config.evaluator.allow_unix_sockets.clone(),
            sandbox_writable_dirs: base_config.evaluator.sandbox_writable_dirs.clone(),
            base_config,
            exclusive_eval_lock: Arc::new(Mutex::new(())),
        };
        self.closed_runs.write().await.remove(&key);
        self.runs.write().await.insert(key, entry);
    }

    /// Resolves an active run from memory, or transparently auto-resumes it from
    /// `<state_dir>/evolve.db` across MCP server restarts (unless explicitly closed).
    pub(super) async fn get_run(&self, id: &str) -> Result<ManagedRun, BackendError> {
        if let Some(existing) = self.runs.read().await.get(id).cloned() {
            return Ok(existing);
        }
        if self.closed_runs.read().await.contains(id) {
            return Err(BackendError::NotFound(format!(
                "run/session {id:?} was closed"
            )));
        }
        let db_path = self.state_dir.join("evolve.db");
        if db_path.is_file()
            && let Ok(handle) = EngineHandle::open_run(&self.state_dir, RunId(id.to_owned())).await
        {
            let record = handle
                .persistence()
                .get_run(handle.run_id().clone())
                .await
                .ok()
                .flatten();
            let cfg = record
                .as_ref()
                .map(|r| r.config.clone())
                .unwrap_or_else(|| EvolutionConfig {
                    state_dir: self.state_dir.clone(),
                    ..Default::default()
                });
            let name = record
                .as_ref()
                .and_then(|r| r.name.clone())
                .unwrap_or_else(|| id.to_owned());
            let ws = record
                .as_ref()
                .map(|r| PathBuf::from(&r.workspace_dir))
                .unwrap_or_else(|| cfg.workspace_dir.clone());
            let dims = cfg.database.feature_dimensions.clone();
            let num_islands = handle.island_count().await;
            self.attach_with_config(
                handle,
                AttachedRunMeta {
                    workspace_dir: ws,
                    output_dir: self.state_dir.join("runs").join(id),
                    feature_dimensions: dims,
                    num_islands,
                    name,
                },
                cfg,
                true,
            )
            .await;
            if let Some(resumed) = self.runs.read().await.get(id).cloned() {
                return Ok(resumed);
            }
        }
        Err(BackendError::NotFound(format!(
            "run/session {id:?} not found"
        )))
    }

    pub(super) async fn stored_count(handle: &EngineHandle, fallback: u64) -> usize {
        handle
            .persistence()
            .list_candidates(handle.run_id().clone())
            .await
            .map_or(fallback as usize, |r| r.len())
    }

    pub(super) fn reject_ser<T: serde::Serialize>(val: &T) -> Result<(), BackendError> {
        reject_secret_keys(
            &serde_json::to_value(val).map_err(|e| BackendError::InvalidInput(e.to_string()))?,
        )
        .map_err(BackendError::InvalidInput)
    }

    pub(super) fn parse_cid(raw: &str) -> Result<CandidateId, BackendError> {
        raw.parse::<CandidateId>()
            .map_err(|_| BackendError::InvalidInput(format!("invalid candidate UUID {raw:?}")))
    }

    pub(super) fn make_proposal(draft: ProposalDraft) -> Proposal {
        Proposal {
            id: CandidateId::new(),
            parent_id: draft.parent_id,
            secondary_parent_ids: draft.secondary_parent_ids,
            island_id: IslandId::new(draft.island),
            variation_op: draft.op,
            proposed_code: draft.code,
            diff_patch: None,
            rationale: Some(draft.desc),
            thought: draft.thought,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: draft.candidate_files,
            entrypoint_path: draft.entrypoint_path,
            paradigm: draft.paradigm,
            search_mode: draft.search_mode,
            ticket_id: draft.ticket_id,
            branch_index: draft.branch_index,
            mcts_node_id: draft.mcts_node_id,
            tpe_trial_id: draft.tpe_trial_id,
            tokens_used: None,
            require_structural_change: draft.require_structural_change,
            metadata: draft.metadata,
        }
    }

    pub(super) async fn commit_pre_eval(
        handle: &EngineHandle,
        input: PreEvalCommit,
    ) -> Result<CommitResult, BackendError> {
        let pre = EvalReport {
            candidate_id: input.proposal.id,
            status: input.status,
            tier: EvalTier::Full,
            primary_score: input.score,
            measurements: MeasurementTensor {
                scalar_scores: input.metrics,
                artifacts: input.artifacts.clone(),
                ..Default::default()
            },
            evidence: EvalEvidence {
                artifacts: input.artifacts,
                trace_summary: Some(input.trace),
                ..Default::default()
            },
            integrity: Default::default(),
            duration_ms: 0,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        Ok(handle
            .evaluate_and_commit(input.proposal, Some(pre))
            .await?)
    }

    pub(super) fn program_meta(run_id: &str, p: &Program, dims: &[String]) -> ProgramMeta {
        let score = match p.eval_report.as_ref() {
            Some(r) => r.primary_score.or_else(|| {
                (r.status == EvalStatus::Passed && !p.metrics.is_empty())
                    .then(|| fitness_score(&p.metrics, dims))
            }),
            None => (!p.metrics.is_empty()).then(|| fitness_score(&p.metrics, dims)),
        };
        let status = p.eval_report.as_ref().map_or_else(
            || "pending".to_owned(),
            |r| format!("{:?}", r.status).to_ascii_lowercase(),
        );
        ProgramMeta {
            id: p.id.to_string(),
            parent_id: p.parent_id.map(|id| id.to_string()),
            island_id: p.island_id.index(),
            generation: p.generation,
            score,
            status,
            variation_op: p
                .variation_op
                .map(|op| format!("{op:?}").to_ascii_lowercase()),
            metrics: p.metrics.clone(),
            source_uri: format!("evolve://runs/{run_id}/programs/{}/source", p.id),
        }
    }

    pub(super) fn extract_hotspots(program: &Program) -> Vec<HotspotSummary> {
        let Some(rep) = program.eval_report.as_ref() else {
            return Vec::new();
        };
        let hs = rep
            .evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("hotspots"))
            .and_then(|v| serde_json::from_value::<Vec<HotspotSummary>>(v.clone()).ok())
            .or_else(|| {
                let v: Value =
                    serde_json::from_str(rep.evidence.artifacts.get("profiler_hotspots")?).ok()?;
                serde_json::from_value(v.get("hotspots")?.clone()).ok()
            });
        hs.map(|mut v| {
            v.truncate(MAX_HOTSPOTS);
            v
        })
        .unwrap_or_default()
    }
}

#[async_trait]
impl McpBackend for EngineMcpBackend {
    async fn list_run_ids(&self) -> Vec<String> {
        let mut ids: BTreeSet<String> = self.runs.read().await.keys().cloned().collect();
        let closed = self.closed_runs.read().await.clone();
        let db_path = self.state_dir.join("evolve.db");
        if db_path.is_file()
            && let Ok(store) = evolve_core::storage::sqlite::SqliteStore::open_read_only(&db_path)
            && let Ok(rows) = store.list_runs(200)
        {
            for r in rows {
                let rid = r.id.as_str().to_owned();
                if !closed.contains(&rid) {
                    ids.insert(rid);
                }
            }
        }
        ids.into_iter().collect()
    }

    async fn run_init(&self, params: RunInitParams) -> Result<RunInitOutput, BackendError> {
        self.run_init_impl(params).await
    }

    async fn next_task(&self, params: NextTaskParams) -> Result<NextTaskOutput, BackendError> {
        self.next_task_impl(params).await
    }

    async fn evaluate_files(&self, params: EvaluateParams) -> Result<EvaluateOutput, BackendError> {
        self.evaluate_files_cancellable_impl(params, None).await
    }

    async fn evaluate_files_cancellable(
        &self,
        params: EvaluateParams,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<EvaluateOutput, BackendError> {
        self.evaluate_files_cancellable_impl(params, cancel_flag)
            .await
    }

    async fn register_async_job(&self, run_id: &str, job_id: &str) {
        self.register_async_job_impl(run_id, job_id).await;
    }

    async fn poll_persisted_job(
        &self,
        params: EvalPollParams,
    ) -> Result<EvalPollOutput, BackendError> {
        self.poll_persisted_job_impl(params).await
    }

    async fn recovery_state(
        &self,
        params: RecoveryStateParams,
    ) -> Result<RecoveryStateOutput, BackendError> {
        self.recovery_state_impl(params).await
    }

    async fn capabilities(
        &self,
        params: CapabilitiesParams,
    ) -> Result<CapabilitiesOutput, BackendError> {
        self.capabilities_impl(params).await
    }

    async fn freeze_proposal(
        &self,
        params: FreezeProposalParams,
    ) -> Result<FreezeProposalOutput, BackendError> {
        self.freeze_proposal_impl(params).await
    }

    async fn commit_external_result(
        &self,
        params: CommitExternalResultParams,
    ) -> Result<CommitExternalResultOutput, BackendError> {
        self.commit_external_result_impl(params).await
    }

    async fn get_receipt(
        &self,
        params: GetReceiptParams,
    ) -> Result<GetReceiptOutput, BackendError> {
        self.get_receipt_impl(params).await
    }

    async fn events_since(
        &self,
        params: EventsSinceParams,
    ) -> Result<EventsSinceOutput, BackendError> {
        self.events_since_impl(params).await
    }

    async fn review_measurement(
        &self,
        params: ReviewMeasurementParams,
    ) -> Result<ReviewMeasurementOutput, BackendError> {
        self.review_measurement_impl(params).await
    }

    async fn record_usage(
        &self,
        params: RecordUsageParams,
    ) -> Result<RecordUsageOutput, BackendError> {
        self.record_usage_impl(params).await
    }

    async fn record_insight(
        &self,
        params: RecordInsightParams,
    ) -> Result<RecordInsightOutput, BackendError> {
        self.record_insight_impl(params).await
    }

    async fn probe(&self, params: ProbeParams) -> Result<ProbeOutput, BackendError> {
        self.probe_impl(params).await
    }

    async fn tpe_suggest(
        &self,
        params: TpeSuggestParams,
    ) -> Result<TpeSuggestOutput, BackendError> {
        self.tpe_suggest_impl(params).await
    }

    async fn checkout_branch(
        &self,
        params: CheckoutBranchParams,
    ) -> Result<CheckoutBranchOutput, BackendError> {
        self.checkout_branch_impl(params).await
    }

    async fn dream_replay(
        &self,
        params: DreamReplayParams,
    ) -> Result<DreamReplayOutput, BackendError> {
        self.dream_replay_impl(params).await
    }

    async fn promote_policy(
        &self,
        params: PromotePolicyParams,
    ) -> Result<PromotePolicyOutput, BackendError> {
        self.promote_policy_impl(params).await
    }

    async fn portfolio_dispatch(
        &self,
        params: PortfolioDispatchParams,
    ) -> Result<PortfolioDispatchOutput, BackendError> {
        self.portfolio_dispatch_impl(params).await
    }

    async fn adversarial_cegis(
        &self,
        params: AdversarialCegisParams,
    ) -> Result<AdversarialCegisOutput, BackendError> {
        self.adversarial_cegis_impl(params).await
    }

    async fn extract_primitives(
        &self,
        params: ExtractPrimitivesParams,
    ) -> Result<ExtractPrimitivesOutput, BackendError> {
        self.extract_primitives_impl(params).await
    }

    async fn eqsat_optimize(
        &self,
        params: EqSatOptimizeParams,
    ) -> Result<EqSatOptimizeOutput, BackendError> {
        self.eqsat_optimize_impl(params).await
    }

    async fn export_champion(
        &self,
        params: ExportChampionParams,
    ) -> Result<ExportChampionOutput, BackendError> {
        self.export_champion_impl(params).await
    }

    async fn status(&self, params: StatusParams) -> Result<StatusOutput, BackendError> {
        self.status_impl(params).await
    }

    async fn search_archive(
        &self,
        params: SearchArchiveParams,
    ) -> Result<SearchArchiveOutput, BackendError> {
        self.search_archive_impl(params).await
    }

    async fn handoff_brief(
        &self,
        params: HandoffBriefParams,
    ) -> Result<HandoffBriefOutput, BackendError> {
        self.handoff_brief_impl(params).await
    }

    async fn compat_init(
        &self,
        params: CompatInitParams,
    ) -> Result<CompatInitOutput, BackendError> {
        self.compat_init_impl(params).await
    }

    async fn compat_propose(
        &self,
        params: CompatProposeParams,
    ) -> Result<CompatProposeOutput, BackendError> {
        self.compat_propose_impl(params).await
    }

    async fn compat_commit(
        &self,
        params: CompatCommitParams,
    ) -> Result<CompatCommitOutput, BackendError> {
        self.compat_commit_impl(params).await
    }

    async fn compat_apply_diff(
        &self,
        params: CompatApplyDiffParams,
    ) -> Result<CompatApplyDiffOutput, BackendError> {
        self.compat_apply_diff_impl(params).await
    }

    async fn compat_migrate(
        &self,
        params: CompatMigrateParams,
    ) -> Result<CompatMigrateOutput, BackendError> {
        self.compat_migrate_impl(params).await
    }

    async fn compat_checkpoint(
        &self,
        params: CompatCheckpointParams,
    ) -> Result<CompatCheckpointOutput, BackendError> {
        self.compat_checkpoint_impl(params).await
    }

    async fn compat_resume(
        &self,
        params: CompatResumeParams,
    ) -> Result<CompatResumeOutput, BackendError> {
        self.compat_resume_impl(params).await
    }

    async fn compat_best(
        &self,
        params: CompatBestParams,
    ) -> Result<CompatBestOutput, BackendError> {
        self.compat_best_impl(params).await
    }

    async fn compat_inspect_program(
        &self,
        params: CompatInspectProgramParams,
    ) -> Result<CompatInspectProgramOutput, BackendError> {
        self.compat_inspect_program_impl(params).await
    }

    async fn compat_list_sessions(&self) -> Result<ListSessionsOutput, BackendError> {
        self.compat_list_sessions_impl().await
    }

    async fn compat_close(
        &self,
        params: CompatCloseParams,
    ) -> Result<CompatCloseOutput, BackendError> {
        self.compat_close_impl(params).await
    }

    async fn read_resource(&self, uri: &str) -> Result<(String, String), BackendError> {
        self.read_resource_impl(uri).await
    }
}
