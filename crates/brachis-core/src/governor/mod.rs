//! Deterministic 8-step evolutionary governor (`Schedule -> Select -> Propose -> PreGate ->
//! Evaluate -> AcceptGate -> Commit -> MetaHooks`) and shared [`EngineHandle`] service API
//! used identically by `brachis-llm`, `brachis-mcp`, `brachis-ui`, and `brachis-cli`.

mod acceptance;
mod acceptance_diagnostics;
#[cfg(test)]
mod acceptance_tests;
pub mod adaptive_arch;
pub mod attribution;
mod branches;
pub mod bytecode_audit;
pub mod cleanroom;
mod commit;
mod commit_post_gates;
mod commit_telemetry;
mod eval_plan;
pub mod external_eval;
pub mod external_freeze;
pub mod gate_diagnostics;
pub mod gate_receipt;
mod handle;
mod handle_queries;
mod handle_tpe;
mod handoff;
pub mod invalidation;
mod pregate;
mod pregate_novelty;
#[cfg(test)]
mod pregate_tests;
mod presets;
mod recovery;
pub mod recovery_machine;
mod schedule;
pub mod search_spine;
pub mod supernet;
mod supernet_ops;
mod synthesis;
pub mod tci_attribution;
pub mod two_stage_promote;
mod types;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use chrono::{DateTime, Utc};

use crate::archive::CompositeArchiveIndex;
use crate::cegis::CounterexampleArchive;
use crate::code::{MergeTracker, NoveltyIndex};
use crate::config::EvolutionConfig;
use crate::dream::DreamEngine;
use crate::error::{BrachisError, Result};
use crate::eval::{CompositeGate, InfoClockEProcess, StatisticalPromoteGate, YardstickRegistry};
use crate::model::{
    CandidateId, GitOid, GlobalProgress, InsightSnapshot, IslandId, ParadigmAttempt, Program,
    RunId, StrategyPolicy, WindowMetrics,
};
use crate::portfolio::HydraPortfolio;
use crate::reformulate::{EvaluatorContractDigest, VerifiedPrimitiveBank};
use crate::selection::{
    AdaEvolveController, ParadigmScheduler, RhaiPolicySandbox, UnifiedParentSelector, WindowMonitor,
};
use crate::storage::actor::PersistenceHandle;
use crate::storage::blobs::sanitize_segment;
use crate::traits::{ArmScheduler, EvalPipeline};
use crate::workspace::GitWorktreeStore;

use self::adaptive_arch::AdaptiveArchController;
use self::types::WindowAccum;

pub use self::adaptive_arch::{
    ArchTransition, IslandRole, PesSummaryDto, ProblemRegime, RegimeSignals, SaturationAdvice,
    SaturationStatus,
};
pub use self::attribution::{
    AttributionOutcome, AttributionVerdict, ChangeManifest, PredictedDirection, VoiStoppingInput,
    compute_roi_ms_per_usd, evaluate_voi_stop, extract_manifest_metric, verify_change_manifest,
};
pub use self::bytecode_audit::{
    BytecodeAuditReport, BytecodePolicy, BytecodeVerdict, FunctionBytecodeStats,
    TieredBytecodePolicy, audit_python_sources, evaluate_bytecode_policy,
    evaluate_bytecode_policy_with_parent,
};
pub use self::cleanroom::{
    CleanroomFunctionQuota, CleanroomSpecArtifact, CleanroomSpecInput, compile_cleanroom_spec,
};
pub use self::commit::SettlementBuilder;
pub use self::commit_telemetry::DreamConsolidationReport;
pub use self::eval_plan::build_default_evaluator;
pub use self::external_eval::{
    CommitExternalResultRequest, ExternalPairedRoundSample, ExternalResultReceipt,
};
pub use self::external_freeze::{FreezeProposalReceipt, FreezeProposalRequest};
pub use self::gate_diagnostics::{
    GATE_COUNTS_STATE_KEY, GateCountSummary, GateDiagnosticEntry, GateSeverity,
    PROXY_MIRAGE_STATE_KEY, PreGateReport, ProxyMirageState, SpeedupVsSeed, accumulate_gate_counts,
    parent_bytecode_cache_len,
};
pub use self::gate_receipt::{
    EVENT_GATE_RECEIPT_RECORDED, GateMarginsSnapshot, GateReceipt, GateReceiptBuildInput,
    MAX_PERSISTED_GATE_RECEIPTS,
};
pub use self::handle::{EngineHandle, NextTaskOptions};
pub use self::handle_tpe::{TpeSuggestOptions, TpeSuggestionDetail};
pub use self::invalidation::{
    MEASUREMENT_TRUST_KEY, MeasurementReviewReceipt, MeasurementReviewRequest,
    MeasurementTrustState, ReviewAction,
};
pub use self::presets::{
    BanditKind, IslandBudgetRecommendation, MIN_ITERATIONS_PER_ISLAND, PresetBytecodeDefaults,
    PresetProfile, PresetRacingDefaults, preset_profile, recommended_islands,
};
pub use self::recovery_machine::{
    ClaimLeaseReceipt, ClaimLeaseRequest, MatchedHistoricalFailure, NextRecoveryAction,
    PrepareAttemptRequest, ReconcileJobOutcome, ReconcileJobRequest, RecordUsageReceipt,
    RecordUsageRequest, RecoveryCursors, RecoveryIdentityGroup, RecoveryInFlightGroup,
    RecoveryJudgmentGroup, RecoveryNextStepGroup, RecoveryResourceGroup, RecoveryStateQuery,
    RecoveryStateSnapshot, RecoveryUnprocessedGroup, SetLifecycleReceipt, SetLifecycleRequest,
};
pub use self::search_spine::{
    ALL_SPINE_ACTIONS, BREAKTHROUGH_OPERATORS, HotspotTarget, SEARCH_SPINE_STATE_KEY, SearchSpine,
    SearchSpineAction, SearchSpineDecision, SearchSpineInput, SearchSpineSummaryDto, SpineArmStats,
    effective_active_islands, extract_hotspot_target,
};
pub use self::supernet::{
    ALGORITHMIC_GAP_THRESHOLD, CompositeSketch, DualEtaMetrics, FirstOrderObservation,
    LOCK_DEFENSE_THRESHOLD, MIN_FIRST_ORDER_OBSERVATIONS, PlanSearchTree,
    ProgressiveDisclosureContext, SemanticDelta, SupernetTier, TaskProfile, TaskProfileInput,
    TaskProfileRefreshInput, TicketPhase, build_progressive_disclosure, build_task_profile,
    build_task_profile_with_aspiration, compute_dual_eta, compute_gap_ratio_eta,
    route_supernet_tier,
};
pub use self::supernet_ops::{PrecheckOutput, ProfileTaskOutput, ProfileTaskRequest};
pub use self::synthesis::{
    ExportChampionOutput, ExportChampionRequest, ExportKind, ExportedFileEntry,
    ExtractPrimitivesBundle, collect_instance_costs, extract_instance_features,
};
pub use self::tci_attribution::{
    DiffHunk, HunkTciAttribution, TciAttributionReport, compute_counterfactual_tci,
    compute_empirical_counterfactual_tci, estimate_source_violation, extract_diff_hunks,
    revert_hunk,
};
pub use self::two_stage_promote::{
    CONFIRM_QUEUE_STATE_KEY, ConfirmCandidateEntry, ConfirmPromotionQueue,
    DEFAULT_CONFIRM_APPROACH_RATIO, DEFAULT_CONFIRM_QUEUE_CAPACITY,
};
pub use self::types::{
    BranchCheckoutRequest, BranchCheckoutResult, CommitResult, FailedAttemptSummary,
    HARD_STOP_FILENAME, HardStopState, IssuedTicket, MAX_HANDOFF_BRIEF_BYTES, TaskTicket,
};

/// Runtime configuration overrides applied when resuming a run.
#[derive(Debug, Clone, Default)]
pub struct ResumeConfigOverrides {
    pub max_iterations: Option<u64>,
    pub target_score: Option<f64>,
    pub early_stopping_patience: Option<u64>,
    pub max_code_length: Option<usize>,
    pub guard_metrics: Option<BTreeMap<String, f64>>,
    pub enforce_change_manifest: Option<bool>,
}

/// Deterministic 8-step evolutionary governor unifying `core-algo` and `core-infra`.
pub struct Governor {
    config: EvolutionConfig,
    run_id: RunId,
    profile: PresetProfile,
    persistence: PersistenceHandle,
    workspace: Option<GitWorktreeStore>,
    archive: CompositeArchiveIndex,
    selector: UnifiedParentSelector,
    scheduler: Box<dyn ArmScheduler<IslandId>>,
    confirm_queue: ConfirmPromotionQueue,
    adaevolve: AdaEvolveController,
    window_monitor: WindowMonitor,
    yardstick: YardstickRegistry,
    novelty_index: NoveltyIndex,
    rhai_sandbox: RhaiPolicySandbox,
    eprocess: Option<InfoClockEProcess>,
    paradigm_scheduler: ParadigmScheduler,
    merge_tracker: MergeTracker,
    dream_engine: DreamEngine,
    portfolio: HydraPortfolio,
    counterexamples: CounterexampleArchive,
    primitive_bank: VerifiedPrimitiveBank,
    adaptive_arch: AdaptiveArchController,
    dns_archive: crate::archive::DominatedNoveltyArchive,
    plan_search: supernet::PlanSearchTree,
    task_profile: Option<supernet::TaskProfile>,
    last_final_sim: Option<crate::eval::final_sim::FinalSimulationReport>,
    true_supernet: crate::supernet::TrueSupernetState,
    search_spine: search_spine::SearchSpine,
    online_fdr: crate::eval::ELondController,
    soft_gate_schedule: crate::eval::EpsilonSchedule,
    last_gate_margins: Vec<crate::eval::SignedMargin>,
    gate_receipts: Vec<gate_receipt::GateReceipt>,
    drift_sr: crate::eval::ShiryaevRobertsDetector,
    drift_cusum: crate::eval::CusumEDetector,
    anchor_ref_ms: Option<f64>,
    anchor_champion_id: Option<CandidateId>,
    ada_paradigm_pool: crate::selection::AdaParadigmPool,
    evaluator_digest: Option<EvaluatorContractDigest>,
    uses_default_evaluator: bool,
    trace_history: Vec<Program>,
    dead_ends: Vec<ParadigmAttempt>,
    recent_failures: Vec<FailedAttemptSummary>,
    active_tickets: BTreeMap<String, IssuedTicket>,
    active_phase_breakdown_ms: BTreeMap<String, f64>,
    active_compile_tax_ms: Option<f64>,
    trust_state: MeasurementTrustState,
    verified_execution_hashes: BTreeMap<String, CandidateId>,
    hard_stops: HardStopState,
    strategy: StrategyPolicy,
    latest_insight: Option<InsightSnapshot>,
    progress: GlobalProgress,
    evaluator: Option<Arc<dyn EvalPipeline>>,
    champion_gate: StatisticalPromoteGate,
    integrity_gate: Option<CompositeGate>,
    null_ablation_max_delta: Option<f64>,
    created_at: DateTime<Utc>,
    git_accepted_oid: Option<GitOid>,
    loaded_db_stamp: (u64, u64, String),
    win: WindowAccum,
}

impl Governor {
    // --- Encapsulated accessors (Rust API Guideline C-STRUCT-PRIVATE) ---

    /// Returns the immutable run configuration.
    #[must_use]
    pub fn config(&self) -> &EvolutionConfig {
        &self.config
    }

    /// Returns the run identifier.
    #[must_use]
    pub fn run_id(&self) -> &RunId {
        &self.run_id
    }

    /// Returns the resolved algorithm preset profile.
    #[must_use]
    pub fn profile(&self) -> &PresetProfile {
        &self.profile
    }

    /// Returns the multi-view archive index.
    #[must_use]
    pub fn archive(&self) -> &CompositeArchiveIndex {
        &self.archive
    }

    /// Mutably borrows the multi-view archive index.
    pub fn archive_mut(&mut self) -> &mut CompositeArchiveIndex {
        &mut self.archive
    }

    /// Returns the active island arm scheduler.
    #[must_use]
    pub fn scheduler(&self) -> &dyn ArmScheduler<IslandId> {
        self.scheduler.as_ref()
    }

    /// Returns effective statistical racing defaults derived from the active preset profile.
    #[must_use]
    pub const fn effective_racing_defaults(&self) -> PresetRacingDefaults {
        self.profile.racing_defaults
    }

    /// Returns the zero-grid Dominated Novelty Search (`DNS`) archive.
    #[must_use]
    pub fn dns_archive(&self) -> &crate::archive::DominatedNoveltyArchive {
        &self.dns_archive
    }

    /// Returns the `PlanSearch` two-level observation tree.
    #[must_use]
    pub fn plan_search(&self) -> &supernet::PlanSearchTree {
        &self.plan_search
    }

    /// Mutably borrows the `PlanSearch` two-level observation tree.
    pub fn plan_search_mut(&mut self) -> &mut supernet::PlanSearchTree {
        &mut self.plan_search
    }

    /// Returns the active [`TaskProfile`], if profiled.
    #[must_use]
    pub fn task_profile(&self) -> Option<&supernet::TaskProfile> {
        self.task_profile.as_ref()
    }

    /// Stores a fresh [`TaskProfile`] and updates adaptive controller context.
    pub fn set_task_profile(&mut self, profile: supernet::TaskProfile) {
        self.task_profile = Some(profile);
    }

    /// Returns the latest Final-regime simulation report, if computed.
    #[must_use]
    pub fn last_final_sim(&self) -> Option<&crate::eval::final_sim::FinalSimulationReport> {
        self.last_final_sim.as_ref()
    }

    /// Returns the unified true supernet state (EBR, ASG automaton, MaAS DAG policy, strategy space).
    #[must_use]
    pub fn true_supernet(&self) -> &crate::supernet::TrueSupernetState {
        &self.true_supernet
    }

    /// Returns the unified 2-tier low-budget [`SearchSpine`] causal router.
    #[must_use]
    pub fn search_spine(&self) -> &search_spine::SearchSpine {
        &self.search_spine
    }

    /// Returns the online FDR (`e-LOND`) controller state.
    #[must_use]
    pub fn online_fdr(&self) -> &crate::eval::ELondController {
        &self.online_fdr
    }

    /// Returns the Takahama-Sakai dynamic `epsilon_t` annealing schedule.
    #[must_use]
    pub fn soft_gate_schedule(&self) -> &crate::eval::EpsilonSchedule {
        &self.soft_gate_schedule
    }

    /// Returns the signed soft-constraint margins from the most recent evaluation.
    #[must_use]
    pub fn last_gate_margins(&self) -> &[crate::eval::SignedMargin] {
        &self.last_gate_margins
    }

    /// Returns the bounded ring of recent immutable [`GateReceipt`] records (oldest first).
    #[must_use]
    pub fn gate_receipts(&self) -> &[gate_receipt::GateReceipt] {
        &self.gate_receipts
    }

    /// Returns the Shiryaev-Roberts baseline drift e-detector.
    #[must_use]
    pub fn drift_sr(&self) -> &crate::eval::ShiryaevRobertsDetector {
        &self.drift_sr
    }

    /// Returns the CUSUM baseline drift e-detector.
    #[must_use]
    pub fn drift_cusum(&self) -> &crate::eval::CusumEDetector {
        &self.drift_cusum
    }

    /// Returns the persisted AdaEvolve paradigm pool.
    #[must_use]
    pub fn ada_paradigm_pool(&self) -> &crate::selection::AdaParadigmPool {
        &self.ada_paradigm_pool
    }

    /// Returns the AdaEvolve adaptive controller.
    #[must_use]
    pub fn adaevolve(&self) -> &AdaEvolveController {
        &self.adaevolve
    }

    /// Mutably borrows the AdaEvolve adaptive controller.
    pub fn adaevolve_mut(&mut self) -> &mut AdaEvolveController {
        &mut self.adaevolve
    }

    /// Returns the circuit-breaker state.
    #[must_use]
    pub fn hard_stops(&self) -> &HardStopState {
        &self.hard_stops
    }

    /// Mutably borrows the circuit-breaker state.
    pub fn hard_stops_mut(&mut self) -> &mut HardStopState {
        &mut self.hard_stops
    }

    /// Returns the information-clock e-process state when enabled.
    #[must_use]
    pub fn eprocess(&self) -> Option<&InfoClockEProcess> {
        self.eprocess.as_ref()
    }

    /// Returns the proxy-vs-full fidelity yardstick registry.
    #[must_use]
    pub fn yardstick(&self) -> &YardstickRegistry {
        &self.yardstick
    }

    /// Returns the configured evaluation pipeline, if any.
    #[must_use]
    pub fn evaluator(&self) -> Option<&Arc<dyn EvalPipeline>> {
        self.evaluator.as_ref()
    }

    /// Returns the Dream-RSI engine (trace pool, branch grid, direction catalog).
    #[must_use]
    pub fn dream_engine(&self) -> &DreamEngine {
        &self.dream_engine
    }

    /// Mutably borrows the Dream-RSI engine.
    pub fn dream_engine_mut(&mut self) -> &mut DreamEngine {
        &mut self.dream_engine
    }

    /// Returns the rolling progress snapshot.
    #[must_use]
    pub fn progress(&self) -> &GlobalProgress {
        &self.progress
    }

    /// Returns the active strategy policy.
    #[must_use]
    pub fn strategy(&self) -> &StrategyPolicy {
        &self.strategy
    }

    /// Returns the unified parent/operator selector.
    #[must_use]
    pub fn selector(&self) -> &UnifiedParentSelector {
        &self.selector
    }

    /// Returns the active paradigm/search-mode scheduler.
    #[must_use]
    pub fn paradigm_scheduler(&self) -> &ParadigmScheduler {
        &self.paradigm_scheduler
    }

    /// Returns the window monitor state.
    #[must_use]
    pub fn window_monitor(&self) -> &WindowMonitor {
        &self.window_monitor
    }

    /// Returns the persistent GEPA merge tracker.
    #[must_use]
    pub fn merge_tracker(&self) -> &MergeTracker {
        &self.merge_tracker
    }

    /// Returns the adaptive problem-regime architecture controller.
    #[must_use]
    pub fn adaptive_arch(&self) -> &AdaptiveArchController {
        &self.adaptive_arch
    }

    /// Returns the filesystem run directory under `state_dir`.
    #[must_use]
    pub fn run_dir(&self) -> PathBuf {
        self.config
            .state_dir
            .join("runs")
            .join(sanitize_segment(self.run_id.as_str()))
    }

    /// Returns `true` when the sliding window monitor signals stagnation for EvoX meta-evolution.
    #[must_use]
    pub fn needs_strategy_evolution(&self) -> bool {
        self.window_monitor.is_stagnating()
    }

    /// Returns `true` when AdaEvolve Level 3 signals that paradigm-level meta-guidance is needed.
    #[must_use]
    pub fn needs_ada_meta_guidance(&self) -> bool {
        self.profile.enable_adaevolve && self.adaevolve.needs_meta_guidance()
    }

    /// Summarizes the current rolling evaluation window for EvoX policy evolution.
    #[must_use]
    pub fn current_window_metrics(&self) -> WindowMetrics {
        WindowMetrics {
            window_start: self.win.start_iter,
            window_end: self.progress.iteration,
            evaluations: self.win.evals,
            accepted: self.win.accepted,
            rejected: self.win.rejected,
            best_score: self.progress.best_score,
            score_delta: self.window_monitor.delta(),
            mean_reward: if self.win.evals > 0 {
                self.win.reward_sum / self.win.evals as f64
            } else {
                0.0
            },
            cost_usd: self.win.cost_usd,
            diversity: Some(self.window_monitor.window_fitness()),
        }
    }

    /// Raises `max_iterations` for resumed runs and clears a `max_iterations reached` hard-stop
    /// when additional budget is now available (preserving non-iteration safety halts).
    pub fn extend_max_iterations(&mut self, new_max_iterations: u64) -> Result<bool> {
        if new_max_iterations <= self.config.max_iterations {
            return Ok(false);
        }
        self.config.max_iterations = new_max_iterations;
        self.progress.max_iterations = new_max_iterations;
        if self.hard_stops.halted
            && self.hard_stops.iterations < new_max_iterations
            && self
                .hard_stops
                .halt_reason
                .as_deref()
                .is_some_and(|r| r.starts_with("max_iterations reached"))
        {
            self.hard_stops.halted = false;
            self.hard_stops.halt_reason = None;
            self.hard_stops.save(&self.run_dir())?;
        }
        Ok(true)
    }

    /// Validates and applies runtime resume overrides, returning `true` if any setting changed.
    pub fn apply_resume_overrides(&mut self, overrides: &ResumeConfigOverrides) -> Result<bool> {
        if let Some(target) = overrides.target_score
            && !target.is_finite()
        {
            return Err(BrachisError::Validation(
                "target_score must be finite".to_owned(),
            ));
        }
        if let Some(ref metrics) = overrides.guard_metrics {
            for (metric, &tol) in metrics {
                if !tol.is_finite() || tol < 0.0 {
                    return Err(BrachisError::Validation(format!(
                        "evaluator.guard_metrics[{metric}] must be finite and non-negative"
                    )));
                }
            }
        }
        let mut changed = false;
        if let Some(max_iter) = overrides.max_iterations
            && max_iter > self.config.max_iterations
        {
            changed |= self.extend_max_iterations(max_iter)?;
        }
        if let Some(target) = overrides.target_score
            && self.config.target_score != Some(target)
        {
            self.config.target_score = Some(target);
            changed = true;
        }
        if let Some(patience) = overrides.early_stopping_patience
            && self.config.early_stopping_patience != Some(patience)
        {
            self.config.early_stopping_patience = Some(patience);
            changed = true;
        }
        if let Some(limit) = overrides.max_code_length
            && self.config.prompt.max_code_length != limit
        {
            self.config.prompt.max_code_length = limit;
            changed = true;
        }
        if let Some(ref metrics) = overrides.guard_metrics
            && self.config.evaluator.guard_metrics != *metrics
        {
            self.config.evaluator.guard_metrics = metrics.clone();
            changed = true;
        }
        if let Some(enforce) = overrides.enforce_change_manifest
            && self.config.metrology.enforce_change_manifest != enforce
        {
            self.config.metrology.enforce_change_manifest = enforce;
            changed = true;
        }
        Ok(changed)
    }

    /// Resolves `runs.status` preserving paused, completed, cancelled, or halted states unless
    /// `self.hard_stops.halted` is active (which always yields `"halted"`).
    pub(super) async fn effective_run_status(&self) -> &'static str {
        if self.hard_stops.halted {
            return "halted";
        }
        let rid = self.run_id.clone();
        let (existing_status, lifecycle) = self
            .persistence
            .query_store(move |store, _| {
                let st = store.get_run(&rid)?.map(|r| r.status);
                let lc = crate::storage::sqlite_ledger::get_run_control(store.connection(), &rid)?
                    .map(|c| c.lifecycle_state);
                Ok((st, lc))
            })
            .await
            .unwrap_or_else(|err| {
                tracing::warn!(error = %err, "failed reading run status for preservation");
                (None, None)
            });
        match existing_status.as_deref() {
            Some("completed") => "completed",
            Some("paused") => "paused",
            Some("cancelled") => "cancelled",
            Some("halted") => "halted",
            _ => match lifecycle {
                Some(crate::storage::sqlite_ledger::RunLifecycleState::Completed) => "completed",
                Some(
                    crate::storage::sqlite_ledger::RunLifecycleState::Paused
                    | crate::storage::sqlite_ledger::RunLifecycleState::Draining,
                ) => "paused",
                Some(crate::storage::sqlite_ledger::RunLifecycleState::Cancelled) => "cancelled",
                _ => "running",
            },
        }
    }

    /// Updates MCTS-AHD `ThoughtAlign` rationale on the node owning `candidate_id`.
    pub fn update_mcts_thought(&mut self, candidate_id: CandidateId, thought: &str) -> bool {
        self.selector.update_mcts_thought(candidate_id, thought)
    }

    /// Returns `true` when the run circuit-breaker is currently halted.
    #[must_use]
    pub const fn is_halted(&self) -> bool {
        self.hard_stops.halted
    }

    /// Validates all configured hard stops (halted flag, iteration, cost, and token caps).
    pub fn precheck_hard_stops(&self) -> Result<()> {
        self.hard_stops
            .precheck_with_tokens(
                self.config.max_iterations,
                None,
                self.config.max_cost_usd,
                self.config.max_total_tokens,
            )
            .map_err(BrachisError::InvalidState)
    }

    /// Returns persisted cumulative `(tokens, cost_usd)` across circuit-breaker and all evaluated attempts.
    #[must_use]
    pub fn persisted_budget_usage(&self) -> (u64, f64) {
        let candidate_tokens = self
            .trace_history
            .iter()
            .filter_map(Program::effective_tokens_used)
            .fold(0u64, u64::saturating_add);
        let tokens = self.hard_stops.total_tokens.max(candidate_tokens);
        let cost_usd = self.progress.total_cost_usd.max(self.hard_stops.total_usd);
        (tokens, cost_usd)
    }

    /// Returns persisted run-level `(max_total_tokens, max_cost_usd)` hard limits.
    #[must_use]
    pub const fn persisted_budget_limits(&self) -> (Option<u64>, Option<f64>) {
        (self.config.max_total_tokens, self.config.max_cost_usd)
    }
}
