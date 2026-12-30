//! Thread-safe, cloneable [`EngineHandle`] facade shared identically by `evolve-llm`,
//! `evolve-mcp`, `evolve-ui`, and `evolve-cli`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use chrono::Utc;
use tokio::sync::{Mutex, broadcast};

use crate::config::EvolutionConfig;
use crate::dream::{BranchGridState, DirectionCatalog, DreamReplayComparison, TraceWorld};
use crate::error::{EvolveError, Result};
use crate::model::{
    CandidateId, EvalReport, EvalStatus, EvalTier, EventSeq, GlobalProgress, InsightSnapshot,
    IslandId, LedgerEvent, MigrationMove, ParadigmAttempt, Program, Proposal, RunId,
    StrategyPolicy, TpeSpace, TpeTrial, WindowMetrics,
};
use crate::storage::actor::{PersistedMigrant, PersistenceEvent, PersistenceHandle};
use crate::storage::ledger::{ReplayState, event_kinds};
use crate::storage::sqlite::{
    BanditStateRow, CandidateQuery, InsightHistoryRow, IslandStateRow, MapEliteCellRow,
    MeasurementDetailRow, ParetoRow, RunRecord, StrategyHistoryRow,
};
use crate::traits::{
    ArchiveIndex, EvalPipeline, ForensicLedger, VariationOperator, WorkspaceStore,
};
use crate::tuner::{ConstantTuner, TunerAlgorithm, TunerConfig};

use super::Governor;
use super::adaptive_arch::{AdaptiveArchController, RegimeSignals};
use super::eval_plan::{EvalPlanOverrides, execute_eval_plan};
use super::recovery::program_primary_score;
use super::types::{
    ACTIVE_TICKETS_KEY, ADAEVOLVE_STATE_KEY, ADAPTIVE_ARCH_KEY, BranchCheckoutRequest,
    BranchCheckoutResult, CommitResult, DREAM_ENGINE_KEY, IssuedTicket, PARADIGM_SCHEDULER_KEY,
    PHASE_BREAKDOWN_KEY, TaskTicket, WINDOW_MONITOR_KEY,
};

/// Thread-safe, cloneable shared facade used identically by `evolve-llm`, `evolve-mcp`, `evolve-ui`, and `evolve-cli`.
#[derive(Clone)]
pub struct EngineHandle {
    pub(super) inner: Arc<Mutex<Governor>>,
    pub(super) persistence: PersistenceHandle,
    pub(super) run_id: RunId,
}

impl EngineHandle {
    /// Initializes a new run and returns a shared [`EngineHandle`].
    pub async fn init_run(config: EvolutionConfig) -> Result<Self> {
        let gov = Governor::init_run(config).await?;
        let (persistence, run_id) = (gov.persistence.clone(), gov.run_id.clone());
        Ok(Self {
            inner: Arc::new(Mutex::new(gov)),
            persistence,
            run_id,
        })
    }

    /// Re-opens an existing run from `state_dir`.
    pub async fn open_run(state_dir: impl AsRef<Path>, run_id: RunId) -> Result<Self> {
        let gov = Governor::open_run(state_dir, run_id).await?;
        let (persistence, run_id) = (gov.persistence.clone(), gov.run_id.clone());
        Ok(Self {
            inner: Arc::new(Mutex::new(gov)),
            persistence,
            run_id,
        })
    }

    /// Re-opens an existing run stored at an explicit SQLite `db_path`.
    pub async fn open_run_with_db(
        state_dir: impl AsRef<Path>,
        db_path: impl AsRef<Path>,
        run_id: RunId,
    ) -> Result<Self> {
        let gov = Governor::open_run_with_db(state_dir, db_path, run_id).await?;
        let (persistence, run_id) = (gov.persistence.clone(), gov.run_id.clone());
        Ok(Self {
            inner: Arc::new(Mutex::new(gov)),
            persistence,
            run_id,
        })
    }

    /// Returns the run identifier bound to this handle.
    #[must_use]
    pub fn run_id(&self) -> &RunId {
        &self.run_id
    }

    /// Returns the shared persistence actor handle.
    #[must_use]
    pub fn persistence(&self) -> &PersistenceHandle {
        &self.persistence
    }

    /// Subscribes to live persistence broadcast events (used by SSE UI streams).
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<PersistenceEvent> {
        self.persistence.subscribe()
    }

    /// Installs or replaces the live [`EvalPipeline`] on the underlying [`Governor`].
    pub async fn set_evaluator(&self, evaluator: Arc<dyn EvalPipeline>) {
        let mut gov = self.inner.lock().await;
        gov.evaluator = Some(evaluator);
        gov.uses_default_evaluator = false;
    }

    /// Returns `true` when the underlying run circuit-breaker is currently halted.
    pub async fn is_halted(&self) -> bool {
        self.inner.lock().await.is_halted()
    }

    /// Validates all configured hard stops (halted flag, iteration, cost, and token caps).
    pub async fn precheck_hard_stops(&self) -> Result<()> {
        self.inner.lock().await.precheck_hard_stops()
    }

    /// Returns persisted cumulative `(tokens, cost_usd)` across circuit-breaker and archive state.
    pub async fn persisted_budget_usage(&self) -> (u64, f64) {
        self.inner.lock().await.persisted_budget_usage()
    }

    /// Returns persisted run-level `(max_total_tokens, max_cost_usd)` hard limits.
    pub async fn persisted_budget_limits(&self) -> (Option<u64>, Option<f64>) {
        self.inner.lock().await.persisted_budget_limits()
    }

    /// Selects the next bandit-scheduled task ticket across active islands and persists active tickets.
    pub async fn next_task(&self) -> Result<TaskTicket> {
        self.next_task_for_island(None).await
    }

    /// Selects the next task targeting `island` when supplied, persisting `active_tickets` for restart recovery.
    pub async fn next_task_for_island(&self, island: Option<IslandId>) -> Result<TaskTicket> {
        let (ticket, tickets_json) = {
            let mut gov = self.inner.lock().await;
            let ticket = gov.next_task_for_island(island)?;
            let json = serde_json::to_value(&gov.active_tickets)?;
            (ticket, json)
        };
        if let Err(err) = self
            .persistence
            .upsert_bandit_state(self.run_id.clone(), ACTIVE_TICKETS_KEY, tickets_json)
            .await
        {
            tracing::debug!(error = %err, "failed persisting active_tickets snapshot");
        }
        Ok(ticket)
    }

    /// Returns a snapshot of the live adaptive problem-regime controller.
    pub async fn adaptive_arch_state(&self) -> AdaptiveArchController {
        self.inner.lock().await.adaptive_arch.clone()
    }

    /// Resolves a previously issued ticket by ID.
    pub async fn resolve_ticket(&self, ticket_id: &str) -> Option<IssuedTicket> {
        self.inner.lock().await.resolve_ticket(ticket_id)
    }

    /// Releases an unconsumed issued ticket, preventing virtual-loss or MCTS visit leaks.
    pub async fn release_ticket(&self, ticket_id: &str, record_failure: bool) -> bool {
        self.inner
            .lock()
            .await
            .release_ticket(ticket_id, record_failure)
    }

    /// Materializes or switches a physical exploration branch (`b0..b{W-1}`) and persists grid state.
    pub async fn checkout_branch(
        &self,
        req: BranchCheckoutRequest,
    ) -> Result<BranchCheckoutResult> {
        let (res, dream_state) = {
            let mut gov = self.inner.lock().await;
            let res = gov.checkout_branch(req)?;
            let st = gov.dream_engine.export_state()?;
            (res, st)
        };
        self.persistence
            .upsert_bandit_state(self.run_id.clone(), DREAM_ENGINE_KEY, dream_state)
            .await?;
        Ok(res)
    }

    /// Returns the active Dream-RSI branch grid snapshot.
    pub async fn branch_grid_state(&self) -> BranchGridState {
        self.inner.lock().await.dream_engine.branch_grid().clone()
    }

    /// Returns the active Dream-RSI 9-state direction catalog snapshot.
    pub async fn direction_catalog(&self) -> DirectionCatalog {
        self.inner.lock().await.dream_engine.catalog().clone()
    }

    /// Archives a cycle [`TraceWorld`] from all evaluated run attempts into the run trace pool.
    pub async fn archive_dream_trace(&self, mirror_shared: bool) -> Result<(TraceWorld, PathBuf)> {
        let (trace, path, dream_state) = {
            let mut gov = self.inner.lock().await;
            let progs = gov.trace_history.clone();
            let base = gov.progress.baseline_score.unwrap_or(0.0);
            let run_slug = gov.run_id.as_str().to_owned();
            let (tw, p) =
                gov.dream_engine
                    .archive_cycle_trace(&run_slug, base, &progs, mirror_shared)?;
            let st = gov.dream_engine.export_state()?;
            (tw, p, st)
        };
        self.persistence
            .upsert_bandit_state(self.run_id.clone(), DREAM_ENGINE_KEY, dream_state)
            .await?;
        Ok((trace, path))
    }

    /// Evaluates a candidate [`StrategyPolicy`] against the incumbent policy via offline 5-point `beta` replay.
    pub async fn dream_replay(
        &self,
        candidate: StrategyPolicy,
        include_shared_pool: bool,
    ) -> Result<DreamReplayComparison> {
        let gov = self.inner.lock().await;
        let current = gov.current_trace_snapshot();
        gov.dream_engine.replay_compare(
            &candidate,
            &gov.strategy,
            Some(current),
            include_shared_pool,
        )
    }

    /// Evaluates `candidate` via offline 5-point `beta` replay and promotes it ONLY when
    /// `candidate.reward > incumbent.reward` (unless `force` is explicitly requested).
    pub async fn promote_policy_via_dream(
        &self,
        mut candidate: StrategyPolicy,
        include_shared_pool: bool,
        force: bool,
    ) -> Result<(bool, DreamReplayComparison)> {
        let (comparison, window) = {
            let gov = self.inner.lock().await;
            if let Some(ref script) = candidate.rhai_script {
                let sig = gov.current_signal(None);
                let win = gov.current_window_metrics();
                gov.rhai_sandbox.evaluate_policy(script, &sig, &win)?;
            }
            let current = gov.current_trace_snapshot();
            let cmp = gov.dream_engine.replay_compare(
                &candidate,
                &gov.strategy,
                Some(current),
                include_shared_pool,
            )?;
            (cmp, gov.current_window_metrics())
        };
        let promoted = comparison.should_promote || force;
        if promoted {
            let max_persisted_ver = self
                .persistence
                .list_strategies(self.run_id.clone())
                .await
                .unwrap_or_default()
                .iter()
                .map(|r| r.policy.version)
                .max()
                .unwrap_or(0);
            candidate.score = Some(comparison.candidate.reward);
            let (applied, wm_state) = {
                let mut gov = self.inner.lock().await;
                let min_next = max_persisted_ver.max(gov.strategy.version) + 1;
                if candidate.version < min_next {
                    candidate.version = min_next;
                }
                let applied = gov.apply_live_strategy(candidate);
                let wm = match gov.window_monitor.export_state() {
                    Ok(v) => Some(v),
                    Err(err) => {
                        tracing::warn!(error = %err, "failed serializing WindowMonitor after dream promotion");
                        None
                    }
                };
                (applied, wm)
            };
            self.persistence
                .insert_strategy(self.run_id.clone(), applied.clone(), Some(window))
                .await?;
            if let Some(wm) = wm_state {
                self.persistence
                    .upsert_bandit_state(self.run_id.clone(), WINDOW_MONITOR_KEY, wm)
                    .await?;
            }
            let _logged = self
                .persistence
                .append(
                    &self.run_id,
                    event_kinds::DREAM_POLICY_PROMOTED,
                    None,
                    None,
                    serde_json::json!({
                        "policy_id": applied.id,
                        "version": applied.version,
                        "candidate_reward": comparison.candidate.reward,
                        "incumbent_reward": comparison.incumbent.reward,
                        "reward_delta": comparison.reward_delta,
                        "n_traces_scored": comparison.candidate.n_traces_scored,
                        "forced": force && !comparison.should_promote,
                    }),
                )
                .await?;
        }
        Ok((promoted, comparison))
    }

    /// Resets the sliding window monitor (e.g. cooldown after a rejected strategy evolution proposal)
    /// and persists the reset state atomically.
    pub async fn reset_window_monitor(&self) -> Result<()> {
        let wm_state = {
            let mut gov = self.inner.lock().await;
            let iter = gov.progress.iteration;
            if let Some(best) = gov.progress.best_score {
                gov.window_monitor.reset(best, iter);
            }
            gov.window_monitor.export_state()?
        };
        let _ev = self
            .persistence
            .upsert_bandit_state(self.run_id.clone(), WINDOW_MONITOR_KEY, wm_state)
            .await?;
        Ok(())
    }

    /// Returns the number of active islands in the archive.
    pub async fn island_count(&self) -> usize {
        self.inner.lock().await.archive.num_islands().max(1)
    }

    /// Reports an observed score for a persisted TPE trial ID (`true` if found and updated).
    pub async fn tell_tpe_trial(&self, trial_id: &str, score: f64) -> Result<bool> {
        self.inner
            .lock()
            .await
            .tell_tpe_trial_inner(trial_id, score, None, Some(EvalStatus::Passed))
            .await
    }

    /// Persists a forensic paradigm hypothesis attempt and refreshes the cached dead-end ledger.
    pub async fn record_paradigm_attempt(&self, attempt: ParadigmAttempt) -> Result<()> {
        self.persistence
            .insert_paradigm_attempt(self.run_id.clone(), attempt)
            .await?;
        let dead_ends = self
            .persistence
            .list_dead_ends(self.run_id.clone(), 20)
            .await
            .unwrap_or_default();
        self.inner.lock().await.dead_ends = dead_ends;
        Ok(())
    }

    /// Lists refuted or abandoned paradigm attempts (Dead-End Ledger) newest first.
    pub async fn list_dead_ends(&self, limit: usize) -> Result<Vec<ParadigmAttempt>> {
        self.persistence
            .list_dead_ends(self.run_id.clone(), limit)
            .await
    }

    /// Lists all paradigm attempts newest first.
    pub async fn list_paradigm_attempts(&self, limit: usize) -> Result<Vec<ParadigmAttempt>> {
        self.persistence
            .list_paradigm_attempts(self.run_id.clone(), limit)
            .await
    }

    /// Records an external phase-breakdown diagnosis, reconciles `AdaptiveArchController`,
    /// and updates `ParadigmScheduler`'s baseline.
    pub async fn record_phase_breakdown(
        &self,
        breakdown: BTreeMap<String, f64>,
        compile_tax_ms: Option<f64>,
    ) -> Result<()> {
        let (phase_json, ps_json, arch_json) = {
            let mut gov = self.inner.lock().await;
            gov.active_phase_breakdown_ms = breakdown;
            gov.active_compile_tax_ms = compile_tax_ms;
            let best_score = gov.progress.best_score;
            gov.paradigm_scheduler.mark_diagnosed(best_score);
            let (_, compile_tax_pct) = crate::selection::compute_amdahl_attribution(
                &gov.active_phase_breakdown_ms,
                gov.active_compile_tax_ms,
            );
            let eval = gov.portfolio.evaluate();
            let signals = RegimeSignals {
                iteration: gov.progress.iteration,
                compile_tax_pct,
                per_instance_count: eval.instance_count,
                vbs_gap_ratio: eval.vbs_gap_ratio,
                stagnation_steps: gov.progress.stagnation_steps,
                ..RegimeSignals::default()
            };
            if let Some(transition) = gov.adaptive_arch.reconcile(&signals)
                && gov.strategy.rhai_script.is_none()
                && gov.config.database.parent_strategy.is_none()
            {
                gov.selector
                    .set_strategy(transition.to_regime.recommended_parent_strategy());
            }
            (
                serde_json::json!({
                    "phase_breakdown_ms": gov.active_phase_breakdown_ms,
                    "compile_tax_ms": gov.active_compile_tax_ms,
                }),
                serde_json::to_value(&gov.paradigm_scheduler)?,
                serde_json::to_value(&gov.adaptive_arch)?,
            )
        };
        self.persistence
            .upsert_bandit_state(self.run_id.clone(), PHASE_BREAKDOWN_KEY, phase_json)
            .await?;
        self.persistence
            .upsert_bandit_state(self.run_id.clone(), PARADIGM_SCHEDULER_KEY, ps_json)
            .await?;
        self.persistence
            .upsert_bandit_state(self.run_id.clone(), ADAPTIVE_ARCH_KEY, arch_json)
            .await?;
        Ok(())
    }

    /// Returns `true` when the active parent selector owns an MCTS-AHD tree.
    pub async fn is_mcts_active(&self) -> bool {
        self.inner.lock().await.selector.mcts().is_some()
    }

    /// Returns `true` when AdaEvolve Level 3 recommends generating a new paradigm direction.
    pub async fn needs_ada_meta_guidance(&self) -> bool {
        self.inner.lock().await.needs_ada_meta_guidance()
    }

    /// Updates the monotonic architectural-pivot cadence and persists scheduler state.
    pub async fn set_pivot_cadence(&self, cadence: u64) {
        let ps_json = {
            let mut gov = self.inner.lock().await;
            gov.paradigm_scheduler.set_pivot_cadence(cadence);
            serde_json::to_value(&gov.paradigm_scheduler).ok()
        };
        if let Some(json) = ps_json
            && let Err(err) = self
                .persistence
                .upsert_bandit_state(self.run_id.clone(), PARADIGM_SCHEDULER_KEY, json)
                .await
        {
            tracing::warn!(error = %err, "failed persisting updated pivot_cadence");
        }
    }

    /// Raises `max_iterations` on a resumed run and updates persisted run / hard-stop state.
    pub async fn extend_max_iterations(&self, new_max_iterations: u64) -> Result<()> {
        let run_record = {
            let mut gov = self.inner.lock().await;
            if gov.extend_max_iterations(new_max_iterations)? {
                let status = if gov.hard_stops.halted {
                    "halted"
                } else {
                    "running"
                };
                Some(gov.to_run_record(status))
            } else {
                None
            }
        };
        if let Some(rec) = run_record {
            self.persistence.upsert_run(rec).await?;
        }
        Ok(())
    }

    /// Updates the runtime `max_code_length` pre-gate limit (`0` = unlimited) and persists it.
    pub async fn set_max_code_length(&self, limit: usize) {
        let run_record = {
            let mut gov = self.inner.lock().await;
            gov.config.prompt.max_code_length = limit;
            let status = if gov.hard_stops.halted {
                "halted"
            } else {
                "running"
            };
            gov.to_run_record(status)
        };
        if let Err(err) = self.persistence.upsert_run(run_record).await {
            tracing::warn!(error = %err, "failed persisting updated max_code_length");
        }
    }

    /// Evaluates and commits `proposal` in three phases without holding the mutex across evaluation.
    pub async fn evaluate_and_commit(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
    ) -> Result<CommitResult> {
        self.evaluate_and_commit_with_tier(proposal, pre_evaluated, None)
            .await
    }

    /// Evaluates and commits `proposal` using an explicit [`EvalTier`] override when supplied.
    /// Automatically escalates promising or periodic `EvalTier::Fast` candidates to `EvalTier::Full`
    /// when a live evaluator is configured so Yardstick never deadlocks Champion promotion.
    pub async fn evaluate_and_commit_with_tier(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
    ) -> Result<CommitResult> {
        self.evaluate_and_commit_with_evaluator(proposal, pre_evaluated, tier, None)
            .await
    }

    /// Runs static Make.fun authorship & packed-blob compliance audit on `proposal`.
    pub async fn audit_proposal_compliance(
        &self,
        proposal: &Proposal,
    ) -> crate::eval::AuthorshipAudit {
        self.inner.lock().await.audit_proposal_compliance(proposal)
    }

    /// Evaluates and commits `proposal` with cooperative cancellation while preserving
    /// engine-managed paired baseline ABBA staging (for both Local and Docker modes).
    pub async fn evaluate_and_commit_cancellable(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<CommitResult> {
        self.evaluate_and_commit_inner(
            proposal,
            pre_evaluated,
            tier,
            EvalPlanOverrides {
                evaluator_override: None,
                cancel_flag,
            },
        )
        .await
    }

    /// Evaluates and commits `proposal` with an optional per-call [`EvalPipeline`] override
    /// (enabling race-free cooperative cancellation under concurrent evaluations).
    pub async fn evaluate_and_commit_with_evaluator(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
        evaluator_override: Option<Arc<dyn EvalPipeline>>,
    ) -> Result<CommitResult> {
        self.evaluate_and_commit_inner(
            proposal,
            pre_evaluated,
            tier,
            EvalPlanOverrides {
                evaluator_override,
                cancel_flag: None,
            },
        )
        .await
    }

    async fn evaluate_and_commit_inner(
        &self,
        mut proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
        overrides: EvalPlanOverrides,
    ) -> Result<CommitResult> {
        let had_pre_eval = pre_evaluated.is_some();
        let (pre_gate, plan, ticket_id) = {
            let mut gov = self.inner.lock().await;
            gov.apply_ticket_fields(&mut proposal);
            let tid = proposal.ticket_id.clone();
            match gov.prepare_evaluation(&proposal, pre_evaluated, tier, overrides.clone()) {
                Ok((pg, pl)) => (pg, pl, tid),
                Err(err) => {
                    if let Some(ref t) = tid {
                        gov.release_ticket(t, false);
                    }
                    return Err(err);
                }
            }
        };
        let (mut sandbox, mut report) = match execute_eval_plan(&proposal, plan).await {
            Ok(v) => v,
            Err(err) => {
                if let Some(ref tid) = ticket_id {
                    self.inner.lock().await.release_ticket(tid, false);
                }
                return Err(err);
            }
        };
        if !had_pre_eval {
            let escalation_plan = {
                let mut gov = self.inner.lock().await;
                let has_eval = overrides.evaluator_override.is_some() || gov.evaluator.is_some();
                if has_eval
                    && gov.should_escalate_fast_to_full(&report)
                    && let Some(fast_score) = report.primary_score.filter(|s| s.is_finite())
                {
                    let ws = gov.workspace.clone();
                    match gov.build_run_eval_plan(&proposal, EvalTier::Full, overrides) {
                        Ok(full_plan) => Ok(Some((fast_score, ws, full_plan))),
                        Err(err) => {
                            if let Some(ref tid) = ticket_id {
                                gov.release_ticket(tid, false);
                            }
                            Err((ws, err))
                        }
                    }
                } else {
                    Ok(None)
                }
            };
            let escalation_plan = match escalation_plan {
                Ok(plan) => plan,
                Err((ws, err)) => {
                    if let (Some(ws), Some(sb)) = (ws.as_ref(), sandbox.take())
                        && let Err(clean_err) = ws.cleanup(&sb).await
                    {
                        tracing::warn!(error = %clean_err, sandbox = %sb.id, "failed cleaning up fast-tier sandbox after escalation plan error");
                    }
                    return Err(err);
                }
            };
            if let Some((fast_score, ws, full_plan)) = escalation_plan {
                if let (Some(ws), Some(sb)) = (ws.as_ref(), sandbox.take())
                    && let Err(err) = ws.cleanup(&sb).await
                {
                    tracing::warn!(error = %err, sandbox = %sb.id, "failed cleaning up fast-tier sandbox before full escalation");
                }
                match execute_eval_plan(&proposal, full_plan).await {
                    Ok((full_sb, mut full_rep)) => {
                        full_rep
                            .measurements
                            .scalar_scores
                            .entry("proxy_score".to_owned())
                            .or_insert(fast_score);
                        sandbox = full_sb;
                        report = full_rep;
                    }
                    Err(err) => {
                        if let Some(ref tid) = ticket_id {
                            self.inner.lock().await.release_ticket(tid, false);
                        }
                        return Err(err);
                    }
                }
            }
        }
        self.inner
            .lock()
            .await
            .commit_evaluated(proposal, pre_gate, sandbox, report)
            .await
    }

    /// Executes one full deterministic 8-step cycle without holding the mutex across proposal or evaluation.
    pub async fn step_once(&self, proposer: &dyn VariationOperator) -> Result<CommitResult> {
        let ticket = self.next_task().await?;
        let insp_refs: Vec<&Program> = ticket.inspirations.iter().collect();
        let mut proposal = match proposer
            .propose(
                &ticket.selection,
                ticket.parent.as_ref(),
                &insp_refs,
                ticket.insights.as_ref(),
            )
            .await
        {
            Ok(p) => p,
            Err(err) => {
                self.release_ticket(&ticket.ticket_id, true).await;
                return Err(err);
            }
        };
        if proposal.ticket_id.is_none() {
            proposal.ticket_id = Some(ticket.ticket_id.clone());
        }
        if proposal.branch_index.is_none() {
            proposal.branch_index = ticket.branch_index;
        }
        self.evaluate_and_commit_with_tier(proposal, None, Some(ticket.recommended_tier))
            .await
    }

    /// Exports the current best program and metadata to `<out_dir>/best/best_program.<ext>`
    /// and `<out_dir>/best/best_program_info.json`.
    pub async fn export_best_files(&self, out_dir: &Path) -> Result<()> {
        self.inner.lock().await.export_best_files(out_dir)
    }

    /// Attempts a deterministic zero-LLM GEPA 3-way merge of two Pareto-frontier programs.
    pub async fn try_gepa_merge(&self) -> Option<Proposal> {
        self.inner.lock().await.try_gepa_merge()
    }

    /// Updates MCTS-AHD `ThoughtAlign` rationale on the node owning `candidate_id`.
    pub async fn update_mcts_thought(&self, candidate_id: CandidateId, thought: &str) -> bool {
        self.inner
            .lock()
            .await
            .update_mcts_thought(candidate_id, thought)
    }

    /// Returns `true` when the sliding window monitor signals stagnation for EvoX meta-evolution.
    pub async fn needs_strategy_evolution(&self) -> bool {
        self.inner.lock().await.needs_strategy_evolution()
    }

    /// Summarizes the current rolling evaluation window for EvoX policy evolution.
    pub async fn current_window_metrics(&self) -> WindowMetrics {
        self.inner.lock().await.current_window_metrics()
    }

    /// Returns a snapshot of the run's global progress and island populations.
    pub async fn status(&self) -> Result<GlobalProgress> {
        Ok(self.inner.lock().await.progress.clone())
    }

    /// Searches persisted candidates for this run using structured query filters.
    pub async fn search_archive(&self, query: CandidateQuery) -> Result<Vec<Program>> {
        self.persistence
            .search_candidates(self.run_id.clone(), query)
            .await
    }

    /// Retrieves a single persisted candidate by ID.
    pub async fn inspect_program(&self, candidate_id: CandidateId) -> Result<Option<Program>> {
        self.persistence
            .get_candidate(self.run_id.clone(), candidate_id)
            .await
    }

    /// Replays the run's forensic ledger into a reconstructed [`ReplayState`].
    pub async fn replay(&self) -> Result<ReplayState> {
        self.persistence.replay(self.run_id.clone()).await
    }

    /// Lists persisted runs (newest first) up to `limit`.
    pub async fn list_runs(&self, limit: usize) -> Result<Vec<RunRecord>> {
        self.persistence.list_runs(limit).await
    }

    /// Lists persisted island state snapshots for this run.
    pub async fn list_islands(&self) -> Result<Vec<IslandStateRow>> {
        self.persistence.list_islands(self.run_id.clone()).await
    }

    /// Lists persisted MAP-Elites cells for this run, optionally filtered to one island.
    pub async fn list_map_elite_cells(
        &self,
        island_id: Option<IslandId>,
    ) -> Result<Vec<MapEliteCellRow>> {
        self.persistence
            .list_map_elite_cells(self.run_id.clone(), island_id)
            .await
    }

    /// Lists persisted strategy policy history rows for this run.
    pub async fn list_strategies(&self) -> Result<Vec<StrategyHistoryRow>> {
        self.persistence.list_strategies(self.run_id.clone()).await
    }

    /// Lists persisted meta-reflection insight history rows for this run.
    pub async fn list_insights(&self, limit: usize) -> Result<Vec<InsightHistoryRow>> {
        self.persistence
            .list_insights(self.run_id.clone(), limit)
            .await
    }

    /// Lists all persisted TPE hyperparameter trials for this run.
    pub async fn list_tpe_trials(&self) -> Result<Vec<TpeTrial>> {
        self.persistence.list_tpe_trials(self.run_id.clone()).await
    }

    /// Lists persisted scheduler and subsystem state blobs for this run.
    pub async fn list_bandit_states(&self) -> Result<Vec<BanditStateRow>> {
        self.persistence
            .list_bandit_states(self.run_id.clone())
            .await
    }

    /// Lists detailed measurement rows recorded for a specific candidate.
    pub async fn list_measurement_details(
        &self,
        candidate_id: CandidateId,
    ) -> Result<Vec<MeasurementDetailRow>> {
        self.persistence
            .list_measurement_details(self.run_id.clone(), candidate_id)
            .await
    }

    /// Lists persisted Pareto frontier rows, optionally filtered by frontier type.
    pub async fn pareto_frontier(&self, frontier_type: Option<String>) -> Result<Vec<ParetoRow>> {
        self.persistence
            .list_pareto_frontier(self.run_id.clone(), frontier_type)
            .await
    }

    /// Reads forensic ledger events strictly after `after_seq`, up to `limit`.
    pub async fn list_ledger_events(
        &self,
        after_seq: Option<EventSeq>,
        limit: usize,
    ) -> Result<Vec<LedgerEvent>> {
        self.persistence
            .read_since(&self.run_id, after_seq, limit)
            .await
    }

    /// Warm-starts a constant tuner from archived programs and persisted TPE trials, then suggests the next trial.
    pub async fn tpe_suggest(
        &self,
        source_code: Option<&str>,
        space: Option<TpeSpace>,
        algorithm: TunerAlgorithm,
    ) -> Result<(TpeTrial, Option<String>)> {
        let trials = self
            .persistence
            .list_tpe_trials(self.run_id.clone())
            .await?;
        let (seed, archived_progs) = {
            let gov = self.inner.lock().await;
            (
                gov.config.random_seed,
                gov.archive.all_programs().cloned().collect::<Vec<_>>(),
            )
        };
        let cfg = TunerConfig {
            algorithm,
            seed,
            ..TunerConfig::default()
        };
        let mut tuner = match (source_code, space) {
            (Some(src), _) => ConstantTuner::from_source(src, cfg)?,
            (None, Some(sp)) => ConstantTuner::new(sp, cfg)?,
            (None, None) => {
                return Err(EvolveError::Validation(
                    "tpe_suggest requires either source_code or space".to_owned(),
                ));
            }
        };
        tuner.warm_start(&trials);
        if !archived_progs.is_empty() {
            tuner.warm_start_from_programs(&archived_progs);
        }
        let (trial, code) = if source_code.is_some() {
            let (t, c) = tuner.suggest_code()?;
            (t, Some(c))
        } else {
            (tuner.ask()?, None)
        };
        self.persistence
            .upsert_tpe_trial(self.run_id.clone(), trial.clone(), None)
            .await?;
        Ok((trial, code))
    }

    /// Plans, applies, and atomically persists cross-island elite migrations.
    pub async fn migrate(&self, iteration: Option<u64>) -> Result<Vec<MigrationMove>> {
        let (moves, persisted_migrants, island_rows, ada_state) = {
            let mut gov = self.inner.lock().await;
            let moves = gov
                .archive
                .plan_migrations(iteration.unwrap_or(gov.progress.iteration));
            if moves.is_empty() {
                return Ok(moves);
            }
            let now = Utc::now();
            let raw_created = gov.archive.apply_migrations_returning(&moves)?;
            let ada_updated = if gov.profile.enable_adaevolve {
                for (m_prog, _, _) in &raw_created {
                    if let Some(m_score) = program_primary_score(m_prog) {
                        let _delta = gov
                            .adaevolve
                            .receive_external_improvement(m_prog.island_id, m_score);
                    }
                }
                Some(gov.adaevolve.export_state())
            } else {
                None
            };
            let created: Vec<PersistedMigrant> = raw_created
                .into_iter()
                .map(|(m_prog, cell_key, move_record)| {
                    let map_elite_cell = cell_key.and_then(|ck| {
                        Some(MapEliteCellRow {
                            run_id: gov.run_id.clone(),
                            island_id: m_prog.island_id,
                            cell_key: ck,
                            candidate_id: m_prog.id,
                            score: program_primary_score(&m_prog)?,
                            features: m_prog.features.clone(),
                            updated_at: now,
                        })
                    });
                    PersistedMigrant {
                        program: m_prog,
                        map_elite_cell,
                        move_record,
                    }
                })
                .collect();
            gov.progress.islands = gov.archive.populations();
            let rows = gov.build_island_rows();
            (moves, created, rows, ada_updated)
        };
        if !persisted_migrants.is_empty() {
            let _seq = self
                .persistence
                .persist_migrations(self.run_id.clone(), persisted_migrants, island_rows)
                .await?;
            if let Some(ada) = ada_state {
                self.persistence
                    .upsert_bandit_state(self.run_id.clone(), ADAEVOLVE_STATE_KEY, ada)
                    .await?;
            }
        }
        Ok(moves)
    }

    /// Persists a WAL checkpoint, ledger fsync, and hard-stop snapshot.
    pub async fn checkpoint(&self) -> Result<()> {
        let gov = self.inner.lock().await;
        gov.hard_stops.save(&gov.run_dir())?;
        gov.persistence.checkpoint(gov.run_id.clone()).await
    }

    /// Stores a new meta-reflection [`InsightSnapshot`].
    pub async fn record_insight(&self, insight: InsightSnapshot) -> Result<()> {
        self.persistence
            .insert_insight(self.run_id.clone(), insight.clone())
            .await?;
        self.inner.lock().await.latest_insight = Some(insight);
        Ok(())
    }

    /// Records an evolved [`StrategyPolicy`], hot-swapping live selector weights/strategy,
    /// enforcing monotonically incrementing versions, and persisting `WindowMonitor` state.
    pub async fn record_strategy(
        &self,
        mut policy: StrategyPolicy,
        window: Option<WindowMetrics>,
    ) -> Result<()> {
        let max_persisted_ver = self
            .persistence
            .list_strategies(self.run_id.clone())
            .await
            .unwrap_or_default()
            .iter()
            .map(|r| r.policy.version)
            .max()
            .unwrap_or(0);
        let (applied, wm_state) = {
            let mut gov = self.inner.lock().await;
            let min_next = max_persisted_ver.max(gov.strategy.version) + 1;
            if policy.version < min_next {
                policy.version = min_next;
            }
            let applied = gov.apply_live_strategy(policy);
            let wm = match gov.window_monitor.export_state() {
                Ok(v) => Some(v),
                Err(err) => {
                    tracing::warn!(error = %err, "failed serializing WindowMonitor after record_strategy");
                    None
                }
            };
            (applied, wm)
        };
        self.persistence
            .insert_strategy(self.run_id.clone(), applied, window)
            .await?;
        if let Some(wm) = wm_state {
            self.persistence
                .upsert_bandit_state(self.run_id.clone(), WINDOW_MONITOR_KEY, wm)
                .await?;
        }
        Ok(())
    }
}
