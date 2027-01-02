//! Read-only status, archive, ledger, observability, gate attribution, Proxy Mirage Guard,
//! speedup-vs-seed, operator bandit, and CEGIS summary queries for [`EngineHandle`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use crate::config::EvolutionConfig;
use crate::dream::{BranchGridState, DirectionCatalog, DreamReplayComparison, TraceWorld};
use crate::error::Result;
use crate::model::{
    CandidateId, EventSeq, GlobalProgress, IslandId, LedgerEvent, ParadigmAttempt, Program,
    StrategyPolicy, TpeTrial, VariationOpKind, WindowMetrics,
};
use crate::selection::OperatorBandit;
use crate::storage::ledger::{ReplayState, event_kinds};
use crate::storage::sqlite::{
    BanditStateRow, CandidateQuery, InsightHistoryRow, IslandStateRow, MapEliteCellRow,
    MeasurementDetailRow, ParetoRow, RunRecord, StrategyHistoryRow,
};
use crate::traits::ForensicLedger;

use super::adaptive_arch::{AdaptiveArchController, IslandRole, RegimeSignals};
use super::commit_telemetry::extract_domain_steady_ms;
use super::gate_diagnostics::{
    GATE_COUNTS_STATE_KEY, GateCountSummary, GateDiagnosticEntry, PROXY_MIRAGE_STATE_KEY,
    ProxyMirageState, SpeedupVsSeed, accumulate_gate_counts,
};
use super::handle::EngineHandle;
use super::types::{
    ADAPTIVE_ARCH_KEY, BranchCheckoutRequest, BranchCheckoutResult, DREAM_ENGINE_KEY,
    HARD_STOP_STATE_KEY, IssuedTicket, PARADIGM_SCHEDULER_KEY, PHASE_BREAKDOWN_KEY,
    WINDOW_MONITOR_KEY,
};
use super::{Governor, ResumeConfigOverrides};

impl Governor {
    /// Computes measured runtime speedup of the current champion relative to the seed baseline.
    #[must_use]
    pub fn speedup_vs_seed(&self) -> Option<SpeedupVsSeed> {
        let best_prog = self.best_program()?;
        let best_ms = best_prog
            .eval_report
            .as_ref()
            .map(extract_domain_steady_ms)
            .filter(|ms| ms.is_finite() && *ms > 0.0)?;

        let seed_prog = self
            .archive
            .all_programs()
            .chain(self.trace_history.iter())
            .filter(|p| !p.migrant)
            .filter(|p| p.variation_op == Some(VariationOpKind::Seed) || p.generation == 0)
            .filter(|p| {
                p.eval_report
                    .as_ref()
                    .map(extract_domain_steady_ms)
                    .is_some_and(|ms| ms.is_finite() && ms > 0.0)
            })
            .min_by_key(|p| (p.generation, p.iteration_found, p.created_at))?;
        let seed_ms = seed_prog
            .eval_report
            .as_ref()
            .map(extract_domain_steady_ms)
            .filter(|ms| ms.is_finite() && *ms > 0.0)?;
        let speedup = seed_ms / best_ms;
        speedup.is_finite().then_some(SpeedupVsSeed {
            speedup,
            seed_ms,
            best_ms,
        })
    }

    /// Computes normalized per-role operator bandit sampling weights from the live [`OperatorBandit`].
    #[must_use]
    pub fn operator_bandit_weights_map(&self) -> BTreeMap<String, BTreeMap<String, f64>> {
        let mut out = BTreeMap::new();
        let roles = [
            IslandRole::ChampionRefinement,
            IslandRole::OrthogonalExploration,
            IslandRole::SynergisticFusion,
        ];
        for role in roles {
            let candidates = OperatorBandit::candidate_ops_for_preset(
                self.config.preset,
                role,
                self.adaptive_arch.active_regime,
                self.config.adaptive_arch.role_specialized_islands,
            );
            let prior = if self.config.adaptive_arch.role_specialized_islands {
                role.role_operator_weights(self.adaptive_arch.active_regime)
            } else {
                self.adaptive_arch.active_regime.default_operator_weights()
            };
            let weights = self
                .operator_bandit
                .sampling_weights(role, &candidates, Some(&prior));
            let formatted: BTreeMap<String, f64> = weights
                .into_iter()
                .map(|(op, w)| {
                    let key = format!("{op:?}").to_ascii_lowercase();
                    let rounded = (w * 1000.0).round() / 1000.0;
                    (key, rounded)
                })
                .collect();
            if !formatted.is_empty() {
                out.insert(role.as_str().to_owned(), formatted);
            }
        }
        out
    }

    /// Counts distinct latched CEGIS counterexamples across SQLite archive and `cegis_smoke_cases.jsonl`.
    #[must_use]
    pub fn latched_cegis_count(&self) -> usize {
        let mut shas: BTreeSet<String> = self
            .counterexamples
            .entries()
            .iter()
            .map(|e| e.input_sha256.clone())
            .collect();
        let path =
            crate::cegis::cegis_smoke_cases_path(&self.config.state_dir, self.run_id.as_str());
        if path.is_file()
            && let Ok(latched) = crate::cegis::load_latched_counterexamples_jsonl(&path)
        {
            for item in latched {
                shas.insert(item.input_sha256);
            }
        }
        shas.len()
    }
}

impl EngineHandle {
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

    /// Returns the high-water observed token count across `hard_stops.total_tokens`, all
    /// persisted candidates' `tokens_used`, and recorded `usage_events`.
    pub async fn observed_total_tokens(&self) -> Result<u64> {
        let hs_tokens = self.inner.lock().await.hard_stops.total_tokens;
        let rid = self.run_id.clone();
        let (cand_tokens, usage_tokens) = self
            .persistence
            .query_store(move |store, state_dir| {
                let blobs = crate::storage::BlobStore::for_run_lazy(state_dir, &rid);
                let cands = store.list_candidates_for_run(&rid, Some(&blobs))?;
                let cand_sum = cands
                    .iter()
                    .filter_map(Program::effective_tokens_used)
                    .fold(0u64, u64::saturating_add);
                let usage_sum = crate::storage::sqlite_ledger::summarize_usage_events(
                    store.connection(),
                    &rid,
                )?
                .total_tokens;
                Ok((cand_sum, usage_sum))
            })
            .await?;
        Ok(hs_tokens.max(cand_tokens).max(usage_tokens))
    }

    /// Returns persisted run-level `(max_total_tokens, max_cost_usd)` hard limits.
    pub async fn persisted_budget_limits(&self) -> (Option<u64>, Option<f64>) {
        self.inner.lock().await.persisted_budget_limits()
    }

    /// Returns a snapshot of the live adaptive problem-regime controller.
    pub async fn adaptive_arch_state(&self) -> AdaptiveArchController {
        self.inner.lock().await.adaptive_arch.clone()
    }

    /// Resolves a previously issued ticket by ID.
    pub async fn resolve_ticket(&self, ticket_id: &str) -> Option<IssuedTicket> {
        self.inner.lock().await.resolve_ticket(ticket_id)
    }

    /// Returns the active Dream-RSI branch grid snapshot.
    pub async fn branch_grid_state(&self) -> BranchGridState {
        self.inner.lock().await.dream_engine.branch_grid().clone()
    }

    /// Returns the active Dream-RSI 9-state direction catalog snapshot.
    pub async fn direction_catalog(&self) -> DirectionCatalog {
        self.inner.lock().await.dream_engine.catalog().clone()
    }

    /// Returns the number of active islands in the archive.
    pub async fn island_count(&self) -> usize {
        self.inner.lock().await.archive.num_islands().max(1)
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

    /// Returns `true` when the active parent selector owns an MCTS-AHD tree.
    pub async fn is_mcts_active(&self) -> bool {
        self.inner.lock().await.selector.mcts().is_some()
    }

    /// Returns `true` when AdaEvolve Level 3 recommends generating a new paradigm direction.
    pub async fn needs_ada_meta_guidance(&self) -> bool {
        self.inner.lock().await.needs_ada_meta_guidance()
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

    /// Returns the persisted SkyDiscover-inspired [`ProxyMirageState`] for this run.
    pub async fn proxy_mirage_state(&self) -> ProxyMirageState {
        let rows = match self.list_bandit_states().await {
            Ok(r) => r,
            Err(err) => {
                tracing::warn!(error = %err, "failed reading proxy_mirage_state from bandit_states");
                return ProxyMirageState::default();
            }
        };
        rows.into_iter()
            .find(|r| r.name == PROXY_MIRAGE_STATE_KEY)
            .and_then(|r| serde_json::from_value::<ProxyMirageState>(r.state).ok())
            .unwrap_or_default()
    }

    /// Returns the persisted per-gate diagnostic count aggregation (`hard_rejects`, `defers`, `warnings`).
    pub async fn gate_attribution_summary(&self) -> BTreeMap<String, GateCountSummary> {
        let rows = match self.list_bandit_states().await {
            Ok(r) => r,
            Err(err) => {
                tracing::warn!(error = %err, "failed reading gate_attribution_counts from bandit_states");
                return BTreeMap::new();
            }
        };
        rows.into_iter()
            .find(|r| r.name == GATE_COUNTS_STATE_KEY)
            .and_then(|r| {
                serde_json::from_value::<BTreeMap<String, GateCountSummary>>(r.state).ok()
            })
            .unwrap_or_default()
    }

    /// Persists pre-gate rejection/warning diagnostic counts into SQLite `bandit_states`.
    pub(super) async fn record_pregate_diagnostic_counts(
        &self,
        diagnostics: &[GateDiagnosticEntry],
    ) {
        if diagnostics.is_empty() {
            return;
        }
        let mut counts = self.gate_attribution_summary().await;
        accumulate_gate_counts(&mut counts, diagnostics);
        match serde_json::to_value(&counts) {
            Ok(val) => {
                if let Err(err) = self
                    .persistence
                    .upsert_bandit_state(self.run_id.clone(), GATE_COUNTS_STATE_KEY, val)
                    .await
                {
                    tracing::warn!(error = %err, "failed persisting pregate gate_attribution_counts");
                } else {
                    self.refresh_loaded_db_stamp().await;
                }
            }
            Err(err) => tracing::warn!(error = %err, "failed serializing pregate gate counts"),
        }
    }

    /// Returns measured runtime speedup of the current champion relative to the seed baseline.
    pub async fn speedup_vs_seed(&self) -> Option<SpeedupVsSeed> {
        self.inner.lock().await.speedup_vs_seed()
    }

    /// Returns normalized per-role operator bandit sampling weights from `operator_bandit_snapshot()`.
    pub async fn operator_bandit_weights(&self) -> BTreeMap<String, BTreeMap<String, f64>> {
        let bandit = self.operator_bandit_snapshot().await;
        let (preset, regime, role_specialized) = {
            let gov = self.inner.lock().await;
            (
                gov.config.preset,
                gov.adaptive_arch.active_regime,
                gov.config.adaptive_arch.role_specialized_islands,
            )
        };
        let mut out = BTreeMap::new();
        for role in [
            IslandRole::ChampionRefinement,
            IslandRole::OrthogonalExploration,
            IslandRole::SynergisticFusion,
        ] {
            let candidates =
                OperatorBandit::candidate_ops_for_preset(preset, role, regime, role_specialized);
            let prior = if role_specialized {
                role.role_operator_weights(regime)
            } else {
                regime.default_operator_weights()
            };
            let weights = bandit.sampling_weights(role, &candidates, Some(&prior));
            let formatted: BTreeMap<String, f64> = weights
                .into_iter()
                .map(|(op, w)| {
                    (
                        format!("{op:?}").to_ascii_lowercase(),
                        (w * 1000.0).round() / 1000.0,
                    )
                })
                .collect();
            if !formatted.is_empty() {
                out.insert(role.as_str().to_owned(), formatted);
            }
        }
        out
    }

    /// Returns the count of distinct latched CEGIS counterexamples for this run.
    pub async fn latched_cegis_count(&self) -> usize {
        self.inner.lock().await.latched_cegis_count()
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
        self.refresh_loaded_db_stamp().await;
        Ok(res)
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
        self.refresh_loaded_db_stamp().await;
        Ok((trace, path))
    }

    /// Runs explicit offline Dream-RSI trace consolidation and `reformulate` primitive extraction
    /// outside the online single-evaluation hot-path, persisting updated dream state atomically.
    pub async fn consolidate_dream(
        &self,
        mirror_shared: bool,
    ) -> Result<super::commit_telemetry::DreamConsolidationReport> {
        let (report, dream_state) = {
            let mut gov = self.inner.lock().await;
            let rep = gov.consolidate_dream(mirror_shared)?;
            let st = gov.dream_engine.export_state()?;
            (rep, st)
        };
        self.persistence
            .upsert_bandit_state(self.run_id.clone(), DREAM_ENGINE_KEY, dream_state)
            .await?;
        self.refresh_loaded_db_stamp().await;
        Ok(report)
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
            self.refresh_loaded_db_stamp().await;
        }
        Ok((promoted, comparison))
    }

    /// Resets the sliding window monitor and persists the reset state atomically.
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
        self.refresh_loaded_db_stamp().await;
        Ok(())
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
        self.refresh_loaded_db_stamp().await;
        Ok(())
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
        self.refresh_loaded_db_stamp().await;
        Ok(())
    }

    /// Updates the monotonic architectural-pivot cadence and persists scheduler state.
    pub async fn set_pivot_cadence(&self, cadence: u64) {
        let ps_json = {
            let mut gov = self.inner.lock().await;
            gov.paradigm_scheduler.set_pivot_cadence(cadence);
            serde_json::to_value(&gov.paradigm_scheduler).ok()
        };
        if let Some(json) = ps_json {
            if let Err(err) = self
                .persistence
                .upsert_bandit_state(self.run_id.clone(), PARADIGM_SCHEDULER_KEY, json)
                .await
            {
                tracing::warn!(error = %err, "failed persisting updated pivot_cadence");
            } else {
                self.refresh_loaded_db_stamp().await;
            }
        }
    }

    /// Raises `max_iterations` on a resumed run and updates persisted run / hard-stop state.
    pub async fn extend_max_iterations(&self, new_max_iterations: u64) -> Result<()> {
        let update = {
            let mut gov = self.inner.lock().await;
            if gov.extend_max_iterations(new_max_iterations)? {
                let status = if gov.hard_stops.halted {
                    "halted"
                } else {
                    "running"
                };
                let hs_json = serde_json::to_value(&gov.hard_stops).ok();
                Some((gov.to_run_record(status), hs_json))
            } else {
                None
            }
        };
        if let Some((rec, hs_json)) = update {
            if let Some(val) = hs_json {
                self.persistence
                    .upsert_bandit_state(self.run_id.clone(), HARD_STOP_STATE_KEY, val)
                    .await?;
            }
            self.persistence.upsert_run(rec).await?;
            self.refresh_loaded_db_stamp().await;
        }
        Ok(())
    }

    /// Applies runtime resume configuration overrides, persists updated run and hard-stop
    /// state to SQLite when anything changes, and returns the resulting [`EvolutionConfig`].
    pub async fn apply_resume_overrides(
        &self,
        overrides: ResumeConfigOverrides,
    ) -> Result<EvolutionConfig> {
        let (updated_cfg, pending_persist) = {
            let mut gov = self.inner.lock().await;
            let was_halted = gov.hard_stops.halted;
            let changed = gov.apply_resume_overrides(&overrides)?;
            let cfg = gov.config.clone();
            let pending = if changed {
                let status = if gov.hard_stops.halted {
                    "halted"
                } else if was_halted {
                    "running"
                } else {
                    gov.effective_run_status().await
                };
                let hs_json = serde_json::to_value(&gov.hard_stops)?;
                Some((gov.to_run_record(status), hs_json))
            } else {
                None
            };
            (cfg, pending)
        };
        if let Some((rec, hs_json)) = pending_persist {
            self.persistence
                .upsert_bandit_state(self.run_id.clone(), HARD_STOP_STATE_KEY, hs_json)
                .await?;
            self.persistence.upsert_run(rec).await?;
            self.refresh_loaded_db_stamp().await;
        }
        Ok(updated_cfg)
    }

    /// Updates the runtime `max_code_length` pre-gate limit (`0` = unlimited) and persists it.
    pub async fn set_max_code_length(&self, limit: usize) {
        let halted = {
            let mut gov = self.inner.lock().await;
            gov.config.prompt.max_code_length = limit;
            gov.hard_stops.halted
        };
        let status = self.preserved_run_status(halted).await;
        let run_record = {
            let gov = self.inner.lock().await;
            let eff = if gov.hard_stops.halted {
                "halted"
            } else {
                status
            };
            gov.to_run_record(eff)
        };
        if let Err(err) = self.persistence.upsert_run(run_record).await {
            tracing::warn!(error = %err, "failed persisting updated max_code_length");
        } else {
            self.refresh_loaded_db_stamp().await;
        }
    }
}
