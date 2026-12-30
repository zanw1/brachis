//! Unified governor assembly, initialization, SQLite restart recovery (`open_run`),
//! and atomic state-blob collection.

use std::collections::BTreeMap;
use std::path::Path;

use chrono::{DateTime, Utc};

use crate::archive::{CompositeArchiveIndex, MctsTree};
use crate::code::novelty::canonical_candidate_text;
use crate::code::{MergeTracker, NoveltyIndex};
use crate::config::EvolutionConfig;
use crate::dream::{DreamEngine, TraceWorld};
use crate::error::{EvolveError, Result};
use crate::eval::{
    CompositeGate, HardScalarRatchet, InfoClockEProcess, NullModelAblationGate,
    StatisticalPromoteGate, YardstickRegistry,
};
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, GlobalProgress, IntegrityChecks,
    IslandScope, MeasurementTensor, Program, RunId, StrategyPolicy,
};
use crate::selection::{
    AdaEvolveController, ParadigmScheduler, RhaiPolicySandbox, UnifiedParentSelector, WindowMonitor,
};
use crate::storage::actor::{PersistenceConfig, PersistenceHandle};
use crate::storage::blobs::sanitize_segment;
use crate::storage::sqlite::{IslandStateRow, RunRecord};
use crate::traits::ArchiveIndex;

use super::Governor;
use super::adaptive_arch::AdaptiveArchController;
use super::branches::build_workspace_if_git;
use super::eval_plan::default_evaluator_from_config;
use super::invalidation::{MEASUREMENT_TRUST_KEY, MeasurementTrustState};
use super::presets::{build_scheduler, parse_parent_strategy, preset_profile};
use super::synthesis::{
    DEFAULT_COUNTEREXAMPLE_CAPACITY, inspect_evaluator_file, restore_counterexamples,
    restore_portfolio, restore_primitive_bank,
};
use super::types::{
    ACTIVE_TICKETS_KEY, ADAEVOLVE_STATE_KEY, ADAPTIVE_ARCH_KEY, ADAPTIVE_BOLTZMANN_KEY,
    DREAM_ENGINE_KEY, EPROCESS_STATE_KEY, FAST_PROXY_YARDSTICK, FailedAttemptSummary,
    GovernorAssembly, HardStopState, IssuedTicket, LEXICASE_STATE_KEY, MAX_RECENT_FAILURES,
    MCTS_TREE_KEY, MERGE_TRACKER_KEY, PARADIGM_SCHEDULER_KEY, PHASE_BREAKDOWN_KEY,
    SCHEDULER_STATE_KEY, WINDOW_MONITOR_KEY, WindowAccum, YARDSTICK_STATE_KEY,
};

impl Governor {
    pub(super) fn assemble(input: GovernorAssembly) -> Result<Self> {
        let GovernorAssembly {
            config,
            run_id,
            persistence,
            candidates,
            persisted_island_count,
            bandit_states,
            dead_ends,
            latest_insight,
            strategy,
            hard_stops,
            progress_override,
            created_at,
            git_accepted_oid,
            portfolio,
            counterexamples,
            primitive_bank,
        } = input;

        let profile = preset_profile(config.preset, &config);
        let workspace = build_workspace_if_git(&config, &profile);
        let max_cand_islands = candidates
            .iter()
            .map(|p| p.island_id.index() + 1)
            .max()
            .unwrap_or(0);
        let ada_islands = bandit_states
            .get(ADAEVOLVE_STATE_KEY)
            .and_then(|v| v.get("states").and_then(serde_json::Value::as_array))
            .map_or(0, Vec::len);
        let sched_islands = bandit_states
            .get(SCHEDULER_STATE_KEY)
            .and_then(|v| v.get("state").or(Some(v)))
            .and_then(|st| {
                ["arm_names", "raw_visits", "n_completed", "alpha", "p"]
                    .iter()
                    .filter_map(|k| {
                        st.get(*k)
                            .and_then(serde_json::Value::as_array)
                            .map(Vec::len)
                    })
                    .max()
            })
            .unwrap_or(0);
        let num_islands = config
            .database
            .num_islands
            .max(persisted_island_count)
            .max(max_cand_islands)
            .max(ada_islands)
            .max(sched_islands)
            .max(1);
        let run_dir = config
            .state_dir
            .join("runs")
            .join(sanitize_segment(run_id.as_str()));

        let mut effective_db_cfg = config.database.clone();
        effective_db_cfg.num_islands = num_islands;
        let mut archive =
            CompositeArchiveIndex::new(&effective_db_cfg, profile.archive_view.clone());
        if let Some(me) = archive.map_elites_mut() {
            for (dim, &bins) in &config.database.feature_bins_per_dim {
                me.set_dimension_bins(dim.clone(), bins);
            }
        }
        let mut novelty_index = match config.database.similarity_threshold {
            Some(thr) => NoveltyIndex::with_similarity_threshold(thr),
            None => NoveltyIndex::default(),
        };
        let mut seed_candidate_id: Option<CandidateId> = None;
        let mut earliest_key: Option<(u64, DateTime<Utc>)> = None;
        let mut recent_failures = Vec::new();
        let mut trace_history = Vec::with_capacity(candidates.len());
        let trust_state: MeasurementTrustState = bandit_states
            .get(MEASUREMENT_TRUST_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let mut verified_execution_hashes = BTreeMap::new();
        for prog in candidates {
            let is_inv = trust_state.invalidated_candidates.contains(&prog.id);
            let is_pregate_rej = prog
                .metadata
                .get("pregate_rejected")
                .and_then(serde_json::Value::as_bool)
                == Some(true);
            let is_retest = prog
                .metadata
                .get("is_artifact_retest")
                .and_then(serde_json::Value::as_bool)
                == Some(true);
            if !prog.migrant && !is_inv && !is_pregate_rej && !is_retest {
                trace_history.push(slim_program_for_trace(&prog));
            }
            if let Some(exec_h) = prog
                .metadata
                .get("verified_execution_hash")
                .and_then(serde_json::Value::as_str)
                .filter(|_| !is_inv && prog.is_accepted())
            {
                verified_execution_hashes.insert(exec_h.to_owned(), prog.id);
            }
            if !prog.is_accepted() || is_inv {
                if !prog.migrant {
                    recent_failures.push(FailedAttemptSummary {
                        candidate_id: prog.id,
                        iteration: prog.iteration_found,
                        status: prog
                            .eval_report
                            .as_ref()
                            .map_or(EvalStatus::Rejected, |r| r.status),
                        score: prog
                            .eval_report
                            .as_ref()
                            .and_then(|r| r.primary_score)
                            .or_else(|| prog.metrics.get("combined_score").copied()),
                        score_delta: None,
                        paradigm: prog.paradigm.clone(),
                        rationale: prog.effective_changes_description().map(str::to_owned),
                        error_excerpt: prog
                            .eval_report
                            .as_ref()
                            .and_then(|r| r.error_message.clone()),
                    });
                }
                continue;
            }
            let key = (prog.iteration_found, prog.created_at);
            if earliest_key.is_none_or(|ek| key < ek) {
                earliest_key = Some(key);
                seed_candidate_id = Some(prog.id);
            }
            let novelty_text = canonical_candidate_text(
                &prog.code,
                &prog.candidate_files,
                prog.entrypoint_path.as_deref(),
            );
            novelty_index.insert(prog.id, &novelty_text);
            if let Err(err) = archive.admit(prog) {
                tracing::warn!(error = %err, "failed re-admitting persisted candidate into archive");
            }
        }
        if let Some(ref po) = progress_override {
            archive.set_best_program_id(po.best_candidate_id);
        }
        recent_failures.sort_by_key(|a| std::cmp::Reverse(a.iteration));
        recent_failures.truncate(MAX_RECENT_FAILURES);

        let num_inspirations = config
            .prompt
            .num_inspirations
            .unwrap_or(config.prompt.num_diverse_programs);
        let mut selector = UnifiedParentSelector::new(
            profile.parent_strategy.clone(),
            config.database.feature_dimensions.clone(),
            profile.default_op,
            num_inspirations,
            config.random_seed,
        )
        .with_elite_selection_ratio(config.database.elite_selection_ratio)
        .with_full_rewrite_probability(config.prompt.full_rewrite_probability)
        .with_baseline_mode(config.dream.baseline_mode);
        if let Some(sid) = seed_candidate_id {
            selector.set_seed_candidate_id(sid);
        }
        if let Some(ref po) = progress_override {
            selector.set_evals_seen(po.total_evaluations);
        }
        if let Some(mcts_val) = bandit_states.get(MCTS_TREE_KEY) {
            match serde_json::from_value::<MctsTree>(mcts_val.clone()) {
                Ok(mut tree) => {
                    tree.rebuild_index();
                    selector.set_mcts(tree);
                }
                Err(err) => tracing::warn!(error = %err, "failed restoring persisted MctsTree"),
            }
        }
        selector.set_pareto_frequencies(archive.pareto_frequencies());

        let mut scheduler = build_scheduler(profile.bandit_kind, num_islands, config.random_seed)?;
        if let Some(st) = bandit_states.get(SCHEDULER_STATE_KEY)
            && let Err(err) = scheduler.import_state(st)
        {
            tracing::warn!(error = %err, "failed restoring persisted scheduler state");
        }
        if let Some(base) = progress_override.as_ref().and_then(|p| p.baseline_score) {
            scheduler.set_baseline(base);
        }

        let mut adaevolve = AdaEvolveController::new(num_islands, config.random_seed);
        if let Some(st) = bandit_states.get(ADAEVOLVE_STATE_KEY)
            && let Err(err) = adaevolve.import_state(st)
        {
            tracing::warn!(error = %err, "failed restoring persisted AdaEvolveController state");
        }
        while adaevolve.island_count() < archive.num_islands() {
            let _new_idx = adaevolve.add_island();
        }

        let mut window_monitor = WindowMonitor::new(10, 0.01);
        if let Some(st) = bandit_states.get(WINDOW_MONITOR_KEY)
            && let Err(err) = window_monitor.import_state(st)
        {
            tracing::warn!(error = %err, "failed restoring persisted WindowMonitor state");
        }

        let merge_tracker: MergeTracker = bandit_states
            .get(MERGE_TRACKER_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        let task_label = config
            .run_name
            .clone()
            .unwrap_or_else(|| config.preset.to_string());
        let mut dream_engine = DreamEngine::new(task_label, run_dir, &config.dream);
        if let Some(st) = bandit_states.get(DREAM_ENGINE_KEY)
            && let Err(err) = dream_engine.import_state(st)
        {
            tracing::warn!(error = %err, "failed restoring persisted DreamEngine state");
        }
        if let Some(base) = progress_override.as_ref().and_then(|p| p.baseline_score) {
            dream_engine.catalog_mut().set_baseline_score(base);
        }
        if !trace_history.is_empty() {
            let base = progress_override
                .as_ref()
                .and_then(|p| p.baseline_score)
                .unwrap_or(0.0);
            dream_engine.hydrate_live_trace(run_id.as_str(), base, &trace_history);
        }

        let mut yardstick = bandit_states
            .get(YARDSTICK_STATE_KEY)
            .and_then(
                |v| match serde_json::from_value::<YardstickRegistry>(v.clone()) {
                    Ok(reg) => Some(reg),
                    Err(err) => {
                        tracing::warn!(error = %err, "failed restoring persisted YardstickRegistry");
                        None
                    }
                },
            )
            .unwrap_or_else(YardstickRegistry::new);
        if profile.enable_yardstick && !yardstick.contains(FAST_PROXY_YARDSTICK) {
            yardstick.register(FAST_PROXY_YARDSTICK, crate::model::EvalTier::Fast, 0.5, 6);
        }
        let eprocess = profile.use_eprocess_gate.then(|| {
            let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
            if let Some(st) = bandit_states.get(EPROCESS_STATE_KEY) {
                let t = st.get("t").and_then(serde_json::Value::as_u64).unwrap_or(0);
                let sum_z = st
                    .get("sum_z_bits")
                    .and_then(serde_json::Value::as_u64)
                    .map(f64::from_bits)
                    .or_else(|| st.get("sum_z").and_then(serde_json::Value::as_f64))
                    .unwrap_or(0.0);
                let ev = st
                    .get("e_value_bits")
                    .and_then(serde_json::Value::as_u64)
                    .map(f64::from_bits)
                    .or_else(|| st.get("e_value").and_then(serde_json::Value::as_f64))
                    .unwrap_or(1.0);
                ep.restore_state(t, sum_z, ev);
            }
            ep
        });
        let paradigm_scheduler: ParadigmScheduler = bandit_states
            .get(PARADIGM_SCHEDULER_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        let (mut active_phase_breakdown_ms, mut active_compile_tax_ms) = bandit_states
            .get(PHASE_BREAKDOWN_KEY)
            .and_then(|v| {
                let bd: BTreeMap<String, f64> = v
                    .get("phase_breakdown_ms")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_default();
                let tax = v.get("compile_tax_ms").and_then(serde_json::Value::as_f64);
                (!bd.is_empty() || tax.is_some()).then_some((bd, tax))
            })
            .unwrap_or_default();
        if active_phase_breakdown_ms.is_empty()
            && let Some(best) = progress_override
                .as_ref()
                .and_then(|pr| pr.best_candidate_id)
                .and_then(|id| archive.get(id))
                .or_else(|| archive.top_k(&IslandScope::Global, 1).into_iter().next())
            && let Some(ref rep) = best.eval_report
            && !rep.measurements.phase_breakdown_ms.is_empty()
        {
            active_phase_breakdown_ms = rep.measurements.phase_breakdown_ms.clone();
            active_compile_tax_ms = rep.measurements.compile_tax_ms;
        }

        let persisted_strategy = strategy.is_some();
        let strategy = strategy.unwrap_or_else(|| StrategyPolicy {
            id: format!("{}-baseline", config.preset),
            name: config.preset.to_string(),
            version: 1,
            prompt_template: None,
            operator_weights: BTreeMap::new(),
            exploration_coeff: 1.0,
            rhai_script: None,
            parameters: BTreeMap::new(),
            score: None,
        });
        if !strategy.operator_weights.is_empty() {
            selector.set_operator_weights(strategy.operator_weights.clone());
        }
        if persisted_strategy && let Some(strat) = parse_parent_strategy(&strategy.name, &config) {
            selector.set_strategy(strat);
        }
        if let Some(lex_val) = bandit_states.get(LEXICASE_STATE_KEY)
            && let Err(err) = selector.import_lexicase_state(lex_val)
        {
            tracing::warn!(error = %err, "failed restoring persisted EpsilonLexicaseSelector state");
        }
        if let Some(boltz_val) = bandit_states.get(ADAPTIVE_BOLTZMANN_KEY)
            && let Err(err) = selector.import_boltzmann_state(boltz_val)
        {
            tracing::warn!(error = %err, "failed restoring persisted BoltzmannSelectorState");
        }
        let mut adaptive_arch: AdaptiveArchController = bandit_states
            .get(ADAPTIVE_ARCH_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_else(|| AdaptiveArchController::new(config.adaptive_arch.enabled));
        adaptive_arch.enabled = config.adaptive_arch.enabled;
        let valid_non_migrant = trace_history
            .iter()
            .filter(|p| {
                !p.migrant
                    && p.eval_report
                        .as_ref()
                        .is_some_and(|r| r.status == EvalStatus::Passed)
            })
            .count() as u64;
        let restored_total_evals = progress_override
            .as_ref()
            .map_or(trace_history.len() as u64, |po| po.total_evaluations);
        adaptive_arch.sync_eval_counts(valid_non_migrant, restored_total_evals);
        let active_tickets: BTreeMap<String, IssuedTicket> = bandit_states
            .get(ACTIVE_TICKETS_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        let champion_gate =
            StatisticalPromoteGate::new(0.05, true, true, HardScalarRatchet::default());
        let null_ablation_max_delta = profile.enable_null_ablation_gate.then_some(0.05);
        let integrity_gate = profile
            .enable_null_ablation_gate
            .then(|| CompositeGate::new().push(NullModelAblationGate::default()));
        let evaluator = default_evaluator_from_config(&config);
        let uses_default_evaluator = evaluator.is_some();
        let evaluator_digest = inspect_evaluator_file(config.evaluator_file.as_deref());
        let progress = progress_override.unwrap_or_else(|| GlobalProgress {
            run_id: run_id.clone(),
            iteration: 0,
            max_iterations: config.max_iterations,
            total_evaluations: 0,
            accepted_count: 0,
            rejected_count: 0,
            best_score: None,
            best_candidate_id: None,
            baseline_score: None,
            stagnation_steps: 0,
            total_cost_usd: 0.0,
            islands: archive.populations(),
        });

        Ok(Self {
            config,
            run_id,
            profile,
            persistence,
            workspace,
            archive,
            selector,
            scheduler,
            adaevolve,
            window_monitor,
            yardstick,
            novelty_index,
            rhai_sandbox: RhaiPolicySandbox::default(),
            eprocess,
            paradigm_scheduler,
            merge_tracker,
            dream_engine,
            portfolio,
            counterexamples,
            primitive_bank,
            adaptive_arch,
            evaluator_digest,
            uses_default_evaluator,
            trace_history,
            dead_ends,
            recent_failures,
            active_tickets,
            active_phase_breakdown_ms,
            active_compile_tax_ms,
            trust_state,
            verified_execution_hashes,
            hard_stops,
            strategy,
            latest_insight,
            progress,
            evaluator,
            champion_gate,
            integrity_gate,
            null_ablation_max_delta,
            created_at,
            git_accepted_oid,
            win: WindowAccum::default(),
        })
    }

    /// Initializes a brand-new evolution run and persists initial metadata.
    pub async fn init_run(config: EvolutionConfig) -> Result<Self> {
        config.validate()?;
        let run_id = config
            .run_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(RunId::from_slug)
            .unwrap_or_default();
        let persistence =
            PersistenceHandle::spawn(PersistenceConfig::from_evolution_config(&config))?;
        let profile = preset_profile(config.preset, &config);
        let git_accepted_oid =
            build_workspace_if_git(&config, &profile).and_then(|ws| ws.ensure_accepted_ref().ok());
        let gov = Self::assemble(GovernorAssembly {
            config,
            run_id: run_id.clone(),
            persistence,
            candidates: Vec::new(),
            persisted_island_count: 0,
            bandit_states: BTreeMap::new(),
            dead_ends: Vec::new(),
            latest_insight: None,
            strategy: None,
            hard_stops: HardStopState::default(),
            progress_override: None,
            created_at: Utc::now(),
            git_accepted_oid,
            portfolio: crate::portfolio::HydraPortfolio::with_config(
                crate::portfolio::HydraConfig::default(),
            ),
            counterexamples: crate::cegis::CounterexampleArchive::new(
                DEFAULT_COUNTEREXAMPLE_CAPACITY,
            ),
            primitive_bank: crate::reformulate::VerifiedPrimitiveBank::default(),
        })?;
        gov.persistence
            .upsert_run(gov.to_run_record("running"))
            .await?;
        gov.persistence
            .insert_strategy(run_id, gov.strategy.clone(), None)
            .await?;
        gov.hard_stops.save(&gov.run_dir())?;
        Ok(gov)
    }

    /// Re-opens an existing persisted run via the unified `Self::assemble` path.
    pub async fn open_run(state_dir: impl AsRef<Path>, run_id: RunId) -> Result<Self> {
        let state_dir = state_dir.as_ref();
        Self::open_run_with_db(state_dir, state_dir.join("evolve.db"), run_id).await
    }

    /// Re-opens an existing persisted run stored at an explicit SQLite `db_path`.
    pub async fn open_run_with_db(
        state_dir: impl AsRef<Path>,
        db_path: impl AsRef<Path>,
        run_id: RunId,
    ) -> Result<Self> {
        let state_dir = state_dir.as_ref().to_path_buf();
        let mut pcfg = PersistenceConfig::from_state_dir(&state_dir);
        pcfg.db_path = db_path.as_ref().to_path_buf();
        let persistence = PersistenceHandle::spawn(pcfg)?;
        Self::load_with_persistence(state_dir, persistence, run_id).await
    }

    pub(super) async fn load_with_persistence(
        state_dir: std::path::PathBuf,
        persistence: PersistenceHandle,
        run_id: RunId,
    ) -> Result<Self> {
        let mut record = persistence
            .get_run(run_id.clone())
            .await?
            .ok_or_else(|| EvolveError::NotFound(format!("run {run_id} not found")))?;
        record.config.state_dir = state_dir.clone();
        let candidates = persistence.list_candidates(run_id.clone()).await?;
        let persisted_islands = persistence
            .list_islands(run_id.clone())
            .await
            .unwrap_or_default();
        let persisted_island_count = persisted_islands
            .iter()
            .map(|r| r.island_id.index() + 1)
            .max()
            .unwrap_or(persisted_islands.len());
        let bandit_states: BTreeMap<String, serde_json::Value> = persistence
            .list_bandit_states(run_id.clone())
            .await?
            .into_iter()
            .map(|row| (row.name, row.state))
            .collect();
        let dead_ends = persistence
            .list_dead_ends(run_id.clone(), 20)
            .await
            .unwrap_or_default();
        let latest_insight = persistence.latest_insight(run_id.clone()).await?;
        let strategy = persistence
            .list_strategies(run_id.clone())
            .await?
            .pop()
            .map(|r| r.policy);
        let portfolio_rows = persistence
            .load_portfolio_specialists(run_id.clone())
            .await
            .unwrap_or_default();
        let counterexample_rows = persistence
            .load_counterexamples(run_id.clone())
            .await
            .unwrap_or_default();
        let primitive_rows = persistence
            .load_verified_primitives(run_id.clone())
            .await
            .unwrap_or_default();
        let portfolio = restore_portfolio(&portfolio_rows);
        let counterexamples = restore_counterexamples(&counterexample_rows);
        let primitive_bank = restore_primitive_bank(&primitive_rows);
        let run_dir = state_dir
            .join("runs")
            .join(sanitize_segment(run_id.as_str()));
        let hard_stops = HardStopState::load(&run_dir);
        let progress = GlobalProgress {
            run_id: run_id.clone(),
            iteration: record.iteration,
            max_iterations: record.max_iterations,
            total_evaluations: record.total_evaluations,
            accepted_count: record.accepted_count,
            rejected_count: record.rejected_count,
            best_score: record.best_score,
            best_candidate_id: record.best_candidate_id,
            baseline_score: record.baseline_score,
            stagnation_steps: record.stagnation_steps,
            total_cost_usd: record.total_cost_usd,
            islands: Vec::new(),
        };
        let mut gov = Self::assemble(GovernorAssembly {
            config: record.config,
            run_id,
            persistence,
            candidates,
            persisted_island_count,
            bandit_states,
            dead_ends,
            latest_insight,
            strategy,
            hard_stops,
            progress_override: Some(progress),
            created_at: record.created_at,
            git_accepted_oid: record.git_accepted_oid,
            portfolio,
            counterexamples,
            primitive_bank,
        })?;
        gov.progress.islands = gov.archive.populations();
        Ok(gov)
    }

    /// Rehydrates in-memory [`Governor`] state directly from committed SQLite tables on the
    /// existing [`PersistenceHandle`] when a transaction rolls back (`Plan 03 Section 2.3 item 4`).
    pub(super) async fn reload_from_committed_db(&mut self) -> Result<()> {
        let saved_eval = self.evaluator.clone();
        let saved_uses_default = self.uses_default_evaluator;
        let mut reloaded = Self::load_with_persistence(
            self.config.state_dir.clone(),
            self.persistence.clone(),
            self.run_id.clone(),
        )
        .await?;
        reloaded.evaluator = saved_eval;
        reloaded.uses_default_evaluator = saved_uses_default;
        *self = reloaded;
        Ok(())
    }

    pub(super) fn collect_persisted_states(&self) -> Vec<(String, serde_json::Value)> {
        let mut states = Vec::new();
        match self.scheduler.export_state() {
            Ok(v) => states.push((SCHEDULER_STATE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing scheduler state"),
        }
        match serde_json::to_value(&self.paradigm_scheduler) {
            Ok(v) => states.push((PARADIGM_SCHEDULER_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing paradigm scheduler"),
        }
        if let Some(ref ep) = self.eprocess {
            let (t, sum_z, e_value) = ep.state();
            states.push((
                EPROCESS_STATE_KEY.to_owned(),
                serde_json::json!({
                    "t": t,
                    "sum_z": sum_z,
                    "sum_z_bits": sum_z.to_bits(),
                    "e_value": e_value,
                    "e_value_bits": e_value.to_bits(),
                }),
            ));
        }
        if !self.active_phase_breakdown_ms.is_empty() || self.active_compile_tax_ms.is_some() {
            states.push((
                PHASE_BREAKDOWN_KEY.to_owned(),
                serde_json::json!({
                    "phase_breakdown_ms": self.active_phase_breakdown_ms,
                    "compile_tax_ms": self.active_compile_tax_ms,
                }),
            ));
        }
        states.push((
            ADAEVOLVE_STATE_KEY.to_owned(),
            self.adaevolve.export_state(),
        ));
        match self.window_monitor.export_state() {
            Ok(v) => states.push((WINDOW_MONITOR_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing WindowMonitor"),
        }
        if let Some(mcts) = self.selector.mcts() {
            match serde_json::to_value(mcts) {
                Ok(v) => states.push((MCTS_TREE_KEY.to_owned(), v)),
                Err(err) => tracing::warn!(error = %err, "failed serializing MctsTree"),
            }
        }
        match serde_json::to_value(&self.merge_tracker) {
            Ok(v) => states.push((MERGE_TRACKER_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing MergeTracker"),
        }
        match self.dream_engine.export_state() {
            Ok(v) => states.push((DREAM_ENGINE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing DreamEngine"),
        }
        if self.profile.enable_yardstick || !self.yardstick.entries().is_empty() {
            match serde_json::to_value(&self.yardstick) {
                Ok(v) => states.push((YARDSTICK_STATE_KEY.to_owned(), v)),
                Err(err) => tracing::warn!(error = %err, "failed serializing YardstickRegistry"),
            }
        }
        match self.selector.export_lexicase_state() {
            Ok(Some(v)) => states.push((LEXICASE_STATE_KEY.to_owned(), v)),
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(error = %err, "failed serializing EpsilonLexicaseSelector")
            }
        }
        match self.selector.export_boltzmann_state() {
            Ok(v) => states.push((ADAPTIVE_BOLTZMANN_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing BoltzmannSelectorState"),
        }
        match serde_json::to_value(&self.adaptive_arch) {
            Ok(v) => states.push((ADAPTIVE_ARCH_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing AdaptiveArchController"),
        }
        match serde_json::to_value(&self.active_tickets) {
            Ok(v) => states.push((ACTIVE_TICKETS_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing active_tickets"),
        }
        match serde_json::to_value(&self.trust_state) {
            Ok(v) => states.push((MEASUREMENT_TRUST_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing measurement_trust_state"),
        }
        states
    }

    pub(super) fn build_island_rows(&self) -> Vec<IslandStateRow> {
        let now = Utc::now();
        self.progress
            .islands
            .iter()
            .map(|desc| {
                let st = self.adaevolve.state(desc.island_id);
                IslandStateRow {
                    run_id: self.run_id.clone(),
                    island_id: desc.island_id,
                    size: desc.size,
                    generation: desc.generation,
                    best_score: desc.best_score,
                    mean_score: desc.mean_score,
                    diversity: desc.diversity,
                    stagnation_steps: desc.stagnation_steps,
                    archive_fill_ratio: desc.archive_fill_ratio,
                    rmsprop_g: st.map_or(0.0, |s| s.accumulated_signal),
                    local_exploration_i: st.map_or(0.1, |s| s.search_intensity()),
                    updated_at: now,
                }
            })
            .collect()
    }

    pub(super) fn to_run_record(&self, status: &str) -> RunRecord {
        RunRecord {
            id: self.run_id.clone(),
            name: self.config.run_name.clone(),
            preset: self.config.preset.to_string(),
            status: status.to_owned(),
            config: self.config.clone(),
            workspace_dir: self.config.workspace_dir.to_string_lossy().into_owned(),
            baseline_score: self.progress.baseline_score,
            best_score: self.progress.best_score,
            best_candidate_id: self.progress.best_candidate_id,
            iteration: self.progress.iteration,
            max_iterations: self.config.max_iterations,
            total_evaluations: self.progress.total_evaluations,
            accepted_count: self.progress.accepted_count,
            rejected_count: self.progress.rejected_count,
            stagnation_steps: self.progress.stagnation_steps,
            total_cost_usd: self.progress.total_cost_usd,
            git_accepted_oid: self.git_accepted_oid.clone(),
            created_at: self.created_at,
            updated_at: Utc::now(),
        }
    }

    pub(super) fn current_trace_snapshot(&self) -> TraceWorld {
        let baseline = self.progress.baseline_score.unwrap_or(0.0);
        TraceWorld::from_programs(
            self.run_id.as_str(),
            self.dream_engine.cycle().saturating_add(1),
            self.dream_engine.catalog().task(),
            baseline,
            &self.trace_history,
        )
    }

    pub(super) fn apply_live_strategy(&mut self, mut policy: StrategyPolicy) -> StrategyPolicy {
        if policy.score.is_none() {
            policy.score = Some(self.window_monitor.window_fitness());
        }
        self.selector
            .set_operator_weights(policy.operator_weights.clone());
        if let Some(strat) = parse_parent_strategy(&policy.name, &self.config) {
            self.selector.set_strategy(strat);
        }
        self.strategy = policy.clone();
        self.win = WindowAccum {
            start_iter: self.progress.iteration,
            ..WindowAccum::default()
        };
        let iter = self.progress.iteration;
        if let Some(best) = self.progress.best_score {
            self.window_monitor.reset(best, iter);
        }
        policy
    }
}

/// Strips large source blobs from a [`Program`] while retaining metadata needed by Dream-RSI traces.
pub(super) fn slim_program_for_trace(p: &Program) -> Program {
    let eval_report = p.eval_report.as_ref().map(|r| EvalReport {
        candidate_id: r.candidate_id,
        status: r.status,
        tier: r.tier,
        primary_score: r.primary_score,
        measurements: MeasurementTensor {
            scalar_scores: r.measurements.scalar_scores.clone(),
            cost_usd: r.measurements.cost_usd,
            runtime_ms: r.measurements.runtime_ms,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks {
            notes: Vec::new(),
            ..r.integrity
        },
        duration_ms: r.duration_ms,
        evaluated_at: r.evaluated_at,
        error_message: r.error_message.clone(),
    });
    Program {
        id: p.id,
        run_id: p.run_id.clone(),
        parent_id: p.parent_id,
        secondary_parent_ids: p.secondary_parent_ids.clone(),
        island_id: p.island_id,
        generation: p.generation,
        iteration_found: p.iteration_found,
        code: String::new(),
        language: p.language.clone(),
        code_hash: p.code_hash.clone(),
        git_oid: p.git_oid.clone(),
        metrics: p.metrics.clone(),
        features: BTreeMap::new(),
        eval_report,
        variation_op: p.variation_op,
        migrant: p.migrant,
        offspring_count: p.offspring_count,
        candidate_files: BTreeMap::new(),
        entrypoint_path: p.entrypoint_path.clone(),
        paradigm: p.paradigm.clone(),
        search_mode: p.search_mode,
        branch_index: p.branch_index,
        acceptance: p.acceptance,
        tokens_used: p.tokens_used,
        changes_description: p.effective_changes_description().map(str::to_owned),
        tpe_params: None,
        migrated_from_island: p.migrated_from_island,
        migration_reason: p.migration_reason.clone(),
        metadata: BTreeMap::new(),
        created_at: p.created_at,
    }
}

/// Extracts the finite primary score for an archived [`Program`].
pub(super) fn program_primary_score(p: &Program) -> Option<f64> {
    p.eval_report
        .as_ref()
        .and_then(|r| r.primary_score)
        .or_else(|| p.metrics.get("combined_score").copied())
        .filter(|s| s.is_finite())
}
