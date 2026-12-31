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
use crate::error::{BrachisError, Result};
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
    ACTIVE_TICKETS_KEY, ADA_PARADIGM_POOL_KEY, ADAEVOLVE_STATE_KEY, ADAPTIVE_ARCH_KEY,
    ADAPTIVE_BOLTZMANN_KEY, DNS_ARCHIVE_KEY, DREAM_ENGINE_KEY, E_DETECTOR_KEY, EPROCESS_STATE_KEY,
    FAST_PROXY_YARDSTICK, FINAL_SIM_KEY, FailedAttemptSummary, GovernorAssembly,
    HARD_STOP_STATE_KEY, HardStopState, IssuedTicket, LEXICASE_STATE_KEY, MAX_RECENT_FAILURES,
    MAX_TRACE_HISTORY, MCTS_TREE_KEY, MERGE_TRACKER_KEY, ONLINE_FDR_KEY, PARADIGM_SCHEDULER_KEY,
    PHASE_BREAKDOWN_KEY, PLAN_SEARCH_KEY, SCHEDULER_STATE_KEY, TASK_PROFILE_KEY, TRUE_SUPERNET_KEY,
    WINDOW_MONITOR_KEY, WindowAccum, YARDSTICK_STATE_KEY,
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
                if !prog.is_accepted() && !is_pregate_rej && !is_retest && !prog.migrant {
                    let novelty_text = canonical_candidate_text(
                        &prog.code,
                        &prog.candidate_files,
                        prog.entrypoint_path.as_deref(),
                    );
                    novelty_index.insert_exact(&novelty_text);
                }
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
                ep.restore_json(st);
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
        if persisted_strategy {
            apply_strategy_parameters(
                &mut selector,
                &mut archive,
                &mut dream_engine,
                &strategy,
                &config,
            );
        } else if !strategy.operator_weights.is_empty() {
            selector.set_operator_weights(strategy.operator_weights.clone());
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
        trim_trace_history(
            &mut trace_history,
            progress_override.as_ref().and_then(|p| p.best_candidate_id),
        );
        let active_tickets: BTreeMap<String, IssuedTicket> = bandit_states
            .get(ACTIVE_TICKETS_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let dns_archive: crate::archive::DominatedNoveltyArchive = bandit_states
            .get(DNS_ARCHIVE_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let plan_search: super::supernet::PlanSearchTree = bandit_states
            .get(PLAN_SEARCH_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let task_profile: Option<super::supernet::TaskProfile> = bandit_states
            .get(TASK_PROFILE_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok());
        let last_final_sim: Option<crate::eval::final_sim::FinalSimulationReport> = bandit_states
            .get(FINAL_SIM_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok());
        let has_saved_supernet = bandit_states.contains_key(TRUE_SUPERNET_KEY);
        let mut true_supernet: crate::supernet::TrueSupernetState = bandit_states
            .get(TRUE_SUPERNET_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        if !has_saved_supernet
            && config.metrology.enable_supernet_priors
            && let Err(err) = true_supernet.load_global_priors(&config.state_dir)
        {
            tracing::debug!(error = %err, "supernet global priors unavailable during restore");
        }
        let online_fdr: crate::eval::ELondController = bandit_states
            .get(ONLINE_FDR_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_else(|| {
                crate::eval::ELondController::new(crate::eval::ELondConfig {
                    alpha: config.metrology.online_fdr_alpha,
                    ..crate::eval::ELondConfig::default()
                })
            });
        let (drift_sr, drift_cusum, anchor_ref_ms, anchor_champion_id) = bandit_states
            .get(E_DETECTOR_KEY)
            .map(|v| {
                let sr = v
                    .get("sr")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_else(|| {
                        crate::eval::ShiryaevRobertsDetector::new(
                            crate::eval::DriftDetectorConfig::default(),
                        )
                    });
                let cusum =
                    v.get("cusum")
                        .and_then(|x| serde_json::from_value(x.clone()).ok())
                        .unwrap_or_else(|| {
                            crate::eval::CusumEDetector::new(
                                crate::eval::DriftDetectorConfig::default(),
                            )
                        });
                let anchor = v
                    .get("anchor_ref_ms")
                    .and_then(serde_json::Value::as_f64)
                    .filter(|a| a.is_finite() && *a > 0.0);
                let anchor_id = v
                    .get("anchor_champion_id")
                    .and_then(serde_json::Value::as_str)
                    .and_then(|s| s.parse::<CandidateId>().ok());
                (sr, cusum, anchor, anchor_id)
            })
            .unwrap_or_else(|| {
                (
                    crate::eval::ShiryaevRobertsDetector::new(
                        crate::eval::DriftDetectorConfig::default(),
                    ),
                    crate::eval::CusumEDetector::new(crate::eval::DriftDetectorConfig::default()),
                    None,
                    None,
                )
            });
        let ada_paradigm_pool: crate::selection::AdaParadigmPool = bandit_states
            .get(ADA_PARADIGM_POOL_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        let champion_gate = StatisticalPromoteGate::new(
            config.metrology.hedged_eb_alpha,
            true,
            true,
            HardScalarRatchet::default(),
        )
        .with_min_paired_samples(config.evaluator.min_paired_samples);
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
            dns_archive,
            plan_search,
            task_profile,
            last_final_sim,
            true_supernet,
            online_fdr,
            drift_sr,
            drift_cusum,
            anchor_ref_ms,
            anchor_champion_id,
            ada_paradigm_pool,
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
            loaded_db_stamp: (0, 0, String::new()),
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
        let mut gov = Self::assemble(GovernorAssembly {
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
        if let Ok(stamp) = Self::query_db_stamp(&gov.persistence, &gov.run_id).await {
            gov.loaded_db_stamp = stamp;
        }
        Ok(gov)
    }

    /// Re-opens an existing persisted run via the unified `Self::assemble` path.
    pub async fn open_run(state_dir: impl AsRef<Path>, run_id: RunId) -> Result<Self> {
        let state_dir = state_dir.as_ref();
        Self::open_run_with_db(state_dir, state_dir.join("brachis.db"), run_id).await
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

    /// Queries the committed `(run_control.revision, runs.total_evaluations, fingerprint)` stamp
    /// covering `runs`, `bandit_states`, `strategy_history`, `insights`, `paradigm_ledger`, and
    /// synthesis tables for reliable cross-process staleness detection.
    pub(super) async fn query_db_stamp(
        persistence: &PersistenceHandle,
        run_id: &RunId,
    ) -> Result<(u64, u64, String)> {
        let rid = run_id.clone();
        persistence
            .query_store(move |store, _| {
                let conn = store.connection();
                let rev = crate::storage::sqlite_ledger::get_run_control(conn, &rid)?
                    .map_or(0, |c| c.revision);
                let (total_evals, updated_at) =
                    store.get_run(&rid)?.map_or((0, String::new()), |r| {
                        (r.total_evaluations, r.updated_at.to_rfc3339())
                    });
                let bandit_sig = bandit_states_stamp(conn, &rid)?;
                let (strat_cnt, strat_max_id, strat_max_ts): (i64, i64, String) = conn
                    .prepare_cached(
                        "SELECT COUNT(*), COALESCE(MAX(id), 0), COALESCE(MAX(created_at), '') FROM strategy_history WHERE run_id = ?1",
                    )?
                    .query_row(rusqlite::params![rid.as_str()], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                    })?;
                let (ins_cnt, ins_max_id, ins_max_ts): (i64, i64, String) = conn
                    .prepare_cached(
                        "SELECT COUNT(*), COALESCE(MAX(id), 0), COALESCE(MAX(updated_at), '') FROM insights WHERE run_id = ?1",
                    )?
                    .query_row(rusqlite::params![rid.as_str()], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                    })?;
                let para_sig = if sqlite_table_exists(conn, "paradigm_ledger")? {
                    let (cnt, max_ts): (i64, String) = conn
                        .prepare_cached(
                            "SELECT COUNT(*), COALESCE(MAX(created_at), '') FROM paradigm_ledger WHERE run_id = ?1",
                        )?
                        .query_row(rusqlite::params![rid.as_str()], |r| {
                            Ok((r.get(0)?, r.get(1)?))
                        })?;
                    format!("{cnt}:{max_ts}")
                } else {
                    "0:".to_owned()
                };
                let port_sig = synthesis_table_stamp(conn, "portfolio_specialists", &rid)?;
                let ceg_sig = synthesis_table_stamp(conn, "counterexample_archive", &rid)?;
                let prim_sig = synthesis_table_stamp(conn, "verified_primitives", &rid)?;
                let tpe_sig = if sqlite_table_exists(conn, "tpe_trials")? {
                    let (cnt, max_tid, state_len): (i64, i64, i64) = conn
                        .prepare_cached(
                            "SELECT COUNT(*), COALESCE(MAX(trial_id), -1), COALESCE(SUM(LENGTH(state)), 0) FROM tpe_trials WHERE run_id = ?1",
                        )?
                        .query_row(rusqlite::params![rid.as_str()], |r| {
                            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                        })?;
                    format!("{cnt}:{max_tid}:{state_len}")
                } else {
                    "0:-1:0".to_owned()
                };
                let fingerprint = format!(
                    "{updated_at}|b:{bandit_sig}|s:{strat_cnt}:{strat_max_id}:{strat_max_ts}|i:{ins_cnt}:{ins_max_id}:{ins_max_ts}|pl:{para_sig}|p:{port_sig}|c:{ceg_sig}|v:{prim_sig}|tpe:{tpe_sig}"
                );
                Ok((rev, total_evals, fingerprint))
            })
            .await
    }

    pub(super) async fn load_with_persistence(
        state_dir: std::path::PathBuf,
        persistence: PersistenceHandle,
        run_id: RunId,
    ) -> Result<Self> {
        let pre_load_stamp = Self::query_db_stamp(&persistence, &run_id)
            .await
            .unwrap_or_default();
        let mut record = persistence
            .get_run(run_id.clone())
            .await?
            .ok_or_else(|| BrachisError::NotFound(format!("run {run_id} not found")))?;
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
        let sql_hs = bandit_states
            .get(HARD_STOP_STATE_KEY)
            .and_then(|v| serde_json::from_value::<HardStopState>(v.clone()).ok());
        let disk_hs = HardStopState::try_load(&run_dir);
        let hard_stops = match (sql_hs, disk_hs) {
            (Some(sql), Some(disk)) => {
                let mut merged = if disk.iterations > sql.iterations {
                    disk.clone()
                } else {
                    sql.clone()
                };
                merged.total_tokens = sql.total_tokens.max(disk.total_tokens);
                merged.total_usd = sql.total_usd.max(disk.total_usd);
                merged.check_token_limit(record.config.max_total_tokens);
                merged
            }
            (Some(sql), None) => sql,
            (None, Some(disk)) => disk,
            (None, None) => HardStopState::default(),
        };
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
        gov.loaded_db_stamp = pre_load_stamp;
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
            states.push((EPROCESS_STATE_KEY.to_owned(), ep.export_json()));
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
        match serde_json::to_value(&self.dns_archive) {
            Ok(v) => states.push((DNS_ARCHIVE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing DominatedNoveltyArchive"),
        }
        match serde_json::to_value(&self.plan_search) {
            Ok(v) => states.push((PLAN_SEARCH_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing PlanSearchTree"),
        }
        if let Some(ref tp) = self.task_profile {
            match serde_json::to_value(tp) {
                Ok(v) => states.push((TASK_PROFILE_KEY.to_owned(), v)),
                Err(err) => tracing::warn!(error = %err, "failed serializing TaskProfile"),
            }
        }
        if let Some(ref sim) = self.last_final_sim {
            match serde_json::to_value(sim) {
                Ok(v) => states.push((FINAL_SIM_KEY.to_owned(), v)),
                Err(err) => {
                    tracing::warn!(error = %err, "failed serializing FinalSimulationReport")
                }
            }
        }
        match serde_json::to_value(&self.true_supernet) {
            Ok(v) => states.push((TRUE_SUPERNET_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing TrueSupernetState"),
        }
        match serde_json::to_value(&self.online_fdr) {
            Ok(v) => states.push((ONLINE_FDR_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing ELondController"),
        }
        match (
            serde_json::to_value(&self.drift_sr),
            serde_json::to_value(&self.drift_cusum),
        ) {
            (Ok(sr), Ok(cusum)) => states.push((
                E_DETECTOR_KEY.to_owned(),
                serde_json::json!({
                    "sr": sr,
                    "cusum": cusum,
                    "anchor_ref_ms": self.anchor_ref_ms,
                    "anchor_champion_id": self.anchor_champion_id.map(|id| id.to_string()),
                }),
            )),
            (Err(err), _) | (_, Err(err)) => {
                tracing::warn!(error = %err, "failed serializing drift detectors");
            }
        }
        match serde_json::to_value(&self.hard_stops) {
            Ok(v) => states.push((HARD_STOP_STATE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing HardStopState"),
        }
        match serde_json::to_value(&self.ada_paradigm_pool) {
            Ok(v) => states.push((ADA_PARADIGM_POOL_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing AdaParadigmPool"),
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
        apply_strategy_parameters(
            &mut self.selector,
            &mut self.archive,
            &mut self.dream_engine,
            &policy,
            &self.config,
        );
        self.strategy = policy.clone();
        self.win = WindowAccum {
            start_iter: self.progress.iteration,
            ..WindowAccum::default()
        };
        let iter = self.progress.iteration;
        if let Some(best) = self.progress.best_score {
            self.window_monitor.reset(best, iter);
        }
        let _verdict = self
            .true_supernet
            .automaton
            .observe_and_monitor("strategy:evolved", true);
        policy
    }
}

fn sqlite_table_exists(conn: &rusqlite::Connection, table: &str) -> Result<bool> {
    let exists: i64 = conn
        .prepare_cached("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?1")?
        .query_row(rusqlite::params![table], |r| r.get(0))?;
    Ok(exists > 0)
}

fn bandit_states_stamp(conn: &rusqlite::Connection, run_id: &RunId) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::fmt::Write as _;

    let mut stmt = conn.prepare_cached(
        "SELECT name, state_json, updated_at FROM bandit_states WHERE run_id = ?1 ORDER BY name ASC",
    )?;
    let mut rows = stmt.query(rusqlite::params![run_id.as_str()])?;
    let mut hasher = Sha256::new();
    let mut count = 0u64;
    while let Some(row) = rows.next()? {
        let name: String = row.get(0)?;
        let state_json: String = row.get(1)?;
        let updated_at: String = row.get(2)?;
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update((state_json.len() as u64).to_le_bytes());
        hasher.update(state_json.as_bytes());
        hasher.update((updated_at.len() as u64).to_le_bytes());
        hasher.update(updated_at.as_bytes());
        count += 1;
    }
    let mut out = String::with_capacity(80);
    write!(out, "{count}:").expect("infallible String fmt");
    for b in hasher.finalize() {
        write!(out, "{b:02x}").expect("infallible String fmt");
    }
    Ok(out)
}

fn synthesis_table_stamp(
    conn: &rusqlite::Connection,
    table: &str,
    run_id: &RunId,
) -> Result<String> {
    if !sqlite_table_exists(conn, table)? {
        return Ok("0:0:".to_owned());
    }
    let sql = format!(
        "SELECT COUNT(*), COALESCE(SUM(length(payload_json)), 0), COALESCE(MAX(updated_at), '') FROM {table} WHERE run_id = ?1"
    );
    let (cnt, sum_len, max_ts): (i64, i64, String) = conn
        .prepare_cached(&sql)?
        .query_row(rusqlite::params![run_id.as_str()], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?;
    Ok(format!("{cnt}:{sum_len}:{max_ts}"))
}

/// Applies persisted or live [`StrategyPolicy`] parameters across selector, archive, and branch grid.
pub(super) fn apply_strategy_parameters(
    selector: &mut UnifiedParentSelector,
    archive: &mut CompositeArchiveIndex,
    dream_engine: &mut DreamEngine,
    policy: &StrategyPolicy,
    config: &EvolutionConfig,
) {
    if !policy.operator_weights.is_empty() {
        selector.set_operator_weights(policy.operator_weights.clone());
    }
    if let Some(strat) = parse_parent_strategy(&policy.name, config) {
        selector.set_strategy(strat);
    }
    if let (Some(&expl), Some(&expt)) = (
        policy.parameters.get("exploration_ratio"),
        policy.parameters.get("exploitation_ratio"),
    ) && expl.is_finite()
        && expt.is_finite()
        && (expl + expt) <= 1.0 + 1e-6
        && expl >= 0.0
        && expt >= 0.0
    {
        selector.set_strategy(crate::selection::ParentStrategyKind::ThreeWayRatio {
            exploration_ratio: expl,
            exploitation_ratio: expt,
        });
    }
    if let Some(&mig) = policy.parameters.get("migration_rate")
        && mig.is_finite()
    {
        archive.set_migration_rate(mig);
    }
    let branch_opt = policy
        .parameters
        .get("branch_count")
        .copied()
        .filter(|v| v.is_finite() && *v >= 1.0)
        .map(|v| v.round() as usize);
    let refine_opt = policy
        .parameters
        .get("refine_count")
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v.round() as usize);
    if branch_opt.is_some() || refine_opt.is_some() {
        dream_engine
            .branch_grid_mut()
            .set_grid_dimensions(branch_opt, refine_opt);
    }
}

/// Bounds `trace_history` to `MAX_TRACE_HISTORY`, keeping seed index `0`, `best_candidate_id`,
/// and the newest entries in original chronological order.
pub(super) fn trim_trace_history(
    history: &mut Vec<Program>,
    best_candidate_id: Option<CandidateId>,
) {
    if history.len() <= MAX_TRACE_HISTORY {
        return;
    }
    let best_idx = best_candidate_id.and_then(|bid| history.iter().position(|p| p.id == bid));
    let mut pinned = vec![0usize];
    if let Some(bi) = best_idx
        && bi != 0
    {
        pinned.push(bi);
    }
    let tail_keep = MAX_TRACE_HISTORY.saturating_sub(pinned.len());
    let tail_start = history.len().saturating_sub(tail_keep);
    let mut keep = Vec::with_capacity(MAX_TRACE_HISTORY);
    for (idx, prog) in history.drain(..).enumerate() {
        if pinned.contains(&idx) || idx >= tail_start {
            keep.push(prog);
        }
    }
    *history = keep;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{AcceptanceState, IslandId};

    fn make_trace_prog(iter: u64) -> Program {
        Program {
            id: CandidateId::new(),
            run_id: RunId::from_slug("trim-unit"),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            generation: 0,
            iteration_found: iter,
            code: String::new(),
            language: "python".to_owned(),
            code_hash: String::new(),
            git_oid: None,
            metrics: BTreeMap::new(),
            features: BTreeMap::new(),
            eval_report: None,
            variation_op: None,
            migrant: false,
            offspring_count: 0,
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
            paradigm: None,
            search_mode: None,
            branch_index: None,
            acceptance: AcceptanceState::Pending,
            tokens_used: None,
            changes_description: None,
            tpe_params: None,
            migrated_from_island: None,
            migration_reason: None,
            metadata: BTreeMap::new(),
            created_at: Utc::now(),
        }
    }

    #[test]
    fn trim_trace_history_pins_seed_champion_and_tail() {
        let total = MAX_TRACE_HISTORY + 100;
        let mut hist: Vec<Program> = (0..total as u64).map(make_trace_prog).collect();
        let seed_id = hist[0].id;
        let best_id = hist[10].id;
        let newest_id = hist[total - 1].id;

        trim_trace_history(&mut hist, Some(best_id));
        assert_eq!(hist.len(), MAX_TRACE_HISTORY);
        assert_eq!(hist[0].id, seed_id);
        assert_eq!(hist[1].id, best_id);
        assert_eq!(hist[MAX_TRACE_HISTORY - 1].id, newest_id);
    }

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            if let Err(err) = std::fs::remove_dir_all(&self.0) {
                tracing::debug!(error = %err, dir = %self.0.display(), "temp dir cleanup skipped");
            }
        }
    }

    #[tokio::test]
    async fn hard_stop_sqlite_anchor_id_and_db_stamp_sync_round_trip() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-recovery-sync-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let _guard = TempDirGuard(dir.clone());
        let cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            run_name: Some("track-c-sync".to_owned()),
            ..EvolutionConfig::default()
        };

        let handle = super::super::EngineHandle::init_run(cfg)
            .await
            .expect("init_run");
        let run_id = handle.run_id().clone();
        assert!(
            !handle.sync_with_db_if_stale().await.expect("initial sync"),
            "fresh run should match its loaded DB stamp"
        );

        let anchor_id = CandidateId::new();
        {
            let mut gov = handle.inner.lock().await;
            gov.anchor_champion_id = Some(anchor_id);
            gov.anchor_ref_ms = Some(12.5);
            let states = gov.collect_persisted_states();
            let ed = states
                .iter()
                .find(|(k, _)| k == E_DETECTOR_KEY)
                .map(|(_, v)| v.clone())
                .expect("e_detector_state persisted");
            gov.persistence
                .upsert_bandit_state(run_id.clone(), E_DETECTOR_KEY, ed)
                .await
                .expect("upsert e_detector_state");
        }

        // Persist budget spend via EngineHandle and verify SQLite + JSON stamp.
        handle.sync_budget_usage(4200, 1.25).await;
        assert!(
            !handle
                .sync_with_db_if_stale()
                .await
                .expect("post-budget sync"),
            "sync_budget_usage should refresh loaded_db_stamp"
        );

        // Corrupt `.evolution_state.json` to prove SQLite wins on reopen.
        let run_dir = dir.join("runs").join("track-c-sync");
        let stale = HardStopState {
            total_tokens: 1,
            total_usd: 0.01,
            ..HardStopState::default()
        };
        stale.save(&run_dir).expect("write stale file");

        let reopened = Governor::open_run(&dir, run_id.clone())
            .await
            .expect("open_run");
        assert_eq!(reopened.hard_stops.total_tokens, 4200);
        assert!((reopened.hard_stops.total_usd - 1.25).abs() < 1e-12);
        assert!((reopened.progress.total_cost_usd - 1.25).abs() < 1e-12);
        assert_eq!(reopened.anchor_champion_id, Some(anchor_id));
        assert_eq!(reopened.anchor_ref_ms, Some(12.5));

        // Simulate an external process committing a newer DB update and verify stale detection.
        let peer_handle = super::super::EngineHandle::open_run(&dir, run_id)
            .await
            .expect("peer open_run");
        peer_handle.sync_budget_usage(9999, 2.5).await;
        assert!(
            handle.sync_with_db_if_stale().await.expect("stale sync"),
            "external DB write must trigger reload"
        );
        let (tokens, cost) = handle.persisted_budget_usage().await;
        assert_eq!(tokens, 9999);
        assert!((cost - 2.5).abs() < 1e-12);
    }

    #[tokio::test]
    async fn track3_db_stamp_in_place_mcts_supernet_usage_drift_and_gap_refresh() {
        use super::super::supernet::SupernetTier;
        use crate::model::{ParadigmAttempt, ParadigmStatus};
        use crate::supernet::{SupernetActionKind, SupernetActionRequest};

        let dir = std::env::temp_dir().join(format!(
            "evolve-track3-regression-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let _guard = TempDirGuard(dir.clone());
        let cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            run_name: Some("track3-reg".to_owned()),
            max_cost_usd: Some(0.50),
            ..EvolutionConfig::default()
        };

        let handle = super::super::EngineHandle::init_run(cfg)
            .await
            .expect("init_run");
        let run_id = handle.run_id().clone();

        // 1. Seed a legacy MctsTree containing JSON null for `best_child_q`, plus an active node.
        let cid = CandidateId::new();
        {
            let mut tree = MctsTree::new(0.5, 1.0, 4);
            let nid = tree.add_child(0, cid, "initial thought", f64::NEG_INFINITY);
            let mut legacy_json = serde_json::to_value(&tree).expect("serialize MctsTree");
            legacy_json["nodes"][0]["best_child_q"] = serde_json::Value::Null;
            legacy_json["nodes"][nid]["best_child_q"] = serde_json::Value::Null;
            handle
                .persistence
                .upsert_bandit_state(run_id.clone(), MCTS_TREE_KEY, legacy_json)
                .await
                .expect("persist legacy mcts");
        }
        let reopened_mcts = Governor::open_run(&dir, run_id.clone())
            .await
            .expect("open_run with legacy null MctsTree");
        assert!(
            reopened_mcts.selector.mcts().is_some(),
            "MctsTree must restore cleanly despite null best_child_q"
        );
        let peer = super::super::EngineHandle::open_run(&dir, run_id.clone())
            .await
            .expect("peer handle");

        // 2. MctsThoughtAlign persists both MCTS_TREE_KEY and TRUE_SUPERNET_KEY.
        let align_receipt = peer
            .execute_supernet_action(SupernetActionRequest {
                action: SupernetActionKind::MctsThoughtAlign,
                run_id: Some(run_id.as_str().to_owned()),
                slot: None,
                payload: serde_json::json!({
                    "candidate_id": cid.to_string(),
                    "thought": "aligned cross-process thought"
                }),
            })
            .await
            .expect("mcts_thought_align");
        assert!(align_receipt.ok, "mcts_thought_align must hit active node");

        // 3. CommitParadigm persists ADA_PARADIGM_POOL_KEY and TRUE_SUPERNET_KEY.
        let attempt = ParadigmAttempt {
            id: uuid::Uuid::now_v7().to_string(),
            run_id: run_id.as_str().to_owned(),
            paradigm: "bitboard_gf2".to_owned(),
            search_mode: None,
            hypothesis: "Replace DFS with Gaussian bitboard elimination".to_owned(),
            candidate_id: Some(cid.to_string()),
            status: ParadigmStatus::Won,
            baseline_score: Some(1.0),
            achieved_score: Some(2.0),
            bottleneck_delta: None,
            failure_reason: None,
            evidence_summary: None,
            created_at: Utc::now(),
        };
        let para_receipt = peer
            .execute_supernet_action(SupernetActionRequest {
                action: SupernetActionKind::CommitParadigm,
                run_id: Some(run_id.as_str().to_owned()),
                slot: None,
                payload: serde_json::to_value(&attempt).expect("serialize attempt"),
            })
            .await
            .expect("commit_paradigm");
        assert!(para_receipt.ok);

        let reopened_after_actions = Governor::open_run(&dir, run_id.clone())
            .await
            .expect("reopen after supernet actions");
        let restored_tree = reopened_after_actions
            .selector
            .mcts()
            .expect("persisted MctsTree");
        let restored_nid = restored_tree
            .node_id_for_candidate(cid)
            .expect("active node present");
        assert_eq!(
            restored_tree.nodes()[restored_nid].algorithm_desc,
            "aligned cross-process thought"
        );
        assert!(
            reopened_after_actions
                .ada_paradigm_pool
                .entries
                .iter()
                .any(|e| e.idea == "bitboard_gf2"),
            "CommitParadigm must persist ADA_PARADIGM_POOL_KEY"
        );
        assert!(
            reopened_after_actions
                .true_supernet
                .automaton
                .pos_counts
                .values()
                .any(|m| m.contains_key("diagnose:ok")),
            "MctsThoughtAlign must persist TRUE_SUPERNET_KEY"
        );

        // 4. query_db_stamp detects same-row-count, same-length in-place bandit_states updates.
        let s1 = Governor::query_db_stamp(&handle.persistence, &run_id)
            .await
            .expect("stamp1");
        handle
            .persistence
            .upsert_bandit_state(
                run_id.clone(),
                "custom_probe",
                serde_json::json!({ "flag": 1 }),
            )
            .await
            .expect("probe 1");
        let s2 = Governor::query_db_stamp(&handle.persistence, &run_id)
            .await
            .expect("stamp2");
        assert_ne!(s1, s2);
        handle
            .persistence
            .upsert_bandit_state(
                run_id.clone(),
                "custom_probe",
                serde_json::json!({ "flag": 2 }),
            )
            .await
            .expect("probe 2");
        let s3 = Governor::query_db_stamp(&handle.persistence, &run_id)
            .await
            .expect("stamp3");
        assert_ne!(
            s2, s3,
            "in-place equal-length bandit_states edit must alter stamp"
        );

        // 5. record_usage persists runs.total_cost_usd and triggers max_cost_usd hard stop.
        let _usage = peer
            .record_usage(super::super::RecordUsageRequest {
                request_id: None,
                usage_id: "u-cost-1".to_owned(),
                source: "external".to_owned(),
                candidate_id: Some(cid),
                attempt_id: None,
                model: Some("test-model".to_owned()),
                input_tokens: Some(100),
                output_tokens: Some(50),
                total_tokens: Some(150),
                actual_cost_usd: Some(0.60),
                list_cost_usd: None,
                cost_basis: None,
                missing_reason: None,
                execution_ms: Some(10),
                credibility: None,
            })
            .await
            .expect("record_usage");
        let run_row = peer
            .persistence
            .get_run(run_id.clone())
            .await
            .expect("get_run")
            .expect("run row exists");
        assert!((run_row.total_cost_usd - 0.60).abs() < 1e-12);
        assert_eq!(run_row.status, "halted");
        assert!(peer.is_halted().await);

        // 6. ASG prefix priors, drift detector non-overwrite of best_score, and gap_ratio_eta refresh.
        {
            let mut gov = reopened_after_actions;
            gov.true_supernet
                .automaton
                .pos_counts
                .entry("init".to_owned())
                .or_default()
                .insert("refine:win".to_owned(), 4.0);
            gov.true_supernet
                .automaton
                .neg_counts
                .entry("init".to_owned())
                .or_default()
                .insert("refine:stag".to_owned(), 1.0);
            let priors = gov.compute_fsm_prefix_priors("init");
            let refine_prior = priors.get("refine").copied().expect("prefix key 'refine'");
            let expected = (5.0_f64 / 2.0_f64).ln().clamp(-2.0, 2.0);
            assert!((refine_prior - expected).abs() < 1e-12);
            assert!(!priors.contains_key("refine:win"));

            // Drift detector must never overwrite progress.best_score.
            gov.config.metrology.enable_drift_detector = true;
            gov.progress.best_score = Some(10.0);
            gov.anchor_ref_ms = Some(10.0);
            gov.anchor_champion_id = Some(cid);
            let mut saw_drift = false;
            for _ in 0..10 {
                if gov.check_baseline_drift_on_commit_for_champion(
                    super::super::supernet_ops::DriftAnchorCheck {
                        paired_baseline_samples: &[14.5, 14.6],
                        candidate_samples: &[],
                        prev_best_id: Some(cid),
                        champion_promoted: false,
                        current_best_id: Some(cid),
                        is_time_metric: true,
                    },
                ) {
                    saw_drift = true;
                }
            }
            assert!(saw_drift, "expected drift recalibration");
            assert_eq!(gov.progress.best_score, Some(10.0));
            assert!(gov.anchor_ref_ms.unwrap() > 14.0);

            // Promoting a faster champion updates task_profile.gap_ratio_eta and saturation reason.
            gov.task_profile = Some(super::super::supernet::TaskProfile {
                incumbent_steady_ms: Some(1665.5),
                target_steady_ms: Some(50.0),
                gap_ratio_eta: Some(33.31),
                supernet_tier: SupernetTier::ConceptDiscovery,
                notes: vec!["gap_ratio_eta=33.31x routed to concept_discovery".to_owned()],
                ..Default::default()
            });
            gov.adaptive_arch.saturation.valid_evals_since_champion = 4;
            gov.adaptive_arch.saturation.reason =
                "gap_ratio_eta=33.31x > 1.35x: algorithm gap remains open".to_owned();
            gov.update_true_supernet_on_commit(super::super::supernet_ops::SupernetCommitUpdate {
                slot: 0,
                parent_id: None,
                child_id: cid,
                op_used: None,
                supernet_context: None,
                paradigm_label: "test",
                compile_tax_pct: 5.0,
                bitwise_density: 0.2,
                accepted: true,
                champion_promoted: true,
                improved_parent: true,
                novel_niche: false,
                valid_measurement: true,
                rel_gain: 0.5,
                cost_usd: 0.01,
                runtime_ms: 46.76,
                pregate_rejected: false,
            });
            let tp = gov.task_profile.as_ref().expect("task_profile present");
            assert!((tp.gap_ratio_eta.unwrap() - (46.76 / 50.0)).abs() < 1e-6);
            assert_eq!(tp.supernet_tier, SupernetTier::LockDefense);
            assert!(
                !gov.adaptive_arch.saturation.reason.contains("33.31"),
                "stale eta must not linger in saturation.reason: {}",
                gov.adaptive_arch.saturation.reason
            );
        }
    }

    #[tokio::test]
    async fn sync_budget_usage_enforces_max_cost_preserves_terminal_status_and_tracks_tpe_stamp() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-track-c-budget-tpe-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let _guard = TempDirGuard(dir.clone());
        let cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            max_cost_usd: Some(5.0),
            run_name: Some("budget-tpe".to_owned()),
            ..EvolutionConfig::default()
        };
        let handle = super::super::EngineHandle::init_run(cfg)
            .await
            .expect("init_run");
        let (run_id, persistence) = {
            let gov = handle.inner.lock().await;
            (gov.run_id().clone(), gov.persistence.clone())
        };

        // 1. Preserve "completed" and "paused" terminal/non-running statuses when below budget cap.
        for preserved in ["completed", "paused"] {
            let mut rec = persistence
                .get_run(run_id.clone())
                .await
                .expect("get_run")
                .expect("run exists");
            rec.status = preserved.to_owned();
            persistence.upsert_run(rec).await.expect("set status");
            handle.sync_budget_usage(100, 1.0).await;
            let after = persistence
                .get_run(run_id.clone())
                .await
                .expect("get_run")
                .expect("run exists");
            assert_eq!(
                after.status, preserved,
                "sync_budget_usage must preserve {preserved} status"
            );
        }

        // 2. query_db_stamp must reflect tpe_trials insert and state update.
        let stamp_before = Governor::query_db_stamp(&persistence, &run_id)
            .await
            .expect("stamp before tpe");
        assert!(stamp_before.2.contains("|tpe:0:-1:0"));
        persistence
            .upsert_tpe_trial(
                run_id.clone(),
                crate::model::TpeTrial {
                    trial_id: 0,
                    params: BTreeMap::new(),
                    score: None,
                    state: crate::model::EvalStatus::Pending,
                },
                None,
            )
            .await
            .expect("insert tpe trial");
        let stamp_inserted = Governor::query_db_stamp(&persistence, &run_id)
            .await
            .expect("stamp after tpe insert");
        assert_ne!(stamp_before, stamp_inserted);
        assert!(stamp_inserted.2.contains("|tpe:1:0:7"));

        persistence
            .upsert_tpe_trial(
                run_id.clone(),
                crate::model::TpeTrial {
                    trial_id: 0,
                    params: BTreeMap::new(),
                    score: Some(1.0),
                    state: crate::model::EvalStatus::TimedOut,
                },
                None,
            )
            .await
            .expect("update tpe trial");
        let stamp_updated = Governor::query_db_stamp(&persistence, &run_id)
            .await
            .expect("stamp after tpe update");
        assert_ne!(stamp_inserted, stamp_updated);
        assert!(stamp_updated.2.contains("|tpe:1:0:9"));

        // 3. Exceeding max_cost_usd trips hard stop and transitions run status to "halted".
        handle.sync_budget_usage(150, 5.0).await;
        let halted_rec = persistence
            .get_run(run_id.clone())
            .await
            .expect("get_run")
            .expect("run exists");
        assert_eq!(halted_rec.status, "halted");
        let inner = handle.inner.lock().await;
        assert!(inner.hard_stops.halted);
        assert!(
            inner
                .hard_stops
                .halt_reason
                .as_deref()
                .is_some_and(|r| r.contains("max_cost_usd reached"))
        );
    }

    #[tokio::test]
    async fn drift_guard_skips_dimensionless_maximize_scores() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-track-c-drift-guard-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let _guard = TempDirGuard(dir.clone());
        let mut cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir,
            ..EvolutionConfig::default()
        };
        cfg.metrology.enable_drift_detector = true;
        let mut gov = Governor::init_run(cfg).await.expect("init_run");
        let cid = CandidateId::new();

        let score_only = crate::model::MeasurementTensor {
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 0.92)]),
            paired_baseline_samples: vec![0.85, 0.86],
            runtime_ms: None,
            ..Default::default()
        };
        assert!(!super::super::supernet_ops::has_time_dimensioned_metric(
            &score_only
        ));
        assert!(!gov.check_baseline_drift_on_commit_for_champion(
            super::super::supernet_ops::DriftAnchorCheck {
                paired_baseline_samples: &score_only.paired_baseline_samples,
                candidate_samples: &[],
                prev_best_id: Some(cid),
                champion_promoted: false,
                current_best_id: Some(cid),
                is_time_metric: false,
            }
        ));
        assert!(
            gov.anchor_ref_ms.is_none(),
            "dimensionless score evaluator must not populate anchor_ref_ms"
        );

        let timed = crate::model::MeasurementTensor {
            scalar_scores: BTreeMap::from([("net_cpu_us".to_owned(), 1200.0)]),
            ..Default::default()
        };
        assert!(super::super::supernet_ops::has_time_dimensioned_metric(
            &timed
        ));
    }
}
