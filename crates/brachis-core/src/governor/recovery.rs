//! Unified governor assembly, initialization, and SQLite restart recovery (`open_run`).

#[path = "persistence_codec.rs"]
mod persistence_codec;
#[cfg(test)]
#[path = "recovery_tests.rs"]
mod recovery_tests;

use std::collections::BTreeMap;
use std::path::Path;

use chrono::{DateTime, Utc};

use crate::archive::{CompositeArchiveIndex, MctsTree};
use crate::code::novelty::canonical_candidate_text;
use crate::code::{MergeTracker, NoveltyIndex};
use crate::config::EvolutionConfig;
use crate::dream::DreamEngine;
use crate::error::{BrachisError, Result};
use crate::eval::{
    CompositeGate, HardScalarRatchet, InfoClockEProcess, NullModelAblationGate,
    StatisticalPromoteGate, YardstickRegistry,
};
#[cfg(test)]
use crate::model::Program;
use crate::model::{CandidateId, EvalStatus, GlobalProgress, IslandScope, RunId, StrategyPolicy};
use crate::selection::{
    AdaEvolveController, ParadigmScheduler, RhaiPolicySandbox, UnifiedParentSelector, WindowMonitor,
};
use crate::storage::actor::{PersistenceConfig, PersistenceHandle};
use crate::storage::blobs::sanitize_segment;
use crate::traits::ArchiveIndex;

use super::Governor;
use super::adaptive_arch::AdaptiveArchController;
use super::branches::build_workspace_if_git;
use super::eval_plan::default_evaluator_from_config;
use super::invalidation::{MEASUREMENT_TRUST_KEY, MeasurementTrustState};
use super::presets::{build_scheduler, preset_profile};
use super::synthesis::{
    DEFAULT_COUNTEREXAMPLE_CAPACITY, inspect_evaluator_file, restore_counterexamples,
    restore_portfolio, restore_primitive_bank,
};
use super::two_stage_promote::{
    CONFIRM_QUEUE_STATE_KEY, ConfirmPromotionQueue, DEFAULT_CONFIRM_QUEUE_CAPACITY,
};
#[cfg(test)]
use super::types::MAX_TRACE_HISTORY;
use super::types::{
    ACTIVE_TICKETS_KEY, ADA_PARADIGM_POOL_KEY, ADAEVOLVE_STATE_KEY, ADAPTIVE_ARCH_KEY,
    ADAPTIVE_BOLTZMANN_KEY, DNS_ARCHIVE_KEY, DREAM_ENGINE_KEY, E_DETECTOR_KEY, EPROCESS_STATE_KEY,
    FAST_PROXY_YARDSTICK, FINAL_SIM_KEY, FailedAttemptSummary, GATE_RECEIPTS_STATE_KEY,
    GovernorAssembly, HARD_STOP_STATE_KEY, HardStopState, IssuedTicket, LEXICASE_STATE_KEY,
    MAX_RECENT_FAILURES, MCTS_TREE_KEY, MERGE_TRACKER_KEY, ONLINE_FDR_KEY, PARADIGM_SCHEDULER_KEY,
    PHASE_BREAKDOWN_KEY, PLAN_SEARCH_KEY, SCHEDULER_STATE_KEY, SOFT_GATE_STATE_KEY,
    TASK_PROFILE_KEY, TRUE_SUPERNET_KEY, WINDOW_MONITOR_KEY, WindowAccum, YARDSTICK_STATE_KEY,
};

pub(super) use self::persistence_codec::{
    apply_strategy_parameters, program_primary_score, slim_program_for_trace, trim_trace_history,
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
        if let Some(ref warn) = profile.island_budget.warning {
            tracing::warn!(%warn, "island budget mismatch");
        }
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
        let mut best_observed: Option<(f64, CandidateId)> = None;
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
                if let Some(sc) = prog
                    .eval_report
                    .as_ref()
                    .filter(|r| r.status == EvalStatus::Passed)
                    .and_then(|r| r.primary_score)
                    .filter(|s| s.is_finite())
                    && best_observed.is_none_or(|(b, _)| sc > b)
                {
                    best_observed = Some((sc, prog.id));
                }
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
            let is_uneval_seed = prog
                .eval_report
                .as_ref()
                .is_some_and(|r| super::acceptance::is_unevaluated_seed(&prog, r))
                || (prog.variation_op == Some(crate::model::VariationOpKind::Seed)
                    && prog.acceptance == crate::model::AcceptanceState::Pending
                    && prog.eval_report.is_none());
            if is_uneval_seed {
                let key = (prog.iteration_found, prog.created_at);
                if earliest_key.is_none_or(|ek| key < ek) {
                    earliest_key = Some(key);
                    seed_candidate_id = Some(prog.id);
                }
                continue;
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
        let search_spine: super::search_spine::SearchSpine = bandit_states
            .get(super::search_spine::SEARCH_SPINE_STATE_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let online_fdr: crate::eval::ELondController = bandit_states
            .get(ONLINE_FDR_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_else(|| {
                crate::eval::ELondController::new(crate::eval::ELondConfig {
                    alpha: config.metrology.online_fdr_alpha,
                    mode: config.metrology.online_fdr_mode,
                    ..crate::eval::ELondConfig::default()
                })
            });
        let soft_gate_schedule: crate::eval::EpsilonSchedule = bandit_states
            .get(SOFT_GATE_STATE_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let gate_receipts: Vec<super::gate_receipt::GateReceipt> = bandit_states
            .get(GATE_RECEIPTS_STATE_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let last_gate_margins = gate_receipts
            .last()
            .map(|r| r.soft_margins.clone())
            .unwrap_or_default();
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
        let best_score_hint = progress_override.as_ref().and_then(|p| p.best_score);
        let confirm_queue: ConfirmPromotionQueue = bandit_states
            .get(CONFIRM_QUEUE_STATE_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_else(|| {
                ConfirmPromotionQueue::reconstruct_from_archive(
                    archive.all_programs(),
                    best_score_hint,
                    DEFAULT_CONFIRM_QUEUE_CAPACITY,
                )
            });

        let mut progress = progress_override.unwrap_or_else(|| GlobalProgress {
            run_id: run_id.clone(),
            iteration: 0,
            max_iterations: config.max_iterations,
            total_evaluations: 0,
            accepted_count: 0,
            rejected_count: 0,
            best_score: None,
            best_candidate_id: None,
            best_observed_score: None,
            best_observed_candidate_id: None,
            baseline_score: None,
            stagnation_steps: 0,
            total_cost_usd: 0.0,
            islands: archive.populations(),
        });
        if let Some((obs_sc, obs_id)) = best_observed
            && progress.best_observed_score.is_none_or(|b| obs_sc > b)
        {
            progress.best_observed_score = Some(obs_sc);
            progress.best_observed_candidate_id = Some(obs_id);
        }
        if let Some(best_sc) = progress.best_score
            && progress.best_observed_score.is_none_or(|b| best_sc > b)
        {
            progress.best_observed_score = Some(best_sc);
            progress.best_observed_candidate_id = progress.best_candidate_id;
        }

        Ok(Self {
            config,
            run_id,
            profile,
            persistence,
            workspace,
            archive,
            selector,
            scheduler,
            confirm_queue,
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
            search_spine,
            online_fdr,
            soft_gate_schedule,
            last_gate_margins,
            gate_receipts,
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

    pub(super) async fn load_with_persistence(
        state_dir: std::path::PathBuf,
        persistence: PersistenceHandle,
        run_id: RunId,
    ) -> Result<Self> {
        Self::load_with_persistence_mode(state_dir, persistence, run_id, false).await
    }

    async fn load_with_persistence_mode(
        state_dir: std::path::PathBuf,
        persistence: PersistenceHandle,
        run_id: RunId,
        authoritative_db: bool,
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
        let hard_stops = if authoritative_db {
            match sql_hs {
                Some(sql) => sql,
                None => HardStopState {
                    iterations: record.iteration,
                    consecutive_failures: 0,
                    plateau_best: record.best_score,
                    stagnation_steps: record.stagnation_steps,
                    total_usd: record.total_cost_usd,
                    total_tokens: 0,
                    halted: record.status == "halted",
                    halt_reason: (record.status == "halted")
                        .then(|| "restored halted state".to_owned()),
                },
            }
        } else {
            let disk_hs = HardStopState::try_load(&run_dir);
            match (sql_hs, disk_hs) {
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
            }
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
            best_observed_score: record.best_score,
            best_observed_candidate_id: record.best_candidate_id,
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

    /// Authoritatively reloads the live [`Governor`] from SQLite (e.g., after restoring a full
    /// run snapshot during rollback), synchronizing on-disk `.evolution_state.json` and the
    /// Git `refs/evo/accepted` pointer with the restored SQLite state.
    pub(super) async fn reload_from_committed_db_authoritative(&mut self) -> Result<()> {
        let saved_eval = self.evaluator.clone();
        let saved_uses_default = self.uses_default_evaluator;
        let mut reloaded = Self::load_with_persistence_mode(
            self.config.state_dir.clone(),
            self.persistence.clone(),
            self.run_id.clone(),
            true,
        )
        .await?;
        reloaded.evaluator = saved_eval;
        reloaded.uses_default_evaluator = saved_uses_default;
        if let Err(err) = reloaded.hard_stops.save(&reloaded.run_dir()) {
            tracing::warn!(error = %err, "failed syncing HardStopState file after authoritative DB reload");
        }
        if let Some(ws) = reloaded.workspace.as_ref() {
            if let Some(oid) = reloaded.git_accepted_oid.as_ref() {
                if let Err(err) = ws.promote_accepted(oid, None) {
                    tracing::warn!(
                        error = %err,
                        oid = %oid.as_str(),
                        "failed restoring refs/evo/accepted during authoritative DB reload"
                    );
                }
            } else if ws.accepted_oid().ok().flatten().is_some() {
                match std::process::Command::new("git")
                    .current_dir(ws.repo_dir())
                    .args(["update-ref", "-d", crate::workspace::ACCEPTED_REF])
                    .output()
                {
                    Ok(out) if !out.status.success() => {
                        let stderr = String::from_utf8_lossy(&out.stderr);
                        tracing::warn!(
                            stderr = %stderr.trim(),
                            "failed clearing stale refs/evo/accepted during rollback reload"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "failed spawning git update-ref -d during rollback reload"
                        );
                    }
                    Ok(_) => {}
                }
            }
        }
        if let Ok(stamp) = Self::query_db_stamp(&reloaded.persistence, &reloaded.run_id).await {
            reloaded.loaded_db_stamp = stamp;
        }
        *self = reloaded;
        Ok(())
    }
}
