//! Post-commit telemetry, meta-hooks (island/operator bandits, AdaEvolve, DNS, Dream-RSI,
//! Final-regime simulation, adaptive regime reconciliation, PES summary, TrueSupernet updates,
//! migrations, auto usage ledger recording), and steady-time extraction helpers.

use std::collections::BTreeMap;

use chrono::Utc;

use crate::archive::AdmissionPreview;
use crate::dream::{DirectionAttempt, OutcomeClass, TraceNode, normalize_direction_id};
use crate::error::{BrachisError, Result};
use crate::eval::final_sim::FinalSimulationReport;
use crate::model::{
    AcceptanceLayers, ArmOutcome, CandidateId, EvalReport, EvalStatus, GitOid, MigrationMove,
    PreGateVerdict, Program, SearchMode, SelectionPlan,
};
use crate::storage::actor::PersistedMigrant;
use crate::storage::sqlite::MapEliteCellRow;
use crate::traits::{ArchiveIndex, ParentSelector};

use super::Governor;
use super::adaptive_arch::{
    IslandRole, PesSummaryDto, RegimeSignals, SaturationAdvice, compute_instance_cost_cv,
    estimate_bitwise_density,
};
use super::recovery::program_primary_score;
use super::types::ProposalCommitMeta;

/// Inputs for running post-acceptance telemetry, scheduler, Dream-RSI, and supernet meta-hooks.
pub(super) struct CommitMetaHooksInput<'a> {
    pub(super) program: &'a Program,
    pub(super) report: &'a EvalReport,
    pub(super) pre_gate: &'a PreGateVerdict,
    pub(super) acceptance: &'a AcceptanceLayers,
    pub(super) meta: ProposalCommitMeta,
    pub(super) parent_score: Option<f64>,
    pub(super) prev_best: Option<f64>,
    pub(super) preview: Option<AdmissionPreview>,
    pub(super) active_branch_dir: Option<String>,
    pub(super) git_oid: Option<GitOid>,
    pub(super) island_role: IslandRole,
    pub(super) is_pregate_rejected: bool,
    pub(super) is_artifact_retest: bool,
    pub(super) accepted: bool,
    pub(super) champion_promoted: bool,
    pub(super) stepping_stone_progress: bool,
    pub(super) cost: f64,
    pub(super) next_iter: u64,
    pub(super) bound_ticket_id: Option<String>,
    pub(super) bound_supernet_op: Option<crate::supernet::OperatorNode>,
    pub(super) bound_supernet_slot: Option<usize>,
    pub(super) bound_supernet_context: Option<crate::supernet::SupernetContext>,
}

/// Outputs produced by [`Governor::run_post_commit_meta_hooks`].
pub(super) struct CommitMetaHooksOutput {
    pub(super) pes_summary: PesSummaryDto,
    pub(super) final_sim: Option<FinalSimulationReport>,
    pub(super) roi_ms_per_usd: Option<f64>,
    pub(super) portfolio_specialists_sync: Option<Vec<(String, serde_json::Value)>>,
    pub(super) migrations: Vec<MigrationMove>,
    pub(super) migrated_programs: Vec<PersistedMigrant>,
}

struct PesSummaryContext<'a> {
    program: &'a Program,
    report: &'a EvalReport,
    parent_score: Option<f64>,
    prev_best: Option<f64>,
    is_pregate_rejected: bool,
    accepted: bool,
    champion_promoted: bool,
    lineage_weight: f64,
    island_role: IslandRole,
    compile_tax_pct: Option<f64>,
    next_iter: u64,
}

impl Governor {
    /// Updates bandits, AdaEvolve, DNS, WindowMonitor, ParadigmScheduler, Dream-RSI,
    /// selector/MCTS, Final-regime simulation, AdaptiveArchController, TrueSupernet, and migrations.
    pub(super) fn run_post_commit_meta_hooks(
        &mut self,
        input: CommitMetaHooksInput<'_>,
    ) -> Result<CommitMetaHooksOutput> {
        let CommitMetaHooksInput {
            program,
            report,
            pre_gate,
            acceptance,
            meta,
            parent_score,
            prev_best,
            preview,
            active_branch_dir,
            git_oid,
            island_role,
            is_pregate_rejected,
            is_artifact_retest,
            accepted,
            champion_promoted,
            stepping_stone_progress,
            cost,
            next_iter,
            bound_ticket_id,
            bound_supernet_op,
            bound_supernet_slot,
            bound_supernet_context,
        } = input;

        // Layer 1 feeds bandits cleanly: valid measurements NEVER go to update_failed,
        // and PreGate rejections / same-artifact retests / migrants do not distort bandit rewards.
        if !program.migrant && !is_pregate_rejected && !is_artifact_retest {
            self.scheduler.update(
                &program.island_id,
                &ArmOutcome {
                    reward: report.primary_score.unwrap_or(0.0),
                    success: acceptance.valid_measurement,
                    parent_baseline: parent_score.or(self.progress.baseline_score),
                    cost,
                    latency_ms: report.duration_ms,
                    iteration: next_iter,
                    metadata: BTreeMap::new(),
                },
            );
            self.record_island_eval_count(program);
        }
        if !program.migrant
            && self.profile.enable_adaevolve
            && acceptance.valid_measurement
            && let Some(score) = report.primary_score.filter(|s| s.is_finite())
        {
            self.adaevolve.record_evaluation_anchored(
                program.island_id,
                score,
                self.progress.best_score,
                champion_promoted || self.progress.best_score.is_none(),
            );
            let mut bdims = vec![
                program.metrics.get("code_bytes").copied().unwrap_or(0.0),
                estimate_bitwise_density(&program.code),
                report.measurements.compile_tax_ms.unwrap_or(0.0),
                report.measurements.runtime_ms.unwrap_or(0.0),
            ];
            for &v in report.measurements.per_instance_cost_ms.values().take(4) {
                if v.is_finite() {
                    bdims.push(v);
                }
            }
            if let Ok(bv) = crate::archive::BehaviorVector::new(bdims) {
                self.dns_archive.upsert(crate::archive::DnsEntry {
                    id: program.id,
                    fitness: score,
                    behavior: bv,
                    lineage_tag: program.paradigm.clone(),
                });
            }
            if self.adaevolve.should_spawn_island()
                && self.archive.num_islands() < self.archive.islands().max_islands()
            {
                let seeds = self.dns_archive.select_fission_seeds(3, &[]);
                let new_id = self.archive.spawn_island_seeded(next_iter, &seeds);
                self.adaevolve.record_spawn();
                let _added = self.adaevolve.add_island();
                while self.adaevolve.island_count() < self.archive.num_islands() {
                    let _extra = self.adaevolve.add_island();
                }
                self.scheduler
                    .add_arm(new_id, format!("island-{}", new_id.index()));
            }
        }
        if self.profile.enable_window_monitor
            && let Some(best) = self.progress.best_score
        {
            self.window_monitor.record(best);
        }

        // Paradigm scheduler + phase breakdown + Dream-RSI catalog & branch grid updates.
        let has_breakdown = !report.measurements.phase_breakdown_ms.is_empty();
        if !matches!(pre_gate, PreGateVerdict::Reject { .. })
            && acceptance.valid_measurement
            && report.status != EvalStatus::Rejected
        {
            self.paradigm_scheduler.observe_eval(
                meta.search_mode,
                prev_best,
                report.primary_score,
                accepted,
                has_breakdown,
            );
        }
        if meta.search_mode == Some(SearchMode::MergeSpecialists) {
            let pair_ids = match (program.parent_id, program.secondary_parent_ids.first()) {
                (Some(pid), Some(&sec_id)) => Some((pid, sec_id)),
                _ => self
                    .find_specialist_pair()
                    .map(|p| (p.primary_id, p.secondary_id)),
            };
            if let Some((pid, sec_id)) = pair_ids {
                self.paradigm_scheduler.mark_pair_attempted(pid, sec_id);
                if accepted {
                    self.paradigm_scheduler.mark_pair_merged(pid, sec_id);
                }
            }
        }
        if has_breakdown
            && (champion_promoted || (accepted && self.active_phase_breakdown_ms.is_empty()))
        {
            self.active_phase_breakdown_ms = report.measurements.phase_breakdown_ms.clone();
            self.active_compile_tax_ms = report.measurements.compile_tax_ms;
        }
        if !is_pregate_rejected && let Some(bidx) = program.branch_index {
            self.dream_engine.branch_grid_mut().record_branch_eval(
                bidx,
                program.id,
                report.primary_score,
                accepted,
                champion_promoted,
                git_oid,
            );
        }
        let mut target_directions = Vec::<String>::new();
        if let Some(ref dir_name) = program.paradigm {
            target_directions.push(dir_name.clone());
        }
        if let Some(ref branch_dir) = active_branch_dir {
            let norm_branch = normalize_direction_id(branch_dir);
            if !target_directions
                .iter()
                .any(|d| normalize_direction_id(d) == norm_branch)
            {
                target_directions.push(branch_dir.clone());
            }
        }
        let valid_score = acceptance
            .valid_measurement
            .then_some(report.primary_score)
            .flatten()
            .filter(|s| s.is_finite());
        let improved_parent = parent_score.zip(valid_score).is_some_and(|(ps, s)| s > ps);
        let outcome_class = if is_pregate_rejected {
            OutcomeClass::PreGateRejected
        } else {
            OutcomeClass::classify(
                acceptance.valid_measurement,
                report.error_message.as_deref(),
                champion_promoted || improved_parent,
            )
        };
        if !is_pregate_rejected && !is_artifact_retest && !target_directions.is_empty() {
            let branch_idx = program
                .branch_index
                .unwrap_or_else(|| program.island_id.index());
            let step = self
                .dream_engine
                .branch_grid()
                .get(branch_idx)
                .map_or(next_iter as usize, |s| s.refine_step);
            for dir_name in target_directions {
                self.dream_engine
                    .catalog_mut()
                    .record_attempt(&DirectionAttempt {
                        attempt_id: program.id.to_string(),
                        direction_id: dir_name.clone(),
                        mechanism: meta.rationale.clone().unwrap_or(dir_name),
                        branch: branch_idx,
                        step,
                        outcome_class,
                        score: valid_score,
                        improved_over_parent: improved_parent,
                        improved_over_best: champion_promoted,
                        evidence: report.error_message.clone().unwrap_or_default(),
                    });
            }
        }
        let live_branch = program
            .branch_index
            .unwrap_or_else(|| program.island_id.index());
        let live_attempt = self
            .dream_engine
            .live_env()
            .trace()
            .nodes
            .iter()
            .filter(|n| n.branch == live_branch)
            .count();
        let live_parent =
            (live_attempt > 0).then(|| format!("b{live_branch}_a{}", live_attempt - 1));
        let live_passed = acceptance.valid_measurement;
        let live_score = if live_passed {
            report
                .primary_score
                .filter(|s| s.is_finite())
                .unwrap_or(0.0)
        } else {
            0.0
        };
        if !is_artifact_retest {
            self.dream_engine.record_live_evaluation(TraceNode {
                id: format!("b{live_branch}_a{live_attempt}"),
                branch: live_branch,
                seq: self.trace_history.len().saturating_sub(1),
                attempt: live_attempt,
                parent_id: live_parent,
                score: live_score,
                valid: live_passed && !is_pregate_rejected,
                evaluated: !is_pregate_rejected,
                outcome_class,
                direction_id: program.paradigm.clone(),
                mechanism: meta.rationale.clone().unwrap_or_default(),
                tags: Vec::new(),
                cost_usd: cost,
            });
        }

        // Consolidate Dream-RSI traces and reformulate primitive bank off the per-eval hot-path
        // on explicit/periodic epoch boundaries only.
        let trace_cadence =
            (self.config.dream.branch_width * self.config.dream.refine_steps.max(1)).max(4) as u64;
        if self.config.dream.enable_dream_replay
            && self.progress.total_evaluations > 0
            && self
                .progress
                .total_evaluations
                .is_multiple_of(trace_cadence)
            && self.trace_history.len() >= 2
            && let Err(err) = self.consolidate_dream(self.config.dream.shared_pool_enabled())
        {
            tracing::warn!(error = %err, "periodic consolidate_dream failed");
        }

        // Observe in selector (updates MCTS tree using typed mcts_node_id).
        let mut prompt_context = BTreeMap::new();
        if let Some(nid) = meta.mcts_node_id {
            prompt_context.insert("mcts_node_id".to_owned(), serde_json::json!(nid));
        }
        if let Some(th) = meta.thought.or_else(|| {
            program
                .metadata
                .get("thought")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        }) {
            prompt_context.insert("thought".to_owned(), serde_json::Value::String(th));
        }
        self.selector.observe(
            &SelectionPlan {
                island_id: program.island_id,
                parent_id: program.parent_id,
                inspirations: Vec::new(),
                secondary_parents: program.secondary_parent_ids.clone(),
                variation_op: meta.variation_op,
                prompt_context,
                tpe_trial: meta.tpe_trial,
                strategy_id: Some(self.strategy.id.clone()),
                mcts_node_id: meta.mcts_node_id,
                branch_index: program.branch_index,
                heterogeneous_genesis: false,
                operator_weights: BTreeMap::new(),
            },
            report,
        );

        let lineage_weight = if acceptance.valid_measurement
            && let Some(score) = report.primary_score.filter(|s| s.is_finite())
        {
            self.selector.boltzmann_state_mut().update_lineage_weight(
                program.id,
                program.parent_id,
                score,
                parent_score.or(prev_best),
                next_iter,
                self.config.max_iterations,
            )
        } else {
            self.selector.boltzmann_state().lineage_weight(program.id)
        };

        let rel_champion_gain = match (champion_promoted, report.primary_score, prev_best) {
            (true, Some(sc), Some(pb)) if sc.is_finite() && pb.is_finite() => {
                (sc - pb) / pb.abs().max(1.0)
            }
            _ => 0.0,
        };
        let valid_total = self
            .trace_history
            .iter()
            .filter(|p| {
                !p.migrant
                    && p.eval_report
                        .as_ref()
                        .is_some_and(|r| r.status == EvalStatus::Passed)
            })
            .count() as u64;
        let final_sim = self
            .config
            .metrology
            .final_regime
            .as_ref()
            .and_then(|spec| {
                let rt_ms = report.measurements.runtime_ms.filter(|v| *v > 0.0)?;
                let compile_ms = report
                    .measurements
                    .compile_tax_ms
                    .or(self.active_compile_tax_ms)
                    .unwrap_or(rt_ms * 0.25)
                    .min(rt_ms);
                let n_inst = spec.dev_instances_per_file.max(1) as f64;
                let solve_per_inst = ((rt_ms - compile_ms).max(0.0)) / n_inst;
                let code_bytes = program
                    .metrics
                    .get("code_bytes")
                    .copied()
                    .unwrap_or(program.code.len() as f64) as usize;
                Some(crate::eval::simulate_final_regime(
                    spec,
                    crate::eval::DecomposedTiming {
                        compile_load_ms_per_proc: compile_ms,
                        solve_ms_per_instance: solve_per_inst,
                        source_bytes: code_bytes,
                    },
                    self.config.metrology.rival_steady_ms,
                    self.config.metrology.rival_submitted_earlier,
                ))
            });
        let prev_final_sim = self.last_final_sim.clone();
        if let Some(ref sim) = final_sim
            && (champion_promoted || self.last_final_sim.is_none())
        {
            self.last_final_sim = Some(sim.clone());
        }
        let gap_ratio_eta = self
            .task_profile
            .as_ref()
            .and_then(|tp| tp.gap_ratio_eta)
            .or_else(|| {
                super::supernet::compute_gap_ratio_eta(
                    self.last_final_sim.as_ref().map(|s| s.est_cloud_dev_ms),
                    self.config.metrology.rival_steady_ms,
                )
            });
        let roi_ms_per_usd = match (final_sim.as_ref(), prev_final_sim.as_ref(), meta.cost_usd) {
            (Some(cur), Some(base), cost_opt) if champion_promoted => {
                super::attribution::compute_roi_ms_per_usd(
                    base.est_cloud_final_ms - cur.est_cloud_final_ms,
                    cost_opt.or(report.measurements.cost_usd),
                )
            }
            _ => None,
        };
        self.adaptive_arch
            .update_saturation(super::adaptive_arch::SaturationUpdateInput {
                valid_measurement: acceptance.valid_measurement,
                champion_promoted,
                stepping_stone_progress,
                pregate_rejected: is_pregate_rejected,
                rel_champion_gain,
                total_evaluations: self.progress.total_evaluations,
                valid_total,
                patience: self
                    .config
                    .early_stopping_patience
                    .unwrap_or(self.config.adaptive_arch.saturation_patience),
                gap_ratio_eta,
                final_win_prob: self.last_final_sim.as_ref().and_then(|s| s.final_win_prob),
                marginal_eval_cost_usd: cost,
                rival_submitted_earlier: self.config.metrology.rival_submitted_earlier,
            });

        let portfolio_specialists_sync = if acceptance.valid_measurement && !is_artifact_retest {
            self.record_portfolio_member_if_gained(program, report, champion_promoted)
        } else {
            None
        };

        if acceptance.valid_measurement
            && !report.measurements.phase_breakdown_ms.is_empty()
            && (champion_promoted || self.active_phase_breakdown_ms.is_empty())
        {
            self.active_phase_breakdown_ms = report.measurements.phase_breakdown_ms.clone();
            if report.measurements.compile_tax_ms.is_some() {
                self.active_compile_tax_ms = report.measurements.compile_tax_ms;
            }
        }
        let (phase_src, compile_src) =
            if acceptance.valid_measurement && !report.measurements.phase_breakdown_ms.is_empty() {
                (
                    &report.measurements.phase_breakdown_ms,
                    report.measurements.compile_tax_ms,
                )
            } else {
                (&self.active_phase_breakdown_ms, self.active_compile_tax_ms)
            };
        let (_, live_compile_tax_pct) =
            crate::selection::compute_amdahl_attribution(phase_src, compile_src);
        let eval_summary = self.portfolio.evaluate();
        let inst_costs = crate::governor::collect_instance_costs(report).unwrap_or_default();
        let bitwise_density = estimate_bitwise_density(&program.code);
        let active_param_keys: Option<Vec<&String>> = program
            .tpe_params
            .as_ref()
            .filter(|m| !m.is_empty())
            .map(|m| m.keys().collect());
        let window_floor = next_iter.saturating_sub(12);
        let window_valid_param_trials = self
            .archive
            .all_programs()
            .filter(|p| {
                !p.migrant
                    && p.iteration_found >= window_floor
                    && p.eval_report
                        .as_ref()
                        .is_some_and(|r| r.status == EvalStatus::Passed)
                    && (p.tpe_params.as_ref().is_some_and(|tp| {
                        !tp.is_empty()
                            && active_param_keys
                                .as_ref()
                                .is_none_or(|ak| &tp.keys().collect::<Vec<_>>() == ak)
                    }) || p.metadata.contains_key("tpe_trial_id"))
            })
            .count()
            + usize::from(
                !accepted
                    && acceptance.valid_measurement
                    && (meta.auto_tpe_id.is_some()
                        || program.tpe_params.as_ref().is_some_and(|m| !m.is_empty())),
            );

        let regime_signals = RegimeSignals {
            iteration: next_iter,
            compile_tax_pct: live_compile_tax_pct,
            per_instance_count: eval_summary.instance_count.max(inst_costs.len()),
            vbs_gap_ratio: eval_summary.vbs_gap_ratio,
            instance_cost_cv: compute_instance_cost_cv(
                if !eval_summary.per_instance_vbs_ms.is_empty() {
                    &eval_summary.per_instance_vbs_ms
                } else {
                    &inst_costs
                },
            ),
            bitwise_op_density: bitwise_density,
            active_tpe_trials: window_valid_param_trials,
            stagnation_steps: self.progress.stagnation_steps,
        };
        if let Some(transition) = self.adaptive_arch.reconcile(&regime_signals)
            && self.config.preset == crate::config::Preset::Adaptive
            && self.strategy.rhai_script.is_none()
            && self.config.database.parent_strategy.is_none()
        {
            self.selector
                .set_strategy(transition.to_regime.recommended_parent_strategy());
        }

        let pes_summary = self.build_pes_summary(&PesSummaryContext {
            program,
            report,
            parent_score,
            prev_best,
            is_pregate_rejected,
            accepted,
            champion_promoted,
            lineage_weight,
            island_role,
            compile_tax_pct: live_compile_tax_pct,
            next_iter,
        });
        self.adaptive_arch.last_pes_summary = Some(pes_summary.clone());

        let executed_supernet_op = program
            .metadata
            .get("executed_supernet_operator")
            .and_then(|v| serde_json::from_value::<crate::supernet::OperatorNode>(v.clone()).ok());
        let supernet_op_used = executed_supernet_op.or(bound_supernet_op);
        let supernet_slot_used = bound_supernet_slot
            .or(program.branch_index)
            .unwrap_or(program.island_id.index());
        let supernet_novel_niche = preview.is_some_and(|d| {
            d.map_elites_accepted || d.pareto_entered || d.pareto_instance_entered
        });
        let domain_runtime_ms = extract_domain_steady_ms(report);
        self.update_true_supernet_on_commit(super::supernet_ops::SupernetCommitUpdate {
            slot: supernet_slot_used,
            parent_id: program.parent_id,
            child_id: program.id,
            op_used: supernet_op_used,
            supernet_context: bound_supernet_context,
            paradigm_label: program
                .paradigm
                .as_deref()
                .unwrap_or(self.adaptive_arch.active_regime.as_str()),
            compile_tax_pct: live_compile_tax_pct.unwrap_or(0.0),
            bitwise_density,
            accepted,
            champion_promoted,
            improved_parent,
            novel_niche: supernet_novel_niche,
            valid_measurement: acceptance.valid_measurement,
            rel_gain: rel_champion_gain,
            cost_usd: cost,
            runtime_ms: domain_runtime_ms,
            pregate_rejected: is_pregate_rejected,
        });
        if !program.migrant && !is_pregate_rejected && !is_artifact_retest {
            let spine_decision = bound_ticket_id
                .as_deref()
                .and_then(|tid| self.search_spine.take_ticket_decision(tid));
            let spine_action = spine_decision.map(|d| d.action).or_else(|| {
                supernet_op_used
                    .and_then(super::search_spine::SearchSpineAction::from_operator_node)
            });
            if let Some(spine_action) = spine_action {
                let spine_reward = if champion_promoted {
                    1.0 + rel_champion_gain.clamp(0.0, 2.0)
                } else if improved_parent {
                    0.5
                } else if accepted {
                    0.15
                } else {
                    -0.1
                };
                let spine_improved =
                    acceptance.valid_measurement && (champion_promoted || improved_parent);
                self.search_spine.record_outcome(
                    spine_action,
                    spine_reward,
                    spine_improved,
                    next_iter,
                );
            }
        }

        let (migrations, migrated_programs) = self.plan_and_apply_commit_migrations(next_iter)?;
        Ok(CommitMetaHooksOutput {
            pes_summary,
            final_sim,
            roi_ms_per_usd,
            portfolio_specialists_sync,
            migrations,
            migrated_programs,
        })
    }

    fn plan_and_apply_commit_migrations(
        &mut self,
        next_iter: u64,
    ) -> Result<(Vec<MigrationMove>, Vec<PersistedMigrant>)> {
        let mut migrations = self.archive.plan_migrations(next_iter);
        if migrations.is_empty() {
            let island_bests: Vec<Option<f64>> = self
                .archive
                .populations()
                .iter()
                .map(|p| p.best_score)
                .collect();
            let urgency_trigger = self
                .window_monitor
                .is_stagnating()
                .then_some("stagnation_urgency");
            if let Some(reason) = self
                .adaptive_arch
                .should_trigger_urgent_migration(
                    next_iter,
                    self.archive.num_islands(),
                    &island_bests,
                    self.config.adaptive_arch.urgent_migration_cooldown,
                )
                .or(urgency_trigger)
            {
                migrations = self.archive.plan_migrations_urgent(next_iter, reason);
                if !migrations.is_empty() {
                    self.adaptive_arch.record_urgent_migration(next_iter);
                }
            }
        }
        let migrated_programs = if !migrations.is_empty() {
            let now = Utc::now();
            let created = self.archive.apply_migrations_returning(&migrations)?;
            if self.profile.enable_adaevolve
                && let Some(champ) = self.progress.best_score
            {
                for (m_prog, _, _) in &created {
                    if let Some(m_score) = program_primary_score(m_prog) {
                        let _delta = self
                            .adaevolve
                            .receive_external_improvement(m_prog.island_id, m_score.min(champ));
                    }
                }
            }
            created
                .into_iter()
                .map(|(m_prog, cell_key, move_record)| {
                    let map_elite_cell = cell_key.and_then(|ck| {
                        Some(MapEliteCellRow {
                            run_id: self.run_id.clone(),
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
                .collect()
        } else {
            Vec::new()
        };
        Ok((migrations, migrated_programs))
    }

    fn build_pes_summary(&self, ctx: &PesSummaryContext<'_>) -> PesSummaryDto {
        let outcome_nature = if ctx.is_pregate_rejected {
            "pregate_blocked"
        } else if ctx.champion_promoted {
            "champion_breakthrough"
        } else if ctx.accepted {
            "stepping_stone_progress"
        } else if ctx.report.status == EvalStatus::Passed {
            "measurement_regression"
        } else {
            "eval_failure"
        }
        .to_owned();

        let ref_score = ctx.parent_score.or(ctx.prev_best);
        let causal_factor = if ctx.is_pregate_rejected {
            ctx.report
                .error_message
                .clone()
                .unwrap_or_else(|| "blocked by pre-gate".to_owned())
        } else if let (Some(sc), Some(rs)) = (ctx.report.primary_score, ref_score) {
            let denom = if rs.abs() > 1e-6 { rs.abs() } else { 1.0 };
            let rel_pct = 100.0 * (sc - rs) / denom;
            if let Some(tax) = ctx.compile_tax_pct
                && tax >= 18.0
            {
                format!(
                    "score {rel_pct:+.2}% vs ref ({rs:.3} -> {sc:.3}); compile_tax={tax:.1}% dominant"
                )
            } else {
                format!("score {rel_pct:+.2}% vs ref ({rs:.3} -> {sc:.3})")
            }
        } else if let Some(ref err) = ctx.report.error_message {
            err.chars().take(120).collect()
        } else {
            format!("status={:?}", ctx.report.status)
        };

        let sibling_rank = ctx.program.parent_id.and_then(|pid| {
            let my_score = ctx.report.primary_score.filter(|s| s.is_finite())?;
            let mut better = 0usize;
            for p in self.trace_history.iter() {
                if p.parent_id == Some(pid)
                    && p.id != ctx.program.id
                    && let Some(ps) = program_primary_score(p)
                    && ps > my_score
                {
                    better += 1;
                }
            }
            Some(better + 1)
        });

        let recommended_next_action = match self.adaptive_arch.saturation.advice {
            SaturationAdvice::StopSaturated => "stop_and_export_champion",
            SaturationAdvice::SwitchRegime => "fuse_migrated_elites_or_switch_regime",
            SaturationAdvice::PivotParadigm => "pivot_orthogonal_island_branch",
            SaturationAdvice::Continue => {
                if ctx.champion_promoted {
                    match ctx.island_role {
                        IslandRole::ChampionRefinement => "refine_champion_or_tpe_on_branch",
                        IslandRole::OrthogonalExploration => "incubate_breakthrough_branch",
                        IslandRole::SynergisticFusion => "synthesize_portfolio_or_merge",
                    }
                } else if ctx.accepted {
                    "continue_branch_incubation"
                } else if ctx.is_pregate_rejected {
                    "mutate_distinct_hunk_or_orthogonal_branch"
                } else {
                    "inspect_residual_and_retry_orthogonal"
                }
            }
        }
        .to_owned();

        PesSummaryDto {
            iteration: ctx.next_iter,
            outcome_nature,
            causal_factor,
            sibling_rank,
            lineage_weight: (ctx.lineage_weight * 1000.0).round() / 1000.0,
            recommended_next_action,
        }
    }

    pub(super) async fn record_auto_usage_event(
        &self,
        program: &Program,
        report: &EvalReport,
        cost_usd: Option<f64>,
        tokens_used: u64,
    ) {
        let auto_usage_row = crate::storage::sqlite_ledger::UsageEventRow {
            run_id: self.run_id.clone(),
            usage_id: format!("auto_eval_{}", program.id),
            source: "auto_eval".to_owned(),
            candidate_id: Some(program.id),
            attempt_id: None,
            model: program
                .metadata
                .get("model")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned),
            input_tokens: None,
            output_tokens: None,
            total_tokens: (tokens_used > 0).then_some(tokens_used),
            actual_cost_usd: cost_usd.filter(|c| c.is_finite() && *c > 0.0),
            list_cost_usd: report
                .measurements
                .cost_usd
                .filter(|c| c.is_finite() && *c > 0.0),
            cost_basis: if cost_usd.is_some_and(|c| c.is_finite() && c > 0.0) {
                crate::storage::sqlite_ledger::CostBasis::Actual
            } else if report
                .measurements
                .cost_usd
                .is_some_and(|c| c.is_finite() && c > 0.0)
            {
                crate::storage::sqlite_ledger::CostBasis::Estimated
            } else {
                crate::storage::sqlite_ledger::CostBasis::Unknown
            },
            missing_reason: if cost_usd.is_none() && report.measurements.cost_usd.is_none() {
                Some("unpriced_or_external_mcp_eval".to_owned())
            } else {
                None
            },
            execution_ms: Some(report.duration_ms),
            credibility: "engine_auto".to_owned(),
            created_at: Utc::now(),
        };
        if let Err(err) = self
            .persistence
            .execute_tx(move |store, _| {
                crate::storage::sqlite_ledger::record_usage_event_idempotent(
                    store.connection(),
                    &auto_usage_row,
                )
            })
            .await
        {
            tracing::warn!(error = %err, candidate = %program.id, "auto usage_event recording failed");
        }
    }

    pub(super) async fn tell_tpe_trial_inner(
        &self,
        trial_id: &str,
        score: f64,
        candidate_id: Option<CandidateId>,
        status: Option<EvalStatus>,
    ) -> Result<bool> {
        if !score.is_finite() {
            return Err(BrachisError::Validation(format!(
                "tpe trial score must be finite, got {score}"
            )));
        }
        let Ok(tid) = trial_id.trim().parse::<u64>() else {
            return Ok(false);
        };
        let trials = self
            .persistence
            .list_tpe_trials(self.run_id.clone())
            .await?;
        let Some(mut trial) = trials.into_iter().find(|t| t.trial_id == tid) else {
            return Ok(false);
        };
        trial.score = Some(score);
        trial.state = status.unwrap_or(EvalStatus::Passed);
        self.persistence
            .upsert_tpe_trial(self.run_id.clone(), trial, candidate_id)
            .await?;
        Ok(true)
    }

    /// Consolidates Dream-RSI cycle traces and periodic `reformulate` primitive extraction
    /// outside the online single-evaluation hot-path.
    pub fn consolidate_dream(&mut self, mirror_shared: bool) -> Result<DreamConsolidationReport> {
        let mut archived_trace_path = None;
        if self.trace_history.len() >= 2 {
            let base = self.progress.baseline_score.unwrap_or(0.0);
            let (_tw, path) = self.dream_engine.archive_cycle_trace(
                self.run_id.as_str(),
                base,
                &self.trace_history,
                mirror_shared,
            )?;
            archived_trace_path = Some(path.to_string_lossy().into_owned());
        }
        let primitives_updated = self.maybe_extract_primitives_on_commit(true).is_some();
        Ok(DreamConsolidationReport {
            archived_trace_path,
            primitives_updated,
            trace_count: self.trace_history.len(),
            dream_cycle: self.dream_engine.cycle(),
        })
    }
}

/// Summary returned by periodic or explicit [`Governor::consolidate_dream`] execution.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DreamConsolidationReport {
    /// Filesystem path of the newly archived Dream-RSI cycle trace, if written.
    pub archived_trace_path: Option<String>,
    /// Whether the `reformulate` verified primitive bank extracted new entries.
    pub primitives_updated: bool,
    /// Number of traces summarized during consolidation.
    pub trace_count: usize,
    /// Current Dream-RSI consolidation cycle counter.
    pub dream_cycle: u64,
}

/// Extracts steady domain runtime in milliseconds without mixing outer subprocess wall time.
#[must_use]
pub(super) fn extract_domain_steady_ms(report: &EvalReport) -> f64 {
    for key in [
        "steady_ms",
        "solve_net_ms",
        "net_ms",
        "avg_total_ms",
        "total_ms",
        "solve_ms",
    ] {
        if let Some(v) = report
            .measurements
            .scalar_scores
            .get(key)
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            return v;
        }
    }
    let inst_sum: f64 = report
        .measurements
        .per_instance_cost_ms
        .values()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if inst_sum > 0.0 {
        return inst_sum;
    }
    if !report.measurements.phase_breakdown_ms.is_empty() {
        let (items, _) = crate::selection::compute_amdahl_attribution(
            &report.measurements.phase_breakdown_ms,
            report.measurements.compile_tax_ms,
        );
        let phase_sum: f64 = items
            .iter()
            .map(|i| i.ms)
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        if phase_sum > 0.0 {
            return phase_sum;
        }
    }
    report
        .measurements
        .runtime_ms
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}
