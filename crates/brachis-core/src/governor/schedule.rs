//! Steps 1–2 (`Schedule -> Select`), ticket lifecycle management, adaptive signals,
//! and Pareto specialist-pair discovery.

use std::collections::BTreeMap;

use crate::error::{BrachisError, Result};
use crate::model::{
    AdaptiveSignal, ArmOutcome, CandidateId, EvalStatus, IslandId, IslandScope, Program, Proposal,
    VariationOpKind,
};
use crate::selection::{SpecialistPair, compute_amdahl_attribution, find_disjoint_specialist_pair};
use crate::traits::{ArchiveIndex, ParentSelector};

use super::Governor;
use super::adaptive_arch::{AdaptiveArchController, IslandRole};
use super::presets::parse_operator_weights;
use super::recovery::program_primary_score;
use super::types::{
    FailedAttemptSummary, IssuedTicket, MAX_ACTIVE_TICKETS, MAX_RECENT_FAILURES, TaskTicket,
};

impl Governor {
    /// Looks up a previously issued [`IssuedTicket`] by ID.
    #[must_use]
    pub fn resolve_ticket(&self, ticket_id: &str) -> Option<IssuedTicket> {
        self.active_tickets.get(ticket_id).cloned()
    }

    /// Releases an unconsumed [`IssuedTicket`] (e.g. after mutation or novelty rejection),
    /// releasing any reserved MCTS virtual visit and optionally recording an arm failure.
    pub fn release_ticket(&mut self, ticket_id: &str, record_failure: bool) -> bool {
        let Some(ticket) = self.active_tickets.remove(ticket_id) else {
            return false;
        };
        let _released_spine = self.search_spine.release_ticket(ticket_id);
        if let Some(node_id) = ticket.mcts_node_id
            && let Some(tree) = self.selector.mcts_mut()
            && node_id < tree.nodes().len()
        {
            tree.release_virtual_visit(node_id);
        }
        if record_failure {
            self.scheduler.update(
                &ticket.island_id,
                &ArmOutcome {
                    reward: 0.0,
                    success: false,
                    cost: f64::NAN,
                    latency_ms: 0,
                    iteration: ticket.issued_at_iter,
                    parent_baseline: self.progress.baseline_score,
                    metadata: BTreeMap::new(),
                },
            );
        }
        true
    }

    /// Step 1 & Step 2 (`Schedule -> Select`): picks an island arm, evaluates any sandboxed Rhai policy,
    /// applies live operator weights BEFORE selection, and issues a tracked [`TaskTicket`].
    pub fn next_task(&mut self) -> Result<TaskTicket> {
        self.next_task_for_island(None)
    }

    /// Step 1 & Step 2 targeting an explicit `island` when supplied (else bandit-selected).
    pub fn next_task_for_island(&mut self, island: Option<IslandId>) -> Result<TaskTicket> {
        self.precheck_hard_stops()?;
        let num_islands = self.archive.num_islands().max(1);
        // Stage A (`SearchSpine`): focus active islands on low budgets (< 50 iters) instead of
        // starving all configured islands, while preserving explicit archive island indices.
        let active_islands =
            super::search_spine::effective_active_islands(self.config.max_iterations, num_islands);
        let island_id = match island {
            Some(req) if req.index() < num_islands => req,
            Some(req) => {
                return Err(BrachisError::Validation(format!(
                    "island {} out of range (num_islands={num_islands})",
                    req.index()
                )));
            }
            None => {
                let available: Vec<IslandId> = (0..active_islands).map(IslandId::new).collect();
                if self.profile.enable_adaevolve
                    && self.profile.bandit_kind == super::presets::BanditKind::DecayedMagnitudeUcb
                    && self.adaevolve.island_count() == num_islands
                {
                    let picked = self.adaevolve.select_island(self.progress.iteration + 1);
                    if picked.index() < active_islands {
                        picked
                    } else {
                        let signal = self.current_signal(None);
                        self.scheduler.select_arm(&available, &signal)?
                    }
                } else {
                    let signal = self.current_signal(None);
                    self.scheduler.select_arm(&available, &signal)?
                }
            }
        };
        let mut island_signal = self.current_signal(Some(island_id));
        let island_role = AdaptiveArchController::island_role(
            island_id,
            num_islands,
            self.config.adaptive_arch.role_specialized_islands,
        );
        let mut policy_copy = self.strategy.clone();
        let mut effective_weights = self.strategy.operator_weights.clone();

        // Single cohesive exploration-temperature computation (collapsing stacked 4-layer overwrites).
        let mut effective_temp = island_signal.exploration_temperature;
        let mut temp_override = false;
        if let Some(ref script) = self.strategy.rhai_script {
            let window = self.current_window_metrics();
            match self
                .rhai_sandbox
                .evaluate_policy(script, &island_signal, &window)
            {
                Ok(res) => {
                    effective_temp = (effective_temp * res.exploration_coeff).clamp(0.01, 5.0);
                    island_signal.migration_urgency = res.migration_urgency.clamp(0.0, 1.0);
                    policy_copy.exploration_coeff = res.exploration_coeff;
                    temp_override = true;
                    if let Some(pr) = res.prune_ratio {
                        policy_copy.set_prune_ratio(pr);
                    }
                    let rhai_parsed = parse_operator_weights(&res.operator_weights);
                    if !rhai_parsed.is_empty() {
                        effective_weights = rhai_parsed;
                    }
                }
                Err(err) => tracing::warn!("rhai policy fallback after error: {err}"),
            }
        } else if self.strategy.exploration_coeff.is_finite()
            && self.strategy.exploration_coeff > 0.0
            && (self.strategy.exploration_coeff - 1.0).abs() > 1e-6
        {
            effective_temp = (effective_temp * self.strategy.exploration_coeff).clamp(0.01, 5.0);
            temp_override = true;
        } else if self.config.adaptive_arch.enabled {
            let role_temp_mult = match island_role {
                IslandRole::ChampionRefinement => 0.75,
                IslandRole::OrthogonalExploration => 1.35,
                IslandRole::SynergisticFusion => 1.05,
            };
            effective_temp = (effective_temp * role_temp_mult).clamp(0.05, 5.0);
        }
        island_signal.exploration_temperature = effective_temp;

        // Honor promoted prune_ratio by capping elite inspiration retention pool.
        let eff_prune = policy_copy.effective_prune_ratio();
        let retain_cap_opt = if eff_prune > 0.0 {
            let retain_floor = ((self.archive.len() as f64) * (1.0 - eff_prune))
                .ceil()
                .max(1.0) as usize;
            island_signal
                .metadata
                .insert("effective_retain_cap".to_owned(), retain_floor as f64);
            Some(retain_floor)
        } else {
            None
        };

        // Keep explicit strategy/Rhai weights when provided; otherwise let StrategySupernet
        // (Operator DAG + EBR) act as the single authoritative operator router below.
        if !effective_weights.is_empty() {
            self.selector
                .set_operator_weights(effective_weights.clone());
        }
        if temp_override {
            self.selector
                .boltzmann_state_mut()
                .set_temperature(effective_temp);
        }
        self.selector
            .set_pareto_frequencies(self.archive.pareto_frequencies());
        let mut selection = self
            .selector
            .select(&self.archive, island_id, &island_signal)?;
        selection.operator_weights = effective_weights.clone();
        if !effective_weights.is_empty()
            && let Ok(v) = serde_json::to_value(&effective_weights)
        {
            selection
                .prompt_context
                .insert("operator_weights".to_owned(), v);
        }

        // Bind to an active branch worktree on this island (including promoted worktrees).
        let active_branch = self
            .dream_engine
            .branch_grid()
            .active_branch()
            .and_then(|idx| self.dream_engine.branch_grid().get(idx))
            .filter(|slot| slot.island_id == island_id && slot.is_active_worktree())
            .or_else(|| {
                self.dream_engine
                    .branch_grid()
                    .branches()
                    .values()
                    .find(|slot| slot.island_id == island_id && slot.is_active_worktree())
            })
            .cloned();
        if let Some(ref slot) = active_branch {
            selection.branch_index = Some(slot.branch_index);
            if let Some(head_id) = slot.head_candidate_id
                && self.archive.get(head_id).is_some()
            {
                // Preserve migrated elites on SynergisticFusion islands or when a migrant beats
                // the branch head instead of silently clobbering selection.parent_id.
                let selected_migrant = selection
                    .parent_id
                    .and_then(|pid| self.archive.get(pid))
                    .filter(|p| p.migrant);
                let migrant_wins = selected_migrant.is_some_and(|m| {
                    island_role == IslandRole::SynergisticFusion
                        || program_primary_score(m)
                            .zip(slot.head_score)
                            .is_some_and(|(ms, hs)| ms > hs)
                });
                if migrant_wins || !slot.is_incubating() {
                    if !selection.secondary_parents.contains(&head_id)
                        && selection.parent_id != Some(head_id)
                    {
                        selection.secondary_parents.push(head_id);
                    }
                } else {
                    selection.parent_id = Some(head_id);
                }
            }
        }

        let parent = selection
            .parent_id
            .and_then(|id| self.archive.get(id).cloned());
        let mut inspirations: Vec<Program> = selection
            .inspirations
            .iter()
            .filter_map(|id| self.archive.get(*id).cloned())
            .collect();
        if let Some(cap) = retain_cap_opt {
            inspirations.truncate(cap);
        }
        let recommended_tier = self.recommended_tier();
        let specialist_pair = self.find_specialist_pair();
        let (phase_src, compile_src) = parent
            .as_ref()
            .and_then(|p| p.eval_report.as_ref())
            .filter(|r| !r.measurements.phase_breakdown_ms.is_empty())
            .map_or(
                (&self.active_phase_breakdown_ms, self.active_compile_tax_ms),
                |r| {
                    (
                        &r.measurements.phase_breakdown_ms,
                        r.measurements.compile_tax_ms,
                    )
                },
            );
        let (bottleneck_attribution, compile_tax_pct) =
            compute_amdahl_attribution(phase_src, compile_src);
        let mut search_mode_directive = self.paradigm_scheduler.select_mode(
            self.progress.best_score,
            !phase_src.is_empty(),
            phase_src,
            specialist_pair.clone(),
            None,
        );
        let spine_phase_breakdown = phase_src.clone();
        // Reformulate blueprint ranking stays off the hot path unless explicitly consolidated;
        // reuse cached dream recommendations cleanly.
        let sibling_tabu = self.compute_sibling_tabu(selection.parent_id);
        let top_residual_cluster = self.compute_top_residual_cluster();
        let recommended_morphism = None;
        let slowest_instances = self.compute_slowest_instances(top_residual_cluster.as_ref());
        let evaluator_contract_digest = self.evaluator_digest.clone();
        let evox_needs_strategy_evolution = self.needs_strategy_evolution();
        let ada_needs_meta_guidance = self.needs_ada_meta_guidance();
        let ada_exploration_intensity = self
            .adaevolve
            .state(island_id)
            .map_or(island_signal.exploration_temperature, |s| {
                s.search_intensity()
            });
        let recent_limit = self
            .config
            .prompt
            .num_previous_attempts
            .clamp(1, MAX_RECENT_FAILURES);
        let recent_failures: Vec<FailedAttemptSummary> = self
            .recent_failures
            .iter()
            .take(recent_limit)
            .cloned()
            .collect();
        let dream_candidates = self.dream_engine.catalog().recommend_candidates();

        // Forced two-stage PlanSearch ticket routing when gap_ratio_eta > 1.35x or stalled.
        let need_concept_phase = self.config.preset == crate::config::Preset::Breakthrough
            || ada_needs_meta_guidance
            || self.task_profile.as_ref().is_some_and(|tp| {
                tp.supernet_tier == super::supernet::SupernetTier::ConceptDiscovery
            });
        let (phase, bound_sketch) = if need_concept_phase {
            if self.plan_search.has_sketches() {
                (
                    super::supernet::TicketPhase::Implementation,
                    self.plan_search.next_sketch(),
                )
            } else {
                (super::supernet::TicketPhase::Ideation, None)
            }
        } else {
            (super::supernet::TicketPhase::Implementation, None)
        };
        let all_by_id: BTreeMap<CandidateId, &Program> =
            self.archive.all_programs().map(|p| (p.id, p)).collect();
        let progressive_disclosure = Some(super::supernet::build_progressive_disclosure(
            selection.parent_id,
            &self.trace_history,
            &all_by_id,
        ));
        let bytecode_quotas_active = self.config.metrology.enforce_bytecode_quotas
            && (self
                .profile
                .bytecode_defaults
                .enforce_parent_relative_quotas
                || self.task_profile.as_ref().is_some_and(|tp| {
                    tp.supernet_tier == super::supernet::SupernetTier::MicroArchPush
                }));

        let supernet_slot = selection.branch_index.unwrap_or(island_id.index());
        let ticket_id = uuid::Uuid::now_v7().to_string();
        let (mut supernet_ext_val, supernet_ctx) = self.sample_and_bind_supernet_ticket(
            &ticket_id,
            supernet_slot,
            compile_tax_pct.unwrap_or(0.0),
            ada_exploration_intensity,
            None,
        );

        // Stages B & C (`SearchSpine`): extract live hotspot target and route Tier-0 zero-LLM
        // preconditions before Tier-1 6-arm discounted Asymmetric-UCB, keeping `supernet_ext`,
        // `search_mode_directive`, and `supernet_op` / `supernet/dag` 100% consistent.
        let parent_hot_slots = parent.as_ref().and_then(|p| {
            p.eval_report.as_ref().and_then(|r| {
                r.measurements
                    .scalar_scores
                    .get("max_hot_locals")
                    .or_else(|| r.measurements.scalar_scores.get("inner_loop_hot_locals"))
                    .copied()
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .map(|v| v.round() as usize)
            })
        });
        let parent_has_tunable_params = parent.as_ref().is_some_and(|p| {
            p.code.contains("EVOLVE-PARAM")
                || p.candidate_files
                    .values()
                    .any(|src| src.contains("EVOLVE-PARAM"))
        });
        let parent_has_eqsat_candidates = parent.as_ref().is_some_and(|p| {
            let lang = p.language.to_ascii_lowercase();
            (lang.contains("py") || lang.contains("rust") || lang.contains("c"))
                && super::adaptive_arch::estimate_bitwise_density(&p.code) >= 0.05
        });
        let spine_seed = self
            .config
            .random_seed
            .wrapping_add(self.progress.iteration.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(island_id.index() as u64);
        let mut spine_decision = self
            .search_spine
            .route(&super::search_spine::SearchSpineInput {
                max_iterations: self.config.max_iterations,
                num_islands,
                iteration: self.progress.iteration + 1,
                stagnation_steps: self.progress.stagnation_steps,
                phase_breakdown_ms: Some(&spine_phase_breakdown),
                compile_tax_ms: compile_src,
                max_hot_local_slots: parent_hot_slots,
                hot_local_slot_limit: self.config.metrology.bytecode_warn_hot_locals,
                unverified_counterexamples: self.counterexamples.len(),
                has_disjoint_specialists: specialist_pair.is_some() || self.portfolio.len() >= 2,
                has_tunable_params: parent_has_tunable_params,
                has_eqsat_candidates: parent_has_eqsat_candidates,
                seed: spine_seed,
            });
        // Never bind SearchSpine arm A while executing TrueSupernet arm B:
        // - In LightweightBandit (when not early-exiting), SearchSpine is authoritative and drives
        //   both `supernet_ext.active_operator` and `search_mode_directive.mode` (Tier-0 & Tier-1).
        // - In FullTelemetry (or EarlyExitConverged), bind ONLY the actual operator that executes
        //   if it maps to a real SearchSpineAction (skipping diagnostic/meta ops).
        let spine_is_authoritative = self.true_supernet.mode
            == crate::supernet::TrueSupernetMode::LightweightBandit
            && !supernet_ext_val.early_exit_eligible;
        if spine_is_authoritative {
            let resolved_op = spine_decision.action.resolve_operator_node(
                supernet_ext_val.active_operator,
                self.progress.iteration + 1,
                self.selector.mcts().is_some(),
            );
            spine_decision.operator_node = resolved_op;
            spine_decision.variation_op = resolved_op.to_variation_op();
            self.search_spine
                .bind_ticket(ticket_id.clone(), spine_decision.clone());
            supernet_ext_val.active_operator = resolved_op;
            if supernet_ext_val.sampled_dag_nodes.first().copied() != Some(resolved_op) {
                supernet_ext_val
                    .sampled_dag_nodes
                    .retain(|&n| n != resolved_op);
                supernet_ext_val.sampled_dag_nodes.insert(0, resolved_op);
            }
            if let Some(ref mut last) = self.true_supernet.last_sampled {
                last.active_operator = resolved_op;
            }
            self.true_supernet
                .active_ticket_bindings
                .insert(ticket_id.clone(), (resolved_op, supernet_ctx.clone()));
            if !matches!(
                search_mode_directive.mode,
                crate::model::SearchMode::Diagnose | crate::model::SearchMode::ArchitecturalPivot
            ) {
                search_mode_directive.mode = spine_decision.search_mode;
                search_mode_directive.reason = format!(
                    "{}; search_spine: {}",
                    search_mode_directive.reason, spine_decision.reason
                );
            }
        } else if let Some(actual_action) =
            super::search_spine::SearchSpineAction::from_operator_node(
                supernet_ext_val.active_operator,
            )
        {
            spine_decision.action = actual_action;
            spine_decision.operator_node = supernet_ext_val.active_operator;
            spine_decision.variation_op = supernet_ext_val.active_operator.to_variation_op();
            spine_decision.search_mode = actual_action.to_search_mode();
            self.search_spine
                .bind_ticket(ticket_id.clone(), spine_decision.clone());
        }
        if search_mode_directive.target_bottleneck.is_none()
            && search_mode_directive.mode != crate::model::SearchMode::Diagnose
        {
            search_mode_directive.target_bottleneck =
                Some(spine_decision.hotspot.as_str().to_owned());
        }

        // Eliminate dual-head operator sampling conflict: unified SearchSpine + StrategySupernet
        // acts as the single authoritative operator router on every TaskTicket.
        let supernet_operator = Some(supernet_ext_val.active_operator);
        selection.variation_op = supernet_ext_val.active_operator.to_variation_op();
        let supernet_ext = Some(supernet_ext_val);

        let issued = IssuedTicket {
            ticket_id: ticket_id.clone(),
            island_id,
            parent_id: selection.parent_id,
            branch_index: selection.branch_index,
            variation_op: selection.variation_op,
            search_mode: search_mode_directive.mode,
            mcts_node_id: selection.mcts_node_id,
            recommended_tier,
            issued_at_iter: self.progress.iteration + 1,
            pregate_retries: 0,
            phase,
            bound_sketch: bound_sketch.clone(),
            supernet_operator,
            supernet_slot: Some(supernet_slot),
            supernet_context: Some(supernet_ctx),
        };
        self.active_tickets.insert(ticket_id.clone(), issued);
        while self.active_tickets.len() > MAX_ACTIVE_TICKETS {
            if let Some(oldest_key) = self.active_tickets.keys().next().cloned() {
                let _evicted = self.release_ticket(&oldest_key, false);
            } else {
                break;
            }
        }

        Ok(TaskTicket {
            ticket_id,
            run_id: self.run_id.clone(),
            iteration: self.progress.iteration + 1,
            island_id,
            branch_index: selection.branch_index,
            selection,
            parent,
            inspirations,
            adaptive_signal: island_signal,
            insights: self.latest_insight.clone(),
            recommended_tier,
            strategy_policy: Some(policy_copy),
            search_mode_directive,
            bottleneck_attribution,
            compile_tax_pct,
            dead_ends: self.dead_ends.clone(),
            recent_failures,
            specialist_pair,
            dream_candidates,
            evaluator_contract_digest,
            top_residual_cluster,
            recommended_morphism,
            sibling_tabu,
            slowest_instances,
            evox_needs_strategy_evolution,
            ada_needs_meta_guidance,
            ada_exploration_intensity,
            active_regime: self.adaptive_arch.active_regime,
            regime_reason: (!self.adaptive_arch.regime_reason.is_empty())
                .then(|| self.adaptive_arch.regime_reason.clone()),
            island_role,
            saturation_status: self.adaptive_arch.saturation.clone(),
            phase,
            bound_sketch,
            task_profile: self.task_profile.clone(),
            progressive_disclosure,
            bytecode_quotas_active,
            supernet_ext,
        })
    }

    /// Rehydrates an already-active [`IssuedTicket`] into a [`TaskTicket`] without mutating
    /// `plan_search`, `true_supernet`, `selector`, `scheduler`, or `active_tickets`.
    pub(super) fn rehydrate_existing_ticket(&self, existing: &IssuedTicket) -> Result<TaskTicket> {
        let num_islands = self.archive.num_islands().max(1);
        let island_id = existing.island_id;
        let island_role = AdaptiveArchController::island_role(
            island_id,
            num_islands,
            self.config.adaptive_arch.role_specialized_islands,
        );
        let mut policy_copy = self.strategy.clone();
        let effective_weights = if !self.strategy.operator_weights.is_empty() {
            self.strategy.operator_weights.clone()
        } else if self.config.adaptive_arch.enabled {
            if self.config.adaptive_arch.role_specialized_islands && num_islands >= 2 {
                island_role.role_operator_weights(self.adaptive_arch.active_regime)
            } else {
                self.adaptive_arch.active_regime.default_operator_weights()
            }
        } else {
            BTreeMap::new()
        };
        let eff_prune = policy_copy.effective_prune_ratio();
        let mut island_signal = self.current_signal(Some(island_id));
        if self.config.adaptive_arch.enabled {
            let role_temp_mult = match island_role {
                IslandRole::ChampionRefinement => 0.75,
                IslandRole::OrthogonalExploration => 1.35,
                IslandRole::SynergisticFusion => 1.05,
            };
            island_signal.exploration_temperature =
                (island_signal.exploration_temperature * role_temp_mult).clamp(0.05, 5.0);
        }
        let parent = existing
            .parent_id
            .and_then(|id| self.archive.get(id).cloned());
        let num_insp = self
            .config
            .prompt
            .num_inspirations
            .unwrap_or(self.config.prompt.num_diverse_programs);
        let mut inspirations: Vec<Program> = self
            .archive
            .top_k(&IslandScope::Single(island_id), num_insp.saturating_add(1))
            .into_iter()
            .filter(|p| existing.parent_id != Some(p.id))
            .take(num_insp)
            .cloned()
            .collect();
        if inspirations.is_empty() && num_insp > 0 {
            inspirations = self
                .archive
                .top_k(&IslandScope::Global, num_insp.saturating_add(1))
                .into_iter()
                .filter(|p| existing.parent_id != Some(p.id))
                .take(num_insp)
                .cloned()
                .collect();
        }
        if eff_prune > 0.0 {
            let retain_floor = ((self.archive.len() as f64) * (1.0 - eff_prune))
                .ceil()
                .max(1.0) as usize;
            inspirations.truncate(retain_floor);
            policy_copy.set_prune_ratio(eff_prune);
            island_signal
                .metadata
                .insert("effective_retain_cap".to_owned(), retain_floor as f64);
        }
        let mut prompt_context = BTreeMap::new();
        if !effective_weights.is_empty()
            && let Ok(v) = serde_json::to_value(&effective_weights)
        {
            prompt_context.insert("operator_weights".to_owned(), v);
        }
        let selection = crate::model::SelectionPlan {
            island_id,
            parent_id: existing.parent_id,
            secondary_parents: Vec::new(),
            inspirations: inspirations.iter().map(|p| p.id).collect(),
            variation_op: existing.variation_op,
            prompt_context,
            strategy_id: Some(self.strategy.id.clone()),
            mcts_node_id: existing.mcts_node_id,
            branch_index: existing.branch_index,
            tpe_trial: None,
            heterogeneous_genesis: false,
            operator_weights: effective_weights,
        };
        let specialist_pair = self.find_specialist_pair();
        let (phase_src, compile_src) = parent
            .as_ref()
            .and_then(|p| p.eval_report.as_ref())
            .filter(|r| !r.measurements.phase_breakdown_ms.is_empty())
            .map_or(
                (&self.active_phase_breakdown_ms, self.active_compile_tax_ms),
                |r| {
                    (
                        &r.measurements.phase_breakdown_ms,
                        r.measurements.compile_tax_ms,
                    )
                },
            );
        let (bottleneck_attribution, compile_tax_pct) =
            compute_amdahl_attribution(phase_src, compile_src);
        let search_mode_directive = crate::selection::SearchModeDirective {
            mode: existing.search_mode,
            reason: "rehydrated active external ticket".to_owned(),
            target_bottleneck: bottleneck_attribution.first().map(|b| b.name.clone()),
            specialist_pair: specialist_pair.clone(),
            evals_since_pivot: self.paradigm_scheduler.evals_since_pivot(),
            evals_since_meaningful_gain: self.paradigm_scheduler.evals_since_meaningful_gain(),
        };
        let sibling_tabu = self.compute_sibling_tabu(existing.parent_id);
        let top_residual_cluster = self.compute_top_residual_cluster();
        // Match primary next_task path: keep reformulate blueprint ranking off ticket hot-paths.
        let recommended_morphism = None;
        let slowest_instances = self.compute_slowest_instances(top_residual_cluster.as_ref());
        let recent_limit = self
            .config
            .prompt
            .num_previous_attempts
            .clamp(1, MAX_RECENT_FAILURES);
        let recent_failures: Vec<FailedAttemptSummary> = self
            .recent_failures
            .iter()
            .take(recent_limit)
            .cloned()
            .collect();
        let all_by_id: BTreeMap<CandidateId, &Program> =
            self.archive.all_programs().map(|p| (p.id, p)).collect();
        let progressive_disclosure = Some(super::supernet::build_progressive_disclosure(
            existing.parent_id,
            &self.trace_history,
            &all_by_id,
        ));
        let bytecode_quotas_active = self.config.metrology.enforce_bytecode_quotas
            && (self
                .profile
                .bytecode_defaults
                .enforce_parent_relative_quotas
                || self.task_profile.as_ref().is_some_and(|tp| {
                    tp.supernet_tier == super::supernet::SupernetTier::MicroArchPush
                }));
        let supernet_ext = self.true_supernet.last_sampled.as_ref().map(|sampled| {
            let verdict = self
                .true_supernet
                .automaton
                .monitor(&self.true_supernet.automaton.recent_trace);
            let slot = existing
                .supernet_slot
                .or(existing.branch_index)
                .unwrap_or(island_id.index());
            let mut ext = self
                .true_supernet
                .build_ticket_ext(sampled, &verdict, slot, None);
            if let Some(op) = existing.supernet_operator {
                ext.active_operator = op;
            }
            ext
        });
        let ada_exploration_intensity = self
            .adaevolve
            .state(island_id)
            .map_or(island_signal.exploration_temperature, |s| {
                s.search_intensity()
            });

        Ok(TaskTicket {
            ticket_id: existing.ticket_id.clone(),
            run_id: self.run_id.clone(),
            iteration: existing.issued_at_iter,
            island_id,
            branch_index: existing.branch_index,
            selection,
            parent,
            inspirations,
            adaptive_signal: island_signal,
            insights: self.latest_insight.clone(),
            recommended_tier: existing.recommended_tier,
            strategy_policy: Some(policy_copy),
            search_mode_directive,
            bottleneck_attribution,
            compile_tax_pct,
            dead_ends: self.dead_ends.clone(),
            recent_failures,
            specialist_pair,
            dream_candidates: self.dream_engine.catalog().recommend_candidates(),
            evaluator_contract_digest: self.evaluator_digest.clone(),
            top_residual_cluster,
            recommended_morphism,
            sibling_tabu,
            slowest_instances,
            evox_needs_strategy_evolution: self.needs_strategy_evolution(),
            ada_needs_meta_guidance: self.needs_ada_meta_guidance(),
            ada_exploration_intensity,
            active_regime: self.adaptive_arch.active_regime,
            regime_reason: (!self.adaptive_arch.regime_reason.is_empty())
                .then(|| self.adaptive_arch.regime_reason.clone()),
            island_role,
            saturation_status: self.adaptive_arch.saturation.clone(),
            phase: existing.phase,
            bound_sketch: existing.bound_sketch.clone(),
            task_profile: self.task_profile.clone(),
            progressive_disclosure,
            bytecode_quotas_active,
            supernet_ext,
        })
    }

    /// Populates unset fields on `proposal` from its issued ticket WITHOUT consuming the ticket,
    /// so MCTS virtual visits stay protected if evaluation fails before commit.
    pub(super) fn apply_ticket_fields(&self, proposal: &mut Proposal) {
        if let Some(ref tid) = proposal.ticket_id
            && let Some(ticket) = self.active_tickets.get(tid)
        {
            if proposal.parent_id.is_none() {
                proposal.parent_id = ticket.parent_id;
            }
            if proposal.island_id.index() == 0 && ticket.island_id.index() != 0 {
                proposal.island_id = ticket.island_id;
            }
            if proposal.branch_index.is_none() {
                proposal.branch_index = ticket.branch_index;
            }
            if proposal.mcts_node_id.is_none() {
                proposal.mcts_node_id = ticket.mcts_node_id;
            }
            if proposal.variation_op == VariationOpKind::Manual {
                proposal.variation_op = ticket.variation_op;
            }
            if proposal.search_mode.is_none() {
                proposal.search_mode = Some(ticket.search_mode);
            }
        }
    }

    pub(super) fn bind_proposal_ticket(&mut self, proposal: &mut Proposal) {
        self.apply_ticket_fields(proposal);
        if let Some(ref tid) = proposal.ticket_id {
            self.active_tickets.remove(tid);
        }
    }

    pub(super) fn find_specialist_pair(&self) -> Option<SpecialistPair> {
        let with_tasks: Vec<Program> = self
            .archive
            .all_programs()
            .filter(|p| {
                p.eval_report.as_ref().is_some_and(|r| {
                    r.status == EvalStatus::Passed && !r.measurements.per_task_scores.is_empty()
                })
            })
            .cloned()
            .collect();
        find_disjoint_specialist_pair(&with_tasks)
    }

    pub(super) fn best_program(&self) -> Option<&Program> {
        self.progress
            .best_candidate_id
            .and_then(|id| self.archive.get(id))
            .or_else(|| {
                self.archive
                    .top_k(&IslandScope::Global, 1)
                    .into_iter()
                    .next()
            })
            .or_else(|| {
                self.archive
                    .all_programs()
                    .max_by_key(|p| (p.iteration_found, p.created_at))
            })
    }

    pub(super) fn current_signal(&self, island_id: Option<IslandId>) -> AdaptiveSignal {
        let (improvement_rate, exploration_temperature) = island_id
            .and_then(|id| self.adaevolve.state(id))
            .map_or((0.0, 0.3), |s| (s.accumulated_signal, s.search_intensity()));
        let real_diversity = if !self.dns_archive.is_empty() {
            self.dns_archive.normalized_diversity()
        } else {
            0.5
        };
        AdaptiveSignal {
            island_id,
            iteration: self.progress.iteration,
            improvement_rate,
            global_progress: self.progress.iteration as f64
                / self.config.max_iterations.max(1) as f64,
            diversity: real_diversity,
            stagnation_steps: self.progress.stagnation_steps,
            exploration_temperature,
            migration_urgency: if self.window_monitor.is_stagnating() {
                0.9
            } else {
                0.1
            },
            metadata: BTreeMap::new(),
        }
    }
}

/// Captured JSON snapshots persisted atomically on ticket release or PreGate retry update.
pub(super) struct TicketPersistSnapshot {
    tickets: Option<serde_json::Value>,
    mcts: Option<serde_json::Value>,
    scheduler: Option<serde_json::Value>,
}

impl super::handle::EngineHandle {
    pub(super) fn capture_ticket_persist_state(
        gov: &Governor,
        include_mcts_and_sched: bool,
    ) -> TicketPersistSnapshot {
        let tickets = serde_json::to_value(&gov.active_tickets)
            .map_err(|e| tracing::warn!(error = %e, "failed serializing active_tickets"))
            .ok();
        let (mcts, scheduler) = if include_mcts_and_sched {
            let m = gov.selector.mcts().and_then(|t| {
                serde_json::to_value(t)
                    .map_err(|e| tracing::warn!(error = %e, "failed serializing MctsTree"))
                    .ok()
            });
            let s = gov
                .scheduler
                .export_state()
                .map_err(|e| tracing::warn!(error = %e, "failed serializing scheduler"))
                .ok();
            (m, s)
        } else {
            (None, None)
        };
        TicketPersistSnapshot {
            tickets,
            mcts,
            scheduler,
        }
    }

    pub(super) async fn persist_ticket_snapshot(
        &self,
        snapshot: TicketPersistSnapshot,
        context: &str,
    ) {
        let rid = self.run_id.clone();
        if let Err(err) = self
            .persistence
            .execute_tx(move |store, _| {
                if let Some(ref v) = snapshot.tickets {
                    store.upsert_bandit_state(&rid, super::types::ACTIVE_TICKETS_KEY, v)?;
                }
                if let Some(ref v) = snapshot.mcts {
                    store.upsert_bandit_state(&rid, super::types::MCTS_TREE_KEY, v)?;
                }
                if let Some(ref v) = snapshot.scheduler {
                    store.upsert_bandit_state(&rid, super::types::SCHEDULER_STATE_KEY, v)?;
                }
                Ok(())
            })
            .await
        {
            tracing::warn!(error = %err, context, "failed persisting ticket state snapshot");
        } else {
            self.refresh_loaded_db_stamp().await;
        }
    }

    /// Resolves `runs.status` preserving terminal or paused lifecycle states unless `halted`.
    pub(super) async fn preserved_run_status(&self, halted: bool) -> &'static str {
        if halted {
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
                Some(crate::storage::sqlite_ledger::RunLifecycleState::Paused) => "paused",
                Some(crate::storage::sqlite_ledger::RunLifecycleState::Cancelled) => "cancelled",
                _ => "running",
            },
        }
    }
}
