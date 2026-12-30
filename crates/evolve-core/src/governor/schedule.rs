//! Steps 1–2 (`Schedule -> Select`), ticket lifecycle management, adaptive signals,
//! and Pareto specialist-pair discovery.

use std::collections::BTreeMap;

use crate::error::{EvolveError, Result};
use crate::model::{
    AdaptiveSignal, ArmOutcome, EvalStatus, IslandId, IslandScope, Program, Proposal, SearchMode,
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
        let island_id = match island {
            Some(req) if req.index() < num_islands => req,
            Some(req) => {
                return Err(EvolveError::Validation(format!(
                    "island {} out of range (num_islands={num_islands})",
                    req.index()
                )));
            }
            None => {
                let available: Vec<IslandId> = (0..num_islands).map(IslandId::new).collect();
                let signal = self.current_signal(None);
                self.scheduler.select_arm(&available, &signal)?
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

        if let Some(ref script) = self.strategy.rhai_script {
            let window = self.current_window_metrics();
            match self
                .rhai_sandbox
                .evaluate_policy(script, &island_signal, &window)
            {
                Ok(res) => {
                    island_signal.exploration_temperature = (island_signal.exploration_temperature
                        * res.exploration_coeff)
                        .clamp(0.01, 5.0);
                    island_signal.migration_urgency = res.migration_urgency.clamp(0.0, 1.0);
                    policy_copy.exploration_coeff = res.exploration_coeff;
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
            // Honor promoted exploration_coeff even when no custom Rhai script is attached.
            island_signal.exploration_temperature = (island_signal.exploration_temperature
                * self.strategy.exploration_coeff)
                .clamp(0.01, 5.0);
        }

        // Apply island role temperature & operator specialization when no explicit strategy weights override.
        if self.config.adaptive_arch.enabled {
            let role_temp_mult = match island_role {
                IslandRole::ChampionRefinement => 0.75,
                IslandRole::OrthogonalExploration => 1.35,
                IslandRole::SynergisticFusion => 1.05,
            };
            island_signal.exploration_temperature =
                (island_signal.exploration_temperature * role_temp_mult).clamp(0.05, 5.0);
            if effective_weights.is_empty() {
                effective_weights =
                    if self.config.adaptive_arch.role_specialized_islands && num_islands >= 2 {
                        island_role.role_operator_weights(self.adaptive_arch.active_regime)
                    } else {
                        self.adaptive_arch.active_regime.default_operator_weights()
                    };
            }
        }

        // Apply live operator weights BEFORE calling selector.select().
        self.selector
            .set_operator_weights(effective_weights.clone());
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
                if migrant_wins {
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
        let inspirations = selection
            .inspirations
            .iter()
            .filter_map(|id| self.archive.get(*id).cloned())
            .collect();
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
        let search_mode_directive = self.paradigm_scheduler.select_mode(
            self.progress.best_score,
            !phase_src.is_empty(),
            phase_src,
            specialist_pair.clone(),
            None,
        );
        // Prevent variation_op from collapsing solely to Diff during stagnation or pivots.
        if (search_mode_directive.mode == SearchMode::ArchitecturalPivot
            || self.progress.stagnation_steps >= 3)
            && matches!(
                selection.variation_op,
                VariationOpKind::Diff | VariationOpKind::Manual
            )
        {
            const PIVOT_OPS: [VariationOpKind; 3] = [
                VariationOpKind::E1Explore,
                VariationOpKind::FullRewrite,
                VariationOpKind::M1Modify,
            ];
            let slot = (self.progress.iteration + self.progress.stagnation_steps) as usize
                % PIVOT_OPS.len();
            selection.variation_op = PIVOT_OPS[slot];
        }
        let sibling_tabu = self.compute_sibling_tabu(selection.parent_id);
        let top_residual_cluster = self.compute_top_residual_cluster();
        let ranked_morphisms = self.rank_reformulation_blueprints(
            &bottleneck_attribution,
            compile_tax_pct,
            top_residual_cluster.as_ref(),
            &sibling_tabu,
            &[],
        );
        // Rotate among top untried blueprints strictly on TaskTicket so next_task never
        // locks onto one morphism across repeated iterations while extract_primitives stays sorted.
        let top_n = ranked_morphisms.len().min(4);
        let pick_idx = if top_n > 1 && self.progress.iteration >= 2 {
            ((self.progress.iteration + self.progress.stagnation_steps) as usize) % top_n
        } else {
            0
        };
        let recommended_morphism = ranked_morphisms.into_iter().nth(pick_idx);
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

        let ticket_id = uuid::Uuid::now_v7().to_string();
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
        AdaptiveSignal {
            island_id,
            iteration: self.progress.iteration,
            improvement_rate,
            global_progress: self.progress.iteration as f64
                / self.config.max_iterations.max(1) as f64,
            diversity: 0.5,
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
