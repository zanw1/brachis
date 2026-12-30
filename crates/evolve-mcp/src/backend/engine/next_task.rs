//! Compact Reference-over-Value task ticketing (`evolve_next_task`).

use evolve_core::governor::{NextTaskOptions, TpeSuggestOptions};
use evolve_core::model::{IslandId, VariationOpKind};
use evolve_core::storage::sqlite::{CandidateAcceptanceFilter, CandidateQuery};
use evolve_core::tuner::TunerAlgorithm;

use super::{EngineMcpBackend, bottleneck_dtos, round_dp};
use crate::backend::BackendError;
use crate::types::*;

impl EngineMcpBackend {
    pub(super) async fn next_task_impl(
        &self,
        params: NextTaskParams,
    ) -> Result<NextTaskOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let (ticket, idempotent_replay) = run
            .handle
            .next_task_with_options(NextTaskOptions {
                request_id: params.request_id.clone(),
                client_id: params.client_id.clone(),
                lease_epoch: params.lease_epoch,
                expected_revision: params.expected_revision,
                island_id: params.island_id.map(IslandId::new),
                abandon_ticket_id: params.abandon_ticket_id,
                abandon_reason: params.abandon_reason,
            })
            .await
            .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
        let run_id = ticket.run_id.as_str().to_owned();
        let best_score = run.handle.status().await.ok().and_then(|s| s.best_score);

        let failed = run
            .handle
            .search_archive(CandidateQuery {
                acceptance: CandidateAcceptanceFilter::NonAcceptedOnly,
                order_by_recent: true,
                limit: MAX_RECENT_FAILURES,
                ..Default::default()
            })
            .await
            .unwrap_or_default();

        let mut recent_failures = Vec::with_capacity(failed.len().min(MAX_RECENT_FAILURES));
        for p in failed.into_iter().take(MAX_RECENT_FAILURES) {
            let id = p.id.to_string();
            let raw_status = p.eval_report.as_ref().map_or_else(
                || "pending".to_owned(),
                |r| format!("{:?}", r.status).to_ascii_lowercase(),
            );
            let accepted = p.is_accepted();
            let status = if raw_status == "passed" && !accepted {
                "rejected".to_owned()
            } else {
                raw_status
            };
            let hypothesis = p
                .effective_changes_description()
                .filter(|s| !s.is_empty())
                .map(|s| compact_excerpt(s, 80));
            let ref_score = match p.parent_id {
                Some(pid) => run
                    .handle
                    .inspect_program(pid)
                    .await
                    .ok()
                    .flatten()
                    .and_then(|par| par.eval_report.as_ref().and_then(|r| r.primary_score))
                    .or(best_score),
                None => best_score,
            };
            let score_delta = p
                .eval_report
                .as_ref()
                .and_then(|r| r.primary_score)
                .zip(ref_score)
                .map(|(s, r)| round_dp(s - r, 4));
            let err_msg = p
                .eval_report
                .as_ref()
                .and_then(|r| r.error_message.as_deref())
                .unwrap_or_else(|| {
                    if status == "rejected" {
                        "rejected by acceptance gate"
                    } else {
                        "evaluation failed"
                    }
                });
            recent_failures.push(FailureSummary {
                id: id.clone(),
                status,
                hypothesis,
                paradigm: p.paradigm.clone(),
                score_delta,
                error_excerpt: compact_excerpt(err_msg, 120),
                log_uri: format!("evolve://runs/{run_id}/programs/{id}/log"),
            });
        }

        let contrast_pair = if matches!(
            ticket.selection.variation_op,
            VariationOpKind::ReEvoShort | VariationOpKind::ReEvoLong
        ) && let Some(ref better) = ticket.parent
            && let Some(&worse_id) = ticket.selection.secondary_parents.first()
        {
            let worse = run.handle.inspect_program(worse_id).await.ok().flatten();
            let b_score = better.eval_report.as_ref().and_then(|r| r.primary_score);
            let w_score = worse
                .as_ref()
                .and_then(|p| p.eval_report.as_ref().and_then(|r| r.primary_score));
            Some(ContrastPairSummary {
                better_id: better.id.to_string(),
                worse_id: worse_id.to_string(),
                score_delta: b_score.zip(w_score).map(|(b, w)| round_dp(b - w, 4)),
                better_source_uri: format!("evolve://runs/{run_id}/programs/{}/source", better.id),
                worse_source_uri: format!("evolve://runs/{run_id}/programs/{worse_id}/source"),
            })
        } else {
            None
        };

        let mcts_node_id = ticket
            .selection
            .prompt_context
            .get("mcts_node_id")
            .and_then(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .or_else(|| v.as_u64().map(|n| n.to_string()))
            });
        let dead_ends: Vec<DeadEndSummary> = ticket
            .dead_ends
            .iter()
            .take(MAX_DEAD_ENDS)
            .map(|d| DeadEndSummary {
                paradigm: d.paradigm.clone(),
                status: d.status.as_str().to_owned(),
                reason: compact_excerpt(d.failure_reason.as_deref().unwrap_or(&d.hypothesis), 100),
            })
            .collect();
        let dream_candidates: Vec<DreamCandidateSummary> = ticket
            .dream_candidates
            .iter()
            .take(3)
            .map(|c| DreamCandidateSummary {
                id: c.id.clone(),
                origin: BranchOriginArg::from_core(c.origin),
                priority: round_dp(c.priority, 3),
                instruction: compact_excerpt(&c.instruction, 120),
                reason: compact_excerpt(&c.reason, 100),
            })
            .collect();
        let specialist_pairs: Vec<SpecialistPairSummary> = ticket
            .specialist_pair
            .as_ref()
            .into_iter()
            .map(|sp| SpecialistPairSummary {
                primary_id: sp.primary_id.to_string(),
                secondary_id: sp.secondary_id.to_string(),
                primary_wins: sp.primary_wins.clone(),
                secondary_wins: sp.secondary_wins.clone(),
            })
            .collect();
        let evaluator_contract_digest =
            ticket
                .evaluator_contract_digest
                .as_ref()
                .map(|d| EvaluatorDigestSummary {
                    detected_kind: d.detected_kind.as_str().to_owned(),
                    cascade_stages: d.cascade_stages.clone(),
                    banned_patterns: d.banned_patterns.iter().take(6).cloned().collect(),
                    summary: d.summary.clone(),
                });
        let top_residual_cluster =
            ticket
                .top_residual_cluster
                .as_ref()
                .map(|c| ResidualClusterSummary {
                    predicate: c.predicate.clone(),
                    residual_time_share_pct: round_dp(c.residual_time_share_pct, 1),
                    mean_cost_ms: round_dp(c.mean_cost_ms, 2),
                    instance_count: c.instance_count,
                });
        let recommended_morphism =
            ticket
                .recommended_morphism
                .as_ref()
                .map(|rb| MorphismRecommendationSummary {
                    kind: rb.blueprint.kind.as_str().to_owned(),
                    direction_id: rb.blueprint.direction_id.clone(),
                    title: rb.blueprint.title.clone(),
                    score: round_dp(rb.score, 2),
                    matched_triggers: rb.matched_triggers.iter().take(4).cloned().collect(),
                });
        let sibling_tabu = ticket.sibling_tabu;
        let slowest_instances: Vec<SlowInstanceSummary> = ticket
            .slowest_instances
            .iter()
            .take(3)
            .map(|(id, ms)| SlowInstanceSummary {
                instance_id: id.clone(),
                cost_ms: round_dp(*ms, 2),
            })
            .collect();
        let mut tpe_suggestion = params
            .include_tpe
            .then_some(ticket.selection.tpe_trial)
            .flatten()
            .map(|t| TpeSuggestion {
                trial_id: t.trial_id,
                params: t.params,
                algorithm: "tpe".to_owned(),
            });
        if params.include_tpe
            && tpe_suggestion.is_none()
            && let Some(ref parent) = ticket.parent
        {
            let param_src = if parent.code.contains("EVOLVE-PARAM(") {
                Some(parent.code.as_str())
            } else {
                parent
                    .candidate_files
                    .values()
                    .find(|s| s.contains("EVOLVE-PARAM("))
                    .map(String::as_str)
            };
            if let Some(src) = param_src
                && let Ok(detail) = run
                    .handle
                    .tpe_suggest_with_options(
                        Some(src),
                        None,
                        TunerAlgorithm::MultivariateTpe,
                        TpeSuggestOptions {
                            client_id: params.client_id,
                            lease_epoch: params.lease_epoch,
                            ..Default::default()
                        },
                    )
                    .await
            {
                tpe_suggestion = Some(TpeSuggestion {
                    trial_id: detail.trial.trial_id,
                    params: detail.trial.params,
                    algorithm: detail.resolved_algorithm,
                });
            }
        }
        let tpe_trial_id = tpe_suggestion.as_ref().map(|t| t.trial_id);

        Ok(NextTaskOutput {
            ticket_id: ticket.ticket_id,
            run_id: run_id.clone(),
            iteration: ticket.iteration,
            island_id: ticket.island_id.index(),
            branch_index: ticket.branch_index,
            variation_op: format!("{:?}", ticket.selection.variation_op).to_ascii_lowercase(),
            recommended_tier: format!("{:?}", ticket.recommended_tier).to_ascii_lowercase(),
            search_mode: SearchModeArg::from_core(ticket.search_mode_directive.mode),
            mode_directive: compact_excerpt(&ticket.search_mode_directive.reason, 160),
            parent: ticket
                .parent
                .as_ref()
                .map(|p| Self::program_meta(&run_id, p, &run.feature_dimensions)),
            inspirations: ticket
                .inspirations
                .iter()
                .take(MAX_INSPIRATIONS)
                .map(|p| Self::program_meta(&run_id, p, &run.feature_dimensions))
                .collect(),
            hotspots: ticket
                .parent
                .as_ref()
                .map(Self::extract_hotspots)
                .unwrap_or_default(),
            bottleneck_attribution: bottleneck_dtos(
                &ticket.bottleneck_attribution,
                MAX_BOTTLENECKS,
            ),
            compile_tax_pct: ticket.compile_tax_pct.map(|v| round_dp(v, 1)),
            dead_ends,
            dream_candidates,
            specialist_pairs,
            evaluator_contract_digest,
            top_residual_cluster,
            recommended_morphism,
            sibling_tabu,
            slowest_instances,
            contrast_pair,
            mcts_node_id,
            evox_needs_strategy_evolution: ticket.evox_needs_strategy_evolution,
            ada_exploration_intensity: ticket
                .ada_exploration_intensity
                .is_finite()
                .then(|| round_dp(ticket.ada_exploration_intensity, 3)),
            tpe_trial_id,
            recent_failures,
            tpe_suggestion,
            insight_excerpt: ticket
                .insights
                .as_ref()
                .map(|i| compact_excerpt(&i.summary, 240)),
            active_regime: Some(ticket.active_regime.as_str().to_owned()),
            regime_reason: ticket
                .regime_reason
                .as_deref()
                .map(|r| compact_excerpt(r, 120)),
            island_role: Some(ticket.island_role.as_str().to_owned()),
            saturation_advice: Some(ticket.saturation_status.advice.as_str().to_owned()),
            idempotent_replay,
            workspace_modified: false,
        })
    }
}
