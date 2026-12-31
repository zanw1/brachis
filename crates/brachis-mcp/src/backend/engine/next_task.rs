//! Compact Reference-over-Value task ticketing (`brachis_next_task`).

use brachis_core::governor::{NextTaskOptions, TpeSuggestOptions};
use brachis_core::model::{IslandId, VariationOpKind};
use brachis_core::storage::sqlite::{CandidateAcceptanceFilter, CandidateQuery};
use brachis_core::tuner::TunerAlgorithm;

use super::{EngineMcpBackend, bottleneck_dtos, round_dp};
use crate::backend::BackendError;
use crate::types::*;

const NEXT_TASK_MAX_BYTES: usize = 1596; // strictly < 400 estimated tokens (ceil(bytes / 4))

/// Strips a redundant leading 36-char UUID from a disclosure entry so it stays readable and lean.
fn compact_disclosure_entry(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    let body = trimmed
        .split_once(' ')
        .filter(|(head, _)| head.len() == 36 && head.bytes().filter(|&b| b == b'-').count() == 4)
        .map_or(trimmed, |(_, rest)| rest.trim());
    compact_excerpt(body, max_chars)
}

/// Drops redundant internal metrics from `ProgramMeta` inside `brachis_next_task` and rounds floats.
fn compact_task_meta(mut meta: ProgramMeta, keep_dims: &[String]) -> ProgramMeta {
    meta.metrics = meta
        .metrics
        .into_iter()
        .filter(|(k, _)| {
            (k != "combined_score" || meta.score.is_none())
                && (keep_dims.contains(k) || matches!(k.as_str(), "code_kb" | "complexity"))
        })
        .map(|(k, v)| (k, round_dp(v, 2)))
        .collect();
    meta
}

/// Enforces the strict `< 400` estimated-token ceiling on `NextTaskOutput` by tightening optional
/// verbose digests while preserving structural routing fields and `brachis://` resource URIs.
fn enforce_next_task_token_budget(out: &mut NextTaskOutput) {
    let serialized_len =
        |v: &NextTaskOutput| serde_json::to_string(v).map_or(usize::MAX, |s| s.len());
    if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
        return;
    }
    if let Some(ref mut r) = out.regime_reason {
        *r = compact_excerpt(r, 48);
    }
    if let Some(ref mut ie) = out.insight_excerpt {
        *ie = compact_excerpt(ie, 96);
    }
    for c in &mut out.dream_candidates {
        c.instruction = compact_excerpt(&c.instruction, 40);
        c.reason = compact_excerpt(&c.reason, 28);
    }
    if let Some(ref mut d) = out.evaluator_contract_digest {
        d.summary = compact_excerpt(&d.summary, 32);
        d.banned_patterns.truncate(3);
        d.cascade_stages.truncate(3);
    }
    if let Some(ref mut rm) = out.recommended_morphism {
        rm.title = compact_excerpt(&rm.title, 36);
        rm.matched_triggers.truncate(2);
    }
    if let Some(ref mut m) = out.asg_minimal {
        if let Some(ref st) = out.asg_state {
            let prefix = format!("s={st} ");
            if let Some(rest) = m.strip_prefix(&prefix) {
                *m = rest.to_owned();
            }
        }
        *m = compact_excerpt(m, 48);
    }
    if let Some(ref mut pd) = out.progressive_disclosure_summary {
        *pd = compact_excerpt(pd, 40);
    }
    out.mode_directive = compact_excerpt(&out.mode_directive, 64);
    if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
        return;
    }
    // Tier 1: drop verbose optional supernet summaries.
    out.asg_minimal = None;
    out.progressive_disclosure_summary = None;
    out.sampled_dag_nodes.clear();
    if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
        return;
    }
    // Tier 2: compact failure/dead-end/bottleneck lists while preserving hypotheses.
    out.recent_failures.truncate(3);
    for f in &mut out.recent_failures {
        if let Some(ref mut h) = f.hypothesis {
            *h = compact_excerpt(h, 40);
        }
        f.error_excerpt = compact_excerpt(&f.error_excerpt, 36);
    }
    out.dead_ends.truncate(3);
    for d in &mut out.dead_ends {
        d.reason = compact_excerpt(&d.reason, 40);
    }
    out.bottleneck_attribution.truncate(2);
    if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
        return;
    }
    // Tier 3: drop dream candidates and task profile metadata.
    out.dream_candidates.clear();
    out.task_profile = None;
    if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
        return;
    }
    // Tier 4: shed inspirations (`[]` still satisfies `len() <= 2` while saving ~275-550 bytes).
    out.inspirations.clear();
    if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
        return;
    }
    // Tier 5: compact `regime_reason` and drop auxiliary telemetry scalars / secondary diagnostics.
    if let Some(ref mut r) = out.regime_reason {
        *r = compact_excerpt(r, 24);
    }
    out.mode_directive = compact_excerpt(&out.mode_directive, 40);
    out.recommended_compute_tier = None;
    out.asg_state = None;
    out.ebr_energy = None;
    out.gap_ratio_eta = None;
    out.ada_exploration_intensity = None;
    out.slowest_instances.clear();
    out.top_residual_cluster = None;
    if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
        return;
    }
    // Tier 6: shed auxiliary supernet/UI labels and tighten list tails while preserving core guidance
    // and `active_operator` so callers always know which supernet operator was dispatched.
    out.saturation_advice = None;
    out.island_role = None;
    if out.phase.as_deref() != Some("ideation") {
        out.phase = None;
    }
    if out.bottleneck_attribution.len() > 1 {
        out.bottleneck_attribution.truncate(1);
    }
    if let Some(ref mut d) = out.evaluator_contract_digest {
        d.banned_patterns.truncate(1);
        d.cascade_stages.truncate(2);
        d.summary = compact_excerpt(&d.summary, 20);
    }
    if let Some(ref mut rm) = out.recommended_morphism {
        rm.matched_triggers.truncate(1);
        rm.title = compact_excerpt(&rm.title, 24);
    }
    if let Some(ref mut bs) = out.bound_sketch {
        bs.combined_plan = compact_excerpt(&bs.combined_plan, 36);
    }
    if let Some(ref mut ie) = out.insight_excerpt {
        *ie = compact_excerpt(ie, 64);
    }
    if let Some(ref mut r) = out.regime_reason {
        *r = compact_excerpt(r, 20);
    }
    if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
        return;
    }
    // Tier 7: shed one optional field at a time so `recent_failures` (`<= 3`) and `regime_reason`
    // survive unless every lower-priority guidance field has already been dropped.
    if !out.specialist_pairs.is_empty() {
        out.specialist_pairs.clear();
        if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
            return;
        }
    }
    out.active_regime = None;
    for f in out.recent_failures.iter_mut().skip(1) {
        f.hypothesis = None;
        f.error_excerpt = compact_excerpt(&f.error_excerpt, 20);
    }
    if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
        return;
    }
    if out.recommended_morphism.is_some() {
        out.recommended_morphism = None;
        if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
            return;
        }
    }
    if out.evaluator_contract_digest.is_some() {
        out.evaluator_contract_digest = None;
        if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
            return;
        }
    }
    if out.insight_excerpt.is_some() {
        out.insight_excerpt = None;
        if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
            return;
        }
    }
    if !out.hotspots.is_empty() {
        out.hotspots.clear();
        if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
            return;
        }
    }
    out.compile_tax_pct = None;
    out.bottleneck_attribution.clear();
    out.mode_directive = compact_excerpt(&out.mode_directive, 16);
    if let Some(ref mut p) = out.parent {
        p.metrics.clear();
        p.variation_op = None;
    }
    if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
        return;
    }
    if out.bound_sketch.is_some() {
        out.bound_sketch = None;
        if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
            return;
        }
    }
    if out.dead_ends.len() > 1 {
        out.dead_ends.truncate(1);
        if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
            return;
        }
    }
    if out.recent_failures.len() > 2 {
        out.recent_failures.truncate(2);
        if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
            return;
        }
    }
    if out.recent_failures.len() > 1 {
        out.recent_failures.truncate(1);
        if serialized_len(out) <= NEXT_TASK_MAX_BYTES {
            return;
        }
    }
    out.regime_reason = None;
}

impl EngineMcpBackend {
    pub(super) async fn next_task_impl(
        &self,
        params: NextTaskParams,
    ) -> Result<NextTaskOutput, BackendError> {
        Self::reject_ser(&params)?;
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
                log_uri: format!("brachis://runs/{run_id}/programs/{id}/log"),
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
                better_source_uri: format!("brachis://runs/{run_id}/programs/{}/source", better.id),
                worse_source_uri: format!("brachis://runs/{run_id}/programs/{worse_id}/source"),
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
        let supernet_ext = ticket.supernet_ext.as_ref();
        let active_operator = supernet_ext.map(|ext| ext.active_operator.as_str().to_owned());
        let sampled_dag_nodes = supernet_ext
            .map(|ext| {
                ext.sampled_dag_nodes
                    .iter()
                    .take(4)
                    .map(|n| n.as_str().to_owned())
                    .collect()
            })
            .unwrap_or_default();
        let ebr_energy = supernet_ext
            .filter(|ext| ext.ebr_energy.is_finite())
            .map(|ext| round_dp(ext.ebr_energy, 3));
        let ebr_converged = supernet_ext.is_some_and(|ext| ext.ebr_converged);
        let asg_state = supernet_ext
            .map(|ext| ext.asg_state.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let asg_minimal = supernet_ext
            .map(|ext| ext.asg_minimal.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| compact_excerpt(s, 160));
        let recommended_compute_tier = supernet_ext
            .map(|ext| ext.recommended_compute_tier.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let progressive_disclosure_summary =
            ticket.progressive_disclosure.as_ref().and_then(|pd| {
                let first = pd
                    .recent_detailed_deltas
                    .first()
                    .or_else(|| pd.distant_from_to_summaries.first())?;
                let compacted = compact_disclosure_entry(first, 120);
                (!compacted.is_empty()).then_some(compacted)
            });

        let gap_ratio_eta = run
            .handle
            .task_profile_snapshot()
            .await
            .and_then(|tp| tp.gap_ratio_eta)
            .filter(|v| v.is_finite())
            .map(|v| round_dp(v, 3));

        let mut out = NextTaskOutput {
            ticket_id: ticket.ticket_id,
            run_id: run_id.clone(),
            iteration: ticket.iteration,
            island_id: ticket.island_id.index(),
            branch_index: ticket.branch_index,
            variation_op: format!("{:?}", ticket.selection.variation_op).to_ascii_lowercase(),
            recommended_tier: format!("{:?}", ticket.recommended_tier).to_ascii_lowercase(),
            search_mode: SearchModeArg::from_core(ticket.search_mode_directive.mode),
            mode_directive: compact_excerpt(&ticket.search_mode_directive.reason, 160),
            parent: ticket.parent.as_ref().map(|p| {
                compact_task_meta(
                    Self::program_meta(&run_id, p, &run.feature_dimensions),
                    &run.feature_dimensions,
                )
            }),
            inspirations: ticket
                .inspirations
                .iter()
                .take(MAX_INSPIRATIONS)
                .map(|p| {
                    compact_task_meta(
                        Self::program_meta(&run_id, p, &run.feature_dimensions),
                        &run.feature_dimensions,
                    )
                })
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
            phase: Some(match ticket.phase {
                brachis_core::governor::supernet::TicketPhase::Ideation => "ideation".to_owned(),
                brachis_core::governor::supernet::TicketPhase::Implementation => {
                    "implementation".to_owned()
                }
            }),
            bound_sketch: ticket.bound_sketch.as_ref().map(|s| CompositeSketchDto {
                sketch_id: s.sketch_id.clone(),
                observation_ids: s.observation_ids.clone(),
                combined_plan: s.combined_plan.clone(),
                dispatched_count: s.dispatched_count,
            }),
            task_profile: ticket.task_profile.as_ref().map(TaskProfileDto::from),
            gap_ratio_eta,
            active_operator,
            sampled_dag_nodes,
            ebr_energy,
            ebr_converged,
            asg_state,
            asg_minimal,
            recommended_compute_tier,
            bytecode_quotas_active: ticket.bytecode_quotas_active,
            progressive_disclosure_summary,
            ada_needs_meta_guidance: ticket.ada_needs_meta_guidance,
            idempotent_replay,
            workspace_modified: false,
        };
        enforce_next_task_token_budget(&mut out);
        Ok(out)
    }
}
