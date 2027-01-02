//! Compact Reference-over-Value task ticketing (`brachis_evolve(action="ask_ticket")`).

use brachis_core::governor::{NextTaskOptions, TpeSuggestOptions};
use brachis_core::model::{IslandId, VariationOpKind};
use brachis_core::storage::sqlite::{CandidateAcceptanceFilter, CandidateQuery};
use brachis_core::tuner::TunerAlgorithm;

use super::{EngineBackend, bottleneck_dtos, round_dp};
use crate::error::ApiError;
use crate::types::*;

const NEXT_TASK_COMPACT_MAX_BYTES: usize = 1596; // strictly < 400 estimated tokens (ceil(bytes / 4))
const NEXT_TASK_FULL_MAX_BYTES: usize = 8192;

/// Strips a redundant leading 36-char UUID from a disclosure entry so it stays readable and lean.
fn compact_disclosure_entry(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    let body = trimmed
        .split_once(' ')
        .filter(|(head, _)| head.len() == 36 && head.bytes().filter(|&b| b == b'-').count() == 4)
        .map_or(trimmed, |(_, rest)| rest.trim());
    compact_excerpt(body, max_chars)
}

/// Drops redundant internal metrics from `ProgramMeta` inside `brachis_evolve(action="ask_ticket")` and rounds floats.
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

/// Enforces the dual-tier byte budget on [`NextTaskOutput`]:
/// - `"full"` (`<= 8192 B`): never drops `inspirations`, `recent_failures`, `dead_ends`,
///   `dream_candidates`, `bottleneck_attribution`, `specialist_pairs`, or `primitive_digest`.
/// - `"compact"` (default, `<= 1596 B`): sheds decorative supernet telemetry FIRST (`asg_minimal`,
///   `ebr_energy`, `sampled_dag_nodes`, `progressive_disclosure_summary`, `recommended_compute_tier`)
///   while preserving `inspirations`, `recent_failures`, and `dead_ends` longest.
fn enforce_next_task_token_budget(out: &mut NextTaskOutput, is_full: bool) {
    let serialized_len =
        |v: &NextTaskOutput| serde_json::to_string(v).map_or(usize::MAX, |s| s.len());
    let budget = if is_full {
        NEXT_TASK_FULL_MAX_BYTES
    } else {
        NEXT_TASK_COMPACT_MAX_BYTES
    };
    if serialized_len(out) <= budget {
        return;
    }

    // Tier 1 (both modes): drop decorative supernet telemetry FIRST before touching guidance.
    out.asg_minimal = None;
    out.ebr_energy = None;
    out.sampled_dag_nodes.clear();
    out.progressive_disclosure_summary = None;
    out.recommended_compute_tier = None;
    out.asg_state = None;
    out.ebr_converged = false;
    if serialized_len(out) <= budget {
        return;
    }

    if is_full {
        // Full mode: compact verbose prose excerpts if somehow above 8 KiB, NEVER dropping core lists.
        if let Some(ref mut pd) = out.primitive_digest {
            *pd = compact_excerpt(pd, 320);
        }
        if let Some(ref mut ie) = out.insight_excerpt {
            *ie = compact_excerpt(ie, 160);
        }
        out.mode_directive = compact_excerpt(&out.mode_directive, 120);
        for c in &mut out.dream_candidates {
            c.instruction = compact_excerpt(&c.instruction, 80);
            c.reason = compact_excerpt(&c.reason, 64);
        }
        for f in &mut out.recent_failures {
            if let Some(ref mut h) = f.hypothesis {
                *h = compact_excerpt(h, 64);
            }
            f.error_excerpt = compact_excerpt(&f.error_excerpt, 80);
        }
        for d in &mut out.dead_ends {
            d.reason = compact_excerpt(&d.reason, 64);
        }
        if serialized_len(out) <= budget {
            return;
        }
        out.task_profile = None;
        out.bound_sketch = None;
        out.evaluator_contract_digest = None;
        out.recommended_morphism = None;
        out.top_residual_cluster = None;
        out.slowest_instances.clear();
        return;
    }

    // Compact Tier 2: tighten verbose prose excerpts and redundant metrics WITHOUT dropping items.
    if let Some(ref mut r) = out.regime_reason {
        *r = compact_excerpt(r, 40);
    }
    if let Some(ref mut ie) = out.insight_excerpt {
        *ie = compact_excerpt(ie, 72);
    }
    if let Some(ref mut pd) = out.primitive_digest {
        *pd = compact_excerpt(pd, 96);
    }
    if let Some(ref mut rr) = out.recommended_recombination {
        *rr = compact_excerpt(rr, 88);
    }
    for c in &mut out.dream_candidates {
        c.instruction = compact_excerpt(&c.instruction, 40);
        c.reason = compact_excerpt(&c.reason, 28);
    }
    if let Some(ref mut d) = out.evaluator_contract_digest {
        d.summary = compact_excerpt(&d.summary, 28);
        d.banned_patterns.truncate(2);
        d.cascade_stages.truncate(3);
    }
    if let Some(ref mut rm) = out.recommended_morphism {
        rm.title = compact_excerpt(&rm.title, 32);
        rm.matched_triggers.truncate(2);
    }
    for f in &mut out.recent_failures {
        if let Some(ref mut h) = f.hypothesis {
            *h = compact_excerpt(h, 36);
        }
        f.error_excerpt = compact_excerpt(&f.error_excerpt, 32);
    }
    for d in &mut out.dead_ends {
        d.reason = compact_excerpt(&d.reason, 36);
    }
    if let Some(ref mut p) = out.parent {
        p.metrics.clear();
        p.variation_op = None;
    }
    for insp in &mut out.inspirations {
        insp.metrics.clear();
        insp.variation_op = None;
    }
    out.mode_directive = compact_excerpt(&out.mode_directive, 56);
    if serialized_len(out) <= budget {
        return;
    }

    // Compact Tier 3: shed secondary diagnostics & auxiliary labels one step at a time while
    // preserving `inspirations`, `recent_failures`, `dead_ends`, `evaluator_contract_digest`,
    // `recommended_morphism`, and `regime_reason`.
    out.task_profile = None;
    out.ada_exploration_intensity = None;
    out.slowest_instances.clear();
    out.top_residual_cluster = None;
    if serialized_len(out) <= budget {
        return;
    }
    out.saturation_advice = None;
    out.island_role = None;
    out.active_regime = None;
    if let Some(ref mut bs) = out.bound_sketch {
        bs.combined_plan = compact_excerpt(&bs.combined_plan, 36);
    }
    if serialized_len(out) <= budget {
        return;
    }
    if out.primitive_digest.is_some() {
        out.primitive_digest = None;
        if serialized_len(out) <= budget {
            return;
        }
    }
    if out.recommended_recombination.is_some() {
        out.recommended_recombination = None;
        if serialized_len(out) <= budget {
            return;
        }
    }
    if !out.pending_confirm_ids.is_empty() {
        out.pending_confirm_ids.truncate(2);
        if serialized_len(out) <= budget {
            return;
        }
        out.pending_confirm_ids.clear();
        if serialized_len(out) <= budget {
            return;
        }
    }
    if !out.specialist_pairs.is_empty() {
        out.specialist_pairs.clear();
        if serialized_len(out) <= budget {
            return;
        }
    }
    if !out.hotspots.is_empty() {
        out.hotspots.clear();
        if serialized_len(out) <= budget {
            return;
        }
    }
    if out.bottleneck_attribution.len() > 1 {
        out.bottleneck_attribution.truncate(1);
        if serialized_len(out) <= budget {
            return;
        }
    }
    if out.bound_sketch.is_some() {
        out.bound_sketch = None;
        if serialized_len(out) <= budget {
            return;
        }
    }
    if !out.dream_candidates.is_empty() {
        out.dream_candidates.clear();
        if serialized_len(out) <= budget {
            return;
        }
    }
    if out.insight_excerpt.is_some() {
        out.insight_excerpt = None;
        if serialized_len(out) <= budget {
            return;
        }
    }
    if out.phase.as_deref() != Some("ideation") && out.phase.is_some() {
        out.phase = None;
        if serialized_len(out) <= budget {
            return;
        }
    }
    if out.gap_ratio_eta.is_some() {
        out.gap_ratio_eta = None;
        if serialized_len(out) <= budget {
            return;
        }
    }
    out.mode_directive = compact_excerpt(&out.mode_directive, 24);
    if serialized_len(out) <= budget {
        return;
    }

    // Compact Tier 4: shed synthesis helpers before touching core profiling (`compile_tax_pct`,
    // `bottleneck_attribution`) or `inspirations` / `recent_failures` / `dead_ends`.
    if out.recommended_morphism.is_some() {
        out.recommended_morphism = None;
        if serialized_len(out) <= budget {
            return;
        }
    }
    if out.evaluator_contract_digest.is_some() {
        out.evaluator_contract_digest = None;
        if serialized_len(out) <= budget {
            return;
        }
    }
    if !out.bottleneck_attribution.is_empty() {
        out.bottleneck_attribution.clear();
        if serialized_len(out) <= budget {
            return;
        }
    }
    if out.compile_tax_pct.is_some() {
        out.compile_tax_pct = None;
        if serialized_len(out) <= budget {
            return;
        }
    }

    // Compact Tier 5 (LAST RESORT): compact secondary failure/dead-end tails while keeping
    // `recent_failures` (up to 3, preserving fails[0].hypothesis), `dead_ends`, and `inspirations`
    // as long as possible within the 1596-byte ceiling.
    out.recent_failures.truncate(3);
    out.dead_ends.truncate(3);
    for f in out.recent_failures.iter_mut().skip(1) {
        f.hypothesis = None;
        f.error_excerpt = compact_excerpt(&f.error_excerpt, 20);
    }
    if let Some(ref mut r) = out.regime_reason {
        *r = compact_excerpt(r, 20);
    }
    out.mode_directive = compact_excerpt(&out.mode_directive, 16);
    if serialized_len(out) <= budget {
        return;
    }
    while out.inspirations.len() > 1 && serialized_len(out) > budget {
        out.inspirations.pop();
    }
    if serialized_len(out) > budget && !out.inspirations.is_empty() {
        out.inspirations.clear();
    }
    if serialized_len(out) <= budget {
        return;
    }
    while out.dead_ends.len() > 1 && serialized_len(out) > budget {
        out.dead_ends.pop();
    }
    if serialized_len(out) <= budget {
        return;
    }
    while out.recent_failures.len() > 2 && serialized_len(out) > budget {
        out.recent_failures.pop();
    }
    while out.recent_failures.len() > 1 && serialized_len(out) > budget {
        out.recent_failures.pop();
    }
    if serialized_len(out) > budget {
        out.regime_reason = None;
    }
}

impl EngineBackend {
    pub(super) async fn next_task_impl(
        &self,
        params: NextTaskParams,
    ) -> Result<NextTaskOutput, ApiError> {
        Self::reject_ser(&params)?;
        let is_full = match params.detail.as_deref().map(str::trim) {
            None | Some("") => false,
            Some(d) if d.eq_ignore_ascii_case("compact") => false,
            Some(d) if d.eq_ignore_ascii_case("full") => true,
            Some(other) => {
                return Err(ApiError::InvalidInput(format!(
                    "invalid detail {other:?}; expected 'compact' or 'full'"
                )));
            }
        };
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
            .map_err(|e| ApiError::InvalidInput(e.to_string()))?;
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
        // In compact mode (`detail != "full"`), skip constructing decorative supernet telemetry
        // fields upfront instead of allocating them only to drop them under the 1,596B ceiling.
        let (
            sampled_dag_nodes,
            ebr_energy,
            ebr_converged,
            asg_state,
            asg_minimal,
            recommended_compute_tier,
        ) = if is_full {
            (
                supernet_ext
                    .map(|ext| {
                        ext.sampled_dag_nodes
                            .iter()
                            .take(4)
                            .map(|n| n.as_str().to_owned())
                            .collect()
                    })
                    .unwrap_or_default(),
                supernet_ext
                    .filter(|ext| ext.ebr_energy.is_finite())
                    .map(|ext| round_dp(ext.ebr_energy, 3)),
                supernet_ext.is_some_and(|ext| ext.ebr_converged),
                supernet_ext
                    .map(|ext| ext.asg_state.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned),
                supernet_ext
                    .map(|ext| ext.asg_minimal.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| compact_excerpt(s, 160)),
                supernet_ext
                    .map(|ext| ext.recommended_compute_tier.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned),
            )
        } else {
            (Vec::new(), None, false, None, None, None)
        };
        let progressive_disclosure_summary = if is_full {
            ticket.progressive_disclosure.as_ref().and_then(|pd| {
                let first = pd
                    .recent_detailed_deltas
                    .first()
                    .or_else(|| pd.distant_from_to_summaries.first())?;
                let compacted = compact_disclosure_entry(first, 120);
                (!compacted.is_empty()).then_some(compacted)
            })
        } else {
            None
        };

        let (top_cegis_counterexample, proxy_mirage_detected, proxy_mirage_events) = if is_full {
            let archive = run.handle.counterexample_archive().await;
            let top_ce = archive
                .entries()
                .iter()
                .max_by(|a, b| a.complexity_regret.total_cmp(&b.complexity_regret))
                .map(|entry| CegisCounterexampleDto {
                    input_sha256: entry.input_sha256.clone(),
                    input_preview: compact_excerpt(&entry.input_utf8_lossy(), 160),
                    verdict_kind: entry.verdict_kind.clone(),
                    complexity_regret: round_dp(entry.complexity_regret, 3),
                    original_len: entry.original_len,
                    shrunk_len: entry.shrunk_len,
                })
                .or_else(|| {
                    let latch_path = brachis_core::cegis::cegis_smoke_cases_path(
                        &run.base_config.state_dir,
                        &run_id,
                    );
                    brachis_core::cegis::load_latched_counterexamples_jsonl(&latch_path)
                        .ok()
                        .and_then(|cases| {
                            cases
                                .into_iter()
                                .max_by(|a, b| a.complexity_regret.total_cmp(&b.complexity_regret))
                                .map(|c| CegisCounterexampleDto {
                                    input_sha256: c.input_sha256,
                                    input_preview: compact_excerpt(&c.input_utf8, 160),
                                    verdict_kind: c.verdict_kind,
                                    complexity_regret: round_dp(c.complexity_regret, 3),
                                    original_len: c.shrunk_len,
                                    shrunk_len: c.shrunk_len,
                                })
                        })
                });
            let (mirage_detected, mirage_events) = run
                .handle
                .list_bandit_states()
                .await
                .ok()
                .and_then(|rows| {
                    rows.into_iter()
                        .find(|r| r.name == "proxy_mirage_state")
                        .map(|r| {
                            let detected = r
                                .state
                                .get("mirage_detected")
                                .and_then(serde_json::Value::as_bool)
                                .unwrap_or(false);
                            let events = r
                                .state
                                .get("mirage_events")
                                .and_then(serde_json::Value::as_u64)
                                .filter(|&v| v > 0);
                            (detected, events)
                        })
                })
                .unwrap_or((false, None));
            (top_ce, mirage_detected, mirage_events)
        } else {
            (None, false, None)
        };

        let gap_ratio_eta = run
            .handle
            .task_profile_snapshot()
            .await
            .and_then(|tp| tp.gap_ratio_eta)
            .filter(|v| v.is_finite())
            .map(|v| round_dp(v, 3));
        let raw_prim_digest = run.handle.primitive_bank().await.format_library_digest(3);
        let primitive_digest = (!raw_prim_digest.trim().is_empty())
            .then(|| compact_excerpt(&raw_prim_digest, if is_full { 600 } else { 180 }));
        let pending_confirm_ids: Vec<String> = run
            .handle
            .pending_confirm_candidates()
            .await
            .into_iter()
            .map(|c| c.candidate_id.to_string())
            .collect();
        let recommended_recombination = run.handle.recommended_recombination().await;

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
            primitive_digest,
            pending_confirm_ids,
            recommended_recombination,
            ada_needs_meta_guidance: ticket.ada_needs_meta_guidance,
            top_cegis_counterexample,
            proxy_mirage_detected,
            proxy_mirage_events,
            idempotent_replay,
            workspace_modified: false,
        };
        enforce_next_task_token_budget(&mut out, is_full);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn mk_rich_next_task_output() -> NextTaskOutput {
        NextTaskOutput {
            ticket_id: "01950000-0000-7000-8000-000000000001".to_owned(),
            run_id: "dual-tier-run".to_owned(),
            iteration: 7,
            island_id: 1,
            branch_index: Some(1),
            variation_op: "crossover".to_owned(),
            recommended_tier: "fast".to_owned(),
            search_mode: SearchModeArg::StructuralRefactor,
            mode_directive:
                "Combine two stepping stones with orthogonal pruning strengths across instances"
                    .to_owned(),
            parent: Some(ProgramMeta {
                id: "01950000-0000-7000-8000-000000000010".to_owned(),
                parent_id: None,
                island_id: 1,
                generation: 2,
                score: Some(12.34),
                status: "stepping_stone".to_owned(),
                acceptance_state: Some("stepping_stone".to_owned()),
                is_migrant: false,
                variation_op: Some("e1_explore".to_owned()),
                metrics: BTreeMap::from([("code_kb".to_owned(), 2.4)]),
                source_uri: "brachis://runs/dual-tier-run/programs/p10/source".to_owned(),
            }),
            inspirations: vec![ProgramMeta {
                id: "01950000-0000-7000-8000-000000000011".to_owned(),
                parent_id: None,
                island_id: 0,
                generation: 2,
                score: Some(12.1),
                status: "stepping_stone".to_owned(),
                acceptance_state: Some("stepping_stone".to_owned()),
                is_migrant: false,
                variation_op: None,
                metrics: BTreeMap::new(),
                source_uri: "brachis://runs/dual-tier-run/programs/p11/source".to_owned(),
            }],
            hotspots: vec![HotspotSummary {
                function: "solve".to_owned(),
                location: "solve.py:12".to_owned(),
                pct_time: 82.0,
            }],
            bottleneck_attribution: vec![BottleneckSummary {
                name: "inner_search".to_owned(),
                ms: 42.5,
                pct: 79.2,
                is_compile_tax: false,
            }],
            compile_tax_pct: Some(5.2),
            dead_ends: vec![DeadEndSummary {
                paradigm: "naive_ilp".to_owned(),
                status: "refuted".to_owned(),
                reason: "timed out on dense instances".to_owned(),
            }],
            dream_candidates: vec![DreamCandidateSummary {
                id: "dir_bitmask".to_owned(),
                origin: BranchOriginArg::Combination,
                priority: 0.91,
                instruction: "Combine bitmask dominance with dual pruning".to_owned(),
                reason: "orthogonal gains".to_owned(),
            }],
            specialist_pairs: vec![SpecialistPairSummary {
                primary_id: "p10".to_owned(),
                secondary_id: "p11".to_owned(),
                primary_wins: vec!["inst_a".to_owned()],
                secondary_wins: vec!["inst_b".to_owned()],
            }],
            evaluator_contract_digest: None,
            top_residual_cluster: None,
            recommended_morphism: None,
            sibling_tabu: Vec::new(),
            slowest_instances: vec![SlowInstanceSummary {
                instance_id: "inst_hard".to_owned(),
                cost_ms: 19.8,
            }],
            contrast_pair: None,
            mcts_node_id: None,
            evox_needs_strategy_evolution: false,
            ada_exploration_intensity: Some(0.45),
            tpe_trial_id: None,
            recent_failures: vec![FailureSummary {
                id: "p09".to_owned(),
                status: "failed".to_owned(),
                hypothesis: Some("bad bitshift".to_owned()),
                paradigm: Some("bitmask".to_owned()),
                score_delta: Some(-1.2),
                error_excerpt: "AssertionError on edge case".to_owned(),
                log_uri: "brachis://runs/dual-tier-run/programs/p09/log".to_owned(),
            }],
            tpe_suggestion: None,
            insight_excerpt: Some("Bitmask reduction cut search nodes by 40%".to_owned()),
            active_regime: Some("combinatorial_search".to_owned()),
            regime_reason: Some("combinatorial profile".to_owned()),
            island_role: Some("orthogonal_exploration".to_owned()),
            saturation_advice: Some("continue".to_owned()),
            phase: Some("implementation".to_owned()),
            bound_sketch: None,
            task_profile: None,
            gap_ratio_eta: Some(1.42),
            active_operator: Some("gepa_three_way_merge".to_owned()),
            sampled_dag_nodes: vec![
                "plan_sketch".to_owned(),
                "gepa_three_way_merge".to_owned(),
                "micro_slot_refine".to_owned(),
            ],
            ebr_energy: Some(0.312),
            ebr_converged: true,
            asg_state: Some("explore".to_owned()),
            asg_minimal: Some(
                "s=explore next=merge decorative telemetry padding string for shedding test"
                    .to_owned(),
            ),
            recommended_compute_tier: Some("fast_screen".to_owned()),
            bytecode_quotas_active: false,
            progressive_disclosure_summary: Some(
                "recent delta from p08 to p10 decorative summary padding".to_owned(),
            ),
            primitive_digest: Some(
                "popcount_step(mask) -> int [util=14, occ=3, verified=true] (bit_count mask)"
                    .to_owned(),
            ),
            pending_confirm_ids: vec!["01950000-0000-7000-8000-000000000010".to_owned()],
            recommended_recombination: Some(
                "recombine gen>=3 crossover/gepa_merge from p10 + p11".to_owned(),
            ),
            ada_needs_meta_guidance: false,
            top_cegis_counterexample: None,
            proxy_mirage_detected: false,
            proxy_mirage_events: None,
            idempotent_replay: false,
            workspace_modified: false,
        }
    }

    #[test]
    fn compact_sheds_supernet_telemetry_first_while_preserving_core_lists() {
        let mut out = mk_rich_next_task_output();
        enforce_next_task_token_budget(&mut out, false);
        let serialized = serde_json::to_string(&out).expect("serialize compact");
        assert!(
            serialized.len() <= NEXT_TASK_COMPACT_MAX_BYTES,
            "compact exceeded {NEXT_TASK_COMPACT_MAX_BYTES} B: {} B",
            serialized.len()
        );
        // Decorative supernet telemetry dropped first:
        assert!(out.asg_minimal.is_none());
        assert!(out.ebr_energy.is_none());
        assert!(out.sampled_dag_nodes.is_empty());
        assert!(out.progressive_disclosure_summary.is_none());
        assert!(out.recommended_compute_tier.is_none());
        // Core guidance preserved:
        assert!(
            !out.inspirations.is_empty(),
            "inspirations must be preserved"
        );
        assert!(
            !out.recent_failures.is_empty(),
            "recent_failures must be preserved"
        );
        assert!(!out.dead_ends.is_empty(), "dead_ends must be preserved");
    }

    #[test]
    fn full_mode_never_drops_core_guidance_or_primitive_digest() {
        let mut out = mk_rich_next_task_output();
        enforce_next_task_token_budget(&mut out, true);
        let serialized = serde_json::to_string(&out).expect("serialize full");
        assert!(
            serialized.len() <= NEXT_TASK_FULL_MAX_BYTES,
            "full exceeded {NEXT_TASK_FULL_MAX_BYTES} B: {} B",
            serialized.len()
        );
        assert!(!out.inspirations.is_empty());
        assert!(!out.recent_failures.is_empty());
        assert!(!out.dead_ends.is_empty());
        assert!(!out.dream_candidates.is_empty());
        assert!(!out.bottleneck_attribution.is_empty());
        assert!(!out.specialist_pairs.is_empty());
        assert!(out.primitive_digest.is_some());
        assert!(!out.pending_confirm_ids.is_empty());
        assert!(out.recommended_recombination.is_some());
    }
}
