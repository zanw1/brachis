//! Multi-file candidate diff reporting (`get_diff`) and compact Fork-and-Flush Markdown
//! handoff brief synthesis (`handoff_brief`) for [`EngineHandle`].

use similar::TextDiff;

use crate::code::{has_evolve_blocks, immutable_regions_identical};
use crate::error::{BrachisError, Result};
use crate::model::{CandidateId, DiffReport, IslandScope};
use crate::selection::compute_amdahl_attribution;
use crate::traits::ArchiveIndex;
use crate::workspace::check_scope_violations;

use super::handle::EngineHandle;
use super::types::MAX_HANDOFF_BRIEF_BYTES;

impl EngineHandle {
    /// Computes a structured [`DiffReport`] between a candidate and its parent (or `against_id`),
    /// covering both single-file and multi-file `candidate_files` candidates.
    pub async fn get_diff(
        &self,
        candidate_id: CandidateId,
        against_id: Option<CandidateId>,
    ) -> Result<DiffReport> {
        let cand = self
            .inspect_program(candidate_id)
            .await?
            .ok_or_else(|| BrachisError::NotFound(format!("candidate {candidate_id} not found")))?;
        let base_prog = match against_id.or(cand.parent_id) {
            Some(pid) => self.inspect_program(pid).await?,
            None => None,
        };
        let (scope, strict_empty_scope) = {
            let gov = self.inner.lock().await;
            (gov.config.scope.clone(), gov.profile.strict_empty_scope)
        };

        let (mut added_lines, mut removed_lines) = (0usize, 0usize);
        let mut changed_files = Vec::new();
        let mut unified_diff = String::new();
        let mut blocks_intact = true;

        let base_has_files = base_prog
            .as_ref()
            .is_some_and(|p| !p.candidate_files.is_empty());
        if !cand.candidate_files.is_empty() || base_has_files {
            let mut all_paths = std::collections::BTreeSet::new();
            if let Some(ref bp) = base_prog {
                all_paths.extend(bp.candidate_files.keys().cloned());
            }
            all_paths.extend(cand.candidate_files.keys().cloned());
            let fallback_base_ep = base_prog
                .as_ref()
                .filter(|p| p.candidate_files.is_empty())
                .and_then(|p| {
                    p.entrypoint_path
                        .as_deref()
                        .or(cand.entrypoint_path.as_deref())
                });
            let fallback_cand_ep = cand
                .candidate_files
                .is_empty()
                .then(|| {
                    cand.entrypoint_path.as_deref().or_else(|| {
                        base_prog
                            .as_ref()
                            .and_then(|p| p.entrypoint_path.as_deref())
                    })
                })
                .flatten();
            for path in all_paths {
                let old_src = base_prog
                    .as_ref()
                    .and_then(|p| {
                        p.candidate_files
                            .get(&path)
                            .map(String::as_str)
                            .or_else(|| {
                                (fallback_base_ep == Some(path.as_str())).then_some(p.code.as_str())
                            })
                    })
                    .unwrap_or("");
                let new_src = cand
                    .candidate_files
                    .get(&path)
                    .map(String::as_str)
                    .or_else(|| {
                        (fallback_cand_ep == Some(path.as_str())).then_some(cand.code.as_str())
                    })
                    .unwrap_or("");
                if has_evolve_blocks(old_src) && !immutable_regions_identical(old_src, new_src) {
                    blocks_intact = false;
                }
                if old_src == new_src {
                    continue;
                }
                changed_files.push(path.clone());
                let diff = TextDiff::from_lines(old_src, new_src);
                for ch in diff.iter_all_changes() {
                    match ch.tag() {
                        similar::ChangeTag::Insert => added_lines += 1,
                        similar::ChangeTag::Delete => removed_lines += 1,
                        similar::ChangeTag::Equal => {}
                    }
                }
                unified_diff.push_str(
                    &diff
                        .unified_diff()
                        .context_radius(3)
                        .header(&format!("a/{path}"), &format!("b/{path}"))
                        .to_string(),
                );
            }
        } else {
            let base_code = base_prog.as_ref().map_or("", |p| p.code.as_str());
            let diff = TextDiff::from_lines(base_code, &cand.code);
            for ch in diff.iter_all_changes() {
                match ch.tag() {
                    similar::ChangeTag::Insert => added_lines += 1,
                    similar::ChangeTag::Delete => removed_lines += 1,
                    similar::ChangeTag::Equal => {}
                }
            }
            let target_label = cand
                .entrypoint_path
                .as_deref()
                .unwrap_or("program")
                .to_owned();
            unified_diff = diff
                .unified_diff()
                .context_radius(3)
                .header(&format!("a/{target_label}"), &format!("b/{target_label}"))
                .to_string();
            changed_files.push(target_label);
            blocks_intact =
                !has_evolve_blocks(base_code) || immutable_regions_identical(base_code, &cand.code);
        }

        let scope_paths: Vec<String> = if !cand.candidate_files.is_empty() {
            cand.candidate_files.keys().cloned().collect()
        } else {
            cand.entrypoint_path.iter().cloned().collect()
        };
        let outside_scope_paths = if scope_paths.is_empty() {
            Vec::new()
        } else {
            check_scope_violations(&scope_paths, &scope, strict_empty_scope)
        };

        Ok(DiffReport {
            added_lines,
            removed_lines,
            changed_files,
            unified_diff,
            outside_scope_paths,
            blocks_intact,
        })
    }

    /// Generates a compact <=2.5 KB Fork-and-Flush Markdown handoff brief for fresh agent contexts,
    /// pinning anomalies, in-flight objects, next_action, and forbidden_actions in the non-truncated
    /// first screen (`Section 5.1`, `E09`).
    pub async fn handoff_brief(&self) -> Result<String> {
        let mut rec = self
            .recovery_state(super::RecoveryStateQuery {
                page_limit: 4,
                ..Default::default()
            })
            .await?;
        let gate_counts = self.gate_attribution_summary().await;
        let proxy_mirage = self.proxy_mirage_state().await;
        let pending_confirm = self.pending_confirm_candidates().await;
        let op_weights = self.operator_bandit_weights().await;
        let gov = self.inner.lock().await;
        if rec.next_step.next_action == super::NextRecoveryAction::CompleteActiveTicket
            && gov.plan_search.has_sketches()
            && let Some(ref tid) = rec.next_step.target_object_id
            && gov
                .active_tickets
                .get(tid)
                .is_some_and(|t| t.phase == super::supernet::TicketPhase::Ideation)
        {
            rec.next_step.next_action = super::NextRecoveryAction::RequestTicket;
            rec.next_step.target_object_id = None;
            rec.next_step.preconditions.clear();
            rec.next_step.reason = "observations submitted and implementation sketches unlocked; request a fresh implementation ticket".to_owned();
            rec.next_step.allowed_actions = vec![
                "brachis_evolve(action=\"ask_ticket\")".to_owned(),
                "brachis_synthesize(action=\"tpe_suggest\")".to_owned(),
            ];
            rec.next_step
                .forbidden_actions
                .retain(|a| a != "brachis_evolve(action=\"ask_ticket\")");
        }
        let p = &gov.progress;
        let speedup = gov.speedup_vs_seed();
        let latched_cegis = gov.latched_cegis_count();
        let top = gov.archive.top_k(&IslandScope::Global, 3);
        let specialist_pair = gov.find_specialist_pair();
        let (bottlenecks, compile_tax_pct) =
            compute_amdahl_attribution(&gov.active_phase_breakdown_ms, gov.active_compile_tax_ms);
        let directive = gov.paradigm_scheduler.select_mode(
            p.best_score,
            !gov.active_phase_breakdown_ms.is_empty(),
            &gov.active_phase_breakdown_ms,
            specialist_pair.clone(),
            None,
        );
        let fmt_opt = |v: Option<f64>| v.map_or_else(|| "none".to_owned(), |x| format!("{x:.6}"));
        let mut head = format!(
            "# Brachis handoff: {}\n- Rev: `{}` | Build: `{}` | Preset: `{}` | Iter: `{}/{}` | Evals: `{}` (acc `{}`, rej `{}`)\n- Trusted Baseline: `{}` ({}) | Verified Best: `{}` ({})\n- Stagnation: `{}` | Known Cost: `${:.4}` (unknown=`{}`) | Accepted Ref: `{}`\n- **Next Action**: `{}` (target=`{}`) — {}\n",
            p.run_id,
            rec.identity.revision,
            rec.identity.engine_build_id,
            gov.config.preset,
            p.iteration,
            p.max_iterations,
            p.total_evaluations,
            p.accepted_count,
            p.rejected_count,
            fmt_opt(rec.judgment.comparison_baseline_score.or(p.baseline_score)),
            rec.judgment
                .comparison_baseline_id
                .map_or_else(|| "none".to_owned(), |id| id.to_string()),
            fmt_opt(rec.judgment.verified_champion_score),
            rec.judgment
                .verified_champion_id
                .map_or_else(|| "none".to_owned(), |id| id.to_string()),
            p.stagnation_steps,
            rec.resources
                .usage
                .known_total_cost_usd
                .max(p.total_cost_usd),
            rec.resources.usage.unknown_cost_events,
            gov.git_accepted_oid.as_ref().map_or_else(
                || "none".to_owned(),
                |o| o.as_str().chars().take(12).collect()
            ),
            rec.next_step.next_action.as_str(),
            rec.next_step.target_object_id.as_deref().unwrap_or("none"),
            rec.next_step.reason,
        );
        if let Some(sp) = speedup {
            head.push_str(&format!(
                "- Speedup vs Seed: `{:.2}x` (`{:.2}ms` -> `{:.2}ms`)\n",
                sp.speedup, sp.seed_ms, sp.best_ms
            ));
        }
        if proxy_mirage.mirage_detected {
            head.push_str(&format!(
                "- **ANOMALY (Proxy Mirage)**: `proxy_mirage_events={}` (consecutive=`{}`)\n",
                proxy_mirage.mirage_events, proxy_mirage.consecutive_mirages
            ));
        }
        let pending_ids_preview: Vec<String> = pending_confirm
            .iter()
            .take(3)
            .map(|c| c.candidate_id.to_string())
            .collect();
        head.push_str(&format!(
            "- Confirm Queue: `{}` ({}) | Proxy Mirage Events: `{}` | Latched CEGIS: `{}`\n",
            pending_confirm.len(),
            if pending_ids_preview.is_empty() {
                "none".to_owned()
            } else {
                pending_ids_preview.join(", ")
            },
            proxy_mirage.mirage_events,
            latched_cegis,
        ));
        if !rec.next_step.forbidden_actions.is_empty() {
            head.push_str(&format!(
                "- **Forbidden**: `{}`\n",
                rec.next_step.forbidden_actions.join("`, `")
            ));
        }
        if !rec.unprocessed.suspect_candidates.is_empty() {
            head.push_str(&format!(
                "- **ANOMALY (Suspect)**: `{:?}`\n",
                rec.unprocessed.suspect_candidates
            ));
        }
        if gov.hard_stops.halted {
            head.push_str(&format!(
                "- **HALTED**: {}\n",
                gov.hard_stops
                    .halt_reason
                    .as_deref()
                    .unwrap_or("limit reached")
            ));
        }
        let mut out = format!(
            "\n## Next SearchMode\n- Mode: `{}` (since_pivot=`{}`, since_gain=`{}`)\n- Reason: {}\n",
            directive.mode.as_str(),
            directive.evals_since_pivot,
            directive.evals_since_meaningful_gain,
            directive.reason,
        );
        if !gate_counts.is_empty() {
            let mut ranked_gates: Vec<(&String, &super::gate_diagnostics::GateCountSummary)> =
                gate_counts.iter().collect();
            ranked_gates
                .sort_by(|(ka, va), (kb, vb)| vb.total().cmp(&va.total()).then_with(|| ka.cmp(kb)));
            let summary = ranked_gates
                .into_iter()
                .take(5)
                .map(|(g, c)| {
                    format!(
                        "{g}(rej={},def={},warn={})",
                        c.hard_rejects, c.defers, c.warnings
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!("- Gate Attribution: {summary}\n"));
        }
        if let Some(role_map) = op_weights
            .get("champion_refinement")
            .or_else(|| op_weights.values().next())
        {
            let mut ops: Vec<(&String, &f64)> = role_map.iter().collect();
            ops.sort_by(|(ka, va), (kb, vb)| vb.total_cmp(va).then_with(|| ka.cmp(kb)));
            let rendered = ops
                .into_iter()
                .take(4)
                .map(|(op, w)| format!("{op}={w:.2}"))
                .collect::<Vec<_>>()
                .join(", ");
            if !rendered.is_empty() {
                out.push_str(&format!("- Operator Bandit Weights: {rendered}\n"));
            }
        }
        if let Some(ref b) = directive.target_bottleneck {
            out.push_str(&format!("- Target bottleneck: `{b}`\n"));
        }
        if !bottlenecks.is_empty() || compile_tax_pct.is_some() {
            out.push_str("\n## Amdahl Bottlenecks\n");
            for item in bottlenecks.iter().take(4) {
                let tag = if item.is_compile_tax {
                    " [compile]"
                } else {
                    ""
                };
                out.push_str(&format!(
                    "- `{}`: {:.2}ms ({:.1}%){tag}\n",
                    item.name, item.ms, item.pct
                ));
            }
            if let Some(tax) = compile_tax_pct {
                out.push_str(&format!("- `compile_tax_pct`: {tax:.1}%\n"));
            }
        }
        if !gov.dead_ends.is_empty() {
            out.push_str("\n## Refuted Paradigms (Dead-End Ledger)\n");
            for de in gov.dead_ends.iter().take(4) {
                let note = de
                    .failure_reason
                    .as_deref()
                    .unwrap_or(de.hypothesis.as_str());
                out.push_str(&format!(
                    "- `{}` ({}): {}\n",
                    de.paradigm,
                    de.status.as_str(),
                    note
                ));
            }
        }
        if let Some(ref pair) = specialist_pair {
            out.push_str(&format!(
                "\n## Pareto Specialist Pair\n- Primary `{}` (wins: {}) vs Secondary `{}` (wins: {})\n",
                pair.primary_id,
                pair.primary_wins.join(", "),
                pair.secondary_id,
                pair.secondary_wins.join(", "),
            ));
        }
        let sibling_tabu = gov.compute_sibling_tabu(p.best_candidate_id);
        let top_cluster = gov.compute_top_residual_cluster();
        let rec_morphism = gov
            .rank_reformulation_blueprints(
                &bottlenecks,
                compile_tax_pct,
                top_cluster.as_ref(),
                &sibling_tabu,
                &[],
            )
            .into_iter()
            .next();
        let slowest = gov.compute_slowest_instances(top_cluster.as_ref());
        if gov.evaluator_digest.is_some()
            || top_cluster.is_some()
            || rec_morphism.is_some()
            || !sibling_tabu.is_empty()
            || !slowest.is_empty()
        {
            out.push_str("\n## Synthesis Context\n");
            if let Some(ref digest) = gov.evaluator_digest {
                out.push_str(&format!("- Eval contract: {}\n", digest.summary));
            }
            if let Some(ref cluster) = top_cluster {
                out.push_str(&format!(
                    "- Top residual cluster: `{}` ({:.1}% share, mean={:.2}ms)\n",
                    cluster.predicate, cluster.residual_time_share_pct, cluster.mean_cost_ms
                ));
            }
            if let Some(ref rm) = rec_morphism {
                out.push_str(&format!(
                    "- Next morphism: `{}` (score={:.2})\n",
                    rm.blueprint.kind.as_str(),
                    rm.score
                ));
            }
            if !sibling_tabu.is_empty() {
                out.push_str(&format!(
                    "- Sibling tabu: {}\n",
                    sibling_tabu
                        .iter()
                        .take(6)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            if !slowest.is_empty() {
                let s = slowest
                    .iter()
                    .take(3)
                    .map(|(k, ms)| format!("{k}:{ms:.1}ms"))
                    .collect::<Vec<_>>()
                    .join(", ");
                out.push_str(&format!("- Slowest instances: {s}\n"));
            }
        }
        let dream_recs = gov.dream_engine.catalog().recommend_candidates();
        let (dir_branches, dir_unique, dir_dup_rate) = gov.dream_engine.direction_diversity();
        let live_rounds = gov.dream_engine.live_env().execution_rounds().len();
        if !dream_recs.is_empty() || dir_branches > 0 || live_rounds > 0 {
            out.push_str("\n## Dream-RSI Branch Recommendations\n");
            if dir_branches > 0 || live_rounds > 0 {
                out.push_str(&format!(
                    "- Diversity: `{dir_unique}/{dir_branches}` unique directions (dup_rate={:.0}%), live_rounds=`{live_rounds}`\n",
                    dir_dup_rate * 100.0
                ));
            }
            for rec in dream_recs.iter().take(3) {
                out.push_str(&format!(
                    "- `{}` ({:?}): {}\n",
                    rec.id, rec.origin, rec.reason
                ));
            }
        }
        if let Some(ref ws) = gov.workspace
            && let Ok(refs) = ws.list_candidate_refs()
            && !refs.is_empty()
        {
            out.push_str(&format!("- Git DAG candidate refs: `{}`\n", refs.len()));
        }
        out.push_str("\n## Top Elites\n");
        for (i, prog) in top.iter().enumerate() {
            let sc = prog
                .eval_report
                .as_ref()
                .and_then(|r| r.primary_score)
                .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}"));
            out.push_str(&format!(
                "{}. `{}` island={} score=`{}` op=`{:?}`\n",
                i + 1,
                prog.id,
                prog.island_id,
                sc,
                prog.variation_op
            ));
        }
        if let Some(ref ins) = gov.latest_insight {
            out.push_str(&format!(
                "\n## Active Meta-Scratchpad (iter {})\n{}\n",
                ins.iteration, ins.summary
            ));
            for rec in ins.recommendations.iter().take(3) {
                out.push_str(&format!("- Try: {rec}\n"));
            }
            for av in ins.avoid_patterns.iter().take(3) {
                out.push_str(&format!("- Avoid: {av}\n"));
            }
        }
        let footer = format!(
            "\n- Detail URI: `brachis://runs/{}/summary` (next_event_seq=`{}`)\n",
            p.run_id, rec.cursors.next_event_seq
        );
        Ok(truncate_handoff_brief(
            &head,
            &out,
            &footer,
            MAX_HANDOFF_BRIEF_BYTES,
        ))
    }
}

/// Strictly bounds the rendered handoff brief to `<= max_bytes` on UTF-8 char boundaries,
/// preserving `head` and `footer` first and only truncating `head` if `head + footer` exceeds
/// `max_bytes`.
fn truncate_handoff_brief(head: &str, body: &str, footer: &str, max_bytes: usize) -> String {
    const MARKER: &str = "\n…[truncated]";
    if head.len() + body.len() + footer.len() <= max_bytes {
        let mut combined = String::with_capacity(head.len() + body.len() + footer.len());
        combined.push_str(head);
        combined.push_str(body);
        combined.push_str(footer);
        return combined;
    }
    fn floor_char(s: &str, limit: usize) -> &str {
        let mut cut = limit.min(s.len());
        while cut > 0 && !s.is_char_boundary(cut) {
            cut -= 1;
        }
        // Snap backwards to whitespace/newline/punctuation boundary to avoid mid-word or mid-JSON cuts.
        if cut < s.len() {
            let mut min_snap = cut.saturating_mul(7) / 10;
            while min_snap < cut && !s.is_char_boundary(min_snap) {
                min_snap += 1;
            }
            if let Some(pos) = s[min_snap..cut].rfind(|c: char| {
                c.is_whitespace() || matches!(c, '\n' | ',' | ';' | '|' | '}' | ']')
            }) {
                cut = min_snap + pos;
            }
        }
        &s[..cut]
    }
    if head.len() + footer.len() + MARKER.len() <= max_bytes {
        let body_budget = max_bytes - head.len() - footer.len() - MARKER.len();
        let mut combined = String::with_capacity(max_bytes);
        combined.push_str(head);
        combined.push_str(floor_char(body, body_budget));
        combined.push_str(MARKER);
        combined.push_str(footer);
        return combined;
    }
    if footer.len() + MARKER.len() <= max_bytes {
        let head_budget = max_bytes - footer.len() - MARKER.len();
        let mut combined = String::with_capacity(max_bytes);
        combined.push_str(floor_char(head, head_budget));
        combined.push_str(MARKER);
        combined.push_str(footer);
        return combined;
    }
    let mut raw = String::with_capacity(head.len() + body.len() + footer.len());
    raw.push_str(head);
    raw.push_str(body);
    raw.push_str(footer);
    floor_char(&raw, max_bytes).to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handoff_brief_never_exceeds_max_bytes_even_with_oversized_head() {
        let normal_head = "head\n";
        let big_body = "中".repeat(2000);
        let footer = "\n- Detail URI: `brachis://runs/r1/summary`\n";
        let res = truncate_handoff_brief(normal_head, &big_body, footer, MAX_HANDOFF_BRIEF_BYTES);
        assert!(res.len() <= MAX_HANDOFF_BRIEF_BYTES);
        assert!(res.starts_with(normal_head));
        assert!(res.ends_with(footer));

        let huge_head = "H".repeat(MAX_HANDOFF_BRIEF_BYTES + 800);
        let res_huge =
            truncate_handoff_brief(&huge_head, &big_body, footer, MAX_HANDOFF_BRIEF_BYTES);
        assert!(
            res_huge.len() <= MAX_HANDOFF_BRIEF_BYTES,
            "oversized head must still stay <= {MAX_HANDOFF_BRIEF_BYTES} bytes, got {}",
            res_huge.len()
        );
        assert!(res_huge.ends_with(footer));
    }
}
