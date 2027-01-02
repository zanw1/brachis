//! PreGate local novelty checks (exact SHA-256 duplicate, scoped alpha-normalized token
//! skeleton window, two-stage MinHash + scoped hunk override) and consecutive literal-tweak tracking.

use crate::code::novelty::{
    HunkNoveltyContext, NoveltyPolicy, canonical_candidate_text, policy_for_operator,
};
use crate::eval::is_champion_eligible_tier;
use crate::model::{AcceptanceState, EvalTier, Program, Proposal, VariationOpKind};
use crate::traits::ArchiveIndex;

use super::Governor;
use super::gate_diagnostics::{
    GateDiagnosticEntry, GateSeverity, PreGateAccumulator, alpha_normalize_skeleton_with_count,
    programs_differ_only_by_literals,
};

impl Governor {
    pub(super) fn check_novelty_gate(
        &self,
        proposal: &Proposal,
        parent: Option<&Program>,
        is_tpe_trial: bool,
        acc: &mut PreGateAccumulator,
    ) {
        if !self.profile.use_local_novelty
            || self.config.database.disable_novelty_gate
            || proposal.variation_op == VariationOpKind::Seed
        {
            return;
        }
        let novelty_text = canonical_candidate_text(
            &proposal.proposed_code,
            &proposal.candidate_files,
            proposal.entrypoint_path.as_deref(),
        );
        let is_explicit_retest = proposal
            .metadata
            .get("is_artifact_retest")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);

        if self.novelty_index.contains_exact(&novelty_text) {
            if !is_explicit_retest {
                let matching: Vec<&Program> = self
                    .archive
                    .all_programs()
                    .filter(|p| {
                        canonical_candidate_text(
                            &p.code,
                            &p.candidate_files,
                            p.entrypoint_path.as_deref(),
                        ) == novelty_text
                    })
                    .collect();
                let only_unevaluated_seed = !matching.is_empty()
                    && matching.iter().all(|p| {
                        p.variation_op == Some(VariationOpKind::Seed)
                            && (p.acceptance == AcceptanceState::Pending
                                || p.eval_report
                                    .as_ref()
                                    .is_some_and(|r| super::acceptance::is_unevaluated_seed(p, r)))
                    });
                if only_unevaluated_seed {
                    return;
                }
                let requested_tier = self.requested_proposal_tier(proposal);
                if is_champion_eligible_tier(requested_tier) {
                    let pending_confirm_ids = self.confirm_queue.pending_ids();
                    let any_already_champion_eligible = matching.iter().any(|p| {
                        p.eval_report
                            .as_ref()
                            .map_or(p.acceptance == AcceptanceState::Champion, |r| {
                                is_champion_eligible_tier(r.effective_eval_tier())
                            })
                    });
                    let only_non_champion_tier = !matching.is_empty()
                        && matching.iter().all(|p| {
                            p.eval_report.as_ref().is_some_and(|r| {
                                !is_champion_eligible_tier(r.effective_eval_tier())
                            })
                        });
                    let in_confirm_queue =
                        matching.iter().any(|p| pending_confirm_ids.contains(&p.id));
                    if !any_already_champion_eligible
                        && (only_non_champion_tier || in_confirm_queue)
                    {
                        let prior_tier = matching
                            .first()
                            .and_then(|p| p.eval_report.as_ref())
                            .map_or("fast", |r| match r.effective_eval_tier() {
                                EvalTier::Smoke => "smoke",
                                EvalTier::Fast => "fast",
                                EvalTier::Full => "full",
                                EvalTier::Holdout => "holdout",
                                EvalTier::Final => "final",
                            });
                        let target_tier = format!("{requested_tier:?}").to_ascii_lowercase();
                        acc.push_warn(
                            format!(
                                "novelty gate auto-exempted exact SHA-256 duplicate for confirm tier escalation ({prior_tier} -> {target_tier})"
                            ),
                            GateDiagnosticEntry {
                                gate: "novelty".to_owned(),
                                severity: GateSeverity::Warning,
                                metric: "confirm_tier_escalation".to_owned(),
                                observed: format!("{prior_tier} -> {target_tier}"),
                                threshold:
                                    "champion-eligible confirm escalation from Smoke/Fast or confirm queue"
                                        .to_owned(),
                                parent_baseline: matching
                                    .first()
                                    .map(|p| p.id.to_string())
                                    .or_else(|| parent.map(|p| p.id.to_string())),
                                remediation_hint:
                                    "candidate auto-exempted from exact duplicate rejection for Full/Confirm verification"
                                        .to_owned(),
                                config_key: "database.disable_novelty_gate".to_owned(),
                                required_delta_to_pass: None,
                            },
                        );
                        return;
                    }
                }
                acc.push_reject(
                    "novelty gate rejected: exact SHA-256 duplicate".to_owned(),
                    GateDiagnosticEntry {
                        gate: "novelty".to_owned(),
                        severity: GateSeverity::HardReject,
                        metric: "exact_sha256_duplicate".to_owned(),
                        observed: "true".to_owned(),
                        threshold: "false".to_owned(),
                        parent_baseline: parent.map(|p| p.id.to_string()),
                        remediation_hint: "candidate is byte-identical to an archived/rejected submission; modify code or pass is_artifact_retest=true".to_owned(),
                        config_key: "database.disable_novelty_gate".to_owned(),
                        required_delta_to_pass: None,
                    },
                );
            }
            return;
        }

        // Skip MinHash and alpha-skeleton checks for numeric TPE sweeps, explicit retests,
        // `disable_novelty_gate == true`, or `NoveltyPolicy::Bypass`.
        let op_policy = policy_for_operator(proposal.variation_op);
        if is_tpe_trial
            || is_explicit_retest
            || self.config.database.disable_novelty_gate
            || matches!(op_policy, NoveltyPolicy::Bypass)
        {
            return;
        }

        let soft_mode = self.config.database.soft_novelty_gate;
        let record_novelty =
            |acc: &mut PreGateAccumulator, msg: String, entry: GateDiagnosticEntry| {
                if soft_mode {
                    acc.push_warn(msg, entry);
                } else {
                    acc.push_reject(msg, entry);
                }
            };

        let branch_head = proposal
            .branch_index
            .and_then(|b| self.dream_engine.branch_grid().get(b))
            .and_then(|s| s.head_candidate_id.or(s.root_candidate_id))
            .and_then(|cid| self.archive.get(cid));
        let champion = self.best_program();
        let effective_parent = parent.or(branch_head).or(champion);

        let mut novelty_refs: Vec<(&Program, bool)> = Vec::new();
        if let Some(p) = effective_parent {
            novelty_refs.push((p, false));
        }
        if let Some(champ) = champion
            && !novelty_refs.iter().any(|(r, _)| r.id == champ.id)
        {
            novelty_refs.push((champ, true));
        }

        // Scoped alpha-skeleton reference window: direct parent + champion + active branch head
        // + most recent `database.novelty_alpha_window` archive entries.
        let mut alpha_refs: Vec<&Program> = Vec::new();
        for candidate_ref in [parent, champion, branch_head].into_iter().flatten() {
            if !alpha_refs.iter().any(|r| r.id == candidate_ref.id) {
                alpha_refs.push(candidate_ref);
            }
        }
        let alpha_window = self.config.database.novelty_alpha_window;
        if alpha_window > 0 {
            let mut extra_archive: Vec<&Program> = self
                .archive
                .all_programs()
                .filter(|p| !alpha_refs.iter().any(|r| r.id == p.id))
                .collect();
            extra_archive.sort_by_key(|p| std::cmp::Reverse((p.iteration_found, p.created_at)));
            extra_archive.truncate(alpha_window);
            alpha_refs.extend(extra_archive);
        }

        let fallback_lang = self.config.language.as_deref().unwrap_or("python");
        let mut cand_skel_cache: std::collections::BTreeMap<&str, (String, usize)> =
            std::collections::BTreeMap::new();
        cand_skel_cache.insert(
            fallback_lang,
            alpha_normalize_skeleton_with_count(&novelty_text, fallback_lang),
        );
        let mut alpha_triggered = false;
        for ref_prog in alpha_refs {
            let ref_text = canonical_candidate_text(
                &ref_prog.code,
                &ref_prog.candidate_files,
                ref_prog.entrypoint_path.as_deref(),
            );
            let lang = if !ref_prog.language.is_empty() {
                ref_prog.language.as_str()
            } else {
                fallback_lang
            };
            let (cand_skel, cand_tok_count) = cand_skel_cache
                .entry(lang)
                .or_insert_with(|| alpha_normalize_skeleton_with_count(&novelty_text, lang));
            if *cand_tok_count < 8 {
                continue;
            }
            let (ref_alpha_skel, _) = alpha_normalize_skeleton_with_count(&ref_text, lang);
            if !ref_alpha_skel.is_empty() && ref_alpha_skel == *cand_skel {
                let prefix = if soft_mode {
                    "novelty gate warning"
                } else {
                    "novelty gate rejected"
                };
                record_novelty(
                    acc,
                    format!("{prefix} (vs {}): alpha-renamed/comment/docstring clone", ref_prog.id),
                    GateDiagnosticEntry {
                        gate: "novelty".to_owned(),
                        severity: if soft_mode {
                            GateSeverity::Warning
                        } else {
                            GateSeverity::HardReject
                        },
                        metric: "alpha_skeleton_clone".to_owned(),
                        observed: format!("matches {} (window={alpha_window})", ref_prog.id),
                        threshold: "distinct alpha-normalized token skeleton".to_owned(),
                        parent_baseline: Some(ref_prog.id.to_string()),
                        remediation_hint: "change logic/literals rather than renaming identifiers or comments; tune database.soft_novelty_gate or database.novelty_alpha_window".to_owned(),
                        config_key: "database.soft_novelty_gate".to_owned(),
                        required_delta_to_pass: None,
                    },
                );
                alpha_triggered = true;
                break;
            }
        }
        if alpha_triggered {
            return;
        }

        // 2-stage novelty check (ShinkaEvolve pattern): Stage 1 fast LSH/MinHash check;
        // Stage 2 scoped hunk-override verification only when Stage 1 exceeds threshold.
        let raw_report = self
            .novelty_index
            .check(&novelty_text, proposal.variation_op);
        if raw_report.is_novel {
            return;
        }
        let parent_id = effective_parent.map(|p| p.id);
        let champion_id = champion.map(|c| c.id);
        let active_thr = raw_report.policy.threshold().unwrap_or(1.0);

        if let Some(nearest_id) = raw_report.closest_id
            && effective_parent.is_none_or(|p| p.id != nearest_id)
            && champion.is_none_or(|c| c.id != nearest_id)
            && let Some(nearest_prog) = self.archive.get(nearest_id)
        {
            let nearest_text = canonical_candidate_text(
                &nearest_prog.code,
                &nearest_prog.candidate_files,
                nearest_prog.entrypoint_path.as_deref(),
            );
            let nearest_lang = if !nearest_prog.language.is_empty() {
                nearest_prog.language.as_str()
            } else {
                fallback_lang
            };
            let sib_report = self.novelty_index.check_with_hunk_scoped(
                &novelty_text,
                HunkNoveltyContext {
                    parent_code: Some(&nearest_text),
                    parent_id: Some(nearest_id),
                    champion_id,
                    op: proposal.variation_op,
                    language: nearest_lang,
                },
            );
            if !sib_report.is_novel {
                let prefix = if soft_mode {
                    "novelty gate warning"
                } else {
                    "novelty gate rejected"
                };
                record_novelty(
                    acc,
                    format!(
                        "{prefix} (vs {}): near-duplicate clone of archived sibling ({})",
                        nearest_prog.id, sib_report.reason
                    ),
                    GateDiagnosticEntry {
                        gate: "novelty".to_owned(),
                        severity: if soft_mode {
                            GateSeverity::Warning
                        } else {
                            GateSeverity::HardReject
                        },
                        metric: "sibling_similarity".to_owned(),
                        observed: format!("{:.3}", sib_report.max_similarity),
                        threshold: format!("<= {active_thr:.3}"),
                        parent_baseline: Some(nearest_prog.id.to_string()),
                        remediation_hint: "propose a distinct edit from the archived sibling or keep database.soft_novelty_gate = true".to_owned(),
                        config_key: "database.soft_novelty_gate".to_owned(),
                        required_delta_to_pass: Some((sib_report.max_similarity - active_thr).max(0.0)),
                    },
                );
                return;
            }
        }

        for (ref_prog, is_champion_ref) in novelty_refs {
            let ref_text = canonical_candidate_text(
                &ref_prog.code,
                &ref_prog.candidate_files,
                ref_prog.entrypoint_path.as_deref(),
            );
            let lang = if !ref_prog.language.is_empty() {
                ref_prog.language.as_str()
            } else {
                fallback_lang
            };
            if is_champion_ref {
                let champ_sig = crate::code::diff_novelty::changed_hunk_signature(
                    &ref_text,
                    &novelty_text,
                    lang,
                );
                if champ_sig.is_empty() {
                    let prefix = if soft_mode {
                        "novelty gate warning"
                    } else {
                        "novelty gate rejected"
                    };
                    record_novelty(
                        acc,
                        format!(
                            "{prefix} (vs {}): comment/whitespace clone of champion",
                            ref_prog.id
                        ),
                        GateDiagnosticEntry {
                            gate: "novelty".to_owned(),
                            severity: if soft_mode {
                                GateSeverity::Warning
                            } else {
                                GateSeverity::HardReject
                            },
                            metric: "champion_hunk_diff".to_owned(),
                            observed: "0 changed tokens".to_owned(),
                            threshold: ">= 1 distinct token".to_owned(),
                            parent_baseline: Some(ref_prog.id.to_string()),
                            remediation_hint: "change executable logic/constants vs champion or keep database.soft_novelty_gate = true".to_owned(),
                            config_key: "database.soft_novelty_gate".to_owned(),
                            required_delta_to_pass: Some(1.0),
                        },
                    );
                    break;
                }
                if novelty_text.len() < 128
                    && !crate::code::diff_novelty::is_large_or_multifile_text(&novelty_text)
                    && crate::code::novelty::is_literal_only_diff(&ref_text, &novelty_text, lang)
                {
                    continue;
                }
            }
            let report = self.novelty_index.check_with_hunk_scoped(
                &novelty_text,
                HunkNoveltyContext {
                    parent_code: Some(&ref_text),
                    parent_id,
                    champion_id,
                    op: proposal.variation_op,
                    language: lang,
                },
            );
            if !report.is_novel {
                let prefix = if soft_mode {
                    "novelty gate warning"
                } else {
                    "novelty gate rejected"
                };
                record_novelty(
                    acc,
                    format!("{prefix} (vs {}): {}", ref_prog.id, report.reason),
                    GateDiagnosticEntry {
                        gate: "novelty".to_owned(),
                        severity: if soft_mode {
                            GateSeverity::Warning
                        } else {
                            GateSeverity::HardReject
                        },
                        metric: "max_similarity".to_owned(),
                        observed: format!("{:.3}", report.max_similarity),
                        threshold: format!("<= {active_thr:.3}"),
                        parent_baseline: Some(ref_prog.id.to_string()),
                        remediation_hint: "make a more distinct edit (>= 4% changed-hunk distance) or set database.soft_novelty_gate = true".to_owned(),
                        config_key: "database.soft_novelty_gate".to_owned(),
                        required_delta_to_pass: Some((report.max_similarity - active_thr).max(0.0)),
                    },
                );
                break;
            }
        }
    }

    /// Resolves the target evaluation tier requested for `proposal` from its metadata,
    /// falling back to [`Governor::recommended_tier`].
    #[must_use]
    fn requested_proposal_tier(&self, proposal: &Proposal) -> EvalTier {
        let raw = proposal
            .metadata
            .get("tier")
            .or_else(|| proposal.metadata.get("eval_tier"))
            .or_else(|| proposal.metadata.get("requested_tier"))
            .and_then(serde_json::Value::as_str);
        match raw.map(str::to_ascii_lowercase).as_deref() {
            Some("smoke") => EvalTier::Smoke,
            Some("fast") => EvalTier::Fast,
            Some("full" | "medium") => EvalTier::Full,
            Some("holdout") => EvalTier::Holdout,
            Some("final") => EvalTier::Final,
            _ => self.recommended_tier(),
        }
    }

    pub(super) fn recent_consecutive_literal_tweaks(&self) -> u32 {
        let mut recent: Vec<&Program> =
            self.archive.all_programs().filter(|p| !p.migrant).collect();
        recent.sort_by_key(|p| std::cmp::Reverse((p.iteration_found, p.created_at)));
        let mut streak = 0u32;
        for prog in recent {
            if prog.variation_op == Some(VariationOpKind::Seed) {
                break;
            }
            let Some(pid) = prog.parent_id else {
                break;
            };
            let Some(parent_prog) = self.archive.get(pid) else {
                break;
            };
            if programs_differ_only_by_literals(parent_prog, prog) {
                streak = streak.saturating_add(1);
            } else {
                break;
            }
        }
        streak
    }
}
