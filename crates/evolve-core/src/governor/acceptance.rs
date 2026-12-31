//! Step 6 (`AcceptGate`) orthogonal 3-layer acceptance gates (`ValidMeasurement`,
//! `SteppingStoneAdmit`, `ChampionPromote`), `InfoClockEProcess` delta extraction,
//! and progress / circuit-breaker updates.

use std::collections::BTreeMap;

use crate::archive::AdmissionPreview;
use crate::archive::pareto::is_minimize_objective;
use crate::dream::BranchSlot;
use crate::eval::{
    MeasurementValidity, check_guard_metrics, evaluate_measurement_validity,
    is_champion_eligible_tier, is_failed_evaluation_map,
};
use crate::model::{
    AcceptanceLayers, AcceptanceState, EvalReport, EvalStatus, EvalTier, GateDecision, Program,
    SampleStats,
};
use crate::traits::{AcceptanceGate, ArchiveIndex};

use super::Governor;
use super::types::ProgressUpdateContext;

const INTERNAL_FDR_DISCOVERY_STEP_KEY: &str = "__internal_fdr_discovery_step";

impl Governor {
    /// Evaluates the 3 orthogonal acceptance layers:
    /// Layer 1 (`ValidMeasurement`), Layer 2 (`SteppingStoneAdmit`), Layer 3 (`ChampionPromote`).
    pub(super) fn evaluate_three_layer_acceptance(
        &mut self,
        program: &mut Program,
        report: &mut EvalReport,
        parent_score: Option<f64>,
        preview: Option<AdmissionPreview>,
        prev_best: Option<f64>,
    ) -> (GateDecision, AcceptanceLayers, bool) {
        // Run configured anti-cheat composite integrity gate (e.g. NullModelAblationGate).
        if let Some(ref gate) = self.integrity_gate
            && let GateDecision::Reject { reason, hard_stop } =
                gate.decide(program, report, &self.progress)
        {
            program.acceptance = AcceptanceState::Rejected;
            if report.status == EvalStatus::Passed {
                report.status = EvalStatus::Rejected;
            }
            if report.error_message.is_none() {
                report.error_message = Some(reason.clone());
            }
            return (
                GateDecision::Reject { reason, hard_stop },
                AcceptanceLayers::default(),
                hard_stop,
            );
        }
        let score = match evaluate_measurement_validity(report, true, self.null_ablation_max_delta)
        {
            MeasurementValidity::Invalid { reason, hard_stop } => {
                program.acceptance = AcceptanceState::Rejected;
                if report.status == EvalStatus::Passed {
                    report.status = EvalStatus::Rejected;
                }
                if report.error_message.is_none() {
                    report.error_message = Some(reason.clone());
                }
                return (
                    GateDecision::Reject { reason, hard_stop },
                    AcceptanceLayers::default(),
                    hard_stop,
                );
            }
            MeasurementValidity::Valid { score } => score,
        };

        // Mark missing null-model ablation explicitly instead of treating it as verified.
        report.integrity.ablation_unverified = report.integrity.null_model_delta.is_none();
        if report.integrity.ablation_unverified
            && !report
                .integrity
                .notes
                .iter()
                .any(|n| n == "ablation_unverified")
        {
            report
                .integrity
                .notes
                .push("ablation_unverified".to_owned());
        }

        // Hydrate paired sample vectors from `evidence.raw_json` if a custom evaluator populated
        // raw JSON telemetry without copying into `measurements.sample_stats` / `paired_baseline_samples`.
        if let Some(ref raw) = report.evidence.raw_json {
            if !report
                .measurements
                .sample_stats
                .contains_key("paired_candidate_samples")
                && let Some(arr) = raw
                    .get("paired_candidate_samples")
                    .and_then(serde_json::Value::as_array)
            {
                let vals: Vec<f64> = arr
                    .iter()
                    .filter_map(serde_json::Value::as_f64)
                    .filter(|v| v.is_finite())
                    .collect();
                if vals.len() == arr.len() && !vals.is_empty() {
                    let st = crate::eval::compute_sample_stats(&vals);
                    report
                        .measurements
                        .sample_stats
                        .entry("samples".to_owned())
                        .or_insert_with(|| st.clone());
                    report
                        .measurements
                        .sample_stats
                        .insert("paired_candidate_samples".to_owned(), st);
                }
            }
            if report.measurements.paired_baseline_samples.is_empty()
                && let Some(arr) = raw
                    .get("paired_baseline_samples")
                    .and_then(serde_json::Value::as_array)
            {
                let vals: Vec<f64> = arr
                    .iter()
                    .filter_map(serde_json::Value::as_f64)
                    .filter(|v| v.is_finite())
                    .collect();
                if vals.len() == arr.len() {
                    report.measurements.paired_baseline_samples = vals;
                }
            }
        }

        // Layer 3: ChampionPromote — strictly requires Full/Holdout/Final EFFECTIVE tier + statistical check.
        let mut eproc_deferred_decision = None;
        let effective_tier = report.effective_eval_tier();
        let suspect_block = !self.trust_state.suspect_candidates.is_empty();
        if is_champion_eligible_tier(effective_tier) && !suspect_block {
            if let Err(req_err) = crate::eval::paired_gates::check_required_metrics(
                &report.measurements.scalar_scores,
                &self.config.evaluator.required_metrics,
            ) {
                program.acceptance = AcceptanceState::Rejected;
                if report.error_message.is_none() {
                    report.error_message = Some(req_err.clone());
                }
                return (
                    GateDecision::Reject {
                        reason: req_err,
                        hard_stop: false,
                    },
                    AcceptanceLayers {
                        valid_measurement: true,
                        stepping_stone_admitted: false,
                        champion_promoted: false,
                        stepping_stone_reason: None,
                        promotion_reason: None,
                    },
                    false,
                );
            }
            if self.config.evaluator.require_external_pairing
                && prev_best.is_some()
                && report.measurements.paired_baseline_samples.is_empty()
            {
                eproc_deferred_decision = Some(GateDecision::Defer {
                    reason: "needs_retest: external paired baseline samples required for champion promotion"
                        .to_owned(),
                    next_tier: EvalTier::Full,
                });
            }
            let incumbent_prog = self
                .trusted_comparison_baseline()
                .and_then(|(id, _)| self.archive.get(id));
            let incumbent_stats = incumbent_prog
                .and_then(|p| p.eval_report.as_ref())
                .map(|r| &r.measurements.sample_stats);
            let incumbent_scalars = incumbent_prog
                .and_then(|p| p.eval_report.as_ref())
                .map(|r| &r.measurements.scalar_scores);
            if eproc_deferred_decision.is_none()
                && !self.config.evaluator.guard_metrics.is_empty()
                && let Some(inc_sc) = incumbent_scalars
                && let Err(guard_err) = check_guard_metrics(
                    &report.measurements.scalar_scores,
                    inc_sc,
                    &self.config.evaluator.guard_metrics,
                )
            {
                program.metadata.insert(
                    "promotion_blocked_by_regression".to_owned(),
                    serde_json::Value::Bool(true),
                );
                report
                    .integrity
                    .notes
                    .push(format!("guard_regression:{guard_err}"));
                let is_specialist = preview.is_some_and(|d| d.pareto_instance_entered)
                    || self.check_hydra_vbs_gain(program, report).is_some();
                if is_specialist {
                    program.acceptance = AcceptanceState::SteppingStone;
                    let spec_reason = format!(
                        "archived as distribution specialist; global promotion blocked: {guard_err}"
                    );
                    return (
                        GateDecision::Accept {
                            reason: spec_reason.clone(),
                            score,
                            is_new_best: false,
                        },
                        AcceptanceLayers {
                            valid_measurement: true,
                            stepping_stone_admitted: true,
                            champion_promoted: false,
                            stepping_stone_reason: Some(spec_reason),
                            promotion_reason: None,
                        },
                        false,
                    );
                }
                program.acceptance = AcceptanceState::Rejected;
                if report.error_message.is_none() {
                    report.error_message = Some(guard_err.clone());
                }
                return (
                    GateDecision::Reject {
                        reason: guard_err,
                        hard_stop: false,
                    },
                    AcceptanceLayers {
                        valid_measurement: true,
                        stepping_stone_admitted: false,
                        champion_promoted: false,
                        stepping_stone_reason: None,
                        promotion_reason: None,
                    },
                    false,
                );
            }
            if eproc_deferred_decision.is_none() {
                let mut progress_for_champ = self.progress.clone();
                if prev_best.is_none() {
                    progress_for_champ.baseline_score = None;
                } else if let Some((_, trusted_best)) = self.trusted_comparison_baseline() {
                    progress_for_champ.best_score = Some(trusted_best);
                }
                let explicit_paired = crate::eval::gates::extract_paired_samples_for_fdr(
                    report,
                    incumbent_stats,
                    self.champion_gate.higher_is_better,
                );
                let optional_stopping_active = report
                    .measurements
                    .scalar_scores
                    .get("abba_optional_stopping")
                    .copied()
                    .unwrap_or(0.0)
                    > 0.5;
                let missing_seq_e = !report
                    .measurements
                    .scalar_scores
                    .contains_key("sequential_e_value");
                if prev_best.is_some()
                    && missing_seq_e
                    && let Some((_, ref cand, ref base, hib, _)) = explicit_paired
                    && let Some(seq_e) = crate::eval::gates::compute_abba_block_mixture_e_value(
                        cand,
                        base,
                        hib,
                        self.config.metrology.hedged_eb_alpha,
                    )
                {
                    report
                        .measurements
                        .scalar_scores
                        .insert("sequential_e_value".to_owned(), seq_e);
                }
                if prev_best.is_some()
                    && missing_seq_e
                    && let Some((_, ref cand, ref base, hib, _)) = explicit_paired
                    && cand.len() >= 4
                {
                    let alpha_eb = self.config.metrology.hedged_eb_alpha;
                    let base_ref_mag = (base
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .map(f64::abs)
                        .sum::<f64>()
                        / (base.len().max(1) as f64))
                        .max(1e-6);
                    let mut eb = crate::eval::HedgedEbSequence::from_reference_magnitude(
                        crate::eval::HedgedEbConfig {
                            alpha: alpha_eb,
                            min_pairs: self.config.evaluator.min_paired_samples.max(2),
                            max_pairs: self.config.metrology.max_abba_pairs.max(cand.len()),
                            ..crate::eval::HedgedEbConfig::default()
                        },
                        base_ref_mag,
                    );
                    let mut last_snap = None;
                    for (&c, &b) in cand.iter().zip(base.iter()) {
                        let diff = if hib { c - b } else { b - c };
                        last_snap = Some(eb.observe(diff));
                    }
                    if let Some(snap) = last_snap {
                        if snap.raw_lower.is_finite() {
                            report
                                .measurements
                                .scalar_scores
                                .insert("hedged_eb_lower".to_owned(), snap.raw_lower);
                        }
                        if snap.raw_upper.is_finite() {
                            report
                                .measurements
                                .scalar_scores
                                .insert("hedged_eb_upper".to_owned(), snap.raw_upper);
                        }
                    }
                }
                // Read sequential_e_value AFTER the Rust fallback populates it (P2-1b).
                let bridge_seq_e = report
                    .measurements
                    .scalar_scores
                    .get("sequential_e_value")
                    .copied()
                    .filter(|v| v.is_finite() && *v >= 0.0);
                let mut champ_decision = self.champion_gate.decide_with_champion_samples(
                    program,
                    report,
                    &progress_for_champ,
                    incumbent_stats,
                );
                let is_pairing_reject = matches!(
                    champ_decision,
                    GateDecision::Reject { ref reason, .. }
                        if reason.starts_with("invalid_pairing:")
                            || reason.starts_with("insufficient_evidence:")
                );
                let mut eproc_deferred = false;
                let mut eproc_e_value: Option<f64> = None;
                let mut fdr_e_value: Option<f64> = None;
                // Enforce calibrated sequential e-value under ABBA optional stopping even when
                // InfoClockEProcess and e-LOND are both disabled so fixed-sample tests cannot
                // promote optional-stopped runs unchecked.
                if optional_stopping_active
                    && prev_best.is_some()
                    && !is_pairing_reject
                    && matches!(
                        champ_decision,
                        GateDecision::Accept {
                            is_new_best: true,
                            ..
                        }
                    )
                {
                    let seq_e = bridge_seq_e.unwrap_or(0.0);
                    let alpha_threshold = 1.0 / self.champion_gate.alpha.clamp(1e-9, 1.0);
                    if seq_e < alpha_threshold {
                        eproc_deferred = true;
                        champ_decision = GateDecision::Defer {
                            reason: format!(
                                "ABBA optional-stopping sequential e-value {seq_e:.3} below 1/alpha {alpha_threshold:.1}"
                            ),
                            next_tier: EvalTier::Full,
                        };
                    }
                }
                if let Some(ref mut eproc) = self.eprocess
                    && prev_best.is_some()
                    && !is_pairing_reject
                    && let Some(best) = progress_for_champ.best_score
                {
                    let is_promote_candidate = matches!(
                        champ_decision,
                        GateDecision::Accept {
                            is_new_best: true,
                            ..
                        }
                    );
                    if let Some((_, ref cand, ref base, hib, _)) = explicit_paired
                        && cand.len() >= 2
                        && cand.len() == base.len()
                    {
                        // Synchronized paired ABBA path: validate directly against Ville threshold
                        // using the predictable sequential ABBA e-value instead of routing unscaled
                        // score deltas into the Gaussian accumulator.
                        let paired_e = bridge_seq_e
                            .or_else(|| {
                                crate::eval::gates::compute_abba_block_mixture_e_value(
                                    cand,
                                    base,
                                    hib,
                                    eproc.alpha(),
                                )
                            })
                            .unwrap_or(0.0);
                        eproc_e_value = Some(paired_e);
                        let threshold = eproc.threshold();
                        if is_promote_candidate && paired_e < threshold {
                            eproc_deferred = true;
                            champ_decision = GateDecision::Defer {
                                reason: format!(
                                    "Paired ABBA sequential e-value {paired_e:.3} below Ville threshold {threshold:.1}"
                                ),
                                next_tier: EvalTier::Full,
                            };
                        }
                    } else {
                        let extracted =
                            extract_eprocess_deltas(report, incumbent_stats, score, best);
                        let scale_factor = extracted.emp_sigma.map_or(1.0, |s| eproc.sigma() / s);
                        let upper_cap = 8.0 * eproc.sigma();
                        let finite_scaled: Vec<f64> = extracted
                            .deltas
                            .into_iter()
                            .map(|delta| delta * scale_factor)
                            .filter(|s| s.is_finite())
                            .collect();
                        let step = if extracted.frozen_incumbent_summary {
                            // Evaluate unpaired frozen-incumbent summaries per candidate so one
                            // noisy baseline draw is never accumulated as independent drift across
                            // dozens of candidates.
                            let mut cand_ep = crate::eval::InfoClockEProcess::new(
                                eproc.prior_info(),
                                eproc.alpha(),
                                eproc.sigma(),
                                eproc.is_one_sided(),
                            );
                            let mut last = None;
                            for scaled in finite_scaled {
                                let obs = if cand_ep.is_one_sided() {
                                    scaled.min(upper_cap)
                                } else {
                                    scaled
                                };
                                last = Some(cand_ep.observe(obs));
                            }
                            last
                        } else {
                            // Open a fresh candidate-epoch Robbins arm with convergent telescoping
                            // weight so negative valley exploration cannot bury later breakthroughs,
                            // and cap only the upper tail on one-sided tests to preserve Ville
                            // supermartingale validity.
                            let mut last = None;
                            if !finite_scaled.is_empty() {
                                eproc.begin_candidate_epoch();
                                for scaled in finite_scaled {
                                    let obs = if eproc.is_one_sided() {
                                        scaled.min(upper_cap)
                                    } else {
                                        scaled
                                    };
                                    last = Some(eproc.observe(obs));
                                }
                            }
                            last
                        };
                        if let Some(step) = step {
                            eproc_e_value = Some(step.e_value);
                            if is_promote_candidate && !step.rejected_null {
                                eproc_deferred = true;
                                let reason = if extracted.frozen_incumbent_summary {
                                    format!(
                                        "InfoClockEProcess frozen-incumbent e={:.3} below Ville threshold {:.1}",
                                        step.e_value, step.threshold
                                    )
                                } else {
                                    format!(
                                        "InfoClockEProcess e={:.3} below Ville threshold {:.1} at t={}",
                                        step.e_value, step.threshold, step.t
                                    )
                                };
                                champ_decision = GateDecision::Defer {
                                    reason,
                                    next_tier: EvalTier::Full,
                                };
                            }
                        }
                    }
                }
                if self.progress.baseline_score.is_none() {
                    self.progress.baseline_score = Some(score);
                    self.scheduler.set_baseline(score);
                    self.dream_engine.catalog_mut().set_baseline_score(score);
                }
                // Step e-LOND unconditionally on every explicit-paired candidate competing against
                // an incumbent so p-value selection bias cannot invalidate online FDR control.
                if self.config.metrology.enable_online_fdr
                    && prev_best.is_some()
                    && let Some((_, cand, base, hib, verified_multi)) = explicit_paired
                {
                    let cand_e = if optional_stopping_active {
                        bridge_seq_e.unwrap_or(0.0)
                    } else {
                        match crate::eval::paired_gates::paired_ttest_with_invocations(
                            &cand,
                            &base,
                            self.champion_gate.alpha,
                            true,
                            hib,
                            verified_multi,
                        ) {
                            Some(pt) if pt.t_stat > 0.0 && pt.p_value.is_finite() => {
                                crate::eval::online_fdr::p_value_to_mixture_e_value(pt.p_value)
                            }
                            _ => 0.0,
                        }
                    };
                    let fdr = self.online_fdr.test_e_value(cand_e);
                    fdr_e_value = Some(fdr.e_value);
                    if fdr.rejected {
                        report
                            .measurements
                            .scalar_scores
                            .insert(INTERNAL_FDR_DISCOVERY_STEP_KEY.to_owned(), fdr.step as f64);
                    }
                    report
                        .measurements
                        .scalar_scores
                        .insert("online_fdr_alpha_t".to_owned(), fdr.alpha_t);
                    report
                        .measurements
                        .scalar_scores
                        .insert("online_fdr_threshold".to_owned(), fdr.threshold);
                    report
                        .measurements
                        .scalar_scores
                        .insert("online_fdr_e_value".to_owned(), fdr.e_value);
                    report.measurements.scalar_scores.insert(
                        "online_fdr_discoveries".to_owned(),
                        fdr.discoveries_total as f64,
                    );
                    if !fdr.rejected
                        && !eproc_deferred
                        && matches!(
                            champ_decision,
                            GateDecision::Accept {
                                is_new_best: true,
                                ..
                            }
                        )
                    {
                        eproc_deferred = true;
                        champ_decision = GateDecision::Defer {
                            reason: format!(
                                "e-LOND online FDR deferred promotion: e={:.3} < {:.2} (alpha_t={:.4}, step={})",
                                fdr.e_value, fdr.threshold, fdr.alpha_t, fdr.step
                            ),
                            next_tier: EvalTier::Full,
                        };
                    }
                }
                if prev_best.is_some()
                    && let Some(ev) = eproc_e_value.or(fdr_e_value).or(bridge_seq_e)
                {
                    report
                        .measurements
                        .scalar_scores
                        .insert("e_value".to_owned(), ev);
                }
                if eproc_deferred {
                    eproc_deferred_decision = Some(champ_decision);
                } else if let GateDecision::Accept {
                    reason,
                    score: acc_score,
                    is_new_best: true,
                } = champ_decision
                {
                    program.acceptance = AcceptanceState::Champion;
                    return (
                        GateDecision::Accept {
                            reason: reason.clone(),
                            score: acc_score,
                            is_new_best: true,
                        },
                        AcceptanceLayers {
                            valid_measurement: true,
                            stepping_stone_admitted: true,
                            champion_promoted: true,
                            stepping_stone_reason: Some("promoted to global champion".to_owned()),
                            promotion_reason: Some(reason),
                        },
                        false,
                    );
                } else if let GateDecision::Reject { ref reason, .. } = champ_decision
                    && (reason.starts_with("invalid_pairing:")
                        || reason.starts_with("insufficient_evidence:"))
                {
                    program.acceptance = AcceptanceState::Rejected;
                    if report.error_message.is_none() {
                        report.error_message = Some(reason.clone());
                    }
                    return (
                        champ_decision,
                        AcceptanceLayers {
                            valid_measurement: true,
                            stepping_stone_admitted: false,
                            champion_promoted: false,
                            stepping_stone_reason: None,
                            promotion_reason: None,
                        },
                        false,
                    );
                }
            }
        } else if self.progress.baseline_score.is_none() && !suspect_block {
            self.progress.baseline_score = Some(score);
            self.scheduler.set_baseline(score);
            self.dream_engine.catalog_mut().set_baseline_score(score);
        }
        if let Some(deferred) = eproc_deferred_decision {
            program.acceptance = AcceptanceState::SteppingStone;
            return (
                deferred,
                AcceptanceLayers {
                    valid_measurement: true,
                    stepping_stone_admitted: true,
                    champion_promoted: false,
                    stepping_stone_reason: Some(
                        "admitted as stepping stone while champion promotion awaits InfoClockEProcess Ville threshold"
                            .to_owned(),
                    ),
                    promotion_reason: None,
                },
                false,
            );
        }

        // Layer 2: SteppingStoneAdmit — enforce quality floor across ALL paths (except genuine
        // per-instance Pareto specialists) and guard against AST bloat without meaningful gain.
        let ratio = self
            .config
            .dream
            .stepping_stone_min_score_ratio
            .clamp(0.0, 1.0);
        let scaled_floor = |base: f64, r: f64| {
            if base > 0.0 {
                base * r
            } else {
                base - base.abs().max(1.0) * (1.0 - r)
            }
        };
        let quality_floor = match prev_best.or(self.progress.baseline_score) {
            Some(base) => scaled_floor(base, ratio),
            None => f64::NEG_INFINITY,
        };
        let meets_quality_floor = score >= quality_floor;
        let valley_floor = match prev_best.or(self.progress.baseline_score) {
            Some(base) => scaled_floor(base, (ratio * 0.65).clamp(0.40, ratio)),
            None => f64::NEG_INFINITY,
        };
        let active_slot = program
            .branch_index
            .and_then(|idx| self.dream_engine.branch_grid().get(idx));
        let valley_root_incubating = active_slot.is_some_and(|slot| {
            slot.is_incubating()
                && slot.baseline_mode == crate::config::BaselineMode::CleanWithChampionHistory
                && slot.refine_step == 0
                && program.island_id.index() > 0
                && matches!(
                    slot.origin,
                    crate::dream::BranchOrigin::New | crate::dream::BranchOrigin::Underexplored
                )
        }) && score >= valley_floor;
        let valley_climb_incubating = active_slot.is_some_and(|slot| {
            slot.is_incubating()
                && slot.baseline_mode == crate::config::BaselineMode::CleanWithChampionHistory
                && slot.refine_step > 0
                && program.island_id.index() > 0
                && (parent_score.is_some_and(|ps| score > ps)
                    || slot.head_score.is_some_and(|hs| score > hs))
        }) && score >= valley_floor;
        let pareto_instance_win = preview.is_some_and(|d| d.pareto_instance_entered);
        let pareto_win = preview.is_some_and(|d| d.pareto_entered)
            && (meets_quality_floor || pareto_instance_win);
        let parent_improved = parent_score.is_some_and(|ps| score > ps) && meets_quality_floor;
        let island_best_win = preview.is_some_and(|d| d.is_island_best) && meets_quality_floor;
        let branch_incubating = active_slot.is_some_and(BranchSlot::is_incubating)
            && (meets_quality_floor
                || pareto_instance_win
                || valley_root_incubating
                || valley_climb_incubating);
        let parent_floor = match parent_score.or(self.progress.baseline_score).or(prev_best) {
            Some(base) => scaled_floor(base, 0.98),
            None => f64::NEG_INFINITY,
        };
        let latency_regression_only = preview.is_some_and(|d| d.latency_regression_bin);
        let map_elites_stone = preview.is_some_and(|d| d.map_elites_accepted)
            && !latency_regression_only
            && meets_quality_floor
            && score >= parent_floor;
        let hydra_niche_win = (meets_quality_floor || pareto_instance_win)
            && self.check_hydra_vbs_gain(program, report).is_some();
        let fast_candidate_exceeds_best = !is_champion_eligible_tier(report.effective_eval_tier())
            && prev_best.is_none_or(|b| score > b);

        // Parsimony / AST-bloat guard: reject stepping stones that bloat AST tokens beyond
        // `max_ast_bloat_ratio` without >= 0.5% score gain or genuine per-instance specialization.
        let ref_prog = program
            .parent_id
            .and_then(|pid| self.archive.get(pid))
            .or_else(|| self.best_program());
        let bloat_blocked = if !pareto_instance_win
            && !fast_candidate_exceeds_best
            && !valley_root_incubating
            && self.config.evaluator.max_ast_bloat_ratio > 0.0
            && let Some(rp) = ref_prog
            && let (Some(&cand_ast), Some(&ref_ast)) = (
                program.metrics.get("ast_tokens"),
                rp.metrics.get("ast_tokens"),
            )
            && ref_ast > 40.0
        {
            let ast_growth = (cand_ast - ref_ast) / ref_ast;
            let ref_sc = parent_score.or(prev_best).unwrap_or(score);
            let rel_gain = (score - ref_sc) / ref_sc.abs().max(1.0);
            if ast_growth > self.config.evaluator.max_ast_bloat_ratio && rel_gain < 0.005 {
                report.integrity.notes.push(format!(
                    "bloat_warning: ast_tokens grew +{:.1}% ({:.0} -> {:.0}) with only {:+.2}% score delta",
                    ast_growth * 100.0,
                    ref_ast,
                    cand_ast,
                    rel_gain * 100.0
                ));
                true
            } else {
                false
            }
        } else {
            false
        };

        let stepping_reason = if bloat_blocked {
            None
        } else if fast_candidate_exceeds_best {
            Some(
                "stepping stone on non-full tier (full verification required for champion promotion)",
            )
        } else if branch_incubating {
            Some("stepping stone admitted during branch incubation window")
        } else if hydra_niche_win {
            Some("stepping stone improved Hydra portfolio VBS (marginal niche specialist)")
        } else if parent_improved {
            Some("stepping stone improved over direct parent")
        } else if pareto_win {
            Some("stepping stone entered per-task/objective Pareto frontier")
        } else if island_best_win {
            Some("stepping stone established island best")
        } else if map_elites_stone {
            Some("stepping stone improved MAP-Elites behavioral niche")
        } else {
            None
        };

        if let Some(reason) = stepping_reason {
            program.acceptance = AcceptanceState::SteppingStone;
            (
                GateDecision::Accept {
                    reason: reason.to_owned(),
                    score,
                    is_new_best: false,
                },
                AcceptanceLayers {
                    valid_measurement: true,
                    stepping_stone_admitted: true,
                    champion_promoted: false,
                    stepping_stone_reason: Some(reason.to_owned()),
                    promotion_reason: None,
                },
                false,
            )
        } else {
            program.acceptance = AcceptanceState::Rejected;
            (
                GateDecision::Reject {
                    reason: format!(
                        "valid measurement ({score:.6}) did not qualify as stepping stone or champion"
                    ),
                    hard_stop: false,
                },
                AcceptanceLayers {
                    valid_measurement: true,
                    stepping_stone_admitted: false,
                    champion_promoted: false,
                    stepping_stone_reason: None,
                    promotion_reason: None,
                },
                false,
            )
        }
    }

    /// Finalizes `InfoClockEProcess` reset and `e-LOND` discovery rollback after post-hoc vetoes.
    ///
    /// Always strips the internal discovery marker from `report.measurements.scalar_scores`.
    pub(super) fn finalize_promotion_accounting(
        &mut self,
        report: &mut EvalReport,
        final_champion_promoted: bool,
    ) {
        let fdr_step_marker = report
            .measurements
            .scalar_scores
            .remove(INTERNAL_FDR_DISCOVERY_STEP_KEY);
        if final_champion_promoted {
            if let Some(ref mut eproc) = self.eprocess {
                eproc.reset();
            }
            return;
        }
        if let Some(step_f) = fdr_step_marker
            && step_f.is_finite()
            && step_f >= 1.0
            && step_f.round() as u64 == self.online_fdr.tests_run()
        {
            self.online_fdr.rollback_discovery();
            report.measurements.scalar_scores.insert(
                "online_fdr_discoveries".to_owned(),
                self.online_fdr.discoveries() as f64,
            );
        }
    }

    pub(super) fn update_progress_and_hard_stops(
        &mut self,
        program: &Program,
        report: &EvalReport,
        ctx: ProgressUpdateContext,
    ) {
        let ProgressUpdateContext {
            valid_measurement,
            accepted,
            champion_promoted,
            hard_stop_reason,
            cost,
            tokens_used,
            next_iter,
        } = ctx;
        let eval_failed = !valid_measurement
            || report.status != EvalStatus::Passed
            || (!report.measurements.scalar_scores.is_empty()
                && is_failed_evaluation_map(&report.measurements.scalar_scores));
        let metric_name = self.config.early_stopping_metric.as_str();
        let stopping_val = report
            .measurements
            .scalar_scores
            .get(metric_name)
            .copied()
            .or_else(|| {
                (metric_name == "combined_score")
                    .then_some(report.primary_score)
                    .flatten()
            })
            .filter(|v| v.is_finite());

        self.progress.iteration = next_iter;
        self.progress.total_evaluations += 1;
        self.progress.total_cost_usd += cost;
        self.win.evals += 1;
        self.win.cost_usd += cost;
        if valid_measurement && let Some(score) = report.primary_score.filter(|s| s.is_finite()) {
            self.win.reward_sum += score;
        }

        if accepted {
            self.progress.accepted_count += 1;
            self.win.accepted += 1;
            if champion_promoted && let Some(score) = report.primary_score {
                if self.progress.baseline_score.is_none() {
                    self.progress.baseline_score = Some(score);
                    self.scheduler.set_baseline(score);
                    self.dream_engine.catalog_mut().set_baseline_score(score);
                }
                if self.progress.best_score.is_none_or(|b| score > b) {
                    self.progress.best_score = Some(score);
                    self.progress.best_candidate_id = Some(program.id);
                }
            }
        } else {
            self.progress.rejected_count += 1;
            self.win.rejected += 1;
        }

        if let Some(reason) = hard_stop_reason
            && !self.hard_stops.halted
        {
            self.hard_stops.halted = true;
            self.hard_stops.halt_reason = Some(reason);
        }

        if !eval_failed {
            // Restrict target_score early stopping strictly to verified Full-tier Champion promotions.
            if champion_promoted
                && !self.hard_stops.halted
                && let Some(target) = self.config.target_score
                && let Some(val) = stopping_val
                && val >= target
            {
                self.hard_stops.halted = true;
                self.hard_stops.halt_reason = Some(format!(
                    "target_score reached ({metric_name}={val:.6} >= {target:.6})"
                ));
            }
            if let Some(val) = stopping_val {
                if champion_promoted
                    && self
                        .hard_stops
                        .plateau_best
                        .is_none_or(|b| val - b > self.config.convergence_threshold)
                {
                    self.hard_stops.plateau_best = Some(val);
                    self.hard_stops.stagnation_steps = 0;
                } else {
                    self.hard_stops.stagnation_steps += 1;
                }
                self.progress.stagnation_steps = self.hard_stops.stagnation_steps;
            }
            if let Some(patience) = self.config.early_stopping_patience
                && patience > 0
                && self.hard_stops.stagnation_steps >= patience
                && !self.hard_stops.halted
            {
                self.hard_stops.halted = true;
                self.hard_stops.halt_reason = Some(format!(
                    "early_stopping_patience reached ({patience} plateau steps on {metric_name})"
                ));
            }
        }
        self.hard_stops.record_outcome(
            accepted,
            cost,
            tokens_used,
            self.config.max_iterations,
            None,
            self.config.max_cost_usd,
        );
        self.hard_stops
            .check_token_limit(self.config.max_total_tokens);
    }
}

/// Extracted improvement delta bundle for [`InfoClockEProcess`](crate::eval::InfoClockEProcess).
struct EprocessDeltaInput {
    /// Orientation-aligned improvement observations (positive favors candidate).
    deltas: Vec<f64>,
    /// Optional empirical noise scale converting deltas to standardized z-units.
    emp_sigma: Option<f64>,
    /// True when `deltas` summarizes an unpaired comparison against a frozen noisy incumbent
    /// sample (`count >= 4`, `std_dev > 1e-6`); evaluated per candidate without accumulating the
    /// shared frozen baseline error across multiple candidates.
    frozen_incumbent_summary: bool,
}

/// Computes the conservative small-sample Student-t variance inflation factor using only
/// predictable prior incumbent degrees of freedom (`df_b = b_count - 1`).
fn predictable_baseline_t_factor(b_count: usize) -> f64 {
    let df_b = b_count.saturating_sub(1) as f64;
    if df_b <= 6.0 {
        (df_b / (df_b - 2.0).max(1.0)).sqrt().max(1.35)
    } else if df_b <= 10.0 {
        (df_b / (df_b - 2.0)).sqrt().max(1.15)
    } else {
        (df_b / (df_b - 2.0)).sqrt()
    }
}

/// Extracts orientation-aligned improvement deltas and optional empirical noise scale
/// for [`InfoClockEProcess`](crate::eval::InfoClockEProcess).
///
/// Never mixes incompatible metric keys (e.g. subtracting scalar `combined_score` from raw
/// `net_cpu_us` microseconds), never fabricates elementwise pairs from unpaired sample arrays,
/// and never peeks at candidate-batch `std_dev`. When comparing against a noisy frozen incumbent
/// (`b_st.count >= 4 && b_st.std_dev > 1e-6`), emits a single summary z-statistic scaled solely
/// by predictable prior baseline spread and `predictable_baseline_t_factor`. Uncalibrated
/// single-scalar deltas normalize by `best.abs() * 0.5` when `best.abs() > 10.0`.
fn extract_eprocess_deltas(
    report: &EvalReport,
    incumbent_stats: Option<&BTreeMap<String, SampleStats>>,
    score: f64,
    best: f64,
) -> EprocessDeltaInput {
    const PRIMARY_KEYS: &[&str] = &["combined_score", "primary_score", "score"];
    const PAIRED_KEYS: &[&str] = &[
        "combined_score",
        "primary_score",
        "score",
        "net_cpu_us",
        "cpu_us",
        "runtime_ms",
    ];
    let finite_vec = |st: &SampleStats| -> Vec<f64> {
        st.samples
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect()
    };

    if let Some(inc_map) = incumbent_stats {
        for &key in PAIRED_KEYS {
            if let (Some(c_st), Some(b_st)) =
                (report.measurements.sample_stats.get(key), inc_map.get(key))
            {
                let c_vals = finite_vec(c_st);
                let b_vals = finite_vec(b_st);
                if c_vals.len() >= 2
                    && b_st.count >= 4
                    && b_st.std_dev.is_finite()
                    && b_st.std_dev > 1e-6
                {
                    let b_mean = if b_vals.len() >= 2 {
                        b_vals.iter().sum::<f64>() / b_vals.len() as f64
                    } else {
                        b_st.mean
                    };
                    if b_mean.is_finite() {
                        let c_mean = c_vals.iter().sum::<f64>() / c_vals.len() as f64;
                        let minimize = is_minimize_objective(key);
                        let diff = if minimize {
                            b_mean - c_mean
                        } else {
                            c_mean - b_mean
                        };
                        let se = b_st.std_dev
                            * ((1.0 / c_vals.len() as f64) + (1.0 / b_st.count as f64)).sqrt();
                        let t_factor = predictable_baseline_t_factor(b_st.count);
                        let z = diff / (se * t_factor).max(1e-12);
                        if z.is_finite() {
                            return EprocessDeltaInput {
                                deltas: vec![z],
                                emp_sigma: Some(1.0),
                                frozen_incumbent_summary: true,
                            };
                        }
                    }
                }
                if c_vals.len() >= 2 && b_vals.len() >= 2 {
                    let minimize = is_minimize_objective(key);
                    let inc_mean = b_vals.iter().sum::<f64>() / b_vals.len() as f64;
                    let scale = if minimize {
                        inc_mean.abs().max(1.0)
                    } else {
                        1.0
                    };
                    let deltas = c_vals
                        .into_iter()
                        .map(|c| {
                            if minimize {
                                (inc_mean - c) / scale
                            } else {
                                c - inc_mean
                            }
                        })
                        .collect();
                    return EprocessDeltaInput {
                        deltas,
                        emp_sigma: None,
                        frozen_incumbent_summary: false,
                    };
                }
            }
        }
    }

    for &key in PRIMARY_KEYS {
        if let Some(c_st) = report.measurements.sample_stats.get(key) {
            let c_vals = finite_vec(c_st);
            if c_vals.len() >= 2 {
                return EprocessDeltaInput {
                    deltas: c_vals.into_iter().map(|c| c - best).collect(),
                    emp_sigma: None,
                    frozen_incumbent_summary: false,
                };
            }
        }
    }

    if let Some(b_st) = incumbent_stats.and_then(|inc_map| {
        PRIMARY_KEYS.iter().find_map(|&k| {
            inc_map
                .get(k)
                .filter(|b_st| b_st.count >= 4 && b_st.std_dev.is_finite() && b_st.std_dev > 1e-6)
        })
    }) {
        let se = b_st.std_dev * (1.0 + 1.0 / b_st.count as f64).sqrt();
        let t_factor = predictable_baseline_t_factor(b_st.count);
        let z = (score - best) / (se * t_factor).max(1e-12);
        if z.is_finite() {
            return EprocessDeltaInput {
                deltas: vec![z],
                emp_sigma: Some(1.0),
                frozen_incumbent_summary: true,
            };
        }
    }
    let delta = if best.abs() > 10.0 {
        (score - best) / (best.abs() * 0.5)
    } else {
        score - best
    };
    EprocessDeltaInput {
        deltas: vec![delta],
        emp_sigma: None,
        frozen_incumbent_summary: false,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use chrono::Utc;

    use crate::config::{EvolutionConfig, Preset};
    use crate::eval::compute_sample_stats;
    use crate::governor::Governor;
    use crate::model::{
        CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, IslandId,
        MeasurementTensor, Proposal, VariationOpKind,
    };

    fn mk_prop(code: &str, op: VariationOpKind, parent_id: Option<CandidateId>) -> Proposal {
        Proposal {
            id: CandidateId::new(),
            parent_id,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: op,
            proposed_code: code.to_owned(),
            diff_patch: None,
            rationale: None,
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::new(),
            entrypoint_path: Some("solve.py".to_owned()),
            paradigm: None,
            search_mode: None,
            ticket_id: None,
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: false,
            metadata: BTreeMap::new(),
        }
    }

    #[tokio::test]
    async fn p2_1b_reads_fallback_sequential_e_value_and_p1_3_observes_negative_symmetrically() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-acceptance-round2-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let mut cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            ..EvolutionConfig::default()
        };
        cfg.apply_preset(Preset::MicroKernel);
        cfg.database.disable_novelty_gate = true;
        cfg.metrology.enable_online_fdr = true;
        let mut gov = Governor::init_run(cfg).await.expect("init");

        let seed = mk_prop("def solve(): return 1\n", VariationOpKind::Seed, None);
        let seed_rep = EvalReport {
            candidate_id: seed.id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(1.0),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([("combined_score".to_owned(), 1.0)]),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        let sc = gov
            .evaluate_and_commit(seed, Some(seed_rep))
            .await
            .expect("seed");

        // Negative 3-sample candidate submitted while eproc.steps() == 0 must observe all 3 samples (n:n).
        let neg = mk_prop(
            "def solve(): return 0\n",
            VariationOpKind::Diff,
            Some(sc.candidate_id),
        );
        let neg_samples = vec![0.4, 0.5, 0.6];
        let mut neg_rep = EvalReport {
            candidate_id: neg.id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(0.5),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([("combined_score".to_owned(), 0.5)]),
                sample_stats: BTreeMap::from([(
                    "combined_score".to_owned(),
                    compute_sample_stats(&neg_samples),
                )]),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        neg_rep.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 6}));
        let _ = gov
            .evaluate_and_commit(neg, Some(neg_rep))
            .await
            .expect("neg");
        assert_eq!(gov.eprocess().unwrap().state().0, 3);
        assert!(gov.eprocess().unwrap().state().1 < 0.0);

        // Explicit paired 4-sample candidate with abba_optional_stopping=1.0 and NO pre-populated
        // sequential_e_value must feed the Rust fallback sequential_e_value (> 0) into e-LOND.
        let cand = mk_prop(
            "def solve(): return 5\n",
            VariationOpKind::Diff,
            Some(sc.candidate_id),
        );
        let c_samps = vec![5.0, 5.1, 5.2, 5.05];
        let b_samps = vec![1.0, 1.05, 0.98, 1.02];
        let cand_rep = EvalReport {
            candidate_id: cand.id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(5.09),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([
                    ("combined_score".to_owned(), 5.09),
                    ("abba_optional_stopping".to_owned(), 1.0),
                ]),
                sample_stats: BTreeMap::from([(
                    "paired_candidate_samples".to_owned(),
                    compute_sample_stats(&c_samps),
                )]),
                paired_baseline_samples: b_samps,
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence {
                raw_json: Some(serde_json::json!({"evaluator_invocations": 8})),
                ..EvalEvidence::default()
            },
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        let committed = gov
            .evaluate_and_commit(cand, Some(cand_rep))
            .await
            .expect("cand");
        let seq_e = committed.report.measurements.scalar_scores["sequential_e_value"];
        let fdr_e = committed.report.measurements.scalar_scores["online_fdr_e_value"];
        assert!(
            seq_e > 1.0,
            "expected computed fallback sequential_e_value > 1, got {seq_e}"
        );
        assert!(
            (fdr_e - seq_e).abs() < 1e-12,
            "online_fdr_e_value ({fdr_e}) must read fallback sequential_e_value ({seq_e})"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn epoch_eprocess_controls_left_skewed_null_and_recovers_from_deep_valley() {
        use crate::eval::InfoClockEProcess;

        // 1. Left-skewed zero-mean unit-variance null: P(+0.4472136)=5/6, P(-2.236068)=1/6.
        // Without negative-tail clipping, empirical Ville false-alarm rate stays <= alpha (0.05 + MC tol).
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let trials = 600usize;
        let mut false_alarms = 0usize;
        for _ in 0..trials {
            let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
            let mut rejected = false;
            for _cand in 0..30 {
                ep.begin_candidate_epoch();
                for _samp in 0..4 {
                    let z = if next_u64() % 6 == 0 {
                        -2.236_068_f64
                    } else {
                        0.447_213_6_f64
                    };
                    if ep.observe(z.min(8.0)).rejected_null {
                        rejected = true;
                        break;
                    }
                }
                if rejected {
                    break;
                }
            }
            if rejected {
                false_alarms += 1;
            }
        }
        let far = false_alarms as f64 / trials as f64;
        assert!(
            far <= 0.075,
            "left-skewed null false-alarm rate {far:.4} exceeded 0.075 ({false_alarms}/{trials})"
        );

        // 2. Deep valley recovery: 15 consecutive -10*sigma candidates followed by one +8*sigma
        // 6-sample breakthrough must cross Ville threshold (20.0) on its first Full evaluation.
        let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
        for _ in 0..15 {
            ep.begin_candidate_epoch();
            for _ in 0..6 {
                let _ = ep.observe(-10.0);
            }
        }
        let snapshot = ep.export_json();
        let mut restored = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
        restored.restore_json(&snapshot);
        assert_eq!(restored.export_json(), snapshot);

        restored.begin_candidate_epoch();
        let mut last = None;
        for _ in 0..6 {
            last = Some(restored.observe(8.0));
        }
        let step = last.expect("breakthrough step");
        assert!(
            step.rejected_null,
            "epoch mixture must recover from deep valley on first breakthrough: {step:?}"
        );
    }

    #[test]
    fn unpaired_eprocess_null_monte_carlo_controls_false_promotions() {
        use super::extract_eprocess_deltas;
        use crate::eval::InfoClockEProcess;

        let mut seed: u64 = 0x51A7_E0C1_9E37_79B9;
        let mut next_u = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
        };
        let mut next_normal = || {
            let (u1, u2) = (next_u(), next_u());
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };

        let trials = 2_000usize;
        let n = 6usize;
        let candidates = 15usize;
        let mut false_promotions = 0usize;
        for _ in 0..trials {
            let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
            let mut rejected = false;
            for _ in 0..candidates {
                let c_vals: Vec<f64> = (0..n).map(|_| 10.0 + next_normal()).collect();
                let b_vals: Vec<f64> = (0..n).map(|_| 10.0 + next_normal()).collect();
                let c_mean = c_vals.iter().sum::<f64>() / n as f64;
                let b_mean = b_vals.iter().sum::<f64>() / n as f64;
                let cand_rep = EvalReport {
                    candidate_id: CandidateId::new(),
                    status: EvalStatus::Passed,
                    tier: EvalTier::Full,
                    primary_score: Some(c_mean),
                    measurements: MeasurementTensor {
                        sample_stats: BTreeMap::from([(
                            "combined_score".to_owned(),
                            compute_sample_stats(&c_vals),
                        )]),
                        ..MeasurementTensor::default()
                    },
                    evidence: EvalEvidence::default(),
                    integrity: IntegrityChecks::default(),
                    duration_ms: 0,
                    evaluated_at: Utc::now(),
                    error_message: None,
                };
                let inc_stats =
                    BTreeMap::from([("combined_score".to_owned(), compute_sample_stats(&b_vals))]);
                let extracted =
                    extract_eprocess_deltas(&cand_rep, Some(&inc_stats), c_mean, b_mean);
                let scale_factor = extracted.emp_sigma.map_or(1.0, |s| ep.sigma() / s);
                let upper_cap = 8.0 * ep.sigma();
                ep.begin_candidate_epoch();
                let mut last = None;
                for d in extracted.deltas {
                    last = Some(ep.observe((d * scale_factor).min(upper_cap)));
                }
                if last.is_some_and(|s| s.rejected_null) {
                    rejected = true;
                    break;
                }
            }
            false_promotions += usize::from(rejected);
        }
        let fpr = false_promotions as f64 / trials as f64;
        assert!(
            fpr <= 0.055,
            "unpaired i.i.d. N(10,1) n=6 x15 null FPR {fpr:.4} exceeded 0.055 ({false_promotions}/{trials})"
        );
    }

    #[test]
    fn single_scalar_large_magnitude_delta_is_normalized() {
        use super::extract_eprocess_deltas;

        let rep = EvalReport {
            candidate_id: CandidateId::new(),
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(1005.0),
            measurements: MeasurementTensor::default(),
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 0,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        let large = extract_eprocess_deltas(&rep, None, 1005.0, 1000.0);
        assert!(large.emp_sigma.is_none());
        assert!(!large.frozen_incumbent_summary);
        assert_eq!(large.deltas.len(), 1);
        assert!((large.deltas[0] - 0.01).abs() < 1e-12);

        let small = extract_eprocess_deltas(&rep, None, 2.8, 1.0);
        assert!(small.emp_sigma.is_none());
        assert!(!small.frozen_incumbent_summary);
        assert!((small.deltas[0] - 1.8).abs() < 1e-12);
    }

    #[tokio::test]
    async fn finalize_promotion_accounting_resets_only_on_promotion_and_rolls_back_fdr() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-finalize-accounting-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let mut cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            ..EvolutionConfig::default()
        };
        cfg.apply_preset(Preset::MicroKernel);
        cfg.metrology.enable_online_fdr = true;
        let mut gov = Governor::init_run(cfg).await.expect("init");

        // Record one e-process observation and one e-LOND discovery.
        let _ = gov.eprocess.as_mut().unwrap().observe(3.0);
        let thr = gov.online_fdr.next_e_threshold();
        let d = gov.online_fdr.test_e_value(thr + 1.0);
        assert!(d.rejected && gov.online_fdr.discoveries() == 1);

        let mut report = EvalReport {
            candidate_id: CandidateId::new(),
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(2.0),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([
                    (
                        super::INTERNAL_FDR_DISCOVERY_STEP_KEY.to_owned(),
                        d.step as f64,
                    ),
                    ("online_fdr_discoveries".to_owned(), 1.0),
                ]),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 0,
            evaluated_at: Utc::now(),
            error_message: None,
        };

        // Post-hoc veto must preserve eprocess, roll back e-LOND discovery, and strip marker.
        gov.finalize_promotion_accounting(&mut report, false);
        assert_eq!(gov.eprocess().unwrap().state().0, 1);
        assert_eq!(gov.online_fdr().discoveries(), 0);
        assert_eq!(
            report
                .measurements
                .scalar_scores
                .get("online_fdr_discoveries"),
            Some(&0.0)
        );
        assert!(
            !report
                .measurements
                .scalar_scores
                .contains_key(super::INTERNAL_FDR_DISCOVERY_STEP_KEY)
        );

        // Confirmed promotion must reset eprocess and strip marker.
        report
            .measurements
            .scalar_scores
            .insert(super::INTERNAL_FDR_DISCOVERY_STEP_KEY.to_owned(), 999.0);
        gov.finalize_promotion_accounting(&mut report, true);
        assert_eq!(gov.eprocess().unwrap().state().0, 0);
        assert!(
            !report
                .measurements
                .scalar_scores
                .contains_key(super::INTERNAL_FDR_DISCOVERY_STEP_KEY)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn full_tier_incumbent_comparison_populates_e_value_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-evalue-fallback-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let mut cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            ..EvolutionConfig::default()
        };
        // Adaptive preset keeps eprocess disabled so we exercise fdr_e_value / bridge_seq_e fallbacks.
        cfg.apply_preset(Preset::Adaptive);
        cfg.database.disable_novelty_gate = true;
        cfg.metrology.enable_online_fdr = false;
        let mut gov = Governor::init_run(cfg).await.expect("init");
        assert!(gov.eprocess().is_none());

        let seed = mk_prop("def solve(): return 1\n", VariationOpKind::Seed, None);
        let seed_rep = EvalReport {
            candidate_id: seed.id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(1.0),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([("combined_score".to_owned(), 1.0)]),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        let sc = gov
            .evaluate_and_commit(seed, Some(seed_rep))
            .await
            .expect("seed");

        let cand = mk_prop(
            "def solve(): return 2\n",
            VariationOpKind::Diff,
            Some(sc.candidate_id),
        );
        let cand_rep = EvalReport {
            candidate_id: cand.id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(2.0),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([
                    ("combined_score".to_owned(), 2.0),
                    ("sequential_e_value".to_owned(), 7.5),
                ]),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        let committed = gov
            .evaluate_and_commit(cand, Some(cand_rep))
            .await
            .expect("cand");
        assert_eq!(
            committed.report.measurements.scalar_scores.get("e_value"),
            Some(&7.5)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn mk_score_report(id: CandidateId, score: f64, extra: &[(&str, f64)]) -> EvalReport {
        let mut scalar_scores = BTreeMap::from([("combined_score".to_owned(), score)]);
        for &(k, v) in extra {
            scalar_scores.insert(k.to_owned(), v);
        }
        EvalReport {
            candidate_id: id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(score),
            measurements: MeasurementTensor {
                scalar_scores,
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        }
    }

    #[tokio::test]
    async fn optional_stopping_without_eprocess_or_fdr_enforces_sequential_e_value() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-opt-stop-guard-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let mut cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            ..EvolutionConfig::default()
        };
        cfg.apply_preset(Preset::Adaptive);
        cfg.database.disable_novelty_gate = true;
        cfg.metrology.enable_online_fdr = false;
        let mut gov = Governor::init_run(cfg).await.expect("init");
        assert!(gov.eprocess().is_none());

        let seed = mk_prop("def solve(): return 1\n", VariationOpKind::Seed, None);
        let seed_rep = mk_score_report(seed.id, 1.0, &[]);
        let sc = gov
            .evaluate_and_commit(seed, Some(seed_rep))
            .await
            .expect("seed");

        let weak = mk_prop(
            "def solve(): return 2\n",
            VariationOpKind::Diff,
            Some(sc.candidate_id),
        );
        let weak_rep = mk_score_report(
            weak.id,
            2.0,
            &[("abba_optional_stopping", 1.0), ("sequential_e_value", 3.0)],
        );
        let weak_res = gov
            .evaluate_and_commit(weak, Some(weak_rep))
            .await
            .expect("weak");
        assert!(
            matches!(weak_res.decision, crate::model::GateDecision::Defer { .. }),
            "expected Defer when sequential_e_value=3.0 < 20.0, got {:?}",
            weak_res.decision
        );
        assert!(!weak_res.acceptance.champion_promoted);

        let strong = mk_prop(
            "def solve(): return 3\n",
            VariationOpKind::Diff,
            Some(sc.candidate_id),
        );
        let strong_rep = mk_score_report(
            strong.id,
            3.0,
            &[
                ("abba_optional_stopping", 1.0),
                ("sequential_e_value", 25.0),
            ],
        );
        let strong_res = gov
            .evaluate_and_commit(strong, Some(strong_rep))
            .await
            .expect("strong");
        assert!(
            strong_res.acceptance.champion_promoted,
            "expected promotion when sequential_e_value=25.0 >= 20.0, got {:?}",
            strong_res.decision
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn micro_kernel_python_bridge_paired_abba_promotes_breakthrough_single_eval() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-mk-paired-abba-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let mut cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            ..EvolutionConfig::default()
        };
        cfg.apply_preset(Preset::MicroKernel);
        cfg.database.disable_novelty_gate = true;
        let mut gov = Governor::init_run(cfg).await.expect("init");

        let seed = mk_prop("def solve(): return 0.5\n", VariationOpKind::Seed, None);
        let seed_rep = mk_score_report(seed.id, 0.50, &[]);
        let sc = gov
            .evaluate_and_commit(seed, Some(seed_rep))
            .await
            .expect("seed");
        assert!(sc.acceptance.champion_promoted);

        let base_samps = vec![
            0.50, 0.49, 0.51, 0.50, 0.495, 0.505, 0.50, 0.498, 0.502, 0.50, 0.499, 0.501,
        ];
        let cand_samps = vec![
            0.98, 0.97, 0.99, 0.98, 0.975, 0.985, 0.98, 0.978, 0.982, 0.98, 0.979, 0.981,
        ];
        let cand = mk_prop(
            "def solve(): return 0.98\n",
            VariationOpKind::Diff,
            Some(sc.candidate_id),
        );
        let mut cand_rep = mk_score_report(
            cand.id,
            0.98,
            &[
                ("sequential_e_value", 61.49),
                ("abba_optional_stopping", 1.0),
            ],
        );
        cand_rep.measurements.sample_stats.insert(
            "paired_candidate_samples".to_owned(),
            compute_sample_stats(&cand_samps),
        );
        cand_rep.measurements.paired_baseline_samples = base_samps;
        cand_rep.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 24}));
        let committed = gov
            .evaluate_and_commit(cand, Some(cand_rep))
            .await
            .expect("cand");
        assert!(
            committed.acceptance.champion_promoted,
            "paired ABBA +96% breakthrough (e=61.49 > 45.72) must promote on first eval: {:?}",
            committed.decision
        );
        assert_eq!(gov.progress().best_score, Some(0.98));
        assert_eq!(
            committed.report.measurements.scalar_scores.get("e_value"),
            Some(&61.49)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn frozen_incumbent_unpaired_monte_carlo_null_fpr_bounded() {
        use super::extract_eprocess_deltas;
        use crate::eval::InfoClockEProcess;

        let mut seed: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
        };
        let mut next_normal = || {
            let (u1, u2) = (next_u(), next_u());
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };

        let (trials, candidates, n_b, n_c) = (200usize, 100usize, 8usize, 8usize);
        let mut false_promotions = 0usize;

        for _ in 0..trials {
            let b_vals: Vec<f64> = (0..n_b).map(|_| 10.0 + next_normal()).collect();
            let b_mean = b_vals.iter().sum::<f64>() / n_b as f64;
            let inc_stats =
                BTreeMap::from([("combined_score".to_owned(), compute_sample_stats(&b_vals))]);
            let ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
            let mut rejected = false;
            for _ in 0..candidates {
                let c_vals: Vec<f64> = (0..n_c).map(|_| 10.0 + next_normal()).collect();
                let c_mean = c_vals.iter().sum::<f64>() / n_c as f64;
                let mut cand_rep = mk_score_report(CandidateId::new(), c_mean, &[]);
                cand_rep
                    .measurements
                    .sample_stats
                    .insert("combined_score".to_owned(), compute_sample_stats(&c_vals));
                let extracted =
                    extract_eprocess_deltas(&cand_rep, Some(&inc_stats), c_mean, b_mean);
                assert!(extracted.frozen_incumbent_summary);
                assert_eq!(extracted.deltas.len(), 1);
                let scale_factor = extracted.emp_sigma.map_or(1.0, |s| ep.sigma() / s);
                let upper_cap = 8.0 * ep.sigma();
                let mut cand_ep = InfoClockEProcess::new(
                    ep.prior_info(),
                    ep.alpha(),
                    ep.sigma(),
                    ep.is_one_sided(),
                );
                let mut last = None;
                for d in extracted.deltas {
                    last = Some(cand_ep.observe((d * scale_factor).min(upper_cap)));
                }
                if last.is_some_and(|s| s.rejected_null) {
                    rejected = true;
                    break;
                }
            }
            false_promotions += usize::from(rejected);
        }
        let fpr = false_promotions as f64 / trials as f64;
        assert!(
            fpr <= 0.05,
            "frozen-incumbent null FPR {fpr:.4} exceeded 0.05 ({false_promotions}/{trials})"
        );

        // Confirm live Governor does not accumulate frozen-incumbent summaries into persistent eproc.
        let dir = std::env::temp_dir().join(format!(
            "evolve-frozen-inc-gov-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let mut cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            ..EvolutionConfig::default()
        };
        cfg.apply_preset(Preset::MicroKernel);
        cfg.database.disable_novelty_gate = true;
        cfg.metrology.enable_online_fdr = false;
        let mut gov = Governor::init_run(cfg).await.expect("init");

        let b_vals = vec![9.5, 9.8, 10.1, 10.2, 9.9, 10.0, 10.3, 10.2];
        let seed = mk_prop("def solve(): return 10\n", VariationOpKind::Seed, None);
        let mut seed_rep = mk_score_report(seed.id, 10.0, &[]);
        seed_rep
            .measurements
            .sample_stats
            .insert("combined_score".to_owned(), compute_sample_stats(&b_vals));
        let sc = gov
            .evaluate_and_commit(seed, Some(seed_rep))
            .await
            .expect("seed");
        let c_vals = vec![10.1, 10.2, 10.3, 10.15, 10.25, 10.2, 10.1, 10.3];
        let cand = mk_prop(
            "def solve(): return 10.2\n",
            VariationOpKind::Diff,
            Some(sc.candidate_id),
        );
        let mut cand_rep = mk_score_report(cand.id, 10.2, &[]);
        cand_rep
            .measurements
            .sample_stats
            .insert("combined_score".to_owned(), compute_sample_stats(&c_vals));
        let res = gov
            .evaluate_and_commit(cand, Some(cand_rep))
            .await
            .expect("cand");
        assert!(!res.acceptance.champion_promoted);
        assert_eq!(gov.eprocess().unwrap().state().0, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
