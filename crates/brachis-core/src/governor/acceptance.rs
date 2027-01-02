//! Step 6 (`AcceptGate`) orthogonal 3-layer acceptance gates (`ValidMeasurement`,
//! `SteppingStoneAdmit`, `ChampionPromote`), `InfoClockEProcess` delta extraction,
//! and progress / circuit-breaker updates.

use crate::archive::AdmissionPreview;
use crate::dream::BranchSlot;
use crate::eval::{
    EpsilonCandidate, MeasurementValidity, SignedMargin, check_guard_metrics,
    cmp_epsilon_lexicographic, evaluate_measurement_validity, is_champion_eligible_tier,
    is_failed_evaluation_map, margin_ast_growth, margin_compile_tax, margin_guard_metric,
    margin_latency_budget, margin_memory_budget, total_violation,
};
use crate::model::{
    AcceptanceLayers, AcceptanceState, EvalReport, EvalStatus, EvalTier, GateDecision, Program,
};
use crate::traits::{AcceptanceGate, ArchiveIndex};

use super::Governor;
use super::acceptance_diagnostics::{
    diag_abba_optional_stopping, diag_ast_bloat, diag_guard_metrics, diag_info_clock_eprocess,
    diag_integrity_gate, diag_measurement_validity, diag_non_full_tier_skip, diag_online_fdr,
    diag_paired_confirmed_regression, diag_racing_deadline, diag_require_external_pairing,
    diag_require_measured_gain, diag_required_metrics, diag_statistical_promote_failure,
    diag_stepping_stone_miss, diag_suspect_quarantine, extract_eprocess_deltas,
    hydrate_paired_samples_from_raw_json, populate_hedged_eb_bounds,
};
use super::gate_diagnostics::{GateDiagnosticEntry, GateSeverity};
use super::types::ProgressUpdateContext;

pub(super) const INTERNAL_FDR_DISCOVERY_STEP_KEY: &str = "__internal_fdr_discovery_step";

/// Typed input bundle for [`Governor::evaluate_three_layer_acceptance`].
pub(super) struct AcceptanceEvalInput {
    pub(super) parent_score: Option<f64>,
    pub(super) preview: Option<AdmissionPreview>,
    pub(super) prev_best: Option<f64>,
    pub(super) require_measured_gain: bool,
    pub(super) is_artifact_retest: bool,
    pub(super) soft_margins: Vec<SignedMargin>,
}

/// Complete outcome of orthogonal 3-layer acceptance evaluation including structured diagnostics
/// and Takahama-Sakai soft-constraint accounting.
pub(super) struct AcceptanceOutcome {
    pub(super) decision: GateDecision,
    pub(super) layers: AcceptanceLayers,
    pub(super) hard_stop: bool,
    pub(super) diagnostics: Vec<GateDiagnosticEntry>,
    pub(super) soft_margins: Vec<SignedMargin>,
    pub(super) total_violation_phi: f64,
    pub(super) epsilon_t: f64,
}

/// Returns `true` when `program`/`report` represents an unevaluated initial seed registered
/// without scoring (so it must not be recorded as a hard reject or block novelty).
pub(super) fn is_unevaluated_seed(program: &Program, report: &EvalReport) -> bool {
    program.variation_op == Some(crate::model::VariationOpKind::Seed)
        && (report.status == EvalStatus::Pending
            || (report.status == EvalStatus::Passed
                && report.primary_score.is_none()
                && report.error_message.is_none()))
}

impl Governor {
    /// Evaluates the 3 orthogonal acceptance layers:
    /// Layer 1 (`ValidMeasurement`), Layer 2 (`SteppingStoneAdmit`), Layer 3 (`ChampionPromote`).
    pub(super) fn evaluate_three_layer_acceptance(
        &mut self,
        program: &mut Program,
        report: &mut EvalReport,
        input: AcceptanceEvalInput,
    ) -> AcceptanceOutcome {
        let AcceptanceEvalInput {
            parent_score,
            preview,
            prev_best,
            require_measured_gain,
            is_artifact_retest,
            mut soft_margins,
        } = input;
        let mut diagnostics = Vec::new();
        let next_iter = self.progress.iteration.saturating_add(1);
        let soft_cfg = self.config.metrology.soft_gate;
        let mut epsilon_t =
            self.soft_gate_schedule
                .step(next_iter, self.config.max_iterations, &soft_cfg);

        if is_unevaluated_seed(program, report) {
            program.acceptance = AcceptanceState::Pending;
            let total_phi = total_violation(&soft_margins);
            return AcceptanceOutcome {
                decision: GateDecision::Defer {
                    reason: "unevaluated initial seed registered without scoring".to_owned(),
                    next_tier: EvalTier::Full,
                },
                layers: AcceptanceLayers::default(),
                hard_stop: false,
                diagnostics,
                soft_margins,
                total_violation_phi: total_phi,
                epsilon_t,
            };
        }

        // Run configured anti-cheat composite integrity gate (e.g. NullModelAblationGate).
        if let Some(ref gate) = self.integrity_gate
            && let GateDecision::Reject { reason, hard_stop } =
                gate.decide(program, report, &self.progress)
        {
            diagnostics.push(diag_integrity_gate(&reason, hard_stop));
            program.acceptance = AcceptanceState::Rejected;
            if report.status == EvalStatus::Passed {
                report.status = EvalStatus::Rejected;
            }
            if report.error_message.is_none() {
                report.error_message = Some(reason.clone());
            }
            let total_phi = total_violation(&soft_margins);
            return AcceptanceOutcome {
                decision: GateDecision::Reject { reason, hard_stop },
                layers: AcceptanceLayers::default(),
                hard_stop,
                diagnostics,
                soft_margins,
                total_violation_phi: total_phi,
                epsilon_t,
            };
        }
        let score = match evaluate_measurement_validity(report, true, self.null_ablation_max_delta)
        {
            MeasurementValidity::Invalid { reason, hard_stop } => {
                diagnostics.push(diag_measurement_validity(
                    report,
                    &reason,
                    hard_stop,
                    self.config.evaluator.command.is_some(),
                ));
                program.acceptance = AcceptanceState::Rejected;
                if report.status == EvalStatus::Passed {
                    report.status = EvalStatus::Rejected;
                }
                if report.error_message.is_none() {
                    report.error_message = Some(reason.clone());
                }
                let total_phi = total_violation(&soft_margins);
                return AcceptanceOutcome {
                    decision: GateDecision::Reject { reason, hard_stop },
                    layers: AcceptanceLayers::default(),
                    hard_stop,
                    diagnostics,
                    soft_margins,
                    total_violation_phi: total_phi,
                    epsilon_t,
                };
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
        hydrate_paired_samples_from_raw_json(report);

        // Record signed soft-constraint margins for compile tax, latency, and memory budgets.
        if let Some(compile_ms) = report.measurements.compile_tax_ms.filter(|v| v.is_finite())
            && let Some(rt_ms) = report
                .measurements
                .runtime_ms
                .filter(|v| v.is_finite() && *v > 0.0)
        {
            soft_margins.push(margin_compile_tax(compile_ms, rt_ms * 0.50, "ms_ratio"));
        }
        if let Some(rt_ms) = report
            .measurements
            .runtime_ms
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            let budget_ms = (self.config.evaluator.timeout_secs as f64) * 1000.0;
            if budget_ms > 0.0 {
                soft_margins.push(margin_latency_budget(rt_ms, budget_ms));
            }
        }
        if let Some(mem_limit_mb) = self.config.evaluator.memory_limit_mb
            && let Some(obs_mb) = report
                .measurements
                .scalar_scores
                .get("peak_rss_mb")
                .or_else(|| report.measurements.scalar_scores.get("memory_mb"))
                .copied()
                .filter(|v| v.is_finite() && *v >= 0.0)
        {
            soft_margins.push(margin_memory_budget(obs_mb, mem_limit_mb as f64));
        }

        // Demote bytecode `require_measured_gain` from a hard binary reject to a soft signed
        // margin evaluated under Takahama-Sakai epsilon-lexicographic relaxation (warning emitted).
        if require_measured_gain
            && let Some(gain_baseline) = parent_score.or(prev_best).filter(|b| b.is_finite())
            && score <= gain_baseline
        {
            let require_bench = self.config.metrology.bytecode_require_bench_hot_locals;
            let hard_max = self.config.metrology.bytecode_hard_max_hot_locals;
            let mut soft_diag =
                diag_require_measured_gain(score, gain_baseline, require_bench, hard_max);
            soft_diag.severity = GateSeverity::Warning;
            diagnostics.push(soft_diag);
            let deficit = ((gain_baseline - score) / gain_baseline.abs().max(1.0)).max(0.05);
            soft_margins.push(SignedMargin::new(
                "bytecode_measured_gain",
                deficit,
                0.0,
                1.0,
                crate::eval::ConstraintDirection::UpperBound,
                "ratio",
            ));
        }

        // Layer 3: ChampionPromote — strictly requires Full/Holdout/Final EFFECTIVE tier + statistical check.
        let mut deferred_decision: Option<GateDecision> = None;
        let mut deferred_stepping_reason: Option<String> = None;
        let mut champ_gate_reject_reason: Option<String> = None;
        let effective_tier = report.effective_eval_tier();
        let suspect_block = !self.trust_state.suspect_candidates.is_empty();
        if is_champion_eligible_tier(effective_tier) && !suspect_block {
            if let Err(req_err) = crate::eval::paired_gates::check_required_metrics(
                &report.measurements.scalar_scores,
                &self.config.evaluator.required_metrics,
            ) {
                diagnostics.push(diag_required_metrics(
                    &req_err,
                    &self.config.evaluator.required_metrics,
                ));
                program.acceptance = AcceptanceState::Rejected;
                if report.error_message.is_none() {
                    report.error_message = Some(req_err.clone());
                }
                let total_phi = total_violation(&soft_margins);
                return AcceptanceOutcome {
                    decision: GateDecision::Reject {
                        reason: req_err,
                        hard_stop: false,
                    },
                    layers: AcceptanceLayers {
                        valid_measurement: true,
                        stepping_stone_admitted: false,
                        champion_promoted: false,
                        stepping_stone_reason: None,
                        promotion_reason: None,
                    },
                    hard_stop: false,
                    diagnostics,
                    soft_margins,
                    total_violation_phi: total_phi,
                    epsilon_t,
                };
            }
            if self.config.evaluator.require_external_pairing
                && prev_best.is_some()
                && report.measurements.paired_baseline_samples.is_empty()
            {
                diagnostics.push(diag_require_external_pairing(prev_best));
                deferred_decision = Some(GateDecision::Defer {
                    reason: "needs_retest: external paired baseline samples required for champion promotion"
                        .to_owned(),
                    next_tier: EvalTier::Full,
                });
                deferred_stepping_reason = Some(
                    "admitted as stepping stone while champion promotion awaits external paired baseline samples"
                        .to_owned(),
                );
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
            if deferred_decision.is_none()
                && !self.config.evaluator.guard_metrics.is_empty()
                && let Some(inc_sc) = incumbent_scalars
                && let Err(guard_err) = check_guard_metrics(
                    &report.measurements.scalar_scores,
                    inc_sc,
                    &self.config.evaluator.guard_metrics,
                )
            {
                for (metric, &tol) in &self.config.evaluator.guard_metrics {
                    if let (Some(&cv), Some(&bv)) = (
                        report.measurements.scalar_scores.get(metric),
                        inc_sc.get(metric),
                    ) && cv.is_finite()
                        && bv.is_finite()
                    {
                        let min_obj = crate::archive::pareto::is_minimize_objective(metric);
                        let rel_reg = if min_obj {
                            ((cv - bv) / bv.abs().max(1e-9)).max(0.0)
                        } else {
                            ((bv - cv) / bv.abs().max(1e-9)).max(0.0)
                        };
                        soft_margins.push(margin_guard_metric(metric, rel_reg, tol));
                    }
                }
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
                let total_phi = total_violation(&soft_margins);
                self.soft_gate_schedule
                    .observe_violation(total_phi, &soft_cfg);
                epsilon_t =
                    self.soft_gate_schedule
                        .step(next_iter, self.config.max_iterations, &soft_cfg);
                let within_soft_budget = soft_cfg.enabled && total_phi <= epsilon_t;
                if is_specialist || within_soft_budget {
                    diagnostics.push(diag_guard_metrics(&guard_err, GateSeverity::Warning, true));
                    program.acceptance = AcceptanceState::SteppingStone;
                    let spec_reason = if is_specialist {
                        format!(
                            "archived as distribution specialist; global promotion blocked: {guard_err}"
                        )
                    } else {
                        format!(
                            "admitted as soft-gated stepping stone (phi={total_phi:.4} <= epsilon_t={epsilon_t:.4}); global promotion blocked: {guard_err}"
                        )
                    };
                    return AcceptanceOutcome {
                        decision: GateDecision::Accept {
                            reason: spec_reason.clone(),
                            score,
                            is_new_best: false,
                        },
                        layers: AcceptanceLayers {
                            valid_measurement: true,
                            stepping_stone_admitted: true,
                            champion_promoted: false,
                            stepping_stone_reason: Some(spec_reason),
                            promotion_reason: None,
                        },
                        hard_stop: false,
                        diagnostics,
                        soft_margins,
                        total_violation_phi: total_phi,
                        epsilon_t,
                    };
                }
                diagnostics.push(diag_guard_metrics(
                    &guard_err,
                    GateSeverity::HardReject,
                    false,
                ));
                program.acceptance = AcceptanceState::Rejected;
                if report.error_message.is_none() {
                    report.error_message = Some(guard_err.clone());
                }
                return AcceptanceOutcome {
                    decision: GateDecision::Reject {
                        reason: guard_err,
                        hard_stop: false,
                    },
                    layers: AcceptanceLayers {
                        valid_measurement: true,
                        stepping_stone_admitted: false,
                        champion_promoted: false,
                        stepping_stone_reason: None,
                        promotion_reason: None,
                    },
                    hard_stop: false,
                    diagnostics,
                    soft_margins,
                    total_violation_phi: total_phi,
                    epsilon_t,
                };
            }
            if deferred_decision.is_none() {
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
                    populate_hedged_eb_bounds(
                        report,
                        cand,
                        base,
                        hib,
                        self.config.metrology.hedged_eb_alpha,
                        self.config.evaluator.min_paired_samples,
                        self.config.metrology.max_abba_pairs,
                    );
                }
                // Read sequential_e_value AFTER the Rust fallback populates it (P2-1b).
                let bridge_seq_e = report
                    .measurements
                    .scalar_scores
                    .get("sequential_e_value")
                    .copied()
                    .filter(|v| v.is_finite() && *v >= 0.0);
                let is_initial_seed = prev_best.is_none()
                    && program.variation_op == Some(crate::model::VariationOpKind::Seed);
                let mut champ_decision = if is_initial_seed {
                    self.anchor_champion_id = Some(program.id);
                    GateDecision::Accept {
                        reason: "initial seed baseline anchored global champion".to_owned(),
                        score,
                        is_new_best: true,
                    }
                } else {
                    self.champion_gate.decide_with_champion_samples(
                        program,
                        report,
                        &progress_for_champ,
                        incumbent_stats,
                    )
                };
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
                        diagnostics.push(diag_abba_optional_stopping(
                            seq_e,
                            alpha_threshold,
                            prev_best,
                        ));
                        let reason = format!(
                            "ABBA optional-stopping sequential e-value {seq_e:.3} below 1/alpha {alpha_threshold:.1}"
                        );
                        deferred_stepping_reason = Some(format!(
                            "admitted as stepping stone while champion promotion awaits ABBA optional-stopping sequential e-value ({seq_e:.3} < {alpha_threshold:.1})"
                        ));
                        champ_decision = GateDecision::Defer {
                            reason,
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
                            diagnostics.push(diag_info_clock_eprocess(
                                paired_e,
                                threshold,
                                "paired_abba",
                                prev_best,
                            ));
                            let reason = format!(
                                "Paired ABBA sequential e-value {paired_e:.3} below Ville threshold {threshold:.1}"
                            );
                            deferred_stepping_reason = Some(format!(
                                "admitted as stepping stone while champion promotion awaits InfoClockEProcess Ville threshold ({paired_e:.3} < {threshold:.1})"
                            ));
                            champ_decision = GateDecision::Defer {
                                reason,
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
                                let mode_lbl = if extracted.frozen_incumbent_summary {
                                    "frozen_incumbent"
                                } else {
                                    "info_clock"
                                };
                                diagnostics.push(diag_info_clock_eprocess(
                                    step.e_value,
                                    step.threshold,
                                    mode_lbl,
                                    prev_best,
                                ));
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
                                deferred_stepping_reason = Some(format!(
                                    "admitted as stepping stone while champion promotion awaits InfoClockEProcess Ville threshold ({:.3} < {:.1})",
                                    step.e_value, step.threshold
                                ));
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
                // Step e-LOND ONLY on Tier 3 global champion attempts that already passed prior
                // primary gates with positive direction evidence (and are not artifact retests).
                // This prevents failed/regressing/retest evaluations from starving alpha-wealth
                // and eliminates ordering/double-gating against `StatisticalPromoteGate`.
                let prior_gates_passed = !eproc_deferred
                    && !is_pairing_reject
                    && !is_artifact_retest
                    && matches!(
                        champ_decision,
                        GateDecision::Accept {
                            is_new_best: true,
                            ..
                        }
                    );
                if self.config.metrology.enable_online_fdr
                    && prev_best.is_some()
                    && prior_gates_passed
                    && let Some((_, cand, base, hib, verified_multi)) = explicit_paired
                {
                    let cand_e_opt = if optional_stopping_active {
                        let diffs_pos = cand
                            .iter()
                            .zip(&base)
                            .map(|(c, b)| if hib { c - b } else { b - c })
                            .sum::<f64>()
                            > 0.0;
                        diffs_pos
                            .then(|| bridge_seq_e.unwrap_or(0.0))
                            .filter(|&e| e > 0.0)
                    } else {
                        match crate::eval::paired_gates::paired_ttest_with_invocations(
                            &cand,
                            &base,
                            self.champion_gate.alpha,
                            true,
                            hib,
                            verified_multi,
                        ) {
                            Some(pt) if pt.t_stat > 0.0 && pt.p_value.is_finite() => Some(
                                crate::eval::online_fdr::p_value_to_mixture_e_value(pt.p_value),
                            ),
                            _ => None,
                        }
                    };
                    if let Some(cand_e) = cand_e_opt {
                        let fdr = self.online_fdr.test_e_value(cand_e);
                        fdr_e_value = Some(fdr.e_value);
                        if fdr.rejected {
                            report.measurements.scalar_scores.insert(
                                INTERNAL_FDR_DISCOVERY_STEP_KEY.to_owned(),
                                fdr.step as f64,
                            );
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
                        if !fdr.rejected {
                            eproc_deferred = true;
                            diagnostics.push(diag_online_fdr(
                                fdr.e_value,
                                fdr.threshold,
                                fdr.alpha_t,
                                fdr.step,
                                prev_best,
                            ));
                            let reason = format!(
                                "e-LOND online FDR deferred promotion: e={:.3} < {:.2} (alpha_t={:.4}, step={})",
                                fdr.e_value, fdr.threshold, fdr.alpha_t, fdr.step
                            );
                            deferred_stepping_reason = Some(format!(
                                "admitted as stepping stone while champion promotion awaits e-LOND online FDR threshold (e={:.3} < {:.2}, step={})",
                                fdr.e_value, fdr.threshold, fdr.step
                            ));
                            champ_decision = GateDecision::Defer {
                                reason,
                                next_tier: EvalTier::Full,
                            };
                        }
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
                let abba_admin_stop = report
                    .evidence
                    .raw_json
                    .as_ref()
                    .and_then(|v| v.get("abba_administrative_stop"))
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
                    || report
                        .measurements
                        .scalar_scores
                        .get("abba_administrative_stop")
                        .copied()
                        .unwrap_or(0.0)
                        > 0.5;
                let abba_futility = report
                    .evidence
                    .raw_json
                    .as_ref()
                    .and_then(|v| v.get("abba_futility_stop"))
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let promoted_now = !eproc_deferred
                    && matches!(
                        champ_decision,
                        GateDecision::Accept {
                            is_new_best: true,
                            ..
                        }
                    );
                let alpha_threshold = 1.0 / self.champion_gate.alpha.clamp(1e-9, 1.0);
                let eff_e = eproc_e_value
                    .or(fdr_e_value)
                    .or(bridge_seq_e)
                    .unwrap_or(0.0);
                if abba_admin_stop
                    && !abba_futility
                    && !promoted_now
                    && !is_pairing_reject
                    && prev_best.is_some()
                    && eff_e < alpha_threshold
                {
                    diagnostics.push(diag_racing_deadline(
                        report,
                        eff_e,
                        alpha_threshold,
                        prev_best,
                        self.config.evaluator.timeout_secs,
                    ));
                }
                if eproc_deferred {
                    deferred_decision = Some(champ_decision);
                } else if let GateDecision::Accept {
                    reason,
                    score: acc_score,
                    is_new_best: true,
                } = champ_decision
                {
                    let total_phi = total_violation(&soft_margins);
                    self.soft_gate_schedule
                        .observe_violation(total_phi, &soft_cfg);
                    epsilon_t = self.soft_gate_schedule.step(
                        next_iter,
                        self.config.max_iterations,
                        &soft_cfg,
                    );
                    program.acceptance = AcceptanceState::Champion;
                    return AcceptanceOutcome {
                        decision: GateDecision::Accept {
                            reason: reason.clone(),
                            score: acc_score,
                            is_new_best: true,
                        },
                        layers: AcceptanceLayers {
                            valid_measurement: true,
                            stepping_stone_admitted: true,
                            champion_promoted: true,
                            stepping_stone_reason: Some("promoted to global champion".to_owned()),
                            promotion_reason: Some(reason),
                        },
                        hard_stop: false,
                        diagnostics,
                        soft_margins,
                        total_violation_phi: total_phi,
                        epsilon_t,
                    };
                } else if is_pairing_reject {
                    if let Some(diag) = diag_statistical_promote_failure(
                        &champ_decision,
                        score,
                        prev_best,
                        self.champion_gate.alpha,
                        self.champion_gate.min_paired_samples,
                    ) {
                        diagnostics.push(diag);
                    }
                    program.acceptance = AcceptanceState::Rejected;
                    if let GateDecision::Reject { ref reason, .. } = champ_decision
                        && report.error_message.is_none()
                    {
                        report.error_message = Some(reason.clone());
                    }
                    let total_phi = total_violation(&soft_margins);
                    return AcceptanceOutcome {
                        decision: champ_decision,
                        layers: AcceptanceLayers {
                            valid_measurement: true,
                            stepping_stone_admitted: false,
                            champion_promoted: false,
                            stepping_stone_reason: None,
                            promotion_reason: None,
                        },
                        hard_stop: false,
                        diagnostics,
                        soft_margins,
                        total_violation_phi: total_phi,
                        epsilon_t,
                    };
                } else {
                    if let Some(diag) = diag_statistical_promote_failure(
                        &champ_decision,
                        score,
                        prev_best,
                        self.champion_gate.alpha,
                        self.champion_gate.min_paired_samples,
                    ) {
                        diagnostics.push(diag);
                    }
                    champ_gate_reject_reason = match &champ_decision {
                        GateDecision::Reject { reason, .. }
                        | GateDecision::Defer { reason, .. } => Some(reason.clone()),
                        _ => None,
                    };
                }
            }
        } else {
            if !is_champion_eligible_tier(effective_tier) {
                diagnostics.push(diag_non_full_tier_skip(effective_tier, score, prev_best));
            }
            if suspect_block {
                diagnostics.push(diag_suspect_quarantine(
                    self.trust_state.suspect_candidates.len(),
                ));
            }
            if self.progress.baseline_score.is_none() && !suspect_block {
                self.progress.baseline_score = Some(score);
                self.scheduler.set_baseline(score);
                self.dream_engine.catalog_mut().set_baseline_score(score);
            }
        }
        if let Some(deferred) = deferred_decision {
            let reason_for_stone = deferred_stepping_reason.unwrap_or_else(|| match &deferred {
                GateDecision::Defer { reason, .. } => {
                    format!(
                        "admitted as stepping stone while champion promotion deferred: {reason}"
                    )
                }
                _ => "admitted as stepping stone while champion promotion deferred".to_owned(),
            });
            program.acceptance = AcceptanceState::SteppingStone;
            let total_phi = total_violation(&soft_margins);
            self.soft_gate_schedule
                .observe_violation(total_phi, &soft_cfg);
            epsilon_t =
                self.soft_gate_schedule
                    .step(next_iter, self.config.max_iterations, &soft_cfg);
            return AcceptanceOutcome {
                decision: deferred,
                layers: AcceptanceLayers {
                    valid_measurement: true,
                    stepping_stone_admitted: true,
                    champion_promoted: false,
                    stepping_stone_reason: Some(reason_for_stone),
                    promotion_reason: None,
                },
                hard_stop: false,
                diagnostics,
                soft_margins,
                total_violation_phi: total_phi,
                epsilon_t,
            };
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
        let champ_proxy = self
            .best_program()
            .and_then(|p| p.eval_report.as_ref())
            .and_then(|r| r.measurements.scalar_scores.get("proxy_score").copied())
            .filter(|v| v.is_finite());
        let cand_proxy = report
            .measurements
            .scalar_scores
            .get("proxy_score")
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(score);
        let fast_candidate_exceeds_best = !is_champion_eligible_tier(report.effective_eval_tier())
            && match champ_proxy {
                Some(cp) => cand_proxy > cp,
                None => false,
            };
        let futility_stop_flag = report
            .evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("abba_futility_stop"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let futility_e_val = report
            .measurements
            .scalar_scores
            .get("futility_e_value")
            .copied()
            .unwrap_or(0.0);
        let seq_e_val = report
            .measurements
            .scalar_scores
            .get("sequential_e_value")
            .copied()
            .unwrap_or(1.0);
        let paired_confirmed_regression = !report.measurements.paired_baseline_samples.is_empty()
            && (futility_stop_flag || (futility_e_val >= 3.0 && seq_e_val < 0.25));

        // Parsimony / AST-bloat guard: reject stepping stones that bloat AST tokens beyond
        // `max_ast_bloat_ratio` without >= 0.5% score gain or genuine per-instance specialization.
        let ref_prog = program
            .parent_id
            .and_then(|pid| self.archive.get(pid))
            .or_else(|| self.best_program());
        let mut bloat_detail: Option<(f64, f64, f64, f64)> = None;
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
            soft_margins.push(margin_ast_growth(
                ast_growth,
                self.config.evaluator.max_ast_bloat_ratio,
            ));
            if ast_growth > self.config.evaluator.max_ast_bloat_ratio && rel_gain < 0.005 {
                report.integrity.notes.push(format!(
                    "bloat_warning: ast_tokens grew +{:.1}% ({:.0} -> {:.0}) with only {:+.2}% score delta",
                    ast_growth * 100.0,
                    ref_ast,
                    cand_ast,
                    rel_gain * 100.0
                ));
                bloat_detail = Some((ast_growth, ref_ast, cand_ast, rel_gain));
                true
            } else {
                false
            }
        } else {
            false
        };

        let total_phi = total_violation(&soft_margins);
        self.soft_gate_schedule
            .observe_violation(total_phi, &soft_cfg);
        epsilon_t = self
            .soft_gate_schedule
            .step(next_iter, self.config.max_iterations, &soft_cfg);

        // 3-step Takahama-Sakai epsilon-lexicographic comparison for island/parent competition.
        let eps_beats_parent = parent_score.is_some_and(|ps| {
            cmp_epsilon_lexicographic(
                EpsilonCandidate {
                    fitness: score,
                    phi: total_phi,
                },
                EpsilonCandidate {
                    fitness: ps,
                    phi: 0.0,
                },
                epsilon_t,
            ) == std::cmp::Ordering::Greater
        });
        let soft_bloat_relaxed = bloat_blocked && soft_cfg.enabled && total_phi <= epsilon_t;
        let effective_bloat_blocked = bloat_blocked && !soft_bloat_relaxed;

        let paired_reg_blocked = paired_confirmed_regression && !valley_root_incubating;
        let stepping_reason = if effective_bloat_blocked || paired_reg_blocked {
            None
        } else if fast_candidate_exceeds_best {
            Some(
                "stepping stone on non-full tier (full verification required for champion promotion)",
            )
        } else if branch_incubating {
            Some("stepping stone admitted during branch incubation window")
        } else if hydra_niche_win {
            Some("stepping stone improved Hydra portfolio VBS (marginal niche specialist)")
        } else if parent_improved || eps_beats_parent {
            Some("stepping stone improved over direct parent under epsilon-lexicographic ordering")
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
            AcceptanceOutcome {
                decision: GateDecision::Accept {
                    reason: reason.to_owned(),
                    score,
                    is_new_best: false,
                },
                layers: AcceptanceLayers {
                    valid_measurement: true,
                    stepping_stone_admitted: true,
                    champion_promoted: false,
                    stepping_stone_reason: Some(reason.to_owned()),
                    promotion_reason: None,
                },
                hard_stop: false,
                diagnostics,
                soft_margins,
                total_violation_phi: total_phi,
                epsilon_t,
            }
        } else {
            let reject_reason = if let Some((ast_growth, ref_ast, cand_ast, rel_gain)) =
                bloat_detail
            {
                diagnostics.push(diag_ast_bloat(
                    ast_growth,
                    self.config.evaluator.max_ast_bloat_ratio,
                    ref_ast,
                    cand_ast,
                    rel_gain,
                ));
                format!(
                    "AST bloat guard rejected stepping stone: ast_tokens grew +{:.1}% ({:.0} -> {:.0}) with only {:+.2}% score delta (phi={total_phi:.4} > epsilon_t={epsilon_t:.4})",
                    ast_growth * 100.0,
                    ref_ast,
                    cand_ast,
                    rel_gain * 100.0
                )
            } else if paired_reg_blocked {
                diagnostics.push(diag_paired_confirmed_regression(
                    futility_stop_flag,
                    futility_e_val,
                    seq_e_val,
                    score,
                    prev_best,
                ));
                if futility_stop_flag {
                    format!(
                        "abba_futility_stop blocked stepping stone (score={score:.6}, futility_e={futility_e_val:.3})"
                    )
                } else {
                    format!(
                        "paired_confirmed_regression blocked stepping stone (score={score:.6}, futility_e={futility_e_val:.3}, seq_e={seq_e_val:.3})"
                    )
                }
            } else {
                diagnostics.push(diag_stepping_stone_miss(
                    score,
                    quality_floor,
                    parent_score,
                    effective_tier,
                    ratio,
                ));
                if !is_champion_eligible_tier(effective_tier) {
                    format!(
                        "champion promotion skipped on non-full tier ({}) and valid measurement ({score:.6}) did not qualify as stepping stone",
                        format!("{effective_tier:?}").to_ascii_lowercase()
                    )
                } else if suspect_block {
                    format!(
                        "champion promotion quarantined by {} unresolved suspect measurements and valid measurement ({score:.6}) did not qualify as stepping stone",
                        self.trust_state.suspect_candidates.len()
                    )
                } else if let Some(ref champ_reason) = champ_gate_reject_reason {
                    format!(
                        "{champ_reason}; valid measurement ({score:.6}) did not qualify as stepping stone"
                    )
                } else {
                    format!(
                        "valid measurement ({score:.6}) did not qualify as stepping stone or champion"
                    )
                }
            };
            program.acceptance = AcceptanceState::Rejected;
            AcceptanceOutcome {
                decision: GateDecision::Reject {
                    reason: reject_reason,
                    hard_stop: false,
                },
                layers: AcceptanceLayers {
                    valid_measurement: true,
                    stepping_stone_admitted: false,
                    champion_promoted: false,
                    stepping_stone_reason: None,
                    promotion_reason: None,
                },
                hard_stop: false,
                diagnostics,
                soft_margins,
                total_violation_phi: total_phi,
                epsilon_t,
            }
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
            self.online_fdr.reset_epoch();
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
            stepping_stone_progress,
            hard_stop_reason,
            cost,
            tokens_used,
            next_iter,
        } = ctx;
        if is_unevaluated_seed(program, report) {
            return;
        }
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

        if !program.migrant {
            self.progress.iteration = next_iter;
            self.progress.total_evaluations += 1;
            self.win.evals += 1;
        }
        self.progress.total_cost_usd += cost;
        self.win.cost_usd += cost;
        if valid_measurement && let Some(score) = report.primary_score.filter(|s| s.is_finite()) {
            self.win.reward_sum += score;
            if self.progress.best_observed_score.is_none_or(|b| score > b) {
                self.progress.best_observed_score = Some(score);
                self.progress.best_observed_candidate_id = Some(program.id);
            }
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

        if !eval_failed && !program.migrant {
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
                let beats_plateau = self
                    .hard_stops
                    .plateau_best
                    .is_none_or(|b| val - b > self.config.convergence_threshold);
                if champion_promoted && beats_plateau {
                    self.hard_stops.plateau_best = Some(val);
                    self.hard_stops.stagnation_steps = 0;
                } else if stepping_stone_progress {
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
        if !program.migrant {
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
}
