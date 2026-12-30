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
                let mut champ_decision = self.champion_gate.decide_with_champion_samples(
                    program,
                    report,
                    &progress_for_champ,
                    incumbent_stats,
                );
                let mut eproc_deferred = false;
                if let Some(ref mut eproc) = self.eprocess
                    && let Some(best) = progress_for_champ.best_score
                    && matches!(
                        champ_decision,
                        GateDecision::Accept {
                            is_new_best: true,
                            ..
                        }
                    )
                {
                    let deltas = extract_eprocess_deltas(report, incumbent_stats, score, best);
                    let mut step = None;
                    for delta in deltas {
                        step = Some(eproc.observe(delta));
                    }
                    let step = step.unwrap_or_else(|| eproc.observe(score - best));
                    report
                        .measurements
                        .scalar_scores
                        .insert("e_value".to_owned(), step.e_value);
                    if !step.rejected_null {
                        eproc_deferred = true;
                        champ_decision = GateDecision::Defer {
                            reason: format!(
                                "InfoClockEProcess e={:.3} below Ville threshold {:.1} at t={}",
                                step.e_value, step.threshold, step.t
                            ),
                            next_tier: EvalTier::Full,
                        };
                    }
                }
                if self.progress.baseline_score.is_none() {
                    self.progress.baseline_score = Some(score);
                    self.scheduler.set_baseline(score);
                    self.dream_engine.catalog_mut().set_baseline_score(score);
                }
                if eproc_deferred {
                    eproc_deferred_decision = Some(champ_decision);
                } else if let GateDecision::Accept {
                    reason,
                    score: acc_score,
                    is_new_best: true,
                } = champ_decision
                {
                    if let Some(ref mut eproc) = self.eprocess {
                        eproc.reset();
                    }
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

/// Extracts orientation-aligned paired improvement deltas for
/// [`InfoClockEProcess`](crate::eval::InfoClockEProcess).
///
/// Never mixes incompatible metric keys (e.g. subtracting scalar `combined_score` from raw
/// `net_cpu_us` microseconds) and flips sign for lower-is-better metrics when paired on the
/// same incumbent key.
fn extract_eprocess_deltas(
    report: &EvalReport,
    incumbent_stats: Option<&BTreeMap<String, SampleStats>>,
    score: f64,
    best: f64,
) -> Vec<f64> {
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
                if c_vals.len() >= 2 && b_vals.len() >= 2 {
                    let minimize = is_minimize_objective(key);
                    let inc_mean = b_vals.iter().sum::<f64>() / b_vals.len() as f64;
                    let scale = if minimize {
                        inc_mean.abs().max(1.0)
                    } else {
                        1.0
                    };
                    return c_vals
                        .iter()
                        .enumerate()
                        .map(|(i, &c)| {
                            let b = b_vals.get(i).copied().unwrap_or(inc_mean);
                            if minimize { (b - c) / scale } else { c - b }
                        })
                        .collect();
                }
            }
        }
    }

    for &key in PRIMARY_KEYS {
        if let Some(c_st) = report.measurements.sample_stats.get(key) {
            let c_vals = finite_vec(c_st);
            if c_vals.len() >= 2 {
                return c_vals.into_iter().map(|c| c - best).collect();
            }
        }
    }

    vec![score - best]
}
