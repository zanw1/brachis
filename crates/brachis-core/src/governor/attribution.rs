//! AHE 2-Bit falsifiable `ChangeManifest` attribution, `AccidentalNoiseWin` interception,
//! automatic ROI computation (`delta expected Final ms / USD`), and VoI stopping criteria.

use serde::{Deserialize, Serialize};

use crate::model::EvalReport;

/// Predicted direction of the declared target metric inside a [`ChangeManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictedDirection {
    /// Target metric (e.g. latency, `minflt`, `co_nlocals`) should strictly decrease.
    #[default]
    Decrease,
    /// Target metric (e.g. throughput, score, superinstruction count) should strictly increase.
    Increase,
}

/// Falsifiable pre-evaluation prediction contract (`AHE Change Manifest`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChangeManifest {
    /// Target phase, file, function, or instance cluster (e.g. `"phase:solve"`, `"dev:p1"`, `"cluster:slow"`).
    pub target_phase_or_cluster: String,
    /// Exact scalar/phase/instance metric key expected to move (e.g. `"solve_net_ms"`, `"combined_score"`).
    pub predicted_metric: String,
    /// Expected direction of change relative to incumbent/parent baseline.
    #[serde(default)]
    pub predicted_direction: PredictedDirection,
    /// Minimum relative improvement magnitude claimed (percent, e.g. `2.0` = 2%).
    #[serde(default)]
    pub min_expected_delta_pct: f64,
    /// Concise causal hypothesis explaining why this edit changes the declared metric.
    pub causal_mechanism: String,
}

impl ChangeManifest {
    /// Validates structural completeness before allowing evaluation dispatch.
    pub fn validate(&self) -> Result<(), String> {
        if self.target_phase_or_cluster.trim().is_empty() {
            return Err("change_manifest.target_phase_or_cluster must not be empty".to_owned());
        }
        if self.predicted_metric.trim().is_empty() {
            return Err("change_manifest.predicted_metric must not be empty".to_owned());
        }
        if self.causal_mechanism.trim().len() < 8 {
            return Err("change_manifest.causal_mechanism must be >= 8 chars".to_owned());
        }
        if !self.min_expected_delta_pct.is_finite() || self.min_expected_delta_pct < 0.0 {
            return Err("change_manifest.min_expected_delta_pct must be finite >= 0".to_owned());
        }
        Ok(())
    }
}

/// Outcome cell of the AHE 2-Bit `(score_improved, prediction_hit)` attribution matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttributionOutcome {
    /// `(score_up=true, prediction_hit=true)`: verified causal improvement eligible to promote.
    ConfirmedWin,
    /// `(score_up=true, prediction_hit=false)`: score rose while target metric didn't — block promotion & re-verify!
    AccidentalNoiseWin,
    /// `(score_up=false, prediction_hit=true)`: local target improved, global regressed (e.g. compile tax).
    TradeoffRegression,
    /// `(score_up=false, prediction_hit=false)`: hypothesis refuted; record negative signal.
    RefutedHypothesis,
    /// Prediction metric was absent from both reports (cannot verify 2nd bit without telemetry).
    UnobservablePrediction,
}

/// Result of verifying a [`ChangeManifest`] against baseline and candidate [`EvalReport`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttributionVerdict {
    pub outcome: AttributionOutcome,
    pub score_improved: bool,
    pub prediction_hit: Option<bool>,
    pub observed_metric: String,
    pub baseline_value: Option<f64>,
    pub candidate_value: Option<f64>,
    pub observed_delta_pct: Option<f64>,
    pub reason: String,
}

/// Extracts a named numeric observation from `report` across `phase_breakdown_ms`,
/// `per_instance_cost_ms`, `per_task_scores`, `scalar_scores`, or `primary_score`.
#[must_use]
pub fn extract_manifest_metric(report: &EvalReport, metric: &str) -> Option<f64> {
    let key = metric.trim();
    match key {
        "primary_score" => {
            return report.primary_score.filter(|v| v.is_finite()).or_else(|| {
                report
                    .measurements
                    .scalar_scores
                    .get(key)
                    .copied()
                    .filter(|v| v.is_finite())
            });
        }
        "combined_score" | "score" => {
            return report
                .measurements
                .scalar_scores
                .get(key)
                .copied()
                .filter(|v| v.is_finite())
                .or_else(|| report.primary_score.filter(|v| v.is_finite()));
        }
        "runtime_ms" => return report.measurements.runtime_ms.filter(|v| v.is_finite()),
        "compile_tax_ms" => return report.measurements.compile_tax_ms.filter(|v| v.is_finite()),
        _ => {}
    }
    let clean_phase = key.strip_prefix("phase:").unwrap_or(key);
    report
        .measurements
        .phase_breakdown_ms
        .get(clean_phase)
        .copied()
        .or_else(|| report.measurements.per_instance_cost_ms.get(key).copied())
        .or_else(|| report.measurements.per_task_scores.get(key).copied())
        .or_else(|| report.measurements.scalar_scores.get(key).copied())
        .filter(|v| v.is_finite())
}

/// Evaluates the AHE 2-Bit attribution matrix for a candidate against its baseline report.
#[must_use]
pub fn verify_change_manifest(
    manifest: &ChangeManifest,
    baseline: Option<&EvalReport>,
    candidate: &EvalReport,
    score_improved: bool,
) -> AttributionVerdict {
    let cand_val = extract_manifest_metric(candidate, &manifest.predicted_metric);
    let base_val = baseline.and_then(|b| extract_manifest_metric(b, &manifest.predicted_metric));

    let (Some(bv), Some(cv)) = (base_val, cand_val) else {
        let outcome = if baseline.is_none() {
            if score_improved {
                AttributionOutcome::ConfirmedWin
            } else {
                AttributionOutcome::RefutedHypothesis
            }
        } else {
            AttributionOutcome::UnobservablePrediction
        };
        return AttributionVerdict {
            outcome,
            score_improved,
            prediction_hit: None,
            observed_metric: manifest.predicted_metric.clone(),
            baseline_value: base_val,
            candidate_value: cand_val,
            observed_delta_pct: None,
            reason: if baseline.is_none() {
                "initial baseline evaluation (no prior baseline report)".to_owned()
            } else {
                format!(
                    "predicted metric '{}' missing from baseline or candidate telemetry",
                    manifest.predicted_metric
                )
            },
        };
    };

    let denom = bv.abs().max(1e-9);
    let signed_rel_pct = match manifest.predicted_direction {
        PredictedDirection::Decrease => ((bv - cv) / denom) * 100.0,
        PredictedDirection::Increase => ((cv - bv) / denom) * 100.0,
    };
    let req = manifest.min_expected_delta_pct.max(0.0);
    let hit = if req <= 1e-9 {
        signed_rel_pct > 0.0
    } else {
        signed_rel_pct + 1e-6 >= req
    };

    let outcome = match (score_improved, hit) {
        (true, true) => AttributionOutcome::ConfirmedWin,
        (true, false) => AttributionOutcome::AccidentalNoiseWin,
        (false, true) => AttributionOutcome::TradeoffRegression,
        (false, false) => AttributionOutcome::RefutedHypothesis,
    };
    let reason = format!(
        "{} ({}={bv:.4} -> {cv:.4}, oriented_delta={signed_rel_pct:+.2}%, required>={req:.2}%)",
        match outcome {
            AttributionOutcome::ConfirmedWin => "confirmed win: score and target prediction agree",
            AttributionOutcome::AccidentalNoiseWin => {
                "accidental noise win: global score rose but declared target metric missed prediction; blocking silent promotion"
            }
            AttributionOutcome::TradeoffRegression => {
                "tradeoff regression: target improved but global score regressed (check compile tax or side clusters)"
            }
            AttributionOutcome::RefutedHypothesis => {
                "refuted hypothesis: neither global score nor target prediction improved"
            }
            AttributionOutcome::UnobservablePrediction => "unobservable prediction",
        },
        manifest.predicted_metric
    );
    AttributionVerdict {
        outcome,
        score_improved,
        prediction_hit: Some(hit),
        observed_metric: manifest.predicted_metric.clone(),
        baseline_value: Some(bv),
        candidate_value: Some(cv),
        observed_delta_pct: Some(signed_rel_pct),
        reason,
    }
}

/// Computes ROI as expected Final milliseconds saved per USD spent (`None` when cost unknown/zero).
#[must_use]
pub fn compute_roi_ms_per_usd(expected_final_ms_saved: f64, cost_usd: Option<f64>) -> Option<f64> {
    let spend = cost_usd.filter(|c| c.is_finite() && *c > 0.0)?;
    if !expected_final_ms_saved.is_finite() {
        return None;
    }
    Some(expected_final_ms_saved / spend)
}

/// Inputs for Value-of-Information (VoI) stopping evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiStoppingInput {
    pub recent_best_rel_gain: f64,
    pub effective_eval_ratio: f64,
    pub valid_evals_since_champion: u64,
    pub patience: u64,
    pub gap_ratio_eta: Option<f64>,
    pub final_win_prob: Option<f64>,
    pub marginal_eval_cost_usd: f64,
    pub rival_submitted_earlier: bool,
}

/// Evaluates whether expected marginal gain justifies another evaluation vs stopping/locking.
#[must_use]
pub fn evaluate_voi_stop(input: VoiStoppingInput) -> (bool, String) {
    let stale = input.valid_evals_since_champion;
    let eff_patience = input.patience.max(6);

    // Never stop purely on stagnation if we know there is a large algorithmic gap (>1.35x)
    // and patience hasn't hit the hard cap; instead advise concept discovery pivot!
    if let Some(eta) = input.gap_ratio_eta
        && eta > 1.35
        && stale < eff_patience.saturating_mul(2)
    {
        return (
            false,
            format!(
                "gap_ratio_eta={eta:.2}x > 1.35x: algorithm gap remains open, pivot paradigm instead of declaring floor"
            ),
        );
    }

    // If rival submitted earlier and our estimated Final win probability is already >= 0.96, lock in!
    if let Some(wp) = input.final_win_prob
        && wp >= 0.96
        && stale >= 4
    {
        return (
            true,
            format!(
                "VoI stop: final_win_prob={:.1}% >= 96% and {stale} stale evals (marginal gain {:.3}%)",
                wp * 100.0,
                input.recent_best_rel_gain * 100.0
            ),
        );
    }

    // Scale-aware value decay: small recent gain + low effective ratio + late tie-break risk.
    let expected_rel_ev = input.recent_best_rel_gain.abs()
        * (0.5 / (1.0 + (stale as f64 / 4.0)))
        * input.effective_eval_ratio.clamp(0.1, 1.0);
    let cost_floor = if input.marginal_eval_cost_usd > 0.0 {
        (input.marginal_eval_cost_usd * 0.02).clamp(0.0005, 0.01)
    } else {
        0.001
    };
    let late_penalty = if input.rival_submitted_earlier {
        1.5
    } else {
        1.0
    };
    if stale >= eff_patience && expected_rel_ev * 1.0 < cost_floor * late_penalty {
        return (
            true,
            format!(
                "VoI stop: expected_rel_ev={:.4}% < cost_floor={:.4}% after {stale} stale evals",
                expected_rel_ev * 100.0,
                cost_floor * late_penalty * 100.0
            ),
        );
    }
    if stale >= eff_patience.saturating_mul(2) {
        return (
            true,
            format!("hard VoI saturation ceiling reached ({stale} stale valid evals)"),
        );
    }
    (
        false,
        format!(
            "continue: expected_rel_ev={:.4}%, stale={stale}/{eff_patience}",
            expected_rel_ev * 100.0
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{EvalStatus, EvalTier, MeasurementTensor};
    use uuid::Uuid;

    fn mk_report(primary: f64, solve_ms: f64) -> EvalReport {
        let mut measurements = MeasurementTensor::default();
        measurements
            .phase_breakdown_ms
            .insert("solve".to_owned(), solve_ms);
        EvalReport {
            candidate_id: crate::model::CandidateId::from_uuid(Uuid::now_v7()),
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(primary),
            measurements,
            evidence: crate::model::EvalEvidence::default(),
            integrity: crate::model::IntegrityChecks::default(),
            duration_ms: 0,
            evaluated_at: chrono::Utc::now(),
            error_message: None,
        }
    }

    #[test]
    fn flags_accidental_noise_win_when_target_missed() {
        let manifest = ChangeManifest {
            target_phase_or_cluster: "phase:solve".to_owned(),
            predicted_metric: "phase:solve".to_owned(),
            predicted_direction: PredictedDirection::Decrease,
            min_expected_delta_pct: 5.0,
            causal_mechanism: "replace full scan with bitboard shift".to_owned(),
        };
        let base = mk_report(-100.0, 80.0);
        let noisy_cand = mk_report(-92.0, 80.0);
        let v = verify_change_manifest(&manifest, Some(&base), &noisy_cand, true);
        assert_eq!(v.outcome, AttributionOutcome::AccidentalNoiseWin);
        assert_eq!(v.prediction_hit, Some(false));

        let real_cand = mk_report(-85.0, 65.0);
        let v2 = verify_change_manifest(&manifest, Some(&base), &real_cand, true);
        assert_eq!(v2.outcome, AttributionOutcome::ConfirmedWin);
        assert_eq!(v2.prediction_hit, Some(true));
    }

    #[test]
    fn voi_refuses_premature_floor_when_gap_is_large() {
        let (stop, reason) = evaluate_voi_stop(VoiStoppingInput {
            recent_best_rel_gain: 0.002,
            effective_eval_ratio: 0.9,
            valid_evals_since_champion: 25,
            patience: 24,
            gap_ratio_eta: Some(1.75),
            final_win_prob: Some(0.05),
            marginal_eval_cost_usd: 0.05,
            rival_submitted_earlier: true,
        });
        assert!(!stop);
        assert!(reason.contains("1.75"));
    }

    #[test]
    fn extract_manifest_metric_handles_score_aliases() {
        let mut rep = mk_report(42.5, 10.0);
        assert_eq!(extract_manifest_metric(&rep, "primary_score"), Some(42.5));
        assert_eq!(extract_manifest_metric(&rep, "combined_score"), Some(42.5));
        assert_eq!(extract_manifest_metric(&rep, "score"), Some(42.5));

        rep.measurements
            .scalar_scores
            .insert("combined_score".to_owned(), 99.0);
        rep.measurements
            .scalar_scores
            .insert("score".to_owned(), f64::NAN);
        assert_eq!(extract_manifest_metric(&rep, "combined_score"), Some(99.0));
        assert_eq!(extract_manifest_metric(&rep, "score"), Some(42.5));
        assert_eq!(extract_manifest_metric(&rep, "primary_score"), Some(42.5));
    }
}
