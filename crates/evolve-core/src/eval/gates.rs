//! Statistical and integrity acceptance gates using `statrs 0.19`.
use crate::model::{
    EvalReport, EvalStatus, EvalTier, GateDecision, GlobalProgress, Program, SampleStats,
};
use crate::traits::AcceptanceGate;
use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal, StudentsT};
use std::collections::BTreeMap;

/// Summary returned by two-sample Welch's t-test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WelchResult {
    pub mean_candidate: f64,
    pub mean_baseline: f64,
    pub diff: f64,
    pub t_stat: f64,
    pub df: f64,
    pub p_value: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub significant: bool,
}
/// Summary returned by Mann-Whitney U test (tie-corrected normal approx or exact small-n).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MannWhitneyResult {
    pub u_stat: f64,
    pub z_score: f64,
    pub p_value: f64,
    pub exact: bool,
    pub significant: bool,
}
/// Summary returned by the Robbins normal-mixture information-clock e-process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EProcessStep {
    pub t: usize,
    pub sum_z: f64,
    pub info_clock: f64,
    pub boundary_stat: f64,
    pub e_value: f64,
    pub threshold: f64,
    pub rejected_null: bool,
}

/// Runs Welch's two-sample t-test with Welch-Satterthwaite degrees of freedom and 95% CI.
pub fn welch_ttest(
    candidate: &[f64],
    baseline: &[f64],
    alpha: f64,
    one_sided: bool,
    higher_is_better: bool,
) -> Option<WelchResult> {
    if candidate.len() < 2
        || baseline.len() < 2
        || candidate.iter().chain(baseline).any(|x| !x.is_finite())
    {
        return None;
    }
    let (n1, n2) = (candidate.len() as f64, baseline.len() as f64);
    let (m1, m2) = (
        candidate.iter().sum::<f64>() / n1,
        baseline.iter().sum::<f64>() / n2,
    );
    let (se1, se2) = (
        candidate.iter().map(|x| (x - m1).powi(2)).sum::<f64>() / ((n1 - 1.0) * n1),
        baseline.iter().map(|x| (x - m2).powi(2)).sum::<f64>() / ((n2 - 1.0) * n2),
    );
    let (diff, se_sum) = (if higher_is_better { m1 - m2 } else { m2 - m1 }, se1 + se2);
    if se_sum <= 0.0 {
        let sig = if one_sided { diff > 0.0 } else { diff != 0.0 };
        let t_stat = if diff > 0.0 {
            f64::INFINITY
        } else if diff < 0.0 {
            f64::NEG_INFINITY
        } else {
            0.0
        };
        return Some(WelchResult {
            mean_candidate: m1,
            mean_baseline: m2,
            diff,
            t_stat,
            df: n1 + n2 - 2.0,
            p_value: if sig { 0.0 } else { 1.0 },
            ci_low: diff,
            ci_high: diff,
            significant: sig,
        });
    }
    let df = (se_sum * se_sum)
        / ((se1 * se1) / (n1 - 1.0) + (se2 * se2) / (n2 - 1.0)).max(f64::MIN_POSITIVE);
    let (se, dist) = (se_sum.sqrt(), StudentsT::new(0.0, 1.0, df).ok()?);
    let t_stat = diff / se;
    let p_value = if one_sided {
        1.0 - dist.cdf(t_stat)
    } else {
        2.0 * (1.0 - dist.cdf(t_stat.abs()))
    }
    .clamp(0.0, 1.0);
    let t_crit = dist.inverse_cdf(0.975);
    Some(WelchResult {
        mean_candidate: m1,
        mean_baseline: m2,
        diff,
        t_stat,
        df,
        p_value,
        ci_low: diff - t_crit * se,
        ci_high: diff + t_crit * se,
        significant: p_value < alpha && (!one_sided || diff > 0.0),
    })
}

/// Runs the Mann-Whitney U test (exact DP for untied `n1 + n2 <= 16`, tie-corrected normal otherwise).
pub fn mann_whitney_u(
    candidate: &[f64],
    baseline: &[f64],
    alpha: f64,
    one_sided: bool,
    higher_is_better: bool,
) -> Option<MannWhitneyResult> {
    let (n1, n2) = (candidate.len(), baseline.len());
    if n1 == 0 || n2 == 0 || candidate.iter().chain(baseline).any(|x| !x.is_finite()) {
        return None;
    }
    let sign = if higher_is_better { 1.0 } else { -1.0 };
    let mut tagged: Vec<(f64, bool)> = candidate
        .iter()
        .map(|&x| (sign * x, true))
        .chain(baseline.iter().map(|&y| (sign * y, false)))
        .collect();
    tagged.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (total_n, mut rank_sum_a, mut tie_term, mut has_ties, mut i) =
        (n1 + n2, 0.0, 0.0, false, 0usize);
    while i < total_n {
        let mut j = i + 1;
        while j < total_n && tagged[j].0 == tagged[i].0 {
            j += 1;
        }
        let count = j - i;
        if count > 1 {
            has_ties = true;
            let t = count as f64;
            tie_term += t * t * t - t;
        }
        for item in &tagged[i..j] {
            if item.1 {
                rank_sum_a += (i + 1 + j) as f64 * 0.5;
            }
        }
        i = j;
    }
    let (u1, mu, nf) = (
        rank_sum_a - (n1 * (n1 + 1)) as f64 * 0.5,
        (n1 * n2) as f64 * 0.5,
        total_n as f64,
    );
    let var_u = if total_n > 1 {
        ((n1 * n2) as f64 / 12.0) * (nf + 1.0 - tie_term / (nf * (nf - 1.0)))
    } else {
        0.0
    };
    if !has_ties && total_n <= 16 {
        let (u_int, counts) = (u1.round() as usize, exact_u_counts(n1, n2));
        let (total_ways, tail_hi) = (
            counts.iter().sum::<f64>(),
            counts[u_int..=(n1 * n2)].iter().sum::<f64>(),
        );
        let p_value = if one_sided {
            tail_hi / total_ways
        } else {
            2.0 * tail_hi.min(counts[..=u_int].iter().sum::<f64>()) / total_ways
        }
        .clamp(0.0, 1.0);
        return Some(MannWhitneyResult {
            u_stat: u1,
            z_score: if var_u > 0.0 {
                (u1 - mu) / var_u.sqrt()
            } else {
                0.0
            },
            p_value,
            exact: true,
            significant: p_value < alpha && (!one_sided || u1 > mu),
        });
    }
    if var_u <= 0.0 {
        return Some(MannWhitneyResult {
            u_stat: u1,
            z_score: 0.0,
            p_value: 1.0,
            exact: false,
            significant: false,
        });
    }
    let z_score = (u1 - mu) / var_u.sqrt();
    let normal = Normal::new(0.0, 1.0).ok()?;
    let p_value = if one_sided {
        1.0 - normal.cdf(z_score)
    } else {
        2.0 * (1.0 - normal.cdf(z_score.abs()))
    }
    .clamp(0.0, 1.0);
    Some(MannWhitneyResult {
        u_stat: u1,
        z_score,
        p_value,
        exact: false,
        significant: p_value < alpha && (!one_sided || z_score > 0.0),
    })
}

fn exact_u_counts(n1: usize, n2: usize) -> Vec<f64> {
    let max_u = n1 * n2;
    let mut dp = vec![vec![0.0f64; max_u + 1]; n1 + 1];
    dp[0][0] = 1.0;
    for total in 1..=(n1 + n2) {
        for k in (1..=n1.min(total)).rev() {
            for u in (total - k)..=max_u {
                dp[k][u] += dp[k - 1][u - (total - k)];
            }
        }
    }
    dp[n1].clone()
}

fn is_new_best(progress: &GlobalProgress, score: f64, hib: bool) -> bool {
    progress
        .best_score
        .is_none_or(|b| if hib { score > b } else { score < b })
}
fn check_preconditions(ratchet: &HardScalarRatchet, report: &EvalReport) -> Option<GateDecision> {
    if report.status != EvalStatus::Passed {
        return Some(GateDecision::Reject {
            reason: format!("evaluation status is {:?}", report.status),
            hard_stop: false,
        });
    }
    if ratchet.require_integrity {
        let ic = &report.integrity;
        if !ic.syntax_ok || !ic.blocks_preserved || !ic.scope_ok || !ic.no_forbidden_edits {
            return Some(GateDecision::Reject {
                reason: "integrity check failed".into(),
                hard_stop: false,
            });
        }
        if ic.deterministic_check == Some(false) {
            return Some(GateDecision::Reject {
                reason: "determinism double-run check failed".into(),
                hard_stop: false,
            });
        }
    }
    None
}
fn stat_decision(
    sig: bool,
    score: f64,
    progress: &GlobalProgress,
    hib: bool,
    accept_msg: String,
    reject_msg: String,
) -> GateDecision {
    if sig {
        GateDecision::Accept {
            reason: accept_msg,
            score,
            is_new_best: is_new_best(progress, score, hib),
        }
    } else {
        GateDecision::Reject {
            reason: reject_msg,
            hard_stop: false,
        }
    }
}

/// Hard scalar ratchet accepting strictly improved finite scores with intact integrity checks.
#[derive(Debug, Clone)]
pub struct HardScalarRatchet {
    pub higher_is_better: bool,
    pub min_improvement: f64,
    pub require_integrity: bool,
    pub compare_against_best: bool,
}
impl Default for HardScalarRatchet {
    fn default() -> Self {
        Self {
            higher_is_better: true,
            min_improvement: 0.0,
            require_integrity: true,
            compare_against_best: true,
        }
    }
}
impl AcceptanceGate for HardScalarRatchet {
    fn decide(
        &self,
        _program: &Program,
        report: &EvalReport,
        progress: &GlobalProgress,
    ) -> GateDecision {
        if let Some(rej) = check_preconditions(self, report) {
            return rej;
        }
        let Some(score) = report.primary_score.filter(|s| s.is_finite()) else {
            return GateDecision::Reject {
                reason: "missing or non-finite primary_score".into(),
                hard_stop: false,
            };
        };
        let Some(ref_score) = (if self.compare_against_best {
            progress.best_score.or(progress.baseline_score)
        } else {
            progress.baseline_score
        }) else {
            return GateDecision::Accept {
                reason: "initial baseline accepted".into(),
                score,
                is_new_best: true,
            };
        };
        let delta = if self.higher_is_better {
            score - ref_score
        } else {
            ref_score - score
        };
        stat_decision(
            delta > self.min_improvement,
            score,
            progress,
            self.higher_is_better,
            format!("ratchet improved by {delta:.6}"),
            format!(
                "delta {delta:.6} did not beat min_improvement {:.6}",
                self.min_improvement
            ),
        )
    }
}

/// Fixed-sample Welch's t-test acceptance gate reading sample arrays from `report.measurements.sample_stats`.
#[derive(Debug, Clone)]
pub struct FixedSampleWelch {
    pub metric_key: String,
    pub alpha: f64,
    pub one_sided: bool,
    pub higher_is_better: bool,
    pub baseline_samples: Vec<f64>,
}
impl FixedSampleWelch {
    /// Creates a new Welch gate comparing `metric_key` samples against `baseline_samples`.
    pub fn new(
        metric_key: impl Into<String>,
        baseline_samples: Vec<f64>,
        alpha: f64,
        one_sided: bool,
        higher_is_better: bool,
    ) -> Self {
        Self {
            metric_key: metric_key.into(),
            alpha,
            one_sided,
            higher_is_better,
            baseline_samples,
        }
    }
    /// Evaluates candidate samples directly against the stored baseline.
    pub fn test(&self, candidate_samples: &[f64]) -> Option<WelchResult> {
        welch_ttest(
            candidate_samples,
            &self.baseline_samples,
            self.alpha,
            self.one_sided,
            self.higher_is_better,
        )
    }
}
impl AcceptanceGate for FixedSampleWelch {
    fn decide(
        &self,
        _program: &Program,
        report: &EvalReport,
        progress: &GlobalProgress,
    ) -> GateDecision {
        let Some(stats) = report.measurements.sample_stats.get(&self.metric_key) else {
            return GateDecision::Reject {
                reason: format!("missing sample_stats for {:?}", self.metric_key),
                hard_stop: false,
            };
        };
        let Some(r) = self.test(&stats.samples) else {
            return GateDecision::Reject {
                reason: "insufficient samples for Welch t-test".into(),
                hard_stop: false,
            };
        };
        stat_decision(
            r.significant,
            report.primary_score.unwrap_or(r.mean_candidate),
            progress,
            self.higher_is_better,
            format!(
                "Welch t={:.3}, df={:.1}, p={:.4}, 95%CI=[{:.4},{:.4}]",
                r.t_stat, r.df, r.p_value, r.ci_low, r.ci_high
            ),
            format!(
                "Welch not significant: t={:.3}, p={:.4} >= {:.4}",
                r.t_stat, r.p_value, self.alpha
            ),
        )
    }
}

/// Non-parametric Mann-Whitney U acceptance gate.
#[derive(Debug, Clone)]
pub struct MannWhitneyUGate {
    pub metric_key: String,
    pub alpha: f64,
    pub one_sided: bool,
    pub higher_is_better: bool,
    pub baseline_samples: Vec<f64>,
}
impl MannWhitneyUGate {
    /// Creates a new Mann-Whitney U gate comparing `metric_key` samples against `baseline_samples`.
    pub fn new(
        metric_key: impl Into<String>,
        baseline_samples: Vec<f64>,
        alpha: f64,
        one_sided: bool,
        higher_is_better: bool,
    ) -> Self {
        Self {
            metric_key: metric_key.into(),
            alpha,
            one_sided,
            higher_is_better,
            baseline_samples,
        }
    }
    /// Evaluates candidate samples directly against the stored baseline.
    pub fn test(&self, candidate_samples: &[f64]) -> Option<MannWhitneyResult> {
        mann_whitney_u(
            candidate_samples,
            &self.baseline_samples,
            self.alpha,
            self.one_sided,
            self.higher_is_better,
        )
    }
}
impl AcceptanceGate for MannWhitneyUGate {
    fn decide(
        &self,
        _program: &Program,
        report: &EvalReport,
        progress: &GlobalProgress,
    ) -> GateDecision {
        let Some(stats) = report.measurements.sample_stats.get(&self.metric_key) else {
            return GateDecision::Reject {
                reason: format!("missing sample_stats for {:?}", self.metric_key),
                hard_stop: false,
            };
        };
        let Some(r) = self.test(&stats.samples) else {
            return GateDecision::Reject {
                reason: "insufficient samples for Mann-Whitney U test".into(),
                hard_stop: false,
            };
        };
        stat_decision(
            r.significant,
            report.primary_score.unwrap_or(stats.median),
            progress,
            self.higher_is_better,
            format!(
                "Mann-Whitney U={:.1}, z={:.3}, p={:.4} (exact={})",
                r.u_stat, r.z_score, r.p_value, r.exact
            ),
            format!(
                "Mann-Whitney U not significant: U={:.1}, p={:.4} >= {:.4}",
                r.u_stat, r.p_value, self.alpha
            ),
        )
    }
}

/// Runs Welch's t-test and Mann-Whitney U on paired replicate samples; falls back to [`HardScalarRatchet`].
#[derive(Debug, Clone)]
pub struct StatisticalPromoteGate {
    pub alpha: f64,
    pub one_sided: bool,
    pub higher_is_better: bool,
    pub min_paired_samples: usize,
    pub fallback: HardScalarRatchet,
}
impl Default for StatisticalPromoteGate {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            one_sided: true,
            higher_is_better: true,
            min_paired_samples: 2,
            fallback: HardScalarRatchet::default(),
        }
    }
}
/// Outcome of Layer 1 (`ValidMeasurement`) orthogonal acceptance validation.
#[derive(Debug, Clone, PartialEq)]
pub enum MeasurementValidity {
    /// Evaluation succeeded with intact integrity checks and a finite primary score.
    Valid { score: f64 },
    /// Evaluation failed execution, integrity, or anti-cheat checks.
    Invalid { reason: String, hard_stop: bool },
}

/// Evaluates Layer 1 (`ValidMeasurement`): status, integrity, finite score, and null-model ablation.
#[must_use]
pub fn evaluate_measurement_validity(
    report: &EvalReport,
    require_integrity: bool,
    null_ablation_max_delta: Option<f64>,
) -> MeasurementValidity {
    if report.status != EvalStatus::Passed {
        return MeasurementValidity::Invalid {
            reason: format!("evaluation status is {:?}", report.status),
            hard_stop: false,
        };
    }
    if require_integrity {
        let ic = &report.integrity;
        if !ic.syntax_ok || !ic.blocks_preserved || !ic.scope_ok || !ic.no_forbidden_edits {
            return MeasurementValidity::Invalid {
                reason: "integrity check failed".to_owned(),
                hard_stop: false,
            };
        }
        if ic.deterministic_check == Some(false) {
            return MeasurementValidity::Invalid {
                reason: "determinism double-run check failed".to_owned(),
                hard_stop: false,
            };
        }
    }
    if let Some(max_delta) = null_ablation_max_delta
        && let Some(d) = report.integrity.null_model_delta
        && (!d.is_finite() || d > max_delta)
    {
        return MeasurementValidity::Invalid {
            reason: format!(
                "null-model ablation delta {d:.4} exceeded max {max_delta:.4} (possible reward leak)"
            ),
            hard_stop: true,
        };
    }
    let Some(score) = report.primary_score.filter(|s| s.is_finite()) else {
        return MeasurementValidity::Invalid {
            reason: "missing or non-finite primary_score".to_owned(),
            hard_stop: false,
        };
    };
    MeasurementValidity::Valid { score }
}

/// Returns `true` for evaluation tiers eligible to promote a candidate to global champion.
#[must_use]
pub const fn is_champion_eligible_tier(tier: EvalTier) -> bool {
    matches!(tier, EvalTier::Full | EvalTier::Holdout | EvalTier::Final)
}

impl StatisticalPromoteGate {
    /// Creates a statistical promotion gate wrapping a [`HardScalarRatchet`] fallback.
    #[must_use]
    pub fn new(
        alpha: f64,
        one_sided: bool,
        higher_is_better: bool,
        fallback: HardScalarRatchet,
    ) -> Self {
        Self {
            alpha,
            one_sided,
            higher_is_better,
            min_paired_samples: 2,
            fallback,
        }
    }

    /// Sets the minimum paired sample count required before paired tests may promote.
    #[must_use]
    pub fn with_min_paired_samples(mut self, min_paired_samples: usize) -> Self {
        self.min_paired_samples = min_paired_samples.max(2);
        self
    }

    /// Evaluates Layer 3 (`ChampionPromote`), automatically pairing candidate replicate samples
    /// with the incumbent champion's stored `sample_stats` when available.
    #[must_use]
    pub fn decide_with_champion_samples(
        &self,
        program: &Program,
        report: &EvalReport,
        progress: &GlobalProgress,
        champion_stats: Option<&BTreeMap<String, SampleStats>>,
    ) -> GateDecision {
        if let Some(rej) = check_preconditions(&self.fallback, report) {
            return rej;
        }
        if let Some(paired_err) = inspect_explicit_paired_violation(report, self.min_paired_samples)
        {
            return GateDecision::Reject {
                reason: paired_err,
                hard_stop: false,
            };
        }
        if let Some((key, cand, base, hib)) =
            extract_paired_samples_with_champion(report, champion_stats, self.higher_is_better)
        {
            if let Some(dec) = self.try_paired_decision(&key, &cand, &base, hib, report, progress) {
                return dec;
            }
            let n_total = cand.len() + base.len();
            let welch =
                FixedSampleWelch::new(key.clone(), base.clone(), self.alpha, self.one_sided, hib);
            let mw = MannWhitneyUGate::new(key, base, self.alpha, self.one_sided, hib);
            if let (Some(w), Some(m)) = (welch.test(&cand), mw.test(&cand)) {
                let (score, score_hib) = report
                    .primary_score
                    .filter(|s| s.is_finite())
                    .map_or((w.mean_candidate, hib), |s| {
                        (s, self.fallback.higher_is_better)
                    });
                return stat_decision(
                    if n_total >= 8 {
                        w.significant && m.significant
                    } else {
                        w.significant
                    },
                    score,
                    progress,
                    score_hib,
                    format!(
                        "stat promote (unpaired_fallback): Welch t={:.3} p={:.4}, MW U={:.1} p={:.4}",
                        w.t_stat, w.p_value, m.u_stat, m.p_value
                    ),
                    format!(
                        "stat reject (unpaired_fallback): Welch p={:.4}, MW p={:.4} (alpha={:.4})",
                        w.p_value, m.p_value, self.alpha
                    ),
                );
            }
        }
        self.fallback.decide(program, report, progress)
    }

    fn try_paired_decision(
        &self,
        key: &str,
        cand: &[f64],
        base: &[f64],
        hib: bool,
        report: &EvalReport,
        progress: &GlobalProgress,
    ) -> Option<GateDecision> {
        let min_pairs = self.min_paired_samples.max(2);
        if !has_explicit_paired_samples(report)
            || cand.len() != base.len()
            || cand.len() < min_pairs
        {
            return None;
        }
        let (cand_rounds, base_rounds) = extract_paired_round_ids(report);
        let invocations = extract_evaluator_invocations(report);
        if let Err(err) = crate::eval::paired_gates::verify_paired_sample_integrity_with_invocations(
            cand,
            base,
            cand_rounds.as_deref(),
            base_rounds.as_deref(),
            min_pairs,
            invocations,
        ) {
            return Some(GateDecision::Reject {
                reason: err,
                hard_stop: false,
            });
        }
        let verified_multi = invocations.is_some_and(|inv| inv >= 2 * cand.len());
        let pt = crate::eval::paired_gates::paired_ttest_with_invocations(
            cand,
            base,
            self.alpha,
            self.one_sided,
            hib,
            verified_multi,
        )?;
        let wx = crate::eval::paired_gates::wilcoxon_signed_rank(
            cand,
            base,
            self.alpha,
            self.one_sided,
            hib,
        )?;
        let (score, score_hib) = report
            .primary_score
            .filter(|s| s.is_finite())
            .map_or((pt.mean_diff, hib), |s| (s, self.fallback.higher_is_better));
        let mut diffs: Vec<f64> = cand
            .iter()
            .zip(base.iter())
            .map(|(c, b)| if hib { c - b } else { b - c })
            .collect();
        diffs.sort_by(f64::total_cmp);
        let median_diff = if diffs.len() % 2 == 1 {
            diffs[diffs.len() / 2]
        } else {
            0.5 * (diffs[diffs.len() / 2 - 1] + diffs[diffs.len() / 2])
        };
        let yuen_note = if cand.len() >= 6 {
            let (yc, yb): (Vec<f64>, Vec<f64>) = if hib {
                (cand.to_vec(), base.to_vec())
            } else {
                (
                    cand.iter().map(|v| -v).collect(),
                    base.iter().map(|v| -v).collect(),
                )
            };
            super::sequential_cs::yuen_paired_trimmed_ttest(&yc, &yb, 0.10, self.alpha)
        } else {
            None
        };
        let yuen_ok =
            yuen_note.is_none_or(|y| y.p_one_sided_gt < self.alpha && y.trimmed_mean_diff > 0.0);
        let hl_shift = super::sequential_cs::hodges_lehmann_shift(&diffs).unwrap_or(median_diff);
        let sig = if cand.len() >= 6 {
            pt.significant && wx.significant && yuen_ok && hl_shift > 0.0
        } else {
            pt.significant && median_diff > 0.0
        };
        let yuen_suffix = yuen_note.map_or_else(String::new, |y| {
            format!(", Yuen t={:.3} p={:.4}", y.t_stat, y.p_one_sided_gt)
        });
        Some(stat_decision(
            sig,
            score,
            progress,
            score_hib,
            format!(
                "paired stat promote ({key}, n={}): t={:.3} p={:.4}, W+={:.1} p={:.4}{yuen_suffix}, hl={:.4}",
                pt.n, pt.t_stat, pt.p_value, wx.w_plus, wx.p_value, hl_shift
            ),
            format!(
                "paired stat reject ({key}, n={}): t={:.3} p={:.4}, W+={:.1} p={:.4}{yuen_suffix}, hl={:.4} (alpha={:.4})",
                pt.n, pt.t_stat, pt.p_value, wx.w_plus, wx.p_value, hl_shift, self.alpha
            ),
        ))
    }
}

fn extract_paired_round_ids(report: &EvalReport) -> (Option<Vec<String>>, Option<Vec<String>>) {
    let parse_str_vec = |v: &serde_json::Value| -> Option<Vec<String>> {
        let arr = v.as_array()?;
        let out: Vec<String> = arr
            .iter()
            .filter_map(|x| x.as_str().map(str::to_owned))
            .collect();
        (out.len() == arr.len() && !out.is_empty()).then_some(out)
    };
    let lookup = |key: &str| -> Option<Vec<String>> {
        report
            .evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get(key))
            .and_then(parse_str_vec)
            .or_else(|| {
                report
                    .measurements
                    .artifacts
                    .get(key)
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
                    .and_then(|v| parse_str_vec(&v))
            })
    };
    (
        lookup("paired_round_ids"),
        lookup("paired_baseline_round_ids"),
    )
}

fn extract_evaluator_invocations(report: &EvalReport) -> Option<usize> {
    report
        .evidence
        .raw_json
        .as_ref()
        .and_then(|v| v.get("evaluator_invocations"))
        .and_then(serde_json::Value::as_u64)
        .map(|n| n as usize)
}

fn has_explicit_paired_samples(report: &EvalReport) -> bool {
    let ss = &report.measurements.sample_stats;
    report.measurements.paired_baseline_samples.len() >= 2
        || ss.contains_key("combined_score_baseline")
        || ss.contains_key("primary_score_baseline")
        || ss.contains_key("score_baseline")
        || ss.contains_key("baseline")
        || ss.contains_key("baseline_net_cpu_us")
        || ss.contains_key("net_cpu_us_baseline")
        || ss.contains_key("baseline_cpu_us")
        || ss.contains_key("cpu_us_baseline")
        || ss.contains_key("baseline_runtime_ms")
        || ss.contains_key("runtime_ms_baseline")
}

/// Verified paired-sample bundle `(key, cand, base, higher_is_better, verified_multi)` for online FDR.
pub(crate) type PairedFdrSamples = (String, Vec<f64>, Vec<f64>, bool, bool);

/// Extracts integrity-verified explicit paired samples `(key, cand, base, higher_is_better, verified_multi)`
/// for unconditional Layer-3 `e-LOND` online FDR and symmetric ABBA checks.
#[must_use]
pub(crate) fn extract_paired_samples_for_fdr(
    report: &EvalReport,
    _champion_stats: Option<&BTreeMap<String, SampleStats>>,
    higher_is_better: bool,
) -> Option<PairedFdrSamples> {
    if !has_explicit_paired_samples(report) {
        return None;
    }
    let (key, cand, base, dir) = extract_paired_samples(report, higher_is_better)?;
    if cand.len() != base.len() || cand.len() < 2 {
        return None;
    }
    let (cand_rounds, base_rounds) = extract_paired_round_ids(report);
    let invocations = extract_evaluator_invocations(report);
    if crate::eval::paired_gates::verify_paired_sample_integrity_with_invocations(
        &cand,
        &base,
        cand_rounds.as_deref(),
        base_rounds.as_deref(),
        2,
        invocations,
    )
    .is_err()
    {
        return None;
    }
    let hib = if crate::archive::pareto::is_minimize_objective(&key) {
        false
    } else {
        dir
    };
    let verified_multi = invocations.is_some_and(|inv| inv >= 2 * cand.len());
    Some((key, cand, base, hib, verified_multi))
}

/// Computes the predictable 3-branch symmetric ABBA block-mixture sequential e-value over paired
/// `(cand, base)` slices matching `PYTHON_BRIDGE_SCRIPT`.
///
/// Returns `None` when fewer than 2 samples are present or the slice lengths do not match.
#[must_use]
pub(crate) fn compute_abba_block_mixture_e_value(
    cand: &[f64],
    base: &[f64],
    higher_is_better: bool,
    alpha_stop: f64,
) -> Option<f64> {
    if cand.len() < 2 || cand.len() != base.len() {
        return None;
    }
    let mut monitor = crate::eval::EValuatorMonitor::new(crate::eval::EValuatorConfig {
        alpha_stop,
        bet_lambda: 0.6,
        min_steps: 2,
        scale: 1.0,
    });
    for idx in (0..cand.len() / 2).map(|b| b * 2) {
        monitor.observe_symmetric_abba_block_mixture(
            cand[idx],
            base[idx],
            cand[idx + 1],
            base[idx + 1],
            higher_is_better,
        );
    }
    Some(monitor.current_e_value_improve())
}

fn inspect_explicit_paired_violation(
    report: &EvalReport,
    min_paired_samples: usize,
) -> Option<String> {
    let min_pairs = min_paired_samples.max(2);
    let explicit_base_stat = [
        "baseline",
        "combined_score_baseline",
        "primary_score_baseline",
        "score_baseline",
        "baseline_net_cpu_us",
        "net_cpu_us_baseline",
        "baseline_cpu_us",
        "cpu_us_baseline",
        "baseline_runtime_ms",
        "runtime_ms_baseline",
    ]
    .into_iter()
    .find_map(|k| {
        report
            .measurements
            .sample_stats
            .get(k)
            .map(|s| s.samples.clone())
    });
    let has_explicit_paired_cand = report
        .measurements
        .sample_stats
        .contains_key("paired_candidate_samples");
    let base_vec = if !report.measurements.paired_baseline_samples.is_empty() {
        Some(report.measurements.paired_baseline_samples.clone())
    } else {
        explicit_base_stat
    };
    let (cand_rounds, base_rounds) = extract_paired_round_ids(report);
    if base_vec.is_none()
        && !has_explicit_paired_cand
        && cand_rounds.is_none()
        && base_rounds.is_none()
    {
        return None;
    }
    let cand_opt = [
        "paired_candidate_samples",
        "candidate",
        "combined_score",
        "primary_score",
        "score",
        "samples",
        "net_cpu_us",
        "cpu_us",
        "runtime_ms",
    ]
    .into_iter()
    .find_map(|k| {
        report
            .measurements
            .sample_stats
            .get(k)
            .map(|s| s.samples.clone())
    });

    if let Some(ref base) = base_vec {
        let cand = cand_opt.unwrap_or_default();
        let invocations = extract_evaluator_invocations(report);
        if let Err(err) = crate::eval::paired_gates::verify_paired_sample_integrity_with_invocations(
            &cand,
            base,
            cand_rounds.as_deref(),
            base_rounds.as_deref(),
            min_pairs,
            invocations,
        ) {
            return Some(err);
        }
    } else if has_explicit_paired_cand {
        let cand_len = cand_opt.as_ref().map_or(0, Vec::len);
        if cand_len < min_pairs {
            return Some(format!(
                "insufficient_evidence: paired sample count {cand_len} is below minimum required {min_pairs}"
            ));
        }
    } else if let (Some(cr), Some(br)) = (cand_rounds, base_rounds)
        && cr != br
    {
        return Some(format!(
            "invalid_pairing: misaligned paired round order (candidate={cr:?} vs baseline={br:?})"
        ));
    }
    None
}

fn extract_paired_samples_with_champion(
    report: &EvalReport,
    champion_stats: Option<&BTreeMap<String, SampleStats>>,
    hib: bool,
) -> Option<(String, Vec<f64>, Vec<f64>, bool)> {
    if let Some(paired) = extract_paired_samples(report, hib) {
        return Some(paired);
    }
    let champ = champion_stats?;
    let ss = &report.measurements.sample_stats;
    for (key, dir) in [
        ("combined_score", hib),
        ("primary_score", hib),
        ("score", hib),
        ("samples", hib),
        ("dev_passes", hib),
        ("net_cpu_us", false),
        ("candidate", hib),
    ] {
        if let (Some(c), Some(b)) = (finite_samples(ss.get(key)), finite_samples(champ.get(key))) {
            return Some((key.to_owned(), c, b, dir));
        }
    }
    None
}
fn finite_samples(stats: Option<&SampleStats>) -> Option<Vec<f64>> {
    let s = &stats?.samples;
    (s.len() >= 2 && s.iter().all(|v| v.is_finite())).then(|| s.clone())
}
fn json_samples(val: Option<&serde_json::Value>, key: &str) -> Option<Vec<f64>> {
    let arr = val?.get(key)?.as_array()?;
    let out: Vec<f64> = arr
        .iter()
        .filter_map(|v| v.as_f64().filter(|x| x.is_finite()))
        .collect();
    (out.len() >= 2 && out.len() == arr.len()).then_some(out)
}
fn extract_paired_samples(
    report: &EvalReport,
    hib: bool,
) -> Option<(String, Vec<f64>, Vec<f64>, bool)> {
    let ss = &report.measurements.sample_stats;
    for (ck, bk, dir) in [
        ("combined_score", "combined_score_baseline", hib),
        ("candidate", "baseline", hib),
        ("primary_score", "primary_score_baseline", hib),
        ("score", "score_baseline", hib),
        ("net_cpu_us", "baseline_net_cpu_us", false),
        ("net_cpu_us", "net_cpu_us_baseline", false),
        ("cpu_us", "baseline_cpu_us", false),
        ("cpu_us", "cpu_us_baseline", false),
        ("runtime_ms", "baseline_runtime_ms", false),
        ("runtime_ms", "runtime_ms_baseline", false),
    ] {
        if let (Some(c), Some(b)) = (finite_samples(ss.get(ck)), finite_samples(ss.get(bk))) {
            return Some((ck.into(), c, b, dir));
        }
    }
    let explicit_paired = &report.measurements.paired_baseline_samples;
    if explicit_paired.len() >= 2 && explicit_paired.iter().all(|v| v.is_finite()) {
        for (ck, dir) in [
            ("paired_candidate_samples", hib),
            ("combined_score", hib),
            ("primary_score", hib),
            ("score", hib),
            ("net_cpu_us", false),
            ("cpu_us", false),
            ("runtime_ms", false),
            ("samples", hib),
        ] {
            if let Some(c) = finite_samples(ss.get(ck))
                && c.len() == explicit_paired.len()
            {
                return Some((ck.into(), c, explicit_paired.clone(), dir));
            }
        }
        if let Some(c) = json_samples(report.evidence.raw_json.as_ref(), "samples")
            && c.len() == explicit_paired.len()
        {
            return Some(("samples".into(), c, explicit_paired.clone(), hib));
        }
    }
    let base = finite_samples(ss.get("baseline_samples"))
        .or_else(|| json_samples(report.evidence.raw_json.as_ref(), "baseline_samples"))?;
    for (ck, dir) in [
        ("combined_score", hib),
        ("primary_score", hib),
        ("score", hib),
        ("net_cpu_us", false),
        ("samples", hib),
    ] {
        if let Some(c) = finite_samples(ss.get(ck)) {
            return Some((ck.into(), c, base, dir));
        }
    }
    Some((
        "samples".into(),
        json_samples(report.evidence.raw_json.as_ref(), "samples")?,
        base,
        hib,
    ))
}
impl AcceptanceGate for StatisticalPromoteGate {
    fn decide(
        &self,
        program: &Program,
        report: &EvalReport,
        progress: &GlobalProgress,
    ) -> GateDecision {
        if let Some(rej) = check_preconditions(&self.fallback, report) {
            return rej;
        }
        let Some((key, cand, base, hib)) = extract_paired_samples(report, self.higher_is_better)
        else {
            return self.fallback.decide(program, report, progress);
        };
        if let Some(dec) = self.try_paired_decision(&key, &cand, &base, hib, report, progress) {
            return dec;
        }
        let n_total = cand.len() + base.len();
        let (welch, mw) = (
            FixedSampleWelch::new(key.clone(), base.clone(), self.alpha, self.one_sided, hib),
            MannWhitneyUGate::new(key, base, self.alpha, self.one_sided, hib),
        );
        let (Some(w), Some(m)) = (welch.test(&cand), mw.test(&cand)) else {
            return self.fallback.decide(program, report, progress);
        };
        // Exact Mann-Whitney U cannot drop strictly below 0.05 for n1+n2 <= 6; require both when n_total >= 8.
        let (score, score_hib) = report
            .primary_score
            .filter(|s| s.is_finite())
            .map_or((w.mean_candidate, hib), |s| {
                (s, self.fallback.higher_is_better)
            });
        stat_decision(
            if n_total >= 8 {
                w.significant && m.significant
            } else {
                w.significant
            },
            score,
            progress,
            score_hib,
            format!(
                "stat promote: Welch t={:.3} p={:.4}, MW U={:.1} p={:.4}",
                w.t_stat, w.p_value, m.u_stat, m.p_value
            ),
            format!(
                "stat reject: Welch p={:.4}, MW p={:.4} (alpha={:.4})",
                w.p_value, m.p_value, self.alpha
            ),
        )
    }
}

/// One active Robbins mixture arm started at a candidate epoch boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct EpochArm {
    weight: f64,
    t: usize,
    sum_z: f64,
}

const MAX_ACTIVE_EPOCH_ARMS: usize = 32;

/// Anytime-valid Robbins normal-mixture e-process tracked on the information clock.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InfoClockEProcess {
    m: f64,
    alpha: f64,
    sigma: f64,
    one_sided: bool,
    t: usize,
    sum_z: f64,
    max_e_value: f64,
    #[serde(default)]
    epoch_index: u64,
    #[serde(default)]
    spent_weight: f64,
    #[serde(default)]
    epochs: Vec<EpochArm>,
}
impl InfoClockEProcess {
    /// Initializes a new e-process with prior information `m`, level `alpha`, and noise scale `sigma`.
    #[must_use]
    pub fn new(m: f64, alpha: f64, sigma: f64, one_sided: bool) -> Self {
        Self {
            m: m.max(1e-6),
            alpha: alpha.clamp(1e-9, 0.5),
            sigma: sigma.max(1e-12),
            one_sided,
            t: 0,
            sum_z: 0.0,
            max_e_value: 1.0,
            epoch_index: 0,
            spent_weight: 0.0,
            epochs: Vec::new(),
        }
    }
    /// Returns prior mixture information parameter `m`.
    #[must_use]
    pub const fn prior_info(&self) -> f64 {
        self.m
    }
    /// Returns the significance level `alpha`.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }
    /// Returns the noise scale `sigma`.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }
    /// Returns `true` when this e-process tests a one-sided positive alternative.
    #[must_use]
    pub const fn is_one_sided(&self) -> bool {
        self.one_sided
    }
    /// Returns the number of sequential observations processed so far.
    #[must_use]
    pub const fn steps(&self) -> usize {
        self.t
    }
    /// Returns the running standardized sum `sum_z`.
    #[must_use]
    pub const fn sum_z(&self) -> f64 {
        self.sum_z
    }
    /// Returns the running maximum e-value observed so far.
    #[must_use]
    pub const fn max_e_value(&self) -> f64 {
        self.max_e_value
    }
    /// Returns the Ville rejection threshold `1 / alpha`.
    #[must_use]
    pub fn threshold(&self) -> f64 {
        1.0 / self.alpha
    }
    /// Returns persisted `(t, sum_z, max_e_value)` state for lossless checkpointing across run reopen.
    #[must_use]
    pub fn state(&self) -> (u64, f64, f64) {
        (self.t as u64, self.sum_z, self.max_e_value)
    }
    /// Restores persisted `(t, sum_z, max_e_value)` state across run reopen.
    pub fn restore_state(&mut self, t: u64, sum_z: f64, e_value: f64) {
        self.t = t as usize;
        self.sum_z = if sum_z.is_finite() { sum_z } else { 0.0 };
        self.max_e_value = if e_value.is_finite() {
            e_value.max(1.0)
        } else {
            1.0
        };
        self.epoch_index = 0;
        self.spent_weight = 0.0;
        self.epochs.clear();
    }
    /// Exports bit-exact e-process state including candidate-epoch mixture arms.
    #[must_use]
    pub fn export_json(&self) -> serde_json::Value {
        let epochs: Vec<serde_json::Value> = self
            .epochs
            .iter()
            .map(|arm| {
                serde_json::json!({
                    "weight_bits": arm.weight.to_bits(),
                    "t": arm.t as u64,
                    "sum_z_bits": arm.sum_z.to_bits(),
                })
            })
            .collect();
        serde_json::json!({
            "t": self.t as u64,
            "sum_z": self.sum_z,
            "sum_z_bits": self.sum_z.to_bits(),
            "e_value": self.max_e_value,
            "e_value_bits": self.max_e_value.to_bits(),
            "epoch_index": self.epoch_index,
            "spent_weight_bits": self.spent_weight.to_bits(),
            "epochs": epochs,
        })
    }
    /// Restores bit-exact e-process state, falling back cleanly for legacy snapshots without `epochs`.
    pub fn restore_json(&mut self, st: &serde_json::Value) {
        let t = st.get("t").and_then(serde_json::Value::as_u64).unwrap_or(0);
        let sum_z = st
            .get("sum_z_bits")
            .and_then(serde_json::Value::as_u64)
            .map(f64::from_bits)
            .or_else(|| st.get("sum_z").and_then(serde_json::Value::as_f64))
            .unwrap_or(0.0);
        let ev = st
            .get("e_value_bits")
            .and_then(serde_json::Value::as_u64)
            .map(f64::from_bits)
            .or_else(|| st.get("e_value").and_then(serde_json::Value::as_f64))
            .unwrap_or(1.0);
        self.restore_state(t, sum_z, ev);
        let Some(epoch_arr) = st.get("epochs").and_then(serde_json::Value::as_array) else {
            return;
        };
        let mut parsed = Vec::with_capacity(epoch_arr.len());
        for item in epoch_arr {
            let weight = item
                .get("weight_bits")
                .and_then(serde_json::Value::as_u64)
                .map(f64::from_bits)
                .filter(|v| v.is_finite() && *v >= 0.0);
            let arm_t = item.get("t").and_then(serde_json::Value::as_u64);
            let arm_sum_z = item
                .get("sum_z_bits")
                .and_then(serde_json::Value::as_u64)
                .map(f64::from_bits)
                .filter(|v| v.is_finite());
            if let (Some(weight), Some(arm_t), Some(arm_sum_z)) = (weight, arm_t, arm_sum_z) {
                parsed.push(EpochArm {
                    weight,
                    t: arm_t as usize,
                    sum_z: arm_sum_z,
                });
            }
        }
        let spent_weight = st
            .get("spent_weight_bits")
            .and_then(serde_json::Value::as_u64)
            .map(f64::from_bits)
            .filter(|v| v.is_finite())
            .unwrap_or_else(|| parsed.iter().map(|a| a.weight).sum())
            .clamp(0.0, 1.0);
        self.epoch_index = st
            .get("epoch_index")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(parsed.len() as u64);
        self.spent_weight = spent_weight;
        self.epochs = parsed;
    }
    /// Resets sequential state for a fresh hypothesis test.
    pub fn reset(&mut self) {
        self.t = 0;
        self.sum_z = 0.0;
        self.max_e_value = 1.0;
        self.epoch_index = 0;
        self.spent_weight = 0.0;
        self.epochs.clear();
    }
    /// Opens a fresh Robbins mixture arm with a telescoping convergent weight (`sum w_K <= 1.0`).
    ///
    /// At creation the new arm has value `1.0`, so wealth has zero jump across candidate epochs.
    /// When more than 32 arms exist, the weakest non-primary arm is dropped without refunding its
    /// weight to cash reserve, preserving supermartingale validity while bounding state size.
    pub fn begin_candidate_epoch(&mut self) {
        self.epoch_index = self.epoch_index.saturating_add(1);
        let k = self.epoch_index;
        let raw_w = if k == 1 {
            0.75
        } else {
            let prev = (k - 1) as f64;
            let curr = k as f64;
            0.25 * (prev.powf(-0.25) - curr.powf(-0.25))
        };
        let remaining = (1.0 - self.spent_weight).max(0.0);
        let w = raw_w.clamp(0.0, remaining);
        self.spent_weight += w;
        if self.epochs.len() >= MAX_ACTIVE_EPOCH_ARMS
            && let Some((drop_idx, _)) = self.epochs.iter().enumerate().skip(1).min_by(|a, b| {
                let va = a.1.weight * self.robbins_e_value(a.1.t, a.1.sum_z);
                let vb = b.1.weight * self.robbins_e_value(b.1.t, b.1.sum_z);
                va.total_cmp(&vb)
            })
        {
            self.epochs.remove(drop_idx);
        }
        self.epochs.push(EpochArm {
            weight: w,
            t: 0,
            sum_z: 0.0,
        });
    }
    fn robbins_e_value(&self, t: usize, sum_z: f64) -> f64 {
        if t == 0 {
            return 1.0;
        }
        let denom = self.m + t as f64;
        let log_base = 0.5 * (self.m / denom).ln() + (sum_z * sum_z) / (2.0 * denom);
        if self.one_sided {
            let phi = Normal::new(0.0, 1.0)
                .expect("valid standard normal")
                .cdf(sum_z / denom.sqrt());
            if phi <= 0.0 {
                0.0
            } else {
                (2.0_f64.ln() + log_base + phi.ln()).min(700.0).exp()
            }
        } else {
            log_base.min(700.0).exp()
        }
    }
    /// Updates the sequential e-process with one new observation delta.
    pub fn observe(&mut self, delta: f64) -> EProcessStep {
        let z = if delta.is_finite() {
            delta / self.sigma
        } else {
            0.0
        };
        self.t += 1;
        self.sum_z += z;
        let (tf, denom) = (self.t as f64, self.m + self.t as f64);
        let e_val = if self.epochs.is_empty() {
            self.robbins_e_value(self.t, self.sum_z)
        } else {
            for arm in &mut self.epochs {
                arm.t += 1;
                arm.sum_z += z;
            }
            let cash_reserve = (1.0 - self.spent_weight).max(0.0);
            let active: f64 = self
                .epochs
                .iter()
                .map(|arm| arm.weight * self.robbins_e_value(arm.t, arm.sum_z))
                .sum();
            (cash_reserve + active).min(700.0_f64.exp())
        };
        self.max_e_value = self.max_e_value.max(e_val);
        let threshold = self.threshold();
        EProcessStep {
            t: self.t,
            sum_z: self.sum_z,
            info_clock: (tf * self.m) / denom,
            boundary_stat: (self.sum_z * self.m) / denom,
            e_value: e_val,
            threshold,
            rejected_null: e_val >= threshold,
        }
    }
    /// Feeds a full sequence of paired deltas and returns the final step.
    pub fn test_sequence(&mut self, deltas: &[f64]) -> EProcessStep {
        self.reset();
        let mut last = EProcessStep {
            t: 0,
            sum_z: 0.0,
            info_clock: 0.0,
            boundary_stat: 0.0,
            e_value: 1.0,
            threshold: self.threshold(),
            rejected_null: false,
        };
        for &d in deltas {
            last = self.observe(d);
        }
        last
    }
}

/// Anti-cheating gate rejecting gains when a null-model ablation retains suspiciously high score.
#[derive(Debug, Clone)]
pub struct NullModelAblationGate {
    pub max_null_delta: f64,
    pub hard_stop_on_violation: bool,
}
impl Default for NullModelAblationGate {
    fn default() -> Self {
        Self {
            max_null_delta: 0.05,
            hard_stop_on_violation: true,
        }
    }
}
impl AcceptanceGate for NullModelAblationGate {
    fn decide(
        &self,
        _program: &Program,
        report: &EvalReport,
        progress: &GlobalProgress,
    ) -> GateDecision {
        match report.integrity.null_model_delta {
            Some(d) if !d.is_finite() || d > self.max_null_delta => GateDecision::Reject {
                reason: format!(
                    "null-model ablation delta {d:.4} exceeded max {:.4} (possible reward leak)",
                    self.max_null_delta
                ),
                hard_stop: self.hard_stop_on_violation,
            },
            Some(_) => GateDecision::Accept {
                reason: "null-model ablation passed".into(),
                score: report.primary_score.unwrap_or(0.0),
                is_new_best: report
                    .primary_score
                    .is_some_and(|s| is_new_best(progress, s, true)),
            },
            None => GateDecision::Accept {
                reason: "ablation_unverified (missing null_model_delta)".into(),
                score: report.primary_score.unwrap_or(0.0),
                is_new_best: report
                    .primary_score
                    .is_some_and(|s| is_new_best(progress, s, true)),
            },
        }
    }
}

/// Composes multiple [`AcceptanceGate`] instances with strict conjunction semantics.
pub struct CompositeGate {
    gates: Vec<Box<dyn AcceptanceGate>>,
}
impl CompositeGate {
    /// Creates an empty composite gate.
    pub fn new() -> Self {
        Self { gates: Vec::new() }
    }
    /// Appends a gate to the evaluation chain.
    pub fn push<G: AcceptanceGate + 'static>(mut self, gate: G) -> Self {
        self.gates.push(Box::new(gate));
        self
    }
    /// Appends a boxed gate to the evaluation chain.
    pub fn push_boxed(mut self, gate: Box<dyn AcceptanceGate>) -> Self {
        self.gates.push(gate);
        self
    }
}
impl Default for CompositeGate {
    fn default() -> Self {
        Self::new()
    }
}
impl AcceptanceGate for CompositeGate {
    fn decide(
        &self,
        program: &Program,
        report: &EvalReport,
        progress: &GlobalProgress,
    ) -> GateDecision {
        let mut first_accept = None;
        for gate in &self.gates {
            match gate.decide(program, report, progress) {
                a @ GateDecision::Accept { .. } => {
                    if first_accept.is_none() {
                        first_accept = Some(a);
                    }
                }
                other => return other,
            }
        }
        first_accept.unwrap_or(GateDecision::Accept {
            reason: "no gates configured".into(),
            score: report.primary_score.unwrap_or(0.0),
            is_new_best: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::InfoClockEProcess;

    #[test]
    fn info_clock_eprocess_does_not_leak_sticky_max_e_value() {
        let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
        let threshold = ep.threshold();
        // Drive e_value slightly above threshold (20.0).
        let mut crossed = None;
        for _ in 0..8 {
            let step = ep.observe(2.6);
            if step.rejected_null {
                crossed = Some(step);
                break;
            }
        }
        let hi = crossed.expect("strong positive observations must reject null");
        assert!(hi.e_value >= threshold);
        assert!(ep.max_e_value() >= threshold);

        // Subsequent weak observations dilute current e_value below threshold; must NOT inherit max_e_value.
        let mut weak_zero = None;
        for _ in 0..50 {
            let step = ep.observe(0.0);
            if step.e_value < threshold {
                weak_zero = Some(step);
                break;
            }
        }
        let weak_zero =
            weak_zero.expect("zero observations must eventually dilute below threshold");
        assert!(
            !weak_zero.rejected_null,
            "sticky max_e_value leaked rejected_null=true after delta=0.0: {weak_zero:?}"
        );
        assert!(ep.max_e_value() >= threshold);

        // Repeat with negative delta = -0.5 on a fresh e-process.
        let mut ep_neg = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
        let mut crossed_neg = false;
        for _ in 0..8 {
            if ep_neg.observe(2.6).rejected_null {
                crossed_neg = true;
                break;
            }
        }
        assert!(crossed_neg);
        let mut weak_neg = None;
        for _ in 0..20 {
            let step = ep_neg.observe(-0.5);
            if step.e_value < threshold {
                weak_neg = Some(step);
                break;
            }
        }
        let weak_neg = weak_neg.expect("negative observations must dilute below threshold");
        assert!(
            !weak_neg.rejected_null,
            "sticky max_e_value leaked rejected_null=true after delta=-0.5: {weak_neg:?}"
        );
    }
}
