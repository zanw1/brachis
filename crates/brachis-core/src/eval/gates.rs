//! Statistical and integrity acceptance gates using `statrs 0.19`.

use std::collections::BTreeMap;

use crate::model::{
    EvalReport, EvalStatus, EvalTier, GateDecision, GlobalProgress, Program, SampleStats,
};
use crate::traits::AcceptanceGate;

pub use super::eprocess::{EProcessStep, InfoClockEProcess};
pub use super::nonparametric::{
    MannWhitneyResult, TukeyOutlierReport, WelchResult, classify_paired_diff_outliers,
    classify_tukey_outliers, mann_whitney_u, welch_ttest,
};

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

/// Runs paired sequential e-value, paired Yuen/t-test, or unpaired Welch + Mann-Whitney U;
/// falls back to [`HardScalarRatchet`] when replicate arrays are absent.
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

/// Returns `true` when an evaluation timed out mid-block and was only partially salvaged,
/// which strictly forbids Champion promotion to prevent right-censoring selection bias.
#[must_use]
pub fn is_timed_out_mid_block(report: &EvalReport) -> bool {
    if report.status == EvalStatus::TimedOut {
        return true;
    }
    if report
        .measurements
        .scalar_scores
        .get("timed_out_mid_block")
        .copied()
        .is_some_and(|v| v.is_finite() && v > 0.5)
    {
        return true;
    }
    report
        .evidence
        .raw_json
        .as_ref()
        .and_then(|v| v.get("timed_out_mid_block"))
        .is_some_and(|flag| flag.as_bool() == Some(true) || flag.as_f64().is_some_and(|n| n > 0.5))
}

fn extract_report_scalar(report: &EvalReport, key: &str) -> Option<f64> {
    report
        .measurements
        .scalar_scores
        .get(key)
        .copied()
        .or_else(|| {
            report
                .evidence
                .raw_json
                .as_ref()
                .and_then(|v| v.get(key))
                .and_then(serde_json::Value::as_f64)
        })
        .filter(|v| v.is_finite())
}

fn is_abba_optional_stopping(report: &EvalReport) -> bool {
    if extract_report_scalar(report, "abba_optional_stopping").is_some_and(|v| v > 0.5) {
        return true;
    }
    report
        .evidence
        .raw_json
        .as_ref()
        .and_then(|v| v.get("abba_optional_stopping"))
        .and_then(serde_json::Value::as_bool)
        == Some(true)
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
        if is_timed_out_mid_block(report) {
            return GateDecision::Reject {
                reason: "timed_out_mid_block: partial ABBA samples salvaged for diagnostics only; champion promotion forbidden".into(),
                hard_stop: false,
            };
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
        if is_timed_out_mid_block(report) {
            return Some(GateDecision::Reject {
                reason: "timed_out_mid_block: partial ABBA samples salvaged for diagnostics only; champion promotion forbidden".into(),
                hard_stop: false,
            });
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
        let pt_opt = crate::eval::paired_gates::paired_ttest_with_invocations(
            cand,
            base,
            self.alpha,
            self.one_sided,
            hib,
            verified_multi,
        );
        let wx_opt = crate::eval::paired_gates::wilcoxon_signed_rank(
            cand,
            base,
            self.alpha,
            self.one_sided,
            hib,
        );
        let mut diffs: Vec<f64> = cand
            .iter()
            .zip(base.iter())
            .map(|(c, b)| if hib { c - b } else { b - c })
            .collect();
        let outliers = classify_tukey_outliers(&diffs);
        let diag_outliers = outliers
            .diagnostic_tag()
            .map_or_else(String::new, |tag| format!(", {tag}"));
        let mean_diff = diffs.iter().sum::<f64>() / (diffs.len() as f64);
        diffs.sort_by(f64::total_cmp);
        let median_diff = if diffs.len() % 2 == 1 {
            diffs[diffs.len() / 2]
        } else {
            0.5 * (diffs[diffs.len() / 2 - 1] + diffs[diffs.len() / 2])
        };
        let hl_shift = super::sequential_cs::hodges_lehmann_shift(&diffs).unwrap_or(median_diff);
        let yuen_opt = if cand.len() >= 6 {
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
        let (score, score_hib) = report
            .primary_score
            .filter(|s| s.is_finite())
            .map_or((mean_diff, hib), |s| (s, self.fallback.higher_is_better));

        let diag_pt = pt_opt.as_ref().map_or_else(
            || "t=na".to_owned(),
            |pt| format!("t={:.3} p={:.4}", pt.t_stat, pt.p_value),
        );
        let diag_wx = wx_opt.as_ref().map_or_else(
            || "W+=na".to_owned(),
            |wx| format!("W+={:.1} p={:.4}", wx.w_plus, wx.p_value),
        );
        let diag_yuen = yuen_opt.as_ref().map_or_else(String::new, |y| {
            format!(", Yuen t={:.3} p={:.4}", y.t_stat, y.p_one_sided_gt)
        });

        // Single primary promotion gate (eliminating stacked 4-way fixed-sample vetoes):
        // 1. Sequential ABBA optional stopping -> anytime-valid sequential e-value only.
        // 2. Fixed-sample explicit pairs -> paired Yuen (n >= 6) or paired t-test (n < 6) with hl_shift > 0.
        if is_abba_optional_stopping(report)
            && let Some(seq_e) = extract_report_scalar(report, "sequential_e_value")
        {
            // Compare strictly against base 1/alpha here so Tier 3 `e-LOND` runs exactly once
            // afterward on positive-direction champion attempts (zero double-gating / ordering bug).
            let eff_thresh = 1.0 / self.alpha.clamp(1e-9, 1.0);
            let sig = seq_e >= eff_thresh && (hl_shift > 0.0 || mean_diff > 0.0);
            return Some(stat_decision(
                sig,
                score,
                progress,
                score_hib,
                format!(
                    "paired stat promote (sequential_e, {key}, n={}): e={seq_e:.3} >= {eff_thresh:.2} [diag: {diag_pt}, {diag_wx}{diag_yuen}, hl={hl_shift:.4}{diag_outliers}]",
                    cand.len()
                ),
                format!(
                    "paired stat reject (sequential_e, {key}, n={}): e={seq_e:.3} < {eff_thresh:.2} [diag: {diag_pt}, {diag_wx}{diag_yuen}, hl={hl_shift:.4}{diag_outliers}]",
                    cand.len()
                ),
            ));
        }

        let (primary_label, sig) = if cand.len() >= 6 {
            if let Some(y) = yuen_opt {
                let p = if self.one_sided {
                    y.p_one_sided_gt
                } else {
                    y.p_two_sided
                };
                (
                    "paired_yuen",
                    y.trimmed_mean_diff > 0.0 && p < self.alpha && hl_shift > 0.0,
                )
            } else {
                let pt_ok = pt_opt.as_ref().is_some_and(|pt| pt.significant);
                ("paired_t_fallback", pt_ok && hl_shift > 0.0)
            }
        } else {
            let pt = pt_opt.as_ref()?;
            ("paired_t", pt.significant && hl_shift > 0.0)
        };
        Some(stat_decision(
            sig,
            score,
            progress,
            score_hib,
            format!(
                "paired stat promote ({primary_label}, {key}, n={}): {diag_pt}, {diag_wx}{diag_yuen}, hl={hl_shift:.4}{diag_outliers}",
                cand.len()
            ),
            format!(
                "paired stat reject ({primary_label}, {key}, n={}): {diag_pt}, {diag_wx}{diag_yuen}, hl={hl_shift:.4}{diag_outliers} (alpha={:.4})",
                cand.len(),
                self.alpha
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
        if is_timed_out_mid_block(report) {
            return GateDecision::Reject {
                reason: "timed_out_mid_block: partial ABBA samples salvaged for diagnostics only; champion promotion forbidden".into(),
                hard_stop: false,
            };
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
