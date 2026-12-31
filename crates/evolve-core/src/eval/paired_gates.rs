//! Paired same-invocation statistical tests (`paired_ttest`, `wilcoxon_signed_rank`) and
//! orientation-aware regression guard metric enforcement for champion promotion.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

use crate::archive::pareto::orient_objective_score;

/// Summary returned by a paired two-sample Student's t-test over `d_i = c_i - b_i`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedTestResult {
    pub n: usize,
    pub mean_diff: f64,
    pub std_diff: f64,
    pub t_stat: f64,
    pub df: f64,
    pub p_value: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub significant: bool,
}

/// Summary returned by the Wilcoxon signed-rank test (exact DP for untied `n <= 16`,
/// tie-corrected normal approximation otherwise).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WilcoxonResult {
    pub n_nonzero: usize,
    pub w_plus: f64,
    pub w_minus: f64,
    pub z_score: f64,
    pub p_value: f64,
    pub exact: bool,
    pub significant: bool,
}

/// Runs a paired Student's t-test over same-invocation differences `d_i = c_i - b_i`.
///
/// Requires equal sample lengths `>= 2` with all finite observations. Cloned zero-variance
/// constant vectors are rejected (`None`) unless `verified_multi_invocation` confirms at least
/// `2 * n` distinct evaluator executions of a deterministic objective (`Section 7.4`, `E11`).
#[must_use]
pub fn paired_ttest(
    candidate: &[f64],
    baseline: &[f64],
    alpha: f64,
    one_sided: bool,
    higher_is_better: bool,
) -> Option<PairedTestResult> {
    paired_ttest_with_invocations(
        candidate,
        baseline,
        alpha,
        one_sided,
        higher_is_better,
        false,
    )
}

/// Variant of [`paired_ttest`] accepting bridge-verified multi-invocation proof for deterministic objectives.
#[must_use]
pub fn paired_ttest_with_invocations(
    candidate: &[f64],
    baseline: &[f64],
    alpha: f64,
    one_sided: bool,
    higher_is_better: bool,
    verified_multi_invocation: bool,
) -> Option<PairedTestResult> {
    let n = candidate.len();
    if n < 2 || baseline.len() != n || candidate.iter().chain(baseline).any(|x| !x.is_finite()) {
        return None;
    }
    let sign = if higher_is_better { 1.0 } else { -1.0 };
    let diffs: Vec<f64> = candidate
        .iter()
        .zip(baseline)
        .map(|(&c, &b)| sign * (c - b))
        .collect();
    let nf = n as f64;
    let mean_diff = diffs.iter().sum::<f64>() / nf;
    let var_diff = diffs.iter().map(|d| (d - mean_diff).powi(2)).sum::<f64>() / (nf - 1.0);
    let std_diff = var_diff.max(0.0).sqrt();
    let df = nf - 1.0;

    if std_diff <= 0.0 {
        let cand_const = candidate.windows(2).all(|w| (w[0] - w[1]).abs() == 0.0);
        let base_const = baseline.windows(2).all(|w| (w[0] - w[1]).abs() == 0.0);
        if cand_const && base_const && !verified_multi_invocation {
            // Cloned constant scalar arrays carry zero replicate variance (`Section 7.4`, `E11`).
            return None;
        }
        let (t_stat, p_value, significant) = if mean_diff.abs() <= 1e-15 {
            (0.0, 1.0, false)
        } else if mean_diff > 0.0 {
            (f64::INFINITY, 0.0, true)
        } else {
            (
                f64::NEG_INFINITY,
                if one_sided { 1.0 } else { 0.0 },
                !one_sided,
            )
        };
        return Some(PairedTestResult {
            n,
            mean_diff,
            std_diff: 0.0,
            t_stat,
            df,
            p_value,
            ci_low: mean_diff,
            ci_high: mean_diff,
            significant,
        });
    }

    let se = std_diff / nf.sqrt();
    let dist = StudentsT::new(0.0, 1.0, df).ok()?;
    let t_stat = mean_diff / se;
    let p_value = if one_sided {
        1.0 - dist.cdf(t_stat)
    } else {
        2.0 * (1.0 - dist.cdf(t_stat.abs()))
    }
    .clamp(0.0, 1.0);
    let t_crit = dist.inverse_cdf(0.975);
    Some(PairedTestResult {
        n,
        mean_diff,
        std_diff,
        t_stat,
        df,
        p_value,
        ci_low: mean_diff - t_crit * se,
        ci_high: mean_diff + t_crit * se,
        significant: p_value < alpha && (!one_sided || mean_diff > 0.0),
    })
}

/// Runs the Wilcoxon signed-rank test over same-invocation differences `d_i = c_i - b_i`.
///
/// Zero differences are discarded prior to ranking. Uses exact DP enumeration for untied
/// `n_nonzero <= 16` and tie-corrected normal approximation otherwise.
#[must_use]
pub fn wilcoxon_signed_rank(
    candidate: &[f64],
    baseline: &[f64],
    alpha: f64,
    one_sided: bool,
    higher_is_better: bool,
) -> Option<WilcoxonResult> {
    let n = candidate.len();
    if n < 2 || baseline.len() != n || candidate.iter().chain(baseline).any(|x| !x.is_finite()) {
        return None;
    }
    let sign = if higher_is_better { 1.0 } else { -1.0 };
    let mut ranked: Vec<(f64, bool)> = candidate
        .iter()
        .zip(baseline)
        .filter_map(|(&c, &b)| {
            let d = sign * (c - b);
            (d != 0.0).then_some((d.abs(), d > 0.0))
        })
        .collect();
    let m = ranked.len();
    if m == 0 {
        return Some(WilcoxonResult {
            n_nonzero: 0,
            w_plus: 0.0,
            w_minus: 0.0,
            z_score: 0.0,
            p_value: 1.0,
            exact: true,
            significant: false,
        });
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

    let (mut w_plus, mut w_minus, mut tie_term, mut has_ties, mut i) =
        (0.0, 0.0, 0.0, false, 0usize);
    while i < m {
        let mut j = i + 1;
        while j < m && ranked[j].0 == ranked[i].0 {
            j += 1;
        }
        let count = j - i;
        if count > 1 {
            has_ties = true;
            let t = count as f64;
            tie_term += t * t * t - t;
        }
        let avg_rank = (i + 1 + j) as f64 * 0.5;
        for &(_, positive) in &ranked[i..j] {
            if positive {
                w_plus += avg_rank;
            } else {
                w_minus += avg_rank;
            }
        }
        i = j;
    }

    let mf = m as f64;
    let mu = mf * (mf + 1.0) * 0.25;
    let var = (mf * (mf + 1.0) * (2.0 * mf + 1.0) / 24.0) - tie_term / 48.0;
    let z_score = if var > 0.0 {
        (w_plus - mu) / var.sqrt()
    } else {
        0.0
    };

    if !has_ties && m <= 16 {
        let counts = exact_signed_rank_counts(m);
        let total = counts.iter().sum::<f64>();
        let w_int = (w_plus.round() as usize).min(counts.len() - 1);
        let tail_hi: f64 = counts[w_int..].iter().sum();
        let tail_lo: f64 = counts[..=w_int].iter().sum();
        let p_value = if one_sided {
            tail_hi / total
        } else {
            (2.0 * tail_hi.min(tail_lo) / total).min(1.0)
        }
        .clamp(0.0, 1.0);
        return Some(WilcoxonResult {
            n_nonzero: m,
            w_plus,
            w_minus,
            z_score,
            p_value,
            exact: true,
            significant: p_value < alpha && (!one_sided || w_plus > mu),
        });
    }

    if var <= 0.0 {
        return Some(WilcoxonResult {
            n_nonzero: m,
            w_plus,
            w_minus,
            z_score: 0.0,
            p_value: 1.0,
            exact: false,
            significant: false,
        });
    }
    let normal = Normal::new(0.0, 1.0).ok()?;
    let p_value = if one_sided {
        1.0 - normal.cdf(z_score)
    } else {
        2.0 * (1.0 - normal.cdf(z_score.abs()))
    }
    .clamp(0.0, 1.0);
    Some(WilcoxonResult {
        n_nonzero: m,
        w_plus,
        w_minus,
        z_score,
        p_value,
        exact: false,
        significant: p_value < alpha && (!one_sided || z_score > 0.0),
    })
}

fn exact_signed_rank_counts(m: usize) -> Vec<f64> {
    let max_sum = m * (m + 1) / 2;
    let mut dp = vec![0.0f64; max_sum + 1];
    dp[0] = 1.0;
    for rank in 1..=m {
        for s in (rank..=max_sum).rev() {
            dp[s] += dp[s - rank];
        }
    }
    dp
}

/// Validates secondary guard metrics against incumbent scalar scores, orienting minimize
/// vs. maximize metrics automatically.
///
/// Each entry `(metric, max_regression_tol)` rejects promotion when the oriented candidate
/// score drops below `oriented_incumbent - oriented_incumbent.abs().max(1e-9) * tol`
/// (with `tol == 0.0` prohibiting any regression).
pub fn check_guard_metrics(
    candidate_scalars: &BTreeMap<String, f64>,
    incumbent_scalars: &BTreeMap<String, f64>,
    guard_metrics: &BTreeMap<String, f64>,
) -> Result<(), String> {
    for (metric, &tol) in guard_metrics {
        if !tol.is_finite() || tol < 0.0 {
            continue;
        }
        let Some(&cand_raw) = candidate_scalars.get(metric) else {
            return Err(format!(
                "missing required guard metric '{metric}' in candidate scalar_scores"
            ));
        };
        let Some(&inc_raw) = incumbent_scalars.get(metric) else {
            return Err(format!(
                "missing guard metric '{metric}' on comparison baseline"
            ));
        };
        if !cand_raw.is_finite() || !inc_raw.is_finite() {
            return Err(format!(
                "guard metric '{metric}' is non-finite (candidate={cand_raw}, incumbent={inc_raw})"
            ));
        }
        let cand_o = orient_objective_score(metric, cand_raw);
        let inc_o = orient_objective_score(metric, inc_raw);
        let floor = if tol == 0.0 {
            inc_o
        } else {
            inc_o - inc_o.abs().max(1e-9) * tol
        };
        if cand_o < floor - 1e-12 {
            return Err(format!(
                "guard metric '{metric}' regressed: candidate={cand_raw:.6} vs incumbent={inc_raw:.6} (max_regression_tol={tol:.4})"
            ));
        }
    }
    Ok(())
}

/// Validates that all contract `required_metrics` are present and finite (`Section 7.2`, `E10`).
pub fn check_required_metrics(
    candidate_scalars: &BTreeMap<String, f64>,
    required_metrics: &[String],
) -> Result<(), String> {
    for metric in required_metrics {
        let name = metric.trim();
        if name.is_empty() {
            continue;
        }
        match candidate_scalars.get(name) {
            None => {
                return Err(format!(
                    "missing required contract metric '{name}' in evaluation report"
                ));
            }
            Some(val) if !val.is_finite() => {
                return Err(format!(
                    "required contract metric '{name}' has non-finite value {val}"
                ));
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// Structured 3-way statistical comparison outcome (`Section 7.5`, `E11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairedComparisonClass {
    /// Statistically verified improvement over baseline.
    RealImprovement,
    /// Insufficient or invalid paired evidence (never reported as equivalent/TIE).
    InsufficientEvidence,
    /// Statistically verified or directional regression against baseline.
    ClearRegression,
}

impl PairedComparisonClass {
    /// Canonical snake_case outcome tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RealImprovement => "real_improvement",
            Self::InsufficientEvidence => "insufficient_evidence",
            Self::ClearRegression => "clear_regression",
        }
    }
}

/// Validates paired sample integrity: round alignment, minimum sample count, finite values,
/// and non-cloned variance (`Section 7.3–7.5`, `E11`, `E12`).
pub fn verify_paired_sample_integrity(
    candidate: &[f64],
    baseline: &[f64],
    candidate_rounds: Option<&[String]>,
    baseline_rounds: Option<&[String]>,
    min_samples: usize,
) -> Result<(), String> {
    verify_paired_sample_integrity_with_invocations(
        candidate,
        baseline,
        candidate_rounds,
        baseline_rounds,
        min_samples,
        None,
    )
}

/// Validates paired sample integrity, incorporating optional recorded `evaluator_invocations`
/// to distinguish genuinely repeated deterministic objective calls (`>= 2 * n`) from cloned single scalars (`Section 7.4`).
pub fn verify_paired_sample_integrity_with_invocations(
    candidate: &[f64],
    baseline: &[f64],
    candidate_rounds: Option<&[String]>,
    baseline_rounds: Option<&[String]>,
    min_samples: usize,
    evaluator_invocations: Option<usize>,
) -> Result<(), String> {
    let eff_min = min_samples.max(2);
    if candidate.len() != baseline.len() {
        return Err(format!(
            "invalid_pairing: sample length mismatch (candidate={}, baseline={})",
            candidate.len(),
            baseline.len()
        ));
    }
    if candidate.len() < eff_min {
        return Err(format!(
            "insufficient_evidence: paired sample count {} is below minimum required {eff_min}",
            candidate.len()
        ));
    }
    if candidate.iter().chain(baseline).any(|v| !v.is_finite()) {
        return Err("invalid_pairing: non-finite values in paired samples".to_owned());
    }
    match (candidate_rounds, baseline_rounds) {
        (Some(cr), Some(br)) => {
            if cr.len() != candidate.len() || br.len() != baseline.len() {
                return Err(format!(
                    "invalid_pairing: round_ids length ({}, {}) does not match sample count {}",
                    cr.len(),
                    br.len(),
                    candidate.len()
                ));
            }
            if cr != br {
                return Err(format!(
                    "invalid_pairing: misaligned paired round order (candidate={cr:?} vs baseline={br:?})"
                ));
            }
        }
        (Some(_), None) | (None, Some(_)) => {
            return Err(
                "invalid_pairing: round_ids provided for only one side of paired comparison"
                    .to_owned(),
            );
        }
        (None, None) => {}
    }

    let verified_multi = evaluator_invocations.is_some_and(|inv| inv >= 2 * candidate.len());
    let cand_const = candidate.windows(2).all(|w| (w[0] - w[1]).abs() == 0.0);
    let base_const = baseline.windows(2).all(|w| (w[0] - w[1]).abs() == 0.0);
    if cand_const && base_const && !verified_multi {
        return Err(
            "insufficient_evidence: degenerate constant/cloned paired samples with zero variance"
                .to_owned(),
        );
    }
    Ok(())
}
