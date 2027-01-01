//! Two-sample Welch t-test, exact/asymptotic Mann-Whitney U test, and Criterion-style
//! Tukey `1.5x / 3x IQR` outlier classification over paired difference samples.

use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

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

/// Criterion-style Tukey `1.5x / 3x IQR` outlier classification over numeric samples or paired diffs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TukeyOutlierReport {
    /// Number of finite samples inspected.
    pub sample_count: usize,
    /// First quartile (25th percentile).
    pub q1: f64,
    /// Third quartile (75th percentile).
    pub q3: f64,
    /// Interquartile range (`q3 - q1`).
    pub iqr: f64,
    /// Lower mild fence (`q1 - 1.5 * iqr`).
    pub low_mild_fence: f64,
    /// Upper mild fence (`q3 + 1.5 * iqr`).
    pub high_mild_fence: f64,
    /// Lower severe fence (`q1 - 3.0 * iqr`).
    pub low_severe_fence: f64,
    /// Upper severe fence (`q3 + 3.0 * iqr`).
    pub high_severe_fence: f64,
    /// Total mild outliers (`1.5x..=3x IQR`, excluding severe outliers).
    pub mild_outlier_count: usize,
    /// Total severe outliers (`> 3x IQR` outside `[q1 - 3*iqr, q3 + 3*iqr]`).
    pub severe_outlier_count: usize,
    /// Low mild outliers (`low_severe_fence <= x < low_mild_fence`).
    pub low_mild_count: usize,
    /// High mild outliers (`high_mild_fence < x <= high_severe_fence`).
    pub high_mild_count: usize,
    /// Low severe outliers (`x < low_severe_fence`).
    pub low_severe_count: usize,
    /// High severe outliers (`x > high_severe_fence`).
    pub high_severe_count: usize,
}

impl TukeyOutlierReport {
    /// Formats a concise diagnostic tag when mild or severe outliers were observed.
    #[must_use]
    pub fn diagnostic_tag(&self) -> Option<String> {
        if self.severe_outlier_count > 0 && self.mild_outlier_count > 0 {
            Some(format!(
                "severe_outlier_count={}, mild_outlier_count={}",
                self.severe_outlier_count, self.mild_outlier_count
            ))
        } else if self.severe_outlier_count > 0 {
            Some(format!(
                "severe_outlier_count={}",
                self.severe_outlier_count
            ))
        } else if self.mild_outlier_count > 0 {
            Some(format!("mild_outlier_count={}", self.mild_outlier_count))
        } else {
            None
        }
    }
}

/// Computes Criterion-style Tukey `1.5x / 3x IQR` fences and outlier counts over finite `samples`.
///
/// Requires at least 4 finite observations to compute meaningful quartiles; smaller slices return
/// zero outlier counts with `q1 = q3 = median` (or `0.0` if empty).
#[must_use]
pub fn classify_tukey_outliers(samples: &[f64]) -> TukeyOutlierReport {
    let mut sorted: Vec<f64> = samples.iter().copied().filter(|x| x.is_finite()).collect();
    let n = sorted.len();
    if n == 0 {
        return TukeyOutlierReport {
            sample_count: 0,
            q1: 0.0,
            q3: 0.0,
            iqr: 0.0,
            low_mild_fence: 0.0,
            high_mild_fence: 0.0,
            low_severe_fence: 0.0,
            high_severe_fence: 0.0,
            mild_outlier_count: 0,
            severe_outlier_count: 0,
            low_mild_count: 0,
            high_mild_count: 0,
            low_severe_count: 0,
            high_severe_count: 0,
        };
    }
    sorted.sort_by(f64::total_cmp);
    let q1 = sorted_quantile(&sorted, 0.25);
    let q3 = sorted_quantile(&sorted, 0.75);
    let iqr = (q3 - q1).max(0.0);
    if n < 4 {
        return TukeyOutlierReport {
            sample_count: n,
            q1,
            q3,
            iqr,
            low_mild_fence: q1 - 1.5 * iqr,
            high_mild_fence: q3 + 1.5 * iqr,
            low_severe_fence: q1 - 3.0 * iqr,
            high_severe_fence: q3 + 3.0 * iqr,
            mild_outlier_count: 0,
            severe_outlier_count: 0,
            low_mild_count: 0,
            high_mild_count: 0,
            low_severe_count: 0,
            high_severe_count: 0,
        };
    }
    // Guard against IEEE-754 ulp jitter when IQR collapses to 0 while still tagging real spikes.
    let zero_iqr_tol = 1e-12 * q1.abs().max(q3.abs()).max(1.0);
    let (low_mild_fence, high_mild_fence, low_severe_fence, high_severe_fence) =
        if iqr <= zero_iqr_tol {
            (
                q1 - zero_iqr_tol,
                q3 + zero_iqr_tol,
                q1 - zero_iqr_tol,
                q3 + zero_iqr_tol,
            )
        } else {
            (
                q1 - 1.5 * iqr,
                q3 + 1.5 * iqr,
                q1 - 3.0 * iqr,
                q3 + 3.0 * iqr,
            )
        };

    let mut low_mild_count = 0usize;
    let mut high_mild_count = 0usize;
    let mut low_severe_count = 0usize;
    let mut high_severe_count = 0usize;
    for &x in &sorted {
        if x < low_severe_fence {
            low_severe_count += 1;
        } else if x > high_severe_fence {
            high_severe_count += 1;
        } else if x < low_mild_fence {
            low_mild_count += 1;
        } else if x > high_mild_fence {
            high_mild_count += 1;
        }
    }
    TukeyOutlierReport {
        sample_count: n,
        q1,
        q3,
        iqr,
        low_mild_fence,
        high_mild_fence,
        low_severe_fence,
        high_severe_fence,
        mild_outlier_count: low_mild_count + high_mild_count,
        severe_outlier_count: low_severe_count + high_severe_count,
        low_mild_count,
        high_mild_count,
        low_severe_count,
        high_severe_count,
    }
}

/// Computes Criterion-style Tukey `1.5x / 3x IQR` outlier counts on oriented paired differences
/// (`cand[i] - base[i]` when `higher_is_better`, else `base[i] - cand[i]`).
#[must_use]
pub fn classify_paired_diff_outliers(
    candidate: &[f64],
    baseline: &[f64],
    higher_is_better: bool,
) -> TukeyOutlierReport {
    let diffs: Vec<f64> = candidate
        .iter()
        .zip(baseline.iter())
        .filter_map(|(&c, &b)| {
            (c.is_finite() && b.is_finite()).then_some(if higher_is_better { c - b } else { b - c })
        })
        .collect();
    classify_tukey_outliers(&diffs)
}

fn sorted_quantile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo])
    }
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
