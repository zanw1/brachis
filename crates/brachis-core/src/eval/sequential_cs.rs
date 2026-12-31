//! Anytime-valid sequential confidence sequences and robust paired nonparametric/trimmed tests.
//!
//! Implements Waudby-Smith & Ramdas (2024, JRSS-B Theorem 1) Hedged Capital Empirical-Bernstein
//! confidence sequences for sequential paired gains, the Hodges-Lehmann location shift estimator,
//! and Yuen's paired trimmed t-test (`yuend`) with Winsorized covariance.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, StudentsT};

/// Number of bisection iterations used to extract each confidence sequence endpoint on `[0, 1]`.
const BISECTION_STEPS: usize = 48;

/// Grid resolution scanned over `[cs_lower, cs_upper]` to locate an interior acceptance point.
const ACCEPTANCE_SCAN_POINTS: usize = 64;

/// Maximum input length for full quadratic expansion of Walsh pairwise averages.
const MAX_EXACT_WALSH_LEN: usize = 256;

/// Sequential stopping decision emitted by [`HedgedEbSequence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HedgedEbDecision {
    /// Neither boundary has crossed `0.5` and pair budget remains.
    Continue,
    /// Confidence sequence lower bound strictly exceeds `0.5` (positive net gain).
    PromoteCandidate,
    /// Confidence sequence upper bound lies strictly below `0.5` (negative net gain).
    EarlyStopReject,
    /// Reached `max_pairs` without separating the confidence sequence from `0.5`.
    InconclusiveMaxPairs,
}

/// Configuration for [`HedgedEbSequence`].
///
/// Uses symmetric-center (`0.5`) mapping, so null Type I control is exact when paired
/// differences are symmetrically distributed around `0` under exchangeable ABBA pairing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HedgedEbConfig {
    /// Anytime-valid Type I error level in `(0, 1)`.
    pub alpha: f64,
    /// Maximum predictable betting fraction cap `c` in `(0, 1)`.
    pub bet_cap: f64,
    /// Minimum observed pairs before early promotion or rejection is allowed.
    pub min_pairs: usize,
    /// Maximum paired observations before returning [`HedgedEbDecision::InconclusiveMaxPairs`].
    pub max_pairs: usize,
    /// Fixed normalization half-width bound; `0.0` auto-calibrates once from the first pair (`>= 1e-6`, burn-in).
    pub scale_bound: f64,
}

impl Default for HedgedEbConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            // Allows 15 strong exchangeable ABBA pairs to surpass the alpha=0.05 threshold (20.0).
            bet_cap: 0.72,
            min_pairs: 2,
            max_pairs: 24,
            scale_bound: 0.0,
        }
    }
}

/// Point-in-time snapshot of a [`HedgedEbSequence`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HedgedEbSnapshot {
    /// Total finite paired differences observed so far.
    pub pairs_observed: usize,
    /// Frozen normalization half-width `scale` mapping `diff` to `[0, 1]`.
    pub scale: f64,
    /// Running-intersection lower confidence bound in `[0, 1]`.
    pub cs_lower: f64,
    /// Running-intersection upper confidence bound in `[0, 1]`.
    pub cs_upper: f64,
    /// Lower confidence bound mapped back to original difference units.
    pub raw_lower: f64,
    /// Upper confidence bound mapped back to original difference units.
    pub raw_upper: f64,
    /// Empirical arithmetic mean of observed raw differences.
    pub mean_diff: f64,
    /// Empirical arithmetic mean of normalized unit observations `Y_i`.
    pub mean_unit: f64,
    /// Current sequential stopping decision.
    pub decision: HedgedEbDecision,
}

/// Anytime-valid Hedged Capital Empirical-Bernstein confidence sequence for paired net gains.
///
/// Positive `diff_i` indicates candidate improvement over the incumbent. Observations are mapped
/// into `[0, 1]` via `Y_i = clamp(0.5 + 0.5 * (diff_i / scale), 0.0, 1.0)`. Once observations
/// begin entering the capital process `K_t`, `scale` remains permanently frozen so the underlying
/// nonnegative supermartingale stays strictly valid under optional stopping.
#[derive(Debug, Clone)]
pub struct HedgedEbSequence {
    config: HedgedEbConfig,
    scale: Option<f64>,
    observations: Vec<f64>,
    lambdas: Vec<f64>,
    sum_y: f64,
    sum_diff: f64,
    sum_sq_dev: f64,
    cs_lower: f64,
    cs_upper: f64,
    clamped_neg_excess: f64,
    clamped_pos_excess: f64,
    burn_in_diff: Option<f64>,
}

impl HedgedEbSequence {
    /// Creates a sequence with an explicit positive `scale` (falling back to `config.scale_bound`,
    /// or calibrating once from the first finite pair if both are non-positive).
    #[must_use]
    pub fn new(config: HedgedEbConfig, scale: f64) -> Self {
        let fixed_scale = if scale.is_finite() && scale > 0.0 {
            Some(scale)
        } else if config.scale_bound.is_finite() && config.scale_bound > 0.0 {
            Some(config.scale_bound)
        } else {
            None
        };
        Self {
            config,
            scale: fixed_scale,
            observations: Vec::new(),
            lambdas: Vec::new(),
            sum_y: 0.0,
            sum_diff: 0.0,
            sum_sq_dev: 0.0,
            cs_lower: 0.0,
            cs_upper: 1.0,
            clamped_neg_excess: 0.0,
            clamped_pos_excess: 0.0,
            burn_in_diff: None,
        }
    }

    /// Creates a sequence calibrating `scale = (ref_mag.abs() * 0.5).max(1e-6)` from a known
    /// baseline magnitude prior to observing pairs.
    #[must_use]
    pub fn from_reference_magnitude(config: HedgedEbConfig, ref_mag: f64) -> Self {
        let scale = if ref_mag.is_finite() {
            (ref_mag.abs() * 0.5).max(1e-6)
        } else {
            1e-6
        };
        Self::new(config, scale)
    }

    /// Incorporates one paired gain `diff` (candidate minus incumbent) and updates the running CS.
    ///
    /// Non-finite inputs are ignored without mutating sequence state. When no upfront scale is
    /// fixed, the first finite observation acts purely as a burn-in calibration sample and does
    /// not enter the betting martingale product.
    pub fn observe(&mut self, diff: f64) -> HedgedEbSnapshot {
        if !diff.is_finite() {
            return self.snapshot();
        }
        let scale = match self.scale {
            Some(s) => s,
            None => {
                // Calibrate once from the initial pair and freeze forever without double-dipping.
                self.scale = Some((diff.abs() * 4.0).max(1e-6));
                self.burn_in_diff = Some(diff);
                return self.snapshot();
            }
        };

        // Track cumulative tail mass clipped outside [-scale, +scale] so asymmetric heavy tails
        // cannot invert sequential stopping decisions.
        if diff < -scale {
            let excess = (-scale - diff).max(0.0);
            self.clamped_neg_excess = (self.clamped_neg_excess + excess).min(f64::MAX);
        } else if diff > scale {
            let excess = (diff - scale).max(0.0);
            self.clamped_pos_excess = (self.clamped_pos_excess + excess).min(f64::MAX);
        }

        let y = (0.5 + 0.5 * (diff / scale)).clamp(0.0, 1.0);
        let t_next = self.observations.len() + 1;
        let t_f = t_next as f64;
        let alpha = self.sanitized_alpha();
        let cap = self.sanitized_bet_cap();

        // Predictable variance v_{t-1} uses only observations i <= t-1.
        let v_prev = (0.25 + self.sum_sq_dev) / t_f;
        let lambda_t = (2.0 * (2.0 / alpha).ln() / (t_f * v_prev.max(1e-15)))
            .sqrt()
            .min(cap);

        self.observations.push(y);
        self.lambdas.push(lambda_t);
        self.sum_y += y;
        self.sum_diff += diff;

        let mu_t = (0.5 + self.sum_y) / (t_f + 1.0);
        self.sum_sq_dev += (y - mu_t).powi(2);

        self.update_confidence_bounds(alpha, cap, mu_t);
        self.snapshot()
    }

    /// Returns the current point-in-time snapshot without mutating state.
    #[must_use]
    pub fn snapshot(&self) -> HedgedEbSnapshot {
        let bet_count = self.observations.len();
        let pairs_observed = bet_count + usize::from(self.burn_in_diff.is_some());
        let scale = self.effective_display_scale();
        let mean_diff = self.mean_diff();
        let mean_unit = if bet_count > 0 {
            self.sum_y / (bet_count as f64)
        } else {
            0.5
        };
        let base_lower = 2.0 * scale * (self.cs_lower - 0.5);
        let base_upper = 2.0 * scale * (self.cs_upper - 0.5);
        let raw_lower = if self.clamped_neg_excess > 0.0 {
            (base_lower - self.clamped_neg_excess).max(-f64::MAX)
        } else {
            base_lower
        };
        let raw_upper = if self.clamped_pos_excess > 0.0 {
            (base_upper + self.clamped_pos_excess).min(f64::MAX)
        } else {
            base_upper
        };
        HedgedEbSnapshot {
            pairs_observed,
            scale,
            cs_lower: self.cs_lower,
            cs_upper: self.cs_upper,
            raw_lower,
            raw_upper,
            mean_diff,
            mean_unit,
            decision: self.decision(),
        }
    }

    /// Evaluates the sequential stopping decision from the current confidence sequence.
    #[must_use]
    pub fn decision(&self) -> HedgedEbDecision {
        let t = self.observations.len();
        let mean_diff = self.mean_diff();
        if t >= self.config.min_pairs
            && self.cs_upper < 0.5
            && self.clamped_pos_excess == 0.0
            && mean_diff < 0.0
        {
            HedgedEbDecision::EarlyStopReject
        } else if t >= self.config.min_pairs
            && self.cs_lower > 0.5
            && self.clamped_neg_excess == 0.0
            && mean_diff > 0.0
        {
            HedgedEbDecision::PromoteCandidate
        } else if t >= self.config.max_pairs {
            HedgedEbDecision::InconclusiveMaxPairs
        } else {
            HedgedEbDecision::Continue
        }
    }

    fn mean_diff(&self) -> f64 {
        let (total_pairs, total_sum) = match self.burn_in_diff {
            Some(b) => (self.observations.len() + 1, self.sum_diff + b),
            None => (self.observations.len(), self.sum_diff),
        };
        if total_pairs > 0 {
            total_sum / (total_pairs as f64)
        } else {
            0.0
        }
    }

    fn sanitized_alpha(&self) -> f64 {
        if self.config.alpha.is_finite() {
            self.config.alpha.clamp(1e-12, 0.999_999)
        } else {
            0.05
        }
    }

    fn sanitized_bet_cap(&self) -> f64 {
        if self.config.bet_cap.is_finite() {
            self.config.bet_cap.clamp(1e-6, 0.999_999)
        } else {
            0.5
        }
    }

    fn effective_display_scale(&self) -> f64 {
        if let Some(s) = self.scale {
            s
        } else if self.config.scale_bound.is_finite() && self.config.scale_bound > 0.0 {
            self.config.scale_bound
        } else {
            1.0
        }
    }

    fn log_combined_capital(&self, m: f64, cap: f64) -> f64 {
        let cap_plus = if m > 0.0 { cap / m } else { f64::INFINITY };
        let cap_minus = if m < 1.0 {
            cap / (1.0 - m)
        } else {
            f64::INFINITY
        };
        let (mut log_plus, mut log_minus) = (0.0_f64, 0.0_f64);
        for (&y_i, &lam_i) in self.observations.iter().zip(&self.lambdas) {
            let delta = y_i - m;
            log_plus += (lam_i.min(cap_plus) * delta).ln_1p();
            log_minus += (-lam_i.min(cap_minus) * delta).ln_1p();
        }
        log_sum_exp(log_plus, log_minus) - std::f64::consts::LN_2
    }

    fn bisect_bound(
        &self,
        mut lo: f64,
        mut hi: f64,
        reject_low: bool,
        threshold: f64,
        cap: f64,
    ) -> f64 {
        for _ in 0..BISECTION_STEPS {
            let mid = 0.5 * (lo + hi);
            let rejected = self.log_combined_capital(mid, cap) >= threshold;
            if rejected == reject_low {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if reject_low { hi } else { lo }
    }

    fn update_confidence_bounds(&mut self, alpha: f64, cap: f64, mu_t: f64) {
        let (low, high) = (self.cs_lower, self.cs_upper);
        if (high - low) <= 1e-15 {
            return;
        }
        let threshold = (1.0 / alpha).ln();
        let sample_mean = (self.sum_y / (self.observations.len() as f64)).clamp(low, high);
        let mut best_m = sample_mean;
        let mut best_val = self.log_combined_capital(best_m, cap);
        let reg_m = mu_t.clamp(low, high);
        let reg_val = self.log_combined_capital(reg_m, cap);
        if reg_val < best_val {
            best_m = reg_m;
            best_val = reg_val;
        }
        let span = high - low;
        for step in 0..=ACCEPTANCE_SCAN_POINTS {
            let m = low + span * (step as f64 / ACCEPTANCE_SCAN_POINTS as f64);
            let val = self.log_combined_capital(m, cap);
            if val < best_val {
                best_m = m;
                best_val = val;
            }
        }
        if best_val >= threshold {
            self.cs_lower = best_m;
            self.cs_upper = best_m;
            return;
        }
        let new_low = if self.log_combined_capital(low, cap) < threshold {
            low
        } else {
            self.bisect_bound(low, best_m, true, threshold, cap)
        };
        let new_high = if self.log_combined_capital(high, cap) < threshold {
            high
        } else {
            self.bisect_bound(best_m, high, false, threshold, cap)
        };
        self.cs_lower = new_low.max(low);
        self.cs_upper = new_high.min(high).max(self.cs_lower);
    }

    /// Returns `true` when a one-sided futility martingale rejects improvement (`mean <= 0`)
    /// early after at least `min_pairs` paired observations (`alpha_futility`, `bet_cap`).
    ///
    /// Keeps the primary two-sided `alpha = 0.05` confidence sequence intact while allowing
    /// ABBA evaluation loops to abort clearly regressed candidates after 2–3 blocks (`4–6` pairs).
    #[must_use]
    pub fn is_futile_early(&self, alpha_futility: f64, bet_cap: f64, min_pairs: usize) -> bool {
        if self.observations.len() < min_pairs.max(2) {
            return false;
        }
        let alpha = if alpha_futility.is_finite() {
            alpha_futility.clamp(1e-6, 0.5)
        } else {
            0.15
        };
        let cap = if bet_cap.is_finite() {
            bet_cap.clamp(0.1, 0.95)
        } else {
            0.85
        };
        let threshold = (1.0 / alpha).ln();
        let mut log_minus = 0.0_f64;
        for (&y_i, &lam_i) in self.observations.iter().zip(&self.lambdas) {
            let delta = y_i - 0.5;
            let bet = lam_i.max(cap * 0.65).min(cap);
            let step = (-bet * 2.0 * delta).clamp(-0.999_999, 1e6);
            log_minus += step.ln_1p();
        }
        log_minus >= threshold
    }
}

#[inline]
fn log_sum_exp(a: f64, b: f64) -> f64 {
    let hi = a.max(b);
    let diff = -(a - b).abs();
    hi + diff.exp().ln_1p()
}

/// Computes the Hodges-Lehmann pseudo-median (exact median of Walsh pairwise averages `(x_i + x_j) / 2`
/// for `i <= j`).
///
/// Returns `None` if `diffs` is empty or contains non-finite values. For inputs larger than
/// `256` elements, deterministically reduces to `256` evenly spaced order statistics before
/// quadratic Walsh expansion to bound memory and runtime.
#[must_use]
pub fn hodges_lehmann_shift(diffs: &[f64]) -> Option<f64> {
    if diffs.is_empty() || diffs.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let mut sorted = diffs.to_vec();
    sorted.sort_by(f64::total_cmp);

    let sample: Vec<f64> = if sorted.len() > MAX_EXACT_WALSH_LEN {
        let last = sorted.len() - 1;
        (0..MAX_EXACT_WALSH_LEN)
            .map(|k| sorted[(k * last) / (MAX_EXACT_WALSH_LEN - 1)])
            .collect()
    } else {
        sorted
    };

    let n = sample.len();
    let mut walsh = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        for j in i..n {
            walsh.push(0.5 * (sample[i] + sample[j]));
        }
    }
    walsh.sort_by(f64::total_cmp);
    let m = walsh.len();
    Some(if m % 2 == 1 {
        walsh[m / 2]
    } else {
        0.5 * (walsh[m / 2 - 1] + walsh[m / 2])
    })
}

/// Summary returned by [`yuen_paired_trimmed_ttest`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct YuenPairedResult {
    /// Difference of marginal trimmed means: `trimmed_mean(cand) - trimmed_mean(base)`.
    pub trimmed_mean_diff: f64,
    /// Yuen paired t-statistic `trimmed_mean_diff / winsorized_se`.
    pub t_stat: f64,
    /// Degrees of freedom `h - 1` where `h = n - 2 * g`.
    pub df: f64,
    /// One-sided p-value testing `H_1: trimmed_mean(cand) > trimmed_mean(base)`.
    pub p_one_sided_gt: f64,
    /// Two-sided p-value testing `H_1: trimmed_mean(cand) != trimmed_mean(base)`.
    pub p_two_sided: f64,
    /// Number of observations trimmed from each tail `g = floor(trim * n)`.
    pub trimmed_count_each_tail: usize,
    /// Effective sample size `h = n - 2 * g`.
    pub effective_n: usize,
    /// One-sided `(1 - alpha)` lower confidence bound for `trimmed_mean_diff`.
    pub ci_lower_one_sided: f64,
    /// Paired Winsorized standard error `sqrt(d1 + d2 - 2 * d12)`.
    pub winsorized_se: f64,
}

/// Runs Yuen's paired trimmed t-test (`yuend`), preserving index pairing for Winsorized covariance.
///
/// Computes marginal trimmed means after trimming `g = floor(trim * n)` values per tail,
/// Winsorizes each vector in-place at its `g`-th and `(n - 1 - g)`-th order statistics while
/// keeping pair indices aligned for `d1 + d2 - 2 * d12`, and evaluates Student's t with `df = h - 1`.
/// Returns `None` if lengths mismatch, `h < 2`, parameters are out of range, or any value is non-finite.
#[must_use]
pub fn yuen_paired_trimmed_ttest(
    cand: &[f64],
    base: &[f64],
    trim: f64,
    alpha: f64,
) -> Option<YuenPairedResult> {
    let n = cand.len();
    if n == 0
        || base.len() != n
        || !trim.is_finite()
        || !(0.0..0.5).contains(&trim)
        || !alpha.is_finite()
        || !(0.0..1.0).contains(&alpha)
        || cand.iter().chain(base).any(|x| !x.is_finite())
    {
        return None;
    }

    let g = (trim * (n as f64)).floor() as usize;
    let h = n.checked_sub(2 * g)?;
    if h < 2 {
        return None;
    }

    let mut cand_sorted = cand.to_vec();
    let mut base_sorted = base.to_vec();
    cand_sorted.sort_by(f64::total_cmp);
    base_sorted.sort_by(f64::total_cmp);
    let hf = h as f64;
    let mean_cand = cand_sorted[g..n - g].iter().sum::<f64>() / hf;
    let mean_base = base_sorted[g..n - g].iter().sum::<f64>() / hf;
    let raw_diff = mean_cand - mean_base;
    let trimmed_mean_diff = if raw_diff == 0.0 { 0.0 } else { raw_diff };
    let (c_lo, c_hi) = (cand_sorted[g], cand_sorted[n - 1 - g]);
    let (b_lo, b_hi) = (base_sorted[g], base_sorted[n - 1 - g]);
    let wx: Vec<f64> = cand.iter().map(|&x| x.clamp(c_lo, c_hi)).collect();
    let wy: Vec<f64> = base.iter().map(|&y| y.clamp(b_lo, b_hi)).collect();
    let (wx_bar, wy_bar) = (
        wx.iter().sum::<f64>() / n as f64,
        wy.iter().sum::<f64>() / n as f64,
    );

    let mut q1 = 0.0_f64;
    let mut q2 = 0.0_f64;
    let mut q3 = 0.0_f64;
    for (&x_i, &y_i) in wx.iter().zip(&wy) {
        let (dx, dy) = (x_i - wx_bar, y_i - wy_bar);
        q1 += dx * dx;
        q2 += dy * dy;
        q3 += dx * dy;
    }
    let denom = hf * (hf - 1.0);
    let winsorized_se = ((q1 + q2 - 2.0 * q3) / denom).max(0.0).sqrt();
    let df = hf - 1.0;

    if winsorized_se <= 1e-15 {
        let (t_stat, p_one_sided_gt, p_two_sided) = match trimmed_mean_diff.total_cmp(&0.0) {
            Ordering::Greater => (f64::INFINITY, 0.0, 0.0),
            Ordering::Less => (f64::NEG_INFINITY, 1.0, 0.0),
            Ordering::Equal => (0.0, 1.0, 1.0),
        };
        return Some(YuenPairedResult {
            trimmed_mean_diff,
            t_stat,
            df,
            p_one_sided_gt,
            p_two_sided,
            trimmed_count_each_tail: g,
            effective_n: h,
            ci_lower_one_sided: trimmed_mean_diff,
            winsorized_se,
        });
    }

    let dist = StudentsT::new(0.0, 1.0, df).ok()?;
    let t_stat = trimmed_mean_diff / winsorized_se;
    let p_one_sided_gt = (1.0 - dist.cdf(t_stat)).clamp(0.0, 1.0);
    let p_two_sided = (2.0 * (1.0 - dist.cdf(t_stat.abs()))).clamp(0.0, 1.0);
    let t_crit = dist.inverse_cdf(1.0 - alpha);
    let ci_lower_one_sided = trimmed_mean_diff - t_crit * winsorized_se;

    Some(YuenPairedResult {
        trimmed_mean_diff,
        t_stat,
        df,
        p_one_sided_gt,
        p_two_sided,
        trimmed_count_each_tail: g,
        effective_n: h,
        ci_lower_one_sided,
        winsorized_se,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn sample_standard_normal(rng: &mut ChaCha8Rng) -> f64 {
        let u1 = rng.random::<f64>().clamp(1e-15, 1.0 - 1e-15);
        let u2 = rng.random::<f64>();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    #[test]
    fn null_gaussian_fpr_stays_below_alpha_over_200_runs() {
        let cfg = HedgedEbConfig {
            alpha: 0.05,
            bet_cap: 0.75,
            min_pairs: 2,
            max_pairs: 20,
            scale_bound: 0.5,
        };
        let mut false_positives = 0usize;
        for seed in 0..200_u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(0x9e37_79b9_7f4a_7c15 ^ seed);
            let mut seq = HedgedEbSequence::new(cfg, 0.5);
            for _ in 0..cfg.max_pairs {
                let diff = 0.08 * sample_standard_normal(&mut rng);
                let snap = seq.observe(diff);
                if matches!(
                    snap.decision,
                    HedgedEbDecision::PromoteCandidate | HedgedEbDecision::EarlyStopReject
                ) {
                    false_positives += 1;
                    break;
                }
            }
        }
        let fpr = false_positives as f64 / 200.0;
        assert!(
            fpr < cfg.alpha,
            "null FPR {fpr:.3} should stay strictly below alpha={}",
            cfg.alpha
        );
    }

    #[test]
    fn strong_regression_and_improvement_trigger_decisions() {
        // Note: For bounded Y in [0, 1] at alpha=0.05, K_t(0.5) <= 0.5 * ((1 - 0.5c)^t + (1 + 0.5c)^t),
        // requiring >= 12 pairs at c=0.75 (or >= 17 at c=0.5) to cross 1/alpha = 20.
        let cfg = HedgedEbConfig {
            alpha: 0.05,
            bet_cap: 0.75,
            min_pairs: 2,
            max_pairs: 15,
            scale_bound: 0.0,
        };
        let mut neg_seq = HedgedEbSequence::from_reference_magnitude(cfg, 0.4);
        let mut pos_seq = HedgedEbSequence::from_reference_magnitude(cfg, 0.4);
        let (mut stopped_at, mut promoted_at) = (None, None);
        for step in 1..=cfg.max_pairs {
            let neg_snap = neg_seq.observe(-0.2);
            if stopped_at.is_none() && neg_snap.decision == HedgedEbDecision::EarlyStopReject {
                stopped_at = Some(step);
                assert!(neg_snap.cs_upper < 0.5 && neg_snap.raw_upper < 0.0);
            }
            let pos_snap = pos_seq.observe(0.2);
            if promoted_at.is_none() && pos_snap.decision == HedgedEbDecision::PromoteCandidate {
                promoted_at = Some(step);
                assert!(pos_snap.cs_lower > 0.5 && pos_snap.raw_lower > 0.0);
            }
        }
        assert!(
            stopped_at.is_some(),
            "expected EarlyStopReject within max_pairs"
        );
        assert!(
            promoted_at.is_some(),
            "expected PromoteCandidate within max_pairs"
        );
    }

    #[test]
    fn inconclusive_returned_when_null_reaches_max_pairs() {
        let cfg = HedgedEbConfig::default();
        let mut seq = HedgedEbSequence::new(cfg, 1.0);
        for i in 0..cfg.max_pairs {
            let diff = if i % 2 == 0 { 0.01 } else { -0.01 };
            seq.observe(diff);
        }
        assert_eq!(seq.decision(), HedgedEbDecision::InconclusiveMaxPairs);
    }

    #[test]
    fn hodges_lehmann_exact_outlier_robust_and_large_n() {
        // Exact check for [1.0, 2.0, 4.0]: Walsh averages = {1.0, 1.5, 2.0, 2.5, 3.0, 4.0} -> 2.25.
        let exact = hodges_lehmann_shift(&[4.0, 1.0, 2.0]).expect("non-empty");
        assert!((exact - 2.25).abs() < 1e-12);

        let noisy = [1.0, 1.1, 0.9, 1.05, 0.95, 1.02, 0.98, 1_000_000.0];
        let hl = hodges_lehmann_shift(&noisy).expect("hl");
        let mean = noisy.iter().sum::<f64>() / noisy.len() as f64;
        assert!(hl < 1.2 && hl > 0.9, "HL should ignore outlier: {hl}");
        assert!(mean > 100_000.0);

        let large: Vec<f64> = (0..600).map(|i| i as f64).collect();
        let hl_large = hodges_lehmann_shift(&large).expect("large n");
        assert!((hl_large - 299.5).abs() < 1.5);
        assert!(hodges_lehmann_shift(&[]).is_none());
        assert!(hodges_lehmann_shift(&[1.0, f64::NAN]).is_none());
    }

    #[test]
    fn yuen_paired_matches_analytical_df_and_resists_tail_spikes() {
        let n = 30;
        let (mut cand, mut base) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let b = 10.0 + (i as f64) * 0.2;
            base.push(b);
            cand.push(b + 1.5 + ((i % 3) as f64 - 1.0) * 0.1);
        }
        cand[0] += 5000.0;
        base[n - 1] += 5000.0;
        cand[1] -= 4000.0;
        base[2] -= 4000.0;

        let res = yuen_paired_trimmed_ttest(&cand, &base, 0.10, 0.05).expect("valid yuen");
        assert_eq!((res.trimmed_count_each_tail, res.effective_n), (3, 24));
        assert!((res.df - 23.0).abs() < 1e-12);
        assert!((res.trimmed_mean_diff - 1.5).abs() < 0.25);
        assert!(res.p_one_sided_gt < 1e-6 && res.ci_lower_one_sided > 1.0);
    }

    #[test]
    fn yuen_paired_handles_zero_variance_deterministically() {
        let a = [2.0; 10];
        let b = [1.0; 10];
        let gt = yuen_paired_trimmed_ttest(&a, &b, 0.1, 0.05).expect("gt");
        assert!(gt.t_stat.is_infinite() && gt.t_stat.is_sign_positive());
        assert_eq!(gt.p_one_sided_gt, 0.0);

        let eq = yuen_paired_trimmed_ttest(&a, &a, 0.1, 0.05).expect("eq");
        assert_eq!(eq.t_stat, 0.0);
        assert_eq!(eq.p_one_sided_gt, 1.0);
        assert_eq!(eq.p_two_sided, 1.0);
    }
}
