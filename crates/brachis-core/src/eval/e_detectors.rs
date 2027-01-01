//! Anytime-valid sequential e-detectors for candidate stopping and baseline anchor drift detection.
//!
//! Provides:
//! - [`EValuatorMonitor`]: betting-based sequential hypothesis verifier for paired candidate rounds
//!   and log-likelihood surprise ratios.
//! - [`ShiryaevRobertsDetector`]: O(1)-state Shiryaev-Roberts changepoint e-detector
//!   (`M_t = (M_{t-1} + 1) * e_t`).
//! - [`CusumEDetector`]: O(1)-state CUSUM changepoint e-detector (`M_t = max(M_{t-1}, 1) * e_t`).

use std::fmt;

use serde::{Deserialize, Serialize};

const MIN_EVIDENCE: f64 = 1e-300;
const MAX_EVIDENCE: f64 = 1e100;
const MIN_STEP_E_VALUE: f64 = 1e-9;
const MAX_STEP_E_VALUE: f64 = 1e6;
const MAX_ABS_LLR: f64 = 20.0;
const MAX_ABS_NORMALIZED_DIFF: f64 = 0.99;
const MAX_ABS_Z_SCORE: f64 = 8.0;
const DRIFT_MIXTURE_LAMBDAS: [f64; 3] = [0.35, 0.7, 1.2];
const ABBA_MIXTURE_LAMBDAS: [f64; 3] = [0.4, 0.7, 0.9];
const MIN_REF_SCALE: f64 = 1e-6;
const MAX_BLOCK_HISTORY: usize = 256;

fn default_mixture_branches() -> [f64; 3] {
    [1.0; 3]
}
/// Sequential stopping decision emitted by [`EValuatorMonitor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EValuatorVerdict {
    /// Continue evaluating paired rounds.
    Continue,
    /// Futility e-process crossed `1 / alpha_stop`; reject early.
    EarlyStopReject,
    /// Improvement e-process crossed `1 / alpha_stop`; promote early.
    EarlyStopPromote,
}
/// Configuration for [`EValuatorMonitor`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EValuatorConfig {
    /// Anytime-valid Type I error budget in `(0, 1)`.
    pub alpha_stop: f64,
    /// Betting fraction `lambda` clamped to `(0.0, 0.99)`.
    pub bet_lambda: f64,
    /// Minimum finite observations required before early stopping.
    pub min_steps: usize,
    /// Positive finite reference scale mapping residuals into `[-0.99, 0.99]`.
    pub scale: f64,
}
impl Default for EValuatorConfig {
    fn default() -> Self {
        Self {
            alpha_stop: 0.05,
            bet_lambda: 0.5,
            min_steps: 2,
            scale: 1.0,
        }
    }
}
impl EValuatorConfig {
    /// Returns a sanitized copy with finite, domain-valid parameters.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            alpha_stop: finite_clamp(self.alpha_stop, 1e-9, 0.5, 0.05),
            bet_lambda: finite_clamp(self.bet_lambda, 1e-6, 0.99, 0.5),
            min_steps: self.min_steps.max(1),
            scale: positive_or(self.scale, 1.0),
        }
    }
}
/// Black-box sequential hypothesis-testing verifier for paired candidate rounds and trajectories.
///
/// Tracks `evidence_improve` ($M_t^+$, testing $H_0^-: E[x] \le 0$ via $e_t^+ = 1 + \lambda x_t$)
/// and `evidence_futile` ($M_t^-$, testing $H_0^+: E[x] \ge 0$ via $e_t^- = 1 - \lambda x_t$).
/// Since $e_t^+ e_t^- = 1 - \lambda^2 x_t^2 \le 1$, promote and reject stops are mutually exclusive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EValuatorMonitor {
    config: EValuatorConfig,
    evidence_improve: f64,
    evidence_futile: f64,
    steps: u64,
    last_verdict: EValuatorVerdict,
    #[serde(default)]
    abs_block_diffs: Vec<f64>,
    #[serde(default)]
    block_diffs: Vec<f64>,
    #[serde(default = "default_mixture_branches")]
    mixture_improve: [f64; 3],
    #[serde(default = "default_mixture_branches")]
    mixture_futile: [f64; 3],
}
impl EValuatorMonitor {
    /// Creates a new monitor with sanitized configuration starting at unit evidence.
    #[must_use]
    pub fn new(config: EValuatorConfig) -> Self {
        Self {
            config: config.sanitized(),
            evidence_improve: 1.0,
            evidence_futile: 1.0,
            steps: 0,
            last_verdict: EValuatorVerdict::Continue,
            abs_block_diffs: Vec::new(),
            block_diffs: Vec::new(),
            mixture_improve: default_mixture_branches(),
            mixture_futile: default_mixture_branches(),
        }
    }
    /// Observes a paired residual (`diff > 0` favors candidate); ignores non-finite values.
    pub fn observe_pair(&mut self, diff: f64) -> EValuatorVerdict {
        if !diff.is_finite() {
            return self.last_verdict;
        }
        let x = (diff / self.config.scale).clamp(-MAX_ABS_NORMALIZED_DIFF, MAX_ABS_NORMALIZED_DIFF);
        let lambda = self.config.bet_lambda;
        let e_improve = (1.0 + lambda * x).clamp(MIN_STEP_E_VALUE, MAX_STEP_E_VALUE);
        let e_futile = (1.0 - lambda * x).clamp(MIN_STEP_E_VALUE, MAX_STEP_E_VALUE);
        self.apply_step_factors(e_improve, e_futile)
    }
    /// Observes one symmetric ABBA block `(c1, b1, c2, b2)` using an odd `tanh` betting score
    /// scaled by the predictable running median of prior `|D_b|` magnitudes so heavy-tailed
    /// right-skewed exchangeable nulls still preserve `E[x_b | F_{b-1}] == 0`.
    pub fn observe_symmetric_abba_block(
        &mut self,
        c1: f64,
        b1: f64,
        c2: f64,
        b2: f64,
        higher_is_better: bool,
    ) -> EValuatorVerdict {
        if !c1.is_finite() || !b1.is_finite() || !c2.is_finite() || !b2.is_finite() {
            return self.last_verdict;
        }
        let sign = if higher_is_better { 1.0 } else { -1.0 };
        let d_b = sign * ((c1 + c2) - (b1 + b2));
        // On block 1 (or when all prior diffs were 0), |d_b| is an even function of d_b so
        // tanh(d_b / scale) remains strictly odd and zero-mean under symmetric nulls.
        let prior_med = median_positive(&self.abs_block_diffs);
        let scale = if prior_med > 1e-9 {
            prior_med
        } else {
            d_b.abs().max(1e-9)
        };
        if self.abs_block_diffs.len() >= MAX_BLOCK_HISTORY {
            self.abs_block_diffs.remove(0);
        }
        self.abs_block_diffs.push(d_b.abs());
        let x = (d_b / scale)
            .tanh()
            .clamp(-MAX_ABS_NORMALIZED_DIFF, MAX_ABS_NORMALIZED_DIFF);
        let lambda = self.config.bet_lambda;
        let e_improve = (1.0 + lambda * x).clamp(MIN_STEP_E_VALUE, MAX_STEP_E_VALUE);
        let e_futile = (1.0 - lambda * x).clamp(MIN_STEP_E_VALUE, MAX_STEP_E_VALUE);
        self.apply_step_factors(e_improve, e_futile)
    }
    /// Observes one symmetric ABBA block `(c1, b1, c2, b2)` using an equal-weight 3-branch
    /// convex betting mixture over `lambda in [0.4, 0.7, 0.9]` matching `python_bridge.rs`.
    ///
    /// Ignores `config.bet_lambda` in favor of the fixed 3-branch mixture and uses the
    /// predictable `max(MAD, 0.5 * median(|D|))` scale so heavy-tailed exchangeable nulls
    /// keep exact `E_0[M_t] = 1` while strong effects clear high `e-LOND` thresholds in 7-10 blocks.
    pub fn observe_symmetric_abba_block_mixture(
        &mut self,
        c1: f64,
        b1: f64,
        c2: f64,
        b2: f64,
        higher_is_better: bool,
    ) -> EValuatorVerdict {
        if !c1.is_finite() || !b1.is_finite() || !c2.is_finite() || !b2.is_finite() {
            return self.last_verdict;
        }
        let sign = if higher_is_better { 1.0 } else { -1.0 };
        let d_b = sign * ((c1 + c2) - (b1 + b2));
        let prior_med = median_positive(&self.abs_block_diffs);
        let raw_scale = if self.block_diffs.len() >= 2 {
            let d_med = median_positive(&self.block_diffs);
            let abs_devs: Vec<f64> = self.block_diffs.iter().map(|v| (v - d_med).abs()).collect();
            let prior_mad = median_positive(&abs_devs);
            prior_mad.max(0.5 * prior_med)
        } else {
            prior_med
        };
        let scale = if raw_scale > 1e-9 {
            raw_scale
        } else {
            d_b.abs().max(1e-9)
        };
        if self.block_diffs.len() >= MAX_BLOCK_HISTORY {
            self.block_diffs.remove(0);
        }
        self.block_diffs.push(d_b);
        if self.abs_block_diffs.len() >= MAX_BLOCK_HISTORY {
            self.abs_block_diffs.remove(0);
        }
        self.abs_block_diffs.push(d_b.abs());
        let x = (d_b / scale).tanh();
        for (j, &lam) in ABBA_MIXTURE_LAMBDAS.iter().enumerate() {
            let f_plus = (1.0 + lam * x).clamp(MIN_STEP_E_VALUE, MAX_STEP_E_VALUE);
            let f_minus = (1.0 - lam * x).clamp(MIN_STEP_E_VALUE, MAX_STEP_E_VALUE);
            self.mixture_improve[j] =
                (self.mixture_improve[j] * f_plus).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
            self.mixture_futile[j] =
                (self.mixture_futile[j] * f_minus).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        }
        let inv_n = 1.0 / ABBA_MIXTURE_LAMBDAS.len() as f64;
        self.evidence_improve =
            (self.mixture_improve.iter().sum::<f64>() * inv_n).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        self.evidence_futile =
            (self.mixture_futile.iter().sum::<f64>() * inv_n).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        self.finalize_step_verdict()
    }
    /// Observes one symmetric ABBA/BAAB block `(c1, b1, c2, b2)` with optional scale-free
    /// log-ratio transformation (safe linear fallback if any observation is `<= 0`) and
    /// predictable scale so block 1 never collapses to pure sign when `prior_scale` is available.
    pub fn observe_symmetric_abba_block_log_mixture(
        &mut self,
        c1: f64,
        b1: f64,
        c2: f64,
        b2: f64,
        higher_is_better: bool,
        prior_scale: Option<f64>,
    ) -> EValuatorVerdict {
        if !c1.is_finite() || !b1.is_finite() || !c2.is_finite() || !b2.is_finite() {
            return self.last_verdict;
        }
        let sign = if higher_is_better { 1.0 } else { -1.0 };
        let use_log = c1 > 0.0 && b1 > 0.0 && c2 > 0.0 && b2 > 0.0;
        let d_b = if use_log {
            sign * ((c1.ln() + c2.ln()) - (b1.ln() + b2.ln()))
        } else {
            sign * ((c1 + c2) - (b1 + b2))
        };
        let eff_prior = prior_scale
            .filter(|s| s.is_finite() && *s > 1e-9)
            .or_else(|| use_log.then_some(super::tiered_racing::DEFAULT_LOG_RATIO_PRIOR_SCALE));
        let scale = super::tiered_racing::compute_predictable_block_scale(
            &self.block_diffs,
            &self.abs_block_diffs,
            d_b,
            eff_prior,
        );
        if self.block_diffs.len() >= MAX_BLOCK_HISTORY {
            self.block_diffs.remove(0);
        }
        self.block_diffs.push(d_b);
        if self.abs_block_diffs.len() >= MAX_BLOCK_HISTORY {
            self.abs_block_diffs.remove(0);
        }
        self.abs_block_diffs.push(d_b.abs());
        let x = (d_b / scale).tanh();
        for (j, &lam) in super::tiered_racing::ABBA_RACING_MIXTURE_LAMBDAS
            .iter()
            .enumerate()
        {
            let f_plus = (1.0 + lam * x).clamp(MIN_STEP_E_VALUE, MAX_STEP_E_VALUE);
            let f_minus = (1.0 - lam * x).clamp(MIN_STEP_E_VALUE, MAX_STEP_E_VALUE);
            self.mixture_improve[j] =
                (self.mixture_improve[j] * f_plus).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
            self.mixture_futile[j] =
                (self.mixture_futile[j] * f_minus).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        }
        let inv_n = 1.0 / super::tiered_racing::ABBA_RACING_MIXTURE_LAMBDAS.len() as f64;
        self.evidence_improve =
            (self.mixture_improve.iter().sum::<f64>() * inv_n).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        self.evidence_futile =
            (self.mixture_futile.iter().sum::<f64>() * inv_n).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        self.finalize_step_verdict()
    }
    /// Observes a log-likelihood surprise ratio `log(p_1 / p_0)`; ignores non-finite values.
    pub fn observe_surprise_ratio(&mut self, log_likelihood_ratio: f64) -> EValuatorVerdict {
        if !log_likelihood_ratio.is_finite() {
            return self.last_verdict;
        }
        let clamped = log_likelihood_ratio.clamp(-MAX_ABS_LLR, MAX_ABS_LLR);
        let e_improve = clamped.exp().clamp(MIN_STEP_E_VALUE, MAX_STEP_E_VALUE);
        let e_futile = (-clamped).exp().clamp(MIN_STEP_E_VALUE, MAX_STEP_E_VALUE);
        self.apply_step_factors(e_improve, e_futile)
    }
    /// Returns the current improvement e-value $M_t^+$.
    #[must_use]
    pub fn current_e_value_improve(&self) -> f64 {
        self.evidence_improve
    }
    /// Returns the current futility e-value $M_t^-$.
    #[must_use]
    pub fn current_e_value_futile(&self) -> f64 {
        self.evidence_futile
    }
    /// Returns the number of finite steps observed since creation or last reset.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }
    /// Returns the stopping threshold `1.0 / alpha_stop`.
    #[must_use]
    pub fn threshold(&self) -> f64 {
        1.0 / self.config.alpha_stop
    }
    /// Returns the last emitted sequential verdict.
    #[must_use]
    pub fn last_verdict(&self) -> EValuatorVerdict {
        self.last_verdict
    }
    /// Returns the active sanitized monitor configuration.
    #[must_use]
    pub fn config(&self) -> &EValuatorConfig {
        &self.config
    }
    /// Resets both e-processes back to `1.0` and clears step counts.
    pub fn reset(&mut self) {
        self.evidence_improve = 1.0;
        self.evidence_futile = 1.0;
        self.steps = 0;
        self.last_verdict = EValuatorVerdict::Continue;
        self.abs_block_diffs.clear();
        self.block_diffs.clear();
        self.mixture_improve = default_mixture_branches();
        self.mixture_futile = default_mixture_branches();
    }
    fn apply_step_factors(&mut self, e_improve: f64, e_futile: f64) -> EValuatorVerdict {
        self.evidence_improve =
            (self.evidence_improve * e_improve).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        self.evidence_futile = (self.evidence_futile * e_futile).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        self.finalize_step_verdict()
    }
    fn finalize_step_verdict(&mut self) -> EValuatorVerdict {
        self.steps += 1;
        let threshold = self.threshold();
        let verdict = if self.steps < self.config.min_steps as u64 {
            EValuatorVerdict::Continue
        } else if self.evidence_futile >= threshold {
            EValuatorVerdict::EarlyStopReject
        } else if self.evidence_improve >= threshold {
            EValuatorVerdict::EarlyStopPromote
        } else {
            EValuatorVerdict::Continue
        };
        self.last_verdict = verdict;
        verdict
    }
}
/// Identifier of the changepoint detector that triggered anchor recalibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DriftDetectorKind {
    /// Shiryaev-Roberts summation e-detector (`M_t = (M_{t-1} + 1) * e_t`).
    ShiryaevRoberts,
    /// CUSUM maximum e-detector (`M_t = max(M_{t-1}, 1) * e_t`).
    CusumE,
}
impl fmt::Display for DriftDetectorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShiryaevRoberts => f.write_str("shiryaev_roberts"),
            Self::CusumE => f.write_str("cusum_e"),
        }
    }
}
/// Action returned by changepoint drift detectors after processing a baseline observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DriftRecalibrationAction {
    /// No drift alarm; keep the current baseline anchor.
    None,
    /// Drift alarm crossed `1 / alpha_drift`; recalibrate the reference anchor.
    RecalibrateAnchor {
        /// Detector that fired the alarm.
        detector: DriftDetectorKind,
        /// Current detector statistic exceeding `threshold`.
        statistic: f64,
        /// Alarm threshold `1 / alpha_drift`.
        threshold: f64,
        /// Observed baseline ratio `1.0 + rel_shift` (`anchor_ms / ref_ms`).
        observed_ratio: f64,
        /// Concise human-readable explanation of the trigger.
        reason: String,
    },
}
/// Shared configuration for [`ShiryaevRobertsDetector`] and [`CusumEDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DriftDetectorConfig {
    /// Target inverse average run length bound; threshold is `1.0 / alpha_drift` (default `0.02`).
    pub alpha_drift: f64,
    /// Assumed baseline relative standard deviation (`sigma_rel`) for standardizing `rel_shift`.
    pub sigma_rel: f64,
}
impl Default for DriftDetectorConfig {
    fn default() -> Self {
        Self {
            alpha_drift: 0.02,
            sigma_rel: 0.10,
        }
    }
}
impl DriftDetectorConfig {
    /// Returns a sanitized copy with finite, domain-valid parameters.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            alpha_drift: finite_clamp(self.alpha_drift, 1e-9, 0.5, 0.02),
            sigma_rel: positive_or(self.sigma_rel, 0.10),
        }
    }
}
/// Symmetric two-sided sub-Gaussian mixture e-variable over `lambda in [0.35, 0.7, 1.2]`.
/// Strictly satisfies `E_0[e_t] == 1.0` for standard normal standardized shifts `z ~ N(0, 1)`.
#[must_use]
pub fn sub_gaussian_mixture_e_value(rel_shift: f64, sigma_rel: f64) -> f64 {
    if !rel_shift.is_finite() {
        return 1.0;
    }
    let z = (rel_shift / positive_or(sigma_rel, 0.10)).clamp(-MAX_ABS_Z_SCORE, MAX_ABS_Z_SCORE);
    let sum: f64 = DRIFT_MIXTURE_LAMBDAS
        .iter()
        .map(|&l| 0.5 * ((l * z - 0.5 * l * l).exp() + (-l * z - 0.5 * l * l).exp()))
        .sum();
    (sum / DRIFT_MIXTURE_LAMBDAS.len() as f64).clamp(MIN_EVIDENCE, MAX_STEP_E_VALUE)
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct DriftState {
    config: DriftDetectorConfig,
    statistic: f64,
    steps: u64,
    triggers_count: u64,
}
impl DriftState {
    fn new(config: DriftDetectorConfig) -> Self {
        Self {
            config: config.sanitized(),
            statistic: 0.0,
            steps: 0,
            triggers_count: 0,
        }
    }
    fn threshold(&self) -> f64 {
        1.0 / self.config.alpha_drift
    }
    fn observe_anchor_ms(
        &mut self,
        kind: DriftDetectorKind,
        anchor_ms: f64,
        ref_ms: f64,
    ) -> DriftRecalibrationAction {
        if !anchor_ms.is_finite() || !ref_ms.is_finite() {
            return DriftRecalibrationAction::None;
        }
        self.observe_rel_shift(kind, (anchor_ms - ref_ms) / ref_ms.max(MIN_REF_SCALE))
    }
    fn observe_rel_shift(
        &mut self,
        kind: DriftDetectorKind,
        rel_shift: f64,
    ) -> DriftRecalibrationAction {
        if !rel_shift.is_finite() {
            return DriftRecalibrationAction::None;
        }
        let e_val = sub_gaussian_mixture_e_value(rel_shift, self.config.sigma_rel);
        let prior = match kind {
            DriftDetectorKind::ShiryaevRoberts => self.statistic + 1.0,
            DriftDetectorKind::CusumE => self.statistic.max(1.0),
        };
        self.statistic = (prior * e_val).clamp(0.0, MAX_EVIDENCE);
        self.steps += 1;
        let threshold = self.threshold();
        if self.statistic < threshold {
            return DriftRecalibrationAction::None;
        }
        self.triggers_count += 1;
        let ratio = 1.0 + rel_shift;
        let reason = format!(
            "{kind} stat {:.2} >= {threshold:.2} (ratio={ratio:.3}x)",
            self.statistic
        );
        DriftRecalibrationAction::RecalibrateAnchor {
            detector: kind,
            statistic: self.statistic,
            threshold,
            observed_ratio: ratio,
            reason,
        }
    }
}

macro_rules! impl_drift_detector {
    ($name:ident, $kind:expr, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        pub struct $name {
            state: DriftState,
        }
        impl $name {
            /// Creates a new detector initialized at `M_0 = 0.0`.
            #[must_use]
            pub fn new(config: DriftDetectorConfig) -> Self {
                Self {
                    state: DriftState::new(config),
                }
            }
            /// Observes raw baseline anchor and reference latencies in milliseconds.
            pub fn observe_anchor_ms(
                &mut self,
                anchor_ms: f64,
                ref_ms: f64,
            ) -> DriftRecalibrationAction {
                self.state.observe_anchor_ms($kind, anchor_ms, ref_ms)
            }
            /// Observes a relative anchor shift `(anchor_ms - ref_ms) / ref_ms.max(1e-6)`.
            pub fn observe_rel_shift(&mut self, rel_shift: f64) -> DriftRecalibrationAction {
                self.state.observe_rel_shift($kind, rel_shift)
            }
            /// Resets the running statistic to `0.0` after anchor recalibration.
            pub fn reset_after_trigger(&mut self) {
                self.state.statistic = 0.0;
            }
            /// Returns the current detector statistic.
            #[must_use]
            pub fn statistic(&self) -> f64 {
                self.state.statistic
            }
            /// Returns the alarm threshold `1.0 / alpha_drift`.
            #[must_use]
            pub fn threshold(&self) -> f64 {
                self.state.threshold()
            }
            /// Returns the total number of finite observations processed.
            #[must_use]
            pub fn steps(&self) -> u64 {
                self.state.steps
            }
            /// Returns the cumulative number of drift alarms emitted.
            #[must_use]
            pub fn triggers_count(&self) -> u64 {
                self.state.triggers_count
            }
            /// Returns the active sanitized detector configuration.
            #[must_use]
            pub fn config(&self) -> &DriftDetectorConfig {
                &self.state.config
            }
        }
    };
}

impl_drift_detector!(
    ShiryaevRobertsDetector,
    DriftDetectorKind::ShiryaevRoberts,
    "O(1)-state nonparametric Shiryaev-Roberts changepoint e-detector (`M_0 = 0.0`, `ARL >= 50`)."
);
impl_drift_detector!(
    CusumEDetector,
    DriftDetectorKind::CusumE,
    "O(1)-state CUSUM changepoint e-detector (`M_0 = 0.0`, `ARL >= 50`)."
);
fn finite_clamp(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}
fn positive_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() && v > MIN_REF_SCALE {
        v
    } else {
        fallback
    }
}
fn median_positive(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn next_normal(s: &mut u64) -> f64 {
        let mut u = || {
            *s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*s >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
        };
        let (u1, u2) = (u(), u());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    #[test]
    fn evaluator_monitor_stops_and_promotes_early() {
        let cfg = EValuatorConfig {
            alpha_stop: 0.05,
            bet_lambda: 0.8,
            min_steps: 2,
            scale: 1.0,
        };
        let (mut lo, mut hi) = (EValuatorMonitor::new(cfg), EValuatorMonitor::new(cfg));
        let s = (1..=20).find(|_| lo.observe_pair(-0.9) == EValuatorVerdict::EarlyStopReject);
        let p = (1..=20).find(|_| hi.observe_pair(0.95) == EValuatorVerdict::EarlyStopPromote);
        assert!(s.is_some_and(|k| k <= 8) && p.is_some_and(|k| k <= 8));
        assert!(
            lo.current_e_value_futile() >= lo.threshold() && lo.current_e_value_improve() < 1.0
        );
        assert!(
            hi.current_e_value_improve() >= hi.threshold() && hi.current_e_value_futile() < 1.0
        );
        lo.reset();
        assert_eq!((lo.steps(), lo.current_e_value_improve()), (0, 1.0));
        assert_eq!(
            lo.observe_surprise_ratio(f64::NAN),
            EValuatorVerdict::Continue
        );
        assert_eq!(lo.steps(), 0);
        assert_eq!(lo.observe_surprise_ratio(2.0), EValuatorVerdict::Continue);
        assert_eq!(
            lo.observe_surprise_ratio(2.0),
            EValuatorVerdict::EarlyStopPromote
        );
        assert!((lo.current_e_value_improve() * lo.current_e_value_futile() - 1.0).abs() < 1e-9);
    }
    #[test]
    fn drift_detectors_fire_on_shift_and_control_null() {
        let cfg = DriftDetectorConfig::default();
        let (mut sr, mut cs) = (ShiryaevRobertsDetector::new(cfg), CusumEDetector::new(cfg));
        let (mut sa, mut ca) = (
            DriftRecalibrationAction::None,
            DriftRecalibrationAction::None,
        );
        for _ in 0..5 {
            if sa == DriftRecalibrationAction::None {
                sa = sr.observe_anchor_ms(140.0, 100.0);
            }
            if ca == DriftRecalibrationAction::None {
                ca = cs.observe_anchor_ms(140.0, 100.0);
            }
        }
        assert!(
            matches!(sa, DriftRecalibrationAction::RecalibrateAnchor { detector: DriftDetectorKind::ShiryaevRoberts, observed_ratio, .. } if (observed_ratio - 1.4).abs() < 1e-9)
        );
        assert!(
            matches!(ca, DriftRecalibrationAction::RecalibrateAnchor { detector: DriftDetectorKind::CusumE, observed_ratio, .. } if (observed_ratio - 1.4).abs() < 1e-9)
        );
        assert!(sr.steps() <= 3 && cs.steps() <= 3);
        let rt: ShiryaevRobertsDetector =
            serde_json::from_str(&serde_json::to_string(&sr).unwrap()).unwrap();
        assert!((rt.statistic() - sr.statistic()).abs() < 1e-12 && rt.triggers_count() == 1);
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let (mut sn, mut cn, total) = (
            ShiryaevRobertsDetector::new(cfg),
            CusumEDetector::new(cfg),
            2_000usize,
        );
        for _ in 0..total {
            let d = next_normal(&mut rng) * cfg.sigma_rel;
            if sn.observe_rel_shift(d) != DriftRecalibrationAction::None {
                sn.reset_after_trigger();
            }
            if cn.observe_rel_shift(d) != DriftRecalibrationAction::None {
                cn.reset_after_trigger();
            }
        }
        let cap = (total as f64 * cfg.alpha_drift * 1.5) as u64;
        assert!(sn.triggers_count() <= cap && cn.triggers_count() <= cap);
    }
    #[test]
    fn symmetric_abba_block_controls_heavy_tailed_right_skew_null() {
        let cfg = EValuatorConfig {
            alpha_stop: 0.05,
            bet_lambda: 0.6,
            min_steps: 2,
            scale: 1.0,
        };
        // Heavy-tailed right-skewed log-normal null: exp(2.2 * Z) produces extreme outliers.
        let mut rng = 0xD00D_F00D_1234_5678u64;
        let trials = 200usize;
        let blocks = 20usize;
        let false_promotes = (0..trials)
            .filter(|_| {
                let mut mon = EValuatorMonitor::new(cfg);
                (0..blocks).any(|_| {
                    let c1 = (2.2 * next_normal(&mut rng)).exp();
                    let b1 = (2.2 * next_normal(&mut rng)).exp();
                    let c2 = (2.2 * next_normal(&mut rng)).exp();
                    let b2 = (2.2 * next_normal(&mut rng)).exp();
                    mon.observe_symmetric_abba_block(c1, b1, c2, b2, false)
                        == EValuatorVerdict::EarlyStopPromote
                })
            })
            .count();
        let fpr = false_promotes as f64 / trials as f64;
        assert!(
            fpr <= 0.05,
            "heavy-tailed right-skew null false promote rate exceeded 0.05: {fpr:.4}"
        );
        // Verify minimize orientation (lower latency promotes) and non-finite skipping.
        let mut mon_min = EValuatorMonitor::new(cfg);
        assert_eq!(
            mon_min.observe_symmetric_abba_block(f64::NAN, 10.0, 8.0, 10.0, false),
            EValuatorVerdict::Continue
        );
        assert_eq!(mon_min.steps(), 0);
        let promoted = (0..16).any(|_| {
            mon_min.observe_symmetric_abba_block(7.0, 12.0, 7.5, 11.5, false)
                == EValuatorVerdict::EarlyStopPromote
        });
        assert!(promoted, "consistent latency reduction must promote");
    }
    #[test]
    fn symmetric_abba_mixture_clears_elond_and_controls_null() {
        let cfg = EValuatorConfig {
            alpha_stop: 0.05,
            bet_lambda: 0.6,
            min_steps: 2,
            scale: 1.0,
        };
        // Strong consistent gain clears 20.0 within 7 blocks and 45.72+ within 8-10 blocks.
        let mut mon = EValuatorMonitor::new(cfg);
        for _ in 0..7 {
            let _ = mon.observe_symmetric_abba_block_mixture(5.0, 1.0, 5.1, 1.05, true);
        }
        assert!(
            mon.current_e_value_improve() >= 20.0,
            "expected 7 blocks >= 20.0, got {}",
            mon.current_e_value_improve()
        );
        for _ in 0..2 {
            let _ = mon.observe_symmetric_abba_block_mixture(5.0, 1.0, 5.1, 1.05, true);
        }
        assert!(
            mon.current_e_value_improve() >= 45.72,
            "expected 9 blocks >= 45.72, got {}",
            mon.current_e_value_improve()
        );
        mon.reset();
        assert_eq!(mon.mixture_improve, [1.0; 3]);
        assert!(mon.block_diffs.is_empty());

        // Legacy JSON lacking mixture fields must deserialize with unit branch weights.
        let legacy = serde_json::json!({
            "config": cfg,
            "evidence_improve": 1.0,
            "evidence_futile": 1.0,
            "steps": 0,
            "last_verdict": "Continue"
        });
        let restored: EValuatorMonitor = serde_json::from_value(legacy).expect("legacy deser");
        assert_eq!(restored.mixture_improve, [1.0; 3]);
        assert_eq!(restored.mixture_futile, [1.0; 3]);

        // Heavy-tailed right-skewed log-normal null stays strictly below alpha = 0.05.
        let mut rng = 0xD00D_F00D_1234_5678u64;
        let trials = 200usize;
        let false_promotes = (0..trials)
            .filter(|_| {
                let mut m = EValuatorMonitor::new(cfg);
                (0..20).any(|_| {
                    let c1 = (2.2 * next_normal(&mut rng)).exp();
                    let b1 = (2.2 * next_normal(&mut rng)).exp();
                    let c2 = (2.2 * next_normal(&mut rng)).exp();
                    let b2 = (2.2 * next_normal(&mut rng)).exp();
                    m.observe_symmetric_abba_block_mixture(c1, b1, c2, b2, false)
                        == EValuatorVerdict::EarlyStopPromote
                })
            })
            .count();
        let fpr = false_promotes as f64 / trials as f64;
        assert!(
            fpr <= 0.05,
            "mixture heavy-tailed null false promote rate exceeded 0.05: {fpr:.4}"
        );
    }
}
