//! Online false discovery rate (FDR) control for sequential candidate promotions using e-values.
//!
//! Provides:
//! - [`ELondController`] (default): exact online FDR control under arbitrary dependence
//!   (Xu & Ramdas, AISTATS 2024).
//! - [`ELordWealthController`] (optional): alpha-investing wealth controller oriented toward
//!   marginal FDR (mFDR) budgeting while strictly preserving non-negative wealth `W(t) >= 0.0`.

use serde::{Deserialize, Serialize};

const HISTORY_CAPACITY: usize = 32;
const MIN_GAMMA_EXPONENT: f64 = 1.05;
const ZETA_PARTIAL_SUM_TERMS: usize = 2048;
const MIN_ALPHA_T: f64 = 1e-12;
const MAX_CALIBRATED_E_VALUE: f64 = 1e12;
const EXHAUSTED_THRESHOLD: f64 = 1e300;
const EPOCH_FLAT_TOP_MASS: f64 = 0.95;
const EPOCH_OVERFLOW_TAIL_MASS: f64 = 0.05;
const MAX_EPOCH_HORIZON: u64 = 10_000;
/// Default flat-top epoch horizon preventing late-run `alpha_t` starvation.
pub const DEFAULT_EPOCH_HORIZON: u64 = 40;
/// Default admissible calibrator exponent for [`p_value_to_conservative_e_value`].
pub const DEFAULT_CALIBRATOR_KAPPA: f64 = 0.5;

/// Spending schedule mode controlling per-step significance allocation in [`ELondController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ELondMode {
    /// Non-starving flat-top epoch weights (`0.95 / H` for steps `1..=H`, `0.05` convergent tail
    /// if the epoch runs past `H`), strictly satisfying `sum gamma_k <= 1.0` per epoch.
    EpochFlatTop {
        /// Nominal tests per epoch before optional [`ELondController::reset_epoch`] (default `40`).
        epoch_horizon: u64,
    },
    /// Classic Xu & Ramdas (AISTATS 2024) p-series decay `gamma_t = c / t^s`.
    ClassicPowerDecay,
    /// Alpha-investing wealth schedule (`W(t) = W(t-1) - alpha_t + R_t * alpha`, `W(t) >= 0`).
    ELordWealth,
}

fn default_classic_mode() -> ELondMode {
    ELondMode::ClassicPowerDecay
}

fn sanitize_mode(mode: ELondMode) -> ELondMode {
    match mode {
        ELondMode::EpochFlatTop { epoch_horizon } => ELondMode::EpochFlatTop {
            epoch_horizon: epoch_horizon.clamp(1, MAX_EPOCH_HORIZON),
        },
        other => other,
    }
}
/// Recorded outcome of a single sequential online FDR test.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OnlineFdrDecision {
    /// 1-based sequential test index.
    pub step: u64,
    /// Per-step significance budget `alpha_t` allocated to this test.
    pub alpha_t: f64,
    /// Rejection threshold `1 / alpha_t` (or `1e300` when wealth is exhausted).
    pub threshold: f64,
    /// Sanitized observed e-value evaluated at this step.
    pub e_value: f64,
    /// Whether the null hypothesis was rejected (candidate promoted).
    pub rejected: bool,
    /// Cumulative number of discoveries including this step.
    pub discoveries_total: u64,
}
/// Converts a p-value into an admissible e-value via the Vovk-Wang calibrator `kappa * p^(kappa - 1)`.
///
/// For any `kappa` in `(0, 1)`, this integrates to `1.0` over `[0, 1]`, yielding a valid e-variable
/// under any super-uniform null p-value.
#[must_use]
pub fn p_value_to_conservative_e_value(p_value: f64, kappa: f64) -> f64 {
    if p_value.is_nan() || p_value > 1.0 {
        return 0.0;
    }
    if p_value <= 0.0 {
        return MAX_CALIBRATED_E_VALUE;
    }
    let k = if kappa.is_finite() {
        kappa.clamp(1e-3, 0.999)
    } else {
        DEFAULT_CALIBRATOR_KAPPA
    };
    (k * p_value.clamp(1e-300, 1.0).powf(k - 1.0)).clamp(0.0, MAX_CALIBRATED_E_VALUE)
}
/// Converts a p-value into an admissible mixture e-value `0.5 * (0.2 * p^(-0.8) + 0.5 * p^(-0.5))`.
///
/// Equal-weight convex mixture of two Vovk-Wang calibrators (`kappa = 0.2` and `kappa = 0.5`),
/// strictly integrating to `1.0` over `[0, 1]` while achieving stronger power for small p-values
/// than single `kappa = 0.5` calibration.
#[must_use]
pub fn p_value_to_mixture_e_value(p_value: f64) -> f64 {
    if p_value.is_nan() || p_value > 1.0 {
        return 0.0;
    }
    if p_value <= 0.0 {
        return MAX_CALIBRATED_E_VALUE;
    }
    let p = p_value.clamp(1e-300, 1.0);
    (0.5 * (0.2 * p.powf(-0.8) + 0.5 * p.powf(-0.5))).clamp(0.0, MAX_CALIBRATED_E_VALUE)
}
#[must_use]
fn zeta_upper_bound(exponent: f64) -> f64 {
    let s = sanitize_exponent(exponent);
    let partial: f64 = (1..=ZETA_PARTIAL_SUM_TERMS)
        .map(|t| (t as f64).powf(-s))
        .sum();
    (partial + (ZETA_PARTIAL_SUM_TERMS as f64).powf(1.0 - s) / (s - 1.0)) * (1.0 + 1e-12)
}
#[must_use]
fn gamma_weight(step_one_based: u64, exponent: f64, normalizer: f64) -> f64 {
    normalizer * (step_one_based.max(1) as f64).powf(-exponent)
}
fn sanitize_prob(v: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(MIN_ALPHA_T, 0.99)
    } else {
        fallback
    }
}
fn sanitize_exponent(v: f64) -> f64 {
    if v.is_finite() {
        v.max(MIN_GAMMA_EXPONENT)
    } else {
        1.6
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct FdrTracker {
    tests_run: u64,
    discoveries: u64,
    last_alpha_t: f64,
    last_e_value: f64,
    last_rejected: bool,
    history_summary: Vec<OnlineFdrDecision>,
}
impl FdrTracker {
    fn new() -> Self {
        Self {
            tests_run: 0,
            discoveries: 0,
            last_alpha_t: 0.0,
            last_e_value: 0.0,
            last_rejected: false,
            history_summary: Vec::with_capacity(HISTORY_CAPACITY),
        }
    }
    fn record(&mut self, alpha_t: f64, e_value: f64) -> OnlineFdrDecision {
        let threshold = if alpha_t > 0.0 {
            1.0 / alpha_t
        } else {
            EXHAUSTED_THRESHOLD
        };
        let rejected = alpha_t > 0.0 && e_value.is_finite() && e_value >= threshold;
        let sanitized_e = if e_value.is_finite() { e_value } else { 0.0 };
        self.tests_run += 1;
        self.discoveries += u64::from(rejected);
        (self.last_alpha_t, self.last_e_value, self.last_rejected) =
            (alpha_t, sanitized_e, rejected);
        let d = OnlineFdrDecision {
            step: self.tests_run,
            alpha_t,
            threshold,
            e_value: sanitized_e,
            rejected,
            discoveries_total: self.discoveries,
        };
        if self.history_summary.len() >= HISTORY_CAPACITY {
            self.history_summary.remove(0);
        }
        self.history_summary.push(d);
        d
    }
    fn reset(&mut self) {
        (
            self.tests_run,
            self.discoveries,
            self.last_alpha_t,
            self.last_e_value,
            self.last_rejected,
        ) = (0, 0, 0.0, 0.0, false);
        self.history_summary.clear();
    }
    fn rollback_latest_discovery(&mut self) {
        if let Some(last) = self.history_summary.last_mut()
            && last.step == self.tests_run
            && last.rejected
        {
            self.discoveries = self.discoveries.saturating_sub(1);
            self.last_rejected = false;
            last.rejected = false;
            last.discoveries_total = self.discoveries;
        }
    }
}
/// Configuration for [`ELondController`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ELondConfig {
    /// Target exact online FDR level `alpha` in `(0, 1)`.
    pub alpha: f64,
    /// Upper clamp applied to any single-step budget `alpha_t`.
    pub alpha_max: f64,
    /// Convergent p-series decay exponent `s > 1` for `gamma_t = c / t^s`.
    pub gamma_exponent: f64,
    /// Spending schedule mode (defaults to [`ELondMode::ClassicPowerDecay`] for backwards parity;
    /// use [`ELondController::new_epoch_default`] for non-starving `EpochFlatTop { epoch_horizon: 40 }`).
    #[serde(default = "default_classic_mode")]
    pub mode: ELondMode,
}
impl Default for ELondConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            alpha_max: 0.25,
            gamma_exponent: 1.6,
            mode: default_classic_mode(),
        }
    }
}
impl ELondConfig {
    /// Returns a sanitized copy with finite, domain-valid parameters.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            alpha: sanitize_prob(self.alpha, 0.05),
            alpha_max: sanitize_prob(self.alpha_max, 0.25),
            gamma_exponent: sanitize_exponent(self.gamma_exponent),
            mode: sanitize_mode(self.mode),
        }
    }
}
/// Exact online FDR controller under arbitrary dependence (e-LOND, Xu & Ramdas AISTATS 2024),
/// extended with non-starving flat-top epoch weights ([`ELondMode::EpochFlatTop`]) and
/// alpha-investing wealth scheduling ([`ELondMode::ELordWealth`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ELondController {
    config: ELondConfig,
    gamma_normalizer: f64,
    state: FdrTracker,
    #[serde(default)]
    epoch_steps: u64,
    #[serde(default)]
    epoch_index: u64,
    #[serde(default)]
    wealth: Option<f64>,
}
impl ELondController {
    /// Creates a new e-LOND controller with an analytically bounded p-series normalizer.
    #[must_use]
    pub fn new(config: ELondConfig) -> Self {
        let cfg = config.sanitized();
        let initial_wealth = matches!(cfg.mode, ELondMode::ELordWealth).then_some(0.5 * cfg.alpha);
        Self {
            config: cfg,
            gamma_normalizer: 1.0 / zeta_upper_bound(cfg.gamma_exponent),
            state: FdrTracker::new(),
            epoch_steps: 0,
            epoch_index: 0,
            wealth: initial_wealth,
        }
    }
    /// Creates an e-LOND controller defaulting to non-starving
    /// [`ELondMode::EpochFlatTop`] with `epoch_horizon = 40`.
    #[must_use]
    pub fn new_epoch_default(mut config: ELondConfig) -> Self {
        config.mode = ELondMode::EpochFlatTop {
            epoch_horizon: DEFAULT_EPOCH_HORIZON,
        };
        Self::new(config)
    }
    /// Returns the currently active spending schedule mode.
    #[must_use]
    pub const fn mode(&self) -> ELondMode {
        self.config.mode
    }
    /// Switches the spending schedule mode cleanly without clearing cumulative history.
    pub fn set_mode(&mut self, mode: ELondMode) {
        self.config.mode = sanitize_mode(mode);
        if matches!(self.config.mode, ELondMode::ELordWealth) && self.wealth.is_none() {
            self.wealth = Some(0.5 * self.config.alpha);
        }
    }
    /// Starts a fresh flat-top epoch (resetting `epoch_steps = 0`) while preserving cumulative
    /// `tests_run`, `discoveries`, and decision history.
    pub fn reset_epoch(&mut self) {
        self.epoch_steps = 0;
        self.epoch_index = self.epoch_index.saturating_add(1);
        if matches!(self.config.mode, ELondMode::ELordWealth) {
            let floor = 0.5 * self.config.alpha;
            self.wealth = Some(self.wealth.unwrap_or(floor).max(floor));
        }
    }
    /// Returns the number of tests run within the current epoch.
    #[must_use]
    pub const fn epoch_steps(&self) -> u64 {
        self.epoch_steps
    }
    /// Returns the zero-based epoch counter incremented by [`Self::reset_epoch`].
    #[must_use]
    pub const fn epoch_index(&self) -> u64 {
        self.epoch_index
    }
    /// Returns the significance budget `alpha_t` that will be assigned to the next test.
    #[must_use]
    pub fn next_alpha_threshold(&self) -> f64 {
        match self.config.mode {
            ELondMode::ClassicPowerDecay => {
                let g = gamma_weight(
                    self.state.tests_run + 1,
                    self.config.gamma_exponent,
                    self.gamma_normalizer,
                );
                (self.config.alpha * g * (self.state.discoveries as f64 + 1.0))
                    .clamp(MIN_ALPHA_T, self.config.alpha_max)
            }
            ELondMode::EpochFlatTop { epoch_horizon } => {
                let h = epoch_horizon.clamp(1, MAX_EPOCH_HORIZON);
                let step = self.epoch_steps + 1;
                let g = if step <= h {
                    EPOCH_FLAT_TOP_MASS / (h as f64)
                } else {
                    EPOCH_OVERFLOW_TAIL_MASS
                        * gamma_weight(step - h, self.config.gamma_exponent, self.gamma_normalizer)
                };
                (self.config.alpha * g * (self.state.discoveries as f64 + 1.0))
                    .clamp(MIN_ALPHA_T, self.config.alpha_max)
            }
            ELondMode::ELordWealth => {
                let w = self.wealth.unwrap_or(0.5 * self.config.alpha);
                if w <= 0.0 {
                    return 0.0;
                }
                let spend = (w * 0.15).min(w * 0.5);
                spend.clamp(0.0, self.config.alpha_max)
            }
        }
    }
    /// Returns the rejection threshold `1 / alpha_t` required for the next sequential test.
    #[must_use]
    pub fn next_e_threshold(&self) -> f64 {
        let alpha_t = self.next_alpha_threshold();
        if alpha_t > 0.0 {
            1.0 / alpha_t
        } else {
            EXHAUSTED_THRESHOLD
        }
    }
    /// Evaluates one sequential e-value against the active rejection rule `e_t >= 1 / alpha_t`.
    pub fn test_e_value(&mut self, e_value: f64) -> OnlineFdrDecision {
        let alpha_t = self.next_alpha_threshold();
        let decision = self.state.record(alpha_t, e_value);
        self.epoch_steps = self.epoch_steps.saturating_add(1);
        if matches!(self.config.mode, ELondMode::ELordWealth) {
            let cur = self.wealth.unwrap_or(0.5 * self.config.alpha);
            let reward = if decision.rejected {
                self.config.alpha
            } else {
                0.0
            };
            self.wealth = Some((cur - alpha_t + reward).max(0.0));
        }
        decision
    }
    /// Calibrates a p-value via [`p_value_to_conservative_e_value`] and tests it with e-LOND.
    pub fn test_p_value_calibrated(&mut self, p_value: f64, kappa: f64) -> OnlineFdrDecision {
        self.test_e_value(p_value_to_conservative_e_value(p_value, kappa))
    }
    /// Rolls back the latest recorded discovery when a post-hoc acceptance gate vetoes promotion.
    ///
    /// Leaves `tests_run` intact so future `gamma_t` spending weights remain conservative and valid.
    pub fn rollback_discovery(&mut self) {
        let had_rejected = self.state.last_rejected;
        self.state.rollback_latest_discovery();
        if had_rejected
            && !self.state.last_rejected
            && matches!(self.config.mode, ELondMode::ELordWealth)
            && let Some(cur) = self.wealth
        {
            self.wealth = Some((cur - self.config.alpha).max(0.0));
        }
    }
    /// Resets sequential test counts, epoch progress, wealth, and decision history back to step zero.
    pub fn reset(&mut self) {
        self.state.reset();
        self.epoch_steps = 0;
        self.epoch_index = 0;
        if matches!(self.config.mode, ELondMode::ELordWealth) {
            self.wealth = Some(0.5 * self.config.alpha);
        }
    }
}
/// Configuration for the optional mFDR-oriented [`ELordWealthController`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ELordWealthConfig {
    /// Target significance level `alpha` in `(0, 1)`.
    pub alpha: f64,
    /// Initial wealth fraction `w_0 = initial_wealth_fraction * alpha`.
    pub initial_wealth_fraction: f64,
    /// Maximum fraction of current wealth spendable at one step.
    pub max_spend_fraction: f64,
    /// Wealth earned per discovery `b_t` (`None` defaults to `alpha`).
    pub reward_per_discovery: Option<f64>,
    /// Upper clamp applied to any single-step budget `alpha_t`.
    pub alpha_max: f64,
    /// Convergent p-series decay exponent `s > 1` for spending weights.
    pub gamma_exponent: f64,
}
impl Default for ELordWealthConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            initial_wealth_fraction: 0.5,
            max_spend_fraction: 0.5,
            reward_per_discovery: None,
            alpha_max: 0.25,
            gamma_exponent: 1.6,
        }
    }
}
impl ELordWealthConfig {
    /// Returns a sanitized copy with finite, domain-valid parameters.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let clamp_frac = |v: f64| {
            if v.is_finite() {
                v.clamp(0.01, 1.0)
            } else {
                0.5
            }
        };
        Self {
            alpha: sanitize_prob(self.alpha, 0.05),
            initial_wealth_fraction: clamp_frac(self.initial_wealth_fraction),
            max_spend_fraction: clamp_frac(self.max_spend_fraction),
            reward_per_discovery: self
                .reward_per_discovery
                .filter(|v| v.is_finite() && *v >= 0.0),
            alpha_max: sanitize_prob(self.alpha_max, 0.25),
            gamma_exponent: sanitize_exponent(self.gamma_exponent),
        }
    }
}
/// Optional mFDR-oriented alpha-investing wealth controller (`W(t) = W(t-1) - alpha_t + R_t * b_t`).
///
/// Strictly preserves `W(t) >= 0.0`. Prefer [`ELondController`] for exact arbitrary-dependence FDR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ELordWealthController {
    config: ELordWealthConfig,
    gamma_normalizer: f64,
    initial_wealth: f64,
    wealth: f64,
    state: FdrTracker,
}
impl ELordWealthController {
    /// Creates a new wealth controller starting at `W(0) = initial_wealth_fraction * alpha`.
    #[must_use]
    pub fn new(config: ELordWealthConfig) -> Self {
        let cfg = config.sanitized();
        let initial_wealth = cfg.initial_wealth_fraction * cfg.alpha;
        Self {
            config: cfg,
            gamma_normalizer: 1.0 / zeta_upper_bound(cfg.gamma_exponent),
            initial_wealth,
            wealth: initial_wealth,
            state: FdrTracker::new(),
        }
    }
    /// Returns the significance budget `alpha_t` available for the next test.
    #[must_use]
    pub fn next_alpha_threshold(&self) -> f64 {
        if self.wealth <= 0.0 {
            return 0.0;
        }
        let g = gamma_weight(
            self.state.tests_run + 1,
            self.config.gamma_exponent,
            self.gamma_normalizer,
        );
        let target = self.initial_wealth * g * (self.state.discoveries as f64 + 1.0);
        let spend_cap = (self.wealth * self.config.max_spend_fraction).min(self.wealth);
        target.min(spend_cap).clamp(0.0, self.config.alpha_max)
    }
    /// Evaluates one sequential e-value and updates alpha-investing wealth.
    pub fn test_e_value(&mut self, e_value: f64) -> OnlineFdrDecision {
        let alpha_t = self.next_alpha_threshold();
        let decision = self.state.record(alpha_t, e_value);
        let reward = if decision.rejected {
            self.config
                .reward_per_discovery
                .unwrap_or(self.config.alpha)
        } else {
            0.0
        };
        self.wealth = (self.wealth - alpha_t + reward).max(0.0);
        decision
    }
    /// Returns the remaining non-negative alpha-investing wealth `W(t)`.
    #[must_use]
    pub fn wealth(&self) -> f64 {
        self.wealth
    }
    /// Resets wealth back to `W(0)` and clears counts and history.
    pub fn reset(&mut self) {
        self.wealth = self.initial_wealth;
        self.state.reset();
    }
}

macro_rules! impl_fdr_accessors {
    ($name:ty, $cfg:ty) => {
        impl $name {
            /// Returns the active sanitized controller configuration.
            #[must_use]
            pub fn config(&self) -> &$cfg {
                &self.config
            }
            /// Returns the total number of tests evaluated so far.
            #[must_use]
            pub fn tests_run(&self) -> u64 {
                self.state.tests_run
            }
            /// Returns the cumulative number of rejected nulls (discoveries).
            #[must_use]
            pub fn discoveries(&self) -> u64 {
                self.state.discoveries
            }
            /// Returns the `alpha_t` allocated on the most recent test (`0.0` before step 1).
            #[must_use]
            pub fn last_alpha_t(&self) -> f64 {
                self.state.last_alpha_t
            }
            /// Returns the sanitized e-value evaluated on the most recent test.
            #[must_use]
            pub fn last_e_value(&self) -> f64 {
                self.state.last_e_value
            }
            /// Returns whether the most recent test rejected the null hypothesis.
            #[must_use]
            pub fn last_rejected(&self) -> bool {
                self.state.last_rejected
            }
            /// Returns the bounded ring of up to the last 32 decisions.
            #[must_use]
            pub fn history_summary(&self) -> &[OnlineFdrDecision] {
                &self.state.history_summary
            }
        }
    };
}
impl_fdr_accessors!(ELondController, ELondConfig);
impl_fdr_accessors!(ELordWealthController, ELordWealthConfig);
#[cfg(test)]
mod tests {
    use super::*;
    fn next_normal(state: &mut u64) -> f64 {
        let mut u = || {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*state >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
        };
        let (u1, u2) = (u(), u());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    fn normal_cdf(x: f64) -> f64 {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let z = x.abs() * std::f64::consts::FRAC_1_SQRT_2;
        let t = 1.0 / (1.0 + 0.3275911 * z);
        let p = ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592;
        0.5 * (1.0 + sign * (1.0 - p * t * (-z * z).exp()))
    }
    #[test]
    fn calibrator_wealth_and_fdr_properties() {
        let norm = 1.0 / zeta_upper_bound(1.6);
        let total: f64 = (1..=1_000_000u64).map(|t| gamma_weight(t, 1.6, norm)).sum();
        assert!((0.98..=1.0).contains(&total), "gamma sum={total}");
        assert_eq!(p_value_to_conservative_e_value(f64::NAN, 0.5), 0.0);
        assert_eq!(
            p_value_to_conservative_e_value(0.0, 0.5),
            MAX_CALIBRATED_E_VALUE
        );
        assert!((p_value_to_conservative_e_value(0.01, 0.5) - 5.0).abs() < 1e-9);

        let mut lord = ELordWealthController::new(ELordWealthConfig {
            max_spend_fraction: 0.9,
            reward_per_discovery: Some(0.05),
            ..ELordWealthConfig::default()
        });
        for _ in 0..200 {
            assert!(!lord.test_e_value(0.5).rejected && lord.wealth() >= 0.0);
        }
        assert!(lord.test_e_value(1e9).rejected || lord.next_alpha_threshold() == 0.0);
        assert!(lord.wealth() >= 0.0);
        lord.reset();
        assert!((lord.wealth() - 0.025).abs() < 1e-12);
    }
    #[test]
    fn e_lond_ring_scaling_and_correlated_null_fdr() {
        let mut ctrl = ELondController::new(ELondConfig::default());
        assert!(
            !ctrl
                .test_e_value(1.0 / ctrl.next_alpha_threshold() - 1e-6)
                .rejected
        );
        assert!(
            ctrl.test_e_value(1.0 / ctrl.next_alpha_threshold() + 1.0)
                .rejected
                && ctrl.discoveries() == 1
        );
        let mut base = ELondController::new(ELondConfig::default());
        assert!(!base.test_e_value(0.5).rejected && !base.test_e_value(0.5).rejected);
        assert!(
            ctrl.next_alpha_threshold() > base.next_alpha_threshold()
                && ctrl.next_alpha_threshold() <= 0.25
        );
        let rt: ELondController =
            serde_json::from_str(&serde_json::to_string(&ctrl).unwrap()).unwrap();
        assert_eq!(
            (rt.tests_run(), rt.discoveries(), rt.history_summary()),
            (ctrl.tests_run(), ctrl.discoveries(), ctrl.history_summary())
        );
        assert!((rt.gamma_normalizer - ctrl.gamma_normalizer).abs() < 1e-15);
        for i in 0..45u64 {
            let p = if i % 5 == 0 { 0.0001 } else { 0.8 };
            assert_eq!(
                base.test_p_value_calibrated(p, DEFAULT_CALIBRATOR_KAPPA)
                    .step,
                i + 3
            );
        }
        assert_eq!(
            (base.tests_run(), base.history_summary().len()),
            (47, HISTORY_CAPACITY)
        );
        let (mut rng, trials, steps, ws, wl) = (
            0xCAFE_BABE_DEAD_BEEFu64,
            200usize,
            40usize,
            0.5f64.sqrt(),
            0.5f64.sqrt(),
        );
        let fd = (0..trials)
            .filter(|_| {
                let (mut c, zs) = (
                    ELondController::new(ELondConfig::default()),
                    next_normal(&mut rng),
                );
                (0..steps).any(|_| {
                    c.test_e_value(p_value_to_conservative_e_value(
                        normal_cdf(ws * zs + wl * next_normal(&mut rng)),
                        0.5,
                    ))
                    .rejected
                })
            })
            .count();
        assert!(
            (fd as f64 / trials as f64) <= 0.05,
            "correlated-null FDR={}",
            fd as f64 / trials as f64
        );
    }
    #[test]
    fn mixture_e_value_integrates_to_one_and_is_monotone() {
        assert_eq!(p_value_to_mixture_e_value(f64::NAN), 0.0);
        assert_eq!(p_value_to_mixture_e_value(1.1), 0.0);
        assert_eq!(p_value_to_mixture_e_value(0.0), MAX_CALIBRATED_E_VALUE);
        assert!((p_value_to_mixture_e_value(1.0) - 0.35).abs() < 1e-12);
        // Integrate via substitution p = u^10, dp = 10 * u^9 du over u in [0, 1] so the
        // p^(-0.8) singularity at p -> 0 becomes smooth and bounded.
        let n = 10_000usize;
        let du = 1.0 / n as f64;
        let integral: f64 = (0..n)
            .map(|i| {
                let u = (i as f64 + 0.5) * du;
                let p = u.powi(10);
                p_value_to_mixture_e_value(p) * 10.0 * u.powi(9) * du
            })
            .sum();
        assert!(
            (0.99..=1.0 + 1e-2).contains(&integral),
            "mixture calibrator integral={integral}"
        );
        let grid = [1e-6, 1e-4, 4.1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0];
        for pair in grid.windows(2) {
            assert!(
                p_value_to_mixture_e_value(pair[0]) > p_value_to_mixture_e_value(pair[1]),
                "not strictly decreasing across {pair:?}"
            );
        }
        let e_small = p_value_to_mixture_e_value(4.1e-4);
        assert!(
            e_small >= 45.7 && e_small > p_value_to_conservative_e_value(4.1e-4, 0.5),
            "expected stronger small-p e-value at 4.1e-4, got {e_small}"
        );
    }
    #[test]
    fn next_e_threshold_tracks_reciprocal_alpha_t() {
        let mut ctrl = ELondController::new(ELondConfig::default());
        for _ in 0..8 {
            let expected = 1.0 / ctrl.next_alpha_threshold();
            assert!((ctrl.next_e_threshold() - expected).abs() < 1e-12);
            let _ = ctrl.test_e_value(0.5);
        }
        let thr_before_disc = ctrl.next_e_threshold();
        let _ = ctrl.test_e_value(thr_before_disc + 1.0);
        assert!(ctrl.discoveries() == 1);
        assert!((ctrl.next_e_threshold() - 1.0 / ctrl.next_alpha_threshold()).abs() < 1e-12);
    }
    #[test]
    fn rollback_discovery_reverts_only_latest_rejected_step() {
        let mut ctrl = ELondController::new(ELondConfig::default());
        ctrl.rollback_discovery();
        assert_eq!((ctrl.tests_run(), ctrl.discoveries()), (0, 0));

        let thr1 = ctrl.next_e_threshold();
        let d1 = ctrl.test_e_value(thr1 + 1.0);
        assert!(d1.rejected && ctrl.discoveries() == 1);
        ctrl.rollback_discovery();
        assert_eq!(ctrl.tests_run(), 1);
        assert_eq!(ctrl.discoveries(), 0);
        assert!(!ctrl.last_rejected());
        assert!(!ctrl.history_summary()[0].rejected);
        assert_eq!(ctrl.history_summary()[0].discoveries_total, 0);
        // Calling rollback a second time must be a safe no-op.
        ctrl.rollback_discovery();
        assert_eq!(ctrl.discoveries(), 0);

        // Genuine discovery followed by non-discovery must NOT roll back the earlier discovery.
        let thr2 = ctrl.next_e_threshold();
        assert!(ctrl.test_e_value(thr2 + 1.0).rejected && ctrl.discoveries() == 1);
        assert!(!ctrl.test_e_value(0.5).rejected && ctrl.discoveries() == 1);
        ctrl.rollback_discovery();
        assert_eq!(ctrl.discoveries(), 1);
    }
}
