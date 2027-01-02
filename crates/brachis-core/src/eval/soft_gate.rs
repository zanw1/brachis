//! Takahama-Sakai dynamic `epsilon_t` soft-constraint gating with signed physical margins.
//!
//! Replaces brittle binary rejections on soft metrics (`guard_metrics`, AST growth, hot local
//! slots, compile tax, latency/memory budgets) with continuous violation accounting:
//!
//! - `phi(x) = sum_j w_j * max(0, g_j(x))`
//! - Self-calibrated `epsilon_0 = phi(x_(theta))` at quantile `theta` (default `0.20`)
//! - Annealed `epsilon_t = epsilon_0 * (1 - t / T_c)^c_p` (default `T_c = 0.7 * T_max`, `c_p = 3.0`),
//!   with a smooth cubic transition on `[smooth_transition_ratio * T_c, T_c]` (default `0.95 * T_c`)
//!   and `0.0` for all `t >= T_c`
//! - 3-step epsilon-lexicographic comparison for island admission and parent competition.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

/// Default calibration quantile `theta` selecting `epsilon_0 = phi(x_(theta))`.
pub const DEFAULT_SOFT_GATE_THETA: f64 = 0.20;
/// Default polynomial annealing exponent `c_p`.
pub const DEFAULT_SOFT_GATE_CP: f64 = 3.0;
/// Default cutoff fraction `T_c / T_max` after which `epsilon_t == 0.0`.
pub const DEFAULT_SOFT_GATE_TC_RATIO: f64 = 0.70;
/// Default fraction of `T_c` where smooth transition to `0.0` begins (`0.95 * T_c`).
pub const DEFAULT_SOFT_GATE_SMOOTH_RATIO: f64 = 0.95;

/// Direction of a physical soft-constraint inequality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintDirection {
    /// Satisfied when `observed <= budget` (`g(x) = observed - budget`).
    #[default]
    UpperBound,
    /// Satisfied when `observed >= budget` (`g(x) = budget - observed`).
    LowerBound,
}

/// Signed physical margin for one soft constraint `j`.
///
/// Positive margins denote remaining headroom inside the budget; negative margins denote
/// constraint violation magnitude.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignedMargin {
    /// Stable constraint identifier (e.g., `"ast_growth"`, `"hot_local_slots"`, `"guard:rss_mb"`).
    pub name: String,
    /// Observed physical or normalized value.
    pub observed: f64,
    /// Active soft budget threshold.
    pub budget: f64,
    /// Non-negative penalty weight `w_j` used in `phi(x)`.
    pub weight: f64,
    /// Whether the constraint enforces an upper or lower bound.
    pub direction: ConstraintDirection,
    /// Human-readable unit label (e.g., `"ratio"`, `"slots"`, `"ms"`, `"bytes"`).
    #[serde(default)]
    pub unit: String,
}

impl SignedMargin {
    /// Constructs a new [`SignedMargin`] with non-negative sanitized weight.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        observed: f64,
        budget: f64,
        weight: f64,
        direction: ConstraintDirection,
        unit: impl Into<String>,
    ) -> Self {
        let w = if weight.is_finite() && weight >= 0.0 {
            weight
        } else {
            1.0
        };
        Self {
            name: name.into(),
            observed,
            budget,
            weight: w,
            direction,
            unit: unit.into(),
        }
    }

    /// Returns the signed headroom (`>= 0.0` when satisfied, `< 0.0` when violated).
    #[must_use]
    pub fn signed_margin(&self) -> f64 {
        if !self.observed.is_finite() || !self.budget.is_finite() {
            return f64::NEG_INFINITY;
        }
        match self.direction {
            ConstraintDirection::UpperBound => self.budget - self.observed,
            ConstraintDirection::LowerBound => self.observed - self.budget,
        }
    }

    /// Returns the raw non-negative violation `max(0, g_j(x))`.
    #[must_use]
    pub fn violation(&self) -> f64 {
        let m = self.signed_margin();
        if m.is_nan() {
            1.0
        } else if m.is_infinite() {
            if m.is_sign_negative() { 1e6 } else { 0.0 }
        } else {
            (-m).max(0.0)
        }
    }

    /// Returns the weighted contribution `w_j * max(0, g_j(x))` to total violation `phi(x)`.
    #[must_use]
    pub fn weighted_violation(&self) -> f64 {
        if !self.weight.is_finite() || self.weight <= 0.0 {
            return 0.0;
        }
        self.weight * self.violation()
    }

    /// Returns `true` when the constraint is currently satisfied (`signed_margin >= 0.0`).
    #[must_use]
    pub fn is_satisfied(&self) -> bool {
        self.signed_margin() >= 0.0
    }
}

/// Computes total weighted constraint violation `phi(x) = sum_j w_j * max(0, g_j(x))`.
#[must_use]
pub fn total_violation(margins: &[SignedMargin]) -> f64 {
    let sum: f64 = margins
        .iter()
        .map(SignedMargin::weighted_violation)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .sum();
    if sum == 0.0 || !sum.is_finite() {
        0.0
    } else {
        sum
    }
}

/// Builds a normalized [`SignedMargin`] for a secondary `guard_metrics` regression constraint.
#[must_use]
pub fn margin_guard_metric(metric: &str, relative_regression: f64, tolerance: f64) -> SignedMargin {
    SignedMargin::new(
        format!("guard:{metric}"),
        relative_regression,
        tolerance.max(0.0),
        2.0,
        ConstraintDirection::UpperBound,
        "ratio",
    )
}

/// Builds a normalized [`SignedMargin`] for relative AST token growth over parent/reference.
#[must_use]
pub fn margin_ast_growth(ast_growth_ratio: f64, max_ast_bloat_ratio: f64) -> SignedMargin {
    SignedMargin::new(
        "ast_growth",
        ast_growth_ratio,
        max_ast_bloat_ratio.max(0.0),
        1.0,
        ConstraintDirection::UpperBound,
        "ratio",
    )
}

/// Builds a normalized [`SignedMargin`] for inner-loop hot local slot pressure.
#[must_use]
pub fn margin_hot_local_slots(observed_slots: usize, budget_slots: usize) -> SignedMargin {
    let denom = budget_slots.max(1) as f64;
    SignedMargin::new(
        "hot_local_slots",
        observed_slots as f64 / denom,
        1.0,
        0.5,
        ConstraintDirection::UpperBound,
        "normalized_slots",
    )
}

/// Builds a function-labeled normalized [`SignedMargin`] for inner-loop hot local slot pressure.
#[must_use]
pub fn margin_hot_local_slots_for(
    function_name: &str,
    observed_slots: usize,
    budget_slots: usize,
) -> SignedMargin {
    let denom = budget_slots.max(1) as f64;
    SignedMargin::new(
        format!("hot_local_slots:{function_name}"),
        observed_slots as f64 / denom,
        1.0,
        0.5,
        ConstraintDirection::UpperBound,
        "normalized_slots",
    )
}

/// Builds a normalized [`SignedMargin`] for compile-tax source-byte or millisecond budget.
#[must_use]
pub fn margin_compile_tax(observed: f64, budget: f64, unit: &str) -> SignedMargin {
    let denom = budget.abs().max(1.0);
    SignedMargin::new(
        "compile_tax",
        observed / denom,
        1.0,
        0.75,
        ConstraintDirection::UpperBound,
        unit,
    )
}

/// Builds a normalized [`SignedMargin`] for runtime latency budget.
#[must_use]
pub fn margin_latency_budget(observed_ms: f64, budget_ms: f64) -> SignedMargin {
    let denom = budget_ms.abs().max(1.0);
    SignedMargin::new(
        "latency_budget",
        observed_ms / denom,
        1.0,
        1.0,
        ConstraintDirection::UpperBound,
        "ms_ratio",
    )
}

/// Builds a normalized [`SignedMargin`] for peak memory budget.
#[must_use]
pub fn margin_memory_budget(observed_mb: f64, budget_mb: f64) -> SignedMargin {
    let denom = budget_mb.abs().max(1.0);
    SignedMargin::new(
        "memory_budget",
        observed_mb / denom,
        1.0,
        1.0,
        ConstraintDirection::UpperBound,
        "mb_ratio",
    )
}

/// Configuration for Takahama-Sakai dynamic `epsilon_t` soft-constraint annealing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoftGateConfig {
    /// Enables dynamic `epsilon_t` relaxation for stepping-stone and island admission.
    pub enabled: bool,
    /// Quantile `theta in (0, 1)` used to self-calibrate `epsilon_0 = phi(x_(theta))`.
    pub theta: f64,
    /// Polynomial decay exponent `c_p > 0` in `epsilon_0 * (1 - t / T_c)^c_p`.
    pub cp: f64,
    /// Fraction of `T_max` defining cutoff generation `T_c = tc_ratio * T_max`.
    pub tc_ratio: f64,
    /// Fraction of `T_c` where smooth cubic fade to `0.0` begins (default `0.95`).
    pub smooth_transition_ratio: f64,
}

impl Default for SoftGateConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            theta: DEFAULT_SOFT_GATE_THETA,
            cp: DEFAULT_SOFT_GATE_CP,
            tc_ratio: DEFAULT_SOFT_GATE_TC_RATIO,
            smooth_transition_ratio: DEFAULT_SOFT_GATE_SMOOTH_RATIO,
        }
    }
}

impl SoftGateConfig {
    /// Validates domain bounds for TOML and runtime configuration checks.
    pub fn validate(&self) -> Result<(), String> {
        if !self.theta.is_finite() || self.theta <= 0.0 || self.theta >= 1.0 {
            return Err("metrology.soft_gate.theta must be finite within (0.0, 1.0)".to_owned());
        }
        if !self.cp.is_finite() || self.cp <= 0.0 || self.cp > 20.0 {
            return Err("metrology.soft_gate.cp must be finite within (0.0, 20.0]".to_owned());
        }
        if !self.tc_ratio.is_finite() || self.tc_ratio <= 0.0 || self.tc_ratio > 1.0 {
            return Err("metrology.soft_gate.tc_ratio must be finite within (0.0, 1.0]".to_owned());
        }
        if !self.smooth_transition_ratio.is_finite()
            || self.smooth_transition_ratio <= 0.0
            || self.smooth_transition_ratio >= 1.0
        {
            return Err(
                "metrology.soft_gate.smooth_transition_ratio must be finite within (0.0, 1.0)"
                    .to_owned(),
            );
        }
        Ok(())
    }

    /// Returns a sanitized copy with safe defaults replacing any invalid values.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let clamp = |v: f64, lo: f64, hi: f64, fb: f64| {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        Self {
            enabled: self.enabled,
            theta: clamp(self.theta, 0.01, 0.99, DEFAULT_SOFT_GATE_THETA),
            cp: clamp(self.cp, 0.1, 20.0, DEFAULT_SOFT_GATE_CP),
            tc_ratio: clamp(self.tc_ratio, 0.05, 1.0, DEFAULT_SOFT_GATE_TC_RATIO),
            smooth_transition_ratio: clamp(
                self.smooth_transition_ratio,
                0.50,
                0.999,
                DEFAULT_SOFT_GATE_SMOOTH_RATIO,
            ),
        }
    }
}

/// Minimum initial population violations recorded before auto-calibrating `epsilon_0`.
const MIN_AUTO_CALIBRATION_SAMPLES: usize = 5;
/// Cap on buffered initial-population violations retained in persisted state.
const MAX_CALIBRATION_BUFFER: usize = 64;

/// Stateful, serializable Takahama-Sakai `epsilon_t` annealing schedule persisted per run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EpsilonSchedule {
    /// Self-calibrated initial threshold `epsilon_0 = phi(x_(theta))`.
    pub epsilon_0: Option<f64>,
    /// Most recently computed threshold `epsilon_t`.
    pub current_epsilon: f64,
    /// Number of initial violation samples used to calibrate `epsilon_0`.
    pub calibrated_samples: usize,
    /// Early violation samples collected prior to locking `epsilon_0`.
    pub calibration_buffer: Vec<f64>,
}

impl EpsilonSchedule {
    /// Creates an uncalibrated schedule ready to learn `epsilon_0` from the initial population.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes and locks `epsilon_0 = phi(x_(theta))` from `violations` sorted ascending.
    pub fn calibrate_from_violations(&mut self, violations: &[f64], theta: f64) -> f64 {
        let mut finite: Vec<f64> = violations
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .collect();
        if finite.is_empty() {
            self.epsilon_0 = Some(0.0);
            self.current_epsilon = 0.0;
            self.calibrated_samples = 0;
            return 0.0;
        }
        finite.sort_by(f64::total_cmp);
        let q = if theta.is_finite() {
            theta.clamp(0.01, 0.99)
        } else {
            DEFAULT_SOFT_GATE_THETA
        };
        let idx = (((finite.len() - 1) as f64) * q).round() as usize;
        let eps0 = finite[idx.min(finite.len() - 1)];
        self.epsilon_0 = Some(eps0);
        self.current_epsilon = eps0;
        self.calibrated_samples = finite.len();
        eps0
    }

    /// Records one observed violation `phi(x)` during early search and auto-calibrates
    /// `epsilon_0` once [`MIN_AUTO_CALIBRATION_SAMPLES`] observations are buffered.
    pub fn observe_violation(&mut self, phi: f64, cfg: &SoftGateConfig) {
        if !phi.is_finite() || phi < 0.0 {
            return;
        }
        if self.epsilon_0.is_none() {
            if self.calibration_buffer.len() < MAX_CALIBRATION_BUFFER {
                self.calibration_buffer.push(phi);
            }
            if self.calibration_buffer.len() >= MIN_AUTO_CALIBRATION_SAMPLES {
                let buf = self.calibration_buffer.clone();
                let _eps0 = self.calibrate_from_violations(&buf, cfg.theta);
            }
        }
    }

    /// Evaluates `epsilon_t` at generation `t` out of `t_max` without mutating state.
    #[must_use]
    pub fn epsilon_at(&self, t: u64, t_max: u64, cfg: &SoftGateConfig) -> f64 {
        let s = cfg.sanitized();
        if !s.enabled || t_max == 0 {
            return 0.0;
        }
        let eps0 = self.epsilon_0.unwrap_or_else(|| {
            if self.calibration_buffer.is_empty() {
                0.0
            } else {
                let mut sorted = self.calibration_buffer.clone();
                sorted.sort_by(f64::total_cmp);
                let idx = (((sorted.len() - 1) as f64) * s.theta).round() as usize;
                sorted[idx.min(sorted.len() - 1)]
            }
        });
        if !eps0.is_finite() || eps0 <= 0.0 {
            return 0.0;
        }
        let t_c = (s.tc_ratio * (t_max as f64)).max(1.0);
        let tf = t as f64;
        if tf >= t_c {
            return 0.0;
        }
        let t_s = s.smooth_transition_ratio * t_c;
        if tf <= t_s {
            eps0 * (1.0 - tf / t_c).powf(s.cp)
        } else {
            // Smooth cubic Hermite fade from `epsilon(0.95 * T_c)` down to `0.0` at `T_c`.
            let eps_s = eps0 * (1.0 - t_s / t_c).powf(s.cp);
            let span = (t_c - t_s).max(1e-12);
            let u = ((tf - t_s) / span).clamp(0.0, 1.0);
            let fade = 1.0 - (3.0 * u * u - 2.0 * u * u * u);
            (eps_s * fade).max(0.0)
        }
    }

    /// Computes and stores `current_epsilon` for iteration `t` of `t_max`.
    pub fn step(&mut self, t: u64, t_max: u64, cfg: &SoftGateConfig) -> f64 {
        let eps = self.epsilon_at(t, t_max, cfg);
        self.current_epsilon = eps;
        eps
    }
}

/// Fitness + total soft-violation pair used in 3-step epsilon-lexicographic comparison.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EpsilonCandidate {
    /// Objective fitness (higher is better).
    pub fitness: f64,
    /// Total soft-constraint violation `phi(x) >= 0.0`.
    pub phi: f64,
}

/// Compares candidate `a` against candidate `b` using Takahama-Sakai's 3-step
/// epsilon-lexicographic ordering (`Ordering::Greater` means `a` beats `b`):
///
/// 1. If both `a.phi <= epsilon_t` and `b.phi <= epsilon_t`, or `a.phi == b.phi`:
///    compare by fitness (higher is better).
/// 2. Otherwise compare by violation magnitude (smaller `phi` wins).
/// 3. Exact ties break by fitness (higher is better).
#[must_use]
pub fn cmp_epsilon_lexicographic(
    a: EpsilonCandidate,
    b: EpsilonCandidate,
    epsilon_t: f64,
) -> Ordering {
    let eps = if epsilon_t.is_finite() && epsilon_t >= 0.0 {
        epsilon_t
    } else {
        0.0
    };
    let a_ok = a.phi.is_finite() && a.phi <= eps;
    let b_ok = b.phi.is_finite() && b.phi <= eps;
    let same_phi = a.phi.is_finite() && b.phi.is_finite() && (a.phi - b.phi).abs() <= 1e-12;
    if (a_ok && b_ok) || same_phi {
        a.fitness.total_cmp(&b.fitness)
    } else {
        b.phi
            .total_cmp(&a.phi)
            .then_with(|| a.fitness.total_cmp(&b.fitness))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_margins_and_total_violation_match_definition() {
        let m_ok = margin_ast_growth(0.10, 0.25);
        assert!(m_ok.is_satisfied());
        assert!((m_ok.signed_margin() - 0.15).abs() < 1e-12);
        assert_eq!(m_ok.violation(), 0.0);

        let m_bad = margin_guard_metric("rss_mb", 0.30, 0.10);
        assert!(!m_bad.is_satisfied());
        assert!((m_bad.signed_margin() + 0.20).abs() < 1e-12);
        assert!((m_bad.weighted_violation() - 0.40).abs() < 1e-12);

        let phi = total_violation(&[m_ok, m_bad]);
        assert!((phi - 0.40).abs() < 1e-12);
    }

    #[test]
    fn epsilon_schedule_calibrates_anneals_smoothly_and_hits_zero() {
        let cfg = SoftGateConfig::default();
        let mut sched = EpsilonSchedule::new();
        let eps0 = sched.calibrate_from_violations(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 0.20);
        assert!(
            (eps0 - 1.0).abs() < 1e-12,
            "expected theta=0.20 quantile=1.0, got {eps0}"
        );

        let t_max = 100u64;
        let t_c: f64 = 70.0;
        let mid = sched.epsilon_at(35, t_max, &cfg);
        let expected_mid = eps0 * (1.0_f64 - 35.0_f64 / t_c).powf(3.0);
        assert!((mid - expected_mid).abs() < 1e-12);

        let at_95 = sched.epsilon_at(66, t_max, &cfg);
        let at_97 = sched.epsilon_at(68, t_max, &cfg);
        let at_tc = sched.epsilon_at(70, t_max, &cfg);
        let after_tc = sched.epsilon_at(85, t_max, &cfg);
        assert!(at_95 > at_97 && at_97 > at_tc);
        assert_eq!(at_tc, 0.0);
        assert_eq!(after_tc, 0.0);
    }

    #[test]
    fn epsilon_lexicographic_ordering_covers_all_three_cases() {
        let high_fit_soft = EpsilonCandidate {
            fitness: 10.0,
            phi: 0.40,
        };
        let low_fit_feasible = EpsilonCandidate {
            fitness: 5.0,
            phi: 0.10,
        };
        // Both within epsilon_t = 0.50 -> fitness decides.
        assert_eq!(
            cmp_epsilon_lexicographic(high_fit_soft, low_fit_feasible, 0.50),
            Ordering::Greater
        );
        // Tight epsilon_t = 0.20 -> lower violation wins even with lower fitness.
        assert_eq!(
            cmp_epsilon_lexicographic(high_fit_soft, low_fit_feasible, 0.20),
            Ordering::Less
        );
        // Equal violation -> tie-break by fitness.
        let tied = EpsilonCandidate {
            fitness: 8.0,
            phi: 0.40,
        };
        assert_eq!(
            cmp_epsilon_lexicographic(high_fit_soft, tied, 0.10),
            Ordering::Greater
        );
    }

    #[test]
    fn total_violation_normalizes_negative_zero_and_labels_hot_local_slots() {
        let m = margin_hot_local_slots_for("inner_step", 16, 16);
        assert_eq!(m.name, "hot_local_slots:inner_step");
        let neg_zero = SignedMargin::new(
            "zero",
            -0.0,
            0.0,
            1.0,
            ConstraintDirection::UpperBound,
            "ratio",
        );
        let phi = total_violation(&[m, neg_zero]);
        assert_eq!(phi.to_bits(), 0.0_f64.to_bits());
    }
}
