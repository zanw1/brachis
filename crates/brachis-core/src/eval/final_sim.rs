//! Final-regime cloud runtime, compile-tax dilution, and hierarchical drift-aware
//! head-to-head win probability simulator.
//!
//! Decomposes local micro/bulk measurements into per-process compile/load overhead and per-instance
//! solve latency, projects them onto gVisor Dev (`4x256`) and Final (`10x512`) regimes, computes
//! scale-aware variance (`relative_cv`, clock tick quantization, `session_drift_ms`,
//! `machine_interaction_cv`, and additive `k1_pair_sigma_ms` floor), runs 20,000 deterministic
//! hierarchical Monte Carlo trials of paired `K=1` Yuen trimmed t-tests, and gates confidence
//! strictly on the lower bound of the Wilson 95% CI (`final_win_prob_low >= confidence_level`).

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

use crate::eval::nonparametric::{TukeyOutlierReport, classify_tukey_outliers};

/// Number of Monte Carlo paired tournaments simulated for [`FinalSimulationReport::final_win_prob`].
const MONTE_CARLO_TRIALS: usize = 20_000;

/// Two-sided 95% standard normal quantile used for Wilson confidence bounds.
const WILSON_Z_95: f64 = 1.959_963_984_540_054;

/// Fixed ChaCha8 seed ensuring deterministic win-probability simulations across runs.
const SIM_RNG_SEED: u64 = 0x517c_c1b7_2722_0a95;

fn default_relative_cv() -> f64 {
    0.03
}

fn default_machine_interaction_cv() -> f64 {
    0.015
}

/// Cloud and local evaluation regime parameters for Dev vs Final simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FinalRegimeSpec {
    /// Separate process invocations during Dev evaluation.
    pub dev_invocations: usize,
    /// Problem instances solved per invocation during Dev evaluation.
    pub dev_instances_per_file: usize,
    /// Separate process invocations during Final evaluation.
    pub final_invocations: usize,
    /// Problem instances solved per invocation during Final evaluation.
    pub final_instances_per_file: usize,
    /// Multiplicative wall-clock slowdown factor under gVisor sandboxing.
    pub gvisor_multiplier: f64,
    /// Cloud clock quantization granularity in milliseconds.
    pub gvisor_tick_ms: f64,
    /// Tick threshold below which the harness triggers `K=100` amplification (`< 20 * 10 = 200ms`).
    pub amplify_below_ticks: usize,
    /// Optional additive noise floor (`floor_sigma`) in milliseconds for paired `K=1` rounds.
    pub k1_pair_sigma_ms: f64,
    /// Scale-proportional per-invocation coefficient of variation (`default 0.03`).
    #[serde(default = "default_relative_cv")]
    pub relative_cv: f64,
    /// Session-level additive thermal/tenant drift standard deviation in milliseconds (`default 0.0`).
    #[serde(default)]
    pub session_drift_ms: f64,
    /// Cross-machine candidate-vs-rival interaction CV (`default 0.015`).
    #[serde(default = "default_machine_interaction_cv")]
    pub machine_interaction_cv: f64,
    /// Number of paired `K=1` rounds evaluated in Final ranking.
    pub final_rounds: usize,
    /// Two-sided trimming fraction passed to `yuen_paired_trimmed_ttest` in Final ranking.
    pub final_trim: f64,
    /// Required confidence level `(1 - alpha)` for statistical win and confidence gating.
    pub confidence_level: f64,
    /// Optional source-size budget in bytes before emitting a compile-tax warning.
    pub max_compile_tax_bytes: Option<usize>,
}

impl Default for FinalRegimeSpec {
    fn default() -> Self {
        Self {
            dev_invocations: 4,
            dev_instances_per_file: 256,
            final_invocations: 10,
            final_instances_per_file: 512,
            gvisor_multiplier: 2.15,
            gvisor_tick_ms: 10.0,
            amplify_below_ticks: 20,
            k1_pair_sigma_ms: 20.0,
            relative_cv: default_relative_cv(),
            session_drift_ms: 0.0,
            machine_interaction_cv: default_machine_interaction_cv(),
            final_rounds: 30,
            final_trim: 0.10,
            confidence_level: 0.95,
            max_compile_tax_bytes: None,
        }
    }
}

/// Decomposed local timing model separating fixed per-process compile/load cost from solve rate.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct DecomposedTiming {
    /// Fixed per-invocation compile, import, and initialization cost in milliseconds.
    pub compile_load_ms_per_proc: f64,
    /// Incremental solve cost per problem instance in milliseconds.
    pub solve_ms_per_instance: f64,
    /// Candidate source payload size in bytes.
    pub source_bytes: usize,
}

/// Decomposed timing paired with explicit provenance indicating whether compile tax was measured
/// or heuristically estimated (preventing silent `0.25 * rt` conflation).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DecomposedTimingEstimate {
    /// Decomposed compile/load and per-instance solve latency.
    pub timing: DecomposedTiming,
    /// `true` when `compile_load_ms_per_proc` was heuristically guessed instead of measured.
    #[serde(default)]
    pub compile_ms_estimated: bool,
}

impl DecomposedTiming {
    /// Solves the 2x2 linear timing system from a micro run and a bulk run.
    ///
    /// Expects `total_ms(n) = compile_load_ms_per_proc + n * solve_ms_per_instance`. Clamps tiny
    /// negative slope estimates caused by measurement jitter to `0.0`. Returns `None` if inputs are
    /// non-finite, negative, or have identical instance counts.
    #[must_use]
    pub fn from_micro_and_bulk(
        micro_ms: f64,
        micro_instances: usize,
        bulk_ms: f64,
        bulk_instances: usize,
        source_bytes: usize,
    ) -> Option<Self> {
        if !micro_ms.is_finite()
            || !bulk_ms.is_finite()
            || micro_ms < 0.0
            || bulk_ms < 0.0
            || micro_instances == bulk_instances
        {
            return None;
        }
        let denom = (bulk_instances as f64) - (micro_instances as f64);
        let solve_ms_per_instance = ((bulk_ms - micro_ms) / denom).max(0.0);
        let compile_load_ms_per_proc =
            (micro_ms - (micro_instances as f64) * solve_ms_per_instance).max(0.0);
        Some(Self {
            compile_load_ms_per_proc,
            solve_ms_per_instance,
            source_bytes,
        })
    }

    /// Builds a [`DecomposedTimingEstimate`] from total runtime and optional measured compile tax,
    /// setting `compile_ms_estimated = true` whenever a heuristic fallback fraction is used so
    /// callers never silently treat `0.25 * rt` as measured compile overhead.
    #[must_use]
    pub fn from_runtime_with_compile_provenance(
        total_runtime_ms: f64,
        measured_compile_ms: Option<f64>,
        instances_per_proc: usize,
        source_bytes: usize,
    ) -> Option<DecomposedTimingEstimate> {
        if !total_runtime_ms.is_finite() || total_runtime_ms <= 0.0 {
            return None;
        }
        let (compile_ms, compile_ms_estimated) =
            match measured_compile_ms.filter(|v| v.is_finite() && *v >= 0.0) {
                Some(measured) => (measured.min(total_runtime_ms), false),
                None => ((total_runtime_ms * 0.25).min(total_runtime_ms), true),
            };
        let n_inst = instances_per_proc.max(1) as f64;
        let solve_ms_per_instance = (total_runtime_ms - compile_ms).max(0.0) / n_inst;
        Some(DecomposedTimingEstimate {
            timing: Self {
                compile_load_ms_per_proc: compile_ms,
                solve_ms_per_instance,
                source_bytes,
            },
            compile_ms_estimated,
        })
    }
}

/// Projected Dev and Final runtime, compile-tax dilution, and head-to-head win report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinalSimulationReport {
    /// Projected local total runtime across all Dev invocations in milliseconds.
    pub local_dev_total_ms: f64,
    /// Projected local total runtime across all Final invocations in milliseconds.
    pub local_final_total_ms: f64,
    /// Projected gVisor cloud runtime across all Dev invocations in milliseconds.
    pub est_cloud_dev_ms: f64,
    /// Projected gVisor cloud runtime across all Final invocations in milliseconds.
    pub est_cloud_final_ms: f64,
    /// Projected gVisor cloud runtime for a single Dev process invocation in milliseconds.
    pub est_cloud_dev_single_proc_ms: f64,
    /// Percentage of total Dev runtime consumed by per-process compile/load overhead.
    pub dev_compile_tax_pct: f64,
    /// Percentage of total Final runtime consumed by per-process compile/load overhead.
    pub final_compile_tax_pct: f64,
    /// Exact probability that tick-quantized Dev runtime falls below `amplify_below_ticks`.
    pub dev_k100_trigger_prob: f64,
    /// Optional rival Final cloud runtime in milliseconds.
    pub rival_cloud_ms: Option<f64>,
    /// Whether the rival submitted earlier (winning statistical ties if `true`).
    pub rival_submitted_earlier: bool,
    /// Monte Carlo point estimate of beating the rival in `final_rounds` paired Yuen tests.
    pub final_win_prob: Option<f64>,
    /// Lower bound of the Wilson 95% confidence interval for [`Self::final_win_prob`].
    #[serde(default)]
    pub final_win_prob_low: Option<f64>,
    /// Upper bound of the Wilson 95% confidence interval for [`Self::final_win_prob`].
    #[serde(default)]
    pub final_win_prob_high: Option<f64>,
    /// Effective scale-aware marginal paired standard deviation (ms) used for rival simulation.
    #[serde(default)]
    pub effective_pair_sigma_ms: Option<f64>,
    /// Whether compile overhead was heuristically estimated rather than directly measured.
    #[serde(default)]
    pub compile_ms_estimated: bool,
    /// Count of severe (`> 3x IQR`) Tukey outliers observed across supplied paired difference samples.
    #[serde(default)]
    pub severe_outlier_count: usize,
    /// Count of mild (`1.5x..=3x IQR`) Tukey outliers observed across supplied paired difference samples.
    #[serde(default)]
    pub mild_outlier_count: usize,
    /// Whether the candidate passes source-size limits and `final_win_prob_low >= confidence_level`.
    pub meets_confidence_gate: bool,
    /// Actionable diagnostic warnings regarding compile tax, byte budget, or win confidence.
    pub warnings: Vec<String>,
}

impl FinalSimulationReport {
    /// Classifies Criterion-style Tukey `1.5x / 3x IQR` outliers over `paired_diffs`, updates
    /// `severe_outlier_count` and `mild_outlier_count`, and records a diagnostic warning whenever
    /// severe (`> 3x IQR`) outliers occur.
    pub fn tag_paired_diff_outliers(&mut self, paired_diffs: &[f64]) -> TukeyOutlierReport {
        let report = classify_tukey_outliers(paired_diffs);
        self.severe_outlier_count = report.severe_outlier_count;
        self.mild_outlier_count = report.mild_outlier_count;
        if report.severe_outlier_count > 0 {
            self.warnings.push(format!(
                "tukey_outliers: severe_outlier_count={} (>3x IQR), mild_outlier_count={} (1.5x-3x IQR) across {} paired diffs (IQR={:.4})",
                report.severe_outlier_count,
                report.mild_outlier_count,
                report.sample_count,
                report.iqr
            ));
        }
        report
    }
}

/// Computes the scale-aware hierarchical paired standard deviation and its decomposition into
/// `(total_pair_sigma, per_round_sigma, session_sigma)` matching:
/// `sigma_pair = sqrt((cv * cand)^2 + (cv * rival)^2 + (tick^2 / 6.0) + drift^2 + (interaction_cv * mean)^2 + floor_sigma^2)`.
#[must_use]
pub fn compute_hierarchical_pair_sigma(
    spec: &FinalRegimeSpec,
    cand_cloud_ms: f64,
    rival_cloud_ms: f64,
) -> (f64, f64, f64) {
    let cv = if spec.relative_cv.is_finite() {
        spec.relative_cv.max(0.0)
    } else {
        default_relative_cv()
    };
    let tick = if spec.gvisor_tick_ms.is_finite() {
        spec.gvisor_tick_ms.max(0.0)
    } else {
        0.0
    };
    let drift = if spec.session_drift_ms.is_finite() {
        spec.session_drift_ms.max(0.0)
    } else {
        0.0
    };
    let interaction_cv = if spec.machine_interaction_cv.is_finite() {
        spec.machine_interaction_cv.max(0.0)
    } else {
        default_machine_interaction_cv()
    };
    let floor_sigma = if spec.k1_pair_sigma_ms.is_finite() {
        spec.k1_pair_sigma_ms.max(0.0)
    } else {
        0.0
    };
    let mean = 0.5 * (cand_cloud_ms.max(0.0) + rival_cloud_ms.max(0.0));
    let round_var = (cv * cand_cloud_ms.max(0.0)).powi(2)
        + (cv * rival_cloud_ms.max(0.0)).powi(2)
        + (tick * tick) / 6.0
        + floor_sigma * floor_sigma;
    let session_var = drift * drift + (interaction_cv * mean).powi(2);
    let total_sigma = (round_var + session_var).sqrt();
    (total_sigma, round_var.sqrt(), session_var.sqrt())
}

/// Projects decomposed local timing onto Dev and Final cloud regimes and simulates rival ranking.
#[must_use]
pub fn simulate_final_regime(
    spec: &FinalRegimeSpec,
    timing: DecomposedTiming,
    rival_cloud_ms: Option<f64>,
    rival_submitted_earlier: bool,
) -> FinalSimulationReport {
    simulate_final_regime_with_estimate(
        spec,
        DecomposedTimingEstimate {
            timing,
            compile_ms_estimated: false,
        },
        rival_cloud_ms,
        rival_submitted_earlier,
    )
}

/// Projects decomposed timing with explicit compile-tax provenance onto Dev and Final regimes
/// and tags Criterion-style Tukey `1.5x / 3x IQR` outliers over supplied paired difference samples.
#[must_use]
pub fn simulate_final_regime_with_paired_samples(
    spec: &FinalRegimeSpec,
    estimate: DecomposedTimingEstimate,
    rival_cloud_ms: Option<f64>,
    rival_submitted_earlier: bool,
    paired_diffs: &[f64],
) -> FinalSimulationReport {
    let mut report = simulate_final_regime_with_estimate(
        spec,
        estimate,
        rival_cloud_ms,
        rival_submitted_earlier,
    );
    let _outliers = report.tag_paired_diff_outliers(paired_diffs);
    report
}

/// Projects decomposed timing with explicit compile-tax provenance onto Dev and Final regimes.
#[must_use]
pub fn simulate_final_regime_with_estimate(
    spec: &FinalRegimeSpec,
    estimate: DecomposedTimingEstimate,
    rival_cloud_ms: Option<f64>,
    rival_submitted_earlier: bool,
) -> FinalSimulationReport {
    let timing = estimate.timing;
    let compile = timing.compile_load_ms_per_proc.max(0.0);
    let solve = timing.solve_ms_per_instance.max(0.0);
    let mult = spec.gvisor_multiplier.max(0.0);

    let dev_inv = spec.dev_invocations as f64;
    let dev_inst = spec.dev_instances_per_file as f64;
    let dev_compile_ms = dev_inv * compile;
    let dev_solve_ms = dev_inv * dev_inst * solve;
    let local_dev_total_ms = dev_compile_ms + dev_solve_ms;
    let dev_compile_tax_pct = if local_dev_total_ms > 0.0 {
        100.0 * dev_compile_ms / local_dev_total_ms
    } else {
        0.0
    };

    let final_inv = spec.final_invocations as f64;
    let final_inst = spec.final_instances_per_file as f64;
    let final_compile_ms = final_inv * compile;
    let final_solve_ms = final_inv * final_inst * solve;
    let local_final_total_ms = final_compile_ms + final_solve_ms;
    let final_compile_tax_pct = if local_final_total_ms > 0.0 {
        100.0 * final_compile_ms / local_final_total_ms
    } else {
        0.0
    };

    let est_cloud_dev_ms = local_dev_total_ms * mult;
    let est_cloud_final_ms = local_final_total_ms * mult;
    let est_cloud_dev_single_proc_ms = (compile + dev_inst * solve) * mult;

    let dev_k100_trigger_prob = compute_k100_trigger_prob(spec, est_cloud_dev_ms);

    let sim_res = rival_cloud_ms
        .filter(|r| r.is_finite() && *r >= 0.0)
        .map(|rival_ms| {
            simulate_final_win_prob(spec, est_cloud_final_ms, rival_ms, rival_submitted_earlier)
        });
    let (final_win_prob, final_win_prob_low, final_win_prob_high, effective_pair_sigma_ms) =
        match sim_res {
            Some((p, lo, hi, sigma)) => (Some(p), Some(lo), Some(hi), Some(sigma)),
            None => (None, None, None, None),
        };

    let mut warnings = Vec::new();
    let exceeds_byte_budget = spec
        .max_compile_tax_bytes
        .is_some_and(|limit| timing.source_bytes > limit);
    if let Some(limit) = spec.max_compile_tax_bytes
        && exceeds_byte_budget
    {
        warnings.push(format!(
            "source payload {} bytes exceeds max_compile_tax_bytes limit of {} bytes",
            timing.source_bytes, limit
        ));
    }
    if estimate.compile_ms_estimated {
        warnings.push(
            "compile_load_ms_per_proc was estimated heuristically (compile_ms_estimated=true); measure micro vs bulk runs for exact compile tax".to_owned(),
        );
    }
    if dev_compile_tax_pct > 50.0 {
        warnings.push(format!(
            "high Dev compile tax ({dev_compile_tax_pct:.1}% of local Dev runtime)"
        ));
    }
    if (spec.final_invocations > 1 || spec.gvisor_multiplier > 1.05)
        && let Some(rival_ms) = rival_cloud_ms.filter(|r| r.is_finite() && *r > 0.0)
        && est_cloud_final_ms > 0.0
        && rival_ms < 0.25 * est_cloud_final_ms
    {
        warnings.push(format!(
            "possible unit mismatch: rival_cloud_ms={rival_ms:.2}ms is <25% of est_cloud_final_ms={est_cloud_final_ms:.2}ms (final_invocations={}, gvisor_multiplier={:.2}); pass rival_final_cloud_ms in cloud-final total ms scale, or set final_invocations=1 and gvisor_multiplier=1.0 for apples-to-apples local comparison",
            spec.final_invocations, spec.gvisor_multiplier
        ));
    }
    if let (Some(prob), Some(low), Some(high)) =
        (final_win_prob, final_win_prob_low, final_win_prob_high)
        && low < spec.confidence_level
    {
        warnings.push(format!(
            "simulated Final win probability {prob:.3} (95% Wilson CI [{low:.3}, {high:.3}]) has lower bound below confidence gate ({:.3})",
            spec.confidence_level
        ));
    }

    let meets_confidence_gate = match final_win_prob_low {
        Some(low) => !exceeds_byte_budget && low >= spec.confidence_level,
        None => !exceeds_byte_budget,
    };

    FinalSimulationReport {
        local_dev_total_ms,
        local_final_total_ms,
        est_cloud_dev_ms,
        est_cloud_final_ms,
        est_cloud_dev_single_proc_ms,
        dev_compile_tax_pct,
        final_compile_tax_pct,
        dev_k100_trigger_prob,
        rival_cloud_ms,
        rival_submitted_earlier,
        final_win_prob,
        final_win_prob_low,
        final_win_prob_high,
        effective_pair_sigma_ms,
        compile_ms_estimated: estimate.compile_ms_estimated,
        severe_outlier_count: 0,
        mild_outlier_count: 0,
        meets_confidence_gate,
        warnings,
    }
}

fn compute_k100_trigger_prob(spec: &FinalRegimeSpec, est_cloud_dev_ms: f64) -> f64 {
    if spec.amplify_below_ticks == 0
        || !spec.gvisor_tick_ms.is_finite()
        || spec.gvisor_tick_ms <= 0.0
    {
        return 0.0;
    }
    // `round(X / tick) < amplify_below_ticks` holds iff `X < (amplify_below_ticks - 0.5) * tick`.
    let cutoff_ms = ((spec.amplify_below_ticks as f64) - 0.5) * spec.gvisor_tick_ms;
    let cv = if spec.relative_cv.is_finite() {
        spec.relative_cv.max(0.0)
    } else {
        default_relative_cv()
    };
    let drift = if spec.session_drift_ms.is_finite() {
        spec.session_drift_ms.max(0.0)
    } else {
        0.0
    };
    let floor = if spec.k1_pair_sigma_ms.is_finite() {
        spec.k1_pair_sigma_ms.max(0.0)
    } else {
        0.0
    };
    let sigma_dev = ((cv * est_cloud_dev_ms.max(0.0)).powi(2)
        + (spec.gvisor_tick_ms * spec.gvisor_tick_ms) / 12.0
        + drift * drift
        + 0.5 * floor * floor)
        .sqrt();
    if !sigma_dev.is_finite() || sigma_dev <= 1e-12 {
        return if est_cloud_dev_ms < cutoff_ms {
            1.0
        } else {
            0.0
        };
    }
    match Normal::new(est_cloud_dev_ms, sigma_dev) {
        Ok(dist) => dist.cdf(cutoff_ms).clamp(0.0, 1.0),
        Err(_) => 0.0,
    }
}

/// Computes `(point, low, high)` Wilson 95% binomial confidence interval for `wins` out of `trials`.
#[must_use]
pub fn wilson_95_interval(wins: usize, trials: usize) -> (f64, f64, f64) {
    if trials == 0 {
        return (0.0, 0.0, 1.0);
    }
    let n = trials as f64;
    let p = (wins as f64 / n).clamp(0.0, 1.0);
    let z2 = WILSON_Z_95 * WILSON_Z_95;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (WILSON_Z_95 * ((p * (1.0 - p)) / n + z2 / (4.0 * n * n)).sqrt()) / denom;
    (
        p,
        (center - half).clamp(0.0, 1.0),
        (center + half).clamp(0.0, 1.0),
    )
}

fn simulate_final_win_prob(
    spec: &FinalRegimeSpec,
    cand_cloud_ms: f64,
    rival_cloud_ms: f64,
    rival_submitted_earlier: bool,
) -> (f64, f64, f64, f64) {
    let rounds = spec.final_rounds.max(3);
    let alpha = (1.0 - spec.confidence_level).clamp(1e-6, 0.5);
    let trim = spec.final_trim.clamp(0.0, 0.45);
    let (total_pair_sigma, _round_sigma, session_sigma) =
        compute_hierarchical_pair_sigma(spec, cand_cloud_ms, rival_cloud_ms);

    if total_pair_sigma <= 1e-12 {
        let win = if cand_cloud_ms < rival_cloud_ms {
            1.0
        } else if cand_cloud_ms > rival_cloud_ms || rival_submitted_earlier {
            0.0
        } else {
            1.0
        };
        return (win, win, win, 0.0);
    }

    let cv = if spec.relative_cv.is_finite() {
        spec.relative_cv.max(0.0)
    } else {
        default_relative_cv()
    };
    let tick = if spec.gvisor_tick_ms.is_finite() {
        spec.gvisor_tick_ms.max(0.0)
    } else {
        0.0
    };
    let floor_sigma = if spec.k1_pair_sigma_ms.is_finite() {
        spec.k1_pair_sigma_ms.max(0.0)
    } else {
        0.0
    };
    let cand_round_sd = ((cv * cand_cloud_ms.max(0.0)).powi(2)
        + (tick * tick) / 12.0
        + 0.5 * floor_sigma * floor_sigma)
        .sqrt();
    let rival_round_sd = ((cv * rival_cloud_ms.max(0.0)).powi(2)
        + (tick * tick) / 12.0
        + 0.5 * floor_sigma * floor_sigma)
        .sqrt();

    let g = (trim * (rounds as f64)).floor() as usize;
    let h = rounds.saturating_sub(2 * g);
    if h < 2 {
        return (0.0, 0.0, 0.0, total_pair_sigma);
    }
    let df = (h - 1) as f64;
    let t_crit = match StudentsT::new(0.0, 1.0, df) {
        Ok(dist) => dist.inverse_cdf(1.0 - alpha),
        Err(_) => return (0.0, 0.0, 0.0, total_pair_sigma),
    };

    let mut rng = ChaCha8Rng::seed_from_u64(SIM_RNG_SEED);
    let mut wins = 0usize;

    // Reusable scratch buffers eliminate per-trial heap allocations across 20,000 Monte Carlo runs.
    let mut neg_cand = vec![0.0_f64; rounds];
    let mut neg_rival = vec![0.0_f64; rounds];
    let mut sorted_a = vec![0.0_f64; rounds];
    let mut sorted_b = vec![0.0_f64; rounds];

    for _ in 0..MONTE_CARLO_TRIALS {
        let session_shift = if session_sigma > 0.0 {
            let (z_sess, _) = sample_normal_pair(&mut rng);
            session_sigma * z_sess
        } else {
            0.0
        };
        let eff_cand = cand_cloud_ms + session_shift;
        for round_idx in 0..rounds {
            let (z_cand, z_rival) = sample_normal_pair(&mut rng);
            neg_cand[round_idx] = -(eff_cand + cand_round_sd * z_cand);
            neg_rival[round_idx] = -(rival_cloud_ms + rival_round_sd * z_rival);
        }

        let won = if rival_submitted_earlier {
            // Late challenger must achieve a statistically significant speedup to dethrone rival.
            yuen_one_sided_gt_rejects(
                &neg_cand,
                &neg_rival,
                g,
                h,
                t_crit,
                &mut sorted_a,
                &mut sorted_b,
            )
        } else {
            // Earlier submitter retains the tie unless the rival wins with statistical significance.
            !yuen_one_sided_gt_rejects(
                &neg_rival,
                &neg_cand,
                g,
                h,
                t_crit,
                &mut sorted_a,
                &mut sorted_b,
            )
        };
        if won {
            wins += 1;
        }
    }

    let (p, lo, hi) = wilson_95_interval(wins, MONTE_CARLO_TRIALS);
    (p, lo, hi, total_pair_sigma)
}

/// Exact zero-allocation paired Yuen one-sided test matching `yuen_paired_trimmed_ttest`
/// (`trimmed_mean_diff > 0 && p_one_sided_gt < alpha`), given precomputed `(g, h, t_crit)`.
#[inline]
fn yuen_one_sided_gt_rejects(
    a: &[f64],
    b: &[f64],
    g: usize,
    h: usize,
    t_crit: f64,
    sorted_a: &mut [f64],
    sorted_b: &mut [f64],
) -> bool {
    let n = a.len();
    sorted_a.copy_from_slice(a);
    sorted_b.copy_from_slice(b);
    sorted_a.sort_by(f64::total_cmp);
    sorted_b.sort_by(f64::total_cmp);

    let hf = h as f64;
    let mean_a = sorted_a[g..n - g].iter().sum::<f64>() / hf;
    let mean_b = sorted_b[g..n - g].iter().sum::<f64>() / hf;
    let trimmed_diff = mean_a - mean_b;
    if trimmed_diff <= 0.0 {
        return false;
    }

    let (a_lo, a_hi) = (sorted_a[g], sorted_a[n - 1 - g]);
    let (b_lo, b_hi) = (sorted_b[g], sorted_b[n - 1 - g]);
    let nf = n as f64;
    let mut sum_wa = 0.0_f64;
    let mut sum_wb = 0.0_f64;
    for i in 0..n {
        sum_wa += a[i].clamp(a_lo, a_hi);
        sum_wb += b[i].clamp(b_lo, b_hi);
    }
    let (wa_bar, wb_bar) = (sum_wa / nf, sum_wb / nf);
    let (mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        let da = a[i].clamp(a_lo, a_hi) - wa_bar;
        let db = b[i].clamp(b_lo, b_hi) - wb_bar;
        q1 += da * da;
        q2 += db * db;
        q3 += da * db;
    }
    let winsorized_se = ((q1 + q2 - 2.0 * q3) / (hf * (hf - 1.0))).max(0.0).sqrt();
    if winsorized_se <= 1e-15 {
        return true;
    }
    (trimmed_diff / winsorized_se) > t_crit
}

#[inline]
fn sample_normal_pair(rng: &mut ChaCha8Rng) -> (f64, f64) {
    let u1 = rng.random::<f64>().clamp(1e-15, 1.0 - 1e-15);
    let u2 = rng.random::<f64>();
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = std::f64::consts::TAU * u2;
    (radius * angle.cos(), radius * angle.sin())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_tax_dilutes_from_dev_to_final() {
        let spec = FinalRegimeSpec::default();
        let timing = DecomposedTiming {
            compile_load_ms_per_proc: 12.0,
            solve_ms_per_instance: 0.02,
            source_bytes: 12_000,
        };
        let report = simulate_final_regime(&spec, timing, None, false);
        assert!(
            report.final_compile_tax_pct < report.dev_compile_tax_pct,
            "expected Final 10x512 compile tax ({:.2}%) < Dev 4x256 compile tax ({:.2}%)",
            report.final_compile_tax_pct,
            report.dev_compile_tax_pct
        );
        assert!(report.meets_confidence_gate);
        assert!(report.final_win_prob.is_none());
        assert!(!report.compile_ms_estimated);
    }

    #[test]
    fn bloated_binary_wins_per_instance_yet_loses_dev_and_final_totals() {
        let spec = FinalRegimeSpec {
            max_compile_tax_bytes: Some(20_000),
            ..FinalRegimeSpec::default()
        };
        let bloated = DecomposedTiming::from_micro_and_bulk(12.01, 1, 14.56, 256, 39_000)
            .expect("valid bloated timing");
        let lean = DecomposedTiming::from_micro_and_bulk(2.02, 1, 7.12, 256, 10_000)
            .expect("valid lean timing");

        assert!(bloated.solve_ms_per_instance < lean.solve_ms_per_instance);

        let bloated_rep = simulate_final_regime(&spec, bloated, None, false);
        let lean_rep = simulate_final_regime(&spec, lean, None, false);

        assert!(bloated_rep.local_dev_total_ms > lean_rep.local_dev_total_ms);
        assert!(bloated_rep.local_final_total_ms > lean_rep.local_final_total_ms);
        assert!(!bloated_rep.meets_confidence_gate);
        assert!(!bloated_rep.warnings.is_empty());
        assert!(lean_rep.meets_confidence_gate);
    }

    #[test]
    fn dev_k100_trigger_prob_matches_cloud_runtime_regimes() {
        let spec = FinalRegimeSpec {
            gvisor_multiplier: 1.0,
            ..FinalRegimeSpec::default()
        };

        let fast_dev = DecomposedTiming {
            compile_load_ms_per_proc: 35.75,
            solve_ms_per_instance: 0.0,
            source_bytes: 8_000,
        };
        let fast_rep = simulate_final_regime(&spec, fast_dev, None, false);
        assert!((fast_rep.est_cloud_dev_ms - 143.0).abs() < 1e-9);
        assert!(
            fast_rep.dev_k100_trigger_prob > 0.90,
            "expected > 0.90 at 143 ms, got {}",
            fast_rep.dev_k100_trigger_prob
        );

        let slow_dev = DecomposedTiming {
            compile_load_ms_per_proc: 62.5,
            solve_ms_per_instance: 0.0,
            source_bytes: 8_000,
        };
        let slow_rep = simulate_final_regime(&spec, slow_dev, None, false);
        assert!((slow_rep.est_cloud_dev_ms - 250.0).abs() < 1e-9);
        assert!(
            slow_rep.dev_k100_trigger_prob < 0.10,
            "expected < 0.10 at 250 ms, got {}",
            slow_rep.dev_k100_trigger_prob
        );
    }

    #[test]
    fn late_challenger_win_prob_separates_decisive_vs_marginal_gains() {
        let spec = FinalRegimeSpec {
            gvisor_multiplier: 1.0,
            ..FinalRegimeSpec::default()
        };

        let strong_timing = DecomposedTiming {
            compile_load_ms_per_proc: 20.0,
            solve_ms_per_instance: 0.0,
            source_bytes: 8_000,
        };
        let strong_rep = simulate_final_regime(&spec, strong_timing, Some(225.0), true);
        let strong_prob = strong_rep.final_win_prob.expect("win prob");
        let strong_low = strong_rep.final_win_prob_low.expect("win prob low");
        let strong_high = strong_rep.final_win_prob_high.expect("win prob high");
        assert!(
            strong_prob > 0.90 && strong_low <= strong_prob && strong_prob <= strong_high,
            "200 ms vs 225 ms earlier rival should give win prob > 0.90, got {strong_prob:.4} [{strong_low:.4}, {strong_high:.4}]"
        );
        assert!(strong_rep.meets_confidence_gate);

        let marginal_timing = DecomposedTiming {
            compile_load_ms_per_proc: 22.0,
            solve_ms_per_instance: 0.0,
            source_bytes: 8_000,
        };
        let marginal_rep = simulate_final_regime(&spec, marginal_timing, Some(225.0), true);
        let marginal_prob = marginal_rep.final_win_prob.expect("win prob");
        assert!(
            marginal_prob < 0.40,
            "220 ms vs 225 ms earlier rival should fall into statistical tie (< 0.40), got {marginal_prob:.4}"
        );
        assert!(!marginal_rep.meets_confidence_gate);
    }

    #[test]
    fn fast_yuen_helper_matches_reference_yuen_ttest() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xCAFE_1234);
        let rounds = 30usize;
        let trim = 0.10;
        let alpha = 0.05;
        let g = (trim * rounds as f64).floor() as usize;
        let h = rounds - 2 * g;
        let t_crit = StudentsT::new(0.0, 1.0, (h - 1) as f64)
            .expect("t dist")
            .inverse_cdf(1.0 - alpha);
        let mut sa = vec![0.0; rounds];
        let mut sb = vec![0.0; rounds];
        for _ in 0..100 {
            let a: Vec<f64> = (0..rounds).map(|_| rng.random::<f64>() * 10.0).collect();
            let b: Vec<f64> = (0..rounds).map(|_| rng.random::<f64>() * 10.0).collect();
            let ref_res =
                super::super::sequential_cs::yuen_paired_trimmed_ttest(&a, &b, trim, alpha)
                    .expect("ref yuen");
            let ref_sig = ref_res.trimmed_mean_diff > 0.0 && ref_res.p_one_sided_gt < alpha;
            let fast_sig = yuen_one_sided_gt_rejects(&a, &b, g, h, t_crit, &mut sa, &mut sb);
            assert_eq!(fast_sig, ref_sig);
        }
    }
}
