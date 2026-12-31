//! Final-regime cloud runtime, compile-tax dilution, and head-to-head win probability simulator.
//!
//! Decomposes local micro/bulk measurements into per-process compile/load overhead and per-instance
//! solve latency, projects them onto gVisor Dev (`4x256`) and Final (`10x512`) regimes, computes
//! tick-quantized `K=100` amplification probabilities, and runs deterministic Monte Carlo trials
//! of paired `K=1` Yuen trimmed t-tests against a rival submission.

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal};

use super::sequential_cs::yuen_paired_trimmed_ttest;

/// Number of Monte Carlo paired tournaments simulated for [`FinalSimulationReport::final_win_prob`].
const MONTE_CARLO_TRIALS: usize = 2_000;

/// Fixed ChaCha8 seed ensuring deterministic win-probability simulations across runs.
const SIM_RNG_SEED: u64 = 0x517c_c1b7_2722_0a95;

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
    /// Standard deviation of a paired `K=1` round difference in milliseconds.
    pub k1_pair_sigma_ms: f64,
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
            k1_pair_sigma_ms: 32.0,
            final_rounds: 30,
            final_trim: 0.10,
            confidence_level: 0.95,
            max_compile_tax_bytes: None,
        }
    }
}

/// Decomposed local timing model separating fixed per-process compile/load cost from solve rate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DecomposedTiming {
    /// Fixed per-invocation compile, import, and initialization cost in milliseconds.
    pub compile_load_ms_per_proc: f64,
    /// Incremental solve cost per problem instance in milliseconds.
    pub solve_ms_per_instance: f64,
    /// Candidate source payload size in bytes.
    pub source_bytes: usize,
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
    /// Monte Carlo probability of beating the rival in `final_rounds` paired Yuen tests.
    pub final_win_prob: Option<f64>,
    /// Whether the candidate passes source-size limits and meets `confidence_level` against rival.
    pub meets_confidence_gate: bool,
    /// Actionable diagnostic warnings regarding compile tax, byte budget, or win confidence.
    pub warnings: Vec<String>,
}

/// Projects decomposed local timing onto Dev and Final cloud regimes and simulates rival ranking.
#[must_use]
pub fn simulate_final_regime(
    spec: &FinalRegimeSpec,
    timing: DecomposedTiming,
    rival_cloud_ms: Option<f64>,
    rival_submitted_earlier: bool,
) -> FinalSimulationReport {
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

    let final_win_prob = rival_cloud_ms
        .filter(|r| r.is_finite() && *r >= 0.0)
        .map(|rival_ms| {
            simulate_final_win_prob(spec, est_cloud_final_ms, rival_ms, rival_submitted_earlier)
        });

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
    if dev_compile_tax_pct > 50.0 {
        warnings.push(format!(
            "high Dev compile tax ({dev_compile_tax_pct:.1}% of local Dev runtime)"
        ));
    }
    if let Some(prob) = final_win_prob
        && prob < spec.confidence_level
    {
        warnings.push(format!(
            "simulated Final win probability ({prob:.3}) is below confidence gate ({:.3})",
            spec.confidence_level
        ));
    }

    let meets_confidence_gate = match final_win_prob {
        Some(prob) => !exceeds_byte_budget && prob >= spec.confidence_level,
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
    if !spec.k1_pair_sigma_ms.is_finite() || spec.k1_pair_sigma_ms <= 0.0 {
        return if est_cloud_dev_ms < cutoff_ms {
            1.0
        } else {
            0.0
        };
    }
    match Normal::new(est_cloud_dev_ms, spec.k1_pair_sigma_ms) {
        Ok(dist) => dist.cdf(cutoff_ms).clamp(0.0, 1.0),
        Err(_) => 0.0,
    }
}

fn simulate_final_win_prob(
    spec: &FinalRegimeSpec,
    cand_cloud_ms: f64,
    rival_cloud_ms: f64,
    rival_submitted_earlier: bool,
) -> f64 {
    let rounds = spec.final_rounds.max(3);
    let alpha = (1.0 - spec.confidence_level).clamp(1e-6, 0.5);
    let trim = spec.final_trim.clamp(0.0, 0.45);
    let pair_sigma = spec.k1_pair_sigma_ms.max(0.0);

    if pair_sigma <= 1e-12 {
        return if cand_cloud_ms < rival_cloud_ms {
            1.0
        } else if cand_cloud_ms > rival_cloud_ms || rival_submitted_earlier {
            0.0
        } else {
            1.0
        };
    }

    let per_side_sigma = pair_sigma * std::f64::consts::FRAC_1_SQRT_2;
    let mut rng = ChaCha8Rng::seed_from_u64(SIM_RNG_SEED);
    let mut wins = 0usize;

    // Negate latencies so larger values represent faster (better) executions in `yuen_paired_trimmed_ttest`.
    let mut neg_cand = vec![0.0_f64; rounds];
    let mut neg_rival = vec![0.0_f64; rounds];

    for _ in 0..MONTE_CARLO_TRIALS {
        for round_idx in 0..rounds {
            let (z_cand, z_rival) = sample_normal_pair(&mut rng);
            neg_cand[round_idx] = -(cand_cloud_ms + per_side_sigma * z_cand);
            neg_rival[round_idx] = -(rival_cloud_ms + per_side_sigma * z_rival);
        }

        let won = if rival_submitted_earlier {
            // Late challenger must achieve a statistically significant speedup to dethrone rival.
            yuen_paired_trimmed_ttest(&neg_cand, &neg_rival, trim, alpha)
                .is_some_and(|res| res.trimmed_mean_diff > 0.0 && res.p_one_sided_gt < alpha)
        } else {
            // Earlier submitter retains the tie unless the rival wins with statistical significance.
            yuen_paired_trimmed_ttest(&neg_rival, &neg_cand, trim, alpha)
                .is_some_and(|res| !(res.trimmed_mean_diff > 0.0 && res.p_one_sided_gt < alpha))
        };
        if won {
            wins += 1;
        }
    }

    wins as f64 / (MONTE_CARLO_TRIALS as f64)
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
    }

    #[test]
    fn bloated_binary_wins_per_instance_yet_loses_dev_and_final_totals() {
        let spec = FinalRegimeSpec {
            max_compile_tax_bytes: Some(20_000),
            ..FinalRegimeSpec::default()
        };
        // Bloated 39 KB binary: 2x faster solve per instance, 6x heavier compile/load overhead.
        let bloated = DecomposedTiming::from_micro_and_bulk(12.01, 1, 14.56, 256, 39_000)
            .expect("valid bloated timing");
        let lean = DecomposedTiming::from_micro_and_bulk(2.02, 1, 7.12, 256, 10_000)
            .expect("valid lean timing");

        assert!(
            bloated.solve_ms_per_instance < lean.solve_ms_per_instance,
            "bloated should win single-instance solve"
        );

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

        // 4 * (35.75 + 0) * 1.0 = 143 ms cloud Dev runtime.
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

        // 4 * (62.5 + 0) * 1.0 = 250 ms cloud Dev runtime.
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

        // 10 * (20.0 + 0) * 1.0 = 200 ms Final cloud runtime vs 225 ms earlier rival.
        let strong_timing = DecomposedTiming {
            compile_load_ms_per_proc: 20.0,
            solve_ms_per_instance: 0.0,
            source_bytes: 8_000,
        };
        let strong_rep = simulate_final_regime(&spec, strong_timing, Some(225.0), true);
        let strong_prob = strong_rep.final_win_prob.expect("win prob");
        assert!(
            strong_prob > 0.90,
            "200 ms vs 225 ms earlier rival should give win prob > 0.90, got {strong_prob:.4}"
        );
        assert!(strong_rep.meets_confidence_gate);

        // 10 * (22.0 + 0) * 1.0 = 220 ms Final cloud runtime vs 225 ms earlier rival.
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
}
