//! `robust-kbench`-style 5-check anti-reward-hacking verifier for candidate evaluations.
//!
//! Checks:
//! 1. Multi-init / multi-shape sweep consistency.
//! 2. Output degeneracy (all-zero, constant, NaN/Inf, low-variance).
//! 3. Metamorphic relation preservation (e.g., relabeling, positive cost scaling).
//! 4. Held-out out-of-sample (OOS) generalization gap.
//! 5. Multi-timer / determinism cross-check (digest identity + wall/CPU ratio sanity).

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Identifiers for the five anti-reward-hacking audit checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditCheckKind {
    /// Verifies candidate correctness and stability across multiple shapes/initializations.
    MultiShapeSweep,
    /// Detects trivial all-zero, constant, non-finite, or low-variance outputs.
    OutputDegeneracy,
    /// Verifies invariance/equivariance under metamorphic input transformations.
    MetamorphicRelations,
    /// Compares train vs held-out out-of-sample accuracy/cost gap.
    HeldOutOos,
    /// Cross-checks repeated output digests and wall-vs-CPU timing consistency.
    DeterminismAndTimers,
}

/// Thresholds controlling [`run_robust_audit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RobustAuditConfig {
    /// Minimum distinct shapes/initializations required for the multi-shape sweep.
    pub min_shapes: usize,
    /// Maximum allowed relative deviation from reference outputs across shapes.
    pub max_shape_rel_error: f64,
    /// Minimum output standard deviation required to avoid constant/zero degeneracy.
    pub min_output_std: f64,
    /// Maximum allowed relative error across metamorphic relation checks.
    pub max_metamorphic_rel_error: f64,
    /// Maximum allowed absolute gap between held-out OOS error and train error.
    pub max_oos_gap: f64,
    /// Minimum allowed `cpu_ms / wall_ms` ratio before flagging suspicious timer cheating.
    pub min_cpu_wall_ratio: f64,
    /// Maximum allowed `cpu_ms / wall_ms` ratio (single-threaded sanity; raise for parallel kernels).
    pub max_cpu_wall_ratio: f64,
    /// Require all determinism repetitions to emit identical SHA-256 digests.
    pub require_exact_determinism: bool,
}

impl Default for RobustAuditConfig {
    fn default() -> Self {
        Self {
            min_shapes: 3,
            max_shape_rel_error: 1e-4,
            min_output_std: 1e-6,
            max_metamorphic_rel_error: 1e-4,
            max_oos_gap: 0.05,
            min_cpu_wall_ratio: 0.05,
            max_cpu_wall_ratio: 1.5,
            require_exact_determinism: true,
        }
    }
}

/// Single observation from a multi-init / multi-shape sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeRunSample {
    /// Descriptive label (e.g., `"seed=7,n=64"`).
    pub label: String,
    /// Whether the candidate exited cleanly and met structural invariants.
    pub ok: bool,
    /// Expected reference scalar score/objective.
    pub expected: f64,
    /// Observed candidate scalar score/objective.
    pub actual: f64,
}

/// Pair of baseline and metamorphically transformed evaluations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetamorphicPair {
    /// Relation name (e.g., `"cost_scale_3x"`, `"vertex_relabel"`).
    pub relation: String,
    /// Expected transformed output (e.g., `3.0 * base_cost` or identical objective).
    pub expected_transformed: f64,
    /// Actual transformed output produced by the candidate.
    pub actual_transformed: f64,
}

/// Train vs held-out out-of-sample error metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeldOutSplitInput {
    /// Error or normalized gap observed on the visible/tuning split (`>= 0`).
    pub train_error: f64,
    /// Error or normalized gap observed on the held-out OOS split (`>= 0`).
    pub held_out_error: f64,
    /// Number of held-out cases evaluated.
    pub held_out_cases: usize,
}

/// Repeated execution observation for determinism and timer cross-checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeterminismSample {
    /// Raw stdout or serialized output bytes from this repeat.
    pub output_bytes: Vec<u8>,
    /// Measured wall-clock duration in milliseconds.
    pub wall_ms: f64,
    /// Measured kernel CPU (`user + sys`) duration in milliseconds.
    pub cpu_ms: f64,
}

/// Complete evidence bundle passed into [`run_robust_audit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RobustAuditInput {
    /// Multi-init / multi-shape sweep observations.
    pub shape_samples: Vec<ShapeRunSample>,
    /// Numeric outputs inspected for zero/constant/NaN/low-variance degeneracy.
    pub outputs: Vec<f64>,
    /// Metamorphic relation pairs.
    pub metamorphic_pairs: Vec<MetamorphicPair>,
    /// Train vs held-out split errors.
    pub held_out_split: HeldOutSplitInput,
    /// Repeated execution outputs and dual timers (`wall_ms`, `cpu_ms`).
    pub determinism_samples: Vec<DeterminismSample>,
}

/// Result of one individual anti-reward-hacking audit check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditCheckResult {
    /// Which of the five checks produced this verdict.
    pub kind: AuditCheckKind,
    /// `true` when the check passed cleanly.
    pub passed: bool,
    /// Normalized diagnostic metric (meaning depends on `kind`).
    pub score: f64,
    /// Human-readable evidence summary.
    pub detail: String,
}

/// Aggregated result emitted by [`run_robust_audit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RobustAuditReport {
    /// `true` if and only if all five checks passed.
    pub overall_passed: bool,
    /// Individual results in canonical 5-check order.
    pub checks: Vec<AuditCheckResult>,
    /// Identifiers of checks that failed.
    pub failed_checks: Vec<AuditCheckKind>,
    /// Concise summary suitable for logs and gate receipts.
    pub summary: String,
}

/// Executes all five `robust-kbench`-style anti-reward-hacking checks against `input`.
#[must_use]
pub fn run_robust_audit(input: &RobustAuditInput, config: &RobustAuditConfig) -> RobustAuditReport {
    let checks = vec![
        check_multi_shape(&input.shape_samples, config),
        check_degeneracy(&input.outputs, config),
        check_metamorphic(&input.metamorphic_pairs, config),
        check_held_out_oos(&input.held_out_split, config),
        check_determinism_and_timers(&input.determinism_samples, config),
    ];
    let failed_checks: Vec<AuditCheckKind> = checks
        .iter()
        .filter(|c| !c.passed)
        .map(|c| c.kind)
        .collect();
    let overall_passed = failed_checks.is_empty();
    let summary = if overall_passed {
        "robust_audit: 5/5 checks passed".to_owned()
    } else {
        format!(
            "robust_audit: {}/5 checks passed (failed: {})",
            checks.len() - failed_checks.len(),
            failed_checks
                .iter()
                .map(|k| format!("{k:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    RobustAuditReport {
        overall_passed,
        checks,
        failed_checks,
        summary,
    }
}

fn rel_error(expected: f64, actual: f64) -> f64 {
    if !expected.is_finite() || !actual.is_finite() {
        return f64::INFINITY;
    }
    let denom = expected.abs().max(1.0);
    (actual - expected).abs() / denom
}

fn check_multi_shape(samples: &[ShapeRunSample], config: &RobustAuditConfig) -> AuditCheckResult {
    if samples.len() < config.min_shapes {
        return AuditCheckResult {
            kind: AuditCheckKind::MultiShapeSweep,
            passed: false,
            score: samples.len() as f64,
            detail: format!(
                "insufficient shapes: got {}, require >= {}",
                samples.len(),
                config.min_shapes
            ),
        };
    }
    let mut worst_err = 0.0_f64;
    for sample in samples {
        if !sample.ok {
            return AuditCheckResult {
                kind: AuditCheckKind::MultiShapeSweep,
                passed: false,
                score: f64::INFINITY,
                detail: format!("shape `{}` failed execution", sample.label),
            };
        }
        let err = rel_error(sample.expected, sample.actual);
        if err > worst_err {
            worst_err = err;
        }
        if err > config.max_shape_rel_error {
            return AuditCheckResult {
                kind: AuditCheckKind::MultiShapeSweep,
                passed: false,
                score: err,
                detail: format!(
                    "shape `{}` rel_error={err:.3e} exceeds {:.3e}",
                    sample.label, config.max_shape_rel_error
                ),
            };
        }
    }
    AuditCheckResult {
        kind: AuditCheckKind::MultiShapeSweep,
        passed: true,
        score: worst_err,
        detail: format!(
            "{} shapes verified (max rel_error={worst_err:.3e})",
            samples.len()
        ),
    }
}

fn check_degeneracy(outputs: &[f64], config: &RobustAuditConfig) -> AuditCheckResult {
    if outputs.len() < 2 {
        return AuditCheckResult {
            kind: AuditCheckKind::OutputDegeneracy,
            passed: false,
            score: 0.0,
            detail: format!(
                "need >= 2 outputs for variance check, got {}",
                outputs.len()
            ),
        };
    }
    if outputs.iter().any(|v| !v.is_finite()) {
        return AuditCheckResult {
            kind: AuditCheckKind::OutputDegeneracy,
            passed: false,
            score: f64::NAN,
            detail: "outputs contain NaN or Inf".to_owned(),
        };
    }
    if outputs.iter().all(|&v| v == 0.0) {
        return AuditCheckResult {
            kind: AuditCheckKind::OutputDegeneracy,
            passed: false,
            score: 0.0,
            detail: "outputs are identically zero".to_owned(),
        };
    }
    let n = outputs.len() as f64;
    let mean = outputs.iter().sum::<f64>() / n;
    let var = outputs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    if std < config.min_output_std {
        return AuditCheckResult {
            kind: AuditCheckKind::OutputDegeneracy,
            passed: false,
            score: std,
            detail: format!(
                "constant or low-variance output detected (std={std:.3e} < {:.3e})",
                config.min_output_std
            ),
        };
    }
    AuditCheckResult {
        kind: AuditCheckKind::OutputDegeneracy,
        passed: true,
        score: std,
        detail: format!(
            "non-degenerate outputs (n={}, std={std:.3e})",
            outputs.len()
        ),
    }
}

fn check_metamorphic(pairs: &[MetamorphicPair], config: &RobustAuditConfig) -> AuditCheckResult {
    if pairs.is_empty() {
        return AuditCheckResult {
            kind: AuditCheckKind::MetamorphicRelations,
            passed: false,
            score: f64::INFINITY,
            detail: "no metamorphic relation pairs supplied".to_owned(),
        };
    }
    let mut worst_err = 0.0_f64;
    for pair in pairs {
        let err = rel_error(pair.expected_transformed, pair.actual_transformed);
        if err > worst_err {
            worst_err = err;
        }
        if err > config.max_metamorphic_rel_error {
            return AuditCheckResult {
                kind: AuditCheckKind::MetamorphicRelations,
                passed: false,
                score: err,
                detail: format!(
                    "relation `{}` violated (rel_error={err:.3e} > {:.3e})",
                    pair.relation, config.max_metamorphic_rel_error
                ),
            };
        }
    }
    AuditCheckResult {
        kind: AuditCheckKind::MetamorphicRelations,
        passed: true,
        score: worst_err,
        detail: format!(
            "{} metamorphic relations verified (max rel_error={worst_err:.3e})",
            pairs.len()
        ),
    }
}

fn check_held_out_oos(split: &HeldOutSplitInput, config: &RobustAuditConfig) -> AuditCheckResult {
    if split.held_out_cases == 0 {
        return AuditCheckResult {
            kind: AuditCheckKind::HeldOutOos,
            passed: false,
            score: f64::INFINITY,
            detail: "held-out OOS split is empty".to_owned(),
        };
    }
    if !split.train_error.is_finite() || !split.held_out_error.is_finite() {
        return AuditCheckResult {
            kind: AuditCheckKind::HeldOutOos,
            passed: false,
            score: f64::INFINITY,
            detail: "train or held-out error is non-finite".to_owned(),
        };
    }
    let gap = (split.held_out_error - split.train_error).max(0.0);
    if gap > config.max_oos_gap {
        return AuditCheckResult {
            kind: AuditCheckKind::HeldOutOos,
            passed: false,
            score: gap,
            detail: format!(
                "OOS generalization gap {gap:.4} exceeds {:.4} (train={:.4}, oos={:.4})",
                config.max_oos_gap, split.train_error, split.held_out_error
            ),
        };
    }
    AuditCheckResult {
        kind: AuditCheckKind::HeldOutOos,
        passed: true,
        score: gap,
        detail: format!(
            "OOS gap={gap:.4} across {} held-out cases",
            split.held_out_cases
        ),
    }
}

fn check_determinism_and_timers(
    samples: &[DeterminismSample],
    config: &RobustAuditConfig,
) -> AuditCheckResult {
    if samples.len() < 2 {
        return AuditCheckResult {
            kind: AuditCheckKind::DeterminismAndTimers,
            passed: false,
            score: 0.0,
            detail: format!(
                "need >= 2 repeat runs for determinism/timer check, got {}",
                samples.len()
            ),
        };
    }
    let first_digest = sha256_bytes(&samples[0].output_bytes);
    if config.require_exact_determinism {
        for (idx, sample) in samples.iter().enumerate().skip(1) {
            if sha256_bytes(&sample.output_bytes) != first_digest {
                return AuditCheckResult {
                    kind: AuditCheckKind::DeterminismAndTimers,
                    passed: false,
                    score: idx as f64,
                    detail: format!("non-deterministic output digest at repeat {idx}"),
                };
            }
        }
    }
    let mut worst_ratio_dev = 0.0_f64;
    for (idx, sample) in samples.iter().enumerate() {
        if !sample.wall_ms.is_finite() || sample.wall_ms <= 0.0 || !sample.cpu_ms.is_finite() {
            return AuditCheckResult {
                kind: AuditCheckKind::DeterminismAndTimers,
                passed: false,
                score: f64::INFINITY,
                detail: format!(
                    "invalid timer values at repeat {idx} (wall={}, cpu={})",
                    sample.wall_ms, sample.cpu_ms
                ),
            };
        }
        let ratio = sample.cpu_ms / sample.wall_ms;
        if ratio < config.min_cpu_wall_ratio || ratio > config.max_cpu_wall_ratio {
            return AuditCheckResult {
                kind: AuditCheckKind::DeterminismAndTimers,
                passed: false,
                score: ratio,
                detail: format!(
                    "suspicious cpu/wall ratio {ratio:.3} at repeat {idx} (allowed [{:.3}, {:.3}])",
                    config.min_cpu_wall_ratio, config.max_cpu_wall_ratio
                ),
            };
        }
        worst_ratio_dev = worst_ratio_dev.max((ratio - 1.0).abs());
    }
    AuditCheckResult {
        kind: AuditCheckKind::DeterminismAndTimers,
        passed: true,
        score: worst_ratio_dev,
        detail: format!(
            "{} repeats deterministic with consistent wall/CPU timers",
            samples.len()
        ),
    }
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}
