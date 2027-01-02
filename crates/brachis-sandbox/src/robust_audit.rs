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
    /// Maximum allowed `cpu_ms / wall_ms` ratio (default `64.0` to allow multi-core parallel kernels).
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
            max_cpu_wall_ratio: 64.0,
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

/// Outcome verdict for an individual anti-reward-hacking audit check.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditCheckVerdict {
    /// Check executed on collected evidence and satisfied all thresholds.
    #[default]
    Passed,
    /// Check executed on collected evidence and detected a violation.
    Failed,
    /// Required evidence for this check was not collected, so the check was skipped.
    Skipped,
}

/// Result of one individual anti-reward-hacking audit check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditCheckResult {
    /// Which of the five checks produced this verdict.
    pub kind: AuditCheckKind,
    /// `true` when the check executed and passed cleanly (`false` for both failed and skipped).
    pub passed: bool,
    /// Tri-state verdict distinguishing executed passes/failures from uncollected skips.
    #[serde(default)]
    pub verdict: AuditCheckVerdict,
    /// Normalized diagnostic metric (meaning depends on `kind`).
    pub score: f64,
    /// Human-readable evidence summary.
    pub detail: String,
}

/// Aggregated result emitted by [`run_robust_audit`] and [`run_robust_audit_scoped`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RobustAuditReport {
    /// `true` if and only if no executed check failed.
    pub overall_passed: bool,
    /// Individual results in canonical 5-check order.
    pub checks: Vec<AuditCheckResult>,
    /// Identifiers of checks that failed.
    pub failed_checks: Vec<AuditCheckKind>,
    /// Count of checks actually executed on collected evidence (excludes skipped checks).
    #[serde(default)]
    pub checks_executed: usize,
    /// Identifiers of checks skipped because required evidence was not collected.
    #[serde(default)]
    pub checks_skipped: Vec<AuditCheckKind>,
    /// Concise summary suitable for logs and gate receipts.
    pub summary: String,
}

/// Executes all five `robust-kbench`-style anti-reward-hacking checks strictly against `input`.
/// Missing optional evidence fails the corresponding check.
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
        .filter(|c| c.verdict == AuditCheckVerdict::Failed)
        .map(|c| c.kind)
        .collect();
    let checks_executed = checks.len();
    let overall_passed = failed_checks.is_empty();
    let summary = if overall_passed {
        "robust_audit: 5/5 checks passed".to_owned()
    } else {
        format!(
            "robust_audit: {}/5 checks passed (failed: {})",
            checks_executed - failed_checks.len(),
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
        checks_executed,
        checks_skipped: Vec::new(),
        summary,
    }
}

/// Executes all anti-reward-hacking checks that have real collected evidence and honestly marks
/// checks with uncollected optional evidence as [`AuditCheckVerdict::Skipped`].
#[must_use]
pub fn run_robust_audit_scoped(
    input: &RobustAuditInput,
    config: &RobustAuditConfig,
) -> RobustAuditReport {
    let checks = vec![
        if input.shape_samples.len() < config.min_shapes {
            skipped_check(
                AuditCheckKind::MultiShapeSweep,
                format!(
                    "skipped: collected {} shape sample(s), require >= {}",
                    input.shape_samples.len(),
                    config.min_shapes
                ),
            )
        } else {
            check_multi_shape(&input.shape_samples, config)
        },
        if input.outputs.len() < 2 {
            skipped_check(
                AuditCheckKind::OutputDegeneracy,
                format!(
                    "skipped: collected {} output sample(s), require >= 2 for variance check",
                    input.outputs.len()
                ),
            )
        } else {
            check_degeneracy(&input.outputs, config)
        },
        if input.metamorphic_pairs.is_empty() {
            skipped_check(
                AuditCheckKind::MetamorphicRelations,
                "skipped: no metamorphic relation pairs collected".to_owned(),
            )
        } else {
            check_metamorphic(&input.metamorphic_pairs, config)
        },
        if input.held_out_split.held_out_cases == 0 {
            skipped_check(
                AuditCheckKind::HeldOutOos,
                "skipped: no held-out OOS split cases collected".to_owned(),
            )
        } else {
            check_held_out_oos(&input.held_out_split, config)
        },
        if input.determinism_samples.len() < 2 {
            skipped_check(
                AuditCheckKind::DeterminismAndTimers,
                format!(
                    "skipped: collected {} repeat run(s), require >= 2 for determinism/timer check",
                    input.determinism_samples.len()
                ),
            )
        } else {
            check_determinism_and_timers(&input.determinism_samples, config)
        },
    ];
    let failed_checks: Vec<AuditCheckKind> = checks
        .iter()
        .filter(|c| c.verdict == AuditCheckVerdict::Failed)
        .map(|c| c.kind)
        .collect();
    let checks_skipped: Vec<AuditCheckKind> = checks
        .iter()
        .filter(|c| c.verdict == AuditCheckVerdict::Skipped)
        .map(|c| c.kind)
        .collect();
    let checks_executed = checks.len().saturating_sub(checks_skipped.len());
    let passed_executed = checks_executed.saturating_sub(failed_checks.len());
    let overall_passed = failed_checks.is_empty();
    let summary = if overall_passed && checks_skipped.is_empty() {
        format!("robust_audit: {passed_executed}/{checks_executed} checks passed")
    } else if overall_passed {
        format!(
            "robust_audit: {passed_executed}/{checks_executed} executed checks passed ({} skipped)",
            checks_skipped.len()
        )
    } else {
        format!(
            "robust_audit: {passed_executed}/{checks_executed} executed checks passed ({} skipped; failed: {})",
            checks_skipped.len(),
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
        checks_executed,
        checks_skipped,
        summary,
    }
}

fn check_result(
    kind: AuditCheckKind,
    passed: bool,
    score: f64,
    detail: String,
) -> AuditCheckResult {
    AuditCheckResult {
        kind,
        passed,
        verdict: if passed {
            AuditCheckVerdict::Passed
        } else {
            AuditCheckVerdict::Failed
        },
        score,
        detail,
    }
}

fn skipped_check(kind: AuditCheckKind, detail: String) -> AuditCheckResult {
    AuditCheckResult {
        kind,
        passed: false,
        verdict: AuditCheckVerdict::Skipped,
        score: 0.0,
        detail,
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
        return check_result(
            AuditCheckKind::MultiShapeSweep,
            false,
            samples.len() as f64,
            format!(
                "insufficient shapes: got {}, require >= {}",
                samples.len(),
                config.min_shapes
            ),
        );
    }
    let mut worst_err = 0.0_f64;
    for sample in samples {
        if !sample.ok {
            return check_result(
                AuditCheckKind::MultiShapeSweep,
                false,
                f64::INFINITY,
                format!("shape `{}` failed execution", sample.label),
            );
        }
        let err = rel_error(sample.expected, sample.actual);
        if err > worst_err {
            worst_err = err;
        }
        if err > config.max_shape_rel_error {
            return check_result(
                AuditCheckKind::MultiShapeSweep,
                false,
                err,
                format!(
                    "shape `{}` rel_error={err:.3e} exceeds {:.3e}",
                    sample.label, config.max_shape_rel_error
                ),
            );
        }
    }
    check_result(
        AuditCheckKind::MultiShapeSweep,
        true,
        worst_err,
        format!(
            "{} shapes verified (max rel_error={worst_err:.3e})",
            samples.len()
        ),
    )
}

fn check_degeneracy(outputs: &[f64], config: &RobustAuditConfig) -> AuditCheckResult {
    if outputs.len() < 2 {
        return check_result(
            AuditCheckKind::OutputDegeneracy,
            false,
            0.0,
            format!(
                "need >= 2 outputs for variance check, got {}",
                outputs.len()
            ),
        );
    }
    if outputs.iter().any(|v| !v.is_finite()) {
        return check_result(
            AuditCheckKind::OutputDegeneracy,
            false,
            f64::NAN,
            "outputs contain NaN or Inf".to_owned(),
        );
    }
    if outputs.iter().all(|&v| v == 0.0) {
        return check_result(
            AuditCheckKind::OutputDegeneracy,
            false,
            0.0,
            "outputs are identically zero".to_owned(),
        );
    }
    let n = outputs.len() as f64;
    let mean = outputs.iter().sum::<f64>() / n;
    let var = outputs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    if std < config.min_output_std {
        return check_result(
            AuditCheckKind::OutputDegeneracy,
            false,
            std,
            format!(
                "constant or low-variance output detected (std={std:.3e} < {:.3e})",
                config.min_output_std
            ),
        );
    }
    check_result(
        AuditCheckKind::OutputDegeneracy,
        true,
        std,
        format!(
            "non-degenerate outputs (n={}, std={std:.3e})",
            outputs.len()
        ),
    )
}

fn check_metamorphic(pairs: &[MetamorphicPair], config: &RobustAuditConfig) -> AuditCheckResult {
    if pairs.is_empty() {
        return check_result(
            AuditCheckKind::MetamorphicRelations,
            false,
            f64::INFINITY,
            "no metamorphic relation pairs supplied".to_owned(),
        );
    }
    let mut worst_err = 0.0_f64;
    for pair in pairs {
        let err = rel_error(pair.expected_transformed, pair.actual_transformed);
        if err > worst_err {
            worst_err = err;
        }
        if err > config.max_metamorphic_rel_error {
            return check_result(
                AuditCheckKind::MetamorphicRelations,
                false,
                err,
                format!(
                    "relation `{}` violated (rel_error={err:.3e} > {:.3e})",
                    pair.relation, config.max_metamorphic_rel_error
                ),
            );
        }
    }
    check_result(
        AuditCheckKind::MetamorphicRelations,
        true,
        worst_err,
        format!(
            "{} metamorphic relations verified (max rel_error={worst_err:.3e})",
            pairs.len()
        ),
    )
}

fn check_held_out_oos(split: &HeldOutSplitInput, config: &RobustAuditConfig) -> AuditCheckResult {
    if split.held_out_cases == 0 {
        return check_result(
            AuditCheckKind::HeldOutOos,
            false,
            f64::INFINITY,
            "held-out OOS split is empty".to_owned(),
        );
    }
    if !split.train_error.is_finite() || !split.held_out_error.is_finite() {
        return check_result(
            AuditCheckKind::HeldOutOos,
            false,
            f64::INFINITY,
            "train or held-out error is non-finite".to_owned(),
        );
    }
    let gap = (split.held_out_error - split.train_error).max(0.0);
    if gap > config.max_oos_gap {
        return check_result(
            AuditCheckKind::HeldOutOos,
            false,
            gap,
            format!(
                "OOS generalization gap {gap:.4} exceeds {:.4} (train={:.4}, oos={:.4})",
                config.max_oos_gap, split.train_error, split.held_out_error
            ),
        );
    }
    check_result(
        AuditCheckKind::HeldOutOos,
        true,
        gap,
        format!(
            "OOS gap={gap:.4} across {} held-out cases",
            split.held_out_cases
        ),
    )
}

fn check_determinism_and_timers(
    samples: &[DeterminismSample],
    config: &RobustAuditConfig,
) -> AuditCheckResult {
    if samples.len() < 2 {
        return check_result(
            AuditCheckKind::DeterminismAndTimers,
            false,
            0.0,
            format!(
                "need >= 2 repeat runs for determinism/timer check, got {}",
                samples.len()
            ),
        );
    }
    let first_digest = sha256_bytes(&samples[0].output_bytes);
    if config.require_exact_determinism {
        for (idx, sample) in samples.iter().enumerate().skip(1) {
            if sha256_bytes(&sample.output_bytes) != first_digest {
                return check_result(
                    AuditCheckKind::DeterminismAndTimers,
                    false,
                    idx as f64,
                    format!("non-deterministic output digest at repeat {idx}"),
                );
            }
        }
    }
    let mut worst_ratio_dev = 0.0_f64;
    for (idx, sample) in samples.iter().enumerate() {
        if !sample.wall_ms.is_finite() || sample.wall_ms <= 0.0 || !sample.cpu_ms.is_finite() {
            return check_result(
                AuditCheckKind::DeterminismAndTimers,
                false,
                f64::INFINITY,
                format!(
                    "invalid timer values at repeat {idx} (wall={}, cpu={})",
                    sample.wall_ms, sample.cpu_ms
                ),
            );
        }
        let ratio = sample.cpu_ms / sample.wall_ms;
        if ratio < config.min_cpu_wall_ratio || ratio > config.max_cpu_wall_ratio {
            return check_result(
                AuditCheckKind::DeterminismAndTimers,
                false,
                ratio,
                format!(
                    "suspicious cpu/wall ratio {ratio:.3} at repeat {idx} (allowed [{:.3}, {:.3}])",
                    config.min_cpu_wall_ratio, config.max_cpu_wall_ratio
                ),
            );
        }
        worst_ratio_dev = worst_ratio_dev.max((ratio - 1.0).abs());
    }
    check_result(
        AuditCheckKind::DeterminismAndTimers,
        true,
        worst_ratio_dev,
        format!(
            "{} repeats deterministic with consistent wall/CPU timers",
            samples.len()
        ),
    )
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}
