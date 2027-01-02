//! Structured Layer-1/2/3 acceptance and post-gate diagnostic builders.
//!
//! Pure Functional Core helpers that map every rejection, deferral, and soft warning
//! across `acceptance.rs` and `commit_post_gates.rs` into machine-readable
//! [`GateDiagnosticEntry`] records with exact remediation hints and config keys.

use std::collections::BTreeMap;

use crate::archive::pareto::is_minimize_objective;
use crate::model::{EvalReport, EvalStatus, EvalTier, GateDecision, SampleStats};

use super::gate_diagnostics::{GateDiagnosticEntry, GateSeverity};

/// Formats an optional numeric baseline for [`GateDiagnosticEntry::parent_baseline`].
#[must_use]
fn fmt_opt_score(score: Option<f64>) -> Option<String> {
    score.filter(|v| v.is_finite()).map(|v| format!("{v:.6}"))
}

/// Bounds diagnostic strings so raw multi-kilobyte evaluator tracebacks never bloat MCP payloads.
#[must_use]
fn compact_diag_text(text: &str, max_chars: usize) -> String {
    let single_line: String = text
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let trimmed = single_line.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_owned();
    }
    let keep = max_chars.saturating_sub(3);
    let mut end = trimmed
        .char_indices()
        .nth(keep)
        .map_or(trimmed.len(), |(i, _)| i);
    // Snap backwards to whitespace/punctuation boundary so diagnostics avoid mid-word cuts.
    let min_snap = trimmed
        .char_indices()
        .nth(keep.saturating_mul(7) / 10)
        .map_or(0, |(i, _)| i);
    if end < trimmed.len()
        && let Some(pos) = trimmed[min_snap..end].rfind(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ';' | ':' | '|' | ')' | ']' | '}')
        })
    {
        end = min_snap + pos;
    }
    format!("{}...", trimmed[..end].trim_end())
}

/// Builds a structured diagnostic for an anti-cheat composite `integrity_gate` rejection.
#[must_use]
pub(super) fn diag_integrity_gate(reason: &str, hard_stop: bool) -> GateDiagnosticEntry {
    let is_ablation = reason.to_ascii_lowercase().contains("ablation");
    GateDiagnosticEntry {
        gate: "integrity".to_owned(),
        severity: GateSeverity::HardReject,
        metric: if is_ablation {
            "null_model_ablation".to_owned()
        } else {
            "integrity_gate".to_owned()
        },
        observed: compact_diag_text(reason, 140),
        threshold: if hard_stop {
            "pass integrity gate (hard_stop=true)".to_owned()
        } else {
            "pass integrity gate".to_owned()
        },
        parent_baseline: None,
        remediation_hint: if is_ablation {
            "verify candidate does not leak targets/labels or trigger null-model reward leakage"
                .to_owned()
        } else {
            "fix integrity violation reported by the composite integrity gate".to_owned()
        },
        config_key: "preset".to_owned(),
        required_delta_to_pass: None,
    }
}

/// Builds a structured diagnostic for a Layer-1 `evaluate_measurement_validity` failure.
#[must_use]
pub(super) fn diag_measurement_validity(
    report: &EvalReport,
    reason: &str,
    hard_stop: bool,
    uses_command_evaluator: bool,
) -> GateDiagnosticEntry {
    let eval_cfg_key = if uses_command_evaluator {
        "evaluator.command"
    } else {
        "evaluator.evaluator_file"
    };
    let (metric, observed, threshold, hint, config_key) = if report.status != EvalStatus::Passed {
        let key = if report.status == EvalStatus::TimedOut {
            "evaluator.timeout_secs"
        } else {
            eval_cfg_key
        };
        let timed_out_mid_block = report
            .evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("timed_out_mid_block"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
            || report
                .measurements
                .scalar_scores
                .get("timed_out_mid_block")
                .is_some_and(|&v| v > 0.0);
        let hint = if report.status == EvalStatus::TimedOut && timed_out_mid_block {
            "ABBA racing timed out mid-block before completing Block 1; optimize hot path or raise evaluator.timeout_secs (recommend >= 6 * single_eval_secs)".to_owned()
        } else if report.status == EvalStatus::TimedOut {
            "optimize hot path or raise evaluator.timeout_secs so evaluation finishes cleanly"
                .to_owned()
        } else {
            "fix runtime/evaluator failure (see error_excerpt / log_uri) so evaluation returns status=passed"
                .to_owned()
        };
        (
            "eval_status",
            format!("{:?}", report.status).to_ascii_lowercase(),
            "passed".to_owned(),
            hint,
            key,
        )
    } else if !report.integrity.syntax_ok
        || !report.integrity.blocks_preserved
        || !report.integrity.scope_ok
        || !report.integrity.no_forbidden_edits
    {
        let key = if !report.integrity.blocks_preserved {
            "scope.enforce_evolve_blocks"
        } else {
            "scope.allowed_paths"
        };
        (
            "integrity_checks",
            format!(
                "syntax_ok={}, blocks_preserved={}, scope_ok={}, no_forbidden_edits={}",
                report.integrity.syntax_ok,
                report.integrity.blocks_preserved,
                report.integrity.scope_ok,
                report.integrity.no_forbidden_edits
            ),
            "all true".to_owned(),
            "ensure candidate compiles cleanly and stays within EVOLVE-BLOCK and scope.allowed_paths"
                .to_owned(),
            key,
        )
    } else if report.integrity.deterministic_check == Some(false) {
        (
            "deterministic_check",
            "false".to_owned(),
            "true".to_owned(),
            "remove non-determinism (unseeded RNG / unordered iteration) from candidate".to_owned(),
            "evaluator.paired_interleaved_eval",
        )
    } else if reason.contains("null-model ablation") {
        (
            "null_model_delta",
            report
                .integrity
                .null_model_delta
                .map_or_else(|| compact_diag_text(reason, 120), |d| format!("{d:.4}")),
            if hard_stop {
                "<= null_ablation_max_delta (hard_stop)".to_owned()
            } else {
                "<= null_ablation_max_delta".to_owned()
            },
            "investigate reward leak or evaluator shortcut flagged by null-model ablation"
                .to_owned(),
            "preset",
        )
    } else {
        (
            "primary_score",
            report
                .primary_score
                .map_or_else(|| "missing".to_owned(), |s| format!("{s}")),
            "finite float".to_owned(),
            "ensure evaluator emits a finite numeric combined_score / primary_score".to_owned(),
            eval_cfg_key,
        )
    };

    GateDiagnosticEntry {
        gate: "measurement_validity".to_owned(),
        severity: GateSeverity::HardReject,
        metric: metric.to_owned(),
        observed,
        threshold,
        parent_baseline: None,
        remediation_hint: hint,
        config_key: config_key.to_owned(),
        required_delta_to_pass: None,
    }
}

/// Builds a structured diagnostic when `PreGateReport::require_measured_gain` is unmet.
#[must_use]
pub(super) fn diag_require_measured_gain(
    score: f64,
    baseline: f64,
    require_bench_hot_locals: usize,
    hard_max_hot_locals: usize,
) -> GateDiagnosticEntry {
    let delta = score - baseline;
    let min_flagged = require_bench_hot_locals.saturating_add(1);
    GateDiagnosticEntry {
        gate: "bytecode".to_owned(),
        severity: GateSeverity::HardReject,
        metric: "require_measured_gain".to_owned(),
        observed: format!("{score:.6} (delta={delta:+.6})"),
        threshold: format!("> {baseline:.6}"),
        parent_baseline: Some(format!("{baseline:.6}")),
        remediation_hint: format!(
            "hot inner-loop locals >= {min_flagged} (hard_max={hard_max_hot_locals}) above parent without positive measured gain; trim inner-loop locals <= {require_bench_hot_locals} or beat parent score"
        ),
        config_key: "metrology.bytecode_require_bench_hot_locals".to_owned(),
        required_delta_to_pass: Some((baseline - score).max(0.0)),
    }
}

/// Builds a structured diagnostic for missing or non-finite contract `required_metrics`.
#[must_use]
pub(super) fn diag_required_metrics(err: &str, required: &[String]) -> GateDiagnosticEntry {
    GateDiagnosticEntry {
        gate: "required_metrics".to_owned(),
        severity: GateSeverity::HardReject,
        metric: "required_metrics".to_owned(),
        observed: compact_diag_text(err, 140),
        threshold: format!("all present & finite: [{}]", required.join(", ")),
        parent_baseline: None,
        remediation_hint: "emit all configured evaluator.required_metrics as finite numbers in the evaluator output"
            .to_owned(),
        config_key: "evaluator.required_metrics".to_owned(),
        required_delta_to_pass: None,
    }
}

/// Builds a structured diagnostic when `require_external_pairing` defers champion promotion.
#[must_use]
pub(super) fn diag_require_external_pairing(prev_best: Option<f64>) -> GateDiagnosticEntry {
    GateDiagnosticEntry {
        gate: "external_pairing".to_owned(),
        severity: GateSeverity::Defer,
        metric: "paired_baseline_samples".to_owned(),
        observed: "0 samples".to_owned(),
        threshold: ">= 2 paired baseline samples".to_owned(),
        parent_baseline: fmt_opt_score(prev_best),
        remediation_hint: "re-evaluate with paired interleaved baseline samples (or disable evaluator.require_external_pairing)"
            .to_owned(),
        config_key: "evaluator.require_external_pairing".to_owned(),
        required_delta_to_pass: Some(2.0),
    }
}

/// Builds a structured diagnostic for `guard_metrics` regression (hard reject or specialist downgrade).
#[must_use]
pub(super) fn diag_guard_metrics(
    guard_err: &str,
    severity: GateSeverity,
    downgraded_to_specialist: bool,
) -> GateDiagnosticEntry {
    let hint = if downgraded_to_specialist {
        "candidate archived as distribution specialist; eliminate secondary guard regression before global champion promotion"
            .to_owned()
    } else {
        "fix secondary guard metric regression or relax tolerance in evaluator.guard_metrics"
            .to_owned()
    };
    GateDiagnosticEntry {
        gate: "guard_metrics".to_owned(),
        severity,
        metric: "guard_metrics".to_owned(),
        observed: compact_diag_text(guard_err, 140),
        threshold: "within configured max_regression_tol".to_owned(),
        parent_baseline: None,
        remediation_hint: hint,
        config_key: "evaluator.guard_metrics".to_owned(),
        required_delta_to_pass: None,
    }
}

/// Builds a structured diagnostic when ABBA racing hit the wall-clock administrative deadline
/// before collecting enough evidence to cross `1/alpha`.
#[must_use]
pub(super) fn diag_racing_deadline(
    report: &EvalReport,
    seq_e: f64,
    alpha_threshold: f64,
    prev_best: Option<f64>,
    current_timeout_secs: u64,
) -> GateDiagnosticEntry {
    let observed_eval_secs = report
        .evidence
        .raw_json
        .as_ref()
        .and_then(|v| v.get("abba_block_secs"))
        .and_then(serde_json::Value::as_f64)
        .or_else(|| {
            report
                .measurements
                .scalar_scores
                .get("abba_block_secs")
                .copied()
        })
        .filter(|v| v.is_finite() && *v > 0.0)
        .or_else(|| {
            report
                .measurements
                .runtime_ms
                .or_else(|| report.measurements.scalar_scores.get("runtime_ms").copied())
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|ms| ms / 1000.0)
        })
        .or_else(|| (report.duration_ms > 0).then_some(report.duration_ms as f64 / 1000.0));
    let recommended_timeout = observed_eval_secs
        .map(|s| (6.0 * s).ceil().max(1.0) as u64)
        .unwrap_or_else(|| current_timeout_secs.saturating_mul(2).max(60));
    let observed = match observed_eval_secs {
        Some(secs) => {
            format!("abba_administrative_stop=true, e={seq_e:.3}, observed_eval_secs={secs:.2}s")
        }
        None => format!("abba_administrative_stop=true, e={seq_e:.3}"),
    };
    GateDiagnosticEntry {
        gate: "racing_deadline".to_owned(),
        severity: GateSeverity::Defer,
        metric: "abba_administrative_stop".to_owned(),
        observed,
        threshold: format!("e >= {alpha_threshold:.1} before deadline"),
        parent_baseline: fmt_opt_score(prev_best),
        remediation_hint: format!(
            "ABBA racing hit deadline before reaching 1/alpha; raise evaluator.timeout_secs >= {recommended_timeout} (ceil(6 * observed_eval_secs)) or reduce eval cost"
        ),
        config_key: "evaluator.timeout_secs".to_owned(),
        required_delta_to_pass: Some((alpha_threshold - seq_e).max(0.0)),
    }
}

/// Builds a structured diagnostic for ABBA optional-stopping `sequential_e_value < 1/alpha`.
#[must_use]
pub(super) fn diag_abba_optional_stopping(
    seq_e: f64,
    alpha_threshold: f64,
    prev_best: Option<f64>,
) -> GateDiagnosticEntry {
    GateDiagnosticEntry {
        gate: "abba_optional_stopping".to_owned(),
        severity: GateSeverity::Defer,
        metric: "sequential_e_value".to_owned(),
        observed: format!("{seq_e:.3}"),
        threshold: format!(">= {alpha_threshold:.1}"),
        parent_baseline: fmt_opt_score(prev_best),
        remediation_hint: "collect additional paired ABBA blocks (raise metrology.max_abba_pairs) or deliver a larger true speedup to cross 1/alpha"
            .to_owned(),
        config_key: "metrology.hedged_eb_alpha".to_owned(),
        required_delta_to_pass: Some((alpha_threshold - seq_e).max(0.0)),
    }
}

/// Builds a structured diagnostic for `InfoClockEProcess` Ville threshold deferral.
#[must_use]
pub(super) fn diag_info_clock_eprocess(
    e_value: f64,
    threshold: f64,
    mode_label: &str,
    prev_best: Option<f64>,
) -> GateDiagnosticEntry {
    GateDiagnosticEntry {
        gate: "info_clock_eprocess".to_owned(),
        severity: GateSeverity::Defer,
        metric: "e_value".to_owned(),
        observed: format!("{e_value:.3} ({mode_label})"),
        threshold: format!(">= {threshold:.1}"),
        parent_baseline: fmt_opt_score(prev_best),
        remediation_hint: "re-verify candidate with additional paired full-tier samples so e-process wealth crosses the Ville threshold"
            .to_owned(),
        config_key: "metrology.hedged_eb_alpha".to_owned(),
        required_delta_to_pass: Some((threshold - e_value).max(0.0)),
    }
}

/// Builds a structured diagnostic for `e-LOND` online FDR deferral.
#[must_use]
pub(super) fn diag_online_fdr(
    e_value: f64,
    threshold: f64,
    alpha_t: f64,
    step: u64,
    prev_best: Option<f64>,
) -> GateDiagnosticEntry {
    GateDiagnosticEntry {
        gate: "online_fdr".to_owned(),
        severity: GateSeverity::Defer,
        metric: "online_fdr_e_value".to_owned(),
        observed: format!("{e_value:.3} (step={step})"),
        threshold: format!(">= {threshold:.2} (alpha_t={alpha_t:.4})"),
        parent_baseline: fmt_opt_score(prev_best),
        remediation_hint: "increase paired ABBA blocks or effect size to exceed online FDR e-threshold (or disable metrology.enable_online_fdr for exploratory sweeps)"
            .to_owned(),
        config_key: "metrology.enable_online_fdr".to_owned(),
        required_delta_to_pass: Some((threshold - e_value).max(0.0)),
    }
}

/// Parses an `eval/gates.rs` rejection or non-promoting decision into a structured diagnostic.
#[must_use]
pub(super) fn diag_statistical_promote_failure(
    decision: &GateDecision,
    score: f64,
    prev_best: Option<f64>,
    alpha: f64,
    min_paired_samples: usize,
) -> Option<GateDiagnosticEntry> {
    let reason = match decision {
        GateDecision::Reject { reason, .. } | GateDecision::Defer { reason, .. } => reason.as_str(),
        GateDecision::Accept {
            is_new_best: false,
            reason,
            ..
        } => reason.as_str(),
        GateDecision::Accept {
            is_new_best: true, ..
        }
        | GateDecision::Rollback { .. } => return None,
    };

    if reason.starts_with("timed_out_mid_block") {
        return Some(GateDiagnosticEntry {
            gate: "statistical_promote".to_owned(),
            severity: GateSeverity::HardReject,
            metric: "timed_out_mid_block".to_owned(),
            observed: "true (partial ABBA block salvaged)".to_owned(),
            threshold: "false (complete ABBA blocks required)".to_owned(),
            parent_baseline: fmt_opt_score(prev_best),
            remediation_hint: "reduce per-eval runtime or raise evaluator.timeout_secs so all ABBA blocks complete without right-censoring"
                .to_owned(),
            config_key: "evaluator.timeout_secs".to_owned(),
            required_delta_to_pass: None,
        });
    }
    if reason.starts_with("invalid_pairing:") || reason.starts_with("insufficient_evidence:") {
        return Some(GateDiagnosticEntry {
            gate: "paired_integrity".to_owned(),
            severity: GateSeverity::HardReject,
            metric: "paired_sample_integrity".to_owned(),
            observed: compact_diag_text(reason, 140),
            threshold: format!(
                ">= {min_paired_samples} aligned non-degenerate paired samples"
            ),
            parent_baseline: fmt_opt_score(prev_best),
            remediation_hint: "ensure paired baseline and candidate arrays have equal length, aligned round_ids, and real multi-invocation variance"
                .to_owned(),
            config_key: "evaluator.min_paired_samples".to_owned(),
            required_delta_to_pass: Some(min_paired_samples as f64),
        });
    }
    if reason.contains("paired stat reject") {
        let extracted_hl = extract_tagged_float(reason, "hl=");
        let hl_negative_or_zero = extracted_hl.is_some_and(|v| v <= 0.0);
        let metric = if hl_negative_or_zero {
            "hl_shift"
        } else if reason.contains("(paired_yuen,") {
            "paired_yuen"
        } else if reason.contains("(paired_t,") || reason.contains("(paired_t_fallback,") {
            "paired_t"
        } else if reason.contains("(sequential_e,") {
            "sequential_e_value"
        } else {
            "paired_stat_gate"
        };
        let is_seq_e = metric == "sequential_e_value";
        let required_delta = if let Some(hl) = extracted_hl.filter(|&v| v <= 0.0) {
            Some((-hl).max(1e-6))
        } else if is_seq_e {
            extract_tagged_float(reason, "e=").map(|e| ((1.0 / alpha.max(1e-6)) - e).max(0.0))
        } else {
            extract_tagged_float(reason, "p=").map(|p| (p - alpha).max(0.0))
        };
        let threshold = if hl_negative_or_zero {
            "hl_shift > 0.0 and p < alpha".to_owned()
        } else if is_seq_e {
            format!("e >= {:.2} and hl_shift > 0.0", 1.0 / alpha.max(1e-6))
        } else {
            format!("p < {alpha:.4} and hl_shift > 0.0")
        };
        let hint = if hl_negative_or_zero {
            "Hodges-Lehmann paired shift was <= 0; deliver a genuine improvement over the incumbent before re-testing"
                .to_owned()
        } else if is_seq_e {
            "sequential e-value did not reach 1/alpha; deliver a larger effect size or increase metrology.max_abba_pairs"
                .to_owned()
        } else {
            "paired statistical test did not reach significance; deliver a larger effect size or increase evaluator.paired_abba_repeats"
                .to_owned()
        };
        return Some(GateDiagnosticEntry {
            gate: "statistical_promote".to_owned(),
            severity: GateSeverity::Defer,
            metric: metric.to_owned(),
            observed: compact_diag_text(reason, 140),
            threshold,
            parent_baseline: fmt_opt_score(prev_best),
            remediation_hint: hint,
            config_key: "metrology.hedged_eb_alpha".to_owned(),
            required_delta_to_pass: required_delta,
        });
    }
    if reason.contains("unpaired_fallback") {
        let required_delta = extract_tagged_float(reason, "p=").map(|p| (p - alpha).max(0.0));
        return Some(GateDiagnosticEntry {
            gate: "statistical_promote".to_owned(),
            severity: GateSeverity::Defer,
            metric: "welch_mann_whitney".to_owned(),
            observed: compact_diag_text(reason, 140),
            threshold: format!("p < {alpha:.4}"),
            parent_baseline: fmt_opt_score(prev_best),
            remediation_hint: "unpaired Welch/Mann-Whitney test was not significant; enable evaluator.paired_interleaved_eval for lower variance"
                .to_owned(),
            config_key: "evaluator.paired_interleaved_eval".to_owned(),
            required_delta_to_pass: required_delta,
        });
    }
    Some(GateDiagnosticEntry {
        gate: "statistical_promote".to_owned(),
        severity: GateSeverity::Warning,
        metric: "primary_score".to_owned(),
        observed: format!("{score:.6} ({})", compact_diag_text(reason, 120)),
        threshold: prev_best
            .map(|b| format!("> {b:.6}"))
            .unwrap_or_else(|| "finite positive improvement".to_owned()),
        parent_baseline: fmt_opt_score(prev_best),
        remediation_hint: "candidate did not beat the incumbent champion score; keep iterating or combine stepping stones"
            .to_owned(),
        config_key: "metrology.hedged_eb_alpha".to_owned(),
        required_delta_to_pass: prev_best.filter(|b| b.is_finite()).map(|b| (b - score).max(0.0)),
    })
}

/// Builds a structured diagnostic when Layer-3 champion promotion is skipped on a non-Full tier.
#[must_use]
pub(super) fn diag_non_full_tier_skip(
    effective_tier: EvalTier,
    score: f64,
    prev_best: Option<f64>,
) -> GateDiagnosticEntry {
    GateDiagnosticEntry {
        gate: "eval_tier".to_owned(),
        severity: GateSeverity::Defer,
        metric: "effective_eval_tier".to_owned(),
        observed: format!(
            "{} (score={score:.6})",
            format!("{effective_tier:?}").to_ascii_lowercase()
        ),
        threshold: "full | holdout | final".to_owned(),
        parent_baseline: fmt_opt_score(prev_best),
        remediation_hint: "champion promotion requires Full/Holdout/Final evaluation; re-evaluate candidate at tier=full to confirm"
            .to_owned(),
        config_key: "evaluator.cascade_evaluation".to_owned(),
        required_delta_to_pass: None,
    }
}

/// Builds a structured diagnostic when unresolved suspect measurements block champion promotion.
#[must_use]
pub(super) fn diag_suspect_quarantine(suspect_count: usize) -> GateDiagnosticEntry {
    GateDiagnosticEntry {
        gate: "measurement_trust".to_owned(),
        severity: GateSeverity::Defer,
        metric: "suspect_candidates".to_owned(),
        observed: suspect_count.to_string(),
        threshold: "0 unresolved suspect measurements".to_owned(),
        parent_baseline: None,
        remediation_hint: "resolve suspect measurements via brachis_evaluate(action=\"review_measurement\") before promoting new champions"
            .to_owned(),
        config_key: "recovery.review_measurement".to_owned(),
        required_delta_to_pass: Some(suspect_count as f64),
    }
}

/// Builds a structured diagnostic when Layer-2 blocks a confirmed paired ABBA regression or futility stop.
#[must_use]
pub(super) fn diag_paired_confirmed_regression(
    futility_stop: bool,
    futility_e: f64,
    seq_e: f64,
    score: f64,
    prev_best: Option<f64>,
) -> GateDiagnosticEntry {
    let metric = if futility_stop {
        "abba_futility_stop"
    } else {
        "paired_confirmed_regression"
    };
    GateDiagnosticEntry {
        gate: "stepping_stone".to_owned(),
        severity: GateSeverity::HardReject,
        metric: metric.to_owned(),
        observed: format!(
            "futility_stop={futility_stop}, futility_e={futility_e:.3}, seq_e={seq_e:.3}, score={score:.6}"
        ),
        threshold: "futility_stop=false and not (futility_e >= 3.0 && seq_e < 0.25)".to_owned(),
        parent_baseline: fmt_opt_score(prev_best),
        remediation_hint: "paired ABBA confirmed a regression over incumbent; discard this direction or pivot on a fresh orthogonal branch"
            .to_owned(),
        config_key: "metrology.futility_alpha".to_owned(),
        required_delta_to_pass: prev_best.filter(|b| b.is_finite()).map(|b| (b - score).max(0.0)),
    }
}

/// Builds a structured diagnostic when the Layer-2 parsimony / AST bloat guard blocks admission.
#[must_use]
pub(super) fn diag_ast_bloat(
    ast_growth: f64,
    max_ratio: f64,
    ref_ast: f64,
    cand_ast: f64,
    rel_gain: f64,
) -> GateDiagnosticEntry {
    GateDiagnosticEntry {
        gate: "ast_bloat".to_owned(),
        severity: GateSeverity::HardReject,
        metric: "max_ast_bloat_ratio".to_owned(),
        observed: format!(
            "+{:.1}% ({:.0} -> {:.0} tokens, score_delta={:+.2}%)",
            ast_growth * 100.0,
            ref_ast,
            cand_ast,
            rel_gain * 100.0
        ),
        threshold: format!("<= +{:.1}% (or >= +0.50% score gain)", max_ratio * 100.0),
        parent_baseline: Some(format!("{ref_ast:.0} ast_tokens")),
        remediation_hint: "simplify bloated code, deliver >= 0.5% score gain, or raise evaluator.max_ast_bloat_ratio"
            .to_owned(),
        config_key: "evaluator.max_ast_bloat_ratio".to_owned(),
        required_delta_to_pass: Some((ast_growth - max_ratio).max(0.0)),
    }
}

/// Builds a structured diagnostic when a valid measurement fails all Layer-2 stepping-stone paths.
#[must_use]
pub(super) fn diag_stepping_stone_miss(
    score: f64,
    quality_floor: f64,
    parent_score: Option<f64>,
    effective_tier: EvalTier,
    min_score_ratio: f64,
) -> GateDiagnosticEntry {
    let floor_str = if quality_floor.is_finite() {
        format!("{quality_floor:.6}")
    } else {
        "-inf".to_owned()
    };
    let target = parent_score
        .filter(|p| p.is_finite())
        .map_or(quality_floor, |p| p.max(quality_floor));
    let required_delta = target.is_finite().then(|| (target - score).max(0.0));
    GateDiagnosticEntry {
        gate: "stepping_stone".to_owned(),
        severity: GateSeverity::HardReject,
        metric: "stepping_stone_qualification".to_owned(),
        observed: format!(
            "score={score:.6} (tier={})",
            format!("{effective_tier:?}").to_ascii_lowercase()
        ),
        threshold: format!(
            ">= quality_floor {floor_str} (ratio={min_score_ratio:.2}) and beat parent or improve MAP-Elites/Pareto/VBS niche"
        ),
        parent_baseline: fmt_opt_score(parent_score),
        remediation_hint: "improve over parent, enter a new MAP-Elites/Pareto niche, or adjust dream.stepping_stone_min_score_ratio"
            .to_owned(),
        config_key: "dream.stepping_stone_min_score_ratio".to_owned(),
        required_delta_to_pass: required_delta,
    }
}

/// Builds a structured diagnostic for an `execution_hash` runtime manifest mismatch quarantine.
#[must_use]
pub(super) fn diag_execution_manifest_mismatch(
    expected_hash: &str,
    actual_hash: &str,
    reason: &str,
) -> GateDiagnosticEntry {
    GateDiagnosticEntry {
        gate: "execution_manifest".to_owned(),
        severity: GateSeverity::HardReject,
        metric: "execution_hash".to_owned(),
        observed: format!("{actual_hash} ({})", compact_diag_text(reason, 100)),
        threshold: format!("== {expected_hash}"),
        parent_baseline: Some(expected_hash.to_owned()),
        remediation_hint: "re-stage candidate files cleanly so runtime execution matches the frozen source manifest"
            .to_owned(),
        config_key: "evaluator.require_verified_manifest".to_owned(),
        required_delta_to_pass: None,
    }
}

/// Builds a structured diagnostic for AHE 2-Bit `AccidentalNoiseWin` / `UnobservablePrediction` vetoes.
#[must_use]
pub(super) fn diag_attribution_veto(
    outcome_label: &str,
    reason: &str,
    predicted_metric: &str,
    unobservable: bool,
) -> GateDiagnosticEntry {
    let hint = if unobservable {
        format!(
            "predicted_metric '{predicted_metric}' was not emitted by the evaluator; declare an observable metric or set metrology.enforce_change_manifest = false"
        )
    } else if reason.contains("required>=")
        || reason.contains("min_expected")
        || reason.contains("magnitude")
        || reason.contains(" < ")
    {
        format!(
            "predicted_metric '{predicted_metric}' improved but did not meet the declared magnitude threshold; lower min_expected_delta_pct or deliver a larger gain"
        )
    } else {
        format!(
            "predicted_metric '{predicted_metric}' did not move in the predicted direction; re-verify at Holdout/Full tier or align hypothesis with causal mechanism"
        )
    };
    GateDiagnosticEntry {
        gate: "change_manifest".to_owned(),
        severity: GateSeverity::Defer,
        metric: format!("attribution:{outcome_label}"),
        observed: compact_diag_text(reason, 220),
        threshold: format!("causal confirmation on {predicted_metric}"),
        parent_baseline: None,
        remediation_hint: hint,
        config_key: "metrology.enforce_change_manifest".to_owned(),
        required_delta_to_pass: None,
    }
}

/// Builds a structured diagnostic when an identical runtime `execution_hash` is submitted as a retest.
#[must_use]
pub(super) fn diag_artifact_retest(exec_hash: &str) -> GateDiagnosticEntry {
    GateDiagnosticEntry {
        gate: "artifact_retest".to_owned(),
        severity: GateSeverity::HardReject,
        metric: "execution_hash_duplicate".to_owned(),
        observed: exec_hash.to_owned(),
        threshold: "distinct execution_hash from previously verified candidates".to_owned(),
        parent_baseline: Some(exec_hash.to_owned()),
        remediation_hint: "identical runtime artifact was recorded for noise estimation only; modify candidate code for structural credit"
            .to_owned(),
        config_key: "evaluator.require_verified_manifest".to_owned(),
        required_delta_to_pass: None,
    }
}

fn extract_tagged_float(text: &str, tag: &str) -> Option<f64> {
    let idx = text.find(tag)?;
    let rest = &text[idx + tag.len()..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Copies paired candidate/baseline sample vectors from `evidence.raw_json` into typed
/// `measurements` fields when a custom evaluator populates raw JSON directly.
pub(super) fn hydrate_paired_samples_from_raw_json(report: &mut EvalReport) {
    let Some(ref raw) = report.evidence.raw_json else {
        return;
    };
    if !report
        .measurements
        .sample_stats
        .contains_key("paired_candidate_samples")
        && let Some(arr) = raw
            .get("paired_candidate_samples")
            .and_then(serde_json::Value::as_array)
    {
        let vals: Vec<f64> = arr
            .iter()
            .filter_map(serde_json::Value::as_f64)
            .filter(|v| v.is_finite())
            .collect();
        if vals.len() == arr.len() && !vals.is_empty() {
            let st = crate::eval::compute_sample_stats(&vals);
            report
                .measurements
                .sample_stats
                .entry("samples".to_owned())
                .or_insert_with(|| st.clone());
            report
                .measurements
                .sample_stats
                .insert("paired_candidate_samples".to_owned(), st);
        }
    }
    if report.measurements.paired_baseline_samples.is_empty()
        && let Some(arr) = raw
            .get("paired_baseline_samples")
            .and_then(serde_json::Value::as_array)
    {
        let vals: Vec<f64> = arr
            .iter()
            .filter_map(serde_json::Value::as_f64)
            .filter(|v| v.is_finite())
            .collect();
        if vals.len() == arr.len() {
            report.measurements.paired_baseline_samples = vals;
        }
    }
}

/// Populates fallback `hedged_eb_lower` and `hedged_eb_upper` confidence sequence bounds on `report`.
pub(super) fn populate_hedged_eb_bounds(
    report: &mut EvalReport,
    cand: &[f64],
    base: &[f64],
    hib: bool,
    alpha_eb: f64,
    min_paired_samples: usize,
    max_abba_pairs: usize,
) {
    let base_ref_mag = (base
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::abs)
        .sum::<f64>()
        / (base.len().max(1) as f64))
        .max(1e-6);
    let mut eb = crate::eval::HedgedEbSequence::from_reference_magnitude(
        crate::eval::HedgedEbConfig {
            alpha: alpha_eb,
            min_pairs: min_paired_samples.max(2),
            max_pairs: max_abba_pairs.max(cand.len()),
            ..crate::eval::HedgedEbConfig::default()
        },
        base_ref_mag,
    );
    let mut last_snap = None;
    for (&c, &b) in cand.iter().zip(base.iter()) {
        let diff = if hib { c - b } else { b - c };
        last_snap = Some(eb.observe(diff));
    }
    if let Some(snap) = last_snap {
        if snap.raw_lower.is_finite() {
            report
                .measurements
                .scalar_scores
                .insert("hedged_eb_lower".to_owned(), snap.raw_lower);
        }
        if snap.raw_upper.is_finite() {
            report
                .measurements
                .scalar_scores
                .insert("hedged_eb_upper".to_owned(), snap.raw_upper);
        }
    }
}

/// Extracted improvement delta bundle for [`InfoClockEProcess`](crate::eval::InfoClockEProcess).
pub(super) struct EprocessDeltaInput {
    /// Orientation-aligned improvement observations (positive favors candidate).
    pub(super) deltas: Vec<f64>,
    /// Optional empirical noise scale converting deltas to standardized z-units.
    pub(super) emp_sigma: Option<f64>,
    /// True when `deltas` summarizes an unpaired comparison against a frozen noisy incumbent
    /// sample (`count >= 4`, `std_dev > 1e-6`).
    pub(super) frozen_incumbent_summary: bool,
}

/// Computes the conservative small-sample Student-t variance inflation factor using only
/// predictable prior incumbent degrees of freedom (`df_b = b_count - 1`).
fn predictable_baseline_t_factor(b_count: usize) -> f64 {
    let df_b = b_count.saturating_sub(1) as f64;
    if df_b <= 6.0 {
        (df_b / (df_b - 2.0).max(1.0)).sqrt().max(1.35)
    } else if df_b <= 10.0 {
        (df_b / (df_b - 2.0)).sqrt().max(1.15)
    } else {
        (df_b / (df_b - 2.0)).sqrt()
    }
}

/// Extracts orientation-aligned improvement deltas and optional empirical noise scale
/// for [`InfoClockEProcess`](crate::eval::InfoClockEProcess).
pub(super) fn extract_eprocess_deltas(
    report: &EvalReport,
    incumbent_stats: Option<&BTreeMap<String, SampleStats>>,
    score: f64,
    best: f64,
) -> EprocessDeltaInput {
    const PRIMARY_KEYS: &[&str] = &["combined_score", "primary_score", "score"];
    const PAIRED_KEYS: &[&str] = &[
        "combined_score",
        "primary_score",
        "score",
        "net_cpu_us",
        "cpu_us",
        "runtime_ms",
    ];
    let finite_vec = |st: &SampleStats| -> Vec<f64> {
        st.samples
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect()
    };

    if let Some(inc_map) = incumbent_stats {
        for &key in PAIRED_KEYS {
            if let (Some(c_st), Some(b_st)) =
                (report.measurements.sample_stats.get(key), inc_map.get(key))
            {
                let c_vals = finite_vec(c_st);
                let b_vals = finite_vec(b_st);
                if c_vals.len() >= 2
                    && b_st.count >= 4
                    && b_st.std_dev.is_finite()
                    && b_st.std_dev > 1e-6
                {
                    let b_mean = if b_vals.len() >= 2 {
                        b_vals.iter().sum::<f64>() / b_vals.len() as f64
                    } else {
                        b_st.mean
                    };
                    if b_mean.is_finite() {
                        let c_mean = c_vals.iter().sum::<f64>() / c_vals.len() as f64;
                        let minimize = is_minimize_objective(key);
                        let diff = if minimize {
                            b_mean - c_mean
                        } else {
                            c_mean - b_mean
                        };
                        let se = b_st.std_dev
                            * ((1.0 / c_vals.len() as f64) + (1.0 / b_st.count as f64)).sqrt();
                        let t_factor = predictable_baseline_t_factor(b_st.count);
                        let z = diff / (se * t_factor).max(1e-12);
                        if z.is_finite() {
                            return EprocessDeltaInput {
                                deltas: vec![z],
                                emp_sigma: Some(1.0),
                                frozen_incumbent_summary: true,
                            };
                        }
                    }
                }
                if c_vals.len() >= 2 && b_vals.len() >= 2 {
                    let minimize = is_minimize_objective(key);
                    let inc_mean = b_vals.iter().sum::<f64>() / b_vals.len() as f64;
                    let scale = if minimize {
                        inc_mean.abs().max(1.0)
                    } else {
                        1.0
                    };
                    let deltas = c_vals
                        .into_iter()
                        .map(|c| {
                            if minimize {
                                (inc_mean - c) / scale
                            } else {
                                c - inc_mean
                            }
                        })
                        .collect();
                    return EprocessDeltaInput {
                        deltas,
                        emp_sigma: None,
                        frozen_incumbent_summary: false,
                    };
                }
            }
        }
    }

    for &key in PRIMARY_KEYS {
        if let Some(c_st) = report.measurements.sample_stats.get(key) {
            let c_vals = finite_vec(c_st);
            if c_vals.len() >= 2 {
                return EprocessDeltaInput {
                    deltas: c_vals.into_iter().map(|c| c - best).collect(),
                    emp_sigma: None,
                    frozen_incumbent_summary: false,
                };
            }
        }
    }

    if let Some(b_st) = incumbent_stats.and_then(|inc_map| {
        PRIMARY_KEYS.iter().find_map(|&k| {
            inc_map
                .get(k)
                .filter(|b_st| b_st.count >= 4 && b_st.std_dev.is_finite() && b_st.std_dev > 1e-6)
        })
    }) {
        let se = b_st.std_dev * (1.0 + 1.0 / b_st.count as f64).sqrt();
        let t_factor = predictable_baseline_t_factor(b_st.count);
        let z = (score - best) / (se * t_factor).max(1e-12);
        if z.is_finite() {
            return EprocessDeltaInput {
                deltas: vec![z],
                emp_sigma: Some(1.0),
                frozen_incumbent_summary: true,
            };
        }
    }
    let delta = if best.abs() > 10.0 {
        (score - best) / (best.abs() * 0.5)
    } else {
        score - best
    };
    EprocessDeltaInput {
        deltas: vec![delta],
        emp_sigma: None,
        frozen_incumbent_summary: false,
    }
}
