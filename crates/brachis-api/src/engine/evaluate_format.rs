//! Output formatting, token-budget trimming, request hashing, and paradigm recording
//! helpers for `brachis_evaluate`.

use std::collections::BTreeMap;

use brachis_core::eval::manifest::sha256_hex;
use brachis_core::governor::{CommitResult, EngineHandle};
use brachis_core::model::*;
use brachis_core::selection::compute_amdahl_attribution;
use chrono::Utc;
use serde_json::Value;
use uuid::Uuid;

use super::{bottleneck_dtos, gate_reason, round_dp};
use crate::types::*;

pub(super) struct EvalSettlementBuildCtx {
    pub(super) run_id: String,
    pub(super) parent_id: Option<CandidateId>,
    pub(super) parent_score: Option<f64>,
    pub(super) prev_best: Option<f64>,
    pub(super) compile_tax_warning: bool,
    pub(super) file_count: usize,
    pub(super) code_kb: f64,
    pub(super) main_kb: f64,
    pub(super) sha256: String,
    pub(super) added_lines: usize,
    pub(super) removed_lines: usize,
    pub(super) compliance_warnings: Vec<String>,
    pub(super) source_root_label: String,
    pub(super) explicit_tier: bool,
    pub(super) require_verified_manifest: bool,
    pub(super) has_external_runtime_dir: bool,
    pub(super) source_hash: String,
    pub(super) expected_execution_hash: String,
    pub(super) resolved_tpe_trial_id: Option<u64>,
    pub(super) tpe_param_rebound: bool,
    pub(super) ticket_id: Option<String>,
    pub(super) request_id: Option<String>,
    pub(super) client_id: Option<String>,
    pub(super) request_hash: String,
    pub(super) expected_revision: Option<u64>,
    pub(super) lease_epoch: u64,
}

pub(super) fn build_evaluate_output_from_commit(
    ctx: &EvalSettlementBuildCtx,
    prog: Option<&Program>,
    res: &CommitResult,
) -> (EvaluateOutput, Option<String>, bool) {
    let is_artifact_retest = prog
        .and_then(|p| p.metadata.get("is_artifact_retest"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let actual_execution_hash = res
        .report
        .evidence
        .raw_json
        .as_ref()
        .and_then(|v| v.get("actual_execution_hash"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            prog.and_then(|p| p.metadata.get("verified_execution_hash"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        });

    let (cid, score) = (res.candidate_id.to_string(), res.report.primary_score);
    let accepted = matches!(res.decision, GateDecision::Accept { .. })
        || res.acceptance.stepping_stone_admitted;
    let is_new_best = res.acceptance.champion_promoted;
    let acceptance_state = if res.acceptance.champion_promoted {
        "champion"
    } else if res.acceptance.stepping_stone_admitted {
        "stepping_stone"
    } else {
        "rejected"
    }
    .to_owned();

    let (bottlenecks, compile_tax_pct) = compute_amdahl_attribution(
        &res.report.measurements.phase_breakdown_ms,
        res.report.measurements.compile_tax_ms,
    );
    let bloat_warning = res
        .report
        .integrity
        .notes
        .iter()
        .any(|n| n.starts_with("bloat_warning:"));
    let error_excerpt = res
        .report
        .error_message
        .as_deref()
        .map(|e| compact_excerpt(e, MAX_ERROR_EXCERPT_CHARS));
    let valid_meas = res.acceptance.valid_measurement;
    let show_saturation = valid_meas
        || res.saturation_status.advice != brachis_core::governor::SaturationAdvice::Continue;

    let requested_tier_str = format!("{:?}", res.report.requested_eval_tier()).to_ascii_lowercase();
    let effective_tier_str = format!("{:?}", res.report.effective_eval_tier()).to_ascii_lowercase();
    let stage_reached = res.report.stage_reached();
    let stop_reason = res.report.stop_reason();
    let include_tier_detail =
        ctx.explicit_tier || requested_tier_str != effective_tier_str || stop_reason.is_some();
    let has_manifest_diff = actual_execution_hash
        .as_deref()
        .is_some_and(|ah| ah != ctx.expected_execution_hash);
    let include_manifest_hashes = ctx.require_verified_manifest
        || ctx.has_external_runtime_dir
        || has_manifest_diff
        || is_artifact_retest;

    let compile_tax_warning =
        ctx.compile_tax_warning || compile_tax_pct.is_some_and(|pct| pct >= 18.0);
    let sequential_e_value = res
        .report
        .measurements
        .scalar_scores
        .get("sequential_e_value")
        .copied()
        .filter(|v| v.is_finite());
    let is_deadline_or_timeout = res.report.status == EvalStatus::TimedOut
        || res.report.evidence.raw_json.as_ref().is_some_and(|v| {
            v.get("timed_out_mid_block").and_then(Value::as_bool) == Some(true)
                || v.get("abba_administrative_stop").and_then(Value::as_bool) == Some(true)
        })
        || res
            .report
            .measurements
            .scalar_scores
            .get("timed_out_mid_block")
            .is_some_and(|&v| v > 0.0)
        || res
            .report
            .measurements
            .scalar_scores
            .get("abba_administrative_stop")
            .is_some_and(|&v| v > 0.0);
    let reported_runtime_ms = res
        .report
        .measurements
        .scalar_scores
        .get("total_ms")
        .or_else(|| res.report.measurements.scalar_scores.get("runtime_ms"))
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .or_else(|| {
            res.report
                .measurements
                .runtime_ms
                .filter(|v| v.is_finite() && *v >= 0.0)
        });
    let wall_duration_ms = (res.report.duration_ms > 0).then_some(res.report.duration_ms as f64);
    let runtime_ms = if is_deadline_or_timeout {
        match (reported_runtime_ms, wall_duration_ms) {
            (Some(rep_ms), Some(wall_ms)) if rep_ms < wall_ms * 0.5 => Some(wall_ms),
            (Some(rep_ms), _) => Some(rep_ms),
            (None, wall) => wall,
        }
    } else {
        reported_runtime_ms
    }
    .map(|v| round_dp(v, 3));
    let abba_pairs = (!res.report.measurements.paired_baseline_samples.is_empty())
        .then_some(res.report.measurements.paired_baseline_samples.len());
    let timing_evals = abba_pairs.map(|p| p * 2);
    let futility_stop = res
        .report
        .evidence
        .raw_json
        .as_ref()
        .and_then(|v| v.get("abba_futility_stop"))
        .and_then(Value::as_bool);
    let pregate_warnings = match &res.pre_gate {
        PreGateVerdict::Warn { warnings } => warnings.clone(),
        _ => Vec::new(),
    };
    let gate_diagnostics = res
        .gate_diagnostics
        .iter()
        .map(GateDiagnosticDto::from)
        .collect();

    let output = EvaluateOutput {
        diff_uri: format!("brachis://runs/{}/programs/{cid}/diff", ctx.run_id),
        profile_uri: format!("brachis://runs/{}/programs/{cid}/profile", ctx.run_id),
        log_uri: format!("brachis://runs/{}/programs/{cid}/log", ctx.run_id),
        artifacts_uri: format!("brachis://runs/{}/programs/{cid}/artifacts", ctx.run_id),
        run_id: ctx.run_id.clone(),
        candidate_id: cid,
        status: format!("{:?}", res.report.status).to_ascii_lowercase(),
        accepted,
        is_new_best,
        acceptance_state,
        valid_measurement: valid_meas,
        stepping_stone: res.acceptance.stepping_stone_admitted,
        champion_promoted: res.acceptance.champion_promoted,
        score,
        delta_vs_parent: score.zip(ctx.parent_score).map(|(s, p)| s - p),
        delta_vs_best: score.zip(ctx.prev_best).map(|(s, b)| s - b),
        metrics: top_eval_scalars(&res.report.measurements.scalar_scores),
        top_bottlenecks: bottleneck_dtos(&bottlenecks, MAX_BOTTLENECKS),
        compile_tax_pct: compile_tax_pct.map(|v| round_dp(v, 1)),
        compile_tax_warning,
        file_count: ctx.file_count,
        code_kb: ctx.code_kb,
        main_kb: ctx.main_kb,
        sha256: ctx.sha256.clone(),
        added_lines: ctx.added_lines,
        removed_lines: ctx.removed_lines,
        gate_reason: {
            let reason = gate_reason(&res.decision);
            if !reason.trim().is_empty() {
                Some(compact_excerpt(&reason, 180))
            } else {
                error_excerpt.clone()
            }
        },
        error_excerpt,
        stepping_stone_reason: res.acceptance.stepping_stone_reason.clone(),
        promotion_reason: res.acceptance.promotion_reason.clone(),
        active_regime: Some(res.active_regime.as_str().to_owned()),
        island_role: Some(res.island_role.as_str().to_owned()),
        pes_summary: if valid_meas {
            res.pes_summary.as_ref().map(PesSummaryMcpDto::from)
        } else {
            None
        },
        saturation_status: if show_saturation {
            Some(SaturationStatusMcpDto::from(&res.saturation_status))
        } else {
            None
        },
        compliance_warnings: ctx.compliance_warnings.clone(),
        bloat_warning,
        source_root: Some(ctx.source_root_label.clone()),
        requested_tier: include_tier_detail.then_some(requested_tier_str),
        stage_reached: if include_tier_detail {
            stage_reached
        } else {
            None
        },
        effective_tier: include_tier_detail.then_some(effective_tier_str),
        stop_reason,
        source_hash: include_manifest_hashes.then(|| ctx.source_hash.clone()),
        expected_execution_hash: include_manifest_hashes
            .then(|| ctx.expected_execution_hash.clone()),
        actual_execution_hash: if include_manifest_hashes {
            actual_execution_hash.clone()
        } else {
            None
        },
        is_artifact_retest,
        stale_lease_archived: false,
        idempotent_replay: false,
        committed_revision: None,
        resolved_tpe_trial_id: ctx.resolved_tpe_trial_id,
        tpe_param_rebound: ctx.tpe_param_rebound,
        attribution: res.attribution.as_ref().map(AttributionMcpDto::from),
        final_sim: res.final_sim.as_ref().map(FinalSimMcpDto::from),
        roi_ms_per_usd: res.roi_ms_per_usd.map(|v| round_dp(v, 2)),
        sequential_e_value,
        runtime_ms,
        abba_pairs,
        timing_evals,
        futility_stop,
        gap_ratio_eta: None,
        pregate_retries_remaining: res.pregate_retries_remaining,
        top_stepping_stones: Vec::new(),
        recommended_recombination: None,
        pregate_warnings,
        gate_diagnostics,
        pending_confirm_ids: Vec::new(),
        proxy_mirage_detected: false,
        proxy_mirage_events: None,
        robust_audit: None,
    };
    (output, actual_execution_hash, is_artifact_retest)
}

pub(super) struct EvalParadigmContext<'a> {
    pub(super) handle: &'a EngineHandle,
    pub(super) run_id: &'a str,
    pub(super) paradigm: Option<String>,
    pub(super) search_mode: Option<SearchMode>,
    pub(super) hypothesis: String,
    pub(super) candidate_id: &'a str,
    pub(super) res: &'a CommitResult,
    pub(super) prev_best: Option<f64>,
    pub(super) branch_incubating: bool,
}

/// Keeps serialized `EvaluateOutput` within the `<400`-token MCP budget while preserving
/// structured `gate_diagnostics`, URIs, and proxy mirage signals.
pub(super) fn enforce_evaluate_token_budget(output: &mut EvaluateOutput) {
    const TARGET_MAX_TOKENS: usize = 395;
    let within_budget = |out: &EvaluateOutput| {
        serde_json::to_string(out).is_ok_and(|json| estimate_tokens(&json) <= TARGET_MAX_TOKENS)
    };
    if within_budget(output) {
        return;
    }
    if output.error_excerpt.is_some()
        && let Some(ref mut reason) = output.gate_reason
        && reason.chars().count() > 80
    {
        *reason = compact_excerpt(reason, 80);
    }
    if within_budget(output) {
        return;
    }
    for cap in [360_usize, 240, 160, 96] {
        if let Some(ref mut excerpt) = output.error_excerpt
            && excerpt.chars().count() > cap
        {
            *excerpt = compact_excerpt(excerpt, cap);
        }
        if within_budget(output) {
            return;
        }
    }
    if output.top_stepping_stones.len() > 1 {
        output.top_stepping_stones.truncate(1);
        if within_budget(output) {
            return;
        }
    }
    if !output.top_stepping_stones.is_empty() {
        output.top_stepping_stones.clear();
        if within_budget(output) {
            return;
        }
    }
    // Shed non-priority inline metrics if still above budget (full metrics remain at `profile_uri`).
    let priority = [
        "combined_score",
        "sequential_e_value",
        "online_fdr_e_value",
        "online_fdr_threshold",
        "e_value",
    ];
    let drop_keys: Vec<String> = output
        .metrics
        .keys()
        .filter(|k| !priority.contains(&k.as_str()))
        .cloned()
        .collect();
    for k in drop_keys {
        output.metrics.remove(&k);
        if within_budget(output) {
            return;
        }
    }
    while output.top_bottlenecks.len() > 1 {
        output.top_bottlenecks.pop();
        if within_budget(output) {
            return;
        }
    }
    if let Some(ref mut reason) = output.stepping_stone_reason
        && reason.chars().count() > 48
    {
        *reason = compact_excerpt(reason, 48);
        if within_budget(output) {
            return;
        }
    }
    if let Some(ref mut reason) = output.promotion_reason
        && reason.chars().count() > 48
    {
        *reason = compact_excerpt(reason, 48);
        if within_budget(output) {
            return;
        }
    }
    if let Some(ref mut reason) = output.gate_reason
        && reason.chars().count() > 48
    {
        *reason = compact_excerpt(reason, 48);
        if within_budget(output) {
            return;
        }
    }
    // Redundant full-tier echo (when no cascade downgrade or stop_reason occurred) may be shed last.
    if output.requested_tier.as_deref() == Some("full")
        && output.effective_tier.as_deref() == Some("full")
        && output.stop_reason.is_none()
    {
        output.requested_tier = None;
        output.effective_tier = None;
        output.stage_reached = None;
    }
}

/// Selects up to [`MAX_EVAL_SCALARS`] finite non-size metrics for inline `EvaluateOutput`.
pub(super) fn top_eval_scalars(scores: &BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    let skip = [
        "code_bytes",
        "code_kb",
        "main_kb",
        "file_count",
        "minor_page_faults",
        "major_page_faults",
        "hw_instructions",
        "hw_cycles",
    ];
    let priority = [
        "combined_score",
        "sequential_e_value",
        "online_fdr_e_value",
        "online_fdr_threshold",
        "e_value",
    ];
    let mut out = BTreeMap::new();
    for key in priority {
        if out.len() >= MAX_EVAL_SCALARS {
            break;
        }
        if let Some(&v) = scores.get(key).filter(|v| v.is_finite()) {
            out.insert(key.to_owned(), round_dp(v, 4));
        }
    }
    for (k, &v) in scores {
        if out.len() >= MAX_EVAL_SCALARS {
            break;
        }
        if priority.contains(&k.as_str()) || skip.contains(&k.as_str()) || !v.is_finite() {
            continue;
        }
        out.insert(k.clone(), round_dp(v, 4));
    }
    out
}

pub(super) fn json_values_match(a: &Value, b: &Value) -> bool {
    if a == b {
        return true;
    }
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => (x - y).abs() <= 1e-9,
        _ => false,
    }
}

pub(super) fn compute_eval_request_hash(params: &EvaluateParams) -> String {
    let payload = serde_json::json!({
        "run_id": params.run_id,
        "candidate_paths": params.candidate_paths,
        "parent_id": params.parent_id,
        "ticket_id": params.ticket_id,
        "branch_index": params.branch_index,
        "hypothesis": params.hypothesis,
        "tier": params.tier,
        "tpe_trial_id": params.tpe_trial_id,
        "entrypoint_path": params.entrypoint_path,
        "is_artifact_retest": params.is_artifact_retest,
    });
    sha256_hex(payload.to_string().as_bytes())
}

/// Persists a `ParadigmAttempt` record reflecting evaluation & incubation outcomes.
pub(super) async fn record_eval_paradigm_outcome(ctx: EvalParadigmContext<'_>) {
    if ctx.paradigm.is_none() && ctx.search_mode != Some(SearchMode::ArchitecturalPivot) {
        return;
    }
    let accepted = matches!(ctx.res.decision, GateDecision::Accept { .. })
        || ctx.res.acceptance.stepping_stone_admitted;
    let score = ctx.res.report.primary_score;
    let improved = match (score, ctx.prev_best) {
        (Some(s), Some(b)) => s > b,
        (Some(_), None) => accepted,
        _ => false,
    };
    let pre_gate_rejected = matches!(ctx.res.pre_gate, PreGateVerdict::Reject { .. });
    if pre_gate_rejected {
        return;
    }
    let p_status = if ctx.res.acceptance.champion_promoted || (accepted && improved) {
        ParadigmStatus::Won
    } else if ctx.branch_incubating || ctx.res.acceptance.stepping_stone_admitted {
        ParadigmStatus::Proposed
    } else {
        ParadigmStatus::Refuted
    };
    let failure_reason = (p_status == ParadigmStatus::Refuted).then(|| {
        ctx.res
            .report
            .error_message
            .as_deref()
            .map(|e| compact_excerpt(e, 200))
            .unwrap_or_else(|| compact_excerpt(&gate_reason(&ctx.res.decision), 200))
    });
    if let Err(err) = ctx
        .handle
        .record_paradigm_attempt(ParadigmAttempt {
            id: format!("par_{}", Uuid::now_v7().simple()),
            run_id: ctx.run_id.to_owned(),
            paradigm: ctx
                .paradigm
                .unwrap_or_else(|| "architectural_pivot".to_owned()),
            search_mode: ctx.search_mode,
            hypothesis: ctx.hypothesis,
            candidate_id: Some(ctx.candidate_id.to_owned()),
            status: p_status,
            baseline_score: ctx.prev_best,
            achieved_score: score,
            bottleneck_delta: None,
            failure_reason,
            evidence_summary: Some(format!(
                "status={:?} accepted={accepted} state={:?}",
                ctx.res.report.status,
                if ctx.res.acceptance.champion_promoted {
                    "champion"
                } else if ctx.res.acceptance.stepping_stone_admitted {
                    "stepping_stone"
                } else {
                    "rejected"
                }
            )),
            created_at: Utc::now(),
        })
        .await
    {
        tracing::warn!(error = %err, "failed persisting paradigm attempt from evaluate");
    }
}
