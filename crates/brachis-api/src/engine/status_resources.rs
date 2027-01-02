//! Run status, archive search, handoff briefs, resource reads, and token-budget trimmers.

use std::collections::BTreeMap;

use brachis_core::model::{EvalStatus, IslandId};
use brachis_core::storage::get_run_control;
use brachis_core::storage::sqlite::{CandidateAcceptanceFilter, CandidateQuery};
use chrono::Utc;
use serde_json::Value;

use super::{EngineBackend, round_dp};
use crate::backend::compute_multifile_diff;
use crate::error::ApiError;
use crate::resources::{
    EVALUATOR_CONTRACT_MARKDOWN, ResourceTarget, parse_resource_uri, slice_lines,
};
use crate::types::*;

impl EngineBackend {
    pub(super) async fn status_impl(&self, params: StatusParams) -> Result<StatusOutput, ApiError> {
        let run = self.get_run(&params.run_id).await?;
        let p = run.handle.status().await?;
        let run_id = p.run_id.as_str().to_owned();
        let best = match p.best_candidate_id {
            Some(bid) => run
                .handle
                .inspect_program(bid)
                .await?
                .map(|prog| Self::program_meta(&run_id, &prog, &run.feature_dimensions)),
            None => None,
        };
        let num_programs = Self::stored_count(&run.handle, p.total_evaluations).await;
        let arch = run.handle.adaptive_arch_state().await;
        let gap_ratio_eta = run
            .handle
            .task_profile_snapshot()
            .await
            .and_then(|tp| tp.gap_ratio_eta)
            .filter(|v| v.is_finite())
            .map(|v| round_dp(v, 3));
        let (_, total_cost_usd) = run.handle.persisted_budget_usage().await;
        let total_tokens = run.handle.observed_total_tokens().await?;
        let halted = run.handle.is_halted().await;
        let halt_reason = run
            .handle
            .precheck_hard_stops()
            .await
            .err()
            .map(|e| e.to_string());
        let run_rec = run
            .handle
            .persistence()
            .get_run(run.handle.run_id().clone())
            .await
            .ok()
            .flatten();
        let rid_ctrl = run.handle.run_id().clone();
        let lifecycle_state = run
            .handle
            .persistence()
            .query_store(move |s, _| get_run_control(s.connection(), &rid_ctrl))
            .await
            .ok()
            .flatten()
            .map(|ctrl| ctrl.lifecycle_state.as_str().to_owned());
        let status = run_rec.as_ref().map_or_else(
            || if halted { "halted" } else { "running" }.to_owned(),
            |r| r.status.clone(),
        );
        let elapsed_wall_secs = run_rec
            .as_ref()
            .map(|r| (Utc::now() - r.created_at).num_seconds().max(0) as u64);
        let valid_evaluations = if arch.saturation.total_evaluations > 0 || p.total_evaluations == 0
        {
            arch.saturation.valid_evaluations
        } else {
            (p.total_evaluations as f64 * arch.saturation.effective_eval_ratio).round() as u64
        };
        let gate_attribution_summary: BTreeMap<String, GateCountSummaryDto> = run
            .handle
            .gate_attribution_summary()
            .await
            .iter()
            .map(|(k, v)| (k.clone(), GateCountSummaryDto::from(v)))
            .collect();
        let speedup_vs_seed = run
            .handle
            .speedup_vs_seed()
            .await
            .map(|s| SpeedupVsSeedDto {
                speedup: round_dp(s.speedup, 3),
                seed_ms: round_dp(s.seed_ms, 3),
                best_ms: round_dp(s.best_ms, 3),
            });
        let spine_summary = run.handle.search_spine_summary().await;
        let operator_bandit_weights = spine_arm_weights_map(&spine_summary);
        let pending_confirm_ids: Vec<String> = run
            .handle
            .pending_confirm_candidates()
            .await
            .into_iter()
            .map(|c| c.candidate_id.to_string())
            .collect();
        let pending_confirm_count = pending_confirm_ids.len();
        let mirage = run.handle.proxy_mirage_state().await;
        let latched_cegis_count = run.handle.latched_cegis_count().await;
        let mut out = StatusOutput {
            session_id: run_id.clone(),
            summary_uri: format!("brachis://runs/{run_id}/summary"),
            run_id,
            name: run.name,
            iteration: p.iteration,
            num_programs,
            current_island: 0,
            island_generations: p.islands.iter().map(|i| i.generation).collect(),
            island_sizes: p.islands.iter().map(|i| i.size).collect(),
            feature_dimensions: run.feature_dimensions,
            accepted_count: p.accepted_count,
            rejected_count: p.rejected_count,
            stagnation_steps: p.stagnation_steps,
            best_score: p.best_score,
            best_candidate_id: p.best_candidate_id.map(|id| id.to_string()),
            best,
            max_iterations: Some(p.max_iterations),
            total_evaluations: Some(p.total_evaluations),
            valid_evaluations: Some(valid_evaluations),
            effective_eval_ratio: Some(round_dp(arch.saturation.effective_eval_ratio, 3)),
            active_regime: Some(arch.active_regime.as_str().to_owned()),
            regime_reason: (!arch.regime_reason.is_empty())
                .then(|| compact_excerpt(&arch.regime_reason, 160)),
            saturation_status: Some(SaturationStatusMcpDto::from(&arch.saturation)),
            gap_ratio_eta,
            total_tokens: Some(total_tokens),
            total_cost_usd: Some(round_dp(total_cost_usd, 4)),
            elapsed_wall_secs,
            halted,
            halt_reason,
            status,
            lifecycle_state,
            gate_attribution_summary,
            speedup_vs_seed,
            operator_bandit_weights,
            pending_confirm_count,
            pending_confirm_ids,
            proxy_mirage_detected: mirage.mirage_detected,
            proxy_mirage_events: mirage.mirage_events,
            latched_cegis_count,
            binary_stale_warning: crate::provenance::check_binary_staleness(),
        };
        enforce_status_token_budget(&mut out);
        Ok(out)
    }

    pub(super) async fn search_archive_impl(
        &self,
        params: SearchArchiveParams,
    ) -> Result<SearchArchiveOutput, ApiError> {
        let run = self.get_run(&params.run_id).await?;
        let limit = params.limit.clamp(1, 20);
        let status = params
            .status
            .as_deref()
            .map(|raw| match raw.to_ascii_lowercase().as_str() {
                "pending" => Ok(EvalStatus::Pending),
                "passed" => Ok(EvalStatus::Passed),
                "failed" => Ok(EvalStatus::Failed),
                "timed_out" | "timedout" => Ok(EvalStatus::TimedOut),
                "rejected" => Ok(EvalStatus::Rejected),
                "skipped" => Ok(EvalStatus::Skipped),
                "error" => Ok(EvalStatus::Error),
                other => Err(ApiError::InvalidInput(format!(
                    "unknown status filter {other:?}"
                ))),
            })
            .transpose()?;
        let acceptance = match params.accepted_only {
            Some(true) => CandidateAcceptanceFilter::AcceptedOnly,
            Some(false) => CandidateAcceptanceFilter::All,
            None => match status {
                Some(EvalStatus::Passed) => CandidateAcceptanceFilter::AcceptedOnly,
                _ => CandidateAcceptanceFilter::All,
            },
        };
        let rows = run
            .handle
            .search_archive(CandidateQuery {
                island_id: params.island_id.map(IslandId::new),
                status,
                acceptance,
                min_score: params.min_score,
                variation_op: None,
                text_contains: params.text_contains,
                limit: limit + 1,
                offset: params.offset,
                ..Default::default()
            })
            .await?;
        let has_more = rows.len() > limit;
        let items: Vec<ProgramMeta> = rows
            .into_iter()
            .take(limit)
            .map(|p| Self::program_meta(&params.run_id, &p, &run.feature_dimensions))
            .collect();
        Ok(SearchArchiveOutput {
            total: params.offset + items.len() + usize::from(has_more),
            next_offset: has_more.then_some(params.offset + items.len()),
            run_id: params.run_id,
            offset: params.offset,
            limit,
            items,
        })
    }

    pub(super) async fn handoff_brief_impl(
        &self,
        params: HandoffBriefParams,
    ) -> Result<HandoffBriefOutput, ApiError> {
        let raw = self
            .get_run(&params.run_id)
            .await?
            .handle
            .handoff_brief()
            .await?;
        let (brief, _) = truncate_utf8_bytes(&raw, MAX_HANDOFF_BRIEF_BYTES);
        Ok(HandoffBriefOutput {
            byte_len: brief.len(),
            summary_uri: format!("brachis://runs/{}/summary", params.run_id),
            run_id: params.run_id,
            brief,
        })
    }

    pub(super) async fn read_resource_impl(&self, uri: &str) -> Result<(String, String), ApiError> {
        let target = parse_resource_uri(uri).map_err(ApiError::InvalidInput)?;
        if matches!(target, ResourceTarget::DocsEvaluatorContract) {
            return Ok((
                "text/markdown".to_owned(),
                EVALUATOR_CONTRACT_MARKDOWN.to_owned(),
            ));
        }
        if matches!(target, ResourceTarget::ToolSchemas) {
            let rendered = serde_json::to_string_pretty(
                &crate::commands::CommandSpecRegistry::build().all_action_schemas(),
            )
            .map_err(|e| ApiError::Internal(e.to_string()))?;
            return Ok(("application/json".to_owned(), rendered));
        }
        if let ResourceTarget::ToolActionSchema { tool, action } = &target {
            let reg = crate::commands::CommandSpecRegistry::build();
            let canonical_tool = reg.resolve_name(tool)?;
            let schema = reg.action_schema(canonical_tool, action).ok_or_else(|| {
                let valid = reg.get(canonical_tool).map_or(&[][..], |spec| spec.actions);
                ApiError::unknown_value(&format!("{canonical_tool}.action"), action, valid)
            })?;
            let rendered = serde_json::to_string_pretty(&schema)
                .map_err(|e| ApiError::Internal(e.to_string()))?;
            return Ok(("application/json".to_owned(), rendered));
        }
        if matches!(
            target,
            ResourceTarget::WorkspaceConfig
                | ResourceTarget::RunStatus { .. }
                | ResourceTarget::SupernetDag { .. }
                | ResourceTarget::IslandPareto { .. }
                | ResourceTarget::LedgerReceipt { .. }
                | ResourceTarget::RunEvents { .. }
        ) {
            return self.read_canonical_resource_impl(target).await;
        }
        let run_id = target
            .run_id()
            .ok_or_else(|| ApiError::InvalidInput(format!("missing run_id in {uri:?}")))?;
        let handle = self.get_run(run_id).await?.handle;
        let load = |pid: &str| {
            let (h, pid) = (handle.clone(), pid.to_owned());
            async move {
                h.inspect_program(Self::parse_cid(&pid)?)
                    .await?
                    .ok_or_else(|| ApiError::NotFound(format!("program {pid:?} not found")))
            }
        };
        let to_json = |v: &Value| {
            serde_json::to_string_pretty(v).map_err(|e| ApiError::Internal(e.to_string()))
        };
        match target {
            ResourceTarget::DocsEvaluatorContract
            | ResourceTarget::ToolSchemas
            | ResourceTarget::ToolActionSchema { .. }
            | ResourceTarget::WorkspaceConfig
            | ResourceTarget::RunStatus { .. }
            | ResourceTarget::SupernetDag { .. }
            | ResourceTarget::IslandPareto { .. }
            | ResourceTarget::LedgerReceipt { .. }
            | ResourceTarget::RunEvents { .. } => unreachable!("handled above"),
            ResourceTarget::Summary { lines, .. } => {
                let rendered = serde_json::to_string_pretty(&handle.status().await?)
                    .map_err(|e| ApiError::Internal(e.to_string()))?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::Insights { lines, .. } => {
                let insights = handle.list_insights(50).await?;
                let dead_ends = handle.list_dead_ends(50).await?;
                let payload = serde_json::json!({
                    "insights": insights,
                    "dead_ends": dead_ends,
                });
                let rendered = to_json(&payload)?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::ProgramSource {
                program_id,
                path,
                lines,
                ..
            } => {
                let prog = load(&program_id).await?;
                let text = if let Some(raw_rel) = path {
                    let rel = sanitize_relative_path(&raw_rel).map_err(ApiError::InvalidInput)?;
                    if let Some(content) = prog.candidate_files.get(&rel) {
                        content.clone()
                    } else if prog.entrypoint_path.as_deref() == Some(rel.as_str()) {
                        prog.code
                    } else {
                        return Err(ApiError::NotFound(format!(
                            "file {rel:?} not found in candidate {program_id}"
                        )));
                    }
                } else if prog.candidate_files.len() > 1 {
                    let mut combined = String::new();
                    for (idx, (rel, content)) in prog.candidate_files.iter().enumerate() {
                        if idx > 0 {
                            combined.push('\n');
                        }
                        combined.push_str(&format!("=== FILE: {rel} ===\n"));
                        combined.push_str(content);
                        if !content.ends_with('\n') {
                            combined.push('\n');
                        }
                    }
                    combined
                } else {
                    prog.code
                };
                Ok(("text/plain".to_owned(), slice_lines(&text, lines)))
            }
            ResourceTarget::ProgramDiff {
                program_id, lines, ..
            } => {
                let cand = load(&program_id).await?;
                let rendered = if !cand.candidate_files.is_empty() {
                    let parent = match cand.parent_id {
                        Some(pid) => handle.inspect_program(pid).await?,
                        None => None,
                    };
                    let (udiff, _, _) =
                        compute_multifile_diff(parent.as_ref(), &cand.candidate_files, &cand.code);
                    udiff
                } else {
                    handle.get_diff(cand.id, None).await?.unified_diff
                };
                Ok(("text/x-diff".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::ProgramProfile {
                program_id, lines, ..
            } => {
                let rendered = to_json(&serde_json::json!({
                    "hotspots": Self::extract_hotspots(&load(&program_id).await?)
                }))?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::ProgramLog {
                program_id, lines, ..
            } => {
                let prog = load(&program_id).await?;
                let text = prog.eval_report.map_or_else(String::new, |r| {
                    let scalars = serde_json::to_string_pretty(&r.measurements.scalar_scores)
                        .unwrap_or_else(|_| "{}".to_owned());
                    let phases = serde_json::to_string_pretty(&r.measurements.phase_breakdown_ms)
                        .unwrap_or_else(|_| "{}".to_owned());
                    let artifacts = serde_json::to_string_pretty(&r.evidence.artifacts)
                        .unwrap_or_else(|_| "{}".to_owned());
                    let raw = r
                        .evidence
                        .raw_json
                        .as_ref()
                        .map(|v| {
                            serde_json::to_string_pretty(v).unwrap_or_else(|_| "null".to_owned())
                        })
                        .unwrap_or_else(|| "null".to_owned());
                    format!(
                        "=== STDOUT ===\n{}\n=== STDERR ===\n{}\n=== ERROR ===\n{}\n=== SCALAR_SCORES ===\n{scalars}\n=== PHASE_BREAKDOWN_MS ===\n{phases}\n=== ARTIFACTS ===\n{artifacts}\n=== RAW_JSON ===\n{raw}\n",
                        r.evidence.stdout,
                        r.evidence.stderr,
                        r.error_message.unwrap_or_default(),
                    )
                });
                Ok(("text/plain".to_owned(), slice_lines(&text, lines)))
            }
            ResourceTarget::ProgramArtifacts {
                program_id, lines, ..
            } => {
                let prog = load(&program_id).await?;
                let payload = match prog.eval_report {
                    Some(r) => serde_json::json!({
                        "artifacts": r.evidence.artifacts,
                        "phase_breakdown_ms": r.measurements.phase_breakdown_ms,
                        "per_task_scores": r.measurements.per_task_scores,
                        "raw_json": r.evidence.raw_json,
                    }),
                    None => serde_json::json!({
                        "artifacts": {},
                        "phase_breakdown_ms": {},
                        "per_task_scores": {},
                        "raw_json": null,
                    }),
                };
                let rendered = to_json(&payload)?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
        }
    }
}

/// Keeps top-`k` highest-weight operators per role inside a bandit weight map, rounding to 2 dp.
fn trim_bandit_ops(
    weights: &mut BTreeMap<String, BTreeMap<String, f64>>,
    top_k: usize,
    primary_role_only: bool,
) {
    if primary_role_only && weights.len() > 1 {
        let keep_key = if weights.contains_key("champion_refinement") {
            "champion_refinement".to_owned()
        } else if let Some(first) = weights.keys().next() {
            first.clone()
        } else {
            return;
        };
        weights.retain(|k, _| k == &keep_key);
    }
    for ops in weights.values_mut() {
        let mut ranked: Vec<(String, f64)> = ops
            .iter()
            .filter(|(_, v)| v.is_finite())
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        *ops = ranked
            .into_iter()
            .take(top_k)
            .map(|(k, v)| (k, (v * 100.0).round() / 100.0))
            .collect();
    }
}

/// Collapses multi-role bandit weights into a single `"global"` entry keeping the top-`k`
/// aggregated operators rounded to 2 decimal places so weights are never wiped under tight budgets.
fn collapse_bandit_weights_global(
    weights: &mut BTreeMap<String, BTreeMap<String, f64>>,
    top_k: usize,
) {
    if weights.is_empty() {
        return;
    }
    let role_count = weights.len() as f64;
    let mut agg: BTreeMap<String, f64> = BTreeMap::new();
    for ops in weights.values() {
        for (op, &w) in ops {
            if w.is_finite() {
                *agg.entry(op.clone()).or_insert(0.0) += w / role_count;
            }
        }
    }
    let mut ranked: Vec<(String, f64)> = agg.into_iter().collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let compact: BTreeMap<String, f64> = ranked
        .into_iter()
        .take(top_k)
        .map(|(k, v)| (k, (v * 100.0).round() / 100.0))
        .collect();
    weights.clear();
    if !compact.is_empty() {
        weights.insert("global".to_owned(), compact);
    }
}

/// Converts live [`brachis_core::governor::SearchSpineSummaryDto`] arm telemetry into the
/// compact `operator_bandit_weights` projection map (`"search_spine"` -> arm -> weight).
fn spine_arm_weights_map(
    summary: &brachis_core::governor::SearchSpineSummaryDto,
) -> BTreeMap<String, BTreeMap<String, f64>> {
    let mut arms = BTreeMap::new();
    let total_pulls: u64 = summary.arm_pulls.values().copied().sum();
    if !summary.arm_win_rates.is_empty() {
        for (name, &win_rate) in &summary.arm_win_rates {
            let weight = if total_pulls > 0 {
                let pull_share =
                    summary.arm_pulls.get(name).copied().unwrap_or(0) as f64 / total_pulls as f64;
                round_dp(
                    (0.5 * win_rate.clamp(0.0, 1.0) + 0.5 * pull_share).clamp(0.0, 1.0),
                    3,
                )
            } else {
                round_dp(win_rate.clamp(0.0, 1.0), 3)
            };
            arms.insert(name.clone(), weight);
        }
    } else {
        let uniform = round_dp(1.0 / 6.0, 3);
        for action in brachis_core::governor::ALL_SPINE_ACTIONS {
            arms.insert(action.as_str().to_owned(), uniform);
        }
    }
    let mut out = BTreeMap::new();
    if !arms.is_empty() {
        out.insert("search_spine".to_owned(), arms);
    }
    out
}

/// Trims `gate_attribution_summary` to at most `cap` gates ordered by highest total count.
fn trim_gate_attribution_summary(summary: &mut BTreeMap<String, GateCountSummaryDto>, cap: usize) {
    if summary.len() <= cap {
        return;
    }
    let mut ranked: Vec<(String, GateCountSummaryDto)> = summary
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    ranked.sort_by(|a, b| {
        let ta = a.1.hard_rejects + a.1.defers + a.1.warnings;
        let tb = b.1.hard_rejects + b.1.defers + b.1.warnings;
        tb.cmp(&ta).then_with(|| a.0.cmp(&b.0))
    });
    *summary = ranked.into_iter().take(cap).collect();
}

/// Enforces the `<400`-token MCP budget on `StatusOutput` by compacting `regime_reason`,
/// `best.metrics`, `gate_attribution_summary`, and `pending_confirm_ids` while NEVER wiping
/// non-empty `operator_bandit_weights` (retaining at least `"global"` top-3 ops rounded to 2 dp).
fn enforce_status_token_budget(output: &mut StatusOutput) {
    const TARGET_MAX_TOKENS: usize = 395;
    let within_budget = |out: &StatusOutput| {
        serde_json::to_string(out).is_ok_and(|json| estimate_tokens(&json) <= TARGET_MAX_TOKENS)
    };
    if within_budget(output) {
        return;
    }
    if let Some(ref mut reason) = output.regime_reason
        && reason.chars().count() > 96
    {
        *reason = compact_excerpt(reason, 96);
    }
    if within_budget(output) {
        return;
    }
    if let Some(ref mut best) = output.best
        && !best.metrics.is_empty()
    {
        let dims = &output.feature_dimensions;
        best.metrics.retain(|k, _| dims.iter().any(|d| d == k));
    }
    if within_budget(output) {
        return;
    }
    if output.pending_confirm_ids.len() > 3 {
        output.pending_confirm_ids.truncate(3);
    }
    trim_gate_attribution_summary(&mut output.gate_attribution_summary, 3);
    if within_budget(output) {
        return;
    }
    trim_bandit_ops(&mut output.operator_bandit_weights, 3, false);
    if within_budget(output) {
        return;
    }
    collapse_bandit_weights_global(&mut output.operator_bandit_weights, 3);
    if within_budget(output) {
        return;
    }
    if let Some(ref mut best) = output.best {
        best.metrics.clear();
    }
    trim_gate_attribution_summary(&mut output.gate_attribution_summary, 2);
    if output.pending_confirm_ids.len() > 1 {
        output.pending_confirm_ids.truncate(1);
    }
    if let Some(ref mut reason) = output.regime_reason
        && reason.chars().count() > 80
    {
        *reason = compact_excerpt(reason, 80);
    }
    if within_budget(output) {
        return;
    }
    output.pending_confirm_ids.clear();
    if within_budget(output) {
        return;
    }
    if output
        .saturation_status
        .as_ref()
        .is_some_and(|s| s.advice == "continue")
    {
        output.saturation_status = None;
    }
    if within_budget(output) {
        return;
    }
    trim_gate_attribution_summary(&mut output.gate_attribution_summary, 1);
    if within_budget(output) {
        return;
    }
    output.saturation_status = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_token_budget_preserves_non_empty_operator_bandit_weights_under_400_tokens() {
        let mut weights = BTreeMap::new();
        for role in [
            "champion_refinement",
            "orthogonal_exploration",
            "synergistic_fusion",
        ] {
            let mut ops = BTreeMap::new();
            ops.insert("diff".to_owned(), 0.3456);
            ops.insert("rewrite".to_owned(), 0.2512);
            ops.insert("crossover".to_owned(), 0.1844);
            ops.insert("hyperparam_tune".to_owned(), 0.1188);
            ops.insert("architectural_pivot".to_owned(), 0.06);
            ops.insert("merge_specialists".to_owned(), 0.04);
            weights.insert(role.to_owned(), ops);
        }
        let mut gates = BTreeMap::new();
        for (idx, g) in [
            "novelty",
            "bytecode",
            "racing_deadline",
            "guard_metrics",
            "ast_bloat",
            "online_fdr",
        ]
        .iter()
        .enumerate()
        {
            gates.insert(
                (*g).to_owned(),
                GateCountSummaryDto {
                    hard_rejects: (idx as u64) + 1,
                    defers: 2,
                    warnings: 1,
                },
            );
        }
        let mut best_metrics = BTreeMap::new();
        best_metrics.insert("combined_score".to_owned(), 42.5);
        best_metrics.insert("code_bytes".to_owned(), 2048.0);
        best_metrics.insert("code_kb".to_owned(), 2.0);
        best_metrics.insert("main_kb".to_owned(), 2.0);
        best_metrics.insert("ast_tokens".to_owned(), 320.0);
        best_metrics.insert("complexity".to_owned(), 10.0);
        let mut out = StatusOutput {
            session_id: "budget-status-run".to_owned(),
            run_id: "budget-status-run".to_owned(),
            name: "budget-status-run".to_owned(),
            iteration: 25,
            num_programs: 26,
            current_island: 0,
            island_generations: vec![12, 8, 6],
            island_sizes: vec![10, 8, 8],
            feature_dimensions: vec!["code_kb".to_owned(), "complexity".to_owned()],
            accepted_count: 14,
            rejected_count: 12,
            stagnation_steps: 2,
            best_score: Some(42.5),
            best_candidate_id: Some("01900000-0000-7000-8000-000000000001".to_owned()),
            best: Some(ProgramMeta {
                id: "01900000-0000-7000-8000-000000000001".to_owned(),
                parent_id: Some("01900000-0000-7000-8000-000000000000".to_owned()),
                island_id: 0,
                generation: 12,
                score: Some(42.5),
                status: "passed".to_owned(),
                acceptance_state: Some("champion".to_owned()),
                is_migrant: false,
                variation_op: Some("diff".to_owned()),
                metrics: best_metrics,
                source_uri:
                    "brachis://runs/budget-status-run/programs/01900000-0000-7000-8000-000000000001/source"
                        .to_owned(),
            }),
            max_iterations: Some(100),
            total_evaluations: Some(26),
            valid_evaluations: Some(20),
            effective_eval_ratio: Some(0.769),
            active_regime: Some("cold_start_micro_constant".to_owned()),
            regime_reason: Some(
                "switched parametric_continuous -> cold_start_micro_constant after compile_tax exceeded 22.0% across sustained evaluations"
                    .to_owned(),
            ),
            saturation_status: Some(SaturationStatusMcpDto {
                valid_evals_since_champion: 2,
                pregate_rejected_streak: 0,
                valid_evaluations: 20,
                effective_eval_ratio: 0.769,
                recent_best_rel_gain: 0.12,
                advice: "continue".to_owned(),
                reason: "steady progress".to_owned(),
            }),
            gap_ratio_eta: Some(1.42),
            total_tokens: Some(42000),
            total_cost_usd: Some(0.1845),
            elapsed_wall_secs: Some(320),
            halted: false,
            halt_reason: None,
            status: "running".to_owned(),
            lifecycle_state: Some("running".to_owned()),
            gate_attribution_summary: gates,
            speedup_vs_seed: Some(SpeedupVsSeedDto {
                speedup: 2.45,
                seed_ms: 120.0,
                best_ms: 49.0,
            }),
            operator_bandit_weights: weights,
            pending_confirm_count: 4,
            pending_confirm_ids: vec![
                "01900000-0000-7000-8000-000000000011".to_owned(),
                "01900000-0000-7000-8000-000000000012".to_owned(),
                "01900000-0000-7000-8000-000000000013".to_owned(),
                "01900000-0000-7000-8000-000000000014".to_owned(),
            ],
            proxy_mirage_detected: true,
            proxy_mirage_events: 3,
            latched_cegis_count: 2,
            summary_uri: "brachis://runs/budget-status-run/summary".to_owned(),
            binary_stale_warning: None,
        };
        enforce_status_token_budget(&mut out);
        let serialized = serde_json::to_string(&out).expect("serialize status");
        let tokens = estimate_tokens(&serialized);
        assert!(
            tokens < 400,
            "expected compacted StatusOutput < 400 tokens, got {tokens} ({serialized})"
        );
        assert!(
            !out.operator_bandit_weights.is_empty(),
            "operator_bandit_weights must never be wiped when non-empty"
        );
        let global = out
            .operator_bandit_weights
            .get("global")
            .expect("tight budget should collapse weights to global top-3");
        assert_eq!(global.len(), 3);
        assert_eq!(global.get("diff"), Some(&0.35));
        assert_eq!(global.get("rewrite"), Some(&0.25));
        assert_eq!(global.get("crossover"), Some(&0.18));
        assert!(
            out.regime_reason
                .as_deref()
                .unwrap_or("")
                .contains("cold_start_micro_constant")
        );
    }
}
