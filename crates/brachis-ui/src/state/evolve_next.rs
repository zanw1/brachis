//! Shared Brachis telemetry resolution (`Preset` normalization, `TaskProfile`,
//! Supernet tier / `gap_ratio_eta`, Final-regime win probability, ROI `ms/$`,
//! AHE 2-Bit `ChangeManifest` attribution, and saturation status).

use std::str::FromStr;

use brachis_core::config::Preset;
use brachis_core::storage::{BanditStateRow, RunRecord};
use brachis_core::{
    AcceptanceState, AttributionVerdict, ChangeManifest, DecomposedTiming, EvalStatus,
    FinalSimulationReport, Program, TaskProfile, compute_gap_ratio_eta, compute_roi_ms_per_usd,
    route_supernet_tier, simulate_final_regime, verify_change_manifest,
};
use serde_json::Value;

use brachis_core::governor::adaptive_arch::{AdaptiveArchController, SaturationStatus};
use brachis_core::supernet::TrueSupernetState;

use super::{cand_view, enum_label, finite_opt, finite_zero};
use brachis_api::projections::{
    AttributionViewDto, SaturationViewDto, SupernetSummaryViewDto, TaskProfileViewDto,
};

/// Normalized Brachis telemetry bundle shared between snapshot and architecture endpoints.
#[derive(Debug, Clone, Default)]
pub(super) struct EvolveNextTelemetry {
    pub preset: String,
    pub available_presets: Vec<String>,
    pub task_profile: Option<TaskProfileViewDto>,
    pub supernet_tier: Option<String>,
    pub gap_ratio_eta: Option<f64>,
    pub final_win_prob: Option<f64>,
    pub roi_ms_per_usd: Option<f64>,
    pub attribution: Option<AttributionViewDto>,
    pub saturation_status: Option<SaturationViewDto>,
    pub supernet_summary: Option<SupernetSummaryViewDto>,
    pub online_fdr_discoveries: Option<u64>,
    pub online_fdr_alpha_t: Option<f64>,
    pub online_fdr_tests_run: Option<u64>,
    pub drift_triggers: Option<u64>,
    pub anchor_ref_ms: Option<f64>,
}

/// Normalizes persisted preset strings (including legacy aliases) into canonical 4-mode names.
#[must_use]
pub(super) fn canonical_preset_name(raw: &str, fallback: Preset) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return fallback.to_string();
    }
    Preset::from_str(trimmed).map_or_else(|_| trimmed.to_owned(), |p| p.to_string())
}

/// Returns the 4 canonical `Preset` mode identifiers in `brachis-core` order.
#[must_use]
pub(super) fn canonical_preset_list() -> Vec<String> {
    Preset::all().iter().map(ToString::to_string).collect()
}

/// Converts a core [`brachis_core::governor::SaturationStatus`] into a finite-safe UI DTO.
#[must_use]
pub(super) fn saturation_to_dto(sat: &SaturationStatus) -> SaturationViewDto {
    SaturationViewDto {
        valid_evals_since_champion: sat.valid_evals_since_champion,
        pregate_rejected_streak: sat.pregate_rejected_streak,
        valid_evaluations: sat.valid_evaluations,
        total_evaluations: sat.total_evaluations,
        effective_eval_ratio: finite_zero(sat.effective_eval_ratio),
        recent_best_rel_gain: finite_zero(sat.recent_best_rel_gain),
        advice: sat.advice.as_str().to_owned(),
        reason: sat.reason.clone(),
    }
}

/// Resolves all optional Brachis telemetry fields from persisted run, candidate, and bandit state.
pub(super) fn resolve_evolve_next_telemetry(
    run: &RunRecord,
    candidates: &[Program],
    bandits: &[BanditStateRow],
    active_compile_tax_ms: Option<f64>,
) -> EvolveNextTelemetry {
    let preset = canonical_preset_name(&run.preset, run.config.preset);
    let available_presets = canonical_preset_list();

    let adaptive_row = bandits
        .iter()
        .find(|b| b.name == "adaptive_arch")
        .and_then(|b| serde_json::from_value::<AdaptiveArchController>(b.state.clone()).ok());
    let saturation_status = adaptive_row
        .as_ref()
        .map(|ctrl| saturation_to_dto(&ctrl.saturation));

    let task_profile = bandits
        .iter()
        .find(|b| b.name == "task_profile_state")
        .and_then(|b| serde_json::from_value::<TaskProfile>(b.state.clone()).ok())
        .map(task_profile_to_dto);

    let best_prog = pick_best_candidate(run, candidates);
    let (cur_sim, computed_roi) =
        compute_final_sim_and_roi(run, candidates, best_prog, active_compile_tax_ms);

    let persisted_final_sim = bandits
        .iter()
        .find(|b| b.name == "final_sim_state")
        .and_then(|b| serde_json::from_value::<FinalSimulationReport>(b.state.clone()).ok());

    let explicit_win_prob = best_prog
        .and_then(|p| read_opt_f64_meta(p, "final_win_prob"))
        .or_else(|| {
            candidates
                .iter()
                .rev()
                .find_map(|p| read_opt_f64_meta(p, "final_win_prob"))
        })
        .or_else(|| persisted_final_sim.as_ref().and_then(|s| s.final_win_prob));

    let explicit_roi = best_prog
        .and_then(|p| read_opt_f64_meta(p, "roi_ms_per_usd"))
        .or_else(|| {
            candidates
                .iter()
                .rev()
                .find_map(|p| read_opt_f64_meta(p, "roi_ms_per_usd"))
        });

    let final_win_prob = explicit_win_prob
        .or_else(|| cur_sim.as_ref().and_then(|s| s.final_win_prob))
        .and_then(|v| finite_opt(Some(v)));
    let roi_ms_per_usd = explicit_roi
        .or(computed_roi)
        .and_then(|v| finite_opt(Some(v)));

    let gap_ratio_eta = task_profile
        .as_ref()
        .and_then(|tp| tp.gap_ratio_eta)
        .or_else(|| {
            compute_gap_ratio_eta(
                cur_sim
                    .as_ref()
                    .or(persisted_final_sim.as_ref())
                    .map(|s| s.est_cloud_dev_ms),
                run.config.metrology.rival_steady_ms,
            )
        })
        .and_then(|v| finite_opt(Some(v)));

    let supernet_tier = task_profile
        .as_ref()
        .map(|tp| tp.supernet_tier.clone())
        .or_else(|| {
            gap_ratio_eta.map(|eta| {
                route_supernet_tier(Some(eta), run.stagnation_steps)
                    .as_str()
                    .to_owned()
            })
        });

    let attribution = resolve_run_attribution(candidates, best_prog);
    let supernet_summary = resolve_supernet_summary(bandits);
    let (online_fdr_discoveries, online_fdr_alpha_t, online_fdr_tests_run) =
        resolve_online_fdr(bandits);
    let (drift_triggers, anchor_ref_ms) = resolve_e_detector(bandits);

    EvolveNextTelemetry {
        preset,
        available_presets,
        task_profile,
        supernet_tier,
        gap_ratio_eta,
        final_win_prob,
        roi_ms_per_usd,
        attribution,
        saturation_status,
        supernet_summary,
        online_fdr_discoveries,
        online_fdr_alpha_t,
        online_fdr_tests_run,
        drift_triggers,
        anchor_ref_ms,
    }
}

/// Extracts or computes AHE 2-Bit attribution for a single candidate program.
#[must_use]
pub(super) fn attribution_from_program(
    prog: &Program,
    baseline: Option<&Program>,
) -> Option<AttributionViewDto> {
    if let Some(verdict) = prog
        .metadata
        .get("attribution")
        .and_then(|v| serde_json::from_value::<AttributionVerdict>(v.clone()).ok())
    {
        return Some(verdict_to_dto(verdict));
    }

    let manifest = prog
        .metadata
        .get("change_manifest")
        .and_then(|v| serde_json::from_value::<ChangeManifest>(v.clone()).ok())?;
    let cand_rep = prog.eval_report.as_ref()?;
    let base_rep = baseline.and_then(|b| b.eval_report.as_ref());
    let cand_score = cand_view(prog).0;
    let base_score = baseline.and_then(|b| cand_view(b).0);
    let score_improved = prog.acceptance == AcceptanceState::Champion
        || cand_score.zip(base_score).is_some_and(|(c, b)| c > b);
    let verdict = verify_change_manifest(&manifest, base_rep, cand_rep, score_improved);
    Some(verdict_to_dto(verdict))
}

fn task_profile_to_dto(tp: TaskProfile) -> TaskProfileViewDto {
    TaskProfileViewDto {
        problem_keywords: tp.problem_keywords,
        compile_tax_pct: finite_zero(tp.compile_tax_pct),
        instance_count: tp.instance_count,
        instance_cost_cv: finite_zero(tp.instance_cost_cv),
        is_grid_or_gf2: tp.is_grid_or_gf2,
        is_sparse_graph: tp.is_sparse_graph,
        max_integer_bits: tp.max_integer_bits,
        incumbent_steady_ms: finite_opt(tp.incumbent_steady_ms),
        target_steady_ms: finite_opt(tp.target_steady_ms),
        gap_ratio_eta: finite_opt(tp.gap_ratio_eta),
        supernet_tier: tp.supernet_tier.as_str().to_owned(),
        recommended_mode: tp.recommended_mode,
        matched_card_ids: tp.matched_card_ids,
        notes: tp.notes,
    }
}

fn verdict_to_dto(v: AttributionVerdict) -> AttributionViewDto {
    let outcome = serde_json::to_value(v.outcome)
        .ok()
        .and_then(|val| val.as_str().map(ToOwned::to_owned))
        .unwrap_or_else(|| "unknown".to_owned());
    AttributionViewDto {
        outcome,
        score_improved: v.score_improved,
        prediction_hit: v.prediction_hit,
        observed_metric: v.observed_metric,
        baseline_value: finite_opt(v.baseline_value),
        candidate_value: finite_opt(v.candidate_value),
        observed_delta_pct: finite_opt(v.observed_delta_pct),
        reason: v.reason,
    }
}

fn pick_best_candidate<'a>(run: &RunRecord, candidates: &'a [Program]) -> Option<&'a Program> {
    if let Some(best_id) = run.best_candidate_id
        && let Some(found) = candidates.iter().find(|p| p.id == best_id)
    {
        return Some(found);
    }
    candidates
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            p.acceptance == AcceptanceState::Champion
                || p.eval_report
                    .as_ref()
                    .is_some_and(|r| r.status == EvalStatus::Passed)
        })
        .max_by(|(ia, a), (ib, b)| {
            let sa = cand_view(a).0.unwrap_or(f64::NEG_INFINITY);
            let sb = cand_view(b).0.unwrap_or(f64::NEG_INFINITY);
            sa.total_cmp(&sb)
                .then_with(|| a.iteration_found.cmp(&b.iteration_found))
                .then_with(|| ia.cmp(ib))
        })
        .map(|(_, p)| p)
}

fn simulate_for_program(
    run: &RunRecord,
    prog: &Program,
    active_compile_tax_ms: Option<f64>,
) -> Option<FinalSimulationReport> {
    let spec = run.config.metrology.final_regime.as_ref()?;
    let report = prog.eval_report.as_ref()?;
    let rt_ms = report
        .measurements
        .runtime_ms
        .filter(|v| v.is_finite() && *v > 0.0)?;
    let compile_ms = report
        .measurements
        .compile_tax_ms
        .or(active_compile_tax_ms)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(rt_ms * 0.25)
        .min(rt_ms);
    let n_inst = spec.dev_instances_per_file.max(1) as f64;
    let solve_per_inst = ((rt_ms - compile_ms).max(0.0)) / n_inst;
    let code_bytes = prog
        .metrics
        .get("code_bytes")
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(prog.code.len() as f64) as usize;
    Some(simulate_final_regime(
        spec,
        DecomposedTiming {
            compile_load_ms_per_proc: compile_ms,
            solve_ms_per_instance: solve_per_inst,
            source_bytes: code_bytes,
        },
        run.config.metrology.rival_steady_ms,
        run.config.metrology.rival_submitted_earlier,
    ))
}

fn compute_final_sim_and_roi(
    run: &RunRecord,
    candidates: &[Program],
    best_prog: Option<&Program>,
    active_compile_tax_ms: Option<f64>,
) -> (Option<FinalSimulationReport>, Option<f64>) {
    if run.config.metrology.final_regime.is_none() {
        return (None, None);
    }
    let cur_prog = best_prog
        .filter(|p| {
            p.eval_report
                .as_ref()
                .and_then(|r| r.measurements.runtime_ms)
                .is_some_and(|v| v.is_finite() && v > 0.0)
        })
        .or_else(|| {
            candidates.iter().rev().find(|p| {
                p.eval_report
                    .as_ref()
                    .and_then(|r| r.measurements.runtime_ms)
                    .is_some_and(|v| v.is_finite() && v > 0.0)
            })
        });
    let Some(cur) = cur_prog else {
        return (None, None);
    };
    let Some(cur_sim) = simulate_for_program(run, cur, active_compile_tax_ms) else {
        return (None, None);
    };

    let prev_prog = candidates
        .iter()
        .take_while(|p| p.id != cur.id)
        .filter(|p| {
            p.eval_report
                .as_ref()
                .is_some_and(|r| r.status == EvalStatus::Passed)
                && p.eval_report
                    .as_ref()
                    .and_then(|r| r.measurements.runtime_ms)
                    .is_some_and(|v| v.is_finite() && v > 0.0)
        })
        .fold(None::<&Program>, |acc, p| {
            if Some(p.id) == cur.parent_id {
                Some(p)
            } else if acc.is_some_and(|prev| Some(prev.id) == cur.parent_id) {
                acc
            } else if p.acceptance == AcceptanceState::Champion || acc.is_none() {
                Some(p)
            } else {
                acc
            }
        });

    let roi = prev_prog
        .and_then(|prev| simulate_for_program(run, prev, active_compile_tax_ms))
        .and_then(|prev_sim| {
            let cost = cur
                .eval_report
                .as_ref()
                .and_then(|r| r.measurements.cost_usd)
                .or_else(|| cur.metadata.get("cost_usd").and_then(Value::as_f64))
                .or_else(|| (run.total_cost_usd > 0.0).then_some(run.total_cost_usd));
            compute_roi_ms_per_usd(
                prev_sim.est_cloud_final_ms - cur_sim.est_cloud_final_ms,
                cost,
            )
        });

    (Some(cur_sim), roi)
}

fn resolve_run_attribution(
    candidates: &[Program],
    best_prog: Option<&Program>,
) -> Option<AttributionViewDto> {
    let find_baseline = |prog: &Program| -> Option<&Program> {
        prog.parent_id
            .and_then(|pid| candidates.iter().find(|c| c.id == pid))
            .or_else(|| {
                candidates
                    .iter()
                    .take_while(|c| c.id != prog.id)
                    .find(|c| c.eval_report.is_some())
            })
    };

    if let Some(best) = best_prog
        && let Some(attr) = attribution_from_program(best, find_baseline(best))
    {
        return Some(attr);
    }
    candidates
        .iter()
        .rev()
        .find_map(|cand| attribution_from_program(cand, find_baseline(cand)))
}

fn read_opt_f64_meta(prog: &Program, key: &str) -> Option<f64> {
    prog.metadata
        .get(key)
        .and_then(Value::as_f64)
        .or_else(|| {
            prog.eval_report
                .as_ref()
                .and_then(|r| r.evidence.raw_json.as_ref())
                .and_then(|raw| raw.get(key))
                .and_then(Value::as_f64)
        })
        .filter(|v| v.is_finite())
}

fn resolve_supernet_summary(bandits: &[BanditStateRow]) -> Option<SupernetSummaryViewDto> {
    let supernet = bandits
        .iter()
        .find(|b| b.name == "true_supernet_state")
        .and_then(|b| serde_json::from_value::<TrueSupernetState>(b.state.clone()).ok())?;
    let info = supernet.inspect();
    Some(SupernetSummaryViewDto {
        ebr_updates: info.ebr_updates,
        ebr_delta_conv: finite_zero(info.ebr_delta_conv),
        asg_state_count: info.asg_state_count,
        asg_last_state: supernet.automaton.recent_trace.last().cloned(),
        dag_policy_updates: info.dag_policy_updates,
        last_active_operator: info.last_active_operator.map(enum_label),
        strategy_candidate_count: info.strategy_candidate_count,
        sxm_assigned_count: info.sxm_assigned_count,
    })
}

fn resolve_online_fdr(bandits: &[BanditStateRow]) -> (Option<u64>, Option<f64>, Option<u64>) {
    let Some(row) = bandits.iter().find(|b| b.name == "online_fdr_state") else {
        return (None, None, None);
    };
    let state = row.state.get("state");
    let discoveries = state
        .and_then(|s| s.get("discoveries"))
        .and_then(Value::as_u64);
    let alpha_t = state
        .and_then(|s| s.get("last_alpha_t"))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0);
    let tests_run = state
        .and_then(|s| s.get("tests_run"))
        .and_then(Value::as_u64);
    (discoveries, alpha_t, tests_run)
}

fn resolve_e_detector(bandits: &[BanditStateRow]) -> (Option<u64>, Option<f64>) {
    let Some(row) = bandits.iter().find(|b| b.name == "e_detector_state") else {
        return (None, None);
    };
    let sr_trig = row
        .state
        .pointer("/sr/state/triggers_count")
        .and_then(Value::as_u64);
    let cusum_trig = row
        .state
        .pointer("/cusum/state/triggers_count")
        .and_then(Value::as_u64);
    let drift_triggers = match (sr_trig, cusum_trig) {
        (Some(a), Some(b)) => Some(a.saturating_add(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let anchor_ref_ms = row
        .state
        .get("anchor_ref_ms")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0);
    (drift_triggers, anchor_ref_ms)
}
