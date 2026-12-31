//! Overview snapshot, Champion curve progression, Amdahl phase breakdown, and search mode helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use brachis_core::eval::is_champion_eligible_tier;
use brachis_core::storage::{BlobStore, RunRecord, SqliteStore};
use brachis_core::{
    AcceptanceState, ParadigmScheduler, Program, compute_amdahl_attribution,
    find_disjoint_specialist_pair,
};
use serde_json::Value;

use super::dtos::{CandidateSummaryDto, CurvePointDto, IslandDto, RunSnapshotDto, RunSummaryDto};
use super::evolve_next::{canonical_preset_name, resolve_evolve_next_telemetry};
use super::{
    SqliteUiDataSource, UiError, cand_view, compute_budget, enum_label, finite_opt, finite_zero,
    gate_label,
};

const PARADIGM_SCHEDULER_KEY: &str = "paradigm_scheduler_state";
const PHASE_BREAKDOWN_KEY: &str = "phase_breakdown_state";

/// Builds the full overview snapshot for a run, including the Champion ratchet curve and Amdahl breakdown.
pub(super) fn build_snapshot(
    ds: &SqliteUiDataSource,
    path: &Path,
    run: RunRecord,
    store: &SqliteStore,
) -> Result<RunSnapshotDto, UiError> {
    let blobs = ds.blob_store_for(path, &run.id);
    let (candidates, islands) = (
        store.list_candidates_for_run(&run.id, blobs.as_ref())?,
        sanitize_islands(store.list_islands(&run.id)?),
    );
    let (cells, pareto) = (
        store.list_map_elite_cells(&run.id, None)?,
        store.list_pareto_frontier(&run.id, None)?,
    );
    let has_explicit_champions = candidates
        .iter()
        .any(|p| p.acceptance == AcceptanceState::Champion);
    let (mut inc_s, mut inc_c, mut base_c) = (None::<f64>, None::<f64>, None::<f64>);
    let (mut curve, mut top) = (
        Vec::with_capacity(candidates.len()),
        Vec::with_capacity(candidates.len()),
    );

    for (idx, p) in candidates.iter().enumerate() {
        let ((score, cpu_us, status, accepted), op) =
            (cand_view(p), p.variation_op.map(enum_label));
        let ok = !matches!(
            status.as_str(),
            "failed" | "timed_out" | "error" | "rejected"
        );
        let full_tier = p
            .eval_report
            .as_ref()
            .is_none_or(|r| is_champion_eligible_tier(r.tier));
        let is_champion_eligible = match p.acceptance {
            AcceptanceState::Champion => true,
            AcceptanceState::Rejected => false,
            AcceptanceState::SteppingStone => !has_explicit_champions && full_tier && ok,
            AcceptanceState::Pending => accepted && full_tier && ok,
        };
        if idx == 0 && cpu_us.is_some() {
            base_c = cpu_us;
        }
        let mut is_new_best = false;
        if let Some(s) = score
            && is_champion_eligible
            && inc_s.is_none_or(|b| s > b)
        {
            inc_s = Some(s);
            is_new_best = true;
        }
        if let Some(c) = cpu_us
            && is_champion_eligible
            && inc_c.is_none_or(|b| c < b)
        {
            inc_c = Some(c);
        }
        let id = p.id.to_string();
        curve.push(CurvePointDto {
            candidate_id: id.clone(),
            iteration: p.iteration_found,
            generation: p.generation,
            island_id: p.island_id.index(),
            score,
            incumbent_score: inc_s,
            cpu_us,
            incumbent_cpu_us: inc_c,
            gate_label: gate_label(p, accepted, &status),
            status: status.clone(),
            accepted,
            variation_op: op.clone(),
            migrant: p.migrant,
            is_new_best,
            created_at: p.created_at,
        });
        if accepted && ok {
            top.push(CandidateSummaryDto {
                id,
                parent_id: p.parent_id.map(|c| c.to_string()),
                island_id: p.island_id.index(),
                generation: p.generation,
                iteration_found: p.iteration_found,
                score,
                cpu_us,
                status,
                accepted,
                variation_op: op,
                migrant: p.migrant,
                offspring_count: p.offspring_count,
                language: p.language.clone(),
                created_at: p.created_at,
            });
        }
    }

    top.sort_by(|a, b| {
        b.score
            .unwrap_or(f64::NEG_INFINITY)
            .total_cmp(&a.score.unwrap_or(f64::NEG_INFINITY))
            .then_with(|| b.iteration_found.cmp(&a.iteration_found))
    });
    top.truncate(25);

    let (dims, bins) = (
        run.config.database.feature_dimensions.clone(),
        run.config.database.feature_bins.max(1),
    );
    let cap = bins
        .saturating_pow(dims.len().clamp(1, 3) as u32)
        .saturating_mul(run.config.database.num_islands.max(islands.len()).max(1))
        .max(1);
    let (budget, pareto_count) = (
        compute_budget(&run, &candidates),
        pareto
            .iter()
            .map(|r| r.candidate_id)
            .collect::<BTreeSet<_>>()
            .len(),
    );
    let mut summary = run_to_summary(&run, path.to_string_lossy().into_owned());
    if summary.total_evaluations == 0 && !candidates.is_empty() {
        summary.total_evaluations = candidates.len() as u64;
    }
    if summary.best_score.is_none() {
        summary.best_score = inc_s;
    }
    let (phase_breakdown_ms, compile_tax_pct) =
        resolve_phase_breakdown(store, &run, &candidates, blobs.as_ref())?;
    let search_mode = resolve_search_mode(
        store,
        &run,
        &candidates,
        summary.best_score,
        &phase_breakdown_ms,
        blobs.as_ref(),
    )?;
    let bandits = store.list_bandit_states(&run.id)?;
    let active_compile_tax_ms = bandits
        .iter()
        .find(|b| b.name == PHASE_BREAKDOWN_KEY)
        .and_then(|b| b.state.get("compile_tax_ms"))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0);
    let next_tel =
        resolve_evolve_next_telemetry(&run, &candidates, &bandits, active_compile_tax_ms);

    Ok(RunSnapshotDto {
        run: summary,
        data_version: ds.read_data_version_for(path),
        archive_fill_ratio: (cells.len() as f64 / cap as f64).min(1.0),
        map_elites_occupied: cells.len(),
        map_elites_capacity: cap,
        pareto_count,
        best_cpu_us: inc_c,
        baseline_cpu_us: base_c,
        feature_dimensions: dims,
        feature_bins: bins,
        budget,
        curve,
        top_candidates: top,
        islands,
        latest_insight: store.latest_insight(&run.id)?,
        search_mode,
        phase_breakdown_ms,
        compile_tax_pct,
        available_presets: next_tel.available_presets,
        task_profile: next_tel.task_profile,
        supernet_tier: next_tel.supernet_tier,
        gap_ratio_eta: next_tel.gap_ratio_eta,
        final_win_prob: next_tel.final_win_prob,
        roi_ms_per_usd: next_tel.roi_ms_per_usd,
        attribution: next_tel.attribution,
        saturation_status: next_tel.saturation_status,
        supernet_summary: next_tel.supernet_summary,
        online_fdr_discoveries: next_tel.online_fdr_discoveries,
        online_fdr_alpha_t: next_tel.online_fdr_alpha_t,
        online_fdr_tests_run: next_tel.online_fdr_tests_run,
        drift_triggers: next_tel.drift_triggers,
        anchor_ref_ms: next_tel.anchor_ref_ms,
    })
}

/// Extracts sanitized Amdahl phase breakdown (`ms`) and `compile_tax_pct` from the best/latest
/// evaluated candidate, falling back to persisted `phase_breakdown_state` in `bandit_states`.
fn resolve_phase_breakdown(
    store: &SqliteStore,
    run: &RunRecord,
    candidates: &[Program],
    blobs: Option<&BlobStore>,
) -> Result<(BTreeMap<String, f64>, Option<f64>), UiError> {
    let from_prog = |p: &Program| -> Option<(BTreeMap<String, f64>, Option<f64>)> {
        let m = &p.eval_report.as_ref()?.measurements;
        let map = sanitize_phase_map(&m.phase_breakdown_ms);
        (!map.is_empty()).then(|| (map, finite_nonneg(m.compile_tax_ms)))
    };

    let mut chosen = run.best_candidate_id.and_then(|best_id| {
        candidates
            .iter()
            .find(|p| p.id == best_id)
            .and_then(from_prog)
            .or_else(|| {
                blobs
                    .and_then(|b| store.get_candidate(best_id, Some(b)).ok().flatten())
                    .and_then(|p| from_prog(&p))
            })
    });

    if chosen.is_none() {
        chosen = candidates
            .iter()
            .enumerate()
            .filter_map(|(idx, p)| {
                from_prog(p).map(|b| {
                    (
                        cand_view(p).0.unwrap_or(f64::NEG_INFINITY),
                        p.iteration_found,
                        idx,
                        b,
                    )
                })
            })
            .max_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            })
            .map(|(_, _, _, b)| b);
    }

    if chosen.is_none()
        && let Some(val) = store.get_bandit_state(&run.id, PHASE_BREAKDOWN_KEY)?
    {
        let map = val
            .get("phase_breakdown_ms")
            .and_then(Value::as_object)
            .map(|obj| {
                obj.iter()
                    .filter_map(|(k, v)| {
                        v.as_f64()
                            .filter(|x| x.is_finite() && *x >= 0.0)
                            .map(|x| (k.clone(), x))
                    })
                    .collect::<BTreeMap<_, _>>()
            })
            .unwrap_or_default();
        if !map.is_empty() {
            let tax_ms = finite_nonneg(val.get("compile_tax_ms").and_then(Value::as_f64));
            chosen = Some((map, tax_ms));
        }
    }

    let Some((phase_breakdown_ms, compile_tax_ms)) = chosen else {
        return Ok((BTreeMap::new(), None));
    };
    let (_, compile_tax_pct) = compute_amdahl_attribution(&phase_breakdown_ms, compile_tax_ms);
    Ok((phase_breakdown_ms, finite_opt(compile_tax_pct)))
}

/// Resolves active `search_mode` from persisted `paradigm_scheduler_state` or the latest candidate.
fn resolve_search_mode(
    store: &SqliteStore,
    run: &RunRecord,
    candidates: &[Program],
    best_score: Option<f64>,
    phase_breakdown_ms: &BTreeMap<String, f64>,
    blobs: Option<&BlobStore>,
) -> Result<Option<String>, UiError> {
    if let Some(val) = store.get_bandit_state(&run.id, PARADIGM_SCHEDULER_KEY)? {
        if let Some(explicit) = val
            .get("search_mode")
            .or_else(|| val.get("mode"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Ok(Some(explicit.to_owned()));
        }
        if let Ok(sched) = serde_json::from_value::<ParadigmScheduler>(val) {
            let specialist_pair = find_disjoint_specialist_pair(candidates);
            let directive = sched.select_mode(
                best_score,
                !phase_breakdown_ms.is_empty(),
                phase_breakdown_ms,
                specialist_pair,
                None,
            );
            return Ok(Some(directive.mode.as_str().to_owned()));
        }
    }

    if let Some(mode) = candidates
        .iter()
        .rev()
        .find_map(|p| p.search_mode.map(|m| m.as_str().to_owned()))
    {
        return Ok(Some(mode));
    }
    if let (Some(b), Some(last)) = (blobs, candidates.last())
        && let Some(prog) = store.get_candidate(last.id, Some(b)).ok().flatten()
    {
        return Ok(prog.search_mode.map(|m| m.as_str().to_owned()));
    }
    Ok(None)
}

fn sanitize_phase_map(m: &BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    m.iter()
        .filter(|(_, v)| v.is_finite() && **v >= 0.0)
        .map(|(k, v)| (k.clone(), *v))
        .collect()
}

fn finite_nonneg(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite() && *x >= 0.0)
}

/// Converts a persisted `RunRecord` into a JSON-safe [`RunSummaryDto`].
pub(super) fn run_to_summary(r: &RunRecord, db_path: String) -> RunSummaryDto {
    RunSummaryDto {
        id: r.id.as_str().into(),
        name: r.name.clone(),
        preset: canonical_preset_name(&r.preset, r.config.preset),
        status: r.status.clone(),
        baseline_score: finite_opt(r.baseline_score),
        best_score: finite_opt(r.best_score),
        best_candidate_id: r.best_candidate_id.map(|c| c.to_string()),
        iteration: r.iteration,
        max_iterations: r.max_iterations,
        total_evaluations: r.total_evaluations,
        accepted_count: r.accepted_count,
        rejected_count: r.rejected_count,
        stagnation_steps: r.stagnation_steps,
        total_cost_usd: finite_zero(r.total_cost_usd),
        max_cost_usd: finite_opt(r.config.max_cost_usd),
        num_islands: r.config.database.num_islands,
        db_path,
        created_at: r.created_at,
        updated_at: r.updated_at,
    }
}

/// Sanitizes non-finite float fields across persisted island state rows.
pub(super) fn sanitize_islands(rows: Vec<IslandDto>) -> Vec<IslandDto> {
    rows.into_iter()
        .map(|mut r| {
            r.best_score = finite_opt(r.best_score);
            r.mean_score = finite_opt(r.mean_score);
            r.diversity = finite_opt(r.diversity);
            r.archive_fill_ratio = finite_zero(r.archive_fill_ratio);
            r.rmsprop_g = finite_zero(r.rmsprop_g);
            r.local_exploration_i = finite_zero(r.local_exploration_i);
            r
        })
        .collect()
}
