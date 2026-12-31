//! View builders for lineage trees, MAP-Elites grids, candidate details, bandits, and migrations.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use brachis_core::selection::bandit::{BanditStateCodec, SHINKA_STATE_FORMAT};
use brachis_core::storage::{MapEliteCellRow, RunRecord};
use brachis_core::{CandidateId, EvalReport, IslandId, Program};
use chrono::{DateTime, Utc};
use serde_json::{Value, json};

use super::dtos::{
    BanditArmDto, BanditStateDto, FeatureBoundDto, HotspotDto, LineageTreeDto, MapEliteCellDto,
    MapElitesDto, MeasurementRowDto, MigrationEventDto, ProgramDetailDto, TreeEdgeDto, TreeNodeDto,
};
use super::evolve_next::attribution_from_program;
use super::{
    cand_cpu, cand_status, cand_view, enum_label, finite_opt, finite_zero, gate_label,
    sanitize_f64_map, truncate_utf8,
};

/// Builds the lineage DAG payload including primary parent and 3-way merge edges.
pub(super) fn build_tree_dto(
    run_id: String,
    best_id: Option<CandidateId>,
    candidates: &[Program],
) -> LineageTreeDto {
    let ids: BTreeSet<String> = candidates.iter().map(|p| p.id.to_string()).collect();
    let best_s = best_id.map(|c| c.to_string());
    let (mut max_generation, mut nodes, mut edges) =
        (0u64, Vec::with_capacity(candidates.len()), Vec::new());

    for p in candidates {
        max_generation = max_generation.max(p.generation);
        let id = p.id.to_string();
        let parent_id = p.parent_id.map(|c| c.to_string());
        let (score, cpu_us, status, accepted) = cand_view(p);
        let secondary_parent_ids: Vec<String> = p
            .secondary_parent_ids
            .iter()
            .map(|c| c.to_string())
            .collect();
        for (src, kind) in parent_id
            .iter()
            .map(|s| (s, "primary"))
            .chain(secondary_parent_ids.iter().map(|s| (s, "merge")))
        {
            if ids.contains(src) {
                edges.push(TreeEdgeDto {
                    from: src.clone(),
                    to: id.clone(),
                    kind: kind.into(),
                });
            }
        }
        nodes.push(TreeNodeDto {
            is_best: best_s.as_deref() == Some(&id),
            id,
            parent_id,
            secondary_parent_ids,
            island_id: p.island_id.index(),
            generation: p.generation,
            iteration_found: p.iteration_found,
            score,
            cpu_us,
            status,
            accepted,
            variation_op: p.variation_op.map(enum_label),
            migrant: p.migrant,
            offspring_count: p.offspring_count,
            created_at: p.created_at,
        });
    }
    LineageTreeDto {
        run_id,
        nodes,
        edges,
        max_generation,
    }
}

/// Builds the MAP-Elites grid snapshot, feature bounds, and fill statistics.
pub(super) fn build_map_elites_dto(
    run_id: String,
    run: &RunRecord,
    selected_island: Option<usize>,
    cells: Vec<MapEliteCellRow>,
    all: &[MapEliteCellRow],
    cands: &[Program],
) -> MapElitesDto {
    let cmap: BTreeMap<CandidateId, &Program> = cands.iter().map(|p| (p.id, p)).collect();
    let mut avail: BTreeSet<String> = run
        .config
        .database
        .feature_dimensions
        .iter()
        .cloned()
        .collect();
    avail.extend(all.iter().flat_map(|c| c.features.keys().cloned()));
    avail.extend(cands.iter().flat_map(|p| p.features.keys().cloned()));
    let available_dimensions: Vec<String> = avail.into_iter().collect();

    let bounds = available_dimensions
        .iter()
        .filter_map(|dim| {
            let vals: Vec<f64> = all
                .iter()
                .filter_map(|c| c.features.get(dim).copied())
                .filter(|v| v.is_finite())
                .collect();
            let src = if vals.is_empty() {
                cands
                    .iter()
                    .filter_map(|p| p.features.get(dim).copied())
                    .filter(|v| v.is_finite())
                    .collect()
            } else {
                vals
            };
            let (min, max) = src
                .into_iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                    (a.min(v), b.max(v))
                });
            (min.is_finite() && max.is_finite()).then(|| FeatureBoundDto {
                name: dim.clone(),
                min,
                max,
            })
        })
        .collect();

    let islands: Vec<usize> = (0..run.config.database.num_islands)
        .chain(all.iter().map(|c| c.island_id.index()))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let (dims, bins) = (
        run.config.database.feature_dimensions.clone(),
        run.config.database.feature_bins.max(1),
    );
    let per_cap = bins.saturating_pow(dims.len().clamp(1, 3) as u32);
    let total_capacity = if selected_island.is_some() {
        per_cap
    } else {
        per_cap.saturating_mul(islands.len().max(1))
    }
    .max(1);

    let cell_dtos: Vec<MapEliteCellDto> = cells
        .into_iter()
        .map(|c| {
            let pr = cmap.get(&c.candidate_id).copied();
            MapEliteCellDto {
                island_id: c.island_id.index(),
                cell_key: c.cell_key,
                candidate_id: c.candidate_id.to_string(),
                score: finite_opt(Some(c.score)),
                cpu_us: pr.and_then(|p| finite_opt(cand_cpu(p))),
                features: c
                    .features
                    .into_iter()
                    .filter(|(_, v)| v.is_finite())
                    .collect(),
                variation_op: pr.and_then(|p| p.variation_op.map(enum_label)),
                status: pr.map_or_else(|| "passed".into(), cand_status),
                generation: pr.map_or(0, |p| p.generation),
                migrant: pr.is_some_and(|p| p.migrant),
                updated_at: c.updated_at,
            }
        })
        .collect();
    let occupied_cells = cell_dtos.len();

    MapElitesDto {
        run_id,
        feature_dimensions: dims,
        available_dimensions,
        feature_bins: bins,
        scaling: enum_label(run.config.database.feature_scaling),
        selected_island,
        islands,
        total_capacity,
        occupied_cells,
        fill_rate: (occupied_cells as f64 / total_capacity as f64).min(1.0),
        bounds,
        cells: cell_dtos,
    }
}

/// Builds the full candidate inspection DTO including source, multi-file map, logs, and hotspots.
pub(super) fn build_program_detail(
    p: &Program,
    baseline: Option<&Program>,
    measurements: Vec<MeasurementRowDto>,
) -> ProgramDetailDto {
    let ((score, cpu_us, status, accepted), rep) = (cand_view(p), p.eval_report.as_ref());
    let (gate_label, (code, code_truncated)) = (
        gate_label(p, accepted, &status),
        truncate_utf8(&p.code, 200_000),
    );
    ProgramDetailDto {
        id: p.id.to_string(),
        run_id: p.run_id.as_str().into(),
        parent_id: p.parent_id.map(|c| c.to_string()),
        secondary_parent_ids: p
            .secondary_parent_ids
            .iter()
            .map(|c| c.to_string())
            .collect(),
        island_id: p.island_id.index(),
        generation: p.generation,
        iteration_found: p.iteration_found,
        language: p.language.clone(),
        code_hash: p.code_hash.clone(),
        git_oid: p.git_oid.as_ref().map(|g| g.as_str().into()),
        code,
        code_truncated,
        score,
        cpu_us,
        status,
        accepted,
        gate_label,
        variation_op: p.variation_op.map(enum_label),
        migrant: p.migrant,
        offspring_count: p.offspring_count,
        candidate_files: p.candidate_files.clone(),
        entrypoint_path: p.entrypoint_path.clone(),
        paradigm: p.paradigm.clone(),
        search_mode: p.search_mode.map(|m| m.as_str().to_owned()),
        branch_index: p.branch_index,
        acceptance: enum_label(p.acceptance),
        stepping_stone_reason: p
            .metadata
            .get("stepping_stone_reason")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        promotion_reason: p
            .metadata
            .get("promotion_reason")
            .or_else(|| p.metadata.get("gate_reason"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        ast_tokens: finite_opt(p.metrics.get("ast_tokens").copied()),
        per_instance_cost_ms: rep
            .map(|r| {
                r.measurements
                    .per_instance_cost_ms
                    .iter()
                    .filter(|(_, v)| v.is_finite())
                    .map(|(k, v)| (k.clone(), *v))
                    .collect()
            })
            .unwrap_or_default(),
        metrics: sanitize_f64_map(&p.metrics),
        features: sanitize_f64_map(&p.features),
        per_task_scores: rep
            .map(|r| sanitize_f64_map(&r.measurements.per_task_scores))
            .unwrap_or_default(),
        scalar_scores: rep
            .map(|r| sanitize_f64_map(&r.measurements.scalar_scores))
            .unwrap_or_default(),
        metadata: p.metadata.clone(),
        error_message: rep.and_then(|r| r.error_message.clone()),
        stdout_excerpt: rep
            .map(|r| truncate_utf8(&r.evidence.stdout, 8_000).0)
            .unwrap_or_default(),
        stderr_excerpt: rep
            .map(|r| truncate_utf8(&r.evidence.stderr, 8_000).0)
            .unwrap_or_default(),
        trace_summary: rep.and_then(|r| r.evidence.trace_summary.clone()),
        hotspots: rep.map(extract_hotspots).unwrap_or_default(),
        measurements,
        attribution: attribution_from_program(p, baseline),
        created_at: p.created_at,
    }
}

fn extract_hotspots(rep: &EvalReport) -> Vec<HotspotDto> {
    let pick = |arr: &[Value]| {
        arr.iter()
            .take(5)
            .filter_map(Value::as_object)
            .map(|o| HotspotDto {
                function: o
                    .get("function")
                    .or_else(|| o.get("fn"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .into(),
                location: o
                    .get("location")
                    .or_else(|| o.get("file"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .into(),
                pct_time: o
                    .get("pct_time")
                    .or_else(|| o.get("pct"))
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite()),
                self_time_ms: o
                    .get("self_time_ms")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite()),
            })
            .collect()
    };
    if let Some(a) = rep
        .evidence
        .raw_json
        .as_ref()
        .and_then(|r| {
            r.get("hotspots")
                .or_else(|| r.get("profile").and_then(|p| p.get("hotspots")))
        })
        .and_then(Value::as_array)
    {
        return pick(a);
    }
    if let Some(v) = rep
        .measurements
        .artifacts
        .get("profiler")
        .or_else(|| rep.evidence.artifacts.get("profiler"))
        .or_else(|| rep.measurements.artifacts.get("hotspots"))
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        && let Some(a) = v
            .get("hotspots")
            .and_then(Value::as_array)
            .or_else(|| v.as_array())
    {
        return pick(a);
    }
    rep.evidence
        .trace_summary
        .iter()
        .flat_map(|t| t.lines())
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("Profiler"))
        .take(5)
        .map(|line| {
            let pct_time = line
                .rfind('%')
                .and_then(|i| {
                    line[..i]
                        .chars()
                        .rev()
                        .take_while(|c| c.is_ascii_digit() || *c == '.')
                        .collect::<String>()
                        .chars()
                        .rev()
                        .collect::<String>()
                        .parse()
                        .ok()
                })
                .filter(|v: &f64| v.is_finite());
            HotspotDto {
                function: line.into(),
                location: String::new(),
                pct_time,
                self_time_ms: None,
            }
        })
        .collect()
}

/// Decodes a persisted bandit or scheduler JSON checkpoint into per-arm UI diagnostics.
pub(super) fn parse_bandit_state(
    name: String,
    raw_state: Value,
    updated_at: DateTime<Utc>,
) -> BanditStateDto {
    let (format, non_finite_fields, inner) = match BanditStateCodec::decode_document(&raw_state) {
        Ok((m, nf)) => (
            SHINKA_STATE_FORMAT.into(),
            nf.into_iter().collect(),
            Some(m),
        ),
        Err(_) => (
            raw_state
                .get("format")
                .and_then(Value::as_str)
                .unwrap_or("generic")
                .into(),
            raw_state
                .get("non_finite_fields")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(Into::into).collect())
                .unwrap_or_default(),
            raw_state
                .get("state")
                .and_then(Value::as_object)
                .or_else(|| raw_state.as_object()),
        ),
    };
    let (mut arms, mut baseline, mut obs_min, mut obs_max) = (Vec::new(), None, None, None);
    if let Some(obj) = inner {
        let f_opt = |v: &Value| v.as_f64().filter(|x| x.is_finite());
        baseline = obj.get("baseline").and_then(f_opt);
        obs_min = obj.get("obs_min").and_then(f_opt);
        obs_max = obj.get("obs_max").and_then(f_opt);
        let arr_any = |keys: &[&str]| {
            keys.iter()
                .find_map(|k| obj.get(*k).and_then(Value::as_array))
                .map(|x| x.iter().map(f_opt).collect::<Vec<_>>())
                .unwrap_or_default()
        };
        let ns_v = arr_any(&["n_submitted", "n_pulls", "raw_visits"]);
        let nc_v = arr_any(&["n_completed", "n_pulls", "raw_visits"]);
        let nf_v = arr_any(&["n_failed"]);
        let rd_v = arr_any(&["recent_delivered"]);
        let rf_v = arr_any(&["recent_failed"]);
        let s_v = arr_any(&["s"]);
        let d_v = arr_any(&["divs"]);
        let ncost_v = arr_any(&["n_costs"]);
        let tcost_v = arr_any(&["total_costs"]);
        let al_v = arr_any(&["alpha", "alphas"]);
        let be_v = arr_any(&["beta", "betas"]);
        let wt_v = arr_any(&["weights", "probs", "p"]);
        let dr_v = arr_any(&["decayed_rewards"]);
        let dv_v = arr_any(&["decayed_visits"]);
        let best_v = arr_any(&["best_per_arm"]);

        let explicit_names: Option<Vec<String>> = obj
            .get("arm_names")
            .or_else(|| obj.get("names"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .enumerate()
                    .map(|(i, v)| v.as_str().map_or_else(|| format!("arm_{i}"), Into::into))
                    .collect()
            });
        let arm_count = explicit_names.as_ref().map_or_else(
            || {
                [
                    ns_v.len(),
                    nc_v.len(),
                    wt_v.len(),
                    al_v.len(),
                    dr_v.len(),
                    dv_v.len(),
                    best_v.len(),
                ]
                .into_iter()
                .max()
                .unwrap_or(0)
            },
            Vec::len,
        );
        let names: Vec<String> = explicit_names
            .unwrap_or_else(|| (0..arm_count).map(|i| format!("island_{i}")).collect());
        let at = |v: &[Option<f64>], i: usize| v.get(i).copied().flatten().unwrap_or(0.0);
        for (i, arm_name) in names.into_iter().enumerate() {
            let (ns, nc, nf, rd, rf, tc, ncost) = (
                at(&ns_v, i),
                at(&nc_v, i),
                at(&nf_v, i),
                at(&rd_v, i),
                at(&rf_v, i),
                at(&tcost_v, i),
                at(&ncost_v, i),
            );
            let failure_ema = (if rd + rf > 0.0 {
                rf / (rd + rf)
            } else if nc + nf > 0.0 {
                nf / (nc + nf)
            } else {
                0.0
            })
            .clamp(0.0, 1.0);
            let mut raw_extra = BTreeMap::new();
            let score = match (
                al_v.get(i).copied().flatten(),
                be_v.get(i).copied().flatten(),
                s_v.get(i).copied().flatten(),
                d_v.get(i).copied().flatten(),
                dr_v.get(i).copied().flatten(),
                dv_v.get(i).copied().flatten(),
                wt_v.get(i).copied().flatten(),
            ) {
                (Some(a), Some(b), _, _, _, _, _) => {
                    raw_extra.insert("alpha".into(), json!(finite_zero(a)));
                    raw_extra.insert("beta".into(), json!(finite_zero(b)));
                    finite_opt((a + b > 0.0).then(|| a / (a + b)))
                }
                (_, _, Some(sv), Some(dv), _, _, _) => {
                    raw_extra.insert("s".into(), json!(sv));
                    raw_extra.insert("div".into(), json!(dv));
                    finite_opt((dv > 0.0).then(|| sv / dv))
                }
                (_, _, _, _, Some(dr), Some(dv), _) => {
                    raw_extra.insert("decayed_reward".into(), json!(dr));
                    raw_extra.insert("decayed_visits".into(), json!(dv));
                    if let Some(best) = best_v.get(i).copied().flatten() {
                        raw_extra.insert("best_score".into(), json!(best));
                    }
                    finite_opt((dv > 0.0).then(|| dr / dv))
                }
                (_, _, _, _, _, _, Some(w)) => {
                    raw_extra.insert("weight".into(), json!(w));
                    finite_opt(Some(w))
                }
                _ => None,
            };
            arms.push(BanditArmDto {
                name: arm_name,
                score,
                n_submitted: finite_zero(ns),
                n_completed: finite_zero(nc),
                effective_n: finite_zero(ns.max(nc)),
                virtual_loss: finite_zero((ns - nc).max(0.0)),
                n_failed: finite_zero(nf),
                failure_ema: finite_zero(failure_ema),
                mean_cost: finite_opt((ncost > 0.0).then(|| tc / ncost)),
                total_cost: finite_zero(tc),
                raw_extra,
            });
        }
    }
    BanditStateDto {
        name,
        format,
        non_finite_fields,
        baseline,
        obs_min,
        obs_max,
        arms,
        raw_state,
        updated_at,
    }
}

/// Collects migration and island-spawn timeline events from JSONL ledger and migrant candidates.
pub(super) fn collect_migrations(
    cands: &[Program],
    ledger_path: Option<&Path>,
) -> Vec<MigrationEventDto> {
    let (mut events, mut seen) = (Vec::new(), BTreeSet::new());
    for v in ledger_path
        .and_then(|p| fs::read_to_string(p).ok())
        .into_iter()
        .flat_map(|s| {
            s.lines()
                .filter_map(|l| serde_json::from_str::<Value>(l).ok())
                .collect::<Vec<_>>()
        })
    {
        let kind = v.get("kind").and_then(Value::as_str).unwrap_or("");
        if !kind.contains("migrat") && !kind.contains("island_spawn") {
            continue;
        }
        let pl = v.get("payload").and_then(Value::as_object);
        let candidate_id: Option<String> = v
            .get("candidate_id")
            .or_else(|| pl.and_then(|p| p.get("candidate_id")))
            .and_then(Value::as_str)
            .map(Into::into);
        if let Some(ref c) = candidate_id {
            seen.insert(c.clone());
        }
        let timestamp = v
            .get("timestamp")
            .and_then(Value::as_str)
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map_or_else(Utc::now, |d| d.with_timezone(&Utc));
        events.push(MigrationEventDto {
            seq: v.get("seq").and_then(Value::as_u64),
            kind: kind.into(),
            candidate_id,
            from_island: pl
                .and_then(|p| p.get("from_island"))
                .and_then(Value::as_u64)
                .map(|x| x as usize),
            to_island: pl
                .and_then(|p| p.get("to_island"))
                .or_else(|| v.get("island_id"))
                .and_then(Value::as_u64)
                .map(|x| x as usize),
            reason: pl
                .and_then(|p| p.get("reason"))
                .and_then(Value::as_str)
                .unwrap_or(kind)
                .into(),
            timestamp,
        });
    }
    for p in cands
        .iter()
        .filter(|p| p.migrant && !seen.contains(&p.id.to_string()))
    {
        events.push(MigrationEventDto {
            seq: None,
            kind: "migration".into(),
            candidate_id: Some(p.id.to_string()),
            from_island: p.effective_migrated_from_island().map(IslandId::index),
            to_island: Some(p.island_id.index()),
            reason: p
                .effective_migration_reason()
                .unwrap_or("migrant candidate")
                .into(),
            timestamp: p.created_at,
        });
    }
    events.sort_by(|a, b| {
        b.timestamp
            .cmp(&a.timestamp)
            .then_with(|| b.seq.cmp(&a.seq))
    });
    events
}
