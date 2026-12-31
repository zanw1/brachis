//! GEPA Pareto frontier reconciliation and fallback computation for `/api/runs/{id}/pareto`.

use std::collections::{BTreeMap, BTreeSet};

use brachis_core::archive::pareto::{
    FrontierKey, find_dominator_programs, is_minimize_objective, orient_objective_score,
};
use brachis_core::{CandidateId, Program};

use super::dtos::{ParetoCandidateDto, ParetoDto, ParetoEntryDto};
use super::{cand_view, enum_label, finite_opt};

/// Builds a [`ParetoDto`] combining persisted frontier rows (reconciled for minimize/maximize
/// orientation and eligibility) or computing a fallback non-dominated set from eligible candidates.
pub(super) fn build_pareto_dto(
    run_id: &str,
    selected_type: Option<&str>,
    all: Vec<ParetoEntryDto>,
    cands: &[Program],
) -> ParetoDto {
    let mut ft_set: BTreeSet<String> = all.iter().map(|r| r.frontier_type.clone()).collect();
    if ft_set.is_empty() {
        ft_set.insert("computed".into());
    }
    let mut entries: Vec<ParetoEntryDto> = all
        .into_iter()
        .filter(|r| selected_type.is_none_or(|ft| r.frontier_type == ft))
        .map(|mut r| {
            r.score = finite_opt(r.score);
            r.objective_values.retain(|_, v| v.is_finite());
            r
        })
        .collect();
    let source = if entries.is_empty() {
        "computed"
    } else {
        "persisted"
    };
    let mut dim_set = BTreeSet::new();
    let mut cand_dtos: Vec<ParetoCandidateDto> = cands
        .iter()
        .map(|p| {
            let mut values = BTreeMap::new();
            let mut put = |k: String, v: f64| {
                if v.is_finite() && !values.contains_key(&k) {
                    dim_set.insert(k.clone());
                    values.insert(k, v);
                }
            };
            if let Some(r) = &p.eval_report {
                for (k, &v) in &r.measurements.per_task_scores {
                    put(format!("task:{k}"), v);
                }
                for (k, &v) in &r.measurements.scalar_scores {
                    put(k.clone(), v);
                }
            }
            for (k, &v) in &p.metrics {
                put(k.clone(), v);
            }
            let (candidate_id, (score, cpu_us, status, _)) = (p.id.to_string(), cand_view(p));
            ParetoCandidateDto {
                candidate_id,
                island_id: p.island_id.index(),
                generation: p.generation,
                score,
                cpu_us,
                status,
                variation_op: p.variation_op.map(enum_label),
                is_frontier: false,
                frontier_keys: Vec::new(),
                values,
            }
        })
        .collect();
    for r in &entries {
        dim_set.extend(r.objective_values.keys().cloned());
    }

    let eligible_flags = compute_eligible_flags(cands);
    if source == "persisted" {
        reconcile_persisted_frontier(&mut entries, &mut cand_dtos, &eligible_flags);
    } else if !cands.is_empty() {
        compute_fallback_frontier(cands, &mut cand_dtos, &eligible_flags, &dim_set);
    }

    let objective_directions: BTreeMap<String, String> = dim_set
        .iter()
        .map(|d| {
            (
                d.clone(),
                if is_minimize_objective(d) {
                    "minimize".to_owned()
                } else {
                    "maximize".to_owned()
                },
            )
        })
        .collect();
    let frontier_count = cand_dtos.iter().filter(|c| c.is_frontier).count();
    ParetoDto {
        run_id: run_id.into(),
        source: source.into(),
        frontier_types: ft_set.into_iter().collect(),
        selected_type: selected_type.map(Into::into),
        dimensions: dim_set.into_iter().collect(),
        objective_directions,
        frontier_count,
        dominated_count: cand_dtos.len().saturating_sub(frontier_count),
        entries,
        candidates: cand_dtos,
    }
}

fn compute_eligible_flags(cands: &[Program]) -> Vec<bool> {
    let is_ok_status = |st: &str| !matches!(st, "failed" | "timed_out" | "error" | "rejected");
    let any_accepted_ok = cands.iter().any(|p| {
        let (_, _, status, accepted) = cand_view(p);
        accepted && is_ok_status(&status)
    });
    cands
        .iter()
        .map(|p| {
            let (_, _, status, accepted) = cand_view(p);
            if any_accepted_ok {
                accepted && is_ok_status(&status)
            } else {
                is_ok_status(&status)
            }
        })
        .collect()
}

/// Reconciles persisted objective rows against canonical minimize/maximize orientation using ONLY
/// eligible (accepted, non-failed) candidates so crash stubs can never evict valid frontier winners.
fn reconcile_persisted_frontier(
    entries: &mut Vec<ParetoEntryDto>,
    cand_dtos: &mut [ParetoCandidateDto],
    eligible_flags: &[bool],
) {
    let eligible_ids: BTreeSet<String> = cand_dtos
        .iter()
        .zip(eligible_flags)
        .filter(|&(_, &ok)| ok)
        .map(|(c, _)| c.candidate_id.clone())
        .collect();
    let mut best_oriented_by_dim: BTreeMap<String, f64> = BTreeMap::new();
    for (c, &ok) in cand_dtos.iter().zip(eligible_flags) {
        if !ok {
            continue;
        }
        for (dim, &val) in &c.values {
            let oriented = orient_objective_score(dim, val);
            best_oriented_by_dim
                .entry(dim.clone())
                .and_modify(|cur| *cur = cur.max(oriented))
                .or_insert(oriented);
        }
    }
    let cand_by_id: BTreeMap<&str, &ParetoCandidateDto> = cand_dtos
        .iter()
        .map(|c| (c.candidate_id.as_str(), c))
        .collect();
    let mut corrected_dims: BTreeSet<String> = BTreeSet::new();
    entries.retain(|r| {
        let explicit_obj_dim = r
            .frontier_key
            .strip_prefix("objective:")
            .or_else(|| r.frontier_key.strip_prefix("obj:"));
        let dim = explicit_obj_dim.unwrap_or(r.frontier_key.as_str());
        if !eligible_ids.is_empty() && !eligible_ids.contains(&r.candidate_id.to_string()) {
            if explicit_obj_dim.is_some() && best_oriented_by_dim.contains_key(dim) {
                corrected_dims.insert(dim.to_owned());
            }
            return false;
        }
        if is_minimize_objective(dim)
            && let Some(&best_oriented) = best_oriented_by_dim.get(dim)
        {
            let cand_raw = r.objective_values.get(dim).copied().or_else(|| {
                cand_by_id
                    .get(r.candidate_id.to_string().as_str())
                    .and_then(|c| c.values.get(dim).copied())
            });
            if let Some(raw) = cand_raw
                && orient_objective_score(dim, raw) + 1e-12 < best_oriented
            {
                corrected_dims.insert(dim.to_owned());
                return false;
            }
        }
        true
    });

    let mut keys_by = BTreeMap::<String, Vec<String>>::new();
    for r in entries.iter() {
        keys_by
            .entry(r.candidate_id.to_string())
            .or_default()
            .push(r.frontier_key.clone());
    }
    for dim in corrected_dims {
        if let Some(&best_oriented) = best_oriented_by_dim.get(&dim) {
            for (c, &ok) in cand_dtos.iter().zip(eligible_flags) {
                if !ok {
                    continue;
                }
                if let Some(&raw) = c.values.get(&dim)
                    && (orient_objective_score(&dim, raw) - best_oriented).abs() <= 1e-12
                {
                    keys_by
                        .entry(c.candidate_id.clone())
                        .or_default()
                        .push(format!("objective:{dim}"));
                }
            }
        }
    }
    for c in cand_dtos.iter_mut() {
        if let Some(mut ks) = keys_by.remove(&c.candidate_id) {
            ks.sort();
            ks.dedup();
            c.is_frontier = !ks.is_empty();
            c.frontier_keys = ks;
        }
    }
}

/// Computes a fallback non-dominated Pareto set when no persisted rows exist.
fn compute_fallback_frontier(
    cands: &[Program],
    cand_dtos: &mut [ParetoCandidateDto],
    eligible_flags: &[bool],
    dim_set: &BTreeSet<String>,
) {
    let mut fm = BTreeMap::<FrontierKey, BTreeSet<CandidateId>>::new();
    let mut agg = BTreeMap::new();
    let mut push_max = |k: String, pts: Vec<(CandidateId, f64)>| {
        if let Some(mx) = pts.iter().map(|(_, v)| *v).reduce(f64::max) {
            fm.insert(
                FrontierKey::Objective(k),
                pts.into_iter()
                    .filter(|(_, v)| (*v - mx).abs() <= 1e-12)
                    .map(|(id, _)| id)
                    .collect(),
            );
        }
    };
    let dims: Vec<String> = dim_set.iter().take(4).cloned().collect();
    for ((p, c), &ok) in cands.iter().zip(cand_dtos.iter()).zip(eligible_flags) {
        if ok && let Some(s) = c.score {
            agg.insert(p.id, s);
        }
    }
    if dims.len() >= 2 {
        for d in dims {
            push_max(
                d.clone(),
                cands
                    .iter()
                    .zip(cand_dtos.iter())
                    .zip(eligible_flags)
                    .filter_map(|((p, c), &ok)| {
                        ok.then(|| {
                            c.values
                                .get(&d)
                                .map(|&v| (p.id, orient_objective_score(&d, v)))
                        })
                        .flatten()
                    })
                    .collect(),
            );
        }
    } else {
        push_max(
            "score".into(),
            cands
                .iter()
                .zip(cand_dtos.iter())
                .zip(eligible_flags)
                .filter_map(|((p, c), &ok)| ok.then_some(c.score.map(|v| (p.id, v))).flatten())
                .collect(),
        );
        push_max(
            "neg_cpu".into(),
            cands
                .iter()
                .zip(cand_dtos.iter())
                .zip(eligible_flags)
                .filter_map(|((p, c), &ok)| ok.then_some(c.cpu_us.map(|v| (p.id, -v))).flatten())
                .collect(),
        );
    }
    let doms: BTreeSet<CandidateId> = find_dominator_programs(&fm, &agg).into_iter().collect();
    for (p, c) in cands.iter().zip(cand_dtos.iter_mut()) {
        if doms.contains(&p.id) {
            c.is_frontier = true;
            c.frontier_keys.push("pareto".into());
        }
    }
}
