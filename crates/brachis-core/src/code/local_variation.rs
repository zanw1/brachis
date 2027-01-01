//! Built-in deterministic candidate variation operators requiring zero LLM calls:
//! - [`gepa_three_way_merge`]: GEPA `proposer/merge.py`-style function/block 3-way structural merge.
//! - [`perturb_parameters`]: `EVOLVE-PARAM` and numeric constant literal rebinding for TPE trials.
//! - [`apply_aegraph_simplify`]: `aegraph` GVN/LICM/eqsat simplification spliced into full source.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::code::blocks::{
    EvolveBlock, enforce_evolve_blocks, has_evolve_blocks, parse_evolve_blocks,
};
use crate::code::merge::split_top_level_sections;
use crate::code::params::{parse_evolve_params, substitute_evolve_params};
use crate::eqsat::{AegraphLang, ElaborationConfig, elaborate_aegraph, lift_function_from_source};
use crate::error::{BrachisError, Result};

/// Conflict recorded when both branches modified the same logical function/block differently.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeConflict {
    pub unit_key: String,
    pub ancestor_snippet: String,
    pub branch_a_snippet: String,
    pub branch_b_snippet: String,
    pub chosen_branch: String,
}

/// Provenance entry identifying which branch supplied a merged logical block/function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeUnitProvenance {
    pub unit_key: String,
    pub source: String,
}

/// Structured output emitted by [`gepa_three_way_merge`] and [`gepa_three_way_merge_scored`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreeWayMergeOutput {
    pub merged_code: String,
    pub changed_from_a: bool,
    pub changed_from_b: bool,
    pub grafted_from_a: Vec<String>,
    pub grafted_from_b: Vec<String>,
    pub conflicts: Vec<MergeConflict>,
    pub provenance: Vec<MergeUnitProvenance>,
}

/// Multi-file deterministic 3-way structural merge output produced by [`gepa_three_way_merge_files`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreeWayMergeFilesOutput {
    pub merged_files: BTreeMap<String, String>,
    pub changed_files: Vec<String>,
    pub grafted_from_a: Vec<String>,
    pub grafted_from_b: Vec<String>,
    pub conflicts: Vec<MergeConflict>,
}

/// Candidate lineage record inspected by GEPA's [`select_gepa_merge_triplet`] (`filter_ancestors`).
#[derive(Debug, Clone)]
pub struct LineageCandidate<'a> {
    pub id: String,
    pub parent_id: Option<String>,
    pub secondary_parent_ids: Vec<String>,
    pub score: f64,
    pub code: &'a str,
    pub candidate_files: &'a BTreeMap<String, String>,
    pub language: &'a str,
    pub is_pareto: bool,
}

/// Best non-ancestor GEPA merge triplet `(parent_a, parent_b, ancestor)` selected by
/// [`select_gepa_merge_triplet`].
#[derive(Debug, Clone, PartialEq)]
pub struct RankedMergeTriplet {
    pub parent_a_idx: usize,
    pub parent_b_idx: usize,
    pub ancestor_idx: usize,
    pub disjoint_units: usize,
    pub conflict_count: usize,
    pub combined_score: f64,
    pub both_pareto: bool,
    pub is_true_common_ancestor: bool,
}

/// Performs per-file score-aware 3-way structural merge across multi-file candidates.
#[must_use]
pub fn gepa_three_way_merge_files(
    ancestor: &BTreeMap<String, String>,
    parent_a: &BTreeMap<String, String>,
    score_a: f64,
    parent_b: &BTreeMap<String, String>,
    score_b: f64,
    default_lang: &str,
) -> ThreeWayMergeFilesOutput {
    let mut all_paths: BTreeSet<&str> = BTreeSet::new();
    for k in ancestor
        .keys()
        .chain(parent_a.keys())
        .chain(parent_b.keys())
    {
        all_paths.insert(k.as_str());
    }
    let mut merged_files = BTreeMap::new();
    let mut changed_files = Vec::new();
    let mut grafted_from_a = Vec::new();
    let mut grafted_from_b = Vec::new();
    let mut conflicts = Vec::new();

    for path in all_paths {
        let anc_s = ancestor.get(path).map(String::as_str).unwrap_or("");
        let a_s = parent_a.get(path).map(String::as_str);
        let b_s = parent_b.get(path).map(String::as_str);
        let lang = lang_from_path(path, default_lang);
        match (a_s, b_s) {
            (Some(va), Some(vb)) => {
                let res = gepa_three_way_merge_scored(anc_s, va, score_a, vb, score_b, lang);
                if res.merged_code != va || res.merged_code != vb {
                    changed_files.push(path.to_owned());
                }
                for u in res.grafted_from_a {
                    grafted_from_a.push(format!("{path}::{u}"));
                }
                for u in res.grafted_from_b {
                    grafted_from_b.push(format!("{path}::{u}"));
                }
                for mut c in res.conflicts {
                    c.unit_key = format!("{path}::{}", c.unit_key);
                    conflicts.push(c);
                }
                merged_files.insert(path.to_owned(), res.merged_code);
            }
            (Some(va), None) => {
                if va != anc_s {
                    changed_files.push(path.to_owned());
                    grafted_from_a.push(format!("{path}::__file__"));
                    merged_files.insert(path.to_owned(), va.to_owned());
                }
            }
            (None, Some(vb)) => {
                if vb != anc_s {
                    changed_files.push(path.to_owned());
                    grafted_from_b.push(format!("{path}::__file__"));
                    merged_files.insert(path.to_owned(), vb.to_owned());
                }
            }
            (None, None) => {}
        }
    }
    ThreeWayMergeFilesOutput {
        merged_files,
        changed_files,
        grafted_from_a,
        grafted_from_b,
        conflicts,
    }
}

/// Selects the highest-value GEPA 3-way merge triplet using GEPA's `filter_ancestors` rule:
/// prefers non-ancestor Pareto pairs `(i, j)` sharing a strictly weaker common ancestor `a`
/// (`score(a) < min(score(i), score(j))`) whose diffs modify disjoint units without conflicts.
#[must_use]
pub fn select_gepa_merge_triplet(
    candidates: &[LineageCandidate<'_>],
) -> Option<RankedMergeTriplet> {
    let n = candidates.len();
    if n < 3 {
        return None;
    }
    let id_to_idx: BTreeMap<&str, usize> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| (c.id.as_str(), i))
        .collect();

    // Compute transitive ancestor distance maps `ancestors[i][anc] = min_depth`.
    let mut ancestors: Vec<BTreeMap<usize, usize>> = vec![BTreeMap::new(); n];
    for i in 0..n {
        let mut queue = std::collections::VecDeque::new();
        let mut visited = BTreeSet::new();
        visited.insert(i);
        let push_parent =
            |pid: &str,
             depth: usize,
             visited: &mut BTreeSet<usize>,
             queue: &mut std::collections::VecDeque<(usize, usize)>| {
                if let Some(&pidx) = id_to_idx.get(pid)
                    && visited.insert(pidx)
                {
                    queue.push_back((pidx, depth));
                }
            };
        if let Some(ref pid) = candidates[i].parent_id {
            push_parent(pid, 1, &mut visited, &mut queue);
        }
        for sp in &candidates[i].secondary_parent_ids {
            push_parent(sp, 1, &mut visited, &mut queue);
        }
        while let Some((cur, d)) = queue.pop_front() {
            ancestors[i].entry(cur).or_insert(d);
            if let Some(ref pid) = candidates[cur].parent_id {
                push_parent(pid, d + 1, &mut visited, &mut queue);
            }
            for sp in &candidates[cur].secondary_parent_ids {
                push_parent(sp, d + 1, &mut visited, &mut queue);
            }
        }
    }

    type TripletRankKey = (bool, bool, bool, bool, usize, i64, usize);
    let mut best: Option<(TripletRankKey, RankedMergeTriplet)> = None;
    for i in 0..n {
        for j in (i + 1)..n {
            // GEPA `filter_ancestors`: never merge a candidate with its own ancestor/descendant.
            if ancestors[i].contains_key(&j) || ancestors[j].contains_key(&i) {
                continue;
            }
            if candidates[i].code == candidates[j].code
                && candidates[i].candidate_files == candidates[j].candidate_files
            {
                continue;
            }
            let (pa, pb) = if candidates[j].score > candidates[i].score {
                (j, i)
            } else {
                (i, j)
            };
            let min_pair_score = candidates[pa].score.min(candidates[pb].score);

            // Common ancestors strictly weaker than both parents (closest first).
            let mut common: Vec<(usize, usize, bool)> = ancestors[pa]
                .iter()
                .filter_map(|(&anc_idx, &da)| {
                    let db = ancestors[pb].get(&anc_idx)?;
                    (anc_idx != pa
                        && anc_idx != pb
                        && candidates[anc_idx].score + 1e-12 < min_pair_score)
                        .then_some((anc_idx, da + db, true))
                })
                .collect();
            if common.is_empty() {
                // Fallback when lineage links are incomplete: strictly weaker non-pair seed.
                for (anc_idx, cand) in candidates.iter().enumerate() {
                    if anc_idx != pa
                        && anc_idx != pb
                        && cand.score + 1e-12 < min_pair_score
                        && cand.parent_id.is_none()
                    {
                        common.push((anc_idx, usize::MAX / 2, false));
                    }
                }
            }
            common.sort_by_key(|&(_, dist, is_true)| (!is_true, dist));

            for (anc_idx, lca_dist, is_true_lca) in common.into_iter().take(4) {
                let (graft_a, graft_b, conflict_cnt, changed_both) = evaluate_triplet_disjointness(
                    &candidates[anc_idx],
                    &candidates[pa],
                    &candidates[pb],
                );
                if !changed_both || graft_a == 0 || graft_b == 0 {
                    continue;
                }
                let disjoint_units = graft_a + graft_b;
                let both_pareto = candidates[pa].is_pareto && candidates[pb].is_pareto;
                let any_pareto = candidates[pa].is_pareto || candidates[pb].is_pareto;
                let combined_score = candidates[pa].score + candidates[pb].score;
                let rank_key = (
                    conflict_cnt == 0,
                    is_true_lca,
                    both_pareto,
                    any_pareto,
                    disjoint_units,
                    (combined_score * 1_000.0).round() as i64,
                    usize::MAX.saturating_sub(lca_dist),
                );
                let triplet = RankedMergeTriplet {
                    parent_a_idx: pa,
                    parent_b_idx: pb,
                    ancestor_idx: anc_idx,
                    disjoint_units,
                    conflict_count: conflict_cnt,
                    combined_score,
                    both_pareto,
                    is_true_common_ancestor: is_true_lca,
                };
                if best.as_ref().is_none_or(|(bk, _)| rank_key > *bk) {
                    best = Some((rank_key, triplet));
                }
            }
        }
    }
    best.map(|(_, t)| t)
}

fn evaluate_triplet_disjointness(
    anc: &LineageCandidate<'_>,
    pa: &LineageCandidate<'_>,
    pb: &LineageCandidate<'_>,
) -> (usize, usize, usize, bool) {
    if !pa.candidate_files.is_empty() && !pb.candidate_files.is_empty() {
        let out = gepa_three_way_merge_files(
            anc.candidate_files,
            pa.candidate_files,
            pa.score,
            pb.candidate_files,
            pb.score,
            pa.language,
        );
        let changed_both =
            out.merged_files != *pa.candidate_files && out.merged_files != *pb.candidate_files;
        (
            out.grafted_from_a.len(),
            out.grafted_from_b.len(),
            out.conflicts.len(),
            changed_both,
        )
    } else {
        let out = gepa_three_way_merge_scored(
            anc.code,
            pa.code,
            pa.score,
            pb.code,
            pb.score,
            pa.language,
        );
        (
            out.grafted_from_a.len(),
            out.grafted_from_b.len(),
            out.conflicts.len(),
            out.changed_from_a && out.changed_from_b,
        )
    }
}

fn lang_from_path<'a>(path: &str, default_lang: &'a str) -> &'a str {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".py") {
        "python"
    } else if lower.ends_with(".rs") {
        "rust"
    } else if lower.ends_with(".go") {
        "go"
    } else if lower.ends_with(".cu") || lower.ends_with(".cuh") {
        "cuda"
    } else if lower.ends_with(".cpp") || lower.ends_with(".cc") || lower.ends_with(".cxx") {
        "cpp"
    } else if lower.ends_with(".c") || lower.ends_with(".h") {
        "c"
    } else {
        default_lang
    }
}

/// Multi-file output produced by [`perturb_parameters_files`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiFilePerturbOutput {
    pub patched_files: BTreeMap<String, String>,
    pub rebound_annotated: Vec<String>,
    pub rebound_constants: Vec<String>,
    pub unmatched_keys: Vec<String>,
}

/// Applies [`perturb_parameters`] independently per file without concatenating multi-file
/// projects, returning only modified files (or the single input file when `keep_unchanged_single`).
pub fn perturb_parameters_files(
    files: &BTreeMap<String, String>,
    overrides: &BTreeMap<String, Value>,
    keep_unchanged_single: bool,
) -> Result<MultiFilePerturbOutput> {
    let mut patched_files = BTreeMap::new();
    let mut rebound_annotated = Vec::new();
    let mut rebound_constants = Vec::new();
    let mut matched_keys = BTreeSet::new();
    for (rel, content) in files {
        let res = perturb_parameters(content, overrides)?;
        for k in &res.rebound_annotated {
            matched_keys.insert(k.clone());
            rebound_annotated.push(format!("{rel}:{k}"));
        }
        for k in &res.rebound_constants {
            matched_keys.insert(k.clone());
            rebound_constants.push(format!("{rel}:{k}"));
        }
        if res.source != *content || (keep_unchanged_single && files.len() == 1) {
            patched_files.insert(rel.clone(), res.source);
        }
    }
    let unmatched_keys = overrides
        .keys()
        .filter(|k| !matched_keys.contains(*k))
        .cloned()
        .collect();
    Ok(MultiFilePerturbOutput {
        patched_files,
        rebound_annotated,
        rebound_constants,
        unmatched_keys,
    })
}

/// Multi-file output produced by [`apply_aegraph_simplify_files`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiFileAegraphOutput {
    pub simplified_files: BTreeMap<String, String>,
    pub total_cost_delta: f64,
    pub notes: Vec<String>,
}

/// Applies [`apply_aegraph_simplify`] across each eligible file in `files`.
#[must_use]
pub fn apply_aegraph_simplify_files(
    files: &BTreeMap<String, String>,
    default_lang: &str,
    explicit_fn: Option<&str>,
) -> MultiFileAegraphOutput {
    let mut simplified_files = BTreeMap::new();
    let mut total_cost_delta = 0.0_f64;
    let mut notes = Vec::new();
    for (rel, content) in files {
        let lang = lang_from_path(rel, default_lang);
        let ae_lang = if lang == "rust" {
            AegraphLang::Rust
        } else {
            AegraphLang::Python
        };
        let fn_names: Vec<String> = match explicit_fn {
            Some(name) => vec![name.to_owned()],
            None => crate::eqsat::detect_multilang_function_names(content, ae_lang)
                .into_iter()
                .take(4)
                .collect(),
        };
        let mut cur = content.clone();
        let mut file_changed = false;
        for fname in fn_names {
            let res = apply_aegraph_simplify(&cur, &fname, lang);
            notes.push(format!("{rel}:{fname}: {}", res.note));
            if res.simplified {
                cur = res.source;
                total_cost_delta += res.estimated_cost_delta;
                file_changed = true;
            }
        }
        if file_changed {
            simplified_files.insert(rel.clone(), cur);
        }
    }
    MultiFileAegraphOutput {
        simplified_files,
        total_cost_delta,
        notes,
    }
}

/// Validates containment inside `worktree_root` and writes `files` into the branch worktree,
/// returning the written absolute paths.
pub fn stage_variation_files_into_worktree(
    worktree_root: &std::path::Path,
    files: &BTreeMap<String, String>,
) -> Result<Vec<String>> {
    let wt_canon = std::fs::canonicalize(worktree_root)
        .map_err(|e| BrachisError::io_path(worktree_root, e))?;
    let mut staged_paths = Vec::with_capacity(files.len());
    for (rel, content) in files {
        let rel_path = std::path::Path::new(rel);
        if rel.trim().is_empty()
            || rel.contains('\0')
            || rel_path.is_absolute()
            || rel_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(BrachisError::Validation(format!(
                "unsafe relative path {rel:?} rejected for write_to_branch"
            )));
        }
        let dest = wt_canon.join(rel_path);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            let parent_canon =
                std::fs::canonicalize(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            if !parent_canon.starts_with(&wt_canon) {
                return Err(BrachisError::Validation(format!(
                    "write_to_branch path {rel:?} escapes branch worktree"
                )));
            }
        }
        std::fs::write(&dest, content).map_err(|e| BrachisError::io_path(&dest, e))?;
        staged_paths.push(dest.to_string_lossy().into_owned());
    }
    Ok(staged_paths)
}

/// Structured non-async variation result assembled for `SupernetActionKind::VaryCandidate`.
#[derive(Debug, Clone)]
pub struct VaryCandidateOutcome {
    pub ok: bool,
    pub summary: String,
    pub files: BTreeMap<String, String>,
    pub extra: Value,
}

/// Runs `"perturb_params"` or `"aegraph_simplify"` over resolved candidate `base_files`.
pub fn run_local_variation_mode(
    mode: &str,
    payload: &Value,
    base_files: &BTreeMap<String, String>,
    default_lang: &str,
) -> Result<VaryCandidateOutcome> {
    match mode {
        "perturb_params" => {
            let overrides: BTreeMap<String, Value> = payload
                .get("params")
                .or_else(|| payload.get("overrides"))
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    BrachisError::Validation(
                        "vary_candidate(perturb_params) requires payload.params object".to_owned(),
                    )
                })?
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let out = perturb_parameters_files(base_files, &overrides, false)?;
            let rebound_cnt = out.rebound_annotated.len() + out.rebound_constants.len();
            let ok = !out.patched_files.is_empty();
            let summary = format!(
                "vary_candidate(perturb_params): patched {} file(s), {rebound_cnt} rebound",
                out.patched_files.len()
            );
            let extra = serde_json::json!({
                "rebound_annotated": out.rebound_annotated,
                "rebound_constants": out.rebound_constants,
                "unmatched_keys": out.unmatched_keys,
            });
            Ok(VaryCandidateOutcome {
                ok,
                summary,
                files: out.patched_files,
                extra,
            })
        }
        "aegraph_simplify" => {
            let explicit_fn = payload
                .get("function_name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let out = apply_aegraph_simplify_files(base_files, default_lang, explicit_fn);
            let ok = !out.simplified_files.is_empty();
            let summary = format!(
                "vary_candidate(aegraph_simplify): simplified {} file(s), delta={:+.2}",
                out.simplified_files.len(),
                out.total_cost_delta
            );
            let extra = serde_json::json!({
                "estimated_cost_delta": out.total_cost_delta,
                "notes": out.notes,
            });
            Ok(VaryCandidateOutcome {
                ok,
                summary,
                files: out.simplified_files,
                extra,
            })
        }
        other => Err(BrachisError::Validation(format!(
            "unsupported vary_candidate mode {other:?}; expected gepa_merge, perturb_params, or aegraph_simplify"
        ))),
    }
}

/// Assembles the structured JSON receipt detail for `SupernetActionKind::VaryCandidate`.
#[must_use]
pub fn build_vary_candidate_detail(
    mode: &str,
    lineage: (Option<String>, Option<String>, Option<String>),
    files_to_stage: &BTreeMap<String, String>,
    conflicts: &[String],
    write_to_branch: Option<usize>,
    staged_paths: &[String],
    extra: &Value,
) -> Value {
    let (parent_a_id, parent_b_id, ancestor_id) = lineage;
    let changed_files: Vec<String> = files_to_stage.keys().cloned().collect();
    let single_source = (files_to_stage.len() == 1)
        .then(|| files_to_stage.values().next().cloned())
        .flatten();
    let mut detail = serde_json::json!({
        "mode": mode,
        "parent_a_id": parent_a_id,
        "parent_b_id": parent_b_id,
        "ancestor_id": ancestor_id,
        "changed_files": changed_files,
        "conflicts": conflicts,
        "candidate_files": files_to_stage,
        "source": single_source,
        "write_to_branch": write_to_branch,
        "staged_paths": staged_paths,
    });
    if let (Some(dst), Some(src)) = (detail.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    detail
}

/// Output emitted by [`perturb_parameters`] after rebinding annotated and constant parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterPerturbOutput {
    pub source: String,
    pub rebound_annotated: Vec<String>,
    pub rebound_constants: Vec<String>,
    pub unmatched_keys: Vec<String>,
}

/// Output emitted by [`apply_aegraph_simplify`] after splicing profitable `aegraph` rewrites.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AegraphSimplifyOutput {
    pub simplified: bool,
    pub source: String,
    pub function_name: String,
    pub estimated_cost_delta: f64,
    pub gvn_eliminated: usize,
    pub licm_hoisted: usize,
    pub rematerialized_count: usize,
    pub load_fast_check_preinits: usize,
    pub note: String,
}

/// Performs deterministic function/block-level 3-way structural merge modeled on GEPA
/// `proposer/merge.py`.
///
/// Grafts non-conflicting modified `EVOLVE-BLOCK`s, top-level functions/items, and newly added
/// helpers from `parent_a` and `parent_b` onto `ancestor`. When both branches modify the same
/// logical unit differently, resolves deterministically to `parent_a` (pass the higher-scoring
/// parent first) so `merged_code` remains runnable while reporting every conflict in
/// [`ThreeWayMergeOutput::conflicts`].
#[must_use]
pub fn gepa_three_way_merge(
    ancestor: &str,
    parent_a: &str,
    parent_b: &str,
    lang: &str,
) -> ThreeWayMergeOutput {
    if has_evolve_blocks(ancestor)
        && let Some(block_out) = merge_evolve_block_units(ancestor, parent_a, parent_b, lang)
    {
        return block_out;
    }
    merge_structural_units(ancestor, parent_a, parent_b, lang)
}

/// Score-aware wrapper around [`gepa_three_way_merge`] that places the higher-scoring parent as
/// `parent_a` so conflicting units deterministically favor the stronger branch.
#[must_use]
pub fn gepa_three_way_merge_scored(
    ancestor: &str,
    parent_a: &str,
    score_a: f64,
    parent_b: &str,
    score_b: f64,
    lang: &str,
) -> ThreeWayMergeOutput {
    if score_b > score_a {
        let mut out = gepa_three_way_merge(ancestor, parent_b, parent_a, lang);
        std::mem::swap(&mut out.changed_from_a, &mut out.changed_from_b);
        std::mem::swap(&mut out.grafted_from_a, &mut out.grafted_from_b);
        let flip_branch = |s: &mut String| match s.as_str() {
            "parent_a" => *s = "parent_b".to_owned(),
            "parent_b" => *s = "parent_a".to_owned(),
            "deleted_by_parent_a" => *s = "deleted_by_parent_b".to_owned(),
            "deleted_by_parent_b" => *s = "deleted_by_parent_a".to_owned(),
            _ => {}
        };
        for c in &mut out.conflicts {
            std::mem::swap(&mut c.branch_a_snippet, &mut c.branch_b_snippet);
            flip_branch(&mut c.chosen_branch);
        }
        for p in &mut out.provenance {
            flip_branch(&mut p.source);
        }
        out
    } else {
        gepa_three_way_merge(ancestor, parent_a, parent_b, lang)
    }
}

fn snippet_preview(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= 160 {
        trimmed.to_owned()
    } else {
        let end = trimmed
            .char_indices()
            .nth(146)
            .map_or(trimmed.len(), |(i, _)| i);
        format!("{}...[truncated]", &trimmed[..end])
    }
}

fn merge_evolve_block_units(
    ancestor: &str,
    parent_a: &str,
    parent_b: &str,
    lang: &str,
) -> Option<ThreeWayMergeOutput> {
    let (anc_b, a_b, b_b): (Vec<EvolveBlock>, Vec<EvolveBlock>, Vec<EvolveBlock>) = (
        parse_evolve_blocks(ancestor),
        parse_evolve_blocks(parent_a),
        parse_evolve_blocks(parent_b),
    );
    if anc_b.is_empty() || a_b.len() != anc_b.len() || b_b.len() != anc_b.len() {
        return None;
    }

    let mut grafted_from_a = Vec::new();
    let mut grafted_from_b = Vec::new();
    let mut conflicts = Vec::new();
    let mut provenance = Vec::with_capacity(anc_b.len());
    let mut merged_blocks = Vec::with_capacity(anc_b.len());

    for idx in 0..anc_b.len() {
        let key = format!("block_{idx}");
        let anc_c = anc_b[idx].content.as_str();
        let a_c = a_b[idx].content.as_str();
        let b_c = b_b[idx].content.as_str();
        if a_c == anc_c && b_c == anc_c {
            merged_blocks.push(anc_c.to_owned());
            provenance.push(MergeUnitProvenance {
                unit_key: key,
                source: "ancestor".to_owned(),
            });
        } else if a_c == anc_c && b_c != anc_c {
            merged_blocks.push(b_c.to_owned());
            grafted_from_b.push(key.clone());
            provenance.push(MergeUnitProvenance {
                unit_key: key,
                source: "parent_b".to_owned(),
            });
        } else if a_c != anc_c && b_c == anc_c {
            merged_blocks.push(a_c.to_owned());
            grafted_from_a.push(key.clone());
            provenance.push(MergeUnitProvenance {
                unit_key: key,
                source: "parent_a".to_owned(),
            });
        } else if a_c == b_c {
            merged_blocks.push(a_c.to_owned());
            provenance.push(MergeUnitProvenance {
                unit_key: key,
                source: "both_identical".to_owned(),
            });
        } else {
            // Try recursive function-level 3-way merge inside multi-function evolve blocks.
            let inner = merge_structural_units(anc_c, a_c, b_c, lang);
            if inner.conflicts.is_empty() && inner.changed_from_a && inner.changed_from_b {
                merged_blocks.push(inner.merged_code);
                grafted_from_a.extend(inner.grafted_from_a);
                grafted_from_b.extend(inner.grafted_from_b);
                provenance.push(MergeUnitProvenance {
                    unit_key: key,
                    source: "merged_inner".to_owned(),
                });
            } else {
                merged_blocks.push(a_c.to_owned());
                grafted_from_a.push(key.clone());
                conflicts.push(MergeConflict {
                    unit_key: key.clone(),
                    ancestor_snippet: snippet_preview(anc_c),
                    branch_a_snippet: snippet_preview(a_c),
                    branch_b_snippet: snippet_preview(b_c),
                    chosen_branch: "parent_a".to_owned(),
                });
                provenance.push(MergeUnitProvenance {
                    unit_key: key,
                    source: "parent_a".to_owned(),
                });
            }
        }
    }

    let mut draft = ancestor.to_owned();
    for (idx, blk) in anc_b.iter().enumerate().rev() {
        let mut body = merged_blocks[idx].clone();
        if !body.ends_with('\n') {
            body.push('\n');
        }
        draft.replace_range(blk.content_start_byte..blk.content_end_byte, &body);
    }
    let merged_code = enforce_evolve_blocks(ancestor, &draft).unwrap_or(draft);
    let changed_from_a = merged_code != parent_a;
    let changed_from_b = merged_code != parent_b;
    Some(ThreeWayMergeOutput {
        merged_code,
        changed_from_a,
        changed_from_b,
        grafted_from_a,
        grafted_from_b,
        conflicts,
        provenance,
    })
}

fn split_units_for_lang(code: &str, lang: &str) -> Vec<(String, String)> {
    let norm = lang.trim().to_ascii_lowercase();
    if matches!(
        norm.as_str(),
        "c" | "cpp" | "c++" | "cxx" | "cc" | "cuda" | "cu" | "go" | "golang"
    ) {
        split_brace_top_level_units(code, norm == "go" || norm == "golang")
    } else {
        split_top_level_sections(code)
    }
}

fn split_brace_top_level_units(code: &str, is_go: bool) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut seen_keys: BTreeMap<String, usize> = BTreeMap::new();
    let mut unique_key = |base: String| -> String {
        let count = seen_keys.entry(base.clone()).or_insert(0);
        *count += 1;
        if *count == 1 {
            base
        } else {
            format!("{base}#{}", *count)
        }
    };

    let mut cur_name: Option<String> = None;
    let mut cur_buf = String::new();
    let mut brace_depth: i32 = 0;

    for line in code.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if brace_depth == 0
            && !trimmed.is_empty()
            && !trimmed.starts_with("//")
            && !trimmed.starts_with("/*")
            && let Some(item_key) = parse_brace_lang_unit_key(trimmed, is_go)
        {
            if !cur_buf.is_empty() {
                let name = cur_name
                    .take()
                    .unwrap_or_else(|| unique_key("__header__".to_owned()));
                sections.push((name, std::mem::take(&mut cur_buf)));
            }
            cur_name = Some(unique_key(item_key));
        }
        if cur_name.is_none() {
            cur_name = Some(unique_key("__header__".to_owned()));
        }
        cur_buf.push_str(line);
        for b in trimmed.bytes() {
            match b {
                b'{' => brace_depth += 1,
                b'}' => brace_depth = (brace_depth - 1).max(0),
                _ => {}
            }
        }
    }
    if !cur_buf.is_empty() {
        let name = cur_name.unwrap_or_else(|| unique_key("__header__".to_owned()));
        sections.push((name, cur_buf));
    }
    sections
}

fn parse_brace_lang_unit_key(trimmed: &str, is_go: bool) -> Option<String> {
    if is_go {
        if let Some(rest) = trimmed.strip_prefix("func ") {
            let after_recv = if let Some(r) = rest.trim_start().strip_prefix('(') {
                r.find(')').map_or(rest, |i| &r[i + 1..])
            } else {
                rest
            };
            let name: String = after_recv
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            return (!name.is_empty()).then(|| format!("go_func:{name}"));
        }
        if let Some(rest) = trimmed.strip_prefix("type ") {
            let name: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            return (!name.is_empty()).then(|| format!("go_type:{name}"));
        }
        return None;
    }
    // C / C++ / CUDA top-level function or struct/class definition.
    if trimmed.starts_with('#') || trimmed.starts_with("using ") || trimmed.starts_with("typedef ")
    {
        return None;
    }
    if let Some(paren) = trimmed.find('(')
        && (trimmed.contains('{') || trimmed.trim_end().ends_with(')'))
        && !trimmed.ends_with(';')
    {
        let head = trimmed[..paren].trim_end();
        let name = head
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .rfind(|tok| !tok.is_empty())?;
        if !matches!(name, "if" | "for" | "while" | "switch" | "catch") {
            return Some(format!("c_fn:{name}"));
        }
    }
    for kw in ["struct ", "class "] {
        if let Some(rest) = trimmed.strip_prefix(kw) {
            let name: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return Some(format!("c_type:{name}"));
            }
        }
    }
    None
}

fn strip_trailing_blanks(s: &str) -> (Vec<&str>, usize) {
    let mut lines: Vec<&str> = s.lines().collect();
    let mut blanks = 0usize;
    while lines.last().is_some_and(|l| l.trim().is_empty()) {
        lines.pop();
        blanks += 1;
    }
    (lines, blanks)
}

fn try_merge_headers_additive(anc: &str, a: &str, b: &str) -> Option<String> {
    let (anc_lines, anc_blanks) = strip_trailing_blanks(anc);
    let (a_lines, a_blanks) = strip_trailing_blanks(a);
    let (b_lines, b_blanks) = strip_trailing_blanks(b);
    // Require both headers to keep all ancestor lines in order and only add distinct lines.
    if !a_lines.starts_with(&anc_lines) || !b_lines.starts_with(&anc_lines) {
        return None;
    }
    let a_extra = &a_lines[anc_lines.len()..];
    let b_extra = &b_lines[anc_lines.len()..];
    let is_import_or_const = |line: &&str| {
        let t = line.trim();
        t.is_empty()
            || t.starts_with("import ")
            || t.starts_with("from ")
            || t.starts_with("use ")
            || t.starts_with("#include")
            || t.starts_with("#define")
            || t.starts_with("const ")
            || t.starts_with('#')
            || t.starts_with("//")
    };
    if !a_extra.iter().all(is_import_or_const) || !b_extra.iter().all(is_import_or_const) {
        return None;
    }
    let mut out_lines: Vec<&str> = anc_lines;
    let mut seen: BTreeSet<&str> = out_lines.iter().copied().collect();
    for &line in a_extra.iter().chain(b_extra.iter()) {
        if line.trim().is_empty() || seen.insert(line) {
            out_lines.push(line);
        }
    }
    let trailing_blanks = anc_blanks.max(a_blanks).max(b_blanks);
    out_lines.extend(std::iter::repeat_n("", trailing_blanks));
    let mut out = out_lines.join("\n");
    if anc.ends_with('\n') || a.ends_with('\n') || b.ends_with('\n') {
        out.push('\n');
    }
    Some(out)
}

fn merge_structural_units(
    ancestor: &str,
    parent_a: &str,
    parent_b: &str,
    lang: &str,
) -> ThreeWayMergeOutput {
    let sec_anc = split_units_for_lang(ancestor, lang);
    let sec_a = split_units_for_lang(parent_a, lang);
    let sec_b = split_units_for_lang(parent_b, lang);

    let map_anc: BTreeMap<String, String> = sec_anc.iter().cloned().collect();
    let map_a: BTreeMap<String, String> = sec_a.iter().cloned().collect();
    let map_b: BTreeMap<String, String> = sec_b.iter().cloned().collect();

    // Build deterministic unit order: header first (if present), then primary parent A
    // (preserving helper-before-caller declaration order), then remaining ancestor and B units.
    let mut order: Vec<String> = Vec::new();
    let mut seen = BTreeSet::new();
    if (map_anc.contains_key("__header__")
        || map_a.contains_key("__header__")
        || map_b.contains_key("__header__"))
        && seen.insert("__header__".to_owned())
    {
        order.push("__header__".to_owned());
    }
    for (k, _) in sec_a.iter().chain(sec_anc.iter()).chain(sec_b.iter()) {
        if seen.insert(k.clone()) {
            order.push(k.clone());
        }
    }

    let mut grafted_from_a = Vec::new();
    let mut grafted_from_b = Vec::new();
    let mut conflicts = Vec::new();
    let mut provenance = Vec::new();
    let mut merged_units: Vec<(String, String)> = Vec::new();

    for key in order {
        let anc_v = map_anc.get(&key).map(String::as_str);
        let a_v = map_a.get(&key).map(String::as_str);
        let b_v = map_b.get(&key).map(String::as_str);

        match (anc_v, a_v, b_v) {
            (Some(av), Some(va), Some(vb)) => {
                if va == av && vb == av {
                    merged_units.push((key.clone(), av.to_owned()));
                    provenance.push(MergeUnitProvenance {
                        unit_key: key,
                        source: "ancestor".to_owned(),
                    });
                } else if va == av && vb != av {
                    merged_units.push((key.clone(), vb.to_owned()));
                    grafted_from_b.push(key.clone());
                    provenance.push(MergeUnitProvenance {
                        unit_key: key,
                        source: "parent_b".to_owned(),
                    });
                } else if va != av && vb == av {
                    merged_units.push((key.clone(), va.to_owned()));
                    grafted_from_a.push(key.clone());
                    provenance.push(MergeUnitProvenance {
                        unit_key: key,
                        source: "parent_a".to_owned(),
                    });
                } else if va == vb {
                    merged_units.push((key.clone(), va.to_owned()));
                    provenance.push(MergeUnitProvenance {
                        unit_key: key,
                        source: "both_identical".to_owned(),
                    });
                } else if key == "__header__"
                    && let Some(combined_hdr) = try_merge_headers_additive(av, va, vb)
                {
                    merged_units.push((key.clone(), combined_hdr));
                    grafted_from_a.push(key.clone());
                    grafted_from_b.push(key.clone());
                    provenance.push(MergeUnitProvenance {
                        unit_key: key,
                        source: "header_union".to_owned(),
                    });
                } else {
                    merged_units.push((key.clone(), va.to_owned()));
                    grafted_from_a.push(key.clone());
                    conflicts.push(MergeConflict {
                        unit_key: key.clone(),
                        ancestor_snippet: snippet_preview(av),
                        branch_a_snippet: snippet_preview(va),
                        branch_b_snippet: snippet_preview(vb),
                        chosen_branch: "parent_a".to_owned(),
                    });
                    provenance.push(MergeUnitProvenance {
                        unit_key: key,
                        source: "parent_a".to_owned(),
                    });
                }
            }
            // Newly added in A only.
            (None, Some(va), None) => {
                merged_units.push((key.clone(), va.to_owned()));
                grafted_from_a.push(key.clone());
                provenance.push(MergeUnitProvenance {
                    unit_key: key,
                    source: "parent_a".to_owned(),
                });
            }
            // Newly added in B only.
            (None, None, Some(vb)) => {
                merged_units.push((key.clone(), vb.to_owned()));
                grafted_from_b.push(key.clone());
                provenance.push(MergeUnitProvenance {
                    unit_key: key,
                    source: "parent_b".to_owned(),
                });
            }
            // Newly added in both A and B.
            (None, Some(va), Some(vb)) => {
                if va == vb {
                    merged_units.push((key.clone(), va.to_owned()));
                    provenance.push(MergeUnitProvenance {
                        unit_key: key,
                        source: "both_identical".to_owned(),
                    });
                } else {
                    merged_units.push((key.clone(), va.to_owned()));
                    grafted_from_a.push(key.clone());
                    conflicts.push(MergeConflict {
                        unit_key: key.clone(),
                        ancestor_snippet: String::new(),
                        branch_a_snippet: snippet_preview(va),
                        branch_b_snippet: snippet_preview(vb),
                        chosen_branch: "parent_a".to_owned(),
                    });
                    provenance.push(MergeUnitProvenance {
                        unit_key: key,
                        source: "parent_a".to_owned(),
                    });
                }
            }
            // Deleted in A, unchanged in B -> adopt deletion.
            (Some(av), None, Some(vb)) if vb == av => {
                grafted_from_a.push(key.clone());
                provenance.push(MergeUnitProvenance {
                    unit_key: key,
                    source: "deleted_by_parent_a".to_owned(),
                });
            }
            // Deleted in B, unchanged in A -> adopt deletion.
            (Some(av), Some(va), None) if va == av => {
                grafted_from_b.push(key.clone());
                provenance.push(MergeUnitProvenance {
                    unit_key: key,
                    source: "deleted_by_parent_b".to_owned(),
                });
            }
            // Deleted in one side, modified in the other -> keep modified side & flag conflict.
            (Some(av), None, Some(vb)) => {
                merged_units.push((key.clone(), vb.to_owned()));
                grafted_from_b.push(key.clone());
                conflicts.push(MergeConflict {
                    unit_key: key.clone(),
                    ancestor_snippet: snippet_preview(av),
                    branch_a_snippet: String::new(),
                    branch_b_snippet: snippet_preview(vb),
                    chosen_branch: "parent_b".to_owned(),
                });
                provenance.push(MergeUnitProvenance {
                    unit_key: key,
                    source: "parent_b".to_owned(),
                });
            }
            (Some(av), Some(va), None) => {
                merged_units.push((key.clone(), va.to_owned()));
                grafted_from_a.push(key.clone());
                conflicts.push(MergeConflict {
                    unit_key: key.clone(),
                    ancestor_snippet: snippet_preview(av),
                    branch_a_snippet: snippet_preview(va),
                    branch_b_snippet: String::new(),
                    chosen_branch: "parent_a".to_owned(),
                });
                provenance.push(MergeUnitProvenance {
                    unit_key: key,
                    source: "parent_a".to_owned(),
                });
            }
            (Some(_), None, None) | (None, None, None) => {}
        }
    }

    let mut merged_code = String::new();
    for (_, body) in merged_units {
        if !merged_code.is_empty() && !merged_code.ends_with('\n') && !body.is_empty() {
            merged_code.push('\n');
        }
        merged_code.push_str(&body);
    }
    let changed_from_a = merged_code != parent_a;
    let changed_from_b = merged_code != parent_b;
    ThreeWayMergeOutput {
        merged_code,
        changed_from_a,
        changed_from_b,
        grafted_from_a,
        grafted_from_b,
        conflicts,
        provenance,
    }
}

/// Rebinds `EVOLVE-PARAM(...)` annotations and unannotated numeric/string constant assignments
/// in `source` using `overrides` for TPE parameter perturbation trials.
pub fn perturb_parameters(
    source: &str,
    overrides: &BTreeMap<String, Value>,
) -> Result<ParameterPerturbOutput> {
    if overrides.is_empty() {
        return Ok(ParameterPerturbOutput {
            source: source.to_owned(),
            rebound_annotated: Vec::new(),
            rebound_constants: Vec::new(),
            unmatched_keys: Vec::new(),
        });
    }

    let mut working = source.to_owned();
    let mut rebound_annotated = Vec::new();
    let mut remaining = overrides.clone();

    // 1. Substitute any `EVOLVE-PARAM` / `BRACHIS-PARAM` annotated bindings with full validation.
    let schema = parse_evolve_params(source)?;
    if !schema.bindings.is_empty() {
        let mut annotated_subset = BTreeMap::new();
        for binding in &schema.bindings {
            if let Some(val) = remaining.remove(&binding.name) {
                annotated_subset.insert(binding.name.clone(), val);
            }
        }
        if !annotated_subset.is_empty() {
            working = substitute_evolve_params(&working, &annotated_subset)?;
            rebound_annotated.extend(annotated_subset.into_keys());
        }
    }

    // 2. Rebind plain numeric/boolean/string constants matching remaining override keys.
    let mut rebound_constants = Vec::new();
    if !remaining.is_empty() {
        let mut matched_keys = BTreeSet::new();
        let mut out_lines = Vec::new();
        for raw_line in working.split_inclusive('\n') {
            let (line_body, line_ending) = if let Some(stripped) = raw_line.strip_suffix("\r\n") {
                (stripped, "\r\n")
            } else if let Some(stripped) = raw_line.strip_suffix('\n') {
                (stripped, "\n")
            } else {
                (raw_line, "")
            };
            if let Some((new_line, matched_key)) = try_rebind_constant_line(line_body, &remaining)?
            {
                matched_keys.insert(matched_key);
                out_lines.push(format!("{new_line}{line_ending}"));
            } else {
                out_lines.push(raw_line.to_owned());
            }
        }
        if !matched_keys.is_empty() {
            working = out_lines.concat();
            rebound_constants.extend(matched_keys.iter().cloned());
            for k in matched_keys {
                remaining.remove(&k);
            }
        }
    }

    let unmatched_keys: Vec<String> = remaining.into_keys().collect();
    Ok(ParameterPerturbOutput {
        source: working,
        rebound_annotated,
        rebound_constants,
        unmatched_keys,
    })
}

fn format_override_literal(val: &Value, orig_literal: &str) -> Result<String> {
    match val {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.to_string())
            } else if let Some(u) = n.as_u64() {
                Ok(u.to_string())
            } else if let Some(f) = n.as_f64().filter(|v| v.is_finite()) {
                if orig_literal.contains(['e', 'E']) {
                    Ok(format!("{f:.8e}"))
                } else {
                    let s = format!("{f:.10}");
                    let trimmed = s.trim_end_matches('0');
                    Ok(if trimmed.ends_with('.') {
                        format!("{trimmed}0")
                    } else {
                        trimmed.to_owned()
                    })
                }
            } else {
                Err(BrachisError::Validation(
                    "non-finite numeric parameter override".to_owned(),
                ))
            }
        }
        Value::Bool(b) => {
            if orig_literal == "True" || orig_literal == "False" {
                Ok(if *b { "True" } else { "False" }.to_owned())
            } else {
                Ok(b.to_string())
            }
        }
        Value::String(s) => {
            let quote = if orig_literal.starts_with('\'') {
                '\''
            } else {
                '"'
            };
            Ok(format!("{quote}{s}{quote}"))
        }
        _ => Err(BrachisError::Validation(
            "unsupported non-scalar parameter override".to_owned(),
        )),
    }
}

fn is_scalar_literal(lit: &str) -> bool {
    let t = lit.trim();
    if t.is_empty() {
        return false;
    }
    if matches!(t, "true" | "false" | "True" | "False") {
        return true;
    }
    if (t.starts_with('"') && t.ends_with('"') && t.len() >= 2)
        || (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2)
    {
        return true;
    }
    let cleaned = t.replace('_', "");
    let numeric_body = cleaned
        .trim_end_matches(['u', 'i', 'f', 'U', 'L', 'l', 'F'])
        .trim_end_matches(|c: char| {
            c.is_ascii_digit()
                && (cleaned.contains("u64")
                    || cleaned.contains("i64")
                    || cleaned.contains("f64")
                    || cleaned.contains("usize")
                    || cleaned.contains("isize")
                    || cleaned.contains("u32")
                    || cleaned.contains("i32")
                    || cleaned.contains("f32"))
        });
    if cleaned.parse::<i64>().is_ok() || cleaned.parse::<f64>().is_ok() {
        return true;
    }
    if let Some(hex) = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
    {
        return !hex.is_empty() && hex.chars().all(|c| c.is_ascii_hexdigit());
    }
    !numeric_body.is_empty() && numeric_body.parse::<f64>().is_ok()
}

fn extract_assignment_target_name(lhs: &str) -> Option<&str> {
    let trimmed = lhs.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Strip type annotation (e.g. `const X: usize` or `X: int`).
    let before_colon = trimmed.split(':').next().unwrap_or(trimmed).trim();
    // Take the final identifier token (handles `const X`, `let mut X`, `constexpr int X`, `X`).
    let ident = before_colon.split_whitespace().last()?;
    let mut chars = ident.chars();
    let first = chars.next()?;
    if (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        Some(ident)
    } else {
        None
    }
}

fn split_inline_comment(line: &str) -> (&str, &str) {
    let bytes = line.as_bytes();
    let (mut quote, mut esc) = (None::<u8>, false);
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'#' && !line[..i].trim().is_empty()
            || (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/')
        {
            return (&line[..i], &line[i..]);
        }
        i += 1;
    }
    (line, "")
}

fn try_rebind_constant_line(
    line: &str,
    overrides: &BTreeMap<String, Value>,
) -> Result<Option<(String, String)>> {
    let trimmed = line.trim_start();
    if trimmed.is_empty()
        || trimmed.starts_with('#') && !trimmed.starts_with("#define ")
        || trimmed.starts_with("//")
        || trimmed.starts_with("/*")
    {
        return Ok(None);
    }

    // Handle C/C++/CUDA `#define NAME LITERAL`.
    if let Some(after_def) = trimmed.strip_prefix("#define ") {
        let (code_part, comment_part) = split_inline_comment(after_def);
        let mut parts = code_part.split_whitespace();
        if let (Some(name), Some(lit)) = (parts.next(), parts.next())
            && parts.next().is_none()
            && is_scalar_literal(lit)
            && let Some(val) = overrides.get(name)
        {
            let formatted = format_override_literal(val, lit)?;
            let lead_ws = &line[..line.len() - trimmed.len()];
            let suffix = if comment_part.is_empty() {
                String::new()
            } else {
                format!(" {comment_part}")
            };
            return Ok(Some((
                format!("{lead_ws}#define {name} {formatted}{suffix}"),
                name.to_owned(),
            )));
        }
        return Ok(None);
    }

    let (code_part, comment_part) = split_inline_comment(line);
    let eq_idx = code_part.find('=').filter(|&idx| {
        let prev = idx.checked_sub(1).and_then(|p| code_part.as_bytes().get(p));
        let next = code_part.as_bytes().get(idx + 1);
        !matches!(
            prev,
            Some(b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/')
        ) && next != Some(&b'=')
    });
    let Some(eq_idx) = eq_idx else {
        return Ok(None);
    };
    let lhs = &code_part[..eq_idx];
    let Some(name) = extract_assignment_target_name(lhs) else {
        return Ok(None);
    };
    let Some(val) = overrides.get(name) else {
        return Ok(None);
    };
    let rhs_raw = &code_part[eq_idx + 1..];
    let lead_ws_len = rhs_raw.len() - rhs_raw.trim_start().len();
    let rhs_trimmed = rhs_raw[lead_ws_len..].trim_end();
    let trailing_ws = &rhs_raw[lead_ws_len + rhs_trimmed.len()..];
    let (lit, semi) = if let Some(stripped) = rhs_trimmed.strip_suffix(';') {
        (stripped.trim_end(), ";")
    } else {
        (rhs_trimmed, "")
    };
    if !is_scalar_literal(lit) {
        return Ok(None);
    }
    let formatted = format_override_literal(val, lit)?;
    let rebuilt = format!(
        "{lhs}={}{}{semi}{trailing_ws}{comment_part}",
        &rhs_raw[..lead_ws_len],
        formatted
    );
    Ok(Some((rebuilt, name.to_owned())))
}

fn find_function_line_span(
    source: &str,
    func_name: &str,
    lang: AegraphLang,
) -> Option<(usize, usize)> {
    let lines: Vec<&str> = source.lines().collect();
    let is_py = lang == AegraphLang::Python;
    let py_sig = format!("def {func_name}(");
    let rs_sig = format!("fn {func_name}");
    let start = lines.iter().position(|l| {
        let t = l.trim_start();
        if is_py {
            t.starts_with(&py_sig) || t.starts_with(&format!("async {py_sig}"))
        } else {
            t.find(&rs_sig).is_some_and(|p| {
                matches!(t.as_bytes().get(p + rs_sig.len()), Some(b'(' | b'<' | b' '))
            })
        }
    })?;
    if is_py {
        let f_ind = lines[start].len() - lines[start].trim_start().len();
        let mut h_end = start;
        let mut depth = 0i32;
        while h_end < lines.len() {
            for b in lines[h_end].bytes() {
                if b == b'(' {
                    depth += 1;
                } else if b == b')' {
                    depth -= 1;
                }
            }
            if depth <= 0 && lines[h_end].trim_end().ends_with(':') {
                break;
            }
            h_end += 1;
        }
        let end = (h_end + 1..lines.len())
            .find(|&i| {
                !lines[i].trim().is_empty()
                    && (lines[i].len() - lines[i].trim_start().len()) <= f_ind
            })
            .unwrap_or(lines.len());
        Some((start, end))
    } else {
        let h_end = (start..lines.len()).find(|&i| lines[i].contains('{'))?;
        let mut depth = 0i32;
        let mut end = h_end;
        while end < lines.len() {
            for b in lines[end].bytes() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            end += 1;
            if depth <= 0 {
                break;
            }
        }
        Some((start, end))
    }
}

/// Applies `crate::eqsat::aegraph` simplification to `func_name` inside `source` and splices
/// the elaborated function back into the full file when profitable (`estimated_cost_delta > 0.0`).
#[must_use]
pub fn apply_aegraph_simplify(source: &str, func_name: &str, lang: &str) -> AegraphSimplifyOutput {
    let ae_lang = match lang.trim().to_ascii_lowercase().as_str() {
        "python" | "py" => AegraphLang::Python,
        "rust" | "rs" => AegraphLang::Rust,
        other => {
            return AegraphSimplifyOutput {
                simplified: false,
                source: source.to_owned(),
                function_name: func_name.to_owned(),
                estimated_cost_delta: 0.0,
                gvn_eliminated: 0,
                licm_hoisted: 0,
                rematerialized_count: 0,
                load_fast_check_preinits: 0,
                note: format!("aegraph simplification skipped: unsupported language '{other}'"),
            };
        }
    };

    let func = match lift_function_from_source(source, func_name, ae_lang) {
        Ok(f) => f,
        Err(err) => {
            return AegraphSimplifyOutput {
                simplified: false,
                source: source.to_owned(),
                function_name: func_name.to_owned(),
                estimated_cost_delta: 0.0,
                gvn_eliminated: 0,
                licm_hoisted: 0,
                rematerialized_count: 0,
                load_fast_check_preinits: 0,
                note: format!("aegraph lift failed: {err}"),
            };
        }
    };
    let report = elaborate_aegraph(&func, &ElaborationConfig::default());
    let Some((start_line, end_line)) = find_function_line_span(source, func_name, ae_lang) else {
        return AegraphSimplifyOutput {
            simplified: false,
            source: source.to_owned(),
            function_name: func_name.to_owned(),
            estimated_cost_delta: report.estimated_cost_delta,
            gvn_eliminated: report.gvn_eliminated,
            licm_hoisted: report.licm_hoisted,
            rematerialized_count: report.rematerialized_count,
            load_fast_check_preinits: report.load_fast_check_preinits,
            note: format!("could not locate line span for `{func_name}`"),
        };
    };

    let orig_lines: Vec<&str> = source.lines().collect();
    let orig_slice = orig_lines[start_line..end_line].join("\n");
    let changed = report.optimized_source.trim() != orig_slice.trim();
    let profitable = report.estimated_cost_delta > 0.0 && changed;

    if !profitable {
        return AegraphSimplifyOutput {
            simplified: false,
            source: source.to_owned(),
            function_name: func_name.to_owned(),
            estimated_cost_delta: report.estimated_cost_delta,
            gvn_eliminated: report.gvn_eliminated,
            licm_hoisted: report.licm_hoisted,
            rematerialized_count: report.rematerialized_count,
            load_fast_check_preinits: report.load_fast_check_preinits,
            note: if changed {
                format!(
                    "aegraph rewrite not profitable (cost_delta={:.2})",
                    report.estimated_cost_delta
                )
            } else {
                "no profitable aegraph simplifications found".to_owned()
            },
        };
    }

    let mut rebuilt_lines: Vec<String> = orig_lines[..start_line]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    rebuilt_lines.extend(report.optimized_source.lines().map(str::to_owned));
    rebuilt_lines.extend(orig_lines[end_line..].iter().map(|s| (*s).to_owned()));
    let mut out_source = rebuilt_lines.join("\n");
    if source.ends_with('\n') && !out_source.ends_with('\n') {
        out_source.push('\n');
    }

    AegraphSimplifyOutput {
        simplified: true,
        source: out_source,
        function_name: func_name.to_owned(),
        estimated_cost_delta: report.estimated_cost_delta,
        gvn_eliminated: report.gvn_eliminated,
        licm_hoisted: report.licm_hoisted,
        rematerialized_count: report.rematerialized_count,
        load_fast_check_preinits: report.load_fast_check_preinits,
        note: format!(
            "aegraph simplified `{func_name}` (delta=+{:.1}, gvn={}, licm={}, remat={}, preinits={})",
            report.estimated_cost_delta,
            report.gvn_eliminated,
            report.licm_hoisted,
            report.rematerialized_count,
            report.load_fast_check_preinits
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gepa_three_way_merge_grafts_disjoint_functions_and_reports_conflicts() {
        let anc = "def alpha(x):\n    return x + 1\n\ndef beta(y):\n    return y + 2\n";
        let pa = "def alpha(x):\n    return x * 2\n\ndef beta(y):\n    return y + 2\n";
        let pb = "def alpha(x):\n    return x + 1\n\ndef beta(y):\n    return y * 3\n";
        let merged = gepa_three_way_merge(anc, pa, pb, "python");
        assert!(merged.conflicts.is_empty());
        assert!(merged.changed_from_a && merged.changed_from_b);
        assert!(merged.merged_code.contains("return x * 2"));
        assert!(merged.merged_code.contains("return y * 3"));
        assert_eq!(merged.grafted_from_a, vec!["py_def:alpha"]);
        assert_eq!(merged.grafted_from_b, vec!["py_def:beta"]);

        // Conflict when both branches modify `alpha`.
        let pb_conf = "def alpha(x):\n    return x * 9\n\ndef beta(y):\n    return y * 3\n";
        let conf = gepa_three_way_merge(anc, pa, pb_conf, "python");
        assert_eq!(conf.conflicts.len(), 1);
        assert_eq!(conf.conflicts[0].unit_key, "py_def:alpha");
        assert_eq!(conf.conflicts[0].chosen_branch, "parent_a");
        assert!(conf.merged_code.contains("return x * 2"));
        assert!(conf.merged_code.contains("return y * 3"));
    }

    #[test]
    fn perturb_parameters_rebinds_annotated_and_plain_constants() {
        let src = "\
LR = 0.01  # EVOLVE-PARAM(lr, low=0.0001, high=0.5, type=float)
BEAM_WIDTH = 8
MAX_STEPS = 100
";
        let overrides = BTreeMap::from([
            ("lr".to_owned(), serde_json::json!(0.05)),
            ("BEAM_WIDTH".to_owned(), serde_json::json!(24)),
            ("MISSING".to_owned(), serde_json::json!(7)),
        ]);
        let res = perturb_parameters(src, &overrides).expect("perturb");
        assert!(res.source.contains("LR = 0.05"));
        assert!(res.source.contains("BEAM_WIDTH = 24"));
        assert!(res.source.contains("MAX_STEPS = 100"));
        assert_eq!(res.rebound_annotated, vec!["lr"]);
        assert_eq!(res.rebound_constants, vec!["BEAM_WIDTH"]);
        assert_eq!(res.unmatched_keys, vec!["MISSING"]);
    }

    #[test]
    fn apply_aegraph_simplify_hoists_invariant_in_python_function() {
        let src = "\
def helper(k):
    return k + 1

def compute(items, scale):
    total = 0
    for x in items:
        factor = scale * 4 + 1
        total += x * factor
    return total
";
        let out = apply_aegraph_simplify(src, "compute", "python");
        assert!(out.simplified, "expected simplification: {out:?}");
        assert!(out.licm_hoisted > 0);
        assert!(out.source.contains("def helper(k):"));
        let hoist_pos = out
            .source
            .find("factor = ")
            .expect("hoisted factor assignment");
        let loop_pos = out.source.find("for x in items:").expect("loop header");
        assert!(
            hoist_pos < loop_pos,
            "factor must be hoisted before loop header: {}",
            out.source
        );
    }
}
