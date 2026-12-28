//! GEPA Algorithms 3–4 deterministic zero-LLM 3-way lineage merge.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::code::blocks::{EvolveBlock, enforce_evolve_blocks, parse_evolve_blocks};
use crate::error::Result;
use crate::model::CandidateId;

/// Candidate represented as named modules plus lineage and aggregate score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModularCandidate { pub id: CandidateId, pub modules: BTreeMap<String, String>, pub parent_ids: Vec<CandidateId>, pub score: f64 }

/// Canonical `(id1, id2, ancestor)` triplet with `id1 <= id2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MergeTriplet { pub id1: CandidateId, pub id2: CandidateId, pub ancestor: CandidateId }
impl MergeTriplet {
    pub fn new(a: CandidateId, b: CandidateId, ancestor: CandidateId) -> Self {
        let (id1, id2) = if a <= b { (a, b) } else { (b, a) }; Self { id1, id2, ancestor }
    }
}

/// Result of a deterministic 3-way module merge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeResult { pub modules: BTreeMap<String, String>, pub triplet: MergeTriplet, pub provenance: Vec<(String, CandidateId)> }

/// Tracks tried triplets and module-choice signatures so merges are never retried.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MergeTracker { pub tried_triplets: BTreeSet<MergeTriplet>, pub tried_descriptions: BTreeSet<(CandidateId, CandidateId, Vec<CandidateId>)> }
impl MergeTracker {
    pub fn mark_triplet(&mut self, t: MergeTriplet) { self.tried_triplets.insert(t); }
    pub fn has_triplet(&self, t: &MergeTriplet) -> bool { self.tried_triplets.contains(t) }
    pub fn mark_description(&mut self, id1: CandidateId, id2: CandidateId, choices: Vec<CandidateId>) { self.tried_descriptions.insert((id1, id2, choices)); }
    pub fn has_description(&self, id1: CandidateId, id2: CandidateId, choices: &[CandidateId]) -> bool { self.tried_descriptions.contains(&(id1, id2, choices.to_vec())) }
}

/// GEPA's `Desirable(a, i, j)`: true iff at least one module changed in exactly one descendant.
pub fn has_desirable_predictors(
    ancestor: &BTreeMap<String, String>,
    cand1: &BTreeMap<String, String>,
    cand2: &BTreeMap<String, String>,
) -> bool {
    ancestor.iter().any(|(k, av)| {
        matches!((cand1.get(k), cand2.get(k)), (Some(v1), Some(v2)) if (av == v1 || av == v2) && v1 != v2)
    })
}

fn collect_ancestors(start: CandidateId, by_id: &HashMap<CandidateId, &ModularCandidate>) -> BTreeSet<CandidateId> {
    let mut visited = BTreeSet::new();
    let Some(node) = by_id.get(&start) else { return visited };
    let mut stack: Vec<CandidateId> = node.parent_ids.iter().rev().copied().collect();
    while let Some(pid) = stack.pop() {
        if visited.insert(pid) && let Some(p) = by_id.get(&pid) {
            stack.extend(p.parent_ids.iter().rev().copied());
        }
    }
    visited
}

/// Finds all valid untried common ancestors for `(id1, id2)` matching GEPA `filter_ancestors`.
pub fn find_common_ancestors(
    id1: CandidateId,
    id2: CandidateId,
    candidates: &[ModularCandidate],
    tracker: &MergeTracker,
) -> Vec<CandidateId> {
    if id1 == id2 { return Vec::new(); }
    let (a, b) = if id1 <= id2 { (id1, id2) } else { (id2, id1) };
    let by_id: HashMap<CandidateId, &ModularCandidate> = candidates.iter().map(|c| (c.id, c)).collect();
    let (Some(ca), Some(cb)) = (by_id.get(&a), by_id.get(&b)) else { return Vec::new(); };
    let (anc_a, anc_b) = (collect_ancestors(a, &by_id), collect_ancestors(b, &by_id));
    if anc_a.contains(&b) || anc_b.contains(&a) { return Vec::new(); }
    anc_a.intersection(&anc_b).copied().filter(|&anc_id| {
        !tracker.has_triplet(&MergeTriplet::new(a, b, anc_id))
            && by_id.get(&anc_id).is_some_and(|anc| {
                anc.score <= ca.score && anc.score <= cb.score
                    && has_desirable_predictors(&anc.modules, &ca.modules, &cb.modules)
            })
    }).collect()
}

/// Performs deterministic GEPA 3-way module merge for `(id1, id2, ancestor)`.
pub fn merge_three_way_modules(
    id1: CandidateId,
    id2: CandidateId,
    ancestor: CandidateId,
    candidates: &[ModularCandidate],
    tracker: &mut MergeTracker,
    seed: u64,
) -> Option<MergeResult> {
    let triplet = MergeTriplet::new(id1, id2, ancestor);
    if triplet.id1 == triplet.id2 || tracker.has_triplet(&triplet) { return None; }
    let by_id: HashMap<CandidateId, &ModularCandidate> = candidates.iter().map(|c| (c.id, c)).collect();
    let (c1, c2, anc) = (by_id.get(&triplet.id1)?, by_id.get(&triplet.id2)?, by_id.get(&triplet.ancestor)?);
    if anc.score > c1.score || anc.score > c2.score
        || c1.modules.len() != anc.modules.len() || c2.modules.len() != anc.modules.len()
        || !anc.modules.keys().all(|k| c1.modules.contains_key(k) && c2.modules.contains_key(k))
    {
        return None;
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (mut merged, mut provenance, mut desc_ids) = (BTreeMap::new(), Vec::with_capacity(anc.modules.len()), Vec::with_capacity(anc.modules.len()));
    for (name, av) in &anc.modules {
        let (v1, v2) = (&c1.modules[name], &c2.modules[name]);
        let chosen = if (av == v1 || av == v2) && v1 != v2 {
            if av == v1 { c2.id } else { c1.id }
        } else if av != v1 && av != v2 && v1 != v2 {
            if c1.score > c2.score { c1.id } else if c2.score > c1.score || !rng.random_bool(0.5) { c2.id } else { c1.id }
        } else {
            c1.id
        };
        merged.insert(name.clone(), (if chosen == c1.id { v1 } else { v2 }).clone());
        provenance.push((name.clone(), chosen));
        desc_ids.push(chosen);
    }

    if tracker.has_description(triplet.id1, triplet.id2, &desc_ids) { return None; }
    tracker.mark_triplet(triplet);
    tracker.mark_description(triplet.id1, triplet.id2, desc_ids);
    (!candidates.iter().any(|c| c.modules == merged)).then_some(MergeResult { modules: merged, triplet, provenance })
}

/// Merges two descendants' `EVOLVE-BLOCK`s against a common ancestor template, preserving immutable regions.
pub fn merge_evolve_blocks(
    ancestor_code: &str,
    code1: &str,
    score1: f64,
    code2: &str,
    score2: f64,
    seed: u64,
) -> Result<Option<String>> {
    let (anc_b, b1, b2) = (parse_evolve_blocks(ancestor_code), parse_evolve_blocks(code1), parse_evolve_blocks(code2));
    if anc_b.is_empty() || b1.len() != anc_b.len() || b2.len() != anc_b.len() { return Ok(None); }
    let (id_anc, id1, id2) = (
        CandidateId::from_uuid(uuid::Uuid::from_u128(1)),
        CandidateId::from_uuid(uuid::Uuid::from_u128(2)),
        CandidateId::from_uuid(uuid::Uuid::from_u128(3)),
    );
    let to_map = |bs: &[EvolveBlock]| bs.iter().enumerate().map(|(i, b)| (format!("block_{i}"), b.content.clone())).collect();
    let cands = vec![
        ModularCandidate { id: id_anc, modules: to_map(&anc_b), parent_ids: vec![], score: score1.min(score2) },
        ModularCandidate { id: id1, modules: to_map(&b1), parent_ids: vec![id_anc], score: score1 },
        ModularCandidate { id: id2, modules: to_map(&b2), parent_ids: vec![id_anc], score: score2 },
    ];
    let mut tracker = MergeTracker::default();
    let Some(res) = merge_three_way_modules(id1, id2, id_anc, &cands, &mut tracker, seed) else { return Ok(None); };
    let mut draft = ancestor_code.to_owned();
    for (idx, blk) in anc_b.iter().enumerate().rev() {
        draft.replace_range(blk.content_start_byte..blk.content_end_byte, &format!("{}\n", res.modules[&format!("block_{idx}")]));
    }
    Ok(Some(enforce_evolve_blocks(ancestor_code, &draft)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_id(n: u128) -> CandidateId { CandidateId::from_uuid(uuid::Uuid::from_u128(n)) }

    #[test]
    fn merges_orthogonal_and_conflicting_modules_deterministically() {
        let (anc, c1, c2) = (mk_id(1), mk_id(2), mk_id(3));
        let candidates = vec![
            ModularCandidate { id: anc, modules: BTreeMap::from([("a".into(), "A0".into()), ("b".into(), "B0".into()), ("c".into(), "C0".into())]), parent_ids: vec![], score: 0.5 },
            ModularCandidate { id: c1, modules: BTreeMap::from([("a".into(), "A1".into()), ("b".into(), "B0".into()), ("c".into(), "C1".into())]), parent_ids: vec![anc], score: 0.7 },
            ModularCandidate { id: c2, modules: BTreeMap::from([("a".into(), "A0".into()), ("b".into(), "B2".into()), ("c".into(), "C2".into())]), parent_ids: vec![anc], score: 0.9 },
        ];
        let mut tracker = MergeTracker::default();
        assert_eq!(find_common_ancestors(c1, c2, &candidates, &tracker), vec![anc]);
        let merged = merge_three_way_modules(c1, c2, anc, &candidates, &mut tracker, 7).expect("novel merge");
        assert_eq!((merged.modules["a"].as_str(), merged.modules["b"].as_str(), merged.modules["c"].as_str()), ("A1", "B2", "C2"));
        assert!(find_common_ancestors(c1, c2, &candidates, &tracker).is_empty());
        assert!(merge_three_way_modules(c1, c2, anc, &candidates, &mut tracker, 7).is_none());
    }

    #[test]
    fn merges_evolve_blocks_preserving_immutable_regions() {
        let anc = "HEAD = 0\n# EVOLVE-BLOCK-START\na = 0\n# EVOLVE-BLOCK-END\nMID = 0\n# EVOLVE-BLOCK-START\nb = 0\n# EVOLVE-BLOCK-END\nTAIL = 0\n";
        let merged = merge_evolve_blocks(anc, &anc.replace("a = 0", "a = 1"), 1.0, &anc.replace("b = 0", "b = 2"), 2.0, 42).unwrap().expect("should merge");
        assert!(merged.contains("a = 1") && merged.contains("b = 2") && merged.contains("MID = 0"));
    }
}
