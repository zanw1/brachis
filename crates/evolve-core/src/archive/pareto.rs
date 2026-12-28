//! GEPA 4-mode Pareto frontier archive (`Instance`, `Objective`, `Hybrid`, `Cartesian`)
//! with contiguous candidate arena, flat row-major score matrix, incremental per-bucket
//! tracking, cached pruned Pareto frequencies $f[\Phi]$, and crowding distance.
//!
//! Ported from `references/gepa/src/gepa/{core/state.py,gepa_utils.py}`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::archive::FastMap;
use crate::model::CandidateId;

const MAX_MATRIX_CELLS: usize = 1_048_576;

/// Frontier indexing mode matching GEPA `FrontierType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FrontierType { #[default] Instance, Objective, Hybrid, Cartesian }

/// Key identifying a single Pareto bucket.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FrontierKey { Instance(String), Objective(String), Cartesian(String, String) }

/// Exact GEPA `remove_dominated_programs`: single-pass greedy winning-set pruning.
pub fn remove_dominated_programs(
    front_map: &BTreeMap<FrontierKey, BTreeSet<CandidateId>>,
    agg_scores: &BTreeMap<CandidateId, f64>,
) -> BTreeMap<FrontierKey, BTreeSet<CandidateId>> {
    let buckets: Vec<&BTreeSet<CandidateId>> = front_map.values().collect();
    let dom = dominated_program_set(&buckets, agg_scores);
    front_map.iter().map(|(k, f)| (k.clone(), f.iter().copied().filter(|p| !dom.contains(p)).collect())).collect()
}

fn dominated_program_set(buckets: &[&BTreeSet<CandidateId>], agg_scores: &BTreeMap<CandidateId, f64>) -> BTreeSet<CandidateId> {
    let (mut pf, mut rem) = (BTreeMap::<CandidateId, Vec<usize>>::new(), Vec::with_capacity(buckets.len()));
    for (bi, front) in buckets.iter().enumerate() {
        rem.push(front.len());
        for &pid in *front { pf.entry(pid).or_default().push(bi); }
    }
    let mut progs: Vec<CandidateId> = pf.keys().copied().collect();
    progs.sort_by(|a, b| {
        agg_scores.get(a).copied().unwrap_or(1.0)
            .total_cmp(&agg_scores.get(b).copied().unwrap_or(1.0)).then_with(|| a.cmp(b))
    });
    let mut dom = BTreeSet::new();
    for y in progs {
        if pf[&y].iter().all(|&bi| rem[bi] > 1) { dom.insert(y); for &bi in &pf[&y] { rem[bi] -= 1; } }
    }
    dom
}

/// Computes Pareto-frequency counts $f[\Phi]$ after `remove_dominated_programs` pruning.
pub fn compute_pareto_frequencies(
    front_map: &BTreeMap<FrontierKey, BTreeSet<CandidateId>>,
    agg_scores: &BTreeMap<CandidateId, f64>,
) -> BTreeMap<CandidateId, usize> {
    let buckets: Vec<&BTreeSet<CandidateId>> = front_map.values().collect();
    let dom = dominated_program_set(&buckets, agg_scores);
    let mut freq = BTreeMap::new();
    for front in buckets { for &pid in front { if !dom.contains(&pid) { *freq.entry(pid).or_insert(0) += 1; } } }
    freq
}

/// Returns the deduplicated sorted list of non-redundant Pareto dominator IDs.
pub fn find_dominator_programs(
    front_map: &BTreeMap<FrontierKey, BTreeSet<CandidateId>>,
    agg_scores: &BTreeMap<CandidateId, f64>,
) -> Vec<CandidateId> { compute_pareto_frequencies(front_map, agg_scores).into_keys().collect() }

/// Computes NSGA-II / AdaEvolve crowding distances for maximization objective vectors.
pub fn compute_crowding_distances(front: &[(CandidateId, Vec<f64>)]) -> BTreeMap<CandidateId, f64> {
    let n = front.len();
    let mut dists: BTreeMap<CandidateId, f64> = front.iter().map(|(id, _)| (*id, 0.0)).collect();
    if n <= 2 { dists.values_mut().for_each(|d| *d = f64::INFINITY); return dists; }
    for obj in 0..front[0].1.len() {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| front[a].1[obj].total_cmp(&front[b].1[obj]));
        dists.insert(front[order[0]].0, f64::INFINITY);
        dists.insert(front[order[n - 1]].0, f64::INFINITY);
        let span = front[order[n - 1]].1[obj] - front[order[0]].1[obj];
        if span <= 0.0 || !span.is_finite() { continue; }
        for pos in 1..(n - 1) {
            if let Some(d) = dists.get_mut(&front[order[pos]].0) && d.is_finite() {
                *d += (front[order[pos + 1]].1[obj] - front[order[pos - 1]].1[obj]) / span;
            }
        }
    }
    dists
}

#[derive(Debug, Clone, Default)]
struct Scratch {
    buckets: Vec<Vec<u32>>, touched: Vec<u32>, seen: Vec<u8>,
    mandatory: Vec<u8>, dom: Vec<u8>, rem: Vec<u32>, ties: Vec<u32>,
}

/// Arena-backed GEPA Pareto archive maintaining cached pruned frequencies incrementally.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParetoArchive {
    pub frontier_type: FrontierType,
    candidates: Vec<CandidateId>, cand_scores: Vec<f64>,
    bucket_keys: Vec<FrontierKey>, bucket_best: Vec<f64>, bucket_front: Vec<Vec<u32>>,
    tied_bucket_count: usize, cached_freqs: BTreeMap<CandidateId, usize>,
    #[serde(skip)] cand_index: FastMap<CandidateId, u32>,
    #[serde(skip)] inst_index: FastMap<String, u32>,
    #[serde(skip)] obj_index: FastMap<String, u32>,
    #[serde(skip)] cart_index: FastMap<(u32, u32), u32>,
    #[serde(skip)] scores_matrix: Vec<f64>,
    #[serde(skip)] matrix_cols: usize,
    #[serde(skip)] cand_freqs: Vec<u32>,
    #[serde(skip)] scratch: Scratch,
}

impl ParetoArchive {
    /// Creates an empty Pareto archive configured with `frontier_type`.
    pub fn new(frontier_type: FrontierType) -> Self { Self { frontier_type, ..Self::default() } }

    fn ensure_indices(&mut self) {
        if self.cand_index.len() != self.candidates.len() {
            self.cand_index.clear();
            for (i, &id) in self.candidates.iter().enumerate() { self.cand_index.insert(id, i as u32); }
            self.cand_freqs.resize(self.candidates.len(), 0);
            for (&cid, &f) in &self.cached_freqs {
                if let Some(&ci) = self.cand_index.get(&cid) { self.cand_freqs[ci as usize] = f as u32; }
            }
        }
        let indexed = if self.frontier_type == FrontierType::Cartesian { self.cart_index.len() } else { self.inst_index.len() + self.obj_index.len() };
        if indexed < self.bucket_keys.len() {
            self.inst_index.clear(); self.obj_index.clear(); self.cart_index.clear();
            for (bi, key) in self.bucket_keys.iter().enumerate() {
                let b = bi as u32;
                match key {
                    FrontierKey::Instance(k) => { self.inst_index.insert(k.clone(), b); }
                    FrontierKey::Objective(k) => { self.obj_index.insert(k.clone(), b); }
                    FrontierKey::Cartesian(i, o) => {
                        let (ii, oi) = (intern_id(&mut self.inst_index, i), intern_id(&mut self.obj_index, o));
                        self.cart_index.insert((ii, oi), b);
                    }
                }
            }
        }
    }

    fn intern_candidate(&mut self, id: CandidateId, agg_score: f64) -> (u32, bool) {
        if let Some(&ci) = self.cand_index.get(&id) {
            let changed = agg_score.is_finite() && (self.cand_scores[ci as usize] - agg_score).abs() > 0.0;
            if agg_score.is_finite() { self.cand_scores[ci as usize] = agg_score; }
            return (ci, changed);
        }
        let ci = self.candidates.len() as u32;
        self.candidates.push(id);
        self.cand_scores.push(if agg_score.is_finite() { agg_score } else { 1.0 });
        self.cand_index.insert(id, ci);
        self.cand_freqs.push(0);
        self.grow_matrix(self.candidates.len(), self.bucket_keys.len());
        (ci, false)
    }

    fn grow_matrix(&mut self, rows: usize, cols: usize) {
        if rows == 0 || cols == 0 { return; }
        let need = if self.matrix_cols >= cols { self.matrix_cols } else { cols.next_power_of_two() };
        if rows.saturating_mul(need) > MAX_MATRIX_CELLS { self.scores_matrix.clear(); self.matrix_cols = 0; return; }
        if need > self.matrix_cols {
            let (oc, old_rows) = (self.matrix_cols, self.scores_matrix.len().checked_div(self.matrix_cols).unwrap_or(0));
            let mut next = vec![f64::NAN; rows * need];
            for r in 0..old_rows.min(rows) { next[r * need..r * need + oc].copy_from_slice(&self.scores_matrix[r * oc..r * oc + oc]); }
            self.scores_matrix = next; self.matrix_cols = need;
        } else if rows * self.matrix_cols > self.scores_matrix.len() {
            self.scores_matrix.resize(rows * self.matrix_cols, f64::NAN);
        }
    }

    fn push_bucket(&mut self, key: FrontierKey) -> usize {
        let b = self.bucket_keys.len();
        self.bucket_keys.push(key); self.bucket_best.push(f64::NEG_INFINITY); self.bucket_front.push(Vec::with_capacity(2));
        self.grow_matrix(self.candidates.len(), b + 1);
        b
    }

    fn bucket_for(&mut self, is_obj: bool, key: &str) -> usize {
        let map = if is_obj { &mut self.obj_index } else { &mut self.inst_index };
        if let Some(&b) = map.get(key) { return b as usize; }
        let fk = if is_obj { FrontierKey::Objective(key.to_owned()) } else { FrontierKey::Instance(key.to_owned()) };
        let b = self.push_bucket(fk);
        (if is_obj { &mut self.obj_index } else { &mut self.inst_index }).insert(key.to_owned(), b as u32);
        b
    }

    fn bucket_cart(&mut self, inst: &str, obj: &str) -> usize {
        let (ii, oi) = (intern_id(&mut self.inst_index, inst), intern_id(&mut self.obj_index, obj));
        if let Some(&b) = self.cart_index.get(&(ii, oi)) { return b as usize; }
        let b = self.push_bucket(FrontierKey::Cartesian(inst.to_owned(), obj.to_owned()));
        self.cart_index.insert((ii, oi), b as u32);
        b
    }

    fn update_bucket(&mut self, bi: usize, ci: u32, id: CandidateId, score: f64, dirty: &mut bool) -> bool {
        if !score.is_finite() { return false; }
        if self.matrix_cols > 0 && bi < self.matrix_cols {
            let pos = (ci as usize) * self.matrix_cols + bi;
            if pos < self.scores_matrix.len() { self.scores_matrix[pos] = score; }
        }
        let (prev, front) = (self.bucket_best[bi], &mut self.bucket_front[bi]);
        if score > prev {
            self.bucket_best[bi] = score;
            match front.len() {
                0 => {
                    front.push(ci);
                    if !*dirty && self.tied_bucket_count == 0 {
                        self.cand_freqs[ci as usize] += 1;
                        self.cached_freqs.insert(id, self.cand_freqs[ci as usize] as usize);
                    }
                }
                1 => {
                    let old = front[0];
                    if old == ci { return true; }
                    front[0] = ci;
                    if !*dirty && self.tied_bucket_count == 0 {
                        let oi = old as usize;
                        self.cand_freqs[oi] = self.cand_freqs[oi].saturating_sub(1);
                        if self.cand_freqs[oi] == 0 { self.cached_freqs.remove(&self.candidates[oi]); }
                        else { self.cached_freqs.insert(self.candidates[oi], self.cand_freqs[oi] as usize); }
                        self.cand_freqs[ci as usize] += 1;
                        self.cached_freqs.insert(id, self.cand_freqs[ci as usize] as usize);
                    }
                }
                _ => { self.tied_bucket_count = self.tied_bucket_count.saturating_sub(1); front.clear(); front.push(ci); *dirty = true; }
            }
            true
        } else if score == prev {
            if !front.contains(&ci) {
                if front.len() == 1 { self.tied_bucket_count += 1; }
                front.push(ci); *dirty = true;
            }
            true
        } else { false }
    }

    fn recompute_pruned_cache(&mut self) {
        let (n, sc) = (self.candidates.len(), &mut self.scratch);
        if sc.seen.len() < n {
            sc.seen.resize(n, 0); sc.mandatory.resize(n, 0); sc.dom.resize(n, 0);
            sc.buckets.resize_with(n, Vec::new); self.cand_freqs.resize(n, 0);
        }
        sc.rem.resize(self.bucket_front.len(), 0);
        for &c in &sc.touched {
            let ci = c as usize;
            sc.seen[ci] = 0; sc.mandatory[ci] = 0; sc.dom[ci] = 0;
            sc.buckets[ci].clear();
        }
        // Clear all candidate frequencies so entries evicted while `dirty` never keep stale counts.
        self.cand_freqs.fill(0);
        sc.touched.clear(); sc.ties.clear();
        for (bi, front) in self.bucket_front.iter().enumerate() {
            sc.rem[bi] = front.len() as u32;
            for &c in front {
                let ci = c as usize;
                if sc.seen[ci] == 0 { sc.seen[ci] = 1; sc.touched.push(c); }
                if front.len() == 1 { sc.mandatory[ci] = 1; }
                sc.buckets[ci].push(bi as u32);
            }
        }
        for &c in &sc.touched { if sc.mandatory[c as usize] == 0 { sc.ties.push(c); } }
        if sc.ties.len() > 1 {
            let (scores, cands) = (&self.cand_scores, &self.candidates);
            sc.ties.sort_unstable_by(|&a, &b| scores[a as usize].total_cmp(&scores[b as usize]).then_with(|| cands[a as usize].cmp(&cands[b as usize])));
        }
        for &y in &sc.ties {
            let yi = y as usize;
            if sc.buckets[yi].iter().all(|&bi| sc.rem[bi as usize] > 1) {
                sc.dom[yi] = 1;
                for &bi in &sc.buckets[yi] { sc.rem[bi as usize] -= 1; }
            }
        }
        self.cached_freqs.clear();
        for &c in &sc.touched {
            let ci = c as usize;
            if sc.dom[ci] == 0 && !sc.buckets[ci].is_empty() {
                let f = sc.buckets[ci].len();
                self.cand_freqs[ci] = f as u32;
                self.cached_freqs.insert(self.candidates[ci], f);
            }
        }
    }

    /// Updates all active frontier buckets for `id`; returns `true` if `id` entered or tied any bucket.
    pub fn update_candidate(
        &mut self, id: CandidateId, agg_score: f64,
        instance_scores: &BTreeMap<String, f64>, objective_scores: &BTreeMap<String, f64>,
        cartesian_scores: Option<&BTreeMap<(String, String), f64>>,
    ) -> bool {
        self.ensure_indices();
        let (ci, score_changed) = self.intern_candidate(id, agg_score);
        let (mut dirty, mut entered) = (score_changed && self.tied_bucket_count > 0, false);
        if matches!(self.frontier_type, FrontierType::Instance | FrontierType::Hybrid) {
            for (k, &s) in instance_scores { let b = self.bucket_for(false, k); entered |= self.update_bucket(b, ci, id, s, &mut dirty); }
        }
        if matches!(self.frontier_type, FrontierType::Objective | FrontierType::Hybrid) {
            for (k, &s) in objective_scores { let b = self.bucket_for(true, k); entered |= self.update_bucket(b, ci, id, s, &mut dirty); }
        }
        if self.frontier_type == FrontierType::Cartesian {
            if let Some(cart) = cartesian_scores {
                for ((i, o), &s) in cart { let b = self.bucket_cart(i, o); entered |= self.update_bucket(b, ci, id, s, &mut dirty); }
            } else {
                for (i, &is) in instance_scores {
                    for (o, &os) in objective_scores { let b = self.bucket_cart(i, o); entered |= self.update_bucket(b, ci, id, 0.5 * (is + os), &mut dirty); }
                }
            }
        }
        if dirty || (entered && self.tied_bucket_count > 0) { self.recompute_pruned_cache(); }
        entered
    }

    /// Reads a candidate's recorded score in the flat row-major matrix, if stored.
    pub fn bucket_score(&self, id: CandidateId, key: &FrontierKey) -> Option<f64> {
        if self.matrix_cols == 0 { return None; }
        let &ci = self.cand_index.get(&id)?;
        let bi = match key {
            FrontierKey::Instance(k) => *self.inst_index.get(k)?,
            FrontierKey::Objective(k) => *self.obj_index.get(k)?,
            FrontierKey::Cartesian(i, o) => *self.cart_index.get(&(*self.inst_index.get(i)?, *self.obj_index.get(o)?))?,
        } as usize;
        self.scores_matrix.get((ci as usize) * self.matrix_cols + bi).copied().filter(|v| v.is_finite())
    }

    /// Returns the combined frontier mapping for the configured `frontier_type`.
    pub fn frontier_mapping(&self) -> BTreeMap<FrontierKey, BTreeSet<CandidateId>> {
        self.bucket_keys.iter().zip(&self.bucket_front)
            .map(|(k, f)| (k.clone(), f.iter().map(|&c| self.candidates[c as usize]).collect())).collect()
    }

    /// Returns pruned dominator candidates in deterministic sorted order.
    #[inline] pub fn dominators(&self) -> Vec<CandidateId> { self.cached_freqs.keys().copied().collect() }

    /// Returns cached Pareto-frequency map $f[\Phi]$ after redundancy pruning.
    #[inline] pub fn frequencies(&self) -> BTreeMap<CandidateId, usize> { self.cached_freqs.clone() }
}

fn intern_id(map: &mut FastMap<String, u32>, key: &str) -> u32 {
    if let Some(&id) = map.get(key) { return id; }
    let id = map.len() as u32;
    map.insert(key.to_owned(), id);
    id
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_id(n: u128) -> CandidateId { CandidateId::from_uuid(uuid::Uuid::from_u128(n)) }

    #[test]
    fn removes_redundant_lower_scored_program() {
        let (a, b, c) = (mk_id(1), mk_id(2), mk_id(3));
        let fronts = BTreeMap::from([
            (FrontierKey::Instance("t1".into()), BTreeSet::from([a, b])),
            (FrontierKey::Instance("t2".into()), BTreeSet::from([b, c])),
        ]);
        let scores = BTreeMap::from([(a, 0.5), (b, 0.9), (c, 0.6)]);
        let pruned = remove_dominated_programs(&fronts, &scores);
        assert_eq!(pruned[&FrontierKey::Instance("t1".into())], BTreeSet::from([b]));
        assert_eq!(pruned[&FrontierKey::Instance("t2".into())], BTreeSet::from([b]));
        assert_eq!(compute_pareto_frequencies(&fronts, &scores).get(&b), Some(&2));
    }

    #[test]
    fn supports_all_four_frontier_types() {
        let (p1, p2) = (mk_id(1), mk_id(2));
        for mode in [FrontierType::Instance, FrontierType::Objective, FrontierType::Hybrid, FrontierType::Cartesian] {
            let mut arch = ParetoArchive::new(mode);
            arch.update_candidate(p1, 0.8, &BTreeMap::from([("ex1".into(), 1.0), ("ex2".into(), 0.2)]),
                &BTreeMap::from([("acc".into(), 0.9), ("spd".into(), 0.3)]),
                Some(&BTreeMap::from([(("ex1".into(), "acc".into()), 0.95)])));
            arch.update_candidate(p2, 0.7, &BTreeMap::from([("ex1".into(), 0.4), ("ex2".into(), 0.9)]),
                &BTreeMap::from([("acc".into(), 0.5), ("spd".into(), 0.95)]),
                Some(&BTreeMap::from([(("ex1".into(), "acc".into()), 0.50)])));
            assert!(!arch.frontier_mapping().is_empty());
            assert!(!arch.dominators().is_empty());
        }
    }
}
