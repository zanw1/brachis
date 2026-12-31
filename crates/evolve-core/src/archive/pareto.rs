//! GEPA 4-mode Pareto frontier archive (`Instance`, `Objective`, `Hybrid`, `Cartesian`)
//! with contiguous candidate arena, flat row-major score matrix, incremental per-bucket
//! tracking, cached pruned Pareto frequencies $f[\Phi]$, and crowding distance.
//!
//! Ported from `references/gepa/src/gepa/{core/state.py,gepa_utils.py}`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::archive::FastMap;
use crate::model::CandidateId;

/// Frontier indexing mode matching GEPA `FrontierType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FrontierType {
    #[default]
    Instance,
    Objective,
    Hybrid,
    Cartesian,
}

/// Key identifying a single Pareto bucket.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FrontierKey {
    Instance(String),
    Objective(String),
    Cartesian(String, String),
}

/// Exact GEPA `remove_dominated_programs`: single-pass greedy winning-set pruning.
pub fn remove_dominated_programs(
    front_map: &BTreeMap<FrontierKey, BTreeSet<CandidateId>>,
    agg_scores: &BTreeMap<CandidateId, f64>,
) -> BTreeMap<FrontierKey, BTreeSet<CandidateId>> {
    let buckets: Vec<&BTreeSet<CandidateId>> = front_map.values().collect();
    let dom = dominated_program_set(&buckets, agg_scores);
    front_map
        .iter()
        .map(|(k, f)| {
            (
                k.clone(),
                f.iter().copied().filter(|p| !dom.contains(p)).collect(),
            )
        })
        .collect()
}

fn dominated_program_set(
    buckets: &[&BTreeSet<CandidateId>],
    agg_scores: &BTreeMap<CandidateId, f64>,
) -> BTreeSet<CandidateId> {
    let (mut pf, mut rem) = (
        BTreeMap::<CandidateId, Vec<usize>>::new(),
        Vec::with_capacity(buckets.len()),
    );
    for (bi, front) in buckets.iter().enumerate() {
        rem.push(front.len());
        for &pid in *front {
            pf.entry(pid).or_default().push(bi);
        }
    }
    let mut progs: Vec<CandidateId> = pf.keys().copied().collect();
    progs.sort_by(|a, b| {
        agg_scores
            .get(a)
            .copied()
            .unwrap_or(1.0)
            .total_cmp(&agg_scores.get(b).copied().unwrap_or(1.0))
            .then_with(|| a.cmp(b))
    });
    let mut dom = BTreeSet::new();
    for y in progs {
        if pf[&y].iter().all(|&bi| rem[bi] > 1) {
            dom.insert(y);
            for &bi in &pf[&y] {
                rem[bi] -= 1;
            }
        }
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
    for front in buckets {
        for &pid in front {
            if !dom.contains(&pid) {
                *freq.entry(pid).or_insert(0) += 1;
            }
        }
    }
    freq
}

const DEFAULT_PARETO_REL_MARGIN: f64 = 0.005;

const fn default_pareto_rel_margin() -> f64 {
    DEFAULT_PARETO_REL_MARGIN
}

#[inline]
fn rel_eps_for(prev: f64, rel_margin: f64) -> f64 {
    if !prev.is_finite() {
        1e-9
    } else {
        (rel_margin.max(0.0) * prev.abs()).max(1e-9)
    }
}

/// Returns `true` when `objective_name` is a lower-is-better metric (runtime, latency,
/// compile/load tax, cost, faults, misses, allocs, retries, errors, penalties, code size)
/// and must be negated when orienting for maximization.
#[must_use]
pub fn is_minimize_objective(objective_name: &str) -> bool {
    let low = objective_name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "code_bytes"
            | "code_kb"
            | "main_kb"
            | "file_count"
            | "ast_nodes"
            | "total_ast_nodes"
            | "ast_tokens"
            | "line_count"
            | "loc"
            | "compile_load_ms"
            | "compile_tax_ms"
            | "compile_delta_ms"
            | "imports_delta_ms"
            | "null_entry_ms"
            | "solve_net_ms"
            | "full_solve_ms"
            | "cpu_us"
            | "net_cpu_us"
            | "runtime_ms"
            | "cost_usd"
            | "latency_ms"
            | "minflt"
            | "d_minflt"
    ) || low.ends_with("_ms")
        || low.ends_with("_us")
        || low.ends_with("_bytes")
        || low.ends_with("_kb")
        || low.ends_with("_cost")
        || low.ends_with("_usd")
        || low.ends_with("_minflt")
        || low.ends_with("_majflt")
        || low.ends_with("_faults")
        || low.ends_with("_misses")
        || low.ends_with("_allocs")
        || low.ends_with("_retries")
        || low.ends_with("_errors")
        || low.ends_with("_penalty")
        || low.ends_with("_nodes")
}

/// Returns `true` for diagnostic, metadata, size, proxy-stage, or stage-flag metrics excluded from Pareto fronts.
#[must_use]
pub fn is_excluded_pareto_objective(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "code_bytes"
            | "code_kb"
            | "main_kb"
            | "file_count"
            | "ast_nodes"
            | "total_ast_nodes"
            | "ast_tokens"
            | "line_count"
            | "loc"
            | "proxy_score"
            | "stage1_score"
            | "stage2_score"
            | "authored_code_ratio"
            | "null_entry_ms"
            | "null_model_delta"
            | "e_value"
            | "sequential_e_value"
            | "abba_optional_stopping"
            | "online_fdr_e_value"
            | "online_fdr_alpha_t"
            | "online_fdr_threshold"
            | "online_fdr_discoveries"
            | "drift_recalibrated"
            | "hedged_eb_lower"
            | "hedged_eb_upper"
            | "stage1_passed"
            | "stage2_passed"
            | "stage3_passed"
            | "ablation_unverified"
    ) || low.ends_with("_passed")
        || low.starts_with("online_fdr_")
        || low.starts_with("_internal_")
}

/// Returns `true` for physical non-negative measurements (timing, memory, fault counters)
/// where negative readings indicate subtraction jitter and must not win Pareto buckets.
#[must_use]
pub fn is_physical_nonnegative_metric(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "compile_load_ms"
            | "compile_tax_ms"
            | "compile_delta_ms"
            | "imports_delta_ms"
            | "solve_net_ms"
            | "full_solve_ms"
            | "cpu_us"
            | "net_cpu_us"
            | "runtime_ms"
            | "latency_ms"
            | "minflt"
            | "d_minflt"
            | "max_rss_bytes"
    ) || low.ends_with("_ms")
        || low.ends_with("_us")
        || low.ends_with("_bytes")
        || low.ends_with("_kb")
        || low.ends_with("_minflt")
        || low.ends_with("_majflt")
        || low.ends_with("_faults")
        || low.ends_with("_allocs")
}

fn is_core_hybrid_objective(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "combined_score"
            | "score"
            | "primary_score"
            | "runtime_ms"
            | "compile_tax_ms"
            | "compile_load_ms"
            | "max_rss_bytes"
            | "memory_mb"
            | "speedup"
            | "accuracy"
    )
}

/// Orients an objective score so larger values are always better (negating minimize-objectives).
#[must_use]
pub fn orient_objective_score(objective_name: &str, value: f64) -> f64 {
    if is_minimize_objective(objective_name) {
        -value
    } else {
        value
    }
}

/// Returns the deduplicated sorted list of non-redundant Pareto dominator IDs.
#[must_use]
pub fn find_dominator_programs(
    front_map: &BTreeMap<FrontierKey, BTreeSet<CandidateId>>,
    agg_scores: &BTreeMap<CandidateId, f64>,
) -> Vec<CandidateId> {
    compute_pareto_frequencies(front_map, agg_scores)
        .into_keys()
        .collect()
}

#[derive(Debug, Clone, Default)]
struct Scratch {
    buckets: Vec<Vec<u32>>,
    touched: Vec<u32>,
    seen: Vec<u8>,
    mandatory: Vec<u8>,
    dom: Vec<u8>,
    rem: Vec<u32>,
    ties: Vec<u32>,
}

/// Arena-backed GEPA Pareto archive maintaining cached pruned frequencies incrementally.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParetoArchive {
    frontier_type: FrontierType,
    #[serde(default = "default_pareto_rel_margin")]
    rel_margin: f64,
    candidates: Vec<CandidateId>,
    cand_scores: Vec<f64>,
    bucket_keys: Vec<FrontierKey>,
    bucket_best: Vec<f64>,
    bucket_front: Vec<Vec<u32>>,
    tied_bucket_count: usize,
    cached_freqs: BTreeMap<CandidateId, usize>,
    #[serde(skip)]
    cand_index: FastMap<CandidateId, u32>,
    #[serde(skip)]
    inst_index: FastMap<String, u32>,
    #[serde(skip)]
    obj_index: FastMap<String, u32>,
    #[serde(skip)]
    cart_index: FastMap<(u32, u32), u32>,
    #[serde(skip)]
    cand_freqs: Vec<u32>,
    #[serde(skip)]
    scratch: Scratch,
}

impl Default for ParetoArchive {
    fn default() -> Self {
        Self {
            frontier_type: FrontierType::default(),
            rel_margin: DEFAULT_PARETO_REL_MARGIN,
            candidates: Vec::new(),
            cand_scores: Vec::new(),
            bucket_keys: Vec::new(),
            bucket_best: Vec::new(),
            bucket_front: Vec::new(),
            tied_bucket_count: 0,
            cached_freqs: BTreeMap::new(),
            cand_index: FastMap::default(),
            inst_index: FastMap::default(),
            obj_index: FastMap::default(),
            cart_index: FastMap::default(),
            cand_freqs: Vec::new(),
            scratch: Scratch::default(),
        }
    }
}

impl ParetoArchive {
    /// Creates an empty Pareto archive configured with `frontier_type`.
    #[must_use]
    pub fn new(frontier_type: FrontierType) -> Self {
        Self {
            frontier_type,
            ..Self::default()
        }
    }

    /// Configures the relative improvement margin required to displace an existing bucket best.
    #[must_use]
    pub fn with_rel_margin(mut self, margin: f64) -> Self {
        self.set_rel_margin(margin);
        self
    }

    /// Returns the configured relative improvement margin.
    #[must_use]
    pub const fn rel_margin(&self) -> f64 {
        self.rel_margin
    }

    /// Updates the relative improvement margin (clamped to `[0.0, 1.0)` when finite).
    pub fn set_rel_margin(&mut self, margin: f64) {
        if margin.is_finite() {
            self.rel_margin = margin.clamp(0.0, 0.999_999);
        }
    }

    /// Returns the frontier partitioning mode of this archive.
    #[must_use]
    pub const fn frontier_type(&self) -> FrontierType {
        self.frontier_type
    }

    fn ensure_indices(&mut self) {
        if self.cand_index.len() != self.candidates.len() {
            self.cand_index.clear();
            for (i, &id) in self.candidates.iter().enumerate() {
                self.cand_index.insert(id, i as u32);
            }
            self.cand_freqs.resize(self.candidates.len(), 0);
            for (&cid, &f) in &self.cached_freqs {
                if let Some(&ci) = self.cand_index.get(&cid) {
                    self.cand_freqs[ci as usize] = f as u32;
                }
            }
        }
        let indexed = if self.frontier_type == FrontierType::Cartesian {
            self.cart_index.len()
        } else {
            self.inst_index.len() + self.obj_index.len()
        };
        if indexed < self.bucket_keys.len() {
            self.inst_index.clear();
            self.obj_index.clear();
            self.cart_index.clear();
            for (bi, key) in self.bucket_keys.iter().enumerate() {
                let b = bi as u32;
                match key {
                    FrontierKey::Instance(k) => {
                        self.inst_index.insert(k.clone(), b);
                    }
                    FrontierKey::Objective(k) => {
                        self.obj_index.insert(k.clone(), b);
                    }
                    FrontierKey::Cartesian(i, o) => {
                        let (ii, oi) = (
                            intern_id(&mut self.inst_index, i),
                            intern_id(&mut self.obj_index, o),
                        );
                        self.cart_index.insert((ii, oi), b);
                    }
                }
            }
        }
    }

    fn intern_candidate(&mut self, id: CandidateId, agg_score: f64) -> (u32, bool) {
        if let Some(&ci) = self.cand_index.get(&id) {
            let changed =
                agg_score.is_finite() && (self.cand_scores[ci as usize] - agg_score).abs() > 0.0;
            if agg_score.is_finite() {
                self.cand_scores[ci as usize] = agg_score;
            }
            return (ci, changed);
        }
        let ci = self.candidates.len() as u32;
        self.candidates.push(id);
        self.cand_scores.push(if agg_score.is_finite() {
            agg_score
        } else {
            1.0
        });
        self.cand_index.insert(id, ci);
        self.cand_freqs.push(0);
        (ci, false)
    }

    fn push_bucket(&mut self, key: FrontierKey) -> usize {
        let b = self.bucket_keys.len();
        self.bucket_keys.push(key);
        self.bucket_best.push(f64::NEG_INFINITY);
        self.bucket_front.push(Vec::with_capacity(2));
        b
    }

    fn bucket_for(&mut self, is_obj: bool, key: &str) -> usize {
        let map = if is_obj {
            &mut self.obj_index
        } else {
            &mut self.inst_index
        };
        if let Some(&b) = map.get(key) {
            return b as usize;
        }
        let fk = if is_obj {
            FrontierKey::Objective(key.to_owned())
        } else {
            FrontierKey::Instance(key.to_owned())
        };
        let b = self.push_bucket(fk);
        (if is_obj {
            &mut self.obj_index
        } else {
            &mut self.inst_index
        })
        .insert(key.to_owned(), b as u32);
        b
    }

    fn bucket_cart(&mut self, inst: &str, obj: &str) -> usize {
        let (ii, oi) = (
            intern_id(&mut self.inst_index, inst),
            intern_id(&mut self.obj_index, obj),
        );
        if let Some(&b) = self.cart_index.get(&(ii, oi)) {
            return b as usize;
        }
        let b = self.push_bucket(FrontierKey::Cartesian(inst.to_owned(), obj.to_owned()));
        self.cart_index.insert((ii, oi), b as u32);
        b
    }

    fn update_bucket(
        &mut self,
        bi: usize,
        ci: u32,
        id: CandidateId,
        score: f64,
        dirty: &mut bool,
    ) -> bool {
        if !score.is_finite() {
            return false;
        }
        let (prev, front) = (self.bucket_best[bi], &mut self.bucket_front[bi]);
        let eps = rel_eps_for(prev, self.rel_margin);
        if front.is_empty() || !prev.is_finite() || score > prev + eps {
            self.bucket_best[bi] = score;
            match front.len() {
                0 => {
                    front.push(ci);
                    if !*dirty && self.tied_bucket_count == 0 {
                        self.cand_freqs[ci as usize] += 1;
                        self.cached_freqs
                            .insert(id, self.cand_freqs[ci as usize] as usize);
                    }
                }
                1 => {
                    let old = front[0];
                    if old == ci {
                        return true;
                    }
                    front[0] = ci;
                    if !*dirty && self.tied_bucket_count == 0 {
                        let oi = old as usize;
                        self.cand_freqs[oi] = self.cand_freqs[oi].saturating_sub(1);
                        if self.cand_freqs[oi] == 0 {
                            self.cached_freqs.remove(&self.candidates[oi]);
                        } else {
                            self.cached_freqs
                                .insert(self.candidates[oi], self.cand_freqs[oi] as usize);
                        }
                        self.cand_freqs[ci as usize] += 1;
                        self.cached_freqs
                            .insert(id, self.cand_freqs[ci as usize] as usize);
                    }
                }
                _ => {
                    self.tied_bucket_count = self.tied_bucket_count.saturating_sub(1);
                    front.clear();
                    front.push(ci);
                    *dirty = true;
                }
            }
            true
        } else if self.rel_margin == 0.0 && score == prev {
            if !front.contains(&ci) {
                if front.len() == 1 {
                    self.tied_bucket_count += 1;
                }
                front.push(ci);
                *dirty = true;
            }
            true
        } else {
            false
        }
    }

    fn recompute_pruned_cache(&mut self) {
        let (n, sc) = (self.candidates.len(), &mut self.scratch);
        if sc.seen.len() < n {
            sc.seen.resize(n, 0);
            sc.mandatory.resize(n, 0);
            sc.dom.resize(n, 0);
            sc.buckets.resize_with(n, Vec::new);
            self.cand_freqs.resize(n, 0);
        }
        sc.rem.resize(self.bucket_front.len(), 0);
        for &c in &sc.touched {
            let ci = c as usize;
            sc.seen[ci] = 0;
            sc.mandatory[ci] = 0;
            sc.dom[ci] = 0;
            sc.buckets[ci].clear();
        }
        // Clear all candidate frequencies so entries evicted while `dirty` never keep stale counts.
        self.cand_freqs.fill(0);
        sc.touched.clear();
        sc.ties.clear();
        for (bi, front) in self.bucket_front.iter().enumerate() {
            sc.rem[bi] = front.len() as u32;
            for &c in front {
                let ci = c as usize;
                if sc.seen[ci] == 0 {
                    sc.seen[ci] = 1;
                    sc.touched.push(c);
                }
                if front.len() == 1 {
                    sc.mandatory[ci] = 1;
                }
                sc.buckets[ci].push(bi as u32);
            }
        }
        for &c in &sc.touched {
            if sc.mandatory[c as usize] == 0 {
                sc.ties.push(c);
            }
        }
        if sc.ties.len() > 1 {
            let (scores, cands) = (&self.cand_scores, &self.candidates);
            sc.ties.sort_unstable_by(|&a, &b| {
                scores[a as usize]
                    .total_cmp(&scores[b as usize])
                    .then_with(|| cands[a as usize].cmp(&cands[b as usize]))
            });
        }
        for &y in &sc.ties {
            let yi = y as usize;
            if sc.buckets[yi].iter().all(|&bi| sc.rem[bi as usize] > 1) {
                sc.dom[yi] = 1;
                for &bi in &sc.buckets[yi] {
                    sc.rem[bi as usize] -= 1;
                }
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

    /// Non-mutating check returning `true` when `instance_scores` or `objective_scores`
    /// would open a new Pareto bucket or beat an existing bucket best by at least `rel_margin`
    /// (orienting minimize-objectives and excluding metadata/size/flag metrics automatically).
    #[must_use]
    pub fn would_enter(
        &self,
        instance_scores: &BTreeMap<String, f64>,
        objective_scores: &BTreeMap<String, f64>,
    ) -> bool {
        self.would_enter_with_margin(instance_scores, objective_scores, self.rel_margin)
    }

    /// Non-mutating Pareto entry check using an explicit relative improvement margin.
    #[must_use]
    pub fn would_enter_with_margin(
        &self,
        instance_scores: &BTreeMap<String, f64>,
        objective_scores: &BTreeMap<String, f64>,
        rel_margin: f64,
    ) -> bool {
        let bucket_best_for = |target: &FrontierKey| -> Option<f64> {
            self.bucket_keys
                .iter()
                .position(|k| k == target)
                .map(|bi| self.bucket_best[bi])
        };
        if matches!(
            self.frontier_type,
            FrontierType::Instance | FrontierType::Hybrid
        ) {
            for (k, &s) in instance_scores {
                if !s.is_finite() {
                    continue;
                }
                let key = FrontierKey::Instance(k.clone());
                if bucket_best_for(&key).is_none_or(|prev| s > prev + rel_eps_for(prev, rel_margin))
                {
                    return true;
                }
            }
        }
        if matches!(
            self.frontier_type,
            FrontierType::Objective | FrontierType::Hybrid
        ) {
            let restrict_hybrid_objs = self.frontier_type == FrontierType::Hybrid
                && !instance_scores.is_empty()
                && objective_scores.len() > 6;
            for (k, &s) in objective_scores {
                if !s.is_finite()
                    || is_excluded_pareto_objective(k)
                    || (s < 0.0 && is_physical_nonnegative_metric(k))
                    || (restrict_hybrid_objs && !is_core_hybrid_objective(k))
                {
                    continue;
                }
                let oriented = orient_objective_score(k, s);
                let key = FrontierKey::Objective(k.clone());
                if bucket_best_for(&key)
                    .is_none_or(|prev| oriented > prev + rel_eps_for(prev, rel_margin))
                {
                    return true;
                }
            }
        }
        if self.frontier_type == FrontierType::Cartesian {
            for (i, &is) in instance_scores {
                if !is.is_finite() {
                    continue;
                }
                for (o, &os) in objective_scores {
                    if !os.is_finite()
                        || is_excluded_pareto_objective(o)
                        || (os < 0.0 && is_physical_nonnegative_metric(o))
                    {
                        continue;
                    }
                    let combined = 0.5 * (is + orient_objective_score(o, os));
                    let key = FrontierKey::Cartesian(i.clone(), o.clone());
                    if bucket_best_for(&key)
                        .is_none_or(|prev| combined > prev + rel_eps_for(prev, rel_margin))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Returns `true` when `instance_scores` opens a new instance bucket or improves an existing
    /// instance bucket by at least `rel_margin`.
    #[must_use]
    pub fn would_enter_instance(
        &self,
        instance_scores: &BTreeMap<String, f64>,
        rel_margin: f64,
    ) -> bool {
        if instance_scores.is_empty() {
            return false;
        }
        for (k, &s) in instance_scores {
            if !s.is_finite() {
                continue;
            }
            let key = FrontierKey::Instance(k.clone());
            let prev = self
                .bucket_keys
                .iter()
                .position(|bk| bk == &key)
                .map(|bi| self.bucket_best[bi]);
            if prev.is_none_or(|p| s > p + rel_eps_for(p, rel_margin)) {
                return true;
            }
        }
        false
    }

    /// Updates all active frontier buckets for `id`; returns `true` if `id` entered or tied any bucket.
    pub fn update_candidate(
        &mut self,
        id: CandidateId,
        agg_score: f64,
        instance_scores: &BTreeMap<String, f64>,
        objective_scores: &BTreeMap<String, f64>,
        cartesian_scores: Option<&BTreeMap<(String, String), f64>>,
    ) -> bool {
        self.ensure_indices();
        let (ci, score_changed) = self.intern_candidate(id, agg_score);
        let (mut dirty, mut entered) = (score_changed && self.tied_bucket_count > 0, false);
        if matches!(
            self.frontier_type,
            FrontierType::Instance | FrontierType::Hybrid
        ) {
            for (k, &s) in instance_scores {
                if !s.is_finite() {
                    continue;
                }
                let b = self.bucket_for(false, k);
                entered |= self.update_bucket(b, ci, id, s, &mut dirty);
            }
        }
        if matches!(
            self.frontier_type,
            FrontierType::Objective | FrontierType::Hybrid
        ) {
            let restrict_hybrid_objs = self.frontier_type == FrontierType::Hybrid
                && !instance_scores.is_empty()
                && objective_scores.len() > 6;
            for (k, &s) in objective_scores {
                if !s.is_finite()
                    || is_excluded_pareto_objective(k)
                    || (s < 0.0 && is_physical_nonnegative_metric(k))
                    || (restrict_hybrid_objs && !is_core_hybrid_objective(k))
                {
                    continue;
                }
                let b = self.bucket_for(true, k);
                let oriented = orient_objective_score(k, s);
                entered |= self.update_bucket(b, ci, id, oriented, &mut dirty);
            }
        }
        if self.frontier_type == FrontierType::Cartesian {
            if let Some(cart) = cartesian_scores {
                for ((i, o), &s) in cart {
                    if !s.is_finite() || is_excluded_pareto_objective(o) {
                        continue;
                    }
                    let b = self.bucket_cart(i, o);
                    let oriented = orient_objective_score(o, s);
                    entered |= self.update_bucket(b, ci, id, oriented, &mut dirty);
                }
            } else {
                for (i, &is) in instance_scores {
                    if !is.is_finite() {
                        continue;
                    }
                    for (o, &os) in objective_scores {
                        if !os.is_finite() || is_excluded_pareto_objective(o) {
                            continue;
                        }
                        let b = self.bucket_cart(i, o);
                        let combined = 0.5 * (is + orient_objective_score(o, os));
                        entered |= self.update_bucket(b, ci, id, combined, &mut dirty);
                    }
                }
            }
        }
        if dirty || (entered && self.tied_bucket_count > 0) {
            self.recompute_pruned_cache();
        }
        entered
    }

    /// Returns the combined frontier mapping for the configured `frontier_type`.
    #[must_use]
    pub fn frontier_mapping(&self) -> BTreeMap<FrontierKey, BTreeSet<CandidateId>> {
        self.bucket_keys
            .iter()
            .zip(&self.bucket_front)
            .map(|(k, f)| {
                (
                    k.clone(),
                    f.iter().map(|&c| self.candidates[c as usize]).collect(),
                )
            })
            .collect()
    }

    /// Returns pruned dominator candidates in deterministic sorted order.
    #[inline]
    pub fn dominators(&self) -> Vec<CandidateId> {
        self.cached_freqs.keys().copied().collect()
    }

    /// Returns cached Pareto-frequency map $f[\Phi]$ after redundancy pruning.
    #[inline]
    pub fn frequencies(&self) -> BTreeMap<CandidateId, usize> {
        self.cached_freqs.clone()
    }
}

fn intern_id(map: &mut FastMap<String, u32>, key: &str) -> u32 {
    if let Some(&id) = map.get(key) {
        return id;
    }
    let id = map.len() as u32;
    map.insert(key.to_owned(), id);
    id
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_id(n: u128) -> CandidateId {
        CandidateId::from_uuid(uuid::Uuid::from_u128(n))
    }

    #[test]
    fn removes_redundant_lower_scored_program() {
        let (a, b, c) = (mk_id(1), mk_id(2), mk_id(3));
        let fronts = BTreeMap::from([
            (FrontierKey::Instance("t1".into()), BTreeSet::from([a, b])),
            (FrontierKey::Instance("t2".into()), BTreeSet::from([b, c])),
        ]);
        let scores = BTreeMap::from([(a, 0.5), (b, 0.9), (c, 0.6)]);
        let pruned = remove_dominated_programs(&fronts, &scores);
        assert_eq!(
            pruned[&FrontierKey::Instance("t1".into())],
            BTreeSet::from([b])
        );
        assert_eq!(
            pruned[&FrontierKey::Instance("t2".into())],
            BTreeSet::from([b])
        );
        assert_eq!(
            compute_pareto_frequencies(&fronts, &scores).get(&b),
            Some(&2)
        );
    }

    #[test]
    fn supports_all_four_frontier_types() {
        let (p1, p2) = (mk_id(1), mk_id(2));
        for mode in [
            FrontierType::Instance,
            FrontierType::Objective,
            FrontierType::Hybrid,
            FrontierType::Cartesian,
        ] {
            let mut arch = ParetoArchive::new(mode);
            arch.update_candidate(
                p1,
                0.8,
                &BTreeMap::from([("ex1".into(), 1.0), ("ex2".into(), 0.2)]),
                &BTreeMap::from([("acc".into(), 0.9), ("spd".into(), 0.3)]),
                Some(&BTreeMap::from([(("ex1".into(), "acc".into()), 0.95)])),
            );
            arch.update_candidate(
                p2,
                0.7,
                &BTreeMap::from([("ex1".into(), 0.4), ("ex2".into(), 0.9)]),
                &BTreeMap::from([("acc".into(), 0.5), ("spd".into(), 0.95)]),
                Some(&BTreeMap::from([(("ex1".into(), "acc".into()), 0.50)])),
            );
            assert!(!arch.frontier_mapping().is_empty());
            assert!(!arch.dominators().is_empty());
        }
    }
}
