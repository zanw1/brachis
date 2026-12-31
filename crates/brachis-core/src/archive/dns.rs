//! Dominated Novelty Search (DNS) zero-grid behavior archive (Bahlous-Boldi et al., GECCO 2025).
//!
//! Replaces fixed-resolution grids with an adaptive archive whose novelty score is the mean
//! normalized behavioral distance to the `k` nearest strictly fitter individuals (`D_i`), keeping
//! non-dominated solutions (`D_i = ∅`) at `+∞` and protecting the global best / frontier during
//! bounded-capacity eviction.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::error::{BrachisError, Result};
use crate::model::CandidateId;

/// Default neighborhood size `k` for dominated novelty distance averaging.
pub const DEFAULT_DNS_K_NEIGHBORS: usize = 5;

/// Default bounded capacity of the dominated novelty archive.
pub const DEFAULT_DNS_CAPACITY: usize = 512;

/// Continuous behavioral descriptor vector extracted from candidate structure and runtime profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BehaviorVector {
    /// Raw (unnormalized) finite feature dimensions.
    pub dims: Vec<f64>,
}

impl BehaviorVector {
    /// Creates a [`BehaviorVector`] after validating that dimensions are non-empty and all finite.
    pub fn new(dims: Vec<f64>) -> Result<Self> {
        if dims.is_empty() {
            return Err(BrachisError::Validation(
                "behavior vector must contain at least one dimension".to_owned(),
            ));
        }
        if let Some((idx, val)) = dims
            .iter()
            .copied()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
        {
            return Err(BrachisError::Validation(format!(
                "behavior vector dimension {idx} is non-finite: {val}"
            )));
        }
        Ok(Self { dims })
    }

    /// Builds a [`BehaviorVector`] from `[cluster_costs_normalized..., ast_bytes, hot_co_nlocals, bitwise_density]`.
    pub fn from_profile(
        cluster_costs_normalized: &[f64],
        ast_bytes: usize,
        hot_co_nlocals: usize,
        bitwise_density: f64,
    ) -> Result<Self> {
        let mut dims = Vec::with_capacity(cluster_costs_normalized.len() + 3);
        dims.extend_from_slice(cluster_costs_normalized);
        dims.push(ast_bytes as f64);
        dims.push(hot_co_nlocals as f64);
        dims.push(bitwise_density);
        Self::new(dims)
    }

    /// Returns the underlying raw feature slice.
    #[must_use]
    pub fn dims(&self) -> &[f64] {
        &self.dims
    }

    /// Returns the dimensionality of this behavior vector.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dims.len()
    }

    /// Returns `true` when the behavior vector contains zero dimensions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dims.is_empty()
    }
}

/// Archived candidate paired with scalar fitness, behavior descriptor, and optional lineage tag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DnsEntry {
    pub id: CandidateId,
    pub fitness: f64,
    pub behavior: BehaviorVector,
    pub lineage_tag: Option<String>,
}

/// Computed Dominated Novelty Search score for one archived candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DnsScore {
    pub id: CandidateId,
    pub fitness: f64,
    pub dominated_novelty: f64,
    pub is_non_dominated: bool,
    pub fitter_count: usize,
}

/// Zero-grid bounded archive maintaining stepping stones via Dominated Novelty Search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DominatedNoveltyArchive {
    k_neighbors: usize,
    capacity: usize,
    entries: Vec<DnsEntry>,
}

impl Default for DominatedNoveltyArchive {
    fn default() -> Self {
        Self::new(DEFAULT_DNS_K_NEIGHBORS, DEFAULT_DNS_CAPACITY)
    }
}

impl DominatedNoveltyArchive {
    /// Creates a new [`DominatedNoveltyArchive`] with minimum `k_neighbors >= 1` and `capacity >= 1`.
    #[must_use]
    pub fn new(k_neighbors: usize, capacity: usize) -> Self {
        Self {
            k_neighbors: k_neighbors.max(1),
            capacity: capacity.max(1),
            entries: Vec::new(),
        }
    }

    /// Returns the configured neighbor count `k`.
    #[must_use]
    pub fn k_neighbors(&self) -> usize {
        self.k_neighbors
    }

    /// Returns the bounded archive capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of entries currently stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the archive has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns a read-only slice of archived entries.
    #[must_use]
    pub fn entries(&self) -> &[DnsEntry] {
        &self.entries
    }

    /// Inserts or updates a candidate entry, evicting lowest dominated novelty among dominated
    /// entries when exceeding capacity while never evicting the global best or non-dominated set.
    pub fn upsert(&mut self, entry: DnsEntry) {
        if !entry.fitness.is_finite()
            || entry.behavior.dims.is_empty()
            || entry.behavior.dims.iter().any(|v| !v.is_finite())
        {
            warn!(
                candidate_id = %entry.id,
                fitness = entry.fitness,
                "ignoring DNS upsert with non-finite fitness or invalid behavior vector"
            );
            return;
        }

        let target_id = entry.id;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.id == target_id) {
            *existing = entry;
        } else {
            self.entries.push(entry);
        }

        while self.entries.len() > self.capacity {
            let Some(evict_idx) = self.select_eviction_index(target_id) else {
                break;
            };
            self.entries.swap_remove(evict_idx);
        }
    }

    /// Computes DNS scores using online per-dimension min-max normalization.
    #[must_use]
    pub fn compute_scores(&self) -> Vec<DnsScore> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let normalized = self.normalize_minmax(false);
        let mut scores = Vec::with_capacity(self.entries.len());

        for (i, entry) in self.entries.iter().enumerate() {
            let mut fitter_dists: Vec<f64> = self
                .entries
                .iter()
                .enumerate()
                .filter(|(j, other)| *j != i && other.fitness > entry.fitness)
                .map(|(j, _)| euclidean_distance(&normalized[i], &normalized[j]))
                .collect();

            let fitter_count = fitter_dists.len();
            let (dominated_novelty, is_non_dominated) = if fitter_count == 0 {
                (f64::INFINITY, true)
            } else {
                fitter_dists.sort_by(f64::total_cmp);
                let take_n = self.k_neighbors.min(fitter_count);
                let mean = fitter_dists[..take_n].iter().sum::<f64>() / (take_n as f64);
                (mean, false)
            };

            scores.push(DnsScore {
                id: entry.id,
                fitness: entry.fitness,
                dominated_novelty,
                is_non_dominated,
                fitter_count,
            });
        }

        scores.sort_by(compare_dns_scores_desc);
        scores
    }

    /// Selects up to `count` diverse, high-`dominated_novelty` stepping stones for island fission.
    #[must_use]
    pub fn select_fission_seeds(&self, count: usize, exclude: &[CandidateId]) -> Vec<CandidateId> {
        if count == 0 || self.entries.is_empty() {
            return Vec::new();
        }

        let scores = self.compute_scores();
        let eligible: Vec<DnsScore> = scores
            .into_iter()
            .filter(|s| !exclude.contains(&s.id))
            .collect();
        if eligible.is_empty() {
            return Vec::new();
        }

        let normalized = self.normalize_minmax(false);
        let max_dims = normalized.first().map_or(0, Vec::len);
        let norm_scale = (max_dims.max(1) as f64).sqrt();
        let max_finite_dn = eligible
            .iter()
            .filter(|s| s.dominated_novelty.is_finite())
            .map(|s| s.dominated_novelty)
            .fold(0.0_f64, f64::max)
            .max(1e-9);

        let index_of = |id: CandidateId| -> usize {
            self.entries.iter().position(|e| e.id == id).unwrap_or(0)
        };

        let mut picked_ids: Vec<CandidateId> = Vec::with_capacity(count.min(eligible.len()));
        let mut picked_indices: Vec<usize> = Vec::with_capacity(count.min(eligible.len()));
        let mut used = vec![false; eligible.len()];

        // First seed is the highest DNS candidate (global non-dominated or highest novelty).
        used[0] = true;
        picked_ids.push(eligible[0].id);
        picked_indices.push(index_of(eligible[0].id));

        while picked_ids.len() < count {
            let mut best_pos: Option<usize> = None;
            let mut best_utility = f64::NEG_INFINITY;

            for (pos, cand) in eligible.iter().enumerate() {
                if used[pos] {
                    continue;
                }
                let cand_idx = index_of(cand.id);
                let min_dist = picked_indices
                    .iter()
                    .map(|&p_idx| euclidean_distance(&normalized[cand_idx], &normalized[p_idx]))
                    .fold(f64::INFINITY, f64::min);
                let norm_dist = if min_dist.is_finite() {
                    (min_dist / norm_scale).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let norm_dn = if cand.dominated_novelty.is_finite() {
                    (cand.dominated_novelty / max_finite_dn).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let utility = 0.55 * norm_dn + 0.45 * norm_dist;
                if best_pos.is_none() || utility > best_utility {
                    best_utility = utility;
                    best_pos = Some(pos);
                }
            }

            let Some(chosen) = best_pos else {
                break;
            };
            used[chosen] = true;
            picked_ids.push(eligible[chosen].id);
            picked_indices.push(index_of(eligible[chosen].id));
        }

        picked_ids
    }

    /// Computes a bounded `[0.0, 1.0]` population behavioral diversity scalar.
    ///
    /// Exact and near-clones produce values near `0.0`, while well-separated behaviors across the
    /// archive yield higher values.
    #[must_use]
    pub fn normalized_diversity(&self) -> f64 {
        let n = self.entries.len();
        if n < 2 {
            return 0.0;
        }
        let normalized = self.normalize_minmax(true);
        let dims = normalized.first().map_or(0, Vec::len);
        if dims == 0 {
            return 0.0;
        }

        let mut total_dist = 0.0_f64;
        let mut pair_count = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                total_dist += euclidean_distance(&normalized[i], &normalized[j]);
                pair_count += 1;
            }
        }
        if pair_count == 0 {
            return 0.0;
        }
        let mean_dist = total_dist / (pair_count as f64);
        let max_possible = (dims as f64).sqrt();
        if max_possible <= f64::EPSILON {
            0.0
        } else {
            (mean_dist / max_possible).clamp(0.0, 1.0)
        }
    }

    fn select_eviction_index(&self, protected_newest: CandidateId) -> Option<usize> {
        if self.entries.len() <= 1 {
            return None;
        }
        let scores = self.compute_scores();

        // Prefer evicting the dominated entry with lowest dominated novelty.
        let mut best_dominated: Option<(usize, &DnsScore)> = None;
        for score in &scores {
            if score.is_non_dominated {
                continue;
            }
            let Some(idx) = self.entries.iter().position(|e| e.id == score.id) else {
                continue;
            };
            let replace = match best_dominated {
                None => true,
                Some((_, cur)) => match score.dominated_novelty.total_cmp(&cur.dominated_novelty) {
                    Ordering::Less => true,
                    Ordering::Greater => false,
                    Ordering::Equal => score.fitness < cur.fitness,
                },
            };
            if replace {
                best_dominated = Some((idx, score));
            }
        }

        if let Some((idx, _)) = best_dominated {
            return Some(idx);
        }

        // Degenerate tie where all entries share maximum fitness: protect index 0 and newest if possible.
        self.entries
            .iter()
            .enumerate()
            .rev()
            .find(|(idx, e)| *idx != 0 && e.id != protected_newest)
            .map(|(idx, _)| idx)
            .or_else(|| (self.entries.len() > 1).then_some(self.entries.len() - 1))
    }

    fn normalize_minmax(&self, attenuate_micro_jitter: bool) -> Vec<Vec<f64>> {
        let max_dims = self
            .entries
            .iter()
            .map(|e| e.behavior.dims.len())
            .max()
            .unwrap_or(0);
        if max_dims == 0 {
            return vec![Vec::new(); self.entries.len()];
        }

        let mut mins = vec![f64::INFINITY; max_dims];
        let mut maxs = vec![f64::NEG_INFINITY; max_dims];
        for entry in &self.entries {
            for (d, &val) in entry.behavior.dims.iter().enumerate() {
                mins[d] = mins[d].min(val);
                maxs[d] = maxs[d].max(val);
            }
        }

        self.entries
            .iter()
            .map(|entry| {
                (0..max_dims)
                    .map(|d| {
                        let raw = entry.behavior.dims.get(d).copied().unwrap_or(0.0);
                        let min_v = mins[d];
                        let max_v = maxs[d];
                        let span = max_v - min_v;
                        if !span.is_finite() || span <= f64::EPSILON {
                            0.0
                        } else if attenuate_micro_jitter {
                            let scale_floor = 0.05 * (1.0 + min_v.abs().max(max_v.abs()));
                            let denom = span.max(scale_floor);
                            ((raw - min_v) / denom).clamp(0.0, 1.0)
                        } else {
                            ((raw - min_v) / span).clamp(0.0, 1.0)
                        }
                    })
                    .collect()
            })
            .collect()
    }
}

fn euclidean_distance(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut sum_sq = 0.0_f64;
    for i in 0..n {
        let diff = a[i] - b[i];
        sum_sq += diff * diff;
    }
    sum_sq.sqrt()
}

fn compare_dns_scores_desc(a: &DnsScore, b: &DnsScore) -> Ordering {
    b.is_non_dominated
        .cmp(&a.is_non_dominated)
        .then_with(|| b.dominated_novelty.total_cmp(&a.dominated_novelty))
        .then_with(|| b.fitness.total_cmp(&a.fitness))
        .then_with(|| a.id.cmp(&b.id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_entry(fitness: f64, dims: Vec<f64>) -> DnsEntry {
        DnsEntry {
            id: CandidateId::new(),
            fitness,
            behavior: BehaviorVector::new(dims).expect("valid behavior vector"),
            lineage_tag: None,
        }
    }

    #[test]
    fn behavior_vector_rejects_non_finite_and_empty() {
        assert!(BehaviorVector::new(Vec::new()).is_err());
        assert!(BehaviorVector::new(vec![0.5, f64::NAN]).is_err());
        assert!(BehaviorVector::new(vec![f64::INFINITY, 1.0]).is_err());

        let profile = BehaviorVector::from_profile(&[0.2, 0.8], 420, 7, 0.35).expect("valid");
        assert_eq!(profile.dims(), &[0.2, 0.8, 420.0, 7.0, 0.35]);
    }

    #[test]
    fn non_dominated_gets_infinity_and_distinct_mechanism_beats_clone() {
        let mut archive = DominatedNoveltyArchive::new(2, 16);
        let champ = make_entry(100.0, vec![0.0, 0.0, 100.0]);
        let near_clone = make_entry(60.0, vec![0.02, 0.01, 102.0]);
        let distinct_stepping_stone = make_entry(55.0, vec![1.0, 1.0, 900.0]);

        archive.upsert(champ.clone());
        archive.upsert(near_clone.clone());
        archive.upsert(distinct_stepping_stone.clone());

        let scores = archive.compute_scores();
        let champ_score = scores.iter().find(|s| s.id == champ.id).unwrap();
        let clone_score = scores.iter().find(|s| s.id == near_clone.id).unwrap();
        let distinct_score = scores
            .iter()
            .find(|s| s.id == distinct_stepping_stone.id)
            .unwrap();

        assert!(champ_score.is_non_dominated);
        assert!(champ_score.dominated_novelty.is_infinite());
        assert_eq!(champ_score.fitter_count, 0);

        assert!(!clone_score.is_non_dominated);
        assert!(!distinct_score.is_non_dominated);
        assert!(
            distinct_score.dominated_novelty > clone_score.dominated_novelty,
            "distinct mechanism ({}) should outrank near-clone ({})",
            distinct_score.dominated_novelty,
            clone_score.dominated_novelty
        );
    }

    #[test]
    fn capacity_eviction_protects_best_and_evicts_lowest_dominated_novelty() {
        let mut archive = DominatedNoveltyArchive::new(2, 3);
        let champ = make_entry(100.0, vec![0.0, 0.0]);
        let clone_low_a = make_entry(70.0, vec![0.01, 0.01]);
        let clone_low_b = make_entry(65.0, vec![0.02, 0.02]);
        let distinct = make_entry(60.0, vec![1.0, 1.0]);

        archive.upsert(champ.clone());
        archive.upsert(clone_low_a.clone());
        archive.upsert(clone_low_b.clone());
        archive.upsert(distinct.clone());

        assert_eq!(archive.len(), 3);
        assert!(archive.entries().iter().any(|e| e.id == champ.id));
        assert!(archive.entries().iter().any(|e| e.id == distinct.id));
        assert!(
            !archive.entries().iter().any(|e| e.id == clone_low_b.id)
                || !archive.entries().iter().any(|e| e.id == clone_low_a.id),
            "at least one low-novelty near-clone must be evicted"
        );
    }

    #[test]
    fn fission_seeds_and_normalized_diversity_reflect_spread() {
        let mut clones = DominatedNoveltyArchive::new(3, 32);
        clones.upsert(make_entry(10.0, vec![1.0, 100.0, 0.5]));
        clones.upsert(make_entry(10.0, vec![1.0001, 100.001, 0.5001]));
        clones.upsert(make_entry(9.5, vec![0.9999, 99.999, 0.4999]));
        let clone_div = clones.normalized_diversity();
        assert!(
            clone_div < 0.02,
            "near-clones should yield near-zero diversity, got {clone_div}"
        );

        let mut spread = DominatedNoveltyArchive::new(2, 32);
        let best = make_entry(100.0, vec![0.0, 100.0, 0.0]);
        let mech_a = make_entry(85.0, vec![1.0, 900.0, 0.1]);
        let mech_b = make_entry(80.0, vec![0.1, 200.0, 0.95]);
        let mech_c = make_entry(79.0, vec![0.99, 895.0, 0.12]);
        spread.upsert(best.clone());
        spread.upsert(mech_a.clone());
        spread.upsert(mech_b.clone());
        spread.upsert(mech_c.clone());

        let spread_div = spread.normalized_diversity();
        assert!(
            spread_div > 0.35 && spread_div <= 1.0,
            "spread vectors should yield substantial bounded diversity, got {spread_div}"
        );

        let seeds = spread.select_fission_seeds(2, &[best.id]);
        assert_eq!(seeds.len(), 2);
        assert!(!seeds.contains(&best.id));
        assert!(seeds.contains(&mech_a.id));
        assert!(seeds.contains(&mech_b.id));
    }
}
