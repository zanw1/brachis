//! Strategy-space descriptors, SeaEvo complementary inspiration selection,
//! cluster saturation tracking (SLN), and DGM/Evade evolvability-weighted parent
//! selection (arXiv:2604.24372, arXiv:2505.22954).

use crate::model::CandidateId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Beta-Bernoulli prior parameters for posterior evolvability estimation.
const PRIOR_ALPHA: f64 = 1.0;
const PRIOR_BETA: f64 = 2.0;

/// Semantic coordinates locating a candidate inside the strategy space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrategyDescriptor {
    /// Diagnostic label explaining why this candidate was produced.
    pub diagnose: String,
    /// Strategic direction or hypothesis pursued.
    pub direction: String,
    /// High-level mechanism family (e.g., `dynamic_programming`, `simd`, `memoization`).
    pub mechanism_family: String,
    /// Normalized cluster identifier combining the three semantic axes.
    pub cluster_id: String,
}

impl StrategyDescriptor {
    /// Builds a descriptor and derives a deterministic normalized `cluster_id`.
    #[must_use]
    pub fn new(
        diagnose: impl Into<String>,
        direction: impl Into<String>,
        mechanism_family: impl Into<String>,
    ) -> Self {
        let diagnose = diagnose.into();
        let direction = direction.into();
        let mechanism_family = mechanism_family.into();
        let cluster_id = format!(
            "{}::{}::{}",
            slug(&mechanism_family),
            slug(&direction),
            slug(&diagnose)
        );
        Self {
            diagnose,
            direction,
            mechanism_family,
            cluster_id,
        }
    }
}

/// Per-candidate offspring evolvability statistics tracked for DGM/Evade weighting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvolvabilityStats {
    /// Candidate identifier whose descendants are measured.
    pub candidate_id: CandidateId,
    /// Total child attempts branched from this candidate.
    pub attempts: u64,
    /// Offspring achieving objective improvement over this parent.
    pub improving_offspring: u64,
    /// Offspring occupying a previously unexplored archive niche.
    pub novel_niche_offspring: u64,
    /// Offspring that compiled and passed validity checks.
    pub functioning_children: u64,
    /// Smoothed Beta-Bernoulli posterior evolvability estimate in `(0, 1)`.
    pub posterior_evolvability: f64,
}

impl EvolvabilityStats {
    /// Initializes zero-attempt statistics with the default prior evolvability.
    #[must_use]
    pub fn new(candidate_id: CandidateId) -> Self {
        Self {
            candidate_id,
            attempts: 0,
            improving_offspring: 0,
            novel_niche_offspring: 0,
            functioning_children: 0,
            posterior_evolvability: PRIOR_ALPHA / (PRIOR_ALPHA + PRIOR_BETA),
        }
    }

    fn refresh_posterior(&mut self) {
        let productive =
            (self.improving_offspring as f64) + 0.75 * (self.novel_niche_offspring as f64);
        let viable_bonus = 0.25 * (self.functioning_children as f64);
        let weighted_success = (productive + viable_bonus).min(self.attempts as f64);
        let denom = PRIOR_ALPHA + PRIOR_BETA + self.attempts as f64;
        self.posterior_evolvability = ((PRIOR_ALPHA + weighted_success) / denom).clamp(0.0, 1.0);
    }
}

/// Structured observation passed to [`StrategySpaceState::record_outcome`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrategyOutcome {
    /// Parent candidate from which the child branched, if any.
    pub parent_id: Option<CandidateId>,
    /// Newly evaluated child candidate identifier.
    pub child_id: CandidateId,
    /// Strategy descriptor assigned to the child candidate.
    pub descriptor: StrategyDescriptor,
    /// Whether the child strictly improved over its parent baseline.
    pub improved: bool,
    /// Whether the child entered a new niche or strategy cluster.
    pub novel_niche: bool,
    /// Whether the child passed correctness/execution checks.
    pub functioning: bool,
}

/// Persistent strategy-space index supporting SER, SLN, and DGM/Evade parent selection.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StrategySpaceState {
    /// Semantic descriptors indexed by candidate ID.
    pub descriptors: BTreeMap<CandidateId, StrategyDescriptor>,
    /// Total candidates observed per strategy cluster.
    pub cluster_counts: BTreeMap<String, u64>,
    /// Consecutive non-improving attempts observed per strategy cluster.
    pub cluster_stagnation: BTreeMap<String, u64>,
    /// Offspring evolvability statistics indexed by candidate ID.
    pub evolvability: BTreeMap<CandidateId, EvolvabilityStats>,
}

impl StrategySpaceState {
    /// Creates an empty strategy-space state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a candidate evaluation outcome, updating cluster counts, stagnation,
    /// and the parent's evolvability posterior.
    pub fn record_outcome(&mut self, outcome: StrategyOutcome) {
        let cluster = outcome.descriptor.cluster_id.clone();
        self.descriptors
            .insert(outcome.child_id, outcome.descriptor);
        *self.cluster_counts.entry(cluster.clone()).or_insert(0) += 1;
        let stag = self.cluster_stagnation.entry(cluster).or_insert(0);
        if outcome.improved || outcome.novel_niche {
            *stag = 0;
        } else {
            *stag = stag.saturating_add(1);
        }

        self.evolvability
            .entry(outcome.child_id)
            .or_insert_with(|| EvolvabilityStats::new(outcome.child_id));

        if let Some(parent_id) = outcome.parent_id {
            let stats = self
                .evolvability
                .entry(parent_id)
                .or_insert_with(|| EvolvabilityStats::new(parent_id));
            stats.attempts = stats.attempts.saturating_add(1);
            if outcome.improved {
                stats.improving_offspring = stats.improving_offspring.saturating_add(1);
            }
            if outcome.novel_niche {
                stats.novel_niche_offspring = stats.novel_niche_offspring.saturating_add(1);
            }
            if outcome.functioning {
                stats.functioning_children = stats.functioning_children.saturating_add(1);
            }
            stats.refresh_posterior();
        }
    }

    /// Selects up to `limit` complementary inspiration candidates (SER) prioritizing
    /// distinct mechanism families, directions, clusters, and higher evolvability.
    #[must_use]
    pub fn select_complementary_inspirations(
        &self,
        anchor_id: CandidateId,
        candidates: &[CandidateId],
        limit: usize,
    ) -> Vec<CandidateId> {
        if limit == 0 {
            return Vec::new();
        }
        let anchor = self.descriptors.get(&anchor_id);
        let mut pool: Vec<(CandidateId, f64)> = candidates
            .iter()
            .copied()
            .filter(|id| *id != anchor_id)
            .map(|id| {
                let score = self.complementary_score(anchor, id);
                (id, score)
            })
            .collect();
        pool.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut selected = Vec::with_capacity(limit);
        let mut seen_clusters = BTreeSet::new();
        // First pass prefers one representative per distinct cluster.
        for &(id, _) in &pool {
            if selected.len() >= limit {
                break;
            }
            let cluster = self
                .descriptors
                .get(&id)
                .map(|d| d.cluster_id.as_str())
                .unwrap_or("unknown");
            if seen_clusters.insert(cluster) {
                selected.push(id);
            }
        }
        // Backfill remaining slots by descending complementary score.
        for (id, _) in pool {
            if selected.len() >= limit {
                break;
            }
            if !selected.contains(&id) {
                selected.push(id);
            }
        }
        selected
    }

    /// Returns saturated strategy clusters (SLN) meeting both count and stagnation thresholds.
    #[must_use]
    pub fn saturated_clusters(&self, stagnation_threshold: u64, min_count: u64) -> Vec<String> {
        let mut out: Vec<String> = self
            .cluster_counts
            .iter()
            .filter(|(cluster, count)| {
                **count >= min_count
                    && self.cluster_stagnation.get(*cluster).copied().unwrap_or(0)
                        >= stagnation_threshold
            })
            .map(|(cluster, _)| cluster.clone())
            .collect();
        out.sort();
        out
    }

    /// Computes DGM/Evade parent selection weight:
    /// `sigmoid(lambda * (fitness - median) / mad) * (1 + gamma * E) / (1 + eta)`.
    #[must_use]
    pub fn dgm_evade_parent_weight(
        &self,
        fitness: f64,
        median: f64,
        mad: f64,
        cand_id: CandidateId,
        lambda: f64,
        gamma: f64,
    ) -> f64 {
        let scale = if mad.is_finite() && mad > 1e-6 {
            mad
        } else {
            1.0
        };
        let z = if fitness.is_finite() && median.is_finite() && lambda.is_finite() {
            (lambda * (fitness - median) / scale).clamp(-20.0, 20.0)
        } else {
            0.0
        };
        let sig = sigmoid(z);
        let (evolvability, eta) = self
            .evolvability
            .get(&cand_id)
            .map_or((PRIOR_ALPHA / (PRIOR_ALPHA + PRIOR_BETA), 0.0), |s| {
                (s.posterior_evolvability, s.attempts as f64)
            });
        let g = if gamma.is_finite() {
            gamma.max(0.0)
        } else {
            0.0
        };
        sig * (1.0 + g * evolvability) / (1.0 + eta)
    }

    fn complementary_score(
        &self,
        anchor: Option<&StrategyDescriptor>,
        cand_id: CandidateId,
    ) -> f64 {
        let evolv = self
            .evolvability
            .get(&cand_id)
            .map_or(PRIOR_ALPHA / (PRIOR_ALPHA + PRIOR_BETA), |s| {
                s.posterior_evolvability
            });
        let Some(desc) = self.descriptors.get(&cand_id) else {
            return evolv;
        };
        let mut bonus = 0.0;
        if let Some(a) = anchor {
            if desc.mechanism_family != a.mechanism_family {
                bonus += 1.0;
            }
            if desc.direction != a.direction {
                bonus += 0.6;
            }
            if desc.diagnose != a.diagnose {
                bonus += 0.3;
            }
            if desc.cluster_id != a.cluster_id {
                bonus += 0.4;
            }
        } else {
            bonus += 0.5;
        }
        let stag = self
            .cluster_stagnation
            .get(&desc.cluster_id)
            .copied()
            .unwrap_or(0) as f64;
        (bonus + evolv) / (1.0 + 0.1 * stag)
    }
}

fn slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "none".to_owned()
    } else {
        out
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_evolvability_stepping_stone_beats_stagnant_optimum() {
        let mut space = StrategySpaceState::new();
        let optimum = CandidateId::new();
        let stepping = CandidateId::new();
        let opt_desc = StrategyDescriptor::new("local_opt", "tune", "greedy");
        let step_desc = StrategyDescriptor::new("novel_path", "restructure", "dp");

        // Optimum has been heavily branched with zero improvements.
        for _ in 0..8 {
            space.record_outcome(StrategyOutcome {
                parent_id: Some(optimum),
                child_id: CandidateId::new(),
                descriptor: opt_desc.clone(),
                improved: false,
                novel_niche: false,
                functioning: true,
            });
        }
        // Stepping stone has fewer attempts and high evolvability.
        space.record_outcome(StrategyOutcome {
            parent_id: Some(stepping),
            child_id: CandidateId::new(),
            descriptor: step_desc.clone(),
            improved: true,
            novel_niche: true,
            functioning: true,
        });

        let w_opt = space.dgm_evade_parent_weight(1.2, 1.0, 0.2, optimum, 1.0, 3.0);
        let w_step = space.dgm_evade_parent_weight(0.9, 1.0, 0.2, stepping, 1.0, 3.0);
        assert!(
            w_step > w_opt,
            "stepping stone should be rescued: step={w_step} vs opt={w_opt}"
        );
        assert!(
            space
                .saturated_clusters(4, 4)
                .contains(&opt_desc.cluster_id)
        );
    }

    #[test]
    fn complementary_selection_prefers_distinct_clusters() {
        let mut space = StrategySpaceState::new();
        let anchor = CandidateId::new();
        let same_cluster = CandidateId::new();
        let diff_family = CandidateId::new();
        let other_dir = CandidateId::new();
        let base = StrategyDescriptor::new("bottleneck", "tile", "simd");
        let same = StrategyDescriptor::new("bottleneck", "tile", "simd");
        let diff = StrategyDescriptor::new("memory", "cache", "memo");
        let alt = StrategyDescriptor::new("bottleneck", "unroll", "simd");

        space.record_outcome(StrategyOutcome {
            parent_id: None,
            child_id: anchor,
            descriptor: base,
            improved: true,
            novel_niche: true,
            functioning: true,
        });
        space.record_outcome(StrategyOutcome {
            parent_id: None,
            child_id: same_cluster,
            descriptor: same,
            improved: false,
            novel_niche: false,
            functioning: true,
        });
        space.record_outcome(StrategyOutcome {
            parent_id: None,
            child_id: diff_family,
            descriptor: diff,
            improved: true,
            novel_niche: true,
            functioning: true,
        });
        space.record_outcome(StrategyOutcome {
            parent_id: None,
            child_id: other_dir,
            descriptor: alt,
            improved: false,
            novel_niche: true,
            functioning: true,
        });

        let picks = space.select_complementary_inspirations(
            anchor,
            &[same_cluster, diff_family, other_dir],
            2,
        );
        assert_eq!(picks.len(), 2);
        assert_eq!(picks[0], diff_family);
        assert_eq!(picks[1], other_dir);
    }
}
