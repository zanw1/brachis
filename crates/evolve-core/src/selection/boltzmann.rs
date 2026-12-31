//! Adaptive Boltzmann parent selection with scale-invariant lineage `sample_weight`
//! momentum and 60%/40% elite-vs-exploration tournament sampling.

use std::collections::{BTreeMap, VecDeque};

use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::model::CandidateId;

/// Upper bound on tracked lineage weights to keep persisted JSON compact.
const MAX_LINEAGE_WEIGHTS: usize = 256;
/// Sliding window of recent relative score improvements for temperature adaptation.
const RECENT_DELTA_WINDOW: usize = 16;

/// Persistent state for adaptive Boltzmann selection with lineage momentum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BoltzmannSelectorState {
    pub initial_temperature: f64,
    pub min_temperature: f64,
    pub max_temperature: f64,
    pub current_temperature: f64,
    pub sampling_weight_power: f64,
    pub elite_ratio: f64,
    pub lineage_weights: BTreeMap<String, f64>,
    pub recent_rel_deltas: VecDeque<f64>,
}

impl Default for BoltzmannSelectorState {
    fn default() -> Self {
        Self::new(1.0, 1.0)
    }
}

impl BoltzmannSelectorState {
    /// Creates a new Boltzmann selector state with given initial temperature and lineage exponent.
    #[must_use]
    pub fn new(initial_temperature: f64, sampling_weight_power: f64) -> Self {
        let init_temp = if initial_temperature.is_finite() && initial_temperature > 0.0 {
            initial_temperature.clamp(0.15, 4.0)
        } else {
            1.0
        };
        let power = if sampling_weight_power.is_finite() {
            sampling_weight_power.clamp(0.0, 3.0)
        } else {
            1.0
        };
        Self {
            initial_temperature: init_temp,
            min_temperature: 0.15,
            max_temperature: 4.0,
            current_temperature: init_temp,
            sampling_weight_power: power,
            elite_ratio: 0.60,
            lineage_weights: BTreeMap::new(),
            recent_rel_deltas: VecDeque::with_capacity(RECENT_DELTA_WINDOW),
        }
    }

    /// Returns the lineage momentum weight for `candidate_id` (defaulting to `1.0`).
    #[must_use]
    pub fn lineage_weight(&self, candidate_id: CandidateId) -> f64 {
        self.lineage_weights
            .get(&candidate_id.to_string())
            .copied()
            .filter(|w| w.is_finite() && *w > 0.0)
            .unwrap_or(1.0)
    }

    /// Updates lineage `sample_weight` momentum using scale-invariant relative improvement
    /// (`(child - parent) / max(|parent|, 1.0)`) and smoothly adapts Boltzmann temperature.
    pub fn update_lineage_weight(
        &mut self,
        child_id: CandidateId,
        parent_id: Option<CandidateId>,
        child_score: f64,
        parent_score: Option<f64>,
        iteration: u64,
        max_iterations: u64,
    ) -> f64 {
        let w_parent = parent_id.map_or(1.0, |pid| self.lineage_weight(pid));
        let rel_delta = match parent_score {
            Some(ps) if ps.is_finite() && child_score.is_finite() => {
                let denom = ps.abs().max(1.0);
                ((child_score - ps) / denom).clamp(-1.0, 2.0)
            }
            _ => 0.0,
        };
        let progress = (iteration as f64 / max_iterations.max(1) as f64).clamp(0.0, 1.0);
        let decay = (1.0 - progress).clamp(0.15, 1.0);
        let improve_bonus = if rel_delta > 0.005 { 0.35 } else { 0.0 };
        let w_child = (w_parent + 3.0 * rel_delta * decay + improve_bonus).clamp(0.1, 20.0);

        self.lineage_weights.insert(child_id.to_string(), w_child);
        self.prune_lineage_weights();

        if self.recent_rel_deltas.len() >= RECENT_DELTA_WINDOW {
            self.recent_rel_deltas.pop_front();
        }
        self.recent_rel_deltas.push_back(rel_delta);

        // Smoothly cool temperature when recent improvements are strong, warm when stalling.
        let mean_pos_gain = if self.recent_rel_deltas.is_empty() {
            0.0
        } else {
            self.recent_rel_deltas
                .iter()
                .map(|&d| d.max(0.0))
                .sum::<f64>()
                / self.recent_rel_deltas.len() as f64
        };
        let target_temp = if mean_pos_gain > 0.02 {
            (self.initial_temperature * 0.65).max(self.min_temperature)
        } else if mean_pos_gain < 0.002 && self.recent_rel_deltas.len() >= 4 {
            (self.initial_temperature * 1.65).min(self.max_temperature)
        } else {
            self.initial_temperature
        };
        self.current_temperature = (0.75 * self.current_temperature + 0.25 * target_temp)
            .clamp(self.min_temperature, self.max_temperature);
        w_child
    }

    /// Sets the live sampling temperature clamped to `[min_temperature, max_temperature]`.
    pub fn set_temperature(&mut self, temp: f64) {
        if temp.is_finite() {
            self.current_temperature = temp.clamp(self.min_temperature, self.max_temperature);
        }
    }

    /// Computes effective sampling temperature combining diversity adaptation and stagnation boost.
    #[must_use]
    pub fn effective_temperature(&self, diversity: f64, stagnation_steps: u64) -> f64 {
        let div = if diversity.is_finite() {
            diversity.clamp(0.0, 1.0)
        } else {
            0.5
        };
        // Low diversity warms temperature (explore); high diversity cools it (exploit).
        let diversity_factor = 1.4 - 0.8 * div;
        let stagnation_mult = if stagnation_steps >= 16 {
            4.0
        } else if stagnation_steps >= 8 {
            2.0
        } else if stagnation_steps >= 4 {
            1.5
        } else {
            1.0
        };
        (self.current_temperature * diversity_factor * stagnation_mult)
            .clamp(self.min_temperature, self.max_temperature)
    }

    /// Samples a parent index from `scores` (assumed sorted descending by rank/fitness) using
    /// a 60% elite / 40% non-elite tournament and MAD-normalized Boltzmann softmax
    /// weighted by lineage momentum and inverse offspring pressure.
    pub fn select_index(
        &self,
        scores: &[f64],
        candidate_ids: &[CandidateId],
        offspring_counts: &[u64],
        diversity: f64,
        stagnation_steps: u64,
        rng: &mut ChaCha8Rng,
    ) -> usize {
        let n = scores.len();
        if n <= 1 {
            return 0;
        }
        let temp = self.effective_temperature(diversity, stagnation_steps);

        // 60% elite / 40% exploration pool partition when enough candidates exist.
        let (pool_start, pool_end) = if n >= 4 {
            let elite_end = ((n as f64 * self.elite_ratio).ceil() as usize).clamp(1, n - 1);
            if rng.random::<f64>() < self.elite_ratio {
                (0, elite_end)
            } else {
                (elite_end, n)
            }
        } else {
            (0, n)
        };

        let pool_scores = &scores[pool_start..pool_end];
        let scale = robust_mad_scale(pool_scores);
        let max_score = pool_scores
            .iter()
            .copied()
            .filter(|s| s.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        let anchor = if max_score.is_finite() {
            max_score
        } else {
            0.0
        };

        let mut weights = Vec::with_capacity(pool_end - pool_start);
        for idx in pool_start..pool_end {
            let s = if scores[idx].is_finite() {
                scores[idx]
            } else {
                anchor - 5.0 * scale
            };
            let z = ((s - anchor) / scale).clamp(-12.0, 0.0);
            let boltz = (z / temp).exp();
            let lineage = self
                .lineage_weight(candidate_ids[idx])
                .powf(self.sampling_weight_power);
            let offspring_penalty = 1.0 / (1.0 + 0.25 * offspring_counts[idx] as f64);
            let w = (boltz * lineage * offspring_penalty).max(1e-9);
            weights.push(if w.is_finite() { w } else { 1e-9 });
        }

        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 || !sum.is_finite() {
            return pool_start + rng.random_range(0..(pool_end - pool_start));
        }
        let mut target = rng.random::<f64>() * sum;
        for (offset, &w) in weights.iter().enumerate() {
            target -= w;
            if target <= 0.0 {
                return pool_start + offset;
            }
        }
        pool_end - 1
    }

    fn prune_lineage_weights(&mut self) {
        while self.lineage_weights.len() > MAX_LINEAGE_WEIGHTS {
            let lowest = self
                .lineage_weights
                .iter()
                .min_by(|a, b| a.1.total_cmp(b.1).then_with(|| a.0.cmp(b.0)))
                .map(|(k, _)| k.clone());
            if let Some(key) = lowest {
                self.lineage_weights.remove(&key);
            } else {
                break;
            }
        }
    }
}

fn robust_mad_scale(values: &[f64]) -> f64 {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() <= 1 {
        return 1.0;
    }
    finite.sort_by(f64::total_cmp);
    let mid = finite.len() / 2;
    let median = if finite.len() % 2 == 1 {
        finite[mid]
    } else {
        0.5 * (finite[mid - 1] + finite[mid])
    };
    let mut dev: Vec<f64> = finite.iter().map(|&v| (v - median).abs()).collect();
    dev.sort_by(f64::total_cmp);
    let mad = if dev.len() % 2 == 1 {
        dev[mid]
    } else {
        0.5 * (dev[mid - 1] + dev[mid])
    };
    if mad > 1e-6 {
        mad
    } else {
        let span = (finite[finite.len() - 1] - finite[0]).abs();
        (span * 0.25).max(1e-3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn lineage_weight_rewards_relative_improvement_scale_invariantly() {
        let mut st = BoltzmannSelectorState::default();
        let parent = CandidateId::new();
        let good = CandidateId::new();
        let bad = CandidateId::new();

        // Works identically on negative latency scores (-100ms -> -80ms is +20% relative gain).
        let w_good = st.update_lineage_weight(good, Some(parent), -80.0, Some(-100.0), 5, 100);
        let w_bad = st.update_lineage_weight(bad, Some(parent), -120.0, Some(-100.0), 5, 100);
        assert!(w_good > 1.5, "expected positive momentum, got {w_good}");
        assert!(w_bad < 1.0, "expected negative momentum, got {w_bad}");
        assert!(st.effective_temperature(0.2, 10) > st.effective_temperature(0.8, 0));
    }

    #[test]
    fn boltzmann_select_prefers_high_fitness_and_lineage_momentum() {
        let mut st = BoltzmannSelectorState::new(0.4, 1.0);
        let ids: Vec<CandidateId> = (0..5).map(|_| CandidateId::new()).collect();
        st.lineage_weights.insert(ids[0].to_string(), 4.0);
        let scores = [100.0, 90.0, 80.0, 50.0, 10.0];
        let offspring = [0, 0, 0, 0, 0];
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut top_hits = 0usize;
        let mut non_elite_hits = 0usize;
        for _ in 0..200 {
            let idx = st.select_index(&scores, &ids, &offspring, 0.5, 0, &mut rng);
            if idx == 0 {
                top_hits += 1;
            }
            if idx >= 3 {
                non_elite_hits += 1;
            }
        }
        assert!(top_hits > 60, "expected strong elite focus, got {top_hits}");
        assert!(
            non_elite_hits > 20,
            "expected non-elite tournament exploration, got {non_elite_hits}"
        );
    }
}
