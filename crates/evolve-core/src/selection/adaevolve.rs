//! AdaEvolve per-island RMSProp EMA signal `G_t^(k)`, local intensity `I_t^(k)`, and UCB control.

use std::collections::BTreeMap;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use crate::model::{AdaptiveSignal, IslandId};
use crate::selection::bandit::encode_f64_tagged;

/// Per-island adaptive state tracking accumulated improvement signal `G_t`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveIslandState {
    pub accumulated_signal: f64, pub best_score: f64,
    pub improvement_count: u64, pub total_evaluations: u64,
    pub decay: f64, pub epsilon: f64, pub intensity_min: f64, pub intensity_max: f64,
}

impl Default for AdaptiveIslandState {
    fn default() -> Self {
        Self { accumulated_signal: 0.0, best_score: f64::NEG_INFINITY, improvement_count: 0, total_evaluations: 0, decay: 0.9, epsilon: 1e-8, intensity_min: 0.1, intensity_max: 0.7 }
    }
}

impl AdaptiveIslandState {
    /// Creates a new island state with explicit hyperparameters.
    pub fn new(decay: f64, intensity_min: f64, intensity_max: f64) -> Self {
        let (imin, imax) = if intensity_min <= intensity_max { (intensity_min, intensity_max) } else { (intensity_max, intensity_min) };
        Self { decay: decay.clamp(0.0, 1.0), intensity_min: imin, intensity_max: imax, ..Self::default() }
    }

    fn apply_improvement(&mut self, fitness: f64, earned: bool) -> f64 {
        if !fitness.is_finite() || fitness <= self.best_score { return 0.0; }
        let norm = if self.best_score.is_infinite() { 1.0 } else { ((fitness - self.best_score) / (self.best_score.abs() + self.epsilon)).min(1.0) };
        self.best_score = fitness;
        if earned { self.improvement_count += 1; }
        self.accumulated_signal = self.decay * self.accumulated_signal + (1.0 - self.decay) * norm * norm;
        norm
    }

    /// Records a local evaluation on this island and returns normalized improvement `delta`.
    pub fn record_evaluation(&mut self, fitness: f64) -> f64 { self.total_evaluations += 1; self.apply_improvement(fitness, true) }
    /// Records an externally migrated improvement without incrementing earned counts.
    pub fn receive_external_improvement(&mut self, fitness: f64) -> f64 { self.apply_improvement(fitness, false) }
    /// Computes `I_t = I_min + (I_max - I_min) / (1 + sqrt(G_t + eps))`.
    pub fn search_intensity(&self) -> f64 { self.intensity_min + (self.intensity_max - self.intensity_min) / (1.0 + (self.accumulated_signal + self.epsilon).sqrt()) }
    /// Improvement rate (`improvement_count / total_evaluations`).
    pub fn productivity(&self) -> f64 { if self.total_evaluations == 0 { 0.0 } else { self.improvement_count as f64 / self.total_evaluations as f64 } }
    /// Resets accumulated counters for a newly spawned/recycled island.
    pub fn reset(&mut self) { self.accumulated_signal = 0.0; self.best_score = f64::NEG_INFINITY; self.improvement_count = 0; self.total_evaluations = 0; }
}

/// Multi-island AdaEvolve controller matching `MultiDimensionalAdapter` plus `tau_S` and `tau_M`.
#[derive(Debug, Clone)]
pub struct AdaEvolveController {
    pub states: Vec<AdaptiveIslandState>, pub raw_visits: Vec<u64>,
    pub decayed_rewards: Vec<f64>, pub decayed_visits: Vec<f64>,
    pub global_best_score: f64, pub ucb_exploration: f64, pub min_visits: u64,
    pub decay: f64, pub epsilon: f64, pub tau_spawn: f64, pub tau_meta: f64,
    rng: ChaCha8Rng,
}

impl AdaEvolveController {
    /// Creates a controller with `num_islands` islands and default AdaEvolve hyperparameters.
    pub fn new(num_islands: usize, seed: u64) -> Self {
        let (decay, n) = (0.9, num_islands.max(1));
        Self {
            states: (0..n).map(|_| AdaptiveIslandState::new(decay, 0.1, 0.7)).collect(),
            raw_visits: vec![0; n], decayed_rewards: vec![0.0; n], decayed_visits: vec![0.0; n],
            global_best_score: f64::NEG_INFINITY, ucb_exploration: 1.41, min_visits: 3, decay, epsilon: 1e-8,
            tau_spawn: 0.01, tau_meta: 0.05, rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Appends a new island dimension and returns its ID.
    pub fn add_island(&mut self) -> IslandId {
        let id = IslandId::new(self.states.len());
        self.states.push(AdaptiveIslandState::new(self.decay, 0.1, 0.7));
        self.raw_visits.push(0); self.decayed_rewards.push(0.0); self.decayed_visits.push(0.0);
        id
    }

    fn ensure_island(&mut self, idx: usize) { while self.states.len() <= idx { let _ = self.add_island(); } }

    /// Records a local evaluation on `island_id`, returning the locally normalized delta.
    pub fn record_evaluation(&mut self, island_id: IslandId, fitness: f64) -> f64 {
        if !fitness.is_finite() { return 0.0; }
        let idx = island_id.index();
        self.ensure_island(idx);
        let local_best_before = self.states[idx].best_score;
        let local_delta = self.states[idx].record_evaluation(fitness);
        self.raw_visits[idx] += 1;
        self.decayed_visits[idx] = self.decay * self.decayed_visits[idx] + 1.0;
        let global_delta = if fitness > local_best_before {
            let gd = if self.global_best_score.is_infinite() { 1.0 } else { ((fitness - local_best_before) / (self.global_best_score.abs() + self.epsilon)).min(1.0) };
            self.global_best_score = self.global_best_score.max(fitness); gd
        } else { 0.0 };
        self.decayed_rewards[idx] = self.decay * self.decayed_rewards[idx] + global_delta;
        local_delta
    }

    /// Records an external migration improvement without granting UCB credit.
    pub fn receive_external_improvement(&mut self, island_id: IslandId, fitness: f64) -> f64 {
        if !fitness.is_finite() { return 0.0; }
        let idx = island_id.index();
        self.ensure_island(idx);
        self.global_best_score = self.global_best_score.max(fitness);
        self.states[idx].receive_external_improvement(fitness)
    }

    /// Computes per-island DecayedMagnitudeUCB scores for `total_iterations`.
    pub fn ucb_scores(&self, total_iterations: u64) -> Vec<f64> {
        let ln_n = ((total_iterations as f64) + 1.0).ln().max(0.0);
        (0..self.states.len()).map(|i| {
            let raw_v = self.raw_visits[i];
            if raw_v == 0 { f64::INFINITY } else {
                let avg = if self.decayed_visits[i] > 0.0 { self.decayed_rewards[i] / self.decayed_visits[i] } else { 0.0 };
                avg + self.ucb_exploration * (ln_n / raw_v as f64).sqrt()
            }
        }).collect()
    }

    /// Selects the next island using underexplored warmup followed by DecayedMagnitudeUCB.
    pub fn select_island(&mut self, total_iterations: u64) -> IslandId {
        let under: Vec<usize> = (0..self.states.len()).filter(|&i| self.raw_visits[i] < self.min_visits).collect();
        if !under.is_empty() { return IslandId::new(under[self.rng.random_range(0..under.len())]); }
        let (best_idx, _) = self.ucb_scores(total_iterations).into_iter().enumerate().fold((0, f64::NEG_INFINITY), |acc, x| if x.1 > acc.1 { x } else { acc });
        IslandId::new(best_idx)
    }

    /// Returns true when every island's `G_t^(k) <= tau_spawn`.
    pub fn should_spawn_island(&self) -> bool { !self.states.is_empty() && self.states.iter().all(|s| s.accumulated_signal <= self.tau_spawn) }
    /// Returns true when global improvement momentum falls at or below `tau_meta`.
    pub fn needs_meta_guidance(&self) -> bool { !self.states.is_empty() && self.states.iter().map(|s| s.accumulated_signal).fold(0.0f64, f64::max) <= self.tau_meta }
    /// Aggregate improvement rate across all islands (`1.0` before any evaluation).
    pub fn global_productivity(&self) -> f64 {
        let (imp, eval) = self.states.iter().fold((0u64, 0u64), |(i, e), s| (i + s.improvement_count, e + s.total_evaluations));
        if eval == 0 { 1.0 } else { imp as f64 / eval as f64 }
    }

    /// Builds an [`AdaptiveSignal`] snapshot targeting `island_id`.
    pub fn to_signal(&self, island_id: IslandId, iteration: u64, diversity: f64) -> AdaptiveSignal {
        let state = self.states.get(island_id.index());
        let mut metadata = BTreeMap::new();
        metadata.insert("accumulated_signal_g".into(), state.map_or(0.0, |s| s.accumulated_signal));
        metadata.insert("tau_spawn".into(), self.tau_spawn);
        metadata.insert("tau_meta".into(), self.tau_meta);
        metadata.insert("needs_meta_guidance".into(), if self.needs_meta_guidance() { 1.0 } else { 0.0 });
        AdaptiveSignal {
            island_id: Some(island_id), iteration,
            improvement_rate: state.map_or(0.0, AdaptiveIslandState::productivity),
            global_progress: self.global_productivity(), diversity, stagnation_steps: 0,
            exploration_temperature: state.map_or(0.5, AdaptiveIslandState::search_intensity),
            migration_urgency: if self.should_spawn_island() { 1.0 } else { 0.0 }, metadata,
        }
    }

    /// Exports controller state as strict JSON (handling `-Infinity` `best_score`).
    pub fn export_state(&self) -> serde_json::Value {
        let states_json: Vec<serde_json::Value> = self.states.iter().map(|s| serde_json::json!({
            "accumulated_signal": encode_f64_tagged(s.accumulated_signal), "best_score": encode_f64_tagged(s.best_score),
            "improvement_count": s.improvement_count, "total_evaluations": s.total_evaluations,
            "decay": s.decay, "epsilon": s.epsilon, "intensity_min": s.intensity_min, "intensity_max": s.intensity_max,
        })).collect();
        serde_json::json!({
            "states": states_json, "raw_visits": self.raw_visits, "decayed_rewards": self.decayed_rewards, "decayed_visits": self.decayed_visits,
            "global_best_score": encode_f64_tagged(self.global_best_score), "ucb_exploration": self.ucb_exploration,
            "min_visits": self.min_visits, "decay": self.decay, "epsilon": self.epsilon, "tau_spawn": self.tau_spawn, "tau_meta": self.tau_meta,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_migration_skips_ucb_credit() {
        let mut ctrl = AdaEvolveController::new(2, 7);
        assert!((ctrl.record_evaluation(IslandId::new(0), 10.0) - 1.0).abs() < 1e-12);
        let (rb, vb) = (ctrl.decayed_rewards.clone(), ctrl.raw_visits.clone());
        let _ = ctrl.receive_external_improvement(IslandId::new(1), 15.0);
        assert_eq!(ctrl.decayed_rewards, rb);
        assert_eq!(ctrl.raw_visits, vb);
        assert!((ctrl.global_best_score - 15.0).abs() < 1e-12);
        assert!((ctrl.states[1].best_score - 15.0).abs() < 1e-12);
    }
}
