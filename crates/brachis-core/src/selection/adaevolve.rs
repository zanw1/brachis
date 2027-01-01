//! AdaEvolve per-island RMSProp EMA signal `G_t^(k)`, local intensity `I_t^(k)`, and UCB control.

use crate::model::IslandId;
use crate::selection::bandit::encode_f64_tagged;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Per-island adaptive state tracking accumulated improvement signal `G_t`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveIslandState {
    pub accumulated_signal: f64,
    pub best_score: f64,
    pub improvement_count: u64,
    pub total_evaluations: u64,
    pub decay: f64,
    pub epsilon: f64,
    pub intensity_min: f64,
    pub intensity_max: f64,
}

impl Default for AdaptiveIslandState {
    fn default() -> Self {
        Self {
            accumulated_signal: 0.0,
            best_score: f64::NEG_INFINITY,
            improvement_count: 0,
            total_evaluations: 0,
            decay: 0.9,
            epsilon: 1e-8,
            intensity_min: 0.1,
            intensity_max: 0.7,
        }
    }
}

impl AdaptiveIslandState {
    /// Creates a new island state with explicit hyperparameters.
    #[must_use]
    pub fn new(decay: f64, intensity_min: f64, intensity_max: f64) -> Self {
        let (imin, imax) = if intensity_min <= intensity_max {
            (intensity_min, intensity_max)
        } else {
            (intensity_max, intensity_min)
        };
        Self {
            decay: decay.clamp(0.0, 1.0),
            intensity_min: imin,
            intensity_max: imax,
            ..Self::default()
        }
    }

    fn apply_improvement(&mut self, fitness: f64, earned: bool) -> f64 {
        if !fitness.is_finite() || fitness <= self.best_score {
            return 0.0;
        }
        let norm = if self.best_score.is_infinite() {
            1.0
        } else {
            ((fitness - self.best_score) / (self.best_score.abs() + self.epsilon)).min(1.0)
        };
        self.best_score = fitness;
        if earned {
            self.improvement_count += 1;
        }
        self.accumulated_signal =
            self.decay * self.accumulated_signal + (1.0 - self.decay) * norm * norm;
        norm
    }

    /// Records a local evaluation on this island and returns normalized improvement `delta`.
    pub fn record_evaluation(&mut self, fitness: f64) -> f64 {
        self.total_evaluations += 1;
        self.apply_improvement(fitness, true)
    }
    /// Records an externally migrated improvement without incrementing earned counts.
    pub fn receive_external_improvement(&mut self, fitness: f64) -> f64 {
        self.apply_improvement(fitness, false)
    }
    /// Computes `I_t = I_min + (I_max - I_min) / (1 + sqrt(G_t + eps))`.
    #[must_use]
    pub fn search_intensity(&self) -> f64 {
        self.intensity_min
            + (self.intensity_max - self.intensity_min)
                / (1.0 + (self.accumulated_signal + self.epsilon).sqrt())
    }
    /// Improvement rate (`improvement_count / total_evaluations`).
    #[must_use]
    pub fn productivity(&self) -> f64 {
        if self.total_evaluations == 0 {
            0.0
        } else {
            self.improvement_count as f64 / self.total_evaluations as f64
        }
    }
    /// Resets accumulated counters for a newly spawned/recycled island.
    pub fn reset(&mut self) {
        self.accumulated_signal = 0.0;
        self.best_score = f64::NEG_INFINITY;
        self.improvement_count = 0;
        self.total_evaluations = 0;
    }
}

/// Multi-island AdaEvolve controller matching `MultiDimensionalAdapter` plus stagnation-driven
/// dynamic island spawning (`tau_spawn`) and Level-3 meta guidance (`tau_meta`).
#[derive(Debug, Clone)]
pub struct AdaEvolveController {
    states: Vec<AdaptiveIslandState>,
    raw_visits: Vec<u64>,
    decayed_rewards: Vec<f64>,
    decayed_visits: Vec<f64>,
    global_best_score: f64,
    ucb_exploration: f64,
    min_visits: u64,
    decay: f64,
    epsilon: f64,
    tau_spawn: f64,
    tau_meta: f64,
    spawn_window: usize,
    meta_window: usize,
    spawn_cooldown: u64,
    last_spawn_eval: Option<u64>,
    stagnation_steps: u64,
    recent_local_improvements: VecDeque<bool>,
    recent_global_improvements: VecDeque<bool>,
}

impl AdaEvolveController {
    /// Creates a controller with `num_islands` islands and default AdaEvolve hyperparameters.
    #[must_use]
    pub fn new(num_islands: usize, _seed: u64) -> Self {
        let (decay, n) = (0.9, num_islands.max(1));
        Self {
            states: (0..n)
                .map(|_| AdaptiveIslandState::new(decay, 0.1, 0.7))
                .collect(),
            raw_visits: vec![0; n],
            decayed_rewards: vec![0.0; n],
            decayed_visits: vec![0.0; n],
            global_best_score: f64::NEG_INFINITY,
            ucb_exploration: 1.41,
            min_visits: 3,
            decay,
            epsilon: 1e-8,
            tau_spawn: 0.02,
            tau_meta: 0.05,
            spawn_window: 15,
            meta_window: 10,
            spawn_cooldown: 20,
            last_spawn_eval: None,
            stagnation_steps: 0,
            recent_local_improvements: VecDeque::new(),
            recent_global_improvements: VecDeque::new(),
        }
    }

    // --- Encapsulated accessors & configuration mutators (C-STRUCT-PRIVATE) ---

    /// Returns per-island adaptive states.
    #[must_use]
    pub fn states(&self) -> &[AdaptiveIslandState] {
        &self.states
    }
    /// Mutably borrows per-island adaptive states.
    pub fn states_mut(&mut self) -> &mut [AdaptiveIslandState] {
        &mut self.states
    }
    /// Returns the adaptive state for `island_id`, if present.
    #[must_use]
    pub fn state(&self, island_id: IslandId) -> Option<&AdaptiveIslandState> {
        self.states.get(island_id.index())
    }
    /// Returns the number of tracked islands.
    #[must_use]
    pub fn island_count(&self) -> usize {
        self.states.len()
    }
    /// Returns raw per-island evaluation visit counts.
    #[must_use]
    pub fn raw_visits(&self) -> &[u64] {
        &self.raw_visits
    }
    /// Returns exponentially decayed per-island reward totals.
    #[must_use]
    pub fn decayed_rewards(&self) -> &[f64] {
        &self.decayed_rewards
    }
    /// Returns exponentially decayed per-island visit totals.
    #[must_use]
    pub fn decayed_visits(&self) -> &[f64] {
        &self.decayed_visits
    }
    /// Returns the highest finite score observed across all islands.
    #[must_use]
    pub const fn global_best_score(&self) -> f64 {
        self.global_best_score
    }
    /// Returns the UCB exploration constant.
    #[must_use]
    pub const fn ucb_exploration(&self) -> f64 {
        self.ucb_exploration
    }
    /// Returns the per-island warmup visit threshold.
    #[must_use]
    pub const fn min_visits(&self) -> u64 {
        self.min_visits
    }
    /// Returns the RMSProp / UCB exponential decay factor.
    #[must_use]
    pub const fn decay(&self) -> f64 {
        self.decay
    }
    /// Returns the numerical stability epsilon.
    #[must_use]
    pub const fn epsilon(&self) -> f64 {
        self.epsilon
    }
    /// Returns the dynamic island-spawning productivity threshold.
    #[must_use]
    pub const fn tau_spawn(&self) -> f64 {
        self.tau_spawn
    }
    /// Updates the dynamic island-spawning productivity threshold.
    pub fn set_tau_spawn(&mut self, value: f64) {
        if value.is_finite() {
            self.tau_spawn = value.max(0.0);
        }
    }
    /// Returns the Level-3 meta-guidance productivity threshold.
    #[must_use]
    pub const fn tau_meta(&self) -> f64 {
        self.tau_meta
    }
    /// Updates the Level-3 meta-guidance productivity threshold.
    pub fn set_tau_meta(&mut self, value: f64) {
        if value.is_finite() {
            self.tau_meta = value.max(0.0);
        }
    }
    /// Updates the minimum evaluation cooldown between dynamic island spawns.
    pub fn set_spawn_cooldown(&mut self, cooldown: u64) {
        self.spawn_cooldown = cooldown;
    }
    /// Updates the rolling evaluation window size for dynamic island spawning.
    pub fn set_spawn_window(&mut self, window: usize) {
        self.spawn_window = window.max(1);
    }
    /// Updates the rolling evaluation window size for Level-3 meta guidance.
    pub fn set_meta_window(&mut self, window: usize) {
        self.meta_window = window.max(1);
    }
    /// Returns consecutive local evaluations without a global best improvement.
    #[must_use]
    pub const fn stagnation_steps(&self) -> u64 {
        self.stagnation_steps
    }
    /// Records that a dynamic island spawn occurred at the current total evaluation count.
    pub fn record_spawn(&mut self) {
        let total_evals: u64 = self.states.iter().map(|s| s.total_evaluations).sum();
        self.last_spawn_eval = Some(total_evals);
    }

    /// Appends a new island dimension and returns its ID.
    pub fn add_island(&mut self) -> IslandId {
        let id = IslandId::new(self.states.len());
        self.states
            .push(AdaptiveIslandState::new(self.decay, 0.1, 0.7));
        self.raw_visits.push(0);
        self.decayed_rewards.push(0.0);
        self.decayed_visits.push(0.0);
        id
    }

    fn ensure_island(&mut self, idx: usize) {
        while self.states.len() <= idx {
            let _island = self.add_island();
        }
    }

    /// Records a local evaluation on `island_id`, returning the locally normalized delta.
    pub fn record_evaluation(&mut self, island_id: IslandId, fitness: f64) -> f64 {
        self.record_evaluation_anchored(island_id, fitness, None, true)
    }

    /// Records a local evaluation using uncapped `fitness` for per-island gradient `G_t` while
    /// anchoring global UCB normalization and `global_best_score` to verified champions only.
    pub fn record_evaluation_anchored(
        &mut self,
        island_id: IslandId,
        fitness: f64,
        champion_anchor: Option<f64>,
        allow_global_best_advance: bool,
    ) -> f64 {
        if !fitness.is_finite() {
            return 0.0;
        }
        let idx = island_id.index();
        self.ensure_island(idx);
        let local_best_before = self.states[idx].best_score;
        let global_best_before = self.global_best_score;
        let local_delta = self.states[idx].record_evaluation(fitness);
        self.raw_visits[idx] += 1;
        self.decayed_visits[idx] = self.decay * self.decayed_visits[idx] + 1.0;
        let local_improved = fitness > local_best_before;
        let norm_anchor = champion_anchor
            .filter(|v| v.is_finite())
            .unwrap_or(self.global_best_score);
        let global_improved = allow_global_best_advance && fitness > global_best_before;
        let global_delta = if local_improved {
            let gd = if norm_anchor.is_infinite() || local_best_before.is_infinite() {
                1.0
            } else {
                ((fitness - local_best_before) / (norm_anchor.abs() + self.epsilon)).clamp(0.0, 1.0)
            };
            if allow_global_best_advance {
                self.global_best_score = self.global_best_score.max(fitness);
            } else if let Some(anchor) = champion_anchor.filter(|v| v.is_finite()) {
                self.global_best_score = self.global_best_score.max(anchor);
            }
            gd
        } else {
            if let Some(anchor) = champion_anchor.filter(|v| v.is_finite()) {
                self.global_best_score = self.global_best_score.max(anchor);
            }
            0.0
        };
        self.decayed_rewards[idx] = self.decay * self.decayed_rewards[idx] + global_delta;

        if global_improved {
            self.stagnation_steps = 0;
        } else {
            self.stagnation_steps = self.stagnation_steps.saturating_add(1);
        }
        let sw = self.spawn_window.max(1);
        self.recent_local_improvements.push_back(local_improved);
        while self.recent_local_improvements.len() > sw {
            self.recent_local_improvements.pop_front();
        }
        let mw = self.meta_window.max(1);
        self.recent_global_improvements.push_back(global_improved);
        while self.recent_global_improvements.len() > mw {
            self.recent_global_improvements.pop_front();
        }
        local_delta
    }

    /// Records an external migration improvement without granting UCB credit.
    pub fn receive_external_improvement(&mut self, island_id: IslandId, fitness: f64) -> f64 {
        if !fitness.is_finite() {
            return 0.0;
        }
        let idx = island_id.index();
        self.ensure_island(idx);
        self.global_best_score = self.global_best_score.max(fitness);
        self.states[idx].receive_external_improvement(fitness)
    }

    /// Selects the next island enforcing `min_visits` warmup before UCB argmax.
    #[must_use]
    pub fn select_island(&self, total_iterations: u64) -> IslandId {
        let warmup = self.min_visits.max(1);
        for (idx, &v) in self.raw_visits.iter().enumerate() {
            if v < warmup {
                return IslandId::new(idx);
            }
        }
        let ucb = self.ucb_scores(total_iterations);
        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (idx, &score) in ucb.iter().enumerate() {
            if score > best_val {
                best_val = score;
                best_idx = idx;
            }
        }
        IslandId::new(best_idx)
    }

    /// Computes per-island DecayedMagnitudeUCB scores for `total_iterations` (matching SkyDiscover golden vectors).
    #[must_use]
    pub fn ucb_scores(&self, total_iterations: u64) -> Vec<f64> {
        let ln_n = ((total_iterations as f64) + 1.0).ln().max(0.0);
        (0..self.states.len())
            .map(|i| {
                let raw_v = self.raw_visits[i];
                if raw_v == 0 {
                    f64::INFINITY
                } else {
                    let avg = if self.decayed_visits[i] > 0.0 {
                        self.decayed_rewards[i] / self.decayed_visits[i]
                    } else {
                        0.0
                    };
                    avg + self.ucb_exploration * (ln_n / raw_v as f64).sqrt()
                }
            })
            .collect()
    }

    fn recent_local_productivity(&self) -> f64 {
        if self.recent_local_improvements.is_empty() {
            return self.global_productivity();
        }
        let wins = self
            .recent_local_improvements
            .iter()
            .filter(|&&b| b)
            .count();
        wins as f64 / self.recent_local_improvements.len() as f64
    }

    fn recent_global_productivity(&self) -> f64 {
        if self.recent_global_improvements.is_empty() {
            return self.global_productivity();
        }
        let wins = self
            .recent_global_improvements
            .iter()
            .filter(|&&b| b)
            .count();
        wins as f64 / self.recent_global_improvements.len() as f64
    }

    /// Returns true when cooldown has elapsed and either rolling island productivity falls at or
    /// below `tau_spawn` (over `spawn_window` evaluations) or all island signals and global
    /// productivity are at or below `tau_spawn`.
    #[must_use]
    pub fn should_spawn_island(&self) -> bool {
        let total_evals: u64 = self.states.iter().map(|s| s.total_evaluations).sum();
        if total_evals == 0 || self.states.is_empty() {
            return false;
        }
        if let Some(last) = self.last_spawn_eval
            && total_evals.saturating_sub(last) < self.spawn_cooldown
        {
            return false;
        }
        let window_stagnated = total_evals >= self.spawn_window as u64
            && self.recent_local_productivity() <= self.tau_spawn;
        let global_low = self.global_productivity() <= self.tau_spawn
            && self
                .states
                .iter()
                .all(|s| s.accumulated_signal <= self.tau_spawn);
        window_stagnated || global_low
    }

    /// Returns true when global stagnation or low recent improvement productivity warrants
    /// AdaEvolve Level-3 paradigm guidance.
    #[must_use]
    pub fn needs_meta_guidance(&self) -> bool {
        let total_evals: u64 = self.states.iter().map(|s| s.total_evaluations).sum();
        if total_evals == 0 || self.states.is_empty() {
            return false;
        }
        let window_stagnated = total_evals >= self.meta_window as u64
            && (self.stagnation_steps >= self.meta_window as u64
                || self.recent_global_productivity() <= self.tau_meta);
        let global_low = self.global_productivity() <= self.tau_meta
            && self
                .states
                .iter()
                .map(|s| s.accumulated_signal)
                .fold(0.0f64, f64::max)
                <= self.tau_meta;
        window_stagnated || global_low
    }

    /// Aggregate improvement rate across all islands (`1.0` before any evaluation).
    #[must_use]
    pub fn global_productivity(&self) -> f64 {
        let (imp, eval) = self.states.iter().fold((0u64, 0u64), |(i, e), s| {
            (i + s.improvement_count, e + s.total_evaluations)
        });
        if eval == 0 {
            1.0
        } else {
            imp as f64 / eval as f64
        }
    }

    /// Exports controller state as strict JSON (handling `-Infinity` `best_score`).
    #[must_use]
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
            "spawn_window": self.spawn_window, "meta_window": self.meta_window, "spawn_cooldown": self.spawn_cooldown,
            "last_spawn_eval": self.last_spawn_eval, "stagnation_steps": self.stagnation_steps,
            "recent_local_improvements": self.recent_local_improvements,
            "recent_global_improvements": self.recent_global_improvements,
        })
    }

    /// Restores controller state from a previously exported JSON payload.
    pub fn import_state(&mut self, value: &serde_json::Value) -> crate::error::Result<()> {
        let Some(obj) = value.as_object() else {
            return Err(crate::error::BrachisError::Validation(
                "adaevolve state must be a JSON object".to_owned(),
            ));
        };
        let decode_tagged = |v: &serde_json::Value, fallback: f64| -> f64 {
            if let Some(f) = v.as_f64() {
                return f;
            }
            match v.as_str() {
                Some("Infinity") => f64::INFINITY,
                Some("-Infinity") => f64::NEG_INFINITY,
                Some("NaN") => f64::NAN,
                _ => fallback,
            }
        };
        if let Some(arr) = obj.get("states").and_then(serde_json::Value::as_array)
            && !arr.is_empty()
        {
            let mut restored = Vec::with_capacity(arr.len());
            for item in arr {
                let mut st = AdaptiveIslandState::default();
                if let Some(m) = item.as_object() {
                    if let Some(v) = m.get("accumulated_signal") {
                        st.accumulated_signal = decode_tagged(v, 0.0).max(0.0);
                    }
                    if let Some(v) = m.get("best_score") {
                        st.best_score = decode_tagged(v, f64::NEG_INFINITY);
                    }
                    if let Some(v) = m
                        .get("improvement_count")
                        .and_then(serde_json::Value::as_u64)
                    {
                        st.improvement_count = v;
                    }
                    if let Some(v) = m
                        .get("total_evaluations")
                        .and_then(serde_json::Value::as_u64)
                    {
                        st.total_evaluations = v;
                    }
                    if let Some(v) = m.get("decay").and_then(serde_json::Value::as_f64) {
                        st.decay = v.clamp(0.0, 1.0);
                    }
                    if let Some(v) = m.get("epsilon").and_then(serde_json::Value::as_f64) {
                        st.epsilon = v.max(1e-12);
                    }
                    if let Some(v) = m.get("intensity_min").and_then(serde_json::Value::as_f64) {
                        st.intensity_min = v;
                    }
                    if let Some(v) = m.get("intensity_max").and_then(serde_json::Value::as_f64) {
                        st.intensity_max = v;
                    }
                }
                restored.push(st);
            }
            let n = restored.len();
            self.states = restored;
            self.raw_visits = obj
                .get("raw_visits")
                .and_then(serde_json::Value::as_array)
                .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0)).collect())
                .unwrap_or_else(|| vec![0; n]);
            self.raw_visits.resize(n, 0);
            self.decayed_rewards = obj
                .get("decayed_rewards")
                .and_then(serde_json::Value::as_array)
                .map(|a| a.iter().map(|v| decode_tagged(v, 0.0)).collect())
                .unwrap_or_else(|| vec![0.0; n]);
            self.decayed_rewards.resize(n, 0.0);
            self.decayed_visits = obj
                .get("decayed_visits")
                .and_then(serde_json::Value::as_array)
                .map(|a| a.iter().map(|v| decode_tagged(v, 0.0)).collect())
                .unwrap_or_else(|| vec![0.0; n]);
            self.decayed_visits.resize(n, 0.0);
        }
        if let Some(v) = obj.get("global_best_score") {
            self.global_best_score = decode_tagged(v, f64::NEG_INFINITY);
        }
        if let Some(v) = obj
            .get("ucb_exploration")
            .and_then(serde_json::Value::as_f64)
        {
            self.ucb_exploration = v;
        }
        if let Some(v) = obj.get("min_visits").and_then(serde_json::Value::as_u64) {
            self.min_visits = v;
        }
        if let Some(v) = obj.get("decay").and_then(serde_json::Value::as_f64) {
            self.decay = v.clamp(0.0, 1.0);
        }
        if let Some(v) = obj.get("epsilon").and_then(serde_json::Value::as_f64) {
            self.epsilon = v.max(1e-12);
        }
        if let Some(v) = obj.get("tau_spawn").and_then(serde_json::Value::as_f64) {
            self.tau_spawn = v;
        }
        if let Some(v) = obj.get("tau_meta").and_then(serde_json::Value::as_f64) {
            self.tau_meta = v;
        }
        if let Some(v) = obj.get("spawn_window").and_then(serde_json::Value::as_u64) {
            self.spawn_window = (v as usize).max(1);
        }
        if let Some(v) = obj.get("meta_window").and_then(serde_json::Value::as_u64) {
            self.meta_window = (v as usize).max(1);
        }
        if let Some(v) = obj
            .get("spawn_cooldown")
            .and_then(serde_json::Value::as_u64)
        {
            self.spawn_cooldown = v;
        }
        if let Some(v) = obj.get("last_spawn_eval") {
            self.last_spawn_eval = v.as_u64();
        }
        if let Some(v) = obj
            .get("stagnation_steps")
            .and_then(serde_json::Value::as_u64)
        {
            self.stagnation_steps = v;
        }
        if let Some(arr) = obj
            .get("recent_local_improvements")
            .and_then(serde_json::Value::as_array)
        {
            self.recent_local_improvements =
                arr.iter().filter_map(serde_json::Value::as_bool).collect();
        }
        if let Some(arr) = obj
            .get("recent_global_improvements")
            .and_then(serde_json::Value::as_array)
        {
            self.recent_global_improvements =
                arr.iter().filter_map(serde_json::Value::as_bool).collect();
        }
        Ok(())
    }
}

/// Single paradigm guidance entry tracked inside [`AdaParadigmPool`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaParadigmEntry {
    /// Short stable paradigm identifier.
    pub idea: String,
    /// Iteration at which this paradigm was inserted.
    pub inserted_at_iter: u64,
    /// Remaining attempts before expiry.
    pub remaining_uses: u32,
    /// Whether this paradigm produced a verified improvement.
    pub succeeded: bool,
    /// Optional numeric outcome score recorded when tried.
    pub last_score: Option<f64>,
}

/// Serializable paradigm pool replacing process-local in-memory state in `brachis-llm`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaParadigmPool {
    /// Entries queued or recently evaluated for Level-3 guidance.
    pub entries: Vec<AdaParadigmEntry>,
    /// Minimum iterations between consecutive Level-3 paradigm generations.
    pub cooldown_iters: u64,
    /// Maximum age (in iterations) before an unused entry expires.
    pub ttl_iters: u64,
    /// Last iteration at which guidance was issued or refreshed.
    pub last_refresh_iter: Option<u64>,
}

impl Default for AdaParadigmPool {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            cooldown_iters: 4,
            ttl_iters: 24,
            last_refresh_iter: None,
        }
    }
}

impl AdaParadigmPool {
    /// Creates an empty paradigm pool with default TTL and cooldown bounds.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when cooldown has elapsed since the previous refresh.
    #[must_use]
    pub fn can_refresh(&self, current_iter: u64) -> bool {
        self.last_refresh_iter
            .is_none_or(|prev| current_iter.saturating_sub(prev) >= self.cooldown_iters)
    }

    /// Drops expired or exhausted paradigm entries.
    pub fn prune_expired(&mut self, current_iter: u64) {
        let ttl = self.ttl_iters;
        self.entries.retain(|e| {
            e.remaining_uses > 0 && current_iter.saturating_sub(e.inserted_at_iter) <= ttl
        });
    }

    /// Enqueues a new paradigm idea (deduplicated case-insensitively) and stamps cooldown.
    pub fn enqueue(&mut self, idea: impl Into<String>, current_iter: u64, max_uses: u32) {
        let cleaned = idea.into().trim().to_owned();
        if cleaned.is_empty() {
            return;
        }
        self.prune_expired(current_iter);
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.idea.eq_ignore_ascii_case(&cleaned))
        {
            existing.remaining_uses = existing.remaining_uses.max(max_uses.max(1));
            existing.inserted_at_iter = current_iter;
        } else {
            self.entries.push(AdaParadigmEntry {
                idea: cleaned,
                inserted_at_iter: current_iter,
                remaining_uses: max_uses.max(1),
                succeeded: false,
                last_score: None,
            });
        }
        while self.entries.len() > 16 {
            self.entries.remove(0);
        }
        self.last_refresh_iter = Some(current_iter);
    }

    /// Selects the highest-priority active paradigm idea without consuming it.
    #[must_use]
    pub fn active_idea(&self, current_iter: u64) -> Option<&str> {
        let ttl = self.ttl_iters;
        self.entries
            .iter()
            .rev()
            .find(|e| {
                e.remaining_uses > 0 && current_iter.saturating_sub(e.inserted_at_iter) <= ttl
            })
            .map(|e| e.idea.as_str())
    }

    /// Records an attempt result against an existing paradigm entry.
    pub fn record_outcome(&mut self, idea: &str, improved: bool, score: Option<f64>) {
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|e| e.idea.eq_ignore_ascii_case(idea.trim()))
        {
            entry.remaining_uses = entry.remaining_uses.saturating_sub(1);
            entry.succeeded |= improved;
            if let Some(s) = score.filter(|v| v.is_finite()) {
                entry.last_score = Some(s);
            }
        }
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
