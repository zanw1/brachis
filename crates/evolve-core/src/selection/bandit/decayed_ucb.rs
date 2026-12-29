//! AdaEvolve `DecayedMagnitudeUcb` scheduler normalized by global best fitness.

use rand::RngExt;
use serde_json::Value;

use super::codec::{BanditStateCodec, decode_f64, decode_f64_vec};
use super::core::BanditCore;
use crate::error::Result;
use crate::model::{AdaptiveSignal, ArmOutcome};
use crate::traits::ArmScheduler;

/// AdaEvolve `DecayedMagnitudeUcb` implementing `ArmScheduler<ArmId>` normalized by `f*_global`.
#[derive(Debug, Clone)]
pub struct DecayedMagnitudeUcb<ArmId> {
    core: BanditCore<ArmId>,
    raw_visits: Vec<u64>,
    decayed_rewards: Vec<f64>,
    decayed_visits: Vec<f64>,
    best_per_arm: Vec<f64>,
    global_best_score: f64,
    decay: f64,
    ucb_exploration: f64,
    min_visits: u64,
    epsilon: f64,
}
impl_deref_core!(DecayedMagnitudeUcb);

impl<ArmId: Clone + Eq + Send + Sync> DecayedMagnitudeUcb<ArmId> {
    /// Creates a decayed-magnitude UCB scheduler across `arms`.
    #[must_use]
    pub fn new(
        arms: Vec<ArmId>,
        decay: f64,
        ucb_exploration: f64,
        min_visits: u64,
        seed: u64,
    ) -> Self {
        let n = arms.len();
        Self {
            core: BanditCore::new(arms, Vec::new(), 0.0, 0.0, seed),
            raw_visits: vec![0; n],
            decayed_rewards: vec![0.0; n],
            decayed_visits: vec![0.0; n],
            best_per_arm: vec![f64::NEG_INFINITY; n],
            global_best_score: f64::NEG_INFINITY,
            decay: decay.clamp(0.0, 1.0),
            ucb_exploration,
            min_visits,
            epsilon: 1e-8,
        }
    }

    /// Returns raw per-arm visit counts.
    #[must_use]
    pub fn raw_visits(&self) -> &[u64] {
        &self.raw_visits
    }
    /// Returns exponentially decayed per-arm reward totals.
    #[must_use]
    pub fn decayed_rewards(&self) -> &[f64] {
        &self.decayed_rewards
    }
    /// Returns exponentially decayed per-arm visit counts.
    #[must_use]
    pub fn decayed_visits(&self) -> &[f64] {
        &self.decayed_visits
    }
    /// Returns best valid score observed on each arm.
    #[must_use]
    pub fn best_per_arm(&self) -> &[f64] {
        &self.best_per_arm
    }
    /// Returns global best valid score observed across all arms.
    #[must_use]
    pub const fn global_best_score(&self) -> f64 {
        self.global_best_score
    }
}

impl<ArmId: Clone + Eq + Send + Sync> ArmScheduler<ArmId> for DecayedMagnitudeUcb<ArmId> {
    fn select_arm(&mut self, available: &[ArmId], signal: &AdaptiveSignal) -> Result<ArmId> {
        self.core.fill_available_idx(available)?;
        let sc = &mut self.core.scratch;
        sc.unseen.clear();
        for &i in &sc.idx {
            if self.raw_visits[i] < self.min_visits {
                sc.unseen.push(i);
            }
        }
        if !sc.unseen.is_empty() {
            return Ok(
                self.core.arms[sc.unseen[self.core.rng.random_range(0..sc.unseen.len())]].clone(),
            );
        }
        let ln_n = ((signal.iteration as f64) + 1.0).ln().max(0.0);
        let (mut best_i, mut best_u) = (sc.idx[0], f64::NEG_INFINITY);
        for &i in &sc.idx {
            let avg = if self.decayed_visits[i] > 0.0 {
                self.decayed_rewards[i] / self.decayed_visits[i]
            } else {
                0.0
            };
            let u = avg + self.ucb_exploration * (ln_n / self.raw_visits[i].max(1) as f64).sqrt();
            if u > best_u {
                best_u = u;
                best_i = i;
            }
        }
        Ok(self.core.arms[best_i].clone())
    }

    fn update(&mut self, arm: &ArmId, outcome: &ArmOutcome) {
        let Some(i) = self.core.resolve_idx(arm) else {
            return;
        };
        let fitness = outcome.reward;
        if !outcome.success || !fitness.is_finite() {
            self.raw_visits[i] += 1;
            self.decayed_visits[i] = self.decay * self.decayed_visits[i] + 1.0;
            self.decayed_rewards[i] *= self.decay;
            return;
        }
        let local_before = self.best_per_arm[i];
        self.raw_visits[i] += 1;
        self.decayed_visits[i] = self.decay * self.decayed_visits[i] + 1.0;
        let gd = if fitness > local_before {
            self.best_per_arm[i] = fitness;
            let norm = if self.global_best_score.is_infinite() || local_before.is_infinite() {
                1.0
            } else {
                ((fitness - local_before) / (self.global_best_score.abs() + self.epsilon))
                    .clamp(0.0, 1.0)
            };
            self.global_best_score = self.global_best_score.max(fitness);
            norm
        } else {
            0.0
        };
        self.decayed_rewards[i] = self.decay * self.decayed_rewards[i] + gd;
    }

    fn set_baseline(&mut self, baseline: f64) {
        self.core.set_baseline(baseline);
        if baseline.is_finite() && self.global_best_score.is_infinite() {
            self.global_best_score = baseline;
        }
    }

    fn add_arm(&mut self, arm: ArmId, name: String) {
        if self.core.add_arm(arm, name) {
            self.raw_visits.push(0);
            self.decayed_rewards.push(0.0);
            self.decayed_visits.push(0.0);
            self.best_per_arm.push(f64::NEG_INFINITY);
        }
    }

    fn export_state(&self) -> Result<Value> {
        Ok(BanditStateCodec::encode_document(
            vec![("raw_visits", serde_json::json!(self.raw_visits))],
            &[
                ("decayed_rewards", &self.decayed_rewards),
                ("decayed_visits", &self.decayed_visits),
                ("best_per_arm", &self.best_per_arm),
            ],
            &[("global_best_score", self.global_best_score)],
        ))
    }

    fn import_state(&mut self, val: &Value) -> Result<()> {
        let (state, nf) = BanditStateCodec::decode_document(val)?;
        let n = self.core.arms.len();
        if let Some(arr) = state.get("raw_visits").and_then(Value::as_array) {
            let parsed: Vec<u64> = arr.iter().map(|v| v.as_u64().unwrap_or(0)).collect();
            self.raw_visits = parsed;
            self.raw_visits.resize(n, 0);
        }
        self.decayed_rewards = decode_f64_vec(state, "decayed_rewards", &nf, n)?;
        self.decayed_visits = decode_f64_vec(state, "decayed_visits", &nf, n)?;
        self.best_per_arm = decode_f64_vec(state, "best_per_arm", &nf, n)?;
        if self.decayed_rewards.len() != n
            || self.decayed_visits.len() != n
            || self.decayed_rewards.iter().any(|v| !v.is_finite())
            || self
                .decayed_visits
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
        {
            self.decayed_rewards = vec![0.0; n];
            self.decayed_visits = vec![0.0; n];
        }
        if self.best_per_arm.len() != n
            || self
                .best_per_arm
                .iter()
                .any(|v| v.is_nan() || *v == f64::INFINITY)
        {
            self.best_per_arm = vec![f64::NEG_INFINITY; n];
        }
        if let Some(v) = state.get("global_best_score") {
            let g = decode_f64(v, nf.contains("global_best_score"))?;
            self.global_best_score = if g.is_nan() || g == f64::INFINITY {
                f64::NEG_INFINITY
            } else {
                g
            };
        }
        Ok(())
    }
}
