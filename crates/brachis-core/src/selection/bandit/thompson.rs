//! Shinka `ThompsonSampler` with Beta posterior rescaled from `_obs_max` before decay.

use rand::RngExt;
use serde_json::Value;
use statrs::distribution::Beta;

use super::codec::{BanditStateCodec, decode_f64_vec};
use super::core::BanditCore;
use super::reliability::epsilon_greedy_into;
use crate::error::Result;
use crate::model::{AdaptiveSignal, ArmOutcome};
use crate::traits::ArmScheduler;

/// Shinka `ThompsonSampler` with Beta posterior rescaled from `_obs_max` before decay.
#[derive(Debug, Clone)]
pub struct ThompsonSampler<ArmId> {
    core: BanditCore<ArmId>,
    a_prior: f64,
    b_prior: f64,
    alpha: Vec<f64>,
    beta: Vec<f64>,
}
impl_deref_core!(ThompsonSampler);

impl<ArmId: Clone + Eq + Send + Sync> ThompsonSampler<ArmId> {
    /// Creates a `ThompsonSampler` matching Shinka defaults.
    #[must_use]
    pub fn new(arms: Vec<ArmId>, arm_names: Vec<String>, seed: u64) -> Self {
        let n = arms.len();
        Self {
            core: BanditCore::new(arms, arm_names, 0.1, 10.0, seed),
            a_prior: 1.0,
            b_prior: 1.0,
            alpha: vec![1.0; n],
            beta: vec![1.0; n],
        }
    }

    /// Returns the underlying [`BanditCore`].
    #[must_use]
    pub fn core(&self) -> &BanditCore<ArmId> {
        &self.core
    }
    /// Mutably borrows the underlying [`BanditCore`].
    pub fn core_mut(&mut self) -> &mut BanditCore<ArmId> {
        &mut self.core
    }
    /// Returns per-arm Beta `alpha` parameters.
    #[must_use]
    pub fn alpha(&self) -> &[f64] {
        &self.alpha
    }
    /// Returns per-arm Beta `beta` parameters.
    #[must_use]
    pub fn beta(&self) -> &[f64] {
        &self.beta
    }
    /// Returns the Beta prior `(a_prior, b_prior)`.
    #[must_use]
    pub const fn priors(&self) -> (f64, f64) {
        (self.a_prior, self.b_prior)
    }

    /// Updates arm `i` matching Shinka order: `_obs_max` updated before rescaling to `[0, 1]`.
    pub fn update_reward_idx(
        &mut self,
        i: usize,
        reward: Option<f64>,
        parent_baseline: Option<f64>,
    ) -> (f64, f64, f64) {
        let (_, contrib, eff_base, is_real) =
            self.core.update_reward(i, reward, parent_baseline, false);
        let u = if !is_real {
            0.0
        } else if self.core.use_exponential_scaling && self.core.asymmetric_scaling {
            if self.core.obs_max.is_finite() {
                (contrib - self.core.obs_max).exp()
            } else {
                0.5
            }
        } else if self.core.obs_min.is_finite()
            && self.core.obs_max.is_finite()
            && self.core.obs_max > self.core.obs_min
        {
            ((contrib - self.core.obs_min) / (self.core.obs_max - self.core.obs_min).max(1e-9))
                .clamp(0.0, 1.0)
        } else {
            1.0 / (1.0 + (-contrib).exp())
        };
        self.alpha[i] += u;
        self.beta[i] += 1.0 - u;
        if let Some(factor) = self.core.auto_decay {
            self.decay(factor);
        }
        (contrib, u, eff_base)
    }

    /// Applies log-space decay and shrinks Beta parameters back toward `(a_prior, b_prior)`.
    pub fn decay(&mut self, factor: f64) {
        if !(factor > 0.0 && factor <= 1.0) {
            return;
        }
        self.core.decay(factor);
        for a in &mut self.alpha {
            *a = self.a_prior + factor * (*a - self.a_prior);
        }
        for b in &mut self.beta {
            *b = self.b_prior + factor * (*b - self.b_prior);
        }
    }
}

impl<ArmId: Clone + Eq + Send + Sync> ArmScheduler<ArmId> for ThompsonSampler<ArmId> {
    fn select_arm(&mut self, available: &[ArmId], _signal: &AdaptiveSignal) -> Result<ArmId> {
        self.core.fill_available_idx(available)?;
        let c = &mut self.core;
        let sc = &mut c.scratch;
        sc.unseen.clear();
        for &i in &sc.idx {
            if c.n_completed[i] <= 0.0 && c.reliability.n_failed[i] <= 0.0 {
                sc.unseen.push(i);
            }
        }
        let chosen = if !sc.unseen.is_empty() {
            sc.unseen[c.rng.random_range(0..sc.unseen.len())]
        } else {
            sc.scores.clear();
            for &i in &sc.idx {
                let (a, b) = (self.alpha[i].max(1e-6), self.beta[i].max(1e-6));
                sc.scores
                    .push(Beta::new(a, b).map_or(a / (a + b), |dist| c.rng.sample(dist)));
            }
            epsilon_greedy_into(
                &sc.scores,
                &sc.idx,
                c.epsilon,
                &c.reliability,
                &mut sc.probs,
                &mut sc.eligible,
                &mut sc.weight,
            );
            BanditCore::<ArmId>::draw_from_probs(&mut c.rng, &sc.idx, &sc.weight.out)
        };
        c.n_submitted[chosen] += 1.0;
        Ok(c.arms[chosen].clone())
    }

    fn update(&mut self, arm: &ArmId, outcome: &ArmOutcome) {
        let Some(i) = self.core.resolve_idx(arm) else {
            return;
        };
        if outcome.success {
            self.core.reliability.record_delivered(i);
            let pbase = outcome
                .parent_baseline
                .or_else(|| outcome.metadata.get("parent_baseline").copied());
            let (_c, _u, _eb) = self.update_reward_idx(i, Some(outcome.reward), pbase);
        } else {
            self.core.reliability.record_failed(i);
        }
    }

    fn set_baseline(&mut self, baseline: f64) {
        self.core.set_baseline(baseline);
    }

    fn add_arm(&mut self, arm: ArmId, name: String) {
        if self.core.add_arm(arm, name) {
            self.alpha.push(self.a_prior);
            self.beta.push(self.b_prior);
        }
    }

    fn export_state(&self) -> Result<Value> {
        Ok(self
            .core
            .export_reward_json(&[("alpha", &self.alpha), ("beta", &self.beta)], &[]))
    }

    fn import_state(&mut self, val: &Value) -> Result<()> {
        let (state, nf) = BanditStateCodec::decode_document(val)?;
        let n = self.core.arms.len();
        self.alpha = decode_f64_vec(state, "alpha", &nf, n)?;
        self.beta = decode_f64_vec(state, "beta", &nf, n)?;
        let bad = self.alpha.len() != n
            || self.beta.len() != n
            || self.alpha.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || self.beta.iter().any(|&v| !v.is_finite() || v <= 0.0);
        if self.core.import_reward_fields(state, &nf, bad)? {
            self.alpha = vec![self.a_prior; n];
            self.beta = vec![self.b_prior; n];
        }
        Ok(())
    }
}
