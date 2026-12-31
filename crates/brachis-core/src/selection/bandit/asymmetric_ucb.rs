//! Shinka `AsymmetricUCB` scheduler with async virtual loss and cost-aware score blending.

use rand::RngExt;
use serde_json::Value;

use super::codec::{BanditStateCodec, decode_f64, decode_f64_vec, logdiffexp};
use super::core::BanditCore;
use super::reliability::{WeightScratch, epsilon_greedy_into};
use crate::error::Result;
use crate::model::{AdaptiveSignal, ArmOutcome};
use crate::traits::ArmScheduler;

fn percentile_sorted(values: &mut [f64], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(|a, b| a.total_cmp(b));
    if values.len() == 1 {
        return values[0];
    }
    let rank = (pct.clamp(0.0, 100.0) / 100.0) * (values.len() - 1) as f64;
    let (lo, hi) = (rank.floor() as usize, rank.ceil() as usize);
    values[lo] + (rank - lo as f64) * (values[hi] - values[lo])
}

struct CostBlendParams<'a> {
    n_costs: &'a [f64],
    total_costs: &'a [f64],
    min_c: f64,
    max_c: f64,
    aware_coef: f64,
    exp_coef: f64,
    power: f64,
    ref_pct: f64,
}

fn blend_cost_scores(
    idx: &[usize],
    num: f64,
    scores: &mut [f64],
    params: &CostBlendParams<'_>,
    scratch: &mut WeightScratch,
) {
    if params.aware_coef <= 0.0
        || !params.max_c.is_finite()
        || !params.min_c.is_finite()
        || params.max_c < params.min_c
    {
        return;
    }
    let cost_range = params.max_c - params.min_c;
    scratch.rel.clear();
    scratch.relative.clear();
    for &i in idx {
        let mc = params.total_costs[i] / params.n_costs[i].max(1.0);
        scratch.rel.push(mc);
        if params.n_costs[i] > 0.0 {
            scratch.relative.push(mc);
        }
    }
    let floor = 1e-7;
    let cost_ref = if scratch.relative.is_empty() {
        floor
    } else {
        percentile_sorted(&mut scratch.relative, params.ref_pct).max(floor)
    };
    scratch.kept.clear();
    let mut r_max = 1e-9f64;
    for (k, &i) in idx.iter().enumerate() {
        let denom = if params.n_costs[i] > 0.0 {
            (scratch.rel[k]
                - params.exp_coef * cost_range * (num / params.n_costs[i].max(1.0)).sqrt())
            .max(floor)
        } else {
            scratch.rel[k].max(cost_ref)
        };
        let ratio = cost_ref / denom;
        r_max = r_max.max(ratio);
        scratch.kept.push(ratio);
    }
    for (sc, &r) in scores.iter_mut().zip(scratch.kept.iter()) {
        *sc = (1.0 - params.aware_coef) * *sc + params.aware_coef * (r / r_max).powf(params.power);
    }
}

fn norm_mean_for<ArmId>(core: &BanditCore<ArmId>, i: usize) -> f64 {
    let d = core.divs[i].max(1e-7);
    let m = if core.use_exponential_scaling {
        core.s[i] - d.ln()
    } else {
        core.s[i] / d
    };
    let have_rng = if core.use_exponential_scaling && core.asymmetric_scaling {
        core.obs_max.is_finite()
    } else {
        core.obs_min.is_finite() && core.obs_max.is_finite() && core.obs_max > core.obs_min
    };
    if !core.adaptive_scale || !have_rng {
        return if core.use_exponential_scaling {
            m.exp()
        } else {
            m
        };
    }
    if core.use_exponential_scaling && core.asymmetric_scaling {
        (m - core.obs_max).exp()
    } else if core.use_exponential_scaling {
        (logdiffexp(m, core.obs_min) - logdiffexp(core.obs_max, core.obs_min)).exp()
    } else {
        (m - core.obs_min) / (core.obs_max - core.obs_min).max(1e-9)
    }
}

/// Shinka `AsymmetricUCB` scheduler with async virtual loss, cost awareness, and JSON v2 serde.
#[derive(Debug, Clone)]
pub struct AsymmetricUcb<ArmId> {
    core: BanditCore<ArmId>,
    c: f64,
    cost_aware_coef: f64,
    cost_exploration_coef: f64,
    cost_power: f64,
    cost_ref_percentile: f64,
    n_costs: Vec<f64>,
    total_costs: Vec<f64>,
    min_cost_observed: f64,
    max_cost_observed: f64,
}
impl_deref_core!(AsymmetricUcb);

impl<ArmId: Clone + Eq + Send + Sync> AsymmetricUcb<ArmId> {
    /// Creates an `AsymmetricUcb` with Shinka defaults over `arms`.
    #[must_use]
    pub fn new(arms: Vec<ArmId>, arm_names: Vec<String>, seed: u64) -> Self {
        let n = arms.len();
        Self {
            core: BanditCore::new(arms, arm_names, 0.2, 10.0, seed),
            c: 1.0,
            cost_aware_coef: 0.0,
            cost_exploration_coef: 0.1,
            cost_power: 1.0,
            cost_ref_percentile: 50.0,
            n_costs: vec![0.0; n],
            total_costs: vec![0.0; n],
            min_cost_observed: f64::INFINITY,
            max_cost_observed: f64::NEG_INFINITY,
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
    /// Returns the UCB exploration coefficient `c`.
    #[must_use]
    pub const fn exploration_coef(&self) -> f64 {
        self.c
    }
    /// Updates the UCB exploration coefficient `c`.
    pub fn set_exploration_coef(&mut self, c: f64) {
        self.c = c;
    }
    /// Sets the cost-awareness weighting coefficient.
    pub fn set_cost_aware_coef(&mut self, coef: f64) {
        self.cost_aware_coef = coef;
    }
    /// Sets the cost-exploration weighting coefficient.
    pub fn set_cost_exploration_coef(&mut self, coef: f64) {
        self.cost_exploration_coef = coef;
    }
    /// Sets the cost scaling power exponent.
    pub fn set_cost_power(&mut self, power: f64) {
        self.cost_power = power;
    }
    /// Sets the cost reference percentile.
    pub fn set_cost_ref_percentile(&mut self, pct: f64) {
        self.cost_ref_percentile = pct;
    }
    /// Returns per-arm billed cost observation counts.
    #[must_use]
    pub fn n_costs(&self) -> &[f64] {
        &self.n_costs
    }
    /// Returns per-arm cumulative observed costs.
    #[must_use]
    pub fn total_costs(&self) -> &[f64] {
        &self.total_costs
    }
    /// Returns minimum observed finite cost across arms.
    #[must_use]
    pub const fn min_cost_observed(&self) -> f64 {
        self.min_cost_observed
    }
    /// Returns maximum observed finite cost across arms.
    #[must_use]
    pub const fn max_cost_observed(&self) -> f64 {
        self.max_cost_observed
    }

    /// Reserves an async in-flight pull for arm index `i`.
    pub fn update_submitted_idx(&mut self, i: usize) -> f64 {
        self.core.n_submitted[i] += 1.0;
        self.core.effective_n_at(i)
    }
    /// Records a delivered proposal for arm index `i`.
    pub fn update_delivered_idx(&mut self, i: usize) {
        self.core.reliability.record_delivered(i);
    }
    /// Records a failed proposal (adds non-negative finite `cost` to `total_costs` without incrementing `n_costs`).
    pub fn update_failed_idx(&mut self, i: usize, cost: f64) {
        self.core.reliability.record_failed(i);
        if cost.is_finite() && cost >= 0.0 {
            self.total_costs[i] += cost;
        }
    }
    /// Records a delivered proposal's billed cost (increments `n_costs`).
    pub fn update_cost_idx(&mut self, i: usize, cost: f64) {
        if !cost.is_finite() {
            return;
        }
        self.total_costs[i] += cost;
        self.n_costs[i] += 1.0;
        self.max_cost_observed = self.max_cost_observed.max(cost);
        self.min_cost_observed = self.min_cost_observed.min(cost);
    }
    /// Updates reward statistics for arm index `i` with optional parent baseline.
    pub fn update_reward_idx(
        &mut self,
        i: usize,
        reward: Option<f64>,
        parent_baseline: Option<f64>,
    ) -> (f64, f64) {
        let (r, _, eff_base, _) = self.core.update_reward(i, reward, parent_baseline, true);
        if let Some(factor) = self.core.auto_decay {
            self.core.decay(factor);
        }
        (r, eff_base)
    }

    /// Computes `(scores, posterior_probs)` for arm indices `idx` (`scores` is `None` when unseen).
    #[must_use]
    pub fn posterior_with_scores(&self, idx: &[usize]) -> (Option<Vec<f64>>, Vec<f64>) {
        let mut probs = vec![0.0; self.core.arms.len()];
        if idx.is_empty() {
            return (None, probs);
        }
        let unseen: Vec<usize> = idx
            .iter()
            .copied()
            .filter(|&i| self.core.effective_n_at(i) <= 0.0)
            .collect();
        if !unseen.is_empty() {
            let p = 1.0 / unseen.len() as f64;
            for i in unseen {
                probs[i] = p;
            }
            return (None, probs);
        }
        let t: f64 = (0..self.core.arms.len())
            .map(|i| self.core.effective_n_at(i))
            .sum();
        let num = 2.0 * t.max(2.0).ln();
        let c = &self.core;
        let mut scores: Vec<f64> = idx
            .iter()
            .map(|&i| norm_mean_for(c, i) + self.c * (num / c.effective_n_at(i)).sqrt())
            .collect();
        let (mut sp, mut el, mut wt) = (Vec::new(), Vec::new(), WeightScratch::default());
        let cost_params = CostBlendParams {
            n_costs: &self.n_costs,
            total_costs: &self.total_costs,
            min_c: self.min_cost_observed,
            max_c: self.max_cost_observed,
            aware_coef: self.cost_aware_coef,
            exp_coef: self.cost_exploration_coef,
            power: self.cost_power,
            ref_pct: self.cost_ref_percentile,
        };
        blend_cost_scores(idx, num, &mut scores, &cost_params, &mut wt);
        epsilon_greedy_into(
            &scores,
            idx,
            c.epsilon,
            &c.reliability,
            &mut sp,
            &mut el,
            &mut wt,
        );
        for (&i, p) in idx.iter().zip(wt.out) {
            probs[i] = p;
        }
        (Some(scores), probs)
    }
}

impl<ArmId: Clone + Eq + Send + Sync> ArmScheduler<ArmId> for AsymmetricUcb<ArmId> {
    fn select_arm(&mut self, available: &[ArmId], _signal: &AdaptiveSignal) -> Result<ArmId> {
        self.core.fill_available_idx(available)?;
        let idx_len = self.core.scratch.idx.len();
        self.core.scratch.unseen.clear();
        for k in 0..idx_len {
            let i = self.core.scratch.idx[k];
            if self.core.n_submitted[i].max(self.core.n_completed[i]) <= 0.0 {
                self.core.scratch.unseen.push(i);
            }
        }
        let chosen = if !self.core.scratch.unseen.is_empty() {
            let pos = self
                .core
                .rng
                .random_range(0..self.core.scratch.unseen.len());
            self.core.scratch.unseen[pos]
        } else {
            let t: f64 = self
                .core
                .n_submitted
                .iter()
                .zip(&self.core.n_completed)
                .map(|(&a, &b)| a.max(b))
                .sum();
            let num = 2.0 * t.max(2.0).ln();
            let mut scores = std::mem::take(&mut self.core.scratch.scores);
            scores.clear();
            for &i in &self.core.scratch.idx {
                let eff = self.core.n_submitted[i].max(self.core.n_completed[i]);
                scores.push(norm_mean_for(&self.core, i) + self.c * (num / eff).sqrt());
            }
            let c = &mut self.core;
            let sc = &mut c.scratch;
            let cost_params = CostBlendParams {
                n_costs: &self.n_costs,
                total_costs: &self.total_costs,
                min_c: self.min_cost_observed,
                max_c: self.max_cost_observed,
                aware_coef: self.cost_aware_coef,
                exp_coef: self.cost_exploration_coef,
                power: self.cost_power,
                ref_pct: self.cost_ref_percentile,
            };
            blend_cost_scores(&sc.idx, num, &mut scores, &cost_params, &mut sc.weight);
            epsilon_greedy_into(
                &scores,
                &sc.idx,
                c.epsilon,
                &c.reliability,
                &mut sc.probs,
                &mut sc.eligible,
                &mut sc.weight,
            );
            sc.scores = scores;
            BanditCore::<ArmId>::draw_from_probs(&mut c.rng, &sc.idx, &sc.weight.out)
        };
        self.update_submitted_idx(chosen);
        Ok(self.core.arms[chosen].clone())
    }

    fn update(&mut self, arm: &ArmId, outcome: &ArmOutcome) {
        let Some(i) = self.core.resolve_idx(arm) else {
            return;
        };
        if outcome.success {
            self.update_delivered_idx(i);
            let pbase = outcome
                .parent_baseline
                .or_else(|| outcome.metadata.get("parent_baseline").copied());
            let (_r, _eff) = self.update_reward_idx(i, Some(outcome.reward), pbase);
            if outcome.cost.is_finite() && outcome.cost >= 0.0 {
                self.update_cost_idx(i, outcome.cost);
            }
        } else {
            self.update_failed_idx(i, outcome.cost);
        }
    }

    fn set_baseline(&mut self, baseline: f64) {
        self.core.set_baseline(baseline);
    }

    fn add_arm(&mut self, arm: ArmId, name: String) {
        if self.core.add_arm(arm, name) {
            self.n_costs.push(0.0);
            self.total_costs.push(0.0);
        }
    }

    fn export_state(&self) -> Result<Value> {
        Ok(self.core.export_reward_json(
            &[
                ("n_costs", &self.n_costs),
                ("total_costs", &self.total_costs),
            ],
            &[
                ("min_cost_observed", self.min_cost_observed),
                ("max_cost_observed", self.max_cost_observed),
            ],
        ))
    }

    fn import_state(&mut self, val: &Value) -> Result<()> {
        let (state, nf) = BanditStateCodec::decode_document(val)?;
        let n = self.core.arms.len();
        self.n_costs = decode_f64_vec(state, "n_costs", &nf, n)?;
        self.total_costs = decode_f64_vec(state, "total_costs", &nf, n)?;
        let _reward_reset = self.core.import_reward_fields(state, &nf, false)?;
        let costs_ok = self.n_costs.len() == n
            && self.total_costs.len() == n
            && self.n_costs.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.total_costs.iter().all(|v| v.is_finite() && *v >= 0.0);
        if costs_ok {
            if let Some(v) = state.get("min_cost_observed") {
                self.min_cost_observed = decode_f64(v, nf.contains("min_cost_observed"))?;
            }
            if let Some(v) = state.get("max_cost_observed") {
                self.max_cost_observed = decode_f64(v, nf.contains("max_cost_observed"))?;
            }
        } else {
            self.n_costs = vec![0.0; n];
            self.total_costs = vec![0.0; n];
            self.min_cost_observed = f64::INFINITY;
            self.max_cost_observed = f64::NEG_INFINITY;
        }
        Ok(())
    }
}
