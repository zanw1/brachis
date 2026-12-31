//! Shinka `FixedSampler` sampling from normalized static weights with optional reliability scaling.

use serde_json::Value;

use super::codec::{BanditStateCodec, decode_f64_vec};
use super::core::BanditCore;
use crate::error::{BrachisError, Result};
use crate::model::{AdaptiveSignal, ArmOutcome};
use crate::traits::ArmScheduler;

/// Shinka `FixedSampler` sampling from normalized static weights with optional reliability scaling.
#[derive(Debug, Clone)]
pub struct FixedWeighted<ArmId> {
    core: BanditCore<ArmId>,
    probs: Vec<f64>,
    n_pulls: Vec<f64>,
    total_costs: Vec<f64>,
}
impl_deref_core!(FixedWeighted);

impl<ArmId: Clone + Eq + Send + Sync> FixedWeighted<ArmId> {
    /// Creates a fixed weighted scheduler from non-negative `weights`.
    pub fn new(
        arms: Vec<ArmId>,
        arm_names: Vec<String>,
        weights: &[f64],
        seed: u64,
    ) -> Result<Self> {
        let (n, sum) = (arms.len(), weights.iter().copied().sum::<f64>());
        if n == 0
            || weights.len() != n
            || sum <= 0.0
            || weights.iter().any(|&w| w < 0.0 || !w.is_finite())
        {
            return Err(BrachisError::Validation(
                "FixedWeighted requires matching non-empty finite non-negative weights summing > 0"
                    .into(),
            ));
        }
        Ok(Self {
            core: BanditCore::new(arms, arm_names, 0.0, 0.0, seed),
            probs: weights.iter().map(|&w| w / sum).collect(),
            n_pulls: vec![0.0; n],
            total_costs: vec![0.0; n],
        })
    }

    /// Returns normalized per-arm sampling probabilities.
    #[must_use]
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }
    /// Returns per-arm pull counts.
    #[must_use]
    pub fn n_pulls(&self) -> &[f64] {
        &self.n_pulls
    }
    /// Returns per-arm total observed costs.
    #[must_use]
    pub fn total_costs(&self) -> &[f64] {
        &self.total_costs
    }
}

impl<ArmId: Clone + Eq + Send + Sync> ArmScheduler<ArmId> for FixedWeighted<ArmId> {
    fn select_arm(&mut self, available: &[ArmId], _signal: &AdaptiveSignal) -> Result<ArmId> {
        self.core.fill_available_idx(available)?;
        let sc = &mut self.core.scratch;
        let (sum, inv_len) = (
            sc.idx.iter().map(|&i| self.probs[i]).sum::<f64>(),
            1.0 / sc.idx.len() as f64,
        );
        sc.probs.clear();
        sc.eligible.clear();
        for &i in &sc.idx {
            let p = if sum > 0.0 {
                self.probs[i] / sum
            } else {
                inv_len
            };
            sc.probs.push(p);
            sc.eligible.push(p > 0.0);
        }
        self.core
            .reliability
            .weight_probs_into(&sc.probs, &sc.eligible, &sc.idx, &mut sc.weight);
        let chosen =
            BanditCore::<ArmId>::draw_from_probs(&mut self.core.rng, &sc.idx, &sc.weight.out);
        Ok(self.core.arms[chosen].clone())
    }

    fn set_baseline(&mut self, baseline: f64) {
        self.core.set_baseline(baseline);
    }

    fn update(&mut self, arm: &ArmId, outcome: &ArmOutcome) {
        let Some(i) = self.core.resolve_idx(arm) else {
            return;
        };
        self.n_pulls[i] += 1.0;
        if outcome.cost.is_finite() {
            self.total_costs[i] += outcome.cost;
        }
        if outcome.success {
            self.core.reliability.record_delivered(i);
        } else {
            self.core.reliability.record_failed(i);
        }
    }

    fn add_arm(&mut self, arm: ArmId, name: String) {
        if self.core.add_arm(arm, name) {
            let p_new = 1.0 / (self.probs.len() as f64 + 1.0);
            for p in &mut self.probs {
                *p *= 1.0 - p_new;
            }
            self.probs.push(p_new);
            self.n_pulls.push(0.0);
            self.total_costs.push(0.0);
        }
    }

    fn export_state(&self) -> Result<Value> {
        Ok(BanditStateCodec::encode_document(
            vec![(
                "arm_names",
                Value::Array(
                    self.core
                        .arm_names
                        .iter()
                        .cloned()
                        .map(Value::String)
                        .collect(),
                ),
            )],
            &[
                ("p", &self.probs),
                ("n_pulls", &self.n_pulls),
                ("total_costs", &self.total_costs),
            ],
            &[],
        ))
    }

    fn import_state(&mut self, val: &Value) -> Result<()> {
        let (state, nf) = BanditStateCodec::decode_document(val)?;
        let n = self.core.arms.len();
        self.probs = decode_f64_vec(state, "p", &nf, n)?;
        let bad_p = self.probs.len() != n || self.probs.iter().any(|&w| !w.is_finite() || w < 0.0);
        let s: f64 = if bad_p { 0.0 } else { self.probs.iter().sum() };
        if !bad_p && s > 0.0 && s.is_finite() {
            for p in &mut self.probs {
                *p /= s;
            }
        } else {
            self.probs = vec![1.0 / n.max(1) as f64; n];
        }
        self.n_pulls = decode_f64_vec(state, "n_pulls", &nf, n)?;
        self.total_costs = decode_f64_vec(state, "total_costs", &nf, n)?;
        if self.n_pulls.len() != n || self.n_pulls.iter().any(|&v| !v.is_finite() || v < 0.0) {
            self.n_pulls = vec![0.0; n];
        }
        if self.total_costs.len() != n
            || self.total_costs.iter().any(|&v| !v.is_finite() || v < 0.0)
        {
            self.total_costs = vec![0.0; n];
        }
        Ok(())
    }
}
