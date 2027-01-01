//! Anytime-valid Robbins normal-mixture e-process tracked on the information clock.

use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal};

/// Summary returned by the Robbins normal-mixture information-clock e-process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EProcessStep {
    pub t: usize,
    pub sum_z: f64,
    pub info_clock: f64,
    pub boundary_stat: f64,
    pub e_value: f64,
    pub threshold: f64,
    pub rejected_null: bool,
}

/// One active Robbins mixture arm started at a candidate epoch boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct EpochArm {
    weight: f64,
    t: usize,
    sum_z: f64,
}

const MAX_ACTIVE_EPOCH_ARMS: usize = 32;

/// Anytime-valid Robbins normal-mixture e-process tracked on the information clock.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InfoClockEProcess {
    m: f64,
    alpha: f64,
    sigma: f64,
    one_sided: bool,
    t: usize,
    sum_z: f64,
    max_e_value: f64,
    #[serde(default)]
    epoch_index: u64,
    #[serde(default)]
    spent_weight: f64,
    #[serde(default)]
    epochs: Vec<EpochArm>,
}

impl InfoClockEProcess {
    /// Initializes a new e-process with prior information `m`, level `alpha`, and noise scale `sigma`.
    #[must_use]
    pub fn new(m: f64, alpha: f64, sigma: f64, one_sided: bool) -> Self {
        Self {
            m: m.max(1e-6),
            alpha: alpha.clamp(1e-9, 0.5),
            sigma: sigma.max(1e-12),
            one_sided,
            t: 0,
            sum_z: 0.0,
            max_e_value: 1.0,
            epoch_index: 0,
            spent_weight: 0.0,
            epochs: Vec::new(),
        }
    }

    /// Returns prior mixture information parameter `m`.
    #[must_use]
    pub const fn prior_info(&self) -> f64 {
        self.m
    }

    /// Returns the significance level `alpha`.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Returns the noise scale `sigma`.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Returns `true` when this e-process tests a one-sided positive alternative.
    #[must_use]
    pub const fn is_one_sided(&self) -> bool {
        self.one_sided
    }

    /// Returns the number of sequential observations processed so far.
    #[must_use]
    pub const fn steps(&self) -> usize {
        self.t
    }

    /// Returns the running standardized sum `sum_z`.
    #[must_use]
    pub const fn sum_z(&self) -> f64 {
        self.sum_z
    }

    /// Returns the running maximum e-value observed so far.
    #[must_use]
    pub const fn max_e_value(&self) -> f64 {
        self.max_e_value
    }

    /// Returns the Ville rejection threshold `1 / alpha`.
    #[must_use]
    pub fn threshold(&self) -> f64 {
        1.0 / self.alpha
    }

    /// Returns persisted `(t, sum_z, max_e_value)` state for lossless checkpointing across run reopen.
    #[must_use]
    pub fn state(&self) -> (u64, f64, f64) {
        (self.t as u64, self.sum_z, self.max_e_value)
    }

    /// Restores persisted `(t, sum_z, max_e_value)` state across run reopen.
    pub fn restore_state(&mut self, t: u64, sum_z: f64, e_value: f64) {
        self.t = t as usize;
        self.sum_z = if sum_z.is_finite() { sum_z } else { 0.0 };
        self.max_e_value = if e_value.is_finite() {
            e_value.max(1.0)
        } else {
            1.0
        };
        self.epoch_index = 0;
        self.spent_weight = 0.0;
        self.epochs.clear();
    }

    /// Exports bit-exact e-process state including candidate-epoch mixture arms.
    #[must_use]
    pub fn export_json(&self) -> serde_json::Value {
        let epochs: Vec<serde_json::Value> = self
            .epochs
            .iter()
            .map(|arm| {
                serde_json::json!({
                    "weight_bits": arm.weight.to_bits(),
                    "t": arm.t as u64,
                    "sum_z_bits": arm.sum_z.to_bits(),
                })
            })
            .collect();
        serde_json::json!({
            "t": self.t as u64,
            "sum_z": self.sum_z,
            "sum_z_bits": self.sum_z.to_bits(),
            "e_value": self.max_e_value,
            "e_value_bits": self.max_e_value.to_bits(),
            "epoch_index": self.epoch_index,
            "spent_weight_bits": self.spent_weight.to_bits(),
            "epochs": epochs,
        })
    }

    /// Restores bit-exact e-process state, falling back cleanly for legacy snapshots without `epochs`.
    pub fn restore_json(&mut self, st: &serde_json::Value) {
        let t = st.get("t").and_then(serde_json::Value::as_u64).unwrap_or(0);
        let sum_z = st
            .get("sum_z_bits")
            .and_then(serde_json::Value::as_u64)
            .map(f64::from_bits)
            .or_else(|| st.get("sum_z").and_then(serde_json::Value::as_f64))
            .unwrap_or(0.0);
        let ev = st
            .get("e_value_bits")
            .and_then(serde_json::Value::as_u64)
            .map(f64::from_bits)
            .or_else(|| st.get("e_value").and_then(serde_json::Value::as_f64))
            .unwrap_or(1.0);
        self.restore_state(t, sum_z, ev);
        let Some(epoch_arr) = st.get("epochs").and_then(serde_json::Value::as_array) else {
            return;
        };
        let mut parsed = Vec::with_capacity(epoch_arr.len());
        for item in epoch_arr {
            let weight = item
                .get("weight_bits")
                .and_then(serde_json::Value::as_u64)
                .map(f64::from_bits)
                .filter(|v| v.is_finite() && *v >= 0.0);
            let arm_t = item.get("t").and_then(serde_json::Value::as_u64);
            let arm_sum_z = item
                .get("sum_z_bits")
                .and_then(serde_json::Value::as_u64)
                .map(f64::from_bits)
                .filter(|v| v.is_finite());
            if let (Some(weight), Some(arm_t), Some(arm_sum_z)) = (weight, arm_t, arm_sum_z) {
                parsed.push(EpochArm {
                    weight,
                    t: arm_t as usize,
                    sum_z: arm_sum_z,
                });
            }
        }
        let spent_weight = st
            .get("spent_weight_bits")
            .and_then(serde_json::Value::as_u64)
            .map(f64::from_bits)
            .filter(|v| v.is_finite())
            .unwrap_or_else(|| parsed.iter().map(|a| a.weight).sum())
            .clamp(0.0, 1.0);
        self.epoch_index = st
            .get("epoch_index")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(parsed.len() as u64);
        self.spent_weight = spent_weight;
        self.epochs = parsed;
    }

    /// Resets sequential state for a fresh hypothesis test.
    pub fn reset(&mut self) {
        self.t = 0;
        self.sum_z = 0.0;
        self.max_e_value = 1.0;
        self.epoch_index = 0;
        self.spent_weight = 0.0;
        self.epochs.clear();
    }

    /// Opens a fresh Robbins mixture arm with a telescoping convergent weight (`sum w_K <= 1.0`).
    ///
    /// At creation the new arm has value `1.0`, so wealth has zero jump across candidate epochs.
    /// When more than 32 arms exist, the weakest non-primary arm is dropped without refunding its
    /// weight to cash reserve, preserving supermartingale validity while bounding state size.
    pub fn begin_candidate_epoch(&mut self) {
        self.epoch_index = self.epoch_index.saturating_add(1);
        let k = self.epoch_index;
        let raw_w = if k == 1 {
            0.75
        } else {
            let prev = (k - 1) as f64;
            let curr = k as f64;
            0.25 * (prev.powf(-0.25) - curr.powf(-0.25))
        };
        let remaining = (1.0 - self.spent_weight).max(0.0);
        let w = raw_w.clamp(0.0, remaining);
        self.spent_weight += w;
        if self.epochs.len() >= MAX_ACTIVE_EPOCH_ARMS
            && let Some((drop_idx, _)) = self.epochs.iter().enumerate().skip(1).min_by(|a, b| {
                let va = a.1.weight * self.robbins_e_value(a.1.t, a.1.sum_z);
                let vb = b.1.weight * self.robbins_e_value(b.1.t, b.1.sum_z);
                va.total_cmp(&vb)
            })
        {
            self.epochs.remove(drop_idx);
        }
        self.epochs.push(EpochArm {
            weight: w,
            t: 0,
            sum_z: 0.0,
        });
    }

    fn robbins_e_value(&self, t: usize, sum_z: f64) -> f64 {
        if t == 0 {
            return 1.0;
        }
        let denom = self.m + t as f64;
        let log_base = 0.5 * (self.m / denom).ln() + (sum_z * sum_z) / (2.0 * denom);
        if self.one_sided {
            let phi = Normal::new(0.0, 1.0)
                .expect("valid standard normal")
                .cdf(sum_z / denom.sqrt());
            if phi <= 0.0 {
                0.0
            } else {
                (2.0_f64.ln() + log_base + phi.ln()).min(700.0).exp()
            }
        } else {
            log_base.min(700.0).exp()
        }
    }

    /// Updates the sequential e-process with one new observation delta.
    pub fn observe(&mut self, delta: f64) -> EProcessStep {
        let z = if delta.is_finite() {
            delta / self.sigma
        } else {
            0.0
        };
        self.t += 1;
        self.sum_z += z;
        let (tf, denom) = (self.t as f64, self.m + self.t as f64);
        let e_val = if self.epochs.is_empty() {
            self.robbins_e_value(self.t, self.sum_z)
        } else {
            for arm in &mut self.epochs {
                arm.t += 1;
                arm.sum_z += z;
            }
            let cash_reserve = (1.0 - self.spent_weight).max(0.0);
            let active: f64 = self
                .epochs
                .iter()
                .map(|arm| arm.weight * self.robbins_e_value(arm.t, arm.sum_z))
                .sum();
            (cash_reserve + active).min(700.0_f64.exp())
        };
        self.max_e_value = self.max_e_value.max(e_val);
        let threshold = self.threshold();
        EProcessStep {
            t: self.t,
            sum_z: self.sum_z,
            info_clock: (tf * self.m) / denom,
            boundary_stat: (self.sum_z * self.m) / denom,
            e_value: e_val,
            threshold,
            rejected_null: e_val >= threshold,
        }
    }

    /// Feeds a full sequence of paired deltas and returns the final step.
    pub fn test_sequence(&mut self, deltas: &[f64]) -> EProcessStep {
        self.reset();
        let mut last = EProcessStep {
            t: 0,
            sum_z: 0.0,
            info_clock: 0.0,
            boundary_stat: 0.0,
            e_value: 1.0,
            threshold: self.threshold(),
            rejected_null: false,
        };
        for &d in deltas {
            last = self.observe(d);
        }
        last
    }
}

#[cfg(test)]
mod tests {
    use super::InfoClockEProcess;

    #[test]
    fn info_clock_eprocess_does_not_leak_sticky_max_e_value() {
        let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
        let threshold = ep.threshold();
        let mut crossed = None;
        for _ in 0..8 {
            let step = ep.observe(2.6);
            if step.rejected_null {
                crossed = Some(step);
                break;
            }
        }
        let hi = crossed.expect("strong positive observations must reject null");
        assert!(hi.e_value >= threshold);
        assert!(ep.max_e_value() >= threshold);

        let mut weak_zero = None;
        for _ in 0..50 {
            let step = ep.observe(0.0);
            if step.e_value < threshold {
                weak_zero = Some(step);
                break;
            }
        }
        let weak_zero =
            weak_zero.expect("zero observations must eventually dilute below threshold");
        assert!(
            !weak_zero.rejected_null,
            "sticky max_e_value leaked rejected_null=true after delta=0.0: {weak_zero:?}"
        );
        assert!(ep.max_e_value() >= threshold);

        let mut ep_neg = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
        let mut crossed_neg = false;
        for _ in 0..8 {
            if ep_neg.observe(2.6).rejected_null {
                crossed_neg = true;
                break;
            }
        }
        assert!(crossed_neg);
        let mut weak_neg = None;
        for _ in 0..20 {
            let step = ep_neg.observe(-0.5);
            if step.e_value < threshold {
                weak_neg = Some(step);
                break;
            }
        }
        let weak_neg = weak_neg.expect("negative observations must dilute below threshold");
        assert!(
            !weak_neg.rejected_null,
            "sticky max_e_value leaked rejected_null=true after delta=-0.5: {weak_neg:?}"
        );
    }
}
