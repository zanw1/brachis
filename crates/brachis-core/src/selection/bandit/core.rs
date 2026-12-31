//! Shared [`BanditCore`] state, reward accumulation, decay, sampling scratchpad, and serde.

use std::collections::BTreeSet;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{Map, Value};

use super::codec::{BanditStateCodec, decode_f64, decode_f64_vec, logadd, logexpm1};
use super::reliability::{ReliabilityTracker, WeightScratch};
use crate::error::{BrachisError, Result};

#[inline]
fn decay_log_val(val: f64, ln_f: f64, one_minus: f64) -> f64 {
    let log1p_term = if val > 0.0 {
        val + (one_minus + (-val).exp()).ln()
    } else {
        (one_minus * val.exp()).ln_1p()
    };
    val + ln_f - log1p_term
}

#[derive(Debug, Clone, Default)]
pub(super) struct BanditScratch {
    pub(super) idx: Vec<usize>,
    pub(super) unseen: Vec<usize>,
    pub(super) scores: Vec<f64>,
    pub(super) probs: Vec<f64>,
    pub(super) eligible: Vec<bool>,
    pub(super) weight: WeightScratch,
}

/// Shared state, RNG, reliability tracker, reward accumulation, and strict JSON codec for all bandits.
#[derive(Debug, Clone)]
pub struct BanditCore<ArmId> {
    pub(super) arms: Vec<ArmId>,
    pub(super) arm_names: Vec<String>,
    pub(super) epsilon: f64,
    pub(super) auto_decay: Option<f64>,
    pub(super) shift_by_baseline: bool,
    pub(super) shift_by_parent: bool,
    pub(super) adaptive_scale: bool,
    pub(super) asymmetric_scaling: bool,
    pub(super) exponential_base: Option<f64>,
    pub(super) use_exponential_scaling: bool,
    pub(super) baseline: f64,
    pub(super) n_submitted: Vec<f64>,
    pub(super) n_completed: Vec<f64>,
    pub(super) s: Vec<f64>,
    pub(super) divs: Vec<f64>,
    pub(super) obs_max: f64,
    pub(super) obs_min: f64,
    pub(super) reliability: ReliabilityTracker,
    pub(super) rng: ChaCha8Rng,
    pub(super) scratch: BanditScratch,
}

impl<ArmId: Clone + Eq + Send + Sync> BanditCore<ArmId> {
    /// Creates a shared bandit core with `arms`, default `epsilon`, reliability window, and `seed`.
    #[must_use]
    pub fn new(
        arms: Vec<ArmId>,
        arm_names: Vec<String>,
        epsilon: f64,
        failure_memory: f64,
        seed: u64,
    ) -> Self {
        let n = arms.len();
        Self {
            arms,
            arm_names,
            epsilon,
            auto_decay: Some(0.95),
            shift_by_baseline: true,
            shift_by_parent: true,
            adaptive_scale: true,
            asymmetric_scaling: true,
            exponential_base: Some(1.0),
            use_exponential_scaling: true,
            baseline: 0.0,
            n_submitted: vec![0.0; n],
            n_completed: vec![0.0; n],
            s: vec![f64::NEG_INFINITY; n],
            divs: vec![0.0; n],
            obs_max: f64::NEG_INFINITY,
            obs_min: f64::NEG_INFINITY,
            reliability: ReliabilityTracker::new(n, failure_memory),
            rng: ChaCha8Rng::seed_from_u64(seed),
            scratch: BanditScratch::default(),
        }
    }

    /// Returns the tracked arm identifiers.
    #[must_use]
    pub fn arms(&self) -> &[ArmId] {
        &self.arms
    }

    /// Returns human-readable arm names aligned with [`Self::arms`].
    #[must_use]
    pub fn arm_names(&self) -> &[String] {
        &self.arm_names
    }

    /// Returns the uniform exploration floor `epsilon`.
    #[must_use]
    pub const fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Sets the uniform exploration floor `epsilon`.
    pub fn set_epsilon(&mut self, epsilon: f64) {
        if epsilon.is_finite() {
            self.epsilon = epsilon.clamp(0.0, 1.0);
        }
    }

    /// Returns the optional automatic decay factor applied on reward updates.
    #[must_use]
    pub const fn auto_decay(&self) -> Option<f64> {
        self.auto_decay
    }

    /// Configures automatic decay applied on reward updates.
    pub fn set_auto_decay(&mut self, decay: Option<f64>) {
        self.auto_decay = decay;
    }

    /// Returns `true` when log-space exponential reward scaling is active.
    #[must_use]
    pub const fn use_exponential_scaling(&self) -> bool {
        self.use_exponential_scaling
    }

    /// Returns `true` when asymmetric reward clipping is active.
    #[must_use]
    pub const fn asymmetric_scaling(&self) -> bool {
        self.asymmetric_scaling
    }

    /// Returns the baseline score used when shifting rewards.
    #[must_use]
    pub const fn baseline(&self) -> f64 {
        self.baseline
    }

    /// Returns per-arm submitted (virtual-loss) counts.
    #[must_use]
    pub fn n_submitted(&self) -> &[f64] {
        &self.n_submitted
    }

    /// Returns per-arm completed valid observation counts.
    #[must_use]
    pub fn n_completed(&self) -> &[f64] {
        &self.n_completed
    }

    /// Returns per-arm accumulated reward statistics (`s`).
    #[must_use]
    pub fn s(&self) -> &[f64] {
        &self.s
    }

    /// Returns per-arm effective reward denominators (`divs`).
    #[must_use]
    pub fn divs(&self) -> &[f64] {
        &self.divs
    }

    /// Returns the running upper reward normalization bound (`obs_max`).
    #[must_use]
    pub const fn obs_max(&self) -> f64 {
        self.obs_max
    }

    /// Returns the running lower reward normalization bound (`obs_min`).
    #[must_use]
    pub const fn obs_min(&self) -> f64 {
        self.obs_min
    }

    /// Returns the per-arm delivery/failure reliability tracker.
    #[must_use]
    pub fn reliability(&self) -> &ReliabilityTracker {
        &self.reliability
    }

    /// Appends a new arm if absent, preserving all existing statistics.
    pub fn add_arm(&mut self, arm: ArmId, name: String) -> bool {
        if self.arms.iter().any(|a| a == &arm) {
            return false;
        }
        self.arms.push(arm);
        self.arm_names.push(name);
        self.n_submitted.push(0.0);
        self.n_completed.push(0.0);
        self.divs.push(0.0);
        self.s.push(if self.use_exponential_scaling {
            f64::NEG_INFINITY
        } else {
            0.0
        });
        self.reliability.push_arm();
        true
    }

    /// Resolves `arm` to its slot index via linear scan (`ArmId` requires only `Eq`).
    #[inline]
    #[must_use]
    pub fn resolve_idx(&self, arm: &ArmId) -> Option<usize> {
        self.arms.iter().position(|a| a == arm)
    }

    #[inline]
    pub(super) fn effective_n_at(&self, i: usize) -> f64 {
        self.n_submitted[i].max(self.n_completed[i])
    }

    /// Effective pull count per arm using async virtual loss: `max(n_submitted, n_completed)`.
    #[must_use]
    pub fn effective_n(&self) -> Vec<f64> {
        (0..self.arms.len())
            .map(|i| self.effective_n_at(i))
            .collect()
    }

    /// Updates run baseline score if `baseline` is finite.
    pub fn set_baseline(&mut self, baseline: f64) {
        if baseline.is_finite() {
            self.baseline = baseline;
        }
    }

    fn reset_reward_state(&mut self) {
        if self.use_exponential_scaling {
            self.s.fill(f64::NEG_INFINITY);
            self.obs_max = f64::NEG_INFINITY;
            self.obs_min = f64::NEG_INFINITY;
        } else {
            self.s.fill(0.0);
            self.obs_min = if self.asymmetric_scaling {
                0.0
            } else {
                f64::INFINITY
            };
            self.obs_max = if self.asymmetric_scaling {
                0.0
            } else {
                f64::NEG_INFINITY
            };
        }
    }

    /// Configures linear non-asymmetric mode (disables exponential log-space scaling).
    pub fn set_asymmetric_scaling(&mut self, asym: bool) {
        self.asymmetric_scaling = asym;
        self.use_exponential_scaling = self.exponential_base.is_some() && asym;
        if self.n_completed.iter().all(|&c| c == 0.0) {
            self.reset_reward_state();
        }
    }

    #[inline]
    fn mean_at(&self, i: usize) -> f64 {
        let d = self.divs[i].max(1e-7);
        if self.use_exponential_scaling {
            self.s[i] - d.ln()
        } else {
            self.s[i] / d
        }
    }

    #[inline]
    fn have_obs_range(&self) -> bool {
        if self.use_exponential_scaling && self.asymmetric_scaling {
            self.obs_max.is_finite()
        } else {
            self.obs_min.is_finite() && self.obs_max.is_finite() && self.obs_max > self.obs_min
        }
    }

    fn impute_worst_reward(&self) -> f64 {
        if self.asymmetric_scaling {
            return if self.use_exponential_scaling {
                f64::NEG_INFINITY
            } else {
                0.0
            };
        }
        let (mut count, mut mean, mut m2, mut mu_min) = (0usize, 0.0, 0.0, f64::INFINITY);
        for i in 0..self.arms.len() {
            if self.effective_n_at(i) > 0.0 {
                let m = self.mean_at(i);
                mu_min = mu_min.min(m);
                count += 1;
                let delta = m - mean;
                mean += delta / count as f64;
                m2 += delta * (m - mean);
            }
        }
        if count == 0 {
            return 0.0;
        }
        let sigma = if count >= 2 {
            let s = (m2 / (count - 1) as f64).sqrt();
            if s.is_finite() && s > 0.0 { s } else { 1.0 }
        } else {
            1.0
        };
        mu_min - sigma
    }

    pub(super) fn update_reward(
        &mut self,
        i: usize,
        reward: Option<f64>,
        parent_baseline: Option<f64>,
        impute_worst: bool,
    ) -> (f64, f64, f64, bool) {
        let valid = reward.filter(|v| v.is_finite());
        let is_real = valid.is_some();
        let r_raw = valid.unwrap_or_else(|| {
            if impute_worst {
                self.impute_worst_reward()
            } else if self.asymmetric_scaling && self.use_exponential_scaling {
                f64::NEG_INFINITY
            } else {
                0.0
            }
        });
        let pbase = parent_baseline.map(|b| if b.is_finite() { b } else { self.baseline });
        let eff_base = match (self.shift_by_parent, self.shift_by_baseline) {
            (true, true) => pbase.map_or(self.baseline, |b| b.max(self.baseline)),
            (false, true) => self.baseline,
            (true, false) => pbase.unwrap_or(self.baseline),
            (false, false) => 0.0,
        };
        let mut r = r_raw - eff_base;
        if self.asymmetric_scaling {
            r = r.max(0.0);
        }
        self.divs[i] += 1.0;
        self.n_completed[i] += 1.0;
        let contrib = if self.use_exponential_scaling && self.asymmetric_scaling {
            let z = r * self.exponential_base.unwrap_or(1.0);
            let c = if self.shift_by_baseline {
                logexpm1(z)
            } else {
                z
            };
            self.s[i] = logadd(self.s[i], c);
            if self.adaptive_scale && is_real && c > self.obs_max {
                self.obs_max = c;
            }
            c
        } else {
            self.s[i] += r;
            if self.adaptive_scale && is_real {
                self.obs_max = self.obs_max.max(r);
                self.obs_min = self.obs_min.min(r);
            }
            r
        };
        (r, contrib, eff_base, is_real)
    }

    /// Applies multiplicative decay matching Shinka `AsymmetricUCB.decay` (zero-alloc).
    pub fn decay(&mut self, factor: f64) {
        if !(factor > 0.0 && factor <= 1.0) {
            return;
        }
        for d in &mut self.divs {
            *d *= factor;
        }
        let one_minus = 1.0 - factor;
        if self.use_exponential_scaling && self.asymmetric_scaling {
            let ln_f = factor.ln();
            for s in &mut self.s {
                if *s != f64::NEG_INFINITY {
                    *s = decay_log_val(*s, ln_f, one_minus);
                }
            }
            if self.adaptive_scale && self.obs_max.is_finite() {
                let mmax = (0..self.arms.len())
                    .map(|i| self.mean_at(i))
                    .fold(f64::NEG_INFINITY, f64::max);
                self.obs_max = decay_log_val(self.obs_max, ln_f, one_minus).max(mmax);
            }
        } else {
            for s in &mut self.s {
                *s *= factor;
            }
            if self.adaptive_scale && self.have_obs_range() {
                let (mut mmax, mut mmin) = (f64::NEG_INFINITY, f64::INFINITY);
                for i in 0..self.arms.len() {
                    let m = self.mean_at(i);
                    mmax = mmax.max(m);
                    mmin = mmin.min(m);
                }
                self.obs_max = (self.obs_max * factor + one_minus * mmax).max(mmax);
                self.obs_min = (self.obs_min * factor + one_minus * mmin).min(mmin);
            }
        }
    }

    pub(super) fn fill_available_idx(&mut self, available: &[ArmId]) -> Result<()> {
        self.scratch.idx.clear();
        for a in available {
            if let Some(i) = self.arms.iter().position(|x| x == a) {
                self.scratch.idx.push(i);
            }
        }
        if self.scratch.idx.is_empty() {
            return Err(BrachisError::Validation("no available bandit arms".into()));
        }
        Ok(())
    }

    pub(super) fn draw_from_probs(rng: &mut ChaCha8Rng, idx: &[usize], probs: &[f64]) -> usize {
        let (draw, mut acc, mut chosen) = (rng.random::<f64>(), 0.0, idx[idx.len() - 1]);
        for (&i, &p) in idx.iter().zip(probs) {
            acc += p;
            if draw <= acc {
                chosen = i;
                break;
            }
        }
        chosen
    }

    pub(super) fn export_reward_json(
        &self,
        extra_vecs: &[(&str, &Vec<f64>)],
        extra_scalars: &[(&str, f64)],
    ) -> Value {
        let mut nf_vecs = vec![
            ("n_submitted", &self.n_submitted),
            ("n_completed", &self.n_completed),
            ("s", &self.s),
            ("divs", &self.divs),
            ("recent_delivered", &self.reliability.recent_delivered),
            ("recent_failed", &self.reliability.recent_failed),
            ("n_failed", &self.reliability.n_failed),
        ];
        nf_vecs.extend_from_slice(extra_vecs);
        let mut nf_scalars = vec![("obs_max", self.obs_max), ("obs_min", self.obs_min)];
        nf_scalars.extend_from_slice(extra_scalars);
        BanditStateCodec::encode_document(
            vec![
                (
                    "arm_names",
                    Value::Array(self.arm_names.iter().cloned().map(Value::String).collect()),
                ),
                ("baseline", Value::from(self.baseline)),
            ],
            &nf_vecs,
            &nf_scalars,
        )
    }

    pub(super) fn import_reward_fields(
        &mut self,
        state: &Map<String, Value>,
        nf: &BTreeSet<String>,
        extra_corrupted: bool,
    ) -> Result<bool> {
        let n = self.arms.len();
        self.n_submitted = decode_f64_vec(state, "n_submitted", nf, n)?;
        self.n_completed = decode_f64_vec(state, "n_completed", nf, n)?;
        self.s = decode_f64_vec(state, "s", nf, n)?;
        self.divs = decode_f64_vec(state, "divs", nf, n)?;
        if let Some(b) = state.get("baseline") {
            let bv = decode_f64(b, nf.contains("baseline"))?;
            if bv.is_finite() {
                self.baseline = bv;
            }
        }
        let reset = extra_corrupted
            || (!self.use_exponential_scaling && self.s.contains(&f64::NEG_INFINITY))
            || self.s.iter().any(|&v| v == f64::INFINITY || v.is_nan())
            || self.divs.iter().any(|&v| !v.is_finite())
            || self.n_submitted.iter().any(|&v| !v.is_finite())
            || self.n_completed.iter().any(|&v| !v.is_finite());
        if reset {
            self.n_submitted.fill(0.0);
            self.n_completed.fill(0.0);
            self.divs.fill(0.0);
            self.reset_reward_state();
        } else {
            if let Some(v) = state.get("obs_max") {
                self.obs_max = decode_f64(v, nf.contains("obs_max"))?;
            }
            if let Some(v) = state.get("obs_min") {
                self.obs_min = decode_f64(v, nf.contains("obs_min"))?;
            }
        }
        self.reliability.ensure_len(n);
        for (k, dst) in [
            ("recent_delivered", &mut self.reliability.recent_delivered),
            ("recent_failed", &mut self.reliability.recent_failed),
            ("n_failed", &mut self.reliability.n_failed),
        ] {
            if state.contains_key(k) {
                *dst = decode_f64_vec(state, k, nf, n)?;
            }
        }
        self.reliability.forgive_on_load();
        Ok(reset)
    }
}
