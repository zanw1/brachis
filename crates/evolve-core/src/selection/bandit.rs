//! Multi-armed bandit schedulers ported from ShinkaEvolve and AdaEvolve sharing [`BanditCore`].

use std::collections::BTreeSet;
use std::ops::{Deref, DerefMut};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{Map, Value};
use statrs::distribution::Beta;
use crate::error::{EvolveError, Result};
use crate::model::{AdaptiveSignal, ArmOutcome};
use crate::traits::ArmScheduler;

pub const SHINKA_STATE_FORMAT: &str = "shinka-bandit-state";
pub const SHINKA_STATE_VERSION: u64 = 2;
const FAILURES_KEPT_ON_LOAD: f64 = 0.5;

/// Numerically stable `log(exp(x_log) + exp(y_log))`.
pub fn logadd(x_log: f64, y_log: f64) -> f64 {
    if x_log == f64::NEG_INFINITY { return y_log; }
    if y_log == f64::NEG_INFINITY { return x_log; }
    let m = x_log.max(y_log);
    if !m.is_finite() { m } else { m + ((x_log - m).exp() + (y_log - m).exp()).ln() }
}

/// Numerically stable `log(exp(a_log) - exp(b_log))` (returns `-inf` when `a < b`).
pub fn logdiffexp(a_log: f64, b_log: f64) -> f64 {
    let d = a_log - b_log;
    if d < 0.0 || d.is_nan() { f64::NEG_INFINITY } else { a_log + (-(-d).exp()).ln_1p() }
}

/// Numerically stable `log(exp(z) - 1)` matching Shinka `_logexpm1`.
pub fn logexpm1(z: f64) -> f64 {
    if z > 50.0 { z } else if z <= 0.0 { f64::NEG_INFINITY } else { z.exp_m1().ln() }
}

#[inline]
fn decay_log_val(val: f64, ln_f: f64, one_minus: f64) -> f64 {
    let log1p_term = if val > 0.0 { val + (one_minus + (-val).exp()).ln() } else { (one_minus * val.exp()).ln_1p() };
    val + ln_f - log1p_term
}

/// Strict JSON v2 non-finite float encoder/decoder matching `shinka/llm/bandit_state.py`.
pub struct BanditStateCodec;

impl BanditStateCodec {
    /// Wraps fields into strict JSON v2 with `format`, `version`, `non_finite_fields`, `state`.
    pub fn encode_document(raw_fields: Vec<(&str, Value)>, non_finite_values: &[(&str, &Vec<f64>)], non_finite_scalars: &[(&str, f64)]) -> Value {
        let (mut state_map, mut nf_fields, mut seen) = (Map::new(), Vec::new(), BTreeSet::new());
        for (k, v) in raw_fields { state_map.insert(k.to_owned(), v); }
        for &(k, vals) in non_finite_values {
            let nf = vals.iter().any(|x| !x.is_finite());
            if nf && seen.insert(k) { nf_fields.push(k.to_owned()); }
            state_map.insert(k.to_owned(), Value::Array(vals.iter().map(|&x| if nf { encode_f64_tagged(x) } else { Value::from(x) }).collect()));
        }
        for &(k, val) in non_finite_scalars {
            let nf = !val.is_finite();
            if nf && seen.insert(k) { nf_fields.push(k.to_owned()); }
            state_map.insert(k.to_owned(), if nf { encode_f64_tagged(val) } else { Value::from(val) });
        }
        serde_json::json!({ "format": SHINKA_STATE_FORMAT, "version": SHINKA_STATE_VERSION, "non_finite_fields": nf_fields, "state": state_map })
    }

    /// Validates and extracts `(state_map, non_finite_field_set)` from strict JSON v1/v2.
    pub fn decode_document(doc: &Value) -> Result<(&Map<String, Value>, BTreeSet<String>)> {
        let obj = doc.as_object().ok_or_else(|| EvolveError::Validation("bandit state must be a JSON object".into()))?;
        if obj.get("format").and_then(Value::as_str) != Some(SHINKA_STATE_FORMAT) {
            return Err(EvolveError::Validation(format!("unknown bandit state format: {:?}", obj.get("format"))));
        }
        if !matches!(obj.get("version").and_then(Value::as_u64), Some(1 | 2)) {
            return Err(EvolveError::Validation(format!("unsupported bandit state version: {:?}", obj.get("version"))));
        }
        let state = obj.get("state").and_then(Value::as_object).ok_or_else(|| EvolveError::Validation("bandit state missing 'state' object".into()))?;
        let mut nf = BTreeSet::new();
        if let Some(arr) = obj.get("non_finite_fields") {
            for item in arr.as_array().ok_or_else(|| EvolveError::Validation("non_finite_fields must be an array".into()))? {
                nf.insert(item.as_str().ok_or_else(|| EvolveError::Validation("non_finite_fields entries must be strings".into()))?.to_owned());
            }
        }
        Ok((state, nf))
    }
}

/// Encodes non-finite floats as strict JSON strings (`"NaN"`, `"Infinity"`, `"-Infinity"`).
pub(crate) fn encode_f64_tagged(v: f64) -> Value {
    if v.is_nan() { Value::String("NaN".into()) } else if v == f64::INFINITY { Value::String("Infinity".into()) }
    else if v == f64::NEG_INFINITY { Value::String("-Infinity".into()) } else { Value::from(v) }
}

fn decode_f64(val: &Value, allow_tagged: bool) -> Result<f64> {
    if let Some(f) = val.as_f64() { return Ok(f); }
    if allow_tagged && let Some(s) = val.as_str() {
        return match s {
            "Infinity" => Ok(f64::INFINITY), "-Infinity" => Ok(f64::NEG_INFINITY), "NaN" => Ok(f64::NAN),
            other => Err(EvolveError::Validation(format!("invalid non-finite float string '{other}'"))),
        };
    }
    Err(EvolveError::Validation(format!("expected float value, got {val}")))
}

fn decode_f64_vec(state: &Map<String, Value>, key: &str, nf: &BTreeSet<String>, len: usize) -> Result<Vec<f64>> {
    let Some(val) = state.get(key) else { return Ok(vec![0.0; len]); };
    let arr = val.as_array().ok_or_else(|| EvolveError::Validation(format!("bandit field '{key}' must be an array")))?;
    let tagged = nf.contains(key);
    arr.iter().map(|v| decode_f64(v, tagged)).collect()
}

/// Shared per-arm delivery/failure reliability tracker matching Shinka `BanditBase`.
#[derive(Debug, Clone)]
pub struct ReliabilityTracker {
    pub failure_memory: f64,
    pub recent_delivered: Vec<f64>,
    pub recent_failed: Vec<f64>,
    pub n_failed: Vec<f64>,
}

impl ReliabilityTracker {
    /// Creates a reliability tracker with `n_arms` slots and `failure_memory` window.
    pub fn new(n_arms: usize, failure_memory: f64) -> Self {
        let mem = if failure_memory == 0.0 || failure_memory >= 1.0 { failure_memory } else { 10.0 };
        Self { failure_memory: mem, recent_delivered: vec![0.0; n_arms], recent_failed: vec![0.0; n_arms], n_failed: vec![0.0; n_arms] }
    }

    fn record_outcome(&mut self, i: usize, delivered: bool) {
        if self.failure_memory == 0.0 { return; }
        let keep = 1.0 - 1.0 / self.failure_memory;
        self.recent_delivered[i] *= keep;
        self.recent_failed[i] *= keep;
        if delivered { self.recent_delivered[i] += 1.0; } else { self.recent_failed[i] += 1.0; }
    }

    /// Records a usable delivered proposal for arm `i`.
    pub fn record_delivered(&mut self, i: usize) { self.record_outcome(i, true); }

    /// Records a failed proposal for arm `i`.
    pub fn record_failed(&mut self, i: usize) { self.n_failed[i] += 1.0; self.record_outcome(i, false); }

    /// Forgets half of remembered failures on checkpoint resume.
    pub fn forgive_on_load(&mut self) {
        if self.failure_memory > 0.0 {
            let half_limit = self.failure_memory / 2.0;
            for (d, f) in self.recent_delivered.iter_mut().zip(&mut self.recent_failed) {
                if !d.is_finite() || !f.is_finite() || *d < 0.0 || *f < 0.0 { *d = 0.0; *f = 0.0; continue; }
                let half_total = *d / 2.0 + *f / 2.0;
                if half_total > half_limit * (1.0 + 1e-9) { let s = half_limit / half_total.max(0.5); *d *= s; *f *= s; }
            }
        }
        for nf in &mut self.n_failed { if !nf.is_finite() || *nf < 0.0 { *nf = 0.0; } }
        for f in &mut self.recent_failed { *f *= FAILURES_KEPT_ON_LOAD; }
    }

    #[inline]
    fn rel_at(&self, i: usize) -> f64 {
        if self.failure_memory == 0.0 { return 1.0; }
        let assumed = (1.0 - (self.recent_delivered[i] + self.recent_failed[i]) / self.failure_memory).clamp(0.0, 1.0);
        let del = assumed + self.recent_delivered[i];
        del / (del + self.recent_failed[i])
    }

    /// Computes reliability in `[0.0, 1.0]` for each arm.
    pub fn reliability(&self) -> Vec<f64> { (0..self.recent_delivered.len()).map(|i| self.rel_at(i)).collect() }

    #[allow(clippy::too_many_arguments)]
    fn weight_probs_into(&self, probs: &[f64], eligible: &[bool], idx: &[usize], rel: &mut Vec<f64>, relative: &mut Vec<f64>, kept: &mut Vec<f64>, out: &mut Vec<f64>) {
        let (n, mut n_el, mut all_one, mut best) = (probs.len(), 0usize, true, 0.0f64);
        rel.clear();
        for (k, &i) in idx.iter().enumerate() {
            let r = self.rel_at(i);
            rel.push(r);
            all_one &= r == 1.0;
            if eligible[k] { n_el += 1; best = best.max(r); }
        }
        out.clear();
        if n_el == 0 || all_one { out.extend_from_slice(probs); return; }
        relative.clear(); kept.clear();
        let mut sum_kept = 0.0f64;
        for k in 0..n {
            let r_norm = if best > 0.0 { (rel[k] / best).min(1.0) } else { 1.0 };
            let kp = probs[k] * r_norm;
            relative.push(r_norm); kept.push(kp); sum_kept += kp;
        }
        out.extend_from_slice(kept);
        for k in 0..n {
            let lost = probs[k] - kept[k];
            if lost <= 0.0 { continue; }
            let sum_o = sum_kept - kept[k];
            if sum_o > 0.0 {
                for j in 0..n { if j != k { out[j] += lost * kept[j] / sum_o; } }
            } else {
                let sum_rel: f64 = (0..n).filter(|&j| eligible[j] && j != k).map(|j| relative[j]).sum();
                if sum_rel > 0.0 { for j in 0..n { if eligible[j] && j != k { out[j] += lost * relative[j] / sum_rel; } } }
                else { out[k] += lost; }
            }
        }
        let base_probe = 1.0 / (n_el as f64 * (1.0 + self.failure_memory));
        let probe_at = |k: usize| if eligible[k] { (if probs[k] > 0.0 { probs[k] } else { f64::INFINITY }).min(base_probe) * (1.0 - rel[k]) } else { 0.0 };
        let keep_scale = 1.0 - (0..n).map(probe_at).sum::<f64>();
        for (k, val) in out.iter_mut().enumerate().take(n) { *val = *val * keep_scale + probe_at(k); }
    }

    /// Scales selection probabilities by relative arm reliability and reserves probe share.
    pub fn weight_probs(&self, probs: &[f64], eligible: &[bool], idx: &[usize]) -> Vec<f64> {
        let (mut rel, mut rlt, mut kp, mut out) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        self.weight_probs_into(probs, eligible, idx, &mut rel, &mut rlt, &mut kp, &mut out);
        out
    }

    /// Ensures the tracker has at least `len` slots.
    pub fn ensure_len(&mut self, len: usize) {
        if self.recent_delivered.len() < len {
            self.recent_delivered.resize(len, 0.0);
            self.recent_failed.resize(len, 0.0);
            self.n_failed.resize(len, 0.0);
        }
    }

    /// Appends one zero-initialized arm slot.
    pub fn push_arm(&mut self) { self.recent_delivered.push(0.0); self.recent_failed.push(0.0); self.n_failed.push(0.0); }
}

#[derive(Debug, Clone, Default)]
struct BanditScratch {
    idx: Vec<usize>, unseen: Vec<usize>, scores: Vec<f64>, probs: Vec<f64>,
    out: Vec<f64>, a: Vec<f64>, b: Vec<f64>, c: Vec<f64>, eligible: Vec<bool>,
}

#[allow(clippy::too_many_arguments)]
fn epsilon_greedy_into(scores: &[f64], idx: &[usize], epsilon: f64, reliability: &ReliabilityTracker, sc_probs: &mut Vec<f64>, sc_el: &mut Vec<bool>, a: &mut Vec<f64>, b: &mut Vec<f64>, c: &mut Vec<f64>, out: &mut Vec<f64>) {
    let (n, max_s) = (idx.len(), scores.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let n_win = scores.iter().filter(|&&s| s == max_s).count();
    sc_probs.clear(); sc_el.clear(); sc_el.resize(n, true);
    if n_win == n { sc_probs.resize(n, 1.0 / n as f64); } else {
        let (pw, pl) = ((1.0 - epsilon) / n_win as f64, epsilon / (n - n_win) as f64);
        sc_probs.extend(scores.iter().map(|&s| if s == max_s { pw } else { pl }));
    }
    reliability.weight_probs_into(sc_probs, sc_el, idx, a, b, c, out);
}

fn percentile_sorted(values: &mut [f64], pct: f64) -> f64 {
    if values.is_empty() { return 0.0; }
    values.sort_unstable_by(|a, b| a.total_cmp(b));
    if values.len() == 1 { return values[0]; }
    let rank = (pct.clamp(0.0, 100.0) / 100.0) * (values.len() - 1) as f64;
    let (lo, hi) = (rank.floor() as usize, rank.ceil() as usize);
    values[lo] + (rank - lo as f64) * (values[hi] - values[lo])
}

#[allow(clippy::too_many_arguments)]
fn blend_cost_scores(idx: &[usize], num: f64, scores: &mut [f64], n_costs: &[f64], total_costs: &[f64], min_c: f64, max_c: f64, aware_coef: f64, exp_coef: f64, power: f64, ref_pct: f64, mean_costs: &mut Vec<f64>, obs_means: &mut Vec<f64>, ratios: &mut Vec<f64>) {
    if aware_coef <= 0.0 || !max_c.is_finite() || !min_c.is_finite() || max_c < min_c { return; }
    let cost_range = max_c - min_c;
    mean_costs.clear(); obs_means.clear();
    for &i in idx {
        let mc = total_costs[i] / n_costs[i].max(1.0);
        mean_costs.push(mc);
        if n_costs[i] > 0.0 { obs_means.push(mc); }
    }
    let floor = 1e-7;
    let cost_ref = if obs_means.is_empty() { floor } else { percentile_sorted(obs_means, ref_pct).max(floor) };
    ratios.clear();
    let mut r_max = 1e-9f64;
    for (k, &i) in idx.iter().enumerate() {
        let denom = if n_costs[i] > 0.0 { (mean_costs[k] - exp_coef * cost_range * (num / n_costs[i].max(1.0)).sqrt()).max(floor) } else { mean_costs[k].max(cost_ref) };
        let ratio = cost_ref / denom;
        r_max = r_max.max(ratio); ratios.push(ratio);
    }
    for (sc, &r) in scores.iter_mut().zip(ratios.iter()) { *sc = (1.0 - aware_coef) * *sc + aware_coef * (r / r_max).powf(power); }
}

/// Shared state, RNG, reliability tracker, reward accumulation, and JSON v2 codec for all bandits.
#[derive(Debug, Clone)]
pub struct BanditCore<ArmId> {
    pub arms: Vec<ArmId>, pub arm_names: Vec<String>,
    pub epsilon: f64, pub auto_decay: Option<f64>,
    pub shift_by_baseline: bool, pub shift_by_parent: bool,
    pub adaptive_scale: bool, pub asymmetric_scaling: bool,
    pub exponential_base: Option<f64>, pub use_exponential_scaling: bool,
    pub baseline: f64,
    pub n_submitted: Vec<f64>, pub n_completed: Vec<f64>,
    pub s: Vec<f64>, pub divs: Vec<f64>,
    pub obs_max: f64, pub obs_min: f64,
    pub reliability: ReliabilityTracker,
    rng: ChaCha8Rng, scratch: BanditScratch,
}

impl<ArmId: Clone + Eq + Send + Sync> BanditCore<ArmId> {
    /// Creates a shared bandit core with `arms`, default `epsilon`, reliability window, and `seed`.
    pub fn new(arms: Vec<ArmId>, arm_names: Vec<String>, epsilon: f64, failure_memory: f64, seed: u64) -> Self {
        let n = arms.len();
        Self {
            arms, arm_names, epsilon, auto_decay: Some(0.95),
            shift_by_baseline: true, shift_by_parent: true, adaptive_scale: true,
            asymmetric_scaling: true, exponential_base: Some(1.0), use_exponential_scaling: true,
            baseline: 0.0, n_submitted: vec![0.0; n], n_completed: vec![0.0; n],
            s: vec![f64::NEG_INFINITY; n], divs: vec![0.0; n],
            obs_max: f64::NEG_INFINITY, obs_min: f64::NEG_INFINITY,
            reliability: ReliabilityTracker::new(n, failure_memory),
            rng: ChaCha8Rng::seed_from_u64(seed), scratch: BanditScratch::default(),
        }
    }

    /// Appends a new arm if absent, preserving all existing statistics.
    pub fn add_arm(&mut self, arm: ArmId, name: String) -> bool {
        if self.arms.iter().any(|a| a == &arm) { return false; }
        self.arms.push(arm); self.arm_names.push(name);
        self.n_submitted.push(0.0); self.n_completed.push(0.0); self.divs.push(0.0);
        self.s.push(if self.use_exponential_scaling { f64::NEG_INFINITY } else { 0.0 });
        self.reliability.push_arm();
        true
    }

    /// Resolves `arm` to its slot index via linear scan (`ArmId` requires only `Eq`).
    #[inline]
    pub fn resolve_idx(&self, arm: &ArmId) -> Option<usize> { self.arms.iter().position(|a| a == arm) }

    #[inline]
    fn effective_n_at(&self, i: usize) -> f64 { self.n_submitted[i].max(self.n_completed[i]) }

    /// Effective pull count per arm using async virtual loss: `max(n_submitted, n_completed)`.
    pub fn effective_n(&self) -> Vec<f64> { (0..self.arms.len()).map(|i| self.effective_n_at(i)).collect() }

    /// Updates run baseline score if `baseline` is finite.
    pub fn set_baseline(&mut self, baseline: f64) { if baseline.is_finite() { self.baseline = baseline; } }

    fn reset_reward_state(&mut self) {
        if self.use_exponential_scaling {
            self.s.fill(f64::NEG_INFINITY); self.obs_max = f64::NEG_INFINITY; self.obs_min = f64::NEG_INFINITY;
        } else {
            self.s.fill(0.0);
            self.obs_min = if self.asymmetric_scaling { 0.0 } else { f64::INFINITY };
            self.obs_max = if self.asymmetric_scaling { 0.0 } else { f64::NEG_INFINITY };
        }
    }

    /// Configures linear non-asymmetric mode (disables exponential log-space scaling).
    pub fn set_asymmetric_scaling(&mut self, asym: bool) {
        self.asymmetric_scaling = asym;
        self.use_exponential_scaling = self.exponential_base.is_some() && asym;
        if self.n_completed.iter().all(|&c| c == 0.0) { self.reset_reward_state(); }
    }

    #[inline]
    fn mean_at(&self, i: usize) -> f64 {
        let d = self.divs[i].max(1e-7);
        if self.use_exponential_scaling { self.s[i] - d.ln() } else { self.s[i] / d }
    }

    #[inline]
    fn have_obs_range(&self) -> bool {
        if self.use_exponential_scaling && self.asymmetric_scaling { self.obs_max.is_finite() }
        else { self.obs_min.is_finite() && self.obs_max.is_finite() && self.obs_max > self.obs_min }
    }

    fn impute_worst_reward(&self) -> f64 {
        if self.asymmetric_scaling { return if self.use_exponential_scaling { f64::NEG_INFINITY } else { 0.0 }; }
        let (mut count, mut mean, mut m2, mut mu_min) = (0usize, 0.0, 0.0, f64::INFINITY);
        for i in 0..self.arms.len() {
            if self.effective_n_at(i) > 0.0 {
                let m = self.mean_at(i);
                mu_min = mu_min.min(m); count += 1;
                let delta = m - mean; mean += delta / count as f64; m2 += delta * (m - mean);
            }
        }
        if count == 0 { return 0.0; }
        let sigma = if count >= 2 { let s = (m2 / (count - 1) as f64).sqrt(); if s.is_finite() && s > 0.0 { s } else { 1.0 } } else { 1.0 };
        mu_min - sigma
    }

    fn update_reward(&mut self, i: usize, reward: Option<f64>, parent_baseline: Option<f64>, impute_worst: bool) -> (f64, f64, f64, bool) {
        let valid = reward.filter(|v| v.is_finite());
        let is_real = valid.is_some();
        let r_raw = valid.unwrap_or_else(|| {
            if impute_worst { self.impute_worst_reward() }
            else if self.asymmetric_scaling && self.use_exponential_scaling { f64::NEG_INFINITY } else { 0.0 }
        });
        let pbase = parent_baseline.map(|b| if b.is_finite() { b } else { self.baseline });
        let eff_base = match (self.shift_by_parent, self.shift_by_baseline) {
            (true, true) => pbase.map_or(self.baseline, |b| b.max(self.baseline)),
            (false, true) => self.baseline, (true, false) => pbase.unwrap_or(self.baseline), (false, false) => 0.0,
        };
        let mut r = r_raw - eff_base;
        if self.asymmetric_scaling { r = r.max(0.0); }
        self.divs[i] += 1.0; self.n_completed[i] += 1.0;
        let contrib = if self.use_exponential_scaling && self.asymmetric_scaling {
            let z = r * self.exponential_base.unwrap_or(1.0);
            let c = if self.shift_by_baseline { logexpm1(z) } else { z };
            self.s[i] = logadd(self.s[i], c);
            if self.adaptive_scale && is_real && c > self.obs_max { self.obs_max = c; }
            c
        } else {
            self.s[i] += r;
            if self.adaptive_scale && is_real { self.obs_max = self.obs_max.max(r); self.obs_min = self.obs_min.min(r); }
            r
        };
        (r, contrib, eff_base, is_real)
    }

    /// Applies multiplicative decay matching Shinka `AsymmetricUCB.decay` (zero-alloc).
    pub fn decay(&mut self, factor: f64) {
        if !(factor > 0.0 && factor <= 1.0) { return; }
        for d in &mut self.divs { *d *= factor; }
        let one_minus = 1.0 - factor;
        if self.use_exponential_scaling && self.asymmetric_scaling {
            let ln_f = factor.ln();
            for s in &mut self.s { if *s != f64::NEG_INFINITY { *s = decay_log_val(*s, ln_f, one_minus); } }
            if self.adaptive_scale && self.obs_max.is_finite() {
                let mmax = (0..self.arms.len()).map(|i| self.mean_at(i)).fold(f64::NEG_INFINITY, f64::max);
                self.obs_max = decay_log_val(self.obs_max, ln_f, one_minus).max(mmax);
            }
        } else {
            for s in &mut self.s { *s *= factor; }
            if self.adaptive_scale && self.have_obs_range() {
                let (mut mmax, mut mmin) = (f64::NEG_INFINITY, f64::INFINITY);
                for i in 0..self.arms.len() { let m = self.mean_at(i); mmax = mmax.max(m); mmin = mmin.min(m); }
                self.obs_max = (self.obs_max * factor + one_minus * mmax).max(mmax);
                self.obs_min = (self.obs_min * factor + one_minus * mmin).min(mmin);
            }
        }
    }

    fn fill_available_idx(&mut self, available: &[ArmId]) -> Result<()> {
        self.scratch.idx.clear();
        for a in available { if let Some(i) = self.arms.iter().position(|x| x == a) { self.scratch.idx.push(i); } }
        if self.scratch.idx.is_empty() { return Err(EvolveError::Validation("no available bandit arms".into())); }
        Ok(())
    }

    fn draw_from_probs(rng: &mut ChaCha8Rng, idx: &[usize], probs: &[f64]) -> usize {
        let (draw, mut acc, mut chosen) = (rng.random::<f64>(), 0.0, idx[idx.len() - 1]);
        for (&i, &p) in idx.iter().zip(probs) { acc += p; if draw <= acc { chosen = i; break; } }
        chosen
    }

    fn export_reward_json(&self, extra_vecs: &[(&str, &Vec<f64>)], extra_scalars: &[(&str, f64)]) -> Value {
        let mut nf_vecs = vec![
            ("n_submitted", &self.n_submitted), ("n_completed", &self.n_completed),
            ("s", &self.s), ("divs", &self.divs),
            ("recent_delivered", &self.reliability.recent_delivered),
            ("recent_failed", &self.reliability.recent_failed), ("n_failed", &self.reliability.n_failed),
        ];
        nf_vecs.extend_from_slice(extra_vecs);
        let mut nf_scalars = vec![("obs_max", self.obs_max), ("obs_min", self.obs_min)];
        nf_scalars.extend_from_slice(extra_scalars);
        BanditStateCodec::encode_document(
            vec![("arm_names", Value::Array(self.arm_names.iter().cloned().map(Value::String).collect())), ("baseline", Value::from(self.baseline))],
            &nf_vecs, &nf_scalars,
        )
    }

    fn import_reward_fields(&mut self, state: &Map<String, Value>, nf: &BTreeSet<String>, extra_corrupted: bool) -> Result<bool> {
        let n = self.arms.len();
        self.n_submitted = decode_f64_vec(state, "n_submitted", nf, n)?;
        self.n_completed = decode_f64_vec(state, "n_completed", nf, n)?;
        self.s = decode_f64_vec(state, "s", nf, n)?;
        self.divs = decode_f64_vec(state, "divs", nf, n)?;
        if let Some(b) = state.get("baseline") { let bv = decode_f64(b, nf.contains("baseline"))?; if bv.is_finite() { self.baseline = bv; } }
        let reset = extra_corrupted
            || (!self.use_exponential_scaling && self.s.contains(&f64::NEG_INFINITY))
            || self.s.iter().any(|&v| v == f64::INFINITY || v.is_nan())
            || self.divs.iter().any(|&v| !v.is_finite())
            || self.n_submitted.iter().any(|&v| !v.is_finite())
            || self.n_completed.iter().any(|&v| !v.is_finite());
        if reset {
            self.n_submitted.fill(0.0); self.n_completed.fill(0.0); self.divs.fill(0.0); self.reset_reward_state();
        } else {
            if let Some(v) = state.get("obs_max") { self.obs_max = decode_f64(v, nf.contains("obs_max"))?; }
            if let Some(v) = state.get("obs_min") { self.obs_min = decode_f64(v, nf.contains("obs_min"))?; }
        }
        self.reliability.ensure_len(n);
        for (k, dst) in [("recent_delivered", &mut self.reliability.recent_delivered), ("recent_failed", &mut self.reliability.recent_failed), ("n_failed", &mut self.reliability.n_failed)] {
            if state.contains_key(k) { *dst = decode_f64_vec(state, k, nf, n)?; }
        }
        self.reliability.forgive_on_load();
        Ok(reset)
    }
}

macro_rules! impl_deref_core {
    ($ty:ident) => {
        impl<ArmId> Deref for $ty<ArmId> { type Target = BanditCore<ArmId>; fn deref(&self) -> &Self::Target { &self.core } }
        impl<ArmId> DerefMut for $ty<ArmId> { fn deref_mut(&mut self) -> &mut Self::Target { &mut self.core } }
    };
}

#[allow(clippy::too_many_arguments)]
fn norm_mean_raw(s: f64, div: f64, use_exp: bool, asym: bool, adaptive: bool, obs_min: f64, obs_max: f64) -> f64 {
    let d = div.max(1e-7);
    let m = if use_exp { s - d.ln() } else { s / d };
    let have_rng = if use_exp && asym { obs_max.is_finite() } else { obs_min.is_finite() && obs_max.is_finite() && obs_max > obs_min };
    if !adaptive || !have_rng { return if use_exp { m.exp() } else { m }; }
    if use_exp && asym { (m - obs_max).exp() }
    else if use_exp { (logdiffexp(m, obs_min) - logdiffexp(obs_max, obs_min)).exp() }
    else { (m - obs_min) / (obs_max - obs_min).max(1e-9) }
}

/// Shinka `AsymmetricUCB` scheduler with async virtual loss, cost awareness, and JSON v2 serde.
#[derive(Debug, Clone)]
pub struct AsymmetricUcb<ArmId> {
    pub core: BanditCore<ArmId>,
    pub c: f64, pub cost_aware_coef: f64, pub cost_exploration_coef: f64,
    pub cost_power: f64, pub cost_ref_percentile: f64,
    pub n_costs: Vec<f64>, pub total_costs: Vec<f64>,
    pub min_cost_observed: f64, pub max_cost_observed: f64,
}
impl_deref_core!(AsymmetricUcb);

impl<ArmId: Clone + Eq + Send + Sync> AsymmetricUcb<ArmId> {
    /// Creates an `AsymmetricUcb` with Shinka defaults over `arms`.
    pub fn new(arms: Vec<ArmId>, arm_names: Vec<String>, seed: u64) -> Self {
        let n = arms.len();
        Self {
            core: BanditCore::new(arms, arm_names, 0.2, 10.0, seed),
            c: 1.0, cost_aware_coef: 0.0, cost_exploration_coef: 0.1, cost_power: 1.0, cost_ref_percentile: 50.0,
            n_costs: vec![0.0; n], total_costs: vec![0.0; n], min_cost_observed: f64::INFINITY, max_cost_observed: f64::NEG_INFINITY,
        }
    }

    /// Reserves an async in-flight pull for arm index `i`.
    pub fn update_submitted_idx(&mut self, i: usize) -> f64 { self.core.n_submitted[i] += 1.0; self.core.effective_n_at(i) }
    /// Records a delivered proposal for arm index `i`.
    pub fn update_delivered_idx(&mut self, i: usize) { self.core.reliability.record_delivered(i); }
    /// Records a failed proposal (adds non-negative finite `cost` to `total_costs` without incrementing `n_costs`).
    pub fn update_failed_idx(&mut self, i: usize, cost: f64) { self.core.reliability.record_failed(i); if cost.is_finite() && cost >= 0.0 { self.total_costs[i] += cost; } }
    /// Records a delivered proposal's billed cost (increments `n_costs`).
    pub fn update_cost_idx(&mut self, i: usize, cost: f64) {
        if !cost.is_finite() { return; }
        self.total_costs[i] += cost; self.n_costs[i] += 1.0;
        self.max_cost_observed = self.max_cost_observed.max(cost); self.min_cost_observed = self.min_cost_observed.min(cost);
    }
    /// Updates reward statistics for arm index `i` with optional parent baseline.
    pub fn update_reward_idx(&mut self, i: usize, reward: Option<f64>, parent_baseline: Option<f64>) -> (f64, f64) {
        let (r, _, eff_base, _) = self.core.update_reward(i, reward, parent_baseline, true);
        if let Some(factor) = self.core.auto_decay { self.core.decay(factor); }
        (r, eff_base)
    }

    /// Computes `(scores, posterior_probs)` for arm indices `idx` (`scores` is `None` when unseen).
    pub fn posterior_with_scores(&self, idx: &[usize]) -> (Option<Vec<f64>>, Vec<f64>) {
        let mut probs = vec![0.0; self.core.arms.len()];
        if idx.is_empty() { return (None, probs); }
        let unseen: Vec<usize> = idx.iter().copied().filter(|&i| self.core.effective_n_at(i) <= 0.0).collect();
        if !unseen.is_empty() {
            let p = 1.0 / unseen.len() as f64;
            for i in unseen { probs[i] = p; }
            return (None, probs);
        }
        let t: f64 = (0..self.core.arms.len()).map(|i| self.core.effective_n_at(i)).sum();
        let num = 2.0 * t.max(2.0).ln();
        let c = &self.core;
        let mut scores: Vec<f64> = idx.iter().map(|&i| {
            norm_mean_raw(c.s[i], c.divs[i], c.use_exponential_scaling, c.asymmetric_scaling, c.adaptive_scale, c.obs_min, c.obs_max)
                + self.c * (num / c.effective_n_at(i)).sqrt()
        }).collect();
        let (mut mc, mut om, mut rt, mut sp, mut el, mut out) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        blend_cost_scores(idx, num, &mut scores, &self.n_costs, &self.total_costs, self.min_cost_observed, self.max_cost_observed, self.cost_aware_coef, self.cost_exploration_coef, self.cost_power, self.cost_ref_percentile, &mut mc, &mut om, &mut rt);
        epsilon_greedy_into(&scores, idx, c.epsilon, &c.reliability, &mut sp, &mut el, &mut mc, &mut om, &mut rt, &mut out);
        for (&i, p) in idx.iter().zip(out) { probs[i] = p; }
        (Some(scores), probs)
    }
}

impl<ArmId: Clone + Eq + Send + Sync> ArmScheduler<ArmId> for AsymmetricUcb<ArmId> {
    fn select_arm(&mut self, available: &[ArmId], _signal: &AdaptiveSignal) -> Result<ArmId> {
        self.core.fill_available_idx(available)?;
        let c = &mut self.core;
        let sc = &mut c.scratch;
        sc.unseen.clear();
        for &i in &sc.idx { if c.n_submitted[i].max(c.n_completed[i]) <= 0.0 { sc.unseen.push(i); } }
        let chosen = if !sc.unseen.is_empty() {
            sc.unseen[c.rng.random_range(0..sc.unseen.len())]
        } else {
            let t: f64 = c.n_submitted.iter().zip(&c.n_completed).map(|(&a, &b)| a.max(b)).sum();
            let num = 2.0 * t.max(2.0).ln();
            sc.scores.clear();
            for &i in &sc.idx {
                let eff = c.n_submitted[i].max(c.n_completed[i]);
                sc.scores.push(norm_mean_raw(c.s[i], c.divs[i], c.use_exponential_scaling, c.asymmetric_scaling, c.adaptive_scale, c.obs_min, c.obs_max) + self.c * (num / eff).sqrt());
            }
            blend_cost_scores(&sc.idx, num, &mut sc.scores, &self.n_costs, &self.total_costs, self.min_cost_observed, self.max_cost_observed, self.cost_aware_coef, self.cost_exploration_coef, self.cost_power, self.cost_ref_percentile, &mut sc.a, &mut sc.b, &mut sc.c);
            epsilon_greedy_into(&sc.scores, &sc.idx, c.epsilon, &c.reliability, &mut sc.probs, &mut sc.eligible, &mut sc.a, &mut sc.b, &mut sc.c, &mut sc.out);
            BanditCore::<ArmId>::draw_from_probs(&mut c.rng, &sc.idx, &sc.out)
        };
        self.update_submitted_idx(chosen);
        Ok(self.core.arms[chosen].clone())
    }

    fn update(&mut self, arm: &ArmId, outcome: &ArmOutcome) {
        let Some(i) = self.core.resolve_idx(arm) else { return; };
        if outcome.success {
            self.update_delivered_idx(i);
            let _ = self.update_reward_idx(i, Some(outcome.reward), outcome.metadata.get("parent_baseline").copied());
            if outcome.cost.is_finite() && outcome.cost >= 0.0 { self.update_cost_idx(i, outcome.cost); }
        } else { self.update_failed_idx(i, outcome.cost); }
    }

    fn add_arm(&mut self, arm: ArmId, name: String) {
        if self.core.add_arm(arm, name) { self.n_costs.push(0.0); self.total_costs.push(0.0); }
    }

    fn export_state(&self) -> Result<Value> {
        Ok(self.core.export_reward_json(&[("n_costs", &self.n_costs), ("total_costs", &self.total_costs)], &[("min_cost_observed", self.min_cost_observed), ("max_cost_observed", self.max_cost_observed)]))
    }

    fn import_state(&mut self, val: &Value) -> Result<()> {
        let (state, nf) = BanditStateCodec::decode_document(val)?;
        let n = self.core.arms.len();
        self.n_costs = decode_f64_vec(state, "n_costs", &nf, n)?;
        self.total_costs = decode_f64_vec(state, "total_costs", &nf, n)?;
        let _ = self.core.import_reward_fields(state, &nf, false)?;
        let costs_ok = self.n_costs.len() == n && self.total_costs.len() == n
            && self.n_costs.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.total_costs.iter().all(|v| v.is_finite() && *v >= 0.0);
        if costs_ok {
            if let Some(v) = state.get("min_cost_observed") { self.min_cost_observed = decode_f64(v, nf.contains("min_cost_observed"))?; }
            if let Some(v) = state.get("max_cost_observed") { self.max_cost_observed = decode_f64(v, nf.contains("max_cost_observed"))?; }
        } else {
            self.n_costs = vec![0.0; n]; self.total_costs = vec![0.0; n];
            self.min_cost_observed = f64::INFINITY; self.max_cost_observed = f64::NEG_INFINITY;
        }
        Ok(())
    }
}

/// Shinka `ThompsonSampler` with Beta posterior rescaled from `_obs_max` before decay.
#[derive(Debug, Clone)]
pub struct ThompsonSampler<ArmId> {
    pub core: BanditCore<ArmId>,
    pub a_prior: f64, pub b_prior: f64, pub alpha: Vec<f64>, pub beta: Vec<f64>,
}
impl_deref_core!(ThompsonSampler);

impl<ArmId: Clone + Eq + Send + Sync> ThompsonSampler<ArmId> {
    /// Creates a `ThompsonSampler` matching Shinka defaults.
    pub fn new(arms: Vec<ArmId>, arm_names: Vec<String>, seed: u64) -> Self {
        let n = arms.len();
        Self { core: BanditCore::new(arms, arm_names, 0.1, 10.0, seed), a_prior: 1.0, b_prior: 1.0, alpha: vec![1.0; n], beta: vec![1.0; n] }
    }

    /// Updates arm `i` matching Shinka order: `_obs_max` updated before rescaling to `[0, 1]`.
    pub fn update_reward_idx(&mut self, i: usize, reward: Option<f64>, parent_baseline: Option<f64>) -> (f64, f64, f64) {
        let (_, contrib, eff_base, is_real) = self.core.update_reward(i, reward, parent_baseline, false);
        let u = if !is_real { 0.0 }
            else if self.core.use_exponential_scaling && self.core.asymmetric_scaling {
                if self.core.obs_max.is_finite() { (contrib - self.core.obs_max).exp() } else { 0.5 }
            } else if self.core.obs_min.is_finite() && self.core.obs_max.is_finite() && self.core.obs_max > self.core.obs_min {
                ((contrib - self.core.obs_min) / (self.core.obs_max - self.core.obs_min).max(1e-9)).clamp(0.0, 1.0)
            } else { 1.0 / (1.0 + (-contrib).exp()) };
        self.alpha[i] += u; self.beta[i] += 1.0 - u;
        if let Some(factor) = self.core.auto_decay { self.decay(factor); }
        (contrib, u, eff_base)
    }

    /// Applies log-space decay and shrinks Beta parameters back toward `(a_prior, b_prior)`.
    pub fn decay(&mut self, factor: f64) {
        if !(factor > 0.0 && factor <= 1.0) { return; }
        self.core.decay(factor);
        for a in &mut self.alpha { *a = self.a_prior + factor * (*a - self.a_prior); }
        for b in &mut self.beta { *b = self.b_prior + factor * (*b - self.b_prior); }
    }
}

impl<ArmId: Clone + Eq + Send + Sync> ArmScheduler<ArmId> for ThompsonSampler<ArmId> {
    fn select_arm(&mut self, available: &[ArmId], _signal: &AdaptiveSignal) -> Result<ArmId> {
        self.core.fill_available_idx(available)?;
        let c = &mut self.core;
        let sc = &mut c.scratch;
        sc.unseen.clear();
        for &i in &sc.idx { if c.n_completed[i] <= 0.0 && c.reliability.n_failed[i] <= 0.0 { sc.unseen.push(i); } }
        let chosen = if !sc.unseen.is_empty() {
            sc.unseen[c.rng.random_range(0..sc.unseen.len())]
        } else {
            sc.scores.clear();
            for &i in &sc.idx {
                let (a, b) = (self.alpha[i].max(1e-6), self.beta[i].max(1e-6));
                sc.scores.push(Beta::new(a, b).map_or(a / (a + b), |dist| c.rng.sample(dist)));
            }
            epsilon_greedy_into(&sc.scores, &sc.idx, c.epsilon, &c.reliability, &mut sc.probs, &mut sc.eligible, &mut sc.a, &mut sc.b, &mut sc.c, &mut sc.out);
            BanditCore::<ArmId>::draw_from_probs(&mut c.rng, &sc.idx, &sc.out)
        };
        c.n_submitted[chosen] += 1.0;
        Ok(c.arms[chosen].clone())
    }

    fn update(&mut self, arm: &ArmId, outcome: &ArmOutcome) {
        let Some(i) = self.core.resolve_idx(arm) else { return; };
        if outcome.success {
            self.core.reliability.record_delivered(i);
            let _ = self.update_reward_idx(i, Some(outcome.reward), outcome.metadata.get("parent_baseline").copied());
        } else { self.core.reliability.record_failed(i); }
    }

    fn add_arm(&mut self, arm: ArmId, name: String) {
        if self.core.add_arm(arm, name) { self.alpha.push(self.a_prior); self.beta.push(self.b_prior); }
    }

    fn export_state(&self) -> Result<Value> { Ok(self.core.export_reward_json(&[("alpha", &self.alpha), ("beta", &self.beta)], &[])) }

    fn import_state(&mut self, val: &Value) -> Result<()> {
        let (state, nf) = BanditStateCodec::decode_document(val)?;
        let n = self.core.arms.len();
        self.alpha = decode_f64_vec(state, "alpha", &nf, n)?;
        self.beta = decode_f64_vec(state, "beta", &nf, n)?;
        let bad = self.alpha.len() != n || self.beta.len() != n
            || self.alpha.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || self.beta.iter().any(|&v| !v.is_finite() || v <= 0.0);
        if self.core.import_reward_fields(state, &nf, bad)? {
            self.alpha = vec![self.a_prior; n]; self.beta = vec![self.b_prior; n];
        }
        Ok(())
    }
}

/// Shinka `FixedSampler` sampling from normalized static weights with optional reliability scaling.
#[derive(Debug, Clone)]
pub struct FixedWeighted<ArmId> {
    pub core: BanditCore<ArmId>,
    pub probs: Vec<f64>, pub n_pulls: Vec<f64>, pub total_costs: Vec<f64>,
}
impl_deref_core!(FixedWeighted);

impl<ArmId: Clone + Eq + Send + Sync> FixedWeighted<ArmId> {
    /// Creates a fixed weighted scheduler from non-negative `weights`.
    pub fn new(arms: Vec<ArmId>, arm_names: Vec<String>, weights: &[f64], seed: u64) -> Result<Self> {
        let (n, sum) = (arms.len(), weights.iter().copied().sum::<f64>());
        if n == 0 || weights.len() != n || sum <= 0.0 || weights.iter().any(|&w| w < 0.0 || !w.is_finite()) {
            return Err(EvolveError::Validation("FixedWeighted requires matching non-empty finite non-negative weights summing > 0".into()));
        }
        Ok(Self { core: BanditCore::new(arms, arm_names, 0.0, 0.0, seed), probs: weights.iter().map(|&w| w / sum).collect(), n_pulls: vec![0.0; n], total_costs: vec![0.0; n] })
    }
}

impl<ArmId: Clone + Eq + Send + Sync> ArmScheduler<ArmId> for FixedWeighted<ArmId> {
    fn select_arm(&mut self, available: &[ArmId], _signal: &AdaptiveSignal) -> Result<ArmId> {
        self.core.fill_available_idx(available)?;
        let sc = &mut self.core.scratch;
        let (sum, inv_len) = (sc.idx.iter().map(|&i| self.probs[i]).sum::<f64>(), 1.0 / sc.idx.len() as f64);
        sc.probs.clear(); sc.eligible.clear();
        for &i in &sc.idx { let p = if sum > 0.0 { self.probs[i] / sum } else { inv_len }; sc.probs.push(p); sc.eligible.push(p > 0.0); }
        self.core.reliability.weight_probs_into(&sc.probs, &sc.eligible, &sc.idx, &mut sc.a, &mut sc.b, &mut sc.c, &mut sc.out);
        let chosen = BanditCore::<ArmId>::draw_from_probs(&mut self.core.rng, &sc.idx, &sc.out);
        Ok(self.core.arms[chosen].clone())
    }

    fn update(&mut self, arm: &ArmId, outcome: &ArmOutcome) {
        let Some(i) = self.core.resolve_idx(arm) else { return; };
        self.n_pulls[i] += 1.0;
        if outcome.cost.is_finite() { self.total_costs[i] += outcome.cost; }
        if outcome.success { self.core.reliability.record_delivered(i); } else { self.core.reliability.record_failed(i); }
    }

    fn add_arm(&mut self, arm: ArmId, name: String) {
        if self.core.add_arm(arm, name) {
            let p_new = 1.0 / (self.probs.len() as f64 + 1.0);
            for p in &mut self.probs { *p *= 1.0 - p_new; }
            self.probs.push(p_new); self.n_pulls.push(0.0); self.total_costs.push(0.0);
        }
    }

    fn export_state(&self) -> Result<Value> {
        Ok(BanditStateCodec::encode_document(
            vec![("arm_names", Value::Array(self.core.arm_names.iter().cloned().map(Value::String).collect()))],
            &[("p", &self.probs), ("n_pulls", &self.n_pulls), ("total_costs", &self.total_costs)], &[],
        ))
    }

    fn import_state(&mut self, val: &Value) -> Result<()> {
        let (state, nf) = BanditStateCodec::decode_document(val)?;
        let n = self.core.arms.len();
        self.probs = decode_f64_vec(state, "p", &nf, n)?;
        let bad_p = self.probs.len() != n || self.probs.iter().any(|&w| !w.is_finite() || w < 0.0);
        let s: f64 = if bad_p { 0.0 } else { self.probs.iter().sum() };
        if !bad_p && s > 0.0 && s.is_finite() { for p in &mut self.probs { *p /= s; } } else { self.probs = vec![1.0 / n.max(1) as f64; n]; }
        self.n_pulls = decode_f64_vec(state, "n_pulls", &nf, n)?;
        self.total_costs = decode_f64_vec(state, "total_costs", &nf, n)?;
        if self.n_pulls.len() != n || self.n_pulls.iter().any(|&v| !v.is_finite() || v < 0.0) { self.n_pulls = vec![0.0; n]; }
        if self.total_costs.len() != n || self.total_costs.iter().any(|&v| !v.is_finite() || v < 0.0) { self.total_costs = vec![0.0; n]; }
        Ok(())
    }
}

/// AdaEvolve `DecayedMagnitudeUcb` implementing `ArmScheduler<ArmId>` normalized by `f*_global`.
#[derive(Debug, Clone)]
pub struct DecayedMagnitudeUcb<ArmId> {
    pub core: BanditCore<ArmId>,
    pub raw_visits: Vec<u64>, pub decayed_rewards: Vec<f64>, pub decayed_visits: Vec<f64>,
    pub best_per_arm: Vec<f64>, pub global_best_score: f64,
    pub decay: f64, pub ucb_exploration: f64, pub min_visits: u64, pub epsilon: f64,
}
impl_deref_core!(DecayedMagnitudeUcb);

impl<ArmId: Clone + Eq + Send + Sync> DecayedMagnitudeUcb<ArmId> {
    /// Creates a decayed-magnitude UCB scheduler across `arms`.
    pub fn new(arms: Vec<ArmId>, decay: f64, ucb_exploration: f64, min_visits: u64, seed: u64) -> Self {
        let n = arms.len();
        Self {
            core: BanditCore::new(arms, Vec::new(), 0.0, 0.0, seed),
            raw_visits: vec![0; n], decayed_rewards: vec![0.0; n], decayed_visits: vec![0.0; n],
            best_per_arm: vec![f64::NEG_INFINITY; n], global_best_score: f64::NEG_INFINITY,
            decay: decay.clamp(0.0, 1.0), ucb_exploration, min_visits, epsilon: 1e-8,
        }
    }
}

impl<ArmId: Clone + Eq + Send + Sync> ArmScheduler<ArmId> for DecayedMagnitudeUcb<ArmId> {
    fn select_arm(&mut self, available: &[ArmId], signal: &AdaptiveSignal) -> Result<ArmId> {
        self.core.fill_available_idx(available)?;
        let sc = &mut self.core.scratch;
        sc.unseen.clear();
        for &i in &sc.idx { if self.raw_visits[i] < self.min_visits { sc.unseen.push(i); } }
        if !sc.unseen.is_empty() { return Ok(self.core.arms[sc.unseen[self.core.rng.random_range(0..sc.unseen.len())]].clone()); }
        let ln_n = ((signal.iteration as f64) + 1.0).ln().max(0.0);
        let (mut best_i, mut best_u) = (sc.idx[0], f64::NEG_INFINITY);
        for &i in &sc.idx {
            let avg = if self.decayed_visits[i] > 0.0 { self.decayed_rewards[i] / self.decayed_visits[i] } else { 0.0 };
            let u = avg + self.ucb_exploration * (ln_n / self.raw_visits[i].max(1) as f64).sqrt();
            if u > best_u { best_u = u; best_i = i; }
        }
        Ok(self.core.arms[best_i].clone())
    }

    fn update(&mut self, arm: &ArmId, outcome: &ArmOutcome) {
        let Some(i) = self.core.resolve_idx(arm) else { return; };
        let fitness = outcome.reward;
        if !fitness.is_finite() { return; }
        let local_before = self.best_per_arm[i];
        self.raw_visits[i] += 1;
        self.decayed_visits[i] = self.decay * self.decayed_visits[i] + 1.0;
        let gd = if fitness > local_before {
            self.best_per_arm[i] = fitness;
            let norm = if self.global_best_score.is_infinite() { 1.0 } else { ((fitness - local_before) / (self.global_best_score.abs() + self.epsilon)).min(1.0) };
            self.global_best_score = self.global_best_score.max(fitness);
            norm
        } else { 0.0 };
        self.decayed_rewards[i] = self.decay * self.decayed_rewards[i] + gd;
    }

    fn add_arm(&mut self, arm: ArmId, name: String) {
        if self.core.add_arm(arm, name) {
            self.raw_visits.push(0); self.decayed_rewards.push(0.0); self.decayed_visits.push(0.0); self.best_per_arm.push(f64::NEG_INFINITY);
        }
    }

    fn export_state(&self) -> Result<Value> {
        Ok(BanditStateCodec::encode_document(
            vec![("raw_visits", serde_json::json!(self.raw_visits))],
            &[("decayed_rewards", &self.decayed_rewards), ("decayed_visits", &self.decayed_visits), ("best_per_arm", &self.best_per_arm)],
            &[("global_best_score", self.global_best_score)],
        ))
    }

    fn import_state(&mut self, val: &Value) -> Result<()> {
        let (state, nf) = BanditStateCodec::decode_document(val)?;
        let n = self.core.arms.len();
        if let Some(arr) = state.get("raw_visits").and_then(Value::as_array) {
            let parsed: Vec<u64> = arr.iter().map(|v| v.as_u64().unwrap_or(0)).collect();
            self.raw_visits = parsed; self.raw_visits.resize(n, 0);
        }
        self.decayed_rewards = decode_f64_vec(state, "decayed_rewards", &nf, n)?;
        self.decayed_visits = decode_f64_vec(state, "decayed_visits", &nf, n)?;
        self.best_per_arm = decode_f64_vec(state, "best_per_arm", &nf, n)?;
        if self.decayed_rewards.len() != n || self.decayed_visits.len() != n
            || self.decayed_rewards.iter().any(|v| !v.is_finite())
            || self.decayed_visits.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            self.decayed_rewards = vec![0.0; n]; self.decayed_visits = vec![0.0; n];
        }
        if self.best_per_arm.len() != n || self.best_per_arm.iter().any(|v| v.is_nan() || *v == f64::INFINITY) {
            self.best_per_arm = vec![f64::NEG_INFINITY; n];
        }
        if let Some(v) = state.get("global_best_score") {
            let g = decode_f64(v, nf.contains("global_best_score"))?;
            self.global_best_score = if g.is_nan() || g == f64::INFINITY { f64::NEG_INFINITY } else { g };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_json_codec_preserves_nan_arm_name() {
        let mut bandit = AsymmetricUcb::new(
            vec!["alpha".to_owned(), "NaN".to_owned()],
            vec!["alpha".to_owned(), "NaN".to_owned()],
            7,
        );
        let json = bandit.export_state().unwrap();
        assert_eq!(json["format"], "shinka-bandit-state");
        assert_eq!(json["version"], 2);
        assert_eq!(json["state"]["arm_names"][1], "NaN");
        let nf = json["non_finite_fields"].as_array().unwrap();
        assert!(nf.iter().any(|v| v == "s"));
        assert!(!nf.iter().any(|v| v == "arm_names"));
        bandit.import_state(&json).unwrap();
    }
}
