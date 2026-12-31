//! Per-arm delivery/failure reliability tracking and epsilon-greedy probability weighting.

const FAILURES_KEPT_ON_LOAD: f64 = 0.5;

/// Shared per-arm delivery/failure reliability tracker matching Shinka `BanditBase`.
#[derive(Debug, Clone)]
pub struct ReliabilityTracker {
    failure_memory: f64,
    pub(super) recent_delivered: Vec<f64>,
    pub(super) recent_failed: Vec<f64>,
    pub(super) n_failed: Vec<f64>,
}

impl ReliabilityTracker {
    /// Creates a reliability tracker with `n_arms` slots and `failure_memory` window.
    #[must_use]
    pub fn new(n_arms: usize, failure_memory: f64) -> Self {
        let mem = if failure_memory == 0.0 || failure_memory >= 1.0 {
            failure_memory
        } else {
            10.0
        };
        Self {
            failure_memory: mem,
            recent_delivered: vec![0.0; n_arms],
            recent_failed: vec![0.0; n_arms],
            n_failed: vec![0.0; n_arms],
        }
    }

    /// Returns the configured exponential failure-memory horizon.
    #[must_use]
    pub const fn failure_memory(&self) -> f64 {
        self.failure_memory
    }

    /// Returns decayed recent delivery counts per arm.
    #[must_use]
    pub fn recent_delivered(&self) -> &[f64] {
        &self.recent_delivered
    }

    /// Returns decayed recent failure counts per arm.
    #[must_use]
    pub fn recent_failed(&self) -> &[f64] {
        &self.recent_failed
    }

    /// Returns cumulative failure counts per arm.
    #[must_use]
    pub fn n_failed(&self) -> &[f64] {
        &self.n_failed
    }

    fn record_outcome(&mut self, i: usize, delivered: bool) {
        if self.failure_memory == 0.0 {
            return;
        }
        let keep = 1.0 - 1.0 / self.failure_memory;
        self.recent_delivered[i] *= keep;
        self.recent_failed[i] *= keep;
        if delivered {
            self.recent_delivered[i] += 1.0;
        } else {
            self.recent_failed[i] += 1.0;
        }
    }

    /// Records a usable delivered proposal for arm `i`.
    pub fn record_delivered(&mut self, i: usize) {
        self.record_outcome(i, true);
    }

    /// Records a failed proposal for arm `i`.
    pub fn record_failed(&mut self, i: usize) {
        self.n_failed[i] += 1.0;
        self.record_outcome(i, false);
    }

    /// Forgets half of remembered failures on checkpoint resume.
    pub fn forgive_on_load(&mut self) {
        if self.failure_memory > 0.0 {
            let half_limit = self.failure_memory / 2.0;
            for (d, f) in self
                .recent_delivered
                .iter_mut()
                .zip(&mut self.recent_failed)
            {
                if !d.is_finite() || !f.is_finite() || *d < 0.0 || *f < 0.0 {
                    *d = 0.0;
                    *f = 0.0;
                    continue;
                }
                let half_total = *d / 2.0 + *f / 2.0;
                if half_total > half_limit * (1.0 + 1e-9) {
                    let s = half_limit / half_total.max(0.5);
                    *d *= s;
                    *f *= s;
                }
            }
        }
        for nf in &mut self.n_failed {
            if !nf.is_finite() || *nf < 0.0 {
                *nf = 0.0;
            }
        }
        for f in &mut self.recent_failed {
            *f *= FAILURES_KEPT_ON_LOAD;
        }
    }

    #[inline]
    fn rel_at(&self, i: usize) -> f64 {
        if self.failure_memory == 0.0 {
            return 1.0;
        }
        let assumed = (1.0
            - (self.recent_delivered[i] + self.recent_failed[i]) / self.failure_memory)
            .clamp(0.0, 1.0);
        let del = assumed + self.recent_delivered[i];
        del / (del + self.recent_failed[i])
    }

    /// Computes reliability in `[0.0, 1.0]` for each arm.
    #[must_use]
    pub fn reliability(&self) -> Vec<f64> {
        (0..self.recent_delivered.len())
            .map(|i| self.rel_at(i))
            .collect()
    }

    pub(super) fn weight_probs_into(
        &self,
        probs: &[f64],
        eligible: &[bool],
        idx: &[usize],
        scratch: &mut WeightScratch,
    ) {
        let (n, mut n_el, mut all_one, mut best) = (probs.len(), 0usize, true, 0.0f64);
        scratch.rel.clear();
        for (k, &i) in idx.iter().enumerate() {
            let r = self.rel_at(i);
            scratch.rel.push(r);
            all_one &= r == 1.0;
            if eligible[k] {
                n_el += 1;
                best = best.max(r);
            }
        }
        scratch.out.clear();
        if n_el == 0 || all_one {
            scratch.out.extend_from_slice(probs);
            return;
        }
        scratch.relative.clear();
        scratch.kept.clear();
        let mut sum_kept = 0.0f64;
        for (&prob, &rel) in probs.iter().zip(scratch.rel.iter()).take(n) {
            let r_norm = if best > 0.0 {
                (rel / best).min(1.0)
            } else {
                1.0
            };
            let kp = prob * r_norm;
            scratch.relative.push(r_norm);
            scratch.kept.push(kp);
            sum_kept += kp;
        }
        scratch.out.extend_from_slice(&scratch.kept);
        for (k, (&prob, &kept_k)) in probs.iter().zip(scratch.kept.iter()).enumerate().take(n) {
            let lost = prob - kept_k;
            if lost <= 0.0 {
                continue;
            }
            let sum_o = sum_kept - kept_k;
            if sum_o > 0.0 {
                for (j, (out_j, &kept_j)) in scratch
                    .out
                    .iter_mut()
                    .zip(scratch.kept.iter())
                    .enumerate()
                    .take(n)
                {
                    if j != k {
                        *out_j += lost * kept_j / sum_o;
                    }
                }
            } else {
                let sum_rel: f64 = eligible
                    .iter()
                    .zip(scratch.relative.iter())
                    .enumerate()
                    .take(n)
                    .filter(|&(j, (&is_el, _))| is_el && j != k)
                    .map(|(_, (_, &r))| r)
                    .sum();
                if sum_rel > 0.0 {
                    for (j, ((out_j, &is_el), &rel_j)) in scratch
                        .out
                        .iter_mut()
                        .zip(eligible.iter())
                        .zip(scratch.relative.iter())
                        .enumerate()
                        .take(n)
                    {
                        if is_el && j != k {
                            *out_j += lost * rel_j / sum_rel;
                        }
                    }
                } else {
                    scratch.out[k] += lost;
                }
            }
        }
        let base_probe = 1.0 / (n_el as f64 * (1.0 + self.failure_memory));
        let probe_at = |k: usize| {
            if eligible[k] {
                (if probs[k] > 0.0 {
                    probs[k]
                } else {
                    f64::INFINITY
                })
                .min(base_probe)
                    * (1.0 - scratch.rel[k])
            } else {
                0.0
            }
        };
        let keep_scale = 1.0 - (0..n).map(probe_at).sum::<f64>();
        for (k, val) in scratch.out.iter_mut().enumerate().take(n) {
            *val = *val * keep_scale + probe_at(k);
        }
    }

    /// Scales selection probabilities by relative arm reliability and reserves probe share.
    #[must_use]
    pub fn weight_probs(&self, probs: &[f64], eligible: &[bool], idx: &[usize]) -> Vec<f64> {
        let mut scratch = WeightScratch::default();
        self.weight_probs_into(probs, eligible, idx, &mut scratch);
        scratch.out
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
    pub fn push_arm(&mut self) {
        self.recent_delivered.push(0.0);
        self.recent_failed.push(0.0);
        self.n_failed.push(0.0);
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct WeightScratch {
    pub(super) rel: Vec<f64>,
    pub(super) relative: Vec<f64>,
    pub(super) kept: Vec<f64>,
    pub(super) out: Vec<f64>,
}

pub(super) fn epsilon_greedy_into(
    scores: &[f64],
    idx: &[usize],
    epsilon: f64,
    reliability: &ReliabilityTracker,
    probs: &mut Vec<f64>,
    eligible: &mut Vec<bool>,
    weight: &mut WeightScratch,
) {
    let (n, max_s) = (
        idx.len(),
        scores.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    let n_win = scores.iter().filter(|&&s| s == max_s).count();
    probs.clear();
    eligible.clear();
    eligible.resize(n, true);
    if n_win == n {
        probs.resize(n, 1.0 / n as f64);
    } else {
        let (pw, pl) = ((1.0 - epsilon) / n_win as f64, epsilon / (n - n_win) as f64);
        probs.extend(scores.iter().map(|&s| if s == max_s { pw } else { pl }));
    }
    reliability.weight_probs_into(probs, eligible, idx, weight);
}
