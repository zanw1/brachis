//! Multivariate TPE with flat SoA columns, cached sorted order, and zero-alloc packed KDE evaluation.

use crate::error::{BrachisError, Result};
use crate::model::{EvalStatus, TpeTrial};
use crate::tuner::sobol::Sobol;
use crate::tuner::space::SearchSpace;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use statrs::distribution::Normal;
use std::collections::BTreeMap;

const LOG_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

/// Hyperparameters controlling [`MultivariateTpe`].
#[derive(Debug, Clone)]
pub struct TpeConfig {
    pub n_startup_trials: usize,
    pub n_ei_candidates: usize,
    pub gamma: Option<f64>,
    pub prior_weight: f64,
    pub min_bandwidth: f64,
    pub seed: u64,
}

impl Default for TpeConfig {
    fn default() -> Self {
        Self {
            n_startup_trials: 10,
            n_ei_candidates: 64,
            gamma: None,
            prior_weight: 1.0,
            min_bandwidth: 0.01,
            seed: 42,
        }
    }
}

#[derive(Default)]
struct KdeScratch {
    n_samples: usize,
    packed_cols: Vec<f64>,
    dim_has_nan: Vec<bool>,
    bws: Vec<f64>,
    inv_bws: Vec<f64>,
    log_norm_consts: Vec<f64>,
    cat_p_keep: Vec<f64>,
    cat_log_p_match: Vec<f64>,
    cat_log_p_miss: Vec<f64>,
    log_prior: f64,
    log_total_w: f64,
    draw_prior_prob: f64,
}

struct KdeBuildInput<'a> {
    cols: &'a [Vec<f64>],
    indices: &'a [usize],
    n_total: usize,
    is_cat: &'a [bool],
    num_choices: &'a [usize],
    prior_cat: f64,
    cfg: &'a TpeConfig,
    is_below: bool,
}

impl KdeScratch {
    fn build(&mut self, input: &KdeBuildInput<'_>) {
        let KdeBuildInput {
            cols,
            indices,
            n_total,
            is_cat,
            num_choices,
            prior_cat,
            cfg,
            is_below,
        } = *input;
        let (d, n_s) = (is_cat.len(), indices.len());
        self.n_samples = n_s;
        self.packed_cols.clear();
        self.packed_cols.reserve(d * n_s);
        self.dim_has_nan.clear();
        self.bws.clear();
        self.inv_bws.clear();
        self.log_norm_consts.clear();
        self.cat_p_keep.clear();
        self.cat_log_p_match.clear();
        self.cat_log_p_miss.clear();
        let magic = (1.0 / (n_total.clamp(1, 100) as f64)).clamp(cfg.min_bandwidth, 0.25);
        let cap = if is_below { 0.35 } else { 0.5 };
        let floor = if is_below {
            magic.max(0.5 / (n_total.max(1) as f64).sqrt())
        } else {
            magic
        }
        .min(cap);
        let fallback_bw = if is_below { magic.max(0.15) } else { 0.25 };
        let scott = if n_s > 0 {
            (n_s as f64).powf(-1.0 / (d as f64 + 4.0))
        } else {
            1.0
        };

        for dim in 0..d {
            let (src, mut has_nan) = (&cols[dim], false);
            if is_cat[dim] {
                let k = num_choices[dim];
                let (k_f, max_idx) = (k as f64, k.saturating_sub(1) as f64);
                for &oi in indices {
                    let v = src[oi];
                    if v.is_finite() {
                        self.packed_cols.push(v.round().clamp(0.0, max_idx));
                    } else {
                        has_nan = true;
                        self.packed_cols.push(f64::NAN);
                    }
                }
                let p_match = (n_s as f64 + 1.0) / (n_s as f64 + k_f);
                let p_miss = if k > 1 {
                    (1.0 - p_match) / (k_f - 1.0)
                } else {
                    1.0
                };
                self.dim_has_nan.push(has_nan);
                self.bws.push(0.0);
                self.inv_bws.push(0.0);
                self.log_norm_consts.push(0.0);
                self.cat_p_keep.push(p_match);
                self.cat_log_p_match.push(p_match.max(1e-12).ln());
                self.cat_log_p_miss.push(p_miss.max(1e-12).ln());
                continue;
            }
            let (mut cnt, mut mean, mut m2) = (0usize, 0.0, 0.0);
            for &oi in indices {
                let v = src[oi];
                self.packed_cols.push(v);
                if v.is_finite() {
                    cnt += 1;
                    let delta = v - mean;
                    mean += delta / cnt as f64;
                    m2 += delta * (v - mean);
                } else {
                    has_nan = true;
                }
            }
            let bw = if n_s == 0 {
                magic.max(0.15)
            } else if cnt < 2 {
                fallback_bw
            } else {
                ((m2 / cnt as f64).max(0.0).sqrt() * scott).clamp(floor, cap)
            };
            let sigma = bw.max(cfg.min_bandwidth);
            self.dim_has_nan.push(has_nan);
            self.bws.push(sigma);
            self.inv_bws.push(1.0 / sigma);
            self.log_norm_consts.push(-LOG_SQRT_2PI - sigma.ln());
            self.cat_p_keep.push(0.0);
            self.cat_log_p_match.push(0.0);
            self.cat_log_p_miss.push(0.0);
        }
        let (pw_s, pw_l) = (cfg.prior_weight.max(0.0), cfg.prior_weight.max(1e-6));
        self.draw_prior_prob = if n_s == 0 {
            1.0
        } else {
            pw_s / (n_s as f64 + pw_s)
        };
        self.log_prior = pw_l.ln() + prior_cat;
        self.log_total_w = (n_s as f64 + pw_l).ln();
    }

    fn sample_into(
        &self,
        rng: &mut ChaCha8Rng,
        std_norm: Normal,
        is_cat: &[bool],
        num_choices: &[usize],
        out: &mut Vec<f64>,
    ) {
        let n_s = self.n_samples;
        let anchor_pos = (n_s > 0 && rng.random::<f64>() >= self.draw_prior_prob)
            .then(|| rng.random_range(0..n_s));
        out.clear();
        for dim in 0..is_cat.len() {
            let av = anchor_pos.and_then(|pos| {
                let v = self.packed_cols[dim * n_s + pos];
                v.is_finite().then_some(v)
            });
            out.push(if is_cat[dim] {
                let k = num_choices[dim];
                match av {
                    Some(a) if k > 1 && rng.random::<f64>() < self.cat_p_keep[dim] => a,
                    _ => rng.random_range(0..k) as f64,
                }
            } else {
                match av {
                    Some(mu) => (mu + self.bws[dim] * rng.sample(std_norm)).clamp(0.0, 1.0),
                    None => rng.random::<f64>(),
                }
            });
        }
    }

    fn log_density(
        &self,
        x: &[f64],
        is_cat: &[bool],
        cat_lu: &[f64],
        log_terms: &mut Vec<f64>,
    ) -> f64 {
        let n_s = self.n_samples;
        let (mut base_const, mut any_nan) = (0.0f64, false);
        for (dim, &cat) in is_cat.iter().enumerate() {
            any_nan |= self.dim_has_nan[dim];
            base_const += if cat {
                self.cat_log_p_miss[dim]
            } else {
                self.log_norm_consts[dim]
            };
        }
        log_terms.clear();
        if !any_nan {
            log_terms.resize(n_s, base_const);
            for dim in 0..is_cat.len() {
                let (col, xj) = (&self.packed_cols[dim * n_s..(dim + 1) * n_s], x[dim]);
                if is_cat[dim] {
                    let delta = self.cat_log_p_match[dim] - self.cat_log_p_miss[dim];
                    for (lt, &mu) in log_terms[..n_s].iter_mut().zip(col) {
                        if (xj - mu).abs() < 0.5 {
                            *lt += delta;
                        }
                    }
                } else {
                    let nh = -0.5 * self.inv_bws[dim] * self.inv_bws[dim];
                    for (lt, &mu) in log_terms[..n_s].iter_mut().zip(col) {
                        let d = xj - mu;
                        *lt += d * d * nh;
                    }
                }
            }
        } else {
            log_terms.resize(n_s, 0.0);
            for dim in 0..is_cat.len() {
                let (col, xj, lu, nan) = (
                    &self.packed_cols[dim * n_s..(dim + 1) * n_s],
                    x[dim],
                    cat_lu[dim],
                    self.dim_has_nan[dim],
                );
                if is_cat[dim] {
                    let (lm, lms) = (self.cat_log_p_match[dim], self.cat_log_p_miss[dim]);
                    if nan {
                        for (lt, &mu) in log_terms[..n_s].iter_mut().zip(col) {
                            *lt += if !mu.is_finite() {
                                lu
                            } else if (xj - mu).abs() < 0.5 {
                                lm
                            } else {
                                lms
                            };
                        }
                    } else {
                        for (lt, &mu) in log_terms[..n_s].iter_mut().zip(col) {
                            *lt += if (xj - mu).abs() < 0.5 { lm } else { lms };
                        }
                    }
                } else {
                    let (nh, lc) = (
                        -0.5 * self.inv_bws[dim] * self.inv_bws[dim],
                        self.log_norm_consts[dim],
                    );
                    if nan {
                        for (lt, &mu) in log_terms[..n_s].iter_mut().zip(col) {
                            if !mu.is_finite() {
                                *lt += lu;
                            } else {
                                let d = xj - mu;
                                *lt += lc + d * d * nh;
                            }
                        }
                    } else {
                        for (lt, &mu) in log_terms[..n_s].iter_mut().zip(col) {
                            let d = xj - mu;
                            *lt += lc + d * d * nh;
                        }
                    }
                }
            }
        }
        let m = log_terms[..n_s]
            .iter()
            .copied()
            .fold(self.log_prior, f64::max);
        if !m.is_finite() {
            return m;
        }
        let mut sum = if self.log_prior - m > -40.0 {
            (self.log_prior - m).exp()
        } else {
            0.0
        };
        for &v in &log_terms[..n_s] {
            let dv = v - m;
            if dv > -40.0 {
                sum += dv.exp();
            }
        }
        m + sum.ln() - self.log_total_w
    }
}

/// Multivariate TPE optimizer over mixed float, log-float, int, categorical, and conditional params.
pub struct MultivariateTpe {
    space: SearchSpace,
    config: TpeConfig,
    columns: Vec<Vec<f64>>,
    scores: Vec<f64>,
    sorted_order: Vec<usize>,
    is_cat: Vec<bool>,
    num_choices: Vec<usize>,
    cat_log_uniform: Vec<f64>,
    prior_cat_log_term: f64,
    sobol: Sobol,
    rng: ChaCha8Rng,
    std_normal: Normal,
    enc_buf: Vec<f64>,
    kde_below: KdeScratch,
    kde_above: KdeScratch,
    cand: Vec<f64>,
    best_x: Vec<f64>,
    norm_buf: Vec<f64>,
    log_terms: Vec<f64>,
}

impl MultivariateTpe {
    /// Returns the configured search space.
    #[must_use]
    pub fn space(&self) -> &SearchSpace {
        &self.space
    }

    /// Returns the TPE configuration.
    #[must_use]
    pub fn config(&self) -> &TpeConfig {
        &self.config
    }
    /// Creates a new TPE instance with Sobol startup warmup and cached space metadata.
    pub fn new(space: SearchSpace, config: TpeConfig) -> Self {
        let d = space.dim();
        let (mut is_cat, mut num_choices, mut cat_log_uniform, mut prior_cat_log_term) = (
            Vec::with_capacity(d),
            Vec::with_capacity(d),
            Vec::with_capacity(d),
            0.0,
        );
        for dim in 0..d {
            let (cat, k) = (space.is_categorical(dim), space.num_choices(dim).max(1));
            let lu = if cat { -(k as f64).ln() } else { 0.0 };
            is_cat.push(cat);
            num_choices.push(k);
            cat_log_uniform.push(lu);
            prior_cat_log_term += lu;
        }
        Self {
            sobol: Sobol::new(d.max(1), config.seed).expect("dim >= 1"),
            rng: ChaCha8Rng::seed_from_u64(config.seed ^ 0x517c_c1b7_2722_0a95),
            std_normal: Normal::new(0.0, 1.0).unwrap(),
            space,
            config,
            columns: vec![Vec::new(); d],
            scores: Vec::new(),
            sorted_order: Vec::new(),
            is_cat,
            num_choices,
            cat_log_uniform,
            prior_cat_log_term,
            enc_buf: Vec::with_capacity(d),
            kde_below: KdeScratch::default(),
            kde_above: KdeScratch::default(),
            cand: Vec::with_capacity(d),
            best_x: Vec::with_capacity(d),
            norm_buf: Vec::with_capacity(d),
            log_terms: Vec::new(),
        }
    }

    /// Number of valid completed observations recorded so far.
    #[must_use]
    pub fn observation_count(&self) -> usize {
        self.scores.len()
    }

    /// Advances both Sobol startup and post-warmup KDE RNG cursors by `steps` so stateless
    /// warm-started or pending trials never cause `ask()` to repeat identical points.
    pub fn advance_sobol(&mut self, steps: usize) {
        self.sobol.advance(steps);
        for _ in 0..steps {
            let _: u64 = self.rng.random();
        }
    }

    /// Records a completed trial into SoA columns (invalidating cached sort order lazily).
    pub fn tell(&mut self, trial: &TpeTrial) {
        if trial.state != EvalStatus::Passed {
            return;
        }
        let Some(score) = trial.score.filter(|s| s.is_finite()) else {
            return;
        };
        self.space.encode_into(&trial.params, &mut self.enc_buf);
        for (col, &v) in self.columns.iter_mut().zip(&self.enc_buf) {
            col.push(v);
        }
        self.scores.push(score);
    }

    fn sync_order(&mut self) {
        let (n, done, scores) = (self.scores.len(), self.sorted_order.len(), &self.scores);
        if done == n {
            return;
        }
        if done == 0 || n - done > 16 {
            self.sorted_order.clear();
            self.sorted_order.extend(0..n);
            self.sorted_order
                .sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        } else {
            for idx in done..n {
                let sc = scores[idx];
                let pos = self
                    .sorted_order
                    .partition_point(|&other| scores[other].total_cmp(&sc).is_gt());
                self.sorted_order.insert(pos, idx);
            }
        }
    }

    /// Proposes the next hyperparameter configuration maximizing `log l(x) - log g(x)`.
    pub fn ask(&mut self) -> Result<BTreeMap<String, Value>> {
        if self.space.dim() == 0 {
            return Err(BrachisError::Validation("TPE search space is empty".into()));
        }
        let n = self.scores.len();
        if n < self.config.n_startup_trials.max(4) {
            let u = self.sobol.next_point();
            return Ok(self.space.decode(&u));
        }
        self.sync_order();
        let gamma = self
            .config
            .gamma
            .unwrap_or_else(|| (0.25f64).min((n as f64).sqrt() / n as f64));
        let (below_idx, above_idx) = self
            .sorted_order
            .split_at(((n as f64 * gamma).ceil() as usize).clamp(1, n - 1));
        self.kde_below.build(&KdeBuildInput {
            cols: &self.columns,
            indices: below_idx,
            n_total: n,
            is_cat: &self.is_cat,
            num_choices: &self.num_choices,
            prior_cat: self.prior_cat_log_term,
            cfg: &self.config,
            is_below: true,
        });
        self.kde_above.build(&KdeBuildInput {
            cols: &self.columns,
            indices: above_idx,
            n_total: n,
            is_cat: &self.is_cat,
            num_choices: &self.num_choices,
            prior_cat: self.prior_cat_log_term,
            cfg: &self.config,
            is_below: false,
        });
        let (mut has_best, mut best_score) = (false, f64::NEG_INFINITY);
        for _ in 0..self.config.n_ei_candidates.max(8) {
            self.kde_below.sample_into(
                &mut self.rng,
                self.std_normal,
                &self.is_cat,
                &self.num_choices,
                &mut self.cand,
            );
            let acq = self.kde_below.log_density(
                &self.cand,
                &self.is_cat,
                &self.cat_log_uniform,
                &mut self.log_terms,
            ) - self.kde_above.log_density(
                &self.cand,
                &self.is_cat,
                &self.cat_log_uniform,
                &mut self.log_terms,
            );
            if acq > best_score || !has_best {
                best_score = acq;
                has_best = true;
                std::mem::swap(&mut self.cand, &mut self.best_x);
            }
        }
        if !has_best {
            let u = self.sobol.next_point();
            return Ok(self.space.decode(&u));
        }
        self.norm_buf.clear();
        for (dim, &v) in self.best_x.iter().enumerate() {
            self.norm_buf.push(if self.is_cat[dim] {
                self.space
                    .categorical_to_unit(dim, v.round().max(0.0) as usize)
            } else {
                v.clamp(0.0, 1.0)
            });
        }
        Ok(self.space.decode(&self.norm_buf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{TpeParamSpec, TpeSpace};

    #[test]
    fn tpe_optimizes_mixed_quadratic_and_categorical() {
        let space = SearchSpace::from_tpe_space(
            TpeSpace {
                params: vec![
                    TpeParamSpec::Float {
                        name: "x".into(),
                        low: -5.0,
                        high: 5.0,
                        log_scale: false,
                    },
                    TpeParamSpec::Int {
                        name: "k".into(),
                        low: 0,
                        high: 10,
                        step: Some(2),
                    },
                    TpeParamSpec::Categorical {
                        name: "mode".into(),
                        choices: vec!["bad".into(), "good".into()],
                    },
                ],
            },
            vec![],
        )
        .unwrap();
        let mut tpe = MultivariateTpe::new(
            space,
            TpeConfig {
                n_startup_trials: 8,
                n_ei_candidates: 32,
                seed: 7,
                ..TpeConfig::default()
            },
        );
        let mut best = f64::NEG_INFINITY;
        for id in 0..40 {
            let params = tpe.ask().unwrap();
            let (x, k) = (
                params["x"].as_f64().unwrap(),
                params["k"].as_i64().unwrap() as f64,
            );
            let score = -((x - 1.5).powi(2) + (k - 6.0).powi(2) * 0.2)
                + if params["mode"].as_str() == Some("good") {
                    2.0
                } else {
                    0.0
                };
            best = best.max(score);
            tpe.tell(&TpeTrial {
                trial_id: id,
                params,
                score: Some(score),
                state: EvalStatus::Passed,
            });
        }
        assert!(best > 1.2, "expected TPE to find near-optimum, got {best}");
    }
}
