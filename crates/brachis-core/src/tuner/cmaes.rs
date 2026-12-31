//! Pure-Rust CMA-ES (Hansen 2006) using flat row-major covariance matrices and Jacobi eigendecomposition.

use crate::error::{BrachisError, Result};
use crate::model::{EvalStatus, TpeTrial};
use crate::tuner::space::SearchSpace;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use statrs::distribution::Normal;
use std::collections::BTreeMap;

/// Ask/tell CMA-ES optimizer maximizing scalar fitness over `space`.
pub struct CmaEs {
    space: SearchSpace,
    dim: usize,
    lambda: usize,
    weights: Vec<f64>,
    mu_eff: f64,
    c_sigma: f64,
    d_sigma: f64,
    c_c: f64,
    c_1: f64,
    c_mu: f64,
    chi_n: f64,
    mean: Vec<f64>,
    sigma: f64,
    p_sigma: Vec<f64>,
    p_c: Vec<f64>,
    cov: Vec<f64>,
    eigvecs: Vec<f64>,
    eigvals_sqrt: Vec<f64>,
    generation_queue: Vec<Vec<f64>>,
    evaluated: Vec<(Vec<f64>, f64)>,
    generation: u64,
    rng: ChaCha8Rng,
}

impl CmaEs {
    /// Returns the search space optimized by this CMA-ES instance.
    #[must_use]
    pub fn space(&self) -> &SearchSpace {
        &self.space
    }

    /// Returns the number of completed CMA-ES generations.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the search dimensionality.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the current global step size `sigma`.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }
    /// Initializes CMA-ES centered at `0.5^d` with step size `sigma0` (typically `0.2..0.3`).
    pub fn new(space: SearchSpace, sigma0: f64, seed: u64) -> Result<Self> {
        let dim = space.dim();
        if dim == 0 {
            return Err(BrachisError::Validation(
                "CMA-ES dimension must be >= 1".into(),
            ));
        }
        let (n, lambda) = (dim as f64, 4 + (3.0 * (dim as f64).ln()).floor() as usize);
        let mu = (lambda / 2).max(1);
        let raw_w: Vec<f64> = (0..mu)
            .map(|i| ((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).max(0.0))
            .collect();
        let w_sum: f64 = raw_w.iter().sum();
        let weights: Vec<f64> = raw_w.iter().map(|&w| w / w_sum).collect();
        let mu_eff = 1.0 / weights.iter().map(|&w| w * w).sum::<f64>();
        let c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n);
        let c_1 = 2.0 / ((n + 1.3).powi(2) + mu_eff);
        let c_mu =
            (1.0 - c_1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0).powi(2) + mu_eff));
        let chi_n = n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));
        let (mut cov, mut eigvecs) = (vec![0.0; dim * dim], vec![0.0; dim * dim]);
        for i in 0..dim {
            cov[i * dim + i] = 1.0;
            eigvecs[i * dim + i] = 1.0;
        }
        let mut this = Self {
            space,
            dim,
            lambda,
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            chi_n,
            mean: vec![0.5; dim],
            sigma: sigma0.clamp(1e-4, 1.0),
            p_sigma: vec![0.0; dim],
            p_c: vec![0.0; dim],
            cov,
            eigvecs,
            eigvals_sqrt: vec![1.0; dim],
            generation_queue: Vec::new(),
            evaluated: Vec::new(),
            generation: 0,
            rng: ChaCha8Rng::seed_from_u64(seed),
        };
        this.refill_generation();
        Ok(this)
    }

    fn normalize_encoded(&self, params: &BTreeMap<String, Value>, fallback: &[f64]) -> Vec<f64> {
        self.space
            .encode(params)
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                if !v.is_finite() {
                    fallback[i]
                } else if self.space.is_categorical(i) {
                    self.space
                        .categorical_to_unit(i, v.round().max(0.0) as usize)
                } else {
                    v.clamp(0.0, 1.0)
                }
            })
            .collect()
    }

    /// Advances the current generation queue by `steps` slots (used during warm-start replay so
    /// consecutive `ask()` calls never repeat the same queue tail before `lambda` evals finish).
    pub fn advance_queue(&mut self, steps: usize) {
        for _ in 0..steps {
            if self.generation_queue.is_empty() {
                self.refill_generation();
            }
            self.generation_queue.pop();
        }
    }

    fn refill_generation(&mut self) {
        let (norm, d) = (Normal::new(0.0, 1.0).unwrap(), self.dim);
        for _ in 0..self.lambda {
            let z: Vec<f64> = (0..d).map(|_| self.rng.sample(norm)).collect();
            self.generation_queue.push(
                (0..d)
                    .map(|i| {
                        let bd: f64 = self.eigvecs[i * d..(i + 1) * d]
                            .iter()
                            .zip(&self.eigvals_sqrt)
                            .zip(&z)
                            .map(|((&ev, &ds), &zj)| ev * ds * zj)
                            .sum();
                        (self.mean[i] + self.sigma * bd).clamp(0.0, 1.0)
                    })
                    .collect(),
            );
        }
    }

    /// Returns the next candidate from the current generation.
    pub fn ask(&mut self) -> Result<BTreeMap<String, Value>> {
        if self.generation_queue.is_empty() {
            self.refill_generation();
        }
        Ok(self.space.decode(&self.generation_queue.pop().unwrap()))
    }

    /// Records the evaluation score for a trial and updates the distribution each generation.
    pub fn tell(&mut self, trial: &TpeTrial) {
        if trial.state != EvalStatus::Passed {
            return;
        }
        let Some(score) = trial.score.filter(|s| s.is_finite()) else {
            return;
        };
        self.evaluated
            .push((self.normalize_encoded(&trial.params, &self.mean), score));
        if self.evaluated.len() >= self.lambda {
            self.update_distribution();
            self.evaluated.clear();
            self.generation += 1;
            self.generation_queue.clear();
            self.refill_generation();
        }
    }

    fn update_distribution(&mut self) {
        let d = self.dim;
        self.evaluated.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (old_mean, mut new_mean, inv_sig) =
            (self.mean.clone(), vec![0.0; d], 1.0 / self.sigma.max(1e-12));
        for (&w, (cand, _)) in self.weights.iter().zip(&self.evaluated) {
            for (m, &ci) in new_mean.iter_mut().zip(cand) {
                *m += w * ci;
            }
        }
        let y_w: Vec<f64> = new_mean
            .iter()
            .zip(&old_mean)
            .map(|(&nm, &om)| (nm - om) * inv_sig)
            .collect();
        let proj: Vec<f64> = (0..d)
            .map(|j| {
                (0..d)
                    .map(|i| self.eigvecs[i * d + j] * y_w[i])
                    .sum::<f64>()
                    / self.eigvals_sqrt[j].max(1e-12)
            })
            .collect();
        let ps_scale = (self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff).sqrt();
        for i in 0..d {
            let cy: f64 = self.eigvecs[i * d..(i + 1) * d]
                .iter()
                .zip(&proj)
                .map(|(&ev, &pj)| ev * pj)
                .sum();
            self.p_sigma[i] = (1.0 - self.c_sigma) * self.p_sigma[i] + ps_scale * cy;
        }
        let norm_ps = self.p_sigma.iter().map(|v| v * v).sum::<f64>().sqrt();
        let expected_decay =
            (1.0 - (1.0 - self.c_sigma).powf(2.0 * (self.generation + 1) as f64)).sqrt();
        let h_sigma = if norm_ps / expected_decay < (1.4 + 2.0 / (d as f64 + 1.0)) * self.chi_n {
            1.0
        } else {
            0.0
        };
        let pc_scale = h_sigma * (self.c_c * (2.0 - self.c_c) * self.mu_eff).sqrt();
        for (pc, &yw) in self.p_c.iter_mut().zip(&y_w) {
            *pc = (1.0 - self.c_c) * *pc + pc_scale * yw;
        }
        let keep = (1.0 - self.c_1 - self.c_mu
            + self.c_1 * (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c))
            .max(0.0);
        for i in 0..d {
            for j in i..d {
                let rank_mu: f64 = self
                    .weights
                    .iter()
                    .zip(&self.evaluated)
                    .map(|(&w, (c, _))| {
                        w * ((c[i] - old_mean[i]) * inv_sig) * ((c[j] - old_mean[j]) * inv_sig)
                    })
                    .sum();
                let val = keep * self.cov[i * d + j]
                    + self.c_1 * self.p_c[i] * self.p_c[j]
                    + self.c_mu * rank_mu;
                self.cov[i * d + j] = val;
                self.cov[j * d + i] = val;
            }
        }
        self.sigma = (self.sigma
            * ((self.c_sigma / self.d_sigma) * (norm_ps / self.chi_n - 1.0)).exp())
        .clamp(1e-6, 1.0);
        self.mean = new_mean;
        let (vals, vecs) = jacobi_eigen_symmetric(&self.cov, d);
        self.eigvals_sqrt = vals.into_iter().map(|v| v.max(1e-12).sqrt()).collect();
        self.eigvecs = vecs;
    }
}

fn jacobi_eigen_symmetric(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut a, mut v) = (matrix.to_vec(), vec![0.0; n * n]);
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..(n * n * 16).max(32) {
        let (mut p, mut q, mut max_off) = (0usize, 1usize, 0.0f64);
        for i in 0..n {
            for j in (i + 1)..n {
                let val = a[i * n + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-12 || n < 2 {
            break;
        }
        let (app, aqq, apq) = (a[p * n + p], a[q * n + q], a[p * n + q]);
        let diff = aqq - app;
        let t = if apq.abs() < diff.abs() * 1e-18 {
            apq / diff
        } else {
            let phi = diff / (2.0 * apq);
            (if phi >= 0.0 { 1.0 } else { -1.0 }) / (phi.abs() + (phi * phi + 1.0).sqrt())
        };
        let (c, s) = (1.0 / (1.0 + t * t).sqrt(), t / (1.0 + t * t).sqrt());
        a[p * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;
        for r in 0..n {
            if r != p && r != q {
                let (arp, arq) = (a[r * n + p], a[r * n + q]);
                a[r * n + p] = c * arp - s * arq;
                a[p * n + r] = a[r * n + p];
                a[r * n + q] = s * arp + c * arq;
                a[q * n + r] = a[r * n + q];
            }
            let (vrp, vrq) = (v[r * n + p], v[r * n + q]);
            v[r * n + p] = c * vrp - s * vrq;
            v[r * n + q] = s * vrp + c * vrq;
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{TpeParamSpec, TpeSpace};

    #[test]
    fn cmaes_converges_on_shifted_sphere() {
        let space = SearchSpace::from_tpe_space(
            TpeSpace {
                params: vec![
                    TpeParamSpec::Float {
                        name: "x".into(),
                        low: -2.0,
                        high: 2.0,
                        log_scale: false,
                    },
                    TpeParamSpec::Float {
                        name: "y".into(),
                        low: -2.0,
                        high: 2.0,
                        log_scale: false,
                    },
                ],
            },
            vec![],
        )
        .unwrap();
        let mut cma = CmaEs::new(space, 0.3, 19).unwrap();
        let mut best = f64::NEG_INFINITY;
        for id in 0..90 {
            let params = cma.ask().unwrap();
            let score = -((params["x"].as_f64().unwrap() - 0.7).powi(2)
                + (params["y"].as_f64().unwrap() + 0.4).powi(2));
            best = best.max(score);
            cma.tell(&TpeTrial {
                trial_id: id,
                params,
                score: Some(score),
                state: EvalStatus::Passed,
            });
        }
        assert!(
            best > -1e-2,
            "expected CMA-ES sphere convergence, got {best}"
        );
    }
}
