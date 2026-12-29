//! Pure-Rust NSGA-II (Deb et al. 2002) with non-dominated sorting, crowding distance, SBX, and mutation.

use crate::error::Result;
use crate::model::{EvalStatus, TpeTrial};
use crate::tuner::sobol::Sobol;
use crate::tuner::space::SearchSpace;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::collections::BTreeMap;

/// Fast non-dominated sorting (maximization across all objectives).
pub fn fast_non_dominated_sort(objectives: &[Vec<f64>]) -> Vec<Vec<usize>> {
    let n = objectives.len();
    if n == 0 {
        return Vec::new();
    }
    let (mut dom_list, mut dom_cnt, mut fronts) =
        (vec![Vec::new(); n], vec![0usize; n], vec![Vec::new()]);
    for p in 0..n {
        for q in 0..n {
            if p != q {
                if dominates(&objectives[p], &objectives[q]) {
                    dom_list[p].push(q);
                } else if dominates(&objectives[q], &objectives[p]) {
                    dom_cnt[p] += 1;
                }
            }
        }
        if dom_cnt[p] == 0 {
            fronts[0].push(p);
        }
    }
    let mut f = 0;
    while f < fronts.len() && !fronts[f].is_empty() {
        let mut next = Vec::new();
        for &p in &fronts[f] {
            for &q in &dom_list[p] {
                dom_cnt[q] = dom_cnt[q].saturating_sub(1);
                if dom_cnt[q] == 0 {
                    next.push(q);
                }
            }
        }
        f += 1;
        if !next.is_empty() {
            fronts.push(next);
        }
    }
    fronts
}

fn dominates(a: &[f64], b: &[f64]) -> bool {
    let mut better = false;
    for (&x, &y) in a.iter().zip(b) {
        if x < y {
            return false;
        } else if x > y {
            better = true;
        }
    }
    better
}

/// Crowding distance assignment for one Pareto front index slice.
pub fn nsga2_crowding_distance(objectives: &[Vec<f64>], front: &[usize]) -> Vec<f64> {
    let len = front.len();
    let mut dist = vec![0.0; len];
    if len <= 2 {
        dist.fill(f64::INFINITY);
        return dist;
    }
    let mut order = Vec::with_capacity(len);
    #[allow(clippy::needless_range_loop)]
    for obj in 0..objectives[front[0]].len() {
        order.clear();
        order.extend(0..len);
        order.sort_by(|&a, &b| objectives[front[a]][obj].total_cmp(&objectives[front[b]][obj]));
        dist[order[0]] = f64::INFINITY;
        dist[order[len - 1]] = f64::INFINITY;
        let span = objectives[front[order[len - 1]]][obj] - objectives[front[order[0]]][obj];
        if span <= 0.0 || !span.is_finite() {
            continue;
        }
        for pos in 1..(len - 1) {
            if dist[order[pos]].is_finite() {
                dist[order[pos]] += (objectives[front[order[pos + 1]]][obj]
                    - objectives[front[order[pos - 1]]][obj])
                    / span;
            }
        }
    }
    dist
}

#[derive(Debug, Clone)]
struct Individual {
    x: Vec<f64>,
    objectives: Vec<f64>,
}

/// Ask/tell multi-objective NSGA-II optimizer maximizing all objective components.
pub struct Nsga2 {
    space: SearchSpace,
    population_size: usize,
    n_objectives: usize,
    pool: Vec<Individual>,
    sobol: Sobol,
    rng: ChaCha8Rng,
}

impl Nsga2 {
    /// Returns the configured search space.
    #[must_use]
    pub fn space(&self) -> &SearchSpace {
        &self.space
    }

    /// Returns the configured environmental selection population size.
    #[must_use]
    pub const fn population_size(&self) -> usize {
        self.population_size
    }

    /// Returns the configured number of objectives.
    #[must_use]
    pub const fn n_objectives(&self) -> usize {
        self.n_objectives
    }

    /// Returns the current number of individuals stored in the population pool.
    #[must_use]
    pub fn pool_len(&self) -> usize {
        self.pool.len()
    }
    /// Creates an NSGA-II optimizer with Sobol initial population warmup.
    pub fn new(space: SearchSpace, population_size: usize, n_objectives: usize, seed: u64) -> Self {
        Self {
            sobol: Sobol::new(space.dim().max(1), seed).expect("dim >= 1"),
            space,
            population_size: population_size.max(4),
            n_objectives: n_objectives.max(1),
            pool: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed ^ 0x9e37_79b9_7f4a_7c15),
        }
    }

    /// Advances both Sobol startup and post-warmup evolutionary RNG cursors by `steps`
    /// so stateless warm-start replay never repeats identical suggestions across pending trials.
    pub fn advance_sobol(&mut self, steps: usize) {
        self.sobol.advance(steps);
        for _ in 0..steps {
            let _: u64 = self.rng.random();
        }
    }

    /// Proposes the next candidate via Sobol warmup or tournament + SBX + mutation.
    pub fn ask(&mut self) -> Result<BTreeMap<String, Value>> {
        if self.pool.len() < self.population_size {
            let u = self.sobol.next_point();
            return Ok(self.space.decode(&u));
        }
        let objs: Vec<Vec<f64>> = self.pool.iter().map(|i| i.objectives.clone()).collect();
        let (mut ranks, mut crowding) = (
            vec![usize::MAX; self.pool.len()],
            vec![0.0; self.pool.len()],
        );
        for (r, front) in fast_non_dominated_sort(&objs).iter().enumerate() {
            for (&idx, d) in front.iter().zip(nsga2_crowding_distance(&objs, front)) {
                ranks[idx] = r;
                crowding[idx] = d;
            }
        }
        let (p1, p2) = (
            self.tournament(&ranks, &crowding),
            self.tournament(&ranks, &crowding),
        );
        let (x1, x2) = (self.pool[p1].x.clone(), self.pool[p2].x.clone());
        let child = self.sbx_and_mutate(&x1, &x2);
        Ok(self.space.decode(&child))
    }

    /// Records a multi-objective evaluation outcome and truncates when pool doubles.
    pub fn tell(&mut self, trial: &TpeTrial, objectives: &[f64]) {
        if trial.state != EvalStatus::Passed || objectives.iter().any(|v| !v.is_finite()) {
            return;
        }
        let x = self
            .space
            .encode(&trial.params)
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                if !v.is_finite() {
                    0.5
                } else if self.space.is_categorical(i) {
                    self.space
                        .categorical_to_unit(i, v.round().max(0.0) as usize)
                } else {
                    v.clamp(0.0, 1.0)
                }
            })
            .collect();
        self.pool.push(Individual {
            x,
            objectives: objectives.to_vec(),
        });
        if self.pool.len() >= self.population_size * 2 {
            self.truncate_environmental();
        }
    }

    fn tournament(&mut self, ranks: &[usize], crowding: &[f64]) -> usize {
        let (a, b) = (
            self.rng.random_range(0..self.pool.len()),
            self.rng.random_range(0..self.pool.len()),
        );
        if ranks[a] < ranks[b] || (ranks[a] == ranks[b] && crowding[a] >= crowding[b]) {
            a
        } else {
            b
        }
    }

    fn sbx_and_mutate(&mut self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let (d, eta_c, eta_m, p_mut) = (
            self.space.dim(),
            15.0,
            20.0,
            1.0 / self.space.dim().max(1) as f64,
        );
        (0..d)
            .map(|i| {
                if self.space.is_categorical(i) {
                    let mut v = if self.rng.random_bool(0.5) {
                        a[i]
                    } else {
                        b[i]
                    };
                    if self.rng.random::<f64>() < p_mut {
                        v = self.space.categorical_to_unit(
                            i,
                            self.rng.random_range(0..self.space.num_choices(i).max(1)),
                        );
                    }
                    return v;
                }
                let u: f64 = self.rng.random();
                let beta = if u <= 0.5 {
                    (2.0 * u).powf(1.0 / (eta_c + 1.0))
                } else {
                    (1.0 / (2.0 * (1.0 - u))).powf(1.0 / (eta_c + 1.0))
                };
                let mut val = if self.rng.random_bool(0.5) {
                    0.5 * ((1.0 + beta) * a[i] + (1.0 - beta) * b[i])
                } else {
                    0.5 * ((1.0 - beta) * a[i] + (1.0 + beta) * b[i])
                };
                if self.rng.random::<f64>() < p_mut {
                    let r: f64 = self.rng.random();
                    val += 0.5
                        * if r < 0.5 {
                            (2.0 * r).powf(1.0 / (eta_m + 1.0)) - 1.0
                        } else {
                            1.0 - (2.0 * (1.0 - r)).powf(1.0 / (eta_m + 1.0))
                        };
                }
                val.clamp(0.0, 1.0)
            })
            .collect()
    }

    fn truncate_environmental(&mut self) {
        let objs: Vec<Vec<f64>> = self.pool.iter().map(|i| i.objectives.clone()).collect();
        let mut keep = Vec::with_capacity(self.population_size);
        for front in fast_non_dominated_sort(&objs) {
            if keep.len() + front.len() <= self.population_size {
                keep.extend(front);
            } else {
                let need = self.population_size - keep.len();
                let mut paired: Vec<(usize, f64)> = front
                    .iter()
                    .copied()
                    .zip(nsga2_crowding_distance(&objs, &front))
                    .collect();
                paired.sort_by(|a, b| b.1.total_cmp(&a.1));
                keep.extend(paired.into_iter().take(need).map(|(idx, _)| idx));
                break;
            }
        }
        self.pool = keep.into_iter().map(|i| self.pool[i].clone()).collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{TpeParamSpec, TpeSpace};

    #[test]
    fn non_dominated_sorting_and_crowding_work() {
        let objs = vec![
            vec![1.0, 3.0],
            vec![2.0, 2.0],
            vec![3.0, 1.0],
            vec![1.0, 1.0],
        ];
        let fronts = fast_non_dominated_sort(&objs);
        assert_eq!(fronts, vec![vec![0, 1, 2], vec![3]]);
        let cd = nsga2_crowding_distance(&objs, &fronts[0]);
        assert!(cd[0].is_infinite() && cd[2].is_infinite() && cd[1].is_finite() && cd[1] > 0.0);
        let space = SearchSpace::from_tpe_space(
            TpeSpace {
                params: vec![TpeParamSpec::Float {
                    name: "x".into(),
                    low: 0.0,
                    high: 1.0,
                    log_scale: false,
                }],
            },
            vec![],
        )
        .unwrap();
        let mut nsga = Nsga2::new(space, 6, 2, 11);
        for id in 0..16 {
            let params = nsga.ask().unwrap();
            let x = params["x"].as_f64().unwrap();
            nsga.tell(
                &TpeTrial {
                    trial_id: id,
                    params,
                    score: Some(-x * x),
                    state: EvalStatus::Passed,
                },
                &[-x * x, -(x - 1.0).powi(2)],
            );
        }
        assert!(nsga.pool.len() <= 12);
    }
}
