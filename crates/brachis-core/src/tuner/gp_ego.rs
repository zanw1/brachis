//! Optional Gaussian Process EGO backend (`--features gp-ego`) wrapping `egobox-ego`.

use crate::error::{BrachisError, Result};
use crate::model::{EvalStatus, TpeTrial};
use crate::tuner::sobol::Sobol;
use crate::tuner::space::SearchSpace;
use egobox_ego::{EgorServiceBuilder, InfillStrategy};
use ndarray::Array2;
use serde_json::Value;
use std::collections::BTreeMap;

/// Ask/tell Gaussian Process Efficient Global Optimization tuner (negating scores internally).
pub struct GpEgoTuner {
    space: SearchSpace,
    n_startup_trials: usize,
    seed: u64,
    sobol: Sobol,
    warm_steps: usize,
    observations: Vec<(Vec<f64>, f64)>,
}

impl GpEgoTuner {
    /// Returns the configured search space.
    #[must_use]
    pub fn space(&self) -> &SearchSpace {
        &self.space
    }

    /// Returns the number of Sobol startup trials before Kriging GP-EGO begins.
    #[must_use]
    pub const fn n_startup_trials(&self) -> usize {
        self.n_startup_trials
    }

    /// Returns the deterministic PRNG seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the number of valid completed observations recorded so far.
    #[must_use]
    pub fn observation_count(&self) -> usize {
        self.observations.len()
    }
    /// Initializes a GP-EGO tuner using Sobol warmup until enough points exist for Kriging.
    pub fn new(space: SearchSpace, n_startup_trials: usize, seed: u64) -> Result<Self> {
        let dim = space.dim();
        if dim == 0 {
            return Err(BrachisError::Validation(
                "GP-EGO search space must be non-empty".into(),
            ));
        }
        Ok(Self {
            space,
            n_startup_trials: n_startup_trials.max(dim + 2),
            seed,
            sobol: Sobol::new(dim, seed)?,
            warm_steps: 0,
            observations: Vec::new(),
        })
    }

    /// Advances the internal Sobol startup sequence and post-warmup seed offset across
    /// warm-started or pending trials so consecutive stateless calls do not repeat.
    pub fn advance_sobol(&mut self, steps: usize) {
        self.sobol.advance(steps);
        self.warm_steps = self.warm_steps.saturating_add(steps);
    }

    /// Records a completed scalar maximization trial (internally stored as `-score`).
    pub fn tell(&mut self, trial: &TpeTrial) {
        if trial.state != EvalStatus::Passed {
            return;
        }
        let Some(score) = trial.score.filter(|s| s.is_finite()) else {
            return;
        };
        let normalized = self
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
        self.observations.push((normalized, -score));
    }

    /// Suggests the next point using Sobol warmup or `egobox-ego` Expected Improvement.
    pub fn ask(&mut self) -> Result<BTreeMap<String, Value>> {
        let dim = self.space.dim();
        if self.observations.len() < self.n_startup_trials {
            let u = self.sobol.next_point();
            return Ok(self.space.decode(&u));
        }
        let n = self.observations.len();
        let (mut x_flat, mut y_flat) = (Vec::with_capacity(n * dim), Vec::with_capacity(n));
        for (x, y) in &self.observations {
            x_flat.extend_from_slice(x);
            y_flat.push(*y);
        }
        let x_data = Array2::from_shape_vec((n, dim), x_flat)
            .map_err(|e| BrachisError::Internal(format!("gp-ego x matrix error: {e}")))?;
        let y_data = Array2::from_shape_vec((n, 1), y_flat)
            .map_err(|e| BrachisError::Internal(format!("gp-ego y matrix error: {e}")))?;
        let limits = Array2::from_shape_vec((dim, 2), [0.0, 1.0].repeat(dim))
            .map_err(|e| BrachisError::Internal(format!("gp-ego bounds error: {e}")))?;
        let service = EgorServiceBuilder::optimize()
            .configure(|conf| {
                conf.infill_strategy(InfillStrategy::EI).seed(
                    self.seed
                        .wrapping_add(n as u64)
                        .wrapping_add(self.warm_steps as u64),
                )
            })
            .min_within(&limits)
            .map_err(|e| BrachisError::Internal(format!("egobox-ego config error: {e}")))?;
        let suggested = service
            .suggest(&x_data, &y_data)
            .map_err(|e| BrachisError::Internal(format!("egobox-ego suggest error: {e}")))?;
        Ok(self
            .space
            .decode(&suggested.row(0).iter().copied().collect::<Vec<_>>()))
    }
}
