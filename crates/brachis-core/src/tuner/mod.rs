//! Pure-Rust constant tuner facade: Sobol, Multivariate TPE, CMA-ES, NSGA-II, and optional GP-EGO.

pub mod cmaes;
#[cfg(feature = "gp-ego")]
pub mod gp_ego;
pub mod nsga2;
pub mod sobol;
pub mod space;
pub mod tpe;

use crate::code::params::{ParamSchema, parse_evolve_params, substitute_evolve_params};
use crate::error::{BrachisError, Result};
use crate::model::{EvalStatus, Program, TpeSpace, TpeTrial};
use serde::{Deserialize, Serialize};

pub use cmaes::CmaEs;
#[cfg(feature = "gp-ego")]
pub use gp_ego::GpEgoTuner;
pub use nsga2::{Nsga2, fast_non_dominated_sort, nsga2_crowding_distance};
pub use sobol::Sobol;
pub use space::SearchSpace;
pub use tpe::{MultivariateTpe, TpeConfig};

/// Optimization backend selected for [`ConstantTuner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TunerAlgorithm {
    Sobol,
    #[default]
    MultivariateTpe,
    CmaEs,
    Nsga2,
    #[cfg(feature = "gp-ego")]
    GpEgo,
}

impl TunerAlgorithm {
    /// Canonical lowercase snake_case identifier returned in telemetry (`Section 6.2`, `E14`).
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Sobol => "sobol",
            Self::MultivariateTpe => "multivariate_tpe",
            Self::CmaEs => "cmaes",
            Self::Nsga2 => "nsga2",
            #[cfg(feature = "gp-ego")]
            Self::GpEgo => "gp_ego",
        }
    }

    /// Parses an explicit algorithm name strictly, accepting documented aliases (`gp-ego` / `gp_ego`)
    /// and rejecting unknown names or uncompiled optional features instead of silently degrading (`E14`).
    pub fn parse_strict(raw: &str) -> Result<Self> {
        let norm = raw.trim().to_ascii_lowercase();
        match norm.as_str() {
            "tpe" | "multivariate_tpe" | "multivariatetpe" => Ok(Self::MultivariateTpe),
            "sobol" => Ok(Self::Sobol),
            "cmaes" | "cma_es" | "cma-es" => Ok(Self::CmaEs),
            "nsga2" | "nsga_2" | "nsga-2" | "nsga-ii" => Ok(Self::Nsga2),
            #[cfg(feature = "gp-ego")]
            "gp-ego" | "gp_ego" | "gpego" | "ego" => Ok(Self::GpEgo),
            #[cfg(not(feature = "gp-ego"))]
            "gp-ego" | "gp_ego" | "gpego" | "ego" => Err(BrachisError::Validation(format!(
                "algorithm '{raw}' requires building brachis-core/brachis-mcp with --features gp-ego"
            ))),
            _ => Err(BrachisError::Validation(format!(
                "unrecognized tuner algorithm '{raw}'; supported: tpe, sobol, cmaes, nsga2, gp-ego (gp_ego)"
            ))),
        }
    }
}

/// Configuration for [`ConstantTuner`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TunerConfig {
    pub algorithm: TunerAlgorithm,
    pub seed: u64,
    pub n_startup_trials: usize,
    pub n_ei_candidates: usize,
    pub gamma: Option<f64>,
    pub n_objectives: usize,
    pub population_size: usize,
    pub sigma0: f64,
}

impl Default for TunerConfig {
    fn default() -> Self {
        Self {
            algorithm: TunerAlgorithm::MultivariateTpe,
            seed: 42,
            n_startup_trials: 10,
            n_ei_candidates: 32,
            gamma: None,
            n_objectives: 1,
            population_size: 16,
            sigma0: 0.25,
        }
    }
}

enum TunerBackend {
    Sobol(Sobol),
    Tpe(Box<MultivariateTpe>),
    CmaEs(CmaEs),
    Nsga2(Nsga2),
    #[cfg(feature = "gp-ego")]
    GpEgo(GpEgoTuner),
}

/// Unified ask/tell constant tuner with seamless `EVOLVE-PARAM` source round-trip.
pub struct ConstantTuner {
    space: SearchSpace,
    config: TunerConfig,
    backend: TunerBackend,
    next_trial_id: u64,
    history: Vec<TpeTrial>,
    objective_history: Vec<(TpeTrial, Vec<f64>)>,
    bound_template: Option<String>,
    valid_observations: usize,
}

impl ConstantTuner {
    /// Returns the decoded search space.
    #[must_use]
    pub fn space(&self) -> &SearchSpace {
        &self.space
    }

    /// Returns the tuner configuration.
    #[must_use]
    pub fn config(&self) -> &TunerConfig {
        &self.config
    }

    /// Returns all completed/observed trials recorded by this tuner.
    #[must_use]
    pub fn history(&self) -> &[TpeTrial] {
        &self.history
    }

    /// Consumes this tuner and returns its recorded trial history.
    #[must_use]
    pub fn into_history(self) -> Vec<TpeTrial> {
        self.history
    }

    /// Returns recorded multi-objective trials paired with their objective vectors.
    #[must_use]
    pub fn objective_history(&self) -> &[(TpeTrial, Vec<f64>)] {
        &self.objective_history
    }

    /// Number of validated, finite-scored observations used to train the surrogate (`Section 6.2`, `E15`).
    #[must_use]
    pub const fn valid_observations(&self) -> usize {
        self.valid_observations
    }

    /// Reports the active sampling phase (`quasi_random`, `sobol_warmup`, or `model_guided`) (`Section 6.2`, `E14`, `E15`).
    #[must_use]
    pub fn sampling_phase(&self) -> &'static str {
        match self.config.algorithm {
            TunerAlgorithm::Sobol => "quasi_random",
            _ if self.valid_observations < self.config.n_startup_trials => "sobol_warmup",
            _ => "model_guided",
        }
    }
    /// Creates a tuner directly from a [`TpeSpace`] and [`TunerConfig`].
    pub fn new(space: TpeSpace, config: TunerConfig) -> Result<Self> {
        Self::from_search_space(
            SearchSpace::from_tpe_space(space, Vec::new())?,
            config,
            None,
        )
    }

    /// Creates a tuner bound to `EVOLVE-PARAM(...)` annotations inside `source_code`.
    pub fn from_source(source_code: &str, config: TunerConfig) -> Result<Self> {
        let schema: ParamSchema = parse_evolve_params(source_code)?;
        Self::from_search_space(
            SearchSpace::from_tpe_space(schema.space, schema.conditions)?,
            config,
            Some(source_code.to_owned()),
        )
    }

    fn from_search_space(
        space: SearchSpace,
        config: TunerConfig,
        bound_template: Option<String>,
    ) -> Result<Self> {
        let backend = match config.algorithm {
            TunerAlgorithm::Sobol => {
                TunerBackend::Sobol(Sobol::new(space.dim().max(1), config.seed)?)
            }
            TunerAlgorithm::MultivariateTpe => TunerBackend::Tpe(Box::new(MultivariateTpe::new(
                space.clone(),
                TpeConfig {
                    n_startup_trials: config.n_startup_trials,
                    n_ei_candidates: config.n_ei_candidates,
                    gamma: config.gamma,
                    seed: config.seed,
                    ..TpeConfig::default()
                },
            ))),
            TunerAlgorithm::CmaEs => {
                TunerBackend::CmaEs(CmaEs::new(space.clone(), config.sigma0, config.seed)?)
            }
            TunerAlgorithm::Nsga2 => TunerBackend::Nsga2(Nsga2::new(
                space.clone(),
                config.population_size,
                config.n_objectives.max(2),
                config.seed,
            )),
            #[cfg(feature = "gp-ego")]
            TunerAlgorithm::GpEgo => TunerBackend::GpEgo(GpEgoTuner::new(
                space.clone(),
                config.n_startup_trials,
                config.seed,
            )?),
        };
        Ok(Self {
            space,
            config,
            backend,
            next_trial_id: 0,
            history: Vec::new(),
            objective_history: Vec::new(),
            bound_template,
            valid_observations: 0,
        })
    }

    /// Warm-starts the tuner from persisted [`TpeTrial`] history.
    ///
    /// Advances trial IDs and quasi-random cursors for in-space trials, while strictly excluding
    /// invalid, out-of-bounds, mismatched, or unpassed trials from surrogate training (`Section 6.2`, `E15`).
    pub fn warm_start(&mut self, trials: &[TpeTrial]) {
        for trial in trials {
            self.next_trial_id = self.next_trial_id.max(trial.trial_id + 1);
            let params_valid = self.space.validate_trial_params(&trial.params).is_ok();
            if !params_valid {
                continue;
            }
            match &mut self.backend {
                TunerBackend::Sobol(sobol) => sobol.advance(1),
                TunerBackend::Tpe(tpe) => tpe.advance_sobol(1),
                TunerBackend::CmaEs(cma) => cma.advance_queue(1),
                TunerBackend::Nsga2(nsga) => nsga.advance_sobol(1),
                #[cfg(feature = "gp-ego")]
                TunerBackend::GpEgo(gp) => gp.advance_sobol(1),
            }
            if trial.state == EvalStatus::Passed && trial.score.is_some_and(f64::is_finite) {
                self.tell(trial.clone());
            }
        }
    }

    /// Warm-starts from evaluated [`Program`] records carrying compatible in-bounds `tpe_params`
    /// or `EVOLVE-PARAM`, ignoring out-of-bounds or mismatched parameter spaces (`E15`).
    pub fn warm_start_from_programs(&mut self, programs: &[Program]) {
        for (idx, prog) in programs.iter().enumerate() {
            let Some(score) = prog
                .eval_report
                .as_ref()
                .filter(|r| r.status == EvalStatus::Passed)
                .and_then(|r| r.primary_score)
                .or_else(|| {
                    prog.is_accepted()
                        .then(|| prog.metrics.get("combined_score").copied())
                        .flatten()
                })
                .filter(|s| s.is_finite())
            else {
                continue;
            };
            let params = if let Some(map) = prog.effective_tpe_params() {
                map
            } else if let Ok(extracted) =
                crate::code::params::extract_current_param_values(&prog.code)
                && !extracted.is_empty()
            {
                extracted
            } else {
                continue;
            };
            if self.space.validate_trial_params(&params).is_err() {
                continue;
            }
            let already_seen = self.history.iter().any(|t| t.params == params);
            if already_seen {
                continue;
            }
            match &mut self.backend {
                TunerBackend::Sobol(sobol) => sobol.advance(1),
                TunerBackend::Tpe(tpe) => tpe.advance_sobol(1),
                TunerBackend::CmaEs(cma) => cma.advance_queue(1),
                TunerBackend::Nsga2(nsga) => nsga.advance_sobol(1),
                #[cfg(feature = "gp-ego")]
                TunerBackend::GpEgo(gp) => gp.advance_sobol(1),
            }
            let trial = TpeTrial {
                trial_id: u64::MAX.saturating_sub(idx as u64),
                params,
                score: Some(score),
                state: EvalStatus::Passed,
            };
            self.tell(trial);
        }
    }

    /// Proposes the next hyperparameter assignment (pending trial).
    pub fn ask(&mut self) -> Result<TpeTrial> {
        let params = match &mut self.backend {
            TunerBackend::Sobol(sobol) => {
                let u = sobol.next_point();
                self.space.decode(&u)
            }
            TunerBackend::Tpe(tpe) => tpe.ask()?,
            TunerBackend::CmaEs(cma) => cma.ask()?,
            TunerBackend::Nsga2(nsga) => nsga.ask()?,
            #[cfg(feature = "gp-ego")]
            TunerBackend::GpEgo(gp) => gp.ask()?,
        };
        let trial = TpeTrial {
            trial_id: self.next_trial_id,
            params,
            score: None,
            state: EvalStatus::Pending,
        };
        self.next_trial_id += 1;
        Ok(trial)
    }

    /// Reports a scalar maximization evaluation outcome for `trial`.
    ///
    /// Invalid, unpassed, or out-of-bounds trials are recorded for audit without training the
    /// surrogate (`Section 6.2`, `E15`).
    pub fn tell(&mut self, trial: TpeTrial) {
        let valid = trial.state == EvalStatus::Passed
            && trial.score.is_some_and(f64::is_finite)
            && self.space.validate_trial_params(&trial.params).is_ok();
        if valid {
            match &mut self.backend {
                TunerBackend::Sobol(_) => {}
                TunerBackend::Tpe(tpe) => tpe.tell(&trial),
                TunerBackend::CmaEs(cma) => cma.tell(&trial),
                TunerBackend::Nsga2(nsga) => {
                    if let Some(s) = trial.score {
                        nsga.tell(&trial, &[s]);
                    }
                }
                #[cfg(feature = "gp-ego")]
                TunerBackend::GpEgo(gp) => gp.tell(&trial),
            }
            self.valid_observations += 1;
        }
        self.history.push(trial);
    }

    /// Reports a multi-objective maximization outcome for `trial`.
    pub fn tell_multi(&mut self, mut trial: TpeTrial, objectives: Vec<f64>) {
        if let Some(&first) = objectives.first() {
            trial.score = Some(first);
        }
        match &mut self.backend {
            TunerBackend::Nsga2(nsga) => nsga.tell(&trial, &objectives),
            TunerBackend::Tpe(tpe) => tpe.tell(&trial),
            TunerBackend::CmaEs(cma) => cma.tell(&trial),
            TunerBackend::Sobol(_) => {}
            #[cfg(feature = "gp-ego")]
            TunerBackend::GpEgo(gp) => gp.tell(&trial),
        }
        self.objective_history.push((trial.clone(), objectives));
        self.history.push(trial);
    }

    /// Proposes the next trial and substitutes it into the bound source template.
    pub fn suggest_code(&mut self) -> Result<(TpeTrial, String)> {
        let template = self
            .bound_template
            .as_deref()
            .ok_or_else(|| {
                BrachisError::InvalidState(
                    "ConstantTuner was not initialized with from_source()".into(),
                )
            })?
            .to_owned();
        let trial = self.ask()?;
        let code = substitute_evolve_params(&template, &trial.params)?;
        Ok((trial, code))
    }

    /// Returns the highest-scoring completed trial seen so far.
    pub fn best_trial(&self) -> Option<&TpeTrial> {
        self.history
            .iter()
            .filter(|t| t.state == EvalStatus::Passed && t.score.is_some_and(f64::is_finite))
            .max_by(|a, b| a.score.unwrap().total_cmp(&b.score.unwrap()))
    }

    /// Returns the non-dominated Pareto trials (when using `tell_multi` / NSGA-II).
    pub fn pareto_trials(&self) -> Vec<&TpeTrial> {
        if self.objective_history.is_empty() {
            return self.best_trial().into_iter().collect();
        }
        let objs: Vec<Vec<f64>> = self
            .objective_history
            .iter()
            .map(|(_, o)| o.clone())
            .collect();
        fast_non_dominated_sort(&objs)
            .first()
            .map(|f| f.iter().map(|&i| &self.objective_history[i].0).collect())
            .unwrap_or_default()
    }
}
