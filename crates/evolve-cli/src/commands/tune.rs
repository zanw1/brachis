//! `evolve tune`: hyperparameter constant sweep via `evolve_core::tuner::ConstantTuner`.

use super::{extract_json_score, last_json_object, print_json};
use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use evolve_core::{
    EvalStatus, TpeTrial,
    code::params::substitute_evolve_params,
    tuner::{ConstantTuner, TunerAlgorithm, TunerConfig},
};
use serde::Serialize;
use std::{collections::BTreeMap, fs, path::PathBuf, process::Command};

/// Optimizer backend selected for `evolve tune`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TunerAlgo {
    Sobol,
    Tpe,
    Cmaes,
    Nsga2,
    GpEgo,
}

/// Arguments for `evolve tune`.
#[derive(Debug, Args)]
pub struct TuneArgs {
    /// Source file containing `EVOLVE-PARAM(...)` markers.
    pub target: PathBuf,
    /// Evaluator shell command receiving `EVOLVE_CANDIDATE_PATH` and printing JSON or numeric scalar.
    #[arg(long)]
    pub eval_cmd: String,
    /// Optimization algorithm (`sobol`, `tpe`, `cmaes`, `nsga2`, or `gp-ego` with `--features gp-ego`).
    #[arg(long, value_enum, default_value_t = TunerAlgo::Tpe)]
    pub algo: TunerAlgo,
    /// Number of trials to run.
    #[arg(long, default_value_t = 30)]
    pub trials: usize,
    /// Number of initial startup/Sobol trials for TPE/GP-EGO.
    #[arg(long, default_value_t = 8)]
    pub startup_trials: usize,
    /// Number of objectives for NSGA-II multi-objective tuning (reads JSON `objectives` array).
    #[arg(long, default_value_t = 1)]
    pub objectives: usize,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Optional output path to write the best substituted source code.
    #[arg(long)]
    pub write_best: Option<PathBuf>,
    /// Emit final summary as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
struct TuneSummary {
    target: PathBuf,
    algo: String,
    trials_run: usize,
    best_score: Option<f64>,
    best_params: BTreeMap<String, serde_json::Value>,
    pareto_count: usize,
    history: Vec<TpeTrial>,
}

/// Executes `evolve tune` using `evolve_core::tuner::ConstantTuner`.
pub async fn exec(args: TuneArgs) -> Result<()> {
    let algorithm = match args.algo {
        TunerAlgo::Sobol => TunerAlgorithm::Sobol,
        TunerAlgo::Tpe => TunerAlgorithm::MultivariateTpe,
        TunerAlgo::Cmaes => TunerAlgorithm::CmaEs,
        TunerAlgo::Nsga2 => TunerAlgorithm::Nsga2,
        #[cfg(feature = "gp-ego")]
        TunerAlgo::GpEgo => TunerAlgorithm::GpEgo,
        #[cfg(not(feature = "gp-ego"))]
        TunerAlgo::GpEgo => {
            anyhow::bail!("--algo gp-ego requires building with `--features gp-ego`")
        }
    };
    let source = fs::read_to_string(&args.target)
        .with_context(|| format!("reading {}", args.target.display()))?;
    let mut tuner = ConstantTuner::from_source(
        &source,
        TunerConfig {
            algorithm,
            seed: args.seed,
            n_startup_trials: args.startup_trials.min(args.trials.max(1)),
            n_objectives: args.objectives.max(1),
            ..TunerConfig::default()
        },
    )
    .with_context(|| {
        format!(
            "parsing EVOLVE-PARAM annotations in {}",
            args.target.display()
        )
    })?;

    let tmp_dir = std::env::temp_dir().join(format!("evolve-tune-{}", uuid::Uuid::now_v7()));
    fs::create_dir_all(&tmp_dir)?;
    let ext = args
        .target
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("py");
    for idx in 0..args.trials {
        let (mut trial, rendered) = tuner.suggest_code()?;
        let cand_path = tmp_dir.join(format!("cand_{idx}.{ext}"));
        fs::write(&cand_path, &rendered)?;
        let out = Command::new("sh")
            .arg("-c")
            .arg(&args.eval_cmd)
            .env("EVOLVE_CANDIDATE_PATH", &cand_path)
            .output()
            .with_context(|| format!("executing eval command on trial {idx}"))?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let parsed = last_json_object(&stdout);
        if out.status.success() && args.algo == TunerAlgo::Nsga2 && args.objectives >= 2 {
            let objs: Vec<f64> = parsed
                .as_ref()
                .and_then(|v| v.get("objectives"))
                .and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                .unwrap_or_default();
            if !objs.is_empty() {
                trial.state = EvalStatus::Passed;
                tuner.tell_multi(trial, objs);
                continue;
            }
        } else if out.status.success()
            && let Some(score) = parsed
                .as_ref()
                .and_then(extract_json_score)
                .or_else(|| stdout.trim().parse().ok())
        {
            trial.score = Some(score);
            trial.state = EvalStatus::Passed;
            tuner.tell(trial);
            continue;
        }
        trial.state = EvalStatus::Failed;
        tuner.tell(trial);
    }
    if let Err(err) = fs::remove_dir_all(&tmp_dir) {
        tracing::debug!(path = %tmp_dir.display(), error = %err, "failed cleaning temporary tune dir");
    }

    let best = tuner.best_trial().cloned();
    if let (Some(out_path), Some(b)) = (&args.write_best, &best) {
        fs::write(out_path, substitute_evolve_params(&source, &b.params)?)
            .with_context(|| format!("writing best candidate to {}", out_path.display()))?;
    }
    let summary = TuneSummary {
        target: args.target,
        algo: format!("{:?}", args.algo).to_ascii_lowercase(),
        trials_run: tuner.history().len(),
        best_score: best.as_ref().and_then(|b| b.score),
        best_params: best.map(|b| b.params).unwrap_or_default(),
        pareto_count: tuner.pareto_trials().len(),
        history: tuner.into_history(),
    };
    if args.json {
        print_json(&summary)
    } else {
        println!(
            "Tuned {} ({} trials, algo={}, pareto={}): best_score={:?} params={:?}",
            summary.target.display(),
            summary.trials_run,
            summary.algo,
            summary.pareto_count,
            summary.best_score,
            summary.best_params
        );
        Ok(())
    }
}
