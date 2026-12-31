//! `brachis tune`: hyperparameter constant sweep via `brachis_core::tuner::ConstantTuner`.

use super::{extract_json_score, last_json_object, print_json};
use anyhow::{Context, Result};
use brachis_core::{
    EvalStatus, TpeTrial,
    code::params::substitute_evolve_params,
    eval::{
        sandbox::{SandboxProfile, wrap_command},
        timing::{ProcessSpec, run_timed_process_blocking},
    },
    tuner::{ConstantTuner, TunerAlgorithm, TunerConfig},
};
use clap::{Args, ValueEnum};
use serde::Serialize;
use std::{collections::BTreeMap, fs, path::PathBuf, time::Duration};

/// Optimizer backend selected for `brachis tune`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TunerAlgo {
    Sobol,
    Tpe,
    Cmaes,
    Nsga2,
    GpEgo,
}

/// Execution sandbox policy for `brachis tune` evaluation commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TuneSandboxArg {
    Local,
    #[value(alias = "trusted_host")]
    TrustedHost,
}

/// Arguments for `brachis tune`.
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
    /// Per-trial evaluation timeout in seconds (prevents infinite loops from hanging).
    #[arg(long, default_value_t = 60)]
    pub timeout_secs: u64,
    /// Sandbox mode for `--eval-cmd` (`local` or `trusted_host`).
    #[arg(long, value_enum, default_value_t = TuneSandboxArg::Local)]
    pub sandbox: TuneSandboxArg,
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

/// Executes `brachis tune` using `brachis_core::tuner::ConstantTuner`.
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
    let sandbox_profile = match args.sandbox {
        TuneSandboxArg::Local => SandboxProfile::restricted(vec![tmp_dir.clone()]),
        TuneSandboxArg::TrustedHost => SandboxProfile {
            enabled: false,
            ..SandboxProfile::default()
        },
    };
    let trial_timeout = Duration::from_secs(args.timeout_secs.max(1));
    let trial_cwd = args
        .target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(std::path::Path::to_path_buf);
    for idx in 0..args.trials {
        let (mut trial, rendered) = tuner.suggest_code()?;
        let cand_path = tmp_dir.join(format!("cand_{idx}.{ext}"));
        fs::write(&cand_path, &rendered)?;
        let out = run_tune_eval_cmd(
            &args.eval_cmd,
            &cand_path,
            trial_cwd.clone(),
            trial_timeout,
            &sandbox_profile,
        )
        .with_context(|| format!("executing eval command on trial {idx}"))?;
        if let Some(ref warn_msg) = out.sandbox_warning {
            tracing::warn!(trial = idx, warning = %warn_msg, "tune sandbox fallback warning");
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let parsed = last_json_object(&stdout);
        let succeeded = out.exit_code == Some(0) && !out.timed_out && !out.cancelled;
        if out.timed_out {
            tracing::warn!(
                trial = idx,
                timeout_secs = trial_timeout.as_secs(),
                "tune eval command timed out"
            );
        }
        if succeeded && args.algo == TunerAlgo::Nsga2 && args.objectives >= 2 {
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
        } else if succeeded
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

/// Runs one `brachis tune` shell evaluation through `wrap_command` and bounded process timing.
fn run_tune_eval_cmd(
    eval_cmd: &str,
    cand_path: &std::path::Path,
    cwd: Option<PathBuf>,
    timeout: Duration,
    sandbox_profile: &SandboxProfile,
) -> Result<brachis_core::eval::timing::TimedOutput> {
    let raw_args = vec!["-c".to_owned(), eval_cmd.to_owned()];
    let (program, wrapped_args, sandbox_warning) = wrap_command("sh", &raw_args, sandbox_profile)?;
    let mut spec = ProcessSpec::new(program, wrapped_args);
    spec.cwd = cwd;
    spec.env = vec![(
        "EVOLVE_CANDIDATE_PATH".to_owned(),
        cand_path.display().to_string(),
    )];
    spec.timeout = timeout;
    spec.sandbox = None;
    let mut output = run_timed_process_blocking(&spec)?;
    if output.sandbox_warning.is_none() {
        output.sandbox_warning = sandbox_warning;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tune_eval_cmd_times_out_infinite_loop() {
        let dir = std::env::temp_dir().join(format!("evolve-tune-test-{}", uuid::Uuid::now_v7()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        let cand = dir.join("cand.py");
        fs::write(&cand, "x = 1\n").expect("write cand");
        let profile = SandboxProfile {
            enabled: false,
            ..SandboxProfile::default()
        };
        let out = run_tune_eval_cmd(
            "while true; do sleep 1; done",
            &cand,
            Some(dir.clone()),
            Duration::from_secs(1),
            &profile,
        )
        .expect("run timed cmd");
        assert!(out.timed_out);
        assert_ne!(out.exit_code, Some(0));
        if let Err(err) = fs::remove_dir_all(&dir) {
            tracing::debug!(error = %err, "cleanup temp tune test dir");
        }
    }
}
