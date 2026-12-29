//! `evolve status`: reads persisted run progress from SQLite (`evolve.db`) or `checkpoint.json`.

use super::{open_sqlite_run, print_json};
use anyhow::{Context, Result};
use clap::Args;
use evolve_llm::RunnerCheckpoint;
use std::path::PathBuf;

/// Arguments for `evolve status`.
#[derive(Debug, Args)]
pub struct StatusArgs {
    /// Run state directory containing `evolve.db` (or `checkpoint.json`).
    #[arg(long, default_value = ".evolve")]
    pub state_dir: PathBuf,
    /// Optional run ID (defaults to most recently updated run).
    #[arg(long)]
    pub run_id: Option<String>,
    /// Output machine-readable JSON instead of human-readable text.
    #[arg(long)]
    pub json: bool,
}

/// Executes `evolve status`.
pub async fn exec(args: StatusArgs) -> Result<()> {
    let db_path = args.state_dir.join("evolve.db");
    if db_path.exists() {
        let (store, run) = open_sqlite_run(&args.state_dir, args.run_id.as_deref())?;
        let islands = store.list_islands(&run.id)?;
        if args.json {
            return print_json(&serde_json::json!({ "run": run, "islands": islands }));
        }
        let best = run
            .best_score
            .map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
        println!(
            "Run ID:      {} (preset={}, status={})\nIteration:   {}/{}\nEvaluations: {} (accepted={}, rejected={}, stagnation={})\nBest Score:  {best} (baseline={:?}, candidate={:?})\nCost USD:    ${:.6}\nIslands:     {}",
            run.id,
            run.preset,
            run.status,
            run.iteration,
            run.max_iterations,
            run.total_evaluations,
            run.accepted_count,
            run.rejected_count,
            run.stagnation_steps,
            run.baseline_score,
            run.best_candidate_id,
            run.total_cost_usd,
            islands.len()
        );
        return Ok(());
    }
    let cp_path = args.state_dir.join("checkpoint.json");
    let cp = RunnerCheckpoint::load(&cp_path)
        .with_context(|| format!("loading checkpoint {}", cp_path.display()))?
        .with_context(|| {
            format!(
                "neither {} nor {} found",
                db_path.display(),
                cp_path.display()
            )
        })?;
    if args.json {
        return print_json(&cp);
    }
    let best = cp
        .best_score
        .map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
    println!(
        "Run ID:      {}\nIteration:   {}\nEvaluations: {} (accepted={}, rejected={})\nBest Score:  {best} (candidate={:?})\nBudget Used: {} tokens | ${:.6} | {:.4} AI credits",
        cp.run_id,
        cp.iteration,
        cp.total_evaluations,
        cp.accepted_count,
        cp.rejected_count,
        cp.best_candidate_id,
        cp.spent_tokens,
        cp.spent_usd,
        cp.spent_ai_credits
    );
    Ok(())
}
