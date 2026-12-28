//! `evolve inspect`: read-only candidate, diff, insight, and ledger inspector.

use std::{fs, path::PathBuf, str::FromStr};
use anyhow::{Context, Result};
use clap::Args;
use evolve_core::{CandidateId, storage::{blobs::BlobStore, ledger::JsonlLedger, sqlite::CandidateQuery}};
use evolve_llm::RunnerCheckpoint;
use similar::TextDiff;
use super::{open_sqlite_run, print_json};

/// Arguments for `evolve inspect`.
#[derive(Debug, Args)]
pub struct InspectArgs {
    /// Run state directory containing `evolve.db` (or `checkpoint.json`).
    #[arg(long, default_value = ".evolve")] pub state_dir: PathBuf,
    /// Optional run ID (defaults to most recently updated run in SQLite).
    #[arg(long)] pub run_id: Option<String>,
    /// Optional candidate UUID (defaults to current best candidate).
    #[arg(long)] pub candidate: Option<String>,
    /// Show distilled meta-reflection insights instead of a program.
    #[arg(long)] pub insights: bool,
    /// Print full source code of the selected candidate.
    #[arg(long)] pub code: bool,
    /// Print unified diff against the candidate's parent.
    #[arg(long)] pub diff: bool,
    /// Show the last N forensic ledger events.
    #[arg(long)] pub events: Option<usize>,
    /// Output JSON.
    #[arg(long)] pub json: bool,
}

/// Executes `evolve inspect`.
pub async fn exec(args: InspectArgs) -> Result<()> {
    if args.state_dir.join("evolve.db").exists() { inspect_sqlite(&args) } else { inspect_checkpoint(&args) }
}

fn inspect_sqlite(args: &InspectArgs) -> Result<()> {
    let (store, run) = open_sqlite_run(&args.state_dir, args.run_id.as_deref())?;
    let blobs = BlobStore::open(&args.state_dir, &run.id).ok();
    if let Some(n) = args.events {
        let all = JsonlLedger::new(&args.state_dir).read_all(&run.id)?;
        for ev in &all[all.len().saturating_sub(n)..] { println!("{}", serde_json::to_string(ev)?); }
        return Ok(());
    }
    if args.insights {
        match store.latest_insight(&run.id)? {
            Some(ins) if args.json => print_json(&ins)?,
            Some(ins) => {
                println!("Insights @ iter {}\n{}", ins.iteration, ins.summary);
                for (i, r) in ins.recommendations.iter().enumerate() { println!("  {}. {r}", i + 1); }
            }
            None => println!("No insights recorded for run {}.", run.id),
        }
        return Ok(());
    }
    let target = match (&args.candidate, run.best_candidate_id) {
        (Some(c), _) => store.get_candidate(CandidateId::from_str(c).context("invalid candidate UUID")?, blobs.as_ref())?,
        (None, Some(bid)) => store.get_candidate(bid, blobs.as_ref())?,
        (None, None) => store.search_candidates(&run.id, &CandidateQuery { limit: 1, ..CandidateQuery::default() }, blobs.as_ref())?.into_iter().next(),
    }.context("matching candidate not found in SQLite DB")?;
    if args.json { return print_json(&target); }
    println!("Candidate: {}\nIsland:    {} | Generation: {} | Iter: {}\nOp:        {:?}\nMetrics:   {:?}", target.id, target.island_id, target.generation, target.iteration_found, target.variation_op, target.metrics);
    if let Some(report) = &target.eval_report { println!("Status:    {:?} | Score: {:?}", report.status, report.primary_score); }
    if args.diff {
        let parent_code = target.parent_id.and_then(|pid| store.get_candidate(pid, blobs.as_ref()).ok().flatten()).map(|p| p.code).unwrap_or_default();
        println!("\n--- DIFF ---\n{}", TextDiff::from_lines(&parent_code, &target.code).unified_diff().context_radius(3).header("a/parent", "b/candidate"));
    }
    if args.code { println!("\n--- CODE ---\n{}", target.code); }
    Ok(())
}

fn inspect_checkpoint(args: &InspectArgs) -> Result<()> {
    if let Some(n) = args.events {
        let path = args.state_dir.join("runner_events.jsonl");
        let raw = fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let lines: Vec<&str> = raw.lines().collect();
        for line in &lines[lines.len().saturating_sub(n)..] { println!("{line}"); }
        return Ok(());
    }
    let cp_path = args.state_dir.join("checkpoint.json");
    let cp = RunnerCheckpoint::load(&cp_path)?.with_context(|| format!("no checkpoint found at {}", cp_path.display()))?;
    let target = match (&args.candidate, cp.best_candidate_id) {
        (Some(c), _) => cp.programs.iter().find(|p| p.id.to_string() == *c),
        (None, Some(bid)) => cp.programs.iter().find(|p| p.id == bid),
        (None, None) => cp.programs.last(),
    }.context("matching candidate not found in checkpoint")?;
    if args.json { return print_json(target); }
    println!("Candidate: {} | Score: {:?}", target.id, target.eval_report.as_ref().and_then(|r| r.primary_score));
    if args.code { println!("\n--- CODE ---\n{}", target.code); }
    Ok(())
}
