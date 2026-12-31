//! `brachis inspect`: read-only candidate, diff, insight, and ledger inspector.

use super::{open_sqlite_run, print_json};
use anyhow::{Context, Result};
use brachis_core::{
    CandidateId, Program,
    storage::{blobs::BlobStore, ledger::JsonlLedger, sqlite::CandidateQuery},
};
use brachis_llm::RunnerCheckpoint;
use clap::Args;
use similar::TextDiff;
use std::{collections::BTreeSet, fs, path::PathBuf, str::FromStr};

/// Arguments for `brachis inspect`.
#[derive(Debug, Args)]
pub struct InspectArgs {
    /// Run state directory containing `brachis.db` (or `checkpoint.json`).
    #[arg(long, default_value = ".brachis")]
    pub state_dir: PathBuf,
    /// Optional run ID (defaults to most recently updated run in SQLite).
    #[arg(long)]
    pub run_id: Option<String>,
    /// Optional candidate UUID (defaults to current best candidate).
    #[arg(long)]
    pub candidate: Option<String>,
    /// Show distilled meta-reflection insights instead of a program.
    #[arg(long)]
    pub insights: bool,
    /// Print full source code of the selected candidate.
    #[arg(long)]
    pub code: bool,
    /// Print unified diff against the candidate's parent.
    #[arg(long)]
    pub diff: bool,
    /// Show the last N forensic ledger events.
    #[arg(long)]
    pub events: Option<usize>,
    /// Output JSON.
    #[arg(long)]
    pub json: bool,
}

/// Executes `brachis inspect`.
pub async fn exec(args: InspectArgs) -> Result<()> {
    if !super::discover_sqlite_dbs(&args.state_dir).is_empty() {
        inspect_sqlite(&args)
    } else {
        inspect_checkpoint(&args)
    }
}

fn inspect_sqlite(args: &InspectArgs) -> Result<()> {
    let (store, run) = open_sqlite_run(&args.state_dir, args.run_id.as_deref())?;
    let blobs_dir = args
        .state_dir
        .join("runs")
        .join(brachis_core::storage::blobs::sanitize_segment(
            run.id.as_str(),
        ))
        .join("blobs");
    let blobs = blobs_dir
        .is_dir()
        .then(|| BlobStore::at_dir(&blobs_dir).ok())
        .flatten();
    if let Some(n) = args.events {
        let all = JsonlLedger::new(&args.state_dir).read_all(&run.id)?;
        for ev in &all[all.len().saturating_sub(n)..] {
            println!("{}", serde_json::to_string(ev)?);
        }
        return Ok(());
    }
    if args.insights {
        match store.latest_insight(&run.id)? {
            Some(ins) if args.json => print_json(&ins)?,
            Some(ins) => {
                println!("Insights @ iter {}\n{}", ins.iteration, ins.summary);
                for (i, r) in ins.recommendations.iter().enumerate() {
                    println!("  {}. {r}", i + 1);
                }
            }
            None => println!("No insights recorded for run {}.", run.id),
        }
        return Ok(());
    }
    let target = match (&args.candidate, run.best_candidate_id) {
        (Some(c), _) => store.get_candidate(
            CandidateId::from_str(c).context("invalid candidate UUID")?,
            blobs.as_ref(),
        )?,
        (None, Some(bid)) => store.get_candidate(bid, blobs.as_ref())?,
        (None, None) => store
            .search_candidates(
                &run.id,
                &CandidateQuery {
                    limit: 1,
                    ..CandidateQuery::default()
                },
                blobs.as_ref(),
            )?
            .into_iter()
            .next(),
    }
    .context("matching candidate not found in SQLite DB")?;
    if args.json {
        return print_json(&target);
    }
    println!(
        "Candidate: {}\nIsland:    {} | Generation: {} | Iter: {}\nOp:        {:?}\nMetrics:   {:?}",
        target.id,
        target.island_id,
        target.generation,
        target.iteration_found,
        target.variation_op,
        target.metrics
    );
    if let Some(report) = &target.eval_report {
        println!(
            "Status:    {:?} | Score: {:?}",
            report.status, report.primary_score
        );
    }
    if args.diff {
        let parent = target
            .parent_id
            .and_then(|pid| store.get_candidate(pid, blobs.as_ref()).ok().flatten());
        println!(
            "\n--- DIFF ---\n{}",
            format_program_diff(&target, parent.as_ref())
        );
    }
    if args.code {
        println!("\n--- CODE ---\n{}", format_program_code(&target));
    }
    Ok(())
}

fn inspect_checkpoint(args: &InspectArgs) -> Result<()> {
    if let Some(n) = args.events {
        let path = args.state_dir.join("runner_events.jsonl");
        let raw =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let lines: Vec<&str> = raw.lines().collect();
        for line in &lines[lines.len().saturating_sub(n)..] {
            println!("{line}");
        }
        return Ok(());
    }
    let cp_path = args.state_dir.join("checkpoint.json");
    let cp = RunnerCheckpoint::load(&cp_path)?
        .with_context(|| format!("no checkpoint found at {}", cp_path.display()))?;
    if args.insights {
        match &cp.insights {
            Some(ins) if args.json => print_json(ins)?,
            Some(ins) => {
                println!("Insights @ iter {}\n{}", ins.iteration, ins.summary);
                for (i, r) in ins.recommendations.iter().enumerate() {
                    println!("  {}. {r}", i + 1);
                }
            }
            None => println!("No insights recorded for run {}.", cp.run_id),
        }
        return Ok(());
    }
    let target = match (&args.candidate, cp.best_candidate_id) {
        (Some(c), _) => cp.programs.iter().find(|p| p.id.to_string() == *c),
        (None, Some(bid)) => cp.programs.iter().find(|p| p.id == bid),
        (None, None) => cp.programs.last(),
    }
    .context("matching candidate not found in checkpoint")?;
    if args.json {
        return print_json(target);
    }
    println!(
        "Candidate: {} | Score: {:?}",
        target.id,
        target.eval_report.as_ref().and_then(|r| r.primary_score)
    );
    if args.diff {
        let parent = target
            .parent_id
            .and_then(|pid| cp.programs.iter().find(|p| p.id == pid));
        println!("\n--- DIFF ---\n{}", format_program_diff(target, parent));
    }
    if args.code {
        println!("\n--- CODE ---\n{}", format_program_code(target));
    }
    Ok(())
}

/// Formats a unified diff for either single-file or multi-file `candidate_files` candidates.
fn format_program_diff(target: &Program, parent: Option<&Program>) -> String {
    let parent_has_files = parent.is_some_and(|p| !p.candidate_files.is_empty());
    if !target.candidate_files.is_empty() || parent_has_files {
        let mut all_paths = BTreeSet::new();
        if let Some(p) = parent {
            all_paths.extend(p.candidate_files.keys().cloned());
        }
        all_paths.extend(target.candidate_files.keys().cloned());
        let fallback_parent_ep = parent
            .filter(|p| p.candidate_files.is_empty())
            .and_then(|p| {
                p.entrypoint_path
                    .as_deref()
                    .or(target.entrypoint_path.as_deref())
            });
        let fallback_target_ep = target
            .candidate_files
            .is_empty()
            .then(|| {
                target
                    .entrypoint_path
                    .as_deref()
                    .or_else(|| parent.and_then(|p| p.entrypoint_path.as_deref()))
            })
            .flatten();

        let mut unified = String::new();
        for path in all_paths {
            let old_src = parent
                .and_then(|p| {
                    p.candidate_files
                        .get(&path)
                        .map(String::as_str)
                        .or_else(|| {
                            (fallback_parent_ep == Some(path.as_str())).then_some(p.code.as_str())
                        })
                })
                .unwrap_or("");
            let new_src = target
                .candidate_files
                .get(&path)
                .map(String::as_str)
                .or_else(|| {
                    (fallback_target_ep == Some(path.as_str())).then_some(target.code.as_str())
                })
                .unwrap_or("");
            if old_src == new_src {
                continue;
            }
            unified.push_str(
                &TextDiff::from_lines(old_src, new_src)
                    .unified_diff()
                    .context_radius(3)
                    .header(&format!("a/{path}"), &format!("b/{path}"))
                    .to_string(),
            );
        }
        unified
    } else {
        let parent_code = parent.map_or("", |p| p.code.as_str());
        TextDiff::from_lines(parent_code, &target.code)
            .unified_diff()
            .context_radius(3)
            .header("a/parent", "b/candidate")
            .to_string()
    }
}

/// Formats full source code across all `candidate_files` when multi-file, or `target.code` otherwise.
fn format_program_code(target: &Program) -> String {
    if target.candidate_files.is_empty() {
        return target.code.clone();
    }
    let mut out = String::new();
    for (idx, (path, content)) in target.candidate_files.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&format!("=== {path} ===\n{content}"));
        if !content.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use brachis_core::{AcceptanceState, IslandId, RunId, VariationOpKind};
    use chrono::Utc;
    use std::collections::BTreeMap;

    fn mk_prog(
        id: CandidateId,
        parent_id: Option<CandidateId>,
        main_src: &str,
        helper_src: &str,
    ) -> Program {
        Program {
            id,
            run_id: RunId::from_slug("inspect-test"),
            parent_id,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            generation: usize::from(parent_id.is_some()) as u64,
            iteration_found: 1,
            code: main_src.into(),
            language: "python".into(),
            code_hash: format!("h-{id}"),
            git_oid: None,
            metrics: BTreeMap::from([("combined_score".into(), 2.0)]),
            features: BTreeMap::new(),
            eval_report: None,
            variation_op: Some(VariationOpKind::Diff),
            migrant: false,
            offspring_count: 0,
            candidate_files: BTreeMap::from([
                ("main.py".into(), main_src.into()),
                ("helper.py".into(), helper_src.into()),
            ]),
            entrypoint_path: Some("main.py".into()),
            paradigm: None,
            search_mode: None,
            branch_index: None,
            acceptance: AcceptanceState::Champion,
            tokens_used: None,
            changes_description: None,
            tpe_params: None,
            migrated_from_island: None,
            migration_reason: None,
            metadata: BTreeMap::new(),
            created_at: Utc::now(),
        }
    }

    #[test]
    fn final_signoff_medium2_inspect_multifile_diff_code_and_checkpoint_diff() {
        let pid = CandidateId::new();
        let cid = CandidateId::new();
        let parent = mk_prog(
            pid,
            None,
            "def main(): return helper()\n",
            "def helper(): return 1\n",
        );
        let child = mk_prog(
            cid,
            Some(pid),
            "def main(): return helper()\n",
            "def helper(): return 42\n",
        );

        let diff = format_program_diff(&child, Some(&parent));
        assert!(diff.contains("a/helper.py") && diff.contains("b/helper.py"));
        assert!(diff.contains("-def helper(): return 1"));
        assert!(diff.contains("+def helper(): return 42"));
        assert!(
            !diff.contains("a/main.py"),
            "unchanged main.py should be omitted"
        );

        let code = format_program_code(&child);
        assert!(code.contains("=== main.py ==="));
        assert!(code.contains("=== helper.py ==="));
        assert!(code.contains("return 42"));

        // Verify inspect_checkpoint --diff --code succeeds on a saved checkpoint.json.
        let dir = std::env::temp_dir().join(format!(
            "evolve-inspect-cp-{}",
            uuid::Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&dir).unwrap();
        let cp = RunnerCheckpoint {
            run_id: RunId::from_slug("inspect-test"),
            iteration: 2,
            total_evaluations: 2,
            accepted_count: 2,
            rejected_count: 0,
            best_score: Some(2.0),
            best_candidate_id: Some(cid),
            spent_tokens: 0,
            spent_usd: 0.0,
            spent_ai_credits: 0.0,
            programs: vec![parent, child],
            insights: None,
            bandit_state: None,
            saved_at: Utc::now(),
        };
        fs::write(
            dir.join("checkpoint.json"),
            serde_json::to_string_pretty(&cp).expect("serialize cp"),
        )
        .expect("save cp");
        inspect_checkpoint(&InspectArgs {
            state_dir: dir.clone(),
            run_id: None,
            candidate: None,
            insights: false,
            code: true,
            diff: true,
            events: None,
            json: false,
        })
        .expect("inspect_checkpoint with --diff and --code");
        inspect_checkpoint(&InspectArgs {
            state_dir: dir.clone(),
            run_id: None,
            candidate: None,
            insights: true,
            code: false,
            diff: false,
            events: None,
            json: false,
        })
        .expect("inspect_checkpoint with --insights");
        let _ = fs::remove_dir_all(&dir);
    }
}
