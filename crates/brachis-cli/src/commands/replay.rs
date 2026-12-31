//! `brachis replay`: SHA-256 hash-chain verification and replay for JSONL ledgers and SQLite DBs.

use super::print_json;
use anyhow::{Context, Result};
use brachis_core::{
    EventSeq, LedgerEvent,
    storage::{blobs::sanitize_segment, ledger::JsonlLedger, sqlite::SqliteStore},
};
use clap::Args;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

/// Arguments for `brachis replay`.
#[derive(Debug, Args)]
pub struct ReplayArgs {
    /// Path to ledger JSONL file (`ledger.jsonl` / `runner_events.jsonl`) or SQLite DB (`brachis.db`).
    pub path: PathBuf,
    /// Stop replaying after this sequence number (inclusive).
    #[arg(long)]
    pub until_seq: Option<u64>,
    /// Require strict cryptographic hash-chain verification (fails exit code on tampering).
    #[arg(long)]
    pub verify: bool,
    /// Emit summary as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Executes `brachis replay`.
pub async fn exec(args: ReplayArgs) -> Result<()> {
    let ext = args
        .path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if matches!(ext.as_deref(), Some("db" | "sqlite" | "sqlite3")) {
        replay_sqlite(&args)
    } else {
        replay_jsonl(&args)
    }
}

struct JsonlReplaySummary {
    total: usize,
    hash_verified: usize,
    chain_ok: bool,
    last_seq: Option<u64>,
}

fn verify_jsonl_file(
    path: &Path,
    until_seq: Option<u64>,
    strict: bool,
) -> Result<JsonlReplaySummary> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let (mut total, mut hash_verified, mut chain_ok) = (0usize, 0usize, true);
    let (mut expected_seq, mut expected_prev, mut last_seq) = (EventSeq(1), None::<String>, None);
    for (idx, line_res) in BufReader::new(file).lines().enumerate() {
        let line = line_res.with_context(|| format!("reading line {}", idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(ev) = serde_json::from_str::<LedgerEvent>(trimmed) {
            if until_seq.is_some_and(|limit| ev.seq.0 > limit) {
                break;
            }
            if ev.seq != expected_seq || ev.prev_hash != expected_prev {
                chain_ok = false;
                if strict {
                    anyhow::bail!(
                        "ledger chain broken at line {} seq {} in {} (expected seq {})",
                        idx + 1,
                        ev.seq.0,
                        path.display(),
                        expected_seq.0
                    );
                }
            }
            let h = JsonlLedger::compute_line_event_hash(trimmed, &ev)?;
            if ev.hash == h {
                hash_verified += 1;
            } else {
                chain_ok = false;
                if strict {
                    anyhow::bail!(
                        "ledger hash mismatch at line {} seq {} in {}: expected {h}, found {}",
                        idx + 1,
                        ev.seq.0,
                        path.display(),
                        ev.hash
                    );
                }
            }
            expected_prev = Some(ev.hash);
            expected_seq = ev.seq.next();
            last_seq = Some(ev.seq.0);
        } else {
            let _: serde_json::Value = serde_json::from_str(trimmed)
                .with_context(|| format!("invalid JSON at line {}", idx + 1))?;
            if strict || hash_verified > 0 {
                chain_ok = false;
                if strict {
                    anyhow::bail!(
                        "line {} in {} is not a hash-chained LedgerEvent",
                        idx + 1,
                        path.display()
                    );
                }
            }
        }
        total += 1;
    }
    Ok(JsonlReplaySummary {
        total,
        hash_verified,
        chain_ok,
        last_seq,
    })
}

fn replay_jsonl(args: &ReplayArgs) -> Result<()> {
    let summary = verify_jsonl_file(&args.path, args.until_seq, args.verify)?;
    let report = serde_json::json!({
        "path": args.path,
        "events_replayed": summary.total,
        "last_seq": summary.last_seq,
        "chain_ok": summary.chain_ok,
        "hash_verified": summary.hash_verified,
    });
    if args.json {
        print_json(&report)?;
    } else {
        println!(
            "Replayed {} event(s) from {} (chain_ok={}, hash_verified={}, last_seq={:?})",
            summary.total,
            args.path.display(),
            summary.chain_ok,
            summary.hash_verified,
            summary.last_seq
        );
    }
    if args.verify && !summary.chain_ok {
        anyhow::bail!("ledger hash-chain verification failed");
    }
    Ok(())
}

fn replay_sqlite(args: &ReplayArgs) -> Result<()> {
    let store = SqliteStore::open_read_only(&args.path)
        .with_context(|| format!("opening sqlite DB {}", args.path.display()))?;
    let runs = store
        .list_runs(1_000)
        .with_context(|| format!("listing runs in {}", args.path.display()))?;
    let state_root = args.path.parent().unwrap_or_else(|| Path::new("."));

    let (mut total_candidates, mut total_measurements, mut total_paradigms, mut total_strategies) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut ledger_events_replayed, mut hash_verified, mut ledgers_verified) =
        (0usize, 0usize, 0usize);
    let mut chain_ok = true;
    let mut run_summaries = Vec::with_capacity(runs.len());

    for run in &runs {
        let candidates = store.list_candidates_for_run(&run.id, None)?;
        let measurements: usize = store
            .connection()
            .query_row(
                "SELECT COUNT(*) FROM measurements WHERE run_id = ?1",
                [run.id.as_str()],
                |row| row.get::<_, i64>(0),
            )
            .map(|n| n.max(0) as usize)?;
        let paradigms = store.list_paradigm_attempts(&run.id, 10_000)?;
        let strategies = store.list_strategies(&run.id)?;

        total_candidates += candidates.len();
        total_measurements += measurements;
        total_paradigms += paradigms.len();
        total_strategies += strategies.len();

        let ledger_path = state_root
            .join("runs")
            .join(sanitize_segment(run.id.as_str()))
            .join("ledger.jsonl");
        let ledger_summary = if ledger_path.is_file() {
            let s = verify_jsonl_file(&ledger_path, args.until_seq, args.verify)?;
            ledger_events_replayed += s.total;
            hash_verified += s.hash_verified;
            ledgers_verified += 1;
            if !s.chain_ok {
                chain_ok = false;
            }
            Some(s)
        } else {
            None
        };

        run_summaries.push(serde_json::json!({
            "run_id": run.id.as_str(),
            "preset": run.preset,
            "iteration": run.iteration,
            "best_score": run.best_score,
            "candidates": candidates.len(),
            "measurements": measurements,
            "paradigm_attempts": paradigms.len(),
            "strategies": strategies.len(),
            "ledger_events": ledger_summary.as_ref().map_or(0, |s| s.total),
            "ledger_chain_ok": ledger_summary.as_ref().map(|s| s.chain_ok),
        }));
    }

    let report = serde_json::json!({
        "path": args.path,
        "runs_count": runs.len(),
        "candidates_count": total_candidates,
        "measurements_count": total_measurements,
        "paradigm_attempts_count": total_paradigms,
        "strategies_count": total_strategies,
        "ledgers_verified": ledgers_verified,
        "events_replayed": ledger_events_replayed,
        "hash_verified": hash_verified,
        "chain_ok": chain_ok,
        "runs": run_summaries,
    });
    if args.json {
        print_json(&report)?;
    } else {
        println!(
            "Replayed {} run(s) from {} (candidates={}, measurements={}, paradigms={}, strategies={}, ledger_events={}, chain_ok={})",
            runs.len(),
            args.path.display(),
            total_candidates,
            total_measurements,
            total_paradigms,
            total_strategies,
            ledger_events_replayed,
            chain_ok
        );
    }
    if args.verify && !chain_ok {
        anyhow::bail!("SQLite sibling ledger hash-chain verification failed");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brachis_core::{
        CandidateId, EngineHandle, EvalEvidence, EvalReport, EvalStatus, EvalTier, EvolutionConfig,
        IntegrityChecks, IslandId, MeasurementTensor, Proposal, VariationOpKind,
    };
    use chrono::Utc;
    use std::collections::BTreeMap;
    use std::fs;
    use uuid::Uuid;

    #[tokio::test]
    async fn replay_sqlite_reads_persisted_tables_and_verifies_sibling_ledger() {
        let dir = std::env::temp_dir().join(format!("evolve-replay-sqlite-{}", Uuid::now_v7()));
        fs::create_dir_all(&dir).unwrap();
        let cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            run_name: Some("replay-db-test".to_owned()),
            ..EvolutionConfig::default()
        };
        let engine = EngineHandle::init_run(cfg).await.expect("init run");
        let cid = CandidateId::new();
        let prop = Proposal {
            id: cid,
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Seed,
            proposed_code: "def solve():\n    return 42\n".to_owned(),
            diff_patch: None,
            rationale: Some("seed".to_owned()),
            thought: None,
            model: None,
            cost_usd: Some(0.0),
            latency_ms: Some(1),
            tpe_trial: None,
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
            paradigm: None,
            search_mode: None,
            ticket_id: None,
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };
        let pre = EvalReport {
            candidate_id: cid,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(42.0),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([("combined_score".to_owned(), 42.0)]),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        let _ = engine
            .evaluate_and_commit(prop, Some(pre))
            .await
            .expect("commit seed");
        engine.checkpoint().await.expect("checkpoint");

        let db_path = dir.join("brachis.db");
        assert!(db_path.is_file());
        exec(ReplayArgs {
            path: db_path,
            until_seq: None,
            verify: true,
            json: true,
        })
        .await
        .expect("brachis replay <brachis.db> must succeed");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn replay_verify_rejects_tampered_non_ledger_json_line() {
        let dir =
            std::env::temp_dir().join(format!("evolve-replay-tamper-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&dir).unwrap();
        let ledger = dir.join("ledger.jsonl");
        fs::write(&ledger, "{\"tampered\": true}\n").unwrap();
        let err = verify_jsonl_file(&ledger, None, true)
            .err()
            .expect("strict verify must fail on non-LedgerEvent line");
        assert!(
            err.to_string().contains("not a hash-chained LedgerEvent"),
            "unexpected error: {err}"
        );
        let relaxed = verify_jsonl_file(&ledger, None, false).expect("non-strict legacy jsonl");
        assert_eq!(relaxed.total, 1);
        assert_eq!(relaxed.hash_verified, 0);
        assert!(relaxed.chain_ok);
        let _ = fs::remove_dir_all(&dir);
    }
}
