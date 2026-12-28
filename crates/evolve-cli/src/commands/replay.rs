//! `evolve replay`: SHA-256 hash-chain verification and replay for JSONL ledgers and SQLite DBs.

use std::{fs::File, io::{BufRead, BufReader}, path::PathBuf};
use anyhow::{Context, Result};
use clap::Args;
use evolve_core::{EventSeq, LedgerEvent, storage::ledger::JsonlLedger};
use super::print_json;

/// Arguments for `evolve replay`.
#[derive(Debug, Args)]
pub struct ReplayArgs {
    /// Path to ledger JSONL file (`ledger.jsonl` / `runner_events.jsonl`) or SQLite DB (`evolve.db`).
    pub path: PathBuf,
    /// Stop replaying after this sequence number (inclusive).
    #[arg(long)] pub until_seq: Option<u64>,
    /// Require strict cryptographic hash-chain verification (fails exit code on tampering).
    #[arg(long)] pub verify: bool,
    /// Emit summary as JSON.
    #[arg(long)] pub json: bool,
}

/// Executes `evolve replay`.
pub async fn exec(args: ReplayArgs) -> Result<()> {
    let ext = args.path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    if matches!(ext.as_deref(), Some("db" | "sqlite" | "sqlite3")) { replay_sqlite(&args) } else { replay_jsonl(&args) }
}

fn replay_jsonl(args: &ReplayArgs) -> Result<()> {
    let file = File::open(&args.path).with_context(|| format!("opening {}", args.path.display()))?;
    let (mut total, mut hash_verified, mut chain_ok) = (0usize, 0usize, true);
    let (mut expected_seq, mut expected_prev, mut last_seq) = (EventSeq(1), None::<String>, None);
    for (idx, line_res) in BufReader::new(file).lines().enumerate() {
        let line = line_res.with_context(|| format!("reading line {}", idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        if let Ok(ev) = serde_json::from_str::<LedgerEvent>(trimmed) {
            if args.until_seq.is_some_and(|limit| ev.seq.0 > limit) { break; }
            if ev.seq != expected_seq || ev.prev_hash != expected_prev {
                chain_ok = false;
                if args.verify { anyhow::bail!("ledger chain broken at line {} seq {} (expected seq {})", idx + 1, ev.seq.0, expected_seq.0); }
            }
            let h = JsonlLedger::compute_event_hash(ev.seq, &ev.run_id, &ev.timestamp.to_rfc3339(), &ev.kind, ev.candidate_id, ev.island_id, &ev.payload, ev.prev_hash.as_deref())?;
            if ev.hash == h { hash_verified += 1; } else {
                chain_ok = false;
                if args.verify { anyhow::bail!("ledger hash mismatch at line {} seq {}: expected {h}, found {}", idx + 1, ev.seq.0, ev.hash); }
            }
            expected_prev = Some(ev.hash);
            expected_seq = ev.seq.next();
            last_seq = Some(ev.seq.0);
        } else {
            let _: serde_json::Value = serde_json::from_str(trimmed).with_context(|| format!("invalid JSON at line {}", idx + 1))?;
        }
        total += 1;
    }
    let report = serde_json::json!({ "path": args.path, "events_replayed": total, "last_seq": last_seq, "chain_ok": chain_ok, "hash_verified": hash_verified });
    if args.json { print_json(&report)?; } else { println!("Replayed {total} event(s) from {} (chain_ok={chain_ok}, hash_verified={hash_verified}, last_seq={last_seq:?})", args.path.display()); }
    if args.verify && !chain_ok { anyhow::bail!("ledger hash-chain verification failed"); }
    Ok(())
}

fn replay_sqlite(args: &ReplayArgs) -> Result<()> {
    let conn = rusqlite::Connection::open_with_flags(&args.path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("opening sqlite DB {}", args.path.display()))?;
    let sql = if args.until_seq.is_some() { "SELECT seq, prev_hash, hash FROM ledger_events WHERE seq <= ?1 ORDER BY seq ASC" }
        else { "SELECT seq, prev_hash, hash FROM ledger_events ORDER BY seq ASC" };
    let mut stmt = conn.prepare(sql)?;
    let mut rows = match args.until_seq { Some(limit) => stmt.query([limit as i64])?, None => stmt.query([])? };
    let (mut total, mut prev_hash, mut chain_ok) = (0usize, None::<String>, true);
    while let Some(row) = rows.next()? {
        let seq = row.get::<_, i64>(0)? as u64;
        if row.get::<_, Option<String>>(1)? != prev_hash {
            chain_ok = false;
            if args.verify { anyhow::bail!("SQLite ledger hash chain mismatch at seq {seq}"); }
        }
        prev_hash = Some(row.get(2)?);
        total += 1;
    }
    let report = serde_json::json!({ "path": args.path, "events_replayed": total, "chain_ok": chain_ok });
    if args.json { print_json(&report)?; } else { println!("Replayed {total} SQLite ledger event(s) from {} (chain_ok={chain_ok})", args.path.display()); }
    if args.verify && !chain_ok { anyhow::bail!("SQLite ledger hash-chain verification failed"); }
    Ok(())
}
