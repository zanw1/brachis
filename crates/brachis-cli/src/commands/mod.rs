//! Subcommand modules and shared helpers owned by `brachis-cli`.

pub mod agent;
pub mod bench;
pub mod init;
pub mod init_skills;
pub mod inspect;
pub mod migrate;
pub mod replay;
pub mod run;
mod shell_eval;
pub mod status;
pub mod tune;
pub mod ui;

use anyhow::{Context, Result};
use brachis_core::storage::sqlite::{RunRecord, SqliteStore};
use brachis_core::{RunId, SandboxMode};
use clap::ValueEnum;
use serde::Serialize;
use serde_json::Value;
use std::path::Path;

/// Shared CLI selector for execution sandbox backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SandboxArg {
    Local,
    #[value(alias = "trusted_host", alias = "host_unsandboxed")]
    TrustedHost,
    Docker,
}
impl From<SandboxArg> for SandboxMode {
    fn from(v: SandboxArg) -> Self {
        match v {
            SandboxArg::Local => Self::Local,
            SandboxArg::TrustedHost => Self::TrustedHost,
            SandboxArg::Docker => Self::Docker,
        }
    }
}

/// Discovers candidate SQLite DB files under `<state_dir>/{brachis,evolve}.db` and `<state_dir>/runs/*/{brachis,evolve}.db`.
pub(crate) fn discover_sqlite_dbs(state_dir: &Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    for db_name in ["brachis.db", "evolve.db"] {
        let shared = state_dir.join(db_name);
        if shared.is_file() {
            found.push(shared);
        }
    }
    let mut per_run = Vec::new();
    if let Ok(entries) = std::fs::read_dir(state_dir.join("runs")) {
        for entry in entries.flatten() {
            for db_name in ["brachis.db", "evolve.db"] {
                let candidate = entry.path().join(db_name);
                if candidate.is_file() {
                    per_run.push(candidate);
                }
            }
        }
    }
    per_run.sort();
    found.extend(per_run);
    found
}

/// Opens `<state_dir>/brachis.db` (or scans `<state_dir>/runs/*/brachis.db`) read-only
/// and resolves `run_id` (or the most recently updated run across discovered DBs).
pub(crate) fn open_sqlite_run(
    state_dir: &Path,
    run_id: Option<&str>,
) -> Result<(SqliteStore, RunRecord)> {
    let dbs = discover_sqlite_dbs(state_dir);
    if dbs.is_empty() {
        return open_sqlite_run_at(&state_dir.join("brachis.db"), run_id);
    }
    if let Some(id) = run_id {
        let target = RunId::from_slug(id);
        let mut last_err = None;
        for db in &dbs {
            match SqliteStore::open_read_only(db) {
                Ok(store) => {
                    if let Ok(Some(run)) = store.get_run(&target) {
                        return Ok((store, run));
                    }
                }
                Err(err) => {
                    last_err = Some(err);
                }
            }
        }
        if let Some(err) = last_err {
            return Err(err).with_context(|| {
                format!("searching for run '{id}' under {}", state_dir.display())
            });
        }
        anyhow::bail!("no matching run '{id}' found under {}", state_dir.display());
    }
    let mut best: Option<(SqliteStore, RunRecord)> = None;
    let mut last_err = None;
    for db in &dbs {
        match open_sqlite_run_at(db, None) {
            Ok((store, run)) => {
                let replace = best
                    .as_ref()
                    .is_none_or(|(_, prev)| run.updated_at >= prev.updated_at);
                if replace {
                    best = Some((store, run));
                }
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }
    if let Some(pair) = best {
        return Ok(pair);
    }
    Err(last_err
        .unwrap_or_else(|| anyhow::anyhow!("no matching run found under {}", state_dir.display())))
}

/// Opens an explicit SQLite DB path read-only and resolves `run_id` (or the latest run).
pub(crate) fn open_sqlite_run_at(
    db: &Path,
    run_id: Option<&str>,
) -> Result<(SqliteStore, RunRecord)> {
    let store =
        SqliteStore::open_read_only(db).with_context(|| format!("opening {}", db.display()))?;
    let run = match run_id {
        Some(id) => store.get_run(&RunId::from_slug(id))?,
        None => store.list_runs(1)?.into_iter().next(),
    }
    .context("no matching run found in SQLite DB")?;
    Ok((store, run))
}

/// Returns `true` when `bytes[idx]` (`b'"'`) is NOT escaped by an odd run of preceding backslashes.
fn is_unescaped_quote(bytes: &[u8], idx: usize) -> bool {
    let mut backslashes = 0usize;
    let mut pos = idx;
    while pos > 0 && bytes[pos - 1] == b'\\' {
        backslashes += 1;
        pos -= 1;
    }
    backslashes.is_multiple_of(2)
}

/// Scans backward from a closing `}` at `end` to find its matching `{`, respecting JSON strings.
fn find_matching_open_brace(bytes: &[u8], end: usize, step_budget: &mut usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut i = end;
    loop {
        if *step_budget == 0 {
            return None;
        }
        *step_budget -= 1;
        let b = bytes[i];
        if b == b'"' && is_unescaped_quote(bytes, i) {
            in_string = !in_string;
        } else if !in_string {
            match b {
                b'}' => depth += 1,
                b'{' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        if i == 0 {
            return None;
        }
        i -= 1;
    }
}

/// Parses the last top-level JSON object printed to `stdout`, supporting both
/// single-line JSONL and multi-line pretty-printed JSON objects without quadratic blowup.
pub(crate) fn last_json_object(stdout: &str) -> Option<Value> {
    let trimmed = stdout.trim();
    if trimmed.starts_with('{')
        && trimmed.ends_with('}')
        && let Ok(val) = serde_json::from_str::<Value>(trimmed)
        && val.is_object()
    {
        return Some(val);
    }
    let bytes = stdout.as_bytes();
    if !bytes.contains(&b'{') || !bytes.contains(&b'}') {
        return None;
    }
    let mut step_budget = bytes.len().saturating_mul(4).max(1_048_576);
    let mut search_end = bytes.len();
    while let Some(end) = stdout[..search_end].rfind('}') {
        if step_budget == 0 {
            break;
        }
        if let Some(start) = find_matching_open_brace(bytes, end, &mut step_budget) {
            let next_non_ws = bytes[start + 1..]
                .iter()
                .copied()
                .find(|b| !b.is_ascii_whitespace());
            if matches!(next_non_ws, Some(b'"' | b'}'))
                && let Ok(val) = serde_json::from_str::<Value>(&stdout[start..=end])
                && val.is_object()
            {
                return Some(val);
            }
        }
        search_end = end;
    }
    // Linear reverse-line fallback for JSONL output if backward scan budget was exhausted by noise.
    for line in trimmed.lines().rev() {
        let l = line.trim();
        if l.starts_with('{')
            && l.ends_with('}')
            && let Ok(val) = serde_json::from_str::<Value>(l)
            && val.is_object()
        {
            return Some(val);
        }
    }
    None
}

/// Extracts a primary scalar score from a JSON object (`combined_score` / `score` / `primary_score`).
pub(crate) fn extract_json_score(v: &Value) -> Option<f64> {
    v.get("combined_score")
        .or_else(|| v.get("score"))
        .or_else(|| v.get("primary_score"))
        .and_then(Value::as_f64)
}

/// Prints a serializable value as pretty JSON to stdout.
pub(crate) fn print_json<T: Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_json_object_parses_multiline_pretty_nested_jsonl_and_mixed_logs() {
        // 1. Multi-line pretty JSON with nested object must return the OUTER root object, not inner `stats`.
        let pretty = "{\n  \"status\": \"passed\",\n  \"entry\": \"solve.py\",\n  \"stats\": {\n    \"mean\": 12.5,\n    \"count\": 5\n  },\n  \"combined_score\": -0.42\n}\n";
        let parsed = last_json_object(pretty).expect("parse pretty");
        assert_eq!(extract_json_score(&parsed), Some(-0.42));
        assert_eq!(parsed["status"], "passed");
        assert!(parsed.get("stats").is_some());

        // 2. Single-line JSONL returns the last object.
        let jsonl = "{\"combined_score\": 1.0}\n{\"combined_score\": 2.5}\n";
        assert_eq!(
            extract_json_score(&last_json_object(jsonl).expect("jsonl")),
            Some(2.5)
        );

        // 3. Mixed log lines with stray braces before a trailing multi-line JSON object.
        let mixed = "warming up { not valid json }\nstep {x: 1}\n{\n  \"nested\": {\"k\": 1},\n  \"combined_score\": 7.75\n}\ntrailing note\n";
        let m = last_json_object(mixed).expect("mixed");
        assert_eq!(extract_json_score(&m), Some(7.75));
        assert_eq!(m["nested"]["k"], 1);

        // 4. Multiple multi-line pretty objects returns the LAST outer object.
        let multi = "{\n  \"combined_score\": 1.0\n}\nlog line\n{\n  \"combined_score\": 9.0,\n  \"inner\": {\"x\": 2}\n}\n";
        let m2 = last_json_object(multi).expect("multi");
        assert_eq!(extract_json_score(&m2), Some(9.0));

        // 5. Empty or non-JSON returns None.
        assert!(last_json_object("").is_none());
        assert!(last_json_object("plain text { not json }").is_none());

        // 6. Pathological cases: unclosed `{ "key":`, unmatched `"` in prior log,
        //    escaped quotes (`\"`), escaped trailing backslash (`\\`), braces inside strings,
        //    and trailing stray `}`.
        let patho = "WARN: missing \"quote and unclosed { \"partial\":\n{\n  \"msg\": \"a } b \\\" } \\\\\",\n  \"nested\": {\"k\": 3},\n  \"combined_score\": 12.5\n}\nINFO: stray } after json\n";
        let p = last_json_object(patho).expect("pathological parse");
        assert_eq!(extract_json_score(&p), Some(12.5));
        assert_eq!(p["nested"]["k"], 3);
        assert_eq!(p["msg"], "a } b \" } \\");

        // 7. Multi-megabyte noisy log prefix with hundreds of unclosed `{ "k":` completes quickly.
        let mut big = String::with_capacity(2_200_000);
        for _ in 0..500 {
            big.push_str("LOG { \"unclosed\": \"");
            big.push_str(&"x".repeat(4000));
            big.push('\n');
        }
        big.push_str("{\n  \"status\": \"passed\",\n  \"combined_score\": 42.0\n}\n");
        let t0 = std::time::Instant::now();
        let big_parsed = last_json_object(&big).expect("parse 2MB noisy stdout");
        assert_eq!(extract_json_score(&big_parsed), Some(42.0));
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(1),
            "last_json_object took too long on 2MB noisy stdout: {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn open_sqlite_run_scans_per_run_directories_when_shared_db_absent() {
        let dir = std::env::temp_dir().join(format!(
            "brachis-cli-discover-{}",
            uuid::Uuid::now_v7().simple()
        ));
        let run_dir = dir.join("runs").join("alpha");
        std::fs::create_dir_all(&run_dir).unwrap();
        let db = run_dir.join("brachis.db");
        let store = SqliteStore::open(&db).expect("create db");
        let rid = RunId::from_slug("alpha");
        let cfg = brachis_core::EvolutionConfig::default();
        let now = chrono::Utc::now();
        store
            .upsert_run(&brachis_core::storage::sqlite::RunRecord {
                id: rid.clone(),
                name: Some(rid.as_str().to_owned()),
                preset: "adaptive".to_owned(),
                status: "running".to_owned(),
                config: cfg,
                workspace_dir: ".".to_owned(),
                baseline_score: None,
                best_score: None,
                best_candidate_id: None,
                iteration: 0,
                max_iterations: 10,
                total_evaluations: 0,
                accepted_count: 0,
                rejected_count: 0,
                stagnation_steps: 0,
                total_cost_usd: 0.0,
                git_accepted_oid: None,
                created_at: now,
                updated_at: now,
            })
            .expect("create run");
        drop(store);

        let (_s1, r1) = open_sqlite_run(&dir, Some("alpha")).expect("find by id");
        assert_eq!(r1.id.as_str(), "alpha");
        let (_s2, r2) = open_sqlite_run(&dir, None).expect("find latest");
        assert_eq!(r2.id.as_str(), "alpha");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
