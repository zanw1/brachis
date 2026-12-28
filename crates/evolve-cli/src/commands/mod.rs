//! Subcommand modules and shared helpers owned by `evolve-cli`.

pub mod bench; pub mod init; pub mod init_skills; pub mod inspect; pub mod migrate;
pub mod replay; pub mod run; pub mod status; pub mod tune; pub mod ui;

use std::path::Path;
use anyhow::{Context, Result};
use clap::ValueEnum;
use evolve_core::storage::sqlite::{RunRecord, SqliteStore};
use evolve_core::{RunId, SandboxMode};
use serde::Serialize;
use serde_json::Value;

/// Shared CLI selector for execution sandbox backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SandboxArg { Local, Docker }
impl From<SandboxArg> for SandboxMode {
    fn from(v: SandboxArg) -> Self { match v { SandboxArg::Local => Self::Local, SandboxArg::Docker => Self::Docker } }
}

/// Opens `<state_dir>/evolve.db` read-only and resolves `run_id` (or the latest run).
pub(crate) fn open_sqlite_run(state_dir: &Path, run_id: Option<&str>) -> Result<(SqliteStore, RunRecord)> {
    let db = state_dir.join("evolve.db");
    let store = SqliteStore::open_read_only(&db).with_context(|| format!("opening {}", db.display()))?;
    let run = match run_id { Some(id) => store.get_run(&RunId::from_slug(id))?, None => store.list_runs(1)?.into_iter().next() }
        .context("no matching run found in SQLite DB")?;
    Ok((store, run))
}

/// Parses the last JSON object line printed to `stdout`.
pub(crate) fn last_json_object(stdout: &str) -> Option<Value> {
    stdout.lines().rev().map(str::trim).filter(|l| l.starts_with('{')).find_map(|l| serde_json::from_str::<Value>(l).ok())
}

/// Extracts a primary scalar score from a JSON object (`combined_score` / `score` / `primary_score`).
pub(crate) fn extract_json_score(v: &Value) -> Option<f64> {
    v.get("combined_score").or_else(|| v.get("score")).or_else(|| v.get("primary_score")).and_then(Value::as_f64)
}

/// Prints a serializable value as pretty JSON to stdout.
pub(crate) fn print_json<T: Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}
