//! SQLite persistence helpers for the 3 synthesis tables (`portfolio_specialists`,
//! `counterexample_archive`, `verified_primitives`) storing JSON payloads keyed by
//! `(run_id, item_id)`.

use chrono::{DateTime, Utc};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::model::RunId;

/// Schema DDL for the 3 synthesis tables keyed by `(run_id, item_id)`.
pub(crate) const SYNTHESIS_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS portfolio_specialists (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    item_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id)
);
CREATE TABLE IF NOT EXISTS counterexample_archive (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    item_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id)
);
CREATE TABLE IF NOT EXISTS verified_primitives (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    item_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id)
);
CREATE INDEX IF NOT EXISTS idx_portfolio_specialists_run_updated ON portfolio_specialists(run_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_counterexample_archive_run_updated ON counterexample_archive(run_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_verified_primitives_run_updated ON verified_primitives(run_id, updated_at DESC);
"#;

/// Persisted JSON item row returned from any of the 3 synthesis tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesisItemRow {
    pub run_id: RunId,
    pub item_id: String,
    pub payload: serde_json::Value,
    pub updated_at: DateTime<Utc>,
}

/// Ensures the 3 synthesis tables exist on a writable SQLite connection.
pub(crate) fn ensure_synthesis_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(SYNTHESIS_SCHEMA_SQL)?;
    Ok(())
}

pub(crate) fn save_synthesis_item(
    conn: &Connection,
    table: &str,
    run_id: &RunId,
    item_id: &str,
    payload: &serde_json::Value,
) -> Result<()> {
    let sql = format!(
        "INSERT INTO {table} (run_id, item_id, payload_json, updated_at) VALUES (?1, ?2, ?3, ?4) \
         ON CONFLICT(run_id, item_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at"
    );
    conn.prepare_cached(&sql)?.execute(params![
        run_id.as_str(),
        item_id,
        serde_json::to_string(payload)?,
        Utc::now().to_rfc3339(),
    ])?;
    Ok(())
}

/// Replaces all persisted rows for `run_id` in `table` with `items` inside the caller's transaction,
/// ensuring evicted portfolio members, counterexamples, or primitives never leak in SQLite.
pub(crate) fn sync_synthesis_table(
    conn: &Connection,
    table: &str,
    run_id: &RunId,
    items: &[(String, serde_json::Value)],
) -> Result<()> {
    let delete_sql = format!("DELETE FROM {table} WHERE run_id = ?1");
    conn.prepare_cached(&delete_sql)?
        .execute(params![run_id.as_str()])?;
    for (item_id, payload) in items {
        save_synthesis_item(conn, table, run_id, item_id, payload)?;
    }
    Ok(())
}

pub(crate) fn load_synthesis_items(
    conn: &Connection,
    table: &str,
    run_id: &RunId,
) -> Result<Vec<SynthesisItemRow>> {
    let exists: Option<String> = conn
        .prepare_cached("SELECT name FROM sqlite_master WHERE type='table' AND name = ?1")?
        .query_row(params![table], |r| r.get(0))
        .ok();
    if exists.is_none() {
        return Ok(Vec::new());
    }
    let sql = format!(
        "SELECT run_id, item_id, payload_json, updated_at FROM {table} WHERE run_id = ?1 ORDER BY updated_at ASC, item_id ASC"
    );
    let mut stmt = conn.prepare_cached(&sql)?;
    let rows = stmt
        .query_map(params![run_id.as_str()], |r| {
            let payload_str: String = r.get(2)?;
            let updated_str: String = r.get(3)?;
            let payload = serde_json::from_str(&payload_str).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    2,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?;
            let updated_at = DateTime::parse_from_rfc3339(&updated_str)
                .map(|d| d.with_timezone(&Utc))
                .map_err(|e| {
                    rusqlite::Error::FromSqlConversionFailure(
                        3,
                        rusqlite::types::Type::Text,
                        Box::new(e),
                    )
                })?;
            Ok(SynthesisItemRow {
                run_id: RunId(r.get(0)?),
                item_id: r.get(1)?,
                payload,
                updated_at,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}
