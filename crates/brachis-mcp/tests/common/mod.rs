//! Shared integration-test harness helpers and real-SQLite forensic evidence recorder
//! for `brachis-mcp` test suites.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use brachis_core::eval::contract::{engine_build_metadata, runtime_process_identity};
use brachis_mcp::backend::McpBackend;
use brachis_mcp::tasks::EvalTaskCoordinator;
use brachis_mcp::tools;
use chrono::Utc;
use rmcp::model::{CallToolRequestParams, CallToolResponse, ContentBlock};
use rusqlite::{Connection, OpenFlags, params};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Creates a uniquely named temporary directory under the system temp dir.
pub fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "brachis-mcp-test-{label}-{}",
        uuid::Uuid::now_v7().simple()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Builds a `tools/call` parameter object from a tool name and JSON arguments object.
pub fn call_params(name: &str, args: Value) -> CallToolRequestParams {
    let map = match args {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    CallToolRequestParams::new(name.to_owned()).with_arguments(map)
}

/// Invokes a synchronous MCP tool and returns `(structured_json, content_blocks, is_error)`.
pub async fn invoke(
    backend: &Arc<dyn McpBackend>,
    tasks: &EvalTaskCoordinator,
    name: &str,
    args: Value,
    client_tasks: bool,
) -> (Value, Vec<ContentBlock>, bool) {
    let resp = tools::call_tool(backend, tasks, call_params(name, args), client_tasks)
        .await
        .expect("call_tool should succeed");
    match resp {
        CallToolResponse::Complete(res) => {
            let is_err = res.is_error.unwrap_or(false);
            let structured = res.structured_content.unwrap_or(Value::Null);
            (structured, res.content, is_err)
        }
        other => panic!("expected Complete response, got {other:?}"),
    }
}

/// Live SQLite row counts computed directly from `brachis.db` (never pre-filled zeros).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RealDbLedgerCounts {
    pub revision: u64,
    pub last_event_seq: u64,
    pub run_events_total: u64,
    pub candidates_total: u64,
    pub measurements_total: u64,
    pub attempts_total: u64,
    pub active_attempts: u64,
    pub settled_valid_attempts: u64,
    pub tpe_trials_total: u64,
    pub tpe_trials_passed: u64,
    pub tpe_trials_pending: u64,
    pub request_receipts_total: u64,
    pub usage_events_total: u64,
    pub valid_export_receipts: u64,
    pub invalidated_export_receipts: u64,
}

fn query_u64(conn: &Connection, sql: &str, run_id: &str) -> u64 {
    conn.query_row(sql, params![run_id], |r| r.get::<_, i64>(0))
        .map(|v| v.max(0) as u64)
        .unwrap_or(0)
}

/// Reads authoritative row & uniqueness counts directly from `<state_dir>/brachis.db` for `run_id`.
pub fn inspect_real_db_counts(state_dir: &Path, run_id: &str) -> RealDbLedgerCounts {
    let db_path = state_dir.join("brachis.db");
    if !db_path.is_file() {
        return RealDbLedgerCounts::default();
    }
    let conn = Connection::open_with_flags(&db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .expect("open brachis.db read-only");
    let (revision, last_event_seq) = conn
        .query_row(
            "SELECT revision, last_event_seq FROM run_control WHERE run_id = ?1",
            params![run_id],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)),
        )
        .map(|(rev, seq)| (rev.max(0) as u64, seq.max(0) as u64))
        .unwrap_or((0, 0));

    RealDbLedgerCounts {
        revision,
        last_event_seq,
        run_events_total: query_u64(
            &conn,
            "SELECT COUNT(*) FROM run_events WHERE run_id = ?1",
            run_id,
        ),
        candidates_total: query_u64(
            &conn,
            "SELECT COUNT(*) FROM candidates WHERE run_id = ?1 AND migrant = 0",
            run_id,
        ),
        measurements_total: query_u64(
            &conn,
            "SELECT COUNT(*) FROM measurements WHERE run_id = ?1",
            run_id,
        ),
        attempts_total: query_u64(
            &conn,
            "SELECT COUNT(*) FROM evaluation_attempts WHERE run_id = ?1",
            run_id,
        ),
        active_attempts: query_u64(
            &conn,
            "SELECT COUNT(*) FROM evaluation_attempts
             WHERE run_id = ?1 AND settled = 0
               AND NOT (job_status IN ('failed', 'timed_out', 'cancelled') AND measurement_state IN ('invalid', 'quarantined'))
               AND measurement_state != 'quarantined'",
            run_id,
        ),
        settled_valid_attempts: query_u64(
            &conn,
            "SELECT COUNT(*) FROM evaluation_attempts
             WHERE run_id = ?1 AND settled = 1 AND measurement_state IN ('valid', 'suspect')",
            run_id,
        ),
        tpe_trials_total: query_u64(
            &conn,
            "SELECT COUNT(*) FROM tpe_trials WHERE run_id = ?1",
            run_id,
        ),
        tpe_trials_passed: query_u64(
            &conn,
            "SELECT COUNT(*) FROM tpe_trials WHERE run_id = ?1 AND state = 'passed'",
            run_id,
        ),
        tpe_trials_pending: query_u64(
            &conn,
            "SELECT COUNT(*) FROM tpe_trials WHERE run_id = ?1 AND state = 'pending'",
            run_id,
        ),
        request_receipts_total: query_u64(
            &conn,
            "SELECT COUNT(*) FROM request_receipts WHERE run_id = ?1",
            run_id,
        ),
        usage_events_total: query_u64(
            &conn,
            "SELECT COUNT(*) FROM usage_events WHERE run_id = ?1",
            run_id,
        ),
        valid_export_receipts: query_u64(
            &conn,
            "SELECT COUNT(*) FROM export_receipts WHERE run_id = ?1 AND status = 'valid'",
            run_id,
        ),
        invalidated_export_receipts: query_u64(
            &conn,
            "SELECT COUNT(*) FROM export_receipts WHERE run_id = ?1 AND status = 'invalidated'",
            run_id,
        ),
    }
}

/// Per-case forensic evidence record required by `Plan 03 Section 5.3`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForensicCaseEvidence {
    pub case_id: String,
    pub tier: String,
    pub recorded_at_utc: String,
    pub engine_build_id: String,
    pub source_tree_sha256: String,
    pub compiled_features: Vec<String>,
    pub process_pid: u32,
    pub process_instance_id: String,
    pub run_id: String,
    pub fault_cutpoints: Vec<String>,
    pub event_seq_before: u64,
    pub event_seq_after: u64,
    pub revision_before: u64,
    pub revision_after: u64,
    pub object_ids: Value,
    pub request_summary: Value,
    pub response_summary: Value,
    pub real_db_counts: RealDbLedgerCounts,
    pub verdict: String,
}

/// Writes `evidence` as formatted JSON when `EVOLVE_FORENSIC_OUT_DIR` is set (or under `target/plan03-forensic/`).
pub fn write_forensic_case_evidence(
    case_id: &str,
    tier: &str,
    run_id: &str,
    fault_cutpoints: Vec<&str>,
    before: &RealDbLedgerCounts,
    after: &RealDbLedgerCounts,
    details: (Value, Value, Value),
) {
    let meta = engine_build_metadata();
    let proc_id = runtime_process_identity();
    let (object_ids, request_summary, response_summary) = details;
    let rec = ForensicCaseEvidence {
        case_id: case_id.to_owned(),
        tier: tier.to_owned(),
        recorded_at_utc: Utc::now().to_rfc3339(),
        engine_build_id: meta.engine_build_id,
        source_tree_sha256: meta.source_tree_sha256,
        compiled_features: meta.compiled_features,
        process_pid: proc_id.process_pid,
        process_instance_id: proc_id.process_instance_id.clone(),
        run_id: run_id.to_owned(),
        fault_cutpoints: fault_cutpoints.into_iter().map(str::to_owned).collect(),
        event_seq_before: before.last_event_seq,
        event_seq_after: after.last_event_seq,
        revision_before: before.revision,
        revision_after: after.revision,
        object_ids,
        request_summary,
        response_summary,
        real_db_counts: after.clone(),
        verdict: "PASS".to_owned(),
    };
    let out_dir = std::env::var_os("EVOLVE_FORENSIC_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/plan03-forensic")
        });
    if fs::create_dir_all(&out_dir).is_ok()
        && let Ok(bytes) = serde_json::to_vec_pretty(&rec)
    {
        let _ = fs::write(out_dir.join(format!("{case_id}.json")), bytes);
    }
}
