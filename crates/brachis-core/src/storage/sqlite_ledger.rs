//! Transactional SQLite protocol tables for `contract_version = 1`:
//! `run_control`, `run_events`, `request_receipts`, `evaluation_attempts`,
//! `measurement_reviews`, `run_snapshots`, `outbox`, and `usage_events`.

use chrono::{DateTime, Duration, Utc};
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};
use crate::eval::manifest::{CONTRACT_VERSION, sha256_hex};
use crate::model::{CandidateId, EvalTier, RunId};

/// Schema DDL for transactional recovery, receipt deduplication, attempt tracking,
/// invalidation audit history, snapshots, outbox, and external usage accounting.
pub(crate) const LEDGER_PROTOCOL_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS run_control (
    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    contract_version INTEGER NOT NULL DEFAULT 1,
    revision INTEGER NOT NULL DEFAULT 0,
    lifecycle_state TEXT NOT NULL DEFAULT 'running',
    lease_owner TEXT,
    lease_epoch INTEGER NOT NULL DEFAULT 1,
    lease_expires_at TEXT,
    pause_reason TEXT,
    last_event_seq INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS run_events (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    event_seq INTEGER NOT NULL,
    revision INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    object_id TEXT,
    request_id TEXT,
    payload_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    reason TEXT,
    operator TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, event_seq)
);
CREATE TABLE IF NOT EXISTS request_receipts (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    request_id TEXT NOT NULL,
    caller_id TEXT,
    request_hash TEXT NOT NULL,
    response_json TEXT NOT NULL,
    committed_revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, request_id)
);
CREATE TABLE IF NOT EXISTS evaluation_attempts (
    attempt_id TEXT PRIMARY KEY,
    evaluation_id TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    ticket_id TEXT,
    candidate_id TEXT NOT NULL,
    baseline_id TEXT,
    trial_id INTEGER,
    source_hash TEXT NOT NULL,
    build_hash TEXT,
    expected_execution_hash TEXT NOT NULL,
    actual_execution_hash TEXT,
    manifest_verified INTEGER NOT NULL DEFAULT 0,
    is_retest INTEGER NOT NULL DEFAULT 0,
    protocol_hash TEXT NOT NULL,
    job_id TEXT,
    lease_epoch INTEGER NOT NULL DEFAULT 1,
    requested_tier TEXT NOT NULL DEFAULT 'full',
    stage_reached INTEGER,
    effective_tier TEXT,
    stop_reason TEXT,
    job_status TEXT NOT NULL DEFAULT 'queued',
    measurement_state TEXT NOT NULL DEFAULT 'pending',
    settled INTEGER NOT NULL DEFAULT 0,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS measurement_reviews (
    review_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    measurement_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    old_state TEXT NOT NULL,
    new_state TEXT NOT NULL,
    reason TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    replacement_measurement_id TEXT,
    reviewer TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS run_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    applied_event_seq INTEGER NOT NULL,
    revision INTEGER NOT NULL,
    engine_build_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    protocol_hash TEXT NOT NULL,
    rng_seed INTEGER NOT NULL,
    derived_state_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outbox (
    outbox_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    request_id TEXT,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS usage_events (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    usage_id TEXT NOT NULL,
    source TEXT NOT NULL,
    candidate_id TEXT,
    attempt_id TEXT,
    model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    total_tokens INTEGER,
    actual_cost_usd REAL,
    list_cost_usd REAL,
    cost_basis TEXT NOT NULL,
    missing_reason TEXT,
    execution_ms INTEGER,
    credibility TEXT NOT NULL DEFAULT 'reported',
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, usage_id)
);
CREATE INDEX IF NOT EXISTS idx_run_events_run_seq ON run_events(run_id, event_seq ASC);
CREATE INDEX IF NOT EXISTS idx_eval_attempts_run_eval ON evaluation_attempts(run_id, evaluation_id);
CREATE INDEX IF NOT EXISTS idx_eval_attempts_run_job ON evaluation_attempts(run_id, job_id);
CREATE INDEX IF NOT EXISTS idx_eval_attempts_run_exec_hash ON evaluation_attempts(run_id, actual_execution_hash, protocol_hash);
CREATE INDEX IF NOT EXISTS idx_measurement_reviews_run_cand ON measurement_reviews(run_id, candidate_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_run_snapshots_run_seq ON run_snapshots(run_id, applied_event_seq DESC);
CREATE INDEX IF NOT EXISTS idx_outbox_run_status ON outbox(run_id, status, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_usage_events_run_time ON usage_events(run_id, created_at ASC);
"#;

/// Run lifecycle state dimension (`Section 4.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RunLifecycleState {
    Created,
    #[default]
    Running,
    Draining,
    Completed,
    Paused,
    Reconciling,
    Failed,
    Cancelled,
}

impl RunLifecycleState {
    /// Canonical snake_case representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Running => "running",
            Self::Draining => "draining",
            Self::Completed => "completed",
            Self::Paused => "paused",
            Self::Reconciling => "reconciling",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    /// Parses a persisted snake_case lifecycle string.
    #[must_use]
    pub fn from_db(raw: &str) -> Self {
        match raw {
            "created" => Self::Created,
            "draining" => Self::Draining,
            "completed" => Self::Completed,
            "paused" => Self::Paused,
            "reconciling" => Self::Reconciling,
            "failed" => Self::Failed,
            "cancelled" => Self::Cancelled,
            _ => Self::Running,
        }
    }
}

/// Ticket lifecycle state dimension (`Section 4.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TicketLifecycleState {
    #[default]
    Issued,
    Claimed,
    Evaluated,
    Closed,
    Released,
    Expired,
}

/// Measurement trustworthiness lifecycle state dimension (`Section 4.2`, `Plan 03 Section 3.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MeasurementLifecycleState {
    #[default]
    Pending,
    EvidencePending,
    Valid,
    Invalid,
    Quarantined,
    Suspect,
    Invalidated,
}

impl MeasurementLifecycleState {
    /// Canonical snake_case representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::EvidencePending => "evidence_pending",
            Self::Valid => "valid",
            Self::Invalid => "invalid",
            Self::Quarantined => "quarantined",
            Self::Suspect => "suspect",
            Self::Invalidated => "invalidated",
        }
    }

    /// Parses a persisted state string.
    #[must_use]
    pub fn from_db(raw: &str) -> Self {
        match raw {
            "evidence_pending" => Self::EvidencePending,
            "valid" => Self::Valid,
            "invalid" => Self::Invalid,
            "quarantined" => Self::Quarantined,
            "suspect" => Self::Suspect,
            "invalidated" => Self::Invalidated,
            _ => Self::Pending,
        }
    }
}

/// Functional purpose assigned to a candidate strictly from valid measurements (`Section 4.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CandidatePurpose {
    #[default]
    ResearchPrototype,
    SteppingStone,
    DistributionSpecialist,
    CandidateChampion,
    ConfirmedChampion,
}

/// External execution job lifecycle state (`Section 4.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExternalJobState {
    #[default]
    Queued,
    Running,
    Succeeded,
    Failed,
    TimedOut,
    Cancelled,
    Unknown,
}

impl ExternalJobState {
    /// Canonical snake_case representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::TimedOut => "timed_out",
            Self::Cancelled => "cancelled",
            Self::Unknown => "unknown",
        }
    }

    /// Parses a persisted job status string.
    #[must_use]
    pub fn from_db(raw: &str) -> Self {
        match raw {
            "running" => Self::Running,
            "succeeded" => Self::Succeeded,
            "failed" => Self::Failed,
            "timed_out" => Self::TimedOut,
            "cancelled" => Self::Cancelled,
            "unknown" => Self::Unknown,
            _ => Self::Queued,
        }
    }

    /// Returns `true` when the job has reached a confirmed terminal exit state.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::TimedOut | Self::Cancelled
        )
    }
}

/// Cost accounting basis distinguishing verified `$0.00` from missing/unknown external pricing (`E13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CostBasis {
    Actual,
    Estimated,
    Zero,
    #[default]
    Unknown,
}

impl CostBasis {
    /// Canonical snake_case representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Actual => "actual",
            Self::Estimated => "estimated",
            Self::Zero => "zero",
            Self::Unknown => "unknown",
        }
    }

    /// Parses a persisted cost basis string.
    #[must_use]
    pub fn from_db(raw: &str) -> Self {
        match raw {
            "actual" => Self::Actual,
            "estimated" => Self::Estimated,
            "zero" => Self::Zero,
            _ => Self::Unknown,
        }
    }
}

/// Persisted run control header tracking revision, lifecycle state, and exclusive write lease.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunControlRow {
    pub run_id: RunId,
    pub contract_version: u32,
    pub revision: u64,
    pub lifecycle_state: RunLifecycleState,
    pub lease_owner: Option<String>,
    pub lease_epoch: u64,
    pub lease_expires_at: Option<DateTime<Utc>>,
    pub pause_reason: Option<String>,
    pub last_event_seq: u64,
    pub updated_at: DateTime<Utc>,
}

/// Result of claiming or renewing a run write lease (`E07`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseClaimOutcome {
    pub granted: bool,
    pub active_owner: Option<String>,
    pub lease_epoch: u64,
    pub revision: u64,
    pub expires_at: Option<DateTime<Utc>>,
}

/// Append-only ordered run event row (`run_events`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunEventRow {
    pub run_id: RunId,
    pub event_seq: u64,
    pub revision: u64,
    pub event_type: String,
    pub object_id: Option<String>,
    pub request_id: Option<String>,
    pub payload_hash: String,
    pub payload: serde_json::Value,
    pub reason: Option<String>,
    pub operator: Option<String>,
    pub created_at: DateTime<Utc>,
}

/// Input parameters for appending a [`RunEventRow`].
#[derive(Debug, Clone)]
pub struct NewRunEvent<'a> {
    pub run_id: &'a RunId,
    pub event_type: &'a str,
    pub object_id: Option<&'a str>,
    pub request_id: Option<&'a str>,
    pub payload: &'a serde_json::Value,
    pub reason: Option<&'a str>,
    pub operator: Option<&'a str>,
}

/// Idempotent write receipt stored in `request_receipts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestReceiptRow {
    pub run_id: RunId,
    pub request_id: String,
    pub caller_id: Option<String>,
    pub request_hash: String,
    pub response: serde_json::Value,
    pub committed_revision: u64,
    pub created_at: DateTime<Utc>,
}

/// Persisted evaluation attempt record linking logical evaluation, candidate manifests, job, and tier reached.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationAttemptRow {
    pub attempt_id: String,
    pub evaluation_id: String,
    pub run_id: RunId,
    pub ticket_id: Option<String>,
    pub candidate_id: CandidateId,
    pub baseline_id: Option<CandidateId>,
    pub trial_id: Option<u64>,
    pub source_hash: String,
    pub build_hash: Option<String>,
    pub expected_execution_hash: String,
    pub actual_execution_hash: Option<String>,
    pub manifest_verified: bool,
    pub is_retest: bool,
    pub protocol_hash: String,
    pub job_id: Option<String>,
    pub lease_epoch: u64,
    pub requested_tier: EvalTier,
    pub stage_reached: Option<u32>,
    pub effective_tier: Option<EvalTier>,
    pub stop_reason: Option<String>,
    pub job_status: ExternalJobState,
    pub measurement_state: MeasurementLifecycleState,
    pub settled: bool,
    pub evidence: serde_json::Value,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Audit trail row in `measurement_reviews` recording `suspect` / `invalidated` / `valid` transitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasurementReviewRow {
    pub review_id: String,
    pub run_id: RunId,
    pub measurement_id: String,
    pub candidate_id: CandidateId,
    pub old_state: MeasurementLifecycleState,
    pub new_state: MeasurementLifecycleState,
    pub reason: String,
    pub evidence: serde_json::Value,
    pub replacement_measurement_id: Option<String>,
    pub reviewer: String,
    pub created_at: DateTime<Utc>,
}

/// Point-in-time replay checkpoint row in `run_snapshots`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSnapshotRow {
    pub snapshot_id: String,
    pub run_id: RunId,
    pub applied_event_seq: u64,
    pub revision: u64,
    pub engine_build_id: String,
    pub config_hash: String,
    pub protocol_hash: String,
    pub rng_seed: u64,
    pub derived_state: serde_json::Value,
    pub created_at: DateTime<Utc>,
}

/// Transactional notification / dispatch queue entry in `outbox`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutboxRow {
    pub outbox_id: String,
    pub run_id: RunId,
    pub request_id: Option<String>,
    pub kind: String,
    pub payload: serde_json::Value,
    pub status: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Deduplicated external or internal resource consumption record in `usage_events` (`E13`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageEventRow {
    pub run_id: RunId,
    pub usage_id: String,
    pub source: String,
    pub candidate_id: Option<CandidateId>,
    pub attempt_id: Option<String>,
    pub model: Option<String>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub actual_cost_usd: Option<f64>,
    pub list_cost_usd: Option<f64>,
    pub cost_basis: CostBasis,
    pub missing_reason: Option<String>,
    pub execution_ms: Option<u64>,
    pub credibility: String,
    pub created_at: DateTime<Utc>,
}

/// Per-source usage accounting breakdown (`R14`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SourceUsageSummary {
    pub events: usize,
    pub actual_cost_usd: f64,
    pub estimated_cost_usd: f64,
    pub list_cost_usd: f64,
    pub unknown_cost_events: usize,
    pub total_tokens: u64,
    pub execution_ms: u64,
}

/// Aggregated cost & token ledger keeping `unknown` separate from verified `$0.00`
/// and simultaneously tracking `actual`, `estimated`, `list`, and `failed` spend (`E13`, `R14`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct UsageLedgerSummary {
    pub total_events: usize,
    pub actual_cost_usd: f64,
    pub estimated_cost_usd: f64,
    #[serde(default)]
    pub list_cost_usd: f64,
    pub known_total_cost_usd: f64,
    #[serde(default)]
    pub failed_attempt_cost_usd: f64,
    #[serde(default)]
    pub failed_attempt_events: usize,
    pub zero_cost_events: usize,
    pub unknown_cost_events: usize,
    pub total_tokens: u64,
    pub has_unknown_costs: bool,
    #[serde(default)]
    pub by_source: std::collections::BTreeMap<String, SourceUsageSummary>,
}

/// Ensures all `contract_version = 1` + `external_evidence_v1` protocol tables exist on a writable SQLite connection.
pub(crate) fn ensure_ledger_protocol_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(LEDGER_PROTOCOL_SCHEMA_SQL)?;
    crate::storage::sqlite_external::ensure_external_protocol_schema(conn)?;
    Ok(())
}

fn table_present(conn: &Connection, table: &str) -> bool {
    conn.prepare_cached("SELECT name FROM sqlite_master WHERE type='table' AND name = ?1")
        .ok()
        .and_then(|mut s| s.query_row(params![table], |r| r.get::<_, String>(0)).ok())
        .is_some()
}

/// Fetches or initializes the [`RunControlRow`] for `run_id`.
pub fn ensure_run_control(conn: &Connection, run_id: &RunId) -> Result<RunControlRow> {
    if let Some(existing) = get_run_control(conn, run_id)? {
        return Ok(existing);
    }
    let now = Utc::now();
    conn.prepare_cached(
        "INSERT INTO run_control (run_id, contract_version, revision, lifecycle_state, lease_owner, lease_epoch, lease_expires_at, pause_reason, last_event_seq, updated_at)
         VALUES (?1, ?2, 0, 'running', NULL, 1, NULL, NULL, 0, ?3)",
    )?
    .execute(params![run_id.as_str(), CONTRACT_VERSION, now.to_rfc3339()])?;
    Ok(RunControlRow {
        run_id: run_id.clone(),
        contract_version: CONTRACT_VERSION,
        revision: 0,
        lifecycle_state: RunLifecycleState::Running,
        lease_owner: None,
        lease_epoch: 1,
        lease_expires_at: None,
        pause_reason: None,
        last_event_seq: 0,
        updated_at: now,
    })
}

/// Reads [`RunControlRow`] if present (safe on read-only connections and pre-migration DBs).
pub fn get_run_control(conn: &Connection, run_id: &RunId) -> Result<Option<RunControlRow>> {
    if !table_present(conn, "run_control") {
        return Ok(None);
    }
    let row = conn
        .prepare_cached(
            "SELECT run_id, contract_version, revision, lifecycle_state, lease_owner, lease_epoch, lease_expires_at, pause_reason, last_event_seq, updated_at
             FROM run_control WHERE run_id = ?1",
        )?
        .query_row(params![run_id.as_str()], parse_run_control_row)
        .optional()?;
    Ok(row)
}

fn parse_run_control_row(r: &Row<'_>) -> rusqlite::Result<RunControlRow> {
    let exp_opt: Option<String> = r.get(6)?;
    let upd_raw: String = r.get(9)?;
    Ok(RunControlRow {
        run_id: RunId(r.get(0)?),
        contract_version: r.get::<_, i64>(1)?.max(1) as u32,
        revision: r.get::<_, i64>(2)?.max(0) as u64,
        lifecycle_state: RunLifecycleState::from_db(&r.get::<_, String>(3)?),
        lease_owner: r.get(4)?,
        lease_epoch: r.get::<_, i64>(5)?.max(1) as u64,
        lease_expires_at: exp_opt.and_then(|s| {
            DateTime::parse_from_rfc3339(&s)
                .ok()
                .map(|d| d.with_timezone(&Utc))
        }),
        pause_reason: r.get(7)?,
        last_event_seq: r.get::<_, i64>(8)?.max(0) as u64,
        updated_at: DateTime::parse_from_rfc3339(&upd_raw)
            .map(|d| d.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now()),
    })
}

/// Updates the [`RunLifecycleState`] and optional `pause_reason` for `run_id`.
pub fn set_run_lifecycle_state(
    conn: &Connection,
    run_id: &RunId,
    state: RunLifecycleState,
    pause_reason: Option<&str>,
) -> Result<RunControlRow> {
    let mut ctrl = ensure_run_control(conn, run_id)?;
    ctrl.lifecycle_state = state;
    ctrl.pause_reason = pause_reason.map(str::to_owned);
    ctrl.revision += 1;
    ctrl.updated_at = Utc::now();
    conn.prepare_cached(
        "UPDATE run_control SET revision = ?2, lifecycle_state = ?3, pause_reason = ?4, updated_at = ?5 WHERE run_id = ?1",
    )?
    .execute(params![
        run_id.as_str(),
        ctrl.revision as i64,
        ctrl.lifecycle_state.as_str(),
        ctrl.pause_reason,
        ctrl.updated_at.to_rfc3339(),
    ])?;
    let run_status = match state {
        RunLifecycleState::Running => Some("running"),
        RunLifecycleState::Paused | RunLifecycleState::Draining => Some("paused"),
        RunLifecycleState::Completed => Some("completed"),
        RunLifecycleState::Cancelled => Some("cancelled"),
        RunLifecycleState::Failed => Some("failed"),
        RunLifecycleState::Created | RunLifecycleState::Reconciling => None,
    };
    if let Some(status) = run_status {
        conn.prepare_cached(
            "UPDATE runs SET status = CASE WHEN status = 'halted' AND ?2 = 'running' THEN 'halted' ELSE ?2 END, updated_at = ?3 WHERE id = ?1",
        )?
        .execute(params![
            run_id.as_str(),
            status,
            ctrl.updated_at.to_rfc3339(),
        ])?;
    }
    Ok(ctrl)
}

/// Arbitrates an exclusive write lease for `client_id` (`E07`).
///
/// If another live `lease_owner` holds an unexpired lease and `force_takeover` is `false`,
/// returns `granted: false` (read-only observer mode) without incrementing `lease_epoch`.
pub fn claim_write_lease(
    conn: &Connection,
    run_id: &RunId,
    client_id: &str,
    ttl_secs: i64,
    force_takeover: bool,
) -> Result<LeaseClaimOutcome> {
    let ctrl = ensure_run_control(conn, run_id)?;
    let now = Utc::now();
    let lease_active = ctrl.lease_owner.as_deref().is_some_and(|owner| {
        owner != client_id && ctrl.lease_expires_at.is_some_and(|exp| exp > now)
    });

    if lease_active && !force_takeover {
        return Ok(LeaseClaimOutcome {
            granted: false,
            active_owner: ctrl.lease_owner,
            lease_epoch: ctrl.lease_epoch,
            revision: ctrl.revision,
            expires_at: ctrl.lease_expires_at,
        });
    }

    let next_epoch = if (ctrl.lease_owner.as_deref() == Some(client_id) && !force_takeover)
        || (ctrl.lease_owner.is_none() && ctrl.revision == 0)
    {
        ctrl.lease_epoch
    } else {
        ctrl.lease_epoch + 1
    };
    let next_rev = ctrl.revision + 1;
    let expires = now + Duration::seconds(ttl_secs.max(5));
    conn.prepare_cached(
        "UPDATE run_control SET revision = ?2, lease_owner = ?3, lease_epoch = ?4, lease_expires_at = ?5, updated_at = ?6 WHERE run_id = ?1",
    )?
    .execute(params![
        run_id.as_str(),
        next_rev as i64,
        client_id,
        next_epoch as i64,
        expires.to_rfc3339(),
        now.to_rfc3339(),
    ])?;
    Ok(LeaseClaimOutcome {
        granted: true,
        active_owner: Some(client_id.to_owned()),
        lease_epoch: next_epoch,
        revision: next_rev,
        expires_at: Some(expires),
    })
}

/// Checks `request_receipts` BEFORE revision verification (`Section 2`).
///
/// - Exact `(request_id, request_hash)` match -> returns `Ok(Some(receipt))` for idempotent replay.
/// - Same `request_id` with different `request_hash` -> returns `Err(BrachisError::Validation(...))`.
pub fn lookup_or_verify_receipt(
    conn: &Connection,
    run_id: &RunId,
    request_id: &str,
    request_hash: &str,
) -> Result<Option<RequestReceiptRow>> {
    if !table_present(conn, "request_receipts") {
        return Ok(None);
    }
    let existing: Option<(Option<String>, String, String, i64, String)> = conn
        .prepare_cached(
            "SELECT caller_id, request_hash, response_json, committed_revision, created_at
             FROM request_receipts WHERE run_id = ?1 AND request_id = ?2",
        )?
        .query_row(params![run_id.as_str(), request_id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .optional()?;

    let Some((caller_id, stored_hash, resp_str, rev, created_str)) = existing else {
        return Ok(None);
    };
    if stored_hash != request_hash {
        return Err(BrachisError::Validation(format!(
            "REQUEST_CONFLICT: idempotency conflict on request_id '{request_id}': payload hash {request_hash} differs from committed {stored_hash}"
        )));
    }
    let response: serde_json::Value = serde_json::from_str(&resp_str)?;
    let created_at = DateTime::parse_from_rfc3339(&created_str)
        .map(|d| d.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now());
    Ok(Some(RequestReceiptRow {
        run_id: run_id.clone(),
        request_id: request_id.to_owned(),
        caller_id,
        request_hash: stored_hash,
        response,
        committed_revision: rev.max(0) as u64,
        created_at,
    }))
}

/// Validates optional `expected_revision`, bumps `revision` by 1, and returns `(new_revision, active_lease_epoch)`.
pub fn check_and_advance_revision(
    conn: &Connection,
    run_id: &RunId,
    expected_revision: Option<u64>,
) -> Result<(u64, u64)> {
    let ctrl = ensure_run_control(conn, run_id)?;
    if let Some(exp) = expected_revision
        && exp != ctrl.revision
    {
        return Err(BrachisError::InvalidState(format!(
            "revision_conflict: expected_revision={exp}, current_revision={}",
            ctrl.revision
        )));
    }
    let next_rev = ctrl.revision + 1;
    conn.prepare_cached("UPDATE run_control SET revision = ?2, updated_at = ?3 WHERE run_id = ?1")?
        .execute(params![
            run_id.as_str(),
            next_rev as i64,
            Utc::now().to_rfc3339()
        ])?;
    Ok((next_rev, ctrl.lease_epoch))
}

/// Stores a committed [`RequestReceiptRow`] inside the caller's transaction.
pub fn insert_request_receipt(conn: &Connection, row: &RequestReceiptRow) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO request_receipts (run_id, request_id, caller_id, request_hash, response_json, committed_revision, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?
    .execute(params![
        row.run_id.as_str(),
        row.request_id,
        row.caller_id,
        row.request_hash,
        serde_json::to_string(&row.response)?,
        row.committed_revision as i64,
        row.created_at.to_rfc3339(),
    ])?;
    Ok(())
}

/// Appends an ordered event into `run_events`, advancing `run_control.last_event_seq`.
pub fn append_run_event(
    conn: &Connection,
    revision: u64,
    ev: NewRunEvent<'_>,
) -> Result<RunEventRow> {
    let ctrl = ensure_run_control(conn, ev.run_id)?;
    let max_seq: i64 = conn
        .prepare_cached("SELECT COALESCE(MAX(event_seq), 0) FROM run_events WHERE run_id = ?1")?
        .query_row(params![ev.run_id.as_str()], |r| r.get(0))?;
    let next_seq = (max_seq.max(ctrl.last_event_seq as i64) + 1) as u64;
    let payload_str = serde_json::to_string(ev.payload)?;
    let payload_hash = sha256_hex(payload_str.as_bytes());
    let now = Utc::now();
    conn.prepare_cached(
        "INSERT INTO run_events (run_id, event_seq, revision, event_type, object_id, request_id, payload_hash, payload_json, reason, operator, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
    )?
    .execute(params![
        ev.run_id.as_str(),
        next_seq as i64,
        revision as i64,
        ev.event_type,
        ev.object_id,
        ev.request_id,
        payload_hash,
        payload_str,
        ev.reason,
        ev.operator,
        now.to_rfc3339(),
    ])?;
    conn.prepare_cached(
        "UPDATE run_control SET last_event_seq = ?2, revision = MAX(revision, ?3), updated_at = ?4 WHERE run_id = ?1",
    )?
    .execute(params![
        ev.run_id.as_str(),
        next_seq as i64,
        revision as i64,
        now.to_rfc3339(),
    ])?;
    Ok(RunEventRow {
        run_id: ev.run_id.clone(),
        event_seq: next_seq,
        revision,
        event_type: ev.event_type.to_owned(),
        object_id: ev.object_id.map(str::to_owned),
        request_id: ev.request_id.map(str::to_owned),
        payload_hash,
        payload: ev.payload.clone(),
        reason: ev.reason.map(str::to_owned),
        operator: ev.operator.map(str::to_owned),
        created_at: now,
    })
}

/// Lists `run_events` strictly after `after_seq`, ordered ascending up to `limit`.
pub fn list_run_events_since(
    conn: &Connection,
    run_id: &RunId,
    after_seq: u64,
    limit: usize,
) -> Result<Vec<RunEventRow>> {
    if !table_present(conn, "run_events") {
        return Ok(Vec::new());
    }
    let cap = if limit == 0 { 100 } else { limit } as i64;
    let mut stmt = conn.prepare_cached(
        "SELECT run_id, event_seq, revision, event_type, object_id, request_id, payload_hash, payload_json, reason, operator, created_at
         FROM run_events WHERE run_id = ?1 AND event_seq > ?2 ORDER BY event_seq ASC LIMIT ?3",
    )?;
    let rows = stmt
        .query_map(params![run_id.as_str(), after_seq as i64, cap], |r| {
            let p_str: String = r.get(7)?;
            let c_str: String = r.get(10)?;
            Ok(RunEventRow {
                run_id: RunId(r.get(0)?),
                event_seq: r.get::<_, i64>(1)?.max(0) as u64,
                revision: r.get::<_, i64>(2)?.max(0) as u64,
                event_type: r.get(3)?,
                object_id: r.get(4)?,
                request_id: r.get(5)?,
                payload_hash: r.get(6)?,
                payload: serde_json::from_str(&p_str).unwrap_or(serde_json::Value::Null),
                reason: r.get(8)?,
                operator: r.get(9)?,
                created_at: DateTime::parse_from_rfc3339(&c_str)
                    .map(|d| d.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Inserts or updates an [`EvaluationAttemptRow`], enforcing at most one settled valid winning
/// result per `(run_id, evaluation_id)`.
pub fn upsert_evaluation_attempt(conn: &Connection, row: &EvaluationAttemptRow) -> Result<()> {
    if row.settled && row.measurement_state == MeasurementLifecycleState::Valid {
        let already_settled: Option<String> = conn
            .prepare_cached(
                "SELECT attempt_id FROM evaluation_attempts
                 WHERE run_id = ?1 AND evaluation_id = ?2 AND settled = 1
                   AND measurement_state IN ('valid', 'suspect') AND attempt_id != ?3 LIMIT 1",
            )?
            .query_row(
                params![row.run_id.as_str(), row.evaluation_id, row.attempt_id],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(winner) = already_settled {
            return Err(BrachisError::InvalidState(format!(
                "evaluation '{}' already has settled attempt '{winner}'; duplicate settlement blocked",
                row.evaluation_id
            )));
        }
    }
    conn.prepare_cached(
        "INSERT INTO evaluation_attempts (
            attempt_id, evaluation_id, run_id, ticket_id, candidate_id, baseline_id, trial_id,
            source_hash, build_hash, expected_execution_hash, actual_execution_hash,
            manifest_verified, is_retest, protocol_hash, job_id, lease_epoch,
            requested_tier, stage_reached, effective_tier, stop_reason,
            job_status, measurement_state, settled, evidence_json, created_at, updated_at
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16,
            ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26
        ) ON CONFLICT(attempt_id) DO UPDATE SET
            actual_execution_hash = excluded.actual_execution_hash,
            manifest_verified = excluded.manifest_verified,
            is_retest = excluded.is_retest,
            job_id = COALESCE(excluded.job_id, evaluation_attempts.job_id),
            stage_reached = excluded.stage_reached,
            effective_tier = excluded.effective_tier,
            stop_reason = excluded.stop_reason,
            job_status = excluded.job_status,
            measurement_state = excluded.measurement_state,
            settled = excluded.settled,
            evidence_json = excluded.evidence_json,
            updated_at = excluded.updated_at",
    )?
    .execute(params![
        row.attempt_id,
        row.evaluation_id,
        row.run_id.as_str(),
        row.ticket_id,
        row.candidate_id.to_string(),
        row.baseline_id.map(|id| id.to_string()),
        row.trial_id.map(|t| t as i64),
        row.source_hash,
        row.build_hash,
        row.expected_execution_hash,
        row.actual_execution_hash,
        i64::from(row.manifest_verified),
        i64::from(row.is_retest),
        row.protocol_hash,
        row.job_id,
        row.lease_epoch as i64,
        tier_to_db(row.requested_tier),
        row.stage_reached.map(i64::from),
        row.effective_tier.map(tier_to_db),
        row.stop_reason,
        row.job_status.as_str(),
        row.measurement_state.as_str(),
        i64::from(row.settled),
        serde_json::to_string(&row.evidence)?,
        row.created_at.to_rfc3339(),
        row.updated_at.to_rfc3339(),
    ])?;
    Ok(())
}

/// Returns `true` if a prior verified valid attempt in `run_id` already evaluated the exact same
/// `(execution_hash, protocol_hash)` from a different candidate (`E03` artifact retest detection).
pub fn has_prior_verified_execution_artifact(
    conn: &Connection,
    run_id: &RunId,
    candidate_id: CandidateId,
    execution_hash: &str,
    protocol_hash: &str,
) -> Result<bool> {
    if !table_present(conn, "evaluation_attempts") {
        return Ok(false);
    }
    let found: Option<String> = conn
        .prepare_cached(
            "SELECT attempt_id FROM evaluation_attempts
             WHERE run_id = ?1 AND actual_execution_hash = ?2 AND protocol_hash = ?3
               AND manifest_verified = 1 AND measurement_state = 'valid'
               AND candidate_id != ?4 LIMIT 1",
        )?
        .query_row(
            params![
                run_id.as_str(),
                execution_hash,
                protocol_hash,
                candidate_id.to_string()
            ],
            |r| r.get(0),
        )
        .optional()?;
    Ok(found.is_some())
}

/// Lists all evaluation attempts for `run_id` ordered chronologically.
pub fn list_evaluation_attempts(
    conn: &Connection,
    run_id: &RunId,
) -> Result<Vec<EvaluationAttemptRow>> {
    if !table_present(conn, "evaluation_attempts") {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare_cached(
        "SELECT attempt_id, evaluation_id, run_id, ticket_id, candidate_id, baseline_id, trial_id,
                source_hash, build_hash, expected_execution_hash, actual_execution_hash,
                manifest_verified, is_retest, protocol_hash, job_id, lease_epoch,
                requested_tier, stage_reached, effective_tier, stop_reason,
                job_status, measurement_state, settled, evidence_json, created_at, updated_at
         FROM evaluation_attempts WHERE run_id = ?1 ORDER BY created_at ASC, attempt_id ASC",
    )?;
    let rows = stmt
        .query_map(params![run_id.as_str()], parse_attempt_row)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

fn parse_attempt_row(r: &Row<'_>) -> rusqlite::Result<EvaluationAttemptRow> {
    let cid_str: String = r.get(4)?;
    let base_opt: Option<String> = r.get(5)?;
    let eff_opt: Option<String> = r.get(18)?;
    let ev_str: String = r.get(23)?;
    let c_str: String = r.get(24)?;
    let u_str: String = r.get(25)?;
    let candidate_id = cid_str.parse::<CandidateId>().map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Text, Box::new(e))
    })?;
    let baseline_id = base_opt.and_then(|s| s.parse::<CandidateId>().ok());
    Ok(EvaluationAttemptRow {
        attempt_id: r.get(0)?,
        evaluation_id: r.get(1)?,
        run_id: RunId(r.get(2)?),
        ticket_id: r.get(3)?,
        candidate_id,
        baseline_id,
        trial_id: r.get::<_, Option<i64>>(6)?.map(|v| v.max(0) as u64),
        source_hash: r.get(7)?,
        build_hash: r.get(8)?,
        expected_execution_hash: r.get(9)?,
        actual_execution_hash: r.get(10)?,
        manifest_verified: r.get::<_, i64>(11)? != 0,
        is_retest: r.get::<_, i64>(12)? != 0,
        protocol_hash: r.get(13)?,
        job_id: r.get(14)?,
        lease_epoch: r.get::<_, i64>(15)?.max(1) as u64,
        requested_tier: tier_from_db(&r.get::<_, String>(16)?),
        stage_reached: r.get::<_, Option<i64>>(17)?.map(|v| v.max(0) as u32),
        effective_tier: eff_opt.as_deref().map(tier_from_db),
        stop_reason: r.get(19)?,
        job_status: ExternalJobState::from_db(&r.get::<_, String>(20)?),
        measurement_state: MeasurementLifecycleState::from_db(&r.get::<_, String>(21)?),
        settled: r.get::<_, i64>(22)? != 0,
        evidence: serde_json::from_str(&ev_str).unwrap_or(serde_json::Value::Null),
        created_at: DateTime::parse_from_rfc3339(&c_str)
            .map(|d| d.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now()),
        updated_at: DateTime::parse_from_rfc3339(&u_str)
            .map(|d| d.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now()),
    })
}

/// Inserts a [`MeasurementReviewRow`] and updates matching `evaluation_attempts.measurement_state`.
pub fn insert_measurement_review(conn: &Connection, row: &MeasurementReviewRow) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO measurement_reviews (
            review_id, run_id, measurement_id, candidate_id, old_state, new_state,
            reason, evidence_json, replacement_measurement_id, reviewer, created_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
    )?
    .execute(params![
        row.review_id,
        row.run_id.as_str(),
        row.measurement_id,
        row.candidate_id.to_string(),
        row.old_state.as_str(),
        row.new_state.as_str(),
        row.reason,
        serde_json::to_string(&row.evidence)?,
        row.replacement_measurement_id,
        row.reviewer,
        row.created_at.to_rfc3339(),
    ])?;
    conn.prepare_cached(
        "UPDATE evaluation_attempts SET measurement_state = ?3, updated_at = ?4
         WHERE run_id = ?1 AND candidate_id = ?2",
    )?
    .execute(params![
        row.run_id.as_str(),
        row.candidate_id.to_string(),
        row.new_state.as_str(),
        row.created_at.to_rfc3339(),
    ])?;
    Ok(())
}

/// Lists all [`MeasurementReviewRow`] records for `run_id` ordered chronologically.
pub fn list_measurement_reviews(
    conn: &Connection,
    run_id: &RunId,
) -> Result<Vec<MeasurementReviewRow>> {
    if !table_present(conn, "measurement_reviews") {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare_cached(
        "SELECT review_id, run_id, measurement_id, candidate_id, old_state, new_state,
                reason, evidence_json, replacement_measurement_id, reviewer, created_at
         FROM measurement_reviews WHERE run_id = ?1 ORDER BY created_at ASC, review_id ASC",
    )?;
    let rows = stmt
        .query_map(params![run_id.as_str()], |r| {
            let cid_str: String = r.get(3)?;
            let ev_str: String = r.get(7)?;
            let c_str: String = r.get(10)?;
            let cid = cid_str.parse::<CandidateId>().map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    3,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?;
            Ok(MeasurementReviewRow {
                review_id: r.get(0)?,
                run_id: RunId(r.get(1)?),
                measurement_id: r.get(2)?,
                candidate_id: cid,
                old_state: MeasurementLifecycleState::from_db(&r.get::<_, String>(4)?),
                new_state: MeasurementLifecycleState::from_db(&r.get::<_, String>(5)?),
                reason: r.get(6)?,
                evidence: serde_json::from_str(&ev_str).unwrap_or(serde_json::Value::Null),
                replacement_measurement_id: r.get(8)?,
                reviewer: r.get(9)?,
                created_at: DateTime::parse_from_rfc3339(&c_str)
                    .map(|d| d.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Inserts a [`RunSnapshotRow`] bound to `applied_event_seq`.
pub fn insert_run_snapshot(conn: &Connection, row: &RunSnapshotRow) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO run_snapshots (
            snapshot_id, run_id, applied_event_seq, revision, engine_build_id,
            config_hash, protocol_hash, rng_seed, derived_state_json, created_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
    )?
    .execute(params![
        row.snapshot_id,
        row.run_id.as_str(),
        row.applied_event_seq as i64,
        row.revision as i64,
        row.engine_build_id,
        row.config_hash,
        row.protocol_hash,
        row.rng_seed as i64,
        serde_json::to_string(&row.derived_state)?,
        row.created_at.to_rfc3339(),
    ])?;
    Ok(())
}

/// Loads the latest [`RunSnapshotRow`] at or before `max_event_seq` (or latest overall when `None`).
pub fn latest_run_snapshot(
    conn: &Connection,
    run_id: &RunId,
    max_event_seq: Option<u64>,
) -> Result<Option<RunSnapshotRow>> {
    if !table_present(conn, "run_snapshots") {
        return Ok(None);
    }
    let ceil = max_event_seq.unwrap_or(i64::MAX as u64) as i64;
    let row = conn
        .prepare_cached(
            "SELECT snapshot_id, run_id, applied_event_seq, revision, engine_build_id,
                    config_hash, protocol_hash, rng_seed, derived_state_json, created_at
             FROM run_snapshots WHERE run_id = ?1 AND applied_event_seq <= ?2
             ORDER BY applied_event_seq DESC LIMIT 1",
        )?
        .query_row(params![run_id.as_str(), ceil], |r| {
            let ds_str: String = r.get(8)?;
            let c_str: String = r.get(9)?;
            Ok(RunSnapshotRow {
                snapshot_id: r.get(0)?,
                run_id: RunId(r.get(1)?),
                applied_event_seq: r.get::<_, i64>(2)?.max(0) as u64,
                revision: r.get::<_, i64>(3)?.max(0) as u64,
                engine_build_id: r.get(4)?,
                config_hash: r.get(5)?,
                protocol_hash: r.get(6)?,
                rng_seed: r.get::<_, i64>(7)?.max(0) as u64,
                derived_state: serde_json::from_str(&ds_str).unwrap_or(serde_json::Value::Null),
                created_at: DateTime::parse_from_rfc3339(&c_str)
                    .map(|d| d.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
            })
        })
        .optional()?;
    Ok(row)
}

/// Enqueues a transactional [`OutboxRow`] inside the caller's SQLite transaction.
pub fn insert_outbox_item(conn: &Connection, row: &OutboxRow) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO outbox (outbox_id, run_id, request_id, kind, payload_json, status, created_at, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
         ON CONFLICT(outbox_id) DO UPDATE SET status = excluded.status, updated_at = excluded.updated_at",
    )?
    .execute(params![
        row.outbox_id,
        row.run_id.as_str(),
        row.request_id,
        row.kind,
        serde_json::to_string(&row.payload)?,
        row.status,
        row.created_at.to_rfc3339(),
        row.updated_at.to_rfc3339(),
    ])?;
    Ok(())
}

/// Lists pending `outbox` items for `run_id` in FIFO order.
pub fn list_pending_outbox(conn: &Connection, run_id: &RunId) -> Result<Vec<OutboxRow>> {
    if !table_present(conn, "outbox") {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare_cached(
        "SELECT outbox_id, run_id, request_id, kind, payload_json, status, created_at, updated_at
         FROM outbox WHERE run_id = ?1 AND status = 'pending' ORDER BY created_at ASC, outbox_id ASC",
    )?;
    let rows = stmt
        .query_map(params![run_id.as_str()], |r| {
            let p_str: String = r.get(4)?;
            let c_str: String = r.get(6)?;
            let u_str: String = r.get(7)?;
            Ok(OutboxRow {
                outbox_id: r.get(0)?,
                run_id: RunId(r.get(1)?),
                request_id: r.get(2)?,
                kind: r.get(3)?,
                payload: serde_json::from_str(&p_str).unwrap_or(serde_json::Value::Null),
                status: r.get(5)?,
                created_at: DateTime::parse_from_rfc3339(&c_str)
                    .map(|d| d.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
                updated_at: DateTime::parse_from_rfc3339(&u_str)
                    .map(|d| d.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Records a [`UsageEventRow`] idempotently by `(run_id, usage_id)` (`E13`, `R14`).
///
/// Returns `Ok(true)` when newly inserted, `Ok(false)` when an identical `usage_id` was replayed,
/// and `Err(REQUEST_CONFLICT)` if the same `usage_id` is reused with conflicting cost/source data.
type StoredUsageConflictTuple = (
    String,
    Option<i64>,
    Option<f64>,
    Option<f64>,
    String,
    Option<i64>,
);

pub(crate) fn record_usage_event_idempotent(
    conn: &Connection,
    row: &UsageEventRow,
) -> Result<bool> {
    let existing: Option<StoredUsageConflictTuple> = conn
        .prepare_cached(
            "SELECT source, total_tokens, actual_cost_usd, list_cost_usd, cost_basis, execution_ms
             FROM usage_events WHERE run_id = ?1 AND usage_id = ?2",
        )?
        .query_row(params![row.run_id.as_str(), row.usage_id], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
            ))
        })
        .optional()?;

    let float_eq = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => (x - y).abs() <= 1e-9,
        _ => false,
    };

    if let Some((ex_src, ex_tok, ex_act, ex_list, ex_basis, ex_ms)) = existing {
        let same = ex_src == row.source
            && ex_tok == row.total_tokens.map(|v| v as i64)
            && float_eq(ex_act, row.actual_cost_usd)
            && float_eq(ex_list, row.list_cost_usd)
            && ex_basis == row.cost_basis.as_str()
            && ex_ms == row.execution_ms.map(|v| v as i64);
        if !same {
            return Err(BrachisError::Validation(format!(
                "REQUEST_CONFLICT: usage_id '{}' already recorded with different cost/source payload",
                row.usage_id
            )));
        }
        return Ok(false);
    }

    let changed = conn
        .prepare_cached(
            "INSERT INTO usage_events (
                run_id, usage_id, source, candidate_id, attempt_id, model,
                input_tokens, output_tokens, total_tokens,
                actual_cost_usd, list_cost_usd, cost_basis, missing_reason,
                execution_ms, credibility, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
        )?
        .execute(params![
            row.run_id.as_str(),
            row.usage_id,
            row.source,
            row.candidate_id.map(|c| c.to_string()),
            row.attempt_id,
            row.model,
            row.input_tokens.map(|v| v as i64),
            row.output_tokens.map(|v| v as i64),
            row.total_tokens.map(|v| v as i64),
            row.actual_cost_usd,
            row.list_cost_usd,
            row.cost_basis.as_str(),
            row.missing_reason,
            row.execution_ms.map(|v| v as i64),
            row.credibility,
            row.created_at.to_rfc3339(),
        ])?;
    Ok(changed > 0)
}

/// Summarizes all recorded [`UsageEventRow`] entries for `run_id`, keeping `unknown` costs
/// separate from explicit `$0.00`, tracking `list_cost_usd` alongside `actual_cost_usd`,
/// preserving failed-attempt spend, and breaking down by `source` (`E13`, `R14`).
pub(crate) fn summarize_usage_events(
    conn: &Connection,
    run_id: &RunId,
) -> Result<UsageLedgerSummary> {
    if !table_present(conn, "usage_events") {
        return Ok(UsageLedgerSummary::default());
    }
    let has_attempts = table_present(conn, "evaluation_attempts");
    let has_candidates = table_present(conn, "candidates");
    let mut stmt = conn.prepare_cached(
        "SELECT source, candidate_id, attempt_id, total_tokens, actual_cost_usd,
                list_cost_usd, cost_basis, execution_ms, credibility
         FROM usage_events WHERE run_id = ?1",
    )?;
    let rows = stmt.query_map(params![run_id.as_str()], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<String>>(1)?,
            r.get::<_, Option<String>>(2)?,
            r.get::<_, Option<i64>>(3)?,
            r.get::<_, Option<f64>>(4)?,
            r.get::<_, Option<f64>>(5)?,
            r.get::<_, String>(6)?,
            r.get::<_, Option<i64>>(7)?,
            r.get::<_, String>(8)?,
        ))
    })?;
    let mut out = UsageLedgerSummary::default();
    for item in rows {
        let (src, cand_opt, att_opt, toks, actual, list_est, basis_str, exec_ms, cred) = item?;
        out.total_events += 1;
        let src_entry = out.by_source.entry(src).or_default();
        src_entry.events += 1;
        if let Some(t) = toks {
            let tu = t.max(0) as u64;
            out.total_tokens = out.total_tokens.saturating_add(tu);
            src_entry.total_tokens = src_entry.total_tokens.saturating_add(tu);
        }
        if let Some(ms) = exec_ms {
            src_entry.execution_ms = src_entry.execution_ms.saturating_add(ms.max(0) as u64);
        }
        if let Some(lc) = list_est.filter(|x| x.is_finite() && *x >= 0.0) {
            out.list_cost_usd += lc;
            src_entry.list_cost_usd += lc;
        }

        let mut known_event_cost = 0.0;
        match CostBasis::from_db(&basis_str) {
            CostBasis::Actual => {
                if let Some(c) = actual.filter(|x| x.is_finite() && *x >= 0.0) {
                    out.actual_cost_usd += c;
                    src_entry.actual_cost_usd += c;
                    known_event_cost = c;
                } else {
                    out.unknown_cost_events += 1;
                    src_entry.unknown_cost_events += 1;
                }
            }
            CostBasis::Estimated => {
                if let Some(c) = list_est.or(actual).filter(|x| x.is_finite() && *x >= 0.0) {
                    out.estimated_cost_usd += c;
                    src_entry.estimated_cost_usd += c;
                    known_event_cost = c;
                } else {
                    out.unknown_cost_events += 1;
                    src_entry.unknown_cost_events += 1;
                }
            }
            CostBasis::Zero => {
                out.zero_cost_events += 1;
            }
            CostBasis::Unknown => {
                out.unknown_cost_events += 1;
                src_entry.unknown_cost_events += 1;
            }
        }

        let mut is_failed_event = cred.contains("failed");
        if !is_failed_event
            && has_attempts
            && let Some(ref aid) = att_opt
        {
            let att_bad: Option<i64> = conn
                .prepare_cached(
                    "SELECT 1 FROM evaluation_attempts
                     WHERE run_id = ?1 AND attempt_id = ?2
                       AND (job_status IN ('failed', 'timed_out', 'cancelled')
                            OR measurement_state IN ('invalid', 'quarantined', 'invalidated'))
                     LIMIT 1",
                )?
                .query_row(params![run_id.as_str(), aid], |r| r.get(0))
                .optional()?;
            is_failed_event = att_bad.is_some();
        }
        if !is_failed_event
            && has_candidates
            && let Some(ref cid) = cand_opt
        {
            let cand_bad: Option<i64> = conn
                .prepare_cached(
                    "SELECT 1 FROM candidates
                     WHERE run_id = ?1 AND id = ?2
                       AND status IN ('failed', 'timed_out', 'rejected', 'error')
                     LIMIT 1",
                )?
                .query_row(params![run_id.as_str(), cid], |r| r.get(0))
                .optional()?;
            is_failed_event = cand_bad.is_some();
        }
        if is_failed_event {
            out.failed_attempt_events += 1;
            out.failed_attempt_cost_usd += known_event_cost;
        }
    }
    out.known_total_cost_usd = out.actual_cost_usd + out.estimated_cost_usd;
    out.has_unknown_costs = out.unknown_cost_events > 0;
    Ok(out)
}

/// Lists all [`RequestReceiptRow`] entries for `run_id` in chronological order.
pub fn list_request_receipts(conn: &Connection, run_id: &RunId) -> Result<Vec<RequestReceiptRow>> {
    if !table_present(conn, "request_receipts") {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare_cached(
        "SELECT run_id, request_id, caller_id, request_hash, response_json, committed_revision, created_at
         FROM request_receipts WHERE run_id = ?1 ORDER BY created_at ASC, request_id ASC",
    )?;
    let rows = stmt
        .query_map(params![run_id.as_str()], |r| {
            let resp_str: String = r.get(4)?;
            let c_str: String = r.get(6)?;
            Ok(RequestReceiptRow {
                run_id: RunId(r.get(0)?),
                request_id: r.get(1)?,
                caller_id: r.get(2)?,
                request_hash: r.get(3)?,
                response: serde_json::from_str(&resp_str).unwrap_or(serde_json::Value::Null),
                committed_revision: r.get::<_, i64>(5)?.max(0) as u64,
                created_at: DateTime::parse_from_rfc3339(&c_str)
                    .map(|d| d.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Lists all [`OutboxRow`] entries (regardless of status) for `run_id` in FIFO order.
pub fn list_all_outbox(conn: &Connection, run_id: &RunId) -> Result<Vec<OutboxRow>> {
    if !table_present(conn, "outbox") {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare_cached(
        "SELECT outbox_id, run_id, request_id, kind, payload_json, status, created_at, updated_at
         FROM outbox WHERE run_id = ?1 ORDER BY created_at ASC, outbox_id ASC",
    )?;
    let rows = stmt
        .query_map(params![run_id.as_str()], |r| {
            let p_str: String = r.get(4)?;
            let c_str: String = r.get(6)?;
            let u_str: String = r.get(7)?;
            Ok(OutboxRow {
                outbox_id: r.get(0)?,
                run_id: RunId(r.get(1)?),
                request_id: r.get(2)?,
                kind: r.get(3)?,
                payload: serde_json::from_str(&p_str).unwrap_or(serde_json::Value::Null),
                status: r.get(5)?,
                created_at: DateTime::parse_from_rfc3339(&c_str)
                    .map(|d| d.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
                updated_at: DateTime::parse_from_rfc3339(&u_str)
                    .map(|d| d.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Lists all [`UsageEventRow`] entries for `run_id` in chronological order.
pub fn list_usage_events(conn: &Connection, run_id: &RunId) -> Result<Vec<UsageEventRow>> {
    if !table_present(conn, "usage_events") {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare_cached(
        "SELECT run_id, usage_id, source, candidate_id, attempt_id, model,
                input_tokens, output_tokens, total_tokens, actual_cost_usd, list_cost_usd,
                cost_basis, missing_reason, execution_ms, credibility, created_at
         FROM usage_events WHERE run_id = ?1 ORDER BY created_at ASC, usage_id ASC",
    )?;
    let rows = stmt
        .query_map(params![run_id.as_str()], |r| {
            let cid_opt: Option<String> = r.get(3)?;
            let basis_str: String = r.get(11)?;
            let c_str: String = r.get(15)?;
            Ok(UsageEventRow {
                run_id: RunId(r.get(0)?),
                usage_id: r.get(1)?,
                source: r.get(2)?,
                candidate_id: cid_opt.and_then(|s| s.parse().ok()),
                attempt_id: r.get(4)?,
                model: r.get(5)?,
                input_tokens: r.get::<_, Option<i64>>(6)?.map(|v| v.max(0) as u64),
                output_tokens: r.get::<_, Option<i64>>(7)?.map(|v| v.max(0) as u64),
                total_tokens: r.get::<_, Option<i64>>(8)?.map(|v| v.max(0) as u64),
                actual_cost_usd: r.get(9)?,
                list_cost_usd: r.get(10)?,
                cost_basis: CostBasis::from_db(&basis_str),
                missing_reason: r.get(12)?,
                execution_ms: r.get::<_, Option<i64>>(13)?.map(|v| v.max(0) as u64),
                credibility: r.get(14)?,
                created_at: DateTime::parse_from_rfc3339(&c_str)
                    .map(|d| d.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Inserts a [`MeasurementReviewRow`] verbatim without mutating `evaluation_attempts` (used by atomic snapshot restore).
pub(crate) fn insert_measurement_review_raw(
    conn: &Connection,
    row: &MeasurementReviewRow,
) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO measurement_reviews (
            review_id, run_id, measurement_id, candidate_id, old_state, new_state,
            reason, evidence_json, replacement_measurement_id, reviewer, created_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
    )?
    .execute(params![
        row.review_id,
        row.run_id.as_str(),
        row.measurement_id,
        row.candidate_id.to_string(),
        row.old_state.as_str(),
        row.new_state.as_str(),
        row.reason,
        serde_json::to_string(&row.evidence)?,
        row.replacement_measurement_id,
        row.reviewer,
        row.created_at.to_rfc3339(),
    ])?;
    Ok(())
}

/// Restores all 7 protocol/external per-run tables inside the caller's atomic SQLite write transaction.
pub(crate) fn restore_protocol_tables_for_snapshot(
    conn: &Connection,
    run_id: &RunId,
    snapshot: &crate::storage::sqlite::FullRunSnapshot,
) -> Result<()> {
    let rid = run_id.as_str();
    for table in [
        "tpe_trial_metadata",
        "export_receipts",
        "request_receipts",
        "evaluation_attempts",
        "measurement_reviews",
        "outbox",
        "usage_events",
    ] {
        if table_present(conn, table) {
            let sql = format!("DELETE FROM {table} WHERE run_id = ?1");
            conn.prepare_cached(&sql)?.execute(params![rid])?;
        }
    }
    for row in &snapshot.tpe_trial_metadata {
        crate::storage::sqlite_external::upsert_tpe_trial_metadata(conn, row)?;
    }
    for row in &snapshot.export_receipts {
        crate::storage::sqlite_external::insert_export_receipt(conn, row)?;
    }
    for row in &snapshot.request_receipts {
        insert_request_receipt(conn, row)?;
    }
    for row in &snapshot.evaluation_attempts {
        upsert_evaluation_attempt(conn, row)?;
    }
    for row in &snapshot.measurement_reviews {
        insert_measurement_review_raw(conn, row)?;
    }
    for row in &snapshot.outbox {
        insert_outbox_item(conn, row)?;
    }
    for row in &snapshot.usage_events {
        let _inserted = record_usage_event_idempotent(conn, row)?;
    }
    Ok(())
}

const fn tier_to_db(t: EvalTier) -> &'static str {
    match t {
        EvalTier::Smoke => "smoke",
        EvalTier::Fast => "fast",
        EvalTier::Full => "full",
        EvalTier::Holdout => "holdout",
        EvalTier::Final => "final",
    }
}

fn tier_from_db(raw: &str) -> EvalTier {
    match raw {
        "smoke" => EvalTier::Smoke,
        "fast" => EvalTier::Fast,
        "holdout" => EvalTier::Holdout,
        "final" => EvalTier::Final,
        _ => EvalTier::Full,
    }
}
