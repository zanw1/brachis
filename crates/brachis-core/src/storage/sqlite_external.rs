//! Extended transactional SQLite tables, database-level partial unique constraints,
//! run execution-mode & write-lease guards, `tpe_trial_metadata`, and `export_receipts`
//! for `external_evidence_v1` (`Plan 03 Sections 2–4`, `R01–R14`).

use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};
use crate::eval::contract::{ExecutionMode, canonical_payload_hash};
use crate::model::{CandidateId, RunId};
use crate::storage::sqlite_ledger::{
    EvaluationAttemptRow, ExternalJobState, MeasurementLifecycleState, NewRunEvent,
    RequestReceiptRow, RunControlRow, RunLifecycleState, append_run_event, ensure_run_control,
    get_run_control, list_evaluation_attempts,
};

const EXTERNAL_PROTOCOL_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS tpe_trial_metadata (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    trial_id INTEGER NOT NULL,
    requested_algorithm TEXT NOT NULL,
    resolved_algorithm TEXT NOT NULL,
    sampling_phase TEXT NOT NULL,
    valid_observations INTEGER NOT NULL DEFAULT 0,
    space_hash TEXT NOT NULL,
    skeleton_hash TEXT,
    protocol_hash TEXT,
    baseline_id TEXT,
    dataset_version TEXT,
    rng_seed INTEGER NOT NULL DEFAULT 0,
    rng_state_digest TEXT NOT NULL,
    close_reason TEXT,
    manual_override_of_trial_id INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, trial_id)
);
CREATE TABLE IF NOT EXISTS export_receipts (
    export_receipt_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    candidate_id TEXT NOT NULL,
    export_kind TEXT NOT NULL,
    target_dir TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    exported_at_revision INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'valid',
    invalidated_by_review_id TEXT,
    invalidated_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tpe_trial_meta_run_space
    ON tpe_trial_metadata(run_id, space_hash, trial_id ASC);
CREATE INDEX IF NOT EXISTS idx_export_receipts_run_cand
    ON export_receipts(run_id, candidate_id, status);
CREATE UNIQUE INDEX IF NOT EXISTS uq_eval_attempts_active_per_eval
    ON evaluation_attempts(run_id, evaluation_id)
    WHERE settled = 0
      AND NOT (
          job_status IN ('failed', 'timed_out', 'cancelled')
          AND measurement_state IN ('invalid', 'quarantined')
      )
      AND measurement_state != 'quarantined';
CREATE UNIQUE INDEX IF NOT EXISTS uq_eval_attempts_settled_valid_per_eval
    ON evaluation_attempts(run_id, evaluation_id)
    WHERE settled = 1 AND measurement_state IN ('valid', 'suspect');
"#;

fn has_column(conn: &Connection, table: &str, column: &str) -> Result<bool> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let cols = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(cols.iter().any(|c| c == column))
}

fn ensure_column(conn: &Connection, table: &str, column: &str, ddl_tail: &str) -> Result<()> {
    if !has_column(conn, table, column)? {
        conn.execute_batch(&format!(
            "ALTER TABLE {table} ADD COLUMN {column} {ddl_tail};"
        ))?;
    }
    Ok(())
}

/// Ensures all `external_evidence_v1` tables, migrated columns, and partial unique indexes exist.
pub(crate) fn ensure_external_protocol_schema(conn: &Connection) -> Result<()> {
    ensure_column(
        conn,
        "run_control",
        "execution_mode",
        "TEXT NOT NULL DEFAULT 'internal'",
    )?;
    ensure_column(conn, "run_control", "external_run_id", "TEXT")?;
    ensure_column(conn, "run_control", "competition_id", "TEXT")?;
    ensure_column(conn, "run_control", "protocol_hash", "TEXT")?;
    ensure_column(conn, "run_control", "max_authorized_trials", "INTEGER")?;
    ensure_column(conn, "run_control", "max_authorized_tickets", "INTEGER")?;

    ensure_column(conn, "evaluation_attempts", "evidence_hash", "TEXT")?;
    ensure_column(conn, "evaluation_attempts", "measurement_id", "TEXT")?;
    ensure_column(conn, "evaluation_attempts", "receipt_id", "TEXT")?;

    conn.execute_batch(EXTERNAL_PROTOCOL_SCHEMA_SQL)?;
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_eval_attempts_run_att_ev
         ON evaluation_attempts(run_id, attempt_id, evidence_hash);",
    )?;
    Ok(())
}

fn table_present(conn: &Connection, table: &str) -> bool {
    conn.prepare_cached("SELECT name FROM sqlite_master WHERE type='table' AND name = ?1")
        .ok()
        .and_then(|mut s| s.query_row(params![table], |r| r.get::<_, String>(0)).ok())
        .is_some()
}

/// Extended external/execution bindings persisted on `run_control`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct RunExternalBinding {
    pub execution_mode: ExecutionMode,
    pub external_run_id: Option<String>,
    pub competition_id: Option<String>,
    pub protocol_hash: Option<String>,
    pub max_authorized_trials: Option<u64>,
    pub max_authorized_tickets: Option<u64>,
}

/// Reads [`RunExternalBinding`] for `run_id` (safe on legacy pre-migration DBs).
pub fn get_run_external_binding(conn: &Connection, run_id: &RunId) -> Result<RunExternalBinding> {
    if !table_present(conn, "run_control") || !has_column(conn, "run_control", "execution_mode")? {
        return Ok(RunExternalBinding::default());
    }
    let row = conn
        .prepare_cached(
            "SELECT execution_mode, external_run_id, competition_id, protocol_hash,
                    max_authorized_trials, max_authorized_tickets
             FROM run_control WHERE run_id = ?1",
        )?
        .query_row(params![run_id.as_str()], |r| {
            let mode_str: String = r.get(0)?;
            Ok(RunExternalBinding {
                execution_mode: ExecutionMode::from_db(&mode_str),
                external_run_id: r.get(1)?,
                competition_id: r.get(2)?,
                protocol_hash: r.get(3)?,
                max_authorized_trials: r.get::<_, Option<i64>>(4)?.map(|v| v.max(0) as u64),
                max_authorized_tickets: r.get::<_, Option<i64>>(5)?.map(|v| v.max(0) as u64),
            })
        })
        .optional()?;
    Ok(row.unwrap_or_default())
}

/// Persists [`RunExternalBinding`] onto `run_control`, enforcing immutable 1:1 `external_run_id`
/// and `execution_mode` once bound (`Section 2.1`).
pub fn set_run_external_binding(
    conn: &Connection,
    run_id: &RunId,
    binding: &RunExternalBinding,
) -> Result<()> {
    let _ctrl = ensure_run_control(conn, run_id)?;
    let current = get_run_external_binding(conn, run_id)?;
    if let (Some(existing_ext), Some(new_ext)) = (
        current.external_run_id.as_deref(),
        binding.external_run_id.as_deref(),
    ) && existing_ext != new_ext
    {
        return Err(BrachisError::Validation(format!(
            "REQUEST_CONFLICT: engine run '{}' is already bound 1:1 to external_run_id '{existing_ext}', cannot rebind to '{new_ext}'",
            run_id.as_str()
        )));
    }
    if let (Some(existing_comp), Some(new_comp)) = (
        current.competition_id.as_deref(),
        binding.competition_id.as_deref(),
    ) && existing_comp != new_comp
    {
        return Err(BrachisError::Validation(format!(
            "REQUEST_CONFLICT: engine run '{}' is already bound to competition_id '{existing_comp}', cannot rebind to '{new_comp}'",
            run_id.as_str()
        )));
    }
    conn.prepare_cached(
        "UPDATE run_control
            SET execution_mode = ?2,
                external_run_id = COALESCE(?3, external_run_id),
                competition_id = COALESCE(?4, competition_id),
                protocol_hash = COALESCE(?5, protocol_hash),
                max_authorized_trials = COALESCE(?6, max_authorized_trials),
                max_authorized_tickets = COALESCE(?7, max_authorized_tickets),
                updated_at = ?8
          WHERE run_id = ?1",
    )?
    .execute(params![
        run_id.as_str(),
        binding.execution_mode.as_str(),
        binding.external_run_id,
        binding.competition_id,
        binding.protocol_hash,
        binding.max_authorized_trials.map(|v| v as i64),
        binding.max_authorized_tickets.map(|v| v as i64),
        Utc::now().to_rfc3339(),
    ])?;
    Ok(())
}

/// Write access category classifying engine mutation requests (`Section 2.3`, `4.1`, `R06`, `R08`, `R13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteAccessCategory {
    /// Mints a new research ticket or parameter trial (checks lifecycle == `Running`, active lease, AND trial/ticket caps).
    NewTicketOrTrial,
    /// Freezes a candidate, prepares an attempt, checks out a branch, or runs an internal evaluation.
    ResearchMutation,
    /// Updates external job execution facts, records usage, or delivers remote evidence (allowed while paused/draining).
    FactReconciliation,
    /// Lifecycle transitions (`pause`/`resume`/`drain`/`cancel`/`complete`) or measurement review/quarantine.
    ControlOrReview,
}

/// Caller credentials supplied to [`verify_run_write_access`].
#[derive(Debug, Clone, Default)]
pub struct WriteAccessRequest<'a> {
    pub category: Option<WriteAccessCategory>,
    pub caller_id: Option<&'a str>,
    pub lease_epoch: Option<u64>,
    pub expected_revision: Option<u64>,
    pub has_suspect_measurements: bool,
}

/// Verified write context returned by [`verify_run_write_access`].
#[derive(Debug, Clone)]
pub struct VerifiedWriteAccess {
    pub control: RunControlRow,
    pub binding: RunExternalBinding,
    pub stale_lease: bool,
}

/// Enforces single-writer lease ownership, lease TTL expiry, `lease_epoch`, `expected_revision`,
/// lifecycle gating (`Paused` / `Draining` / `Cancelled` / `Completed`), suspect quarantine,
/// and authorized trial/ticket caps (`R06`, `R08`, `R09`, `R13`).
pub fn verify_run_write_access(
    conn: &Connection,
    run_id: &RunId,
    req: &WriteAccessRequest<'_>,
) -> Result<VerifiedWriteAccess> {
    let now = Utc::now();
    let ctrl = get_run_control(conn, run_id)?.unwrap_or_else(|| RunControlRow {
        run_id: run_id.clone(),
        contract_version: crate::eval::manifest::CONTRACT_VERSION,
        revision: 0,
        lifecycle_state: RunLifecycleState::Running,
        lease_owner: None,
        lease_epoch: 0,
        lease_expires_at: None,
        pause_reason: None,
        last_event_seq: 0,
        updated_at: now,
    });
    let binding = get_run_external_binding(conn, run_id)?;
    let category = req
        .category
        .unwrap_or(WriteAccessCategory::ResearchMutation);

    let strict_lease_required = binding.execution_mode.is_external() || ctrl.lease_owner.is_some();
    let mut stale_lease = false;

    if strict_lease_required {
        let Some(ref owner) = ctrl.lease_owner else {
            return Err(BrachisError::InvalidState(format!(
                "write_lease_required: run '{}' is in strict external mode; claim write lease first via brachis_review_measurement(claim_lease)",
                run_id.as_str()
            )));
        };
        let expired = ctrl.lease_expires_at.is_some_and(|exp| exp <= now);

        if let Some(caller_ep) = req.lease_epoch
            && caller_ep < ctrl.lease_epoch
        {
            if category == WriteAccessCategory::FactReconciliation {
                stale_lease = true;
            } else {
                return Err(BrachisError::InvalidState(format!(
                    "stale_lease_epoch: caller lease_epoch={caller_ep} < active_epoch={} (owner='{owner}')",
                    ctrl.lease_epoch
                )));
            }
        }

        if !stale_lease {
            match req.caller_id {
                Some(caller) if caller != owner => {
                    return Err(BrachisError::InvalidState(format!(
                        "write_lease_denied: active write lease belongs to '{owner}' (epoch {}), got '{caller}'",
                        ctrl.lease_epoch
                    )));
                }
                None if binding.execution_mode.is_external() || !expired => {
                    let mode_label = if binding.execution_mode.is_external() {
                        "strict external run"
                    } else {
                        "run with active unexpired write lease"
                    };
                    return Err(BrachisError::InvalidState(format!(
                        "write_lease_denied: client_id is required on {mode_label} '{}' (active owner '{owner}', epoch {})",
                        run_id.as_str(),
                        ctrl.lease_epoch
                    )));
                }
                _ => {}
            }
            if expired && category != WriteAccessCategory::FactReconciliation {
                return Err(BrachisError::InvalidState(format!(
                    "write_lease_expired: write lease for '{owner}' (epoch {}) expired at {:?}; renew or claim_lease before mutating",
                    ctrl.lease_epoch, ctrl.lease_expires_at
                )));
            }
            if binding.execution_mode.is_external()
                && req.lease_epoch.is_none()
                && matches!(
                    category,
                    WriteAccessCategory::NewTicketOrTrial | WriteAccessCategory::ResearchMutation
                )
            {
                return Err(BrachisError::InvalidState(format!(
                    "lease_epoch_required: strict external run '{}' requires explicit lease_epoch (current={})",
                    run_id.as_str(),
                    ctrl.lease_epoch
                )));
            }
            if let Some(caller_ep) = req.lease_epoch
                && caller_ep > ctrl.lease_epoch
            {
                return Err(BrachisError::InvalidState(format!(
                    "invalid_lease_epoch: caller claimed future lease_epoch={caller_ep} > active_epoch={}",
                    ctrl.lease_epoch
                )));
            }
        }
    }

    if let Some(exp_rev) = req.expected_revision
        && exp_rev != ctrl.revision
    {
        return Err(BrachisError::InvalidState(format!(
            "revision_conflict: expected_revision={exp_rev}, current_revision={}; refresh state via brachis_recovery_state",
            ctrl.revision
        )));
    }

    match category {
        WriteAccessCategory::NewTicketOrTrial => {
            if ctrl.lifecycle_state != RunLifecycleState::Running {
                return Err(BrachisError::InvalidState(format!(
                    "run_not_running: run '{}' is '{}' (reason={:?}); issuing new tickets or trials is blocked",
                    run_id.as_str(),
                    ctrl.lifecycle_state.as_str(),
                    ctrl.pause_reason
                )));
            }
            if req.has_suspect_measurements {
                return Err(BrachisError::InvalidState(
                    "suspect_measurement_quarantine: review and isolate suspect measurements before requesting new tickets or trials"
                        .to_owned(),
                ));
            }
            if let Some(max_trials) = binding.max_authorized_trials
                && table_present(conn, "tpe_trials")
            {
                let valid_or_pending: i64 = conn
                    .prepare_cached(
                        "SELECT COUNT(*) FROM tpe_trials
                         WHERE run_id = ?1 AND state IN ('pending', 'passed')",
                    )?
                    .query_row(params![run_id.as_str()], |r| r.get(0))?;
                if (valid_or_pending.max(0) as u64) >= max_trials {
                    return Err(BrachisError::InvalidState(format!(
                        "authorized_trial_cap_reached: {valid_or_pending}/{max_trials} authorized trials consumed or in flight; drain existing work only"
                    )));
                }
            }
        }
        WriteAccessCategory::ResearchMutation => {
            if !matches!(
                ctrl.lifecycle_state,
                RunLifecycleState::Running | RunLifecycleState::Draining
            ) {
                return Err(BrachisError::InvalidState(format!(
                    "run_not_running: run '{}' is '{}' (reason={:?}); research mutations and new dispatches are blocked",
                    run_id.as_str(),
                    ctrl.lifecycle_state.as_str(),
                    ctrl.pause_reason
                )));
            }
            if ctrl.lifecycle_state == RunLifecycleState::Draining {
                return Err(BrachisError::InvalidState(format!(
                    "run_draining: run '{}' is draining existing remote jobs only; new candidate freezes or attempt preparations are blocked",
                    run_id.as_str()
                )));
            }
            if req.has_suspect_measurements {
                return Err(BrachisError::InvalidState(
                    "suspect_measurement_quarantine: review and isolate suspect measurements before mutating research state"
                        .to_owned(),
                ));
            }
        }
        WriteAccessCategory::FactReconciliation | WriteAccessCategory::ControlOrReview => {}
    }

    Ok(VerifiedWriteAccess {
        control: ctrl,
        binding,
        stale_lease,
    })
}

/// Persisted hyperparameter trial metadata row in `tpe_trial_metadata` (`Section 4.3`, `R10`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TpeTrialMetadataRow {
    pub run_id: RunId,
    pub trial_id: u64,
    pub requested_algorithm: String,
    pub resolved_algorithm: String,
    pub sampling_phase: String,
    pub valid_observations: usize,
    pub space_hash: String,
    pub skeleton_hash: Option<String>,
    pub protocol_hash: Option<String>,
    pub baseline_id: Option<CandidateId>,
    pub dataset_version: Option<String>,
    pub rng_seed: u64,
    pub rng_state_digest: String,
    pub close_reason: Option<String>,
    pub manual_override_of_trial_id: Option<u64>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Upserts [`TpeTrialMetadataRow`] inside the caller's transaction.
pub fn upsert_tpe_trial_metadata(conn: &Connection, row: &TpeTrialMetadataRow) -> Result<()> {
    ensure_external_protocol_schema(conn)?;
    conn.prepare_cached(
        "INSERT INTO tpe_trial_metadata (
            run_id, trial_id, requested_algorithm, resolved_algorithm, sampling_phase,
            valid_observations, space_hash, skeleton_hash, protocol_hash, baseline_id,
            dataset_version, rng_seed, rng_state_digest, close_reason,
            manual_override_of_trial_id, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)
        ON CONFLICT(run_id, trial_id) DO UPDATE SET
            close_reason = COALESCE(excluded.close_reason, tpe_trial_metadata.close_reason),
            manual_override_of_trial_id = COALESCE(excluded.manual_override_of_trial_id, tpe_trial_metadata.manual_override_of_trial_id),
            updated_at = excluded.updated_at",
    )?
    .execute(params![
        row.run_id.as_str(),
        row.trial_id as i64,
        row.requested_algorithm,
        row.resolved_algorithm,
        row.sampling_phase,
        row.valid_observations as i64,
        row.space_hash,
        row.skeleton_hash,
        row.protocol_hash,
        row.baseline_id.map(|c| c.to_string()),
        row.dataset_version,
        row.rng_seed as i64,
        row.rng_state_digest,
        row.close_reason,
        row.manual_override_of_trial_id.map(|t| t as i64),
        row.created_at.to_rfc3339(),
        row.updated_at.to_rfc3339(),
    ])?;
    Ok(())
}

/// Lists all [`TpeTrialMetadataRow`] entries for `run_id` ordered by `trial_id ASC`.
pub fn list_tpe_trial_metadata(
    conn: &Connection,
    run_id: &RunId,
) -> Result<Vec<TpeTrialMetadataRow>> {
    if !table_present(conn, "tpe_trial_metadata") {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare_cached(
        "SELECT run_id, trial_id, requested_algorithm, resolved_algorithm, sampling_phase,
                valid_observations, space_hash, skeleton_hash, protocol_hash, baseline_id,
                dataset_version, rng_seed, rng_state_digest, close_reason,
                manual_override_of_trial_id, created_at, updated_at
         FROM tpe_trial_metadata WHERE run_id = ?1 ORDER BY trial_id ASC",
    )?;
    let rows = stmt
        .query_map(params![run_id.as_str()], parse_tpe_meta_row)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

fn parse_tpe_meta_row(r: &Row<'_>) -> rusqlite::Result<TpeTrialMetadataRow> {
    let base_opt: Option<String> = r.get(9)?;
    let c_str: String = r.get(15)?;
    let u_str: String = r.get(16)?;
    Ok(TpeTrialMetadataRow {
        run_id: RunId(r.get(0)?),
        trial_id: r.get::<_, i64>(1)?.max(0) as u64,
        requested_algorithm: r.get(2)?,
        resolved_algorithm: r.get(3)?,
        sampling_phase: r.get(4)?,
        valid_observations: r.get::<_, i64>(5)?.max(0) as usize,
        space_hash: r.get(6)?,
        skeleton_hash: r.get(7)?,
        protocol_hash: r.get(8)?,
        baseline_id: base_opt.and_then(|s| s.parse::<CandidateId>().ok()),
        dataset_version: r.get(10)?,
        rng_seed: r.get::<_, i64>(11)?.max(0) as u64,
        rng_state_digest: r.get(12)?,
        close_reason: r.get(13)?,
        manual_override_of_trial_id: r.get::<_, Option<i64>>(14)?.map(|v| v.max(0) as u64),
        created_at: DateTime::parse_from_rfc3339(&c_str)
            .map(|d| d.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now()),
        updated_at: DateTime::parse_from_rfc3339(&u_str)
            .map(|d| d.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now()),
    })
}

/// Persisted deployment/snapshot export receipt row (`Section 3.3`, `R12`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportReceiptRow {
    pub export_receipt_id: String,
    pub run_id: RunId,
    pub candidate_id: CandidateId,
    pub export_kind: String,
    pub target_dir: String,
    pub manifest_sha256: String,
    pub exported_at_revision: u64,
    pub status: String,
    pub invalidated_by_review_id: Option<String>,
    pub invalidated_reason: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Inserts a new [`ExportReceiptRow`].
pub fn insert_export_receipt(conn: &Connection, row: &ExportReceiptRow) -> Result<()> {
    ensure_external_protocol_schema(conn)?;
    conn.prepare_cached(
        "INSERT INTO export_receipts (
            export_receipt_id, run_id, candidate_id, export_kind, target_dir,
            manifest_sha256, exported_at_revision, status, invalidated_by_review_id,
            invalidated_reason, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
    )?
    .execute(params![
        row.export_receipt_id,
        row.run_id.as_str(),
        row.candidate_id.to_string(),
        row.export_kind,
        row.target_dir,
        row.manifest_sha256,
        row.exported_at_revision as i64,
        row.status,
        row.invalidated_by_review_id,
        row.invalidated_reason,
        row.created_at.to_rfc3339(),
        row.updated_at.to_rfc3339(),
    ])?;
    Ok(())
}

/// Marks active `verified_deployment` export receipts for `candidate_id` as `invalidated` when
/// a review (`mark_suspect` / `confirm_invalidated`) occurs, preserving exported files on disk (`R12`).
pub fn invalidate_export_receipts_for_candidate(
    conn: &Connection,
    run_id: &RunId,
    candidate_id: CandidateId,
    review_id: &str,
    reason: &str,
) -> Result<Vec<String>> {
    if !table_present(conn, "export_receipts") {
        return Ok(Vec::new());
    }
    let cid_str = candidate_id.to_string();
    let mut stmt = conn.prepare_cached(
        "SELECT export_receipt_id FROM export_receipts
         WHERE run_id = ?1 AND candidate_id = ?2 AND export_kind = 'verified_deployment' AND status = 'valid'
         ORDER BY created_at ASC",
    )?;
    let ids = stmt
        .query_map(params![run_id.as_str(), cid_str], |r| r.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if !ids.is_empty() {
        let now = Utc::now().to_rfc3339();
        conn.prepare_cached(
            "UPDATE export_receipts
                SET status = 'invalidated',
                    invalidated_by_review_id = ?3,
                    invalidated_reason = ?4,
                    updated_at = ?5
              WHERE run_id = ?1 AND candidate_id = ?2 AND export_kind = 'verified_deployment' AND status = 'valid'",
        )?
        .execute(params![run_id.as_str(), cid_str, review_id, reason, now])?;
    }
    Ok(ids)
}

/// Lists [`ExportReceiptRow`] entries for `run_id`.
pub fn list_export_receipts(conn: &Connection, run_id: &RunId) -> Result<Vec<ExportReceiptRow>> {
    if !table_present(conn, "export_receipts") {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare_cached(
        "SELECT export_receipt_id, run_id, candidate_id, export_kind, target_dir,
                manifest_sha256, exported_at_revision, status, invalidated_by_review_id,
                invalidated_reason, created_at, updated_at
         FROM export_receipts WHERE run_id = ?1 ORDER BY created_at ASC, export_receipt_id ASC",
    )?;
    let rows = stmt
        .query_map(params![run_id.as_str()], |r| {
            let cid_str: String = r.get(2)?;
            let c_str: String = r.get(10)?;
            let u_str: String = r.get(11)?;
            let cid = cid_str.parse::<CandidateId>().map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    2,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?;
            Ok(ExportReceiptRow {
                export_receipt_id: r.get(0)?,
                run_id: RunId(r.get(1)?),
                candidate_id: cid,
                export_kind: r.get(3)?,
                target_dir: r.get(4)?,
                manifest_sha256: r.get(5)?,
                exported_at_revision: r.get::<_, i64>(6)?.max(0) as u64,
                status: r.get(7)?,
                invalidated_by_review_id: r.get(8)?,
                invalidated_reason: r.get(9)?,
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

/// Finds an already active in-flight attempt OR an already valid/suspect settled attempt for
/// `(run_id, evaluation_id)` (`Section 2.2`, `2.3`, `R07`).
pub fn find_active_or_settled_attempt_for_eval(
    conn: &Connection,
    run_id: &RunId,
    evaluation_id: &str,
) -> Result<Option<EvaluationAttemptRow>> {
    let attempts = list_evaluation_attempts(conn, run_id)?;
    Ok(attempts.into_iter().find(|a| {
        if a.evaluation_id != evaluation_id {
            return false;
        }
        if a.settled
            && matches!(
                a.measurement_state,
                MeasurementLifecycleState::Valid | MeasurementLifecycleState::Suspect
            )
        {
            return true;
        }
        !a.settled
            && !(matches!(
                a.job_status,
                ExternalJobState::Failed | ExternalJobState::TimedOut | ExternalJobState::Cancelled
            ) && matches!(
                a.measurement_state,
                MeasurementLifecycleState::Invalid | MeasurementLifecycleState::Quarantined
            ))
            && a.measurement_state != MeasurementLifecycleState::Quarantined
    }))
}

/// Records `evidence_hash`, `measurement_id`, and `receipt_id` columns on `evaluation_attempts`.
pub fn update_attempt_settlement_refs(
    conn: &Connection,
    run_id: &RunId,
    attempt_id: &str,
    evidence_hash: &str,
    measurement_id: Option<&str>,
    receipt_id: &str,
) -> Result<()> {
    ensure_external_protocol_schema(conn)?;
    conn.prepare_cached(
        "UPDATE evaluation_attempts
            SET evidence_hash = ?3,
                measurement_id = COALESCE(?4, measurement_id),
                receipt_id = ?5,
                updated_at = ?6
          WHERE run_id = ?1 AND attempt_id = ?2",
    )?
    .execute(params![
        run_id.as_str(),
        attempt_id,
        evidence_hash,
        measurement_id,
        receipt_id,
        Utc::now().to_rfc3339(),
    ])?;
    Ok(())
}

/// Looks up an existing business receipt when the exact same `(attempt_id, evidence_hash)` was
/// already settled under a DIFFERENT `request_id` (`Section 2.3 item 2`, `R05`).
pub fn find_settled_receipt_by_attempt_evidence(
    conn: &Connection,
    run_id: &RunId,
    attempt_id: &str,
    evidence_hash: &str,
) -> Result<Option<RequestReceiptRow>> {
    if !table_present(conn, "evaluation_attempts")
        || !table_present(conn, "request_receipts")
        || !has_column(conn, "evaluation_attempts", "receipt_id")?
    {
        return Ok(None);
    }
    let rec_id_opt: Option<String> = conn
        .prepare_cached(
            "SELECT receipt_id FROM evaluation_attempts
             WHERE run_id = ?1 AND attempt_id = ?2 AND evidence_hash = ?3 AND settled = 1
             LIMIT 1",
        )?
        .query_row(params![run_id.as_str(), attempt_id, evidence_hash], |r| {
            r.get(0)
        })
        .optional()?
        .flatten();
    let Some(rec_id) = rec_id_opt else {
        return Ok(None);
    };
    lookup_receipt_by_id(conn, run_id, &rec_id)
}

/// Looks up a committed [`RequestReceiptRow`] by `request_id` without re-verifying hash (for read-only `brachis_get_receipt`).
pub fn lookup_receipt_by_id(
    conn: &Connection,
    run_id: &RunId,
    request_id: &str,
) -> Result<Option<RequestReceiptRow>> {
    if !table_present(conn, "request_receipts") {
        return Ok(None);
    }
    let row: Option<(Option<String>, String, String, i64, String)> = conn
        .prepare_cached(
            "SELECT caller_id, request_hash, response_json, committed_revision, created_at
             FROM request_receipts WHERE run_id = ?1 AND request_id = ?2",
        )?
        .query_row(params![run_id.as_str(), request_id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .optional()?;
    let Some((caller_id, request_hash, resp_str, rev, created_str)) = row else {
        return Ok(None);
    };
    Ok(Some(RequestReceiptRow {
        run_id: run_id.clone(),
        request_id: request_id.to_owned(),
        caller_id,
        request_hash,
        response: serde_json::from_str(&resp_str).unwrap_or(serde_json::Value::Null),
        committed_revision: rev.max(0) as u64,
        created_at: DateTime::parse_from_rfc3339(&created_str)
            .map(|d| d.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now()),
    }))
}

/// Flexible read-only receipt query supporting `request_id`, `attempt_id`, or `evaluation_id` (`brachis_get_receipt`).
pub fn lookup_receipt_flexible(
    conn: &Connection,
    run_id: &RunId,
    request_id: Option<&str>,
    attempt_id: Option<&str>,
    evaluation_id: Option<&str>,
) -> Result<Option<RequestReceiptRow>> {
    if let Some(req_id) = request_id
        && let Some(rec) = lookup_receipt_by_id(conn, run_id, req_id)?
    {
        return Ok(Some(rec));
    }
    if table_present(conn, "evaluation_attempts")
        && has_column(conn, "evaluation_attempts", "receipt_id")?
    {
        if let Some(att_id) = attempt_id {
            let rid_opt: Option<String> = conn
                .prepare_cached(
                    "SELECT receipt_id FROM evaluation_attempts
                     WHERE run_id = ?1 AND attempt_id = ?2 AND receipt_id IS NOT NULL
                     ORDER BY updated_at DESC LIMIT 1",
                )?
                .query_row(params![run_id.as_str(), att_id], |r| r.get(0))
                .optional()?
                .flatten();
            if let Some(rid) = rid_opt
                && let Some(rec) = lookup_receipt_by_id(conn, run_id, &rid)?
            {
                return Ok(Some(rec));
            }
        }
        if let Some(eval_id) = evaluation_id {
            let rid_opt: Option<String> = conn
                .prepare_cached(
                    "SELECT receipt_id FROM evaluation_attempts
                     WHERE run_id = ?1 AND evaluation_id = ?2 AND receipt_id IS NOT NULL
                     ORDER BY settled DESC, updated_at DESC LIMIT 1",
                )?
                .query_row(params![run_id.as_str(), eval_id], |r| r.get(0))
                .optional()?
                .flatten();
            if let Some(rid) = rid_opt
                && let Some(rec) = lookup_receipt_by_id(conn, run_id, &rid)?
            {
                return Ok(Some(rec));
            }
        }
    }
    Ok(None)
}

/// Explicitly adopts verified in-flight attempts into `active_epoch` after a controller lease
/// takeover, recording `attempt_lease_adopted` in `run_events` (`Section 4.1`, `R08`).
pub fn adopt_in_flight_attempts(
    conn: &Connection,
    run_id: &RunId,
    new_owner: &str,
    active_epoch: u64,
    revision: u64,
    specific_attempt_id: Option<&str>,
    request_id: Option<&str>,
) -> Result<Vec<String>> {
    let attempts = list_evaluation_attempts(conn, run_id)?;
    let mut adopted = Vec::new();
    let now = Utc::now().to_rfc3339();
    for att in attempts {
        if let Some(target) = specific_attempt_id
            && att.attempt_id != target
        {
            continue;
        }
        let in_flight = !att.settled
            && !matches!(
                att.measurement_state,
                MeasurementLifecycleState::Invalid
                    | MeasurementLifecycleState::Quarantined
                    | MeasurementLifecycleState::Invalidated
            )
            && !matches!(
                att.job_status,
                ExternalJobState::Failed | ExternalJobState::TimedOut | ExternalJobState::Cancelled
            );
        if in_flight && att.lease_epoch < active_epoch {
            conn.prepare_cached(
                "UPDATE evaluation_attempts SET lease_epoch = ?3, updated_at = ?4
                 WHERE run_id = ?1 AND attempt_id = ?2",
            )?
            .execute(params![
                run_id.as_str(),
                att.attempt_id,
                active_epoch as i64,
                now
            ])?;
            let ev_payload = serde_json::json!({
                "attempt_id": att.attempt_id,
                "evaluation_id": att.evaluation_id,
                "job_id": att.job_id,
                "previous_lease_epoch": att.lease_epoch,
                "adopted_lease_epoch": active_epoch,
                "adopted_by": new_owner,
            });
            let _ev = append_run_event(
                conn,
                revision,
                NewRunEvent {
                    run_id,
                    event_type: "attempt_lease_adopted",
                    object_id: Some(&att.attempt_id),
                    request_id,
                    payload: &ev_payload,
                    reason: Some("explicit lease takeover adoption of verified in-flight attempt"),
                    operator: Some(new_owner),
                },
            )?;
            adopted.push(att.attempt_id);
        }
    }
    Ok(adopted)
}

/// Computes a canonical semantic payload hash excluding transport timestamps or trace IDs (`Section 2.3 item 1`).
#[must_use]
pub fn semantic_request_hash(payload: &serde_json::Value) -> String {
    canonical_payload_hash(payload)
}

/// Helper verifying `get_run_control` snapshot consistency during paginated reads (`Section 4.2`).
pub fn assert_pinned_snapshot_revision(
    conn: &Connection,
    run_id: &RunId,
    expected_snapshot_revision: Option<u64>,
) -> Result<Option<RunControlRow>> {
    let ctrl = get_run_control(conn, run_id)?;
    if let (Some(pinned), Some(c)) = (expected_snapshot_revision, ctrl.as_ref())
        && c.revision != pinned
    {
        return Err(BrachisError::InvalidState(format!(
            "snapshot_revision_changed: pinned_revision={pinned}, current_revision={}; restart paginated recovery read from offset 0",
            c.revision
        )));
    }
    Ok(ctrl)
}
