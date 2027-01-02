//! WAL-mode SQLite persistence store spanning all 10 evolutionary archive and telemetry tables.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use chrono::{DateTime, Utc};
use rusqlite::types::{Value as SqlVal, ValueRef};
use rusqlite::{Connection, OpenFlags, OptionalExtension, Params, Row, params, params_from_iter};
use serde::{Deserialize, Serialize};

use crate::config::EvolutionConfig;
use crate::error::{BrachisError, Result};
use crate::model::{
    AcceptanceState, CandidateId, EvalReport, EvalStatus, EvalTier, GitOid, InsightSnapshot,
    IslandId, ParadigmAttempt, ParadigmStatus, PopulationDescriptor, Program, RunId, SearchMode,
    StrategyPolicy, TpeTrial, VariationOpKind, WindowMetrics,
};
use crate::storage::blobs::{BlobStore, EXTERNALIZE_THRESHOLD_BYTES};

/// Top-level persisted metadata row for an evolution run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub id: RunId,
    pub name: Option<String>,
    pub preset: String,
    pub status: String,
    pub config: EvolutionConfig,
    pub workspace_dir: String,
    pub baseline_score: Option<f64>,
    pub best_score: Option<f64>,
    pub best_candidate_id: Option<CandidateId>,
    pub iteration: u64,
    pub max_iterations: u64,
    pub total_evaluations: u64,
    pub accepted_count: u64,
    pub rejected_count: u64,
    pub stagnation_steps: u64,
    pub total_cost_usd: f64,
    pub git_accepted_oid: Option<GitOid>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Acceptance filter applied when querying persisted candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateAcceptanceFilter {
    /// Return only accepted (`SteppingStone` or `Champion`) candidates.
    #[default]
    AcceptedOnly,
    /// Return only rejected, failed, timed-out, or errored candidates.
    NonAcceptedOnly,
    /// Return all candidates regardless of acceptance outcome.
    All,
}

/// Filter options for searching persisted candidates.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CandidateQuery {
    pub island_id: Option<IslandId>,
    pub status: Option<EvalStatus>,
    pub min_score: Option<f64>,
    pub variation_op: Option<VariationOpKind>,
    pub text_contains: Option<String>,
    #[serde(default)]
    pub acceptance: CandidateAcceptanceFilter,
    #[serde(default)]
    pub order_by_recent: bool,
    pub limit: usize,
    pub offset: usize,
}

/// Persisted island summary row including AdaEvolve adaptation scalars.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IslandStateRow {
    pub run_id: RunId,
    pub island_id: IslandId,
    pub size: usize,
    pub generation: u64,
    pub best_score: Option<f64>,
    pub mean_score: Option<f64>,
    pub diversity: Option<f64>,
    pub stagnation_steps: u64,
    pub archive_fill_ratio: f64,
    pub rmsprop_g: f64,
    pub local_exploration_i: f64,
    pub updated_at: DateTime<Utc>,
}

impl IslandStateRow {
    /// Converts this row into the frozen [`PopulationDescriptor`] view.
    pub fn to_descriptor(&self) -> PopulationDescriptor {
        PopulationDescriptor {
            island_id: self.island_id,
            size: self.size,
            generation: self.generation,
            best_score: self.best_score,
            mean_score: self.mean_score,
            diversity: self.diversity,
            stagnation_steps: self.stagnation_steps,
            archive_fill_ratio: self.archive_fill_ratio,
        }
    }
}

/// Persisted MAP-Elites cell occupancy row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapEliteCellRow {
    pub run_id: RunId,
    pub island_id: IslandId,
    pub cell_key: String,
    pub candidate_id: CandidateId,
    pub score: f64,
    pub features: BTreeMap<String, f64>,
    pub updated_at: DateTime<Utc>,
}

/// Persisted Pareto frontier entry row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParetoRow {
    pub run_id: RunId,
    pub frontier_type: String,
    pub frontier_key: String,
    pub candidate_id: CandidateId,
    pub score: Option<f64>,
    pub objective_values: BTreeMap<String, f64>,
    pub updated_at: DateTime<Utc>,
}

/// Summary tuple returned for persisted candidate measurements.
pub type MeasurementSummaryRow = (EvalTier, EvalStatus, Option<f64>, u64, DateTime<Utc>);

/// Detailed persisted measurement row for UI/inspection views.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasurementDetailRow {
    pub tier: String,
    pub status: String,
    pub primary_score: Option<f64>,
    pub duration_ms: u64,
    pub runtime_ms: Option<f64>,
    pub cost_usd: Option<f64>,
    pub error_message: Option<String>,
    pub evaluated_at: DateTime<Utc>,
}

/// Persisted insight history row carrying its SQLite primary key.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsightHistoryRow {
    pub id: i64,
    pub insight: InsightSnapshot,
}

/// Persisted bandit scheduler state row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BanditStateRow {
    pub name: String,
    pub state: serde_json::Value,
    pub updated_at: DateTime<Utc>,
}

/// Persisted strategy history row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyHistoryRow {
    pub policy: StrategyPolicy,
    pub window: Option<WindowMetrics>,
    pub created_at: DateTime<Utc>,
}

/// Complete persisted measurement row captured inside [`FullRunSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasurementSnapshotRow {
    pub candidate_id: CandidateId,
    pub tier: String,
    pub status: String,
    pub primary_score: Option<f64>,
    pub duration_ms: u64,
    pub runtime_ms: Option<f64>,
    pub cost_usd: Option<f64>,
    pub scalar_scores_json: String,
    pub per_task_scores_json: String,
    pub sample_stats_json: String,
    pub artifacts_json: String,
    pub evidence_blob_hash: Option<String>,
    pub error_message: Option<String>,
    pub evaluated_at: DateTime<Utc>,
}

/// Complete persisted TPE trial row captured inside [`FullRunSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TpeTrialSnapshotRow {
    pub trial: TpeTrial,
    pub candidate_id: Option<CandidateId>,
    pub created_at: DateTime<Utc>,
}

/// Atomic full-state SQLite + Git snapshot for one evolution run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullRunSnapshot {
    pub run_row: RunRecord,
    pub programs: Vec<Program>,
    pub measurements: Vec<MeasurementSnapshotRow>,
    pub islands: Vec<IslandStateRow>,
    pub map_elites: Vec<MapEliteCellRow>,
    pub pareto_frontier: Vec<ParetoRow>,
    pub bandit_states: Vec<BanditStateRow>,
    pub tpe_trials: Vec<TpeTrialSnapshotRow>,
    pub portfolio_specialists: Vec<crate::storage::sqlite_synthesis::SynthesisItemRow>,
    pub counterexample_archive: Vec<crate::storage::sqlite_synthesis::SynthesisItemRow>,
    pub verified_primitives: Vec<crate::storage::sqlite_synthesis::SynthesisItemRow>,
    pub git_accepted_oid: Option<String>,
    #[serde(default)]
    pub insights: Vec<InsightSnapshot>,
    #[serde(default)]
    pub strategies: Vec<StrategyHistoryRow>,
    #[serde(default)]
    pub paradigm_attempts: Vec<ParadigmAttempt>,
    #[serde(default)]
    pub tpe_trial_metadata: Vec<crate::storage::sqlite_external::TpeTrialMetadataRow>,
    #[serde(default)]
    pub export_receipts: Vec<crate::storage::sqlite_external::ExportReceiptRow>,
    #[serde(default)]
    pub request_receipts: Vec<crate::storage::sqlite_ledger::RequestReceiptRow>,
    #[serde(default)]
    pub evaluation_attempts: Vec<crate::storage::sqlite_ledger::EvaluationAttemptRow>,
    #[serde(default)]
    pub measurement_reviews: Vec<crate::storage::sqlite_ledger::MeasurementReviewRow>,
    #[serde(default)]
    pub outbox: Vec<crate::storage::sqlite_ledger::OutboxRow>,
    #[serde(default)]
    pub usage_events: Vec<crate::storage::sqlite_ledger::UsageEventRow>,
}

/// Persisted structured candidate payload (externalized to `BlobStore` when >64 KB).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct CandidatePayload {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    candidate_files: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    entrypoint_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    paradigm: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    search_mode: Option<SearchMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    branch_index: Option<usize>,
    #[serde(default)]
    acceptance: AcceptanceState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tokens_used: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    changes_description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tpe_params: Option<BTreeMap<String, serde_json::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    migrated_from_island: Option<IslandId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    migration_reason: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    phase_breakdown_ms: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compile_tax_ms: Option<f64>,
}

impl CandidatePayload {
    fn from_program(p: &Program) -> Option<Self> {
        let phase_breakdown_ms = p
            .eval_report
            .as_ref()
            .map(|r| r.measurements.phase_breakdown_ms.clone())
            .unwrap_or_default();
        let compile_tax_ms = p
            .eval_report
            .as_ref()
            .and_then(|r| r.measurements.compile_tax_ms);
        let tokens_used = p.effective_tokens_used();
        let changes_description = p.effective_changes_description().map(str::to_owned);
        let tpe_params = p.effective_tpe_params();
        let migrated_from_island = p.effective_migrated_from_island();
        let migration_reason = p.effective_migration_reason().map(str::to_owned);
        if p.candidate_files.is_empty()
            && p.entrypoint_path.is_none()
            && p.paradigm.is_none()
            && p.search_mode.is_none()
            && p.branch_index.is_none()
            && p.acceptance == AcceptanceState::Pending
            && tokens_used.is_none()
            && changes_description.is_none()
            && tpe_params.is_none()
            && migrated_from_island.is_none()
            && migration_reason.is_none()
            && phase_breakdown_ms.is_empty()
            && compile_tax_ms.is_none()
        {
            None
        } else {
            Some(Self {
                candidate_files: p.candidate_files.clone(),
                entrypoint_path: p.entrypoint_path.clone(),
                paradigm: p.paradigm.clone(),
                search_mode: p.search_mode,
                branch_index: p.branch_index,
                acceptance: p.acceptance,
                tokens_used,
                changes_description,
                tpe_params,
                migrated_from_island,
                migration_reason,
                phase_breakdown_ms,
                compile_tax_ms,
            })
        }
    }
}

/// SQLite persistence store backing the `Brachis` schema (incl. `paradigm_ledger`).
pub struct SqliteStore {
    conn: Connection,
    has_accepted_col: bool,
    has_payload_cols: bool,
    has_paradigm_table: bool,
}

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, name TEXT, preset TEXT NOT NULL, status TEXT NOT NULL, config_json TEXT NOT NULL, workspace_dir TEXT NOT NULL, baseline_score REAL, best_score REAL, best_candidate_id TEXT, iteration INTEGER NOT NULL DEFAULT 0, max_iterations INTEGER NOT NULL, total_evaluations INTEGER NOT NULL DEFAULT 0, accepted_count INTEGER NOT NULL DEFAULT 0, rejected_count INTEGER NOT NULL DEFAULT 0, stagnation_steps INTEGER NOT NULL DEFAULT 0, total_cost_usd REAL NOT NULL DEFAULT 0.0, git_accepted_oid TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS candidates (id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, parent_id TEXT, secondary_parents_json TEXT NOT NULL DEFAULT '[]', island_id INTEGER NOT NULL, generation INTEGER NOT NULL DEFAULT 0, iteration_found INTEGER NOT NULL DEFAULT 0, code TEXT, code_blob_hash TEXT, language TEXT NOT NULL, code_hash TEXT NOT NULL, git_oid TEXT, primary_score REAL, metrics_json TEXT NOT NULL DEFAULT '{}', features_json TEXT NOT NULL DEFAULT '{}', eval_report_json TEXT, variation_op TEXT, status TEXT NOT NULL DEFAULT 'pending', migrant INTEGER NOT NULL DEFAULT 0, offspring_count INTEGER NOT NULL DEFAULT 0, metadata_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS measurements (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, candidate_id TEXT NOT NULL REFERENCES candidates(id) ON DELETE CASCADE, tier TEXT NOT NULL, status TEXT NOT NULL, primary_score REAL, duration_ms INTEGER NOT NULL, runtime_ms REAL, cost_usd REAL, scalar_scores_json TEXT NOT NULL DEFAULT '{}', per_task_scores_json TEXT NOT NULL DEFAULT '{}', sample_stats_json TEXT NOT NULL DEFAULT '{}', artifacts_json TEXT NOT NULL DEFAULT '{}', evidence_blob_hash TEXT, error_message TEXT, evaluated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS islands (run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, island_id INTEGER NOT NULL, size INTEGER NOT NULL DEFAULT 0, generation INTEGER NOT NULL DEFAULT 0, best_score REAL, mean_score REAL, diversity REAL, stagnation_steps INTEGER NOT NULL DEFAULT 0, archive_fill_ratio REAL NOT NULL DEFAULT 0.0, rmsprop_g REAL NOT NULL DEFAULT 0.0, local_exploration_i REAL NOT NULL DEFAULT 0.0, updated_at TEXT NOT NULL, PRIMARY KEY (run_id, island_id));
CREATE TABLE IF NOT EXISTS map_elites_cells (run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, island_id INTEGER NOT NULL, cell_key TEXT NOT NULL, candidate_id TEXT NOT NULL REFERENCES candidates(id) ON DELETE CASCADE, score REAL NOT NULL, features_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL, PRIMARY KEY (run_id, island_id, cell_key));
CREATE TABLE IF NOT EXISTS pareto_frontier (run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, frontier_type TEXT NOT NULL, frontier_key TEXT NOT NULL, candidate_id TEXT NOT NULL REFERENCES candidates(id) ON DELETE CASCADE, score REAL, objective_values_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL, PRIMARY KEY (run_id, frontier_type, frontier_key, candidate_id));
CREATE TABLE IF NOT EXISTS bandit_states (run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, name TEXT NOT NULL, state_json TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (run_id, name));
CREATE TABLE IF NOT EXISTS insights (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, iteration INTEGER NOT NULL, summary TEXT NOT NULL, recommendations_json TEXT NOT NULL DEFAULT '[]', avoid_patterns_json TEXT NOT NULL DEFAULT '[]', promising_patterns_json TEXT NOT NULL DEFAULT '[]', short_term_notes_json TEXT NOT NULL DEFAULT '[]', long_term_notes_json TEXT NOT NULL DEFAULT '[]', updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tpe_trials (run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, trial_id INTEGER NOT NULL, params_json TEXT NOT NULL, score REAL, state TEXT NOT NULL, candidate_id TEXT, created_at TEXT NOT NULL, PRIMARY KEY (run_id, trial_id));
CREATE TABLE IF NOT EXISTS strategy_history (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, strategy_id TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL, score REAL, policy_json TEXT NOT NULL, window_json TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS paradigm_ledger (id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, paradigm TEXT NOT NULL, search_mode TEXT, hypothesis TEXT NOT NULL, candidate_id TEXT, status TEXT NOT NULL, baseline_score REAL, achieved_score REAL, bottleneck_delta TEXT, failure_reason TEXT, evidence_summary TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_runs_updated_at ON runs(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_candidates_run_score ON candidates(run_id, primary_score DESC, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_candidates_run_island_score ON candidates(run_id, island_id, primary_score DESC, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_candidates_run_status_score ON candidates(run_id, status, primary_score DESC, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_candidates_run_island_status_score ON candidates(run_id, island_id, status, primary_score DESC, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_candidates_run_op_score ON candidates(run_id, variation_op, primary_score DESC, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_candidates_run_iter ON candidates(run_id, iteration_found DESC);
CREATE INDEX IF NOT EXISTS idx_candidates_run_code_hash ON candidates(run_id, code_hash);
CREATE INDEX IF NOT EXISTS idx_measurements_run_cand_tier ON measurements(run_id, candidate_id, tier);
CREATE INDEX IF NOT EXISTS idx_measurements_run_cand_id ON measurements(run_id, candidate_id, id ASC);
CREATE INDEX IF NOT EXISTS idx_measurements_run_time ON measurements(run_id, evaluated_at DESC);
CREATE INDEX IF NOT EXISTS idx_map_elites_run_island_score ON map_elites_cells(run_id, island_id, score DESC);
CREATE INDEX IF NOT EXISTS idx_pareto_run_type ON pareto_frontier(run_id, frontier_type, frontier_key);
CREATE INDEX IF NOT EXISTS idx_insights_run_iter ON insights(run_id, iteration DESC);
CREATE INDEX IF NOT EXISTS idx_tpe_trials_run_state_score ON tpe_trials(run_id, state, score DESC);
CREATE INDEX IF NOT EXISTS idx_strategy_run_version ON strategy_history(run_id, version DESC);
CREATE INDEX IF NOT EXISTS idx_paradigm_ledger_run_time ON paradigm_ledger(run_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_paradigm_ledger_run_status ON paradigm_ledger(run_id, status, created_at DESC);
"#;

const RUN_COLS: &str = "id, name, preset, status, config_json, workspace_dir, baseline_score, best_score, best_candidate_id, iteration, max_iterations, total_evaluations, accepted_count, rejected_count, stagnation_steps, total_cost_usd, git_accepted_oid, created_at, updated_at";
const CAND_COLS: &str = "id, run_id, parent_id, secondary_parents_json, island_id, generation, iteration_found, code, code_blob_hash, language, code_hash, git_oid, metrics_json, features_json, eval_report_json, variation_op, migrant, offspring_count, metadata_json, created_at";
const CAND_COLS_WITH_PAYLOAD: &str = "id, run_id, parent_id, secondary_parents_json, island_id, generation, iteration_found, code, code_blob_hash, language, code_hash, git_oid, metrics_json, features_json, eval_report_json, variation_op, migrant, offspring_count, metadata_json, created_at, candidate_payload_json, candidate_payload_blob_hash";
const WRITE_PRAGMAS: &str = "PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA temp_store = MEMORY; PRAGMA mmap_size = 268435456; PRAGMA cache_size = -64000; PRAGMA busy_timeout = 5000; PRAGMA foreign_keys = ON;";
const READ_PRAGMAS: &str = "PRAGMA query_only = ON; PRAGMA temp_store = MEMORY; PRAGMA mmap_size = 268435456; PRAGMA cache_size = -64000; PRAGMA busy_timeout = 5000;";

impl SqliteStore {
    /// Opens or creates a WAL-mode SQLite database at `path` and ensures schema creation.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
        }
        let store = Self {
            conn: Connection::open(path)?,
            has_accepted_col: false,
            has_payload_cols: false,
            has_paradigm_table: false,
        };
        store.init_write()
    }

    /// Opens a read-only WAL connection with mmap and prepared-statement caching.
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
        let conn = Connection::open_with_flags(
            path.as_ref(),
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.set_prepared_statement_cache_capacity(64);
        conn.execute_batch(READ_PRAGMAS)?;
        let (has_accepted_col, has_payload_cols) = inspect_candidate_cols(&conn)?;
        let has_paradigm_table = table_exists(&conn, "paradigm_ledger")?;
        Ok(Self {
            conn,
            has_accepted_col,
            has_payload_cols,
            has_paradigm_table,
        })
    }

    /// Opens an in-memory SQLite store initialized with the full schema (for tests).
    pub fn open_in_memory() -> Result<Self> {
        Self {
            conn: Connection::open_in_memory()?,
            has_accepted_col: false,
            has_payload_cols: false,
            has_paradigm_table: false,
        }
        .init_write()
    }

    fn init_write(mut self) -> Result<Self> {
        self.conn.set_prepared_statement_cache_capacity(64);
        self.conn.execute_batch(WRITE_PRAGMAS)?;
        self.conn.execute_batch(SCHEMA_SQL)?;
        crate::storage::sqlite_synthesis::ensure_synthesis_schema(&self.conn)?;
        crate::storage::sqlite_ledger::ensure_ledger_protocol_schema(&self.conn)?;
        let (has_accepted, has_payload_json, has_payload_blob) =
            inspect_candidate_col_flags(&self.conn)?;
        if !has_accepted {
            self.conn
                .execute("ALTER TABLE candidates ADD COLUMN accepted INTEGER", [])?;
        }
        if !has_payload_json {
            self.conn.execute(
                "ALTER TABLE candidates ADD COLUMN candidate_payload_json TEXT",
                [],
            )?;
        }
        if !has_payload_blob {
            self.conn.execute(
                "ALTER TABLE candidates ADD COLUMN candidate_payload_blob_hash TEXT",
                [],
            )?;
        }
        self.has_accepted_col = true;
        self.has_payload_cols = true;
        self.has_paradigm_table = true;
        Ok(self)
    }

    fn cand_cols(&self) -> &'static str {
        if self.has_payload_cols {
            CAND_COLS_WITH_PAYLOAD
        } else {
            CAND_COLS
        }
    }

    /// Borrows the underlying `rusqlite::Connection`.
    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    /// Executes `PRAGMA wal_checkpoint(TRUNCATE)` to flush WAL pages into the main database file.
    pub fn checkpoint_wal(&self) -> Result<(i64, i64, i64)> {
        self.conn
            .query_row("PRAGMA wal_checkpoint(TRUNCATE);", [], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .map_err(Into::into)
    }

    /// Begins an immediate transaction for single-writer atomic multi-table mutations.
    pub fn begin_immediate(&self) -> Result<()> {
        self.conn.execute("BEGIN IMMEDIATE", [])?;
        Ok(())
    }
    /// Commits the active transaction.
    pub fn commit(&self) -> Result<()> {
        self.conn.execute("COMMIT", [])?;
        Ok(())
    }
    /// Rolls back the active transaction (best effort if already closed).
    pub fn rollback(&self) {
        if let Err(err) = self.conn.execute("ROLLBACK", []) {
            tracing::debug!(error = %err, "sqlite rollback ignored");
        }
    }

    /// Atomically increments a parent candidate's `offspring_count` in SQLite.
    pub fn increment_offspring_count(&self, parent_id: CandidateId) -> Result<()> {
        self.exec_cached(
            "UPDATE candidates SET offspring_count = offspring_count + 1 WHERE id = ?1",
            params![parent_id.to_string()],
        )
    }

    fn exec_cached(&self, sql: &str, p: impl Params) -> Result<()> {
        self.conn.prepare_cached(sql)?.execute(p)?;
        Ok(())
    }
    fn query_opt<T>(
        &self,
        sql: &str,
        p: impl Params,
        f: impl FnOnce(&Row<'_>) -> rusqlite::Result<T>,
    ) -> Result<Option<T>> {
        self.conn
            .prepare_cached(sql)?
            .query_row(p, f)
            .optional()
            .map_err(Into::into)
    }
    fn query_vec<T>(
        &self,
        sql: &str,
        p: impl Params,
        f: impl FnMut(&Row<'_>) -> rusqlite::Result<T>,
    ) -> Result<Vec<T>> {
        self.conn
            .prepare_cached(sql)?
            .query_map(p, f)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Inserts or updates a run metadata row.
    pub fn upsert_run(&self, run: &RunRecord) -> Result<()> {
        self.exec_cached(
            "INSERT INTO runs (id, name, preset, status, config_json, workspace_dir, baseline_score, best_score, best_candidate_id, iteration, max_iterations, total_evaluations, accepted_count, rejected_count, stagnation_steps, total_cost_usd, git_accepted_oid, created_at, updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19)
             ON CONFLICT(id) DO UPDATE SET name=excluded.name, preset=excluded.preset, status=excluded.status, config_json=excluded.config_json, workspace_dir=excluded.workspace_dir, baseline_score=excluded.baseline_score, best_score=excluded.best_score, best_candidate_id=excluded.best_candidate_id, iteration=excluded.iteration, max_iterations=excluded.max_iterations, total_evaluations=excluded.total_evaluations, accepted_count=excluded.accepted_count, rejected_count=excluded.rejected_count, stagnation_steps=excluded.stagnation_steps, total_cost_usd=excluded.total_cost_usd, git_accepted_oid=excluded.git_accepted_oid, updated_at=excluded.updated_at",
            params![
                run.id.as_str(), run.name, run.preset, run.status, serde_json::to_string(&run.config)?,
                run.workspace_dir, run.baseline_score, run.best_score, run.best_candidate_id.map(|c| c.to_string()),
                run.iteration as i64, run.max_iterations as i64, run.total_evaluations as i64,
                run.accepted_count as i64, run.rejected_count as i64, run.stagnation_steps as i64,
                run.total_cost_usd, run.git_accepted_oid.as_ref().map(GitOid::as_str),
                run.created_at.to_rfc3339(), run.updated_at.to_rfc3339(),
            ],
        )
    }

    /// Loads a run record by identifier.
    pub fn get_run(&self, run_id: &RunId) -> Result<Option<RunRecord>> {
        self.query_opt(
            &format!("SELECT {RUN_COLS} FROM runs WHERE id = ?1"),
            params![run_id.as_str()],
            parse_run_row,
        )
    }

    /// Lists runs ordered by most recently updated first.
    pub fn list_runs(&self, limit: usize) -> Result<Vec<RunRecord>> {
        self.query_vec(
            &format!("SELECT {RUN_COLS} FROM runs ORDER BY updated_at DESC LIMIT ?1"),
            params![limit.max(1) as i64],
            parse_run_row,
        )
    }

    /// Upserts a candidate program, optionally externalizing large source code and payload JSON into `blobs`.
    pub fn upsert_candidate(&self, p: &Program, blobs: Option<&BlobStore>) -> Result<()> {
        let (inline, blob_hash) = match blobs {
            Some(s) => s.maybe_externalize_str(&p.code)?,
            None => (Some(p.code.clone()), None),
        };
        let (payload_inline, payload_blob_hash) = match CandidatePayload::from_program(p) {
            Some(payload) => {
                let raw = serde_json::to_string(&payload)?;
                match blobs {
                    Some(s) => s.maybe_externalize_str(&raw)?,
                    None => (Some(raw), None),
                }
            }
            None => (None, None),
        };
        let variation_op = p.variation_op.map(enum_to_str).transpose()?;
        let primary_score = p
            .eval_report
            .as_ref()
            .and_then(|r| r.primary_score)
            .or_else(|| p.metrics.get("combined_score").copied())
            .or_else(|| p.metrics.get("score").copied());
        let status = match &p.eval_report {
            Some(r) => enum_to_str(r.status)?,
            None => "pending".to_owned(),
        };
        let accepted_col: Option<i64> = match p.acceptance {
            AcceptanceState::SteppingStone | AcceptanceState::Champion => Some(1),
            AcceptanceState::Rejected => Some(0),
            AcceptanceState::Pending => p
                .metadata
                .get("accepted")
                .and_then(serde_json::Value::as_bool)
                .map(i64::from)
                .or(match status.as_str() {
                    "failed" | "rejected" | "timed_out" | "error" => Some(0),
                    _ => None,
                }),
        };
        let sanitized_metrics = finite_f64_map(&p.metrics);
        let sanitized_features = finite_f64_map(&p.features);
        let sanitized_report = p.eval_report.as_ref().map(sanitize_eval_report_for_json);
        let primary_score = primary_score.filter(|s| s.is_finite());
        self.exec_cached(
            "INSERT INTO candidates (id, run_id, parent_id, secondary_parents_json, island_id, generation, iteration_found, code, code_blob_hash, language, code_hash, git_oid, primary_score, metrics_json, features_json, eval_report_json, variation_op, status, accepted, migrant, offspring_count, metadata_json, candidate_payload_json, candidate_payload_blob_hash, created_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25)
             ON CONFLICT(id) DO UPDATE SET parent_id=excluded.parent_id, secondary_parents_json=excluded.secondary_parents_json, island_id=excluded.island_id, generation=excluded.generation, iteration_found=excluded.iteration_found, code=excluded.code, code_blob_hash=excluded.code_blob_hash, language=excluded.language, code_hash=excluded.code_hash, git_oid=excluded.git_oid, primary_score=excluded.primary_score, metrics_json=excluded.metrics_json, features_json=excluded.features_json, eval_report_json=excluded.eval_report_json, variation_op=excluded.variation_op, status=excluded.status, accepted=excluded.accepted, migrant=excluded.migrant, offspring_count=excluded.offspring_count, metadata_json=excluded.metadata_json, candidate_payload_json=excluded.candidate_payload_json, candidate_payload_blob_hash=excluded.candidate_payload_blob_hash",
            params![
                p.id.to_string(), p.run_id.as_str(), p.parent_id.map(|c| c.to_string()),
                serde_json::to_string(&p.secondary_parent_ids)?, p.island_id.index() as i64,
                p.generation as i64, p.iteration_found as i64, inline, blob_hash, p.language,
                p.code_hash, p.git_oid.as_ref().map(GitOid::as_str), primary_score,
                serde_json::to_string(&sanitized_metrics)?, serde_json::to_string(&sanitized_features)?,
                sanitized_report.as_ref().map(serde_json::to_string).transpose()?, variation_op,
                status, accepted_col, i64::from(p.migrant), p.offspring_count as i64,
                serde_json::to_string(&p.metadata)?, payload_inline, payload_blob_hash,
                p.created_at.to_rfc3339(),
            ],
        )
    }

    /// Reads a candidate program by ID, hydrating externalized source code and payload JSON if `blobs` is supplied.
    pub fn get_candidate(
        &self,
        id: CandidateId,
        blobs: Option<&BlobStore>,
    ) -> Result<Option<Program>> {
        let cols = self.cand_cols();
        let has_payload = self.has_payload_cols;
        self.query_opt(
            &format!("SELECT {cols} FROM candidates WHERE id = ?1"),
            params![id.to_string()],
            |r| parse_candidate_row(r, blobs, has_payload),
        )
    }

    /// Returns all candidates for a run ordered by `iteration_found ASC, created_at ASC`.
    pub fn list_candidates_for_run(
        &self,
        run_id: &RunId,
        blobs: Option<&BlobStore>,
    ) -> Result<Vec<Program>> {
        let cols = self.cand_cols();
        let has_payload = self.has_payload_cols;
        self.query_vec(&format!("SELECT {cols} FROM candidates WHERE run_id = ?1 ORDER BY iteration_found ASC, created_at ASC"), params![run_id.as_str()], |r| parse_candidate_row(r, blobs, has_payload))
    }

    /// Queries candidates with SQL-pushed island, status, non-accepted, score, operator, substring, and ordering filters.
    pub fn search_candidates(
        &self,
        run_id: &RunId,
        q: &CandidateQuery,
        blobs: Option<&BlobStore>,
    ) -> Result<Vec<Program>> {
        let cols = self.cand_cols();
        let has_payload = self.has_payload_cols;
        let mut sql = format!("SELECT {cols} FROM candidates WHERE run_id = ?");
        let mut binds = vec![SqlVal::Text(run_id.as_str().to_owned())];
        if let Some(isl) = q.island_id {
            sql.push_str(" AND island_id = ?");
            binds.push(SqlVal::Integer(isl.index() as i64));
        }
        if let Some(st) = q.status {
            sql.push_str(" AND status = ?");
            binds.push(SqlVal::Text(enum_to_str(st)?));
        }
        match q.acceptance {
            CandidateAcceptanceFilter::AcceptedOnly => {
                if self.has_accepted_col {
                    sql.push_str(" AND (accepted = 1 OR (accepted IS NULL AND status = 'passed'))");
                } else {
                    sql.push_str(" AND status = 'passed'");
                }
            }
            CandidateAcceptanceFilter::NonAcceptedOnly => {
                if self.has_accepted_col {
                    sql.push_str(
                        " AND (status IN ('failed','rejected','timed_out','error') OR accepted = 0)",
                    );
                } else {
                    sql.push_str(" AND status IN ('failed','rejected','timed_out','error')");
                }
            }
            CandidateAcceptanceFilter::All => {}
        }
        if let Some(ms) = q.min_score {
            sql.push_str(" AND primary_score >= ?");
            binds.push(SqlVal::Real(ms));
        }
        if let Some(op) = q.variation_op {
            sql.push_str(" AND variation_op = ?");
            binds.push(SqlVal::Text(enum_to_str(op)?));
        }
        if let Some(needle) = &q.text_contains
            && !needle.is_empty()
        {
            sql.push_str(" AND (code LIKE ? OR metadata_json LIKE ?)");
            let pat = format!("%{needle}%");
            binds.push(SqlVal::Text(pat.clone()));
            binds.push(SqlVal::Text(pat));
        }
        if q.order_by_recent {
            sql.push_str(" ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?");
        } else {
            // SQLite sorts NULLs last under DESC, matching COALESCE(primary_score, -1e308) while preserving index order.
            sql.push_str(" ORDER BY primary_score DESC, created_at DESC LIMIT ? OFFSET ?");
        }
        binds.push(SqlVal::Integer(
            if q.limit == 0 { 50 } else { q.limit } as i64
        ));
        binds.push(SqlVal::Integer(q.offset as i64));
        self.query_vec(&sql, params_from_iter(binds), |r| {
            parse_candidate_row(r, blobs, has_payload)
        })
    }

    /// Inserts an evaluation measurement row, externalizing oversized evidence JSON when `blobs` is supplied.
    pub fn insert_measurement(
        &self,
        run_id: &RunId,
        rep: &EvalReport,
        blobs: Option<&BlobStore>,
    ) -> Result<()> {
        let rep = sanitize_eval_report_for_json(rep);
        let ev_json = serde_json::to_string(&rep.evidence)?;
        let ev_hash = match blobs {
            Some(s) if ev_json.len() > EXTERNALIZE_THRESHOLD_BYTES => Some(s.put_str(&ev_json)?),
            _ => None,
        };
        self.exec_cached(
            "INSERT INTO measurements (run_id, candidate_id, tier, status, primary_score, duration_ms, runtime_ms, cost_usd, scalar_scores_json, per_task_scores_json, sample_stats_json, artifacts_json, evidence_blob_hash, error_message, evaluated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",
            params![
                run_id.as_str(), rep.candidate_id.to_string(), enum_to_str(rep.tier)?, enum_to_str(rep.status)?,
                rep.primary_score, rep.duration_ms as i64, rep.measurements.runtime_ms, rep.measurements.cost_usd,
                serde_json::to_string(&rep.measurements.scalar_scores)?, serde_json::to_string(&rep.measurements.per_task_scores)?,
                serde_json::to_string(&rep.measurements.sample_stats)?, serde_json::to_string(&rep.measurements.artifacts)?,
                ev_hash, rep.error_message, rep.evaluated_at.to_rfc3339(),
            ],
        )
    }

    /// Counts measurement rows persisted for `run_id`.
    pub fn count_measurements(&self, run_id: &RunId) -> Result<u64> {
        Ok(self
            .conn
            .prepare_cached("SELECT COUNT(*) FROM measurements WHERE run_id = ?1")?
            .query_row(params![run_id.as_str()], |r| r.get::<_, i64>(0))? as u64)
    }

    /// Atomically clears persisted `sample_stats` and `paired_baseline_samples` for
    /// `(run_id, candidate_id)` across `candidates.eval_report_json` and `measurements.sample_stats_json`.
    pub fn clear_candidate_sample_stats(
        &self,
        run_id: &RunId,
        candidate_id: CandidateId,
    ) -> Result<bool> {
        let cid_str = candidate_id.to_string();
        let mut cleared = false;
        let eval_json_opt: Option<Option<String>> = self
            .conn
            .prepare_cached(
                "SELECT eval_report_json FROM candidates WHERE run_id = ?1 AND id = ?2",
            )?
            .query_row(params![run_id.as_str(), cid_str], |r| r.get(0))
            .optional()?;
        if let Some(Some(raw)) = eval_json_opt {
            let mut val: serde_json::Value = serde_json::from_str(&raw)?;
            if let Some(meas) = val
                .get_mut("measurements")
                .and_then(serde_json::Value::as_object_mut)
            {
                let stats_nonempty = meas
                    .get("sample_stats")
                    .and_then(serde_json::Value::as_object)
                    .is_some_and(|m| !m.is_empty());
                let paired_nonempty = meas
                    .get("paired_baseline_samples")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|a| !a.is_empty());
                if stats_nonempty || paired_nonempty {
                    meas.insert("sample_stats".to_owned(), serde_json::json!({}));
                    meas.insert("paired_baseline_samples".to_owned(), serde_json::json!([]));
                    let updated_json = serde_json::to_string(&val)?;
                    self.exec_cached(
                        "UPDATE candidates SET eval_report_json = ?3 WHERE run_id = ?1 AND id = ?2",
                        params![run_id.as_str(), cid_str, updated_json],
                    )?;
                    cleared = true;
                }
            }
        }
        let meas_updated = self
            .conn
            .prepare_cached(
                "UPDATE measurements SET sample_stats_json = '{}' WHERE run_id = ?1 AND candidate_id = ?2 AND sample_stats_json != '{}'",
            )?
            .execute(params![run_id.as_str(), cid_str])?;
        Ok(cleared || meas_updated > 0)
    }

    /// Lists measurement summaries for a candidate ordered by insertion sequence.
    pub fn list_measurements_for_candidate(
        &self,
        run_id: &RunId,
        cid: CandidateId,
    ) -> Result<Vec<MeasurementSummaryRow>> {
        self.query_vec(
            "SELECT tier, status, primary_score, duration_ms, evaluated_at FROM measurements WHERE run_id = ?1 AND candidate_id = ?2 ORDER BY id ASC",
            params![run_id.as_str(), cid.to_string()],
            |r| Ok((enum_from_sql(col_str(r, 0)?, 0)?, enum_from_sql(col_str(r, 1)?, 1)?, r.get(2)?, r.get::<_, i64>(3)?.max(0) as u64, parse_dt_sql(col_str(r, 4)?, 4)?)),
        )
    }

    /// Lists detailed measurement rows for a candidate ordered by insertion sequence.
    pub fn list_measurement_details(
        &self,
        run_id: &RunId,
        cid: CandidateId,
    ) -> Result<Vec<MeasurementDetailRow>> {
        self.query_vec(
            "SELECT tier, status, primary_score, duration_ms, runtime_ms, cost_usd, error_message, evaluated_at FROM measurements WHERE run_id = ?1 AND candidate_id = ?2 ORDER BY id ASC",
            params![run_id.as_str(), cid.to_string()],
            |r| Ok(MeasurementDetailRow {
                tier: r.get(0)?, status: r.get(1)?, primary_score: r.get(2)?, duration_ms: r.get::<_, i64>(3)?.max(0) as u64,
                runtime_ms: r.get(4)?, cost_usd: r.get(5)?, error_message: r.get(6)?, evaluated_at: parse_dt_sql(col_str(r, 7)?, 7)?,
            }),
        )
    }

    /// Upserts an island state row.
    pub fn upsert_island(&self, row: &IslandStateRow) -> Result<()> {
        self.exec_cached(
            "INSERT INTO islands (run_id, island_id, size, generation, best_score, mean_score, diversity, stagnation_steps, archive_fill_ratio, rmsprop_g, local_exploration_i, updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)
             ON CONFLICT(run_id, island_id) DO UPDATE SET size=excluded.size, generation=excluded.generation, best_score=excluded.best_score, mean_score=excluded.mean_score, diversity=excluded.diversity, stagnation_steps=excluded.stagnation_steps, archive_fill_ratio=excluded.archive_fill_ratio, rmsprop_g=excluded.rmsprop_g, local_exploration_i=excluded.local_exploration_i, updated_at=excluded.updated_at",
            params![
                row.run_id.as_str(), row.island_id.index() as i64, row.size as i64, row.generation as i64,
                row.best_score, row.mean_score, row.diversity, row.stagnation_steps as i64,
                row.archive_fill_ratio, row.rmsprop_g, row.local_exploration_i, row.updated_at.to_rfc3339(),
            ],
        )
    }

    /// Lists all persisted island state rows ordered by island index.
    pub fn list_islands(&self, run_id: &RunId) -> Result<Vec<IslandStateRow>> {
        self.query_vec(
            "SELECT run_id, island_id, size, generation, best_score, mean_score, diversity, stagnation_steps, archive_fill_ratio, rmsprop_g, local_exploration_i, updated_at FROM islands WHERE run_id = ?1 ORDER BY island_id ASC",
            params![run_id.as_str()],
            |r| Ok(IslandStateRow {
                run_id: RunId(r.get(0)?), island_id: IslandId::new(r.get::<_, i64>(1)? as usize),
                size: r.get::<_, i64>(2)? as usize, generation: r.get::<_, i64>(3)? as u64,
                best_score: r.get(4)?, mean_score: r.get(5)?, diversity: r.get(6)?,
                stagnation_steps: r.get::<_, i64>(7)? as u64, archive_fill_ratio: r.get(8)?,
                rmsprop_g: r.get(9)?, local_exploration_i: r.get(10)?, updated_at: parse_dt_sql(col_str(r, 11)?, 11)?,
            }),
        )
    }

    /// Upserts a MAP-Elites grid cell occupancy record.
    pub fn upsert_map_elite_cell(&self, row: &MapEliteCellRow) -> Result<()> {
        self.exec_cached(
            "INSERT INTO map_elites_cells (run_id, island_id, cell_key, candidate_id, score, features_json, updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7)
             ON CONFLICT(run_id, island_id, cell_key) DO UPDATE SET candidate_id=excluded.candidate_id, score=excluded.score, features_json=excluded.features_json, updated_at=excluded.updated_at",
            params![row.run_id.as_str(), row.island_id.index() as i64, row.cell_key, row.candidate_id.to_string(), row.score, serde_json::to_string(&row.features)?, row.updated_at.to_rfc3339()],
        )
    }

    /// Lists MAP-Elites cells for a run (optionally scoped to one island).
    pub fn list_map_elite_cells(
        &self,
        run_id: &RunId,
        island_id: Option<IslandId>,
    ) -> Result<Vec<MapEliteCellRow>> {
        let map = |r: &Row<'_>| {
            Ok(MapEliteCellRow {
                run_id: RunId(r.get(0)?),
                island_id: IslandId::new(r.get::<_, i64>(1)? as usize),
                cell_key: r.get(2)?,
                candidate_id: parse_cid_sql(col_str(r, 3)?, 3)?,
                score: r.get(4)?,
                features: json_map_sql(col_str(r, 5)?, 5)?,
                updated_at: parse_dt_sql(col_str(r, 6)?, 6)?,
            })
        };
        match island_id {
            Some(i) => self.query_vec("SELECT run_id, island_id, cell_key, candidate_id, score, features_json, updated_at FROM map_elites_cells WHERE run_id = ?1 AND island_id = ?2 ORDER BY score DESC", params![run_id.as_str(), i.index() as i64], map),
            None => self.query_vec("SELECT run_id, island_id, cell_key, candidate_id, score, features_json, updated_at FROM map_elites_cells WHERE run_id = ?1 ORDER BY island_id ASC, score DESC", params![run_id.as_str()], map),
        }
    }

    /// Replaces the persisted Pareto frontier rows for `(run_id, frontier_type)`.
    pub fn replace_pareto_frontier(
        &self,
        run_id: &RunId,
        frontier_type: &str,
        rows: &[ParetoRow],
    ) -> Result<()> {
        self.exec_cached(
            "DELETE FROM pareto_frontier WHERE run_id = ?1 AND frontier_type = ?2",
            params![run_id.as_str(), frontier_type],
        )?;
        let mut ins = self.conn.prepare_cached("INSERT INTO pareto_frontier (run_id, frontier_type, frontier_key, candidate_id, score, objective_values_json, updated_at) VALUES (?1,?2,?3,?4,?5,?6,?7)")?;
        for row in rows {
            ins.execute(params![
                run_id.as_str(),
                frontier_type,
                row.frontier_key,
                row.candidate_id.to_string(),
                row.score,
                serde_json::to_string(&row.objective_values)?,
                row.updated_at.to_rfc3339()
            ])?;
        }
        Ok(())
    }

    /// Lists Pareto frontier rows for `run_id` and optional `frontier_type`.
    pub fn list_pareto_frontier(
        &self,
        run_id: &RunId,
        frontier_type: Option<&str>,
    ) -> Result<Vec<ParetoRow>> {
        let map = |r: &Row<'_>| {
            Ok(ParetoRow {
                run_id: RunId(r.get(0)?),
                frontier_type: r.get(1)?,
                frontier_key: r.get(2)?,
                candidate_id: parse_cid_sql(col_str(r, 3)?, 3)?,
                score: r.get(4)?,
                objective_values: json_map_sql(col_str(r, 5)?, 5)?,
                updated_at: parse_dt_sql(col_str(r, 6)?, 6)?,
            })
        };
        match frontier_type {
            Some(ft) => self.query_vec("SELECT run_id, frontier_type, frontier_key, candidate_id, score, objective_values_json, updated_at FROM pareto_frontier WHERE run_id = ?1 AND frontier_type = ?2", params![run_id.as_str(), ft], map),
            None => self.query_vec("SELECT run_id, frontier_type, frontier_key, candidate_id, score, objective_values_json, updated_at FROM pareto_frontier WHERE run_id = ?1", params![run_id.as_str()], map),
        }
    }

    /// Upserts a named bandit scheduler (or e-process) JSON state blob.
    pub fn upsert_bandit_state(
        &self,
        run_id: &RunId,
        name: &str,
        state: &serde_json::Value,
    ) -> Result<()> {
        self.exec_cached(
            "INSERT INTO bandit_states (run_id, name, state_json, updated_at) VALUES (?1,?2,?3,?4) ON CONFLICT(run_id, name) DO UPDATE SET state_json=excluded.state_json, updated_at=excluded.updated_at",
            params![run_id.as_str(), name, serde_json::to_string(state)?, Utc::now().to_rfc3339()],
        )
    }

    /// Loads a named bandit scheduler JSON state blob.
    pub fn get_bandit_state(
        &self,
        run_id: &RunId,
        name: &str,
    ) -> Result<Option<serde_json::Value>> {
        self.query_opt(
            "SELECT state_json FROM bandit_states WHERE run_id = ?1 AND name = ?2",
            params![run_id.as_str(), name],
            |r| serde_json::from_str(col_str(r, 0)?).map_err(|e| sql_err(0, e)),
        )
    }

    /// Lists all named bandit state rows ordered by name ascending.
    pub fn list_bandit_states(&self, run_id: &RunId) -> Result<Vec<BanditStateRow>> {
        self.query_vec(
            "SELECT name, state_json, updated_at FROM bandit_states WHERE run_id = ?1 ORDER BY name ASC",
            params![run_id.as_str()],
            |r| Ok(BanditStateRow { name: r.get(0)?, state: serde_json::from_str(col_str(r, 1)?).map_err(|e| sql_err(1, e))?, updated_at: parse_dt_sql(col_str(r, 2)?, 2)? }),
        )
    }

    /// Inserts a distilled meta-reflection insight snapshot.
    pub fn insert_insight(&self, run_id: &RunId, ins: &InsightSnapshot) -> Result<()> {
        self.exec_cached(
            "INSERT INTO insights (run_id, iteration, summary, recommendations_json, avoid_patterns_json, promising_patterns_json, short_term_notes_json, long_term_notes_json, updated_at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
            params![
                run_id.as_str(), ins.iteration as i64, ins.summary, serde_json::to_string(&ins.recommendations)?,
                serde_json::to_string(&ins.avoid_patterns)?, serde_json::to_string(&ins.promising_patterns)?,
                serde_json::to_string(&ins.short_term_notes)?, serde_json::to_string(&ins.long_term_notes)?,
                ins.updated_at.to_rfc3339(),
            ],
        )
    }

    /// Lists insight history snapshots ordered newest first, bounded by `limit`.
    pub fn list_insights(&self, run_id: &RunId, limit: usize) -> Result<Vec<InsightHistoryRow>> {
        self.query_vec(
            "SELECT id, iteration, summary, recommendations_json, avoid_patterns_json, promising_patterns_json, short_term_notes_json, long_term_notes_json, updated_at FROM insights WHERE run_id = ?1 ORDER BY iteration DESC, id DESC LIMIT ?2",
            params![run_id.as_str(), limit.max(1) as i64],
            |r| Ok(InsightHistoryRow {
                id: r.get(0)?,
                insight: InsightSnapshot {
                    iteration: r.get::<_, i64>(1)?.max(0) as u64, summary: r.get(2)?,
                    recommendations: json_vec_sql(col_str(r, 3)?, 3)?, avoid_patterns: json_vec_sql(col_str(r, 4)?, 4)?,
                    promising_patterns: json_vec_sql(col_str(r, 5)?, 5)?, short_term_notes: json_vec_sql(col_str(r, 6)?, 6)?,
                    long_term_notes: json_vec_sql(col_str(r, 7)?, 7)?, updated_at: parse_dt_sql(col_str(r, 8)?, 8)?,
                },
            }),
        )
    }

    /// Returns the most recent insight snapshot for `run_id`.
    pub fn latest_insight(&self, run_id: &RunId) -> Result<Option<InsightSnapshot>> {
        Ok(self.list_insights(run_id, 1)?.pop().map(|r| r.insight))
    }

    /// Upserts a TPE/surrogate optimization trial record.
    pub fn upsert_tpe_trial(
        &self,
        run_id: &RunId,
        trial: &TpeTrial,
        cid: Option<CandidateId>,
    ) -> Result<()> {
        self.exec_cached(
            "INSERT INTO tpe_trials (run_id, trial_id, params_json, score, state, candidate_id, created_at) VALUES (?1,?2,?3,?4,?5,?6,?7)
             ON CONFLICT(run_id, trial_id) DO UPDATE SET params_json=excluded.params_json, score=excluded.score, state=excluded.state, candidate_id=excluded.candidate_id",
            params![run_id.as_str(), trial.trial_id as i64, serde_json::to_string(&trial.params)?, trial.score, enum_to_str(trial.state)?, cid.map(|c| c.to_string()), Utc::now().to_rfc3339()],
        )
    }

    /// Lists all TPE trials for `run_id` ordered by `trial_id ASC`.
    pub fn list_tpe_trials(&self, run_id: &RunId) -> Result<Vec<TpeTrial>> {
        self.query_vec(
            "SELECT trial_id, params_json, score, state FROM tpe_trials WHERE run_id = ?1 ORDER BY trial_id ASC",
            params![run_id.as_str()],
            |r| Ok(TpeTrial { trial_id: r.get::<_, i64>(0)? as u64, params: json_map_sql(col_str(r, 1)?, 1)?, score: r.get(2)?, state: enum_from_sql(col_str(r, 3)?, 3)? }),
        )
    }

    /// Inserts an evolved strategy policy record into history.
    pub fn insert_strategy(
        &self,
        run_id: &RunId,
        policy: &StrategyPolicy,
        window: Option<&WindowMetrics>,
    ) -> Result<()> {
        self.exec_cached(
            "INSERT INTO strategy_history (run_id, strategy_id, name, version, score, policy_json, window_json, created_at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![run_id.as_str(), policy.id, policy.name, policy.version as i64, policy.score, serde_json::to_string(policy)?, window.map(serde_json::to_string).transpose()?, Utc::now().to_rfc3339()],
        )
    }

    /// Lists strategy history records for `run_id` ordered by version ascending.
    pub fn list_strategies(&self, run_id: &RunId) -> Result<Vec<StrategyHistoryRow>> {
        self.query_vec(
            "SELECT policy_json, window_json, created_at FROM strategy_history WHERE run_id = ?1 ORDER BY version ASC, id ASC",
            params![run_id.as_str()],
            |r| Ok(StrategyHistoryRow {
                policy: serde_json::from_str(col_str(r, 0)?).map_err(|e| sql_err(0, e))?,
                window: col_opt_str(r, 1)?.map(serde_json::from_str).transpose().map_err(|e| sql_err(1, e))?,
                created_at: parse_dt_sql(col_str(r, 2)?, 2)?,
            }),
        )
    }

    /// Inserts or updates a forensic paradigm attempt in `paradigm_ledger`.
    pub fn insert_paradigm_attempt(&self, run_id: &RunId, attempt: &ParadigmAttempt) -> Result<()> {
        let search_mode = attempt.search_mode.map(enum_to_str).transpose()?;
        let status = enum_to_str(attempt.status)?;
        self.exec_cached(
            "INSERT INTO paradigm_ledger (id, run_id, paradigm, search_mode, hypothesis, candidate_id, status, baseline_score, achieved_score, bottleneck_delta, failure_reason, evidence_summary, created_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)
             ON CONFLICT(id) DO UPDATE SET paradigm=excluded.paradigm, search_mode=excluded.search_mode, hypothesis=excluded.hypothesis, candidate_id=excluded.candidate_id, status=excluded.status, baseline_score=excluded.baseline_score, achieved_score=excluded.achieved_score, bottleneck_delta=excluded.bottleneck_delta, failure_reason=excluded.failure_reason, evidence_summary=excluded.evidence_summary, created_at=excluded.created_at",
            params![
                attempt.id,
                run_id.as_str(),
                attempt.paradigm,
                search_mode,
                attempt.hypothesis,
                attempt.candidate_id,
                status,
                attempt.baseline_score,
                attempt.achieved_score,
                attempt.bottleneck_delta,
                attempt.failure_reason,
                attempt.evidence_summary,
                attempt.created_at.to_rfc3339(),
            ],
        )
    }

    /// Lists paradigm attempts for `run_id` ordered newest first, bounded by `limit`.
    pub fn list_paradigm_attempts(
        &self,
        run_id: &RunId,
        limit: usize,
    ) -> Result<Vec<ParadigmAttempt>> {
        if !self.has_paradigm_table || limit == 0 {
            return Ok(Vec::new());
        }
        self.query_vec(
            "SELECT id, run_id, paradigm, search_mode, hypothesis, candidate_id, status, baseline_score, achieved_score, bottleneck_delta, failure_reason, evidence_summary, created_at
             FROM paradigm_ledger WHERE run_id = ?1 ORDER BY created_at DESC, rowid DESC LIMIT ?2",
            params![run_id.as_str(), limit as i64],
            parse_paradigm_row,
        )
    }

    /// Lists refuted or abandoned paradigm attempts (Dead-End Ledger) newest first.
    pub fn list_dead_ends(&self, run_id: &RunId, limit: usize) -> Result<Vec<ParadigmAttempt>> {
        if !self.has_paradigm_table || limit == 0 {
            return Ok(Vec::new());
        }
        self.query_vec(
            "SELECT id, run_id, paradigm, search_mode, hypothesis, candidate_id, status, baseline_score, achieved_score, bottleneck_delta, failure_reason, evidence_summary, created_at
             FROM paradigm_ledger WHERE run_id = ?1 AND status IN ('refuted','abandoned') ORDER BY created_at DESC, rowid DESC LIMIT ?2",
            params![run_id.as_str(), limit as i64],
            parse_paradigm_row,
        )
    }

    /// Saves a JSON-serialized portfolio specialist item keyed by `(run_id, item_id)`.
    pub fn save_portfolio_specialist(
        &self,
        run_id: &RunId,
        item_id: &str,
        payload: &serde_json::Value,
    ) -> Result<()> {
        crate::storage::sqlite_synthesis::save_synthesis_item(
            &self.conn,
            "portfolio_specialists",
            run_id,
            item_id,
            payload,
        )
    }

    /// Synchronizes `portfolio_specialists` for `run_id` to exactly `items`, pruning evicted rows.
    pub fn sync_portfolio_specialists(
        &self,
        run_id: &RunId,
        items: &[(String, serde_json::Value)],
    ) -> Result<()> {
        crate::storage::sqlite_synthesis::sync_synthesis_table(
            &self.conn,
            "portfolio_specialists",
            run_id,
            items,
        )
    }

    /// Loads all persisted portfolio specialist rows for `run_id`.
    pub fn load_portfolio_specialists(
        &self,
        run_id: &RunId,
    ) -> Result<Vec<crate::storage::sqlite_synthesis::SynthesisItemRow>> {
        crate::storage::sqlite_synthesis::load_synthesis_items(
            &self.conn,
            "portfolio_specialists",
            run_id,
        )
    }

    /// Saves a JSON-serialized CEGIS counterexample archive item keyed by `(run_id, item_id)`.
    pub fn save_counterexample(
        &self,
        run_id: &RunId,
        item_id: &str,
        payload: &serde_json::Value,
    ) -> Result<()> {
        crate::storage::sqlite_synthesis::save_synthesis_item(
            &self.conn,
            "counterexample_archive",
            run_id,
            item_id,
            payload,
        )
    }

    /// Synchronizes `counterexample_archive` for `run_id` to exactly `items`, pruning evicted rows.
    pub fn sync_counterexamples(
        &self,
        run_id: &RunId,
        items: &[(String, serde_json::Value)],
    ) -> Result<()> {
        crate::storage::sqlite_synthesis::sync_synthesis_table(
            &self.conn,
            "counterexample_archive",
            run_id,
            items,
        )
    }

    /// Loads all persisted CEGIS counterexample rows for `run_id`.
    pub fn load_counterexamples(
        &self,
        run_id: &RunId,
    ) -> Result<Vec<crate::storage::sqlite_synthesis::SynthesisItemRow>> {
        crate::storage::sqlite_synthesis::load_synthesis_items(
            &self.conn,
            "counterexample_archive",
            run_id,
        )
    }

    /// Saves a JSON-serialized verified primitive item keyed by `(run_id, item_id)`.
    pub fn save_verified_primitive(
        &self,
        run_id: &RunId,
        item_id: &str,
        payload: &serde_json::Value,
    ) -> Result<()> {
        crate::storage::sqlite_synthesis::save_synthesis_item(
            &self.conn,
            "verified_primitives",
            run_id,
            item_id,
            payload,
        )
    }

    /// Synchronizes `verified_primitives` for `run_id` to exactly `items`, pruning evicted rows.
    pub fn sync_verified_primitives(
        &self,
        run_id: &RunId,
        items: &[(String, serde_json::Value)],
    ) -> Result<()> {
        crate::storage::sqlite_synthesis::sync_synthesis_table(
            &self.conn,
            "verified_primitives",
            run_id,
            items,
        )
    }

    /// Loads all persisted verified primitive rows for `run_id`.
    pub fn load_verified_primitives(
        &self,
        run_id: &RunId,
    ) -> Result<Vec<crate::storage::sqlite_synthesis::SynthesisItemRow>> {
        crate::storage::sqlite_synthesis::load_synthesis_items(
            &self.conn,
            "verified_primitives",
            run_id,
        )
    }

    /// Captures all SQLite rows belonging to `run_id` in one consistent read transaction.
    pub fn export_full_run_snapshot(
        &self,
        run_id: &RunId,
        blobs: Option<&BlobStore>,
    ) -> Result<FullRunSnapshot> {
        let own_tx = self.conn.is_autocommit();
        if own_tx {
            self.conn.execute("BEGIN DEFERRED", [])?;
        }
        let res = (|| -> Result<FullRunSnapshot> {
            let run_row = self
                .get_run(run_id)?
                .ok_or_else(|| BrachisError::NotFound(format!("run {run_id} not found")))?;
            let programs = self.list_candidates_for_run(run_id, blobs)?;
            let measurements = self.query_vec(
                "SELECT candidate_id, tier, status, primary_score, duration_ms, runtime_ms, cost_usd, scalar_scores_json, per_task_scores_json, sample_stats_json, artifacts_json, evidence_blob_hash, error_message, evaluated_at FROM measurements WHERE run_id = ?1 ORDER BY id ASC",
                params![run_id.as_str()],
                |r| {
                    Ok(MeasurementSnapshotRow {
                        candidate_id: parse_cid_sql(col_str(r, 0)?, 0)?,
                        tier: r.get(1)?,
                        status: r.get(2)?,
                        primary_score: r.get(3)?,
                        duration_ms: r.get::<_, i64>(4)?.max(0) as u64,
                        runtime_ms: r.get(5)?,
                        cost_usd: r.get(6)?,
                        scalar_scores_json: r.get(7)?,
                        per_task_scores_json: r.get(8)?,
                        sample_stats_json: r.get(9)?,
                        artifacts_json: r.get(10)?,
                        evidence_blob_hash: r.get(11)?,
                        error_message: r.get(12)?,
                        evaluated_at: parse_dt_sql(col_str(r, 13)?, 13)?,
                    })
                },
            )?;
            let islands = self.list_islands(run_id)?;
            let map_elites = self.list_map_elite_cells(run_id, None)?;
            let pareto_frontier = self.list_pareto_frontier(run_id, None)?;
            let bandit_states = self.list_bandit_states(run_id)?;
            let tpe_trials = self.query_vec(
                "SELECT trial_id, params_json, score, state, candidate_id, created_at FROM tpe_trials WHERE run_id = ?1 ORDER BY trial_id ASC",
                params![run_id.as_str()],
                |r| {
                    Ok(TpeTrialSnapshotRow {
                        trial: TpeTrial {
                            trial_id: r.get::<_, i64>(0)? as u64,
                            params: json_map_sql(col_str(r, 1)?, 1)?,
                            score: r.get(2)?,
                            state: enum_from_sql(col_str(r, 3)?, 3)?,
                        },
                        candidate_id: col_opt_str(r, 4)?
                            .map(|s| parse_cid_sql(s, 4))
                            .transpose()?,
                        created_at: parse_dt_sql(col_str(r, 5)?, 5)?,
                    })
                },
            )?;
            let portfolio_specialists = self.load_portfolio_specialists(run_id)?;
            let counterexample_archive = self.load_counterexamples(run_id)?;
            let verified_primitives = self.load_verified_primitives(run_id)?;
            let insights = self.query_vec(
                "SELECT iteration, summary, recommendations_json, avoid_patterns_json, promising_patterns_json, short_term_notes_json, long_term_notes_json, updated_at FROM insights WHERE run_id = ?1 ORDER BY id ASC",
                params![run_id.as_str()],
                |r| {
                    Ok(InsightSnapshot {
                        iteration: r.get::<_, i64>(0)?.max(0) as u64,
                        summary: r.get(1)?,
                        recommendations: json_vec_sql(col_str(r, 2)?, 2)?,
                        avoid_patterns: json_vec_sql(col_str(r, 3)?, 3)?,
                        promising_patterns: json_vec_sql(col_str(r, 4)?, 4)?,
                        short_term_notes: json_vec_sql(col_str(r, 5)?, 5)?,
                        long_term_notes: json_vec_sql(col_str(r, 6)?, 6)?,
                        updated_at: parse_dt_sql(col_str(r, 7)?, 7)?,
                    })
                },
            )?;
            let strategies = self.list_strategies(run_id)?;
            let paradigm_attempts = if self.has_paradigm_table {
                self.query_vec(
                    "SELECT id, run_id, paradigm, search_mode, hypothesis, candidate_id, status, baseline_score, achieved_score, bottleneck_delta, failure_reason, evidence_summary, created_at FROM paradigm_ledger WHERE run_id = ?1 ORDER BY rowid ASC",
                    params![run_id.as_str()],
                    parse_paradigm_row,
                )?
            } else {
                Vec::new()
            };
            let git_accepted_oid = run_row
                .git_accepted_oid
                .as_ref()
                .map(|oid| oid.as_str().to_owned());
            let tpe_trial_metadata =
                crate::storage::sqlite_external::list_tpe_trial_metadata(&self.conn, run_id)?;
            let export_receipts =
                crate::storage::sqlite_external::list_export_receipts(&self.conn, run_id)?;
            let request_receipts =
                crate::storage::sqlite_ledger::list_request_receipts(&self.conn, run_id)?;
            let evaluation_attempts =
                crate::storage::sqlite_ledger::list_evaluation_attempts(&self.conn, run_id)?;
            let measurement_reviews =
                crate::storage::sqlite_ledger::list_measurement_reviews(&self.conn, run_id)?;
            let outbox = crate::storage::sqlite_ledger::list_all_outbox(&self.conn, run_id)?;
            let usage_events =
                crate::storage::sqlite_ledger::list_usage_events(&self.conn, run_id)?;
            Ok(FullRunSnapshot {
                run_row,
                programs,
                measurements,
                islands,
                map_elites,
                pareto_frontier,
                bandit_states,
                tpe_trials,
                portfolio_specialists,
                counterexample_archive,
                verified_primitives,
                git_accepted_oid,
                insights,
                strategies,
                paradigm_attempts,
                tpe_trial_metadata,
                export_receipts,
                request_receipts,
                evaluation_attempts,
                measurement_reviews,
                outbox,
                usage_events,
            })
        })();
        if own_tx {
            match res {
                Ok(snap) => {
                    self.commit()?;
                    Ok(snap)
                }
                Err(err) => {
                    self.rollback();
                    Err(err)
                }
            }
        } else {
            res
        }
    }

    /// Atomically replaces all SQLite rows for `run_id` from `snapshot` in one write transaction.
    pub fn restore_full_run_snapshot(
        &self,
        run_id: &RunId,
        snapshot: &FullRunSnapshot,
        blobs: Option<&BlobStore>,
    ) -> Result<()> {
        if snapshot.run_row.id != *run_id {
            return Err(BrachisError::Validation(format!(
                "snapshot run_id '{}' does not match target run '{}'",
                snapshot.run_row.id, run_id
            )));
        }
        let rid = run_id.as_str();
        let own_tx = self.conn.is_autocommit();
        if own_tx {
            self.begin_immediate()?;
        }
        let res = (|| -> Result<()> {
            for table in [
                "portfolio_specialists",
                "counterexample_archive",
                "verified_primitives",
                "paradigm_ledger",
                "strategy_history",
                "tpe_trials",
                "insights",
                "bandit_states",
                "pareto_frontier",
                "map_elites_cells",
                "islands",
                "measurements",
                "candidates",
            ] {
                if table_exists(&self.conn, table)? {
                    let sql = format!("DELETE FROM {table} WHERE run_id = ?1");
                    self.conn.prepare_cached(&sql)?.execute(params![rid])?;
                }
            }
            let mut run_row = snapshot.run_row.clone();
            if snapshot.git_accepted_oid.is_some() {
                run_row.git_accepted_oid = snapshot.git_accepted_oid.clone().map(GitOid::new);
            }
            self.upsert_run(&run_row)?;
            for prog in &snapshot.programs {
                self.upsert_candidate(prog, blobs)?;
            }
            {
                let mut ins = self.conn.prepare_cached(
                    "INSERT INTO measurements (run_id, candidate_id, tier, status, primary_score, duration_ms, runtime_ms, cost_usd, scalar_scores_json, per_task_scores_json, sample_stats_json, artifacts_json, evidence_blob_hash, error_message, evaluated_at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",
                )?;
                for m in &snapshot.measurements {
                    ins.execute(params![
                        rid,
                        m.candidate_id.to_string(),
                        m.tier,
                        m.status,
                        m.primary_score,
                        m.duration_ms as i64,
                        m.runtime_ms,
                        m.cost_usd,
                        m.scalar_scores_json,
                        m.per_task_scores_json,
                        m.sample_stats_json,
                        m.artifacts_json,
                        m.evidence_blob_hash,
                        m.error_message,
                        m.evaluated_at.to_rfc3339(),
                    ])?;
                }
            }
            for island in &snapshot.islands {
                self.upsert_island(island)?;
            }
            for cell in &snapshot.map_elites {
                self.upsert_map_elite_cell(cell)?;
            }
            {
                let mut ins = self.conn.prepare_cached(
                    "INSERT INTO pareto_frontier (run_id, frontier_type, frontier_key, candidate_id, score, objective_values_json, updated_at) VALUES (?1,?2,?3,?4,?5,?6,?7)",
                )?;
                for row in &snapshot.pareto_frontier {
                    ins.execute(params![
                        rid,
                        row.frontier_type,
                        row.frontier_key,
                        row.candidate_id.to_string(),
                        row.score,
                        serde_json::to_string(&row.objective_values)?,
                        row.updated_at.to_rfc3339(),
                    ])?;
                }
            }
            {
                let mut ins = self.conn.prepare_cached(
                    "INSERT INTO bandit_states (run_id, name, state_json, updated_at) VALUES (?1,?2,?3,?4)",
                )?;
                for row in &snapshot.bandit_states {
                    ins.execute(params![
                        rid,
                        row.name,
                        serde_json::to_string(&row.state)?,
                        row.updated_at.to_rfc3339(),
                    ])?;
                }
            }
            {
                let mut ins = self.conn.prepare_cached(
                    "INSERT INTO tpe_trials (run_id, trial_id, params_json, score, state, candidate_id, created_at) VALUES (?1,?2,?3,?4,?5,?6,?7)",
                )?;
                for row in &snapshot.tpe_trials {
                    ins.execute(params![
                        rid,
                        row.trial.trial_id as i64,
                        serde_json::to_string(&row.trial.params)?,
                        row.trial.score,
                        enum_to_str(row.trial.state)?,
                        row.candidate_id.map(|c| c.to_string()),
                        row.created_at.to_rfc3339(),
                    ])?;
                }
            }
            for ins in &snapshot.insights {
                self.insert_insight(run_id, ins)?;
            }
            {
                let mut ins = self.conn.prepare_cached(
                    "INSERT INTO strategy_history (run_id, strategy_id, name, version, score, policy_json, window_json, created_at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
                )?;
                for row in &snapshot.strategies {
                    ins.execute(params![
                        rid,
                        row.policy.id,
                        row.policy.name,
                        row.policy.version as i64,
                        row.policy.score,
                        serde_json::to_string(&row.policy)?,
                        row.window.as_ref().map(serde_json::to_string).transpose()?,
                        row.created_at.to_rfc3339(),
                    ])?;
                }
            }
            if self.has_paradigm_table {
                for attempt in &snapshot.paradigm_attempts {
                    self.insert_paradigm_attempt(run_id, attempt)?;
                }
            }
            for (table, items) in [
                ("portfolio_specialists", &snapshot.portfolio_specialists),
                ("counterexample_archive", &snapshot.counterexample_archive),
                ("verified_primitives", &snapshot.verified_primitives),
            ] {
                if table_exists(&self.conn, table)? {
                    let sql = format!(
                        "INSERT INTO {table} (run_id, item_id, payload_json, updated_at) VALUES (?1, ?2, ?3, ?4)"
                    );
                    let mut ins = self.conn.prepare_cached(&sql)?;
                    for item in items {
                        ins.execute(params![
                            rid,
                            item.item_id,
                            serde_json::to_string(&item.payload)?,
                            item.updated_at.to_rfc3339(),
                        ])?;
                    }
                }
            }
            crate::storage::sqlite_ledger::restore_protocol_tables_for_snapshot(
                &self.conn, run_id, snapshot,
            )?;
            Ok(())
        })();
        if own_tx {
            match res {
                Ok(()) => {
                    self.commit()?;
                    Ok(())
                }
                Err(err) => {
                    self.rollback();
                    Err(err)
                }
            }
        } else {
            res
        }
    }

    /// Atomically purges a run and all dependent child rows so `if_exists = Reset` starts clean.
    pub fn purge_run(&self, run_id: &RunId) -> Result<()> {
        let rid = run_id.as_str();
        self.begin_immediate()?;
        let res = (|| -> Result<()> {
            for table in [
                "portfolio_specialists",
                "counterexample_archive",
                "verified_primitives",
                "paradigm_ledger",
                "strategy_history",
                "tpe_trials",
                "insights",
                "bandit_states",
                "pareto_frontier",
                "map_elites_cells",
                "islands",
                "measurements",
                "candidates",
            ] {
                let exists: Option<String> = self
                    .conn
                    .prepare_cached(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name = ?1",
                    )?
                    .query_row(params![table], |r| r.get(0))
                    .ok();
                if exists.is_some() {
                    let sql = format!("DELETE FROM {table} WHERE run_id = ?1");
                    self.conn.prepare_cached(&sql)?.execute(params![rid])?;
                }
            }
            self.conn
                .prepare_cached("DELETE FROM runs WHERE id = ?1")?
                .execute(params![rid])?;
            Ok(())
        })();
        match res {
            Ok(()) => {
                self.commit()?;
                Ok(())
            }
            Err(err) => {
                self.rollback();
                Err(err)
            }
        }
    }

    /// Returns core table names sorted alphabetically (useful for diagnostics and tests).
    pub fn table_names(&self) -> Result<Vec<String>> {
        self.query_vec("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name", [], |r| r.get(0))
    }
}

fn parse_run_row(r: &Row<'_>) -> rusqlite::Result<RunRecord> {
    Ok(RunRecord {
        id: RunId(r.get(0)?),
        name: r.get(1)?,
        preset: r.get(2)?,
        status: r.get(3)?,
        config: serde_json::from_str(col_str(r, 4)?).map_err(|e| sql_err(4, e))?,
        workspace_dir: r.get(5)?,
        baseline_score: r.get(6)?,
        best_score: r.get(7)?,
        best_candidate_id: col_opt_str(r, 8)?
            .map(|s| parse_cid_sql(s, 8))
            .transpose()?,
        iteration: r.get::<_, i64>(9)? as u64,
        max_iterations: r.get::<_, i64>(10)? as u64,
        total_evaluations: r.get::<_, i64>(11)? as u64,
        accepted_count: r.get::<_, i64>(12)? as u64,
        rejected_count: r.get::<_, i64>(13)? as u64,
        stagnation_steps: r.get::<_, i64>(14)? as u64,
        total_cost_usd: r.get(15)?,
        git_accepted_oid: r.get::<_, Option<String>>(16)?.map(GitOid::new),
        created_at: parse_dt_sql(col_str(r, 17)?, 17)?,
        updated_at: parse_dt_sql(col_str(r, 18)?, 18)?,
    })
}

fn parse_candidate_row(
    r: &Row<'_>,
    blobs: Option<&BlobStore>,
    has_payload_cols: bool,
) -> rusqlite::Result<Program> {
    let code = match (col_opt_str(r, 7)?, col_opt_str(r, 8)?, blobs) {
        (Some(s), _, _) => s.to_owned(),
        (None, Some(h), Some(b)) => b
            .get_str(h)
            .map_err(|e| sql_err(8, std::io::Error::other(e.to_string())))?,
        _ => String::new(),
    };
    let payload: CandidatePayload = if has_payload_cols {
        let raw = match (col_opt_str(r, 20)?, col_opt_str(r, 21)?, blobs) {
            (Some(s), _, _) => Some(s.to_owned()),
            (None, Some(h), Some(b)) => Some(
                b.get_str(h)
                    .map_err(|e| sql_err(21, std::io::Error::other(e.to_string())))?,
            ),
            _ => None,
        };
        match raw {
            Some(s) if !s.is_empty() => serde_json::from_str(&s).map_err(|e| sql_err(20, e))?,
            _ => CandidatePayload::default(),
        }
    } else {
        CandidatePayload::default()
    };
    let mut eval_report: Option<EvalReport> = col_opt_str(r, 14)?
        .map(serde_json::from_str)
        .transpose()
        .map_err(|e| sql_err(14, e))?;
    if let Some(ref mut rep) = eval_report {
        if rep.measurements.phase_breakdown_ms.is_empty() && !payload.phase_breakdown_ms.is_empty()
        {
            rep.measurements.phase_breakdown_ms = payload.phase_breakdown_ms;
        }
        if rep.measurements.compile_tax_ms.is_none() && payload.compile_tax_ms.is_some() {
            rep.measurements.compile_tax_ms = payload.compile_tax_ms;
        }
    }
    Ok(Program {
        id: parse_cid_sql(col_str(r, 0)?, 0)?,
        run_id: RunId(r.get(1)?),
        parent_id: col_opt_str(r, 2)?
            .map(|s| parse_cid_sql(s, 2))
            .transpose()?,
        secondary_parent_ids: json_vec_sql(col_str(r, 3)?, 3)?,
        island_id: IslandId::new(r.get::<_, i64>(4)? as usize),
        generation: r.get::<_, i64>(5)? as u64,
        iteration_found: r.get::<_, i64>(6)? as u64,
        code,
        language: r.get(9)?,
        code_hash: r.get(10)?,
        git_oid: r.get::<_, Option<String>>(11)?.map(GitOid::new),
        metrics: json_map_sql(col_str(r, 12)?, 12)?,
        features: json_map_sql(col_str(r, 13)?, 13)?,
        eval_report,
        variation_op: col_opt_str(r, 15)?
            .map(|s| enum_from_sql(s, 15))
            .transpose()?,
        migrant: r.get::<_, i64>(16)? != 0,
        offspring_count: r.get::<_, i64>(17)? as u64,
        candidate_files: payload.candidate_files,
        entrypoint_path: payload.entrypoint_path,
        paradigm: payload.paradigm,
        search_mode: payload.search_mode,
        branch_index: payload.branch_index,
        acceptance: payload.acceptance,
        tokens_used: payload.tokens_used,
        changes_description: payload.changes_description,
        tpe_params: payload.tpe_params,
        migrated_from_island: payload.migrated_from_island,
        migration_reason: payload.migration_reason,
        metadata: json_map_sql(col_str(r, 18)?, 18)?,
        created_at: parse_dt_sql(col_str(r, 19)?, 19)?,
    })
}

fn parse_paradigm_row(r: &Row<'_>) -> rusqlite::Result<ParadigmAttempt> {
    Ok(ParadigmAttempt {
        id: r.get(0)?,
        run_id: r.get(1)?,
        paradigm: r.get(2)?,
        search_mode: col_opt_str(r, 3)?
            .map(|s| enum_from_sql::<SearchMode>(s, 3))
            .transpose()?,
        hypothesis: r.get(4)?,
        candidate_id: r.get(5)?,
        status: enum_from_sql::<ParadigmStatus>(col_str(r, 6)?, 6)?,
        baseline_score: r.get(7)?,
        achieved_score: r.get(8)?,
        bottleneck_delta: r.get(9)?,
        failure_reason: r.get(10)?,
        evidence_summary: r.get(11)?,
        created_at: parse_dt_sql(col_str(r, 12)?, 12)?,
    })
}

fn inspect_candidate_col_flags(conn: &Connection) -> Result<(bool, bool, bool)> {
    let mut stmt = conn.prepare("PRAGMA table_info(candidates)")?;
    let mut rows = stmt.query([])?;
    let (mut accepted, mut pjson, mut pblob) = (false, false, false);
    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;
        match name.as_str() {
            "accepted" => accepted = true,
            "candidate_payload_json" => pjson = true,
            "candidate_payload_blob_hash" => pblob = true,
            _ => {}
        }
    }
    Ok((accepted, pjson, pblob))
}

fn inspect_candidate_cols(conn: &Connection) -> Result<(bool, bool)> {
    let (accepted, pjson, pblob) = inspect_candidate_col_flags(conn)?;
    Ok((accepted, pjson && pblob))
}

fn table_exists(conn: &Connection, table_name: &str) -> Result<bool> {
    let found: Option<String> = conn
        .query_row(
            "SELECT name FROM sqlite_master WHERE type='table' AND name = ?1",
            params![table_name],
            |r| r.get(0),
        )
        .optional()?;
    Ok(found.is_some())
}

fn sql_err(col: usize, e: impl std::error::Error + Send + Sync + 'static) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(col, rusqlite::types::Type::Text, Box::new(e))
}
fn col_str<'a>(r: &'a Row<'_>, c: usize) -> rusqlite::Result<&'a str> {
    r.get_ref(c)?.as_str().map_err(|e| sql_err(c, e))
}
fn col_opt_str<'a>(r: &'a Row<'_>, c: usize) -> rusqlite::Result<Option<&'a str>> {
    match r.get_ref(c)? {
        ValueRef::Null => Ok(None),
        v => v.as_str().map(Some).map_err(|e| sql_err(c, e)),
    }
}
fn json_map_sql<V: for<'de> Deserialize<'de>>(
    s: &str,
    c: usize,
) -> rusqlite::Result<BTreeMap<String, V>> {
    if s == "{}" {
        Ok(BTreeMap::new())
    } else {
        serde_json::from_str(s).map_err(|e| sql_err(c, e))
    }
}
fn json_vec_sql<T: for<'de> Deserialize<'de>>(s: &str, c: usize) -> rusqlite::Result<Vec<T>> {
    if s == "[]" {
        Ok(Vec::new())
    } else {
        serde_json::from_str(s).map_err(|e| sql_err(c, e))
    }
}
fn parse_cid_sql(s: &str, c: usize) -> rusqlite::Result<CandidateId> {
    s.parse().map_err(|e| sql_err(c, e))
}
fn parse_dt_sql(s: &str, c: usize) -> rusqlite::Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.with_timezone(&Utc))
        .map_err(|e| sql_err(c, e))
}
fn enum_to_str<T: Serialize>(value: T) -> Result<String> {
    let raw = serde_json::to_string(&value)?;
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        if !raw[1..raw.len() - 1].contains('\\') {
            Ok(raw[1..raw.len() - 1].to_owned())
        } else {
            Ok(serde_json::from_str(&raw)?)
        }
    } else {
        Err(BrachisError::Internal(format!(
            "expected string enum encoding, got {raw}"
        )))
    }
}
fn finite_f64_map(map: &BTreeMap<String, f64>) -> BTreeMap<&str, f64> {
    map.iter()
        .filter(|(_, v)| v.is_finite())
        .map(|(k, &v)| (k.as_str(), v))
        .collect()
}

fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// Strips non-finite IEEE-754 floats before JSON serialization so `BTreeMap<String, f64>`
/// and `SampleStats` fields never encode as JSON `null` and break SQLite/ledger deserialization.
pub(crate) fn sanitize_eval_report_for_json(rep: &EvalReport) -> EvalReport {
    let mut out = rep.clone();
    out.primary_score = out.primary_score.filter(|s| s.is_finite());
    out.measurements.scalar_scores.retain(|_, v| v.is_finite());
    out.measurements
        .per_task_scores
        .retain(|_, v| v.is_finite());
    out.measurements
        .phase_breakdown_ms
        .retain(|_, v| v.is_finite());
    out.measurements.compile_tax_ms = out.measurements.compile_tax_ms.filter(|v| v.is_finite());
    out.measurements.runtime_ms = out.measurements.runtime_ms.filter(|v| v.is_finite());
    out.measurements.cost_usd = out.measurements.cost_usd.filter(|v| v.is_finite());
    for stats in out.measurements.sample_stats.values_mut() {
        stats.mean = finite_or_zero(stats.mean);
        stats.median = finite_or_zero(stats.median);
        stats.std_dev = finite_or_zero(stats.std_dev);
        stats.min = finite_or_zero(stats.min);
        stats.max = finite_or_zero(stats.max);
        stats.mad = finite_or_zero(stats.mad);
        stats.iqr = finite_or_zero(stats.iqr);
        stats.p95 = finite_or_zero(stats.p95);
        stats.samples.retain(|v| v.is_finite());
    }
    if out
        .integrity
        .null_model_delta
        .is_some_and(|v| !v.is_finite())
    {
        out.status = crate::model::EvalStatus::Rejected;
    }
    out.integrity.null_model_delta = out.integrity.null_model_delta.filter(|v| v.is_finite());
    out
}

/// Strips non-finite IEEE-754 floats from a [`Program`] before JSON ledger serialization.
pub(crate) fn sanitize_program_for_json(prog: &Program) -> Program {
    let mut out = prog.clone();
    out.metrics.retain(|_, v| v.is_finite());
    out.features.retain(|_, v| v.is_finite());
    out.eval_report = out.eval_report.as_ref().map(sanitize_eval_report_for_json);
    out
}

fn enum_from_sql<T: for<'de> Deserialize<'de>>(s: &str, c: usize) -> rusqlite::Result<T> {
    T::deserialize(serde::de::value::StrDeserializer::<serde::de::value::Error>::new(s))
        .map_err(|e| sql_err(c, e))
}
