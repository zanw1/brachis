//! Single-writer persistence actor keeping WAL SQLite, buffered JSONL ledger, and SSE subscribers aligned.

use std::any::Any;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use async_trait::async_trait;
use chrono::Utc;
use serde::Serialize;
use tokio::sync::{broadcast, mpsc, oneshot};

use crate::error::{BrachisError, Result};
use crate::model::{
    CandidateId, EvalReport, EventSeq, GitOid, InsightSnapshot, IslandId, LedgerEvent,
    MigrationMove, ParadigmAttempt, Program, RunId, StrategyPolicy, TpeTrial, WindowMetrics,
};
use crate::storage::blobs::BlobStore;
use crate::storage::ledger::{JsonlLedger, RunLedgerWriter, event_kinds};
use crate::storage::sqlite::{
    BanditStateRow, CandidateQuery, FullRunSnapshot, InsightHistoryRow, IslandStateRow,
    MapEliteCellRow, MeasurementDetailRow, ParetoRow, RunRecord, SqliteStore, StrategyHistoryRow,
};
use crate::storage::sqlite_ledger::{EvaluationAttemptRow, RequestReceiptRow};
use crate::traits::ForensicLedger;

/// Atomic receipt template committed inside the same SQLite transaction as `CandidateCommitBundle` (`R05`).
#[derive(Debug, Clone)]
pub struct PendingReceiptCommit {
    pub request_id: String,
    pub caller_id: Option<String>,
    pub request_hash: String,
    pub response_template: serde_json::Value,
}

/// Optional protocol-ledger settlement committed atomically inside `CandidateCommitBundle` (`Section 2.3`, `R05`).
#[derive(Debug, Clone, Default)]
pub struct LedgerSettlementCommit {
    pub expected_revision: Option<u64>,
    pub attempt_row: Option<EvaluationAttemptRow>,
    pub evidence_hash: Option<String>,
    pub measurement_id: Option<String>,
    pub receipt_id_for_attempt: Option<String>,
    pub event_type: Option<String>,
    pub event_object_id: Option<String>,
    pub event_payload: Option<serde_json::Value>,
    pub request_receipt: Option<PendingReceiptCommit>,
}

/// Detailed transaction commit receipt returned by [`PersistenceHandle::commit_bundle_detailed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleCommitReceipt {
    pub ledger_seq: EventSeq,
    pub committed_revision: u64,
    pub run_event_seq: u64,
}

/// Event broadcast to live UI / SSE subscribers after atomic persistence.
#[derive(Debug, Clone)]
pub struct PersistenceEvent {
    pub seq: EventSeq,
    pub event: LedgerEvent,
}

/// Configuration for spawning a [`PersistenceHandle`].
#[derive(Debug, Clone)]
pub struct PersistenceConfig {
    pub state_dir: PathBuf,
    pub db_path: PathBuf,
    pub channel_capacity: usize,
    pub broadcast_capacity: usize,
    pub fsync_ledger: bool,
}

impl PersistenceConfig {
    /// Builds default persistence paths under `state_dir`.
    #[must_use]
    pub fn from_state_dir(state_dir: impl Into<PathBuf>) -> Self {
        let state_dir = state_dir.into();
        let db_path = state_dir.join("brachis.db");
        Self {
            state_dir,
            db_path,
            channel_capacity: 1024,
            broadcast_capacity: 1024,
            fsync_ledger: false,
        }
    }

    /// Builds persistence paths from [`crate::config::EvolutionConfig`], honoring `database.db_path`.
    #[must_use]
    pub fn from_evolution_config(config: &crate::config::EvolutionConfig) -> Self {
        let db_path = config
            .database
            .db_path
            .clone()
            .unwrap_or_else(|| config.state_dir.join("brachis.db"));
        Self {
            state_dir: config.state_dir.clone(),
            db_path,
            channel_capacity: 1024,
            broadcast_capacity: 1024,
            fsync_ledger: false,
        }
    }
}

/// Migrated clone persisted atomically alongside the originating evaluation.
#[derive(Debug, Clone)]
pub struct PersistedMigrant {
    pub program: Program,
    pub map_elite_cell: Option<MapEliteCellRow>,
    pub move_record: MigrationMove,
}

/// Optional atomic full-table synchronization snapshots for the 3 synthesis SQLite tables.
/// `None` leaves the table untouched; `Some(rows)` replaces all rows for the run atomically.
#[derive(Debug, Clone, Default)]
pub struct SynthesisTableSync {
    pub portfolio_specialists: Option<Vec<(String, serde_json::Value)>>,
    pub counterexamples: Option<Vec<(String, serde_json::Value)>>,
    pub verified_primitives: Option<Vec<(String, serde_json::Value)>>,
}

/// Atomic bundle committing a candidate and all derived evaluation side-effects in one SQLite transaction.
#[derive(Debug, Clone)]
pub struct CandidateCommitBundle {
    pub run_id: RunId,
    pub program: Program,
    pub measurement: Option<EvalReport>,
    pub map_elite_cell: Option<MapEliteCellRow>,
    pub run_update: Option<RunRecord>,
    pub parent_offspring_increment: Option<CandidateId>,
    pub islands: Vec<IslandStateRow>,
    pub bandit_states: Vec<(String, serde_json::Value)>,
    pub pareto_update: Option<(String, Vec<ParetoRow>)>,
    pub tpe_trial_update: Option<(TpeTrial, Option<CandidateId>)>,
    pub migrated_programs: Vec<PersistedMigrant>,
    pub promoted_payload: Option<serde_json::Value>,
    /// Optional incremental portfolio specialist upserts `(item_id, json_payload)`.
    pub portfolio_specialists: Vec<(String, serde_json::Value)>,
    /// Optional incremental CEGIS counterexample upserts `(item_id, json_payload)`.
    pub counterexamples: Vec<(String, serde_json::Value)>,
    /// Optional incremental verified primitive upserts `(item_id, json_payload)`.
    pub verified_primitives: Vec<(String, serde_json::Value)>,
    /// Optional full-table atomic sync snapshots pruning evicted rows.
    pub synthesis_sync: SynthesisTableSync,
    /// Optional candidate ID whose persisted `sample_stats` and `paired_baseline_samples`
    /// must be cleared atomically after an anchor drift recalibration.
    pub cleared_sample_stats_candidate_id: Option<CandidateId>,
    /// Optional single-transaction protocol attempt/event/receipt settlement (`Plan 03 Section 2.3`, `R05`).
    pub ledger_settlement: Option<LedgerSettlementCommit>,
}

impl CandidateCommitBundle {
    /// Creates a minimal commit bundle with empty auxiliary update lists.
    #[must_use]
    pub fn minimal(
        run_id: RunId,
        program: Program,
        measurement: Option<EvalReport>,
        map_elite_cell: Option<MapEliteCellRow>,
        run_update: Option<RunRecord>,
    ) -> Self {
        Self {
            run_id,
            program,
            measurement,
            map_elite_cell,
            run_update,
            parent_offspring_increment: None,
            islands: Vec::new(),
            bandit_states: Vec::new(),
            pareto_update: None,
            tpe_trial_update: None,
            migrated_programs: Vec::new(),
            promoted_payload: None,
            portfolio_specialists: Vec::new(),
            counterexamples: Vec::new(),
            verified_primitives: Vec::new(),
            synthesis_sync: SynthesisTableSync::default(),
            cleared_sample_stats_candidate_id: None,
            ledger_settlement: None,
        }
    }
}

enum WriteOp {
    Run(Box<RunRecord>),
    Candidate(Box<Program>),
    Measurement(RunId, Box<EvalReport>),
    Island(IslandStateRow),
    MapElite(MapEliteCellRow),
    Pareto(RunId, String, Vec<ParetoRow>),
    Bandit(RunId, String, serde_json::Value),
    Insight(RunId, InsightSnapshot),
    TpeTrial(RunId, TpeTrial, Option<CandidateId>),
    Strategy(RunId, StrategyPolicy, Option<WindowMetrics>),
    ParadigmAttempt(RunId, Box<ParadigmAttempt>),
    PortfolioSpecialist(RunId, String, serde_json::Value),
    Counterexample(RunId, String, serde_json::Value),
    VerifiedPrimitive(RunId, String, serde_json::Value),
    SyncPortfolioSpecialists(RunId, Vec<(String, serde_json::Value)>),
    SyncCounterexamples(RunId, Vec<(String, serde_json::Value)>),
    SyncVerifiedPrimitives(RunId, Vec<(String, serde_json::Value)>),
}

type CustomTxOp = Box<dyn FnOnce(&SqliteStore, &Path) -> Result<Box<dyn Any + Send>> + Send>;

enum PersistCommand {
    Write(WriteOp, oneshot::Sender<Result<LedgerEvent>>),
    CommitBundle(
        Box<CandidateCommitBundle>,
        oneshot::Sender<Result<BundleCommitReceipt>>,
    ),
    PersistMigrations(
        RunId,
        Vec<PersistedMigrant>,
        Vec<IslandStateRow>,
        oneshot::Sender<Result<EventSeq>>,
    ),
    AppendEvent(
        RunId,
        String,
        Option<CandidateId>,
        Option<IslandId>,
        serde_json::Value,
        oneshot::Sender<Result<LedgerEvent>>,
    ),
    CustomTx(CustomTxOp, oneshot::Sender<Result<Box<dyn Any + Send>>>),
    Checkpoint(RunId, oneshot::Sender<Result<()>>),
    Shutdown(oneshot::Sender<Result<()>>),
}

// Alphabetically ordered fields so compact serde_json matches canonical Value hashing.
#[derive(Serialize)]
struct RunEventPayload<'a> {
    accepted_count: u64,
    best_candidate_id: Option<CandidateId>,
    best_score: Option<f64>,
    git_accepted_oid: Option<&'a GitOid>,
    iteration: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    preset: Option<&'a str>,
    rejected_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<&'a str>,
    total_cost_usd: f64,
    total_evaluations: u64,
}
#[derive(Serialize)]
struct MapEliteEventPayload<'a> {
    candidate_id: CandidateId,
    cell_key: &'a str,
    island_id: usize,
    score: f64,
}
#[derive(Serialize)]
struct ParetoEventPayload<'a> {
    count: usize,
    frontier_type: &'a str,
}

struct ReadPool {
    db_path: PathBuf,
    conns: Mutex<Vec<SqliteStore>>,
}

/// Cloneable async handle to the single-writer SQLite + JSONL persistence actor.
#[derive(Clone)]
pub struct PersistenceHandle {
    tx: mpsc::Sender<PersistCommand>,
    events_tx: broadcast::Sender<PersistenceEvent>,
    config: Arc<PersistenceConfig>,
    ledger: JsonlLedger,
    read_pool: Arc<ReadPool>,
    simulate_write_failure: Arc<AtomicBool>,
}

macro_rules! read_methods {
    ($($(#[$d:meta])* $name:ident ($($a:ident : $t:ty),* $(,)?) -> $r:ty => |$s:ident, $sd:ident| $body:expr;)+) => {
        $($(#[$d])* pub async fn $name(&self $(, $a : $t)*) -> Result<$r> { self.read_only(move |$s, $sd| $body).await })+
    };
}

impl PersistenceHandle {
    /// Spawns the dedicated single-writer thread owning SQLite and buffered JSONL appends.
    pub fn spawn(config: PersistenceConfig) -> Result<Self> {
        let store = SqliteStore::open(&config.db_path)?;
        let ledger = JsonlLedger::new(&config.state_dir).with_fsync(config.fsync_ledger);
        let read_pool = Arc::new(ReadPool {
            db_path: config.db_path.clone(),
            conns: Mutex::new(Vec::new()),
        });
        let (tx, mut rx) = mpsc::channel(config.channel_capacity.max(16));
        let (events_tx, _) = broadcast::channel(config.broadcast_capacity.max(16));
        let cfg = Arc::new(config);
        let (acfg, aledger, aevents) = (Arc::clone(&cfg), ledger.clone(), events_tx.clone());
        let simulate_write_failure = Arc::new(AtomicBool::new(false));
        let sim_writer = Arc::clone(&simulate_write_failure);
        thread::Builder::new()
            .name("evolve-persistence-writer".to_owned())
            .spawn(move || {
                let mut ctx = ActorWriterCtx {
                    store,
                    ledger: aledger,
                    cfg: acfg,
                    events_tx: aevents,
                    writers: HashMap::new(),
                    blobs: HashMap::new(),
                    simulate_write_failure: sim_writer,
                };
                while let Some(cmd) = rx.blocking_recv() {
                    let stop = matches!(cmd, PersistCommand::Shutdown(_));
                    ctx.handle_command(cmd);
                    if stop {
                        break;
                    }
                }
            })
            .map_err(|e| {
                BrachisError::Internal(format!("failed to spawn persistence thread: {e}"))
            })?;
        Ok(Self {
            tx,
            events_tx,
            config: cfg,
            ledger,
            read_pool,
            simulate_write_failure,
        })
    }

    /// Toggles deterministic persistence write-failure fault injection (used by `E09` recovery tests).
    pub fn set_simulate_write_failure(&self, fail: bool) {
        self.simulate_write_failure.store(fail, Ordering::SeqCst);
    }

    /// Executes a read-only closure against the pooled WAL SQLite store.
    pub async fn query_store<T: Send + 'static>(
        &self,
        f: impl FnOnce(&SqliteStore, &Path) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.read_only(f).await
    }

    /// Executes an arbitrary multi-table closure atomically inside `BEGIN IMMEDIATE .. COMMIT`
    /// on the dedicated single-writer SQLite actor thread.
    pub async fn execute_tx<T: Send + 'static>(
        &self,
        f: impl FnOnce(&SqliteStore, &Path) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let boxed: CustomTxOp = Box::new(move |store, state_dir| {
            let val = f(store, state_dir)?;
            Ok(Box::new(val) as Box<dyn Any + Send>)
        });
        let any_box = self.send(|r| PersistCommand::CustomTx(boxed, r)).await?;
        any_box
            .downcast::<T>()
            .map(|b| *b)
            .map_err(|_| BrachisError::Internal("custom_tx return type mismatch".to_owned()))
    }

    /// Returns the persistence configuration (state dir, SQLite path).
    pub fn config(&self) -> &PersistenceConfig {
        &self.config
    }
    /// Returns the SQLite database path.
    pub fn db_path(&self) -> &Path {
        &self.config.db_path
    }
    /// Subscribes to live persisted ledger events (for SSE/WebSocket streams).
    pub fn subscribe(&self) -> broadcast::Receiver<PersistenceEvent> {
        self.events_tx.subscribe()
    }
    /// Returns a [`BlobStore`] handle for `run_id`.
    pub fn blobs(&self, run_id: &RunId) -> Result<BlobStore> {
        BlobStore::open(&self.config.state_dir, run_id)
    }

    /// Atomically persists a run metadata record and emits `run_created`/`run_updated`.
    pub async fn upsert_run(&self, run: RunRecord) -> Result<LedgerEvent> {
        self.send_write(WriteOp::Run(Box::new(run))).await
    }
    /// Atomically persists a candidate program (externalizing code >64KB into blobs).
    pub async fn record_candidate(&self, program: Program) -> Result<LedgerEvent> {
        self.send_write(WriteOp::Candidate(Box::new(program))).await
    }
    /// Atomically persists an evaluation measurement.
    pub async fn record_measurement(
        &self,
        run_id: RunId,
        report: EvalReport,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::Measurement(run_id, Box::new(report)))
            .await
    }
    /// Commits candidate, optional measurement, optional MAP-Elite cell, and run update in one transaction.
    pub async fn commit_bundle(&self, bundle: CandidateCommitBundle) -> Result<EventSeq> {
        Ok(self.commit_bundle_detailed(bundle).await?.ledger_seq)
    }
    /// Commits a [`CandidateCommitBundle`] (including optional attempt, run_event, and request_receipt)
    /// in a single atomic SQLite transaction and returns `(ledger_seq, committed_revision, run_event_seq)`.
    pub async fn commit_bundle_detailed(
        &self,
        bundle: CandidateCommitBundle,
    ) -> Result<BundleCommitReceipt> {
        self.send(|r| PersistCommand::CommitBundle(Box::new(bundle), r))
            .await
    }
    /// Commits a batch of migrant clones + island updates atomically (used by explicit `migrate()`).
    pub async fn persist_migrations(
        &self,
        run_id: RunId,
        migrants: Vec<PersistedMigrant>,
        islands: Vec<IslandStateRow>,
    ) -> Result<EventSeq> {
        self.send(|r| PersistCommand::PersistMigrations(run_id, migrants, islands, r))
            .await
    }
    /// Persists an island state row.
    pub async fn upsert_island(&self, row: IslandStateRow) -> Result<LedgerEvent> {
        self.send_write(WriteOp::Island(row)).await
    }
    /// Persists a MAP-Elites cell occupancy row.
    pub async fn upsert_map_elite_cell(&self, row: MapEliteCellRow) -> Result<LedgerEvent> {
        self.send_write(WriteOp::MapElite(row)).await
    }
    /// Replaces Pareto frontier entries for `(run_id, frontier_type)`.
    pub async fn replace_pareto_frontier(
        &self,
        run_id: RunId,
        frontier_type: impl Into<String>,
        rows: Vec<ParetoRow>,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::Pareto(run_id, frontier_type.into(), rows))
            .await
    }
    /// Persists a named bandit state JSON payload.
    pub async fn upsert_bandit_state(
        &self,
        run_id: RunId,
        name: impl Into<String>,
        state: serde_json::Value,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::Bandit(run_id, name.into(), state))
            .await
    }
    /// Persists a distilled reflection insight snapshot.
    pub async fn insert_insight(
        &self,
        run_id: RunId,
        insight: InsightSnapshot,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::Insight(run_id, insight)).await
    }
    /// Persists a TPE optimization trial row.
    pub async fn upsert_tpe_trial(
        &self,
        run_id: RunId,
        trial: TpeTrial,
        candidate_id: Option<CandidateId>,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::TpeTrial(run_id, trial, candidate_id))
            .await
    }
    /// Persists an evolved strategy policy history row.
    pub async fn insert_strategy(
        &self,
        run_id: RunId,
        policy: StrategyPolicy,
        window: Option<WindowMetrics>,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::Strategy(run_id, policy, window))
            .await
    }
    /// Persists a forensic paradigm hypothesis attempt and emits `paradigm_recorded`.
    pub async fn insert_paradigm_attempt(
        &self,
        run_id: RunId,
        attempt: ParadigmAttempt,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::ParadigmAttempt(run_id, Box::new(attempt)))
            .await
    }
    /// Persists a portfolio specialist JSON payload keyed by `(run_id, item_id)`.
    pub async fn save_portfolio_specialist(
        &self,
        run_id: RunId,
        item_id: impl Into<String>,
        payload: serde_json::Value,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::PortfolioSpecialist(
            run_id,
            item_id.into(),
            payload,
        ))
        .await
    }
    /// Persists a CEGIS counterexample JSON payload keyed by `(run_id, item_id)`.
    pub async fn save_counterexample(
        &self,
        run_id: RunId,
        item_id: impl Into<String>,
        payload: serde_json::Value,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::Counterexample(run_id, item_id.into(), payload))
            .await
    }
    /// Persists a verified primitive JSON payload keyed by `(run_id, item_id)`.
    pub async fn save_verified_primitive(
        &self,
        run_id: RunId,
        item_id: impl Into<String>,
        payload: serde_json::Value,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::VerifiedPrimitive(run_id, item_id.into(), payload))
            .await
    }
    /// Atomically replaces all `portfolio_specialists` rows for `run_id`, deleting evicted entries.
    pub async fn sync_portfolio_specialists(
        &self,
        run_id: RunId,
        items: Vec<(String, serde_json::Value)>,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::SyncPortfolioSpecialists(run_id, items))
            .await
    }
    /// Atomically replaces all `counterexample_archive` rows for `run_id`, deleting evicted entries.
    pub async fn sync_counterexamples(
        &self,
        run_id: RunId,
        items: Vec<(String, serde_json::Value)>,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::SyncCounterexamples(run_id, items))
            .await
    }
    /// Atomically replaces all `verified_primitives` rows for `run_id`, deleting evicted entries.
    pub async fn sync_verified_primitives(
        &self,
        run_id: RunId,
        items: Vec<(String, serde_json::Value)>,
    ) -> Result<LedgerEvent> {
        self.send_write(WriteOp::SyncVerifiedPrimitives(run_id, items))
            .await
    }
    /// Flushes SQLite WAL and fsyncs the JSONL ledger for `run_id`.
    pub async fn checkpoint(&self, run_id: RunId) -> Result<()> {
        self.send(|r| PersistCommand::Checkpoint(run_id, r)).await
    }
    /// Gracefully flushes queued writes, clears idle readers, and stops the writer thread.
    pub async fn shutdown(&self) -> Result<()> {
        if let Ok(mut conns) = self.read_pool.conns.lock() {
            conns.clear();
        }
        self.send(PersistCommand::Shutdown).await
    }
    /// Atomically replaces all SQLite rows for `run_id` from `snapshot` on the single-writer
    /// actor thread and advances `run_control.revision`, returning the committed revision.
    pub async fn restore_full_run_snapshot(
        &self,
        run_id: RunId,
        snapshot: FullRunSnapshot,
    ) -> Result<u64> {
        self.execute_tx(move |store, state_dir| {
            let blobs = BlobStore::for_run_lazy(state_dir, &run_id);
            store.restore_full_run_snapshot(&run_id, &snapshot, Some(&blobs))?;
            let (rev, _) = crate::storage::sqlite_ledger::check_and_advance_revision(
                store.connection(),
                &run_id,
                None,
            )?;
            Ok(rev)
        })
        .await
    }

    /// Replays a run's JSONL forensic ledger losslessly.
    pub async fn replay(&self, run_id: RunId) -> Result<crate::storage::ledger::ReplayState> {
        let ledger = self.ledger.clone();
        tokio::task::spawn_blocking(move || ledger.replay(&run_id))
            .await
            .map_err(|e| BrachisError::Internal(format!("replay join error: {e}")))?
    }

    read_methods! {
        /// Loads a run record.
        get_run(run_id: RunId) -> Option<RunRecord> => |s, _sd| s.get_run(&run_id);
        /// Lists runs ordered by update time descending.
        list_runs(limit: usize) -> Vec<RunRecord> => |s, _sd| s.list_runs(limit);
        /// Loads a candidate program, hydrating externalized blob code lazily.
        get_candidate(run_id: RunId, candidate_id: CandidateId) -> Option<Program> => |s, sd| s.get_candidate(candidate_id, Some(&BlobStore::for_run_lazy(sd, &run_id)));
        /// Lists all candidates for a run.
        list_candidates(run_id: RunId) -> Vec<Program> => |s, sd| s.list_candidates_for_run(&run_id, Some(&BlobStore::for_run_lazy(sd, &run_id)));
        /// Searches candidates with SQL-pushed filters.
        search_candidates(run_id: RunId, query: CandidateQuery) -> Vec<Program> => |s, sd| s.search_candidates(&run_id, &query, Some(&BlobStore::for_run_lazy(sd, &run_id)));
        /// Lists persisted islands for a run.
        list_islands(run_id: RunId) -> Vec<IslandStateRow> => |s, _sd| s.list_islands(&run_id);
        /// Lists MAP-Elites cells for a run.
        list_map_elite_cells(run_id: RunId, island_id: Option<IslandId>) -> Vec<MapEliteCellRow> => |s, _sd| s.list_map_elite_cells(&run_id, island_id);
        /// Lists Pareto frontier entries.
        list_pareto_frontier(run_id: RunId, frontier_type: Option<String>) -> Vec<ParetoRow> => |s, _sd| s.list_pareto_frontier(&run_id, frontier_type.as_deref());
        /// Loads bandit state by name.
        get_bandit_state(run_id: RunId, name: String) -> Option<serde_json::Value> => |s, _sd| s.get_bandit_state(&run_id, &name);
        /// Lists all bandit states for a run.
        list_bandit_states(run_id: RunId) -> Vec<BanditStateRow> => |s, _sd| s.list_bandit_states(&run_id);
        /// Fetches the most recent insight snapshot.
        latest_insight(run_id: RunId) -> Option<InsightSnapshot> => |s, _sd| s.latest_insight(&run_id);
        /// Lists insight history snapshots newest first.
        list_insights(run_id: RunId, limit: usize) -> Vec<InsightHistoryRow> => |s, _sd| s.list_insights(&run_id, limit);
        /// Lists TPE trials for a run.
        list_tpe_trials(run_id: RunId) -> Vec<TpeTrial> => |s, _sd| s.list_tpe_trials(&run_id);
        /// Lists strategy evolution history.
        list_strategies(run_id: RunId) -> Vec<StrategyHistoryRow> => |s, _sd| s.list_strategies(&run_id);
        /// Lists detailed measurements for a candidate.
        list_measurement_details(run_id: RunId, candidate_id: CandidateId) -> Vec<MeasurementDetailRow> => |s, _sd| s.list_measurement_details(&run_id, candidate_id);
        /// Counts measurements persisted for `run_id`.
        count_measurements(run_id: RunId) -> u64 => |s, _sd| s.count_measurements(&run_id);
        /// Lists paradigm attempts newest first.
        list_paradigm_attempts(run_id: RunId, limit: usize) -> Vec<ParadigmAttempt> => |s, _sd| s.list_paradigm_attempts(&run_id, limit);
        /// Lists refuted or abandoned paradigm attempts (Dead-End Ledger) newest first.
        list_dead_ends(run_id: RunId, limit: usize) -> Vec<ParadigmAttempt> => |s, _sd| s.list_dead_ends(&run_id, limit);
        /// Loads persisted portfolio specialist items for `run_id`.
        load_portfolio_specialists(run_id: RunId) -> Vec<crate::storage::sqlite_synthesis::SynthesisItemRow> => |s, _sd| s.load_portfolio_specialists(&run_id);
        /// Loads persisted CEGIS counterexample items for `run_id`.
        load_counterexamples(run_id: RunId) -> Vec<crate::storage::sqlite_synthesis::SynthesisItemRow> => |s, _sd| s.load_counterexamples(&run_id);
        /// Loads persisted verified primitive items for `run_id`.
        load_verified_primitives(run_id: RunId) -> Vec<crate::storage::sqlite_synthesis::SynthesisItemRow> => |s, _sd| s.load_verified_primitives(&run_id);
        /// Captures all SQLite rows for `run_id` in one consistent read transaction.
        export_full_run_snapshot(run_id: RunId) -> FullRunSnapshot => |s, sd| s.export_full_run_snapshot(&run_id, Some(&BlobStore::for_run_lazy(sd, &run_id)));
    }

    async fn read_only<T: Send + 'static>(
        &self,
        f: impl FnOnce(&SqliteStore, &Path) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (pool, sd) = (Arc::clone(&self.read_pool), self.config.state_dir.clone());
        tokio::task::spawn_blocking(move || {
            let store = match pool.conns.lock().ok().and_then(|mut v| v.pop()) {
                Some(s) => s,
                None => SqliteStore::open_read_only(&pool.db_path)?,
            };
            let res = f(&store, &sd);
            if let Ok(mut v) = pool.conns.lock()
                && v.len() < 4
            {
                v.push(store);
            }
            res
        })
        .await
        .map_err(|e| BrachisError::Internal(format!("sqlite read join error: {e}")))?
    }

    async fn send_write(&self, op: WriteOp) -> Result<LedgerEvent> {
        self.send(|r| PersistCommand::Write(op, r)).await
    }
    async fn send<T>(
        &self,
        make: impl FnOnce(oneshot::Sender<Result<T>>) -> PersistCommand,
    ) -> Result<T> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(make(tx)).await.map_err(|_| {
            BrachisError::InvalidState("persistence actor channel closed".to_owned())
        })?;
        rx.await
            .map_err(|_| BrachisError::InvalidState("persistence actor dropped reply".to_owned()))?
    }
}

#[async_trait]
impl ForensicLedger for PersistenceHandle {
    async fn append(
        &self,
        run_id: &RunId,
        kind: &str,
        candidate_id: Option<CandidateId>,
        island_id: Option<IslandId>,
        payload: serde_json::Value,
    ) -> Result<LedgerEvent> {
        self.send(|r| {
            PersistCommand::AppendEvent(
                run_id.clone(),
                kind.to_owned(),
                candidate_id,
                island_id,
                payload,
                r,
            )
        })
        .await
    }
    async fn read_since(
        &self,
        run_id: &RunId,
        after_seq: Option<EventSeq>,
        limit: usize,
    ) -> Result<Vec<LedgerEvent>> {
        self.ledger.read_since(run_id, after_seq, limit).await
    }
    async fn verify_chain(&self, run_id: &RunId) -> Result<bool> {
        self.ledger.verify_chain(run_id).await
    }
}

fn run_json(r: &RunRecord, meta: bool) -> Result<String> {
    Ok(serde_json::to_string(&RunEventPayload {
        accepted_count: r.accepted_count,
        best_candidate_id: r.best_candidate_id,
        best_score: r.best_score,
        git_accepted_oid: r.git_accepted_oid.as_ref(),
        iteration: r.iteration,
        preset: meta.then_some(r.preset.as_str()),
        rejected_count: r.rejected_count,
        status: meta.then_some(r.status.as_str()),
        total_cost_usd: r.total_cost_usd,
        total_evaluations: r.total_evaluations,
    })?)
}
fn wrap_json<T: Serialize>(key: &str, val: &T) -> Result<String> {
    let mut s = String::with_capacity(256);
    s.push_str("{\"");
    s.push_str(key);
    s.push_str("\":");
    s.push_str(&serde_json::to_string(val)?);
    s.push('}');
    Ok(s)
}
fn cell_json(c: &MapEliteCellRow) -> Result<String> {
    Ok(serde_json::to_string(&MapEliteEventPayload {
        candidate_id: c.candidate_id,
        cell_key: &c.cell_key,
        island_id: c.island_id.index(),
        score: c.score,
    })?)
}

struct EventRecord<'a> {
    run_id: &'a RunId,
    kind: &'a str,
    candidate_id: Option<CandidateId>,
    island_id: Option<IslandId>,
    payload_json: &'a str,
    build_return: bool,
}

struct ActorWriterCtx {
    store: SqliteStore,
    ledger: JsonlLedger,
    cfg: Arc<PersistenceConfig>,
    events_tx: broadcast::Sender<PersistenceEvent>,
    writers: HashMap<RunId, RunLedgerWriter>,
    blobs: HashMap<RunId, BlobStore>,
    simulate_write_failure: Arc<AtomicBool>,
}

impl ActorWriterCtx {
    fn emit_event(&mut self, rec: EventRecord<'_>) -> Result<(EventSeq, Option<LedgerEvent>)> {
        if !self.writers.contains_key(rec.run_id) {
            self.writers.insert(
                rec.run_id.clone(),
                RunLedgerWriter::open(&self.ledger, rec.run_id)?,
            );
        }
        let w = self.writers.get_mut(rec.run_id).expect("writer inserted");
        let (seq, timestamp, prev_hash, hash) = match w.write_event(
            rec.run_id,
            rec.kind,
            rec.candidate_id,
            rec.island_id,
            rec.payload_json,
        ) {
            Ok(m) => m,
            Err(e) => {
                self.writers.remove(rec.run_id);
                return Err(e);
            }
        };
        let has_rx = self.events_tx.receiver_count() > 0;
        if !rec.build_return && !has_rx {
            return Ok((seq, None));
        }
        let ev = LedgerEvent {
            seq,
            run_id: rec.run_id.clone(),
            timestamp,
            kind: rec.kind.to_owned(),
            candidate_id: rec.candidate_id,
            island_id: rec.island_id,
            payload: serde_json::from_str(rec.payload_json)?,
            prev_hash,
            hash,
        };
        if has_rx
            && self
                .events_tx
                .send(PersistenceEvent {
                    seq,
                    event: ev.clone(),
                })
                .is_err()
        {
            tracing::debug!("persistence broadcast receiver dropped before delivery");
        }
        Ok((seq, rec.build_return.then_some(ev)))
    }

    fn flush_writer(&mut self, run_id: &RunId, fsync: bool) -> Result<()> {
        if let Some(w) = self.writers.get_mut(run_id)
            && let Err(e) = w.flush(fsync)
        {
            self.writers.remove(run_id);
            return Err(e);
        }
        Ok(())
    }

    fn blob_for(&mut self, run_id: &RunId) -> BlobStore {
        self.blobs
            .entry(run_id.clone())
            .or_insert_with(|| BlobStore::for_run_lazy(&self.cfg.state_dir, run_id))
            .clone()
    }

    fn handle_write_op(&mut self, op: WriteOp) -> Result<LedgerEvent> {
        if self.simulate_write_failure.load(Ordering::SeqCst) {
            return Err(BrachisError::InvalidState(
                "simulated persistence write failure".to_owned(),
            ));
        }
        let existed = if let WriteOp::Run(ref r) = op {
            self.store.get_run(&r.id)?.is_some()
        } else {
            false
        };
        let rid = match &op {
            WriteOp::Run(r) => &r.id,
            WriteOp::Candidate(p) => &p.run_id,
            WriteOp::Measurement(r, _)
            | WriteOp::Pareto(r, _, _)
            | WriteOp::Bandit(r, _, _)
            | WriteOp::Insight(r, _)
            | WriteOp::TpeTrial(r, _, _)
            | WriteOp::Strategy(r, _, _)
            | WriteOp::ParadigmAttempt(r, _)
            | WriteOp::PortfolioSpecialist(r, _, _)
            | WriteOp::Counterexample(r, _, _)
            | WriteOp::VerifiedPrimitive(r, _, _)
            | WriteOp::SyncPortfolioSpecialists(r, _)
            | WriteOp::SyncCounterexamples(r, _)
            | WriteOp::SyncVerifiedPrimitives(r, _) => r,
            WriteOp::Island(i) => &i.run_id,
            WriteOp::MapElite(c) => &c.run_id,
        }
        .clone();
        let blob = self.blob_for(&rid);
        self.store.begin_immediate()?;
        let meta = (|| -> Result<(&'static str, Option<CandidateId>, Option<IslandId>, String)> {
            Ok(match op {
                WriteOp::Run(r) => {
                    self.store.upsert_run(&r)?;
                    (
                        if existed {
                            event_kinds::RUN_UPDATED
                        } else {
                            event_kinds::RUN_CREATED
                        },
                        None,
                        None,
                        run_json(&r, true)?,
                    )
                }
                WriteOp::Candidate(p) => {
                    self.store.upsert_candidate(&p, Some(&blob))?;
                    let safe_prog = crate::storage::sqlite::sanitize_program_for_json(&p);
                    (
                        event_kinds::CANDIDATE_RECORDED,
                        Some(p.id),
                        Some(p.island_id),
                        wrap_json("program", &safe_prog)?,
                    )
                }
                WriteOp::Measurement(r, rep) => {
                    self.store.insert_measurement(&r, &rep, Some(&blob))?;
                    let safe_rep = crate::storage::sqlite::sanitize_eval_report_for_json(&rep);
                    (
                        event_kinds::MEASUREMENT_RECORDED,
                        Some(rep.candidate_id),
                        None,
                        wrap_json("report", &safe_rep)?,
                    )
                }
                WriteOp::Island(i) => {
                    self.store.upsert_island(&i)?;
                    (
                        event_kinds::ISLAND_UPDATED,
                        None,
                        Some(i.island_id),
                        wrap_json("island", &i)?,
                    )
                }
                WriteOp::MapElite(c) => {
                    self.store.upsert_map_elite_cell(&c)?;
                    (
                        event_kinds::MAP_ELITE_UPDATED,
                        Some(c.candidate_id),
                        Some(c.island_id),
                        cell_json(&c)?,
                    )
                }
                WriteOp::Pareto(r, ft, rows) => {
                    self.store.replace_pareto_frontier(&r, &ft, &rows)?;
                    (
                        event_kinds::PARETO_REPLACED,
                        None,
                        None,
                        serde_json::to_string(&ParetoEventPayload {
                            count: rows.len(),
                            frontier_type: &ft,
                        })?,
                    )
                }
                WriteOp::Bandit(r, n, st) => {
                    self.store.upsert_bandit_state(&r, &n, &st)?;
                    (
                        event_kinds::BANDIT_UPDATED,
                        None,
                        None,
                        format!(
                            "{{\"name\":{},\"state\":{}}}",
                            serde_json::to_string(&n)?,
                            serde_json::to_string(&st)?
                        ),
                    )
                }
                WriteOp::Insight(r, ins) => {
                    self.store.insert_insight(&r, &ins)?;
                    (
                        event_kinds::INSIGHT_RECORDED,
                        None,
                        None,
                        wrap_json("insight", &ins)?,
                    )
                }
                WriteOp::TpeTrial(r, t, c) => {
                    self.store.upsert_tpe_trial(&r, &t, c)?;
                    (
                        event_kinds::TPE_TRIAL_RECORDED,
                        c,
                        None,
                        wrap_json("trial", &t)?,
                    )
                }
                WriteOp::Strategy(r, p, w) => {
                    self.store.insert_strategy(&r, &p, w.as_ref())?;
                    (
                        event_kinds::STRATEGY_RECORDED,
                        None,
                        None,
                        format!(
                            "{{\"policy\":{},\"window\":{}}}",
                            serde_json::to_string(&serde_json::to_value(&p)?)?,
                            serde_json::to_string(&serde_json::to_value(&w)?)?
                        ),
                    )
                }
                WriteOp::ParadigmAttempt(r, a) => {
                    self.store.insert_paradigm_attempt(&r, &a)?;
                    let cid = a
                        .candidate_id
                        .as_deref()
                        .and_then(|s| s.parse::<CandidateId>().ok());
                    (
                        event_kinds::PARADIGM_RECORDED,
                        cid,
                        None,
                        wrap_json("attempt", &a)?,
                    )
                }
                WriteOp::PortfolioSpecialist(r, item_id, payload) => {
                    self.store
                        .save_portfolio_specialist(&r, &item_id, &payload)?;
                    (
                        "portfolio_specialist_saved",
                        None,
                        None,
                        serde_json::to_string(&serde_json::json!({
                            "item_id": item_id,
                            "payload": payload,
                        }))?,
                    )
                }
                WriteOp::Counterexample(r, item_id, payload) => {
                    self.store.save_counterexample(&r, &item_id, &payload)?;
                    (
                        "counterexample_saved",
                        None,
                        None,
                        serde_json::to_string(&serde_json::json!({
                            "item_id": item_id,
                            "payload": payload,
                        }))?,
                    )
                }
                WriteOp::VerifiedPrimitive(r, item_id, payload) => {
                    self.store.save_verified_primitive(&r, &item_id, &payload)?;
                    (
                        "verified_primitive_saved",
                        None,
                        None,
                        serde_json::to_string(&serde_json::json!({
                            "item_id": item_id,
                            "payload": payload,
                        }))?,
                    )
                }
                WriteOp::SyncPortfolioSpecialists(r, items) => {
                    self.store.sync_portfolio_specialists(&r, &items)?;
                    (
                        "portfolio_specialists_synced",
                        None,
                        None,
                        serde_json::to_string(&serde_json::json!({
                            "count": items.len(),
                        }))?,
                    )
                }
                WriteOp::SyncCounterexamples(r, items) => {
                    self.store.sync_counterexamples(&r, &items)?;
                    (
                        "counterexamples_synced",
                        None,
                        None,
                        serde_json::to_string(&serde_json::json!({
                            "count": items.len(),
                        }))?,
                    )
                }
                WriteOp::SyncVerifiedPrimitives(r, items) => {
                    self.store.sync_verified_primitives(&r, &items)?;
                    (
                        "verified_primitives_synced",
                        None,
                        None,
                        serde_json::to_string(&serde_json::json!({
                            "count": items.len(),
                        }))?,
                    )
                }
            })
        })();
        let fsync = self.cfg.fsync_ledger;
        let res = meta.and_then(|(kind, cid, iid, json)| {
            let ev = self
                .emit_event(EventRecord {
                    run_id: &rid,
                    kind,
                    candidate_id: cid,
                    island_id: iid,
                    payload_json: &json,
                    build_return: true,
                })?
                .1
                .expect("event returned");
            self.flush_writer(&rid, fsync)?;
            Ok(ev)
        });
        match res {
            Ok(ev) => {
                self.store.commit()?;
                Ok(ev)
            }
            Err(e) => {
                self.store.rollback();
                Err(e)
            }
        }
    }

    fn handle_commit_bundle(&mut self, b: CandidateCommitBundle) -> Result<BundleCommitReceipt> {
        if self.simulate_write_failure.load(Ordering::SeqCst) {
            return Err(BrachisError::InvalidState(
                "simulated persistence write failure".to_owned(),
            ));
        }
        let blob = self.blob_for(&b.run_id);
        self.store.begin_immediate()?;
        let db = (|| -> Result<(u64, u64)> {
            self.store.upsert_candidate(&b.program, Some(&blob))?;
            // Persist migrated clone rows BEFORE map_elites_cells / pareto_frontier so foreign keys
            // referencing migrated candidate IDs always resolve inside the same transaction.
            for migrant in &b.migrated_programs {
                self.store.upsert_candidate(&migrant.program, Some(&blob))?;
            }
            if let Some(pid) = b.parent_offspring_increment {
                self.store.increment_offspring_count(pid)?;
            }
            if let Some(ref rep) = b.measurement {
                self.store.insert_measurement(&b.run_id, rep, Some(&blob))?;
            }
            if let Some(cid) = b.cleared_sample_stats_candidate_id {
                self.store.clear_candidate_sample_stats(&b.run_id, cid)?;
            }
            if let Some(ref cell) = b.map_elite_cell {
                self.store.upsert_map_elite_cell(cell)?;
            }
            for migrant in &b.migrated_programs {
                if let Some(ref cell) = migrant.map_elite_cell {
                    self.store.upsert_map_elite_cell(cell)?;
                }
            }
            if let Some((ref ft, ref rows)) = b.pareto_update {
                self.store.replace_pareto_frontier(&b.run_id, ft, rows)?;
            }
            if let Some((ref trial, cid)) = b.tpe_trial_update {
                self.store.upsert_tpe_trial(&b.run_id, trial, cid)?;
            }
            for island in &b.islands {
                self.store.upsert_island(island)?;
            }
            for (name, state) in &b.bandit_states {
                self.store.upsert_bandit_state(&b.run_id, name, state)?;
            }
            if let Some(ref items) = b.synthesis_sync.portfolio_specialists {
                self.store.sync_portfolio_specialists(&b.run_id, items)?;
            }
            if let Some(ref items) = b.synthesis_sync.counterexamples {
                self.store.sync_counterexamples(&b.run_id, items)?;
            }
            if let Some(ref items) = b.synthesis_sync.verified_primitives {
                self.store.sync_verified_primitives(&b.run_id, items)?;
            }
            for (item_id, payload) in &b.portfolio_specialists {
                self.store
                    .save_portfolio_specialist(&b.run_id, item_id, payload)?;
            }
            for (item_id, payload) in &b.counterexamples {
                self.store
                    .save_counterexample(&b.run_id, item_id, payload)?;
            }
            for (item_id, payload) in &b.verified_primitives {
                self.store
                    .save_verified_primitive(&b.run_id, item_id, payload)?;
            }
            if let Some(ref run) = b.run_update {
                self.store.upsert_run(run)?;
            }
            let exp_rev = b
                .ledger_settlement
                .as_ref()
                .and_then(|ls| ls.expected_revision);
            let (rev, _) = crate::storage::sqlite_ledger::check_and_advance_revision(
                self.store.connection(),
                &b.run_id,
                exp_rev,
            )?;

            if let Some(ref ls) = b.ledger_settlement
                && let Some(ref att) = ls.attempt_row
            {
                crate::storage::sqlite_ledger::upsert_evaluation_attempt(
                    self.store.connection(),
                    att,
                )?;
                if let (Some(ev_h), Some(rec_id)) = (
                    ls.evidence_hash.as_deref(),
                    ls.receipt_id_for_attempt.as_deref(),
                ) {
                    crate::storage::sqlite_external::update_attempt_settlement_refs(
                        self.store.connection(),
                        &b.run_id,
                        &att.attempt_id,
                        ev_h,
                        ls.measurement_id.as_deref(),
                        rec_id,
                    )?;
                }
            }

            let default_ev_payload = serde_json::json!({
                "candidate_id": b.program.id,
                "iteration": b.program.iteration_found,
                "acceptance": b.program.acceptance,
                "primary_score": b.measurement.as_ref().and_then(|m| m.primary_score),
            });
            let cid_str = b.program.id.to_string();
            let op_label = b
                .program
                .variation_op
                .map(|op| format!("{op:?}").to_ascii_lowercase());
            let ev_type = b
                .ledger_settlement
                .as_ref()
                .and_then(|ls| ls.event_type.as_deref())
                .unwrap_or("candidate_committed");
            let ev_obj = b
                .ledger_settlement
                .as_ref()
                .and_then(|ls| ls.event_object_id.as_deref())
                .unwrap_or(cid_str.as_str());
            let ev_payload_ref = b
                .ledger_settlement
                .as_ref()
                .and_then(|ls| ls.event_payload.as_ref())
                .unwrap_or(&default_ev_payload);
            let req_id_ref = b
                .ledger_settlement
                .as_ref()
                .and_then(|ls| ls.request_receipt.as_ref())
                .map(|r| r.request_id.as_str());
            let run_ev = crate::storage::sqlite_ledger::append_run_event(
                self.store.connection(),
                rev,
                crate::storage::sqlite_ledger::NewRunEvent {
                    run_id: &b.run_id,
                    event_type: ev_type,
                    object_id: Some(ev_obj),
                    request_id: req_id_ref,
                    payload: ev_payload_ref,
                    reason: b.program.changes_description.as_deref(),
                    operator: op_label.as_deref(),
                },
            )?;

            if let Some(ref ls) = b.ledger_settlement
                && let Some(ref pending_rec) = ls.request_receipt
            {
                let mut resp = pending_rec.response_template.clone();
                if let Some(obj) = resp.as_object_mut() {
                    if obj.contains_key("committed_revision") {
                        obj.insert("committed_revision".to_owned(), serde_json::json!(rev));
                    }
                    if obj.contains_key("event_seq") {
                        obj.insert("event_seq".to_owned(), serde_json::json!(run_ev.event_seq));
                    }
                }
                crate::storage::sqlite_ledger::insert_request_receipt(
                    self.store.connection(),
                    &RequestReceiptRow {
                        run_id: b.run_id.clone(),
                        request_id: pending_rec.request_id.clone(),
                        caller_id: pending_rec.caller_id.clone(),
                        request_hash: pending_rec.request_hash.clone(),
                        response: resp,
                        committed_revision: rev,
                        created_at: Utc::now(),
                    },
                )?;
            }
            Ok((rev, run_ev.event_seq))
        })();
        let (committed_revision, run_event_seq) = match db {
            Ok(pair) => pair,
            Err(e) => {
                self.store.rollback();
                return Err(e);
            }
        };
        let fsync = self.cfg.fsync_ledger;
        let seq = (|| -> Result<EventSeq> {
            let safe_prog = crate::storage::sqlite::sanitize_program_for_json(&b.program);
            let mut seq = self
                .emit_event(EventRecord {
                    run_id: &b.run_id,
                    kind: event_kinds::CANDIDATE_RECORDED,
                    candidate_id: Some(b.program.id),
                    island_id: Some(b.program.island_id),
                    payload_json: &wrap_json("program", &safe_prog)?,
                    build_return: false,
                })?
                .0;
            if let Some(ref rep) = b.measurement {
                let safe_rep = crate::storage::sqlite::sanitize_eval_report_for_json(rep);
                seq = self
                    .emit_event(EventRecord {
                        run_id: &b.run_id,
                        kind: event_kinds::MEASUREMENT_RECORDED,
                        candidate_id: Some(rep.candidate_id),
                        island_id: None,
                        payload_json: &wrap_json("report", &safe_rep)?,
                        build_return: false,
                    })?
                    .0;
            }
            if let Some(ref cell) = b.map_elite_cell {
                seq = self
                    .emit_event(EventRecord {
                        run_id: &b.run_id,
                        kind: event_kinds::MAP_ELITE_UPDATED,
                        candidate_id: Some(cell.candidate_id),
                        island_id: Some(cell.island_id),
                        payload_json: &cell_json(cell)?,
                        build_return: false,
                    })?
                    .0;
            }
            if let Some(ref promoted) = b.promoted_payload {
                seq = self
                    .emit_event(EventRecord {
                        run_id: &b.run_id,
                        kind: event_kinds::CANDIDATE_PROMOTED,
                        candidate_id: Some(b.program.id),
                        island_id: Some(b.program.island_id),
                        payload_json: &serde_json::to_string(promoted)?,
                        build_return: false,
                    })?
                    .0;
            }
            if let Some((ref ft, ref rows)) = b.pareto_update {
                let pj = serde_json::to_string(&ParetoEventPayload {
                    count: rows.len(),
                    frontier_type: ft,
                })?;
                seq = self
                    .emit_event(EventRecord {
                        run_id: &b.run_id,
                        kind: event_kinds::PARETO_REPLACED,
                        candidate_id: None,
                        island_id: None,
                        payload_json: &pj,
                        build_return: false,
                    })?
                    .0;
            }
            if let Some((ref trial, cid)) = b.tpe_trial_update {
                seq = self
                    .emit_event(EventRecord {
                        run_id: &b.run_id,
                        kind: event_kinds::TPE_TRIAL_RECORDED,
                        candidate_id: cid,
                        island_id: None,
                        payload_json: &wrap_json("trial", trial)?,
                        build_return: false,
                    })?
                    .0;
            }
            for migrant in &b.migrated_programs {
                let safe_migrant =
                    crate::storage::sqlite::sanitize_program_for_json(&migrant.program);
                let _recorded = self.emit_event(EventRecord {
                    run_id: &b.run_id,
                    kind: event_kinds::CANDIDATE_RECORDED,
                    candidate_id: Some(migrant.program.id),
                    island_id: Some(migrant.program.island_id),
                    payload_json: &wrap_json("program", &safe_migrant)?,
                    build_return: false,
                })?;
                let mv_json = serde_json::to_string(&serde_json::json!({
                    "candidate_id": migrant.program.id,
                    "source_candidate_id": migrant.move_record.candidate_id,
                    "from_island": migrant.move_record.from_island.index(),
                    "to_island": migrant.move_record.to_island.index(),
                    "reason": migrant.move_record.reason,
                }))?;
                seq = self
                    .emit_event(EventRecord {
                        run_id: &b.run_id,
                        kind: event_kinds::MIGRATION_APPLIED,
                        candidate_id: Some(migrant.program.id),
                        island_id: Some(migrant.program.island_id),
                        payload_json: &mv_json,
                        build_return: false,
                    })?
                    .0;
            }
            for (name, state) in &b.bandit_states {
                let bj = format!(
                    "{{\"name\":{},\"state\":{}}}",
                    serde_json::to_string(name)?,
                    serde_json::to_string(state)?
                );
                seq = self
                    .emit_event(EventRecord {
                        run_id: &b.run_id,
                        kind: event_kinds::BANDIT_UPDATED,
                        candidate_id: None,
                        island_id: None,
                        payload_json: &bj,
                        build_return: false,
                    })?
                    .0;
            }
            if let Some(ref run) = b.run_update {
                seq = self
                    .emit_event(EventRecord {
                        run_id: &b.run_id,
                        kind: event_kinds::RUN_UPDATED,
                        candidate_id: None,
                        island_id: None,
                        payload_json: &run_json(run, false)?,
                        build_return: false,
                    })?
                    .0;
            }
            self.flush_writer(&b.run_id, fsync)?;
            Ok(seq)
        })();
        match seq {
            Ok(s) => {
                self.store.commit()?;
                Ok(BundleCommitReceipt {
                    ledger_seq: s,
                    committed_revision,
                    run_event_seq,
                })
            }
            Err(e) => {
                self.writers.remove(&b.run_id);
                self.store.rollback();
                Err(e)
            }
        }
    }

    fn handle_persist_migrations(
        &mut self,
        run_id: RunId,
        migrants: Vec<PersistedMigrant>,
        islands: Vec<IslandStateRow>,
    ) -> Result<EventSeq> {
        let blob = self.blob_for(&run_id);
        self.store.begin_immediate()?;
        let db = (|| -> Result<()> {
            for m in &migrants {
                self.store.upsert_candidate(&m.program, Some(&blob))?;
                if let Some(ref cell) = m.map_elite_cell {
                    self.store.upsert_map_elite_cell(cell)?;
                }
            }
            for island in &islands {
                self.store.upsert_island(island)?;
            }
            Ok(())
        })();
        if let Err(e) = db {
            self.store.rollback();
            return Err(e);
        }
        let fsync = self.cfg.fsync_ledger;
        let seq = (|| -> Result<EventSeq> {
            let mut last_seq = EventSeq(0);
            for m in &migrants {
                let safe_migrant = crate::storage::sqlite::sanitize_program_for_json(&m.program);
                let _recorded = self.emit_event(EventRecord {
                    run_id: &run_id,
                    kind: event_kinds::CANDIDATE_RECORDED,
                    candidate_id: Some(m.program.id),
                    island_id: Some(m.program.island_id),
                    payload_json: &wrap_json("program", &safe_migrant)?,
                    build_return: false,
                })?;
                let mv_json = serde_json::to_string(&serde_json::json!({
                    "candidate_id": m.program.id,
                    "source_candidate_id": m.move_record.candidate_id,
                    "from_island": m.move_record.from_island.index(),
                    "to_island": m.move_record.to_island.index(),
                    "reason": m.move_record.reason,
                }))?;
                last_seq = self
                    .emit_event(EventRecord {
                        run_id: &run_id,
                        kind: event_kinds::MIGRATION_APPLIED,
                        candidate_id: Some(m.program.id),
                        island_id: Some(m.program.island_id),
                        payload_json: &mv_json,
                        build_return: false,
                    })?
                    .0;
            }
            self.flush_writer(&run_id, fsync)?;
            Ok(last_seq)
        })();
        match seq {
            Ok(s) => {
                self.store.commit()?;
                Ok(s)
            }
            Err(e) => {
                self.writers.remove(&run_id);
                self.store.rollback();
                Err(e)
            }
        }
    }

    fn handle_command(&mut self, cmd: PersistCommand) {
        match cmd {
            PersistCommand::Write(op, reply) => {
                if reply.send(self.handle_write_op(op)).is_err() {
                    tracing::debug!("persistence write caller dropped reply channel");
                }
            }
            PersistCommand::CommitBundle(b, reply) => {
                if reply.send(self.handle_commit_bundle(*b)).is_err() {
                    tracing::debug!("persistence commit_bundle caller dropped reply channel");
                }
            }
            PersistCommand::PersistMigrations(rid, migrants, islands, reply) => {
                if reply
                    .send(self.handle_persist_migrations(rid, migrants, islands))
                    .is_err()
                {
                    tracing::debug!("persistence persist_migrations caller dropped reply channel");
                }
            }
            PersistCommand::AppendEvent(rid, kind, cid, iid, payload, reply) => {
                let fsync = self.cfg.fsync_ledger;
                let res = (|| -> Result<LedgerEvent> {
                    let j = serde_json::to_string(&payload)?;
                    let ev = self
                        .emit_event(EventRecord {
                            run_id: &rid,
                            kind: &kind,
                            candidate_id: cid,
                            island_id: iid,
                            payload_json: &j,
                            build_return: true,
                        })?
                        .1
                        .expect("event returned");
                    self.flush_writer(&rid, fsync)?;
                    Ok(ev)
                })();
                if reply.send(res).is_err() {
                    tracing::debug!("persistence append caller dropped reply channel");
                }
            }
            PersistCommand::CustomTx(op, reply) => {
                let res = if self.simulate_write_failure.load(Ordering::SeqCst) {
                    Err(BrachisError::InvalidState(
                        "simulated persistence write failure".to_owned(),
                    ))
                } else {
                    self.store.begin_immediate().and_then(|()| {
                        match op(&self.store, &self.cfg.state_dir) {
                            Ok(val) => match self.store.commit() {
                                Ok(()) => Ok(val),
                                Err(e) => {
                                    self.store.rollback();
                                    Err(e)
                                }
                            },
                            Err(e) => {
                                self.store.rollback();
                                Err(e)
                            }
                        }
                    })
                };
                if reply.send(res).is_err() {
                    tracing::debug!("persistence custom_tx caller dropped reply channel");
                }
            }
            PersistCommand::Checkpoint(rid, reply) => {
                let res = (|| {
                    self.flush_writer(&rid, true)?;
                    let _wal = self.store.checkpoint_wal()?;
                    let json = format!(
                        "{{\"timestamp\":{}}}",
                        serde_json::to_string(&Utc::now().to_rfc3339())?
                    );
                    let _emitted = self.emit_event(EventRecord {
                        run_id: &rid,
                        kind: event_kinds::CHECKPOINT_CREATED,
                        candidate_id: None,
                        island_id: None,
                        payload_json: &json,
                        build_return: false,
                    })?;
                    self.flush_writer(&rid, true)
                })();
                if reply.send(res).is_err() {
                    tracing::debug!("persistence checkpoint caller dropped reply channel");
                }
            }
            PersistCommand::Shutdown(reply) => {
                let mut first_err = None;
                let fsync = self.cfg.fsync_ledger;
                for w in self.writers.values_mut() {
                    if let Err(e) = w.flush(fsync)
                        && first_err.is_none()
                    {
                        first_err = Some(e);
                    }
                }
                self.writers.clear();
                let res = self.store.checkpoint_wal().map(|_| ());
                if reply.send(first_err.map_or(res, Err)).is_err() {
                    tracing::debug!("persistence shutdown caller dropped reply channel");
                }
            }
        }
    }
}
