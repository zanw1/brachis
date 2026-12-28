//! Single-writer persistence actor keeping WAL SQLite, buffered JSONL ledger, and SSE subscribers aligned.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

use async_trait::async_trait;
use chrono::Utc;
use serde::Serialize;
use tokio::sync::{broadcast, mpsc, oneshot};

use crate::error::{EvolveError, Result};
use crate::model::{
    CandidateId, EvalReport, EventSeq, GitOid, InsightSnapshot, IslandId, LedgerEvent,
    ParadigmAttempt, Program, RunId, StrategyPolicy, TpeTrial, WindowMetrics,
};
use crate::storage::blobs::BlobStore;
use crate::storage::ledger::{JsonlLedger, RunLedgerWriter, event_kinds};
use crate::storage::sqlite::{
    BanditStateRow, CandidateQuery, InsightHistoryRow, IslandStateRow, MapEliteCellRow,
    MeasurementDetailRow, ParetoRow, RunRecord, SqliteStore, StrategyHistoryRow,
};
use crate::traits::ForensicLedger;

/// Event broadcast to live UI / SSE subscribers after atomic persistence.
#[derive(Debug, Clone)]
pub struct PersistenceEvent { pub seq: EventSeq, pub event: LedgerEvent }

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
    pub fn from_state_dir(state_dir: impl Into<PathBuf>) -> Self {
        let state_dir = state_dir.into();
        let db_path = state_dir.join("evolve.db");
        Self { state_dir, db_path, channel_capacity: 1024, broadcast_capacity: 1024, fsync_ledger: false }
    }
}

/// Atomic bundle committing a candidate, optional measurement, optional MAP-Elite cell, and run update.
#[derive(Debug, Clone)]
pub struct CandidateCommitBundle {
    pub run_id: RunId,
    pub program: Program,
    pub measurement: Option<EvalReport>,
    pub map_elite_cell: Option<MapEliteCellRow>,
    pub run_update: Option<RunRecord>,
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
}

enum PersistCommand {
    Write(WriteOp, oneshot::Sender<Result<LedgerEvent>>),
    CommitBundle(Box<CandidateCommitBundle>, oneshot::Sender<Result<EventSeq>>),
    AppendEvent(RunId, String, Option<CandidateId>, Option<IslandId>, serde_json::Value, oneshot::Sender<Result<LedgerEvent>>),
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
    #[serde(skip_serializing_if = "Option::is_none")] preset: Option<&'a str>,
    rejected_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")] status: Option<&'a str>,
    total_cost_usd: f64,
    total_evaluations: u64,
}
#[derive(Serialize)]
struct MapEliteEventPayload<'a> { candidate_id: CandidateId, cell_key: &'a str, island_id: usize, score: f64 }
#[derive(Serialize)]
struct ParetoEventPayload<'a> { count: usize, frontier_type: &'a str }

struct ReadPool { db_path: PathBuf, conns: Mutex<Vec<SqliteStore>> }

/// Cloneable async handle to the single-writer SQLite + JSONL persistence actor.
#[derive(Clone)]
pub struct PersistenceHandle {
    tx: mpsc::Sender<PersistCommand>,
    events_tx: broadcast::Sender<PersistenceEvent>,
    config: Arc<PersistenceConfig>,
    ledger: JsonlLedger,
    read_pool: Arc<ReadPool>,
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
        let read_pool = Arc::new(ReadPool { db_path: config.db_path.clone(), conns: Mutex::new(Vec::new()) });
        let (tx, mut rx) = mpsc::channel(config.channel_capacity.max(16));
        let (events_tx, _) = broadcast::channel(config.broadcast_capacity.max(16));
        let cfg = Arc::new(config);
        let (acfg, aledger, aevents) = (Arc::clone(&cfg), ledger.clone(), events_tx.clone());
        thread::Builder::new().name("evolve-persistence-writer".to_owned()).spawn(move || {
            let (mut writers, mut blobs) = (HashMap::new(), HashMap::new());
            while let Some(cmd) = rx.blocking_recv() {
                let stop = matches!(cmd, PersistCommand::Shutdown(_));
                handle_command(&store, &aledger, &acfg, &aevents, &mut writers, &mut blobs, cmd);
                if stop { break; }
            }
        }).map_err(|e| EvolveError::Internal(format!("failed to spawn persistence thread: {e}")))?;
        Ok(Self { tx, events_tx, config: cfg, ledger, read_pool })
    }

    /// Returns the persistence configuration (state dir, SQLite path).
    pub fn config(&self) -> &PersistenceConfig { &self.config }
    /// Returns the SQLite database path.
    pub fn db_path(&self) -> &Path { &self.config.db_path }
    /// Subscribes to live persisted ledger events (for SSE/WebSocket streams).
    pub fn subscribe(&self) -> broadcast::Receiver<PersistenceEvent> { self.events_tx.subscribe() }
    /// Returns a [`BlobStore`] handle for `run_id`.
    pub fn blobs(&self, run_id: &RunId) -> Result<BlobStore> { BlobStore::open(&self.config.state_dir, run_id) }

    /// Atomically persists a run metadata record and emits `run_created`/`run_updated`.
    pub async fn upsert_run(&self, run: RunRecord) -> Result<LedgerEvent> { self.send_write(WriteOp::Run(Box::new(run))).await }
    /// Atomically persists a candidate program (externalizing code >64KB into blobs).
    pub async fn record_candidate(&self, program: Program) -> Result<LedgerEvent> { self.send_write(WriteOp::Candidate(Box::new(program))).await }
    /// Atomically persists an evaluation measurement.
    pub async fn record_measurement(&self, run_id: RunId, report: EvalReport) -> Result<LedgerEvent> { self.send_write(WriteOp::Measurement(run_id, Box::new(report))).await }
    /// Commits candidate, optional measurement, optional MAP-Elite cell, and run update in one transaction.
    pub async fn commit_bundle(&self, bundle: CandidateCommitBundle) -> Result<EventSeq> { self.send(|r| PersistCommand::CommitBundle(Box::new(bundle), r)).await }
    /// Persists an island descriptor row.
    pub async fn upsert_island(&self, row: IslandStateRow) -> Result<LedgerEvent> { self.send_write(WriteOp::Island(row)).await }
    /// Persists a MAP-Elites cell occupancy row.
    pub async fn upsert_map_elite_cell(&self, row: MapEliteCellRow) -> Result<LedgerEvent> { self.send_write(WriteOp::MapElite(row)).await }
    /// Replaces Pareto frontier entries for `(run_id, frontier_type)`.
    pub async fn replace_pareto_frontier(&self, run_id: RunId, frontier_type: impl Into<String>, rows: Vec<ParetoRow>) -> Result<LedgerEvent> { self.send_write(WriteOp::Pareto(run_id, frontier_type.into(), rows)).await }
    /// Persists a named bandit state JSON payload.
    pub async fn upsert_bandit_state(&self, run_id: RunId, name: impl Into<String>, state: serde_json::Value) -> Result<LedgerEvent> { self.send_write(WriteOp::Bandit(run_id, name.into(), state)).await }
    /// Persists a distilled reflection insight snapshot.
    pub async fn insert_insight(&self, run_id: RunId, insight: InsightSnapshot) -> Result<LedgerEvent> { self.send_write(WriteOp::Insight(run_id, insight)).await }
    /// Persists a TPE optimization trial row.
    pub async fn upsert_tpe_trial(&self, run_id: RunId, trial: TpeTrial, candidate_id: Option<CandidateId>) -> Result<LedgerEvent> { self.send_write(WriteOp::TpeTrial(run_id, trial, candidate_id)).await }
    /// Persists an evolved strategy policy history row.
    pub async fn insert_strategy(&self, run_id: RunId, policy: StrategyPolicy, window: Option<WindowMetrics>) -> Result<LedgerEvent> { self.send_write(WriteOp::Strategy(run_id, policy, window)).await }
    /// Persists a forensic paradigm hypothesis attempt and emits `paradigm_recorded`.
    pub async fn insert_paradigm_attempt(&self, run_id: RunId, attempt: ParadigmAttempt) -> Result<LedgerEvent> { self.send_write(WriteOp::ParadigmAttempt(run_id, Box::new(attempt))).await }
    /// Flushes SQLite WAL and fsyncs the JSONL ledger for `run_id`.
    pub async fn checkpoint(&self, run_id: RunId) -> Result<()> { self.send(|r| PersistCommand::Checkpoint(run_id, r)).await }
    /// Gracefully flushes queued writes, clears idle readers, and stops the writer thread.
    pub async fn shutdown(&self) -> Result<()> {
        if let Ok(mut conns) = self.read_pool.conns.lock() { conns.clear(); }
        self.send(PersistCommand::Shutdown).await
    }
    /// Replays a run's JSONL forensic ledger losslessly.
    pub async fn replay(&self, run_id: RunId) -> Result<crate::storage::ledger::ReplayState> {
        let ledger = self.ledger.clone();
        tokio::task::spawn_blocking(move || ledger.replay(&run_id)).await.map_err(|e| EvolveError::Internal(format!("replay join error: {e}")))?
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
    }

    async fn read_only<T: Send + 'static>(&self, f: impl FnOnce(&SqliteStore, &Path) -> Result<T> + Send + 'static) -> Result<T> {
        let (pool, sd) = (Arc::clone(&self.read_pool), self.config.state_dir.clone());
        tokio::task::spawn_blocking(move || {
            let store = match pool.conns.lock().ok().and_then(|mut v| v.pop()) {
                Some(s) => s,
                None => SqliteStore::open_read_only(&pool.db_path)?,
            };
            let res = f(&store, &sd);
            if let Ok(mut v) = pool.conns.lock() && v.len() < 4 { v.push(store); }
            res
        }).await.map_err(|e| EvolveError::Internal(format!("sqlite read join error: {e}")))?
    }

    async fn send_write(&self, op: WriteOp) -> Result<LedgerEvent> { self.send(|r| PersistCommand::Write(op, r)).await }
    async fn send<T>(&self, make: impl FnOnce(oneshot::Sender<Result<T>>) -> PersistCommand) -> Result<T> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(make(tx)).await.map_err(|_| EvolveError::InvalidState("persistence actor channel closed".to_owned()))?;
        rx.await.map_err(|_| EvolveError::InvalidState("persistence actor dropped reply".to_owned()))?
    }
}

#[async_trait]
impl ForensicLedger for PersistenceHandle {
    async fn append(&self, run_id: &RunId, kind: &str, candidate_id: Option<CandidateId>, island_id: Option<IslandId>, payload: serde_json::Value) -> Result<LedgerEvent> {
        self.send(|r| PersistCommand::AppendEvent(run_id.clone(), kind.to_owned(), candidate_id, island_id, payload, r)).await
    }
    async fn read_since(&self, run_id: &RunId, after_seq: Option<EventSeq>, limit: usize) -> Result<Vec<LedgerEvent>> {
        self.ledger.read_since(run_id, after_seq, limit).await
    }
    async fn verify_chain(&self, run_id: &RunId) -> Result<bool> { self.ledger.verify_chain(run_id).await }
}

fn run_json(r: &RunRecord, meta: bool) -> Result<String> {
    Ok(serde_json::to_string(&RunEventPayload {
        accepted_count: r.accepted_count, best_candidate_id: r.best_candidate_id, best_score: r.best_score,
        git_accepted_oid: r.git_accepted_oid.as_ref(), iteration: r.iteration,
        preset: meta.then_some(r.preset.as_str()), rejected_count: r.rejected_count,
        status: meta.then_some(r.status.as_str()), total_cost_usd: r.total_cost_usd, total_evaluations: r.total_evaluations,
    })?)
}
fn wrap_json<T: Serialize>(key: &str, val: &T) -> Result<String> {
    let mut s = String::with_capacity(256);
    s.push_str("{\""); s.push_str(key); s.push_str("\":");
    s.push_str(&serde_json::to_string(val)?);
    s.push('}');
    Ok(s)
}
fn cell_json(c: &MapEliteCellRow) -> Result<String> {
    Ok(serde_json::to_string(&MapEliteEventPayload { candidate_id: c.candidate_id, cell_key: &c.cell_key, island_id: c.island_id.index(), score: c.score })?)
}

#[allow(clippy::too_many_arguments)]
fn emit_event(
    writers: &mut HashMap<RunId, RunLedgerWriter>, ledger: &JsonlLedger,
    events_tx: &broadcast::Sender<PersistenceEvent>, run_id: &RunId, kind: &str,
    cid: Option<CandidateId>, iid: Option<IslandId>, json: &str, build_return: bool,
) -> Result<(EventSeq, Option<LedgerEvent>)> {
    if !writers.contains_key(run_id) { writers.insert(run_id.clone(), RunLedgerWriter::open(ledger, run_id)?); }
    let w = writers.get_mut(run_id).expect("writer inserted");
    let (seq, timestamp, prev_hash, hash) = match w.write_event(run_id, kind, cid, iid, json) {
        Ok(m) => m,
        Err(e) => { writers.remove(run_id); return Err(e); }
    };
    let has_rx = events_tx.receiver_count() > 0;
    if !build_return && !has_rx { return Ok((seq, None)); }
    let ev = LedgerEvent { seq, run_id: run_id.clone(), timestamp, kind: kind.to_owned(), candidate_id: cid, island_id: iid, payload: serde_json::from_str(json)?, prev_hash, hash };
    if has_rx { let _ = events_tx.send(PersistenceEvent { seq, event: ev.clone() }); }
    Ok((seq, build_return.then_some(ev)))
}

fn flush_writer(writers: &mut HashMap<RunId, RunLedgerWriter>, run_id: &RunId, fsync: bool) -> Result<()> {
    if let Some(w) = writers.get_mut(run_id) && let Err(e) = w.flush(fsync) {
        writers.remove(run_id);
        return Err(e);
    }
    Ok(())
}

fn handle_write_op(
    store: &SqliteStore, ledger: &JsonlLedger, cfg: &PersistenceConfig,
    events_tx: &broadcast::Sender<PersistenceEvent>, writers: &mut HashMap<RunId, RunLedgerWriter>,
    blobs: &mut HashMap<RunId, BlobStore>, op: WriteOp,
) -> Result<LedgerEvent> {
    let existed = if let WriteOp::Run(ref r) = op { store.get_run(&r.id)?.is_some() } else { false };
    let rid = match &op {
        WriteOp::Run(r) => &r.id, WriteOp::Candidate(p) => &p.run_id, WriteOp::Measurement(r, _)
        | WriteOp::Pareto(r, _, _) | WriteOp::Bandit(r, _, _) | WriteOp::Insight(r, _)
        | WriteOp::TpeTrial(r, _, _) | WriteOp::Strategy(r, _, _) | WriteOp::ParadigmAttempt(r, _) => r,
        WriteOp::Island(i) => &i.run_id, WriteOp::MapElite(c) => &c.run_id,
    }.clone();
    let blob = blobs.entry(rid.clone()).or_insert_with(|| BlobStore::for_run_lazy(&cfg.state_dir, &rid));
    store.begin_immediate()?;
    let meta = (|| -> Result<(&'static str, Option<CandidateId>, Option<IslandId>, String)> {
        Ok(match op {
            WriteOp::Run(r) => {
                store.upsert_run(&r)?;
                (if existed { event_kinds::RUN_UPDATED } else { event_kinds::RUN_CREATED }, None, None, run_json(&r, true)?)
            }
            WriteOp::Candidate(p) => {
                store.upsert_candidate(&p, Some(blob))?;
                (event_kinds::CANDIDATE_RECORDED, Some(p.id), Some(p.island_id), wrap_json("program", &p)?)
            }
            WriteOp::Measurement(r, rep) => {
                store.insert_measurement(&r, &rep, Some(blob))?;
                (event_kinds::MEASUREMENT_RECORDED, Some(rep.candidate_id), None, wrap_json("report", &rep)?)
            }
            WriteOp::Island(i) => {
                store.upsert_island(&i)?;
                (event_kinds::ISLAND_UPDATED, None, Some(i.island_id), wrap_json("island", &i)?)
            }
            WriteOp::MapElite(c) => {
                store.upsert_map_elite_cell(&c)?;
                (event_kinds::MAP_ELITE_UPDATED, Some(c.candidate_id), Some(c.island_id), cell_json(&c)?)
            }
            WriteOp::Pareto(r, ft, rows) => {
                store.replace_pareto_frontier(&r, &ft, &rows)?;
                (event_kinds::PARETO_REPLACED, None, None, serde_json::to_string(&ParetoEventPayload { count: rows.len(), frontier_type: &ft })?)
            }
            WriteOp::Bandit(r, n, st) => {
                store.upsert_bandit_state(&r, &n, &st)?;
                (event_kinds::BANDIT_UPDATED, None, None, format!("{{\"name\":{},\"state\":{}}}", serde_json::to_string(&n)?, serde_json::to_string(&st)?))
            }
            WriteOp::Insight(r, ins) => {
                store.insert_insight(&r, &ins)?;
                (event_kinds::INSIGHT_RECORDED, None, None, wrap_json("insight", &ins)?)
            }
            WriteOp::TpeTrial(r, t, c) => {
                store.upsert_tpe_trial(&r, &t, c)?;
                (event_kinds::TPE_TRIAL_RECORDED, c, None, wrap_json("trial", &t)?)
            }
            WriteOp::Strategy(r, p, w) => {
                store.insert_strategy(&r, &p, w.as_ref())?;
                (event_kinds::STRATEGY_RECORDED, None, None, format!("{{\"policy\":{},\"window\":{}}}", serde_json::to_string(&serde_json::to_value(&p)?)?, serde_json::to_string(&serde_json::to_value(&w)?)?))
            }
            WriteOp::ParadigmAttempt(r, a) => {
                store.insert_paradigm_attempt(&r, &a)?;
                let cid = a.candidate_id.as_deref().and_then(|s| s.parse::<CandidateId>().ok());
                (event_kinds::PARADIGM_RECORDED, cid, None, wrap_json("attempt", &a)?)
            }
        })
    })();
    let res = meta.and_then(|(kind, cid, iid, json)| {
        let ev = emit_event(writers, ledger, events_tx, &rid, kind, cid, iid, &json, true)?.1.expect("event returned");
        flush_writer(writers, &rid, cfg.fsync_ledger)?;
        Ok(ev)
    });
    match res { Ok(ev) => { store.commit()?; Ok(ev) } Err(e) => { store.rollback(); Err(e) } }
}

#[allow(clippy::too_many_arguments)]
fn handle_command(
    store: &SqliteStore, ledger: &JsonlLedger, cfg: &PersistenceConfig,
    events_tx: &broadcast::Sender<PersistenceEvent>, writers: &mut HashMap<RunId, RunLedgerWriter>,
    blobs: &mut HashMap<RunId, BlobStore>, cmd: PersistCommand,
) {
    match cmd {
        PersistCommand::Write(op, reply) => { let _ = reply.send(handle_write_op(store, ledger, cfg, events_tx, writers, blobs, op)); }
        PersistCommand::CommitBundle(b, reply) => {
            let res = (|| {
                let blob = blobs.entry(b.run_id.clone()).or_insert_with(|| BlobStore::for_run_lazy(&cfg.state_dir, &b.run_id));
                store.begin_immediate()?;
                let db = (|| -> Result<()> {
                    store.upsert_candidate(&b.program, Some(blob))?;
                    if let Some(ref rep) = b.measurement { store.insert_measurement(&b.run_id, rep, Some(blob))?; }
                    if let Some(ref cell) = b.map_elite_cell { store.upsert_map_elite_cell(cell)?; }
                    if let Some(ref run) = b.run_update { store.upsert_run(run)?; }
                    Ok(())
                })();
                if let Err(e) = db { store.rollback(); return Err(e); }
                let seq = (|| -> Result<EventSeq> {
                    let mut seq = emit_event(writers, ledger, events_tx, &b.run_id, event_kinds::CANDIDATE_RECORDED, Some(b.program.id), Some(b.program.island_id), &wrap_json("program", &b.program)?, false)?.0;
                    if let Some(ref rep) = b.measurement { seq = emit_event(writers, ledger, events_tx, &b.run_id, event_kinds::MEASUREMENT_RECORDED, Some(rep.candidate_id), None, &wrap_json("report", rep)?, false)?.0; }
                    if let Some(ref cell) = b.map_elite_cell { seq = emit_event(writers, ledger, events_tx, &b.run_id, event_kinds::MAP_ELITE_UPDATED, Some(cell.candidate_id), Some(cell.island_id), &cell_json(cell)?, false)?.0; }
                    if let Some(ref run) = b.run_update { seq = emit_event(writers, ledger, events_tx, &b.run_id, event_kinds::RUN_UPDATED, None, None, &run_json(run, false)?, false)?.0; }
                    flush_writer(writers, &b.run_id, cfg.fsync_ledger)?;
                    Ok(seq)
                })();
                match seq { Ok(s) => { store.commit()?; Ok(s) } Err(e) => { writers.remove(&b.run_id); store.rollback(); Err(e) } }
            })();
            let _ = reply.send(res);
        }
        PersistCommand::AppendEvent(rid, kind, cid, iid, payload, reply) => {
            let res = (|| -> Result<LedgerEvent> {
                let j = serde_json::to_string(&payload)?;
                let ev = emit_event(writers, ledger, events_tx, &rid, &kind, cid, iid, &j, true)?.1.expect("event returned");
                flush_writer(writers, &rid, cfg.fsync_ledger)?;
                Ok(ev)
            })();
            let _ = reply.send(res);
        }
        PersistCommand::Checkpoint(rid, reply) => {
            let res = (|| {
                flush_writer(writers, &rid, true)?;
                let _ = store.checkpoint_wal()?;
                let json = format!("{{\"timestamp\":{}}}", serde_json::to_string(&Utc::now().to_rfc3339())?);
                let _ = emit_event(writers, ledger, events_tx, &rid, event_kinds::CHECKPOINT_CREATED, None, None, &json, false)?;
                flush_writer(writers, &rid, true)
            })();
            let _ = reply.send(res);
        }
        PersistCommand::Shutdown(reply) => {
            let mut first_err = None;
            for w in writers.values_mut() { if let Err(e) = w.flush(cfg.fsync_ledger) && first_err.is_none() { first_err = Some(e); } }
            writers.clear();
            let res = store.checkpoint_wal().map(|_| ());
            let _ = reply.send(first_err.map_or(res, Err));
        }
    }
}
