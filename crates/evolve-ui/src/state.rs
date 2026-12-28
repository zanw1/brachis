//! Data transfer objects, `UiDataSource` abstraction, and read-only WAL SQLite reader.

use std::{collections::{BTreeMap, BTreeSet}, fs, path::{Path, PathBuf}, sync::{Arc, Mutex}, time::Duration};
use async_trait::async_trait;
use axum::{Json, http::StatusCode, response::{IntoResponse, Response}};
use chrono::{DateTime, Utc};
use evolve_core::{
    CandidateId, EvalReport, EvalStatus, InsightSnapshot, IslandId, ParadigmAttempt,
    ParadigmScheduler, Program, RunId, TpeTrial, compute_amdahl_attribution,
    find_disjoint_specialist_pair,
    archive::pareto::{FrontierKey, find_dominator_programs},
    selection::bandit::{BanditStateCodec, SHINKA_STATE_FORMAT},
    storage::{BlobStore, InsightHistoryRow, JsonlLedger, MapEliteCellRow, PersistenceEvent, PersistenceHandle, RunRecord, SqliteStore, StrategyHistoryRow, sanitize_segment},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use similar::{ChangeTag, TextDiff};
use tokio::sync::broadcast;

pub use evolve_core::storage::{IslandStateRow as IslandDto, MeasurementDetailRow as MeasurementRowDto, ParetoRow as ParetoEntryDto};

/// Default poll interval for cross-process SQLite `PRAGMA data_version` detection.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(500);
const MAX_DIFF_LINES: usize = 2_000;
const PARADIGM_SCHEDULER_KEY: &str = "paradigm_scheduler_state";
const PHASE_BREAKDOWN_KEY: &str = "phase_breakdown_state";

/// Error returned by UI data source operations and REST handlers.
#[derive(Debug, thiserror::Error)]
pub enum UiError {
    #[error("not found: {0}")] NotFound(String),
    #[error("bad request: {0}")] BadRequest(String),
    #[error("storage error: {0}")] Storage(String),
    #[error("internal error: {0}")] Internal(String),
}
impl From<evolve_core::EvolveError> for UiError { fn from(e: evolve_core::EvolveError) -> Self { Self::Storage(e.to_string()) } }
impl From<serde_json::Error> for UiError { fn from(e: serde_json::Error) -> Self { Self::Internal(e.to_string()) } }
impl IntoResponse for UiError {
    fn into_response(self) -> Response {
        let s = match self { Self::NotFound(_) => StatusCode::NOT_FOUND, Self::BadRequest(_) => StatusCode::BAD_REQUEST, _ => StatusCode::INTERNAL_SERVER_ERROR };
        (s, Json(json!({ "error": self.to_string(), "status": s.as_u16() }))).into_response()
    }
}

/// Broadcast payload emitted over the `/events` SSE endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiSseEvent {
    pub event: String, #[serde(skip_serializing_if = "Option::is_none")] pub seq: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")] pub run_id: Option<String>, pub kind: String, pub data: Value,
}
impl UiSseEvent {
    /// Converts an in-process [`PersistenceEvent`] into an SSE payload.
    pub fn from_persistence(ev: &PersistenceEvent) -> Self {
        let e = &ev.event;
        let data = json!({ "seq": ev.seq.0, "run_id": e.run_id.as_str(), "kind": e.kind, "candidate_id": e.candidate_id.map(|c| c.to_string()), "island_id": e.island_id.map(IslandId::index), "timestamp": e.timestamp.to_rfc3339() });
        Self { event: "update".into(), seq: Some(ev.seq.0), run_id: Some(e.run_id.as_str().into()), kind: e.kind.clone(), data }
    }
}

/// Shared application state injected into the Axum UI router.
#[derive(Clone)]
pub struct UiState { pub data_source: Arc<dyn UiDataSource>, pub event_tx: Option<broadcast::Sender<UiSseEvent>>, pub poll_interval: Duration, pub default_run_id: Option<String> }
impl UiState {
    /// Creates standalone UI state reading read-only WAL SQLite DBs under `state_dir`.
    pub fn from_state_dir(state_dir: impl Into<PathBuf>) -> Self { Self::with_data_source(Arc::new(SqliteUiDataSource::new(state_dir.into())), None) }
    /// Creates UI state attached to a live in-process [`PersistenceHandle`].
    pub fn from_persistence(handle: &PersistenceHandle) -> Self {
        let (tx, _) = broadcast::channel::<UiSseEvent>(1024);
        let (mut rx, tx_bg) = (handle.subscribe(), tx.clone());
        tokio::spawn(async move {
            loop {
                match rx.recv().await {
                    Ok(ev) => { let _ = tx_bg.send(UiSseEvent::from_persistence(&ev)); }
                    Err(broadcast::error::RecvError::Lagged(n)) => { let _ = tx_bg.send(UiSseEvent { event: "resync".into(), seq: None, run_id: None, kind: "lagged".into(), data: json!({ "reason": "lagged", "skipped": n }) }); }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });
        Self::with_data_source(Arc::new(SqliteUiDataSource::with_state_and_db(handle.config().state_dir.clone(), handle.db_path().into())), Some(tx))
    }
    /// Creates UI state from a custom data source and optional broadcast channel.
    pub fn with_data_source(data_source: Arc<dyn UiDataSource>, event_tx: Option<broadcast::Sender<UiSseEvent>>) -> Self { Self { data_source, event_tx, poll_interval: DEFAULT_POLL_INTERVAL, default_run_id: None } }
    /// Overrides the SQLite `PRAGMA data_version` polling interval (minimum 25 ms).
    pub fn with_poll_interval(mut self, interval: Duration) -> Self { self.poll_interval = interval.max(Duration::from_millis(25)); self }
    /// Sets the default run ID highlighted by the frontend on load.
    pub fn with_default_run_id(mut self, run_id: Option<String>) -> Self { self.default_run_id = run_id; self }
}

macro_rules! dtos { ($($name:ident { $($f:ident : $t:ty),* $(,)? })*) => { $(#[derive(Debug, Clone, Serialize, Deserialize)] pub struct $name { $(pub $f: $t),* })* }; }
dtos! {
    RunSummaryDto { id: String, name: Option<String>, preset: String, status: String, baseline_score: Option<f64>, best_score: Option<f64>, best_candidate_id: Option<String>, iteration: u64, max_iterations: u64, total_evaluations: u64, accepted_count: u64, rejected_count: u64, stagnation_steps: u64, total_cost_usd: f64, max_cost_usd: Option<f64>, num_islands: usize, db_path: String, created_at: DateTime<Utc>, updated_at: DateTime<Utc> }
    CurvePointDto { candidate_id: String, iteration: u64, generation: u64, island_id: usize, score: Option<f64>, incumbent_score: Option<f64>, cpu_us: Option<f64>, incumbent_cpu_us: Option<f64>, status: String, accepted: bool, gate_label: String, variation_op: Option<String>, migrant: bool, is_new_best: bool, created_at: DateTime<Utc> }
    CandidateSummaryDto { id: String, parent_id: Option<String>, island_id: usize, generation: u64, iteration_found: u64, score: Option<f64>, cpu_us: Option<f64>, status: String, accepted: bool, variation_op: Option<String>, migrant: bool, offspring_count: u64, language: String, created_at: DateTime<Utc> }
    BudgetDto { total_cost_usd: f64, max_cost_usd: Option<f64>, total_tokens: u64, max_total_tokens: Option<u64>, cost_ratio: Option<f64>, token_ratio: Option<f64> }
    HotspotDto { function: String, location: String, pct_time: Option<f64>, self_time_ms: Option<f64> }
    ProgramDetailDto { id: String, run_id: String, parent_id: Option<String>, secondary_parent_ids: Vec<String>, island_id: usize, generation: u64, iteration_found: u64, language: String, code_hash: String, git_oid: Option<String>, code: String, code_truncated: bool, score: Option<f64>, cpu_us: Option<f64>, status: String, accepted: bool, gate_label: String, variation_op: Option<String>, migrant: bool, offspring_count: u64, metrics: BTreeMap<String, Value>, features: BTreeMap<String, Value>, per_task_scores: BTreeMap<String, Value>, scalar_scores: BTreeMap<String, Value>, metadata: BTreeMap<String, Value>, error_message: Option<String>, stdout_excerpt: String, stderr_excerpt: String, trace_summary: Option<String>, hotspots: Vec<HotspotDto>, measurements: Vec<MeasurementRowDto>, created_at: DateTime<Utc> }
    DiffLineDto { kind: String, old_line: Option<usize>, new_line: Option<usize>, text: String }
    DiffResponseDto { candidate_id: String, parent_id: Option<String>, secondary_parent_ids: Vec<String>, is_seed: bool, added: usize, removed: usize, truncated: bool, unified: String, lines: Vec<DiffLineDto> }
    MapEliteCellDto { island_id: usize, cell_key: String, candidate_id: String, score: Option<f64>, cpu_us: Option<f64>, features: BTreeMap<String, f64>, variation_op: Option<String>, status: String, generation: u64, migrant: bool, updated_at: DateTime<Utc> }
    FeatureBoundDto { name: String, min: f64, max: f64 }
    MapElitesDto { run_id: String, feature_dimensions: Vec<String>, available_dimensions: Vec<String>, feature_bins: usize, scaling: String, selected_island: Option<usize>, islands: Vec<usize>, total_capacity: usize, occupied_cells: usize, fill_rate: f64, bounds: Vec<FeatureBoundDto>, cells: Vec<MapEliteCellDto> }
    ParetoCandidateDto { candidate_id: String, island_id: usize, generation: u64, score: Option<f64>, cpu_us: Option<f64>, status: String, variation_op: Option<String>, is_frontier: bool, frontier_keys: Vec<String>, values: BTreeMap<String, f64> }
    ParetoDto { run_id: String, source: String, frontier_types: Vec<String>, selected_type: Option<String>, dimensions: Vec<String>, frontier_count: usize, dominated_count: usize, entries: Vec<ParetoEntryDto>, candidates: Vec<ParetoCandidateDto> }
    TreeNodeDto { id: String, parent_id: Option<String>, secondary_parent_ids: Vec<String>, island_id: usize, generation: u64, iteration_found: u64, score: Option<f64>, cpu_us: Option<f64>, status: String, accepted: bool, variation_op: Option<String>, migrant: bool, offspring_count: u64, is_best: bool, created_at: DateTime<Utc> }
    TreeEdgeDto { from: String, to: String, kind: String }
    LineageTreeDto { run_id: String, nodes: Vec<TreeNodeDto>, edges: Vec<TreeEdgeDto>, max_generation: u64 }
    BanditArmDto { name: String, score: Option<f64>, n_submitted: f64, n_completed: f64, effective_n: f64, virtual_loss: f64, n_failed: f64, failure_ema: f64, mean_cost: Option<f64>, total_cost: f64, raw_extra: BTreeMap<String, Value> }
    BanditStateDto { name: String, format: String, non_finite_fields: Vec<String>, baseline: Option<f64>, obs_min: Option<f64>, obs_max: Option<f64>, arms: Vec<BanditArmDto>, raw_state: Value, updated_at: DateTime<Utc> }
    BanditDto { run_id: String, budget: BudgetDto, schedulers: Vec<BanditStateDto> }
    MigrationEventDto { seq: Option<u64>, kind: String, candidate_id: Option<String>, from_island: Option<usize>, to_island: Option<usize>, reason: String, timestamp: DateTime<Utc> }
    MigrationsDto { run_id: String, islands: Vec<IslandDto>, migrations: Vec<MigrationEventDto> }
}
/// Aggregated snapshot payload backing the Overview & Curves view.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSnapshotDto {
    pub run: RunSummaryDto,
    pub data_version: i64,
    pub archive_fill_ratio: f64,
    pub map_elites_occupied: usize,
    pub map_elites_capacity: usize,
    pub pareto_count: usize,
    pub best_cpu_us: Option<f64>,
    pub baseline_cpu_us: Option<f64>,
    pub feature_dimensions: Vec<String>,
    pub feature_bins: usize,
    pub budget: BudgetDto,
    pub curve: Vec<CurvePointDto>,
    pub top_candidates: Vec<CandidateSummaryDto>,
    pub islands: Vec<IslandDto>,
    pub latest_insight: Option<InsightSnapshot>,
    #[serde(default)]
    pub search_mode: Option<String>,
    #[serde(default)]
    pub phase_breakdown_ms: BTreeMap<String, f64>,
    #[serde(default)]
    pub compile_tax_pct: Option<f64>,
}
/// Persisted paradigm attempt row formatted for the Dead-End Paradigm Ledger table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParadigmAttemptDto {
    pub id: String,
    pub paradigm: String,
    #[serde(default)]
    pub search_mode: Option<String>,
    pub status: String,
    #[serde(default)]
    pub baseline_score: Option<f64>,
    #[serde(default)]
    pub achieved_score: Option<f64>,
    #[serde(default)]
    pub delta: Option<f64>,
    pub hypothesis: String,
    #[serde(default)]
    pub failure_reason: Option<String>,
    #[serde(default)]
    pub evidence_summary: Option<String>,
    pub created_at: DateTime<Utc>,
}
impl From<ParadigmAttempt> for ParadigmAttemptDto {
    fn from(a: ParadigmAttempt) -> Self {
        let baseline_score = finite_opt(a.baseline_score);
        let achieved_score = finite_opt(a.achieved_score);
        let delta = match (achieved_score, baseline_score) {
            (Some(ach), Some(base)) => finite_opt(Some(ach - base)),
            _ => None,
        };
        Self {
            id: a.id,
            paradigm: a.paradigm,
            search_mode: a.search_mode.map(|m| m.as_str().to_owned()),
            status: a.status.as_str().to_owned(),
            baseline_score,
            achieved_score,
            delta,
            hypothesis: a.hypothesis,
            failure_reason: a.failure_reason,
            evidence_summary: a.evidence_summary,
            created_at: a.created_at,
        }
    }
}
/// Insights, strategy history, TPE trials, and refuted/abandoned paradigm attempts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsightsDto {
    pub run_id: String,
    pub latest: Option<InsightRowDto>,
    pub history: Vec<InsightRowDto>,
    pub strategies: Vec<StrategyHistoryRow>,
    pub tpe_trials: Vec<TpeTrial>,
    #[serde(default)]
    pub dead_ends: Vec<ParadigmAttemptDto>,
}
/// Persisted insight history row flattened for backwards-compatible JSON wire format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsightRowDto { pub id: i64, #[serde(flatten)] pub insight: InsightSnapshot }

/// Read-only data provider interface backing all REST endpoints and SSE polling.
#[async_trait]
pub trait UiDataSource: Send + Sync {
    async fn list_runs(&self) -> Result<Vec<RunSummaryDto>, UiError>;
    async fn get_snapshot(&self, run_id: &str) -> Result<RunSnapshotDto, UiError>;
    async fn get_program(&self, run_id: &str, pid: CandidateId) -> Result<ProgramDetailDto, UiError>;
    async fn get_diff(&self, run_id: &str, pid: CandidateId) -> Result<DiffResponseDto, UiError>;
    async fn get_map_elites(&self, run_id: &str, island_id: Option<usize>) -> Result<MapElitesDto, UiError>;
    async fn get_pareto(&self, run_id: &str, frontier_type: Option<&str>) -> Result<ParetoDto, UiError>;
    async fn get_tree(&self, run_id: &str) -> Result<LineageTreeDto, UiError>;
    async fn get_bandit(&self, run_id: &str) -> Result<BanditDto, UiError>;
    async fn get_migrations(&self, run_id: &str) -> Result<MigrationsDto, UiError>;
    async fn get_insights(&self, run_id: &str) -> Result<InsightsDto, UiError>;
    async fn poll_data_versions(&self) -> Result<BTreeMap<String, i64>, UiError>;
}

/// Read-only WAL SQLite data source supporting `<state_dir>/evolve.db` and `<state_dir>/runs/<id>/evolve.db`.
pub struct SqliteUiDataSource { state_dir: PathBuf, explicit_db: Option<PathBuf>, watchers: Arc<Mutex<BTreeMap<PathBuf, SqliteStore>>> }
impl SqliteUiDataSource {
    /// Constructs a data source rooted at an `.evolve` state directory (or single `.db` path).
    pub fn new(state_dir: PathBuf) -> Self { let explicit_db = state_dir.is_file().then(|| state_dir.clone()); Self { state_dir, explicit_db, watchers: Arc::new(Mutex::new(BTreeMap::new())) } }
    /// Constructs a data source targeting a known live SQLite DB path plus `state_dir` for blobs/ledger.
    pub fn with_state_and_db(state_dir: PathBuf, db_path: PathBuf) -> Self { Self { state_dir, explicit_db: Some(db_path), watchers: Arc::new(Mutex::new(BTreeMap::new())) } }
    fn discover_db_paths(&self) -> Vec<PathBuf> { discover_sqlite_dbs(&self.state_dir, self.explicit_db.as_deref()) }
    fn blob_store_for(&self, db_path: &Path, run_id: &RunId) -> Option<BlobStore> {
        let shared = self.state_dir.join("runs").join(sanitize_segment(run_id.as_str())).join("blobs");
        db_path.parent().map(|p| p.join("blobs")).filter(|p| p.is_dir()).or_else(|| shared.is_dir().then_some(shared)).and_then(|d| BlobStore::at_dir(d).ok())
    }
    fn ledger_path_for(&self, db_path: &Path, run_id: &RunId) -> Option<PathBuf> {
        db_path.parent().map(|p| p.join("ledger.jsonl")).filter(|p| p.is_file()).or_else(|| Some(JsonlLedger::new(&self.state_dir).ledger_path(run_id)).filter(|p| p.is_file()))
    }
    fn read_data_version_for(&self, path: &Path) -> i64 {
        let Ok(mut map) = self.watchers.lock() else { return 0; };
        if !map.contains_key(path) && let Ok(s) = SqliteStore::open_read_only(path) { map.insert(path.to_path_buf(), s); }
        map.get(path).and_then(|s| s.connection().query_row("PRAGMA data_version;", [], |r| r.get::<_, i64>(0)).ok()).unwrap_or(0)
    }
    async fn run_blocking<F, T>(&self, f: F) -> Result<T, UiError> where F: FnOnce(&Self) -> Result<T, UiError> + Send + 'static, T: Send + 'static {
        let ds = Self { state_dir: self.state_dir.clone(), explicit_db: self.explicit_db.clone(), watchers: Arc::clone(&self.watchers) };
        tokio::task::spawn_blocking(move || f(&ds)).await.map_err(|e| UiError::Internal(format!("blocking query join failed: {e}")))?
    }
    async fn with_run<F, T>(&self, run_id: &str, f: F) -> Result<T, UiError> where F: FnOnce(&Self, String, &Path, RunRecord, &SqliteStore) -> Result<T, UiError> + Send + 'static, T: Send + 'static {
        let rid = run_id.to_owned();
        self.run_blocking(move |ds| {
            validate_run_id(&rid)?;
            let slug = RunId::from_slug(&rid);
            for path in ds.discover_db_paths() {
                if let Ok(store) = SqliteStore::open_read_only(&path) && let Ok(Some(run)) = store.get_run(&slug) { return f(ds, rid, &path, run, &store); }
            }
            Err(UiError::NotFound(format!("run '{rid}' not found")))
        }).await
    }
    fn load_candidate(&self, path: &Path, run: &RunRecord, store: &SqliteStore, pid: CandidateId, rid: &str) -> Result<(Program, Option<BlobStore>), UiError> {
        let blobs = self.blob_store_for(path, &run.id);
        let prog = store.get_candidate(pid, blobs.as_ref())?.filter(|p| p.run_id == run.id).ok_or_else(|| UiError::NotFound(format!("candidate '{pid}' not found in run '{rid}'")))?;
        Ok((prog, blobs))
    }
}

#[async_trait]
impl UiDataSource for SqliteUiDataSource {
    async fn list_runs(&self) -> Result<Vec<RunSummaryDto>, UiError> {
        self.run_blocking(|ds| {
            let mut by_id: BTreeMap<String, RunSummaryDto> = BTreeMap::new();
            for path in ds.discover_db_paths() {
                let Ok(store) = SqliteStore::open_read_only(&path) else { continue; };
                let path_str = path.to_string_lossy().into_owned();
                for r in store.list_runs(500).unwrap_or_default() {
                    let dto = run_to_summary(&r, path_str.clone());
                    if by_id.get(&dto.id).is_none_or(|p| dto.updated_at >= p.updated_at) { by_id.insert(dto.id.clone(), dto); }
                }
            }
            let mut out: Vec<RunSummaryDto> = by_id.into_values().collect();
            out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.id.cmp(&b.id)));
            Ok(out)
        }).await
    }
    async fn get_snapshot(&self, run_id: &str) -> Result<RunSnapshotDto, UiError> { self.with_run(run_id, |ds, _, p, r, s| build_snapshot(ds, p, r, s)).await }
    async fn get_program(&self, run_id: &str, pid: CandidateId) -> Result<ProgramDetailDto, UiError> {
        self.with_run(run_id, move |ds, rid, p, r, s| {
            let (prog, _) = ds.load_candidate(p, &r, s, pid, &rid)?;
            let meas = s.list_measurement_details(&r.id, pid)?.into_iter().map(|mut m| { m.primary_score = finite_opt(m.primary_score); m.runtime_ms = finite_opt(m.runtime_ms); m.cost_usd = finite_opt(m.cost_usd); m }).collect();
            Ok(build_program_detail(&prog, meas))
        }).await
    }
    async fn get_diff(&self, run_id: &str, pid: CandidateId) -> Result<DiffResponseDto, UiError> {
        self.with_run(run_id, move |ds, rid, p, r, s| {
            let (child, blobs) = ds.load_candidate(p, &r, s, pid, &rid)?;
            let pcode = child.parent_id.and_then(|id| s.get_candidate(id, blobs.as_ref()).ok().flatten()).map(|x| x.code).unwrap_or_default();
            Ok(compute_diff_dto(&child, &pcode))
        }).await
    }
    async fn get_map_elites(&self, run_id: &str, island_id: Option<usize>) -> Result<MapElitesDto, UiError> {
        self.with_run(run_id, move |_, rid, _, r, s| {
            let f = island_id.map(IslandId::new);
            let cells = s.list_map_elite_cells(&r.id, f)?;
            let all = if f.is_some() { s.list_map_elite_cells(&r.id, None)? } else { cells.clone() };
            Ok(build_map_elites_dto(rid, &r, island_id, cells, &all, &s.list_candidates_for_run(&r.id, None)?))
        }).await
    }
    async fn get_pareto(&self, run_id: &str, frontier_type: Option<&str>) -> Result<ParetoDto, UiError> {
        let ft = frontier_type.map(ToOwned::to_owned);
        self.with_run(run_id, move |_, rid, _, r, s| Ok(build_pareto_dto(&rid, ft.as_deref(), s.list_pareto_frontier(&r.id, None)?, &s.list_candidates_for_run(&r.id, None)?))).await
    }
    async fn get_tree(&self, run_id: &str) -> Result<LineageTreeDto, UiError> {
        self.with_run(run_id, move |_, rid, _, r, s| Ok(build_tree_dto(rid, r.best_candidate_id, &s.list_candidates_for_run(&r.id, None)?))).await
    }
    async fn get_bandit(&self, run_id: &str) -> Result<BanditDto, UiError> {
        self.with_run(run_id, move |_, rid, _, r, s| {
            let schedulers = s.list_bandit_states(&r.id)?.into_iter().map(|b| parse_bandit_state(b.name, b.state, b.updated_at)).collect();
            Ok(BanditDto { run_id: rid, budget: compute_budget(&r, &s.list_candidates_for_run(&r.id, None)?), schedulers })
        }).await
    }
    async fn get_migrations(&self, run_id: &str) -> Result<MigrationsDto, UiError> {
        self.with_run(run_id, move |ds, rid, p, r, s| Ok(MigrationsDto { run_id: rid, islands: sanitize_islands(s.list_islands(&r.id)?), migrations: collect_migrations(&s.list_candidates_for_run(&r.id, None)?, ds.ledger_path_for(p, &r.id).as_deref()) })).await
    }
    async fn get_insights(&self, run_id: &str) -> Result<InsightsDto, UiError> {
        self.with_run(run_id, move |_, rid, _, r, s| {
            let history: Vec<InsightRowDto> = s.list_insights(&r.id, 50)?.into_iter().map(|InsightHistoryRow { id, insight }| InsightRowDto { id, insight }).collect();
            let dead_ends: Vec<ParadigmAttemptDto> = s.list_dead_ends(&r.id, 50)?.into_iter().map(ParadigmAttemptDto::from).collect();
            Ok(InsightsDto { run_id: rid, latest: history.first().cloned(), history, strategies: s.list_strategies(&r.id)?, tpe_trials: s.list_tpe_trials(&r.id)?, dead_ends })
        }).await
    }
    async fn poll_data_versions(&self) -> Result<BTreeMap<String, i64>, UiError> {
        self.run_blocking(|ds| Ok(ds.discover_db_paths().into_iter().map(|p| { let v = ds.read_data_version_for(&p); (p.to_string_lossy().into_owned(), v) }).collect())).await
    }
}

/// Discovers candidate SQLite DB files under `state_dir` (shared DB + per-run DBs).
pub fn discover_sqlite_dbs(state_dir: &Path, explicit_db: Option<&Path>) -> Vec<PathBuf> {
    let mut found = BTreeSet::new();
    for p in explicit_db.into_iter().map(Path::to_path_buf).chain([state_dir.join("evolve.db")]) { if p.is_file() { found.insert(p); } }
    for e in fs::read_dir(state_dir.join("runs")).into_iter().flatten().flatten() { let c = e.path().join("evolve.db"); if c.is_file() { found.insert(c); } }
    found.into_iter().collect()
}
fn validate_run_id(id: &str) -> Result<(), UiError> {
    if id.is_empty() || id.len() > 200 || ["..", "/", "\\", "\0"].iter().any(|b| id.contains(b)) { return Err(UiError::BadRequest(format!("invalid run id '{id}'"))); }
    Ok(())
}
fn build_snapshot(ds: &SqliteUiDataSource, path: &Path, run: RunRecord, store: &SqliteStore) -> Result<RunSnapshotDto, UiError> {
    let (candidates, islands) = (store.list_candidates_for_run(&run.id, None)?, sanitize_islands(store.list_islands(&run.id)?));
    let (cells, pareto) = (store.list_map_elite_cells(&run.id, None)?, store.list_pareto_frontier(&run.id, None)?);
    let (mut inc_s, mut inc_c, mut base_c) = (None::<f64>, None::<f64>, None::<f64>);
    let (mut curve, mut top) = (Vec::with_capacity(candidates.len()), Vec::with_capacity(candidates.len()));
    for (idx, p) in candidates.iter().enumerate() {
        let ((score, cpu_us, status, accepted), op) = (cand_view(p), p.variation_op.map(enum_label));
        let ok = !matches!(status.as_str(), "failed" | "timed_out" | "error" | "rejected");
        if idx == 0 && cpu_us.is_some() { base_c = cpu_us; }
        let mut is_new_best = false;
        if let Some(s) = score && ((accepted && inc_s.is_none_or(|b| s > b)) || (inc_s.is_none() && ok)) { inc_s = Some(s); is_new_best = true; }
        if let Some(c) = cpu_us && ((accepted && inc_c.is_none_or(|b| c < b)) || (inc_c.is_none() && ok)) { inc_c = Some(c); }
        let id = p.id.to_string();
        curve.push(CurvePointDto { candidate_id: id.clone(), iteration: p.iteration_found, generation: p.generation, island_id: p.island_id.index(), score, incumbent_score: inc_s, cpu_us, incumbent_cpu_us: inc_c, gate_label: gate_label(p, accepted, &status), status: status.clone(), accepted, variation_op: op.clone(), migrant: p.migrant, is_new_best, created_at: p.created_at });
        top.push(CandidateSummaryDto { id, parent_id: p.parent_id.map(|c| c.to_string()), island_id: p.island_id.index(), generation: p.generation, iteration_found: p.iteration_found, score, cpu_us, status, accepted, variation_op: op, migrant: p.migrant, offspring_count: p.offspring_count, language: p.language.clone(), created_at: p.created_at });
    }
    top.sort_by(|a, b| b.score.unwrap_or(f64::NEG_INFINITY).total_cmp(&a.score.unwrap_or(f64::NEG_INFINITY)).then_with(|| b.iteration_found.cmp(&a.iteration_found)));
    top.truncate(25);
    let (dims, bins) = (run.config.database.feature_dimensions.clone(), run.config.database.feature_bins.max(1));
    let cap = bins.saturating_pow(dims.len().clamp(1, 3) as u32).saturating_mul(run.config.database.num_islands.max(islands.len()).max(1)).max(1);
    let (budget, pareto_count) = (compute_budget(&run, &candidates), pareto.iter().map(|r| r.candidate_id).collect::<BTreeSet<_>>().len());
    let mut summary = run_to_summary(&run, path.to_string_lossy().into_owned());
    if summary.total_evaluations == 0 && !candidates.is_empty() { summary.total_evaluations = candidates.len() as u64; }
    if summary.best_score.is_none() { summary.best_score = inc_s; }
    let blobs = ds.blob_store_for(path, &run.id);
    let (phase_breakdown_ms, compile_tax_pct) = resolve_phase_breakdown(store, &run, &candidates, blobs.as_ref())?;
    let search_mode = resolve_search_mode(store, &run, &candidates, summary.best_score, &phase_breakdown_ms, blobs.as_ref())?;
    Ok(RunSnapshotDto { run: summary, data_version: ds.read_data_version_for(path), archive_fill_ratio: (cells.len() as f64 / cap as f64).min(1.0), map_elites_occupied: cells.len(), map_elites_capacity: cap, pareto_count, best_cpu_us: inc_c, baseline_cpu_us: base_c, feature_dimensions: dims, feature_bins: bins, budget, curve, top_candidates: top, islands, latest_insight: store.latest_insight(&run.id)?, search_mode, phase_breakdown_ms, compile_tax_pct })
}
/// Extracts sanitized Amdahl phase breakdown (`ms`) and `compile_tax_pct` from the best/latest
/// evaluated candidate, falling back to persisted `phase_breakdown_state` in `bandit_states`.
fn resolve_phase_breakdown(
    store: &SqliteStore,
    run: &RunRecord,
    candidates: &[Program],
    blobs: Option<&BlobStore>,
) -> Result<(BTreeMap<String, f64>, Option<f64>), UiError> {
    let from_prog = |p: &Program| -> Option<(BTreeMap<String, f64>, Option<f64>)> {
        let m = &p.eval_report.as_ref()?.measurements;
        let map = sanitize_phase_map(&m.phase_breakdown_ms);
        (!map.is_empty()).then(|| (map, finite_nonneg(m.compile_tax_ms)))
    };

    let mut chosen = run.best_candidate_id.and_then(|best_id| {
        candidates.iter().find(|p| p.id == best_id).and_then(from_prog).or_else(|| {
            blobs.and_then(|b| store.get_candidate(best_id, Some(b)).ok().flatten()).and_then(|p| from_prog(&p))
        })
    });

    if chosen.is_none() {
        chosen = candidates
            .iter()
            .enumerate()
            .filter_map(|(idx, p)| from_prog(p).map(|b| (cand_view(p).0.unwrap_or(f64::NEG_INFINITY), p.iteration_found, idx, b)))
            .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)))
            .map(|(_, _, _, b)| b);
    }

    if chosen.is_none() && let Some(val) = store.get_bandit_state(&run.id, PHASE_BREAKDOWN_KEY)? {
        let map = val
            .get("phase_breakdown_ms")
            .and_then(Value::as_object)
            .map(|obj| {
                obj.iter()
                    .filter_map(|(k, v)| v.as_f64().filter(|x| x.is_finite() && *x >= 0.0).map(|x| (k.clone(), x)))
                    .collect::<BTreeMap<_, _>>()
            })
            .unwrap_or_default();
        if !map.is_empty() {
            let tax_ms = finite_nonneg(val.get("compile_tax_ms").and_then(Value::as_f64));
            chosen = Some((map, tax_ms));
        }
    }

    let Some((phase_breakdown_ms, compile_tax_ms)) = chosen else {
        return Ok((BTreeMap::new(), None));
    };
    let (_, compile_tax_pct) = compute_amdahl_attribution(&phase_breakdown_ms, compile_tax_ms);
    Ok((phase_breakdown_ms, finite_opt(compile_tax_pct)))
}
/// Resolves active `search_mode` from persisted `paradigm_scheduler_state` or the latest candidate.
fn resolve_search_mode(
    store: &SqliteStore,
    run: &RunRecord,
    candidates: &[Program],
    best_score: Option<f64>,
    phase_breakdown_ms: &BTreeMap<String, f64>,
    blobs: Option<&BlobStore>,
) -> Result<Option<String>, UiError> {
    if let Some(val) = store.get_bandit_state(&run.id, PARADIGM_SCHEDULER_KEY)? {
        if let Some(explicit) = val
            .get("search_mode")
            .or_else(|| val.get("mode"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Ok(Some(explicit.to_owned()));
        }
        if let Ok(sched) = serde_json::from_value::<ParadigmScheduler>(val) {
            let specialist_pair = find_disjoint_specialist_pair(candidates);
            let directive = sched.select_mode(
                best_score,
                !phase_breakdown_ms.is_empty(),
                phase_breakdown_ms,
                specialist_pair,
                None,
            );
            return Ok(Some(directive.mode.as_str().to_owned()));
        }
    }

    if let Some(mode) = candidates.iter().rev().find_map(|p| p.search_mode.map(|m| m.as_str().to_owned())) {
        return Ok(Some(mode));
    }
    if let (Some(b), Some(last)) = (blobs, candidates.last())
        && let Some(prog) = store.get_candidate(last.id, Some(b)).ok().flatten()
    {
        return Ok(prog.search_mode.map(|m| m.as_str().to_owned()));
    }
    Ok(None)
}
fn sanitize_phase_map(m: &BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    m.iter().filter(|(_, v)| v.is_finite() && **v >= 0.0).map(|(k, v)| (k.clone(), *v)).collect()
}
fn finite_nonneg(v: Option<f64>) -> Option<f64> { v.filter(|x| x.is_finite() && *x >= 0.0) }
fn run_to_summary(r: &RunRecord, db_path: String) -> RunSummaryDto {
    RunSummaryDto { id: r.id.as_str().into(), name: r.name.clone(), preset: r.preset.clone(), status: r.status.clone(), baseline_score: finite_opt(r.baseline_score), best_score: finite_opt(r.best_score), best_candidate_id: r.best_candidate_id.map(|c| c.to_string()), iteration: r.iteration, max_iterations: r.max_iterations, total_evaluations: r.total_evaluations, accepted_count: r.accepted_count, rejected_count: r.rejected_count, stagnation_steps: r.stagnation_steps, total_cost_usd: finite_zero(r.total_cost_usd), max_cost_usd: finite_opt(r.config.max_cost_usd), num_islands: r.config.database.num_islands, db_path, created_at: r.created_at, updated_at: r.updated_at }
}
fn sanitize_islands(rows: Vec<IslandDto>) -> Vec<IslandDto> {
    rows.into_iter().map(|mut r| { r.best_score = finite_opt(r.best_score); r.mean_score = finite_opt(r.mean_score); r.diversity = finite_opt(r.diversity); r.archive_fill_ratio = finite_zero(r.archive_fill_ratio); r.rmsprop_g = finite_zero(r.rmsprop_g); r.local_exploration_i = finite_zero(r.local_exploration_i); r }).collect()
}
fn build_tree_dto(run_id: String, best_id: Option<CandidateId>, candidates: &[Program]) -> LineageTreeDto {
    let (ids, best_s) = (candidates.iter().map(|p| p.id.to_string()).collect::<BTreeSet<_>>(), best_id.map(|c| c.to_string()));
    let (mut max_generation, mut nodes, mut edges) = (0u64, Vec::with_capacity(candidates.len()), Vec::new());
    for p in candidates {
        max_generation = max_generation.max(p.generation);
        let (id, parent_id, (score, cpu_us, status, accepted)) = (p.id.to_string(), p.parent_id.map(|c| c.to_string()), cand_view(p));
        let secondary_parent_ids: Vec<String> = p.secondary_parent_ids.iter().map(|c| c.to_string()).collect();
        for (src, kind) in parent_id.iter().map(|s| (s, "primary")).chain(secondary_parent_ids.iter().map(|s| (s, "merge"))) {
            if ids.contains(src) { edges.push(TreeEdgeDto { from: src.clone(), to: id.clone(), kind: kind.into() }); }
        }
        nodes.push(TreeNodeDto { is_best: best_s.as_deref() == Some(&id), id, parent_id, secondary_parent_ids, island_id: p.island_id.index(), generation: p.generation, iteration_found: p.iteration_found, score, cpu_us, status, accepted, variation_op: p.variation_op.map(enum_label), migrant: p.migrant, offspring_count: p.offspring_count, created_at: p.created_at });
    }
    LineageTreeDto { run_id, nodes, edges, max_generation }
}
fn build_map_elites_dto(run_id: String, run: &RunRecord, selected_island: Option<usize>, cells: Vec<MapEliteCellRow>, all: &[MapEliteCellRow], cands: &[Program]) -> MapElitesDto {
    let cmap: BTreeMap<CandidateId, &Program> = cands.iter().map(|p| (p.id, p)).collect();
    let mut avail: BTreeSet<String> = run.config.database.feature_dimensions.iter().cloned().collect();
    avail.extend(all.iter().flat_map(|c| c.features.keys().cloned()));
    avail.extend(cands.iter().flat_map(|p| p.features.keys().cloned()));
    let available_dimensions: Vec<String> = avail.into_iter().collect();
    let bounds = available_dimensions.iter().filter_map(|dim| {
        let vals: Vec<f64> = all.iter().filter_map(|c| c.features.get(dim).copied()).filter(|v| v.is_finite()).collect();
        let src = if vals.is_empty() { cands.iter().filter_map(|p| p.features.get(dim).copied()).filter(|v| v.is_finite()).collect() } else { vals };
        let (min, max) = src.into_iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
        (min.is_finite() && max.is_finite()).then(|| FeatureBoundDto { name: dim.clone(), min, max })
    }).collect();
    let islands: Vec<usize> = (0..run.config.database.num_islands).chain(all.iter().map(|c| c.island_id.index())).collect::<BTreeSet<_>>().into_iter().collect();
    let (dims, bins) = (run.config.database.feature_dimensions.clone(), run.config.database.feature_bins.max(1));
    let per_cap = bins.saturating_pow(dims.len().clamp(1, 3) as u32);
    let total_capacity = if selected_island.is_some() { per_cap } else { per_cap.saturating_mul(islands.len().max(1)) }.max(1);
    let cell_dtos: Vec<MapEliteCellDto> = cells.into_iter().map(|c| {
        let pr = cmap.get(&c.candidate_id).copied();
        MapEliteCellDto { island_id: c.island_id.index(), cell_key: c.cell_key, candidate_id: c.candidate_id.to_string(), score: finite_opt(Some(c.score)), cpu_us: pr.and_then(|p| finite_opt(cand_cpu(p))), features: c.features.into_iter().filter(|(_, v)| v.is_finite()).collect(), variation_op: pr.and_then(|p| p.variation_op.map(enum_label)), status: pr.map_or_else(|| "passed".into(), cand_status), generation: pr.map_or(0, |p| p.generation), migrant: pr.is_some_and(|p| p.migrant), updated_at: c.updated_at }
    }).collect();
    let occupied_cells = cell_dtos.len();
    MapElitesDto { run_id, feature_dimensions: dims, available_dimensions, feature_bins: bins, scaling: enum_label(run.config.database.feature_scaling), selected_island, islands, total_capacity, occupied_cells, fill_rate: (occupied_cells as f64 / total_capacity as f64).min(1.0), bounds, cells: cell_dtos }
}
fn cand_view(p: &Program) -> (Option<f64>, Option<f64>, String, bool) {
    let score = finite_opt(p.eval_report.as_ref().and_then(|r| r.primary_score).or_else(|| p.metrics.get("combined_score").or_else(|| p.metrics.get("score")).copied()));
    let accepted = p.metadata.get("accepted").and_then(Value::as_bool).unwrap_or_else(|| match p.metadata.get("gate_decision").and_then(Value::as_str).map(str::to_ascii_lowercase) {
        Some(ref d) if d.contains("accept") => true,
        Some(ref d) if d.contains("reject") || d.contains("rollback") => false,
        _ => matches!(p.eval_report.as_ref().map(|r| r.status), Some(EvalStatus::Passed)),
    });
    (score, finite_opt(cand_cpu(p)), cand_status(p), accepted)
}
fn cand_cpu(p: &Program) -> Option<f64> {
    p.metrics.get("cpu_us").or_else(|| p.metrics.get("net_cpu_us")).copied().or_else(|| { let m = &p.eval_report.as_ref()?.measurements; m.scalar_scores.get("cpu_us").or_else(|| m.scalar_scores.get("net_cpu_us")).copied().or_else(|| m.runtime_ms.map(|ms| ms * 1_000.0)) })
}
fn cand_status(p: &Program) -> String { enum_label(p.eval_report.as_ref().map_or(EvalStatus::Pending, |r| r.status)) }
fn gate_label(p: &Program, accepted: bool, status: &str) -> String { p.metadata.get("gate_decision").and_then(Value::as_str).map_or_else(|| if accepted { "accept" } else if status == "passed" { "reject" } else { status }.into(), Into::into) }
fn compute_budget(run: &RunRecord, candidates: &[Program]) -> BudgetDto {
    let (total_cost_usd, max_cost_usd) = (finite_zero(run.total_cost_usd), finite_opt(run.config.max_cost_usd));
    let (mut total_tokens, mut max_total_tokens) = (0u64, None::<u64>);
    for p in candidates {
        if let Some(t) = p.metadata.get("total_tokens").or_else(|| p.metadata.get("usage").and_then(|u| u.get("total_tokens"))).or_else(|| p.metadata.get("tokens")).and_then(Value::as_u64) { total_tokens = total_tokens.saturating_add(t); }
        max_total_tokens = max_total_tokens.or_else(|| p.metadata.get("max_total_tokens").and_then(Value::as_u64));
    }
    BudgetDto { total_cost_usd, max_cost_usd, total_tokens, max_total_tokens, cost_ratio: max_cost_usd.filter(|&m| m > 0.0).map(|m| (total_cost_usd / m).clamp(0.0, 2.0)), token_ratio: max_total_tokens.filter(|&m| m > 0).map(|m| (total_tokens as f64 / m as f64).clamp(0.0, 2.0)) }
}
fn build_program_detail(p: &Program, measurements: Vec<MeasurementRowDto>) -> ProgramDetailDto {
    let ((score, cpu_us, status, accepted), rep) = (cand_view(p), p.eval_report.as_ref());
    let (gate_label, (code, code_truncated)) = (gate_label(p, accepted, &status), truncate_utf8(&p.code, 200_000));
    ProgramDetailDto {
        id: p.id.to_string(), run_id: p.run_id.as_str().into(), parent_id: p.parent_id.map(|c| c.to_string()), secondary_parent_ids: p.secondary_parent_ids.iter().map(|c| c.to_string()).collect(),
        island_id: p.island_id.index(), generation: p.generation, iteration_found: p.iteration_found, language: p.language.clone(), code_hash: p.code_hash.clone(), git_oid: p.git_oid.as_ref().map(|g| g.as_str().into()),
        code, code_truncated, score, cpu_us, status, accepted, gate_label, variation_op: p.variation_op.map(enum_label), migrant: p.migrant, offspring_count: p.offspring_count,
        metrics: sanitize_f64_map(&p.metrics), features: sanitize_f64_map(&p.features), per_task_scores: rep.map(|r| sanitize_f64_map(&r.measurements.per_task_scores)).unwrap_or_default(),
        scalar_scores: rep.map(|r| sanitize_f64_map(&r.measurements.scalar_scores)).unwrap_or_default(), metadata: p.metadata.clone(), error_message: rep.and_then(|r| r.error_message.clone()),
        stdout_excerpt: rep.map(|r| truncate_utf8(&r.evidence.stdout, 8_000).0).unwrap_or_default(), stderr_excerpt: rep.map(|r| truncate_utf8(&r.evidence.stderr, 8_000).0).unwrap_or_default(),
        trace_summary: rep.and_then(|r| r.evidence.trace_summary.clone()), hotspots: rep.map(extract_hotspots).unwrap_or_default(), measurements, created_at: p.created_at,
    }
}
fn extract_hotspots(rep: &EvalReport) -> Vec<HotspotDto> {
    let pick = |arr: &[Value]| arr.iter().take(5).filter_map(Value::as_object).map(|o| HotspotDto {
        function: o.get("function").or_else(|| o.get("fn")).and_then(Value::as_str).unwrap_or("unknown").into(), location: o.get("location").or_else(|| o.get("file")).and_then(Value::as_str).unwrap_or("").into(),
        pct_time: o.get("pct_time").or_else(|| o.get("pct")).and_then(Value::as_f64).filter(|v| v.is_finite()), self_time_ms: o.get("self_time_ms").and_then(Value::as_f64).filter(|v| v.is_finite()),
    }).collect();
    if let Some(a) = rep.evidence.raw_json.as_ref().and_then(|r| r.get("hotspots").or_else(|| r.get("profile").and_then(|p| p.get("hotspots")))).and_then(Value::as_array) { return pick(a); }
    if let Some(v) = rep.measurements.artifacts.get("profiler").or_else(|| rep.evidence.artifacts.get("profiler")).or_else(|| rep.measurements.artifacts.get("hotspots")).and_then(|s| serde_json::from_str::<Value>(s).ok())
        && let Some(a) = v.get("hotspots").and_then(Value::as_array).or_else(|| v.as_array()) { return pick(a); }
    rep.evidence.trace_summary.iter().flat_map(|t| t.lines()).map(str::trim).filter(|l| !l.is_empty() && !l.starts_with("Profiler")).take(5).map(|line| {
        let pct_time = line.rfind('%').and_then(|i| line[..i].chars().rev().take_while(|c| c.is_ascii_digit() || *c == '.').collect::<String>().chars().rev().collect::<String>().parse().ok()).filter(|v: &f64| v.is_finite());
        HotspotDto { function: line.into(), location: String::new(), pct_time, self_time_ms: None }
    }).collect()
}
fn compute_diff_dto(child: &Program, parent_code: &str) -> DiffResponseDto {
    let diff = TextDiff::from_lines(parent_code, &child.code);
    let old_hdr = child.parent_id.map_or_else(|| "/dev/null".into(), |p| format!("parent/{p}"));
    let (unified, uni_trunc) = truncate_utf8(&diff.unified_diff().context_radius(3).header(&old_hdr, &format!("candidate/{}", child.id)).to_string(), 200_000);
    let (mut added, mut removed, mut ol, mut nl, mut truncated, mut lines) = (0, 0, 1usize, 1usize, false, Vec::new());
    for ch in diff.iter_all_changes() {
        let raw = ch.value().strip_suffix('\n').unwrap_or(ch.value());
        let (kind, old_line, new_line) = match ch.tag() {
            ChangeTag::Equal => { let p = (Some(ol), Some(nl)); ol += 1; nl += 1; ("equal", p.0, p.1) }
            ChangeTag::Delete => { removed += 1; let o = ol; ol += 1; ("delete", Some(o), None) }
            ChangeTag::Insert => { added += 1; let n = nl; nl += 1; ("insert", None, Some(n)) }
        };
        if lines.len() < MAX_DIFF_LINES { lines.push(DiffLineDto { kind: kind.into(), old_line, new_line, text: raw.strip_suffix('\r').unwrap_or(raw).into() }); } else { truncated = true; }
    }
    DiffResponseDto { candidate_id: child.id.to_string(), parent_id: child.parent_id.map(|c| c.to_string()), secondary_parent_ids: child.secondary_parent_ids.iter().map(|c| c.to_string()).collect(), is_seed: child.parent_id.is_none(), added, removed, truncated: truncated || uni_trunc, unified, lines }
}
fn build_pareto_dto(run_id: &str, selected_type: Option<&str>, all: Vec<ParetoEntryDto>, cands: &[Program]) -> ParetoDto {
    let mut ft_set: BTreeSet<String> = all.iter().map(|r| r.frontier_type.clone()).collect();
    if ft_set.is_empty() { ft_set.insert("computed".into()); }
    let entries: Vec<ParetoEntryDto> = all.into_iter().filter(|r| selected_type.is_none_or(|ft| r.frontier_type == ft)).map(|mut r| { r.score = finite_opt(r.score); r.objective_values.retain(|_, v| v.is_finite()); r }).collect();
    let (source, mut dim_set, mut keys_by) = (if entries.is_empty() { "computed" } else { "persisted" }, BTreeSet::new(), BTreeMap::<String, Vec<String>>::new());
    for r in &entries { keys_by.entry(r.candidate_id.to_string()).or_default().push(r.frontier_key.clone()); dim_set.extend(r.objective_values.keys().cloned()); }
    let mut cand_dtos: Vec<ParetoCandidateDto> = cands.iter().map(|p| {
        let mut values = BTreeMap::new();
        let mut put = |k: String, v: f64| { if v.is_finite() && !values.contains_key(&k) { dim_set.insert(k.clone()); values.insert(k, v); } };
        if let Some(r) = &p.eval_report { for (k, &v) in &r.measurements.per_task_scores { put(format!("task:{k}"), v); } for (k, &v) in &r.measurements.scalar_scores { put(k.clone(), v); } }
        for (k, &v) in &p.metrics { put(k.clone(), v); }
        let (candidate_id, (score, cpu_us, status, _)) = (p.id.to_string(), cand_view(p));
        let frontier_keys = keys_by.remove(&candidate_id).unwrap_or_default();
        ParetoCandidateDto { candidate_id, island_id: p.island_id.index(), generation: p.generation, score, cpu_us, status, variation_op: p.variation_op.map(enum_label), is_frontier: !frontier_keys.is_empty(), frontier_keys, values }
    }).collect();
    if source == "computed" && !cands.is_empty() {
        let (mut fm, mut agg) = (BTreeMap::<FrontierKey, BTreeSet<CandidateId>>::new(), BTreeMap::new());
        let mut push_max = |k: String, pts: Vec<(CandidateId, f64)>| { if let Some(mx) = pts.iter().map(|(_, v)| *v).reduce(f64::max) { fm.insert(FrontierKey::Objective(k), pts.into_iter().filter(|(_, v)| (*v - mx).abs() <= 1e-12).map(|(id, _)| id).collect()); } };
        let dims: Vec<String> = dim_set.iter().take(4).cloned().collect();
        for (p, c) in cands.iter().zip(&cand_dtos) { if let Some(s) = c.score { agg.insert(p.id, s); } }
        if dims.len() >= 2 { for d in dims { push_max(d.clone(), cands.iter().zip(&cand_dtos).filter_map(|(p, c)| c.values.get(&d).map(|&v| (p.id, v))).collect()); } }
        else { push_max("score".into(), cands.iter().zip(&cand_dtos).filter_map(|(p, c)| c.score.map(|v| (p.id, v))).collect()); push_max("neg_cpu".into(), cands.iter().zip(&cand_dtos).filter_map(|(p, c)| c.cpu_us.map(|v| (p.id, -v))).collect()); }
        let doms: BTreeSet<CandidateId> = find_dominator_programs(&fm, &agg).into_iter().collect();
        for (p, c) in cands.iter().zip(&mut cand_dtos) { if doms.contains(&p.id) { c.is_frontier = true; c.frontier_keys.push("pareto".into()); } }
    }
    let frontier_count = cand_dtos.iter().filter(|c| c.is_frontier).count();
    ParetoDto { run_id: run_id.into(), source: source.into(), frontier_types: ft_set.into_iter().collect(), selected_type: selected_type.map(Into::into), dimensions: dim_set.into_iter().collect(), frontier_count, dominated_count: cand_dtos.len().saturating_sub(frontier_count), entries, candidates: cand_dtos }
}
fn parse_bandit_state(name: String, raw_state: Value, updated_at: DateTime<Utc>) -> BanditStateDto {
    let (format, non_finite_fields, inner) = match BanditStateCodec::decode_document(&raw_state) {
        Ok((m, nf)) => (SHINKA_STATE_FORMAT.into(), nf.into_iter().collect(), Some(m)),
        Err(_) => (raw_state.get("format").and_then(Value::as_str).unwrap_or("generic").into(), raw_state.get("non_finite_fields").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(Into::into).collect()).unwrap_or_default(), raw_state.get("state").and_then(Value::as_object).or_else(|| raw_state.as_object())),
    };
    let (mut arms, mut baseline, mut obs_min, mut obs_max) = (Vec::new(), None, None, None);
    if let Some(obj) = inner {
        let f_opt = |v: &Value| v.as_f64().filter(|x| x.is_finite());
        baseline = obj.get("baseline").and_then(f_opt); obs_min = obj.get("obs_min").and_then(f_opt); obs_max = obj.get("obs_max").and_then(f_opt);
        if let Some(names) = obj.get("arm_names").or_else(|| obj.get("names")).and_then(Value::as_array) {
            let arr = |a, b| obj.get(a).or_else(|| obj.get(b)).and_then(Value::as_array).map(|x| x.iter().map(f_opt).collect::<Vec<_>>()).unwrap_or_default();
            let (ns_v, nc_v, nf_v, rd_v, rf_v, s_v, d_v, ncost_v, tcost_v, al_v, be_v, wt_v) = (arr("n_submitted", ""), arr("n_completed", ""), arr("n_failed", ""), arr("recent_delivered", ""), arr("recent_failed", ""), arr("s", ""), arr("divs", ""), arr("n_costs", ""), arr("total_costs", ""), arr("alpha", "alphas"), arr("beta", "betas"), arr("weights", "probs"));
            let at = |v: &[Option<f64>], i: usize| v.get(i).copied().flatten().unwrap_or(0.0);
            for (i, nval) in names.iter().enumerate() {
                let (ns, nc, nf, rd, rf, tc, ncost) = (at(&ns_v, i), at(&nc_v, i), at(&nf_v, i), at(&rd_v, i), at(&rf_v, i), at(&tcost_v, i), at(&ncost_v, i));
                let failure_ema = (if rd + rf > 0.0 { rf / (rd + rf) } else if nc + nf > 0.0 { nf / (nc + nf) } else { 0.0 }).clamp(0.0, 1.0);
                let mut raw_extra = BTreeMap::new();
                let score = match (al_v.get(i).copied().flatten(), be_v.get(i).copied().flatten(), s_v.get(i).copied().flatten(), d_v.get(i).copied().flatten(), wt_v.get(i).copied().flatten()) {
                    (Some(a), Some(b), _, _, _) => { raw_extra.insert("alpha".into(), json!(finite_zero(a))); raw_extra.insert("beta".into(), json!(finite_zero(b))); finite_opt((a + b > 0.0).then(|| a / (a + b))) }
                    (_, _, Some(sv), Some(dv), _) => { raw_extra.insert("s".into(), json!(sv)); raw_extra.insert("div".into(), json!(dv)); finite_opt((dv > 0.0).then(|| sv / dv)) }
                    (_, _, _, _, Some(w)) => { raw_extra.insert("weight".into(), json!(w)); finite_opt(Some(w)) }
                    _ => None,
                };
                arms.push(BanditArmDto { name: nval.as_str().map_or_else(|| format!("arm_{i}"), Into::into), score, n_submitted: finite_zero(ns), n_completed: finite_zero(nc), effective_n: finite_zero(ns.max(nc)), virtual_loss: finite_zero((ns - nc).max(0.0)), n_failed: finite_zero(nf), failure_ema: finite_zero(failure_ema), mean_cost: finite_opt((ncost > 0.0).then(|| tc / ncost)), total_cost: finite_zero(tc), raw_extra });
            }
        }
    }
    BanditStateDto { name, format, non_finite_fields, baseline, obs_min, obs_max, arms, raw_state, updated_at }
}
fn collect_migrations(cands: &[Program], ledger_path: Option<&Path>) -> Vec<MigrationEventDto> {
    let (mut events, mut seen) = (Vec::new(), BTreeSet::new());
    for v in ledger_path.and_then(|p| fs::read_to_string(p).ok()).into_iter().flat_map(|s| s.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).collect::<Vec<_>>()) {
        let kind = v.get("kind").and_then(Value::as_str).unwrap_or("");
        if !kind.contains("migrat") && !kind.contains("island_spawn") { continue; }
        let pl = v.get("payload").and_then(Value::as_object);
        let candidate_id: Option<String> = v.get("candidate_id").or_else(|| pl.and_then(|p| p.get("candidate_id"))).and_then(Value::as_str).map(Into::into);
        if let Some(ref c) = candidate_id { seen.insert(c.clone()); }
        let timestamp = v.get("timestamp").and_then(Value::as_str).and_then(|s| DateTime::parse_from_rfc3339(s).ok()).map_or_else(Utc::now, |d| d.with_timezone(&Utc));
        events.push(MigrationEventDto { seq: v.get("seq").and_then(Value::as_u64), kind: kind.into(), candidate_id, from_island: pl.and_then(|p| p.get("from_island")).and_then(Value::as_u64).map(|x| x as usize), to_island: pl.and_then(|p| p.get("to_island")).or_else(|| v.get("island_id")).and_then(Value::as_u64).map(|x| x as usize), reason: pl.and_then(|p| p.get("reason")).and_then(Value::as_str).unwrap_or(kind).into(), timestamp });
    }
    for p in cands.iter().filter(|p| p.migrant && !seen.contains(&p.id.to_string())) {
        events.push(MigrationEventDto { seq: None, kind: "migration".into(), candidate_id: Some(p.id.to_string()), from_island: p.metadata.get("from_island").and_then(Value::as_u64).map(|x| x as usize), to_island: Some(p.island_id.index()), reason: p.metadata.get("migration_reason").and_then(Value::as_str).unwrap_or("migrant candidate").into(), timestamp: p.created_at });
    }
    events.sort_by(|a, b| b.timestamp.cmp(&a.timestamp).then_with(|| b.seq.cmp(&a.seq)));
    events
}
fn sanitize_f64_map(m: &BTreeMap<String, f64>) -> BTreeMap<String, Value> { m.iter().map(|(k, &v)| (k.clone(), if v.is_finite() { json!(v) } else if v.is_nan() { json!("NaN") } else if v.is_sign_positive() { json!("Infinity") } else { json!("-Infinity") })).collect() }
fn finite_opt(v: Option<f64>) -> Option<f64> { v.filter(|x| x.is_finite()) }
fn finite_zero(v: f64) -> f64 { if v.is_finite() { v } else { 0.0 } }
fn enum_label<T: Serialize>(v: T) -> String { match serde_json::to_value(v) { Ok(Value::String(s)) => s, Ok(o) => o.to_string(), Err(_) => "unknown".into() } }
fn truncate_utf8(s: &str, max_bytes: usize) -> (String, bool) {
    if s.len() <= max_bytes { return (s.into(), false); }
    let mut end = max_bytes; while end > 0 && !s.is_char_boundary(end) { end -= 1; } (s[..end].into(), true)
}
