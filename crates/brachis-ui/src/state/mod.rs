//! Data transfer objects, `UiDataSource` abstraction, and read-only WAL SQLite reader.

mod architecture;
mod diff;
mod dtos;
mod evolve_next;
mod pareto;
mod snapshot;
mod views;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use brachis_core::storage::{
    BlobStore, InsightHistoryRow, JsonlLedger, PersistenceEvent, PersistenceHandle, RunRecord,
    SqliteStore, sanitize_segment,
};
use brachis_core::{AcceptanceState, CandidateId, EvalStatus, IslandId, Program, RunId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::broadcast;

pub use architecture::{
    ArchTransitionViewDto, ArchitectureViewDto, BranchSlotViewDto, DirectionSummaryViewDto,
    IslandRoleViewDto, PesSummaryViewDto, PortfolioMemberViewDto, PortfolioSummaryViewDto,
    PrimitiveSummaryViewDto,
};
pub use dtos::{
    AttributionViewDto, BanditArmDto, BanditDto, BanditStateDto, BudgetDto, CandidateSummaryDto,
    CurvePointDto, DiffLineDto, DiffResponseDto, FeatureBoundDto, HotspotDto, InsightRowDto,
    InsightsDto, IslandDto, LineageTreeDto, MapEliteCellDto, MapElitesDto, MeasurementRowDto,
    MigrationEventDto, MigrationsDto, ParadigmAttemptDto, ParetoCandidateDto, ParetoDto,
    ParetoEntryDto, ProgramDetailDto, RunSnapshotDto, RunSummaryDto, SaturationViewDto,
    SupernetSummaryViewDto, TaskProfileViewDto, TreeEdgeDto, TreeNodeDto,
};

use architecture::build_architecture_dto;
use diff::compute_diff_dto;
use pareto::build_pareto_dto;
use snapshot::{build_snapshot, run_to_summary, sanitize_islands};
use views::{
    build_map_elites_dto, build_program_detail, build_tree_dto, collect_migrations,
    parse_bandit_state,
};

/// Default poll interval for cross-process SQLite `PRAGMA data_version` detection.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(500);

/// Error returned by UI data source operations and REST handlers.
#[derive(Debug, thiserror::Error)]
pub enum UiError {
    #[error("not found: {0}")]
    NotFound(String),
    #[error("bad request: {0}")]
    BadRequest(String),
    #[error("storage error: {0}")]
    Storage(String),
    #[error("internal error: {0}")]
    Internal(String),
}

impl From<brachis_core::BrachisError> for UiError {
    fn from(e: brachis_core::BrachisError) -> Self {
        Self::Storage(e.to_string())
    }
}

impl From<serde_json::Error> for UiError {
    fn from(e: serde_json::Error) -> Self {
        Self::Internal(e.to_string())
    }
}

impl IntoResponse for UiError {
    fn into_response(self) -> Response {
        let status = match self {
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(json!({ "error": self.to_string(), "status": status.as_u16() })),
        )
            .into_response()
    }
}

/// Broadcast payload emitted over the `/events` SSE endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiSseEvent {
    pub event: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seq: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    pub kind: String,
    pub data: Value,
}

impl UiSseEvent {
    /// Converts an in-process [`PersistenceEvent`] into an SSE payload.
    #[must_use]
    pub fn from_persistence(ev: &PersistenceEvent) -> Self {
        let e = &ev.event;
        let data = json!({
            "seq": ev.seq.0,
            "run_id": e.run_id.as_str(),
            "kind": e.kind,
            "candidate_id": e.candidate_id.map(|c| c.to_string()),
            "island_id": e.island_id.map(IslandId::index),
            "timestamp": e.timestamp.to_rfc3339(),
        });
        Self {
            event: "update".into(),
            seq: Some(ev.seq.0),
            run_id: Some(e.run_id.as_str().into()),
            kind: e.kind.clone(),
            data,
        }
    }
}

/// Shared application state injected into the Axum UI router.
#[derive(Clone)]
pub struct UiState {
    pub data_source: Arc<dyn UiDataSource>,
    pub event_tx: Option<broadcast::Sender<UiSseEvent>>,
    pub poll_interval: Duration,
    pub default_run_id: Option<String>,
}

impl UiState {
    /// Creates standalone UI state reading read-only WAL SQLite DBs under `state_dir`.
    #[must_use]
    pub fn from_state_dir(state_dir: impl Into<PathBuf>) -> Self {
        Self::with_data_source(Arc::new(SqliteUiDataSource::new(state_dir.into())), None)
    }

    /// Creates UI state attached to a live in-process [`PersistenceHandle`].
    #[must_use]
    pub fn from_persistence(handle: &PersistenceHandle) -> Self {
        let (tx, _) = broadcast::channel::<UiSseEvent>(1024);
        let (mut rx, tx_bg) = (handle.subscribe(), tx.clone());
        tokio::spawn(async move {
            loop {
                match rx.recv().await {
                    Ok(ev) => {
                        if tx_bg.send(UiSseEvent::from_persistence(&ev)).is_err() {
                            tracing::trace!("no active UI SSE subscribers for persistence event");
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(n)) => {
                        if tx_bg
                            .send(UiSseEvent {
                                event: "resync".into(),
                                seq: None,
                                run_id: None,
                                kind: "lagged".into(),
                                data: json!({ "reason": "lagged", "skipped": n }),
                            })
                            .is_err()
                        {
                            tracing::trace!("no active UI SSE subscribers for lag resync");
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });
        Self::with_data_source(
            Arc::new(SqliteUiDataSource::with_state_and_db(
                handle.config().state_dir.clone(),
                handle.db_path().into(),
            )),
            Some(tx),
        )
    }

    /// Creates UI state from a custom data source and optional broadcast channel.
    #[must_use]
    pub fn with_data_source(
        data_source: Arc<dyn UiDataSource>,
        event_tx: Option<broadcast::Sender<UiSseEvent>>,
    ) -> Self {
        Self {
            data_source,
            event_tx,
            poll_interval: DEFAULT_POLL_INTERVAL,
            default_run_id: None,
        }
    }

    /// Overrides the SQLite `PRAGMA data_version` polling interval (minimum 25 ms).
    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval.max(Duration::from_millis(25));
        self
    }

    /// Sets the default run ID highlighted by the frontend on load.
    #[must_use]
    pub fn with_default_run_id(mut self, run_id: Option<String>) -> Self {
        self.default_run_id = run_id;
        self
    }
}

/// Read-only data provider interface backing all REST endpoints and SSE polling.
#[async_trait]
pub trait UiDataSource: Send + Sync {
    async fn list_runs(&self) -> Result<Vec<RunSummaryDto>, UiError>;
    async fn get_snapshot(&self, run_id: &str) -> Result<RunSnapshotDto, UiError>;
    async fn get_program(
        &self,
        run_id: &str,
        pid: CandidateId,
    ) -> Result<ProgramDetailDto, UiError>;
    async fn get_diff(&self, run_id: &str, pid: CandidateId) -> Result<DiffResponseDto, UiError>;
    async fn get_map_elites(
        &self,
        run_id: &str,
        island_id: Option<usize>,
    ) -> Result<MapElitesDto, UiError>;
    async fn get_pareto(
        &self,
        run_id: &str,
        frontier_type: Option<&str>,
    ) -> Result<ParetoDto, UiError>;
    async fn get_tree(&self, run_id: &str) -> Result<LineageTreeDto, UiError>;
    async fn get_bandit(&self, run_id: &str) -> Result<BanditDto, UiError>;
    async fn get_migrations(&self, run_id: &str) -> Result<MigrationsDto, UiError>;
    async fn get_insights(&self, run_id: &str) -> Result<InsightsDto, UiError>;
    async fn get_architecture(&self, run_id: &str) -> Result<ArchitectureViewDto, UiError>;
    async fn poll_data_versions(&self) -> Result<BTreeMap<String, i64>, UiError>;
}

/// Read-only WAL SQLite data source supporting `<state_dir>/brachis.db` and `<state_dir>/runs/<id>/brachis.db`.
pub struct SqliteUiDataSource {
    state_dir: PathBuf,
    explicit_db: Option<PathBuf>,
    watchers: Arc<Mutex<BTreeMap<PathBuf, SqliteStore>>>,
}

impl SqliteUiDataSource {
    /// Constructs a data source rooted at an `.brachis` state directory (or single `.db` path).
    #[must_use]
    pub fn new(state_dir: PathBuf) -> Self {
        let explicit_db = state_dir.is_file().then(|| state_dir.clone());
        Self {
            state_dir,
            explicit_db,
            watchers: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    /// Constructs a data source targeting a known live SQLite DB path plus `state_dir` for blobs/ledger.
    #[must_use]
    pub fn with_state_and_db(state_dir: PathBuf, db_path: PathBuf) -> Self {
        Self {
            state_dir,
            explicit_db: Some(db_path),
            watchers: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    fn base_state_dir(&self) -> &Path {
        if self.state_dir.is_file() {
            self.state_dir.parent().unwrap_or(&self.state_dir)
        } else {
            &self.state_dir
        }
    }

    fn discover_db_paths(&self) -> Vec<PathBuf> {
        discover_sqlite_dbs(&self.state_dir, self.explicit_db.as_deref())
    }

    pub(super) fn blob_store_for(&self, db_path: &Path, run_id: &RunId) -> Option<BlobStore> {
        let shared = self
            .base_state_dir()
            .join("runs")
            .join(sanitize_segment(run_id.as_str()))
            .join("blobs");
        db_path
            .parent()
            .map(|p| p.join("blobs"))
            .filter(|p| p.is_dir())
            .or_else(|| shared.is_dir().then_some(shared))
            .and_then(|d| BlobStore::at_dir(d).ok())
    }

    fn ledger_path_for(&self, db_path: &Path, run_id: &RunId) -> Option<PathBuf> {
        let base_dir = self.base_state_dir();
        db_path
            .parent()
            .map(|p| p.join("ledger.jsonl"))
            .filter(|p| p.is_file())
            .or_else(|| {
                Some(JsonlLedger::new(base_dir).ledger_path(run_id)).filter(|p| p.is_file())
            })
    }

    pub(super) fn read_data_version_for(&self, path: &Path) -> i64 {
        let Ok(mut map) = self.watchers.lock() else {
            return 0;
        };
        if !map.contains_key(path)
            && let Ok(store) = SqliteStore::open_read_only(path)
        {
            map.insert(path.to_path_buf(), store);
        }
        map.get(path)
            .and_then(|store| {
                store
                    .connection()
                    .query_row("PRAGMA data_version;", [], |row| row.get::<_, i64>(0))
                    .ok()
            })
            .unwrap_or(0)
    }

    async fn run_blocking<F, T>(&self, f: F) -> Result<T, UiError>
    where
        F: FnOnce(&Self) -> Result<T, UiError> + Send + 'static,
        T: Send + 'static,
    {
        let ds = Self {
            state_dir: self.state_dir.clone(),
            explicit_db: self.explicit_db.clone(),
            watchers: Arc::clone(&self.watchers),
        };
        tokio::task::spawn_blocking(move || f(&ds))
            .await
            .map_err(|e| UiError::Internal(format!("blocking query join failed: {e}")))?
    }

    async fn with_run<F, T>(&self, run_id: &str, f: F) -> Result<T, UiError>
    where
        F: FnOnce(&Self, String, &Path, RunRecord, &SqliteStore) -> Result<T, UiError>
            + Send
            + 'static,
        T: Send + 'static,
    {
        let rid = run_id.to_owned();
        self.run_blocking(move |ds| {
            validate_run_id(&rid)?;
            let slug = RunId::from_slug(&rid);
            for path in ds.discover_db_paths() {
                if let Ok(store) = SqliteStore::open_read_only(&path)
                    && let Ok(Some(run)) = store.get_run(&slug)
                {
                    return f(ds, rid, &path, run, &store);
                }
            }
            Err(UiError::NotFound(format!("run '{rid}' not found")))
        })
        .await
    }

    fn load_candidate(
        &self,
        path: &Path,
        run: &RunRecord,
        store: &SqliteStore,
        pid: CandidateId,
        rid: &str,
    ) -> Result<(Program, Option<BlobStore>), UiError> {
        let blobs = self.blob_store_for(path, &run.id);
        let prog = store
            .get_candidate(pid, blobs.as_ref())?
            .filter(|p| p.run_id == run.id)
            .ok_or_else(|| {
                UiError::NotFound(format!("candidate '{pid}' not found in run '{rid}'"))
            })?;
        Ok((prog, blobs))
    }
}

#[async_trait]
impl UiDataSource for SqliteUiDataSource {
    async fn list_runs(&self) -> Result<Vec<RunSummaryDto>, UiError> {
        self.run_blocking(|ds| {
            let mut by_id: BTreeMap<String, RunSummaryDto> = BTreeMap::new();
            for path in ds.discover_db_paths() {
                let Ok(store) = SqliteStore::open_read_only(&path) else {
                    continue;
                };
                let path_str = path.to_string_lossy().into_owned();
                for record in store.list_runs(500).unwrap_or_default() {
                    let dto = run_to_summary(&record, path_str.clone());
                    if by_id
                        .get(&dto.id)
                        .is_none_or(|prev| dto.updated_at >= prev.updated_at)
                    {
                        by_id.insert(dto.id.clone(), dto);
                    }
                }
            }
            let mut out: Vec<RunSummaryDto> = by_id.into_values().collect();
            out.sort_by(|a, b| {
                b.updated_at
                    .cmp(&a.updated_at)
                    .then_with(|| a.id.cmp(&b.id))
            });
            Ok(out)
        })
        .await
    }

    async fn get_snapshot(&self, run_id: &str) -> Result<RunSnapshotDto, UiError> {
        self.with_run(run_id, |ds, _, p, r, s| {
            let mut snap = build_snapshot(ds, p, r.clone(), s)?;
            let state_root = p.parent().unwrap_or(ds.state_dir.as_path());
            let (hs_tokens, disk_hs_tokens, ue_tokens) =
                load_observed_token_totals(s, Some(state_root), &r.id);
            apply_observed_tokens(&mut snap.budget, hs_tokens.max(disk_hs_tokens), ue_tokens);
            Ok(snap)
        })
        .await
    }

    async fn get_program(
        &self,
        run_id: &str,
        pid: CandidateId,
    ) -> Result<ProgramDetailDto, UiError> {
        self.with_run(run_id, move |ds, rid, p, r, s| {
            let (prog, blobs) = ds.load_candidate(p, &r, s, pid, &rid)?;
            let baseline = prog
                .parent_id
                .and_then(|parent_id| s.get_candidate(parent_id, blobs.as_ref()).ok().flatten());
            let meas = s
                .list_measurement_details(&r.id, pid)?
                .into_iter()
                .map(|mut m| {
                    m.primary_score = finite_opt(m.primary_score);
                    m.runtime_ms = finite_opt(m.runtime_ms);
                    m.cost_usd = finite_opt(m.cost_usd);
                    m
                })
                .collect();
            Ok(build_program_detail(&prog, baseline.as_ref(), meas))
        })
        .await
    }

    async fn get_diff(&self, run_id: &str, pid: CandidateId) -> Result<DiffResponseDto, UiError> {
        self.with_run(run_id, move |ds, rid, p, r, s| {
            let (child, blobs) = ds.load_candidate(p, &r, s, pid, &rid)?;
            let parent = child
                .parent_id
                .and_then(|id| s.get_candidate(id, blobs.as_ref()).ok().flatten());
            Ok(compute_diff_dto(&child, parent.as_ref()))
        })
        .await
    }

    async fn get_map_elites(
        &self,
        run_id: &str,
        island_id: Option<usize>,
    ) -> Result<MapElitesDto, UiError> {
        self.with_run(run_id, move |ds, rid, p, r, s| {
            let filter = island_id.map(IslandId::new);
            let cells = s.list_map_elite_cells(&r.id, filter)?;
            let all = if filter.is_some() {
                s.list_map_elite_cells(&r.id, None)?
            } else {
                cells.clone()
            };
            let blobs = ds.blob_store_for(p, &r.id);
            Ok(build_map_elites_dto(
                rid,
                &r,
                island_id,
                cells,
                &all,
                &s.list_candidates_for_run(&r.id, blobs.as_ref())?,
            ))
        })
        .await
    }

    async fn get_pareto(
        &self,
        run_id: &str,
        frontier_type: Option<&str>,
    ) -> Result<ParetoDto, UiError> {
        let ft = frontier_type.map(ToOwned::to_owned);
        self.with_run(run_id, move |ds, rid, p, r, s| {
            let blobs = ds.blob_store_for(p, &r.id);
            Ok(build_pareto_dto(
                &rid,
                ft.as_deref(),
                s.list_pareto_frontier(&r.id, None)?,
                &s.list_candidates_for_run(&r.id, blobs.as_ref())?,
            ))
        })
        .await
    }

    async fn get_tree(&self, run_id: &str) -> Result<LineageTreeDto, UiError> {
        self.with_run(run_id, move |ds, rid, p, r, s| {
            let blobs = ds.blob_store_for(p, &r.id);
            Ok(build_tree_dto(
                rid,
                r.best_candidate_id,
                &s.list_candidates_for_run(&r.id, blobs.as_ref())?,
            ))
        })
        .await
    }

    async fn get_bandit(&self, run_id: &str) -> Result<BanditDto, UiError> {
        self.with_run(run_id, move |ds, rid, p, r, s| {
            let schedulers = s
                .list_bandit_states(&r.id)?
                .into_iter()
                .map(|b| parse_bandit_state(b.name, b.state, b.updated_at))
                .collect();
            let blobs = ds.blob_store_for(p, &r.id);
            let mut budget = compute_budget(&r, &s.list_candidates_for_run(&r.id, blobs.as_ref())?);
            let state_root = p.parent().unwrap_or(ds.state_dir.as_path());
            let (hs_tokens, disk_hs_tokens, ue_tokens) =
                load_observed_token_totals(s, Some(state_root), &r.id);
            apply_observed_tokens(&mut budget, hs_tokens.max(disk_hs_tokens), ue_tokens);
            Ok(BanditDto {
                run_id: rid,
                budget,
                schedulers,
            })
        })
        .await
    }

    async fn get_migrations(&self, run_id: &str) -> Result<MigrationsDto, UiError> {
        self.with_run(run_id, move |ds, rid, p, r, s| {
            let blobs = ds.blob_store_for(p, &r.id);
            Ok(MigrationsDto {
                run_id: rid,
                islands: sanitize_islands(s.list_islands(&r.id)?),
                migrations: collect_migrations(
                    &s.list_candidates_for_run(&r.id, blobs.as_ref())?,
                    ds.ledger_path_for(p, &r.id).as_deref(),
                ),
            })
        })
        .await
    }

    async fn get_insights(&self, run_id: &str) -> Result<InsightsDto, UiError> {
        self.with_run(run_id, move |_, rid, _, r, s| {
            let history: Vec<InsightRowDto> = s
                .list_insights(&r.id, 50)?
                .into_iter()
                .map(|InsightHistoryRow { id, insight }| InsightRowDto { id, insight })
                .collect();
            let dead_ends: Vec<ParadigmAttemptDto> = s
                .list_dead_ends(&r.id, 50)?
                .into_iter()
                .map(ParadigmAttemptDto::from)
                .collect();
            Ok(InsightsDto {
                run_id: rid,
                latest: history.first().cloned(),
                history,
                strategies: s.list_strategies(&r.id)?,
                tpe_trials: s.list_tpe_trials(&r.id)?,
                dead_ends,
            })
        })
        .await
    }

    async fn get_architecture(&self, run_id: &str) -> Result<ArchitectureViewDto, UiError> {
        self.with_run(run_id, move |ds, rid, p, r, s| {
            let blobs = ds.blob_store_for(p, &r.id);
            let candidates = s.list_candidates_for_run(&r.id, blobs.as_ref())?;
            build_architecture_dto(
                rid,
                &r,
                s,
                &candidates,
                ds.ledger_path_for(p, &r.id).as_deref(),
            )
        })
        .await
    }

    async fn poll_data_versions(&self) -> Result<BTreeMap<String, i64>, UiError> {
        self.run_blocking(|ds| {
            Ok(ds
                .discover_db_paths()
                .into_iter()
                .map(|p| {
                    let version = ds.read_data_version_for(&p);
                    (p.to_string_lossy().into_owned(), version)
                })
                .collect())
        })
        .await
    }
}

/// Discovers candidate SQLite DB files under `state_dir` (shared DB + per-run DBs).
#[must_use]
pub fn discover_sqlite_dbs(state_dir: &Path, explicit_db: Option<&Path>) -> Vec<PathBuf> {
    let mut found = BTreeSet::new();
    for p in explicit_db
        .into_iter()
        .map(Path::to_path_buf)
        .chain([state_dir.join("brachis.db")])
    {
        if p.is_file() {
            found.insert(p);
        }
    }
    for entry in fs::read_dir(state_dir.join("runs"))
        .into_iter()
        .flatten()
        .flatten()
    {
        let candidate = entry.path().join("brachis.db");
        if candidate.is_file() {
            found.insert(candidate);
        }
    }
    found.into_iter().collect()
}

fn validate_run_id(id: &str) -> Result<(), UiError> {
    if id.is_empty() || id.len() > 200 || ["..", "/", "\\", "\0"].iter().any(|b| id.contains(b)) {
        return Err(UiError::BadRequest(format!("invalid run id '{id}'")));
    }
    Ok(())
}

/// Extracts `(score, cpu_us, status, accepted)` summary fields from a candidate program.
pub(super) fn cand_view(p: &Program) -> (Option<f64>, Option<f64>, String, bool) {
    let score = finite_opt(
        p.eval_report
            .as_ref()
            .and_then(|r| r.primary_score)
            .or_else(|| {
                p.metrics
                    .get("combined_score")
                    .or_else(|| p.metrics.get("score"))
                    .copied()
            }),
    );
    let accepted = match p.acceptance {
        AcceptanceState::Champion | AcceptanceState::SteppingStone => true,
        AcceptanceState::Rejected => false,
        AcceptanceState::Pending => p
            .metadata
            .get("accepted")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| {
                match p
                    .metadata
                    .get("gate_decision")
                    .and_then(Value::as_str)
                    .map(str::to_ascii_lowercase)
                {
                    Some(ref d) if d.contains("accept") => true,
                    Some(ref d) if d.contains("reject") || d.contains("rollback") => false,
                    _ => matches!(
                        p.eval_report.as_ref().map(|r| r.status),
                        Some(EvalStatus::Passed)
                    ),
                }
            }),
    };
    (score, finite_opt(cand_cpu(p)), cand_status(p), accepted)
}

/// Extracts CPU time in microseconds from candidate metrics or evaluation measurements.
pub(super) fn cand_cpu(p: &Program) -> Option<f64> {
    p.metrics
        .get("cpu_us")
        .or_else(|| p.metrics.get("net_cpu_us"))
        .copied()
        .or_else(|| {
            let m = &p.eval_report.as_ref()?.measurements;
            m.scalar_scores
                .get("cpu_us")
                .or_else(|| m.scalar_scores.get("net_cpu_us"))
                .copied()
                .or_else(|| m.runtime_ms.map(|ms| ms * 1_000.0))
        })
}

/// Returns the normalized snake_case evaluation status label for `p`.
pub(super) fn cand_status(p: &Program) -> String {
    enum_label(
        p.eval_report
            .as_ref()
            .map_or(EvalStatus::Pending, |r| r.status),
    )
}

/// Returns the human-readable 3-layer acceptance gate badge label for `p`.
pub(super) fn gate_label(p: &Program, accepted: bool, status: &str) -> String {
    match p.acceptance {
        AcceptanceState::Champion => "Champion".to_owned(),
        AcceptanceState::SteppingStone => "SteppingStone".to_owned(),
        AcceptanceState::Rejected => "Rejected".to_owned(),
        AcceptanceState::Pending => p
            .metadata
            .get("gate_decision")
            .and_then(Value::as_str)
            .map_or_else(
                || {
                    if accepted {
                        "accept"
                    } else if status == "passed" {
                        "reject"
                    } else {
                        status
                    }
                    .into()
                },
                Into::into,
            ),
    }
}

/// Reads cumulative tokens persisted in SQLite `hard_stop_state`, on-disk `HardStopState`,
/// and `usage_events` so all 4 surfaces agree on `max(sql_hard_stops, disk_hard_stops,
/// sum_all_candidates, sum_usage_events)`.
pub(super) fn load_observed_token_totals(
    store: &SqliteStore,
    state_dir: Option<&Path>,
    run_id: &RunId,
) -> (u64, u64, u64) {
    let conn = store.connection();
    let hard_stop_tokens = store
        .list_bandit_states(run_id)
        .ok()
        .and_then(|rows| {
            rows.into_iter()
                .find(|r| r.name == "hard_stop_state")
                .and_then(|r| r.state.get("total_tokens").and_then(Value::as_u64))
        })
        .unwrap_or(0);
    let disk_hard_stop_tokens = state_dir
        .map(|root| {
            brachis_core::HardStopState::load(
                &root.join("runs").join(sanitize_segment(run_id.as_str())),
            )
            .total_tokens
        })
        .unwrap_or(0);
    let has_usage_table: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='usage_events'",
            [],
            |_| Ok(true),
        )
        .unwrap_or(false);
    let usage_event_tokens: u64 = if has_usage_table {
        conn.query_row(
            "SELECT COALESCE(SUM(total_tokens), 0) FROM usage_events WHERE run_id = ?1",
            [run_id.as_str()],
            |r| r.get::<_, i64>(0),
        )
        .ok()
        .map(|v| v.max(0) as u64)
        .unwrap_or(0)
    } else {
        0
    };
    (hard_stop_tokens, disk_hard_stop_tokens, usage_event_tokens)
}

/// Raises `budget.total_tokens` to `max(candidates_sum, hard_stop_tokens, usage_event_tokens)`
/// and refreshes `token_ratio`.
pub(super) fn apply_observed_tokens(
    budget: &mut BudgetDto,
    hard_stop_tokens: u64,
    usage_event_tokens: u64,
) {
    let aggregated = budget
        .total_tokens
        .max(hard_stop_tokens)
        .max(usage_event_tokens);
    budget.total_tokens = aggregated;
    budget.token_ratio = budget
        .max_total_tokens
        .filter(|&m| m > 0)
        .map(|m| (aggregated as f64 / m as f64).clamp(0.0, 2.0));
}

/// Aggregates USD spend and token consumption against configured budget caps.
pub(super) fn compute_budget(run: &RunRecord, candidates: &[Program]) -> BudgetDto {
    let (total_cost_usd, max_cost_usd) = (
        finite_zero(run.total_cost_usd),
        finite_opt(run.config.max_cost_usd),
    );
    let (mut total_tokens, mut max_total_tokens) = (0u64, run.config.max_total_tokens);
    for p in candidates {
        if let Some(tokens) = p.effective_tokens_used() {
            total_tokens = total_tokens.saturating_add(tokens);
        }
        max_total_tokens =
            max_total_tokens.or_else(|| p.metadata.get("max_total_tokens").and_then(Value::as_u64));
    }
    BudgetDto {
        total_cost_usd,
        max_cost_usd,
        total_tokens,
        max_total_tokens,
        cost_ratio: max_cost_usd
            .filter(|&m| m > 0.0)
            .map(|m| (total_cost_usd / m).clamp(0.0, 2.0)),
        token_ratio: max_total_tokens
            .filter(|&m| m > 0)
            .map(|m| (total_tokens as f64 / m as f64).clamp(0.0, 2.0)),
    }
}

/// Converts a float map into JSON values while encoding non-finite floats safely as strings.
pub(super) fn sanitize_f64_map(m: &BTreeMap<String, f64>) -> BTreeMap<String, Value> {
    m.iter()
        .map(|(k, &v)| {
            (
                k.clone(),
                if v.is_finite() {
                    json!(v)
                } else if v.is_nan() {
                    json!("NaN")
                } else if v.is_sign_positive() {
                    json!("Infinity")
                } else {
                    json!("-Infinity")
                },
            )
        })
        .collect()
}

/// Filters out NaN and infinite values from an optional float.
pub(super) fn finite_opt(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite())
}

/// Replaces non-finite floats with `0.0` for safe JSON serialization.
pub(super) fn finite_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// Serializes an enum value into its canonical string label.
pub(super) fn enum_label<T: Serialize>(v: T) -> String {
    match serde_json::to_value(v) {
        Ok(Value::String(s)) => s,
        Ok(other) => other.to_string(),
        Err(_) => "unknown".into(),
    }
}

/// Truncates a UTF-8 string to at most `max_bytes` on a valid char boundary.
pub(super) fn truncate_utf8(s: &str, max_bytes: usize) -> (String, bool) {
    if s.len() <= max_bytes {
        return (s.into(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (s[..end].into(), true)
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn observed_token_totals_reads_usage_events_and_hard_stop_state() {
        let store = SqliteStore::open_in_memory().expect("open in-memory sqlite");
        let run_id = RunId::from_slug("ui-budget-test");
        let cfg = brachis_core::EvolutionConfig {
            max_total_tokens: Some(10_000),
            ..Default::default()
        };
        let rec = RunRecord {
            id: run_id.clone(),
            name: Some("ui-budget".to_owned()),
            preset: "adaptive".to_owned(),
            status: "running".to_owned(),
            config: cfg,
            workspace_dir: "/tmp".to_owned(),
            baseline_score: None,
            best_score: Some(1.0),
            best_candidate_id: None,
            iteration: 1,
            max_iterations: 10,
            total_evaluations: 1,
            accepted_count: 1,
            rejected_count: 0,
            stagnation_steps: 0,
            total_cost_usd: 0.0,
            git_accepted_oid: None,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        };
        store.upsert_run(&rec).expect("upsert run");
        store
            .upsert_bandit_state(&run_id, "hard_stop_state", &json!({"total_tokens": 1200}))
            .expect("upsert hard_stop_state");
        let sql = format!(
            "INSERT INTO usage_events (
                run_id, usage_id, source, candidate_id, attempt_id, model,
                input_tokens, output_tokens, total_tokens,
                actual_cost_usd, list_cost_usd, cost_basis, missing_reason,
                execution_ms, credibility, created_at
            ) VALUES ('{}', 'u1', 'mcp_ext', NULL, NULL, NULL, NULL, NULL, 3500, NULL, NULL, 'unknown', NULL, NULL, 'client_reported', '{}')",
            run_id.as_str(),
            chrono::Utc::now().to_rfc3339()
        );
        store
            .connection()
            .execute(&sql, [])
            .expect("insert usage event");

        let (hs, disk_hs, ue) = load_observed_token_totals(&store, None, &run_id);
        assert_eq!(hs, 1200);
        assert_eq!(disk_hs, 0);
        assert_eq!(ue, 3500);
        let mut budget = compute_budget(&rec, &[]);
        assert_eq!(budget.total_tokens, 0);
        apply_observed_tokens(&mut budget, hs.max(disk_hs), ue);
        assert_eq!(budget.total_tokens, 3500);
        assert_eq!(budget.token_ratio, Some(0.35));
    }
}
