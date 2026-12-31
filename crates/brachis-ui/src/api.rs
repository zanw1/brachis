//! REST API route handlers for `/api/*`.

use axum::extract::{Path, Query, State};
use axum::routing::get;
use axum::{Json, Router};
use brachis_core::CandidateId;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::state::{
    ArchitectureViewDto, BanditDto, DiffResponseDto, InsightsDto, LineageTreeDto, MapElitesDto,
    MigrationsDto, ParetoDto, ProgramDetailDto, RunSnapshotDto, RunSummaryDto, UiError, UiState,
};

/// Query parameters for `GET /api/runs/{id}/map-elites`.
#[derive(Debug, Default, Deserialize)]
pub struct MapElitesQuery {
    pub island: Option<usize>,
}

/// Query parameters for `GET /api/runs/{id}/pareto`.
#[derive(Debug, Default, Deserialize)]
pub struct ParetoQuery {
    pub frontier_type: Option<String>,
}

/// Builds the sub-router exposing all 12 `/api/*` REST endpoints.
pub fn api_router() -> Router<UiState> {
    Router::new()
        .route("/api/health", get(health))
        .route("/api/runs", get(list_runs))
        .route("/api/runs/{id}/snapshot", get(get_snapshot))
        .route("/api/runs/{id}/programs/{pid}", get(get_program))
        .route("/api/runs/{id}/diff/{pid}", get(get_diff))
        .route("/api/runs/{id}/map-elites", get(get_map_elites))
        .route("/api/runs/{id}/pareto", get(get_pareto))
        .route("/api/runs/{id}/tree", get(get_tree))
        .route("/api/runs/{id}/bandit", get(get_bandit))
        .route("/api/runs/{id}/migrations", get(get_migrations))
        .route("/api/runs/{id}/insights", get(get_insights))
        .route("/api/runs/{id}/architecture", get(get_architecture))
}

fn parse_cid(pid: &str) -> Result<CandidateId, UiError> {
    pid.parse()
        .map_err(|_| UiError::BadRequest(format!("invalid candidate UUID '{pid}'")))
}

async fn health(State(s): State<UiState>) -> Json<Value> {
    let mode = if s.event_tx.is_some() {
        "broadcast"
    } else {
        "poll"
    };
    Json(json!({ "ok": true, "mode": mode, "default_run_id": s.default_run_id }))
}
async fn list_runs(State(s): State<UiState>) -> Result<Json<Vec<RunSummaryDto>>, UiError> {
    Ok(Json(s.data_source.list_runs().await?))
}
async fn get_snapshot(
    State(s): State<UiState>,
    Path(id): Path<String>,
) -> Result<Json<RunSnapshotDto>, UiError> {
    Ok(Json(s.data_source.get_snapshot(&id).await?))
}
async fn get_program(
    State(s): State<UiState>,
    Path((id, pid)): Path<(String, String)>,
) -> Result<Json<ProgramDetailDto>, UiError> {
    Ok(Json(
        s.data_source.get_program(&id, parse_cid(&pid)?).await?,
    ))
}
async fn get_diff(
    State(s): State<UiState>,
    Path((id, pid)): Path<(String, String)>,
) -> Result<Json<DiffResponseDto>, UiError> {
    Ok(Json(s.data_source.get_diff(&id, parse_cid(&pid)?).await?))
}
async fn get_map_elites(
    State(s): State<UiState>,
    Path(id): Path<String>,
    Query(q): Query<MapElitesQuery>,
) -> Result<Json<MapElitesDto>, UiError> {
    Ok(Json(s.data_source.get_map_elites(&id, q.island).await?))
}
async fn get_pareto(
    State(s): State<UiState>,
    Path(id): Path<String>,
    Query(q): Query<ParetoQuery>,
) -> Result<Json<ParetoDto>, UiError> {
    Ok(Json(
        s.data_source
            .get_pareto(&id, q.frontier_type.as_deref())
            .await?,
    ))
}
async fn get_tree(
    State(s): State<UiState>,
    Path(id): Path<String>,
) -> Result<Json<LineageTreeDto>, UiError> {
    Ok(Json(s.data_source.get_tree(&id).await?))
}
async fn get_bandit(
    State(s): State<UiState>,
    Path(id): Path<String>,
) -> Result<Json<BanditDto>, UiError> {
    Ok(Json(s.data_source.get_bandit(&id).await?))
}
async fn get_migrations(
    State(s): State<UiState>,
    Path(id): Path<String>,
) -> Result<Json<MigrationsDto>, UiError> {
    Ok(Json(s.data_source.get_migrations(&id).await?))
}
async fn get_insights(
    State(s): State<UiState>,
    Path(id): Path<String>,
) -> Result<Json<InsightsDto>, UiError> {
    Ok(Json(s.data_source.get_insights(&id).await?))
}
async fn get_architecture(
    State(s): State<UiState>,
    Path(id): Path<String>,
) -> Result<Json<ArchitectureViewDto>, UiError> {
    Ok(Json(s.data_source.get_architecture(&id).await?))
}
