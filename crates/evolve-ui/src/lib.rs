//! Embedded Axum HTTP + SSE dashboard crate for `evolve-rs`.
//! Zero Node/npm build step: modular `assets/` (HTML/CSS/JS) are embedded via `rust-embed` with strict CSP.

pub mod api;
pub mod sse;
pub mod state;

use std::net::SocketAddr;

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderValue, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use rust_embed::RustEmbed;
use tokio::net::TcpListener;

pub use evolve_core;
pub use state::{
    ArchTransitionViewDto, ArchitectureViewDto, BanditArmDto, BanditDto, BanditStateDto,
    BranchSlotViewDto, BudgetDto, CandidateSummaryDto, CurvePointDto, DiffLineDto, DiffResponseDto,
    DirectionSummaryViewDto, FeatureBoundDto, HotspotDto, InsightRowDto, InsightsDto, IslandDto,
    IslandRoleViewDto, LineageTreeDto, MapEliteCellDto, MapElitesDto, MeasurementRowDto,
    MigrationEventDto, MigrationsDto, ParadigmAttemptDto, ParetoCandidateDto, ParetoDto,
    ParetoEntryDto, PesSummaryViewDto, PortfolioMemberViewDto, PortfolioSummaryViewDto,
    PrimitiveSummaryViewDto, ProgramDetailDto, RunSnapshotDto, RunSummaryDto, SaturationViewDto,
    SqliteUiDataSource, TreeEdgeDto, TreeNodeDto, UiDataSource, UiError, UiSseEvent, UiState,
};

/// Default loopback bind address for the dashboard server.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8787";

const CSP_HEADER: &str = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'";

#[derive(RustEmbed)]
#[folder = "assets/"]
struct Assets;

/// Returns the embedded HTML source of the single-page dashboard.
#[must_use]
pub fn embedded_index_html() -> Option<String> {
    Assets::get("index.html").and_then(|f| String::from_utf8(f.data.into_owned()).ok())
}

/// Builds the complete `evolve-ui` Axum router (`/`, `/assets/*`, `/api/*`, `/events`), composable with `/mcp`.
pub fn router(state: UiState) -> Router {
    Router::new()
        .route("/", get(serve_index))
        .route("/index.html", get(serve_index))
        .route("/assets/{*path}", get(serve_asset))
        .route("/events", get(sse::events_handler))
        .merge(api::api_router())
        .with_state(state)
        .layer(middleware::from_fn(security_headers))
}

/// Runs the dashboard HTTP/SSE server until `Ctrl-C` is received.
pub async fn serve(state: UiState, bind_addr: &str) -> anyhow::Result<()> {
    serve_with_extra(state, bind_addr, None).await
}

/// Runs the dashboard HTTP/SSE server optionally merged with an extra router (e.g., `/mcp`).
pub async fn serve_with_extra(
    state: UiState,
    bind_addr: &str,
    extra_router: Option<Router>,
) -> anyhow::Result<()> {
    let addr: SocketAddr = bind_addr
        .parse()
        .map_err(|e| anyhow::anyhow!("invalid bind address '{bind_addr}': {e}"))?;
    if !addr.ip().is_loopback() {
        tracing::warn!(bind = %addr, "dashboard bound to non-loopback address; restrict access with a firewall or SSH tunnel");
    }
    let app = match extra_router {
        Some(extra) => router(state).merge(extra),
        None => router(state),
    };
    let listener = TcpListener::bind(addr).await?;
    tracing::info!(url = %format!("http://{addr}"), "evolve-ui dashboard listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            if let Err(err) = tokio::signal::ctrl_c().await {
                tracing::warn!(error = %err, "failed to listen for Ctrl-C shutdown signal");
            }
            tracing::info!("shutting down evolve-ui dashboard");
        })
        .await?;
    Ok(())
}

async fn serve_index() -> Response {
    embedded_index_html().map_or_else(
        || (StatusCode::NOT_FOUND, "embedded index.html missing").into_response(),
        |html| Html(html).into_response(),
    )
}

async fn serve_asset(axum::extract::Path(path): axum::extract::Path<String>) -> Response {
    if path.contains("..") || path.starts_with('/') || path.contains('\\') || path.contains('\0') {
        return (StatusCode::BAD_REQUEST, "invalid asset path").into_response();
    }
    let Some(file) = Assets::get(&path) else {
        return (StatusCode::NOT_FOUND, "asset not found").into_response();
    };
    let mime = match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "json" => "application/json",
        _ => "application/octet-stream",
    };
    let mut resp = Response::new(Body::from(file.data.into_owned()));
    if let Ok(val) = HeaderValue::from_str(mime) {
        resp.headers_mut().insert(header::CONTENT_TYPE, val);
    }
    resp
}

async fn security_headers(req: Request<Body>, next: Next) -> Response {
    let no_store = req.uri().path().starts_with("/api/") || req.uri().path() == "/events";
    let mut resp = next.run(req).await;
    let h = resp.headers_mut();
    h.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(CSP_HEADER),
    );
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    h.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    if no_store {
        h.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-store, max-age=0"),
        );
    }
    resp
}
