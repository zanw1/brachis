//! Embedded Axum HTTP + SSE dashboard crate for `Brachis`.
//! Zero Node/npm build step: modular `assets/` (HTML/CSS/JS) are embedded via `rust-embed` with strict CSP.

pub mod api;
pub mod sse;
pub mod state;

use std::collections::BTreeSet;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use rust_embed::RustEmbed;
use tokio::net::TcpListener;

pub use brachis_core;
pub use state::{
    ArchTransitionViewDto, ArchitectureViewDto, AttributionViewDto, BanditArmDto, BanditDto,
    BanditStateDto, BranchSlotViewDto, BudgetDto, CandidateSummaryDto, CurvePointDto, DiffLineDto,
    DiffResponseDto, DirectionSummaryViewDto, FeatureBoundDto, HotspotDto, InsightRowDto,
    InsightsDto, IslandDto, IslandRoleViewDto, LineageTreeDto, MapEliteCellDto, MapElitesDto,
    MeasurementRowDto, MigrationEventDto, MigrationsDto, ParadigmAttemptDto, ParetoCandidateDto,
    ParetoDto, ParetoEntryDto, PesSummaryViewDto, PortfolioMemberViewDto, PortfolioSummaryViewDto,
    PrimitiveSummaryViewDto, ProgramDetailDto, RunSnapshotDto, RunSummaryDto, SaturationViewDto,
    SqliteUiDataSource, SupernetSummaryViewDto, TaskProfileViewDto, TreeEdgeDto, TreeNodeDto,
    UiDataSource, UiError, UiSseEvent, UiState,
};

/// Default loopback bind address for the dashboard server.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8787";

const CSP_HEADER: &str = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'";

#[derive(RustEmbed)]
#[folder = "assets/"]
struct Assets;

/// Returns the embedded HTML source of the single-page dashboard.
#[must_use]
pub fn embedded_index_html() -> Option<String> {
    Assets::get("index.html").and_then(|f| String::from_utf8(f.data.into_owned()).ok())
}

/// Returns the strict Content-Security-Policy header enforced on dashboard and merged routes.
#[must_use]
pub const fn csp_header() -> &'static str {
    CSP_HEADER
}

fn base_router(state: UiState) -> Router {
    Router::new()
        .route("/", get(serve_index))
        .route("/index.html", get(serve_index))
        .route("/assets/{*path}", get(serve_asset))
        .route("/events", get(sse::events_handler))
        .merge(api::api_router())
        .with_state(state)
}

/// Normalized lowercase hostnames/IPs allowed in HTTP `Host` and `Origin` headers.
#[derive(Clone, Debug)]
struct DnsRebindingAllowlist {
    hosts: Arc<BTreeSet<String>>,
}

impl DnsRebindingAllowlist {
    fn loopback() -> Self {
        let hosts = ["localhost", "127.0.0.1", "::1"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        Self {
            hosts: Arc::new(hosts),
        }
    }

    fn for_bind_addr(addr: SocketAddr) -> Self {
        let mut hosts: BTreeSet<String> = ["localhost", "127.0.0.1", "::1"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let ip = addr.ip();
        if !ip.is_loopback() && !ip.is_unspecified() {
            hosts.insert(ip.to_string().to_ascii_lowercase());
            if let IpAddr::V6(v6) = ip
                && let Some(v4) = v6.to_ipv4_mapped()
            {
                hosts.insert(v4.to_string());
            }
        }
        Self {
            hosts: Arc::new(hosts),
        }
    }

    fn is_allowed(&self, host: &str) -> bool {
        let lower = host.to_ascii_lowercase();
        self.hosts.contains(&lower)
    }
}

/// Extracts the bare host (without brackets or `:port`) from an HTTP authority (`Host` header).
fn extract_authority_host(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains(['/', '?', '#', '@', '\\', ' ', '\t', '\r', '\n']) {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let (ipv6, after) = rest.split_once(']')?;
        if ipv6.is_empty() || !ipv6.contains(':') {
            return None;
        }
        if let Some(port) = after.strip_prefix(':') {
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
        } else if !after.is_empty() {
            return None;
        }
        return Some(ipv6);
    }
    if let Some((host, port)) = trimmed.rsplit_once(':') {
        // Multiple colons without brackets indicate a bare IPv6 literal.
        if host.contains(':') {
            return Some(trimmed);
        }
        if host.is_empty() || port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        return Some(host);
    }
    Some(trimmed)
}

/// Extracts the bare host from an HTTP `Origin` header, allowing only `http://` scheme.
fn extract_origin_host(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.len() <= "http://".len() || !trimmed[..7].eq_ignore_ascii_case("http://") {
        return None;
    }
    extract_authority_host(&trimmed[7..])
}

/// Rejects DNS-rebinding `Host` headers and untrusted cross-origin `Origin` headers with `403 Forbidden`.
async fn dns_rebinding_guard(
    State(allowlist): State<DnsRebindingAllowlist>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let host_ok = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .and_then(extract_authority_host)
        .is_some_and(|h| allowlist.is_allowed(h));
    if !host_ok {
        return (StatusCode::FORBIDDEN, "forbidden host").into_response();
    }
    if let Some(origin_val) = req.headers().get(header::ORIGIN) {
        let origin_ok = origin_val
            .to_str()
            .ok()
            .and_then(extract_origin_host)
            .is_some_and(|h| allowlist.is_allowed(h));
        if !origin_ok {
            return (StatusCode::FORBIDDEN, "forbidden origin").into_response();
        }
    }
    next.run(req).await
}

/// Builds the complete `brachis-ui` Axum router (`/`, `/assets/*`, `/api/*`, `/events`), composable with `/mcp`.
pub fn router(state: UiState) -> Router {
    let allowlist = DnsRebindingAllowlist::loopback();
    base_router(state)
        .layer(middleware::from_fn_with_state(
            allowlist,
            dns_rebinding_guard,
        ))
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
    let allowlist = DnsRebindingAllowlist::for_bind_addr(addr);
    let app = match extra_router {
        Some(extra) => base_router(state).merge(extra),
        None => base_router(state),
    }
    .layer(middleware::from_fn_with_state(
        allowlist,
        dns_rebinding_guard,
    ))
    .layer(middleware::from_fn(security_headers));
    let listener = TcpListener::bind(addr).await?;
    tracing::info!(url = %format!("http://{addr}"), "brachis-ui dashboard listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            if let Err(err) = tokio::signal::ctrl_c().await {
                tracing::warn!(error = %err, "failed to listen for Ctrl-C shutdown signal");
            }
            tracing::info!("shutting down brachis-ui dashboard");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_handles_ipv4_ipv6_explicit_bind_and_rejects_unspecified_or_evil() {
        let loop_only = DnsRebindingAllowlist::loopback();
        assert_eq!(extract_authority_host("127.0.0.1:8787"), Some("127.0.0.1"));
        assert_eq!(extract_authority_host("localhost:8787"), Some("localhost"));
        assert_eq!(extract_authority_host("[::1]:8787"), Some("::1"));
        assert_eq!(extract_authority_host("::1"), Some("::1"));
        assert_eq!(
            extract_authority_host("evil.example:8787"),
            Some("evil.example")
        );
        assert_eq!(extract_authority_host("localhost:notaport"), None);
        assert_eq!(
            extract_origin_host("http://localhost:8787"),
            Some("localhost")
        );
        assert_eq!(extract_origin_host("http://[::1]:8787"), Some("::1"));
        assert_eq!(extract_origin_host("http://localhost@evil.example"), None);
        assert_eq!(extract_origin_host("https://evil.example"), None);
        assert_eq!(extract_origin_host("null"), None);

        assert!(loop_only.is_allowed("127.0.0.1"));
        assert!(loop_only.is_allowed("LOCALHOST"));
        assert!(loop_only.is_allowed("::1"));
        assert!(!loop_only.is_allowed("evil.example"));
        assert!(!loop_only.is_allowed("192.168.1.10"));

        let lan = DnsRebindingAllowlist::for_bind_addr("192.168.1.10:8787".parse().unwrap());
        assert!(lan.is_allowed("192.168.1.10"));
        assert!(lan.is_allowed("127.0.0.1"));
        assert!(!lan.is_allowed("evil.example"));

        let any_addr = DnsRebindingAllowlist::for_bind_addr("0.0.0.0:8787".parse().unwrap());
        assert!(!any_addr.is_allowed("0.0.0.0"));
        assert!(!any_addr.is_allowed("evil.example"));
    }
}
