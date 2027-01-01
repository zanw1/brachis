//! `BrachisMcpServer` implementing `rmcp::ServerHandler`, stderr-only `stdio` runner,
//! and composable Streamable HTTP `axum::Router` mounted at `/mcp` with DNS-rebinding guards.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::UNIX_EPOCH;

use axum::Router;
use rmcp::handler::server::ServerHandler;
use rmcp::model::*;
use rmcp::service::{RequestContext, RoleServer};
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use rmcp::{ErrorData as McpError, ServiceExt};

use crate::backend::McpBackend;
use crate::tasks::EvalTaskCoordinator;
use crate::{prompts, resources, tools};

#[derive(Debug, Clone)]
struct BinaryFingerprint {
    canonical_path: PathBuf,
    dev: u64,
    ino: u64,
    mtime_unix_secs: u64,
    version: &'static str,
}

static STARTUP_BINARY_FINGERPRINT: OnceLock<Option<BinaryFingerprint>> = OnceLock::new();

fn capture_current_binary_fingerprint() -> Option<BinaryFingerprint> {
    let exe = std::env::current_exe().ok()?;
    let canonical_path = std::fs::canonicalize(&exe).unwrap_or(exe);
    let meta = std::fs::metadata(&canonical_path).ok()?;
    let mtime_unix_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    #[cfg(unix)]
    let (dev, ino) = {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino())
    };
    #[cfg(not(unix))]
    let (dev, ino) = (0u64, meta.len());
    Some(BinaryFingerprint {
        canonical_path,
        dev,
        ino,
        mtime_unix_secs,
        version: env!("CARGO_PKG_VERSION"),
    })
}

fn startup_fingerprint() -> Option<&'static BinaryFingerprint> {
    STARTUP_BINARY_FINGERPRINT
        .get_or_init(capture_current_binary_fingerprint)
        .as_ref()
}

/// Checks whether the running executable has been replaced or rebuilt on disk since startup.
#[must_use]
pub fn check_binary_staleness() -> Option<String> {
    let start = startup_fingerprint()?;
    let Some(now) = capture_current_binary_fingerprint() else {
        return Some(format!(
            "running binary {} (v{}) is no longer readable on disk; restart the MCP server",
            start.canonical_path.display(),
            start.version
        ));
    };
    if now.dev != start.dev || now.ino != start.ino || now.mtime_unix_secs != start.mtime_unix_secs
    {
        return Some(format!(
            "MCP server binary {} (v{}) changed on disk since startup (ino {}->{}, mtime {}->{}); restart the MCP server to load the latest build",
            start.canonical_path.display(),
            start.version,
            start.ino,
            now.ino,
            start.mtime_unix_secs,
            now.mtime_unix_secs,
        ));
    }
    None
}

/// Configuration for the Streamable HTTP MCP transport (`/mcp`).
#[derive(Debug, Clone)]
pub struct HttpConfig {
    /// Whether to allow legacy stateful session negotiation alongside stateless requests.
    pub legacy_session_mode: bool,
    /// When `true`, respond with JSON instead of SSE streams where permitted.
    pub json_response: bool,
    /// Allowlisted `Host` headers protecting against DNS rebinding.
    pub allowed_hosts: Vec<String>,
    /// Allowlisted `Origin` header patterns for browser clients.
    pub allowed_origins: Vec<String>,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            legacy_session_mode: true,
            json_response: false,
            allowed_hosts: ["localhost", "127.0.0.1", "[::1]", "::1"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            allowed_origins: ["http://localhost:*", "http://127.0.0.1:*", "http://[::1]:*"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
        }
    }
}

impl HttpConfig {
    /// Extends DNS-rebinding host/origin allowlists with a non-loopback, non-unspecified bind IP.
    #[must_use]
    pub fn with_bind_addr(mut self, addr: SocketAddr) -> Self {
        let ip = addr.ip();
        if !ip.is_loopback() && !ip.is_unspecified() {
            let host_lit = match ip {
                std::net::IpAddr::V4(v4) => v4.to_string(),
                std::net::IpAddr::V6(v6) => format!("[{v6}]"),
            };
            if !self.allowed_hosts.iter().any(|h| h == &host_lit) {
                self.allowed_hosts.push(host_lit.clone());
            }
            let origin_pat = format!("http://{host_lit}:*");
            if !self.allowed_origins.iter().any(|o| o == &origin_pat) {
                self.allowed_origins.push(origin_pat);
            }
        }
        self
    }
}

/// Core MCP server closing over a pluggable [`McpBackend`] and shared [`EvalTaskCoordinator`].
#[derive(Clone)]
pub struct BrachisMcpServer {
    backend: Arc<dyn McpBackend>,
    tasks: EvalTaskCoordinator,
}

impl BrachisMcpServer {
    /// Creates an MCP server backed by `backend` with a fresh [`EvalTaskCoordinator`].
    #[must_use]
    pub fn new(backend: Arc<dyn McpBackend>) -> Self {
        let _fp = startup_fingerprint();
        Self {
            backend,
            tasks: EvalTaskCoordinator::new(),
        }
    }
    /// Creates an MCP server sharing an existing [`EvalTaskCoordinator`].
    #[must_use]
    pub fn with_tasks(backend: Arc<dyn McpBackend>, tasks: EvalTaskCoordinator) -> Self {
        let _fp = startup_fingerprint();
        Self { backend, tasks }
    }
    /// Returns a reference to the underlying [`McpBackend`].
    #[must_use]
    pub fn backend(&self) -> &Arc<dyn McpBackend> {
        &self.backend
    }
}

impl ServerHandler for BrachisMcpServer {
    fn get_info(&self) -> ServerConfig {
        let caps = ServerCapabilities::builder()
            .enable_tools()
            .enable_resources()
            .enable_prompts()
            .enable_tasks()
            .build();
        let tool_total = tools::list_tools().len();
        let build_id = brachis_core::eval::manifest::engine_build_id();
        let mut instructions = format!(
            "Workspace-First evolutionary optimization server ({build_id}) exposing {tool_total} tools (incl. brachis_capabilities, brachis_profile_task, brachis_submit_observations, brachis_precheck, brachis_supernet with 8 actions & lightweight_bandit default, brachis_freeze_proposal, brachis_commit_external_result, brachis_get_receipt, brachis_events_since, brachis_recovery_state, brachis_review_measurement, brachis_record_usage), 8 brachis:// resources (including brachis://runs/{{run_id}}/insights and brachis://docs/evaluator-contract), and 3 prompts. Supports execution_mode: \"internal\" or \"external\" (external_evidence_v1), sandbox_mode: \"local\" (default), \"trusted_host\", or \"docker\", W×R physical branch worktrees, single primary e-process/aKelly/Yuen paired ABBA promotion gates with end-to-end structured gate_diagnostics and Proxy Mirage Guard, offline trace-replay policy evolution, Hydra/AutoFolio single-file portfolio dispatcher synthesis (brachis_portfolio_dispatch), dual-oracle adversarial CEGIS (brachis_adversarial_cegis), MDL primitive/morphism extraction (brachis_extract_primitives), multi-language aegraph + egglog equality-saturation with empirical Python verification (brachis_eqsat_optimize), per-file TPE patching (brachis_tpe_suggest), and verified champion export (brachis_export_champion). Default tool outputs are compact (<400 tokens; pass detail=\"full\" on brachis_next_task for expanded telemetry) with brachis:// resource_links. Follow Diagnose -> Multi-Branch Architectural Search -> Specialist Synthesis / CEGIS / EqSat / Policy Replay -> Late-Stage Tune -> Verified Export; never overwrite client files outside explicit export or branch worktree staging, and never return API keys.",
        );
        if let Some(warning) = check_binary_staleness() {
            instructions.push_str(" WARNING: ");
            instructions.push_str(&warning);
        }
        ServerConfig::new(caps)
            .with_server_info(Implementation::new(
                "brachis-mcp",
                env!("CARGO_PKG_VERSION"),
            ))
            .with_instructions(instructions)
    }
    async fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult {
            tools: tools::list_tools(),
            ..Default::default()
        })
    }
    fn get_tool(&self, name: &str) -> Option<Tool> {
        tools::get_tool(name)
    }
    async fn call_tool(
        &self,
        req: CallToolRequestParams,
        ctx: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        tools::call_tool(
            &self.backend,
            &self.tasks,
            req,
            ctx.client_capabilities()
                .is_some_and(|c| c.supports_tasks()),
        )
        .await
    }
    async fn list_resources(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        Ok(ListResourcesResult {
            resources: resources::summary_resources(&self.backend.list_run_ids().await),
            ..Default::default()
        })
    }
    async fn list_resource_templates(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListResourceTemplatesResult, McpError> {
        Ok(ListResourceTemplatesResult {
            resource_templates: resources::list_resource_templates(),
            ..Default::default()
        })
    }
    async fn read_resource(
        &self,
        req: ReadResourceRequestParams,
        _: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        let (mime, text) = self
            .backend
            .read_resource(&req.uri)
            .await
            .map_err(|e| e.into_mcp_error())?;
        Ok(ReadResourceResponse::Complete(
            resources::text_resource_result(req.uri, &mime, text),
        ))
    }
    async fn list_prompts(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListPromptsResult, McpError> {
        Ok(ListPromptsResult {
            prompts: prompts::list_prompts(),
            ..Default::default()
        })
    }
    async fn get_prompt(
        &self,
        req: GetPromptRequestParams,
        _: RequestContext<RoleServer>,
    ) -> Result<GetPromptResponse, McpError> {
        prompts::get_prompt(&req).map(GetPromptResponse::Complete)
    }
    async fn get_task(
        &self,
        req: GetTaskParams,
        _: RequestContext<RoleServer>,
    ) -> Result<GetTaskResult, McpError> {
        self.tasks.get_task(&req.task_id)
    }
    async fn update_task(
        &self,
        req: UpdateTaskParams,
        _: RequestContext<RoleServer>,
    ) -> Result<(), McpError> {
        self.tasks.update_task(&req.task_id, req.input_responses)
    }
    async fn cancel_task(
        &self,
        req: CancelTaskParams,
        _: RequestContext<RoleServer>,
    ) -> Result<(), McpError> {
        self.tasks.cancel_task(&req.task_id)
    }
}

/// Runs the MCP server over `stdio` with stderr-only tracing.
pub async fn run_stdio(backend: Arc<dyn McpBackend>) -> anyhow::Result<()> {
    crate::init_stderr_tracing("info");
    BrachisMcpServer::new(backend)
        .serve(rmcp::transport::io::stdio_pipes())
        .await?
        .waiting()
        .await?;
    Ok(())
}

/// Builds a composable `axum::Router` mounting `StreamableHttpService` at `/mcp`.
pub fn router(backend: Arc<dyn McpBackend>, config: HttpConfig) -> Router {
    let tasks = EvalTaskCoordinator::new();
    let http_cfg = StreamableHttpServerConfig::default()
        .with_legacy_session_mode(config.legacy_session_mode)
        .with_json_response(config.json_response)
        .with_allowed_hosts(config.allowed_hosts)
        .with_allowed_origins(config.allowed_origins)
        .enforce_origin_validation();
    let service = StreamableHttpService::new(
        move || {
            Ok(BrachisMcpServer::with_tasks(
                Arc::clone(&backend),
                tasks.clone(),
            ))
        },
        Arc::new(LocalSessionManager::default()),
        http_cfg,
    );
    Router::new().nest_service("/mcp", service)
}

/// Serves the Streamable HTTP MCP endpoint (`/mcp`) standalone on `bind`.
pub async fn run_http(
    backend: Arc<dyn McpBackend>,
    bind: SocketAddr,
    config: HttpConfig,
) -> anyhow::Result<()> {
    crate::init_stderr_tracing("info");
    let listener = tokio::net::TcpListener::bind(bind).await?;
    tracing::info!(%bind, path = "/mcp", "brachis-mcp Streamable HTTP server listening");
    axum::serve(listener, router(backend, config)).await?;
    Ok(())
}
