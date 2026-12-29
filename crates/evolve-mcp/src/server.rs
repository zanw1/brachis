//! `EvolveMcpServer` implementing `rmcp::ServerHandler`, stderr-only `stdio` runner,
//! and composable Streamable HTTP `axum::Router` mounted at `/mcp` with DNS-rebinding guards.

use std::net::SocketAddr;
use std::sync::Arc;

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

/// Core MCP server closing over a pluggable [`McpBackend`] and shared [`EvalTaskCoordinator`].
#[derive(Clone)]
pub struct EvolveMcpServer {
    backend: Arc<dyn McpBackend>,
    tasks: EvalTaskCoordinator,
}

impl EvolveMcpServer {
    /// Creates an MCP server backed by `backend` with a fresh [`EvalTaskCoordinator`].
    #[must_use]
    pub fn new(backend: Arc<dyn McpBackend>) -> Self {
        Self {
            backend,
            tasks: EvalTaskCoordinator::new(),
        }
    }
    /// Creates an MCP server sharing an existing [`EvalTaskCoordinator`].
    #[must_use]
    pub fn with_tasks(backend: Arc<dyn McpBackend>, tasks: EvalTaskCoordinator) -> Self {
        Self { backend, tasks }
    }
    /// Returns a reference to the underlying [`McpBackend`].
    #[must_use]
    pub fn backend(&self) -> &Arc<dyn McpBackend> {
        &self.backend
    }
}

impl ServerHandler for EvolveMcpServer {
    fn get_info(&self) -> ServerConfig {
        let caps = ServerCapabilities::builder()
            .enable_tools()
            .enable_resources()
            .enable_prompts()
            .enable_tasks()
            .build();
        ServerConfig::new(caps)
            .with_server_info(Implementation::new("evolve-mcp", env!("CARGO_PKG_VERSION")))
            .with_instructions("Workspace-First evolutionary optimization server exposing 24 tools and 7 evolve:// resources (including evolve://docs/evaluator-contract). Supports sandbox_mode: \"local\" (default), \"trusted_host\", or \"docker\", W×R physical branch worktrees, and Dream-RSI offline policy replay. Default tool outputs are compact (<400 tokens) with evolve:// resource_links. Follow Diagnose -> Multi-Branch Architectural Search -> Specialist Merge / Dream Replay -> Late-Stage Tune; never overwrite client files or return API keys.")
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
    EvolveMcpServer::new(backend)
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
            Ok(EvolveMcpServer::with_tasks(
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
    tracing::info!(%bind, path = "/mcp", "evolve-mcp Streamable HTTP server listening");
    axum::serve(listener, router(backend, config)).await?;
    Ok(())
}
