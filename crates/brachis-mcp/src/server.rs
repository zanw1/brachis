//! Thin `BrachisMcpServer` adapter implementing `rmcp::ServerHandler` with `#[tool_router]`,
//! `#[prompt_router]`, read-only `Resources`, and SEP-2663 `TaskManager`.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use brachis_api::commands::{
    CommandSpecRegistry, DiagnoseCommand, EvaluateCommand, EvolveCommand, ExecCommand,
    SynthesizeCommand, WorkspaceCommand,
};
use brachis_api::types::{EvalPollParams, EvaluateOutput, EvaluateQueuedOutput};
use brachis_api::{ApiError, BrachisService, check_binary_staleness};
use rmcp::handler::server::ServerHandler;
use rmcp::handler::server::router::prompt::PromptRouter;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::*;
use rmcp::service::{RequestContext, RoleServer};
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use rmcp::{ErrorData as McpError, ServiceExt, prompt, prompt_router, tool, tool_router};
use serde_json::Value;

use crate::tasks::EvalTaskCoordinator;
use crate::{prompts, resources};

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

fn api_err_to_mcp(err: ApiError) -> McpError {
    match err {
        ApiError::InvalidInput(msg) => McpError::invalid_params(msg, None),
        ApiError::InvalidInputWithHint { message, hint } => {
            McpError::invalid_params(message, serde_json::to_value(hint).ok())
        }
        ApiError::NotFound(msg) => McpError::resource_not_found(msg, None),
        ApiError::Core(e) => McpError::internal_error(e.to_string(), None),
        ApiError::Internal(msg) => McpError::internal_error(msg, None),
    }
}

fn api_err_result(err: ApiError) -> CallToolResult {
    CallToolResult::structured_error(err.to_structured_json())
}

fn ok_json(value: Value) -> CallToolResult {
    let mut res = CallToolResult::structured(value.clone());
    res.content = vec![ContentBlock::text(value.to_string())];
    res
}

fn result_from_api(res: Result<Value, ApiError>) -> Result<CallToolResult, McpError> {
    match res {
        Ok(value) => Ok(ok_json(value)),
        Err(err) => Ok(api_err_result(err)),
    }
}

/// Converts the Single-Source-of-Truth [`CommandSpecRegistry`] into MCP [`Tool`] definitions.
#[must_use]
pub fn list_tools() -> Vec<Tool> {
    CommandSpecRegistry::build()
        .all()
        .iter()
        .map(|spec| {
            Tool::new(
                spec.name,
                spec.description,
                Arc::new(spec.input_schema.clone()),
            )
            .with_annotations(
                ToolAnnotations::with_title(spec.title)
                    .read_only(spec.read_only)
                    .destructive(spec.destructive)
                    .idempotent(spec.idempotent)
                    .open_world(false),
            )
        })
        .collect()
}

/// Thin MCP protocol adapter wrapping [`BrachisService`] and [`EvalTaskCoordinator`].
#[derive(Clone)]
pub struct BrachisMcpServer {
    service: BrachisService,
    tasks: EvalTaskCoordinator,
    tool_router: ToolRouter<Self>,
    prompt_router: PromptRouter<Self>,
}

impl BrachisMcpServer {
    /// Creates an MCP server backed by `service` with a fresh [`EvalTaskCoordinator`].
    #[must_use]
    pub fn new(service: BrachisService) -> Self {
        Self::with_tasks(service, EvalTaskCoordinator::new())
    }

    /// Creates an MCP server sharing an existing [`EvalTaskCoordinator`].
    #[must_use]
    pub fn with_tasks(service: BrachisService, tasks: EvalTaskCoordinator) -> Self {
        brachis_api::record_startup_fingerprint();
        Self {
            service,
            tasks,
            tool_router: Self::tool_router(),
            prompt_router: Self::prompt_router(),
        }
    }

    /// Returns a reference to the underlying [`BrachisService`].
    #[must_use]
    pub fn service(&self) -> &BrachisService {
        &self.service
    }
}

#[tool_router]
impl BrachisMcpServer {
    /// Workspace lifecycle, status, archive search, snapshot/rollback, and export.
    #[tool(
        name = "brachis_workspace",
        description = "Workspace lifecycle: capabilities, init, status, list_runs, search_archive, snapshot, rollback, export_champion."
    )]
    async fn brachis_workspace(
        &self,
        Parameters(cmd): Parameters<WorkspaceCommand>,
    ) -> Result<CallToolResult, McpError> {
        result_from_api(self.service.execute_workspace(cmd).await)
    }

    /// Evolution loop ticketing, freezing, external commit, branching, replay, and supernet ops.
    #[tool(
        name = "brachis_evolve",
        description = "Evolution loop: ask_ticket, submit_ticket, submit_observations, freeze_proposal, commit_external, checkout_branch, dream_replay, consolidate_dream, promote_policy, supernet_op, record_insight, record_usage, release_ticket, handoff_brief."
    )]
    async fn brachis_evolve(
        &self,
        Parameters(cmd): Parameters<EvolveCommand>,
    ) -> Result<CallToolResult, McpError> {
        result_from_api(self.service.execute_evolve(cmd, None).await)
    }

    /// Tiered evaluation, probing, precheck, profiling, measurement review, and async polling.
    #[tool(
        name = "brachis_evaluate",
        description = "Evaluation & profiling: t1_contract, t2_racing, t3_full_bench, probe_env, precheck, profile_task, review_measurement (supports async_mode, poll_job, robust_audit)."
    )]
    async fn brachis_evaluate(
        &self,
        Parameters(cmd): Parameters<EvaluateCommand>,
    ) -> Result<CallToolResult, McpError> {
        if let Some(ref job_id) = cmd.poll_job {
            let cancel = cmd
                .params
                .get("cancel")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let polled = match self.tasks.poll_or_cancel_async(job_id, cancel).await {
                Ok(out) => serde_json::to_value(out).map_err(|e| ApiError::Internal(e.to_string())),
                Err(_) => self
                    .service
                    .backend()
                    .poll_persisted_job(EvalPollParams {
                        job_id: job_id.clone(),
                        cancel,
                    })
                    .await
                    .and_then(|out| {
                        serde_json::to_value(out).map_err(|e| ApiError::Internal(e.to_string()))
                    }),
            };
            return result_from_api(polled);
        }
        result_from_api(self.service.execute_evaluate(cmd, None).await)
    }

    /// Synthesis, equality saturation, CEGIS verification, portfolio dispatch, and TPE tuning.
    #[tool(
        name = "brachis_synthesize",
        description = "Synthesis & tuning: sketch_expand, eqsat_fuse, cegis_verify, portfolio_dispatch, extract_primitives, tpe_suggest."
    )]
    async fn brachis_synthesize(
        &self,
        Parameters(cmd): Parameters<SynthesizeCommand>,
    ) -> Result<CallToolResult, McpError> {
        result_from_api(self.service.execute_synthesize(cmd).await)
    }

    /// Read-only diagnostics, counterfactual TCI, gate margins, lineage diff, receipts, and replay.
    #[tool(
        name = "brachis_diagnose",
        description = "Read-only diagnostics: counterfactual_tci, gate_margins, lineage_diff, recovery_state, receipt, events_since, replay."
    )]
    async fn brachis_diagnose(
        &self,
        Parameters(cmd): Parameters<DiagnoseCommand>,
    ) -> Result<CallToolResult, McpError> {
        result_from_api(self.service.execute_diagnose(cmd).await)
    }

    /// Bounded Code Mode script runner (default Rhai) composing service calls.
    #[tool(
        name = "brachis_exec",
        description = "Bounded Code Mode runner (python/monty sandbox or rhai) composing workspace/evolve/evaluate/synthesize/diagnose and read_resource calls."
    )]
    async fn brachis_exec(
        &self,
        Parameters(cmd): Parameters<ExecCommand>,
    ) -> Result<CallToolResult, McpError> {
        result_from_api(self.service.execute_exec(cmd).await)
    }
}

#[prompt_router]
impl BrachisMcpServer {
    #[prompt(
        name = "/evolve_kernel",
        description = "Drive the 6-tool evolutionary kernel loop."
    )]
    async fn evolve_kernel(&self) -> Result<GetPromptResult, McpError> {
        prompts::get_prompt(&GetPromptRequestParams::new("/evolve_kernel"))
    }

    #[prompt(
        name = "/diagnose_rejection",
        description = "Root-cause a rejected or regressed candidate via counterfactual TCI and gate margins."
    )]
    async fn diagnose_rejection(&self) -> Result<GetPromptResult, McpError> {
        prompts::get_prompt(&GetPromptRequestParams::new("/diagnose_rejection"))
    }

    #[prompt(
        name = "/audit_champion",
        description = "Audit champion robustness, replay integrity, and export readiness."
    )]
    async fn audit_champion(&self) -> Result<GetPromptResult, McpError> {
        prompts::get_prompt(&GetPromptRequestParams::new("/audit_champion"))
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
        let mut instructions = format!(
            "Brachis 6-tool MCP adapter ({}): brachis_workspace, brachis_evolve, brachis_evaluate, brachis_synthesize, brachis_diagnose, brachis_exec; 16 read-only brachis:// resource templates (incl. brachis://tools/schemas & brachis://tools/{{tool}}/{{action}}/schema); 3 prompts (/evolve_kernel, /diagnose_rejection, /audit_champion). Use brachis_exec (python/monty sandbox or bounded rhai) to compose multi-step queries without bloating context; read_resource auto-parses JSON in monty. Never pass secrets or API keys.",
            brachis_core::eval::manifest::engine_build_id(),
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
        let _registered = self.tool_router.list_all();
        Ok(ListToolsResult {
            tools: list_tools(),
            ..Default::default()
        })
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        list_tools().into_iter().find(|t| t.name == name)
    }

    async fn call_tool(
        &self,
        req: CallToolRequestParams,
        ctx: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let raw_args = req
            .arguments
            .clone()
            .map_or_else(|| Value::Object(serde_json::Map::new()), Value::Object);
        let canonical = match self.service.registry().resolve_name(req.name.as_ref()) {
            Ok(name) => name,
            Err(err) => return Ok(CallToolResponse::Complete(api_err_result(err))),
        };
        // Async evaluation routes through SEP-2663 TaskManager or fallback polling job.
        if canonical == "brachis_evaluate"
            && raw_args.get("async_mode") == Some(&Value::Bool(true))
            && raw_args.get("poll_job").is_none_or(Value::is_null)
            && raw_args.get("dry_run") != Some(&Value::Bool(true))
        {
            let run_id = raw_args
                .get("run_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let svc = self.service.clone();
            let args_for_task = raw_args.clone();
            let label = format!("async brachis_evaluate in {run_id}");
            let client_tasks = ctx
                .client_capabilities()
                .is_some_and(|c| c.supports_tasks());
            if client_tasks {
                let created = self.tasks.spawn_eval_mcp_task(
                    label,
                    move |flag| async move {
                        let value = svc
                            .execute_by_name_cancellable(
                                "brachis_evaluate",
                                args_for_task,
                                Some(flag),
                            )
                            .await
                            .map_err(|e| e.to_string())?;
                        serde_json::from_value::<EvaluateOutput>(value).map_err(|e| e.to_string())
                    },
                    |res| match res {
                        Ok(out) => serde_json::to_value(out)
                            .map(ok_json)
                            .map_err(|e| e.to_string()),
                        Err(msg) => Ok(api_err_result(ApiError::Internal(msg.clone()))),
                    },
                );
                self.service
                    .backend()
                    .register_async_job(&run_id, &created.task.task_id)
                    .await;
                return Ok(CallToolResponse::Task(created));
            }
            let job_id = self
                .tasks
                .spawn_fallback_job_cancellable(label, move |flag| async move {
                    let value = svc
                        .execute_by_name_cancellable("brachis_evaluate", args_for_task, Some(flag))
                        .await
                        .map_err(|e| e.to_string())?;
                    serde_json::from_value::<EvaluateOutput>(value).map_err(|e| e.to_string())
                });
            self.service
                .backend()
                .register_async_job(&run_id, &job_id)
                .await;
            let queued = EvaluateQueuedOutput {
                run_id,
                job_id,
                status: "working".to_owned(),
                poll_tool: "brachis_evaluate".to_owned(),
            };
            let val = serde_json::to_value(queued)
                .map_err(|e| McpError::internal_error(e.to_string(), None))?;
            return Ok(CallToolResponse::Complete(ok_json(val)));
        }
        // Tolerant route for `poll_job` on `brachis_evaluate` checks in-memory task coordinator first.
        if canonical == "brachis_evaluate"
            && let Some(job_id) = raw_args.get("poll_job").and_then(Value::as_str)
        {
            let cancel = raw_args
                .get("cancel")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let polled = match self.tasks.poll_or_cancel_async(job_id, cancel).await {
                Ok(out) => serde_json::to_value(out).map_err(|e| ApiError::Internal(e.to_string())),
                Err(_) => self
                    .service
                    .backend()
                    .poll_persisted_job(EvalPollParams {
                        job_id: job_id.to_owned(),
                        cancel,
                    })
                    .await
                    .and_then(|out| {
                        serde_json::to_value(out).map_err(|e| ApiError::Internal(e.to_string()))
                    }),
            };
            return Ok(CallToolResponse::Complete(result_from_api(polled)?));
        }

        let res = self.service.execute_by_name(canonical, raw_args).await;
        Ok(CallToolResponse::Complete(result_from_api(res)?))
    }

    async fn list_resources(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        Ok(ListResourcesResult {
            resources: resources::summary_resources(&self.service.list_run_ids().await),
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
            .service
            .read_resource(&req.uri)
            .await
            .map_err(api_err_to_mcp)?;
        Ok(ReadResourceResponse::Complete(
            resources::text_resource_result(req.uri, &mime, text),
        ))
    }

    async fn list_prompts(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListPromptsResult, McpError> {
        let _registered = self.prompt_router.list_all();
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
pub async fn run_stdio(service: BrachisService) -> anyhow::Result<()> {
    crate::init_stderr_tracing("info");
    BrachisMcpServer::new(service)
        .serve(rmcp::transport::io::stdio_pipes())
        .await?
        .waiting()
        .await?;
    Ok(())
}

/// Builds a composable `axum::Router` mounting `StreamableHttpService` at `/mcp`.
pub fn router(service: BrachisService, config: HttpConfig) -> Router {
    let tasks = EvalTaskCoordinator::new();
    let http_cfg = StreamableHttpServerConfig::default()
        .with_legacy_session_mode(config.legacy_session_mode)
        .with_json_response(config.json_response)
        .with_allowed_hosts(config.allowed_hosts)
        .with_allowed_origins(config.allowed_origins)
        .enforce_origin_validation();
    let http_service = StreamableHttpService::new(
        move || Ok(BrachisMcpServer::with_tasks(service.clone(), tasks.clone())),
        Arc::new(LocalSessionManager::default()),
        http_cfg,
    );
    Router::new().nest_service("/mcp", http_service)
}

/// Serves the Streamable HTTP MCP endpoint (`/mcp`) standalone on `bind`.
pub async fn run_http(
    service: BrachisService,
    bind: SocketAddr,
    config: HttpConfig,
) -> anyhow::Result<()> {
    crate::init_stderr_tracing("info");
    let listener = tokio::net::TcpListener::bind(bind).await?;
    tracing::info!(%bind, path = "/mcp", "brachis-mcp Streamable HTTP server listening");
    axum::serve(listener, router(service, config)).await?;
    Ok(())
}
