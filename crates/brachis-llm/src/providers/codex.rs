//! Codex CLI provider supporting stateless `codex exec --json` and persistent `codex app-server` JSON-RPC 2.0.

#[cfg(unix)]
use crate::providers::process::force_kill_pgid;
use crate::providers::{
    budget::BudgetGuard,
    http::{parse_usage, resolve_model, truncate_error},
    pricing::PricingTable,
    process::{
        check_cli_exit, configure_isolated_command, run_cli_streaming, terminate_process_group,
    },
};
use crate::traits::{LlmProvider, LlmRequest, LlmResponse, LlmUsage};
use async_trait::async_trait;
use brachis_core::storage::CostBasis;
use brachis_core::{BrachisError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, VecDeque},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout},
    sync::Mutex,
};
use tracing::{debug, warn};

/// Sandbox execution policy passed to Codex.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CodexSandboxMode {
    ReadOnly,
    #[default]
    WorkspaceWrite,
}

impl CodexSandboxMode {
    const fn cli_flag(self) -> &'static str {
        match self {
            Self::ReadOnly => "read-only",
            Self::WorkspaceWrite => "workspace-write",
        }
    }
    fn turn_policy(self) -> Value {
        json!({"type": if self == Self::ReadOnly { "readOnly" } else { "workspaceWrite" }, "networkAccess": false})
    }
}

/// Transport mode for [`CodexProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodexMode {
    #[default]
    ExecJson,
    AppServer,
}

/// Configuration for [`CodexProvider`].
#[derive(Debug, Clone)]
pub struct CodexConfig {
    pub binary: String,
    pub mode: CodexMode,
    pub default_model: String,
    pub sandbox: CodexSandboxMode,
    pub reasoning_effort: Option<String>,
    pub worktree_dir: Option<PathBuf>,
    pub timeout_secs: u64,
    pub require_chatgpt_auth: bool,
    pub auto_approve_in_workspace_write: bool,
    pub isolate_mcp_servers: bool,
    pub budget: BudgetGuard,
}

impl Default for CodexConfig {
    fn default() -> Self {
        Self {
            binary: "codex".to_owned(),
            mode: CodexMode::ExecJson,
            default_model: "gpt-5.3-codex".to_owned(),
            sandbox: CodexSandboxMode::ReadOnly,
            reasoning_effort: None,
            worktree_dir: None,
            timeout_secs: 300,
            require_chatgpt_auth: false,
            auto_approve_in_workspace_write: false,
            isolate_mcp_servers: true,
            budget: BudgetGuard::unlimited(),
        }
    }
}

/// Dual-mode Codex CLI backend (`exec --json` and persistent `app-server` JSON-RPC 2.0).
pub struct CodexProvider {
    config: CodexConfig,
    session: Arc<Mutex<Option<AppServerSession>>>,
}

impl CodexProvider {
    /// Creates a new [`CodexProvider`].
    #[must_use]
    pub fn new(config: CodexConfig) -> Self {
        Self {
            config,
            session: Arc::new(Mutex::new(None)),
        }
    }

    /// Validates Codex reasoning effort before emitting CLI config flags or RPC parameters.
    fn validate_codex_reasoning_effort(effort: &str) -> Result<()> {
        if !["none", "minimal", "low", "medium", "high", "xhigh", "max"].contains(&effort) {
            return Err(BrachisError::Config(format!(
                "invalid codex reasoning_effort: {effort:?}"
            )));
        }
        Ok(())
    }

    /// Explicitly terminates any running long-lived `app-server` child process.
    pub async fn shutdown(&self) {
        if let Some(mut sess) = self.session.lock().await.take() {
            sess.close().await;
        }
    }

    async fn run_exec_json(&self, request: &LlmRequest, model: &str) -> Result<LlmResponse> {
        let mut args = [
            "exec",
            "--json",
            "--sandbox",
            self.config.sandbox.cli_flag(),
            "--model",
            model,
        ]
        .map(str::to_owned)
        .to_vec();
        if self.config.isolate_mcp_servers {
            args.push("-c".to_owned());
            args.push("mcp_servers={}".to_owned());
        }
        if let Some(effort) = request
            .reasoning_effort
            .as_deref()
            .or(self.config.reasoning_effort.as_deref())
        {
            CodexProvider::validate_codex_reasoning_effort(effort)?;
            args.push("-c".to_owned());
            args.push(format!("model_reasoning_effort=\"{effort}\""));
        }
        args.push("-".to_owned());
        let prompt = request.flattened_prompt();
        let timeout_dur = Duration::from_secs(
            request
                .timeout_secs
                .unwrap_or(self.config.timeout_secs)
                .max(1),
        );
        let started = Instant::now();
        let mut acc = CodexExecAccumulator::default();
        let (status, stderr) = match run_cli_streaming(
            &self.config.binary,
            &args,
            self.config.worktree_dir.as_deref(),
            Some(prompt.as_bytes()),
            timeout_dur,
            "codex exec",
            |l| acc.push_line(l),
        )
        .await
        {
            Ok(out) => out,
            Err(err) => {
                self.record_failed_exec_usage(model, &acc.usage);
                return Err(err);
            }
        };
        if let Err(err) = check_cli_exit(status, &stderr, "codex exec") {
            self.record_failed_exec_usage(model, &acc.usage);
            return Err(err);
        }
        if let Some(err) = acc.error {
            self.record_failed_exec_usage(model, &acc.usage);
            return Err(BrachisError::Llm(format!("codex exec error: {err}")));
        }
        let Some(text) = acc.final_text() else {
            self.record_failed_exec_usage(model, &acc.usage);
            return Err(BrachisError::Llm(format!(
                "empty output from codex exec (stderr: {})",
                truncate_error(stderr.trim(), 300)
            )));
        };
        let (cost_usd, cost_basis) = estimate_codex_cost(model, &acc.usage);
        Ok(LlmResponse {
            text,
            usage: acc.usage,
            cost_usd,
            model: model.to_owned(),
            finish_reason: Some("stop".to_owned()),
            latency_ms: started.elapsed().as_millis() as u64,
            thought: (!acc.thoughts.is_empty()).then(|| acc.thoughts.join("\n")),
            raw_metadata: BTreeMap::from([(
                "cost_basis".to_owned(),
                Value::String(cost_basis.as_str().to_owned()),
            )]),
        })
    }

    fn record_failed_exec_usage(&self, model: &str, usage: &LlmUsage) {
        if usage.effective_total_tokens() > 0 {
            let (cost_usd, _) = estimate_codex_cost(model, usage);
            self.config
                .budget
                .record_failed_attempt_usage(usage, cost_usd);
        }
    }

    async fn run_app_server(&self, request: &LlmRequest, model: &str) -> Result<LlmResponse> {
        let timeout_dur = Duration::from_secs(
            request
                .timeout_secs
                .unwrap_or(self.config.timeout_secs)
                .max(1),
        );
        let started = Instant::now();
        let mut guard = self.session.lock().await;
        if guard.is_none() {
            let mut sess = AppServerSession::spawn(&self.config).await?;
            if let Err(e) = sess.initialize(&self.config, timeout_dur).await {
                sess.close().await;
                return Err(e);
            }
            *guard = Some(sess);
        }
        let sess = guard
            .as_mut()
            .ok_or_else(|| BrachisError::Internal("app-server session vanished".to_owned()))?;
        match sess
            .run_turn(&self.config, request, model, timeout_dur)
            .await
        {
            Ok((text, usage, thread_id)) => {
                let (cost_usd, cost_basis) = estimate_codex_cost(model, &usage);
                Ok(LlmResponse {
                    text,
                    usage,
                    cost_usd,
                    model: model.to_owned(),
                    finish_reason: Some("stop".to_owned()),
                    latency_ms: started.elapsed().as_millis() as u64,
                    thought: None,
                    raw_metadata: BTreeMap::from([
                        ("thread_id".to_owned(), Value::String(thread_id)),
                        (
                            "cost_basis".to_owned(),
                            Value::String(cost_basis.as_str().to_owned()),
                        ),
                    ]),
                })
            }
            Err(e) => {
                if let Some(mut broken) = guard.take() {
                    broken.close().await;
                }
                Err(e)
            }
        }
    }
}

#[async_trait]
impl LlmProvider for CodexProvider {
    fn provider_name(&self) -> &str {
        match self.config.mode {
            CodexMode::ExecJson => "codex_exec",
            CodexMode::AppServer => "codex_app_server",
        }
    }
    fn default_model(&self) -> &str {
        &self.config.default_model
    }

    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let model = resolve_model(request, &self.config.default_model);
        let reservation = self
            .config
            .budget
            .reserve(request.estimated_input_tokens(), None)?;
        let resp = match self.config.mode {
            CodexMode::ExecJson => self.run_exec_json(request, &model).await?,
            CodexMode::AppServer => self.run_app_server(request, &model).await?,
        };
        reservation.commit(&resp.usage, resp.cost_usd);
        Ok(resp)
    }
}

/// NDJSON accumulator for stateless `codex exec --json` output.
#[derive(Debug, Default)]
pub struct CodexExecAccumulator {
    pub messages: Vec<String>,
    pub thoughts: Vec<String>,
    pub usage: LlmUsage,
    pub error: Option<String>,
    pub plain_lines: Vec<String>,
}

impl CodexExecAccumulator {
    /// Consumes one NDJSON line emitted by `codex exec --json`.
    pub fn push_line(&mut self, raw_line: &str) {
        let line = raw_line.trim();
        if line.is_empty() {
            return;
        }
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            self.plain_lines.push(line.to_owned());
            return;
        };
        match val.get("type").and_then(Value::as_str) {
            Some("item.completed") => {
                if let Some(item) = val.get("item") {
                    match item.get("type").and_then(Value::as_str) {
                        Some("agent_message" | "agentMessage") => {
                            if let Some(t) = item.get("text").and_then(Value::as_str) {
                                self.messages.push(t.to_owned());
                            }
                        }
                        Some("reasoning") => {
                            if let Some(t) = item.get("text").and_then(Value::as_str) {
                                self.thoughts.push(t.to_owned());
                            }
                        }
                        _ => {}
                    }
                }
            }
            Some("turn.completed") => {
                if let Some(u) = val.get("usage") {
                    self.usage = parse_usage(Some(u), false);
                    self.usage.total_tokens = self
                        .usage
                        .input_tokens
                        .saturating_add(self.usage.output_tokens);
                }
            }
            Some("error" | "turn.failed") => {
                let msg = val
                    .get("message")
                    .or_else(|| val.get("error").and_then(|e| e.get("message")))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown codex error");
                self.error = Some(msg.to_owned());
            }
            _ => {}
        }
    }

    /// Returns the last completed agent message, or non-JSON fallback text.
    #[must_use]
    pub fn final_text(&self) -> Option<String> {
        self.messages
            .last()
            .cloned()
            .or_else(|| (!self.plain_lines.is_empty()).then(|| self.plain_lines.join("\n")))
    }
}

struct AppServerSession {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
    pending: VecDeque<Value>,
}

impl Drop for AppServerSession {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(pid) = self.child.id() {
            force_kill_pgid(pid);
        }
    }
}

impl AppServerSession {
    async fn spawn(config: &CodexConfig) -> Result<Self> {
        let mut child = configure_isolated_command(
            &config.binary,
            &["app-server".to_owned()],
            config.worktree_dir.as_deref(),
        )
        .spawn()
        .map_err(|e| {
            BrachisError::Llm(format!(
                "failed to spawn '{} app-server': {e}",
                config.binary
            ))
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| BrachisError::Llm("codex app-server stdin unavailable".to_owned()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| BrachisError::Llm("codex app-server stdout unavailable".to_owned()))?;
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 0,
            pending: VecDeque::new(),
        })
    }

    async fn initialize(&mut self, config: &CodexConfig, timeout: Duration) -> Result<()> {
        let deadline = tokio::time::Instant::now() + timeout;
        let _init_resp = self
            .request(
                "initialize",
                json!({"clientInfo": {"name": "Brachis", "title": "Brachis", "version": env!("CARGO_PKG_VERSION")}}),
                deadline,
            )
            .await?;
        self.send_json(&json!({"jsonrpc": "2.0", "method": "initialized", "params": {}}))
            .await?;
        if config.require_chatgpt_auth {
            let auth = self.request("account/read", json!({}), deadline).await?;
            let acct = auth
                .get("account")
                .and_then(|a| a.get("type"))
                .and_then(Value::as_str);
            if acct != Some("chatgpt") {
                return Err(BrachisError::Llm(format!(
                    "codex app-server requires ChatGPT login (found {acct:?}); run `codex login`"
                )));
            }
        }
        Ok(())
    }

    async fn run_turn(
        &mut self,
        config: &CodexConfig,
        request: &LlmRequest,
        model: &str,
        timeout: Duration,
    ) -> Result<(String, LlmUsage, String)> {
        let deadline = tokio::time::Instant::now() + timeout;
        let mut thread_params = json!({"model": model, "approvalPolicy": "never", "sandbox": config.sandbox.cli_flag()});
        if let Some(dir) = &config.worktree_dir {
            thread_params["cwd"] = json!(dir.display().to_string());
        }
        let thread_res = self
            .request("thread/start", thread_params, deadline)
            .await?;
        let thread_id = thread_res
            .get("thread")
            .and_then(|t| t.get("id"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                BrachisError::Llm(format!(
                    "codex app-server returned no thread.id: {thread_res}"
                ))
            })?
            .to_owned();
        let mut turn_params = json!({"threadId": thread_id, "input": [{"type": "text", "text": request.flattened_prompt()}], "sandboxPolicy": config.sandbox.turn_policy()});
        if let Some(effort) = request
            .reasoning_effort
            .as_deref()
            .or(config.reasoning_effort.as_deref())
        {
            CodexProvider::validate_codex_reasoning_effort(effort)?;
            turn_params["effort"] = json!(effort);
        }
        let _turn_resp = self.request("turn/start", turn_params, deadline).await?;

        let (mut text, mut usage) = (None, LlmUsage::default());
        loop {
            let msg = if let Some(m) = self.pending.pop_front() {
                m
            } else {
                self.read_line_json(deadline).await?
            };
            if msg.get("id").is_some() && msg.get("method").is_some() {
                let decision = if config.sandbox == CodexSandboxMode::WorkspaceWrite
                    && config.auto_approve_in_workspace_write
                {
                    "accept"
                } else {
                    "decline"
                };
                warn!(
                    method = msg
                        .get("method")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or(""),
                    decision, "answering codex app-server request non-interactively"
                );
                self.send_json(&json!({"jsonrpc": "2.0", "id": msg.get("id").cloned().unwrap_or(Value::Null), "result": {"decision": decision}})).await?;
                continue;
            }
            if msg.get("id").is_some() {
                continue;
            }
            let (method, params) = (
                msg.get("method").and_then(Value::as_str).unwrap_or(""),
                msg.get("params").unwrap_or(&Value::Null),
            );
            match method {
                "item/completed" => {
                    if let Some(item) = params.get("item")
                        && item.get("type").and_then(Value::as_str) == Some("agentMessage")
                        && let Some(t) = item.get("text").and_then(Value::as_str)
                    {
                        text = Some(t.to_owned());
                    }
                }
                "turn/completed" => {
                    if let Some(u) = params
                        .get("usage")
                        .or_else(|| params.get("turn").and_then(|t| t.get("usage")))
                    {
                        usage = parse_usage(Some(u), false);
                    }
                    if let Some(st) = params
                        .get("turn")
                        .and_then(|t| t.get("status"))
                        .and_then(Value::as_str)
                        && st != "completed"
                    {
                        if usage.effective_total_tokens() > 0 {
                            let (cost_usd, _) = estimate_codex_cost(model, &usage);
                            config.budget.record_failed_attempt_usage(&usage, cost_usd);
                        }
                        return Err(BrachisError::Llm(format!(
                            "codex app-server turn ended with status={st}"
                        )));
                    }
                    break;
                }
                "error" => {
                    return Err(BrachisError::Llm(format!(
                        "codex app-server error notification: {params}"
                    )));
                }
                _ => debug!(method, "ignoring codex app-server notification"),
            }
        }
        Ok((
            text.filter(|s| !s.trim().is_empty()).ok_or_else(|| {
                BrachisError::Llm("empty response from codex app-server".to_owned())
            })?,
            usage,
            thread_id,
        ))
    }

    async fn request(
        &mut self,
        method: &str,
        params: Value,
        deadline: tokio::time::Instant,
    ) -> Result<Value> {
        self.next_id += 1;
        let req_id = self.next_id;
        self.send_json(
            &json!({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}),
        )
        .await?;
        loop {
            let msg = self.read_line_json(deadline).await?;
            if msg.get("id").and_then(Value::as_u64) != Some(req_id) {
                self.pending.push_back(msg);
                continue;
            }
            if let Some(err) = msg.get("error") {
                return Err(BrachisError::Llm(format!(
                    "codex app-server rejected {method}: {err}"
                )));
            }
            return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    async fn read_line_json(&mut self, deadline: tokio::time::Instant) -> Result<Value> {
        loop {
            let mut line = String::new();
            let n = match tokio::time::timeout_at(deadline, self.stdout.read_line(&mut line)).await
            {
                Ok(Ok(n)) => n,
                Ok(Err(e)) => {
                    return Err(BrachisError::Llm(format!(
                        "codex app-server read error: {e}"
                    )));
                }
                Err(_) => return Err(BrachisError::Timeout(0)),
            };
            if n == 0 {
                return Err(BrachisError::Llm(
                    "codex app-server exited unexpectedly (EOF)".to_owned(),
                ));
            }
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                    return Ok(v);
                }
                debug!(line = %trimmed, "skipping non-JSON codex app-server line");
            }
        }
    }

    async fn send_json(&mut self, payload: &Value) -> Result<()> {
        let mut line = serde_json::to_string(payload)?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| BrachisError::Llm(format!("codex app-server write error: {e}")))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| BrachisError::Llm(format!("codex app-server flush error: {e}")))
    }

    async fn close(&mut self) {
        if let Err(err) = self.stdin.shutdown().await {
            debug!(error = %err, "codex app-server stdin shutdown returned error");
        }
        terminate_process_group(&mut self.child, Duration::from_millis(500)).await;
    }
}

/// Estimates list-price USD cost from `PricingTable::built_in()`, returning `(None, CostBasis::Unknown)`
/// rather than a misleading `$0.00` when token counts are missing or the model is unpriced (`E13`).
fn estimate_codex_cost(model: &str, usage: &LlmUsage) -> (Option<f64>, CostBasis) {
    let total = usage
        .input_tokens
        .saturating_add(usage.output_tokens)
        .saturating_add(usage.cache_read_tokens)
        .saturating_add(usage.cache_write_tokens)
        .saturating_add(usage.thinking_tokens);
    if total == 0 {
        return (None, CostBasis::Unknown);
    }
    match PricingTable::built_in().calculate_cost(model, usage) {
        Some(cost) if cost > 0.0 => (Some(cost), CostBasis::Estimated),
        _ => (None, CostBasis::Unknown),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_codex_exec_ndjson_events() {
        let mut acc = CodexExecAccumulator::default();
        acc.push_line(r#"{"type":"item.completed","item":{"type":"reasoning","text":"think"}}"#);
        acc.push_line(
            r#"{"type":"item.completed","item":{"type":"agent_message","text":"fn ok() {}"}}"#,
        );
        acc.push_line(r#"{"type":"turn.completed","usage":{"input_tokens":50,"cached_input_tokens":10,"output_tokens":15}}"#);
        assert_eq!(acc.final_text().as_deref(), Some("fn ok() {}"));
        assert_eq!(acc.thoughts, vec!["think"]);
        assert_eq!(
            (
                acc.usage.input_tokens,
                acc.usage.cache_read_tokens,
                acc.usage.output_tokens
            ),
            (50, 10, 15)
        );
    }

    #[test]
    fn codex_cost_distinguishes_estimated_from_unknown() {
        let empty = LlmUsage::default();
        assert_eq!(
            estimate_codex_cost("gpt-5.3-codex", &empty),
            (None, CostBasis::Unknown)
        );
        let used = LlmUsage::new(1_000, 500, 0);
        let (est, basis) = estimate_codex_cost("gpt-5.3-codex", &used);
        assert!(est.is_some_and(|c| c > 0.0));
        assert_eq!(basis, CostBasis::Estimated);
        assert_eq!(
            estimate_codex_cost("unlisted-custom-model", &used),
            (None, CostBasis::Unknown)
        );
    }

    #[test]
    fn codex_reasoning_effort_rejects_invalid_values() {
        for valid in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
            assert!(
                CodexProvider::validate_codex_reasoning_effort(valid).is_ok(),
                "expected valid effort {valid}"
            );
        }
        for invalid in ["turbo", "high\";evil=\"1", ""] {
            let err = CodexProvider::validate_codex_reasoning_effort(invalid)
                .expect_err("expected invalid effort rejection");
            assert!(
                matches!(err, BrachisError::Config(msg) if msg.contains("invalid codex reasoning_effort"))
            );
        }
    }
}
