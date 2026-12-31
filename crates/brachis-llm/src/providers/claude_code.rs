//! Headless Claude Code CLI provider streaming NDJSON events inside an isolated worktree.

use crate::providers::{
    budget::BudgetGuard,
    http::{apply_sse_or_json_usage, resolve_model, truncate_error},
    process::{check_cli_exit, run_cli_streaming},
};
use crate::traits::{LlmProvider, LlmRequest, LlmResponse, LlmUsage, backoff_delay};
use async_trait::async_trait;
use brachis_core::storage::CostBasis;
use brachis_core::{BrachisError, Result};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    path::PathBuf,
    time::{Duration, Instant},
};
use tracing::warn;

/// Configuration for [`ClaudeCodeProvider`].
#[derive(Debug, Clone)]
pub struct ClaudeCodeConfig {
    pub binary: String,
    pub default_model: String,
    pub allowed_tools: Vec<String>,
    pub max_turns: Option<u32>,
    pub max_budget_usd: f64,
    pub worktree_dir: Option<PathBuf>,
    pub timeout_secs: u64,
    pub retries: u32,
    pub retry_delay_ms: u64,
    pub budget: BudgetGuard,
}

impl Default for ClaudeCodeConfig {
    fn default() -> Self {
        Self {
            binary: "claude".to_owned(),
            default_model: "sonnet".to_owned(),
            allowed_tools: Vec::new(),
            max_turns: Some(1),
            max_budget_usd: 1.0,
            worktree_dir: None,
            timeout_secs: 300,
            retries: 2,
            retry_delay_ms: 1000,
            budget: BudgetGuard::unlimited(),
        }
    }
}

/// Runs `claude -p --output-format stream-json --verbose` and parses NDJSON events incrementally.
pub struct ClaudeCodeProvider {
    config: ClaudeCodeConfig,
}

impl ClaudeCodeProvider {
    /// Creates a new [`ClaudeCodeProvider`].
    #[must_use]
    pub fn new(config: ClaudeCodeConfig) -> Self {
        Self { config }
    }

    /// Builds CLI arguments; prompt is fed via stdin to avoid OS `MAX_ARG_STRLEN` limits.
    #[must_use]
    pub fn build_args(&self, request: &LlmRequest, model: &str) -> Vec<String> {
        let mut args = [
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--model",
            model,
        ]
        .map(str::to_owned)
        .to_vec();
        if let Some(sys) = &request.system_message
            && !sys.trim().is_empty()
        {
            args.extend(["--system-prompt".to_owned(), sys.clone()]);
        }
        if !self.config.allowed_tools.is_empty() {
            args.extend([
                "--allowedTools".to_owned(),
                self.config.allowed_tools.join(","),
            ]);
        }
        if let Some(turns) = self.config.max_turns {
            args.extend(["--max-turns".to_owned(), turns.to_string()]);
        }
        args.extend([
            "--max-budget-usd".to_owned(),
            format!(
                "{:.4}",
                request.max_budget_usd.unwrap_or(self.config.max_budget_usd)
            ),
        ]);
        args
    }

    fn record_failed_parser_usage(&self, parser: &ClaudeNdjsonAccumulator) {
        if parser.usage.effective_total_tokens() > 0 || parser.saw_cost {
            self.config.budget.record_failed_attempt_usage(
                &parser.usage,
                parser.saw_cost.then_some(parser.total_cost_usd),
            );
        }
    }

    async fn run_once(&self, request: &LlmRequest, model: &str) -> Result<LlmResponse> {
        let args = self.build_args(request, model);
        let prompt = request
            .messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let timeout_dur = Duration::from_secs(
            request
                .timeout_secs
                .unwrap_or(self.config.timeout_secs)
                .max(1),
        );
        let started = Instant::now();
        let mut parser = ClaudeNdjsonAccumulator::default();
        let (status, stderr) = match run_cli_streaming(
            &self.config.binary,
            &args,
            self.config.worktree_dir.as_deref(),
            Some(prompt.as_bytes()),
            timeout_dur,
            "claude",
            |l| parser.push_line(l),
        )
        .await
        {
            Ok(out) => out,
            Err(err) => {
                self.record_failed_parser_usage(&parser);
                return Err(err);
            }
        };
        if let Err(err) = check_cli_exit(status, &stderr, "claude CLI") {
            self.record_failed_parser_usage(&parser);
            return Err(err);
        }
        if parser.is_error {
            self.record_failed_parser_usage(&parser);
            return Err(BrachisError::Llm(format!(
                "claude CLI reported error: {}",
                parser.result_text.unwrap_or_default()
            )));
        }
        let Some(text) = parser.final_text() else {
            self.record_failed_parser_usage(&parser);
            return Err(BrachisError::Llm(format!(
                "empty output from claude CLI (stderr: {})",
                truncate_error(stderr.trim(), 300)
            )));
        };
        let mut raw_metadata = BTreeMap::new();
        if let Some(sid) = parser.session_id {
            raw_metadata.insert("session_id".to_owned(), Value::String(sid));
        }
        if let Some(turns) = parser.num_turns {
            raw_metadata.insert("num_turns".to_owned(), Value::from(turns));
        }
        if parser.saw_cost {
            raw_metadata.insert(
                "cost_basis".to_owned(),
                Value::String(CostBasis::Actual.as_str().to_owned()),
            );
        }
        Ok(LlmResponse {
            text,
            usage: parser.usage,
            cost_usd: parser.saw_cost.then_some(parser.total_cost_usd),
            model: model.to_owned(),
            finish_reason: parser.stop_reason.or_else(|| Some("stop".to_owned())),
            latency_ms: started.elapsed().as_millis() as u64,
            thought: (!parser.thoughts.is_empty()).then(|| parser.thoughts.join("\n")),
            raw_metadata,
        })
    }
}

#[async_trait]
impl LlmProvider for ClaudeCodeProvider {
    fn provider_name(&self) -> &str {
        "claude_code"
    }
    fn default_model(&self) -> &str {
        &self.config.default_model
    }

    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let model = resolve_model(request, &self.config.default_model);
        let reservation = self.config.budget.reserve(
            request.estimated_input_tokens(),
            Some(request.max_budget_usd.unwrap_or(self.config.max_budget_usd)),
        )?;
        for attempt in 0..=self.config.retries {
            match self.run_once(request, &model).await {
                Ok(resp) => {
                    reservation.commit(&resp.usage, resp.cost_usd);
                    return Ok(resp);
                }
                Err(err)
                    if attempt == self.config.retries
                        || matches!(err, BrachisError::Timeout(_))
                        || self.config.budget.is_exhausted() =>
                {
                    return Err(err);
                }
                Err(err) => {
                    let delay = backoff_delay(self.config.retry_delay_ms, attempt, 15_000);
                    warn!(attempt = attempt + 1, error = %err, "retrying claude CLI call");
                    tokio::time::sleep(delay).await;
                }
            }
        }
        Err(BrachisError::Llm("claude CLI retries exhausted".to_owned()))
    }
}

/// Incremental NDJSON parser for Claude Code `--output-format stream-json --verbose` output.
#[derive(Debug, Default)]
pub struct ClaudeNdjsonAccumulator {
    pub assistant_chunks: Vec<String>,
    pub thoughts: Vec<String>,
    pub result_text: Option<String>,
    pub usage: LlmUsage,
    pub total_cost_usd: f64,
    /// `true` when the stream explicitly emitted a valid finite non-negative `total_cost_usd` (including `0.0`).
    pub saw_cost: bool,
    pub session_id: Option<String>,
    pub num_turns: Option<u64>,
    pub stop_reason: Option<String>,
    pub is_error: bool,
    pub non_json_lines: Vec<String>,
}

impl ClaudeNdjsonAccumulator {
    /// Parses one NDJSON line and updates accumulated text, usage, and cost fields.
    pub fn push_line(&mut self, raw_line: &str) {
        let line = raw_line.trim();
        if line.is_empty() {
            return;
        }
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            self.non_json_lines.push(line.to_owned());
            return;
        };
        if let Some(sid) = val.get("session_id").and_then(Value::as_str) {
            self.session_id = Some(sid.to_owned());
        }
        match val.get("type").and_then(Value::as_str) {
            Some("assistant") => {
                if let Some(msg) = val.get("message") {
                    for b in msg
                        .get("content")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        match b.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(Value::as_str) {
                                    self.assistant_chunks.push(t.to_owned());
                                }
                            }
                            Some("thinking") => {
                                if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                                    self.thoughts.push(t.to_owned());
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(u) = msg.get("usage") {
                        apply_sse_or_json_usage(&mut self.usage, u);
                    }
                    if let Some(sr) = msg.get("stop_reason").and_then(Value::as_str) {
                        self.stop_reason = Some(sr.to_owned());
                    }
                }
            }
            Some("result") => {
                self.is_error = val
                    .get("is_error")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if let Some(res) = val.get("result").and_then(Value::as_str) {
                    self.result_text = Some(res.to_owned());
                }
                if let Some(cost) = val.get("total_cost_usd").and_then(Value::as_f64)
                    && cost.is_finite()
                    && cost >= 0.0
                {
                    self.total_cost_usd = cost;
                    self.saw_cost = true;
                }
                if let Some(turns) = val.get("num_turns").and_then(Value::as_u64) {
                    self.num_turns = Some(turns);
                }
                if let Some(u) = val.get("usage") {
                    let mut final_u = LlmUsage::default();
                    apply_sse_or_json_usage(&mut final_u, u);
                    if final_u.effective_total_tokens() >= self.usage.effective_total_tokens() {
                        self.usage = final_u;
                    }
                }
                if let Some(sr) = val.get("stop_reason").and_then(Value::as_str) {
                    self.stop_reason = Some(sr.to_owned());
                }
            }
            _ => {}
        }
    }

    /// Returns the preferred assistant text output, falling back to plain lines if needed.
    #[must_use]
    pub fn final_text(&self) -> Option<String> {
        if let Some(res) = &self.result_text
            && !res.trim().is_empty()
        {
            return Some(res.clone());
        }
        let joined = self.assistant_chunks.join("");
        if !joined.trim().is_empty() {
            return Some(joined);
        }
        (!self.non_json_lines.is_empty()).then(|| self.non_json_lines.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_stream_json_events_with_cost_and_usage() {
        let mut acc = ClaudeNdjsonAccumulator::default();
        acc.push_line(r#"{"type":"system","subtype":"init","session_id":"sess-42"}"#);
        acc.push_line(r#"{"type":"assistant","message":{"content":[{"type":"thinking","thinking":"plan"},{"type":"text","text":"def solve(): return 1"}],"usage":{"input_tokens":10,"output_tokens":5}}}"#);
        acc.push_line(r#"{"type":"result","subtype":"success","is_error":false,"result":"def solve(): return 1","total_cost_usd":0.0123,"num_turns":1,"usage":{"input_tokens":12,"output_tokens":6,"cache_read_input_tokens":4}}"#);
        assert!(!acc.is_error);
        assert_eq!(acc.session_id.as_deref(), Some("sess-42"));
        assert_eq!(acc.final_text().as_deref(), Some("def solve(): return 1"));
        assert!((acc.total_cost_usd - 0.0123).abs() < 1e-9);
        assert_eq!(
            (acc.usage.input_tokens, acc.usage.cache_read_tokens),
            (12, 4)
        );
        assert_eq!(acc.thoughts, vec!["plan"]);
        assert!(acc.saw_cost);
    }

    #[test]
    fn preserves_explicit_zero_cost_as_some_zero_not_none() {
        let mut zero_acc = ClaudeNdjsonAccumulator::default();
        zero_acc.push_line(
            r#"{"type":"result","subtype":"success","is_error":false,"result":"ok","total_cost_usd":0.0,"usage":{"input_tokens":5,"output_tokens":3}}"#,
        );
        assert!(zero_acc.saw_cost);
        assert_eq!(
            zero_acc.saw_cost.then_some(zero_acc.total_cost_usd),
            Some(0.0)
        );

        let mut missing_acc = ClaudeNdjsonAccumulator::default();
        missing_acc.push_line(
            r#"{"type":"result","subtype":"success","is_error":false,"result":"ok","usage":{"input_tokens":5,"output_tokens":3}}"#,
        );
        assert!(!missing_acc.saw_cost);
        assert_eq!(
            missing_acc.saw_cost.then_some(missing_acc.total_cost_usd),
            None
        );
    }
}
