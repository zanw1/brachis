//! Shared HTTP client, JSON retry with `Retry-After`, usage parsing, and response finalization.

use std::{collections::BTreeMap, time::Duration};
use evolve_core::{EvolveError, Result};
use reqwest::{Client, header::{HeaderMap, RETRY_AFTER}};
use serde_json::{Value, json};
use tracing::warn;
use crate::providers::{budget::BudgetReservation, pricing::PricingTable};
use crate::traits::{LlmRequest, LlmResponse, LlmRole, LlmUsage, backoff_delay, is_retryable_status};

/// Builds a pooled `reqwest::Client` configured with `timeout_secs` (minimum 1s).
pub fn build_http_client(timeout_secs: u64) -> Result<Client> {
    Client::builder().timeout(Duration::from_secs(timeout_secs.max(1))).build()
        .map_err(|e| EvolveError::Llm(format!("failed to build HTTP client: {e}")))
}

/// Sends a JSON POST with exponential backoff retry and `Retry-After` handling.
pub async fn post_json_with_retry(
    client: &Client, url: &str, headers: &[(String, String)], body: &Value,
    retries: u32, retry_delay_ms: u64, provider_label: &str,
) -> Result<Value> {
    post_json_with_retry_timeout(client, url, headers, body, None, retries, retry_delay_ms, provider_label).await
}

/// Same as [`post_json_with_retry`] with an optional per-request timeout override in seconds.
#[allow(clippy::too_many_arguments)]
pub async fn post_json_with_retry_timeout(
    client: &Client, url: &str, headers: &[(String, String)], body: &Value,
    timeout_secs: Option<u64>, retries: u32, retry_delay_ms: u64, provider_label: &str,
) -> Result<Value> {
    for attempt in 0..=retries {
        let mut req = client.post(url).json(body);
        if let Some(secs) = timeout_secs { req = req.timeout(Duration::from_secs(secs.max(1))); }
        for (name, val) in headers { req = req.header(name.as_str(), val.as_str()); }
        let (err, retry_after) = match req.send().await {
            Ok(resp) => {
                let (status, ra) = (resp.status(), parse_retry_after(resp.headers()));
                let raw = resp.text().await.map_err(|e| EvolveError::Llm(format!("{provider_label} failed reading body: {e}")))?;
                if status.is_success() {
                    return serde_json::from_str(&raw).map_err(|e| EvolveError::Llm(format!("{provider_label} returned invalid JSON: {e}: {}", truncate_error(&raw, 300))));
                }
                (EvolveError::Llm(format!("{provider_label} HTTP {}: {}", status.as_u16(), truncate_error(&raw, 600))), ra)
            }
            Err(e) => (EvolveError::Llm(format!("{provider_label} HTTP request failed: {e}")), None),
        };
        if !is_retryable_error(&err) || attempt == retries { return Err(err); }
        let delay = retry_after.unwrap_or_else(|| backoff_delay(retry_delay_ms, attempt, 30_000));
        warn!(provider = provider_label, attempt = attempt + 1, delay_ms = delay.as_millis() as u64, error = %err, "retrying LLM HTTP request");
        tokio::time::sleep(delay).await;
    }
    Err(EvolveError::Llm(format!("{provider_label} retries exhausted")))
}

/// Computes USD cost via `pricing`, commits `budget_res`, and returns an [`LlmResponse`].
#[allow(clippy::too_many_arguments)]
pub fn finalize_response(
    model: String, text: String, thought: Option<String>, finish_reason: Option<String>,
    usage: LlmUsage, latency_ms: u64, pricing: &PricingTable,
    budget_res: BudgetReservation, raw_metadata: BTreeMap<String, Value>,
) -> LlmResponse {
    let cost_usd = pricing.calculate_cost(&model, &usage);
    budget_res.commit(&usage, cost_usd);
    LlmResponse { text, usage, cost_usd, model, finish_reason, latency_ms, thought, raw_metadata }
}

/// Merges token counts from OpenAI Chat/Responses, Anthropic, or Codex usage JSON into `dst`.
pub fn apply_sse_or_json_usage(dst: &mut LlmUsage, u: &Value) {
    let num = |ks: &[&str]| ks.iter().find_map(|k| u.get(*k).and_then(Value::as_u64));
    let sub = |p: &str, c: &str| u.get(p).and_then(|d| d.get(c)).and_then(Value::as_u64);
    if let Some(v) = num(&["input_tokens", "prompt_tokens", "inputTokens"]) { dst.input_tokens = v; }
    if let Some(v) = num(&["output_tokens", "completion_tokens", "outputTokens"]) { dst.output_tokens = v; }
    if let Some(v) = sub("completion_tokens_details", "reasoning_tokens")
        .or_else(|| sub("output_tokens_details", "reasoning_tokens"))
        .or_else(|| sub("output_tokens_details", "thinking_tokens")) { dst.thinking_tokens = v; }
    if let Some(v) = num(&["cache_read_input_tokens", "cached_input_tokens"])
        .or_else(|| sub("prompt_tokens_details", "cached_tokens"))
        .or_else(|| sub("input_tokens_details", "cached_tokens")) { dst.cache_read_tokens = v; }
    if let Some(v) = num(&["cache_creation_input_tokens"]) { dst.cache_write_tokens = v; }
    dst.total_tokens = num(&["total_tokens"]).unwrap_or_else(|| {
        dst.input_tokens.saturating_add(dst.output_tokens)
            .saturating_add(dst.cache_read_tokens).saturating_add(dst.cache_write_tokens)
    });
}

pub(crate) fn parse_usage(usage_val: Option<&Value>, clamp_thinking: bool) -> LlmUsage {
    let mut u = LlmUsage::default();
    if let Some(v) = usage_val {
        apply_sse_or_json_usage(&mut u, v);
        if clamp_thinking { u.thinking_tokens = u.thinking_tokens.min(u.output_tokens); }
    }
    u
}

pub(crate) fn resolve_model(req: &LlmRequest, fallback: &str) -> String {
    if req.model.trim().is_empty() || req.model == "default" { fallback.to_owned() } else { req.model.clone() }
}

pub(crate) fn role_str(role: LlmRole) -> &'static str {
    match role { LlmRole::System => "system", LlmRole::User => "user", LlmRole::Assistant => "assistant" }
}

pub(crate) fn chat_messages_json(req: &LlmRequest, trim_sys: bool) -> Vec<Value> {
    let mut out = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = &req.system_message && !(if trim_sys { sys.trim() } else { sys.as_str() }).is_empty() {
        out.push(json!({"role": "system", "content": sys}));
    }
    out.extend(req.messages.iter().map(|m| json!({"role": role_str(m.role), "content": m.content})));
    out
}

pub(crate) fn is_retryable_error(err: &EvolveError) -> bool {
    let msg = err.to_string();
    if let Some(rest) = msg.split("HTTP ").nth(1)
        && let Some(code_str) = rest.split(':').next()
        && let Ok(code) = code_str.trim().parse::<u16>() { return is_retryable_status(code); }
    msg.contains("HTTP request failed") || msg.contains("timed out")
}

pub(crate) fn truncate_error(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes { return s.to_owned(); }
    let mut end = max_bytes;
    while !s.is_char_boundary(end) { end -= 1; }
    format!("{}...(truncated)", &s[..end])
}

fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    let secs = headers.get(RETRY_AFTER)?.to_str().ok()?.trim().parse::<f64>().ok()?;
    (secs.is_finite() && secs >= 0.0).then(|| Duration::from_secs_f64(secs.min(60.0)))
}
