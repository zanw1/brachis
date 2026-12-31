//! Anthropic native Messages API provider with prompt caching and extended thinking support.

use crate::providers::{
    budget::BudgetGuard,
    http::{
        FinalizeResponseInput, HttpRetryRequest, build_http_client, finalize_response, parse_usage,
        post_json_with_retry, resolve_model,
    },
    pricing::PricingTable,
};
use crate::traits::{LlmProvider, LlmRequest, LlmResponse, LlmRole};
use async_trait::async_trait;
use brachis_core::{BrachisError, Result};
use reqwest::Client;
use serde_json::{Value, json};
use std::{collections::BTreeMap, time::Instant};

const DEFAULT_ANTHROPIC_VERSION: &str = "2023-06-01";

/// Configuration for [`AnthropicProvider`].
#[derive(Debug, Clone)]
pub struct AnthropicConfig {
    pub api_base: String,
    pub api_key: Option<String>,
    pub api_version: String,
    pub default_model: String,
    pub temperature: Option<f64>,
    pub max_tokens: u32,
    pub thinking_budget_tokens: Option<u32>,
    pub effort: Option<String>,
    pub enable_prompt_cache: bool,
    pub timeout_secs: u64,
    pub retries: u32,
    pub retry_delay_ms: u64,
    pub pricing: PricingTable,
    pub budget: BudgetGuard,
}

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            api_base: "https://api.anthropic.com".to_owned(),
            api_key: None,
            api_version: DEFAULT_ANTHROPIC_VERSION.to_owned(),
            default_model: "claude-sonnet-4-6".to_owned(),
            temperature: Some(0.7),
            max_tokens: 4096,
            thinking_budget_tokens: None,
            effort: None,
            enable_prompt_cache: true,
            timeout_secs: 180,
            retries: 3,
            retry_delay_ms: 500,
            pricing: PricingTable::built_in(),
            budget: BudgetGuard::unlimited(),
        }
    }
}

/// Async Anthropic `/v1/messages` client.
pub struct AnthropicProvider {
    config: AnthropicConfig,
    client: Client,
}

impl AnthropicProvider {
    /// Creates a new [`AnthropicProvider`].
    pub fn new(config: AnthropicConfig) -> Result<Self> {
        let client = build_http_client(config.timeout_secs)?;
        Ok(Self { config, client })
    }

    fn messages_url(&self) -> String {
        let base = self.config.api_base.trim_end_matches('/');
        if base.ends_with("/v1") {
            format!("{base}/messages")
        } else {
            format!("{base}/v1/messages")
        }
    }

    fn headers(&self) -> Vec<(String, String)> {
        let mut h = vec![(
            "anthropic-version".to_owned(),
            self.config.api_version.clone(),
        )];
        if let Some(key) = &self.config.api_key
            && !key.is_empty()
        {
            h.push(("x-api-key".to_owned(), key.clone()));
        }
        h
    }

    fn build_body(&self, req: &LlmRequest, model: &str) -> Value {
        let (enable_cache, max_tokens) = (
            req.enable_prompt_cache || self.config.enable_prompt_cache,
            req.max_tokens.unwrap_or(self.config.max_tokens),
        );
        let block = |text: &str, cache: bool| {
            let mut b = json!({"type": "text", "text": text});
            if cache {
                b["cache_control"] = json!({"type": "ephemeral"});
            }
            b
        };
        let (mut sys_blocks, mut messages) = (Vec::new(), Vec::new());
        if let Some(sys) = &req.system_message
            && !sys.trim().is_empty()
        {
            sys_blocks.push(block(sys, enable_cache));
        }
        for msg in &req.messages {
            match msg.role {
                LlmRole::System if !msg.content.trim().is_empty() => sys_blocks.push(block(&msg.content, enable_cache || msg.cache_control)),
                LlmRole::User | LlmRole::Assistant => messages.push(json!({"role": if msg.role == LlmRole::User { "user" } else { "assistant" }, "content": [block(&msg.content, msg.cache_control)]})),
                LlmRole::System => {}
            }
        }
        let mut body = json!({"model": model, "max_tokens": max_tokens, "messages": messages});
        let map = body.as_object_mut().expect("json object");
        if !sys_blocks.is_empty() {
            map.insert("system".to_owned(), Value::Array(sys_blocks));
        }
        if let Some(budget) = req
            .thinking_budget_tokens
            .or(self.config.thinking_budget_tokens)
        {
            let safe = budget.min(max_tokens.saturating_sub(1)).max(1024);
            if max_tokens > safe {
                map.insert(
                    "thinking".to_owned(),
                    json!({"type": "enabled", "budget_tokens": safe}),
                );
            }
            map.insert("temperature".to_owned(), json!(1.0));
        } else if let Some(temp) = req.temperature.or(self.config.temperature) {
            map.insert("temperature".to_owned(), json!(temp));
        }
        if let Some(effort) = req
            .reasoning_effort
            .as_deref()
            .or(self.config.effort.as_deref())
        {
            map.insert("output_config".to_owned(), json!({"effort": effort}));
        }
        body
    }

    fn parse_and_finalize(
        &self,
        model: &str,
        payload: &Value,
        latency_ms: u64,
        reservation: crate::providers::budget::BudgetReservation,
    ) -> Result<LlmResponse> {
        let content = payload
            .get("content")
            .and_then(Value::as_array)
            .ok_or_else(|| BrachisError::Llm("Anthropic response missing content[]".to_owned()))?;
        let (mut text_parts, mut thought_parts) = (Vec::new(), Vec::new());
        for b in content {
            match b.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(t) = b.get("text").and_then(Value::as_str) {
                        text_parts.push(t);
                    }
                }
                Some("thinking") => {
                    if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                        thought_parts.push(t);
                    }
                }
                Some("redacted_thinking") => {
                    if let Some(d) = b.get("data").and_then(Value::as_str) {
                        thought_parts.push(d);
                    }
                }
                _ => {}
            }
        }
        let (text, stop_reason) = (
            text_parts.join("\n"),
            payload
                .get("stop_reason")
                .and_then(Value::as_str)
                .map(str::to_owned),
        );
        if text.is_empty() && stop_reason.as_deref() == Some("max_tokens") {
            return Err(BrachisError::Llm(
                "Anthropic output limit exhausted before any text block was emitted".to_owned(),
            ));
        }
        let resp_model = payload
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(model)
            .to_owned();
        let thought = (!thought_parts.is_empty()).then(|| thought_parts.join("\n"));
        Ok(finalize_response(
            FinalizeResponseInput {
                model: resp_model,
                text,
                thought,
                finish_reason: stop_reason,
                usage: parse_usage(payload.get("usage"), true),
                latency_ms,
                raw_metadata: BTreeMap::new(),
            },
            &self.config.pricing,
            reservation,
        ))
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    fn provider_name(&self) -> &str {
        "anthropic"
    }
    fn default_model(&self) -> &str {
        &self.config.default_model
    }

    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let model = resolve_model(request, &self.config.default_model);
        let (est_in, est_out) = (
            request.estimated_input_tokens(),
            request.max_tokens.unwrap_or(self.config.max_tokens) as u64,
        );
        let reservation = self.config.budget.reserve(
            est_in.saturating_add(est_out),
            self.config.pricing.estimate_cost(&model, est_in, est_out),
        )?;
        let started = Instant::now();
        let url = self.messages_url();
        let headers = self.headers();
        let body = self.build_body(request, &model);
        let payload = post_json_with_retry(
            &self.client,
            HttpRetryRequest {
                url: &url,
                headers: &headers,
                body: &body,
                timeout_secs: request.timeout_secs,
                retries: self.config.retries,
                retry_delay_ms: self.config.retry_delay_ms,
                provider_label: "anthropic",
            },
        )
        .await?;
        self.parse_and_finalize(
            &model,
            &payload,
            started.elapsed().as_millis() as u64,
            reservation,
        )
    }
}
