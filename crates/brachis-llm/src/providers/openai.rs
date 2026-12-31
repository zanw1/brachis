//! OpenAI-compatible HTTP provider supporting Chat Completions, Responses, and Embeddings APIs.

use crate::providers::{
    budget::BudgetGuard,
    http::{
        FinalizeResponseInput, HttpRetryRequest, build_http_client, chat_messages_json,
        finalize_response, parse_usage, post_json_with_retry, resolve_model,
    },
    pricing::PricingTable,
};
use crate::traits::{
    EmbeddingProvider, LlmProvider, LlmRequest, LlmResponse, LlmRole, LlmUsage, ProviderKind,
};
use async_trait::async_trait;
use brachis_core::{BrachisError, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, time::Instant};
use tracing::warn;

type ParsedReply = (String, String, Option<String>, Option<String>, LlmUsage);

/// Wire protocol mode for [`OpenAiProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiApiType {
    #[default]
    ChatCompletions,
    Responses,
}

/// Configuration for [`OpenAiProvider`].
#[derive(Debug, Clone)]
pub struct OpenAiConfig {
    pub provider_label: String,
    pub api_base: String,
    pub api_key: Option<String>,
    pub default_model: String,
    pub api_type: OpenAiApiType,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: Option<u32>,
    pub reasoning_effort: Option<String>,
    pub timeout_secs: u64,
    pub retries: u32,
    pub retry_delay_ms: u64,
    pub embedding_model: Option<String>,
    pub extra_headers: BTreeMap<String, String>,
    pub pricing: PricingTable,
    pub budget: BudgetGuard,
}

impl OpenAiConfig {
    /// Creates a config with sensible defaults for a [`ProviderKind`].
    #[must_use]
    pub fn for_kind(kind: ProviderKind, model: impl Into<String>) -> Self {
        let label = match kind {
            ProviderKind::Ollama => "ollama",
            ProviderKind::Mlx => "mlx",
            ProviderKind::OpenRouter => "openrouter",
            ProviderKind::Gemini => "gemini",
            ProviderKind::DeepSeek => "deepseek",
            ProviderKind::OpenAiResponses => "openai_responses",
            _ => "openai",
        };
        Self {
            provider_label: label.to_owned(),
            api_base: kind
                .default_api_base()
                .unwrap_or("https://api.openai.com/v1")
                .to_owned(),
            api_key: None,
            default_model: model.into(),
            api_type: if kind == ProviderKind::OpenAiResponses {
                OpenAiApiType::Responses
            } else {
                OpenAiApiType::ChatCompletions
            },
            temperature: Some(0.7),
            top_p: Some(0.95),
            max_tokens: Some(4096),
            reasoning_effort: None,
            timeout_secs: 120,
            retries: 3,
            retry_delay_ms: 500,
            embedding_model: Some("text-embedding-3-small".to_owned()),
            extra_headers: BTreeMap::new(),
            pricing: PricingTable::built_in(),
            budget: BudgetGuard::unlimited(),
        }
    }
}

/// Async OpenAI Chat Completions / Responses / Embeddings client.
pub struct OpenAiProvider {
    config: OpenAiConfig,
    client: Client,
}

impl OpenAiProvider {
    /// Builds a new [`OpenAiProvider`] backed by a pooled `reqwest::Client`.
    pub fn new(config: OpenAiConfig) -> Result<Self> {
        let client = build_http_client(config.timeout_secs)?;
        Ok(Self { config, client })
    }

    fn endpoint(&self, suffix: &str) -> String {
        format!("{}/{suffix}", self.config.api_base.trim_end_matches('/'))
    }

    fn headers(&self) -> Vec<(String, String)> {
        let mut h = Vec::with_capacity(self.config.extra_headers.len() + 1);
        if let Some(key) = &self.config.api_key
            && !key.is_empty()
        {
            h.push(("Authorization".to_owned(), format!("Bearer {key}")));
        }
        h.extend(
            self.config
                .extra_headers
                .iter()
                .map(|(k, v)| (k.clone(), v.clone())),
        );
        h
    }

    fn build_chat_body(&self, req: &LlmRequest, model: &str) -> Value {
        let max_tokens = req.max_tokens.or(self.config.max_tokens).unwrap_or(4096);
        let mut body =
            json!({"model": model, "messages": chat_messages_json(req, false), "stream": false});
        let map = body.as_object_mut().expect("json object");
        if PricingTable::is_openai_reasoning_model(model) {
            map.insert("max_completion_tokens".to_owned(), json!(max_tokens));
        } else {
            map.insert("max_tokens".to_owned(), json!(max_tokens));
            if let Some(t) = req.temperature.or(self.config.temperature) {
                map.insert("temperature".to_owned(), json!(t));
            }
            if let Some(p) = req.top_p.or(self.config.top_p) {
                map.insert("top_p".to_owned(), json!(p));
            }
        }
        if let Some(e) = req
            .reasoning_effort
            .as_deref()
            .or(self.config.reasoning_effort.as_deref())
        {
            map.insert("reasoning_effort".to_owned(), json!(e));
        }
        if let Some(seed) = req.seed {
            if self
                .config
                .api_base
                .contains("generativelanguage.googleapis.com")
            {
                warn!("skipping seed parameter for Google AI Studio endpoint");
            } else {
                map.insert(
                    if self.config.api_base.contains("api.mistral.ai") {
                        "random_seed"
                    } else {
                        "seed"
                    }
                    .to_owned(),
                    json!(seed),
                );
            }
        }
        body
    }

    fn build_responses_body(&self, req: &LlmRequest, model: &str) -> Value {
        let (mut instructions, mut input) = (Vec::new(), Vec::new());
        if let Some(sys) = &req.system_message
            && !sys.trim().is_empty()
        {
            instructions.push(sys.clone());
        }
        for msg in &req.messages {
            match msg.role {
                LlmRole::System if !msg.content.trim().is_empty() => {
                    instructions.push(msg.content.clone())
                }
                LlmRole::User => input.push(json!({"role": "user", "content": msg.content})),
                LlmRole::Assistant => {
                    input.push(json!({"role": "assistant", "content": msg.content}))
                }
                LlmRole::System => {}
            }
        }
        let mut body = json!({"model": model, "input": input, "stream": false});
        let map = body.as_object_mut().expect("json object");
        if !instructions.is_empty() {
            map.insert("instructions".to_owned(), json!(instructions.join("\n\n")));
        }
        if let Some(mt) = req.max_tokens.or(self.config.max_tokens) {
            map.insert("max_output_tokens".to_owned(), json!(mt));
        }
        if !PricingTable::is_openai_reasoning_model(model) {
            if let Some(t) = req.temperature.or(self.config.temperature) {
                map.insert("temperature".to_owned(), json!(t));
            }
            if let Some(p) = req.top_p.or(self.config.top_p) {
                map.insert("top_p".to_owned(), json!(p));
            }
        }
        if let Some(e) = req
            .reasoning_effort
            .as_deref()
            .or(self.config.reasoning_effort.as_deref())
        {
            map.insert("reasoning".to_owned(), json!({"effort": e}));
        }
        body
    }

    fn parse_chat(&self, model: &str, payload: &Value) -> Result<ParsedReply> {
        let choice = payload
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .ok_or_else(|| BrachisError::Llm("OpenAI response missing choices[0]".to_owned()))?;
        let finish_reason = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let msg = choice.get("message").ok_or_else(|| {
            BrachisError::Llm("OpenAI response missing choices[0].message".to_owned())
        })?;
        let mut thought = msg
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let text = match msg.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(chunks)) => {
                let (mut tp, mut thp) = (Vec::new(), Vec::new());
                for c in chunks {
                    match c.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(t) = c.get("text").and_then(Value::as_str) {
                                tp.push(t);
                            }
                        }
                        Some("thinking") => {
                            if let Some(t) = c.get("thinking").and_then(Value::as_str) {
                                thp.push(t);
                            }
                        }
                        _ => {}
                    }
                }
                if thought.is_none() && !thp.is_empty() {
                    thought = Some(thp.join("\n"));
                }
                tp.join("")
            }
            Some(Value::Null) | None => {
                return Err(BrachisError::Llm(format!(
                    "{model} returned null/empty content (finish_reason={finish_reason:?})"
                )));
            }
            other => {
                return Err(BrachisError::Llm(format!(
                    "unexpected message content shape: {other:?}"
                )));
            }
        };
        Ok((
            payload
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(model)
                .to_owned(),
            text,
            thought,
            finish_reason,
            parse_usage(payload.get("usage"), false),
        ))
    }

    fn parse_responses(&self, model: &str, payload: &Value) -> Result<ParsedReply> {
        let status = payload.get("status").and_then(Value::as_str);
        let hit_limit = status == Some("incomplete")
            && payload
                .get("incomplete_details")
                .and_then(|d| d.get("reason"))
                .and_then(Value::as_str)
                == Some("max_output_tokens");
        if let Some(st) = status
            && st != "completed"
            && !hit_limit
        {
            return Err(BrachisError::Llm(format!(
                "Responses API did not complete (status={st})"
            )));
        }
        let finish = if hit_limit {
            Some("length".to_owned())
        } else if status.is_none() || status == Some("completed") {
            Some("stop".to_owned())
        } else {
            status.map(str::to_owned)
        };
        let mut text = payload
            .get("output_text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let (mut extracted, mut thoughts) = (Vec::new(), Vec::new());
        if let Some(output) = payload.get("output").and_then(Value::as_array) {
            for item in output {
                match item.get("type").and_then(Value::as_str) {
                    Some("message") => {
                        if let Some(ps) = item.get("content").and_then(Value::as_array) {
                            extracted.extend(
                                ps.iter()
                                    .filter_map(|p| p.get("text").and_then(Value::as_str)),
                            );
                        }
                    }
                    Some("reasoning") => {
                        if let Some(ss) = item.get("summary").and_then(Value::as_array) {
                            thoughts.extend(
                                ss.iter()
                                    .filter_map(|p| p.get("text").and_then(Value::as_str)),
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
        if text.is_empty() && !extracted.is_empty() {
            text = extracted.join("\n");
        }
        if text.is_empty() {
            return Err(BrachisError::Llm(
                "Responses API returned no text content".to_owned(),
            ));
        }
        Ok((
            payload
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(model)
                .to_owned(),
            text,
            (!thoughts.is_empty()).then(|| thoughts.join("\n")),
            finish,
            parse_usage(payload.get("usage"), false),
        ))
    }
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    fn provider_name(&self) -> &str {
        &self.config.provider_label
    }
    fn default_model(&self) -> &str {
        &self.config.default_model
    }

    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let model = resolve_model(request, &self.config.default_model);
        let (est_in, est_out) = (
            request.estimated_input_tokens(),
            request
                .max_tokens
                .or(self.config.max_tokens)
                .unwrap_or(4096) as u64,
        );
        let reservation = self.config.budget.reserve(
            est_in.saturating_add(est_out),
            self.config.pricing.estimate_cost(&model, est_in, est_out),
        )?;
        let (url, body) = match self.config.api_type {
            OpenAiApiType::ChatCompletions => (
                self.endpoint("chat/completions"),
                self.build_chat_body(request, &model),
            ),
            OpenAiApiType::Responses => (
                self.endpoint("responses"),
                self.build_responses_body(request, &model),
            ),
        };
        let started = Instant::now();
        let headers = self.headers();
        let payload = post_json_with_retry(
            &self.client,
            HttpRetryRequest {
                url: &url,
                headers: &headers,
                body: &body,
                timeout_secs: request.timeout_secs,
                retries: self.config.retries,
                retry_delay_ms: self.config.retry_delay_ms,
                provider_label: &self.config.provider_label,
            },
        )
        .await?;
        let (resp_model, text, thought, finish_reason, usage) = match self.config.api_type {
            OpenAiApiType::ChatCompletions => self.parse_chat(&model, &payload)?,
            OpenAiApiType::Responses => self.parse_responses(&model, &payload)?,
        };
        Ok(finalize_response(
            FinalizeResponseInput {
                model: resp_model,
                text,
                thought,
                finish_reason,
                usage,
                latency_ms: started.elapsed().as_millis() as u64,
                raw_metadata: BTreeMap::new(),
            },
            &self.config.pricing,
            reservation,
        ))
    }
}

#[async_trait]
impl EmbeddingProvider for OpenAiProvider {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let model = self.embedding_model().to_owned();
        let est_tokens: u64 = texts
            .iter()
            .map(|t| (t.len() as u64).div_ceil(4).max(1))
            .sum();
        let reservation = self.config.budget.reserve(
            est_tokens,
            self.config.pricing.estimate_cost(&model, est_tokens, 0),
        )?;
        let url = self.endpoint("embeddings");
        let headers = self.headers();
        let body = json!({"model": model, "input": texts});
        let payload = post_json_with_retry(
            &self.client,
            HttpRetryRequest {
                url: &url,
                headers: &headers,
                body: &body,
                timeout_secs: None,
                retries: self.config.retries,
                retry_delay_ms: self.config.retry_delay_ms,
                provider_label: &self.config.provider_label,
            },
        )
        .await?;
        let usage = parse_usage(payload.get("usage"), false);
        reservation.commit(&usage, self.config.pricing.calculate_cost(&model, &usage));
        let data = payload
            .get("data")
            .and_then(Value::as_array)
            .ok_or_else(|| BrachisError::Llm("embeddings response missing data[]".to_owned()))?;
        let mut indexed: Vec<(usize, Vec<f32>)> = Vec::with_capacity(data.len());
        for (fallback, item) in data.iter().enumerate() {
            let idx = item
                .get("index")
                .and_then(Value::as_u64)
                .map_or(fallback, |v| v as usize);
            let vec_vals = item
                .get("embedding")
                .and_then(Value::as_array)
                .ok_or_else(|| BrachisError::Llm("embedding entry missing vector".to_owned()))?
                .iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect();
            indexed.push((idx, vec_vals));
        }
        indexed.sort_by_key(|(idx, _)| *idx);
        Ok(indexed.into_iter().map(|(_, v)| v).collect())
    }

    fn embedding_model(&self) -> &str {
        self.config
            .embedding_model
            .as_deref()
            .unwrap_or("text-embedding-3-small")
    }
}
