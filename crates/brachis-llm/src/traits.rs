//! Core async traits and request/response models for `brachis-llm`.

use async_trait::async_trait;
use brachis_core::{
    BrachisError, InsightSnapshot, ModelEndpointConfig, Program, Proposal, Result, SelectionPlan,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

/// Role of a message in a conversational LLM request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmRole {
    System,
    User,
    Assistant,
}

/// Single chat message passed to an [`LlmProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmMessage {
    pub role: LlmRole,
    pub content: String,
    #[serde(default)]
    pub cache_control: bool,
}

impl LlmMessage {
    /// Creates a `system` message.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::System,
            content: content.into(),
            cache_control: false,
        }
    }
    /// Creates a `user` message.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::User,
            content: content.into(),
            cache_control: false,
        }
    }
    /// Creates an `assistant` message.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::Assistant,
            content: content.into(),
            cache_control: false,
        }
    }
    /// Marks this message for provider prompt caching when supported.
    #[must_use]
    pub fn with_cache_control(mut self) -> Self {
        self.cache_control = true;
        self
    }
}

/// Normalized generation request dispatched to any backend implementing [`LlmProvider`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmRequest {
    pub model: String,
    #[serde(default)]
    pub system_message: Option<String>,
    #[serde(default)]
    pub messages: Vec<LlmMessage>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub thinking_budget_tokens: Option<u32>,
    #[serde(default)]
    pub enable_prompt_cache: bool,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub max_budget_usd: Option<f64>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

impl LlmRequest {
    /// Creates a simple single-turn request with optional system prompt.
    #[must_use]
    pub fn single_turn(
        model: impl Into<String>,
        system_message: Option<String>,
        user_prompt: impl Into<String>,
    ) -> Self {
        Self {
            model: model.into(),
            system_message,
            messages: vec![LlmMessage::user(user_prompt)],
            temperature: None,
            top_p: None,
            max_tokens: None,
            seed: None,
            reasoning_effort: None,
            thinking_budget_tokens: None,
            enable_prompt_cache: false,
            timeout_secs: None,
            max_budget_usd: None,
            metadata: BTreeMap::new(),
        }
    }

    /// Estimates prompt tokens conservatively for pre-call budget reservation.
    #[must_use]
    pub fn estimated_input_tokens(&self) -> u64 {
        let chars = self.system_message.as_deref().map_or(0, str::len)
            + self.messages.iter().map(|m| m.content.len()).sum::<usize>();
        (chars as u64).div_ceil(4).max(1)
    }

    /// Flattens system and chat turns into a plain text prompt for CLI backends.
    #[must_use]
    pub fn flattened_prompt(&self) -> String {
        let mut out = Vec::new();
        if let Some(s) = self
            .system_message
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            out.push(s.to_owned());
        }
        for m in &self.messages {
            match m.role {
                LlmRole::System if !m.content.trim().is_empty() => {
                    out.push(m.content.trim().to_owned())
                }
                LlmRole::User => out.push(m.content.clone()),
                LlmRole::Assistant => out.push(format!("Assistant:\n{}", m.content)),
                LlmRole::System => {}
            }
        }
        out.join("\n\n")
    }
}

/// Token usage counters returned by an LLM call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LlmUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub thinking_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub total_tokens: u64,
}

impl LlmUsage {
    /// Constructs token usage counters with `total_tokens = input_tokens + output_tokens`.
    #[must_use]
    pub fn new(input_tokens: u64, output_tokens: u64, thinking_tokens: u64) -> Self {
        Self {
            input_tokens,
            output_tokens,
            thinking_tokens,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            total_tokens: input_tokens.saturating_add(output_tokens),
        }
    }
    /// Returns reported `total_tokens`, or the sum of input, output, and cache tokens when zero.
    #[must_use]
    pub fn effective_total_tokens(&self) -> u64 {
        if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input_tokens
                .saturating_add(self.output_tokens)
                .saturating_add(self.cache_read_tokens)
                .saturating_add(self.cache_write_tokens)
        }
    }
}

/// Default fast-tier model used for autonomous Gemini routing.
pub const DEFAULT_FAST_MODEL: &str = "gemini-2.5-flash";
/// Default deep-tier model used for autonomous Gemini routing.
pub const DEFAULT_DEEP_MODEL: &str = "gemini-2.5-pro";
/// Default OpenAI-compatible Gemini endpoint.
pub const DEFAULT_GEMINI_API_BASE: &str = "https://generativelanguage.googleapis.com/v1beta/openai";
/// Default environment variable holding the Gemini API key.
pub const DEFAULT_GEMINI_API_KEY_ENV: &str = "GEMINI_API_KEY";

/// Builds the default two-tier Gemini model pool (fast `gemini-2.5-flash`, deep `gemini-2.5-pro`).
#[must_use]
pub fn default_gemini_model_pool() -> Vec<ModelEndpointConfig> {
    vec![
        ModelEndpointConfig {
            name: DEFAULT_FAST_MODEL.to_owned(),
            weight: 0.7,
            provider: Some("gemini".to_owned()),
            api_base: Some(DEFAULT_GEMINI_API_BASE.to_owned()),
            api_key_env: Some(DEFAULT_GEMINI_API_KEY_ENV.to_owned()),
            ..ModelEndpointConfig::default()
        },
        ModelEndpointConfig {
            name: DEFAULT_DEEP_MODEL.to_owned(),
            weight: 0.3,
            provider: Some("gemini".to_owned()),
            api_base: Some(DEFAULT_GEMINI_API_BASE.to_owned()),
            api_key_env: Some(DEFAULT_GEMINI_API_KEY_ENV.to_owned()),
            ..ModelEndpointConfig::default()
        },
    ]
}

/// Structured response returned by all [`LlmProvider`] backends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmResponse {
    pub text: String,
    pub usage: LlmUsage,
    pub cost_usd: Option<f64>,
    pub model: String,
    pub finish_reason: Option<String>,
    pub latency_ms: u64,
    #[serde(default)]
    pub thought: Option<String>,
    #[serde(default)]
    pub raw_metadata: BTreeMap<String, serde_json::Value>,
}

impl LlmResponse {
    /// Constructs a minimal plain-text response with zero usage and unknown cost.
    #[must_use]
    pub fn plain(model: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            usage: LlmUsage::default(),
            cost_usd: None,
            model: model.into(),
            finish_reason: Some("stop".to_owned()),
            latency_ms: 0,
            thought: None,
            raw_metadata: BTreeMap::new(),
        }
    }
}

/// Supported provider backend identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    OpenAi,
    OpenAiResponses,
    Anthropic,
    ClaudeCode,
    CodexExec,
    CodexAppServer,
    CopilotCli,
    Manual,
    Ollama,
    Mlx,
    OpenRouter,
    Gemini,
    DeepSeek,
}

impl ProviderKind {
    /// Parses common aliases into a [`ProviderKind`].
    pub fn parse_loose(raw: &str) -> Result<Self> {
        Ok(
            match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
                "openai" | "chat_completions" => Self::OpenAi,
                "openai_responses" | "responses" => Self::OpenAiResponses,
                "anthropic" | "claude" => Self::Anthropic,
                "claude_code" | "claude_cli" => Self::ClaudeCode,
                "codex" | "codex_exec" => Self::CodexExec,
                "codex_app_server" | "codex_rpc" => Self::CodexAppServer,
                "copilot" | "copilot_cli" | "github_copilot" => Self::CopilotCli,
                "manual" | "manual_mode" | "file_queue" => Self::Manual,
                "ollama" | "local_ollama" => Self::Ollama,
                "mlx" | "mlx_lm" | "local_mlx" => Self::Mlx,
                "openrouter" => Self::OpenRouter,
                "gemini" | "google" => Self::Gemini,
                "deepseek" => Self::DeepSeek,
                other => {
                    return Err(BrachisError::Config(format!(
                        "unknown LLM provider: {other}"
                    )));
                }
            },
        )
    }

    /// Default HTTP API base URL when applicable.
    #[must_use]
    pub const fn default_api_base(self) -> Option<&'static str> {
        match self {
            Self::OpenAi | Self::OpenAiResponses => Some("https://api.openai.com/v1"),
            Self::Anthropic => Some("https://api.anthropic.com"),
            Self::Ollama => Some("http://localhost:11434/v1"),
            Self::Mlx => Some("http://127.0.0.1:8080/v1"),
            Self::OpenRouter => Some("https://openrouter.ai/api/v1"),
            Self::Gemini => Some("https://generativelanguage.googleapis.com/v1beta/openai"),
            Self::DeepSeek => Some("https://api.deepseek.com/v1"),
            _ => None,
        }
    }
}

/// Core async interface implemented by every LLM backend.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn provider_name(&self) -> &str;
    fn default_model(&self) -> &str;
    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse>;
    /// Generates a completion routed by optional compute tier (`"fast"` or `"deep"`).
    async fn generate_for_tier(
        &self,
        request: &LlmRequest,
        _tier: Option<&str>,
    ) -> Result<LlmResponse> {
        self.generate(request).await
    }
    async fn health_check(&self) -> Result<()> {
        Ok(())
    }
}

/// Optional async embedding endpoint used by novelty filtering and diversity metrics.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    fn embedding_model(&self) -> &str;
}

/// High-level code mutation trait specialized over [`SelectionPlan`] and parent context.
#[async_trait]
pub trait Mutator: Send + Sync {
    async fn mutate(
        &self,
        plan: &SelectionPlan,
        parent: Option<&Program>,
        inspirations: &[&Program],
        insights: Option<&InsightSnapshot>,
        error_feedback: Option<&str>,
    ) -> Result<Proposal>;
}

/// Specification used to construct a provider instance via [`crate::providers::build_provider`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderSpec {
    pub kind: ProviderKind,
    pub model: ModelEndpointConfig,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub retries: u32,
    #[serde(default = "default_retry_delay_ms")]
    pub retry_delay_ms: u64,
    #[serde(default)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

const fn default_retry_delay_ms() -> u64 {
    500
}

/// Weighted ensemble wrapper sampling across multiple [`LlmProvider`] backends.
pub struct EnsembleProvider {
    members: Vec<(Arc<dyn LlmProvider>, f64)>,
    rng: tokio::sync::Mutex<ChaCha8Rng>,
}

impl EnsembleProvider {
    /// Creates a weighted ensemble provider over `(provider, weight)` pairs with deterministic `seed`.
    pub fn new(members: Vec<(Arc<dyn LlmProvider>, f64)>, seed: u64) -> Result<Self> {
        if members.is_empty() {
            return Err(BrachisError::Config(
                "ensemble provider requires at least one member".into(),
            ));
        }
        let total: f64 = members.iter().map(|(_, w)| (*w).max(0.0)).sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(BrachisError::Config(
                "ensemble provider total weight must be positive and finite".into(),
            ));
        }
        Ok(Self {
            members,
            rng: tokio::sync::Mutex::new(ChaCha8Rng::seed_from_u64(seed)),
        })
    }
    async fn pick_from_positive(
        &self,
        candidates: &[&(Arc<dyn LlmProvider>, f64)],
    ) -> Option<Arc<dyn LlmProvider>> {
        let total: f64 = candidates.iter().map(|(_, w)| *w).sum();
        if !total.is_finite() || total <= 0.0 || candidates.is_empty() {
            return None;
        }
        let draw = self.rng.lock().await.random_range(0.0..total);
        let mut acc = 0.0;
        let mut last = None;
        for (p, w) in candidates {
            last = Some(p);
            acc += *w;
            if draw <= acc {
                return Some(Arc::clone(p));
            }
        }
        last.map(Arc::clone)
    }

    async fn pick(&self) -> Arc<dyn LlmProvider> {
        let positive: Vec<&(Arc<dyn LlmProvider>, f64)> = self
            .members
            .iter()
            .filter(|(_, w)| w.is_finite() && *w > 0.0)
            .collect();
        self.pick_from_positive(&positive)
            .await
            .unwrap_or_else(|| Arc::clone(&self.members[self.members.len() - 1].0))
    }

    /// Picks a positive-weight member matching `tier` (`"fast"` prefers `flash`/`lite`,
    /// `"deep"` prefers `pro`/`reason`/`thinking`), falling back seamlessly to [`Self::pick`].
    pub async fn pick_for_compute_tier(&self, tier: Option<&str>) -> Arc<dyn LlmProvider> {
        let Some(norm) = tier
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_ascii_lowercase)
        else {
            return self.pick().await;
        };
        let matching: Vec<&(Arc<dyn LlmProvider>, f64)> = self
            .members
            .iter()
            .filter(|(p, w)| {
                w.is_finite() && *w > 0.0 && model_matches_tier(p.default_model(), &norm)
            })
            .collect();
        if matching.is_empty() {
            self.pick().await
        } else {
            self.pick_from_positive(&matching)
                .await
                .unwrap_or_else(|| Arc::clone(&matching[matching.len() - 1].0))
        }
    }

    /// Routes `request` to a tier-matched member via [`Self::pick_for_compute_tier`].
    pub async fn generate_for_tier(
        &self,
        request: &LlmRequest,
        tier: Option<&str>,
    ) -> Result<LlmResponse> {
        let chosen = self.pick_for_compute_tier(tier).await;
        let mut req = request.clone();
        let member_model = chosen.default_model();
        if !member_model.is_empty() {
            req.model = member_model.to_owned();
        }
        chosen.generate(&req).await
    }

    /// Sequentially invokes every positive-weight member in order, returning `(weight, result)` pairs.
    pub async fn generate_all(&self, req: &LlmRequest) -> Vec<(f64, Result<LlmResponse>)> {
        let mut out = Vec::new();
        for (provider, weight) in &self.members {
            if !weight.is_finite() || *weight <= 0.0 {
                continue;
            }
            let mut member_req = req.clone();
            let member_model = provider.default_model();
            if !member_model.is_empty() {
                member_req.model = member_model.to_owned();
            }
            out.push((*weight, provider.generate(&member_req).await));
        }
        out
    }
}

#[async_trait]
impl LlmProvider for EnsembleProvider {
    fn provider_name(&self) -> &str {
        "ensemble"
    }
    fn default_model(&self) -> &str {
        self.members
            .iter()
            .find(|(_, w)| w.is_finite() && *w > 0.0)
            .map(|(p, _)| p.default_model())
            .unwrap_or_else(|| self.members[0].0.default_model())
    }
    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let chosen = self.pick().await;
        let mut req = request.clone();
        let member_model = chosen.default_model();
        if !member_model.is_empty() {
            req.model = member_model.to_owned();
        }
        chosen.generate(&req).await
    }
    async fn generate_for_tier(
        &self,
        request: &LlmRequest,
        tier: Option<&str>,
    ) -> Result<LlmResponse> {
        EnsembleProvider::generate_for_tier(self, request, tier).await
    }
}

fn model_matches_tier(model: &str, tier: &str) -> bool {
    let low = model.to_ascii_lowercase();
    match tier {
        "fast" => low.contains("flash") || low.contains("lite"),
        "deep" => low.contains("pro") || low.contains("reason") || low.contains("thinking"),
        _ => false,
    }
}

/// Computes capped exponential backoff duration in milliseconds.
#[must_use]
pub fn backoff_delay(base_ms: u64, attempt: u32, max_ms: u64) -> Duration {
    Duration::from_millis(base_ms.saturating_mul(1u64 << attempt.min(10)).min(max_ms))
}

/// Returns `true` when an HTTP status code is generally retryable.
#[must_use]
pub const fn is_retryable_status(status: u16) -> bool {
    matches!(status, 408 | 409 | 425 | 429 | 500 | 502 | 503 | 504 | 529)
}
