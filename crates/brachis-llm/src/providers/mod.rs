//! Multi-backend LLM providers, shared HTTP/process helpers, pricing table, and budget enforcement.

pub mod anthropic;
pub mod budget;
pub mod claude_code;
pub mod codex;
pub mod copilot_cli;
pub mod http;
pub mod manual;
pub mod openai;
pub mod pricing;
pub mod process;

use crate::traits::{LlmProvider, ProviderKind, ProviderSpec};
use brachis_core::{BrachisError, Result};
use std::sync::Arc;

pub use anthropic::{AnthropicConfig, AnthropicProvider};
pub use budget::{BudgetGuard, BudgetLimits, BudgetReservation, BudgetSnapshot};
pub use claude_code::{ClaudeCodeConfig, ClaudeCodeProvider, ClaudeNdjsonAccumulator};
pub use codex::{CodexConfig, CodexExecAccumulator, CodexMode, CodexProvider, CodexSandboxMode};
pub use copilot_cli::{CopilotCliConfig, CopilotCliProvider};
pub use manual::{ManualQueueConfig, ManualQueueProvider};
pub use openai::{OpenAiApiType, OpenAiConfig, OpenAiProvider};
pub use pricing::{ModelPricing, PricingTable};

/// Builds a concrete [`LlmProvider`] from a [`ProviderSpec`], shared pricing table, and budget guard.
pub fn build_provider(
    spec: &ProviderSpec,
    pricing: PricingTable,
    budget: BudgetGuard,
) -> Result<Arc<dyn LlmProvider>> {
    let m = &spec.model;
    let api_key = || {
        spec.api_key
            .clone()
            .or_else(|| m.api_key_env.as_deref().and_then(|k| std::env::var(k).ok()))
    };
    let ex_str = |k: &str| {
        spec.extra
            .get(k)
            .and_then(|v| v.as_str())
            .map(str::to_owned)
    };
    let ex_u64 = |k: &str| spec.extra.get(k).and_then(|v| v.as_u64());
    let ex_f64 = |k: &str| spec.extra.get(k).and_then(|v| v.as_f64());
    match spec.kind {
        ProviderKind::OpenAi
        | ProviderKind::OpenAiResponses
        | ProviderKind::Ollama
        | ProviderKind::Mlx
        | ProviderKind::OpenRouter
        | ProviderKind::Gemini
        | ProviderKind::DeepSeek => {
            let mut cfg = OpenAiConfig::for_kind(spec.kind, &m.name);
            if let Some(base) = &m.api_base {
                cfg.api_base = base.clone();
            }
            cfg.api_key = api_key();
            cfg.temperature = m.temperature;
            cfg.top_p = m.top_p;
            cfg.max_tokens = m.max_tokens;
            cfg.reasoning_effort = m
                .reasoning_effort
                .clone()
                .or_else(|| ex_str("reasoning_effort"));
            if let Some(t) = m.timeout_secs {
                cfg.timeout_secs = t;
            }
            cfg.retries = spec.retries;
            cfg.retry_delay_ms = spec.retry_delay_ms;
            if ex_str("api_type").as_deref() == Some("responses") {
                cfg.api_type = OpenAiApiType::Responses;
            }
            if let Some(emb) = ex_str("embedding_model") {
                cfg.embedding_model = Some(emb);
            }
            cfg.pricing = pricing;
            cfg.budget = budget;
            Ok(Arc::new(OpenAiProvider::new(cfg)?))
        }
        ProviderKind::Anthropic => {
            let mut cfg = AnthropicConfig {
                default_model: m.name.clone(),
                api_key: api_key(),
                temperature: m.temperature,
                max_tokens: m.max_tokens.unwrap_or(4096),
                timeout_secs: m.timeout_secs.unwrap_or(180),
                retries: spec.retries,
                retry_delay_ms: spec.retry_delay_ms,
                pricing,
                budget,
                ..AnthropicConfig::default()
            };
            if let Some(base) = &m.api_base {
                cfg.api_base = base.clone();
            }
            if let Some(tb) = ex_u64("thinking_budget_tokens") {
                cfg.thinking_budget_tokens = Some(tb as u32);
            }
            if let Some(eff) = ex_str("effort").or_else(|| m.reasoning_effort.clone()) {
                cfg.effort = Some(eff);
            }
            Ok(Arc::new(AnthropicProvider::new(cfg)?))
        }
        ProviderKind::ClaudeCode => {
            let mut cfg = ClaudeCodeConfig {
                default_model: m.name.clone(),
                timeout_secs: m.timeout_secs.unwrap_or(300),
                retries: spec.retries,
                retry_delay_ms: spec.retry_delay_ms,
                budget,
                ..ClaudeCodeConfig::default()
            };
            if let Some(bin) = ex_str("binary") {
                cfg.binary = bin;
            }
            if let Some(turns) = ex_u64("max_turns") {
                cfg.max_turns = Some(turns as u32);
            }
            if let Some(mb) = ex_f64("max_budget_usd") {
                cfg.max_budget_usd = mb;
            }
            if let Some(tools) = spec.extra.get("allowed_tools").and_then(|v| v.as_array()) {
                cfg.allowed_tools = tools
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
            }
            Ok(Arc::new(ClaudeCodeProvider::new(cfg)))
        }
        ProviderKind::CodexExec | ProviderKind::CodexAppServer => {
            let mode = if spec.kind == ProviderKind::CodexAppServer {
                CodexMode::AppServer
            } else {
                CodexMode::ExecJson
            };
            let mut cfg = CodexConfig {
                mode,
                default_model: m.name.clone(),
                reasoning_effort: m
                    .reasoning_effort
                    .clone()
                    .or_else(|| ex_str("reasoning_effort")),
                timeout_secs: m.timeout_secs.unwrap_or(300),
                budget,
                ..CodexConfig::default()
            };
            if let Some(bin) = ex_str("binary") {
                cfg.binary = bin;
            }
            if let Some(sb) = ex_str("sandbox") {
                cfg.sandbox = if matches!(sb.as_str(), "read-only" | "read_only") {
                    CodexSandboxMode::ReadOnly
                } else {
                    CodexSandboxMode::WorkspaceWrite
                };
            }
            Ok(Arc::new(CodexProvider::new(cfg)))
        }
        ProviderKind::CopilotCli => {
            let mut cfg = CopilotCliConfig {
                default_model: m.name.clone(),
                reasoning_effort: m
                    .reasoning_effort
                    .clone()
                    .or_else(|| ex_str("reasoning_effort")),
                timeout_secs: m.timeout_secs.unwrap_or(300),
                retries: spec.retries,
                retry_delay_ms: spec.retry_delay_ms,
                budget,
                ..CopilotCliConfig::default()
            };
            if let Some(bin) = ex_str("binary") {
                cfg.binary = bin;
            }
            if let Some(credits) = ex_f64("max_ai_credits") {
                cfg.per_call_max_ai_credits = Some(credits);
            }
            Ok(Arc::new(CopilotCliProvider::new(cfg)))
        }
        ProviderKind::Manual => {
            let qdir = ex_str("queue_dir").ok_or_else(|| {
                BrachisError::Config("manual provider requires extra.queue_dir".to_owned())
            })?;
            let mut cfg = ManualQueueConfig::new(qdir);
            cfg.timeout_secs = m.timeout_secs;
            Ok(Arc::new(ManualQueueProvider::new(cfg)?))
        }
    }
}
