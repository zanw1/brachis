//! Autonomous multi-backend LLM engine, prompt library, meta-reflector, pricing/budget,
//! and concurrent runner for `Brachis`.

pub use brachis_core;

pub mod judge;
pub mod prompt;
pub mod providers;
pub mod runner;
mod supernet_driver;
pub mod ticket_consumer;
pub mod traits;

pub use judge::{OE_EVALUATION_USER_TEMPLATE, OE_EVALUATOR_SYSTEM_MESSAGE, ProviderLlmJudge};

pub use prompt::{
    LlmMetaReflector, LlmStrategyEvolver, LlmVariationOperator, MULTIFILE_EDIT_INSTRUCTIONS,
    MetaReflectionMode, PromptContextInput, PromptSampler, RenderedPrompt, SecurityFilter,
    TemplateLibrary, apply_search_replace_blocks, extract_change_manifest, extract_fenced_code,
    parse_search_replace_blocks,
};
pub use providers::{
    AnthropicConfig, AnthropicProvider, BudgetGuard, BudgetLimits, BudgetReservation,
    BudgetSnapshot, ClaudeCodeConfig, ClaudeCodeProvider, ClaudeNdjsonAccumulator, CodexConfig,
    CodexExecAccumulator, CodexMode, CodexProvider, CodexSandboxMode, CopilotCliConfig,
    CopilotCliProvider, ManualQueueConfig, ManualQueueProvider, ModelPricing, OpenAiApiType,
    OpenAiConfig, OpenAiProvider, PricingTable, build_provider,
};
pub use runner::{
    AutonomousRunner, EngineRunOptions, NoveltyFilter, RunnerCheckpoint, RunnerStats,
    cosine_similarity,
};
pub use ticket_consumer::{IsolatedTicketDir, run_service_ticket_step};
pub use traits::{
    DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL, DEFAULT_GEMINI_API_BASE, DEFAULT_GEMINI_API_KEY_ENV,
    EmbeddingProvider, EnsembleProvider, LlmMessage, LlmProvider, LlmRequest, LlmResponse, LlmRole,
    LlmUsage, Mutator, ProviderKind, ProviderSpec, backoff_delay, default_gemini_model_pool,
    is_retryable_status,
};
