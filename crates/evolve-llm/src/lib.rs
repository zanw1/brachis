//! Autonomous multi-backend LLM engine, prompt library, meta-reflector, pricing/budget,
//! and concurrent runner for `evolve-rs`.

pub use evolve_core;

pub mod judge;
pub mod prompt;
pub mod providers;
pub mod runner;
pub mod traits;

pub use judge::{OE_EVALUATION_USER_TEMPLATE, OE_EVALUATOR_SYSTEM_MESSAGE, ProviderLlmJudge};

pub use prompt::{
    LlmMetaReflector, LlmStrategyEvolver, LlmVariationOperator, MULTIFILE_EDIT_INSTRUCTIONS,
    MetaReflectionMode, PromptContextInput, PromptSampler, RenderedPrompt, SecurityFilter,
    TemplateLibrary, apply_search_replace_blocks, extract_fenced_code, parse_search_replace_blocks,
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
pub use traits::{
    EmbeddingProvider, EnsembleProvider, LlmMessage, LlmProvider, LlmRequest, LlmResponse, LlmRole,
    LlmUsage, Mutator, ProviderKind, ProviderSpec, backoff_delay, is_retryable_status,
};
