//! Prompt templates, context assembly, security redaction, meta-reflection, and strategy evolution.

pub mod reflector;
pub mod sampler;
pub mod templates;

pub use reflector::{
    LlmMetaReflector, LlmStrategyEvolver, LlmVariationOperator, MetaReflectionMode,
    ReflectionPersistence, parse_search_replace_blocks, apply_search_replace_blocks,
    extract_fenced_code,
};
pub use sampler::{PromptSampler, RenderedPrompt, SecurityFilter};
pub use templates::TemplateLibrary;
