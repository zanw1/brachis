//! Prompt templates, context assembly, security redaction, meta-reflection, and strategy evolution.

pub mod reflector;
pub mod sampler;
pub mod templates;

pub use reflector::{
    LlmMetaReflector, LlmStrategyEvolver, LlmVariationOperator, MetaReflectionMode,
    apply_search_replace_blocks, extract_change_manifest, extract_fenced_code,
    parse_search_replace_blocks,
};
pub use sampler::{PromptContextInput, PromptSampler, RenderedPrompt, SecurityFilter};
pub use templates::{MULTIFILE_EDIT_INSTRUCTIONS, TemplateLibrary};
