//! OpenEvolve-compatible LLM-as-Judge implementation backed by [`EnsembleProvider`].

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use brachis_core::eval::{
    BUILTIN_LLM_SCORE_BOUNDS, LlmFeedbackJudge, LlmJudgeOutput, aggregate_judge_responses,
    strip_python_comments,
};
use brachis_core::{EvaluatorConfig, PromptConfig, Result};
use tracing::warn;

use crate::prompt::templates::TemplateLibrary;
pub use crate::prompt::templates::{OE_EVALUATION_USER_TEMPLATE, OE_EVALUATOR_SYSTEM_MESSAGE};
use crate::traits::{EnsembleProvider, LlmProvider, LlmRequest};

/// Qualitative code-review judge dispatching sequentially across all positive-weight ensemble models.
pub struct ProviderLlmJudge {
    ensemble: Arc<EnsembleProvider>,
    system_message: String,
    user_template: String,
    is_custom_template: bool,
    score_bounds: Option<(f64, f64)>,
    strip_comments: bool,
}

impl ProviderLlmJudge {
    /// Creates a judge using OpenEvolve's built-in evaluator system and user templates.
    #[must_use]
    pub fn new(ensemble: Arc<EnsembleProvider>) -> Self {
        Self {
            ensemble,
            system_message: OE_EVALUATOR_SYSTEM_MESSAGE.to_owned(),
            user_template: OE_EVALUATION_USER_TEMPLATE.to_owned(),
            is_custom_template: false,
            score_bounds: None,
            strip_comments: false,
        }
    }

    /// Constructs a judge configured from `PromptConfig` and `EvaluatorConfig`.
    #[must_use]
    pub fn from_configs(
        ensemble: Arc<EnsembleProvider>,
        prompt_cfg: &PromptConfig,
        eval_cfg: &EvaluatorConfig,
    ) -> Self {
        let templates = prompt_cfg.template_dir.as_deref().map_or_else(
            TemplateLibrary::built_in,
            TemplateLibrary::with_override_dir,
        );
        let system_message = match prompt_cfg.evaluator_system_message.as_deref() {
            Some(raw) => templates.resolve_system_message(Some(raw), false),
            None => templates
                .named("evaluator_system_message")
                .unwrap_or(OE_EVALUATOR_SYSTEM_MESSAGE)
                .to_owned(),
        };
        let is_custom_template = templates.has_override("evaluation");
        let user_template = templates
            .named("evaluation")
            .unwrap_or(OE_EVALUATION_USER_TEMPLATE)
            .to_owned();
        let score_bounds = eval_cfg.llm_score_bounds.map(|[lo, hi]| (lo, hi));
        Self {
            ensemble,
            system_message,
            user_template,
            is_custom_template,
            score_bounds,
            strip_comments: eval_cfg.llm_feedback_strip_comments,
        }
    }

    /// Applies `evaluator_system_message.txt` and `evaluation.txt` overrides from `dir` when present.
    #[must_use]
    pub fn with_template_dir(mut self, dir: &Path) -> Self {
        let templates = TemplateLibrary::with_override_dir(dir);
        if templates.has_override("evaluator_system_message")
            && let Some(sys) = templates.named("evaluator_system_message")
        {
            self.system_message = sys.to_owned();
        }
        if templates.has_override("evaluation")
            && let Some(tpl) = templates.named("evaluation")
        {
            self.user_template = tpl.to_owned();
            self.is_custom_template = true;
        }
        self
    }

    /// Overrides the judge system prompt (resolving known template names).
    #[must_use]
    pub fn with_system_message(mut self, message: impl Into<String>) -> Self {
        let raw = message.into();
        self.system_message = TemplateLibrary::built_in().resolve_system_message(Some(&raw), false);
        self
    }

    /// Overrides the evaluation user prompt template and whether it is a custom schema.
    #[must_use]
    pub fn with_user_template(mut self, template: impl Into<String>, is_custom: bool) -> Self {
        self.user_template = template.into();
        self.is_custom_template = is_custom;
        self
    }

    /// Configures explicit `[min, max]` score bounds for parsed numeric judge metrics.
    #[must_use]
    pub fn with_score_bounds(mut self, bounds: Option<(f64, f64)>) -> Self {
        self.score_bounds = bounds;
        self
    }

    /// Enables or disables comment/docstring stripping for `.py` inputs before judging.
    #[must_use]
    pub fn with_strip_comments(mut self, strip: bool) -> Self {
        self.strip_comments = strip;
        self
    }
}

/// Formats `{current_program}` and unescapes Python-style `{{`/`}}` braces in a single pass
/// so braces inside `code` are never modified.
fn format_evaluation_prompt(template: &str, code: &str) -> String {
    const PLACEHOLDER: &str = "{current_program}";
    let mut out = String::with_capacity(template.len() + code.len());
    let mut rest = template;
    while !rest.is_empty() {
        if let Some(tail) = rest.strip_prefix(PLACEHOLDER) {
            out.push_str(code);
            rest = tail;
        } else if let Some(tail) = rest.strip_prefix("{{") {
            out.push('{');
            rest = tail;
        } else if let Some(tail) = rest.strip_prefix("}}") {
            out.push('}');
            rest = tail;
        } else if let Some(ch) = rest.chars().next() {
            out.push(ch);
            rest = &rest[ch.len_utf8()..];
        }
    }
    out
}

#[async_trait]
impl LlmFeedbackJudge for ProviderLlmJudge {
    async fn evaluate_code(
        &self,
        code: &str,
        program_suffix: &str,
        _feature_dimensions: &[String],
    ) -> Result<LlmJudgeOutput> {
        let prepared = if self.strip_comments && program_suffix.eq_ignore_ascii_case(".py") {
            strip_python_comments(code)
        } else {
            code.to_owned()
        };
        let prompt = format_evaluation_prompt(&self.user_template, &prepared);
        let req = LlmRequest::single_turn(
            self.ensemble.default_model(),
            Some(self.system_message.clone()),
            prompt,
        );
        let results = self.ensemble.generate_all(&req).await;
        if results.is_empty() {
            return Ok(LlmJudgeOutput::default());
        }

        let mut owned: Vec<(f64, Option<String>)> = Vec::with_capacity(results.len());
        let mut successes = 0usize;
        let mut first_err = None;
        for (weight, res) in results {
            match res {
                Ok(resp) => {
                    successes += 1;
                    owned.push((weight, Some(resp.text)));
                }
                Err(err) => {
                    warn!(weight, error = %err, "LLM feedback judge model call failed");
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    owned.push((weight, None));
                }
            }
        }
        if successes == 0
            && let Some(err) = first_err
        {
            return Err(err);
        }

        let borrowed: Vec<(f64, Option<&str>)> =
            owned.iter().map(|(w, s)| (*w, s.as_deref())).collect();
        let bounds = self
            .score_bounds
            .or_else(|| (!self.is_custom_template).then_some(BUILTIN_LLM_SCORE_BOUNDS));
        Ok(aggregate_judge_responses(&borrowed, bounds))
    }
}
