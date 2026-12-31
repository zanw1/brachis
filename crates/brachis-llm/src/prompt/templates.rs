//! Built-in prompt templates for OpenEvolve, ShinkaEvolve, GEPA, AdaEvolve, EvoX, EoH, ReEvo, and MCTS-AHD.

use brachis_core::VariationOpKind;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Default OpenEvolve-compatible system prompt for iterative program evolution.
pub const OE_SYSTEM_MESSAGE: &str = "You are an expert software engineer and algorithm designer tasked with iteratively improving a program. Maximize the primary fitness score while preserving correctness, interface contracts, and any immutable regions outside EVOLVE-BLOCK markers. Reason rigorously from evaluation evidence and prior attempts. Never introduce version-suffixed symbol or file names (such as _v1, _v2, V16); always use clean semantic names matching the language's official style.";
/// System prompt addendum describing `FILE: <relative/path>` syntax for multi-file edits.
pub const MULTIFILE_EDIT_INSTRUCTIONS: &str = "When editing multiple files, prefix each modified file with a header line `FILE: <relative/path>` followed by either SEARCH/REPLACE blocks for that file or a fenced code block containing the complete updated file.";
/// System prompt addendum requesting a numbered "Changes Description" summary before edits.
pub const OE_SYSTEM_CHANGES_DESCRIPTION: &str = "Important: Describe your changes in a concise \"Changes Description\" numbered list before emitting code edits so future iterations avoid dead ends.";
/// Default OpenEvolve-compatible system prompt for qualitative LLM-as-Judge code review.
pub const OE_EVALUATOR_SYSTEM_MESSAGE: &str = "You are an expert code reviewer.\nYour job is to analyze the provided code and evaluate it systematically.";
/// Default OpenEvolve-compatible user prompt template for qualitative LLM-as-Judge scoring.
pub const OE_EVALUATION_USER_TEMPLATE: &str = "Evaluate the following code on a scale of 0.0 to 1.0 for the following metrics:\n1. Readability: How easy is the code to read and understand?\n2. Maintainability: How easy would the code be to maintain and modify?\n3. Efficiency: How efficient is the code in terms of time and space complexity?\n\nFor each metric, provide a score between 0.0 and 1.0, where 1.0 is best.\n\nCode to evaluate:\n```python\n{current_program}\n```\n\nReturn your evaluation as a JSON object in the following format, giving each score as a\nsingle number between 0.0 and 1.0 (not a list or a string):\n{{\n    \"readability\": 0.0,\n    \"maintainability\": 0.0,\n    \"efficiency\": 0.0,\n    \"reasoning\": \"[brief explanation of scores]\"\n}}";

/// Default OpenEvolve SEARCH/REPLACE diff user prompt template.
pub const OE_DIFF_USER: &str = "# Current Program Information\n- Fitness: {fitness_score}\n- Feature coordinates: {feature_coords}\n- Focus areas: {improvement_areas}\n\n# Metrics\n{metrics}\n\n{artifacts}\n\n# Program Evolution History\n{evolution_history}\n\n# Inspirations\n{inspirations}\n\n# Insights\n{insights}\n\n# Current Program\n```{language}\n{current_program}\n```\n\n# Task\nSuggest targeted improvements to raise FITNESS SCORE while respecting diversity dimensions: {feature_dimensions}.\nUse exact SEARCH/REPLACE diff blocks (copy SEARCH verbatim with exact indentation):\n\n<<<<<<< SEARCH\n# original code\n=======\n# replacement code\n>>>>>>> REPLACE";

/// Default OpenEvolve full-program rewrite user prompt template.
pub const OE_FULL_REWRITE_USER: &str = "# Current Program Information\n- Fitness: {fitness_score}\n- Feature coordinates: {feature_coords}\n- Focus areas: {improvement_areas}\n\n# Metrics\n{metrics}\n\n{artifacts}\n\n# Program Evolution History\n{evolution_history}\n\n# Inspirations\n{inspirations}\n\n# Insights\n{insights}\n\n# Current Program\n```{language}\n{current_program}\n```\n\n# Task\nRewrite the program to raise FITNESS SCORE while preserving the external interface and diversity dimensions: {feature_dimensions}.\nEmit the complete program inside a single fenced block:\n```{language}\n# rewritten program\n```";

/// ShinkaEvolve 3-stage reflection Step 1 system prompt (per-program summary).
pub const SHINKA_META_STEP1_SYSTEM: &str = "You are an expert programming assistant creating a standalone summary of one evaluated program focusing on implementation, score, and feedback.";
/// ShinkaEvolve 3-stage reflection Step 1 user prompt template.
pub const SHINKA_META_STEP1_USER: &str = "# Program to Analyze\n{individual_program_msg}\n\nUse this exact format:\n**Program Name: [up to 10 words]**\n- **Implementation**: [1-2 sentences]\n- **Performance**: [1 sentence]\n- **Feedback**: [1-2 sentences]";
/// ShinkaEvolve 3-stage reflection Step 2 system prompt (global insight distillation).
pub const SHINKA_META_STEP2_SYSTEM: &str = "You are an expert programming assistant extracting concrete, evidence-backed optimization insights.";
/// ShinkaEvolve 3-stage reflection Step 2 user prompt template.
pub const SHINKA_META_STEP2_USER: &str = "# Individual Program Summaries\n{individual_summaries}\n\n# Previous Global Insights\n{previous_insights}\n\n# Current Best Program\n{best_program_info}\n\nDo NOT suggest changing the evaluator. Analyze under:\n## Successful Algorithmic Patterns\n## Ineffective Approaches\n## Implementation Insights\n## Performance Analysis";
/// ShinkaEvolve 3-stage reflection Step 3 system prompt (actionable recommendation synthesis).
pub const SHINKA_META_STEP3_SYSTEM: &str = "You are an expert programming assistant generating actionable recommendations for future program mutations.";
/// ShinkaEvolve 3-stage reflection Step 3 user prompt template.
pub const SHINKA_META_STEP3_USER: &str = "# Global Insights\n{global_insights}\n\n# Previous Recommendations\n{previous_recommendations}\n\n# Current Best Program\n{best_program_info}\n\nGenerate {max_recommendations} specific, actionable, diverse recommendations numbered 1..{max_recommendations}. Do NOT recommend modifying the evaluator.";

/// ShinkaEvolve semantic novelty judge system prompt.
pub const SHINKA_NOVELTY_SYSTEM: &str = "You are an expert code reviewer deciding whether a proposed program is meaningfully different (ignoring renames, formatting, or comments). Respond with NOVEL or NOT_NOVEL followed by a brief justification.";
/// ShinkaEvolve semantic novelty judge user prompt template.
pub const SHINKA_NOVELTY_USER: &str = "**EXISTING CODE:**\n```{language}\n{existing_code}\n```\n\n**PROPOSED CODE:**\n```{language}\n{proposed_code}\n```\n\nRespond with NOVEL or NOT_NOVEL followed by your reasoning.";

/// GEPA trace-reflective mutation user prompt template.
pub const GEPA_REFLECTION_USER: &str = "Candidate program:\n```{language}\n{current_program}\n```\n\nEvaluation traces, profiler bottlenecks, and feedback:\n```\n{artifacts}\n```\n\nAccumulated insights:\n{insights}\n\nDiagnose concrete failure modes and hotspots from the traces, then emit an improved version inside a single fenced ```{language} block.";

/// EoH initial heuristic (`I1`) user prompt template.
pub const EOH_I1_USER: &str = "{insights}\nCurrent task context:\n{current_program}\n{artifacts}\n\nPropose an initial algorithm/heuristic: briefly name the idea, then emit complete code in a single ```{language} block preserving the interface.";
/// EoH exploration (`E1`) user prompt template generating a structurally distinct algorithm.
pub const EOH_E1_USER: &str = "Reference algorithms:\n{inspirations}\n\nCurrent reference:\n```{language}\n{current_program}\n```\n{artifacts}\n\nCreate a NEW algorithm with a TOTALLY DIFFERENT structure or strategy. Briefly state the new thought, then emit complete code in a single ```{language} block.";
/// EoH common-backbone (`E2`) user prompt template exploiting shared reference ideas.
pub const EOH_E2_USER: &str = "Reference algorithms:\n{inspirations}\n\nCurrent reference:\n```{language}\n{current_program}\n```\n{artifacts}\n\nIdentify the shared backbone IDEA of the references, describe a new form exploiting it, and emit complete code in a single ```{language} block.";
/// EoH structural modification (`M1`) user prompt template.
pub const EOH_M1_USER: &str = "Current algorithm (fitness {fitness_score}):\n```{language}\n{current_program}\n```\n{artifacts}\n\nCreate a structurally MODIFIED version with distinct control flow, data structures, or search strategy. Explain briefly, then emit complete code in a single ```{language} block.";
/// EoH parameter tuning (`M2`) user prompt template.
pub const EOH_M2_USER: &str = "Current algorithm (fitness {fitness_score}):\n```{language}\n{current_program}\n```\n{artifacts}\n\nKeep the high-level algorithm intact; tune key parameters, weights, thresholds, or local rules. Explain briefly, then emit complete code in a single ```{language} block (or exact SEARCH/REPLACE blocks).";
/// EoH simplification (`M3`) user prompt template removing redundant logic.
pub const EOH_M3_USER: &str = "Current algorithm (fitness {fitness_score}):\n```{language}\n{current_program}\n```\n{artifacts}\n\nSIMPLIFY by removing redundant logic or dead complexity while preserving or improving score. Explain briefly, then emit complete code in a single ```{language} block.";

/// ReEvo short-term pairwise contrastive reflection prompt template.
pub const REEVO_SHORT_REFLECTION_USER: &str = "Two algorithms for the same task; the second performs better.\n\n[Worse] (Score: {worse_score})\n{worse_summary}\n\n[Better] (Score: {better_score})\n{better_summary}\n\nOutput only concise contrastive hints (under 40 words) explaining why the better version wins and what to try next.";
/// ReEvo long-term guideline synthesis prompt template.
pub const REEVO_LONG_REFLECTION_USER: &str = "Prior long-term guidelines:\n{previous_insights}\n\nNew short-term hints:\n{short_term_hints}\n\nOutput only updated constructive long-term guidelines (under 80 words).";
/// ReEvo reflection-guided crossover user prompt template.
pub const REEVO_CROSSOVER_USER: &str = "Better parent (fitness {fitness_score}):\n```{language}\n{current_program}\n```\n\nContrasting parent / inspirations:\n{inspirations}\n\nShort-term contrastive reflection:\n{insights}\n{artifacts}\n\nCombine the strengths of both parents guided by the reflection. Emit the improved code inside a single ```{language} block.";

/// MCTS-AHD `S1` tree-path synthesis user prompt template.
pub const MCTS_S1_USER: &str = "Tree-path ancestor algorithms:\n{inspirations}\n\nCurrent node algorithm (fitness {fitness_score}):\n```{language}\n{current_program}\n```\n{artifacts}\n\nSynthesize a NEW algorithm combining the winning ideas along the tree path to exceed every ancestor. Emit complete code inside a single ```{language} block.";
/// MCTS-AHD post-evaluation `ThoughtAlign` user prompt template.
pub const MCTS_THOUGHT_ALIGNMENT_USER: &str = "Align the core algorithmic thought with the evaluated code below (fitness {fitness_score}). Respond in exactly 3 concise sentences covering: (1) core mechanism, (2) concrete code mapping, and (3) observed score/behavior impact.\n\n```{language}\n{current_program}\n```\n{artifacts}";

/// AdaEvolve L3 stagnation-triggered paradigm strategist system prompt.
pub const ADAEVOLVE_L3_PARADIGM_SYSTEM: &str = "You are an expert algorithmic strategist invoked on global stagnation. Propose a genuinely new breakthrough paradigm rather than incremental tweaks.";
/// AdaEvolve L3 breakthrough paradigm JSON user prompt template.
pub const ADAEVOLVE_L3_PARADIGM_USER: &str = "Global search has stagnated.\n- Best score: {best_score}\n- Stagnation steps: {stagnation_steps}\n- Recent summaries:\n{individual_summaries}\n\nReturn a breakthrough paradigm JSON object in a ```json block with keys: idea, description, what_to_optimize, cautions, approach_type.";
/// AdaEvolve L3 injected guidance block formatted into mutation prompts.
pub const ADAEVOLVE_PARADIGM_GUIDANCE_BLOCK: &str = "## BREAKTHROUGH IDEA - IMPLEMENT THIS\n**IDEA:** {idea}\n**HOW TO IMPLEMENT:** {description}\n**TARGET METRIC:** {what_to_optimize}\n**CAUTIONS:** {cautions}\n**APPROACH TYPE:** {approach_type}";

/// EvoX strategy-evolution meta-optimizer system prompt.
pub const EVOX_STRATEGY_MUTATION_SYSTEM: &str = "You are EvoX, a meta-optimizer evolving the search strategy (operator weights, exploration coefficient, and optional Rhai scheduling script) from rolling-window metrics.";
/// EvoX strategy-evolution user prompt template.
pub const EVOX_STRATEGY_MUTATION_USER: &str = "# Current Strategy Policy\n```json\n{current_strategy}\n```\n\n# Rolling Window Metrics\n```json\n{window_metrics}\n```\n\n# Recent Insights\n{insights}\n\nPropose an improved StrategyPolicy JSON inside a ```json block. Keep operator weights non-negative and `exploration_coeff` in [0.05, 5.0].";

/// Stochastic framing prompts sampled when `use_template_stochasticity` is enabled.
pub const STOCHASTIC_FRAMINGS: &[&str] = &[
    "Prioritize algorithmic complexity improvements and tighter inner loops.",
    "Look for wasted work, redundant allocations, or cache-unfriendly access patterns.",
    "Reformulate using a cleaner invariant, pruning rule, or exact algebraic identity.",
    "Inspect edge cases and worst-case inputs revealed by traces before editing hot paths.",
    "Balance proven exploitation with one bold structural simplification.",
];

/// Prompt template registry supporting optional `.txt`/`.md` overrides from `template_dir`.
#[derive(Debug, Clone, Default)]
pub struct TemplateLibrary {
    overrides: BTreeMap<String, String>,
}

impl TemplateLibrary {
    /// Creates a library using only built-in compiled templates.
    #[must_use]
    pub fn built_in() -> Self {
        Self::default()
    }

    /// Loads optional `.txt` / `.md` override files from `dir` (keyed by file stem).
    #[must_use]
    pub fn with_override_dir(dir: &Path) -> Self {
        let mut lib = Self::built_in();
        if let Ok(entries) = fs::read_dir(dir) {
            for p in entries.flatten().map(|e| e.path()) {
                if matches!(p.extension().and_then(|e| e.to_str()), Some("txt" | "md"))
                    && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                    && let Ok(content) = fs::read_to_string(&p)
                {
                    lib.overrides.insert(stem.to_owned(), content);
                }
            }
        }
        lib
    }

    /// Explicitly inserts an override template by logical name.
    pub fn insert_override(&mut self, key: impl Into<String>, template: impl Into<String>) {
        self.overrides.insert(key.into(), template.into());
    }

    /// Returns the system message template, honoring overrides.
    #[must_use]
    pub fn system_message(&self, with_changes_description: bool) -> String {
        let base = self
            .overrides
            .get("system_message")
            .map_or(OE_SYSTEM_MESSAGE, String::as_str);
        if with_changes_description {
            let suffix = self
                .overrides
                .get("system_message_changes_description")
                .map_or(OE_SYSTEM_CHANGES_DESCRIPTION, String::as_str);
            format!("{base}\n\n{suffix}")
        } else {
            base.to_owned()
        }
    }

    /// Returns `true` when `key` was loaded from an override directory or explicitly inserted.
    #[must_use]
    pub fn has_override(&self, key: &str) -> bool {
        self.overrides.contains_key(key)
    }

    /// Resolves an optional configured system message, expanding known template names such as
    /// `"system_message"` or `"evaluator_system_message"` instead of emitting them literally.
    #[must_use]
    pub fn resolve_system_message(
        &self,
        configured: Option<&str>,
        with_changes_description: bool,
    ) -> String {
        let Some(raw) = configured else {
            return self.system_message(with_changes_description);
        };
        let key = raw.trim();
        if key == "system_message" {
            return self.system_message(with_changes_description);
        }
        if let Some(resolved) = self.named(key) {
            return resolved.to_owned();
        }
        raw.to_owned()
    }

    /// Returns the user prompt template matching `op` and `diff_based` mode.
    #[must_use]
    pub fn user_template(&self, op: VariationOpKind, diff_based: bool) -> &str {
        let (key, default) = match op {
            VariationOpKind::Diff => {
                if diff_based {
                    ("diff_user", OE_DIFF_USER)
                } else {
                    ("full_rewrite_user", OE_FULL_REWRITE_USER)
                }
            }
            VariationOpKind::FullRewrite => ("full_rewrite_user", OE_FULL_REWRITE_USER),
            VariationOpKind::Reflection | VariationOpKind::GepaMerge => {
                ("gepa_reflection_user", GEPA_REFLECTION_USER)
            }
            VariationOpKind::Seed => ("eoh_i1_user", EOH_I1_USER),
            VariationOpKind::E1Explore => ("eoh_e1_user", EOH_E1_USER),
            VariationOpKind::E2Common => ("eoh_e2_user", EOH_E2_USER),
            VariationOpKind::M1Modify => ("eoh_m1_user", EOH_M1_USER),
            VariationOpKind::M2Parameter => ("eoh_m2_user", EOH_M2_USER),
            VariationOpKind::M3Simplify => ("eoh_m3_user", EOH_M3_USER),
            VariationOpKind::ReEvoShort
            | VariationOpKind::ReEvoLong
            | VariationOpKind::Crossover => ("reevo_crossover_user", REEVO_CROSSOVER_USER),
            VariationOpKind::MctsExpand => ("mcts_s1_user", MCTS_S1_USER),
            VariationOpKind::Merge3Way | VariationOpKind::TpeSample | VariationOpKind::Manual => {
                if diff_based {
                    ("diff_user", OE_DIFF_USER)
                } else {
                    ("full_rewrite_user", OE_FULL_REWRITE_USER)
                }
            }
        };
        self.overrides.get(key).map_or(default, String::as_str)
    }

    /// Looks up a named template directly, returning `None` if unrecognized.
    #[must_use]
    pub fn named(&self, name: &str) -> Option<&str> {
        if let Some(custom) = self.overrides.get(name) {
            return Some(custom.as_str());
        }
        Some(match name {
            "system_message" => OE_SYSTEM_MESSAGE,
            "system_message_changes_description" | "changes_description" => {
                OE_SYSTEM_CHANGES_DESCRIPTION
            }
            "evaluator_system_message" => OE_EVALUATOR_SYSTEM_MESSAGE,
            "evaluation" => OE_EVALUATION_USER_TEMPLATE,
            "diff_user" => OE_DIFF_USER,
            "full_rewrite_user" => OE_FULL_REWRITE_USER,
            "shinka_meta_step1_system" => SHINKA_META_STEP1_SYSTEM,
            "shinka_meta_step1_user" => SHINKA_META_STEP1_USER,
            "shinka_meta_step2_system" => SHINKA_META_STEP2_SYSTEM,
            "shinka_meta_step2_user" => SHINKA_META_STEP2_USER,
            "shinka_meta_step3_system" => SHINKA_META_STEP3_SYSTEM,
            "shinka_meta_step3_user" => SHINKA_META_STEP3_USER,
            "shinka_novelty_system" => SHINKA_NOVELTY_SYSTEM,
            "shinka_novelty_user" => SHINKA_NOVELTY_USER,
            "gepa_reflection_user" => GEPA_REFLECTION_USER,
            "eoh_i1_user" => EOH_I1_USER,
            "eoh_e1_user" => EOH_E1_USER,
            "eoh_e2_user" => EOH_E2_USER,
            "eoh_m1_user" => EOH_M1_USER,
            "eoh_m2_user" => EOH_M2_USER,
            "eoh_m3_user" => EOH_M3_USER,
            "reevo_short_reflection_user" => REEVO_SHORT_REFLECTION_USER,
            "reevo_long_reflection_user" => REEVO_LONG_REFLECTION_USER,
            "reevo_crossover_user" => REEVO_CROSSOVER_USER,
            "mcts_s1_user" => MCTS_S1_USER,
            "mcts_thought_alignment_user" => MCTS_THOUGHT_ALIGNMENT_USER,
            "adaevolve_l3_system" => ADAEVOLVE_L3_PARADIGM_SYSTEM,
            "adaevolve_l3_user" => ADAEVOLVE_L3_PARADIGM_USER,
            "adaevolve_paradigm_block" => ADAEVOLVE_PARADIGM_GUIDANCE_BLOCK,
            "evox_strategy_system" => EVOX_STRATEGY_MUTATION_SYSTEM,
            "evox_strategy_user" => EVOX_STRATEGY_MUTATION_USER,
            _ => return None,
        })
    }
}

/// Placeholder renderer replacing `{key}` tokens without panicking on unknown braces.
#[must_use]
pub fn render_template(template: &str, vars: &[(&str, &str)]) -> String {
    vars.iter().fold(template.to_owned(), |acc, (k, v)| {
        acc.replace(&format!("{{{k}}}"), v)
    })
}
