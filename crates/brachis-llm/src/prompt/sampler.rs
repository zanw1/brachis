//! Prompt assembly with UTF-8-safe artifact capping, secret redaction, multi-file context,
//! diagnostic task-ticket sections, profiler hotspots, and stochasticity.

use brachis_core::eval::profiler::ProfileSummary;
use brachis_core::{EvalEvidence, InsightSnapshot, Program, PromptConfig, SelectionPlan};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::prompt::templates::{
    ADAEVOLVE_PARADIGM_GUIDANCE_BLOCK, MULTIFILE_EDIT_INSTRUCTIONS, STOCHASTIC_FRAMINGS,
    TemplateLibrary, render_template,
};

/// Final system + user prompt pair emitted by [`PromptSampler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    pub system_message: String,
    pub user_message: String,
    pub template_variant: usize,
}

/// Typed context bundle passed to [`PromptSampler::build_prompt`].
#[derive(Debug, Clone, Copy)]
pub struct PromptContextInput<'a> {
    pub plan: &'a SelectionPlan,
    pub parent: Option<&'a Program>,
    pub inspirations: &'a [&'a Program],
    pub evidence: Option<&'a EvalEvidence>,
    pub insights: Option<&'a InsightSnapshot>,
    pub config: &'a PromptConfig,
    pub error_feedback: Option<&'a str>,
    pub iteration_nonce: u64,
}

/// Security filter stripping ANSI escapes and redacting credentials before LLM dispatch.
#[derive(Debug, Clone, Default)]
pub struct SecurityFilter;

impl SecurityFilter {
    /// Strips ANSI CSI escape sequences and redacts common secret patterns.
    #[must_use]
    pub fn redact(input: &str) -> String {
        let mut out = strip_ansi(input);
        for prefix in [
            "sk-ant-",
            "sk-proj-",
            "sk-",
            "ghp_",
            "gho_",
            "ghs_",
            "github_pat_",
            "xoxb-",
            "xoxp-",
            "AIza",
            "AKIA",
        ] {
            out = redact_token_prefix(&out, prefix);
        }
        redact_long_opaque_tokens(&redact_secret_env_lines(&redact_bearer(&out)))
    }

    /// Truncates `input` safely to at most `max_bytes` on a UTF-8 char boundary.
    #[must_use]
    pub fn cap_bytes(input: &str, max_bytes: usize) -> String {
        if input.len() <= max_bytes {
            return input.to_owned();
        }
        let mut end = max_bytes;
        while end > 0 && !input.is_char_boundary(end) {
            end -= 1;
        }
        format!(
            "{}...\n[truncated {} bytes]",
            &input[..end],
            input.len().saturating_sub(end)
        )
    }
}

fn redact_token_prefix(input: &str, prefix: &str) -> String {
    let (mut out, mut rest) = (String::with_capacity(input.len()), input);
    while let Some(idx) = rest.find(prefix) {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + prefix.len()..];
        let len = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            .count();
        if len >= 12 {
            out.push_str("[REDACTED_SECRET]");
            rest = &after[len..];
        } else {
            out.push_str(prefix);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn redact_bearer(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for line in input.split_inclusive('\n') {
        if let Some(pos) = line.to_ascii_lowercase().find("bearer ") {
            let start = pos + 7;
            let len = line[start..]
                .bytes()
                .take_while(|b| {
                    b.is_ascii_alphanumeric()
                        || matches!(b, b'.' | b'_' | b'-' | b'+' | b'/' | b'=')
                })
                .count();
            if len >= 12 {
                out.push_str(&line[..start]);
                out.push_str("[REDACTED_TOKEN]");
                out.push_str(&line[start + len..]);
                continue;
            }
        }
        out.push_str(line);
    }
    out
}

fn redact_secret_env_lines(input: &str) -> String {
    const KEYS: &[&str] = &[
        "api_key",
        "apikey",
        "secret",
        "access_token",
        "auth_token",
        "password",
        "private_key",
    ];
    let mut out = String::with_capacity(input.len());
    for line in input.split_inclusive('\n') {
        let low = line.to_ascii_lowercase();
        if KEYS.iter().any(|k| low.contains(k))
            && let Some(eq) = line.find('=').or_else(|| line.find(':'))
        {
            let trimmed = line[eq + 1..].trim().trim_end_matches([',', ';']);
            let is_type = trimmed.starts_with("Option<")
                || trimmed.starts_with("Vec<")
                || trimmed.starts_with('&')
                || matches!(
                    trimmed,
                    "String" | "str" | "None" | "null" | "bool" | "Optional[str]"
                );
            if !is_type && trimmed.len() >= 10 && !trimmed.contains("[REDACTED") {
                out.push_str(&line[..=eq]);
                out.push_str(" [REDACTED_SECRET]");
                if line.ends_with('\n') {
                    out.push('\n');
                }
                continue;
            }
        }
        out.push_str(line);
    }
    out
}

fn strip_ansi(input: &str) -> String {
    let (mut out, mut chars) = (String::with_capacity(input.len()), input.chars().peekable());
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for sc in chars.by_ref() {
                if sc.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn redact_long_opaque_tokens(input: &str) -> String {
    let (mut out, mut tok) = (String::with_capacity(input.len()), String::new());
    let flush = |buf: &mut String, dst: &mut String| {
        let opaque = buf.len() >= 32
            && !buf.contains(['/', '.'])
            && buf.chars().any(|c| c.is_ascii_uppercase())
            && buf.chars().any(|c| c.is_ascii_lowercase())
            && buf.chars().any(|c| c.is_ascii_digit())
            && buf
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        dst.push_str(if opaque {
            "[REDACTED_TOKEN]"
        } else {
            buf.as_str()
        });
        buf.clear();
    };
    for c in input.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            tok.push(c);
        } else {
            if !tok.is_empty() {
                flush(&mut tok, &mut out);
            }
            out.push(c);
        }
    }
    if !tok.is_empty() {
        flush(&mut tok, &mut out);
    }
    out
}

/// Builds complete prompts from [`SelectionPlan`], [`EvalEvidence`], [`InsightSnapshot`], and [`PromptConfig`].
#[derive(Debug, Clone)]
pub struct PromptSampler {
    templates: TemplateLibrary,
    max_artifact_bytes: usize,
    include_artifacts: bool,
    artifact_security_filter: bool,
    num_top_programs: usize,
    feature_dimensions: Vec<String>,
    seed: u64,
    include_changes_description: bool,
}

impl PromptSampler {
    /// Creates a new [`PromptSampler`] honoring `config` template overrides and artifact/history settings.
    #[must_use]
    pub fn new(config: &PromptConfig, feature_dimensions: Vec<String>, seed: u64) -> Self {
        let templates = config.template_dir.as_deref().map_or_else(
            TemplateLibrary::built_in,
            TemplateLibrary::with_override_dir,
        );
        Self {
            templates,
            max_artifact_bytes: config.max_artifact_bytes.max(128),
            include_artifacts: config.include_artifacts,
            artifact_security_filter: config.artifact_security_filter,
            num_top_programs: config.num_top_programs,
            feature_dimensions,
            seed,
            include_changes_description: true,
        }
    }

    /// Applies artifact and history controls from `config`.
    #[must_use]
    pub fn with_prompt_config(mut self, config: &PromptConfig) -> Self {
        self.max_artifact_bytes = config.max_artifact_bytes.max(128);
        self.include_artifacts = config.include_artifacts;
        self.artifact_security_filter = config.artifact_security_filter;
        self.num_top_programs = config.num_top_programs;
        self
    }

    /// Sets the maximum byte budget allocated to evaluation artifacts/traces.
    #[must_use]
    pub fn with_max_artifact_bytes(mut self, max_bytes: usize) -> Self {
        self.max_artifact_bytes = max_bytes.max(128);
        self
    }

    /// Enables or disables inclusion of evaluation artifacts in rendered prompts.
    #[must_use]
    pub fn with_include_artifacts(mut self, enabled: bool) -> Self {
        self.include_artifacts = enabled;
        self
    }

    /// Enables or disables ANSI stripping and secret redaction on evaluation artifacts.
    #[must_use]
    pub fn with_artifact_security_filter(mut self, enabled: bool) -> Self {
        self.artifact_security_filter = enabled;
        self
    }

    /// Sets the number of top reference programs listed in evolution history.
    #[must_use]
    pub fn with_num_top_programs(mut self, count: usize) -> Self {
        self.num_top_programs = count;
        self
    }

    /// Toggles the OpenEvolve "Changes Description" instruction suffix.
    #[must_use]
    pub fn with_changes_description(mut self, enabled: bool) -> Self {
        self.include_changes_description = enabled;
        self
    }

    /// Builds a redacted, size-bounded prompt for one candidate variation step.
    #[must_use]
    pub fn build_prompt(&self, input: PromptContextInput<'_>) -> RenderedPrompt {
        let PromptContextInput {
            plan,
            parent,
            inspirations,
            evidence,
            insights,
            config,
            error_feedback,
            iteration_nonce,
        } = input;

        let with_changes = self.include_changes_description && config.diff_based_evolution;
        let mut system_message = self
            .templates
            .resolve_system_message(config.system_message.as_deref(), with_changes);
        if parent.is_some_and(|p| p.candidate_files.len() > 1) {
            system_message.push_str("\n\n");
            system_message.push_str(MULTIFILE_EDIT_INSTRUCTIONS);
        }
        let mut template_variant = 0usize;
        if config.use_template_stochasticity && !STOCHASTIC_FRAMINGS.is_empty() {
            let mut rng = ChaCha8Rng::seed_from_u64(
                self.seed
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(iteration_nonce),
            );
            template_variant = rng.random_range(0..STOCHASTIC_FRAMINGS.len());
            system_message.push_str("\n\nFocus framing: ");
            system_message.push_str(STOCHASTIC_FRAMINGS[template_variant]);
        }

        let language = parent.map_or("python", |p| p.language.as_str());
        let parent_code = format_parent_program(parent, config);
        let fitness_score = parent
            .and_then(prog_score)
            .map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
        let metrics_str = format_metrics(parent);
        let feature_coords = parent.filter(|p| !p.features.is_empty()).map_or_else(
            || "none".to_owned(),
            |p| {
                p.features
                    .iter()
                    .map(|(k, v)| format!("{k}={v:.4}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            },
        );
        let feature_dimensions = if self.feature_dimensions.is_empty() {
            "score, complexity".to_owned()
        } else {
            self.feature_dimensions.join(", ")
        };
        let include_artifacts = self.include_artifacts && config.include_artifacts;
        let filter_artifacts = self.artifact_security_filter && config.artifact_security_filter;
        let artifacts = if include_artifacts {
            format_evidence_with_filter(evidence, self.max_artifact_bytes, filter_artifacts)
        } else {
            String::new()
        };
        let insp_limit = config.num_inspirations.unwrap_or_else(|| {
            self.num_top_programs
                .saturating_add(config.num_diverse_programs)
        });
        let template = self
            .templates
            .user_template(plan.variation_op, config.diff_based_evolution);
        let max_code_cap = if config.max_code_length == 0 {
            60_000
        } else {
            config.max_code_length
        };
        let mut user_message = render_template(
            template,
            &[
                ("fitness_score", &fitness_score),
                ("metrics", &metrics_str),
                ("feature_coords", &feature_coords),
                (
                    "improvement_areas",
                    &build_improvement_areas(parent, evidence, plan),
                ),
                ("artifacts", &artifacts),
                (
                    "evolution_history",
                    &format_history(
                        parent,
                        inspirations,
                        self.max_artifact_bytes / 2,
                        self.num_top_programs,
                    ),
                ),
                (
                    "inspirations",
                    &format_inspirations(inspirations, insp_limit, max_code_cap / 3),
                ),
                ("insights", &format_insights(insights, plan)),
                ("language", language),
                ("current_program", &parent_code),
                ("feature_dimensions", &feature_dimensions),
            ],
        );

        append_diagnostic_sections(&mut user_message, plan, config.num_previous_attempts);

        if let Some(p) = plan.prompt_context.get("paradigm") {
            let g = |k, d| p.get(k).and_then(|v| v.as_str()).unwrap_or(d);
            let block = render_template(
                ADAEVOLVE_PARADIGM_GUIDANCE_BLOCK,
                &[
                    ("idea", g("idea", "N/A")),
                    ("description", g("description", "N/A")),
                    ("what_to_optimize", g("what_to_optimize", "primary_score")),
                    ("cautions", g("cautions", "preserve invariants")),
                    ("approach_type", g("approach_type", "hybrid")),
                ],
            );
            user_message.push_str("\n\n");
            user_message.push_str(&SecurityFilter::redact(&block));
        }
        if let Some(err) = error_feedback.filter(|e| !e.trim().is_empty()) {
            user_message.push_str("\n\n# Previous Attempt Error (Fix This)\n");
            user_message.push_str(&SecurityFilter::cap_bytes(
                &SecurityFilter::redact(err),
                2_000,
            ));
        }
        RenderedPrompt {
            system_message,
            user_message,
            template_variant,
        }
    }
}

fn format_parent_program(parent: Option<&Program>, config: &PromptConfig) -> String {
    let Some(p) = parent else {
        return String::new();
    };
    if p.candidate_files.len() > 1 {
        let mut sections = Vec::with_capacity(p.candidate_files.len());
        for (path, content) in &p.candidate_files {
            let redacted = SecurityFilter::redact(content);
            sections.push(format!("=== FILE: {path} ===\n{redacted}"));
        }
        let joined = sections.join("\n\n");
        if config.diff_based_evolution || config.max_code_length == 0 {
            joined
        } else {
            SecurityFilter::cap_bytes(&joined, config.max_code_length)
        }
    } else {
        let redacted = SecurityFilter::redact(&p.code);
        if config.diff_based_evolution || config.max_code_length == 0 {
            redacted
        } else {
            SecurityFilter::cap_bytes(&redacted, config.max_code_length)
        }
    }
}

fn append_diagnostic_sections(
    user_message: &mut String,
    plan: &SelectionPlan,
    num_previous_attempts: usize,
) {
    if plan.heterogeneous_genesis {
        user_message.push_str(
            "\n\n# Heterogeneous Island Genesis\nThis island is exploring a brand-new evolutionary lineage. Propose a structurally distinct algorithmic approach rather than a minor parameter tweak.",
        );
    }
    if let Some(dir) = plan.prompt_context.get("search_mode_directive") {
        let mode = dir
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("local_tune");
        let reason = dir.get("reason").and_then(|v| v.as_str()).unwrap_or("");
        let target = dir.get("target_bottleneck").and_then(|v| v.as_str());
        user_message.push_str(&format!("\n\n# Search Mode Directive\n- Mode: `{mode}`\n"));
        if !reason.is_empty() {
            user_message.push_str(&format!("- Reason: {}\n", SecurityFilter::redact(reason)));
        }
        if let Some(tb) = target {
            user_message.push_str(&format!("- Target bottleneck: `{tb}`\n"));
        }
        if mode == "architectural_pivot" {
            user_message.push_str(
                "- Requirement: Make a genuine structural/algorithmic change (literal-only constant tweaks will be rejected).\n",
            );
        }
    }
    if let Some(items) = plan
        .prompt_context
        .get("bottleneck_attribution")
        .and_then(|v| v.as_array())
        && !items.is_empty()
    {
        user_message.push_str("\n\n# Amdahl Bottleneck Attribution\n");
        for item in items.iter().take(5) {
            let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("phase");
            let ms = item.get("ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let pct = item.get("pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
            user_message.push_str(&format!("- `{name}`: {ms:.2}ms ({pct:.1}%)\n"));
        }
    }
    if let Some(dead) = plan
        .prompt_context
        .get("dead_ends")
        .and_then(|v| v.as_array())
        && !dead.is_empty()
    {
        user_message.push_str("\n\n# Refuted Paradigms (DO NOT REPEAT)\n");
        for item in dead.iter().take(5) {
            let name = item
                .get("paradigm")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let reason = item
                .get("failure_reason")
                .and_then(|v| v.as_str())
                .or_else(|| item.get("hypothesis").and_then(|v| v.as_str()))
                .unwrap_or("refuted");
            user_message.push_str(&format!(
                "- `{name}`: {}\n",
                SecurityFilter::cap_bytes(&SecurityFilter::redact(reason), 240)
            ));
        }
    }
    if let Some(fails) = plan
        .prompt_context
        .get("recent_failures")
        .and_then(|v| v.as_array())
        && !fails.is_empty()
        && num_previous_attempts > 0
    {
        user_message.push_str("\n\n# Recent Failed/Rejected Attempts\n");
        for item in fails.iter().take(num_previous_attempts) {
            let para = item
                .get("paradigm")
                .and_then(|v| v.as_str())
                .unwrap_or("unnamed");
            let err = item
                .get("error_excerpt")
                .and_then(|v| v.as_str())
                .unwrap_or("rejected");
            user_message.push_str(&format!(
                "- `{para}`: {}\n",
                SecurityFilter::cap_bytes(&SecurityFilter::redact(err), 240)
            ));
        }
    }
    if let Some(pair) = plan.prompt_context.get("specialist_pair")
        && pair.is_object()
    {
        let p_wins = pair
            .get("primary_wins")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        let s_wins = pair
            .get("secondary_wins")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        user_message.push_str(&format!(
            "\n\n# Disjoint Specialist Merge Target\nCombine primary wins ([{p_wins}]) with secondary wins ([{s_wins}]).\n"
        ));
    }
    if plan
        .prompt_context
        .get("ticket_phase")
        .and_then(|v| v.as_str())
        == Some("ideation")
    {
        user_message.push_str(
            "\n\n# PlanSearch Ideation Phase\nFormulate at least 3 distinct first-order mathematical/VM observations before committing to a structural code change; avoid literal-only constant tweaks.\n",
        );
    }
    if let Some(sketch) = plan.prompt_context.get("bound_sketch")
        && sketch.is_object()
    {
        let sid = sketch
            .get("sketch_id")
            .and_then(|v| v.as_str())
            .unwrap_or("sketch");
        let combined = sketch
            .get("combined_plan")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !combined.is_empty() {
            user_message.push_str(&format!(
                "\n\n# Bound Composite Sketch (`{sid}`)\n{}\n",
                SecurityFilter::cap_bytes(&SecurityFilter::redact(combined), 600)
            ));
        }
    }
    if plan
        .prompt_context
        .get("bytecode_quotas_active")
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        user_message.push_str(
            "\n\n# Micro-Kernel Bytecode Quotas Active\nKeep hot functions within `co_nlocals <= 16` and avoid `LOAD_FAST_CHECK` / unnecessary compile tax.\n",
        );
    }
    if plan
        .prompt_context
        .get("supernet_tier")
        .and_then(|v| v.as_str())
        == Some("concept_discovery")
    {
        user_message.push_str(
            "\n\n# Concept Discovery Semantic Delta Required\nOutput a single `SEMANTIC_DELTA:` line containing a valid JSON object describing the real mechanism shift (no placeholder labels):\nSEMANTIC_DELTA: {\"from_mechanism\":\"...\",\"to_mechanism\":\"...\",\"algebraic_invariant\":\"...\"}\n",
        );
    }
    if plan
        .prompt_context
        .get("enforce_change_manifest")
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        user_message.push_str(
            "\n\n# AHE Change Manifest Required\nInclude a `CHANGE_MANIFEST:` JSON object with `target_phase_or_cluster`, `predicted_metric`, `predicted_direction` (`decrease`|`increase`), `min_expected_delta_pct`, and `causal_mechanism` (>= 8 chars).\n",
        );
    }
    if let Some(directive) = plan
        .prompt_context
        .get("operator_directive")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        user_message.push_str(&format!(
            "\n\n# Supernet Operator Directive\n{}\n",
            SecurityFilter::cap_bytes(&SecurityFilter::redact(directive), 360)
        ));
    }
    if let Some(prof) = plan
        .prompt_context
        .get("profile_task_summary")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        user_message.push_str(&format!(
            "\n\n# Task Profile Summary\n{}\n",
            SecurityFilter::cap_bytes(&SecurityFilter::redact(prof), 360)
        ));
    }
    if let Some(cegis) = plan
        .prompt_context
        .get("counterexample_summary")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        user_message.push_str(&format!(
            "\n\n# Adversarial Counterexample Archive\n{}\n",
            SecurityFilter::cap_bytes(&SecurityFilter::redact(cegis), 420)
        ));
    }
    if let Some(tpe) = plan
        .prompt_context
        .get("tpe_hint")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        user_message.push_str(&format!(
            "\n\n# Parametric TPE Suggestion\n{}\n",
            SecurityFilter::cap_bytes(&SecurityFilter::redact(tpe), 360)
        ));
    }
    if let Some(conv) = plan
        .prompt_context
        .get("convergence_check")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        user_message.push_str(&format!(
            "\n\n# Convergence Check\n{}\n",
            SecurityFilter::cap_bytes(&SecurityFilter::redact(conv), 240)
        ));
    }
    if let Some(asg) = plan
        .prompt_context
        .get("asg_minimal")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        user_message.push_str(&format!(
            "\n\n# Trace Automaton Digest\n{}\n",
            SecurityFilter::cap_bytes(&SecurityFilter::redact(asg), 240)
        ));
    }
    if let Some(hint) = plan
        .prompt_context
        .get("aegraph_hint")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        user_message.push_str(&format!(
            "\n\n# Aegraph / EqSat Hint\n{}\n",
            SecurityFilter::cap_bytes(&SecurityFilter::redact(hint), 420)
        ));
    }
    if let Some(hint) = plan
        .prompt_context
        .get("autofolio_hint")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        user_message.push_str(&format!(
            "\n\n# AutoFolio Dispatcher Summary\n{}\n",
            SecurityFilter::cap_bytes(&SecurityFilter::redact(hint), 520)
        ));
    }
    if let Some(recs) = plan
        .prompt_context
        .get("dream_candidates")
        .and_then(|v| v.as_array())
        && !recs.is_empty()
    {
        user_message.push_str("\n\n# Dream-RSI Direction Guidance\n");
        for rec in recs.iter().take(3) {
            let origin = rec.get("origin").and_then(|v| v.as_str()).unwrap_or("new");
            let instr = rec
                .get("instruction")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !instr.is_empty() {
                user_message.push_str(&format!(
                    "- [{origin}] {}\n",
                    SecurityFilter::cap_bytes(&SecurityFilter::redact(instr), 260)
                ));
            }
        }
    }
}

fn prog_score(p: &Program) -> Option<f64> {
    p.eval_report
        .as_ref()
        .and_then(|r| r.primary_score)
        .or_else(|| p.metrics.get("combined_score").copied())
}

fn format_metrics(parent: Option<&Program>) -> String {
    let Some(p) = parent else {
        return "(none)".to_owned();
    };
    if p.metrics.is_empty() {
        return "(none)".to_owned();
    }
    p.metrics
        .iter()
        .map(|(k, v)| format!("{k}: {v:.6}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn build_improvement_areas(
    parent: Option<&Program>,
    evidence: Option<&EvalEvidence>,
    plan: &SelectionPlan,
) -> String {
    let mut areas = Vec::new();
    if evidence.is_some_and(|ev| !ev.stderr.trim().is_empty()) {
        areas.push("resolve runtime/evaluator warnings or errors in stderr".to_owned());
    }
    if evidence.is_some_and(|ev| ev.artifacts.contains_key("profiler_hotspots")) {
        areas.push("optimize the top profiler hotspots".to_owned());
    }
    if parent.is_some_and(|p| p.code.len() > 8_000) {
        areas.push("simplify bloated code paths while keeping peak fitness".to_owned());
    }
    if let Some(hint) = plan.prompt_context.get("focus").and_then(|v| v.as_str()) {
        areas.push(SecurityFilter::redact(hint));
    }
    if areas.is_empty() {
        "maximize primary score while preserving correctness and archive diversity".to_owned()
    } else {
        areas.join("; ")
    }
}

/// Formats evaluation evidence including Top-5 parsed profiler hotspots from `artifacts["profiler_hotspots"]`.
pub(crate) fn format_evidence(evidence: Option<&EvalEvidence>, max_bytes: usize) -> String {
    format_evidence_with_filter(evidence, max_bytes, true)
}

fn format_evidence_with_filter(
    evidence: Option<&EvalEvidence>,
    max_bytes: usize,
    apply_filter: bool,
) -> String {
    let Some(ev) = evidence else {
        return String::new();
    };
    let mut parts = Vec::new();
    if let Some(raw_prof) = ev
        .artifacts
        .get("profiler_hotspots")
        .filter(|s| !s.trim().is_empty())
    {
        if let Ok(summary) = serde_json::from_str::<ProfileSummary>(raw_prof)
            && !summary.hotspots.is_empty()
        {
            let mut lines = vec![format!(
                "### Profiler Top-5 Hotspots ({}, total={:.2}ms)",
                summary.backend, summary.total_time_ms
            )];
            for h in summary.hotspots.iter().take(5) {
                let st = h
                    .self_time_ms
                    .map_or_else(String::new, |ms| format!(", self={ms:.2}ms"));
                lines.push(format!(
                    "- `{}` ({}): {:.1}%{st}",
                    h.function, h.location, h.pct_time
                ));
            }
            parts.push(lines.join("\n"));
        } else {
            parts.push(format!("### Profiler Hotspots\n{}", raw_prof.trim()));
        }
    }
    if let Some(trace) = ev
        .trace_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("### Trace Summary\n{trace}"));
    }
    if !ev.stdout.trim().is_empty() {
        parts.push(format!("### Stdout\n{}", ev.stdout.trim()));
    }
    if !ev.stderr.trim().is_empty() {
        parts.push(format!("### Stderr\n{}", ev.stderr.trim()));
    }
    for (k, v) in &ev.artifacts {
        if k != "profiler_hotspots" && !v.trim().is_empty() {
            parts.push(format!("### Artifact: {k}\n{}", v.trim()));
        }
    }
    if parts.is_empty() {
        return String::new();
    }
    let joined = parts.join("\n\n");
    let body = if apply_filter {
        SecurityFilter::redact(&joined)
    } else {
        joined
    };
    format!(
        "# Last Evaluation Artifacts\n{}",
        SecurityFilter::cap_bytes(&body, max_bytes)
    )
}

fn format_history(
    parent: Option<&Program>,
    inspirations: &[&Program],
    max_bytes: usize,
    num_top_programs: usize,
) -> String {
    let mut lines = Vec::new();
    if let Some(p) = parent {
        lines.push(format!(
            "- Parent {} (gen {}, iter {}, metrics={:?})",
            p.id, p.generation, p.iteration_found, p.metrics
        ));
    }
    for ins in inspirations.iter().take(num_top_programs) {
        let score = prog_score(ins).map_or_else(|| "N/A".to_owned(), |s| format!("{s:.4}"));
        lines.push(format!(
            "- Reference {} (island {}, score={score}, op={:?})",
            ins.id, ins.island_id, ins.variation_op
        ));
    }
    if lines.is_empty() {
        "No prior history yet.".to_owned()
    } else {
        SecurityFilter::cap_bytes(&SecurityFilter::redact(&lines.join("\n")), max_bytes)
    }
}

fn format_inspirations(inspirations: &[&Program], limit: usize, per_code_limit: usize) -> String {
    if inspirations.is_empty() || limit == 0 {
        return "(none)".to_owned();
    }
    let cap = per_code_limit.max(256);
    inspirations
        .iter()
        .take(limit)
        .enumerate()
        .map(|(i, p)| {
            let score = prog_score(p).map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
            format!(
                "### Inspiration {} (score={score}, island={})\n```{}\n{}\n```",
                i + 1,
                p.island_id,
                p.language,
                SecurityFilter::cap_bytes(&SecurityFilter::redact(&p.code), cap)
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn format_insights(insights: Option<&InsightSnapshot>, plan: &SelectionPlan) -> String {
    let mut out = Vec::new();
    if let Some(s) = insights {
        if !s.summary.trim().is_empty() {
            out.push(format!("Summary: {}", s.summary.trim()));
        }
        if !s.recommendations.is_empty() {
            out.push(format!(
                "Recommendations:\n{}",
                s.recommendations
                    .iter()
                    .map(|r| format!("- {r}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            ));
        }
        if !s.avoid_patterns.is_empty() {
            out.push(format!(
                "Avoid:\n{}",
                s.avoid_patterns
                    .iter()
                    .map(|a| format!("- {a}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            ));
        }
        if !s.long_term_notes.is_empty() {
            out.push(format!(
                "Long-term guidelines: {}",
                s.long_term_notes.join(" | ")
            ));
        }
    }
    if let Some(st) = plan
        .prompt_context
        .get("short_term_reflection")
        .and_then(|v| v.as_str())
    {
        out.push(format!("Short-term hint: {st}"));
    }
    if out.is_empty() {
        "(none yet)".to_owned()
    } else {
        SecurityFilter::redact(&out.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_secrets_strips_ansi_and_preserves_type_annotations() {
        let raw = "\x1b[31mkey=sk-ant-api03-1234567890abcdef1234567890\x1b[0m\nAuthorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9\nAPI_KEY=super_secret_token_value\napi_key: Option<String>,\ntoken=AbCdEfGhIjKlMnOpQrStUvWxYz0123456789\n中文测试数据🙂";
        let r = SecurityFilter::redact(raw);
        assert!(
            !r.contains("\x1b[")
                && !r.contains("1234567890abcdef")
                && !r.contains("eyJhbGciOiJIUzI1NiIs")
                && !r.contains("super_secret_token_value")
                && !r.contains("AbCdEfGhIjKlMnOpQrStUvWxYz0123456789")
        );
        assert!(r.contains("api_key: Option<String>,"));
        assert!(SecurityFilter::cap_bytes(&r, 25).contains("[truncated"));
    }

    #[test]
    fn concept_discovery_prompt_requests_semantic_delta_line() {
        let mut plan = SelectionPlan {
            island_id: brachis_core::IslandId::new(0),
            parent_id: None,
            inspirations: Vec::new(),
            secondary_parents: Vec::new(),
            variation_op: brachis_core::VariationOpKind::FullRewrite,
            prompt_context: std::collections::BTreeMap::from([(
                "supernet_tier".to_owned(),
                serde_json::Value::String("concept_discovery".to_owned()),
            )]),
            tpe_trial: None,
            strategy_id: None,
            mcts_node_id: None,
            branch_index: None,
            heterogeneous_genesis: false,
            operator_weights: std::collections::BTreeMap::new(),
        };
        let mut out = String::new();
        append_diagnostic_sections(&mut out, &plan, 3);
        assert!(out.contains("SEMANTIC_DELTA:"));
        assert!(out.contains("from_mechanism"));
        assert!(out.contains("to_mechanism"));
        assert!(out.contains("algebraic_invariant"));

        plan.prompt_context.insert(
            "supernet_tier".to_owned(),
            serde_json::Value::String("micro_arch_push".to_owned()),
        );
        let mut other = String::new();
        append_diagnostic_sections(&mut other, &plan, 3);
        assert!(!other.contains("SEMANTIC_DELTA:"));
    }
}
