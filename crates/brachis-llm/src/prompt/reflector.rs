//! Meta-reflection (Shinka 3-stage, ReEvo contrastive, AdaEvolve L3), MCTS-AHD `ThoughtAlign`,
//! EvoX strategy evolution + validation, and LLM `VariationOperator`/`Mutator` with strict diff parsing.

use crate::prompt::sampler::{PromptContextInput, PromptSampler, SecurityFilter, format_evidence};
use crate::prompt::templates::{
    ADAEVOLVE_L3_PARADIGM_SYSTEM, ADAEVOLVE_L3_PARADIGM_USER, EVOX_STRATEGY_MUTATION_SYSTEM,
    EVOX_STRATEGY_MUTATION_USER, MCTS_THOUGHT_ALIGNMENT_USER, REEVO_LONG_REFLECTION_USER,
    REEVO_SHORT_REFLECTION_USER, SHINKA_META_STEP1_SYSTEM, SHINKA_META_STEP1_USER,
    SHINKA_META_STEP2_SYSTEM, SHINKA_META_STEP2_USER, SHINKA_META_STEP3_SYSTEM,
    SHINKA_META_STEP3_USER, render_template,
};
use crate::traits::{LlmProvider, LlmRequest, Mutator};
use async_trait::async_trait;
use brachis_core::governor::{FirstOrderObservation, TaskTicket};
use brachis_core::selection::evox::{RhaiPolicySandbox, StrategyPolicyIr, validate_policy_ir};
use brachis_core::{
    AdaptiveSignal, BrachisError, CandidateId, EvalReport, GlobalProgress, InsightSnapshot,
    MetaReflector, Program, PromptConfig, Proposal, Result, SelectionPlan, StrategyEvolver,
    StrategyPolicy, VariationOpKind, VariationOperator, WindowMetrics,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

/// Reflection methodology executed by [`LlmMetaReflector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetaReflectionMode {
    #[default]
    Shinka3Stage,
    ReEvoContrastive,
    AdaEvolveL3,
}

/// LLM-backed [`MetaReflector`] supporting Shinka 3-stage, ReEvo contrastive, AdaEvolve L3, and MCTS `ThoughtAlign`.
pub struct LlmMetaReflector {
    provider: Arc<dyn LlmProvider>,
    model: String,
    mode: MetaReflectionMode,
    max_recommendations: usize,
    max_step1_programs: usize,
    processed_ids: tokio::sync::Mutex<HashSet<CandidateId>>,
}

impl LlmMetaReflector {
    /// Creates an LLM-backed meta-reflector with the selected reflection mode.
    #[must_use]
    pub fn new(
        provider: Arc<dyn LlmProvider>,
        model: impl Into<String>,
        mode: MetaReflectionMode,
        max_recommendations: usize,
    ) -> Self {
        Self {
            provider,
            model: model.into(),
            mode,
            max_recommendations: max_recommendations.max(1),
            max_step1_programs: 12,
            processed_ids: tokio::sync::Mutex::new(HashSet::new()),
        }
    }
    /// Caps the maximum number of newly seen programs summarized per Shinka Step 1 pass.
    #[must_use]
    pub fn with_max_step1_programs(mut self, count: usize) -> Self {
        self.max_step1_programs = count.max(1);
        self
    }

    async fn ask(&self, sys: Option<&str>, user: String) -> Result<String> {
        self.ask_for_tier(sys, user, None).await
    }

    async fn ask_for_tier(
        &self,
        sys: Option<&str>,
        user: String,
        tier: Option<&str>,
    ) -> Result<String> {
        Ok(self
            .provider
            .generate_for_tier(
                &LlmRequest::single_turn(&self.model, sys.map(str::to_owned), user),
                tier,
            )
            .await?
            .text
            .trim()
            .to_owned())
    }

    /// Prompts the LLM (deep compute tier when available) for at least 3 distinct first-order
    /// mathematical, algorithmic, or VM observations to seed `PlanSearch` ideation.
    pub async fn propose_observations(
        &self,
        ticket: &TaskTicket,
        language: &str,
    ) -> Result<Vec<FirstOrderObservation>> {
        let bottlenecks = if ticket.bottleneck_attribution.is_empty() {
            "(none)".to_owned()
        } else {
            ticket
                .bottleneck_attribution
                .iter()
                .take(4)
                .map(|b| format!("{}: {:.1}% ({:.1}ms)", b.name, b.pct, b.ms))
                .collect::<Vec<_>>()
                .join("; ")
        };
        let dead_ends = if ticket.dead_ends.is_empty() {
            "(none)".to_owned()
        } else {
            ticket
                .dead_ends
                .iter()
                .take(4)
                .map(|d| d.paradigm.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let asg_hint = ticket
            .supernet_ext
            .as_ref()
            .map(|e| e.asg_minimal.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("(none)");
        let morphism = ticket
            .recommended_morphism
            .as_ref()
            .map(|m| format!("{}: {}", m.blueprint.direction_id, m.blueprint.title))
            .unwrap_or_else(|| "(none)".to_owned());
        let parent_snippet = ticket
            .parent
            .as_ref()
            .map(|p| SecurityFilter::cap_bytes(&SecurityFilter::redact(&p.code), 1_600))
            .unwrap_or_default();
        let prompt = format!(
            "Language: {language}\nBottlenecks: {bottlenecks}\nAvoid dead ends: {dead_ends}\nRecommended morphism: {morphism}\nTrace summary: {asg_hint}\nCurrent code:\n```{language}\n{parent_snippet}\n```\n\nReturn ONLY a JSON array of 3 to 5 distinct first-order observations (each statement >= 12 chars):\n[{{\"id\":\"obs_1\",\"statement\":\"...\",\"algebraic_basis\":\"...\"}}]"
        );
        let raw = self
            .ask_for_tier(
                Some("Formulate concise, orthogonal first-order mathematical, data-structure, or VM execution observations in strict JSON."),
                prompt,
                Some("deep"),
            )
            .await?;
        Ok(parse_observations_json(&raw))
    }

    /// Runs a concise 3-sentence post-code MCTS-AHD `ThoughtAlign` pass against the evaluated report.
    pub async fn align_thought(
        &self,
        proposal: &Proposal,
        report: &EvalReport,
        language: &str,
    ) -> Result<String> {
        let fitness = report
            .primary_score
            .map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
        let code =
            SecurityFilter::cap_bytes(&SecurityFilter::redact(&proposal.proposed_code), 3_000);
        let artifacts = format_evidence(Some(&report.evidence), 1_500);
        let prompt = render_template(
            MCTS_THOUGHT_ALIGNMENT_USER,
            &[
                ("fitness_score", &fitness),
                ("language", language),
                ("current_program", &code),
                ("artifacts", &artifacts),
            ],
        );
        let text = self
            .ask_for_tier(
                Some("Respond in at most 3 concise sentences aligning the algorithm thought with the code and evaluation result."),
                prompt,
                Some("deep"),
            )
            .await?;
        Ok(SecurityFilter::cap_bytes(&text, 1_200))
    }

    /// Requests a single AdaEvolve L3 breakthrough paradigm JSON proposal during global stagnation.
    pub async fn propose_paradigm(
        &self,
        progress: &GlobalProgress,
        recent_programs: &[Program],
    ) -> Result<serde_json::Value> {
        let summaries = recent_programs
            .iter()
            .take(6)
            .map(|p| {
                let s = prog_score(p).map_or_else(|| "N/A".to_owned(), |v| format!("{v:.6}"));
                format!("- {} (score={s}, op={:?})", p.id, p.variation_op)
            })
            .collect::<Vec<_>>()
            .join("\n");
        let best = progress
            .best_score
            .map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
        let stag = progress.stagnation_steps.to_string();
        let raw = self
            .ask_for_tier(
                Some(ADAEVOLVE_L3_PARADIGM_SYSTEM),
                render_template(
                    ADAEVOLVE_L3_PARADIGM_USER,
                    &[
                        ("best_score", &best),
                        ("stagnation_steps", &stag),
                        ("individual_summaries", &summaries),
                    ],
                ),
                Some("deep"),
            )
            .await?;
        extract_json_value(&raw).ok_or_else(|| {
            BrachisError::Llm(format!(
                "AdaEvolve L3 returned non-JSON paradigm: {}",
                raw.chars().take(200).collect::<String>()
            ))
        })
    }

    /// Runs ReEvo short-term contrastive reflection on a `(worse, better)` program pair.
    pub async fn reflect_pair(&self, worse: &Program, better: &Program) -> Result<String> {
        let fmt =
            |p: &Program| prog_score(p).map_or_else(|| "N/A".to_owned(), |v| format!("{v:.6}"));
        let (ws, bs) = (fmt(worse), fmt(better));
        self.ask(
            None,
            render_template(
                REEVO_SHORT_REFLECTION_USER,
                &[
                    ("worse_score", &ws),
                    ("worse_summary", &format_prog(worse)),
                    ("better_score", &bs),
                    ("better_summary", &format_prog(better)),
                ],
            ),
        )
        .await
    }

    async fn reflect_shinka(
        &self,
        progress: &GlobalProgress,
        recent: &[Program],
        prev: Option<&InsightSnapshot>,
    ) -> Result<InsightSnapshot> {
        let mut sorted: Vec<&Program> = recent.iter().collect();
        sorted.sort_by_key(|p| (p.generation, p.iteration_found));
        let mut to_process = Vec::new();
        {
            let mut seen = self.processed_ids.lock().await;
            for p in sorted {
                if seen.insert(p.id) {
                    to_process.push(p);
                    if to_process.len() >= self.max_step1_programs {
                        break;
                    }
                }
            }
        }
        let mut summaries = Vec::with_capacity(to_process.len());
        for p in to_process {
            summaries.push(
                self.ask(
                    Some(SHINKA_META_STEP1_SYSTEM),
                    render_template(
                        SHINKA_META_STEP1_USER,
                        &[("individual_program_msg", &format_prog(p))],
                    ),
                )
                .await?,
            );
        }
        let joined = summaries.join("\n\n");
        let best_info = format!(
            "best_score={:?}, best_id={:?}, evaluations={}",
            progress.best_score, progress.best_candidate_id, progress.total_evaluations
        );
        let summary = self
            .ask(
                Some(SHINKA_META_STEP2_SYSTEM),
                render_template(
                    SHINKA_META_STEP2_USER,
                    &[
                        ("individual_summaries", &joined),
                        (
                            "previous_insights",
                            prev.map_or("(none)", |p| p.summary.as_str()),
                        ),
                        ("best_program_info", &best_info),
                    ],
                ),
            )
            .await?;
        let prev_recs = prev
            .map(|p| p.recommendations.join("\n"))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "(none)".to_owned());
        let max_s = self.max_recommendations.to_string();
        let step3 = self
            .ask(
                Some(SHINKA_META_STEP3_SYSTEM),
                render_template(
                    SHINKA_META_STEP3_USER,
                    &[
                        ("global_insights", &summary),
                        ("previous_recommendations", &prev_recs),
                        ("best_program_info", &best_info),
                        ("max_recommendations", &max_s),
                    ],
                ),
            )
            .await?;
        Ok(InsightSnapshot {
            iteration: progress.iteration,
            summary,
            recommendations: parse_numbered_list(&step3, self.max_recommendations),
            avoid_patterns: prev.map_or_else(Vec::new, |p| p.avoid_patterns.clone()),
            promising_patterns: prev.map_or_else(Vec::new, |p| p.promising_patterns.clone()),
            short_term_notes: summaries,
            long_term_notes: prev.map_or_else(Vec::new, |p| p.long_term_notes.clone()),
            updated_at: Utc::now(),
        })
    }

    async fn reflect_reevo(
        &self,
        progress: &GlobalProgress,
        recent: &[Program],
        prev: Option<&InsightSnapshot>,
    ) -> Result<InsightSnapshot> {
        let mut sorted: Vec<&Program> = recent.iter().collect();
        sorted.sort_by(|a, b| {
            prog_score(a)
                .unwrap_or(f64::NEG_INFINITY)
                .total_cmp(&prog_score(b).unwrap_or(f64::NEG_INFINITY))
        });
        let mut short_notes = prev.map(|p| p.short_term_notes.clone()).unwrap_or_default();
        if sorted.len() >= 2 {
            short_notes.push(
                self.reflect_pair(sorted[0], sorted[sorted.len() - 1])
                    .await?,
            );
        }
        if short_notes.len() > 5 {
            let keep = short_notes.len() - 5;
            short_notes.drain(0..keep);
        }
        let prev_long = prev
            .map(|p| p.long_term_notes.join("\n"))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "(none)".to_owned());
        let hints = short_notes
            .iter()
            .map(|s| format!("- {s}"))
            .collect::<Vec<_>>()
            .join("\n");
        let long_text = self
            .ask(
                None,
                render_template(
                    REEVO_LONG_REFLECTION_USER,
                    &[
                        ("previous_insights", &prev_long),
                        ("short_term_hints", &hints),
                    ],
                ),
            )
            .await?;
        Ok(InsightSnapshot {
            iteration: progress.iteration,
            summary: long_text.clone(),
            recommendations: if long_text.is_empty() {
                Vec::new()
            } else {
                vec![long_text.clone()]
            },
            avoid_patterns: Vec::new(),
            promising_patterns: Vec::new(),
            short_term_notes: short_notes,
            long_term_notes: vec![long_text],
            updated_at: Utc::now(),
        })
    }
}

#[async_trait]
impl MetaReflector for LlmMetaReflector {
    async fn reflect(
        &self,
        progress: &GlobalProgress,
        recent: &[Program],
        prev: Option<&InsightSnapshot>,
    ) -> Result<InsightSnapshot> {
        match self.mode {
            MetaReflectionMode::Shinka3Stage => self.reflect_shinka(progress, recent, prev).await,
            MetaReflectionMode::ReEvoContrastive => {
                self.reflect_reevo(progress, recent, prev).await
            }
            MetaReflectionMode::AdaEvolveL3 => {
                let p = self.propose_paradigm(progress, recent).await?;
                let idea = p
                    .get("idea")
                    .and_then(|v| v.as_str())
                    .unwrap_or("breakthrough")
                    .to_owned();
                let desc = p
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                Ok(InsightSnapshot {
                    iteration: progress.iteration,
                    summary: format!("L3 paradigm shift: {idea} — {desc}"),
                    recommendations: vec![format!("Implement paradigm: {idea} ({desc})")],
                    avoid_patterns: prev.map_or_else(Vec::new, |x| x.avoid_patterns.clone()),
                    promising_patterns: vec![idea],
                    short_term_notes: vec![p.to_string()],
                    long_term_notes: prev.map_or_else(Vec::new, |x| x.long_term_notes.clone()),
                    updated_at: Utc::now(),
                })
            }
        }
    }
}

/// Validates an evolved [`StrategyPolicy`] via `validate_policy_ir` and optional `RhaiPolicySandbox`.
pub fn validate_strategy_policy(
    policy: &StrategyPolicy,
    signal: &AdaptiveSignal,
    window: &WindowMetrics,
) -> Result<()> {
    if policy.name.trim().is_empty() {
        return Err(BrachisError::Policy(
            "strategy policy name must not be empty".into(),
        ));
    }
    for (k, &v) in &policy.parameters {
        if !v.is_finite() {
            return Err(BrachisError::Policy(format!(
                "strategy parameter '{k}' must be finite"
            )));
        }
    }
    let ir = StrategyPolicyIr {
        parent_strategy: None,
        exploration_ratio: policy
            .parameters
            .get("exploration_ratio")
            .copied()
            .unwrap_or(0.2),
        exploitation_ratio: policy
            .parameters
            .get("exploitation_ratio")
            .copied()
            .unwrap_or(0.7),
        migration_rate: policy
            .parameters
            .get("migration_rate")
            .copied()
            .unwrap_or(0.1),
        exploration_coeff: policy.exploration_coeff,
        operator_weights: policy.operator_weights.clone(),
        max_depth: None,
        rationale: policy.name.clone(),
    };
    validate_policy_ir(&ir)?;
    if let Some(script) = &policy.rhai_script {
        RhaiPolicySandbox::default().evaluate_policy(script, signal, window)?;
    }
    Ok(())
}

/// EvoX meta-strategy proposal generator updating [`StrategyPolicy`] via an LLM.
pub struct LlmStrategyEvolver {
    provider: Arc<dyn LlmProvider>,
    model: String,
}

impl LlmStrategyEvolver {
    /// Creates an EvoX LLM strategy evolver bound to `provider` and `model`.
    #[must_use]
    pub fn new(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
        }
    }
}

#[async_trait]
impl StrategyEvolver for LlmStrategyEvolver {
    async fn evolve_strategy(
        &self,
        current: &StrategyPolicy,
        window: &WindowMetrics,
        insights: Option<&InsightSnapshot>,
    ) -> Result<StrategyPolicy> {
        let prompt = render_template(
            EVOX_STRATEGY_MUTATION_USER,
            &[
                ("current_strategy", &serde_json::to_string_pretty(current)?),
                ("window_metrics", &serde_json::to_string_pretty(window)?),
                (
                    "insights",
                    insights.map_or("(none)", |i| i.summary.as_str()),
                ),
            ],
        );
        let resp = self
            .provider
            .generate_for_tier(
                &LlmRequest::single_turn(
                    &self.model,
                    Some(EVOX_STRATEGY_MUTATION_SYSTEM.to_owned()),
                    prompt,
                ),
                Some("deep"),
            )
            .await?;
        let val = extract_json_value(&resp.text).ok_or_else(|| {
            BrachisError::Llm("EvoX strategy evolver returned no valid JSON policy".into())
        })?;
        let mut next: StrategyPolicy = serde_json::from_value(val).map_err(|e| {
            BrachisError::Llm(format!("failed to parse evolved StrategyPolicy: {e}"))
        })?;
        next.version = current.version.saturating_add(1);
        next.exploration_coeff = next.exploration_coeff.clamp(0.05, 5.0);
        for w in next.operator_weights.values_mut() {
            if !w.is_finite() || *w < 0.0 {
                *w = 0.0;
            }
        }
        Ok(next)
    }
}

/// LLM-backed variation operator implementing both [`VariationOperator`] and [`Mutator`].
pub struct LlmVariationOperator {
    provider: Arc<dyn LlmProvider>,
    sampler: PromptSampler,
    prompt_config: PromptConfig,
    model: String,
    temperature: Option<f64>,
    max_tokens: Option<u32>,
}

impl LlmVariationOperator {
    /// Creates an LLM-backed variation operator combining `provider`, `sampler`, and `prompt_config`.
    #[must_use]
    pub fn new(
        provider: Arc<dyn LlmProvider>,
        sampler: PromptSampler,
        prompt_config: PromptConfig,
        model: impl Into<String>,
    ) -> Self {
        Self {
            provider,
            sampler,
            prompt_config,
            model: model.into(),
            temperature: None,
            max_tokens: None,
        }
    }
    /// Overrides the sampling temperature for emitted mutation requests.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = Some(temperature);
        self
    }
    /// Overrides the maximum output tokens for emitted mutation requests.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }
}

/// Copies MCTS/branch lineage context from `plan` into typed `Proposal` fields and metadata.
pub(crate) fn forward_mcts_context(plan: &SelectionPlan, proposal: &mut Proposal) {
    if proposal.mcts_node_id.is_none() {
        proposal.mcts_node_id = plan.mcts_node_id.or_else(|| {
            plan.prompt_context
                .get("mcts_node_id")
                .and_then(|v| {
                    v.as_u64()
                        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
                })
                .map(|n| n as usize)
        });
    }
    if proposal.branch_index.is_none() {
        proposal.branch_index = plan.branch_index;
    }
    if let Some(nid) = proposal.mcts_node_id {
        proposal
            .metadata
            .entry("mcts_node_id".to_owned())
            .or_insert_with(|| serde_json::json!(nid));
    }
    for key in ["mcts_node_id", "thought"] {
        if let Some(v) = plan.prompt_context.get(key) {
            proposal
                .metadata
                .entry(key.to_owned())
                .or_insert_with(|| v.clone());
        }
    }
    if proposal.thought.is_none()
        && let Some(th) = plan.prompt_context.get("thought").and_then(|v| v.as_str())
    {
        proposal.thought = Some(th.to_owned());
    }
}

#[async_trait]
impl Mutator for LlmVariationOperator {
    async fn mutate(
        &self,
        plan: &SelectionPlan,
        parent: Option<&Program>,
        inspirations: &[&Program],
        insights: Option<&InsightSnapshot>,
        error_feedback: Option<&str>,
    ) -> Result<Proposal> {
        let evidence = parent.and_then(|p| p.eval_report.as_ref().map(|r| &r.evidence));
        let nonce = parent.map_or(0, |p| p.iteration_found.wrapping_add(p.offspring_count));
        let rendered = self.sampler.build_prompt(PromptContextInput {
            plan,
            parent,
            inspirations,
            evidence,
            insights,
            config: &self.prompt_config,
            error_feedback,
            iteration_nonce: nonce,
        });
        let mut req = LlmRequest::single_turn(
            &self.model,
            Some(rendered.system_message),
            rendered.user_message,
        );
        req.temperature = self.temperature;
        req.max_tokens = self.max_tokens;
        req.enable_prompt_cache = true;
        let compute_tier = plan
            .prompt_context
            .get("recommended_compute_tier")
            .and_then(serde_json::Value::as_str);
        let resp = self.provider.generate_for_tier(&req, compute_tier).await?;
        let lang = parent.map_or("python", |p| p.language.as_str());
        let base_code = parent.map_or("", |p| p.code.as_str());
        let ExtractedProposalFiles {
            proposed_code,
            diff_patch,
            candidate_files,
            entrypoint_path,
        } = extract_proposed_files(parent, base_code, &resp.text, plan.variation_op, lang)?;

        let search_mode = plan
            .prompt_context
            .get("search_mode_directive")
            .and_then(|d| d.get("mode"))
            .and_then(|v| serde_json::from_value::<brachis_core::SearchMode>(v.clone()).ok());
        let paradigm = plan
            .prompt_context
            .get("paradigm")
            .and_then(|p| p.get("idea"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .or_else(|| {
                parent
                    .filter(|p| plan.branch_index.is_none() || plan.branch_index == p.branch_index)
                    .and_then(|p| p.paradigm.clone())
            });
        let ticket_id = plan
            .prompt_context
            .get("ticket_id")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);

        let toks = resp.usage.effective_total_tokens();
        let is_ideation = plan
            .prompt_context
            .get("ticket_phase")
            .and_then(serde_json::Value::as_str)
            == Some("ideation");
        let mut metadata = BTreeMap::from([(
            "template_variant".to_owned(),
            serde_json::json!(rendered.template_variant),
        )]);
        if let Some(phase_val) = plan.prompt_context.get("ticket_phase") {
            metadata.insert("ticket_phase".to_owned(), phase_val.clone());
        }
        if let Some(sketch_id) = plan
            .prompt_context
            .get("bound_sketch")
            .and_then(|s| s.get("sketch_id"))
        {
            metadata.insert("sketch_id".to_owned(), sketch_id.clone());
        }
        if let Some(basis) = resp.raw_metadata.get("cost_basis") {
            metadata.insert("cost_basis".to_owned(), basis.clone());
        }
        if let Some(manifest) = extract_change_manifest(&resp.text)
            && let Ok(val) = serde_json::to_value(&manifest)
        {
            metadata.insert("change_manifest".to_owned(), val);
        }
        if let Some(delta) = extract_semantic_delta(&resp.text)
            && let Ok(val) = serde_json::to_value(&delta)
        {
            metadata.insert("semantic_delta".to_owned(), val);
        }
        let mut prop = Proposal {
            id: CandidateId::new(),
            parent_id: plan.parent_id,
            secondary_parent_ids: plan.secondary_parents.clone(),
            island_id: plan.island_id,
            variation_op: plan.variation_op,
            proposed_code,
            diff_patch,
            rationale: extract_changes_description(&resp.text),
            thought: resp.thought,
            model: Some(resp.model),
            cost_usd: resp.cost_usd,
            latency_ms: Some(resp.latency_ms),
            tpe_trial: plan.tpe_trial.clone(),
            candidate_files,
            entrypoint_path,
            paradigm,
            search_mode,
            ticket_id,
            branch_index: plan.branch_index,
            mcts_node_id: plan.mcts_node_id,
            tpe_trial_id: plan.tpe_trial.as_ref().map(|t| t.trial_id),
            tokens_used: Some(toks),
            require_structural_change: search_mode
                == Some(brachis_core::SearchMode::ArchitecturalPivot)
                || is_ideation,
            metadata,
        };
        forward_mcts_context(plan, &mut prop);
        Ok(prop)
    }
}

#[async_trait]
impl VariationOperator for LlmVariationOperator {
    async fn propose(
        &self,
        plan: &SelectionPlan,
        parent: Option<&Program>,
        inspirations: &[&Program],
        insights: Option<&InsightSnapshot>,
    ) -> Result<Proposal> {
        self.mutate(plan, parent, inspirations, insights, None)
            .await
    }
}

/// Extracts strict standalone SEARCH/REPLACE diff blocks via `brachis_core::code::extract_diffs`.
#[must_use]
pub fn parse_search_replace_blocks(text: &str) -> Vec<(String, String)> {
    brachis_core::code::extract_diffs(text)
        .map(|bs| bs.into_iter().map(|b| (b.search, b.replace)).collect())
        .unwrap_or_default()
}

/// Applies parsed SEARCH/REPLACE blocks via `brachis_core::code::apply_diff_blocks` (all blocks must match).
pub fn apply_search_replace_blocks(source: &str, blocks: &[(String, String)]) -> Result<String> {
    if blocks.is_empty() {
        return Err(BrachisError::Variation(
            "no SEARCH/REPLACE blocks found in LLM output".into(),
        ));
    }
    let dbs: Vec<_> = blocks
        .iter()
        .map(|(s, r)| brachis_core::code::DiffBlock {
            search: s.clone(),
            replace: r.clone(),
        })
        .collect();
    let (updated, applied) = brachis_core::code::apply_diff_blocks(source, &dbs);
    if applied < dbs.len() {
        return Err(BrachisError::Variation(format!(
            "only {applied}/{} SEARCH/REPLACE blocks matched parent program",
            dbs.len()
        )));
    }
    Ok(updated)
}

/// Extracts a fenced code block using `brachis_core::code::parse_full_rewrite`.
#[must_use]
pub fn extract_fenced_code(text: &str) -> Option<String> {
    brachis_core::code::parse_full_rewrite(text, "")
}

struct ExtractedProposalFiles {
    proposed_code: String,
    diff_patch: Option<String>,
    candidate_files: BTreeMap<String, String>,
    entrypoint_path: Option<String>,
}

/// Extracts single-file or multi-file (`FILE: <path>`) edits from an LLM response.
fn extract_proposed_files(
    parent: Option<&Program>,
    base_code: &str,
    text: &str,
    op: VariationOpKind,
    lang: &str,
) -> Result<ExtractedProposalFiles> {
    let sections = parse_multifile_sections(text);
    if !sections.is_empty() {
        let mut files = parent
            .map(|p| p.candidate_files.clone())
            .unwrap_or_default();
        let mut had_diff = false;
        for (rel_path, body) in sections {
            let clean_path = rel_path.trim().trim_matches('`').to_owned();
            if clean_path.is_empty() {
                continue;
            }
            let existing = files.get(&clean_path).map_or("", String::as_str);
            let (updated, diff_opt) = extract_proposed_code(existing, &body, op, lang)?;
            if diff_opt.is_some() {
                had_diff = true;
            }
            files.insert(clean_path, updated);
        }
        if !files.is_empty() {
            let entry_path = parent
                .and_then(|p| p.entrypoint_path.clone())
                .filter(|k| files.contains_key(k))
                .or_else(|| files.keys().next().cloned());
            let entry_code = entry_path
                .as_ref()
                .and_then(|k| files.get(k))
                .cloned()
                .unwrap_or_else(|| base_code.to_owned());
            return Ok(ExtractedProposalFiles {
                proposed_code: entry_code,
                diff_patch: had_diff.then(|| text.to_owned()),
                candidate_files: files,
                entrypoint_path: entry_path,
            });
        }
    }

    let (proposed_code, diff_patch) = extract_proposed_code(base_code, text, op, lang)?;
    if let Some(p) = parent
        && !p.candidate_files.is_empty()
    {
        let mut files = p.candidate_files.clone();
        let entry_path = p
            .entrypoint_path
            .clone()
            .or_else(|| files.keys().next().cloned());
        if let Some(ref ep) = entry_path {
            files.insert(ep.clone(), proposed_code.clone());
        }
        return Ok(ExtractedProposalFiles {
            proposed_code,
            diff_patch,
            candidate_files: files,
            entrypoint_path: entry_path,
        });
    }
    Ok(ExtractedProposalFiles {
        proposed_code,
        diff_patch,
        candidate_files: BTreeMap::new(),
        entrypoint_path: parent.and_then(|p| p.entrypoint_path.clone()),
    })
}

fn parse_multifile_sections(text: &str) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut current_path: Option<String> = None;
    let mut current_body = String::new();
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim();
        let header = trimmed
            .strip_prefix("=== FILE:")
            .and_then(|s| s.strip_suffix("==="))
            .map(str::trim)
            .or_else(|| trimmed.strip_prefix("FILE:").map(str::trim));
        if let Some(path) = header
            && !path.is_empty()
            && !path.contains(' ')
        {
            if let Some(prev_path) = current_path.take() {
                sections.push((prev_path, std::mem::take(&mut current_body)));
            }
            current_path = Some(path.to_owned());
            continue;
        }
        if current_path.is_some() {
            current_body.push_str(line);
        }
    }
    if let Some(prev_path) = current_path {
        sections.push((prev_path, current_body));
    }
    sections
}

fn extract_proposed_code(
    parent_code: &str,
    text: &str,
    op: VariationOpKind,
    lang: &str,
) -> Result<(String, Option<String>)> {
    if text.contains("<<<<<<< SEARCH") || text.contains(">>>>>>> REPLACE") {
        let dbs = brachis_core::code::extract_diffs(text)
            .map_err(|e| BrachisError::Variation(format!("malformed SEARCH/REPLACE diff: {e}")))?;
        if !dbs.is_empty() {
            let (updated, applied) = brachis_core::code::apply_diff_blocks(parent_code, &dbs);
            if applied == 0 || applied < dbs.len() {
                return Err(BrachisError::Variation(format!(
                    "only {applied}/{} SEARCH/REPLACE blocks matched parent program",
                    dbs.len()
                )));
            }
            return Ok((updated, Some(text.to_owned())));
        }
    }
    if let Some(code) = brachis_core::code::parse_full_rewrite(text, lang)
        .or_else(|| brachis_core::code::parse_full_rewrite(text, ""))
        && !code.trim().is_empty()
    {
        return Ok((code, None));
    }
    if op == VariationOpKind::Diff && !parent_code.is_empty() {
        return Err(BrachisError::Variation(
            "diff response contained neither valid SEARCH/REPLACE blocks nor fenced code".into(),
        ));
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(BrachisError::Variation(
            "LLM returned empty proposal".into(),
        ));
    }
    Ok((trimmed.to_owned(), None))
}

fn extract_json_value(text: &str) -> Option<serde_json::Value> {
    serde_json::from_str(text.trim())
        .ok()
        .or_else(|| extract_fenced_code(text).and_then(|c| serde_json::from_str(c.trim()).ok()))
        .or_else(|| {
            let (s, e) = (text.find('{')?, text.rfind('}')?);
            (e > s).then(|| serde_json::from_str(&text[s..=e]).ok())?
        })
        .or_else(|| {
            let (s, e) = (text.find('[')?, text.rfind(']')?);
            (e > s).then(|| serde_json::from_str(&text[s..=e]).ok())?
        })
}

/// Parses `FirstOrderObservation` entries from JSON array or `{"observations": [...]}` payloads.
pub(crate) fn parse_observations_json(raw: &str) -> Vec<FirstOrderObservation> {
    let Some(val) = extract_json_value(raw) else {
        return Vec::new();
    };
    let arr = match val {
        serde_json::Value::Array(items) => items,
        serde_json::Value::Object(mut map) => map
            .remove("observations")
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default(),
        _ => Vec::new(),
    };
    let mut out = Vec::new();
    for item in arr {
        if let Ok(obs) = serde_json::from_value::<FirstOrderObservation>(item.clone()) {
            if obs.statement.trim().len() >= 12 {
                out.push(obs);
            }
            continue;
        }
        if let Some(stmt) = item
            .as_str()
            .or_else(|| item.get("statement").and_then(serde_json::Value::as_str))
            .map(str::trim)
            .filter(|s| s.len() >= 12)
        {
            let id = item
                .get("id")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map_or_else(|| format!("obs_{}", out.len() + 1), str::to_owned);
            let basis = item
                .get("algebraic_basis")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("structural reformulation")
                .trim()
                .to_owned();
            out.push(FirstOrderObservation {
                id,
                statement: stmt.to_owned(),
                algebraic_basis: basis,
            });
        }
    }
    out
}

/// Extracts and validates an optional AHE `ChangeManifest` from a `CHANGE_MANIFEST:` JSON object
/// or a fenced ```` ```change_manifest ```` block in an LLM response.
#[must_use]
pub fn extract_change_manifest(text: &str) -> Option<brachis_core::ChangeManifest> {
    let raw_json = if let Some(idx) = text.find("```change_manifest") {
        let rest = &text[idx + "```change_manifest".len()..];
        let body = rest.split("```").next()?;
        slice_json_object(body)
    } else if let Some(idx) = text.find("CHANGE_MANIFEST:") {
        slice_json_object(&text[idx + "CHANGE_MANIFEST:".len()..])
    } else {
        None
    }?;
    let manifest: brachis_core::ChangeManifest = serde_json::from_str(raw_json).ok()?;
    manifest.validate().ok()?;
    Some(manifest)
}

/// Extracts and validates a structured `SemanticDelta` from a `SEMANTIC_DELTA:` JSON line
/// or a fenced ```` ```semantic_delta ```` block in an LLM response.
pub(crate) fn extract_semantic_delta(text: &str) -> Option<brachis_core::SemanticDelta> {
    let raw_json = if let Some(idx) = text.find("```semantic_delta") {
        let rest = &text[idx + "```semantic_delta".len()..];
        let body = rest.split("```").next()?;
        slice_json_object(body)
    } else if let Some(idx) = text.find("SEMANTIC_DELTA:") {
        slice_json_object(&text[idx + "SEMANTIC_DELTA:".len()..])
    } else {
        None
    }?;
    let delta: brachis_core::SemanticDelta = serde_json::from_str(raw_json).ok()?;
    if !delta.is_valid_structural() || delta.algebraic_invariant.trim().is_empty() {
        return None;
    }
    Some(delta)
}

fn slice_json_object(input: &str) -> Option<&str> {
    let start = input.find('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, ch) in input[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    let end = start + offset + ch.len_utf8();
                    return Some(&input[start..end]);
                }
            }
            _ => {}
        }
    }
    None
}

fn extract_changes_description(text: &str) -> Option<String> {
    let idx = text.find("Changes Description")?;
    let tail = &text[idx..];
    let end = tail
        .find("<<<<<<< SEARCH")
        .or_else(|| tail.find("```"))
        .unwrap_or(tail.len());
    let s = tail[..end].trim();
    (!s.is_empty()).then(|| s.chars().take(600).collect())
}

fn format_prog(p: &Program) -> String {
    let score = prog_score(p).map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
    let fb = p
        .eval_report
        .as_ref()
        .and_then(|r| r.evidence.trace_summary.as_deref())
        .unwrap_or("(no trace)");
    format!(
        "ID: {}\nScore: {score}\nOp: {:?}\nFeedback: {fb}\n```{}\n{}\n```",
        p.id,
        p.variation_op,
        p.language,
        SecurityFilter::cap_bytes(&SecurityFilter::redact(&p.code), 2_000)
    )
}

fn prog_score(p: &Program) -> Option<f64> {
    p.eval_report
        .as_ref()
        .and_then(|r| r.primary_score)
        .or_else(|| p.metrics.get("combined_score").copied())
}

fn parse_numbered_list(text: &str, max_items: usize) -> Vec<String> {
    let items: Vec<String> = text
        .lines()
        .filter_map(|l| {
            let (num, rest) = l.trim().split_once('.')?;
            (num.chars().all(|c| c.is_ascii_digit()) && !rest.trim().is_empty())
                .then(|| rest.trim().to_owned())
        })
        .take(max_items)
        .collect();
    if items.is_empty() && !text.trim().is_empty() {
        vec![text.trim().to_owned()]
    } else {
        items
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_semantic_delta_validates_structural_fields() {
        let valid = r#"SEMANTIC_DELTA: {"from_mechanism":"naive_loop","to_mechanism":"fenwick_tree","algebraic_invariant":"prefix sums match elementwise sum"}"#;
        let parsed = extract_semantic_delta(valid).expect("valid delta");
        assert_eq!(parsed.from_mechanism, "naive_loop");
        assert_eq!(parsed.to_mechanism, "fenwick_tree");

        let same = r#"SEMANTIC_DELTA: {"from_mechanism":"naive","to_mechanism":"NAIVE","algebraic_invariant":"unchanged"}"#;
        assert!(extract_semantic_delta(same).is_none());

        let missing_inv =
            r#"SEMANTIC_DELTA: {"from_mechanism":"a","to_mechanism":"b","algebraic_invariant":""}"#;
        assert!(extract_semantic_delta(missing_inv).is_none());
    }
}
