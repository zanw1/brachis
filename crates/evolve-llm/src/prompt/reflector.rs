//! Meta-reflection (Shinka 3-stage, ReEvo contrastive, AdaEvolve L3), MCTS-AHD `ThoughtAlign`,
//! EvoX strategy evolution + validation, and LLM `VariationOperator`/`Mutator` with strict diff parsing.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::fs;
use async_trait::async_trait;
use chrono::Utc;
use evolve_core::selection::evox::{RhaiPolicySandbox, StrategyPolicyIr, validate_policy_ir};
use evolve_core::{
    AdaptiveSignal, CandidateId, EvalReport, EvolveError, GlobalProgress, InsightSnapshot,
    MetaReflector, Program, PromptConfig, Proposal, Result, SelectionPlan, StrategyEvolver,
    StrategyPolicy, VariationOpKind, VariationOperator, WindowMetrics,
};
use serde::{Deserialize, Serialize};
use crate::prompt::sampler::{PromptSampler, SecurityFilter, format_evidence};
use crate::prompt::templates::{
    ADAEVOLVE_L3_PARADIGM_SYSTEM, ADAEVOLVE_L3_PARADIGM_USER, EVOX_STRATEGY_MUTATION_SYSTEM,
    EVOX_STRATEGY_MUTATION_USER, MCTS_THOUGHT_ALIGNMENT_USER, REEVO_LONG_REFLECTION_USER,
    REEVO_SHORT_REFLECTION_USER, SHINKA_META_STEP1_SYSTEM, SHINKA_META_STEP1_USER,
    SHINKA_META_STEP2_SYSTEM, SHINKA_META_STEP2_USER, SHINKA_META_STEP3_SYSTEM,
    SHINKA_META_STEP3_USER, render_template,
};
use crate::traits::{LlmProvider, LlmRequest, Mutator};

/// Reflection methodology executed by [`LlmMetaReflector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetaReflectionMode { #[default] Shinka3Stage, ReEvoContrastive, AdaEvolveL3 }

/// Persisted meta-memory state compatible with Shinka's `meta_memory.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectionPersistence {
    pub total_programs_processed: u64,
    pub latest_snapshot: InsightSnapshot,
    #[serde(default)] pub recommendations_history: Vec<String>,
}

impl ReflectionPersistence {
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent).map_err(|e| EvolveError::io_path(parent, e))?; }
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_string_pretty(self)?).map_err(|e| EvolveError::io_path(&tmp, e))?;
        fs::rename(&tmp, path).map_err(|e| EvolveError::io_path(path, e))?;
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Option<Self>> {
        if !path.exists() { return Ok(None); }
        Ok(Some(serde_json::from_str(&fs::read_to_string(path).map_err(|e| EvolveError::io_path(path, e))?)?))
    }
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
    pub fn new(provider: Arc<dyn LlmProvider>, model: impl Into<String>, mode: MetaReflectionMode, max_recommendations: usize) -> Self {
        Self { provider, model: model.into(), mode, max_recommendations: max_recommendations.max(1), max_step1_programs: 12, processed_ids: tokio::sync::Mutex::new(HashSet::new()) }
    }
    pub fn with_max_step1_programs(mut self, count: usize) -> Self { self.max_step1_programs = count.max(1); self }

    async fn ask(&self, sys: Option<&str>, user: String) -> Result<String> {
        Ok(self.provider.generate(&LlmRequest::single_turn(&self.model, sys.map(str::to_owned), user)).await?.text.trim().to_owned())
    }

    /// Runs a concise 3-sentence post-code MCTS-AHD `ThoughtAlign` pass against the evaluated report.
    pub async fn align_thought(&self, proposal: &Proposal, report: &EvalReport, language: &str) -> Result<String> {
        let fitness = report.primary_score.map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
        let code = SecurityFilter::cap_bytes(&SecurityFilter::redact(&proposal.proposed_code), 3_000);
        let artifacts = format_evidence(Some(&report.evidence), 1_500);
        let prompt = render_template(MCTS_THOUGHT_ALIGNMENT_USER, &[("fitness_score", &fitness), ("language", language), ("current_program", &code), ("artifacts", &artifacts)]);
        let text = self.ask(Some("Respond in at most 3 concise sentences aligning the algorithm thought with the code and evaluation result."), prompt).await?;
        Ok(SecurityFilter::cap_bytes(&text, 1_200))
    }

    /// Requests a single AdaEvolve L3 breakthrough paradigm JSON proposal during global stagnation.
    pub async fn propose_paradigm(&self, progress: &GlobalProgress, recent_programs: &[Program]) -> Result<serde_json::Value> {
        let summaries = recent_programs.iter().take(6).map(|p| {
            let s = prog_score(p).map_or_else(|| "N/A".to_owned(), |v| format!("{v:.6}"));
            format!("- {} (score={s}, op={:?})", p.id, p.variation_op)
        }).collect::<Vec<_>>().join("\n");
        let best = progress.best_score.map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
        let stag = progress.stagnation_steps.to_string();
        let raw = self.ask(Some(ADAEVOLVE_L3_PARADIGM_SYSTEM), render_template(ADAEVOLVE_L3_PARADIGM_USER, &[("best_score", &best), ("stagnation_steps", &stag), ("individual_summaries", &summaries)])).await?;
        extract_json_value(&raw).ok_or_else(|| EvolveError::Llm(format!("AdaEvolve L3 returned non-JSON paradigm: {}", raw.chars().take(200).collect::<String>())))
    }

    /// Runs ReEvo short-term contrastive reflection on a `(worse, better)` program pair.
    pub async fn reflect_pair(&self, worse: &Program, better: &Program) -> Result<String> {
        let fmt = |p: &Program| prog_score(p).map_or_else(|| "N/A".to_owned(), |v| format!("{v:.6}"));
        let (ws, bs) = (fmt(worse), fmt(better));
        self.ask(None, render_template(REEVO_SHORT_REFLECTION_USER, &[("worse_score", &ws), ("worse_summary", &format_prog(worse)), ("better_score", &bs), ("better_summary", &format_prog(better))])).await
    }

    async fn reflect_shinka(&self, progress: &GlobalProgress, recent: &[Program], prev: Option<&InsightSnapshot>) -> Result<InsightSnapshot> {
        let mut sorted: Vec<&Program> = recent.iter().collect();
        sorted.sort_by_key(|p| (p.generation, p.iteration_found));
        let mut to_process = Vec::new();
        {
            let mut seen = self.processed_ids.lock().await;
            for p in sorted { if seen.insert(p.id) { to_process.push(p); if to_process.len() >= self.max_step1_programs { break; } } }
        }
        let mut summaries = Vec::with_capacity(to_process.len());
        for p in to_process {
            summaries.push(self.ask(Some(SHINKA_META_STEP1_SYSTEM), render_template(SHINKA_META_STEP1_USER, &[("individual_program_msg", &format_prog(p))])).await?);
        }
        let joined = summaries.join("\n\n");
        let best_info = format!("best_score={:?}, best_id={:?}, evaluations={}", progress.best_score, progress.best_candidate_id, progress.total_evaluations);
        let summary = self.ask(Some(SHINKA_META_STEP2_SYSTEM), render_template(SHINKA_META_STEP2_USER, &[("individual_summaries", &joined), ("previous_insights", prev.map_or("(none)", |p| p.summary.as_str())), ("best_program_info", &best_info)])).await?;
        let prev_recs = prev.map(|p| p.recommendations.join("\n")).filter(|s| !s.is_empty()).unwrap_or_else(|| "(none)".to_owned());
        let max_s = self.max_recommendations.to_string();
        let step3 = self.ask(Some(SHINKA_META_STEP3_SYSTEM), render_template(SHINKA_META_STEP3_USER, &[("global_insights", &summary), ("previous_recommendations", &prev_recs), ("best_program_info", &best_info), ("max_recommendations", &max_s)])).await?;
        Ok(InsightSnapshot {
            iteration: progress.iteration, summary, recommendations: parse_numbered_list(&step3, self.max_recommendations),
            avoid_patterns: prev.map_or_else(Vec::new, |p| p.avoid_patterns.clone()),
            promising_patterns: prev.map_or_else(Vec::new, |p| p.promising_patterns.clone()),
            short_term_notes: summaries, long_term_notes: prev.map_or_else(Vec::new, |p| p.long_term_notes.clone()), updated_at: Utc::now(),
        })
    }

    async fn reflect_reevo(&self, progress: &GlobalProgress, recent: &[Program], prev: Option<&InsightSnapshot>) -> Result<InsightSnapshot> {
        let mut sorted: Vec<&Program> = recent.iter().collect();
        sorted.sort_by(|a, b| prog_score(a).unwrap_or(f64::NEG_INFINITY).total_cmp(&prog_score(b).unwrap_or(f64::NEG_INFINITY)));
        let mut short_notes = prev.map(|p| p.short_term_notes.clone()).unwrap_or_default();
        if sorted.len() >= 2 { short_notes.push(self.reflect_pair(sorted[0], sorted[sorted.len() - 1]).await?); }
        if short_notes.len() > 5 { let keep = short_notes.len() - 5; short_notes.drain(0..keep); }
        let prev_long = prev.map(|p| p.long_term_notes.join("\n")).filter(|s| !s.is_empty()).unwrap_or_else(|| "(none)".to_owned());
        let hints = short_notes.iter().map(|s| format!("- {s}")).collect::<Vec<_>>().join("\n");
        let long_text = self.ask(None, render_template(REEVO_LONG_REFLECTION_USER, &[("previous_insights", &prev_long), ("short_term_hints", &hints)])).await?;
        Ok(InsightSnapshot {
            iteration: progress.iteration, summary: long_text.clone(),
            recommendations: if long_text.is_empty() { Vec::new() } else { vec![long_text.clone()] },
            avoid_patterns: Vec::new(), promising_patterns: Vec::new(),
            short_term_notes: short_notes, long_term_notes: vec![long_text], updated_at: Utc::now(),
        })
    }
}

#[async_trait]
impl MetaReflector for LlmMetaReflector {
    async fn reflect(&self, progress: &GlobalProgress, recent: &[Program], prev: Option<&InsightSnapshot>) -> Result<InsightSnapshot> {
        match self.mode {
            MetaReflectionMode::Shinka3Stage => self.reflect_shinka(progress, recent, prev).await,
            MetaReflectionMode::ReEvoContrastive => self.reflect_reevo(progress, recent, prev).await,
            MetaReflectionMode::AdaEvolveL3 => {
                let p = self.propose_paradigm(progress, recent).await?;
                let idea = p.get("idea").and_then(|v| v.as_str()).unwrap_or("breakthrough").to_owned();
                let desc = p.get("description").and_then(|v| v.as_str()).unwrap_or("").to_owned();
                Ok(InsightSnapshot {
                    iteration: progress.iteration, summary: format!("L3 paradigm shift: {idea} — {desc}"),
                    recommendations: vec![format!("Implement paradigm: {idea} ({desc})")],
                    avoid_patterns: prev.map_or_else(Vec::new, |x| x.avoid_patterns.clone()),
                    promising_patterns: vec![idea], short_term_notes: vec![p.to_string()],
                    long_term_notes: prev.map_or_else(Vec::new, |x| x.long_term_notes.clone()), updated_at: Utc::now(),
                })
            }
        }
    }
}

/// Validates an evolved [`StrategyPolicy`] via `validate_policy_ir` and optional `RhaiPolicySandbox`.
pub fn validate_strategy_policy(policy: &StrategyPolicy, signal: &AdaptiveSignal, window: &WindowMetrics) -> Result<()> {
    let ir = StrategyPolicyIr {
        parent_strategy: "three_way_ratio".to_owned(),
        exploration_ratio: policy.parameters.get("exploration_ratio").copied().unwrap_or(0.2),
        exploitation_ratio: policy.parameters.get("exploitation_ratio").copied().unwrap_or(0.7),
        migration_rate: policy.parameters.get("migration_rate").copied().unwrap_or(0.1),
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
pub struct LlmStrategyEvolver { provider: Arc<dyn LlmProvider>, model: String }

impl LlmStrategyEvolver {
    pub fn new(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self { Self { provider, model: model.into() } }
}

#[async_trait]
impl StrategyEvolver for LlmStrategyEvolver {
    async fn evolve_strategy(&self, current: &StrategyPolicy, window: &WindowMetrics, insights: Option<&InsightSnapshot>) -> Result<StrategyPolicy> {
        let prompt = render_template(EVOX_STRATEGY_MUTATION_USER, &[
            ("current_strategy", &serde_json::to_string_pretty(current)?),
            ("window_metrics", &serde_json::to_string_pretty(window)?),
            ("insights", insights.map_or("(none)", |i| i.summary.as_str())),
        ]);
        let resp = self.provider.generate(&LlmRequest::single_turn(&self.model, Some(EVOX_STRATEGY_MUTATION_SYSTEM.to_owned()), prompt)).await?;
        let val = extract_json_value(&resp.text).ok_or_else(|| EvolveError::Llm("EvoX strategy evolver returned no valid JSON policy".into()))?;
        let mut next: StrategyPolicy = serde_json::from_value(val).map_err(|e| EvolveError::Llm(format!("failed to parse evolved StrategyPolicy: {e}")))?;
        next.version = current.version.saturating_add(1);
        next.exploration_coeff = next.exploration_coeff.clamp(0.05, 5.0);
        for w in next.operator_weights.values_mut() { if !w.is_finite() || *w < 0.0 { *w = 0.0; } }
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
    pub fn new(provider: Arc<dyn LlmProvider>, sampler: PromptSampler, prompt_config: PromptConfig, model: impl Into<String>) -> Self {
        Self { provider, sampler, prompt_config, model: model.into(), temperature: None, max_tokens: None }
    }
    pub fn with_temperature(mut self, temperature: f64) -> Self { self.temperature = Some(temperature); self }
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self { self.max_tokens = Some(max_tokens); self }
}

/// Copies MCTS lineage context (`mcts_node_id`, `thought`) from `prompt_context` into proposal metadata.
pub(crate) fn forward_mcts_context(plan: &SelectionPlan, proposal: &mut Proposal) {
    for key in ["mcts_node_id", "thought"] {
        if let Some(v) = plan.prompt_context.get(key) {
            proposal.metadata.entry(key.to_owned()).or_insert_with(|| v.clone());
        }
    }
    if proposal.thought.is_none() && let Some(th) = plan.prompt_context.get("thought").and_then(|v| v.as_str()) {
        proposal.thought = Some(th.to_owned());
    }
}

#[async_trait]
impl Mutator for LlmVariationOperator {
    async fn mutate(&self, plan: &SelectionPlan, parent: Option<&Program>, inspirations: &[&Program], insights: Option<&InsightSnapshot>, error_feedback: Option<&str>) -> Result<Proposal> {
        let evidence = parent.and_then(|p| p.eval_report.as_ref().map(|r| &r.evidence));
        let nonce = parent.map_or(0, |p| p.iteration_found.wrapping_add(p.offspring_count));
        let rendered = self.sampler.build_prompt(plan, parent, inspirations, evidence, insights, &self.prompt_config, error_feedback, nonce);
        let mut req = LlmRequest::single_turn(&self.model, Some(rendered.system_message), rendered.user_message);
        req.temperature = self.temperature; req.max_tokens = self.max_tokens; req.enable_prompt_cache = true;
        let resp = self.provider.generate(&req).await?;
        let base_code = parent.map_or("", |p| p.code.as_str());
        let (proposed_code, diff_patch) = extract_proposed_code(base_code, &resp.text, plan.variation_op, parent.map_or("python", |p| p.language.as_str()))?;
        let toks = resp.usage.effective_total_tokens();
        let metadata = BTreeMap::from([
            ("total_tokens".to_owned(), serde_json::json!(toks)),
            ("tokens_used".to_owned(), serde_json::json!(toks)),
            ("template_variant".to_owned(), serde_json::json!(rendered.template_variant)),
        ]);
        let mut prop = Proposal {
            id: CandidateId::new(), parent_id: plan.parent_id, secondary_parent_ids: plan.secondary_parents.clone(),
            island_id: plan.island_id, variation_op: plan.variation_op, proposed_code, diff_patch,
            rationale: extract_changes_description(&resp.text), thought: resp.thought, model: Some(resp.model),
            cost_usd: Some(resp.cost_usd), latency_ms: Some(resp.latency_ms), tpe_trial: plan.tpe_trial.clone(),
            candidate_files: BTreeMap::new(), entrypoint_path: None, paradigm: None, search_mode: None, metadata,
        };
        forward_mcts_context(plan, &mut prop);
        Ok(prop)
    }
}

#[async_trait]
impl VariationOperator for LlmVariationOperator {
    async fn propose(&self, plan: &SelectionPlan, parent: Option<&Program>, inspirations: &[&Program], insights: Option<&InsightSnapshot>) -> Result<Proposal> {
        self.mutate(plan, parent, inspirations, insights, None).await
    }
}

/// Extracts strict standalone SEARCH/REPLACE diff blocks via `evolve_core::code::extract_diffs`.
pub fn parse_search_replace_blocks(text: &str) -> Vec<(String, String)> {
    evolve_core::code::extract_diffs(text).map(|bs| bs.into_iter().map(|b| (b.search, b.replace)).collect()).unwrap_or_default()
}

/// Applies parsed SEARCH/REPLACE blocks via `evolve_core::code::apply_diff_blocks` (all blocks must match).
pub fn apply_search_replace_blocks(source: &str, blocks: &[(String, String)]) -> Result<String> {
    if blocks.is_empty() { return Err(EvolveError::Variation("no SEARCH/REPLACE blocks found in LLM output".into())); }
    let dbs: Vec<_> = blocks.iter().map(|(s, r)| evolve_core::code::DiffBlock { search: s.clone(), replace: r.clone() }).collect();
    let (updated, applied) = evolve_core::code::apply_diff_blocks(source, &dbs);
    if applied < dbs.len() { return Err(EvolveError::Variation(format!("only {applied}/{} SEARCH/REPLACE blocks matched parent program", dbs.len()))); }
    Ok(updated)
}

/// Extracts a fenced code block using `evolve_core::code::parse_full_rewrite`.
pub fn extract_fenced_code(text: &str) -> Option<String> { evolve_core::code::parse_full_rewrite(text, "") }

fn extract_proposed_code(parent_code: &str, text: &str, op: VariationOpKind, lang: &str) -> Result<(String, Option<String>)> {
    if text.contains("<<<<<<< SEARCH") || text.contains(">>>>>>> REPLACE") {
        let dbs = evolve_core::code::extract_diffs(text).map_err(|e| EvolveError::Variation(format!("malformed SEARCH/REPLACE diff: {e}")))?;
        if !dbs.is_empty() {
            let (updated, applied) = evolve_core::code::apply_diff_blocks(parent_code, &dbs);
            if applied == 0 || applied < dbs.len() { return Err(EvolveError::Variation(format!("only {applied}/{} SEARCH/REPLACE blocks matched parent program", dbs.len()))); }
            return Ok((updated, Some(text.to_owned())));
        }
    }
    if let Some(code) = evolve_core::code::parse_full_rewrite(text, lang).or_else(|| evolve_core::code::parse_full_rewrite(text, "")) && !code.trim().is_empty() {
        return Ok((code, None));
    }
    if op == VariationOpKind::Diff && !parent_code.is_empty() { return Err(EvolveError::Variation("diff response contained neither valid SEARCH/REPLACE blocks nor fenced code".into())); }
    let trimmed = text.trim();
    if trimmed.is_empty() { return Err(EvolveError::Variation("LLM returned empty proposal".into())); }
    Ok((trimmed.to_owned(), None))
}

fn extract_json_value(text: &str) -> Option<serde_json::Value> {
    serde_json::from_str(text.trim()).ok()
        .or_else(|| extract_fenced_code(text).and_then(|c| serde_json::from_str(c.trim()).ok()))
        .or_else(|| { let (s, e) = (text.find('{')?, text.rfind('}')?); (e > s).then(|| serde_json::from_str(&text[s..=e]).ok())? })
}

fn extract_changes_description(text: &str) -> Option<String> {
    let idx = text.find("Changes Description")?;
    let tail = &text[idx..];
    let end = tail.find("<<<<<<< SEARCH").or_else(|| tail.find("```")).unwrap_or(tail.len());
    let s = tail[..end].trim();
    (!s.is_empty()).then(|| s.chars().take(600).collect())
}

fn format_prog(p: &Program) -> String {
    let score = prog_score(p).map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
    let fb = p.eval_report.as_ref().and_then(|r| r.evidence.trace_summary.as_deref()).unwrap_or("(no trace)");
    format!("ID: {}\nScore: {score}\nOp: {:?}\nFeedback: {fb}\n```{}\n{}\n```", p.id, p.variation_op, p.language, SecurityFilter::cap_bytes(&SecurityFilter::redact(&p.code), 2_000))
}

fn prog_score(p: &Program) -> Option<f64> {
    p.eval_report.as_ref().and_then(|r| r.primary_score).or_else(|| p.metrics.get("combined_score").copied())
}

fn parse_numbered_list(text: &str, max_items: usize) -> Vec<String> {
    let items: Vec<String> = text.lines().filter_map(|l| {
        let (num, rest) = l.trim().split_once('.')?;
        (num.chars().all(|c| c.is_ascii_digit()) && !rest.trim().is_empty()).then(|| rest.trim().to_owned())
    }).take(max_items).collect();
    if items.is_empty() && !text.trim().is_empty() { vec![text.trim().to_owned()] } else { items }
}
