//! Autonomous async evolution runner uniting bounded-concurrency execution, virtual loss,
//! Reflexion retries, novelty gating, GEPA 3-way merges, MCTS `ThoughtAlign`, EvoX hot-swap, and checkpoints.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use chrono::Utc;
use evolve_core::{
    AcceptanceGate, AdaptiveSignal, ArchiveIndex, ArmOutcome, ArmScheduler, CandidateId,
    EngineHandle, EvalPipeline, EvalTier, EvolutionConfig, EvolveError, GateDecision,
    GlobalProgress, InsightSnapshot, IslandId, IslandScope, MetaReflector, ParentSelector,
    PreEvalGate, PreGateVerdict, Preset, Program, Result, RunId, SandboxHandle,
    ScopePolicy, StrategyEvolver, StrategyPolicy, VariationOpKind,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::{Mutex, Semaphore, watch};
use tracing::{info, warn};
use crate::prompt::reflector::{LlmMetaReflector, LlmStrategyEvolver, forward_mcts_context, validate_strategy_policy};
use crate::prompt::templates::{SHINKA_NOVELTY_SYSTEM, SHINKA_NOVELTY_USER, render_template};
use crate::providers::budget::BudgetGuard;
use crate::traits::{EmbeddingProvider, LlmProvider, LlmRequest, Mutator};

/// Execution policy controlling concurrency, retries, novelty checks, and checkpointing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerConfig {
    pub run_id: RunId, pub max_iterations: u64, pub concurrency: usize, pub max_patch_attempts: usize,
    pub checkpoint_interval: u64, pub meta_reflect_interval: Option<u64>,
    pub novelty_cosine_threshold: f32, pub novelty_edit_similarity_threshold: f32,
    pub use_llm_novelty_judge: bool, pub eval_tier: EvalTier, pub state_dir: PathBuf, pub scope_policy: ScopePolicy,
}
impl Default for RunnerConfig {
    fn default() -> Self {
        Self { run_id: RunId::new(), max_iterations: 20, concurrency: 4, max_patch_attempts: 3, checkpoint_interval: 5, meta_reflect_interval: None, novelty_cosine_threshold: 0.96, novelty_edit_similarity_threshold: 0.98, use_llm_novelty_judge: false, eval_tier: EvalTier::Full, state_dir: PathBuf::from(".evolve"), scope_policy: ScopePolicy::default() }
    }
}

/// Persisted snapshot supporting `--resume` recovery across process restarts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerCheckpoint {
    pub run_id: RunId, pub iteration: u64, pub total_evaluations: u64, pub accepted_count: u64, pub rejected_count: u64,
    pub best_score: Option<f64>, pub best_candidate_id: Option<CandidateId>, pub spent_tokens: u64, pub spent_usd: f64,
    pub spent_ai_credits: f64, pub programs: Vec<Program>, pub insights: Option<InsightSnapshot>,
    pub bandit_state: Option<serde_json::Value>, pub saved_at: chrono::DateTime<Utc>,
}
impl RunnerCheckpoint {
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() { fs::create_dir_all(p).map_err(|e| EvolveError::io_path(p, e))?; }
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

/// Summary statistics returned when [`AutonomousRunner::run`] or [`AutonomousRunner::run_engine`] exits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerStats {
    pub run_id: RunId, pub completed_iterations: u64, pub total_evaluations: u64, pub accepted_count: u64,
    pub rejected_count: u64, pub patch_failures: u64, pub novelty_rejections: u64, pub best_score: Option<f64>,
    pub best_candidate_id: Option<CandidateId>, pub spent_tokens: u64, pub spent_usd: f64,
    pub stopped_by_budget: bool, pub stopped_by_signal: bool, pub checkpoint_path: PathBuf,
}

/// Tracks submitted vs. completed counts per arm for Shinka async virtual loss `max(submitted, completed)`.
#[derive(Debug, Default, Clone)]
pub struct VirtualLossTracker { submitted: HashMap<String, u64>, completed: HashMap<String, u64> }
impl VirtualLossTracker {
    pub fn reserve(&mut self, arm: &str) -> u64 { let e = self.submitted.entry(arm.to_owned()).or_insert(0); *e += 1; (*e).max(self.completed.get(arm).copied().unwrap_or(0)) }
    pub fn complete(&mut self, arm: &str) -> u64 { let e = self.completed.entry(arm.to_owned()).or_insert(0); *e += 1; self.submitted.get(arm).copied().unwrap_or(0).max(*e) }
    pub fn effective_count(&self, arm: &str) -> u64 { self.submitted.get(arm).copied().unwrap_or(0).max(self.completed.get(arm).copied().unwrap_or(0)) }
}

/// Operator-conditioned novelty filter combining edit similarity, optional embeddings, and LLM judge.
pub struct NoveltyFilter {
    embedder: Option<Arc<dyn EmbeddingProvider>>, judge_llm: Option<Arc<dyn LlmProvider>>,
    cosine_threshold: f32, edit_threshold: f32,
}
impl NoveltyFilter {
    pub fn new(embedder: Option<Arc<dyn EmbeddingProvider>>, judge_llm: Option<Arc<dyn LlmProvider>>, cosine_threshold: f32, edit_threshold: f32) -> Self {
        Self { embedder, judge_llm, cosine_threshold, edit_threshold }
    }
    pub const fn is_strict_op(op: VariationOpKind) -> bool {
        matches!(op, VariationOpKind::E1Explore | VariationOpKind::FullRewrite | VariationOpKind::Seed)
    }
    pub async fn check(&self, op: VariationOpKind, proposed: &str, language: &str, existing: &[String]) -> Result<bool> {
        if existing.is_empty() { return Ok(true); }
        if !Self::is_strict_op(op) { return Ok(!existing.iter().any(|c| c == proposed)); }
        let (mut nearest, mut best_sim) = (None, 0.0f32);
        for ex in existing {
            if ex == proposed { return Ok(false); }
            let sim = similar::TextDiff::from_lines(ex, proposed).ratio();
            if nearest.is_none() || sim > best_sim { best_sim = sim; nearest = Some(ex.as_str()); }
            if sim >= self.edit_threshold { return Ok(false); }
        }
        if let Some(emb) = &self.embedder {
            let mut texts = vec![proposed.to_owned()];
            texts.extend(existing.iter().take(16).cloned());
            let vecs = emb.embed(&texts).await?;
            if let Some(cv) = vecs.first() && vecs.iter().skip(1).any(|ov| cosine_similarity(cv, ov) >= self.cosine_threshold) { return Ok(false); }
        }
        if let (Some(llm), Some(near)) = (&self.judge_llm, nearest) {
            let prompt = render_template(SHINKA_NOVELTY_USER, &[("language", language), ("existing_code", near), ("proposed_code", proposed)]);
            let up = llm.generate(&LlmRequest::single_turn(llm.default_model(), Some(SHINKA_NOVELTY_SYSTEM.to_owned()), prompt)).await?.text.trim().to_ascii_uppercase();
            if !(up.starts_with("NOVEL") || up.starts_with("**NOVEL**") || up.starts_with("VERDICT: NOVEL")) { return Ok(false); }
        }
        Ok(true)
    }
}

/// Computes cosine similarity between two equal-length vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() { return 0.0; }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) { let (xf, yf) = (x as f64, y as f64); dot += xf * yf; na += xf * xf; nb += yf * yf; }
    if na <= 0.0 || nb <= 0.0 { 0.0 } else { (dot / (na.sqrt() * nb.sqrt())) as f32 }
}

struct RunnerState {
    archive: Box<dyn ArchiveIndex>, selector: Box<dyn ParentSelector>, bandit: Option<Box<dyn ArmScheduler<String>>>,
    virtual_loss: VirtualLossTracker, programs_history: Vec<Program>, insights: Option<InsightSnapshot>,
    best_score: Option<f64>, best_candidate_id: Option<CandidateId>, total_evaluations: u64,
    accepted_count: u64, rejected_count: u64, patch_failures: u64, novelty_rejections: u64,
    last_checkpoint_iter: u64, stopped_by_budget: bool, stopped_by_signal: bool,
}

/// Autonomous concurrent evolution runner supporting both standalone traits and [`EngineHandle`].
pub struct AutonomousRunner {
    config: RunnerConfig, mutator: Arc<dyn Mutator>, pre_gate: Arc<dyn PreEvalGate>,
    evaluator: Arc<dyn EvalPipeline>, accept_gate: Arc<dyn AcceptanceGate>, budget: BudgetGuard,
    reflector: Option<Arc<dyn MetaReflector>>, novelty: NoveltyFilter, arms: Vec<String>, state: Arc<Mutex<RunnerState>>,
}

impl AutonomousRunner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(config: RunnerConfig, archive: Box<dyn ArchiveIndex>, selector: Box<dyn ParentSelector>, mutator: Arc<dyn Mutator>, pre_gate: Arc<dyn PreEvalGate>, evaluator: Arc<dyn EvalPipeline>, accept_gate: Arc<dyn AcceptanceGate>, budget: BudgetGuard) -> Self {
        Self {
            config, mutator, pre_gate, evaluator, accept_gate, budget, reflector: None,
            novelty: NoveltyFilter::new(None, None, 0.96, 0.98), arms: vec!["default".to_owned()],
            state: Arc::new(Mutex::new(RunnerState {
                archive, selector, bandit: None, virtual_loss: VirtualLossTracker::default(), programs_history: Vec::new(),
                insights: None, best_score: None, best_candidate_id: None, total_evaluations: 0, accepted_count: 0,
                rejected_count: 0, patch_failures: 0, novelty_rejections: 0, last_checkpoint_iter: 0,
                stopped_by_budget: false, stopped_by_signal: false,
            })),
        }
    }
    pub fn with_bandit(mut self, bandit: Box<dyn ArmScheduler<String>>, arms: Vec<String>) -> Self {
        if !arms.is_empty() { self.arms = arms; }
        if let Ok(mut g) = self.state.try_lock() { g.bandit = Some(bandit); }
        self
    }
    pub fn with_reflector(mut self, reflector: Arc<dyn MetaReflector>) -> Self { self.reflector = Some(reflector); self }
    pub fn with_novelty_filter(mut self, filter: NoveltyFilter) -> Self { self.novelty = filter; self }
    pub fn checkpoint_path(&self) -> PathBuf { self.config.state_dir.join("checkpoint.json") }

    pub async fn seed_program(&self, program: Program) -> Result<()> {
        let mut st = self.state.lock().await;
        if let Some(s) = prog_score(&program) && st.best_score.is_none_or(|b| s > b) { st.best_score = Some(s); st.best_candidate_id = Some(program.id); }
        st.programs_history.push(program.clone());
        let _ = st.archive.admit(program)?;
        Ok(())
    }

    pub async fn resume_from_checkpoint(&self) -> Result<u64> {
        let Some(cp) = RunnerCheckpoint::load(&self.checkpoint_path())? else { return Ok(0); };
        self.budget.seed_spent(cp.spent_tokens, cp.spent_usd, cp.spent_ai_credits);
        let mut st = self.state.lock().await;
        st.total_evaluations = cp.total_evaluations; st.accepted_count = cp.accepted_count; st.rejected_count = cp.rejected_count;
        st.best_score = cp.best_score; st.best_candidate_id = cp.best_candidate_id; st.insights = cp.insights; st.last_checkpoint_iter = cp.iteration;
        if let (Some(b), Some(bs)) = (st.bandit.as_mut(), cp.bandit_state.as_ref()) { let _ = b.import_state(bs); }
        for p in cp.programs { st.programs_history.push(p.clone()); let _ = st.archive.admit(p); }
        info!(iteration = cp.iteration, "resumed from checkpoint");
        Ok(cp.iteration)
    }

    pub async fn save_checkpoint(&self, iteration: u64) -> Result<()> {
        let st = self.state.lock().await;
        build_checkpoint(&self.config.run_id, iteration, &st, &self.budget.snapshot()).save_atomic(&self.checkpoint_path())
    }

    /// Drives an [`EngineHandle`] end-to-end with GEPA 3-way merges, MCTS `ThoughtAlign`,
    /// EvoX strategy hot-swap (IR + Rhai sandbox validation), `mcts_node_id` forwarding, and checkpoints.
    pub async fn run_engine(
        engine: EngineHandle,
        mutator: Arc<dyn Mutator>,
        reflector: Option<Arc<LlmMetaReflector>>,
        evolver: Option<Arc<LlmStrategyEvolver>>,
        budget: BudgetGuard,
        cfg: &EvolutionConfig,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> Result<RunnerStats> {
        let sem = Arc::new(Semaphore::new(cfg.evaluator.parallel_evaluations.max(1)));
        let max_patch_attempts = cfg.evaluator.max_retries.max(1) as usize;
        let max_iters = cfg.max_iterations;
        let next_iter = Arc::new(AtomicU64::new(engine.status().await?.iteration));
        let patch_failures = Arc::new(AtomicU64::new(0));
        let halted = Arc::new(AtomicBool::new(false));
        let evo_guard = Arc::new(Mutex::new(()));
        let gepa_every = match cfg.preset { Preset::Gepa => 2, Preset::Hybrid => 3, _ => 0 };
        let default_lang = cfg.language.clone().unwrap_or_else(|| "python".to_owned());
        let mut join_set = tokio::task::JoinSet::new();

        while !*shutdown_rx.borrow() && !budget.is_exhausted() && !halted.load(Ordering::SeqCst) && next_iter.load(Ordering::SeqCst) < max_iters {
            tokio::select! {
                _ = shutdown_rx.changed() => { if *shutdown_rx.borrow() { break; } }
                permit = Arc::clone(&sem).acquire_owned() => {
                    let Ok(permit) = permit else { break };
                    if halted.load(Ordering::SeqCst) { drop(permit); break; }
                    let cur = next_iter.fetch_add(1, Ordering::SeqCst);
                    if cur >= max_iters { drop(permit); break; }
                    let (eng, mut_op, refl, evo, b, eg, pf, halt_flag, lang) = (engine.clone(), Arc::clone(&mutator), reflector.clone(), evolver.clone(), budget.clone(), Arc::clone(&evo_guard), Arc::clone(&patch_failures), Arc::clone(&halted), default_lang.clone());
                    join_set.spawn(async move {
                        let _permit = permit;
                        if b.is_exhausted() || halt_flag.load(Ordering::SeqCst) { return; }
                        // Zero-LLM GEPA 3-way lineage merge before invoking an LLM on Gepa/Hybrid presets.
                        if gepa_every > 0 && cur.is_multiple_of(gepa_every) && let Some(merge_prop) = eng.try_gepa_merge().await {
                            let _ = eng.evaluate_and_commit(merge_prop, None).await;
                            return;
                        }
                        let ticket = match eng.next_task().await {
                            Ok(t) => t,
                            Err(err) if is_halt_error(&err) => {
                                info!(error = %err, "engine halted; stopping dispatch loop");
                                halt_flag.store(true, Ordering::SeqCst);
                                return;
                            }
                            Err(err) => {
                                warn!(error = %err, "next_task failed");
                                return;
                            }
                        };
                        let insp_refs: Vec<&Program> = ticket.inspirations.iter().collect();
                        let mut last_err = None;
                        let mut prop = None;
                        for _ in 0..max_patch_attempts {
                            if b.is_exhausted() || halt_flag.load(Ordering::SeqCst) { return; }
                            match mut_op.mutate(&ticket.selection, ticket.parent.as_ref(), &insp_refs, ticket.insights.as_ref(), last_err.as_deref()).await {
                                Ok(p) => { prop = Some(p); break; }
                                Err(EvolveError::Cancelled(_)) => return,
                                Err(e) => last_err = Some(e.to_string()),
                            }
                        }
                        let Some(mut proposal) = prop else { pf.fetch_add(1, Ordering::SeqCst); return; };
                        // Guarantee MCTS node linkage reaches Governor::evaluate_and_commit.
                        forward_mcts_context(&ticket.selection, &mut proposal);
                        let prop_op = proposal.variation_op;
                        let prop_snap = proposal.clone();
                        let prop_lang = ticket.parent.as_ref().map_or(lang.as_str(), |p| p.language.as_str()).to_owned();
                        let Ok(committed) = eng.evaluate_and_commit_with_tier(proposal, None, Some(ticket.recommended_tier)).await else { return };
                        // MCTS-AHD post-code ThoughtAlign update.
                        if prop_op == VariationOpKind::MctsExpand && let Some(r) = &refl
                            && !b.is_exhausted() && let Ok(aligned) = r.align_thought(&prop_snap, &committed.report, &prop_lang).await
                            && !aligned.trim().is_empty()
                        {
                            let _ = eng.update_mcts_thought(committed.candidate_id, &aligned).await;
                        }
                        // EvoX strategy hot-swap with policy IR + Rhai sandbox validation.
                        if let Some(ev) = &evo && !b.is_exhausted() && eng.needs_strategy_evolution().await && let Ok(_g) = eg.try_lock() {
                            let win = eng.current_window_metrics().await;
                            let cur_policy = ticket.strategy_policy.clone().unwrap_or_else(default_strategy_policy);
                            match ev.evolve_strategy(&cur_policy, &win, ticket.insights.as_ref()).await {
                                Ok(next_pol) => match validate_strategy_policy(&next_pol, &ticket.adaptive_signal, &win) {
                                    Ok(()) => { let _ = eng.record_strategy(next_pol, Some(win)).await; }
                                    Err(err) => warn!(error = %err, "rejected invalid evolved strategy policy"),
                                },
                                Err(err) => warn!(error = %err, "EvoX strategy evolution failed"),
                            }
                        }
                        // Periodic meta-reflection.
                        if let Some(r) = &refl && !b.is_exhausted() && committed.progress.total_evaluations.is_multiple_of(10) {
                            let recent = eng.search_archive(evolve_core::storage::sqlite::CandidateQuery { limit: 6, ..Default::default() }).await.unwrap_or_default();
                            if let Ok(ins) = r.reflect(&committed.progress, &recent, ticket.insights.as_ref()).await {
                                let _ = eng.record_insight(ins).await;
                            }
                        }
                    });
                }
            }
        }
        while join_set.join_next().await.is_some() {}
        engine.checkpoint().await?;
        let st = engine.status().await?;
        let bsnap = budget.snapshot();
        Ok(RunnerStats {
            run_id: st.run_id, completed_iterations: st.iteration, total_evaluations: st.total_evaluations,
            accepted_count: st.accepted_count, rejected_count: st.rejected_count,
            patch_failures: patch_failures.load(Ordering::SeqCst), novelty_rejections: 0,
            best_score: st.best_score, best_candidate_id: st.best_candidate_id,
            spent_tokens: bsnap.spent_tokens, spent_usd: bsnap.spent_usd,
            stopped_by_budget: budget.is_exhausted(), stopped_by_signal: *shutdown_rx.borrow(),
            checkpoint_path: cfg.state_dir.join("evolve.db"),
        })
    }

    pub async fn run(&self, start_iter: u64, mut shutdown_rx: watch::Receiver<bool>) -> Result<RunnerStats> {
        fs::create_dir_all(&self.config.state_dir).map_err(|e| EvolveError::io_path(&self.config.state_dir, e))?;
        let sem = Arc::new(Semaphore::new(self.config.concurrency.max(1)));
        let next_iter = Arc::new(AtomicU64::new(start_iter));
        let max_iter = self.config.max_iterations;
        let (cp_path, events_path) = (self.checkpoint_path(), self.config.state_dir.join("runner_events.jsonl"));
        let mut join_set = tokio::task::JoinSet::new();

        loop {
            if *shutdown_rx.borrow() { self.state.lock().await.stopped_by_signal = true; break; }
            if self.budget.is_exhausted() { self.state.lock().await.stopped_by_budget = true; break; }
            if next_iter.load(Ordering::SeqCst) >= max_iter { break; }
            tokio::select! {
                _ = shutdown_rx.changed() => { if *shutdown_rx.borrow() { self.state.lock().await.stopped_by_signal = true; break; } }
                permit = Arc::clone(&sem).acquire_owned() => {
                    let permit = permit.map_err(|_| EvolveError::Internal("runner semaphore closed".into()))?;
                    let cur = next_iter.fetch_add(1, Ordering::SeqCst);
                    if cur >= max_iter { drop(permit); break; }
                    let nov = NoveltyFilter::new(self.novelty.embedder.clone(), self.novelty.judge_llm.clone(), self.novelty.cosine_threshold, self.novelty.edit_threshold);
                    let (mutator, pre_gate, evaluator, accept_gate, reflector, budget, state, cfg, arms, cp_t, ev_t) = (
                        Arc::clone(&self.mutator), Arc::clone(&self.pre_gate), Arc::clone(&self.evaluator), Arc::clone(&self.accept_gate),
                        self.reflector.clone(), self.budget.clone(), Arc::clone(&self.state), self.config.clone(), self.arms.clone(), cp_path.clone(), events_path.clone(),
                    );
                    join_set.spawn(async move {
                        let _permit = permit;
                        execute_iteration(cur, &cfg, &arms, state, mutator, pre_gate, evaluator, accept_gate, reflector, budget, nov, &cp_t, &ev_t).await;
                    });
                }
            }
        }
        while join_set.join_next().await.is_some() {}
        let final_iter = next_iter.load(Ordering::SeqCst).min(max_iter);
        self.save_checkpoint(final_iter).await?;
        let st = self.state.lock().await;
        let bsnap = self.budget.snapshot();
        Ok(RunnerStats {
            run_id: self.config.run_id.clone(), completed_iterations: final_iter, total_evaluations: st.total_evaluations,
            accepted_count: st.accepted_count, rejected_count: st.rejected_count, patch_failures: st.patch_failures,
            novelty_rejections: st.novelty_rejections, best_score: st.best_score, best_candidate_id: st.best_candidate_id,
            spent_tokens: bsnap.spent_tokens, spent_usd: bsnap.spent_usd, stopped_by_budget: st.stopped_by_budget || self.budget.is_exhausted(),
            stopped_by_signal: st.stopped_by_signal, checkpoint_path: cp_path,
        })
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_iteration(
    iteration: u64, cfg: &RunnerConfig, arms: &[String], state: Arc<Mutex<RunnerState>>,
    mutator: Arc<dyn Mutator>, pre_gate: Arc<dyn PreEvalGate>, evaluator: Arc<dyn EvalPipeline>,
    accept_gate: Arc<dyn AcceptanceGate>, reflector: Option<Arc<dyn MetaReflector>>,
    budget: BudgetGuard, novelty: NoveltyFilter, cp_path: &Path, events_path: &Path,
) {
    if budget.is_exhausted() { state.lock().await.stopped_by_budget = true; return; }
    let (plan, parent_opt, inspirations, insights, existing_codes, selected_arm, vloss_count) = {
        let mut st = state.lock().await;
        let island_id = IslandId::new((iteration as usize) % st.archive.populations().len().max(1));
        let signal = AdaptiveSignal { island_id: Some(island_id), iteration, global_progress: iteration as f64 / cfg.max_iterations.max(1) as f64, ..Default::default() };
        let plan = { let sr = &mut *st; match sr.selector.select(sr.archive.as_ref(), island_id, &signal) { Ok(p) => p, Err(e) => { warn!(iteration, error = %e, "parent selector failed"); return; } } };
        let parent = plan.parent_id.and_then(|id| st.archive.get(id).cloned());
        let inspirations: Vec<Program> = plan.inspirations.iter().filter_map(|id| st.archive.get(*id).cloned()).collect();
        let insights = st.insights.clone();
        let mut seen = HashSet::new();
        let existing_codes: Vec<String> = st.archive.top_k(&IslandScope::Global, 16).into_iter().chain(st.archive.top_k(&IslandScope::Single(island_id), 16)).filter(|p| seen.insert(p.code_hash.clone())).map(|p| p.code.clone()).collect();
        let arm = st.bandit.as_mut().and_then(|b| b.select_arm(arms, &signal).ok()).unwrap_or_else(|| arms[(iteration as usize) % arms.len().max(1)].clone());
        let vl = st.virtual_loss.reserve(&arm);
        (plan, parent, inspirations, insights, existing_codes, arm, vl)
    };
    let insp_refs: Vec<&Program> = inspirations.iter().collect();
    let (mut last_err, mut proposal) = (None, None);
    for attempt in 0..cfg.max_patch_attempts.max(1) {
        if budget.is_exhausted() { let mut st = state.lock().await; st.stopped_by_budget = true; st.virtual_loss.complete(&selected_arm); return; }
        match mutator.mutate(&plan, parent_opt.as_ref(), &insp_refs, insights.as_ref(), last_err.as_deref()).await {
            Ok(p) => { proposal = Some(p); break; }
            Err(EvolveError::Cancelled(_)) => { let mut st = state.lock().await; st.stopped_by_budget = true; st.virtual_loss.complete(&selected_arm); return; }
            Err(e) => { warn!(iteration, attempt = attempt + 1, error = %e, "mutation attempt failed"); last_err = Some(e.to_string()); }
        }
    }
    let Some(mut prop) = proposal else {
        let mut st = state.lock().await; st.patch_failures += 1; st.virtual_loss.complete(&selected_arm);
        if let Some(b) = st.bandit.as_mut() { b.update(&selected_arm, &ArmOutcome { reward: -0.1, success: false, cost: f64::NAN, latency_ms: 0, iteration, metadata: BTreeMap::from([("virtual_loss_n".into(), vloss_count as f64)]) }); }
        return;
    };
    forward_mcts_context(&plan, &mut prop);
    let parent_code = parent_opt.as_ref().map_or("", |p| p.code.as_str());
    let (added_lines, removed_lines) = evolve_core::code::diff_stats(parent_code, &prop.proposed_code);
    let blocks_intact = !evolve_core::code::has_evolve_blocks(parent_code) || evolve_core::code::enforce_evolve_blocks(parent_code, &prop.proposed_code).is_ok();
    let diff = evolve_core::DiffReport {
        added_lines, removed_lines,
        changed_files: prop.metadata.get("target_file").and_then(|v| v.as_str()).map(|s| vec![s.to_owned()]).unwrap_or_default(),
        unified_diff: if parent_opt.is_some() { evolve_core::code::unified_diff(parent_code, &prop.proposed_code, "a/parent", "b/candidate") } else { String::new() },
        outside_scope_paths: Vec::new(), blocks_intact,
    };
    if let PreGateVerdict::Reject { reasons } = pre_gate.check(&prop, parent_opt.as_ref(), &diff, &cfg.scope_policy) {
        let mut st = state.lock().await; st.rejected_count += 1; st.virtual_loss.complete(&selected_arm);
        append_event(events_path, iteration, "pre_gate_reject", serde_json::json!({ "reasons": reasons }));
        return;
    }
    let lang = parent_opt.as_ref().map_or("python", |p| p.language.as_str());
    match novelty.check(prop.variation_op, &prop.proposed_code, lang, &existing_codes).await {
        Ok(true) => {}
        Ok(false) => { let mut st = state.lock().await; st.novelty_rejections += 1; st.rejected_count += 1; st.virtual_loss.complete(&selected_arm); append_event(events_path, iteration, "novelty_reject", serde_json::json!({ "candidate_id": prop.id })); return; }
        Err(EvolveError::Cancelled(_)) => { let mut st = state.lock().await; st.stopped_by_budget = true; st.virtual_loss.complete(&selected_arm); return; }
        Err(e) => warn!(iteration, error = %e, "novelty check failed open"),
    }
    let sandbox = SandboxHandle { id: format!("iter-{iteration}"), worktree_path: cfg.state_dir.clone(), branch: None, base_oid: evolve_core::GitOid::new("HEAD"), created_at: Utc::now() };
    let Ok(report) = evaluator.evaluate(&prop, &sandbox, cfg.eval_tier).await else {
        let mut st = state.lock().await; st.rejected_count += 1; st.virtual_loss.complete(&selected_arm); return;
    };
    let program = Program {
        id: prop.id, run_id: cfg.run_id.clone(), parent_id: prop.parent_id, secondary_parent_ids: prop.secondary_parent_ids.clone(),
        island_id: prop.island_id, generation: parent_opt.as_ref().map_or(0, |p| p.generation + 1), iteration_found: iteration,
        code: prop.proposed_code.clone(), language: lang.to_owned(), code_hash: sha256_hex(&prop.proposed_code), git_oid: None,
        metrics: report.measurements.scalar_scores.clone(), features: BTreeMap::new(), eval_report: Some(report.clone()),
        variation_op: Some(prop.variation_op), migrant: false, offspring_count: 0,
        candidate_files: prop.candidate_files.clone(), entrypoint_path: prop.entrypoint_path.clone(),
        paradigm: prop.paradigm.clone(), search_mode: prop.search_mode, metadata: prop.metadata.clone(), created_at: Utc::now(),
    };
    let (should_reflect, prev_ins, recent) = {
        let mut st = state.lock().await;
        st.total_evaluations += 1; st.virtual_loss.complete(&selected_arm); st.selector.observe(&plan, &report);
        let progress = make_progress(&cfg.run_id, iteration + 1, cfg.max_iterations, &st, budget.snapshot().spent_usd);
        let decision = accept_gate.decide(&program, &report, &progress);
        let (mut is_new_best, success) = (false, matches!(decision, GateDecision::Accept { .. }));
        if let GateDecision::Accept { score, is_new_best: nb, .. } = &decision {
            st.accepted_count += 1; is_new_best = *nb || st.best_score.is_none_or(|b| *score > b);
            if is_new_best { st.best_score = Some(*score); st.best_candidate_id = Some(program.id); }
            st.programs_history.push(program.clone()); let _ = st.archive.admit(program);
        } else { st.rejected_count += 1; }
        if let Some(b) = st.bandit.as_mut() {
            b.update(&selected_arm, &ArmOutcome { reward: report.primary_score.unwrap_or(0.0), success, cost: prop.cost_usd.unwrap_or(f64::NAN), latency_ms: prop.latency_ms.unwrap_or(0), iteration, metadata: BTreeMap::from([("virtual_loss_n".into(), vloss_count as f64)]) });
        }
        append_event(events_path, iteration, if success { "accepted" } else { "rejected" }, serde_json::json!({ "candidate_id": prop.id, "score": report.primary_score, "is_new_best": is_new_best, "arm": selected_arm }));
        if is_new_best || (cfg.checkpoint_interval > 0 && (iteration + 1) >= st.last_checkpoint_iter.saturating_add(cfg.checkpoint_interval)) {
            st.last_checkpoint_iter = iteration + 1;
            if let Err(e) = build_checkpoint(&cfg.run_id, iteration + 1, &st, &budget.snapshot()).save_atomic(cp_path) { warn!(error = %e, "failed to write checkpoint"); }
        }
        if reflector.is_some() && cfg.meta_reflect_interval.is_some_and(|n| n > 0 && st.total_evaluations.is_multiple_of(n)) {
            let mut sorted = st.programs_history.clone(); sorted.sort_by_key(|p| (p.generation, p.iteration_found));
            let s = sorted.len().saturating_sub(12);
            (true, st.insights.clone(), sorted[s..].to_vec())
        } else { (false, None, Vec::new()) }
    };
    if should_reflect && let Some(refl) = reflector {
        let progress = { let st = state.lock().await; make_progress(&cfg.run_id, iteration + 1, cfg.max_iterations, &st, budget.snapshot().spent_usd) };
        if let Ok(snap) = refl.reflect(&progress, &recent, prev_ins.as_ref()).await { state.lock().await.insights = Some(snap); }
    }
}

fn is_halt_error(err: &EvolveError) -> bool {
    if let EvolveError::InvalidState(msg) = err {
        let low = msg.to_ascii_lowercase();
        return low.contains("target_score")
            || low.contains("early_stopping_patience")
            || low.contains("max_iterations")
            || low.contains("max_cost_usd")
            || low.contains("max_consecutive_failures")
            || low.contains("halted");
    }
    false
}

fn default_strategy_policy() -> StrategyPolicy {
    StrategyPolicy { id: "default".into(), name: "default".into(), version: 1, prompt_template: None, operator_weights: BTreeMap::new(), exploration_coeff: 1.0, rhai_script: None, parameters: BTreeMap::new(), score: None }
}

fn make_progress(run_id: &RunId, iteration: u64, max_iterations: u64, st: &RunnerState, spent_usd: f64) -> GlobalProgress {
    GlobalProgress { run_id: run_id.clone(), iteration, max_iterations, total_evaluations: st.total_evaluations, accepted_count: st.accepted_count, rejected_count: st.rejected_count, best_score: st.best_score, best_candidate_id: st.best_candidate_id, baseline_score: None, stagnation_steps: 0, total_cost_usd: spent_usd, islands: st.archive.populations() }
}

fn build_checkpoint(run_id: &RunId, iteration: u64, st: &RunnerState, bsnap: &crate::providers::budget::BudgetSnapshot) -> RunnerCheckpoint {
    RunnerCheckpoint { run_id: run_id.clone(), iteration, total_evaluations: st.total_evaluations, accepted_count: st.accepted_count, rejected_count: st.rejected_count, best_score: st.best_score, best_candidate_id: st.best_candidate_id, spent_tokens: bsnap.spent_tokens, spent_usd: bsnap.spent_usd, spent_ai_credits: bsnap.spent_ai_credits, programs: st.programs_history.clone(), insights: st.insights.clone(), bandit_state: st.bandit.as_ref().and_then(|b| b.export_state().ok()), saved_at: Utc::now() }
}

fn append_event(path: &Path, iteration: u64, kind: &str, payload: serde_json::Value) {
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{}", serde_json::json!({ "ts": Utc::now().to_rfc3339(), "iteration": iteration, "kind": kind, "payload": payload }));
    }
}

fn prog_score(p: &Program) -> Option<f64> {
    p.eval_report.as_ref().and_then(|r| r.primary_score).or_else(|| p.metrics.get("combined_score").copied())
}

fn sha256_hex(input: &str) -> String {
    let mut h = Sha256::new(); h.update(input.as_bytes());
    let mut hex = String::with_capacity(64);
    for b in h.finalize() { use std::fmt::Write as _; let _ = write!(&mut hex, "{b:02x}"); }
    hex
}
