//! Unified autonomous async evolution runner driving [`EngineHandle`] with bounded concurrency,
//! Reflexion retries, novelty gating, GEPA 3-way merges, MCTS `ThoughtAlign`, AdaEvolve L3
//! paradigm guidance, Dream-RSI offline replay policy promotion, and SQLite/JSONL checkpoints.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use chrono::Utc;
use evolve_core::code::canonical_candidate_text;
use evolve_core::dream::BranchOrigin;
use evolve_core::governor::BranchCheckoutRequest;
use evolve_core::{
    CandidateId, EngineHandle, EvolutionConfig, EvolveError, InsightSnapshot, MetaReflector,
    Preset, Program, Result, RunId, StrategyEvolver, StrategyPolicy, TaskTicket, VariationOpKind,
};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, Semaphore, watch};
use tracing::{info, warn};

use crate::prompt::reflector::{
    LlmMetaReflector, LlmStrategyEvolver, forward_mcts_context, validate_strategy_policy,
};
use crate::prompt::templates::{SHINKA_NOVELTY_SYSTEM, SHINKA_NOVELTY_USER, render_template};
use crate::providers::budget::BudgetGuard;
use crate::traits::{EmbeddingProvider, LlmProvider, LlmRequest, Mutator};

/// Runtime options supplied to [`AutonomousRunner`].
pub struct EngineRunOptions {
    pub mutator: Arc<dyn Mutator>,
    pub reflector: Option<Arc<LlmMetaReflector>>,
    pub evolver: Option<Arc<LlmStrategyEvolver>>,
    pub novelty: Option<Arc<NoveltyFilter>>,
    pub budget: BudgetGuard,
}

/// Legacy JSON checkpoint snapshot loader retained for `evolve status` / `evolve inspect`
/// backwards compatibility when reading standalone `checkpoint.json` files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerCheckpoint {
    pub run_id: RunId,
    pub iteration: u64,
    pub total_evaluations: u64,
    pub accepted_count: u64,
    pub rejected_count: u64,
    pub best_score: Option<f64>,
    pub best_candidate_id: Option<CandidateId>,
    pub spent_tokens: u64,
    pub spent_usd: f64,
    pub spent_ai_credits: f64,
    pub programs: Vec<Program>,
    pub insights: Option<InsightSnapshot>,
    pub bandit_state: Option<serde_json::Value>,
    pub saved_at: chrono::DateTime<Utc>,
}

impl RunnerCheckpoint {
    /// Loads a checkpoint if the file exists.
    pub fn load(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(serde_json::from_str(
            &fs::read_to_string(path).map_err(|e| EvolveError::io_path(path, e))?,
        )?))
    }
}

/// Summary statistics returned when [`AutonomousRunner::run`] exits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerStats {
    pub run_id: RunId,
    pub completed_iterations: u64,
    pub total_evaluations: u64,
    pub accepted_count: u64,
    pub rejected_count: u64,
    pub patch_failures: u64,
    pub novelty_rejections: u64,
    pub best_score: Option<f64>,
    pub best_candidate_id: Option<CandidateId>,
    pub spent_tokens: u64,
    pub spent_usd: f64,
    pub stopped_by_budget: bool,
    pub stopped_by_signal: bool,
    pub checkpoint_path: PathBuf,
}

/// Operator-conditioned novelty filter combining edit similarity, optional embeddings, and LLM judge.
pub struct NoveltyFilter {
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    judge_llm: Option<Arc<dyn LlmProvider>>,
    cosine_threshold: f32,
    edit_threshold: f32,
}

impl NoveltyFilter {
    /// Creates an operator-conditioned novelty filter.
    #[must_use]
    pub fn new(
        embedder: Option<Arc<dyn EmbeddingProvider>>,
        judge_llm: Option<Arc<dyn LlmProvider>>,
        cosine_threshold: f32,
        edit_threshold: f32,
    ) -> Self {
        Self {
            embedder,
            judge_llm,
            cosine_threshold,
            edit_threshold,
        }
    }

    /// Returns `true` for exploration/rewrite operators subjected to full similarity & embedding checks.
    #[must_use]
    pub const fn is_strict_op(op: VariationOpKind) -> bool {
        matches!(
            op,
            VariationOpKind::E1Explore | VariationOpKind::FullRewrite | VariationOpKind::Seed
        )
    }

    /// Evaluates whether `proposed` is sufficiently novel relative to `existing`.
    pub async fn check(
        &self,
        op: VariationOpKind,
        proposed: &str,
        language: &str,
        existing: &[String],
    ) -> Result<bool> {
        if existing.is_empty() {
            return Ok(true);
        }
        let prop_trimmed = proposed.trim();
        if !Self::is_strict_op(op) {
            return Ok(!existing.iter().any(|c| c.trim() == prop_trimmed));
        }
        let (mut nearest, mut best_sim) = (None, 0.0f32);
        for ex in existing {
            if ex.trim() == prop_trimmed {
                return Ok(false);
            }
            let sim = similar::TextDiff::from_lines(ex, proposed).ratio();
            if nearest.is_none() || sim > best_sim {
                best_sim = sim;
                nearest = Some(ex.as_str());
            }
            if sim >= self.edit_threshold {
                return Ok(false);
            }
        }
        if let Some(emb) = &self.embedder {
            let mut texts = vec![proposed.to_owned()];
            texts.extend(existing.iter().take(16).cloned());
            let vecs = emb.embed(&texts).await?;
            if let Some(cv) = vecs.first()
                && vecs
                    .iter()
                    .skip(1)
                    .any(|ov| cosine_similarity(cv, ov) >= self.cosine_threshold)
            {
                return Ok(false);
            }
        }
        if let (Some(llm), Some(near)) = (&self.judge_llm, nearest) {
            let prompt = render_template(
                SHINKA_NOVELTY_USER,
                &[
                    ("language", language),
                    ("existing_code", near),
                    ("proposed_code", proposed),
                ],
            );
            let up = llm
                .generate(&LlmRequest::single_turn(
                    llm.default_model(),
                    Some(SHINKA_NOVELTY_SYSTEM.to_owned()),
                    prompt,
                ))
                .await?
                .text
                .trim()
                .to_ascii_uppercase();
            if !(up.starts_with("NOVEL")
                || up.starts_with("**NOVEL**")
                || up.starts_with("VERDICT: NOVEL"))
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Computes cosine similarity between two equal-length vectors.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 0.0 || nb <= 0.0 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }
}

/// Unified autonomous concurrent evolution runner backed directly by [`EngineHandle`].
pub struct AutonomousRunner {
    engine: EngineHandle,
    options: EngineRunOptions,
    config: EvolutionConfig,
}

impl AutonomousRunner {
    /// Creates a unified autonomous runner bound to `engine` and `config`.
    #[must_use]
    pub fn new(engine: EngineHandle, options: EngineRunOptions, config: EvolutionConfig) -> Self {
        Self {
            engine,
            options,
            config,
        }
    }

    /// Returns the bound [`EngineHandle`].
    #[must_use]
    pub fn engine(&self) -> &EngineHandle {
        &self.engine
    }

    /// Convenience entrypoint running an [`EngineHandle`] end-to-end with [`EngineRunOptions`].
    pub async fn run_engine(
        engine: EngineHandle,
        opts: EngineRunOptions,
        cfg: &EvolutionConfig,
        shutdown_rx: watch::Receiver<bool>,
    ) -> Result<RunnerStats> {
        Self::new(engine, opts, cfg.clone()).run(shutdown_rx).await
    }

    /// Drives the bound [`EngineHandle`] end-to-end with diagnostic `TaskTicket` injection,
    /// [`NoveltyFilter`], GEPA 3-way merges, MCTS `ThoughtAlign`, AdaEvolve L3 paradigm guidance,
    /// and Dream-RSI offline replay policy promotion.
    pub async fn run(&self, mut shutdown_rx: watch::Receiver<bool>) -> Result<RunnerStats> {
        let cfg = &self.config;
        let sim_threshold = cfg.database.similarity_threshold.unwrap_or(0.98) as f32;
        let novelty = self.options.novelty.clone().unwrap_or_else(|| {
            Arc::new(NoveltyFilter::new(None, None, sim_threshold, sim_threshold))
        });

        let effective_concurrency = if cfg.evaluator.exclusive_benchmark {
            1
        } else {
            cfg.evaluator.parallel_evaluations.max(1)
        };
        let sem = Arc::new(Semaphore::new(effective_concurrency));
        let max_patch_attempts = cfg.evaluator.max_retries.max(1) as usize;
        let max_iters = cfg.max_iterations;
        self.engine.extend_max_iterations(max_iters).await?;
        let next_iter = Arc::new(AtomicU64::new(self.engine.status().await?.iteration));
        let dispatch_seq = Arc::new(AtomicU64::new(0));
        let non_eval_retries = Arc::new(AtomicU64::new(0));
        let max_non_eval_retries = max_iters.saturating_mul(2).max(4);
        let patch_failures = Arc::new(AtomicU64::new(0));
        let novelty_rejections = Arc::new(AtomicU64::new(0));
        let halted = Arc::new(AtomicBool::new(false));
        let budget_stopped = Arc::new(AtomicBool::new(false));
        let evo_guard = Arc::new(Mutex::new(()));
        let branch_guard = Arc::new(Mutex::new(()));
        let ada_paradigm_state = Arc::new(Mutex::new(AdaParadigmState::default()));
        let gepa_every = match cfg.preset {
            Preset::Gepa => 2,
            Preset::Hybrid => 3,
            _ => 0,
        };
        let default_lang = cfg.language.clone().unwrap_or_else(|| "python".to_owned());
        let enable_dream_replay = cfg.dream.enable_dream_replay;
        let include_shared_pool = cfg.dream.shared_pool_enabled();
        let branch_width = cfg.dream.branch_width.max(1);
        let refinement_depth = cfg.dream.refine_steps.max(1);
        let mut join_set = tokio::task::JoinSet::new();

        while !*shutdown_rx.borrow()
            && !self.options.budget.is_exhausted()
            && !budget_stopped.load(Ordering::SeqCst)
            && !halted.load(Ordering::SeqCst)
            && next_iter.load(Ordering::SeqCst) < max_iters
        {
            tokio::select! {
                _ = shutdown_rx.changed() => { if *shutdown_rx.borrow() { break; } }
                permit = Arc::clone(&sem).acquire_owned() => {
                    let Ok(permit) = permit else { break };
                    if halted.load(Ordering::SeqCst)
                        || budget_stopped.load(Ordering::SeqCst)
                        || self.options.budget.is_exhausted()
                    {
                        drop(permit);
                        break;
                    }
                    let cur = next_iter.fetch_add(1, Ordering::SeqCst);
                    if cur >= max_iters {
                        saturating_dec_atomic(&next_iter);
                        drop(permit);
                        break;
                    }
                    let seq = dispatch_seq.fetch_add(1, Ordering::SeqCst);
                    let task = EngineWorkerTask {
                        cur: seq,
                        gepa_every,
                        max_patch_attempts,
                        enable_dream_replay,
                        include_shared_pool,
                        branch_width,
                        refinement_depth,
                        effective_concurrency,
                        max_non_eval_retries,
                        lang: default_lang.clone(),
                        engine: self.engine.clone(),
                        mutator: Arc::clone(&self.options.mutator),
                        reflector: self.options.reflector.clone(),
                        evolver: self.options.evolver.clone(),
                        novelty: Arc::clone(&novelty),
                        budget: self.options.budget.clone(),
                        evo_guard: Arc::clone(&evo_guard),
                        branch_guard: Arc::clone(&branch_guard),
                        ada_paradigm_state: Arc::clone(&ada_paradigm_state),
                        next_iter: Arc::clone(&next_iter),
                        non_eval_retries: Arc::clone(&non_eval_retries),
                        patch_failures: Arc::clone(&patch_failures),
                        novelty_rejections: Arc::clone(&novelty_rejections),
                        halted: Arc::clone(&halted),
                        budget_stopped: Arc::clone(&budget_stopped),
                    };
                    join_set.spawn(async move {
                        let _permit = permit;
                        run_engine_iteration(task).await;
                    });
                }
            }
        }
        while join_set.join_next().await.is_some() {}
        self.engine.checkpoint().await?;
        let st = self.engine.status().await?;
        let bsnap = self.options.budget.snapshot();
        let checkpoint_path = self.engine.persistence().db_path().to_path_buf();
        Ok(RunnerStats {
            run_id: st.run_id,
            completed_iterations: st.iteration,
            total_evaluations: st.total_evaluations,
            accepted_count: st.accepted_count,
            rejected_count: st.rejected_count,
            patch_failures: patch_failures.load(Ordering::SeqCst),
            novelty_rejections: novelty_rejections.load(Ordering::SeqCst),
            best_score: st.best_score,
            best_candidate_id: st.best_candidate_id,
            spent_tokens: bsnap.spent_tokens,
            spent_usd: bsnap.spent_usd,
            stopped_by_budget: self.options.budget.is_exhausted()
                || budget_stopped.load(Ordering::SeqCst)
                || bsnap.calls_rejected > 0,
            stopped_by_signal: *shutdown_rx.borrow(),
            checkpoint_path,
        })
    }
}

#[derive(Default)]
struct AdaParadigmState {
    paradigm: Option<serde_json::Value>,
    uses_remaining: u32,
    cooldown_until_eval: u64,
}

struct EngineWorkerTask {
    cur: u64,
    gepa_every: u64,
    max_patch_attempts: usize,
    enable_dream_replay: bool,
    include_shared_pool: bool,
    branch_width: usize,
    refinement_depth: usize,
    effective_concurrency: usize,
    max_non_eval_retries: u64,
    lang: String,
    engine: EngineHandle,
    mutator: Arc<dyn Mutator>,
    reflector: Option<Arc<LlmMetaReflector>>,
    evolver: Option<Arc<LlmStrategyEvolver>>,
    novelty: Arc<NoveltyFilter>,
    budget: BudgetGuard,
    evo_guard: Arc<Mutex<()>>,
    branch_guard: Arc<Mutex<()>>,
    ada_paradigm_state: Arc<Mutex<AdaParadigmState>>,
    next_iter: Arc<AtomicU64>,
    non_eval_retries: Arc<AtomicU64>,
    patch_failures: Arc<AtomicU64>,
    novelty_rejections: Arc<AtomicU64>,
    halted: Arc<AtomicBool>,
    budget_stopped: Arc<AtomicBool>,
}

fn saturating_dec_atomic(counter: &AtomicU64) {
    let mut cur = counter.load(Ordering::SeqCst);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => break,
            Err(observed) => cur = observed,
        }
    }
}

fn refund_iteration_slot(task: &EngineWorkerTask) {
    if task.non_eval_retries.fetch_add(1, Ordering::SeqCst) < task.max_non_eval_retries {
        saturating_dec_atomic(&task.next_iter);
    }
}

/// Ensures an active Dream-RSI exploration branch is checked out and aligned with `DirectionCatalog`
/// and the ticket's island without concurrent branch-slot clobbering.
async fn ensure_dream_branch(
    task: &EngineWorkerTask,
    ticket: &TaskTicket,
) -> Option<(usize, Option<String>)> {
    let _branch_lock = task.branch_guard.lock().await;
    let grid = task.engine.branch_grid_state().await;

    // If `next_task` already bound an incubating branch on this island with a live worktree, keep it.
    if let Some(bound_idx) = ticket.branch_index
        && let Some(slot) = grid.get(bound_idx)
        && slot.is_incubating()
        && slot.refine_step < task.refinement_depth
        && slot.worktree_path.as_ref().is_some_and(|p| p.is_dir())
    {
        return Some((slot.branch_index, slot.direction_id.clone()));
    }

    if task.effective_concurrency == 1
        && let Some(active_idx) = grid.active_branch()
        && let Some(slot) = grid.get(active_idx)
        && slot.island_id == ticket.island_id
        && slot.is_incubating()
        && slot.refine_step < task.refinement_depth
        && slot.worktree_path.as_ref().is_some_and(|p| p.is_dir())
    {
        return Some((slot.branch_index, slot.direction_id.clone()));
    }

    let width = task.branch_width.max(1);
    let target_idx = (0..width)
        .find(|idx| grid.get(*idx).is_none())
        .or_else(|| {
            (0..width).find(|idx| {
                grid.get(*idx)
                    .is_some_and(|s| !s.is_incubating() || s.refine_step >= task.refinement_depth)
            })
        })
        .unwrap_or_else(|| (task.cur as usize) % width);

    let existing = grid.get(target_idx);
    let keep_incubating = existing.is_some_and(|s| {
        s.island_id == ticket.island_id
            && s.is_incubating()
            && s.refine_step < task.refinement_depth
            && s.worktree_path.as_ref().is_some_and(|p| p.is_dir())
    });

    if keep_incubating && let Some(slot) = existing {
        let req = BranchCheckoutRequest {
            branch_index: target_idx,
            island_id: Some(slot.island_id),
            origin: slot.origin,
            direction_id: slot.direction_id.clone(),
            baseline_mode: Some(slot.baseline_mode),
            parent_candidate_id: slot.head_candidate_id,
            reset_to_base: false,
        };
        if let Ok(res) = task.engine.checkout_branch(req).await {
            return Some((res.branch_index, res.direction_id));
        }
        return Some((slot.branch_index, slot.direction_id.clone()));
    }

    let active_dirs: std::collections::BTreeSet<&str> = grid
        .branches()
        .values()
        .filter(|s| s.branch_index != target_idx && s.is_incubating())
        .filter_map(|s| s.direction_id.as_deref())
        .collect();
    let catalog = task.engine.direction_catalog().await;
    let candidates = catalog.recommend_candidates();
    let rec = candidates
        .iter()
        .find(|cand| {
            let t = cand.id.trim();
            !t.is_empty()
                && t != "new_mechanism"
                && t != "new_direction"
                && !active_dirs.contains(t)
        })
        .cloned()
        .or_else(|| candidates.into_iter().next());
    let unique_dir = || format!("branch-slot-{target_idx}-step-{}", task.cur);
    let (origin, direction_id) = match rec {
        Some(cand) => {
            let trimmed = cand.id.trim();
            let dir = if trimmed.is_empty()
                || trimmed == "new_mechanism"
                || trimmed == "new_direction"
                || active_dirs.contains(trimmed)
            {
                unique_dir()
            } else {
                cand.id
            };
            (cand.origin, Some(dir))
        }
        None => (BranchOrigin::New, Some(unique_dir())),
    };
    let req = BranchCheckoutRequest {
        branch_index: target_idx,
        island_id: Some(ticket.island_id),
        origin,
        direction_id: direction_id.clone(),
        baseline_mode: None,
        parent_candidate_id: ticket.selection.parent_id,
        reset_to_base: true,
    };
    match task.engine.checkout_branch(req).await {
        Ok(res) => Some((res.branch_index, res.direction_id)),
        Err(_) => {
            let fallback_req = BranchCheckoutRequest {
                branch_index: target_idx,
                island_id: Some(ticket.island_id),
                origin: BranchOrigin::New,
                direction_id: Some(unique_dir()),
                baseline_mode: None,
                parent_candidate_id: ticket.selection.parent_id,
                reset_to_base: true,
            };
            task.engine
                .checkout_branch(fallback_req)
                .await
                .ok()
                .map(|r| (r.branch_index, r.direction_id))
        }
    }
}

async fn run_engine_iteration(task: EngineWorkerTask) {
    if task.budget.is_exhausted()
        || task.budget_stopped.load(Ordering::SeqCst)
        || task.halted.load(Ordering::SeqCst)
    {
        return;
    }
    if let Err(err) = task.engine.precheck_hard_stops().await {
        if is_halt_error(&err) {
            info!(error = %err, "engine halted before dispatch; stopping dispatch loop");
            task.halted.store(true, Ordering::SeqCst);
        } else {
            warn!(error = %err, "precheck_hard_stops rejected dispatch");
        }
        return;
    }
    if task.gepa_every > 0
        && task.cur > 0
        && task.cur.is_multiple_of(task.gepa_every)
        && let Some(merge_prop) = task.engine.try_gepa_merge().await
    {
        if let Err(err) = task.engine.evaluate_and_commit(merge_prop, None).await {
            if is_halt_error(&err) {
                info!(error = %err, "engine halted during GEPA 3-way merge; stopping dispatch loop");
                task.halted.store(true, Ordering::SeqCst);
            } else {
                warn!(error = %err, "GEPA 3-way merge evaluation failed");
            }
        } else if task.engine.is_halted().await {
            info!("engine halted after GEPA merge; stopping dispatch loop");
            task.halted.store(true, Ordering::SeqCst);
        }
        return;
    }
    let mut ticket = match task.engine.next_task().await {
        Ok(t) => t,
        Err(err) if is_halt_error(&err) => {
            info!(error = %err, "engine halted; stopping dispatch loop");
            task.halted.store(true, Ordering::SeqCst);
            return;
        }
        Err(err) => {
            warn!(error = %err, "next_task failed");
            return;
        }
    };
    let active_branch = ensure_dream_branch(&task, &ticket).await;
    if let Some((idx, _)) = &active_branch {
        ticket.branch_index = Some(*idx);
        ticket.selection.branch_index = Some(*idx);
    }

    // AdaEvolve L3 breakthrough paradigm synthesis with cooldown and usage cap to avoid LLM spam.
    if ticket.ada_needs_meta_guidance
        && let Some(ref refl) = task.reflector
        && !task.budget.is_exhausted()
        && let Ok(_g) = task.evo_guard.try_lock()
        && let Ok(progress) = task.engine.status().await
    {
        let should_synthesize = {
            let st = task.ada_paradigm_state.lock().await;
            st.uses_remaining == 0 && progress.total_evaluations >= st.cooldown_until_eval
        };
        if should_synthesize {
            let recent = task
                .engine
                .search_archive(evolve_core::storage::sqlite::CandidateQuery {
                    limit: 6,
                    ..Default::default()
                })
                .await
                .unwrap_or_default();
            match refl.propose_paradigm(&progress, &recent).await {
                Ok(paradigm_val) => {
                    let mut st = task.ada_paradigm_state.lock().await;
                    st.paradigm = Some(paradigm_val);
                    st.uses_remaining = 4;
                    st.cooldown_until_eval = progress.total_evaluations.saturating_add(8);
                }
                Err(err) => {
                    warn!(error = %err, "AdaEvolve L3 paradigm proposal failed");
                    let mut st = task.ada_paradigm_state.lock().await;
                    st.cooldown_until_eval = progress.total_evaluations.saturating_add(4);
                }
            }
        }
    }
    let cached_paradigm = {
        let mut st = task.ada_paradigm_state.lock().await;
        if st.uses_remaining > 0 {
            st.uses_remaining -= 1;
            let val = st.paradigm.clone();
            if st.uses_remaining == 0 {
                st.paradigm = None;
            }
            val
        } else {
            None
        }
    };
    inject_ticket_diagnostics(&mut ticket, cached_paradigm);

    let insp_refs: Vec<&Program> = ticket.inspirations.iter().collect();
    let mut last_err = None;
    let mut prop = None;
    for _ in 0..task.max_patch_attempts {
        if task.budget.is_exhausted()
            || task.budget_stopped.load(Ordering::SeqCst)
            || task.halted.load(Ordering::SeqCst)
        {
            let _released = task.engine.release_ticket(&ticket.ticket_id, false).await;
            return;
        }
        match task
            .mutator
            .mutate(
                &ticket.selection,
                ticket.parent.as_ref(),
                &insp_refs,
                ticket.insights.as_ref(),
                last_err.as_deref(),
            )
            .await
        {
            Ok(p) => {
                prop = Some(p);
                break;
            }
            Err(EvolveError::Cancelled(msg)) => {
                if msg.contains("budget") {
                    task.budget_stopped.store(true, Ordering::SeqCst);
                }
                let _released = task.engine.release_ticket(&ticket.ticket_id, false).await;
                return;
            }
            Err(e) => last_err = Some(e.to_string()),
        }
    }
    let Some(mut proposal) = prop else {
        task.patch_failures.fetch_add(1, Ordering::SeqCst);
        let _released = task.engine.release_ticket(&ticket.ticket_id, true).await;
        refund_iteration_slot(&task);
        return;
    };

    // Bind issued ticket, branch, direction paradigm, search mode, and MCTS node linkage.
    proposal.ticket_id = Some(ticket.ticket_id.clone());
    if let Some((idx, _)) = &active_branch {
        proposal.branch_index = Some(*idx);
    } else if proposal.branch_index.is_none() {
        proposal.branch_index = ticket.branch_index;
    }
    if proposal.paradigm.is_none() {
        proposal.paradigm = active_branch
            .as_ref()
            .and_then(|(_, dir)| dir.clone())
            .or_else(|| {
                ticket
                    .dream_candidates
                    .first()
                    .filter(|c| !c.id.trim().is_empty())
                    .map(|c| c.id.clone())
            });
    }
    if proposal.search_mode.is_none() {
        proposal.search_mode = Some(ticket.search_mode_directive.mode);
    }
    forward_mcts_context(&ticket.selection, &mut proposal);

    let prop_lang = ticket
        .parent
        .as_ref()
        .map_or(task.lang.as_str(), |p| p.language.as_str())
        .to_owned();

    // Enforce NoveltyFilter on canonicalized multi-file text (edit similarity + optional embeddings/LLM judge).
    let proposed_canonical = canonical_candidate_text(
        &proposal.proposed_code,
        &proposal.candidate_files,
        proposal.entrypoint_path.as_deref(),
    );
    let existing_codes: Vec<String> = task
        .engine
        .search_archive(evolve_core::storage::sqlite::CandidateQuery {
            limit: 16,
            ..Default::default()
        })
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|p| {
            canonical_candidate_text(&p.code, &p.candidate_files, p.entrypoint_path.as_deref())
        })
        .collect();
    match task
        .novelty
        .check(
            proposal.variation_op,
            &proposed_canonical,
            &prop_lang,
            &existing_codes,
        )
        .await
    {
        Ok(true) => {}
        Ok(false) => {
            task.novelty_rejections.fetch_add(1, Ordering::SeqCst);
            let _released = task.engine.release_ticket(&ticket.ticket_id, false).await;
            refund_iteration_slot(&task);
            return;
        }
        Err(EvolveError::Cancelled(msg)) => {
            if msg.contains("budget") {
                task.budget_stopped.store(true, Ordering::SeqCst);
            }
            let _released = task.engine.release_ticket(&ticket.ticket_id, false).await;
            return;
        }
        Err(err) => warn!(error = %err, "novelty filter check failed open in engine mode"),
    }

    if task.halted.load(Ordering::SeqCst)
        || task.budget_stopped.load(Ordering::SeqCst)
        || task.engine.is_halted().await
    {
        task.halted.store(true, Ordering::SeqCst);
        let _released = task.engine.release_ticket(&ticket.ticket_id, false).await;
        return;
    }

    let prop_op = proposal.variation_op;
    let prop_snap = proposal.clone();
    let committed = match task
        .engine
        .evaluate_and_commit_with_tier(proposal, None, Some(ticket.recommended_tier))
        .await
    {
        Ok(c) => c,
        Err(err) if is_halt_error(&err) => {
            info!(error = %err, "engine halted before commit completed; discarding late worker result");
            task.halted.store(true, Ordering::SeqCst);
            return;
        }
        Err(err) => {
            warn!(error = %err, "engine evaluate_and_commit failed");
            return;
        }
    };
    let engine_halted = task.engine.is_halted().await;
    if engine_halted {
        info!("engine halted after commit; stopping dispatch loop");
        task.halted.store(true, Ordering::SeqCst);
        if !committed.acceptance.valid_measurement {
            return;
        }
    }

    // MCTS-AHD post-code ThoughtAlign update.
    if prop_op == VariationOpKind::MctsExpand
        && let Some(r) = &task.reflector
        && !task.budget.is_exhausted()
        && let Ok(aligned) = r
            .align_thought(&prop_snap, &committed.report, &prop_lang)
            .await
        && !aligned.trim().is_empty()
    {
        let _updated = task
            .engine
            .update_mcts_thought(committed.candidate_id, &aligned)
            .await;
    }

    if engine_halted {
        return;
    }

    // EvoX + Dream-RSI offline replay gated strategy evolution (resets window monitor on reject).
    if let Some(ev) = &task.evolver
        && !task.budget.is_exhausted()
        && task.engine.needs_strategy_evolution().await
        && let Ok(_g) = task.evo_guard.try_lock()
    {
        let win = task.engine.current_window_metrics().await;
        let cur_policy = ticket
            .strategy_policy
            .clone()
            .unwrap_or_else(default_strategy_policy);
        match ev
            .evolve_strategy(&cur_policy, &win, ticket.insights.as_ref())
            .await
        {
            Ok(next_pol) => {
                match validate_strategy_policy(&next_pol, &ticket.adaptive_signal, &win) {
                    Ok(()) => {
                        if task.enable_dream_replay {
                            match task
                                .engine
                                .promote_policy_via_dream(next_pol, task.include_shared_pool, false)
                                .await
                            {
                                Ok((promoted, cmp)) => {
                                    info!(
                                        promoted,
                                        delta = cmp.reward_delta,
                                        traces = cmp.candidate.n_traces_scored,
                                        reason = %cmp.reason,
                                        "Dream-RSI offline replay strategy evaluation completed"
                                    );
                                    if !promoted
                                        && let Err(err) = task.engine.reset_window_monitor().await
                                    {
                                        warn!(error = %err, "failed resetting window monitor after replay reject");
                                    }
                                }
                                Err(err) => {
                                    warn!(error = %err, "Dream-RSI policy replay failed");
                                    if let Err(reset_err) = task.engine.reset_window_monitor().await
                                    {
                                        warn!(error = %reset_err, "failed resetting window monitor after replay error");
                                    }
                                }
                            }
                        } else if let Err(err) =
                            task.engine.record_strategy(next_pol, Some(win)).await
                        {
                            warn!(error = %err, "failed recording evolved strategy policy");
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, "rejected invalid evolved strategy policy");
                        if let Err(reset_err) = task.engine.reset_window_monitor().await {
                            warn!(error = %reset_err, "failed resetting window monitor after policy rejection");
                        }
                    }
                }
            }
            Err(err) => {
                warn!(error = %err, "EvoX strategy evolution failed");
                if let Err(reset_err) = task.engine.reset_window_monitor().await {
                    warn!(error = %reset_err, "failed resetting window monitor after strategy error");
                }
            }
        }
    }

    // Periodic meta-reflection.
    if let Some(r) = &task.reflector
        && !task.budget.is_exhausted()
        && committed.progress.total_evaluations.is_multiple_of(10)
    {
        let recent = task
            .engine
            .search_archive(evolve_core::storage::sqlite::CandidateQuery {
                limit: 6,
                ..Default::default()
            })
            .await
            .unwrap_or_default();
        match r
            .reflect(&committed.progress, &recent, ticket.insights.as_ref())
            .await
        {
            Ok(ins) => {
                if let Err(err) = task.engine.record_insight(ins).await {
                    warn!(error = %err, "failed persisting meta-reflection insight");
                }
            }
            Err(err) => warn!(error = %err, "meta-reflection failed"),
        }
    }
}

fn inject_ticket_diagnostics(ticket: &mut TaskTicket, cached_paradigm: Option<serde_json::Value>) {
    let ctx = &mut ticket.selection.prompt_context;
    ctx.insert(
        "ticket_id".to_owned(),
        serde_json::Value::String(ticket.ticket_id.clone()),
    );
    if let Ok(v) = serde_json::to_value(&ticket.search_mode_directive) {
        ctx.insert("search_mode_directive".to_owned(), v);
    }
    if !ticket.bottleneck_attribution.is_empty()
        && let Ok(v) = serde_json::to_value(&ticket.bottleneck_attribution)
    {
        ctx.insert("bottleneck_attribution".to_owned(), v);
    }
    if !ticket.dead_ends.is_empty()
        && let Ok(v) = serde_json::to_value(&ticket.dead_ends)
    {
        ctx.insert("dead_ends".to_owned(), v);
    }
    if !ticket.recent_failures.is_empty()
        && let Ok(v) = serde_json::to_value(&ticket.recent_failures)
    {
        ctx.insert("recent_failures".to_owned(), v);
    }
    if let Some(ref pair) = ticket.specialist_pair
        && let Ok(v) = serde_json::to_value(pair)
    {
        ctx.insert("specialist_pair".to_owned(), v);
    }
    if !ticket.dream_candidates.is_empty()
        && let Ok(v) = serde_json::to_value(&ticket.dream_candidates)
    {
        ctx.insert("dream_candidates".to_owned(), v);
    }
    if let Some(p) = cached_paradigm {
        ctx.insert("paradigm".to_owned(), p);
    }
}

fn is_halt_error(err: &EvolveError) -> bool {
    if let EvolveError::InvalidState(msg) = err {
        let low = msg.to_ascii_lowercase();
        return low.contains("target_score")
            || low.contains("early_stopping_patience")
            || low.contains("max_iterations")
            || low.contains("max_cost_usd")
            || low.contains("max_total_tokens")
            || low.contains("max_consecutive_failures")
            || low.contains("halted");
    }
    false
}

fn default_strategy_policy() -> StrategyPolicy {
    StrategyPolicy {
        id: "default".into(),
        name: "default".into(),
        version: 1,
        prompt_template: None,
        operator_weights: BTreeMap::new(),
        exploration_coeff: 1.0,
        rhai_script: None,
        parameters: BTreeMap::new(),
        score: None,
    }
}
