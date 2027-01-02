//! Unified autonomous async evolution runner driving [`EngineHandle`] with bounded concurrency,
//! Reflexion retries, novelty gating, GEPA 3-way merges, MCTS `ThoughtAlign`, AdaEvolve L3
//! paradigm guidance, Dream-RSI offline replay policy promotion, and SQLite/JSONL checkpoints.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use brachis_core::code::canonical_candidate_text;
use brachis_core::dream::BranchOrigin;
use brachis_core::governor::{BranchCheckoutRequest, RecordUsageRequest};
use brachis_core::storage::CostBasis;
use brachis_core::supernet::OperatorNode;
use brachis_core::{
    BrachisError, CandidateId, EngineHandle, EvolutionConfig, InsightSnapshot, MetaReflector,
    Preset, Program, Proposal, Result, RunId, SearchMode, StrategyPolicy, TaskTicket,
    VariationOpKind,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, Semaphore, watch};
use tracing::{info, warn};

use crate::prompt::reflector::{LlmMetaReflector, LlmStrategyEvolver};
use crate::prompt::templates::{SHINKA_NOVELTY_SYSTEM, SHINKA_NOVELTY_USER, render_template};
use crate::providers::budget::BudgetGuard;
use crate::supernet_driver::{
    align_mcts_thought_action, bind_proposal_to_ticket, commit_gepa_merge_proposal,
    ensure_engine_change_manifest, inject_supernet_ext_context, maybe_evolve_strategy,
    precheck_and_repair_proposal, prepare_supernet_operator, release_ticket_action,
    resolve_paradigm_guidance, submit_ideation_if_needed, try_gepa_merge_action,
};
use crate::traits::{EmbeddingProvider, LlmProvider, LlmRequest, Mutator};

/// Runtime options supplied to [`AutonomousRunner`].
pub struct EngineRunOptions {
    pub mutator: Arc<dyn Mutator>,
    pub reflector: Option<Arc<LlmMetaReflector>>,
    pub evolver: Option<Arc<LlmStrategyEvolver>>,
    pub novelty: Option<Arc<NoveltyFilter>>,
    pub budget: BudgetGuard,
}

/// Legacy JSON checkpoint snapshot loader retained for `brachis status` / `brachis inspect`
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
            &fs::read_to_string(path).map_err(|e| BrachisError::io_path(path, e))?,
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
    #[serde(default)]
    pub unknown_cost_calls: u64,
    #[serde(default)]
    pub cost_basis: CostBasis,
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
        let initial_snap = self.options.budget.snapshot();
        let initial_budget = (initial_snap.spent_tokens, initial_snap.spent_usd);
        let budget_ledger = Arc::new(Mutex::new(RunnerBudgetLedger::default()));
        let in_flight_workers = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let plan_search_populated = Arc::new(AtomicBool::new(false));
        let gepa_every = match cfg.preset {
            Preset::Portfolio => 2,
            Preset::Adaptive => 3,
            Preset::Breakthrough | Preset::MicroKernel => 0,
        };
        let default_lang = cfg.language.clone().unwrap_or_else(|| "python".to_owned());
        let enable_dream_replay = cfg.dream.enable_dream_replay;
        let include_shared_pool = cfg.dream.shared_pool_enabled();
        let branch_width = cfg.dream.branch_width.max(1);
        let refinement_depth = cfg.dream.refine_steps.max(1);
        let enforce_change_manifest = cfg.metrology.enforce_change_manifest;
        let higher_is_better =
            !brachis_core::archive::pareto::is_minimize_objective(&cfg.early_stopping_metric);
        let mut join_set = tokio::task::JoinSet::new();

        loop {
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
                            enforce_change_manifest,
                            higher_is_better,
                            effective_concurrency,
                            max_non_eval_retries,
                            lang: default_lang.clone(),
                            engine: self.engine.clone(),
                            mutator: Arc::clone(&self.options.mutator),
                            reflector: self.options.reflector.clone(),
                            evolver: self.options.evolver.clone(),
                            novelty: Arc::clone(&novelty),
                            budget: self.options.budget.clone(),
                            initial_budget,
                            budget_ledger: Arc::clone(&budget_ledger),
                            in_flight_workers: Arc::clone(&in_flight_workers),
                            evo_guard: Arc::clone(&evo_guard),
                            branch_guard: Arc::clone(&branch_guard),
                            plan_search_populated: Arc::clone(&plan_search_populated),
                            next_iter: Arc::clone(&next_iter),
                            non_eval_retries: Arc::clone(&non_eval_retries),
                            patch_failures: Arc::clone(&patch_failures),
                            novelty_rejections: Arc::clone(&novelty_rejections),
                            halted: Arc::clone(&halted),
                            budget_stopped: Arc::clone(&budget_stopped),
                        };
                        in_flight_workers.fetch_add(1, Ordering::SeqCst);
                        join_set.spawn(async move {
                            let _permit = permit;
                            run_engine_iteration(task).await;
                        });
                    }
                }
            }
            while join_set.join_next().await.is_some() {}
            // Re-enter dispatch if a tail-wave worker refunded an iteration slot.
            if *shutdown_rx.borrow()
                || self.options.budget.is_exhausted()
                || budget_stopped.load(Ordering::SeqCst)
                || halted.load(Ordering::SeqCst)
                || next_iter.load(Ordering::SeqCst) >= max_iters
            {
                break;
            }
        }
        let bsnap = self.options.budget.snapshot();
        flush_auxiliary_usage(
            &self.engine,
            &self.options.budget,
            &budget_ledger,
            initial_budget,
            None,
            None,
        )
        .await;
        self.engine
            .sync_budget_usage(bsnap.spent_tokens, bsnap.spent_usd)
            .await;
        self.engine.checkpoint().await?;
        let st = self.engine.status().await?;
        let checkpoint_path = self.engine.persistence().db_path().to_path_buf();
        let cost_basis = if bsnap.unknown_cost_calls > 0 {
            CostBasis::Unknown
        } else if bsnap.spent_usd > 0.0 {
            CostBasis::Estimated
        } else {
            CostBasis::Zero
        };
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
            unknown_cost_calls: bsnap.unknown_cost_calls,
            cost_basis,
            stopped_by_budget: self.options.budget.is_exhausted()
                || budget_stopped.load(Ordering::SeqCst)
                || bsnap.calls_rejected > 0,
            stopped_by_signal: *shutdown_rx.borrow(),
            checkpoint_path,
        })
    }
}

/// Per-run ledger separating proposal spend already committed by `Governor::commit_evaluated`
/// from auxiliary non-proposal LLM spend (ideation, reflection, strategy evolution, retries).
#[derive(Debug, Default)]
pub(crate) struct RunnerBudgetLedger {
    committed_tokens: u64,
    committed_usd: f64,
    recorded_aux_tokens: u64,
    recorded_aux_usd: f64,
}

pub(crate) struct EngineWorkerTask {
    pub(crate) cur: u64,
    pub(crate) gepa_every: u64,
    pub(crate) max_patch_attempts: usize,
    pub(crate) enable_dream_replay: bool,
    pub(crate) include_shared_pool: bool,
    pub(crate) branch_width: usize,
    pub(crate) refinement_depth: usize,
    pub(crate) enforce_change_manifest: bool,
    pub(crate) higher_is_better: bool,
    pub(crate) effective_concurrency: usize,
    pub(crate) max_non_eval_retries: u64,
    pub(crate) lang: String,
    pub(crate) engine: EngineHandle,
    pub(crate) mutator: Arc<dyn Mutator>,
    pub(crate) reflector: Option<Arc<LlmMetaReflector>>,
    pub(crate) evolver: Option<Arc<LlmStrategyEvolver>>,
    pub(crate) novelty: Arc<NoveltyFilter>,
    pub(crate) budget: BudgetGuard,
    pub(crate) initial_budget: (u64, f64),
    pub(crate) budget_ledger: Arc<Mutex<RunnerBudgetLedger>>,
    pub(crate) in_flight_workers: Arc<std::sync::atomic::AtomicUsize>,
    pub(crate) evo_guard: Arc<Mutex<()>>,
    pub(crate) branch_guard: Arc<Mutex<()>>,
    pub(crate) plan_search_populated: Arc<AtomicBool>,
    pub(crate) next_iter: Arc<AtomicU64>,
    pub(crate) non_eval_retries: Arc<AtomicU64>,
    pub(crate) patch_failures: Arc<AtomicU64>,
    pub(crate) novelty_rejections: Arc<AtomicU64>,
    pub(crate) halted: Arc<AtomicBool>,
    pub(crate) budget_stopped: Arc<AtomicBool>,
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

/// Records auxiliary non-proposal usage only at quiescent points (zero concurrent workers in
/// flight) so concurrent LLM calls are never attributed to a sibling worker or double-counted.
async fn flush_auxiliary_usage(
    engine: &EngineHandle,
    budget: &BudgetGuard,
    ledger_lock: &Arc<Mutex<RunnerBudgetLedger>>,
    initial_budget: (u64, f64),
    candidate_id: Option<CandidateId>,
    iter_label: Option<u64>,
) {
    let (delta_tokens, delta_usd) = {
        let mut ledger = ledger_lock.lock().await;
        let bsnap = budget.snapshot();
        let run_tokens = bsnap.spent_tokens.saturating_sub(initial_budget.0);
        let run_usd = (bsnap.spent_usd - initial_budget.1).max(0.0);
        let target_aux_tokens = run_tokens.saturating_sub(ledger.committed_tokens);
        let target_aux_usd = (run_usd - ledger.committed_usd).max(0.0);
        let dt = target_aux_tokens.saturating_sub(ledger.recorded_aux_tokens);
        let du = (target_aux_usd - ledger.recorded_aux_usd).max(0.0);
        ledger.recorded_aux_tokens = ledger.recorded_aux_tokens.saturating_add(dt);
        ledger.recorded_aux_usd += du;
        (dt, du)
    };
    if delta_tokens > 0 || delta_usd > 0.0 {
        let has_usd = delta_usd.is_finite() && delta_usd > 0.0;
        let label = iter_label.map_or_else(|| "final".to_owned(), |i| i.to_string());
        let req = RecordUsageRequest {
            request_id: None,
            usage_id: format!("runner-aux-{label}-{}", uuid::Uuid::now_v7().simple()),
            source: "llm_runner".to_owned(),
            candidate_id,
            attempt_id: None,
            model: None,
            input_tokens: None,
            output_tokens: None,
            total_tokens: Some(delta_tokens),
            actual_cost_usd: None,
            list_cost_usd: has_usd.then_some(delta_usd),
            cost_basis: Some(if has_usd {
                CostBasis::Estimated
            } else {
                CostBasis::Unknown
            }),
            missing_reason: (!has_usd).then(|| "unpriced_or_zero_usd_delta".to_owned()),
            execution_ms: None,
            credibility: Some("engine_auto".to_owned()),
        };
        if let Err(err) = engine.record_usage(req).await {
            warn!(error = %err, iter = ?iter_label, "failed recording auxiliary runner usage");
        }
    }
}

async fn persist_iteration_usage(
    task: &EngineWorkerTask,
    candidate_id: Option<CandidateId>,
    already_committed: (u64, f64),
) {
    {
        let mut ledger = task.budget_ledger.lock().await;
        ledger.committed_tokens = ledger.committed_tokens.saturating_add(already_committed.0);
        ledger.committed_usd += already_committed.1.max(0.0);
    }
    let remaining = task
        .in_flight_workers
        .fetch_sub(1, Ordering::SeqCst)
        .saturating_sub(1);
    if remaining == 0 {
        flush_auxiliary_usage(
            &task.engine,
            &task.budget,
            &task.budget_ledger,
            task.initial_budget,
            candidate_id,
            Some(task.cur),
        )
        .await;
    }
    let bsnap = task.budget.snapshot();
    task.engine
        .sync_budget_usage(bsnap.spent_tokens, bsnap.spent_usd)
        .await;
}

async fn run_engine_iteration(task: EngineWorkerTask) {
    let (candidate_id, committed_tokens, committed_usd) = run_engine_iteration_inner(&task).await;
    persist_iteration_usage(&task, candidate_id, (committed_tokens, committed_usd)).await;
}

async fn run_engine_iteration_inner(task: &EngineWorkerTask) -> (Option<CandidateId>, u64, f64) {
    if task.budget.is_exhausted()
        || task.budget_stopped.load(Ordering::SeqCst)
        || task.halted.load(Ordering::SeqCst)
    {
        return (None, 0, 0.0);
    }
    if let Err(err) = task.engine.precheck_hard_stops().await {
        if is_halt_error(&err) {
            info!(error = %err, "engine halted before dispatch; stopping dispatch loop");
            task.halted.store(true, Ordering::SeqCst);
        } else {
            warn!(error = %err, "precheck_hard_stops rejected dispatch");
        }
        return (None, 0, 0.0);
    }
    if task.gepa_every > 0
        && task.cur > 0
        && task.cur.is_multiple_of(task.gepa_every)
        && let Ok(Some(mut merge_prop)) = try_gepa_merge_action(&task.engine).await
    {
        let cid = merge_prop.id;
        merge_prop.metadata.insert(
            "executed_supernet_operator".to_owned(),
            serde_json::Value::String(OperatorNode::GepaParetoMerge.as_str().to_owned()),
        );
        if task.enforce_change_manifest {
            ensure_engine_change_manifest(
                &mut merge_prop,
                task.higher_is_better,
                "operator:gepa_pareto_merge",
                "GepaParetoMerge complementary Pareto frontier recombination",
            );
        }
        if commit_gepa_merge_proposal(task, merge_prop, None, &task.lang).await {
            return (Some(cid), 0, 0.0);
        }
    }
    let mut ticket = match task.engine.next_task().await {
        Ok(t) => t,
        Err(err) if is_halt_error(&err) => {
            info!(error = %err, "engine halted; stopping dispatch loop");
            task.halted.store(true, Ordering::SeqCst);
            return (None, 0, 0.0);
        }
        Err(err) => {
            warn!(error = %err, "next_task failed");
            return (None, 0, 0.0);
        }
    };
    let active_op = ticket.supernet_ext.as_ref().map(|e| e.active_operator);
    let prop_lang = ticket
        .parent
        .as_ref()
        .map_or(task.lang.as_str(), |p| p.language.as_str())
        .to_owned();
    if active_op == Some(OperatorNode::GepaParetoMerge)
        && let Ok(Some(mut merge_prop)) = try_gepa_merge_action(&task.engine).await
    {
        let _released = release_ticket_action(&task.engine, &ticket.ticket_id, false).await;
        let cid = merge_prop.id;
        merge_prop.metadata.insert(
            "executed_supernet_operator".to_owned(),
            serde_json::Value::String(OperatorNode::GepaParetoMerge.as_str().to_owned()),
        );
        if task.enforce_change_manifest {
            ensure_engine_change_manifest(
                &mut merge_prop,
                task.higher_is_better,
                "operator:gepa_pareto_merge",
                "GepaParetoMerge complementary Pareto frontier recombination",
            );
        }
        if commit_gepa_merge_proposal(task, merge_prop, Some(ticket.recommended_tier), &prop_lang)
            .await
        {
            return (Some(cid), 0, 0.0);
        }
        refund_iteration_slot(task);
        return (None, 0, 0.0);
    }
    let active_branch = ensure_dream_branch(task, &ticket).await;
    if let Some((idx, _)) = &active_branch {
        ticket.branch_index = Some(*idx);
        ticket.selection.branch_index = Some(*idx);
    }

    // Forced two-stage PlanSearch ideation via LLM + graceful fallback observations.
    let ideated = submit_ideation_if_needed(
        &task.engine,
        task.reflector.as_deref(),
        &task.plan_search_populated,
        &mut ticket,
        &prop_lang,
        task.budget.is_exhausted(),
    )
    .await;

    // Dispatch all 14 supernet OperatorNodes explicitly before candidate mutation.
    let op_prep = prepare_supernet_operator(task, &mut ticket, &prop_lang, ideated).await;
    if op_prep.early_exit_stop {
        let _released = release_ticket_action(&task.engine, &ticket.ticket_id, false).await;
        task.halted.store(true, Ordering::SeqCst);
        info!(ticket_id = %ticket.ticket_id, "early_exit_converged released ticket and skipped LLM+eval");
        return (None, 0, 0.0);
    }

    // AdaEvolve L3 paradigm guidance persisted via SupernetActionKind::CommitParadigm.
    let cached_paradigm = resolve_paradigm_guidance(task, &ticket).await;
    inject_ticket_diagnostics(&mut ticket, cached_paradigm, task.enforce_change_manifest);
    inject_supernet_ext_context(&mut ticket);

    let insp_refs: Vec<&Program> = ticket.inspirations.iter().collect();
    let mut last_err = None;
    let mut prop = None;
    if let Some((ref trial, ref sub_code)) = op_prep.tpe_direct_code {
        let (proposed_code, candidate_files, entrypoint_path) =
            if let Some(parent) = ticket.parent.as_ref() {
                let mut files = parent.candidate_files.clone();
                let ep = parent.entrypoint_path.clone();
                let proposed = if let Some(ref target_key) = op_prep.tpe_target_file {
                    files.insert(target_key.clone(), sub_code.clone());
                    if ep.as_deref() == Some(target_key.as_str()) {
                        sub_code.clone()
                    } else {
                        parent.code.clone()
                    }
                } else {
                    if let Some(ref ep_key) = ep
                        && files.contains_key(ep_key)
                    {
                        files.insert(ep_key.clone(), sub_code.clone());
                    }
                    sub_code.clone()
                };
                (proposed, files, ep)
            } else {
                (sub_code.clone(), BTreeMap::new(), None)
            };
        let mut tpe_prop = Proposal {
            id: CandidateId::new(),
            parent_id: ticket.selection.parent_id,
            secondary_parent_ids: Vec::new(),
            island_id: ticket.island_id,
            variation_op: VariationOpKind::TpeSample,
            proposed_code,
            diff_patch: None,
            rationale: Some(format!(
                "ParametricTpeSweep direct substitution for trial {}",
                trial.trial_id
            )),
            thought: None,
            model: None,
            cost_usd: Some(0.0),
            latency_ms: Some(0),
            tpe_trial: Some(trial.clone()),
            candidate_files,
            entrypoint_path,
            paradigm: None,
            search_mode: Some(SearchMode::LocalTune),
            ticket_id: Some(ticket.ticket_id.clone()),
            branch_index: ticket.branch_index,
            mcts_node_id: ticket.selection.mcts_node_id,
            tpe_trial_id: Some(trial.trial_id),
            tokens_used: Some(0),
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };
        if task.enforce_change_manifest {
            ensure_engine_change_manifest(
                &mut tpe_prop,
                task.higher_is_better,
                "operator:parametric_tpe_sweep",
                &format!(
                    "ParametricTpeSweep direct parameter substitution for trial {}",
                    trial.trial_id
                ),
            );
        }
        prop = Some(tpe_prop);
    } else if let Some(direct_prop) = op_prep.direct_proposal.clone() {
        let direct_canonical = canonical_candidate_text(
            &direct_prop.proposed_code,
            &direct_prop.candidate_files,
            direct_prop.entrypoint_path.as_deref(),
        );
        let direct_sha = brachis_core::code::code_sha256(&direct_canonical);
        let already_evaluated = task.engine.has_code_hash(&direct_sha).await;
        if !already_evaluated {
            info!(
                operator = ?op_prep.executed_operator,
                "evaluating direct zero-LLM synthesized proposal without burning an LLM call"
            );
            prop = Some(direct_prop);
        } else {
            info!(
                operator = ?op_prep.executed_operator,
                "direct zero-LLM proposal already evaluated; falling back to LLM mutation with synthesis hint"
            );
        }
    }
    if prop.is_none() {
        for _ in 0..task.max_patch_attempts {
            if task.budget.is_exhausted()
                || task.budget_stopped.load(Ordering::SeqCst)
                || task.halted.load(Ordering::SeqCst)
            {
                let _released = release_ticket_action(&task.engine, &ticket.ticket_id, false).await;
                return (None, 0, 0.0);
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
                Err(BrachisError::Cancelled(msg)) => {
                    if msg.contains("budget") {
                        task.budget_stopped.store(true, Ordering::SeqCst);
                    }
                    let _released =
                        release_ticket_action(&task.engine, &ticket.ticket_id, false).await;
                    return (None, 0, 0.0);
                }
                Err(e) => last_err = Some(e.to_string()),
            }
        }
    }
    let Some(mut proposal) = prop else {
        task.patch_failures.fetch_add(1, Ordering::SeqCst);
        let _released = release_ticket_action(&task.engine, &ticket.ticket_id, true).await;
        refund_iteration_slot(task);
        return (None, 0, 0.0);
    };

    bind_proposal_to_ticket(&mut proposal, &ticket, active_branch.as_ref(), &op_prep);

    // Enforce NoveltyFilter on canonicalized multi-file text (edit similarity + optional embeddings/LLM judge).
    let proposed_canonical = canonical_candidate_text(
        &proposal.proposed_code,
        &proposal.candidate_files,
        proposal.entrypoint_path.as_deref(),
    );
    let existing_codes: Vec<String> = task
        .engine
        .search_archive(brachis_core::storage::sqlite::CandidateQuery {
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
            let _released = release_ticket_action(&task.engine, &ticket.ticket_id, false).await;
            refund_iteration_slot(task);
            return (None, 0, 0.0);
        }
        Err(BrachisError::Cancelled(msg)) => {
            if msg.contains("budget") {
                task.budget_stopped.store(true, Ordering::SeqCst);
            }
            let _released = release_ticket_action(&task.engine, &ticket.ticket_id, false).await;
            return (None, 0, 0.0);
        }
        Err(err) => warn!(error = %err, "novelty filter check failed open in engine mode"),
    }

    if task.halted.load(Ordering::SeqCst)
        || task.budget_stopped.load(Ordering::SeqCst)
        || task.engine.is_halted().await
    {
        task.halted.store(true, Ordering::SeqCst);
        let _released = release_ticket_action(&task.engine, &ticket.ticket_id, false).await;
        return (None, 0, 0.0);
    }

    // Zero-budget precheck loop with up to 2 repair retries before burning an evaluation.
    let Some(mut proposal) = precheck_and_repair_proposal(
        task,
        &ticket,
        active_branch.as_ref(),
        &op_prep,
        &insp_refs,
        proposal,
    )
    .await
    else {
        task.patch_failures.fetch_add(1, Ordering::SeqCst);
        let _released = release_ticket_action(&task.engine, &ticket.ticket_id, true).await;
        refund_iteration_slot(task);
        return (None, 0, 0.0);
    };

    let prop_op = proposal.variation_op;
    // Materialize candidate into an isolated per-ticket tempdir so workers never depend on
    // mutable main-workspace freeze paths.
    let _isolated_staging =
        match crate::ticket_consumer::IsolatedTicketDir::materialize(&proposal, &prop_lang) {
            Ok(dir) => {
                proposal.metadata.insert(
                    "isolated_staging_files".to_owned(),
                    serde_json::json!(dir.relative_paths()),
                );
                Some(dir)
            }
            Err(err) => {
                warn!(error = %err, "failed materializing isolated ticket staging dir");
                None
            }
        };
    let committed_tokens = proposal.effective_tokens_used().unwrap_or(0);
    let committed_usd = proposal
        .cost_usd
        .filter(|c| c.is_finite() && *c > 0.0)
        .unwrap_or(0.0);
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
            return (None, 0, 0.0);
        }
        Err(err) => {
            warn!(error = %err, "engine evaluate_and_commit failed");
            return (None, 0, 0.0);
        }
    };
    let committed_id = Some(committed.candidate_id);
    let engine_halted = task.engine.is_halted().await;
    if engine_halted {
        info!("engine halted after commit; stopping dispatch loop");
        task.halted.store(true, Ordering::SeqCst);
        if !committed.acceptance.valid_measurement {
            return (committed_id, committed_tokens, committed_usd);
        }
    }

    // MCTS-AHD post-code ThoughtAlign routed through the unified supernet protocol.
    if (ticket.selection.mcts_node_id.is_some()
        || prop_op == VariationOpKind::MctsExpand
        || active_op == Some(OperatorNode::MctsThoughtAlign))
        && let Some(r) = &task.reflector
        && !task.budget.is_exhausted()
        && let Ok(aligned) = r
            .align_thought(&prop_snap, &committed.report, &prop_lang)
            .await
        && !aligned.trim().is_empty()
        && let Err(err) =
            align_mcts_thought_action(&task.engine, committed.candidate_id, &aligned).await
    {
        warn!(error = %err, "supernet mcts_thought_align action failed");
    }

    if engine_halted {
        return (committed_id, committed_tokens, committed_usd);
    }

    // EvoX + Dream-RSI offline replay gated strategy evolution via SupernetActionKind.
    maybe_evolve_strategy(
        task,
        &ticket,
        active_op == Some(OperatorNode::EvolveSearchStrategy),
    )
    .await;

    // Periodic meta-reflection.
    if let Some(r) = &task.reflector
        && !task.budget.is_exhausted()
        && committed.progress.total_evaluations.is_multiple_of(10)
    {
        let recent = task
            .engine
            .search_archive(brachis_core::storage::sqlite::CandidateQuery {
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
    (committed_id, committed_tokens, committed_usd)
}

fn inject_ticket_diagnostics(
    ticket: &mut TaskTicket,
    cached_paradigm: Option<serde_json::Value>,
    enforce_change_manifest: bool,
) {
    let ctx = &mut ticket.selection.prompt_context;
    ctx.insert(
        "ticket_id".to_owned(),
        serde_json::Value::String(ticket.ticket_id.clone()),
    );
    if let Ok(v) = serde_json::to_value(ticket.phase) {
        ctx.insert("ticket_phase".to_owned(), v);
    }
    if let Some(ref tp) = ticket.task_profile {
        ctx.insert(
            "supernet_tier".to_owned(),
            serde_json::Value::String(tp.supernet_tier.as_str().to_owned()),
        );
    }
    if let Some(ref sketch) = ticket.bound_sketch
        && let Ok(v) = serde_json::to_value(sketch)
    {
        ctx.insert("bound_sketch".to_owned(), v);
    }
    if ticket.bytecode_quotas_active {
        ctx.insert(
            "bytecode_quotas_active".to_owned(),
            serde_json::Value::Bool(true),
        );
    }
    if enforce_change_manifest {
        ctx.insert(
            "enforce_change_manifest".to_owned(),
            serde_json::Value::Bool(true),
        );
    }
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

pub(crate) fn is_halt_error(err: &BrachisError) -> bool {
    if let BrachisError::InvalidState(msg) = err {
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

pub(crate) fn default_strategy_policy() -> StrategyPolicy {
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
