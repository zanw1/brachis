//! Pure-Rust Dream-RSI dual-mode engine (zero `brachis-llm` dependency).
//!
//! Unifies:
//! - [`TraceWorld`] and dual-mode [`TraceEnv`] (`Live` / `Replay` sharing [`SearchEnv`])
//! - 9-state [`DirectionCatalog`], 4 [`BranchOrigin`]s, saturation detection, and repair queue
//! - `W x R` [`BranchGridState`] incubation tracking
//! - Offline 5-point `beta` sweep policy dreaming ([`evaluate_policy_beta_sweep`])

pub mod directions;
pub mod replay;
pub mod trace;

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::config::DreamConfig;
use crate::error::Result;
use crate::model::{Program, StrategyPolicy};

pub use directions::{
    BranchOrigin, CATALOG_SCHEMA_VERSION, CatalogThresholds, DirectionAttempt, DirectionCandidate,
    DirectionCatalog, DirectionRecord, DirectionStatus, MechanismProposal, OutcomeClass,
    contains_versioned_identifier, normalize_direction_id,
};
pub use replay::{
    BetaSweepPoint, DREAM_BETA_GRID, DreamPolicy, DreamReplayComparison, DreamReplayConfig,
    DreamReplayReport, FrontierPoint, ReplayRunResult, StrategyDreamPolicy, TraceReplaySummary,
    compare_policies_on_traces, compute_trace_auc, evaluate_policy_beta_sweep,
};
pub use trace::{
    BranchGridState, BranchSlot, BranchStatus, CellMeta, ExecutionRound, GridPlan, Observation,
    ResolvedGridPlan, SearchEnv, TRACE_WORLD_SCHEMA_VERSION, TraceEnv, TraceEnvMode, TraceNode,
    TracePool, TraceWorld, resolve_replay_grid_plan,
};

/// Serializable snapshot of [`DreamEngine`] state persisted across run restarts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamEngineState {
    pub cycle: u64,
    pub catalog: DirectionCatalog,
    pub branch_grid: BranchGridState,
}

/// Stateful Dream-RSI coordinator owned by [`crate::governor::Governor`].
#[derive(Debug, Clone)]
pub struct DreamEngine {
    cycle: u64,
    catalog: DirectionCatalog,
    branch_grid: BranchGridState,
    replay_config: DreamReplayConfig,
    trace_pool: TracePool,
    live_env: TraceEnv,
}

impl DreamEngine {
    /// Initializes a [`DreamEngine`] for `run_dir` using `cfg`.
    #[must_use]
    pub fn new(task_name: impl Into<String>, run_dir: PathBuf, cfg: &DreamConfig) -> Self {
        let task = task_name.into();
        let shared = cfg
            .shared_trace_pool_dir
            .clone()
            .or_else(TracePool::default_shared_dir);
        let live_world = TraceWorld::from_programs("live", 0, &task, 0.0, &[]);
        let live_env = TraceEnv::live(live_world, cfg.replay_max_workers.max(1), None);
        Self {
            cycle: 0,
            catalog: DirectionCatalog::new(task),
            branch_grid: BranchGridState::new(
                cfg.branch_width,
                cfg.refine_steps,
                cfg.baseline_mode,
            ),
            replay_config: DreamReplayConfig {
                max_workers: cfg.replay_max_workers.max(1),
                parallelism_penalty_weight: cfg.replay_parallelism_penalty,
                min_promotion_margin: 1e-6,
            },
            trace_pool: TracePool::new(run_dir.join("trace_pool"), shared),
            live_env,
        }
    }

    /// Returns the live [`TraceEnv`] mirror tracking online branch evaluations.
    #[must_use]
    pub fn live_env(&self) -> &TraceEnv {
        &self.live_env
    }

    /// Records an online evaluated [`TraceNode`] into the live [`TraceEnv`] and reveals it.
    pub fn record_live_evaluation(&mut self, node: TraceNode) {
        let node_id = node.id.clone();
        if self.live_env.mode() == TraceEnvMode::Live
            && self.live_env.record_live_node(node).is_ok()
            && let Err(err) = self.live_env.probe(&node_id)
        {
            tracing::debug!(error = %err, cell = %node_id, "live trace node recorded without immediate reveal");
        }
    }

    /// Rehydrates the live [`TraceEnv`] from persisted run history after `Governor::open_run`
    /// so attempt indices and `execution_rounds()` continue seamlessly across restarts.
    pub fn hydrate_live_trace(&mut self, run_id: &str, baseline_score: f64, programs: &[Program]) {
        let world = TraceWorld::from_programs(
            run_id,
            self.cycle,
            self.catalog.task(),
            baseline_score,
            programs,
        );
        let node_ids: Vec<String> = world
            .nodes
            .iter()
            .filter(|n| n.evaluated)
            .map(|n| n.id.clone())
            .collect();
        self.live_env = TraceEnv::live(world, self.replay_config.max_workers.max(1), None);
        for cid in node_ids {
            if let Err(err) = self.live_env.probe(&cid) {
                tracing::debug!(error = %err, cell = %cid, "skipping unprobeable node during live trace hydration");
            }
        }
    }

    /// Returns root-level direction diversity `(branches, unique_directions, duplicate_rate)`.
    #[must_use]
    pub fn direction_diversity(&self) -> (usize, usize, f64) {
        self.catalog.diversity_summary()
    }

    /// Returns the number of archived dreaming cycles completed on this run.
    #[must_use]
    pub const fn cycle(&self) -> u64 {
        self.cycle
    }

    /// Returns the immutable 9-state [`DirectionCatalog`].
    #[must_use]
    pub fn catalog(&self) -> &DirectionCatalog {
        &self.catalog
    }

    /// Mutably borrows the 9-state [`DirectionCatalog`].
    pub fn catalog_mut(&mut self) -> &mut DirectionCatalog {
        &mut self.catalog
    }

    /// Returns the immutable `W x R` [`BranchGridState`].
    #[must_use]
    pub fn branch_grid(&self) -> &BranchGridState {
        &self.branch_grid
    }

    /// Mutably borrows the `W x R` [`BranchGridState`].
    pub fn branch_grid_mut(&mut self) -> &mut BranchGridState {
        &mut self.branch_grid
    }

    /// Returns the configured offline replay scoring settings.
    #[must_use]
    pub const fn replay_config(&self) -> DreamReplayConfig {
        self.replay_config
    }

    /// Returns the run/shared [`TracePool`] handle.
    #[must_use]
    pub fn trace_pool(&self) -> &TracePool {
        &self.trace_pool
    }

    /// Exports serializable engine state for atomic SQLite persistence.
    pub fn export_state(&self) -> Result<serde_json::Value> {
        Ok(serde_json::to_value(DreamEngineState {
            cycle: self.cycle,
            catalog: self.catalog.clone(),
            branch_grid: self.branch_grid.clone(),
        })?)
    }

    /// Restores engine state from a persisted JSON payload.
    pub fn import_state(&mut self, value: &serde_json::Value) -> Result<()> {
        let state: DreamEngineState = serde_json::from_value(value.clone())?;
        self.cycle = state.cycle;
        self.catalog = state.catalog;
        self.branch_grid = state.branch_grid;
        Ok(())
    }

    /// Archives a [`TraceWorld`] built from `programs` into the run's trace pool and advances `cycle`,
    /// skipping duplicate snapshots when the run's evaluated trace content is unchanged.
    pub fn archive_cycle_trace(
        &mut self,
        run_id: &str,
        baseline_score: f64,
        programs: &[Program],
        mirror_shared: bool,
    ) -> Result<(TraceWorld, PathBuf)> {
        let candidate_cycle = self.cycle.saturating_add(1);
        let trace = TraceWorld::from_programs(
            run_id,
            candidate_cycle,
            self.catalog.task(),
            baseline_score,
            programs,
        );
        let fp = trace.content_fingerprint();
        if let Some(existing) = self
            .trace_pool
            .load_all(false)
            .into_iter()
            .find(|t| t.content_fingerprint() == fp)
        {
            let existing_path = self
                .trace_pool
                .run_pool_dir()
                .join(format!("cycle_{:04}.json", existing.cycle));
            return Ok((existing, existing_path));
        }
        self.cycle = candidate_cycle;
        let path = self.trace_pool.archive_trace(&trace, mirror_shared)?;
        Ok((trace, path))
    }

    /// Evaluates `candidate` against `incumbent` over all pooled traces (plus optional current snapshot).
    pub fn replay_compare(
        &self,
        candidate: &StrategyPolicy,
        incumbent: &StrategyPolicy,
        current_trace: Option<TraceWorld>,
        include_shared_pool: bool,
    ) -> Result<DreamReplayComparison> {
        let mut traces = self.trace_pool.load_all(include_shared_pool);
        if let Some(cur) = current_trace
            && cur.evaluated_count() >= 2
            && !traces.iter().any(|t| {
                t.content_fingerprint() == cur.content_fingerprint()
                    || (t.run_id == cur.run_id && t.cycle == cur.cycle)
            })
        {
            traces.push(cur);
        }
        compare_policies_on_traces(candidate, incumbent, &traces, self.replay_config)
    }
}
