//! Unified [`TraceWorld`], [`TracePool`], [`BranchGridState`], and dual-mode [`TraceEnv`]
//! sharing one [`SearchEnv`] interface across `Live` and `Replay` execution.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::config::BaselineMode;
use crate::dream::directions::{BranchOrigin, OutcomeClass};
use crate::error::{BrachisError, Result};
use crate::model::{CandidateId, GitOid, IslandId, Program};

/// Current serialization schema version for persisted [`TraceWorld`] JSON files.
pub const TRACE_WORLD_SCHEMA_VERSION: u32 = 1;

/// Execution mode of [`TraceEnv`]: online live search or offline frozen-trace replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceEnvMode {
    Live,
    Replay,
}

/// Requested shape of the `W x R` exploration branch grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GridPlan {
    /// Number of parallel branches `W` (`>= 1`).
    pub branch_count: usize,
    /// Maximum refinement depth `R` (`0` means roots only).
    pub refine_count: usize,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub confidence: Option<f64>,
}

impl GridPlan {
    /// Constructs a validated grid plan clamped to at least 1 branch.
    #[must_use]
    pub fn new(branch_count: usize, refine_count: usize, reason: impl Into<String>) -> Self {
        Self {
            branch_count: branch_count.max(1),
            refine_count,
            reason: reason.into(),
            confidence: None,
        }
    }
}

/// Resolved grid plan recording clamping and out-of-support detection during replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedGridPlan {
    pub requested: Option<GridPlan>,
    pub effective: GridPlan,
    pub out_of_support: bool,
    #[serde(default)]
    pub clamp_reasons: Vec<String>,
}

/// Single evaluated or scaffold node inside a frozen or live [`TraceWorld`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceNode {
    pub id: String,
    pub branch: usize,
    pub seq: usize,
    pub attempt: usize,
    #[serde(default)]
    pub parent_id: Option<String>,
    pub score: f64,
    pub valid: bool,
    pub evaluated: bool,
    #[serde(default)]
    pub outcome_class: OutcomeClass,
    #[serde(default)]
    pub direction_id: Option<String>,
    #[serde(default)]
    pub mechanism: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub cost_usd: f64,
}

/// Frozen or live search tree of branches and refinement attempts used by [`TraceEnv`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceWorld {
    pub schema_version: u32,
    pub run_id: String,
    pub cycle: u64,
    pub task_name: String,
    pub baseline_score: f64,
    pub best_score: f64,
    pub nodes: Vec<TraceNode>,
    pub created_at: DateTime<Utc>,
}

impl TraceWorld {
    /// Builds a [`TraceWorld`] from a run's archived [`Program`] history.
    #[must_use]
    pub fn from_programs(
        run_id: impl Into<String>,
        cycle: u64,
        task_name: impl Into<String>,
        baseline_score: f64,
        programs: &[Program],
    ) -> Self {
        let mut sorted: Vec<&Program> = programs.iter().collect();
        sorted.sort_by_key(|p| (p.iteration_found, p.created_at, p.id));

        let mut id_to_node: BTreeMap<CandidateId, (usize, String)> = BTreeMap::new();
        let mut branch_step_counts: BTreeMap<usize, usize> = BTreeMap::new();
        let mut nodes = Vec::with_capacity(sorted.len());
        let mut valid_best: Option<f64> = None;
        let mut champion_best: Option<f64> = None;

        for (seq, prog) in sorted.into_iter().enumerate() {
            let branch = prog.branch_index.unwrap_or_else(|| prog.island_id.index());
            let attempt = *branch_step_counts.get(&branch).unwrap_or(&0);
            branch_step_counts.insert(branch, attempt + 1);

            let node_id = format!("b{branch}_a{attempt}");
            // Keep parent chains strictly intra-branch so replay never deadlocks on cross-branch ancestors.
            let parent_node = if attempt == 0 {
                None
            } else {
                prog.parent_id
                    .and_then(|pid| id_to_node.get(&pid))
                    .filter(|(parent_branch, _)| *parent_branch == branch)
                    .map(|(_, nid)| nid.clone())
                    .or_else(|| Some(format!("b{branch}_a{}", attempt - 1)))
            };
            let report = prog.eval_report.as_ref();
            let raw_score = report
                .and_then(|r| r.primary_score)
                .or_else(|| prog.metrics.get("combined_score").copied())
                .filter(|s| s.is_finite())
                .unwrap_or(0.0);
            let passed = report.is_some_and(|r| {
                matches!(
                    crate::eval::evaluate_measurement_validity(
                        r,
                        true,
                        (prog.acceptance == crate::model::AcceptanceState::Rejected)
                            .then_some(0.05),
                    ),
                    crate::eval::MeasurementValidity::Valid { .. }
                )
            });
            let evaluated = report.is_some();
            if passed {
                valid_best = Some(valid_best.map_or(raw_score, |b| b.max(raw_score)));
                if prog.acceptance.is_champion() {
                    champion_best = Some(champion_best.map_or(raw_score, |b| b.max(raw_score)));
                }
            }
            let outcome_class = OutcomeClass::classify(
                passed,
                report.and_then(|r| r.error_message.as_deref()),
                passed && raw_score > baseline_score,
            );
            let mechanism = prog
                .paradigm
                .clone()
                .or_else(|| prog.effective_changes_description().map(str::to_owned))
                .unwrap_or_default();
            let mut tags = Vec::new();
            if let Some(sm) = prog.search_mode {
                tags.push(sm.as_str().to_owned());
            }
            if let Some(op) = prog.variation_op {
                tags.push(format!("{op:?}").to_ascii_lowercase());
            }
            id_to_node.insert(prog.id, (branch, node_id.clone()));
            nodes.push(TraceNode {
                id: node_id,
                branch,
                seq,
                attempt,
                parent_id: parent_node,
                score: if passed { raw_score } else { 0.0 },
                valid: passed,
                evaluated,
                outcome_class,
                direction_id: prog.paradigm.clone(),
                mechanism,
                tags,
                cost_usd: report.and_then(|r| r.measurements.cost_usd).unwrap_or(0.0),
            });
        }

        let best_score = champion_best
            .or(valid_best)
            .unwrap_or(if baseline_score.is_finite() {
                baseline_score
            } else {
                0.0
            });
        Self {
            schema_version: TRACE_WORLD_SCHEMA_VERSION,
            run_id: run_id.into(),
            cycle,
            task_name: task_name.into(),
            baseline_score: if baseline_score.is_finite() {
                baseline_score
            } else {
                0.0
            },
            best_score: if best_score.is_finite() {
                best_score
            } else {
                0.0
            },
            nodes,
            created_at: Utc::now(),
        }
    }

    /// Returns `(branch_count, max_refine_attempt)` supported by this trace.
    #[must_use]
    pub fn grid_capacity(&self) -> (usize, usize) {
        if self.nodes.is_empty() {
            return (1, 0);
        }
        let branches = self.nodes.iter().map(|n| n.branch).max().unwrap_or(0) + 1;
        let max_attempt = self.nodes.iter().map(|n| n.attempt).max().unwrap_or(0);
        (branches, max_attempt)
    }

    /// Returns the number of evaluated (probeable in replay) nodes.
    #[must_use]
    pub fn evaluated_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.evaluated).count()
    }

    /// Returns a deterministic content fingerprint used to deduplicate unchanged archived traces.
    #[must_use]
    pub fn content_fingerprint(&self) -> (String, usize, usize, Option<(String, u64)>) {
        (
            self.run_id.clone(),
            self.evaluated_count(),
            self.nodes.len(),
            self.nodes.last().map(|n| (n.id.clone(), n.score.to_bits())),
        )
    }

    /// Saves this trace world atomically as JSON.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
        }
        let tmp = path.with_extension("json.tmp");
        let payload = serde_json::to_string_pretty(self)?;
        fs::write(&tmp, payload).map_err(|e| BrachisError::io_path(&tmp, e))?;
        fs::rename(&tmp, path).map_err(|e| BrachisError::io_path(path, e))
    }

    /// Loads a trace world from a JSON file.
    pub fn load_json(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path).map_err(|e| BrachisError::io_path(path, e))?;
        Ok(serde_json::from_str(&raw)?)
    }
}

/// Manages intra-run and cross-run shared [`TraceWorld`] pools on disk.
#[derive(Debug, Clone)]
pub struct TracePool {
    run_pool_dir: PathBuf,
    shared_pool_dir: Option<PathBuf>,
}

impl TracePool {
    /// Creates a trace pool rooted at `run_pool_dir` with optional cross-run `shared_pool_dir`.
    #[must_use]
    pub fn new(run_pool_dir: impl Into<PathBuf>, shared_pool_dir: Option<PathBuf>) -> Self {
        Self {
            run_pool_dir: run_pool_dir.into(),
            shared_pool_dir,
        }
    }

    /// Resolves the default cross-run shared pool directory (`EVOLVE_TRACE_POOL_DIR` or
    /// `~/.local/share/evolve/trace_pool`).
    #[must_use]
    pub fn default_shared_dir() -> Option<PathBuf> {
        if let Some(override_dir) = std::env::var_os("EVOLVE_TRACE_POOL_DIR")
            && !override_dir.is_empty()
        {
            return Some(PathBuf::from(override_dir));
        }
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|h| h.join(".local/share/evolve/trace_pool"))
    }

    /// Returns the run-local trace pool directory path.
    #[must_use]
    pub fn run_pool_dir(&self) -> &Path {
        &self.run_pool_dir
    }

    /// Archives a cycle [`TraceWorld`] into the run pool and optionally mirrors it into the shared pool.
    pub fn archive_trace(&self, trace: &TraceWorld, mirror_shared: bool) -> Result<PathBuf> {
        let filename = format!("cycle_{:04}.json", trace.cycle);
        let local_path = self.run_pool_dir.join(&filename);
        trace.save_json(&local_path)?;
        if mirror_shared && let Some(ref shared) = self.shared_pool_dir {
            let safe_run = trace
                .run_id
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect::<String>();
            let shared_path = shared.join(format!("{safe_run}_{filename}"));
            if let Err(err) = trace.save_json(&shared_path) {
                tracing::warn!(error = %err, path = %shared_path.display(), "failed mirroring trace into shared pool");
            }
        }
        Ok(local_path)
    }

    /// Loads all valid [`TraceWorld`] files from the run pool plus optional cross-run shared pool.
    #[must_use]
    pub fn load_all(&self, include_shared: bool) -> Vec<TraceWorld> {
        let mut traces = Vec::new();
        let mut seen_keys = BTreeSet::new();
        let mut seen_fingerprints = BTreeSet::new();
        let mut load_dir = |dir: &Path| {
            let Ok(entries) = fs::read_dir(dir) else {
                return;
            };
            let mut paths: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
                .collect();
            paths.sort();
            for p in paths {
                match TraceWorld::load_json(&p) {
                    Ok(tw) => {
                        let key = (tw.run_id.clone(), tw.cycle);
                        let fp = tw.content_fingerprint();
                        if seen_keys.insert(key) && seen_fingerprints.insert(fp) {
                            traces.push(tw);
                        }
                    }
                    Err(err) => {
                        tracing::warn!(path = %p.display(), error = %err, "skipping unreadable trace file");
                    }
                }
            }
        };
        load_dir(&self.run_pool_dir);
        if include_shared && let Some(ref shared) = self.shared_pool_dir {
            load_dir(shared);
        }
        traces
    }
}

/// Static coordinates of one cell inside a [`TraceWorld`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellMeta {
    pub id: String,
    pub branch: usize,
    pub seq: usize,
    pub attempt: usize,
    pub parent_id: Option<String>,
    pub tags: Vec<String>,
}

/// Observation delivered to a search policy when revealing a cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    pub cell_id: String,
    pub branch: usize,
    pub attempt: usize,
    pub score: f64,
    pub valid: bool,
    pub evaluated: bool,
    pub outcome_class: OutcomeClass,
    pub delta_vs_baseline: f64,
    pub delta_vs_parent: Option<f64>,
    pub budget_spent: usize,
    pub best_after: Option<f64>,
}

/// One logged batch-probe round in an execution trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionRound {
    pub round: usize,
    pub batch_cells: Vec<String>,
    pub worker_cap: usize,
    pub sequential_rounds_added: usize,
    pub outcomes: Vec<Observation>,
}

/// Common search-environment interface shared identically by `Live` and `Replay` modes.
pub trait SearchEnv {
    /// Resets revealed observations and round counters to the initial state.
    fn reset(&mut self);
    /// Returns the baseline score of the underlying trace world.
    fn baseline_score(&self) -> f64;
    /// Returns the worker concurrency cap used to price batch probes.
    fn max_parallelism(&self) -> usize;
    /// Returns `true` when no legal actions remain.
    fn is_done(&self) -> bool;
    /// Returns all currently legal cell IDs respecting parent dependencies and grid bounds.
    fn legal_actions(&self) -> Vec<String>;
    /// Returns legal unrevealed root cell IDs sorted by branch index.
    fn legal_roots(&self) -> Vec<String>;
    /// Returns branch indices whose root cell has already been revealed.
    fn opened_branches(&self) -> Vec<usize>;
    /// Returns static metadata for `cell_id`.
    fn meta(&self, cell_id: &str) -> Option<CellMeta>;
    /// Returns all observations revealed so far.
    fn observed(&self) -> &BTreeMap<String, Observation>;
    /// Returns total cell evaluations spent so far.
    fn budget_spent(&self) -> usize;
    /// Returns best valid score observed so far (`None` when zero valid probes occurred).
    fn best_so_far(&self) -> Option<f64>;
    /// Returns the trace's best achievable score used as the replay target threshold.
    fn target_score(&self) -> f64;
    /// Returns total logical policy decision rounds.
    fn decision_rounds(&self) -> usize;
    /// Returns worker-capped sequential rounds accumulated across all batch probes.
    fn effective_sequential_rounds(&self) -> usize;
    /// Probes a single legal cell.
    fn probe(&mut self, cell_id: &str) -> Result<Observation>;
    /// Probes a dependency-ready wave of legal cells under `max_workers`.
    fn probe_batch(
        &mut self,
        cell_ids: &[String],
        max_workers: Option<usize>,
    ) -> Result<Vec<Observation>>;
}

/// Unified dual-mode trace environment (`Live` executes/records; `Replay` reveals frozen nodes).
#[derive(Debug, Clone)]
pub struct TraceEnv {
    mode: TraceEnvMode,
    trace: TraceWorld,
    by_id: BTreeMap<String, usize>,
    max_workers: usize,
    grid_plan: Option<GridPlan>,
    revealed: BTreeMap<String, Observation>,
    order: Vec<String>,
    cost_per_branch: BTreeMap<usize, usize>,
    budget_spent: usize,
    best_so_far: f64,
    has_valid_obs: bool,
    decision_rounds: usize,
    effective_sequential_rounds: usize,
    batch_sizes: Vec<usize>,
    rounds: Vec<ExecutionRound>,
}

impl TraceEnv {
    /// Constructs a replay-mode [`TraceEnv`] over a frozen [`TraceWorld`].
    #[must_use]
    pub fn replay(trace: TraceWorld, max_workers: usize, grid_plan: Option<GridPlan>) -> Self {
        Self::new(TraceEnvMode::Replay, trace, max_workers, grid_plan)
    }

    /// Constructs a live-mode [`TraceEnv`] initialized with an online [`TraceWorld`].
    #[must_use]
    pub fn live(trace: TraceWorld, max_workers: usize, grid_plan: Option<GridPlan>) -> Self {
        Self::new(TraceEnvMode::Live, trace, max_workers, grid_plan)
    }

    fn new(
        mode: TraceEnvMode,
        trace: TraceWorld,
        max_workers: usize,
        grid_plan: Option<GridPlan>,
    ) -> Self {
        let by_id = trace
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id.clone(), i))
            .collect();
        Self {
            mode,
            trace,
            by_id,
            max_workers: max_workers.max(1),
            grid_plan,
            revealed: BTreeMap::new(),
            order: Vec::new(),
            cost_per_branch: BTreeMap::new(),
            budget_spent: 0,
            best_so_far: f64::NEG_INFINITY,
            has_valid_obs: false,
            decision_rounds: 0,
            effective_sequential_rounds: 0,
            batch_sizes: Vec::new(),
            rounds: Vec::new(),
        }
    }

    /// Returns the operating mode (`Live` or `Replay`).
    #[must_use]
    pub const fn mode(&self) -> TraceEnvMode {
        self.mode
    }

    /// Returns recorded decision rounds for diagnostics and replay auditing.
    #[must_use]
    pub fn execution_rounds(&self) -> &[ExecutionRound] {
        &self.rounds
    }

    /// Returns the underlying [`TraceWorld`].
    #[must_use]
    pub fn trace(&self) -> &TraceWorld {
        &self.trace
    }

    /// Returns batch sizes chosen at each decision round.
    #[must_use]
    pub fn batch_sizes(&self) -> &[usize] {
        &self.batch_sizes
    }

    /// Inserts or updates a node during `Live` execution before revealing it.
    pub fn record_live_node(&mut self, node: TraceNode) -> Result<()> {
        if self.mode != TraceEnvMode::Live {
            return Err(BrachisError::InvalidState(
                "cannot record live nodes on a replay TraceEnv".to_owned(),
            ));
        }
        let had_valid = self.trace.nodes.iter().any(|n| n.valid);
        if node.valid
            && node.score.is_finite()
            && (!had_valid || node.score > self.trace.best_score)
        {
            self.trace.best_score = node.score;
        }
        if let Some(&idx) = self.by_id.get(&node.id) {
            self.trace.nodes[idx] = node;
        } else {
            let idx = self.trace.nodes.len();
            self.by_id.insert(node.id.clone(), idx);
            self.trace.nodes.push(node);
        }
        Ok(())
    }

    fn reveal_cell(&mut self, cell_id: &str) -> Result<Observation> {
        let &idx = self
            .by_id
            .get(cell_id)
            .ok_or_else(|| BrachisError::NotFound(format!("trace cell {cell_id:?} not found")))?;
        let node = &self.trace.nodes[idx];
        if self.mode == TraceEnvMode::Replay && !node.evaluated {
            return Err(BrachisError::InvalidState(format!(
                "replay cannot reveal unevaluated cell {cell_id:?}"
            )));
        }
        let parent_score = node
            .parent_id
            .as_deref()
            .and_then(|pid| self.revealed.get(pid))
            .map(|o| o.score);
        self.budget_spent = self.budget_spent.saturating_add(1);
        let score = if node.score.is_finite() {
            node.score
        } else {
            0.0
        };
        if node.valid && (!self.has_valid_obs || score > self.best_so_far) {
            self.best_so_far = score;
            self.has_valid_obs = true;
        }
        let best_after = self.has_valid_obs.then_some(self.best_so_far);
        let obs = Observation {
            cell_id: node.id.clone(),
            branch: node.branch,
            attempt: node.attempt,
            score,
            valid: node.valid,
            evaluated: node.evaluated,
            outcome_class: node.outcome_class,
            delta_vs_baseline: score - self.trace.baseline_score,
            delta_vs_parent: parent_score.map(|ps| score - ps),
            budget_spent: self.budget_spent,
            best_after,
        };
        self.revealed.insert(node.id.clone(), obs.clone());
        self.order.push(node.id.clone());
        *self.cost_per_branch.entry(node.branch).or_insert(0) += 1;
        Ok(obs)
    }
}

impl SearchEnv for TraceEnv {
    fn reset(&mut self) {
        self.revealed.clear();
        self.order.clear();
        self.cost_per_branch.clear();
        self.budget_spent = 0;
        self.best_so_far = f64::NEG_INFINITY;
        self.has_valid_obs = false;
        self.decision_rounds = 0;
        self.effective_sequential_rounds = 0;
        self.batch_sizes.clear();
        self.rounds.clear();
    }

    fn baseline_score(&self) -> f64 {
        self.trace.baseline_score
    }

    fn max_parallelism(&self) -> usize {
        self.max_workers
    }

    fn is_done(&self) -> bool {
        self.legal_actions().is_empty()
    }

    fn legal_actions(&self) -> Vec<String> {
        let mut out = Vec::new();
        for node in &self.trace.nodes {
            if self.revealed.contains_key(&node.id) {
                continue;
            }
            if let Some(ref plan) = self.grid_plan
                && (node.branch >= plan.branch_count || node.attempt > plan.refine_count)
            {
                continue;
            }
            let parent_ready = node
                .parent_id
                .as_deref()
                .is_none_or(|pid| self.revealed.contains_key(pid));
            if !parent_ready {
                continue;
            }
            if self.mode == TraceEnvMode::Replay && !node.evaluated {
                continue;
            }
            out.push(node.id.clone());
        }
        out
    }

    fn legal_roots(&self) -> Vec<String> {
        let mut roots: Vec<String> = self
            .legal_actions()
            .into_iter()
            .filter(|cid| self.meta(cid).is_some_and(|m| m.parent_id.is_none()))
            .collect();
        roots.sort_by_key(|cid| self.meta(cid).map_or(usize::MAX, |m| m.branch));
        roots
    }

    fn opened_branches(&self) -> Vec<usize> {
        let mut branches = BTreeSet::new();
        for (cid, obs) in &self.revealed {
            if self.meta(cid).is_some_and(|m| m.parent_id.is_none()) {
                branches.insert(obs.branch);
            }
        }
        branches.into_iter().collect()
    }

    fn meta(&self, cell_id: &str) -> Option<CellMeta> {
        let &idx = self.by_id.get(cell_id)?;
        let n = &self.trace.nodes[idx];
        Some(CellMeta {
            id: n.id.clone(),
            branch: n.branch,
            seq: n.seq,
            attempt: n.attempt,
            parent_id: n.parent_id.clone(),
            tags: n.tags.clone(),
        })
    }

    fn observed(&self) -> &BTreeMap<String, Observation> {
        &self.revealed
    }

    fn budget_spent(&self) -> usize {
        self.budget_spent
    }

    fn best_so_far(&self) -> Option<f64> {
        self.has_valid_obs.then_some(self.best_so_far)
    }

    fn target_score(&self) -> f64 {
        self.trace.best_score
    }

    fn decision_rounds(&self) -> usize {
        self.decision_rounds
    }

    fn effective_sequential_rounds(&self) -> usize {
        self.effective_sequential_rounds
    }

    fn probe(&mut self, cell_id: &str) -> Result<Observation> {
        let batch = vec![cell_id.to_owned()];
        let mut out = self.probe_batch(&batch, None)?;
        out.pop()
            .ok_or_else(|| BrachisError::Internal("probe_batch returned empty result".to_owned()))
    }

    fn probe_batch(
        &mut self,
        cell_ids: &[String],
        max_workers: Option<usize>,
    ) -> Result<Vec<Observation>> {
        if cell_ids.is_empty() {
            return Ok(Vec::new());
        }
        let legal: BTreeSet<String> = self.legal_actions().into_iter().collect();
        let mut ordered: Vec<String> = cell_ids.to_vec();
        ordered.sort_by_key(|cid| {
            self.meta(cid)
                .map_or((usize::MAX, usize::MAX), |m| (m.branch, m.seq))
        });
        ordered.dedup();
        for cid in &ordered {
            if self.revealed.contains_key(cid) {
                return Err(BrachisError::Validation(format!(
                    "cell {cid:?} already revealed"
                )));
            }
            if !legal.contains(cid) {
                return Err(BrachisError::Validation(format!(
                    "illegal probe in batch: {cid:?}"
                )));
            }
        }

        let workers = max_workers.unwrap_or(self.max_workers).max(1);
        let seq_added = ordered.len().div_ceil(workers);
        self.decision_rounds = self.decision_rounds.saturating_add(1);
        self.effective_sequential_rounds =
            self.effective_sequential_rounds.saturating_add(seq_added);
        self.batch_sizes.push(ordered.len());

        let mut outcomes = Vec::with_capacity(ordered.len());
        for cid in &ordered {
            outcomes.push(self.reveal_cell(cid)?);
        }
        self.rounds.push(ExecutionRound {
            round: self.decision_rounds,
            batch_cells: ordered,
            worker_cap: workers,
            sequential_rounds_added: seq_added,
            outcomes: outcomes.clone(),
        });
        Ok(outcomes)
    }
}

/// Lifecycle state of one physical branch slot in the `W x R` branch grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchStatus {
    #[default]
    Open,
    Incubating,
    Promoted,
    Saturated,
    Exhausted,
}

/// Persistent state of a single physical exploration branch (`b0..b{W-1}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchSlot {
    pub branch_index: usize,
    pub island_id: IslandId,
    pub origin: BranchOrigin,
    #[serde(default)]
    pub direction_id: Option<String>,
    pub baseline_mode: BaselineMode,
    #[serde(default)]
    pub root_candidate_id: Option<CandidateId>,
    #[serde(default)]
    pub head_candidate_id: Option<CandidateId>,
    #[serde(default)]
    pub head_score: Option<f64>,
    pub refine_step: usize,
    pub max_refine_steps: usize,
    #[serde(default)]
    pub worktree_path: Option<PathBuf>,
    #[serde(default)]
    pub git_oid: Option<GitOid>,
    pub status: BranchStatus,
}

impl BranchSlot {
    /// Returns `true` while the branch is still inside its protected `R`-step incubation window.
    #[must_use]
    pub const fn is_incubating(&self) -> bool {
        matches!(self.status, BranchStatus::Open | BranchStatus::Incubating)
            && self.refine_step < self.max_refine_steps
    }

    /// Returns `true` while this branch owns an active worktree (including after promotion).
    #[must_use]
    pub const fn is_active_worktree(&self) -> bool {
        self.is_incubating()
            || (matches!(self.status, BranchStatus::Promoted) && self.worktree_path.is_some())
    }
}

/// Persistent `W x R` branch grid tracking physical branch worktrees and incubation state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchGridState {
    width: usize,
    refine_steps: usize,
    default_baseline_mode: BaselineMode,
    branches: BTreeMap<usize, BranchSlot>,
    #[serde(default)]
    active_branch: Option<usize>,
}

impl Default for BranchGridState {
    fn default() -> Self {
        Self::new(4, 3, BaselineMode::CleanWithChampionHistory)
    }
}

impl BranchGridState {
    /// Creates a branch grid configured with `W = width` and `R = refine_steps`.
    #[must_use]
    pub fn new(width: usize, refine_steps: usize, default_baseline_mode: BaselineMode) -> Self {
        Self {
            width: width.max(1),
            refine_steps,
            default_baseline_mode,
            branches: BTreeMap::new(),
            active_branch: None,
        }
    }

    /// Returns the configured maximum parallel branch width `W`.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Returns the configured branch refinement incubation depth `R`.
    #[must_use]
    pub const fn refine_steps(&self) -> usize {
        self.refine_steps
    }

    /// Returns the default branch baseline mode.
    #[must_use]
    pub const fn default_baseline_mode(&self) -> BaselineMode {
        self.default_baseline_mode
    }

    /// Updates live branch width `W` and incubation depth `R` when strategies evolve.
    pub fn set_grid_dimensions(&mut self, width: Option<usize>, refine_steps: Option<usize>) {
        if let Some(w) = width {
            self.width = w.max(1);
        }
        if let Some(r) = refine_steps {
            self.refine_steps = r;
        }
    }

    /// Returns all tracked branch slots indexed by branch number.
    #[must_use]
    pub fn branches(&self) -> &BTreeMap<usize, BranchSlot> {
        &self.branches
    }

    /// Returns the most recently opened active branch index, if any.
    #[must_use]
    pub const fn active_branch(&self) -> Option<usize> {
        self.active_branch
    }

    /// Opens or updates a branch slot `branch_index` and marks it active.
    pub fn open_branch(&mut self, slot: BranchSlot) {
        let idx = slot.branch_index;
        self.branches.insert(idx, slot);
        self.active_branch = Some(idx);
    }

    /// Looks up a branch slot by index.
    #[must_use]
    pub fn get(&self, branch_index: usize) -> Option<&BranchSlot> {
        self.branches.get(&branch_index)
    }

    /// Mutably borrows a branch slot by index.
    pub fn get_mut(&mut self, branch_index: usize) -> Option<&mut BranchSlot> {
        self.branches.get_mut(&branch_index)
    }

    /// Advances branch head after one evaluated candidate on `branch_index`.
    pub fn record_branch_eval(
        &mut self,
        branch_index: usize,
        candidate_id: CandidateId,
        score: Option<f64>,
        admitted: bool,
        promoted: bool,
        git_oid: Option<GitOid>,
    ) {
        if let Some(slot) = self.branches.get_mut(&branch_index) {
            slot.refine_step = slot.refine_step.saturating_add(1);
            if slot.root_candidate_id.is_none() && admitted {
                slot.root_candidate_id = Some(candidate_id);
            }
            if admitted {
                let establish_clean_root = slot.refine_step == 1
                    && slot.baseline_mode == BaselineMode::CleanWithChampionHistory;
                let better_than_head = establish_clean_root
                    || match (slot.head_score, score) {
                        (None, Some(_)) => true,
                        (Some(hs), Some(sc)) => sc >= hs,
                        _ => slot.head_candidate_id.is_none(),
                    };
                if better_than_head {
                    slot.head_candidate_id = Some(candidate_id);
                    if let Some(sc) = score.filter(|s| s.is_finite()) {
                        slot.head_score = Some(sc);
                    }
                    if git_oid.is_some() {
                        slot.git_oid = git_oid;
                    }
                }
            }
            slot.status = if promoted {
                BranchStatus::Promoted
            } else if slot.refine_step >= slot.max_refine_steps {
                BranchStatus::Exhausted
            } else {
                BranchStatus::Incubating
            };
        }
    }
}

/// Validates a requested [`GridPlan`] against trace support bounds during replay.
#[must_use]
pub fn resolve_replay_grid_plan(
    requested: Option<GridPlan>,
    trace: &TraceWorld,
) -> ResolvedGridPlan {
    let (support_w, support_r) = trace.grid_capacity();
    let fallback = GridPlan::new(support_w, support_r, "trace support grid");
    let Some(req) = requested else {
        return ResolvedGridPlan {
            requested: None,
            effective: fallback,
            out_of_support: false,
            clamp_reasons: Vec::new(),
        };
    };
    let mut out_of_support = false;
    let mut clamp_reasons = Vec::new();
    if req.branch_count > support_w {
        out_of_support = true;
        clamp_reasons.push("requested_branch_count_exceeds_trace_support".to_owned());
    }
    if req.refine_count > support_r {
        out_of_support = true;
        clamp_reasons.push("requested_refine_count_exceeds_trace_support".to_owned());
    }
    let effective = GridPlan {
        branch_count: req.branch_count.clamp(1, support_w.max(1)),
        refine_count: req.refine_count.min(support_r),
        reason: req.reason.clone(),
        confidence: req.confidence,
    };
    ResolvedGridPlan {
        requested: Some(req),
        effective,
        out_of_support,
        clamp_reasons,
    }
}
