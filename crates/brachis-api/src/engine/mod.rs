//! [`ServiceBackend`] backed directly by `brachis_core::governor::EngineHandle` (SQLite WAL +
//! JSONL forensic ledger + Git worktree DAG + sandboxed evaluator + profiler + TPE tuner).

mod dream;
mod evaluate;
mod evaluate_format;
mod external_ops;
mod init_status;
mod next_task;
mod probe_docker;
mod probe_tpe;
mod recovery_ops;
mod status_resources;
mod supernet_ops;
mod synthesis;
mod tpe_suggest;
mod workspace_diag;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use async_trait::async_trait;
use brachis_core::config::{EvolutionConfig, SandboxMode};
use brachis_core::governor::{CommitResult, EngineHandle};
use brachis_core::model::*;
use brachis_core::selection::BottleneckItem;
use brachis_core::traits::EvalPipeline;
use chrono::Utc;
use serde_json::Value;
use tokio::sync::{Mutex, RwLock};
use uuid::Uuid;

use crate::backend::{ServiceBackend, fitness_score};
use crate::error::ApiError;
use crate::types::*;

/// Task-local carrier enabling real multi-pass evidence collection when `robust_audit=true`.
#[derive(Debug, Default)]
pub(crate) struct RobustAuditContext {
    pub(crate) is_t3_full_bench: bool,
    pub(crate) captured: std::sync::Mutex<Option<brachis_sandbox::RobustAuditInput>>,
}

tokio::task_local! {
    pub(crate) static ROBUST_AUDIT_CTX: Arc<RobustAuditContext>;
    pub(crate) static EMPIRICAL_TCI_OVERRIDE: Option<bool>;
    pub(crate) static ROLLBACK_INCLUDE_PAYLOAD: bool;
    pub(crate) static GATE_MARGINS_LIMIT: Option<usize>;
    pub(crate) static EQSAT_EXPLICIT_TARGET: bool;
}

struct TempStateGuard(PathBuf);
impl Drop for TempStateGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(
                path = %self.0.display(),
                error = %err,
                "failed removing temp MCP state dir"
            );
        }
    }
}

pub(super) struct ProposalDraft {
    pub(super) parent_id: Option<CandidateId>,
    pub(super) secondary_parent_ids: Vec<CandidateId>,
    pub(super) island: usize,
    pub(super) op: VariationOpKind,
    pub(super) code: String,
    pub(super) desc: String,
    pub(super) candidate_files: BTreeMap<String, String>,
    pub(super) entrypoint_path: Option<String>,
    pub(super) paradigm: Option<String>,
    pub(super) search_mode: Option<SearchMode>,
    pub(super) ticket_id: Option<String>,
    pub(super) branch_index: Option<usize>,
    pub(super) mcts_node_id: Option<usize>,
    pub(super) tpe_trial_id: Option<u64>,
    pub(super) require_structural_change: bool,
    pub(super) thought: Option<String>,
    pub(super) metadata: BTreeMap<String, Value>,
}

pub(super) struct PreEvalCommit {
    pub(super) proposal: Proposal,
    pub(super) status: EvalStatus,
    pub(super) score: Option<f64>,
    pub(super) metrics: BTreeMap<String, f64>,
    pub(super) artifacts: BTreeMap<String, String>,
    pub(super) trace: String,
}

/// Metadata supplied when attaching an existing [`EngineHandle`] to [`EngineBackend`].
#[derive(Debug, Clone)]
pub struct AttachedRunMeta {
    /// Workspace directory containing client-editable candidate files.
    pub workspace_dir: PathBuf,
    /// Directory storing persisted SQLite/ledger/checkpoint artifacts for the run.
    pub output_dir: PathBuf,
    /// MAP-Elites feature dimensions tracked for this run.
    pub feature_dimensions: Vec<String>,
    /// Number of evolutionary islands configured for the run.
    pub num_islands: usize,
    /// Human-readable run or session name.
    pub name: String,
}

#[derive(Clone)]
pub(super) struct ManagedRun {
    pub(super) handle: EngineHandle,
    pub(super) workspace_dir: PathBuf,
    pub(super) output_dir: PathBuf,
    pub(super) feature_dimensions: Vec<String>,
    pub(super) name: String,
    pub(super) sandbox_mode: SandboxMode,
    pub(super) python_bin: String,
    pub(super) timeout_secs: u64,
    pub(super) exclusive_benchmark: bool,
    pub(super) allow_unix_sockets: Vec<PathBuf>,
    pub(super) sandbox_writable_dirs: Vec<PathBuf>,
    pub(super) base_config: EvolutionConfig,
    pub(super) exclusive_eval_lock: Arc<Mutex<()>>,
}

/// Production and test [`ServiceBackend`] delegating all state, evaluation, and persistence to
/// [`EngineHandle`]. Zero dependency on `brachis-llm`.
#[derive(Clone)]
pub struct EngineBackend {
    pub(super) state_dir: PathBuf,
    _temp_guard: Option<Arc<TempStateGuard>>,
    pub(super) runs: Arc<RwLock<BTreeMap<String, ManagedRun>>>,
    pub(super) closed_runs: Arc<RwLock<BTreeSet<String>>>,
    pub(super) default_evaluator: Option<Arc<dyn EvalPipeline>>,
}

/// Rounds a finite float to `places` decimal places, returning `0.0` for non-finite inputs.
pub(super) fn round_dp(val: f64, places: i32) -> f64 {
    if !val.is_finite() {
        return 0.0;
    }
    let factor = 10_f64.powi(places);
    (val * factor).round() / factor
}

/// Returns `true` for dynamic-loader, Python startup, or shell hook env keys forbidden in tool runs.
pub(super) fn is_dangerous_env_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    upper.starts_with("DYLD_")
        || upper.starts_with("LD_")
        || upper.starts_with("BASH_FUNC_")
        || matches!(
            upper.as_str(),
            "PYTHONSTARTUP" | "PYTHONHOME" | "PYTHONPATH" | "BASH_ENV" | "ENV"
        )
}

/// Validates user-supplied environment variable entries against injection and startup hijack keys.
pub(super) fn validate_user_env_vars(
    env: &BTreeMap<String, String>,
    tool_name: &str,
) -> Result<(), ApiError> {
    for key in env.keys() {
        if key.is_empty() || key.contains('=') || key.contains('\0') {
            return Err(ApiError::InvalidInput(format!(
                "invalid environment variable key {key:?} in {tool_name}"
            )));
        }
        if is_dangerous_env_key(key) {
            return Err(ApiError::InvalidInput(format!(
                "disallowed environment variable {key:?} in {tool_name}"
            )));
        }
    }
    Ok(())
}

/// Extracts the human-readable reason string from any [`GateDecision`] variant.
pub(super) fn gate_reason(decision: &GateDecision) -> String {
    match decision {
        GateDecision::Accept { reason, .. }
        | GateDecision::Reject { reason, .. }
        | GateDecision::Defer { reason, .. }
        | GateDecision::Rollback { reason, .. } => reason.clone(),
    }
}

/// Converts top Amdahl bottleneck items into compact MCP DTOs capped at `limit`.
pub(super) fn bottleneck_dtos(items: &[BottleneckItem], limit: usize) -> Vec<BottleneckSummary> {
    items
        .iter()
        .take(limit)
        .map(|b| BottleneckSummary {
            name: b.name.clone(),
            ms: round_dp(b.ms, 2),
            pct: round_dp(b.pct, 1),
            is_compile_tax: b.is_compile_tax,
        })
        .collect()
}

/// Reads workspace-relative files from `ws` without modifying any file on disk,
/// rejecting NUL bytes, absolute paths, `..` traversal, symlinks in any prefix component,
/// and canonical escapes outside `ws`.
pub(super) fn read_workspace_files(
    ws: &Path,
    paths: &[String],
) -> Result<BTreeMap<String, String>, ApiError> {
    let ws_canon = fs::canonicalize(ws).map_err(|e| {
        ApiError::InvalidInput(format!(
            "failed canonicalizing workspace {}: {e}",
            ws.display()
        ))
    })?;
    let mut files = BTreeMap::new();
    for rel in paths {
        if rel.contains('\0') {
            return Err(ApiError::InvalidInput(format!(
                "NUL byte rejected in workspace path {rel:?}"
            )));
        }
        if Path::new(rel).is_absolute() {
            return Err(ApiError::InvalidInput(format!(
                "absolute path rejected in workspace path {rel:?}"
            )));
        }
        let clean = sanitize_relative_path(rel).map_err(ApiError::InvalidInput)?;
        let mut cur = ws_canon.clone();
        for comp in Path::new(&clean).components() {
            match comp {
                std::path::Component::CurDir => continue,
                std::path::Component::Normal(seg) => {
                    cur.push(seg);
                    let meta = fs::symlink_metadata(&cur).map_err(|e| {
                        ApiError::InvalidInput(format!("failed to inspect {}: {e}", cur.display()))
                    })?;
                    if meta.file_type().is_symlink() {
                        return Err(ApiError::InvalidInput(format!(
                            "symlink rejected in workspace path {rel:?}: {}",
                            cur.display()
                        )));
                    }
                }
                std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_) => {
                    return Err(ApiError::InvalidInput(format!(
                        "invalid path component rejected in workspace path {rel:?}"
                    )));
                }
            }
        }
        if cur == ws_canon {
            return Err(ApiError::InvalidInput(format!(
                "workspace path {rel:?} must reference a file"
            )));
        }
        let full_canon = fs::canonicalize(&cur).map_err(|e| {
            ApiError::InvalidInput(format!("failed to canonicalize {}: {e}", cur.display()))
        })?;
        if !full_canon.starts_with(&ws_canon) {
            return Err(ApiError::InvalidInput(format!(
                "workspace path {rel:?} escapes workspace root"
            )));
        }
        let content = fs::read_to_string(&full_canon).map_err(|e| {
            ApiError::InvalidInput(format!("failed to read {}: {e}", full_canon.display()))
        })?;
        files.insert(rel.clone(), content);
    }
    Ok(files)
}

/// Returns canonical root directories allowed for workspace/worktree path containment:
/// active branch worktree (if any), run `workspace_dir`, and remaining materialized worktrees.
pub(super) async fn contained_roots(run: &ManagedRun) -> Vec<PathBuf> {
    let grid = run.handle.branch_grid_state().await;
    let mut roots = Vec::new();
    let active_idx = grid.active_branch();
    if let Some(idx) = active_idx
        && let Some(wt) = grid.get(idx).and_then(|s| s.worktree_path.clone())
    {
        roots.push(wt);
    }
    roots.push(run.workspace_dir.clone());
    for (&idx, slot) in grid.branches().iter().rev() {
        if Some(idx) == active_idx {
            continue;
        }
        if let Some(ref wt) = slot.worktree_path {
            roots.push(wt.clone());
        }
    }
    roots
}

/// Resolves `raw` inside a single explicit root directory (`workspace_dir` or branch worktree),
/// rejecting NUL bytes, `..` traversal, out-of-root absolute paths, and symlink escapes.
pub(super) fn resolve_contained_path_in_root(
    root: &Path,
    raw: &str,
    label: &str,
) -> Result<PathBuf, ApiError> {
    if raw.contains('\0') {
        return Err(ApiError::InvalidInput(format!(
            "NUL byte rejected in {label}"
        )));
    }
    let root_canon = fs::canonicalize(root).map_err(|e| {
        ApiError::InvalidInput(format!(
            "failed canonicalizing root {}: {e}",
            root.display()
        ))
    })?;
    let p = PathBuf::from(raw);
    let candidate = if p.is_absolute() {
        if p.components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(ApiError::InvalidInput(format!(
                "path traversal '..' rejected in {label}"
            )));
        }
        p
    } else {
        let rel = sanitize_relative_path(raw).map_err(ApiError::InvalidInput)?;
        root.join(rel)
    };
    if !candidate.is_file() {
        return Err(ApiError::InvalidInput(format!(
            "{label} {raw:?} not found in {}",
            root.display()
        )));
    }
    let cand_canon = fs::canonicalize(&candidate).map_err(|e| {
        ApiError::InvalidInput(format!("failed canonicalizing {label} {raw:?}: {e}"))
    })?;
    if !cand_canon.starts_with(&root_canon) {
        return Err(ApiError::InvalidInput(format!(
            "{label} {raw:?} escapes workspace root"
        )));
    }
    Ok(cand_canon)
}

/// Resolves a relative or absolute file path against the run workspace or materialized branch
/// worktrees, verifying canonical containment so `..`, absolute escapes, and symlinks are blocked.
pub(super) async fn resolve_contained_source_path(
    run: &ManagedRun,
    raw: &str,
    label: &str,
) -> Result<PathBuf, ApiError> {
    if raw.contains('\0') {
        return Err(ApiError::InvalidInput(format!(
            "NUL byte rejected in {label}"
        )));
    }
    let roots = contained_roots(run).await;
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        if p.components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(ApiError::InvalidInput(format!(
                "path traversal '..' rejected in {label}"
            )));
        }
        if !p.is_file() {
            return Err(ApiError::InvalidInput(format!(
                "{label} {raw:?} not found: {}",
                p.display()
            )));
        }
        let cand_canon = fs::canonicalize(&p).map_err(|e| {
            ApiError::InvalidInput(format!("failed canonicalizing {label} {raw:?}: {e}"))
        })?;
        for root in &roots {
            if let Ok(root_canon) = fs::canonicalize(root)
                && cand_canon.starts_with(&root_canon)
            {
                return Ok(cand_canon);
            }
        }
        return Err(ApiError::InvalidInput(format!(
            "{label} {raw:?} escapes workspace root"
        )));
    }
    let rel = sanitize_relative_path(raw).map_err(ApiError::InvalidInput)?;
    for root in roots {
        let candidate = root.join(&rel);
        if !candidate.is_file() {
            continue;
        }
        let root_canon = fs::canonicalize(&root).map_err(|e| {
            ApiError::InvalidInput(format!(
                "failed canonicalizing root {}: {e}",
                root.display()
            ))
        })?;
        let cand_canon = fs::canonicalize(&candidate).map_err(|e| {
            ApiError::InvalidInput(format!("failed canonicalizing {label} {rel:?}: {e}"))
        })?;
        if !cand_canon.starts_with(&root_canon) {
            return Err(ApiError::InvalidInput(format!(
                "{label} {rel:?} escapes workspace root"
            )));
        }
        return Ok(cand_canon);
    }
    Err(ApiError::InvalidInput(format!(
        "{label} {rel:?} not found in workspace or materialized branch worktrees"
    )))
}

impl EngineBackend {
    /// Creates an engine backend storing SQLite/ledger state under `state_dir`.
    #[must_use]
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        Self {
            state_dir: state_dir.into(),
            _temp_guard: None,
            runs: Arc::new(RwLock::new(BTreeMap::new())),
            closed_runs: Arc::new(RwLock::new(BTreeSet::new())),
            default_evaluator: None,
        }
    }

    /// Creates a real tempdir-backed [`EngineHandle`] backend (auto-cleaned on drop) for tests.
    #[must_use]
    pub fn in_memory() -> Self {
        let dir = std::env::temp_dir().join(format!("brachis-mcp-mem-{}", Uuid::now_v7().simple()));
        if let Err(err) = fs::create_dir_all(&dir) {
            tracing::warn!(
                path = %dir.display(),
                error = %err,
                "failed creating temporary MCP state directory"
            );
        }
        Self {
            state_dir: dir.clone(),
            _temp_guard: Some(Arc::new(TempStateGuard(dir))),
            runs: Arc::new(RwLock::new(BTreeMap::new())),
            closed_runs: Arc::new(RwLock::new(BTreeSet::new())),
            default_evaluator: None,
        }
    }

    /// Injects a default [`EvalPipeline`] attached to every run initialized or resumed here.
    #[must_use]
    pub fn with_evaluator(mut self, evaluator: Arc<dyn EvalPipeline>) -> Self {
        self.default_evaluator = Some(evaluator);
        self
    }

    /// Registers an already-opened [`EngineHandle`] (e.g., shared with `brachis run --with-ui`).
    pub async fn attach_handle(&self, handle: EngineHandle, meta: AttachedRunMeta) {
        let cfg = handle
            .persistence()
            .get_run(handle.run_id().clone())
            .await
            .ok()
            .flatten()
            .map(|r| r.config)
            .unwrap_or_else(|| EvolutionConfig {
                workspace_dir: meta.workspace_dir.clone(),
                state_dir: self.state_dir.clone(),
                ..Default::default()
            });
        self.attach_with_config(handle, meta, cfg, false).await;
    }

    pub(super) async fn attach_with_config(
        &self,
        handle: EngineHandle,
        meta: AttachedRunMeta,
        base_config: EvolutionConfig,
        attach_default_eval: bool,
    ) {
        if attach_default_eval && let Some(ref eval) = self.default_evaluator {
            handle.set_evaluator(Arc::clone(eval)).await;
        }
        let key = handle.run_id().as_str().to_owned();
        let entry = ManagedRun {
            handle,
            workspace_dir: meta.workspace_dir,
            output_dir: meta.output_dir,
            feature_dimensions: meta.feature_dimensions,
            name: meta.name,
            sandbox_mode: base_config.evaluator.sandbox_mode,
            python_bin: base_config
                .evaluator
                .python_bin
                .clone()
                .unwrap_or_else(|| "python3".to_owned()),
            timeout_secs: base_config.evaluator.timeout_secs.max(1),
            exclusive_benchmark: base_config.evaluator.exclusive_benchmark,
            allow_unix_sockets: base_config.evaluator.allow_unix_sockets.clone(),
            sandbox_writable_dirs: base_config.evaluator.sandbox_writable_dirs.clone(),
            base_config,
            exclusive_eval_lock: Arc::new(Mutex::new(())),
        };
        self.closed_runs.write().await.remove(&key);
        self.runs.write().await.insert(key, entry);
    }

    /// Resolves an active run from memory, or transparently auto-resumes it from
    /// `<state_dir>/brachis.db` across MCP server restarts (unless explicitly closed).
    pub(super) async fn get_run(&self, id: &str) -> Result<ManagedRun, ApiError> {
        if let Some(existing) = self.runs.read().await.get(id).cloned() {
            let _synced = existing.handle.sync_with_db_if_stale().await?;
            return Ok(existing);
        }
        if self.closed_runs.read().await.contains(id) {
            return Err(ApiError::NotFound(format!("run/session {id:?} was closed")));
        }
        let db_path = self.state_dir.join("brachis.db");
        if db_path.is_file()
            && let Ok(handle) = EngineHandle::open_run(&self.state_dir, RunId(id.to_owned())).await
        {
            let record = handle
                .persistence()
                .get_run(handle.run_id().clone())
                .await
                .ok()
                .flatten();
            let cfg = record
                .as_ref()
                .map(|r| r.config.clone())
                .unwrap_or_else(|| EvolutionConfig {
                    state_dir: self.state_dir.clone(),
                    ..Default::default()
                });
            let name = record
                .as_ref()
                .and_then(|r| r.name.clone())
                .unwrap_or_else(|| id.to_owned());
            let ws = record
                .as_ref()
                .map(|r| PathBuf::from(&r.workspace_dir))
                .unwrap_or_else(|| cfg.workspace_dir.clone());
            let dims = cfg.database.feature_dimensions.clone();
            let num_islands = handle.island_count().await;
            self.attach_with_config(
                handle,
                AttachedRunMeta {
                    workspace_dir: ws,
                    output_dir: self.state_dir.join("runs").join(id),
                    feature_dimensions: dims,
                    num_islands,
                    name,
                },
                cfg,
                true,
            )
            .await;
            if let Some(resumed) = self.runs.read().await.get(id).cloned() {
                return Ok(resumed);
            }
        }
        Err(ApiError::NotFound(format!("run/session {id:?} not found")))
    }

    /// Resolves a read-only [`EvalPipeline`] for secondary verification probes and empirical
    /// counterfactual TCI evaluations without mutating archive state.
    pub(super) fn resolve_run_evaluator(&self, run: &ManagedRun) -> Option<Arc<dyn EvalPipeline>> {
        if let Some(ref eval) = self.default_evaluator {
            return Some(Arc::clone(eval));
        }
        let cfg = &run.base_config;
        let timeout = std::time::Duration::from_secs(cfg.evaluator.timeout_secs.max(1));
        let parallel = cfg.evaluator.parallel_evaluations.max(1);
        let sandbox = probe_tpe::build_sandbox_for_run(run, &[]);
        if cfg.evaluator.sandbox_mode == SandboxMode::Docker {
            return None;
        }
        if let Some(ref eval_file) = cfg.evaluator_file {
            let resolved_eval = if eval_file.is_absolute() {
                eval_file.clone()
            } else {
                run.workspace_dir.join(eval_file)
            };
            if resolved_eval.extension().and_then(|e| e.to_str()) == Some("py")
                && resolved_eval.is_file()
            {
                let mut bridge =
                    brachis_core::eval::PythonBridgeEvaluator::new(resolved_eval, timeout)
                        .with_python_bin(run.python_bin.clone())
                        .with_cascade(
                            cfg.evaluator.cascade_evaluation,
                            cfg.evaluator.cascade_thresholds.clone(),
                        )
                        .with_feature_dimensions(cfg.database.feature_dimensions.clone())
                        .with_parallel_evaluations(parallel)
                        .with_memory_limit_mb(cfg.evaluator.memory_limit_mb)
                        .with_max_processes(cfg.evaluator.max_processes)
                        .with_evaluator_args(cfg.evaluator.evaluator_args.clone())
                        .with_enable_artifacts(cfg.evaluator.enable_artifacts);
                if let Some(ext) = cfg.file_suffix.as_deref() {
                    let s = if ext.starts_with('.') {
                        ext.to_owned()
                    } else {
                        format!(".{ext}")
                    };
                    bridge = bridge.with_suffix(s);
                } else if let Some(ext) = cfg
                    .initial_program
                    .as_ref()
                    .and_then(|p| p.extension())
                    .and_then(|e| e.to_str())
                {
                    bridge = bridge.with_suffix(format!(".{ext}"));
                }
                if let Some(sb) = sandbox {
                    bridge = bridge.with_sandbox(sb);
                }
                return Some(Arc::new(bridge));
            }
        }
        if let Some(ref cmd_str) = cfg.evaluator.command {
            let mut parts = cmd_str.split_whitespace();
            if let Some(prog) = parts.next() {
                let args: Vec<String> = parts.map(str::to_owned).collect();
                let mut ev =
                    brachis_core::eval::JsonProtocolEvaluator::new(prog, args, timeout, parallel)
                        .with_max_processes(cfg.evaluator.max_processes);
                if let Some(sb) = sandbox {
                    ev = ev.with_sandbox(sb);
                }
                if let Some(mb) = cfg.evaluator.memory_limit_mb {
                    ev = ev.with_memory_limit(mb.saturating_mul(1024 * 1024));
                }
                return Some(Arc::new(ev));
            }
        }
        None
    }

    pub(super) async fn stored_count(handle: &EngineHandle, fallback: u64) -> usize {
        handle
            .persistence()
            .list_candidates(handle.run_id().clone())
            .await
            .map_or(fallback as usize, |r| r.len())
    }

    pub(super) fn reject_ser<T: serde::Serialize>(val: &T) -> Result<(), ApiError> {
        reject_secret_keys(
            &serde_json::to_value(val).map_err(|e| ApiError::InvalidInput(e.to_string()))?,
        )
        .map_err(ApiError::InvalidInput)
    }

    pub(super) fn parse_cid(raw: &str) -> Result<CandidateId, ApiError> {
        raw.parse::<CandidateId>()
            .map_err(|_| ApiError::InvalidInput(format!("invalid candidate UUID {raw:?}")))
    }

    pub(super) fn make_proposal(draft: ProposalDraft) -> Proposal {
        Proposal {
            id: CandidateId::new(),
            parent_id: draft.parent_id,
            secondary_parent_ids: draft.secondary_parent_ids,
            island_id: IslandId::new(draft.island),
            variation_op: draft.op,
            proposed_code: draft.code,
            diff_patch: None,
            rationale: Some(draft.desc),
            thought: draft.thought,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: draft.candidate_files,
            entrypoint_path: draft.entrypoint_path,
            paradigm: draft.paradigm,
            search_mode: draft.search_mode,
            ticket_id: draft.ticket_id,
            branch_index: draft.branch_index,
            mcts_node_id: draft.mcts_node_id,
            tpe_trial_id: draft.tpe_trial_id,
            tokens_used: None,
            require_structural_change: draft.require_structural_change,
            metadata: draft.metadata,
        }
    }

    pub(super) async fn commit_pre_eval(
        handle: &EngineHandle,
        input: PreEvalCommit,
    ) -> Result<CommitResult, ApiError> {
        let pre = EvalReport {
            candidate_id: input.proposal.id,
            status: input.status,
            tier: EvalTier::Full,
            primary_score: input.score,
            measurements: MeasurementTensor {
                scalar_scores: input.metrics,
                artifacts: input.artifacts.clone(),
                ..Default::default()
            },
            evidence: EvalEvidence {
                artifacts: input.artifacts,
                trace_summary: Some(input.trace),
                ..Default::default()
            },
            integrity: Default::default(),
            duration_ms: 0,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        Ok(handle
            .evaluate_and_commit(input.proposal, Some(pre))
            .await?)
    }

    pub(super) fn program_meta(run_id: &str, p: &Program, dims: &[String]) -> ProgramMeta {
        let score = match p.eval_report.as_ref() {
            Some(r) => r.primary_score.or_else(|| {
                (r.status == EvalStatus::Passed && !p.metrics.is_empty())
                    .then(|| fitness_score(&p.metrics, dims))
            }),
            None => (!p.metrics.is_empty()).then(|| fitness_score(&p.metrics, dims)),
        };
        let status = p.eval_report.as_ref().map_or_else(
            || "pending".to_owned(),
            |r| format!("{:?}", r.status).to_ascii_lowercase(),
        );
        let acceptance_state = Some(
            match p.acceptance {
                brachis_core::model::AcceptanceState::Champion => "champion",
                brachis_core::model::AcceptanceState::SteppingStone => "stepping_stone",
                brachis_core::model::AcceptanceState::Rejected => "rejected",
                brachis_core::model::AcceptanceState::Pending => "pending",
            }
            .to_owned(),
        );
        let variation_op = p
            .metadata
            .get("executed_supernet_operator")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .filter(|_| {
                matches!(
                    p.variation_op,
                    None | Some(brachis_core::model::VariationOpKind::Manual)
                )
            })
            .map(str::to_owned)
            .or_else(|| {
                p.variation_op
                    .map(|op| format!("{op:?}").to_ascii_lowercase())
            });
        ProgramMeta {
            id: p.id.to_string(),
            parent_id: p.parent_id.map(|id| id.to_string()),
            island_id: p.island_id.index(),
            generation: p.generation,
            score,
            status,
            acceptance_state,
            is_migrant: p.migrant,
            variation_op,
            metrics: p.metrics.clone(),
            source_uri: format!("brachis://runs/{run_id}/programs/{}/source", p.id),
        }
    }

    pub(super) fn extract_hotspots(program: &Program) -> Vec<HotspotSummary> {
        let Some(rep) = program.eval_report.as_ref() else {
            return Vec::new();
        };
        let hs = rep
            .evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("hotspots"))
            .and_then(|v| serde_json::from_value::<Vec<HotspotSummary>>(v.clone()).ok())
            .or_else(|| {
                let v: Value =
                    serde_json::from_str(rep.evidence.artifacts.get("profiler_hotspots")?).ok()?;
                serde_json::from_value(v.get("hotspots")?.clone()).ok()
            });
        hs.map(|mut v| {
            v.truncate(MAX_HOTSPOTS);
            v
        })
        .unwrap_or_default()
    }
}

#[async_trait]
impl ServiceBackend for EngineBackend {
    async fn list_run_ids(&self) -> Vec<String> {
        let mut ids: BTreeSet<String> = self.runs.read().await.keys().cloned().collect();
        let closed = self.closed_runs.read().await.clone();
        let db_path = self.state_dir.join("brachis.db");
        if db_path.is_file()
            && let Ok(store) = brachis_core::storage::sqlite::SqliteStore::open_read_only(&db_path)
            && let Ok(rows) = store.list_runs(200)
        {
            for r in rows {
                let rid = r.id.as_str().to_owned();
                if !closed.contains(&rid) {
                    ids.insert(rid);
                }
            }
        }
        ids.into_iter().collect()
    }

    async fn run_init(&self, params: RunInitParams) -> Result<RunInitOutput, ApiError> {
        self.run_init_impl(params).await
    }

    async fn next_task(&self, params: NextTaskParams) -> Result<NextTaskOutput, ApiError> {
        self.next_task_impl(params).await
    }

    async fn evaluate_files(&self, params: EvaluateParams) -> Result<EvaluateOutput, ApiError> {
        self.evaluate_files_cancellable_impl(params, None).await
    }

    async fn evaluate_files_cancellable(
        &self,
        params: EvaluateParams,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<EvaluateOutput, ApiError> {
        self.evaluate_files_cancellable_impl(params, cancel_flag)
            .await
    }

    async fn register_async_job(&self, run_id: &str, job_id: &str) {
        self.register_async_job_impl(run_id, job_id).await;
    }

    async fn poll_persisted_job(&self, params: EvalPollParams) -> Result<EvalPollOutput, ApiError> {
        self.poll_persisted_job_impl(params).await
    }

    async fn recovery_state(
        &self,
        params: RecoveryStateParams,
    ) -> Result<RecoveryStateOutput, ApiError> {
        self.recovery_state_impl(params).await
    }

    async fn capabilities(
        &self,
        params: CapabilitiesParams,
    ) -> Result<CapabilitiesOutput, ApiError> {
        self.capabilities_impl(params).await
    }

    async fn freeze_proposal(
        &self,
        params: FreezeProposalParams,
    ) -> Result<FreezeProposalOutput, ApiError> {
        self.freeze_proposal_impl(params).await
    }

    async fn commit_external_result(
        &self,
        params: CommitExternalResultParams,
    ) -> Result<CommitExternalResultOutput, ApiError> {
        self.commit_external_result_impl(params).await
    }

    async fn get_receipt(&self, params: GetReceiptParams) -> Result<GetReceiptOutput, ApiError> {
        self.get_receipt_impl(params).await
    }

    async fn events_since(&self, params: EventsSinceParams) -> Result<EventsSinceOutput, ApiError> {
        self.events_since_impl(params).await
    }

    async fn review_measurement(
        &self,
        params: ReviewMeasurementParams,
    ) -> Result<ReviewMeasurementOutput, ApiError> {
        self.review_measurement_impl(params).await
    }

    async fn record_usage(&self, params: RecordUsageParams) -> Result<RecordUsageOutput, ApiError> {
        self.record_usage_impl(params).await
    }

    async fn record_insight(
        &self,
        params: RecordInsightParams,
    ) -> Result<RecordInsightOutput, ApiError> {
        self.record_insight_impl(params).await
    }

    async fn probe(&self, params: ProbeParams) -> Result<ProbeOutput, ApiError> {
        self.probe_impl(params).await
    }

    async fn tpe_suggest(&self, params: TpeSuggestParams) -> Result<TpeSuggestOutput, ApiError> {
        self.tpe_suggest_impl(params).await
    }

    async fn checkout_branch(
        &self,
        params: CheckoutBranchParams,
    ) -> Result<CheckoutBranchOutput, ApiError> {
        self.checkout_branch_impl(params).await
    }

    async fn dream_replay(&self, params: DreamReplayParams) -> Result<DreamReplayOutput, ApiError> {
        self.dream_replay_impl(params).await
    }

    async fn promote_policy(
        &self,
        params: PromotePolicyParams,
    ) -> Result<PromotePolicyOutput, ApiError> {
        self.promote_policy_impl(params).await
    }

    async fn portfolio_dispatch(
        &self,
        params: PortfolioDispatchParams,
    ) -> Result<PortfolioDispatchOutput, ApiError> {
        self.portfolio_dispatch_impl(params).await
    }

    async fn adversarial_cegis(
        &self,
        params: AdversarialCegisParams,
    ) -> Result<AdversarialCegisOutput, ApiError> {
        self.adversarial_cegis_impl(params).await
    }

    async fn extract_primitives(
        &self,
        params: ExtractPrimitivesParams,
    ) -> Result<ExtractPrimitivesOutput, ApiError> {
        self.extract_primitives_impl(params).await
    }

    async fn eqsat_optimize(
        &self,
        params: EqSatOptimizeParams,
    ) -> Result<EqSatOptimizeOutput, ApiError> {
        self.eqsat_optimize_impl(params).await
    }

    async fn export_champion(
        &self,
        params: ExportChampionParams,
    ) -> Result<ExportChampionOutput, ApiError> {
        self.export_champion_impl(params).await
    }

    async fn status(&self, params: StatusParams) -> Result<StatusOutput, ApiError> {
        self.status_impl(params).await
    }

    async fn search_archive(
        &self,
        params: SearchArchiveParams,
    ) -> Result<SearchArchiveOutput, ApiError> {
        self.search_archive_impl(params).await
    }

    async fn handoff_brief(
        &self,
        params: HandoffBriefParams,
    ) -> Result<HandoffBriefOutput, ApiError> {
        self.handoff_brief_impl(params).await
    }

    async fn list_runs(&self) -> Result<ListRunsOutput, ApiError> {
        self.list_runs_impl().await
    }

    async fn profile_task(&self, params: ProfileTaskParams) -> Result<ProfileTaskOutput, ApiError> {
        self.profile_task_impl(params).await
    }

    async fn precheck(&self, params: PrecheckParams) -> Result<PrecheckOutput, ApiError> {
        self.precheck_impl(params).await
    }

    async fn submit_observations(
        &self,
        params: SubmitObservationsParams,
    ) -> Result<SubmitObservationsOutput, ApiError> {
        self.submit_observations_impl(params).await
    }

    async fn supernet(&self, params: SupernetToolParams) -> Result<SupernetToolOutput, ApiError> {
        self.supernet_impl(params).await
    }

    async fn read_resource(&self, uri: &str) -> Result<(String, String), ApiError> {
        self.read_resource_impl(uri).await
    }

    async fn snapshot_run(
        &self,
        run_id: &str,
    ) -> Result<crate::projections::SnapshotReceiptDto, ApiError> {
        self.snapshot_run_impl(run_id).await
    }

    async fn rollback_run(
        &self,
        run_id: &str,
        snapshot_id: &str,
    ) -> Result<crate::projections::RollbackReceiptDto, ApiError> {
        self.rollback_run_impl(run_id, snapshot_id).await
    }

    async fn lineage_diff(
        &self,
        run_id: &str,
        from_id: &str,
        to_id: &str,
    ) -> Result<crate::projections::LineageDiffDto, ApiError> {
        self.lineage_diff_impl(run_id, from_id, to_id).await
    }

    async fn gate_margins(
        &self,
        run_id: &str,
    ) -> Result<crate::projections::GateMarginsDto, ApiError> {
        self.gate_margins_impl(run_id).await
    }

    async fn counterfactual_tci(
        &self,
        run_id: &str,
        candidate_id: &str,
    ) -> Result<crate::projections::CounterfactualTciDto, ApiError> {
        self.counterfactual_tci_impl(run_id, candidate_id).await
    }

    async fn replay_ledger(
        &self,
        run_id: &str,
    ) -> Result<crate::projections::LedgerReplayDto, ApiError> {
        self.replay_ledger_impl(run_id).await
    }

    async fn consolidate_dream(
        &self,
        run_id: &str,
        force: bool,
    ) -> Result<brachis_core::governor::DreamConsolidationReport, ApiError> {
        self.consolidate_dream_impl(run_id, force).await
    }

    async fn run_entrypoint_path(&self, run_id: &str) -> Option<String> {
        let run = self.get_run(run_id).await.ok()?;
        let cfg = &run.base_config;
        if let Some(ip) = cfg.initial_program.as_ref() {
            return Some(ip.to_string_lossy().into_owned());
        }
        cfg.candidate_paths
            .first()
            .map(|p| p.to_string_lossy().into_owned())
    }

    fn state_dir(&self) -> &std::path::Path {
        &self.state_dir
    }
}
