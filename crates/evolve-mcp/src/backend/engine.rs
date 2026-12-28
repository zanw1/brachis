//! [`McpBackend`] backed directly by `evolve_core::governor::EngineHandle` (SQLite WAL +
//! JSONL forensic ledger + Git worktree DAG + sandboxed evaluator + profiler + TPE tuner).

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::time::Duration;

use async_trait::async_trait;
use chrono::Utc;
use evolve_core::archive::compute_code_size_metrics;
use evolve_core::config::{EvolutionConfig, Preset, SandboxMode};
use evolve_core::eval::{
    DockerEvalConfig, DockerEvaluator, ProcessSpec, PythonBridgeEvaluator, SandboxProfile,
    decompose_python_script, mann_whitney_u, measure_null_entry_us, run_timed_process_blocking,
    welch_ttest,
};
use evolve_core::governor::{CommitResult, EngineHandle, TaskTicket};
use evolve_core::model::*;
use evolve_core::selection::{BottleneckItem, compute_amdahl_attribution};
use evolve_core::storage::sqlite::{CandidateQuery, SqliteStore};
use evolve_core::traits::EvalPipeline;
use evolve_core::tuner::TunerAlgorithm;
use serde_json::Value;
use tokio::sync::{Mutex, RwLock};
use uuid::Uuid;

use crate::backend::*;
use crate::resources::{EVALUATOR_CONTRACT_MARKDOWN, ResourceTarget, parse_resource_uri, slice_lines};
use crate::types::*;

struct TempStateGuard(PathBuf);
impl Drop for TempStateGuard {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

/// Metadata supplied when attaching an existing [`EngineHandle`] to [`EngineMcpBackend`].
#[derive(Debug, Clone)]
pub struct AttachedRunMeta {
    pub workspace_dir: PathBuf,
    pub output_dir: PathBuf,
    pub feature_dimensions: Vec<String>,
    pub num_islands: usize,
    pub name: String,
}

#[derive(Clone)]
struct ManagedRun {
    handle: EngineHandle,
    workspace_dir: PathBuf,
    output_dir: PathBuf,
    feature_dimensions: Vec<String>,
    name: String,
    sandbox_mode: SandboxMode,
    python_bin: String,
    timeout_secs: u64,
    exclusive_benchmark: bool,
    allow_unix_sockets: Vec<PathBuf>,
    sandbox_writable_dirs: Vec<PathBuf>,
    base_config: EvolutionConfig,
    uses_default_config_evaluator: bool,
    exclusive_eval_lock: Arc<Mutex<()>>,
}

/// Production and test [`McpBackend`] delegating all state, evaluation, and persistence to
/// [`EngineHandle`]. Zero dependency on `evolve-llm`.
#[derive(Clone)]
pub struct EngineMcpBackend {
    state_dir: PathBuf,
    _temp_guard: Option<Arc<TempStateGuard>>,
    runs: Arc<RwLock<BTreeMap<String, ManagedRun>>>,
    default_evaluator: Option<Arc<dyn EvalPipeline>>,
}

fn round_dp(val: f64, places: i32) -> f64 {
    if !val.is_finite() { return 0.0; }
    let factor = 10_f64.powi(places);
    (val * factor).round() / factor
}

fn median(samples: &[f64]) -> f64 {
    if samples.is_empty() { return 0.0; }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) { (sorted[mid - 1] + sorted[mid]) * 0.5 } else { sorted[mid] }
}

fn gate_reason(decision: &GateDecision) -> String {
    match decision {
        GateDecision::Accept { reason, .. }
        | GateDecision::Reject { reason, .. }
        | GateDecision::Defer { reason, .. }
        | GateDecision::Rollback { reason, .. } => reason.clone(),
    }
}

fn build_sandbox_for_run(run: &ManagedRun) -> Option<SandboxProfile> {
    if run.sandbox_mode == SandboxMode::TrustedHost {
        return None;
    }
    let mut writable = vec![run.workspace_dir.clone()];
    writable.extend(run.sandbox_writable_dirs.iter().cloned());
    Some(SandboxProfile::restricted(writable).with_unix_sockets(run.allow_unix_sockets.iter().cloned()))
}

fn build_cancellable_evaluator(
    config: &EvolutionConfig,
    cancel_flag: Option<Arc<AtomicBool>>,
) -> Option<Arc<dyn EvalPipeline>> {
    let eval_file = config.evaluator_file.as_ref()?;
    if eval_file.extension().and_then(|e| e.to_str()) != Some("py") || config.evaluator.command.is_some() {
        return None;
    }
    let mut writable_dirs = vec![config.workspace_dir.clone()];
    writable_dirs.extend(config.evaluator.sandbox_writable_dirs.iter().cloned());
    let local_sandbox = SandboxProfile::restricted(writable_dirs)
        .with_unix_sockets(config.evaluator.allow_unix_sockets.iter().cloned());
    let suffix = config
        .file_suffix
        .as_deref()
        .map(|ext| if ext.starts_with('.') { ext.to_owned() } else { format!(".{ext}") })
        .or_else(|| config.initial_program.as_ref().and_then(|p| p.extension()).and_then(|e| e.to_str()).map(|e| format!(".{e}")))
        .unwrap_or_else(|| ".py".to_owned());

    match config.evaluator.sandbox_mode {
        SandboxMode::Docker => {
            let image = config.evaluator.docker_image.clone().unwrap_or_else(|| "python:3.12-slim".to_owned());
            let mut dcfg = DockerEvalConfig::new(image, vec!["python3".into(), eval_file.to_string_lossy().into_owned()]);
            dcfg.timeout = Duration::from_secs(config.evaluator.timeout_secs);
            dcfg.max_parallel = config.evaluator.parallel_evaluations.max(1);
            if let Some(mb) = config.evaluator.memory_limit_mb { dcfg.memory_mb = mb; }
            dcfg.platform = config.evaluator.docker_platform.clone();
            dcfg.extra_mounts = config.evaluator.docker_extra_mounts.clone();
            dcfg.env_vars = config.evaluator.docker_env.clone();
            dcfg.pids_limit = config.evaluator.docker_pids_limit;
            dcfg.read_only_root = config.evaluator.docker_read_only;
            dcfg.python_bridge = true;
            dcfg.evaluator_file = Some(eval_file.clone());
            dcfg.cascade = config.evaluator.cascade_evaluation;
            dcfg.cascade_thresholds = config.evaluator.cascade_thresholds.clone();
            dcfg.feature_dimensions = config.database.feature_dimensions.clone();
            dcfg.evaluator_args = config.evaluator.evaluator_args.clone();
            dcfg.enable_artifacts = config.evaluator.enable_artifacts;
            dcfg.program_suffix = suffix;
            dcfg.cancel_flag = cancel_flag;
            if let Some(ref py) = config.evaluator.python_bin { dcfg.python_bin = py.clone(); }
            Some(Arc::new(DockerEvaluator::new(dcfg)))
        }
        SandboxMode::Local | SandboxMode::TrustedHost => {
            let is_trusted = config.evaluator.sandbox_mode == SandboxMode::TrustedHost;
            let mut bridge = PythonBridgeEvaluator::new(eval_file, Duration::from_secs(config.evaluator.timeout_secs))
                .with_cascade(config.evaluator.cascade_evaluation, config.evaluator.cascade_thresholds.clone())
                .with_feature_dimensions(config.database.feature_dimensions.clone())
                .with_parallel_evaluations(config.evaluator.parallel_evaluations)
                .with_memory_limit_mb(config.evaluator.memory_limit_mb)
                .with_evaluator_args(config.evaluator.evaluator_args.clone())
                .with_max_retries(config.evaluator.max_retries)
                .with_enable_artifacts(config.evaluator.enable_artifacts)
                .with_suffix(suffix)
                .with_sandbox_mode_label(config.evaluator.sandbox_mode.as_str())
                .with_python_isolated_flags(if is_trusted {
                    config.evaluator.python_isolated_flags.or(Some(false))
                } else {
                    config.evaluator.python_isolated_flags
                });
            if !is_trusted {
                bridge = bridge.with_sandbox(local_sandbox);
            }
            if let Some(ref py) = config.evaluator.python_bin {
                bridge = bridge.with_python_bin(py.clone());
            }
            if let Some(flag) = cancel_flag {
                bridge = bridge.with_cancel_flag(flag);
            }
            Some(Arc::new(bridge))
        }
    }
}

fn bottleneck_dtos(items: &[BottleneckItem], limit: usize) -> Vec<BottleneckSummary> {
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

fn top_eval_scalars(scores: &BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    let skip = ["code_bytes", "code_kb", "main_kb", "file_count"];
    let mut out = BTreeMap::new();
    if let Some(&cs) = scores.get("combined_score").filter(|v| v.is_finite()) {
        out.insert("combined_score".to_owned(), round_dp(cs, 4));
    }
    for (k, &v) in scores {
        if out.len() >= MAX_EVAL_SCALARS { break; }
        if k == "combined_score" || skip.contains(&k.as_str()) || !v.is_finite() { continue; }
        out.insert(k.clone(), round_dp(v, 4));
    }
    out
}

fn read_workspace_files(ws: &Path, paths: &[String]) -> Result<BTreeMap<String, String>, BackendError> {
    let mut files = BTreeMap::new();
    for rel in paths {
        let full = ws.join(rel);
        let content = fs::read_to_string(&full)
            .map_err(|e| BackendError::InvalidInput(format!("failed to read {}: {e}", full.display())))?;
        files.insert(rel.clone(), content);
    }
    Ok(files)
}

impl EngineMcpBackend {
    /// Creates an engine backend storing SQLite/ledger state under `state_dir`.
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        Self { state_dir: state_dir.into(), _temp_guard: None, runs: Arc::new(RwLock::new(BTreeMap::new())), default_evaluator: None }
    }

    /// Creates a real tempdir-backed [`EngineHandle`] backend (auto-cleaned on drop) for tests.
    pub fn in_memory() -> Self {
        let dir = std::env::temp_dir().join(format!("evolve-mcp-mem-{}", Uuid::now_v7().simple()));
        let _ = fs::create_dir_all(&dir);
        Self { state_dir: dir.clone(), _temp_guard: Some(Arc::new(TempStateGuard(dir))), runs: Arc::new(RwLock::new(BTreeMap::new())), default_evaluator: None }
    }

    /// Injects a default [`EvalPipeline`] attached to every run initialized or resumed here.
    pub fn with_evaluator(mut self, evaluator: Arc<dyn EvalPipeline>) -> Self {
        self.default_evaluator = Some(evaluator);
        self
    }

    /// Registers an already-opened [`EngineHandle`] (e.g., shared with `evolve run --with-ui`).
    pub async fn attach_handle(&self, handle: EngineHandle, meta: AttachedRunMeta) {
        let cfg = handle
            .persistence()
            .get_run(handle.run_id().clone())
            .await
            .ok()
            .flatten()
            .map(|r| r.config)
            .unwrap_or_else(|| EvolutionConfig { workspace_dir: meta.workspace_dir.clone(), state_dir: self.state_dir.clone(), ..Default::default() });
        self.attach_with_config(handle, meta, cfg, false).await;
    }

    async fn attach_with_config(
        &self,
        handle: EngineHandle,
        meta: AttachedRunMeta,
        base_config: EvolutionConfig,
        attach_default_eval: bool,
    ) {
        let uses_default_config_evaluator = if attach_default_eval && let Some(ref eval) = self.default_evaluator {
            handle.set_evaluator(Arc::clone(eval)).await;
            false
        } else {
            self.default_evaluator.is_none() && base_config.evaluator_file.is_some()
        };
        let key = handle.run_id().as_str().to_owned();
        let entry = ManagedRun {
            handle,
            workspace_dir: meta.workspace_dir,
            output_dir: meta.output_dir,
            feature_dimensions: meta.feature_dimensions,
            name: meta.name,
            sandbox_mode: base_config.evaluator.sandbox_mode,
            python_bin: base_config.evaluator.python_bin.clone().unwrap_or_else(|| "python3".to_owned()),
            timeout_secs: base_config.evaluator.timeout_secs.max(1),
            exclusive_benchmark: base_config.evaluator.exclusive_benchmark,
            allow_unix_sockets: base_config.evaluator.allow_unix_sockets.clone(),
            sandbox_writable_dirs: base_config.evaluator.sandbox_writable_dirs.clone(),
            base_config,
            uses_default_config_evaluator,
            exclusive_eval_lock: Arc::new(Mutex::new(())),
        };
        self.runs.write().await.insert(key, entry);
    }

    async fn get_run(&self, id: &str) -> Result<ManagedRun, BackendError> {
        self.runs.read().await.get(id).cloned().ok_or_else(|| BackendError::NotFound(format!("run/session {id:?} not found")))
    }

    async fn stored_count(handle: &EngineHandle, fallback: u64) -> usize {
        handle.persistence().list_candidates(handle.run_id().clone()).await.map_or(fallback as usize, |r| r.len())
    }

    fn reject_ser<T: serde::Serialize>(val: &T) -> Result<(), BackendError> {
        reject_secret_keys(&serde_json::to_value(val).map_err(|e| BackendError::InvalidInput(e.to_string()))?).map_err(BackendError::InvalidInput)
    }

    fn parse_cid(raw: &str) -> Result<CandidateId, BackendError> {
        raw.parse::<CandidateId>().map_err(|_| BackendError::InvalidInput(format!("invalid candidate UUID {raw:?}")))
    }

    fn apply_overrides(cfg: &mut EvolutionConfig, val: &Value) {
        let Some(o) = val.as_object() else { return };
        let u = |k| o.get(k).and_then(Value::as_u64);
        if let Some(n) = u("num_islands") { cfg.database.num_islands = n.max(1) as usize; }
        if let Some(n) = u("migration_interval") { cfg.database.migration_interval = n; }
        if let Some(r) = o.get("migration_rate").and_then(Value::as_f64).filter(|r| r.is_finite()) { cfg.database.migration_rate = r; }
        if let Some(n) = u("population_size") { cfg.database.population_size = n.max(1) as usize; }
        if let Some(n) = u("archive_size") { cfg.database.archive_size = n.max(1) as usize; }
        if let Some(n) = u("feature_bins") { cfg.database.feature_bins = n.max(1) as usize; }
        if let Some(s) = u("random_seed") { cfg.random_seed = s; }
        if let Some(m) = u("max_iterations") { cfg.max_iterations = m; }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_proposal(
        parent_id: Option<CandidateId>,
        island: usize,
        op: VariationOpKind,
        code: String,
        desc: String,
        candidate_files: BTreeMap<String, String>,
        entrypoint_path: Option<String>,
        paradigm: Option<String>,
        search_mode: Option<SearchMode>,
        thought: Option<String>,
        mut metadata: BTreeMap<String, Value>,
    ) -> Proposal {
        metadata.entry("changes_description".to_owned()).or_insert_with(|| Value::String(desc.clone()));
        Proposal {
            id: CandidateId::new(), parent_id, secondary_parent_ids: Vec::new(), island_id: IslandId::new(island),
            variation_op: op, proposed_code: code, diff_patch: None, rationale: Some(desc),
            thought, model: None, cost_usd: None, latency_ms: None, tpe_trial: None,
            candidate_files, entrypoint_path, paradigm, search_mode, metadata,
        }
    }

    async fn commit_pre_eval(
        handle: &EngineHandle,
        prop: Proposal,
        status: EvalStatus,
        score: Option<f64>,
        metrics: BTreeMap<String, f64>,
        artifacts: BTreeMap<String, String>,
        trace: String,
    ) -> Result<CommitResult, BackendError> {
        let pre = EvalReport {
            candidate_id: prop.id, status, tier: EvalTier::Fast, primary_score: score,
            measurements: MeasurementTensor { scalar_scores: metrics, artifacts: artifacts.clone(), ..Default::default() },
            evidence: EvalEvidence { artifacts, trace_summary: Some(trace), ..Default::default() },
            integrity: Default::default(), duration_ms: 0, evaluated_at: Utc::now(), error_message: None,
        };
        Ok(handle.evaluate_and_commit(prop, Some(pre)).await?)
    }

    fn program_meta(run_id: &str, p: &Program, dims: &[String]) -> ProgramMeta {
        let score = p.eval_report.as_ref().and_then(|r| r.primary_score).or_else(|| (!p.metrics.is_empty()).then(|| fitness_score(&p.metrics, dims)));
        let status = p.eval_report.as_ref().map_or_else(|| "pending".to_owned(), |r| format!("{:?}", r.status).to_ascii_lowercase());
        ProgramMeta {
            id: p.id.to_string(), parent_id: p.parent_id.map(|id| id.to_string()), island_id: p.island_id.index(),
            generation: p.generation, score, status,
            variation_op: p.variation_op.map(|op| format!("{op:?}").to_ascii_lowercase()),
            metrics: p.metrics.clone(), source_uri: format!("evolve://runs/{run_id}/programs/{}/source", p.id),
        }
    }

    fn extract_hotspots(program: &Program) -> Vec<HotspotSummary> {
        let Some(rep) = program.eval_report.as_ref() else { return Vec::new() };
        let hs = rep.evidence.raw_json.as_ref().and_then(|v| v.get("hotspots"))
            .and_then(|v| serde_json::from_value::<Vec<HotspotSummary>>(v.clone()).ok())
            .or_else(|| {
                let v: Value = serde_json::from_str(rep.evidence.artifacts.get("profiler_hotspots")?).ok()?;
                serde_json::from_value(v.get("hotspots")?.clone()).ok()
            });
        hs.map(|mut v| { v.truncate(MAX_HOTSPOTS); v }).unwrap_or_default()
    }

    fn render_propose_prompt(run_id: &str, ticket: &TaskTicket, parent: &Program, dims: &[String], max_insp: usize) -> String {
        let (snippet, clipped) = truncate_utf8_bytes(&parent.code, 1024);
        let mut out = format!(
            "Session: {run_id} | Iter: {} | Island: {} | Op: {:?} | Tier: {:?}\nFeature dims: {}\n\nParent `{}` (gen {}, metrics={:?}):\n```{}\n{}{}\n```\n",
            ticket.iteration, ticket.island_id.index(), ticket.selection.variation_op, ticket.recommended_tier,
            dims.join(", "), parent.id, parent.generation, parent.metrics, parent.language, snippet,
            if clipped { "\n# see source_uri for full file" } else { "" },
        );
        let insp: Vec<String> = ticket.inspirations.iter().take(max_insp).map(|p| {
            format!("- `{}` (gen {}, score={:?}) evolve://runs/{run_id}/programs/{}/source", p.id, p.generation, p.eval_report.as_ref().and_then(|r| r.primary_score), p.id)
        }).collect();
        if !insp.is_empty() { out.push_str(&format!("\nInspirations:\n{}\n", insp.join("\n"))); }
        let hs = Self::extract_hotspots(parent);
        if !hs.is_empty() {
            out.push_str("\nTop Hotspots:\n");
            for h in hs { out.push_str(&format!("- {} ({}) {:.1}%\n", h.function, h.location, h.pct_time)); }
        }
        if let Some(ref ins) = ticket.insights { out.push_str(&format!("\nInsights: {}\n", compact_excerpt(&ins.summary, 240))); }
        out.push_str("\nPropose a targeted improvement via SEARCH/REPLACE diff (`evolve_apply_diff`) and submit with `evolve_commit`.");
        truncate_utf8_bytes(&out, COMPAT_INLINE_CODE_CAP_BYTES).0
    }

    fn resolve_resume_location(&self, ckpt: &Path, explicit_name: Option<&str>) -> Result<(PathBuf, String), BackendError> {
        if let Some(explicit) = explicit_name { return Ok((ckpt.to_path_buf(), explicit.to_owned())); }
        if ckpt.join("evolve.db").is_file() {
            if ckpt.parent().and_then(Path::file_name).and_then(|s| s.to_str()) == Some("runs")
                && let Some(slug) = ckpt.file_name().and_then(|s| s.to_str())
            {
                return Ok((ckpt.parent().and_then(Path::parent).unwrap_or(&self.state_dir).to_path_buf(), slug.to_owned()));
            }
            let db = SqliteStore::open_read_only(ckpt.join("evolve.db"))?;
            let latest = db.list_runs(1)?.into_iter().next().ok_or_else(|| BackendError::NotFound(format!("no runs found in checkpoint {}", ckpt.display())))?;
            return Ok((ckpt.to_path_buf(), latest.id.as_str().to_owned()));
        }
        let slug = ckpt.file_name().and_then(|s| s.to_str()).ok_or_else(|| BackendError::InvalidInput("cannot infer run_id from checkpoint_path".to_owned()))?;
        Ok((ckpt.parent().unwrap_or(&self.state_dir).to_path_buf(), slug.to_owned()))
    }
}

#[async_trait]
impl McpBackend for EngineMcpBackend {
    async fn list_run_ids(&self) -> Vec<String> { self.runs.read().await.keys().cloned().collect() }

    async fn run_init(&self, params: RunInitParams) -> Result<RunInitOutput, BackendError> {
        Self::reject_ser(&params)?;
        let ws = PathBuf::from(&params.workspace_dir);
        let mut cfg = EvolutionConfig {
            workspace_dir: ws.clone(),
            state_dir: self.state_dir.clone(),
            run_name: params.run_name.clone(),
            language: params.language.clone(),
            ..Default::default()
        };
        if let Some(p) = params.preset { cfg.apply_preset(p.into_preset()); }
        let seed_paths: Vec<String> = if !params.candidate_paths.is_empty() {
            params.candidate_paths.iter().map(|p| sanitize_relative_path(p).map_err(BackendError::InvalidInput)).collect::<Result<_, _>>()?
        } else if let Some(ref rel) = params.initial_program_path {
            vec![sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?]
        } else {
            Vec::new()
        };
        if let Some(first) = seed_paths.first() {
            cfg.initial_program = Some(PathBuf::from(first));
        }
        if let Some(ref eval_p) = params.evaluator_path {
            let p = PathBuf::from(eval_p);
            cfg.evaluator_file = Some(if !p.is_absolute() && ws.join(&p).exists() { ws.join(p) } else { p });
        }
        if !params.feature_dimensions.is_empty() { cfg.database.feature_dimensions = params.feature_dimensions.clone(); }
        if let Some(n) = params.num_islands { cfg.database.num_islands = n.max(1); }
        if let Some(m) = params.max_iterations { cfg.max_iterations = m.max(1); }
        if let Some(ps) = params.parent_strategy { cfg.database.parent_strategy = Some(ps); }
        if !params.lexicase_cases.is_empty() { cfg.database.lexicase_cases = params.lexicase_cases; }
        cfg.prompt.max_code_length = params.max_code_length.unwrap_or(DEFAULT_MCP_MAX_CODE_LENGTH);
        cfg.evaluator.sandbox_mode = params.sandbox_mode.map(SandboxModeArg::into_core).unwrap_or(SandboxMode::Local);
        if let Some(img) = params.docker_image { cfg.evaluator.docker_image = Some(img); }
        if let Some(plat) = params.docker_platform { cfg.evaluator.docker_platform = Some(plat); }
        if !params.docker_extra_mounts.is_empty() { cfg.evaluator.docker_extra_mounts = params.docker_extra_mounts; }
        if !params.docker_env.is_empty() { cfg.evaluator.docker_env = params.docker_env; }
        if !params.allow_unix_sockets.is_empty() {
            cfg.evaluator.allow_unix_sockets = params.allow_unix_sockets.into_iter().map(PathBuf::from).collect();
        }
        if let Some(t) = params.timeout_secs { cfg.evaluator.timeout_secs = t.max(1); }
        if let Some(r) = params.max_retries { cfg.evaluator.max_retries = r; }
        cfg.evaluator.exclusive_benchmark = params.exclusive_benchmark.unwrap_or(true);
        if let Some(py) = params.python_bin { cfg.evaluator.python_bin = Some(py); }

        let (dims, preset, sandbox_mode_str) = (
            cfg.database.feature_dimensions.clone(),
            cfg.preset.to_string(),
            cfg.evaluator.sandbox_mode.as_str().to_owned(),
        );
        let has_evaluator_path = cfg.evaluator_file.is_some();
        let handle = EngineHandle::init_run(cfg.clone()).await?;
        if let Some(cadence) = params.pivot_cadence {
            handle.set_pivot_cadence(cadence).await;
        }
        // Attach evaluator FIRST before any seed auto-evaluation runs.
        if let Some(ref eval) = self.default_evaluator {
            handle.set_evaluator(Arc::clone(eval)).await;
        }
        let run_id = handle.run_id().as_str().to_owned();
        let has_custom_dims = dims.iter().any(|d| !is_builtin_feature_dim(d));
        let should_eval_seed = params.evaluate_seed.unwrap_or(has_evaluator_path && params.seed_metrics.is_none());
        let mut seed_evaluated = false;

        let seed_id = if !seed_paths.is_empty() {
            let files = read_workspace_files(&ws, &seed_paths)?;
            let ep = seed_paths[0].clone();
            let entry_code = files.get(&ep).cloned().unwrap_or_default();
            let candidate_files = if seed_paths.len() > 1 || !params.candidate_paths.is_empty() { files } else { BTreeMap::new() };
            let desc = if seed_paths.len() > 1 {
                format!("seed from {} files ({ep})", seed_paths.len())
            } else {
                format!("seed from {ep}")
            };
            let prop = Self::make_proposal(
                None, 0, VariationOpKind::Seed, entry_code, desc.clone(),
                candidate_files, Some(ep), None, None, None, BTreeMap::new(),
            );
            if should_eval_seed {
                let res = handle.evaluate_and_commit_with_tier(prop, None, Some(EvalTier::Full)).await?;
                seed_evaluated = true;
                Some(res.candidate_id.to_string())
            } else {
                let metrics = params.seed_metrics.unwrap_or_default();
                let score = (!metrics.is_empty()).then(|| fitness_score(&metrics, &dims));
                let status = if metrics.is_empty() && has_custom_dims { EvalStatus::Pending } else { EvalStatus::Passed };
                Some(Self::commit_pre_eval(&handle, prop, status, score, metrics, BTreeMap::new(), desc).await?.candidate_id.to_string())
            }
        } else {
            None
        };

        let num_islands = handle.island_count().await;
        let name = params.run_name.unwrap_or_else(|| run_id.clone());
        self.attach_with_config(
            handle,
            AttachedRunMeta {
                workspace_dir: ws,
                output_dir: self.state_dir.join("runs").join(&run_id),
                feature_dimensions: dims.clone(),
                num_islands,
                name,
            },
            cfg,
            false,
        )
        .await;
        Ok(RunInitOutput {
            summary_uri: format!("evolve://runs/{run_id}/summary"),
            run_id, preset, sandbox_mode: sandbox_mode_str, num_islands,
            feature_dimensions: dims, seed_id, seed_evaluated, workspace_modified: false,
        })
    }

    async fn next_task(&self, params: NextTaskParams) -> Result<NextTaskOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let ticket = run.handle.next_task_for_island(params.island_id.map(IslandId::new)).await?;
        let run_id = ticket.run_id.as_str().to_owned();
        let best_score = run.handle.status().await.ok().and_then(|s| s.best_score);

        let failed = run.handle.search_archive(CandidateQuery {
            include_non_accepted: true,
            order_by_recent: true,
            limit: MAX_RECENT_FAILURES,
            ..Default::default()
        }).await.unwrap_or_default();

        let mut recent_failures = Vec::with_capacity(failed.len().min(MAX_RECENT_FAILURES));
        for p in failed.into_iter().take(MAX_RECENT_FAILURES) {
            let id = p.id.to_string();
            let raw_status = p.eval_report.as_ref().map_or_else(|| "pending".to_owned(), |r| format!("{:?}", r.status).to_ascii_lowercase());
            let accepted = p.metadata.get("accepted").and_then(Value::as_bool).unwrap_or(true);
            let status = if raw_status == "passed" && !accepted { "rejected".to_owned() } else { raw_status };
            let hypothesis = p.metadata.get("changes_description").and_then(Value::as_str).filter(|s| !s.is_empty()).map(|s| compact_excerpt(s, 80));
            let ref_score = match p.parent_id {
                Some(pid) => run.handle.inspect_program(pid).await.ok().flatten().and_then(|par| par.eval_report.as_ref().and_then(|r| r.primary_score)).or(best_score),
                None => best_score,
            };
            let score_delta = p.eval_report.as_ref().and_then(|r| r.primary_score).zip(ref_score).map(|(s, r)| round_dp(s - r, 4));
            let err_msg = p.eval_report.as_ref().and_then(|r| r.error_message.as_deref()).unwrap_or_else(|| {
                if status == "rejected" { "rejected by acceptance gate" } else { "evaluation failed" }
            });
            recent_failures.push(FailureSummary {
                id: id.clone(),
                status,
                hypothesis,
                paradigm: p.paradigm.clone(),
                score_delta,
                error_excerpt: compact_excerpt(err_msg, 120),
                log_uri: format!("evolve://runs/{run_id}/programs/{id}/log"),
            });
        }

        let contrast_pair = if matches!(ticket.selection.variation_op, VariationOpKind::ReEvoShort | VariationOpKind::ReEvoLong)
            && let Some(ref better) = ticket.parent
            && let Some(&worse_id) = ticket.selection.secondary_parents.first()
        {
            let worse = run.handle.inspect_program(worse_id).await.ok().flatten();
            let b_score = better.eval_report.as_ref().and_then(|r| r.primary_score);
            let w_score = worse.as_ref().and_then(|p| p.eval_report.as_ref().and_then(|r| r.primary_score));
            Some(ContrastPairSummary {
                better_id: better.id.to_string(),
                worse_id: worse_id.to_string(),
                score_delta: b_score.zip(w_score).map(|(b, w)| round_dp(b - w, 4)),
                better_source_uri: format!("evolve://runs/{run_id}/programs/{}/source", better.id),
                worse_source_uri: format!("evolve://runs/{run_id}/programs/{worse_id}/source"),
            })
        } else {
            None
        };

        let mcts_node_id = ticket.selection.prompt_context.get("mcts_node_id").and_then(|v| {
            v.as_str().map(str::to_owned).or_else(|| v.as_u64().map(|n| n.to_string()))
        });
        let dead_ends: Vec<DeadEndSummary> = ticket
            .dead_ends
            .iter()
            .take(MAX_DEAD_ENDS)
            .map(|d| DeadEndSummary {
                paradigm: d.paradigm.clone(),
                status: d.status.as_str().to_owned(),
                reason: compact_excerpt(d.failure_reason.as_deref().unwrap_or(&d.hypothesis), 100),
            })
            .collect();
        let specialist_pairs: Vec<SpecialistPairSummary> = ticket
            .specialist_pair
            .as_ref()
            .into_iter()
            .map(|sp| SpecialistPairSummary {
                primary_id: sp.primary_id.to_string(),
                secondary_id: sp.secondary_id.to_string(),
                primary_wins: sp.primary_wins.clone(),
                secondary_wins: sp.secondary_wins.clone(),
            })
            .collect();
        let tpe_suggestion = params
            .include_tpe
            .then_some(ticket.selection.tpe_trial)
            .flatten()
            .map(|t| TpeSuggestion { trial_id: t.trial_id, params: t.params, algorithm: "tpe".to_owned() });
        let tpe_trial_id = tpe_suggestion.as_ref().map(|t| t.trial_id);

        Ok(NextTaskOutput {
            run_id: run_id.clone(),
            iteration: ticket.iteration,
            island_id: ticket.island_id.index(),
            variation_op: format!("{:?}", ticket.selection.variation_op).to_ascii_lowercase(),
            recommended_tier: format!("{:?}", ticket.recommended_tier).to_ascii_lowercase(),
            search_mode: SearchModeArg::from_core(ticket.search_mode_directive.mode),
            mode_directive: compact_excerpt(&ticket.search_mode_directive.reason, 160),
            parent: ticket.parent.as_ref().map(|p| Self::program_meta(&run_id, p, &run.feature_dimensions)),
            inspirations: ticket.inspirations.iter().take(MAX_INSPIRATIONS).map(|p| Self::program_meta(&run_id, p, &run.feature_dimensions)).collect(),
            hotspots: ticket.parent.as_ref().map(Self::extract_hotspots).unwrap_or_default(),
            bottleneck_attribution: bottleneck_dtos(&ticket.bottleneck_attribution, MAX_BOTTLENECKS),
            compile_tax_pct: ticket.compile_tax_pct.map(|v| round_dp(v, 1)),
            dead_ends,
            specialist_pairs,
            contrast_pair,
            mcts_node_id,
            evox_needs_strategy_evolution: ticket.evox_needs_strategy_evolution,
            ada_exploration_intensity: ticket.ada_exploration_intensity.is_finite().then(|| round_dp(ticket.ada_exploration_intensity, 3)),
            tpe_trial_id,
            recent_failures,
            tpe_suggestion,
            insight_excerpt: ticket.insights.as_ref().map(|i| compact_excerpt(&i.summary, 240)),
            workspace_modified: false,
        })
    }

    async fn evaluate_files(&self, params: EvaluateParams) -> Result<EvaluateOutput, BackendError> {
        self.evaluate_files_cancellable(params, None).await
    }

    async fn evaluate_files_cancellable(
        &self,
        params: EvaluateParams,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<EvaluateOutput, BackendError> {
        Self::reject_ser(&params)?;
        if params.candidate_paths.is_empty() {
            return Err(BackendError::InvalidInput("candidate_paths must contain at least one file".to_owned()));
        }
        if cancel_flag.as_ref().is_some_and(|f| f.load(AtomicOrdering::SeqCst)) {
            return Err(BackendError::Internal("evaluation cancelled before start".to_owned()));
        }
        let sanitized: Vec<String> = params
            .candidate_paths
            .iter()
            .map(|p| sanitize_relative_path(p).map_err(BackendError::InvalidInput))
            .collect::<Result<_, _>>()?;
        let run = self.get_run(&params.run_id).await?;
        let _exclusive_guard = if run.exclusive_benchmark {
            Some(run.exclusive_eval_lock.lock().await)
        } else {
            None
        };
        if cancel_flag.as_ref().is_some_and(|f| f.load(AtomicOrdering::SeqCst)) {
            return Err(BackendError::Internal("evaluation cancelled before execution".to_owned()));
        }

        let candidate_files = read_workspace_files(&run.workspace_dir, &sanitized)?;
        let entrypoint = sanitized[0].clone();
        let entry_code = candidate_files.get(&entrypoint).cloned().unwrap_or_default();
        let sha = canonical_files_sha256(&candidate_files, &entry_code);
        let prev = run.handle.status().await?;
        let explicit_parent_id = params.parent_id.as_deref().map(Self::parse_cid).transpose()?;
        let parent_id = match explicit_parent_id {
            Some(pid) => Some(pid),
            None => match prev.best_candidate_id {
                Some(bid) => Some(bid),
                None => run
                    .handle
                    .search_archive(CandidateQuery { order_by_recent: true, limit: 1, ..Default::default() })
                    .await?
                    .into_iter()
                    .next()
                    .map(|p| p.id),
            },
        };
        let parent = match parent_id { Some(pid) => run.handle.inspect_program(pid).await?, None => None };
        let (_, added_lines, removed_lines) = compute_multifile_diff(parent.as_ref(), &candidate_files, &entry_code);

        let (_code_bytes, code_kb_raw, main_kb_raw, file_count_raw) =
            compute_code_size_metrics(&entry_code, &candidate_files, Some(&entrypoint));
        let parent_main_kb = parent
            .as_ref()
            .map(|p| compute_code_size_metrics(&p.code, &p.candidate_files, p.entrypoint_path.as_deref()).2);
        let compile_tax_warning = parent_main_kb.is_some_and(|pm| main_kb_raw - pm > 2.0);

        let tier_arg = params.tier.unwrap_or(TierArg::Fast);
        let tier = tier_arg.into_eval_tier();
        let live_islands = run.handle.island_count().await;
        let island = params.island_id.unwrap_or(0).min(live_islands.saturating_sub(1));
        let search_mode_core = params.search_mode.map(SearchModeArg::into_core);

        let mut metadata = BTreeMap::from([("tier".to_owned(), Value::String(format!("{tier:?}")))]);
        if tier_arg == TierArg::Medium {
            metadata.insert("requested_tier".to_owned(), Value::String("medium".to_owned()));
        }
        if let Some(req) = params.require_structural_change {
            metadata.insert("require_structural_change".to_owned(), Value::Bool(req));
        }
        if let Some(ref mnode) = params.mcts_node_id {
            metadata.insert("mcts_node_id".to_owned(), Value::String(mnode.clone()));
        }
        if let Some(ref th) = params.thought {
            metadata.insert("thought".to_owned(), Value::String(th.clone()));
        }
        if let Some(tid) = params.tpe_trial_id {
            metadata.insert("tpe_trial_id".to_owned(), Value::from(tid));
        }

        let prop = Self::make_proposal(
            parent_id,
            island,
            VariationOpKind::Manual,
            entry_code,
            params.hypothesis.clone(),
            candidate_files,
            Some(entrypoint),
            params.paradigm.clone(),
            search_mode_core,
            params.thought.clone(),
            metadata,
        );

        let swapped_eval = if run.exclusive_benchmark
            && run.uses_default_config_evaluator
            && let Some(ref flag) = cancel_flag
            && let Some(cancellable) = build_cancellable_evaluator(&run.base_config, Some(Arc::clone(flag)))
        {
            run.handle.set_evaluator(cancellable).await;
            true
        } else {
            false
        };

        let eval_res = run.handle.evaluate_and_commit_with_tier(prop, None, Some(tier)).await;

        if swapped_eval
            && let Some(clean) = build_cancellable_evaluator(&run.base_config, None)
        {
            run.handle.set_evaluator(clean).await;
        }
        let res = eval_res?;

        if let Some(ref th) = params.thought {
            let _ = run.handle.update_mcts_thought(res.candidate_id, th).await;
        }

        let (cid, score) = (res.candidate_id.to_string(), res.report.primary_score);
        let accepted = matches!(res.decision, GateDecision::Accept { .. });
        let is_new_best = matches!(res.decision, GateDecision::Accept { is_new_best: true, .. });
        let improved = match (score, prev.best_score) {
            (Some(s), Some(b)) => s > b,
            (Some(_), None) => accepted,
            _ => false,
        };

        if params.paradigm.is_some() || search_mode_core == Some(SearchMode::ArchitecturalPivot) {
            let p_status = if accepted && improved { ParadigmStatus::Won } else { ParadigmStatus::Refuted };
            let failure_reason = (p_status == ParadigmStatus::Refuted).then(|| {
                res.report
                    .error_message
                    .as_deref()
                    .map(|e| compact_excerpt(e, 200))
                    .unwrap_or_else(|| compact_excerpt(&gate_reason(&res.decision), 200))
            });
            let _ = run
                .handle
                .record_paradigm_attempt(ParadigmAttempt {
                    id: format!("par_{}", Uuid::now_v7().simple()),
                    run_id: params.run_id.clone(),
                    paradigm: params.paradigm.unwrap_or_else(|| "architectural_pivot".to_owned()),
                    search_mode: search_mode_core,
                    hypothesis: params.hypothesis,
                    candidate_id: Some(cid.clone()),
                    status: p_status,
                    baseline_score: prev.best_score,
                    achieved_score: score,
                    bottleneck_delta: None,
                    failure_reason,
                    evidence_summary: Some(format!("status={:?} accepted={accepted}", res.report.status)),
                    created_at: Utc::now(),
                })
                .await;
        }

        let (bottlenecks, compile_tax_pct) = compute_amdahl_attribution(
            &res.report.measurements.phase_breakdown_ms,
            res.report.measurements.compile_tax_ms,
        );

        Ok(EvaluateOutput {
            diff_uri: format!("evolve://runs/{}/programs/{cid}/diff", params.run_id),
            profile_uri: format!("evolve://runs/{}/programs/{cid}/profile", params.run_id),
            log_uri: format!("evolve://runs/{}/programs/{cid}/log", params.run_id),
            artifacts_uri: format!("evolve://runs/{}/programs/{cid}/artifacts", params.run_id),
            run_id: params.run_id,
            candidate_id: cid,
            status: format!("{:?}", res.report.status).to_ascii_lowercase(),
            accepted,
            is_new_best,
            score,
            delta_vs_parent: score.zip(parent.as_ref().and_then(|p| p.eval_report.as_ref()).and_then(|r| r.primary_score)).map(|(s, p)| s - p),
            delta_vs_best: score.zip(prev.best_score).map(|(s, b)| s - b),
            metrics: top_eval_scalars(&res.report.measurements.scalar_scores),
            top_bottlenecks: bottleneck_dtos(&bottlenecks, MAX_BOTTLENECKS),
            compile_tax_pct: compile_tax_pct.map(|v| round_dp(v, 1)),
            compile_tax_warning,
            file_count: file_count_raw as usize,
            code_kb: round_dp(code_kb_raw, 2),
            main_kb: round_dp(main_kb_raw, 2),
            sha256: sha,
            added_lines,
            removed_lines,
            error_excerpt: res.report.error_message.as_deref().map(|e| compact_excerpt(e, MAX_ERROR_EXCERPT_CHARS)),
        })
    }

    async fn record_insight(&self, params: RecordInsightParams) -> Result<RecordInsightOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let has_insight = params.summary.as_deref().is_some_and(|s| !s.trim().is_empty())
            || !params.recommendations.is_empty()
            || !params.avoid_patterns.is_empty()
            || !params.promising_patterns.is_empty()
            || !params.short_term_notes.is_empty()
            || !params.long_term_notes.is_empty();
        let paradigm_name = params.paradigm.as_deref().map(str::trim).filter(|s| !s.is_empty());
        if !has_insight && paradigm_name.is_none() {
            return Err(BackendError::InvalidInput(
                "evolve_record_insight requires insight fields (summary/patterns/notes) or paradigm".to_owned(),
            ));
        }

        if has_insight {
            let iter = run.handle.status().await?.iteration;
            let summary = params
                .summary
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "updated meta-scratchpad".to_owned());
            run.handle
                .record_insight(InsightSnapshot {
                    iteration: iter,
                    summary,
                    recommendations: params.recommendations,
                    avoid_patterns: params.avoid_patterns,
                    promising_patterns: params.promising_patterns,
                    short_term_notes: params.short_term_notes,
                    long_term_notes: params.long_term_notes,
                    updated_at: Utc::now(),
                })
                .await?;
        }

        let (paradigm_attempt_id, paradigm_status) = if let Some(pname) = paradigm_name {
            let status_arg = params.status.unwrap_or(ParadigmStatusArg::Proposed);
            let id = format!("par_{}", Uuid::now_v7().simple());
            let hypothesis = params
                .hypothesis
                .or(params.summary)
                .unwrap_or_else(|| pname.to_owned());
            run.handle
                .record_paradigm_attempt(ParadigmAttempt {
                    id: id.clone(),
                    run_id: params.run_id.clone(),
                    paradigm: pname.to_owned(),
                    search_mode: params.search_mode.map(SearchModeArg::into_core),
                    hypothesis,
                    candidate_id: params.candidate_id,
                    status: status_arg.into_core(),
                    baseline_score: params.baseline_score,
                    achieved_score: params.achieved_score,
                    bottleneck_delta: params.bottleneck_delta,
                    failure_reason: params.failure_reason,
                    evidence_summary: params.evidence_summary,
                    created_at: Utc::now(),
                })
                .await?;
            (Some(id), Some(status_arg))
        } else {
            (None, None)
        };

        let dead_end_count = run.handle.list_dead_ends(20).await.map_or(0, |v| v.len());
        Ok(RecordInsightOutput {
            summary_uri: format!("evolve://runs/{}/summary", params.run_id),
            run_id: params.run_id,
            insight_recorded: has_insight,
            paradigm_attempt_id,
            paradigm_status,
            dead_end_count,
        })
    }

    async fn probe(&self, params: ProbeParams) -> Result<ProbeOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        match params.mode {
            ProbeModeArg::RecordOnly => {
                let pname = params
                    .paradigm
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| BackendError::InvalidInput("mode=record_only requires non-empty paradigm".to_owned()))?;
                let id = format!("par_{}", Uuid::now_v7().simple());
                let hypothesis = params
                    .hypothesis
                    .or_else(|| params.evidence_summary.clone())
                    .unwrap_or_else(|| pname.to_owned());
                run.handle
                    .record_paradigm_attempt(ParadigmAttempt {
                        id: id.clone(),
                        run_id: params.run_id.clone(),
                        paradigm: pname.to_owned(),
                        search_mode: None,
                        hypothesis,
                        candidate_id: None,
                        status: params.status.map(ParadigmStatusArg::into_core).unwrap_or(ParadigmStatus::Proposed),
                        baseline_score: params.baseline_score,
                        achieved_score: params.achieved_score,
                        bottleneck_delta: None,
                        failure_reason: params.failure_reason,
                        evidence_summary: params.evidence_summary,
                        created_at: Utc::now(),
                    })
                    .await?;
                Ok(ProbeOutput {
                    run_id: params.run_id,
                    mode: ProbeModeArg::RecordOnly,
                    archive_modified: false,
                    decompose: None,
                    breakdown_persisted: None,
                    ab_bench: None,
                    paradigm_attempt_id: Some(id),
                    notes: Vec::new(),
                })
            }
            ProbeModeArg::Decompose => {
                let raw_target = params
                    .target_path
                    .as_deref()
                    .ok_or_else(|| BackendError::InvalidInput("mode=decompose requires target_path".to_owned()))?;
                let rel = sanitize_relative_path(raw_target).map_err(BackendError::InvalidInput)?;
                let target_abs = run.workspace_dir.join(&rel);
                if !target_abs.is_file() {
                    return Err(BackendError::InvalidInput(format!("target_path not found: {}", target_abs.display())));
                }
                let _guard = if run.exclusive_benchmark {
                    Some(run.exclusive_eval_lock.lock().await)
                } else {
                    None
                };
                let sandbox = build_sandbox_for_run(&run);
                let isolated = sandbox.is_some() && run.python_bin == "python3";
                let py_bin = run.python_bin.clone();
                let ws = run.workspace_dir.clone();
                let timeout = Duration::from_secs(params.timeout_secs.unwrap_or(run.timeout_secs).max(1));
                let repeats = params.repeats.unwrap_or(3).clamp(1, 20);
                let rep = tokio::task::spawn_blocking(move || {
                    decompose_python_script(&py_bin, &target_abs, Some(&ws), timeout, repeats, sandbox.as_ref(), isolated)
                })
                .await
                .map_err(|e| BackendError::Internal(format!("decompose join error: {e}")))??;
                let persisted = if params.persist_breakdown.unwrap_or(false) {
                    let breakdown = BTreeMap::from([
                        ("null_entry_ms".to_owned(), rep.null_entry_ms),
                        ("imports_only_ms".to_owned(), rep.imports_only_ms),
                        ("compile_load_ms".to_owned(), rep.compile_load_ms),
                        ("full_solve_ms".to_owned(), rep.full_solve_ms),
                    ]);
                    run.handle.record_phase_breakdown(breakdown, Some(rep.compile_load_ms)).await?;
                    true
                } else {
                    false
                };
                Ok(ProbeOutput {
                    run_id: params.run_id,
                    mode: ProbeModeArg::Decompose,
                    archive_modified: false,
                    decompose: Some(DecomposeReportDto {
                        null_entry_ms: round_dp(rep.null_entry_ms, 3),
                        imports_only_ms: round_dp(rep.imports_only_ms, 3),
                        compile_load_ms: round_dp(rep.compile_load_ms, 3),
                        full_solve_ms: round_dp(rep.full_solve_ms, 3),
                        compile_tax_pct: round_dp(rep.compile_tax_pct, 1),
                        notes: rep.notes,
                    }),
                    breakdown_persisted: Some(persisted),
                    ab_bench: None,
                    paradigm_attempt_id: None,
                    notes: Vec::new(),
                })
            }
            ProbeModeArg::AbBench => {
                let raw_t = params
                    .target_path
                    .as_deref()
                    .ok_or_else(|| BackendError::InvalidInput("mode=ab_bench requires target_path".to_owned()))?;
                let raw_c = params
                    .compare_path
                    .as_deref()
                    .ok_or_else(|| BackendError::InvalidInput("mode=ab_bench requires compare_path".to_owned()))?;
                let target_abs = run.workspace_dir.join(sanitize_relative_path(raw_t).map_err(BackendError::InvalidInput)?);
                let compare_abs = run.workspace_dir.join(sanitize_relative_path(raw_c).map_err(BackendError::InvalidInput)?);
                if !target_abs.is_file() {
                    return Err(BackendError::InvalidInput(format!("target_path not found: {}", target_abs.display())));
                }
                if !compare_abs.is_file() {
                    return Err(BackendError::InvalidInput(format!("compare_path not found: {}", compare_abs.display())));
                }
                let input_abs = match params.input_path.as_deref() {
                    Some(raw_i) => {
                        let p = run.workspace_dir.join(sanitize_relative_path(raw_i).map_err(BackendError::InvalidInput)?);
                        if !p.is_file() {
                            return Err(BackendError::InvalidInput(format!("input_path not found: {}", p.display())));
                        }
                        Some(p)
                    }
                    None => None,
                };
                let _guard = if run.exclusive_benchmark {
                    Some(run.exclusive_eval_lock.lock().await)
                } else {
                    None
                };
                let sandbox = build_sandbox_for_run(&run);
                let isolated = sandbox.is_some() && run.python_bin == "python3";
                let py_bin = run.python_bin.clone();
                let ws = run.workspace_dir.clone();
                let timeout = Duration::from_secs(params.timeout_secs.unwrap_or(run.timeout_secs).max(1));
                let warmup = params.warmup.unwrap_or(1).min(10);
                let repeats = params.repeats.unwrap_or(5).clamp(2, 50);
                let null_repeats = params.null_repeats.unwrap_or(3).min(20);
                let alpha = params.alpha.unwrap_or(0.05).clamp(1e-6, 0.5);

                let (stats, notes) = tokio::task::spawn_blocking(move || -> Result<(AbBenchStats, Vec<String>), BackendError> {
                    let prefix = |tail: Vec<String>| -> Vec<String> {
                        let mut a = if isolated { vec!["-P".into(), "-s".into()] } else { Vec::new() };
                        a.extend(tail);
                        a
                    };
                    let mk_spec = |args: Vec<String>| {
                        let mut s = ProcessSpec::new(&py_bin, prefix(args));
                        s.cwd = Some(ws.clone());
                        s.timeout = timeout;
                        s.sandbox = sandbox.clone();
                        s
                    };
                    let null_us = if null_repeats > 0 {
                        measure_null_entry_us(&mk_spec(vec!["-c".into(), "pass".into()]), null_repeats)?
                    } else {
                        0
                    };
                    let run_script = |script: &Path| {
                        let mut args = vec![script.to_string_lossy().into_owned()];
                        if let Some(ref inp) = input_abs {
                            args.push(inp.to_string_lossy().into_owned());
                        }
                        run_timed_process_blocking(&mk_spec(args))
                    };
                    let mut notes = Vec::new();
                    for _ in 0..warmup {
                        let wt = run_script(&target_abs)?;
                        let wc = run_script(&compare_abs)?;
                        if !wt.succeeded() { notes.push(format!("target warmup exited {:?}", wt.exit_code)); }
                        if !wc.succeeded() { notes.push(format!("compare warmup exited {:?}", wc.exit_code)); }
                    }
                    let mut target_ms = Vec::with_capacity(repeats);
                    let mut compare_ms = Vec::with_capacity(repeats);
                    let mut raw_target_ms = Vec::with_capacity(repeats);
                    let mut raw_compare_ms = Vec::with_capacity(repeats);
                    for r in 0..repeats {
                        let (t_out, c_out) = if r % 2 == 0 {
                            (run_script(&target_abs)?, run_script(&compare_abs)?)
                        } else {
                            let c = run_script(&compare_abs)?;
                            let t = run_script(&target_abs)?;
                            (t, c)
                        };
                        if !t_out.succeeded() { notes.push(format!("target run {r} exited {:?}", t_out.exit_code)); }
                        if !c_out.succeeded() { notes.push(format!("compare run {r} exited {:?}", c_out.exit_code)); }
                        target_ms.push(round_dp(t_out.net_cpu_us(null_us) as f64 / 1000.0, 3));
                        compare_ms.push(round_dp(c_out.net_cpu_us(null_us) as f64 / 1000.0, 3));
                        raw_target_ms.push(t_out.total_cpu_us as f64 / 1000.0);
                        raw_compare_ms.push(c_out.total_cpu_us as f64 / 1000.0);
                    }
                    let net_t_mean = target_ms.iter().sum::<f64>() / repeats as f64;
                    let net_c_mean = compare_ms.iter().sum::<f64>() / repeats as f64;
                    let raw_t_mean = raw_target_ms.iter().sum::<f64>() / repeats as f64;
                    let raw_c_mean = raw_compare_ms.iter().sum::<f64>() / repeats as f64;
                    let speedup = if net_t_mean > 0.05 && net_c_mean > 0.0 {
                        net_c_mean / net_t_mean
                    } else if raw_t_mean > 0.0 && raw_c_mean > 0.0 {
                        notes.push("net CPU time saturated near null_entry baseline; speedup falls back to raw CPU ratio".to_owned());
                        raw_c_mean / raw_t_mean
                    } else {
                        1.0
                    };
                    let welch = welch_ttest(&target_ms, &compare_ms, alpha, false, false);
                    let mw = mann_whitney_u(&target_ms, &compare_ms, alpha, false, false);
                    let significant = match (&welch, &mw) {
                        (Some(w), Some(m)) if repeats * 2 >= 8 => w.significant && m.significant,
                        (Some(w), _) => w.significant,
                        _ => false,
                    };
                    Ok((
                        AbBenchStats {
                            target_mean_ms: round_dp(net_t_mean, 3),
                            compare_mean_ms: round_dp(net_c_mean, 3),
                            target_median_ms: round_dp(median(&target_ms), 3),
                            compare_median_ms: round_dp(median(&compare_ms), 3),
                            speedup: round_dp(speedup, 4),
                            p_value: welch.map(|w| round_dp(w.p_value, 6)),
                            mann_whitney_p_value: mw.map(|m| round_dp(m.p_value, 6)),
                            significant,
                            null_entry_ms: round_dp(null_us as f64 / 1000.0, 3),
                            repeats,
                            target_samples_ms: target_ms,
                            compare_samples_ms: compare_ms,
                        },
                        notes,
                    ))
                })
                .await
                .map_err(|e| BackendError::Internal(format!("ab_bench join error: {e}")))??;

                Ok(ProbeOutput {
                    run_id: params.run_id,
                    mode: ProbeModeArg::AbBench,
                    archive_modified: false,
                    decompose: None,
                    breakdown_persisted: None,
                    ab_bench: Some(stats),
                    paradigm_attempt_id: None,
                    notes,
                })
            }
        }
    }

    async fn tpe_suggest(&self, params: TpeSuggestParams) -> Result<TpeSuggestOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let src = params.source_path.as_deref().map(|rel| {
            let safe = sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?;
            fs::read_to_string(run.workspace_dir.join(safe)).map_err(|e| BackendError::InvalidInput(format!("failed to read source_path: {e}")))
        }).transpose()?;
        let space = params.params.map(|items| TpeSpace {
            params: items.into_iter().map(|p| match p.kind.as_str() {
                "int" => TpeParamSpec::Int { name: p.name, low: p.low.unwrap_or(0.0) as i64, high: p.high.unwrap_or(10.0) as i64, step: None },
                "categorical" => TpeParamSpec::Categorical { name: p.name, choices: p.choices },
                _ => TpeParamSpec::Float { name: p.name, low: p.low.unwrap_or(0.0), high: p.high.unwrap_or(1.0), log_scale: p.log_scale },
            }).collect(),
        });
        let algo = match params.algorithm.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("sobol") => TunerAlgorithm::Sobol, Some("cmaes" | "cma_es") => TunerAlgorithm::CmaEs, Some("nsga2") => TunerAlgorithm::Nsga2, _ => TunerAlgorithm::MultivariateTpe,
        };
        let (trial, _) = run.handle.tpe_suggest(src.as_deref(), space, algo).await?;
        Ok(TpeSuggestOutput {
            run_id: params.run_id,
            trial_id: trial.trial_id,
            algorithm: format!("{algo:?}").to_ascii_lowercase(),
            params: trial.params,
            note: "apply values natively and pass tpe_trial_id to evolve_evaluate to close the loop".to_owned(),
        })
    }

    async fn status(&self, params: StatusParams) -> Result<StatusOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let p = run.handle.status().await?;
        let run_id = p.run_id.as_str().to_owned();
        let best = match p.best_candidate_id {
            Some(bid) => run.handle.inspect_program(bid).await?.map(|prog| Self::program_meta(&run_id, &prog, &run.feature_dimensions)),
            None => None,
        };
        let num_programs = Self::stored_count(&run.handle, p.total_evaluations).await;
        Ok(StatusOutput {
            session_id: run_id.clone(), summary_uri: format!("evolve://runs/{run_id}/summary"), run_id, name: run.name,
            iteration: p.iteration, num_programs, current_island: 0,
            island_generations: p.islands.iter().map(|i| i.generation).collect(), island_sizes: p.islands.iter().map(|i| i.size).collect(),
            feature_dimensions: run.feature_dimensions, accepted_count: p.accepted_count, rejected_count: p.rejected_count,
            stagnation_steps: p.stagnation_steps, best_score: p.best_score, best,
        })
    }

    async fn search_archive(&self, params: SearchArchiveParams) -> Result<SearchArchiveOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let limit = params.limit.clamp(1, 20);
        let status = params.status.as_deref().map(|raw| match raw.to_ascii_lowercase().as_str() {
            "pending" => Ok(EvalStatus::Pending), "passed" => Ok(EvalStatus::Passed), "failed" => Ok(EvalStatus::Failed),
            "timed_out" | "timedout" => Ok(EvalStatus::TimedOut), "rejected" => Ok(EvalStatus::Rejected), "skipped" => Ok(EvalStatus::Skipped), "error" => Ok(EvalStatus::Error),
            other => Err(BackendError::InvalidInput(format!("unknown status filter {other:?}"))),
        }).transpose()?;
        let rows = run.handle.search_archive(CandidateQuery {
            island_id: params.island_id.map(IslandId::new), status, min_score: params.min_score, variation_op: None,
            text_contains: params.text_contains, limit: limit + 1, offset: params.offset, ..Default::default()
        }).await?;
        let has_more = rows.len() > limit;
        let items: Vec<ProgramMeta> = rows.into_iter().take(limit).map(|p| Self::program_meta(&params.run_id, &p, &run.feature_dimensions)).collect();
        Ok(SearchArchiveOutput { total: params.offset + items.len() + usize::from(has_more), next_offset: has_more.then_some(params.offset + items.len()), run_id: params.run_id, offset: params.offset, limit, items })
    }

    async fn handoff_brief(&self, params: HandoffBriefParams) -> Result<HandoffBriefOutput, BackendError> {
        let raw = self.get_run(&params.run_id).await?.handle.handoff_brief().await?;
        let (brief, _) = truncate_utf8_bytes(&raw, MAX_HANDOFF_BRIEF_BYTES);
        Ok(HandoffBriefOutput { byte_len: brief.len(), summary_uri: format!("evolve://runs/{}/summary", params.run_id), run_id: params.run_id, brief })
    }

    async fn compat_init(&self, params: CompatInitParams) -> Result<CompatInitOutput, BackendError> {
        if let Some(ref c) = params.config { reject_secret_keys(c).map_err(BackendError::InvalidInput)?; }
        if let Some(ref sm) = params.seed_metrics { Self::reject_ser(sm)?; }
        if params.feature_dimensions.is_empty() { return Err(BackendError::InvalidInput("feature_dimensions must not be empty".to_owned())); }
        let init_path = PathBuf::from(&params.initial_program_path);
        let ws_dir = init_path.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
        let mut cfg = match params.config_yaml_path.as_deref() { Some(y) => EvolutionConfig::from_openevolve_yaml_file(y)?, None => EvolutionConfig::default() };
        if let Some(ref v) = params.config { Self::apply_overrides(&mut cfg, v); }
        cfg.preset = Preset::OpenEvolve;
        cfg.workspace_dir = ws_dir.clone();
        cfg.state_dir = params.output_dir.as_ref().map(PathBuf::from).unwrap_or_else(|| self.state_dir.clone());
        cfg.run_name = params.session_name.clone();
        cfg.initial_program = Some(init_path.clone());
        cfg.language = Some(params.language.clone());
        cfg.database.feature_dimensions = params.feature_dimensions.clone();

        let seed_code = fs::read_to_string(&init_path).map_err(|e| BackendError::InvalidInput(format!("failed to read initial program {}: {e}", init_path.display())))?;
        let output_dir = cfg.state_dir.clone();
        let handle = EngineHandle::init_run(cfg.clone()).await?;
        let session_id = handle.run_id().as_str().to_owned();
        let name = params.session_name.unwrap_or_else(|| session_id.clone());
        let metrics = params.seed_metrics.unwrap_or_default();
        let score = (!metrics.is_empty()).then(|| fitness_score(&metrics, &params.feature_dimensions));
        let prop = Self::make_proposal(
            None, 0, VariationOpKind::Seed, seed_code, "initial program".to_owned(),
            BTreeMap::new(), None, None, None, None, BTreeMap::new(),
        );
        Self::commit_pre_eval(&handle, prop, EvalStatus::Passed, score, metrics, BTreeMap::new(), "initial program".to_owned()).await?;
        let num_islands = handle.island_count().await;
        self.attach_with_config(
            handle,
            AttachedRunMeta { workspace_dir: ws_dir, output_dir: output_dir.clone(), feature_dimensions: params.feature_dimensions.clone(), num_islands, name: name.clone() },
            cfg,
            true,
        ).await;
        Ok(CompatInitOutput { session_id, name, iteration: 0, num_islands, feature_dimensions: params.feature_dimensions, output_dir: output_dir.display().to_string() })
    }

    async fn compat_propose(&self, params: CompatProposeParams) -> Result<CompatProposeOutput, BackendError> {
        let run = self.get_run(&params.session_id).await?;
        let ticket = run.handle.next_task_for_island(params.island_idx.map(IslandId::new)).await?;
        let parent = ticket.parent.as_ref().ok_or_else(|| BackendError::InvalidInput("session has no parent program yet".to_owned()))?;
        let island_idx = ticket.island_id.index();
        let island_gen = run.handle.status().await.ok().and_then(|st| st.islands.iter().find(|i| i.island_id.index() == island_idx).map(|i| i.generation)).unwrap_or(0);
        let top_programs: Vec<ProgramMeta> = run.handle.search_archive(CandidateQuery { limit: params.num_top_programs, ..Default::default() }).await?.iter().map(|p| Self::program_meta(&params.session_id, p, &run.feature_dimensions)).collect();
        let rendered_prompt = params.include_rendered_prompt.then(|| Self::render_propose_prompt(&params.session_id, &ticket, parent, &run.feature_dimensions, params.num_inspirations));
        Ok(CompatProposeOutput {
            session_id: params.session_id.clone(), iteration: ticket.iteration, island_idx, current_island_generation: island_gen,
            parent: compat_program_view(&params.session_id, parent),
            inspirations: ticket.inspirations.iter().take(params.num_inspirations).map(|p| compat_program_view(&params.session_id, p)).collect(),
            current_best: top_programs.first().cloned(), top_programs, feature_dimensions: run.feature_dimensions, rendered_prompt,
        })
    }

    async fn compat_commit(&self, params: CompatCommitParams) -> Result<CompatCommitOutput, BackendError> {
        Self::reject_ser(&params.metrics)?;
        if let Some(ref arts) = params.artifacts { Self::reject_ser(arts)?; }
        let run = self.get_run(&params.session_id).await?;
        let parent_id = Self::parse_cid(&params.parent_id)?;
        let parent = run.handle.inspect_program(parent_id).await?.ok_or_else(|| BackendError::NotFound(format!("Parent program {:?} not found", params.parent_id)))?;
        let metrics = validate_numeric_metrics(&params.metrics, &run.feature_dimensions)?;
        let artifacts = params.artifacts.unwrap_or_default();
        if !artifacts.is_empty() {
            let len = serde_json::to_string(&artifacts).map_err(|e| BackendError::InvalidInput(format!("invalid artifacts JSON: {e}")))?.len();
            if len > ARTIFACT_SIZE_CAP_BYTES { return Err(BackendError::InvalidInput(format!("Artifacts payload is {len} bytes, exceeding {ARTIFACT_SIZE_CAP_BYTES}-byte cap"))); }
        }
        let live_islands = run.handle.island_count().await;
        let target_island = params.target_island.unwrap_or(parent.island_id.index()).min(live_islands.saturating_sub(1));
        let prop = Self::make_proposal(
            Some(parent_id), target_island, VariationOpKind::Diff, params.child_code,
            params.change_description.clone(), BTreeMap::new(), None, None, None, None, BTreeMap::new(),
        );
        let res = Self::commit_pre_eval(&run.handle, prop, EvalStatus::Passed, Some(fitness_score(&metrics, &run.feature_dimensions)), metrics, artifacts, params.change_description).await?;
        let cid = res.candidate_id.to_string();
        Ok(CompatCommitOutput {
            source_uri: format!("evolve://runs/{}/programs/{cid}/source", params.session_id), child_id: cid,
            stored: res.admit.as_ref().is_some_and(|a| a.accepted), is_new_best: res.admit.as_ref().is_some_and(|a| a.is_global_best),
            iteration: res.progress.iteration, generation: parent.generation + 1, island_idx: Some(target_island),
            migrated: !res.migrations.is_empty(), num_programs: Self::stored_count(&run.handle, res.progress.total_evaluations).await,
        })
    }

    async fn compat_apply_diff(&self, params: CompatApplyDiffParams) -> Result<CompatApplyDiffOutput, BackendError> {
        let handle = self.get_run(&params.session_id).await?.handle;
        let parent = handle.inspect_program(Self::parse_cid(&params.parent_id)?).await?.ok_or_else(|| BackendError::NotFound(format!("Parent program {:?} not found", params.parent_id)))?;
        let (raw, num_blocks_parsed, num_blocks_applied) = apply_search_replace_diff(&parent.code, &params.diff_text)?;
        let (child_code, truncated) = truncate_utf8_bytes(&raw, COMPAT_INLINE_CODE_CAP_BYTES);
        Ok(CompatApplyDiffOutput { child_code, truncated, num_blocks_parsed, num_blocks_applied, parent_source_uri: format!("evolve://runs/{}/programs/{}/source", params.session_id, parent.id) })
    }

    async fn compat_migrate(&self, params: CompatMigrateParams) -> Result<CompatMigrateOutput, BackendError> {
        let handle = self.get_run(&params.session_id).await?.handle;
        let before = handle.status().await?;
        let moves = handle.migrate(Some(0)).await?;
        let after = handle.status().await?;
        Ok(CompatMigrateOutput { migrated: !moves.is_empty(), island_sizes_before: before.islands.iter().map(|i| i.size).collect(), island_sizes_after: after.islands.iter().map(|i| i.size).collect(), island_generations: after.islands.iter().map(|i| i.generation).collect() })
    }

    async fn compat_checkpoint(&self, params: CompatCheckpointParams) -> Result<CompatCheckpointOutput, BackendError> {
        let run = self.get_run(&params.session_id).await?;
        run.handle.checkpoint().await?;
        let st = run.handle.status().await?;
        Ok(CompatCheckpointOutput { checkpoint_path: run.output_dir.display().to_string(), iteration: st.iteration, num_programs: Self::stored_count(&run.handle, st.total_evaluations).await })
    }

    async fn compat_resume(&self, params: CompatResumeParams) -> Result<CompatResumeOutput, BackendError> {
        let ckpt = PathBuf::from(&params.checkpoint_path);
        let (state_dir, slug) = self.resolve_resume_location(&ckpt, params.session_name.as_deref())?;
        let handle = EngineHandle::open_run(&state_dir, RunId::from_slug(slug.clone())).await?;
        let rec = handle.persistence().get_run(handle.run_id().clone()).await?;
        let dims = rec.as_ref().map(|r| r.config.database.feature_dimensions.clone()).filter(|d| !d.is_empty()).unwrap_or_else(|| vec!["complexity".to_owned(), "diversity".to_owned()]);
        let ws = rec.as_ref().map(|r| PathBuf::from(&r.workspace_dir)).unwrap_or_else(|| ckpt.clone());
        let cfg = rec.map(|r| r.config).unwrap_or_else(|| EvolutionConfig { workspace_dir: ws.clone(), state_dir: state_dir.clone(), ..Default::default() });
        let name = params.session_name.or_else(|| cfg.run_name.clone()).unwrap_or(slug);
        let st = handle.status().await?;
        let session_id = handle.run_id().as_str().to_owned();
        let num_islands = handle.island_count().await;
        let num_programs = Self::stored_count(&handle, st.total_evaluations).await;
        self.attach_with_config(
            handle,
            AttachedRunMeta { workspace_dir: ws, output_dir: ckpt.clone(), feature_dimensions: dims.clone(), num_islands, name: name.clone() },
            cfg,
            true,
        ).await;
        Ok(CompatResumeOutput { session_id, name, iteration: st.iteration, num_programs, num_islands, feature_dimensions: dims, output_dir: ckpt.display().to_string() })
    }

    async fn compat_best(&self, params: CompatBestParams) -> Result<CompatBestOutput, BackendError> {
        let run = self.get_run(&params.session_id).await?;
        let best = if let Some(ref metric) = params.metric {
            run.handle.persistence().list_candidates(run.handle.run_id().clone()).await?.into_iter()
                .filter(|p| p.eval_report.as_ref().is_none_or(|r| r.status != EvalStatus::Failed))
                .filter_map(|p| p.metrics.get(metric).copied().filter(|x| x.is_finite()).map(|v| (v, p)))
                .max_by(|(a, _), (b, _)| a.partial_cmp(b).unwrap_or(Ordering::Equal)).map(|(_, p)| p)
        } else {
            match run.handle.status().await?.best_candidate_id {
                Some(bid) => run.handle.inspect_program(bid).await?,
                None => run.handle.persistence().list_candidates(run.handle.run_id().clone()).await?.into_iter()
                    .filter(|p| !p.metrics.is_empty())
                    .max_by(|a, b| fitness_score(&a.metrics, &run.feature_dimensions).partial_cmp(&fitness_score(&b.metrics, &run.feature_dimensions)).unwrap_or(Ordering::Equal)),
            }
        };
        let Some(b) = best else {
            return Ok(CompatBestOutput { found: false, id: None, code: None, code_truncated: false, metrics: None, generation: None, parent_id: None, iteration_found: None, changes_description: None, source_uri: None });
        };
        let (code, code_truncated) = truncate_utf8_bytes(&b.code, COMPAT_INLINE_CODE_CAP_BYTES);
        Ok(CompatBestOutput {
            found: true, id: Some(b.id.to_string()), code: Some(code), code_truncated, metrics: Some(b.metrics.clone()),
            generation: Some(b.generation), parent_id: b.parent_id.map(|id| id.to_string()), iteration_found: Some(b.iteration_found),
            changes_description: Some(changes_description_of(&b).to_owned()), source_uri: Some(format!("evolve://runs/{}/programs/{}/source", params.session_id, b.id)),
        })
    }

    async fn compat_inspect_program(&self, params: CompatInspectProgramParams) -> Result<CompatInspectProgramOutput, BackendError> {
        let handle = self.get_run(&params.session_id).await?.handle;
        let p = handle.inspect_program(Self::parse_cid(&params.program_id)?).await?.ok_or_else(|| BackendError::NotFound(format!("Program {:?} not found", params.program_id)))?;
        let program = compat_program_view(&params.session_id, &p);
        let artifacts = p.eval_report.map(|r| r.evidence.artifacts).unwrap_or_default();
        let artifacts_truncated = serde_json::to_string(&artifacts).unwrap_or_default().len() > COMPAT_INLINE_CODE_CAP_BYTES;
        Ok(CompatInspectProgramOutput { program, artifacts_truncated, artifacts: if artifacts_truncated { BTreeMap::new() } else { artifacts } })
    }

    async fn compat_list_sessions(&self) -> Result<ListSessionsOutput, BackendError> {
        let runs: Vec<ManagedRun> = self.runs.read().await.values().cloned().collect();
        let mut sessions = Vec::with_capacity(runs.len());
        for r in runs {
            let st = r.handle.status().await?;
            let num_islands = r.handle.island_count().await;
            sessions.push(SessionSummary {
                session_id: r.handle.run_id().as_str().to_owned(),
                name: r.name,
                iteration: st.iteration,
                num_programs: Self::stored_count(&r.handle, st.total_evaluations).await,
                num_islands,
                feature_dimensions: r.feature_dimensions,
                output_dir: r.output_dir.display().to_string(),
            });
        }
        Ok(ListSessionsOutput { sessions })
    }

    async fn compat_close(&self, params: CompatCloseParams) -> Result<CompatCloseOutput, BackendError> {
        let entry = self.runs.write().await.remove(&params.session_id).ok_or_else(|| BackendError::NotFound(format!("session {:?} not found", params.session_id)))?;
        let checkpoint_path = if params.checkpoint { entry.handle.checkpoint().await?; Some(entry.output_dir.display().to_string()) } else { None };
        Ok(CompatCloseOutput { checkpoint_path })
    }

    async fn read_resource(&self, uri: &str) -> Result<(String, String), BackendError> {
        let target = parse_resource_uri(uri).map_err(BackendError::InvalidInput)?;
        if matches!(target, ResourceTarget::DocsEvaluatorContract) {
            return Ok(("text/markdown".to_owned(), EVALUATOR_CONTRACT_MARKDOWN.to_owned()));
        }
        let run_id = target.run_id().ok_or_else(|| BackendError::InvalidInput(format!("missing run_id in {uri:?}")))?;
        let handle = self.get_run(run_id).await?.handle;
        let load = |pid: &str| {
            let (h, pid) = (handle.clone(), pid.to_owned());
            async move { h.inspect_program(Self::parse_cid(&pid)?).await?.ok_or_else(|| BackendError::NotFound(format!("program {pid:?} not found"))) }
        };
        let to_json = |v: &Value| serde_json::to_string_pretty(v).map_err(|e| BackendError::Internal(e.to_string()));
        match target {
            ResourceTarget::DocsEvaluatorContract => unreachable!("handled above"),
            ResourceTarget::Summary { .. } => Ok(("application/json".to_owned(), serde_json::to_string_pretty(&handle.status().await?).map_err(|e| BackendError::Internal(e.to_string()))?)),
            ResourceTarget::ProgramSource { program_id, lines, .. } => Ok(("text/plain".to_owned(), slice_lines(&load(&program_id).await?.code, lines))),
            ResourceTarget::ProgramDiff { program_id, .. } => {
                let cand = load(&program_id).await?;
                if !cand.candidate_files.is_empty() {
                    let parent = match cand.parent_id {
                        Some(pid) => handle.inspect_program(pid).await?,
                        None => None,
                    };
                    let (udiff, _, _) = compute_multifile_diff(parent.as_ref(), &cand.candidate_files, &cand.code);
                    Ok(("text/x-diff".to_owned(), udiff))
                } else {
                    Ok(("text/x-diff".to_owned(), handle.get_diff(cand.id, None).await?.unified_diff))
                }
            }
            ResourceTarget::ProgramProfile { program_id, .. } => Ok(("application/json".to_owned(), to_json(&serde_json::json!({ "hotspots": Self::extract_hotspots(&load(&program_id).await?) }))?)),
            ResourceTarget::ProgramLog { program_id, .. } => {
                let prog = load(&program_id).await?;
                let text = prog.eval_report.map_or_else(String::new, |r| {
                    let scalars = serde_json::to_string_pretty(&r.measurements.scalar_scores).unwrap_or_else(|_| "{}".to_owned());
                    let phases = serde_json::to_string_pretty(&r.measurements.phase_breakdown_ms).unwrap_or_else(|_| "{}".to_owned());
                    let artifacts = serde_json::to_string_pretty(&r.evidence.artifacts).unwrap_or_else(|_| "{}".to_owned());
                    let raw = r.evidence.raw_json.as_ref().map(|v| serde_json::to_string_pretty(v).unwrap_or_else(|_| "null".to_owned())).unwrap_or_else(|| "null".to_owned());
                    format!(
                        "=== STDOUT ===\n{}\n=== STDERR ===\n{}\n=== ERROR ===\n{}\n=== SCALAR_SCORES ===\n{scalars}\n=== PHASE_BREAKDOWN_MS ===\n{phases}\n=== ARTIFACTS ===\n{artifacts}\n=== RAW_JSON ===\n{raw}\n",
                        r.evidence.stdout,
                        r.evidence.stderr,
                        r.error_message.unwrap_or_default(),
                    )
                });
                Ok(("text/plain".to_owned(), text))
            }
            ResourceTarget::ProgramArtifacts { program_id, .. } => {
                let prog = load(&program_id).await?;
                let payload = match prog.eval_report {
                    Some(r) => serde_json::json!({
                        "artifacts": r.evidence.artifacts,
                        "phase_breakdown_ms": r.measurements.phase_breakdown_ms,
                        "per_task_scores": r.measurements.per_task_scores,
                        "raw_json": r.evidence.raw_json,
                    }),
                    None => serde_json::json!({
                        "artifacts": {},
                        "phase_breakdown_ms": {},
                        "per_task_scores": {},
                        "raw_json": null,
                    }),
                };
                Ok(("application/json".to_owned(), to_json(&payload)?))
            }
        }
    }
}
