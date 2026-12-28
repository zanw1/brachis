//! [`McpBackend`] backed directly by `evolve_core::governor::EngineHandle` (SQLite WAL +
//! JSONL forensic ledger + Git worktree DAG + sandboxed evaluator + profiler + TPE tuner).

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use async_trait::async_trait;
use chrono::Utc;
use evolve_core::code::{code_sha256, diff_stats};
use evolve_core::config::{EvolutionConfig, Preset};
use evolve_core::governor::{CommitResult, EngineHandle, TaskTicket};
use evolve_core::model::*;
use evolve_core::storage::sqlite::{CandidateQuery, SqliteStore};
use evolve_core::traits::EvalPipeline;
use evolve_core::tuner::TunerAlgorithm;
use serde_json::Value;
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::backend::*;
use crate::resources::{ResourceTarget, parse_resource_uri, slice_lines};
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
    num_islands: usize,
    name: String,
    language: String,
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
        self.attach_with_lang(handle, meta, "python".to_owned()).await;
    }

    async fn attach_with_lang(&self, handle: EngineHandle, meta: AttachedRunMeta, language: String) {
        if let Some(ref eval) = self.default_evaluator { handle.set_evaluator(Arc::clone(eval)).await; }
        let key = handle.run_id().as_str().to_owned();
        let entry = ManagedRun {
            handle, workspace_dir: meta.workspace_dir, output_dir: meta.output_dir,
            feature_dimensions: meta.feature_dimensions, num_islands: meta.num_islands.max(1), name: meta.name, language,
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

    fn make_proposal(parent_id: Option<CandidateId>, island: usize, op: VariationOpKind, code: String, desc: String, mut metadata: BTreeMap<String, Value>) -> Proposal {
        metadata.entry("changes_description".to_owned()).or_insert_with(|| Value::String(desc.clone()));
        Proposal {
            id: CandidateId::new(), parent_id, secondary_parent_ids: Vec::new(), island_id: IslandId::new(island),
            variation_op: op, proposed_code: code, diff_patch: None, rationale: Some(desc),
            thought: None, model: None, cost_usd: None, latency_ms: None, tpe_trial: None, metadata,
        }
    }

    async fn commit_pre_eval(handle: &EngineHandle, prop: Proposal, score: Option<f64>, metrics: BTreeMap<String, f64>, artifacts: BTreeMap<String, String>, trace: String) -> Result<CommitResult, BackendError> {
        let pre = EvalReport {
            candidate_id: prop.id, status: EvalStatus::Passed, tier: EvalTier::Fast, primary_score: score,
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
        if let Some(ref sm) = params.seed_metrics { Self::reject_ser(sm)?; }
        let ws = PathBuf::from(&params.workspace_dir);
        let mut cfg = EvolutionConfig { workspace_dir: ws.clone(), state_dir: self.state_dir.clone(), run_name: params.run_name.clone(), language: params.language.clone(), ..Default::default() };
        if let Some(ref p) = params.preset { cfg.preset = Preset::from_str(p)?; }
        if let Some(ref rel) = params.initial_program_path { cfg.initial_program = Some(PathBuf::from(sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?)); }
        if let Some(ref eval_p) = params.evaluator_path { cfg.evaluator_file = Some(PathBuf::from(eval_p)); }
        if !params.feature_dimensions.is_empty() { cfg.database.feature_dimensions = params.feature_dimensions.clone(); }
        if let Some(n) = params.num_islands { cfg.database.num_islands = n.max(1); }
        if let Some(m) = params.max_iterations { cfg.max_iterations = m; }

        let (dims, num_islands, preset, init_rel) = (cfg.database.feature_dimensions.clone(), cfg.database.num_islands, cfg.preset.to_string(), cfg.initial_program.clone());
        let lang = cfg.language.clone().unwrap_or_else(|| "python".to_owned());
        let handle = EngineHandle::init_run(cfg).await?;
        let run_id = handle.run_id().as_str().to_owned();
        let seed_id = if let Some(ref rel) = init_rel {
            let full = ws.join(rel);
            let code = fs::read_to_string(&full).map_err(|e| BackendError::InvalidInput(format!("failed to read initial program {}: {e}", full.display())))?;
            let metrics = params.seed_metrics.unwrap_or_default();
            let score = (!metrics.is_empty()).then(|| fitness_score(&metrics, &dims));
            let desc = format!("seed from {}", rel.display());
            let prop = Self::make_proposal(None, 0, VariationOpKind::Seed, code, desc.clone(), BTreeMap::new());
            Some(Self::commit_pre_eval(&handle, prop, score, metrics, BTreeMap::new(), desc).await?.candidate_id.to_string())
        } else { None };
        let name = params.run_name.unwrap_or_else(|| run_id.clone());
        self.attach_with_lang(handle, AttachedRunMeta { workspace_dir: ws, output_dir: self.state_dir.join("runs").join(&run_id), feature_dimensions: dims.clone(), num_islands, name }, lang).await;
        Ok(RunInitOutput { summary_uri: format!("evolve://runs/{run_id}/summary"), run_id, preset, num_islands, feature_dimensions: dims, seed_id, workspace_modified: false })
    }

    async fn next_task(&self, params: NextTaskParams) -> Result<NextTaskOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let ticket = run.handle.next_task().await?;
        let run_id = ticket.run_id.as_str().to_owned();
        let failed = run.handle.search_archive(CandidateQuery { status: Some(EvalStatus::Failed), limit: MAX_RECENT_FAILURES, ..Default::default() }).await.unwrap_or_default();
        let recent_failures = failed.into_iter().take(MAX_RECENT_FAILURES).map(|p| {
            let id = p.id.to_string();
            let reason = p.eval_report.as_ref().and_then(|r| r.error_message.as_deref()).unwrap_or("evaluation failed");
            FailureSummary { reason: compact_excerpt(reason, 120), log_uri: format!("evolve://runs/{run_id}/programs/{id}/log"), id }
        }).collect();
        Ok(NextTaskOutput {
            run_id: run_id.clone(), iteration: ticket.iteration, island_id: params.island_id.unwrap_or(ticket.island_id.index()),
            variation_op: format!("{:?}", ticket.selection.variation_op).to_ascii_lowercase(),
            recommended_tier: format!("{:?}", ticket.recommended_tier).to_ascii_lowercase(),
            parent: ticket.parent.as_ref().map(|p| Self::program_meta(&run_id, p, &run.feature_dimensions)),
            inspirations: ticket.inspirations.iter().take(MAX_INSPIRATIONS).map(|p| Self::program_meta(&run_id, p, &run.feature_dimensions)).collect(),
            hotspots: ticket.parent.as_ref().map(Self::extract_hotspots).unwrap_or_default(),
            recent_failures,
            tpe_suggestion: params.include_tpe.then_some(ticket.selection.tpe_trial).flatten().map(|t| TpeSuggestion { trial_id: t.trial_id, params: t.params, algorithm: "tpe".to_owned() }),
            insight_excerpt: ticket.insights.as_ref().map(|i| compact_excerpt(&i.summary, 240)),
            workspace_modified: false,
        })
    }

    async fn evaluate_files(&self, params: EvaluateParams) -> Result<EvaluateOutput, BackendError> {
        if params.candidate_paths.is_empty() { return Err(BackendError::InvalidInput("candidate_paths must contain at least one file".to_owned())); }
        let sanitized: Vec<String> = params.candidate_paths.iter().map(|p| sanitize_relative_path(p).map_err(BackendError::InvalidInput)).collect::<Result<_, _>>()?;
        let run = self.get_run(&params.run_id).await?;
        let mut combined = String::new();
        for rel in &sanitized {
            let full = run.workspace_dir.join(rel);
            let content = fs::read_to_string(&full).map_err(|e| BackendError::InvalidInput(format!("failed to read {}: {e}", full.display())))?;
            if sanitized.len() > 1 { combined.push_str(&file_section_header(&run.language, rel)); }
            combined.push_str(&content);
        }
        let sha = code_sha256(&combined);
        let parent_id = params.parent_id.as_deref().map(Self::parse_cid).transpose()?;
        let parent = match parent_id { Some(pid) => run.handle.inspect_program(pid).await?, None => None };
        let prev = run.handle.status().await?;
        let (added_lines, removed_lines) = diff_stats(parent.as_ref().map_or("", |p| p.code.as_str()), &combined);
        let tier = match params.tier.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("smoke") => EvalTier::Smoke, Some("full") => EvalTier::Full, Some("holdout") => EvalTier::Holdout, Some("final") => EvalTier::Final, _ => EvalTier::Fast,
        };
        let prop = Self::make_proposal(parent_id, params.island_id.unwrap_or(0).min(run.num_islands.saturating_sub(1)), VariationOpKind::Manual, combined, params.hypothesis, BTreeMap::from([("tier".to_owned(), Value::String(format!("{tier:?}")))]));
        let res = run.handle.evaluate_and_commit(prop, None).await?;
        let (cid, score) = (res.candidate_id.to_string(), res.report.primary_score);
        Ok(EvaluateOutput {
            diff_uri: format!("evolve://runs/{}/programs/{cid}/diff", params.run_id),
            profile_uri: format!("evolve://runs/{}/programs/{cid}/profile", params.run_id),
            log_uri: format!("evolve://runs/{}/programs/{cid}/log", params.run_id),
            run_id: params.run_id, candidate_id: cid, status: format!("{:?}", res.report.status).to_ascii_lowercase(),
            accepted: matches!(res.decision, GateDecision::Accept { .. }),
            is_new_best: matches!(res.decision, GateDecision::Accept { is_new_best: true, .. }),
            score, delta_vs_parent: score.zip(parent.as_ref().and_then(|p| p.eval_report.as_ref()).and_then(|r| r.primary_score)).map(|(s, p)| s - p),
            delta_vs_best: score.zip(prev.best_score).map(|(s, b)| s - b),
            sha256: sha, added_lines, removed_lines,
            error_excerpt: res.report.error_message.as_deref().map(|e| compact_excerpt(e, MAX_ERROR_EXCERPT_CHARS)),
        })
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
        Ok(TpeSuggestOutput { run_id: params.run_id, trial_id: trial.trial_id, algorithm: format!("{algo:?}").to_ascii_lowercase(), params: trial.params, note: "apply suggested values natively and evaluate via evolve_evaluate".to_owned() })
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
            text_contains: params.text_contains, limit: limit + 1, offset: params.offset,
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
        let (num_islands, output_dir) = (cfg.database.num_islands, cfg.state_dir.clone());
        let handle = EngineHandle::init_run(cfg).await?;
        let session_id = handle.run_id().as_str().to_owned();
        let name = params.session_name.unwrap_or_else(|| session_id.clone());
        let metrics = params.seed_metrics.unwrap_or_default();
        let score = (!metrics.is_empty()).then(|| fitness_score(&metrics, &params.feature_dimensions));
        let prop = Self::make_proposal(None, 0, VariationOpKind::Seed, seed_code, "initial program".to_owned(), BTreeMap::new());
        Self::commit_pre_eval(&handle, prop, score, metrics, BTreeMap::new(), "initial program".to_owned()).await?;
        self.attach_with_lang(handle, AttachedRunMeta { workspace_dir: ws_dir, output_dir: output_dir.clone(), feature_dimensions: params.feature_dimensions.clone(), num_islands, name: name.clone() }, params.language).await;
        Ok(CompatInitOutput { session_id, name, iteration: 0, num_islands, feature_dimensions: params.feature_dimensions, output_dir: output_dir.display().to_string() })
    }

    async fn compat_propose(&self, params: CompatProposeParams) -> Result<CompatProposeOutput, BackendError> {
        let run = self.get_run(&params.session_id).await?;
        let ticket = run.handle.next_task().await?;
        let parent = ticket.parent.as_ref().ok_or_else(|| BackendError::InvalidInput("session has no parent program yet".to_owned()))?;
        let island_idx = params.island_idx.unwrap_or(ticket.island_id.index());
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
        let target_island = params.target_island.unwrap_or(parent.island_id.index()).min(run.num_islands.saturating_sub(1));
        let prop = Self::make_proposal(Some(parent_id), target_island, VariationOpKind::Diff, params.child_code, params.change_description.clone(), BTreeMap::new());
        let res = Self::commit_pre_eval(&run.handle, prop, Some(fitness_score(&metrics, &run.feature_dimensions)), metrics, artifacts, params.change_description).await?;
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
        let lang = rec.as_ref().and_then(|r| r.config.language.clone()).unwrap_or_else(|| "python".to_owned());
        let ws = rec.as_ref().map(|r| PathBuf::from(&r.workspace_dir)).unwrap_or_else(|| ckpt.clone());
        let name = params.session_name.or_else(|| rec.as_ref().and_then(|r| r.name.clone())).unwrap_or(slug);
        let st = handle.status().await?;
        let session_id = handle.run_id().as_str().to_owned();
        let num_islands = rec.as_ref().map(|r| r.config.database.num_islands.max(1)).unwrap_or_else(|| st.islands.len().max(1));
        let num_programs = Self::stored_count(&handle, st.total_evaluations).await;
        self.attach_with_lang(handle, AttachedRunMeta { workspace_dir: ws, output_dir: ckpt.clone(), feature_dimensions: dims.clone(), num_islands, name: name.clone() }, lang).await;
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
            sessions.push(SessionSummary { session_id: r.handle.run_id().as_str().to_owned(), name: r.name, iteration: st.iteration, num_programs: Self::stored_count(&r.handle, st.total_evaluations).await, num_islands: r.num_islands, feature_dimensions: r.feature_dimensions, output_dir: r.output_dir.display().to_string() });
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
        let handle = self.get_run(target.run_id()).await?.handle;
        let load = |pid: &str| {
            let (h, pid) = (handle.clone(), pid.to_owned());
            async move { h.inspect_program(Self::parse_cid(&pid)?).await?.ok_or_else(|| BackendError::NotFound(format!("program {pid:?} not found"))) }
        };
        let to_json = |v: &Value| serde_json::to_string_pretty(v).map_err(|e| BackendError::Internal(e.to_string()));
        match target {
            ResourceTarget::Summary { .. } => Ok(("application/json".to_owned(), serde_json::to_string_pretty(&handle.status().await?).map_err(|e| BackendError::Internal(e.to_string()))?)),
            ResourceTarget::ProgramSource { program_id, lines, .. } => Ok(("text/plain".to_owned(), slice_lines(&load(&program_id).await?.code, lines))),
            ResourceTarget::ProgramDiff { program_id, .. } => Ok(("text/x-diff".to_owned(), handle.get_diff(Self::parse_cid(&program_id)?, None).await?.unified_diff)),
            ResourceTarget::ProgramProfile { program_id, .. } => Ok(("application/json".to_owned(), to_json(&serde_json::json!({ "hotspots": Self::extract_hotspots(&load(&program_id).await?) }))?)),
            ResourceTarget::ProgramLog { program_id, .. } => Ok(("text/plain".to_owned(), load(&program_id).await?.eval_report.map_or_else(String::new, |r| format!("=== STDOUT ===\n{}\n=== STDERR ===\n{}\n=== ERROR ===\n{}\n", r.evidence.stdout, r.evidence.stderr, r.error_message.unwrap_or_default())))),
        }
    }
}
