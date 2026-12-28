//! `evolve run`: drives `EngineHandle` via `evolve_llm::AutonomousRunner::run_engine` with
//! drop-in OpenEvolve CLI flags, weighted multi-model ensembles, optional LLM-as-Judge feedback,
//! sandboxed `ShellEvaluator`, `LlmStrategyEvolver`, `LlmMetaReflector`, and Docker/`make.fun` flags.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chrono::Utc;
use clap::Args;
use evolve_core::eval::{
    DockerEvalConfig, DockerEvaluator, MakefunConfig, MakefunRunner, PythonBridgeEvaluator,
    sandbox::SandboxProfile,
    timing::{ProcessSpec, TimedOutput, run_timed_process_blocking},
};
use evolve_core::storage::blobs::sanitize_segment;
use evolve_core::{
    CandidateId, EngineHandle, EvalEvidence, EvalPipeline, EvalReport, EvalStatus, EvalTier,
    EvolutionConfig, EvolveError, HardStopState, IntegrityChecks, IslandId, LlmFeedbackEvaluator,
    MeasurementTensor, ModelEndpointConfig, Preset, Proposal, RunId, SandboxHandle, SandboxMode,
    VariationOpKind,
};
use evolve_llm::{
    AutonomousRunner, BudgetGuard, BudgetLimits, EnsembleProvider, LlmMetaReflector, LlmProvider,
    LlmStrategyEvolver, LlmVariationOperator, MetaReflectionMode, Mutator, PricingTable,
    PromptSampler, ProviderKind, ProviderLlmJudge, ProviderSpec, build_provider,
};
use serde_json::Value;
use tokio::sync::watch;
use super::{SandboxArg, extract_json_score, last_json_object, open_sqlite_run, print_json};

/// Arguments for `evolve run`.
#[derive(Debug, Args)]
pub struct RunArgs {
    /// Optional initial program file (drop-in OpenEvolve positional argument).
    #[arg(value_name = "INITIAL_PROGRAM")] pub initial_program: Option<PathBuf>,
    /// Optional evaluator file (drop-in OpenEvolve positional argument).
    #[arg(value_name = "EVALUATOR_FILE")] pub evaluator_file: Option<PathBuf>,
    /// Path to `evolve.toml` or OpenEvolve `.yaml` configuration.
    #[arg(short, long)] pub config: Option<PathBuf>,
    /// Output directory for state/checkpoints and `<output>/best/` exports.
    #[arg(short, long)] pub output: Option<PathBuf>,
    /// Stop early once an accepted candidate reaches this metric score.
    #[arg(short, long)] pub target_score: Option<f64>,
    /// Override primary model name in the LLM ensemble.
    #[arg(long)] pub primary_model: Option<String>,
    /// Override or append a secondary model name in the LLM ensemble.
    #[arg(long)] pub secondary_model: Option<String>,
    /// JSON object of extra keyword arguments forwarded to Python evaluators.
    #[arg(long)] pub evaluator_args: Option<String>,
    /// Override evolutionary preset (all 12 presets supported).
    #[arg(long)] pub preset: Option<String>,
    /// Override max iterations.
    #[arg(long)] pub iterations: Option<u64>,
    /// Override concurrent candidate workers.
    #[arg(long)] pub concurrency: Option<usize>,
    /// Resume an existing persisted run from `<state_dir>/evolve.db`.
    #[arg(long)] pub resume: bool,
    /// Specific run ID to resume (defaults to most recently updated run in SQLite).
    #[arg(long)] pub run_id: Option<String>,
    /// Launch the embedded web dashboard alongside `evolve run`.
    #[arg(long)] pub with_ui: bool,
    /// Bind address used when `--with-ui` is enabled.
    #[arg(long, default_value = evolve_ui::DEFAULT_BIND_ADDR)] pub ui_bind: String,
    /// Override LLM provider kind.
    #[arg(long)] pub provider: Option<String>,
    /// Override primary model name.
    #[arg(long)] pub model: Option<String>,
    /// Override API base URL.
    #[arg(long)] pub api_base: Option<String>,
    /// Hard USD budget ceiling enforced atomically before every LLM dispatch.
    #[arg(long)] pub max_budget_usd: Option<f64>,
    /// Hard total token ceiling enforced atomically before every LLM dispatch.
    #[arg(long)] pub max_total_tokens: Option<u64>,
    /// Override state directory (default `.evolve`).
    #[arg(long)] pub state_dir: Option<PathBuf>,
    /// Override evaluator sandbox backend (`local` or `docker`).
    #[arg(long, value_enum)] pub sandbox: Option<SandboxArg>,
    /// Docker image used when `--sandbox docker` is selected.
    #[arg(long)] pub docker_image: Option<String>,
    /// Optional `make.fun` JSON manifest path configuring native `MakefunRunner`.
    #[arg(long)] pub makefun_manifest: Option<PathBuf>,
    /// Validate config and provider wiring without executing iterations.
    #[arg(long)] pub dry_run: bool,
}

/// Executes `evolve run`.
pub async fn exec(args: RunArgs) -> Result<()> {
    let mut cfg = load_config(&args)?;
    let eval_models_mirrored = cfg.llm.evaluator_models.is_empty() || cfg.llm.evaluator_models == cfg.llm.models;
    if let Some(p) = &args.initial_program { cfg.initial_program = Some(p.clone()); }
    if let Some(p) = &args.evaluator_file { cfg.evaluator_file = Some(p.clone()); }
    if let Some(p) = &args.preset { cfg.apply_preset(p.parse::<Preset>().with_context(|| format!("invalid preset '{p}'"))?); }
    if let Some(n) = args.iterations { cfg.max_iterations = n.max(1); }
    if let Some(n) = args.concurrency { cfg.evaluator.parallel_evaluations = n.max(1); }
    if let Some(d) = &args.state_dir { cfg.state_dir = d.clone(); }
    else if let Some(o) = &args.output { cfg.state_dir = o.clone(); }
    if let Some(t) = args.target_score { cfg.target_score = Some(t); }
    if let Some(b) = args.max_budget_usd { cfg.max_cost_usd = Some(b); }
    if let Some(sb) = args.sandbox { cfg.evaluator.sandbox_mode = sb.into(); }
    if let Some(img) = &args.docker_image { cfg.evaluator.docker_image = Some(img.clone()); }
    if let Some(mf) = &args.makefun_manifest { cfg.evaluator.makefun_manifest = Some(mf.clone()); }
    if let Some(raw_args) = &args.evaluator_args {
        let parsed: Value = serde_json::from_str(raw_args).context("parsing --evaluator-args JSON")?;
        let Some(map) = parsed.as_object() else { bail!("--evaluator-args must be a JSON object"); };
        for (k, v) in map { cfg.evaluator.evaluator_args.insert(k.clone(), v.clone()); }
    }
    cfg.validate()?;

    let primary_models = resolve_model_endpoints(&cfg.llm.models, &cfg, &args, true);
    let eval_models = if eval_models_mirrored {
        primary_models.clone()
    } else {
        resolve_model_endpoints(&cfg.llm.evaluator_models, &cfg, &args, false)
    };
    let primary_model_name = primary_models[0].name.clone();
    let export_dir = args.output.clone().unwrap_or_else(|| cfg.state_dir.clone());

    if args.dry_run {
        let kinds: Vec<String> = primary_models.iter().map(|m| {
            let k = args.provider.as_deref().and_then(|r| ProviderKind::parse_loose(r).ok()).unwrap_or_else(|| infer_provider_kind_for(m, &cfg));
            format!("{}({k:?},w={:.2})", m.name, m.weight)
        }).collect();
        println!(
            "Dry run OK: preset={} models=[{}] llm_feedback={} target_score={:?} iterations={} concurrency={} sandbox={:?} state_dir={} output_dir={}",
            cfg.preset, kinds.join(","), cfg.evaluator.use_llm_feedback, cfg.target_score,
            cfg.max_iterations, cfg.evaluator.parallel_evaluations, cfg.evaluator.sandbox_mode,
            cfg.state_dir.display(), export_dir.display()
        );
        return Ok(());
    }

    let pricing = PricingTable::built_in();
    let max_total_tokens = args.max_total_tokens.or(cfg.max_total_tokens);
    let budget = BudgetGuard::new(BudgetLimits { max_total_tokens, max_budget_usd: cfg.max_cost_usd, max_ai_credits: None });
    let (primary_provider, _) = build_provider_pool(&primary_models, &cfg, &args, &pricing, &budget, cfg.random_seed)?;
    let sampler = PromptSampler::new(&cfg.prompt, cfg.database.feature_dimensions.clone(), cfg.random_seed);
    let refl_mode = match cfg.preset { Preset::ReEvo => MetaReflectionMode::ReEvoContrastive, Preset::AdaEvolve => MetaReflectionMode::AdaEvolveL3, _ => MetaReflectionMode::Shinka3Stage };
    let reflector = Arc::new(LlmMetaReflector::new(primary_provider.clone(), &primary_model_name, refl_mode, 5));
    let evolver = Arc::new(LlmStrategyEvolver::new(primary_provider.clone(), &primary_model_name));
    let mutator: Arc<dyn Mutator> = Arc::new(LlmVariationOperator::new(primary_provider, sampler, cfg.prompt.clone(), &primary_model_name));

    let engine = if args.resume { EngineHandle::open_run(&cfg.state_dir, resolve_resume_run_id(&cfg.state_dir, args.run_id.as_deref())?).await? }
        else { EngineHandle::init_run(cfg.clone()).await? };
    let ui_task = args.with_ui.then(|| {
        let ui_state = evolve_ui::UiState::from_persistence(engine.persistence()).with_default_run_id(Some(engine.run_id().as_str().to_owned()));
        let bind = args.ui_bind.clone();
        tracing::info!(bind = %bind, "launching embedded evolve-ui dashboard");
        tokio::spawn(async move { if let Err(e) = evolve_ui::serve(ui_state, &bind).await { tracing::error!(error = %e, "embedded evolve-ui server exited with error"); } })
    });

    if cfg.evaluator.use_llm_feedback {
        let base_eval = build_active_evaluator(&cfg)?;
        let (_, judge_ensemble) = build_provider_pool(&eval_models, &cfg, &args, &pricing, &budget, cfg.random_seed.wrapping_add(1))?;
        let judge = Arc::new(ProviderLlmJudge::from_configs(judge_ensemble, &cfg.prompt, &cfg.evaluator));
        let wrapped = Arc::new(LlmFeedbackEvaluator::new(
            base_eval,
            judge,
            cfg.evaluator.llm_feedback_weight,
            cfg.database.feature_dimensions.clone(),
            resolve_program_suffix(&cfg),
            cfg.evaluator.enable_artifacts,
        ));
        engine.set_evaluator(wrapped).await;
    } else {
        let has_py_bridge = cfg.evaluator_file.as_ref().is_some_and(|p| p.extension().and_then(|e| e.to_str()) == Some("py"));
        if !has_py_bridge && cfg.evaluator.sandbox_mode != SandboxMode::Docker && cfg.evaluator.makefun_manifest.is_none() {
            let command = cfg.evaluator.command.clone().unwrap_or_else(|| "echo '{\"combined_score\": 0.0}'".to_owned());
            engine.set_evaluator(Arc::new(ShellEvaluator {
                command,
                timeout: Duration::from_secs(cfg.evaluator.timeout_secs.max(1)),
                enable_artifacts: cfg.evaluator.enable_artifacts,
            })).await;
        }
    }

    if !args.resume && engine.status().await?.total_evaluations == 0 && let Some(init_path) = &cfg.initial_program && init_path.exists() {
        let proposed_code = fs::read_to_string(init_path).with_context(|| format!("reading initial program {}", init_path.display()))?;
        let seed = Proposal {
            id: CandidateId::new(), parent_id: None, secondary_parent_ids: Vec::new(), island_id: IslandId::new(0),
            variation_op: VariationOpKind::Seed, proposed_code, diff_patch: None, rationale: Some("initial seed baseline".to_owned()),
            thought: None, model: None, cost_usd: Some(0.0), latency_ms: Some(0), tpe_trial: None,
            candidate_files: BTreeMap::new(), entrypoint_path: None, paradigm: None, search_mode: None, metadata: BTreeMap::new(),
        };
        let _ = engine.evaluate_and_commit(seed, None).await?;
    }
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() { tracing::warn!("Ctrl-C received; flushing SQLite/JSONL checkpoint"); let _ = shutdown_tx.send(true); }
    });
    let stats = AutonomousRunner::run_engine(engine.clone(), mutator, Some(reflector), Some(evolver), budget, &cfg, shutdown_rx).await?;
    if let Some(task) = ui_task { task.abort(); }
    engine.export_best_files(&export_dir).await?;
    engine.checkpoint().await?;
    let s = engine.status().await?;
    let hard_stops = HardStopState::load(&cfg.state_dir.join("runs").join(sanitize_segment(s.run_id.as_str())));
    let halt_suffix = hard_stops.halt_reason.as_deref().map(|r| format!(" halt_reason=\"{r}\"")).unwrap_or_default();
    eprintln!(
        "Run {} finished: iter={}/{} evals={} accepted={} best={:?} cost=${:.4}{halt_suffix} best_dir={}",
        s.run_id, s.iteration, s.max_iterations, s.total_evaluations, s.accepted_count,
        s.best_score, stats.spent_usd, export_dir.join("best").display()
    );
    print_json(&serde_json::json!({
        "run_id": s.run_id, "iteration": s.iteration, "max_iterations": s.max_iterations,
        "total_evaluations": s.total_evaluations, "accepted_count": s.accepted_count, "rejected_count": s.rejected_count,
        "best_score": s.best_score, "best_candidate_id": s.best_candidate_id,
        "spent_tokens": stats.spent_tokens, "spent_usd": stats.spent_usd,
        "stopped_by_budget": stats.stopped_by_budget, "stopped_by_signal": stats.stopped_by_signal,
        "halted": hard_stops.halted, "halt_reason": hard_stops.halt_reason,
        "output_dir": export_dir,
    }))
}

fn load_config(args: &RunArgs) -> Result<EvolutionConfig> {
    if let Some(p) = &args.config { return EvolutionConfig::from_file(p).with_context(|| format!("loading config {}", p.display())); }
    let default_toml = PathBuf::from("evolve.toml");
    Ok(if default_toml.exists() { EvolutionConfig::from_file(&default_toml)? } else { EvolutionConfig::default() })
}

fn resolve_resume_run_id(state_dir: &Path, explicit: Option<&str>) -> Result<RunId> {
    if let Some(slug) = explicit { return Ok(RunId::from_slug(slug)); }
    Ok(open_sqlite_run(state_dir, None).context("no persisted run found in SQLite DB to resume")?.1.id)
}

fn infer_provider_kind_for(model: &ModelEndpointConfig, cfg: &EvolutionConfig) -> ProviderKind {
    if let Some(raw) = model.provider.as_deref()
        && let Ok(kind) = ProviderKind::parse_loose(raw)
    {
        return kind;
    }
    match model.api_base.as_deref().or(cfg.llm.api_base.as_deref()) {
        Some(b) if b.contains("11434") => ProviderKind::Ollama,
        Some(b) if b.contains("anthropic") => ProviderKind::Anthropic,
        Some(b) if b.contains("deepseek") => ProviderKind::DeepSeek,
        Some(b) if b.contains("openrouter") => ProviderKind::OpenRouter,
        Some(b) if b.contains("generativelanguage.googleapis.com") => ProviderKind::Gemini,
        _ => ProviderKind::OpenAi,
    }
}

fn resolve_model_endpoints(
    base_models: &[ModelEndpointConfig],
    cfg: &EvolutionConfig,
    args: &RunArgs,
    apply_model_flags: bool,
) -> Vec<ModelEndpointConfig> {
    let mut models = base_models.to_vec();
    let default_endpoint = || ModelEndpointConfig {
        name: "gpt-4.1-mini".to_owned(),
        weight: 1.0,
        api_base: cfg.llm.api_base.clone(),
        api_key_env: cfg.llm.api_key_env.clone(),
        temperature: Some(cfg.llm.temperature),
        top_p: Some(cfg.llm.top_p),
        max_tokens: Some(cfg.llm.max_tokens),
        timeout_secs: Some(cfg.llm.timeout_secs),
        ..ModelEndpointConfig::default()
    };
    if apply_model_flags {
        if let Some(primary) = args.primary_model.as_ref().or(args.model.as_ref()) {
            if models.is_empty() {
                let mut m = default_endpoint();
                m.name = primary.clone();
                models.push(m);
            } else {
                models[0].name = primary.clone();
            }
        }
        if let Some(secondary) = &args.secondary_model {
            if models.is_empty() {
                models.push(default_endpoint());
            }
            if models.len() >= 2 {
                models[1].name = secondary.clone();
            } else {
                let mut m = default_endpoint();
                m.name = secondary.clone();
                m.weight = 0.2;
                models.push(m);
            }
        }
    }
    if models.is_empty() {
        models.push(default_endpoint());
    }
    for m in &mut models {
        if m.name.is_empty() || m.name == "default" {
            m.name = "gpt-4.1-mini".to_owned();
        }
        m.api_base = args.api_base.clone().or(m.api_base.clone()).or_else(|| cfg.llm.api_base.clone());
        m.api_key_env = m.api_key_env.clone().or_else(|| cfg.llm.api_key_env.clone()).or_else(|| Some("OPENAI_API_KEY".to_owned()));
    }
    models
}

fn build_provider_pool(
    models: &[ModelEndpointConfig],
    cfg: &EvolutionConfig,
    args: &RunArgs,
    pricing: &PricingTable,
    budget: &BudgetGuard,
    seed: u64,
) -> Result<(Arc<dyn LlmProvider>, Arc<EnsembleProvider>)> {
    let mut members: Vec<(Arc<dyn LlmProvider>, f64)> = Vec::with_capacity(models.len());
    for m in models {
        let kind = match &args.provider {
            Some(raw) => ProviderKind::parse_loose(raw)?,
            None => infer_provider_kind_for(m, cfg),
        };
        let mut extra = BTreeMap::new();
        if let Some(ref at) = m.api_type { extra.insert("api_type".to_owned(), Value::String(at.clone())); }
        if let Some(ref eff) = m.reasoning_effort { extra.insert("effort".to_owned(), Value::String(eff.clone())); }
        if let Some(mb) = m.max_budget_usd { extra.insert("max_budget_usd".to_owned(), serde_json::json!(mb)); }
        let spec = ProviderSpec {
            kind,
            model: m.clone(),
            retries: cfg.llm.retries,
            retry_delay_ms: 500,
            api_key: m.api_key_env.as_deref().and_then(|k| std::env::var(k).ok()),
            extra,
        };
        let provider = build_provider(&spec, pricing.clone(), budget.clone())?;
        members.push((provider, m.weight));
    }
    let ensemble = Arc::new(EnsembleProvider::new(members.clone(), seed)?);
    let primary: Arc<dyn LlmProvider> = if members.len() > 1 { ensemble.clone() } else { members[0].0.clone() };
    Ok((primary, ensemble))
}

fn resolve_program_suffix(cfg: &EvolutionConfig) -> String {
    if let Some(ext) = cfg.file_suffix.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return if ext.starts_with('.') { ext.to_owned() } else { format!(".{ext}") };
    }
    if let Some(ext) = cfg.initial_program.as_ref().and_then(|p| p.extension()).and_then(|e| e.to_str()).filter(|s| !s.is_empty()) {
        return format!(".{ext}");
    }
    match cfg.language.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("rust" | "rs") => ".rs".to_owned(),
        Some("javascript" | "js") => ".js".to_owned(),
        Some("typescript" | "ts") => ".ts".to_owned(),
        Some("cpp" | "c++" | "cc") => ".cpp".to_owned(),
        Some("c") => ".c".to_owned(),
        Some("go") => ".go".to_owned(),
        _ => ".py".to_owned(),
    }
}

fn build_active_evaluator(cfg: &EvolutionConfig) -> Result<Arc<dyn EvalPipeline>> {
    let sandbox = SandboxProfile::restricted(vec![cfg.workspace_dir.clone()]);
    if let Some(ref manifest_path) = cfg.evaluator.makefun_manifest {
        let mut mf = MakefunConfig {
            timeout: Duration::from_secs(cfg.evaluator.timeout_secs.max(1)),
            warmup_runs: cfg.evaluator.warmup_runs,
            timing_repeats: cfg.evaluator.timing_repeats,
            max_memory_bytes: cfg.evaluator.memory_limit_mb.map(|mb| mb.saturating_mul(1024 * 1024)),
            sandbox: Some(sandbox),
            ..MakefunConfig::default()
        };
        if let Ok(raw) = fs::read_to_string(manifest_path)
            && let Ok(v) = serde_json::from_str::<Value>(&raw)
        {
            if let Some(s) = v.get("entry_file").and_then(Value::as_str) { mf.entry_file = PathBuf::from(s); }
            if let Some(s) = v.get("python_bin").and_then(Value::as_str) { mf.python_bin = s.to_owned(); }
            if let Some(arr) = v.get("sample_inputs").and_then(Value::as_array) {
                mf.sample_inputs = arr.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect();
            }
            if let Some(arr) = v.get("oracle_cmd").and_then(Value::as_array) {
                let cmd: Vec<String> = arr.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect();
                if !cmd.is_empty() { mf.oracle_cmd = Some(cmd); }
            }
        }
        return Ok(Arc::new(MakefunRunner::new(mf)));
    }
    if cfg.evaluator.sandbox_mode == SandboxMode::Docker {
        let image = cfg.evaluator.docker_image.clone().unwrap_or_else(|| "python:3.12-slim".to_owned());
        let cmd = match (&cfg.evaluator.command, &cfg.evaluator_file) {
            (Some(c), _) => c.split_whitespace().map(str::to_owned).collect(),
            (None, Some(f)) => vec!["python3".to_owned(), f.to_string_lossy().into_owned()],
            (None, None) => bail!("--sandbox docker requires evaluator.command or evaluator_file"),
        };
        let mut dcfg = DockerEvalConfig::new(image, cmd);
        dcfg.timeout = Duration::from_secs(cfg.evaluator.timeout_secs.max(1));
        dcfg.max_parallel = cfg.evaluator.parallel_evaluations.max(1);
        if let Some(mb) = cfg.evaluator.memory_limit_mb { dcfg.memory_mb = mb; }
        return Ok(Arc::new(DockerEvaluator::new(dcfg)));
    }
    if let Some(eval_file) = cfg.evaluator_file.as_ref()
        && eval_file.extension().and_then(|e| e.to_str()) == Some("py")
    {
        let mut bridge = PythonBridgeEvaluator::new(eval_file, Duration::from_secs(cfg.evaluator.timeout_secs.max(1)))
            .with_cascade(cfg.evaluator.cascade_evaluation, cfg.evaluator.cascade_thresholds.clone())
            .with_feature_dimensions(cfg.database.feature_dimensions.clone())
            .with_parallel_evaluations(cfg.evaluator.parallel_evaluations)
            .with_memory_limit_mb(cfg.evaluator.memory_limit_mb)
            .with_evaluator_args(cfg.evaluator.evaluator_args.clone())
            .with_max_retries(cfg.evaluator.max_retries)
            .with_enable_artifacts(cfg.evaluator.enable_artifacts)
            .with_suffix(resolve_program_suffix(cfg))
            .with_sandbox(sandbox);
        if let Some(ref py) = cfg.evaluator.python_bin { bridge = bridge.with_python_bin(py.clone()); }
        return Ok(Arc::new(bridge));
    }
    let command = cfg.evaluator.command.clone().unwrap_or_else(|| "echo '{\"combined_score\": 0.0}'".to_owned());
    Ok(Arc::new(ShellEvaluator {
        command,
        timeout: Duration::from_secs(cfg.evaluator.timeout_secs.max(1)),
        enable_artifacts: cfg.evaluator.enable_artifacts,
    }))
}

struct ShellEvaluator { command: String, timeout: Duration, enable_artifacts: bool }

#[async_trait]
impl EvalPipeline for ShellEvaluator {
    async fn evaluate(&self, proposal: &Proposal, sandbox: &SandboxHandle, tier: EvalTier) -> evolve_core::Result<EvalReport> {
        let wt = sandbox.worktree_path.clone();
        let cand_file = wt.join(format!("candidate_{}.src", proposal.id));
        if let Some(parent) = cand_file.parent() { let _ = fs::create_dir_all(parent); }
        fs::write(&cand_file, &proposal.proposed_code).map_err(|e| EvolveError::io_path(&cand_file, e))?;
        let mut spec = ProcessSpec::new("sh", vec!["-c".to_owned(), self.command.clone()]);
        spec.cwd = Some(wt.clone()); spec.timeout = self.timeout;
        spec.env.push(("EVOLVE_CANDIDATE_PATH".to_owned(), cand_file.display().to_string()));
        spec.sandbox = Some(SandboxProfile::restricted(vec![wt]));
        let res = tokio::task::spawn_blocking(move || run_timed_process_blocking(&spec)).await;
        let _ = fs::remove_file(&cand_file);
        let timed = res.map_err(|e| EvolveError::Internal(format!("evaluator join error: {e}")))??;
        let (stdout, stderr) = (String::from_utf8_lossy(&timed.stdout).into_owned(), String::from_utf8_lossy(&timed.stderr).into_owned());
        let raw_json = last_json_object(&stdout);
        let status = parse_eval_status(raw_json.as_ref(), &timed);
        let primary_score = raw_json.as_ref().and_then(extract_json_score);
        let scalar_scores = raw_json.as_ref().and_then(Value::as_object).map(|m| m.iter().filter_map(|(k, v)| v.as_f64().map(|f| (k.clone(), f))).collect()).unwrap_or_default();
        let artifacts = if self.enable_artifacts { extract_json_artifacts(raw_json.as_ref()) } else { BTreeMap::new() };
        let error_message = if timed.timed_out { Some(format!("evaluator timed out after {}ms", self.timeout.as_millis())) }
            else if timed.memory_exceeded { Some("evaluator exceeded memory limit".to_owned()) }
            else if let Some(msg) = raw_json.as_ref().and_then(|v| v.get("error_message").or_else(|| v.get("error")).and_then(Value::as_str)) { Some(msg.to_owned()) }
            else if !timed.succeeded() && status != EvalStatus::Passed { Some(format!("evaluator exited with {:?} (signal {:?})", timed.exit_code, timed.signal)) }
            else { (status != EvalStatus::Passed).then(|| format!("evaluator reported status {status:?}")) };
        Ok(EvalReport {
            candidate_id: proposal.id, status, tier, primary_score,
            measurements: MeasurementTensor {
                scalar_scores,
                runtime_ms: Some(timed.total_cpu_us as f64 / 1000.0),
                artifacts: artifacts.clone(),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence { stdout, stderr, trace_summary: None, artifacts, raw_json },
            integrity: IntegrityChecks::default(), duration_ms: timed.wall_time_us / 1000, evaluated_at: Utc::now(), error_message,
        })
    }
}

fn extract_json_artifacts(raw: Option<&Value>) -> BTreeMap<String, String> {
    raw.and_then(|v| v.get("artifacts"))
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .map(|(k, v)| {
                    let s = match v {
                        Value::String(st) => st.clone(),
                        other => other.to_string(),
                    };
                    (k.clone(), s)
                })
                .collect()
        })
        .unwrap_or_default()
}

fn parse_eval_status(raw: Option<&Value>, timed: &TimedOutput) -> EvalStatus {
    if timed.timed_out { return EvalStatus::TimedOut; }
    if timed.memory_exceeded { return EvalStatus::Failed; }
    match raw.and_then(|v| v.get("status")).and_then(Value::as_str).map(str::to_ascii_lowercase).as_deref() {
        Some("passed") => EvalStatus::Passed, Some("failed") => EvalStatus::Failed, Some("rejected") => EvalStatus::Rejected,
        Some("timed_out") => EvalStatus::TimedOut, Some("error") => EvalStatus::Error, Some("skipped") => EvalStatus::Skipped,
        _ if timed.succeeded() => EvalStatus::Passed, _ => EvalStatus::Failed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Debug, Parser)]
    struct Wrapper {
        #[command(flatten)]
        run: RunArgs,
    }

    #[test]
    fn parses_drop_in_openevolve_positional_and_flags() {
        let parsed = Wrapper::try_parse_from([
            "run",
            "initial_program.py",
            "evaluator.py",
            "-c",
            "config.yaml",
            "-o",
            "out_dir",
            "-t",
            "0.95",
            "--primary-model",
            "gpt-4.1",
            "--secondary-model",
            "gpt-4.1-mini",
            "--evaluator-args",
            r#"{"dataset":"mini"}"#,
        ])
        .expect("parse args");
        assert_eq!(parsed.run.initial_program, Some(PathBuf::from("initial_program.py")));
        assert_eq!(parsed.run.evaluator_file, Some(PathBuf::from("evaluator.py")));
        assert_eq!(parsed.run.output, Some(PathBuf::from("out_dir")));
        assert_eq!(parsed.run.target_score, Some(0.95));
        assert_eq!(parsed.run.primary_model.as_deref(), Some("gpt-4.1"));
        assert_eq!(parsed.run.secondary_model.as_deref(), Some("gpt-4.1-mini"));
        assert_eq!(parsed.run.evaluator_args.as_deref(), Some(r#"{"dataset":"mini"}"#));
    }

    #[tokio::test]
    async fn shell_evaluator_extracts_artifacts_into_evidence_and_measurements() {
        let dir = std::env::temp_dir().join(format!("evolve-shell-art-{}", uuid::Uuid::now_v7()));
        fs::create_dir_all(&dir).unwrap();
        let ev = ShellEvaluator {
            command: r#"echo '{"combined_score":0.75,"artifacts":{"reasoning":"fast","steps":3}}'"#.to_owned(),
            timeout: Duration::from_secs(5),
            enable_artifacts: true,
        };
        let prop = Proposal {
            id: CandidateId::new(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Seed,
            proposed_code: "print(1)\n".to_owned(),
            diff_patch: None,
            rationale: None,
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
            paradigm: None,
            search_mode: None,
            metadata: BTreeMap::new(),
        };
        let sb = SandboxHandle {
            id: "sb".to_owned(),
            worktree_path: dir.clone(),
            branch: None,
            base_oid: evolve_core::GitOid::new("HEAD"),
            created_at: Utc::now(),
        };
        let report = ev.evaluate(&prop, &sb, EvalTier::Full).await.unwrap();
        assert_eq!(report.primary_score, Some(0.75));
        assert_eq!(report.evidence.artifacts.get("reasoning").map(String::as_str), Some("fast"));
        assert_eq!(report.evidence.artifacts.get("steps").map(String::as_str), Some("3"));
        assert_eq!(report.measurements.artifacts.get("reasoning").map(String::as_str), Some("fast"));
        let _ = fs::remove_dir_all(&dir);
    }
}
