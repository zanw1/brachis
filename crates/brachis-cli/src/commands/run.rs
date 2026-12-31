//! `brachis run`: drives `EngineHandle` via `brachis_llm::AutonomousRunner::run_engine` with
//! drop-in OpenEvolve CLI flags, weighted multi-model ensembles, optional LLM-as-Judge feedback,
//! sandboxed `ShellEvaluator`, `LlmStrategyEvolver`, `LlmMetaReflector`, and Docker/`make.fun` flags.

use super::{
    SandboxArg, open_sqlite_run, open_sqlite_run_at, print_json, shell_eval::ShellEvaluator,
};
use anyhow::{Context, Result, bail};
use brachis_core::governor::{ProfileTaskRequest, ResumeConfigOverrides, build_default_evaluator};
use brachis_core::storage::blobs::sanitize_segment;
use brachis_core::{
    CandidateId, EngineHandle, EvalPipeline, EvolutionConfig, HardStopState, IslandId,
    LlmFeedbackEvaluator, ModelEndpointConfig, Preset, Proposal, RunId, SandboxMode,
    VariationOpKind,
};
use brachis_llm::{
    AutonomousRunner, BudgetGuard, BudgetLimits, EmbeddingProvider, EngineRunOptions,
    EnsembleProvider, LlmMetaReflector, LlmProvider, LlmStrategyEvolver, LlmVariationOperator,
    MetaReflectionMode, Mutator, NoveltyFilter, OpenAiConfig, OpenAiProvider, PricingTable,
    PromptSampler, ProviderKind, ProviderLlmJudge, ProviderSpec, build_provider,
};
use clap::Args;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::watch;

/// Arguments for `brachis run`.
#[derive(Debug, Args)]
pub struct RunArgs {
    /// Optional initial program file (drop-in OpenEvolve positional argument).
    #[arg(value_name = "INITIAL_PROGRAM")]
    pub initial_program: Option<PathBuf>,
    /// Optional evaluator file (drop-in OpenEvolve positional argument).
    #[arg(value_name = "EVALUATOR_FILE")]
    pub evaluator_file: Option<PathBuf>,
    /// Path to `brachis.toml` or OpenEvolve `.yaml` configuration.
    #[arg(short, long)]
    pub config: Option<PathBuf>,
    /// Output directory for state/checkpoints and `<output>/best/` exports.
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    /// Stop early once an accepted candidate reaches this metric score.
    #[arg(short, long)]
    pub target_score: Option<f64>,
    /// Override primary model name in the LLM ensemble.
    #[arg(long)]
    pub primary_model: Option<String>,
    /// Override or append a secondary model name in the LLM ensemble.
    #[arg(long)]
    pub secondary_model: Option<String>,
    /// JSON object of extra keyword arguments forwarded to Python evaluators.
    #[arg(long)]
    pub evaluator_args: Option<String>,
    /// Override evolutionary mode (`adaptive`, `breakthrough`, `micro_kernel`, `portfolio`; legacy aliases accepted).
    #[arg(long)]
    pub preset: Option<String>,
    /// Override max iterations.
    #[arg(long)]
    pub iterations: Option<u64>,
    /// Override concurrent candidate workers.
    #[arg(long)]
    pub concurrency: Option<usize>,
    /// Resume an existing persisted run from `<state_dir>/brachis.db`.
    #[arg(long)]
    pub resume: bool,
    /// Specific run ID to resume (defaults to most recently updated run in SQLite).
    #[arg(long)]
    pub run_id: Option<String>,
    /// Launch the embedded web dashboard alongside `brachis run`.
    #[arg(long)]
    pub with_ui: bool,
    /// Bind address used when `--with-ui` is enabled.
    #[arg(long, default_value = brachis_ui::DEFAULT_BIND_ADDR)]
    pub ui_bind: String,
    /// Override LLM provider kind.
    #[arg(long)]
    pub provider: Option<String>,
    /// Override primary model name.
    #[arg(long)]
    pub model: Option<String>,
    /// Override API base URL.
    #[arg(long)]
    pub api_base: Option<String>,
    /// Hard USD budget ceiling enforced atomically before every LLM dispatch.
    #[arg(long)]
    pub max_budget_usd: Option<f64>,
    /// Hard total token ceiling enforced atomically before every LLM dispatch.
    #[arg(long)]
    pub max_total_tokens: Option<u64>,
    /// Override state directory (default `.brachis`).
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    /// Override evaluator sandbox backend (`local`, `trusted-host`, or `docker`).
    #[arg(long, value_enum)]
    pub sandbox: Option<SandboxArg>,
    /// Docker image used when `--sandbox docker` is selected.
    #[arg(long)]
    pub docker_image: Option<String>,
    /// Optional `make.fun` JSON manifest path configuring native `MakefunRunner`.
    #[arg(long)]
    pub makefun_manifest: Option<PathBuf>,
    /// Additional candidate files (relative to workspace or absolute) evolved together as a multi-file solution.
    #[arg(long = "candidate-files", value_delimiter = ',')]
    pub candidate_files: Vec<PathBuf>,
    /// Require typed AHE `ChangeManifest` before evaluation and block `AccidentalNoiseWin` promotion.
    #[arg(long)]
    pub enforce_change_manifest: bool,
    /// Validate config and provider wiring without executing iterations.
    #[arg(long)]
    pub dry_run: bool,
}

/// Executes `brachis run`.
pub async fn exec(args: RunArgs) -> Result<()> {
    let mut cfg = load_config(&args)?;
    let eval_models_mirrored =
        cfg.llm.evaluator_models.is_empty() || cfg.llm.evaluator_models == cfg.llm.models;
    if let Some(p) = &args.initial_program {
        cfg.initial_program = Some(p.clone());
    }
    if let Some(p) = &args.evaluator_file {
        cfg.evaluator_file = Some(p.clone());
    }
    if args.enforce_change_manifest {
        cfg.metrology.enforce_change_manifest = true;
    }
    if let Some(n) = args.iterations {
        cfg.max_iterations = n.max(1);
    }
    if let Some(n) = args.concurrency {
        let clamped = n.max(1);
        cfg.evaluator.parallel_evaluations = clamped;
        if clamped > 1 {
            cfg.evaluator.exclusive_benchmark = false;
        }
    }
    if let Some(d) = &args.state_dir {
        cfg.state_dir = d.clone();
    } else if let Some(o) = &args.output {
        cfg.state_dir = o.clone();
    }
    if let Some(t) = args.target_score {
        cfg.target_score = Some(t);
    }
    if let Some(b) = args.max_budget_usd {
        cfg.max_cost_usd = Some(b);
    }
    if let Some(toks) = args.max_total_tokens {
        cfg.max_total_tokens = Some(toks);
    }
    if let Some(sb) = args.sandbox {
        cfg.evaluator.sandbox_mode = sb.into();
    }
    if let Some(img) = &args.docker_image {
        cfg.evaluator.docker_image = Some(img.clone());
    }
    if let Some(mf) = &args.makefun_manifest {
        cfg.evaluator.makefun_manifest = Some(mf.clone());
    }
    if !args.candidate_files.is_empty() {
        cfg.candidate_paths = args.candidate_files.clone();
    }
    if let Some(raw_args) = &args.evaluator_args {
        let parsed: Value =
            serde_json::from_str(raw_args).context("parsing --evaluator-args JSON")?;
        let Some(map) = parsed.as_object() else {
            bail!("--evaluator-args must be a JSON object");
        };
        for (k, v) in map {
            cfg.evaluator.evaluator_args.insert(k.clone(), v.clone());
        }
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
        let kinds: Vec<String> = primary_models
            .iter()
            .map(|m| {
                let k = args
                    .provider
                    .as_deref()
                    .and_then(|r| ProviderKind::parse_loose(r).ok())
                    .unwrap_or_else(|| infer_provider_kind_for(m, &cfg));
                format!("{}({k:?},w={:.2})", m.name, m.weight)
            })
            .collect();
        let effective_concurrency = if cfg.evaluator.exclusive_benchmark {
            1
        } else {
            cfg.evaluator.parallel_evaluations.max(1)
        };
        println!(
            "Dry run OK: preset={} models=[{}] llm_feedback={} target_score={:?} iterations={} concurrency={} effective_concurrency={} sandbox={:?} state_dir={} output_dir={}",
            cfg.preset,
            kinds.join(","),
            cfg.evaluator.use_llm_feedback,
            cfg.target_score,
            cfg.max_iterations,
            cfg.evaluator.parallel_evaluations,
            effective_concurrency,
            cfg.evaluator.sandbox_mode,
            cfg.state_dir.display(),
            export_dir.display()
        );
        return Ok(());
    }

    let pricing = PricingTable::built_in();
    let opened_resume = if args.resume {
        let run_id = resolve_resume_run_id(&cfg, args.run_id.as_deref())?;
        let opened = if let Some(ref db_path) = cfg.database.db_path {
            EngineHandle::open_run_with_db(&cfg.state_dir, db_path, run_id).await?
        } else {
            EngineHandle::open_run(&cfg.state_dir, run_id).await?
        };
        let overrides = ResumeConfigOverrides {
            max_iterations: args.iterations.map(|n| n.max(1)),
            target_score: args.target_score,
            early_stopping_patience: args.config.as_ref().and(cfg.early_stopping_patience),
            max_code_length: args.config.as_ref().map(|_| cfg.prompt.max_code_length),
            guard_metrics: args
                .config
                .as_ref()
                .filter(|_| !cfg.evaluator.guard_metrics.is_empty())
                .map(|_| cfg.evaluator.guard_metrics.clone()),
            enforce_change_manifest: args.enforce_change_manifest.then_some(true),
        };
        let eff_cfg = opened.apply_resume_overrides(overrides).await?;
        cfg.max_iterations = eff_cfg.max_iterations;
        cfg.target_score = eff_cfg.target_score;
        cfg.early_stopping_patience = eff_cfg.early_stopping_patience;
        cfg.prompt.max_code_length = eff_cfg.prompt.max_code_length;
        cfg.evaluator.guard_metrics = eff_cfg.evaluator.guard_metrics;
        cfg.metrology.enforce_change_manifest = eff_cfg.metrology.enforce_change_manifest;
        Some(opened)
    } else {
        None
    };
    let (persisted_max_tokens, persisted_max_usd) = match &opened_resume {
        Some(opened) => opened.persisted_budget_limits().await,
        None => (None, None),
    };
    let max_total_tokens = args
        .max_total_tokens
        .or(cfg.max_total_tokens)
        .or(persisted_max_tokens);
    let max_budget_usd = args
        .max_budget_usd
        .or(cfg.max_cost_usd)
        .or(persisted_max_usd);
    let budget = BudgetGuard::new(BudgetLimits {
        max_total_tokens,
        max_budget_usd,
        max_ai_credits: None,
    });
    if let Some(opened) = &opened_resume {
        let (spent_tokens, spent_usd) = opened.persisted_budget_usage().await;
        budget.seed_spent(spent_tokens, spent_usd, 0.0);
    }
    let (primary_provider, _) = build_provider_pool(
        &primary_models,
        &cfg,
        &args,
        &pricing,
        &budget,
        cfg.random_seed,
    )?;
    let sampler = PromptSampler::new(
        &cfg.prompt,
        cfg.database.feature_dimensions.clone(),
        cfg.random_seed,
    );
    let refl_mode = match cfg.preset {
        Preset::Breakthrough => MetaReflectionMode::ReEvoContrastive,
        Preset::Adaptive | Preset::MicroKernel | Preset::Portfolio => {
            MetaReflectionMode::Shinka3Stage
        }
    };
    let reflector = Arc::new(LlmMetaReflector::new(
        primary_provider.clone(),
        &primary_model_name,
        refl_mode,
        5,
    ));
    let evolver = Arc::new(LlmStrategyEvolver::new(
        primary_provider.clone(),
        &primary_model_name,
    ));
    let mutator: Arc<dyn Mutator> = Arc::new(LlmVariationOperator::new(
        primary_provider,
        sampler,
        cfg.prompt.clone(),
        &primary_model_name,
    ));

    let engine = match opened_resume {
        Some(opened) => opened,
        None => EngineHandle::init_run(cfg.clone()).await?,
    };
    let ui_task = args.with_ui.then(|| {
        let ui_state = brachis_ui::UiState::from_persistence(engine.persistence())
            .with_default_run_id(Some(engine.run_id().as_str().to_owned()));
        let bind = args.ui_bind.clone();
        tracing::info!(bind = %bind, "launching embedded brachis-ui dashboard");
        tokio::spawn(async move {
            if let Err(e) = brachis_ui::serve(ui_state, &bind).await {
                tracing::error!(error = %e, "embedded brachis-ui server exited with error");
            }
        })
    });

    let base_eval = build_cli_base_evaluator(&cfg)?;
    if cfg.evaluator.use_llm_feedback {
        let (_, judge_ensemble) = build_provider_pool(
            &eval_models,
            &cfg,
            &args,
            &pricing,
            &budget,
            cfg.random_seed.wrapping_add(1),
        )?;
        let judge = Arc::new(ProviderLlmJudge::from_configs(
            judge_ensemble,
            &cfg.prompt,
            &cfg.evaluator,
        ));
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
        engine.set_evaluator(base_eval).await;
    }

    let embedder = build_optional_embedder(&cfg, &primary_models, &pricing, &budget);
    let sim_thr = cfg.database.similarity_threshold.unwrap_or(0.98) as f32;
    let novelty_filter = Arc::new(NoveltyFilter::new(embedder, None, sim_thr, sim_thr));

    if !args.resume
        && engine.status().await?.total_evaluations == 0
        && let Some(seed) = load_seed_proposal(&cfg)?
    {
        let mut seed_sources = seed.candidate_files.clone();
        if seed_sources.is_empty() && !seed.proposed_code.is_empty() {
            let key = seed
                .entrypoint_path
                .clone()
                .unwrap_or_else(|| "candidate.py".to_owned());
            seed_sources.insert(key, seed.proposed_code.clone());
        }
        let commit = engine.evaluate_and_commit(seed, None).await?;
        let incumbent_steady_ms = commit
            .report
            .measurements
            .runtime_ms
            .filter(|ms| ms.is_finite() && *ms > 0.0)
            .or_else(|| {
                (commit.report.duration_ms > 0).then_some(commit.report.duration_ms as f64)
            });
        let req = ProfileTaskRequest {
            source_files: seed_sources,
            incumbent_steady_ms,
            ..ProfileTaskRequest::default()
        };
        if let Err(err) = engine.profile_task(req).await {
            tracing::warn!(error = %err, "seed profile_task anchoring failed");
        }
    }
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            tracing::warn!("Ctrl-C received; flushing SQLite/JSONL checkpoint");
            if let Err(err) = shutdown_tx.send(true) {
                tracing::debug!(error = %err, "shutdown channel already closed");
            }
        }
    });
    let stats = AutonomousRunner::run_engine(
        engine.clone(),
        EngineRunOptions {
            mutator,
            reflector: Some(reflector),
            evolver: Some(evolver),
            novelty: Some(novelty_filter),
            budget,
        },
        &cfg,
        shutdown_rx,
    )
    .await?;
    if let Some(task) = ui_task {
        task.abort();
    }
    engine.export_best_files(&export_dir).await?;
    engine.checkpoint().await?;
    let s = engine.status().await?;
    let hard_stops = HardStopState::load(
        &cfg.state_dir
            .join("runs")
            .join(sanitize_segment(s.run_id.as_str())),
    );
    let halt_suffix = hard_stops
        .halt_reason
        .as_deref()
        .map(|r| format!(" halt_reason=\"{r}\""))
        .unwrap_or_default();
    eprintln!(
        "Run {} finished: iter={}/{} evals={} accepted={} best={:?} cost=${:.4} (basis={} unknown_cost_calls={}){halt_suffix} best_dir={}",
        s.run_id,
        s.iteration,
        s.max_iterations,
        s.total_evaluations,
        s.accepted_count,
        s.best_score,
        stats.spent_usd,
        stats.cost_basis.as_str(),
        stats.unknown_cost_calls,
        export_dir.join("best").display()
    );
    print_json(&serde_json::json!({
        "run_id": s.run_id, "iteration": s.iteration, "max_iterations": s.max_iterations,
        "total_evaluations": s.total_evaluations, "accepted_count": s.accepted_count, "rejected_count": s.rejected_count,
        "best_score": s.best_score, "best_candidate_id": s.best_candidate_id,
        "spent_tokens": stats.spent_tokens, "spent_usd": stats.spent_usd,
        "unknown_cost_calls": stats.unknown_cost_calls, "cost_basis": stats.cost_basis,
        "stopped_by_budget": stats.stopped_by_budget, "stopped_by_signal": stats.stopped_by_signal,
        "halted": hard_stops.halted, "halt_reason": hard_stops.halt_reason,
        "output_dir": export_dir,
    }))
}

fn load_config(args: &RunArgs) -> Result<EvolutionConfig> {
    let preset_override = args
        .preset
        .as_deref()
        .map(|p| {
            p.parse::<Preset>()
                .with_context(|| format!("invalid preset '{p}'"))
        })
        .transpose()?;
    if let Some(p) = &args.config {
        return EvolutionConfig::from_file_with_preset_override(p, preset_override)
            .with_context(|| format!("loading config {}", p.display()));
    }
    let default_toml = PathBuf::from("brachis.toml");
    if default_toml.exists() {
        return EvolutionConfig::from_file_with_preset_override(&default_toml, preset_override)
            .with_context(|| format!("loading config {}", default_toml.display()));
    }
    let legacy_toml = PathBuf::from("evolve.toml");
    if legacy_toml.exists() {
        return EvolutionConfig::from_file_with_preset_override(&legacy_toml, preset_override)
            .with_context(|| format!("loading config {}", legacy_toml.display()));
    }
    let mut cfg = EvolutionConfig::default();
    cfg.apply_preset(preset_override.unwrap_or(Preset::Adaptive));
    Ok(cfg)
}

fn resolve_resume_run_id(cfg: &EvolutionConfig, explicit: Option<&str>) -> Result<RunId> {
    if let Some(slug) = explicit {
        return Ok(RunId::from_slug(slug));
    }
    let (_, rec) = if let Some(ref db_path) = cfg.database.db_path {
        open_sqlite_run_at(db_path, None)
    } else {
        open_sqlite_run(&cfg.state_dir, None)
    }
    .context("no persisted run found in SQLite DB to resume")?;
    Ok(rec.id)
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
        name: brachis_llm::DEFAULT_FAST_MODEL.to_owned(),
        weight: 1.0,
        provider: Some("gemini".to_owned()),
        api_base: cfg
            .llm
            .api_base
            .clone()
            .or_else(|| Some(brachis_llm::DEFAULT_GEMINI_API_BASE.to_owned())),
        api_key_env: cfg
            .llm
            .api_key_env
            .clone()
            .or_else(|| Some(brachis_llm::DEFAULT_GEMINI_API_KEY_ENV.to_owned())),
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
        models = brachis_llm::default_gemini_model_pool();
    }
    for m in &mut models {
        if m.name.is_empty() || m.name == "default" {
            m.name = brachis_llm::DEFAULT_FAST_MODEL.to_owned();
        }
        let kind = args
            .provider
            .as_deref()
            .and_then(|r| ProviderKind::parse_loose(r).ok())
            .unwrap_or_else(|| infer_provider_kind_for(m, cfg));
        m.api_base = args
            .api_base
            .clone()
            .or(m.api_base.clone())
            .or_else(|| cfg.llm.api_base.clone())
            .or_else(|| kind.default_api_base().map(str::to_owned));
        m.api_key_env = m
            .api_key_env
            .clone()
            .or_else(|| cfg.llm.api_key_env.clone())
            .or_else(|| match kind {
                ProviderKind::Gemini => Some(brachis_llm::DEFAULT_GEMINI_API_KEY_ENV.to_owned()),
                ProviderKind::OpenAi | ProviderKind::OpenAiResponses => {
                    Some("OPENAI_API_KEY".to_owned())
                }
                ProviderKind::DeepSeek => Some("DEEPSEEK_API_KEY".to_owned()),
                ProviderKind::OpenRouter => Some("OPENROUTER_API_KEY".to_owned()),
                ProviderKind::Anthropic => Some("ANTHROPIC_API_KEY".to_owned()),
                _ => None,
            });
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
        if let Some(ref at) = m.api_type {
            extra.insert("api_type".to_owned(), Value::String(at.clone()));
        }
        if let Some(ref eff) = m.reasoning_effort {
            extra.insert("effort".to_owned(), Value::String(eff.clone()));
        }
        if let Some(mb) = m.max_budget_usd {
            extra.insert("max_budget_usd".to_owned(), serde_json::json!(mb));
        }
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
    let primary: Arc<dyn LlmProvider> = if members.len() > 1 {
        ensemble.clone()
    } else {
        members[0].0.clone()
    };
    Ok((primary, ensemble))
}

fn resolve_program_suffix(cfg: &EvolutionConfig) -> String {
    if let Some(ext) = cfg
        .file_suffix
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return if ext.starts_with('.') {
            ext.to_owned()
        } else {
            format!(".{ext}")
        };
    }
    if let Some(ext) = cfg
        .initial_program
        .as_ref()
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .filter(|s| !s.is_empty())
    {
        return format!(".{ext}");
    }
    match cfg
        .language
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("rust" | "rs") => ".rs".to_owned(),
        Some("javascript" | "js") => ".js".to_owned(),
        Some("typescript" | "ts") => ".ts".to_owned(),
        Some("cpp" | "c++" | "cc") => ".cpp".to_owned(),
        Some("c") => ".c".to_owned(),
        Some("go") => ".go".to_owned(),
        _ => ".py".to_owned(),
    }
}

/// Selects the unified CLI base evaluator shared identically whether `--use-llm-feedback` is enabled or disabled.
fn build_cli_base_evaluator(cfg: &EvolutionConfig) -> Result<Arc<dyn EvalPipeline>> {
    let has_py_bridge = cfg
        .evaluator_file
        .as_ref()
        .is_some_and(|p| p.extension().and_then(|e| e.to_str()) == Some("py"));
    if cfg.evaluator.makefun_manifest.is_some()
        || cfg.evaluator.sandbox_mode == SandboxMode::Docker
        || has_py_bridge
    {
        if let Some(eval) = build_default_evaluator(cfg) {
            return Ok(eval);
        }
        if cfg.evaluator.sandbox_mode == SandboxMode::Docker {
            bail!("--sandbox docker requires evaluator.command or evaluator_file");
        }
    }
    let command = cfg
        .evaluator
        .command
        .clone()
        .unwrap_or_else(|| "echo '{\"combined_score\": 0.0}'".to_owned());
    Ok(Arc::new(ShellEvaluator::from_config_with_suffix(
        command,
        &cfg.evaluator,
        resolve_program_suffix(cfg),
    )))
}

fn build_optional_embedder(
    cfg: &EvolutionConfig,
    models: &[ModelEndpointConfig],
    pricing: &PricingTable,
    budget: &BudgetGuard,
) -> Option<Arc<dyn EmbeddingProvider>> {
    let emb_model = cfg
        .database
        .embedding_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let primary = models.first()?;
    let api_key = primary
        .api_key_env
        .as_deref()
        .and_then(|k| std::env::var(k).ok())
        .or_else(|| std::env::var("OPENAI_API_KEY").ok())?;
    let base_url = primary
        .api_base
        .clone()
        .or_else(|| cfg.llm.api_base.clone())
        .unwrap_or_else(|| "https://api.openai.com/v1".to_owned());
    let mut ocfg = OpenAiConfig::for_kind(ProviderKind::OpenAi, primary.name.clone());
    ocfg.api_base = base_url;
    ocfg.api_key = Some(api_key);
    ocfg.embedding_model = Some(emb_model.to_owned());
    ocfg.pricing = pricing.clone();
    ocfg.budget = budget.clone();
    match OpenAiProvider::new(ocfg) {
        Ok(prov) => Some(Arc::new(prov)),
        Err(err) => {
            tracing::warn!(error = %err, embedding_model = emb_model, "failed initializing embedding provider; falling back to local edit similarity");
            None
        }
    }
}

fn workspace_relative_key(ws_raw: &Path, ws_canon: &Path, raw: &Path, full: &Path) -> String {
    let full_canon = fs::canonicalize(full).unwrap_or_else(|_| full.to_path_buf());
    let rel = full_canon
        .strip_prefix(ws_canon)
        .ok()
        .or_else(|| full.strip_prefix(ws_raw).ok())
        .or_else(|| (!raw.is_absolute()).then_some(raw))
        .or_else(|| full.file_name().map(Path::new))
        .unwrap_or(raw);
    let mut normalized = rel.to_string_lossy().replace('\\', "/");
    while let Some(stripped) = normalized.strip_prefix("./") {
        normalized = stripped.to_owned();
    }
    normalized
}

fn ensure_contained_in_workspace(ws_canon: &Path, full: &Path, label: &str) -> Result<PathBuf> {
    let meta = fs::symlink_metadata(full)
        .with_context(|| format!("{label} not found: {}", full.display()))?;
    let is_symlink = meta.file_type().is_symlink();
    let canon = fs::canonicalize(full).with_context(|| {
        if is_symlink {
            format!("resolving symlink target for {label} {}", full.display())
        } else {
            format!("canonicalizing {label} {}", full.display())
        }
    })?;
    if !canon.starts_with(ws_canon) {
        if is_symlink {
            bail!(
                "{label} symlink '{}' escapes workspace_dir '{}' (target: '{}')",
                full.display(),
                ws_canon.display(),
                canon.display()
            );
        }
        bail!(
            "{label} '{}' escapes workspace_dir '{}' (resolved: '{}')",
            full.display(),
            ws_canon.display(),
            canon.display()
        );
    }
    Ok(canon)
}

fn load_seed_proposal(cfg: &EvolutionConfig) -> Result<Option<Proposal>> {
    let mut candidate_files = BTreeMap::new();
    let mut entrypoint_path: Option<String> = None;
    let ws_canon =
        fs::canonicalize(&cfg.workspace_dir).unwrap_or_else(|_| cfg.workspace_dir.clone());

    if !cfg.candidate_paths.is_empty() {
        for raw_path in &cfg.candidate_paths {
            let full = if raw_path.is_absolute() {
                raw_path.clone()
            } else {
                cfg.workspace_dir.join(raw_path)
            };
            let canon = ensure_contained_in_workspace(&ws_canon, &full, "candidate file")?;
            let rel = workspace_relative_key(&cfg.workspace_dir, &ws_canon, raw_path, &canon);
            let content = fs::read_to_string(&canon)
                .with_context(|| format!("reading candidate file {}", full.display()))?;
            if entrypoint_path.is_none() {
                entrypoint_path = Some(rel.clone());
            }
            candidate_files.insert(rel, content);
        }
    }

    let proposed_code = if let Some(init_path) = &cfg.initial_program {
        let full_init = if init_path.is_absolute() {
            init_path.clone()
        } else {
            let ws_joined = cfg.workspace_dir.join(init_path);
            if fs::symlink_metadata(&ws_joined).is_ok() || !init_path.exists() {
                ws_joined
            } else {
                init_path.clone()
            }
        };
        let has_entry = fs::symlink_metadata(&full_init).is_ok();
        if has_entry {
            let should_contain = !init_path.is_absolute()
                || full_init.starts_with(&cfg.workspace_dir)
                || full_init.starts_with(&ws_canon);
            let read_path = if should_contain {
                ensure_contained_in_workspace(&ws_canon, &full_init, "initial program")?
            } else {
                full_init.clone()
            };
            let content = fs::read_to_string(&read_path)
                .with_context(|| format!("reading initial program {}", full_init.display()))?;
            let rel = workspace_relative_key(&cfg.workspace_dir, &ws_canon, init_path, &read_path);
            if !candidate_files.is_empty() {
                candidate_files
                    .entry(rel.clone())
                    .or_insert_with(|| content.clone());
                entrypoint_path = Some(rel);
            }
            content
        } else if let Some(ref ep) = entrypoint_path
            && let Some(content) = candidate_files.get(ep)
        {
            content.clone()
        } else {
            return Ok(None);
        }
    } else if let Some(ref ep) = entrypoint_path
        && let Some(content) = candidate_files.get(ep)
    {
        content.clone()
    } else {
        return Ok(None);
    };

    Ok(Some(Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Seed,
        proposed_code,
        diff_patch: None,
        rationale: Some("initial seed baseline".to_owned()),
        thought: None,
        model: None,
        cost_usd: Some(0.0),
        latency_ms: Some(0),
        tpe_trial: None,
        candidate_files,
        entrypoint_path,
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use brachis_core::{
        EvalEvidence, EvalReport, EvalStatus, EvalTier, EvaluatorConfig, IntegrityChecks,
        MeasurementTensor, SandboxHandle,
    };
    use chrono::Utc;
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
            "gemini-2.5-pro",
            "--secondary-model",
            "gemini-2.5-flash",
            "--evaluator-args",
            r#"{"dataset":"mini"}"#,
        ])
        .expect("parse args");
        assert_eq!(
            parsed.run.initial_program,
            Some(PathBuf::from("initial_program.py"))
        );
        assert_eq!(
            parsed.run.evaluator_file,
            Some(PathBuf::from("evaluator.py"))
        );
        assert_eq!(parsed.run.output, Some(PathBuf::from("out_dir")));
        assert_eq!(parsed.run.target_score, Some(0.95));
        assert_eq!(parsed.run.primary_model.as_deref(), Some("gemini-2.5-pro"));
        assert_eq!(
            parsed.run.secondary_model.as_deref(),
            Some("gemini-2.5-flash")
        );
        assert_eq!(
            parsed.run.evaluator_args.as_deref(),
            Some(r#"{"dataset":"mini"}"#)
        );
    }

    #[tokio::test]
    async fn n4_h4_seed_canonical_paths_and_shell_evaluator_full_telemetry() {
        let dir = std::env::temp_dir().join(format!("brachis-cli-rem-{}", uuid::Uuid::now_v7()));
        fs::create_dir_all(dir.join("pkg")).unwrap();
        let main_abs = dir.join("pkg").join("main.py");
        let helper_abs = dir.join("pkg").join("helper.py");
        fs::write(&main_abs, "def solve(): return 1\n").unwrap();
        fs::write(&helper_abs, "def helper(): return 2\n").unwrap();

        // N4: Absolute paths inside workspace_dir produce clean workspace-relative keys.
        let cfg = EvolutionConfig {
            workspace_dir: dir.clone(),
            initial_program: Some(main_abs.clone()),
            candidate_paths: vec![main_abs, helper_abs],
            ..EvolutionConfig::default()
        };
        let seed = load_seed_proposal(&cfg)
            .expect("load seed")
            .expect("some seed");
        assert!(seed.candidate_files.contains_key("pkg/main.py"));
        assert!(seed.candidate_files.contains_key("pkg/helper.py"));
        assert_eq!(seed.entrypoint_path.as_deref(), Some("pkg/main.py"));

        // H4: ShellEvaluator preserves telemetry fields and honors TrustedHost sandbox.
        let ev = ShellEvaluator::from_config(
            r#"echo '{"combined_score":4.5,"per_task_scores":{"t1":4.5},"phase_breakdown_ms":{"compile":0.5,"solve":4.0},"compile_tax_ms":0.5,"sample_stats":{"combined_score":[4.4,4.5,4.6]},"cost_usd":0.02,"null_model_delta":0.01,"trace_summary":"ok"}'"#
                .to_owned(),
            &EvaluatorConfig {
                timeout_secs: 5,
                enable_artifacts: true,
                sandbox_mode: SandboxMode::TrustedHost,
                ..EvaluatorConfig::default()
            },
        );
        let sb = SandboxHandle {
            id: "sb".to_owned(),
            worktree_path: dir.clone(),
            branch: None,
            base_oid: brachis_core::GitOid::new("HEAD"),
            created_at: Utc::now(),
        };
        let rep = ev.evaluate(&seed, &sb, EvalTier::Full).await.unwrap();
        assert_eq!(rep.primary_score, Some(4.5));
        assert_eq!(rep.measurements.per_task_scores.get("t1"), Some(&4.5));
        assert_eq!(rep.measurements.phase_breakdown_ms.get("solve"), Some(&4.0));
        assert_eq!(rep.measurements.compile_tax_ms, Some(0.5));
        assert_eq!(
            rep.measurements
                .sample_stats
                .get("combined_score")
                .map(|s| s.count),
            Some(3)
        );
        assert_eq!(rep.measurements.cost_usd, Some(0.02));
        assert_eq!(rep.integrity.null_model_delta, Some(0.01));
        assert_eq!(rep.evidence.trace_summary.as_deref(), Some("ok"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn final_signoff_medium1_llm_feedback_base_evaluator_parity() {
        let dir = std::env::temp_dir().join(format!(
            "brachis-cli-med1-parity-{}",
            uuid::Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&dir).unwrap();
        let script = dir.join("eval.sh");
        // ShellEvaluator passes EVOLVE_CANDIDATE_PATH; JsonProtocolEvaluator would NOT set it.
        fs::write(
            &script,
            "#!/bin/sh\nset -eu\nif [ -z \"${EVOLVE_CANDIDATE_PATH:-}\" ]; then exit 42; fi\necho '{\n  \"status\": \"passed\",\n  \"combined_score\": 3.25\n}'\n",
        )
        .unwrap();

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
            ticket_id: None,
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };
        let sb = SandboxHandle {
            id: "sb".into(),
            worktree_path: dir.clone(),
            branch: None,
            base_oid: brachis_core::GitOid::new("HEAD"),
            created_at: Utc::now(),
        };

        for use_llm_feedback in [false, true] {
            let mut cfg = EvolutionConfig {
                workspace_dir: dir.clone(),
                state_dir: dir.join("state"),
                language: Some("python".into()),
                ..EvolutionConfig::default()
            };
            cfg.evaluator.command = Some(format!("sh {}", script.display()));
            cfg.evaluator.sandbox_mode = SandboxMode::TrustedHost;
            cfg.evaluator.use_llm_feedback = use_llm_feedback;
            let eval = build_cli_base_evaluator(&cfg).expect("build base evaluator");
            let rep = eval
                .evaluate(&prop, &sb, EvalTier::Full)
                .await
                .expect("evaluate");
            assert_eq!(
                rep.status,
                EvalStatus::Passed,
                "use_llm_feedback={use_llm_feedback} diverged evaluator dispatch: {rep:?}"
            );
            assert_eq!(rep.primary_score, Some(3.25));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn final_signoff_medium3_resume_seeds_budget_guard_from_persisted_usage() {
        let dir = std::env::temp_dir().join(format!(
            "brachis-cli-med3-budget-{}",
            uuid::Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&dir).unwrap();
        let cfg = EvolutionConfig {
            workspace_dir: dir.clone(),
            state_dir: dir.clone(),
            run_name: Some("med3-budget-resume".into()),
            max_cost_usd: Some(1.0),
            max_total_tokens: Some(1000),
            ..EvolutionConfig::default()
        };
        let engine = EngineHandle::init_run(cfg.clone()).await.expect("init");
        let prop = Proposal {
            id: CandidateId::new(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Seed,
            proposed_code: "def solve(): return 1\n".into(),
            diff_patch: None,
            rationale: Some("seed".into()),
            thought: None,
            model: None,
            cost_usd: Some(0.85),
            latency_ms: Some(10),
            tpe_trial: None,
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
            paradigm: None,
            search_mode: None,
            ticket_id: None,
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: Some(900),
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };
        let rep = EvalReport {
            candidate_id: prop.id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(1.0),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([("combined_score".into(), 1.0)]),
                cost_usd: Some(0.85),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 10,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        engine
            .evaluate_and_commit(prop, Some(rep))
            .await
            .expect("commit");
        let run_id = engine.run_id().clone();
        drop(engine);

        // Resume run and seed BudgetGuard identically to `brachis run --resume`.
        let reopened = EngineHandle::open_run(&dir, run_id).await.expect("reopen");
        let budget = BudgetGuard::new(BudgetLimits {
            max_total_tokens: cfg.max_total_tokens,
            max_budget_usd: cfg.max_cost_usd,
            max_ai_credits: None,
        });
        let (spent_tokens, spent_usd) = reopened.persisted_budget_usage().await;
        budget.seed_spent(spent_tokens, spent_usd, 0.0);

        let snap = budget.snapshot();
        assert_eq!(snap.spent_tokens, 900);
        assert!((snap.spent_usd - 0.85).abs() < 1e-6);
        assert!(
            budget.reserve(200, Some(0.05)).is_err(),
            "resumed BudgetGuard must reject token reservation exceeding remaining 100-token headroom"
        );
        assert!(
            budget.reserve(50, Some(0.20)).is_err(),
            "resumed BudgetGuard must reject USD reservation exceeding remaining $0.15 headroom"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_seed_proposal_rejects_candidate_escape_and_symlink_escape() {
        let base = std::env::temp_dir().join(format!(
            "brachis-cli-contain-{}",
            uuid::Uuid::now_v7().simple()
        ));
        let ws = base.join("ws");
        let outside = base.join("secret.py");
        fs::create_dir_all(&ws).unwrap();
        fs::write(&outside, "SECRET = 1\n").unwrap();
        fs::write(ws.join("ok.py"), "def solve(): return 1\n").unwrap();

        // 1. Relative traversal in candidate_paths rejected.
        let cfg_trav = EvolutionConfig {
            workspace_dir: ws.clone(),
            candidate_paths: vec![PathBuf::from("../secret.py")],
            ..EvolutionConfig::default()
        };
        assert!(load_seed_proposal(&cfg_trav).is_err());

        // 2. Absolute outside path in candidate_paths rejected.
        let cfg_abs = EvolutionConfig {
            workspace_dir: ws.clone(),
            candidate_paths: vec![outside.clone()],
            ..EvolutionConfig::default()
        };
        assert!(load_seed_proposal(&cfg_abs).is_err());

        // 3. Symlink inside workspace escaping outside rejected for both candidate_paths and initial_program.
        #[cfg(unix)]
        {
            let link = ws.join("escape.py");
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            let cfg_sym_cand = EvolutionConfig {
                workspace_dir: ws.clone(),
                candidate_paths: vec![PathBuf::from("escape.py")],
                ..EvolutionConfig::default()
            };
            let err_cand = load_seed_proposal(&cfg_sym_cand).unwrap_err();
            assert!(
                err_cand.to_string().contains("escapes workspace_dir"),
                "unexpected error: {err_cand}"
            );

            let cfg_sym_init = EvolutionConfig {
                workspace_dir: ws.clone(),
                initial_program: Some(PathBuf::from("escape.py")),
                ..EvolutionConfig::default()
            };
            let err_init = load_seed_proposal(&cfg_sym_init).unwrap_err();
            assert!(
                err_init.to_string().contains("escapes workspace_dir"),
                "unexpected error: {err_init}"
            );
        }

        let _ = fs::remove_dir_all(&base);
    }
}
