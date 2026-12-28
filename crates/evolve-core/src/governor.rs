//! Deterministic 8-step evolutionary governor (`Schedule -> Select -> Propose -> PreGate ->
//! Evaluate -> AcceptGate -> Commit -> MetaHooks`) and shared [`EngineHandle`] service API
//! used identically by `evolve-llm`, `evolve-mcp`, `evolve-ui`, and `evolve-cli`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use similar::TextDiff;
use tokio::sync::{Mutex, broadcast};

use crate::archive::{
    ArchiveViewConfig, CompositeArchiveIndex, EpsilonMode, FrontierType, LexicaseCase,
    MetricDirection, MigrationTopology, compute_code_size_metrics,
};
use crate::code::novelty::is_literal_only_diff;
use crate::code::{
    NoveltyIndex, code_sha256, enforce_evolve_blocks, has_evolve_blocks, merge_evolve_blocks,
    substitute_evolve_params,
};
use crate::config::{EvolutionConfig, Preset, SandboxMode};
use crate::eval::python_bridge::validate_candidate_rel_path;
use crate::error::{EvolveError, Result};
use crate::eval::{
    CompositeGate, DockerEvalConfig, DockerEvaluator, HardScalarRatchet, InfoClockEProcess,
    JsonProtocolEvaluator, MakefunConfig, MakefunRunner, NullModelAblationGate,
    PythonBridgeEvaluator, SandboxProfile, StatisticalPromoteGate, YardstickRegistry,
    is_failed_evaluation_map, parse_staged_json_hotspots, profile_python_script, py_spy_available,
};
use crate::model::{
    AdaptiveSignal, AdmitOutcome, ArmOutcome, CandidateId, CommitMeta, DiffReport, EvalEvidence,
    EvalReport, EvalStatus, EvalTier, EventSeq, GateDecision, GitOid, GlobalProgress,
    InsightSnapshot, IntegrityChecks, IslandId, IslandScope, LedgerEvent, MeasurementTensor,
    MigrationMove, ParadigmAttempt, PreGateVerdict, Program, Proposal, RunId, SandboxHandle,
    ScopePolicy, SearchMode, SelectionPlan, StrategyPolicy, TpeSpace, TpeTrial, VariationOpKind,
    WindowMetrics,
};
use crate::selection::{
    AdaEvolveController, AsymmetricUcb, BottleneckItem, DecayedMagnitudeUcb, FixedWeighted,
    ParadigmScheduler, ParentStrategyKind, RhaiPolicySandbox, SearchModeDirective, SpecialistPair,
    ThompsonSampler, UnifiedParentSelector, WindowMonitor, compute_amdahl_attribution,
    find_disjoint_specialist_pair,
};
use crate::storage::actor::{
    CandidateCommitBundle, PersistenceConfig, PersistenceEvent, PersistenceHandle,
};
use crate::storage::blobs::sanitize_segment;
use crate::storage::ledger::{ReplayState, event_kinds};
use crate::storage::sqlite::{
    BanditStateRow, CandidateQuery, InsightHistoryRow, IslandStateRow, MapEliteCellRow,
    MeasurementDetailRow, ParetoRow, RunRecord, StrategyHistoryRow,
};
use crate::traits::{
    AcceptanceGate, ArchiveIndex, ArmScheduler, EvalPipeline, ForensicLedger, GitOidRef,
    ParentSelector, VariationOperator, WorkspaceStore,
};
use crate::tuner::{ConstantTuner, TunerAlgorithm, TunerConfig};
use crate::workspace::{GitWorktreeConfig, GitWorktreeStore, check_scope_violations};

/// Default filename storing persistent circuit-breaker state per run.
pub const HARD_STOP_FILENAME: &str = ".evolution_state.json";
/// Maximum byte length emitted by [`EngineHandle::handoff_brief`].
pub const MAX_HANDOFF_BRIEF_BYTES: usize = 2560;

const EPROCESS_STATE_KEY: &str = "eprocess_state";
const SCHEDULER_STATE_KEY: &str = "island_scheduler";
const PARADIGM_SCHEDULER_KEY: &str = "paradigm_scheduler_state";
const PHASE_BREAKDOWN_KEY: &str = "phase_breakdown_state";
const FAST_PROXY_YARDSTICK: &str = "fast-proxy";

/// Multi-armed bandit family selected by a preset profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BanditKind {
    AsymmetricUcb,
    ThompsonSampler,
    FixedWeighted,
    DecayedMagnitudeUcb,
}

/// Complete algorithm wiring derived from one of the 12 [`Preset`] variants.
#[derive(Debug, Clone)]
pub struct PresetProfile {
    pub preset: Preset,
    pub archive_view: ArchiveViewConfig,
    pub parent_strategy: ParentStrategyKind,
    pub bandit_kind: BanditKind,
    pub default_op: VariationOpKind,
    pub strict_empty_scope: bool,
    pub enable_null_ablation_gate: bool,
    pub enable_window_monitor: bool,
    pub enable_adaevolve: bool,
    pub enable_yardstick: bool,
    pub use_eprocess_gate: bool,
    pub use_local_novelty: bool,
}

impl PresetProfile {
    /// Minimal base profile before applying preset-specific overrides.
    pub fn base(preset: Preset, cfg: &EvolutionConfig) -> Self {
        Self {
            preset,
            archive_view: ArchiveViewConfig {
                enable_map_elites: false,
                enable_pareto: false,
                frontier_type: FrontierType::Hybrid,
                enable_elite_archive: true,
                elite_capacity: cfg.database.archive_size,
                enable_mcts: false,
                migration_topology: MigrationTopology::OpenEvolveRing,
                seed: cfg.random_seed,
                ..ArchiveViewConfig::default()
            },
            parent_strategy: ParentStrategyKind::ThreeWayRatio {
                exploration_ratio: cfg.database.exploration_ratio,
                exploitation_ratio: cfg.database.exploitation_ratio,
            },
            bandit_kind: BanditKind::FixedWeighted,
            default_op: VariationOpKind::Diff,
            strict_empty_scope: false,
            enable_null_ablation_gate: false,
            enable_window_monitor: false,
            enable_adaevolve: false,
            enable_yardstick: false,
            use_eprocess_gate: false,
            use_local_novelty: true,
        }
    }
}

/// Maps any of the 12 [`Preset`] values (plus optional config overrides) to its component profile.
pub fn preset_profile(preset: Preset, cfg: &EvolutionConfig) -> PresetProfile {
    let mut p = PresetProfile::base(preset, cfg);
    match preset {
        Preset::Hybrid => {
            p.archive_view.enable_map_elites = true;
            p.archive_view.enable_pareto = true;
            p.parent_strategy = ParentStrategyKind::SigmoidMadWeighted { lambda: 1.0 };
            p.bandit_kind = BanditKind::AsymmetricUcb;
            p.enable_null_ablation_gate = true;
            p.enable_window_monitor = true;
            p.enable_adaevolve = true;
            p.enable_yardstick = true;
        }
        Preset::OpenEvolve => p.archive_view.enable_map_elites = true,
        Preset::Shinka => {
            p.archive_view.enable_map_elites = true;
            p.archive_view.migration_topology = MigrationTopology::ShinkaElitist { protect_island_best: true };
            p.parent_strategy = ParentStrategyKind::SigmoidMadWeighted { lambda: 1.0 };
            p.bandit_kind = BanditKind::AsymmetricUcb;
        }
        Preset::Gepa => {
            p.archive_view.enable_pareto = true;
            p.parent_strategy = ParentStrategyKind::ParetoFrequency;
            p.bandit_kind = BanditKind::ThompsonSampler;
            p.default_op = VariationOpKind::Reflection;
            p.use_local_novelty = false;
        }
        Preset::AdaEvolve => {
            p.archive_view.enable_map_elites = true;
            p.archive_view.migration_topology = MigrationTopology::AdaEvolveRing;
            p.parent_strategy = ParentStrategyKind::AdaLocal;
            p.bandit_kind = BanditKind::DecayedMagnitudeUcb;
            p.enable_adaevolve = true;
        }
        Preset::EvoX => {
            p.archive_view.enable_map_elites = true;
            p.archive_view.enable_pareto = true;
            p.archive_view.frontier_type = FrontierType::Objective;
            p.archive_view.migration_topology = MigrationTopology::AdaEvolveRing;
            p.parent_strategy = ParentStrategyKind::PowerLaw { alpha: 1.0 };
            p.bandit_kind = BanditKind::AsymmetricUcb;
            p.enable_window_monitor = true;
            p.enable_adaevolve = true;
        }
        Preset::SkyOpt => {
            p.archive_view.enable_map_elites = true;
            p.archive_view.enable_pareto = true;
            p.archive_view.frontier_type = FrontierType::Objective;
            p.archive_view.migration_topology = MigrationTopology::ShinkaElitist { protect_island_best: true };
            p.parent_strategy = ParentStrategyKind::PowerLaw { alpha: 1.0 };
            p.bandit_kind = BanditKind::AsymmetricUcb;
            p.enable_null_ablation_gate = true;
            p.enable_yardstick = true;
            p.use_eprocess_gate = true;
        }
        Preset::EoH => {
            p.parent_strategy = ParentStrategyKind::RankInverse { offset: 0.0 };
            p.default_op = VariationOpKind::E1Explore;
        }
        Preset::ReEvo => {
            p.parent_strategy = ParentStrategyKind::PairwiseContrast;
            p.default_op = VariationOpKind::ReEvoShort;
            p.use_local_novelty = false;
        }
        Preset::MctsAhd => {
            p.archive_view.enable_mcts = true;
            p.parent_strategy = ParentStrategyKind::NormUctLinearDecay {
                lambda_0: 0.1,
                alpha: 0.5,
                max_depth: 10,
                max_evals: cfg.max_iterations,
            };
            p.default_op = VariationOpKind::MctsExpand;
        }
        Preset::Autoresearch => {
            p.parent_strategy = ParentStrategyKind::ThreeWayRatio {
                exploration_ratio: 0.1,
                exploitation_ratio: 0.85,
            };
            p.use_local_novelty = false;
        }
        Preset::EvolutionKernel => {
            p.archive_view.enable_map_elites = true;
            p.archive_view.migration_topology = MigrationTopology::ShinkaElitist { protect_island_best: true };
            p.parent_strategy = ParentStrategyKind::ThreeWayRatio {
                exploration_ratio: 0.1,
                exploitation_ratio: 0.8,
            };
            p.bandit_kind = BanditKind::AsymmetricUcb;
            p.strict_empty_scope = true;
            p.enable_null_ablation_gate = true;
        }
    }
    if let Some(ref name) = cfg.database.parent_strategy {
        match name.trim().to_ascii_lowercase().as_str() {
            "lexicase" => {
                let cases = if cfg.database.lexicase_cases.is_empty() {
                    vec![LexicaseCase { metric: "combined_score".to_owned(), direction: MetricDirection::Max }]
                } else {
                    cfg.database.lexicase_cases.iter().map(|m| LexicaseCase { metric: m.clone(), direction: MetricDirection::Max }).collect()
                };
                p.parent_strategy = ParentStrategyKind::Lexicase { cases, epsilon_mode: EpsilonMode::Mad };
            }
            "pareto_frequency" | "pareto" => p.parent_strategy = ParentStrategyKind::ParetoFrequency,
            "sigmoid_mad" => p.parent_strategy = ParentStrategyKind::SigmoidMadWeighted { lambda: 1.0 },
            "power_law" => p.parent_strategy = ParentStrategyKind::PowerLaw { alpha: 1.0 },
            "ada_local" => p.parent_strategy = ParentStrategyKind::AdaLocal,
            "norm_uct" => {
                p.archive_view.enable_mcts = true;
                p.parent_strategy = ParentStrategyKind::NormUctLinearDecay {
                    lambda_0: 0.1,
                    alpha: 0.5,
                    max_depth: 10,
                    max_evals: cfg.max_iterations,
                };
            }
            "rank_inverse" => p.parent_strategy = ParentStrategyKind::RankInverse { offset: 0.0 },
            "pairwise_contrast" => p.parent_strategy = ParentStrategyKind::PairwiseContrast,
            "three_way" | "three_way_ratio" => {
                p.parent_strategy = ParentStrategyKind::ThreeWayRatio {
                    exploration_ratio: cfg.database.exploration_ratio,
                    exploitation_ratio: cfg.database.exploitation_ratio,
                };
            }
            _ => {}
        }
    }
    if !cfg.prompt.diff_based_evolution && p.default_op == VariationOpKind::Diff {
        p.default_op = VariationOpKind::FullRewrite;
    }
    p
}

mod exact_opt_f64 {
    use serde::{Deserialize, Deserializer, Serializer, de};

    pub fn serialize<S: Serializer>(val: &Option<f64>, ser: S) -> std::result::Result<S::Ok, S::Error> {
        match val {
            Some(v) => ser.serialize_str(&v.to_string()),
            None => ser.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> std::result::Result<Option<f64>, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Repr {
            Str(String),
            Num(f64),
        }
        match Option::<Repr>::deserialize(de)? {
            None => Ok(None),
            Some(Repr::Str(s)) => s.parse::<f64>().map(Some).map_err(de::Error::custom),
            Some(Repr::Num(n)) => Ok(Some(n)),
        }
    }
}

/// Persistent circuit-breaker state matching `evolution-kernel/hard_stops.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct HardStopState {
    pub iterations: u64,
    pub consecutive_failures: u64,
    #[serde(default, with = "exact_opt_f64")]
    pub plateau_best: Option<f64>,
    #[serde(default)]
    pub stagnation_steps: u64,
    pub total_usd: f64,
    pub total_tokens: u64,
    pub halted: bool,
    pub halt_reason: Option<String>,
}

impl HardStopState {
    /// Loads hard-stop state from `<run_dir>/.evolution_state.json`, returning defaults if absent.
    pub fn load(run_dir: &Path) -> Self {
        fs::read_to_string(run_dir.join(HARD_STOP_FILENAME))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    /// Atomically persists hard-stop state via temporary file + rename.
    pub fn save(&self, run_dir: &Path) -> Result<()> {
        fs::create_dir_all(run_dir).map_err(|e| EvolveError::io_path(run_dir, e))?;
        let target = run_dir.join(HARD_STOP_FILENAME);
        let tmp = run_dir.join(format!("{HARD_STOP_FILENAME}.tmp"));
        fs::write(&tmp, format!("{}\n", serde_json::to_string_pretty(self)?))
            .map_err(|e| EvolveError::io_path(&tmp, e))?;
        fs::rename(&tmp, &target).map_err(|e| EvolveError::io_path(&target, e))
    }

    fn check_limits(&self, max_iter: u64, max_cf: Option<u64>, max_usd: Option<f64>) -> Option<String> {
        if self.iterations >= max_iter {
            Some(format!("max_iterations reached ({max_iter})"))
        } else if let Some(cf) = max_cf && cf > 0 && self.consecutive_failures >= cf {
            Some(format!("max_consecutive_failures reached ({cf})"))
        } else if let Some(b) = max_usd && b > 0.0 && self.total_usd >= b {
            Some(format!("max_cost_usd reached ({b:.4})"))
        } else {
            None
        }
    }

    /// Checks whether another iteration is permitted under configured caps.
    pub fn precheck(&self, max_iterations: u64, max_consecutive_failures: Option<u64>, max_total_usd: Option<f64>) -> std::result::Result<(), String> {
        if self.halted {
            return Err(self.halt_reason.clone().unwrap_or_else(|| "run halted".to_owned()));
        }
        match self.check_limits(max_iterations, max_consecutive_failures, max_total_usd) {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    /// Records the result of one iteration and trips `halted` if any hard limit is reached.
    pub fn record_outcome(&mut self, accepted: bool, cost_usd: f64, tokens_used: u64, max_iterations: u64, max_consecutive_failures: Option<u64>, max_total_usd: Option<f64>) {
        self.iterations += 1;
        if cost_usd.is_finite() && cost_usd > 0.0 { self.total_usd += cost_usd; }
        self.total_tokens += tokens_used;
        self.consecutive_failures = if accepted { 0 } else { self.consecutive_failures + 1 };
        if let Some(reason) = self.check_limits(max_iterations, max_consecutive_failures, max_total_usd)
            && !self.halted
        {
            self.halted = true;
            self.halt_reason = Some(reason);
        }
    }
}

/// Assignment emitted by Steps 1–2 (`Schedule -> Select`) of the governor state machine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskTicket {
    pub run_id: RunId,
    pub iteration: u64,
    pub island_id: IslandId,
    pub selection: SelectionPlan,
    pub parent: Option<Program>,
    pub inspirations: Vec<Program>,
    pub adaptive_signal: AdaptiveSignal,
    pub insights: Option<InsightSnapshot>,
    pub recommended_tier: EvalTier,
    pub strategy_policy: Option<StrategyPolicy>,
    pub search_mode_directive: SearchModeDirective,
    pub bottleneck_attribution: Vec<BottleneckItem>,
    pub compile_tax_pct: Option<f64>,
    pub dead_ends: Vec<ParadigmAttempt>,
    pub specialist_pair: Option<SpecialistPair>,
    pub evox_needs_strategy_evolution: bool,
    pub ada_exploration_intensity: f64,
}

/// Complete outcome emitted by Steps 4–8 (`PreGate -> Evaluate -> AcceptGate -> Commit -> MetaHooks`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitResult {
    pub candidate_id: CandidateId,
    pub pre_gate: PreGateVerdict,
    pub report: EvalReport,
    pub decision: GateDecision,
    pub admit: Option<AdmitOutcome>,
    pub git_oid: Option<GitOid>,
    pub promoted: bool,
    pub migrations: Vec<MigrationMove>,
    pub progress: GlobalProgress,
}

#[derive(Default)]
struct WindowAccum {
    start_iter: u64,
    evals: u64,
    accepted: u64,
    rejected: u64,
    reward_sum: f64,
    cost_usd: f64,
}

/// Deterministic 8-step evolutionary governor unifying `core-algo` and `core-infra`.
pub struct Governor {
    pub config: EvolutionConfig,
    pub run_id: RunId,
    pub profile: PresetProfile,
    pub persistence: PersistenceHandle,
    pub workspace: Option<GitWorktreeStore>,
    pub archive: CompositeArchiveIndex,
    pub selector: UnifiedParentSelector,
    pub scheduler: Box<dyn ArmScheduler<IslandId>>,
    pub adaevolve: AdaEvolveController,
    pub window_monitor: WindowMonitor,
    pub yardstick: YardstickRegistry,
    pub novelty_index: NoveltyIndex,
    pub rhai_sandbox: RhaiPolicySandbox,
    pub eprocess: Option<InfoClockEProcess>,
    pub paradigm_scheduler: ParadigmScheduler,
    pub dead_ends: Vec<ParadigmAttempt>,
    pub active_phase_breakdown_ms: BTreeMap<String, f64>,
    pub active_compile_tax_ms: Option<f64>,
    pub hard_stops: HardStopState,
    pub strategy: StrategyPolicy,
    pub latest_insight: Option<InsightSnapshot>,
    pub progress: GlobalProgress,
    pub evaluator: Option<Arc<dyn EvalPipeline>>,
    pub accept_gate: Box<dyn AcceptanceGate>,
    created_at: DateTime<Utc>,
    git_accepted_oid: Option<GitOid>,
    win: WindowAccum,
}

impl Governor {
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        config: EvolutionConfig,
        run_id: RunId,
        persistence: PersistenceHandle,
        candidates: Vec<Program>,
        scheduler_state: Option<&serde_json::Value>,
        eprocess_state: Option<&serde_json::Value>,
        paradigm_state: Option<&serde_json::Value>,
        phase_state: Option<&serde_json::Value>,
        dead_ends: Vec<ParadigmAttempt>,
        latest_insight: Option<InsightSnapshot>,
        strategy: Option<StrategyPolicy>,
        hard_stops: HardStopState,
        progress_override: Option<GlobalProgress>,
        created_at: DateTime<Utc>,
        git_accepted_oid: Option<GitOid>,
    ) -> Result<Self> {
        let profile = preset_profile(config.preset, &config);
        let workspace = build_workspace_if_git(&config, &profile);
        let num_islands = config.database.num_islands.max(1);
        let mut archive = CompositeArchiveIndex::new(&config.database, profile.archive_view.clone());
        if let Some(me) = archive.map_elites.as_mut() {
            for (dim, &bins) in &config.database.feature_bins_per_dim {
                me.set_dimension_bins(dim.clone(), bins);
            }
        }
        let mut novelty_index = NoveltyIndex::default();
        for prog in candidates {
            novelty_index.insert(prog.id, &prog.code);
            let _ = archive.admit(prog);
        }
        let mut selector = UnifiedParentSelector::new(
            profile.parent_strategy.clone(),
            config.database.feature_dimensions.clone(),
            profile.default_op,
            config.prompt.num_diverse_programs,
            config.random_seed,
        )
        .with_elite_selection_ratio(config.database.elite_selection_ratio);
        selector.set_pareto_frequencies(archive.pareto_frequencies());

        let mut scheduler = build_scheduler(profile.bandit_kind, num_islands, config.random_seed)?;
        if let Some(st) = scheduler_state { let _ = scheduler.import_state(st); }
        let mut yardstick = YardstickRegistry::new();
        if profile.enable_yardstick {
            yardstick.register(FAST_PROXY_YARDSTICK, EvalTier::Fast, 0.5, 6);
        }
        let eprocess = profile.use_eprocess_gate.then(|| {
            let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
            if let Some(st) = eprocess_state {
                let t = st.get("t").and_then(|v| v.as_u64()).unwrap_or(0);
                let ev = st.get("e_value").and_then(|v| v.as_f64()).unwrap_or(1.0);
                ep.restore_state(t, ev);
            }
            ep
        });
        let paradigm_scheduler: ParadigmScheduler = paradigm_state
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let (mut active_phase_breakdown_ms, mut active_compile_tax_ms) = phase_state
            .and_then(|v| {
                let bd: BTreeMap<String, f64> = v
                    .get("phase_breakdown_ms")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_default();
                let tax = v.get("compile_tax_ms").and_then(serde_json::Value::as_f64);
                (!bd.is_empty() || tax.is_some()).then_some((bd, tax))
            })
            .unwrap_or_default();
        if active_phase_breakdown_ms.is_empty()
            && let Some(best) = progress_override
                .as_ref()
                .and_then(|pr| pr.best_candidate_id)
                .and_then(|id| archive.get(id))
                .or_else(|| archive.top_k(&IslandScope::Global, 1).into_iter().next())
            && let Some(ref rep) = best.eval_report
            && !rep.measurements.phase_breakdown_ms.is_empty()
        {
            active_phase_breakdown_ms = rep.measurements.phase_breakdown_ms.clone();
            active_compile_tax_ms = rep.measurements.compile_tax_ms;
        }
        let strategy = strategy.unwrap_or_else(|| StrategyPolicy {
            id: format!("{}-v1", config.preset),
            name: config.preset.to_string(),
            version: 1,
            prompt_template: None,
            operator_weights: BTreeMap::new(),
            exploration_coeff: 1.0,
            rhai_script: None,
            parameters: BTreeMap::new(),
            score: None,
        });
        let accept_gate = build_accept_gate(&profile);
        let evaluator = default_evaluator_from_config(&config);
        let progress = progress_override.unwrap_or_else(|| GlobalProgress {
            run_id: run_id.clone(),
            iteration: 0,
            max_iterations: config.max_iterations,
            total_evaluations: 0,
            accepted_count: 0,
            rejected_count: 0,
            best_score: None,
            best_candidate_id: None,
            baseline_score: None,
            stagnation_steps: 0,
            total_cost_usd: 0.0,
            islands: archive.populations(),
        });
        let seed = config.random_seed;
        Ok(Self {
            config, run_id, profile, persistence, workspace, archive, selector, scheduler,
            adaevolve: AdaEvolveController::new(num_islands, seed),
            window_monitor: WindowMonitor::new(10, 0.01),
            yardstick, novelty_index, rhai_sandbox: RhaiPolicySandbox::default(), eprocess,
            paradigm_scheduler, dead_ends, active_phase_breakdown_ms, active_compile_tax_ms,
            hard_stops, strategy, latest_insight, progress, evaluator, accept_gate,
            created_at, git_accepted_oid, win: WindowAccum::default(),
        })
    }

    /// Initializes a brand-new evolution run and persists initial metadata.
    pub async fn init_run(config: EvolutionConfig) -> Result<Self> {
        config.validate()?;
        let run_id = config.run_name.as_deref().filter(|s| !s.trim().is_empty()).map(RunId::from_slug).unwrap_or_default();
        let persistence = PersistenceHandle::spawn(PersistenceConfig::from_state_dir(&config.state_dir))?;
        let profile = preset_profile(config.preset, &config);
        let git_accepted_oid = build_workspace_if_git(&config, &profile).and_then(|ws| ws.ensure_accepted_ref().ok());
        let gov = Self::assemble(config, run_id.clone(), persistence, Vec::new(), None, None, None, None, Vec::new(), None, None, HardStopState::default(), None, Utc::now(), git_accepted_oid)?;
        gov.persistence.upsert_run(gov.to_run_record("running")).await?;
        gov.persistence.insert_strategy(run_id, gov.strategy.clone(), None).await?;
        gov.hard_stops.save(&gov.run_dir())?;
        Ok(gov)
    }

    /// Re-opens an existing persisted run via the unified [`Self::assemble`] path.
    pub async fn open_run(state_dir: impl AsRef<Path>, run_id: RunId) -> Result<Self> {
        let persistence = PersistenceHandle::spawn(PersistenceConfig::from_state_dir(state_dir.as_ref()))?;
        let record = persistence.get_run(run_id.clone()).await?.ok_or_else(|| EvolveError::NotFound(format!("run {run_id} not found")))?;
        let candidates = persistence.list_candidates(run_id.clone()).await?;
        let sched_state = persistence.get_bandit_state(run_id.clone(), SCHEDULER_STATE_KEY.to_owned()).await?;
        let eproc_state = persistence.get_bandit_state(run_id.clone(), EPROCESS_STATE_KEY.to_owned()).await?;
        let paradigm_state = persistence.get_bandit_state(run_id.clone(), PARADIGM_SCHEDULER_KEY.to_owned()).await?;
        let phase_state = persistence.get_bandit_state(run_id.clone(), PHASE_BREAKDOWN_KEY.to_owned()).await?;
        let dead_ends = persistence.list_dead_ends(run_id.clone(), 20).await.unwrap_or_default();
        let latest_insight = persistence.latest_insight(run_id.clone()).await?;
        let strategy = persistence.list_strategies(run_id.clone()).await?.pop().map(|r| r.policy);
        let run_dir = record.config.state_dir.join("runs").join(sanitize_segment(run_id.as_str()));
        let hard_stops = HardStopState::load(&run_dir);
        let progress = GlobalProgress {
            run_id: run_id.clone(), iteration: record.iteration, max_iterations: record.max_iterations,
            total_evaluations: record.total_evaluations, accepted_count: record.accepted_count,
            rejected_count: record.rejected_count, best_score: record.best_score,
            best_candidate_id: record.best_candidate_id, baseline_score: record.baseline_score,
            stagnation_steps: record.stagnation_steps, total_cost_usd: record.total_cost_usd, islands: Vec::new(),
        };
        let mut gov = Self::assemble(record.config, run_id, persistence, candidates, sched_state.as_ref(), eproc_state.as_ref(), paradigm_state.as_ref(), phase_state.as_ref(), dead_ends, latest_insight, strategy, hard_stops, Some(progress), record.created_at, record.git_accepted_oid)?;
        gov.progress.islands = gov.archive.populations();
        Ok(gov)
    }

    /// Returns the filesystem run directory under `state_dir`.
    pub fn run_dir(&self) -> PathBuf {
        self.config.state_dir.join("runs").join(sanitize_segment(self.run_id.as_str()))
    }

    /// Returns `true` when the sliding window monitor signals stagnation for EvoX meta-evolution.
    pub fn needs_strategy_evolution(&self) -> bool {
        self.window_monitor.is_stagnating()
    }

    /// Summarizes the current rolling evaluation window for EvoX policy evolution.
    pub fn current_window_metrics(&self) -> WindowMetrics {
        WindowMetrics {
            window_start: self.win.start_iter,
            window_end: self.progress.iteration,
            evaluations: self.win.evals,
            accepted: self.win.accepted,
            rejected: self.win.rejected,
            best_score: self.progress.best_score,
            score_delta: self.window_monitor.delta(),
            mean_reward: if self.win.evals > 0 { self.win.reward_sum / self.win.evals as f64 } else { 0.0 },
            cost_usd: self.win.cost_usd,
            diversity: None,
        }
    }

    /// Updates MCTS-AHD `ThoughtAlign` rationale on the node owning `candidate_id`.
    pub fn update_mcts_thought(&mut self, candidate_id: CandidateId, thought: &str) -> bool {
        self.selector.update_mcts_thought(candidate_id, thought)
    }

    /// Attempts a zero-LLM GEPA 3-way merge of two Pareto-frontier programs sharing a common ancestor.
    pub fn try_gepa_merge(&mut self) -> Option<Proposal> {
        let seed = self.config.random_seed.wrapping_add(self.progress.iteration);
        for (id1, id2, anc_id) in self.archive.pareto_merge_candidates() {
            let (Some(p1), Some(p2), Some(anc)) = (self.archive.get(id1), self.archive.get(id2), self.archive.get(anc_id)) else { continue; };
            let s1 = p1.eval_report.as_ref().and_then(|r| r.primary_score).or_else(|| p1.metrics.get("combined_score").copied()).unwrap_or(0.0);
            let s2 = p2.eval_report.as_ref().and_then(|r| r.primary_score).or_else(|| p2.metrics.get("combined_score").copied()).unwrap_or(0.0);
            if let Ok(Some(merged)) = merge_evolve_blocks(&anc.code, &p1.code, s1, &p2.code, s2, seed)
                && merged != p1.code && merged != p2.code
            {
                let mut metadata = BTreeMap::new();
                metadata.insert("merge_ancestor".to_owned(), serde_json::json!(anc_id));
                metadata.insert("zero_llm_merge".to_owned(), serde_json::json!(true));
                return Some(Proposal {
                    id: CandidateId::new(), parent_id: Some(id1), secondary_parent_ids: vec![id2, anc_id],
                    island_id: p1.island_id, variation_op: VariationOpKind::GepaMerge, proposed_code: merged,
                    diff_patch: None, rationale: Some(format!("GEPA 3-way block merge of {id1} + {id2} (ancestor {anc_id})")),
                    thought: None, model: Some("gepa-merge-3way".to_owned()), cost_usd: Some(0.0), latency_ms: Some(0),
                    tpe_trial: None, candidate_files: BTreeMap::new(), entrypoint_path: None, paradigm: None, search_mode: None, metadata,
                });
            }
        }
        None
    }

    /// Step 1 & Step 2 (`Schedule -> Select`): picks an island arm, evaluates any sandboxed Rhai policy,
    /// and selects parent + inspirations + variation operator.
    pub fn next_task(&mut self) -> Result<TaskTicket> {
        self.next_task_for_island(None)
    }

    /// Step 1 & Step 2 targeting an explicit `island` when supplied (else bandit-selected).
    pub fn next_task_for_island(&mut self, island: Option<IslandId>) -> Result<TaskTicket> {
        self.hard_stops
            .precheck(self.config.max_iterations, None, self.config.max_cost_usd)
            .map_err(EvolveError::InvalidState)?;
        let num_islands = self.archive.islands.islands.len().max(1);
        let island_id = match island {
            Some(req) if req.index() < num_islands => req,
            Some(req) => {
                return Err(EvolveError::Validation(format!(
                    "island {} out of range (num_islands={num_islands})",
                    req.index()
                )));
            }
            None => {
                let available: Vec<IslandId> = (0..num_islands).map(IslandId::new).collect();
                let signal = self.current_signal(None);
                self.scheduler.select_arm(&available, &signal)?
            }
        };
        let mut island_signal = self.current_signal(Some(island_id));
        let mut policy_copy = self.strategy.clone();
        let mut rhai_weights = None;

        if let Some(ref script) = self.strategy.rhai_script {
            let window = self.current_window_metrics();
            match self.rhai_sandbox.evaluate_policy(script, &island_signal, &window) {
                Ok(res) => {
                    island_signal.exploration_temperature = (island_signal.exploration_temperature * res.exploration_coeff).clamp(0.01, 5.0);
                    island_signal.migration_urgency = res.migration_urgency.clamp(0.0, 1.0);
                    policy_copy.exploration_coeff = res.exploration_coeff;
                    if !res.operator_weights.is_empty() { rhai_weights = Some(res.operator_weights); }
                }
                Err(err) => tracing::warn!("rhai policy fallback after error: {err}"),
            }
        }

        self.selector.set_pareto_frequencies(self.archive.pareto_frequencies());
        let mut selection = self.selector.select(&self.archive, island_id, &island_signal)?;
        if let Some(w) = rhai_weights && let Ok(v) = serde_json::to_value(w) {
            selection.prompt_context.insert("operator_weights".to_owned(), v);
        }
        let parent = selection.parent_id.and_then(|id| self.archive.get(id).cloned());
        let inspirations = selection.inspirations.iter().filter_map(|id| self.archive.get(*id).cloned()).collect();
        let recommended_tier = self.recommended_tier();
        let specialist_pair = self.find_specialist_pair();
        let (bottleneck_attribution, compile_tax_pct) = compute_amdahl_attribution(
            &self.active_phase_breakdown_ms,
            self.active_compile_tax_ms,
        );
        let search_mode_directive = self.paradigm_scheduler.select_mode(
            self.progress.best_score,
            !self.active_phase_breakdown_ms.is_empty(),
            &self.active_phase_breakdown_ms,
            specialist_pair.clone(),
            None,
        );
        let evox_needs_strategy_evolution = self.needs_strategy_evolution();
        let ada_exploration_intensity = self
            .adaevolve
            .states
            .get(island_id.index())
            .map_or(island_signal.exploration_temperature, |s| s.search_intensity());
        Ok(TaskTicket {
            run_id: self.run_id.clone(),
            iteration: self.progress.iteration + 1,
            island_id,
            selection,
            parent,
            inspirations,
            adaptive_signal: island_signal,
            insights: self.latest_insight.clone(),
            recommended_tier,
            strategy_policy: Some(policy_copy),
            search_mode_directive,
            bottleneck_attribution,
            compile_tax_pct,
            dead_ends: self.dead_ends.clone(),
            specialist_pair,
            evox_needs_strategy_evolution,
            ada_exploration_intensity,
        })
    }

    fn find_specialist_pair(&self) -> Option<SpecialistPair> {
        let with_tasks: Vec<Program> = self
            .archive
            .all_programs()
            .filter(|p| {
                p.eval_report
                    .as_ref()
                    .is_some_and(|r| r.status == EvalStatus::Passed && !r.measurements.per_task_scores.is_empty())
            })
            .cloned()
            .collect();
        find_disjoint_specialist_pair(&with_tasks)
    }

    fn recommended_tier(&self) -> EvalTier {
        if self.profile.enable_yardstick && self.yardstick.is_active(FAST_PROXY_YARDSTICK) && self.config.evaluator.cascade_evaluation {
            EvalTier::Fast
        } else {
            EvalTier::Full
        }
    }

    fn prepare_evaluation(
        &self,
        proposal: &Proposal,
        pre_evaluated: Option<EvalReport>,
        tier_override: Option<EvalTier>,
    ) -> Result<(PreGateVerdict, EvalPlan)> {
        let pre_gate = self.run_pre_gate(proposal, proposal.parent_id.and_then(|id| self.archive.get(id)));
        let plan = if let PreGateVerdict::Reject { ref reasons } = pre_gate {
            EvalPlan::Immediate(Box::new(reject_report(proposal.id, reasons.clone(), reasons.join("; "), IntegrityChecks {
                blocks_preserved: !reasons.iter().any(|r| r.contains("EVOLVE-BLOCK")),
                scope_ok: !reasons.iter().any(|r| r.contains("scope")),
                notes: reasons.clone(),
                ..IntegrityChecks::default()
            })))
        } else if let Some(rep) = pre_evaluated {
            EvalPlan::Immediate(Box::new(rep))
        } else if let Some(ref eval) = self.evaluator {
            EvalPlan::Run(Box::new(RunEvalPlan {
                evaluator: Arc::clone(eval),
                workspace: self.workspace.clone(),
                workspace_dir: self.config.workspace_dir.clone(),
                scope: self.config.scope.clone(),
                tier: tier_override.unwrap_or_else(|| self.recommended_tier()),
            }))
        } else {
            return Err(EvolveError::Config("no evaluator configured and no pre-evaluated report supplied".to_owned()));
        };
        Ok((pre_gate, plan))
    }

    async fn commit_evaluated(
        &mut self,
        proposal: Proposal,
        pre_gate: PreGateVerdict,
        sandbox: Option<SandboxHandle>,
        mut report: EvalReport,
    ) -> Result<CommitResult> {
        let parent_generation = proposal.parent_id.and_then(|id| self.archive.get(id)).map(|p| p.generation);
        let next_iter = self.progress.iteration + 1;

        if self.config.evaluator.enable_profiler {
            self.attach_profiler_hotspots(&mut report, sandbox.as_ref());
        }
        if self.profile.enable_yardstick
            && let (Some(&proxy), Some(truth)) = (report.measurements.scalar_scores.get("proxy_score"), report.primary_score)
        {
            let _ = self.yardstick.record_pair(FAST_PROXY_YARDSTICK, proxy, truth);
        }

        let mut metrics = report.measurements.scalar_scores.clone();
        if let Some(s) = report.primary_score { metrics.entry("combined_score".to_owned()).or_insert(s); }
        let Proposal {
            id: prop_id, parent_id: prop_parent_id, secondary_parent_ids: prop_secondary_parents,
            island_id: prop_island_id, variation_op: prop_variation_op, proposed_code: prop_code,
            rationale: prop_rationale, thought: prop_thought, cost_usd: prop_cost_usd, tpe_trial: prop_tpe_trial,
            candidate_files: prop_candidate_files, entrypoint_path: prop_entrypoint_path,
            paradigm: prop_paradigm, search_mode: prop_search_mode,
            metadata: mut prop_metadata, ..
        } = proposal;
        let (code_bytes, code_kb, main_kb, file_count) =
            compute_code_size_metrics(&prop_code, &prop_candidate_files, prop_entrypoint_path.as_deref());
        metrics.entry("code_bytes".to_owned()).or_insert(code_bytes);
        metrics.entry("code_kb".to_owned()).or_insert(code_kb);
        metrics.entry("main_kb".to_owned()).or_insert(main_kb);
        metrics.entry("file_count".to_owned()).or_insert(file_count);
        let auto_tpe_id = prop_tpe_trial.as_ref().map(|t| t.trial_id).or_else(|| {
            prop_metadata.get("tpe_trial_id").and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
            })
        });
        let tokens_used = prop_metadata.get("tokens_used").and_then(|v| v.as_u64()).unwrap_or(0);
        let code_hash = code_sha256(&prop_code);
        if let Some(ref trial) = prop_tpe_trial && let Ok(val) = serde_json::to_value(&trial.params) {
            prop_metadata.insert("tpe_params".to_owned(), val);
        }
        let mut program = Program {
            id: prop_id, run_id: self.run_id.clone(), parent_id: prop_parent_id, secondary_parent_ids: prop_secondary_parents,
            island_id: prop_island_id, generation: parent_generation.map_or(0, |g| g + 1), iteration_found: next_iter,
            code: prop_code, language: self.config.language.clone().unwrap_or_else(|| "python".to_owned()),
            code_hash, git_oid: None, metrics, features: BTreeMap::new(), eval_report: None,
            variation_op: Some(prop_variation_op), migrant: false, offspring_count: 0,
            candidate_files: prop_candidate_files, entrypoint_path: prop_entrypoint_path,
            paradigm: prop_paradigm, search_mode: prop_search_mode, metadata: prop_metadata, created_at: Utc::now(),
        };
        if let Some(ref me) = self.archive.map_elites {
            program.features = me.resolve_features(&program);
        }

        let prev_best = self.progress.best_score;
        let mut decision = self.accept_gate.decide(&program, &report, &self.progress);
        let mut eprocess_step = None;
        if let Some(ref mut eproc) = self.eprocess
            && let (Some(score), Some(best)) = (report.primary_score, self.progress.best_score)
            && matches!(decision, GateDecision::Accept { .. })
        {
            let step = eproc.observe(score - best);
            report.measurements.scalar_scores.insert("e_value".to_owned(), step.e_value);
            eprocess_step = Some(step);
        }
        if let Some(step) = eprocess_step && step.t >= 3 && !step.rejected_null {
            decision = GateDecision::Defer {
                reason: format!("InfoClockEProcess e={:.3} below Ville threshold {:.1} at t={}", step.e_value, step.threshold, step.t),
                next_tier: EvalTier::Full,
            };
        }
        let hard_stop_reject = matches!(decision, GateDecision::Reject { hard_stop: true, .. });
        let accepted = matches!(decision, GateDecision::Accept { .. });
        let is_new_best = matches!(decision, GateDecision::Accept { is_new_best: true, .. });
        if is_new_best && let Some(ref mut eproc) = self.eprocess { eproc.reset(); }
        program.metadata.insert("accepted".to_owned(), serde_json::json!(accepted));
        program.eval_report = Some(report.clone());

        let (mut git_oid, mut promoted) = (None, false);
        if let (Some(ws), Some(handle)) = (&self.workspace, &sandbox) {
            if accepted {
                let meta = CommitMeta {
                    run_id: self.run_id.clone(), candidate_id: Some(program.id), island_id: Some(program.island_id),
                    iteration: next_iter, score: report.primary_score,
                    message: prop_rationale.clone().unwrap_or_else(|| format!("accepted candidate iter {next_iter}")), tags: Vec::new(),
                };
                if let Ok(oid) = ws.commit_candidate(handle, &meta) {
                    program.git_oid = Some(oid.clone());
                    git_oid = Some(oid.clone());
                    if is_new_best && ws.promote_accepted(&oid, self.git_accepted_oid.as_ref()).is_ok() {
                        self.git_accepted_oid = Some(oid);
                        promoted = true;
                    }
                }
            }
            let _ = ws.cleanup(handle).await;
        }

        let eval_failed = report.status != EvalStatus::Passed
            || (!report.measurements.scalar_scores.is_empty()
                && is_failed_evaluation_map(&report.measurements.scalar_scores));
        let metric_name = self.config.early_stopping_metric.as_str();
        let stopping_val = report
            .measurements
            .scalar_scores
            .get(metric_name)
            .copied()
            .or_else(|| (metric_name == "combined_score").then_some(report.primary_score).flatten())
            .filter(|v| v.is_finite());

        let cost = prop_cost_usd.or(report.measurements.cost_usd).unwrap_or(0.0);
        self.progress.iteration = next_iter;
        self.progress.total_evaluations += 1;
        self.progress.total_cost_usd += cost;
        self.win.evals += 1;
        self.win.cost_usd += cost;
        self.win.reward_sum += report.primary_score.unwrap_or(0.0);
        if accepted {
            self.progress.accepted_count += 1;
            self.win.accepted += 1;
            if let Some(score) = report.primary_score {
                if self.progress.baseline_score.is_none() { self.progress.baseline_score = Some(score); }
                if self.progress.best_score.is_none_or(|b| score > b) {
                    self.progress.best_score = Some(score);
                    self.progress.best_candidate_id = Some(program.id);
                }
            }
        } else {
            self.progress.rejected_count += 1;
            self.win.rejected += 1;
        }

        if !eval_failed {
            if accepted
                && let Some(target) = self.config.target_score
                && let Some(val) = stopping_val
                && val >= target
            {
                self.hard_stops.halted = true;
                self.hard_stops.halt_reason = Some(format!(
                    "target_score reached ({metric_name}={val:.6} >= {target:.6})"
                ));
            }
            if let Some(val) = stopping_val {
                if self.hard_stops.plateau_best.is_none_or(|b| val - b > self.config.convergence_threshold) {
                    self.hard_stops.plateau_best = Some(val);
                    self.hard_stops.stagnation_steps = 0;
                } else {
                    self.hard_stops.stagnation_steps += 1;
                }
                self.progress.stagnation_steps = self.hard_stops.stagnation_steps;
            }
            if let Some(patience) = self.config.early_stopping_patience
                && patience > 0
                && self.hard_stops.stagnation_steps >= patience
                && !self.hard_stops.halted
            {
                self.hard_stops.halted = true;
                self.hard_stops.halt_reason = Some(format!(
                    "early_stopping_patience reached ({patience} plateau steps on {metric_name})"
                ));
            }
        }
        self.hard_stops.record_outcome(accepted, cost, tokens_used, self.config.max_iterations, None, self.config.max_cost_usd);

        let admit = if report.status == EvalStatus::Passed && !hard_stop_reject {
            self.novelty_index.insert(program.id, &program.code);
            Some(self.archive.admit(program.clone())?)
        } else {
            None
        };
        let map_cell = admit.as_ref().and_then(|a| {
            Some(MapEliteCellRow {
                run_id: self.run_id.clone(), island_id: program.island_id, cell_key: a.cell_key.clone()?,
                candidate_id: program.id, score: report.primary_score?, features: program.features.clone(), updated_at: Utc::now(),
            })
        });
        self.progress.islands = self.archive.populations();
        let run_update = self.to_run_record(if self.hard_stops.halted { "halted" } else { "running" });
        let _ = self.persistence.commit_bundle(CandidateCommitBundle {
            run_id: self.run_id.clone(), program: program.clone(), measurement: Some(report.clone()),
            map_elite_cell: map_cell, run_update: Some(run_update),
        }).await?;

        self.scheduler.update(&program.island_id, &ArmOutcome {
            reward: report.primary_score.unwrap_or(0.0), success: accepted, cost,
            latency_ms: report.duration_ms, iteration: next_iter, metadata: BTreeMap::new(),
        });
        if self.profile.enable_adaevolve && let Some(score) = report.primary_score {
            self.adaevolve.record_evaluation(program.island_id, score);
            if self.adaevolve.should_spawn_island() && self.archive.islands.islands.len() < self.archive.islands.max_islands {
                let new_id = self.archive.spawn_island(next_iter);
                let _ = self.adaevolve.add_island();
                while self.adaevolve.states.len() < self.archive.islands.islands.len() {
                    let _ = self.adaevolve.add_island();
                }
                self.scheduler.add_arm(new_id, format!("island-{}", new_id.index()));
                self.progress.islands = self.archive.populations();
            }
        }
        if self.profile.enable_window_monitor && let Some(best) = self.progress.best_score {
            self.window_monitor.record(best);
        }
        if promoted {
            let _ = self.persistence.append(&self.run_id, event_kinds::CANDIDATE_PROMOTED, Some(program.id), Some(program.island_id),
                serde_json::json!({ "candidate_id": program.id, "git_oid": git_oid, "score": report.primary_score })).await;
        }

        let has_breakdown = !report.measurements.phase_breakdown_ms.is_empty();
        self.paradigm_scheduler.observe_eval(
            prop_search_mode,
            prev_best,
            report.primary_score,
            accepted,
            has_breakdown,
        );
        if prop_search_mode == Some(SearchMode::MergeSpecialists)
            && accepted
            && let (Some(pid), Some(&sec_id)) = (program.parent_id, program.secondary_parent_ids.first())
        {
            self.paradigm_scheduler.mark_pair_merged(pid, sec_id);
        }
        if has_breakdown && (is_new_best || (accepted && self.active_phase_breakdown_ms.is_empty())) {
            self.active_phase_breakdown_ms = report.measurements.phase_breakdown_ms.clone();
            self.active_compile_tax_ms = report.measurements.compile_tax_ms;
            let _ = self
                .persistence
                .upsert_bandit_state(
                    self.run_id.clone(),
                    PHASE_BREAKDOWN_KEY,
                    serde_json::json!({
                        "phase_breakdown_ms": self.active_phase_breakdown_ms,
                        "compile_tax_ms": self.active_compile_tax_ms,
                    }),
                )
                .await;
        }
        if let Some(tid) = auto_tpe_id
            && let Some(score) = report.primary_score.filter(|s| s.is_finite())
        {
            let _ = self.tell_tpe_trial_inner(&tid.to_string(), score, Some(program.id), Some(report.status)).await;
        }

        let mut prompt_context = BTreeMap::new();
        if let Some(v) = program.metadata.get("mcts_node_id") {
            let norm = v
                .as_u64()
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
                .map(serde_json::Value::from)
                .unwrap_or_else(|| v.clone());
            prompt_context.insert("mcts_node_id".to_owned(), norm);
        }
        if let Some(th) = prop_thought.or_else(|| program.metadata.get("thought").and_then(|v| v.as_str()).map(str::to_owned)) {
            prompt_context.insert("thought".to_owned(), serde_json::Value::String(th));
        }
        self.selector.observe(&SelectionPlan {
            island_id: program.island_id, parent_id: program.parent_id, inspirations: Vec::new(),
            secondary_parents: program.secondary_parent_ids.clone(), variation_op: prop_variation_op,
            prompt_context, tpe_trial: prop_tpe_trial, strategy_id: Some(self.strategy.id.clone()),
        }, &report);

        let migrations = self.archive.plan_migrations(next_iter);
        if !migrations.is_empty() { let _ = self.archive.apply_migrations(&migrations); }
        if let Ok(state_json) = self.scheduler.export_state() {
            let _ = self.persistence.upsert_bandit_state(self.run_id.clone(), SCHEDULER_STATE_KEY, state_json).await;
        }
        if let Ok(ps_json) = serde_json::to_value(&self.paradigm_scheduler) {
            let _ = self.persistence.upsert_bandit_state(self.run_id.clone(), PARADIGM_SCHEDULER_KEY, ps_json).await;
        }
        if let Some(ref ep) = self.eprocess {
            let (t, e_value) = ep.state();
            let _ = self.persistence.upsert_bandit_state(self.run_id.clone(), EPROCESS_STATE_KEY, serde_json::json!({ "t": t, "e_value": e_value })).await;
        }
        for desc in &self.progress.islands {
            let st = self.adaevolve.states.get(desc.island_id.index());
            let _ = self.persistence.upsert_island(IslandStateRow {
                run_id: self.run_id.clone(), island_id: desc.island_id, size: desc.size, generation: desc.generation,
                best_score: desc.best_score, mean_score: desc.mean_score, diversity: desc.diversity,
                stagnation_steps: desc.stagnation_steps, archive_fill_ratio: desc.archive_fill_ratio,
                rmsprop_g: st.map_or(0.0, |s| s.accumulated_signal), local_exploration_i: st.map_or(0.1, |s| s.search_intensity()),
                updated_at: Utc::now(),
            }).await;
        }

        self.hard_stops.save(&self.run_dir())?;
        if self.config.checkpoint_interval > 0 && next_iter.is_multiple_of(self.config.checkpoint_interval) {
            let _ = self.persistence.checkpoint(self.run_id.clone()).await;
        }
        Ok(CommitResult { candidate_id: program.id, pre_gate, report, decision, admit, git_oid, promoted, migrations, progress: self.progress.clone() })
    }

    /// Executes Steps 4–8 (`PreGate -> Evaluate -> AcceptGate -> Commit -> MetaHooks`) for `proposal`.
    pub async fn evaluate_and_commit(&mut self, proposal: Proposal, pre_evaluated: Option<EvalReport>) -> Result<CommitResult> {
        self.evaluate_and_commit_with_tier(proposal, pre_evaluated, None).await
    }

    /// Executes Steps 4–8 using an explicit evaluation tier override when provided.
    pub async fn evaluate_and_commit_with_tier(
        &mut self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
    ) -> Result<CommitResult> {
        let (pre_gate, plan) = self.prepare_evaluation(&proposal, pre_evaluated, tier)?;
        let (sandbox, report) = execute_eval_plan(&proposal, plan).await?;
        self.commit_evaluated(proposal, pre_gate, sandbox, report).await
    }

    async fn tell_tpe_trial_inner(
        &self,
        trial_id: &str,
        score: f64,
        candidate_id: Option<CandidateId>,
        status: Option<EvalStatus>,
    ) -> Result<bool> {
        if !score.is_finite() {
            return Err(EvolveError::Validation(format!("tpe trial score must be finite, got {score}")));
        }
        let Ok(tid) = trial_id.trim().parse::<u64>() else {
            return Ok(false);
        };
        let trials = self.persistence.list_tpe_trials(self.run_id.clone()).await?;
        let Some(mut trial) = trials.into_iter().find(|t| t.trial_id == tid) else {
            return Ok(false);
        };
        trial.score = Some(score);
        trial.state = status.unwrap_or(EvalStatus::Passed);
        self.persistence
            .upsert_tpe_trial(self.run_id.clone(), trial, candidate_id)
            .await?;
        Ok(true)
    }

    /// Exports the current best program and metadata to `<out_dir>/best/best_program.<ext>`,
    /// `<out_dir>/best/best_program_info.json`, and any multi-file `candidate_files` preserving relative paths.
    pub fn export_best_files(&self, out_dir: &Path) -> Result<()> {
        let Some(program) = self
            .progress
            .best_candidate_id
            .and_then(|id| self.archive.get(id))
            .or_else(|| self.archive.top_k(&IslandScope::Global, 1).into_iter().next())
        else {
            tracing::warn!("no best program found to export");
            return Ok(());
        };
        let ext = resolve_best_extension(&self.config, &program.language);
        let best_dir = out_dir.join("best");
        fs::create_dir_all(&best_dir).map_err(|e| EvolveError::io_path(&best_dir, e))?;
        let code_path = best_dir.join(format!("best_program.{ext}"));
        fs::write(&code_path, &program.code).map_err(|e| EvolveError::io_path(&code_path, e))?;
        for (rel, content) in &program.candidate_files {
            let safe_rel = validate_candidate_rel_path(rel)?;
            let dest = best_dir.join(&safe_rel);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| EvolveError::io_path(parent, e))?;
            }
            fs::write(&dest, content).map_err(|e| EvolveError::io_path(&dest, e))?;
        }
        let info = serde_json::json!({
            "id": program.id,
            "generation": program.generation,
            "iteration": program.iteration_found,
            "timestamp": program.created_at,
            "parent_id": program.parent_id,
            "metrics": program.metrics,
            "features": program.features,
            "language": program.language,
            "entrypoint_path": program.entrypoint_path,
            "candidate_files": program.candidate_files.keys().collect::<Vec<_>>(),
            "saved_at": Utc::now(),
        });
        let info_path = best_dir.join("best_program_info.json");
        fs::write(&info_path, format!("{}\n", serde_json::to_string_pretty(&info)?))
            .map_err(|e| EvolveError::io_path(&info_path, e))?;
        Ok(())
    }

    /// Executes one full deterministic 8-step cycle using the provided `VariationOperator`.
    pub async fn step_once(&mut self, proposer: &dyn VariationOperator) -> Result<CommitResult> {
        let ticket = self.next_task()?;
        let insp_refs: Vec<&Program> = ticket.inspirations.iter().collect();
        let proposal = proposer.propose(&ticket.selection, ticket.parent.as_ref(), &insp_refs, ticket.insights.as_ref()).await?;
        self.evaluate_and_commit_with_tier(proposal, None, Some(ticket.recommended_tier)).await
    }

    /// Returns the best archived program, falling back to global rank or most recent candidate.
    fn best_program(&self) -> Option<&Program> {
        self.progress
            .best_candidate_id
            .and_then(|id| self.archive.get(id))
            .or_else(|| self.archive.top_k(&IslandScope::Global, 1).into_iter().next())
            .or_else(|| {
                self.archive
                    .all_programs()
                    .max_by_key(|p| (p.iteration_found, p.created_at))
            })
    }

    fn run_pre_gate(&self, proposal: &Proposal, parent: Option<&Program>) -> PreGateVerdict {
        let mut reasons = Vec::new();
        let total_bytes: usize = if !proposal.candidate_files.is_empty() {
            proposal.candidate_files.values().map(String::len).sum()
        } else {
            proposal.proposed_code.len()
        };
        if self.config.prompt.max_code_length > 0 && total_bytes > self.config.prompt.max_code_length {
            reasons.push(format!(
                "code length {total_bytes} exceeds max_code_length {}",
                self.config.prompt.max_code_length
            ));
        }
        let require_structural = proposal.search_mode == Some(SearchMode::ArchitecturalPivot)
            || proposal
                .metadata
                .get("require_structural_change")
                .and_then(serde_json::Value::as_bool)
                == Some(true);
        if require_structural
            && let Some(p) = parent.or_else(|| self.best_program())
            && proposal_is_literal_only(p, proposal)
        {
            reasons.push(
                "literal-only tweaks are blocked during architectural_pivot mode; change the algorithm, data structure, or control flow"
                    .to_owned(),
            );
        }
        if self.config.scope.enforce_evolve_blocks
            && let Some(p) = parent && has_evolve_blocks(&p.code)
            && enforce_evolve_blocks(&p.code, &proposal.proposed_code).is_err()
        {
            reasons.push("EVOLVE-BLOCK immutable regions were modified".to_owned());
        }
        if let Some(target) = proposal.metadata.get("target_file").and_then(|v| v.as_str()) {
            let violations = check_scope_violations(&[target.to_owned()], &self.config.scope, self.profile.strict_empty_scope);
            if !violations.is_empty() { reasons.push(format!("scope violation: {}", violations.join(", "))); }
        }
        if self.profile.use_local_novelty && parent.is_some() {
            let report = self.novelty_index.check(&proposal.proposed_code, proposal.variation_op);
            if !report.is_novel { reasons.push(format!("novelty gate rejected: {}", report.reason)); }
        }
        if reasons.is_empty() { PreGateVerdict::Pass } else { PreGateVerdict::Reject { reasons } }
    }

    fn attach_profiler_hotspots(&self, report: &mut EvalReport, sandbox: Option<&SandboxHandle>) {
        if let Some(raw) = report.evidence.raw_json.as_ref()
            && let Ok(raw_s) = serde_json::to_string(raw)
            && let Ok(summary) = parse_staged_json_hotspots(&raw_s)
            && !summary.hotspots.is_empty()
        {
            report.evidence.trace_summary.get_or_insert_with(|| summary.to_prompt_summary());
            if let Ok(js) = serde_json::to_string(&summary) { report.evidence.artifacts.insert("profiler_hotspots".to_owned(), js); }
            return;
        }
        if let Some(eval_file) = self.config.evaluator_file.as_ref()
            && eval_file.extension().and_then(|e| e.to_str()) == Some("py")
            && let Ok(summary) = profile_python_script("python3", eval_file, sandbox.map(|h| h.worktree_path.as_path()), Duration::from_secs(self.config.evaluator.timeout_secs.min(15)), py_spy_available())
            && !summary.hotspots.is_empty()
        {
            report.evidence.trace_summary.get_or_insert_with(|| summary.to_prompt_summary());
            if let Ok(js) = serde_json::to_string(&summary) { report.evidence.artifacts.insert("profiler_hotspots".to_owned(), js); }
        }
    }

    fn current_signal(&self, island_id: Option<IslandId>) -> AdaptiveSignal {
        let (improvement_rate, exploration_temperature) = island_id
            .and_then(|id| self.adaevolve.states.get(id.index()))
            .map_or((0.0, 0.3), |s| (s.accumulated_signal, s.search_intensity()));
        AdaptiveSignal {
            island_id, iteration: self.progress.iteration, improvement_rate,
            global_progress: self.progress.iteration as f64 / self.config.max_iterations.max(1) as f64,
            diversity: 0.5, stagnation_steps: self.progress.stagnation_steps, exploration_temperature,
            migration_urgency: if self.window_monitor.is_stagnating() { 0.9 } else { 0.1 },
            metadata: BTreeMap::new(),
        }
    }

    fn to_run_record(&self, status: &str) -> RunRecord {
        RunRecord {
            id: self.run_id.clone(), name: self.config.run_name.clone(), preset: self.config.preset.to_string(),
            status: status.to_owned(), config: self.config.clone(), workspace_dir: self.config.workspace_dir.to_string_lossy().into_owned(),
            baseline_score: self.progress.baseline_score, best_score: self.progress.best_score,
            best_candidate_id: self.progress.best_candidate_id, iteration: self.progress.iteration,
            max_iterations: self.config.max_iterations, total_evaluations: self.progress.total_evaluations,
            accepted_count: self.progress.accepted_count, rejected_count: self.progress.rejected_count,
            stagnation_steps: self.progress.stagnation_steps, total_cost_usd: self.progress.total_cost_usd,
            git_accepted_oid: self.git_accepted_oid.clone(), created_at: self.created_at, updated_at: Utc::now(),
        }
    }
}

/// Thread-safe, cloneable shared facade used identically by `evolve-llm`, `evolve-mcp`, `evolve-ui`, and `evolve-cli`.
#[derive(Clone)]
pub struct EngineHandle {
    inner: Arc<Mutex<Governor>>,
    persistence: PersistenceHandle,
    run_id: RunId,
}

impl EngineHandle {
    /// Initializes a new run and returns a shared [`EngineHandle`].
    pub async fn init_run(config: EvolutionConfig) -> Result<Self> {
        let gov = Governor::init_run(config).await?;
        let (persistence, run_id) = (gov.persistence.clone(), gov.run_id.clone());
        Ok(Self { inner: Arc::new(Mutex::new(gov)), persistence, run_id })
    }

    /// Re-opens an existing run from `state_dir`.
    pub async fn open_run(state_dir: impl AsRef<Path>, run_id: RunId) -> Result<Self> {
        let gov = Governor::open_run(state_dir, run_id).await?;
        let (persistence, run_id) = (gov.persistence.clone(), gov.run_id.clone());
        Ok(Self { inner: Arc::new(Mutex::new(gov)), persistence, run_id })
    }

    pub fn run_id(&self) -> &RunId { &self.run_id }
    pub fn persistence(&self) -> &PersistenceHandle { &self.persistence }
    pub fn subscribe(&self) -> broadcast::Receiver<PersistenceEvent> { self.persistence.subscribe() }
    pub async fn set_evaluator(&self, evaluator: Arc<dyn EvalPipeline>) { self.inner.lock().await.evaluator = Some(evaluator); }
    pub async fn next_task(&self) -> Result<TaskTicket> { self.inner.lock().await.next_task() }
    /// Selects the next task targeting `island` when supplied, or the bandit-selected island otherwise.
    pub async fn next_task_for_island(&self, island: Option<IslandId>) -> Result<TaskTicket> {
        self.inner.lock().await.next_task_for_island(island)
    }
    /// Returns the number of active islands in the archive.
    pub async fn island_count(&self) -> usize {
        self.inner.lock().await.archive.islands.islands.len().max(1)
    }
    /// Reports an observed score for a persisted TPE trial ID (`true` if found and updated).
    pub async fn tell_tpe_trial(&self, trial_id: &str, score: f64) -> Result<bool> {
        self.inner.lock().await.tell_tpe_trial_inner(trial_id, score, None, Some(EvalStatus::Passed)).await
    }
    /// Persists a forensic paradigm hypothesis attempt and refreshes the cached dead-end ledger.
    pub async fn record_paradigm_attempt(&self, attempt: ParadigmAttempt) -> Result<()> {
        self.persistence
            .insert_paradigm_attempt(self.run_id.clone(), attempt)
            .await?;
        let dead_ends = self
            .persistence
            .list_dead_ends(self.run_id.clone(), 20)
            .await
            .unwrap_or_default();
        self.inner.lock().await.dead_ends = dead_ends;
        Ok(())
    }
    /// Lists refuted or abandoned paradigm attempts (Dead-End Ledger) newest first.
    pub async fn list_dead_ends(&self, limit: usize) -> Result<Vec<ParadigmAttempt>> {
        self.persistence.list_dead_ends(self.run_id.clone(), limit).await
    }
    /// Lists all paradigm attempts newest first.
    pub async fn list_paradigm_attempts(&self, limit: usize) -> Result<Vec<ParadigmAttempt>> {
        self.persistence.list_paradigm_attempts(self.run_id.clone(), limit).await
    }
    /// Records an external phase-breakdown diagnosis and updates `ParadigmScheduler`'s baseline.
    pub async fn record_phase_breakdown(
        &self,
        breakdown: BTreeMap<String, f64>,
        compile_tax_ms: Option<f64>,
    ) -> Result<()> {
        let (phase_json, ps_json) = {
            let mut gov = self.inner.lock().await;
            gov.active_phase_breakdown_ms = breakdown;
            gov.active_compile_tax_ms = compile_tax_ms;
            let best_score = gov.progress.best_score;
            gov.paradigm_scheduler.mark_diagnosed(best_score);
            (
                serde_json::json!({
                    "phase_breakdown_ms": gov.active_phase_breakdown_ms,
                    "compile_tax_ms": gov.active_compile_tax_ms,
                }),
                serde_json::to_value(&gov.paradigm_scheduler)?,
            )
        };
        self.persistence
            .upsert_bandit_state(self.run_id.clone(), PHASE_BREAKDOWN_KEY, phase_json)
            .await?;
        self.persistence
            .upsert_bandit_state(self.run_id.clone(), PARADIGM_SCHEDULER_KEY, ps_json)
            .await?;
        Ok(())
    }
    /// Returns `true` when the active parent selector owns an MCTS-AHD tree.
    pub async fn is_mcts_active(&self) -> bool {
        self.inner.lock().await.selector.mcts.is_some()
    }
    /// Updates the monotonic architectural-pivot cadence and persists scheduler state.
    pub async fn set_pivot_cadence(&self, cadence: u64) {
        let ps_json = {
            let mut gov = self.inner.lock().await;
            gov.paradigm_scheduler.pivot_cadence = cadence;
            serde_json::to_value(&gov.paradigm_scheduler).ok()
        };
        if let Some(json) = ps_json {
            let _ = self
                .persistence
                .upsert_bandit_state(self.run_id.clone(), PARADIGM_SCHEDULER_KEY, json)
                .await;
        }
    }
    /// Updates the runtime `max_code_length` pre-gate limit (`0` = unlimited).
    pub async fn set_max_code_length(&self, limit: usize) {
        self.inner.lock().await.config.prompt.max_code_length = limit;
    }
    /// Evaluates and commits `proposal` in three phases without holding the mutex across evaluation.
    pub async fn evaluate_and_commit(&self, proposal: Proposal, pre_evaluated: Option<EvalReport>) -> Result<CommitResult> {
        self.evaluate_and_commit_with_tier(proposal, pre_evaluated, None).await
    }

    /// Evaluates and commits `proposal` using an explicit [`EvalTier`] override when supplied.
    pub async fn evaluate_and_commit_with_tier(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
    ) -> Result<CommitResult> {
        let (pre_gate, plan) = {
            let gov = self.inner.lock().await;
            gov.prepare_evaluation(&proposal, pre_evaluated, tier)?
        };
        let (sandbox, report) = execute_eval_plan(&proposal, plan).await?;
        self.inner.lock().await.commit_evaluated(proposal, pre_gate, sandbox, report).await
    }

    /// Executes one full deterministic 8-step cycle without holding the mutex across proposal or evaluation.
    pub async fn step_once(&self, proposer: &dyn VariationOperator) -> Result<CommitResult> {
        let ticket = self.next_task().await?;
        let insp_refs: Vec<&Program> = ticket.inspirations.iter().collect();
        let proposal = proposer.propose(&ticket.selection, ticket.parent.as_ref(), &insp_refs, ticket.insights.as_ref()).await?;
        self.evaluate_and_commit_with_tier(proposal, None, Some(ticket.recommended_tier)).await
    }

    /// Exports the current best program and metadata to `<out_dir>/best/best_program.<ext>`
    /// and `<out_dir>/best/best_program_info.json`.
    pub async fn export_best_files(&self, out_dir: &Path) -> Result<()> {
        self.inner.lock().await.export_best_files(out_dir)
    }
    pub async fn try_gepa_merge(&self) -> Option<Proposal> { self.inner.lock().await.try_gepa_merge() }
    pub async fn update_mcts_thought(&self, candidate_id: CandidateId, thought: &str) -> bool { self.inner.lock().await.update_mcts_thought(candidate_id, thought) }
    pub async fn needs_strategy_evolution(&self) -> bool { self.inner.lock().await.needs_strategy_evolution() }
    pub async fn current_window_metrics(&self) -> WindowMetrics { self.inner.lock().await.current_window_metrics() }
    pub async fn status(&self) -> Result<GlobalProgress> { Ok(self.inner.lock().await.progress.clone()) }
    pub async fn search_archive(&self, query: CandidateQuery) -> Result<Vec<Program>> { self.persistence.search_candidates(self.run_id.clone(), query).await }
    pub async fn inspect_program(&self, candidate_id: CandidateId) -> Result<Option<Program>> { self.persistence.get_candidate(self.run_id.clone(), candidate_id).await }
    pub async fn replay(&self) -> Result<ReplayState> { self.persistence.replay(self.run_id.clone()).await }

    // Reusable read helpers for `evolve-ui` and MCP/CLI inspection.
    pub async fn list_runs(&self, limit: usize) -> Result<Vec<RunRecord>> { self.persistence.list_runs(limit).await }
    pub async fn list_islands(&self) -> Result<Vec<IslandStateRow>> { self.persistence.list_islands(self.run_id.clone()).await }
    pub async fn list_map_elite_cells(&self, island_id: Option<IslandId>) -> Result<Vec<MapEliteCellRow>> { self.persistence.list_map_elite_cells(self.run_id.clone(), island_id).await }
    pub async fn list_strategies(&self) -> Result<Vec<StrategyHistoryRow>> { self.persistence.list_strategies(self.run_id.clone()).await }
    pub async fn list_insights(&self, limit: usize) -> Result<Vec<InsightHistoryRow>> { self.persistence.list_insights(self.run_id.clone(), limit).await }
    pub async fn list_tpe_trials(&self) -> Result<Vec<TpeTrial>> { self.persistence.list_tpe_trials(self.run_id.clone()).await }
    pub async fn list_bandit_states(&self) -> Result<Vec<BanditStateRow>> { self.persistence.list_bandit_states(self.run_id.clone()).await }
    pub async fn list_measurement_details(&self, candidate_id: CandidateId) -> Result<Vec<MeasurementDetailRow>> { self.persistence.list_measurement_details(self.run_id.clone(), candidate_id).await }
    pub async fn pareto_frontier(&self, frontier_type: Option<String>) -> Result<Vec<ParetoRow>> { self.persistence.list_pareto_frontier(self.run_id.clone(), frontier_type).await }
    pub async fn list_ledger_events(&self, after_seq: Option<EventSeq>, limit: usize) -> Result<Vec<LedgerEvent>> { self.persistence.read_since(&self.run_id, after_seq, limit).await }

    /// Warm-starts a constant tuner from persisted TPE trials and suggests the next trial.
    pub async fn tpe_suggest(&self, source_code: Option<&str>, space: Option<TpeSpace>, algorithm: TunerAlgorithm) -> Result<(TpeTrial, Option<String>)> {
        let trials = self.persistence.list_tpe_trials(self.run_id.clone()).await?;
        let cfg = TunerConfig { algorithm, seed: self.inner.lock().await.config.random_seed, ..TunerConfig::default() };
        let mut tuner = match (source_code, space) {
            (Some(src), _) => ConstantTuner::from_source(src, cfg)?,
            (None, Some(sp)) => ConstantTuner::new(sp, cfg)?,
            (None, None) => return Err(EvolveError::Validation("tpe_suggest requires either source_code or space".to_owned())),
        };
        tuner.warm_start(&trials);
        let (trial, code) = if source_code.is_some() { let (t, c) = tuner.suggest_code()?; (t, Some(c)) } else { (tuner.ask()?, None) };
        self.persistence.upsert_tpe_trial(self.run_id.clone(), trial.clone(), None).await?;
        Ok((trial, code))
    }

    /// Runs a closed-loop `n_trials` constant-tuning sweep over `EVOLVE-PARAM` annotations.
    pub async fn tune_params(&self, source_code: &str, algorithm: TunerAlgorithm, n_trials: usize, evaluator: Arc<dyn EvalPipeline>) -> Result<(TpeTrial, String, Vec<TpeTrial>)> {
        let existing = self.persistence.list_tpe_trials(self.run_id.clone()).await?;
        let (seed, wt_dir) = { let g = self.inner.lock().await; (g.config.random_seed, g.config.workspace_dir.clone()) };
        let mut tuner = ConstantTuner::from_source(source_code, TunerConfig { algorithm, seed, ..TunerConfig::default() })?;
        tuner.warm_start(&existing);
        let mut recorded = Vec::with_capacity(n_trials);
        for _ in 0..n_trials {
            let (mut trial, cand_code) = tuner.suggest_code()?;
            let proposal = Proposal {
                id: CandidateId::new(), parent_id: None, secondary_parent_ids: Vec::new(), island_id: IslandId::new(0),
                variation_op: VariationOpKind::TpeSample, proposed_code: cand_code, diff_patch: None,
                rationale: Some(format!("tpe trial {}", trial.trial_id)), thought: None, model: None,
                cost_usd: None, latency_ms: None, tpe_trial: Some(trial.clone()),
                candidate_files: BTreeMap::new(), entrypoint_path: None, paradigm: None, search_mode: None, metadata: BTreeMap::new(),
            };
            let handle = SandboxHandle { id: format!("tune-{}", trial.trial_id), worktree_path: wt_dir.clone(), branch: None, base_oid: GitOid::new("HEAD"), created_at: Utc::now() };
            let report = evaluator.evaluate(&proposal, &handle, EvalTier::Fast).await?;
            trial.score = report.primary_score;
            trial.state = report.status;
            tuner.tell(trial.clone());
            self.persistence.upsert_tpe_trial(self.run_id.clone(), trial.clone(), Some(proposal.id)).await?;
            recorded.push(trial);
        }
        let best = tuner.best_trial().cloned().ok_or_else(|| EvolveError::Evaluation("no successful tuning trial recorded".to_owned()))?;
        let best_code = substitute_evolve_params(source_code, &best.params)?;
        Ok((best, best_code, recorded))
    }

    /// Computes a structured [`DiffReport`] between a candidate and its parent (or `against_id`).
    pub async fn get_diff(&self, candidate_id: CandidateId, against_id: Option<CandidateId>) -> Result<DiffReport> {
        let cand = self.inspect_program(candidate_id).await?.ok_or_else(|| EvolveError::NotFound(format!("candidate {candidate_id} not found")))?;
        let base_code = match against_id.or(cand.parent_id) {
            Some(pid) => self.inspect_program(pid).await?.map(|p| p.code).unwrap_or_default(),
            None => String::new(),
        };
        let diff = TextDiff::from_lines(&base_code, &cand.code);
        let (mut added_lines, mut removed_lines) = (0usize, 0usize);
        for ch in diff.iter_all_changes() {
            match ch.tag() {
                similar::ChangeTag::Insert => added_lines += 1,
                similar::ChangeTag::Delete => removed_lines += 1,
                similar::ChangeTag::Equal => {}
            }
        }
        let unified_diff = diff.unified_diff().context_radius(3).header("a/program", "b/program").to_string();
        let blocks_intact = !has_evolve_blocks(&base_code) || enforce_evolve_blocks(&base_code, &cand.code).is_ok();
        Ok(DiffReport { added_lines, removed_lines, changed_files: vec!["program".to_owned()], unified_diff, outside_scope_paths: Vec::new(), blocks_intact })
    }

    /// Plans and applies cross-island elite migrations.
    pub async fn migrate(&self, iteration: Option<u64>) -> Result<Vec<MigrationMove>> {
        let mut gov = self.inner.lock().await;
        let moves = gov.archive.plan_migrations(iteration.unwrap_or(gov.progress.iteration));
        if !moves.is_empty() {
            gov.archive.apply_migrations(&moves)?;
            gov.progress.islands = gov.archive.populations();
        }
        Ok(moves)
    }

    /// Persists a WAL checkpoint, ledger fsync, and hard-stop snapshot.
    pub async fn checkpoint(&self) -> Result<()> {
        let gov = self.inner.lock().await;
        gov.hard_stops.save(&gov.run_dir())?;
        gov.persistence.checkpoint(gov.run_id.clone()).await
    }

    /// Generates a compact <=2.5 KB Fork-and-Flush Markdown handoff brief for fresh agent contexts.
    pub async fn handoff_brief(&self) -> Result<String> {
        let gov = self.inner.lock().await;
        let p = &gov.progress;
        let top = gov.archive.top_k(&IslandScope::Global, 3);
        let specialist_pair = gov.find_specialist_pair();
        let (bottlenecks, compile_tax_pct) = compute_amdahl_attribution(
            &gov.active_phase_breakdown_ms,
            gov.active_compile_tax_ms,
        );
        let directive = gov.paradigm_scheduler.select_mode(
            p.best_score,
            !gov.active_phase_breakdown_ms.is_empty(),
            &gov.active_phase_breakdown_ms,
            specialist_pair.clone(),
            None,
        );
        let fmt_opt = |v: Option<f64>| v.map_or_else(|| "none".to_owned(), |x| format!("{x:.6}"));
        let mut out = format!(
            "# evolve-rs handoff: {}\n- Preset: `{}` | Iter: `{}/{}` | Evals: `{}` (acc `{}`, rej `{}`)\n- Baseline: `{}` | Best: `{}` ({})\n- Stagnation: `{}` | Cost: `${:.4}` | Accepted Ref: `{}`\n\n## Next SearchMode\n- Mode: `{}` (since_pivot=`{}`, since_gain=`{}`)\n- Reason: {}\n",
            p.run_id, gov.config.preset, p.iteration, p.max_iterations, p.total_evaluations, p.accepted_count, p.rejected_count,
            fmt_opt(p.baseline_score), fmt_opt(p.best_score), p.best_candidate_id.map_or_else(|| "none".to_owned(), |id| id.to_string()),
            p.stagnation_steps, p.total_cost_usd, gov.git_accepted_oid.as_ref().map_or_else(|| "none".to_owned(), |o| o.as_str().chars().take(12).collect()),
            directive.mode.as_str(), directive.evals_since_pivot, directive.evals_since_meaningful_gain, directive.reason,
        );
        if let Some(ref b) = directive.target_bottleneck {
            out.push_str(&format!("- Target bottleneck: `{b}`\n"));
        }
        if !bottlenecks.is_empty() || compile_tax_pct.is_some() {
            out.push_str("\n## Amdahl Bottlenecks\n");
            for item in bottlenecks.iter().take(4) {
                let tag = if item.is_compile_tax { " [compile]" } else { "" };
                out.push_str(&format!("- `{}`: {:.2}ms ({:.1}%){tag}\n", item.name, item.ms, item.pct));
            }
            if let Some(tax) = compile_tax_pct {
                out.push_str(&format!("- `compile_tax_pct`: {tax:.1}%\n"));
            }
        }
        if !gov.dead_ends.is_empty() {
            out.push_str("\n## Refuted Paradigms (Dead-End Ledger)\n");
            for de in gov.dead_ends.iter().take(4) {
                let note = de.failure_reason.as_deref().unwrap_or(de.hypothesis.as_str());
                out.push_str(&format!("- `{}` ({}): {}\n", de.paradigm, de.status.as_str(), note));
            }
        }
        if let Some(ref pair) = specialist_pair {
            out.push_str(&format!(
                "\n## Pareto Specialist Pair\n- Primary `{}` (wins: {}) vs Secondary `{}` (wins: {})\n",
                pair.primary_id,
                pair.primary_wins.join(", "),
                pair.secondary_id,
                pair.secondary_wins.join(", "),
            ));
        }
        out.push_str("\n## Top Elites\n");
        for (i, prog) in top.iter().enumerate() {
            let sc = prog.eval_report.as_ref().and_then(|r| r.primary_score).map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}"));
            out.push_str(&format!("{}. `{}` island={} score=`{}` op=`{:?}`\n", i + 1, prog.id, prog.island_id, sc, prog.variation_op));
        }
        if let Some(ref ins) = gov.latest_insight {
            out.push_str(&format!("\n## Active Meta-Scratchpad (iter {})\n{}\n", ins.iteration, ins.summary));
            for rec in ins.recommendations.iter().take(3) { out.push_str(&format!("- Try: {rec}\n")); }
            for av in ins.avoid_patterns.iter().take(3) { out.push_str(&format!("- Avoid: {av}\n")); }
        }
        if gov.hard_stops.halted {
            out.push_str(&format!("\n## Halted\n{}\n", gov.hard_stops.halt_reason.as_deref().unwrap_or("limit reached")));
        }
        if out.len() > MAX_HANDOFF_BRIEF_BYTES {
            let mut cut = MAX_HANDOFF_BRIEF_BYTES - 16;
            while !out.is_char_boundary(cut) && cut > 0 { cut -= 1; }
            out.truncate(cut);
            out.push_str("\n…[truncated]\n");
        }
        Ok(out)
    }

    /// Stores a new meta-reflection [`InsightSnapshot`].
    pub async fn record_insight(&self, insight: InsightSnapshot) -> Result<()> {
        self.persistence.insert_insight(self.run_id.clone(), insight.clone()).await?;
        self.inner.lock().await.latest_insight = Some(insight);
        Ok(())
    }

    /// Records an evolved [`StrategyPolicy`], resetting the rolling window epoch.
    pub async fn record_strategy(&self, policy: StrategyPolicy, window: Option<WindowMetrics>) -> Result<()> {
        self.persistence.insert_strategy(self.run_id.clone(), policy.clone(), window).await?;
        let mut gov = self.inner.lock().await;
        gov.strategy = policy;
        gov.win = WindowAccum { start_iter: gov.progress.iteration, ..WindowAccum::default() };
        let iter = gov.progress.iteration;
        if let Some(best) = gov.progress.best_score { gov.window_monitor.reset(best, iter); }
        Ok(())
    }
}

struct RunEvalPlan {
    evaluator: Arc<dyn EvalPipeline>,
    workspace: Option<GitWorktreeStore>,
    workspace_dir: PathBuf,
    scope: ScopePolicy,
    tier: EvalTier,
}

enum EvalPlan {
    Immediate(Box<EvalReport>),
    Run(Box<RunEvalPlan>),
}

async fn execute_eval_plan(proposal: &Proposal, plan: EvalPlan) -> Result<(Option<SandboxHandle>, EvalReport)> {
    let EvalPlan::Run(run) = plan else {
        let EvalPlan::Immediate(rep) = plan else { unreachable!() };
        return Ok((None, *rep));
    };
    let RunEvalPlan { evaluator, workspace, workspace_dir, scope, tier } = *run;
    let sandbox = match &workspace {
        Some(ws) => ws.create_sandbox(proposal.id, &GitOidRef::Head).await.ok(),
        None => None,
    };
    let handle = sandbox.clone().unwrap_or_else(|| SandboxHandle {
        id: proposal.id.to_string(),
        worktree_path: workspace_dir,
        branch: None,
        base_oid: GitOid::new("HEAD"),
        created_at: Utc::now(),
    });
    if let (Some(ws), Some(sb)) = (&workspace, &sandbox) {
        let diff = match ws.apply_and_diff(sb, proposal, &scope).await {
            Ok(d) => d,
            Err(err) => {
                let _ = ws.cleanup(sb).await;
                return Err(err);
            }
        };
        if !diff.outside_scope_paths.is_empty() {
            let rep = reject_report(
                proposal.id,
                diff.outside_scope_paths.clone(),
                "scope violation inside worktree".to_owned(),
                IntegrityChecks { scope_ok: false, notes: diff.outside_scope_paths, ..IntegrityChecks::default() },
            );
            return Ok((sandbox, rep));
        }
    }
    match evaluator.evaluate(proposal, &handle, tier).await {
        Ok(rep) => Ok((sandbox, rep)),
        Err(err) => {
            if let (Some(ws), Some(sb)) = (&workspace, &sandbox) {
                let _ = ws.cleanup(sb).await;
            }
            Err(err)
        }
    }
}

fn resolve_best_extension<'a>(config: &'a EvolutionConfig, language: &str) -> &'a str {
    if let Some(ext) = config.file_suffix.as_deref().map(|s| s.trim_start_matches('.')).filter(|s| !s.is_empty()) {
        return ext;
    }
    if let Some(ext) = config.initial_program.as_ref().and_then(|p| p.extension()).and_then(|e| e.to_str()).filter(|s| !s.is_empty()) {
        return ext;
    }
    match language.trim().to_ascii_lowercase().as_str() {
        "python" | "py" => "py",
        "rust" | "rs" => "rs",
        "javascript" | "js" => "js",
        "typescript" | "ts" => "ts",
        "cpp" | "c++" | "cc" => "cpp",
        "c" => "c",
        "go" => "go",
        "java" => "java",
        "julia" | "jl" => "jl",
        _ => "txt",
    }
}

fn proposal_is_literal_only(parent: &Program, proposal: &Proposal) -> bool {
    if !parent.candidate_files.is_empty() && !proposal.candidate_files.is_empty() {
        if parent.candidate_files.len() != proposal.candidate_files.len() {
            return false;
        }
        for (path, child_src) in &proposal.candidate_files {
            let Some(parent_src) = parent.candidate_files.get(path) else {
                return false;
            };
            if parent_src != child_src && !is_literal_only_diff(parent_src, child_src, &parent.language) {
                return false;
            }
        }
        true
    } else {
        !proposal.proposed_code.is_empty()
            && is_literal_only_diff(&parent.code, &proposal.proposed_code, &parent.language)
    }
}

fn reject_report(candidate_id: CandidateId, _notes: Vec<String>, msg: String, integrity: IntegrityChecks) -> EvalReport {
    EvalReport {
        candidate_id, status: EvalStatus::Rejected, tier: EvalTier::Smoke, primary_score: None,
        measurements: MeasurementTensor::default(), evidence: EvalEvidence::default(), integrity,
        duration_ms: 0, evaluated_at: Utc::now(), error_message: Some(msg),
    }
}

fn build_workspace_if_git(config: &EvolutionConfig, profile: &PresetProfile) -> Option<GitWorktreeStore> {
    if !config.workspace_dir.join(".git").exists() { return None; }
    let mut ws_cfg = GitWorktreeConfig::new(&config.workspace_dir, &config.state_dir);
    ws_cfg.strict_empty_scope = profile.strict_empty_scope;
    ws_cfg.target_file = config.initial_program.clone();
    Some(GitWorktreeStore::new(ws_cfg))
}

fn build_scheduler(kind: BanditKind, num_islands: usize, seed: u64) -> Result<Box<dyn ArmScheduler<IslandId>>> {
    let arms: Vec<IslandId> = (0..num_islands).map(IslandId::new).collect();
    let names: Vec<String> = arms.iter().map(|i| format!("island-{}", i.index())).collect();
    let weights = vec![1.0; num_islands];
    Ok(match kind {
        BanditKind::AsymmetricUcb => Box::new(AsymmetricUcb::new(arms, names, seed)),
        BanditKind::ThompsonSampler => Box::new(ThompsonSampler::new(arms, names, seed)),
        BanditKind::FixedWeighted => Box::new(FixedWeighted::new(arms, names, &weights, seed)?),
        BanditKind::DecayedMagnitudeUcb => Box::new(DecayedMagnitudeUcb::new(arms, 0.9, 1.41, 3, seed)),
    })
}

fn build_accept_gate(profile: &PresetProfile) -> Box<dyn AcceptanceGate> {
    let mut gate = CompositeGate::new().push(StatisticalPromoteGate::new(0.05, true, true, HardScalarRatchet::default()));
    if profile.enable_null_ablation_gate {
        gate = gate.push(NullModelAblationGate::default());
    }
    Box::new(gate)
}

fn default_evaluator_from_config(config: &EvolutionConfig) -> Option<Arc<dyn EvalPipeline>> {
    let mut writable_dirs = vec![config.workspace_dir.clone()];
    writable_dirs.extend(config.evaluator.sandbox_writable_dirs.iter().cloned());
    let local_sandbox = SandboxProfile::restricted(writable_dirs)
        .with_unix_sockets(config.evaluator.allow_unix_sockets.iter().cloned());
    let makefun_sandbox = match config.evaluator.sandbox_mode {
        SandboxMode::TrustedHost => None,
        SandboxMode::Local | SandboxMode::Docker => Some(local_sandbox.clone()),
    };
    if let Some(ref manifest_path) = config.evaluator.makefun_manifest {
        let mut mf = MakefunConfig {
            timeout: Duration::from_secs(config.evaluator.timeout_secs),
            warmup_runs: config.evaluator.warmup_runs,
            timing_repeats: config.evaluator.timing_repeats,
            max_memory_bytes: config.evaluator.memory_limit_mb.map(|mb| mb.saturating_mul(1024 * 1024)),
            sandbox: makefun_sandbox,
            ..MakefunConfig::default()
        };
        if let Ok(raw) = fs::read_to_string(manifest_path)
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            if let Some(s) = v.get("entry_file").and_then(|x| x.as_str()) { mf.entry_file = PathBuf::from(s); }
            if let Some(s) = v.get("python_bin").and_then(|x| x.as_str()) { mf.python_bin = s.to_owned(); }
            if let Some(arr) = v.get("sample_inputs").and_then(|x| x.as_array()) {
                mf.sample_inputs = arr.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect();
            }
            if let Some(arr) = v.get("oracle_cmd").and_then(|x| x.as_array()) {
                let cmd: Vec<String> = arr.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect();
                if !cmd.is_empty() { mf.oracle_cmd = Some(cmd); }
            }
        }
        return Some(Arc::new(MakefunRunner::new(mf)));
    }
    match config.evaluator.sandbox_mode {
        SandboxMode::Docker => {
            let image = config.evaluator.docker_image.clone().unwrap_or_else(|| "python:3.12-slim".to_owned());
            let is_py_eval = config.evaluator.command.is_none()
                && config.evaluator_file.as_ref().is_some_and(|f| f.extension().and_then(|e| e.to_str()) == Some("py"));
            let cmd = match (&config.evaluator.command, &config.evaluator_file) {
                (Some(c), _) => c.split_whitespace().map(str::to_owned).collect(),
                (None, Some(f)) => vec!["python3".to_owned(), f.to_string_lossy().into_owned()],
                (None, None) => return None,
            };
            let mut dcfg = DockerEvalConfig::new(image, cmd);
            dcfg.timeout = Duration::from_secs(config.evaluator.timeout_secs);
            dcfg.max_parallel = config.evaluator.parallel_evaluations.max(1);
            if let Some(mb) = config.evaluator.memory_limit_mb { dcfg.memory_mb = mb; }
            dcfg.platform = config.evaluator.docker_platform.clone();
            dcfg.extra_mounts = config.evaluator.docker_extra_mounts.clone();
            dcfg.env_vars = config.evaluator.docker_env.clone();
            dcfg.pids_limit = config.evaluator.docker_pids_limit;
            dcfg.read_only_root = config.evaluator.docker_read_only;
            if is_py_eval && let Some(ref eval_file) = config.evaluator_file {
                dcfg.python_bridge = true;
                dcfg.evaluator_file = Some(eval_file.clone());
                dcfg.cascade = config.evaluator.cascade_evaluation;
                dcfg.cascade_thresholds = config.evaluator.cascade_thresholds.clone();
                dcfg.feature_dimensions = config.database.feature_dimensions.clone();
                dcfg.evaluator_args = config.evaluator.evaluator_args.clone();
                dcfg.enable_artifacts = config.evaluator.enable_artifacts;
                if let Some(ref py) = config.evaluator.python_bin { dcfg.python_bin = py.clone(); }
                if let Some(ext) = config.file_suffix.as_deref() {
                    dcfg.program_suffix = if ext.starts_with('.') { ext.to_owned() } else { format!(".{ext}") };
                } else if let Some(ext) = config.initial_program.as_ref().and_then(|p| p.extension()).and_then(|e| e.to_str()) {
                    dcfg.program_suffix = format!(".{ext}");
                }
            }
            Some(Arc::new(DockerEvaluator::new(dcfg)))
        }
        SandboxMode::Local | SandboxMode::TrustedHost => {
            let is_trusted = config.evaluator.sandbox_mode == SandboxMode::TrustedHost;
            if let Some(eval_file) = config.evaluator_file.as_ref()
                && eval_file.extension().and_then(|e| e.to_str()) == Some("py")
            {
                let mut bridge = PythonBridgeEvaluator::new(eval_file, Duration::from_secs(config.evaluator.timeout_secs))
                    .with_cascade(config.evaluator.cascade_evaluation, config.evaluator.cascade_thresholds.clone())
                    .with_feature_dimensions(config.database.feature_dimensions.clone())
                    .with_parallel_evaluations(config.evaluator.parallel_evaluations)
                    .with_memory_limit_mb(config.evaluator.memory_limit_mb)
                    .with_evaluator_args(config.evaluator.evaluator_args.clone())
                    .with_max_retries(config.evaluator.max_retries)
                    .with_enable_artifacts(config.evaluator.enable_artifacts)
                    .with_sandbox_mode_label(config.evaluator.sandbox_mode.as_str())
                    .with_python_isolated_flags(if is_trusted {
                        config.evaluator.python_isolated_flags.or(Some(false))
                    } else {
                        config.evaluator.python_isolated_flags
                    });
                if !is_trusted {
                    bridge = bridge.with_sandbox(local_sandbox.clone());
                }
                if let Some(ref py) = config.evaluator.python_bin {
                    bridge = bridge.with_python_bin(py.clone());
                }
                if let Some(ext) = config.file_suffix.as_deref() {
                    bridge = bridge.with_suffix(if ext.starts_with('.') { ext.to_owned() } else { format!(".{ext}") });
                } else if let Some(ext) = config.initial_program.as_ref().and_then(|p| p.extension()).and_then(|e| e.to_str()) {
                    bridge = bridge.with_suffix(format!(".{ext}"));
                }
                return Some(Arc::new(bridge));
            }
            if let Some(ref cmd_str) = config.evaluator.command {
                let mut parts = cmd_str.split_whitespace();
                if let Some(prog) = parts.next() {
                    let args: Vec<String> = parts.map(str::to_owned).collect();
                    let mut ev = JsonProtocolEvaluator::new(
                        prog,
                        args,
                        Duration::from_secs(config.evaluator.timeout_secs),
                        config.evaluator.parallel_evaluations.max(1),
                    );
                    if !is_trusted {
                        ev = ev.with_sandbox(local_sandbox);
                    }
                    if let Some(mb) = config.evaluator.memory_limit_mb {
                        ev = ev.with_memory_limit(mb.saturating_mul(1024 * 1024));
                    }
                    return Some(Arc::new(ev));
                }
            }
            None
        }
    }
}
