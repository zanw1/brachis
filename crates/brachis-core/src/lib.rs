//! Core domain models, configuration, error types, composable traits, evolutionary algorithms,
//! storage, sandboxing, evaluation pipelines, and deterministic governor for `Brachis`.

pub mod archive;
pub mod cegis;
pub mod code;
pub mod config;
pub mod dream;
pub mod eqsat;
pub mod error;
pub mod eval;
pub mod governor;
pub mod model;
pub mod portfolio;
pub mod reformulate;
pub mod selection;
pub mod storage;
pub mod supernet;
pub mod traits;
pub mod tuner;
pub mod workspace;

pub use archive::{
    BehaviorVector, DEFAULT_DNS_CAPACITY, DEFAULT_DNS_K_NEIGHBORS, DnsEntry, DnsScore,
    DominatedNoveltyArchive,
};
pub use cegis::{
    CegisReport, CegisVerdict, CommandTarget, CounterexampleArchive, CounterexampleEntry,
    CounterexampleShrinker, DualOracleVerifier, OracleConfig, ShrinkerConfig,
};
pub use config::{
    BaselineMode, DatabaseConfig, DreamConfig, EvaluatorConfig, EvolutionConfig, FeatureBinsSpec,
    FeatureScaling, LlmSectionConfig, MetrologyConfig, ModelEndpointConfig, Preset, PromptConfig,
    SandboxMode,
};
pub use dream::{
    BranchGridState, BranchOrigin, BranchSlot, BranchStatus, DirectionCatalog, DirectionStatus,
    DreamEngine, DreamReplayComparison, DreamReplayConfig, DreamReplayReport, GridPlan,
    MechanismProposal, OutcomeClass, SearchEnv, TraceEnv, TraceEnvMode, TracePool, TraceWorld,
};
pub use eqsat::{
    CandidateRewriteRule, CostTarget, EqSatConfig, EqSatOptimizer, EqSatReport, RuleFalsification,
};
pub use error::{BrachisError, EvolveError, Result};
pub use eval::isolation::IsolationConfig;
pub use eval::{
    BUILTIN_LLM_SCORE_BOUNDS, LlmFeedbackEvaluator, LlmFeedbackJudge, LlmJudgeOutput,
    aggregate_judge_responses, blend_llm_feedback, is_failed_evaluation_map,
    parse_judge_json_response, strip_python_comments,
};
pub use eval::{
    DecomposedTiming, DockerResourceFlags, FinalRegimeSpec, FinalSimulationReport,
    GlobalBenchmarkLease, HardwarePerfSnapshot, HedgedEbConfig, HedgedEbDecision, HedgedEbSequence,
    HedgedEbSnapshot, HostLoadSnapshot, HotEdge, Pep669Mode, Pep669ProfileReport,
    Pep669ProfileRequest, YuenPairedResult, hodges_lehmann_shift, run_pep669_profile,
    simulate_final_regime, yuen_paired_trimmed_ttest,
};
pub use governor::{
    ALGORITHMIC_GAP_THRESHOLD, AttributionOutcome, AttributionVerdict, BranchCheckoutRequest,
    BranchCheckoutResult, BytecodeAuditReport, BytecodePolicy, BytecodeVerdict, ChangeManifest,
    CleanroomFunctionQuota, CleanroomSpecArtifact, CleanroomSpecInput, CommitResult,
    CompositeSketch, EngineHandle, ExportChampionOutput, ExportChampionRequest, ExportKind,
    ExportedFileEntry, ExtractPrimitivesBundle, FailedAttemptSummary, FirstOrderObservation,
    FunctionBytecodeStats, Governor, HardStopState, IssuedTicket, LOCK_DEFENSE_THRESHOLD,
    MIN_FIRST_ORDER_OBSERVATIONS, MeasurementReviewReceipt, MeasurementReviewRequest,
    MeasurementTrustState, NextRecoveryAction, PlanSearchTree, PredictedDirection,
    PrepareAttemptRequest, PresetProfile, ProgressiveDisclosureContext, ReconcileJobOutcome,
    ReconcileJobRequest, RecordUsageReceipt, RecordUsageRequest, RecoveryStateQuery,
    RecoveryStateSnapshot, ReviewAction, SemanticDelta, SupernetTier, TaskProfile,
    TaskProfileInput, TaskTicket, TicketPhase, TpeSuggestionDetail, VoiStoppingInput,
    audit_python_sources, build_progressive_disclosure, build_task_profile, compile_cleanroom_spec,
    compute_gap_ratio_eta, compute_roi_ms_per_usd, evaluate_bytecode_policy, evaluate_voi_stop,
    extract_manifest_metric, preset_profile, route_supernet_tier, verify_change_manifest,
};
pub use model::{
    AcceptanceLayers, AcceptanceState, AdaptiveSignal, AdmitOutcome, ArmOutcome, CandidateId,
    CommitMeta, DiffReport, EVENT_DREAM_POLICY_PROMOTED, EVENT_MIGRATION_APPLIED,
    EVENT_PARADIGM_RECORDED, EvalEvidence, EvalReport, EvalStatus, EvalTier, EventSeq,
    FidelityReport, GateDecision, GitOid, GlobalProgress, InsightSnapshot, IntegrityChecks,
    IslandId, IslandScope, LedgerEvent, MeasurementTensor, MigrationMove, ParadigmAttempt,
    ParadigmStatus, PopulationDescriptor, PreGateVerdict, Program, Proposal, RunId, SampleStats,
    SandboxHandle, ScopePolicy, SearchMode, SelectionPlan, StrategyPolicy, TpeParamSpec, TpeSpace,
    TpeTrial, VariationOpKind, WindowMetrics,
};
pub use portfolio::{
    AdmissionOutcome, DispatchTargetLang, DispatchTreeNode, DispatcherConfig,
    DispatcherSynthesizer, HydraConfig, HydraPortfolio, InstanceObservation, PortfolioEvaluation,
    PortfolioMember, ResidualCartAnalyzer, ResidualCluster, SynthesizedDispatcher,
    costs_from_task_scores,
};
pub use reformulate::{
    AlgorithmicSkeleton, CandidateSource, EvaluatorContractDigest, EvaluatorInspector,
    ExtractedPrimitive, MorphismQuery, PrimitiveBankConfig, RankedBlueprint,
    ReformulationBlueprint, ReformulationCatalog, ReformulationMorphismKind, ResidualClusterStat,
    SourceLang, VerifiedPrimitiveBank,
};
pub use reformulate::{GLOBAL_KB_PATH_ENV, GlobalPrimitiveStore, MicroKernelCard};
pub use selection::{
    AdaParadigmEntry, AdaParadigmPool, BottleneckItem, ParadigmScheduler, SearchModeDirective,
    SpecialistPair, compute_amdahl_attribution, find_disjoint_specialist_pair,
};
pub use supernet::{
    ALL_OPERATORS, AsgAutomaton, AutomatonMonitorVerdict, CANONICAL_ALPHABET, CalibrationSample,
    ENERGY_DIM, EbrEnergyState, EnergyActivation, EvolvabilityStats, HierIbCluster, INIT_STATE,
    LatentState, MINIMAL_PROMPT_MAX_LEN, MaasDagPolicy, OPERATOR_COUNT, OperatorNode,
    SampledOperatorDag, StrategyDescriptor, StrategyOutcome, StrategySpaceState,
    SupernetActionKind, SupernetActionReceipt, SupernetActionRequest, SupernetContext,
    SupernetInspectionDto, SupernetTicketExt, TrajectorySlot, TrueSupernetState, classify_activity,
    project_rms_sphere, validate_strategy_policy_ir,
};
pub use traits::{
    AcceptanceGate, ArchiveIndex, ArmScheduler, EvalPipeline, ForensicLedger, GitOidRef,
    MetaReflector, ParentSelector, StrategyEvolver, VariationOperator, WorkspaceStore,
};
