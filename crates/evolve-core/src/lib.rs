//! Core domain models, configuration, error types, composable traits, evolutionary algorithms,
//! storage, sandboxing, evaluation pipelines, and deterministic governor for `evolve-rs`.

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
pub mod traits;
pub mod tuner;
pub mod workspace;

pub use config::{
    BaselineMode, DatabaseConfig, DreamConfig, EvaluatorConfig, EvolutionConfig, FeatureBinsSpec,
    FeatureScaling, LlmSectionConfig, ModelEndpointConfig, Preset, PromptConfig, SandboxMode,
};
pub use dream::{
    BranchGridState, BranchOrigin, BranchSlot, BranchStatus, DirectionCatalog, DirectionStatus,
    DreamEngine, DreamReplayComparison, DreamReplayConfig, DreamReplayReport, GridPlan,
    MechanismProposal, OutcomeClass, SearchEnv, TraceEnv, TraceEnvMode, TracePool, TraceWorld,
};
pub use error::{EvolveError, Result};
pub use eval::{
    BUILTIN_LLM_SCORE_BOUNDS, LlmFeedbackEvaluator, LlmFeedbackJudge, LlmJudgeOutput,
    aggregate_judge_responses, blend_llm_feedback, is_failed_evaluation_map,
    parse_judge_json_response, strip_python_comments,
};
pub use governor::{
    BranchCheckoutRequest, BranchCheckoutResult, CommitResult, EngineHandle, FailedAttemptSummary,
    Governor, HardStopState, IssuedTicket, PresetProfile, TaskTicket, preset_profile,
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
pub use selection::{
    BottleneckItem, ParadigmScheduler, SearchModeDirective, SpecialistPair,
    compute_amdahl_attribution, find_disjoint_specialist_pair,
};
pub use traits::{
    AcceptanceGate, ArchiveIndex, ArmScheduler, EvalPipeline, ForensicLedger, GitOidRef,
    MetaReflector, ParentSelector, StrategyEvolver, VariationOperator, WorkspaceStore,
};
