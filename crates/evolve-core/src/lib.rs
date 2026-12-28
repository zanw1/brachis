//! Core domain models, configuration, error types, composable traits, evolutionary algorithms,
//! storage, sandboxing, evaluation pipelines, and deterministic governor for `evolve-rs`.

pub mod archive;
pub mod code;
pub mod config;
pub mod error;
pub mod eval;
pub mod governor;
pub mod model;
pub mod selection;
pub mod storage;
pub mod traits;
pub mod tuner;
pub mod workspace;

pub use config::{
    DatabaseConfig, EvaluatorConfig, EvolutionConfig, FeatureBinsSpec, FeatureScaling,
    LlmSectionConfig, ModelEndpointConfig, Preset, PromptConfig, SandboxMode,
};
pub use error::{EvolveError, Result};
pub use eval::{
    BUILTIN_LLM_SCORE_BOUNDS, LlmFeedbackEvaluator, LlmFeedbackJudge, LlmJudgeOutput,
    aggregate_judge_responses, blend_llm_feedback, is_failed_evaluation_map,
    parse_judge_json_response, strip_python_comments,
};
pub use governor::{
    CommitResult, EngineHandle, Governor, HardStopState, PresetProfile, TaskTicket, preset_profile,
};
pub use model::{
    AdaptiveSignal, AdmitOutcome, ArmOutcome, CandidateId, CommitMeta, DiffReport,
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
    MetaReflector, ParentSelector, PreEvalGate, StrategyEvolver, VariationOperator, WorkspaceStore,
};
