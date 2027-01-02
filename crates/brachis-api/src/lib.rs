//! Unified Single-Source-of-Truth command registry, service facade, projections,
//! deterministic idempotency keys, and pluggable Code Mode runtime for `Brachis`.

pub mod backend;
pub mod commands;
pub mod engine;
pub mod error;
pub mod exec_runtime;
pub mod idempotency;
pub mod projections;
pub mod provenance;
pub mod resources;
pub mod service;
pub mod types;

pub use backend::ServiceBackend;
pub use brachis_core;
pub use brachis_sandbox::{MontyLimitedAllocator, arm_hard_memory_limit};
pub use commands::{
    CommandSpec, CommandSpecRegistry, DIAGNOSE_ACTIONS, DOMAIN_TOOL_NAMES, DiagnoseAction,
    DiagnoseCommand, EVALUATE_ACTIONS, EVOLVE_ACTIONS, EvaluateAction, EvaluateCommand,
    EvolveAction, EvolveCommand, ExecCommand, SYNTHESIZE_ACTIONS, SynthesizeAction,
    SynthesizeCommand, WORKSPACE_ACTIONS, WorkspaceAction, WorkspaceCommand,
};
pub use engine::{AttachedRunMeta, EngineBackend};
pub use error::{ApiError, RecoveryHint, did_you_mean};
pub use exec_runtime::{
    ExecLimits, ExecRequest, ExecResult, ExecRuntime, HostCallBridge, MontyExecRuntime,
    MultiExecRuntime, RhaiExecRuntime,
};
pub use idempotency::{
    BRACHIS_NS, blake3_hex, canonical_json_blake3, deterministic_idempotency_key,
};
pub use provenance::{check_binary_staleness, record_startup_fingerprint};
pub use resources::{
    EVALUATOR_CONTRACT_MARKDOWN, ResourceTarget, ResourceTemplateSpec,
    canonical_resource_templates, parse_resource_uri, slice_lines,
};
pub use service::BrachisService;
