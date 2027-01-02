//! Isolated execution runtimes and anti-reward-hacking verification for `Brachis`:
//! - [`cel_gate`]: pure-Rust CEL predicate compilation with load-time variable allowlisting.
//! - [`code_mode`]: Monty Python sandbox with memory/recursion/time/suspension enforcement.
//! - [`wasm_sandbox`]: Cranelift Wasmtime sandbox with fuel, epoch interruption, NaN
//!   canonicalization, `StoreLimits`, and strict fresh-`Store` isolation.
//! - [`robust_audit`]: 5-check `robust-kbench`-style anti-reward-hacking auditor.

pub mod cel_gate;
pub mod code_mode;
pub mod robust_audit;
pub mod wasm_sandbox;

pub use cel_gate::{CelGatePredicate, CelMetricValue, DEFAULT_SAFE_CEL_FUNCTIONS};
pub use code_mode::{
    CodeModeConfig, CodeModeHost, CodeModeOutcome, MontyLimitedAllocator, arm_hard_memory_limit,
    run_code_mode,
};
pub use robust_audit::{
    AuditCheckKind, AuditCheckResult, DeterminismSample, HeldOutSplitInput, MetamorphicPair,
    RobustAuditConfig, RobustAuditInput, RobustAuditReport, ShapeRunSample, run_robust_audit,
};
pub use wasm_sandbox::{WasmRunOutcome, WasmSandbox, WasmSandboxConfig, WasmTrapReason};

/// Errors produced by `brachis-sandbox` policy compilation or sandboxed execution.
#[derive(Debug, thiserror::Error)]
pub enum SandboxError {
    /// Failed to parse or validate a CEL predicate expression.
    #[error("CEL predicate error: {0}")]
    CelInvalid(String),
    /// CEL predicate referenced a variable outside the configured whitelist.
    #[error("CEL predicate references disallowed variable `{variable}` (allowed: {})", allowed_vars.join(", "))]
    CelDisallowedVariable {
        variable: String,
        allowed_vars: Vec<String>,
    },
    /// CEL predicate referenced a function outside the configured safe allowlist.
    #[error("CEL predicate references disallowed function `{function}`")]
    CelDisallowedFunction { function: String },
    /// CEL evaluation failed or did not yield a boolean value.
    #[error("CEL evaluation error: {0}")]
    CelEval(String),
    /// Monty Code Mode failed to parse or compile source code.
    #[error("Code Mode compile error: {0}")]
    CodeModeCompile(String),
    /// Monty Code Mode aborted because host call suspensions exceeded `max_suspensions`.
    #[error("Code Mode suspension limit exceeded ({limit})")]
    SuspensionLimitExceeded { limit: usize },
    /// Monty Code Mode raised an exception or attempted a forbidden OS operation.
    #[error("Code Mode runtime error: {0}")]
    CodeModeRuntime(String),
    /// Failed to initialize or compile a Wasmtime module/engine.
    #[error("Wasm sandbox error: {0}")]
    WasmInit(String),
    /// Wasm execution trapped (out of fuel, epoch deadline, OOB, or arithmetic trap).
    #[error("Wasm trap ({reason:?}): {detail}")]
    WasmTrap {
        reason: WasmTrapReason,
        detail: String,
        fuel_consumed: u64,
    },
    /// Invalid configuration or runtime argument.
    #[error("invalid sandbox input: {0}")]
    InvalidInput(String),
}

/// Convenience result alias for `brachis-sandbox`.
pub type SandboxResult<T> = std::result::Result<T, SandboxError>;
