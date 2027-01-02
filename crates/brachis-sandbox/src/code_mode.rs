//! Monty-backed sandboxed Python Code Mode runner with strict allocator, time, recursion,
//! and host-suspension enforcement.
//!
//! Host binaries that want hard global OOM enforcement should install
//! [`MontyLimitedAllocator`] as `#[global_allocator]` and call [`arm_hard_memory_limit`]
//! before invoking [`run_code_mode`].

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use monty::{MontyRun, RunProgress};
pub use monty_alloc::LimitedAllocator as MontyLimitedAllocator;
use monty_types::{
    CallArgs, CompileOptions, ExcType, ExtFunctionResult, MontyException, MontyObject,
    NameLookupResult, PrintWriter, ResourceLimits, ResourceTracker,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};

use crate::{SandboxError, SandboxResult};

/// Default soft memory cap enforced by Monty's `ResourceTracker` (16 MiB).
pub const DEFAULT_CODE_MODE_MEMORY_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum host callback suspensions per Code Mode execution.
pub const DEFAULT_MAX_SUSPENSIONS: usize = 64;
/// Default maximum recursion depth inside the Monty VM.
pub const DEFAULT_MAX_RECURSION_DEPTH: usize = 64;
/// Default maximum captured stdout bytes.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;

/// Resource limits controlling a single [`run_code_mode`] execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeModeConfig {
    /// Virtual script filename used in tracebacks.
    pub script_name: String,
    /// Soft heap limit enforced by `ResourceTracker` (and optional hard limit for `LimitedAllocator`).
    pub max_memory_bytes: usize,
    /// Maximum wall-clock time allowed for a single turn between host suspensions.
    pub max_turn_duration: Duration,
    /// Maximum cumulative wall-clock time allowed for the entire script feed.
    pub max_feed_duration: Duration,
    /// Maximum Python call-stack recursion depth.
    pub max_recursion_depth: usize,
    /// Hard ceiling on host `FunctionCall` suspensions before uncatchable `call.abort()`.
    pub max_suspensions: usize,
    /// Maximum stdout bytes captured into [`CodeModeOutcome::stdout`].
    pub max_output_bytes: usize,
}

impl Default for CodeModeConfig {
    fn default() -> Self {
        Self {
            script_name: "code_mode.py".to_owned(),
            max_memory_bytes: DEFAULT_CODE_MODE_MEMORY_BYTES,
            max_turn_duration: Duration::from_secs(2),
            max_feed_duration: Duration::from_secs(5),
            max_recursion_depth: DEFAULT_MAX_RECURSION_DEPTH,
            max_suspensions: DEFAULT_MAX_SUSPENSIONS,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        }
    }
}

/// Host callback interface invoked when sandboxed Monty code calls an allowed external function.
pub trait CodeModeHost {
    /// Returns `true` when `name` is an exposed host function resolvable via `NameLookup`.
    fn allows_function(&self, name: &str) -> bool;

    /// Dispatches a suspended host function call and returns a JSON value or error string.
    fn call_function(
        &mut self,
        name: &str,
        args: &[Value],
        kwargs: &BTreeMap<String, Value>,
    ) -> Result<Value, String>;
}

/// Completed result returned by [`run_code_mode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeModeOutcome {
    /// Final expression value converted to JSON.
    pub value: Value,
    /// Captured `print()` output (bounded by `max_output_bytes`).
    pub stdout: String,
    /// Total number of external `FunctionCall` suspensions serviced.
    pub suspensions: usize,
    /// Total host-measured wall-clock execution duration.
    pub elapsed: Duration,
}

/// Arms `monty_alloc::set_hard_limit` when [`MontyLimitedAllocator`] is installed as the
/// process `#[global_allocator]`.
pub fn arm_hard_memory_limit(budget_bytes: Option<usize>) -> Result<(), &'static str> {
    monty_alloc::set_hard_limit(budget_bytes)
}

/// Executes Python source inside Monty with `ResourceTracker` limits, uncatchable OS-call
/// rejection, and a strict host `max_suspensions` counter calling `call.abort()` on overflow.
pub fn run_code_mode(
    code: &str,
    inputs: &BTreeMap<String, Value>,
    config: &CodeModeConfig,
    host: &mut dyn CodeModeHost,
) -> SandboxResult<CodeModeOutcome> {
    if code.trim().is_empty() {
        return Err(SandboxError::InvalidInput(
            "code_mode script must not be empty".to_owned(),
        ));
    }
    if !monty::source_within_nesting_bound(code, monty_types::SOURCE_SCAN_THRESHOLD) {
        return Err(SandboxError::CodeModeCompile(
            "script exceeds Monty syntax nesting bound".to_owned(),
        ));
    }
    let start = Instant::now();
    let mut input_names = Vec::with_capacity(inputs.len());
    let mut input_vals = Vec::with_capacity(inputs.len());
    for (k, v) in inputs {
        input_names.push(k.clone());
        input_vals.push(json_to_monty(v)?);
    }
    let runner = MontyRun::new(
        code.to_owned(),
        &config.script_name,
        input_names,
        CompileOptions::default(),
    )
    .map_err(|e| SandboxError::CodeModeCompile(e.to_string()))?;

    let limits = ResourceLimits::default()
        .max_memory(config.max_memory_bytes)
        .max_turn_duration(config.max_turn_duration)
        .max_feed_duration(config.max_feed_duration)
        .max_recursion_depth(config.max_recursion_depth)
        .max_suspensions(config.max_suspensions);
    let tracker = ResourceTracker::new(limits);

    let mut stdout = String::new();
    let mut progress = runner
        .start(
            input_vals,
            tracker,
            PrintWriter::CollectString(&mut stdout, Some(config.max_output_bytes)),
        )
        .map_err(|e| SandboxError::CodeModeRuntime(e.to_string()))?;

    let mut suspensions = 0usize;
    loop {
        match progress {
            RunProgress::Complete(obj) => {
                return Ok(CodeModeOutcome {
                    value: object_ref_to_json(obj.as_ref()),
                    stdout,
                    suspensions,
                    elapsed: start.elapsed(),
                });
            }
            RunProgress::NameLookup(lookup) => {
                let res = if host.allows_function(&lookup.name) {
                    NameLookupResult::Value(MontyObject::function(lookup.name.clone(), None))
                } else {
                    NameLookupResult::Undefined
                };
                progress = lookup
                    .resume(
                        res,
                        PrintWriter::CollectString(&mut stdout, Some(config.max_output_bytes)),
                    )
                    .map_err(|e| SandboxError::CodeModeRuntime(e.to_string()))?;
            }
            RunProgress::FunctionCall(call) => {
                suspensions += 1;
                if suspensions > config.max_suspensions {
                    let exc = MontyException::new(
                        ExcType::RuntimeError,
                        Some(format!(
                            "suspension limit {} exceeded",
                            config.max_suspensions
                        )),
                    );
                    if let Err(abort_err) = call.abort(
                        exc,
                        PrintWriter::CollectString(&mut stdout, Some(config.max_output_bytes)),
                    ) {
                        tracing::debug!(error = %abort_err, "monty aborted on suspension overflow");
                    }
                    return Err(SandboxError::SuspensionLimitExceeded {
                        limit: config.max_suspensions,
                    });
                }
                let (pos_args, kw_args) = decode_call_args(&call.args);
                let result = if !host.allows_function(&call.function_name) {
                    ExtFunctionResult::NotFound(call.function_name.clone())
                } else {
                    match host.call_function(&call.function_name, &pos_args, &kw_args) {
                        Ok(val) => match json_to_monty(&val) {
                            Ok(obj) => ExtFunctionResult::Return(obj),
                            Err(err) => ExtFunctionResult::Error(MontyException::new(
                                ExcType::ValueError,
                                Some(err.to_string()),
                            )),
                        },
                        Err(msg) => ExtFunctionResult::Error(MontyException::new(
                            ExcType::RuntimeError,
                            Some(msg),
                        )),
                    }
                };
                progress = call
                    .resume(
                        result,
                        PrintWriter::CollectString(&mut stdout, Some(config.max_output_bytes)),
                    )
                    .map_err(|e| SandboxError::CodeModeRuntime(e.to_string()))?;
            }
            RunProgress::OsCall(os_call) => {
                let op_name = os_call.function_call.name().to_owned();
                let exc = MontyException::new(
                    ExcType::PermissionError,
                    Some(format!("OS operation `{op_name}` is disabled in Code Mode")),
                );
                if let Err(abort_err) = os_call.abort(
                    exc,
                    PrintWriter::CollectString(&mut stdout, Some(config.max_output_bytes)),
                ) {
                    tracing::debug!(error = %abort_err, op = %op_name, "monty aborted forbidden OS call");
                }
                return Err(SandboxError::CodeModeRuntime(format!(
                    "OS operation `{op_name}` is disabled in Code Mode"
                )));
            }
            RunProgress::ResolveFutures(pending) => {
                let exc = MontyException::new(
                    ExcType::RuntimeError,
                    Some("async futures are not supported in synchronous Code Mode".to_owned()),
                );
                if let Err(abort_err) = pending.abort(
                    exc,
                    PrintWriter::CollectString(&mut stdout, Some(config.max_output_bytes)),
                ) {
                    tracing::debug!(error = %abort_err, "monty aborted async future wait");
                }
                return Err(SandboxError::CodeModeRuntime(
                    "async futures are not supported in synchronous Code Mode".to_owned(),
                ));
            }
        }
    }
}

fn decode_call_args(args: &CallArgs) -> (Vec<Value>, BTreeMap<String, Value>) {
    let pos = args.args().map(object_ref_to_json).collect();
    let mut kwargs = BTreeMap::new();
    for (k, v) in args.kwargs() {
        let key = k
            .as_str()
            .map_or_else(|| object_ref_to_json(k).to_string(), str::to_owned);
        kwargs.insert(key, object_ref_to_json(v));
    }
    (pos, kwargs)
}

fn json_to_monty(value: &Value) -> SandboxResult<MontyObject> {
    match value {
        Value::Null => Ok(MontyObject::none()),
        Value::Bool(b) => Ok(MontyObject::bool(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(MontyObject::int(i))
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u)
                    .map(MontyObject::int)
                    .map_err(|_| SandboxError::InvalidInput(format!("integer `{u}` overflows i64")))
            } else if let Some(f) = n.as_f64() {
                Ok(MontyObject::float(f))
            } else {
                Err(SandboxError::InvalidInput(format!(
                    "unsupported JSON number `{n}`"
                )))
            }
        }
        Value::String(s) => Ok(MontyObject::string(s.clone())),
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(json_to_monty(item)?);
            }
            Ok(MontyObject::list(out))
        }
        Value::Object(map) => {
            let mut pairs = Vec::with_capacity(map.len());
            for (k, v) in map {
                pairs.push((MontyObject::string(k.clone()), json_to_monty(v)?));
            }
            Ok(MontyObject::dict(pairs))
        }
    }
}

fn object_ref_to_json(obj: monty_types::ObjectRef<'_>) -> Value {
    match obj.type_name() {
        "NoneType" => Value::Null,
        "bool" => Value::Bool(obj.as_bool().unwrap_or(false)),
        "int" => obj.as_int().map_or_else(
            || Value::String(obj.py_repr()),
            |i| Value::Number(Number::from(i)),
        ),
        "float" => obj
            .as_float()
            .and_then(Number::from_f64)
            .map_or(Value::Null, Value::Number),
        "str" => Value::String(obj.as_str().unwrap_or_default().to_owned()),
        "list" | "tuple" | "set" | "frozenset" => obj.items().map_or(Value::Null, |items| {
            Value::Array(items.into_iter().map(object_ref_to_json).collect())
        }),
        "dict" => obj.pairs().map_or(Value::Null, |pairs| {
            let mut out = Map::with_capacity(pairs.len());
            for (k, v) in pairs {
                let key = k
                    .as_str()
                    .map_or_else(|| object_ref_to_json(k).to_string(), str::to_owned);
                out.insert(key, object_ref_to_json(v));
            }
            Value::Object(out)
        }),
        _ => Value::String(obj.py_repr()),
    }
}
