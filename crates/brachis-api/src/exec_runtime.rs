//! Pluggable Code Mode execution trait with Monty (Python) and bounded Rhai runtimes.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use brachis_sandbox::{CodeModeConfig, CodeModeHost, run_code_mode};
use rhai::{Dynamic, Engine, EvalAltResult, Map, Scope};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::ApiError;

/// Resource bounds enforced by [`ExecRuntime`] implementations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecLimits {
    /// Maximum script source length in UTF-8 bytes.
    pub max_script_bytes: usize,
    /// Maximum VM operations allowed per script execution.
    pub max_operations: u64,
    /// Maximum AST expression nesting depth.
    pub max_expr_depth: usize,
    /// Maximum call stack depth.
    pub max_call_levels: usize,
    /// Maximum string literal/value length in bytes.
    pub max_string_size: usize,
    /// Maximum array element count.
    pub max_array_size: usize,
    /// Maximum map entry count.
    pub max_map_size: usize,
    /// Maximum host service calls permitted during one script run.
    pub max_host_calls: usize,
}

impl Default for ExecLimits {
    fn default() -> Self {
        Self {
            max_script_bytes: 32 * 1024,
            max_operations: 200_000,
            max_expr_depth: 32,
            max_call_levels: 16,
            max_string_size: 512 * 1024,
            max_array_size: 8_192,
            max_map_size: 4_096,
            max_host_calls: 32,
        }
    }
}

/// Request executed inside a pluggable [`ExecRuntime`].
#[derive(Debug, Clone)]
pub struct ExecRequest {
    pub language: String,
    pub script: String,
    pub vars: Value,
    pub limits: ExecLimits,
    pub dry_run: bool,
}

/// Output captured from a single Code Mode script run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecResult {
    pub runtime: String,
    pub value: Value,
    pub host_calls: usize,
    pub logs: Vec<String>,
    pub dry_run: bool,
}

/// Host bridge invoked by Code Mode scripts to call `BrachisService` commands synchronously.
pub trait HostCallBridge: Send + Sync + 'static {
    /// Executes a domain command (`workspace`, `evolve`, `evaluate`, `synthesize`, `diagnose`).
    fn call(&self, domain: &str, args: Value) -> Result<Value, ApiError>;
    /// Reads a `brachis://` resource URI.
    fn read_resource(&self, uri: &str) -> Result<String, ApiError>;
}

/// Pluggable execution runtime interface for `ExecCommand`.
#[async_trait]
pub trait ExecRuntime: Send + Sync + 'static {
    /// Short identifier of this runtime (for example `"rhai"`).
    fn name(&self) -> &'static str;

    /// Executes `request` with controlled access to `bridge`.
    async fn execute(
        &self,
        request: ExecRequest,
        bridge: Arc<dyn HostCallBridge>,
    ) -> Result<ExecResult, ApiError>;
}

/// Safe resource-bounded built-in Rhai Code Mode runtime (zero filesystem/network/process APIs).
#[derive(Debug, Default, Clone)]
pub struct RhaiExecRuntime;

impl RhaiExecRuntime {
    /// Creates a new bounded Rhai Code Mode runtime.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

/// Monty-backed sandboxed Python Code Mode runtime bridging host calls to [`HostCallBridge`].
#[derive(Debug, Default, Clone)]
pub struct MontyExecRuntime;

impl MontyExecRuntime {
    /// Creates a new Monty Python Code Mode runtime.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

struct MontyBridgeHost {
    bridge: Arc<dyn HostCallBridge>,
    logs: Arc<Mutex<Vec<String>>>,
    calls: usize,
    max_calls: usize,
}

impl CodeModeHost for MontyBridgeHost {
    fn allows_function(&self, name: &str) -> bool {
        matches!(
            name,
            "workspace"
                | "evolve"
                | "evaluate"
                | "synthesize"
                | "diagnose"
                | "call"
                | "read_resource"
                | "log"
        )
    }

    fn call_function(
        &mut self,
        name: &str,
        args: &[Value],
        kwargs: &BTreeMap<String, Value>,
    ) -> Result<Value, String> {
        if name == "log" {
            let msg = args
                .first()
                .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
                .unwrap_or_default();
            if let Ok(mut guard) = self.logs.lock()
                && guard.len() < 128
            {
                guard.push(msg);
            }
            return Ok(Value::Null);
        }
        if self.calls >= self.max_calls {
            return Err(format!(
                "exec host_calls limit exceeded ({})",
                self.max_calls
            ));
        }
        self.calls += 1;
        match name {
            "read_resource" => {
                let uri = args
                    .first()
                    .and_then(Value::as_str)
                    .or_else(|| kwargs.get("uri").and_then(Value::as_str))
                    .ok_or_else(|| "read_resource requires string uri argument".to_owned())?;
                self.bridge
                    .read_resource(uri)
                    .map(|raw| serde_json::from_str::<Value>(&raw).unwrap_or(Value::String(raw)))
                    .map_err(|e| e.to_string())
            }
            "call" => {
                let domain = args
                    .first()
                    .and_then(Value::as_str)
                    .ok_or_else(|| "call requires (domain, args_dict)".to_owned())?;
                let mut payload = args
                    .get(1)
                    .cloned()
                    .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                if let Value::Object(ref mut map) = payload {
                    for (k, v) in kwargs {
                        map.entry(k.clone()).or_insert_with(|| v.clone());
                    }
                }
                self.bridge.call(domain, payload).map_err(|e| e.to_string())
            }
            domain => {
                let mut payload = if let Some(first) = args.first() {
                    first.clone()
                } else {
                    Value::Object(serde_json::Map::new())
                };
                if let Value::Object(ref mut map) = payload {
                    for (k, v) in kwargs {
                        map.entry(k.clone()).or_insert_with(|| v.clone());
                    }
                }
                self.bridge.call(domain, payload).map_err(|e| e.to_string())
            }
        }
    }
}

#[async_trait]
impl ExecRuntime for MontyExecRuntime {
    fn name(&self) -> &'static str {
        "monty"
    }

    async fn execute(
        &self,
        request: ExecRequest,
        bridge: Arc<dyn HostCallBridge>,
    ) -> Result<ExecResult, ApiError> {
        if request.script.len() > request.limits.max_script_bytes {
            return Err(ApiError::InvalidInput(format!(
                "script size {} exceeds limit {} bytes",
                request.script.len(),
                request.limits.max_script_bytes
            )));
        }
        let limits = request.limits.clone();
        let script = request.script;
        let vars = request.vars;
        let dry_run = request.dry_run;
        tokio::task::spawn_blocking(move || {
            let mut inputs = BTreeMap::new();
            inputs.insert("vars".to_owned(), vars);
            inputs.insert("dry_run".to_owned(), Value::Bool(dry_run));
            let cfg = CodeModeConfig {
                script_name: "brachis_exec.py".to_owned(),
                max_memory_bytes: 16 * 1024 * 1024,
                max_turn_duration: Duration::from_secs(2),
                max_feed_duration: Duration::from_secs(5),
                max_recursion_depth: limits.max_call_levels.max(32),
                max_suspensions: limits.max_host_calls.saturating_add(16),
                max_output_bytes: limits.max_string_size,
            };
            let logs = Arc::new(Mutex::new(Vec::<String>::new()));
            let mut host = MontyBridgeHost {
                bridge,
                logs: Arc::clone(&logs),
                calls: 0,
                max_calls: limits.max_host_calls,
            };
            let out = run_code_mode(&script, &inputs, &cfg, &mut host)
                .map_err(|err| ApiError::InvalidInput(format!("monty execution error: {err}")))?;
            let mut captured = logs.lock().map(|g| g.clone()).unwrap_or_default();
            if !out.stdout.is_empty() && captured.len() < 128 {
                captured.push(out.stdout);
            }
            Ok(ExecResult {
                runtime: "monty".to_owned(),
                value: out.value,
                host_calls: host.calls,
                logs: captured,
                dry_run,
            })
        })
        .await
        .map_err(|err| ApiError::Internal(format!("monty exec runtime join error: {err}")))?
    }
}

/// Default dispatcher routing `"python" | "py" | "monty"` to [`MontyExecRuntime`] and
/// `"rhai"` (or empty legacy language) to [`RhaiExecRuntime`].
#[derive(Debug, Default, Clone)]
pub struct MultiExecRuntime {
    monty: MontyExecRuntime,
    rhai: RhaiExecRuntime,
}

impl MultiExecRuntime {
    /// Creates a composite runtime supporting both Python (`monty`) and `rhai`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            monty: MontyExecRuntime::new(),
            rhai: RhaiExecRuntime::new(),
        }
    }
}

#[async_trait]
impl ExecRuntime for MultiExecRuntime {
    fn name(&self) -> &'static str {
        "monty+rhai"
    }

    async fn execute(
        &self,
        request: ExecRequest,
        bridge: Arc<dyn HostCallBridge>,
    ) -> Result<ExecResult, ApiError> {
        let lang = request.language.trim().to_ascii_lowercase();
        match lang.as_str() {
            "python" | "py" | "monty" => self.monty.execute(request, bridge).await,
            "" | "rhai" => self.rhai.execute(request, bridge).await,
            other => Err(ApiError::unknown_value(
                "exec language",
                other,
                &["python", "monty", "rhai"],
            )),
        }
    }
}

fn json_to_dynamic(value: &Value) -> Dynamic {
    match value {
        Value::Null => Dynamic::UNIT,
        Value::Bool(b) => Dynamic::from(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Dynamic::from(i)
            } else if let Some(u) = n.as_u64() {
                Dynamic::from(u as i64)
            } else {
                Dynamic::from(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => Dynamic::from(s.clone()),
        Value::Array(items) => {
            let arr: rhai::Array = items.iter().map(json_to_dynamic).collect();
            Dynamic::from_array(arr)
        }
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                out.insert(k.clone().into(), json_to_dynamic(v));
            }
            Dynamic::from_map(out)
        }
    }
}

fn dynamic_to_json(value: &Dynamic) -> Value {
    rhai::serde::from_dynamic::<Value>(value).unwrap_or_else(|_| Value::String(value.to_string()))
}

fn call_bridge_guarded(
    bridge: &Arc<dyn HostCallBridge>,
    counter: &Arc<AtomicUsize>,
    max_calls: usize,
    domain: &str,
    args: Dynamic,
) -> Result<Dynamic, Box<EvalAltResult>> {
    let used = counter.fetch_add(1, Ordering::SeqCst);
    if used >= max_calls {
        return Err(format!("exec host_calls limit exceeded ({max_calls})").into());
    }
    let json_args = dynamic_to_json(&args);
    let out = bridge
        .call(domain, json_args)
        .map_err(|err| err.to_string())?;
    Ok(json_to_dynamic(&out))
}

fn read_resource_guarded(
    bridge: &Arc<dyn HostCallBridge>,
    counter: &Arc<AtomicUsize>,
    max_calls: usize,
    uri: &str,
) -> Result<Dynamic, Box<EvalAltResult>> {
    let used = counter.fetch_add(1, Ordering::SeqCst);
    if used >= max_calls {
        return Err(format!("exec host_calls limit exceeded ({max_calls})").into());
    }
    let text = bridge.read_resource(uri).map_err(|err| err.to_string())?;
    Ok(Dynamic::from(text))
}

#[async_trait]
impl ExecRuntime for RhaiExecRuntime {
    fn name(&self) -> &'static str {
        "rhai"
    }

    async fn execute(
        &self,
        request: ExecRequest,
        bridge: Arc<dyn HostCallBridge>,
    ) -> Result<ExecResult, ApiError> {
        let lang = request.language.trim().to_ascii_lowercase();
        if !lang.is_empty() && lang != "rhai" {
            return Err(ApiError::unknown_value(
                "exec language",
                &request.language,
                &["rhai"],
            ));
        }
        if request.script.len() > request.limits.max_script_bytes {
            return Err(ApiError::InvalidInput(format!(
                "script size {} exceeds limit {} bytes",
                request.script.len(),
                request.limits.max_script_bytes
            )));
        }

        let limits = request.limits.clone();
        let script = request.script;
        let vars = request.vars;
        let dry_run = request.dry_run;

        tokio::task::spawn_blocking(move || {
            let mut engine = Engine::new();
            engine.set_max_operations(limits.max_operations);
            engine.set_max_expr_depths(limits.max_expr_depth, limits.max_expr_depth);
            engine.set_max_call_levels(limits.max_call_levels);
            engine.set_max_string_size(limits.max_string_size);
            engine.set_max_array_size(limits.max_array_size);
            engine.set_max_map_size(limits.max_map_size);
            engine.disable_symbol("eval");

            let logs = Arc::new(Mutex::new(Vec::<String>::new()));
            let log_buf = Arc::clone(&logs);
            engine.register_fn("log", move |msg: &str| {
                if let Ok(mut guard) = log_buf.lock()
                    && guard.len() < 128
                {
                    guard.push(msg.to_owned());
                }
            });

            let calls = Arc::new(AtomicUsize::new(0));
            let max_calls = limits.max_host_calls;

            for domain in ["workspace", "evolve", "evaluate", "synthesize", "diagnose"] {
                let b = Arc::clone(&bridge);
                let c = Arc::clone(&calls);
                engine.register_fn(domain, move |args: Dynamic| {
                    call_bridge_guarded(&b, &c, max_calls, domain, args)
                });
            }
            {
                let b = Arc::clone(&bridge);
                let c = Arc::clone(&calls);
                engine.register_fn("call", move |domain: &str, args: Dynamic| {
                    call_bridge_guarded(&b, &c, max_calls, domain, args)
                });
            }
            {
                let b = Arc::clone(&bridge);
                let c = Arc::clone(&calls);
                engine.register_fn("read_resource", move |uri: &str| {
                    read_resource_guarded(&b, &c, max_calls, uri)
                });
            }

            let mut scope = Scope::new();
            scope.push("vars", json_to_dynamic(&vars));
            scope.push("dry_run", dry_run);

            let result = engine
                .eval_with_scope::<Dynamic>(&mut scope, &script)
                .map_err(|err| ApiError::InvalidInput(format!("rhai execution error: {err}")))?;
            let captured_logs = logs.lock().map(|g| g.clone()).unwrap_or_default();

            Ok(ExecResult {
                runtime: "rhai".to_owned(),
                value: dynamic_to_json(&result),
                host_calls: calls.load(Ordering::SeqCst),
                logs: captured_logs,
                dry_run,
            })
        })
        .await
        .map_err(|err| ApiError::Internal(format!("exec runtime join error: {err}")))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBridge;

    impl HostCallBridge for MockBridge {
        fn call(&self, domain: &str, args: Value) -> Result<Value, ApiError> {
            Ok(serde_json::json!({"domain": domain, "args": args}))
        }

        fn read_resource(&self, uri: &str) -> Result<String, ApiError> {
            Ok(format!("resource:{uri}"))
        }
    }

    #[tokio::test]
    async fn rhai_exec_enforces_op_and_host_call_limits() {
        let rt = RhaiExecRuntime::new();
        let ok = rt
            .execute(
                ExecRequest {
                    language: "rhai".to_owned(),
                    script: r#"
                        let r = workspace(#{ action: "list_runs" });
                        let s = read_resource("brachis://workspace/config");
                        log("ok");
                        #{ call_domain: r.domain, res: s, x: vars.n + 1 }
                    "#
                    .to_owned(),
                    vars: serde_json::json!({ "n": 41 }),
                    limits: ExecLimits::default(),
                    dry_run: true,
                },
                Arc::new(MockBridge),
            )
            .await
            .expect("valid script");
        assert_eq!(ok.host_calls, 2);
        assert_eq!(ok.value["x"], 42);
        assert_eq!(ok.value["call_domain"], "workspace");
        assert_eq!(ok.logs, vec!["ok"]);

        let loop_err = rt
            .execute(
                ExecRequest {
                    language: "rhai".to_owned(),
                    script: "let i = 0; while i < 100000 { i += 1; } i".to_owned(),
                    vars: Value::Null,
                    limits: ExecLimits {
                        max_operations: 200,
                        ..ExecLimits::default()
                    },
                    dry_run: true,
                },
                Arc::new(MockBridge),
            )
            .await
            .expect_err("op limit must fire");
        assert!(loop_err.to_string().contains("rhai execution error"));

        let call_err = rt
            .execute(
                ExecRequest {
                    language: "rhai".to_owned(),
                    script: r#"
                        workspace(#{ action: "list_runs" });
                        workspace(#{ action: "list_runs" });
                    "#
                    .to_owned(),
                    vars: Value::Null,
                    limits: ExecLimits {
                        max_host_calls: 1,
                        ..ExecLimits::default()
                    },
                    dry_run: true,
                },
                Arc::new(MockBridge),
            )
            .await
            .expect_err("host call limit must fire");
        assert!(call_err.to_string().contains("host_calls limit"));
    }

    struct JsonResourceBridge;

    impl HostCallBridge for JsonResourceBridge {
        fn call(&self, domain: &str, args: Value) -> Result<Value, ApiError> {
            Ok(serde_json::json!({"domain": domain, "args": args}))
        }

        fn read_resource(&self, uri: &str) -> Result<String, ApiError> {
            if uri.contains("config") {
                Ok(r#"{"state_dir":".brachis","runs":[{"id":"r1"}]}"#.to_owned())
            } else {
                Ok("plain-text-resource".to_owned())
            }
        }
    }

    #[tokio::test]
    async fn monty_exec_runs_python_code_mode_and_bridges_host_calls() {
        let rt = MultiExecRuntime::new();
        let out = rt
            .execute(
                ExecRequest {
                    language: "python".to_owned(),
                    script: "r = workspace(action='list_runs')\ncfg = read_resource('brachis://workspace/config')\ntxt = read_resource('brachis://docs/raw')\nlog('py-ok')\n{'domain': r['domain'], 'state_dir': cfg['state_dir'], 'first_run': cfg['runs'][0]['id'], 'raw': txt, 'x': vars['n'] + 1}".to_owned(),
                    vars: serde_json::json!({ "n": 41 }),
                    limits: ExecLimits::default(),
                    dry_run: true,
                },
                Arc::new(JsonResourceBridge),
            )
            .await
            .expect("valid monty script");
        assert_eq!(out.runtime, "monty");
        assert_eq!(out.host_calls, 3);
        assert_eq!(out.value["x"], 42);
        assert_eq!(out.value["domain"], "workspace");
        assert_eq!(out.value["state_dir"], ".brachis");
        assert_eq!(out.value["first_run"], "r1");
        assert_eq!(out.value["raw"], "plain-text-resource");
        assert_eq!(out.logs, vec!["py-ok"]);
    }

    #[tokio::test]
    async fn rhai_default_limits_handle_large_maps_and_arrays() {
        let rt = RhaiExecRuntime::new();
        let out = rt
            .execute(
                ExecRequest {
                    language: "rhai".to_owned(),
                    script: r#"
                        let m = #{};
                        let arr = [];
                        for i in 0..400 {
                            m["k" + i] = i;
                            arr.push(i);
                        }
                        #{ map_len: m.len(), arr_len: arr.len() }
                    "#
                    .to_owned(),
                    vars: Value::Null,
                    limits: ExecLimits::default(),
                    dry_run: true,
                },
                Arc::new(MockBridge),
            )
            .await
            .expect("large map/array should fit default Rhai limits");
        assert_eq!(out.value["map_len"], 400);
        assert_eq!(out.value["arr_len"], 400);
    }
}
