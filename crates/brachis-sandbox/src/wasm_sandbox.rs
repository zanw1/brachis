//! Cranelift Wasmtime execution sandbox enforcing fuel metering, epoch interruption,
//! NaN canonicalization, `StoreLimits`, and strict fresh-`Store` isolation per call.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use wasmtime::{
    Config, Engine, Instance, Module, Store, StoreLimits, StoreLimitsBuilder, Strategy, Trap,
    UpdateDeadline,
};

use crate::{SandboxError, SandboxResult};

/// Default fuel budget granted to each Wasm invocation.
pub const DEFAULT_WASM_MAX_FUEL: u64 = 10_000_000;
/// Default linear-memory cap per Wasm `Store` (16 MiB).
pub const DEFAULT_WASM_MAX_MEMORY_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum Wasm table elements per `Store`.
pub const DEFAULT_WASM_MAX_TABLE_ELEMENTS: usize = 1024;
/// Default epoch deadline ticks per invocation when epoch interruption is armed.
pub const DEFAULT_WASM_EPOCH_DEADLINE: u64 = 1;

/// Classification of a Wasm execution trap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WasmTrapReason {
    /// Execution exhausted the configured fuel budget.
    OutOfFuel,
    /// Execution hit the configured epoch interruption deadline.
    EpochInterrupt,
    /// Memory growth or allocation violated `StoreLimits`.
    MemoryLimit,
    /// Any other Wasm trap (division by zero, integer overflow, OOB, unreachable).
    Trap,
}

/// Configuration for [`WasmSandbox`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmSandboxConfig {
    /// Fuel granted to each fresh `Store`.
    pub max_fuel: u64,
    /// Linear memory limit in bytes enforced by `StoreLimitsBuilder`.
    pub max_memory_bytes: usize,
    /// Maximum table elements enforced by `StoreLimitsBuilder`.
    pub max_table_elements: usize,
    /// Maximum instances per `Store`.
    pub max_instances: usize,
    /// Maximum memories per `Store`.
    pub max_memories: usize,
    /// Maximum tables per `Store`.
    pub max_tables: usize,
    /// Epoch deadline ticks relative to the engine's current epoch at call start.
    pub epoch_deadline_ticks: u64,
}

impl Default for WasmSandboxConfig {
    fn default() -> Self {
        Self {
            max_fuel: DEFAULT_WASM_MAX_FUEL,
            max_memory_bytes: DEFAULT_WASM_MAX_MEMORY_BYTES,
            max_table_elements: DEFAULT_WASM_MAX_TABLE_ELEMENTS,
            max_instances: 1,
            max_memories: 1,
            max_tables: 1,
            epoch_deadline_ticks: DEFAULT_WASM_EPOCH_DEADLINE,
        }
    }
}

/// Successful Wasm invocation result with exact fuel accounting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmRunOutcome {
    /// Return value emitted by the exported function.
    pub result_i64: i64,
    /// Exact fuel consumed (`max_fuel - remaining_fuel`).
    pub fuel_consumed: u64,
    /// Fuel remaining at normal return.
    pub fuel_remaining: u64,
    /// Wall-clock duration measured around instantiation and execution.
    pub elapsed: Duration,
}

struct StoreState {
    limits: StoreLimits,
}

/// Deterministic Wasmtime sandbox bound explicitly to Cranelift with fuel metering,
/// epoch interruption, NaN canonicalization, and zero `Store` reuse across calls.
#[derive(Clone)]
pub struct WasmSandbox {
    engine: Engine,
    config: WasmSandboxConfig,
}

impl std::fmt::Debug for WasmSandbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmSandbox")
            .field("config", &self.config)
            .finish()
    }
}

impl WasmSandbox {
    /// Builds a Wasmtime `Engine` explicitly configured with Cranelift, `consume_fuel(true)`,
    /// `epoch_interruption(true)`, and `cranelift_nan_canonicalization(true)`.
    pub fn new(config: WasmSandboxConfig) -> SandboxResult<Self> {
        let mut wt_cfg = Config::new();
        wt_cfg
            .strategy(Strategy::Cranelift)
            .consume_fuel(true)
            .epoch_interruption(true)
            .cranelift_nan_canonicalization(true);
        let engine = Engine::new(&wt_cfg)
            .map_err(|e| SandboxError::WasmInit(format!("failed to create engine: {e}")))?;
        Ok(Self { engine, config })
    }

    /// Returns a handle to the underlying Wasmtime `Engine` (e.g., to trigger `increment_epoch`).
    #[must_use]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Advances the engine epoch counter, interrupting any executing `Store` whose deadline expires.
    pub fn increment_epoch(&self) {
        self.engine.increment_epoch();
    }

    /// Compiles raw Wasm bytecode into a reusable immutable [`Module`].
    pub fn compile_module(&self, wasm_bytes: &[u8]) -> SandboxResult<Module> {
        Module::new(&self.engine, wasm_bytes)
            .map_err(|e| SandboxError::WasmInit(format!("failed to compile Wasm module: {e}")))
    }

    /// Executes an exported `() -> i64` function inside a brand-new isolated `Store`.
    /// The `Store` is dropped unconditionally when this call returns or traps.
    pub fn invoke_i64_nullary(
        &self,
        module: &Module,
        export: &str,
    ) -> SandboxResult<WasmRunOutcome> {
        self.invoke_i64_nullary_with_expiry(module, export, None)
    }

    /// Executes an exported `(i64, i64) -> i64` function inside a brand-new isolated `Store`.
    pub fn invoke_i64_binary(
        &self,
        module: &Module,
        export: &str,
        lhs: i64,
        rhs: i64,
    ) -> SandboxResult<WasmRunOutcome> {
        let (mut store, instance) = self.fresh_store_and_instance(module, None)?;
        let func = instance
            .get_typed_func::<(i64, i64), i64>(&mut store, export)
            .map_err(|e| {
                SandboxError::WasmInit(format!(
                    "missing `(i64, i64) -> i64` export `{export}`: {e}"
                ))
            })?;
        let start = Instant::now();
        match func.call(&mut store, (lhs, rhs)) {
            Ok(val) => Ok(self.finish_outcome(&store, val, start.elapsed())),
            Err(err) => Err(self.classify_trap(&store, err)),
        }
    }

    /// Executes an exported `(f64) -> u64` (e.g., canonical NaN bit pattern check) inside a fresh `Store`.
    pub fn invoke_f64_bits(
        &self,
        module: &Module,
        export: &str,
        input: f64,
    ) -> SandboxResult<WasmRunOutcome> {
        let (mut store, instance) = self.fresh_store_and_instance(module, None)?;
        let func = instance
            .get_typed_func::<f64, i64>(&mut store, export)
            .map_err(|e| {
                SandboxError::WasmInit(format!("missing `(f64) -> i64` export `{export}`: {e}"))
            })?;
        let start = Instant::now();
        match func.call(&mut store, input) {
            Ok(val) => Ok(self.finish_outcome(&store, val, start.elapsed())),
            Err(err) => Err(self.classify_trap(&store, err)),
        }
    }

    /// Executes an exported `() -> i64` function while an isolated per-call watchdog enforces
    /// `wall_timeout`. Uses a per-`Store` `epoch_deadline_callback` keyed by an atomic expiry flag
    /// so concurrent calls on cloned [`WasmSandbox`] handles never cross-interrupt each other.
    pub fn invoke_i64_with_timeout(
        &self,
        module: &Module,
        export: &str,
        wall_timeout: Duration,
    ) -> SandboxResult<WasmRunOutcome> {
        let engine = self.engine.clone();
        let done = Arc::new(AtomicBool::new(false));
        let expired = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let expired_bg = Arc::clone(&expired);
        let handle = std::thread::spawn(move || {
            let deadline = Instant::now() + wall_timeout;
            while Instant::now() < deadline {
                if done_bg.load(Ordering::Acquire) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(2).min(wall_timeout));
            }
            if !done_bg.load(Ordering::Acquire) {
                expired_bg.store(true, Ordering::Release);
                // Keep bumping until the timed call exits so a sibling Continue(1) can never outrun it.
                while !done_bg.load(Ordering::Acquire) {
                    engine.increment_epoch();
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        });
        let result = self.invoke_i64_nullary_with_expiry(module, export, Some(expired));
        done.store(true, Ordering::Release);
        if let Err(join_err) = handle.join() {
            tracing::debug!(?join_err, "wasm epoch watchdog thread panicked");
        }
        result
    }

    fn invoke_i64_nullary_with_expiry(
        &self,
        module: &Module,
        export: &str,
        expired_flag: Option<Arc<AtomicBool>>,
    ) -> SandboxResult<WasmRunOutcome> {
        let (mut store, instance) = self.fresh_store_and_instance(module, expired_flag)?;
        let func = instance
            .get_typed_func::<(), i64>(&mut store, export)
            .map_err(|e| {
                SandboxError::WasmInit(format!("missing `() -> i64` export `{export}`: {e}"))
            })?;
        let start = Instant::now();
        match func.call(&mut store, ()) {
            Ok(val) => Ok(self.finish_outcome(&store, val, start.elapsed())),
            Err(err) => Err(self.classify_trap(&store, err)),
        }
    }

    fn fresh_store_and_instance(
        &self,
        module: &Module,
        expired_flag: Option<Arc<AtomicBool>>,
    ) -> SandboxResult<(Store<StoreState>, Instance)> {
        let limits = StoreLimitsBuilder::new()
            .memory_size(self.config.max_memory_bytes)
            .table_elements(self.config.max_table_elements)
            .instances(self.config.max_instances)
            .memories(self.config.max_memories)
            .tables(self.config.max_tables)
            .trap_on_grow_failure(true)
            .build();
        let mut store = Store::new(&self.engine, StoreState { limits });
        store.limiter(|state| &mut state.limits);
        store
            .set_fuel(self.config.max_fuel)
            .map_err(|e| SandboxError::WasmInit(format!("failed to set fuel: {e}")))?;
        store.set_epoch_deadline(self.config.epoch_deadline_ticks.max(1));
        if let Some(flag) = expired_flag {
            store.epoch_deadline_callback(move |_ctx| {
                if flag.load(Ordering::Acquire) {
                    Ok(UpdateDeadline::Interrupt)
                } else {
                    Ok(UpdateDeadline::Continue(1))
                }
            });
        }
        let instance =
            Instance::new(&mut store, module, &[]).map_err(|e| self.classify_trap(&store, e))?;
        Ok((store, instance))
    }

    fn finish_outcome(
        &self,
        store: &Store<StoreState>,
        result_i64: i64,
        elapsed: Duration,
    ) -> WasmRunOutcome {
        let fuel_remaining = store.get_fuel().unwrap_or(0);
        let fuel_consumed = self.config.max_fuel.saturating_sub(fuel_remaining);
        WasmRunOutcome {
            result_i64,
            fuel_consumed,
            fuel_remaining,
            elapsed,
        }
    }

    fn classify_trap(&self, store: &Store<StoreState>, err: wasmtime::Error) -> SandboxError {
        let fuel_remaining = store.get_fuel().unwrap_or(0);
        let fuel_consumed = self.config.max_fuel.saturating_sub(fuel_remaining);
        let detail = format!("{err:#}");
        let reason = match err.downcast_ref::<Trap>() {
            Some(Trap::OutOfFuel) => WasmTrapReason::OutOfFuel,
            Some(Trap::Interrupt) => WasmTrapReason::EpochInterrupt,
            _ => {
                let msg = detail.to_ascii_lowercase();
                if msg.contains("memory")
                    && (msg.contains("limit") || msg.contains("grow") || msg.contains("growth"))
                {
                    WasmTrapReason::MemoryLimit
                } else {
                    WasmTrapReason::Trap
                }
            }
        };
        SandboxError::WasmTrap {
            reason,
            detail,
            fuel_consumed,
        }
    }
}
