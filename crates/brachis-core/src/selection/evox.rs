//! EvoX sliding-window stagnation monitor, frontier-weighted fitness, policy IR validator, and zero-IO Rhai sandbox.

use crate::error::{BrachisError, Result};
use crate::model::{AdaptiveSignal, VariationOpKind, WindowMetrics};
use rhai::{Dynamic, Engine, Map as RhaiMap, Scope, module_resolvers::DummyModuleResolver};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Computes EvoX `LogWindowScorer` fitness: `improvement * (1 + ln(1 + max(0, s_start))) / sqrt(max(1, W))`.
#[must_use]
pub fn frontier_weighted_fitness(s_start: f64, s_end: f64, window_len: usize) -> f64 {
    (s_end.max(s_start) - s_start) * (1.0 + (1.0 + s_start.max(0.0)).ln())
        / (window_len.max(1) as f64).sqrt()
}

/// Computes the deterministic SHA-256 hex digest for a Rhai policy script.
#[must_use]
pub fn policy_script_hash(script: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(script.as_bytes());
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push(HEX[(b >> 4) as usize] as char);
        hex.push(HEX[(b & 0x0f) as usize] as char);
    }
    hex
}

/// Sliding-window stagnation monitor triggering strategy evolution when `Delta < tau`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowMonitor {
    window_size: usize,
    improvement_threshold: f64,
    scores: VecDeque<f64>,
    start_score: Option<f64>,
    start_iteration: u64,
}

impl WindowMonitor {
    /// Creates a new monitor with window length `window_size` and threshold `tau`.
    #[must_use]
    pub fn new(window_size: usize, improvement_threshold: f64) -> Self {
        Self {
            window_size: window_size.max(1),
            improvement_threshold,
            scores: VecDeque::new(),
            start_score: None,
            start_iteration: 0,
        }
    }
    /// Returns the configured sliding window length.
    #[must_use]
    pub const fn window_size(&self) -> usize {
        self.window_size
    }
    /// Returns the minimum score delta threshold below which the window is stagnating.
    #[must_use]
    pub const fn improvement_threshold(&self) -> f64 {
        self.improvement_threshold
    }
    /// Returns the buffered best-score observations in the current window.
    #[must_use]
    pub fn scores(&self) -> &VecDeque<f64> {
        &self.scores
    }
    /// Returns the baseline score recorded at the start of this epoch.
    #[must_use]
    pub const fn start_score(&self) -> Option<f64> {
        self.start_score
    }
    /// Returns the iteration index at which this epoch started.
    #[must_use]
    pub const fn start_iteration(&self) -> u64 {
        self.start_iteration
    }
    /// Exports window monitor state for SQLite persistence.
    pub fn export_state(&self) -> Result<serde_json::Value> {
        Ok(serde_json::to_value(self)?)
    }
    /// Restores window monitor state from persisted JSON.
    pub fn import_state(&mut self, value: &serde_json::Value) -> Result<()> {
        let restored: Self = serde_json::from_value(value.clone())?;
        *self = restored;
        Ok(())
    }
    /// Resets the window baseline for a new strategy evaluation epoch.
    pub fn reset(&mut self, start_score: f64, start_iteration: u64) {
        self.start_score = Some(start_score);
        self.start_iteration = start_iteration;
        self.scores.clear();
    }
    /// Appends the latest best score observation into the sliding window.
    pub fn record(&mut self, best_score: f64) {
        if self.start_score.is_none() {
            self.start_score = Some(best_score);
        }
        self.scores.push_back(best_score);
        while self.scores.len() > self.window_size {
            self.scores.pop_front();
        }
    }
    /// Returns `(running_best - start_score)` over the current window.
    #[must_use]
    pub fn delta(&self) -> f64 {
        self.start_score
            .map_or(0.0, |s| self.scores.iter().copied().fold(s, f64::max) - s)
    }
    /// Returns `true` when the window is full and `delta < improvement_threshold`.
    #[must_use]
    pub fn is_stagnating(&self) -> bool {
        self.scores.len() >= self.window_size && self.delta() < self.improvement_threshold
    }
    /// Evaluates the current window with [`frontier_weighted_fitness`].
    #[must_use]
    pub fn window_fitness(&self) -> f64 {
        self.start_score.map_or(0.0, |s| {
            frontier_weighted_fitness(
                s,
                self.scores.iter().copied().fold(s, f64::max),
                self.scores.len().max(1),
            )
        })
    }
}

/// Typed declarative IR for evolved search policies (validated before activation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyPolicyIr {
    #[serde(default)]
    pub parent_strategy: Option<String>,
    pub exploration_ratio: f64,
    pub exploitation_ratio: f64,
    pub migration_rate: f64,
    pub exploration_coeff: f64,
    #[serde(default)]
    pub operator_weights: BTreeMap<VariationOpKind, f64>,
    #[serde(default)]
    pub max_depth: Option<usize>,
    #[serde(default)]
    pub rationale: String,
}

fn check_bounded(val: f64, lo: f64, hi: f64, label: &str) -> Result<()> {
    if !val.is_finite() || val < lo || val > hi {
        return Err(BrachisError::Policy(format!(
            "{label}={val} must be finite in [{lo}, {hi}]"
        )));
    }
    Ok(())
}

/// Validates safety invariants and probability bounds on a [`StrategyPolicyIr`].
pub fn validate_policy_ir(ir: &StrategyPolicyIr) -> Result<()> {
    const KNOWN: &[&str] = &[
        "three_way_ratio",
        "power_law",
        "sigmoid_mad",
        "pareto_frequency",
        "ada_local",
        "norm_uct",
        "rank_inverse",
        "pairwise_contrast",
        "lexicase",
        "adaptive_boltzmann",
    ];
    if let Some(ref ps) = ir.parent_strategy
        && !KNOWN.contains(&ps.as_str())
    {
        return Err(BrachisError::Policy(format!(
            "unknown parent_strategy '{ps}'"
        )));
    }
    check_bounded(ir.exploration_ratio, 0.0, 1.0, "exploration_ratio")?;
    check_bounded(ir.exploitation_ratio, 0.0, 1.0, "exploitation_ratio")?;
    if ir.exploration_ratio + ir.exploitation_ratio > 1.0 + 1e-9 {
        return Err(BrachisError::Policy(
            "exploration_ratio + exploitation_ratio must not exceed 1.0".into(),
        ));
    }
    check_bounded(ir.migration_rate, 0.0, 1.0, "migration_rate")?;
    check_bounded(ir.exploration_coeff, 0.0, 10.0, "exploration_coeff")?;
    for (op, &w) in &ir.operator_weights {
        check_bounded(w, 0.0, 100.0, &format!("weight for operator {op:?}"))?;
    }
    Ok(())
}

/// Output produced by evaluating a sandboxed Rhai strategy policy script.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyEvalResult {
    pub script_hash: String,
    pub exploration_coeff: f64,
    pub migration_urgency: f64,
    pub prune_ratio: Option<f64>,
    pub operator_weights: BTreeMap<String, f64>,
}

/// Deterministic, zero-IO Rhai sandbox for evaluating untrusted strategy scripts.
pub struct RhaiPolicySandbox {
    max_operations: u64,
    max_call_levels: usize,
    max_expr_depth: usize,
    engine: Engine,
}

impl Default for RhaiPolicySandbox {
    fn default() -> Self {
        Self::new(10_000)
    }
}

impl RhaiPolicySandbox {
    /// Builds a sandboxed Rhai engine with `max_operations`, no IO, no imports, and no `eval`.
    #[must_use]
    pub fn new(max_operations: u64) -> Self {
        let mut engine = Engine::new();
        engine.set_max_operations(max_operations);
        engine.set_max_call_levels(16);
        engine.set_max_expr_depths(32, 32);
        engine.set_max_string_size(4096);
        engine.set_max_array_size(256);
        engine.set_max_map_size(128);
        engine.set_allow_shadowing(false);
        engine.set_module_resolver(DummyModuleResolver::new());
        engine.disable_symbol("eval");
        engine.on_print(|_| {});
        engine.on_debug(|_, _, _| {});
        Self {
            max_operations,
            max_call_levels: 16,
            max_expr_depth: 32,
            engine,
        }
    }

    /// Returns the enforced maximum Rhai operations budget per evaluation.
    #[must_use]
    pub const fn max_operations(&self) -> u64 {
        self.max_operations
    }

    /// Returns the enforced maximum Rhai function call nesting depth.
    #[must_use]
    pub const fn max_call_levels(&self) -> usize {
        self.max_call_levels
    }

    /// Returns the enforced maximum Rhai expression AST depth.
    #[must_use]
    pub const fn max_expr_depth(&self) -> usize {
        self.max_expr_depth
    }

    /// Evaluates `script` against read-only `signal` and `window` values with panic/op guards.
    pub fn evaluate_policy(
        &self,
        script: &str,
        signal: &AdaptiveSignal,
        window: &WindowMetrics,
    ) -> Result<PolicyEvalResult> {
        let script_hash = policy_script_hash(script);
        let ast = self
            .engine
            .compile(script)
            .map_err(|e| BrachisError::Policy(format!("rhai compile error: {e}")))?;
        let mut scope = Scope::new();
        scope.push("iteration", signal.iteration as i64);
        scope.push("improvement_rate", signal.improvement_rate);
        scope.push("global_progress", signal.global_progress);
        scope.push("diversity", signal.diversity);
        scope.push("stagnation_steps", signal.stagnation_steps as i64);
        scope.push("exploration_temp", signal.exploration_temperature);
        scope.push("score_delta", window.score_delta);
        scope.push("mean_reward", window.mean_reward);
        scope.push("window_evals", window.evaluations as i64);
        scope.push(
            "beta",
            signal
                .metadata
                .get("beta")
                .copied()
                .unwrap_or(signal.global_progress),
        );
        scope.push(
            "wave",
            signal.metadata.get("wave").copied().unwrap_or(0.0) as i64,
        );
        scope.push(
            "stall_waves",
            signal.metadata.get("stall_waves").copied().unwrap_or(0.0) as i64,
        );
        scope.push(
            "active_branches",
            signal
                .metadata
                .get("active_branches")
                .copied()
                .unwrap_or(0.0) as i64,
        );
        let result: Dynamic = catch_unwind(AssertUnwindSafe(|| {
            self.engine.eval_ast_with_scope(&mut scope, &ast)
        }))
        .map_err(|_| BrachisError::Policy("rhai policy panicked during evaluation".into()))?
        .map_err(|e| BrachisError::Policy(format!("rhai runtime error: {e}")))?;
        let map: RhaiMap = result
            .try_cast()
            .ok_or_else(|| BrachisError::Policy("rhai policy script must return a map".into()))?;
        let exploration_coeff = read_bounded_f64(&map, "exploration_coeff", 1.0, 0.0, 10.0)?;
        let migration_urgency = read_bounded_f64(&map, "migration_urgency", 0.0, 0.0, 1.0)?;
        let prune_ratio = if map.contains_key("prune_ratio") {
            Some(read_bounded_f64(&map, "prune_ratio", 0.0, 0.0, 0.95)?)
        } else {
            None
        };
        let mut operator_weights = BTreeMap::new();
        if let Some(wd) = map.get("operator_weights") {
            let wmap = wd
                .clone()
                .try_cast::<RhaiMap>()
                .ok_or_else(|| BrachisError::Policy("operator_weights must be a map".into()))?;
            for (k, v) in wmap {
                let f = dyn_to_f64(&v).ok_or_else(|| {
                    BrachisError::Policy(format!("operator_weights[{k}] must be numeric"))
                })?;
                check_bounded(f, 0.0, 100.0, &format!("operator_weights[{k}]"))?;
                operator_weights.insert(k.to_string(), f);
            }
        }
        Ok(PolicyEvalResult {
            script_hash,
            exploration_coeff,
            migration_urgency,
            prune_ratio,
            operator_weights,
        })
    }
}

fn read_bounded_f64(map: &RhaiMap, key: &str, default: f64, lo: f64, hi: f64) -> Result<f64> {
    let Some(val) = map.get(key) else {
        return Ok(default);
    };
    let f = dyn_to_f64(val)
        .ok_or_else(|| BrachisError::Policy(format!("policy field '{key}' must be numeric")))?;
    check_bounded(f, lo, hi, &format!("policy field '{key}'"))?;
    Ok(f)
}

fn dyn_to_f64(v: &Dynamic) -> Option<f64> {
    v.as_float()
        .ok()
        .or_else(|| v.as_int().ok().map(|i| i as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scorer_matches_upstream_log_window_formula() {
        assert!((frontier_weighted_fitness(2.0, 4.0, 10) - 1.3272789515619996).abs() < 1e-12);
        assert!((frontier_weighted_fitness(0.0, 1.5, 9) - 0.5).abs() < 1e-12);
        assert!((frontier_weighted_fitness(-3.0, 0.5, 4) - 1.75).abs() < 1e-12);
        assert!((frontier_weighted_fitness(5.0, 4.5, 3) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn rhai_sandbox_evaluates_and_stops_runaway_loops() {
        let sb = RhaiPolicySandbox::new(500);
        let sig = AdaptiveSignal {
            stagnation_steps: 10,
            exploration_temperature: 0.4,
            ..AdaptiveSignal::default()
        };
        let win = WindowMetrics::default();
        let script = "#{ exploration_coeff: if stagnation_steps > 5 { 2.0 } else { 0.8 }, migration_urgency: 0.5, operator_weights: #{ diff: 1.5, e1_explore: 2.0 } }";
        let res = sb.evaluate_policy(script, &sig, &win).unwrap();
        assert!((res.exploration_coeff - 2.0).abs() < 1e-12);
        assert_eq!(res.script_hash.len(), 64);
        assert!(
            sb.evaluate_policy("let i = 0; loop { i += 1; }", &sig, &win)
                .is_err()
        );
        assert!(sb.evaluate_policy(r#"eval("1 + 1")"#, &sig, &win).is_err());
    }
}
