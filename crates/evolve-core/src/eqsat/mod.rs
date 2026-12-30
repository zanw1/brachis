//! Bounded equality-saturation kernel optimizer powered by `egg` with interval + `Cvec`
//! analysis, 4,096-valuation custom rule falsification, and target-aware DAG extraction.

pub mod cost;
pub mod ir;
pub mod parser;
pub mod rules;

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use egg::{BackoffScheduler, RecExpr, Runner, StopReason};
use serde::{Deserialize, Serialize};

use crate::error::{EvolveError, Result};

pub use cost::{
    CostTarget, dag_cost, extract_best_dag, render_python, render_python_cse, render_rust,
    render_sexpr, tree_cost,
};
pub use ir::{
    AnalysisContext, CVEC_LEN, Cvec, IntervalBound, KernelAnalysis, KernelData, KernelLang,
    bit_length_i128, eval_expr, eval_op_i128,
};
pub use parser::normalize_kernel_expr_input;
pub use rules::{
    CandidateRewriteRule, FALSIFIER_TRIALS, RuleFalsification, builtin_rules,
    verify_and_compile_rule,
};

/// Hard safety ceiling on e-graph nodes during equality saturation.
pub const MAX_NODE_LIMIT: usize = 20_000;
/// Hard safety ceiling on equality saturation iterations.
pub const MAX_ITER_LIMIT: usize = 25;
/// Hard safety ceiling on equality saturation wall-clock runtime (ms).
pub const MAX_TIME_LIMIT_MS: u64 = 250;

/// Configuration controlling equality-saturation bounds, cost target, and domain assumptions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EqSatConfig {
    pub target: CostTarget,
    pub non_negative_inputs: bool,
    pub positive_vars: BTreeSet<String>,
    pub var_bounds: BTreeMap<String, IntervalBound>,
    pub node_limit: usize,
    pub iter_limit: usize,
    pub time_limit_ms: u64,
}

impl Default for EqSatConfig {
    fn default() -> Self {
        Self {
            target: CostTarget::CPythonBigInt,
            non_negative_inputs: true,
            positive_vars: BTreeSet::new(),
            var_bounds: BTreeMap::new(),
            node_limit: MAX_NODE_LIMIT,
            iter_limit: MAX_ITER_LIMIT,
            time_limit_ms: MAX_TIME_LIMIT_MS,
        }
    }
}

/// Output produced by [`EqSatOptimizer::optimize`] and [`EqSatOptimizer::optimize_with_rules`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EqSatReport {
    pub input_sexpr: String,
    pub optimized_sexpr: String,
    pub python_code: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_cse_code: Option<String>,
    pub rust_code: String,
    pub input_cost: f64,
    pub optimized_cost: f64,
    pub cost_delta: f64,
    pub iterations: usize,
    pub egraph_nodes: usize,
    pub egraph_classes: usize,
    pub stop_reason: String,
    pub accepted_custom_rules: Vec<String>,
    pub rejected_custom_rules: Vec<RuleFalsification>,
    pub target: CostTarget,
}

/// Stateful bounded equality-saturation optimizer with pre-saturation rule falsification.
#[derive(Debug, Clone)]
pub struct EqSatOptimizer {
    config: EqSatConfig,
    custom_rules: Vec<CandidateRewriteRule>,
}

impl Default for EqSatOptimizer {
    fn default() -> Self {
        Self::new(EqSatConfig::default())
    }
}

impl EqSatOptimizer {
    /// Creates an optimizer with limits clamped to [`MAX_NODE_LIMIT`], [`MAX_ITER_LIMIT`], and
    /// [`MAX_TIME_LIMIT_MS`].
    #[must_use]
    pub fn new(mut config: EqSatConfig) -> Self {
        config.node_limit = config.node_limit.clamp(1, MAX_NODE_LIMIT);
        config.iter_limit = config.iter_limit.clamp(1, MAX_ITER_LIMIT);
        config.time_limit_ms = config.time_limit_ms.clamp(1, MAX_TIME_LIMIT_MS);
        Self {
            config,
            custom_rules: Vec::new(),
        }
    }

    /// Returns the active clamped configuration.
    #[must_use]
    pub const fn config(&self) -> &EqSatConfig {
        &self.config
    }

    /// Falsifies and registers a custom rewrite rule for subsequent optimization calls.
    pub fn add_custom_rule(
        &mut self,
        rule: CandidateRewriteRule,
    ) -> std::result::Result<(), Box<RuleFalsification>> {
        let _compiled = verify_and_compile_rule(&rule, self.config.non_negative_inputs)?;
        self.custom_rules.push(rule);
        Ok(())
    }

    /// Optimizes a `KernelLang` S-expression using built-in rules plus previously admitted rules.
    pub fn optimize(&self, expr_sexpr: &str) -> Result<EqSatReport> {
        self.optimize_with_rules(expr_sexpr, &[])
    }

    /// Optimizes `expr_sexpr` after falsifying each rule in `candidate_rules` before saturation.
    pub fn optimize_with_rules(
        &self,
        expr_sexpr: &str,
        candidate_rules: &[CandidateRewriteRule],
    ) -> Result<EqSatReport> {
        let normalized_input = normalize_kernel_expr_input(expr_sexpr)?;
        let expr: RecExpr<KernelLang> = normalized_input.parse().map_err(|err| {
            EvolveError::Validation(format!("failed to parse KernelLang expr: {err}"))
        })?;
        let input_cost = tree_cost(&expr, self.config.target);
        let input_dag_cost = dag_cost(&expr, self.config.target);

        let mut rules = builtin_rules();
        let mut accepted_custom_rules = Vec::new();
        let mut rejected_custom_rules = Vec::new();

        for rule in self.custom_rules.iter().chain(candidate_rules.iter()) {
            match verify_and_compile_rule(rule, self.config.non_negative_inputs) {
                Ok(compiled) => {
                    accepted_custom_rules.push(rule.name.clone());
                    rules.push(compiled);
                }
                Err(falsification) => rejected_custom_rules.push(*falsification),
            }
        }

        let context = AnalysisContext {
            non_negative_inputs: self.config.non_negative_inputs,
            positive_vars: self.config.positive_vars.clone(),
            var_bounds: self.config.var_bounds.clone(),
            ..AnalysisContext::default()
        };
        let node_limit = self.config.node_limit.clamp(1, MAX_NODE_LIMIT);
        let iter_limit = self.config.iter_limit.clamp(1, MAX_ITER_LIMIT);
        let time_limit =
            Duration::from_millis(self.config.time_limit_ms.clamp(1, MAX_TIME_LIMIT_MS));

        let runner: Runner<KernelLang, KernelAnalysis, ()> =
            Runner::new(KernelAnalysis::new(context))
                .with_expr(&expr)
                .with_scheduler(BackoffScheduler::default())
                .with_node_limit(node_limit)
                .with_iter_limit(iter_limit)
                .with_time_limit(time_limit)
                .run(&rules);

        let root = runner.roots[0];
        let (best_expr, best_cost) = extract_best_dag(&runner.egraph, root, self.config.target);
        let (chosen_expr, optimized_cost) = if best_cost <= input_dag_cost + 1e-9 {
            (best_expr, best_cost)
        } else {
            (expr.clone(), input_dag_cost)
        };

        let stop_reason = format_stop_reason(runner.stop_reason.as_ref());
        Ok(EqSatReport {
            input_sexpr: render_sexpr(&expr),
            optimized_sexpr: render_sexpr(&chosen_expr),
            python_code: render_python(&chosen_expr),
            python_cse_code: render_python_cse(&chosen_expr),
            rust_code: render_rust(&chosen_expr),
            input_cost,
            optimized_cost,
            cost_delta: input_cost - optimized_cost,
            iterations: runner.iterations.len(),
            egraph_nodes: runner.egraph.total_size(),
            egraph_classes: runner.egraph.number_of_classes(),
            stop_reason,
            accepted_custom_rules,
            rejected_custom_rules,
            target: self.config.target,
        })
    }
}

fn format_stop_reason(reason: Option<&StopReason>) -> String {
    match reason {
        Some(StopReason::Saturated) => "saturated".to_owned(),
        Some(StopReason::IterationLimit(n)) => format!("iteration_limit({n})"),
        Some(StopReason::NodeLimit(n)) => format!("node_limit({n})"),
        Some(StopReason::TimeLimit(secs)) => format!("time_limit({:.1}ms)", secs * 1000.0),
        Some(StopReason::Other(s)) => format!("other({s})"),
        None => "completed".to_owned(),
    }
}
