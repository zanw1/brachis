//! Bounded equality-saturation kernel optimizer powered by `egglog` with Datalog domain facts,
//! RVSDG LICM hoisting, 4,096-valuation custom rule falsification, and slot-aware DAG extraction.

pub mod aegraph;
mod analysis;
pub mod cache;
mod codegen;
pub mod cost;
pub mod cst;
pub mod ir;
pub mod multilang_lift;
pub mod parser;
pub mod rules;

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use egglog::Value;
use egglog::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};

pub use aegraph::{
    AeArena, AeId, AeNode, AegraphFunc, AegraphLang, AegraphReport, ElaborationConfig, SsaStmt,
    elaborate_aegraph, elaborate_aegraph_cached, lift_function_from_source,
};
pub use cache::{AnalysisCacheKey, AnalysisPass, PreservedAnalysesCache, compute_func_ast_hash};
pub use cost::{
    CPYTHON_ABS_DIFF_MILLICOST, CPYTHON_ADD_SUB_MILLICOST, CPYTHON_AND_NOT_PATTERN_MILLICOST,
    CPYTHON_BIT_LEN_MILLICOST, CPYTHON_BITWISE_MILLICOST, CPYTHON_CLEAR_LSB_MILLICOST,
    CPYTHON_DIV_REM_MILLICOST, CPYTHON_FAST_LOCAL_SLOTS, CPYTHON_FLOORDIV_MOD_MILLICOST,
    CPYTHON_ISOLATE_LSB_MILLICOST, CPYTHON_LET_MILLICOST, CPYTHON_LSB_XOR_BITLEN_MILLICOST,
    CPYTHON_MIN_MAX_MILLICOST, CPYTHON_MUL_MILLICOST, CPYTHON_NOT_MILLICOST,
    CPYTHON_PACK_TRIPLE_MILLICOST, CPYTHON_POPCNT_MILLICOST, CPYTHON_SELECT_MILLICOST,
    CPYTHON_SHIFT_MILLICOST, CPYTHON_XOR_AND_PATTERN_MILLICOST, CPYTHON_XOR_OR_PATTERN_MILLICOST,
    CostTarget, KernelCostModel, LivenessSchedule, dag_cost, estimate_peak_locals,
    extract_best_dag, is_llvm_o3_canonical_rewrite, native_llvm_o3_dag_cost, render_python,
    render_python_cse, render_python_cse_with_quota, render_rust, render_sexpr, tree_cost,
};
pub use cst::{
    CstExprSpan, CstFunctionSpan, CudaLang, cst_detect_function_names, cst_extract_expr_nodes,
    cst_find_function_span, cst_splice_expressions, has_cst_parser,
};
use ir::alpha_rename_lets;
pub use ir::{
    AnalysisContext, CVEC_LEN, Cvec, IntervalBound, KernelData, KernelExpr, KernelLang,
    bit_length_i128, eval_expr, eval_op_i128,
};
pub use multilang_lift::{
    InferredDomainFacts, RankedExtractedExpr, detect_multilang_function_names,
    extract_hotness_ranked_exprs, infer_domain_facts,
};
pub use parser::{
    extract_pure_exprs_from_source, normalize_kernel_expr_input,
    normalize_kernel_expr_input_for_lang,
};
pub use rules::{
    BuiltinRuleSpec, CandidateRewriteRule, CompiledCustomRule, DEFAULT_LOOP_CARRIED_VARS,
    EXPR_CTORS, FALSIFIER_TRIALS, LUMINAL_MARKER_CTORS, RegionMarkerKind, RuleFalsification,
    build_egglog_program, build_egglog_program_for_target, builtin_rules, builtin_rules_for_target,
    install_const_fold_rules, verify_and_compile_rule, verify_and_compile_rule_with_positive_vars,
};

/// Hard safety ceiling on e-graph tuples during equality saturation.
pub const MAX_NODE_LIMIT: usize = 20_000;
/// Hard safety ceiling on equality saturation iterations.
pub const MAX_ITER_LIMIT: usize = 25;
/// Hard safety ceiling on equality saturation wall-clock runtime (ms).
pub const MAX_TIME_LIMIT_MS: u64 = 250;
/// Maximum number of loop-invariant subexpressions hoisted per loop region.
const MAX_LICM_HOISTS_PER_LOOP: usize = 8;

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
    /// Portion of `cost_delta` strictly attributable to DAG/CSE sharing of identical subexpressions.
    #[serde(default)]
    pub cse_cost_delta: f64,
    /// Portion of `cost_delta` strictly attributable to algebraic/LICM equality-saturation rewrites.
    #[serde(default)]
    pub rewrite_cost_delta: f64,
    pub iterations: usize,
    pub egraph_nodes: usize,
    pub egraph_classes: usize,
    pub stop_reason: String,
    pub accepted_custom_rules: Vec<String>,
    pub rejected_custom_rules: Vec<RuleFalsification>,
    pub target: CostTarget,
    #[serde(default)]
    pub licm_hoisted_count: usize,
    #[serde(default)]
    pub estimated_peak_locals: usize,
    #[serde(default)]
    pub rematerialized_for_slot_budget: bool,
    /// `true` on `NativeWord64` when any algebraic rewrite is already canonicalized by LLVM `-O3`
    /// (yielding 0 net compiled runtime savings). Always `false` for `CPythonBigInt`.
    #[serde(default)]
    pub llvm_o3_equivalent: bool,
    #[serde(default = "default_engine_name")]
    pub engine: String,
}

fn default_engine_name() -> String {
    "egglog".to_owned()
}

#[inline]
const fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Stateful bounded equality-saturation optimizer backed by `egglog`.
#[derive(Debug, Clone)]
pub struct EqSatOptimizer {
    config: EqSatConfig,
    custom_rules: Vec<CandidateRewriteRule>,
    power_of_two_vars: BTreeSet<String>,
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
            power_of_two_vars: BTreeSet::new(),
        }
    }

    /// Attaches auto-inferred domain facts (`non_negative`, `positive`, `power_of_two`,
    /// `bitmask_width`) onto this optimizer to unlock guarded rewrite rules automatically.
    #[must_use]
    pub fn with_domain_facts(mut self, facts: &InferredDomainFacts) -> Self {
        facts.apply_to_eqsat_config(&mut self.config);
        self.power_of_two_vars
            .extend(facts.power_of_two_vars.iter().cloned());
        self
    }

    /// Attaches explicit power-of-two variable proofs (`IsPow2`) to this optimizer.
    #[must_use]
    pub fn with_power_of_two_vars(mut self, vars: BTreeSet<String>) -> Self {
        for v in &vars {
            self.config.positive_vars.insert(v.clone());
        }
        self.power_of_two_vars.extend(vars);
        self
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
        let _compiled = verify_and_compile_rule_with_positive_vars(
            &rule,
            self.config.non_negative_inputs,
            &self.config.positive_vars,
        )?;
        self.custom_rules.push(rule);
        Ok(())
    }

    /// Optimizes a `KernelLang` expression using built-in rules plus previously admitted rules.
    pub fn optimize(&self, expr_input: &str) -> Result<EqSatReport> {
        self.optimize_with_rules(expr_input, &[])
    }

    /// Optimizes `expr_input` using language-specific infix semantics (`%` -> `rem` for
    /// Rust/C/C++/CUDA/Go, `%` -> `floormod` for Python).
    pub fn optimize_for_lang(&self, expr_input: &str, lang: AegraphLang) -> Result<EqSatReport> {
        let normalized = normalize_kernel_expr_input_for_lang(expr_input, lang)?;
        self.optimize_with_rules(&normalized, &[])
    }

    /// Optimizes `expr_input` after falsifying each rule in `candidate_rules` before saturation.
    pub fn optimize_with_rules(
        &self,
        expr_input: &str,
        candidate_rules: &[CandidateRewriteRule],
    ) -> Result<EqSatReport> {
        let normalized_input = normalize_kernel_expr_input(expr_input)?;
        let expr: KernelExpr = normalized_input.parse().map_err(|err| {
            BrachisError::Validation(format!("failed to parse KernelLang expr: {err}"))
        })?;
        let alpha_expr = alpha_rename_lets(&expr);
        let input_cost = tree_cost(&expr, self.config.target);
        let input_dag_cost = dag_cost(&alpha_expr, self.config.target);

        let mut accepted_custom_rules = Vec::new();
        let mut rejected_custom_rules = Vec::new();
        let mut compiled_custom: Vec<CompiledCustomRule> = Vec::new();
        for rule in self.custom_rules.iter().chain(candidate_rules.iter()) {
            match verify_and_compile_rule_with_positive_vars(
                rule,
                self.config.non_negative_inputs,
                &self.config.positive_vars,
            ) {
                Ok(compiled) => {
                    accepted_custom_rules.push(rule.name.clone());
                    compiled_custom.push(compiled);
                }
                Err(falsification) => rejected_custom_rules.push(*falsification),
            }
        }

        if alpha_expr
            .nodes()
            .iter()
            .any(|n| matches!(n, KernelLang::Const(v) if i64::try_from(*v).is_err()))
        {
            let sched = render_python_cse_with_quota(&alpha_expr, CPYTHON_FAST_LOCAL_SLOTS);
            return Ok(EqSatReport {
                input_sexpr: render_sexpr(&expr),
                optimized_sexpr: render_sexpr(&alpha_expr),
                python_code: render_python(&alpha_expr),
                python_cse_code: sched.code,
                rust_code: render_rust(&alpha_expr),
                input_cost: normalize_zero(input_cost),
                optimized_cost: normalize_zero(input_dag_cost),
                cost_delta: normalize_zero(input_cost - input_dag_cost),
                cse_cost_delta: normalize_zero((input_cost - input_dag_cost).max(0.0)),
                rewrite_cost_delta: 0.0,
                iterations: 0,
                egraph_nodes: alpha_expr.len(),
                egraph_classes: alpha_expr.len(),
                stop_reason: "const_out_of_i64_range".to_owned(),
                accepted_custom_rules,
                rejected_custom_rules,
                target: self.config.target,
                licm_hoisted_count: 0,
                estimated_peak_locals: sched.estimated_peak_locals,
                rematerialized_for_slot_budget: sched.rematerialized,
                llvm_o3_equivalent: self.config.target == CostTarget::NativeWord64
                    && (input_cost - input_dag_cost) <= 1e-9,
                engine: default_engine_name(),
            });
        }

        // Single-threaded execution keeps e-graph evolution strictly deterministic.
        let mut eg = EGraph::new(1);
        eg.parse_and_run_program(None, &build_egglog_program_for_target(self.config.target))
            .map_err(|e| BrachisError::Validation(format!("egglog schema init failed: {e}")))?;
        install_const_fold_rules(&mut eg)
            .map_err(|e| BrachisError::Validation(format!("egglog const_fold init failed: {e}")))?;
        for cr in &compiled_custom {
            eg.parse_and_run_program(None, &cr.egglog_source)
                .map_err(|e| {
                    BrachisError::Validation(format!(
                        "egglog custom rule '{}' failed: {e}",
                        cr.name
                    ))
                })?;
        }

        let context = AnalysisContext {
            non_negative_inputs: self.config.non_negative_inputs,
            positive_vars: self.config.positive_vars.clone(),
            var_bounds: self.config.var_bounds.clone(),
            ..AnalysisContext::default()
        };
        let bounds = ir::compute_expr_bounds(&alpha_expr, &context);
        let node_vals =
            insert_expr_with_facts(&mut eg, &alpha_expr, &bounds, &self.power_of_two_vars, true)?;
        let root_idx = node_vals
            .len()
            .checked_sub(1)
            .ok_or_else(|| BrachisError::Validation("eqsat expression has no root".to_owned()))?;
        let root_val = node_vals[root_idx];

        let node_limit = self.config.node_limit.clamp(1, MAX_NODE_LIMIT);
        let iter_limit = self.config.iter_limit.clamp(1, MAX_ITER_LIMIT);
        let time_limit =
            Duration::from_millis(self.config.time_limit_ms.clamp(1, MAX_TIME_LIMIT_MS));
        let start = Instant::now();
        let mut iterations = 0usize;
        let mut stop_reason = "saturated".to_owned();

        // Step Datalog facts, constant folding, and rewrite rulesets under hard budgets.
        let min_iters = iter_limit.min(2);
        for _ in 0..iter_limit {
            if iterations >= min_iters && start.elapsed() >= time_limit {
                stop_reason = format!(
                    "time_limit({:.1}ms)",
                    start.elapsed().as_secs_f64() * 1000.0
                );
                break;
            }
            if eg.num_tuples() > node_limit {
                stop_reason = format!("node_limit({node_limit})");
                break;
            }
            iterations += 1;
            let r_facts = eg
                .step_rules("facts")
                .map_err(|e| BrachisError::Validation(format!("egglog facts step failed: {e}")))?;
            let r_fold_pre = eg.step_rules("const_fold").map_err(|e| {
                BrachisError::Validation(format!("egglog const_fold step failed: {e}"))
            })?;
            let r_opt = eg
                .step_rules("opt")
                .map_err(|e| BrachisError::Validation(format!("egglog opt step failed: {e}")))?;
            let r_fold_post = eg.step_rules("const_fold").map_err(|e| {
                BrachisError::Validation(format!("egglog post-opt const_fold step failed: {e}"))
            })?;
            if !(r_facts.updated || r_fold_pre.updated || r_opt.updated || r_fold_post.updated) {
                stop_reason = "saturated".to_owned();
                break;
            }
            if iterations == iter_limit {
                stop_reason = format!("iteration_limit({iter_limit})");
            }
        }

        let live_vals = resolve_canonical_node_vals(&mut eg, &node_vals)?;
        let live_root = live_vals.get(root_idx).copied().unwrap_or(root_val);
        let licm_hoisted_count =
            apply_datalog_licm(&mut eg, &alpha_expr, &bounds, &live_vals, live_root)?;
        if licm_hoisted_count > 0 && eg.num_tuples() <= node_limit && start.elapsed() < time_limit {
            if let Err(err) = eg.step_rules("facts") {
                tracing::debug!(?err, "post-LICM facts step skipped");
            }
            if let Err(err) = eg.step_rules("const_fold") {
                tracing::debug!(?err, "post-LICM const_fold step skipped");
            }
        }

        let final_vals = resolve_canonical_node_vals(&mut eg, &live_vals)?;
        let final_root = final_vals.get(root_idx).copied().unwrap_or(live_root);
        let (best_expr, best_cost) = extract_best_dag(&eg, final_root, self.config.target);
        let (chosen_expr, optimized_cost) = if best_cost <= input_dag_cost + 1e-9 {
            (best_expr, best_cost)
        } else {
            (alpha_expr.clone(), input_dag_cost)
        };
        let sched = render_python_cse_with_quota(&chosen_expr, CPYTHON_FAST_LOCAL_SLOTS);
        let egraph_classes = count_distinct_eclasses(&eg);

        let cse_cost_delta = normalize_zero((input_cost - input_dag_cost).max(0.0));
        let cal = calibrate_eqsat_cost_honesty(&CostCalibrationInput {
            target: self.config.target,
            input_expr: &alpha_expr,
            chosen_expr: &chosen_expr,
            input_cost,
            input_dag_cost,
            optimized_cost,
            cse_cost_delta,
            licm_hoisted_count,
        });
        Ok(EqSatReport {
            input_sexpr: render_sexpr(&expr),
            optimized_sexpr: render_sexpr(&chosen_expr),
            python_code: render_python(&chosen_expr),
            python_cse_code: sched.code,
            rust_code: render_rust(&chosen_expr),
            input_cost: normalize_zero(input_cost),
            optimized_cost: cal.optimized_cost,
            cost_delta: cal.cost_delta,
            cse_cost_delta,
            rewrite_cost_delta: cal.rewrite_cost_delta,
            iterations,
            egraph_nodes: eg.num_tuples(),
            egraph_classes,
            stop_reason,
            accepted_custom_rules,
            rejected_custom_rules,
            target: self.config.target,
            licm_hoisted_count,
            estimated_peak_locals: sched.estimated_peak_locals,
            rematerialized_for_slot_budget: sched.rematerialized,
            llvm_o3_equivalent: cal.llvm_o3_equivalent,
            engine: default_engine_name(),
        })
    }

    /// Optimizes `expr_input` wrapped inside explicit Luminal-style typed region markers
    /// (`LoopStart`/`LoopInput`/`LoopOutput`/`LoopEnd` or `FusionStart`/`FusionEnd`) inside
    /// the `egglog` e-graph, verifying region boundary facts remain intact after saturation.
    pub fn optimize_with_region_markers(
        &self,
        expr_input: &str,
        region_tag: &str,
        is_loop_region: bool,
    ) -> Result<(EqSatReport, Vec<RegionMarkerKind>)> {
        let normalized_input = normalize_kernel_expr_input(expr_input)?;
        let expr: KernelExpr = normalized_input.parse().map_err(|err| {
            BrachisError::Validation(format!("failed to parse KernelLang expr: {err}"))
        })?;
        let alpha_expr = alpha_rename_lets(&expr);
        let input_cost = tree_cost(&expr, self.config.target);
        let input_dag_cost = dag_cost(&alpha_expr, self.config.target);

        let mut eg = EGraph::new(1);
        eg.parse_and_run_program(None, &build_egglog_program_for_target(self.config.target))
            .map_err(|e| BrachisError::Validation(format!("egglog schema init failed: {e}")))?;
        install_const_fold_rules(&mut eg)
            .map_err(|e| BrachisError::Validation(format!("egglog const_fold init failed: {e}")))?;

        let context = AnalysisContext {
            non_negative_inputs: self.config.non_negative_inputs,
            positive_vars: self.config.positive_vars.clone(),
            var_bounds: self.config.var_bounds.clone(),
            ..AnalysisContext::default()
        };
        let bounds = ir::compute_expr_bounds(&alpha_expr, &context);
        let node_vals =
            insert_expr_with_facts(&mut eg, &alpha_expr, &bounds, &self.power_of_two_vars, true)?;
        let root_idx = node_vals
            .len()
            .checked_sub(1)
            .ok_or_else(|| BrachisError::Validation("eqsat expression has no root".to_owned()))?;
        let inner_root = node_vals[root_idx];

        let mut markers = Vec::new();
        eg.update(|mut fs| -> std::result::Result<(), egglog::Error> {
            if is_loop_region {
                let inp = fs.add("LoopInput", (region_tag, inner_root))?;
                let start = fs.add("LoopStart", (region_tag, inp))?;
                let outp = fs.add("LoopOutput", (region_tag, inner_root))?;
                let _end = fs.add("LoopEnd", (region_tag, outp))?;
                fs.add("InLoopRegion", (region_tag, start))?;
                markers.extend([
                    RegionMarkerKind::LoopStart,
                    RegionMarkerKind::LoopInput,
                    RegionMarkerKind::LoopOutput,
                    RegionMarkerKind::LoopEnd,
                ]);
            } else {
                let start = fs.add("FusionStart", (region_tag, inner_root))?;
                let _end = fs.add("FusionEnd", (region_tag, start))?;
                fs.add("InFusionRegion", (region_tag, start))?;
                markers.extend([RegionMarkerKind::FusionStart, RegionMarkerKind::FusionEnd]);
            }
            Ok(())
        })
        .map_err(|e| {
            BrachisError::Validation(format!("egglog region marker insert failed: {e}"))
        })?;

        let mut iterations = 0usize;
        let iter_limit = self.config.iter_limit.clamp(1, MAX_ITER_LIMIT);
        let node_limit = self.config.node_limit.clamp(1, MAX_NODE_LIMIT);
        let mut stop_reason = "saturated".to_owned();
        for _ in 0..iter_limit {
            if eg.num_tuples() > node_limit {
                stop_reason = format!("node_limit({node_limit})");
                break;
            }
            iterations += 1;
            let rf = eg
                .step_rules("facts")
                .map_err(|e| BrachisError::Validation(format!("egglog facts step failed: {e}")))?;
            let ro = eg
                .step_rules("opt")
                .map_err(|e| BrachisError::Validation(format!("egglog opt step failed: {e}")))?;
            let rc = eg.step_rules("const_fold").map_err(|e| {
                BrachisError::Validation(format!("egglog const_fold step failed: {e}"))
            })?;
            if !(rf.updated || ro.updated || rc.updated) {
                break;
            }
            if iterations == iter_limit {
                stop_reason = format!("iteration_limit({iter_limit})");
            }
        }

        let live_vals = resolve_canonical_node_vals(&mut eg, &node_vals)?;
        let final_root = live_vals.get(root_idx).copied().unwrap_or(inner_root);
        let (best_expr, best_cost) = extract_best_dag(&eg, final_root, self.config.target);
        let (chosen_expr, optimized_cost) = if best_cost <= input_dag_cost + 1e-9 {
            (best_expr, best_cost)
        } else {
            (alpha_expr.clone(), input_dag_cost)
        };

        // Verify the region relation remained populated inside the e-graph.
        let expr_sort = eg
            .get_sort_by_name("Expr")
            .ok_or_else(|| BrachisError::Validation("missing Expr sort in egglog".to_owned()))?
            .clone();
        let region_kept = if is_loop_region {
            !eg.query(vars![t: String, e: expr_sort], facts![(InLoopRegion t e)])
                .map_err(|e| BrachisError::Validation(format!("InLoopRegion query failed: {e}")))?
                .is_empty()
        } else {
            !eg.query(vars![t: String, e: expr_sort], facts![(InFusionRegion t e)])
                .map_err(|e| BrachisError::Validation(format!("InFusionRegion query failed: {e}")))?
                .is_empty()
        };
        if !region_kept {
            return Err(BrachisError::Validation(format!(
                "egglog region boundary `{region_tag}` was lost during saturation"
            )));
        }

        let sched = render_python_cse_with_quota(&chosen_expr, CPYTHON_FAST_LOCAL_SLOTS);
        let egraph_classes = count_distinct_eclasses(&eg);
        let cse_cost_delta = normalize_zero((input_cost - input_dag_cost).max(0.0));
        let cal = calibrate_eqsat_cost_honesty(&CostCalibrationInput {
            target: self.config.target,
            input_expr: &alpha_expr,
            chosen_expr: &chosen_expr,
            input_cost,
            input_dag_cost,
            optimized_cost,
            cse_cost_delta,
            licm_hoisted_count: 0,
        });
        let report = EqSatReport {
            input_sexpr: render_sexpr(&expr),
            optimized_sexpr: render_sexpr(&chosen_expr),
            python_code: render_python(&chosen_expr),
            python_cse_code: sched.code,
            rust_code: render_rust(&chosen_expr),
            input_cost: normalize_zero(input_cost),
            optimized_cost: cal.optimized_cost,
            cost_delta: cal.cost_delta,
            cse_cost_delta,
            rewrite_cost_delta: cal.rewrite_cost_delta,
            iterations,
            egraph_nodes: eg.num_tuples(),
            egraph_classes,
            stop_reason,
            accepted_custom_rules: Vec::new(),
            rejected_custom_rules: Vec::new(),
            target: self.config.target,
            licm_hoisted_count: 0,
            estimated_peak_locals: sched.estimated_peak_locals,
            rematerialized_for_slot_budget: sched.rematerialized,
            llvm_o3_equivalent: cal.llvm_o3_equivalent,
            engine: default_engine_name(),
        };
        Ok((report, markers))
    }
}

struct CostCalibrationInput<'a> {
    target: CostTarget,
    input_expr: &'a KernelExpr,
    chosen_expr: &'a KernelExpr,
    input_cost: f64,
    input_dag_cost: f64,
    optimized_cost: f64,
    cse_cost_delta: f64,
    licm_hoisted_count: usize,
}

struct CostCalibrationOutput {
    optimized_cost: f64,
    cost_delta: f64,
    rewrite_cost_delta: f64,
    llvm_o3_equivalent: bool,
}

/// Adjusts `EqSatReport` cost deltas for compiled (`NativeWord64`) vs interpreted (`CPythonBigInt`)
/// targets so LLVM `-O3`-canonical scalar algebra reports 0 net runtime savings on compiled targets.
fn calibrate_eqsat_cost_honesty(inp: &CostCalibrationInput<'_>) -> CostCalibrationOutput {
    if inp.target != CostTarget::NativeWord64 {
        return CostCalibrationOutput {
            optimized_cost: normalize_zero(inp.optimized_cost),
            cost_delta: normalize_zero(inp.input_cost - inp.optimized_cost),
            rewrite_cost_delta: normalize_zero(inp.input_dag_cost - inp.optimized_cost),
            llvm_o3_equivalent: false,
        };
    }
    let llvm_o3_equivalent = is_llvm_o3_canonical_rewrite(
        inp.input_expr,
        inp.chosen_expr,
        inp.licm_hoisted_count,
        inp.cse_cost_delta,
    );
    if llvm_o3_equivalent {
        return CostCalibrationOutput {
            optimized_cost: normalize_zero((inp.input_cost - inp.cse_cost_delta).max(0.0)),
            cost_delta: normalize_zero(inp.cse_cost_delta),
            rewrite_cost_delta: 0.0,
            llvm_o3_equivalent: true,
        };
    }
    let rewrite_cost_delta = if inp.licm_hoisted_count > 0 {
        normalize_zero((inp.input_dag_cost - inp.optimized_cost).max(0.0))
    } else {
        normalize_zero(
            (native_llvm_o3_dag_cost(inp.input_expr) - native_llvm_o3_dag_cost(inp.chosen_expr))
                .max(0.0),
        )
    };
    let cost_delta = normalize_zero(inp.cse_cost_delta + rewrite_cost_delta);
    CostCalibrationOutput {
        optimized_cost: normalize_zero((inp.input_cost - cost_delta).max(0.0)),
        cost_delta,
        rewrite_cost_delta,
        llvm_o3_equivalent: false,
    }
}

fn insert_expr_with_facts(
    eg: &mut EGraph,
    expr: &KernelExpr,
    bounds: &[IntervalBound],
    power_of_two_vars: &BTreeSet<String>,
    record_refs: bool,
) -> Result<Vec<Value>> {
    let nodes = expr.nodes();
    let mut vals: Vec<Value> = Vec::with_capacity(nodes.len());
    eg.update(|mut fs| -> std::result::Result<(), egglog::Error> {
        for (idx, node) in nodes.iter().enumerate() {
            let v = match node {
                KernelLang::Const(c) => fs.add("Const", i64::try_from(*c).unwrap_or(0))?,
                KernelLang::Var(name) => fs.add("Var", name.as_str())?,
                KernelLang::Let(name, [val_i, body_i]) => {
                    fs.add("Let", (name.as_str(), vals[*val_i], vals[*body_i]))?
                }
                other => {
                    let args: Vec<Value> = other.children().iter().map(|&c| vals[c]).collect();
                    fs.add(other.egglog_ctor(), egglog::api::RawValues(args))?
                }
            };
            if record_refs {
                fs.add("NodeRef", (idx as i64, v))?;
            }
            let b = bounds[idx];
            if b.is_positive() {
                fs.add("IsPos", v)?;
            }
            if b.is_non_negative() {
                fs.add("IsNonNeg", v)?;
            }
            if b.is_nonzero() {
                fs.add("IsNonZero", v)?;
            }
            if b.is_zero() {
                fs.add("IsZero", v)?;
            }
            let is_pow2 = match node {
                KernelLang::Const(c) => *c > 0 && (*c & (*c - 1)) == 0,
                KernelLang::Var(name) => power_of_two_vars.contains(name),
                _ => false,
            };
            if is_pow2 {
                fs.add("IsPow2", v)?;
            }
            vals.push(v);
        }
        Ok(())
    })
    .map_err(|e| BrachisError::Validation(format!("egglog expr insertion failed: {e}")))?;
    Ok(vals)
}

/// Resolves canonical post-union `Value` IDs for every originally inserted AST node via `NodeRef`.
fn resolve_canonical_node_vals(eg: &mut EGraph, fallback: &[Value]) -> Result<Vec<Value>> {
    let expr_sort = eg
        .get_sort_by_name("Expr")
        .ok_or_else(|| BrachisError::Validation("missing Expr sort in egglog".to_owned()))?
        .clone();
    let rows = eg
        .query(vars![i: i64, e: expr_sort], facts![(NodeRef i e)])
        .map_err(|e| BrachisError::Validation(format!("egglog NodeRef query failed: {e}")))?;
    let mut out = fallback.to_vec();
    for m in rows {
        if let Ok(idx) = usize::try_from(eg.value_to_base::<i64>(m["i"]))
            && idx < out.len()
        {
            out[idx] = m["e"];
        }
    }
    Ok(out)
}

/// Executes deterministic bounded LICM hoisting driven by `egglog`'s `FreeVar`, `LoopCarried`,
/// `InLoopBody`, and `DependsOnLoopVar` Datalog relations, recording hoisted pairs in `Hoistable`.
fn apply_datalog_licm(
    eg: &mut EGraph,
    expr: &KernelExpr,
    bounds: &[IntervalBound],
    node_vals: &[Value],
    root_val: Value,
) -> Result<usize> {
    if !expr
        .nodes()
        .iter()
        .any(|n| matches!(n, KernelLang::Loop(_)))
    {
        return Ok(0);
    }
    let expr_sort = eg
        .get_sort_by_name("Expr")
        .ok_or_else(|| BrachisError::Validation("missing Expr sort in egglog".to_owned()))?
        .clone();
    let deps_rows = eg
        .query(
            vars![lp: (expr_sort.clone()), e: (expr_sort.clone())],
            facts![(DependsOnLoopVar lp e)],
        )
        .map_err(|e| {
            BrachisError::Validation(format!("egglog DependsOnLoopVar query failed: {e}"))
        })?;
    let dep_pairs: BTreeSet<(Value, Value)> =
        deps_rows.into_iter().map(|m| (m["lp"], m["e"])).collect();

    let in_body_rows = eg
        .query(
            vars![lp: (expr_sort.clone()), e: (expr_sort.clone())],
            facts![(InLoopBody lp e)],
        )
        .map_err(|e| BrachisError::Validation(format!("egglog InLoopBody query failed: {e}")))?;
    let in_body_pairs: BTreeSet<(Value, Value)> = in_body_rows
        .into_iter()
        .map(|m| (m["lp"], m["e"]))
        .collect();

    let carried_rows = eg
        .query(
            vars![lp: (expr_sort.clone()), v: String],
            facts![(LoopCarried lp v)],
        )
        .map_err(|e| BrachisError::Validation(format!("egglog LoopCarried query failed: {e}")))?;
    let mut carried_by_loop: BTreeMap<Value, BTreeSet<String>> = BTreeMap::new();
    for m in carried_rows {
        carried_by_loop
            .entry(m["lp"])
            .or_default()
            .insert(rules::value_to_string(eg, m["v"]));
    }
    let default_carried: BTreeSet<String> = DEFAULT_LOOP_CARRIED_VARS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();

    let nodes = expr.nodes();
    let mut hoisted_count = 0usize;
    let mut hoist_counter = 0usize;
    let mut updated_ast = KernelExpr::new();
    let mut changed_root = false;
    let mut hoisted_records: Vec<(Value, Value)> = Vec::new();
    let mut rebuilt = vec![None; nodes.len()];

    for (idx, node) in nodes.iter().enumerate() {
        let new_id = if let KernelLang::Loop([init, cond, body]) = node {
            let init_new = rebuilt[*init].unwrap_or(0);
            let cond_new = rebuilt[*cond].unwrap_or(0);
            let lp_val = node_vals[idx];
            let carried = carried_by_loop.get(&lp_val).unwrap_or(&default_carried);
            let licm_ctx = LicmCtx {
                nodes,
                bounds,
                node_vals,
                lp_val,
                carried,
                dep_pairs: &dep_pairs,
                in_body_pairs: &in_body_pairs,
            };
            let invariants = find_maximal_invariants(&licm_ctx, *cond, *body);
            if invariants.is_empty() {
                let body_new = rebuilt[*body].unwrap_or(0);
                updated_ast.add(KernelLang::Loop([init_new, cond_new, body_new]))
            } else {
                changed_root = true;
                let mut replacements: BTreeMap<usize, String> = BTreeMap::new();
                let mut bindings: Vec<(String, usize)> = Vec::new();
                for inv_idx in invariants.into_iter().take(MAX_LICM_HOISTS_PER_LOOP) {
                    let var_name = next_fresh_var_name(nodes, &mut hoist_counter);
                    hoisted_count += 1;
                    let inv_new =
                        clone_subtree_into(nodes, inv_idx, &mut updated_ast, &BTreeMap::new());
                    hoisted_records.push((lp_val, node_vals[inv_idx]));
                    replacements.insert(inv_idx, var_name.clone());
                    bindings.push((var_name, inv_new));
                }
                let body_new = clone_subtree_with_rebuilt(
                    nodes,
                    *body,
                    &mut updated_ast,
                    &replacements,
                    &rebuilt,
                    true,
                );
                let mut wrapped = updated_ast.add(KernelLang::Loop([init_new, cond_new, body_new]));
                for (name, inv_new) in bindings.into_iter().rev() {
                    wrapped = updated_ast.add(KernelLang::Let(name, [inv_new, wrapped]));
                }
                wrapped
            }
        } else {
            let mapped = node.map_children(|c| rebuilt[c].unwrap_or(c));
            updated_ast.add(mapped)
        };
        rebuilt[idx] = Some(new_id);
    }

    if changed_root {
        let new_bounds = vec![IntervalBound::top_signed(); updated_ast.len()];
        let empty_pow2 = BTreeSet::new();
        let hoisted_vals =
            insert_expr_with_facts(eg, &updated_ast, &new_bounds, &empty_pow2, false)?;
        let hoisted_root = hoisted_vals
            .last()
            .copied()
            .ok_or_else(|| BrachisError::Validation("LICM produced empty AST".to_owned()))?;
        eg.update(|mut fs| -> std::result::Result<(), egglog::Error> {
            for (lp_v, inv_v) in hoisted_records {
                fs.add("Hoistable", (lp_v, inv_v))?;
            }
            fs.union(root_val, hoisted_root)?;
            Ok(())
        })
        .map_err(|e| BrachisError::Validation(format!("egglog LICM union failed: {e}")))?;
    }
    Ok(hoisted_count)
}

fn next_fresh_var_name(nodes: &[KernelLang], counter: &mut usize) -> String {
    loop {
        let candidate = format!("_inv_{}", *counter);
        *counter += 1;
        let collides = nodes.iter().any(|n| match n {
            KernelLang::Var(v) => v == &candidate,
            KernelLang::Let(name, _) => name == &candidate,
            _ => false,
        });
        if !collides {
            return candidate;
        }
    }
}

fn divisor_is_non_trapping(dividend: IntervalBound, divisor: IntervalBound) -> bool {
    if !divisor.is_nonzero() {
        return false;
    }
    let can_be_neg_one = divisor.lo <= -1 && divisor.hi >= -1;
    let can_be_min = dividend.lo <= i128::from(i64::MIN);
    !(can_be_neg_one && can_be_min)
}

struct LicmCtx<'a> {
    nodes: &'a [KernelLang],
    bounds: &'a [IntervalBound],
    node_vals: &'a [Value],
    lp_val: Value,
    carried: &'a BTreeSet<String>,
    dep_pairs: &'a BTreeSet<(Value, Value)>,
    in_body_pairs: &'a BTreeSet<(Value, Value)>,
}

fn find_maximal_invariants(ctx: &LicmCtx<'_>, cond_idx: usize, body_root: usize) -> Vec<usize> {
    let nodes = ctx.nodes;
    let bounds = ctx.bounds;
    let mut depends = vec![false; nodes.len()];
    let mut may_trap = vec![false; nodes.len()];
    let mut free_vars: Vec<BTreeSet<String>> = vec![BTreeSet::new(); nodes.len()];
    for (idx, node) in nodes.iter().enumerate() {
        let datalog_dep = ctx.dep_pairs.contains(&(ctx.lp_val, ctx.node_vals[idx]));
        let local_dep = match node {
            KernelLang::Var(name) => {
                free_vars[idx].insert(name.clone());
                ctx.carried.contains(name)
            }
            KernelLang::Const(_) => false,
            KernelLang::Loop(cs) => {
                let mut fv = BTreeSet::new();
                for &c in cs {
                    fv.extend(free_vars[c].iter().cloned());
                }
                free_vars[idx] = fv;
                true
            }
            KernelLang::Let(name, [val, body]) => {
                let mut fv = free_vars[*val].clone();
                for v in &free_vars[*body] {
                    if v != name {
                        fv.insert(v.clone());
                    }
                }
                free_vars[idx] = fv;
                depends[*val] || depends[*body]
            }
            other => {
                let mut fv = BTreeSet::new();
                for &c in other.children() {
                    fv.extend(free_vars[c].iter().cloned());
                }
                free_vars[idx] = fv;
                other.children().iter().any(|&c| depends[c])
            }
        };
        depends[idx] = datalog_dep || local_dep;
        may_trap[idx] = match node {
            KernelLang::Div([a, b])
            | KernelLang::Rem([a, b])
            | KernelLang::FloorDiv([a, b])
            | KernelLang::FloorMod([a, b]) => {
                may_trap[*a] || may_trap[*b] || !divisor_is_non_trapping(bounds[*a], bounds[*b])
            }
            KernelLang::Shl([a, k]) | KernelLang::Shr([a, k]) => {
                let bk = bounds[*k];
                may_trap[*a] || may_trap[*k] || bk.lo < 0 || bk.hi > 62
            }
            KernelLang::Gamma([p, t, f]) | KernelLang::Select([p, t, f]) => {
                let bp = bounds[*p];
                let t_trap = !bp.is_zero() && may_trap[*t];
                let f_trap = !bp.is_nonzero() && may_trap[*f];
                may_trap[*p] || t_trap || f_trap
            }
            KernelLang::Loop(_) => true,
            other => other.children().iter().any(|&c| may_trap[c]),
        };
    }
    let mut found = Vec::new();
    let mut seen_keys = BTreeSet::new();
    let has_acc_cond = codegen::subtree_has_free_var(nodes, cond_idx, "_acc");
    let guaranteed_trip = if has_acc_cond {
        bounds[cond_idx].is_nonzero()
    } else {
        bounds[cond_idx].lo > 0
    };
    let init_guarded = !guaranteed_trip;
    let mut stack: Vec<(usize, BTreeSet<String>, bool)> =
        vec![(body_root, BTreeSet::new(), init_guarded)];
    while let Some((idx, bound, guarded_or_zero_trip)) = stack.pop() {
        let node = &nodes[idx];
        let in_body = ctx.in_body_pairs.is_empty()
            || ctx
                .in_body_pairs
                .contains(&(ctx.lp_val, ctx.node_vals[idx]));
        let escapes_let = free_vars[idx].iter().any(|v| bound.contains(v));
        let trap_blocked = guarded_or_zero_trip && may_trap[idx];
        if in_body
            && !depends[idx]
            && !escapes_let
            && !trap_blocked
            && !node.is_leaf()
            && !matches!(node, KernelLang::Let(_, _))
        {
            let key = subtree_key(nodes, idx);
            if seen_keys.insert(key) {
                found.push(idx);
            }
            continue;
        }
        match node {
            KernelLang::Loop(_) => {}
            KernelLang::Let(name, [val, body]) => {
                let mut body_bound = bound.clone();
                body_bound.insert(name.clone());
                stack.push((*body, body_bound, guarded_or_zero_trip));
                stack.push((*val, bound, guarded_or_zero_trip));
            }
            KernelLang::Gamma([p, t, f]) | KernelLang::Select([p, t, f]) => {
                stack.push((*f, bound.clone(), true));
                stack.push((*t, bound.clone(), true));
                stack.push((*p, bound, guarded_or_zero_trip));
            }
            other => {
                for &c in other.children() {
                    stack.push((c, bound.clone(), guarded_or_zero_trip));
                }
            }
        }
    }
    found.sort_by_key(|&i| subtree_key(nodes, i));
    found
}

fn subtree_key(nodes: &[KernelLang], idx: usize) -> String {
    match &nodes[idx] {
        KernelLang::Const(v) => v.to_string(),
        KernelLang::Var(s) => s.clone(),
        KernelLang::Let(n, [v, b]) => {
            format!(
                "(let {n} {} {})",
                subtree_key(nodes, *v),
                subtree_key(nodes, *b)
            )
        }
        other => {
            let args = other
                .children()
                .iter()
                .map(|&c| subtree_key(nodes, c))
                .collect::<Vec<_>>()
                .join(" ");
            format!("({} {args})", other.op_name())
        }
    }
}

fn clone_subtree_with_rebuilt(
    src: &[KernelLang],
    idx: usize,
    dst: &mut KernelExpr,
    replacements: &BTreeMap<usize, String>,
    rebuilt: &[Option<usize>],
    is_outer_body_root: bool,
) -> usize {
    if let Some(var_name) = replacements.get(&idx) {
        return dst.add(KernelLang::Var(var_name.clone()));
    }
    if !is_outer_body_root
        && matches!(src[idx], KernelLang::Loop(_))
        && let Some(already_rebuilt) = rebuilt[idx]
    {
        return already_rebuilt;
    }
    let node = src[idx]
        .map_children(|c| clone_subtree_with_rebuilt(src, c, dst, replacements, rebuilt, false));
    dst.add(node)
}

fn clone_subtree_into(
    src: &[KernelLang],
    idx: usize,
    dst: &mut KernelExpr,
    replacements: &BTreeMap<usize, String>,
) -> usize {
    if let Some(var_name) = replacements.get(&idx) {
        return dst.add(KernelLang::Var(var_name.clone()));
    }
    let node = src[idx].map_children(|c| clone_subtree_into(src, c, dst, replacements));
    dst.add(node)
}

fn count_distinct_eclasses(eg: &EGraph) -> usize {
    let mut classes = BTreeSet::new();
    for &ctor in EXPR_CTORS {
        if eg.get_function(ctor).is_none() {
            continue;
        }
        if eg
            .constructor_enodes(ctor, |enode| {
                classes.insert(enode.eclass);
            })
            .is_err()
        {
            continue;
        }
    }
    classes.len()
}

/// Returns `true` when lowering `expr` evaluates any non-atom compound subexpression
/// more than once (e.g., `ClearLsb`, `IsolateLsb`, `(a | b) ^ b`, or `(a ^ (a - 1)).bit_length()`
/// applied to a compound expression).
#[must_use]
pub(crate) fn expr_duplicates_compound_operand(expr: &KernelExpr) -> bool {
    let nodes = expr.nodes();
    if nodes.is_empty() {
        return false;
    }
    let keys = codegen::build_canonical_keys(nodes);
    let mut uncond = BTreeMap::new();
    let mut total = BTreeMap::new();
    codegen::count_python_eval_uses(nodes, &keys, nodes.len() - 1, true, &mut uncond, &mut total);
    total.values().any(|&cnt| cnt >= 2)
}

/// Runs `eqsat` optimization across hotness-ranked extracted pure expressions using
/// auto-inferred domain facts (while preserving signed soundness for unproven `/`, `//`, `%`)
/// and guarding against rewrites that duplicate non-atom compound operands.
/// Returns `(rewrites, genuine_non_o3_savings)` so compiled targets can distinguish canonical
/// LLVM `-O3` rewrites (0 net runtime savings) from genuine structural/CSE wins.
pub(crate) fn compute_safe_eqsat_rewrites_with_facts(
    extracted_exprs: &[String],
    lang: AegraphLang,
    facts: &InferredDomainFacts,
    has_vars: impl Fn(&str) -> bool,
) -> (Vec<(String, String)>, f64) {
    let target = lang.default_cost_target();
    let cfg = EqSatConfig {
        target,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    };
    let opt = EqSatOptimizer::new(cfg).with_domain_facts(facts);
    let mut out = Vec::new();
    let mut genuine_savings = 0.0_f64;
    for expr in extracted_exprs.iter().take(16) {
        if !has_vars(expr) {
            continue;
        }
        let has_div_mod = expr.contains('/') || expr.contains('%');
        if has_div_mod && facts.non_negative_vars.is_empty() && facts.power_of_two_vars.is_empty() {
            continue;
        }
        let Ok(rep) = opt.optimize_for_lang(expr, lang) else {
            continue;
        };
        let raw_compiled_canonical_drop = lang != AegraphLang::Python
            && rep.llvm_o3_equivalent
            && rep.optimized_sexpr != rep.input_sexpr
            && rep
                .input_sexpr
                .parse::<KernelExpr>()
                .ok()
                .zip(rep.optimized_sexpr.parse::<KernelExpr>().ok())
                .is_some_and(|(in_e, out_e)| {
                    dag_cost(&in_e, target) > dag_cost(&out_e, target) + 1e-9
                });
        if rep.rewrite_cost_delta <= 1e-9
            && rep.optimized_cost + 1e-9 >= rep.input_cost
            && !raw_compiled_canonical_drop
        {
            continue;
        }
        let duplicates_compound = rep
            .optimized_sexpr
            .parse::<KernelExpr>()
            .ok()
            .is_some_and(|e| expr_duplicates_compound_operand(&e));
        let replacement = match lang {
            AegraphLang::Python => {
                if duplicates_compound {
                    // Use walrus-CSE lowering so compound operands are never re-evaluated;
                    // skip splice entirely if CSE was unavailable or multi-line.
                    let Some(cse) = rep.python_cse_code else {
                        continue;
                    };
                    if cse.contains('\n') || rep.optimized_cost + 1e-9 >= rep.input_cost {
                        continue;
                    }
                    cse
                } else {
                    rep.python_code
                }
            }
            AegraphLang::Rust
            | AegraphLang::C
            | AegraphLang::Cpp
            | AegraphLang::Cuda
            | AegraphLang::Go => {
                if duplicates_compound {
                    continue;
                }
                rep.rust_code
            }
        };
        if !replacement.is_empty() && replacement != *expr && !replacement.contains('\n') {
            if !rep.llvm_o3_equivalent && rep.cost_delta > 1e-9 {
                genuine_savings += rep.cost_delta;
            }
            out.push((expr.clone(), replacement));
        }
    }
    (out, genuine_savings)
}
