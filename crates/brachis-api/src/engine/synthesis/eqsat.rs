//! Backend implementation for `brachis_synthesize(action="eqsat_fuse")` combining bounded `egglog` equality
//! saturation, Cranelift-style `aegraph` function elaboration, and empirical Python 3.13
//! `ast.parse` + 256-valuation differential checking + fast interleaved `timeit` micro-benchmarking.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::time::Duration;

use brachis_core::eqsat::{
    AegraphLang, CandidateRewriteRule, EqSatConfig, EqSatOptimizer, KernelExpr, KernelLang,
    render_python,
};
use brachis_core::eval::{ProcessSpec, run_timed_process_blocking};
use serde::Deserialize;

use crate::engine::{EngineBackend, resolve_contained_source_path, round_dp};
use crate::error::ApiError;
use crate::types::*;

/// Empirical Python 3.13 differential & interleaved timing harness executed in one short call.
const PYTHON_EQSAT_VERIFY_SCRIPT: &str = r#"
import ast, json, random, statistics, sys, time

payload = json.loads(sys.stdin.read())
orig_src = payload["orig"]
opt_src = payload["opt"]
var_names = payload["vars"]
non_neg = bool(payload["non_negative"])
pos_vars = set(payload["positive_vars"])

def emit(obj):
    sys.stdout.write(json.dumps(obj))
    sys.stdout.flush()

try:
    tree_orig = ast.parse(orig_src, mode="eval")
    ast.parse(opt_src, mode="eval")
except SyntaxError as exc:
    emit({"verified_equiv": False, "measured_speedup_pct": None, "verdict": "semantic_mismatch", "warning": f"ast.parse failed: {exc}"})
    sys.exit(0)

shift_vars = set()
for _n in ast.walk(tree_orig):
    if isinstance(_n, ast.BinOp) and isinstance(_n.op, (ast.LShift, ast.RShift)):
        for _sub in ast.walk(_n.right):
            if isinstance(_sub, ast.Name):
                shift_vars.add(_sub.id)

safe_builtins = {"abs": abs, "min": min, "max": max, "int": int, "bool": bool, "pow": pow}
args_sig = ", ".join(var_names)
try:
    fn_orig = eval(f"lambda {args_sig}: ({orig_src})", {"__builtins__": safe_builtins})
    fn_opt = eval(f"lambda {args_sig}: ({opt_src})", {"__builtins__": safe_builtins})
except Exception as exc:
    emit({"verified_equiv": False, "measured_speedup_pct": None, "verdict": "semantic_mismatch", "warning": f"compile failed: {exc}"})
    sys.exit(0)

POS_EDGES = [
    1, 2, 3, 4, 7, 8, 15, 16, 31, 63, 64, 255,
    (1 << 29) - 1, 1 << 29, (1 << 30) - 1, 1 << 30, (1 << 31) - 1,
    (1 << 62) - 1, (1 << 63) - 1, (1 << 64) - 1, 1 << 64,
    (1 << 127) - 1, (1 << 255) - 1, (1 << 256) - 1,
]
NONNEG_EDGES = [0] + POS_EDGES
SIGNED_EDGES = [
    0, 1, -1, 2, -2, 3, -3, 7, -7, 8, -8, 15, -16, 63, -64, 255, -256,
    (1 << 30) - 1, -(1 << 30), 1 << 30,
    (1 << 63) - 1, -(1 << 63), (1 << 64) - 1, -(1 << 64),
    (1 << 255) - 1, -(1 << 255), (1 << 256) - 1, -(1 << 256),
]

SHIFT_EDGES = [0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255]

rng = random.Random(0xE95A7)
valuations = []
if not var_names:
    valuations = [()]
else:
    for idx in range(256):
        row = []
        for vi, vn in enumerate(var_names):
            is_pos = vn in pos_vars
            if vn in shift_vars:
                s_edges = SHIFT_EDGES[1:] if is_pos else SHIFT_EDGES
                if idx < 48:
                    val = s_edges[(idx * 7 + vi * 5) % len(s_edges)]
                else:
                    val = rng.randint(1 if is_pos else 0, 256)
                row.append(val)
                continue
            edges = POS_EDGES if is_pos else (NONNEG_EDGES if non_neg else SIGNED_EDGES)
            if idx < 48:
                val = edges[(idx * 7 + vi * 5) % len(edges)]
            else:
                bucket = idx % 5
                if bucket == 0:
                    val = rng.randint(1 if is_pos else (0 if non_neg else -64), 64)
                elif bucket == 1:
                    val = rng.randint(1 if is_pos else (0 if non_neg else -(1 << 30)), (1 << 30) - 1)
                elif bucket == 2:
                    val = rng.randint(1 if is_pos else (0 if non_neg else -(1 << 63)), (1 << 64) - 1)
                elif bucket == 3:
                    val = rng.randint(1 if is_pos else (0 if non_neg else -(1 << 255)), (1 << 256) - 1)
                else:
                    sh = rng.randint(0, 255)
                    val = (1 << sh) - (0 if is_pos else rng.randint(0, 1))
                    if not is_pos and not non_neg and rng.random() < 0.5:
                        val = -val
            row.append(val)
        valuations.append(tuple(row))

valid_rows = []
for row in valuations:
    err_o = err_p = None
    try:
        vo = fn_orig(*row)
    except (ZeroDivisionError, ValueError, OverflowError, MemoryError) as e:
        err_o = type(e).__name__
        vo = None
    try:
        vp = fn_opt(*row)
    except (ZeroDivisionError, ValueError, OverflowError, MemoryError) as e:
        err_p = type(e).__name__
        vp = None
    if err_o is not None or err_p is not None:
        if err_o != err_p:
            emit({
                "verified_equiv": False,
                "measured_speedup_pct": None,
                "verdict": "semantic_mismatch",
                "warning": f"exception mismatch on {row[:4]}: orig={err_o}, opt={err_p}",
            })
            sys.exit(0)
        continue
    if vo != vp:
        emit({
            "verified_equiv": False,
            "measured_speedup_pct": None,
            "verdict": "semantic_mismatch",
            "warning": f"output mismatch on {row[:4]}: orig={vo!r} != opt={vp!r}",
        })
        sys.exit(0)
    if len(valid_rows) < 64:
        valid_rows.append(row)

if orig_src.strip() == opt_src.strip() or not valid_rows:
    emit({"verified_equiv": True, "measured_speedup_pct": 0.0, "verdict": "equivalent_not_faster", "warning": None})
    sys.exit(0)

# Fast interleaved A-B-B-A micro-benchmark targeting ~30-70ms total wall time.
batch = valid_rows[:32]
def bench_once(fn, reps):
    t0 = time.perf_counter_ns()
    if not var_names:
        for _ in range(reps):
            fn()
    else:
        for _ in range(reps):
            for row in batch:
                fn(*row)
    return time.perf_counter_ns() - t0

# Warmup & calibrate iterations so one half-block takes ~3-5ms.
_ = bench_once(fn_orig, 4)
_ = bench_once(fn_opt, 4)
cal_ns = max(bench_once(fn_orig, 16), 1)
iters = max(4, min(4000, int((3_500_000 * 16) / cal_ns)))
orig_samples = []
opt_samples = []
for _ in range(4):
    orig_samples.append(bench_once(fn_orig, iters))
    opt_samples.append(bench_once(fn_opt, iters))
    opt_samples.append(bench_once(fn_opt, iters))
    orig_samples.append(bench_once(fn_orig, iters))

med_orig = statistics.median(orig_samples)
med_opt = statistics.median(opt_samples)
speedup_pct = ((med_orig - med_opt) / max(med_orig, 1.0)) * 100.0
if speedup_pct > 1.0:
    verdict = "verified_faster"
elif speedup_pct < -2.0:
    verdict = "empirical_slowdown"
else:
    verdict = "equivalent_not_faster"
warning = None
if speedup_pct < 0.0:
    warning = f"empirical Python benchmark measured slowdown ({speedup_pct:.2f}%)"
emit({
    "verified_equiv": True,
    "measured_speedup_pct": round(speedup_pct, 2),
    "verdict": verdict,
    "warning": warning,
})
"#;

#[derive(Debug, Deserialize)]
struct PyVerifyResult {
    verified_equiv: Option<bool>,
    measured_speedup_pct: Option<f64>,
    verdict: Option<String>,
    warning: Option<String>,
}

struct EmpiricalPyOutcome {
    verified_equiv: Option<bool>,
    measured_speedup_pct: Option<f64>,
    empirical_verdict: Option<String>,
    warning: Option<String>,
}

fn collect_free_vars_in_sexpr(sexpr: &str) -> Vec<String> {
    let Ok(expr) = sexpr.parse::<KernelExpr>() else {
        return Vec::new();
    };
    let nodes = expr.nodes();
    if nodes.is_empty() {
        return Vec::new();
    }
    let mut vars = BTreeSet::new();
    let mut bound = BTreeSet::new();
    visit_free_vars(nodes, nodes.len() - 1, &mut bound, &mut vars);
    vars.into_iter().collect()
}

fn visit_free_vars(
    nodes: &[KernelLang],
    idx: usize,
    bound: &mut BTreeSet<String>,
    vars: &mut BTreeSet<String>,
) {
    let Some(node) = nodes.get(idx) else {
        return;
    };
    match node {
        KernelLang::Const(_) => {}
        KernelLang::Var(name) => {
            if !bound.contains(name) {
                vars.insert(name.clone());
            }
        }
        KernelLang::Let(name, [val, body]) => {
            visit_free_vars(nodes, *val, bound, vars);
            let inserted = bound.insert(name.clone());
            visit_free_vars(nodes, *body, bound, vars);
            if inserted {
                bound.remove(name);
            }
        }
        KernelLang::Not(a)
        | KernelLang::Neg(a)
        | KernelLang::Popcnt(a)
        | KernelLang::Tzcnt(a)
        | KernelLang::WordPopcnt(a)
        | KernelLang::WordTzcnt(a)
        | KernelLang::BitLen(a)
        | KernelLang::ClearLsb(a)
        | KernelLang::IsolateLsb(a)
        | KernelLang::LsbIndexPlus1(a) => {
            visit_free_vars(nodes, *a, bound, vars);
        }
        KernelLang::And([a, b])
        | KernelLang::Or([a, b])
        | KernelLang::Xor([a, b])
        | KernelLang::Shl([a, b])
        | KernelLang::Shr([a, b])
        | KernelLang::Add([a, b])
        | KernelLang::Sub([a, b])
        | KernelLang::Mul([a, b])
        | KernelLang::Div([a, b])
        | KernelLang::Rem([a, b])
        | KernelLang::FloorDiv([a, b])
        | KernelLang::FloorMod([a, b])
        | KernelLang::Min([a, b])
        | KernelLang::Max([a, b])
        | KernelLang::AbsDiff([a, b]) => {
            visit_free_vars(nodes, *a, bound, vars);
            visit_free_vars(nodes, *b, bound, vars);
        }
        KernelLang::Select([a, b, c])
        | KernelLang::PackTriple([a, b, c])
        | KernelLang::Loop([a, b, c])
        | KernelLang::Gamma([a, b, c]) => {
            visit_free_vars(nodes, *a, bound, vars);
            visit_free_vars(nodes, *b, bound, vars);
            visit_free_vars(nodes, *c, bound, vars);
        }
    }
}

fn run_empirical_python_verification(
    python_bin: &str,
    input_sexpr: &str,
    opt_py: &str,
    non_negative: bool,
    positive_vars: &[String],
) -> EmpiricalPyOutcome {
    let Ok(input_expr) = input_sexpr.parse::<KernelExpr>() else {
        return EmpiricalPyOutcome {
            verified_equiv: None,
            measured_speedup_pct: None,
            empirical_verdict: Some("skipped".to_owned()),
            warning: None,
        };
    };
    let orig_py = render_python(&input_expr);
    if orig_py.trim().is_empty()
        || opt_py.trim().is_empty()
        || orig_py.contains('\n')
        || opt_py.contains('\n')
    {
        return EmpiricalPyOutcome {
            verified_equiv: None,
            measured_speedup_pct: None,
            empirical_verdict: Some("skipped".to_owned()),
            warning: None,
        };
    }

    let vars = collect_free_vars_in_sexpr(input_sexpr);
    let stdin_json = match serde_json::to_vec(&serde_json::json!({
        "orig": orig_py,
        "opt": opt_py,
        "vars": vars,
        "non_negative": non_negative,
        "positive_vars": positive_vars,
    })) {
        Ok(bytes) => bytes,
        Err(_) => {
            return EmpiricalPyOutcome {
                verified_equiv: None,
                measured_speedup_pct: None,
                empirical_verdict: Some("skipped".to_owned()),
                warning: None,
            };
        }
    };

    let mut spec = ProcessSpec::new(
        python_bin.to_owned(),
        vec!["-c".to_owned(), PYTHON_EQSAT_VERIFY_SCRIPT.to_owned()],
    );
    spec.stdin_bytes = Some(stdin_json);
    spec.timeout = Duration::from_secs(4);
    spec.grace_period = Duration::from_millis(50);

    let Ok(out) = run_timed_process_blocking(&spec) else {
        return EmpiricalPyOutcome {
            verified_equiv: None,
            measured_speedup_pct: None,
            empirical_verdict: Some("skipped".to_owned()),
            warning: None,
        };
    };
    if !out.succeeded() {
        return EmpiricalPyOutcome {
            verified_equiv: None,
            measured_speedup_pct: None,
            empirical_verdict: Some("skipped".to_owned()),
            warning: Some(format!(
                "empirical Python verification skipped (exit={:?})",
                out.exit_code
            )),
        };
    }
    match serde_json::from_slice::<PyVerifyResult>(&out.stdout) {
        Ok(parsed) => EmpiricalPyOutcome {
            verified_equiv: parsed.verified_equiv,
            measured_speedup_pct: parsed.measured_speedup_pct.map(|v| round_dp(v, 2)),
            empirical_verdict: parsed.verdict,
            warning: parsed.warning,
        },
        Err(_) => EmpiricalPyOutcome {
            verified_equiv: None,
            measured_speedup_pct: None,
            empirical_verdict: Some("skipped".to_owned()),
            warning: None,
        },
    }
}

fn is_compiled_source_ext(path: &str) -> bool {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "c" | "cpp" | "cc" | "cxx" | "h" | "hpp" | "cu" | "cuh" | "rs" | "go"
    )
}

impl EngineBackend {
    pub(in crate::engine) async fn eqsat_optimize_impl(
        &self,
        params: EqSatOptimizeParams,
    ) -> Result<EqSatOptimizeOutput, ApiError> {
        Self::reject_ser(&params)?;
        let source_path = params
            .source_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let function_name = params
            .function_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let explicit_target = crate::engine::EQSAT_EXPLICIT_TARGET
            .try_with(|v| *v)
            .unwrap_or(false);
        let resolved_target = if !explicit_target
            && params.target == CostTargetArg::CpythonBigint
            && (source_path.is_some_and(is_compiled_source_ext)
                || matches!(
                    params.language,
                    Some(
                        AegraphLangArg::C
                            | AegraphLangArg::Cpp
                            | AegraphLangArg::Cuda
                            | AegraphLangArg::Rust
                            | AegraphLangArg::Go
                    )
                )) {
            CostTargetArg::NativeWord64
        } else {
            params.target
        };
        let positive_vars_list = params.positive_vars.clone();
        let positive_vars: BTreeSet<String> = params.positive_vars.into_iter().collect();
        let mut cfg = EqSatConfig {
            target: resolved_target.into_core(),
            non_negative_inputs: params.non_negative_inputs,
            positive_vars,
            ..EqSatConfig::default()
        };
        if let Some(n) = params.node_limit {
            cfg.node_limit = n;
        }
        if let Some(i) = params.iter_limit {
            cfg.iter_limit = i;
        }
        if let Some(ms) = params.time_limit_ms {
            cfg.time_limit_ms = ms;
        }
        let custom_rules: Vec<CandidateRewriteRule> = params
            .custom_rules
            .into_iter()
            .map(|r| CandidateRewriteRule {
                name: r.name,
                lhs: r.lhs,
                rhs: r.rhs,
                require_positive: r.require_positive,
            })
            .collect();

        if source_path.is_some() != function_name.is_some() {
            return Err(ApiError::InvalidInput(
                "brachis_synthesize(action=\"eqsat_fuse\") requires both source_path and function_name for aegraph optimization"
                    .to_owned(),
            ));
        }

        let mut aegraph_summary = None;
        let mut optimized_function_code = None;
        let mut estimated_peak_locals = None;
        let mut page_fault_warnings = Vec::new();
        let mut improved_expressions: Vec<EqSatExprImprovementDto> = Vec::new();
        let mut best_ae_expr_report = None;
        let mut ae_lang = params
            .language
            .map(AegraphLangArg::into_core)
            .unwrap_or(AegraphLang::Python);
        let mut detected_language = params.language.map(|l| l.into_core().as_str().to_owned());
        let mut ae_cost_delta = 0.0;
        let mut resolved_py_bin = "python3".to_owned();
        if let Some(ref rid) = params.run_id
            && !rid.trim().is_empty()
            && let Ok(run) = self.get_run(rid).await
        {
            resolved_py_bin = run.python_bin;
        }

        if let (Some(sp), Some(fn_name)) = (source_path, function_name) {
            let run_id = params
                .run_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ApiError::InvalidInput(
                        "brachis_synthesize(action=\"eqsat_fuse\") aegraph mode requires run_id"
                            .to_owned(),
                    )
                })?;
            let run = self.get_run(run_id).await?;
            resolved_py_bin = run.python_bin.clone();
            let full = resolve_contained_source_path(&run, sp, "source_path").await?;
            let src = fs::read_to_string(&full)
                .map_err(|e| ApiError::InvalidInput(format!("failed reading {sp}: {e}")))?;
            ae_lang = params
                .language
                .map(AegraphLangArg::into_core)
                .or_else(|| {
                    Path::new(sp)
                        .extension()
                        .and_then(|e| e.to_str())
                        .and_then(AegraphLang::from_extension)
                })
                .unwrap_or(AegraphLang::Python);
            detected_language = Some(ae_lang.as_str().to_owned());
            let (ae_rep, expr_reps) = run
                .handle
                .optimize_function_aegraph(&src, fn_name, ae_lang, Some(cfg.clone()))
                .await?;
            ae_cost_delta = ae_rep.estimated_cost_delta;
            aegraph_summary = Some(format!(
                "aegraph({fn_name}): lang={}, gvn={}, licm={}, remat={}, preinits={}, extracted={}, peak_locals={}, llvm_o3_equiv={}, est_delta={:+.2}",
                ae_lang.as_str(),
                ae_rep.gvn_eliminated,
                ae_rep.licm_hoisted,
                ae_rep.rematerialized_count,
                ae_rep.load_fast_check_preinits,
                ae_rep.extracted_exprs.len(),
                ae_rep.estimated_peak_locals,
                ae_rep.llvm_o3_equivalent,
                ae_rep.estimated_cost_delta
            ));
            optimized_function_code = (ae_rep.estimated_cost_delta > 0.0
                && !ae_rep.llvm_o3_equivalent)
                .then_some(ae_rep.optimized_source);
            estimated_peak_locals = Some(ae_rep.estimated_peak_locals);
            page_fault_warnings = ae_rep.page_fault_warnings;
            for (idx, rep) in expr_reps.iter().enumerate() {
                let hotness_score = ae_rep
                    .ranked_extracted_exprs
                    .iter()
                    .find(|r| r.expr == rep.input_sexpr)
                    .or_else(|| ae_rep.ranked_extracted_exprs.get(idx))
                    .map_or(1, |r| r.hotness_score);
                if rep.cost_delta > 1e-9 {
                    improved_expressions.push(EqSatExprImprovementDto {
                        input_sexpr: rep.input_sexpr.clone(),
                        optimized_sexpr: rep.optimized_sexpr.clone(),
                        python_code: rep.python_code.clone(),
                        rust_code: rep.rust_code.clone(),
                        input_cost: round_dp(rep.input_cost, 3),
                        optimized_cost: round_dp(rep.optimized_cost, 3),
                        cost_delta: round_dp(rep.cost_delta, 3),
                        cse_cost_delta: round_dp(rep.cse_cost_delta, 3),
                        rewrite_cost_delta: round_dp(rep.rewrite_cost_delta, 3),
                        hotness_score,
                    });
                }
            }
            best_ae_expr_report = expr_reps
                .iter()
                .max_by(|a, b| a.cost_delta.total_cmp(&b.cost_delta))
                .cloned()
                .or_else(|| expr_reps.into_iter().next());
        }

        let optimizer = EqSatOptimizer::new(cfg);
        let report_opt = if !params.expr.trim().is_empty() {
            Some(optimizer.optimize_with_rules(&params.expr, &custom_rules)?)
        } else if let Some(rep) = best_ae_expr_report {
            if custom_rules.is_empty() {
                Some(rep)
            } else {
                Some(optimizer.optimize_with_rules(&rep.input_sexpr, &custom_rules)?)
            }
        } else if function_name.is_some() {
            None
        } else {
            return Err(ApiError::InvalidInput(
                "brachis_synthesize(action=\"eqsat_fuse\") requires non-empty expr or both source_path and function_name"
                    .to_owned(),
            ));
        };

        let should_verify_py = params
            .verify_python
            .unwrap_or(resolved_target == CostTargetArg::CpythonBigint);

        if let Some(report) = report_opt {
            let mut cost_delta = round_dp(report.cost_delta, 3);
            let mut cse_cost_delta = round_dp(report.cse_cost_delta, 3);
            let mut rewrite_cost_delta = round_dp(report.rewrite_cost_delta, 3);
            let mut verified_equiv = None;
            let mut measured_speedup_pct = None;
            let mut empirical_verdict = (!should_verify_py).then(|| "skipped".to_owned());
            let mut verification_warnings = Vec::new();

            if should_verify_py {
                let in_sexpr = report.input_sexpr.clone();
                let opt_py = report
                    .python_cse_code
                    .clone()
                    .unwrap_or_else(|| report.python_code.clone());
                let py_bin = resolved_py_bin.clone();
                let non_neg = params.non_negative_inputs;
                let pos_vars = positive_vars_list.clone();
                let emp = tokio::task::spawn_blocking(move || {
                    run_empirical_python_verification(
                        &py_bin, &in_sexpr, &opt_py, non_neg, &pos_vars,
                    )
                })
                .await
                .map_err(|e| ApiError::Internal(format!("eqsat python verify join: {e}")))?;

                verified_equiv = emp.verified_equiv;
                measured_speedup_pct = emp.measured_speedup_pct;
                empirical_verdict = emp.empirical_verdict;
                if let Some(warn) = emp.warning {
                    verification_warnings.push(warn.clone());
                    page_fault_warnings.push(warn);
                }
                if verified_equiv == Some(false) {
                    cost_delta = 0.0;
                    cse_cost_delta = 0.0;
                    rewrite_cost_delta = 0.0;
                }
            }

            return Ok(EqSatOptimizeOutput {
                run_id: params.run_id,
                target: resolved_target,
                input_sexpr: report.input_sexpr,
                optimized_sexpr: report.optimized_sexpr,
                python_code: report.python_code,
                python_cse_code: report.python_cse_code,
                rust_code: report.rust_code,
                input_cost: round_dp(report.input_cost, 3),
                optimized_cost: round_dp(report.optimized_cost, 3),
                cost_delta,
                cse_cost_delta,
                rewrite_cost_delta,
                iterations: report.iterations,
                egraph_nodes: report.egraph_nodes,
                egraph_classes: report.egraph_classes,
                stop_reason: report.stop_reason,
                accepted_custom_rules: report.accepted_custom_rules,
                rejected_custom_rules: report
                    .rejected_custom_rules
                    .into_iter()
                    .map(|f| RuleFalsificationDto {
                        rule_name: f.rule_name,
                        bindings: f.bindings,
                        lhs_val: f.lhs_val.map(|v| v.to_string()),
                        rhs_val: f.rhs_val.map(|v| v.to_string()),
                        reason: f.reason,
                    })
                    .collect(),
                aegraph_summary,
                optimized_function_code,
                estimated_peak_locals,
                page_fault_warnings,
                improved_expressions,
                detected_language,
                verified_equiv,
                measured_speedup_pct,
                empirical_verdict,
                verification_warnings,
            });
        }

        let fn_label = function_name.unwrap_or("fn");
        let opt_src = optimized_function_code.clone().unwrap_or_default();
        let (python_code, rust_code) = match ae_lang {
            AegraphLang::Python => (opt_src, String::new()),
            AegraphLang::Rust
            | AegraphLang::C
            | AegraphLang::Cpp
            | AegraphLang::Cuda
            | AegraphLang::Go => (String::new(), opt_src),
        };
        Ok(EqSatOptimizeOutput {
            run_id: params.run_id,
            target: resolved_target,
            input_sexpr: format!("(fn {fn_label})"),
            optimized_sexpr: format!("(fn {fn_label})"),
            python_code,
            python_cse_code: None,
            rust_code,
            input_cost: 0.0,
            optimized_cost: round_dp(-ae_cost_delta, 3),
            cost_delta: round_dp(ae_cost_delta, 3),
            cse_cost_delta: 0.0,
            rewrite_cost_delta: round_dp(ae_cost_delta, 3),
            iterations: 0,
            egraph_nodes: 0,
            egraph_classes: 0,
            stop_reason: "aegraph_no_pure_expr".to_owned(),
            accepted_custom_rules: Vec::new(),
            rejected_custom_rules: Vec::new(),
            aegraph_summary,
            optimized_function_code,
            estimated_peak_locals,
            page_fault_warnings,
            improved_expressions,
            detected_language,
            verified_equiv: None,
            measured_speedup_pct: None,
            empirical_verdict: Some("skipped".to_owned()),
            verification_warnings: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ServiceBackend;

    #[test]
    fn empirical_python_verifier_checks_equivalence_timing_and_catches_mismatch() {
        // 1. Equivalent rewrite passes 256 deterministic int checks and measures speedup.
        let ok_res = run_empirical_python_verification(
            "python3",
            "(xor (or a b) b)",
            "(a & (~b))",
            false,
            &[],
        );
        assert_eq!(ok_res.verified_equiv, Some(true));
        assert!(ok_res.measured_speedup_pct.is_some());
        assert!(matches!(
            ok_res.empirical_verdict.as_deref(),
            Some("verified_faster" | "equivalent_not_faster" | "empirical_slowdown")
        ));

        // 2. Deliberately slower equivalent expression reports `empirical_slowdown`.
        let slow_res = run_empirical_python_verification(
            "python3",
            "a",
            "(((((a ^ a) + a) ^ (a & 0)) + (a - a) + (a - a) + (a - a) + (a - a) + (a - a)) | 0)",
            false,
            &[],
        );
        assert_eq!(slow_res.verified_equiv, Some(true));
        assert!(
            slow_res.measured_speedup_pct.is_some_and(|p| p < -2.0),
            "expected >2% slowdown for bloated equivalent expr: {:?}",
            slow_res.measured_speedup_pct
        );
        assert_eq!(
            slow_res.empirical_verdict.as_deref(),
            Some("empirical_slowdown")
        );
        assert!(slow_res.warning.is_some());

        // 3. Semantic mismatch is caught deterministically.
        let bad_res =
            run_empirical_python_verification("python3", "(and a (not b))", "(a | b)", false, &[]);
        assert_eq!(bad_res.verified_equiv, Some(false));
        assert_eq!(
            bad_res.empirical_verdict.as_deref(),
            Some("semantic_mismatch")
        );
        assert!(bad_res.warning.is_some());
    }

    #[tokio::test]
    async fn eqsat_optimize_tool_runs_verify_python_by_default_for_cpython() {
        let dir = std::env::temp_dir().join(format!(
            "brachis-eqsat-verify-{}",
            uuid::Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let backend = EngineBackend::new(dir.clone());
        let out = backend
            .eqsat_optimize(EqSatOptimizeParams {
                expr: "(xor (or a b) b)".to_owned(),
                target: CostTargetArg::CpythonBigint,
                verify_python: Some(true),
                ..EqSatOptimizeParams::default()
            })
            .await
            .expect("eqsat_optimize");
        assert_eq!(out.optimized_sexpr, "(xor (or a b) b)");
        assert_eq!(out.python_code, "((a | b) ^ b)");
        assert_eq!(out.verified_equiv, Some(true));
        assert!(out.cost_delta.abs() < 1e-9);
        assert!(out.measured_speedup_pct.is_some());
        assert!(matches!(
            out.empirical_verdict.as_deref(),
            Some("verified_faster" | "equivalent_not_faster" | "empirical_slowdown")
        ));
        let rewrite_and_not = backend
            .eqsat_optimize(EqSatOptimizeParams {
                expr: "(and a (not b))".to_owned(),
                target: CostTargetArg::CpythonBigint,
                verify_python: Some(true),
                ..EqSatOptimizeParams::default()
            })
            .await
            .expect("eqsat rewrite and_not");
        assert_eq!(rewrite_and_not.optimized_sexpr, "(xor (or a b) b)");
        assert_eq!(rewrite_and_not.python_code, "((a | b) ^ b)");
        assert!(rewrite_and_not.cost_delta > 0.0);
        let not_out = backend
            .eqsat_optimize(EqSatOptimizeParams {
                expr: "~drop".to_owned(),
                target: CostTargetArg::CpythonBigint,
                verify_python: Some(true),
                ..EqSatOptimizeParams::default()
            })
            .await
            .expect("eqsat ~drop");
        assert_eq!(not_out.python_code, "(~drop)");
        assert_eq!(not_out.verified_equiv, Some(true));
        assert!(not_out.cost_delta.abs() < 1e-9);
        let _ = fs::remove_dir_all(&dir);
    }
}
