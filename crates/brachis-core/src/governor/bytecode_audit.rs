//! Fast in-memory static AST and CPython bytecode auditor for hot-loop slot pressure,
//! `LOAD_FAST_CHECK` hazards, and unbounded whole-file `.read().split()` anti-patterns.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::config::MetrologyConfig;
use crate::eval::timing::{ProcessSpec, run_timed_process_blocking};

use super::gate_diagnostics::{GateDiagnosticEntry, GateSeverity};

const DEFAULT_MAX_HOT_LOCALS: usize = 16;
const DEFAULT_REQUIRE_BENCH_HOT_LOCALS: usize = 24;
const DEFAULT_HARD_MAX_HOT_LOCALS: usize = 32;

/// Static AST and CPython bytecode metrics for a single Python function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionBytecodeStats {
    /// Logical file path from the audited source map.
    pub file: String,
    /// Function or method name.
    pub name: String,
    /// 1-based source line number of the `def` / `async def` header.
    pub lineno: usize,
    /// Number of fast local slots (`code.co_nlocals`).
    pub co_nlocals: usize,
    /// Local variable names at slot indices `>= 16` (`co_varnames[16:]`), excluded from
    /// CPython `LOAD_FAST_LOAD_FAST` superinstruction fusion.
    pub overflowing_locals: Vec<String>,
    /// Distinct fast local variable names touched by bytecode inside nested-loop line spans.
    #[serde(default)]
    pub inner_loop_hot_locals: usize,
    /// Local variable names at slot indices `>= 16` actually referenced by bytecode instructions
    /// inside nested-loop line spans (`LOAD_FAST`, `LOAD_FAST_LOAD_FAST`, `STORE_FAST`,
    /// `LOAD_FAST_CHECK`), excluding cold setup/teardown locals outside the inner loop.
    #[serde(default)]
    pub inner_loop_overflow_locals: Vec<String>,
    /// Number of `LOAD_FAST_CHECK` opcodes inside nested-loop line spans.
    #[serde(default)]
    pub inner_loop_load_fast_check_count: usize,
    /// Number of `LOAD_FAST_CHECK` opcodes inside this function's code object.
    pub load_fast_check_count: usize,
    /// Sorted unique source line numbers where `LOAD_FAST_CHECK` appears.
    pub load_fast_check_lines: Vec<usize>,
    /// Number of `LOAD_FAST_LOAD_FAST` superinstructions inside this function's code object.
    pub load_fast_load_fast_count: usize,
    /// Total bytecode instructions in this function's code object.
    pub total_instructions: usize,
    /// Total AST nodes inside this function's AST subtree.
    pub ast_nodes: usize,
    /// Whether this function is considered hot (nested loop, recursive, or caller-listed).
    pub is_hot_candidate: bool,
    /// Whether this function contains a nested loop (depth >= 2).
    pub has_nested_loop: bool,
    /// Whether this function directly invokes itself recursively.
    pub is_recursive: bool,
}

impl FunctionBytecodeStats {
    /// Returns effective hot-loop local slot pressure: for nested-loop functions, inspects only
    /// inner-loop bytecode references (`16 + inner_loop_overflow_locals.len()` when slots `>= 16`
    /// are touched in the inner loop, or `inner_loop_hot_locals.min(16)` when zero overflowing
    /// slots are touched inside nested loops); for non-nested hot functions, uses `co_nlocals`.
    #[must_use]
    pub fn effective_hot_locals(&self) -> usize {
        if self.has_nested_loop {
            if self.inner_loop_overflow_locals.is_empty() {
                self.inner_loop_hot_locals.min(16)
            } else {
                16 + self.inner_loop_overflow_locals.len()
            }
        } else {
            self.co_nlocals
        }
    }

    /// Returns the list of overflowing local names relevant to hot-loop evaluation.
    #[must_use]
    pub fn active_overflow_locals(&self) -> &[String] {
        if self.has_nested_loop {
            self.inner_loop_overflow_locals.as_slice()
        } else {
            self.overflowing_locals.as_slice()
        }
    }
}

/// Complete static + bytecode audit report across a candidate's Python source files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BytecodeAuditReport {
    /// Python runtime `major.minor.micro` version string used for compilation/disassembly.
    pub python_version: String,
    /// Formatted syntax error if any source file failed to parse/compile.
    pub syntax_error: Option<String>,
    /// Combined byte length of all audited `.py` sources.
    pub total_source_bytes: usize,
    /// Combined AST node count across all audited `.py` sources.
    pub total_ast_nodes: usize,
    /// Per-function bytecode and structural statistics.
    pub functions: Vec<FunctionBytecodeStats>,
    /// Detected unbounded whole-file `.read().split()` / `.splitlines()` sites.
    pub raw_split_sites: Vec<String>,
    /// End-to-end wall-clock duration of the audit in milliseconds.
    pub audit_elapsed_ms: f64,
    /// Whether the audit was skipped (e.g., no `.py` files or Python unavailable).
    pub skipped: bool,
    /// Human-readable reason when [`Self::skipped`] is `true`.
    pub skip_reason: Option<String>,
}

impl BytecodeAuditReport {
    /// Returns the maximum [`FunctionBytecodeStats::effective_hot_locals`] across hot functions.
    #[must_use]
    pub fn max_hot_locals(&self, extra_hot_names: &[String]) -> Option<usize> {
        self.functions
            .iter()
            .filter(|f| f.is_hot_candidate || extra_hot_names.iter().any(|name| name == &f.name))
            .map(FunctionBytecodeStats::effective_hot_locals)
            .max()
    }

    /// Finds the matching parent function stats by `(file, name)` first, then by `name`.
    #[must_use]
    pub fn find_function(&self, file: &str, name: &str) -> Option<&FunctionBytecodeStats> {
        self.functions
            .iter()
            .find(|f| f.file == file && f.name == name)
            .or_else(|| self.functions.iter().find(|f| f.name == name))
    }
}

/// Policy thresholds controlling whether bytecode findings are hard errors or soft warnings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BytecodePolicy {
    /// When `true`, policy violations go to `hard_violations`; when `false`, to `warnings`.
    /// Syntax errors always land in `hard_violations` regardless of this flag.
    pub enforce_hard: bool,
    /// Maximum allowed `co_nlocals` for hot functions (defaults to `16`).
    pub max_hot_locals: usize,
    /// Whether `LOAD_FAST_CHECK` inside hot functions is flagged (defaults to `true`).
    pub forbid_load_fast_check_in_hot: bool,
    /// Optional upper bound on total Python source bytes ("compile tax").
    pub max_compile_tax_bytes: Option<usize>,
    /// Whether unbounded `.read().split()` sites are flagged (defaults to `true`).
    pub forbid_raw_split: bool,
    /// Additional function names to treat as hot candidates alongside loop/recursive functions.
    pub hot_function_names: Vec<String>,
}

impl Default for BytecodePolicy {
    fn default() -> Self {
        Self {
            enforce_hard: false,
            max_hot_locals: DEFAULT_MAX_HOT_LOCALS,
            forbid_load_fast_check_in_hot: true,
            max_compile_tax_bytes: None,
            forbid_raw_split: true,
            hot_function_names: Vec::new(),
        }
    }
}

/// Parent-relative tiered bytecode policy separating soft warnings (`warn_hot_locals`),
/// measured-gain bands (`require_bench_hot_locals`), and hard rejections (`hard_max_hot_locals`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TieredBytecodePolicy {
    /// When `true`, breaches above `hard_max_hot_locals` (and newly introduced `LOAD_FAST_CHECK`,
    /// raw-split, or compile-tax breaches) produce hard violations; when `false`, soft warnings.
    pub enforce_hard: bool,
    /// Soft warning threshold for hot-loop local slots (default `16`).
    pub warn_hot_locals: usize,
    /// Band upper bound where hot-loop locals warn and require measured gain (default `24`).
    pub require_bench_hot_locals: usize,
    /// Hard-rejection threshold when `enforce_hard == true` (default `32`).
    pub hard_max_hot_locals: usize,
    /// Whether `LOAD_FAST_CHECK` inside hot functions is flagged (default `true`).
    pub forbid_load_fast_check_in_hot: bool,
    /// Optional upper bound on total Python source bytes ("compile tax").
    pub max_compile_tax_bytes: Option<usize>,
    /// Whether unbounded `.read().split()` sites are flagged (default `true`).
    pub forbid_raw_split: bool,
    /// Additional function names to treat as hot candidates alongside loop/recursive functions.
    pub hot_function_names: Vec<String>,
}

impl Default for TieredBytecodePolicy {
    fn default() -> Self {
        Self {
            enforce_hard: false,
            warn_hot_locals: DEFAULT_MAX_HOT_LOCALS,
            require_bench_hot_locals: DEFAULT_REQUIRE_BENCH_HOT_LOCALS,
            hard_max_hot_locals: DEFAULT_HARD_MAX_HOT_LOCALS,
            forbid_load_fast_check_in_hot: true,
            max_compile_tax_bytes: None,
            forbid_raw_split: true,
            hot_function_names: Vec::new(),
        }
    }
}

impl TieredBytecodePolicy {
    /// Builds a [`TieredBytecodePolicy`] directly from [`MetrologyConfig`] and hard-enforcement flag.
    #[must_use]
    pub fn from_metrology(metrology: &MetrologyConfig, enforce_hard: bool) -> Self {
        Self {
            enforce_hard,
            warn_hot_locals: metrology.bytecode_warn_hot_locals,
            require_bench_hot_locals: metrology.bytecode_require_bench_hot_locals,
            hard_max_hot_locals: metrology.bytecode_hard_max_hot_locals,
            forbid_load_fast_check_in_hot: true,
            max_compile_tax_bytes: metrology.max_compile_tax_bytes,
            forbid_raw_split: true,
            hot_function_names: Vec::new(),
        }
    }

    /// Converts a legacy [`BytecodePolicy`] preserving its single `max_hot_locals` cutoff.
    #[must_use]
    pub fn from_legacy(policy: &BytecodePolicy) -> Self {
        Self {
            enforce_hard: policy.enforce_hard,
            warn_hot_locals: policy.max_hot_locals,
            require_bench_hot_locals: policy.max_hot_locals,
            hard_max_hot_locals: policy.max_hot_locals,
            forbid_load_fast_check_in_hot: policy.forbid_load_fast_check_in_hot,
            max_compile_tax_bytes: policy.max_compile_tax_bytes,
            forbid_raw_split: policy.forbid_raw_split,
            hot_function_names: policy.hot_function_names.clone(),
        }
    }
}

/// Policy evaluation verdict separating blocking errors from advisory directives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BytecodeVerdict {
    /// Blocking violations (syntax errors, or policy breaches when `enforce_hard == true`).
    pub hard_violations: Vec<String>,
    /// Non-blocking directives emitted when soft or within warning tiers.
    pub warnings: Vec<String>,
    /// `true` when hot-loop local pressure entered the measured-gain band above parent baseline.
    #[serde(default)]
    pub require_measured_gain: bool,
    /// Structured per-finding diagnostics carrying observed/threshold/parent/config metadata.
    #[serde(default)]
    pub diagnostics: Vec<GateDiagnosticEntry>,
    /// Continuous signed physical margins emitted for soft bytecode/compile-tax budgets.
    #[serde(default)]
    pub soft_margins: Vec<crate::eval::SignedMargin>,
    /// Underlying audit report produced by [`audit_python_sources`].
    pub report: BytecodeAuditReport,
}

impl BytecodeVerdict {
    /// Returns `true` when zero hard violations were recorded.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.hard_violations.is_empty()
    }
}

const BYTECODE_AUDIT_SCRIPT: &str = r#"import ast, dis, json, sys, time, types
t0 = time.perf_counter()
payload = json.loads(sys.stdin.read() or "{}")
py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

def is_unbounded_read_call(node):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr not in ("read", "read_bytes", "read_text"):
        return False
    if node.args:
        return len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and node.args[0].value is None
    return not any(kw.arg in ("size", "n") for kw in node.keywords)

def collect_raw_split_sites(tree, fname):
    sites, seen = [], set()
    def add_site(ln):
        if (fname, ln) not in seen:
            seen.add((fname, ln))
            sites.append(f"{fname}:{ln}: unbounded whole-file .read().split() anti-pattern (causes 4KB page-fault burst in gVisor)")
    def scan_node(node, rv):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                scan_expr(dec, rv)
            lv = set()
            for st in node.body:
                scan_node(st, lv)
            return
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            val = node.value
            if val is not None:
                scan_expr(val, rv)
            is_read = val is not None and is_unbounded_read_call(val)
            for tgt in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(tgt, ast.Name):
                    rv.add(tgt.id) if is_read else rv.discard(tgt.id)
            return
        for ch in ast.iter_child_nodes(node):
            scan_node(ch, rv) if isinstance(ch, ast.stmt) else scan_expr(ch, rv)
    def scan_expr(node, rv):
        if isinstance(node, ast.NamedExpr):
            scan_expr(node.value, rv)
            rv.add(node.target.id) if is_unbounded_read_call(node.value) else rv.discard(node.target.id)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "split":
            r = node.func.value
            if is_unbounded_read_call(r) or (isinstance(r, ast.Name) and r.id in rv):
                add_site(node.lineno)
        for ch in ast.iter_child_nodes(node):
            scan_expr(ch, rv)
    sv = set()
    for st in tree.body:
        scan_node(st, sv)
    return sites

def analyze_function_ast(fn):
    fn_name = fn.name
    st = {"nodes": 1, "nested": False, "rec": False, "inner_spans": []}
    def record_span(node):
        lo = getattr(node, "lineno", None)
        hi = getattr(node, "end_lineno", lo) or lo
        if lo is not None:
            st["inner_spans"].append((lo, hi))
    def walk(node, depth):
        for ch in ast.iter_child_nodes(node):
            st["nodes"] += 1
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            is_loop = isinstance(ch, (ast.For, ast.AsyncFor, ast.While))
            nd = depth + 1 if is_loop else depth
            if is_loop and nd >= 2:
                st["nested"] = True
                record_span(ch)
            elif isinstance(ch, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and depth + len(ch.generators) >= 2:
                st["nested"] = True
                record_span(ch)
            if isinstance(ch, ast.Call):
                c = ch.func
                if (isinstance(c, ast.Name) and c.id == fn_name) or (isinstance(c, ast.Attribute) and c.attr == fn_name and isinstance(c.value, ast.Name) and c.value.id in ("self", "cls")):
                    st["rec"] = True
            walk(ch, nd)
    for s in fn.body:
        st["nodes"] += 1
        if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            walk(s, 1 if isinstance(s, (ast.For, ast.AsyncFor, ast.While)) else 0)
    return st["nodes"], st["nested"], st["rec"], st["inner_spans"]

def collect_code_objects(root):
    by_q, by_nl = {}, {}
    def walk(co):
        by_q[(getattr(co, "co_qualname", co.co_name), co.co_firstlineno)] = co
        by_nl[(co.co_name, co.co_firstlineno)] = co
        for c in co.co_consts:
            if isinstance(c, types.CodeType):
                walk(c)
    walk(root)
    return by_q, by_nl

SINGLE_FAST_OPS = ("LOAD_FAST", "STORE_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR")
DUAL_FAST_OPS = ("LOAD_FAST_LOAD_FAST", "STORE_FAST_LOAD_FAST", "STORE_FAST_STORE_FAST")

def collect_functions(tree, root_code, fname):
    by_q, by_nl = collect_code_objects(root_code)
    out = []
    def walk_stmts(stmts, qp):
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{qp}.{s.name}" if qp else s.name
                lines = [s.lineno] + ([s.decorator_list[0].lineno] if s.decorator_list else [])
                co = next((by_q.get((qn, ln)) or by_nl.get((s.name, ln)) for ln in lines if (qn, ln) in by_q or (s.name, ln) in by_nl), None)
                nodes, nested, rec, inner_spans = analyze_function_ast(s)
                lfc_ln, lfc, inner_lfc, lflf, ins_cnt = set(), 0, 0, 0, 0
                inner_locals, inner_overflow = set(), set()
                if co is not None:
                    var_slot = {nm: idx for idx, nm in enumerate(co.co_varnames)}
                    cur_ln = co.co_firstlineno
                    for ins in dis.get_instructions(co):
                        ins_cnt += 1
                        pos = getattr(ins, "positions", None)
                        if pos is not None and pos.lineno is not None:
                            cur_ln = pos.lineno
                        elif getattr(ins, "starts_line", None) is not None:
                            cur_ln = ins.starts_line
                        in_inner = cur_ln is not None and any(lo <= cur_ln <= hi for lo, hi in inner_spans)
                        if ins.opname == "LOAD_FAST_CHECK":
                            lfc += 1
                            lfc_ln.add(cur_ln if cur_ln is not None else co.co_firstlineno)
                            if in_inner:
                                inner_lfc += 1
                        elif ins.opname == "LOAD_FAST_LOAD_FAST":
                            lflf += 1
                        if in_inner:
                            if ins.opname in SINGLE_FAST_OPS and isinstance(ins.argval, str):
                                inner_locals.add(ins.argval)
                                if var_slot.get(ins.argval, -1) >= 16:
                                    inner_overflow.add(ins.argval)
                            elif ins.opname in DUAL_FAST_OPS and isinstance(ins.argval, tuple):
                                for nm in ins.argval:
                                    if isinstance(nm, str):
                                        inner_locals.add(nm)
                                        if var_slot.get(nm, -1) >= 16:
                                            inner_overflow.add(nm)
                out.append({
                    "file": fname, "name": s.name, "lineno": s.lineno,
                    "co_nlocals": co.co_nlocals if co else 0,
                    "overflowing_locals": list(co.co_varnames[16:]) if co else [],
                    "inner_loop_hot_locals": len(inner_locals),
                    "inner_loop_overflow_locals": sorted(inner_overflow),
                    "inner_loop_load_fast_check_count": inner_lfc,
                    "load_fast_check_count": lfc, "load_fast_check_lines": sorted(lfc_ln),
                    "load_fast_load_fast_count": lflf, "total_instructions": ins_cnt,
                    "ast_nodes": nodes, "is_hot_candidate": nested or rec,
                    "has_nested_loop": nested, "is_recursive": rec,
                })
                walk_stmts(s.body, f"{qn}.<locals>")
            elif isinstance(s, ast.ClassDef):
                walk_stmts(s.body, f"{qp}.{s.name}" if qp else s.name)
            else:
                for ch in ast.iter_child_nodes(s):
                    if isinstance(ch, ast.stmt):
                        walk_stmts([ch], qp)
    walk_stmts(tree.body, "")
    return out

total_bytes = sum(len(src.encode("utf-8")) for src in payload.values())
total_ast_nodes, functions, raw_split_sites, syntax_err = 0, [], [], None
for fname, src in payload.items():
    try:
        tree = ast.parse(src, filename=fname)
        code_obj = compile(tree, fname, "exec")
    except SyntaxError as exc:
        syntax_err = f"{fname}:{exc.lineno or 0}:{exc.offset or 0}: {exc.msg}"
        break
    total_ast_nodes += sum(1 for _ in ast.walk(tree))
    raw_split_sites.extend(collect_raw_split_sites(tree, fname))
    functions.extend(collect_functions(tree, code_obj, fname))

sys.stdout.write(json.dumps({
    "python_version": py_ver, "syntax_error": syntax_err,
    "total_source_bytes": total_bytes, "total_ast_nodes": total_ast_nodes,
    "functions": functions, "raw_split_sites": raw_split_sites,
    "audit_elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    "skipped": False, "skip_reason": None,
}))
"#;

fn skipped_report(
    total_source_bytes: usize,
    started: Instant,
    reason: String,
) -> BytecodeAuditReport {
    BytecodeAuditReport {
        python_version: String::new(),
        syntax_error: None,
        total_source_bytes,
        total_ast_nodes: 0,
        functions: Vec::new(),
        raw_split_sites: Vec::new(),
        audit_elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        skipped: true,
        skip_reason: Some(reason),
    }
}

fn is_python_path(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext == "py")
}

/// Audits Python source files in memory via `python_bin -P -s -B -c ...`, returning
/// per-function bytecode slot counts, `LOAD_FAST_CHECK` occurrences, and raw-split findings.
///
/// Never panics: if `files` contains no `.py` entries or `python_bin` is unavailable or times
/// out, returns a report with `skipped: true` and a descriptive `skip_reason`.
#[must_use]
pub fn audit_python_sources(
    files: &BTreeMap<String, String>,
    python_bin: &str,
    timeout: Duration,
) -> BytecodeAuditReport {
    let started = Instant::now();
    let py_files: BTreeMap<&String, &String> = files
        .iter()
        .filter(|(path, _)| is_python_path(path))
        .collect();
    let total_source_bytes: usize = py_files.values().map(|src| src.len()).sum();

    if py_files.is_empty() {
        return skipped_report(0, started, "no Python source files to audit".to_owned());
    }

    let stdin_bytes = match serde_json::to_vec(&py_files) {
        Ok(bytes) => bytes,
        Err(err) => {
            return skipped_report(
                total_source_bytes,
                started,
                format!("failed to serialize Python sources for audit: {err}"),
            );
        }
    };

    let mut spec = ProcessSpec::new(
        python_bin,
        vec![
            "-P".to_owned(),
            "-s".to_owned(),
            "-B".to_owned(),
            "-c".to_owned(),
            BYTECODE_AUDIT_SCRIPT.to_owned(),
        ],
    );
    spec.stdin_bytes = Some(stdin_bytes);
    spec.timeout = timeout;

    let out = match run_timed_process_blocking(&spec) {
        Ok(out) => out,
        Err(err) => {
            return skipped_report(
                total_source_bytes,
                started,
                format!("failed to spawn `{python_bin}`: {err}"),
            );
        }
    };

    if out.timed_out {
        return skipped_report(
            total_source_bytes,
            started,
            format!("bytecode audit timed out after {} ms", timeout.as_millis()),
        );
    }

    if !out.succeeded() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return skipped_report(
            total_source_bytes,
            started,
            format!(
                "bytecode audit exited with code {:?}: {}",
                out.exit_code,
                stderr.trim()
            ),
        );
    }

    match serde_json::from_slice::<BytecodeAuditReport>(&out.stdout) {
        Ok(mut report) => {
            report.audit_elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            report
        }
        Err(err) => skipped_report(
            total_source_bytes,
            started,
            format!("failed to parse bytecode audit JSON: {err}"),
        ),
    }
}

/// Evaluates a [`BytecodeAuditReport`] against a legacy [`BytecodePolicy`], separating blocking
/// `hard_violations` from advisory `warnings` with actionable 16-slot split directives.
#[must_use]
pub fn evaluate_bytecode_policy(
    report: &BytecodeAuditReport,
    policy: &BytecodePolicy,
) -> BytecodeVerdict {
    evaluate_bytecode_policy_with_parent(report, None, &TieredBytecodePolicy::from_legacy(policy))
}

/// Evaluates a [`BytecodeAuditReport`] using parent-relative and tiered severity gating.
///
/// For every hot function:
/// - If `cand_hot_locals <= max(warn_hot_locals, parent_hot_locals)` -> PASS (zero warnings or rejects).
/// - If exceeding parent baseline and within `(warn..=require_bench]` -> `Warning`.
/// - If exceeding parent baseline and within `(require_bench..=hard_max]` -> `Warning` +
///   `require_measured_gain = true`.
/// - If exceeding parent baseline and `> hard_max` -> `HardReject` when `enforce_hard == true`,
///   else `Warning` + `require_measured_gain = true`.
#[must_use]
pub fn evaluate_bytecode_policy_with_parent(
    report: &BytecodeAuditReport,
    parent_report: Option<&BytecodeAuditReport>,
    policy: &TieredBytecodePolicy,
) -> BytecodeVerdict {
    let mut hard_violations = Vec::new();
    let mut warnings = Vec::new();
    let mut diagnostics = Vec::new();
    let mut soft_margins = Vec::new();
    let mut require_measured_gain = false;

    if let Some(err) = &report.syntax_error {
        let msg = format!("syntax error: {err}");
        hard_violations.push(msg.clone());
        diagnostics.push(GateDiagnosticEntry {
            gate: "bytecode".to_owned(),
            severity: GateSeverity::HardReject,
            metric: "syntax_error".to_owned(),
            observed: err.clone(),
            threshold: "valid Python AST".to_owned(),
            parent_baseline: None,
            remediation_hint: "fix the Python syntax error before evaluation".to_owned(),
            config_key: "metrology.enforce_bytecode_quotas".to_owned(),
            required_delta_to_pass: None,
        });
    }

    if report.skipped {
        return BytecodeVerdict {
            hard_violations,
            warnings,
            require_measured_gain,
            diagnostics,
            soft_margins,
            report: report.clone(),
        };
    }

    let parent_valid = parent_report.filter(|p| !p.skipped && p.syntax_error.is_none());

    if let Some(max_bytes) = policy.max_compile_tax_bytes {
        soft_margins.push(crate::eval::margin_compile_tax(
            report.total_source_bytes as f64,
            max_bytes as f64,
            "bytes_ratio",
        ));
    }
    if let Some(max_bytes) = policy.max_compile_tax_bytes
        && report.total_source_bytes > max_bytes
    {
        let parent_bytes = parent_valid.map(|p| p.total_source_bytes);
        let msg = format!(
            "compile tax: total Python source size {} bytes exceeds max_compile_tax_bytes {}",
            report.total_source_bytes, max_bytes
        );
        let is_hard =
            policy.enforce_hard && parent_bytes.is_none_or(|pb| report.total_source_bytes > pb);
        let severity = if is_hard {
            hard_violations.push(msg);
            GateSeverity::HardReject
        } else {
            warnings.push(msg);
            GateSeverity::Warning
        };
        diagnostics.push(GateDiagnosticEntry {
            gate: "bytecode".to_owned(),
            severity,
            metric: "total_source_bytes".to_owned(),
            observed: report.total_source_bytes.to_string(),
            threshold: format!("<= {max_bytes}"),
            parent_baseline: parent_bytes.map(|b| b.to_string()),
            remediation_hint: format!(
                "trim cold code or raise metrology.max_compile_tax_bytes above {}",
                report.total_source_bytes
            ),
            config_key: "metrology.max_compile_tax_bytes".to_owned(),
            required_delta_to_pass: Some(
                report.total_source_bytes.saturating_sub(max_bytes) as f64,
            ),
        });
    }

    if policy.forbid_raw_split {
        let parent_raw_count = parent_valid.map_or(0, |p| p.raw_split_sites.len());
        let inherited_only =
            parent_valid.is_some() && report.raw_split_sites.len() <= parent_raw_count;
        for site in &report.raw_split_sites {
            let is_hard = policy.enforce_hard && !inherited_only;
            let severity = if is_hard {
                hard_violations.push(site.clone());
                GateSeverity::HardReject
            } else {
                warnings.push(site.clone());
                GateSeverity::Warning
            };
            diagnostics.push(GateDiagnosticEntry {
                gate: "bytecode".to_owned(),
                severity,
                metric: "raw_split_sites".to_owned(),
                observed: site.clone(),
                threshold: "0 unbounded .read().split() sites".to_owned(),
                parent_baseline: parent_valid.map(|p| p.raw_split_sites.len().to_string()),
                remediation_hint:
                    "stream input in 64KiB chunks instead of whole-file .read().split()".to_owned(),
                config_key: "metrology.enforce_bytecode_quotas".to_owned(),
                required_delta_to_pass: Some(report.raw_split_sites.len() as f64),
            });
        }
    }

    let parent_max_hot = parent_valid.and_then(|p| p.max_hot_locals(&policy.hot_function_names));
    let mut hot_local_margins: BTreeMap<String, crate::eval::SignedMargin> = BTreeMap::new();

    for func in &report.functions {
        let is_hot = func.is_hot_candidate
            || policy
                .hot_function_names
                .iter()
                .any(|name| name == &func.name);
        if !is_hot {
            continue;
        }

        let parent_fn = parent_valid.and_then(|p| p.find_function(&func.file, &func.name));
        let parent_hot_locals = parent_fn
            .map(FunctionBytecodeStats::effective_hot_locals)
            .or(parent_max_hot);
        let cand_hot_locals = func.effective_hot_locals();
        let effective_pass_cap = policy.warn_hot_locals.max(parent_hot_locals.unwrap_or(0));
        let candidate_margin = crate::eval::margin_hot_local_slots_for(
            &func.name,
            cand_hot_locals,
            effective_pass_cap.max(policy.warn_hot_locals),
        );
        // Keep the tightest/worst observed headroom per function name to eliminate duplicate spam.
        match hot_local_margins.get(&func.name) {
            Some(existing) if existing.signed_margin() <= candidate_margin.signed_margin() => {}
            _ => {
                hot_local_margins.insert(func.name.clone(), candidate_margin);
            }
        }

        if cand_hot_locals > effective_pass_cap {
            let overflow_slice = func.active_overflow_locals();
            let overflow = if overflow_slice.is_empty() {
                "none".to_owned()
            } else {
                overflow_slice.join(", ")
            };
            let metric_name = if func.has_nested_loop {
                "inner_loop_hot_locals"
            } else {
                "co_nlocals"
            };
            let slot_desc = if func.has_nested_loop && cand_hot_locals != func.co_nlocals {
                format!(
                    "{cand_hot_locals} inner-loop local slots ({} total co_nlocals)",
                    func.co_nlocals
                )
            } else {
                format!(
                    "{cand_hot_locals} local slots (co_nlocals={})",
                    func.co_nlocals
                )
            };
            let parent_note =
                parent_hot_locals.map_or_else(String::new, |p| format!(", parent_hot_locals={p}"));

            if cand_hot_locals > policy.hard_max_hot_locals {
                let msg = format!(
                    "{}:{}: hot function `{}` uses {slot_desc} (hard_max={}{}, overflowing 16-slot LOAD_FAST_LOAD_FAST window with [{}]); split cold setup/IO into a helper so the hot loop stays <= {} locals",
                    func.file,
                    func.lineno,
                    func.name,
                    policy.hard_max_hot_locals,
                    parent_note,
                    overflow,
                    policy.warn_hot_locals
                );
                let severity = if policy.enforce_hard {
                    hard_violations.push(msg);
                    GateSeverity::HardReject
                } else {
                    require_measured_gain = true;
                    warnings.push(msg);
                    GateSeverity::Warning
                };
                diagnostics.push(GateDiagnosticEntry {
                    gate: "bytecode".to_owned(),
                    severity,
                    metric: metric_name.to_owned(),
                    observed: cand_hot_locals.to_string(),
                    threshold: format!("<= {} (hard_max)", policy.hard_max_hot_locals),
                    parent_baseline: parent_hot_locals.map(|n| n.to_string()),
                    remediation_hint: format!(
                        "split cold setup/IO out of `{}` (overflowing: [{overflow}]) or tune metrology.bytecode_hard_max_hot_locals / metrology.enforce_bytecode_quotas",
                        func.name
                    ),
                    config_key: "metrology.enforce_bytecode_quotas".to_owned(),
                    required_delta_to_pass: Some(
                        cand_hot_locals.saturating_sub(policy.hard_max_hot_locals) as f64,
                    ),
                });
            } else if cand_hot_locals > policy.require_bench_hot_locals {
                require_measured_gain = true;
                let msg = format!(
                    "{}:{}: hot function `{}` uses {slot_desc} (require_bench_band={}..={}{}, overflowing 16-slot LOAD_FAST_LOAD_FAST window with [{}]); requires measured runtime gain or split into <= {} locals",
                    func.file,
                    func.lineno,
                    func.name,
                    policy.require_bench_hot_locals + 1,
                    policy.hard_max_hot_locals,
                    parent_note,
                    overflow,
                    policy.warn_hot_locals
                );
                warnings.push(msg);
                diagnostics.push(GateDiagnosticEntry {
                    gate: "bytecode".to_owned(),
                    severity: GateSeverity::Warning,
                    metric: metric_name.to_owned(),
                    observed: cand_hot_locals.to_string(),
                    threshold: format!(
                        "<= {} (require_measured_gain band <= {})",
                        policy.require_bench_hot_locals, policy.hard_max_hot_locals
                    ),
                    parent_baseline: parent_hot_locals.map(|n| n.to_string()),
                    remediation_hint: format!(
                        "verify measured speedup for `{}` or split overflowing locals [{overflow}] into a cold helper",
                        func.name
                    ),
                    config_key: "metrology.bytecode_require_bench_hot_locals".to_owned(),
                    required_delta_to_pass: Some(
                        cand_hot_locals.saturating_sub(policy.require_bench_hot_locals) as f64,
                    ),
                });
            } else {
                let msg = format!(
                    "{}:{}: hot function `{}` uses {slot_desc} (warn={}{}, overflowing 16-slot LOAD_FAST_LOAD_FAST window with [{}]); split cold setup/IO into a helper so the hot loop stays <= {} locals",
                    func.file,
                    func.lineno,
                    func.name,
                    policy.warn_hot_locals,
                    parent_note,
                    overflow,
                    policy.warn_hot_locals
                );
                warnings.push(msg);
                diagnostics.push(GateDiagnosticEntry {
                    gate: "bytecode".to_owned(),
                    severity: GateSeverity::Warning,
                    metric: metric_name.to_owned(),
                    observed: cand_hot_locals.to_string(),
                    threshold: format!("<= {} (warn)", policy.warn_hot_locals),
                    parent_baseline: parent_hot_locals.map(|n| n.to_string()),
                    remediation_hint: format!(
                        "consider isolating cold locals [{overflow}] outside `{}` for CPython 3.13 LOAD_FAST_LOAD_FAST fusion",
                        func.name
                    ),
                    config_key: "metrology.bytecode_warn_hot_locals".to_owned(),
                    required_delta_to_pass: Some(
                        cand_hot_locals.saturating_sub(effective_pass_cap) as f64,
                    ),
                });
            }
        }

        let parent_lfc = parent_fn.map_or(0, |pf| pf.load_fast_check_count);
        if policy.forbid_load_fast_check_in_hot
            && func.load_fast_check_count > 0
            && (parent_valid.is_none() || func.load_fast_check_count > parent_lfc)
        {
            let lines = func
                .load_fast_check_lines
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let msg = format!(
                "{}:{}: hot function `{}` emits {} LOAD_FAST_CHECK guard(s) at line(s) [{}]; initialize conditionally-assigned locals before the loop or isolate setup into a 16-slot helper",
                func.file, func.lineno, func.name, func.load_fast_check_count, lines
            );
            let severity = if policy.enforce_hard {
                hard_violations.push(msg);
                GateSeverity::HardReject
            } else {
                warnings.push(msg);
                GateSeverity::Warning
            };
            diagnostics.push(GateDiagnosticEntry {
                gate: "bytecode".to_owned(),
                severity,
                metric: "load_fast_check_count".to_owned(),
                observed: func.load_fast_check_count.to_string(),
                threshold: "0".to_owned(),
                parent_baseline: parent_valid.map(|_| parent_lfc.to_string()),
                remediation_hint: format!(
                    "initialize conditionally-assigned locals before the hot loop in `{}` (lines [{lines}])",
                    func.name
                ),
                config_key: "metrology.enforce_bytecode_quotas".to_owned(),
                required_delta_to_pass: Some(func.load_fast_check_count as f64),
            });
        }
    }

    const MAX_HOT_LOCAL_MARGINS: usize = 8;
    let mut ranked_hot_margins: Vec<crate::eval::SignedMargin> =
        hot_local_margins.into_values().collect();
    ranked_hot_margins.sort_by(|a, b| {
        a.signed_margin()
            .total_cmp(&b.signed_margin())
            .then_with(|| a.name.cmp(&b.name))
    });
    if ranked_hot_margins.len() > MAX_HOT_LOCAL_MARGINS {
        let overflow = ranked_hot_margins.split_off(MAX_HOT_LOCAL_MARGINS);
        if let Some(worst_other) = overflow.into_iter().next() {
            ranked_hot_margins.push(crate::eval::SignedMargin::new(
                "hot_local_slots:other_max",
                worst_other.observed,
                worst_other.budget,
                worst_other.weight,
                worst_other.direction,
                worst_other.unit,
            ));
        }
    }
    soft_margins.extend(ranked_hot_margins);

    BytecodeVerdict {
        hard_violations,
        warnings,
        require_measured_gain,
        diagnostics,
        soft_margins,
        report: report.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn python_bin() -> &'static str {
        "python3"
    }

    fn audit_single(src: &str) -> BytecodeAuditReport {
        let files = BTreeMap::from([("solution.py".to_owned(), src.to_owned())]);
        audit_python_sources(&files, python_bin(), Duration::from_secs(5))
    }

    fn py_minor() -> Option<(u32, u32)> {
        let report = audit_single("def probe(): return 1\n");
        let p: Vec<u32> = report
            .python_version
            .split('.')
            .filter_map(|s| s.parse().ok())
            .collect();
        (p.len() >= 2).then(|| (p[0], p[1]))
    }

    #[test]
    fn skips_cleanly_when_no_python_files_or_missing_binary() {
        let empty = BTreeMap::from([("notes.txt".to_owned(), "hello".to_owned())]);
        let r_empty = audit_python_sources(&empty, python_bin(), Duration::from_secs(5));
        assert!(r_empty.skipped && r_empty.skip_reason.is_some());

        let py = BTreeMap::from([("a.py".to_owned(), "def f(): return 1\n".to_owned())]);
        let r_missing = audit_python_sources(
            &py,
            "definitely-nonexistent-python-xyz",
            Duration::from_secs(5),
        );
        assert!(r_missing.skipped && r_missing.skip_reason.is_some());
    }

    #[test]
    fn catches_overflowing_locals_and_load_fast_check_in_hot_function() {
        let src = r#"
def bloated_hot(items, flag):
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9 = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
    a10, a11, a12, a13, a14, a15, a16, a17, a18 = 10, 11, 12, 13, 14, 15, 16, 17, 18
    if flag:
        maybe_init = 7
    total = 0
    for row in items:
        for val in row:
            total += val + maybe_init + a0 + a16 + a17 + a18 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15
    return total
"#;
        let report = audit_single(src);
        assert!(!report.skipped && report.syntax_error.is_none());
        let func = report
            .functions
            .iter()
            .find(|f| f.name == "bloated_hot")
            .expect("stats");
        assert!(func.has_nested_loop && func.is_hot_candidate);
        assert!(func.co_nlocals > 16, "got {}", func.co_nlocals);
        assert!(
            func.overflowing_locals.len() >= 6,
            "got {:?}",
            func.overflowing_locals
        );
        if py_minor().is_some_and(|v| v >= (3, 12)) {
            assert!(func.load_fast_check_count > 0);
        }

        let hard_v = evaluate_bytecode_policy(
            &report,
            &BytecodePolicy {
                enforce_hard: true,
                ..BytecodePolicy::default()
            },
        );
        assert!(!hard_v.passed());
        assert!(
            hard_v
                .hard_violations
                .iter()
                .any(|v| v.contains("bloated_hot") && v.contains("local slots"))
        );

        let soft_v = evaluate_bytecode_policy(&report, &BytecodePolicy::default());
        assert!(soft_v.passed() && !soft_v.warnings.is_empty());
        assert!(
            soft_v
                .warnings
                .iter()
                .any(|w| w.contains("LOAD_FAST_LOAD_FAST") && w.contains("<= 16 locals"))
        );
    }

    #[test]
    fn lean_helper_passes_with_load_fast_load_fast() {
        let src = "def lean_kernel(a, b, c, d, rows):\n    acc = 0\n    for row in rows:\n        for v in row:\n            x = a + b\n            y = c + d\n            acc += x + y + v\n    return acc\n";
        let report = audit_single(src);
        assert!(!report.skipped && report.syntax_error.is_none());
        let func = report
            .functions
            .iter()
            .find(|f| f.name == "lean_kernel")
            .expect("stats");
        assert!(
            func.co_nlocals <= 16
                && func.overflowing_locals.is_empty()
                && func.load_fast_check_count == 0
        );
        if py_minor().is_some_and(|v| v >= (3, 13)) {
            assert!(func.load_fast_load_fast_count > 0);
        }
        let verdict = evaluate_bytecode_policy(
            &report,
            &BytecodePolicy {
                enforce_hard: true,
                ..BytecodePolicy::default()
            },
        );
        assert!(
            verdict.passed(),
            "violations: {:?}",
            verdict.hard_violations
        );
        assert!(verdict.warnings.is_empty());
    }

    #[test]
    fn detects_unbounded_raw_read_split() {
        let src = "def parse_input(p):\n    raw = open(p, 'rb').read()\n    nums = raw.split()\n    return len(nums)\n";
        let report = audit_single(src);
        assert!(!report.skipped);
        assert!(
            report
                .raw_split_sites
                .iter()
                .any(|s| s.contains("solution.py:3:") && s.contains("gVisor"))
        );
        let verdict = evaluate_bytecode_policy(
            &report,
            &BytecodePolicy {
                enforce_hard: true,
                ..BytecodePolicy::default()
            },
        );
        assert!(!verdict.passed() && !verdict.hard_violations.is_empty());
    }

    #[test]
    fn syntax_error_always_lands_in_hard_violations() {
        let report = audit_single("def broken(:\n    return 1\n");
        assert!(!report.skipped && report.syntax_error.is_some());
        let verdict = evaluate_bytecode_policy(&report, &BytecodePolicy::default());
        assert!(!verdict.passed());
        assert!(
            verdict
                .hard_violations
                .iter()
                .any(|v| v.contains("syntax error"))
        );
    }

    #[test]
    fn hot_local_slot_margins_deduplicate_label_and_cap() {
        let mk_fn =
            |file: &str, name: &str, lineno: usize, overflow: usize| FunctionBytecodeStats {
                file: file.to_owned(),
                name: name.to_owned(),
                lineno,
                co_nlocals: 16 + overflow,
                overflowing_locals: (0..overflow).map(|i| format!("v{i}")).collect(),
                inner_loop_hot_locals: 16,
                inner_loop_overflow_locals: (0..overflow).map(|i| format!("v{i}")).collect(),
                inner_loop_load_fast_check_count: 0,
                load_fast_check_count: 0,
                load_fast_check_lines: Vec::new(),
                load_fast_load_fast_count: 0,
                total_instructions: 10,
                ast_nodes: 10,
                is_hot_candidate: true,
                has_nested_loop: true,
                is_recursive: false,
            };
        let mut funcs = Vec::new();
        for idx in 0..11 {
            let name = if idx == 0 {
                "dup_hot".to_owned()
            } else {
                format!("hot_{idx}")
            };
            funcs.push(mk_fn("solution.py", &name, idx + 1, idx));
        }
        // Add a worse duplicate of `dup_hot` to verify deduplication keeps tightest headroom.
        funcs.push(mk_fn("other.py", "dup_hot", 99, 12));
        let report = BytecodeAuditReport {
            python_version: "3.13.0".to_owned(),
            syntax_error: None,
            total_source_bytes: 100,
            total_ast_nodes: 100,
            functions: funcs,
            raw_split_sites: Vec::new(),
            audit_elapsed_ms: 1.0,
            skipped: false,
            skip_reason: None,
        };
        let verdict = evaluate_bytecode_policy(&report, &BytecodePolicy::default());
        // 11 unique names capped at top 8 + 1 `hot_local_slots:other_max` aggregate = 9.
        assert_eq!(verdict.soft_margins.len(), 9, "{:?}", verdict.soft_margins);
        let dup_hits: Vec<_> = verdict
            .soft_margins
            .iter()
            .filter(|m| m.name == "hot_local_slots:dup_hot")
            .collect();
        assert_eq!(dup_hits.len(), 1);
        assert!(dup_hits[0].signed_margin() < 0.0);
        assert!(
            verdict
                .soft_margins
                .iter()
                .any(|m| m.name == "hot_local_slots:other_max")
        );
    }
}
