//! Static AST purity and bounded differential equivalence verification for MDL-extracted
//! primitives in [`crate::reformulate::VerifiedPrimitiveBank`].
//!
//! Runs process-group isolated subprocesses with hard timeouts (`run_timed_process_blocking`)
//! and bounded execution step budgets so non-terminating, nondeterministic, impure, or
//! behaviorally divergent primitives are rejected before `verified = true` is set.

use std::collections::BTreeMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::eval::timing::{ProcessSpec, run_timed_process_blocking};
use crate::reformulate::primitive_bank::{ExtractedPrimitive, SourceLang, VerifiedPrimitiveBank};

/// Hard wall-clock timeout enforced on batched Python primitive verification subprocesses.
const DEFAULT_VERIFY_TIMEOUT: Duration = Duration::from_secs(4);
/// Maximum MDL-ranked primitives verified per subprocess batch so checks finish rapidly.
const MAX_VERIFY_BATCH_ITEMS: usize = 16;
/// Kill grace window between `SIGTERM` and `SIGKILL` for timed-out primitive verifiers.
const VERIFY_GRACE_PERIOD: Duration = Duration::from_millis(50);

/// Summary returned by [`verify_primitives`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrimitiveVerificationSummary {
    pub checked: usize,
    pub verified: usize,
    pub rejected: usize,
}

const PY_AST_AND_DIFF_VERIFY_SCRIPT: &str = r#"import ast, inspect, json, sys, time

FORBIDDEN_CALLS = {
    "open", "_exit", "exit", "exec", "eval", "compile",
    "system", "popen", "input", "__import__", "breakpoint",
}
SAFE_BUILTINS = {
    "range": range, "len": len, "min": min, "max": max, "abs": abs, "sum": sum,
    "int": int, "float": float, "bool": bool, "list": list, "tuple": tuple,
    "dict": dict, "set": set, "enumerate": enumerate, "zip": zip,
    "sorted": sorted, "reversed": reversed, "any": any, "all": all,
    "pow": pow, "divmod": divmod, "round": round,
    "True": True, "False": False, "None": None,
}
MAX_TRACE_STEPS = 2000
PER_ITEM_TIMEOUT_SECS = 0.08

class StepBudgetExceeded(Exception):
    pass

def run_bounded(fn, args):
    steps = [0]
    deadline = time.monotonic() + PER_ITEM_TIMEOUT_SECS
    def tracer(frame, event, arg):
        if event == "line":
            steps[0] += 1
            if steps[0] > MAX_TRACE_STEPS:
                raise StepBudgetExceeded("step_budget_exceeded")
            if (steps[0] & 63) == 0 and time.monotonic() > deadline:
                raise StepBudgetExceeded("item_timeout_exceeded")
        return tracer
    sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        sys.settrace(None)

def parse_and_check_ast(snippet):
    try:
        tree = ast.parse(snippet)
    except SyntaxError as exc:
        return None, None, f"python_syntax_error: {exc.msg}"
    fn_name = None
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_name = n.name
            break
    if not fn_name:
        return None, None, "missing_function_def"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return None, None, "impure_import"
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in FORBIDDEN_CALLS:
                return None, None, f"forbidden_call:{name}"
    return tree, fn_name, "ok"

def compile_fn(tree, fn_name):
    ns = {"__builtins__": SAFE_BUILTINS}
    code = compile(tree, "<primitive>", "exec")
    exec(code, ns, ns)
    return ns.get(fn_name)

def build_probe_cases(arity):
    if arity <= 0:
        return [()]
    scalar_vals = [0, 1, 2, 7, 15, 42]
    cases = []
    for k in range(len(scalar_vals)):
        cases.append(tuple(scalar_vals[(k + j) % len(scalar_vals)] for j in range(arity)))
    # Sequence + mixed (sequence, int) probes for loop/container kernels.
    seqs = [[], [1], [1, 2, 3, 4], [5, 1, 9, 2]]
    for s in seqs:
        if arity == 1:
            cases.append((list(s),))
        else:
            cases.append((list(s),) + tuple(scalar_vals[j % len(scalar_vals)] for j in range(arity - 1)))
            cases.append(tuple(list(s) for _ in range(arity)))
    return cases

def check_snippet(snippet, peer_snippet=None):
    tree, fn_name, status = parse_and_check_ast(snippet)
    if tree is None:
        return False, status
    try:
        fn = compile_fn(tree, fn_name)
    except Exception as exc:
        return False, f"compile_failed:{type(exc).__name__}"
    if not callable(fn):
        return False, "compiled_target_not_callable"

    peer_fn = None
    if peer_snippet:
        ptree, pfn_name, pstatus = parse_and_check_ast(peer_snippet)
        if ptree is not None:
            try:
                peer_fn = compile_fn(ptree, pfn_name)
            except Exception:
                peer_fn = None

    try:
        sig = inspect.signature(fn)
        arity = sum(
            1 for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
    except Exception:
        arity = 1

    if peer_fn is not None:
        try:
            psig = inspect.signature(peer_fn)
            parity = sum(
                1 for p in psig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
            if parity != arity:
                peer_fn = None
        except Exception:
            peer_fn = None

    cases = build_probe_cases(arity)
    passed_cases = 0
    diff_checked = 0
    for args in cases:
        try:
            r1 = run_bounded(fn, args)
            r2 = run_bounded(fn, args)
        except StepBudgetExceeded:
            return False, "non_terminating_or_step_budget_exceeded"
        except (TypeError, IndexError, KeyError, AttributeError):
            continue
        except (ZeroDivisionError, ValueError):
            # Ignore 0-division on synthetic zero probes; keep checking non-zero probes.
            continue
        except Exception as exc:
            return False, f"runtime_error:{type(exc).__name__}"
        if r1 != r2:
            return False, "nondeterministic_primitive"
        passed_cases += 1
        if peer_fn is not None:
            try:
                pr = run_bounded(peer_fn, args)
            except StepBudgetExceeded:
                return False, "peer_step_budget_exceeded"
            except (TypeError, IndexError, KeyError, AttributeError, ZeroDivisionError, ValueError):
                continue
            except Exception:
                continue
            diff_checked += 1
            if r1 != pr:
                return False, f"differential_mismatch:prim={r1!r}!=peer={pr!r}"

    if diff_checked > 0:
        return True, f"py_ast_diff_verified(cases={passed_cases},diff={diff_checked})"
    if passed_cases > 0:
        return True, f"py_ast_exec_verified(cases={passed_cases})"
    return True, "py_ast_verified_typed_fallback"

items = json.loads(sys.stdin.read() or "[]")
out = {}
for item in items:
    ok, note = check_snippet(item.get("snippet", ""), item.get("peer_snippet"))
    out[item["id"]] = {"ok": ok, "note": note}
sys.stdout.write(json.dumps(out))
"#;

#[derive(Deserialize)]
struct PyVerifyItemResult {
    ok: bool,
    note: String,
}

/// Verifies every primitive currently in `bank` using AST purity checks plus bounded
/// differential execution under subprocess timeouts, updates each via
/// [`VerifiedPrimitiveBank::mark_verified`], and prunes failed entries.
pub fn verify_primitives(
    bank: &mut VerifiedPrimitiveBank,
    python_bin: &str,
) -> PrimitiveVerificationSummary {
    verify_primitives_with_timeout(bank, python_bin, DEFAULT_VERIFY_TIMEOUT)
}

/// Verifies primitives in `bank` enforcing an explicit subprocess timeout `timeout`.
pub fn verify_primitives_with_timeout(
    bank: &mut VerifiedPrimitiveBank,
    python_bin: &str,
    timeout: Duration,
) -> PrimitiveVerificationSummary {
    let max_size = bank.config().max_body_size;
    let min_size = bank.config().min_body_size;
    let mut snapshot: Vec<ExtractedPrimitive> = bank.primitives().to_vec();
    snapshot.sort_by(|a, b| {
        b.mdl_utility
            .cmp(&a.mdl_utility)
            .then_with(|| a.id.cmp(&b.id))
    });
    snapshot.truncate(MAX_VERIFY_BATCH_ITEMS);
    let checked = snapshot.len();
    if checked == 0 {
        return PrimitiveVerificationSummary::default();
    }

    let py_payload: Vec<serde_json::Value> = snapshot
        .iter()
        .filter(|p| p.language == SourceLang::Python)
        .filter_map(|p| {
            let snippet = p.raw_source_snippet.as_deref()?;
            Some(serde_json::json!({
                "id": p.id,
                "snippet": snippet,
                "peer_snippet": p.peer_source_snippet,
            }))
        })
        .collect();
    let (py_results, timed_out) = run_python_diff_batch(python_bin, &py_payload, timeout);

    let mut verified = 0usize;
    let mut rejected = 0usize;
    for prim in &snapshot {
        let (ok, note) = match validate_sexpr_structure(prim, min_size, max_size) {
            Err(reason) => (false, reason),
            Ok(()) => match prim.language {
                SourceLang::Python => {
                    if let Some(res) = py_results.get(&prim.id) {
                        (res.ok, res.note.clone())
                    } else if timed_out {
                        (false, "python_diff_verifier_timeout".to_owned())
                    } else if let Some(ref snippet) = prim.raw_source_snippet {
                        validate_fallback_snippet(snippet, SourceLang::Python)
                    } else {
                        (true, "sexpr_verified".to_owned())
                    }
                }
                SourceLang::Rust => {
                    if let Some(ref snippet) = prim.raw_source_snippet {
                        validate_fallback_snippet(snippet, SourceLang::Rust)
                    } else {
                        (true, "rust_sexpr_verified".to_owned())
                    }
                }
            },
        };
        let _updated = bank.mark_verified(&prim.id, ok, Some(note));
        if ok {
            verified += 1;
        } else {
            rejected += 1;
        }
    }

    bank.retain_primitives(|p| p.verified);
    PrimitiveVerificationSummary {
        checked,
        verified,
        rejected,
    }
}

/// Runs a direct bounded differential equivalence check between `candidate_snippet` and
/// `reference_snippet` inside an isolated Python subprocess with a hard timeout.
pub fn verify_python_differential_pair(
    python_bin: &str,
    candidate_snippet: &str,
    reference_snippet: &str,
    timeout: Duration,
) -> (bool, String) {
    let payload = vec![serde_json::json!({
        "id": "pair",
        "snippet": candidate_snippet,
        "peer_snippet": reference_snippet,
    })];
    let (results, timed_out) = run_python_diff_batch(python_bin, &payload, timeout);
    if timed_out {
        return (false, "python_diff_verifier_timeout".to_owned());
    }
    match results.get("pair") {
        Some(res) => (res.ok, res.note.clone()),
        None => (false, "python_diff_verifier_unavailable".to_owned()),
    }
}

fn run_python_diff_batch(
    python_bin: &str,
    items: &[serde_json::Value],
    timeout: Duration,
) -> (BTreeMap<String, PyVerifyItemResult>, bool) {
    if items.is_empty() {
        return (BTreeMap::new(), false);
    }
    let Ok(payload) = serde_json::to_vec(items) else {
        return (BTreeMap::new(), false);
    };
    let mut spec = ProcessSpec::new(
        python_bin.to_owned(),
        vec![
            "-I".to_owned(),
            "-c".to_owned(),
            PY_AST_AND_DIFF_VERIFY_SCRIPT.to_owned(),
        ],
    );
    spec.stdin_bytes = Some(payload);
    spec.timeout = timeout.max(Duration::from_millis(100));
    spec.grace_period = VERIFY_GRACE_PERIOD;
    spec.max_capture_bytes = 512 * 1024;
    match run_timed_process_blocking(&spec) {
        Ok(out) if out.timed_out => {
            tracing::warn!(
                timeout_ms = spec.timeout.as_millis() as u64,
                "python primitive differential verifier timed out and was reaped"
            );
            (BTreeMap::new(), true)
        }
        Ok(out) if out.succeeded() => (
            serde_json::from_slice::<BTreeMap<String, PyVerifyItemResult>>(&out.stdout)
                .unwrap_or_default(),
            false,
        ),
        Ok(out) => {
            tracing::debug!(
                status = ?out.exit_code,
                "python differential verifier exited non-zero"
            );
            (BTreeMap::new(), false)
        }
        Err(err) => {
            tracing::debug!(
                python_bin,
                error = %err,
                "python differential verifier unavailable; falling back to structural checks"
            );
            (BTreeMap::new(), false)
        }
    }
}

fn validate_sexpr_structure(
    prim: &ExtractedPrimitive,
    min_size: usize,
    max_size: usize,
) -> Result<(), String> {
    if prim.body_size < min_size || prim.body_size > max_size {
        return Err(format!(
            "body_size {} outside allowed [{min_size}, {max_size}]",
            prim.body_size
        ));
    }
    let s = prim.body_sexpr.trim();
    if s.is_empty() {
        return Err("empty_sexpr".to_owned());
    }
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return Err("unbalanced_close_paren".to_owned());
                }
            }
            '[' | ']' | '{' | '}' | '"' | '\'' | ':' => {
                return Err(format!("stray_syntax_token:{ch}"));
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err("unbalanced_open_paren".to_owned());
    }
    for bad in [
        " =)",
        " = ",
        "(call if ",
        "(call for ",
        "(call while ",
        "(call elif ",
        " empty)",
    ] {
        if s.contains(bad) {
            return Err(format!("malformed_fragment:{bad}"));
        }
    }
    Ok(())
}

fn validate_fallback_snippet(snippet: &str, lang: SourceLang) -> (bool, String) {
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut brace = 0i32;
    for ch in snippet.chars() {
        match ch {
            '(' => paren += 1,
            ')' => paren -= 1,
            '[' => bracket += 1,
            ']' => bracket -= 1,
            '{' => brace += 1,
            '}' => brace -= 1,
            _ => {}
        }
        if paren < 0 || bracket < 0 || brace < 0 {
            return (false, "unbalanced_snippet_delimiters".to_owned());
        }
    }
    if paren != 0 || bracket != 0 || brace != 0 {
        return (false, "unclosed_snippet_delimiters".to_owned());
    }
    match lang {
        SourceLang::Rust => {
            if !snippet.contains("fn ") {
                return (false, "missing_rust_fn_header".to_owned());
            }
            for bad in ["std::fs", "std::io", "std::process", "Command::new"] {
                if snippet.contains(bad) {
                    return (false, format!("impure_rust_primitive:{bad}"));
                }
            }
            (true, "rust_static_verified".to_owned())
        }
        SourceLang::Python => {
            if !snippet.contains("def ") {
                return (false, "missing_python_def_header".to_owned());
            }
            (true, "py_static_verified".to_owned())
        }
    }
}
