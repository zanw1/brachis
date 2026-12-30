//! Static AST and structural verification for MDL-extracted primitives in
//! [`crate::reformulate::VerifiedPrimitiveBank`].
//!
//! Ensures persisted primitives are syntactically valid, pure, bounded-size helper kernels
//! rather than broken tokenizer fragments, and calls [`VerifiedPrimitiveBank::mark_verified`]
//! before pruning failed items.

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

use crate::reformulate::primitive_bank::{ExtractedPrimitive, SourceLang, VerifiedPrimitiveBank};

/// Summary returned by [`verify_primitives`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrimitiveVerificationSummary {
    pub checked: usize,
    pub verified: usize,
    pub rejected: usize,
}

const PY_AST_VERIFY_SCRIPT: &str = r#"import ast, json, sys
FORBIDDEN_CALLS = {"open", "_exit", "exit", "exec", "eval", "compile", "system", "popen", "input"}
def check_snippet(snippet):
    try:
        tree = ast.parse(snippet)
    except SyntaxError as exc:
        return False, f"python_syntax_error: {exc.msg}"
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in tree.body):
        return False, "missing_function_def"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "impure_import"
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in FORBIDDEN_CALLS:
                return False, f"forbidden_call:{name}"
    return True, "py_ast_verified"
items = json.loads(sys.stdin.read() or "[]")
out = {}
for item in items:
    ok, note = check_snippet(item.get("snippet", ""))
    out[item["id"]] = {"ok": ok, "note": note}
sys.stdout.write(json.dumps(out))
"#;

#[derive(Deserialize)]
struct PyVerifyItemResult {
    ok: bool,
    note: String,
}

/// Verifies every primitive currently in `bank`, updates each via
/// [`VerifiedPrimitiveBank::mark_verified`], and prunes syntactically broken or impure entries.
pub fn verify_primitives(
    bank: &mut VerifiedPrimitiveBank,
    python_bin: &str,
) -> PrimitiveVerificationSummary {
    let max_size = bank.config().max_body_size;
    let min_size = bank.config().min_body_size;
    let snapshot: Vec<ExtractedPrimitive> = bank.primitives().to_vec();
    let checked = snapshot.len();
    if checked == 0 {
        return PrimitiveVerificationSummary::default();
    }

    // Batch all Python source snippets into a single interpreter invocation.
    let py_payload: Vec<serde_json::Value> = snapshot
        .iter()
        .filter(|p| p.language == SourceLang::Python)
        .filter_map(|p| {
            let snippet = p.raw_source_snippet.as_deref()?;
            Some(serde_json::json!({ "id": p.id, "snippet": snippet }))
        })
        .collect();
    let py_results = run_python_ast_batch(python_bin, &py_payload);

    let mut verified = 0usize;
    let mut rejected = 0usize;
    for prim in &snapshot {
        let (ok, note) = match validate_sexpr_structure(prim, min_size, max_size) {
            Err(reason) => (false, reason),
            Ok(()) => match prim.language {
                SourceLang::Python => {
                    if let Some(res) = py_results.get(&prim.id) {
                        (res.ok, res.note.clone())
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

fn run_python_ast_batch(
    python_bin: &str,
    items: &[serde_json::Value],
) -> BTreeMap<String, PyVerifyItemResult> {
    if items.is_empty() {
        return BTreeMap::new();
    }
    let Ok(payload) = serde_json::to_vec(items) else {
        return BTreeMap::new();
    };
    let mut child = match Command::new(python_bin)
        .args(["-I", "-c", PY_AST_VERIFY_SCRIPT])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(err) => {
            tracing::debug!(python_bin, error = %err, "python AST primitive verifier unavailable; falling back to structural checks");
            return BTreeMap::new();
        }
    };
    if let Some(mut stdin) = child.stdin.take()
        && let Err(err) = stdin.write_all(&payload)
    {
        tracing::debug!(error = %err, "failed writing batch payload to python AST verifier");
    }
    match child.wait_with_output() {
        Ok(out) if out.status.success() => {
            serde_json::from_slice::<BTreeMap<String, PyVerifyItemResult>>(&out.stdout)
                .unwrap_or_default()
        }
        Ok(out) => {
            tracing::debug!(status = ?out.status.code(), "python AST verifier exited non-zero");
            BTreeMap::new()
        }
        Err(err) => {
            tracing::debug!(error = %err, "failed awaiting python AST verifier");
            BTreeMap::new()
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
