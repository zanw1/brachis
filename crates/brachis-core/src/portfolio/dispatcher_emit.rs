//! Zero-dependency Python and Rust dispatcher code emission, including self-contained
//! single-file specialist inlining (safe for triple-quoted strings, `from __future__ import`,
//! and `global` state without `exec`/`compile`/`marshal`/`base64`) and AutoFolio inlining.

use std::collections::{BTreeMap, BTreeSet};

use crate::portfolio::autofolio::AutoFolioCvReport;
use crate::portfolio::dispatcher::{DispatchTargetLang, DispatchTreeNode, SynthesizedDispatcher};
use crate::portfolio::hydra::PortfolioMember;

fn specialist_fn_ident(slug: &str) -> String {
    if slug.starts_with("specialist_") {
        slug.to_owned()
    } else {
        format!("specialist_{slug}")
    }
}

/// Emits standalone `dispatch_specialist` and `run_dispatched` source code in `target_lang`.
pub(super) fn emit_code(
    tree: &DispatchTreeNode,
    member_slugs: &[String],
    target_lang: DispatchTargetLang,
) -> String {
    let mut unique_slugs: Vec<String> = member_slugs
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if unique_slugs.is_empty() {
        unique_slugs.push("default".to_owned());
    }
    match target_lang {
        DispatchTargetLang::Python => emit_python(tree, &unique_slugs),
        DispatchTargetLang::Rust => emit_rust(tree, &unique_slugs),
    }
}

fn emit_python(tree: &DispatchTreeNode, unique_slugs: &[String]) -> String {
    let mut out = String::new();
    out.push_str("def dispatch_specialist(features):\n");
    out.push_str(
        "    \"\"\"Selects the lowest-cost specialist slug from numeric instance features.\"\"\"\n",
    );
    emit_python_node(tree, 1, &mut out);
    out.push('\n');
    out.push_str("def run_dispatched(problem, features):\n");
    out.push_str(
        "    \"\"\"Dispatches `problem` to the selected `specialist_<slug>` implementation.\"\"\"\n",
    );
    out.push_str("    selected = dispatch_specialist(features)\n");
    for (idx, slug) in unique_slugs.iter().enumerate() {
        let kw = if idx == 0 { "if" } else { "elif" };
        out.push_str(&format!("    {kw} selected == \"{slug}\":\n"));
        let fn_name = specialist_fn_ident(slug);
        out.push_str(&format!("        return {fn_name}(problem)\n"));
    }
    out.push_str("    raise ValueError(f\"unknown specialist: {selected}\")\n");
    out
}

fn emit_python_node(node: &DispatchTreeNode, indent_level: usize, out: &mut String) {
    let pad = "    ".repeat(indent_level);
    match node {
        DispatchTreeNode::Leaf {
            specialist_slug, ..
        } => {
            out.push_str(&format!("{pad}return \"{specialist_slug}\"\n"));
        }
        DispatchTreeNode::Split {
            feature,
            threshold,
            left,
            right,
        } => {
            let key = escape_double_quoted(feature);
            let lit = format_float_literal(*threshold);
            out.push_str(&format!("{pad}if features.get(\"{key}\", 0.0) <= {lit}:\n"));
            emit_python_node(left, indent_level + 1, out);
            out.push_str(&format!("{pad}else:\n"));
            emit_python_node(right, indent_level + 1, out);
        }
    }
}

fn emit_rust(tree: &DispatchTreeNode, unique_slugs: &[String]) -> String {
    let mut out = String::new();
    out.push_str("/// Selects the lowest-cost specialist slug from numeric instance features.\n");
    out.push_str("#[must_use]\n");
    out.push_str(
        "pub fn dispatch_specialist(features: &std::collections::BTreeMap<String, f64>) -> &'static str {\n",
    );
    emit_rust_node(tree, 1, &mut out);
    out.push_str("}\n\n");
    out.push_str("/// Dispatches `problem` to the selected `specialist_<slug>` function.\n");
    out.push_str("pub fn run_dispatched<T, R>(\n");
    out.push_str("    problem: T,\n");
    out.push_str("    features: &std::collections::BTreeMap<String, f64>,\n");
    out.push_str(") -> R {\n");
    out.push_str("    match dispatch_specialist(features) {\n");
    for slug in unique_slugs {
        let fn_name = specialist_fn_ident(slug);
        out.push_str(&format!("        \"{slug}\" => {fn_name}(problem),\n"));
    }
    out.push_str("        other => panic!(\"unknown specialist: {other}\"),\n");
    out.push_str("    }\n");
    out.push_str("}\n");
    out
}

fn emit_rust_node(node: &DispatchTreeNode, indent_level: usize, out: &mut String) {
    let pad = "    ".repeat(indent_level);
    match node {
        DispatchTreeNode::Leaf {
            specialist_slug, ..
        } => {
            out.push_str(&format!("{pad}\"{specialist_slug}\"\n"));
        }
        DispatchTreeNode::Split {
            feature,
            threshold,
            left,
            right,
        } => {
            let key = escape_double_quoted(feature);
            let lit = format_float_literal(*threshold);
            out.push_str(&format!(
                "{pad}if features.get(\"{key}\").copied().unwrap_or(0.0) <= {lit} {{\n"
            ));
            emit_rust_node(left, indent_level + 1, out);
            out.push_str(&format!("{pad}}} else {{\n"));
            emit_rust_node(right, indent_level + 1, out);
            out.push_str(&format!("{pad}}}\n"));
        }
    }
}

fn escape_double_quoted(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn format_float_literal(value: f64) -> String {
    let mut s = format!("{value:.12}");
    while s.contains('.') && s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    if s == "-0.0" {
        return "0.0".to_owned();
    }
    s
}

/// Emits a truly runnable self-contained single-file dispatcher in `dispatcher.target_lang`.
///
/// If specialist sources are C/C++/CUDA (e.g. `#include <stdint.h>`), automatically routes to
/// the C/C++ emitter instead of wrapping C code inside Python `def _init_spec_0():`.
#[must_use]
pub fn emit_inlined_single_file(
    dispatcher: &SynthesizedDispatcher,
    specialist_sources: &BTreeMap<String, String>,
) -> String {
    match dispatcher.target_lang {
        DispatchTargetLang::Python => {
            if specialist_sources
                .values()
                .any(|src| looks_like_c_family_source(src))
            {
                emit_inlined_single_file_c(dispatcher, specialist_sources)
            } else {
                emit_inlined_single_file_python(dispatcher, specialist_sources)
            }
        }
        DispatchTargetLang::Rust => emit_inlined_single_file_rust(dispatcher, specialist_sources),
    }
}

/// Emits a self-contained single-file dispatcher when AutoFolio LOOCV wins over the tree emitter.
#[must_use]
pub fn emit_inlined_autofolio_single_file(
    report: &AutoFolioCvReport,
    members: &[PortfolioMember],
    target_lang: DispatchTargetLang,
    specialist_sources: &BTreeMap<String, String>,
) -> String {
    let entries = collect_autofolio_specialists(members, specialist_sources);
    match target_lang {
        DispatchTargetLang::Python => {
            if entries
                .iter()
                .any(|(_, src)| looks_like_c_family_source(src))
            {
                emit_inlined_c_from_entries(None, &entries)
            } else {
                let dispatch_fn = extract_python_dispatch_fn(&report.emitted_python);
                emit_inlined_python_from_entries(&entries, &dispatch_fn)
            }
        }
        DispatchTargetLang::Rust => {
            let dispatch_fn = extract_rust_dispatch_fn(&report.emitted_rust);
            emit_inlined_rust_from_entries(&entries, &dispatch_fn)
        }
    }
}

/// Returns `true` when `src` is C/C++/CUDA source rather than Python.
#[must_use]
fn looks_like_c_family_source(src: &str) -> bool {
    if src.trim().is_empty() {
        return false;
    }
    let has_py_def = src.lines().any(|l| {
        let t = l.trim_start();
        t.starts_with("def ") || t.starts_with("async def ") || t.starts_with("from __future__ ")
    });
    if has_py_def {
        return false;
    }
    src.lines().any(|l| {
        let t = l.trim_start();
        t.starts_with("#include <")
            || t.starts_with("#include \"")
            || t.starts_with("__global__ ")
            || t.starts_with("__device__ ")
            || t.starts_with("extern \"C\"")
            || t.starts_with("static inline ")
            || t.starts_with("int main(")
            || t.starts_with("typedef ")
    })
}

/// Emits a zero-dependency C/C++ single-file specialist dispatcher skeleton with hoisted
/// `#include` directives and a tree-based `dispatch_specialist(...)` selector (never wrapping
/// C/C++/CUDA code inside Python `def _init_spec_0():`).
#[must_use]
pub(super) fn emit_inlined_single_file_c(
    dispatcher: &SynthesizedDispatcher,
    specialist_sources: &BTreeMap<String, String>,
) -> String {
    let entries = collect_ordered_specialists(&dispatcher.tree, specialist_sources);
    emit_inlined_c_from_entries(Some(&dispatcher.tree), &entries)
}

fn emit_inlined_c_from_entries(
    tree: Option<&DispatchTreeNode>,
    entries: &[(String, String)],
) -> String {
    let mut includes: Vec<String> = Vec::new();
    let mut seen_includes: BTreeSet<String> = BTreeSet::new();
    let mut slug_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut bodies: Vec<(usize, String, Vec<String>)> = Vec::with_capacity(entries.len());

    for (idx, (slug, src)) in entries.iter().enumerate() {
        slug_to_idx.insert(slug.clone(), idx);
        let mut body_lines = Vec::new();
        for line in src.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("#include <") || trimmed.starts_with("#include \"") {
                if seen_includes.insert(trimmed.to_owned()) {
                    includes.push(trimmed.to_owned());
                }
            } else {
                body_lines.push(line.to_owned());
            }
        }
        bodies.push((idx, slug.clone(), body_lines));
    }

    let mut out = String::new();
    out.push_str("/* Self-contained single-file C/C++ Hydra specialist dispatcher. */\n");
    if !seen_includes.contains("#include <string.h>") {
        out.push_str("#include <string.h>\n");
    }
    for inc in &includes {
        out.push_str(inc);
        out.push('\n');
    }
    out.push('\n');

    out.push_str(
        "static double dispatch_feature_value(const char *const *names, const double *values, int count, const char *target) {\n",
    );
    out.push_str("    for (int i = 0; i < count; ++i) {\n");
    out.push_str("        if (names[i] && strcmp(names[i], target) == 0) {\n");
    out.push_str("            return values[i];\n");
    out.push_str("        }\n");
    out.push_str("    }\n");
    out.push_str("    return 0.0;\n");
    out.push_str("}\n\n");

    out.push_str(
        "/* Returns the selected specialist index in [0, N-1] based on numeric instance features. */\n",
    );
    out.push_str(
        "static int dispatch_specialist(const char *const *names, const double *values, int count) {\n",
    );
    out.push_str("    (void)names; (void)values; (void)count;\n");
    if let Some(root) = tree {
        emit_c_node(root, 1, &slug_to_idx, &mut out);
    } else {
        out.push_str("    return 0;\n");
    }
    out.push_str("}\n\n");

    out.push_str("static const char *dispatch_specialist_slug(int idx) {\n");
    out.push_str("    switch (idx) {\n");
    for (idx, slug, _) in &bodies {
        let esc = escape_double_quoted(slug);
        out.push_str(&format!("        case {idx}: return \"{esc}\";\n"));
    }
    out.push_str("        default: return \"default\";\n");
    out.push_str("    }\n");
    out.push_str("}\n\n");

    for (idx, slug, body_lines) in &bodies {
        out.push_str(&format!("/* --- specialist {idx}: {slug} --- */\n"));
        out.push_str(&format!("#ifdef BRACHIS_SPECIALIST_BODY_{idx}\n"));
        for line in body_lines {
            out.push_str(line);
            out.push('\n');
        }
        out.push_str("#endif\n\n");
    }

    out
}

fn emit_c_node(
    node: &DispatchTreeNode,
    indent_level: usize,
    slug_to_idx: &BTreeMap<String, usize>,
    out: &mut String,
) {
    let pad = "    ".repeat(indent_level);
    match node {
        DispatchTreeNode::Leaf {
            specialist_slug, ..
        } => {
            let idx = slug_to_idx.get(specialist_slug).copied().unwrap_or(0);
            out.push_str(&format!("{pad}return {idx}; /* {specialist_slug} */\n"));
        }
        DispatchTreeNode::Split {
            feature,
            threshold,
            left,
            right,
        } => {
            let key = escape_double_quoted(feature);
            let lit = format_float_literal(*threshold);
            out.push_str(&format!(
                "{pad}if (dispatch_feature_value(names, values, count, \"{key}\") <= {lit}) {{\n"
            ));
            emit_c_node(left, indent_level + 1, slug_to_idx, out);
            out.push_str(&format!("{pad}}} else {{\n"));
            emit_c_node(right, indent_level + 1, slug_to_idx, out);
            out.push_str(&format!("{pad}}}\n"));
        }
    }
}

/// Namespaces each specialist inside an isolated Python closure (`def _spec_<i>_solve(...)`),
/// hoists `from __future__ import ...` strictly to the top, preserves triple-quoted multiline
/// strings verbatim, rewrites specialist-local `global` declarations to `nonlocal` safely
/// (zero `exec`/`compile`/`marshal`/`base64`), and embeds `dispatch_specialist(features)`.
#[must_use]
pub fn emit_inlined_single_file_python(
    dispatcher: &SynthesizedDispatcher,
    specialist_sources: &BTreeMap<String, String>,
) -> String {
    let entries = collect_ordered_specialists(&dispatcher.tree, specialist_sources);
    let mut dispatch_fn = String::new();
    dispatch_fn.push_str("def dispatch_specialist(features):\n");
    dispatch_fn.push_str(
        "    \"\"\"Selects the lowest-cost specialist slug from numeric instance features.\"\"\"\n",
    );
    emit_python_node(&dispatcher.tree, 1, &mut dispatch_fn);
    emit_inlined_python_from_entries(&entries, &dispatch_fn)
}

fn emit_inlined_python_from_entries(entries: &[(String, String)], dispatch_fn: &str) -> String {
    let mut future_imports: Vec<String> = Vec::new();
    let mut seen_future: BTreeSet<String> = BTreeSet::new();
    let mut hoisted_imports: Vec<String> = Vec::new();
    let mut seen_imports: BTreeSet<String> = BTreeSet::new();
    let mut bodies: Vec<(usize, String, PreparedPythonSpecialist)> =
        Vec::with_capacity(entries.len());

    for (idx, (slug, src)) in entries.iter().enumerate() {
        let prepared = prepare_python_specialist_body(src);
        for imp in &prepared.future_imports {
            if seen_future.insert(imp.clone()) {
                future_imports.push(imp.clone());
            }
        }
        for imp in &prepared.regular_imports {
            if seen_imports.insert(imp.clone()) {
                hoisted_imports.push(imp.clone());
            }
        }
        bodies.push((idx, slug.clone(), prepared));
    }

    let mut out = String::new();
    out.push_str("# Self-contained single-file Hydra specialist dispatcher.\n");
    for imp in &future_imports {
        out.push_str(imp);
        if !imp.ends_with('\n') {
            out.push('\n');
        }
    }
    for imp in &hoisted_imports {
        out.push_str(imp);
        if !imp.ends_with('\n') {
            out.push('\n');
        }
    }
    if !future_imports.is_empty() || !hoisted_imports.is_empty() {
        out.push('\n');
    }

    for (idx, slug, prepared) in &bodies {
        out.push_str(&format!("# --- specialist {idx}: {slug} ---\n"));
        out.push_str(&format!("def _init_spec_{idx}():\n"));
        if prepared.body_lines.is_empty() {
            out.push_str("    def solve(problem):\n        return problem\n");
            out.push_str("    return solve\n");
        } else {
            for prebind in &prepared.prebind_nonlocals {
                out.push_str(&format!("    {prebind} = None\n"));
            }
            for line in &prepared.body_lines {
                if line.preserve_raw_indent {
                    // Continuation lines inside triple-quoted strings keep exact original column
                    // so literal text is never mutated by closure indentation.
                    out.push_str(&line.text);
                    out.push('\n');
                } else if line.text.trim().is_empty() {
                    out.push('\n');
                } else {
                    out.push_str("    ");
                    out.push_str(&line.text);
                    out.push('\n');
                }
            }
            out.push_str(&format!("    return {}\n", prepared.entry_fn));
        }
        out.push_str(&format!("_spec_{idx}_impl = _init_spec_{idx}()\n"));
        out.push_str(&format!(
            "def _spec_{idx}_solve(*args, **kwargs):\n    return _spec_{idx}_impl(*args, **kwargs)\n"
        ));
        let fn_alias = specialist_fn_ident(slug);
        out.push_str(&format!("{fn_alias} = _spec_{idx}_solve\n\n"));
    }

    out.push_str(dispatch_fn.trim_end());
    out.push_str("\n\n");

    out.push_str("def run_dispatched(problem, features):\n");
    out.push_str(
        "    \"\"\"Routes `problem` to the chosen inlined `_spec_<i>_solve` specialist.\"\"\"\n",
    );
    out.push_str("    selected = dispatch_specialist(features or {})\n");
    if bodies.is_empty() {
        out.push_str(
            "    raise ValueError(f\"no inlined specialists registered for: {selected}\")\n",
        );
    } else {
        for (i, (idx, slug, _)) in bodies.iter().enumerate() {
            let kw = if i == 0 { "if" } else { "elif" };
            let esc = escape_double_quoted(slug);
            out.push_str(&format!("    {kw} selected == \"{esc}\":\n"));
            out.push_str(&format!("        return _spec_{idx}_solve(problem)\n"));
        }
        out.push_str("    return _spec_0_solve(problem)\n");
    }
    out.push('\n');
    out.push_str("def solve(problem, features=None):\n");
    out.push_str(
        "    \"\"\"Top-level single-file entrypoint delegating through `dispatch_specialist`.\"\"\"\n",
    );
    out.push_str("    return run_dispatched(problem, features or {})\n");
    out
}

/// Namespaces each Rust specialist inside `pub mod spec_<i> { ... }`, extracts the concrete
/// `solve(...)` signature so the generated file compiles cleanly with `rustc --crate-type lib`,
/// and embeds `dispatch_specialist(features)` + `solve` + `run_dispatched`.
#[must_use]
pub fn emit_inlined_single_file_rust(
    dispatcher: &SynthesizedDispatcher,
    specialist_sources: &BTreeMap<String, String>,
) -> String {
    let entries = collect_ordered_specialists(&dispatcher.tree, specialist_sources);
    let mut dispatch_fn = String::new();
    dispatch_fn
        .push_str("/// Selects the lowest-cost specialist slug from numeric instance features.\n");
    dispatch_fn.push_str("#[must_use]\n");
    dispatch_fn.push_str(
        "pub fn dispatch_specialist(features: &std::collections::BTreeMap<String, f64>) -> &'static str {\n",
    );
    emit_rust_node(&dispatcher.tree, 1, &mut dispatch_fn);
    dispatch_fn.push_str("}\n");
    emit_inlined_rust_from_entries(&entries, &dispatch_fn)
}

fn emit_inlined_rust_from_entries(entries: &[(String, String)], dispatch_fn: &str) -> String {
    let mut out = String::new();
    out.push_str("// Self-contained single-file Hydra specialist dispatcher.\n\n");
    let mut parsed_sig: Option<RustSolveSig> = None;

    for (idx, (slug, src)) in entries.iter().enumerate() {
        out.push_str(&format!("// --- specialist {idx}: {slug} ---\n"));
        out.push_str(&format!("pub mod spec_{idx} {{\n"));
        if src.trim().is_empty() {
            out.push_str("    pub fn solve<T>(problem: T) -> T { problem }\n");
        } else {
            let promoted = promote_rust_solve_visibility(src);
            if parsed_sig.is_none() {
                parsed_sig = parse_rust_solve_signature(&promoted);
            }
            for line in promoted.lines() {
                if line.trim().is_empty() {
                    out.push('\n');
                } else {
                    out.push_str("    ");
                    out.push_str(line);
                    out.push('\n');
                }
            }
        }
        out.push_str("}\n\n");
    }

    out.push_str(dispatch_fn.trim_end());
    out.push_str("\n\n");

    let sig = parsed_sig.unwrap_or_else(|| RustSolveSig {
        generics: "<T>".to_owned(),
        params: "problem: T".to_owned(),
        arg_names: vec!["problem".to_owned()],
        return_type: "T".to_owned(),
        where_clause: String::new(),
    });
    let call_args = sig.arg_names.join(", ");
    let fn_params = if sig.params.trim().is_empty() {
        "features: &std::collections::BTreeMap<String, f64>".to_owned()
    } else {
        format!(
            "{}, features: &std::collections::BTreeMap<String, f64>",
            sig.params.trim()
        )
    };
    let ret_clause = if sig.return_type.trim().is_empty() || sig.return_type.trim() == "()" {
        String::new()
    } else {
        format!(" -> {}", sig.return_type.trim())
    };
    let where_part = if sig.where_clause.trim().is_empty() {
        String::new()
    } else {
        format!("\n{}\n", sig.where_clause.trim())
    };

    out.push_str("/// Routes inputs directly to the selected inlined `spec_<i>::solve`.\n");
    out.push_str(&format!(
        "pub fn solve{}({fn_params}){ret_clause}{where_part}{{\n",
        sig.generics
    ));
    if entries.is_empty() {
        out.push_str("    let _ = features;\n");
        out.push_str("    panic!(\"no inlined specialists registered\")\n");
    } else {
        out.push_str("    match dispatch_specialist(features) {\n");
        for (idx, (slug, _)) in entries.iter().enumerate() {
            let esc = escape_double_quoted(slug);
            out.push_str(&format!(
                "        \"{esc}\" => spec_{idx}::solve({call_args}),\n"
            ));
        }
        out.push_str(&format!("        _ => spec_0::solve({call_args}),\n"));
        out.push_str("    }\n");
    }
    out.push_str("}\n\n");
    out.push_str("/// Compatibility alias forwarding to [`solve`].\n");
    let forward_args = if call_args.is_empty() {
        "features".to_owned()
    } else {
        format!("{call_args}, features")
    };
    out.push_str(&format!(
        "pub fn run_dispatched{}({fn_params}){ret_clause}{where_part}{{\n    solve({forward_args})\n}}\n",
        sig.generics
    ));
    out
}

#[derive(Debug, Clone)]
struct RustSolveSig {
    generics: String,
    params: String,
    arg_names: Vec<String>,
    return_type: String,
    where_clause: String,
}

fn promote_rust_solve_visibility(src: &str) -> String {
    let mut out = Vec::new();
    for line in src.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("fn solve(") || trimmed.starts_with("fn solve<") {
            let indent = &line[..line.len() - trimmed.len()];
            out.push(format!("{indent}pub {trimmed}"));
        } else {
            out.push(line.to_owned());
        }
    }
    out.join("\n")
}

fn parse_rust_solve_signature(src: &str) -> Option<RustSolveSig> {
    let pos = src.find("fn solve(").or_else(|| src.find("fn solve<"))?;
    let after_name = &src[pos + "fn solve".len()..];
    let brace_pos = after_name.find('{')?;
    let header = after_name[..brace_pos].trim();

    let (generics, after_gen) = if header.starts_with('<') {
        let mut depth = 0i32;
        let mut end = None;
        for (i, ch) in header.char_indices() {
            match ch {
                '<' => depth += 1,
                '>' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        let g_end = end?;
        (header[..g_end].to_owned(), header[g_end..].trim_start())
    } else {
        (String::new(), header)
    };

    if !after_gen.starts_with('(') {
        return None;
    }
    let mut p_depth = 0i32;
    let mut p_end = None;
    for (i, ch) in after_gen.char_indices() {
        match ch {
            '(' => p_depth += 1,
            ')' => {
                p_depth -= 1;
                if p_depth == 0 {
                    p_end = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let close_idx = p_end?;
    let raw_params = after_gen[1..close_idx].trim();
    let rest = after_gen[close_idx + 1..].trim();

    let (ret_part, where_clause) = if let Some(w_idx) = rest.find("where") {
        (rest[..w_idx].trim(), rest[w_idx..].trim().to_owned())
    } else {
        (rest, String::new())
    };
    let return_type = ret_part
        .strip_prefix("->")
        .map(str::trim)
        .unwrap_or("()")
        .to_owned();

    let mut clean_params = Vec::new();
    let mut arg_names = Vec::new();
    for (idx, chunk) in split_top_level_commas(raw_params).into_iter().enumerate() {
        let trimmed = chunk.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (lhs, rhs) = trimmed.split_once(':')?;
        let mut pat = lhs.trim();
        if let Some(stripped) = pat.strip_prefix("mut ") {
            pat = stripped.trim();
        }
        let ident = if is_valid_rust_ident(pat) {
            pat.to_owned()
        } else {
            format!("arg_{idx}")
        };
        clean_params.push(format!("{ident}: {}", rhs.trim()));
        arg_names.push(ident);
    }

    Some(RustSolveSig {
        generics,
        params: clean_params.join(", "),
        arg_names,
        return_type,
        where_clause,
    })
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' | '[' | '<' | '{' => depth += 1,
            ')' | ']' | '>' | '}' => depth = (depth - 1).max(0),
            ',' if depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if start <= s.len() {
        parts.push(&s[start..]);
    }
    parts
}

fn is_valid_rust_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && s != "_"
}

fn extract_python_dispatch_fn(emitted_python: &str) -> String {
    if let Some(idx) = emitted_python.find("\ndef run_dispatched(") {
        emitted_python[..idx].to_owned()
    } else if !emitted_python.trim().is_empty() {
        emitted_python.to_owned()
    } else {
        "def dispatch_specialist(features):\n    return \"default\"\n".to_owned()
    }
}

fn extract_rust_dispatch_fn(emitted_rust: &str) -> String {
    if let Some(idx) = emitted_rust
        .find("\n/// Dispatches")
        .or_else(|| emitted_rust.find("\npub fn run_dispatched"))
    {
        emitted_rust[..idx].to_owned()
    } else if !emitted_rust.trim().is_empty() {
        emitted_rust.to_owned()
    } else {
        "pub fn dispatch_specialist(_features: &std::collections::BTreeMap<String, f64>) -> &'static str {\n    \"default\"\n}\n".to_owned()
    }
}

fn collect_autofolio_specialists(
    members: &[PortfolioMember],
    specialist_sources: &BTreeMap<String, String>,
) -> Vec<(String, String)> {
    let mut slugs: Vec<String> = members.iter().map(|m| m.slug.clone()).collect();
    crate::portfolio::hydra::deduplicate_slug_strings(&mut slugs);
    let mut ordered = Vec::new();
    let mut seen = BTreeSet::new();
    for (member, slug) in members.iter().zip(slugs) {
        if let Some(src) = specialist_sources
            .get(&slug)
            .or_else(|| specialist_sources.get(&member.candidate_id))
            .or_else(|| {
                let norm = sanitize_slug_key(&slug);
                specialist_sources
                    .iter()
                    .find(|(k, _)| sanitize_slug_key(k) == norm)
                    .map(|(_, v)| v)
            })
            && seen.insert(slug.clone())
        {
            ordered.push((slug, src.clone()));
        }
    }
    for (raw_key, src) in specialist_sources {
        let slug = sanitize_slug_key(raw_key);
        if seen.insert(slug.clone()) {
            ordered.push((slug, src.clone()));
        }
    }
    ordered
}

fn collect_ordered_specialists(
    tree: &DispatchTreeNode,
    specialist_sources: &BTreeMap<String, String>,
) -> Vec<(String, String)> {
    let mut leaf_pairs: BTreeMap<String, String> = BTreeMap::new();
    collect_leaf_slug_member_pairs(tree, &mut leaf_pairs);

    let mut ordered: Vec<(String, String)> = Vec::new();
    let mut seen_slugs: BTreeSet<String> = BTreeSet::new();
    for (slug, member_id) in &leaf_pairs {
        if let Some(src) = specialist_sources
            .get(slug)
            .or_else(|| specialist_sources.get(member_id))
            .or_else(|| {
                let norm = sanitize_slug_key(slug);
                specialist_sources
                    .iter()
                    .find(|(k, _)| sanitize_slug_key(k) == norm)
                    .map(|(_, v)| v)
            })
        {
            seen_slugs.insert(slug.clone());
            ordered.push((slug.clone(), src.clone()));
        }
    }
    for (raw_key, src) in specialist_sources {
        let slug = leaf_pairs
            .iter()
            .find(|(s, mid)| *s == raw_key || *mid == raw_key)
            .map_or_else(|| sanitize_slug_key(raw_key), |(s, _)| s.clone());
        if seen_slugs.insert(slug.clone()) {
            ordered.push((slug, src.clone()));
        }
    }
    ordered
}

fn collect_leaf_slug_member_pairs(tree: &DispatchTreeNode, out: &mut BTreeMap<String, String>) {
    match tree {
        DispatchTreeNode::Leaf {
            member_id,
            specialist_slug,
            ..
        } => {
            out.entry(specialist_slug.clone())
                .or_insert_with(|| member_id.clone());
        }
        DispatchTreeNode::Split { left, right, .. } => {
            collect_leaf_slug_member_pairs(left, out);
            collect_leaf_slug_member_pairs(right, out);
        }
    }
}

fn sanitize_slug_key(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

struct EmittedPyLine {
    text: String,
    preserve_raw_indent: bool,
}

struct PreparedPythonSpecialist {
    future_imports: Vec<String>,
    regular_imports: Vec<String>,
    prebind_nonlocals: Vec<String>,
    body_lines: Vec<EmittedPyLine>,
    entry_fn: String,
}

/// Triple-quote-aware lexical scanner advancing across `line`, updating `triple_delim`.
/// Returns `(paren_delta, ends_with_continuation_backslash)` computed strictly outside strings/comments.
fn scan_python_line_lexical(line: &str, triple_delim: &mut Option<&'static str>) -> (i32, bool) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut single_quote: Option<u8> = None;
    let mut paren_delta = 0i32;
    let mut last_code_byte = 0u8;

    while i < bytes.len() {
        if let Some(td) = *triple_delim {
            let tb = td.as_bytes();
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if i + 2 < bytes.len() && &bytes[i..i + 3] == tb {
                *triple_delim = None;
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(sq) = single_quote {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == sq {
                single_quote = None;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'#' => break,
            b'"' if i + 2 < bytes.len() && &bytes[i..i + 3] == b"\"\"\"" => {
                *triple_delim = Some("\"\"\"");
                last_code_byte = b'"';
                i += 3;
            }
            b'\'' if i + 2 < bytes.len() && &bytes[i..i + 3] == b"'''" => {
                *triple_delim = Some("'''");
                last_code_byte = b'\'';
                i += 3;
            }
            b'"' | b'\'' => {
                single_quote = Some(bytes[i]);
                last_code_byte = bytes[i];
                i += 1;
            }
            b'(' | b'[' | b'{' => {
                paren_delta += 1;
                last_code_byte = bytes[i];
                i += 1;
            }
            b')' | b']' | b'}' => {
                paren_delta -= 1;
                last_code_byte = bytes[i];
                i += 1;
            }
            b if !b.is_ascii_whitespace() => {
                last_code_byte = b;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    let ends_backslash = triple_delim.is_none() && last_code_byte == b'\\';
    (paren_delta, ends_backslash)
}

fn collect_imported_names(import_stmt: &str, out: &mut BTreeSet<String>) {
    let flat: String = import_stmt
        .lines()
        .map(|l| l.split('#').next().unwrap_or(l).trim())
        .collect::<Vec<_>>()
        .join(" ")
        .replace(['(', ')', '\\'], " ");
    let trimmed = flat.trim();
    if let Some(rest) = trimmed.strip_prefix("import ") {
        for item in rest.split(',') {
            let item = item.trim();
            if item.is_empty() {
                continue;
            }
            if let Some((_, alias)) = item.split_once(" as ") {
                let a = alias.trim();
                if !a.is_empty() {
                    out.insert(a.to_owned());
                }
            } else if let Some(root) = item.split('.').next().map(str::trim)
                && !root.is_empty()
            {
                out.insert(root.to_owned());
            }
        }
    } else if let Some((_, rhs)) = trimmed.split_once(" import ") {
        for item in rhs.split(',') {
            let item = item.trim();
            if item.is_empty() || item == "*" {
                continue;
            }
            if let Some((_, alias)) = item.split_once(" as ") {
                let a = alias.trim();
                if !a.is_empty() {
                    out.insert(a.to_owned());
                }
            } else if let Some(ident) = item.split_whitespace().next() {
                out.insert(ident.to_owned());
            }
        }
    }
}

fn record_top_level_binding(trimmed: &str, out: &mut BTreeSet<String>) {
    for prefix in ["async def ", "def ", "class "] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let name: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                out.insert(name);
            }
            return;
        }
    }
    let code_only = trimmed.split('#').next().unwrap_or(trimmed).trim();
    if let Some(eq_idx) = code_only.find('=') {
        let prev = eq_idx
            .checked_sub(1)
            .and_then(|p| code_only.as_bytes().get(p));
        let next = code_only.as_bytes().get(eq_idx + 1);
        if !matches!(prev, Some(b'=' | b'!' | b'<' | b'>')) && next != Some(&b'=') {
            let lhs = code_only[..eq_idx].trim();
            for target in lhs.split(',') {
                let before_colon = target.split(':').next().unwrap_or(target).trim();
                if is_valid_rust_ident(before_colon) {
                    out.insert(before_colon.to_owned());
                }
            }
        }
    }
}

fn rewrite_global_stmt(
    line: &str,
    imported_names: &BTreeSet<String>,
    needed_nonlocals: &mut BTreeSet<String>,
) -> Option<String> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix("global ")?;
    let indent = &line[..line.len() - trimmed.len()];
    let (code_part, comment_part) = match rest.find('#') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let (names_part, trailing_stmt) = match code_part.find(';') {
        Some(idx) => (&code_part[..idx], &code_part[idx..]),
        None => (code_part, ""),
    };
    let mut nonlocals = Vec::new();
    let mut true_globals = Vec::new();
    for raw in names_part.split(',') {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        if imported_names.contains(name) {
            true_globals.push(name);
        } else {
            needed_nonlocals.insert(name.to_owned());
            nonlocals.push(name);
        }
    }
    if nonlocals.is_empty() {
        return None;
    }
    let mut clauses = Vec::new();
    clauses.push(format!("nonlocal {}", nonlocals.join(", ")));
    if !true_globals.is_empty() {
        clauses.push(format!("global {}", true_globals.join(", ")));
    }
    let comment_suffix = if comment_part.is_empty() {
        String::new()
    } else {
        format!(" {comment_part}")
    };
    Some(format!(
        "{indent}{}{trailing_stmt}{comment_suffix}",
        clauses.join("; ")
    ))
}

fn prepare_python_specialist_body(src: &str) -> PreparedPythonSpecialist {
    let mut future_imports = Vec::new();
    let mut regular_imports = Vec::new();
    let mut imported_names = BTreeSet::new();
    let mut top_level_bindings = BTreeSet::new();
    let mut raw_body: Vec<EmittedPyLine> = Vec::new();
    let mut top_defs = Vec::new();

    let mut triple_delim: Option<&'static str> = None;
    let mut skip_main = false;
    let mut active_import: Option<(bool, String, i32)> = None;

    for line in src.lines() {
        let started_in_triple = triple_delim.is_some();
        let (paren_delta, ends_backslash) = scan_python_line_lexical(line, &mut triple_delim);

        if let Some((is_future, mut buf, mut pdepth)) = active_import.take() {
            buf.push('\n');
            buf.push_str(line);
            pdepth += paren_delta;
            if pdepth > 0 || ends_backslash || triple_delim.is_some() {
                active_import = Some((is_future, buf, pdepth));
            } else {
                collect_imported_names(&buf, &mut imported_names);
                if is_future {
                    future_imports.push(buf);
                } else {
                    regular_imports.push(buf);
                }
            }
            continue;
        }

        if started_in_triple {
            if !skip_main {
                raw_body.push(EmittedPyLine {
                    text: line.to_owned(),
                    preserve_raw_indent: true,
                });
            }
            continue;
        }

        let is_top_level = !line.starts_with(' ') && !line.starts_with('\t');
        let trimmed = line.trim();

        if skip_main {
            if is_top_level && !trimmed.is_empty() && !trimmed.starts_with('#') {
                skip_main = false;
            } else {
                continue;
            }
        }

        if is_top_level
            && (trimmed.starts_with("if __name__ == \"__main__\":")
                || trimmed.starts_with("if __name__ == '__main__':")
                || trimmed.starts_with("if __name__==\"__main__\":")
                || trimmed.starts_with("if __name__=='__main__':"))
        {
            skip_main = true;
            continue;
        }

        if is_top_level
            && (trimmed.starts_with("from __future__ import ")
                || trimmed.starts_with("import ")
                || trimmed.starts_with("from "))
        {
            let is_future = trimmed.starts_with("from __future__ import ");
            if paren_delta > 0 || ends_backslash {
                active_import = Some((is_future, line.to_owned(), paren_delta));
            } else {
                collect_imported_names(trimmed, &mut imported_names);
                if is_future {
                    future_imports.push(trimmed.to_owned());
                } else {
                    regular_imports.push(trimmed.to_owned());
                }
            }
            continue;
        }

        if is_top_level {
            record_top_level_binding(trimmed, &mut top_level_bindings);
            if let Some(after_def) = trimmed
                .strip_prefix("def ")
                .or_else(|| trimmed.strip_prefix("async def "))
                && let Some(name) = after_def.split('(').next().map(str::trim)
                && !name.is_empty()
            {
                top_defs.push(name.to_owned());
            }
        }

        raw_body.push(EmittedPyLine {
            text: line.to_owned(),
            preserve_raw_indent: false,
        });
    }

    if let Some((is_future, buf, _)) = active_import {
        collect_imported_names(&buf, &mut imported_names);
        if is_future {
            future_imports.push(buf);
        } else {
            regular_imports.push(buf);
        }
    }

    // Rewrite `global <name>` statements inside nested scopes to `nonlocal <name>` so
    // specialist-level state remains isolated inside `_init_spec_<i>` without `NameError`.
    let mut needed_nonlocals = BTreeSet::new();
    let mut body_lines = Vec::with_capacity(raw_body.len());
    for item in raw_body {
        if item.preserve_raw_indent {
            body_lines.push(item);
            continue;
        }
        let is_top_level = !item.text.starts_with(' ') && !item.text.starts_with('\t');
        if is_top_level && item.text.trim_start().starts_with("global ") {
            // Bare top-level `global X` inside `_init_spec_<i>` would bind to module globals
            // instead of closure locals; record and drop safely.
            let _dropped = rewrite_global_stmt(&item.text, &imported_names, &mut needed_nonlocals);
            continue;
        }
        if let Some(rewritten) =
            rewrite_global_stmt(&item.text, &imported_names, &mut needed_nonlocals)
        {
            body_lines.push(EmittedPyLine {
                text: rewritten,
                preserve_raw_indent: false,
            });
        } else {
            body_lines.push(item);
        }
    }

    let prebind_nonlocals: Vec<String> = needed_nonlocals
        .into_iter()
        .filter(|name| !top_level_bindings.contains(name))
        .collect();

    let entry_fn = if top_defs.iter().any(|n| n == "solve") {
        "solve".to_owned()
    } else if top_defs.iter().any(|n| n == "main") {
        "main".to_owned()
    } else {
        top_defs
            .last()
            .cloned()
            .unwrap_or_else(|| "solve".to_owned())
    };

    PreparedPythonSpecialist {
        future_imports,
        regular_imports,
        prebind_nonlocals,
        body_lines,
        entry_fn,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_family_sources_emit_valid_c_dispatcher_never_python_wrapper() {
        let tree = DispatchTreeNode::Split {
            feature: "n_nodes".to_owned(),
            threshold: 64.0,
            left: Box::new(DispatchTreeNode::Leaf {
                member_id: "c0".to_owned(),
                specialist_slug: "small_exact".to_owned(),
                support: 4,
            }),
            right: Box::new(DispatchTreeNode::Leaf {
                member_id: "c1".to_owned(),
                specialist_slug: "large_simd".to_owned(),
                support: 4,
            }),
        };
        let disp = SynthesizedDispatcher {
            tree,
            used_features: vec!["n_nodes".to_owned()],
            training_objective_ms: 10.0,
            training_dispatched_cost_ms: 10.0,
            vbs_cost_ms: 10.0,
            best_single_solver_cost_ms: 20.0,
            vbs_gap_ratio: 0.5,
            cv_folds: 4,
            cv_dispatched_cost_ms: 12.0,
            passes_anti_overfit_cv: true,
            target_lang: DispatchTargetLang::Python,
            emitted_code: String::new(),
            needs_tail_micro_specialist: false,
            inlined_single_file_source: None,
            dispatch_notice: None,
            small_sample_cv_warning: None,
        };
        let sources = BTreeMap::from([
            (
                "small_exact".to_owned(),
                "#include <stdint.h>\nstatic int solve_case(int n) { return n * 2; }\n".to_owned(),
            ),
            (
                "large_simd".to_owned(),
                "#include <stdint.h>\n#include <stdlib.h>\nstatic int solve_case(int n) { return n * 3; }\n"
                    .to_owned(),
            ),
        ]);
        let emitted = emit_inlined_single_file(&disp, &sources);
        assert!(
            !emitted.contains("def _init_spec_"),
            "C sources must never be wrapped in Python _init_spec_: {emitted}"
        );
        assert!(emitted.contains("#include <stdint.h>"));
        assert!(emitted.contains("static int dispatch_specialist("));
        assert!(
            emitted.contains("dispatch_feature_value(names, values, count, \"n_nodes\") <= 64.0")
        );
    }
}
