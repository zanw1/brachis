//! Lossless Concrete Syntax Tree (CST) layer backed by `ast-grep-core`,
//! `ast-grep-language` (`Python`, `Rust`, `Cpp`), `tree-sitter`, and a custom
//! [`CudaLang`] implementation wrapping `tree-sitter-cuda`.
//!
//! Used to:
//! - Detect function names and spans without brittle substring scanning.
//! - Extract pure arithmetic/bitwise expression nodes while ignoring strings/comments.
//! - Losslessly splice `egglog`-optimized expressions back into source text while
//!   preserving whitespace, comments, docstrings, and unrelated formatting byte-for-byte.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use ast_grep_core::language::Language;
use ast_grep_core::matcher::{Pattern, PatternBuilder, PatternError};
use ast_grep_core::tree_sitter::{LanguageExt, StrDoc, TSLanguage};
use ast_grep_core::{AstGrep, Node};
use ast_grep_language::{Cpp, Python, Rust};

use super::aegraph::AegraphLang;
use super::normalize_kernel_expr_input_for_lang;

/// Custom `ast-grep` [`Language`] wrapper around `tree-sitter-cuda`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaLang;

impl Language for CudaLang {
    fn kind_to_id(&self, kind: &str) -> u16 {
        self.get_ts_language().id_for_node_kind(kind, true)
    }

    fn field_to_id(&self, field: &str) -> Option<u16> {
        self.get_ts_language()
            .field_id_for_name(field)
            .map(std::num::NonZeroU16::get)
    }

    fn build_pattern(&self, builder: &PatternBuilder) -> Result<Pattern, PatternError> {
        builder.build(|src| StrDoc::try_new(src, *self))
    }
}

impl LanguageExt for CudaLang {
    fn get_ts_language(&self) -> TSLanguage {
        tree_sitter_cuda::LANGUAGE.into()
    }
}

/// Byte span of a detected function definition in lossless CST source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CstFunctionSpan {
    /// Function identifier name.
    pub name: String,
    /// Full byte range of the function definition node.
    pub range: Range<usize>,
    /// Start line (0-indexed).
    pub start_line: usize,
    /// End line (0-indexed, inclusive).
    pub end_line: usize,
}

/// Byte span and normalized text of a pure expression node extracted from CST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CstExprSpan {
    /// Exact original source slice at `range`.
    pub raw_text: String,
    /// Canonical `KernelLang` S-expression form produced by [`normalize_kernel_expr_input`].
    pub normalized_sexpr: String,
    /// Exact byte range in the original source text.
    pub range: Range<usize>,
    /// Tree-sitter CST node kind (e.g., `"binary_operator"`, `"binary_expression"`).
    pub node_kind: String,
    /// Loop nesting depth surrounding this expression (`0` = outside loops).
    pub loop_depth: usize,
}

/// Returns `true` when `lang` is backed by a compiled tree-sitter CST parser.
#[must_use]
pub const fn has_cst_parser(lang: AegraphLang) -> bool {
    matches!(
        lang,
        AegraphLang::Python
            | AegraphLang::Rust
            | AegraphLang::C
            | AegraphLang::Cpp
            | AegraphLang::Cuda
    )
}

/// Extracts top-level and method function names using lossless CST traversal.
/// Returns `None` for languages without a compiled CST grammar (`Go`).
#[must_use]
pub fn cst_detect_function_names(source: &str, lang: AegraphLang) -> Option<Vec<String>> {
    match lang {
        AegraphLang::Python => Some(collect_fn_names(&Python.ast_grep(source), lang)),
        AegraphLang::Rust => Some(collect_fn_names(&Rust.ast_grep(source), lang)),
        AegraphLang::C | AegraphLang::Cpp => Some(collect_fn_names(&Cpp.ast_grep(source), lang)),
        AegraphLang::Cuda => Some(collect_fn_names(&CudaLang.ast_grep(source), lang)),
        AegraphLang::Go => None,
    }
}

/// Locates the exact CST span for function `name` in `source`.
#[must_use]
pub fn cst_find_function_span(
    source: &str,
    name: &str,
    lang: AegraphLang,
) -> Option<CstFunctionSpan> {
    match lang {
        AegraphLang::Python => find_fn_span(&Python.ast_grep(source), name, lang),
        AegraphLang::Rust => find_fn_span(&Rust.ast_grep(source), name, lang),
        AegraphLang::C | AegraphLang::Cpp => find_fn_span(&Cpp.ast_grep(source), name, lang),
        AegraphLang::Cuda => find_fn_span(&CudaLang.ast_grep(source), name, lang),
        AegraphLang::Go => None,
    }
}

/// Extracts all pure `KernelLang`-parseable expression nodes inside `source` along with their
/// exact byte ranges and surrounding loop nesting depth.
#[must_use]
pub fn cst_extract_expr_nodes(source: &str, lang: AegraphLang) -> Option<Vec<CstExprSpan>> {
    match lang {
        AegraphLang::Python => Some(collect_expr_spans(&Python.ast_grep(source), lang)),
        AegraphLang::Rust => Some(collect_expr_spans(&Rust.ast_grep(source), lang)),
        AegraphLang::C | AegraphLang::Cpp => Some(collect_expr_spans(&Cpp.ast_grep(source), lang)),
        AegraphLang::Cuda => Some(collect_expr_spans(&CudaLang.ast_grep(source), lang)),
        AegraphLang::Go => None,
    }
}

/// Losslessly splices `egglog`-rewritten expressions back into `source` using exact CST node
/// boundaries. Matches both verbatim source text AND canonical S-expression equivalence so
/// parenthesized or whitespace-variant occurrences inside nested calls/returns are rewritten
/// safely without touching strings, comments, or unrelated formatting.
#[must_use]
pub fn cst_splice_expressions(
    source: &str,
    rewrites: &[(String, String)],
    lang: AegraphLang,
) -> (String, usize) {
    if rewrites.is_empty() {
        return (source.to_owned(), 0);
    }
    let mut by_raw: BTreeMap<&str, &str> = BTreeMap::new();
    let mut by_sexpr: BTreeMap<String, &str> = BTreeMap::new();
    for (orig, rep) in rewrites {
        if orig.is_empty() || rep.is_empty() || orig == rep {
            continue;
        }
        by_raw.insert(orig.trim(), rep.as_str());
        if let Ok(sexpr) = normalize_kernel_expr_input_for_lang(orig, lang) {
            by_sexpr.insert(sexpr, rep.as_str());
        }
    }
    if by_raw.is_empty() && by_sexpr.is_empty() {
        return (source.to_owned(), 0);
    }
    let Some(spans) = cst_extract_expr_nodes(source, lang) else {
        return (source.to_owned(), 0);
    };
    let mut edits: Vec<(Range<usize>, String)> = Vec::new();
    // Prefer outermost matching node by ordering start ascending, span length descending.
    let mut ordered = spans;
    ordered.sort_by(|a, b| {
        a.range
            .start
            .cmp(&b.range.start)
            .then_with(|| b.range.len().cmp(&a.range.len()))
    });
    let mut covered_end = 0usize;
    for span in ordered {
        if span.range.start < covered_end {
            continue;
        }
        let raw_trim = span.raw_text.trim();
        let rep = by_raw
            .get(raw_trim)
            .copied()
            .or_else(|| by_sexpr.get(&span.normalized_sexpr).copied());
        if let Some(replacement) = rep
            && replacement != raw_trim
            && span.range.end <= source.len()
        {
            edits.push((span.range.clone(), replacement.to_owned()));
            covered_end = span.range.end;
        }
    }
    if edits.is_empty() {
        return (source.to_owned(), 0);
    }
    let count = edits.len();
    let mut out = source.to_owned();
    // Apply edits from back to front so earlier byte offsets remain exact.
    edits.sort_by_key(|a| std::cmp::Reverse(a.0.start));
    for (range, replacement) in edits {
        out.replace_range(range, &replacement);
    }
    (out, count)
}

fn collect_fn_names<L: LanguageExt>(grep: &AstGrep<StrDoc<L>>, lang: AegraphLang) -> Vec<String> {
    let mut names = Vec::new();
    let mut seen = BTreeSet::new();
    walk_nodes(grep.root(), &mut |node| {
        if let Some(name) = extract_node_fn_name(&node, lang)
            && seen.insert(name.clone())
        {
            names.push(name);
        }
    });
    names
}

fn find_fn_span<L: LanguageExt>(
    grep: &AstGrep<StrDoc<L>>,
    target: &str,
    lang: AegraphLang,
) -> Option<CstFunctionSpan> {
    let mut found = None;
    walk_nodes(grep.root(), &mut |node| {
        if found.is_some() {
            return;
        }
        if let Some(name) = extract_node_fn_name(&node, lang)
            && name == target
        {
            found = Some(CstFunctionSpan {
                name,
                range: node.range(),
                start_line: node.start_pos().line(),
                end_line: node.end_pos().line(),
            });
        }
    });
    found
}

fn extract_node_fn_name<L: LanguageExt>(
    node: &Node<'_, StrDoc<L>>,
    lang: AegraphLang,
) -> Option<String> {
    let kind = node.kind();
    let is_fn = match lang {
        AegraphLang::Python => kind == "function_definition",
        AegraphLang::Rust => kind == "function_item",
        AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda => kind == "function_definition",
        AegraphLang::Go => false,
    };
    if !is_fn {
        return None;
    }
    if let Some(name_node) = node.field("name") {
        let txt = name_node.text().trim().to_owned();
        return (!txt.is_empty()).then_some(txt);
    }
    // C/C++/CUDA wrap the function name inside `declarator` (possibly pointer/qualified).
    let mut cur = node.field("declarator")?;
    for _ in 0..8 {
        if let Some(inner) = cur.field("declarator") {
            let k = inner.kind();
            if k == "identifier" || k == "field_identifier" {
                return Some(inner.text().trim().to_owned());
            }
            if k == "qualified_identifier" {
                let txt = inner.text();
                return txt.rsplit("::").next().map(|s| s.trim().to_owned());
            }
            cur = inner;
            continue;
        }
        if let Some(name_field) = cur.field("name") {
            return Some(name_field.text().trim().to_owned());
        }
        break;
    }
    None
}

fn collect_expr_spans<L: LanguageExt>(
    grep: &AstGrep<StrDoc<L>>,
    lang: AegraphLang,
) -> Vec<CstExprSpan> {
    let mut out = Vec::new();
    walk_expr_nodes(grep.root(), lang, 0, &mut out);
    out
}

fn walk_nodes<L: LanguageExt, F: FnMut(Node<'_, StrDoc<L>>)>(node: Node<'_, StrDoc<L>>, f: &mut F) {
    f(node.clone());
    for child in node.children() {
        walk_nodes(child, f);
    }
}

fn walk_expr_nodes<L: LanguageExt>(
    node: Node<'_, StrDoc<L>>,
    lang: AegraphLang,
    loop_depth: usize,
    out: &mut Vec<CstExprSpan>,
) {
    let kind = node.kind();
    let is_loop = matches!(
        kind.as_ref(),
        "for_statement"
            | "while_statement"
            | "for_expression"
            | "while_expression"
            | "loop_expression"
            | "for_range_loop"
            | "do_statement"
    );
    let next_depth = loop_depth + usize::from(is_loop);
    let is_candidate = match lang {
        AegraphLang::Python => matches!(
            kind.as_ref(),
            "binary_operator" | "unary_operator" | "parenthesized_expression" | "call"
        ),
        AegraphLang::Rust => matches!(
            kind.as_ref(),
            "binary_expression"
                | "unary_expression"
                | "parenthesized_expression"
                | "call_expression"
                | "method_call_expression"
        ),
        AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda => matches!(
            kind.as_ref(),
            "binary_expression"
                | "unary_expression"
                | "parenthesized_expression"
                | "call_expression"
        ),
        AegraphLang::Go => false,
    };
    if is_candidate {
        let raw = node.text().into_owned();
        let trimmed = raw.trim();
        let has_op_or_bit_call = trimmed.contains(['+', '-', '*', '/', '%', '&', '|', '^', '~'])
            || trimmed.contains("<<")
            || trimmed.contains(">>")
            || trimmed.contains(".bit_")
            || trimmed.contains(".count_ones()")
            || trimmed.contains(".trailing_zeros()")
            || trimmed.contains("popcnt(")
            || trimmed.contains("tzcnt(")
            || trimmed.contains("lsb_index_plus1(");
        let forbidden = trimmed.contains(['"', '\'', '[', '{', ';', '\n'])
            || (lang == AegraphLang::Rust
                && (trimmed.contains("wrapping_") || trimmed.contains("saturating_")));
        if has_op_or_bit_call
            && !forbidden
            && let Ok(normalized_sexpr) = normalize_kernel_expr_input_for_lang(trimmed, lang)
        {
            out.push(CstExprSpan {
                raw_text: raw,
                normalized_sexpr,
                range: node.range(),
                node_kind: kind.into_owned(),
                loop_depth,
            });
        }
    }
    for child in node.children() {
        walk_expr_nodes(child, lang, next_depth, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_cuda_language_parses_kernel_and_splices_losslessly() {
        let cuda_src = r#"
// keep comment verbatim
__global__ void mask_kernel(unsigned long long* out, unsigned long long a, unsigned long long b) {
    unsigned long long x = (a | b) ^ b; // preserve trailing comment
    out[0] = x;
}
"#;
        let names = cst_detect_function_names(cuda_src, AegraphLang::Cuda).expect("cuda cst");
        assert_eq!(names, vec!["mask_kernel"]);
        let span =
            cst_find_function_span(cuda_src, "mask_kernel", AegraphLang::Cuda).expect("cuda span");
        assert_eq!(span.name, "mask_kernel");

        let (spliced, count) = cst_splice_expressions(
            cuda_src,
            &[("(a | b) ^ b".to_owned(), "(a & (~b))".to_owned())],
            AegraphLang::Cuda,
        );
        assert_eq!(count, 1);
        assert!(spliced.contains("(a & (~b))"));
        assert!(spliced.contains("// keep comment verbatim"));
        assert!(spliced.contains("// preserve trailing comment"));
    }

    #[test]
    fn python_cst_splice_handles_nested_expr_and_skips_strings() {
        let src = "\
def f(a, b):
    s = \"(a | b) ^ b\"  # literal must never change
    return 1 + ((a | b) ^ b)
";
        let (spliced, count) = cst_splice_expressions(
            src,
            &[("((a | b) ^ b)".to_owned(), "(a & (~b))".to_owned())],
            AegraphLang::Python,
        );
        assert_eq!(count, 1);
        assert!(spliced.contains("s = \"(a | b) ^ b\""));
        assert!(spliced.contains("return 1 + (a & (~b))"));
    }
}
