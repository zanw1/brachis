//! Lexical, comment, indentation, brace, string-scanning, and rewrite helpers
//! for [`super::aegraph`].

use std::collections::BTreeSet;

use super::SsaStmt;

pub(super) const KW: &str =
    " if else elif for while return and or not in True False None let mut fn loop ";
pub(super) const OPS: &str = "+ - * // % & | ^ ~ << >>";

const NON_I64_INT_TYPES: &[&str] = &[
    "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i128", "isize",
];
const PY_PURE_FREE_FNS: &[&str] = &["abs", "min", "max", "int", "bool", "len"];
const PY_PURE_METHODS: &[&str] = &["bit_length", "bit_count"];
const RS_PURE_METHODS: &[&str] = &[
    "count_ones",
    "trailing_zeros",
    "leading_zeros",
    "unsigned_abs",
    "wrapping_add",
    "wrapping_sub",
    "wrapping_mul",
    "wrapping_neg",
    "saturating_add",
    "saturating_sub",
    "min",
    "max",
    "abs",
    "abs_diff",
];
const PY_SIZED_CTORS: &[&str] = &[
    "list(",
    "tuple(",
    "dict(",
    "set(",
    "frozenset(",
    "bytes(",
    "bytearray(",
    "range(",
    "str(",
];

/// Finds the header closing line index of a Python `def` statement by tracking
/// `()[]{}` nesting depth outside strings and `#` comments, matching a trailing
/// `:` only when `depth == 0`.
#[must_use]
pub(super) fn find_py_header_end(lines: &[&str], start: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut triple_quote: Option<u8> = None;
    for (idx, line) in lines.iter().enumerate().skip(start) {
        let bytes = line.as_bytes();
        let mut i = 0usize;
        let mut last_code_byte: Option<u8> = None;
        while i < bytes.len() {
            if let Some(q) = triple_quote {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes.get(i..i + 3) == Some(&[q, q, q]) {
                    triple_quote = None;
                    last_code_byte = Some(q);
                    i += 3;
                    continue;
                }
                i += 1;
                continue;
            }
            let c = bytes[i];
            if c == b'#' {
                break;
            }
            if (c == b'"' || c == b'\'') && bytes.get(i..i + 3) == Some(&[c, c, c]) {
                triple_quote = Some(c);
                last_code_byte = Some(c);
                i += 3;
                continue;
            }
            if let Some(end) = scan_string_end(bytes, i, true) {
                last_code_byte = Some(c);
                i = end;
                continue;
            }
            match c {
                b'(' | b'[' | b'{' => {
                    depth += 1;
                    last_code_byte = Some(c);
                }
                b')' | b']' | b'}' => {
                    depth = depth.saturating_sub(1);
                    last_code_byte = Some(c);
                }
                b' ' | b'\t' | b'\r' => {}
                other => last_code_byte = Some(other),
            }
            i += 1;
        }
        if triple_quote.is_none() && depth == 0 && last_code_byte == Some(b':') {
            return Some(idx);
        }
    }
    None
}

/// Returns the exclusive end index of a leading Python docstring in `preheader`,
/// preserving `__doc__` placement before `LOAD_FAST_CHECK` zero-initializations.
#[must_use]
pub(super) fn leading_py_docstring_end(pre: &[SsaStmt]) -> usize {
    let mut i = 0usize;
    while i < pre.len() && pre[i].text.trim_start().starts_with('#') {
        i += 1;
    }
    let Some(first) = pre.get(i) else {
        return 0;
    };
    if first.target.is_some() || first.assign_op.is_some() {
        return 0;
    }
    let t = first.text.trim();
    let stripped = t
        .strip_prefix("r\"")
        .map(|_| &t[1..])
        .or_else(|| t.strip_prefix("R\"").map(|_| &t[1..]))
        .or_else(|| t.strip_prefix("u\"").map(|_| &t[1..]))
        .or_else(|| t.strip_prefix("U\"").map(|_| &t[1..]))
        .or_else(|| t.strip_prefix("r'").map(|_| &t[1..]))
        .or_else(|| t.strip_prefix("R'").map(|_| &t[1..]))
        .or_else(|| t.strip_prefix("u'").map(|_| &t[1..]))
        .or_else(|| t.strip_prefix("U'").map(|_| &t[1..]))
        .unwrap_or(t);
    for delim in ["\"\"\"", "'''"] {
        if let Some(after_open) = stripped.strip_prefix(delim) {
            let code_after = split_code_and_comment(after_open, true).0;
            if code_after.contains(delim) {
                return i + 1;
            }
            for (j, st) in pre.iter().enumerate().skip(i + 1) {
                if st.text.contains(delim) {
                    return j + 1;
                }
            }
            return pre.len();
        }
    }
    for delim in ['"', '\''] {
        if stripped.starts_with(delim) {
            let bytes = stripped.as_bytes();
            if let Some(end) = scan_string_end(bytes, 0, true) {
                let tail = split_code_and_comment(&stripped[end..], true).0.trim();
                if tail.is_empty() {
                    return i + 1;
                }
            }
        }
    }
    0
}

pub(super) fn is_stub_comment(text: &str, cmt: &str) -> bool {
    text.starts_with(cmt) || (cmt == "#" && text.starts_with("pass  #"))
}

pub(super) fn push_unique(out: &mut Vec<String>, item: String) {
    if !out.contains(&item) {
        out.push(item);
    }
}

pub(super) fn extract_loop_vars(tr: &str) -> Vec<String> {
    tr.strip_prefix("for ")
        .and_then(|r| r.split_once(" in "))
        .map_or_else(Vec::new, |(l, _)| extract_pattern_idents(l))
}

/// Extracts all bound variable identifiers from a Python or Rust `for` pattern, handling
/// arbitrarily nested references, tuples, slices, and struct destructuring (e.g. `&(mk, _c)`).
pub(super) fn extract_pattern_idents(pattern: &str) -> Vec<String> {
    const PAT_SKIP: &[&str] = &[
        "ref", "mut", "Some", "None", "Ok", "Err", "true", "false", "True", "False", "_",
    ];
    let bytes = pattern.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(end) = scan_string_end(bytes, i, true) {
            i = end;
            continue;
        }
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            let tok = &pattern[start..i];
            let mut look = i;
            while look < bytes.len() && bytes[look].is_ascii_whitespace() {
                look += 1;
            }
            // Skip struct/enum path names (`Item { ... }`), tuple-variant constructors (`Pair(...)`),
            // and field labels preceding `:` (`cost: c` binds `c`, not `cost`).
            let next_b = bytes.get(look).copied();
            let is_type_or_label = matches!(next_b, Some(b'{' | b'('))
                || (next_b == Some(b':') && bytes.get(look + 1) != Some(&b':'))
                || (next_b == Some(b':') && bytes.get(look + 1) == Some(&b':'));
            if !is_type_or_label && !PAT_SKIP.contains(&tok) && is_ident(tok) {
                push_unique(&mut out, tok.to_owned());
            }
            continue;
        }
        let ch = pattern[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
    }
    out
}

pub(super) fn split_top_level_type(lhs: &str) -> (&str, Option<&str>) {
    let mut depth = 0usize;
    for (i, ch) in lhs.char_indices() {
        match ch {
            '(' | '[' | '<' => depth += 1,
            ')' | ']' | '>' => depth = depth.saturating_sub(1),
            ':' if depth == 0 => {
                let name = lhs[..i].trim();
                let ty = lhs[i + 1..].trim();
                return (name, (!ty.is_empty()).then_some(ty));
            }
            _ => {}
        }
    }
    (lhs.trim(), None)
}

pub(super) fn extract_inline_block_writes(inner: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in inner.split(';') {
        let t = part.trim();
        let s = t
            .strip_prefix("let mut ")
            .or_else(|| t.strip_prefix("let "))
            .unwrap_or(t);
        if let Some((raw_l, raw_r)) = s.split_once('=')
            && !raw_r.starts_with('=')
            && !raw_l.ends_with(['=', '!'])
        {
            let op = ["<<", ">>", "+", "-", "*", "/", "%", "&", "|", "^"]
                .into_iter()
                .find(|o| raw_l.ends_with(o));
            let lhs = op.map_or(raw_l, |o| &raw_l[..raw_l.len() - o.len()]).trim();
            let (name, _) = split_top_level_type(lhs);
            if is_ident(name) {
                push_unique(&mut out, name.to_owned());
            }
        }
    }
    out
}

pub(super) fn extract_unpack_targets(lhs: &str) -> Option<Vec<String>> {
    let trimmed = lhs.trim();
    if !(trimmed.contains(',') || trimmed.starts_with('(') || trimmed.starts_with('[')) {
        return None;
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let cleaned = part
            .trim()
            .trim_matches(['(', ')', '[', ']', ' '])
            .trim_start_matches(['*', '&', ' '])
            .trim_start_matches("mut ")
            .trim();
        if cleaned.is_empty() || !is_ident(cleaned) {
            return None;
        }
        push_unique(&mut out, cleaned.to_owned());
    }
    (!out.is_empty()).then_some(out)
}

pub(super) fn extract_mutated_base(lhs: &str) -> Option<String> {
    let trimmed = lhs.trim();
    let pos = trimmed.find(['[', '.'])?;
    let base = trimmed[..pos].trim();
    is_ident(base).then(|| base.to_owned())
}

pub(super) fn extract_with_targets(tr: &str) -> Vec<String> {
    let Some(rest) = tr.strip_prefix("with ") else {
        return Vec::new();
    };
    let body = rest.trim_end().trim_end_matches(':');
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in body.char_indices() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                extract_as_clause(&body[start..i], &mut out);
                start = i + 1;
            }
            _ => {}
        }
    }
    extract_as_clause(&body[start..], &mut out);
    out
}

fn extract_as_clause(clause: &str, out: &mut Vec<String>) {
    if let Some((_, target)) = clause.rsplit_once(" as ") {
        for n in parse_names(target) {
            push_unique(out, n);
        }
    }
}

pub(super) fn extract_comp_vars(tr: &str, is_py: bool) -> Vec<String> {
    let (b, mut out, mut i, mut depth) = (tr.as_bytes(), Vec::new(), 0usize, 0usize);
    while i < b.len() {
        if is_line_comment(b, i, is_py) {
            break;
        }
        if let Some(end) = scan_string_end(b, i, is_py) {
            i = end;
            continue;
        }
        match b[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            _ if depth > 0
                && tr[i..].starts_with("for ")
                && (i == 0 || !is_ident_byte(b[i - 1])) =>
            {
                let after_for = &tr[i + 4..];
                if let Some(in_pos) = find_comp_in(after_for) {
                    for n in parse_names(&after_for[..in_pos]) {
                        push_unique(&mut out, n);
                    }
                    i += 4 + in_pos + 4;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    out
}

fn find_comp_in(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
            }
            _ if depth == 0 && s[i..].starts_with(" in ") => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

pub(super) fn format_hoist_assign(
    is_py: bool,
    pad: &str,
    target: &str,
    rhs: &str,
    is_mut_decl: bool,
    var_type: Option<&str>,
) -> String {
    if is_py {
        format!("{pad}{target} = {rhs}")
    } else {
        let mut_kw = if is_mut_decl { "mut " } else { "" };
        let ty = var_type.map_or_else(String::new, |t| format!(": {t}"));
        format!("{pad}let {mut_kw}{target}{ty} = {rhs};")
    }
}

#[inline]
pub(super) const fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

pub(super) fn repl_body(
    body: &mut [SsaStmt],
    ndl: &str,
    rep: &str,
    cmt: &str,
    is_py: bool,
) -> usize {
    body.iter_mut()
        .filter(|s| !is_stub_comment(&s.text, cmt))
        .map(|s| {
            let (updated, hits) = replace_code_boundary(&s.text, ndl, rep, is_py);
            if hits > 0 {
                s.text = updated;
            }
            hits
        })
        .sum()
}

fn is_line_comment(b: &[u8], i: usize, is_py: bool) -> bool {
    (is_py && b[i] == b'#') || (!is_py && b[i] == b'/' && b.get(i + 1) == Some(&b'/'))
}

/// If `b[i]` starts a string (or Rust char) literal, returns the exclusive end index after it.
fn scan_string_end(b: &[u8], i: usize, is_py: bool) -> Option<usize> {
    let q = b[i];
    if q != b'"' && !(is_py && q == b'\'') && !(!is_py && is_rust_char_lit(b, i)) {
        return None;
    }
    let mut j = i + 1;
    while j < b.len() {
        if b[j] == b'\\' && j + 1 < b.len() {
            j += 2;
            continue;
        }
        if b[j] == q {
            return Some(j + 1);
        }
        j += 1;
    }
    Some(b.len())
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub(super) fn count_code_boundary(text: &str, needle: &str, is_py: bool) -> usize {
    replace_code_boundary(text, needle, needle, is_py).1
}

/// Replaces `needle` with `replacement` strictly outside strings and comments and on identifier
/// boundaries (rejecting a preceding `[A-Za-z0-9_.]` when `needle` starts with an identifier char,
/// and a trailing `[A-Za-z0-9_]` when `needle` ends with an identifier char).
fn replace_code_boundary(
    text: &str,
    needle: &str,
    replacement: &str,
    is_py: bool,
) -> (String, usize) {
    if needle.is_empty() {
        return (text.to_owned(), 0);
    }
    let (b, nb) = (text.as_bytes(), needle.as_bytes());
    let (check_prev, check_next) = (is_ident_byte(nb[0]), is_ident_byte(nb[nb.len() - 1]));
    let (mut out, mut hits, mut i) = (String::with_capacity(text.len()), 0usize, 0usize);
    while i < b.len() {
        if is_line_comment(b, i, is_py) {
            out.push_str(&text[i..]);
            break;
        }
        if let Some(end) = scan_string_end(b, i, is_py) {
            out.push_str(&text[i..end]);
            i = end;
            continue;
        }
        if text[i..].starts_with(needle) {
            let prev_ok = !check_prev || i == 0 || !(is_ident_byte(b[i - 1]) || b[i - 1] == b'.');
            let after = i + needle.len();
            let next_ok = !check_next || after >= b.len() || !is_ident_byte(b[after]);
            if prev_ok && next_ok {
                out.push_str(replacement);
                hits += 1;
                i = after;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, hits)
}

fn is_rust_char_lit(b: &[u8], i: usize) -> bool {
    b[i] == b'\''
        && ((i + 2 < b.len() && b[i + 2] == b'\'')
            || (i + 3 < b.len() && b[i + 1] == b'\\' && b[i + 3] == b'\''))
}

pub(super) fn split_code_and_comment(text: &str, is_py: bool) -> (&str, &str) {
    let (b, mut i) = (text.as_bytes(), 0usize);
    while i < b.len() {
        if is_line_comment(b, i, is_py) {
            return (&text[..i], &text[i..]);
        }
        if let Some(end) = scan_string_end(b, i, is_py) {
            i = end;
            continue;
        }
        i += 1;
    }
    (text, "")
}

pub(super) fn parse_names(raw: &str) -> Vec<String> {
    raw.split(',')
        .filter_map(|p| {
            let n = p
                .split('=')
                .next()?
                .split(':')
                .next()?
                .trim()
                .trim_matches(['(', ')', '[', ']', ' '])
                .trim_start_matches(['*', '&', ' '])
                .trim_start_matches("mut ");
            (is_ident(n) && n != "self").then(|| n.into())
        })
        .collect()
}

pub(super) fn receivers(body: &[SsaStmt], is_py: bool) -> Vec<(String, String)> {
    const MS: &str = "append extend pop clear insert remove add push get";
    let (mut seen, mut out) = (BTreeSet::new(), Vec::new());
    for s in body {
        let code = split_code_and_comment(&s.text, is_py).0;
        let (b, mut i) = (code.as_bytes(), 0usize);
        while i < b.len() {
            if let Some(end) = scan_string_end(b, i, is_py) {
                i = end;
                continue;
            }
            if b[i] == b'.' {
                let tail = &code[i + 1..];
                if let Some(m) = MS
                    .split(' ')
                    .find(|m| tail.starts_with(m) && tail.as_bytes().get(m.len()) == Some(&b'('))
                {
                    let mut start = i;
                    while start > 0 && is_ident_byte(b[start - 1]) {
                        start -= 1;
                    }
                    let obj = &code[start..i];
                    if (start == 0 || b[start - 1] != b'.')
                        && is_ident(obj)
                        && seen.insert((obj.to_owned(), m.to_owned()))
                    {
                        out.push((obj.to_owned(), m.to_owned()));
                    }
                }
            }
            i += 1;
        }
    }
    out
}

pub(super) fn inv_subexprs(
    body: &[SsaStmt],
    is_py: bool,
    var: &BTreeSet<String>,
    mutd: &BTreeSet<String>,
) -> Vec<(String, f64)> {
    let (mut seen, mut out) = (BTreeSet::new(), Vec::new());
    if !is_py {
        return out;
    }
    for s in body {
        if s.in_cond || s.loop_depth >= 2 || is_stub_comment(&s.text, "#") {
            continue;
        }
        let code = split_code_and_comment(&s.text, true).0;
        let b = code.as_bytes();
        let mut i = 0usize;
        while i < b.len() {
            if let Some(end) = scan_string_end(b, i, true) {
                i = end;
                continue;
            }
            if code[i..].starts_with("len(")
                && (i == 0 || !(is_ident_byte(b[i - 1]) || b[i - 1] == b'.'))
                && let Some(cl) = find_matching_paren(b, i + 3, true)
            {
                let a = code[i + 4..cl].trim();
                let pat = format!("len({a})");
                if is_ident(a) && !var.contains(a) && !mutd.contains(a) && seen.insert(pat.clone())
                {
                    out.push((pat, 12.0));
                }
                i = cl + 1;
                continue;
            }
            let ch = code[i..].chars().next().unwrap_or(' ');
            i += ch.len_utf8();
        }
    }
    out
}

fn is_extractable_pure_expr(raw: &str, is_py: bool) -> bool {
    let t = split_code_and_comment(raw, is_py).0.trim();
    if t.is_empty()
        || is_atom(t)
        || t.contains(['[', '"', '\'', '{', '}', ';', ','])
        || t.contains("len(")
        || t.contains("range(")
    {
        return false;
    }
    let has_op = OPS.split(' ').any(|o| t.contains(o))
        || (!is_py && t.contains('/'))
        || t.contains(".bit_")
        || t.contains(".count_ones()")
        || t.contains(".trailing_zeros()");
    let py_methods_ok = !is_py
        || t.split('.')
            .skip(1)
            .all(|p| p.starts_with("bit_count()") || p.starts_with("bit_length()"));
    has_op && py_methods_ok && crate::eqsat::normalize_kernel_expr_input(t).is_ok()
}

fn extract_expr_from_line(line: &str, is_py: bool) -> Option<String> {
    let code = split_code_and_comment(line, is_py)
        .0
        .trim()
        .strip_suffix(';')
        .filter(|_| !is_py)
        .unwrap_or_else(|| split_code_and_comment(line, is_py).0.trim())
        .trim();
    if let Some(ret) = code.strip_prefix("return ") {
        let e = ret.trim();
        return is_extractable_pure_expr(e, is_py).then(|| e.to_owned());
    }
    if !is_py
        && code != "}"
        && !code.contains('=')
        && !code.starts_with("let ")
        && is_extractable_pure_expr(code, false)
    {
        return Some(code.to_owned());
    }
    None
}

pub(super) fn extract_exprs(
    pre: &[SsaStmt],
    body: &[SsaStmt],
    footer_lines: &[String],
    is_py: bool,
) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for s in body.iter().chain(pre) {
        if s.target.is_some() {
            let expr = split_code_and_comment(&s.text, is_py).0.trim();
            if is_extractable_pure_expr(expr, is_py) && seen.insert(expr.to_owned()) {
                out.push(expr.to_owned());
            }
        } else if let Some(expr) = extract_expr_from_line(&s.text, is_py)
            && seen.insert(expr.clone())
        {
            out.push(expr);
        }
    }
    for line in footer_lines {
        if let Some(expr) = extract_expr_from_line(line, is_py)
            && seen.insert(expr.clone())
        {
            out.push(expr);
        }
    }
    out
}

pub(super) fn apply_expr_rewrites_to_stmts(
    stmts: &mut [SsaStmt],
    rewrites: &[(String, String)],
    is_py: bool,
) {
    let cmt = if is_py { "#" } else { "//" };
    for s in stmts {
        if is_stub_comment(&s.text, cmt) {
            continue;
        }
        if s.target.is_some() && s.assign_op.is_none() {
            let (code, comment) = split_code_and_comment(&s.text, is_py);
            if let Some((_, rep)) = rewrites.iter().find(|(orig, _)| orig == code.trim()) {
                s.text = if comment.is_empty() {
                    rep.clone()
                } else {
                    format!("{rep}  {comment}")
                };
            }
        } else {
            apply_expr_rewrites_to_line(&mut s.text, rewrites, is_py);
        }
    }
}

pub(super) fn apply_expr_rewrites_to_lines(
    lines: &mut [String],
    rewrites: &[(String, String)],
    is_py: bool,
) {
    lines
        .iter_mut()
        .for_each(|line| apply_expr_rewrites_to_line(line, rewrites, is_py));
}

fn apply_expr_rewrites_to_line(line: &mut String, rewrites: &[(String, String)], is_py: bool) {
    let (code, comment) = split_code_and_comment(line, is_py);
    let pad = &code[..code.len() - code.trim_start().len()];
    let trimmed = code.trim();
    let semi = if !is_py && trimmed.ends_with(';') {
        ";"
    } else {
        ""
    };
    let core = trimmed
        .strip_suffix(';')
        .filter(|_| !is_py)
        .unwrap_or(trimmed)
        .trim();
    let find_rep = |e: &str| rewrites.iter().find(|(orig, _)| orig == e).map(|(_, r)| r);
    let rebuilt = if let Some(ret) = core.strip_prefix("return ") {
        find_rep(ret.trim()).map(|rep| format!("{pad}return {rep}{semi}"))
    } else if let Some((lhs, rhs)) = split_simple_assign(core) {
        find_rep(rhs).map(|rep| format!("{pad}{lhs} = {rep}{semi}"))
    } else if !is_py {
        find_rep(core).map(|rep| format!("{pad}{rep}{semi}"))
    } else {
        None
    };
    if let Some(new_code) = rebuilt {
        *line = if comment.is_empty() {
            new_code
        } else {
            format!("{new_code}  {comment}")
        };
    }
}

fn split_simple_assign(core: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = core.split_once('=')?;
    (!rhs.starts_with('=') && !lhs.ends_with(['=', '!'])).then(|| (lhs.trim_end(), rhs.trim()))
}

pub(super) fn render_stmt(s: &SsaStmt, is_py: bool) -> String {
    let pad = " ".repeat(s.indent);
    let opens_block = !is_py
        && split_code_and_comment(&s.text, false)
            .0
            .trim_end()
            .ends_with('{');
    let semi = if opens_block { "" } else { ";" };
    match (&s.target, &s.assign_op, is_py) {
        (Some(t), Some(op), true) => format!("{pad}{t} {op} {}", s.text),
        (Some(t), Some(op), false) => format!("{pad}{t} {op} {}{semi}", s.text),
        (Some(t), None, true) => format!("{pad}{t} = {}", s.text),
        (Some(t), None, false) if s.is_let_decl => {
            let mut_kw = if s.is_mut_decl { "mut " } else { "" };
            let ty = s
                .var_type
                .as_deref()
                .map_or_else(String::new, |ty| format!(": {ty}"));
            format!("{pad}let {mut_kw}{t}{ty} = {}{semi}", s.text)
        }
        (Some(t), None, false) => format!("{pad}{t} = {}{semi}", s.text),
        _ => format!("{pad}{}", s.text),
    }
}

pub(super) fn walk_idents(
    text: &str,
    repl: Option<(&str, &str)>,
    is_py: bool,
) -> (String, BTreeSet<String>) {
    let (mut out, mut set, b, mut i) = (String::new(), BTreeSet::new(), text.as_bytes(), 0);
    while i < b.len() {
        if is_line_comment(b, i, is_py) {
            out.push_str(&text[i..]);
            break;
        }
        if let Some(end) = scan_string_end(b, i, is_py) {
            out.push_str(&text[i..end]);
            i = end;
            continue;
        }
        if !(b[i].is_ascii_alphabetic() || b[i] == b'_') {
            let ch = text[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let s = i;
        while i < b.len() && is_ident_byte(b[i]) {
            i += 1;
        }
        let (tok, attr) = (&text[s..i], s > 0 && b[s - 1] == b'.');
        if !attr && is_ident(tok) {
            set.insert(tok.into());
        }
        out.push_str(
            repl.filter(|(k, _)| !attr && tok == *k)
                .map_or(tok, |(_, v)| v),
        );
    }
    (out, set)
}

pub(super) fn is_trap_free(expr: &str, is_py: bool) -> bool {
    crate::eqsat::ir::is_trap_free_int_expr(expr, is_py, is_ident)
}

/// Returns the byte index of the closing delimiter matching `b[open_idx] == open_ch`,
/// skipping strings, Python triple-quoted literals, and line comments.
pub(super) fn find_matching_delim(
    b: &[u8],
    open_idx: usize,
    open_ch: u8,
    close_ch: u8,
    is_py: bool,
) -> Option<usize> {
    if b.get(open_idx) != Some(&open_ch) {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < b.len() {
        if is_line_comment(b, i, is_py) {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if is_py && (b[i] == b'"' || b[i] == b'\'') && b.get(i..i + 3) == Some(&[b[i], b[i], b[i]])
        {
            let q = b[i];
            i += 3;
            while i < b.len() {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 2;
                    continue;
                }
                if b.get(i..i + 3) == Some(&[q, q, q]) {
                    i += 3;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if let Some(end) = scan_string_end(b, i, is_py) {
            i = end;
            continue;
        }
        if b[i] == open_ch {
            depth += 1;
        } else if b[i] == close_ch {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Returns the byte index of the `)` matching `b[open_idx] == b'('`.
pub(super) fn find_matching_paren(b: &[u8], open_idx: usize, is_py: bool) -> Option<usize> {
    find_matching_delim(b, open_idx, b'(', b')', is_py)
}

fn has_python_fstring_prefix(b: &[u8], quote_idx: usize) -> bool {
    let mut start = quote_idx;
    while start > 0 && is_ident_byte(b[start - 1]) {
        start -= 1;
    }
    if start == quote_idx || (start > 0 && b[start - 1] == b'.') {
        return false;
    }
    let prefix = &b[start..quote_idx];
    prefix
        .iter()
        .all(|c| matches!(c.to_ascii_lowercase(), b'f' | b'r' | b'b' | b'u'))
        && prefix.iter().any(|c| c.eq_ignore_ascii_case(&b'f'))
}

/// Returns `true` when `code` is syntactically referentially transparent:
/// rejects container allocations, comprehensions, `{`/`}` blocks/dicts/sets,
/// `yield`/`await`/`lambda`/`:=`/`;`, f-strings, subscripts of mutated/killed
/// or complex bases, and any call outside the pure builtin/method allowlist.
pub(super) fn is_referentially_transparent_expr(
    code: &str,
    is_py: bool,
    mutated_or_killed: &BTreeSet<String>,
) -> bool {
    let b = code.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if is_line_comment(b, i, is_py) {
            break;
        }
        if is_py && (b[i] == b'"' || b[i] == b'\'') && has_python_fstring_prefix(b, i) {
            return false;
        }
        if let Some(end) = scan_string_end(b, i, is_py) {
            i = end;
            continue;
        }
        match b[i] {
            b'{' | b'}' | b';' => return false,
            b':' if b.get(i + 1) == Some(&b'=') => return false,
            b'[' => {
                let Some(prev_idx) = code[..i].trim_end().len().checked_sub(1) else {
                    return false;
                };
                if !is_ident_byte(b[prev_idx]) {
                    return false;
                }
                let mut start = prev_idx;
                while start > 0 && is_ident_byte(b[start - 1]) {
                    start -= 1;
                }
                if start > 0 && b[start - 1] == b'.' {
                    return false;
                }
                let base = &code[start..=prev_idx];
                if !is_ident(base) || mutated_or_killed.contains(base) {
                    return false;
                }
                i += 1;
                continue;
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < b.len() && is_ident_byte(b[i]) {
                    i += 1;
                }
                let tok = &code[start..i];
                let is_attr = code[..start].trim_end().ends_with('.');
                if !is_attr && matches!(tok, "yield" | "await" | "lambda") {
                    return false;
                }
                let ws_len = b[i..]
                    .iter()
                    .take_while(|c| c.is_ascii_whitespace())
                    .count();
                let open_idx = i + ws_len;
                if b.get(open_idx) == Some(&b'(') {
                    if is_attr {
                        let allowed = if is_py {
                            PY_PURE_METHODS.contains(&tok)
                        } else {
                            RS_PURE_METHODS.contains(&tok)
                        };
                        if !allowed {
                            return false;
                        }
                    } else if is_py && matches!(tok, "and" | "or" | "not" | "if" | "else" | "in") {
                        // Python keyword followed by a parenthesized expression, not a call.
                    } else if is_py && PY_PURE_FREE_FNS.contains(&tok) {
                        if tok == "len" {
                            if mutated_or_killed.contains("len") {
                                return false;
                            }
                            let Some(close_idx) = find_matching_paren(b, open_idx, true) else {
                                return false;
                            };
                            let inner_ids =
                                walk_idents(&code[open_idx + 1..close_idx], None, true).1;
                            if inner_ids.iter().any(|id| mutated_or_killed.contains(id)) {
                                return false;
                            }
                        }
                    } else {
                        return false;
                    }
                }
                continue;
            }
            _ => {
                let ch = code[i..].chars().next().unwrap_or(' ');
                i += ch.len_utf8();
            }
        }
    }
    true
}

/// Returns the subset of Python collection methods guaranteed to exist when a variable is
/// unconditionally initialized to the given RHS literal or constructor expression.
#[must_use]
pub(super) fn py_known_receiver_methods(rhs: &str) -> &'static [&'static str] {
    let t = rhs.trim();
    let b = t.as_bytes();
    if b.is_empty() {
        return &[];
    }
    if b[0] == b'[' && find_matching_delim(b, 0, b'[', b']', true) == Some(b.len() - 1) {
        return &["append", "extend", "pop"];
    }
    if b[0] == b'{' && find_matching_delim(b, 0, b'{', b'}', true) == Some(b.len() - 1) {
        return if is_py_dict_body(&t[1..t.len() - 1]) {
            &["get", "pop"]
        } else {
            &["add", "pop"]
        };
    }
    if t.starts_with("list(") && find_matching_paren(b, 4, true) == Some(b.len() - 1) {
        return &["append", "extend", "pop"];
    }
    if t.starts_with("dict(") && find_matching_paren(b, 4, true) == Some(b.len() - 1) {
        return &["get", "pop"];
    }
    if t.starts_with("set(") && find_matching_paren(b, 3, true) == Some(b.len() - 1) {
        return &["add", "pop"];
    }
    &[]
}

fn is_py_dict_body(inner: &str) -> bool {
    let t = inner.trim();
    if t.is_empty() {
        return true;
    }
    let b = t.as_bytes();
    let (mut depth, mut i) = (0usize, 0usize);
    while i < b.len() {
        if is_line_comment(b, i, true) {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if (b[i] == b'"' || b[i] == b'\'') && b.get(i..i + 3) == Some(&[b[i], b[i], b[i]]) {
            let q = b[i];
            i += 3;
            while i < b.len() {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 2;
                    continue;
                }
                if b.get(i..i + 3) == Some(&[q, q, q]) {
                    i += 3;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if let Some(end) = scan_string_end(b, i, true) {
            i = end;
            continue;
        }
        match b[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b':' if depth == 0 => return true,
            b'*' if depth == 0 && b.get(i + 1) == Some(&b'*') => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

/// Returns `true` when a Python RHS expression unconditionally constructs a sized value
/// (`list`/`tuple`/`dict`/`set`/`frozenset`/`bytes`/`bytearray`/`range`/`str` call or literal).
pub(super) fn is_sized_py_literal_or_ctor(rhs: &str) -> bool {
    let t = rhs.trim();
    let b = t.as_bytes();
    if b.is_empty() {
        return false;
    }
    if (b[0] == b'"' || b[0] == b'\'') && scan_string_end(b, 0, true) == Some(b.len()) {
        return true;
    }
    if b[0] == b'[' {
        return find_matching_delim(b, 0, b'[', b']', true) == Some(b.len() - 1);
    }
    if b[0] == b'{' {
        return find_matching_delim(b, 0, b'{', b'}', true) == Some(b.len() - 1);
    }
    PY_SIZED_CTORS.iter().any(|pfx| {
        t.starts_with(pfx) && find_matching_paren(b, pfx.len() - 1, true) == Some(b.len() - 1)
    })
}

fn line_has_non_i64_int_type(line: &str) -> bool {
    let code = split_code_and_comment(line, false).0;
    let b = code.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if let Some(end) = scan_string_end(b, i, false) {
            i = end;
            continue;
        }
        if b[i].is_ascii_digit() {
            let start = i;
            while i < b.len() && is_ident_byte(b[i]) {
                i += 1;
            }
            let cleaned: String = code[start..i].chars().filter(|&c| c != '_').collect();
            if NON_I64_INT_TYPES.iter().any(|ty| cleaned.ends_with(ty)) {
                return true;
            }
            continue;
        }
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            while i < b.len() && is_ident_byte(b[i]) {
                i += 1;
            }
            if NON_I64_INT_TYPES.contains(&&code[start..i]) {
                return true;
            }
            continue;
        }
        let ch = code[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
    }
    false
}

/// Returns `true` when a Rust function header, body, preheader, footer, or `let` type
/// annotation references any non-`i64` integer primitive type outside strings and comments.
pub(super) fn rust_func_uses_non_i64_int(
    header_lines: &[String],
    pre: &[SsaStmt],
    body: &[SsaStmt],
    footer_lines: &[String],
) -> bool {
    header_lines
        .iter()
        .chain(footer_lines)
        .any(|l| line_has_non_i64_int_type(l))
        || pre.iter().chain(body).any(|s| {
            s.var_type.as_deref().is_some_and(line_has_non_i64_int_type)
                || line_has_non_i64_int_type(&s.text)
        })
}

pub(super) fn is_atom(e: &str) -> bool {
    let t = e.trim();
    if is_ident(t)
        || matches!(t, "true" | "false" | "True" | "False" | "None")
        || t.parse::<i128>().is_ok()
        || t.parse::<f64>().is_ok()
        || t.starts_with("0x")
        || t.starts_with("0X")
        || t.starts_with("0b")
        || t.starts_with("0B")
    {
        return true;
    }
    let Some(first) = t.as_bytes().first() else {
        return false;
    };
    if !first.is_ascii_digit() {
        return false;
    }
    let clean: String = t.chars().filter(|&c| c != '_').collect();
    for suffix in [
        "u128", "i128", "usize", "isize", "u64", "i64", "u32", "i32", "u16", "i16", "u8", "i8",
        "f64", "f32", "ULL", "ull", "LL", "ll", "UL", "ul", "U", "u", "L", "l",
    ] {
        if let Some(stem) = clean.strip_suffix(suffix) {
            return !stem.is_empty() && stem.bytes().all(|b| b.is_ascii_digit() || b == b'.');
        }
    }
    false
}

pub(super) fn is_ident(s: &str) -> bool {
    let mut cs = s.chars();
    cs.next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && cs.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !KW.contains(&format!(" {s} "))
}

pub(super) fn spaces(l: &str) -> usize {
    l.bytes().take_while(|&b| b == b' ').count()
}

pub(super) fn brace_delta_code(l: &str, is_py: bool) -> i32 {
    if is_py {
        return 0;
    }
    let (b, mut i, mut delta) = (split_code_and_comment(l, false).0.as_bytes(), 0usize, 0i32);
    while i < b.len() {
        if let Some(end) = scan_string_end(b, i, false) {
            i = end;
            continue;
        }
        delta += i32::from(b[i] == b'{') - i32::from(b[i] == b'}');
        i += 1;
    }
    delta
}
