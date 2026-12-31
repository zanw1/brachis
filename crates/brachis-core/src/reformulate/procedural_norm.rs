//! Procedural multi-line Python helper normalization into clean structural S-expressions
//! for [`super::VerifiedPrimitiveBank`].

use std::collections::BTreeMap;

use super::primitive_bank::{
    SExpr, assign_local, is_ident, is_numeric_literal, is_reserved_or_builtin,
};

/// Normalizes multi-line procedural Python helpers (loops, branches, indexing, augmented assignments)
/// into clean structural S-expressions free of raw punctuation tokens.
pub(super) fn normalize_procedural_sexpr(
    body_lines: &[String],
    params: &[String],
) -> Option<SExpr> {
    let mut locals: BTreeMap<String, String> = BTreeMap::new();
    let mut next_var = 0usize;
    for p in params {
        if !locals.contains_key(p) {
            locals.insert(p.clone(), format!("v{next_var}"));
            next_var += 1;
        }
    }
    let logical_lines = join_logical_python_lines(body_lines);
    let mut nodes = Vec::new();
    let mut in_triple_quote = false;
    for raw in &logical_lines {
        let line = strip_python_inline_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        let triple_count = line.matches("\"\"\"").count() + line.matches("'''").count();
        if in_triple_quote {
            if triple_count % 2 == 1 {
                in_triple_quote = false;
            }
            continue;
        }
        if line.starts_with("\"\"\"") || line.starts_with("'''") {
            if triple_count % 2 == 1 {
                in_triple_quote = true;
            }
            continue;
        }
        if line == "pass" {
            continue;
        }
        nodes.push(parse_procedural_stmt(line, &mut locals, &mut next_var)?);
    }
    match nodes.len() {
        0 => None,
        1 => Some(nodes.remove(0)),
        _ => Some(SExpr::List("seq".to_owned(), nodes)),
    }
}

fn join_logical_python_lines(lines: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut depth = 0i32;
    for line in lines {
        let clean = strip_python_inline_comment(line).trim();
        if clean.is_empty() {
            continue;
        }
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(clean);
        let mut quote: Option<char> = None;
        let mut escaped = false;
        for ch in clean.chars() {
            if escaped {
                escaped = false;
                continue;
            }
            if let Some(q) = quote {
                if ch == '\\' {
                    escaped = true;
                } else if ch == q {
                    quote = None;
                }
                continue;
            }
            match ch {
                '"' | '\'' => quote = Some(ch),
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                _ => {}
            }
        }
        if depth <= 0 {
            depth = 0;
            out.push(std::mem::take(&mut buf));
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

fn strip_python_inline_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if let Some(q) = quote {
            if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '#' => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_procedural_stmt(
    line: &str,
    locals: &mut BTreeMap<String, String>,
    next_var: &mut usize,
) -> Option<SExpr> {
    if line == "continue" || line == "break" {
        return Some(SExpr::Atom(line.to_owned()));
    }
    if line == "else:" {
        return Some(SExpr::List("branch_else".to_owned(), Vec::new()));
    }
    if let Some(rest) = line.strip_prefix("return")
        && (rest.is_empty() || rest.starts_with(char::is_whitespace) || rest.starts_with('('))
    {
        let expr_str = rest.trim();
        if expr_str.is_empty() {
            return Some(SExpr::List(
                "return".to_owned(),
                vec![SExpr::Atom("None".to_owned())],
            ));
        }
        return Some(SExpr::List(
            "return".to_owned(),
            vec![parse_procedural_expr(expr_str, locals, next_var)],
        ));
    }
    if let Some(rest) = line.strip_prefix("for ")
        && let Some(stripped) = rest.strip_suffix(':')
        && let Some((lhs, rhs)) = split_top_level_keyword(stripped, "in")
    {
        return Some(SExpr::List(
            "for_loop".to_owned(),
            vec![
                parse_procedural_expr(lhs, locals, next_var),
                parse_procedural_expr(rhs, locals, next_var),
            ],
        ));
    }
    if let Some(rest) = line.strip_prefix("while ")
        && let Some(cond) = rest.strip_suffix(':')
    {
        return Some(SExpr::List(
            "while_loop".to_owned(),
            vec![parse_procedural_expr(cond, locals, next_var)],
        ));
    }
    if let Some(rest) = line.strip_prefix("elif ")
        && let Some(cond) = rest.strip_suffix(':')
    {
        return Some(SExpr::List(
            "branch_elif".to_owned(),
            vec![parse_procedural_expr(cond, locals, next_var)],
        ));
    }
    if let Some(rest) = line.strip_prefix("if ")
        && let Some(cond) = rest.strip_suffix(':')
    {
        return Some(SExpr::List(
            "branch_if".to_owned(),
            vec![parse_procedural_expr(cond, locals, next_var)],
        ));
    }
    for (op, name) in [
        ("//=", "floordiv_eq"),
        ("<<=", "shl_eq"),
        (">>=", "shr_eq"),
        ("+=", "add_eq"),
        ("-=", "sub_eq"),
        ("*=", "mul_eq"),
        ("/=", "div_eq"),
        ("%=", "rem_eq"),
        ("|=", "or_eq"),
        ("&=", "and_eq"),
        ("^=", "xor_eq"),
    ] {
        if let Some((lhs, rhs)) = split_top_level_str(line, op) {
            return Some(SExpr::List(
                "aug_assign".to_owned(),
                vec![
                    SExpr::Atom(name.to_owned()),
                    parse_procedural_expr(lhs, locals, next_var),
                    parse_procedural_expr(rhs, locals, next_var),
                ],
            ));
        }
    }
    if let Some((lhs, rhs)) = split_top_level_assign(line) {
        return Some(SExpr::List(
            "assign".to_owned(),
            vec![
                parse_procedural_expr(lhs, locals, next_var),
                parse_procedural_expr(rhs, locals, next_var),
            ],
        ));
    }
    Some(SExpr::List(
        "expr".to_owned(),
        vec![parse_procedural_expr(line, locals, next_var)],
    ))
}

fn split_top_level_str<'a>(s: &'a str, needle: &str) -> Option<(&'a str, &'a str)> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let bytes = s.as_bytes();
    let nlen = needle.len();
    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if let Some(q) = quote {
            if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ if depth == 0 && idx + nlen <= bytes.len() && &s[idx..idx + nlen] == needle => {
                return Some((s[..idx].trim(), s[idx + nlen..].trim()));
            }
            _ => {}
        }
    }
    None
}

fn split_top_level_keyword<'a>(s: &'a str, kw: &str) -> Option<(&'a str, &'a str)> {
    let needle = format!(" {kw} ");
    split_top_level_str(s, &needle)
}

fn split_top_level_assign(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let bytes = s.as_bytes();
    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if let Some(q) = quote {
            if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            '=' if depth == 0 => {
                let prev = idx.checked_sub(1).and_then(|p| bytes.get(p).copied());
                let next = bytes.get(idx + 1).copied();
                if matches!(prev, Some(b'=' | b'!' | b'<' | b'>' | b':')) || next == Some(b'=') {
                    continue;
                }
                return Some((s[..idx].trim(), s[idx + 1..].trim()));
            }
            _ => {}
        }
    }
    None
}

fn parse_procedural_expr(
    text: &str,
    locals: &mut BTreeMap<String, String>,
    next_var: &mut usize,
) -> SExpr {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return SExpr::Atom("unit".to_owned());
    }
    let tokens = tokenize_procedural(trimmed);
    if tokens.is_empty() {
        return SExpr::Atom("unit".to_owned());
    }
    let mut parser = ProcExprParser {
        tokens: &tokens,
        pos: 0,
        locals,
        next_var,
    };
    parser.parse_sequence()
}

fn tokenize_procedural(code: &str) -> Vec<String> {
    let chars: Vec<char> = code.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch == '"' || ch == '\'' {
            let q = ch;
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                if chars[i] == q {
                    i += 1;
                    break;
                }
                i += 1;
            }
            tokens.push("str_lit".to_owned());
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
            continue;
        }
        if ch.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.')
            {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
            continue;
        }
        if i + 1 < chars.len() {
            let pair: String = [ch, chars[i + 1]].iter().collect();
            if matches!(
                pair.as_str(),
                "==" | "!=" | "<=" | ">=" | "<<" | ">>" | "//" | "**" | ":="
            ) {
                tokens.push(pair);
                i += 2;
                continue;
            }
        }
        tokens.push(ch.to_string());
        i += 1;
    }
    tokens
}

struct ProcExprParser<'a> {
    tokens: &'a [String],
    pos: usize,
    locals: &'a mut BTreeMap<String, String>,
    next_var: &'a mut usize,
}

impl ProcExprParser<'_> {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.pos).map(String::as_str)
    }

    fn parse_sequence(&mut self) -> SExpr {
        let first = self.parse_ternary();
        if self.peek() != Some(",") {
            return first;
        }
        let mut items = vec![first];
        while self.peek() == Some(",") {
            self.pos += 1;
            if matches!(self.peek(), None | Some(")" | "]" | "}")) {
                break;
            }
            items.push(self.parse_ternary());
        }
        SExpr::List("tuple".to_owned(), items)
    }

    fn parse_ternary(&mut self) -> SExpr {
        let expr = self.parse_bin(0);
        if self.peek() == Some("if") {
            self.pos += 1;
            let cond = self.parse_bin(0);
            let else_branch = if self.peek() == Some("else") {
                self.pos += 1;
                self.parse_ternary()
            } else {
                SExpr::Atom("None".to_owned())
            };
            return SExpr::List("cond_expr".to_owned(), vec![cond, expr, else_branch]);
        }
        expr
    }

    fn parse_bin(&mut self, min_prec: u8) -> SExpr {
        let mut lhs = self.parse_unary();
        while let Some(op) = self.peek() {
            let Some((prec, sym)) = proc_bin_op(op) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            let is_not_op = op == "not";
            self.pos += 1;
            if is_not_op && self.peek() == Some("in") {
                self.pos += 1;
                let rhs = self.parse_bin(prec + 1);
                lhs = SExpr::List("not_in".to_owned(), vec![lhs, rhs]);
                continue;
            }
            let rhs = self.parse_bin(prec + 1);
            lhs = SExpr::List(sym.to_owned(), vec![lhs, rhs]);
        }
        lhs
    }

    fn parse_unary(&mut self) -> SExpr {
        if let Some(tok) = self.peek()
            && matches!(tok, "~" | "-" | "+" | "not")
        {
            let name = match tok {
                "~" => "u_bitnot",
                "-" => "u_neg",
                "+" => "u_pos",
                _ => "u_not",
            };
            self.pos += 1;
            let inner = self.parse_unary();
            return SExpr::List(name.to_owned(), vec![inner]);
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> SExpr {
        let mut node = self.parse_primary();
        loop {
            match self.peek() {
                Some("(") => {
                    self.pos += 1;
                    let mut args = vec![node];
                    while let Some(tok) = self.peek() {
                        if tok == ")" {
                            self.pos += 1;
                            break;
                        }
                        args.push(self.parse_ternary());
                        if self.peek() != Some(")") {
                            self.pos += 1;
                        }
                    }
                    node = SExpr::List("call".to_owned(), args);
                }
                Some("[") => {
                    self.pos += 1;
                    let mut parts = vec![node];
                    while let Some(tok) = self.peek() {
                        if tok == "]" {
                            self.pos += 1;
                            break;
                        }
                        if tok == ":" {
                            self.pos += 1;
                            parts.push(SExpr::Atom("slice_sep".to_owned()));
                            continue;
                        }
                        parts.push(self.parse_ternary());
                        if !matches!(self.peek(), Some("]" | ":")) {
                            self.pos += 1;
                        }
                    }
                    let head = if parts
                        .iter()
                        .any(|p| matches!(p, SExpr::Atom(a) if a == "slice_sep"))
                    {
                        "slice"
                    } else {
                        "index"
                    };
                    node = SExpr::List(head.to_owned(), parts);
                }
                Some(".") => {
                    self.pos += 1;
                    let method = self
                        .peek()
                        .filter(|t| is_ident(t))
                        .unwrap_or("field")
                        .to_owned();
                    if self.pos < self.tokens.len() {
                        self.pos += 1;
                    }
                    if self.peek() == Some("(") {
                        self.pos += 1;
                        let mut args = vec![node];
                        while let Some(tok) = self.peek() {
                            if tok == ")" {
                                self.pos += 1;
                                break;
                            }
                            args.push(self.parse_ternary());
                            if self.peek() != Some(")") {
                                self.pos += 1;
                            }
                        }
                        node = SExpr::List(format!("method_{method}"), args);
                    } else {
                        node = SExpr::List(format!("attr_{method}"), vec![node]);
                    }
                }
                _ => break,
            }
        }
        node
    }

    fn parse_primary(&mut self) -> SExpr {
        let Some(tok) = self.peek().map(str::to_owned) else {
            return SExpr::Atom("unit".to_owned());
        };
        self.pos += 1;
        match tok.as_str() {
            "(" => {
                if self.peek() == Some(")") {
                    self.pos += 1;
                    return SExpr::List("tuple".to_owned(), Vec::new());
                }
                let inner = self.parse_sequence();
                if self.peek() == Some(")") {
                    self.pos += 1;
                }
                inner
            }
            "[" => {
                let mut items = Vec::new();
                let mut is_comp = false;
                while let Some(t) = self.peek() {
                    if t == "]" {
                        self.pos += 1;
                        break;
                    }
                    if t == "for" {
                        is_comp = true;
                        self.pos += 1;
                        continue;
                    }
                    if matches!(t, "in" | "if" | ",") {
                        self.pos += 1;
                        continue;
                    }
                    items.push(self.parse_bin(0));
                    if !matches!(self.peek(), Some("]" | "for" | "in" | "if")) {
                        self.pos += 1;
                    }
                }
                SExpr::List(
                    if is_comp { "list_comp" } else { "list_lit" }.to_owned(),
                    items,
                )
            }
            "{" => {
                let mut items = Vec::new();
                while let Some(t) = self.peek() {
                    if t == "}" {
                        self.pos += 1;
                        break;
                    }
                    if matches!(t, ":" | "," | "for" | "in" | "if") {
                        self.pos += 1;
                        continue;
                    }
                    items.push(self.parse_bin(0));
                    if !matches!(self.peek(), Some("}" | "for" | "in" | "if")) {
                        self.pos += 1;
                    }
                }
                SExpr::List("map_lit".to_owned(), items)
            }
            "str_lit" => SExpr::Atom("str_lit".to_owned()),
            _ if is_numeric_literal(&tok) => SExpr::Atom(tok),
            _ if is_reserved_or_builtin(&tok) => SExpr::Atom(tok),
            _ if is_ident(&tok) => SExpr::Atom(assign_local(&tok, self.locals, self.next_var)),
            _ => SExpr::Atom("tok".to_owned()),
        }
    }
}

fn proc_bin_op(op: &str) -> Option<(u8, &'static str)> {
    match op {
        "or" => Some((1, "lor")),
        "and" => Some((2, "land")),
        "==" => Some((3, "eq")),
        "!=" => Some((3, "ne")),
        "<" => Some((3, "lt")),
        "<=" => Some((3, "le")),
        ">" => Some((3, "gt")),
        ">=" => Some((3, "ge")),
        "in" => Some((3, "in_op")),
        "is" => Some((3, "is_op")),
        "not" => Some((3, "not_in")),
        "|" => Some((4, "bitor")),
        "^" => Some((5, "bitxor")),
        "&" => Some((6, "bitand")),
        "<<" => Some((7, "shl")),
        ">>" => Some((7, "shr")),
        "+" => Some((8, "add")),
        "-" => Some((8, "sub")),
        "*" => Some((9, "mul")),
        "/" => Some((9, "div")),
        "//" => Some((9, "floordiv")),
        "%" => Some((9, "rem")),
        "**" => Some((10, "pow")),
        ":=" => Some((0, "walrus")),
        _ => None,
    }
}
