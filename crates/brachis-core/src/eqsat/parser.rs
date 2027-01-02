//! Pre-normalizer translating S-expression operator aliases, RVSDG region forms,
//! tuple sort-key markers, and Python/Rust infix expressions into canonical
//! [`crate::eqsat::KernelLang`] S-expressions.

use crate::error::{BrachisError, Result};

/// Extracts pure `KernelLang`-parseable expression spans from source code using the lossless
/// `ast-grep` tree-sitter CST parser (ignoring strings and comments).
#[must_use]
pub fn extract_pure_exprs_from_source(
    source: &str,
    lang: super::AegraphLang,
) -> Vec<super::cst::CstExprSpan> {
    super::cst::cst_extract_expr_nodes(source, lang).unwrap_or_default()
}

/// Normalizes either an S-expression (resolving operator aliases like `+`, `-`, `&`, `bitand`,
/// `bit_length`, `sort_key`) or a Python/Rust infix expression (such as `(a & ~b)` or
/// `(x & -x).bit_length()`) into a canonical `KernelLang` S-expression.
/// Defaults to Python floored-remainder semantics (`%` -> `floormod`).
pub fn normalize_kernel_expr_input(raw: &str) -> Result<String> {
    normalize_kernel_expr_input_for_lang(raw, super::AegraphLang::Python)
}

/// Language-aware expression normalizer distinguishing Python floored remainder (`%` -> `floormod`)
/// from Rust/C/C++/CUDA/Go truncating remainder (`%` -> `rem`).
pub fn normalize_kernel_expr_input_for_lang(raw: &str, lang: super::AegraphLang) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(BrachisError::Validation(
            "eqsat expression must not be empty".to_owned(),
        ));
    }
    let trunc_rem = lang != super::AegraphLang::Python;
    if trimmed.starts_with('(') && looks_like_sexpr(trimmed) {
        return normalize_sexpr(trimmed);
    }
    parse_infix_to_sexpr(trimmed, trunc_rem)
}

/// Returns `true` when `s` is a single well-formed S-expression whose head is a known
/// operator followed by whitespace and well-typed atomic/sublist arguments matching its arity.
fn looks_like_sexpr(s: &str) -> bool {
    if !s.starts_with('(') || !s.ends_with(')') || s.contains(',') || s.contains('.') {
        return false;
    }
    let mut depth = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                let Some(next) = depth.checked_sub(1) else {
                    return false;
                };
                depth = next;
                if depth == 0 && idx + ch.len_utf8() != s.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    if depth != 0 {
        return false;
    }
    let inner = s[1..s.len() - 1].trim_start();
    let head_len = inner
        .find(|c: char| c.is_whitespace() || c == '(' || c == ')')
        .unwrap_or(inner.len());
    let head = &inner[..head_len];
    if head.is_empty() || (head.starts_with('-') && head.len() > 1) {
        return false;
    }
    let after_head = &inner[head_len..];
    if !after_head
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_whitespace())
    {
        return false;
    }
    let Some(arity) = count_valid_sexpr_args(after_head) else {
        return false;
    };
    is_valid_sexpr_arity(head, arity)
}

/// Scans direct top-level arguments after an S-expression head, accepting only balanced `(...)`
/// sublists, integer literals, or valid identifiers/wildcards.
fn count_valid_sexpr_args(mut rest: &str) -> Option<usize> {
    let mut count = 0usize;
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            return Some(count);
        }
        if rest.starts_with('(') {
            let mut depth = 0usize;
            let mut end = None;
            for (idx, ch) in rest.char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth = depth.checked_sub(1)?;
                        if depth == 0 {
                            end = Some(idx + ch.len_utf8());
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let close = end?;
            rest = &rest[close..];
            count += 1;
            continue;
        }
        let tok_end = rest
            .find(|c: char| c.is_whitespace() || c == '(' || c == ')')
            .unwrap_or(rest.len());
        let tok = &rest[..tok_end];
        if !is_valid_sexpr_atom(tok) {
            return None;
        }
        rest = &rest[tok_end..];
        count += 1;
    }
}

/// Returns `true` for decimal/hex/binary integer literals and `[?][A-Za-z_][A-Za-z0-9_]*` names.
fn is_valid_sexpr_atom(tok: &str) -> bool {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        return !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit());
    }
    if let Some(bin) = tok.strip_prefix("0b").or_else(|| tok.strip_prefix("0B")) {
        return !bin.is_empty() && bin.bytes().all(|b| b == b'0' || b == b'1');
    }
    let digits = tok.strip_prefix('-').unwrap_or(tok);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    let ident = tok.strip_prefix('?').unwrap_or(tok);
    let mut bytes = ident.bytes();
    matches!(bytes.next(), Some(b) if b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Checks whether `head` is a recognized S-expression operator matching `arity`.
fn is_valid_sexpr_arity(head: &str, arity: usize) -> bool {
    let Some(canon) = map_sexpr_op(head, arity) else {
        return false;
    };
    match canon {
        "not" | "neg" | "popcnt" | "word_popcnt" | "tzcnt" | "word_tzcnt" | "bit_len"
        | "clear_lsb" | "isolate_lsb" | "lsb_index_plus1" => {
            if head == "-" {
                arity == 1 || arity == 2
            } else {
                arity == 1
            }
        }
        "and" | "or" | "xor" | "shl" | "shr" | "add" | "sub" | "mul" | "div" | "floordiv"
        | "rem" | "floormod" | "min" | "max" | "abs_diff" => arity == 2,
        "select" | "pack_triple" | "loop" | "gamma" | "let" => arity == 3,
        _ => false,
    }
}

fn map_sexpr_op(op: &str, arity: usize) -> Option<&'static str> {
    match op {
        "and" | "&" | "bitand" | "bit_and" => Some("and"),
        "or" | "|" | "bitor" | "bit_or" => Some("or"),
        "xor" | "^" | "bitxor" | "bit_xor" => Some("xor"),
        "not" | "~" | "bitnot" | "bit_not" | "invert" | "!" => Some("not"),
        "neg" | "uminus" => Some("neg"),
        "-" => {
            if arity == 1 {
                Some("neg")
            } else {
                Some("sub")
            }
        }
        "shl" | "<<" | "lshift" => Some("shl"),
        "shr" | ">>" | "rshift" => Some("shr"),
        "popcnt" | "popcount" | "bit_count" => Some("popcnt"),
        "word_popcnt" | "count_ones" => Some("word_popcnt"),
        "tzcnt" | "ctz" => Some("tzcnt"),
        "word_tzcnt" | "trailing_zeros" => Some("word_tzcnt"),
        "bit_len" | "bit_length" | "bitlen" => Some("bit_len"),
        "clear_lsb" => Some("clear_lsb"),
        "isolate_lsb" => Some("isolate_lsb"),
        "lsb_index_plus1" => Some("lsb_index_plus1"),
        "add" | "+" => Some("add"),
        "sub" => Some("sub"),
        "mul" | "*" => Some("mul"),
        "div" | "/" => Some("div"),
        "//" | "floordiv" => Some("floordiv"),
        "rem" => Some("rem"),
        "%" | "mod" | "floormod" => Some("floormod"),
        "min" => Some("min"),
        "max" => Some("max"),
        "abs_diff" => Some("abs_diff"),
        "select" => Some("select"),
        "pack_triple" | "sort_key" => Some("pack_triple"),
        "loop" => Some("loop"),
        "gamma" => Some("gamma"),
        "let" => Some("let"),
        _ => None,
    }
}

fn normalize_sexpr(input: &str) -> Result<String> {
    let tokens = tokenize_sexpr(input)?;
    let mut pos = 0usize;
    let out = parse_sexpr_node(&tokens, &mut pos)?;
    if pos != tokens.len() {
        return Err(BrachisError::Validation(format!(
            "unexpected trailing token {:?} in S-expression",
            tokens[pos]
        )));
    }
    Ok(out)
}

fn tokenize_sexpr(input: &str) -> Result<Vec<String>> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in input.chars() {
        if ch == '(' || ch == ')' {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else if ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    if tokens.is_empty() {
        return Err(BrachisError::Validation("empty S-expression".to_owned()));
    }
    Ok(tokens)
}

fn parse_sexpr_node(tokens: &[String], pos: &mut usize) -> Result<String> {
    let Some(tok) = tokens.get(*pos) else {
        return Err(BrachisError::Validation(
            "unexpected end of S-expression".to_owned(),
        ));
    };
    if tok == ")" {
        return Err(BrachisError::Validation("unexpected ')'".to_owned()));
    }
    if tok != "(" {
        *pos += 1;
        return Ok(tok.clone());
    }
    *pos += 1;
    let Some(head) = tokens.get(*pos).cloned() else {
        return Err(BrachisError::Validation(
            "missing operator after '('".to_owned(),
        ));
    };
    if head == "(" || head == ")" {
        return Err(BrachisError::Validation(format!(
            "invalid operator head {head:?}"
        )));
    }
    *pos += 1;
    if head == "let" {
        let Some(name) = tokens.get(*pos).cloned() else {
            return Err(BrachisError::Validation(
                "missing binding name after '(let'".to_owned(),
            ));
        };
        if name == "(" || name == ")" {
            return Err(BrachisError::Validation(format!(
                "invalid binding name {name:?} in let"
            )));
        }
        *pos += 1;
        let val = parse_sexpr_node(tokens, pos)?;
        let body = parse_sexpr_node(tokens, pos)?;
        if tokens.get(*pos).map(String::as_str) != Some(")") {
            return Err(BrachisError::Validation(
                "expected ')' closing '(let name val body)'".to_owned(),
            ));
        }
        *pos += 1;
        return Ok(format!("(let {name} {val} {body})"));
    }
    let mut args = Vec::new();
    while let Some(next) = tokens.get(*pos) {
        if next == ")" {
            *pos += 1;
            let mapped = map_sexpr_op(&head, args.len()).unwrap_or(head.as_str());
            return if args.is_empty() {
                Ok(format!("({mapped})"))
            } else {
                Ok(format!("({mapped} {})", args.join(" ")))
            };
        }
        args.push(parse_sexpr_node(tokens, pos)?);
    }
    Err(BrachisError::Validation(
        "unclosed '(' in S-expression".to_owned(),
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum InfixTok {
    Ident(String),
    Int(String),
    LParen,
    RParen,
    Comma,
    Dot,
    Op(String),
}

fn tokenize_infix(input: &str) -> Result<Vec<InfixTok>> {
    let chars: Vec<char> = input.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' || ch == '?' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(InfixTok::Ident(chars[start..i].iter().collect()));
            continue;
        }
        if ch.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let raw: String = chars[start..i].iter().filter(|&&c| c != '_').collect();
            let raw_no_suf = raw.strip_suffix("i64").unwrap_or(&raw);
            let parsed = if let Some(hex) = raw_no_suf
                .strip_prefix("0x")
                .or_else(|| raw_no_suf.strip_prefix("0X"))
            {
                i128::from_str_radix(hex, 16)
                    .map_err(|e| {
                        BrachisError::Validation(format!("invalid hex literal {raw}: {e}"))
                    })?
                    .to_string()
            } else if let Some(bin) = raw_no_suf
                .strip_prefix("0b")
                .or_else(|| raw_no_suf.strip_prefix("0B"))
            {
                i128::from_str_radix(bin, 2)
                    .map_err(|e| {
                        BrachisError::Validation(format!("invalid bin literal {raw}: {e}"))
                    })?
                    .to_string()
            } else {
                raw_no_suf.to_owned()
            };
            out.push(InfixTok::Int(parsed));
            continue;
        }
        if i + 1 < chars.len() {
            let pair: String = [ch, chars[i + 1]].iter().collect();
            if matches!(pair.as_str(), "<<" | ">>" | "//") {
                out.push(InfixTok::Op(pair));
                i += 2;
                continue;
            }
        }
        match ch {
            '(' => out.push(InfixTok::LParen),
            ')' => out.push(InfixTok::RParen),
            ',' => out.push(InfixTok::Comma),
            '.' => out.push(InfixTok::Dot),
            '+' | '-' | '*' | '/' | '%' | '&' | '|' | '^' | '~' | '!' => {
                out.push(InfixTok::Op(ch.to_string()))
            }
            other => {
                return Err(BrachisError::Validation(format!(
                    "unsupported character {other:?} in eqsat expression"
                )));
            }
        }
        i += 1;
    }
    Ok(out)
}

fn parse_infix_to_sexpr(input: &str, trunc_rem: bool) -> Result<String> {
    let tokens = tokenize_infix(input)?;
    let mut parser = InfixParser {
        tokens: &tokens,
        pos: 0,
        trunc_rem,
    };
    let expr = parser.parse_bin(0)?;
    if parser.pos != tokens.len() {
        return Err(BrachisError::Validation(format!(
            "unexpected trailing token {:?} in infix expression",
            tokens[parser.pos]
        )));
    }
    Ok(expr)
}

struct InfixParser<'a> {
    tokens: &'a [InfixTok],
    pos: usize,
    trunc_rem: bool,
}

impl InfixParser<'_> {
    fn peek(&self) -> Option<&InfixTok> {
        self.tokens.get(self.pos)
    }

    fn bin_prec(&self, op: &str) -> Option<(u8, &'static str)> {
        match op {
            "|" => Some((1, "or")),
            "^" => Some((2, "xor")),
            "&" => Some((3, "and")),
            "<<" => Some((4, "shl")),
            ">>" => Some((4, "shr")),
            "+" => Some((5, "add")),
            "-" => Some((5, "sub")),
            "*" => Some((6, "mul")),
            "//" => Some((6, "floordiv")),
            "/" => Some((6, "div")),
            "%" => Some((6, if self.trunc_rem { "rem" } else { "floormod" })),
            _ => None,
        }
    }

    fn parse_bin(&mut self, min_prec: u8) -> Result<String> {
        let mut lhs = self.parse_unary()?;
        while let Some(InfixTok::Op(op)) = self.peek() {
            let Some((prec, canon)) = self.bin_prec(op) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            self.pos += 1;
            let rhs = self.parse_bin(prec + 1)?;
            lhs = format!("({canon} {lhs} {rhs})");
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<String> {
        if let Some(InfixTok::Op(op)) = self.peek() {
            match op.as_str() {
                "~" | "!" => {
                    self.pos += 1;
                    let inner = self.parse_unary()?;
                    return Ok(format!("(not {inner})"));
                }
                "-" => {
                    self.pos += 1;
                    if matches!(self.peek(), Some(InfixTok::Int(_))) {
                        let primary = self.parse_primary()?;
                        let with_postfix = self.parse_postfix(primary.clone())?;
                        if with_postfix == primary {
                            return Ok(format!("-{primary}"));
                        }
                        return Ok(format!("(neg {with_postfix})"));
                    }
                    let inner = self.parse_unary()?;
                    return Ok(format!("(neg {inner})"));
                }
                "+" => {
                    self.pos += 1;
                    return self.parse_unary();
                }
                _ => {}
            }
        }
        let primary = self.parse_primary()?;
        self.parse_postfix(primary)
    }

    fn parse_postfix(&mut self, mut node: String) -> Result<String> {
        while matches!(self.peek(), Some(InfixTok::Dot)) {
            self.pos += 1;
            let Some(InfixTok::Ident(method)) = self.peek().cloned() else {
                return Err(BrachisError::Validation(
                    "expected method name after '.'".to_owned(),
                ));
            };
            self.pos += 1;
            if !matches!(self.peek(), Some(InfixTok::LParen)) {
                return Err(BrachisError::Validation(format!(
                    "expected '()' after method '.{method}'"
                )));
            }
            self.pos += 1;
            let mut extra_args = Vec::new();
            while !matches!(self.peek(), Some(InfixTok::RParen)) {
                extra_args.push(self.parse_bin(0)?);
                if matches!(self.peek(), Some(InfixTok::Comma)) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if !matches!(self.peek(), Some(InfixTok::RParen)) {
                return Err(BrachisError::Validation(format!(
                    "missing ')' closing method '.{method}'"
                )));
            }
            self.pos += 1;
            node = match (method.as_str(), extra_args.len()) {
                ("bit_length" | "bit_len", 0) => format!("(bit_len {node})"),
                ("bit_count" | "popcnt", 0) => format!("(popcnt {node})"),
                ("count_ones" | "word_popcnt", 0) => format!("(word_popcnt {node})"),
                ("tzcnt", 0) => format!("(tzcnt {node})"),
                ("trailing_zeros" | "word_tzcnt", 0) => format!("(word_tzcnt {node})"),
                ("wrapping_neg", 0) => format!("(neg {node})"),
                ("wrapping_sub", 1) => format!("(sub {node} {})", extra_args[0]),
                ("wrapping_add", 1) => format!("(add {node} {})", extra_args[0]),
                ("min", 1) => format!("(min {node} {})", extra_args[0]),
                ("max", 1) => format!("(max {node} {})", extra_args[0]),
                ("abs_diff", 1) => format!("(abs_diff {node} {})", extra_args[0]),
                _ => {
                    return Err(BrachisError::Validation(format!(
                        "unsupported method '.{method}' with {} arg(s) in eqsat expression",
                        extra_args.len()
                    )));
                }
            };
        }
        Ok(node)
    }

    fn parse_primary(&mut self) -> Result<String> {
        match self.peek().cloned() {
            Some(InfixTok::Int(n)) => {
                self.pos += 1;
                Ok(n)
            }
            Some(InfixTok::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(InfixTok::LParen)) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    while !matches!(self.peek(), Some(InfixTok::RParen)) {
                        args.push(self.parse_bin(0)?);
                        if matches!(self.peek(), Some(InfixTok::Comma)) {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    if !matches!(self.peek(), Some(InfixTok::RParen)) {
                        return Err(BrachisError::Validation(format!(
                            "missing ')' closing call '{name}(...)'"
                        )));
                    }
                    self.pos += 1;
                    if !is_valid_sexpr_arity(&name, args.len()) {
                        return Err(BrachisError::Validation(format!(
                            "unsupported function call '{name}' with {} arg(s) in eqsat expression",
                            args.len()
                        )));
                    }
                    let canon = map_sexpr_op(&name, args.len()).ok_or_else(|| {
                        BrachisError::Validation(format!(
                            "unsupported function call '{name}' in eqsat expression"
                        ))
                    })?;
                    Ok(format!("({canon} {})", args.join(" ")))
                } else {
                    Ok(name)
                }
            }
            Some(InfixTok::LParen) => {
                self.pos += 1;
                let inner = self.parse_bin(0)?;
                if !matches!(self.peek(), Some(InfixTok::RParen)) {
                    return Err(BrachisError::Validation(
                        "missing closing ')' in infix expression".to_owned(),
                    ));
                }
                self.pos += 1;
                Ok(inner)
            }
            other => Err(BrachisError::Validation(format!(
                "unexpected token {other:?} in eqsat expression"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_infix_rvsdg_and_sort_key_aliases() {
        assert_eq!(
            normalize_kernel_expr_input("(a & ~b)").unwrap(),
            "(and a (not b))"
        );
        assert_eq!(
            normalize_kernel_expr_input("(x & -x).bit_length()").unwrap(),
            "(bit_len (and x (neg x)))"
        );
        assert_eq!(
            normalize_kernel_expr_input("(bitand a (bitnot b))").unwrap(),
            "(and a (not b))"
        );
        assert_eq!(normalize_kernel_expr_input("(- x)").unwrap(), "(neg x)");
        assert_eq!(
            normalize_kernel_expr_input("min(a, b) + max(a, b)").unwrap(),
            "(add (min a b) (max a b))"
        );
        assert_eq!(
            normalize_kernel_expr_input("(sort_key w u v)").unwrap(),
            "(pack_triple w u v)"
        );
        assert_eq!(
            normalize_kernel_expr_input("sort_key(w, u, v)").unwrap(),
            "(pack_triple w u v)"
        );
        assert_eq!(
            normalize_kernel_expr_input("(let tmp (add a b) (loop 0 _i (add _acc tmp)))").unwrap(),
            "(let tmp (add a b) (loop 0 _i (add _acc tmp)))"
        );
        assert_eq!(
            normalize_kernel_expr_input("(gamma p t f)").unwrap(),
            "(gamma p t f)"
        );
    }
}
