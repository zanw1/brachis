//! Pre-normalizer translating S-expression operator aliases and Python/Rust infix
//! bitwise/arithmetic expressions into canonical [`crate::eqsat::KernelLang`] S-expressions.

use crate::error::{EvolveError, Result};

/// Normalizes either an S-expression (resolving operator aliases like `+`, `-`, `&`, `bitand`,
/// `bit_length`) or a Python/Rust infix expression (such as `(a & ~b)` or
/// `(x & -x).bit_length()`) into a canonical `KernelLang` S-expression.
pub fn normalize_kernel_expr_input(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(EvolveError::Validation(
            "eqsat expression must not be empty".to_owned(),
        ));
    }
    if trimmed.starts_with('(') && looks_like_sexpr(trimmed) {
        return normalize_sexpr(trimmed);
    }
    parse_infix_to_sexpr(trimmed)
}

fn looks_like_sexpr(s: &str) -> bool {
    let inner = s.trim_start_matches('(').trim_start();
    let head: String = inner
        .chars()
        .take_while(|c| !c.is_whitespace() && *c != '(' && *c != ')')
        .collect();
    if head.is_empty() {
        return false;
    }
    let after_head = inner[head.len()..].trim_start();
    // Infix `(a & b)` has a binary operator right after the first identifier, whereas an S-expr
    // starts with an operator head followed by whitespace/subexpr.
    let head_is_op = map_sexpr_op(&head, 2).is_some()
        || map_sexpr_op(&head, 1).is_some()
        || head == "select"
        || head == "-";
    if !head_is_op {
        return false;
    }
    // Guard against Python `(not x)`? Wait: `(not x)` is valid S-expr too!
    // Guard against `(-x)` where there is no space after `-`: treat as infix!
    if head.starts_with('-') && head.len() > 1 {
        return false;
    }
    !after_head.is_empty() && !after_head.starts_with(')')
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
        "popcnt" | "popcount" | "bit_count" | "count_ones" => Some("popcnt"),
        "tzcnt" | "ctz" | "trailing_zeros" => Some("tzcnt"),
        "bit_len" | "bit_length" | "bitlen" => Some("bit_len"),
        "clear_lsb" => Some("clear_lsb"),
        "isolate_lsb" => Some("isolate_lsb"),
        "lsb_index_plus1" => Some("lsb_index_plus1"),
        "add" | "+" => Some("add"),
        "sub" => Some("sub"),
        "mul" | "*" => Some("mul"),
        "div" | "/" | "//" | "floordiv" => Some("div"),
        "rem" | "%" | "mod" => Some("rem"),
        "min" => Some("min"),
        "max" => Some("max"),
        "abs_diff" => Some("abs_diff"),
        "select" => Some("select"),
        _ => None,
    }
}

fn normalize_sexpr(input: &str) -> Result<String> {
    let tokens = tokenize_sexpr(input)?;
    let mut pos = 0usize;
    let out = parse_sexpr_node(&tokens, &mut pos)?;
    if pos != tokens.len() {
        return Err(EvolveError::Validation(format!(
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
        return Err(EvolveError::Validation("empty S-expression".to_owned()));
    }
    Ok(tokens)
}

fn parse_sexpr_node(tokens: &[String], pos: &mut usize) -> Result<String> {
    let Some(tok) = tokens.get(*pos) else {
        return Err(EvolveError::Validation(
            "unexpected end of S-expression".to_owned(),
        ));
    };
    if tok == ")" {
        return Err(EvolveError::Validation("unexpected ')'".to_owned()));
    }
    if tok != "(" {
        *pos += 1;
        return Ok(tok.clone());
    }
    *pos += 1;
    let Some(head) = tokens.get(*pos).cloned() else {
        return Err(EvolveError::Validation(
            "missing operator after '('".to_owned(),
        ));
    };
    if head == "(" || head == ")" {
        return Err(EvolveError::Validation(format!(
            "invalid operator head {head:?}"
        )));
    }
    *pos += 1;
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
    Err(EvolveError::Validation(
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
            let parsed = if let Some(hex) =
                raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X"))
            {
                i128::from_str_radix(hex, 16)
                    .map_err(|e| {
                        EvolveError::Validation(format!("invalid hex literal {raw}: {e}"))
                    })?
                    .to_string()
            } else if let Some(bin) = raw.strip_prefix("0b").or_else(|| raw.strip_prefix("0B")) {
                i128::from_str_radix(bin, 2)
                    .map_err(|e| {
                        EvolveError::Validation(format!("invalid bin literal {raw}: {e}"))
                    })?
                    .to_string()
            } else {
                raw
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
                return Err(EvolveError::Validation(format!(
                    "unsupported character {other:?} in eqsat expression"
                )));
            }
        }
        i += 1;
    }
    Ok(out)
}

fn parse_infix_to_sexpr(input: &str) -> Result<String> {
    let tokens = tokenize_infix(input)?;
    let mut parser = InfixParser {
        tokens: &tokens,
        pos: 0,
    };
    let expr = parser.parse_bin(0)?;
    if parser.pos != tokens.len() {
        return Err(EvolveError::Validation(format!(
            "unexpected trailing token {:?} in infix expression",
            tokens[parser.pos]
        )));
    }
    Ok(expr)
}

struct InfixParser<'a> {
    tokens: &'a [InfixTok],
    pos: usize,
}

impl InfixParser<'_> {
    fn peek(&self) -> Option<&InfixTok> {
        self.tokens.get(self.pos)
    }

    fn bin_prec(op: &str) -> Option<(u8, &'static str)> {
        match op {
            "|" => Some((1, "or")),
            "^" => Some((2, "xor")),
            "&" => Some((3, "and")),
            "<<" => Some((4, "shl")),
            ">>" => Some((4, "shr")),
            "+" => Some((5, "add")),
            "-" => Some((5, "sub")),
            "*" => Some((6, "mul")),
            "//" | "/" => Some((6, "div")),
            "%" => Some((6, "rem")),
            _ => None,
        }
    }

    fn parse_bin(&mut self, min_prec: u8) -> Result<String> {
        let mut lhs = self.parse_unary()?;
        while let Some(InfixTok::Op(op)) = self.peek() {
            let Some((prec, canon)) = Self::bin_prec(op) else {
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
                    if let Some(InfixTok::Int(num)) = self.peek() {
                        let lit = format!("-{num}");
                        self.pos += 1;
                        return self.parse_postfix(lit);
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
                return Err(EvolveError::Validation(
                    "expected method name after '.'".to_owned(),
                ));
            };
            self.pos += 1;
            if !matches!(self.peek(), Some(InfixTok::LParen)) {
                return Err(EvolveError::Validation(format!(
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
                return Err(EvolveError::Validation(format!(
                    "missing ')' closing method '.{method}'"
                )));
            }
            self.pos += 1;
            node = match (method.as_str(), extra_args.len()) {
                ("bit_length" | "bit_len", 0) => format!("(bit_len {node})"),
                ("bit_count" | "count_ones" | "popcnt", 0) => format!("(popcnt {node})"),
                ("trailing_zeros" | "tzcnt", 0) => format!("(tzcnt {node})"),
                ("wrapping_neg", 0) => format!("(neg {node})"),
                ("wrapping_sub", 1) => format!("(sub {node} {})", extra_args[0]),
                ("wrapping_add", 1) => format!("(add {node} {})", extra_args[0]),
                ("min", 1) => format!("(min {node} {})", extra_args[0]),
                ("max", 1) => format!("(max {node} {})", extra_args[0]),
                ("abs_diff", 1) => format!("(abs_diff {node} {})", extra_args[0]),
                _ => {
                    return Err(EvolveError::Validation(format!(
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
                        return Err(EvolveError::Validation(format!(
                            "missing ')' closing call '{name}(...)'"
                        )));
                    }
                    self.pos += 1;
                    let canon = map_sexpr_op(&name, args.len()).ok_or_else(|| {
                        EvolveError::Validation(format!(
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
                    return Err(EvolveError::Validation(
                        "missing closing ')' in infix expression".to_owned(),
                    ));
                }
                self.pos += 1;
                Ok(inner)
            }
            other => Err(EvolveError::Validation(format!(
                "unexpected token {other:?} in eqsat expression"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_infix_and_sexpr_aliases() {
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
    }
}
