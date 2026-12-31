//! Deterministic static inspection of Python and shell evaluator contracts.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};

/// Maximum length in characters for [`EvaluatorContractDigest::summary`].
pub const MAX_DIGEST_SUMMARY_CHARS: usize = 240;

/// Detected scripting language of an evaluator entrypoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluatorSourceKind {
    Python,
    Shell,
    Unknown,
}

impl EvaluatorSourceKind {
    /// Returns the canonical snake_case name of the source kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Shell => "shell",
            Self::Unknown => "unknown",
        }
    }
}

/// Extracted score weight term from a `combined_score` or `weighted_*` expression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightTerm {
    pub name: String,
    pub expression: String,
    pub weight: Option<f64>,
}

/// Extracted penalty or resource-tax constant referenced by an evaluator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PenaltyConstant {
    pub name: String,
    pub value: Option<f64>,
    pub raw: String,
}

/// Compact typed summary of an evaluator's cascade stages, score formula, bans, and limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluatorContractDigest {
    pub detected_kind: EvaluatorSourceKind,
    pub cascade_stages: Vec<String>,
    pub weight_terms: Vec<WeightTerm>,
    pub penalty_constants: Vec<PenaltyConstant>,
    pub banned_patterns: Vec<String>,
    pub timeout_literals_secs: Vec<f64>,
    pub platform_flags: Vec<String>,
    pub summary: String,
}

/// Stateless deterministic parser for Python and shell evaluator scripts.
#[derive(Debug, Default, Clone, Copy)]
pub struct EvaluatorInspector;

impl EvaluatorInspector {
    /// Inspects evaluator source text and returns a deterministic contract digest.
    #[must_use]
    pub fn inspect_source(source: &str) -> EvaluatorContractDigest {
        let detected_kind = detect_source_kind(source);
        let cascade_stages = extract_cascade_stages(source);
        let weight_terms = extract_weight_terms(source);
        let penalty_constants = extract_penalty_constants(source);
        let banned_patterns = extract_banned_patterns(source);
        let timeout_literals_secs = extract_timeout_literals(source);
        let platform_flags = extract_platform_flags(source);

        let mut digest = EvaluatorContractDigest {
            detected_kind,
            cascade_stages,
            weight_terms,
            penalty_constants,
            banned_patterns,
            timeout_literals_secs,
            platform_flags,
            summary: String::new(),
        };
        digest.summary = Self::format_compact_summary(&digest);
        digest
    }

    /// Reads an evaluator script from disk and returns its contract digest.
    pub fn inspect_path(path: &Path) -> Result<EvaluatorContractDigest> {
        let source = fs::read_to_string(path).map_err(|err| BrachisError::io_path(path, err))?;
        Ok(Self::inspect_source(&source))
    }

    /// Formats a compact `< 240`-character digest summary from typed fields.
    #[must_use]
    pub fn format_compact_summary(digest: &EvaluatorContractDigest) -> String {
        let stages = if digest.cascade_stages.is_empty() {
            "none".to_owned()
        } else {
            digest.cascade_stages.join(",")
        };
        let weights = digest
            .weight_terms
            .iter()
            .take(3)
            .map(|w| match w.weight {
                Some(v) => format!("{}*{v:.3}", w.name),
                None => w.name.clone(),
            })
            .collect::<Vec<_>>()
            .join("+");
        let penalties = digest
            .penalty_constants
            .iter()
            .take(3)
            .map(|p| match p.value {
                Some(v) => format!("{}={v}", p.name),
                None => p.name.clone(),
            })
            .collect::<Vec<_>>()
            .join(",");
        let timeouts = digest
            .timeout_literals_secs
            .iter()
            .take(2)
            .map(|t| format!("{t}s"))
            .collect::<Vec<_>>()
            .join(",");
        let platforms = digest
            .platform_flags
            .iter()
            .take(2)
            .cloned()
            .collect::<Vec<_>>()
            .join(",");

        let mut parts = vec![
            format!("kind={}", digest.detected_kind.as_str()),
            format!("stages=[{stages}]"),
        ];
        if !weights.is_empty() {
            parts.push(format!("w=[{weights}]"));
        }
        if !penalties.is_empty() {
            parts.push(format!("pen=[{penalties}]"));
        }
        if !digest.banned_patterns.is_empty() {
            parts.push(format!("bans={}", digest.banned_patterns.len()));
        }
        if !timeouts.is_empty() {
            parts.push(format!("to=[{timeouts}]"));
        }
        if !platforms.is_empty() {
            parts.push(format!("plat=[{platforms}]"));
        }

        truncate_chars(&parts.join(" "), MAX_DIGEST_SUMMARY_CHARS - 1)
    }
}

fn detect_source_kind(source: &str) -> EvaluatorSourceKind {
    let first_line = source.lines().next().unwrap_or("").trim();
    if first_line.starts_with("#!") {
        if first_line.contains("python") {
            return EvaluatorSourceKind::Python;
        }
        if first_line.contains("sh") || first_line.contains("bash") || first_line.contains("zsh") {
            return EvaluatorSourceKind::Shell;
        }
    }
    let py_hits = ["def ", "import ", "from ", "return ", "elif "]
        .iter()
        .filter(|needle| source.contains(**needle))
        .count();
    let sh_hits = [
        "set -e",
        "export ",
        "timeout ",
        "fi\n",
        "esac",
        "docker run",
    ]
    .iter()
    .filter(|needle| source.contains(**needle))
    .count();
    if py_hits > sh_hits && py_hits > 0 {
        EvaluatorSourceKind::Python
    } else if sh_hits > py_hits && sh_hits > 0 {
        EvaluatorSourceKind::Shell
    } else {
        EvaluatorSourceKind::Unknown
    }
}

fn extract_cascade_stages(source: &str) -> Vec<String> {
    let mut found = BTreeSet::new();
    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("def ") {
            let name = take_ident(rest);
            if matches!(
                name,
                "evaluate" | "evaluate_stage1" | "evaluate_stage2" | "evaluate_stage3"
            ) || (name.starts_with("evaluate_stage")
                && name["evaluate_stage".len()..]
                    .chars()
                    .all(|c| c.is_ascii_digit())
                && name.len() > "evaluate_stage".len())
            {
                found.insert(name.to_owned());
            }
        } else if let Some((lhs, _)) = trimmed.split_once("()") {
            let name = lhs.strip_prefix("function ").unwrap_or(lhs).trim();
            if name == "evaluate" || name.starts_with("evaluate_stage") {
                found.insert(name.to_owned());
            }
        }
    }
    found.into_iter().collect()
}

fn extract_weight_terms(source: &str) -> Vec<WeightTerm> {
    let lines: Vec<&str> = source.lines().collect();
    let mut terms = Vec::new();
    let mut seen = BTreeSet::new();
    let mut idx = 0;
    while idx < lines.len() {
        let trimmed = lines[idx].trim();
        if trimmed.starts_with('#') {
            idx += 1;
            continue;
        }
        if let Some((lhs, rhs_start)) = split_assignment(trimmed) {
            let target = lhs.trim();
            if target == "combined_score"
                || target.starts_with("weighted_")
                || target.ends_with("_weight")
                || target.starts_with("WEIGHT_")
            {
                let expr = collect_logical_expression(&lines, idx, rhs_start);
                if target == "combined_score" || target.starts_with("weighted_") {
                    let parsed = split_additive_terms(&expr);
                    for part in parsed {
                        let (name, weight) = parse_weighted_factor(&part);
                        let key = format!("{target}:{name}:{part}");
                        if !name.is_empty() && seen.insert(key) {
                            terms.push(WeightTerm {
                                name,
                                expression: part,
                                weight,
                            });
                        }
                    }
                } else {
                    let weight = parse_leading_number(&expr);
                    let key = format!("{target}:{expr}");
                    if seen.insert(key) {
                        terms.push(WeightTerm {
                            name: target.to_owned(),
                            expression: expr,
                            weight,
                        });
                    }
                }
            }
        }
        idx += 1;
    }
    terms
}

fn extract_penalty_constants(source: &str) -> Vec<PenaltyConstant> {
    const KEYWORD_TOKENS: &[&str] = &["fault_proxy_ms", "minflt", "majflt", "code_kb", "main_kb"];
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();

    for line in source.lines() {
        let raw_trimmed = line.trim();
        if raw_trimmed.is_empty() || raw_trimmed.starts_with("#!") {
            continue;
        }
        let trimmed = strip_inline_comment(raw_trimmed);
        if !trimmed.is_empty()
            && let Some((lhs, rhs)) = split_assignment(trimmed)
        {
            let name = lhs.strip_prefix("export ").unwrap_or(lhs).trim();
            let lower = name.to_ascii_lowercase();
            let is_penalty_const = lower.contains("fault")
                || lower.contains("minflt")
                || lower.contains("majflt")
                || lower.contains("code_kb")
                || lower.contains("main_kb")
                || lower.contains("penalty")
                || lower.contains("compile_tax");
            if is_penalty_const && is_simple_ident(name) && seen.insert(lower) {
                let raw = rhs.trim().to_owned();
                let value = parse_leading_number(&raw);
                out.push(PenaltyConstant {
                    name: name.to_owned(),
                    value,
                    raw,
                });
            }
        }
        let lower_line = raw_trimmed.to_ascii_lowercase();
        for &token in KEYWORD_TOKENS {
            if lower_line.contains(token) && seen.insert(token.to_owned()) {
                let value = find_token_number(&lower_line, token);
                out.push(PenaltyConstant {
                    name: token.to_owned(),
                    value,
                    raw: raw_trimmed.to_owned(),
                });
            }
        }
    }
    out
}

fn extract_banned_patterns(source: &str) -> Vec<String> {
    let lines: Vec<&str> = source.lines().collect();
    let mut bans = BTreeSet::new();
    let mut idx = 0;
    while idx < lines.len() {
        let trimmed = lines[idx].trim();
        if let Some((lhs, rhs_start)) = split_assignment(trimmed) {
            let name = lhs.strip_prefix("export ").unwrap_or(lhs).trim();
            if name.starts_with("BAN_PAT") || name.starts_with("BANNED_") || name == "FORBIDDEN" {
                let expr = collect_logical_expression(&lines, idx, rhs_start);
                let literals = extract_quoted_literals(&expr);
                if literals.is_empty() {
                    let cleaned = expr.trim();
                    if !cleaned.is_empty() {
                        bans.insert(cleaned.to_owned());
                    }
                } else {
                    for lit in literals {
                        if !lit.is_empty() {
                            bans.insert(lit);
                        }
                    }
                }
            }
        }
        idx += 1;
    }
    bans.into_iter().collect()
}

fn extract_timeout_literals(source: &str) -> Vec<f64> {
    let mut found = Vec::new();
    let mut seen_bits = BTreeSet::new();
    let mut push_val = |v: f64| {
        if v.is_finite() && v > 0.0 && seen_bits.insert(v.to_bits()) {
            found.push(v);
        }
    };

    for line in source.lines() {
        let trimmed = strip_inline_comment(line.trim());
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        for key in ["timeout=", "timeout =", "timeout_sec=", "timeout_secs="] {
            if let Some(pos) = lower.find(key) {
                let after = trimmed[pos + key.len()..].trim_start();
                if let Some(v) = parse_leading_number(after) {
                    push_val(v);
                }
            }
        }
        if let Some((lhs, rhs)) = split_assignment(trimmed) {
            let lname = lhs.strip_prefix("export ").unwrap_or(lhs).trim();
            let llow = lname.to_ascii_lowercase();
            if llow.contains("timeout")
                && is_simple_ident(lname)
                && let Some(v) = parse_leading_number(rhs.trim())
            {
                let secs = if llow.ends_with("_ms") { v / 1000.0 } else { v };
                push_val(secs);
            }
        }
        // Parse GNU coreutils `timeout [-k dur] <duration> <cmd>` invocations.
        let words: Vec<&str> = trimmed.split_whitespace().collect();
        for (i, w) in words.iter().enumerate() {
            if *w == "timeout" {
                let mut j = i + 1;
                while j < words.len() && words[j].starts_with('-') {
                    if matches!(words[j], "-k" | "-s" | "--kill-after" | "--signal") {
                        j += 2;
                    } else {
                        j += 1;
                    }
                }
                if j < words.len()
                    && let Some(secs) = parse_duration_secs(words[j])
                {
                    push_val(secs);
                }
            }
        }
    }
    found
}

fn extract_platform_flags(source: &str) -> Vec<String> {
    const KNOWN_PLATFORMS: &[&str] = &[
        "linux/amd64",
        "linux/arm64",
        "linux/arm/v7",
        "darwin/arm64",
        "darwin/amd64",
    ];
    let mut flags = BTreeSet::new();
    let lower = source.to_ascii_lowercase();
    for &plat in KNOWN_PLATFORMS {
        if lower.contains(plat) {
            flags.insert(plat.to_owned());
        }
    }
    // Also pick up custom `--platform <val>` or `--platform=<val>`.
    for token in source.split_whitespace() {
        if let Some(val) = token.strip_prefix("--platform=") {
            let cleaned = val.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ')'));
            if !cleaned.is_empty() {
                flags.insert(cleaned.to_owned());
            }
        }
    }
    flags.into_iter().collect()
}

fn collect_logical_expression(lines: &[&str], start_idx: usize, first_rhs: &str) -> String {
    let mut buf = strip_inline_comment(first_rhs).trim().to_owned();
    let mut depth = paren_balance(&buf);
    let mut idx = start_idx + 1;
    let mut continued = buf.ends_with('\\');
    if continued {
        buf.pop();
    }
    while idx < lines.len() && (depth > 0 || continued) && idx - start_idx < 24 {
        let next = strip_inline_comment(lines[idx]).trim();
        continued = next.ends_with('\\');
        let slice = if continued {
            next.trim_end_matches('\\').trim()
        } else {
            next
        };
        if !slice.is_empty() {
            if !buf.is_empty() {
                buf.push(' ');
            }
            buf.push_str(slice);
            depth += paren_balance(slice);
        }
        idx += 1;
    }
    buf
}

fn strip_outer_parens(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim();
        if !(trimmed.starts_with('(') && trimmed.ends_with(')')) {
            return trimmed;
        }
        let mut depth = 0isize;
        let mut wraps_all = true;
        for (idx, ch) in trimmed.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 && idx + ch.len_utf8() < trimmed.len() {
                        wraps_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_all && depth == 0 {
            s = &trimmed[1..trimmed.len() - 1];
        } else {
            return trimmed;
        }
    }
}

fn paren_balance(s: &str) -> isize {
    let mut depth = 0isize;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in s.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && quote.is_some() {
            escaped = true;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => quote = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
    }
    depth
}

fn split_additive_terms(expr: &str) -> Vec<String> {
    let expr = strip_outer_parens(expr);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0isize;
    let mut quote: Option<char> = None;
    for ch in expr.chars() {
        if let Some(q) = quote {
            cur.push(ch);
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => {
                quote = Some(ch);
                cur.push(ch);
            }
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(ch);
            }
            '+' if depth == 0 => {
                let t = cur.trim();
                if !t.is_empty() {
                    out.push(t.to_owned());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_owned());
    }
    out
}

fn parse_weighted_factor(term: &str) -> (String, Option<f64>) {
    let parts: Vec<&str> = term.split('*').map(str::trim).collect();
    if parts.len() == 2 {
        if let Some(w) = parse_leading_number(parts[0]) {
            return (clean_term_name(parts[1]), Some(w));
        }
        if let Some(w) = parse_leading_number(parts[1]) {
            return (clean_term_name(parts[0]), Some(w));
        }
    }
    (clean_term_name(term), None)
}

fn clean_term_name(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c| c == '(' || c == ')');
    let ident = take_ident(trimmed);
    if !ident.is_empty() {
        ident.to_owned()
    } else {
        truncate_chars(trimmed, 32)
    }
}

fn extract_quoted_literals(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\'' || ch == '"' {
            let quote = ch;
            let mut j = i + 1;
            let mut lit = String::new();
            while j < chars.len() {
                if chars[j] == '\\' && j + 1 < chars.len() {
                    lit.push(chars[j]);
                    lit.push(chars[j + 1]);
                    j += 2;
                    continue;
                }
                if chars[j] == quote {
                    break;
                }
                lit.push(chars[j]);
                j += 1;
            }
            if j < chars.len() {
                out.push(lit);
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn split_assignment(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'=' {
            let prev = i.checked_sub(1).map(|idx| bytes[idx]);
            let next = bytes.get(i + 1).copied();
            if matches!(prev, Some(b'=' | b'!' | b'<' | b'>')) || next == Some(b'=') {
                continue;
            }
            return Some((&line[..i], &line[i + 1..]));
        }
    }
    None
}

fn strip_inline_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && quote.is_some() {
            escaped = true;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => quote = Some(ch),
            '#' => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn take_ident(s: &str) -> &str {
    let end = s
        .char_indices()
        .find(|(_, c)| !(c.is_ascii_alphanumeric() || *c == '_'))
        .map_or(s.len(), |(i, _)| i);
    &s[..end]
}

fn is_simple_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_leading_number(s: &str) -> Option<f64> {
    let trimmed = s.trim_start().trim_matches(|c| c == '"' || c == '\'');
    let end = trimmed
        .char_indices()
        .take_while(|(i, c)| {
            c.is_ascii_digit()
                || *c == '.'
                || *c == '_'
                || (*i == 0 && (*c == '-' || *c == '+'))
                || *c == 'e'
                || *c == 'E'
                || (*i > 0
                    && (*c == '-' || *c == '+')
                    && trimmed.as_bytes()[i - 1].eq_ignore_ascii_case(&b'e'))
        })
        .last()
        .map(|(i, c)| i + c.len_utf8())?;
    let token = trimmed[..end].replace('_', "");
    token.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_duration_secs(raw: &str) -> Option<f64> {
    let cleaned = raw.trim_matches(|c: char| matches!(c, '"' | '\'' | ';'));
    if let Some(num) = cleaned.strip_suffix('s') {
        return num
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0);
    }
    if let Some(num) = cleaned.strip_suffix('m') {
        return num
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v * 60.0);
    }
    cleaned
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
}

fn find_token_number(lower_line: &str, token: &str) -> Option<f64> {
    let pos = lower_line.find(token)?;
    let tail = lower_line[pos + token.len()..].trim_start();
    let tail = tail.strip_prefix('=').or_else(|| tail.strip_prefix(':'))?;
    parse_leading_number(tail)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_owned();
    }
    s.chars().take(max_chars).collect()
}
