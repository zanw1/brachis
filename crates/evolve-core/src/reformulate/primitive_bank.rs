//! Top-down MDL anti-unification primitive extraction across high-scoring archive programs.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Programming language of a candidate source artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceLang {
    Python,
    Rust,
}

impl SourceLang {
    /// Returns the canonical snake_case identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Rust => "rust",
        }
    }
}

/// High-scoring archive candidate submitted for primitive discovery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateSource {
    pub candidate_id: String,
    pub score: f64,
    pub code: String,
    pub language: SourceLang,
}

/// Reusable stateless primitive extracted by MDL anti-unification (SQLite-serializable).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedPrimitive {
    pub id: String,
    pub name: String,
    pub language: SourceLang,
    pub arity: usize,
    pub param_types: Vec<String>,
    pub return_type: String,
    pub body_sexpr: String,
    pub body_size: usize,
    pub occurrence_count: usize,
    pub source_candidate_ids: Vec<String>,
    pub mdl_utility: i64,
    pub verified: bool,
    pub verification_note: Option<String>,
}

/// Configuration thresholds for [`VerifiedPrimitiveBank`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrimitiveBankConfig {
    pub min_candidates: usize,
    pub min_body_size: usize,
    pub min_utility: i64,
    pub max_primitives: usize,
    pub top_archive_limit: usize,
}

impl Default for PrimitiveBankConfig {
    fn default() -> Self {
        Self {
            min_candidates: 2,
            min_body_size: 4,
            min_utility: 1,
            max_primitives: 32,
            top_archive_limit: 24,
        }
    }
}

/// Bank of MDL-extracted, optionally verified algorithmic primitives persisted across generations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedPrimitiveBank {
    config: PrimitiveBankConfig,
    primitives: Vec<ExtractedPrimitive>,
}

impl Default for VerifiedPrimitiveBank {
    fn default() -> Self {
        Self::new(PrimitiveBankConfig::default())
    }
}

impl VerifiedPrimitiveBank {
    /// Creates an empty primitive bank using `config`.
    #[must_use]
    pub fn new(config: PrimitiveBankConfig) -> Self {
        Self {
            config,
            primitives: Vec::new(),
        }
    }

    /// Returns the active extraction configuration.
    #[must_use]
    pub const fn config(&self) -> &PrimitiveBankConfig {
        &self.config
    }

    /// Returns all currently stored primitives ordered by descending MDL utility.
    #[must_use]
    pub fn primitives(&self) -> &[ExtractedPrimitive] {
        &self.primitives
    }

    /// Returns only primitives marked `verified == true`.
    #[must_use]
    pub fn verified_primitives(&self) -> Vec<&ExtractedPrimitive> {
        self.primitives.iter().filter(|p| p.verified).collect()
    }

    /// Marks the primitive matching `id` as verified or unverified.
    pub fn mark_verified(&mut self, id: &str, verified: bool, note: Option<String>) -> bool {
        if let Some(item) = self.primitives.iter_mut().find(|p| p.id == id) {
            item.verified = verified;
            item.verification_note = note;
            return true;
        }
        false
    }

    /// Parses helper functions from the highest-scoring candidates and extracts MDL primitives.
    pub fn extract_from_candidates(
        &mut self,
        candidates: &[CandidateSource],
    ) -> Vec<ExtractedPrimitive> {
        let mut sorted: Vec<&CandidateSource> = candidates.iter().collect();
        sorted.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.candidate_id.cmp(&b.candidate_id))
        });
        sorted.truncate(self.config.top_archive_limit);

        let mut parsed_fns = Vec::new();
        for cand in sorted {
            let helpers = match cand.language {
                SourceLang::Python => parse_python_helpers(&cand.code),
                SourceLang::Rust => parse_rust_helpers(&cand.code),
            };
            for helper in helpers {
                let normalized = normalize_sexpr_tree(&helper.body_expr, &helper.params);
                let size = normalized.size();
                if size >= self.config.min_body_size {
                    parsed_fns.push(ParsedHelper {
                        candidate_id: cand.candidate_id.clone(),
                        language: cand.language,
                        name: helper.name,
                        param_types: helper.param_types,
                        return_type: helper.return_type,
                        tree: normalized,
                    });
                }
            }
        }

        let mut discovered: BTreeMap<String, ExtractedPrimitive> = BTreeMap::new();

        // 1. Exact structural matches shared across distinct candidates.
        let mut exact_groups: BTreeMap<(SourceLang, String), Vec<&ParsedHelper>> = BTreeMap::new();
        for helper in &parsed_fns {
            exact_groups
                .entry((helper.language, helper.tree.to_sexpr()))
                .or_default()
                .push(helper);
        }
        for ((lang, sexpr), group) in exact_groups {
            let cands: BTreeSet<String> = group.iter().map(|h| h.candidate_id.clone()).collect();
            if cands.len() < self.config.min_candidates {
                continue;
            }
            let first = group[0];
            let body_size = first.tree.size();
            let arity = first.param_types.len();
            let utility = mdl_compression_utility(body_size, arity, cands.len());
            if utility < self.config.min_utility {
                continue;
            }
            let id = primitive_id(lang, &sexpr, &first.param_types, &first.return_type);
            let name = sanitize_primitive_name(&first.name, &id);
            discovered.insert(
                id.clone(),
                ExtractedPrimitive {
                    id,
                    name,
                    language: lang,
                    arity,
                    param_types: first.param_types.clone(),
                    return_type: first.return_type.clone(),
                    body_sexpr: sexpr,
                    body_size,
                    occurrence_count: cands.len(),
                    source_candidate_ids: cands.into_iter().collect(),
                    mdl_utility: utility,
                    verified: false,
                    verification_note: None,
                },
            );
        }

        // 2. Pairwise top-down anti-unification across distinct candidates of the same language.
        let mut patterns: BTreeMap<(SourceLang, String), AntiUnifiedPattern> = BTreeMap::new();
        for i in 0..parsed_fns.len() {
            for j in (i + 1)..parsed_fns.len() {
                let a = &parsed_fns[i];
                let b = &parsed_fns[j];
                if a.language != b.language || a.candidate_id == b.candidate_id {
                    continue;
                }
                let mut hole_map = BTreeMap::new();
                let mut next_hole = 0usize;
                let au = anti_unify(&a.tree, &b.tree, &mut hole_map, &mut next_hole);
                let size = au.size();
                // Skip degenerate single-hole templates or tiny fragments.
                if size < self.config.min_body_size || matches!(au, SExpr::Hole(_)) {
                    continue;
                }
                let sexpr = au.to_sexpr();
                let ptypes = if next_hole > 0 {
                    vec!["any".to_owned(); next_hole]
                } else {
                    a.param_types.clone()
                };
                patterns
                    .entry((a.language, sexpr))
                    .or_insert_with(|| AntiUnifiedPattern {
                        tree: au,
                        hole_count: next_hole,
                        sample_name: a.name.clone(),
                        param_types: ptypes,
                        return_type: a.return_type.clone(),
                    });
            }
        }

        for ((lang, sexpr), pat_info) in patterns {
            let mut matching_cands = BTreeSet::new();
            for helper in &parsed_fns {
                if helper.language != lang {
                    continue;
                }
                let mut bindings = BTreeMap::new();
                if matches_pattern(&pat_info.tree, &helper.tree, &mut bindings) {
                    matching_cands.insert(helper.candidate_id.clone());
                }
            }
            if matching_cands.len() < self.config.min_candidates {
                continue;
            }
            let body_size = pat_info.tree.size();
            let arity = if pat_info.hole_count > 0 {
                pat_info.hole_count
            } else {
                pat_info.param_types.len()
            };
            let utility = mdl_compression_utility(body_size, arity, matching_cands.len());
            if utility < self.config.min_utility {
                continue;
            }
            let id = primitive_id(lang, &sexpr, &pat_info.param_types, &pat_info.return_type);
            let candidate = ExtractedPrimitive {
                id: id.clone(),
                name: sanitize_primitive_name(&pat_info.sample_name, &id),
                language: lang,
                arity,
                param_types: pat_info.param_types,
                return_type: pat_info.return_type,
                body_sexpr: sexpr,
                body_size,
                occurrence_count: matching_cands.len(),
                source_candidate_ids: matching_cands.into_iter().collect(),
                mdl_utility: utility,
                verified: false,
                verification_note: None,
            };
            discovered
                .entry(id)
                .and_modify(|existing| {
                    if candidate.mdl_utility > existing.mdl_utility {
                        *existing = candidate.clone();
                    }
                })
                .or_insert(candidate);
        }

        let mut merged: BTreeMap<String, ExtractedPrimitive> = self
            .primitives
            .drain(..)
            .map(|p| (p.id.clone(), p))
            .collect();
        for (id, item) in discovered {
            merged
                .entry(id)
                .and_modify(|prev| {
                    let was_verified = prev.verified;
                    let prev_note = prev.verification_note.clone();
                    if item.mdl_utility >= prev.mdl_utility {
                        *prev = item.clone();
                        prev.verified = was_verified;
                        prev.verification_note = prev_note;
                    }
                })
                .or_insert(item);
        }

        let mut out: Vec<ExtractedPrimitive> = merged.into_values().collect();
        out.sort_by(|a, b| {
            b.mdl_utility
                .cmp(&a.mdl_utility)
                .then_with(|| b.occurrence_count.cmp(&a.occurrence_count))
                .then_with(|| a.id.cmp(&b.id))
        });
        out.truncate(self.config.max_primitives);
        self.primitives = out.clone();
        out
    }

    /// Formats a concise textual digest of top primitives for prompt injection.
    #[must_use]
    pub fn format_library_digest(&self, max_items: usize) -> String {
        self.primitives
            .iter()
            .take(max_items)
            .map(|p| {
                format!(
                    "{}({}) -> {} [util={}, occ={}, verified={}] {}",
                    p.name,
                    p.param_types.join(", "),
                    p.return_type,
                    p.mdl_utility,
                    p.occurrence_count,
                    p.verified,
                    p.body_sexpr
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Computes top-down MDL compression utility `U(A; C) = (size(B) - arity(A) - 1) * |occ| - size(B)`.
#[must_use]
pub const fn mdl_compression_utility(body_size: usize, arity: usize, occurrences: usize) -> i64 {
    let b = body_size as i64;
    let a = arity as i64;
    let occ = occurrences as i64;
    (b - a - 1) * occ - b
}

#[derive(Debug, Clone)]
struct RawHelper {
    name: String,
    params: Vec<String>,
    param_types: Vec<String>,
    return_type: String,
    body_expr: String,
}

#[derive(Debug, Clone)]
struct AntiUnifiedPattern {
    tree: SExpr,
    hole_count: usize,
    sample_name: String,
    param_types: Vec<String>,
    return_type: String,
}

#[derive(Debug, Clone)]
struct ParsedHelper {
    candidate_id: String,
    language: SourceLang,
    name: String,
    param_types: Vec<String>,
    return_type: String,
    tree: SExpr,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SExpr {
    Atom(String),
    Hole(usize),
    List(String, Vec<SExpr>),
}

impl SExpr {
    fn size(&self) -> usize {
        match self {
            Self::Atom(_) | Self::Hole(_) => 1,
            Self::List(_, children) => 1 + children.iter().map(Self::size).sum::<usize>(),
        }
    }

    fn to_sexpr(&self) -> String {
        match self {
            Self::Atom(s) => s.clone(),
            Self::Hole(i) => format!("?h{i}"),
            Self::List(head, children) => {
                if children.is_empty() {
                    format!("({head})")
                } else {
                    let args = children
                        .iter()
                        .map(Self::to_sexpr)
                        .collect::<Vec<_>>()
                        .join(" ");
                    format!("({head} {args})")
                }
            }
        }
    }
}

fn anti_unify(
    lhs: &SExpr,
    rhs: &SExpr,
    hole_map: &mut BTreeMap<(SExpr, SExpr), usize>,
    next_hole: &mut usize,
) -> SExpr {
    if lhs == rhs {
        return lhs.clone();
    }
    if let (SExpr::List(hl, cl), SExpr::List(hr, cr)) = (lhs, rhs)
        && hl == hr
        && cl.len() == cr.len()
    {
        let merged = cl
            .iter()
            .zip(cr.iter())
            .map(|(x, y)| anti_unify(x, y, hole_map, next_hole))
            .collect();
        return SExpr::List(hl.clone(), merged);
    }
    let key = (lhs.clone(), rhs.clone());
    if let Some(&hole_idx) = hole_map.get(&key) {
        return SExpr::Hole(hole_idx);
    }
    let hole_idx = *next_hole;
    *next_hole += 1;
    hole_map.insert(key, hole_idx);
    SExpr::Hole(hole_idx)
}

fn matches_pattern(pat: &SExpr, target: &SExpr, bindings: &mut BTreeMap<usize, SExpr>) -> bool {
    match pat {
        SExpr::Hole(i) => {
            if let Some(prev) = bindings.get(i) {
                prev == target
            } else {
                bindings.insert(*i, target.clone());
                true
            }
        }
        SExpr::Atom(a) => matches!(target, SExpr::Atom(b) if a == b),
        SExpr::List(hp, cp) => match target {
            SExpr::List(ht, ct) if hp == ht && cp.len() == ct.len() => cp
                .iter()
                .zip(ct.iter())
                .all(|(p, t)| matches_pattern(p, t, bindings)),
            _ => false,
        },
    }
}

fn parse_python_helpers(code: &str) -> Vec<RawHelper> {
    let lines: Vec<&str> = code.lines().collect();
    let mut helpers = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let raw_line = lines[i];
        let trimmed = raw_line.trim_start();
        let base_indent = raw_line.len() - trimmed.len();
        if let Some(after_def) = trimmed.strip_prefix("def ")
            && let Some(open) = after_def.find('(')
            && let Some(close) = after_def[open..].find(')')
        {
            let name = after_def[..open].trim().to_owned();
            let params_raw = &after_def[open + 1..open + close];
            let tail = &after_def[open + close + 1..];
            let return_type = tail
                .split_once("->")
                .map(|(_, r)| r.trim_end_matches(':').trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "any".to_owned());
            let (params, param_types) = parse_param_list(params_raw, SourceLang::Python);

            let mut body_lines = Vec::new();
            let mut j = i + 1;
            while j < lines.len() {
                let bl = lines[j];
                let bt = bl.trim();
                if bt.is_empty() || bt.starts_with('#') {
                    j += 1;
                    continue;
                }
                let indent = bl.len() - bl.trim_start().len();
                if indent <= base_indent {
                    break;
                }
                body_lines.push(bt.to_owned());
                j += 1;
            }
            if !name.is_empty() && !body_lines.is_empty() {
                helpers.push(RawHelper {
                    name,
                    params,
                    param_types,
                    return_type,
                    body_expr: body_lines.join(" ; "),
                });
            }
            i = j;
            continue;
        }
        i += 1;
    }
    helpers
}

fn parse_rust_helpers(code: &str) -> Vec<RawHelper> {
    let mut helpers = Vec::new();
    let bytes = code.as_bytes();
    let mut pos = 0;
    while let Some(rel) = code[pos..].find("fn ") {
        let abs = pos + rel;
        let prev_ok = abs == 0 || {
            let b = bytes[abs - 1];
            !b.is_ascii_alphanumeric() && b != b'_'
        };
        if !prev_ok {
            pos = abs + 3;
            continue;
        }
        let after = &code[abs + 3..];
        let Some(open) = after.find('(') else {
            break;
        };
        let name = after[..open].trim().to_owned();
        if !is_ident(&name) {
            pos = abs + 3;
            continue;
        }
        let Some(close) = find_matching_delim(&after[open..], '(', ')') else {
            break;
        };
        let params_raw = &after[open + 1..open + close];
        let sig_tail = &after[open + close + 1..];
        let Some(brace_rel) = sig_tail.find('{') else {
            pos = abs + 3;
            continue;
        };
        let ret_part = sig_tail[..brace_rel].trim();
        let return_type = ret_part
            .split_once("->")
            .map(|(_, r)| r.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "()".to_owned());
        let brace_slice = &sig_tail[brace_rel..];
        let Some(brace_end) = find_matching_delim(brace_slice, '{', '}') else {
            break;
        };
        let body_raw = brace_slice[1..brace_end].trim();
        let (params, param_types) = parse_param_list(params_raw, SourceLang::Rust);
        if !body_raw.is_empty() {
            let compact = body_raw
                .lines()
                .map(|l| strip_rust_comment(l).trim())
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            helpers.push(RawHelper {
                name,
                params,
                param_types,
                return_type,
                body_expr: compact,
            });
        }
        pos = abs + 3 + open + close + 1 + brace_rel + brace_end + 1;
    }
    helpers
}

fn parse_param_list(raw: &str, lang: SourceLang) -> (Vec<String>, Vec<String>) {
    let mut names = Vec::new();
    let mut types = Vec::new();
    for piece in raw.split(',') {
        let p = piece.trim();
        if p.is_empty() || p == "self" || p == "&self" || p == "&mut self" {
            continue;
        }
        let p = p.strip_prefix("mut ").unwrap_or(p);
        if let Some((n, t)) = p.split_once(':') {
            let clean_name = n.trim();
            let clean_type = t.split('=').next().unwrap_or("any").trim();
            if is_ident(clean_name) {
                names.push(clean_name.to_owned());
                types.push(if clean_type.is_empty() {
                    "any".to_owned()
                } else {
                    clean_type.to_owned()
                });
            }
        } else {
            let clean_name = p.split('=').next().unwrap_or("").trim();
            if is_ident(clean_name) {
                names.push(clean_name.to_owned());
                types.push(match lang {
                    SourceLang::Python => "any".to_owned(),
                    SourceLang::Rust => "unknown".to_owned(),
                });
            }
        }
    }
    (names, types)
}

fn normalize_sexpr_tree(body: &str, params: &[String]) -> SExpr {
    let tokens = tokenize_code(body);
    let mut locals: BTreeMap<String, String> = BTreeMap::new();
    let mut next_var = 0usize;
    for p in params {
        if !locals.contains_key(p) {
            locals.insert(p.clone(), format!("v{next_var}"));
            next_var += 1;
        }
    }
    let stmts = split_statements(&tokens);
    let mut nodes = Vec::new();
    for stmt in stmts {
        if !stmt.is_empty() {
            nodes.push(parse_stmt_tokens(stmt, &mut locals, &mut next_var));
        }
    }
    match nodes.len() {
        0 => SExpr::Atom("empty".to_owned()),
        1 => nodes.remove(0),
        _ => SExpr::List("seq".to_owned(), nodes),
    }
}

fn parse_stmt_tokens(
    tokens: &[String],
    locals: &mut BTreeMap<String, String>,
    next_var: &mut usize,
) -> SExpr {
    if tokens.first().map(String::as_str) == Some("return") {
        let rest = &tokens[1..];
        let inner = parse_expr_tokens(rest, locals, next_var);
        return SExpr::List("return".to_owned(), vec![inner]);
    }
    if tokens.first().map(String::as_str) == Some("let") {
        let offset = if tokens.get(1).map(String::as_str) == Some("mut") {
            2
        } else {
            1
        };
        if let Some(eq_pos) = tokens.iter().position(|t| t == "=")
            && eq_pos > offset
        {
            let name = &tokens[offset];
            let slot = assign_local(name, locals, next_var);
            let rhs = parse_expr_tokens(&tokens[eq_pos + 1..], locals, next_var);
            return SExpr::List("bind".to_owned(), vec![SExpr::Atom(slot), rhs]);
        }
    }
    if let Some(eq_pos) = tokens.iter().position(|t| t == "=")
        && eq_pos == 1
        && is_ident(&tokens[0])
    {
        let slot = assign_local(&tokens[0], locals, next_var);
        let rhs = parse_expr_tokens(&tokens[2..], locals, next_var);
        return SExpr::List("bind".to_owned(), vec![SExpr::Atom(slot), rhs]);
    }
    parse_expr_tokens(tokens, locals, next_var)
}

fn parse_expr_tokens(
    tokens: &[String],
    locals: &mut BTreeMap<String, String>,
    next_var: &mut usize,
) -> SExpr {
    let mut parser = ExprParser {
        tokens,
        pos: 0,
        locals,
        next_var,
    };
    parser.parse_bin(0)
}

struct ExprParser<'a> {
    tokens: &'a [String],
    pos: usize,
    locals: &'a mut BTreeMap<String, String>,
    next_var: &'a mut usize,
}

impl ExprParser<'_> {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.pos).map(String::as_str)
    }

    fn parse_bin(&mut self, min_prec: u8) -> SExpr {
        let mut lhs = self.parse_unary();
        while let Some(op) = self.peek() {
            let Some(prec) = bin_precedence(op) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            let op_name = op.to_owned();
            self.pos += 1;
            let rhs = self.parse_bin(prec + 1);
            lhs = SExpr::List(op_name, vec![lhs, rhs]);
        }
        lhs
    }

    fn parse_unary(&mut self) -> SExpr {
        if let Some(tok) = self.peek()
            && matches!(tok, "~" | "-" | "!" | "not")
        {
            let op = tok.to_owned();
            self.pos += 1;
            let inner = self.parse_unary();
            return SExpr::List(format!("u_{op}"), vec![inner]);
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> SExpr {
        let mut node = self.parse_primary();
        loop {
            if self.peek() == Some("(") {
                self.pos += 1;
                let mut args = vec![node];
                while let Some(tok) = self.peek() {
                    if tok == ")" {
                        self.pos += 1;
                        break;
                    }
                    args.push(self.parse_bin(0));
                    if self.peek() == Some(",") {
                        self.pos += 1;
                    }
                }
                node = SExpr::List("call".to_owned(), args);
            } else if self.peek() == Some(".") {
                self.pos += 1;
                let method = self.peek().unwrap_or("field").to_owned();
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
                        args.push(self.parse_bin(0));
                        if self.peek() == Some(",") {
                            self.pos += 1;
                        }
                    }
                    node = SExpr::List(format!("method_{method}"), args);
                } else {
                    node = SExpr::List(format!("attr_{method}"), vec![node]);
                }
            } else {
                break;
            }
        }
        node
    }

    fn parse_primary(&mut self) -> SExpr {
        let Some(tok) = self.peek().map(str::to_owned) else {
            return SExpr::Atom("empty".to_owned());
        };
        self.pos += 1;
        if tok == "(" {
            let inner = self.parse_bin(0);
            if self.peek() == Some(")") {
                self.pos += 1;
            }
            return inner;
        }
        if is_numeric_literal(&tok) {
            return SExpr::Atom(tok);
        }
        if is_reserved_or_builtin(&tok) {
            return SExpr::Atom(tok);
        }
        if is_ident(&tok) {
            let slot = assign_local(&tok, self.locals, self.next_var);
            return SExpr::Atom(slot);
        }
        SExpr::Atom(tok)
    }
}

fn assign_local(name: &str, locals: &mut BTreeMap<String, String>, next_var: &mut usize) -> String {
    if let Some(existing) = locals.get(name) {
        return existing.clone();
    }
    let slot = format!("v{}", *next_var);
    *next_var += 1;
    locals.insert(name.to_owned(), slot.clone());
    slot
}

fn bin_precedence(op: &str) -> Option<u8> {
    match op {
        "or" | "||" => Some(1),
        "and" | "&&" => Some(2),
        "==" | "!=" | "<" | "<=" | ">" | ">=" => Some(3),
        "|" => Some(4),
        "^" => Some(5),
        "&" => Some(6),
        "<<" | ">>" => Some(7),
        "+" | "-" => Some(8),
        "*" | "/" | "//" | "%" => Some(9),
        _ => None,
    }
}

fn tokenize_code(code: &str) -> Vec<String> {
    let chars: Vec<char> = code.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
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
                "==" | "!=" | "<=" | ">=" | "<<" | ">>" | "//" | "&&" | "||"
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

fn split_statements(tokens: &[String]) -> Vec<&[String]> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, tok) in tokens.iter().enumerate() {
        if tok == ";" {
            if i > start {
                out.push(&tokens[start..i]);
            }
            start = i + 1;
        }
    }
    if start < tokens.len() {
        out.push(&tokens[start..]);
    }
    out
}

fn find_matching_delim(s: &str, open: char, close: char) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, ch) in s.char_indices() {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn strip_rust_comment(line: &str) -> &str {
    line.split_once("//").map_or(line, |(head, _)| head)
}

fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_numeric_literal(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_digit())
}

fn is_reserved_or_builtin(tok: &str) -> bool {
    matches!(
        tok,
        "return"
            | "if"
            | "else"
            | "elif"
            | "for"
            | "while"
            | "in"
            | "and"
            | "or"
            | "not"
            | "let"
            | "mut"
            | "True"
            | "False"
            | "true"
            | "false"
            | "None"
            | "min"
            | "max"
            | "abs"
            | "len"
            | "sum"
            | "range"
    )
}

fn primitive_id(lang: SourceLang, sexpr: &str, param_types: &[String], ret_type: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(lang.as_str().as_bytes());
    hasher.update(b"|");
    hasher.update(sexpr.as_bytes());
    hasher.update(b"|");
    hasher.update(param_types.join(",").as_bytes());
    hasher.update(b"|");
    hasher.update(ret_type.as_bytes());
    let digest = hasher.finalize();
    let hex: String = digest.iter().take(6).map(|b| format!("{b:02x}")).collect();
    format!("prim_{hex}")
}

fn sanitize_primitive_name(raw: &str, id: &str) -> String {
    let cleaned: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let compact = cleaned
        .split('_')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    let suffix = id.strip_prefix("prim_").unwrap_or(id);
    if compact.is_empty() {
        format!("helper_{suffix}")
    } else {
        // Drop any accidental trailing version marker like `_v2` from imported user helper names.
        let stem = strip_trailing_version_marker(&compact);
        format!("{stem}_{suffix}")
    }
}

fn strip_trailing_version_marker(s: &str) -> &str {
    if let Some((head, tail)) = s.rsplit_once('_')
        && tail.starts_with('v')
        && tail.len() > 1
        && tail[1..].chars().all(|c| c.is_ascii_digit())
    {
        return head;
    }
    s
}
