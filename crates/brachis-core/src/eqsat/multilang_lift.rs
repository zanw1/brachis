//! Multi-language `aegraph` lifting (C, C++, CUDA, Go alongside Python & Rust),
//! hotness-ranked expression extraction (`loop_depth^2 * occurrences`), and automatic
//! guarded domain-fact inference (`non_negative`, `positive`, `power_of_two`, `bitmask_width`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::aegraph::{AeArena, AeId, AeNode, AegraphFunc, AegraphLang, SsaStmt};
use super::ir::IntervalBound;
use super::{EqSatConfig, normalize_kernel_expr_input_for_lang};

/// Extracted pure expression ranked by loop hotness (`(max_loop_depth^2 * occurrences).max(1)`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankedExtractedExpr {
    /// Canonical expression string normalized for `KernelLang` / `egglog`.
    pub expr: String,
    /// Maximum loop nesting depth at which this expression appears (`0` = preheader/footer).
    pub max_loop_depth: usize,
    /// Total syntactic occurrences inside the lifted function.
    pub occurrences: usize,
    /// Priority score `(max_loop_depth^2 * occurrences).max(1)`.
    pub hotness_score: usize,
}

/// Automatically inferred variable domain facts enabling guarded `egglog` rewrite rules.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferredDomainFacts {
    /// Variables proven `>= 0` (from `range(n)`, `len(...)`, `.bit_count()`, unsigned types, etc.).
    #[serde(default)]
    pub non_negative_vars: BTreeSet<String>,
    /// Variables proven `> 0` (from `range(1, n)`, `1 << k`, `if x > 0`, `NonZeroU*`, `blockDim`, etc.).
    #[serde(default)]
    pub positive_vars: BTreeSet<String>,
    /// Variables proven to be exact powers of two (`1 << k`, `1u << k`, `1ULL << k`).
    #[serde(default)]
    pub power_of_two_vars: BTreeSet<String>,
    /// Bitmask width upper bounds (`var -> width_bits`, e.g. `u32 => 32`, `x & 0xff => 8`).
    #[serde(default)]
    pub bitmask_widths: BTreeMap<String, u32>,
}

impl InferredDomainFacts {
    /// Returns `true` when no domain facts were inferred.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.non_negative_vars.is_empty()
            && self.positive_vars.is_empty()
            && self.power_of_two_vars.is_empty()
            && self.bitmask_widths.is_empty()
    }

    /// Converts inferred facts into sound [`IntervalBound`] entries for [`EqSatConfig::var_bounds`].
    #[must_use]
    pub fn to_var_bounds(&self) -> BTreeMap<String, IntervalBound> {
        let mut bounds: BTreeMap<String, IntervalBound> = BTreeMap::new();
        let all_vars: BTreeSet<&String> = self
            .non_negative_vars
            .iter()
            .chain(self.positive_vars.iter())
            .chain(self.power_of_two_vars.iter())
            .chain(self.bitmask_widths.keys())
            .collect();
        for var in all_vars {
            let is_pos = self.positive_vars.contains(var) || self.power_of_two_vars.contains(var);
            let is_nonneg = is_pos
                || self.non_negative_vars.contains(var)
                || self.bitmask_widths.contains_key(var);
            let lo = if is_pos {
                1
            } else if is_nonneg {
                0
            } else {
                i128::from(i64::MIN)
            };
            let hi = self
                .bitmask_widths
                .get(var)
                .copied()
                .map_or(i128::from(i64::MAX), |bits| {
                    if bits == 0 {
                        0
                    } else if bits < 63 {
                        (1_i128 << bits) - 1
                    } else {
                        i128::from(i64::MAX)
                    }
                })
                .max(lo);
            bounds.insert(var.clone(), IntervalBound { lo, hi });
        }
        bounds
    }

    /// Applies inferred positive variables and interval bounds onto `cfg` without discarding
    /// stronger caller-provided bounds.
    pub fn apply_to_eqsat_config(&self, cfg: &mut EqSatConfig) {
        for v in self
            .positive_vars
            .iter()
            .chain(self.power_of_two_vars.iter())
        {
            cfg.positive_vars.insert(v.clone());
        }
        for (var, inferred) in self.to_var_bounds() {
            cfg.var_bounds
                .entry(var)
                .and_modify(|existing| {
                    existing.lo = existing.lo.max(inferred.lo);
                    existing.hi = existing.hi.min(inferred.hi).max(existing.lo);
                })
                .or_insert(inferred);
        }
    }
}

/// Allocation warning patterns `(substring, advice, penalty)` per brace-delimited language.
const C_FAMILY_ALLOCS: &[(&str, &str, f64)] = &[
    ("malloc(", "hoist buffer outside hot loop", 28.0),
    ("calloc(", "hoist zeroed buffer outside hot loop", 30.0),
    ("realloc(", "pre-reserve buffer capacity outside loop", 32.0),
    ("new ", "hoist heap allocation outside hot loop", 26.0),
    (
        "std::vector",
        "pre-allocate and reuse std::vector outside loop",
        22.0,
    ),
    (
        "cudaMalloc(",
        "allocate device buffer once before kernel launch",
        45.0,
    ),
    (
        "cudaMallocManaged(",
        "hoist unified memory allocation outside loop",
        45.0,
    ),
];

const GO_ALLOCS: &[(&str, &str, f64)] = &[
    ("make(", "hoist slice/map allocation outside hot loop", 24.0),
    (
        "append(",
        "pre-allocate slice capacity to avoid growth copies",
        16.0,
    ),
    ("new(", "hoist heap allocation outside hot loop", 20.0),
];

/// Checks in-loop allocation patterns for C, C++, CUDA, and Go functions.
#[must_use]
pub fn check_multilang_allocations(body: &[SsaStmt], lang: AegraphLang) -> (Vec<String>, f64) {
    let pats = match lang {
        AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda => C_FAMILY_ALLOCS,
        AegraphLang::Go => GO_ALLOCS,
        AegraphLang::Python | AegraphLang::Rust => return (Vec::new(), 0.0),
    };
    let mut warnings = Vec::new();
    let mut penalty = 0.0;
    for stmt in body {
        let code = strip_c_comment(&stmt.text);
        for &(pat, advice, cost) in pats {
            if code.contains(pat) {
                penalty += cost;
                warnings.push(format!(
                    "line {}: `{pat}` inside {:?} loop triggers allocation overhead; {advice}",
                    stmt.line_index + 1,
                    lang
                ));
                break;
            }
        }
    }
    (warnings, penalty)
}

/// Lifts a C, C++, CUDA (`__global__`/`__device__`), or Go (`func (recv) Name(...)`) function
/// into [`AegraphFunc`] with loop nesting depths, loop variables, and SSA statements.
pub fn lift_c_family_or_go_function(
    source: &str,
    name: &str,
    lang: AegraphLang,
) -> Result<AegraphFunc, String> {
    let lines: Vec<&str> = source.lines().collect();
    let start = find_function_start(&lines, name, lang)
        .ok_or_else(|| format!("{lang:?} function `{name}` not found"))?;
    let f_ind = leading_spaces(lines[start]);
    let h_end = (start..lines.len())
        .find(|&i| strip_c_comment(lines[i]).contains('{'))
        .ok_or_else(|| format!("Unterminated {lang:?} function `{name}`"))?;
    let header_lines: Vec<String> = lines[start..=h_end]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();

    let mut brace_depth = brace_delta(lines[h_end]);
    let mut end_idx = h_end + 1;
    while end_idx < lines.len() && brace_depth > 0 {
        brace_depth += brace_delta(lines[end_idx]);
        end_idx += 1;
    }
    let body_end = end_idx.saturating_sub(1);
    let body_lines = if h_end < body_end {
        &lines[h_end + 1..body_end]
    } else {
        &[]
    };
    let close_line = lines.get(body_end).copied();
    let body_indent = body_lines
        .iter()
        .find(|l| !l.trim().is_empty())
        .map_or(f_ind + 4, |l| leading_spaces(l));

    let mut arena = AeArena::default();
    let mut pre = Vec::new();
    let mut body = Vec::new();
    let mut footer = Vec::new();
    let mut loop_header: Option<String> = None;
    let mut loop_vars: Vec<String> = Vec::new();
    let mut phase = 0u8;
    let mut outer_loop_braces = 0i32;
    let mut loop_stack: Vec<i32> = Vec::new();
    let mut block_depth = 0i32;
    let mut cond_stack: Vec<(i32, usize)> = Vec::new();
    let mut next_bg = 0usize;

    for (off, &raw) in body_lines.iter().enumerate() {
        let tr = raw.trim();
        if tr.is_empty() {
            continue;
        }
        let ind = leading_spaces(raw);
        let code = strip_c_comment(tr).trim();
        let is_loop_hdr = is_c_or_go_loop_header(code, lang);
        if phase == 0 && is_loop_hdr {
            loop_header = Some(raw.to_owned());
            loop_vars = extract_c_or_go_loop_vars(code, lang);
            phase = 1;
            outer_loop_braces = brace_delta(raw);
            block_depth = 0;
            cond_stack.clear();
            loop_stack.clear();
            continue;
        }
        let prev_outer = outer_loop_braces;
        if phase == 1 {
            outer_loop_braces += brace_delta(raw);
            let closes_do_while = code.starts_with('}') && code.contains("while");
            if (outer_loop_braces <= 0 && (code == "}" || closes_do_while))
                || (outer_loop_braces <= 0 && prev_outer == 0)
            {
                phase = 2;
                block_depth = 0;
                cond_stack.clear();
                loop_stack.clear();
            } else {
                while loop_stack.last().is_some_and(|&saved| prev_outer <= saved) {
                    loop_stack.pop();
                }
            }
        }
        if phase == 2 {
            footer.push(raw.to_owned());
            continue;
        }

        let leading_closes = code
            .bytes()
            .take_while(|&b| b == b'}' || b == b' ' || b == b'\t')
            .filter(|&b| b == b'}')
            .count() as i32;
        let entry_depth = (block_depth - leading_closes).max(0);
        let unclosed = code.trim_start_matches(['}', ' ', '\t']);
        let is_else =
            unclosed.starts_with("else if") || unclosed.starts_with("else {") || unclosed == "else";
        let is_branch_open = unclosed.starts_with("if ")
            || unclosed.starts_with("if(")
            || unclosed.starts_with("switch ")
            || unclosed.starts_with("switch(");
        let mut reused_bg = None;
        while cond_stack.last().is_some_and(|&(d, _)| d >= entry_depth) {
            reused_bg = cond_stack.pop().map(|(_, id)| id);
        }
        let after_depth = (block_depth + brace_delta(code)).max(0);
        let in_cond = !cond_stack.is_empty();
        let bg = if is_else {
            reused_bg.or_else(|| cond_stack.last().map(|&(_, id)| id))
        } else {
            cond_stack.last().map(|&(_, id)| id)
        };
        if (is_branch_open || is_else) && after_depth > entry_depth {
            let id = if is_else {
                reused_bg.unwrap_or_else(|| {
                    let cur = next_bg;
                    next_bg += 1;
                    cur
                })
            } else {
                let cur = next_bg;
                next_bg += 1;
                cur
            };
            cond_stack.push((entry_depth, id));
        }
        block_depth = after_depth;

        let mut stmt = parse_c_or_go_stmt(
            tr,
            &StmtParseCtx {
                indent: ind,
                line_index: h_end + 1 + off,
                lang,
                in_cond,
                branch_group: bg,
                block_depth: entry_depth as usize,
            },
            &mut arena,
        );
        if phase == 0 {
            stmt.loop_depth = 0;
            pre.push(stmt);
        } else if is_loop_hdr {
            for lv in extract_c_or_go_loop_vars(code, lang) {
                if !stmt.extra_targets.contains(&lv) {
                    stmt.extra_targets.push(lv);
                }
            }
            stmt.loop_depth = 1 + loop_stack.len() + 1;
            if outer_loop_braces > prev_outer {
                loop_stack.push(prev_outer);
            }
            body.push(stmt);
        } else {
            stmt.loop_depth = 1 + loop_stack.len();
            body.push(stmt);
        }
    }
    if let Some(cl) = close_line {
        footer.push(cl.to_owned());
    }

    let hdr_joined = header_lines
        .iter()
        .map(|l| strip_c_comment(l))
        .collect::<Vec<_>>()
        .join(" ");
    let params = extract_c_or_go_params(&hdr_joined, name, lang);

    Ok(AegraphFunc {
        name: name.to_owned(),
        language: lang,
        params,
        header_lines,
        body_indent,
        preheader: pre,
        loop_header,
        loop_vars,
        loop_body: body,
        footer_lines: footer,
        arena,
    })
}

/// Detects top-level function names in Python, Rust, C, C++, CUDA, or Go source files.
/// Uses the lossless `ast-grep` tree-sitter CST parser for Python, Rust, C, C++, and CUDA,
/// falling back to line scanning for Go.
#[must_use]
pub fn detect_multilang_function_names(source: &str, lang: AegraphLang) -> Vec<String> {
    if let Some(cst_names) = super::cst::cst_detect_function_names(source, lang)
        && !cst_names.is_empty()
    {
        return cst_names;
    }
    let mut names = Vec::new();
    for line in source.lines() {
        let code = strip_c_comment(line).trim();
        if code.is_empty() || code.starts_with('#') || code.starts_with("//") {
            continue;
        }
        let candidate = match lang {
            AegraphLang::Go => extract_go_fn_name(code),
            AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda => extract_c_family_fn_name(code),
            AegraphLang::Python => code
                .strip_prefix("async def ")
                .or_else(|| code.strip_prefix("def "))
                .and_then(|r| r.split('(').next())
                .map(str::trim)
                .filter(|n| is_ident(n))
                .map(str::to_owned),
            AegraphLang::Rust => {
                let after_vis = code
                    .strip_prefix("pub(crate) ")
                    .or_else(|| code.strip_prefix("pub "))
                    .unwrap_or(code);
                after_vis
                    .strip_prefix("async fn ")
                    .or_else(|| after_vis.strip_prefix("fn "))
                    .and_then(|r| r.split(['(', '<', ' ']).next())
                    .map(str::trim)
                    .filter(|n| is_ident(n))
                    .map(str::to_owned)
            }
        };
        if let Some(n) = candidate
            && !names.contains(&n)
        {
            names.push(n);
        }
    }
    names
}

/// Extracts all pure arithmetic/bitwise expressions from `pre`, `body`, and `footer_lines`,
/// ranking them descending by `(max_loop_depth^2 * occurrences).max(1)`.
#[must_use]
pub fn extract_hotness_ranked_exprs(
    pre: &[SsaStmt],
    body: &[SsaStmt],
    footer_lines: &[String],
    lang: AegraphLang,
) -> Vec<RankedExtractedExpr> {
    let is_py = lang == AegraphLang::Python;
    let mut stats: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    let mut seq = 0usize;

    let mut observe = |raw_expr: &str, depth: usize| {
        let Some(expr) = normalize_lang_expr_candidate(raw_expr, lang) else {
            return;
        };
        let entry = stats.entry(expr).or_insert_with(|| {
            let idx = seq;
            seq += 1;
            (depth, 0, idx)
        });
        entry.0 = entry.0.max(depth);
        entry.1 += 1;
    };

    for s in pre.iter().chain(body.iter()) {
        let depth = s.loop_depth;
        if s.target.is_some() {
            let rhs = strip_comment(&s.text, is_py).trim();
            observe(rhs, depth);
        } else if let Some(expr) = extract_return_or_tail_expr(&s.text, lang) {
            observe(&expr, depth);
        }
    }
    for line in footer_lines {
        if let Some(expr) = extract_return_or_tail_expr(line, lang) {
            observe(&expr, 0);
        }
    }

    let mut ranked: Vec<(RankedExtractedExpr, usize)> = stats
        .into_iter()
        .map(|(expr, (max_loop_depth, occurrences, first_idx))| {
            let hotness_score = (max_loop_depth * max_loop_depth * occurrences).max(1);
            (
                RankedExtractedExpr {
                    expr,
                    max_loop_depth,
                    occurrences,
                    hotness_score,
                },
                first_idx,
            )
        })
        .collect();
    ranked.sort_by(|(a, ia), (b, ib)| {
        b.hotness_score
            .cmp(&a.hotness_score)
            .then_with(|| b.max_loop_depth.cmp(&a.max_loop_depth))
            .then_with(|| b.occurrences.cmp(&a.occurrences))
            .then_with(|| ia.cmp(ib))
    });
    ranked.into_iter().map(|(item, _)| item).collect()
}

/// Automatically infers `non_negative`, `positive`, `power_of_two`, and `bitmask_width` facts
/// from types, loop headers (`range(n)`), `.len()`, `.bit_count()`, shifts, and unsigned qualifiers.
#[must_use]
pub fn infer_domain_facts(func: &AegraphFunc) -> InferredDomainFacts {
    let mut facts = InferredDomainFacts::default();
    let lang = func.language;
    let is_py = lang == AegraphLang::Python;
    let mut reassigned_neg_candidate: BTreeSet<String> = BTreeSet::new();

    // 1. Parameter type annotations in header lines.
    let header_joined = func
        .header_lines
        .iter()
        .map(|l| strip_comment(l, is_py))
        .collect::<Vec<_>>()
        .join(" ");
    infer_header_param_facts(&header_joined, lang, &mut facts);

    // 2. CUDA built-in grid/block coordinates.
    if lang == AegraphLang::Cuda {
        for v in ["threadIdx", "blockIdx"] {
            facts.non_negative_vars.insert(v.to_owned());
        }
        for v in ["blockDim", "gridDim"] {
            facts.positive_vars.insert(v.to_owned());
            facts.non_negative_vars.insert(v.to_owned());
        }
    }

    // 3. Loop headers (outer + nested).
    if let Some(ref lh) = func.loop_header {
        infer_loop_header_facts(strip_comment(lh, is_py).trim(), lang, &mut facts);
    }

    // 4. Statements in preheader and loop body.
    for s in func.preheader.iter().chain(func.loop_body.iter()) {
        let code = strip_comment(&s.text, is_py).trim();
        infer_loop_header_facts(code, lang, &mut facts);
        infer_guard_condition_facts(code, lang, &mut facts);
        if let Some(ref ty) = s.var_type
            && let Some(ref target) = s.target
        {
            apply_type_fact(target, ty, &mut facts);
        }
        if let Some(ref target) = s.target {
            if s.assign_op.as_deref() == Some("-=") || code.starts_with('-') || code.contains(" - ")
            {
                // Subtraction might produce negative values unless bounded by unsigned type.
                if !facts.bitmask_widths.contains_key(target) {
                    reassigned_neg_candidate.insert(target.clone());
                }
            }
            if s.assign_op.is_none() {
                infer_rhs_expr_facts(target, code, lang, &mut facts);
            }
        }
    }

    // Remove non-unsigned variables that were explicitly subtracted from positive/pow2 sets.
    for var in &reassigned_neg_candidate {
        if !facts.bitmask_widths.contains_key(var) {
            facts.power_of_two_vars.remove(var);
        }
    }
    for v in &facts.power_of_two_vars {
        facts.positive_vars.insert(v.clone());
    }
    for v in &facts.positive_vars {
        facts.non_negative_vars.insert(v.clone());
    }
    facts
}

/// Renders a C, C++, CUDA, or Go [`SsaStmt`] back into source text.
#[must_use]
pub fn render_c_family_or_go_stmt(s: &SsaStmt, lang: AegraphLang) -> String {
    let pad = " ".repeat(s.indent);
    let trimmed_text = s.text.trim_end();
    let suppress_semi = lang == AegraphLang::Go
        || trimmed_text.ends_with('{')
        || trimmed_text.ends_with('}')
        || trimmed_text.ends_with(';');
    let semi = if suppress_semi { "" } else { ";" };
    match (&s.target, &s.assign_op) {
        (Some(t), Some(op)) => format!("{pad}{t} {op} {}{semi}", s.text),
        (Some(t), None) if lang == AegraphLang::Go && s.is_let_decl => {
            format!("{pad}{t} := {}", s.text)
        }
        (Some(t), None) if s.is_let_decl => {
            let ty = s.var_type.as_deref().unwrap_or("auto");
            format!("{pad}{ty} {t} = {}{semi}", s.text)
        }
        (Some(t), None) => format!("{pad}{t} = {}{semi}", s.text),
        _ => format!("{pad}{}", s.text),
    }
}

/// Formats a hoisted invariant assignment for C, C++, CUDA, or Go.
#[must_use]
pub fn format_c_family_or_go_hoist(
    pad: &str,
    target: &str,
    rhs: &str,
    var_type: Option<&str>,
    lang: AegraphLang,
) -> String {
    match lang {
        AegraphLang::Go => format!("{pad}{target} := {rhs}"),
        AegraphLang::C => {
            let ty = var_type.unwrap_or("const long long");
            format!("{pad}{ty} {target} = {rhs};")
        }
        AegraphLang::Cpp | AegraphLang::Cuda => {
            let ty = var_type.unwrap_or("const auto");
            format!("{pad}{ty} {target} = {rhs};")
        }
        AegraphLang::Python => format!("{pad}{target} = {rhs}"),
        AegraphLang::Rust => format!("{pad}let {target} = {rhs};"),
    }
}

fn find_function_start(lines: &[&str], name: &str, lang: AegraphLang) -> Option<usize> {
    let needle_paren = format!("{name}(");
    let needle_space = format!("{name} (");
    lines.iter().position(|line| {
        let code = strip_c_comment(line).trim();
        if code.is_empty() || code.starts_with('#') {
            return false;
        }
        match lang {
            AegraphLang::Go => extract_go_fn_name(code).as_deref() == Some(name),
            AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda => {
                if !(code.contains(&needle_paren) || code.contains(&needle_space)) {
                    return false;
                }
                // Reject plain function calls / control statements / prototypes ending in `;`.
                if code.ends_with(';') {
                    return false;
                }
                extract_c_family_fn_name(code).as_deref() == Some(name)
            }
            AegraphLang::Python | AegraphLang::Rust => false,
        }
    })
}

fn extract_go_fn_name(code: &str) -> Option<String> {
    let rest = code.strip_prefix("func ")?.trim_start();
    let after_recv = if rest.starts_with('(') {
        let close = rest.find(')')?;
        rest[close + 1..].trim_start()
    } else {
        rest
    };
    let name = after_recv.split(['(', '[']).next()?.trim();
    is_ident(name).then(|| name.to_owned())
}

fn extract_c_family_fn_name(code: &str) -> Option<String> {
    let open = code.find('(')?;
    let before = code[..open].trim();
    if before.is_empty() {
        return None;
    }
    let first_word = before.split_whitespace().next()?;
    if matches!(
        first_word,
        "if" | "for" | "while" | "switch" | "catch" | "return" | "else" | "case" | "sizeof"
    ) {
        return None;
    }
    // Handle `return_type ns::func_name(` or `T *func_name(` or `__global__ void func_name(`.
    let tail = before.split_whitespace().last()?;
    let stripped = tail
        .trim_start_matches(['*', '&'])
        .rsplit("::")
        .next()
        .unwrap_or("");
    if !is_ident(stripped) {
        return None;
    }
    // Require a return type or qualifier token before the identifier (prevents bare `foo(x)` calls).
    let prefix = before.strip_suffix(tail).map(str::trim).unwrap_or("");
    let has_pointer_prefix = tail.starts_with(['*', '&']);
    if prefix.is_empty() && !has_pointer_prefix {
        return None;
    }
    Some(stripped.to_owned())
}

fn is_c_or_go_loop_header(code: &str, lang: AegraphLang) -> bool {
    let t = code.trim_start_matches(['}', ' ', '\t']);
    match lang {
        AegraphLang::Go => t == "for" || t.starts_with("for ") || t.starts_with("for{"),
        AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda => {
            t.starts_with("for ")
                || t.starts_with("for(")
                || t.starts_with("while ")
                || t.starts_with("while(")
                || t == "do"
                || t.starts_with("do ")
                || t.starts_with("do{")
        }
        AegraphLang::Python | AegraphLang::Rust => false,
    }
}

fn extract_c_or_go_loop_vars(code: &str, lang: AegraphLang) -> Vec<String> {
    let mut vars = Vec::new();
    match lang {
        AegraphLang::Go => {
            if let Some(rest) = code.strip_prefix("for ") {
                let header = rest.split('{').next().unwrap_or(rest).trim();
                if let Some((lhs, _)) = header.split_once(":=") {
                    for part in lhs.split(',') {
                        let name = part.trim();
                        if is_ident(name) && name != "_" && !vars.contains(&name.to_owned()) {
                            vars.push(name.to_owned());
                        }
                    }
                } else if let Some((init, _)) = header.split_once(';')
                    && let Some((lhs, _)) = init.split_once('=')
                {
                    let name = lhs.trim();
                    if is_ident(name) {
                        vars.push(name.to_owned());
                    }
                }
            }
        }
        AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda => {
            if let Some(open) = code.find('(')
                && let Some(close) = code.rfind(')')
                && close > open
            {
                let inner = &code[open + 1..close];
                let init = inner.split(';').next().unwrap_or("").trim();
                if let Some((lhs, _)) = init.split_once('=') {
                    let name = lhs
                        .split_whitespace()
                        .last()
                        .unwrap_or("")
                        .trim_start_matches(['*', '&']);
                    if is_ident(name) {
                        vars.push(name.to_owned());
                    }
                } else if let Some((lhs, _)) = init.split_once(':') {
                    // Range-based C++ `for (auto x : vec)`
                    let name = lhs
                        .split_whitespace()
                        .last()
                        .unwrap_or("")
                        .trim_start_matches(['*', '&']);
                    if is_ident(name) {
                        vars.push(name.to_owned());
                    }
                }
            }
        }
        AegraphLang::Python | AegraphLang::Rust => {}
    }
    vars
}

fn extract_c_or_go_params(header: &str, name: &str, lang: AegraphLang) -> Vec<String> {
    let search_from = header.find(name).unwrap_or(0);
    let tail = &header[search_from..];
    let Some(open) = tail.find('(') else {
        return Vec::new();
    };
    let Some(close) = find_matching_paren_c(tail, open) else {
        return Vec::new();
    };
    let raw_params = &tail[open + 1..close];
    let mut out = Vec::new();
    for piece in raw_params.split(',') {
        let p = piece.trim();
        if p.is_empty() || p == "void" {
            continue;
        }
        let pname = match lang {
            AegraphLang::Go => p.split_whitespace().next().unwrap_or(""),
            AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda => p
                .split('=')
                .next()
                .unwrap_or(p)
                .trim()
                .trim_end_matches("[]")
                .split_whitespace()
                .last()
                .unwrap_or("")
                .trim_start_matches(['*', '&']),
            AegraphLang::Python | AegraphLang::Rust => "",
        };
        if is_ident(pname) && !out.contains(&pname.to_owned()) {
            out.push(pname.to_owned());
        }
    }
    out
}

struct StmtParseCtx {
    indent: usize,
    line_index: usize,
    lang: AegraphLang,
    in_cond: bool,
    branch_group: Option<usize>,
    block_depth: usize,
}

/// Returns `true` when a C/C++/CUDA/Go statement line opens a block (`{`), is a label,
/// preprocessor directive, or control-flow header (`for`/`if`/`while`/`else`/`switch`/`do`)
/// that must be preserved verbatim rather than parsed as a single-statement assignment.
fn is_c_or_go_control_or_block_open(code: &str) -> bool {
    let trimmed = code.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('#')
        || trimmed.ends_with('{')
        || trimmed.ends_with(':')
        || trimmed.contains('{')
        || trimmed.contains('}')
    {
        return true;
    }
    let starts_kw = |kw: &str| {
        trimmed == kw
            || trimmed.strip_prefix(kw).is_some_and(|rest| {
                rest.starts_with(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | '{' | ':'))
            })
    };
    [
        "for",
        "if",
        "else",
        "while",
        "switch",
        "do",
        "case",
        "default",
        "return",
        "break",
        "continue",
        "goto",
        "typedef",
        "struct",
        "union",
        "enum",
        "using",
        "namespace",
        "template",
        "defer",
        "select",
    ]
    .into_iter()
    .any(starts_kw)
}

fn parse_c_or_go_stmt(tr: &str, ctx: &StmtParseCtx, arena: &mut AeArena) -> SsaStmt {
    let lang = ctx.lang;
    let mut st = SsaStmt {
        target: None,
        assign_op: None,
        text: tr.to_owned(),
        root: None,
        indent: ctx.indent,
        line_index: ctx.line_index,
        in_cond: ctx.in_cond,
        branch_group: ctx.branch_group,
        loop_depth: 1,
        extra_targets: Vec::new(),
        is_let_decl: false,
        is_mut_decl: false,
        var_type: None,
        block_depth: ctx.block_depth,
    };
    if tr.starts_with("//") || tr.starts_with("/*") {
        return st;
    }
    let code = strip_c_comment(tr).trim();
    if is_c_or_go_control_or_block_open(code) {
        return st;
    }
    let core = code.strip_suffix(';').unwrap_or(code).trim();
    if core.contains(';') {
        return st;
    }

    if lang == AegraphLang::Go
        && let Some((lhs, rhs)) = core.split_once(":=")
    {
        let lhs_t = lhs.trim();
        let rhs_t = rhs.trim();
        if is_ident(lhs_t) && !rhs_t.is_empty() {
            let root = Some(push_expr_node(arena, rhs_t));
            st.target = Some(lhs_t.to_owned());
            st.is_let_decl = true;
            st.text = rhs_t.to_owned();
            st.root = root;
            return st;
        }
    }

    if let Some((raw_l, raw_r)) = core.split_once('=')
        && !raw_r.starts_with('=')
        && !raw_l.ends_with(['=', '!', '<', '>'])
        && !raw_l.contains(['{', '}', ';', '(', ')', ','])
    {
        let op = ["<<", ">>", "+", "-", "*", "/", "%", "&", "|", "^"]
            .into_iter()
            .find(|o| raw_l.ends_with(o));
        let lhs = op.map_or(raw_l, |o| &raw_l[..raw_l.len() - o.len()]).trim();
        let rhs = raw_r.trim();
        if rhs.is_empty() {
            return st;
        }
        if is_ident(lhs) {
            let root = Some(push_expr_node(arena, rhs));
            st.target = Some(lhs.to_owned());
            st.assign_op = op.map(|o| format!("{o}="));
            st.text = rhs.to_owned();
            st.root = root;
            return st;
        }
        // C/C++/CUDA typed declaration: e.g. `const uint64_t mask = (1ULL << k) - 1;`
        if op.is_none() && matches!(lang, AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda) {
            let tokens: Vec<&str> = lhs.split_whitespace().collect();
            if tokens.len() >= 2 {
                let raw_name = tokens[tokens.len() - 1].trim_start_matches(['*', '&']);
                if is_ident(raw_name) && !raw_name.contains('[') {
                    let ty = tokens[..tokens.len() - 1].join(" ");
                    let root = Some(push_expr_node(arena, rhs));
                    st.target = Some(raw_name.to_owned());
                    st.is_let_decl = true;
                    st.var_type = Some(ty);
                    st.text = rhs.to_owned();
                    st.root = root;
                    return st;
                }
            }
        }
        // Indexed write `out[i] = ...`: mark `out` as mutated target.
        if let Some(bracket) = lhs.find('[') {
            let base = lhs[..bracket].trim();
            if is_ident(base) {
                st.extra_targets.push(base.to_owned());
            }
        }
    }
    st
}

fn push_expr_node(arena: &mut AeArena, rhs: &str) -> AeId {
    if is_atom_expr(rhs) {
        arena.push(AeNode::Leaf(rhs.to_owned()))
    } else {
        arena.push(AeNode::Expr(rhs.to_owned()))
    }
}

fn normalize_lang_expr_candidate(raw: &str, lang: AegraphLang) -> Option<String> {
    let is_py = lang == AegraphLang::Python;
    let mut expr = strip_comment(raw, is_py).trim().to_owned();
    if !is_py {
        expr = expr.trim_end_matches(';').trim().to_owned();
    }
    if expr.is_empty()
        || is_atom_expr(&expr)
        || expr.contains(['[', '"', '\'', '{', '}', ';', ','])
        || expr.contains("len(")
        || expr.contains("range(")
    {
        return None;
    }
    // Map C/C++/CUDA/Go bit intrinsics and integer suffixes into KernelLang-compatible forms.
    if matches!(
        lang,
        AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda | AegraphLang::Go
    ) {
        expr = rewrite_c_go_intrinsics(&expr);
    }
    let has_op = [
        "+", "-", "*", "/", "//", "%", "&", "|", "^", "~", "<<", ">>",
    ]
    .iter()
    .any(|o| expr.contains(o))
        || expr.contains(".bit_")
        || expr.contains(".count_ones()")
        || expr.contains(".trailing_zeros()")
        || expr.contains("popcnt(")
        || expr.contains("tzcnt(")
        || expr.contains("lsb_index_plus1(");
    if !has_op {
        return None;
    }
    if is_py
        && !expr
            .split('.')
            .skip(1)
            .all(|p| p.starts_with("bit_count()") || p.starts_with("bit_length()"))
    {
        return None;
    }
    normalize_kernel_expr_input_for_lang(&expr, lang).ok()?;
    Some(expr)
}

fn rewrite_c_go_intrinsics(raw: &str) -> String {
    let mut s = raw
        .replace("__popcll(", "popcnt(")
        .replace("__popc(", "popcnt(")
        .replace("__builtin_popcountll(", "popcnt(")
        .replace("__builtin_popcount(", "popcnt(")
        .replace("std::popcount(", "popcnt(")
        .replace("bits.OnesCount64(", "popcnt(")
        .replace("bits.OnesCount32(", "popcnt(")
        .replace("bits.OnesCount(", "popcnt(")
        .replace("__builtin_ctzll(", "tzcnt(")
        .replace("__builtin_ctz(", "tzcnt(")
        .replace("bits.TrailingZeros64(", "tzcnt(")
        .replace("bits.TrailingZeros32(", "tzcnt(")
        .replace("__ffsll(", "lsb_index_plus1(")
        .replace("__ffs(", "lsb_index_plus1(");
    // Strip C/C++/CUDA integer literal suffixes (`1ULL`, `1u`, `2UL`, `4LL`) cleanly.
    s = strip_c_int_suffixes(&s);
    s
}

fn strip_c_int_suffixes(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit()
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
        {
            let start = i;
            if bytes[i] == b'0' && matches!(bytes.get(i + 1), Some(b'x' | b'X')) {
                i += 2;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
            } else {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            out.push_str(&src[start..i]);
            let suf_start = i;
            while i < bytes.len() && matches!(bytes[i], b'u' | b'U' | b'l' | b'L') {
                i += 1;
            }
            // Only drop suffix if it ended on a non-identifier boundary.
            if i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                out.push_str(&src[suf_start..i]);
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn extract_return_or_tail_expr(line: &str, lang: AegraphLang) -> Option<String> {
    let is_py = lang == AegraphLang::Python;
    let code = strip_comment(line, is_py).trim();
    let core = if is_py {
        code
    } else {
        code.strip_suffix(';').unwrap_or(code).trim()
    };
    if let Some(ret) = core.strip_prefix("return ") {
        return normalize_lang_expr_candidate(ret.trim(), lang);
    }
    if lang == AegraphLang::Rust && core != "}" && !core.contains('=') && !core.starts_with("let ")
    {
        return normalize_lang_expr_candidate(core, lang);
    }
    None
}

fn infer_header_param_facts(header: &str, lang: AegraphLang, facts: &mut InferredDomainFacts) {
    let mut search_from = 0usize;
    if lang == AegraphLang::Go
        && let Some(func_pos) = header.find("func")
    {
        let after_func = &header[func_pos + 4..];
        let ws = after_func.len() - after_func.trim_start().len();
        let first_idx = func_pos + 4 + ws;
        if header.as_bytes().get(first_idx) == Some(&b'(')
            && let Some(recv_close) = find_matching_paren_c(header, first_idx)
        {
            // Skip Go method receiver `(recv Type)` to reach the function parameter list.
            search_from = recv_close + 1;
        }
    }
    let Some(rel_open) = header[search_from..].find('(') else {
        return;
    };
    let open = search_from + rel_open;
    let Some(close) = find_matching_paren_c(header, open) else {
        return;
    };
    let params = &header[open + 1..close];
    for piece in params.split(',') {
        let p = piece.trim();
        if p.is_empty() {
            continue;
        }
        match lang {
            AegraphLang::Rust => {
                if let Some((lhs, ty)) = p.split_once(':') {
                    let name = lhs.trim().trim_start_matches("mut ").trim();
                    if is_ident(name) {
                        apply_type_fact(name, ty.trim(), facts);
                    }
                }
            }
            AegraphLang::Go => {
                let parts: Vec<&str> = p.split_whitespace().collect();
                if parts.len() >= 2 {
                    let ty = parts[parts.len() - 1];
                    for name in &parts[..parts.len() - 1] {
                        let clean = name.trim_end_matches(',');
                        if is_ident(clean) {
                            apply_type_fact(clean, ty, facts);
                        }
                    }
                }
            }
            AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda => {
                let no_def = p.split('=').next().unwrap_or(p).trim();
                let parts: Vec<&str> = no_def.split_whitespace().collect();
                if parts.len() >= 2 {
                    let raw_name = parts[parts.len() - 1].trim_end_matches("[]");
                    let is_ptr = raw_name.starts_with('*')
                        || parts[..parts.len() - 1].iter().any(|t| t.contains('*'));
                    let name = raw_name.trim_start_matches(['*', '&']);
                    if !is_ptr && is_ident(name) {
                        let ty = parts[..parts.len() - 1].join(" ");
                        apply_type_fact(name, &ty, facts);
                    }
                }
            }
            AegraphLang::Python => {}
        }
    }
}

fn apply_type_fact(var: &str, raw_ty: &str, facts: &mut InferredDomainFacts) {
    let ty = raw_ty.trim();
    if ty.contains('*') {
        return;
    }
    let tokens: Vec<&str> = ty
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .collect();
    let has = |kw: &str| tokens.contains(&kw);
    if has("NonZeroU8")
        || has("NonZeroU16")
        || has("NonZeroU32")
        || has("NonZeroU64")
        || has("NonZeroUsize")
    {
        facts.positive_vars.insert(var.to_owned());
        facts.non_negative_vars.insert(var.to_owned());
    }
    let width = if has("u8") || has("uint8_t") || has("uint8") {
        Some(8)
    } else if has("u16") || has("uint16_t") || has("uint16") {
        Some(16)
    } else if has("u32") || has("uint32_t") || has("uint32") || has("uint") {
        Some(32)
    } else if has("u64")
        || has("usize")
        || has("uint64_t")
        || has("size_t")
        || has("uint64")
        || has("uintptr")
        || has("unsigned")
    {
        Some(64)
    } else {
        None
    };
    if let Some(w) = width {
        facts.non_negative_vars.insert(var.to_owned());
        facts.bitmask_widths.insert(var.to_owned(), w);
    }
}

fn infer_loop_header_facts(code: &str, lang: AegraphLang, facts: &mut InferredDomainFacts) {
    match lang {
        AegraphLang::Python => {
            if let Some(rest) = code.strip_prefix("for ")
                && let Some((lhs, rhs)) = rest.split_once(" in ")
                && let Some(inner) = rhs
                    .trim()
                    .strip_prefix("range(")
                    .and_then(|s| s.split(')').next())
            {
                let var = lhs.trim();
                if is_ident(var) {
                    facts.non_negative_vars.insert(var.to_owned());
                    let args: Vec<&str> = inner.split(',').map(str::trim).collect();
                    if args.len() >= 2
                        && args[0].parse::<i64>().is_ok_and(|start| start >= 1)
                        && args.get(2).and_then(|s| s.parse::<i64>().ok()).unwrap_or(1) > 0
                    {
                        facts.positive_vars.insert(var.to_owned());
                    }
                }
            }
        }
        AegraphLang::Rust => {
            if let Some(rest) = code.strip_prefix("for ")
                && let Some((lhs, rhs)) = rest.split_once(" in ")
                && let Some((start_s, _)) = rhs.trim().split_once("..")
            {
                let var = lhs.trim();
                if is_ident(var)
                    && let Ok(start) = start_s.trim().parse::<i64>()
                {
                    if start >= 0 {
                        facts.non_negative_vars.insert(var.to_owned());
                    }
                    if start >= 1 {
                        facts.positive_vars.insert(var.to_owned());
                    }
                }
            }
        }
        AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda => {
            if (code.starts_with("for ") || code.starts_with("for("))
                && let Some(open) = code.find('(')
                && let Some(close) = code.rfind(')')
                && close > open
            {
                let parts: Vec<&str> = code[open + 1..close].split(';').collect();
                if parts.len() == 3 {
                    let init = parts[0].trim();
                    let step = parts[2].trim();
                    if let Some((lhs, rhs)) = init.split_once('=') {
                        let toks: Vec<&str> = lhs.split_whitespace().collect();
                        if let Some(&v) = toks.last()
                            && is_ident(v)
                        {
                            if toks.len() >= 2 {
                                apply_type_fact(v, &toks[..toks.len() - 1].join(" "), facts);
                            }
                            let inc = step.contains("++") || step.contains("+=");
                            if inc && let Ok(start) = rhs.trim().parse::<i64>() {
                                if start >= 0 {
                                    facts.non_negative_vars.insert(v.to_owned());
                                }
                                if start >= 1 {
                                    facts.positive_vars.insert(v.to_owned());
                                }
                            }
                        }
                    }
                }
            }
        }
        AegraphLang::Go => {
            if let Some(rest) = code.strip_prefix("for ") {
                let hdr = rest.split('{').next().unwrap_or(rest).trim();
                if let Some((lhs, rhs)) = hdr.split_once(":=") {
                    if rhs.trim().starts_with("range ") {
                        if let Some(idx_var) = lhs.split(',').next().map(str::trim)
                            && is_ident(idx_var)
                            && idx_var != "_"
                        {
                            facts.non_negative_vars.insert(idx_var.to_owned());
                        }
                    } else if let Some((init_val, tail)) = rhs.split_once(';')
                        && (tail.contains("++") || tail.contains("+="))
                    {
                        let var = lhs.trim();
                        if is_ident(var)
                            && let Ok(start) = init_val.trim().parse::<i64>()
                        {
                            if start >= 0 {
                                facts.non_negative_vars.insert(var.to_owned());
                            }
                            if start >= 1 {
                                facts.positive_vars.insert(var.to_owned());
                            }
                        }
                    }
                }
            }
        }
    }
}

fn infer_guard_condition_facts(code: &str, lang: AegraphLang, facts: &mut InferredDomainFacts) {
    let cond = match lang {
        AegraphLang::Python => code
            .strip_prefix("if ")
            .or_else(|| code.strip_prefix("while "))
            .or_else(|| code.strip_prefix("assert "))
            .map(|s| s.trim_end_matches(':').trim()),
        _ => code
            .strip_prefix("if ")
            .or_else(|| code.strip_prefix("if("))
            .or_else(|| code.strip_prefix("while "))
            .or_else(|| code.strip_prefix("while("))
            .map(|s| {
                s.trim_start_matches('(')
                    .split([')', '{'])
                    .next()
                    .unwrap_or(s)
                    .trim()
            }),
    };
    let Some(c) = cond else {
        return;
    };
    if let Some((lhs, rhs)) = c.split_once(">=")
        && is_ident(lhs.trim())
        && rhs.trim().parse::<i64>().is_ok_and(|v| v >= 0)
    {
        facts.non_negative_vars.insert(lhs.trim().to_owned());
        if rhs.trim().parse::<i64>().is_ok_and(|v| v >= 1) {
            facts.positive_vars.insert(lhs.trim().to_owned());
        }
    } else if let Some((lhs, rhs)) = c.split_once('>')
        && !rhs.starts_with('>')
        && !lhs.ends_with('-')
        && is_ident(lhs.trim())
        && rhs.trim().parse::<i64>().is_ok_and(|v| v >= 0)
    {
        facts.positive_vars.insert(lhs.trim().to_owned());
        facts.non_negative_vars.insert(lhs.trim().to_owned());
    }
}

fn infer_rhs_expr_facts(
    target: &str,
    rhs: &str,
    _lang: AegraphLang,
    facts: &mut InferredDomainFacts,
) {
    let compact: String = rhs.chars().filter(|c| !c.is_whitespace()).collect();
    if rhs.contains("len(")
        || rhs.contains(".len()")
        || rhs.contains(".size()")
        || rhs.contains(".bit_count()")
        || rhs.contains(".bit_length()")
        || rhs.contains(".count_ones()")
        || rhs.contains(".trailing_zeros()")
        || rhs.contains("__popc(")
        || rhs.contains("__popcll(")
        || rhs.contains("__builtin_popcount")
        || rhs.contains("bits.OnesCount")
        || rhs.contains("abs(")
    {
        facts.non_negative_vars.insert(target.to_owned());
    }
    let clean = strip_c_int_suffixes(&compact);
    let unwrapped = clean
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(&clean);
    if unwrapped.starts_with("1<<") {
        facts.power_of_two_vars.insert(target.to_owned());
        facts.positive_vars.insert(target.to_owned());
        facts.non_negative_vars.insert(target.to_owned());
    } else if let Ok(val) = unwrapped.parse::<i64>() {
        if val >= 0 {
            facts.non_negative_vars.insert(target.to_owned());
        }
        if val > 0 {
            facts.positive_vars.insert(target.to_owned());
            if (val & (val - 1)) == 0 {
                facts.power_of_two_vars.insert(target.to_owned());
            }
        }
    }
    // Bitmask width inference: `(1<<W)-1` or `x & ((1<<W)-1)` or `x & 0xff`.
    if let Some(after) = clean.strip_prefix("(1<<")
        && let Some((w_str, tail)) = after.split_once(")-1")
        && tail.is_empty()
        && let Ok(w) = w_str.parse::<u32>()
        && (1..=62).contains(&w)
    {
        facts.non_negative_vars.insert(target.to_owned());
        facts.bitmask_widths.insert(target.to_owned(), w);
    } else if let Some((_, mask_raw)) = clean.rsplit_once('&')
        && let Some(mask_val) = parse_int_literal(mask_raw.trim_matches(['(', ')']))
        && mask_val > 0
        && ((mask_val + 1) & mask_val) == 0
    {
        let width = (mask_val + 1).trailing_zeros();
        if (1..=62).contains(&width) {
            facts.non_negative_vars.insert(target.to_owned());
            facts.bitmask_widths.insert(target.to_owned(), width);
        }
    }
}

fn parse_int_literal(s: &str) -> Option<u64> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

fn strip_c_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_str = !in_str;
        } else if !in_str && bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn strip_comment(line: &str, is_py: bool) -> &str {
    if !is_py {
        return strip_c_comment(line);
    }
    let bytes = line.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'#' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn brace_delta(line: &str) -> i32 {
    let code = strip_c_comment(line);
    let mut delta = 0i32;
    let mut in_str = false;
    let bytes = code.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_str = !in_str;
        } else if !in_str {
            if bytes[i] == b'{' {
                delta += 1;
            } else if bytes[i] == b'}' {
                delta -= 1;
            }
        }
        i += 1;
    }
    delta
}

fn find_matching_paren_c(s: &str, open_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (off, ch) in s[open_idx..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(open_idx + off);
                }
            }
            _ => {}
        }
    }
    None
}

fn leading_spaces(s: &str) -> usize {
    s.bytes().take_while(|b| *b == b' ' || *b == b'\t').count()
}

fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_atom_expr(s: &str) -> bool {
    let t = s.trim();
    t.is_empty()
        || is_ident(t)
        || matches!(t, "true" | "false" | "True" | "False" | "None")
        || t.parse::<i128>().is_ok()
        || t.parse::<f64>().is_ok()
        || is_typed_numeric_literal(t)
}

/// Recognizes Rust/C/C++/CUDA typed numeric literals such as `0u32`, `1_u64`, `0x1fu8`, `0ULL`.
fn is_typed_numeric_literal(s: &str) -> bool {
    let Some(first) = s.as_bytes().first() else {
        return false;
    };
    if !first.is_ascii_digit() {
        return false;
    }
    let clean: String = s.chars().filter(|&c| c != '_').collect();
    for suffix in [
        "u128", "i128", "usize", "isize", "u64", "i64", "u32", "i32", "u16", "i16", "u8", "i8",
        "f64", "f32", "ULL", "ull", "LL", "ll", "UL", "ul", "U", "u", "L", "l",
    ] {
        if let Some(stem) = clean.strip_suffix(suffix) {
            if let Some(hex) = stem.strip_prefix("0x").or_else(|| stem.strip_prefix("0X")) {
                return !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit());
            }
            if let Some(bin) = stem.strip_prefix("0b").or_else(|| stem.strip_prefix("0B")) {
                return !bin.is_empty() && bin.bytes().all(|b| b == b'0' || b == b'1');
            }
            return !stem.is_empty() && stem.bytes().all(|b| b.is_ascii_digit() || b == b'.');
        }
    }
    false
}
