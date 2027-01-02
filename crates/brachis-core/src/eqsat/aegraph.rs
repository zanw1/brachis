//! Cranelift `aegraph`-inspired acyclic e-graph elaborator with CPython 3.13 16-slot
//! rematerialization, `LOAD_FAST_CHECK` pre-init, gVisor `Systrap` allocation checks,
//! and algebraic expression extraction for `egglog` saturation.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::cost::CostTarget;
use super::multilang_lift::{
    InferredDomainFacts, RankedExtractedExpr, check_multilang_allocations,
    extract_hotness_ranked_exprs, format_c_family_or_go_hoist, infer_domain_facts,
    lift_c_family_or_go_function, render_c_family_or_go_stmt,
};

#[path = "aegraph_helpers.rs"]
mod aegraph_helpers;
use aegraph_helpers::*;

/// Target language for the acyclic e-graph lifter and elaborator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AegraphLang {
    #[default]
    Python,
    Rust,
    C,
    Cpp,
    Cuda,
    Go,
}

impl AegraphLang {
    /// Returns the canonical `snake_case` language identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Rust => "rust",
            Self::C => "c",
            Self::Cpp => "cpp",
            Self::Cuda => "cuda",
            Self::Go => "go",
        }
    }

    /// Detects [`AegraphLang`] from a source file extension (case-insensitive, without leading dot).
    #[must_use]
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "py" | "pyi" => Some(Self::Python),
            "rs" => Some(Self::Rust),
            "c" | "h" => Some(Self::C),
            "cc" | "cpp" | "cxx" | "hpp" | "hh" | "hxx" => Some(Self::Cpp),
            "cu" | "cuh" => Some(Self::Cuda),
            "go" => Some(Self::Go),
            _ => None,
        }
    }

    /// Parses a language name string (e.g. `"python"`, `"rust"`, `"c"`, `"cpp"`, `"c++"`, `"cuda"`, `"go"`).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "python" | "py" => Some(Self::Python),
            "rust" | "rs" => Some(Self::Rust),
            "c" => Some(Self::C),
            "cpp" | "c++" | "cxx" => Some(Self::Cpp),
            "cuda" | "cu" => Some(Self::Cuda),
            "go" | "golang" => Some(Self::Go),
            _ => None,
        }
    }

    /// Returns the default `egglog` cost target for this language.
    #[must_use]
    pub const fn default_cost_target(self) -> CostTarget {
        match self {
            Self::Python => CostTarget::CPythonBigInt,
            Self::Rust | Self::C | Self::Cpp | Self::Cuda | Self::Go => CostTarget::NativeWord64,
        }
    }
}

/// Dense identifier inside an [`AeArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AeId(pub usize);

/// Acyclic e-graph node (`ValueDef::Union` equivalence chain pattern).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AeNode {
    Leaf(String),
    Expr(String),
    Union(AeId, AeId),
}

/// Append-only acyclic arena supporting `Union` equivalence chains.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AeArena {
    nodes: Vec<AeNode>,
}

impl AeArena {
    /// Appends `node` and returns its [`AeId`].
    pub fn push(&mut self, node: AeNode) -> AeId {
        self.nodes.push(node);
        AeId(self.nodes.len() - 1)
    }
    /// Returns the node at `id`, if present.
    #[must_use]
    pub fn get(&self, id: AeId) -> Option<&AeNode> {
        self.nodes.get(id.0)
    }
    /// Total node count including `Union` nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
    /// Follows `Union` links to the canonical leader [`AeId`].
    #[must_use]
    pub fn find_canonical(&self, mut id: AeId) -> AeId {
        while let Some(AeNode::Union(l, _)) = self.nodes.get(id.0)
            && *l < id
        {
            id = *l;
        }
        id
    }
    /// Links `canonical` and `redundant` with a [`AeNode::Union`] node.
    pub fn union(&mut self, a: AeId, b: AeId) -> AeId {
        let (c, r) = (self.find_canonical(a), self.find_canonical(b));
        if c == r {
            c
        } else {
            self.push(AeNode::Union(c, r))
        }
    }
}

fn default_loop_depth() -> usize {
    1
}

/// Lifted SSA-style statement inside a preheader or loop body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SsaStmt {
    pub target: Option<String>,
    pub assign_op: Option<String>,
    pub text: String,
    pub root: Option<AeId>,
    pub indent: usize,
    pub line_index: usize,
    pub in_cond: bool,
    pub branch_group: Option<usize>,
    /// Nesting depth relative to the primary lifted loop (`0` = preheader, `1` = primary body, `>= 2` = nested loop).
    #[serde(default = "default_loop_depth")]
    pub loop_depth: usize,
    /// Additional written or bound variable names (tuple unpacking, nested loop vars, `with ... as`, comprehensions, mutated bases).
    #[serde(default)]
    pub extra_targets: Vec<String>,
    /// `true` when this Rust statement introduces a `let` binding rather than reassigning an outer variable.
    #[serde(default)]
    pub is_let_decl: bool,
    /// `true` when this Rust `let` binding is declared `mut`.
    #[serde(default)]
    pub is_mut_decl: bool,
    /// Optional explicit type annotation preserved for Rust `let` declarations.
    #[serde(default)]
    pub var_type: Option<String>,
    /// Block nesting depth (`{}` depth for Rust relative to current phase; unused for Python).
    #[serde(default)]
    pub block_depth: usize,
}

/// Lifted hot function and primary loop skeleton.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AegraphFunc {
    pub name: String,
    pub language: AegraphLang,
    pub params: Vec<String>,
    pub header_lines: Vec<String>,
    pub body_indent: usize,
    pub preheader: Vec<SsaStmt>,
    pub loop_header: Option<String>,
    pub loop_vars: Vec<String>,
    pub loop_body: Vec<SsaStmt>,
    pub footer_lines: Vec<String>,
    pub arena: AeArena,
}

/// Tuning knobs for [`elaborate_aegraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElaborationConfig {
    pub max_hot_locals: usize,
    pub penalize_minor_page_faults: bool,
    pub enable_licm: bool,
    pub enable_gvn: bool,
    pub enable_remat: bool,
}

impl Default for ElaborationConfig {
    fn default() -> Self {
        Self {
            max_hot_locals: 16,
            penalize_minor_page_faults: true,
            enable_licm: true,
            enable_gvn: true,
            enable_remat: true,
        }
    }
}

/// Elaboration report emitted by [`elaborate_aegraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AegraphReport {
    pub optimized_source: String,
    pub gvn_eliminated: usize,
    pub licm_hoisted: usize,
    pub rematerialized_count: usize,
    pub load_fast_check_preinits: usize,
    pub page_fault_warnings: Vec<String>,
    /// Pure expressions suitable for `crate::eqsat::EqSatOptimizer::optimize_with_rules`,
    /// ranked descending by `(loop_depth^2 * occurrences).max(1)`.
    pub extracted_exprs: Vec<String>,
    /// Detailed hotness-ranked expression records (`loop_depth`, `occurrences`, `hotness_score`).
    #[serde(default)]
    pub ranked_extracted_exprs: Vec<RankedExtractedExpr>,
    /// Auto-inferred variable domain facts (`non_negative`, `positive`, `power_of_two`, `bitmask_width`).
    #[serde(default)]
    pub inferred_domain_facts: InferredDomainFacts,
    /// Positive = speedup savings; negative = uneliminated page-fault penalty.
    pub estimated_cost_delta: f64,
    pub estimated_peak_locals: usize,
    /// `true` on compiled targets (`Rust`, `C`, `Cpp`, `Cuda`, `Go`) when all reported
    /// rewrites are LLVM `-O3`-canonical scalar algebra with no genuine LICM hoisting,
    /// dead-code/intrinsic reduction, or non-trivial multi-use CSE. Always `false` for `Python`.
    #[serde(default)]
    pub llvm_o3_equivalent: bool,
}

const PY_ALLOCS: &str = ".split(|use 64 KiB buffer|25;[0] *|hoist buffer|30;list(|reuse list|18;dict(|reuse dict|18;set(|reuse bitmask|18;sys.stdin.read(|stream 64 KiB|35";
const RS_ALLOCS: &str = ".split(|reuse cursor|10;vec![|hoist `Vec`|24;Vec::|hoist `Vec`|20;HashMap::|hoist `HashMap`|24";

/// Extracts a Python `def`, Rust `fn`, C/C++ function, CUDA `__global__`/`__device__` kernel,
/// or Go `func` into an [`AegraphFunc`].
pub fn lift_function_from_source(
    source: &str,
    name: &str,
    lang: AegraphLang,
) -> Result<AegraphFunc, String> {
    if matches!(
        lang,
        AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda | AegraphLang::Go
    ) {
        return lift_c_family_or_go_function(source, name, lang);
    }
    let lines: Vec<&str> = source.lines().collect();
    let is_py = lang == AegraphLang::Python;
    let (py, rs) = (format!("def {name}("), format!("fn {name}"));
    let start = lines
        .iter()
        .position(|l| {
            let t = l.trim_start();
            if is_py {
                t.starts_with(&py) || t.starts_with(&format!("async {py}"))
            } else {
                t.find(&rs).is_some_and(|p| {
                    matches!(t.as_bytes().get(p + rs.len()), Some(b'(' | b'<' | b' '))
                })
            }
        })
        .ok_or_else(|| format!("{lang:?} function `{name}` not found"))?;
    let f_ind = spaces(lines[start]);
    let h_end = if is_py {
        find_py_header_end(&lines, start)
    } else {
        (start..lines.len()).find(|&i| split_code_and_comment(lines[i], false).0.contains('{'))
    }
    .ok_or_else(|| format!("Unterminated `{name}`"))?;
    let header_lines: Vec<String> = lines[start..=h_end].iter().map(|s| (*s).into()).collect();
    let (body_lines, close) = if is_py {
        let e = (h_end + 1..lines.len())
            .find(|&i| !lines[i].trim().is_empty() && spaces(lines[i]) <= f_ind)
            .unwrap_or(lines.len());
        (&lines[h_end + 1..e], None)
    } else {
        let (mut d, mut e) = (brace_delta_code(lines[h_end], false), h_end + 1);
        while e < lines.len() && d > 0 {
            d += brace_delta_code(lines[e], false);
            e += 1;
        }
        (
            &lines[h_end + 1..e.saturating_sub(1)],
            lines.get(e.saturating_sub(1)).copied(),
        )
    };
    let body_indent = body_lines
        .iter()
        .find(|l| !l.trim().is_empty())
        .map_or(f_ind + 4, |l| spaces(l));
    let (mut arena, mut pre, mut body, mut footer) =
        (AeArena::default(), Vec::new(), Vec::new(), Vec::new());
    let (mut lh, mut lvars, mut ph, mut li, mut ld, mut nbg) =
        (None, Vec::new(), 0u8, body_indent, 0i32, 0usize);
    let mut br = Vec::<(usize, usize)>::new();
    let mut rs_depth = 0i32;
    let mut rs_cond = Vec::<(i32, usize)>::new();
    let mut loop_stack = Vec::<i32>::new();
    for (off, &raw) in body_lines.iter().enumerate() {
        let tr = raw.trim();
        if tr.is_empty() {
            continue;
        }
        let ind = spaces(raw);
        let ind_key = i32::try_from(ind).unwrap_or(i32::MAX);
        let code_tr = split_code_and_comment(tr, is_py).0.trim();
        let lp = code_tr.starts_with("for ")
            || code_tr.starts_with("while ")
            || (!is_py && (code_tr == "loop" || code_tr.starts_with("loop ")));
        if ph == 0 && (!is_py || ind == body_indent) && lp {
            lh = Some(raw.into());
            li = ind;
            lvars = extract_loop_vars(code_tr);
            (ph, ld) = (1, brace_delta_code(raw, is_py));
            br.clear();
            rs_depth = 0;
            rs_cond.clear();
            loop_stack.clear();
            continue;
        }
        let prev_ld = ld;
        if ph == 1 {
            ld += brace_delta_code(raw, is_py);
            if (is_py && ind <= li) || (!is_py && ld <= 0 && code_tr == "}") {
                ph = 2;
                br.clear();
                rs_depth = 0;
                rs_cond.clear();
                loop_stack.clear();
            } else if is_py {
                while loop_stack.last().is_some_and(|&l_ind| ind_key <= l_ind) {
                    loop_stack.pop();
                }
            } else {
                while loop_stack.last().is_some_and(|&saved_d| prev_ld <= saved_d) {
                    loop_stack.pop();
                }
            }
        }
        if ph == 2 {
            footer.push(raw.into());
            continue;
        }
        let (in_cond, bg, block_depth) = if is_py {
            let (i_if, i_el) = (
                code_tr.starts_with("if "),
                code_tr.starts_with("elif ") || code_tr.starts_with("else:"),
            );
            while br
                .last()
                .is_some_and(|&(bi, _)| ind < bi || (ind == bi && !i_el))
            {
                br.pop();
            }
            if i_if {
                br.push((ind, nbg));
                nbg += 1;
            }
            (
                !br.is_empty() && !i_if && !i_el,
                br.last().map(|&(_, id)| id),
                0usize,
            )
        } else {
            let leading_closes = code_tr
                .bytes()
                .take_while(|&b| b == b'}' || b == b' ' || b == b'\t')
                .filter(|&b| b == b'}')
                .count() as i32;
            let entry_depth = (rs_depth - leading_closes).max(0);
            let unclosed = code_tr.trim_start_matches(['}', ' ', '\t']);
            let is_else = unclosed.starts_with("else if ")
                || unclosed.starts_with("else {")
                || unclosed == "else";
            let is_branch_open = unclosed.starts_with("if ")
                || unclosed.starts_with("if(")
                || unclosed.starts_with("match ");
            let mut reused_bg = None;
            while rs_cond.last().is_some_and(|&(od, _)| od >= entry_depth) {
                reused_bg = rs_cond.pop().map(|(_, id)| id);
            }
            let after_depth = (rs_depth + brace_delta_code(code_tr, false)).max(0);
            let in_cond = !rs_cond.is_empty();
            let bg = if is_else {
                reused_bg.or_else(|| rs_cond.last().map(|&(_, id)| id))
            } else {
                rs_cond.last().map(|&(_, id)| id)
            };
            if (is_branch_open || is_else) && after_depth > entry_depth {
                let new_bg = if is_else {
                    reused_bg.unwrap_or_else(|| {
                        let id = nbg;
                        nbg += 1;
                        id
                    })
                } else {
                    let id = nbg;
                    nbg += 1;
                    id
                };
                rs_cond.push((entry_depth, new_bg));
            }
            rs_depth = after_depth;
            (in_cond, bg, entry_depth as usize)
        };
        let mut st = parse_stmt(tr, ind, h_end + 1 + off, is_py, in_cond, bg, &mut arena);
        st.block_depth = block_depth;
        if ph == 0 {
            st.loop_depth = 0;
            pre.push(st);
        } else {
            let is_nested_loop = lp;
            if is_nested_loop {
                for lv in extract_loop_vars(code_tr) {
                    push_unique(&mut st.extra_targets, lv);
                }
                st.loop_depth = 1 + loop_stack.len() + 1;
                if is_py {
                    loop_stack.push(ind_key);
                } else if ld > prev_ld {
                    loop_stack.push(prev_ld);
                }
            } else {
                st.loop_depth = 1 + loop_stack.len();
            }
            body.push(st);
        }
    }
    if let Some(c) = close {
        footer.push(c.into());
    }
    let hdr_code = header_lines
        .iter()
        .map(|l| split_code_and_comment(l, is_py).0)
        .collect::<Vec<_>>()
        .join(" ");
    let params = hdr_code
        .find('(')
        .and_then(|s| {
            find_matching_paren(hdr_code.as_bytes(), s, is_py)
                .map(|end| parse_names(&hdr_code[s + 1..end]))
        })
        .unwrap_or_default();
    Ok(AegraphFunc {
        name: name.into(),
        language: lang,
        params,
        header_lines,
        body_indent,
        preheader: pre,
        loop_header: lh,
        loop_vars: lvars,
        loop_body: body,
        footer_lines: footer,
        arena,
    })
}

/// Runs GVN, LICM, 16-slot rematerialization, `LOAD_FAST_CHECK` pre-init,
/// gVisor `Systrap` page-fault checks, and algebraic expression extraction on `func`.
#[must_use]
pub fn elaborate_aegraph(func: &AegraphFunc, cfg: &ElaborationConfig) -> AegraphReport {
    let (mut arena, mut pre, mut body, is_py) = (
        func.arena.clone(),
        func.preheader.clone(),
        func.loop_body.clone(),
        func.language == AegraphLang::Python,
    );
    let is_c_family_or_go = matches!(
        func.language,
        AegraphLang::C | AegraphLang::Cpp | AegraphLang::Cuda | AegraphLang::Go
    );
    // Capture pure expressions before LICM replaces hoisted assignments with comments,
    // hotness-ranked by `(loop_depth^2 * occurrences).max(1)`.
    let mut ranked_extracted_exprs =
        extract_hotness_ranked_exprs(&pre, &body, &func.footer_lines, func.language);
    if ranked_extracted_exprs.is_empty() && !is_c_family_or_go {
        for expr in extract_exprs(&pre, &body, &func.footer_lines, is_py) {
            ranked_extracted_exprs.push(RankedExtractedExpr {
                expr,
                max_loop_depth: 1,
                occurrences: 1,
                hotness_score: 1,
            });
        }
    }
    let extracted_exprs: Vec<String> = ranked_extracted_exprs
        .iter()
        .map(|r| r.expr.clone())
        .collect();
    let inferred_domain_facts = infer_domain_facts(func);
    let mut live: BTreeSet<String> = func
        .params
        .iter()
        .chain(&func.loop_vars)
        .cloned()
        .chain(
            pre.iter()
                .chain(&body)
                .flat_map(|s| s.target.iter().chain(&s.extra_targets).cloned()),
        )
        .collect();
    let pre_targets: BTreeSet<String> = pre
        .iter()
        .flat_map(|s| s.target.iter().chain(&s.extra_targets).cloned())
        .chain(func.params.iter().cloned())
        .collect();
    let recs = receivers(&body, is_py);
    let mutated: BTreeSet<String> = recs
        .iter()
        .filter(|(_, m)| m != "get")
        .map(|(o, _)| o.clone())
        .collect();
    let mut writes = BTreeMap::<String, usize>::new();
    for s in &body {
        if let Some(ref t) = s.target {
            *writes.entry(t.clone()).or_insert(0) += 1;
        }
        for et in &s.extra_targets {
            *writes.entry(et.clone()).or_insert(0) += 1;
        }
    }
    let mut variant = compute_variant_fixed_point(&func.loop_vars, &body, &mutated, &writes, is_py);
    let loop_header_vars: BTreeSet<String> = func
        .loop_header
        .as_deref()
        .map(|lh| walk_idents(lh, None, is_py).1.into_iter().collect())
        .unwrap_or_default();
    let footer_vars: BTreeSet<String> = func
        .footer_lines
        .iter()
        .flat_map(|l| walk_idents(l, None, is_py).1)
        .collect();
    let mut reserved_names: BTreeSet<String> = live
        .iter()
        .chain(&loop_header_vars)
        .chain(&footer_vars)
        .cloned()
        .collect();
    for s in pre.iter().chain(&body) {
        reserved_names.extend(walk_idents(&s.text, None, is_py).1);
    }
    let (mut gvn, mut hoist, mut remat, mut preinits, mut delta) = (0, 0, 0, 0, 0.0);
    if cfg.enable_gvn {
        let empty_kill = BTreeSet::new();
        let (pe, pm) = run_gvn(&mut pre, &mut arena, &BTreeMap::new(), is_py, &empty_kill);
        let mut loop_kill: BTreeSet<String> = func.loop_vars.iter().cloned().collect();
        loop_kill.extend(writes.keys().cloned());
        loop_kill.extend(mutated.iter().cloned());
        let (le, _) = run_gvn(&mut body, &mut arena, &pm, is_py, &loop_kill);
        (gvn, delta) = (pe + le, pe as f64 * 1.5 + le as f64 * 8.0);
    }
    let (pad, mut preinit_lines, mut hoisted, cmt) = (
        " ".repeat(func.body_indent),
        Vec::new(),
        Vec::new(),
        if is_py { "#" } else { "//" },
    );
    let asgn = |t: &str, r: &str| {
        if is_py {
            format!("{pad}{t} = {r}")
        } else if is_c_family_or_go {
            format_c_family_or_go_hoist(&pad, t, r, None, func.language)
        } else {
            format!("{pad}let {t} = {r};")
        }
    };
    let mut preinit_vars: BTreeSet<String> = BTreeSet::new();
    let mut pre_known_method_receivers: BTreeSet<(String, &'static str)> = BTreeSet::new();
    let mut pre_sized: BTreeSet<String> = BTreeSet::new();
    if is_py {
        for s in &pre {
            if let Some(ref t) = s.target {
                pre_known_method_receivers.retain(|(name, _)| name != t);
            }
            for et in &s.extra_targets {
                pre_known_method_receivers.retain(|(name, _)| name != et);
            }
            if s.assign_op.is_none() && !s.in_cond {
                if let Some(ref t) = s.target {
                    let rhs_code = split_code_and_comment(&s.text, true).0.trim();
                    for &method in py_known_receiver_methods(rhs_code) {
                        pre_known_method_receivers.insert((t.clone(), method));
                    }
                    if is_sized_py_literal_or_ctor(rhs_code) {
                        pre_sized.insert(t.clone());
                    } else {
                        pre_sized.remove(t);
                    }
                }
                for et in &s.extra_targets {
                    pre_sized.remove(et);
                }
            } else {
                if let Some(ref t) = s.target {
                    pre_sized.remove(t);
                }
                for et in &s.extra_targets {
                    pre_sized.remove(et);
                }
            }
        }
        let (mut defd, mut seen) = (
            func.params.iter().cloned().collect::<BTreeSet<_>>(),
            BTreeSet::new(),
        );
        let ordered_stmts: Vec<&SsaStmt> = pre.iter().chain(&body).collect();
        for (pos, s) in ordered_stmts.iter().enumerate() {
            if s.assign_op.is_some() {
                continue;
            }
            let Some(ref t) = s.target else { continue };
            if !s.in_cond {
                defd.insert(t.clone());
            } else if !defd.contains(t)
                && seen.insert(t.clone())
                && is_py_var_read_without_dom_def(
                    t,
                    pos,
                    s,
                    &ordered_stmts,
                    &loop_header_vars,
                    &footer_vars,
                )
            {
                let num = s
                    .text
                    .starts_with(|c: char| c.is_ascii_digit() || c == '(' || c == '-')
                    || OPS.split(' ').any(|o| s.text.contains(o));
                preinit_lines.push(asgn(t, if num { "0" } else { "None" }));
                preinit_vars.insert(t.clone());
                live.insert(t.clone());
                preinits += 1;
                delta += 2.0;
            }
        }
    }
    if cfg.enable_licm && func.loop_header.is_some() {
        let rebound: BTreeSet<String> = func
            .loop_vars
            .iter()
            .cloned()
            .chain(writes.keys().cloned())
            .collect();
        if is_py {
            for (o, m) in recs.into_iter().filter(|(o, m)| {
                let Some(m_static) = (match m.as_str() {
                    "append" => Some("append"),
                    "extend" => Some("extend"),
                    "add" => Some("add"),
                    "get" => Some("get"),
                    "pop" => Some("pop"),
                    _ => None,
                }) else {
                    return false;
                };
                !rebound.contains(o)
                    && !preinit_vars.contains(o)
                    && pre_known_method_receivers.contains(&(o.clone(), m_static))
            }) {
                let needle = format!("{o}.{m}(");
                let has_uncond_call = body.iter().any(|s| {
                    !s.in_cond
                        && s.loop_depth == 1
                        && !is_stub_comment(&s.text, cmt)
                        && count_code_boundary(&s.text, &needle, true) > 0
                });
                if !has_uncond_call {
                    continue;
                }
                if live.len() + 1 > cfg.max_hot_locals {
                    remat += usize::from(cfg.enable_remat);
                    continue;
                }
                let mut al = format!("_{o}_{m}");
                if reserved_names.contains(&al) {
                    let mut suffix = 0usize;
                    loop {
                        let cand = format!("_{o}_{m}_{suffix}");
                        suffix += 1;
                        if !reserved_names.contains(&cand) {
                            al = cand;
                            break;
                        }
                    }
                }
                let hits = repl_body(&mut body, &needle, &format!("{al}("), cmt, true);
                if hits > 0 {
                    hoisted.push(asgn(&al, &format!("{o}.{m}")));
                    live.insert(al.clone());
                    reserved_names.insert(al);
                    hoist += 1;
                    delta += 14.0 * hits as f64;
                }
            }
        }
        let (mut reads, mut rmap, mut ti) = (
            BTreeSet::new(),
            BTreeMap::<String, (String, usize)>::new(),
            0usize,
        );
        let body_len = body.len();
        for idx in 0..body_len {
            // Drop scoped conditional rematerializations once their branch arm ends.
            rmap.retain(|_, (_, arm_end)| idx < *arm_end);
            let cur_indent = body[idx].indent;
            if !is_stub_comment(&body[idx].text, cmt) {
                for (k, (v, _)) in &rmap {
                    body[idx].text = walk_idents(&body[idx].text, Some((k, v)), is_py).0;
                }
            }
            let arm_end = if body[idx].in_cond {
                (idx + 1..body_len)
                    .find(|&j| {
                        if is_py {
                            body[j].indent < cur_indent
                        } else {
                            body[j].block_depth < body[idx].block_depth
                        }
                    })
                    .unwrap_or(body_len)
            } else {
                body_len
            };
            let target_opt = body[idx].target.clone();
            let assign_op_none = body[idx].assign_op.is_none();
            let in_cond = body[idx].in_cond;
            let loop_depth = body[idx].loop_depth;
            let is_let_decl = body[idx].is_let_decl;
            let is_mut_decl = body[idx].is_mut_decl;
            let var_type = body[idx].var_type.clone();
            if assign_op_none && let Some(t) = target_opt {
                let (rhs, vs) = (
                    body[idx].text.clone(),
                    walk_idents(&body[idx].text, None, is_py).1,
                );
                let code_rhs = split_code_and_comment(&rhs, is_py).0.trim();
                let inv = loop_depth == 1
                    && is_referentially_transparent_expr(code_rhs, is_py, &mutated)
                    && !is_atom(code_rhs)
                    && !code_rhs.contains("range(")
                    && !vs.iter().any(|v| variant.contains(v))
                    && !vs.iter().any(|v| rmap.contains_key(v))
                    && !(code_rhs.contains("len(") && vs.iter().any(|v| mutated.contains(v)));
                if inv {
                    let escapes_arm = in_cond
                        && body[arm_end..]
                            .iter()
                            .any(|after| walk_idents(&after.text, None, is_py).1.contains(&t));
                    let safe_remat = writes.get(&t) == Some(&1)
                        && !reads.contains(&t)
                        && !vs.contains(&t)
                        && !footer_vars.contains(&t)
                        && !escapes_arm;
                    let cheap = !code_rhs.contains('(') || code_rhs.starts_with("(1 << ");
                    let trap_free = is_trap_free(code_rhs, is_py);
                    let can_hoist = !in_cond && trap_free;
                    let safe_direct_hoist = can_hoist
                        && writes.get(&t) == Some(&1)
                        && !reads.contains(&t)
                        && !vs.contains(&t)
                        && !loop_header_vars.contains(&t)
                        && !(pre_targets.contains(&t) || footer_vars.contains(&t))
                        && (is_py || is_let_decl);
                    if cheap && safe_remat && live.len() > cfg.max_hot_locals && cfg.enable_remat {
                        rmap.insert(t.clone(), (format!("({code_rhs})"), arm_end));
                        remat += 1;
                        delta += 1.0;
                        let stub = if is_py {
                            format!("pass  {cmt} remat `{t}`")
                        } else {
                            format!("{cmt} remat `{t}`")
                        };
                        (body[idx].target, body[idx].text) = (None, stub);
                    } else if safe_direct_hoist {
                        let hoist_line = if is_c_family_or_go {
                            format_c_family_or_go_hoist(
                                &pad,
                                &t,
                                code_rhs,
                                var_type.as_deref(),
                                func.language,
                            )
                        } else {
                            format_hoist_assign(
                                is_py,
                                &pad,
                                &t,
                                code_rhs,
                                is_mut_decl,
                                var_type.as_deref(),
                            )
                        };
                        hoisted.push(hoist_line);
                        variant.remove(&t);
                        hoist += 1;
                        delta += 10.0;
                        let stub = if is_py {
                            format!("pass  {cmt} hoisted `{t}`")
                        } else {
                            format!("{cmt} hoisted `{t}`")
                        };
                        (body[idx].target, body[idx].text) = (None, stub);
                    } else if can_hoist && live.len() < cfg.max_hot_locals {
                        let tmp = format!("_licm_{ti}");
                        ti += 1;
                        hoisted.push(asgn(&tmp, code_rhs));
                        live.insert(tmp.clone());
                        (body[idx].root, body[idx].text) =
                            (Some(arena.push(AeNode::Leaf(tmp.clone()))), tmp);
                        hoist += 1;
                        delta += 8.0;
                    } else if can_hoist {
                        remat += usize::from(cfg.enable_remat);
                    }
                }
                reads.extend(vs);
            } else {
                if let Some(ref t) = target_opt {
                    reads.insert(t.clone());
                }
                reads.extend(walk_idents(&body[idx].text, None, is_py).1);
            }
        }
        let len_shadowed = pre_targets.contains("len")
            || writes.contains_key("len")
            || func.loop_vars.iter().any(|v| v == "len");
        for (sub, wt) in inv_subexprs(&body, is_py, &variant, &mutated) {
            if let Some(arg) = sub.strip_prefix("len(").and_then(|s| s.strip_suffix(')'))
                && (len_shadowed || !pre_sized.contains(arg))
            {
                continue;
            }
            if live.len() + 1 > cfg.max_hot_locals {
                remat += usize::from(cfg.enable_remat);
                continue;
            }
            let tmp = format!("_licm_{ti}");
            ti += 1;
            let hits = repl_body(&mut body, &sub, &tmp, cmt, is_py);
            if hits > 0 {
                hoisted.push(asgn(&tmp, &sub));
                live.insert(tmp);
                hoist += 1;
                delta += wt * hits as f64;
            }
        }
    }
    let mut footer_lines = func.footer_lines.clone();
    let skip_eqsat_for_non_i64 = func.language == AegraphLang::Rust
        && rust_func_uses_non_i64_int(&func.header_lines, &pre, &body, &footer_lines);
    let (mut eqsat_rewrites, mut genuine_eqsat_savings) = if skip_eqsat_for_non_i64 {
        (Vec::new(), 0.0)
    } else {
        crate::eqsat::compute_safe_eqsat_rewrites_with_facts(
            &extracted_exprs,
            func.language,
            &inferred_domain_facts,
            |e| !walk_idents(e, None, is_py).1.is_empty(),
        )
    };
    if !eqsat_rewrites.is_empty() {
        apply_expr_rewrites_to_stmts(&mut pre, &eqsat_rewrites, is_py);
        apply_expr_rewrites_to_stmts(&mut body, &eqsat_rewrites, is_py);
        apply_expr_rewrites_to_lines(&mut hoisted, &eqsat_rewrites, is_py);
        apply_expr_rewrites_to_lines(&mut footer_lines, &eqsat_rewrites, is_py);
    }
    let mut page_fault_warnings = Vec::new();
    if cfg.penalize_minor_page_faults {
        if is_c_family_or_go {
            let (ml_warns, ml_penalty) = check_multilang_allocations(&body, func.language);
            delta -= ml_penalty;
            page_fault_warnings.extend(ml_warns);
        } else {
            let pats = if is_py { PY_ALLOCS } else { RS_ALLOCS };
            for s in &body {
                if let Some(parts) = pats
                    .split(';')
                    .map(|r| r.split('|').collect::<Vec<_>>())
                    .find(|v| s.text.contains(v[0]))
                {
                    delta -= parts[2].parse::<f64>().unwrap_or(0.0);
                    page_fault_warnings.push(format!(
                        "line {}: `{}` triggers gVisor Systrap minor page faults; {}",
                        s.line_index + 1,
                        parts[0],
                        parts[1]
                    ));
                }
            }
        }
    }
    let render_any = |s: &SsaStmt| {
        if is_c_family_or_go {
            render_c_family_or_go_stmt(s, func.language)
        } else {
            render_stmt(s, is_py)
        }
    };
    let mut out = func.header_lines.clone();
    let doc_end = if is_py {
        leading_py_docstring_end(&pre)
    } else {
        0
    };
    out.extend(pre[..doc_end].iter().map(&render_any));
    out.extend(preinit_lines);
    out.extend(pre[doc_end..].iter().map(&render_any));
    out.extend(hoisted);
    if let Some(ref lh) = func.loop_header {
        out.push(lh.clone());
        out.extend(body.iter().map(&render_any));
    }
    out.extend(footer_lines);
    let mut optimized_source = out.join("\n");
    // Close the `egglog -> aegraph` gap: harvest any nested CST pure expressions not already
    // rewritten at top-level statement RHS and splice `egglog`-optimal expressions losslessly.
    if !skip_eqsat_for_non_i64 && super::cst::has_cst_parser(func.language) {
        if let Some(cst_spans) =
            super::cst::cst_extract_expr_nodes(&optimized_source, func.language)
        {
            let mut extra_exprs = Vec::new();
            let mut seen_sexpr = BTreeSet::new();
            for existing in &extracted_exprs {
                if let Ok(sx) = super::normalize_kernel_expr_input_for_lang(existing, func.language)
                {
                    seen_sexpr.insert(sx);
                }
            }
            for span in cst_spans {
                let trimmed = span.raw_text.trim();
                if seen_sexpr.insert(span.normalized_sexpr)
                    && !walk_idents(trimmed, None, is_py).1.is_empty()
                {
                    extra_exprs.push(trimmed.to_owned());
                }
            }
            if !extra_exprs.is_empty() {
                let (extra_rw, extra_savings) =
                    crate::eqsat::compute_safe_eqsat_rewrites_with_facts(
                        &extra_exprs,
                        func.language,
                        &inferred_domain_facts,
                        |e| !walk_idents(e, None, is_py).1.is_empty(),
                    );
                genuine_eqsat_savings += extra_savings;
                for pair in extra_rw {
                    if !eqsat_rewrites.contains(&pair) {
                        eqsat_rewrites.push(pair);
                    }
                }
            }
        }
        if !eqsat_rewrites.is_empty() {
            let (spliced, _hits) = super::cst::cst_splice_expressions(
                &optimized_source,
                &eqsat_rewrites,
                func.language,
            );
            optimized_source = spliced;
        }
    }
    let is_compiled = func.language != AegraphLang::Python;
    let has_genuine_compiled_win = hoist > 0 || gvn > 0 || genuine_eqsat_savings > 1e-9;
    let llvm_o3_equivalent = is_compiled && !has_genuine_compiled_win;
    if is_compiled {
        if llvm_o3_equivalent {
            // Preserve negative allocation/page-fault warnings while zeroing phantom O3 scalar gains.
            if delta > 0.0 {
                delta = 0.0;
            }
        } else if genuine_eqsat_savings > 0.0 {
            delta += genuine_eqsat_savings;
        }
    }
    AegraphReport {
        optimized_source,
        gvn_eliminated: gvn,
        licm_hoisted: hoist,
        rematerialized_count: remat,
        load_fast_check_preinits: preinits,
        page_fault_warnings,
        extracted_exprs,
        ranked_extracted_exprs,
        inferred_domain_facts,
        estimated_cost_delta: normalize_zero(delta),
        estimated_peak_locals: live.len(),
        llvm_o3_equivalent,
    }
}

/// Runs [`elaborate_aegraph`] through a `PreservedAnalyses`-style lazy invalidation cache,
/// returning `(report, cache_hit)`.
pub fn elaborate_aegraph_cached(
    func: &AegraphFunc,
    cfg: &ElaborationConfig,
    cache: &mut super::cache::PreservedAnalysesCache,
) -> (AegraphReport, bool) {
    cache.get_or_elaborate(func, cfg)
}

struct GvnScope {
    marker: usize,
    entry_act: BTreeMap<String, (AeId, String)>,
    killed_vars: BTreeSet<String>,
}

fn invalidate_gvn_vars(
    act: &mut BTreeMap<String, (AeId, String)>,
    vars: &BTreeSet<String>,
    is_py: bool,
) {
    if vars.is_empty() {
        return;
    }
    act.retain(|k, (_, v)| {
        !vars.contains(v)
            && !walk_idents(k, None, is_py)
                .1
                .iter()
                .any(|id| vars.contains(id))
    });
}

fn record_killed_vars(scopes: &mut [GvnScope], vars: &BTreeSet<String>) {
    if let Some(top) = scopes.last_mut() {
        top.killed_vars.extend(vars.iter().cloned());
    }
}

fn pop_gvn_scope(
    scopes: &mut Vec<GvnScope>,
    act: &mut BTreeMap<String, (AeId, String)>,
    is_py: bool,
) {
    if let Some(top) = scopes.pop() {
        *act = top.entry_act;
        invalidate_gvn_vars(act, &top.killed_vars, is_py);
        record_killed_vars(scopes, &top.killed_vars);
    }
}

fn is_py_block_header(code: &str) -> bool {
    const HEADERS: &[&str] = &[
        "if ",
        "elif ",
        "else:",
        "for ",
        "while ",
        "try:",
        "except",
        "finally:",
        "with ",
        "match ",
        "case ",
        "def ",
        "async def ",
        "class ",
    ];
    HEADERS.iter().any(|h| code.starts_with(h))
}

fn is_py_continuation(code: &str) -> bool {
    const CONTS: &[&str] = &["elif ", "else:", "except", "finally:", "case "];
    CONTS.iter().any(|h| code.starts_with(h))
}

fn is_rs_continuation(code: &str) -> bool {
    let unclosed = code.trim_start_matches(['}', ' ', '\t']);
    unclosed.starts_with("else if ") || unclosed.starts_with("else {") || unclosed == "else"
}

fn collect_stmt_writes(s: &SsaStmt, is_py: bool) -> BTreeSet<String> {
    let mut vars = BTreeSet::new();
    if let Some(ref t) = s.target {
        vars.insert(t.clone());
    }
    for et in &s.extra_targets {
        vars.insert(et.clone());
    }
    for (obj, m) in receivers(std::slice::from_ref(s), is_py) {
        if m != "get" {
            vars.insert(obj);
        }
    }
    vars
}

fn collect_nested_block_writes(
    stmts: &[SsaStmt],
    header_idx: usize,
    is_py: bool,
) -> BTreeSet<String> {
    let mut vars = BTreeSet::new();
    let header_marker = if is_py {
        stmts[header_idx].indent
    } else {
        stmts[header_idx].block_depth
    };
    for st in &stmts[header_idx + 1..] {
        let cur = if is_py { st.indent } else { st.block_depth };
        if cur <= header_marker {
            break;
        }
        vars.extend(collect_stmt_writes(st, is_py));
    }
    vars
}

fn run_gvn(
    stmts: &mut [SsaStmt],
    arena: &mut AeArena,
    seed: &BTreeMap<String, (AeId, String)>,
    is_py: bool,
    kill_on_entry: &BTreeSet<String>,
) -> (usize, BTreeMap<String, (AeId, String)>) {
    let mut act = seed.clone();
    invalidate_gvn_vars(&mut act, kill_on_entry, is_py);
    let mut scopes: Vec<GvnScope> = Vec::new();
    let mut elim = 0usize;
    let cmt = if is_py { "#" } else { "//" };

    for idx in 0..stmts.len() {
        let code = split_code_and_comment(&stmts[idx].text, is_py)
            .0
            .trim()
            .to_owned();
        if code.is_empty() || is_stub_comment(&stmts[idx].text, cmt) {
            continue;
        }
        let marker = if is_py {
            stmts[idx].indent
        } else {
            stmts[idx].block_depth
        };
        let is_cont = if is_py {
            is_py_continuation(&code)
        } else {
            is_rs_continuation(&code)
        };
        while scopes.last().is_some_and(|top| {
            if is_cont {
                marker < top.marker
            } else {
                marker <= top.marker
            }
        }) {
            pop_gvn_scope(&mut scopes, &mut act, is_py);
        }

        let own_writes = collect_stmt_writes(&stmts[idx], is_py);
        if is_cont
            && let Some(top) = scopes.last_mut()
            && top.marker == marker
        {
            act = top.entry_act.clone();
            top.killed_vars.extend(own_writes.iter().cloned());
            invalidate_gvn_vars(&mut act, &own_writes, is_py);
            continue;
        }

        let opens_scope = if is_py {
            is_py_block_header(&code) && code.ends_with(':')
        } else {
            brace_delta_code(&code, false) > 0
        };
        if opens_scope {
            let unclosed = if is_py {
                code.as_str()
            } else {
                code.trim_start_matches(['}', ' ', '\t'])
            };
            let is_nested_loop = unclosed.starts_with("for ")
                || unclosed.starts_with("while ")
                || (!is_py && (unclosed == "loop" || unclosed.starts_with("loop ")));
            let mut killed = own_writes.clone();
            if is_nested_loop {
                killed.extend(collect_nested_block_writes(stmts, idx, is_py));
                invalidate_gvn_vars(&mut act, &killed, is_py);
            } else {
                invalidate_gvn_vars(&mut act, &own_writes, is_py);
            }
            scopes.push(GvnScope {
                marker,
                entry_act: act.clone(),
                killed_vars: killed,
            });
            continue;
        }

        let s = &mut stmts[idx];
        let Some(t) = s.target.clone() else {
            invalidate_gvn_vars(&mut act, &own_writes, is_py);
            record_killed_vars(&mut scopes, &own_writes);
            continue;
        };
        let key: String = code.chars().filter(|c| !c.is_whitespace()).collect();
        let ok = s.assign_op.is_none()
            && is_referentially_transparent_expr(&code, is_py, kill_on_entry)
            && !is_atom(&code)
            && !walk_idents(&code, None, is_py).1.contains(&t);
        if let (true, Some((lid, lv)), Some(r)) =
            (ok, act.get(&key).filter(|(_, v)| v != &t).cloned(), s.root)
        {
            arena.union(lid, r);
            (s.text, s.root) = (lv, Some(arena.find_canonical(lid)));
            record_killed_vars(&mut scopes, &own_writes);
            elim += 1;
        } else {
            invalidate_gvn_vars(&mut act, &own_writes, is_py);
            record_killed_vars(&mut scopes, &own_writes);
            if let (true, Some(r)) = (ok, s.root) {
                act.insert(key, (r, t));
            }
        }
    }
    while !scopes.is_empty() {
        pop_gvn_scope(&mut scopes, &mut act, is_py);
    }
    (elim, act)
}

fn parse_stmt(
    tr: &str,
    indent: usize,
    line_index: usize,
    is_py: bool,
    in_cond: bool,
    branch_group: Option<usize>,
    arena: &mut AeArena,
) -> SsaStmt {
    let mut st = SsaStmt {
        target: None,
        assign_op: None,
        text: tr.into(),
        root: None,
        indent,
        line_index,
        in_cond,
        branch_group,
        loop_depth: 1,
        extra_targets: Vec::new(),
        is_let_decl: false,
        is_mut_decl: false,
        var_type: None,
        block_depth: 0,
    };
    let cmt = if is_py { "#" } else { "//" };
    if tr.starts_with(cmt) {
        return st;
    }
    let code_only = split_code_and_comment(tr, is_py).0.trim();
    if is_py {
        for wt in extract_with_targets(code_only) {
            push_unique(&mut st.extra_targets, wt);
        }
    }
    for cv in extract_comp_vars(code_only, is_py) {
        push_unique(&mut st.extra_targets, cv);
    }
    let b = code_only
        .strip_suffix(';')
        .filter(|_| !is_py)
        .unwrap_or(code_only)
        .trim();
    let (is_let_decl, is_mut_decl, s) = if is_py {
        (false, false, b)
    } else if let Some(rest) = b.strip_prefix("let mut ") {
        (true, true, rest.trim_start())
    } else if let Some(rest) = b.strip_prefix("let ") {
        (true, false, rest.trim_start())
    } else {
        (false, false, b)
    };
    st.is_let_decl = is_let_decl;
    st.is_mut_decl = is_mut_decl;
    if !is_py
        && let (Some(open_b), Some(close_b)) = (s.find('{'), s.rfind('}'))
        && close_b > open_b
        && (s.starts_with("if ") || s.starts_with("else") || s.starts_with("} else"))
    {
        for w in extract_inline_block_writes(&s[open_b + 1..close_b]) {
            push_unique(&mut st.extra_targets, w);
        }
        return st;
    }
    if let Some((raw_l, raw_r)) = s.split_once('=')
        && !raw_r.starts_with('=')
        && !raw_l.ends_with(['=', '!'])
        && !raw_l.contains(['{', '}', ';'])
    {
        let op = ["<<", ">>", "//", "+", "-", "*", "%", "&", "|", "^"]
            .into_iter()
            .find(|o| raw_l.ends_with(o));
        let is_cmp = op.is_none() && raw_l.ends_with(['<', '>']);
        let lhs = op.map_or(raw_l, |o| &raw_l[..raw_l.len() - o.len()]).trim();
        let (name, var_type) = if is_py {
            (lhs, None)
        } else if is_let_decl {
            split_top_level_type(lhs)
        } else {
            (lhs, None)
        };
        let r = raw_r.trim();
        let rhs_opens_multiline_block =
            !is_py && (r.ends_with('{') || brace_delta_code(r, false) > 0);
        if !is_cmp && is_ident(name) && rhs_opens_multiline_block {
            // Preserve multi-line Rust block initializers (`let tp = if ... {`) verbatim so
            // render_stmt never emits a stray `;` after `{`, while still tracking `name` as written.
            push_unique(&mut st.extra_targets, name.into());
        } else if !is_cmp && is_ident(name) {
            let root = Some(arena.push(if is_atom(r) {
                AeNode::Leaf(r.into())
            } else {
                AeNode::Expr(r.into())
            }));
            (st.target, st.assign_op, st.text, st.root, st.var_type) = (
                Some(name.into()),
                op.map(|o| format!("{o}=")),
                r.into(),
                root,
                var_type.map(str::to_owned),
            );
        } else if !is_cmp && let Some(unpacked) = extract_unpack_targets(name) {
            for ut in unpacked {
                push_unique(&mut st.extra_targets, ut);
            }
        } else if !is_cmp && let Some(base) = extract_mutated_base(name) {
            push_unique(&mut st.extra_targets, base);
        }
    }
    st
}

/// Returns `true` when conditionally assigned Python variable `name` (defined at `def_pos`)
/// may actually be read before assignment on a dominating path (either outside its own branch
/// group/indentation block, in the loop header, or in footer lines). Prevents emitting dead
/// `old = None` pre-initializations for strictly branch-local temporaries.
fn is_py_var_read_without_dom_def(
    name: &str,
    def_pos: usize,
    def_stmt: &SsaStmt,
    ordered_stmts: &[&SsaStmt],
    loop_header_vars: &BTreeSet<String>,
    footer_vars: &BTreeSet<String>,
) -> bool {
    if loop_header_vars.contains(name) || footer_vars.contains(name) {
        return true;
    }
    let mut still_in_def_block = true;
    for (idx, stmt) in ordered_stmts.iter().enumerate() {
        let code = split_code_and_comment(&stmt.text, true).0;
        let ids = walk_idents(code, None, true).1;
        if idx > def_pos && stmt.indent < def_stmt.indent {
            still_in_def_block = false;
        }
        if !ids.contains(name) {
            continue;
        }
        // Any read earlier than this conditional assignment, or self-referencing RHS, may be unbound.
        if idx <= def_pos {
            return true;
        }
        // Once indentation drops below `def_stmt.indent`, we exited the defining `if` block.
        if !still_in_def_block {
            return true;
        }
    }
    false
}

fn compute_variant_fixed_point(
    loop_vars: &[String],
    body: &[SsaStmt],
    mutated: &BTreeSet<String>,
    writes: &BTreeMap<String, usize>,
    is_py: bool,
) -> BTreeSet<String> {
    let cmt = if is_py { "#" } else { "//" };
    let mut variant: BTreeSet<String> = loop_vars.iter().cloned().collect();
    variant.extend(mutated.iter().cloned());
    let mut defined_so_far: BTreeSet<String> = BTreeSet::new();
    for s in body {
        variant.extend(s.extra_targets.iter().cloned());
        if is_stub_comment(&s.text, cmt) {
            continue;
        }
        let rhs_idents = walk_idents(&s.text, None, is_py).1;
        if let Some(ref t) = s.target
            && (s.assign_op.is_some()
                || s.in_cond
                || s.loop_depth >= 2
                || writes.get(t).copied().unwrap_or(0) > 1
                || rhs_idents.contains(t))
        {
            variant.insert(t.clone());
        }
        for id in &rhs_idents {
            if writes.contains_key(id) && !defined_so_far.contains(id) {
                variant.insert(id.clone());
            }
        }
        if let Some(ref t) = s.target
            && s.assign_op.is_none()
            && !s.in_cond
            && s.loop_depth == 1
        {
            defined_so_far.insert(t.clone());
        }
    }
    loop {
        let mut changed = false;
        for s in body {
            if let Some(ref t) = s.target
                && !variant.contains(t)
                && walk_idents(&s.text, None, is_py)
                    .1
                    .iter()
                    .any(|v| variant.contains(v))
            {
                changed |= variant.insert(t.clone());
            }
        }
        if !changed {
            break;
        }
    }
    variant
}

#[cfg(test)]
mod tests {
    use super::*;
    fn py(src: &str, name: &str) -> AegraphReport {
        elaborate_aegraph(
            &lift_function_from_source(src, name, AegraphLang::Python).expect("lift"),
            &ElaborationConfig::default(),
        )
    }
    #[test]
    fn hoists_bitmask_and_method_alias_and_extracts_exprs() {
        let r = py(
            "def kernel(arr):\n    out = []\n    for x in arr:\n        mask = (1 << 5) - 1\n        y = x & mask\n        out.append(y)\n    return out\n",
            "kernel",
        );
        let o = &r.optimized_source;
        assert!(
            r.licm_hoisted >= 2 && r.estimated_cost_delta > 0.0 && o.contains("_out_append(y)")
        );
        assert!(
            o.contains("mask = (1 << 5) - 1")
                && r.extracted_exprs.iter().any(|e| e.contains("(1 << 5) - 1"))
        );
        let var_shift = py(
            "def kernel_var(arr, k):\n    out = []\n    for x in arr:\n        mask = (1 << k) - 1\n        y = x & mask\n        out.append(y)\n    return out\n",
            "kernel_var",
        );
        let lp = var_shift
            .optimized_source
            .find("for x in arr:")
            .expect("loop");
        assert!(
            !var_shift.optimized_source[..lp].contains("(1 << k)"),
            "must not speculatively hoist variable shift:\n{}",
            var_shift.optimized_source
        );
    }
    #[test]
    fn flags_in_loop_allocations_under_gvisor_systrap() {
        let r = py(
            "def leaky(lines):\n    out = []\n    for line in lines:\n        parts = line.split()\n        tmp = [0] * 1024\n        out.append(parts)\n    return out\n",
            "leaky",
        );
        let ws = r.page_fault_warnings.join("\n");
        assert!(ws.contains(".split(") && ws.contains("[0] *"));
    }
    #[test]
    fn preinits_conditional_local_remat_and_gvn() {
        let br = py(
            "def branchy(arr, flag):\n    out = []\n    for x in arr:\n        if flag:\n            acc = x + 1\n        out.append(acc)\n    return out\n",
            "branchy",
        );
        assert!(br.load_fast_check_preinits == 1 && br.optimized_source.contains("    acc = 0"));
        let cr = py(
            "def crowded(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, arr, k):\n    out = []\n    for x in arr:\n        mask = (1 << k) - 1\n        out.append(x & mask)\n    return out\n",
            "crowded",
        );
        assert!(cr.rematerialized_count >= 1 && cr.optimized_source.contains("x & ((1 << k) - 1)"));
        let gv = py(
            "def dup_expr(arr, shift):\n    total = 0\n    for x in arr:\n        a = x << shift\n        b = x << shift\n        total += a + b\n    return total\n",
            "dup_expr",
        );
        assert!(gv.gvn_eliminated == 1 && gv.optimized_source.contains("b = a"));
    }

    fn assert_py_equiv(orig: &str, opt: &str, call_expr: &str) {
        let driver = "import sys\n\
orig_src, opt_src, expr = sys.argv[1], sys.argv[2], sys.argv[3]\n\
ns_orig, ns_opt = {}, {}\n\
exec(compile(orig_src, '<orig>', 'exec'), ns_orig)\n\
exec(compile(opt_src, '<opt>', 'exec'), ns_opt)\n\
r_orig = eval(expr, ns_orig)\n\
r_opt = eval(expr, ns_opt)\n\
assert r_orig == r_opt, f'{expr}: orig={r_orig!r} opt={r_opt!r}\\n---OPT---\\n{opt_src}'\n";
        let out = std::process::Command::new("python3")
            .args(["-c", driver, orig, opt, call_expr])
            .output()
            .expect("spawn python3");
        assert!(
            out.status.success(),
            "python3 oracle failed for {call_expr}:\nstdout: {}\nstderr: {}\n---OPT---\n{opt}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    fn remat_substitutes_into_normal_assignments_and_matches_python() {
        let orig = "def crowded_chain(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, arr, k):\n    out = []\n    for x in arr:\n        t = (1 << k) - 1\n        y = t + 1\n        out.append(x & y)\n    return out\n";
        let r = py(orig, "crowded_chain");
        let o = &r.optimized_source;
        assert!(r.rematerialized_count >= 1, "expected remat: {o}");
        assert!(
            o.contains("y = ((1 << k) - 1) + 1"),
            "expected remat substitution into normal assignment:\n{o}"
        );
        assert!(o.contains("pass  # remat `t`"), "expected pass stub:\n{o}");
        assert_py_equiv(
            orig,
            o,
            "crowded_chain(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,[3,7,15,31],3)",
        );
    }

    #[test]
    fn nested_loop_does_not_hoist_inner_var_and_matches_python() {
        let orig = "def nested(arr, m, pairs):\n    out = []\n    for i in arr:\n        acc = i\n        for j in range(m):\n            x = j * 2 + 1\n            acc += x\n        for u, v in pairs:\n            acc += u + v\n        out.append(acc)\n    return out\n";
        let r = py(orig, "nested");
        let o = &r.optimized_source;
        let loop_pos = o.find("for i in arr:").expect("outer loop");
        let inner_pos = o.find("for j in range(m):").expect("inner loop");
        assert!(
            !o[..loop_pos].contains("x = j * 2 + 1"),
            "must not hoist inner loop expr above outer loop:\n{o}"
        );
        assert!(
            !o[..inner_pos].contains("x = j * 2 + 1"),
            "must not hoist inner loop expr above inner loop:\n{o}"
        );
        assert_py_equiv(orig, o, "nested([1, 5, 10], 4, [(1, 2), (3, 4)])");
        assert_py_equiv(orig, o, "nested([1, 5, 10], 0, [])");

        let lifted = lift_function_from_source(
            "def extras(rows, path):\n    out = []\n    for r in rows:\n        with open(path) as f:\n            vals = [w * 2 for w in r]\n        out.append((f, vals))\n    return out\n",
            "extras",
            AegraphLang::Python,
        )
        .expect("lift extras");
        assert!(
            lifted
                .loop_body
                .iter()
                .any(|s| s.extra_targets.contains(&"f".to_owned()))
        );
        assert!(
            lifted
                .loop_body
                .iter()
                .any(|s| s.extra_targets.contains(&"w".to_owned()))
        );
    }

    #[test]
    fn tuple_unpacking_is_variant_and_matches_python() {
        let orig = "def fib_mix(arr):\n    a = 0\n    b = 1\n    out = []\n    for x in arr:\n        a, b = b, a + b\n        c = a + 1\n        out.append(x + c)\n    return out\n";
        let r = py(orig, "fib_mix");
        let o = &r.optimized_source;
        let loop_pos = o.find("for x in arr:").expect("loop");
        assert!(
            !o[..loop_pos].contains("c = a + 1"),
            "must not hoist expr depending on tuple-unpacked var:\n{o}"
        );
        assert!(
            !o[..loop_pos].contains("a, b = b, a + b"),
            "must not hoist tuple unpacking:\n{o}"
        );
        assert_py_equiv(orig, o, "fib_mix([1, 2, 3, 4, 5, 6])");
        assert_py_equiv(orig, o, "fib_mix([])");
    }

    #[test]
    fn single_statement_if_remat_avoids_indentation_error_and_matches_python() {
        let orig_dead = "def cond_dead(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, arr, k, flag):\n    out = []\n    for x in arr:\n        if flag:\n            mask = (1 << k) - 1\n        out.append(x + 1)\n    return out\n";
        let r_dead = py(orig_dead, "cond_dead");
        assert!(
            r_dead.optimized_source.contains("pass  # remat `mask`"),
            "expected valid pass stub inside single-statement if:\n{}",
            r_dead.optimized_source
        );
        assert_py_equiv(
            orig_dead,
            &r_dead.optimized_source,
            "cond_dead(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,[3,7,15],3,True)",
        );
        assert_py_equiv(
            orig_dead,
            &r_dead.optimized_source,
            "cond_dead(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,[3,7,15],3,False)",
        );

        let orig_live = "def cond_live(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, arr, k, flag):\n    mask = 0\n    out = []\n    for x in arr:\n        if flag:\n            mask = (1 << k) - 1\n        out.append(x & mask)\n    return out\n";
        let r_live = py(orig_live, "cond_live");
        assert_py_equiv(
            orig_live,
            &r_live.optimized_source,
            "cond_live(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,[3,7,15],3,True)",
        );
        assert_py_equiv(
            orig_live,
            &r_live.optimized_source,
            "cond_live(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,[3,7,15],3,False)",
        );
    }

    #[test]
    fn inv_subexprs_hoists_only_unmutated_len_and_purity_check_rejects_allocs() {
        let lifted = lift_function_from_source(
            "def f(xs, arr):\n    total = 0\n    for x in xs:\n        total += x + len(arr)\n    return total\n",
            "f",
            AegraphLang::Python,
        )
        .expect("lift");
        let empty = BTreeSet::new();
        assert_eq!(
            inv_subexprs(&lifted.loop_body, true, &empty, &empty),
            vec![("len(arr)".to_owned(), 12.0)]
        );
        let mut mutd = BTreeSet::new();
        mutd.insert("arr".to_owned());
        assert!(inv_subexprs(&lifted.loop_body, true, &empty, &mutd).is_empty());
        assert!(!is_referentially_transparent_expr("[0, 0]", true, &empty));
        assert!(!is_referentially_transparent_expr(
            "heappop(pq)",
            true,
            &empty
        ));
        assert!(!is_referentially_transparent_expr("len(arr)", true, &mutd));
        assert!(is_referentially_transparent_expr(
            "x + len(arr)",
            true,
            &empty
        ));
    }

    #[test]
    fn compiled_targets_mark_llvm_o3_scalar_algebra_zero_savings_while_python_retains_gains() {
        let cfg = ElaborationConfig::default();

        // Compiled Rust scalar shift/mul/mod without LICM or GVN -> llvm_o3_equivalent=true, delta=0.0,
        // including shift-combined forms like `(x * 8) + ((x << 1) << 2) -> (x << 4)`.
        for rs_scalar in [
            "fn scale_mod(x: i64) -> i64 {\n    (x * 2) + ((x << 2) << 3)\n}\n",
            "fn scale_mod(x: i64) -> i64 {\n    (x * 8) + ((x << 1) << 2)\n}\n",
        ] {
            let rs_rep = elaborate_aegraph(
                &lift_function_from_source(rs_scalar, "scale_mod", AegraphLang::Rust)
                    .expect("lift rs"),
                &cfg,
            );
            assert!(rs_rep.llvm_o3_equivalent, "expected O3 equiv: {rs_rep:?}");
            assert!((rs_rep.estimated_cost_delta - 0.0).abs() < 1e-9);
        }

        // Compiled Rust with genuine LICM hoisting -> llvm_o3_equivalent=false, delta > 0.0.
        let rs_licm = "fn hot_loop(arr: &[i64], k: i64) -> i64 {\n    let mut acc = 0;\n    for x in arr {\n        let scale = k * 3 + 7;\n        acc += x + scale;\n    }\n    acc\n}\n";
        let rs_licm_rep = elaborate_aegraph(
            &lift_function_from_source(rs_licm, "hot_loop", AegraphLang::Rust)
                .expect("lift rs licm"),
            &cfg,
        );
        assert!(rs_licm_rep.licm_hoisted >= 1);
        assert!(!rs_licm_rep.llvm_o3_equivalent);
        assert!(rs_licm_rep.estimated_cost_delta > 0.0);

        // Python CPythonBigInt keeps full non-O3 optimization value (`llvm_o3_equivalent == false`).
        let py_rep = py(
            "def py_mask(a, b):\n    return (a & ~b) + (a * 2)\n",
            "py_mask",
        );
        assert!(!py_rep.llvm_o3_equivalent);
        assert!(py_rep.optimized_source.contains("((a | b) ^ b)"));
    }

    #[test]
    fn c_family_nested_for_and_control_headers_never_inject_semicolon_after_brace() {
        let c_src = r#"int solve_case(int n, int sn, const int *a) {
    int total = 0;
    for (int outer = 0; outer < n; outer++) {
        for (int i = 0; i < sn; i++) {
            if (a[i] > 0) {
                total += a[i];
            } else {
                total -= a[i];
            }
        }
    }
    return total;
}
"#;
        for lang in [AegraphLang::C, AegraphLang::Cpp, AegraphLang::Cuda] {
            let lifted = lift_function_from_source(c_src, "solve_case", lang).expect("lift c");
            let rep = elaborate_aegraph(&lifted, &ElaborationConfig::default());
            assert!(
                !rep.optimized_source.contains("{;"),
                "stray semicolon after `{{` for {lang:?}:\n{}",
                rep.optimized_source
            );
            assert!(
                rep.optimized_source
                    .contains("for (int i = 0; i < sn; i++) {"),
                "nested C for header corrupted for {lang:?}:\n{}",
                rep.optimized_source
            );
        }
    }
}
