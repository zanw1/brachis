//! CPython 3.13 16-slot liveness-aware walrus-CSE scheduler and S-expression / Python / Rust
//! code lowering for [`KernelExpr`].

use std::collections::{BTreeMap, BTreeSet};

use crate::eqsat::cost::{CostTarget, ctor_base_millicost, node_canonical_key};
use crate::eqsat::ir::{KernelExpr, KernelLang, alpha_rename_lets};

/// CPython 3.13 fast-local budget preserving `LOAD_FAST_LOAD_FAST` superinstructions.
pub const CPYTHON_FAST_LOCAL_SLOTS: usize = 16;

/// Result produced by the CPython 16-slot liveness-aware DAG CSE scheduler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LivenessSchedule {
    pub code: Option<String>,
    pub estimated_peak_locals: usize,
    pub rematerialized: bool,
}

/// Renders `expr` as a canonical S-expression string.
#[must_use]
pub fn render_sexpr(expr: &KernelExpr) -> String {
    expr.to_string()
}

/// Lowers `expr` to clean, dependency-free Python 3.13 code.
///
/// Matches `KernelLang`'s truncating-toward-zero integer `Div`/`Rem` semantics even for negative
/// operands and lifts any non-top-level `Loop` into a helper `def` so `while` never appears
/// inside a parenthesized expression.
#[must_use]
pub fn render_python(expr: &KernelExpr) -> String {
    let renamed = alpha_rename_lets(expr);
    let nodes = renamed.nodes();
    if nodes.is_empty() {
        return String::new();
    }
    let stmt_pos = collect_stmt_positions(nodes, nodes.len() - 1);
    let used_names = collect_used_names(nodes);
    let mut hoisted_defs: Vec<String> = Vec::new();
    let mut loop_counter = 0usize;
    let mut r: Vec<String> = Vec::with_capacity(nodes.len());
    for (idx, node) in nodes.iter().enumerate() {
        let s = match node {
            KernelLang::Const(c) => c.to_string(),
            KernelLang::Var(sym) => sym.clone(),
            KernelLang::And([a, b]) => format!("({} & {})", r[*a], r[*b]),
            KernelLang::Or([a, b]) => format!("({} | {})", r[*a], r[*b]),
            KernelLang::Xor([a, b]) => format!("({} ^ {})", r[*a], r[*b]),
            KernelLang::Not(a) => format!("(~{})", r[*a]),
            KernelLang::Neg(a) => format!("(-{})", r[*a]),
            KernelLang::Shl([a, b]) => format!("({} << {})", r[*a], r[*b]),
            KernelLang::Shr([a, b]) => format!("({} >> {})", r[*a], r[*b]),
            KernelLang::Popcnt(a) => format!("{}.bit_count()", wrap_for_method(&r[*a])),
            KernelLang::Tzcnt(a) => {
                let x = wrap_for_method(&r[*a]);
                format!("(({x} & -{x}).bit_length() - 1 if {x} else 64)")
            }
            KernelLang::WordPopcnt(a) => {
                format!("(({} & 0xFFFFFFFFFFFFFFFF).bit_count())", r[*a])
            }
            KernelLang::WordTzcnt(a) => {
                format!(
                    "(((({0} & 0xFFFFFFFFFFFFFFFF) & -({0} & 0xFFFFFFFFFFFFFFFF)).bit_length() - 1) if ({0} & 0xFFFFFFFFFFFFFFFF) else 64)",
                    r[*a]
                )
            }
            KernelLang::BitLen(a) => format!("{}.bit_length()", wrap_for_method(&r[*a])),
            KernelLang::ClearLsb(a) => format!("({0} & ({0} - 1))", r[*a]),
            KernelLang::IsolateLsb(a) => format!("({0} & (-{0}))", r[*a]),
            KernelLang::LsbIndexPlus1(a) => format!("(({0} & (-{0})).bit_length())", r[*a]),
            KernelLang::Add([a, b]) => format!("({} + {})", r[*a], r[*b]),
            KernelLang::Sub([a, b]) => format!("({} - {})", r[*a], r[*b]),
            KernelLang::Mul([a, b]) => format!("({} * {})", r[*a], r[*b]),
            KernelLang::Div([a, b]) => format_python_trunc_div(nodes, *a, *b, &r[*a], &r[*b], idx),
            KernelLang::Rem([a, b]) => format_python_trunc_rem(nodes, *a, *b, &r[*a], &r[*b], idx),
            KernelLang::FloorDiv([a, b]) => format!("({} // {})", r[*a], r[*b]),
            KernelLang::FloorMod([a, b]) => format!("({} % {})", r[*a], r[*b]),
            KernelLang::Min([a, b]) => format!("min({}, {})", r[*a], r[*b]),
            KernelLang::Max([a, b]) => format!("max({}, {})", r[*a], r[*b]),
            KernelLang::AbsDiff([a, b]) => format!("abs({} - {})", r[*a], r[*b]),
            KernelLang::Select([c, t, f]) => format!("({} if {} else {})", r[*t], r[*c], r[*f]),
            KernelLang::Gamma([p, t, f]) => {
                format!("(({}) if ({}) else ({}))", r[*t], r[*p], r[*f])
            }
            KernelLang::PackTriple([w, u, v]) => {
                format!("((({}) << 28) | (({}) << 14) | ({}))", r[*w], r[*u], r[*v])
            }
            KernelLang::Let(name, [val, body]) => {
                if stmt_pos[idx] && (r[*body].contains('\n') || r[*body].starts_with("_acc = ")) {
                    format!("{name} = {}\n{}", r[*val], r[*body])
                } else {
                    format!("(({name} := {}), {})[1]", r[*val], r[*body])
                }
            }
            KernelLang::Loop([init, cond, body]) => format_python_loop(
                PyLoopRender {
                    nodes,
                    cond_idx: *cond,
                    body_idx: *body,
                    init_code: &r[*init],
                    cond_code: &r[*cond],
                    body_code: &r[*body],
                    is_stmt: stmt_pos[idx],
                    used_names: &used_names,
                },
                &mut loop_counter,
                &mut hoisted_defs,
            ),
        };
        r.push(s);
    }
    let body = r.pop().unwrap_or_default();
    if hoisted_defs.is_empty() {
        body
    } else {
        format!("{}\n{body}", hoisted_defs.join("\n"))
    }
}

fn collect_stmt_positions(nodes: &[KernelLang], root: usize) -> Vec<bool> {
    let mut stmt_pos = vec![false; nodes.len()];
    let mut cur = Some(root);
    while let Some(idx) = cur {
        stmt_pos[idx] = true;
        cur = match nodes.get(idx) {
            Some(KernelLang::Let(_, [_val, body])) => Some(*body),
            _ => None,
        };
    }
    stmt_pos
}

fn collect_used_names(nodes: &[KernelLang]) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for node in nodes {
        match node {
            KernelLang::Var(v) => {
                names.insert(v.clone());
            }
            KernelLang::Let(name, _) => {
                names.insert(name.clone());
            }
            _ => {}
        }
    }
    names
}

struct PyLoopRender<'a> {
    nodes: &'a [KernelLang],
    cond_idx: usize,
    body_idx: usize,
    init_code: &'a str,
    cond_code: &'a str,
    body_code: &'a str,
    is_stmt: bool,
    used_names: &'a BTreeSet<String>,
}

/// Lowers a `Loop` node to Python, binding `_i` for both counted `for` and conditioned `while` loops.
fn format_python_loop(
    req: PyLoopRender<'_>,
    loop_counter: &mut usize,
    hoisted_defs: &mut Vec<String>,
) -> String {
    let body_block = indent_lines(req.body_code, 4);
    let is_while = subtree_has_free_var(req.nodes, req.cond_idx, "_acc");
    let uses_i = subtree_has_free_var(req.nodes, req.cond_idx, "_i")
        || subtree_has_free_var(req.nodes, req.body_idx, "_i");
    let header = if is_while {
        format!("while {}:", req.cond_code)
    } else if uses_i {
        format!("for _i in range(max(0, int({}))):", req.cond_code)
    } else {
        format!("for _ in range(max(0, int({}))):", req.cond_code)
    };
    let (i_init_top, i_step_top, i_init_fn, i_step_fn) = if is_while && uses_i {
        (
            "_i = 0\n",
            "\n    _i += 1",
            "    _i = 0\n",
            "\n        _i += 1",
        )
    } else {
        ("", "", "", "")
    };
    if req.is_stmt {
        format!(
            "_acc = {}\n{i_init_top}{header}\n    _acc = {}{i_step_top}",
            req.init_code,
            body_block.trim_start()
        )
    } else {
        let fn_name = next_fresh_loop_name(req.used_names, loop_counter);
        hoisted_defs.push(format!(
            "def {fn_name}(_acc):\n{i_init_fn}    {header}\n        _acc = {}{i_step_fn}\n    return _acc",
            body_block.trim_start()
        ));
        format!("{fn_name}({})", req.init_code)
    }
}

fn next_fresh_loop_name(used: &BTreeSet<String>, counter: &mut usize) -> String {
    loop {
        let name = format!("_loop_{}", *counter);
        *counter += 1;
        if !used.contains(&name) {
            return name;
        }
    }
}

pub(crate) fn subtree_has_free_var(nodes: &[KernelLang], idx: usize, target: &str) -> bool {
    match &nodes[idx] {
        KernelLang::Var(name) => name == target,
        KernelLang::Const(_) => false,
        KernelLang::Let(name, [val, body]) => {
            subtree_has_free_var(nodes, *val, target)
                || (name != target && subtree_has_free_var(nodes, *body, target))
        }
        KernelLang::Loop([init, cond, body]) => {
            subtree_has_free_var(nodes, *init, target)
                || (target != "_acc"
                    && (subtree_has_free_var(nodes, *cond, target)
                        || subtree_has_free_var(nodes, *body, target)))
        }
        other => other
            .children()
            .iter()
            .any(|&c| subtree_has_free_var(nodes, c, target)),
    }
}

fn indent_lines(text: &str, spaces: usize) -> String {
    let pad = " ".repeat(spaces);
    text.lines()
        .map(|line| format!("{pad}{line}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Emits exact arbitrary-precision Python truncating-toward-zero integer division.
fn format_python_trunc_div(
    nodes: &[KernelLang],
    a_idx: usize,
    b_idx: usize,
    a_str: &str,
    b_str: &str,
    node_idx: usize,
) -> String {
    if let (KernelLang::Const(a), KernelLang::Const(b)) = (&nodes[a_idx], &nodes[b_idx])
        && *a >= 0
        && *b > 0
    {
        return format!("({a_str} // {b_str})");
    }
    let da = format!("_da{node_idx}");
    let db = format!("_db{node_idx}");
    format!(
        "(({da} := {a_str}), ({db} := {b_str}), (-(abs({da}) // abs({db})) if ({da} < 0) ^ ({db} < 0) else (abs({da}) // abs({db}))))[2]"
    )
}

/// Emits exact arbitrary-precision Python truncating-toward-zero integer remainder.
fn format_python_trunc_rem(
    nodes: &[KernelLang],
    a_idx: usize,
    b_idx: usize,
    a_str: &str,
    b_str: &str,
    node_idx: usize,
) -> String {
    if let (KernelLang::Const(a), KernelLang::Const(b)) = (&nodes[a_idx], &nodes[b_idx])
        && *a >= 0
        && *b > 0
    {
        return format!("({a_str} % {b_str})");
    }
    let ra = format!("_ra{node_idx}");
    let rb = format!("_rb{node_idx}");
    format!(
        "(({ra} := {a_str}), ({rb} := {b_str}), (-(abs({ra}) % abs({rb})) if {ra} < 0 else (abs({ra}) % abs({rb}))))[2]"
    )
}

/// Estimates peak live CPython fast-local slots consumed by `expr` with full CSE enabled.
#[must_use]
pub fn estimate_peak_locals(expr: &KernelExpr) -> usize {
    let nodes = expr.nodes();
    if nodes.is_empty() {
        return 0;
    }
    let keys = build_canonical_keys(nodes);
    let cse = collect_cse_candidates(nodes, &keys);
    measure_peak_locals(nodes, &keys, &cse)
}

/// Lowers `expr` to Python 3.8+ walrus-CSE code when any compound subexpression repeats `>= 2`
/// times unconditionally under the default 16-slot CPython fast-local budget.
#[must_use]
pub fn render_python_cse(expr: &KernelExpr) -> Option<String> {
    render_python_cse_with_quota(expr, CPYTHON_FAST_LOCAL_SLOTS).code
}

/// Schedules walrus-CSE bindings while respecting CPython's `max_locals` fast-local slot quota.
/// Rematerializes cheap operations (`+`, `-`, `&`, `|`, `^`, `<<`, `>>`, unary `-`) when live
/// bindings would otherwise spill past slot 16 and disable `LOAD_FAST_LOAD_FAST`.
#[must_use]
pub fn render_python_cse_with_quota(expr: &KernelExpr, max_locals: usize) -> LivenessSchedule {
    let renamed = alpha_rename_lets(expr);
    let nodes = renamed.nodes();
    if nodes.is_empty() {
        return LivenessSchedule {
            code: None,
            estimated_peak_locals: 0,
            rematerialized: false,
        };
    }
    let keys = build_canonical_keys(nodes);
    let mut cse_keys = collect_cse_candidates(nodes, &keys);
    if cse_keys.is_empty() {
        return LivenessSchedule {
            code: None,
            estimated_peak_locals: count_named_locals(nodes),
            rematerialized: false,
        };
    }

    let mut rematerialized = false;
    let mut peak = measure_peak_locals(nodes, &keys, &cse_keys);
    while peak > max_locals {
        let candidate = cse_keys
            .iter()
            .filter_map(|k| {
                let idx = keys.iter().position(|x| x == k)?;
                let op = &nodes[idx];
                is_cheap_remat_op(op).then_some((
                    ctor_base_millicost(op.egglog_ctor(), CostTarget::CPythonBigInt),
                    k.clone(),
                ))
            })
            .min();
        let Some((_, drop_key)) = candidate else {
            break;
        };
        cse_keys.remove(&drop_key);
        rematerialized = true;
        peak = measure_peak_locals(nodes, &keys, &cse_keys);
    }

    if cse_keys.is_empty() {
        return LivenessSchedule {
            code: None,
            estimated_peak_locals: peak,
            rematerialized,
        };
    }
    let stmt_pos = collect_stmt_positions(nodes, nodes.len() - 1);
    let used_names = collect_used_names(nodes);
    let mut ctx = PyCseCtx {
        nodes,
        keys: &keys,
        cse_keys: &cse_keys,
        assigned: BTreeMap::new(),
        next_idx: 0,
        stmt_pos: &stmt_pos,
        used_names: &used_names,
        hoisted_defs: Vec::new(),
        loop_counter: 0,
    };
    let out = render_python_node_cse(&mut ctx, nodes.len() - 1, true);
    let code_body = if ctx.hoisted_defs.is_empty() {
        out
    } else {
        format!("{}\n{out}", ctx.hoisted_defs.join("\n"))
    };
    LivenessSchedule {
        code: (!ctx.assigned.is_empty()).then_some(code_body),
        estimated_peak_locals: peak,
        rematerialized,
    }
}

pub(crate) fn build_canonical_keys(nodes: &[KernelLang]) -> Vec<String> {
    let mut keys = Vec::with_capacity(nodes.len());
    for node in nodes {
        keys.push(node_canonical_key(node, &keys));
    }
    keys
}

fn collect_cse_candidates(nodes: &[KernelLang], keys: &[String]) -> BTreeSet<String> {
    let mut uncond = BTreeMap::new();
    let mut total = BTreeMap::new();
    count_python_eval_uses(nodes, keys, nodes.len() - 1, true, &mut uncond, &mut total);
    total
        .into_iter()
        .filter(|(k, t)| *t >= 2 && uncond.get(k).copied().unwrap_or(0) >= 1)
        .map(|(k, _)| k)
        .collect()
}

fn count_named_locals(nodes: &[KernelLang]) -> usize {
    let mut locals = BTreeSet::new();
    for node in nodes {
        match node {
            KernelLang::Var(name) | KernelLang::Let(name, _) => {
                locals.insert(name.as_str());
            }
            KernelLang::Loop(_) => {
                locals.insert("_acc");
            }
            _ => {}
        }
    }
    locals.len()
}

fn measure_peak_locals(
    nodes: &[KernelLang],
    keys: &[String],
    cse_keys: &BTreeSet<String>,
) -> usize {
    let base_locals = count_named_locals(nodes);
    let mut total_uses: BTreeMap<String, usize> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    linearize_python_order(nodes, keys, nodes.len() - 1, &mut order);
    for k in &order {
        if cse_keys.contains(k) {
            *total_uses.entry(k.clone()).or_insert(0) += 1;
        }
    }
    let mut remaining = total_uses;
    let mut live: BTreeSet<String> = BTreeSet::new();
    let mut peak = base_locals;
    for k in order {
        if cse_keys.contains(&k) {
            live.insert(k.clone());
            peak = peak.max(base_locals + live.len());
            if let Some(rem) = remaining.get_mut(&k) {
                *rem = rem.saturating_sub(1);
                if *rem == 0 {
                    live.remove(&k);
                }
            }
        }
    }
    peak
}

fn linearize_python_order(
    nodes: &[KernelLang],
    keys: &[String],
    idx: usize,
    out: &mut Vec<String>,
) {
    match &nodes[idx] {
        KernelLang::ClearLsb(a)
        | KernelLang::IsolateLsb(a)
        | KernelLang::LsbIndexPlus1(a)
        | KernelLang::Tzcnt(a) => {
            linearize_python_order(nodes, keys, *a, out);
            linearize_python_order(nodes, keys, *a, out);
        }
        KernelLang::WordTzcnt(a) => {
            linearize_python_order(nodes, keys, *a, out);
            linearize_python_order(nodes, keys, *a, out);
            linearize_python_order(nodes, keys, *a, out);
        }
        other => {
            for &c in other.children() {
                linearize_python_order(nodes, keys, c, out);
            }
        }
    }
    out.push(keys[idx].clone());
}

fn is_cheap_remat_op(node: &KernelLang) -> bool {
    matches!(
        node,
        KernelLang::Add(_)
            | KernelLang::Sub(_)
            | KernelLang::And(_)
            | KernelLang::Or(_)
            | KernelLang::Xor(_)
            | KernelLang::Shl(_)
            | KernelLang::Shr(_)
            | KernelLang::Neg(_)
    )
}

fn is_compound_kernel_node(node: &KernelLang) -> bool {
    !matches!(
        node,
        KernelLang::Const(_) | KernelLang::Var(_) | KernelLang::Loop(_) | KernelLang::Let(_, _)
    )
}

/// Counts total and unconditional Python evaluations per canonical compound subexpression.
pub(crate) fn count_python_eval_uses(
    nodes: &[KernelLang],
    keys: &[String],
    idx: usize,
    unconditional: bool,
    unconditional_counts: &mut BTreeMap<String, usize>,
    total_counts: &mut BTreeMap<String, usize>,
) {
    let node = &nodes[idx];
    if is_compound_kernel_node(node) {
        let key = &keys[idx];
        *total_counts.entry(key.clone()).or_insert(0) += 1;
        if unconditional {
            *unconditional_counts.entry(key.clone()).or_insert(0) += 1;
        }
    }
    match node {
        KernelLang::Select([c, t, f]) | KernelLang::Gamma([c, t, f]) => {
            count_python_eval_uses(
                nodes,
                keys,
                *c,
                unconditional,
                unconditional_counts,
                total_counts,
            );
            count_python_eval_uses(nodes, keys, *t, false, unconditional_counts, total_counts);
            count_python_eval_uses(nodes, keys, *f, false, unconditional_counts, total_counts);
        }
        KernelLang::Loop([init, cond, body]) => {
            count_python_eval_uses(
                nodes,
                keys,
                *init,
                unconditional,
                unconditional_counts,
                total_counts,
            );
            count_python_eval_uses(
                nodes,
                keys,
                *cond,
                false,
                unconditional_counts,
                total_counts,
            );
            count_python_eval_uses(
                nodes,
                keys,
                *body,
                false,
                unconditional_counts,
                total_counts,
            );
        }
        KernelLang::ClearLsb(a)
        | KernelLang::IsolateLsb(a)
        | KernelLang::LsbIndexPlus1(a)
        | KernelLang::Tzcnt(a) => {
            count_python_eval_uses(
                nodes,
                keys,
                *a,
                unconditional,
                unconditional_counts,
                total_counts,
            );
            count_python_eval_uses(
                nodes,
                keys,
                *a,
                unconditional,
                unconditional_counts,
                total_counts,
            );
        }
        KernelLang::WordTzcnt(a) => {
            for _ in 0..3 {
                count_python_eval_uses(
                    nodes,
                    keys,
                    *a,
                    unconditional,
                    unconditional_counts,
                    total_counts,
                );
            }
        }
        _ => {
            for &child in node.children() {
                count_python_eval_uses(
                    nodes,
                    keys,
                    child,
                    unconditional,
                    unconditional_counts,
                    total_counts,
                );
            }
        }
    }
}

struct PyCseCtx<'a> {
    nodes: &'a [KernelLang],
    keys: &'a [String],
    cse_keys: &'a BTreeSet<String>,
    assigned: BTreeMap<String, String>,
    next_idx: usize,
    stmt_pos: &'a [bool],
    used_names: &'a BTreeSet<String>,
    hoisted_defs: Vec<String>,
    loop_counter: usize,
}

fn render_python_node_cse(ctx: &mut PyCseCtx<'_>, idx: usize, unconditional: bool) -> String {
    let key = ctx.keys[idx].clone();
    if let Some(var) = ctx.assigned.get(&key) {
        return var.clone();
    }
    let node = &ctx.nodes[idx];
    let s = match node {
        KernelLang::Const(c) => c.to_string(),
        KernelLang::Var(sym) => sym.clone(),
        KernelLang::And([a, b]) => format!(
            "({} & {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::Or([a, b]) => format!(
            "({} | {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::Xor([a, b]) => format!(
            "({} ^ {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::Not(a) => format!("(~{})", render_python_node_cse(ctx, *a, unconditional)),
        KernelLang::Neg(a) => format!("(-{})", render_python_node_cse(ctx, *a, unconditional)),
        KernelLang::Shl([a, b]) => format!(
            "({} << {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::Shr([a, b]) => format!(
            "({} >> {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::Popcnt(a) => format!(
            "{}.bit_count()",
            wrap_for_method(&render_python_node_cse(ctx, *a, unconditional))
        ),
        KernelLang::Tzcnt(a) => {
            let cond_x = wrap_for_method(&render_python_node_cse(ctx, *a, unconditional));
            let body_x = wrap_for_method(&render_python_node_cse(ctx, *a, unconditional));
            format!("(({body_x} & -{body_x}).bit_length() - 1 if {cond_x} else 64)")
        }
        KernelLang::WordPopcnt(a) => {
            format!(
                "(({} & 0xFFFFFFFFFFFFFFFF).bit_count())",
                render_python_node_cse(ctx, *a, unconditional)
            )
        }
        KernelLang::WordTzcnt(a) => {
            let cond_x = render_python_node_cse(ctx, *a, unconditional);
            let lhs_x = render_python_node_cse(ctx, *a, unconditional);
            let rhs_x = render_python_node_cse(ctx, *a, unconditional);
            format!(
                "(((({lhs_x} & 0xFFFFFFFFFFFFFFFF) & -({rhs_x} & 0xFFFFFFFFFFFFFFFF)).bit_length() - 1) if ({cond_x} & 0xFFFFFFFFFFFFFFFF) else 64)"
            )
        }
        KernelLang::BitLen(a) => format!(
            "{}.bit_length()",
            wrap_for_method(&render_python_node_cse(ctx, *a, unconditional))
        ),
        KernelLang::ClearLsb(a) => {
            let x = render_python_node_cse(ctx, *a, unconditional);
            let y = render_python_node_cse(ctx, *a, unconditional);
            format!("({x} & ({y} - 1))")
        }
        KernelLang::IsolateLsb(a) => {
            let x = render_python_node_cse(ctx, *a, unconditional);
            let y = render_python_node_cse(ctx, *a, unconditional);
            format!("({x} & (-{y}))")
        }
        KernelLang::LsbIndexPlus1(a) => {
            let x = render_python_node_cse(ctx, *a, unconditional);
            let y = render_python_node_cse(ctx, *a, unconditional);
            format!("(({x} & (-{y})).bit_length())")
        }
        KernelLang::Add([a, b]) => format!(
            "({} + {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::Sub([a, b]) => format!(
            "({} - {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::Mul([a, b]) => format!(
            "({} * {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::Div([a, b]) => {
            let av = render_python_node_cse(ctx, *a, unconditional);
            let bv = render_python_node_cse(ctx, *b, unconditional);
            format_python_trunc_div(ctx.nodes, *a, *b, &av, &bv, idx)
        }
        KernelLang::Rem([a, b]) => {
            let av = render_python_node_cse(ctx, *a, unconditional);
            let bv = render_python_node_cse(ctx, *b, unconditional);
            format_python_trunc_rem(ctx.nodes, *a, *b, &av, &bv, idx)
        }
        KernelLang::FloorDiv([a, b]) => {
            let av = render_python_node_cse(ctx, *a, unconditional);
            let bv = render_python_node_cse(ctx, *b, unconditional);
            format!("({av} // {bv})")
        }
        KernelLang::FloorMod([a, b]) => {
            let av = render_python_node_cse(ctx, *a, unconditional);
            let bv = render_python_node_cse(ctx, *b, unconditional);
            format!("({av} % {bv})")
        }
        KernelLang::Min([a, b]) => format!(
            "min({}, {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::Max([a, b]) => format!(
            "max({}, {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::AbsDiff([a, b]) => format!(
            "abs({} - {})",
            render_python_node_cse(ctx, *a, unconditional),
            render_python_node_cse(ctx, *b, unconditional)
        ),
        KernelLang::Select([c, t, f]) => {
            let cv = render_python_node_cse(ctx, *c, unconditional);
            let tv = render_python_node_cse(ctx, *t, false);
            let fv = render_python_node_cse(ctx, *f, false);
            format!("({tv} if {cv} else {fv})")
        }
        KernelLang::Gamma([p, t, f]) => {
            let pv = render_python_node_cse(ctx, *p, unconditional);
            let tv = render_python_node_cse(ctx, *t, false);
            let fv = render_python_node_cse(ctx, *f, false);
            format!("(({tv}) if ({pv}) else ({fv}))")
        }
        KernelLang::PackTriple([w, u, v]) => format!(
            "((({}) << 28) | (({}) << 14) | ({}))",
            render_python_node_cse(ctx, *w, unconditional),
            render_python_node_cse(ctx, *u, unconditional),
            render_python_node_cse(ctx, *v, unconditional)
        ),
        KernelLang::Let(name, [val, body]) => {
            let vv = render_python_node_cse(ctx, *val, unconditional);
            let bv = render_python_node_cse(ctx, *body, unconditional);
            if ctx.stmt_pos[idx] && (bv.contains('\n') || bv.starts_with("_acc = ")) {
                format!("{name} = {vv}\n{bv}")
            } else {
                format!("(({name} := {vv}), {bv})[1]")
            }
        }
        KernelLang::Loop([init, cond, body]) => {
            let iv = render_python_node_cse(ctx, *init, unconditional);
            let cv = render_python_node_cse(ctx, *cond, false);
            let bv = render_python_node_cse(ctx, *body, false);
            format_python_loop(
                PyLoopRender {
                    nodes: ctx.nodes,
                    cond_idx: *cond,
                    body_idx: *body,
                    init_code: &iv,
                    cond_code: &cv,
                    body_code: &bv,
                    is_stmt: ctx.stmt_pos[idx],
                    used_names: ctx.used_names,
                },
                &mut ctx.loop_counter,
                &mut ctx.hoisted_defs,
            )
        }
    };
    if unconditional && ctx.cse_keys.contains(&key) {
        let var = format!("_cse{}", ctx.next_idx);
        ctx.next_idx += 1;
        ctx.assigned.insert(key, var.clone());
        format!("({var} := {s})")
    } else {
        s
    }
}

/// Lowers `expr` to clean, idiomatic Rust code operating on signed `i64` values.
#[must_use]
pub fn render_rust(expr: &KernelExpr) -> String {
    let renamed = alpha_rename_lets(expr);
    let nodes = renamed.nodes();
    let mut r: Vec<String> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let s = match node {
            KernelLang::Const(c) => {
                if *c == i128::from(i64::MIN) {
                    "i64::MIN".to_owned()
                } else {
                    c.to_string()
                }
            }
            KernelLang::Var(sym) => sym.clone(),
            KernelLang::And([a, b]) => format!("({} & {})", r[*a], r[*b]),
            KernelLang::Or([a, b]) => format!("({} | {})", r[*a], r[*b]),
            KernelLang::Xor([a, b]) => format!("({} ^ {})", r[*a], r[*b]),
            KernelLang::Not(a) => format!("(!{})", r[*a]),
            KernelLang::Neg(a) => format!("({}.wrapping_neg())", wrap_i64_receiver(&r[*a])),
            KernelLang::Shl([a, b]) => format!("({} << {})", r[*a], r[*b]),
            KernelLang::Shr([a, b]) => format!("({} >> {})", r[*a], r[*b]),
            KernelLang::Popcnt(a) => {
                format!(
                    "({}.unsigned_abs().count_ones() as i64)",
                    wrap_i64_receiver(&r[*a])
                )
            }
            KernelLang::Tzcnt(a) => {
                format!(
                    "({}.unsigned_abs().trailing_zeros() as i64)",
                    wrap_i64_receiver(&r[*a])
                )
            }
            KernelLang::WordPopcnt(a) => {
                format!(
                    "(({} as u64).count_ones() as i64)",
                    wrap_i64_receiver(&r[*a])
                )
            }
            KernelLang::WordTzcnt(a) => {
                format!(
                    "(({} as u64).trailing_zeros() as i64)",
                    wrap_i64_receiver(&r[*a])
                )
            }
            KernelLang::BitLen(a) => {
                format!(
                    "((u64::BITS - {}.unsigned_abs().leading_zeros()) as i64)",
                    wrap_i64_receiver(&r[*a])
                )
            }
            KernelLang::ClearLsb(a) => {
                format!("{{ let _v: i64 = {}; (_v & _v.wrapping_sub(1)) }}", r[*a])
            }
            KernelLang::IsolateLsb(a) => {
                format!("{{ let _v: i64 = {}; (_v & _v.wrapping_neg()) }}", r[*a])
            }
            KernelLang::LsbIndexPlus1(a) => {
                let x = wrap_i64_receiver(&r[*a]);
                format!(
                    "(if {x} == 0 {{ 0_i64 }} else {{ ({x}.unsigned_abs().trailing_zeros() + 1) as i64 }})"
                )
            }
            KernelLang::Add([a, b]) => format!("({} + {})", r[*a], r[*b]),
            KernelLang::Sub([a, b]) => format!("({} - {})", r[*a], r[*b]),
            KernelLang::Mul([a, b]) => format!("({} * {})", r[*a], r[*b]),
            KernelLang::Div([a, b]) => format!("({} / {})", r[*a], r[*b]),
            KernelLang::Rem([a, b]) => format!("({} % {})", r[*a], r[*b]),
            KernelLang::FloorDiv([a, b]) => format!(
                "{{ let _fa: i64 = {}; let _fb: i64 = {}; let _fq = _fa / _fb; let _fr = _fa % _fb; if _fr != 0 && ((_fr < 0) != (_fb < 0)) {{ _fq - 1 }} else {{ _fq }} }}",
                r[*a], r[*b]
            ),
            KernelLang::FloorMod([a, b]) => format!(
                "{{ let _fa: i64 = {}; let _fb: i64 = {}; let _fr = _fa % _fb; if _fr != 0 && ((_fr < 0) != (_fb < 0)) {{ _fr + _fb }} else {{ _fr }} }}",
                r[*a], r[*b]
            ),
            KernelLang::Min([a, b]) => format!("{}.min({})", wrap_i64_receiver(&r[*a]), r[*b]),
            KernelLang::Max([a, b]) => format!("{}.max({})", wrap_i64_receiver(&r[*a]), r[*b]),
            KernelLang::AbsDiff([a, b]) => {
                format!("({}.abs_diff({}) as i64)", wrap_i64_receiver(&r[*a]), r[*b])
            }
            KernelLang::Select([c, t, f]) | KernelLang::Gamma([c, t, f]) => {
                format!("(if {} != 0 {{ {} }} else {{ {} }})", r[*c], r[*t], r[*f])
            }
            KernelLang::PackTriple([w, u, v]) => {
                format!("((({}) << 28) | (({}) << 14) | ({}))", r[*w], r[*u], r[*v])
            }
            KernelLang::Let(name, [val, body]) => {
                format!("{{ let {name} = {}; {} }}", r[*val], r[*body])
            }
            KernelLang::Loop([init, cond, body]) => {
                let uses_i = subtree_has_free_var(nodes, *cond, "_i")
                    || subtree_has_free_var(nodes, *body, "_i");
                if subtree_has_free_var(nodes, *cond, "_acc") {
                    if uses_i {
                        format!(
                            "{{ let mut _acc: i64 = {}; let mut _i: i64 = 0; while ({}) != 0 {{ _acc = {}; _i = _i.wrapping_add(1); }} _acc }}",
                            r[*init], r[*cond], r[*body]
                        )
                    } else {
                        format!(
                            "{{ let mut _acc: i64 = {}; while ({}) != 0 {{ _acc = {}; }} _acc }}",
                            r[*init], r[*cond], r[*body]
                        )
                    }
                } else if uses_i {
                    format!(
                        "{{ let mut _acc: i64 = {}; let _n: i64 = {}; for _i in 0_i64..(_n.max(0)) {{ _acc = {}; }} _acc }}",
                        r[*init], r[*cond], r[*body]
                    )
                } else {
                    format!(
                        "{{ let mut _acc: i64 = {}; let _n: i64 = {}; for _ in 0..(_n.max(0) as usize) {{ _acc = {}; }} _acc }}",
                        r[*init], r[*cond], r[*body]
                    )
                }
            }
        };
        r.push(s);
    }
    r.pop().unwrap_or_default()
}

fn wrap_for_method(s: &str) -> String {
    let is_atom = !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if is_atom || is_single_paren_group(s) {
        s.to_owned()
    } else {
        format!("({s})")
    }
}

fn wrap_i64_receiver(s: &str) -> String {
    if s == "i64::MIN" {
        "i64::MIN".to_owned()
    } else if s.parse::<i128>().is_ok() {
        format!("({s}_i64)")
    } else {
        wrap_for_method(s)
    }
}

fn is_single_paren_group(s: &str) -> bool {
    if !(s.starts_with('(') && s.ends_with(')')) {
        return false;
    }
    let mut depth = 0isize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 && idx + ch.len_utf8() < s.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}
