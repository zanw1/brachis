//! Target cost models, shared-subexpression DAG extraction, and Python/Rust code lowering.

use std::collections::{BTreeMap, BTreeSet};

use egg::{EGraph, Id, Language, RecExpr};
use serde::{Deserialize, Serialize};

use crate::eqsat::ir::{KernelAnalysis, KernelLang};

/// Target execution runtime used to price `KernelLang` expressions and lower code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostTarget {
    NativeWord64,
    #[default]
    CPythonBigInt,
}

impl CostTarget {
    /// Returns the canonical snake_case target identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeWord64 => "native_word64",
            Self::CPythonBigInt => "cpython_bigint",
        }
    }
}

/// Computes the exact shared-subexpression DAG cost of `expr` under `target`.
#[must_use]
pub fn dag_cost(expr: &RecExpr<KernelLang>, target: CostTarget) -> f64 {
    let nodes = expr.as_ref();
    let mut memo: BTreeMap<String, f64> = BTreeMap::new();
    let mut keys: Vec<String> = Vec::with_capacity(nodes.len());
    let mut total = 0.0_f64;

    for node in nodes {
        let key = node_canonical_key(node, &keys);
        if memo.contains_key(&key) {
            keys.push(key);
            continue;
        }
        let step_cost = local_pattern_cost(node, nodes, &keys, target);
        memo.insert(key.clone(), step_cost);
        total += step_cost;
        keys.push(key);
    }
    total
}

/// Computes the un-CSE'd syntactic tree cost of `expr` under `target` by adding duplicate
/// evaluation cost for compound subexpressions evaluated `>= 2` times unconditionally.
#[must_use]
pub fn tree_cost(expr: &RecExpr<KernelLang>, target: CostTarget) -> f64 {
    let nodes = expr.as_ref();
    if nodes.is_empty() {
        return 0.0;
    }
    let mut memo: BTreeMap<String, f64> = BTreeMap::new();
    let mut keys: Vec<String> = Vec::with_capacity(nodes.len());
    let mut dag_total = 0.0_f64;

    for node in nodes {
        let key = node_canonical_key(node, &keys);
        if memo.contains_key(&key) {
            keys.push(key);
            continue;
        }
        let step_cost = local_pattern_cost(node, nodes, &keys, target);
        memo.insert(key.clone(), step_cost);
        dag_total += step_cost;
        keys.push(key);
    }

    let mut uncond_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_counts: BTreeMap<String, usize> = BTreeMap::new();
    count_python_eval_uses(
        nodes,
        &keys,
        nodes.len() - 1,
        true,
        &mut uncond_counts,
        &mut total_counts,
    );

    let mut extra = 0.0_f64;
    for (key, total) in total_counts {
        if total >= 2 && uncond_counts.get(&key).copied().unwrap_or(0) >= 1 {
            extra += ((total - 1) as f64) * memo.get(&key).copied().unwrap_or(0.0);
        }
    }
    dag_total + extra
}

/// Extracts the lowest-cost expression from `root` in `egraph` using pattern-aware costs.
#[must_use]
pub fn extract_best_dag(
    egraph: &EGraph<KernelLang, KernelAnalysis>,
    root: Id,
    target: CostTarget,
) -> (RecExpr<KernelLang>, f64) {
    let root = egraph.find(root);
    let mut best_cost: BTreeMap<Id, f64> = BTreeMap::new();
    let mut best_node: BTreeMap<Id, KernelLang> = BTreeMap::new();

    // Iterative Bellman-Ford-style fixed point so pattern-aware costs converge deterministically.
    for _ in 0..(egraph.number_of_classes() + 4).min(64) {
        let mut changed = false;
        for class in egraph.classes() {
            let cid = egraph.find(class.id);
            let mut cur_best = best_cost.get(&cid).copied().unwrap_or(f64::INFINITY);
            let mut cur_node = best_node.get(&cid).cloned();
            for node in &class.nodes {
                let Some(cost) = eclass_node_total_cost(egraph, node, &best_cost, target) else {
                    continue;
                };
                let prefer = cost < cur_best - 1e-9
                    || ((cost - cur_best).abs() <= 1e-9
                        && cur_node.as_ref().is_some_and(|prev| {
                            node_tie_rank(egraph, node) < node_tie_rank(egraph, prev)
                        }));
                if prefer {
                    cur_best = cost;
                    cur_node = Some(node.clone());
                    changed = true;
                }
            }
            if let Some(n) = cur_node {
                best_cost.insert(cid, cur_best);
                best_node.insert(cid, n);
            }
        }
        if !changed {
            break;
        }
    }

    let mut expr = RecExpr::default();
    let mut built: BTreeMap<Id, Id> = BTreeMap::new();
    let mut visiting: BTreeSet<Id> = BTreeSet::new();
    build_expr(
        egraph,
        root,
        &best_node,
        &mut built,
        &mut visiting,
        &mut expr,
    );
    let final_cost = dag_cost(&expr, target);
    (expr, final_cost)
}

fn build_expr(
    egraph: &EGraph<KernelLang, KernelAnalysis>,
    id: Id,
    best_node: &BTreeMap<Id, KernelLang>,
    built: &mut BTreeMap<Id, Id>,
    visiting: &mut BTreeSet<Id>,
    out: &mut RecExpr<KernelLang>,
) -> Id {
    let cid = egraph.find(id);
    if let Some(&done) = built.get(&cid) {
        return done;
    }
    if !visiting.insert(cid) {
        // Guard against hypothetical cycles by picking any leaf in the e-class.
        let fallback = egraph[cid]
            .nodes
            .iter()
            .find(|n| n.is_leaf())
            .cloned()
            .unwrap_or(KernelLang::Const(0));
        let added = out.add(fallback);
        built.insert(cid, added);
        return added;
    }
    let chosen = best_node
        .get(&cid)
        .cloned()
        .or_else(|| egraph[cid].nodes.first().cloned())
        .unwrap_or(KernelLang::Const(0));
    let mapped =
        chosen.map_children(|child| build_expr(egraph, child, best_node, built, visiting, out));
    visiting.remove(&cid);
    let added = out.add(mapped);
    built.insert(cid, added);
    added
}

fn eclass_node_total_cost(
    egraph: &EGraph<KernelLang, KernelAnalysis>,
    node: &KernelLang,
    best_cost: &BTreeMap<Id, f64>,
    target: CostTarget,
) -> Option<f64> {
    let mut child_sum = 0.0_f64;
    for child in node.children() {
        child_sum += best_cost.get(&egraph.find(*child)).copied()?;
    }

    if target == CostTarget::CPythonBigInt {
        // Detect fused CPython BigInt idioms directly in the e-graph so extraction picks them
        // even though naive bottom-up costs hide multi-node penalties.
        if let KernelLang::And([a, b]) = node {
            let ca = egraph.find(*a);
            let cb = egraph.find(*b);
            if class_is_not(egraph, ca) || class_is_not(egraph, cb) {
                return Some(22.0 + child_sum_without_not(egraph, ca, cb, best_cost));
            }
            if class_is_negation_of(egraph, cb, ca) || class_is_negation_of(egraph, ca, cb) {
                let x = if class_is_negation_of(egraph, cb, ca) {
                    ca
                } else {
                    cb
                };
                return Some(12.0 + best_cost.get(&x).copied().unwrap_or(0.0));
            }
        }
        if let KernelLang::Xor([a, b]) = node {
            let ca = egraph.find(*a);
            let cb = egraph.find(*b);
            if let Some(base) = class_or_partner_cost(egraph, ca, cb, best_cost)
                .or_else(|| class_or_partner_cost(egraph, cb, ca, best_cost))
            {
                return Some(3.2 + base);
            }
            if let Some(base) = class_and_partner_cost(egraph, ca, cb, best_cost)
                .or_else(|| class_and_partner_cost(egraph, cb, ca, best_cost))
            {
                return Some(3.6 + base);
            }
        }
        if let KernelLang::Sub([a, b]) = node {
            let ca = egraph.find(*a);
            let cb = egraph.find(*b);
            if let Some(base) = class_or_partner_cost(egraph, ca, cb, best_cost) {
                return Some(3.6 + base);
            }
        }
        if let KernelLang::BitLen(inner) = node {
            let ci = egraph.find(*inner);
            if let Some(x_cost) = class_xor_sub_one_cost(egraph, ci, best_cost) {
                return Some(3.0 + x_cost);
            }
        }
    }

    Some(base_op_cost(node, target) + child_sum)
}

fn child_sum_without_not(
    egraph: &EGraph<KernelLang, KernelAnalysis>,
    ca: Id,
    cb: Id,
    best_cost: &BTreeMap<Id, f64>,
) -> f64 {
    let strip = |cid: Id| -> f64 {
        for n in &egraph[cid].nodes {
            if let KernelLang::Not(inner) = n
                && let Some(&c) = best_cost.get(&egraph.find(*inner))
            {
                return c;
            }
        }
        best_cost.get(&cid).copied().unwrap_or(0.0)
    };
    strip(ca) + strip(cb)
}

fn class_is_not(egraph: &EGraph<KernelLang, KernelAnalysis>, cid: Id) -> bool {
    egraph[cid]
        .nodes
        .iter()
        .any(|n| matches!(n, KernelLang::Not(_)))
}

fn class_is_negation_of(
    egraph: &EGraph<KernelLang, KernelAnalysis>,
    neg_cid: Id,
    x_cid: Id,
) -> bool {
    egraph[neg_cid].nodes.iter().any(|n| match n {
        KernelLang::Neg(y) => egraph.find(*y) == x_cid,
        KernelLang::Sub([z, y]) => {
            egraph.find(*y) == x_cid
                && egraph[egraph.find(*z)]
                    .nodes
                    .iter()
                    .any(|zn| matches!(zn, KernelLang::Const(0)))
        }
        _ => false,
    })
}

fn class_or_partner_cost(
    egraph: &EGraph<KernelLang, KernelAnalysis>,
    or_cid: Id,
    partner_cid: Id,
    best_cost: &BTreeMap<Id, f64>,
) -> Option<f64> {
    for n in &egraph[or_cid].nodes {
        if let KernelLang::Or([x, y]) = n {
            let cx = egraph.find(*x);
            let cy = egraph.find(*y);
            if cx == partner_cid || cy == partner_cid {
                let other = if cx == partner_cid { cy } else { cx };
                return Some(
                    best_cost.get(&other).copied()? + best_cost.get(&partner_cid).copied()?,
                );
            }
        }
    }
    None
}

fn class_and_partner_cost(
    egraph: &EGraph<KernelLang, KernelAnalysis>,
    and_cid: Id,
    partner_cid: Id,
    best_cost: &BTreeMap<Id, f64>,
) -> Option<f64> {
    for n in &egraph[and_cid].nodes {
        if let KernelLang::And([x, y]) = n {
            let cx = egraph.find(*x);
            let cy = egraph.find(*y);
            if cx == partner_cid || cy == partner_cid {
                let other = if cx == partner_cid { cy } else { cx };
                return Some(
                    best_cost.get(&other).copied()? + best_cost.get(&partner_cid).copied()?,
                );
            }
        }
    }
    None
}

fn class_xor_sub_one_cost(
    egraph: &EGraph<KernelLang, KernelAnalysis>,
    xor_cid: Id,
    best_cost: &BTreeMap<Id, f64>,
) -> Option<f64> {
    for n in &egraph[xor_cid].nodes {
        if let KernelLang::Xor([a, b]) = n {
            let ca = egraph.find(*a);
            let cb = egraph.find(*b);
            if class_is_sub_one_of(egraph, cb, ca) {
                return best_cost.get(&ca).copied();
            }
            if class_is_sub_one_of(egraph, ca, cb) {
                return best_cost.get(&cb).copied();
            }
        }
    }
    None
}

fn class_is_sub_one_of(
    egraph: &EGraph<KernelLang, KernelAnalysis>,
    sub_cid: Id,
    x_cid: Id,
) -> bool {
    egraph[sub_cid].nodes.iter().any(|n| {
        if let KernelLang::Sub([x, one]) = n {
            egraph.find(*x) == x_cid
                && egraph[egraph.find(*one)]
                    .nodes
                    .iter()
                    .any(|cn| matches!(cn, KernelLang::Const(1)))
        } else {
            false
        }
    })
}

fn local_pattern_cost(
    node: &KernelLang,
    nodes: &[KernelLang],
    keys: &[String],
    target: CostTarget,
) -> f64 {
    if target == CostTarget::CPythonBigInt {
        match node {
            KernelLang::And([a, b]) => {
                let na = &nodes[usize::from(*a)];
                let nb = &nodes[usize::from(*b)];
                if matches!(na, KernelLang::Not(_)) || matches!(nb, KernelLang::Not(_)) {
                    // Replace child `Not` penalty so total `(and a (not b))` charges 22.0.
                    return 22.0 - 14.0;
                }
                if is_expr_negation_of(nb, *a, nodes, keys)
                    || is_expr_negation_of(na, *b, nodes, keys)
                {
                    return 12.0 - 1.2;
                }
            }
            KernelLang::Xor([a, b]) => {
                if expr_is_and_partner(*a, *b, nodes, keys)
                    || expr_is_and_partner(*b, *a, nodes, keys)
                {
                    return 2.0; // 1.6 (and) + 2.0 = 3.6
                }
            }
            KernelLang::Sub([a, b]) if expr_is_or_partner(*a, *b, nodes, keys) => {
                return 2.0; // 1.6 (or) + 2.0 = 3.6
            }
            _ => {}
        }
    }
    base_op_cost(node, target)
}

fn is_expr_negation_of(node: &KernelLang, x: Id, nodes: &[KernelLang], keys: &[String]) -> bool {
    matches!(
        node,
        KernelLang::Neg(y) if keys[usize::from(*y)] == keys[usize::from(x)]
    ) || matches!(
        node,
        KernelLang::Sub([z, y])
            if matches!(nodes[usize::from(*z)], KernelLang::Const(0))
                && keys[usize::from(*y)] == keys[usize::from(x)]
    )
}

fn expr_is_or_partner(or_id: Id, partner: Id, nodes: &[KernelLang], keys: &[String]) -> bool {
    matches!(
        &nodes[usize::from(or_id)],
        KernelLang::Or([x, y])
            if keys[usize::from(*x)] == keys[usize::from(partner)]
                || keys[usize::from(*y)] == keys[usize::from(partner)]
    )
}

fn expr_is_and_partner(and_id: Id, partner: Id, nodes: &[KernelLang], keys: &[String]) -> bool {
    matches!(
        &nodes[usize::from(and_id)],
        KernelLang::And([x, y])
            if keys[usize::from(*x)] == keys[usize::from(partner)]
                || keys[usize::from(*y)] == keys[usize::from(partner)]
    )
}

fn base_op_cost(op: &KernelLang, target: CostTarget) -> f64 {
    match target {
        CostTarget::CPythonBigInt => match op {
            KernelLang::Const(_) | KernelLang::Var(_) => 0.0,
            KernelLang::And(_) | KernelLang::Or(_) | KernelLang::Xor(_) => 1.6,
            KernelLang::Not(_) => 14.0,
            KernelLang::Neg(_) => 1.2,
            KernelLang::Shl(_) | KernelLang::Shr(_) => 2.0,
            KernelLang::Add(_) | KernelLang::Sub(_) => 1.2,
            KernelLang::BitLen(_) => 0.2,
            KernelLang::ClearLsb(_) => 2.8,
            KernelLang::IsolateLsb(_) => 12.0,
            KernelLang::Popcnt(_) => 2.2,
            KernelLang::Tzcnt(_) => 5.0,
            KernelLang::LsbIndexPlus1(_) => 4.0,
            KernelLang::Mul(_) => 40.0,
            KernelLang::Div(_) | KernelLang::Rem(_) => 45.0,
            KernelLang::Min(_) | KernelLang::Max(_) => 3.5,
            KernelLang::AbsDiff(_) => 4.5,
            KernelLang::Select(_) => 3.0,
        },
        CostTarget::NativeWord64 => match op {
            KernelLang::Const(_) | KernelLang::Var(_) => 0.0,
            KernelLang::And(_)
            | KernelLang::Or(_)
            | KernelLang::Xor(_)
            | KernelLang::Not(_)
            | KernelLang::Neg(_)
            | KernelLang::Shl(_)
            | KernelLang::Shr(_)
            | KernelLang::Add(_)
            | KernelLang::Sub(_) => 1.0,
            KernelLang::Popcnt(_)
            | KernelLang::Tzcnt(_)
            | KernelLang::ClearLsb(_)
            | KernelLang::IsolateLsb(_)
            | KernelLang::Min(_)
            | KernelLang::Max(_)
            | KernelLang::Select(_) => 1.5,
            KernelLang::BitLen(_) | KernelLang::AbsDiff(_) => 2.0,
            KernelLang::LsbIndexPlus1(_) => 2.5,
            KernelLang::Mul(_) => 3.0,
            KernelLang::Div(_) | KernelLang::Rem(_) => 20.0,
        },
    }
}

fn node_canonical_key(node: &KernelLang, keys: &[String]) -> String {
    let head = node.to_string();
    let children = node.children();
    if children.is_empty() {
        head
    } else {
        let args = children
            .iter()
            .map(|c| keys[usize::from(*c)].as_str())
            .collect::<Vec<_>>()
            .join(" ");
        format!("({head} {args})")
    }
}

fn node_tie_rank(egraph: &EGraph<KernelLang, KernelAnalysis>, node: &KernelLang) -> (u8, String) {
    // Prefer canonical operand order `(xor (or a b) b)` and `(bit_len (xor x (sub x 1)))` on ties.
    let order_pref = match node {
        KernelLang::Xor([a, b]) => {
            let ca = egraph.find(*a);
            let cb = egraph.find(*b);
            let a_has_or = egraph[ca]
                .nodes
                .iter()
                .any(|n| matches!(n, KernelLang::Or(_)));
            let b_has_or = egraph[cb]
                .nodes
                .iter()
                .any(|n| matches!(n, KernelLang::Or(_)));
            let a_has_sub = egraph[ca]
                .nodes
                .iter()
                .any(|n| matches!(n, KernelLang::Sub(_)));
            let b_has_sub = egraph[cb]
                .nodes
                .iter()
                .any(|n| matches!(n, KernelLang::Sub(_)));
            if a_has_or && !b_has_or {
                0
            } else if !a_has_or && b_has_or {
                2
            } else if !a_has_sub && b_has_sub {
                // Keep `(xor x (sub x 1))` with `x` on the left.
                0
            } else if a_has_sub && !b_has_sub {
                2
            } else {
                1
            }
        }
        _ => 1,
    };
    (order_pref, node.to_string())
}

/// Renders `expr` as a canonical S-expression string.
#[must_use]
pub fn render_sexpr(expr: &RecExpr<KernelLang>) -> String {
    expr.to_string()
}

/// Lowers `expr` to clean, dependency-free Python 3.13 code.
#[must_use]
pub fn render_python(expr: &RecExpr<KernelLang>) -> String {
    let nodes = expr.as_ref();
    let mut rendered: Vec<String> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let s = match node {
            KernelLang::Const(c) => c.to_string(),
            KernelLang::Var(sym) => sym.to_string(),
            KernelLang::And([a, b]) => format!(
                "({} & {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Or([a, b]) => format!(
                "({} | {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Xor([a, b]) => format!(
                "({} ^ {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Not(a) => format!("(~{})", rendered[usize::from(*a)]),
            KernelLang::Neg(a) => format!("(-{})", rendered[usize::from(*a)]),
            KernelLang::Shl([a, b]) => format!(
                "({} << {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Shr([a, b]) => format!(
                "({} >> {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Popcnt(a) => {
                format!(
                    "{}.bit_count()",
                    wrap_for_method(&rendered[usize::from(*a)])
                )
            }
            KernelLang::Tzcnt(a) => {
                let x = wrap_for_method(&rendered[usize::from(*a)]);
                format!("(({x} & -{x}).bit_length() - 1 if {x} else 64)")
            }
            KernelLang::BitLen(a) => {
                format!(
                    "{}.bit_length()",
                    wrap_for_method(&rendered[usize::from(*a)])
                )
            }
            KernelLang::ClearLsb(a) => {
                let x = &rendered[usize::from(*a)];
                format!("({x} & ({x} - 1))")
            }
            KernelLang::IsolateLsb(a) => {
                let x = &rendered[usize::from(*a)];
                format!("({x} & (-{x}))")
            }
            KernelLang::LsbIndexPlus1(a) => {
                let x = &rendered[usize::from(*a)];
                format!("(({x} & (-{x})).bit_length())")
            }
            KernelLang::Add([a, b]) => format!(
                "({} + {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Sub([a, b]) => format!(
                "({} - {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Mul([a, b]) => format!(
                "({} * {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Div([a, b]) => format!(
                "({} // {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Rem([a, b]) => format!(
                "({} % {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Min([a, b]) => format!(
                "min({}, {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Max([a, b]) => format!(
                "max({}, {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::AbsDiff([a, b]) => format!(
                "abs({} - {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Select([c, t, f]) => format!(
                "({} if {} else {})",
                rendered[usize::from(*t)],
                rendered[usize::from(*c)],
                rendered[usize::from(*f)]
            ),
        };
        rendered.push(s);
    }
    rendered.pop().unwrap_or_default()
}

/// Lowers `expr` to Python 3.8+ walrus-CSE code when any compound subexpression repeats `>= 2`
/// times unconditionally; returns `None` when no shared compound subexpression exists.
#[must_use]
pub fn render_python_cse(expr: &RecExpr<KernelLang>) -> Option<String> {
    let nodes = expr.as_ref();
    if nodes.is_empty() {
        return None;
    }
    // Compute canonical key per node so structurally identical subexpressions are counted together.
    let mut keys: Vec<String> = Vec::with_capacity(nodes.len());
    for node in nodes {
        keys.push(node_canonical_key(node, &keys));
    }

    // Count unconditional evaluations of each compound canonical key from the root.
    let mut unconditional_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_counts: BTreeMap<String, usize> = BTreeMap::new();
    let root = nodes.len() - 1;
    count_python_eval_uses(
        nodes,
        &keys,
        root,
        true,
        &mut unconditional_counts,
        &mut total_counts,
    );

    let cse_keys: BTreeSet<String> = total_counts
        .into_iter()
        .filter(|(k, total)| *total >= 2 && unconditional_counts.get(k).copied().unwrap_or(0) >= 1)
        .map(|(k, _)| k)
        .collect();
    if cse_keys.is_empty() {
        return None;
    }

    let mut assigned: BTreeMap<String, String> = BTreeMap::new();
    let mut next_idx = 0usize;
    let out = render_python_node_cse(
        nodes,
        &keys,
        root,
        true,
        &cse_keys,
        &mut assigned,
        &mut next_idx,
    );
    (!assigned.is_empty()).then_some(out)
}

fn is_compound_kernel_node(node: &KernelLang) -> bool {
    !matches!(node, KernelLang::Const(_) | KernelLang::Var(_))
}

fn count_python_eval_uses(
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
        KernelLang::Select([c, t, f]) => {
            count_python_eval_uses(
                nodes,
                keys,
                usize::from(*c),
                unconditional,
                unconditional_counts,
                total_counts,
            );
            count_python_eval_uses(
                nodes,
                keys,
                usize::from(*t),
                false,
                unconditional_counts,
                total_counts,
            );
            count_python_eval_uses(
                nodes,
                keys,
                usize::from(*f),
                false,
                unconditional_counts,
                total_counts,
            );
        }
        KernelLang::ClearLsb(a)
        | KernelLang::IsolateLsb(a)
        | KernelLang::LsbIndexPlus1(a)
        | KernelLang::Tzcnt(a) => {
            // These Python templates evaluate child `a` multiple times inline.
            let ai = usize::from(*a);
            count_python_eval_uses(
                nodes,
                keys,
                ai,
                unconditional,
                unconditional_counts,
                total_counts,
            );
            count_python_eval_uses(
                nodes,
                keys,
                ai,
                unconditional,
                unconditional_counts,
                total_counts,
            );
        }
        _ => {
            for child in node.children() {
                count_python_eval_uses(
                    nodes,
                    keys,
                    usize::from(*child),
                    unconditional,
                    unconditional_counts,
                    total_counts,
                );
            }
        }
    }
}

fn render_python_node_cse(
    nodes: &[KernelLang],
    keys: &[String],
    idx: usize,
    unconditional: bool,
    cse_keys: &BTreeSet<String>,
    assigned: &mut BTreeMap<String, String>,
    next_idx: &mut usize,
) -> String {
    let key = &keys[idx];
    if let Some(var) = assigned.get(key) {
        return var.clone();
    }
    let node = &nodes[idx];
    let mut rec = |child: Id, child_uncond: bool| -> String {
        render_python_node_cse(
            nodes,
            keys,
            usize::from(child),
            child_uncond,
            cse_keys,
            assigned,
            next_idx,
        )
    };
    let expr_str = match node {
        KernelLang::Const(c) => c.to_string(),
        KernelLang::Var(sym) => sym.to_string(),
        KernelLang::And([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("({lhs} & {rhs})")
        }
        KernelLang::Or([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("({lhs} | {rhs})")
        }
        KernelLang::Xor([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("({lhs} ^ {rhs})")
        }
        KernelLang::Not(a) => format!("(~{})", rec(*a, unconditional)),
        KernelLang::Neg(a) => format!("(-{})", rec(*a, unconditional)),
        KernelLang::Shl([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("({lhs} << {rhs})")
        }
        KernelLang::Shr([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("({lhs} >> {rhs})")
        }
        KernelLang::Popcnt(a) => {
            format!("{}.bit_count()", wrap_for_method(&rec(*a, unconditional)))
        }
        KernelLang::Tzcnt(a) => {
            // Python evaluates the ternary condition before the true-branch body.
            let cond_x = wrap_for_method(&rec(*a, unconditional));
            let body_x = wrap_for_method(&rec(*a, unconditional));
            format!("(({body_x} & -{body_x}).bit_length() - 1 if {cond_x} else 64)")
        }
        KernelLang::BitLen(a) => {
            format!("{}.bit_length()", wrap_for_method(&rec(*a, unconditional)))
        }
        KernelLang::ClearLsb(a) => {
            let x1 = rec(*a, unconditional);
            let x2 = rec(*a, unconditional);
            format!("({x1} & ({x2} - 1))")
        }
        KernelLang::IsolateLsb(a) => {
            let x1 = rec(*a, unconditional);
            let x2 = rec(*a, unconditional);
            format!("({x1} & (-{x2}))")
        }
        KernelLang::LsbIndexPlus1(a) => {
            let x1 = rec(*a, unconditional);
            let x2 = rec(*a, unconditional);
            format!("(({x1} & (-{x2})).bit_length())")
        }
        KernelLang::Add([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("({lhs} + {rhs})")
        }
        KernelLang::Sub([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("({lhs} - {rhs})")
        }
        KernelLang::Mul([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("({lhs} * {rhs})")
        }
        KernelLang::Div([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("({lhs} // {rhs})")
        }
        KernelLang::Rem([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("({lhs} % {rhs})")
        }
        KernelLang::Min([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("min({lhs}, {rhs})")
        }
        KernelLang::Max([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("max({lhs}, {rhs})")
        }
        KernelLang::AbsDiff([a, b]) => {
            let lhs = rec(*a, unconditional);
            let rhs = rec(*b, unconditional);
            format!("abs({lhs} - {rhs})")
        }
        KernelLang::Select([c, t, f]) => {
            // Evaluate condition first (Python evaluates `c` before `t` or `f`).
            let cond = rec(*c, unconditional);
            let then_v = rec(*t, false);
            let else_v = rec(*f, false);
            format!("({then_v} if {cond} else {else_v})")
        }
    };
    if unconditional && cse_keys.contains(key) {
        let var = format!("_cse{}", *next_idx);
        *next_idx += 1;
        assigned.insert(key.clone(), var.clone());
        format!("({var} := {expr_str})")
    } else {
        expr_str
    }
}

/// Lowers `expr` to clean, idiomatic Rust code operating on `u64`/`i64` values.
#[must_use]
pub fn render_rust(expr: &RecExpr<KernelLang>) -> String {
    let nodes = expr.as_ref();
    let mut rendered: Vec<String> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let s = match node {
            KernelLang::Const(c) => c.to_string(),
            KernelLang::Var(sym) => sym.to_string(),
            KernelLang::And([a, b]) => format!(
                "({} & {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Or([a, b]) => format!(
                "({} | {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Xor([a, b]) => format!(
                "({} ^ {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Not(a) => format!("(!{})", rendered[usize::from(*a)]),
            KernelLang::Neg(a) => format!(
                "({}.wrapping_neg())",
                wrap_for_method(&rendered[usize::from(*a)])
            ),
            KernelLang::Shl([a, b]) => format!(
                "({} << {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Shr([a, b]) => format!(
                "({} >> {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Popcnt(a) => {
                format!(
                    "{}.count_ones()",
                    wrap_for_method(&rendered[usize::from(*a)])
                )
            }
            KernelLang::Tzcnt(a) => {
                format!(
                    "{}.trailing_zeros()",
                    wrap_for_method(&rendered[usize::from(*a)])
                )
            }
            KernelLang::BitLen(a) => {
                let x = wrap_for_method(&rendered[usize::from(*a)]);
                format!("(u64::BITS - {x}.leading_zeros())")
            }
            KernelLang::ClearLsb(a) => {
                let x = &rendered[usize::from(*a)];
                format!("({x} & {x}.wrapping_sub(1))")
            }
            KernelLang::IsolateLsb(a) => {
                let x = &rendered[usize::from(*a)];
                format!("({x} & {x}.wrapping_neg())")
            }
            KernelLang::LsbIndexPlus1(a) => {
                let x = &rendered[usize::from(*a)];
                format!("(if {x} == 0 {{ 0 }} else {{ {x}.trailing_zeros() + 1 }})")
            }
            KernelLang::Add([a, b]) => format!(
                "({} + {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Sub([a, b]) => format!(
                "({} - {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Mul([a, b]) => format!(
                "({} * {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Div([a, b]) => format!(
                "({} / {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Rem([a, b]) => format!(
                "({} % {})",
                rendered[usize::from(*a)],
                rendered[usize::from(*b)]
            ),
            KernelLang::Min([a, b]) => format!(
                "{}.min({})",
                wrap_for_method(&rendered[usize::from(*a)]),
                rendered[usize::from(*b)]
            ),
            KernelLang::Max([a, b]) => format!(
                "{}.max({})",
                wrap_for_method(&rendered[usize::from(*a)]),
                rendered[usize::from(*b)]
            ),
            KernelLang::AbsDiff([a, b]) => format!(
                "{}.abs_diff({})",
                wrap_for_method(&rendered[usize::from(*a)]),
                rendered[usize::from(*b)]
            ),
            KernelLang::Select([c, t, f]) => format!(
                "(if {} != 0 {{ {} }} else {{ {} }})",
                rendered[usize::from(*c)],
                rendered[usize::from(*t)],
                rendered[usize::from(*f)]
            ),
        };
        rendered.push(s);
    }
    rendered.pop().unwrap_or_default()
}

fn wrap_for_method(s: &str) -> String {
    let is_atom = !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if is_atom || is_single_paren_group(s) {
        s.to_owned()
    } else {
        format!("({s})")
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
