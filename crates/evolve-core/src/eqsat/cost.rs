//! Target cost models (`egglog::extract::CostModel<u64>`), deterministic Bellman-Ford DAG
//! extraction, and re-exports of code lowering / 16-slot CSE scheduling.

use std::collections::{BTreeMap, BTreeSet};

use egglog::extract::CostModel;
use egglog::prelude::EGraph;
use egglog::{ArcSort, Enode, Function, Value};
use serde::{Deserialize, Serialize};

use crate::eqsat::codegen::count_python_eval_uses;
pub use crate::eqsat::codegen::{
    CPYTHON_FAST_LOCAL_SLOTS, LivenessSchedule, estimate_peak_locals, render_python,
    render_python_cse, render_python_cse_with_quota, render_rust, render_sexpr,
};
use crate::eqsat::ir::{KernelExpr, KernelLang};
use crate::eqsat::rules::{EXPR_CTORS, value_to_string};

/// Fixed-point multiplier mapping fractional costs (`1.6`) into exact integer millicost (`1_600`).
pub const MILLICOST_SCALE: f64 = 1_000.0;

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

/// Exact integer millicost `egglog::extract::CostModel<u64>` avoiding float NaNs and ordering drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelCostModel {
    target: CostTarget,
}

impl KernelCostModel {
    /// Creates a target-specific `egglog` cost model priced in integer millicost units.
    #[must_use]
    pub const fn new(target: CostTarget) -> Self {
        Self { target }
    }
}

impl CostModel<u64> for KernelCostModel {
    fn fold(&self, head: &str, children_cost: &[u64], head_cost: u64) -> u64 {
        if head == "Loop" && children_cost.len() == 3 {
            // Weight loop body by conservative trip factor so LICM hoisting strictly wins.
            return head_cost
                .saturating_add(children_cost[0])
                .saturating_add(children_cost[1])
                .saturating_add(children_cost[2].saturating_mul(4));
        }
        children_cost
            .iter()
            .fold(head_cost, |acc, &c| acc.saturating_add(c))
    }

    fn enode_cost(&self, _egraph: &EGraph, func: &Function, _enode: &Enode<'_>) -> u64 {
        ctor_base_millicost(func.name(), self.target)
    }

    fn base_value_cost(&self, _egraph: &EGraph, _sort: &ArcSort, _value: Value) -> u64 {
        0
    }
}

/// Computes the exact shared-subexpression DAG cost of `expr` under `target`.
#[must_use]
pub fn dag_cost(expr: &KernelExpr, target: CostTarget) -> f64 {
    let nodes = expr.nodes();
    let mut memo: BTreeMap<String, u64> = BTreeMap::new();
    let mut keys: Vec<String> = Vec::with_capacity(nodes.len());
    let mut total = 0_u64;
    for node in nodes {
        let key = node_canonical_key(node, &keys);
        if memo.contains_key(&key) {
            keys.push(key);
            continue;
        }
        let step = local_pattern_millicost(node, nodes, &keys, target);
        memo.insert(key.clone(), step);
        total = total.saturating_add(step);
        keys.push(key);
    }
    let loop_extra = loop_body_extra_millicost(nodes, &keys, &memo);
    (total.saturating_add(loop_extra) as f64) / MILLICOST_SCALE
}

/// Computes the un-CSE'd syntactic tree cost of `expr` under `target`.
#[must_use]
pub fn tree_cost(expr: &KernelExpr, target: CostTarget) -> f64 {
    let nodes = expr.nodes();
    if nodes.is_empty() {
        return 0.0;
    }
    let mut memo: BTreeMap<String, u64> = BTreeMap::new();
    let mut keys: Vec<String> = Vec::with_capacity(nodes.len());
    let mut dag_total = 0_u64;
    for node in nodes {
        let key = node_canonical_key(node, &keys);
        if memo.contains_key(&key) {
            keys.push(key);
            continue;
        }
        let step = local_pattern_millicost(node, nodes, &keys, target);
        memo.insert(key.clone(), step);
        dag_total = dag_total.saturating_add(step);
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
    let mut extra = 0_u64;
    for (key, total) in total_counts {
        if total >= 2 && uncond_counts.get(&key).copied().unwrap_or(0) >= 1 {
            extra = extra.saturating_add(
                ((total - 1) as u64).saturating_mul(memo.get(&key).copied().unwrap_or(0)),
            );
        }
    }
    let loop_extra = loop_body_extra_millicost(nodes, &keys, &memo);
    (dag_total.saturating_add(extra).saturating_add(loop_extra) as f64) / MILLICOST_SCALE
}

fn loop_body_extra_millicost(
    nodes: &[KernelLang],
    keys: &[String],
    memo: &BTreeMap<String, u64>,
) -> u64 {
    let mut extra = 0_u64;
    for node in nodes {
        if let KernelLang::Loop([_, _, body]) = node {
            let mut seen = BTreeSet::new();
            let mut stack = vec![*body];
            while let Some(idx) = stack.pop() {
                if !seen.insert(keys[idx].clone()) {
                    continue;
                }
                extra = extra
                    .saturating_add(memo.get(&keys[idx]).copied().unwrap_or(0).saturating_mul(3));
                for &c in nodes[idx].children() {
                    stack.push(c);
                }
            }
        }
    }
    extra
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct RawEnode {
    eclass: Value,
    ctor: &'static str,
    children: Vec<Value>,
}

/// Deterministically extracts the minimum-cost DAG from `root` in an `egglog` e-graph using
/// integer millicosts and canonical lexicographic tie-breaking.
#[must_use]
pub fn extract_best_dag(egraph: &EGraph, root: Value, target: CostTarget) -> (KernelExpr, f64) {
    let mut all_enodes: Vec<RawEnode> = Vec::new();
    for &ctor in EXPR_CTORS {
        if egraph.get_function(ctor).is_none() {
            continue;
        }
        let mut rows = Vec::new();
        if egraph
            .constructor_enodes(ctor, |enode| {
                if !enode.subsumed {
                    rows.push(RawEnode {
                        eclass: enode.eclass,
                        ctor,
                        children: enode.children.to_vec(),
                    });
                }
            })
            .is_ok()
        {
            rows.sort();
            all_enodes.extend(rows);
        }
    }
    all_enodes.sort();

    let mut by_class: BTreeMap<Value, Vec<&RawEnode>> = BTreeMap::new();
    for node in &all_enodes {
        by_class.entry(node.eclass).or_default().push(node);
    }

    let mut best_cost: BTreeMap<Value, u64> = BTreeMap::new();
    let mut best_rank: BTreeMap<Value, (u8, String)> = BTreeMap::new();
    let mut best_node: BTreeMap<Value, &RawEnode> = BTreeMap::new();
    let mut topo_rank: BTreeMap<Value, usize> = BTreeMap::new();
    let mut rank_seq = 0_usize;

    let max_iters = (by_class.len() + 4).min(64);
    for _ in 0..max_iters {
        let mut changed = false;
        for enode in &all_enodes {
            let Some(cost) = egraph_enode_millicost(egraph, enode, &by_class, &best_cost, target)
            else {
                continue;
            };
            let child_topo = max_child_topo(enode, &topo_rank);
            let tie = enode_tie_key(egraph, enode, &by_class, &best_rank);
            let replace = match (best_cost.get(&enode.eclass), best_rank.get(&enode.eclass)) {
                (None, _) => true,
                (Some(&prev_c), Some(prev_tie)) => {
                    cost < prev_c || (cost == prev_c && &tie < prev_tie)
                }
                (Some(&prev_c), None) => cost < prev_c,
            };
            if replace {
                let prev_cost = best_cost.insert(enode.eclass, cost);
                best_rank.insert(enode.eclass, tie);
                best_node.insert(enode.eclass, enode);
                // Advance topo rank only on initial discovery or strict cost drop so ties terminate.
                if prev_cost.is_none_or(|p| cost < p) {
                    rank_seq += 1;
                    topo_rank.insert(enode.eclass, rank_seq.max(child_topo + 1));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut chosen: BTreeMap<Value, &RawEnode> = BTreeMap::new();
    for (&cid, nodes) in &by_class {
        let Some(&opt_c) = best_cost.get(&cid) else {
            continue;
        };
        let t_rnk = topo_rank.get(&cid).copied().unwrap_or(usize::MAX);
        let mut winner: Option<((u8, String), &RawEnode)> = None;
        for &n in nodes {
            let Some(c) = egraph_enode_millicost(egraph, n, &by_class, &best_cost, target) else {
                continue;
            };
            if c != opt_c {
                continue;
            }
            if max_child_topo(n, &topo_rank) >= t_rnk && !is_leaf_ctor(n.ctor) {
                continue;
            }
            let key = enode_tie_key(egraph, n, &by_class, &best_rank);
            if winner.as_ref().is_none_or(|(wk, _)| key < *wk) {
                winner = Some((key, n));
            }
        }
        if let Some((_, wn)) =
            winner.or_else(|| best_node.get(&cid).map(|n| ((1, String::new()), *n)))
        {
            chosen.insert(cid, wn);
        }
    }

    let mut expr = KernelExpr::new();
    let mut built: BTreeMap<Value, usize> = BTreeMap::new();
    let mut visiting: BTreeSet<Value> = BTreeSet::new();
    reconstruct_expr(
        egraph,
        root,
        &by_class,
        &chosen,
        &mut built,
        &mut visiting,
        &mut expr,
    );
    let cost = dag_cost(&expr, target);
    (expr, cost)
}

fn is_leaf_ctor(ctor: &str) -> bool {
    ctor == "Const" || ctor == "Var"
}

fn max_child_topo(enode: &RawEnode, topo_rank: &BTreeMap<Value, usize>) -> usize {
    let start = usize::from(enode.ctor == "Let");
    if is_leaf_ctor(enode.ctor) {
        return 0;
    }
    enode.children[start..].iter().fold(0, |acc, c| {
        acc.max(topo_rank.get(c).copied().unwrap_or(usize::MAX))
    })
}

fn reconstruct_expr(
    egraph: &EGraph,
    cid: Value,
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    chosen: &BTreeMap<Value, &RawEnode>,
    built: &mut BTreeMap<Value, usize>,
    visiting: &mut BTreeSet<Value>,
    out: &mut KernelExpr,
) -> usize {
    if let Some(&done) = built.get(&cid) {
        return done;
    }
    if !visiting.insert(cid) {
        let leaf = by_class
            .get(&cid)
            .and_then(|ns| ns.iter().find(|n| is_leaf_ctor(n.ctor)))
            .map(|n| decode_leaf(egraph, n))
            .unwrap_or(KernelLang::Const(0));
        let idx = out.add(leaf);
        built.insert(cid, idx);
        return idx;
    }
    let Some(node) = chosen
        .get(&cid)
        .copied()
        .or_else(|| by_class.get(&cid).and_then(|ns| ns.first().copied()))
    else {
        visiting.remove(&cid);
        let idx = out.add(KernelLang::Const(0));
        built.insert(cid, idx);
        return idx;
    };
    let lang = if is_leaf_ctor(node.ctor) {
        decode_leaf(egraph, node)
    } else if node.ctor == "Let" {
        let name = value_to_string(egraph, node.children[0]);
        let val = reconstruct_expr(
            egraph,
            node.children[1],
            by_class,
            chosen,
            built,
            visiting,
            out,
        );
        let body = reconstruct_expr(
            egraph,
            node.children[2],
            by_class,
            chosen,
            built,
            visiting,
            out,
        );
        KernelLang::Let(name, [val, body])
    } else {
        let mut kids = Vec::with_capacity(node.children.len());
        for &ch in &node.children {
            kids.push(reconstruct_expr(
                egraph, ch, by_class, chosen, built, visiting, out,
            ));
        }
        KernelLang::from_op(ctor_to_op_name(node.ctor), &kids).unwrap_or(KernelLang::Const(0))
    };
    visiting.remove(&cid);
    let idx = out.add(lang);
    built.insert(cid, idx);
    idx
}

fn decode_leaf(egraph: &EGraph, node: &RawEnode) -> KernelLang {
    if node.ctor == "Const" {
        KernelLang::Const(i128::from(egraph.value_to_base::<i64>(node.children[0])))
    } else {
        KernelLang::Var(value_to_string(egraph, node.children[0]))
    }
}

fn ctor_to_op_name(ctor: &str) -> &'static str {
    match ctor {
        "And" => "and",
        "Or" => "or",
        "Xor" => "xor",
        "Not" => "not",
        "Neg" => "neg",
        "Shl" => "shl",
        "Shr" => "shr",
        "Popcnt" => "popcnt",
        "Tzcnt" => "tzcnt",
        "WordPopcnt" => "word_popcnt",
        "WordTzcnt" => "word_tzcnt",
        "BitLen" => "bit_len",
        "ClearLsb" => "clear_lsb",
        "IsolateLsb" => "isolate_lsb",
        "LsbIndexPlus1" => "lsb_index_plus1",
        "Add" => "add",
        "Sub" => "sub",
        "Mul" => "mul",
        "Div" => "div",
        "Rem" => "rem",
        "FloorDiv" => "floordiv",
        "FloorMod" => "floormod",
        "Min" => "min",
        "Max" => "max",
        "AbsDiff" => "abs_diff",
        "Select" => "select",
        "PackTriple" => "pack_triple",
        "Loop" => "loop",
        "Gamma" => "gamma",
        _ => "const",
    }
}

fn egraph_enode_millicost(
    egraph: &EGraph,
    node: &RawEnode,
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    best_cost: &BTreeMap<Value, u64>,
    target: CostTarget,
) -> Option<u64> {
    if is_leaf_ctor(node.ctor) {
        return Some(0);
    }
    let expr_start = usize::from(node.ctor == "Let");
    let mut child_costs = [0_u64; 3];
    let expr_kids = &node.children[expr_start..];
    for (i, ch) in expr_kids.iter().enumerate() {
        child_costs[i] = *best_cost.get(ch)?;
    }
    if node.ctor == "Loop" && expr_kids.len() == 3 {
        let model = KernelCostModel::new(target);
        return Some(model.fold(
            "Loop",
            &child_costs[..3],
            ctor_base_millicost("Loop", target),
        ));
    }
    if target == CostTarget::CPythonBigInt {
        if node.ctor == "And" {
            let (a, b) = (expr_kids[0], expr_kids[1]);
            if class_has_ctor(by_class, a, "Not") || class_has_ctor(by_class, b, "Not") {
                let strip = |cid: Value| -> u64 {
                    by_class
                        .get(&cid)
                        .and_then(|ns| {
                            ns.iter()
                                .find(|n| n.ctor == "Not")
                                .and_then(|n| best_cost.get(&n.children[0]).copied())
                        })
                        .unwrap_or_else(|| best_cost.get(&cid).copied().unwrap_or(0))
                };
                return Some(22_000_u64.saturating_add(strip(a)).saturating_add(strip(b)));
            }
            if class_is_negation_of(egraph, by_class, b, a) {
                return Some(12_000_u64.saturating_add(child_costs[0]));
            }
            if class_is_negation_of(egraph, by_class, a, b) {
                return Some(12_000_u64.saturating_add(child_costs[1]));
            }
        }
        if node.ctor == "Xor" {
            let (a, b) = (expr_kids[0], expr_kids[1]);
            if let Some(base) = class_partner_cost(by_class, a, b, "Or", best_cost)
                .or_else(|| class_partner_cost(by_class, b, a, "Or", best_cost))
            {
                return Some(3_200_u64.saturating_add(base));
            }
            if let Some(base) = class_partner_cost(by_class, a, b, "And", best_cost)
                .or_else(|| class_partner_cost(by_class, b, a, "And", best_cost))
            {
                return Some(3_600_u64.saturating_add(base));
            }
        }
        if node.ctor == "Sub"
            && let Some(base) =
                class_partner_cost(by_class, expr_kids[0], expr_kids[1], "Or", best_cost)
        {
            return Some(3_600_u64.saturating_add(base));
        }
        if node.ctor == "BitLen"
            && let Some(xc) = class_xor_sub_one_cost(egraph, by_class, expr_kids[0], best_cost)
        {
            return Some(3_000_u64.saturating_add(xc));
        }
    }
    let child_sum = child_costs[..expr_kids.len()]
        .iter()
        .fold(0_u64, |acc, &c| acc.saturating_add(c));
    Some(ctor_base_millicost(node.ctor, target).saturating_add(child_sum))
}

fn class_has_ctor(by_class: &BTreeMap<Value, Vec<&RawEnode>>, cid: Value, ctor: &str) -> bool {
    by_class
        .get(&cid)
        .is_some_and(|ns| ns.iter().any(|n| n.ctor == ctor))
}

fn class_has_const(
    egraph: &EGraph,
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    cid: Value,
    v: i64,
) -> bool {
    by_class.get(&cid).is_some_and(|ns| {
        ns.iter()
            .any(|n| n.ctor == "Const" && egraph.value_to_base::<i64>(n.children[0]) == v)
    })
}

fn class_is_negation_of(
    egraph: &EGraph,
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    neg_cid: Value,
    x_cid: Value,
) -> bool {
    by_class.get(&neg_cid).is_some_and(|ns| {
        ns.iter().any(|n| {
            (n.ctor == "Neg" && n.children[0] == x_cid)
                || (n.ctor == "Sub"
                    && n.children[1] == x_cid
                    && class_has_const(egraph, by_class, n.children[0], 0))
        })
    })
}

fn class_partner_cost(
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    op_cid: Value,
    partner: Value,
    op_ctor: &str,
    best_cost: &BTreeMap<Value, u64>,
) -> Option<u64> {
    for n in by_class.get(&op_cid)? {
        if n.ctor == op_ctor && (n.children[0] == partner || n.children[1] == partner) {
            let other = if n.children[0] == partner {
                n.children[1]
            } else {
                n.children[0]
            };
            return Some(
                best_cost
                    .get(&other)?
                    .saturating_add(*best_cost.get(&partner)?),
            );
        }
    }
    None
}

fn class_xor_sub_one_cost(
    egraph: &EGraph,
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    xor_cid: Value,
    best_cost: &BTreeMap<Value, u64>,
) -> Option<u64> {
    for n in by_class.get(&xor_cid)? {
        if n.ctor == "Xor" {
            let (a, b) = (n.children[0], n.children[1]);
            if class_is_sub_one_of(egraph, by_class, b, a) {
                return best_cost.get(&a).copied();
            }
            if class_is_sub_one_of(egraph, by_class, a, b) {
                return best_cost.get(&b).copied();
            }
        }
    }
    None
}

fn class_is_sub_one_of(
    egraph: &EGraph,
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    sub_cid: Value,
    x_cid: Value,
) -> bool {
    by_class.get(&sub_cid).is_some_and(|ns| {
        ns.iter().any(|n| {
            n.ctor == "Sub"
                && n.children[0] == x_cid
                && class_has_const(egraph, by_class, n.children[1], 1)
        })
    })
}

fn enode_tie_key(
    egraph: &EGraph,
    node: &RawEnode,
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    best_rank: &BTreeMap<Value, (u8, String)>,
) -> (u8, String) {
    let order_pref = match node.ctor {
        "Xor" => {
            let (a, b) = (node.children[0], node.children[1]);
            let a_or = class_has_ctor(by_class, a, "Or");
            let b_or = class_has_ctor(by_class, b, "Or");
            let a_sub = class_has_ctor(by_class, a, "Sub");
            let b_sub = class_has_ctor(by_class, b, "Sub");
            if a_or && !b_or {
                0
            } else if !a_or && b_or {
                2
            } else if !a_sub && b_sub {
                0
            } else if a_sub && !b_sub {
                2
            } else {
                1
            }
        }
        _ => 1,
    };
    let label = if node.ctor == "Const" {
        format!("Const({})", egraph.value_to_base::<i64>(node.children[0]))
    } else if node.ctor == "Var" {
        format!("Var({})", value_to_string(egraph, node.children[0]))
    } else if node.ctor == "Let" {
        let bname = value_to_string(egraph, node.children[0]);
        let r1 = best_rank
            .get(&node.children[1])
            .map(|(_, s)| s.as_str())
            .unwrap_or("");
        let r2 = best_rank
            .get(&node.children[2])
            .map(|(_, s)| s.as_str())
            .unwrap_or("");
        format!("Let({bname},{r1},{r2})")
    } else {
        let kids = node
            .children
            .iter()
            .map(|c| best_rank.get(c).map(|(_, s)| s.as_str()).unwrap_or(""))
            .collect::<Vec<_>>()
            .join(",");
        format!("{}({kids})", node.ctor)
    };
    (order_pref, label)
}

fn local_pattern_millicost(
    node: &KernelLang,
    nodes: &[KernelLang],
    keys: &[String],
    target: CostTarget,
) -> u64 {
    if target == CostTarget::CPythonBigInt {
        match node {
            KernelLang::And([a, b]) => {
                if matches!(nodes[*a], KernelLang::Not(_))
                    || matches!(nodes[*b], KernelLang::Not(_))
                {
                    return 22_000 - 14_000;
                }
                if is_expr_negation_of(&nodes[*b], *a, nodes, keys)
                    || is_expr_negation_of(&nodes[*a], *b, nodes, keys)
                {
                    return 12_000 - 1_200;
                }
            }
            KernelLang::Xor([a, b])
                if expr_is_ctor_partner(*a, *b, nodes, keys, "and")
                    || expr_is_ctor_partner(*b, *a, nodes, keys, "and") =>
            {
                return 2_000;
            }
            KernelLang::Sub([a, b]) if expr_is_ctor_partner(*a, *b, nodes, keys, "or") => {
                return 2_000;
            }
            _ => {}
        }
    }
    ctor_base_millicost(node.egglog_ctor(), target)
}

fn is_expr_negation_of(node: &KernelLang, x: usize, nodes: &[KernelLang], keys: &[String]) -> bool {
    matches!(node, KernelLang::Neg(y) if keys[*y] == keys[x])
        || matches!(
            node,
            KernelLang::Sub([z, y])
                if matches!(nodes[*z], KernelLang::Const(0)) && keys[*y] == keys[x]
        )
}

fn expr_is_ctor_partner(
    op_id: usize,
    partner: usize,
    nodes: &[KernelLang],
    keys: &[String],
    kind: &str,
) -> bool {
    match (&nodes[op_id], kind) {
        (KernelLang::Or([x, y]), "or") | (KernelLang::And([x, y]), "and") => {
            keys[*x] == keys[partner] || keys[*y] == keys[partner]
        }
        _ => false,
    }
}

/// Returns base integer millicost for one `egglog` constructor under `target`.
pub(crate) fn ctor_base_millicost(ctor: &str, target: CostTarget) -> u64 {
    match target {
        CostTarget::CPythonBigInt => match ctor {
            "Const" | "Var" => 0,
            "And" | "Or" | "Xor" => 1_600,
            "Not" => 14_000,
            "Neg" | "Add" | "Sub" => 1_200,
            "Shl" | "Shr" => 2_000,
            "BitLen" => 200,
            "ClearLsb" => 2_800,
            "IsolateLsb" => 12_000,
            "Popcnt" => 2_200,
            "WordPopcnt" => 3_800,
            "Tzcnt" => 5_000,
            "WordTzcnt" => 7_000,
            "LsbIndexPlus1" => 4_000,
            "Mul" => 40_000,
            "FloorDiv" | "FloorMod" => 44_000,
            "Div" | "Rem" => 45_000,
            "Min" | "Max" => 3_500,
            "AbsDiff" => 4_500,
            "Select" | "Gamma" => 3_000,
            // Reward 64-bit packed sort key (`unsafe_long_compare` fast path) over shifts+ors.
            "PackTriple" => 4_000,
            "Let" => 400,
            "Loop" => 1_000,
            _ => 1_000,
        },
        CostTarget::NativeWord64 => match ctor {
            "Const" | "Var" => 0,
            "And" | "Or" | "Xor" | "Not" | "Neg" | "Shl" | "Shr" | "Add" | "Sub" => 1_000,
            "Popcnt" | "Tzcnt" | "WordPopcnt" | "WordTzcnt" | "ClearLsb" | "IsolateLsb" | "Min"
            | "Max" | "Select" | "Gamma" => 1_500,
            "BitLen" | "AbsDiff" => 2_000,
            "LsbIndexPlus1" => 2_500,
            "Mul" | "PackTriple" => 3_000,
            "Div" | "Rem" => 20_000,
            "FloorDiv" | "FloorMod" => 22_000,
            "Let" => 400,
            "Loop" => 1_000,
            _ => 1_000,
        },
    }
}

/// Builds a canonical structural key for `node` using previously built child keys.
pub(crate) fn node_canonical_key(node: &KernelLang, keys: &[String]) -> String {
    match node {
        KernelLang::Const(v) => v.to_string(),
        KernelLang::Var(s) => s.clone(),
        KernelLang::Let(name, [val, body]) => {
            format!("(let {name} {} {})", keys[*val], keys[*body])
        }
        other => {
            let args = other
                .children()
                .iter()
                .map(|&c| keys[c].as_str())
                .collect::<Vec<_>>()
                .join(" ");
            format!("({} {args})", other.op_name())
        }
    }
}
