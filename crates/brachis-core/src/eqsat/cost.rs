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

// Calibrated CPython 3.13 BigInt operation millicost constants:
// - `Add`/`Sub`/`Neg`: ~1.00x baseline (`1_200`)
// - `Not`: penalized to `2_200` to avoid creating negative `PyLong` values during bitmask rewrites
// - `And`/`Or`/`Xor`: ~1.25x baseline (`1_600`)
// - `Shl`/`Shr`: ~1.35x baseline (`1_700`)
// - `And(a, Not(b))`: penalized to `3_800` so `a & ~b` rewrites to `(a | b) ^ b` (`3_200`),
//   avoiding negative `PyLong` intermediates; `a ^ (a & b)` sits at `3_500`.
// - `BitLen`: ~1.00x baseline (`1_200`); `Popcnt` (`int.bit_count()`): ~0.92x (`1_100`)
// - `ClearLsb` (`a & (a-1)`): `2_800` (matches unfolded `And` + `Sub` with zero phantom delta)
// - `PackTriple` (`((w<<28)|(u<<14)|v)`): `6_600` (matches unfolded shifts + ors, zero phantom delta)
// - `IsolateLsb` (`a & -a`): ~3.00x (`3_600`)
// - `(a ^ (a-1)).bit_length()`: ~2.50x (`3_000`) vs `(a & -a).bit_length()`: ~4.00x (`4_800`)
// - `Mul` (256-bit multi-limb BigInt): ~6.00x baseline (`7_200`, strength-reduced to `Shl` for pow2)
// - `FloorDiv`/`FloorMod`: ~3.50x (`4_200`); `Div`/`Rem`: ~3.75x (`4_500`)
// - `Select`/`Gamma`: ~1.50x (`1_800`); `Let` tuple-binding: `2_400`; `AbsDiff`: `3_000`; `Min`/`Max`: `4_200`
/// Calibrated CPython 3.13 millicost for `Add` / `Sub` / `Neg` (~1.00x reference).
pub const CPYTHON_ADD_SUB_MILLICOST: u64 = 1_200;
/// Calibrated CPython 3.13 millicost for `And` / `Or` / `Xor` (~1.25x reference).
pub const CPYTHON_BITWISE_MILLICOST: u64 = 1_600;
/// Calibrated CPython 3.13 millicost for `Shl` / `Shr` (~1.35x reference).
pub const CPYTHON_SHIFT_MILLICOST: u64 = 1_700;
/// CPython 3.13 millicost for unary bitwise `Not` (penalized so `~` does not introduce negative `PyLong` intermediates).
pub const CPYTHON_NOT_MILLICOST: u64 = 2_200;
/// CPython 3.13 millicost for `a & ~b` pattern (penalized above `(a | b) ^ b` = `3_200` and `a ^ (a & b)` = `3_500` so `a & ~b` rewrites to `(a | b) ^ b`).
pub const CPYTHON_AND_NOT_PATTERN_MILLICOST: u64 = 3_800;
/// Calibrated CPython 3.13 millicost for `(a | b) ^ b` pattern (~2.67x reference).
pub const CPYTHON_XOR_OR_PATTERN_MILLICOST: u64 = 3_200;
/// Calibrated CPython 3.13 millicost for `a ^ (a & b)` pattern (~2.92x reference).
pub const CPYTHON_XOR_AND_PATTERN_MILLICOST: u64 = 3_500;
/// Calibrated CPython 3.13 millicost for `(a ^ (a - 1)).bit_length()` (~2.50x reference).
pub const CPYTHON_LSB_XOR_BITLEN_MILLICOST: u64 = 3_000;
/// Calibrated CPython 3.13 millicost for multi-limb BigInt `Mul` (~6.00x reference).
pub const CPYTHON_MUL_MILLICOST: u64 = 7_200;
/// Calibrated CPython 3.13 millicost for `FloorDiv` / `FloorMod` (~3.50x reference).
pub const CPYTHON_FLOORDIV_MOD_MILLICOST: u64 = 4_200;
/// Calibrated CPython 3.13 millicost for `Div` / `Rem` (~3.75x reference).
pub const CPYTHON_DIV_REM_MILLICOST: u64 = 4_500;
/// Calibrated CPython 3.13 millicost for `IsolateLsb` (`a & -a`, ~3.00x reference).
pub const CPYTHON_ISOLATE_LSB_MILLICOST: u64 = 3_600;
/// Calibrated CPython 3.13 millicost for `ClearLsb` (`a & (a - 1)` — matches unfolded `And` + `Sub`).
pub const CPYTHON_CLEAR_LSB_MILLICOST: u64 = CPYTHON_BITWISE_MILLICOST + CPYTHON_ADD_SUB_MILLICOST;
/// Calibrated CPython 3.13 millicost for `PackTriple` (matches unfolded `2 * Shl + 2 * Or`).
pub const CPYTHON_PACK_TRIPLE_MILLICOST: u64 =
    2 * CPYTHON_SHIFT_MILLICOST + 2 * CPYTHON_BITWISE_MILLICOST;
/// Calibrated CPython 3.13 millicost for expression-level `Let` tuple binding `((x := v), body)[1]`.
pub const CPYTHON_LET_MILLICOST: u64 = 2_400;
/// Calibrated CPython 3.13 millicost for builtin `min(a, b)` / `max(a, b)` calls.
pub const CPYTHON_MIN_MAX_MILLICOST: u64 = 4_200;
/// Calibrated CPython 3.13 millicost for `abs(a - b)`.
pub const CPYTHON_ABS_DIFF_MILLICOST: u64 = 3_000;
/// Calibrated CPython 3.13 millicost for inline `t if c else f` (`Select` / `Gamma`).
pub const CPYTHON_SELECT_MILLICOST: u64 = 1_800;
/// Calibrated CPython 3.13 millicost for `int.bit_length()` (~1.00x reference).
pub const CPYTHON_BIT_LEN_MILLICOST: u64 = 1_200;
/// Calibrated CPython 3.13 millicost for `int.bit_count()` (~0.92x reference).
pub const CPYTHON_POPCNT_MILLICOST: u64 = 1_100;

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

#[derive(Debug, Clone, PartialEq, Eq)]
struct DagCostSet {
    costs: BTreeMap<Value, u64>,
    total: u64,
}

impl DagCostSet {
    fn from_map(costs: BTreeMap<Value, u64>) -> Self {
        let total = costs.values().fold(0_u64, |acc, &v| acc.saturating_add(v));
        Self { costs, total }
    }
}

/// Deterministically extracts the minimum-cost DAG from `root` in an `egglog` e-graph using
/// `extraction-gym`-style shared-subterm [`DagCostSet`] union tracking and canonical tie-breaking.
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

    let mut best_sets: BTreeMap<Value, DagCostSet> = BTreeMap::new();
    let mut best_rank: BTreeMap<Value, (u8, String)> = BTreeMap::new();
    let mut best_node: BTreeMap<Value, &RawEnode> = BTreeMap::new();
    let mut topo_rank: BTreeMap<Value, usize> = BTreeMap::new();
    let mut rank_seq = 0_usize;

    let max_iters = (by_class.len() + 4).min(64);
    for _ in 0..max_iters {
        let mut changed = false;
        for enode in &all_enodes {
            let Some(cost_set) =
                egraph_enode_cost_set(egraph, enode, &by_class, &best_sets, target)
            else {
                continue;
            };
            let cost = cost_set.total;
            let child_topo = max_child_topo(enode, &topo_rank);
            let tie = enode_tie_key(egraph, enode, &by_class, &best_rank);
            let replace = match (best_sets.get(&enode.eclass), best_rank.get(&enode.eclass)) {
                (None, _) => true,
                (Some(prev_s), Some(prev_tie)) => {
                    cost < prev_s.total || (cost == prev_s.total && &tie < prev_tie)
                }
                (Some(prev_s), None) => cost < prev_s.total,
            };
            if replace {
                let prev_total = best_sets.get(&enode.eclass).map(|s| s.total);
                best_sets.insert(enode.eclass, cost_set);
                best_rank.insert(enode.eclass, tie);
                best_node.insert(enode.eclass, enode);
                // Advance topo rank only on initial discovery or strict cost drop so ties terminate.
                if prev_total.is_none_or(|p| cost < p) {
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
        let Some(opt_set) = best_sets.get(&cid) else {
            continue;
        };
        let opt_c = opt_set.total;
        let t_rnk = topo_rank.get(&cid).copied().unwrap_or(usize::MAX);
        let mut winner: Option<((u8, String), &RawEnode)> = None;
        for &n in nodes {
            let Some(cs) = egraph_enode_cost_set(egraph, n, &by_class, &best_sets, target) else {
                continue;
            };
            if cs.total != opt_c {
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

fn merge_cost_sets(
    eclass: Value,
    kids: &[Value],
    best_sets: &BTreeMap<Value, DagCostSet>,
) -> Option<BTreeMap<Value, u64>> {
    let mut merged = BTreeMap::new();
    for &ch in kids {
        let cs = best_sets.get(&ch)?;
        if cs.costs.contains_key(&eclass) {
            return None;
        }
        for (&k, &v) in &cs.costs {
            merged.entry(k).or_insert(v);
        }
    }
    Some(merged)
}

fn find_not_inner(by_class: &BTreeMap<Value, Vec<&RawEnode>>, cid: Value) -> Option<Value> {
    by_class
        .get(&cid)?
        .iter()
        .find(|n| n.ctor == "Not")
        .map(|n| n.children[0])
}

fn find_partner_other(
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    op_cid: Value,
    partner: Value,
    op_ctor: &str,
) -> Option<Value> {
    for n in by_class.get(&op_cid)? {
        if n.ctor == op_ctor && (n.children[0] == partner || n.children[1] == partner) {
            return Some(if n.children[0] == partner {
                n.children[1]
            } else {
                n.children[0]
            });
        }
    }
    None
}

fn find_xor_sub_one_base(
    egraph: &EGraph,
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    xor_cid: Value,
) -> Option<Value> {
    for n in by_class.get(&xor_cid)? {
        if n.ctor == "Xor" {
            let (a, b) = (n.children[0], n.children[1]);
            if class_is_sub_one_of(egraph, by_class, b, a) {
                return Some(a);
            }
            if class_is_sub_one_of(egraph, by_class, a, b) {
                return Some(b);
            }
        }
    }
    None
}

fn egraph_enode_cost_set(
    egraph: &EGraph,
    node: &RawEnode,
    by_class: &BTreeMap<Value, Vec<&RawEnode>>,
    best_sets: &BTreeMap<Value, DagCostSet>,
    target: CostTarget,
) -> Option<DagCostSet> {
    if is_leaf_ctor(node.ctor) {
        let mut costs = BTreeMap::new();
        costs.insert(node.eclass, 0);
        return Some(DagCostSet::from_map(costs));
    }
    let expr_start = usize::from(node.ctor == "Let");
    let expr_kids = &node.children[expr_start..];
    for &ch in expr_kids {
        let cs = best_sets.get(&ch)?;
        if cs.costs.contains_key(&node.eclass) {
            return None;
        }
    }
    if node.ctor == "Loop" && expr_kids.len() == 3 {
        let mut merged = merge_cost_sets(node.eclass, expr_kids, best_sets)?;
        let body_total = best_sets.get(&expr_kids[2])?.total;
        let loop_self =
            ctor_base_millicost("Loop", target).saturating_add(body_total.saturating_mul(3));
        merged.insert(node.eclass, loop_self);
        return Some(DagCostSet::from_map(merged));
    }
    if target == CostTarget::CPythonBigInt {
        if node.ctor == "And" {
            let (a, b) = (expr_kids[0], expr_kids[1]);
            // Fuse at most ONE `Not` operand so `(and a (not b))` = 2_800 while
            // `(and (not a) (not b))` = 2_800 + 1_250 = 4_050 (matching `local_pattern_millicost`).
            let fused_not = find_not_inner(by_class, b)
                .map(|b_in| (a, b_in, b))
                .or_else(|| find_not_inner(by_class, a).map(|a_in| (b, a_in, a)));
            if let Some((keep, inner, not_cid)) = fused_not
                && let Some(mut merged) = merge_cost_sets(node.eclass, &[keep, inner], best_sets)
            {
                let self_cost = if merged.contains_key(&not_cid) {
                    CPYTHON_AND_NOT_PATTERN_MILLICOST.saturating_sub(CPYTHON_NOT_MILLICOST)
                } else {
                    CPYTHON_AND_NOT_PATTERN_MILLICOST
                };
                merged.insert(node.eclass, self_cost);
                return Some(DagCostSet::from_map(merged));
            }
            if class_is_negation_of(egraph, by_class, b, a)
                && let Some(mut merged) = merge_cost_sets(node.eclass, &[a], best_sets)
            {
                merged.insert(node.eclass, CPYTHON_ISOLATE_LSB_MILLICOST);
                return Some(DagCostSet::from_map(merged));
            }
            if class_is_negation_of(egraph, by_class, a, b)
                && let Some(mut merged) = merge_cost_sets(node.eclass, &[b], best_sets)
            {
                merged.insert(node.eclass, CPYTHON_ISOLATE_LSB_MILLICOST);
                return Some(DagCostSet::from_map(merged));
            }
        }
        if node.ctor == "Xor" {
            let (a, b) = (expr_kids[0], expr_kids[1]);
            if let Some((other, partner)) = find_partner_other(by_class, a, b, "Or")
                .map(|o| (o, b))
                .or_else(|| find_partner_other(by_class, b, a, "Or").map(|o| (o, a)))
                && let Some(mut merged) = merge_cost_sets(node.eclass, &[other, partner], best_sets)
            {
                merged.insert(node.eclass, CPYTHON_XOR_OR_PATTERN_MILLICOST);
                return Some(DagCostSet::from_map(merged));
            }
            if let Some((other, partner)) = find_partner_other(by_class, a, b, "And")
                .map(|o| (o, b))
                .or_else(|| find_partner_other(by_class, b, a, "And").map(|o| (o, a)))
                && let Some(mut merged) = merge_cost_sets(node.eclass, &[other, partner], best_sets)
            {
                merged.insert(node.eclass, CPYTHON_XOR_AND_PATTERN_MILLICOST);
                return Some(DagCostSet::from_map(merged));
            }
        }
        if node.ctor == "Sub"
            && let Some(other) = find_partner_other(by_class, expr_kids[0], expr_kids[1], "Or")
            && let Some(mut merged) =
                merge_cost_sets(node.eclass, &[other, expr_kids[1]], best_sets)
        {
            merged.insert(node.eclass, CPYTHON_XOR_AND_PATTERN_MILLICOST);
            return Some(DagCostSet::from_map(merged));
        }
        if node.ctor == "BitLen"
            && let Some(base) = find_xor_sub_one_base(egraph, by_class, expr_kids[0])
            && let Some(mut merged) = merge_cost_sets(node.eclass, &[base], best_sets)
        {
            merged.insert(node.eclass, CPYTHON_LSB_XOR_BITLEN_MILLICOST);
            return Some(DagCostSet::from_map(merged));
        }
    }
    let mut merged = merge_cost_sets(node.eclass, expr_kids, best_sets)?;
    merged.insert(node.eclass, ctor_base_millicost(node.ctor, target));
    Some(DagCostSet::from_map(merged))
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
        "And" => {
            let (a, b) = (node.children[0], node.children[1]);
            let a_not = class_has_ctor(by_class, a, "Not");
            let b_not = class_has_ctor(by_class, b, "Not");
            if !a_not && b_not {
                0
            } else if a_not && !b_not {
                2
            } else {
                1
            }
        }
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
                    return CPYTHON_AND_NOT_PATTERN_MILLICOST - CPYTHON_NOT_MILLICOST;
                }
                if is_expr_negation_of(&nodes[*b], *a, nodes, keys)
                    || is_expr_negation_of(&nodes[*a], *b, nodes, keys)
                {
                    return CPYTHON_ISOLATE_LSB_MILLICOST - CPYTHON_ADD_SUB_MILLICOST;
                }
            }
            KernelLang::Xor([a, b])
                if expr_is_ctor_partner(*a, *b, nodes, keys, "or")
                    || expr_is_ctor_partner(*b, *a, nodes, keys, "or") =>
            {
                return CPYTHON_XOR_OR_PATTERN_MILLICOST.saturating_sub(CPYTHON_BITWISE_MILLICOST);
            }
            KernelLang::Xor([a, b])
                if expr_is_ctor_partner(*a, *b, nodes, keys, "and")
                    || expr_is_ctor_partner(*b, *a, nodes, keys, "and") =>
            {
                return CPYTHON_XOR_AND_PATTERN_MILLICOST.saturating_sub(CPYTHON_BITWISE_MILLICOST);
            }
            KernelLang::Sub([a, b]) if expr_is_ctor_partner(*a, *b, nodes, keys, "or") => {
                return CPYTHON_XOR_AND_PATTERN_MILLICOST.saturating_sub(CPYTHON_BITWISE_MILLICOST);
            }
            KernelLang::BitLen(inner) if is_expr_xor_sub_one(&nodes[*inner], nodes, keys) => {
                return CPYTHON_LSB_XOR_BITLEN_MILLICOST
                    .saturating_sub(CPYTHON_BITWISE_MILLICOST + CPYTHON_ADD_SUB_MILLICOST);
            }
            _ => {}
        }
    }
    ctor_base_millicost(node.egglog_ctor(), target)
}

fn is_expr_xor_sub_one(node: &KernelLang, nodes: &[KernelLang], keys: &[String]) -> bool {
    let KernelLang::Xor([a, b]) = node else {
        return false;
    };
    let is_sub_one = |sub_idx: usize, x_idx: usize| {
        matches!(
            nodes[sub_idx],
            KernelLang::Sub([lhs, rhs])
                if keys[lhs] == keys[x_idx] && matches!(nodes[rhs], KernelLang::Const(1))
        )
    };
    is_sub_one(*b, *a) || is_sub_one(*a, *b)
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
            "And" | "Or" | "Xor" => CPYTHON_BITWISE_MILLICOST,
            "Not" => CPYTHON_NOT_MILLICOST,
            "Neg" | "Add" | "Sub" => CPYTHON_ADD_SUB_MILLICOST,
            "Shl" | "Shr" => CPYTHON_SHIFT_MILLICOST,
            "BitLen" => CPYTHON_BIT_LEN_MILLICOST,
            "ClearLsb" => CPYTHON_CLEAR_LSB_MILLICOST,
            "IsolateLsb" => CPYTHON_ISOLATE_LSB_MILLICOST,
            "Popcnt" => CPYTHON_POPCNT_MILLICOST,
            "WordPopcnt" => 2_200,
            "Tzcnt" => 4_200,
            "WordTzcnt" => 4_800,
            "LsbIndexPlus1" => 3_900,
            "Mul" => CPYTHON_MUL_MILLICOST,
            "FloorDiv" | "FloorMod" => CPYTHON_FLOORDIV_MOD_MILLICOST,
            "Div" | "Rem" => CPYTHON_DIV_REM_MILLICOST,
            "Min" | "Max" => CPYTHON_MIN_MAX_MILLICOST,
            "AbsDiff" => CPYTHON_ABS_DIFF_MILLICOST,
            "Select" | "Gamma" => CPYTHON_SELECT_MILLICOST,
            "PackTriple" => CPYTHON_PACK_TRIPLE_MILLICOST,
            "Let" => CPYTHON_LET_MILLICOST,
            "Loop" => 1_000,
            "LoopStart" | "LoopEnd" | "LoopInput" | "LoopOutput" | "FusionStart" | "FusionEnd" => 0,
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
            "LoopStart" | "LoopEnd" | "LoopInput" | "LoopOutput" | "FusionStart" | "FusionEnd" => 0,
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

#[inline]
const fn is_pow2_const(v: i128) -> bool {
    v > 0 && (v & (v - 1)) == 0
}

/// Computes the LLVM `-O3`-calibrated shared-subexpression DAG cost of `expr` for compiled
/// 64-bit native targets (`CostTarget::NativeWord64`).
///
/// Treats scalar algebra automatically canonicalized by LLVM `-O3` (`x * 2^k` vs `x << k`,
/// `x / 2^k` vs `x >> k`, unsigned `x % 2^k` vs `x & (2^k - 1)`, nested constant shifts,
/// constant bit-mask folding, and trivial zero/one identities) as equivalent in cost.
#[must_use]
pub fn native_llvm_o3_dag_cost(expr: &KernelExpr) -> f64 {
    let nodes = expr.nodes();
    let mut is_const = vec![false; nodes.len()];
    for (idx, node) in nodes.iter().enumerate() {
        is_const[idx] = match node {
            KernelLang::Const(_) => true,
            KernelLang::Var(_) | KernelLang::Loop(_) | KernelLang::Let(_, _) => false,
            other => other.children().iter().all(|&c| is_const[c]),
        };
    }

    let mut memo: BTreeMap<String, u64> = BTreeMap::new();
    let mut keys: Vec<String> = Vec::with_capacity(nodes.len());
    let mut total = 0_u64;
    for (idx, node) in nodes.iter().enumerate() {
        let key = node_canonical_key(node, &keys);
        if memo.contains_key(&key) {
            keys.push(key);
            continue;
        }
        let step = if is_const[idx] {
            0
        } else {
            llvm_o3_node_millicost(node, nodes, &is_const)
        };
        memo.insert(key.clone(), step);
        total = total.saturating_add(step);
        keys.push(key);
    }
    let loop_extra = loop_body_extra_millicost(nodes, &keys, &memo);
    (total.saturating_add(loop_extra) as f64) / MILLICOST_SCALE
}

fn llvm_o3_node_millicost(node: &KernelLang, nodes: &[KernelLang], is_const: &[bool]) -> u64 {
    let const_val = |i: usize| match nodes[i] {
        KernelLang::Const(v) => Some(v),
        _ => None,
    };
    match node {
        KernelLang::Mul([a, b]) => {
            if let Some(c) = const_val(*a).or_else(|| const_val(*b)) {
                if c == 0 || c == 1 {
                    return 0;
                }
                if is_pow2_const(c) {
                    return ctor_base_millicost("Shl", CostTarget::NativeWord64);
                }
            }
            ctor_base_millicost("Mul", CostTarget::NativeWord64)
        }
        KernelLang::Div([_, b]) | KernelLang::FloorDiv([_, b]) => {
            if let Some(c) = const_val(*b) {
                if c == 1 {
                    return 0;
                }
                if is_pow2_const(c) {
                    return ctor_base_millicost("Shr", CostTarget::NativeWord64);
                }
            }
            ctor_base_millicost(node.egglog_ctor(), CostTarget::NativeWord64)
        }
        KernelLang::Rem([_, b]) | KernelLang::FloorMod([_, b]) => {
            if let Some(c) = const_val(*b) {
                if c == 1 {
                    return 0;
                }
                if is_pow2_const(c) {
                    return ctor_base_millicost("And", CostTarget::NativeWord64);
                }
            }
            ctor_base_millicost(node.egglog_ctor(), CostTarget::NativeWord64)
        }
        KernelLang::Shl([a, b]) => {
            if const_val(*b) == Some(0) {
                return 0;
            }
            if is_const[*b]
                && let KernelLang::Shl([_, inner_k]) = nodes[*a]
                && is_const[inner_k]
            {
                return 0;
            }
            ctor_base_millicost("Shl", CostTarget::NativeWord64)
        }
        KernelLang::Shr([a, b]) => {
            if const_val(*b) == Some(0) {
                return 0;
            }
            if is_const[*b]
                && let KernelLang::Shr([_, inner_k]) = nodes[*a]
                && is_const[inner_k]
            {
                return 0;
            }
            ctor_base_millicost("Shr", CostTarget::NativeWord64)
        }
        KernelLang::And([a, b]) => {
            if const_val(*a) == Some(0) || const_val(*b) == Some(0) {
                return 0;
            }
            if (is_const[*b] && matches!(nodes[*a], KernelLang::And([_, k]) if is_const[k]))
                || (is_const[*a] && matches!(nodes[*b], KernelLang::And([_, k]) if is_const[k]))
            {
                return 0;
            }
            ctor_base_millicost("And", CostTarget::NativeWord64)
        }
        KernelLang::Add([a, b]) | KernelLang::Or([a, b]) | KernelLang::Xor([a, b]) => {
            if const_val(*a) == Some(0) || const_val(*b) == Some(0) {
                return 0;
            }
            ctor_base_millicost(node.egglog_ctor(), CostTarget::NativeWord64)
        }
        KernelLang::Sub([_, b]) => {
            if const_val(*b) == Some(0) {
                return 0;
            }
            ctor_base_millicost("Sub", CostTarget::NativeWord64)
        }
        _ => ctor_base_millicost(node.egglog_ctor(), CostTarget::NativeWord64),
    }
}

fn is_pure_llvm_o3_scalar_expr(expr: &KernelExpr) -> bool {
    let nodes = expr.nodes();
    nodes.iter().all(|node| match node {
        KernelLang::Const(_)
        | KernelLang::Var(_)
        | KernelLang::Add(_)
        | KernelLang::Sub(_)
        | KernelLang::Neg(_)
        | KernelLang::And(_)
        | KernelLang::Or(_)
        | KernelLang::Xor(_)
        | KernelLang::Not(_)
        | KernelLang::Shl(_)
        | KernelLang::Shr(_) => true,
        KernelLang::Mul([a, b]) => {
            matches!(nodes[*a], KernelLang::Const(c) if c == 0 || c == 1 || is_pow2_const(c))
                || matches!(nodes[*b], KernelLang::Const(c) if c == 0 || c == 1 || is_pow2_const(c))
        }
        KernelLang::Div([_, b])
        | KernelLang::Rem([_, b])
        | KernelLang::FloorDiv([_, b])
        | KernelLang::FloorMod([_, b]) => {
            matches!(nodes[*b], KernelLang::Const(c) if c == 1 || is_pow2_const(c))
        }
        _ => false,
    })
}

/// Returns `true` when a `NativeWord64` rewrite (`input -> optimized`) produces zero net runtime
/// savings beyond LLVM `-O3` (no LICM hoisting, no multi-use CSE, and no non-canonical intrinsic
/// or non-scalar structural instruction reduction).
#[must_use]
pub fn is_llvm_o3_canonical_rewrite(
    input: &KernelExpr,
    optimized: &KernelExpr,
    licm_hoisted: usize,
    cse_cost_delta: f64,
) -> bool {
    if licm_hoisted > 0 || cse_cost_delta > 1e-9 {
        return false;
    }
    if is_pure_llvm_o3_scalar_expr(input) && is_pure_llvm_o3_scalar_expr(optimized) {
        return true;
    }
    let o3_in = native_llvm_o3_dag_cost(input);
    let o3_out = native_llvm_o3_dag_cost(optimized);
    (o3_in - o3_out) <= 1e-9
}
