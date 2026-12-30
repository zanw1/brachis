//! Built-in verified rewrite rule catalog and fast 4,096-valuation custom rule falsifier.

use std::collections::{BTreeMap, BTreeSet};

use egg::{Applier, Condition, EGraph, Id, Pattern, PatternAst, Rewrite, Subst, Var, rewrite};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::eqsat::ir::{KernelAnalysis, KernelLang, eval_op_i128};

/// Number of deterministic boundary + ChaCha8 valuations checked before admitting a custom rule.
pub const FALSIFIER_TRIALS: usize = 4_096;

/// User- or LLM-proposed rewrite rule submitted to the falsifier before saturation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateRewriteRule {
    pub name: String,
    pub lhs: String,
    pub rhs: String,
    pub require_positive: bool,
}

/// Counterexample witnessing why a [`CandidateRewriteRule`] is unsound or invalid.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleFalsification {
    pub rule_name: String,
    pub bindings: BTreeMap<String, i64>,
    pub lhs_val: Option<i128>,
    pub rhs_val: Option<i128>,
    pub reason: String,
}

struct IsPositive(Var);
impl Condition<KernelLang, KernelAnalysis> for IsPositive {
    fn check(
        &self,
        egraph: &mut EGraph<KernelLang, KernelAnalysis>,
        _eclass: Id,
        subst: &Subst,
    ) -> bool {
        egraph[subst[self.0]].data.bound.is_positive()
    }
}

struct IsNonNegative(Var);
impl Condition<KernelLang, KernelAnalysis> for IsNonNegative {
    fn check(
        &self,
        egraph: &mut EGraph<KernelLang, KernelAnalysis>,
        _eclass: Id,
        subst: &Subst,
    ) -> bool {
        egraph[subst[self.0]].data.bound.is_non_negative()
    }
}

struct IsNonZero(Var);
impl Condition<KernelLang, KernelAnalysis> for IsNonZero {
    fn check(
        &self,
        egraph: &mut EGraph<KernelLang, KernelAnalysis>,
        _eclass: Id,
        subst: &Subst,
    ) -> bool {
        egraph[subst[self.0]].data.bound.is_nonzero()
    }
}

struct IsZero(Var);
impl Condition<KernelLang, KernelAnalysis> for IsZero {
    fn check(
        &self,
        egraph: &mut EGraph<KernelLang, KernelAnalysis>,
        _eclass: Id,
        subst: &Subst,
    ) -> bool {
        egraph[subst[self.0]].data.bound.is_zero()
    }
}

struct ShiftSumInRange {
    j: Var,
    k: Var,
}
impl Condition<KernelLang, KernelAnalysis> for ShiftSumInRange {
    fn check(
        &self,
        egraph: &mut EGraph<KernelLang, KernelAnalysis>,
        _eclass: Id,
        subst: &Subst,
    ) -> bool {
        let bj = egraph[subst[self.j]].data.bound;
        let bk = egraph[subst[self.k]].data.bound;
        bj.is_non_negative() && bk.is_non_negative() && bj.hi.saturating_add(bk.hi) <= 62
    }
}

struct ShiftConstInRange(Var);
impl Condition<KernelLang, KernelAnalysis> for ShiftConstInRange {
    fn check(
        &self,
        egraph: &mut EGraph<KernelLang, KernelAnalysis>,
        _eclass: Id,
        subst: &Subst,
    ) -> bool {
        let bk = egraph[subst[self.0]].data.bound;
        bk.is_non_negative() && bk.hi <= 62
    }
}

struct AllVarsPositive(Vec<Var>);
impl Condition<KernelLang, KernelAnalysis> for AllVarsPositive {
    fn check(
        &self,
        egraph: &mut EGraph<KernelLang, KernelAnalysis>,
        _eclass: Id,
        subst: &Subst,
    ) -> bool {
        self.0.iter().all(|v| {
            subst
                .get(*v)
                .is_some_and(|id| egraph[*id].data.bound.is_positive())
        })
    }
}

struct GuardedApplier<C, A> {
    cond: C,
    inner: A,
}

impl<C, A> Applier<KernelLang, KernelAnalysis> for GuardedApplier<C, A>
where
    C: Condition<KernelLang, KernelAnalysis>,
    A: Applier<KernelLang, KernelAnalysis>,
{
    fn apply_one(
        &self,
        egraph: &mut EGraph<KernelLang, KernelAnalysis>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<KernelLang>>,
        rule_name: egg::Symbol,
    ) -> Vec<Id> {
        if self.cond.check(egraph, eclass, subst) {
            self.inner
                .apply_one(egraph, eclass, subst, searcher_ast, rule_name)
        } else {
            Vec::new()
        }
    }
}

/// Returns the built-in catalog of verified bit-level, Boolean, arithmetic, and branchless rules.
#[must_use]
pub fn builtin_rules() -> Vec<Rewrite<KernelLang, KernelAnalysis>> {
    let mut rules = vec![
        // Commutativity (8)
        rewrite!("comm-add"; "(add ?a ?b)" => "(add ?b ?a)"),
        rewrite!("comm-mul"; "(mul ?a ?b)" => "(mul ?b ?a)"),
        rewrite!("comm-and"; "(and ?a ?b)" => "(and ?b ?a)"),
        rewrite!("comm-or"; "(or ?a ?b)" => "(or ?b ?a)"),
        rewrite!("comm-xor"; "(xor ?a ?b)" => "(xor ?b ?a)"),
        rewrite!("comm-min"; "(min ?a ?b)" => "(min ?b ?a)"),
        rewrite!("comm-max"; "(max ?a ?b)" => "(max ?b ?a)"),
        rewrite!("comm-abs-diff"; "(abs_diff ?a ?b)" => "(abs_diff ?b ?a)"),
        // Associativity (5)
        rewrite!("assoc-add"; "(add (add ?a ?b) ?c)" => "(add ?a (add ?b ?c))"),
        rewrite!("assoc-mul"; "(mul (mul ?a ?b) ?c)" => "(mul ?a (mul ?b ?c))"),
        rewrite!("assoc-and"; "(and (and ?a ?b) ?c)" => "(and ?a (and ?b ?c))"),
        rewrite!("assoc-or"; "(or (or ?a ?b) ?c)" => "(or ?a (or ?b ?c))"),
        rewrite!("assoc-xor"; "(xor (xor ?a ?b) ?c)" => "(xor ?a (xor ?b ?c))"),
        // Factoring & distributivity (2)
        rewrite!("factor-mul-add"; "(add (mul ?a ?b) (mul ?a ?c))" => "(mul ?a (add ?b ?c))"),
        rewrite!("factor-and-or"; "(or (and ?a ?b) (and ?a ?c))" => "(and ?a (or ?b ?c))"),
        // Boolean algebra, involution, absorption, De Morgan (21)
        rewrite!("and-zero"; "(and ?a 0)" => "0"),
        rewrite!("and-all-ones"; "(and ?a -1)" => "?a"),
        rewrite!("and-idem"; "(and ?a ?a)" => "?a"),
        rewrite!("or-zero"; "(or ?a 0)" => "?a"),
        rewrite!("or-all-ones"; "(or ?a -1)" => "-1"),
        rewrite!("or-idem"; "(or ?a ?a)" => "?a"),
        rewrite!("xor-zero"; "(xor ?a 0)" => "?a"),
        rewrite!("xor-self"; "(xor ?a ?a)" => "0"),
        rewrite!("xor-all-ones"; "(xor ?a -1)" => "(not ?a)"),
        rewrite!("not-not"; "(not (not ?a))" => "?a"),
        rewrite!("not-to-sub"; "(not ?a)" => "(sub -1 ?a)"),
        rewrite!("and-not-self"; "(and ?a (not ?a))" => "0"),
        rewrite!("or-not-self"; "(or ?a (not ?a))" => "-1"),
        rewrite!("absorb-and-or"; "(and ?a (or ?a ?b))" => "?a"),
        rewrite!("absorb-or-and"; "(or ?a (and ?a ?b))" => "?a"),
        rewrite!("xor-cancel"; "(xor (xor ?a ?b) ?b)" => "?a"),
        rewrite!("demorgan-not-and"; "(not (and ?a ?b))" => "(or (not ?a) (not ?b))"),
        rewrite!("demorgan-not-and-rev"; "(or (not ?a) (not ?b))" => "(not (and ?a ?b))"),
        rewrite!("demorgan-not-or"; "(not (or ?a ?b))" => "(and (not ?a) (not ?b))"),
        rewrite!("demorgan-not-or-rev"; "(and (not ?a) (not ?b))" => "(not (or ?a ?b))"),
        rewrite!("mux-and-or-not"; "(or (and ?a ?b) (and ?a (not ?b)))" => "?a"),
        // CPython BigInt `and_not` identities (4)
        rewrite!("and-not-to-xor-or"; "(and ?a (not ?b))" => "(xor (or ?a ?b) ?b)"),
        rewrite!("xor-or-to-and-not"; "(xor (or ?a ?b) ?b)" => "(and ?a (not ?b))"),
        rewrite!("xor-or-left-to-and-not"; "(xor ?b (or ?b ?a))" => "(and ?a (not ?b))"),
        rewrite!("and-not-to-xor-and"; "(and ?a (not ?b))" => "(xor ?a (and ?a ?b))"),
        rewrite!("xor-and-to-and-not"; "(xor ?a (and ?a ?b))" => "(and ?a (not ?b))"),
        // LSB & bit-twiddling identities (16)
        rewrite!("clear-lsb-fold"; "(and ?a (sub ?a 1))" => "(clear_lsb ?a)"),
        rewrite!("clear-lsb-unfold"; "(clear_lsb ?a)" => "(and ?a (sub ?a 1))"),
        rewrite!("isolate-lsb-fold"; "(and ?a (sub 0 ?a))" => "(isolate_lsb ?a)"),
        rewrite!("isolate-lsb-unfold"; "(isolate_lsb ?a)" => "(and ?a (sub 0 ?a))"),
        rewrite!("bit-len-isolate-to-idx"; "(bit_len (isolate_lsb ?a))" => "(lsb_index_plus1 ?a)"),
        rewrite!("idx-to-bit-len-isolate"; "(lsb_index_plus1 ?a)" => "(bit_len (isolate_lsb ?a))"),
        rewrite!("xor-clear-lsb"; "(xor ?a (clear_lsb ?a))" => "(isolate_lsb ?a)"),
        rewrite!("sub-isolate-lsb"; "(sub ?a (isolate_lsb ?a))" => "(clear_lsb ?a)"),
        rewrite!("or-clear-isolate"; "(or (clear_lsb ?a) (isolate_lsb ?a))" => "?a"),
        rewrite!("add-clear-isolate"; "(add (clear_lsb ?a) (isolate_lsb ?a))" => "?a"),
        rewrite!("bit-len-zero"; "(bit_len 0)" => "0"),
        rewrite!("popcnt-zero"; "(popcnt 0)" => "0"),
        rewrite!("clear-lsb-zero"; "(clear_lsb 0)" => "0"),
        rewrite!("isolate-lsb-zero"; "(isolate_lsb 0)" => "0"),
        rewrite!("lsb-idx-zero"; "(lsb_index_plus1 0)" => "0"),
        // Arithmetic, shift coalescing, and strength reduction (18)
        rewrite!("add-zero"; "(add ?a 0)" => "?a"),
        rewrite!("sub-zero"; "(sub ?a 0)" => "?a"),
        rewrite!("sub-self"; "(sub ?a ?a)" => "0"),
        rewrite!("neg-to-sub"; "(neg ?a)" => "(sub 0 ?a)"),
        rewrite!("sub-zero-to-neg"; "(sub 0 ?a)" => "(neg ?a)"),
        rewrite!("neg-involutive"; "(neg (neg ?a))" => "?a"),
        rewrite!("neg-neg"; "(sub 0 (sub 0 ?a))" => "?a"),
        rewrite!("add-self-to-shl1"; "(add ?a ?a)" => "(shl ?a 1)"),
        rewrite!("mul-zero"; "(mul ?a 0)" => "0"),
        rewrite!("mul-one"; "(mul ?a 1)" => "?a"),
        rewrite!("mul-2-to-shl"; "(mul ?a 2)" => "(shl ?a 1)"),
        rewrite!("shl-1-to-mul2"; "(shl ?a 1)" => "(mul ?a 2)"),
        rewrite!("mul-4-to-shl"; "(mul ?a 4)" => "(shl ?a 2)"),
        rewrite!("mul-8-to-shl"; "(mul ?a 8)" => "(shl ?a 3)"),
        rewrite!("mul-16-to-shl"; "(mul ?a 16)" => "(shl ?a 4)"),
        rewrite!("div-one"; "(div ?a 1)" => "?a"),
        rewrite!("rem-one"; "(rem ?a 1)" => "0"),
        rewrite!("shl-zero"; "(shl ?a 0)" => "?a"),
        rewrite!("shr-zero"; "(shr ?a 0)" => "?a"),
        // Branchless min/max/abs_diff/select (10)
        rewrite!("min-idem"; "(min ?a ?a)" => "?a"),
        rewrite!("max-idem"; "(max ?a ?a)" => "?a"),
        rewrite!("min-absorb-max"; "(min ?a (max ?a ?b))" => "?a"),
        rewrite!("max-absorb-min"; "(max ?a (min ?a ?b))" => "?a"),
        rewrite!("abs-diff-self"; "(abs_diff ?a ?a)" => "0"),
        rewrite!("abs-diff-to-minmax"; "(abs_diff ?a ?b)" => "(sub (max ?a ?b) (min ?a ?b))"),
        rewrite!("minmax-sum"; "(add (min ?a ?b) (max ?a ?b))" => "(add ?a ?b)"),
        rewrite!("select-zero"; "(select 0 ?t ?f)" => "?f"),
        rewrite!("select-one"; "(select 1 ?t ?f)" => "?t"),
        rewrite!("select-same"; "(select ?c ?t ?t)" => "?t"),
    ];

    // Guarded positive / non-negative / nonzero / shift-range identities.
    rules.push(rewrite!(
        "bit-len-isolate-to-xor";
        "(bit_len (isolate_lsb ?a))" => "(bit_len (xor ?a (sub ?a 1)))"
        if IsPositive("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "bit-len-xor-to-isolate";
        "(bit_len (xor ?a (sub ?a 1)))" => "(bit_len (isolate_lsb ?a))"
        if IsPositive("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "bit-len-and-neg-to-xor";
        "(bit_len (and ?a (sub 0 ?a)))" => "(bit_len (xor ?a (sub ?a 1)))"
        if IsPositive("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "lsb-idx-to-xor-bit-len";
        "(lsb_index_plus1 ?a)" => "(bit_len (xor ?a (sub ?a 1)))"
        if IsPositive("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "tzcnt-to-xor-bit-len";
        "(tzcnt ?a)" => "(sub (bit_len (xor ?a (sub ?a 1))) 1)"
        if IsPositive("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "popcnt-clear-lsb";
        "(popcnt (clear_lsb ?a))" => "(sub (popcnt ?a) 1)"
        if IsPositive("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "popcnt-isolate-lsb";
        "(popcnt (isolate_lsb ?a))" => "1"
        if IsPositive("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "popcnt-pow2";
        "(popcnt (shl 1 ?k))" => "1"
        if ShiftConstInRange("?k".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "div-2-to-shr1";
        "(div ?a 2)" => "(shr ?a 1)"
        if IsNonNegative("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "rem-2-to-and1";
        "(rem ?a 2)" => "(and ?a 1)"
        if IsNonNegative("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "rem-self-nonzero";
        "(rem ?a ?a)" => "0"
        if IsNonZero("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "abs-diff-zero-nonneg";
        "(abs_diff ?a 0)" => "?a"
        if IsNonNegative("?a".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "shl-coalesce";
        "(shl (shl ?a ?j) ?k)" => "(shl ?a (add ?j ?k))"
        if ShiftSumInRange {
            j: "?j".parse().expect("valid var"),
            k: "?k".parse().expect("valid var"),
        }
    ));
    rules.push(rewrite!(
        "shr-coalesce";
        "(shr (shr ?a ?j) ?k)" => "(shr ?a (add ?j ?k))"
        if ShiftSumInRange {
            j: "?j".parse().expect("valid var"),
            k: "?k".parse().expect("valid var"),
        }
    ));
    rules.push(rewrite!(
        "select-cond-nonzero";
        "(select ?c ?t ?f)" => "?t"
        if IsNonZero("?c".parse().expect("valid var"))
    ));
    rules.push(rewrite!(
        "select-cond-zero";
        "(select ?c ?t ?f)" => "?f"
        if IsZero("?c".parse().expect("valid var"))
    ));

    rules
}

/// Validates `rule` over 4,096 deterministic boundary + ChaCha8 valuations and compiles it for `egg`.
pub fn verify_and_compile_rule(
    rule: &CandidateRewriteRule,
    non_negative_inputs: bool,
) -> std::result::Result<Rewrite<KernelLang, KernelAnalysis>, Box<RuleFalsification>> {
    let lhs_pat: Pattern<KernelLang> = rule.lhs.parse().map_err(|err| {
        Box::new(RuleFalsification {
            rule_name: rule.name.clone(),
            bindings: BTreeMap::new(),
            lhs_val: None,
            rhs_val: None,
            reason: format!("invalid lhs pattern: {err}"),
        })
    })?;
    let rhs_pat: Pattern<KernelLang> = rule.rhs.parse().map_err(|err| {
        Box::new(RuleFalsification {
            rule_name: rule.name.clone(),
            bindings: BTreeMap::new(),
            lhs_val: None,
            rhs_val: None,
            reason: format!("invalid rhs pattern: {err}"),
        })
    })?;

    let lhs_vars: BTreeSet<Var> = lhs_pat.vars().into_iter().collect();
    let rhs_vars: BTreeSet<Var> = rhs_pat.vars().into_iter().collect();
    if let Some(unbound) = rhs_vars.difference(&lhs_vars).next() {
        return Err(Box::new(RuleFalsification {
            rule_name: rule.name.clone(),
            bindings: BTreeMap::new(),
            lhs_val: None,
            rhs_val: None,
            reason: format!("rhs references unbound pattern variable {unbound}"),
        }));
    }

    let ordered_vars: Vec<Var> = lhs_vars.into_iter().collect();
    let var_index: BTreeMap<Var, usize> = ordered_vars
        .iter()
        .enumerate()
        .map(|(idx, v)| (*v, idx))
        .collect();
    let lhs_flat = compile_pattern(&lhs_pat.ast, &var_index);
    let rhs_flat = compile_pattern(&rhs_pat.ast, &var_index);
    let mut compiled = CompiledRuleCheck {
        ordered_vars: &ordered_vars,
        lhs_flat: &lhs_flat,
        rhs_flat: &rhs_flat,
        vals: vec![0i64; ordered_vars.len()],
        lhs_buf: vec![None; lhs_flat.len()],
        rhs_buf: vec![None; rhs_flat.len()],
    };
    falsify_compiled(rule, non_negative_inputs, &mut compiled)?;

    if rule.require_positive && !ordered_vars.is_empty() {
        let applier = GuardedApplier {
            cond: AllVarsPositive(ordered_vars),
            inner: rhs_pat,
        };
        Rewrite::new(rule.name.clone(), lhs_pat, applier)
    } else {
        Rewrite::new(rule.name.clone(), lhs_pat, rhs_pat)
    }
    .map_err(|err| {
        Box::new(RuleFalsification {
            rule_name: rule.name.clone(),
            bindings: BTreeMap::new(),
            lhs_val: None,
            rhs_val: None,
            reason: format!("failed to compile rewrite: {err}"),
        })
    })
}

struct CompiledRuleCheck<'a> {
    ordered_vars: &'a [Var],
    lhs_flat: &'a [FlatNode],
    rhs_flat: &'a [FlatNode],
    vals: Vec<i64>,
    lhs_buf: Vec<Option<i128>>,
    rhs_buf: Vec<Option<i128>>,
}

#[derive(Debug, Clone)]
enum FlatNode {
    Const(i128),
    Var(usize),
    Op {
        op: KernelLang,
        children: [usize; 3],
        arity: usize,
    },
}

fn compile_pattern(
    ast: &PatternAst<KernelLang>,
    var_index: &BTreeMap<Var, usize>,
) -> Vec<FlatNode> {
    ast.as_ref()
        .iter()
        .map(|node| match node {
            egg::ENodeOrVar::Var(v) => FlatNode::Var(var_index[v]),
            egg::ENodeOrVar::ENode(enode) => match enode {
                KernelLang::Const(c) => FlatNode::Const(*c),
                _ => {
                    let mut children = [0usize; 3];
                    let mut arity = 0usize;
                    for child in egg::Language::children(enode) {
                        if arity < children.len() {
                            children[arity] = usize::from(*child);
                        }
                        arity += 1;
                    }
                    FlatNode::Op {
                        op: enode.clone(),
                        children,
                        arity,
                    }
                }
            },
        })
        .collect()
}

fn eval_flat(nodes: &[FlatNode], env: &[i64], buf: &mut [Option<i128>]) -> Option<i128> {
    for (idx, node) in nodes.iter().enumerate() {
        buf[idx] = match node {
            FlatNode::Const(c) => Some(*c),
            FlatNode::Var(v) => Some(i128::from(env[*v])),
            FlatNode::Op {
                op,
                children,
                arity,
            } => {
                let mut args = [None; 3];
                for k in 0..*arity {
                    args[k] = buf[children[k]];
                }
                eval_op_i128(op, &args[..*arity])
            }
        };
    }
    buf.last().copied().flatten()
}

fn falsify_compiled(
    rule: &CandidateRewriteRule,
    non_negative_inputs: bool,
    check: &mut CompiledRuleCheck<'_>,
) -> std::result::Result<(), Box<RuleFalsification>> {
    let corners: &[i64] = if rule.require_positive {
        &[
            1, 2, 3, 4, 7, 8, 12, 15, 16, 31, 63, 64, 127, 255, 1024, 65535,
        ]
    } else if non_negative_inputs {
        &[0, 1, 2, 3, 4, 7, 8, 12, 15, 16, 31, 63, 64, 127, 255, 1024]
    } else {
        &[0, 1, -1, 2, -2, 3, -3, 7, -7, 8, -8, 15, -16, 31, 63, -128]
    };
    let mut rng = ChaCha8Rng::seed_from_u64(0x9e37_79b9_7f4a_7c15);
    let corner_trials = if check.ordered_vars.is_empty() {
        1
    } else {
        256.min(FALSIFIER_TRIALS)
    };
    for trial in 0..FALSIFIER_TRIALS {
        if trial == 1 && check.ordered_vars.is_empty() {
            break;
        }
        for (vi, slot) in check.vals.iter_mut().enumerate() {
            if trial < corner_trials {
                let stride = corners.len().pow(vi.min(2) as u32).max(1);
                *slot = corners[(trial / stride) % corners.len()];
            } else if rule.require_positive {
                let r = rng.random::<u32>() as i64;
                *slot = if trial % 4 == 0 {
                    (r % 64) + 1
                } else {
                    (r % 1_000_000) + 1
                };
            } else if non_negative_inputs {
                let r = rng.random::<u32>() as i64;
                *slot = if trial % 4 == 0 {
                    r % 64
                } else {
                    r % 1_000_000
                };
            } else {
                let r = rng.random::<i32>() as i64;
                *slot = if trial % 4 == 0 {
                    r % 64
                } else {
                    r % 1_000_000
                };
            }
        }
        let lv = eval_flat(check.lhs_flat, &check.vals, &mut check.lhs_buf);
        let rv = eval_flat(check.rhs_flat, &check.vals, &mut check.rhs_buf);
        if lv != rv {
            let bindings = check
                .ordered_vars
                .iter()
                .enumerate()
                .map(|(i, v)| (v.to_string(), check.vals[i]))
                .collect();
            return Err(Box::new(RuleFalsification {
                rule_name: rule.name.clone(),
                bindings,
                lhs_val: lv,
                rhs_val: rv,
                reason: format!("falsified at trial {trial}: lhs={lv:?} != rhs={rv:?}"),
            }));
        }
    }
    Ok(())
}
