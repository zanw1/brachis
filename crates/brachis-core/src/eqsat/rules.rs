//! `egglog` schema, Datalog fact/LICM rules, verified built-in rewrite catalog,
//! `rust_rule` constant folding, and 4,096-valuation custom rule falsifier.

use std::collections::{BTreeMap, BTreeSet};

use egglog::prelude::*;
use egglog::{Error as EgglogError, Value};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::eqsat::cost::CostTarget;
use crate::eqsat::ir::{
    KernelLang, bit_length_i128, eval_op_i128, floor_div_i128, floor_mod_i128, tokenize_sexpr_raw,
};

/// Number of deterministic boundary + ChaCha8 valuations checked before admitting a custom rule.
pub const FALSIFIER_TRIALS: usize = 4_096;

/// Default loop-carried variable names seeded for Datalog LICM hoisting.
pub const DEFAULT_LOOP_CARRIED_VARS: &[&str] = &["_acc", "_i", "state"];

/// Luminal-style typed region boundary constructors keeping loops and fusion regions
/// explicit inside the `egglog` e-graph.
pub const LUMINAL_MARKER_CTORS: &[&str] = &[
    "LoopStart",
    "LoopEnd",
    "LoopInput",
    "LoopOutput",
    "FusionStart",
    "FusionEnd",
];

/// Typed identifier for Luminal-style explicit e-graph region boundary markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionMarkerKind {
    LoopStart,
    LoopEnd,
    LoopInput,
    LoopOutput,
    FusionStart,
    FusionEnd,
}

impl RegionMarkerKind {
    /// Returns the matching `egglog` constructor name.
    #[must_use]
    pub const fn egglog_ctor(self) -> &'static str {
        match self {
            Self::LoopStart => "LoopStart",
            Self::LoopEnd => "LoopEnd",
            Self::LoopInput => "LoopInput",
            Self::LoopOutput => "LoopOutput",
            Self::FusionStart => "FusionStart",
            Self::FusionEnd => "FusionEnd",
        }
    }
}

/// Canonical list of all `egglog` constructors forming the `Expr` datatype.
pub const EXPR_CTORS: &[&str] = &[
    "AbsDiff",
    "Add",
    "And",
    "BitLen",
    "ClearLsb",
    "Const",
    "Div",
    "FloorDiv",
    "FloorMod",
    "Gamma",
    "IsolateLsb",
    "Let",
    "Loop",
    "LsbIndexPlus1",
    "Max",
    "Min",
    "Mul",
    "Neg",
    "Not",
    "Or",
    "PackTriple",
    "Popcnt",
    "Rem",
    "Select",
    "Shl",
    "Shr",
    "Sub",
    "Tzcnt",
    "Var",
    "WordPopcnt",
    "WordTzcnt",
    "Xor",
];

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

/// Metadata describing one built-in verified `egglog` rewrite rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltinRuleSpec {
    pub name: String,
    pub lhs: String,
    pub rhs: String,
    pub guard: Option<String>,
    pub egglog_source: String,
}

/// Verified custom rule compiled into an `egglog` S-expression ready for loading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledCustomRule {
    pub name: String,
    pub egglog_source: String,
}

/// Returns the `egglog` datatype, Datalog relation declarations, fact propagation rules,
/// and built-in rewrite ruleset definitions targeting 64-bit native words.
#[must_use]
pub fn build_egglog_program() -> String {
    build_egglog_program_for_target(CostTarget::NativeWord64)
}

/// Returns the `egglog` datatype, Datalog relation declarations, fact propagation rules,
/// and target-sound built-in rewrite ruleset definitions.
#[must_use]
pub fn build_egglog_program_for_target(target: CostTarget) -> String {
    let mut out = String::with_capacity(16_384);
    out.push_str(
        "(datatype Expr
  (Const i64)
  (Var String)
  (And Expr Expr)
  (Or Expr Expr)
  (Xor Expr Expr)
  (Not Expr)
  (Neg Expr)
  (Shl Expr Expr)
  (Shr Expr Expr)
  (Popcnt Expr)
  (Tzcnt Expr)
  (WordPopcnt Expr)
  (WordTzcnt Expr)
  (BitLen Expr)
  (ClearLsb Expr)
  (IsolateLsb Expr)
  (LsbIndexPlus1 Expr)
  (Add Expr Expr)
  (Sub Expr Expr)
  (Mul Expr Expr)
  (Div Expr Expr)
  (Rem Expr Expr)
  (FloorDiv Expr Expr)
  (FloorMod Expr Expr)
  (Min Expr Expr)
  (Max Expr Expr)
  (AbsDiff Expr Expr)
  (Select Expr Expr Expr)
  (PackTriple Expr Expr Expr)
  (Loop Expr Expr Expr)
  (LoopStart String Expr)
  (LoopEnd String Expr)
  (LoopInput String Expr)
  (LoopOutput String Expr)
  (FusionStart String Expr)
  (FusionEnd String Expr)
  (Gamma Expr Expr Expr)
  (Let String Expr Expr))

(relation IsPos (Expr))
(relation IsNonNeg (Expr))
(relation IsNonZero (Expr))
(relation IsZero (Expr))
(relation IsPow2 (Expr))
(relation FreeVar (Expr String))
(relation LoopCarried (Expr String))
(relation InLoopBody (Expr Expr))
(relation InLoopRegion (String Expr))
(relation InFusionRegion (String Expr))
(relation DependsOnLoopVar (Expr Expr))
(relation Hoistable (Expr Expr))
(relation NodeRef (i64 Expr))

(ruleset facts)
(ruleset opt)
(ruleset licm)

(rule ((= e (Const a)) (> a 0)) ((IsPos e) (IsNonNeg e) (IsNonZero e)) :ruleset facts)
(rule ((= e (Const a)) (>= a 0)) ((IsNonNeg e)) :ruleset facts)
(rule ((= e (Const a)) (< a 0)) ((IsNonZero e)) :ruleset facts)
(rule ((= e (Const 0))) ((IsZero e)) :ruleset facts)
(rule ((IsPos e)) ((IsNonNeg e) (IsNonZero e)) :ruleset facts)
(rule ((IsPow2 e)) ((IsPos e) (IsNonNeg e) (IsNonZero e)) :ruleset facts)
(rule ((= e (Shl (Const 1) k)) (= k (Const kv)) (>= kv 0) (<= kv 62)) ((IsPow2 e)) :ruleset facts)

(rule ((= e (Var name))) ((FreeVar e name)) :ruleset facts)
(rule ((= e (Let bname val body)) (FreeVar val v)) ((FreeVar e v)) :ruleset facts)
(rule ((= e (Let bname val body)) (FreeVar body v) (!= v bname)) ((FreeVar e v)) :ruleset facts)
(rule ((= e (LoopStart tag inner))) ((InLoopRegion tag inner)) :ruleset facts)
(rule ((= e (LoopEnd tag inner))) ((InLoopRegion tag inner)) :ruleset facts)
(rule ((= e (LoopInput tag inner))) ((InLoopRegion tag inner)) :ruleset facts)
(rule ((= e (LoopOutput tag inner))) ((InLoopRegion tag inner)) :ruleset facts)
(rule ((= e (FusionStart tag inner))) ((InFusionRegion tag inner)) :ruleset facts)
(rule ((= e (FusionEnd tag inner))) ((InFusionRegion tag inner)) :ruleset facts)
",
    );
    for op in [
        "LoopStart",
        "LoopEnd",
        "LoopInput",
        "LoopOutput",
        "FusionStart",
        "FusionEnd",
    ] {
        out.push_str(&format!(
            "(rule ((= e ({op} tag a)) (FreeVar a v)) ((FreeVar e v)) :ruleset facts)\n\
             (rule ((InLoopRegion r e) (= e ({op} tag a))) ((InLoopRegion r a)) :ruleset facts)\n\
             (rule ((InFusionRegion r e) (= e ({op} tag a))) ((InFusionRegion r a)) :ruleset facts)\n"
        ));
    }
    for op in [
        "Not",
        "Neg",
        "Popcnt",
        "Tzcnt",
        "WordPopcnt",
        "WordTzcnt",
        "BitLen",
        "ClearLsb",
        "IsolateLsb",
        "LsbIndexPlus1",
    ] {
        out.push_str(&format!(
            "(rule ((= e ({op} a)) (FreeVar a v)) ((FreeVar e v)) :ruleset facts)\n"
        ));
    }
    for op in [
        "And", "Or", "Xor", "Shl", "Shr", "Add", "Sub", "Mul", "Div", "Rem", "FloorDiv",
        "FloorMod", "Min", "Max", "AbsDiff",
    ] {
        out.push_str(&format!(
            "(rule ((= e ({op} a b)) (FreeVar a v)) ((FreeVar e v)) :ruleset facts)\n\
             (rule ((= e ({op} a b)) (FreeVar b v)) ((FreeVar e v)) :ruleset facts)\n"
        ));
    }
    for op in ["Select", "PackTriple", "Loop", "Gamma"] {
        out.push_str(&format!(
            "(rule ((= e ({op} a b c)) (FreeVar a v)) ((FreeVar e v)) :ruleset facts)\n\
             (rule ((= e ({op} a b c)) (FreeVar b v)) ((FreeVar e v)) :ruleset facts)\n\
             (rule ((= e ({op} a b c)) (FreeVar c v)) ((FreeVar e v)) :ruleset facts)\n"
        ));
    }
    out.push_str(
        "
(rule ((= lp (Loop init cond body)))
      ((LoopCarried lp \"_acc\") (LoopCarried lp \"_i\") (LoopCarried lp \"state\")
       (InLoopBody lp body))
      :ruleset facts)
(rule ((InLoopBody lp e) (= e (Let bname val body)))
      ((InLoopBody lp val) (InLoopBody lp body))
      :ruleset facts)
(rule ((LoopCarried lp v) (FreeVar e v))
      ((DependsOnLoopVar lp e))
      :ruleset facts)
",
    );
    for op in [
        "LoopStart",
        "LoopEnd",
        "LoopInput",
        "LoopOutput",
        "FusionStart",
        "FusionEnd",
    ] {
        out.push_str(&format!(
            "(rule ((InLoopBody lp e) (= e ({op} tag a))) ((InLoopBody lp a)) :ruleset facts)\n"
        ));
    }
    for op in [
        "Not",
        "Neg",
        "Popcnt",
        "Tzcnt",
        "WordPopcnt",
        "WordTzcnt",
        "BitLen",
        "ClearLsb",
        "IsolateLsb",
        "LsbIndexPlus1",
    ] {
        out.push_str(&format!(
            "(rule ((InLoopBody lp e) (= e ({op} a))) ((InLoopBody lp a)) :ruleset facts)\n"
        ));
    }
    for op in [
        "And", "Or", "Xor", "Shl", "Shr", "Add", "Sub", "Mul", "Div", "Rem", "FloorDiv",
        "FloorMod", "Min", "Max", "AbsDiff",
    ] {
        out.push_str(&format!(
            "(rule ((InLoopBody lp e) (= e ({op} a b))) ((InLoopBody lp a) (InLoopBody lp b)) :ruleset facts)\n"
        ));
    }
    for op in ["Select", "PackTriple", "Gamma"] {
        out.push_str(&format!(
            "(rule ((InLoopBody lp e) (= e ({op} a b c))) ((InLoopBody lp a) (InLoopBody lp b) (InLoopBody lp c)) :ruleset facts)\n"
        ));
    }
    for spec in builtin_rules_for_target(target) {
        out.push_str(&spec.egglog_source);
        out.push('\n');
    }
    out
}

/// Registers safe checked-`i64` constant-folding `rust_rule`s under the `const_fold` ruleset.
pub fn install_const_fold_rules(eg: &mut EGraph) -> Result<(), EgglogError> {
    add_ruleset(eg, "const_fold")?;
    let expr_sort = eg
        .get_sort_by_name("Expr")
        .expect("Expr datatype registered before const_fold rules")
        .clone();

    macro_rules! bin_fold {
        ($name:literal, $ctor:ident, $op:expr) => {{
            let es = expr_sort.clone();
            rust_rule(
                eg,
                $name,
                "const_fold",
                vars![e: (es.clone()), l: (es.clone()), r: es, a: i64, b: i64],
                facts![(= e ($ctor l r)) (= l (Const a)) (= r (Const b))],
                move |mut ctx, vals| {
                    let [e, _l, _r, a, b] = vals else {
                        return Some(());
                    };
                    let av = ctx.value_to_base::<i64>(*a);
                    let bv = ctx.value_to_base::<i64>(*b);
                    if let Some(res) = $op(av, bv)
                        && let Ok(folded) = ctx.add("Const", res)
                        && let Err(err) = ctx.union(*e, folded)
                    {
                        tracing::debug!(?err, rule = $name, "egglog const_fold union skipped");
                    }
                    Some(())
                },
            )?;
        }};
    }

    macro_rules! unary_fold {
        ($name:literal, $ctor:ident, $op:expr) => {{
            let es = expr_sort.clone();
            rust_rule(
                eg,
                $name,
                "const_fold",
                vars![e: (es.clone()), x: es, a: i64],
                facts![(= e ($ctor x)) (= x (Const a))],
                move |mut ctx, vals| {
                    let [e, _x, a] = vals else {
                        return Some(());
                    };
                    let av = ctx.value_to_base::<i64>(*a);
                    if let Some(res) = $op(av)
                        && let Ok(folded) = ctx.add("Const", res)
                        && let Err(err) = ctx.union(*e, folded)
                    {
                        tracing::debug!(?err, rule = $name, "egglog const_fold union skipped");
                    }
                    Some(())
                },
            )?;
        }};
    }

    bin_fold!("fold_add", Add, |a: i64, b: i64| a.checked_add(b));
    bin_fold!("fold_sub", Sub, |a: i64, b: i64| a.checked_sub(b));
    bin_fold!("fold_mul", Mul, |a: i64, b: i64| a.checked_mul(b));
    bin_fold!("fold_div", Div, |a: i64, b: i64| {
        if b == 0 { None } else { a.checked_div(b) }
    });
    bin_fold!("fold_rem", Rem, |a: i64, b: i64| {
        if b == 0 { None } else { a.checked_rem(b) }
    });
    bin_fold!("fold_floordiv", FloorDiv, |a: i64, b: i64| {
        floor_div_i128(i128::from(a), i128::from(b)).and_then(|v| i64::try_from(v).ok())
    });
    bin_fold!("fold_floormod", FloorMod, |a: i64, b: i64| {
        floor_mod_i128(i128::from(a), i128::from(b)).and_then(|v| i64::try_from(v).ok())
    });
    bin_fold!("fold_and", And, |a: i64, b: i64| Some(a & b));
    bin_fold!("fold_or", Or, |a: i64, b: i64| Some(a | b));
    bin_fold!("fold_xor", Xor, |a: i64, b: i64| Some(a ^ b));
    bin_fold!("fold_shl", Shl, |a: i64, b: i64| {
        if !(0..=62).contains(&b) {
            None
        } else {
            a.checked_shl(b as u32)
        }
    });
    bin_fold!("fold_shr", Shr, |a: i64, b: i64| {
        if !(0..=62).contains(&b) {
            None
        } else {
            Some(a >> (b as u32))
        }
    });
    bin_fold!("fold_min", Min, |a: i64, b: i64| Some(a.min(b)));
    bin_fold!("fold_max", Max, |a: i64, b: i64| Some(a.max(b)));
    bin_fold!("fold_abs_diff", AbsDiff, |a: i64, b: i64| {
        a.checked_sub(b).and_then(i64::checked_abs)
    });

    unary_fold!("fold_not", Not, |a: i64| Some(!a));
    unary_fold!("fold_neg", Neg, |a: i64| a.checked_neg());
    unary_fold!("fold_popcnt", Popcnt, |a: i64| {
        (a >= 0).then_some(a.count_ones() as i64)
    });
    unary_fold!("fold_tzcnt", Tzcnt, |a: i64| {
        (a != 0).then_some(a.trailing_zeros() as i64)
    });
    unary_fold!("fold_word_popcnt", WordPopcnt, |a: i64| {
        Some((a as u64).count_ones() as i64)
    });
    unary_fold!("fold_word_tzcnt", WordTzcnt, |a: i64| {
        Some((a as u64).trailing_zeros() as i64)
    });
    unary_fold!("fold_bit_len", BitLen, |a: i64| {
        i64::try_from(bit_length_i128(i128::from(a))).ok()
    });
    unary_fold!("fold_clear_lsb", ClearLsb, |a: i64| {
        a.checked_sub(1).map(|m| a & m)
    });
    unary_fold!("fold_isolate_lsb", IsolateLsb, |a: i64| {
        a.checked_neg().map(|n| a & n)
    });
    unary_fold!("fold_lsb_idx", LsbIndexPlus1, |a: i64| {
        Some(if a == 0 {
            0
        } else {
            (a.trailing_zeros() as i64) + 1
        })
    });

    let es = expr_sort.clone();
    rust_rule(
        eg,
        "fold_pack_triple",
        "const_fold",
        vars![e: (es.clone()), w_e: (es.clone()), u_e: (es.clone()), v_e: es, w: i64, u: i64, v: i64],
        facts![
            (= e (PackTriple w_e u_e v_e))
            (= w_e (Const w))
            (= u_e (Const u))
            (= v_e (Const v))
        ],
        move |mut ctx, vals| {
            let [e, _we, _ue, _ve, w, u, v] = vals else {
                return Some(());
            };
            let wv = ctx.value_to_base::<i64>(*w);
            let uv = ctx.value_to_base::<i64>(*u);
            let vv = ctx.value_to_base::<i64>(*v);
            if let (Some(sw), Some(su)) = (wv.checked_shl(28), uv.checked_shl(14))
                && let Ok(folded) = ctx.add("Const", sw | su | vv)
                && let Err(err) = ctx.union(*e, folded)
            {
                tracing::debug!(?err, rule = "fold_pack_triple", "egglog union skipped");
            }
            Some(())
        },
    )?;

    let es = expr_sort;
    rust_rule(
        eg,
        "fold_gamma_select",
        "const_fold",
        vars![e: (es.clone()), p_e: (es.clone()), t_e: (es.clone()), f_e: es, p: i64],
        facts![(= e (Gamma p_e t_e f_e)) (= p_e (Const p))],
        move |mut ctx, vals| {
            let [e, _pe, t_e, f_e, p] = vals else {
                return Some(());
            };
            let target = if ctx.value_to_base::<i64>(*p) != 0 {
                *t_e
            } else {
                *f_e
            };
            if let Err(err) = ctx.union(*e, target) {
                tracing::debug!(?err, rule = "fold_gamma_select", "egglog union skipped");
            }
            Some(())
        },
    )?;
    Ok(())
}

/// Returns the built-in catalog of verified bit-level, Boolean, arithmetic, packing,
/// and RVSDG `egglog` rewrite rules targeting 64-bit native words.
#[must_use]
pub fn builtin_rules() -> Vec<BuiltinRuleSpec> {
    builtin_rules_for_target(CostTarget::NativeWord64)
}

/// Returns the built-in catalog of verified `egglog` rewrite rules that are sound for `target`.
/// The 64-bit word-to-arbitrary-precision bridge rules (`word_popcnt`/`word_tzcnt` <->
/// `popcnt`/`tzcnt`) are emitted only for [`CostTarget::NativeWord64`].
#[must_use]
pub fn builtin_rules_for_target(target: CostTarget) -> Vec<BuiltinRuleSpec> {
    let rw = |name: &str, lhs: &str, rhs: &str| BuiltinRuleSpec {
        name: name.to_owned(),
        lhs: lhs.to_owned(),
        rhs: rhs.to_owned(),
        guard: None,
        egglog_source: format!("(rewrite {lhs} {rhs} :ruleset opt)"),
    };
    let rwg = |name: &str, lhs: &str, rhs: &str, guard: &str| BuiltinRuleSpec {
        name: name.to_owned(),
        lhs: lhs.to_owned(),
        rhs: rhs.to_owned(),
        guard: Some(guard.to_owned()),
        egglog_source: format!("(rewrite {lhs} {rhs} :when ({guard}) :ruleset opt)"),
    };

    let mut rules = vec![
        // Commutativity (8)
        rw("comm-add", "(Add a b)", "(Add b a)"),
        rw("comm-mul", "(Mul a b)", "(Mul b a)"),
        rw("comm-and", "(And a b)", "(And b a)"),
        rw("comm-or", "(Or a b)", "(Or b a)"),
        rw("comm-xor", "(Xor a b)", "(Xor b a)"),
        rw("comm-min", "(Min a b)", "(Min b a)"),
        rw("comm-max", "(Max a b)", "(Max b a)"),
        rw("comm-abs-diff", "(AbsDiff a b)", "(AbsDiff b a)"),
        // Associativity (5)
        rw("assoc-add", "(Add (Add a b) c)", "(Add a (Add b c))"),
        rw("assoc-mul", "(Mul (Mul a b) c)", "(Mul a (Mul b c))"),
        rw("assoc-and", "(And (And a b) c)", "(And a (And b c))"),
        rw("assoc-or", "(Or (Or a b) c)", "(Or a (Or b c))"),
        rw("assoc-xor", "(Xor (Xor a b) c)", "(Xor a (Xor b c))"),
        // Factoring (2)
        rw(
            "factor-mul-add",
            "(Add (Mul a b) (Mul a c))",
            "(Mul a (Add b c))",
        ),
        rw(
            "factor-and-or",
            "(Or (And a b) (And a c))",
            "(And a (Or b c))",
        ),
        // Boolean algebra, involution, absorption, De Morgan (21)
        rw("and-zero", "(And a (Const 0))", "(Const 0)"),
        rw("and-all-ones", "(And a (Const -1))", "a"),
        rw("and-idem", "(And a a)", "a"),
        rw("or-zero", "(Or a (Const 0))", "a"),
        rw("or-all-ones", "(Or a (Const -1))", "(Const -1)"),
        rw("or-idem", "(Or a a)", "a"),
        rw("xor-zero", "(Xor a (Const 0))", "a"),
        rw("xor-self", "(Xor a a)", "(Const 0)"),
        rw("xor-all-ones", "(Xor a (Const -1))", "(Not a)"),
        rw("not-not", "(Not (Not a))", "a"),
        rw("and-not-self", "(And a (Not a))", "(Const 0)"),
        rw("or-not-self", "(Or a (Not a))", "(Const -1)"),
        rw("absorb-and-or", "(And a (Or a b))", "a"),
        rw("absorb-or-and", "(Or a (And a b))", "a"),
        rw("xor-cancel", "(Xor (Xor a b) b)", "a"),
        rw(
            "demorgan-not-and",
            "(Not (And a b))",
            "(Or (Not a) (Not b))",
        ),
        rw(
            "demorgan-not-and-rev",
            "(Or (Not a) (Not b))",
            "(Not (And a b))",
        ),
        rw("demorgan-not-or", "(Not (Or a b))", "(And (Not a) (Not b))"),
        rw(
            "demorgan-not-or-rev",
            "(And (Not a) (Not b))",
            "(Not (Or a b))",
        ),
        rw("mux-and-or-not", "(Or (And a b) (And a (Not b)))", "a"),
        // CPython BigInt `and_not` identities (5)
        rw("and-not-to-xor-or", "(And a (Not b))", "(Xor (Or a b) b)"),
        rw("xor-or-to-and-not", "(Xor (Or a b) b)", "(And a (Not b))"),
        rw(
            "xor-or-left-to-and-not",
            "(Xor b (Or b a))",
            "(And a (Not b))",
        ),
        rw("and-not-to-xor-and", "(And a (Not b))", "(Xor a (And a b))"),
        rw("xor-and-to-and-not", "(Xor a (And a b))", "(And a (Not b))"),
        // LSB & bit-twiddling identities (15)
        rw(
            "clear-lsb-fold",
            "(And a (Sub a (Const 1)))",
            "(ClearLsb a)",
        ),
        rw(
            "clear-lsb-unfold",
            "(ClearLsb a)",
            "(And a (Sub a (Const 1)))",
        ),
        rw(
            "isolate-lsb-fold",
            "(And a (Sub (Const 0) a))",
            "(IsolateLsb a)",
        ),
        rw(
            "isolate-lsb-unfold",
            "(IsolateLsb a)",
            "(And a (Sub (Const 0) a))",
        ),
        rw(
            "bit-len-isolate-to-idx",
            "(BitLen (IsolateLsb a))",
            "(LsbIndexPlus1 a)",
        ),
        rw(
            "idx-to-bit-len-isolate",
            "(LsbIndexPlus1 a)",
            "(BitLen (IsolateLsb a))",
        ),
        rw("xor-clear-lsb", "(Xor a (ClearLsb a))", "(IsolateLsb a)"),
        rw("sub-isolate-lsb", "(Sub a (IsolateLsb a))", "(ClearLsb a)"),
        rw("or-clear-isolate", "(Or (ClearLsb a) (IsolateLsb a))", "a"),
        rw(
            "add-clear-isolate",
            "(Add (ClearLsb a) (IsolateLsb a))",
            "a",
        ),
        rw("bit-len-zero", "(BitLen (Const 0))", "(Const 0)"),
        rw("popcnt-zero", "(Popcnt (Const 0))", "(Const 0)"),
        rw("word-popcnt-zero", "(WordPopcnt (Const 0))", "(Const 0)"),
        rw("word-tzcnt-zero", "(WordTzcnt (Const 0))", "(Const 64)"),
        rw("clear-lsb-zero", "(ClearLsb (Const 0))", "(Const 0)"),
        rw("isolate-lsb-zero", "(IsolateLsb (Const 0))", "(Const 0)"),
        rw("lsb-idx-zero", "(LsbIndexPlus1 (Const 0))", "(Const 0)"),
        // Arithmetic, shift, and strength reduction (19)
        rw("add-zero", "(Add a (Const 0))", "a"),
        rw("sub-zero", "(Sub a (Const 0))", "a"),
        rw("sub-self", "(Sub a a)", "(Const 0)"),
        rw("neg-to-sub", "(Neg a)", "(Sub (Const 0) a)"),
        rw("sub-zero-to-neg", "(Sub (Const 0) a)", "(Neg a)"),
        rw("neg-involutive", "(Neg (Neg a))", "a"),
        rw("neg-neg", "(Sub (Const 0) (Sub (Const 0) a))", "a"),
        rw("add-self-to-shl1", "(Add a a)", "(Shl a (Const 1))"),
        rw("mul-zero", "(Mul a (Const 0))", "(Const 0)"),
        rw("mul-one", "(Mul a (Const 1))", "a"),
        rw("mul-2-to-shl", "(Mul a (Const 2))", "(Shl a (Const 1))"),
        rw("shl-1-to-mul2", "(Shl a (Const 1))", "(Mul a (Const 2))"),
        rw("mul-4-to-shl", "(Mul a (Const 4))", "(Shl a (Const 2))"),
        rw("mul-8-to-shl", "(Mul a (Const 8))", "(Shl a (Const 3))"),
        rw("mul-16-to-shl", "(Mul a (Const 16))", "(Shl a (Const 4))"),
        rw("div-one", "(Div a (Const 1))", "a"),
        rw("rem-one", "(Rem a (Const 1))", "(Const 0)"),
        rw("floordiv-one", "(FloorDiv a (Const 1))", "a"),
        rw("floormod-one", "(FloorMod a (Const 1))", "(Const 0)"),
        rw("shl-zero", "(Shl a (Const 0))", "a"),
        rw("shr-zero", "(Shr a (Const 0))", "a"),
        // Branchless min/max/abs_diff/select/gamma (13)
        rw("min-idem", "(Min a a)", "a"),
        rw("max-idem", "(Max a a)", "a"),
        rw("min-absorb-max", "(Min a (Max a b))", "a"),
        rw("max-absorb-min", "(Max a (Min a b))", "a"),
        rw("abs-diff-self", "(AbsDiff a a)", "(Const 0)"),
        rwg(
            "abs-diff-to-minmax",
            "(AbsDiff a b)",
            "(Sub (Max a b) (Min a b))",
            "(IsNonNeg a) (IsNonNeg b)",
        ),
        rw("minmax-sum", "(Add (Min a b) (Max a b))", "(Add a b)"),
        rw("select-zero", "(Select (Const 0) t f)", "f"),
        rw("select-one", "(Select (Const 1) t f)", "t"),
        rw("select-same", "(Select c t t)", "t"),
        rw("gamma-zero", "(Gamma (Const 0) t f)", "f"),
        rw("gamma-one", "(Gamma (Const 1) t f)", "t"),
        rw("gamma-same", "(Gamma c t t)", "t"),
        // 64-bit packed sort key rules (CPython `unsafe_long_compare` fast path) (2)
        rw(
            "pack-triple-fold",
            "(Or (Or (Shl w (Const 28)) (Shl u (Const 14))) v)",
            "(PackTriple w u v)",
        ),
        rw(
            "pack-triple-fold-rhs",
            "(Or v (Or (Shl w (Const 28)) (Shl u (Const 14))))",
            "(PackTriple w u v)",
        ),
        // Guarded positive / non-negative / nonzero / shift-range identities (16)
        rwg(
            "bit-len-isolate-to-xor",
            "(BitLen (IsolateLsb a))",
            "(BitLen (Xor a (Sub a (Const 1))))",
            "(IsPos a)",
        ),
        rwg(
            "bit-len-xor-to-isolate",
            "(BitLen (Xor a (Sub a (Const 1))))",
            "(BitLen (IsolateLsb a))",
            "(IsPos a)",
        ),
        rwg(
            "bit-len-and-neg-to-xor",
            "(BitLen (And a (Sub (Const 0) a)))",
            "(BitLen (Xor a (Sub a (Const 1))))",
            "(IsPos a)",
        ),
        rwg(
            "lsb-idx-to-xor-bit-len",
            "(LsbIndexPlus1 a)",
            "(BitLen (Xor a (Sub a (Const 1))))",
            "(IsPos a)",
        ),
        rwg(
            "tzcnt-to-xor-bit-len",
            "(Tzcnt a)",
            "(Sub (BitLen (Xor a (Sub a (Const 1)))) (Const 1))",
            "(IsPos a)",
        ),
        rwg(
            "popcnt-clear-lsb",
            "(Popcnt (ClearLsb a))",
            "(Sub (Popcnt a) (Const 1))",
            "(IsPos a)",
        ),
        rwg(
            "popcnt-isolate-lsb",
            "(Popcnt (IsolateLsb a))",
            "(Const 1)",
            "(IsPos a)",
        ),
        rwg(
            "popcnt-pow2",
            "(Popcnt (Shl (Const 1) k))",
            "(Const 1)",
            "(= k (Const kv)) (>= kv 0) (<= kv 62)",
        ),
        rwg(
            "div-2-to-shr1",
            "(Div a (Const 2))",
            "(Shr a (Const 1))",
            "(IsNonNeg a)",
        ),
        rwg(
            "div-4-to-shr2",
            "(Div a (Const 4))",
            "(Shr a (Const 2))",
            "(IsNonNeg a)",
        ),
        rwg(
            "div-8-to-shr3",
            "(Div a (Const 8))",
            "(Shr a (Const 3))",
            "(IsNonNeg a)",
        ),
        rwg(
            "rem-2-to-and1",
            "(Rem a (Const 2))",
            "(And a (Const 1))",
            "(IsNonNeg a)",
        ),
        rwg(
            "rem-4-to-and3",
            "(Rem a (Const 4))",
            "(And a (Const 3))",
            "(IsNonNeg a)",
        ),
        rwg(
            "rem-8-to-and7",
            "(Rem a (Const 8))",
            "(And a (Const 7))",
            "(IsNonNeg a)",
        ),
        rwg(
            "floordiv-2-to-shr1",
            "(FloorDiv a (Const 2))",
            "(Shr a (Const 1))",
            "(IsNonNeg a)",
        ),
        rwg(
            "floordiv-4-to-shr2",
            "(FloorDiv a (Const 4))",
            "(Shr a (Const 2))",
            "(IsNonNeg a)",
        ),
        rwg(
            "floordiv-8-to-shr3",
            "(FloorDiv a (Const 8))",
            "(Shr a (Const 3))",
            "(IsNonNeg a)",
        ),
        rwg(
            "floormod-2-to-and1",
            "(FloorMod a (Const 2))",
            "(And a (Const 1))",
            "(IsNonNeg a)",
        ),
        rwg(
            "floormod-4-to-and3",
            "(FloorMod a (Const 4))",
            "(And a (Const 3))",
            "(IsNonNeg a)",
        ),
        rwg(
            "floormod-8-to-and7",
            "(FloorMod a (Const 8))",
            "(And a (Const 7))",
            "(IsNonNeg a)",
        ),
        rwg(
            "rem-pow2-to-and",
            "(Rem a p)",
            "(And a (Sub p (Const 1)))",
            "(IsNonNeg a) (IsPow2 p)",
        ),
        rwg(
            "floormod-pow2-to-and",
            "(FloorMod a p)",
            "(And a (Sub p (Const 1)))",
            "(IsNonNeg a) (IsPow2 p)",
        ),
        rwg("popcnt-is-pow2", "(Popcnt p)", "(Const 1)", "(IsPow2 p)"),
        rwg(
            "clear-lsb-is-pow2",
            "(ClearLsb p)",
            "(Const 0)",
            "(IsPow2 p)",
        ),
        rwg("isolate-lsb-is-pow2", "(IsolateLsb p)", "p", "(IsPow2 p)"),
        rwg(
            "rem-self-nonzero",
            "(Rem a a)",
            "(Const 0)",
            "(IsNonZero a)",
        ),
        rwg(
            "floormod-self-nonzero",
            "(FloorMod a a)",
            "(Const 0)",
            "(IsNonZero a)",
        ),
        rwg(
            "floordiv-to-div-nonneg",
            "(FloorDiv a b)",
            "(Div a b)",
            "(IsNonNeg a) (IsPos b)",
        ),
        rwg(
            "div-to-floordiv-nonneg",
            "(Div a b)",
            "(FloorDiv a b)",
            "(IsNonNeg a) (IsPos b)",
        ),
        rwg(
            "floormod-to-rem-nonneg",
            "(FloorMod a b)",
            "(Rem a b)",
            "(IsNonNeg a) (IsPos b)",
        ),
        rwg(
            "rem-to-floormod-nonneg",
            "(Rem a b)",
            "(FloorMod a b)",
            "(IsNonNeg a) (IsPos b)",
        ),
        rwg(
            "abs-diff-zero-nonneg",
            "(AbsDiff a (Const 0))",
            "a",
            "(IsNonNeg a)",
        ),
        rwg(
            "shl-coalesce",
            "(Shl (Shl a j) k)",
            "(Shl a (Add j k))",
            "(= j (Const jv)) (= k (Const kv)) (>= jv 0) (>= kv 0) (= jvk (+ jv kv)) (<= jvk 62)",
        ),
        rwg(
            "shr-coalesce",
            "(Shr (Shr a j) k)",
            "(Shr a (Add j k))",
            "(= j (Const jv)) (= k (Const kv)) (>= jv 0) (>= kv 0) (= jvk (+ jv kv)) (<= jvk 62)",
        ),
        rwg(
            "shr-shl-cancel-nonneg",
            "(Shr (Shl a k) k)",
            "a",
            "(IsNonNeg a) (= k (Const kv)) (>= kv 0) (<= kv 62)",
        ),
        rwg(
            "div-shl-8-cancel-nonneg",
            "(Div (Shl a (Const 3)) (Const 8))",
            "a",
            "(IsNonNeg a)",
        ),
        rwg(
            "floordiv-shl-8-cancel-nonneg",
            "(FloorDiv (Shl a (Const 3)) (Const 8))",
            "a",
            "(IsNonNeg a)",
        ),
        rwg(
            "div-shl-4-cancel-nonneg",
            "(Div (Shl a (Const 2)) (Const 4))",
            "a",
            "(IsNonNeg a)",
        ),
        rwg(
            "floordiv-shl-4-cancel-nonneg",
            "(FloorDiv (Shl a (Const 2)) (Const 4))",
            "a",
            "(IsNonNeg a)",
        ),
        rwg(
            "div-shl-2-cancel-nonneg",
            "(Div (Shl a (Const 1)) (Const 2))",
            "a",
            "(IsNonNeg a)",
        ),
        rwg(
            "floordiv-shl-2-cancel-nonneg",
            "(FloorDiv (Shl a (Const 1)) (Const 2))",
            "a",
            "(IsNonNeg a)",
        ),
        rwg(
            "select-cond-nonzero",
            "(Select c t f)",
            "t",
            "(IsNonZero c)",
        ),
        rwg("select-cond-zero", "(Select c t f)", "f", "(IsZero c)"),
    ];
    if target == CostTarget::NativeWord64 {
        // Two's-complement `~a == -1 - a` is useful on native 64-bit algebraic passes,
        // but harmful on CPython where unary `~a` (`UNARY_INVERT`) is faster than `-1 - a`.
        rules.push(rw("not-to-sub", "(Not a)", "(Sub (Const -1) a)"));
        rules.push(rwg(
            "word-popcnt-to-popcnt-nonneg",
            "(WordPopcnt a)",
            "(Popcnt a)",
            "(IsNonNeg a)",
        ));
        rules.push(rwg(
            "popcnt-to-word-popcnt-nonneg",
            "(Popcnt a)",
            "(WordPopcnt a)",
            "(IsNonNeg a)",
        ));
        rules.push(rwg(
            "word-tzcnt-to-tzcnt-pos",
            "(WordTzcnt a)",
            "(Tzcnt a)",
            "(IsPos a)",
        ));
        rules.push(rwg(
            "tzcnt-to-word-tzcnt-pos",
            "(Tzcnt a)",
            "(WordTzcnt a)",
            "(IsPos a)",
        ));
    } else {
        // In Python arbitrary-precision two's-complement arithmetic, `(x << k) // (1 << k) == x`
        // holds unconditionally for both negative and non-negative integers.
        rules.push(rw(
            "floordiv-shl-2-cancel-bigint",
            "(FloorDiv (Shl a (Const 1)) (Const 2))",
            "a",
        ));
        rules.push(rw(
            "floordiv-shl-4-cancel-bigint",
            "(FloorDiv (Shl a (Const 2)) (Const 4))",
            "a",
        ));
        rules.push(rw(
            "floordiv-shl-8-cancel-bigint",
            "(FloorDiv (Shl a (Const 3)) (Const 8))",
            "a",
        ));
    }
    rules
}

/// Validates `rule` over 4,096 deterministic boundary + ChaCha8 valuations and compiles it into
/// an `egglog` rule under ruleset `opt`.
pub fn verify_and_compile_rule(
    rule: &CandidateRewriteRule,
    non_negative_inputs: bool,
) -> Result<CompiledCustomRule, Box<RuleFalsification>> {
    let empty = BTreeSet::new();
    verify_and_compile_rule_with_positive_vars(rule, non_negative_inputs, &empty)
}

/// Validates `rule` while restricting `require_positive` guards to variables named in
/// `positive_vars` (or all free variables when `positive_vars` is empty).
pub fn verify_and_compile_rule_with_positive_vars(
    rule: &CandidateRewriteRule,
    non_negative_inputs: bool,
    positive_vars: &BTreeSet<String>,
) -> Result<CompiledCustomRule, Box<RuleFalsification>> {
    let fail = |reason: String| {
        Box::new(RuleFalsification {
            rule_name: rule.name.clone(),
            bindings: BTreeMap::new(),
            lhs_val: None,
            rhs_val: None,
            reason,
        })
    };
    let lhs = parse_pattern(&rule.lhs).map_err(|e| fail(format!("invalid lhs pattern: {e}")))?;
    let rhs = parse_pattern(&rule.rhs).map_err(|e| fail(format!("invalid rhs pattern: {e}")))?;
    if pattern_has_loop(&lhs) || pattern_has_loop(&rhs) {
        return Err(fail(
            "loop regions are not falsifiable via stateless valuations".to_owned(),
        ));
    }
    let mut lhs_vars = BTreeSet::new();
    let mut rhs_vars = BTreeSet::new();
    let mut bound = BTreeSet::new();
    collect_pattern_vars(&lhs, &mut bound, &mut lhs_vars);
    bound.clear();
    collect_pattern_vars(&rhs, &mut bound, &mut rhs_vars);
    if let Some(unbound) = rhs_vars.difference(&lhs_vars).next() {
        return Err(fail(format!(
            "rhs references unbound pattern variable {unbound}"
        )));
    }
    let ordered_vars: Vec<String> = lhs_vars.into_iter().collect();
    let any_matched = !positive_vars.is_empty()
        && ordered_vars
            .iter()
            .any(|v| positive_vars.contains(v.strip_prefix('?').unwrap_or(v)));
    let pos_flags: Vec<bool> = ordered_vars
        .iter()
        .map(|v| {
            rule.require_positive
                && (positive_vars.is_empty()
                    || positive_vars.contains(v.strip_prefix('?').unwrap_or(v))
                    || (!any_matched && v.starts_with('?')))
        })
        .collect();
    let req = FalsifyRequest {
        rule,
        lhs: &lhs,
        rhs: &rhs,
        ordered_vars: &ordered_vars,
        pos_flags: &pos_flags,
        non_negative_inputs,
    };
    falsify_pattern_rule(&req)?;

    let lhs_egg = pattern_to_egglog(&lhs).map_err(fail)?;
    let rhs_egg = pattern_to_egglog(&rhs).map_err(fail)?;
    let mut guards: Vec<String> = Vec::new();
    for (v, &is_pos) in ordered_vars.iter().zip(&pos_flags) {
        if is_pos {
            guards.push(format_positive_guard(v));
        } else if non_negative_inputs {
            guards.push(format_nonneg_guard(v));
        }
    }
    let egglog_source = if !guards.is_empty() {
        format!(
            "(rewrite {lhs_egg} {rhs_egg} :when ({}) :ruleset opt)",
            guards.join(" ")
        )
    } else {
        format!("(rewrite {lhs_egg} {rhs_egg} :ruleset opt)")
    };
    Ok(CompiledCustomRule {
        name: rule.name.clone(),
        egglog_source,
    })
}

/// Checks whether a `Value` is a member of `DependsOnLoopVar` for `lp`.
pub(crate) fn value_to_string(egraph: &EGraph, val: Value) -> String {
    egraph.value_to_base::<egglog::sort::S>(val).0
}

#[derive(Debug, Clone)]
enum PatNode {
    Const(i128),
    PatVar(String),
    SymVar(String),
    Let {
        name: String,
        val: Box<PatNode>,
        body: Box<PatNode>,
    },
    Call {
        op: KernelLang,
        args: Vec<PatNode>,
    },
}

fn parse_pattern(input: &str) -> Result<PatNode, String> {
    let tokens = tokenize_sexpr_raw(input)?;
    let mut pos = 0usize;
    let node = parse_pattern_node(&tokens, &mut pos)?;
    if pos != tokens.len() {
        return Err(format!("unexpected trailing token {:?}", tokens[pos]));
    }
    Ok(node)
}

fn parse_pattern_node(tokens: &[String], pos: &mut usize) -> Result<PatNode, String> {
    let Some(tok) = tokens.get(*pos) else {
        return Err("unexpected end of pattern".to_owned());
    };
    if tok == ")" {
        return Err("unexpected ')'".to_owned());
    }
    if tok != "(" {
        *pos += 1;
        return if let Ok(v) = tok.parse::<i128>() {
            Ok(PatNode::Const(v))
        } else if tok.starts_with('?') && tok.len() > 1 {
            Ok(PatNode::PatVar(tok.clone()))
        } else {
            Ok(PatNode::SymVar(tok.clone()))
        };
    }
    *pos += 1;
    let Some(head) = tokens.get(*pos).cloned() else {
        return Err("missing operator after '('".to_owned());
    };
    *pos += 1;
    if head == "let" {
        let Some(name) = tokens.get(*pos).cloned() else {
            return Err("missing let binder".to_owned());
        };
        *pos += 1;
        let val = Box::new(parse_pattern_node(tokens, pos)?);
        let body = Box::new(parse_pattern_node(tokens, pos)?);
        if tokens.get(*pos).map(String::as_str) != Some(")") {
            return Err("missing ')' closing let".to_owned());
        }
        *pos += 1;
        return Ok(PatNode::Let { name, val, body });
    }
    let mut args = Vec::new();
    while let Some(next) = tokens.get(*pos) {
        if next == ")" {
            *pos += 1;
            let dummies = [0usize, 1, 2];
            let op = KernelLang::from_op(&head, &dummies[..args.len().min(3)])?;
            if op.children().len() != args.len() {
                return Err(format!("operator '{head}' arity mismatch"));
            }
            return Ok(PatNode::Call { op, args });
        }
        args.push(parse_pattern_node(tokens, pos)?);
    }
    Err("unclosed '(' in pattern".to_owned())
}

fn pattern_has_loop(node: &PatNode) -> bool {
    match node {
        PatNode::Const(_) | PatNode::PatVar(_) | PatNode::SymVar(_) => false,
        PatNode::Let { val, body, .. } => pattern_has_loop(val) || pattern_has_loop(body),
        PatNode::Call { op, args } => {
            matches!(op, KernelLang::Loop(_)) || args.iter().any(pattern_has_loop)
        }
    }
}

fn collect_pattern_vars(node: &PatNode, bound: &mut BTreeSet<String>, out: &mut BTreeSet<String>) {
    match node {
        PatNode::Const(_) => {}
        PatNode::PatVar(v) | PatNode::SymVar(v) => {
            if !bound.contains(v) {
                out.insert(v.clone());
            }
        }
        PatNode::Let { name, val, body } => {
            collect_pattern_vars(val, bound, out);
            let inserted_raw = bound.insert(name.clone());
            let core = name.strip_prefix('?').unwrap_or(name);
            let inserted_core = if core != name {
                bound.insert(core.to_owned())
            } else {
                false
            };
            collect_pattern_vars(body, bound, out);
            if inserted_core {
                bound.remove(core);
            }
            if inserted_raw {
                bound.remove(name);
            }
        }
        PatNode::Call { args, .. } => {
            for arg in args {
                collect_pattern_vars(arg, bound, out);
            }
        }
    }
}

fn eval_pattern(node: &PatNode, env: &mut BTreeMap<String, i128>) -> Option<i128> {
    match node {
        PatNode::Const(c) => Some(*c),
        PatNode::PatVar(v) | PatNode::SymVar(v) => env.get(v).copied(),
        PatNode::Let { name, val, body } => {
            let bv = eval_pattern(val, env)?;
            let prev = env.insert(name.clone(), bv);
            let out = eval_pattern(body, env);
            match prev {
                Some(old) => {
                    env.insert(name.clone(), old);
                }
                None => {
                    env.remove(name);
                }
            }
            out
        }
        PatNode::Call {
            op: KernelLang::Gamma(_),
            args,
        } if args.len() == 3 => {
            let pred = eval_pattern(&args[0], env)?;
            eval_pattern(if pred != 0 { &args[1] } else { &args[2] }, env)
        }
        PatNode::Call { op, args } => {
            let mut vals = [None; 3];
            for (i, arg) in args.iter().enumerate() {
                if i < vals.len() {
                    vals[i] = eval_pattern(arg, env);
                }
            }
            eval_op_i128(op, &vals[..args.len()])
        }
    }
}

fn sanitize_pat_var(v: &str) -> String {
    let core = v.strip_prefix('?').unwrap_or(v);
    format!("pv_{core}")
}

/// Emits `(IsPos pv_x)` for pattern variables (`?x`) and `(IsPos (Var "a"))` for concrete symbols.
fn format_positive_guard(v: &str) -> String {
    if v.starts_with('?') && v.len() > 1 {
        format!("(IsPos {})", sanitize_pat_var(v))
    } else {
        format!("(IsPos (Var \"{}\"))", escape_egglog_str(v))
    }
}

/// Emits `(IsNonNeg pv_x)` for pattern variables (`?x`) and `(IsNonNeg (Var "a"))` for concrete symbols.
fn format_nonneg_guard(v: &str) -> String {
    if v.starts_with('?') && v.len() > 1 {
        format!("(IsNonNeg {})", sanitize_pat_var(v))
    } else {
        format!("(IsNonNeg (Var \"{}\"))", escape_egglog_str(v))
    }
}

fn pattern_to_egglog(node: &PatNode) -> Result<String, String> {
    match node {
        PatNode::Const(c) => {
            let n =
                i64::try_from(*c).map_err(|_| format!("constant {c} exceeds egglog i64 range"))?;
            Ok(format!("(Const {n})"))
        }
        PatNode::PatVar(v) => Ok(sanitize_pat_var(v)),
        PatNode::SymVar(v) => Ok(format!("(Var \"{}\")", escape_egglog_str(v))),
        PatNode::Let { name, val, body } => Ok(format!(
            "(Let \"{}\" {} {})",
            escape_egglog_str(name),
            pattern_to_egglog(val)?,
            pattern_to_egglog(body)?
        )),
        PatNode::Call { op, args } => {
            let rendered = args
                .iter()
                .map(pattern_to_egglog)
                .collect::<Result<Vec<_>, _>>()?
                .join(" ");
            Ok(format!("({} {rendered})", op.egglog_ctor()))
        }
    }
}

/// Escapes a Rust string for safe inclusion inside an `egglog` string literal.
pub(crate) fn escape_egglog_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

struct FalsifyRequest<'a> {
    rule: &'a CandidateRewriteRule,
    lhs: &'a PatNode,
    rhs: &'a PatNode,
    ordered_vars: &'a [String],
    pos_flags: &'a [bool],
    non_negative_inputs: bool,
}

fn falsify_pattern_rule(req: &FalsifyRequest<'_>) -> Result<(), Box<RuleFalsification>> {
    const POS_CORNERS: &[i64] = &[
        1,
        2,
        3,
        4,
        7,
        8,
        12,
        15,
        16,
        31,
        63,
        64,
        127,
        255,
        1024,
        65535,
        (1 << 16) + 1,
        1 << 20,
        (1 << 20) + 1,
        i32::MAX as i64,
        1_i64 << 31,
        u32::MAX as i64,
        1_i64 << 32,
        1_i64 << 48,
        1_i64 << 62,
        i64::MAX,
    ];
    const NONNEG_CORNERS: &[i64] = &[
        0,
        1,
        2,
        3,
        4,
        7,
        8,
        12,
        15,
        16,
        31,
        63,
        64,
        127,
        255,
        1024,
        65535,
        (1 << 16) + 1,
        1 << 20,
        (1 << 20) + 1,
        i32::MAX as i64,
        1_i64 << 31,
        u32::MAX as i64,
        1_i64 << 32,
        1_i64 << 48,
        1_i64 << 62,
        i64::MAX,
    ];
    const SIGNED_CORNERS: &[i64] = &[
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        7,
        -7,
        8,
        -8,
        15,
        -16,
        31,
        63,
        -128,
        (1 << 16) + 1,
        1 << 20,
        (1 << 20) + 1,
        -(1 << 20),
        i32::MAX as i64,
        i32::MIN as i64,
        1_i64 << 31,
        u32::MAX as i64,
        1_i64 << 32,
        -(1_i64 << 32),
        1_i64 << 48,
        1_i64 << 62,
        -(1_i64 << 62),
        i64::MAX,
        i64::MIN + 1,
        i64::MIN,
    ];

    let max_corners = POS_CORNERS
        .len()
        .max(NONNEG_CORNERS.len())
        .max(SIGNED_CORNERS.len());
    let mut rng = ChaCha8Rng::seed_from_u64(0x9e37_79b9_7f4a_7c15);
    let corner_trials = if req.ordered_vars.is_empty() {
        1
    } else if req.ordered_vars.len() == 1 {
        max_corners.min(FALSIFIER_TRIALS)
    } else {
        max_corners
            .saturating_mul(max_corners)
            .min(FALSIFIER_TRIALS)
    };
    let mut env = BTreeMap::new();
    let mut vals = vec![0i64; req.ordered_vars.len()];

    for trial in 0..FALSIFIER_TRIALS {
        if trial == 1 && req.ordered_vars.is_empty() {
            break;
        }
        env.clear();
        for (vi, name) in req.ordered_vars.iter().enumerate() {
            let var_is_pos = req.pos_flags[vi];
            let corners = if var_is_pos {
                POS_CORNERS
            } else if req.non_negative_inputs {
                NONNEG_CORNERS
            } else {
                SIGNED_CORNERS
            };
            let v = if trial < corner_trials {
                let len = corners.len();
                let stride = len.saturating_pow(vi.min(2) as u32).max(1);
                let idx = if vi < 2 {
                    (trial / stride) % len
                } else {
                    (trial / stride + trial / len + vi) % len
                };
                corners[idx]
            } else {
                match (trial % 4, var_is_pos, req.non_negative_inputs) {
                    (0, true, _) => (rng.random::<u32>() as i64 % 64) + 1,
                    (0, false, true) => rng.random::<u32>() as i64 % 64,
                    (0, false, false) => (rng.random::<i32>() as i64) % 64,
                    (1, true, _) => (rng.random::<u32>() as i64 % 1_000_000) + 1,
                    (1, false, true) => rng.random::<u32>() as i64 % 1_000_000,
                    (1, false, false) => (rng.random::<i32>() as i64) % 1_000_001,
                    (2, true, _) => (rng.random::<u32>() as i64).max(1),
                    (2, false, true) => rng.random::<u32>() as i64,
                    (2, false, false) => rng.random::<i32>() as i64,
                    (_, true, _) => ((rng.random::<u64>() & (i64::MAX as u64)) as i64).max(1),
                    (_, false, true) => (rng.random::<u64>() & (i64::MAX as u64)) as i64,
                    (_, false, false) => rng.random::<i64>(),
                }
            };
            vals[vi] = v;
            env.insert(name.clone(), i128::from(v));
        }
        let lv = eval_pattern(req.lhs, &mut env);
        let rv = eval_pattern(req.rhs, &mut env);
        if lv != rv {
            let bindings = req
                .ordered_vars
                .iter()
                .enumerate()
                .map(|(i, v)| (v.clone(), vals[i]))
                .collect();
            return Err(Box::new(RuleFalsification {
                rule_name: req.rule.name.clone(),
                bindings,
                lhs_val: lv,
                rhs_val: rv,
                reason: format!("falsified at trial {trial}: lhs={lv:?} != rhs={rv:?}"),
            }));
        }
    }
    Ok(())
}
