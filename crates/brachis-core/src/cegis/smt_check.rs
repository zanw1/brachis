//! Pure-Rust `QF_BV` SMT equivalence and fusion-boundary mask verifier backed by `oxiz`.
//!
//! Translates supported [`KernelExpr`] fragments into SMT-LIB2 `(_ BitVec W)` formulas and checks
//! `lhs != rhs` unsatisfiability (or mask disjointness `bvand(a, b) == 0`) without external
//! solvers or C/C++ dependencies. Operations outside the pure `QF_BV` fragment (such as `loop`,
//! `popcnt`, `tzcnt`, `bit_len`) return [`SmtCheckOutcome::Unsupported`] so callers fall back
//! cleanly to `egglog` Datalog checks + the 4,096-valuation falsifier + `ddmin` shrinker.

use std::collections::BTreeSet;

use oxiz::solver::Context;
use serde::{Deserialize, Serialize};

use crate::eqsat::rules::verify_and_compile_rule;
use crate::eqsat::{CandidateRewriteRule, KernelExpr, KernelLang, normalize_kernel_expr_input};

/// Result of a pure-Rust `oxiz` `QF_BV` SMT check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmtCheckOutcome {
    /// Formula `neg(property)` is `unsat`: property is formally proved for all `2^width` inputs.
    Proved,
    /// Solver produced a concrete `sat` witness disproving the property.
    Counterexample {
        /// Raw SMT-LIB2 model snippet returned by `oxiz`.
        model_text: String,
    },
    /// Expression uses constructs outside the supported pure `QF_BV` fragment.
    Unsupported {
        /// Diagnostic reason explaining why fallback verification should run.
        reason: String,
    },
    /// Solver returned `unknown` or an internal error; callers should fall back.
    Unknown {
        /// Diagnostic detail returned by `oxiz`.
        reason: String,
    },
}

impl SmtCheckOutcome {
    /// Returns `true` when `oxiz` formally proved the property (`unsat` negation).
    #[must_use]
    pub const fn is_proved(&self) -> bool {
        matches!(self, Self::Proved)
    }
}

/// Optional domain preconditions attached to free bitvector variables in `QF_BV` checks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BvDomainAssumptions {
    /// Constrain every free variable to `>= 0` (MSB clear via `bvsge x 0`).
    pub non_negative: bool,
    /// Constrain every free variable to `> 0` (via `bvsgt x 0`).
    pub positive: bool,
}

/// Formally checks whether `lhs_expr == rhs_expr` across all `bit_width`-bit vectors using `oxiz`.
#[must_use]
pub fn verify_bv_equiv(
    lhs_expr: &str,
    rhs_expr: &str,
    bit_width: u32,
    assumptions: BvDomainAssumptions,
) -> SmtCheckOutcome {
    if !(1..=64).contains(&bit_width) {
        return SmtCheckOutcome::Unsupported {
            reason: format!("bit_width {bit_width} outside supported 1..=64 range"),
        };
    }
    let lhs_norm = match normalize_kernel_expr_input(lhs_expr) {
        Ok(s) => s,
        Err(e) => {
            return SmtCheckOutcome::Unsupported {
                reason: format!("lhs normalization failed: {e}"),
            };
        }
    };
    let rhs_norm = match normalize_kernel_expr_input(rhs_expr) {
        Ok(s) => s,
        Err(e) => {
            return SmtCheckOutcome::Unsupported {
                reason: format!("rhs normalization failed: {e}"),
            };
        }
    };
    let lhs: KernelExpr = match lhs_norm.parse() {
        Ok(e) => e,
        Err(e) => {
            return SmtCheckOutcome::Unsupported {
                reason: format!("lhs parse failed: {e}"),
            };
        }
    };
    let rhs: KernelExpr = match rhs_norm.parse() {
        Ok(e) => e,
        Err(e) => {
            return SmtCheckOutcome::Unsupported {
                reason: format!("rhs parse failed: {e}"),
            };
        }
    };

    let mut vars = BTreeSet::new();
    let lhs_smt = match expr_to_smt_bv(&lhs, bit_width, &mut vars) {
        Ok(s) => s,
        Err(reason) => return SmtCheckOutcome::Unsupported { reason },
    };
    let rhs_smt = match expr_to_smt_bv(&rhs, bit_width, &mut vars) {
        Ok(s) => s,
        Err(reason) => return SmtCheckOutcome::Unsupported { reason },
    };

    let mut script = String::from("(set-logic QF_BV)\n");
    for var in &vars {
        let sym = sanitize_smt_symbol(var);
        script.push_str(&format!("(declare-const {sym} (_ BitVec {bit_width}))\n"));
        let zero = format_bv_const(0, bit_width);
        if assumptions.positive {
            script.push_str(&format!("(assert (bvsgt {sym} {zero}))\n"));
        } else if assumptions.non_negative {
            script.push_str(&format!("(assert (bvsge {sym} {zero}))\n"));
        }
    }
    script.push_str(&format!("(assert (not (= {lhs_smt} {rhs_smt})))\n"));
    script.push_str("(check-sat)\n");
    run_oxiz_script(&script)
}

/// Checks whether two fusion boundary masks `mask_a` and `mask_b` are guaranteed disjoint
/// (`(bvand mask_a mask_b) == 0`) for all `bit_width`-bit inputs.
#[must_use]
pub fn verify_fusion_mask_disjoint(mask_a: &str, mask_b: &str, bit_width: u32) -> SmtCheckOutcome {
    let (Ok(a_norm), Ok(b_norm)) = (
        normalize_kernel_expr_input(mask_a),
        normalize_kernel_expr_input(mask_b),
    ) else {
        return SmtCheckOutcome::Unsupported {
            reason: "failed to normalize fusion mask expressions".to_owned(),
        };
    };
    let and_expr = format!("(and {a_norm} {b_norm})");
    verify_bv_equiv(&and_expr, "0", bit_width, BvDomainAssumptions::default())
}

/// Attempts formal `QF_BV` proof via `oxiz`, falling back cleanly to the 4,096-valuation
/// falsifier when the rule falls outside the pure `QF_BV` fragment or returns `Unknown`.
pub fn verify_rule_smt_or_falsifier(
    rule: &CandidateRewriteRule,
    bit_width: u32,
    non_negative_inputs: bool,
) -> Result<SmtCheckOutcome, String> {
    let assumptions = BvDomainAssumptions {
        non_negative: non_negative_inputs,
        positive: rule.require_positive,
    };
    let outcome = verify_bv_equiv(&rule.lhs, &rule.rhs, bit_width, assumptions);
    match &outcome {
        SmtCheckOutcome::Proved => Ok(outcome),
        SmtCheckOutcome::Counterexample { model_text } => Err(format!(
            "oxiz QF_BV counterexample for `{}`: {model_text}",
            rule.name
        )),
        SmtCheckOutcome::Unsupported { .. } | SmtCheckOutcome::Unknown { .. } => {
            verify_and_compile_rule(rule, non_negative_inputs)
                .map(|_| outcome)
                .map_err(|f| format!("falsifier rejected `{}`: {}", rule.name, f.reason))
        }
    }
}

fn run_oxiz_script(script: &str) -> SmtCheckOutcome {
    let mut ctx = Context::new();
    let lines = match ctx.execute_script(script) {
        Ok(out) => out,
        Err(err) => {
            return SmtCheckOutcome::Unknown {
                reason: format!("oxiz execution error: {err}"),
            };
        }
    };
    let verdict = lines
        .iter()
        .map(|s| s.trim())
        .find(|s| matches!(*s, "sat" | "unsat" | "unknown"))
        .unwrap_or("unknown");
    match verdict {
        "unsat" => SmtCheckOutcome::Proved,
        "sat" => {
            let model_text = ctx
                .execute_script("(get-model)")
                .map(|m| m.join("\n"))
                .unwrap_or_else(|e| format!("sat (model unavailable: {e})"));
            SmtCheckOutcome::Counterexample { model_text }
        }
        other => SmtCheckOutcome::Unknown {
            reason: format!("oxiz returned `{other}`"),
        },
    }
}

fn sanitize_smt_symbol(name: &str) -> String {
    let core = name.strip_prefix('?').unwrap_or(name);
    format!("bv_{core}")
}

fn format_bv_const(value: i128, width: u32) -> String {
    let mask = if width == 64 {
        u64::MAX
    } else {
        (1_u64 << width) - 1
    };
    let bits = (value as i64 as u64) & mask;
    if width.is_multiple_of(4) {
        let hex_digits = (width / 4) as usize;
        format!("#x{bits:0hex_digits$x}")
    } else {
        let bin_digits = width as usize;
        format!("#b{bits:0bin_digits$b}")
    }
}

fn expr_to_smt_bv(
    expr: &KernelExpr,
    width: u32,
    vars: &mut BTreeSet<String>,
) -> Result<String, String> {
    let nodes = expr.nodes();
    if nodes.is_empty() {
        return Err("empty KernelExpr".to_owned());
    }
    let mut rendered: Vec<String> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let term = match node {
            KernelLang::Const(v) => format_bv_const(*v, width),
            KernelLang::Var(name) => {
                vars.insert(name.clone());
                sanitize_smt_symbol(name)
            }
            KernelLang::And([a, b]) => format!("(bvand {} {})", rendered[*a], rendered[*b]),
            KernelLang::Or([a, b]) => format!("(bvor {} {})", rendered[*a], rendered[*b]),
            KernelLang::Xor([a, b]) => format!("(bvxor {} {})", rendered[*a], rendered[*b]),
            KernelLang::Not(a) => format!("(bvnot {})", rendered[*a]),
            KernelLang::Neg(a) => format!("(bvneg {})", rendered[*a]),
            KernelLang::Add([a, b]) => format!("(bvadd {} {})", rendered[*a], rendered[*b]),
            KernelLang::Sub([a, b]) => format!("(bvsub {} {})", rendered[*a], rendered[*b]),
            KernelLang::Mul([a, b]) => format!("(bvmul {} {})", rendered[*a], rendered[*b]),
            KernelLang::Shl([a, b]) => format!("(bvshl {} {})", rendered[*a], rendered[*b]),
            KernelLang::Shr([a, b]) => format!("(bvashr {} {})", rendered[*a], rendered[*b]),
            KernelLang::ClearLsb(a) => {
                let one = format_bv_const(1, width);
                let x = &rendered[*a];
                format!("(bvand {x} (bvsub {x} {one}))")
            }
            KernelLang::IsolateLsb(a) => {
                let x = &rendered[*a];
                format!("(bvand {x} (bvneg {x}))")
            }
            KernelLang::Select([c, t, f]) | KernelLang::Gamma([c, t, f]) => {
                let zero = format_bv_const(0, width);
                format!(
                    "(ite (= {} {zero}) {} {})",
                    rendered[*c], rendered[*f], rendered[*t]
                )
            }
            KernelLang::Min([a, b]) => {
                format!(
                    "(ite (bvslt {} {}) {} {})",
                    rendered[*a], rendered[*b], rendered[*a], rendered[*b]
                )
            }
            KernelLang::Max([a, b]) => {
                format!(
                    "(ite (bvsgt {} {}) {} {})",
                    rendered[*a], rendered[*b], rendered[*a], rendered[*b]
                )
            }
            KernelLang::AbsDiff([a, b]) => {
                format!(
                    "(ite (bvslt {} {}) (bvsub {} {}) (bvsub {} {}))",
                    rendered[*a],
                    rendered[*b],
                    rendered[*b],
                    rendered[*a],
                    rendered[*a],
                    rendered[*b]
                )
            }
            other => {
                return Err(format!(
                    "operator `{}` is outside pure QF_BV fragment",
                    other.op_name()
                ));
            }
        };
        rendered.push(term);
    }
    rendered
        .pop()
        .ok_or_else(|| "missing root node in KernelExpr".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oxiz_proves_bit_hack_and_finds_counterexample() {
        let proved = verify_bv_equiv(
            "(xor (or a b) b)",
            "(and a (not b))",
            16,
            BvDomainAssumptions::default(),
        );
        assert_eq!(proved, SmtCheckOutcome::Proved);

        let disproved = verify_bv_equiv(
            "(and a (not b))",
            "(xor a b)",
            16,
            BvDomainAssumptions::default(),
        );
        assert!(
            matches!(disproved, SmtCheckOutcome::Counterexample { .. }),
            "expected counterexample for `a & ~b == a ^ b`, got {disproved:?}"
        );

        let disjoint = verify_fusion_mask_disjoint("(and x (not m))", "(and x m)", 16);
        assert_eq!(disjoint, SmtCheckOutcome::Proved);
    }
}
