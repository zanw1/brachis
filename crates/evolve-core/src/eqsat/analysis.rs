//! Sound closed-interval bounds, 32-lane deterministic characteristic vectors (`Cvec`),
//! and domain assumption contexts used to seed `egglog` Datalog fact relations.

use std::collections::{BTreeMap, BTreeSet};

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::eqsat::ir::{
    CVEC_LEN, KernelExpr, KernelLang, MAX_ABS_BOUND, bit_length_i128, floor_div_i128,
    floor_mod_i128,
};
use crate::eqsat::rules::DEFAULT_LOOP_CARRIED_VARS;

/// Sound closed interval `[lo, hi]` inferred for kernel expressions and subterms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IntervalBound {
    pub lo: i128,
    pub hi: i128,
}

impl IntervalBound {
    /// Unbounded conservative signed range.
    #[must_use]
    pub const fn top_signed() -> Self {
        Self {
            lo: -MAX_ABS_BOUND - 1,
            hi: MAX_ABS_BOUND,
        }
    }

    /// Unbounded conservative non-negative range `[0, i64::MAX]`.
    #[must_use]
    pub const fn top_non_negative() -> Self {
        Self {
            lo: 0,
            hi: MAX_ABS_BOUND,
        }
    }

    /// Strictly positive integer range `[1, i64::MAX]`.
    #[must_use]
    pub const fn top_positive() -> Self {
        Self {
            lo: 1,
            hi: MAX_ABS_BOUND,
        }
    }

    /// Exact singleton interval `[v, v]`.
    #[must_use]
    pub const fn exact(v: i128) -> Self {
        Self { lo: v, hi: v }
    }

    /// Returns `true` when every value in this interval is strictly greater than zero.
    #[must_use]
    pub const fn is_positive(self) -> bool {
        self.lo > 0
    }

    /// Returns `true` when every value in this interval is `>= 0`.
    #[must_use]
    pub const fn is_non_negative(self) -> bool {
        self.lo >= 0
    }

    /// Returns `true` when this interval cannot contain zero.
    #[must_use]
    pub const fn is_nonzero(self) -> bool {
        self.lo > 0 || self.hi < 0
    }

    /// Returns `true` when this interval contains only `0`.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.lo == 0 && self.hi == 0
    }

    /// Returns `Some(v)` when this interval denotes a single exact constant `v`.
    #[must_use]
    pub const fn as_constant(self) -> Option<i128> {
        if self.lo == self.hi {
            Some(self.lo)
        } else {
            None
        }
    }

    /// Computes the sound intersection of two intervals, preserving `self` if disjoint.
    #[must_use]
    pub fn intersect(self, other: Self) -> Self {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        if lo <= hi { Self { lo, hi } } else { self }
    }

    /// Widens out-of-range bounds safely to [`Self::top_signed`].
    #[must_use]
    fn clamped(self) -> Self {
        let top = Self::top_signed();
        if self.lo < top.lo || self.hi > top.hi || self.lo > self.hi {
            top
        } else {
            self
        }
    }
}

/// 32-lane deterministic characteristic vector of sample outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cvec(pub [Option<i64>; CVEC_LEN]);

impl Cvec {
    /// Creates an all-`None` characteristic vector.
    #[must_use]
    pub const fn empty() -> Self {
        Self([None; CVEC_LEN])
    }

    /// Broadcasts a single constant across all lanes if representable in `i64`.
    #[must_use]
    pub fn splat(val: i128) -> Self {
        let lane = i64::try_from(val).ok();
        Self([lane; CVEC_LEN])
    }

    /// Merges two characteristic vectors lane-by-lane, keeping matching values only.
    #[must_use]
    pub fn merge_with(self, other: Self) -> Self {
        let mut out = [None; CVEC_LEN];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = match (self.0[i], other.0[i]) {
                (Some(a), Some(b)) if a == b => Some(a),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                _ => None,
            };
        }
        Self(out)
    }

    /// Returns `true` when both vectors agree on every lane where both are defined.
    #[must_use]
    pub fn compatible_with(self, other: Self) -> bool {
        self.0
            .iter()
            .zip(other.0.iter())
            .all(|(a, b)| !matches!((a, b), (Some(x), Some(y)) if x != y))
    }
}

/// Domain assumptions used to seed `egglog` fact relations and compute `Cvec` summaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisContext {
    pub non_negative_inputs: bool,
    pub positive_vars: BTreeSet<String>,
    pub var_bounds: BTreeMap<String, IntervalBound>,
    pub seed: u64,
}

impl Default for AnalysisContext {
    fn default() -> Self {
        Self {
            non_negative_inputs: true,
            positive_vars: BTreeSet::new(),
            var_bounds: BTreeMap::new(),
            seed: 0x517c_c1b7_2722_0a95,
        }
    }
}

impl AnalysisContext {
    /// Returns the initial interval bound assumed for variable `name`.
    #[must_use]
    pub fn var_bound(&self, name: &str) -> IntervalBound {
        if let Some(&explicit) = self.var_bounds.get(name) {
            if self.positive_vars.contains(name) {
                return IntervalBound {
                    lo: explicit.lo.max(1),
                    hi: explicit.hi.max(1),
                };
            }
            return explicit;
        }
        if self.positive_vars.contains(name) {
            IntervalBound::top_positive()
        } else if self.non_negative_inputs {
            IntervalBound::top_non_negative()
        } else {
            IntervalBound::top_signed()
        }
    }

    /// Generates the deterministic 32-lane corner + ChaCha8 sample vector for variable `name`.
    #[must_use]
    pub fn var_cvec(&self, name: &str) -> Cvec {
        let bound = self.var_bound(name);
        let non_neg = bound.lo >= 0 || self.non_negative_inputs;
        let positive = bound.lo > 0;
        let mut corners: Vec<i64> = if positive {
            vec![
                1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 31, 32, 63, 64, 127, 128, 255, 1023,
            ]
        } else if non_neg {
            vec![
                0, 1, 2, 3, 4, 7, 8, 12, 15, 16, 31, 63, 64, 127, 128, 255, 1023, 4095,
            ]
        } else {
            vec![
                0, 1, -1, 2, -2, 3, -3, 7, -7, 8, -8, 15, -16, 31, -32, 63, 127, -128,
            ]
        };
        let mut hasher = Sha256::new();
        hasher.update(self.seed.to_le_bytes());
        hasher.update(name.as_bytes());
        let digest = hasher.finalize();
        let var_seed = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
        let mut rng = ChaCha8Rng::seed_from_u64(var_seed);
        let mut lanes = [None; CVEC_LEN];
        for (idx, lane) in lanes.iter_mut().enumerate() {
            let raw = if idx < corners.len() {
                corners[idx]
            } else if positive {
                (rng.random::<u32>() as i64 % 1_000_000).max(1)
            } else if non_neg {
                rng.random::<u32>() as i64 % 1_000_000
            } else {
                (rng.random::<i32>() as i64) % 1_000_000
            };
            let clamped = raw.clamp(
                i64::try_from(bound.lo).unwrap_or(i64::MIN),
                i64::try_from(bound.hi).unwrap_or(i64::MAX),
            );
            corners.push(clamped);
            *lane = Some(clamped);
        }
        Cvec(lanes)
    }
}

/// Summary payload holding an inferred interval bound and characteristic vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelData {
    pub bound: IntervalBound,
    pub cvec: Cvec,
    pub has_const: bool,
}

/// Computes sound interval bounds for every node in `expr` using a top-down traversal
/// that scopes `Let` bindings strictly to their `body` and restores prior bindings on exit.
pub(crate) fn compute_expr_bounds(expr: &KernelExpr, ctx: &AnalysisContext) -> Vec<IntervalBound> {
    let nodes = expr.nodes();
    if nodes.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<Option<IntervalBound>> = vec![None; nodes.len()];
    let mut env: BTreeMap<String, IntervalBound> = BTreeMap::new();
    if let Some(root) = expr.root() {
        let _root_b = compute_bounds_rec(nodes, root, ctx, &mut env, &mut out);
    }
    out.into_iter()
        .map(|b| b.unwrap_or_else(IntervalBound::top_signed))
        .collect()
}

fn compute_bounds_rec(
    nodes: &[KernelLang],
    idx: usize,
    ctx: &AnalysisContext,
    env: &mut BTreeMap<String, IntervalBound>,
    out: &mut [Option<IntervalBound>],
) -> IntervalBound {
    let b = match &nodes[idx] {
        KernelLang::Const(v) => IntervalBound::exact(*v),
        KernelLang::Var(name) => env
            .get(name)
            .copied()
            .unwrap_or_else(|| ctx.var_bound(name)),
        KernelLang::Let(name, [val, body]) => {
            let val_b = compute_bounds_rec(nodes, *val, ctx, env, out);
            let prev = env.insert(name.clone(), val_b);
            let body_b = compute_bounds_rec(nodes, *body, ctx, env, out);
            match prev {
                Some(old) => {
                    env.insert(name.clone(), old);
                }
                None => {
                    env.remove(name);
                }
            }
            body_b
        }
        KernelLang::Loop([init, cond, body]) => {
            let _init_b = compute_bounds_rec(nodes, *init, ctx, env, out);
            let saved: Vec<(String, Option<IntervalBound>)> = DEFAULT_LOOP_CARRIED_VARS
                .iter()
                .map(|&v| {
                    let old = env.insert(v.to_owned(), IntervalBound::top_signed());
                    (v.to_owned(), old)
                })
                .collect();
            let _cond_b = compute_bounds_rec(nodes, *cond, ctx, env, out);
            let _body_b = compute_bounds_rec(nodes, *body, ctx, env, out);
            for (v, old) in saved {
                match old {
                    Some(prev) => {
                        env.insert(v, prev);
                    }
                    None => {
                        env.remove(&v);
                    }
                }
            }
            IntervalBound::top_signed()
        }
        other => {
            let children = other.children();
            let mut cbounds = [IntervalBound::top_signed(); 3];
            for (i, &c) in children.iter().enumerate() {
                let cb = compute_bounds_rec(nodes, c, ctx, env, out);
                if i < cbounds.len() {
                    cbounds[i] = cb;
                }
            }
            eval_interval(other, |cid| {
                children
                    .iter()
                    .position(|&c| c == cid)
                    .map(|p| cbounds[p])
                    .unwrap_or_else(IntervalBound::top_signed)
            })
        }
    };
    out[idx] = Some(match out[idx] {
        None => b,
        Some(prev) => IntervalBound {
            lo: prev.lo.min(b.lo),
            hi: prev.hi.max(b.hi),
        },
    });
    b
}

/// Evaluates interval bounds for one operator given child bounds.
#[must_use]
pub(crate) fn eval_interval(
    enode: &KernelLang,
    bound_of: impl Fn(usize) -> IntervalBound,
) -> IntervalBound {
    match enode {
        KernelLang::Const(v) => IntervalBound::exact(*v),
        KernelLang::Var(_) | KernelLang::Loop(_) => IntervalBound::top_signed(),
        KernelLang::Not(a) => {
            let ba = bound_of(*a);
            IntervalBound {
                lo: ba.hi.saturating_neg().saturating_sub(1),
                hi: ba.lo.saturating_neg().saturating_sub(1),
            }
            .clamped()
        }
        KernelLang::Neg(a) => {
            let ba = bound_of(*a);
            IntervalBound {
                lo: ba.hi.saturating_neg(),
                hi: ba.lo.saturating_neg(),
            }
            .clamped()
        }
        KernelLang::And([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            if let (Some(va), Some(vb)) = (ba.as_constant(), bb.as_constant()) {
                return IntervalBound::exact(va & vb);
            }
            if ba.is_non_negative() && bb.is_non_negative() {
                IntervalBound {
                    lo: 0,
                    hi: ba.hi.min(bb.hi),
                }
            } else {
                IntervalBound::top_signed()
            }
        }
        KernelLang::Or([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            if let (Some(va), Some(vb)) = (ba.as_constant(), bb.as_constant()) {
                return IntervalBound::exact(va | vb);
            }
            if ba.is_non_negative() && bb.is_non_negative() {
                let bits = bit_length_i128(ba.hi.max(bb.hi)) as u32;
                let hi = if bits >= 126 {
                    MAX_ABS_BOUND
                } else {
                    (1i128 << bits) - 1
                };
                IntervalBound {
                    lo: ba.lo.max(bb.lo),
                    hi: hi.min(MAX_ABS_BOUND),
                }
            } else {
                IntervalBound::top_signed()
            }
        }
        KernelLang::Xor([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            if let (Some(va), Some(vb)) = (ba.as_constant(), bb.as_constant()) {
                return IntervalBound::exact(va ^ vb);
            }
            if ba.is_non_negative() && bb.is_non_negative() {
                let bits = bit_length_i128(ba.hi.max(bb.hi)) as u32;
                let hi = if bits >= 126 {
                    MAX_ABS_BOUND
                } else {
                    (1i128 << bits) - 1
                };
                IntervalBound {
                    lo: 0,
                    hi: hi.min(MAX_ABS_BOUND),
                }
            } else {
                IntervalBound::top_signed()
            }
        }
        KernelLang::Shl([a, k]) => {
            let (ba, bk) = (bound_of(*a), bound_of(*k));
            if let (Some(va), Some(vk)) = (ba.as_constant(), bk.as_constant())
                && (0..=62).contains(&vk)
                && let Some(r) = va.checked_shl(vk as u32)
            {
                return IntervalBound::exact(r).clamped();
            }
            if ba.is_non_negative() && bk.is_non_negative() && bk.hi <= 62 {
                let lo = ba.lo.checked_shl(bk.lo as u32).unwrap_or(0);
                let hi = ba.hi.checked_shl(bk.hi as u32).unwrap_or(MAX_ABS_BOUND);
                return IntervalBound { lo, hi }.clamped();
            }
            IntervalBound::top_signed()
        }
        KernelLang::Shr([a, k]) => {
            let (ba, bk) = (bound_of(*a), bound_of(*k));
            if let (Some(va), Some(vk)) = (ba.as_constant(), bk.as_constant())
                && (0..=62).contains(&vk)
            {
                return IntervalBound::exact(va >> (vk as u32));
            }
            if ba.is_non_negative() && bk.is_non_negative() && bk.hi <= 62 {
                return IntervalBound {
                    lo: ba.lo >> (bk.hi as u32),
                    hi: ba.hi >> (bk.lo as u32),
                };
            }
            IntervalBound::top_signed()
        }
        KernelLang::Popcnt(a) => {
            let ba = bound_of(*a);
            if let Some(v) = ba.as_constant()
                && v >= 0
            {
                return IntervalBound::exact(v.count_ones() as i128);
            }
            if ba.is_positive() {
                IntervalBound {
                    lo: 1,
                    hi: bit_length_i128(ba.hi).max(1),
                }
            } else if ba.is_non_negative() {
                IntervalBound {
                    lo: 0,
                    hi: bit_length_i128(ba.hi).max(0),
                }
            } else {
                IntervalBound { lo: 0, hi: 64 }
            }
        }
        KernelLang::Tzcnt(a) => {
            let ba = bound_of(*a);
            if let Some(v) = ba.as_constant()
                && v != 0
            {
                return IntervalBound::exact(v.trailing_zeros() as i128);
            }
            IntervalBound { lo: 0, hi: 63 }
        }
        KernelLang::WordPopcnt(a) => {
            let ba = bound_of(*a);
            if let Some(v) = ba.as_constant() {
                return IntervalBound::exact((v as i64 as u64).count_ones() as i128);
            }
            if ba.is_positive() {
                IntervalBound {
                    lo: 1,
                    hi: bit_length_i128(ba.hi).clamp(1, 64),
                }
            } else if ba.is_non_negative() {
                IntervalBound {
                    lo: 0,
                    hi: bit_length_i128(ba.hi).clamp(0, 64),
                }
            } else {
                IntervalBound { lo: 0, hi: 64 }
            }
        }
        KernelLang::WordTzcnt(a) => {
            let ba = bound_of(*a);
            if let Some(v) = ba.as_constant() {
                return IntervalBound::exact((v as i64 as u64).trailing_zeros() as i128);
            }
            IntervalBound { lo: 0, hi: 64 }
        }
        KernelLang::BitLen(a) => {
            let ba = bound_of(*a);
            if let Some(v) = ba.as_constant() {
                return IntervalBound::exact(bit_length_i128(v));
            }
            if ba.is_positive() {
                IntervalBound {
                    lo: bit_length_i128(ba.lo),
                    hi: bit_length_i128(ba.hi),
                }
            } else if ba.is_non_negative() {
                IntervalBound {
                    lo: 0,
                    hi: bit_length_i128(ba.hi),
                }
            } else {
                IntervalBound { lo: 0, hi: 64 }
            }
        }
        KernelLang::ClearLsb(a) => {
            let ba = bound_of(*a);
            if let Some(v) = ba.as_constant() {
                return IntervalBound::exact(v & v.saturating_sub(1));
            }
            if ba.is_non_negative() {
                IntervalBound { lo: 0, hi: ba.hi }
            } else {
                IntervalBound::top_signed()
            }
        }
        KernelLang::IsolateLsb(a) => {
            let ba = bound_of(*a);
            if let Some(v) = ba.as_constant()
                && let Some(nv) = v.checked_neg()
            {
                return IntervalBound::exact(v & nv);
            }
            if ba.is_positive() {
                IntervalBound { lo: 1, hi: ba.hi }
            } else if ba.is_non_negative() {
                IntervalBound { lo: 0, hi: ba.hi }
            } else {
                IntervalBound::top_signed()
            }
        }
        KernelLang::LsbIndexPlus1(a) => {
            let ba = bound_of(*a);
            if let Some(v) = ba.as_constant() {
                return IntervalBound::exact(if v == 0 {
                    0
                } else {
                    (v.trailing_zeros() as i128) + 1
                });
            }
            IntervalBound {
                lo: i128::from(ba.is_nonzero()),
                hi: 64,
            }
        }
        KernelLang::Add([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            IntervalBound {
                lo: ba.lo.saturating_add(bb.lo),
                hi: ba.hi.saturating_add(bb.hi),
            }
            .clamped()
        }
        KernelLang::Sub([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            IntervalBound {
                lo: ba.lo.saturating_sub(bb.hi),
                hi: ba.hi.saturating_sub(bb.lo),
            }
            .clamped()
        }
        KernelLang::Mul([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            let corners = [
                ba.lo.saturating_mul(bb.lo),
                ba.lo.saturating_mul(bb.hi),
                ba.hi.saturating_mul(bb.lo),
                ba.hi.saturating_mul(bb.hi),
            ];
            IntervalBound {
                lo: corners.into_iter().min().unwrap_or(0),
                hi: corners.into_iter().max().unwrap_or(0),
            }
            .clamped()
        }
        KernelLang::Div([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            if let (Some(va), Some(vb)) = (ba.as_constant(), bb.as_constant())
                && vb != 0
                && let Some(r) = va.checked_div(vb)
            {
                return IntervalBound::exact(r);
            }
            if ba.is_non_negative() && bb.is_positive() {
                IntervalBound {
                    lo: ba.lo / bb.hi,
                    hi: ba.hi / bb.lo,
                }
            } else {
                IntervalBound::top_signed()
            }
        }
        KernelLang::Rem([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            if let (Some(va), Some(vb)) = (ba.as_constant(), bb.as_constant())
                && vb != 0
                && let Some(r) = va.checked_rem(vb)
            {
                return IntervalBound::exact(r);
            }
            if ba.is_non_negative() && bb.is_positive() {
                IntervalBound {
                    lo: 0,
                    hi: (bb.hi - 1).max(0),
                }
            } else {
                IntervalBound::top_signed()
            }
        }
        KernelLang::FloorDiv([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            if let (Some(va), Some(vb)) = (ba.as_constant(), bb.as_constant())
                && let Some(r) = floor_div_i128(va, vb)
            {
                return IntervalBound::exact(r);
            }
            if ba.is_non_negative() && bb.is_positive() {
                IntervalBound {
                    lo: ba.lo / bb.hi,
                    hi: ba.hi / bb.lo,
                }
            } else {
                IntervalBound::top_signed()
            }
        }
        KernelLang::FloorMod([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            if let (Some(va), Some(vb)) = (ba.as_constant(), bb.as_constant())
                && let Some(r) = floor_mod_i128(va, vb)
            {
                return IntervalBound::exact(r);
            }
            if bb.is_positive() {
                IntervalBound {
                    lo: 0,
                    hi: (bb.hi - 1).max(0),
                }
            } else if bb.hi < 0 {
                IntervalBound {
                    lo: bb.lo.saturating_add(1).min(0),
                    hi: 0,
                }
            } else {
                IntervalBound::top_signed()
            }
        }
        KernelLang::Min([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            IntervalBound {
                lo: ba.lo.min(bb.lo),
                hi: ba.hi.min(bb.hi),
            }
        }
        KernelLang::Max([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            IntervalBound {
                lo: ba.lo.max(bb.lo),
                hi: ba.hi.max(bb.hi),
            }
        }
        KernelLang::AbsDiff([a, b]) => {
            let (ba, bb) = (bound_of(*a), bound_of(*b));
            if let (Some(va), Some(vb)) = (ba.as_constant(), bb.as_constant())
                && let Some(d) = va.checked_sub(vb).and_then(i128::checked_abs)
            {
                return IntervalBound::exact(d);
            }
            let max_span = ba
                .hi
                .saturating_sub(bb.lo)
                .abs()
                .max(bb.hi.saturating_sub(ba.lo).abs());
            IntervalBound {
                lo: 0,
                hi: max_span.min(MAX_ABS_BOUND),
            }
        }
        KernelLang::Select([c, t, f]) | KernelLang::Gamma([c, t, f]) => {
            let (bc, bt, bf) = (bound_of(*c), bound_of(*t), bound_of(*f));
            if bc.is_zero() {
                bf
            } else if bc.is_nonzero() {
                bt
            } else {
                IntervalBound {
                    lo: bt.lo.min(bf.lo),
                    hi: bt.hi.max(bf.hi),
                }
            }
        }
        KernelLang::PackTriple([w, u, v]) => {
            let (bw, bu, bv) = (bound_of(*w), bound_of(*u), bound_of(*v));
            if let (Some(vw), Some(vu), Some(vv)) =
                (bw.as_constant(), bu.as_constant(), bv.as_constant())
                && let (Some(sw), Some(su)) = (vw.checked_shl(28), vu.checked_shl(14))
            {
                return IntervalBound::exact(sw | su | vv).clamped();
            }
            if bw.is_non_negative() && bu.is_non_negative() && bv.is_non_negative() {
                IntervalBound::top_non_negative()
            } else {
                IntervalBound::top_signed()
            }
        }
        KernelLang::Let(_, [_, body]) => bound_of(*body),
    }
}
