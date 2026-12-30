//! `KernelLang` IR, exact `i128` semantics, interval bounds, 32-lane `Cvec`, and `egg` e-class analysis.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use egg::{Analysis, DidMerge, EGraph, Id, Language, RecExpr, Symbol, define_language};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Number of deterministic lanes in each e-class characteristic vector (`Cvec`).
pub const CVEC_LEN: usize = 32;

/// Conservative finite ceiling used for unbounded non-negative or signed integer intervals.
pub const MAX_ABS_BOUND: i128 = i64::MAX as i128;

define_language! {
    /// Bit-level and integer kernel IR analyzed and rewritten by `egg`.
    pub enum KernelLang {
        "and" = And([Id; 2]),
        "or" = Or([Id; 2]),
        "xor" = Xor([Id; 2]),
        "not" = Not(Id),
        "neg" = Neg(Id),
        "shl" = Shl([Id; 2]),
        "shr" = Shr([Id; 2]),
        "popcnt" = Popcnt(Id),
        "tzcnt" = Tzcnt(Id),
        "bit_len" = BitLen(Id),
        "clear_lsb" = ClearLsb(Id),
        "isolate_lsb" = IsolateLsb(Id),
        "lsb_index_plus1" = LsbIndexPlus1(Id),
        "add" = Add([Id; 2]),
        "sub" = Sub([Id; 2]),
        "mul" = Mul([Id; 2]),
        "div" = Div([Id; 2]),
        "rem" = Rem([Id; 2]),
        "min" = Min([Id; 2]),
        "max" = Max([Id; 2]),
        "abs_diff" = AbsDiff([Id; 2]),
        "select" = Select([Id; 3]),
        Const(i128),
        Var(Symbol),
    }
}

/// Sound closed interval `[lo, hi]` inferred for every e-class.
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

/// 32-lane deterministic characteristic vector of sample outputs for an e-class.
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

/// Domain assumptions passed into [`KernelAnalysis`] for interval and `Cvec` evaluation.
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
            let clamped = clamp_to_bound(raw, bound);
            corners.push(clamped);
            *lane = Some(clamped);
        }
        Cvec(lanes)
    }
}

fn clamp_to_bound(val: i64, bound: IntervalBound) -> i64 {
    let lo = i64::try_from(bound.lo).unwrap_or(i64::MIN);
    let hi = i64::try_from(bound.hi).unwrap_or(i64::MAX);
    val.clamp(lo, hi)
}

/// E-class analysis payload tracking interval bounds and characteristic vectors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelData {
    pub bound: IntervalBound,
    pub cvec: Cvec,
    pub has_const: bool,
}

/// `egg` analysis computing sound [`IntervalBound`] and 32-lane [`Cvec`] per e-class.
#[derive(Debug, Clone, Default)]
pub struct KernelAnalysis {
    context: Arc<AnalysisContext>,
}

impl KernelAnalysis {
    /// Creates an analysis instance configured with domain bounds and RNG seed.
    #[must_use]
    pub fn new(context: AnalysisContext) -> Self {
        Self {
            context: Arc::new(context),
        }
    }

    /// Returns a reference to the active [`AnalysisContext`].
    #[must_use]
    pub fn context(&self) -> &AnalysisContext {
        &self.context
    }
}

impl Analysis<KernelLang> for KernelAnalysis {
    type Data = KernelData;

    fn make(egraph: &EGraph<KernelLang, Self>, enode: &KernelLang) -> Self::Data {
        let bound_of = |id: &Id| egraph[*id].data.bound;
        let cvec_of = |id: &Id| egraph[*id].data.cvec;

        match enode {
            KernelLang::Const(v) => KernelData {
                bound: IntervalBound::exact(*v),
                cvec: Cvec::splat(*v),
                has_const: true,
            },
            KernelLang::Var(sym) => KernelData {
                bound: egraph.analysis.context.var_bound(sym.as_str()),
                cvec: egraph.analysis.context.var_cvec(sym.as_str()),
                has_const: false,
            },
            _ => {
                let bound = eval_interval(enode, bound_of);
                let cvec = eval_cvec(enode, cvec_of);
                KernelData {
                    bound,
                    cvec,
                    has_const: false,
                }
            }
        }
    }

    fn merge(&mut self, to: &mut Self::Data, from: Self::Data) -> DidMerge {
        let old = to.clone();
        to.bound = to.bound.intersect(from.bound);
        to.cvec = to.cvec.merge_with(from.cvec);
        to.has_const |= from.has_const;
        DidMerge(*to != old, *to != from)
    }

    fn modify(egraph: &mut EGraph<KernelLang, Self>, id: Id) {
        if let Some(c) = egraph[id].data.bound.as_constant()
            && !egraph[id].data.has_const
        {
            let cid = egraph.add(KernelLang::Const(c));
            egraph.union(id, cid);
            egraph[id].data.has_const = true;
        }
    }
}

/// Evaluates one `KernelLang` operator over concrete `i128` operands.
#[must_use]
pub fn eval_op_i128(op: &KernelLang, args: &[Option<i128>]) -> Option<i128> {
    match op {
        KernelLang::Const(v) => Some(*v),
        KernelLang::Var(_) => None,
        KernelLang::Not(_) => Some(!args.first().copied()??),
        KernelLang::Neg(_) => args.first().copied()??.checked_neg(),
        KernelLang::And(_) => Some(args.first().copied()?? & args.get(1).copied()??),
        KernelLang::Or(_) => Some(args.first().copied()?? | args.get(1).copied()??),
        KernelLang::Xor(_) => Some(args.first().copied()?? ^ args.get(1).copied()??),
        KernelLang::Shl(_) => {
            let a = args.first().copied()??;
            let k = args.get(1).copied()??;
            if !(0..=62).contains(&k) {
                return None;
            }
            a.checked_shl(k as u32)
                .filter(|v| v.unsigned_abs() <= (MAX_ABS_BOUND as u128))
        }
        KernelLang::Shr(_) => {
            let a = args.first().copied()??;
            let k = args.get(1).copied()??;
            if !(0..=62).contains(&k) {
                return None;
            }
            Some(a >> (k as u32))
        }
        KernelLang::Popcnt(_) => {
            let a = args.first().copied()??;
            // Python `bit_count()` counts ones of `abs(a)`, differing from fixed-width signed `count_ones()`.
            (a >= 0).then_some(a.count_ones() as i128)
        }
        KernelLang::Tzcnt(_) => {
            let a = args.first().copied()??;
            if a == 0 {
                None
            } else {
                Some(a.trailing_zeros() as i128)
            }
        }
        KernelLang::BitLen(_) => {
            let a = args.first().copied()??;
            Some(bit_length_i128(a))
        }
        KernelLang::ClearLsb(_) => {
            let a = args.first().copied()??;
            Some(a & a.checked_sub(1)?)
        }
        KernelLang::IsolateLsb(_) => {
            let a = args.first().copied()??;
            Some(a & a.checked_neg()?)
        }
        KernelLang::LsbIndexPlus1(_) => {
            let a = args.first().copied()??;
            Some(if a == 0 {
                0
            } else {
                (a.trailing_zeros() as i128) + 1
            })
        }
        KernelLang::Add(_) => args.first().copied()??.checked_add(args.get(1).copied()??),
        KernelLang::Sub(_) => args.first().copied()??.checked_sub(args.get(1).copied()??),
        KernelLang::Mul(_) => args.first().copied()??.checked_mul(args.get(1).copied()??),
        KernelLang::Div(_) => {
            let a = args.first().copied()??;
            let b = args.get(1).copied()??;
            if b == 0 { None } else { a.checked_div(b) }
        }
        KernelLang::Rem(_) => {
            let a = args.first().copied()??;
            let b = args.get(1).copied()??;
            if b == 0 { None } else { a.checked_rem(b) }
        }
        KernelLang::Min(_) => Some(args.first().copied()??.min(args.get(1).copied()??)),
        KernelLang::Max(_) => Some(args.first().copied()??.max(args.get(1).copied()??)),
        KernelLang::AbsDiff(_) => {
            let a = args.first().copied()??;
            let b = args.get(1).copied()??;
            a.checked_sub(b).and_then(i128::checked_abs)
        }
        KernelLang::Select(_) => {
            let c = args.first().copied()??;
            let t = args.get(1).copied()??;
            let f = args.get(2).copied()??;
            Some(if c != 0 { t } else { f })
        }
    }
}

/// Evaluates an entire `RecExpr<KernelLang>` under concrete variable bindings.
#[must_use]
pub fn eval_expr(expr: &RecExpr<KernelLang>, env: &BTreeMap<String, i128>) -> Option<i128> {
    let nodes = expr.as_ref();
    let mut vals: Vec<Option<i128>> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let v = match node {
            KernelLang::Const(c) => Some(*c),
            KernelLang::Var(sym) => env.get(sym.as_str()).copied(),
            _ => {
                let mut args = [None; 3];
                let mut idx = 0;
                for child in node.children() {
                    if idx < args.len() {
                        args[idx] = vals[usize::from(*child)];
                    }
                    idx += 1;
                }
                eval_op_i128(node, &args[..idx])
            }
        };
        vals.push(v);
    }
    vals.last().copied().flatten()
}

/// Python-compatible `int.bit_length()` computed in `i128`.
#[must_use]
pub const fn bit_length_i128(x: i128) -> i128 {
    let mag = x.unsigned_abs();
    if mag == 0 {
        0
    } else {
        (128 - mag.leading_zeros()) as i128
    }
}

fn eval_cvec(enode: &KernelLang, cvec_of: impl Fn(&Id) -> Cvec) -> Cvec {
    let mut out = [None; CVEC_LEN];
    let children = enode.children();
    let child_vecs: Vec<Cvec> = children.iter().map(cvec_of).collect();
    for (lane, slot) in out.iter_mut().enumerate() {
        let mut args = [None; 3];
        for (i, cv) in child_vecs.iter().enumerate() {
            if i < args.len() {
                args[i] = cv.0[lane].map(i128::from);
            }
        }
        *slot = eval_op_i128(enode, &args[..child_vecs.len()]).and_then(|v| i64::try_from(v).ok());
    }
    Cvec(out)
}

fn eval_interval(enode: &KernelLang, bound_of: impl Fn(&Id) -> IntervalBound) -> IntervalBound {
    match enode {
        KernelLang::Const(v) => IntervalBound::exact(*v),
        KernelLang::Var(_) => IntervalBound::top_signed(),
        KernelLang::Not(a) => {
            let ba = bound_of(a);
            IntervalBound {
                lo: ba.hi.saturating_neg().saturating_sub(1),
                hi: ba.lo.saturating_neg().saturating_sub(1),
            }
            .clamped()
        }
        KernelLang::Neg(a) => {
            let ba = bound_of(a);
            IntervalBound {
                lo: ba.hi.saturating_neg(),
                hi: ba.lo.saturating_neg(),
            }
            .clamped()
        }
        KernelLang::And([a, b]) => {
            let (ba, bb) = (bound_of(a), bound_of(b));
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
            let (ba, bb) = (bound_of(a), bound_of(b));
            if let (Some(va), Some(vb)) = (ba.as_constant(), bb.as_constant()) {
                return IntervalBound::exact(va | vb);
            }
            if ba.is_non_negative() && bb.is_non_negative() {
                let hi_bits = bit_length_i128(ba.hi.max(bb.hi)) as u32;
                let hi = if hi_bits >= 126 {
                    MAX_ABS_BOUND
                } else {
                    (1i128 << hi_bits) - 1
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
            let (ba, bb) = (bound_of(a), bound_of(b));
            if let (Some(va), Some(vb)) = (ba.as_constant(), bb.as_constant()) {
                return IntervalBound::exact(va ^ vb);
            }
            if ba.is_non_negative() && bb.is_non_negative() {
                let hi_bits = bit_length_i128(ba.hi.max(bb.hi)) as u32;
                let hi = if hi_bits >= 126 {
                    MAX_ABS_BOUND
                } else {
                    (1i128 << hi_bits) - 1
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
            let (ba, bk) = (bound_of(a), bound_of(k));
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
            let (ba, bk) = (bound_of(a), bound_of(k));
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
            let ba = bound_of(a);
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
            let ba = bound_of(a);
            if let Some(v) = ba.as_constant()
                && v != 0
            {
                return IntervalBound::exact(v.trailing_zeros() as i128);
            }
            IntervalBound { lo: 0, hi: 63 }
        }
        KernelLang::BitLen(a) => {
            let ba = bound_of(a);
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
            let ba = bound_of(a);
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
            let ba = bound_of(a);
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
            let ba = bound_of(a);
            if let Some(v) = ba.as_constant() {
                return IntervalBound::exact(if v == 0 {
                    0
                } else {
                    (v.trailing_zeros() as i128) + 1
                });
            }
            if ba.is_nonzero() {
                IntervalBound { lo: 1, hi: 64 }
            } else {
                IntervalBound { lo: 0, hi: 64 }
            }
        }
        KernelLang::Add([a, b]) => {
            let (ba, bb) = (bound_of(a), bound_of(b));
            IntervalBound {
                lo: ba.lo.saturating_add(bb.lo),
                hi: ba.hi.saturating_add(bb.hi),
            }
            .clamped()
        }
        KernelLang::Sub([a, b]) => {
            let (ba, bb) = (bound_of(a), bound_of(b));
            IntervalBound {
                lo: ba.lo.saturating_sub(bb.hi),
                hi: ba.hi.saturating_sub(bb.lo),
            }
            .clamped()
        }
        KernelLang::Mul([a, b]) => {
            let (ba, bb) = (bound_of(a), bound_of(b));
            let corners = [
                ba.lo.saturating_mul(bb.lo),
                ba.lo.saturating_mul(bb.hi),
                ba.hi.saturating_mul(bb.lo),
                ba.hi.saturating_mul(bb.hi),
            ];
            let lo = corners.into_iter().min().unwrap_or(0);
            let hi = corners.into_iter().max().unwrap_or(0);
            IntervalBound { lo, hi }.clamped()
        }
        KernelLang::Div([a, b]) => {
            let (ba, bb) = (bound_of(a), bound_of(b));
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
            let (ba, bb) = (bound_of(a), bound_of(b));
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
        KernelLang::Min([a, b]) => {
            let (ba, bb) = (bound_of(a), bound_of(b));
            IntervalBound {
                lo: ba.lo.min(bb.lo),
                hi: ba.hi.min(bb.hi),
            }
        }
        KernelLang::Max([a, b]) => {
            let (ba, bb) = (bound_of(a), bound_of(b));
            IntervalBound {
                lo: ba.lo.max(bb.lo),
                hi: ba.hi.max(bb.hi),
            }
        }
        KernelLang::AbsDiff([a, b]) => {
            let (ba, bb) = (bound_of(a), bound_of(b));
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
        KernelLang::Select([c, t, f]) => {
            let (bc, bt, bf) = (bound_of(c), bound_of(t), bound_of(f));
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
    }
}
