//! `KernelLang` flat IR, `KernelExpr` container, exact `i128` semantics, and S-expression parsing.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

pub(crate) use crate::eqsat::analysis::compute_expr_bounds;
pub use crate::eqsat::analysis::{AnalysisContext, Cvec, IntervalBound, KernelData};
use crate::eqsat::rules::DEFAULT_LOOP_CARRIED_VARS;

/// Number of deterministic lanes in each characteristic vector (`Cvec`).
pub const CVEC_LEN: usize = 32;

/// Conservative finite ceiling used for unbounded non-negative or signed integer intervals.
pub const MAX_ABS_BOUND: i128 = i64::MAX as i128;

/// Bit-level, integer, CPython-packing, and structured RVSDG kernel IR rewritten by `egglog`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum KernelLang {
    And([usize; 2]),
    Or([usize; 2]),
    Xor([usize; 2]),
    Not(usize),
    Neg(usize),
    Shl([usize; 2]),
    Shr([usize; 2]),
    Popcnt(usize),
    Tzcnt(usize),
    WordPopcnt(usize),
    WordTzcnt(usize),
    BitLen(usize),
    ClearLsb(usize),
    IsolateLsb(usize),
    LsbIndexPlus1(usize),
    Add([usize; 2]),
    Sub([usize; 2]),
    Mul([usize; 2]),
    Div([usize; 2]),
    Rem([usize; 2]),
    FloorDiv([usize; 2]),
    FloorMod([usize; 2]),
    Min([usize; 2]),
    Max([usize; 2]),
    AbsDiff([usize; 2]),
    Select([usize; 3]),
    /// Packed 64-bit sort key `((w << 28) | (u << 14) | v)` for CPython `unsafe_long_compare`.
    PackTriple([usize; 3]),
    /// Structured RVSDG loop region `(loop init cond body)` (`Theta`).
    Loop([usize; 3]),
    /// Structured RVSDG conditional region `(gamma pred then_br else_br)` (`Phi`).
    Gamma([usize; 3]),
    /// Scoped binding `(let name bound_expr body_expr)` supporting LICM and CSE.
    Let(String, [usize; 2]),
    Const(i128),
    Var(String),
}

impl KernelLang {
    /// Returns the canonical S-expression operator name for non-leaf nodes.
    #[must_use]
    pub const fn op_name(&self) -> &'static str {
        match self {
            Self::And(_) => "and",
            Self::Or(_) => "or",
            Self::Xor(_) => "xor",
            Self::Not(_) => "not",
            Self::Neg(_) => "neg",
            Self::Shl(_) => "shl",
            Self::Shr(_) => "shr",
            Self::Popcnt(_) => "popcnt",
            Self::Tzcnt(_) => "tzcnt",
            Self::WordPopcnt(_) => "word_popcnt",
            Self::WordTzcnt(_) => "word_tzcnt",
            Self::BitLen(_) => "bit_len",
            Self::ClearLsb(_) => "clear_lsb",
            Self::IsolateLsb(_) => "isolate_lsb",
            Self::LsbIndexPlus1(_) => "lsb_index_plus1",
            Self::Add(_) => "add",
            Self::Sub(_) => "sub",
            Self::Mul(_) => "mul",
            Self::Div(_) => "div",
            Self::Rem(_) => "rem",
            Self::FloorDiv(_) => "floordiv",
            Self::FloorMod(_) => "floormod",
            Self::Min(_) => "min",
            Self::Max(_) => "max",
            Self::AbsDiff(_) => "abs_diff",
            Self::Select(_) => "select",
            Self::PackTriple(_) => "pack_triple",
            Self::Loop(_) => "loop",
            Self::Gamma(_) => "gamma",
            Self::Let(_, _) => "let",
            Self::Const(_) => "const",
            Self::Var(_) => "var",
        }
    }

    /// Returns the matching `egglog` constructor name for this IR variant.
    #[must_use]
    pub const fn egglog_ctor(&self) -> &'static str {
        match self {
            Self::And(_) => "And",
            Self::Or(_) => "Or",
            Self::Xor(_) => "Xor",
            Self::Not(_) => "Not",
            Self::Neg(_) => "Neg",
            Self::Shl(_) => "Shl",
            Self::Shr(_) => "Shr",
            Self::Popcnt(_) => "Popcnt",
            Self::Tzcnt(_) => "Tzcnt",
            Self::WordPopcnt(_) => "WordPopcnt",
            Self::WordTzcnt(_) => "WordTzcnt",
            Self::BitLen(_) => "BitLen",
            Self::ClearLsb(_) => "ClearLsb",
            Self::IsolateLsb(_) => "IsolateLsb",
            Self::LsbIndexPlus1(_) => "LsbIndexPlus1",
            Self::Add(_) => "Add",
            Self::Sub(_) => "Sub",
            Self::Mul(_) => "Mul",
            Self::Div(_) => "Div",
            Self::Rem(_) => "Rem",
            Self::FloorDiv(_) => "FloorDiv",
            Self::FloorMod(_) => "FloorMod",
            Self::Min(_) => "Min",
            Self::Max(_) => "Max",
            Self::AbsDiff(_) => "AbsDiff",
            Self::Select(_) => "Select",
            Self::PackTriple(_) => "PackTriple",
            Self::Loop(_) => "Loop",
            Self::Gamma(_) => "Gamma",
            Self::Let(_, _) => "Let",
            Self::Const(_) => "Const",
            Self::Var(_) => "Var",
        }
    }

    /// Returns child node indices referenced by this IR node.
    #[must_use]
    pub fn children(&self) -> &[usize] {
        match self {
            Self::Const(_) | Self::Var(_) => &[],
            Self::Not(a)
            | Self::Neg(a)
            | Self::Popcnt(a)
            | Self::Tzcnt(a)
            | Self::WordPopcnt(a)
            | Self::WordTzcnt(a)
            | Self::BitLen(a)
            | Self::ClearLsb(a)
            | Self::IsolateLsb(a)
            | Self::LsbIndexPlus1(a) => std::slice::from_ref(a),
            Self::And(cs)
            | Self::Or(cs)
            | Self::Xor(cs)
            | Self::Shl(cs)
            | Self::Shr(cs)
            | Self::Add(cs)
            | Self::Sub(cs)
            | Self::Mul(cs)
            | Self::Div(cs)
            | Self::Rem(cs)
            | Self::FloorDiv(cs)
            | Self::FloorMod(cs)
            | Self::Min(cs)
            | Self::Max(cs)
            | Self::AbsDiff(cs)
            | Self::Let(_, cs) => cs.as_slice(),
            Self::Select(cs) | Self::PackTriple(cs) | Self::Loop(cs) | Self::Gamma(cs) => {
                cs.as_slice()
            }
        }
    }

    /// Returns `true` when this node is a constant or variable leaf.
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        matches!(self, Self::Const(_) | Self::Var(_))
    }

    /// Rebuilds this node after mapping every child node index through `f`.
    #[must_use]
    pub fn map_children(&self, mut f: impl FnMut(usize) -> usize) -> Self {
        match self {
            Self::And([a, b]) => Self::And([f(*a), f(*b)]),
            Self::Or([a, b]) => Self::Or([f(*a), f(*b)]),
            Self::Xor([a, b]) => Self::Xor([f(*a), f(*b)]),
            Self::Not(a) => Self::Not(f(*a)),
            Self::Neg(a) => Self::Neg(f(*a)),
            Self::Shl([a, b]) => Self::Shl([f(*a), f(*b)]),
            Self::Shr([a, b]) => Self::Shr([f(*a), f(*b)]),
            Self::Popcnt(a) => Self::Popcnt(f(*a)),
            Self::Tzcnt(a) => Self::Tzcnt(f(*a)),
            Self::WordPopcnt(a) => Self::WordPopcnt(f(*a)),
            Self::WordTzcnt(a) => Self::WordTzcnt(f(*a)),
            Self::BitLen(a) => Self::BitLen(f(*a)),
            Self::ClearLsb(a) => Self::ClearLsb(f(*a)),
            Self::IsolateLsb(a) => Self::IsolateLsb(f(*a)),
            Self::LsbIndexPlus1(a) => Self::LsbIndexPlus1(f(*a)),
            Self::Add([a, b]) => Self::Add([f(*a), f(*b)]),
            Self::Sub([a, b]) => Self::Sub([f(*a), f(*b)]),
            Self::Mul([a, b]) => Self::Mul([f(*a), f(*b)]),
            Self::Div([a, b]) => Self::Div([f(*a), f(*b)]),
            Self::Rem([a, b]) => Self::Rem([f(*a), f(*b)]),
            Self::FloorDiv([a, b]) => Self::FloorDiv([f(*a), f(*b)]),
            Self::FloorMod([a, b]) => Self::FloorMod([f(*a), f(*b)]),
            Self::Min([a, b]) => Self::Min([f(*a), f(*b)]),
            Self::Max([a, b]) => Self::Max([f(*a), f(*b)]),
            Self::AbsDiff([a, b]) => Self::AbsDiff([f(*a), f(*b)]),
            Self::Select([a, b, c]) => Self::Select([f(*a), f(*b), f(*c)]),
            Self::PackTriple([a, b, c]) => Self::PackTriple([f(*a), f(*b), f(*c)]),
            Self::Loop([a, b, c]) => Self::Loop([f(*a), f(*b), f(*c)]),
            Self::Gamma([a, b, c]) => Self::Gamma([f(*a), f(*b), f(*c)]),
            Self::Let(name, [val, body]) => Self::Let(name.clone(), [f(*val), f(*body)]),
            Self::Const(v) => Self::Const(*v),
            Self::Var(name) => Self::Var(name.clone()),
        }
    }

    /// Constructs a node from an operator name and child indices (excluding `let`/`const`/`var`).
    pub fn from_op(op: &str, children: &[usize]) -> Result<Self, String> {
        let unary = || -> Result<usize, String> {
            match children {
                [a] => Ok(*a),
                _ => Err(format!(
                    "operator '{op}' expects 1 arg, got {}",
                    children.len()
                )),
            }
        };
        let binary = || -> Result<[usize; 2], String> {
            match children {
                [a, b] => Ok([*a, *b]),
                _ => Err(format!(
                    "operator '{op}' expects 2 args, got {}",
                    children.len()
                )),
            }
        };
        let ternary = || -> Result<[usize; 3], String> {
            match children {
                [a, b, c] => Ok([*a, *b, *c]),
                _ => Err(format!(
                    "operator '{op}' expects 3 args, got {}",
                    children.len()
                )),
            }
        };
        match op {
            "and" => Ok(Self::And(binary()?)),
            "or" => Ok(Self::Or(binary()?)),
            "xor" => Ok(Self::Xor(binary()?)),
            "not" => Ok(Self::Not(unary()?)),
            "neg" => Ok(Self::Neg(unary()?)),
            "shl" => Ok(Self::Shl(binary()?)),
            "shr" => Ok(Self::Shr(binary()?)),
            "popcnt" => Ok(Self::Popcnt(unary()?)),
            "tzcnt" => Ok(Self::Tzcnt(unary()?)),
            "word_popcnt" => Ok(Self::WordPopcnt(unary()?)),
            "word_tzcnt" => Ok(Self::WordTzcnt(unary()?)),
            "bit_len" => Ok(Self::BitLen(unary()?)),
            "clear_lsb" => Ok(Self::ClearLsb(unary()?)),
            "isolate_lsb" => Ok(Self::IsolateLsb(unary()?)),
            "lsb_index_plus1" => Ok(Self::LsbIndexPlus1(unary()?)),
            "add" => Ok(Self::Add(binary()?)),
            "sub" => Ok(Self::Sub(binary()?)),
            "mul" => Ok(Self::Mul(binary()?)),
            "div" => Ok(Self::Div(binary()?)),
            "rem" => Ok(Self::Rem(binary()?)),
            "floordiv" => Ok(Self::FloorDiv(binary()?)),
            "floormod" => Ok(Self::FloorMod(binary()?)),
            "min" => Ok(Self::Min(binary()?)),
            "max" => Ok(Self::Max(binary()?)),
            "abs_diff" => Ok(Self::AbsDiff(binary()?)),
            "select" => Ok(Self::Select(ternary()?)),
            "pack_triple" => Ok(Self::PackTriple(ternary()?)),
            "loop" => Ok(Self::Loop(ternary()?)),
            "gamma" => Ok(Self::Gamma(ternary()?)),
            _ => Err(format!("unknown KernelLang operator '{op}'")),
        }
    }
}

/// Flat post-order DAG/AST of [`KernelLang`] nodes where the last element is the root.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct KernelExpr {
    nodes: Vec<KernelLang>,
}

impl KernelExpr {
    /// Creates an empty expression container.
    #[must_use]
    pub const fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Appends a node and returns its index in the flat arena.
    pub fn add(&mut self, node: KernelLang) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(node);
        idx
    }

    /// Returns the stored nodes in topological post-order.
    #[must_use]
    pub fn nodes(&self) -> &[KernelLang] {
        &self.nodes
    }

    /// Returns the root node index if non-empty.
    #[must_use]
    pub fn root(&self) -> Option<usize> {
        self.nodes.len().checked_sub(1)
    }

    /// Returns the number of nodes in the arena.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` when the expression contains no nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

impl AsRef<[KernelLang]> for KernelExpr {
    fn as_ref(&self) -> &[KernelLang] {
        &self.nodes
    }
}

impl fmt::Display for KernelExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(root) = self.root() {
            fmt_sexpr_node(&self.nodes, root, f)
        } else {
            Ok(())
        }
    }
}

fn fmt_sexpr_node(nodes: &[KernelLang], idx: usize, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match &nodes[idx] {
        KernelLang::Const(v) => write!(f, "{v}"),
        KernelLang::Var(name) => write!(f, "{name}"),
        KernelLang::Let(name, [val, body]) => {
            write!(f, "(let {name} ")?;
            fmt_sexpr_node(nodes, *val, f)?;
            write!(f, " ")?;
            fmt_sexpr_node(nodes, *body, f)?;
            write!(f, ")")
        }
        other => {
            write!(f, "({}", other.op_name())?;
            for &child in other.children() {
                write!(f, " ")?;
                fmt_sexpr_node(nodes, child, f)?;
            }
            write!(f, ")")
        }
    }
}

impl FromStr for KernelExpr {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let tokens = tokenize_sexpr_raw(s)?;
        let mut pos = 0usize;
        let mut expr = Self::new();
        let _root = parse_sexpr_into(&tokens, &mut pos, &mut expr)?;
        if pos != tokens.len() {
            return Err(format!("unexpected trailing token {:?}", tokens[pos]));
        }
        Ok(expr)
    }
}

/// Splits an S-expression string into parentheses and atoms.
pub(crate) fn tokenize_sexpr_raw(input: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in input.chars() {
        if ch == '(' || ch == ')' {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else if ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    if tokens.is_empty() {
        return Err("empty S-expression".to_owned());
    }
    Ok(tokens)
}

fn parse_sexpr_into(
    tokens: &[String],
    pos: &mut usize,
    out: &mut KernelExpr,
) -> Result<usize, String> {
    let Some(tok) = tokens.get(*pos) else {
        return Err("unexpected end of S-expression".to_owned());
    };
    if tok == ")" {
        return Err("unexpected ')'".to_owned());
    }
    if tok != "(" {
        *pos += 1;
        let node = if let Ok(v) = tok.parse::<i128>() {
            KernelLang::Const(v)
        } else {
            KernelLang::Var(tok.clone())
        };
        return Ok(out.add(node));
    }
    *pos += 1;
    let Some(head) = tokens.get(*pos).cloned() else {
        return Err("missing operator after '('".to_owned());
    };
    if head == "(" || head == ")" {
        return Err(format!("invalid operator head {head:?}"));
    }
    *pos += 1;
    if head == "let" {
        let Some(name) = tokens.get(*pos).cloned() else {
            return Err("missing binding name in '(let name val body)'".to_owned());
        };
        if name == "(" || name == ")" {
            return Err(format!("invalid let binding name {name:?}"));
        }
        *pos += 1;
        let val = parse_sexpr_into(tokens, pos, out)?;
        let body = parse_sexpr_into(tokens, pos, out)?;
        if tokens.get(*pos).map(String::as_str) != Some(")") {
            return Err("expected ')' closing '(let name val body)'".to_owned());
        }
        *pos += 1;
        return Ok(out.add(KernelLang::Let(name, [val, body])));
    }
    let mut children = Vec::new();
    while let Some(next) = tokens.get(*pos) {
        if next == ")" {
            *pos += 1;
            let node = KernelLang::from_op(&head, &children)?;
            return Ok(out.add(node));
        }
        children.push(parse_sexpr_into(tokens, pos, out)?);
    }
    Err("unclosed '(' in S-expression".to_owned())
}

/// Evaluates one `KernelLang` operator over concrete `i128` operands.
#[must_use]
pub fn eval_op_i128(op: &KernelLang, args: &[Option<i128>]) -> Option<i128> {
    match op {
        KernelLang::Const(v) => Some(*v),
        KernelLang::Var(_) | KernelLang::Loop(_) => None,
        KernelLang::Not(_) => Some(!args.first().copied()??),
        KernelLang::Neg(_) => args.first().copied()??.checked_neg(),
        KernelLang::And(_) => Some(args.first().copied()?? & args.get(1).copied()??),
        KernelLang::Or(_) => Some(args.first().copied()?? | args.get(1).copied()??),
        KernelLang::Xor(_) => Some(args.first().copied()?? ^ args.get(1).copied()??),
        KernelLang::Shl(_) => {
            let (a, k) = (args.first().copied()??, args.get(1).copied()??);
            if !(0..=62).contains(&k) {
                return None;
            }
            a.checked_shl(k as u32)
                .filter(|v| v.unsigned_abs() <= (MAX_ABS_BOUND as u128))
        }
        KernelLang::Shr(_) => {
            let (a, k) = (args.first().copied()??, args.get(1).copied()??);
            if !(0..=62).contains(&k) {
                None
            } else {
                Some(a >> (k as u32))
            }
        }
        KernelLang::Popcnt(_) => {
            let a = args.first().copied()??;
            (a >= 0).then_some(a.count_ones() as i128)
        }
        KernelLang::Tzcnt(_) => {
            let a = args.first().copied()??;
            (a != 0).then_some(a.trailing_zeros() as i128)
        }
        KernelLang::WordPopcnt(_) => {
            let a = args.first().copied()??;
            Some((a as i64 as u64).count_ones() as i128)
        }
        KernelLang::WordTzcnt(_) => {
            let a = args.first().copied()??;
            Some((a as i64 as u64).trailing_zeros() as i128)
        }
        KernelLang::BitLen(_) => Some(bit_length_i128(args.first().copied()??)),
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
            let (a, b) = (args.first().copied()??, args.get(1).copied()??);
            if b == 0 { None } else { a.checked_div(b) }
        }
        KernelLang::Rem(_) => {
            let (a, b) = (args.first().copied()??, args.get(1).copied()??);
            if b == 0 { None } else { a.checked_rem(b) }
        }
        KernelLang::FloorDiv(_) => floor_div_i128(args.first().copied()??, args.get(1).copied()??),
        KernelLang::FloorMod(_) => floor_mod_i128(args.first().copied()??, args.get(1).copied()??),
        KernelLang::Min(_) => Some(args.first().copied()??.min(args.get(1).copied()??)),
        KernelLang::Max(_) => Some(args.first().copied()??.max(args.get(1).copied()??)),
        KernelLang::AbsDiff(_) => {
            let (a, b) = (args.first().copied()??, args.get(1).copied()??);
            a.checked_sub(b).and_then(i128::checked_abs)
        }
        KernelLang::Select(_) | KernelLang::Gamma(_) => {
            let (c, t, f) = (
                args.first().copied()??,
                args.get(1).copied()??,
                args.get(2).copied()??,
            );
            Some(if c != 0 { t } else { f })
        }
        KernelLang::PackTriple(_) => {
            let (w, u, v) = (
                args.first().copied()??,
                args.get(1).copied()??,
                args.get(2).copied()??,
            );
            Some(w.checked_shl(28)? | u.checked_shl(14)? | v)
        }
        KernelLang::Let(_, _) => args.get(1).copied().flatten(),
    }
}

/// Evaluates an entire [`KernelExpr`] under concrete variable bindings (scoped `Let`, lazy
/// `Gamma`, and conservative `None` for `Loop`).
#[must_use]
pub fn eval_expr(expr: &KernelExpr, env: &BTreeMap<String, i128>) -> Option<i128> {
    let root = expr.root()?;
    let mut scoped = env.clone();
    eval_expr_rec(expr.nodes(), root, &mut scoped)
}

fn eval_expr_rec(
    nodes: &[KernelLang],
    idx: usize,
    env: &mut BTreeMap<String, i128>,
) -> Option<i128> {
    match &nodes[idx] {
        KernelLang::Const(c) => Some(*c),
        KernelLang::Var(name) => env.get(name).copied(),
        KernelLang::Loop(_) => None,
        KernelLang::Gamma([p, t, f]) => {
            let pred = eval_expr_rec(nodes, *p, env)?;
            eval_expr_rec(nodes, if pred != 0 { *t } else { *f }, env)
        }
        KernelLang::Let(name, [val, body]) => {
            let bound = eval_expr_rec(nodes, *val, env)?;
            let prev = env.insert(name.clone(), bound);
            let out = eval_expr_rec(nodes, *body, env);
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
        op => {
            let mut args = [None; 3];
            let children = op.children();
            for (i, &c) in children.iter().enumerate() {
                if i < args.len() {
                    args[i] = eval_expr_rec(nodes, c, env);
                }
            }
            eval_op_i128(op, &args[..children.len()])
        }
    }
}

/// Python-exact floor integer division in `i128` (returns `None` on zero or overflow).
#[must_use]
pub(crate) fn floor_div_i128(a: i128, b: i128) -> Option<i128> {
    if b == 0 {
        return None;
    }
    let q = a.checked_div(b)?;
    let r = a.checked_rem(b)?;
    if r != 0 && ((r < 0) != (b < 0)) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}

/// Python-exact floor integer remainder in `i128` (returns `None` on zero or overflow).
#[must_use]
pub(crate) fn floor_mod_i128(a: i128, b: i128) -> Option<i128> {
    if b == 0 {
        return None;
    }
    let r = a.checked_rem(b)?;
    if r != 0 && ((r < 0) != (b < 0)) {
        r.checked_add(b)
    } else {
        Some(r)
    }
}

/// Alpha-renames every `Let`-bound variable in `expr` to a fresh collision-free name
/// disjoint from all free variables, original binders, loop-carried variables, and sibling `Let`s.
#[must_use]
pub(crate) fn alpha_rename_lets(expr: &KernelExpr) -> KernelExpr {
    let nodes = expr.nodes();
    if nodes.is_empty() || !nodes.iter().any(|n| matches!(n, KernelLang::Let(_, _))) {
        return expr.clone();
    }
    let Some(root) = expr.root() else {
        return expr.clone();
    };
    let mut used = BTreeSet::new();
    for node in nodes {
        match node {
            KernelLang::Var(v) => {
                used.insert(v.clone());
            }
            KernelLang::Let(name, _) => {
                used.insert(name.clone());
            }
            _ => {}
        }
    }
    for &carried in DEFAULT_LOOP_CARRIED_VARS {
        used.insert(carried.to_owned());
    }
    let mut free_vars: Vec<BTreeSet<String>> = vec![BTreeSet::new(); nodes.len()];
    for (idx, node) in nodes.iter().enumerate() {
        let fv = match node {
            KernelLang::Const(_) => BTreeSet::new(),
            KernelLang::Var(v) => BTreeSet::from([v.clone()]),
            KernelLang::Let(name, [val, body]) => {
                let mut s = free_vars[*val].clone();
                s.extend(
                    free_vars[*body]
                        .iter()
                        .filter(|v| v.as_str() != name)
                        .cloned(),
                );
                s
            }
            KernelLang::Loop([init, cond, body]) => {
                let mut s = free_vars[*init].clone();
                for &c in [cond, body] {
                    s.extend(
                        free_vars[c]
                            .iter()
                            .filter(|v| !DEFAULT_LOOP_CARRIED_VARS.contains(&v.as_str()))
                            .cloned(),
                    );
                }
                s
            }
            other => {
                let mut s = BTreeSet::new();
                for &c in other.children() {
                    s.extend(free_vars[c].iter().cloned());
                }
                s
            }
        };
        free_vars[idx] = fv;
    }
    let mut renamer = AlphaRenamer {
        nodes,
        free_vars: &free_vars,
        env: BTreeMap::new(),
        used,
        counter: 0,
        memo: BTreeMap::new(),
        out: KernelExpr::new(),
    };
    let _new_root = renamer.rename(root);
    renamer.out
}

struct AlphaRenamer<'a> {
    nodes: &'a [KernelLang],
    free_vars: &'a [BTreeSet<String>],
    env: BTreeMap<String, String>,
    used: BTreeSet<String>,
    counter: usize,
    memo: BTreeMap<(usize, Vec<(String, String)>), usize>,
    out: KernelExpr,
}

impl AlphaRenamer<'_> {
    fn fresh_name(&mut self, base: &str) -> String {
        let stripped = base.strip_prefix("_let_").unwrap_or(base);
        let stem = stripped.trim_start_matches('_');
        let stem = if stem.is_empty() { "v" } else { stem };
        loop {
            let candidate = format!("_let_{stem}_{}", self.counter);
            self.counter += 1;
            if self.used.insert(candidate.clone()) {
                return candidate;
            }
        }
    }

    fn memo_key(&self, idx: usize) -> (usize, Vec<(String, String)>) {
        let relevant = self.free_vars[idx]
            .iter()
            .filter_map(|v| self.env.get(v).map(|r| (v.clone(), r.clone())))
            .collect();
        (idx, relevant)
    }

    fn rename(&mut self, idx: usize) -> usize {
        let key = self.memo_key(idx);
        if let Some(&cached) = self.memo.get(&key) {
            return cached;
        }
        let built = match &self.nodes[idx] {
            KernelLang::Const(c) => self.out.add(KernelLang::Const(*c)),
            KernelLang::Var(name) => {
                let target = self.env.get(name).cloned().unwrap_or_else(|| name.clone());
                self.out.add(KernelLang::Var(target))
            }
            KernelLang::Let(name, [val, body]) => {
                // Rename `val` in the outer scope before binding the fresh name for `body`.
                let val_new = self.rename(*val);
                let fresh = self.fresh_name(name);
                let prev = self.env.insert(name.clone(), fresh.clone());
                let body_new = self.rename(*body);
                match prev {
                    Some(old) => {
                        self.env.insert(name.clone(), old);
                    }
                    None => {
                        self.env.remove(name);
                    }
                }
                self.out.add(KernelLang::Let(fresh, [val_new, body_new]))
            }
            KernelLang::Loop([init, cond, body]) => {
                let init_new = self.rename(*init);
                let saved: Vec<(String, Option<String>)> = DEFAULT_LOOP_CARRIED_VARS
                    .iter()
                    .map(|&v| (v.to_owned(), self.env.remove(v)))
                    .collect();
                let cond_new = self.rename(*cond);
                let body_new = self.rename(*body);
                for (v, old) in saved {
                    if let Some(prev) = old {
                        self.env.insert(v, prev);
                    }
                }
                self.out
                    .add(KernelLang::Loop([init_new, cond_new, body_new]))
            }
            other => {
                let mapped = other.map_children(|c| self.rename(c));
                self.out.add(mapped)
            }
        };
        self.memo.insert(key, built);
        built
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TfTok {
    Int(i128),
    Ident,
    Op(&'static str),
    LParen,
    RParen,
}

fn tokenize_trap_free(
    expr: &str,
    is_py: bool,
    is_ident: impl Fn(&str) -> bool,
) -> Option<Vec<TfTok>> {
    let (b, mut out, mut i) = (expr.as_bytes(), Vec::new(), 0usize);
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let raw = expr[start..i].replace('_', "");
            let cleaned = if is_py {
                raw.as_str()
            } else {
                strip_rust_int_suffix(&raw)
            };
            let val = if let Some(h) = cleaned
                .strip_prefix("0x")
                .or_else(|| cleaned.strip_prefix("0X"))
            {
                i128::from_str_radix(h, 16).ok()?
            } else if let Some(bi) = cleaned
                .strip_prefix("0b")
                .or_else(|| cleaned.strip_prefix("0B"))
            {
                i128::from_str_radix(bi, 2).ok()?
            } else {
                cleaned.parse::<i128>().ok()?
            };
            out.push(TfTok::Int(val));
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            if !is_ident(&expr[start..i]) {
                return None;
            }
            out.push(TfTok::Ident);
        } else if let Some(pair) = expr.get(i..i + 2).and_then(|p| match p {
            "//" => Some("//"),
            "<<" => Some("<<"),
            ">>" => Some(">>"),
            _ => None,
        }) {
            out.push(TfTok::Op(pair));
            i += 2;
        } else {
            let tok = match c {
                b'(' => TfTok::LParen,
                b')' => TfTok::RParen,
                b'+' => TfTok::Op("+"),
                b'-' => TfTok::Op("-"),
                b'*' => TfTok::Op("*"),
                b'/' => TfTok::Op("/"),
                b'%' => TfTok::Op("%"),
                b'&' => TfTok::Op("&"),
                b'|' => TfTok::Op("|"),
                b'^' => TfTok::Op("^"),
                b'~' => TfTok::Op("~"),
                _ => return None,
            };
            out.push(tok);
            i += 1;
        }
    }
    (!out.is_empty()).then_some(out)
}

fn strip_rust_int_suffix(s: &str) -> &str {
    const SUFFIXES: &[&str] = &[
        "i128", "u128", "isize", "usize", "i64", "u64", "i32", "u32", "i16", "u16", "i8", "u8",
    ];
    SUFFIXES
        .iter()
        .find_map(|suf| s.strip_suffix(suf))
        .unwrap_or(s)
}

struct TfParser<'a> {
    toks: &'a [TfTok],
    pos: usize,
    is_py: bool,
}

impl TfParser<'_> {
    fn peek(&self) -> Option<&TfTok> {
        self.toks.get(self.pos)
    }

    fn op_prec(op: &str) -> Option<u8> {
        match op {
            "|" => Some(1),
            "^" => Some(2),
            "&" => Some(3),
            "<<" | ">>" => Some(4),
            "+" | "-" => Some(5),
            "*" | "/" | "//" | "%" => Some(6),
            _ => None,
        }
    }

    fn parse_bin(&mut self, min_prec: u8) -> Option<Option<i128>> {
        let mut lhs = self.parse_unary()?;
        while let Some(TfTok::Op(op)) = self.peek().copied() {
            let Some(prec) = Self::op_prec(op) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            self.pos += 1;
            let rhs = self.parse_bin(prec + 1)?;
            lhs = match op {
                "<<" | ">>" => {
                    let k = rhs?;
                    if !(0..=62).contains(&k) {
                        return None;
                    }
                    lhs.and_then(|a| {
                        if op == "<<" {
                            a.checked_shl(k as u32)
                        } else {
                            Some(a >> (k as u32))
                        }
                    })
                }
                "/" | "//" | "%" => {
                    let d = rhs?;
                    if d == 0 || (!self.is_py && d == -1) {
                        return None;
                    }
                    lhs.and_then(|a| {
                        if op == "%" {
                            a.checked_rem(d)
                        } else {
                            a.checked_div(d)
                        }
                    })
                }
                "|" => lhs.zip(rhs).map(|(a, b)| a | b),
                "^" => lhs.zip(rhs).map(|(a, b)| a ^ b),
                "&" => lhs.zip(rhs).map(|(a, b)| a & b),
                "+" => lhs.zip(rhs).and_then(|(a, b)| a.checked_add(b)),
                "-" => lhs.zip(rhs).and_then(|(a, b)| a.checked_sub(b)),
                "*" => lhs.zip(rhs).and_then(|(a, b)| a.checked_mul(b)),
                _ => return None,
            };
        }
        Some(lhs)
    }

    fn parse_unary(&mut self) -> Option<Option<i128>> {
        match self.peek().copied()? {
            TfTok::Op("+") => {
                self.pos += 1;
                self.parse_unary()
            }
            TfTok::Op("-") => {
                self.pos += 1;
                Some(self.parse_unary()?.and_then(i128::checked_neg))
            }
            TfTok::Op("~") => {
                self.pos += 1;
                Some(self.parse_unary()?.map(|x| !x))
            }
            TfTok::Int(v) => {
                self.pos += 1;
                Some(Some(v))
            }
            TfTok::Ident => {
                self.pos += 1;
                Some(None)
            }
            TfTok::LParen => {
                self.pos += 1;
                let inner = self.parse_bin(1)?;
                if !matches!(self.peek(), Some(TfTok::RParen)) {
                    return None;
                }
                self.pos += 1;
                Some(inner)
            }
            _ => None,
        }
    }
}

/// Strictly accepts pure integer expressions free of trapping divisions/remainders, negative or
/// oversized shifts, indexing, attribute accesses, and calls.
pub(crate) fn is_trap_free_int_expr(
    expr: &str,
    is_py: bool,
    is_ident: impl Fn(&str) -> bool,
) -> bool {
    let Some(toks) = tokenize_trap_free(expr, is_py, is_ident) else {
        return false;
    };
    let mut parser = TfParser {
        toks: &toks,
        pos: 0,
        is_py,
    };
    parser.parse_bin(1).is_some() && parser.pos == toks.len()
}
