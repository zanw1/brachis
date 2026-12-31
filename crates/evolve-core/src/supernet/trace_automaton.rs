//! Deterministic trace automaton (ASG), discriminative FSM-D quotient,
//! hierarchical Information Bottleneck clustering, and SQLite cross-run priors
//! (arXiv:2608.23670).

use crate::error::Result;
use rusqlite::{Connection, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Initial empty-prefix state identifier in the right-congruence quotient automaton.
pub const INIT_STATE: &str = "init";
/// Maximum UTF-8 byte/char length for ASG-minimal prompt digests.
pub const MINIMAL_PROMPT_MAX_LEN: usize = 240;
const LIDSTONE_ALPHA: f64 = 1.0;
const WIN_OUTCOMES: &[&str] = &[
    "win", "ok", "pass", "passed", "improved", "accept", "accepted", "promoted", "evolved",
];
type CountMap<T> = BTreeMap<String, BTreeMap<String, T>>;

/// Bounded canonical `<op>:<outcome>` alphabet used by the trace automaton.
#[rustfmt::skip]
pub const CANONICAL_ALPHABET: [&str; 18] = [
    "profile:ok", "diagnose:ok", "pivot:win", "pivot:stag", "refine:win", "refine:stag",
    "eqsat:win", "eqsat:noop", "cegis:hit", "cegis:ok", "portfolio:win", "portfolio:noop",
    "tpe:win", "tpe:stag", "gepa:win", "strategy:evolved", "pregate:block", "eval:fail",
];

/// Maps an arbitrary `(op, outcome)` pair into a bounded [`CANONICAL_ALPHABET`] symbol.
#[must_use]
pub fn classify_activity(op: &str, outcome: &str) -> String {
    let op_l = op.trim().to_ascii_lowercase();
    let out_l = outcome.trim().to_ascii_lowercase();
    let exact = format!("{op_l}:{out_l}");
    if CANONICAL_ALPHABET.contains(&exact.as_str()) {
        return exact;
    }
    if op_l.contains("pregate") || out_l.contains("block") {
        return "pregate:block".to_owned();
    }
    if out_l.contains("fail") || out_l.contains("error") || out_l.contains("timeout") {
        return "eval:fail".to_owned();
    }
    if op_l.contains("cegis") || op_l.contains("fuzz") {
        let hit = ["hit", "counterexample", "bug"]
            .iter()
            .any(|k| out_l.contains(k));
        return if hit { "cegis:hit" } else { "cegis:ok" }.to_owned();
    }
    let win = WIN_OUTCOMES.contains(&out_l.as_str());
    #[rustfmt::skip]
    const MAP: &[(&str, &str, &str)] = &[
        ("profile", "profile:ok", "profile:ok"), ("diagnose", "diagnose:ok", "diagnose:ok"),
        ("reflect", "diagnose:ok", "diagnose:ok"), ("pivot", "pivot:win", "pivot:stag"),
        ("paradigm", "pivot:win", "pivot:stag"), ("eqsat", "eqsat:win", "eqsat:noop"),
        ("aegraph", "eqsat:win", "eqsat:noop"), ("portfolio", "portfolio:win", "portfolio:noop"),
        ("dispatch", "portfolio:win", "portfolio:noop"), ("tpe", "tpe:win", "tpe:stag"),
        ("sweep", "tpe:win", "tpe:stag"), ("gepa", "gepa:win", "gepa:win"),
        ("pareto", "gepa:win", "gepa:win"), ("merge", "gepa:win", "gepa:win"),
        ("strategy", "strategy:evolved", "strategy:evolved"), ("evolve", "strategy:evolved", "strategy:evolved"),
    ];
    for &(key, on_win, on_else) in MAP {
        if op_l.contains(key) {
            return if win { on_win } else { on_else }.to_owned();
        }
    }
    if win { "refine:win" } else { "refine:stag" }.to_owned()
}

/// One cluster produced by deterministic two-level Information Bottleneck aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HierIbCluster {
    /// Zero-based cluster identifier within its hierarchy level.
    pub cluster_id: usize,
    /// Hierarchy level (`0` = coarse root grouping, `1` = fine target partition).
    pub level: u8,
    /// Parent coarse cluster index for fine-level clusters.
    pub parent_cluster_id: Option<usize>,
    /// Canonical automaton states assigned to this cluster.
    pub members: Vec<String>,
    /// Empirical probability mass `P(c)` of the cluster.
    pub mass: f64,
    /// Smoothed positive outcome probability `P(Y=1 | c)`.
    pub pos_rate: f64,
}

/// Runtime anomaly monitoring verdict derived from the trace automaton.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutomatonMonitorVerdict {
    /// Current right-congruence state identifier.
    pub current_state: String,
    /// Fraction of recent steps repeating a symbol within a short window.
    pub cycle_rate: f64,
    /// Length of the trailing stagnant or repetitive action streak.
    pub stuck_streak: usize,
    /// Difference between current outgoing entropy and baseline entropy.
    pub entropy_drift: f64,
    /// Whether cycle, streak, or entropy drift breached the anomaly threshold.
    pub anomaly_alert: bool,
    /// Repeating or stagnating canonical symbols temporarily placed on tabu.
    pub tabu_symbols: Vec<String>,
    /// Compact ASG-minimal prompt digest (strictly `<= 240` bytes).
    pub minimal_prompt: String,
}

/// Deterministic right-congruence trace automaton with discriminative `FSM-D` statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsgAutomaton {
    /// Quotient state set `Q = {init} ∪ A` over observed canonical symbols `A`.
    pub states: BTreeSet<String>,
    /// Singleton-filtered outgoing transition counts `transitions[src][sym]`.
    pub transitions: CountMap<u64>,
    /// Discriminative positive-outcome counts `pos_counts[state][sym]`.
    pub pos_counts: CountMap<f64>,
    /// Discriminative negative-outcome counts `neg_counts[state][sym]`.
    pub neg_counts: CountMap<f64>,
    /// Marginal state visit counts used by hierarchical IB clustering.
    #[serde(default)]
    pub state_visits: BTreeMap<String, f64>,
    /// Total positive and negative transition counts accumulated.
    pub total_pos: f64,
    /// Total negative transition count accumulated.
    pub total_neg: f64,
    /// Bounded recent canonical symbol sequence for live anomaly monitoring.
    #[serde(default)]
    pub recent_trace: Vec<String>,
    /// Baseline mean outgoing Shannon entropy captured on rebuild.
    #[serde(default)]
    pub baseline_entropy: Option<f64>,
}

impl Default for AsgAutomaton {
    fn default() -> Self {
        let states = BTreeSet::from([INIT_STATE.to_owned()]);
        Self {
            states,
            transitions: BTreeMap::new(),
            pos_counts: BTreeMap::new(),
            neg_counts: BTreeMap::new(),
            state_visits: BTreeMap::new(),
            total_pos: 0.0,
            total_neg: 0.0,
            recent_trace: Vec::new(),
            baseline_entropy: None,
        }
    }
}

#[derive(Default)]
struct TrieNode {
    children: BTreeMap<String, usize>,
    incoming: Option<String>,
}

impl AsgAutomaton {
    /// Creates an empty automaton initialized with only the `init` state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuilds the automaton deterministically from traces and binary outcomes:
    /// prefix trie, last-activity right congruence (`|Q| = |A| + 1`), then singleton filtering.
    pub fn rebuild_from_traces(&mut self, traces: &[Vec<String>], outcomes: &[bool]) {
        let mut pairs: Vec<(Vec<String>, bool)> = traces
            .iter()
            .enumerate()
            .map(|(i, t)| {
                (
                    t.iter().map(|s| normalize_symbol(s)).collect(),
                    outcomes.get(i).copied().unwrap_or(false),
                )
            })
            .collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let recent_trace = std::mem::take(&mut self.recent_trace);
        *self = Self::new();
        self.recent_trace = recent_trace;
        let mut trie = vec![TrieNode::default()];
        let mut raw_edges: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
        for (trace, is_pos) in &pairs {
            let mut node = 0usize;
            for sym in trace {
                let next = *trie[node].children.get(sym).unwrap_or(&usize::MAX);
                let next = if next != usize::MAX {
                    next
                } else {
                    let idx = trie.len();
                    trie.push(TrieNode {
                        children: BTreeMap::new(),
                        incoming: Some(sym.clone()),
                    });
                    trie[node].children.insert(sym.clone(), idx);
                    idx
                };
                let src = trie[node]
                    .incoming
                    .as_deref()
                    .unwrap_or(INIT_STATE)
                    .to_owned();
                inc_map(&mut raw_edges, &src, sym, 1);
                self.record_outcome_counts(&src, sym, *is_pos);
                node = next;
            }
        }
        for (src, outs) in raw_edges {
            let sole = outs.len() == 1;
            let kept: BTreeMap<String, u64> =
                outs.into_iter().filter(|(_, c)| *c > 1 || sole).collect();
            if !kept.is_empty() {
                self.transitions.insert(src, kept);
            }
        }
        self.baseline_entropy = self.mean_outgoing_entropy();
    }

    /// Computes Lidstone-smoothed positive and negative next-symbol distributions for `state`.
    #[must_use]
    pub fn smoothed_probs(&self, state: &str) -> (Vec<f64>, Vec<f64>) {
        (
            dist_from(&self.pos_counts, state),
            dist_from(&self.neg_counts, state),
        )
    }

    /// Computes `KL(P_pos(. | state) || P_neg(. | state))` under Lidstone smoothing.
    #[must_use]
    pub fn kl_divergence(&self, state: &str) -> f64 {
        let (p, n) = self.smoothed_probs(state);
        kl_vec(&p, &n)
    }

    /// Returns the top-`k` states ranked descending by Jensen-Shannon divergence.
    #[must_use]
    pub fn jsd_choke_points(&self, top_k: usize) -> Vec<(String, f64)> {
        let mut ranked: Vec<(String, f64)> = self
            .states
            .iter()
            .map(|s| {
                let (p, n) = self.smoothed_probs(s);
                (s.clone(), jsd_vec(&p, &n))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k);
        ranked
    }

    /// Computes log-likelihood ratio surprise `CE^- - CE^+` across `trace`.
    #[must_use]
    pub fn surprise_llr(&self, trace: &[String]) -> f64 {
        if trace.is_empty() {
            return 0.0;
        }
        let (mut state, mut ce_pos, mut ce_neg) = (INIT_STATE.to_owned(), 0.0, 0.0);
        for raw in trace {
            let sym = normalize_symbol(raw);
            let idx = CANONICAL_ALPHABET
                .iter()
                .position(|&s| s == sym)
                .unwrap_or(CANONICAL_ALPHABET.len() - 1);
            let (p, n) = self.smoothed_probs(&state);
            ce_pos -= p[idx].max(1e-12).ln();
            ce_neg -= n[idx].max(1e-12).ln();
            state = sym;
        }
        (ce_neg - ce_pos) / trace.len() as f64
    }

    /// Computes deterministic 2-level agglomerative Information Bottleneck clusters minimizing
    /// `I(C; A) - beta * I(C; Y)` across observed states.
    #[must_use]
    pub fn compute_hier_ib_clusters(&self, k_clusters: usize, beta: f64) -> Vec<HierIbCluster> {
        let mut work = self.init_ib_clusters();
        if work.is_empty() {
            return Vec::new();
        }
        let fine_target = k_clusters.max(1).min(work.len());
        let coarse_target = (k_clusters.max(1) / 2).max(1).min(fine_target);
        while work.len() > fine_target {
            merge_best_ib_pair(&mut work, beta);
        }
        let fine = work.clone();
        while work.len() > coarse_target {
            merge_best_ib_pair(&mut work, beta);
        }
        let mut out = Vec::with_capacity(work.len() + fine.len());
        out.extend(
            work.iter()
                .enumerate()
                .map(|(i, c)| pack_cluster(c, i, 0, None)),
        );
        for (i, c) in fine.iter().enumerate() {
            let parent = work
                .iter()
                .position(|r| c.members.first().is_some_and(|m| r.members.contains(m)));
            out.push(pack_cluster(c, i, 1, parent));
        }
        out
    }

    /// Observes one transition step on `recent_trace` and returns an updated anomaly verdict.
    pub fn observe_and_monitor(&mut self, symbol: &str, positive: bool) -> AutomatonMonitorVerdict {
        let sym = normalize_symbol(symbol);
        let prev = self
            .recent_trace
            .last()
            .cloned()
            .unwrap_or_else(|| INIT_STATE.to_owned());
        inc_map(&mut self.transitions, &prev, &sym, 1);
        self.record_outcome_counts(&prev, &sym, positive);
        self.recent_trace.push(sym);
        while self.recent_trace.len() > 32 {
            self.recent_trace.remove(0);
        }
        let snapshot = self.recent_trace.clone();
        self.monitor(&snapshot)
    }

    /// Evaluates cycle rate, stuck streak, entropy drift, tabu symbols, and the ASG-minimal digest.
    #[must_use]
    pub fn monitor(&self, current_trace: &[String]) -> AutomatonMonitorVerdict {
        let norm: Vec<String> = current_trace.iter().map(|s| normalize_symbol(s)).collect();
        let current_state = norm
            .last()
            .cloned()
            .unwrap_or_else(|| INIT_STATE.to_owned());
        let tail = &norm[norm.len().saturating_sub(12)..];
        let (mut repeats, mut repeat_syms) = (0usize, BTreeSet::new());
        for (i, sym) in tail.iter().enumerate() {
            if tail[i.saturating_sub(3)..i].iter().any(|prev| prev == sym) {
                repeats += 1;
                repeat_syms.insert(sym.clone());
            }
        }
        let cycle_rate = if tail.len() <= 1 {
            0.0
        } else {
            repeats as f64 / (tail.len() - 1) as f64
        };
        let stuck_streak = compute_stuck_streak(&norm);
        let cur_entropy = self.state_outgoing_entropy(&current_state);
        let entropy_drift = cur_entropy - self.baseline_entropy.unwrap_or(cur_entropy);
        let anomaly_alert = cycle_rate >= 0.4 || stuck_streak >= 3 || entropy_drift.abs() >= 0.8;
        let mut tabu_symbols = Vec::new();
        if anomaly_alert {
            tabu_symbols.extend(
                repeat_syms
                    .into_iter()
                    .filter(|s| !is_winning_symbol(s) || stuck_streak >= 4),
            );
            if tabu_symbols.is_empty() && current_state != INIT_STATE {
                tabu_symbols.push(current_state.clone());
            }
            tabu_symbols.truncate(4);
        }
        AutomatonMonitorVerdict {
            minimal_prompt: self.format_minimal_prompt(&current_state),
            current_state,
            cycle_rate,
            stuck_streak,
            entropy_drift,
            anomaly_alert,
            tabu_symbols,
        }
    }

    /// Formats the compact ASG-minimal prompt strictly within [`MINIMAL_PROMPT_MAX_LEN`] bytes.
    #[must_use]
    pub fn format_minimal_prompt(&self, state: &str) -> String {
        let mut ranked: Vec<(&str, f64)> = CANONICAL_ALPHABET
            .iter()
            .map(|&s| {
                let (p, n) = (
                    lookup_f64(&self.pos_counts, state, s),
                    lookup_f64(&self.neg_counts, state, s),
                );
                (s, (p + LIDSTONE_ALPHA) / (p + n + 2.0 * LIDSTONE_ALPHA))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let top_next = ranked
            .iter()
            .take(3)
            .map(|(s, p)| format!("{s}:{p:.2}"))
            .collect::<Vec<_>>()
            .join(",");
        let top_win = ranked
            .iter()
            .filter(|(s, _)| is_winning_symbol(s))
            .take(3)
            .map(|(s, _)| {
                self.best_winning_successor(s)
                    .map_or_else(|| (*s).to_owned(), |nxt| format!("{s}>{nxt}"))
            })
            .collect::<Vec<_>>()
            .join("|");
        truncate_utf8(
            &format!("s={state} nxt:{top_next} win:{top_win}"),
            MINIMAL_PROMPT_MAX_LEN,
        )
    }

    /// Persists positive/negative transition counts as cross-run priors in SQLite using WAL,
    /// `busy_timeout`, and monotonic `MAX` merges so concurrent writers never clobber higher counts
    /// and repeated saves from one process remain idempotent.
    pub fn save_global_prior(&self, db_path: &Path) -> Result<()> {
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut conn = Connection::open(db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA busy_timeout = 5000; \
             CREATE TABLE IF NOT EXISTS supernet_asg_prior (state TEXT NOT NULL, symbol TEXT NOT NULL, pos_count REAL NOT NULL, neg_count REAL NOT NULL, PRIMARY KEY (state, symbol));",
        )?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let keys: BTreeSet<(&str, &str)> = self
            .pos_counts
            .iter()
            .chain(self.neg_counts.iter())
            .flat_map(|(st, map)| map.keys().map(move |sym| (st.as_str(), sym.as_str())))
            .collect();
        for (st, sym) in keys {
            tx.execute(
                "INSERT INTO supernet_asg_prior (state, symbol, pos_count, neg_count) VALUES (?1, ?2, ?3, ?4) \
                 ON CONFLICT(state, symbol) DO UPDATE SET \
                 pos_count = MAX(supernet_asg_prior.pos_count, excluded.pos_count), \
                 neg_count = MAX(supernet_asg_prior.neg_count, excluded.neg_count)",
                params![st, sym, lookup_f64(&self.pos_counts, st, sym), lookup_f64(&self.neg_counts, st, sym)],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Loads and merges cross-run transition priors from SQLite, returning `Ok(0)` when missing.
    pub fn load_and_merge_global_prior(&mut self, db_path: &Path) -> Result<usize> {
        if !db_path.exists() {
            return Ok(0);
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch("PRAGMA busy_timeout = 5000;")?;
        let has_table: i64 = conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='supernet_asg_prior'",
            [],
            |r| r.get(0),
        )?;
        if has_table == 0 {
            return Ok(0);
        }
        let mut stmt =
            conn.prepare("SELECT state, symbol, pos_count, neg_count FROM supernet_asg_prior")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, f64>(2)?,
                r.get::<_, f64>(3)?,
            ))
        })?;
        let mut merged = 0usize;
        for row in rows {
            let (st, sym, pos, neg) = row?;
            let (p, n) = (finite_nonneg(pos), finite_nonneg(neg));
            self.states.extend([st.clone(), sym.clone()]);
            inc_map(&mut self.pos_counts, &st, &sym, p);
            inc_map(&mut self.neg_counts, &st, &sym, n);
            *self.state_visits.entry(st).or_insert(0.0) += p + n;
            self.total_pos += p;
            self.total_neg += n;
            merged += 1;
        }
        self.baseline_entropy = self.mean_outgoing_entropy();
        Ok(merged)
    }

    fn record_outcome_counts(&mut self, src: &str, sym: &str, is_pos: bool) {
        self.states.insert(src.to_owned());
        self.states.insert(sym.to_owned());
        *self.state_visits.entry(src.to_owned()).or_insert(0.0) += 1.0;
        let (map, total) = if is_pos {
            (&mut self.pos_counts, &mut self.total_pos)
        } else {
            (&mut self.neg_counts, &mut self.total_neg)
        };
        inc_map(map, src, sym, 1.0);
        *total += 1.0;
    }

    fn best_winning_successor(&self, state: &str) -> Option<String> {
        self.pos_counts
            .get(state)?
            .iter()
            .filter(|(s, _)| is_winning_symbol(s))
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
            .map(|(s, _)| s.clone())
    }

    fn state_outgoing_entropy(&self, state: &str) -> f64 {
        let (p, _) = self.smoothed_probs(state);
        -p.iter()
            .filter(|&&x| x > 1e-12)
            .map(|&x| x * x.ln())
            .sum::<f64>()
    }

    fn mean_outgoing_entropy(&self) -> Option<f64> {
        (!self.states.is_empty()).then(|| {
            self.states
                .iter()
                .map(|s| self.state_outgoing_entropy(s))
                .sum::<f64>()
                / self.states.len() as f64
        })
    }

    fn init_ib_clusters(&self) -> Vec<IbWorkCluster> {
        let total = self.state_visits.values().sum::<f64>().max(1.0);
        let mut out: Vec<IbWorkCluster> = self
            .states
            .iter()
            .map(|st| IbWorkCluster {
                members: vec![st.clone()],
                mass: (self.state_visits.get(st).copied().unwrap_or(0.0) / total).max(1e-6),
                pos: self.pos_counts.get(st).map_or(0.0, |m| m.values().sum()) + 0.5,
                neg: self.neg_counts.get(st).map_or(0.0, |m| m.values().sum()) + 0.5,
            })
            .collect();
        let sum = out.iter().map(|c| c.mass).sum::<f64>().max(1e-12);
        out.iter_mut().for_each(|c| c.mass /= sum);
        out
    }
}

#[derive(Clone)]
struct IbWorkCluster {
    members: Vec<String>,
    mass: f64,
    pos: f64,
    neg: f64,
}

impl IbWorkCluster {
    fn pos_rate(&self) -> f64 {
        self.pos / (self.pos + self.neg).max(1e-12)
    }
}

fn pack_cluster(
    c: &IbWorkCluster,
    cluster_id: usize,
    level: u8,
    parent_cluster_id: Option<usize>,
) -> HierIbCluster {
    HierIbCluster {
        cluster_id,
        level,
        parent_cluster_id,
        members: c.members.clone(),
        mass: c.mass,
        pos_rate: c.pos_rate(),
    }
}

fn merge_best_ib_pair(clusters: &mut Vec<IbWorkCluster>, beta: f64) {
    let (mut best, mut best_cost) = ((0, 1), f64::INFINITY);
    for i in 0..clusters.len() {
        for j in (i + 1)..clusters.len() {
            let p_sum = (clusters[i].mass + clusters[j].mass).max(1e-12);
            let (w1, w2) = (clusters[i].mass / p_sum, clusters[j].mass / p_sum);
            let (pa, pb) = (
                [clusters[i].pos_rate(), 1.0 - clusters[i].pos_rate()],
                [clusters[j].pos_rate(), 1.0 - clusters[j].pos_rate()],
            );
            let mix = [w1 * pa[0] + w2 * pb[0], w1 * pa[1] + w2 * pb[1]];
            let delta_iy = p_sum * (w1 * kl_vec(&pa, &mix) + w2 * kl_vec(&pb, &mix));
            let w = w1.clamp(1e-12, 1.0 - 1e-12);
            let cost = beta * delta_iy - p_sum * -(w * w.ln() + (1.0 - w) * (1.0 - w).ln());
            if cost < best_cost {
                best_cost = cost;
                best = (i, j);
            }
        }
    }
    let right = clusters.remove(best.1);
    let left = &mut clusters[best.0];
    left.members.extend(right.members);
    left.members.sort();
    left.mass += right.mass;
    left.pos += right.pos;
    left.neg += right.neg;
}

fn inc_map<T: Default + std::ops::AddAssign>(map: &mut CountMap<T>, k1: &str, k2: &str, d: T) {
    *map.entry(k1.to_owned())
        .or_default()
        .entry(k2.to_owned())
        .or_default() += d;
}
fn lookup_f64(map: &CountMap<f64>, k1: &str, k2: &str) -> f64 {
    map.get(k1).and_then(|m| m.get(k2)).copied().unwrap_or(0.0)
}
fn finite_nonneg(x: f64) -> f64 {
    if x.is_finite() { x.max(0.0) } else { 0.0 }
}
fn dist_from(map: &CountMap<f64>, state: &str) -> Vec<f64> {
    let denom = map.get(state).map_or(0.0, |m| m.values().sum::<f64>())
        + LIDSTONE_ALPHA * CANONICAL_ALPHABET.len() as f64;
    CANONICAL_ALPHABET
        .iter()
        .map(|&s| (lookup_f64(map, state, s) + LIDSTONE_ALPHA) / denom)
        .collect()
}

fn kl_vec(p: &[f64], q: &[f64]) -> f64 {
    p.iter()
        .zip(q)
        .map(|(&a, &b)| a.max(1e-12) * (a.max(1e-12) / b.max(1e-12)).ln())
        .sum()
}
fn jsd_vec(p: &[f64], q: &[f64]) -> f64 {
    let m: Vec<f64> = p.iter().zip(q).map(|(a, b)| 0.5 * (a + b)).collect();
    0.5 * kl_vec(p, &m) + 0.5 * kl_vec(q, &m)
}
fn normalize_symbol(raw: &str) -> String {
    if CANONICAL_ALPHABET.contains(&raw) {
        return raw.to_owned();
    }
    match raw.split_once(':') {
        Some((op, out)) => classify_activity(op, out),
        None => classify_activity(raw, "ok"),
    }
}
fn is_winning_symbol(sym: &str) -> bool {
    sym.ends_with(":win") || sym == "cegis:ok" || sym == "strategy:evolved"
}
fn compute_stuck_streak(trace: &[String]) -> usize {
    let Some(last) = trace.last() else { return 0 };
    let same = trace.iter().rev().take_while(|s| *s == last).count();
    let stag = trace
        .iter()
        .rev()
        .take_while(|s| !is_winning_symbol(s))
        .count();
    same.max(stag)
}
fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn syms(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn rebuild_is_order_invariant_and_counts_states() {
        let traces = vec![
            syms(&["profile:ok", "refine:win", "eqsat:win"]),
            syms(&["profile:ok", "refine:stag", "eval:fail"]),
            syms(&["profile:ok", "refine:win", "eqsat:win"]),
        ];
        let outcomes = vec![true, false, true];
        let (mut a, mut b) = (AsgAutomaton::new(), AsgAutomaton::new());
        a.rebuild_from_traces(&traces, &outcomes);
        let rev_t: Vec<_> = traces.into_iter().rev().collect();
        let rev_o: Vec<_> = outcomes.into_iter().rev().collect();
        b.rebuild_from_traces(&rev_t, &rev_o);
        assert_eq!(a.states.len(), 6);
        assert_eq!(
            serde_json::to_string(&a).unwrap(),
            serde_json::to_string(&b).unwrap()
        );
        assert!(a.surprise_llr(&syms(&["profile:ok", "refine:win"])) > 0.0);
        assert!(a.surprise_llr(&syms(&["profile:ok", "refine:stag"])) < 0.0);
        assert!(!a.compute_hier_ib_clusters(2, 2.0).is_empty());
    }

    #[test]
    fn monitor_detects_cycles_and_bounds_minimal_prompt() {
        let mut aut = AsgAutomaton::new();
        let mut verdict = aut.monitor(&[]);
        for s in [
            "refine:stag",
            "pivot:stag",
            "refine:stag",
            "pivot:stag",
            "refine:stag",
        ] {
            verdict = aut.observe_and_monitor(s, false);
        }
        assert!(verdict.anomaly_alert && !verdict.tabu_symbols.is_empty());
        assert!(verdict.minimal_prompt.len() <= MINIMAL_PROMPT_MAX_LEN);
    }

    #[test]
    fn sqlite_global_prior_roundtrip_and_missing_file() {
        let dir = std::env::temp_dir().join(format!("evolve-asg-test-{}", uuid::Uuid::now_v7()));
        let mut loaded = AsgAutomaton::new();
        assert_eq!(
            loaded
                .load_and_merge_global_prior(&dir.join("missing.db"))
                .unwrap(),
            0
        );
        let mut src = AsgAutomaton::new();
        src.observe_and_monitor("profile:ok", true);
        src.observe_and_monitor("eqsat:win", true);
        let db = dir.join("priors.db");
        src.save_global_prior(&db).unwrap();
        // Repeated saves from the same process must stay idempotent rather than doubling counts.
        src.save_global_prior(&db).unwrap();
        // A smaller peer must not wipe out higher accumulated counts.
        let mut smaller = AsgAutomaton::new();
        smaller.observe_and_monitor("profile:ok", true);
        smaller.save_global_prior(&db).unwrap();
        assert!(loaded.load_and_merge_global_prior(&db).unwrap() >= 2 && loaded.total_pos >= 2.0);
        assert_eq!(loaded.total_pos, src.total_pos);
        let conn = Connection::open(&db).unwrap();
        let mode: String = conn
            .query_row("PRAGMA journal_mode;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode.to_ascii_lowercase(), "wal");
        drop(conn);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
