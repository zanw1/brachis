//! Catalog of 8 structural reformulation morphisms with typed 4-slot algorithmic skeletons,
//! trigger ranking, dead-end filtering, and Sibling Tabu suppression.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::selection::BottleneckItem;

/// Eight structural reformulation operators spanning fast-paths, reductions, bit-level packing,
/// dual fixing, meet-in-the-middle, DP quotienting, frontier compression, and delta local search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReformulationMorphismKind {
    TieredFastPathShortCircuit,
    KernelizeDominance,
    WordBitsetPacking,
    LagrangianDualFixing,
    MeetInTheMiddleSchroeppelShamir,
    DpQuotientBinarySplit,
    ZddFrontierCompression,
    IncrementalDeltaLocalSearch,
}

impl ReformulationMorphismKind {
    /// Returns all eight morphisms in canonical declaration order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::TieredFastPathShortCircuit,
            Self::KernelizeDominance,
            Self::WordBitsetPacking,
            Self::LagrangianDualFixing,
            Self::MeetInTheMiddleSchroeppelShamir,
            Self::DpQuotientBinarySplit,
            Self::ZddFrontierCompression,
            Self::IncrementalDeltaLocalSearch,
        ]
    }

    /// Returns the canonical snake_case identifier for this morphism.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TieredFastPathShortCircuit => "tiered_fast_path_short_circuit",
            Self::KernelizeDominance => "kernelize_dominance",
            Self::WordBitsetPacking => "word_bitset_packing",
            Self::LagrangianDualFixing => "lagrangian_dual_fixing",
            Self::MeetInTheMiddleSchroeppelShamir => "meet_in_the_middle_schroeppel_shamir",
            Self::DpQuotientBinarySplit => "dp_quotient_binary_split",
            Self::ZddFrontierCompression => "zdd_frontier_compression",
            Self::IncrementalDeltaLocalSearch => "incremental_delta_local_search",
        }
    }

    /// Returns a human-readable label for prompts and telemetry.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::TieredFastPathShortCircuit => "Tiered Fast-Path Short-Circuit",
            Self::KernelizeDominance => "Kernelization & Dominance Reduction",
            Self::WordBitsetPacking => "Word / Bitset Representation Packing",
            Self::LagrangianDualFixing => "Lagrangian Dual & Variable Fixing",
            Self::MeetInTheMiddleSchroeppelShamir => "Meet-in-the-Middle (Schroeppel-Shamir)",
            Self::DpQuotientBinarySplit => "DP Quotient & Binary Split",
            Self::ZddFrontierCompression => "ZDD Frontier Compression",
            Self::IncrementalDeltaLocalSearch => "Incremental Delta Local Search",
        }
    }
}

/// Typed 4-slot algorithmic skeleton emitted with each reformulation blueprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlgorithmicSkeleton {
    pub representation_and_kernelize: String,
    pub fast_short_circuit_and_bound: String,
    pub search_or_dp_core: String,
    pub branching_priority_kernel: String,
}

/// Complete specification of one structural reformulation blueprint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReformulationBlueprint {
    pub kind: ReformulationMorphismKind,
    pub direction_id: String,
    pub title: String,
    pub rationale: String,
    pub trigger_signals: Vec<String>,
    pub expected_regime: String,
    pub risk_notes: Vec<String>,
    pub skeleton: AlgorithmicSkeleton,
}

/// Summary of a slow residual instance cluster used to trigger targeted morphisms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualClusterStat {
    pub label: String,
    pub residual_time_share_pct: f64,
    pub mean_cost_ms: f64,
    pub instance_count: usize,
    pub predicate: String,
}

/// Input context for ranking untried reformulation blueprints.
#[derive(Debug, Clone, Copy)]
pub struct MorphismQuery<'a> {
    pub bottlenecks: &'a [BottleneckItem],
    pub compile_tax_pct: f64,
    pub residual_clusters: &'a [ResidualClusterStat],
    pub dead_ends: &'a [String],
    pub sibling_tabu: &'a [String],
    pub tried_morphisms: &'a [ReformulationMorphismKind],
    pub problem_keywords: &'a [String],
}

/// Blueprint scored against a [`MorphismQuery`] with explanatory matched triggers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedBlueprint {
    pub blueprint: ReformulationBlueprint,
    pub score: f64,
    pub matched_triggers: Vec<String>,
}

/// Catalog of built-in structural reformulation blueprints.
#[derive(Debug, Clone, PartialEq)]
pub struct ReformulationCatalog {
    blueprints: Vec<ReformulationBlueprint>,
}

impl Default for ReformulationCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl ReformulationCatalog {
    /// Constructs the default catalog containing all eight reformulation blueprints.
    #[must_use]
    pub fn new() -> Self {
        Self {
            blueprints: default_blueprints(),
        }
    }

    /// Returns all registered blueprints in declaration order.
    #[must_use]
    pub fn all_blueprints(&self) -> &[ReformulationBlueprint] {
        &self.blueprints
    }

    /// Returns the blueprint corresponding to `kind`.
    #[must_use]
    pub fn blueprint(&self, kind: ReformulationMorphismKind) -> &ReformulationBlueprint {
        self.blueprints
            .iter()
            .find(|bp| bp.kind == kind)
            .expect("all eight morphism kinds are registered in ReformulationCatalog")
    }

    /// Ranks untried blueprints while filtering out refuted dead ends and Sibling Tabu entries.
    #[must_use]
    pub fn rank(&self, query: &MorphismQuery<'_>) -> Vec<RankedBlueprint> {
        let tried: BTreeSet<ReformulationMorphismKind> =
            query.tried_morphisms.iter().copied().collect();
        let mut ranked = Vec::new();
        for bp in &self.blueprints {
            if tried.contains(&bp.kind)
                || is_tabu_or_dead_end(bp, query.dead_ends, query.sibling_tabu)
            {
                continue;
            }
            let (score, matched_triggers) = score_blueprint(bp, query);
            ranked.push(RankedBlueprint {
                blueprint: bp.clone(),
                score,
                matched_triggers,
            });
        }
        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.blueprint.kind.cmp(&b.blueprint.kind))
        });
        ranked
    }
}

/// Returns `true` when `blueprint` matches any entry in `dead_ends` or `sibling_tabu`.
#[must_use]
pub fn is_tabu_or_dead_end(
    blueprint: &ReformulationBlueprint,
    dead_ends: &[String],
    sibling_tabu: &[String],
) -> bool {
    let key_a = normalize_key(&blueprint.direction_id);
    let key_b = normalize_key(blueprint.kind.as_str());
    let key_c = normalize_key(&blueprint.title);

    dead_ends
        .iter()
        .chain(sibling_tabu.iter())
        .any(|raw| matches_entry(raw, &key_a, &key_b, &key_c))
}

fn matches_entry(raw: &str, dir_key: &str, kind_key: &str, title_key: &str) -> bool {
    let norm = normalize_key(raw);
    if norm.is_empty() {
        return false;
    }
    norm == dir_key
        || norm == kind_key
        || norm == title_key
        || (norm.len() >= 8 && (dir_key.contains(&norm) || kind_key.contains(&norm)))
        || norm.contains(kind_key)
        || norm.contains(dir_key)
}

fn normalize_key(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect::<String>()
        .split('_')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("_")
}

fn score_blueprint(bp: &ReformulationBlueprint, query: &MorphismQuery<'_>) -> (f64, Vec<String>) {
    let mut score = 1.0_f64;
    let mut triggers = Vec::new();

    if query.compile_tax_pct >= 12.0 {
        let tax_factor = ((query.compile_tax_pct - 10.0) / 25.0).clamp(0.1, 2.0);
        match bp.kind {
            ReformulationMorphismKind::TieredFastPathShortCircuit => {
                score += 2.6 * tax_factor;
                if query.compile_tax_pct >= 15.0 {
                    triggers.push(format!("compile_tax={:.1}%", query.compile_tax_pct));
                }
            }
            ReformulationMorphismKind::WordBitsetPacking => {
                score += 1.4 * tax_factor;
            }
            ReformulationMorphismKind::IncrementalDeltaLocalSearch => {
                score += 1.0 * tax_factor;
            }
            _ => {}
        }
    }

    let haystack = collect_signal_text(query);
    let mut matched_norm_signals = BTreeSet::new();
    for sig in &bp.trigger_signals {
        let sig_norm = normalize_key(sig);
        if !sig_norm.is_empty()
            && !matched_norm_signals.contains(&sig_norm)
            && haystack.contains(&sig_norm)
        {
            matched_norm_signals.insert(sig_norm);
            score += 2.2;
            triggers.push(format!("signal:{sig}"));
        }
    }

    for item in query.bottlenecks {
        let share = (item.pct / 100.0).clamp(0.0, 1.0);
        let lname = item.name.to_ascii_lowercase();
        if item.is_compile_tax
            && matches!(
                bp.kind,
                ReformulationMorphismKind::TieredFastPathShortCircuit
                    | ReformulationMorphismKind::WordBitsetPacking
            )
        {
            score += 3.0 * share;
            triggers.push(format!("compile_bottleneck:{}", item.name));
        }
        let phase_boost = phase_affinity(bp.kind, &lname);
        if phase_boost > 0.0 {
            score += phase_boost * (0.4 + share);
            triggers.push(format!("bottleneck:{}", item.name));
        }
    }

    for cluster in query.residual_clusters {
        let cost_scale = (cluster.mean_cost_ms.max(1.0).ln().max(0.5) * 0.35).clamp(0.4, 2.0);
        let weight =
            ((cluster.residual_time_share_pct / 25.0).clamp(0.0, 2.0) * cost_scale).clamp(0.0, 2.8);
        let pred = format!("{} {}", cluster.label, cluster.predicate).to_ascii_lowercase();
        let aff = cluster_affinity(bp.kind, &pred);
        if aff > 0.0 {
            score += aff * weight;
            triggers.push(format!(
                "cluster:{} ({:.1}%)",
                cluster.label, cluster.residual_time_share_pct
            ));
        } else if cluster.residual_time_share_pct >= 20.0
            && matches!(
                bp.kind,
                ReformulationMorphismKind::KernelizeDominance
                    | ReformulationMorphismKind::DpQuotientBinarySplit
                    | ReformulationMorphismKind::MeetInTheMiddleSchroeppelShamir
            )
        {
            score += 0.5 * weight;
        }
    }

    triggers.sort();
    triggers.dedup();
    (score, triggers)
}

fn collect_signal_text(query: &MorphismQuery<'_>) -> String {
    let mut parts: Vec<String> = query
        .problem_keywords
        .iter()
        .map(|s| normalize_key(s))
        .collect();
    for b in query.bottlenecks {
        parts.push(normalize_key(&b.name));
    }
    for c in query.residual_clusters {
        parts.push(normalize_key(&c.label));
        parts.push(normalize_key(&c.predicate));
    }
    parts.join(" ")
}

fn phase_affinity(kind: ReformulationMorphismKind, phase: &str) -> f64 {
    match kind {
        ReformulationMorphismKind::TieredFastPathShortCircuit
            if contains_any(
                phase,
                &["compile", "import", "startup", "init", "fault", "minflt"],
            ) =>
        {
            2.4
        }
        ReformulationMorphismKind::KernelizeDominance
            if contains_any(
                phase,
                &["search", "branch", "bnb", "cover", "reduce", "solve"],
            ) =>
        {
            2.2
        }
        ReformulationMorphismKind::WordBitsetPacking
            if contains_any(
                phase,
                &["bit", "mask", "cover", "fault", "minflt", "inner", "loop"],
            ) =>
        {
            2.3
        }
        ReformulationMorphismKind::LagrangianDualFixing
            if contains_any(phase, &["bound", "bnb", "dual", "relax", "cover", "solve"]) =>
        {
            2.1
        }
        ReformulationMorphismKind::MeetInTheMiddleSchroeppelShamir
            if contains_any(phase, &["subset", "sum", "meet", "enum", "search", "hard"]) =>
        {
            2.4
        }
        ReformulationMorphismKind::DpQuotientBinarySplit
            if contains_any(
                phase,
                &["dp", "table", "state", "memory", "subset", "sum", "fault"],
            ) =>
        {
            2.3
        }
        ReformulationMorphismKind::ZddFrontierCompression
            if contains_any(
                phase,
                &["frontier", "mem", "fault", "minflt", "state", "cover"],
            ) =>
        {
            2.2
        }
        ReformulationMorphismKind::IncrementalDeltaLocalSearch
            if contains_any(
                phase,
                &["local", "polish", "repair", "swap", "delta", "refine"],
            ) =>
        {
            2.3
        }
        _ => 0.0,
    }
}

fn cluster_affinity(kind: ReformulationMorphismKind, pred: &str) -> f64 {
    match kind {
        ReformulationMorphismKind::TieredFastPathShortCircuit
            if contains_any(pred, &["easy", "small", "sparse", "n <", "n <="]) =>
        {
            1.6
        }
        ReformulationMorphismKind::KernelizeDominance
            if contains_any(pred, &["sparse", "dup", "degree", "unit", "cover", "rows"]) =>
        {
            2.0
        }
        ReformulationMorphismKind::WordBitsetPacking
            if contains_any(pred, &["dense", "width", "cols", "n <=", "bits", "mask"]) =>
        {
            1.9
        }
        ReformulationMorphismKind::LagrangianDualFixing
            if contains_any(
                pred,
                &["gap", "tight", "large", "weighted", "cover", "cost"],
            ) =>
        {
            2.1
        }
        ReformulationMorphismKind::MeetInTheMiddleSchroeppelShamir
            if contains_any(pred, &["subset", "sum", "target", "weight", "n >=", "n <="]) =>
        {
            2.2
        }
        ReformulationMorphismKind::DpQuotientBinarySplit
            if contains_any(
                pred,
                &["target", "gcd", "modulo", "large", "weight", "capacity"],
            ) =>
        {
            2.1
        }
        ReformulationMorphismKind::ZddFrontierCompression
            if contains_any(
                pred,
                &["width", "frontier", "mem", "fault", "sparse", "overlap"],
            ) =>
        {
            2.0
        }
        ReformulationMorphismKind::IncrementalDeltaLocalSearch
            if contains_any(pred, &["feasible", "near", "polish", "plateau", "anytime"]) =>
        {
            1.9
        }
        _ => 0.0,
    }
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn default_blueprints() -> Vec<ReformulationBlueprint> {
    vec![
        ReformulationBlueprint {
            kind: ReformulationMorphismKind::TieredFastPathShortCircuit,
            direction_id: "tiered_fast_path_short_circuit".to_owned(),
            title: "Tiered Fast-Path Short-Circuit".to_owned(),
            rationale: "Eliminate startup, compile, and heavy-solver overhead on easy instances via exact O(n) short-circuit checks before launching general search or DP.".to_owned(),
            trigger_signals: vec!["compile".to_owned(), "startup".to_owned(), "minflt".to_owned(), "easy".to_owned(), "overhead".to_owned()],
            expected_regime: "High compile-tax or bimodal easy/hard instance distributions.".to_owned(),
            risk_notes: vec!["Ensure fast-path checks preserve exact feasibility and optimality.".to_owned()],
            skeleton: AlgorithmicSkeleton {
                representation_and_kernelize: "Parse compact primitive arrays lazily; defer allocating heavy tables until trivial checks fail.".to_owned(),
                fast_short_circuit_and_bound: "Run O(1)/O(n) exact detectors (empty residual, forced singleton, total-sum bound) to return immediately.".to_owned(),
                search_or_dp_core: "Dispatch non-trivial residuals to a specialized core selected by problem density and bit-width.".to_owned(),
                branching_priority_kernel: "Order candidate checks from cheapest high-hit predicate to rarest heavy predicate.".to_owned(),
            },
        },
        ReformulationBlueprint {
            kind: ReformulationMorphismKind::KernelizeDominance,
            direction_id: "kernelize_dominance".to_owned(),
            title: "Kernelization & Dominance Reduction".to_owned(),
            rationale: "Shrink the effective instance via exact fixpoint reduction rules (unit forcing, row/column dominance, duplicate collapsing) before branching.".to_owned(),
            trigger_signals: vec!["set-cover".to_owned(), "set_cover".to_owned(), "dominance".to_owned(), "kernel".to_owned(), "branch".to_owned()],
            expected_regime: "Combinatorial covering/packing problems with redundant rows or columns.".to_owned(),
            risk_notes: vec!["Re-verify tie-breaking and weighted dominance inequalities when costs are unequal.".to_owned()],
            skeleton: AlgorithmicSkeleton {
                representation_and_kernelize: "Maintain active row/column bitmasks and run unit-column, row-subset, and column-dominance fixpoint loops.".to_owned(),
                fast_short_circuit_and_bound: "Terminate immediately when uncovered mask hits zero or residual lower bound meets incumbent.".to_owned(),
                search_or_dp_core: "Run recursive reduction-at-every-node branch-and-bound on the compacted residual kernel.".to_owned(),
                branching_priority_kernel: "Select minimum-degree uncovered element, then branch on highest gain-per-cost covering sets.".to_owned(),
            },
        },
        ReformulationBlueprint {
            kind: ReformulationMorphismKind::WordBitsetPacking,
            direction_id: "word_bitset_packing".to_owned(),
            title: "Word / Bitset Representation Packing".to_owned(),
            rationale: "Replace object-heavy sets/lists with packed integer bitmasks to slash page faults, pointer chasing, and per-step transition latency.".to_owned(),
            trigger_signals: vec!["bitset".to_owned(), "bitmask".to_owned(), "set-cover".to_owned(), "subset-sum".to_owned(), "minflt".to_owned()],
            expected_regime: "Bit-parallel covering, reachability, or subset DP with small-to-moderate universe width.".to_owned(),
            risk_notes: vec!["Under CPython BigInt, avoid bitwise NOT (~x) and negative-operand bit tricks; prefer (a | b) ^ b and (x ^ (x - 1)).bit_length().".to_owned()],
            skeleton: AlgorithmicSkeleton {
                representation_and_kernelize: "Encode rows, active sets, or reachable sums into contiguous integer bitmasks (or fixed word arrays).".to_owned(),
                fast_short_circuit_and_bound: "Use popcount/bit_length on residual masks for O(1) feasibility and greedy packing bounds.".to_owned(),
                search_or_dp_core: "Execute mask transition loops with branchless word-level OR, AND-NOT-free XOR-OR, and shift operations.".to_owned(),
                branching_priority_kernel: "Iterate set bits strictly via LSB extraction without allocating temporary lists.".to_owned(),
            },
        },
        ReformulationBlueprint {
            kind: ReformulationMorphismKind::LagrangianDualFixing,
            direction_id: "lagrangian_dual_fixing".to_owned(),
            title: "Lagrangian Dual & Variable Fixing".to_owned(),
            rationale: "Tighten branch-and-bound lower bounds with dual multipliers and permanently fix variables whose reduced cost exceeds the optimality gap.".to_owned(),
            trigger_signals: vec!["set-cover".to_owned(), "set_cover".to_owned(), "dual".to_owned(), "lagrangian".to_owned(), "weighted".to_owned()],
            expected_regime: "Large weighted set-cover or integer programs where naive greedy bounds leave a wide gap.".to_owned(),
            risk_notes: vec!["Track floating-point rounding conservatively so valid optimal branches are never erroneously pruned.".to_owned()],
            skeleton: AlgorithmicSkeleton {
                representation_and_kernelize: "Store row/column sparse incidence arrays alongside dual multipliers and reduced-cost scratch buffers.".to_owned(),
                fast_short_circuit_and_bound: "Compute dual lower bound via subgradient ascent and prune/fix columns with rc >= ub - lb.".to_owned(),
                search_or_dp_core: "Alternate primal greedy repair from dual scores with exact reduced-cost fixing inside branch-and-bound.".to_owned(),
                branching_priority_kernel: "Branch on zero-reduced-cost columns with maximal residual degree on tight dual constraints.".to_owned(),
            },
        },
        ReformulationBlueprint {
            kind: ReformulationMorphismKind::MeetInTheMiddleSchroeppelShamir,
            direction_id: "meet_in_the_middle_schroeppel_shamir".to_owned(),
            title: "Meet-in-the-Middle (Schroeppel-Shamir)".to_owned(),
            rationale: "Split exponential subset enumeration into balanced quarters with streaming heap merges, trading O(2^(n/2)) RAM for O(2^(n/4)) RAM.".to_owned(),
            trigger_signals: vec!["subset-sum".to_owned(), "subset_sum".to_owned(), "meet".to_owned(), "mitm".to_owned(), "target".to_owned()],
            expected_regime: "Exact subset-sum or knapsack instances with n around 32..64 and huge numeric weights.".to_owned(),
            risk_notes: vec!["Monitor heap allocation overhead and page faults; prefer sorted two-pointer scan when 2^(n/2) fits in L2/L3 cache.".to_owned()],
            skeleton: AlgorithmicSkeleton {
                representation_and_kernelize: "Filter elements exceeding remaining target and partition weights into four balanced halves.".to_owned(),
                fast_short_circuit_and_bound: "Short-circuit via prefix-sum intervals and suffix min/max reachability before expanding quarter lists.".to_owned(),
                search_or_dp_core: "Generate sorted ascending/descending half-sums lazily with min/max heaps and match sum + complement == target.".to_owned(),
                branching_priority_kernel: "Balance quarter split weights to minimize peak generated pair count and early-stop on exact match.".to_owned(),
            },
        },
        ReformulationBlueprint {
            kind: ReformulationMorphismKind::DpQuotientBinarySplit,
            direction_id: "dp_quotient_binary_split".to_owned(),
            title: "DP Quotient & Binary Split".to_owned(),
            rationale: "Compress pseudo-polynomial DP state spaces using GCD/modulo quotient classes, duplicate binary splitting, and sparse reachable-state frontiers.".to_owned(),
            trigger_signals: vec!["subset-sum".to_owned(), "subset_sum".to_owned(), "dp".to_owned(), "gcd".to_owned(), "capacity".to_owned()],
            expected_regime: "Large capacities/targets with shared factors, repeated weights, or sparse reachable sums.".to_owned(),
            risk_notes: vec!["Preserve exact reconstruction metadata (parent mask or binary-split item counts) when outputting witness subsets.".to_owned()],
            skeleton: AlgorithmicSkeleton {
                representation_and_kernelize: "Divide weights and target by GCD, group identical weights with binary-split bundles, and keep parity/residue classes.".to_owned(),
                fast_short_circuit_and_bound: "Check residue feasibility modulo small primes/GCD and bound reachable sum intervals per stage.".to_owned(),
                search_or_dp_core: "Propagate sparse quotient DP tables or shifted reachability bitsets with in-place buffer reuse.".to_owned(),
                branching_priority_kernel: "Process large distinct weights before small flexible items to delay frontier growth.".to_owned(),
            },
        },
        ReformulationBlueprint {
            kind: ReformulationMorphismKind::ZddFrontierCompression,
            direction_id: "zdd_frontier_compression".to_owned(),
            title: "ZDD Frontier Compression".to_owned(),
            rationale: "Merge isomorphic search subproblems on-the-fly by memoizing canonical frontier signatures in a zero-suppressed decision-diagram layer.".to_owned(),
            trigger_signals: vec!["zdd".to_owned(), "frontier".to_owned(), "isomorphic".to_owned(), "mem".to_owned(), "minflt".to_owned()],
            expected_regime: "High-overlap sparse combinatorial instances with bounded active frontier width.".to_owned(),
            risk_notes: vec!["Fall back to plain search when frontier width exceeds memory budget to prevent cache thrashing.".to_owned()],
            skeleton: AlgorithmicSkeleton {
                representation_and_kernelize: "Order items/rows to minimize active cutwidth and represent each ZDD layer by compact integer frontier keys.".to_owned(),
                fast_short_circuit_and_bound: "Eliminate zero-terminal nodes immediately and prune frontier states violating remaining cost/sum bounds.".to_owned(),
                search_or_dp_core: "Perform breadth-first layer expansion merging identical frontier signatures with best-cost annotations.".to_owned(),
                branching_priority_kernel: "Choose variable ordering greedily minimizing max active frontier width across consecutive stages.".to_owned(),
            },
        },
        ReformulationBlueprint {
            kind: ReformulationMorphismKind::IncrementalDeltaLocalSearch,
            direction_id: "incremental_delta_local_search".to_owned(),
            title: "Incremental Delta Local Search".to_owned(),
            rationale: "Maintain O(1) incremental feasibility and objective deltas per move (add/drop/swap/eject) to escape local optima far faster than full recomputation.".to_owned(),
            trigger_signals: vec!["local".to_owned(), "swap".to_owned(), "delta".to_owned(), "polish".to_owned(), "plateau".to_owned()],
            expected_regime: "Anytime optimization or warm-started incumbent tightening under strict wall-clock budgets.".to_owned(),
            risk_notes: vec!["Verify final incumbent feasibility from scratch before returning to catch subtle incremental counter drift.".to_owned()],
            skeleton: AlgorithmicSkeleton {
                representation_and_kernelize: "Track per-element coverage counts (or residual slack), active set memberships, and move-gain heaps.".to_owned(),
                fast_short_circuit_and_bound: "Reject non-improving or infeasible swaps via O(1) delta counters before touching full instance arrays.".to_owned(),
                search_or_dp_core: "Alternate greedy repair, redundant-set removal, and tabu-guided eject/swap moves under deterministic step budget.".to_owned(),
                branching_priority_kernel: "Prioritize uniquely covered elements and highest marginal delta swaps while rotating tabu tenures.".to_owned(),
            },
        },
    ]
}
