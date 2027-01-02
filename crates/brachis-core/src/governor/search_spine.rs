//! Unified low-budget [`SearchSpine`] causal router consolidating island-budget focusing,
//! bottleneck hotspot extraction, Tier-0 deterministic zero-LLM dispatch, and a sample-efficient
//! 6-arm discounted Asymmetric-UCB bandit for Tier-1 hotspot-guided search.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::{SearchMode, VariationOpKind};
use crate::selection::compute_amdahl_attribution;
use crate::supernet::OperatorNode;

use super::presets::recommended_islands;

/// SQLite `bandit_states` key persisting [`SearchSpine`] across restarts and rollbacks.
pub const SEARCH_SPINE_STATE_KEY: &str = "search_spine_state";

/// Maximum active ticket-to-decision bindings retained in [`SearchSpine`].
const MAX_SPINE_TICKET_BINDINGS: usize = 64;
/// Default exponential discount factor for non-stationary low-budget bandit credit.
const DEFAULT_DISCOUNT_GAMMA: f64 = 0.85;
/// Default UCB exploration coefficient balanced for 10..100 evaluation budgets.
const DEFAULT_UCB_C: f64 = 0.9;
/// Compile/import tax share threshold (%) above which compile tax is the primary hotspot.
const COMPILE_TAX_HOTSPOT_PCT: f64 = 25.0;
/// Hard minimum normalized weight floor per spine arm so no arm permanently dies.
const SPINE_WEIGHT_FLOOR: f64 = 0.05;

/// Six-operator exploration/recombination/refinement rotation used by `Preset::Breakthrough`.
pub const BREAKTHROUGH_OPERATORS: [VariationOpKind; 6] = [
    VariationOpKind::E1Explore,
    VariationOpKind::Crossover,
    VariationOpKind::GepaMerge,
    VariationOpKind::M1Modify,
    VariationOpKind::Diff,
    VariationOpKind::M3Simplify,
];

/// Primary bottleneck hotspot extracted from live phase timings, bytecode telemetry,
/// counterexamples, and specialist portfolio state (Stage B).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotspotTarget {
    /// Startup, module import, or compile/load overhead dominates runtime.
    CompileOrImportTax,
    /// Input/output reading, parsing, or deserialization dominates runtime.
    IoParse,
    /// Core algorithmic search, dynamic programming, or dual loop dominates runtime.
    CoreSearchOrDual,
    /// Hot inner-loop CPython fast-local slot pressure exceeds the 16-slot fusion window.
    HotBytecodeSlots,
    /// Unresolved adversarial counterexamples exist in `CounterexampleArchive`.
    CounterexampleRepair,
    /// Disjoint per-instance Pareto specialists exist for portfolio/dispatcher merging.
    SpecialistNiche,
}

impl HotspotTarget {
    /// Returns the canonical `snake_case` hotspot identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompileOrImportTax => "compile_or_import_tax",
            Self::IoParse => "io_parse",
            Self::CoreSearchOrDual => "core_search_or_dual",
            Self::HotBytecodeSlots => "hot_bytecode_slots",
            Self::CounterexampleRepair => "counterexample_repair",
            Self::SpecialistNiche => "specialist_niche",
        }
    }
}

/// Six-arm action space routed by [`SearchSpine`]: four Tier-0 deterministic zero-LLM actions
/// and two Tier-1 hotspot-guided LLM variation actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchSpineAction {
    /// Tier-0: run adversarial CEGIS verification/shrinking against counterexamples.
    ZeroLlmCegisVerify,
    /// Tier-0: execute a parametric TPE hyperparameter sweep without burning LLM tokens.
    ZeroLlmParamSweep,
    /// Tier-0: run `aegraph` + `egglog` equality saturation splicing on hot expressions.
    ZeroLlmEqSatSplice,
    /// Tier-0: merge disjoint specialists via AutoFolio dispatcher or GEPA 3-way merge.
    ZeroLlmPortfolioMerge,
    /// Tier-1: focused hotspot-targeted micro-diff on the dominant bottleneck.
    FocusedMicroDiff,
    /// Tier-1: structural algorithmic pivot or contrastive crossover.
    StructuralPivotOrCrossover,
}

/// Stable ordered list of all six [`SearchSpineAction`] arms.
pub const ALL_SPINE_ACTIONS: [SearchSpineAction; 6] = [
    SearchSpineAction::ZeroLlmCegisVerify,
    SearchSpineAction::ZeroLlmParamSweep,
    SearchSpineAction::ZeroLlmEqSatSplice,
    SearchSpineAction::ZeroLlmPortfolioMerge,
    SearchSpineAction::FocusedMicroDiff,
    SearchSpineAction::StructuralPivotOrCrossover,
];

impl SearchSpineAction {
    /// Returns the canonical `snake_case` action name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZeroLlmCegisVerify => "zero_llm_cegis_verify",
            Self::ZeroLlmParamSweep => "zero_llm_param_sweep",
            Self::ZeroLlmEqSatSplice => "zero_llm_eqsat_splice",
            Self::ZeroLlmPortfolioMerge => "zero_llm_portfolio_merge",
            Self::FocusedMicroDiff => "focused_micro_diff",
            Self::StructuralPivotOrCrossover => "structural_pivot_or_crossover",
        }
    }

    /// Returns the dense arm index in `0..6`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::ZeroLlmCegisVerify => 0,
            Self::ZeroLlmParamSweep => 1,
            Self::ZeroLlmEqSatSplice => 2,
            Self::ZeroLlmPortfolioMerge => 3,
            Self::FocusedMicroDiff => 4,
            Self::StructuralPivotOrCrossover => 5,
        }
    }

    /// Returns `true` for deterministic Tier-0 zero-LLM synthesis/verification actions.
    #[must_use]
    pub const fn is_zero_llm(self) -> bool {
        matches!(
            self,
            Self::ZeroLlmCegisVerify
                | Self::ZeroLlmParamSweep
                | Self::ZeroLlmEqSatSplice
                | Self::ZeroLlmPortfolioMerge
        )
    }

    /// Maps this spine action to its compatible [`OperatorNode`] for `supernet_ext` / `supernet_op`.
    #[must_use]
    pub const fn to_operator_node(self) -> OperatorNode {
        match self {
            Self::ZeroLlmCegisVerify => OperatorNode::AdversarialCegisFuzz,
            Self::ZeroLlmParamSweep => OperatorNode::ParametricTpeSweep,
            Self::ZeroLlmEqSatSplice => OperatorNode::AegraphEqSatSynthesize,
            Self::ZeroLlmPortfolioMerge => OperatorNode::AutoFolioDispatch,
            Self::FocusedMicroDiff => OperatorNode::MicroSlotRefine,
            Self::StructuralPivotOrCrossover => OperatorNode::MacroParadigmPivot,
        }
    }

    /// Maps this spine action to a concrete [`OperatorNode`] while preserving operator diversity
    /// inside Tier-1 code-edit families (never returning diagnostic meta-ops such as
    /// `ProfileAndDecompose`, `DiagnoseStrategy`, or `EvolveSearchStrategy`).
    ///
    /// Invariant: `Self::from_operator_node(resolved) == Some(self)` for every returned node.
    #[must_use]
    pub const fn resolve_operator_node(
        self,
        sampled_op: OperatorNode,
        iteration: u64,
        has_mcts: bool,
    ) -> OperatorNode {
        if self.is_zero_llm() {
            return self.to_operator_node();
        }
        if let Some(mapped) = Self::from_operator_node(sampled_op)
            && matches!(
                (self, mapped),
                (Self::FocusedMicroDiff, Self::FocusedMicroDiff)
                    | (
                        Self::StructuralPivotOrCrossover,
                        Self::StructuralPivotOrCrossover
                    )
            )
        {
            return sampled_op;
        }
        match self {
            Self::StructuralPivotOrCrossover => {
                if has_mcts {
                    match iteration % 4 {
                        0 => OperatorNode::MacroParadigmPivot,
                        1 => OperatorNode::ContrastiveCrossover,
                        2 => OperatorNode::MctsProgressiveExpand,
                        _ => OperatorNode::MctsThoughtAlign,
                    }
                } else if iteration.is_multiple_of(2) {
                    OperatorNode::MacroParadigmPivot
                } else {
                    OperatorNode::ContrastiveCrossover
                }
            }
            Self::FocusedMicroDiff => OperatorNode::MicroSlotRefine,
            _ => self.to_operator_node(),
        }
    }

    /// Maps this spine action to its canonical [`VariationOpKind`].
    #[must_use]
    pub const fn to_variation_op(self) -> VariationOpKind {
        self.to_operator_node().to_variation_op()
    }

    /// Maps this spine action to its corresponding [`SearchMode`].
    #[must_use]
    pub const fn to_search_mode(self) -> SearchMode {
        match self {
            Self::ZeroLlmPortfolioMerge => SearchMode::MergeSpecialists,
            Self::ZeroLlmParamSweep => SearchMode::LocalTune,
            Self::ZeroLlmCegisVerify | Self::ZeroLlmEqSatSplice | Self::FocusedMicroDiff => {
                SearchMode::StructuralRefactor
            }
            Self::StructuralPivotOrCrossover => SearchMode::ArchitecturalPivot,
        }
    }

    /// Inverse mapping from real execution [`OperatorNode`]s into the 6-arm [`SearchSpineAction`].
    ///
    /// Returns `None` for diagnostic/meta operators (`ProfileAndDecompose`, `DiagnoseStrategy`,
    /// `EvolveSearchStrategy`, `EarlyExitConverged`) so meta-ops never pollute Tier-1 code-edit
    /// bandit arms.
    #[must_use]
    pub const fn from_operator_node(op: OperatorNode) -> Option<Self> {
        match op {
            OperatorNode::AdversarialCegisFuzz => Some(Self::ZeroLlmCegisVerify),
            OperatorNode::ParametricTpeSweep => Some(Self::ZeroLlmParamSweep),
            OperatorNode::AegraphEqSatSynthesize => Some(Self::ZeroLlmEqSatSplice),
            OperatorNode::AutoFolioDispatch | OperatorNode::GepaParetoMerge => {
                Some(Self::ZeroLlmPortfolioMerge)
            }
            OperatorNode::MicroSlotRefine => Some(Self::FocusedMicroDiff),
            OperatorNode::MacroParadigmPivot
            | OperatorNode::ContrastiveCrossover
            | OperatorNode::MctsProgressiveExpand
            | OperatorNode::MctsThoughtAlign => Some(Self::StructuralPivotOrCrossover),
            OperatorNode::ProfileAndDecompose
            | OperatorNode::DiagnoseStrategy
            | OperatorNode::EvolveSearchStrategy
            | OperatorNode::EarlyExitConverged => None,
        }
    }
}

/// Typed live telemetry inputs evaluated by [`SearchSpine::route`].
#[derive(Debug, Clone, Default)]
pub struct SearchSpineInput<'a> {
    /// Configured run evaluation budget (`config.max_iterations`).
    pub max_iterations: u64,
    /// Configured total archive islands (`archive.num_islands()`).
    pub num_islands: usize,
    /// Current 1-based scheduling iteration.
    pub iteration: u64,
    /// Consecutive evaluations without meaningful improvement.
    pub stagnation_steps: u64,
    /// Live Amdahl phase timing breakdown in milliseconds.
    pub phase_breakdown_ms: Option<&'a BTreeMap<String, f64>>,
    /// Measured compile/import tax in milliseconds, if reported.
    pub compile_tax_ms: Option<f64>,
    /// Maximum observed inner-loop hot local slots in the parent candidate, if audited.
    pub max_hot_local_slots: Option<usize>,
    /// Configured warning threshold for hot local slots (defaults to 16 when 0).
    pub hot_local_slot_limit: usize,
    /// Count of active counterexamples in `CounterexampleArchive`.
    pub unverified_counterexamples: usize,
    /// Whether disjoint Pareto/portfolio specialists are available to merge or dispatch.
    pub has_disjoint_specialists: bool,
    /// Whether `EVOLVE-PARAM` or active TPE hyperparameter slots exist on the parent.
    pub has_tunable_params: bool,
    /// Whether pure algebraic/bitwise expressions are eligible for `aegraph` + `egglog` splicing.
    pub has_eqsat_candidates: bool,
    /// Deterministic tie-breaking seed.
    pub seed: u64,
}

/// Stage A–C routing decision returned by [`SearchSpine::route`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchSpineDecision {
    /// Routing tier: `0` for deterministic zero-LLM preconditions, `1` for bandit-guided search.
    pub tier: u8,
    /// Stage A focused active island count (`1 <= effective <= num_islands`).
    pub effective_active_islands: usize,
    /// Stage B dominant bottleneck hotspot target.
    pub hotspot: HotspotTarget,
    /// Stage C chosen 6-arm spine action.
    pub action: SearchSpineAction,
    /// Compatible [`OperatorNode`] reflected onto `TaskTicket::supernet_ext`.
    pub operator_node: OperatorNode,
    /// Canonical [`VariationOpKind`] reflected onto `SelectionPlan::variation_op`.
    pub variation_op: VariationOpKind,
    /// Canonical [`SearchMode`] associated with `action`.
    pub search_mode: SearchMode,
    /// Concise causal explanation of why this hotspot and action were selected.
    pub reason: String,
}

/// Compact read-only telemetry summary of [`SearchSpine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchSpineSummaryDto {
    /// Most recently computed focused active island count.
    pub effective_active_islands: usize,
    /// Total routing decisions issued across the run.
    pub total_decisions: u64,
    /// Decisions routed to Tier-0 deterministic zero-LLM actions.
    pub tier0_decisions: u64,
    /// Decisions routed to Tier-1 hotspot-guided bandit actions.
    pub tier1_decisions: u64,
    /// Most recent extracted hotspot target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_hotspot: Option<HotspotTarget>,
    /// Most recent chosen spine action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_action: Option<SearchSpineAction>,
    /// Cumulative pull counts keyed by `SearchSpineAction::as_str()`.
    #[serde(default)]
    pub arm_pulls: BTreeMap<String, u64>,
    /// Observed win rates keyed by `SearchSpineAction::as_str()`.
    #[serde(default)]
    pub arm_win_rates: BTreeMap<String, f64>,
    /// Normalized live sampling weights across all 6 spine arms (summing to `1.0`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub arm_weights: BTreeMap<String, f64>,
    /// Detailed discounted Asymmetric-UCB statistics keyed by `SearchSpineAction::as_str()`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub arm_stats: BTreeMap<String, SpineArmStats>,
}

/// Per-arm discounted Asymmetric-UCB statistics inside [`SearchSpine`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpineArmStats {
    pub pulls: u64,
    pub wins: u64,
    pub discounted_pulls: f64,
    pub discounted_reward: f64,
    pub discounted_max_reward: f64,
    pub consecutive_failures: u32,
    pub last_iter: u64,
}

impl SpineArmStats {
    /// Returns observed win rate `wins / pulls` in `[0.0, 1.0]`.
    #[must_use]
    pub fn win_rate(&self) -> f64 {
        if self.pulls == 0 {
            0.0
        } else {
            (self.wins as f64 / self.pulls as f64).clamp(0.0, 1.0)
        }
    }

    /// Returns discounted mean reward for this arm.
    #[must_use]
    pub fn mean_reward(&self) -> f64 {
        if self.discounted_pulls > 1e-9 {
            self.discounted_reward / self.discounted_pulls
        } else {
            0.0
        }
    }
}

/// Stage A helper: computes the focused active island count via [`recommended_islands`]
/// so small budgets (`< 50` iterations) focus active islands instead of starving 5 islands,
/// while keeping every archive island index valid (`1 <= effective <= num_islands.max(1)`).
#[must_use]
pub fn effective_active_islands(max_iterations: u64, num_islands: usize) -> usize {
    let configured = num_islands.max(1);
    recommended_islands(max_iterations, configured)
        .recommended_islands
        .clamp(1, configured)
}

/// Stage B helper: extracts the primary [`HotspotTarget`] and a concise causal reason from
/// live `phase_breakdown_ms`, `compile_tax_ms`, bytecode hot-local slots, counterexamples,
/// and specialist availability.
#[must_use]
pub fn extract_hotspot_target(input: &SearchSpineInput<'_>) -> (HotspotTarget, String) {
    if input.unverified_counterexamples > 0 {
        return (
            HotspotTarget::CounterexampleRepair,
            format!(
                "{} active counterexample(s) require verification/repair",
                input.unverified_counterexamples
            ),
        );
    }

    let empty = BTreeMap::new();
    let phases = input.phase_breakdown_ms.unwrap_or(&empty);
    let (bottlenecks, compile_tax_pct) = compute_amdahl_attribution(phases, input.compile_tax_ms);

    if let Some(pct) = compile_tax_pct
        && pct >= COMPILE_TAX_HOTSPOT_PCT
    {
        return (
            HotspotTarget::CompileOrImportTax,
            format!("compile/import tax is {pct:.1}% of runtime"),
        );
    }
    if let Some(top) = bottlenecks.first() {
        let lower = top.name.to_ascii_lowercase();
        if top.is_compile_tax {
            return (
                HotspotTarget::CompileOrImportTax,
                format!(
                    "top Amdahl phase '{}' ({:.1}%) is compile/import tax",
                    top.name, top.pct
                ),
            );
        }
        if lower.contains("io")
            || lower.contains("parse")
            || lower.contains("read")
            || lower.contains("decode")
            || lower.contains("stdin")
        {
            return (
                HotspotTarget::IoParse,
                format!(
                    "top Amdahl phase '{}' ({:.1}%) is I/O/parse bound",
                    top.name, top.pct
                ),
            );
        }
    }

    let slot_limit = if input.hot_local_slot_limit == 0 {
        16
    } else {
        input.hot_local_slot_limit
    };
    if let Some(slots) = input.max_hot_local_slots
        && slots > slot_limit
    {
        return (
            HotspotTarget::HotBytecodeSlots,
            format!("hot inner-loop uses {slots} local slots (> {slot_limit} fusion window)"),
        );
    }

    if input.has_disjoint_specialists {
        return (
            HotspotTarget::SpecialistNiche,
            "disjoint specialist niches available for portfolio/merge".to_owned(),
        );
    }

    let reason = bottlenecks.first().map_or_else(
        || "core search/algorithmic loop targeted".to_owned(),
        |b| {
            format!(
                "top Amdahl phase '{}' ({:.1}%) in core search/dual loop",
                b.name, b.pct
            )
        },
    );
    (HotspotTarget::CoreSearchOrDual, reason)
}

/// Unified 2-tier causal search router persisting 6-arm discounted Asymmetric-UCB state
/// and ticket-scoped decision bindings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchSpine {
    discount_gamma: f64,
    ucb_c: f64,
    last_effective_islands: usize,
    total_decisions: u64,
    tier0_decisions: u64,
    tier1_decisions: u64,
    #[serde(default)]
    last_hotspot: Option<HotspotTarget>,
    #[serde(default)]
    last_action: Option<SearchSpineAction>,
    #[serde(default)]
    arms: BTreeMap<SearchSpineAction, SpineArmStats>,
    #[serde(default)]
    active_ticket_decisions: BTreeMap<String, SearchSpineDecision>,
}

impl Default for SearchSpine {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchSpine {
    /// Constructs a fresh [`SearchSpine`] with calibrated low-budget defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            discount_gamma: DEFAULT_DISCOUNT_GAMMA,
            ucb_c: DEFAULT_UCB_C,
            last_effective_islands: 1,
            total_decisions: 0,
            tier0_decisions: 0,
            tier1_decisions: 0,
            last_hotspot: None,
            last_action: None,
            arms: BTreeMap::new(),
            active_ticket_decisions: BTreeMap::new(),
        }
    }

    /// Executes Stages A, B, and C to produce a causal [`SearchSpineDecision`]:
    /// - Stage A: computes focused `effective_active_islands`.
    /// - Stage B: extracts the dominant [`HotspotTarget`].
    /// - Stage C: routes Tier-0 zero-LLM actions first when preconditions hold (subject to failure
    ///   backoff cooldown), else samples Tier-1 hotspot-guided actions via discounted Asymmetric-UCB.
    pub fn route(&mut self, input: &SearchSpineInput<'_>) -> SearchSpineDecision {
        let active_islands = effective_active_islands(input.max_iterations, input.num_islands);
        let (hotspot, hotspot_reason) = extract_hotspot_target(input);

        let (tier, action, tier_reason) =
            if let Some((zero_action, why)) = self.select_tier0_action(input, hotspot) {
                self.tier0_decisions = self.tier0_decisions.saturating_add(1);
                (0u8, zero_action, why)
            } else {
                self.tier1_decisions = self.tier1_decisions.saturating_add(1);
                let chosen = self.select_tier1_bandit_action(input, hotspot);
                let why = format!(
                    "tier1 discounted Asymmetric-UCB selected {} for {}",
                    chosen.as_str(),
                    hotspot.as_str()
                );
                (1u8, chosen, why)
            };

        self.total_decisions = self.total_decisions.saturating_add(1);
        self.last_effective_islands = active_islands;
        self.last_hotspot = Some(hotspot);
        self.last_action = Some(action);

        let operator_node = action.to_operator_node();
        SearchSpineDecision {
            tier,
            effective_active_islands: active_islands,
            hotspot,
            action,
            operator_node,
            variation_op: operator_node.to_variation_op(),
            search_mode: action.to_search_mode(),
            reason: format!("{tier_reason} ({hotspot_reason})"),
        }
    }

    /// Binds a scheduling `ticket_id` to its routed [`SearchSpineDecision`] for exact commit credit.
    pub fn bind_ticket(&mut self, ticket_id: impl Into<String>, decision: SearchSpineDecision) {
        let tid = ticket_id.into();
        if tid.is_empty() {
            return;
        }
        self.active_ticket_decisions.insert(tid, decision);
        while self.active_ticket_decisions.len() > MAX_SPINE_TICKET_BINDINGS {
            if let Some(oldest) = self.active_ticket_decisions.keys().next().cloned() {
                self.active_ticket_decisions.remove(&oldest);
            } else {
                break;
            }
        }
    }

    /// Consumes and returns the decision bound to `ticket_id`, if present.
    pub fn take_ticket_decision(&mut self, ticket_id: &str) -> Option<SearchSpineDecision> {
        self.active_ticket_decisions.remove(ticket_id)
    }

    /// Removes an abandoned ticket binding without recording bandit credit.
    pub fn release_ticket(&mut self, ticket_id: &str) -> bool {
        self.active_ticket_decisions.remove(ticket_id).is_some()
    }

    /// Updates the 6-arm discounted Asymmetric-UCB bandit after an evaluation commits.
    pub fn record_outcome(
        &mut self,
        action: SearchSpineAction,
        reward: f64,
        improved: bool,
        iteration: u64,
    ) {
        let r = if reward.is_finite() {
            reward.clamp(-2.0, 5.0)
        } else {
            0.0
        };
        let gamma = self.discount_gamma.clamp(0.5, 0.99);
        let stats = self.arms.entry(action).or_default();
        stats.pulls = stats.pulls.saturating_add(1);
        if improved {
            stats.wins = stats.wins.saturating_add(1);
            stats.consecutive_failures = 0;
        } else {
            stats.consecutive_failures = stats.consecutive_failures.saturating_add(1);
        }
        stats.discounted_pulls = stats.discounted_pulls * gamma + 1.0;
        stats.discounted_reward = stats.discounted_reward * gamma + r;
        let decayed_max = stats.discounted_max_reward * gamma;
        stats.discounted_max_reward = decayed_max.max(r);
        stats.last_iter = iteration;
    }

    /// Computes normalized live sampling weights across all 6 [`SearchSpineAction`] arms
    /// with a hard `0.05` recovery floor so status/handoff telemetry reflects the live spine.
    #[must_use]
    pub fn normalized_arm_weights(&self) -> BTreeMap<String, f64> {
        let total_pulls: f64 = ALL_SPINE_ACTIONS
            .iter()
            .map(|a| self.arms.get(a).map_or(0.0, |s| s.discounted_pulls))
            .sum::<f64>()
            .max(1.0);
        let ln_total = (total_pulls + 2.0).ln();
        let mut raw_scores = [0.0f64; 6];
        let mut max_score = f64::NEG_INFINITY;
        for action in ALL_SPINE_ACTIONS {
            let stats = self.arms.get(&action);
            let mean = stats.map_or(0.0, SpineArmStats::mean_reward);
            let max_r = stats.map_or(0.0, |s| s.discounted_max_reward.max(0.0));
            let pulls = stats.map_or(0.0, |s| s.discounted_pulls);
            let explore = self.ucb_c * (ln_total / (pulls + 1.0)).sqrt();
            let s = mean + 0.5 * max_r + explore;
            raw_scores[action.index()] = s;
            if s > max_score {
                max_score = s;
            }
        }
        let mut probs = [0.0f64; 6];
        let mut exp_sum = 0.0;
        for i in 0..6 {
            let e = ((raw_scores[i] - max_score) / 0.5).clamp(-30.0, 0.0).exp();
            probs[i] = e;
            exp_sum += e;
        }
        if exp_sum > 0.0 && exp_sum.is_finite() {
            for p in &mut probs {
                *p /= exp_sum;
            }
        } else {
            probs.fill(1.0 / 6.0);
        }
        let residual = (1.0 - SPINE_WEIGHT_FLOOR * 6.0).max(0.0);
        let mut out = BTreeMap::new();
        for action in ALL_SPINE_ACTIONS {
            let w = SPINE_WEIGHT_FLOOR + residual * probs[action.index()];
            let rounded = (w * 1000.0).round() / 1000.0;
            out.insert(action.as_str().to_owned(), rounded);
        }
        out
    }

    /// Returns a compact read-only telemetry snapshot of [`SearchSpine`].
    #[must_use]
    pub fn summary(&self) -> SearchSpineSummaryDto {
        let mut arm_pulls = BTreeMap::new();
        let mut arm_win_rates = BTreeMap::new();
        let mut arm_stats = BTreeMap::new();
        for action in ALL_SPINE_ACTIONS {
            let stats = self.arms.get(&action).cloned().unwrap_or_default();
            let key = action.as_str().to_owned();
            arm_pulls.insert(key.clone(), stats.pulls);
            arm_win_rates.insert(key.clone(), (stats.win_rate() * 1000.0).round() / 1000.0);
            arm_stats.insert(key, stats);
        }
        SearchSpineSummaryDto {
            effective_active_islands: self.last_effective_islands.max(1),
            total_decisions: self.total_decisions,
            tier0_decisions: self.tier0_decisions,
            tier1_decisions: self.tier1_decisions,
            last_hotspot: self.last_hotspot,
            last_action: self.last_action,
            arm_pulls,
            arm_win_rates,
            arm_weights: self.normalized_arm_weights(),
            arm_stats,
        }
    }

    fn tier0_cooldown_ready(&self, action: SearchSpineAction, iteration: u64) -> bool {
        let Some(stats) = self.arms.get(&action) else {
            return true;
        };
        if stats.pulls == 0 {
            return true;
        }
        let cooldown = if stats.consecutive_failures == 0 {
            2u64
        } else {
            u64::from(stats.consecutive_failures.min(4)).saturating_mul(3)
        };
        iteration >= stats.last_iter.saturating_add(cooldown)
    }

    fn select_tier0_action(
        &self,
        input: &SearchSpineInput<'_>,
        hotspot: HotspotTarget,
    ) -> Option<(SearchSpineAction, String)> {
        if input.unverified_counterexamples > 0
            && self.tier0_cooldown_ready(SearchSpineAction::ZeroLlmCegisVerify, input.iteration)
        {
            return Some((
                SearchSpineAction::ZeroLlmCegisVerify,
                "tier0 zero-LLM CEGIS verification prioritized".to_owned(),
            ));
        }
        if input.has_disjoint_specialists
            && self.tier0_cooldown_ready(SearchSpineAction::ZeroLlmPortfolioMerge, input.iteration)
        {
            return Some((
                SearchSpineAction::ZeroLlmPortfolioMerge,
                "tier0 zero-LLM portfolio/specialist merge prioritized".to_owned(),
            ));
        }
        if input.has_eqsat_candidates
            && matches!(
                hotspot,
                HotspotTarget::HotBytecodeSlots
                    | HotspotTarget::CoreSearchOrDual
                    | HotspotTarget::CompileOrImportTax
            )
            && self.tier0_cooldown_ready(SearchSpineAction::ZeroLlmEqSatSplice, input.iteration)
        {
            return Some((
                SearchSpineAction::ZeroLlmEqSatSplice,
                "tier0 zero-LLM aegraph/egglog splice prioritized".to_owned(),
            ));
        }
        if input.has_tunable_params
            && input.stagnation_steps < 4
            && self.tier0_cooldown_ready(SearchSpineAction::ZeroLlmParamSweep, input.iteration)
        {
            return Some((
                SearchSpineAction::ZeroLlmParamSweep,
                "tier0 zero-LLM parametric TPE sweep prioritized".to_owned(),
            ));
        }
        None
    }

    fn select_tier1_bandit_action(
        &self,
        input: &SearchSpineInput<'_>,
        hotspot: HotspotTarget,
    ) -> SearchSpineAction {
        let candidates = [
            SearchSpineAction::FocusedMicroDiff,
            SearchSpineAction::StructuralPivotOrCrossover,
        ];
        let total_pulls: f64 = candidates
            .iter()
            .map(|a| self.arms.get(a).map_or(0.0, |s| s.discounted_pulls))
            .sum::<f64>()
            .max(1.0);
        let ln_total = (total_pulls + 2.0).ln();

        let mut best_action = candidates[0];
        let mut best_score = f64::NEG_INFINITY;
        for action in candidates {
            let stats = self.arms.get(&action);
            let mean = stats.map_or(0.0, SpineArmStats::mean_reward);
            let max_r = stats.map_or(0.0, |s| s.discounted_max_reward.max(0.0));
            let pulls = stats.map_or(0.0, |s| s.discounted_pulls);
            let explore = self.ucb_c * (ln_total / (pulls + 1.0)).sqrt();
            let prior = hotspot_action_prior(hotspot, action, input.stagnation_steps);
            let jitter =
                deterministic_tie_break(input.seed, input.iteration, action.index()) * 1e-4;
            let ucb = mean + 0.5 * max_r + explore + prior + jitter;
            if ucb > best_score {
                best_score = ucb;
                best_action = action;
            }
        }
        best_action
    }
}

fn hotspot_action_prior(
    hotspot: HotspotTarget,
    action: SearchSpineAction,
    stagnation_steps: u64,
) -> f64 {
    let stag_pivot_boost = if stagnation_steps >= 4 { 0.45 } else { 0.0 };
    match (hotspot, action) {
        (
            HotspotTarget::CompileOrImportTax
            | HotspotTarget::IoParse
            | HotspotTarget::HotBytecodeSlots
            | HotspotTarget::CounterexampleRepair,
            SearchSpineAction::FocusedMicroDiff,
        ) => 0.35 - 0.5 * stag_pivot_boost,
        (
            HotspotTarget::CompileOrImportTax
            | HotspotTarget::IoParse
            | HotspotTarget::HotBytecodeSlots
            | HotspotTarget::CounterexampleRepair,
            SearchSpineAction::StructuralPivotOrCrossover,
        ) => stag_pivot_boost,
        (HotspotTarget::SpecialistNiche, SearchSpineAction::StructuralPivotOrCrossover) => {
            0.35 + stag_pivot_boost
        }
        (HotspotTarget::CoreSearchOrDual, SearchSpineAction::StructuralPivotOrCrossover) => {
            0.15 + stag_pivot_boost
        }
        (HotspotTarget::CoreSearchOrDual, SearchSpineAction::FocusedMicroDiff) => {
            if stagnation_steps >= 4 {
                0.0
            } else {
                0.2
            }
        }
        _ => 0.0,
    }
}

fn deterministic_tie_break(seed: u64, iter: u64, arm_idx: usize) -> f64 {
    let mut z = seed
        .wrapping_add(iter.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add((arm_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z as f64) / (u64::MAX as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_a_focuses_active_islands_for_low_budgets() {
        assert_eq!(effective_active_islands(10, 5), 1);
        assert_eq!(effective_active_islands(25, 5), 2);
        assert_eq!(effective_active_islands(40, 5), 4);
        assert_eq!(effective_active_islands(50, 5), 5);
        assert_eq!(effective_active_islands(100, 3), 3);
        assert_eq!(effective_active_islands(1, 5), 1);
    }

    #[test]
    fn stage_b_and_c_prioritize_tier0_zero_llm_and_learn_tier1_bandit() {
        let mut spine = SearchSpine::new();
        let phases = BTreeMap::from([
            ("compile_load_ms".to_owned(), 40.0),
            ("solve_ms".to_owned(), 60.0),
        ]);
        let dec = spine.route(&SearchSpineInput {
            max_iterations: 20,
            num_islands: 5,
            iteration: 1,
            phase_breakdown_ms: Some(&phases),
            compile_tax_ms: Some(40.0),
            unverified_counterexamples: 2,
            ..SearchSpineInput::default()
        });
        assert_eq!(dec.tier, 0);
        assert_eq!(dec.effective_active_islands, 2);
        assert_eq!(dec.hotspot, HotspotTarget::CounterexampleRepair);
        assert_eq!(dec.action, SearchSpineAction::ZeroLlmCegisVerify);
        assert!(dec.action.is_zero_llm());

        // When no Tier-0 precondition holds, Tier-1 selects hotspot-guided action and learns.
        let dec2 = spine.route(&SearchSpineInput {
            max_iterations: 20,
            num_islands: 5,
            iteration: 2,
            phase_breakdown_ms: Some(&phases),
            compile_tax_ms: Some(40.0),
            ..SearchSpineInput::default()
        });
        assert_eq!(dec2.tier, 1);
        assert_eq!(dec2.hotspot, HotspotTarget::CompileOrImportTax);
        assert_eq!(dec2.action, SearchSpineAction::FocusedMicroDiff);

        spine.record_outcome(SearchSpineAction::FocusedMicroDiff, 1.5, true, 2);
        let summary = spine.summary();
        assert_eq!(summary.total_decisions, 2);
        assert_eq!(summary.tier0_decisions, 1);
        assert_eq!(summary.tier1_decisions, 1);
        assert_eq!(
            summary.arm_pulls.get("focused_micro_diff").copied(),
            Some(1)
        );
        assert_eq!(summary.arm_weights.len(), 6);
        assert_eq!(summary.arm_stats.len(), 6);
    }

    #[test]
    fn diagnostic_meta_ops_never_map_to_tier1_code_edit_arms() {
        for meta_op in [
            OperatorNode::ProfileAndDecompose,
            OperatorNode::DiagnoseStrategy,
            OperatorNode::EvolveSearchStrategy,
            OperatorNode::EarlyExitConverged,
        ] {
            assert_eq!(SearchSpineAction::from_operator_node(meta_op), None);
            let resolved_micro =
                SearchSpineAction::FocusedMicroDiff.resolve_operator_node(meta_op, 1, true);
            assert_eq!(resolved_micro, OperatorNode::MicroSlotRefine);
            let resolved_struct = SearchSpineAction::StructuralPivotOrCrossover
                .resolve_operator_node(meta_op, 1, true);
            assert_eq!(
                SearchSpineAction::from_operator_node(resolved_struct),
                Some(SearchSpineAction::StructuralPivotOrCrossover)
            );
            assert_ne!(resolved_struct, meta_op);
        }
    }
}
