//! MaAS adaptive operator-DAG policy (arXiv:2502.04180) and AgentConductor
//! difficulty-interval density gating (arXiv:2602.17100).

use super::energy_ebr::ENERGY_DIM;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Total number of discrete operator nodes in the supernet DAG vocabulary.
pub const OPERATOR_COUNT: usize = 14;

/// Fallback energy threshold below which a converged EBR state qualifies for early exit
/// when no slot reference energy is provided (calibrated for 8-D `Softplus` energy scale).
const DEFAULT_EARLY_EXIT_ENERGY_THRESHOLD: f64 = 6.5;

/// Maximum L2 norm applied to a single REINFORCE parameter update.
const MAX_UPDATE_NORM: f64 = 2.0;

/// Maximum absolute parameter magnitude for policy weights and biases.
const MAX_POLICY_ABS: f64 = 8.0;

/// All canonical operator nodes selectable inside a sampled supernet DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperatorNode {
    /// Profile bottlenecks and decompose the target program.
    ProfileAndDecompose,
    /// Diagnose search stagnation and formulate strategic adjustments.
    DiagnoseStrategy,
    /// Execute a macro algorithmic paradigm pivot.
    MacroParadigmPivot,
    /// Recombine contrasting archive programs.
    ContrastiveCrossover,
    /// Merge complementary candidates along the GEPA Pareto frontier.
    GepaParetoMerge,
    /// Progressively expand an active MCTS search node.
    MctsProgressiveExpand,
    /// Align MCTS thought trajectories with objective feedback.
    MctsThoughtAlign,
    /// Refine a focused hot micro-slot in place.
    MicroSlotRefine,
    /// Apply equality saturation synthesis via `egglog`.
    AegraphEqSatSynthesize,
    /// Fuzz and shrink adversarial counterexamples via CEGIS.
    AdversarialCegisFuzz,
    /// Synthesize or update an AutoFolio/Hydra specialist dispatcher.
    AutoFolioDispatch,
    /// Run parametric TPE hyperparameter sweeps.
    ParametricTpeSweep,
    /// Evolve the declarative meta-search strategy policy.
    EvolveSearchStrategy,
    /// Exit early when EBR confirms calibrated basin convergence.
    EarlyExitConverged,
}

/// Stable ordered slice containing all 14 [`OperatorNode`] variants.
pub const ALL_OPERATORS: [OperatorNode; OPERATOR_COUNT] = [
    OperatorNode::ProfileAndDecompose,
    OperatorNode::DiagnoseStrategy,
    OperatorNode::MacroParadigmPivot,
    OperatorNode::ContrastiveCrossover,
    OperatorNode::GepaParetoMerge,
    OperatorNode::MctsProgressiveExpand,
    OperatorNode::MctsThoughtAlign,
    OperatorNode::MicroSlotRefine,
    OperatorNode::AegraphEqSatSynthesize,
    OperatorNode::AdversarialCegisFuzz,
    OperatorNode::AutoFolioDispatch,
    OperatorNode::ParametricTpeSweep,
    OperatorNode::EvolveSearchStrategy,
    OperatorNode::EarlyExitConverged,
];

impl OperatorNode {
    /// Returns the stable `snake_case` identifier for this operator.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::ProfileAndDecompose => "profile_and_decompose",
            Self::DiagnoseStrategy => "diagnose_strategy",
            Self::MacroParadigmPivot => "macro_paradigm_pivot",
            Self::ContrastiveCrossover => "contrastive_crossover",
            Self::GepaParetoMerge => "gepa_pareto_merge",
            Self::MctsProgressiveExpand => "mcts_progressive_expand",
            Self::MctsThoughtAlign => "mcts_thought_align",
            Self::MicroSlotRefine => "micro_slot_refine",
            Self::AegraphEqSatSynthesize => "aegraph_eq_sat_synthesize",
            Self::AdversarialCegisFuzz => "adversarial_cegis_fuzz",
            Self::AutoFolioDispatch => "auto_folio_dispatch",
            Self::ParametricTpeSweep => "parametric_tpe_sweep",
            Self::EvolveSearchStrategy => "evolve_search_strategy",
            Self::EarlyExitConverged => "early_exit_converged",
        }
    }

    /// Returns the dense matrix row index for this operator inside [`MaasDagPolicy`].
    #[must_use]
    pub const fn index(&self) -> usize {
        match self {
            Self::ProfileAndDecompose => 0,
            Self::DiagnoseStrategy => 1,
            Self::MacroParadigmPivot => 2,
            Self::ContrastiveCrossover => 3,
            Self::GepaParetoMerge => 4,
            Self::MctsProgressiveExpand => 5,
            Self::MctsThoughtAlign => 6,
            Self::MicroSlotRefine => 7,
            Self::AegraphEqSatSynthesize => 8,
            Self::AdversarialCegisFuzz => 9,
            Self::AutoFolioDispatch => 10,
            Self::ParametricTpeSweep => 11,
            Self::EvolveSearchStrategy => 12,
            Self::EarlyExitConverged => 13,
        }
    }

    /// Returns `true` for operators executed deterministically without stochastic LLM sampling.
    #[must_use]
    pub const fn is_deterministic(&self) -> bool {
        matches!(
            self,
            Self::ProfileAndDecompose
                | Self::AegraphEqSatSynthesize
                | Self::AdversarialCegisFuzz
                | Self::AutoFolioDispatch
                | Self::ParametricTpeSweep
                | Self::EarlyExitConverged
        )
    }

    /// Returns `true` for operators that benefit from a deep reasoning compute tier.
    #[must_use]
    pub const fn is_deep_reasoning(&self) -> bool {
        matches!(
            self,
            Self::DiagnoseStrategy
                | Self::MacroParadigmPivot
                | Self::ContrastiveCrossover
                | Self::MctsThoughtAlign
                | Self::EvolveSearchStrategy
        )
    }

    /// Returns the relative normalized cost penalty weight in `[0.0, 1.0]`.
    #[must_use]
    pub const fn default_cost_weight(&self) -> f64 {
        match self {
            Self::EarlyExitConverged => 0.0,
            Self::ProfileAndDecompose | Self::ParametricTpeSweep => 0.15,
            Self::AegraphEqSatSynthesize | Self::AdversarialCegisFuzz | Self::AutoFolioDispatch => {
                0.25
            }
            Self::MicroSlotRefine | Self::GepaParetoMerge => 0.4,
            Self::DiagnoseStrategy | Self::MctsProgressiveExpand | Self::ContrastiveCrossover => {
                0.65
            }
            Self::MctsThoughtAlign | Self::EvolveSearchStrategy | Self::MacroParadigmPivot => 0.9,
        }
    }

    /// Returns the canonical ASG operation prefix uniquely identifying this operator node.
    #[must_use]
    pub const fn asg_prefix(&self) -> &'static str {
        match self {
            Self::ProfileAndDecompose => "profile",
            Self::DiagnoseStrategy => "diagnose",
            Self::MacroParadigmPivot => "pivot",
            Self::ContrastiveCrossover => "crossover",
            Self::GepaParetoMerge => "gepa",
            Self::MctsProgressiveExpand => "mcts_expand",
            Self::MctsThoughtAlign => "mcts_align",
            Self::MicroSlotRefine => "refine",
            Self::AegraphEqSatSynthesize => "eqsat",
            Self::AdversarialCegisFuzz => "cegis",
            Self::AutoFolioDispatch => "portfolio",
            Self::ParametricTpeSweep => "tpe",
            Self::EvolveSearchStrategy => "strategy",
            Self::EarlyExitConverged => "early_exit",
        }
    }

    /// Maps this authoritative supernet operator node to its canonical [`VariationOpKind`].
    #[must_use]
    pub const fn to_variation_op(&self) -> crate::model::VariationOpKind {
        use crate::model::VariationOpKind;
        match self {
            Self::ProfileAndDecompose | Self::DiagnoseStrategy | Self::EvolveSearchStrategy => {
                VariationOpKind::Reflection
            }
            Self::MacroParadigmPivot => VariationOpKind::E1Explore,
            Self::ContrastiveCrossover => VariationOpKind::Crossover,
            Self::GepaParetoMerge => VariationOpKind::GepaMerge,
            Self::MctsProgressiveExpand => VariationOpKind::MctsExpand,
            Self::MctsThoughtAlign => VariationOpKind::ReEvoShort,
            Self::MicroSlotRefine | Self::EarlyExitConverged => VariationOpKind::Diff,
            Self::AegraphEqSatSynthesize => VariationOpKind::M3Simplify,
            Self::AdversarialCegisFuzz | Self::AutoFolioDispatch => VariationOpKind::M1Modify,
            Self::ParametricTpeSweep => VariationOpKind::TpeSample,
        }
    }
}

/// Default neutral AST size ratio relative to seed (`1.0` = identical size).
const fn default_ast_size_ratio() -> f64 {
    1.0
}

/// Default neutral rolling stepping-stone hit rate (`0.5`).
const fn default_stepping_stone_hit_rate() -> f64 {
    0.5
}

/// Runtime context supplied to [`MaasDagPolicy::sample_dag`] and [`MaasDagPolicy::reinforce_update`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupernetContext {
    /// Current 8-dimensional latent state features.
    pub state_features: [f64; ENERGY_DIM],
    /// Current ASG right-congruence state name.
    pub current_asg_state: String,
    /// Optional gap ratio `eta` estimating algorithmic headroom.
    pub gap_ratio_eta: Option<f64>,
    /// Current exploration intensity in `[0.0, 1.0]`.
    pub exploration_intensity: f64,
    /// Whether the search window is currently stagnating.
    pub is_stagnating: bool,
    /// Whether specialist portfolio members exist for dispatching.
    pub has_specialists: bool,
    /// Whether an MCTS tree is currently active.
    pub has_mcts_active: bool,
    /// Percentage of runtime spent compiling or marshaling.
    pub compile_tax_pct: f64,
    /// Live AST/code size ratio of current champion relative to seed (`1.0` = parity).
    #[serde(default = "default_ast_size_ratio")]
    pub ast_size_ratio: f64,
    /// Rolling-window stepping-stone hit rate in `[0.0, 1.0]`.
    #[serde(default = "default_stepping_stone_hit_rate")]
    pub stepping_stone_hit_rate: f64,
    /// Operators temporarily barred by anomaly detection or tabu policy.
    #[serde(default)]
    pub tabu_operators: Vec<OperatorNode>,
    /// Positive success priors keyed by ASG canonical symbol or operator prefix.
    #[serde(default)]
    pub fsm_pos_priors: BTreeMap<String, f64>,
    /// Optional EBR scalar energy at the current state for early-exit evaluation.
    #[serde(default)]
    pub ebr_energy: Option<f64>,
    /// Optional slot reference energy calibrating early-exit eligibility against the EBR scale.
    #[serde(default)]
    pub ebr_reference_energy: Option<f64>,
    /// Whether calibrated EBR criteria mark the active slot as converged.
    #[serde(default)]
    pub ebr_converged: bool,
}

impl Default for SupernetContext {
    fn default() -> Self {
        Self {
            state_features: [0.0; ENERGY_DIM],
            current_asg_state: "init".to_owned(),
            gap_ratio_eta: None,
            exploration_intensity: 0.5,
            is_stagnating: false,
            has_specialists: false,
            has_mcts_active: false,
            compile_tax_pct: 0.0,
            ast_size_ratio: default_ast_size_ratio(),
            stepping_stone_hit_rate: default_stepping_stone_hit_rate(),
            tabu_operators: Vec::new(),
            fsm_pos_priors: BTreeMap::new(),
            ebr_energy: None,
            ebr_reference_energy: None,
            ebr_converged: false,
        }
    }
}

/// Per-operator ticket-scoped credit assignment statistics.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OperatorCreditStats {
    /// Number of tickets that sampled this operator.
    pub sampled_count: u64,
    /// Number of commits that matched and credited this operator via its bound ticket.
    pub credited_count: u64,
    /// Number of credited commits that improved parent or promoted a champion.
    pub win_count: u64,
    /// Number of credited commits admitted as stepping stones without promoting champion.
    pub stepping_stone_count: u64,
    /// Cumulative REINFORCE reward attributed to this operator.
    pub reward_sum: f64,
}

impl OperatorCreditStats {
    /// Returns observed win rate `win_count / credited_count` in `[0.0, 1.0]`.
    #[must_use]
    pub fn win_rate(&self) -> f64 {
        if self.credited_count == 0 {
            0.0
        } else {
            (self.win_count as f64) / (self.credited_count as f64)
        }
    }

    /// Returns realized ticket execution rate `credited_count / sampled_count` clamped to `[0.0, 1.0]`.
    #[must_use]
    pub fn execution_rate(&self) -> f64 {
        if self.sampled_count == 0 {
            0.0
        } else {
            ((self.credited_count as f64) / (self.sampled_count as f64)).clamp(0.0, 1.0)
        }
    }
}

/// Aggregated ticket-scoped supernet execution and per-operator win-rate telemetry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SupernetCreditStats {
    /// Total tickets sampled by the MaAS operator-DAG policy.
    pub total_sampled: u64,
    /// Total ticket-scoped commits credited back to their exact sampled operator/context.
    pub total_credited: u64,
    /// Total commits lacking a ticket-scoped binding (intentionally skipped from REINFORCE).
    pub unmatched_commits: u64,
    /// Fraction of sampled tickets that completed and credited (`total_credited / total_sampled`).
    pub real_execution_rate: f64,
    /// Per-operator win rates (`operator_name -> win_rate`).
    #[serde(default)]
    pub per_operator_win_rate: BTreeMap<String, f64>,
    /// Detailed per-operator credit counters (`operator_name -> stats`).
    #[serde(default)]
    pub per_operator: BTreeMap<String, OperatorCreditStats>,
}

/// Sampled supernet execution plan bounded by AgentConductor density caps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampledOperatorDag {
    /// Primary operator chosen for the next attempt.
    pub active_operator: OperatorNode,
    /// Ordered execution chain capped by the context difficulty interval.
    pub ordered_nodes: Vec<OperatorNode>,
    /// Normalized directed edge density within the sampled DAG.
    pub edge_density: f64,
    /// Whether early exit was eligible under calibrated EBR criteria.
    pub early_exit_eligible: bool,
    /// Recommended compute tier (`"fast"` or `"deep"`).
    pub recommended_compute_tier: String,
    /// Full softmax probability distribution over all 14 operators.
    pub action_probs: BTreeMap<OperatorNode, f64>,
    /// Natural log probability of `active_operator` under the sampling distribution.
    pub log_prob: f64,
}

/// Cost-aware linear softmax policy over the 14 supernet operators trained with REINFORCE.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaasDagPolicy {
    /// Linear weight matrix indexed by `[operator_index][feature_index]`.
    pub theta: [[f64; ENERGY_DIM]; OPERATOR_COUNT],
    /// Per-operator bias terms.
    pub bias: [f64; OPERATOR_COUNT],
    /// Exponential moving average baseline subtracted from returns.
    pub running_baseline: f64,
    /// Smoothing coefficient for `running_baseline` updates.
    pub baseline_ema: f64,
    /// Count of REINFORCE updates applied.
    pub updates_applied: u64,
    /// Per-operator ticket-scoped sampling and credit attribution counters.
    #[serde(default)]
    pub operator_stats: BTreeMap<OperatorNode, OperatorCreditStats>,
    /// Total tickets sampled by this policy.
    #[serde(default)]
    pub total_sampled: u64,
    /// Total commits matched and credited to their exact sampled operator.
    #[serde(default)]
    pub total_credited: u64,
    /// Total commits lacking a ticket-scoped binding (skipped from REINFORCE).
    #[serde(default)]
    pub unmatched_commits: u64,
}

impl Default for MaasDagPolicy {
    fn default() -> Self {
        let mut bias = [0.0; OPERATOR_COUNT];
        bias[OperatorNode::ProfileAndDecompose.index()] = 0.25;
        bias[OperatorNode::MicroSlotRefine.index()] = 0.2;
        bias[OperatorNode::MacroParadigmPivot.index()] = 0.1;
        bias[OperatorNode::AegraphEqSatSynthesize.index()] = 0.05;
        bias[OperatorNode::EarlyExitConverged.index()] = -2.0;
        Self {
            theta: [[0.0; ENERGY_DIM]; OPERATOR_COUNT],
            bias,
            running_baseline: 0.0,
            baseline_ema: 0.9,
            updates_applied: 0,
            operator_stats: BTreeMap::new(),
            total_sampled: 0,
            total_credited: 0,
            unmatched_commits: 0,
        }
    }
}

impl MaasDagPolicy {
    /// Creates a new default MaAS operator-DAG policy.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes normalized action probabilities for `ctx` with tabu masking.
    #[must_use]
    pub fn action_probabilities(&self, ctx: &SupernetContext) -> [f64; OPERATOR_COUNT] {
        let mut logits = [0.0; OPERATOR_COUNT];
        let all_tabu = ctx.tabu_operators.len() >= OPERATOR_COUNT;
        let early_exit_eligible = is_early_exit_eligible(ctx);
        for op in ALL_OPERATORS {
            let idx = op.index();
            if !all_tabu && ctx.tabu_operators.contains(&op) {
                logits[idx] = -1e9;
                continue;
            }
            let linear: f64 = self.theta[idx]
                .iter()
                .zip(ctx.state_features.iter())
                .map(|(w, x)| w * x)
                .sum();
            logits[idx] =
                linear + self.bias[idx] + context_prior_logit(op, ctx, early_exit_eligible);
        }
        softmax(&logits)
    }

    /// Samples an operator DAG deterministically from `rng_seed`, enforcing difficulty-interval
    /// density caps and calibrated early-exit eligibility.
    #[must_use]
    pub fn sample_dag(&self, ctx: &SupernetContext, rng_seed: u64) -> SampledOperatorDag {
        let probs = self.action_probabilities(ctx);
        let early_exit_eligible = is_early_exit_eligible(ctx)
            && !ctx
                .tabu_operators
                .contains(&OperatorNode::EarlyExitConverged);

        let difficulty = estimate_difficulty(ctx);
        let (max_nodes, max_density) = difficulty_density_cap(difficulty);

        let active_operator = if early_exit_eligible {
            OperatorNode::EarlyExitConverged
        } else {
            sample_categorical(&probs, rng_seed)
        };
        let log_prob = probs[active_operator.index()].max(1e-12).ln();

        let mut ordered_nodes = vec![active_operator];
        if active_operator != OperatorNode::EarlyExitConverged {
            let mut ranked = ALL_OPERATORS;
            ranked.sort_by(|a, b| {
                probs[b.index()]
                    .total_cmp(&probs[a.index()])
                    .then_with(|| a.index().cmp(&b.index()))
            });
            for candidate in ranked {
                if ordered_nodes.len() >= max_nodes {
                    break;
                }
                if candidate == OperatorNode::EarlyExitConverged
                    || candidate == active_operator
                    || ctx.tabu_operators.contains(&candidate)
                {
                    continue;
                }
                ordered_nodes.push(candidate);
            }
        }

        let edge_density = if ordered_nodes.len() <= 1 {
            0.0
        } else {
            ((ordered_nodes.len() - 1) as f64 / 4.0).min(max_density)
        };
        let recommended_compute_tier = if active_operator.is_deep_reasoning()
            || (difficulty >= 0.65 && !early_exit_eligible)
        {
            "deep".to_owned()
        } else {
            "fast".to_owned()
        };

        let mut action_probs = BTreeMap::new();
        for op in ALL_OPERATORS {
            action_probs.insert(op, probs[op.index()]);
        }
        SampledOperatorDag {
            active_operator,
            ordered_nodes,
            edge_density,
            early_exit_eligible,
            recommended_compute_tier,
            action_probs,
            log_prob,
        }
    }

    /// Performs a baseline-subtracted cost-aware REINFORCE gradient update with norm clamping.
    pub fn reinforce_update(
        &mut self,
        ctx: &SupernetContext,
        chosen: OperatorNode,
        reward: f64,
        cost: f64,
        lr: f64,
        lambda_cost: f64,
    ) {
        if !reward.is_finite() || !cost.is_finite() || !lr.is_finite() || !lambda_cost.is_finite() {
            return;
        }
        let step_lr = lr.clamp(1e-5, 1.0);
        let net_return = reward - lambda_cost.max(0.0) * cost.max(0.0);
        let advantage = (net_return - self.running_baseline).clamp(-5.0, 5.0);
        let ema = self.baseline_ema.clamp(0.0, 0.999);
        self.running_baseline = ema * self.running_baseline + (1.0 - ema) * net_return;

        let probs = self.action_probabilities(ctx);
        let chosen_idx = chosen.index();
        let mut grad_theta = [[0.0; ENERGY_DIM]; OPERATOR_COUNT];
        let mut grad_bias = [0.0; OPERATOR_COUNT];
        let mut sq_norm = 0.0;

        for r in 0..OPERATOR_COUNT {
            let indicator = if r == chosen_idx { 1.0 } else { 0.0 };
            let coeff = indicator - probs[r];
            grad_bias[r] = coeff;
            sq_norm += coeff * coeff;
            for (c, &feat) in ctx.state_features.iter().enumerate() {
                let x = if feat.is_finite() { feat } else { 0.0 };
                let g = coeff * x;
                grad_theta[r][c] = g;
                sq_norm += g * g;
            }
        }
        let norm = sq_norm.sqrt();
        let scale = if norm > MAX_UPDATE_NORM {
            MAX_UPDATE_NORM / norm
        } else {
            1.0
        };
        for (r, gt_row) in grad_theta.iter().enumerate() {
            self.bias[r] = (self.bias[r] + step_lr * advantage * grad_bias[r] * scale)
                .clamp(-MAX_POLICY_ABS, MAX_POLICY_ABS);
            for (c, &gt) in gt_row.iter().enumerate() {
                self.theta[r][c] = (self.theta[r][c] + step_lr * advantage * gt * scale)
                    .clamp(-MAX_POLICY_ABS, MAX_POLICY_ABS);
            }
        }
        self.updates_applied = self.updates_applied.saturating_add(1);
    }

    /// Records that a ticket sampled `operator` at scheduling time.
    pub fn record_sampled(&mut self, operator: OperatorNode) {
        self.total_sampled = self.total_sampled.saturating_add(1);
        let entry = self.operator_stats.entry(operator).or_default();
        entry.sampled_count = entry.sampled_count.saturating_add(1);
    }

    /// Records a ticket-scoped credit assignment outcome for `operator`.
    pub fn record_credit(
        &mut self,
        operator: OperatorNode,
        won: bool,
        stepping_stone: bool,
        reward: f64,
    ) {
        self.total_credited = self.total_credited.saturating_add(1);
        let entry = self.operator_stats.entry(operator).or_default();
        entry.credited_count = entry.credited_count.saturating_add(1);
        if won {
            entry.win_count = entry.win_count.saturating_add(1);
        }
        if stepping_stone {
            entry.stepping_stone_count = entry.stepping_stone_count.saturating_add(1);
        }
        if reward.is_finite() {
            entry.reward_sum += reward;
        }
    }

    /// Records a commit that lacked an active ticket binding and was excluded from REINFORCE.
    pub fn record_unmatched_commit(&mut self) {
        self.unmatched_commits = self.unmatched_commits.saturating_add(1);
    }

    /// Summarizes real execution rate and per-operator win rates across all credited tickets.
    #[must_use]
    pub fn credit_stats(&self) -> SupernetCreditStats {
        let real_execution_rate = if self.total_sampled == 0 {
            0.0
        } else {
            ((self.total_credited as f64) / (self.total_sampled as f64)).clamp(0.0, 1.0)
        };
        let mut per_operator = BTreeMap::new();
        let mut per_operator_win_rate = BTreeMap::new();
        for (&op, stats) in &self.operator_stats {
            let key = op.as_str().to_owned();
            per_operator_win_rate.insert(key.clone(), stats.win_rate());
            per_operator.insert(key, stats.clone());
        }
        SupernetCreditStats {
            total_sampled: self.total_sampled,
            total_credited: self.total_credited,
            unmatched_commits: self.unmatched_commits,
            real_execution_rate,
            per_operator_win_rate,
            per_operator,
        }
    }
}

fn is_early_exit_eligible(ctx: &SupernetContext) -> bool {
    let threshold = ctx
        .ebr_reference_energy
        .filter(|e| e.is_finite() && *e > 0.0)
        .unwrap_or(DEFAULT_EARLY_EXIT_ENERGY_THRESHOLD);
    ctx.ebr_converged
        && ctx
            .ebr_energy
            .is_some_and(|e| e.is_finite() && e <= threshold)
}

fn estimate_difficulty(ctx: &SupernetContext) -> f64 {
    let mut score = 0.25 * ctx.exploration_intensity.clamp(0.0, 1.0);
    if ctx.is_stagnating {
        score += 0.35;
    }
    if let Some(eta) = ctx.gap_ratio_eta
        && eta.is_finite()
    {
        score += ((eta - 1.0).max(0.0) / 4.0).clamp(0.0, 0.3);
    }
    if ctx.compile_tax_pct.is_finite() {
        score += (ctx.compile_tax_pct.max(0.0) / 100.0).clamp(0.0, 0.15);
    }
    if let Some(energy) = ctx.ebr_energy
        && energy.is_finite()
    {
        score += (energy / 6.0).clamp(0.0, 0.25);
    }
    if ctx.stepping_stone_hit_rate.is_finite() && ctx.stepping_stone_hit_rate < 0.25 {
        score += 0.1 * (1.0 - (ctx.stepping_stone_hit_rate.clamp(0.0, 0.25) / 0.25));
    }
    score.clamp(0.0, 1.0)
}

fn difficulty_density_cap(difficulty: f64) -> (usize, f64) {
    if difficulty < 0.3 {
        (2, 0.25)
    } else if difficulty < 0.65 {
        (3, 0.55)
    } else {
        (4, 0.85)
    }
}

fn context_prior_logit(op: OperatorNode, ctx: &SupernetContext, early_exit: bool) -> f64 {
    let fsm_bonus = ctx
        .fsm_pos_priors
        .get(op.as_str())
        .or_else(|| ctx.fsm_pos_priors.get(op.asg_prefix()))
        .copied()
        .filter(|v| v.is_finite())
        .map_or(0.0, |p| 0.35 * p.clamp(-2.0, 2.0));
    let mode_bonus = match op {
        OperatorNode::EarlyExitConverged => {
            if early_exit {
                6.0
            } else {
                -5.0
            }
        }
        OperatorNode::MacroParadigmPivot | OperatorNode::EvolveSearchStrategy => {
            if ctx.is_stagnating { 0.8 } else { 0.0 }
        }
        OperatorNode::AutoFolioDispatch => {
            if ctx.has_specialists {
                0.7
            } else {
                -1.5
            }
        }
        OperatorNode::MctsProgressiveExpand | OperatorNode::MctsThoughtAlign => {
            if ctx.has_mcts_active { 0.6 } else { -1.0 }
        }
        OperatorNode::AegraphEqSatSynthesize
            if ctx.compile_tax_pct > 25.0 || ctx.ast_size_ratio > 1.5 =>
        {
            0.3
        }
        _ => 0.0,
    };
    fsm_bonus + mode_bonus
}

fn softmax(logits: &[f64; OPERATOR_COUNT]) -> [f64; OPERATOR_COUNT] {
    let max_val = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let mut exps = [0.0; OPERATOR_COUNT];
    let mut sum = 0.0;
    for (dst, &val) in exps.iter_mut().zip(logits.iter()) {
        if val.is_finite() {
            let e = (val - max_val).exp();
            *dst = e;
            sum += e;
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        return [1.0 / OPERATOR_COUNT as f64; OPERATOR_COUNT];
    }
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

fn sample_categorical(probs: &[f64; OPERATOR_COUNT], seed: u64) -> OperatorNode {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = (z as f64) / (u64::MAX as f64);

    let mut cdf = 0.0;
    for op in ALL_OPERATORS {
        cdf += probs[op.index()];
        if u <= cdf {
            return op;
        }
    }
    OperatorNode::MicroSlotRefine
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_cap_scales_down_for_easy_problems() {
        let policy = MaasDagPolicy::default();
        let easy = SupernetContext {
            exploration_intensity: 0.1,
            gap_ratio_eta: Some(1.0),
            is_stagnating: false,
            ebr_energy: Some(0.1),
            ..SupernetContext::default()
        };
        let hard = SupernetContext {
            exploration_intensity: 0.9,
            gap_ratio_eta: Some(6.0),
            is_stagnating: true,
            ebr_energy: Some(4.0),
            ..SupernetContext::default()
        };
        let dag_easy = policy.sample_dag(&easy, 42);
        let dag_hard = policy.sample_dag(&hard, 42);
        assert!(dag_easy.ordered_nodes.len() <= 2);
        assert!(dag_easy.edge_density <= 0.25);
        assert!(dag_hard.ordered_nodes.len() >= dag_easy.ordered_nodes.len());
        assert!(dag_hard.edge_density > dag_easy.edge_density);
    }

    #[test]
    fn all_operator_asg_prefixes_are_distinct() {
        let mut seen = std::collections::BTreeSet::new();
        for op in ALL_OPERATORS {
            assert!(
                seen.insert(op.asg_prefix()),
                "duplicate asg_prefix '{}' for {:?}",
                op.asg_prefix(),
                op
            );
        }
        assert_eq!(seen.len(), OPERATOR_COUNT);
    }

    #[test]
    fn early_exit_fires_on_converged_low_energy_state() {
        let policy = MaasDagPolicy::default();
        let ctx = SupernetContext {
            ebr_converged: true,
            ebr_energy: Some(0.05),
            ..SupernetContext::default()
        };
        let dag = policy.sample_dag(&ctx, 7);
        assert!(dag.early_exit_eligible);
        assert_eq!(dag.active_operator, OperatorNode::EarlyExitConverged);
        assert_eq!(dag.recommended_compute_tier, "fast");
        assert_eq!(dag.edge_density, 0.0);
    }

    #[test]
    fn early_exit_respects_softplus_scale_and_reference_energy() {
        let policy = MaasDagPolicy::default();
        let default_ref = SupernetContext {
            ebr_converged: true,
            ebr_energy: Some(5.9),
            ebr_reference_energy: None,
            ..SupernetContext::default()
        };
        assert!(policy.sample_dag(&default_ref, 7).early_exit_eligible);
        let tighter_ref = SupernetContext {
            ebr_reference_energy: Some(5.7),
            ..default_ref
        };
        assert!(!policy.sample_dag(&tighter_ref, 7).early_exit_eligible);
    }

    #[test]
    fn reinforce_positive_reward_increases_chosen_probability() {
        let mut policy = MaasDagPolicy::default();
        let ctx = SupernetContext {
            state_features: [0.5, -0.2, 0.3, 0.1, 0.4, 0.2, -0.1, 0.0],
            is_stagnating: true,
            ..SupernetContext::default()
        };
        let target = OperatorNode::AegraphEqSatSynthesize;
        let before = policy.action_probabilities(&ctx)[target.index()];
        for _ in 0..8 {
            policy.reinforce_update(&ctx, target, 2.0, 0.1, 0.25, 0.1);
        }
        let after = policy.action_probabilities(&ctx)[target.index()];
        assert!(
            after > before,
            "expected probability gain: {before} -> {after}"
        );
    }
}
