//! Unified parent selection strategies implementing [`ParentSelector`] over any [`ArchiveIndex`].

use crate::archive::{
    EpsilonLexicaseSelector, EpsilonMode, LexicaseCase, MctsTree, program_fitness,
};
use crate::config::BaselineMode;
use crate::error::{BrachisError, Result};
use crate::model::{
    AdaptiveSignal, CandidateId, EvalReport, IslandId, IslandScope, Program, SelectionPlan,
    VariationOpKind,
};
use crate::selection::boltzmann::BoltzmannSelectorState;
use crate::traits::{ArchiveIndex, ParentSelector};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::collections::BTreeMap;

const EOH_OPERATORS: [VariationOpKind; 5] = [
    VariationOpKind::E1Explore,
    VariationOpKind::E2Common,
    VariationOpKind::M1Modify,
    VariationOpKind::M2Parameter,
    VariationOpKind::M3Simplify,
];

/// Numerically stable sigmoid matching Shinka `stable_sigmoid`.
pub fn stable_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Power-law rank distribution `p_i proportional to (i + 1)^(-alpha)` matching Shinka.
pub fn power_law_probs(len: usize, alpha: f64) -> Vec<f64> {
    if len == 0 {
        return Vec::new();
    }
    let mut probs: Vec<f64> = (0..len).map(|i| ((i + 1) as f64).powf(-alpha)).collect();
    let sum: f64 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return vec![1.0 / len as f64; len];
    }
    for p in &mut probs {
        *p /= sum;
    }
    probs
}

/// Rank-inverse distribution `1 / (r + offset + N)` matching EoH (`0.0`) and MCTS-AHD (`1.0`).
pub fn rank_inverse_probs(len: usize, offset: f64) -> Vec<f64> {
    if len == 0 {
        return Vec::new();
    }
    let off = offset + len as f64;
    let mut probs: Vec<f64> = (0..len).map(|r| 1.0 / (r as f64 + off)).collect();
    let sum: f64 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum;
    }
    probs
}

fn median_linear(values: &mut [f64]) -> f64 {
    let (n, mid) = (values.len(), values.len() / 2);
    let (_, hi, _) = values.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi_val = *hi;
    if n % 2 == 1 {
        hi_val
    } else {
        values[..mid]
            .iter()
            .copied()
            .max_by(|a, b| a.total_cmp(b))
            .unwrap_or(hi_val)
            / 2.0
            + hi_val / 2.0
    }
}

/// Shinka MAD-normalized sigmoid × inverse-offspring weighting.
pub fn sigmoid_mad_weights(
    scores: &[f64],
    offspring_counts: &[u64],
    lambda: f64,
) -> (Vec<f64>, Vec<f64>, f64, f64, f64) {
    if scores.is_empty() {
        return (Vec::new(), Vec::new(), 0.0, 0.0, 1e-6);
    }
    let mut scratch = scores.to_vec();
    let alpha_0 = median_linear(&mut scratch);
    scratch.clear();
    scratch.extend(scores.iter().map(|&s| (s - alpha_0).abs()));
    let mad = median_linear(&mut scratch);
    let scale = mad.max(1e-6);
    let weights: Vec<f64> = scores
        .iter()
        .zip(offspring_counts)
        .map(|(&a, &n)| stable_sigmoid(lambda * ((a - alpha_0) / scale)) / (1.0 + n as f64))
        .collect();
    let sum: f64 = weights.iter().sum();
    let probs = if sum > 0.0 && sum.is_finite() {
        weights.iter().map(|&w| w / sum).collect()
    } else {
        vec![1.0 / scores.len() as f64; scores.len()]
    };
    (weights, probs, alpha_0, mad, scale)
}

/// Parent selection strategy family.
#[derive(Debug, Clone)]
pub enum ParentStrategyKind {
    ThreeWayRatio {
        exploration_ratio: f64,
        exploitation_ratio: f64,
    },
    PowerLaw {
        alpha: f64,
    },
    SigmoidMadWeighted {
        lambda: f64,
    },
    ParetoFrequency,
    AdaLocal,
    NormUctLinearDecay {
        lambda_0: f64,
        alpha: f64,
        max_depth: usize,
        max_evals: u64,
    },
    RankInverse {
        offset: f64,
    },
    PairwiseContrast,
    Lexicase {
        cases: Vec<LexicaseCase>,
        epsilon_mode: EpsilonMode,
    },
    AdaptiveBoltzmann {
        initial_temp: f64,
        sampling_weight_power: f64,
    },
}

/// Stateful selector implementing [`ParentSelector`] over any [`ArchiveIndex`].
pub struct UnifiedParentSelector {
    strategy: ParentStrategyKind,
    feature_dims: Vec<String>,
    default_op: VariationOpKind,
    num_inspirations: usize,
    elite_selection_ratio: f64,
    full_rewrite_probability: f64,
    baseline_mode: BaselineMode,
    seed_candidate_id: Option<CandidateId>,
    operator_weights: BTreeMap<VariationOpKind, f64>,
    pareto_freqs: BTreeMap<CandidateId, usize>,
    mcts: Option<MctsTree>,
    lexicase: Option<EpsilonLexicaseSelector>,
    boltzmann: BoltzmannSelectorState,
    evals_seen: u64,
    eoh_cursor: usize,
    reevo_cursor: usize,
    seed: u64,
    rng: ChaCha8Rng,
    scores_buf: Vec<f64>,
    scratch_buf: Vec<f64>,
    weights_buf: Vec<f64>,
    picked_buf: Vec<usize>,
}

impl UnifiedParentSelector {
    /// Creates a new selector configured for `strategy` and deterministic `seed`.
    #[must_use]
    pub fn new(
        strategy: ParentStrategyKind,
        feature_dims: Vec<String>,
        default_op: VariationOpKind,
        num_inspirations: usize,
        seed: u64,
    ) -> Self {
        let mcts = match &strategy {
            ParentStrategyKind::NormUctLinearDecay {
                lambda_0,
                alpha,
                max_depth,
                ..
            } => Some(MctsTree::new(*alpha, *lambda_0, *max_depth)),
            _ => None,
        };
        let lexicase = match &strategy {
            ParentStrategyKind::Lexicase {
                cases,
                epsilon_mode,
            } => Some(EpsilonLexicaseSelector::new(
                cases.clone(),
                *epsilon_mode,
                seed,
            )),
            _ => None,
        };
        let boltzmann = match &strategy {
            ParentStrategyKind::AdaptiveBoltzmann {
                initial_temp,
                sampling_weight_power,
            } => BoltzmannSelectorState::new(*initial_temp, *sampling_weight_power),
            _ => BoltzmannSelectorState::default(),
        };
        Self {
            strategy,
            feature_dims,
            default_op,
            num_inspirations,
            elite_selection_ratio: 0.25,
            full_rewrite_probability: 0.0,
            baseline_mode: BaselineMode::CleanWithChampionHistory,
            seed_candidate_id: None,
            operator_weights: BTreeMap::new(),
            pareto_freqs: BTreeMap::new(),
            mcts,
            lexicase,
            boltzmann,
            evals_seen: 0,
            eoh_cursor: 0,
            reevo_cursor: 0,
            seed,
            rng: ChaCha8Rng::seed_from_u64(seed),
            scores_buf: Vec::new(),
            scratch_buf: Vec::new(),
            weights_buf: Vec::new(),
            picked_buf: Vec::new(),
        }
    }

    /// Configures the top-fraction pool size used by [`ParentStrategyKind::ThreeWayRatio`] exploitation.
    #[must_use]
    pub fn with_elite_selection_ratio(mut self, ratio: f64) -> Self {
        self.elite_selection_ratio = ratio;
        self
    }

    /// Configures the probability of sampling `FullRewrite` instead of `Diff`.
    #[must_use]
    pub fn with_full_rewrite_probability(mut self, prob: f64) -> Self {
        self.full_rewrite_probability = if prob.is_finite() {
            prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Configures the starting-state policy for empty-island heterogeneous genesis.
    #[must_use]
    pub fn with_baseline_mode(mut self, mode: BaselineMode) -> Self {
        self.baseline_mode = mode;
        self
    }

    /// Returns the active parent selection strategy.
    #[must_use]
    pub fn strategy(&self) -> &ParentStrategyKind {
        &self.strategy
    }

    /// Returns the configured number of inspiration programs sampled per task.
    #[must_use]
    pub const fn num_inspirations(&self) -> usize {
        self.num_inspirations
    }

    /// Returns the recorded seed candidate ID used for clean-baseline genesis.
    #[must_use]
    pub const fn seed_candidate_id(&self) -> Option<CandidateId> {
        self.seed_candidate_id
    }

    /// Returns the active operator sampling weights.
    #[must_use]
    pub fn operator_weights(&self) -> &BTreeMap<VariationOpKind, f64> {
        &self.operator_weights
    }

    /// Returns the MCTS-AHD search tree when active.
    #[must_use]
    pub fn mcts(&self) -> Option<&MctsTree> {
        self.mcts.as_ref()
    }

    /// Mutably borrows the MCTS-AHD search tree when active.
    pub fn mcts_mut(&mut self) -> Option<&mut MctsTree> {
        self.mcts.as_mut()
    }

    /// Replaces the MCTS-AHD search tree (used when restoring persisted runs).
    pub fn set_mcts(&mut self, tree: MctsTree) {
        self.mcts = Some(tree);
    }

    /// Returns the epsilon-lexicase selector when active.
    #[must_use]
    pub fn lexicase(&self) -> Option<&EpsilonLexicaseSelector> {
        self.lexicase.as_ref()
    }

    /// Exports persisted epsilon-lexicase RNG state when the lexicase strategy is active.
    pub fn export_lexicase_state(&self) -> Result<Option<serde_json::Value>> {
        self.lexicase
            .as_ref()
            .map(EpsilonLexicaseSelector::export_json)
            .transpose()
    }

    /// Restores persisted epsilon-lexicase RNG state into the active lexicase selector.
    pub fn import_lexicase_state(&mut self, val: &serde_json::Value) -> Result<bool> {
        let Some(sel) = self.lexicase.as_mut() else {
            return Ok(false);
        };
        sel.import_json(val)?;
        Ok(true)
    }

    /// Returns the adaptive Boltzmann state (lineage momentum + temperature).
    #[must_use]
    pub fn boltzmann_state(&self) -> &BoltzmannSelectorState {
        &self.boltzmann
    }

    /// Mutably borrows the adaptive Boltzmann state.
    pub fn boltzmann_state_mut(&mut self) -> &mut BoltzmannSelectorState {
        &mut self.boltzmann
    }

    /// Exports persisted adaptive Boltzmann state as JSON.
    pub fn export_boltzmann_state(&self) -> Result<serde_json::Value> {
        Ok(serde_json::to_value(&self.boltzmann)?)
    }

    /// Restores persisted adaptive Boltzmann state from JSON.
    pub fn import_boltzmann_state(&mut self, val: &serde_json::Value) -> Result<()> {
        self.boltzmann = serde_json::from_value(val.clone())?;
        Ok(())
    }

    /// Returns total evaluations observed by this selector.
    #[must_use]
    pub const fn evals_seen(&self) -> u64 {
        self.evals_seen
    }

    /// Restores the observed evaluation count (used when reopening persisted runs).
    pub fn set_evals_seen(&mut self, evals_seen: u64) {
        self.evals_seen = evals_seen;
    }

    /// Records the run's original seed candidate ID for `CleanWithChampionHistory` genesis.
    pub fn set_seed_candidate_id(&mut self, seed_id: CandidateId) {
        if self.seed_candidate_id.is_none() {
            self.seed_candidate_id = Some(seed_id);
        }
    }

    /// Applies live operator weights (from `StrategyPolicy` or Rhai policy) BEFORE selection.
    pub fn set_operator_weights(&mut self, weights: BTreeMap<VariationOpKind, f64>) {
        self.operator_weights = weights
            .into_iter()
            .filter(|(_, w)| w.is_finite() && *w > 0.0)
            .collect();
    }

    /// Hot-swaps the active [`ParentStrategyKind`] when a new `StrategyPolicy` is promoted.
    pub fn set_strategy(&mut self, strategy: ParentStrategyKind) {
        if let ParentStrategyKind::NormUctLinearDecay {
            lambda_0,
            alpha,
            max_depth,
            ..
        } = &strategy
            && self.mcts.is_none()
        {
            self.mcts = Some(MctsTree::new(*alpha, *lambda_0, *max_depth));
        }
        if let ParentStrategyKind::Lexicase {
            cases,
            epsilon_mode,
        } = &strategy
        {
            self.lexicase = Some(EpsilonLexicaseSelector::new(
                cases.clone(),
                *epsilon_mode,
                self.seed,
            ));
        }
        if let ParentStrategyKind::AdaptiveBoltzmann {
            initial_temp,
            sampling_weight_power,
        } = &strategy
        {
            self.boltzmann.initial_temperature = initial_temp.clamp(0.15, 4.0);
            self.boltzmann.sampling_weight_power = sampling_weight_power.clamp(0.0, 3.0);
        }
        self.strategy = strategy;
    }

    fn sample_variation_op(
        &mut self,
        base_op: VariationOpKind,
        heterogeneous_genesis: bool,
    ) -> VariationOpKind {
        if heterogeneous_genesis {
            return match base_op {
                VariationOpKind::Diff | VariationOpKind::M2Parameter | VariationOpKind::Manual => {
                    VariationOpKind::E1Explore
                }
                other => other,
            };
        }
        if !self.operator_weights.is_empty() {
            let ops: Vec<VariationOpKind> = self.operator_weights.keys().copied().collect();
            let weights: Vec<f64> = self.operator_weights.values().copied().collect();
            let idx = Self::weighted_pick(&mut self.rng, &weights);
            return ops[idx];
        }
        match &self.strategy {
            ParentStrategyKind::RankInverse { .. } => {
                let op = EOH_OPERATORS[self.eoh_cursor % EOH_OPERATORS.len()];
                self.eoh_cursor = self.eoh_cursor.wrapping_add(1);
                op
            }
            ParentStrategyKind::PairwiseContrast => {
                let op = match self.reevo_cursor % 3 {
                    0 => VariationOpKind::ReEvoShort,
                    1 => VariationOpKind::Crossover,
                    _ => VariationOpKind::ReEvoLong,
                };
                self.reevo_cursor = self.reevo_cursor.wrapping_add(1);
                op
            }
            _ => {
                if base_op == VariationOpKind::Diff
                    && self.full_rewrite_probability > 0.0
                    && self.rng.random::<f64>() < self.full_rewrite_probability
                {
                    VariationOpKind::FullRewrite
                } else {
                    base_op
                }
            }
        }
    }

    /// Updates cached GEPA Pareto-frequency counts $f[\Phi]$.
    pub fn set_pareto_frequencies(&mut self, freqs: BTreeMap<CandidateId, usize>) {
        self.pareto_freqs = freqs;
    }

    /// Updates the stored thought/description for an MCTS node matching `candidate_id`.
    pub fn update_mcts_thought(&mut self, candidate_id: CandidateId, thought: &str) -> bool {
        self.mcts
            .as_mut()
            .is_some_and(|tree| tree.update_thought(candidate_id, thought))
    }

    #[inline]
    fn weighted_pick(rng: &mut ChaCha8Rng, weights: &[f64]) -> usize {
        if weights.is_empty() {
            return 0;
        }
        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 || !sum.is_finite() {
            return rng.random_range(0..weights.len());
        }
        let mut target = rng.random::<f64>() * sum;
        for (i, &w) in weights.iter().enumerate() {
            target -= w;
            if target <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }

    fn pick_inspirations(&mut self, pool: &[&Program], exclude: CandidateId) -> Vec<CandidateId> {
        let (n, target) = (pool.len(), self.num_inspirations);
        if target == 0 || n <= 1 {
            return Vec::new();
        }
        if n <= target + 1 {
            return pool
                .iter()
                .map(|p| p.id)
                .filter(|&id| id != exclude)
                .take(target)
                .collect();
        }
        let mut out = Vec::with_capacity(target);
        self.picked_buf.clear();
        if target * 4 < n {
            for _ in 0..(target * 16) {
                if out.len() >= target {
                    break;
                }
                let idx = self.rng.random_range(0..n);
                let id = pool[idx].id;
                if id != exclude && !self.picked_buf.contains(&idx) {
                    self.picked_buf.push(idx);
                    out.push(id);
                }
            }
        } else {
            self.picked_buf
                .extend((0..n).filter(|&i| pool[i].id != exclude));
            while out.len() < target && !self.picked_buf.is_empty() {
                let slot = self.rng.random_range(0..self.picked_buf.len());
                out.push(pool[self.picked_buf.swap_remove(slot)].id);
            }
        }
        out
    }

    fn select_sigmoid_mad(&mut self, pool: &[&Program], lambda: f64) -> usize {
        self.scores_buf.clear();
        self.scratch_buf.clear();
        for p in pool {
            let s = program_fitness(p, &self.feature_dims);
            let sf = if s.is_finite() { s } else { 0.0 };
            self.scores_buf.push(sf);
            self.scratch_buf.push(sf);
        }
        let alpha_0 = median_linear(&mut self.scratch_buf);
        self.scratch_buf.clear();
        self.scratch_buf
            .extend(self.scores_buf.iter().map(|&s| (s - alpha_0).abs()));
        let scale = median_linear(&mut self.scratch_buf).max(1e-6);
        self.weights_buf.clear();
        self.weights_buf
            .extend(self.scores_buf.iter().zip(pool).map(|(&a, p)| {
                stable_sigmoid(lambda * ((a - alpha_0) / scale)) / (1.0 + p.offspring_count as f64)
            }));
        Self::weighted_pick(&mut self.rng, &self.weights_buf)
    }
}

impl ParentSelector for UnifiedParentSelector {
    fn select(
        &mut self,
        archive: &dyn ArchiveIndex,
        island_id: IslandId,
        signal: &AdaptiveSignal,
    ) -> Result<SelectionPlan> {
        let mut island_progs = archive.top_k(&IslandScope::Single(island_id), 1024);
        let mut heterogeneous_genesis = false;
        if island_progs.is_empty() {
            island_progs = archive.top_k(&IslandScope::Global, 1024);
            if !island_progs.is_empty() && island_id.index() > 0 {
                heterogeneous_genesis = true;
            }
        }
        if island_progs.is_empty() {
            return Ok(SelectionPlan {
                island_id,
                parent_id: None,
                inspirations: Vec::new(),
                secondary_parents: Vec::new(),
                variation_op: VariationOpKind::Seed,
                prompt_context: BTreeMap::new(),
                tpe_trial: None,
                strategy_id: None,
                mcts_node_id: None,
                branch_index: None,
                heterogeneous_genesis: false,
                operator_weights: self.operator_weights.clone(),
            });
        }
        let (mut prompt_context, mut secondary_parents, mut chosen_op, mut mcts_node_id, len) = (
            BTreeMap::new(),
            Vec::new(),
            self.default_op,
            None,
            island_progs.len(),
        );
        if heterogeneous_genesis {
            prompt_context.insert("heterogeneous_genesis".into(), Value::Bool(true));
        }
        let parent_id = if heterogeneous_genesis
            && self.baseline_mode == BaselineMode::CleanWithChampionHistory
            && let Some(seed_id) = self.seed_candidate_id
            && archive.get(seed_id).is_some()
        {
            prompt_context.insert(
                "baseline_mode".into(),
                Value::String("clean_with_champion_history".into()),
            );
            seed_id
        } else {
            match &self.strategy {
                ParentStrategyKind::ThreeWayRatio {
                    exploration_ratio,
                    exploitation_ratio,
                } => {
                    let u: f64 = self.rng.random();
                    if u < *exploration_ratio {
                        prompt_context.insert("mode".into(), Value::String("exploration".into()));
                        island_progs[self.rng.random_range(0..len)].id
                    } else if u < exploration_ratio + exploitation_ratio {
                        prompt_context.insert("mode".into(), Value::String("exploitation".into()));
                        let ratio = if self.elite_selection_ratio.is_finite() {
                            self.elite_selection_ratio.clamp(0.0, 1.0)
                        } else {
                            0.1
                        };
                        let top_n = (((len as f64) * ratio).ceil() as usize).clamp(1, len);
                        island_progs[self.rng.random_range(0..top_n)].id
                    } else {
                        prompt_context.insert("mode".into(), Value::String("random".into()));
                        let global = archive.top_k(&IslandScope::Global, 1024);
                        if global.is_empty() {
                            island_progs[0].id
                        } else {
                            global[self.rng.random_range(0..global.len())].id
                        }
                    }
                }
                ParentStrategyKind::PowerLaw { alpha } => {
                    let a = *alpha;
                    self.weights_buf.clear();
                    self.weights_buf
                        .extend((0..len).map(|i| ((i + 1) as f64).powf(-a)));
                    island_progs[Self::weighted_pick(&mut self.rng, &self.weights_buf)].id
                }
                ParentStrategyKind::SigmoidMadWeighted { lambda } => {
                    let l = *lambda;
                    island_progs[self.select_sigmoid_mad(&island_progs, l)].id
                }
                ParentStrategyKind::ParetoFrequency => {
                    if self.pareto_freqs.is_empty() {
                        island_progs[self.rng.random_range(0..len)].id
                    } else {
                        self.weights_buf.clear();
                        self.weights_buf.extend(
                            island_progs
                                .iter()
                                .map(|p| self.pareto_freqs.get(&p.id).copied().unwrap_or(0) as f64),
                        );
                        island_progs[Self::weighted_pick(&mut self.rng, &self.weights_buf)].id
                    }
                }
                ParentStrategyKind::AdaLocal => {
                    let (intensity, u) = (
                        signal.exploration_temperature.clamp(0.0, 1.0),
                        self.rng.random::<f64>(),
                    );
                    if u < intensity {
                        prompt_context.insert("mode".into(), Value::String("exploration".into()));
                        island_progs[self.rng.random_range(0..len)].id
                    } else if u < intensity + (1.0 - intensity) * 0.7 {
                        prompt_context.insert("mode".into(), Value::String("exploitation".into()));
                        island_progs[self.rng.random_range(0..(len / 4).max(1))].id
                    } else {
                        prompt_context.insert("mode".into(), Value::String("balanced".into()));
                        self.weights_buf.clear();
                        self.weights_buf.extend(
                            island_progs
                                .iter()
                                .map(|p| program_fitness(p, &self.feature_dims).max(0.001)),
                        );
                        island_progs[Self::weighted_pick(&mut self.rng, &self.weights_buf)].id
                    }
                }
                ParentStrategyKind::NormUctLinearDecay { max_evals, .. } => {
                    chosen_op = VariationOpKind::MctsExpand;
                    let tree = self
                        .mcts
                        .as_mut()
                        .ok_or_else(|| BrachisError::InvalidState("MCTS tree missing".into()))?;
                    if tree.node_count() == 0 {
                        for p in island_progs.iter().take(4) {
                            let s = program_fitness(p, &self.feature_dims);
                            let nid =
                                tree.add_child(0, p.id, "", if s.is_finite() { s } else { 0.0 });
                            tree.backpropagate(nid);
                        }
                    }
                    let remain =
                        (1.0 - self.evals_seen as f64 / (*max_evals).max(1) as f64).clamp(0.0, 1.0);
                    let node_id = tree.select_node(remain);
                    tree.add_virtual_visit(node_id);
                    mcts_node_id = Some(node_id);
                    prompt_context.insert("mcts_node_id".into(), serde_json::json!(node_id));
                    prompt_context.insert("eval_remain".into(), serde_json::json!(remain));
                    let path = tree.path_to_root(node_id);
                    if let Some(&head) = path.first() {
                        secondary_parents.extend(path.into_iter().skip(1));
                        head
                    } else {
                        island_progs[0].id
                    }
                }
                ParentStrategyKind::RankInverse { offset } => {
                    let off = *offset + len as f64;
                    self.weights_buf.clear();
                    self.weights_buf
                        .extend((0..len).map(|r| 1.0 / (r as f64 + off)));
                    island_progs[Self::weighted_pick(&mut self.rng, &self.weights_buf)].id
                }
                ParentStrategyKind::PairwiseContrast => {
                    chosen_op = VariationOpKind::ReEvoShort;
                    let off = len as f64;
                    self.weights_buf.clear();
                    self.weights_buf
                        .extend((0..len).map(|r| 1.0 / (r as f64 + off)));
                    let idx1 = Self::weighted_pick(&mut self.rng, &self.weights_buf);
                    if len >= 2 {
                        let mut idx2 = Self::weighted_pick(&mut self.rng, &self.weights_buf);
                        if idx2 == idx1 {
                            idx2 = (idx1 + 1) % len;
                        }
                        let (better, worse) = if idx1 < idx2 {
                            (island_progs[idx1].id, island_progs[idx2].id)
                        } else {
                            (island_progs[idx2].id, island_progs[idx1].id)
                        };
                        secondary_parents.push(worse);
                        prompt_context.insert("contrast_better".into(), serde_json::json!(better));
                        prompt_context.insert("contrast_worse".into(), serde_json::json!(worse));
                        better
                    } else {
                        island_progs[idx1].id
                    }
                }
                ParentStrategyKind::Lexicase { .. } => {
                    if len == 1 {
                        island_progs[0].id
                    } else {
                        let mut map = BTreeMap::new();
                        for p in &island_progs {
                            let mut m = p.metrics.clone();
                            if let Some(rep) = &p.eval_report
                                && !rep.measurements.per_task_scores.is_empty()
                            {
                                for (k, &v) in &rep.measurements.per_task_scores {
                                    m.entry(k.clone()).or_insert(v);
                                }
                            }
                            map.insert(p.id, m);
                        }
                        self.lexicase
                            .as_mut()
                            .and_then(|sel| sel.select(&map))
                            .unwrap_or(island_progs[0].id)
                    }
                }
                ParentStrategyKind::AdaptiveBoltzmann { .. } => {
                    let scores: Vec<f64> = island_progs
                        .iter()
                        .map(|p| program_fitness(p, &self.feature_dims))
                        .collect();
                    let ids: Vec<CandidateId> = island_progs.iter().map(|p| p.id).collect();
                    let offspring: Vec<u64> =
                        island_progs.iter().map(|p| p.offspring_count).collect();
                    let idx = self.boltzmann.select_index(
                        &scores,
                        &ids,
                        &offspring,
                        signal.diversity,
                        signal.stagnation_steps,
                        &mut self.rng,
                    );
                    let eff_temp = self
                        .boltzmann
                        .effective_temperature(signal.diversity, signal.stagnation_steps);
                    prompt_context.insert(
                        "boltzmann_temperature".into(),
                        serde_json::json!((eff_temp * 1000.0).round() / 1000.0),
                    );
                    island_progs[idx].id
                }
            }
        };
        if !self.operator_weights.is_empty()
            || !matches!(self.strategy, ParentStrategyKind::NormUctLinearDecay { .. })
        {
            chosen_op = self.sample_variation_op(chosen_op, heterogeneous_genesis);
        }
        let inspirations = if island_progs.len() <= 1 && self.num_inspirations > 0 {
            let global_progs = archive.top_k(&IslandScope::Global, 1024);
            self.pick_inspirations(&global_progs, parent_id)
        } else {
            self.pick_inspirations(&island_progs, parent_id)
        };
        Ok(SelectionPlan {
            island_id,
            parent_id: Some(parent_id),
            inspirations,
            secondary_parents,
            variation_op: chosen_op,
            prompt_context,
            tpe_trial: None,
            strategy_id: None,
            mcts_node_id,
            branch_index: None,
            heterogeneous_genesis,
            operator_weights: self.operator_weights.clone(),
        })
    }

    fn observe(&mut self, plan: &SelectionPlan, report: &EvalReport) {
        self.evals_seen += 1;
        let resolved_node = plan.mcts_node_id.or_else(|| {
            plan.prompt_context
                .get("mcts_node_id")
                .and_then(|v| {
                    v.as_u64()
                        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                })
                .map(|v| v as usize)
        });
        if let Some(tree) = &mut self.mcts {
            let thought = plan
                .prompt_context
                .get("thought")
                .and_then(Value::as_str)
                .unwrap_or("");
            if let Some(node_id) = resolved_node
                && node_id < tree.nodes().len()
            {
                tree.release_virtual_visit(node_id);
                if report.status == crate::model::EvalStatus::Passed
                    && let Some(score) = report.primary_score
                    && score.is_finite()
                {
                    let child = tree.add_child(node_id, report.candidate_id, thought, score);
                    tree.backpropagate(child);
                }
            } else if report.status == crate::model::EvalStatus::Passed
                && let Some(score) = report.primary_score
                && score.is_finite()
                && tree.node_id_for_candidate(report.candidate_id).is_none()
            {
                let parent_node_id = plan
                    .parent_id
                    .and_then(|pid| tree.node_id_for_candidate(pid))
                    .unwrap_or(0);
                let child = tree.add_child(parent_node_id, report.candidate_id, thought, score);
                tree.backpropagate(child);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_law_and_rank_inverse_match_golden_vectors() {
        let pl = power_law_probs(5, 1.0);
        assert!((pl[0] - 0.43795620437956206).abs() < 1e-12);
        assert!((pl[4] - 0.08759124087591241).abs() < 1e-12);
        let eoh = rank_inverse_probs(4, 0.0);
        assert!((eoh[0] - 0.329153605015674).abs() < 1e-12);
        let mcts = rank_inverse_probs(4, 1.0);
        assert!((mcts[0] - 0.3151969981238274).abs() < 1e-12);
        let (w, p, med, mad, scale) =
            sigmoid_mad_weights(&[1.0, 2.0, 3.0, 10.0], &[0, 3, 1, 0], 1.0);
        assert!((med - 2.5).abs() < 1e-12);
        assert!((mad - 1.0).abs() < 1e-12);
        assert!((scale - 1.0).abs() < 1e-12);
        assert!((w[0] - 0.18242552380635632).abs() < 1e-12);
        assert!((p[3] - 0.6295779792124011).abs() < 1e-12);
    }
}
