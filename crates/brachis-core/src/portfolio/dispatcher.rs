//! Exact depth-bounded (`<= 3`) cost-sensitive decision-tree dispatcher synthesis with
//! branch-and-bound DP, deterministic stratified cross-validation, and zero-dependency Python/Rust
//! code generation.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};
use crate::portfolio::hydra::PortfolioMember;

/// Hard maximum tree depth for exact cost-sensitive dispatchers.
const MAX_DISPATCHER_DEPTH: usize = 3;

/// Anti-overfitting margin requiring CV cost strictly below `0.99 * single_best`.
const ANTI_OVERFIT_CV_FACTOR: f64 = 0.99;

/// Strict floating-point margin avoiding unstable tie flips.
const EPS: f64 = 1e-12;

/// Target programming language for emitted zero-dependency dispatcher code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DispatchTargetLang {
    /// Zero-dependency Python 3 module defining `dispatch_specialist(features)` and wrapper.
    Python,
    /// Zero-dependency Rust module defining `dispatch_specialist(features)` and wrapper.
    Rust,
}

/// Recursive decision-tree representation learned by [`DispatcherSynthesizer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DispatchTreeNode {
    /// Terminal leaf routing matching instances to a specialist slug.
    Leaf {
        /// Portfolio member candidate ID chosen at this leaf.
        member_id: String,
        /// Sanitized specialist slug emitted into generated code.
        specialist_slug: String,
        /// Number of training instances assigned to this leaf.
        support: usize,
    },
    /// Internal axis-aligned split node (`features[feature] <= threshold` takes `left`).
    Split {
        /// Feature key tested at this node.
        feature: String,
        /// Strictly interior midpoint threshold separating sorted training values.
        threshold: f64,
        /// Subtree taken when `feature <= threshold`.
        left: Box<DispatchTreeNode>,
        /// Subtree taken when `feature > threshold`.
        right: Box<DispatchTreeNode>,
    },
}

impl DispatchTreeNode {
    /// Routes a feature map down the synthesized tree and returns the chosen specialist slug.
    #[must_use]
    pub fn route(&self, features: &BTreeMap<String, f64>) -> &str {
        match self {
            Self::Leaf {
                specialist_slug, ..
            } => specialist_slug.as_str(),
            Self::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                let value = features.get(feature).copied().unwrap_or(0.0);
                if value <= *threshold {
                    left.route(features)
                } else {
                    right.route(features)
                }
            }
        }
    }

    /// Routes a feature map and returns the chosen member `candidate_id`.
    #[must_use]
    pub fn route_member_id(&self, features: &BTreeMap<String, f64>) -> &str {
        match self {
            Self::Leaf { member_id, .. } => member_id.as_str(),
            Self::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                let value = features.get(feature).copied().unwrap_or(0.0);
                if value <= *threshold {
                    left.route_member_id(features)
                } else {
                    right.route_member_id(features)
                }
            }
        }
    }

    /// Counts total leaves in the tree.
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        match self {
            Self::Leaf { .. } => 1,
            Self::Split { left, right, .. } => left.leaf_count() + right.leaf_count(),
        }
    }

    /// Returns the sorted set of feature names used anywhere in the tree.
    #[must_use]
    pub fn used_features(&self) -> BTreeSet<String> {
        let mut used = BTreeSet::new();
        self.collect_used_features(&mut used);
        used
    }

    fn collect_used_features(&self, out: &mut BTreeSet<String>) {
        if let Self::Split {
            feature,
            left,
            right,
            ..
        } = self
        {
            out.insert(feature.clone());
            left.collect_used_features(out);
            right.collect_used_features(out);
        }
    }

    /// Collects the distinct specialist slugs reachable at leaves of this dispatch tree.
    #[must_use]
    pub fn reachable_slugs(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.collect_reachable_slugs(&mut out);
        out
    }

    fn collect_reachable_slugs(&self, out: &mut BTreeSet<String>) {
        match self {
            Self::Leaf {
                specialist_slug, ..
            } => {
                out.insert(specialist_slug.clone());
            }
            Self::Split { left, right, .. } => {
                left.collect_reachable_slugs(out);
                right.collect_reachable_slugs(out);
            }
        }
    }
}

/// Configuration for [`DispatcherSynthesizer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DispatcherConfig {
    /// Maximum split depth (clamped to `0..=3`).
    pub max_depth: usize,
    /// Per-leaf complexity penalty `lambda_leaf` in millisecond-equivalent units.
    pub lambda_leaf: f64,
    /// Per-extra-specialist Python AST compile-tax penalty (ms) deducted during routing verification.
    #[serde(default = "default_compile_tax_per_extra_member_ms")]
    pub compile_tax_per_extra_member_ms: f64,
    /// Optional per-instance extraction cost `feature_cost_ms[j]` charged globally once per used feature.
    pub feature_cost_ms: BTreeMap<String, f64>,
    /// Optional minimum leaf support override (always clamped to `>= 2` to ban single-point splits).
    pub min_leaf_support_override: Option<usize>,
}

const fn default_compile_tax_per_extra_member_ms() -> f64 {
    0.0
}

impl Default for DispatcherConfig {
    fn default() -> Self {
        Self {
            max_depth: MAX_DISPATCHER_DEPTH,
            lambda_leaf: 1.0,
            compile_tax_per_extra_member_ms: 0.0,
            feature_cost_ms: BTreeMap::new(),
            min_leaf_support_override: None,
        }
    }
}

/// Synthesized cost-sensitive dispatcher with training, VBS, and cross-validation metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesizedDispatcher {
    /// Learned optimal decision tree (`depth <= 3`).
    pub tree: DispatchTreeNode,
    /// Distinct feature keys used by `tree`.
    pub used_features: Vec<String>,
    /// Total training objective `sum c(T(f(x)), x) + sum_used |I|*feat_cost + lambda_leaf*|leaves|`.
    pub training_objective_ms: f64,
    /// Total training runtime cost excluding regularization terms.
    pub training_dispatched_cost_ms: f64,
    /// Total Virtual Best Solver cost across the training universe.
    pub vbs_cost_ms: f64,
    /// Total cost of the single best portfolio member across all instances.
    pub best_single_solver_cost_ms: f64,
    /// Number of deterministic CV folds executed (`5`, `n` for LOO, or `0` when `n < 6`).
    pub cv_folds: usize,
    /// Out-of-fold total dispatched cost (including per-fold used feature extraction costs).
    pub cv_dispatched_cost_ms: f64,
    /// True iff CV ran and `cv_dispatched_cost_ms < best_single_solver_cost_ms * 0.99`.
    pub passes_anti_overfit_cv: bool,
    /// Target language requested for `emitted_code`.
    pub target_lang: DispatchTargetLang,
    /// Zero-dependency source code containing `dispatch_specialist(features)` and `run_dispatched`.
    pub emitted_code: String,
    /// `true` when the slowest 20% of instances account for >55% of total runtime (suggests a micro-specialist).
    #[serde(default)]
    pub needs_tail_micro_specialist: bool,
    /// Self-contained single-file Python/Rust dispatcher embedding available member sources when supplied.
    #[serde(default)]
    pub inlined_single_file_source: Option<String>,
}

/// Exact recursive branch-and-bound DP synthesizer for depth `<= 3` specialist dispatchers.
#[derive(Debug, Clone, PartialEq)]
pub struct DispatcherSynthesizer {
    config: DispatcherConfig,
}

impl Default for DispatcherSynthesizer {
    fn default() -> Self {
        Self::new(DispatcherConfig::default())
    }
}

impl DispatcherSynthesizer {
    /// Creates a synthesizer from the provided [`DispatcherConfig`].
    #[must_use]
    pub fn new(config: DispatcherConfig) -> Self {
        let clamped = DispatcherConfig {
            max_depth: config.max_depth.min(MAX_DISPATCHER_DEPTH),
            lambda_leaf: if config.lambda_leaf.is_finite() {
                config.lambda_leaf.max(0.0)
            } else {
                0.0
            },
            compile_tax_per_extra_member_ms: if config.compile_tax_per_extra_member_ms.is_finite() {
                config.compile_tax_per_extra_member_ms.max(0.0)
            } else {
                0.0
            },
            feature_cost_ms: config
                .feature_cost_ms
                .into_iter()
                .map(|(k, v)| (k, if v.is_finite() && v > 0.0 { v } else { 0.0 }))
                .collect(),
            min_leaf_support_override: config.min_leaf_support_override.map(|v| v.max(2)),
        };
        Self { config: clamped }
    }

    /// Returns the effective synthesizer configuration.
    #[must_use]
    pub fn config(&self) -> &DispatcherConfig {
        &self.config
    }

    /// Computes minimum leaf support (`max(3, ceil(n / 20))`, always `>= 2`).
    #[must_use]
    pub fn min_leaf_support(&self, n_instances: usize) -> usize {
        self.config
            .min_leaf_support_override
            .unwrap_or_else(|| 3usize.max(n_instances.saturating_add(19) / 20))
            .max(2)
    }

    /// Synthesizes an exact depth `<= 3` cost-sensitive dispatcher, validates it via deterministic
    /// stratified CV, and emits zero-dependency code in `target_lang`.
    pub fn synthesize(
        &self,
        members: &[PortfolioMember],
        instance_features: &BTreeMap<String, BTreeMap<String, f64>>,
        target_lang: DispatchTargetLang,
    ) -> Result<SynthesizedDispatcher> {
        if members.is_empty() {
            return Err(BrachisError::Validation(
                "dispatcher synthesis requires at least one portfolio member".to_owned(),
            ));
        }

        let dataset = Dataset::build(members, instance_features, &self.config.feature_cost_ms)?;
        let full_indices: Vec<usize> = (0..dataset.n_instances).collect();
        let vbs_cost_ms = dataset.vbs_sum(&full_indices);
        let best_single_solver_cost_ms = dataset.best_single_solver_cost(&full_indices);

        // Single-specialist portfolio: return a clean 1-leaf dispatcher without claiming CV pass.
        let needs_tail_micro_specialist = compute_needs_tail_micro_specialist(&dataset);
        if members.len() == 1 {
            let tree = dataset.make_leaf(0, dataset.n_instances);
            let training_objective_ms = best_single_solver_cost_ms + self.config.lambda_leaf;
            let emitted_code = emit_code(&tree, &dataset.member_slugs, target_lang);
            return Ok(SynthesizedDispatcher {
                tree,
                used_features: Vec::new(),
                training_objective_ms,
                training_dispatched_cost_ms: best_single_solver_cost_ms.max(0.0),
                vbs_cost_ms,
                best_single_solver_cost_ms,
                cv_folds: 0,
                cv_dispatched_cost_ms: best_single_solver_cost_ms.max(0.0),
                passes_anti_overfit_cv: false,
                target_lang,
                emitted_code,
                needs_tail_micro_specialist,
                inlined_single_file_source: None,
            });
        }

        let min_support = self.min_leaf_support(dataset.n_instances);

        let (tree, training_objective_ms) =
            solve_exact_tree(&dataset, &full_indices, &self.config, min_support);

        let used_features: Vec<String> = tree.used_features().into_iter().collect();
        let feature_overhead = dataset.feature_overhead(&used_features, dataset.n_instances);
        let training_dispatched_cost_ms = (training_objective_ms
            - self.config.lambda_leaf * (tree.leaf_count() as f64)
            - feature_overhead)
            .max(0.0);

        let (cv_folds, raw_cv_dispatched_cost_ms) = self.evaluate_cv(&dataset);
        let reachable_slugs: Vec<String> = tree.reachable_slugs().into_iter().collect();
        let extra_specialists = reachable_slugs.len().saturating_sub(1);
        let compile_tax_penalty =
            extra_specialists as f64 * self.config.compile_tax_per_extra_member_ms.max(0.0);
        let cv_dispatched_cost_ms = raw_cv_dispatched_cost_ms + compile_tax_penalty;
        let passes_anti_overfit_cv = cv_folds > 0
            && cv_dispatched_cost_ms < best_single_solver_cost_ms * ANTI_OVERFIT_CV_FACTOR;

        let emitted_code = emit_code(&tree, &reachable_slugs, target_lang);

        Ok(SynthesizedDispatcher {
            tree,
            used_features,
            training_objective_ms,
            training_dispatched_cost_ms,
            vbs_cost_ms,
            best_single_solver_cost_ms,
            cv_folds,
            cv_dispatched_cost_ms: cv_dispatched_cost_ms.max(0.0),
            passes_anti_overfit_cv,
            target_lang,
            emitted_code,
            needs_tail_micro_specialist,
            inlined_single_file_source: None,
        })
    }

    fn evaluate_cv(&self, dataset: &Dataset) -> (usize, f64) {
        let n = dataset.n_instances;
        let num_folds = if n >= 10 {
            5
        } else if n >= 3 {
            // Exact Leave-One-Out CV on small dev suites (e.g. 4 files) instead of returning 0 folds.
            n
        } else {
            return (
                0,
                dataset.best_single_solver_cost(&(0..n).collect::<Vec<_>>()),
            );
        };

        let folds = build_deterministic_stratified_folds(dataset, num_folds);
        let mut total_cv_cost = 0.0;
        for val_fold in &folds {
            let val_set: BTreeSet<usize> = val_fold.iter().copied().collect();
            let train_indices: Vec<usize> = (0..n).filter(|i| !val_set.contains(i)).collect();
            let min_support = self.min_leaf_support(train_indices.len());
            let (fold_tree, _) =
                solve_exact_tree(dataset, &train_indices, &self.config, min_support);
            let used: Vec<String> = fold_tree.used_features().into_iter().collect();
            total_cv_cost += dataset.feature_overhead(&used, val_fold.len());
            for &idx in val_fold {
                let chosen = fold_tree.route_member_id(&dataset.feature_maps[idx]);
                let member_idx = dataset
                    .member_ids
                    .iter()
                    .position(|id| id == chosen)
                    .unwrap_or(0);
                total_cv_cost += dataset.cost(member_idx, idx);
            }
        }
        (num_folds, total_cv_cost)
    }
}

struct Dataset {
    instance_ids: Vec<String>,
    feature_maps: Vec<BTreeMap<String, f64>>,
    feature_names: Vec<String>,
    feature_costs: Vec<f64>,
    feature_values: Vec<Vec<f64>>,
    member_ids: Vec<String>,
    member_slugs: Vec<String>,
    costs: Vec<f64>,
    vbs_costs: Vec<f64>,
    n_instances: usize,
    n_members: usize,
}

impl Dataset {
    fn build(
        members: &[PortfolioMember],
        instance_features: &BTreeMap<String, BTreeMap<String, f64>>,
        feature_cost_map: &BTreeMap<String, f64>,
    ) -> Result<Self> {
        let mut instance_ids = Vec::new();
        let mut feature_maps = Vec::new();
        if instance_features.is_empty() {
            let mut union_instances = BTreeSet::new();
            for member in members {
                for (inst_id, &cost) in &member.per_instance_cost_ms {
                    if cost.is_finite() && cost > 0.0 {
                        union_instances.insert(inst_id.clone());
                    }
                }
            }
            for inst_id in union_instances {
                instance_ids.push(inst_id);
                feature_maps.push(BTreeMap::new());
            }
        } else {
            for (inst_id, feats) in instance_features {
                if members.iter().any(|m| m.cost_on(inst_id).is_some()) {
                    instance_ids.push(inst_id.clone());
                    feature_maps.push(feats.clone());
                }
            }
        }
        if instance_ids.is_empty() {
            let feat_sample: Vec<&str> = instance_features
                .keys()
                .take(5)
                .map(String::as_str)
                .collect();
            let member_keys: BTreeSet<&str> = members
                .iter()
                .flat_map(|m| {
                    m.per_instance_cost_ms
                        .iter()
                        .filter(|(_, c)| c.is_finite() && **c > 0.0)
                        .map(|(k, _)| k.as_str())
                })
                .collect();
            let member_sample: Vec<&str> = member_keys.into_iter().take(5).collect();
            return Err(BrachisError::Validation(format!(
                "no overlapping instances between features (sample={feat_sample:?}) and portfolio members (sample={member_sample:?})"
            )));
        }

        let n_instances = instance_ids.len();
        let n_members = members.len();
        let member_ids: Vec<String> = members.iter().map(|m| m.candidate_id.clone()).collect();
        let mut member_slugs: Vec<String> = members.iter().map(|m| m.slug.clone()).collect();
        crate::portfolio::hydra::deduplicate_slug_strings(&mut member_slugs);

        // Missing cost for a member on an instance is penalized to max observed finite cost on that instance.
        let mut costs = vec![0.0_f64; n_members * n_instances];
        let mut vbs_costs = vec![f64::INFINITY; n_instances];
        for (i, inst_id) in instance_ids.iter().enumerate() {
            let max_observed = members
                .iter()
                .filter_map(|m| m.cost_on(inst_id))
                .fold(0.0_f64, f64::max);
            let fallback = if max_observed > 0.0 {
                max_observed
            } else {
                1_000.0
            };
            for (p, member) in members.iter().enumerate() {
                let c = member.cost_on(inst_id).unwrap_or(fallback);
                costs[p * n_instances + i] = c;
                if c < vbs_costs[i] {
                    vbs_costs[i] = c;
                }
            }
        }

        let mut feature_names: Vec<String> = feature_maps[0]
            .keys()
            .filter(|name| {
                feature_maps
                    .iter()
                    .all(|fm| fm.get(*name).is_some_and(|v| v.is_finite()))
            })
            .cloned()
            .collect();
        feature_names.sort();

        let feature_costs: Vec<f64> = feature_names
            .iter()
            .map(|name| {
                feature_cost_map
                    .get(name)
                    .copied()
                    .filter(|c| c.is_finite() && *c > 0.0)
                    .unwrap_or(0.0)
            })
            .collect();

        let feature_values: Vec<Vec<f64>> = feature_names
            .iter()
            .map(|name| feature_maps.iter().map(|fm| fm[name]).collect())
            .collect();

        Ok(Self {
            instance_ids,
            feature_maps,
            feature_names,
            feature_costs,
            feature_values,
            member_ids,
            member_slugs,
            costs,
            vbs_costs,
            n_instances,
            n_members,
        })
    }

    #[inline]
    fn cost(&self, member_idx: usize, instance_idx: usize) -> f64 {
        self.costs[member_idx * self.n_instances + instance_idx]
    }

    fn vbs_sum(&self, indices: &[usize]) -> f64 {
        indices.iter().map(|&i| self.vbs_costs[i]).sum()
    }

    fn best_leaf(&self, indices: &[usize]) -> (usize, f64) {
        let mut best_p = 0usize;
        let mut best_cost = f64::INFINITY;
        for p in 0..self.n_members {
            let total: f64 = indices.iter().map(|&i| self.cost(p, i)).sum();
            if total + EPS < best_cost {
                best_cost = total;
                best_p = p;
            }
        }
        (best_p, best_cost)
    }

    fn best_single_solver_cost(&self, indices: &[usize]) -> f64 {
        self.best_leaf(indices).1
    }

    fn oracle_winner(&self, instance_idx: usize) -> usize {
        let mut best_p = 0usize;
        let mut best_c = f64::INFINITY;
        for p in 0..self.n_members {
            let c = self.cost(p, instance_idx);
            if c + EPS < best_c {
                best_c = c;
                best_p = p;
            }
        }
        best_p
    }

    fn feature_overhead(&self, used_features: &[String], count: usize) -> f64 {
        let scale = count as f64;
        used_features
            .iter()
            .filter_map(|name| {
                self.feature_names
                    .iter()
                    .position(|n| n == name)
                    .map(|idx| scale * self.feature_costs[idx])
            })
            .sum()
    }

    fn make_leaf(&self, member_idx: usize, support: usize) -> DispatchTreeNode {
        DispatchTreeNode::Leaf {
            member_id: self.member_ids[member_idx].clone(),
            specialist_slug: self.member_slugs[member_idx].clone(),
            support,
        }
    }
}

fn build_deterministic_stratified_folds(dataset: &Dataset, num_folds: usize) -> Vec<Vec<usize>> {
    let mut strata: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..dataset.n_instances {
        let winner = dataset.oracle_winner(i);
        strata.entry(winner).or_default().push(i);
    }
    let mut folds = vec![Vec::new(); num_folds];
    let mut cursor = 0usize;
    for indices in strata.values_mut() {
        indices.sort_by(|&a, &b| dataset.instance_ids[a].cmp(&dataset.instance_ids[b]));
        for &idx in indices.iter() {
            folds[cursor % num_folds].push(idx);
            cursor += 1;
        }
    }
    for fold in &mut folds {
        fold.sort_unstable();
    }
    folds
}

struct CandidateSplit {
    feature_idx: usize,
    threshold: f64,
    left: Vec<usize>,
    right: Vec<usize>,
    score_hint: f64,
}

fn generate_candidate_splits(
    dataset: &Dataset,
    indices: &[usize],
    min_support: usize,
    lambda_leaf: f64,
    total_n_f64: f64,
    used_counts: &[u32],
) -> Vec<CandidateSplit> {
    if indices.len() < min_support.saturating_mul(2) || dataset.feature_names.is_empty() {
        return Vec::new();
    }
    let mut splits = Vec::new();
    let mut left_sums = vec![0.0_f64; dataset.n_members];
    let mut total_sums = vec![0.0_f64; dataset.n_members];
    for (p, slot) in total_sums.iter_mut().enumerate() {
        *slot = indices.iter().map(|&i| dataset.cost(p, i)).sum();
    }

    for (feat_idx, &used) in used_counts
        .iter()
        .enumerate()
        .take(dataset.feature_names.len())
    {
        let vals = &dataset.feature_values[feat_idx];
        let mut sorted: Vec<(f64, usize)> = indices.iter().map(|&i| (vals[i], i)).collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let feat_charge = if used > 0 {
            0.0
        } else {
            total_n_f64 * dataset.feature_costs[feat_idx]
        };

        left_sums.fill(0.0);
        for (pos, &(_, idx)) in sorted.iter().enumerate() {
            for (p, slot) in left_sums.iter_mut().enumerate() {
                *slot += dataset.cost(p, idx);
            }
            let left_len = pos + 1;
            let right_len = sorted.len() - left_len;
            if left_len < min_support || right_len < min_support {
                continue;
            }
            let left_val = sorted[pos].0;
            let right_val = sorted[pos + 1].0;
            if right_val <= left_val {
                continue;
            }
            let threshold = 0.5 * (left_val + right_val);
            if !(left_val < threshold && threshold < right_val) {
                continue;
            }
            let best_left = left_sums.iter().copied().fold(f64::INFINITY, f64::min);
            let mut best_right = f64::INFINITY;
            for p in 0..dataset.n_members {
                best_right = best_right.min(total_sums[p] - left_sums[p]);
            }
            let hint = best_left + best_right + feat_charge + 2.0 * lambda_leaf;
            splits.push(CandidateSplit {
                feature_idx: feat_idx,
                threshold,
                left: sorted[..left_len].iter().map(|&(_, i)| i).collect(),
                right: sorted[left_len..].iter().map(|&(_, i)| i).collect(),
                score_hint: hint,
            });
        }
    }

    splits.sort_by(|a, b| {
        a.score_hint
            .total_cmp(&b.score_hint)
            .then_with(|| a.feature_idx.cmp(&b.feature_idx))
            .then_with(|| a.threshold.to_bits().cmp(&b.threshold.to_bits()))
    });
    splits
}

/// Fast closed-form exact sweep for the optimal depth `<= 1` stump on `indices`.
fn best_stump_independent(
    dataset: &Dataset,
    indices: &[usize],
    min_support: usize,
    lambda_leaf: f64,
    total_n_f64: f64,
    used_counts: &[u32],
) -> (DispatchTreeNode, f64) {
    let (leaf_p, leaf_raw) = dataset.best_leaf(indices);
    let mut best_cost = leaf_raw + lambda_leaf;
    let mut best_split: Option<(usize, f64, usize, usize, usize, usize)> = None;

    if indices.len() < min_support.saturating_mul(2) {
        return (dataset.make_leaf(leaf_p, indices.len()), best_cost);
    }

    // Regret pruning: no split can improve below VBS + 2 * lambda_leaf.
    let vbs_total = dataset.vbs_sum(indices);
    if best_cost <= vbs_total + 2.0 * lambda_leaf + EPS {
        return (dataset.make_leaf(leaf_p, indices.len()), best_cost);
    }

    let mut total_sums = vec![0.0_f64; dataset.n_members];
    let mut left_sums = vec![0.0_f64; dataset.n_members];
    for (p, slot) in total_sums.iter_mut().enumerate() {
        *slot = indices.iter().map(|&i| dataset.cost(p, i)).sum();
    }

    for (feat_idx, &used) in used_counts
        .iter()
        .enumerate()
        .take(dataset.feature_names.len())
    {
        let feat_charge = if used > 0 {
            0.0
        } else {
            total_n_f64 * dataset.feature_costs[feat_idx]
        };
        if vbs_total + feat_charge + 2.0 * lambda_leaf >= best_cost - EPS {
            continue;
        }
        let vals = &dataset.feature_values[feat_idx];
        let mut sorted: Vec<(f64, usize)> = indices.iter().map(|&i| (vals[i], i)).collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        left_sums.fill(0.0);
        for (pos, &(_, idx)) in sorted.iter().enumerate() {
            for (p, slot) in left_sums.iter_mut().enumerate() {
                *slot += dataset.cost(p, idx);
            }
            let left_len = pos + 1;
            let right_len = sorted.len() - left_len;
            if left_len < min_support || right_len < min_support {
                continue;
            }
            let left_val = sorted[pos].0;
            let right_val = sorted[pos + 1].0;
            if right_val <= left_val {
                continue;
            }
            let threshold = 0.5 * (left_val + right_val);
            if !(left_val < threshold && threshold < right_val) {
                continue;
            }
            let (mut lp, mut lc) = (0usize, f64::INFINITY);
            let (mut rp, mut rc) = (0usize, f64::INFINITY);
            for p in 0..dataset.n_members {
                let l = left_sums[p];
                let r = total_sums[p] - l;
                if l + EPS < lc {
                    lc = l;
                    lp = p;
                }
                if r + EPS < rc {
                    rc = r;
                    rp = p;
                }
            }
            let candidate_cost = lc + rc + feat_charge + 2.0 * lambda_leaf;
            if candidate_cost + EPS < best_cost {
                best_cost = candidate_cost;
                best_split = Some((feat_idx, threshold, lp, rp, left_len, right_len));
            }
        }
    }

    match best_split {
        Some((feat_idx, threshold, lp, rp, left_len, right_len)) => (
            DispatchTreeNode::Split {
                feature: dataset.feature_names[feat_idx].clone(),
                threshold,
                left: Box::new(dataset.make_leaf(lp, left_len)),
                right: Box::new(dataset.make_leaf(rp, right_len)),
            },
            best_cost,
        ),
        None => (dataset.make_leaf(leaf_p, indices.len()), best_cost),
    }
}

struct SearchCtx<'a> {
    dataset: &'a Dataset,
    min_support: usize,
    lambda_leaf: f64,
    total_n_f64: f64,
    has_paid_features: bool,
}

#[derive(Clone)]
struct BestSolution {
    cost: f64,
    node: DispatchTreeNode,
}

fn solve_exact_tree(
    dataset: &Dataset,
    indices: &[usize],
    config: &DispatcherConfig,
    min_support: usize,
) -> (DispatchTreeNode, f64) {
    let has_paid_features = dataset.feature_costs.iter().any(|&c| c > 0.0);
    let ctx = SearchCtx {
        dataset,
        min_support,
        lambda_leaf: config.lambda_leaf,
        total_n_f64: indices.len() as f64,
        has_paid_features,
    };
    let mut used_counts = vec![0u32; dataset.feature_names.len()];
    if !has_paid_features {
        let mut bound = f64::INFINITY;
        return solve_independent(&ctx, indices, config.max_depth, &used_counts, &mut bound);
    }

    // Warm-start upper bound with a fast greedy pass so branch-and-bound prunes tightly.
    let mut greedy_used = vec![0u32; dataset.feature_names.len()];
    let (greedy_node, greedy_cost) =
        greedy_warm_start(&ctx, indices, config.max_depth, &mut greedy_used);
    let mut best_cost = greedy_cost;
    let mut best_node = greedy_node;

    if let Some((exact_node, exact_cost)) = solve_joint(
        &ctx,
        indices,
        config.max_depth,
        &mut used_counts,
        &mut best_cost,
    ) {
        best_node = exact_node;
        best_cost = exact_cost;
    }
    (best_node, best_cost)
}

fn greedy_warm_start(
    ctx: &SearchCtx<'_>,
    indices: &[usize],
    rem_depth: usize,
    used_counts: &mut [u32],
) -> (DispatchTreeNode, f64) {
    let (leaf_p, leaf_raw) = ctx.dataset.best_leaf(indices);
    let leaf_cost = leaf_raw + ctx.lambda_leaf;
    if rem_depth == 0 || indices.len() < ctx.min_support.saturating_mul(2) {
        return (ctx.dataset.make_leaf(leaf_p, indices.len()), leaf_cost);
    }
    if rem_depth == 1 {
        return best_stump_independent(
            ctx.dataset,
            indices,
            ctx.min_support,
            ctx.lambda_leaf,
            ctx.total_n_f64,
            used_counts,
        );
    }

    let splits = generate_candidate_splits(
        ctx.dataset,
        indices,
        ctx.min_support,
        ctx.lambda_leaf,
        ctx.total_n_f64,
        used_counts,
    );
    let Some(top) = splits.first() else {
        return (ctx.dataset.make_leaf(leaf_p, indices.len()), leaf_cost);
    };
    let feat_charge = if used_counts[top.feature_idx] > 0 {
        0.0
    } else {
        ctx.total_n_f64 * ctx.dataset.feature_costs[top.feature_idx]
    };
    used_counts[top.feature_idx] += 1;
    let (left_node, left_cost) = greedy_warm_start(ctx, &top.left, rem_depth - 1, used_counts);
    let (right_node, right_cost) = greedy_warm_start(ctx, &top.right, rem_depth - 1, used_counts);
    used_counts[top.feature_idx] -= 1;
    let split_cost = feat_charge + left_cost + right_cost;
    if split_cost + EPS < leaf_cost {
        (
            DispatchTreeNode::Split {
                feature: ctx.dataset.feature_names[top.feature_idx].clone(),
                threshold: top.threshold,
                left: Box::new(left_node),
                right: Box::new(right_node),
            },
            split_cost,
        )
    } else {
        (ctx.dataset.make_leaf(leaf_p, indices.len()), leaf_cost)
    }
}

/// Exact recursive DP when all features have zero extraction cost (independent subtrees).
fn solve_independent(
    ctx: &SearchCtx<'_>,
    indices: &[usize],
    rem_depth: usize,
    used_counts: &[u32],
    upper_bound: &mut f64,
) -> (DispatchTreeNode, f64) {
    let (leaf_p, leaf_raw) = ctx.dataset.best_leaf(indices);
    let leaf_cost = leaf_raw + ctx.lambda_leaf;
    let mut best = BestSolution {
        cost: leaf_cost,
        node: ctx.dataset.make_leaf(leaf_p, indices.len()),
    };
    if rem_depth == 0 || indices.len() < ctx.min_support.saturating_mul(2) {
        return (best.node, best.cost);
    }
    if rem_depth == 1 {
        return best_stump_independent(
            ctx.dataset,
            indices,
            ctx.min_support,
            ctx.lambda_leaf,
            ctx.total_n_f64,
            used_counts,
        );
    }

    let vbs_total = ctx.dataset.vbs_sum(indices);
    if best.cost <= vbs_total + 2.0 * ctx.lambda_leaf + EPS {
        return (best.node, best.cost);
    }

    let effective_limit = best.cost.min(*upper_bound);
    let splits = generate_candidate_splits(
        ctx.dataset,
        indices,
        ctx.min_support,
        ctx.lambda_leaf,
        ctx.total_n_f64,
        used_counts,
    );
    for split in &splits {
        let right_vbs = ctx.dataset.vbs_sum(&split.right);
        let left_vbs = ctx.dataset.vbs_sum(&split.left);
        let split_lb = left_vbs + right_vbs + 2.0 * ctx.lambda_leaf;
        if split_lb >= best.cost.min(effective_limit) - EPS {
            continue;
        }
        let mut left_bound = best.cost.min(effective_limit) - right_vbs - ctx.lambda_leaf;
        let (left_node, left_cost) = solve_independent(
            ctx,
            &split.left,
            rem_depth - 1,
            used_counts,
            &mut left_bound,
        );
        let mut right_bound = best.cost.min(effective_limit) - left_cost;
        if right_vbs + ctx.lambda_leaf >= right_bound - EPS {
            continue;
        }
        let (right_node, right_cost) = solve_independent(
            ctx,
            &split.right,
            rem_depth - 1,
            used_counts,
            &mut right_bound,
        );
        let total_cost = left_cost + right_cost;
        if total_cost + EPS < best.cost {
            best = BestSolution {
                cost: total_cost,
                node: DispatchTreeNode::Split {
                    feature: ctx.dataset.feature_names[split.feature_idx].clone(),
                    threshold: split.threshold,
                    left: Box::new(left_node),
                    right: Box::new(right_node),
                },
            };
        }
    }
    if best.cost < *upper_bound {
        *upper_bound = best.cost;
    }
    (best.node, best.cost)
}

/// Exact joint branch-and-bound solver accounting for shared feature extraction costs across
/// sibling subtrees. Every recursive call returns optimal trees aligned with `agenda`.
fn solve_joint(
    ctx: &SearchCtx<'_>,
    indices: &[usize],
    rem_depth: usize,
    used_counts: &mut [u32],
    budget: &mut f64,
) -> Option<(DispatchTreeNode, f64)> {
    let agenda = [(indices, rem_depth)];
    let mut best_total = *budget + EPS;
    let trees = solve_joint_slice(ctx, &agenda, used_counts, 0.0, &mut best_total)?;
    let tree = trees.into_iter().next()?;
    *budget = best_total;
    Some((tree, best_total))
}

fn solve_joint_slice(
    ctx: &SearchCtx<'_>,
    agenda: &[(&[usize], usize)],
    used_counts: &mut [u32],
    cost_so_far: f64,
    best_total: &mut f64,
) -> Option<Vec<DispatchTreeNode>> {
    let Some(&(indices, rem_depth)) = agenda.first() else {
        if cost_so_far + EPS < *best_total {
            *best_total = cost_so_far;
            return Some(Vec::new());
        }
        return None;
    };
    let tail = &agenda[1..];
    let rest_lb: f64 = tail
        .iter()
        .map(|(sub, _)| ctx.dataset.vbs_sum(sub) + ctx.lambda_leaf)
        .sum();
    let vbs_here = ctx.dataset.vbs_sum(indices);
    if cost_so_far + vbs_here + ctx.lambda_leaf + rest_lb >= *best_total - EPS {
        return None;
    }

    let mut best_trees: Option<Vec<DispatchTreeNode>> = None;
    let (leaf_p, leaf_raw) = ctx.dataset.best_leaf(indices);
    let leaf_cost = leaf_raw + ctx.lambda_leaf;

    // Option 1: Make `indices` a terminal leaf and solve remaining siblings.
    if let Some(mut tail_trees) =
        solve_joint_slice(ctx, tail, used_counts, cost_so_far + leaf_cost, best_total)
    {
        tail_trees.insert(0, ctx.dataset.make_leaf(leaf_p, indices.len()));
        best_trees = Some(tail_trees);
    }

    // Regret pruning: even without paying extra feature costs, no multi-leaf tree on `indices`
    // can beat a single leaf once `leaf_cost <= vbs_here + 2 * lambda_leaf`.
    if rem_depth == 0
        || indices.len() < ctx.min_support.saturating_mul(2)
        || leaf_cost <= vbs_here + 2.0 * ctx.lambda_leaf + EPS
    {
        return best_trees;
    }

    // Exact dominance collapse at rem_depth == 1: keep only the cheapest stump for zero/already-paid
    // features plus one cheapest stump per unpaid positive-cost feature.
    if rem_depth == 1 {
        for (feat_idx, threshold, lp, rp, left_len, right_len, stump_cost) in
            stump_dominance_representatives(ctx, indices, used_counts)
        {
            if cost_so_far + stump_cost + rest_lb >= *best_total - EPS {
                continue;
            }
            used_counts[feat_idx] += 1;
            if let Some(mut tail_trees) =
                solve_joint_slice(ctx, tail, used_counts, cost_so_far + stump_cost, best_total)
            {
                let node = DispatchTreeNode::Split {
                    feature: ctx.dataset.feature_names[feat_idx].clone(),
                    threshold,
                    left: Box::new(ctx.dataset.make_leaf(lp, left_len)),
                    right: Box::new(ctx.dataset.make_leaf(rp, right_len)),
                };
                tail_trees.insert(0, node);
                best_trees = Some(tail_trees);
            }
            used_counts[feat_idx] -= 1;
        }
        return best_trees;
    }

    // General recursive split (`rem_depth >= 2`): push both child subproblems ahead of `tail`
    // so every feature charge paid anywhere in `left` is immediately visible to `right` and `tail`.
    let splits = generate_candidate_splits(
        ctx.dataset,
        indices,
        ctx.min_support,
        ctx.lambda_leaf,
        ctx.total_n_f64,
        used_counts,
    );
    let mut next_agenda: Vec<(&[usize], usize)> = Vec::with_capacity(tail.len() + 2);
    for split in &splits {
        let feat_charge = if used_counts[split.feature_idx] > 0 {
            0.0
        } else {
            ctx.total_n_f64 * ctx.dataset.feature_costs[split.feature_idx]
        };
        let split_lb = cost_so_far
            + feat_charge
            + ctx.dataset.vbs_sum(&split.left)
            + ctx.dataset.vbs_sum(&split.right)
            + 2.0 * ctx.lambda_leaf
            + rest_lb;
        if split_lb >= *best_total - EPS {
            continue;
        }
        next_agenda.clear();
        next_agenda.push((split.left.as_slice(), rem_depth - 1));
        next_agenda.push((split.right.as_slice(), rem_depth - 1));
        next_agenda.extend_from_slice(tail);

        used_counts[split.feature_idx] += 1;
        if let Some(mut combined_trees) = solve_joint_slice(
            ctx,
            &next_agenda,
            used_counts,
            cost_so_far + feat_charge,
            best_total,
        ) {
            let right_tree = combined_trees.remove(1);
            let left_tree = combined_trees.remove(0);
            let node = DispatchTreeNode::Split {
                feature: ctx.dataset.feature_names[split.feature_idx].clone(),
                threshold: split.threshold,
                left: Box::new(left_tree),
                right: Box::new(right_tree),
            };
            combined_trees.insert(0, node);
            best_trees = Some(combined_trees);
        }
        used_counts[split.feature_idx] -= 1;
    }

    best_trees
}

type StumpCandidate = (usize, f64, usize, usize, usize, usize, f64);

fn stump_dominance_representatives(
    ctx: &SearchCtx<'_>,
    indices: &[usize],
    used_counts: &[u32],
) -> Vec<StumpCandidate> {
    if indices.len() < ctx.min_support.saturating_mul(2) {
        return Vec::new();
    }
    let mut total_sums = vec![0.0_f64; ctx.dataset.n_members];
    let mut left_sums = vec![0.0_f64; ctx.dataset.n_members];
    for (p, slot) in total_sums.iter_mut().enumerate() {
        *slot = indices.iter().map(|&i| ctx.dataset.cost(p, i)).sum();
    }

    let mut best_free: Option<StumpCandidate> = None;
    let mut out = Vec::new();

    for (feat_idx, &used) in used_counts
        .iter()
        .enumerate()
        .take(ctx.dataset.feature_names.len())
    {
        let is_unpaid_paid =
            ctx.has_paid_features && used == 0 && ctx.dataset.feature_costs[feat_idx] > 0.0;
        let feat_charge = if is_unpaid_paid {
            ctx.total_n_f64 * ctx.dataset.feature_costs[feat_idx]
        } else {
            0.0
        };
        let vals = &ctx.dataset.feature_values[feat_idx];
        let mut sorted: Vec<(f64, usize)> = indices.iter().map(|&i| (vals[i], i)).collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut best_for_feat: Option<StumpCandidate> = None;
        left_sums.fill(0.0);
        for (pos, &(_, idx)) in sorted.iter().enumerate() {
            for (p, slot) in left_sums.iter_mut().enumerate() {
                *slot += ctx.dataset.cost(p, idx);
            }
            let left_len = pos + 1;
            let right_len = sorted.len() - left_len;
            if left_len < ctx.min_support || right_len < ctx.min_support {
                continue;
            }
            let left_val = sorted[pos].0;
            let right_val = sorted[pos + 1].0;
            if right_val <= left_val {
                continue;
            }
            let threshold = 0.5 * (left_val + right_val);
            if !(left_val < threshold && threshold < right_val) {
                continue;
            }
            let (mut lp, mut lc) = (0usize, f64::INFINITY);
            let (mut rp, mut rc) = (0usize, f64::INFINITY);
            for p in 0..ctx.dataset.n_members {
                let l = left_sums[p];
                let r = total_sums[p] - l;
                if l + EPS < lc {
                    lc = l;
                    lp = p;
                }
                if r + EPS < rc {
                    rc = r;
                    rp = p;
                }
            }
            let cost = lc + rc + feat_charge + 2.0 * ctx.lambda_leaf;
            if best_for_feat.as_ref().is_none_or(|b| cost + EPS < b.6) {
                best_for_feat = Some((feat_idx, threshold, lp, rp, left_len, right_len, cost));
            }
        }
        if let Some(cand) = best_for_feat {
            if is_unpaid_paid {
                out.push(cand);
            } else if best_free.as_ref().is_none_or(|b| cand.6 + EPS < b.6) {
                best_free = Some(cand);
            }
        }
    }

    if let Some(free) = best_free {
        out.push(free);
    }
    out.sort_by(|a, b| a.6.total_cmp(&b.6).then_with(|| a.0.cmp(&b.0)));
    out
}

fn specialist_fn_ident(slug: &str) -> String {
    if slug.starts_with("specialist_") {
        slug.to_owned()
    } else {
        format!("specialist_{slug}")
    }
}

fn emit_code(
    tree: &DispatchTreeNode,
    member_slugs: &[String],
    target_lang: DispatchTargetLang,
) -> String {
    let mut unique_slugs: Vec<String> = member_slugs
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if unique_slugs.is_empty() {
        unique_slugs.push("default".to_owned());
    }
    match target_lang {
        DispatchTargetLang::Python => emit_python(tree, &unique_slugs),
        DispatchTargetLang::Rust => emit_rust(tree, &unique_slugs),
    }
}

fn emit_python(tree: &DispatchTreeNode, unique_slugs: &[String]) -> String {
    let mut out = String::new();
    out.push_str("def dispatch_specialist(features):\n");
    out.push_str(
        "    \"\"\"Selects the lowest-cost specialist slug from numeric instance features.\"\"\"\n",
    );
    emit_python_node(tree, 1, &mut out);
    out.push('\n');
    out.push_str("def run_dispatched(problem, features):\n");
    out.push_str("    \"\"\"Dispatches `problem` to the selected `specialist_<slug>` implementation.\"\"\"\n");
    out.push_str("    selected = dispatch_specialist(features)\n");
    for (idx, slug) in unique_slugs.iter().enumerate() {
        let kw = if idx == 0 { "if" } else { "elif" };
        out.push_str(&format!("    {kw} selected == \"{slug}\":\n"));
        let fn_name = specialist_fn_ident(slug);
        out.push_str(&format!("        return {fn_name}(problem)\n"));
    }
    out.push_str("    raise ValueError(f\"unknown specialist: {selected}\")\n");
    out
}

fn emit_python_node(node: &DispatchTreeNode, indent_level: usize, out: &mut String) {
    let pad = "    ".repeat(indent_level);
    match node {
        DispatchTreeNode::Leaf {
            specialist_slug, ..
        } => {
            out.push_str(&format!("{pad}return \"{specialist_slug}\"\n"));
        }
        DispatchTreeNode::Split {
            feature,
            threshold,
            left,
            right,
        } => {
            let key = escape_double_quoted(feature);
            let lit = format_float_literal(*threshold);
            out.push_str(&format!("{pad}if features.get(\"{key}\", 0.0) <= {lit}:\n"));
            emit_python_node(left, indent_level + 1, out);
            out.push_str(&format!("{pad}else:\n"));
            emit_python_node(right, indent_level + 1, out);
        }
    }
}

fn emit_rust(tree: &DispatchTreeNode, unique_slugs: &[String]) -> String {
    let mut out = String::new();
    out.push_str("/// Selects the lowest-cost specialist slug from numeric instance features.\n");
    out.push_str("#[must_use]\n");
    out.push_str(
        "pub fn dispatch_specialist(features: &std::collections::BTreeMap<String, f64>) -> &'static str {\n",
    );
    emit_rust_node(tree, 1, &mut out);
    out.push_str("}\n\n");
    out.push_str("/// Dispatches `problem` to the selected `specialist_<slug>` function.\n");
    out.push_str("pub fn run_dispatched<T, R>(\n");
    out.push_str("    problem: T,\n");
    out.push_str("    features: &std::collections::BTreeMap<String, f64>,\n");
    out.push_str(") -> R {\n");
    out.push_str("    match dispatch_specialist(features) {\n");
    for slug in unique_slugs {
        let fn_name = specialist_fn_ident(slug);
        out.push_str(&format!("        \"{slug}\" => {fn_name}(problem),\n"));
    }
    out.push_str("        other => panic!(\"unknown specialist: {other}\"),\n");
    out.push_str("    }\n");
    out.push_str("}\n");
    out
}

fn emit_rust_node(node: &DispatchTreeNode, indent_level: usize, out: &mut String) {
    let pad = "    ".repeat(indent_level);
    match node {
        DispatchTreeNode::Leaf {
            specialist_slug, ..
        } => {
            out.push_str(&format!("{pad}\"{specialist_slug}\"\n"));
        }
        DispatchTreeNode::Split {
            feature,
            threshold,
            left,
            right,
        } => {
            let key = escape_double_quoted(feature);
            let lit = format_float_literal(*threshold);
            out.push_str(&format!(
                "{pad}if features.get(\"{key}\").copied().unwrap_or(0.0) <= {lit} {{\n"
            ));
            emit_rust_node(left, indent_level + 1, out);
            out.push_str(&format!("{pad}}} else {{\n"));
            emit_rust_node(right, indent_level + 1, out);
            out.push_str(&format!("{pad}}}\n"));
        }
    }
}

fn escape_double_quoted(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn format_float_literal(value: f64) -> String {
    let mut s = format!("{value:.12}");
    while s.contains('.') && s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    if s == "-0.0" {
        return "0.0".to_owned();
    }
    s
}

fn compute_needs_tail_micro_specialist(dataset: &Dataset) -> bool {
    if dataset.n_instances < 5 || dataset.n_members == 0 {
        return false;
    }
    let mut costs: Vec<f64> = (0..dataset.n_instances)
        .map(|i| {
            (0..dataset.n_members)
                .map(|m| dataset.costs[m * dataset.n_instances + i])
                .fold(f64::INFINITY, f64::min)
        })
        .filter(|c| c.is_finite() && *c > 0.0)
        .collect();
    if costs.len() < 5 {
        return false;
    }
    costs.sort_by(|a, b| b.total_cmp(a));
    let total: f64 = costs.iter().sum();
    if total <= 1e-12 {
        return false;
    }
    let top_count = (costs.len() / 5).max(1);
    let tail_sum: f64 = costs.iter().take(top_count).sum();
    tail_sum / total > 0.55
}

/// Wraps emitted routing code and named specialist sources into a self-contained single-file module
/// using static lexical class namespaces (no dynamic `exec()`).
#[must_use]
pub fn emit_inlined_single_file_python(
    dispatcher: &SynthesizedDispatcher,
    specialist_sources: &BTreeMap<String, String>,
) -> String {
    let mut out = String::new();
    out.push_str("# Self-contained single-file Hydra specialist dispatcher.\n");
    for (slug, src) in specialist_sources {
        let safe_slug = slug
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect::<String>();
        out.push_str(&format!("\n# --- specialist: {safe_slug} ---\n"));
        out.push_str(&format!("class _Spec_{safe_slug}:\n"));
        let mut has_body = false;
        for line in src.lines() {
            has_body = true;
            if line.trim().is_empty() {
                out.push('\n');
            } else {
                out.push_str("    ");
                out.push_str(line);
                out.push('\n');
            }
        }
        if !has_body {
            out.push_str("    pass\n");
        }
        let fn_name = specialist_fn_ident(&safe_slug);
        out.push_str(&format!(
            "{fn_name} = getattr(_Spec_{safe_slug}, 'solve', None) or getattr(_Spec_{safe_slug}, 'main', None)\n"
        ));
    }
    out.push('\n');
    out.push_str(&dispatcher.emitted_code);
    out
}
