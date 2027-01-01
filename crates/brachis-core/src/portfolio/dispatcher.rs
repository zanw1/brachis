//! Exact depth-bounded (`<= 3`) cost-sensitive decision-tree dispatcher synthesis with
//! branch-and-bound DP, deterministic stratified cross-validation, and zero-dependency Python/Rust
//! code generation.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};
use crate::portfolio::dispatcher_emit::emit_code;
use crate::portfolio::dispatcher_solver::{
    Dataset, EPS, build_deterministic_stratified_folds, compute_needs_tail_micro_specialist,
    solve_exact_tree,
};
use crate::portfolio::hydra::PortfolioMember;

pub use crate::portfolio::dispatcher_emit::{
    emit_inlined_autofolio_single_file, emit_inlined_single_file, emit_inlined_single_file_python,
    emit_inlined_single_file_rust,
};

/// Hard maximum tree depth for exact cost-sensitive dispatchers.
const MAX_DISPATCHER_DEPTH: usize = 3;

/// Minimum VBS improvement ratio required before paying multi-specialist dispatch overhead.
pub const MIN_VBS_GAP_FOR_DISPATCH: f64 = 0.05;

/// Explicit notice emitted when a single solver dominates the portfolio (`vbs_gap_ratio < 5%`).
pub const SINGLE_SOLVER_DOMINANT_NOTICE: &str =
    "single_solver_dominant: vbs_gap < 5%, skip dispatch overhead";

/// Relaxed CV margin applied on small samples (`4 <= n < 10`) alongside LOO CV and an explicit warning.
pub const RELAXED_SMALL_SAMPLE_CV_FACTOR: f64 = 0.99;

/// Strict anti-overfitting CV margin enforced when `n >= 10` (`cv <= 0.95 * single_best`).
pub const STRICT_LARGE_SAMPLE_CV_FACTOR: f64 = 0.95;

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
    /// Relative VBS headroom `(single_best - vbs) / single_best` in `[0.0, 1.0]`.
    #[serde(default)]
    pub vbs_gap_ratio: f64,
    /// Number of deterministic CV folds executed (`5`, `n` for LOO when `4 <= n < 10`, or `0` when `n < 4`).
    pub cv_folds: usize,
    /// Out-of-fold total dispatched cost (including per-fold used feature extraction costs).
    pub cv_dispatched_cost_ms: f64,
    /// True iff CV ran and passed the sample-size-calibrated anti-overfit threshold.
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
    /// Explicit advisory notice (e.g., when a single solver dominates with `vbs_gap < 5%`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatch_notice: Option<String>,
    /// Explicit small-sample LOO CV caveat emitted when `4 <= n < 10`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub small_sample_cv_warning: Option<String>,
}

/// Auto-derives basic non-leaky instance features (`size_rank`, `baseline_cost_ms`, `cost_ratio`)
/// for instances present in `members` whenever `existing_features` omits them.
#[must_use]
pub fn derive_basic_instance_features(
    members: &[PortfolioMember],
    existing_features: &BTreeMap<String, BTreeMap<String, f64>>,
) -> BTreeMap<String, BTreeMap<String, f64>> {
    let mut out = existing_features.clone();
    let mut all_instances = BTreeSet::new();
    for m in members {
        for (inst, &cost) in &m.per_instance_cost_ms {
            if cost.is_finite() && cost > 0.0 {
                all_instances.insert(inst.clone());
            }
        }
    }
    if all_instances.is_empty() {
        return out;
    }
    let needs_any = all_instances
        .iter()
        .any(|inst| out.get(inst).is_none_or(BTreeMap::is_empty));
    if !needs_any {
        return out;
    }

    let mut base_costs: Vec<(String, f64)> = Vec::with_capacity(all_instances.len());
    for inst in &all_instances {
        let baseline = members
            .first()
            .and_then(|m| m.cost_on(inst))
            .unwrap_or_else(|| {
                members
                    .iter()
                    .filter_map(|m| m.cost_on(inst))
                    .fold(0.0_f64, f64::max)
                    .max(1.0)
            });
        base_costs.push((inst.clone(), baseline));
    }
    base_costs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let n = base_costs.len();
    let median_base = if n % 2 == 1 {
        base_costs[n / 2].1
    } else {
        0.5 * (base_costs[n / 2 - 1].1 + base_costs[n / 2].1)
    }
    .max(1e-9);

    for (rank, (inst, baseline_cost_ms)) in base_costs.into_iter().enumerate() {
        if out.get(&inst).is_some_and(|m| !m.is_empty()) {
            continue;
        }
        let size_rank = if n <= 1 {
            0.5
        } else {
            (rank as f64) / ((n - 1) as f64)
        };
        let cost_ratio = baseline_cost_ms / median_base;
        let mut fmap = BTreeMap::new();
        fmap.insert("size_rank".to_owned(), size_rank);
        fmap.insert("baseline_cost_ms".to_owned(), baseline_cost_ms);
        fmap.insert("cost_ratio".to_owned(), cost_ratio);
        out.insert(inst, fmap);
    }
    out
}

/// Extracts strictly positive finite per-instance costs from a `per_file` JSON object.
/// Supports numeric values (`{"a.in": 12.5}`) or nested objects with `runtime_ms`/`cost_ms`/`ms`/`score`.
#[must_use]
pub fn costs_from_per_file_value(raw: &serde_json::Value) -> BTreeMap<String, f64> {
    let Some(obj) = raw.as_object() else {
        return BTreeMap::new();
    };
    let mut costs = BTreeMap::new();
    let mut fallback_scores = BTreeMap::new();
    for (k, v) in obj {
        if let Some(num) = v.as_f64() {
            if num.is_finite() && num > 0.0 {
                costs.insert(k.clone(), num);
            }
        } else if let Some(inner) = v.as_object() {
            let direct = inner
                .get("runtime_ms")
                .or_else(|| inner.get("cost_ms"))
                .or_else(|| inner.get("elapsed_ms"))
                .or_else(|| inner.get("ms"))
                .and_then(serde_json::Value::as_f64);
            if let Some(ms) = direct
                && ms.is_finite()
                && ms > 0.0
            {
                costs.insert(k.clone(), ms);
            } else if let Some(score) = inner
                .get("score")
                .and_then(serde_json::Value::as_f64)
                .filter(|s| s.is_finite())
            {
                fallback_scores.insert(k.clone(), score);
            }
        }
    }
    if costs.is_empty() && !fallback_scores.is_empty() {
        return crate::portfolio::hydra::costs_from_task_scores(&fallback_scores, 1_000.0);
    }
    costs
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

    /// Computes minimum leaf support (`2` for small dev suites `4 <= n <= 9` so `n = 4, 5, 6`
    /// split and run LOO CV cleanly; `max(3, ceil(n / 20))` otherwise; always `>= 2`).
    #[must_use]
    pub fn min_leaf_support(&self, n_instances: usize) -> usize {
        self.config
            .min_leaf_support_override
            .unwrap_or_else(|| {
                if (4..=9).contains(&n_instances) {
                    2
                } else {
                    3usize.max(n_instances.saturating_add(19) / 20)
                }
            })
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

        let effective_features = derive_basic_instance_features(members, instance_features);
        let dataset = Dataset::build(members, &effective_features, &self.config.feature_cost_ms)?;
        let full_indices: Vec<usize> = (0..dataset.n_instances).collect();
        let vbs_cost_ms = dataset.vbs_sum(&full_indices);
        let (best_single_idx, best_single_solver_cost_ms) = dataset.best_leaf(&full_indices);
        let vbs_gap_ratio = if best_single_solver_cost_ms > EPS {
            ((best_single_solver_cost_ms - vbs_cost_ms).max(0.0)) / best_single_solver_cost_ms
        } else {
            0.0
        };

        let needs_tail_micro_specialist = compute_needs_tail_micro_specialist(&dataset);
        // Single-specialist portfolio or single-solver-dominant regime (`vbs_gap_ratio < 5%`):
        // return a clean 1-leaf dispatcher without paying dispatch/compile overhead.
        if members.len() == 1 || vbs_gap_ratio < MIN_VBS_GAP_FOR_DISPATCH {
            let tree = dataset.make_leaf(best_single_idx, dataset.n_instances);
            let training_objective_ms = best_single_solver_cost_ms + self.config.lambda_leaf;
            let reachable: Vec<String> = tree.reachable_slugs().into_iter().collect();
            let emitted_code = emit_code(&tree, &reachable, target_lang);
            let dispatch_notice = (vbs_gap_ratio < MIN_VBS_GAP_FOR_DISPATCH)
                .then(|| SINGLE_SOLVER_DOMINANT_NOTICE.to_owned());
            return Ok(SynthesizedDispatcher {
                tree,
                used_features: Vec::new(),
                training_objective_ms,
                training_dispatched_cost_ms: best_single_solver_cost_ms.max(0.0),
                vbs_cost_ms,
                best_single_solver_cost_ms,
                vbs_gap_ratio,
                cv_folds: 0,
                cv_dispatched_cost_ms: best_single_solver_cost_ms.max(0.0),
                passes_anti_overfit_cv: false,
                target_lang,
                emitted_code,
                needs_tail_micro_specialist,
                inlined_single_file_source: None,
                dispatch_notice,
                small_sample_cv_warning: None,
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
        let (cv_factor, small_sample_cv_warning) = if dataset.n_instances >= 10 {
            (STRICT_LARGE_SAMPLE_CV_FACTOR, None)
        } else if dataset.n_instances >= 4 {
            (
                RELAXED_SMALL_SAMPLE_CV_FACTOR,
                Some(format!(
                    "small_sample_cv_warning: n={} (< 10) validated with LOO CV; gather >= 10 instances for strict 0.95x gate",
                    dataset.n_instances
                )),
            )
        } else {
            (STRICT_LARGE_SAMPLE_CV_FACTOR, None)
        };
        let passes_anti_overfit_cv =
            cv_folds > 0 && cv_dispatched_cost_ms <= best_single_solver_cost_ms * cv_factor - EPS;

        let emitted_code = emit_code(&tree, &reachable_slugs, target_lang);

        Ok(SynthesizedDispatcher {
            tree,
            used_features,
            training_objective_ms,
            training_dispatched_cost_ms,
            vbs_cost_ms,
            best_single_solver_cost_ms,
            vbs_gap_ratio,
            cv_folds,
            cv_dispatched_cost_ms: cv_dispatched_cost_ms.max(0.0),
            passes_anti_overfit_cv,
            target_lang,
            emitted_code,
            needs_tail_micro_specialist,
            inlined_single_file_source: None,
            dispatch_notice: None,
            small_sample_cv_warning,
        })
    }

    fn evaluate_cv(&self, dataset: &Dataset) -> (usize, f64) {
        let n = dataset.n_instances;
        let num_folds = if n >= 10 {
            5
        } else if n >= 4 {
            // Exact Leave-One-Out CV on small dev suites (4 <= n < 10).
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
