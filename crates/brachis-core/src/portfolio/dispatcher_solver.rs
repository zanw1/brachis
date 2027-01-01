//! Exact branch-and-bound DP solver, dataset alignment, and stratified CV fold construction
//! for depth-bounded (`<= 3`) cost-sensitive specialist dispatchers.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{BrachisError, Result};
use crate::portfolio::dispatcher::{DispatchTreeNode, DispatcherConfig};
use crate::portfolio::hydra::PortfolioMember;

/// Strict floating-point margin avoiding unstable tie flips.
pub(super) const EPS: f64 = 1e-12;

/// Aligned cost and feature matrix shared by the exact solver and cross-validation loop.
pub(super) struct Dataset {
    pub(super) instance_ids: Vec<String>,
    pub(super) feature_maps: Vec<BTreeMap<String, f64>>,
    pub(super) feature_names: Vec<String>,
    pub(super) feature_costs: Vec<f64>,
    pub(super) feature_values: Vec<Vec<f64>>,
    pub(super) member_ids: Vec<String>,
    pub(super) member_slugs: Vec<String>,
    pub(super) costs: Vec<f64>,
    pub(super) vbs_costs: Vec<f64>,
    pub(super) n_instances: usize,
    pub(super) n_members: usize,
}

impl Dataset {
    /// Aligns portfolio members against `instance_features`, computing fallback costs and VBS envelope.
    pub(super) fn build(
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
    pub(super) fn cost(&self, member_idx: usize, instance_idx: usize) -> f64 {
        self.costs[member_idx * self.n_instances + instance_idx]
    }

    pub(super) fn vbs_sum(&self, indices: &[usize]) -> f64 {
        indices.iter().map(|&i| self.vbs_costs[i]).sum()
    }

    pub(super) fn best_leaf(&self, indices: &[usize]) -> (usize, f64) {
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

    pub(super) fn best_single_solver_cost(&self, indices: &[usize]) -> f64 {
        self.best_leaf(indices).1
    }

    pub(super) fn oracle_winner(&self, instance_idx: usize) -> usize {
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

    pub(super) fn feature_overhead(&self, used_features: &[String], count: usize) -> f64 {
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

    pub(super) fn make_leaf(&self, member_idx: usize, support: usize) -> DispatchTreeNode {
        DispatchTreeNode::Leaf {
            member_id: self.member_ids[member_idx].clone(),
            specialist_slug: self.member_slugs[member_idx].clone(),
            support,
        }
    }
}

/// Deterministically partitions `dataset` into `num_folds` stratified by oracle-winning specialist.
pub(super) fn build_deterministic_stratified_folds(
    dataset: &Dataset,
    num_folds: usize,
) -> Vec<Vec<usize>> {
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

/// Returns `true` when the slowest 20% of instances account for `> 55%` of VBS runtime.
pub(super) fn compute_needs_tail_micro_specialist(dataset: &Dataset) -> bool {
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

/// Solves for the globally optimal depth-bounded decision tree on `indices`.
pub(super) fn solve_exact_tree(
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
