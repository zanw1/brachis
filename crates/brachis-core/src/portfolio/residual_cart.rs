//! Weighted axis-aligned residual CART analyzer (depth <= 2) identifying high-cost
//! instance regimes that are not yet solved efficiently by the active portfolio.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Floating-point guard preventing degenerate zero-improvement splits.
const EPS: f64 = 1e-12;

/// Maximum number of slowest representative instances retained per cluster.
const TOP_SLOWEST_LIMIT: usize = 5;

/// Per-instance feature vector, residual time share, and measured cost fed into CART analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstanceObservation {
    /// Unique instance identifier.
    pub instance_id: String,
    /// Numeric instance feature map used for axis-aligned midpoint splits.
    pub features: BTreeMap<String, f64>,
    /// Residual time share `r(x) >= 0` attributed to this instance.
    pub residual_time_share: f64,
    /// Runtime cost `c(x) >= 0` in milliseconds.
    pub cost_ms: f64,
}

/// Ranked residual cluster discovered by [`ResidualCartAnalyzer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualCluster {
    /// Human-readable conjunctive inequality predicate defining the cluster.
    pub predicate: String,
    /// Objective score `(sum_{x in R} r(x)) * (mean_{x in R} c(x))^0.5`.
    pub score: f64,
    /// Percentage of total residual time share captured by this cluster (`0.0..=100.0`).
    pub residual_time_share_pct: f64,
    /// Arithmetic mean runtime cost in milliseconds inside this cluster.
    pub mean_cost_ms: f64,
    /// Number of instances contained in this cluster.
    pub instance_count: usize,
    /// Up to 5 slowest `(instance_id, cost_ms)` pairs ordered by descending cost.
    pub slowest_instances: Vec<(String, f64)>,
}

/// Depth-bounded (`<= 2`) weighted CART analyzer maximizing residual-weighted sqrt-cost score.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidualCartAnalyzer {
    max_depth: usize,
}

impl Default for ResidualCartAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl ResidualCartAnalyzer {
    /// Creates an analyzer with the standard maximum depth of 2.
    #[must_use]
    pub fn new() -> Self {
        Self { max_depth: 2 }
    }

    /// Creates an analyzer with an explicit depth cap clamped to `0..=2`.
    #[must_use]
    pub fn with_max_depth(max_depth: usize) -> Self {
        Self {
            max_depth: max_depth.min(2),
        }
    }

    /// Returns the maximum split depth (`0..=2`).
    #[must_use]
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Computes the mandatory minimum leaf support `max(3, ceil(n_instances / 20))`.
    #[must_use]
    pub fn min_leaf_support(n_instances: usize) -> usize {
        3usize.max(n_instances.saturating_add(19) / 20)
    }

    /// Partitions `observations` into depth `<= 2` residual clusters ranked by score descending.
    #[must_use]
    pub fn analyze(&self, observations: &[InstanceObservation]) -> Vec<ResidualCluster> {
        if observations.is_empty() {
            return Vec::new();
        }
        let n = observations.len();
        let min_support = Self::min_leaf_support(n);
        let total_residual: f64 = observations
            .iter()
            .map(|o| non_negative_finite(o.residual_time_share))
            .sum();

        let all_indices: Vec<usize> = (0..n).collect();
        let mut leaves = Vec::new();
        self.split_node(
            observations,
            &all_indices,
            Vec::new(),
            0,
            min_support,
            &mut leaves,
        );

        let mut clusters: Vec<ResidualCluster> = leaves
            .into_iter()
            .map(|(clauses, indices)| {
                build_cluster(observations, &indices, &clauses, total_residual)
            })
            .collect();

        clusters.sort_by(|a, b| {
            cmp_f64_desc(a.score, b.score)
                .then_with(|| cmp_f64_desc(a.residual_time_share_pct, b.residual_time_share_pct))
                .then_with(|| a.predicate.cmp(&b.predicate))
        });
        clusters
    }

    fn split_node(
        &self,
        observations: &[InstanceObservation],
        indices: &[usize],
        clauses: Vec<String>,
        depth: usize,
        min_support: usize,
        leaves: &mut Vec<(Vec<String>, Vec<usize>)>,
    ) {
        if depth >= self.max_depth || indices.len() < min_support.saturating_mul(2) {
            leaves.push((clauses, indices.to_vec()));
            return;
        }

        let current_score = region_score(observations, indices);
        let Some(best) = find_best_midpoint_split(observations, indices, min_support) else {
            leaves.push((clauses, indices.to_vec()));
            return;
        };

        if best.combined_score <= current_score + EPS {
            leaves.push((clauses, indices.to_vec()));
            return;
        }

        let mut left_clauses = clauses.clone();
        left_clauses.push(format!("{} <= {:.4}", best.feature, best.threshold));
        let mut right_clauses = clauses;
        right_clauses.push(format!("{} > {:.4}", best.feature, best.threshold));

        self.split_node(
            observations,
            &best.left_indices,
            left_clauses,
            depth + 1,
            min_support,
            leaves,
        );
        self.split_node(
            observations,
            &best.right_indices,
            right_clauses,
            depth + 1,
            min_support,
            leaves,
        );
    }
}

struct BestSplit {
    feature: String,
    threshold: f64,
    combined_score: f64,
    left_indices: Vec<usize>,
    right_indices: Vec<usize>,
}

fn find_best_midpoint_split(
    observations: &[InstanceObservation],
    indices: &[usize],
    min_support: usize,
) -> Option<BestSplit> {
    let first_features = &observations[indices[0]].features;
    let mut candidate_features: Vec<&str> = first_features
        .keys()
        .map(String::as_str)
        .filter(|feat| {
            indices.iter().all(|&i| {
                observations[i]
                    .features
                    .get(*feat)
                    .is_some_and(|v| v.is_finite())
            })
        })
        .collect();
    candidate_features.sort_unstable();

    let mut best: Option<BestSplit> = None;
    for feature in candidate_features {
        let mut sorted: Vec<(f64, usize)> = indices
            .iter()
            .map(|&i| (observations[i].features[feature], i))
            .collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // Evaluate strictly interior midpoints only (bans exact-equality splits).
        for pos in min_support..=sorted.len().saturating_sub(min_support) {
            let left_val = sorted[pos - 1].0;
            let right_val = sorted[pos].0;
            if right_val <= left_val {
                continue;
            }
            let threshold = 0.5 * (left_val + right_val);
            if !(left_val < threshold && threshold < right_val) {
                continue;
            }
            let left_indices: Vec<usize> = sorted[..pos].iter().map(|&(_, idx)| idx).collect();
            let right_indices: Vec<usize> = sorted[pos..].iter().map(|&(_, idx)| idx).collect();
            let combined_score = region_score(observations, &left_indices)
                + region_score(observations, &right_indices);

            let take = match &best {
                None => true,
                Some(prev) => {
                    combined_score > prev.combined_score + EPS
                        || ((combined_score - prev.combined_score).abs() <= EPS
                            && (feature, threshold.to_bits())
                                < (prev.feature.as_str(), prev.threshold.to_bits()))
                }
            };
            if take {
                best = Some(BestSplit {
                    feature: feature.to_owned(),
                    threshold,
                    combined_score,
                    left_indices,
                    right_indices,
                });
            }
        }
    }
    best
}

fn region_score(observations: &[InstanceObservation], indices: &[usize]) -> f64 {
    if indices.is_empty() {
        return 0.0;
    }
    let mut sum_r = 0.0;
    let mut sum_c = 0.0;
    for &i in indices {
        sum_r += non_negative_finite(observations[i].residual_time_share);
        sum_c += non_negative_finite(observations[i].cost_ms);
    }
    let mean_c = sum_c / (indices.len() as f64);
    sum_r * mean_c.sqrt()
}

fn build_cluster(
    observations: &[InstanceObservation],
    indices: &[usize],
    clauses: &[String],
    total_residual: f64,
) -> ResidualCluster {
    let sum_r: f64 = indices
        .iter()
        .map(|&i| non_negative_finite(observations[i].residual_time_share))
        .sum();
    let sum_c: f64 = indices
        .iter()
        .map(|&i| non_negative_finite(observations[i].cost_ms))
        .sum();
    let mean_cost_ms = if indices.is_empty() {
        0.0
    } else {
        sum_c / (indices.len() as f64)
    };
    let score = sum_r * mean_cost_ms.sqrt();
    let residual_time_share_pct = if total_residual > EPS {
        (100.0 * sum_r / total_residual).clamp(0.0, 100.0)
    } else {
        0.0
    };

    let mut slowest: Vec<(String, f64)> = indices
        .iter()
        .map(|&i| {
            (
                observations[i].instance_id.clone(),
                non_negative_finite(observations[i].cost_ms),
            )
        })
        .collect();
    slowest.sort_by(|a, b| cmp_f64_desc(a.1, b.1).then_with(|| a.0.cmp(&b.0)));
    slowest.truncate(TOP_SLOWEST_LIMIT);

    let predicate = if clauses.is_empty() {
        "ALL".to_owned()
    } else {
        simplify_predicate_clauses(clauses)
    };

    ResidualCluster {
        predicate,
        score,
        residual_time_share_pct,
        mean_cost_ms,
        instance_count: indices.len(),
        slowest_instances: slowest,
    }
}

fn simplify_predicate_clauses(clauses: &[String]) -> String {
    let mut order: Vec<String> = Vec::new();
    let mut bounds: BTreeMap<String, (Option<f64>, Option<f64>)> = BTreeMap::new();
    let mut passthrough: Vec<String> = Vec::new();

    for clause in clauses {
        if let Some((feat, val_str)) = clause.split_once(" <= ")
            && let Ok(val) = val_str.trim().parse::<f64>()
        {
            let key = feat.trim().to_owned();
            if !bounds.contains_key(&key) {
                order.push(key.clone());
            }
            let entry = bounds.entry(key).or_insert((None, None));
            entry.1 = Some(entry.1.map_or(val, |prev| prev.min(val)));
        } else if let Some((feat, val_str)) = clause.split_once(" > ")
            && let Ok(val) = val_str.trim().parse::<f64>()
        {
            let key = feat.trim().to_owned();
            if !bounds.contains_key(&key) {
                order.push(key.clone());
            }
            let entry = bounds.entry(key).or_insert((None, None));
            entry.0 = Some(entry.0.map_or(val, |prev| prev.max(val)));
        } else {
            passthrough.push(clause.clone());
        }
    }

    let mut simplified = Vec::new();
    for feat in order {
        if let Some((lower, upper)) = bounds.get(&feat) {
            if let Some(lo) = lower {
                simplified.push(format!("{feat} > {lo:.4}"));
            }
            if let Some(hi) = upper {
                simplified.push(format!("{feat} <= {hi:.4}"));
            }
        }
    }
    simplified.extend(passthrough);
    if simplified.is_empty() {
        "ALL".to_owned()
    } else {
        simplified.join(" AND ")
    }
}

fn non_negative_finite(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

fn cmp_f64_desc(a: f64, b: f64) -> Ordering {
    b.total_cmp(&a)
}
