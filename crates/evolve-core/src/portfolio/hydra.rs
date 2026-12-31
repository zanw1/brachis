//! Hydra specialist portfolio selection using Virtual Best Solver (VBS) marginal gain,
//! monotone submodular log-speedup utility, and exact coalitional Shapley attribution.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Default upper bound on active portfolio specialists.
pub const DEFAULT_MAX_PORTFOLIO_SIZE: usize = 4;

/// Hard ceiling keeping exact `2^|P|` Shapley enumeration bounded to at most 64 subsets.
pub const MAX_PORTFOLIO_SIZE: usize = 6;

/// Default minimum relative VBS gain required to admit a new specialist.
pub const DEFAULT_MIN_VBS_GAIN_RATIO: f64 = 0.015;

/// Positive millisecond floor preventing division by zero or infinite log-speedup values.
const MIN_POSITIVE_COST_MS: f64 = 1e-6;

/// Multiplier applied to `baseline_cost_ms` when a task score is non-positive or non-finite.
const FAILED_SCORE_PENALTY_MULT: f64 = 1_000.0;

/// Strict floating-point margin required before declaring improvement or eviction.
const EPS: f64 = 1e-12;

/// One specialist candidate stored inside a [`HydraPortfolio`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortfolioMember {
    /// Stable candidate identifier (must be unique within a portfolio).
    pub candidate_id: String,
    /// Sanitized identifier slug used for generated `specialist_<slug>` wrapper symbols.
    pub slug: String,
    /// Human-readable description of the specialist strategy.
    pub label: String,
    /// Per-instance runtime cost in milliseconds (strictly lower is better).
    pub per_instance_cost_ms: BTreeMap<String, f64>,
}

/// Normalizes instance keys by stripping optional `dev:`, `syn:`, or `synth:` prefixes.
#[must_use]
pub fn canonical_instance_key(raw: &str) -> &str {
    raw.strip_prefix("dev:")
        .or_else(|| raw.strip_prefix("synth:"))
        .or_else(|| raw.strip_prefix("syn:"))
        .unwrap_or(raw)
}

impl PortfolioMember {
    /// Constructs a [`PortfolioMember`], deriving a deterministic identifier slug from `candidate_id`.
    #[must_use]
    pub fn new(
        candidate_id: impl Into<String>,
        label: impl Into<String>,
        per_instance_cost_ms: BTreeMap<String, f64>,
    ) -> Self {
        let candidate_id = candidate_id.into();
        let slug = sanitize_slug(&candidate_id);
        Self {
            candidate_id,
            slug,
            label: label.into(),
            per_instance_cost_ms,
        }
    }

    /// Returns a validated finite, strictly positive runtime cost for `instance_id`, if present
    /// (falling back to prefix-stripped matching for `dev:`/`syn:`/`synth:` alignment).
    #[must_use]
    pub fn cost_on(&self, instance_id: &str) -> Option<f64> {
        let raw = self
            .per_instance_cost_ms
            .get(instance_id)
            .copied()
            .or_else(|| {
                let target = canonical_instance_key(instance_id);
                self.per_instance_cost_ms
                    .iter()
                    .find(|(k, _)| canonical_instance_key(k) == target)
                    .map(|(_, &v)| v)
            })?;
        (raw.is_finite() && raw > 0.0).then_some(raw)
    }
}

/// Converts higher-is-better per-instance task scores into lower-is-better millisecond costs.
///
/// Positive finite scores map to `baseline_cost_ms / score`, clamped to
/// `[1e-6, baseline_cost_ms * 1000.0]`. Non-positive or non-finite scores map to the penalty cost
/// `baseline_cost_ms * 1000.0` so failed instances never masquerade as fast solves.
#[must_use]
pub fn costs_from_task_scores(
    task_scores: &BTreeMap<String, f64>,
    baseline_cost_ms: f64,
) -> BTreeMap<String, f64> {
    let scale = if baseline_cost_ms.is_finite() && baseline_cost_ms > 0.0 {
        baseline_cost_ms
    } else {
        1_000.0
    };
    let penalty = scale * FAILED_SCORE_PENALTY_MULT;
    task_scores
        .iter()
        .map(|(instance_id, &score)| {
            let cost = if score.is_finite() && score > 0.0 {
                (scale / score).clamp(MIN_POSITIVE_COST_MS, penalty)
            } else {
                penalty
            };
            (instance_id.clone(), cost)
        })
        .collect()
}

/// Configuration knobs controlling [`HydraPortfolio`] size and admission thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HydraConfig {
    /// Maximum specialists retained in the portfolio (clamped to `1..=6`).
    pub max_size: usize,
    /// Minimum relative VBS cost reduction required for candidate admission.
    pub min_vbs_gain_ratio: f64,
    /// Minimum number of instances on which a candidate must strictly beat the current VBS.
    pub min_instances: usize,
    /// Reference baseline runtime costs `c0(x)` used to compute log-speedup utility `F(S)`.
    pub baseline_costs_ms: BTreeMap<String, f64>,
}

impl Default for HydraConfig {
    fn default() -> Self {
        Self {
            max_size: DEFAULT_MAX_PORTFOLIO_SIZE,
            min_vbs_gain_ratio: DEFAULT_MIN_VBS_GAIN_RATIO,
            min_instances: 1,
            baseline_costs_ms: BTreeMap::new(),
        }
    }
}

/// Aggregate VBS, submodular utility, Shapley attribution, and residual time-share report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortfolioEvaluation {
    /// Number of instances included in the evaluation universe.
    pub instance_count: usize,
    /// Sum of Virtual Best Solver costs `sum_x min_{p in P} c(p, x)` in milliseconds.
    pub vbs_total_cost_ms: f64,
    /// Candidate ID achieving the lowest total cost across the evaluation universe on its own.
    pub single_best_member_id: Option<String>,
    /// Total cost of the single best member across the evaluation universe in milliseconds.
    pub single_best_total_cost_ms: f64,
    /// Absolute speedup gap `single_best_total_cost_ms - vbs_total_cost_ms` (clamped `>= 0`).
    pub vbs_gap_ms: f64,
    /// Relative speedup gap `vbs_gap_ms / single_best_total_cost_ms` (0 when denominator is 0).
    pub vbs_gap_ratio: f64,
    /// Monotone submodular log-speedup utility `F(P)` relative to baseline `c0`.
    pub submodular_utility: f64,
    /// Exact coalitional Shapley attribution `phi_p(P)` for every member in `P`.
    pub shapley_values: BTreeMap<String, f64>,
    /// Best achievable cost per instance across portfolio members.
    pub per_instance_vbs_ms: BTreeMap<String, f64>,
    /// Winning member candidate ID for each instance in the universe.
    pub per_instance_winner: BTreeMap<String, String>,
    /// Normalized share `c_vbs(x; P) / sum_y c_vbs(y; P)` of remaining runtime on each instance.
    pub per_instance_residual_share: BTreeMap<String, f64>,
}

/// Decision report returned by [`HydraPortfolio::try_admit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmissionOutcome {
    /// Whether the candidate was admitted into the portfolio.
    pub admitted: bool,
    /// Existing member evicted to keep `|P| <= max_size`, if replacement occurred.
    pub evicted_member_id: Option<String>,
    /// Absolute VBS marginal reduction `sum_x max(0, c_vbs(x; P) - c(cand, x))` in ms.
    pub vbs_marginal_gain_ms: f64,
    /// Relative VBS reduction `vbs_marginal_gain_ms / sum_x c_vbs(x; P)`.
    pub vbs_rel_gain_ratio: f64,
    /// Count of instances where the candidate strictly beats the pre-admission VBS.
    pub won_instances: usize,
    /// Submodular utility `F(P)` before admission attempt.
    pub utility_before: f64,
    /// Submodular utility `F(P)` after admission attempt.
    pub utility_after: f64,
    /// Concise human-readable explanation of the admission decision.
    pub reason: String,
}

/// Persistent Hydra portfolio maintaining up to `max_size <= 6` complementary specialists.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HydraPortfolio {
    max_size: usize,
    min_vbs_gain_ratio: f64,
    min_instances: usize,
    baseline_costs_ms: BTreeMap<String, f64>,
    members: Vec<PortfolioMember>,
}

impl HydraPortfolio {
    /// Creates an empty portfolio with default `max_size = 4`, `min_vbs_gain_ratio = 0.015`,
    /// and `min_instances = 1`.
    #[must_use]
    pub fn new(baseline_costs_ms: BTreeMap<String, f64>) -> Self {
        Self::with_config(HydraConfig {
            baseline_costs_ms,
            ..HydraConfig::default()
        })
    }

    /// Creates an empty portfolio from a typed [`HydraConfig`], clamping `max_size` to `1..=6`.
    #[must_use]
    pub fn with_config(config: HydraConfig) -> Self {
        let max_size = config.max_size.clamp(1, MAX_PORTFOLIO_SIZE);
        let min_vbs_gain_ratio = if config.min_vbs_gain_ratio.is_finite() {
            config.min_vbs_gain_ratio.max(0.0)
        } else {
            DEFAULT_MIN_VBS_GAIN_RATIO
        };
        let min_instances = config.min_instances.max(1);
        let baseline_costs_ms = config
            .baseline_costs_ms
            .into_iter()
            .filter(|(_, cost)| cost.is_finite() && *cost > 0.0)
            .collect();
        Self {
            max_size,
            min_vbs_gain_ratio,
            min_instances,
            baseline_costs_ms,
            members: Vec::new(),
        }
    }

    /// Maximum specialist count allowed in this portfolio (`1..=6`).
    #[must_use]
    pub fn max_size(&self) -> usize {
        self.max_size
    }

    /// Minimum relative VBS gain ratio required for admission.
    #[must_use]
    pub fn min_vbs_gain_ratio(&self) -> f64 {
        self.min_vbs_gain_ratio
    }

    /// Minimum number of instances on which a candidate must improve VBS.
    #[must_use]
    pub fn min_instances(&self) -> usize {
        self.min_instances
    }

    /// Reference baseline cost map `c0(x)` used by the submodular utility.
    #[must_use]
    pub fn baseline_costs_ms(&self) -> &BTreeMap<String, f64> {
        &self.baseline_costs_ms
    }

    /// Currently admitted specialist members.
    #[must_use]
    pub fn members(&self) -> &[PortfolioMember] {
        &self.members
    }

    /// Number of admitted specialists.
    #[must_use]
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Returns `true` when the portfolio has no admitted specialists.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Returns the sorted instance IDs covered by the baseline (or by members if baseline is empty).
    #[must_use]
    pub fn universe_instances(&self) -> Vec<String> {
        if !self.baseline_costs_ms.is_empty() {
            return self.baseline_costs_ms.keys().cloned().collect();
        }
        let mut set = BTreeSet::new();
        for member in &self.members {
            for (instance_id, &cost) in &member.per_instance_cost_ms {
                if cost.is_finite() && cost > 0.0 {
                    set.insert(instance_id.clone());
                }
            }
        }
        set.into_iter().collect()
    }

    /// Computes `c_vbs(x; P) = min_{p in P} c(p, x)`, falling back to baseline `c0(x)` if uncovered.
    #[must_use]
    pub fn vbs_cost_on(&self, instance_id: &str) -> Option<f64> {
        let best_member = self
            .members
            .iter()
            .filter_map(|m| m.cost_on(instance_id))
            .fold(f64::INFINITY, f64::min);
        if best_member.is_finite() {
            return Some(best_member);
        }
        self.baseline_costs_ms
            .get(instance_id)
            .copied()
            .filter(|c| c.is_finite() && *c > 0.0)
    }

    /// Computes `(abs_gain_ms, rel_gain_ratio, won_instances)` for `candidate` against the current VBS.
    #[must_use]
    pub fn marginal_vbs_gain(&self, candidate: &PortfolioMember) -> (f64, f64, usize) {
        let mut vbs_total = 0.0;
        let mut abs_gain = 0.0;
        let mut won_instances = 0usize;

        for instance_id in self.universe_instances() {
            let Some(vbs_x) = self.vbs_cost_on(&instance_id) else {
                continue;
            };
            vbs_total += vbs_x;
            if let Some(cand_x) = candidate.cost_on(&instance_id) {
                let gain_x = (vbs_x - cand_x).max(0.0);
                if gain_x > EPS {
                    abs_gain += gain_x;
                    won_instances += 1;
                }
            }
        }

        let rel_gain = if vbs_total > EPS {
            abs_gain / vbs_total
        } else {
            0.0
        };
        (abs_gain, rel_gain, won_instances)
    }

    /// Evaluates `F(S) = sum_x max_{p in S} ln(c0(x) / min(c(p, x), c0(x)))` for a member bitmask.
    #[must_use]
    pub fn submodular_utility_of_subset(&self, subset_mask: usize) -> f64 {
        submodular_utility_for_slice(&self.baseline_costs_ms, &self.members, subset_mask)
    }

    /// Evaluates `F(P)` across all currently admitted members.
    #[must_use]
    pub fn submodular_utility(&self) -> f64 {
        let all_mask = (1usize << self.members.len()).saturating_sub(1);
        self.submodular_utility_of_subset(all_mask)
    }

    /// Computes exact coalitional Shapley values `phi_p(P)` over all `2^|P| <= 64` subsets.
    #[must_use]
    pub fn shapley_values(&self) -> BTreeMap<String, f64> {
        exact_shapley_for_slice(&self.baseline_costs_ms, &self.members)
    }

    /// Produces a full evaluation report covering VBS, single-best gap, `F(P)`, Shapley values,
    /// per-instance winners, and normalized residual time shares.
    #[must_use]
    pub fn evaluate(&self) -> PortfolioEvaluation {
        let instances = self.universe_instances();
        let mut per_instance_vbs_ms = BTreeMap::new();
        let mut per_instance_winner = BTreeMap::new();
        let mut vbs_total_cost_ms = 0.0;

        for instance_id in &instances {
            let mut best_cost = f64::INFINITY;
            let mut winner: Option<&str> = None;
            for member in &self.members {
                if let Some(cost) = member.cost_on(instance_id)
                    && (cost + EPS < best_cost
                        || ((cost - best_cost).abs() <= EPS
                            && winner.is_none_or(|w| member.candidate_id.as_str() < w)))
                {
                    best_cost = cost;
                    winner = Some(member.candidate_id.as_str());
                }
            }
            if !best_cost.is_finite()
                && let Some(&base_cost) = self.baseline_costs_ms.get(instance_id)
            {
                best_cost = base_cost;
            }
            if best_cost.is_finite() {
                vbs_total_cost_ms += best_cost;
                per_instance_vbs_ms.insert(instance_id.clone(), best_cost);
                if let Some(winner_id) = winner {
                    per_instance_winner.insert(instance_id.clone(), winner_id.to_owned());
                }
            }
        }

        let mut single_best_member_id = None;
        let mut single_best_total_cost_ms = f64::INFINITY;
        for member in &self.members {
            let mut total = 0.0;
            for instance_id in &instances {
                let fallback = self.baseline_costs_ms.get(instance_id).copied();
                let cost = member
                    .cost_on(instance_id)
                    .or(fallback)
                    .unwrap_or(f64::INFINITY);
                total += cost;
            }
            if total.is_finite()
                && (total + EPS < single_best_total_cost_ms
                    || ((total - single_best_total_cost_ms).abs() <= EPS
                        && single_best_member_id
                            .as_deref()
                            .is_none_or(|id| member.candidate_id.as_str() < id)))
            {
                single_best_total_cost_ms = total;
                single_best_member_id = Some(member.candidate_id.clone());
            }
        }
        if !single_best_total_cost_ms.is_finite() {
            single_best_total_cost_ms = vbs_total_cost_ms;
        }

        let vbs_gap_ms = (single_best_total_cost_ms - vbs_total_cost_ms).max(0.0);
        let vbs_gap_ratio = if single_best_total_cost_ms > EPS {
            vbs_gap_ms / single_best_total_cost_ms
        } else {
            0.0
        };

        let per_instance_residual_share = per_instance_vbs_ms
            .iter()
            .map(|(instance_id, &cost)| {
                let share = if vbs_total_cost_ms > EPS {
                    cost / vbs_total_cost_ms
                } else {
                    0.0
                };
                (instance_id.clone(), share)
            })
            .collect();

        PortfolioEvaluation {
            instance_count: per_instance_vbs_ms.len(),
            vbs_total_cost_ms,
            single_best_member_id,
            single_best_total_cost_ms,
            vbs_gap_ms,
            vbs_gap_ratio,
            submodular_utility: self.submodular_utility(),
            shapley_values: self.shapley_values(),
            per_instance_vbs_ms,
            per_instance_winner,
            per_instance_residual_share,
        }
    }

    /// Evaluates `candidate` against VBS gain and size constraints and updates the portfolio if admitted.
    ///
    /// When admitting into a full portfolio (`|P| == max_size`), the existing member with the
    /// smallest marginal submodular loss (tie-broken by smallest Shapley value, then `candidate_id`)
    /// is evicted only if total `F(P)` strictly improves.
    pub fn try_admit(&mut self, mut candidate: PortfolioMember) -> AdmissionOutcome {
        let utility_before = self.submodular_utility();
        if self
            .members
            .iter()
            .any(|m| m.candidate_id == candidate.candidate_id)
        {
            return AdmissionOutcome {
                admitted: false,
                evicted_member_id: None,
                vbs_marginal_gain_ms: 0.0,
                vbs_rel_gain_ratio: 0.0,
                won_instances: 0,
                utility_before,
                utility_after: utility_before,
                reason: format!(
                    "candidate {} already present in portfolio",
                    candidate.candidate_id
                ),
            };
        }

        let has_valid_cost = candidate
            .per_instance_cost_ms
            .values()
            .any(|c| c.is_finite() && *c > 0.0);
        if !has_valid_cost {
            return AdmissionOutcome {
                admitted: false,
                evicted_member_id: None,
                vbs_marginal_gain_ms: 0.0,
                vbs_rel_gain_ratio: 0.0,
                won_instances: 0,
                utility_before,
                utility_after: utility_before,
                reason: "candidate has no finite positive instance costs".to_owned(),
            };
        }

        let (abs_gain, rel_gain, won_instances) = self.marginal_vbs_gain(&candidate);
        if self.members.is_empty() {
            if self.baseline_costs_ms.is_empty() {
                // Anchor initial single-member baseline at 1.25x its cost so initial Shapley reflects
                // positive baseline credit instead of collapsing to ln(1.0) = 0.0.
                self.baseline_costs_ms = candidate
                    .per_instance_cost_ms
                    .iter()
                    .filter(|(_, c)| c.is_finite() && **c > 0.0)
                    .map(|(k, &v)| (k.clone(), v * 1.25))
                    .collect();
            }
            self.ensure_unique_member_slug(&mut candidate);
            self.members.push(candidate);
            let utility_after = self.submodular_utility();
            return AdmissionOutcome {
                admitted: true,
                evicted_member_id: None,
                vbs_marginal_gain_ms: abs_gain,
                vbs_rel_gain_ratio: rel_gain,
                won_instances,
                utility_before,
                utility_after,
                reason: "admitted as initial portfolio specialist".to_owned(),
            };
        }

        if rel_gain + EPS < self.min_vbs_gain_ratio || won_instances < self.min_instances {
            return AdmissionOutcome {
                admitted: false,
                evicted_member_id: None,
                vbs_marginal_gain_ms: abs_gain,
                vbs_rel_gain_ratio: rel_gain,
                won_instances,
                utility_before,
                utility_after: utility_before,
                reason: format!(
                    "rejected: rel_gain={rel_gain:.5} (min={:.5}), won_instances={won_instances} (min={})",
                    self.min_vbs_gain_ratio, self.min_instances
                ),
            };
        }

        if self.members.len() < self.max_size {
            self.ensure_unique_member_slug(&mut candidate);
            self.members.push(candidate);
            let utility_after = self.submodular_utility();
            return AdmissionOutcome {
                admitted: true,
                evicted_member_id: None,
                vbs_marginal_gain_ms: abs_gain,
                vbs_rel_gain_ratio: rel_gain,
                won_instances,
                utility_before,
                utility_after,
                reason: format!(
                    "admitted with rel_gain={rel_gain:.5} across {won_instances} instance(s)"
                ),
            };
        }

        // Portfolio is full: form expanded set `P' = P U {cand}` (size <= 7, so 2^7 <= 128 subsets)
        // and evict the existing member minimizing marginal submodular loss (tie-break Shapley).
        let mut expanded = self.members.clone();
        expanded.push(candidate.clone());
        let expanded_mask = (1usize << expanded.len()) - 1;
        let expanded_utility =
            submodular_utility_for_slice(&self.baseline_costs_ms, &expanded, expanded_mask);
        let expanded_shapley = exact_shapley_for_slice(&self.baseline_costs_ms, &expanded);

        let mut best_evict: Option<(usize, f64, f64, f64)> = None;
        for idx in 0..self.members.len() {
            let without_mask = expanded_mask & !(1usize << idx);
            let utility_without =
                submodular_utility_for_slice(&self.baseline_costs_ms, &expanded, without_mask);
            let marginal_loss = expanded_utility - utility_without;
            let phi = expanded_shapley
                .get(&expanded[idx].candidate_id)
                .copied()
                .unwrap_or(0.0);
            let replace = match best_evict {
                None => true,
                Some((best_idx, best_loss, best_phi, _)) => {
                    marginal_loss + EPS < best_loss
                        || ((marginal_loss - best_loss).abs() <= EPS && phi + EPS < best_phi)
                        || ((marginal_loss - best_loss).abs() <= EPS
                            && (phi - best_phi).abs() <= EPS
                            && expanded[idx].candidate_id < expanded[best_idx].candidate_id)
                }
            };
            if replace {
                best_evict = Some((idx, marginal_loss, phi, utility_without));
            }
        }

        if let Some((evict_idx, _, _, utility_after)) = best_evict
            && utility_after > utility_before + EPS
        {
            let evicted = self.members.remove(evict_idx);
            self.ensure_unique_member_slug(&mut candidate);
            self.members.push(candidate);
            return AdmissionOutcome {
                admitted: true,
                evicted_member_id: Some(evicted.candidate_id),
                vbs_marginal_gain_ms: abs_gain,
                vbs_rel_gain_ratio: rel_gain,
                won_instances,
                utility_before,
                utility_after,
                reason: format!(
                    "admitted with replacement; F(P) improved {:.6} -> {:.6}",
                    utility_before, utility_after
                ),
            };
        }

        AdmissionOutcome {
            admitted: false,
            evicted_member_id: None,
            vbs_marginal_gain_ms: abs_gain,
            vbs_rel_gain_ratio: rel_gain,
            won_instances,
            utility_before,
            utility_after: utility_before,
            reason: format!(
                "portfolio full and no single eviction strictly improves F(P)={utility_before:.6}"
            ),
        }
    }

    /// Unconditionally inserts or refreshes a promoted global champion in the portfolio,
    /// expanding `baseline_costs_ms` for any newly observed positive instances so a global
    /// champion is never rejected for small marginal VBS deltas.
    pub fn upsert_champion(&mut self, mut champion: PortfolioMember) -> AdmissionOutcome {
        let utility_before = self.submodular_utility();
        let valid_costs: BTreeMap<String, f64> = champion
            .per_instance_cost_ms
            .iter()
            .filter(|(_, c)| c.is_finite() && **c > 0.0)
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        if valid_costs.is_empty() {
            return AdmissionOutcome {
                admitted: false,
                evicted_member_id: None,
                vbs_marginal_gain_ms: 0.0,
                vbs_rel_gain_ratio: 0.0,
                won_instances: 0,
                utility_before,
                utility_after: utility_before,
                reason: "champion has no finite positive instance costs".to_owned(),
            };
        }
        for (inst_id, cost) in &valid_costs {
            self.baseline_costs_ms
                .entry(inst_id.clone())
                .or_insert(*cost);
        }
        let (abs_gain, rel_gain, won_instances) = self.marginal_vbs_gain(&champion);

        if let Some(existing) = self
            .members
            .iter_mut()
            .find(|m| m.candidate_id == champion.candidate_id)
        {
            *existing = champion;
            let utility_after = self.submodular_utility();
            return AdmissionOutcome {
                admitted: true,
                evicted_member_id: None,
                vbs_marginal_gain_ms: abs_gain,
                vbs_rel_gain_ratio: rel_gain,
                won_instances,
                utility_before,
                utility_after,
                reason: "updated existing champion in portfolio".to_owned(),
            };
        }

        if self.members.len() < self.max_size {
            self.ensure_unique_member_slug(&mut champion);
            self.members.push(champion);
            let utility_after = self.submodular_utility();
            return AdmissionOutcome {
                admitted: true,
                evicted_member_id: None,
                vbs_marginal_gain_ms: abs_gain,
                vbs_rel_gain_ratio: rel_gain,
                won_instances,
                utility_before,
                utility_after,
                reason: "admitted global champion into portfolio".to_owned(),
            };
        }

        // Portfolio is full: evict the existing member with smallest marginal submodular loss
        // (tie-broken by Shapley value, then candidate_id) so the global champion is always retained.
        let mut expanded = self.members.clone();
        expanded.push(champion.clone());
        let expanded_mask = (1usize << expanded.len()) - 1;
        let expanded_utility =
            submodular_utility_for_slice(&self.baseline_costs_ms, &expanded, expanded_mask);
        let expanded_shapley = exact_shapley_for_slice(&self.baseline_costs_ms, &expanded);

        let mut best_evict: Option<(usize, f64, f64)> = None;
        for idx in 0..self.members.len() {
            let without_mask = expanded_mask & !(1usize << idx);
            let utility_without =
                submodular_utility_for_slice(&self.baseline_costs_ms, &expanded, without_mask);
            let marginal_loss = expanded_utility - utility_without;
            let phi = expanded_shapley
                .get(&expanded[idx].candidate_id)
                .copied()
                .unwrap_or(0.0);
            let replace = match best_evict {
                None => true,
                Some((best_idx, best_loss, best_phi)) => {
                    marginal_loss + EPS < best_loss
                        || ((marginal_loss - best_loss).abs() <= EPS && phi + EPS < best_phi)
                        || ((marginal_loss - best_loss).abs() <= EPS
                            && (phi - best_phi).abs() <= EPS
                            && expanded[idx].candidate_id < expanded[best_idx].candidate_id)
                }
            };
            if replace {
                best_evict = Some((idx, marginal_loss, phi));
            }
        }
        let evict_idx = best_evict.map_or(0, |(idx, _, _)| idx);
        let evicted = self.members.remove(evict_idx);
        self.ensure_unique_member_slug(&mut champion);
        self.members.push(champion);
        let utility_after = self.submodular_utility();
        AdmissionOutcome {
            admitted: true,
            evicted_member_id: Some(evicted.candidate_id),
            vbs_marginal_gain_ms: abs_gain,
            vbs_rel_gain_ratio: rel_gain,
            won_instances,
            utility_before,
            utility_after,
            reason: format!(
                "admitted global champion with eviction; F(P) {:.6} -> {:.6}",
                utility_before, utility_after
            ),
        }
    }

    /// Admits an explicit caller-supplied member, expanding `baseline_costs_ms` across any
    /// newly observed instance keys so ad-hoc custom portfolios never drop members on key mismatch.
    pub fn admit_explicit(&mut self, mut candidate: PortfolioMember) -> AdmissionOutcome {
        let utility_before = self.submodular_utility();
        let valid_costs: BTreeMap<String, f64> = candidate
            .per_instance_cost_ms
            .iter()
            .filter(|(_, c)| c.is_finite() && **c > 0.0)
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        if valid_costs.is_empty() {
            return AdmissionOutcome {
                admitted: false,
                evicted_member_id: None,
                vbs_marginal_gain_ms: 0.0,
                vbs_rel_gain_ratio: 0.0,
                won_instances: 0,
                utility_before,
                utility_after: utility_before,
                reason: "explicit member has no finite positive instance costs".to_owned(),
            };
        }
        for (inst_id, cost) in &valid_costs {
            self.baseline_costs_ms
                .entry(inst_id.clone())
                .or_insert(*cost);
        }
        if let Some(existing) = self
            .members
            .iter_mut()
            .find(|m| m.candidate_id == candidate.candidate_id)
        {
            *existing = candidate;
            let utility_after = self.submodular_utility();
            return AdmissionOutcome {
                admitted: true,
                evicted_member_id: None,
                vbs_marginal_gain_ms: 0.0,
                vbs_rel_gain_ratio: 0.0,
                won_instances: 0,
                utility_before,
                utility_after,
                reason: "updated existing explicit portfolio member".to_owned(),
            };
        }
        let (abs_gain, rel_gain, won_instances) = self.marginal_vbs_gain(&candidate);
        if self.members.len() < self.max_size {
            self.ensure_unique_member_slug(&mut candidate);
            self.members.push(candidate);
            let utility_after = self.submodular_utility();
            return AdmissionOutcome {
                admitted: true,
                evicted_member_id: None,
                vbs_marginal_gain_ms: abs_gain,
                vbs_rel_gain_ratio: rel_gain,
                won_instances,
                utility_before,
                utility_after,
                reason: "admitted explicit portfolio member".to_owned(),
            };
        }
        self.try_admit(candidate)
    }

    fn ensure_unique_member_slug(&self, member: &mut PortfolioMember) {
        let mut slugs: Vec<String> = self.members.iter().map(|m| m.slug.clone()).collect();
        slugs.push(member.slug.clone());
        deduplicate_slug_strings(&mut slugs);
        if let Some(unique) = slugs.pop() {
            member.slug = unique;
        }
    }
}

fn submodular_utility_for_slice(
    baseline_costs_ms: &BTreeMap<String, f64>,
    members: &[PortfolioMember],
    subset_mask: usize,
) -> f64 {
    if subset_mask == 0 || members.is_empty() || baseline_costs_ms.is_empty() {
        return 0.0;
    }
    let mut total = 0.0;
    for (instance_id, &base_cost) in baseline_costs_ms {
        if !base_cost.is_finite() || base_cost <= 0.0 {
            continue;
        }
        let mut best_log_speedup = 0.0_f64;
        for (idx, member) in members.iter().enumerate() {
            if (subset_mask & (1usize << idx)) == 0 {
                continue;
            }
            if let Some(member_cost) = member.cost_on(instance_id) {
                let effective = member_cost.min(base_cost).max(MIN_POSITIVE_COST_MS);
                let gain = (base_cost / effective).ln();
                if gain > best_log_speedup {
                    best_log_speedup = gain;
                }
            }
        }
        total += best_log_speedup;
    }
    total
}

fn exact_shapley_for_slice(
    baseline_costs_ms: &BTreeMap<String, f64>,
    members: &[PortfolioMember],
) -> BTreeMap<String, f64> {
    let n = members.len();
    let mut result = BTreeMap::new();
    if n == 0 {
        return result;
    }
    // `n` is bounded by MAX_PORTFOLIO_SIZE + 1 (<= 7) during eviction evaluation.
    debug_assert!(n <= MAX_PORTFOLIO_SIZE + 1);
    let total_subsets = 1usize << n;
    let mut values = Vec::with_capacity(total_subsets);
    for mask in 0..total_subsets {
        values.push(submodular_utility_for_slice(
            baseline_costs_ms,
            members,
            mask,
        ));
    }

    let mut fact = vec![1.0_f64; n + 1];
    for i in 1..=n {
        fact[i] = fact[i - 1] * (i as f64);
    }

    for (player, member) in members.iter().enumerate() {
        let bit = 1usize << player;
        let mut phi = 0.0;
        for mask in 0..total_subsets {
            if (mask & bit) != 0 {
                continue;
            }
            let k = mask.count_ones() as usize;
            let weight = (fact[k] * fact[n - k - 1]) / fact[n];
            phi += weight * (values[mask | bit] - values[mask]);
        }
        result.insert(member.candidate_id.clone(), phi);
    }
    result
}

/// Deduplicates colliding sanitized slugs deterministically (`cand_a`, `cand_a_1`, `cand_a_2`, ...).
pub(crate) fn deduplicate_slug_strings(slugs: &mut [String]) {
    let mut used = std::collections::BTreeSet::new();
    for slug in slugs.iter_mut() {
        let base = if slug.is_empty() {
            "default".to_owned()
        } else {
            slug.clone()
        };
        if used.insert(base.clone()) {
            *slug = base;
            continue;
        }
        let mut suffix = 1usize;
        loop {
            let candidate = format!("{base}_{suffix}");
            if used.insert(candidate.clone()) {
                *slug = candidate;
                break;
            }
            suffix += 1;
        }
    }
}

/// Sanitizes an arbitrary identifier into a lowercase ASCII identifier slug.
pub(crate) fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_sep = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep {
            out.push('_');
            prev_sep = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        return "default".to_owned();
    }
    if out.as_bytes()[0].is_ascii_digit() {
        out.insert_str(0, "s_");
    }
    out
}
