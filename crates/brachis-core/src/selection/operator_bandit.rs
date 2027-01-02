//! Online per-[`IslandRole`] variation operator credit assignment (`OperatorBandit`).
//!
//! Combines exponentially decayed UCB reward tracking with ShinkaEvolve outcome-decayed
//! reliability and a hard recovery probe floor (`>= 0.05`) so temporarily underperforming
//! operators remain recoverable across regime shifts.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::config::Preset;
use crate::governor::{IslandRole, ProblemRegime};
use crate::model::VariationOpKind;

/// SQLite `bandit_states` key used to persist [`OperatorBandit`] across restarts.
pub const OPERATOR_BANDIT_STATE_KEY: &str = "operator_bandit";

/// Hard minimum sampling probability floor ensuring no operator permanently dies.
pub const RECOVERY_PROBE_FLOOR: f64 = 0.05;

/// Default exponential decay factor for operator rewards and effective pull counts.
const DEFAULT_DECAY: f64 = 0.85;
/// Default UCB exploration coefficient.
const DEFAULT_UCB_C: f64 = 1.2;
/// Default ShinkaEvolve outcome-decayed reliability memory horizon `M`.
const DEFAULT_FAILURE_MEMORY: f64 = 10.0;
/// Forgiveness multiplier applied to remembered failures on checkpoint reload.
const RELOAD_FAILURE_FORGIVE: f64 = 0.5;

/// Six-operator exploration/recombination/refinement rotation used by `Preset::Breakthrough`.
pub const BREAKTHROUGH_OPERATORS: [VariationOpKind; 6] = [
    VariationOpKind::E1Explore,
    VariationOpKind::Crossover,
    VariationOpKind::GepaMerge,
    VariationOpKind::M1Modify,
    VariationOpKind::Diff,
    VariationOpKind::M3Simplify,
];

/// Per-operator decayed UCB and reliability counters scoped to one [`IslandRole`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OperatorArmStats {
    pub raw_pulls: u64,
    pub decayed_reward: f64,
    pub decayed_pulls: f64,
    pub recent_delivered: f64,
    pub recent_failed: f64,
    pub total_failures: u64,
    pub last_relative_reward: f64,
}

impl Default for OperatorArmStats {
    fn default() -> Self {
        Self {
            raw_pulls: 0,
            decayed_reward: 0.0,
            decayed_pulls: 0.0,
            recent_delivered: 0.0,
            recent_failed: 0.0,
            total_failures: 0,
            last_relative_reward: 0.0,
        }
    }
}

/// Pluggable single-path bandit policy trait decoupling operator credit assignment
/// from island scheduling and supernet routing (single-run isolated, honest rejection/repeat denominator).
pub trait OperatorBanditPolicy: Send + Sync {
    /// Returns normalized sampling weights across `candidates` for `role`.
    fn policy_sampling_weights(
        &self,
        role: IslandRole,
        candidates: &[VariationOpKind],
        prior_weights: Option<&BTreeMap<VariationOpKind, f64>>,
    ) -> BTreeMap<VariationOpKind, f64>;

    /// Updates credit from a valid measured evaluation outcome.
    fn policy_record_valid(
        &mut self,
        role: IslandRole,
        op: VariationOpKind,
        score: f64,
        parent_score: Option<f64>,
    ) -> f64;

    /// Updates the denominator honestly for a failed, rejected, or repeated candidate.
    fn policy_record_failure_or_repeat(&mut self, role: IslandRole, op: VariationOpKind);
}

/// Online per-[`IslandRole`] variation operator credit assignment bandit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OperatorBandit {
    decay: f64,
    ucb_c: f64,
    failure_memory: f64,
    probe_floor: f64,
    total_updates: u64,
    roles: BTreeMap<IslandRole, BTreeMap<VariationOpKind, OperatorArmStats>>,
}

impl Default for OperatorBandit {
    fn default() -> Self {
        Self::new()
    }
}

impl OperatorBandit {
    /// Creates a fresh [`OperatorBandit`] with Shinka-inspired defaults and `0.05` probe floor.
    #[must_use]
    pub fn new() -> Self {
        Self {
            decay: DEFAULT_DECAY,
            ucb_c: DEFAULT_UCB_C,
            failure_memory: DEFAULT_FAILURE_MEMORY,
            probe_floor: RECOVERY_PROBE_FLOOR,
            total_updates: 0,
            roles: BTreeMap::new(),
        }
    }

    /// Creates a customized [`OperatorBandit`], enforcing `probe_floor >= 0.05`.
    #[must_use]
    pub fn with_params(decay: f64, ucb_c: f64, failure_memory: f64, probe_floor: f64) -> Self {
        Self {
            decay: if decay.is_finite() {
                decay.clamp(0.1, 0.999)
            } else {
                DEFAULT_DECAY
            },
            ucb_c: if ucb_c.is_finite() {
                ucb_c.max(0.0)
            } else {
                DEFAULT_UCB_C
            },
            failure_memory: if failure_memory.is_finite() && failure_memory >= 1.0 {
                failure_memory
            } else {
                DEFAULT_FAILURE_MEMORY
            },
            probe_floor: if probe_floor.is_finite() {
                probe_floor.clamp(RECOVERY_PROBE_FLOOR, 0.25)
            } else {
                RECOVERY_PROBE_FLOOR
            },
            total_updates: 0,
            roles: BTreeMap::new(),
        }
    }

    /// Returns the enforced minimum recovery probe probability floor (`>= 0.05`).
    #[must_use]
    pub const fn probe_floor(&self) -> f64 {
        self.probe_floor
    }

    /// Returns total recorded credit-assignment updates across all roles.
    #[must_use]
    pub const fn total_updates(&self) -> u64 {
        self.total_updates
    }

    /// Returns per-role operator arm statistics for inspection and diagnostics.
    #[must_use]
    pub fn role_stats(
        &self,
        role: IslandRole,
    ) -> Option<&BTreeMap<VariationOpKind, OperatorArmStats>> {
        self.roles.get(&role)
    }

    /// Computes normalized relative-to-parent reward `(score - parent_score) / max(|parent_score|, 1.0)`.
    #[must_use]
    pub fn relative_reward(score: f64, parent_score: Option<f64>) -> f64 {
        if !score.is_finite() {
            return 0.0;
        }
        match parent_score.filter(|p| p.is_finite()) {
            Some(parent) => (score - parent) / parent.abs().max(1.0),
            None => 0.0,
        }
    }

    /// Records a valid non-migrant, non-pregate evaluation outcome and returns the relative reward.
    pub fn record_valid_outcome(
        &mut self,
        role: IslandRole,
        op: VariationOpKind,
        score: f64,
        parent_score: Option<f64>,
    ) -> f64 {
        if !score.is_finite() {
            return 0.0;
        }
        let rel = Self::relative_reward(score, parent_score);
        // Smooth bounded utility in [0.0, 2.0] preserving both direction and gain magnitude:
        // zero change -> 0.50, positive improvements -> (0.50, 2.0], regressions -> [0.0, 0.50).
        let bounded = rel.clamp(-2.0, 4.0);
        let signal = if bounded >= 0.0 {
            0.5 + 1.5 * (bounded / (1.0 + bounded))
        } else {
            0.5 / (1.0 + (-bounded))
        };

        let arm = self.roles.entry(role).or_default().entry(op).or_default();
        arm.raw_pulls = arm.raw_pulls.saturating_add(1);
        arm.decayed_pulls = self.decay * arm.decayed_pulls + 1.0;
        arm.decayed_reward = self.decay * arm.decayed_reward + signal;
        arm.last_relative_reward = rel;

        let keep = 1.0 - 1.0 / self.failure_memory;
        arm.recent_delivered *= keep;
        arm.recent_failed *= keep;
        // Treat non-regressing valid evaluations (within 2% noise band) as reliable deliveries;
        // severe regressions count softly against operator reliability.
        if rel >= -0.02 {
            arm.recent_delivered += 1.0;
        } else {
            arm.recent_failed += 1.0;
        }
        self.total_updates = self.total_updates.saturating_add(1);
        rel
    }

    /// Records a failed/invalid evaluation for `(role, op)` using outcome-triggered decay.
    pub fn record_failed_outcome(&mut self, role: IslandRole, op: VariationOpKind) {
        let arm = self.roles.entry(role).or_default().entry(op).or_default();
        arm.raw_pulls = arm.raw_pulls.saturating_add(1);
        arm.decayed_pulls = self.decay * arm.decayed_pulls + 1.0;
        arm.decayed_reward *= self.decay;
        arm.last_relative_reward = -1.0;

        let keep = 1.0 - 1.0 / self.failure_memory;
        arm.recent_delivered *= keep;
        arm.recent_failed = arm.recent_failed * keep + 1.0;
        arm.total_failures = arm.total_failures.saturating_add(1);
        self.total_updates = self.total_updates.saturating_add(1);
    }

    /// Forgives half of remembered failures on checkpoint reload (matching ShinkaEvolve).
    pub fn forgive_on_load(&mut self) {
        let half_limit = self.failure_memory / 2.0;
        for arms in self.roles.values_mut() {
            for arm in arms.values_mut() {
                if !arm.recent_delivered.is_finite()
                    || !arm.recent_failed.is_finite()
                    || arm.recent_delivered < 0.0
                    || arm.recent_failed < 0.0
                {
                    arm.recent_delivered = 0.0;
                    arm.recent_failed = 0.0;
                    continue;
                }
                let half_total = 0.5 * (arm.recent_delivered + arm.recent_failed);
                if half_total > half_limit * (1.0 + 1e-9) {
                    let scale = half_limit / half_total.max(0.5);
                    arm.recent_delivered *= scale;
                    arm.recent_failed *= scale;
                }
                arm.recent_failed *= RELOAD_FAILURE_FORGIVE;
            }
        }
    }

    /// Computes smoothed ShinkaEvolve reliability in `(0.0, 1.0]` for `(role, op)`.
    #[must_use]
    pub fn arm_reliability(&self, role: IslandRole, op: VariationOpKind) -> f64 {
        let Some(arm) = self.roles.get(&role).and_then(|m| m.get(&op)) else {
            return 1.0;
        };
        let obs = (arm.recent_delivered + arm.recent_failed).max(0.0);
        let assumed = (1.0 - obs / self.failure_memory).clamp(0.0, 1.0);
        let del = assumed + arm.recent_delivered.max(0.0);
        let denom = del + arm.recent_failed.max(0.0);
        if denom > 0.0 {
            (del / denom).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// Returns the candidate operator pool for `(preset, role, regime)`.
    #[must_use]
    pub fn candidate_ops_for_preset(
        preset: Preset,
        role: IslandRole,
        regime: ProblemRegime,
        role_specialized: bool,
    ) -> Vec<VariationOpKind> {
        if preset == Preset::Breakthrough {
            return BREAKTHROUGH_OPERATORS.to_vec();
        }
        let base = if role_specialized {
            role.role_operator_weights(regime)
        } else {
            regime.default_operator_weights()
        };
        let ops: Vec<VariationOpKind> = base.keys().copied().collect();
        if ops.is_empty() {
            vec![
                VariationOpKind::Diff,
                VariationOpKind::E1Explore,
                VariationOpKind::M1Modify,
                VariationOpKind::M3Simplify,
            ]
        } else {
            ops
        }
    }

    /// Computes normalized sampling weights over `candidates` for `role`, combining decayed UCB,
    /// ShinkaEvolve reliability redistribution, and the hard `>= 0.05` recovery probe floor.
    #[must_use]
    pub fn sampling_weights(
        &self,
        role: IslandRole,
        candidates: &[VariationOpKind],
        prior_weights: Option<&BTreeMap<VariationOpKind, f64>>,
    ) -> BTreeMap<VariationOpKind, f64> {
        if candidates.is_empty() {
            return BTreeMap::new();
        }
        // Deduplicate while preserving deterministic ordering.
        let mut ops: Vec<VariationOpKind> = Vec::with_capacity(candidates.len());
        for &op in candidates {
            if !ops.contains(&op) {
                ops.push(op);
            }
        }
        let n = ops.len();
        if n == 1 {
            return BTreeMap::from([(ops[0], 1.0)]);
        }

        let role_map = self.roles.get(&role);
        let total_role_pulls: u64 = ops
            .iter()
            .filter_map(|op| role_map.and_then(|m| m.get(op)))
            .map(|a| a.raw_pulls)
            .sum();

        // 1. Compute decayed UCB scores per operator.
        let mut ucb_scores = Vec::with_capacity(n);
        let mut max_seen_ucb = 0.5_f64;
        for &op in &ops {
            if let Some(arm) = role_map.and_then(|m| m.get(&op))
                && arm.raw_pulls > 0
                && arm.decayed_pulls > 0.0
            {
                let mean = arm.decayed_reward / arm.decayed_pulls;
                let ln_n = ((total_role_pulls as f64) + 1.0).ln().max(0.0);
                let ucb = mean + self.ucb_c * (ln_n / arm.raw_pulls as f64).sqrt();
                max_seen_ucb = max_seen_ucb.max(ucb);
                ucb_scores.push(Some(ucb));
            } else {
                ucb_scores.push(None);
            }
        }

        // Unseen arms receive a gentle exploratory boost without suppressing proven winners.
        let unseen_boost = if total_role_pulls == 0 {
            1.0
        } else {
            max_seen_ucb + 0.15
        };
        let resolved_scores: Vec<f64> = ucb_scores
            .into_iter()
            .map(|opt| opt.unwrap_or(unseen_boost))
            .collect();

        // 2. Convert UCB scores to base probabilities blended with optional prior weights.
        let max_s = resolved_scores
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let temp = 0.50_f64;
        let mut base_probs: Vec<f64> = resolved_scores
            .iter()
            .map(|&s| ((s - max_s) / temp).clamp(-30.0, 0.0).exp())
            .collect();
        let sum_exp: f64 = base_probs.iter().sum();
        if sum_exp > 0.0 && sum_exp.is_finite() {
            for p in &mut base_probs {
                *p /= sum_exp;
            }
        } else {
            base_probs.fill(1.0 / n as f64);
        }

        if let Some(priors) = prior_weights {
            let prior_vec: Vec<f64> = ops
                .iter()
                .map(|op| {
                    priors
                        .get(op)
                        .copied()
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or(1.0 / n as f64)
                })
                .collect();
            let psum: f64 = prior_vec.iter().sum();
            if psum > 0.0 && psum.is_finite() {
                // Fade prior smoothly as empirical pulls accumulate.
                let prior_blend = (3.0 / (total_role_pulls as f64 + 3.0)).clamp(0.10, 0.65);
                for (p, pr) in base_probs.iter_mut().zip(prior_vec) {
                    *p = (1.0 - prior_blend) * *p + prior_blend * (pr / psum);
                }
            }
        }

        // 3. Apply ShinkaEvolve relative reliability weighting + probe share.
        let rels: Vec<f64> = ops
            .iter()
            .map(|&op| self.arm_reliability(role, op))
            .collect();
        let weighted = apply_reliability_and_probe_floor(
            &base_probs,
            &rels,
            self.failure_memory,
            self.probe_floor,
        );

        ops.into_iter().zip(weighted).collect()
    }

    /// Deterministically picks one operator from [`Self::sampling_weights`] using `rng_u in [0, 1)`.
    #[must_use]
    pub fn select_operator(
        &self,
        role: IslandRole,
        candidates: &[VariationOpKind],
        prior_weights: Option<&BTreeMap<VariationOpKind, f64>>,
        rng_u: f64,
    ) -> VariationOpKind {
        let weights = self.sampling_weights(role, candidates, prior_weights);
        if weights.is_empty() {
            return VariationOpKind::Diff;
        }
        let u = if rng_u.is_finite() {
            rng_u.clamp(0.0, 1.0 - f64::EPSILON)
        } else {
            0.0
        };
        let mut acc = 0.0;
        let mut last = VariationOpKind::Diff;
        for (op, w) in weights {
            last = op;
            acc += w;
            if u < acc {
                return op;
            }
        }
        last
    }
}

impl OperatorBanditPolicy for OperatorBandit {
    fn policy_sampling_weights(
        &self,
        role: IslandRole,
        candidates: &[VariationOpKind],
        prior_weights: Option<&BTreeMap<VariationOpKind, f64>>,
    ) -> BTreeMap<VariationOpKind, f64> {
        self.sampling_weights(role, candidates, prior_weights)
    }

    fn policy_record_valid(
        &mut self,
        role: IslandRole,
        op: VariationOpKind,
        score: f64,
        parent_score: Option<f64>,
    ) -> f64 {
        self.record_valid_outcome(role, op, score, parent_score)
    }

    fn policy_record_failure_or_repeat(&mut self, role: IslandRole, op: VariationOpKind) {
        self.record_failed_outcome(role, op);
    }
}

/// Applies ShinkaEvolve relative reliability redistribution, recovery probe share, and hard floor.
fn apply_reliability_and_probe_floor(
    probs: &[f64],
    rels: &[f64],
    failure_memory: f64,
    probe_floor: f64,
) -> Vec<f64> {
    let n = probs.len();
    if n == 0 {
        return Vec::new();
    }
    let best_rel = rels.iter().copied().fold(0.0_f64, f64::max);
    let mut out = probs.to_vec();
    let all_one = rels.iter().all(|&r| (r - 1.0).abs() <= 1e-12);
    if !all_one && best_rel > 0.0 {
        let relative: Vec<f64> = rels.iter().map(|&r| (r / best_rel).min(1.0)).collect();
        let kept: Vec<f64> = probs
            .iter()
            .zip(&relative)
            .map(|(&p, &rn)| p * rn)
            .collect();
        let sum_kept: f64 = kept.iter().sum();
        out.copy_from_slice(&kept);
        for k in 0..n {
            let lost = probs[k] - kept[k];
            if lost <= 0.0 {
                continue;
            }
            let sum_other = sum_kept - kept[k];
            if sum_other > 0.0 {
                for j in 0..n {
                    if j != k {
                        out[j] += lost * kept[j] / sum_other;
                    }
                }
            } else {
                let sum_rel_other: f64 = relative
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != k)
                    .map(|(_, &r)| r)
                    .sum();
                if sum_rel_other > 0.0 {
                    for j in 0..n {
                        if j != k {
                            out[j] += lost * relative[j] / sum_rel_other;
                        }
                    }
                } else {
                    out[k] += lost;
                }
            }
        }
        let base_probe = 1.0 / (n as f64 * (1.0 + failure_memory));
        let probes: Vec<f64> = (0..n)
            .map(|k| probs[k].min(base_probe) * (1.0 - rels[k]))
            .collect();
        let probe_sum: f64 = probes.iter().sum();
        let keep_scale = (1.0 - probe_sum).max(0.0);
        for k in 0..n {
            out[k] = out[k] * keep_scale + probes[k];
        }
    }

    // Normalize before enforcing hard recovery floor.
    let total: f64 = out.iter().sum();
    if total > 0.0 && total.is_finite() {
        for v in &mut out {
            *v /= total;
        }
    } else {
        out.fill(1.0 / n as f64);
    }

    // Enforce hard recovery probe floor `>= min(probe_floor, 1/n)` while keeping sum == 1.0.
    let eff_floor = probe_floor.min(1.0 / n as f64);
    let residual_mass = (1.0 - eff_floor * n as f64).max(0.0);
    if residual_mass <= 1e-12 {
        out.fill(1.0 / n as f64);
        return out;
    }
    // Project onto simplex `{p_i >= eff_floor, sum p_i = 1}` via iterative water-filling.
    let mut fixed = vec![false; n];
    loop {
        let mut fixed_count = 0usize;
        let mut free_sum = 0.0_f64;
        for i in 0..n {
            if fixed[i] {
                fixed_count += 1;
            } else {
                free_sum += out[i].max(0.0);
            }
        }
        let remaining = (1.0 - eff_floor * fixed_count as f64).max(0.0);
        let free_n = n - fixed_count;
        if free_n == 0 {
            break;
        }
        let mut newly_clamped = false;
        for i in 0..n {
            if !fixed[i] {
                let scaled = if free_sum > 0.0 {
                    out[i].max(0.0) * remaining / free_sum
                } else {
                    remaining / free_n as f64
                };
                if scaled < eff_floor {
                    out[i] = eff_floor;
                    fixed[i] = true;
                    newly_clamped = true;
                } else {
                    out[i] = scaled;
                }
            }
        }
        if !newly_clamped {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operator_bandit_rewards_winning_op_and_preserves_recovery_probe_floor() {
        let mut bandit = OperatorBandit::new();
        let ops = BREAKTHROUGH_OPERATORS;
        for _ in 0..12 {
            bandit.record_valid_outcome(
                IslandRole::OrthogonalExploration,
                VariationOpKind::Crossover,
                1.30,
                Some(1.00),
            );
            bandit.record_failed_outcome(
                IslandRole::OrthogonalExploration,
                VariationOpKind::M3Simplify,
            );
        }
        let weights = bandit.sampling_weights(IslandRole::OrthogonalExploration, &ops, None);
        assert_eq!(weights.len(), ops.len());
        let sum: f64 = weights.values().sum();
        assert!((sum - 1.0).abs() < 1e-9, "weights must sum to 1, got {sum}");
        assert!(
            weights[&VariationOpKind::Crossover] > weights[&VariationOpKind::M3Simplify],
            "winning Crossover must outweigh repeatedly failing M3Simplify: {weights:?}"
        );
        for (&op, &w) in &weights {
            assert!(
                w >= RECOVERY_PROBE_FLOOR - 1e-12,
                "operator {op:?} fell below recovery probe floor 0.05: {w}"
            );
        }
    }

    #[test]
    fn operator_bandit_roundtrips_json_and_forgives_half_failures_on_load() {
        let mut bandit = OperatorBandit::new();
        bandit.record_failed_outcome(IslandRole::ChampionRefinement, VariationOpKind::Diff);
        bandit.record_failed_outcome(IslandRole::ChampionRefinement, VariationOpKind::Diff);
        let rel_before =
            bandit.arm_reliability(IslandRole::ChampionRefinement, VariationOpKind::Diff);
        let json = serde_json::to_value(&bandit).expect("serialize");
        let mut restored: OperatorBandit = serde_json::from_value(json).expect("deserialize");
        restored.forgive_on_load();
        let rel_after =
            restored.arm_reliability(IslandRole::ChampionRefinement, VariationOpKind::Diff);
        assert!(
            rel_after > rel_before,
            "forgive_on_load must increase reliability ({rel_before} -> {rel_after})"
        );
    }
}
