//! Problem-adaptive evolutionary architecture router (`AdaptiveArchController`),
//! role-differentiated multi-island specialization (`IslandRole`), PES
//! (`Plan-Execute-Evaluate-Summarize`) diagnostic summaries, and saturation advice.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::{IslandId, VariationOpKind};
use crate::selection::ParentStrategyKind;

/// Maximum recorded architecture transitions kept in persisted state.
const MAX_TRANSITIONS: usize = 32;
/// Minimum iterations between automatic regime switches once calibrated.
const SWITCH_HYSTERESIS_ITERS: u64 = 3;

/// Automatically detected problem regime driving strategy, island role, and operator routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProblemRegime {
    /// Startup / compile / import / AST overhead dominates execution time.
    ColdStartMicroConstant,
    /// Discrete algorithmic search, branch-and-bound, DP, or graph optimization.
    #[default]
    CombinatorialSearch,
    /// Multi-instance workload with large VBS gap or heterogeneous cost distribution.
    HeterogeneousPortfolio,
    /// Bitwise / word-level / integer arithmetic hot loop amenable to EqSat/kernel tuning.
    BitwiseNumericKernel,
    /// Continuous/discrete threshold tuning regime driven by TPE/GP-EGO parameter sweeps.
    ParametricContinuous,
}

impl ProblemRegime {
    /// Returns the canonical snake_case regime identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ColdStartMicroConstant => "cold_start_micro_constant",
            Self::CombinatorialSearch => "combinatorial_search",
            Self::HeterogeneousPortfolio => "heterogeneous_portfolio",
            Self::BitwiseNumericKernel => "bitwise_numeric_kernel",
            Self::ParametricContinuous => "parametric_continuous",
        }
    }

    /// Recommended parent selection strategy for this regime.
    #[must_use]
    pub fn recommended_parent_strategy(self) -> ParentStrategyKind {
        match self {
            Self::ColdStartMicroConstant => ParentStrategyKind::SigmoidMadWeighted { lambda: 1.4 },
            Self::CombinatorialSearch => ParentStrategyKind::AdaptiveBoltzmann {
                initial_temp: 1.0,
                sampling_weight_power: 1.0,
            },
            Self::HeterogeneousPortfolio => ParentStrategyKind::ParetoFrequency,
            Self::BitwiseNumericKernel => ParentStrategyKind::AdaptiveBoltzmann {
                initial_temp: 0.75,
                sampling_weight_power: 1.1,
            },
            Self::ParametricContinuous => ParentStrategyKind::SigmoidMadWeighted { lambda: 1.0 },
        }
    }

    /// Default operator weight distribution aligned with this regime.
    #[must_use]
    pub fn default_operator_weights(self) -> BTreeMap<VariationOpKind, f64> {
        match self {
            Self::ColdStartMicroConstant => BTreeMap::from([
                (VariationOpKind::Diff, 0.45),
                (VariationOpKind::M3Simplify, 0.30),
                (VariationOpKind::M1Modify, 0.15),
                (VariationOpKind::E1Explore, 0.10),
            ]),
            Self::CombinatorialSearch => BTreeMap::from([
                (VariationOpKind::Diff, 0.35),
                (VariationOpKind::E1Explore, 0.25),
                (VariationOpKind::M1Modify, 0.20),
                (VariationOpKind::Crossover, 0.10),
                (VariationOpKind::FullRewrite, 0.10),
            ]),
            Self::HeterogeneousPortfolio => BTreeMap::from([
                (VariationOpKind::E1Explore, 0.30),
                (VariationOpKind::Crossover, 0.25),
                (VariationOpKind::GepaMerge, 0.20),
                (VariationOpKind::Diff, 0.15),
                (VariationOpKind::M1Modify, 0.10),
            ]),
            Self::BitwiseNumericKernel => BTreeMap::from([
                (VariationOpKind::Diff, 0.40),
                (VariationOpKind::M1Modify, 0.25),
                (VariationOpKind::M3Simplify, 0.20),
                (VariationOpKind::E1Explore, 0.15),
            ]),
            Self::ParametricContinuous => BTreeMap::from([
                (VariationOpKind::M2Parameter, 0.45),
                (VariationOpKind::TpeSample, 0.25),
                (VariationOpKind::Diff, 0.20),
                (VariationOpKind::M1Modify, 0.10),
            ]),
        }
    }
}

/// Functional specialization assigned to each island so islands diversify instead of cloning.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum IslandRole {
    /// Exploits the current champion and top elites via compact surgical refinements.
    #[default]
    ChampionRefinement,
    /// Incubates orthogonal algorithmic families from clean seed or diverse stepping stones.
    OrthogonalExploration,
    /// Fuses migrated elites and disjoint specialists via crossover, merge, or dispatcher synthesis.
    SynergisticFusion,
}

impl IslandRole {
    /// Returns the canonical snake_case role identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ChampionRefinement => "champion_refinement",
            Self::OrthogonalExploration => "orthogonal_exploration",
            Self::SynergisticFusion => "synergistic_fusion",
        }
    }

    /// Island-level operator weights overriding regime defaults when role specialization is active.
    #[must_use]
    pub fn role_operator_weights(self, regime: ProblemRegime) -> BTreeMap<VariationOpKind, f64> {
        match self {
            Self::ChampionRefinement => {
                let mut base = regime.default_operator_weights();
                base.insert(VariationOpKind::Diff, 0.50);
                base.insert(VariationOpKind::M3Simplify, 0.25);
                base.insert(VariationOpKind::M2Parameter, 0.15);
                base.insert(VariationOpKind::M1Modify, 0.10);
                base.remove(&VariationOpKind::FullRewrite);
                base
            }
            Self::OrthogonalExploration => BTreeMap::from([
                (VariationOpKind::E1Explore, 0.40),
                (VariationOpKind::FullRewrite, 0.25),
                (VariationOpKind::M1Modify, 0.20),
                (VariationOpKind::Diff, 0.15),
            ]),
            Self::SynergisticFusion => BTreeMap::from([
                (VariationOpKind::Crossover, 0.40),
                (VariationOpKind::Merge3Way, 0.25),
                (VariationOpKind::GepaMerge, 0.20),
                (VariationOpKind::Diff, 0.15),
            ]),
        }
    }
}

/// Recorded automatic regime switch with the triggering telemetry snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchTransition {
    pub iteration: u64,
    pub from_regime: ProblemRegime,
    pub to_regime: ProblemRegime,
    pub reason: String,
    pub trigger_signals: BTreeMap<String, f64>,
}

/// Actionable saturation recommendation separating true exhaustion from novelty/pregate stalls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SaturationAdvice {
    #[default]
    Continue,
    PivotParadigm,
    SwitchRegime,
    StopSaturated,
}

impl SaturationAdvice {
    /// Canonical snake_case identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Continue => "continue",
            Self::PivotParadigm => "pivot_paradigm",
            Self::SwitchRegime => "switch_regime",
            Self::StopSaturated => "stop_saturated",
        }
    }
}

/// Rich saturation telemetry decoupling true champion stagnation from pre-gate rejections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SaturationStatus {
    pub valid_evals_since_champion: u64,
    pub pregate_rejected_streak: u64,
    pub valid_evaluations: u64,
    pub total_evaluations: u64,
    pub effective_eval_ratio: f64,
    pub recent_best_rel_gain: f64,
    pub advice: SaturationAdvice,
    pub reason: String,
}

/// Structured PES (`Plan-Execute-Evaluate-Summarize`) post-evaluation digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PesSummaryDto {
    pub iteration: u64,
    pub outcome_nature: String,
    pub causal_factor: String,
    pub sibling_rank: Option<usize>,
    pub lineage_weight: f64,
    pub recommended_next_action: String,
}

/// Live signals fed into [`AdaptiveArchController::reconcile`].
#[derive(Debug, Clone, Default)]
pub struct RegimeSignals {
    pub iteration: u64,
    pub compile_tax_pct: Option<f64>,
    pub per_instance_count: usize,
    pub vbs_gap_ratio: f64,
    pub instance_cost_cv: f64,
    pub bitwise_op_density: f64,
    pub active_tpe_trials: usize,
    pub stagnation_steps: u64,
}

/// Self-switching problem-regime controller persisted atomically in SQLite `bandit_states`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AdaptiveArchController {
    pub enabled: bool,
    pub active_regime: ProblemRegime,
    pub regime_reason: String,
    pub calibrated: bool,
    pub last_switch_iter: u64,
    pub last_urgent_migration_iter: u64,
    pub transitions: Vec<ArchTransition>,
    pub saturation: SaturationStatus,
    pub last_pes_summary: Option<PesSummaryDto>,
}

impl Default for AdaptiveArchController {
    fn default() -> Self {
        Self {
            enabled: true,
            active_regime: ProblemRegime::CombinatorialSearch,
            regime_reason: String::new(),
            calibrated: false,
            last_switch_iter: 0,
            last_urgent_migration_iter: 0,
            transitions: Vec::new(),
            saturation: SaturationStatus::default(),
            last_pes_summary: None,
        }
    }
}

impl AdaptiveArchController {
    /// Creates a new controller with explicit enablement flag.
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    /// Assigns the specialized [`IslandRole`] for `island_id` across `num_islands`.
    #[must_use]
    pub fn island_role(
        island_id: IslandId,
        num_islands: usize,
        role_specialized: bool,
    ) -> IslandRole {
        if !role_specialized || num_islands <= 1 {
            return IslandRole::ChampionRefinement;
        }
        let idx = island_id.index();
        if idx == 0 {
            IslandRole::ChampionRefinement
        } else if num_islands >= 3 && idx + 1 == num_islands {
            IslandRole::SynergisticFusion
        } else {
            IslandRole::OrthogonalExploration
        }
    }

    /// Re-evaluates live telemetry and performs a hysteretic regime switch when warranted.
    pub fn reconcile(&mut self, signals: &RegimeSignals) -> Option<ArchTransition> {
        if !self.enabled {
            self.regime_reason = "adaptive architecture disabled".to_owned();
            return None;
        }
        let (candidate_regime, reason) = classify_regime(signals);
        let since_switch = signals.iteration.saturating_sub(self.last_switch_iter);
        if self.calibrated && self.last_switch_iter > 0 && since_switch < SWITCH_HYSTERESIS_ITERS {
            self.regime_reason = if candidate_regime != self.active_regime {
                format!(
                    "held {} (hysteresis {since_switch}/{SWITCH_HYSTERESIS_ITERS}; pending={}: {reason})",
                    self.active_regime.as_str(),
                    candidate_regime.as_str()
                )
            } else {
                format!("{} ({reason})", self.active_regime.as_str())
            };
            return None;
        }

        self.calibrated = true;
        if candidate_regime == self.active_regime {
            self.regime_reason = format!("{} ({reason})", self.active_regime.as_str());
            return None;
        }

        let mut trigger_signals = BTreeMap::new();
        if let Some(pct) = signals.compile_tax_pct {
            trigger_signals.insert("compile_tax_pct".to_owned(), (pct * 100.0).round() / 100.0);
        }
        trigger_signals.insert(
            "per_instance_count".to_owned(),
            signals.per_instance_count as f64,
        );
        trigger_signals.insert(
            "vbs_gap_ratio".to_owned(),
            (signals.vbs_gap_ratio * 10_000.0).round() / 10_000.0,
        );
        trigger_signals.insert(
            "instance_cost_cv".to_owned(),
            (signals.instance_cost_cv * 1000.0).round() / 1000.0,
        );
        trigger_signals.insert(
            "bitwise_op_density".to_owned(),
            (signals.bitwise_op_density * 1000.0).round() / 1000.0,
        );
        trigger_signals.insert(
            "active_tpe_trials".to_owned(),
            signals.active_tpe_trials as f64,
        );

        let transition = ArchTransition {
            iteration: signals.iteration,
            from_regime: self.active_regime,
            to_regime: candidate_regime,
            reason: reason.clone(),
            trigger_signals,
        };
        self.regime_reason = format!(
            "switched {} -> {} ({reason})",
            self.active_regime.as_str(),
            candidate_regime.as_str()
        );
        self.active_regime = candidate_regime;
        self.last_switch_iter = signals.iteration;
        self.transitions.push(transition.clone());
        if self.transitions.len() > MAX_TRANSITIONS {
            let excess = self.transitions.len() - MAX_TRANSITIONS;
            self.transitions.drain(0..excess);
        }
        Some(transition)
    }
}

/// Inputs for [`AdaptiveArchController::update_saturation`].
#[derive(Debug, Clone, Copy)]
pub struct SaturationUpdateInput {
    pub valid_measurement: bool,
    pub champion_promoted: bool,
    pub stepping_stone_progress: bool,
    pub pregate_rejected: bool,
    pub rel_champion_gain: f64,
    pub total_evaluations: u64,
    pub valid_total: u64,
    pub patience: u64,
    pub gap_ratio_eta: Option<f64>,
    pub final_win_prob: Option<f64>,
    pub marginal_eval_cost_usd: f64,
    pub rival_submitted_earlier: bool,
}

/// Advice-only inputs shared by [`AdaptiveArchController::update_saturation`] and
/// [`AdaptiveArchController::refresh_saturation_gap`].
#[derive(Debug, Clone, Copy)]
pub struct SaturationAdviceInput {
    pub patience: u64,
    pub gap_ratio_eta: Option<f64>,
    pub final_win_prob: Option<f64>,
    pub marginal_eval_cost_usd: f64,
    pub rival_submitted_earlier: bool,
}

impl AdaptiveArchController {
    /// Reconciles exact non-migrant valid evaluation counts and effective ratio (used on restart).
    pub fn sync_eval_counts(&mut self, valid_total: u64, total_evaluations: u64) {
        self.saturation.valid_evaluations = valid_total.min(total_evaluations);
        self.saturation.total_evaluations = total_evaluations;
        self.saturation.effective_eval_ratio = if total_evaluations > 0 {
            (self.saturation.valid_evaluations as f64 / total_evaluations as f64).clamp(0.0, 1.0)
        } else {
            1.0
        };
    }

    /// Recomputes saturation advice and reason from an updated `gap_ratio_eta` without mutating
    /// evaluation counters (keeps `saturation.reason` synchronized after champion promotion).
    pub fn refresh_saturation_gap(&mut self, input: &SaturationAdviceInput) {
        let stale = self.saturation.valid_evals_since_champion;
        let eff_patience = input.patience.max(6);
        let (voi_stop, voi_reason) =
            super::attribution::evaluate_voi_stop(super::attribution::VoiStoppingInput {
                recent_best_rel_gain: self.saturation.recent_best_rel_gain,
                effective_eval_ratio: self.saturation.effective_eval_ratio,
                valid_evals_since_champion: stale,
                patience: eff_patience,
                gap_ratio_eta: input.gap_ratio_eta,
                final_win_prob: input.final_win_prob,
                marginal_eval_cost_usd: input.marginal_eval_cost_usd,
                rival_submitted_earlier: input.rival_submitted_earlier,
            });
        let (advice, reason) = if voi_stop {
            (SaturationAdvice::StopSaturated, voi_reason)
        } else if input.gap_ratio_eta.is_some_and(|e| e > 1.35) && stale >= 3 {
            (SaturationAdvice::PivotParadigm, voi_reason)
        } else if stale >= (eff_patience / 2).max(6) {
            (
                SaturationAdvice::SwitchRegime,
                format!(
                    "{stale} valid evaluations without promotion (eff_ratio={:.2}, recent_gain={:.3}%); trigger cross-island fusion or regime pivot",
                    self.saturation.effective_eval_ratio,
                    self.saturation.recent_best_rel_gain * 100.0
                ),
            )
        } else if stale >= 4 || self.saturation.pregate_rejected_streak >= 3 {
            (
                SaturationAdvice::PivotParadigm,
                if self.saturation.pregate_rejected_streak >= 3 {
                    format!(
                        "{} consecutive pre-gate rejections; shift to orthogonal paradigm or branch",
                        self.saturation.pregate_rejected_streak
                    )
                } else {
                    format!(
                        "{stale} valid evaluations without promotion; pivot algorithmic direction"
                    )
                },
            )
        } else {
            let reason = if input.gap_ratio_eta.is_none() && input.final_win_prob.is_none() {
                "active improvement trajectory".to_owned()
            } else if voi_reason.chars().count() > 88 {
                let mut truncated: String = voi_reason.chars().take(85).collect();
                truncated.push_str("...");
                truncated
            } else {
                voi_reason
            };
            (SaturationAdvice::Continue, reason)
        };
        self.saturation.advice = advice;
        self.saturation.reason = reason;
    }

    /// Updates saturation diagnostics using Value-of-Information (VoI) stopping criteria,
    /// reading `recent_best_rel_gain`, `effective_eval_ratio`, `gap_ratio_eta`, `final_win_prob`,
    /// marginal evaluation cost, and late-submission timestamp tie-break risk.
    pub fn update_saturation(&mut self, input: SaturationUpdateInput) {
        if input.pregate_rejected {
            self.saturation.pregate_rejected_streak += 1;
        } else {
            self.saturation.pregate_rejected_streak = 0;
        }
        if input.champion_promoted {
            self.saturation.valid_evals_since_champion = 0;
            self.saturation.recent_best_rel_gain = input.rel_champion_gain;
        } else if input.stepping_stone_progress {
            self.saturation.valid_evals_since_champion = 0;
            if input.rel_champion_gain > self.saturation.recent_best_rel_gain {
                self.saturation.recent_best_rel_gain = input.rel_champion_gain;
            }
        } else if input.valid_measurement {
            self.saturation.valid_evals_since_champion += 1;
        }
        self.sync_eval_counts(input.valid_total, input.total_evaluations);
        self.refresh_saturation_gap(&SaturationAdviceInput {
            patience: input.patience,
            gap_ratio_eta: input.gap_ratio_eta,
            final_win_prob: input.final_win_prob,
            marginal_eval_cost_usd: input.marginal_eval_cost_usd,
            rival_submitted_earlier: input.rival_submitted_earlier,
        });
    }

    /// Returns a migration trigger reason when urgency/divergence migration should fire now.
    #[must_use]
    pub fn should_trigger_urgent_migration(
        &self,
        iteration: u64,
        num_islands: usize,
        island_best_scores: &[Option<f64>],
        cooldown: u64,
    ) -> Option<&'static str> {
        if !self.enabled || num_islands < 2 || iteration < 3 {
            return None;
        }
        let min_gap = cooldown.max(2);
        if iteration.saturating_sub(self.last_urgent_migration_iter) < min_gap {
            return None;
        }
        if self.saturation.valid_evals_since_champion >= 4 {
            return Some("stagnation_escape");
        }
        let finite_scores: Vec<f64> = island_best_scores
            .iter()
            .flatten()
            .copied()
            .filter(|s| s.is_finite())
            .collect();
        if finite_scores.len() >= 2 {
            let max_s = finite_scores
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let min_s = finite_scores.iter().copied().fold(f64::INFINITY, f64::min);
            let spread = (max_s - min_s) / max_s.abs().max(1.0);
            if spread > 0.10 {
                return Some("island_divergence");
            }
        }
        None
    }

    /// Marks that an urgent migration executed at `iteration`.
    pub fn record_urgent_migration(&mut self, iteration: u64) {
        self.last_urgent_migration_iter = iteration;
    }
}

fn classify_regime(signals: &RegimeSignals) -> (ProblemRegime, String) {
    if let Some(pct) = signals.compile_tax_pct
        && pct >= 18.0
    {
        return (
            ProblemRegime::ColdStartMicroConstant,
            format!("compile/startup tax {pct:.1}% >= 18% threshold"),
        );
    }
    if signals.per_instance_count >= 4
        && (signals.vbs_gap_ratio >= 0.05 || signals.instance_cost_cv >= 0.45)
    {
        return (
            ProblemRegime::HeterogeneousPortfolio,
            format!(
                "heterogeneous workload ({} instances, vbs_gap={:.1}%, cv={:.2})",
                signals.per_instance_count,
                signals.vbs_gap_ratio * 100.0,
                signals.instance_cost_cv
            ),
        );
    }
    if signals.bitwise_op_density >= 0.06 {
        return (
            ProblemRegime::BitwiseNumericKernel,
            format!(
                "high bitwise/kernel operator density ({:.3})",
                signals.bitwise_op_density
            ),
        );
    }
    if signals.active_tpe_trials >= 2 && signals.stagnation_steps < 6 {
        return (
            ProblemRegime::ParametricContinuous,
            format!(
                "active TPE parameter sweep ({} trials)",
                signals.active_tpe_trials
            ),
        );
    }
    (
        ProblemRegime::CombinatorialSearch,
        "general combinatorial/algorithmic search profile".to_owned(),
    )
}

/// Estimates bitwise/low-level kernel operator density in candidate source text.
#[must_use]
pub fn estimate_bitwise_density(code: &str) -> f64 {
    let lines: Vec<&str> = code
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//"))
        .collect();
    if lines.is_empty() {
        return 0.0;
    }
    let mut hits = 0usize;
    for line in &lines {
        for pat in [
            "<<",
            ">>",
            " & ",
            " | ",
            " ^ ",
            ".bit_length()",
            ".bit_count()",
            "count_ones",
            "trailing_zeros",
            "leading_zeros",
        ] {
            if line.contains(pat) {
                hits += 1;
                break;
            }
        }
    }
    hits as f64 / lines.len() as f64
}

/// Computes coefficient of variation `std / mean` across finite positive per-instance costs.
#[must_use]
pub fn compute_instance_cost_cv(costs: &BTreeMap<String, f64>) -> f64 {
    let vals: Vec<f64> = costs
        .values()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if vals.len() < 2 {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    if mean <= 1e-12 {
        return 0.0;
    }
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
    var.sqrt() / mean
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regime_router_detects_cold_start_and_portfolio_with_hysteresis() {
        let mut ctrl = AdaptiveArchController::new(true);
        assert_eq!(ctrl.active_regime, ProblemRegime::CombinatorialSearch);

        let t1 = ctrl.reconcile(&RegimeSignals {
            iteration: 1,
            compile_tax_pct: Some(28.5),
            ..Default::default()
        });
        assert!(t1.is_some());
        assert_eq!(ctrl.active_regime, ProblemRegime::ColdStartMicroConstant);

        // Hysteresis blocks immediate flip at iter 2.
        let t2 = ctrl.reconcile(&RegimeSignals {
            iteration: 2,
            compile_tax_pct: Some(5.0),
            per_instance_count: 10,
            vbs_gap_ratio: 0.15,
            ..Default::default()
        });
        assert!(t2.is_none());

        // Past hysteresis window, flips cleanly to HeterogeneousPortfolio.
        let t3 = ctrl.reconcile(&RegimeSignals {
            iteration: 5,
            compile_tax_pct: Some(5.0),
            per_instance_count: 10,
            vbs_gap_ratio: 0.15,
            ..Default::default()
        });
        assert!(t3.is_some());
        assert_eq!(ctrl.active_regime, ProblemRegime::HeterogeneousPortfolio);
    }

    #[test]
    fn island_roles_assign_refinement_exploration_and_fusion() {
        assert_eq!(
            AdaptiveArchController::island_role(IslandId::new(0), 4, true),
            IslandRole::ChampionRefinement
        );
        assert_eq!(
            AdaptiveArchController::island_role(IslandId::new(1), 4, true),
            IslandRole::OrthogonalExploration
        );
        assert_eq!(
            AdaptiveArchController::island_role(IslandId::new(2), 4, true),
            IslandRole::OrthogonalExploration
        );
        assert_eq!(
            AdaptiveArchController::island_role(IslandId::new(3), 4, true),
            IslandRole::SynergisticFusion
        );
    }
}
