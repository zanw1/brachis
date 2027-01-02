//! Algorithm preset resolution, parent-strategy parsing, operator-weight parsing,
//! and island bandit scheduler construction.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::archive::{
    ArchiveViewConfig, EpsilonMode, FrontierType, LexicaseCase, MetricDirection, MigrationTopology,
    QdContainerKind,
};
use crate::config::{EvolutionConfig, Preset};
use crate::error::Result;
use crate::model::{IslandId, VariationOpKind};
use crate::selection::{
    AsymmetricUcb, DecayedMagnitudeUcb, FixedWeighted, ParentStrategyKind, ThompsonSampler,
};
use crate::traits::ArmScheduler;

use super::search_spine::BREAKTHROUGH_OPERATORS;

/// Minimum recommended evaluation budget per evolutionary island before clamping/warning.
pub const MIN_ITERATIONS_PER_ISLAND: u64 = 10;

/// Multi-armed bandit family selected by a preset profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BanditKind {
    AsymmetricUcb,
    ThompsonSampler,
    FixedWeighted,
    DecayedMagnitudeUcb,
}

/// Coordinated CPython bytecode gate defaults attached to a [`PresetProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetBytecodeDefaults {
    /// Hard-enforces parent-relative hot-local quotas (`true` for `MicroKernel`; soft warn otherwise).
    pub enforce_parent_relative_quotas: bool,
    /// Soft warning threshold on hot inner-loop local slots.
    pub warn_hot_locals: usize,
    /// Threshold requiring measured gain before admitting hot-local growth.
    pub require_bench_hot_locals: usize,
    /// Hard ceiling on hot inner-loop local slots when quotas are enforced.
    pub hard_max_hot_locals: usize,
}

/// Coordinated paired statistical racing defaults attached to a [`PresetProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetRacingDefaults {
    /// Default engine-managed ABBA paired interleaving repeat blocks.
    pub paired_abba_repeats: usize,
    /// Hard maximum paired ABBA comparison pairs before inconclusive stop.
    pub max_abba_pairs: usize,
}

impl PresetRacingDefaults {
    /// Canonical preset-level paired ABBA racing defaults before explicit user overrides.
    #[must_use]
    pub const fn for_preset(preset: Preset) -> Self {
        match preset {
            Preset::MicroKernel => Self {
                paired_abba_repeats: 3,
                max_abba_pairs: crate::eval::tiered_racing::DEFAULT_MAX_ABBA_PAIRS,
            },
            Preset::Adaptive | Preset::Breakthrough | Preset::Portfolio => Self {
                paired_abba_repeats: 2,
                max_abba_pairs: crate::eval::tiered_racing::DEFAULT_MAX_ABBA_PAIRS,
            },
        }
    }

    /// Resolves effective paired ABBA racing settings, honoring non-default overrides from `cfg`.
    #[must_use]
    pub fn resolve_with_config(self, cfg: &EvolutionConfig) -> Self {
        let default_abba = crate::config::EvaluatorConfig::default().paired_abba_repeats;
        let default_pairs = crate::config::MetrologyConfig::default().max_abba_pairs;
        Self {
            paired_abba_repeats: if cfg.evaluator.paired_abba_repeats != default_abba {
                cfg.evaluator.paired_abba_repeats
            } else {
                self.paired_abba_repeats
            },
            max_abba_pairs: if cfg.metrology.max_abba_pairs != default_pairs {
                cfg.metrology.max_abba_pairs
            } else {
                self.max_abba_pairs
            },
        }
    }
}

/// Effective island-to-budget check produced by [`recommended_islands`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IslandBudgetRecommendation {
    pub configured_islands: usize,
    pub recommended_islands: usize,
    pub iterations_per_island: u64,
    pub clamped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

/// Computes the effective island count for `max_iterations` vs `configured_islands`,
/// clamping and emitting an actionable warning whenever `max_iterations / configured_islands < 10`.
#[must_use]
pub fn recommended_islands(
    max_iterations: u64,
    configured_islands: usize,
) -> IslandBudgetRecommendation {
    let configured = configured_islands.max(1);
    let iters_per_island = max_iterations / configured as u64;
    let max_supported = (max_iterations / MIN_ITERATIONS_PER_ISLAND).max(1) as usize;
    if configured > max_supported {
        let clamped_to = max_supported.max(1);
        IslandBudgetRecommendation {
            configured_islands: configured,
            recommended_islands: clamped_to,
            iterations_per_island: iters_per_island,
            clamped: true,
            warning: Some(format!(
                "budget_island_mismatch: max_iterations={max_iterations} across {configured} islands yields only {iters_per_island} iters/island (< {MIN_ITERATIONS_PER_ISLAND}); recommend clamping num_islands to {clamped_to}"
            )),
        }
    } else {
        IslandBudgetRecommendation {
            configured_islands: configured,
            recommended_islands: configured,
            iterations_per_island: iters_per_island,
            clamped: false,
            warning: None,
        }
    }
}

/// Complete 4-axis algorithm wiring derived from one of the 4 orthogonal [`Preset`] modes:
/// parent/bandit + operator pool, bytecode gate defaults, statistical racing defaults,
/// and island-to-budget matching.
#[derive(Debug, Clone)]
pub struct PresetProfile {
    pub preset: Preset,
    pub archive_view: ArchiveViewConfig,
    pub parent_strategy: ParentStrategyKind,
    pub bandit_kind: BanditKind,
    pub default_op: VariationOpKind,
    pub operator_pool: Vec<VariationOpKind>,
    pub bytecode_defaults: PresetBytecodeDefaults,
    pub racing_defaults: PresetRacingDefaults,
    pub island_budget: IslandBudgetRecommendation,
    pub strict_empty_scope: bool,
    pub enable_null_ablation_gate: bool,
    pub enable_window_monitor: bool,
    pub enable_adaevolve: bool,
    pub enable_yardstick: bool,
    pub use_eprocess_gate: bool,
    pub use_local_novelty: bool,
}

impl PresetProfile {
    /// Minimal base profile before applying preset-specific overrides.
    #[must_use]
    pub fn base(preset: Preset, cfg: &EvolutionConfig) -> Self {
        Self {
            preset,
            archive_view: ArchiveViewConfig {
                enable_map_elites: false,
                enable_pareto: false,
                frontier_type: FrontierType::Hybrid,
                enable_elite_archive: true,
                elite_capacity: cfg.database.archive_size,
                migration_topology: MigrationTopology::OpenEvolveRing,
                seed: cfg.random_seed,
                qd_container_kind: QdContainerKind::MapElites,
            },
            parent_strategy: ParentStrategyKind::ThreeWayRatio {
                exploration_ratio: cfg.database.exploration_ratio,
                exploitation_ratio: cfg.database.exploitation_ratio,
            },
            bandit_kind: BanditKind::FixedWeighted,
            default_op: VariationOpKind::Diff,
            operator_pool: vec![
                VariationOpKind::Diff,
                VariationOpKind::E1Explore,
                VariationOpKind::M1Modify,
                VariationOpKind::Crossover,
                VariationOpKind::M3Simplify,
            ],
            bytecode_defaults: PresetBytecodeDefaults {
                enforce_parent_relative_quotas: false,
                warn_hot_locals: 16,
                require_bench_hot_locals: 24,
                hard_max_hot_locals: 32,
            },
            racing_defaults: PresetRacingDefaults {
                paired_abba_repeats: cfg.evaluator.paired_abba_repeats.max(1),
                max_abba_pairs: cfg.metrology.max_abba_pairs.max(4),
            },
            island_budget: recommended_islands(cfg.max_iterations, cfg.database.num_islands),
            strict_empty_scope: false,
            enable_null_ablation_gate: false,
            enable_window_monitor: false,
            enable_adaevolve: false,
            enable_yardstick: false,
            use_eprocess_gate: false,
            use_local_novelty: true,
        }
    }
}

/// Maps any of the 4 orthogonal [`Preset`] modes (plus optional config overrides) to its component profile.
/// Dual-loop `AdaEvolve` + `WindowMonitor` + null-ablation + yardstick remain enabled across all modes.
#[must_use]
pub fn preset_profile(preset: Preset, cfg: &EvolutionConfig) -> PresetProfile {
    let mut p = PresetProfile::base(preset, cfg);
    p.archive_view.enable_map_elites = true;
    p.archive_view.enable_pareto = true;
    p.enable_null_ablation_gate = true;
    p.enable_window_monitor = true;
    p.enable_adaevolve = true;
    p.enable_yardstick = true;
    match preset {
        Preset::Adaptive => {
            p.parent_strategy = ParentStrategyKind::SigmoidMadWeighted { lambda: 1.0 };
            p.bandit_kind = BanditKind::DecayedMagnitudeUcb;
            p.bytecode_defaults.enforce_parent_relative_quotas = false;
        }
        Preset::Breakthrough => {
            p.archive_view.migration_topology = MigrationTopology::AdaEvolveRing;
            p.archive_view.qd_container_kind = QdContainerKind::DnsPareto;
            p.parent_strategy = ParentStrategyKind::NormUctLinearDecay {
                lambda_0: 0.1,
                alpha: 0.5,
                max_depth: 10,
                max_evals: cfg.max_iterations,
            };
            p.bandit_kind = BanditKind::DecayedMagnitudeUcb;
            p.default_op = VariationOpKind::E1Explore;
            p.operator_pool = BREAKTHROUGH_OPERATORS.to_vec();
            p.bytecode_defaults.enforce_parent_relative_quotas = false;
        }
        Preset::MicroKernel => {
            p.archive_view.frontier_type = FrontierType::Objective;
            p.archive_view.migration_topology = MigrationTopology::ShinkaElitist {
                protect_island_best: true,
            };
            p.parent_strategy = ParentStrategyKind::SigmoidMadWeighted { lambda: 1.4 };
            p.bandit_kind = BanditKind::AsymmetricUcb;
            p.operator_pool = vec![
                VariationOpKind::Diff,
                VariationOpKind::M3Simplify,
                VariationOpKind::M1Modify,
                VariationOpKind::M2Parameter,
                VariationOpKind::E1Explore,
            ];
            p.bytecode_defaults.enforce_parent_relative_quotas = true;
            p.strict_empty_scope = false;
            p.use_eprocess_gate = true;
        }
        Preset::Portfolio => {
            p.archive_view.qd_container_kind = QdContainerKind::DnsPareto;
            p.parent_strategy = ParentStrategyKind::ParetoFrequency;
            p.bandit_kind = BanditKind::ThompsonSampler;
            p.default_op = VariationOpKind::Diff;
            p.operator_pool = vec![
                VariationOpKind::E1Explore,
                VariationOpKind::Crossover,
                VariationOpKind::GepaMerge,
                VariationOpKind::Diff,
                VariationOpKind::M1Modify,
            ];
            p.bytecode_defaults.enforce_parent_relative_quotas = false;
        }
    }
    p.racing_defaults = PresetRacingDefaults::for_preset(preset).resolve_with_config(cfg);
    if let Some(ref name) = cfg.database.parent_strategy
        && let Some(parsed) = parse_parent_strategy(name, cfg)
    {
        p.parent_strategy = parsed;
    }
    if !cfg.prompt.diff_based_evolution && p.default_op == VariationOpKind::Diff {
        p.default_op = VariationOpKind::FullRewrite;
    }
    p
}

/// Parses a strategy identifier into a typed [`ParentStrategyKind`].
pub(super) fn parse_parent_strategy(
    name: &str,
    cfg: &EvolutionConfig,
) -> Option<ParentStrategyKind> {
    match name.trim().to_ascii_lowercase().as_str() {
        "lexicase" => {
            let cases = if cfg.database.lexicase_cases.is_empty() {
                vec![LexicaseCase {
                    metric: "combined_score".to_owned(),
                    direction: MetricDirection::Max,
                }]
            } else {
                cfg.database
                    .lexicase_cases
                    .iter()
                    .map(|m| LexicaseCase {
                        metric: m.clone(),
                        direction: MetricDirection::Max,
                    })
                    .collect()
            };
            Some(ParentStrategyKind::Lexicase {
                cases,
                epsilon_mode: EpsilonMode::Mad,
            })
        }
        "pareto_frequency" | "pareto" => Some(ParentStrategyKind::ParetoFrequency),
        "sigmoid_mad" => Some(ParentStrategyKind::SigmoidMadWeighted { lambda: 1.0 }),
        "power_law" => Some(ParentStrategyKind::PowerLaw { alpha: 1.0 }),
        "ada_local" => Some(ParentStrategyKind::AdaLocal),
        "norm_uct" => Some(ParentStrategyKind::NormUctLinearDecay {
            lambda_0: 0.1,
            alpha: 0.5,
            max_depth: 10,
            max_evals: cfg.max_iterations,
        }),
        "rank_inverse" => Some(ParentStrategyKind::RankInverse { offset: 0.0 }),
        "pairwise_contrast" => Some(ParentStrategyKind::PairwiseContrast),
        "adaptive_boltzmann" | "boltzmann" => Some(ParentStrategyKind::AdaptiveBoltzmann {
            initial_temp: 1.0,
            sampling_weight_power: 1.0,
        }),
        "three_way" | "three_way_ratio" => Some(ParentStrategyKind::ThreeWayRatio {
            exploration_ratio: cfg.database.exploration_ratio,
            exploitation_ratio: cfg.database.exploitation_ratio,
        }),
        _ => None,
    }
}

/// Parses string-keyed Rhai/policy operator weights into strongly typed [`VariationOpKind`] weights.
pub(super) fn parse_operator_weights(
    map: &BTreeMap<String, f64>,
) -> BTreeMap<VariationOpKind, f64> {
    let mut out = BTreeMap::new();
    for (k, &v) in map {
        if !v.is_finite() || v <= 0.0 {
            continue;
        }
        let op = match k.trim().to_ascii_lowercase().as_str() {
            "diff" => Some(VariationOpKind::Diff),
            "full_rewrite" | "rewrite" => Some(VariationOpKind::FullRewrite),
            "crossover" => Some(VariationOpKind::Crossover),
            "merge3_way" | "merge_3way" => Some(VariationOpKind::Merge3Way),
            "gepa_merge" => Some(VariationOpKind::GepaMerge),
            "reflection" => Some(VariationOpKind::Reflection),
            "e1_explore" | "e1" => Some(VariationOpKind::E1Explore),
            "e2_common" | "e2" => Some(VariationOpKind::E2Common),
            "m1_modify" | "m1" => Some(VariationOpKind::M1Modify),
            "m2_parameter" | "m2" => Some(VariationOpKind::M2Parameter),
            "m3_simplify" | "m3" => Some(VariationOpKind::M3Simplify),
            "reevo_short" | "re_evo_short" => Some(VariationOpKind::ReEvoShort),
            "reevo_long" | "re_evo_long" => Some(VariationOpKind::ReEvoLong),
            "mcts_expand" => Some(VariationOpKind::MctsExpand),
            "tpe_sample" => Some(VariationOpKind::TpeSample),
            "manual" => Some(VariationOpKind::Manual),
            _ => {
                serde_json::from_value::<VariationOpKind>(serde_json::Value::String(k.clone())).ok()
            }
        };
        if let Some(kind) = op {
            out.insert(kind, v);
        }
    }
    out
}

/// Instantiates the island arm bandit scheduler specified by [`BanditKind`].
pub(super) fn build_scheduler(
    kind: BanditKind,
    num_islands: usize,
    seed: u64,
) -> Result<Box<dyn ArmScheduler<IslandId>>> {
    let arms: Vec<IslandId> = (0..num_islands).map(IslandId::new).collect();
    let names: Vec<String> = arms
        .iter()
        .map(|i| format!("island-{}", i.index()))
        .collect();
    let weights = vec![1.0; num_islands];
    Ok(match kind {
        BanditKind::AsymmetricUcb => Box::new(AsymmetricUcb::new(arms, names, seed)),
        BanditKind::ThompsonSampler => Box::new(ThompsonSampler::new(arms, names, seed)),
        BanditKind::FixedWeighted => Box::new(FixedWeighted::new(arms, names, &weights, seed)?),
        BanditKind::DecayedMagnitudeUcb => {
            Box::new(DecayedMagnitudeUcb::new(arms, 0.9, 1.41, 3, seed))
        }
    })
}
