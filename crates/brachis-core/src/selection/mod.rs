//! Parent selection strategies, multi-armed bandit schedulers, AdaEvolve adaptation,
//! and EvoX sliding-window + Rhai-sandboxed strategy evolution.

pub mod adaevolve;
pub mod bandit;
pub mod boltzmann;
pub mod evox;
pub mod operator_bandit;
pub mod paradigm;
pub mod parent;

pub use adaevolve::{AdaEvolveController, AdaParadigmEntry, AdaParadigmPool, AdaptiveIslandState};
pub use bandit::{
    AsymmetricUcb, BanditCore, BanditStateCodec, DecayedMagnitudeUcb, FixedWeighted,
    ReliabilityTracker, ThompsonSampler, logadd, logdiffexp, logexpm1,
};
pub use boltzmann::BoltzmannSelectorState;
pub use evox::{
    PolicyEvalResult, RhaiPolicySandbox, StrategyPolicyIr, WindowMonitor,
    frontier_weighted_fitness, policy_script_hash, validate_policy_ir,
};
pub use operator_bandit::{
    BREAKTHROUGH_OPERATORS, OPERATOR_BANDIT_STATE_KEY, OperatorArmStats, OperatorBandit,
    OperatorBanditPolicy, RECOVERY_PROBE_FLOOR,
};
pub use paradigm::{
    BottleneckItem, ParadigmScheduler, SearchModeDirective, SpecialistPair,
    compute_amdahl_attribution, find_disjoint_specialist_pair,
};
pub use parent::{
    ParentStrategyKind, UnifiedParentSelector, power_law_probs, rank_inverse_probs,
    sigmoid_mad_weights, stable_sigmoid,
};
