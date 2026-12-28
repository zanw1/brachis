//! Parent selection strategies, multi-armed bandit schedulers, AdaEvolve adaptation,
//! and EvoX sliding-window + Rhai-sandboxed strategy evolution.

pub mod adaevolve;
pub mod bandit;
pub mod evox;
pub mod parent;

pub use adaevolve::{AdaEvolveController, AdaptiveIslandState};
pub use bandit::{
    AsymmetricUcb, BanditCore, BanditStateCodec, DecayedMagnitudeUcb, FixedWeighted,
    ReliabilityTracker, ThompsonSampler, logadd, logdiffexp, logexpm1,
};
pub use evox::{
    PolicyEvalResult, RhaiPolicySandbox, StrategyPolicyIr, WindowMonitor,
    frontier_weighted_fitness, frontier_weighted_fitness_raw_log, policy_script_hash,
    validate_policy_ir,
};
pub use parent::{
    ParentStrategyKind, UnifiedParentSelector, power_law_probs, rank_inverse_probs,
    sigmoid_mad_weights, stable_sigmoid,
};
