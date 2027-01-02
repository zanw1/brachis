//! Counterexample-Guided Inductive Synthesis (CEGIS) dual-oracle verification,
//! anytime timeout enforcement, adversarial input mutation, delta-debugging shrinking,
//! deduplicated smoke archives, and JSONL auto-latching.

pub mod mutator;
pub mod oracle;
pub mod shrinking;
pub mod smt_check;

pub use mutator::{
    AdversarialHuntReport, AdversarialInputMutator, BRACHIS_CEGIS_CASES_ENV,
    CEGIS_SMOKE_CASES_FILENAME, DEFAULT_MAX_MUTATION_EVALS, DEFAULT_REGRET_THRESHOLD,
    LatchedSmokeCase, MAX_MUTATION_EVALS_CAP, MutatedInput, MutationKind, MutatorConfig,
    cegis_smoke_cases_path, latch_counterexamples_jsonl, load_latched_counterexamples_jsonl,
};
pub use oracle::{
    CegisReport, CegisVerdict, CommandTarget, DualOracleVerifier, OracleConfig,
    OutputToleranceMode, complexity_regret, outputs_match,
};
pub use shrinking::{
    CounterexampleArchive, CounterexampleEntry, CounterexampleShrinker, ShrinkerConfig,
};
pub use smt_check::{
    BvDomainAssumptions, SmtCheckOutcome, verify_bv_equiv, verify_fusion_mask_disjoint,
    verify_rule_smt_or_falsifier,
};
