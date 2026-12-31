//! Counterexample-Guided Inductive Synthesis (CEGIS) dual-oracle verification,
//! anytime timeout enforcement, delta-debugging shrinking, and deduplicated smoke archives.

pub mod oracle;
pub mod shrinking;

pub use oracle::{
    CegisReport, CegisVerdict, CommandTarget, DualOracleVerifier, OracleConfig, complexity_regret,
};
pub use shrinking::{
    CounterexampleArchive, CounterexampleEntry, CounterexampleShrinker, ShrinkerConfig,
};
