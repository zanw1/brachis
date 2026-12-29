//! Problem reformulation tools: evaluator contract inspection, algorithmic morphism selection,
//! and MDL primitive extraction across high-scoring candidate programs.

pub mod evaluator_inspector;
pub mod morphisms;
pub mod primitive_bank;

pub use evaluator_inspector::{
    EvaluatorContractDigest, EvaluatorInspector, EvaluatorSourceKind, MAX_DIGEST_SUMMARY_CHARS,
    PenaltyConstant, WeightTerm,
};
pub use morphisms::{
    AlgorithmicSkeleton, MorphismQuery, RankedBlueprint, ReformulationBlueprint,
    ReformulationCatalog, ReformulationMorphismKind, ResidualClusterStat, is_tabu_or_dead_end,
};
pub use primitive_bank::{
    CandidateSource, ExtractedPrimitive, PrimitiveBankConfig, SourceLang, VerifiedPrimitiveBank,
    mdl_compression_utility,
};
