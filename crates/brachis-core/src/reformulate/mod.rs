//! Problem reformulation tools: evaluator contract inspection, algorithmic morphism selection,
//! and MDL primitive extraction across high-scoring candidate programs.

pub mod evaluator_inspector;
pub mod global_kb;
pub mod morphisms;
pub mod primitive_bank;
pub mod primitive_verifier;
mod procedural_norm;
pub mod sketch_ir;

pub use evaluator_inspector::{
    EvaluatorContractDigest, EvaluatorInspector, EvaluatorSourceKind, MAX_DIGEST_SUMMARY_CHARS,
    PenaltyConstant, WeightTerm,
};
pub use global_kb::{GLOBAL_KB_PATH_ENV, GlobalPrimitiveStore, MicroKernelCard};
pub use morphisms::{
    AlgorithmicSkeleton, MorphismQuery, RankedBlueprint, ReformulationBlueprint,
    ReformulationCatalog, ReformulationMorphismKind, ResidualClusterStat, is_tabu_or_dead_end,
};
pub use primitive_bank::{
    CandidateSource, ExtractedPrimitive, PrimitiveBankConfig, PrimitiveExtractionStats, SourceLang,
    VerifiedPrimitiveBank, mdl_compression_utility,
};
pub use primitive_verifier::{PrimitiveVerificationSummary, verify_primitives};
pub use sketch_ir::{
    SketchHoleSpec, SketchQuery, SketchTemplate, SketchTemplateKind, expand_sketches,
    instantiate_sketch,
};
