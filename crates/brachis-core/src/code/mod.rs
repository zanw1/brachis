//! Source-code parsing, diffing, parameter extraction, novelty checks, and 3-way merge.

pub mod blocks;
pub mod diff;
pub mod diff_novelty;
pub mod local_variation;
pub mod merge;
pub mod novelty;
pub mod params;

pub use blocks::{
    EvolveBlock, MarkerKind, enforce_evolve_blocks, evolve_marker, has_evolve_blocks,
    immutable_regions_identical, parse_evolve_blocks,
};
pub use diff::{
    DiffBlock, apply_diff, apply_diff_blocks, code_sha256, diff_stats, extract_code_language,
    extract_diffs, extract_diffs_with_pattern, format_diff_summary, parse_full_rewrite,
    split_diffs_by_target, unified_diff,
};
pub use diff_novelty::{
    LARGE_CANDIDATE_BYTES, MIN_HUNK_DISTINCT_RATIO, changed_hunk_signature,
    changed_region_structural_ratio, hunk_structural_distance, is_large_or_multifile_text,
};
pub use local_variation::{
    AegraphSimplifyOutput, MergeConflict, MergeUnitProvenance, ParameterPerturbOutput,
    ThreeWayMergeOutput, apply_aegraph_simplify, gepa_three_way_merge, gepa_three_way_merge_scored,
    perturb_parameters,
};
pub use merge::{
    FileMergeMember, MergeResult, MergeTracker, MergeTriplet, ModularCandidate, SourceMergeMember,
    find_common_ancestors, has_desirable_predictors, merge_candidate_files, merge_evolve_blocks,
    merge_source_sections, merge_three_way_modules, split_top_level_sections,
};
pub use novelty::{
    LocalNoveltyChecker, LocalNoveltyReport, MinHashSignature, NoveltyIndex, NoveltyPolicy,
    canonical_candidate_text, cosine_similarity, detect_new_versioned_symbols,
    exact_shingle_jaccard, is_literal_only_diff, levenshtein_distance, normalized_edit_similarity,
    policy_for_operator, structural_change_ratio, weighted_structural_change_ratio,
};
pub use params::{
    ParamBinding, ParamCondition, ParamSchema, extract_current_param_values, parse_evolve_params,
    substitute_evolve_params,
};
