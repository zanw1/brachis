//! Source-code parsing, diffing, parameter extraction, novelty checks, and 3-way merge.

pub mod blocks;
pub mod diff;
pub mod merge;
pub mod novelty;
pub mod params;

pub use blocks::{
    EvolveBlock, MarkerKind, enforce_evolve_blocks, evolve_marker, has_evolve_blocks,
    parse_evolve_blocks,
};
pub use diff::{
    DiffBlock, apply_diff, apply_diff_blocks, code_sha256, diff_stats, extract_code_language,
    extract_diffs, extract_diffs_with_pattern, format_diff_summary, parse_full_rewrite,
    split_diffs_by_target, unified_diff,
};
pub use merge::{
    MergeResult, MergeTracker, MergeTriplet, ModularCandidate, find_common_ancestors,
    has_desirable_predictors, merge_evolve_blocks, merge_three_way_modules,
};
pub use novelty::{
    LocalNoveltyChecker, LocalNoveltyReport, MinHashSignature, NoveltyIndex, NoveltyPolicy,
    cosine_similarity, exact_shingle_jaccard, levenshtein_distance, normalized_edit_similarity,
    policy_for_operator,
};
pub use params::{
    ParamBinding, ParamCondition, ParamSchema, extract_current_param_values, parse_evolve_params,
    substitute_evolve_params,
};
