//! Changed-region structural diff ratio and hunk signature helpers for large single-file
//! and multi-file candidates so localized algorithmic rewrites are not masked by unchanged code.

use std::collections::{BTreeMap, BTreeSet};

use similar::{ChangeTag, TextDiff};

use crate::code::novelty::normalize_structural_tokens;

/// Minimum candidate text size (in bytes) above which localized changed-region novelty applies.
pub const LARGE_CANDIDATE_BYTES: usize = 8_192;

/// Minimum structural distance between changed hunk signatures to bypass high global similarity.
pub const MIN_HUNK_DISTINCT_RATIO: f64 = 0.15;

/// Computes the structural token change ratio restricted to the modified diff hunks across
/// single-file or multi-file candidates (`0.0` = identical or literal-only diff, `1.0` = disjoint).
#[must_use]
pub fn changed_region_structural_ratio(
    parent_files: &BTreeMap<String, String>,
    parent_code: &str,
    child_files: &BTreeMap<String, String>,
    child_code: &str,
    language: &str,
) -> f64 {
    if parent_files.is_empty() && child_files.is_empty() {
        return pair_region_structural_ratio(parent_code, child_code, language);
    }
    let mut keys = BTreeSet::new();
    keys.extend(parent_files.keys().cloned());
    keys.extend(child_files.keys().cloned());
    let mut weighted_sum = 0.0;
    let mut total_weight = 0.0;
    for key in keys {
        let old_src = parent_files.get(&key).map_or("", String::as_str);
        let new_src = child_files.get(&key).map_or("", String::as_str);
        if old_src == new_src {
            continue;
        }
        let (old_hunk, new_hunk) = extract_changed_hunk_text(old_src, new_src);
        let ta = normalize_structural_tokens(&old_hunk, language);
        let tb = normalize_structural_tokens(&new_hunk, language);
        if ta == tb {
            continue;
        }
        let weight = ta.len().max(tb.len()).max(1) as f64;
        let ratio = token_change_ratio(&ta, &tb);
        weighted_sum += ratio * weight;
        total_weight += weight;
    }
    if total_weight <= 0.0 {
        0.0
    } else {
        (weighted_sum / total_weight).clamp(0.0, 1.0)
    }
}

/// Extracts normalized structural tokens representing the lines inserted or modified relative to `parent_text`.
#[must_use]
pub fn changed_hunk_signature(parent_text: &str, child_text: &str, language: &str) -> Vec<String> {
    if parent_text == child_text {
        return Vec::new();
    }
    let (_old_hunk, new_hunk) = extract_changed_hunk_text(parent_text, child_text);
    normalize_structural_tokens(&new_hunk, language)
}

/// Computes normalized structural distance in `[0.0, 1.0]` between two hunk token signatures.
#[must_use]
pub fn hunk_structural_distance(sig_a: &[String], sig_b: &[String]) -> f64 {
    if sig_a == sig_b {
        return 0.0;
    }
    if sig_a.is_empty() || sig_b.is_empty() {
        return 1.0;
    }
    let a_refs: Vec<&str> = sig_a.iter().map(String::as_str).collect();
    let b_refs: Vec<&str> = sig_b.iter().map(String::as_str).collect();
    (1.0 - TextDiff::from_slices(&a_refs, &b_refs).ratio() as f64).clamp(0.0, 1.0)
}

/// Returns `true` when `text` represents a large (`> 8_192` bytes) or multi-file candidate snapshot.
#[must_use]
pub fn is_large_or_multifile_text(text: &str) -> bool {
    text.len() > LARGE_CANDIDATE_BYTES || text.contains("=== FILE: ")
}

fn pair_region_structural_ratio(old_src: &str, new_src: &str, language: &str) -> f64 {
    if old_src == new_src {
        return 0.0;
    }
    let (old_hunk, new_hunk) = extract_changed_hunk_text(old_src, new_src);
    let ta = normalize_structural_tokens(&old_hunk, language);
    let tb = normalize_structural_tokens(&new_hunk, language);
    token_change_ratio(&ta, &tb)
}

fn extract_changed_hunk_text(old_src: &str, new_src: &str) -> (String, String) {
    let diff = TextDiff::from_lines(old_src, new_src);
    let mut old_lines = String::new();
    let mut new_lines = String::new();
    for ch in diff.iter_all_changes() {
        match ch.tag() {
            ChangeTag::Delete => old_lines.push_str(ch.value()),
            ChangeTag::Insert => new_lines.push_str(ch.value()),
            ChangeTag::Equal => {}
        }
    }
    (old_lines, new_lines)
}

fn token_change_ratio(ta: &[String], tb: &[String]) -> f64 {
    if ta == tb {
        return 0.0;
    }
    if ta.is_empty() || tb.is_empty() {
        return 1.0;
    }
    let ta_refs: Vec<&str> = ta.iter().map(String::as_str).collect();
    let tb_refs: Vec<&str> = tb.iter().map(String::as_str).collect();
    (1.0 - TextDiff::from_slices(&ta_refs, &tb_refs).ratio() as f64).clamp(0.0, 1.0)
}
