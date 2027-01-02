//! Counterfactual block-level Total Causal Impact (`TCI`) attribution.
//!
//! Decomposes a candidate edit relative to its parent into discrete diff hunks `h_1..h_m`,
//! constructs single-hunk counterfactuals `tau_cf^(k)` by reverting only hunk `h_k` back to the
//! parent text, and computes:
//!
//! `TCI(h_k) = phi(tau) - phi(tau_cf^(k))`
//!
//! Hunks are ranked descending by `tci_score` with actionable minimal repair hints.

use serde::{Deserialize, Serialize};
use similar::{ChangeTag, TextDiff};

use crate::code::novelty::{detect_new_versioned_symbols, normalize_structural_tokens};
use crate::model::CandidateId;

/// Maximum hunk lines retained verbatim in compact summaries.
const MAX_HUNK_PREVIEW_LINES: usize = 6;
/// Shrinking cap when searching for a minimal violating sub-slice inside a large hunk.
const MAX_SHRINK_STEPS: usize = 16;

/// Extracted contiguous diff hunk between a parent source and candidate source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffHunk {
    /// Zero-based hunk index.
    pub index: usize,
    /// Relative source file path.
    pub file_path: String,
    /// 1-based inclusive candidate line span `(start_line, end_line)`.
    pub line_range: (usize, usize),
    /// Original parent text for this hunk.
    pub old_text: String,
    /// Modified candidate text for this hunk.
    pub new_text: String,
    /// Byte span in the candidate file text that can be reverted to `old_text`.
    pub cand_byte_range: (usize, usize),
}

/// Counterfactual causal impact record for one diff hunk `h_k`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HunkTciAttribution {
    /// Zero-based hunk index.
    pub hunk_index: usize,
    /// Relative source file path.
    pub file_path: String,
    /// 1-based inclusive candidate line span `(start_line, end_line)`.
    pub line_range: (usize, usize),
    /// Total Causal Impact `TCI(h_k) = phi(tau) - phi(tau_cf^(k))` (higher = larger blame).
    pub tci_score: f64,
    /// Violation `phi(tau)` of the full candidate source.
    pub candidate_phi: f64,
    /// Violation `phi(tau_cf^(k))` after reverting only hunk `h_k`.
    pub counterfactual_phi: f64,
    /// Compact single-line summary of the hunk delta.
    pub hunk_summary: String,
    /// Actionable minimal repair hint (shrunk to the offending sub-range when large).
    pub minimal_repair_hint: String,
}

/// Full counterfactual TCI attribution report for a candidate relative to its parent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TciAttributionReport {
    /// Candidate being diagnosed.
    pub candidate_id: CandidateId,
    /// Parent baseline used for counterfactual hunk reversion, if available.
    pub parent_id: Option<CandidateId>,
    /// Total soft-constraint violation `phi(tau)` for the candidate.
    pub total_violation_phi: f64,
    /// Index of the dominant blamed hunk (`None` when `phi == 0.0` or no hunk increased `phi`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dominant_hunk: Option<usize>,
    /// Optional explanatory note (e.g., runtime-only regression when static `phi == 0.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution_note: Option<String>,
    /// Per-hunk attributions ranked descending by `tci_score`.
    pub hunks: Vec<HunkTciAttribution>,
}

/// Extracts discrete contiguous diff hunks between `parent_src` and `cand_src`.
#[must_use]
pub fn extract_diff_hunks(file_path: &str, parent_src: &str, cand_src: &str) -> Vec<DiffHunk> {
    let diff = TextDiff::from_lines(parent_src, cand_src);
    let mut hunks = Vec::new();
    let mut cand_offset = 0usize;
    let mut cand_line = 1usize;

    let mut in_hunk = false;
    let mut hunk_start_byte = 0usize;
    let mut hunk_end_byte = 0usize;
    let mut hunk_start_line = 1usize;
    let mut hunk_end_line = 1usize;
    let mut old_buf = String::new();
    let mut new_buf = String::new();

    for ch in diff.iter_all_changes() {
        let val = ch.value();
        match ch.tag() {
            ChangeTag::Equal => {
                if in_hunk {
                    hunks.push(DiffHunk {
                        index: hunks.len(),
                        file_path: file_path.to_owned(),
                        line_range: (hunk_start_line, hunk_end_line.max(hunk_start_line)),
                        old_text: std::mem::take(&mut old_buf),
                        new_text: std::mem::take(&mut new_buf),
                        cand_byte_range: (hunk_start_byte, hunk_end_byte),
                    });
                    in_hunk = false;
                }
                cand_offset += val.len();
                cand_line += 1;
            }
            ChangeTag::Delete => {
                if !in_hunk {
                    in_hunk = true;
                    hunk_start_byte = cand_offset;
                    hunk_end_byte = cand_offset;
                    hunk_start_line = cand_line;
                    hunk_end_line = cand_line;
                }
                old_buf.push_str(val);
            }
            ChangeTag::Insert => {
                if !in_hunk {
                    in_hunk = true;
                    hunk_start_byte = cand_offset;
                    hunk_start_line = cand_line;
                }
                new_buf.push_str(val);
                cand_offset += val.len();
                hunk_end_byte = cand_offset;
                hunk_end_line = cand_line;
                cand_line += 1;
            }
        }
    }
    if in_hunk {
        hunks.push(DiffHunk {
            index: hunks.len(),
            file_path: file_path.to_owned(),
            line_range: (hunk_start_line, hunk_end_line.max(hunk_start_line)),
            old_text: old_buf,
            new_text: new_buf,
            cand_byte_range: (hunk_start_byte, hunk_end_byte),
        });
    }
    hunks
}

/// Applies a single counterfactual reversion replacing hunk `h_k` in `cand_src` with `old_text`.
#[must_use]
pub fn revert_hunk(cand_src: &str, hunk: &DiffHunk) -> String {
    let (start, end) = hunk.cand_byte_range;
    if start > end || end > cand_src.len() {
        return cand_src.to_owned();
    }
    let mut out = String::with_capacity(
        cand_src
            .len()
            .saturating_sub(end - start)
            .saturating_add(hunk.old_text.len()),
    );
    out.push_str(&cand_src[..start]);
    out.push_str(&hunk.old_text);
    out.push_str(&cand_src[end..]);
    out
}

/// Computes counterfactual `TCI(h_k) = phi(tau) - phi(tau_cf^(k))` across all hunks between
/// `parent_src` and `cand_src`, ranked descending by `tci_score`.
#[must_use]
pub fn compute_counterfactual_tci(
    candidate_id: CandidateId,
    parent_id: Option<CandidateId>,
    file_path: &str,
    parent_src: &str,
    cand_src: &str,
    eval_violation: impl Fn(&str) -> f64,
) -> TciAttributionReport {
    let candidate_phi = sanitize_phi(eval_violation(cand_src));
    if candidate_phi <= 1e-12 {
        return TciAttributionReport {
            candidate_id,
            parent_id,
            total_violation_phi: 0.0,
            dominant_hunk: None,
            attribution_note: Some(
                "no static soft-constraint violation (phi=0.0); regression appears runtime-only"
                    .to_owned(),
            ),
            hunks: Vec::new(),
        };
    }
    let hunks = extract_diff_hunks(file_path, parent_src, cand_src);
    let mut attributions = Vec::with_capacity(hunks.len());

    for hunk in &hunks {
        let cf_src = revert_hunk(cand_src, hunk);
        let counterfactual_phi = sanitize_phi(eval_violation(&cf_src));
        let raw_tci = candidate_phi - counterfactual_phi;
        let tci_score = if raw_tci == 0.0 { 0.0 } else { raw_tci };
        let minimal_repair_hint = if tci_score > 1e-9 {
            shrink_repair_hint(cand_src, hunk, candidate_phi, &eval_violation)
        } else {
            format!(
                "hunk {} at {}:{}..={} did not increase violation phi (TCI={tci_score:+.4}); keep",
                hunk.index, hunk.file_path, hunk.line_range.0, hunk.line_range.1
            )
        };
        attributions.push(HunkTciAttribution {
            hunk_index: hunk.index,
            file_path: hunk.file_path.clone(),
            line_range: hunk.line_range,
            tci_score,
            candidate_phi,
            counterfactual_phi,
            hunk_summary: summarize_hunk(hunk),
            minimal_repair_hint,
        });
    }

    attributions.sort_by(|a, b| {
        b.tci_score
            .total_cmp(&a.tci_score)
            .then_with(|| a.hunk_index.cmp(&b.hunk_index))
    });
    let dominant_hunk = attributions
        .first()
        .filter(|h| h.tci_score > 1e-9)
        .map(|h| h.hunk_index);
    TciAttributionReport {
        candidate_id,
        parent_id,
        total_violation_phi: candidate_phi,
        dominant_hunk,
        attribution_note: None,
        hunks: attributions,
    }
}

/// Pure-Rust static soft-constraint violation estimator `phi(src)` used for offline counterfactual
/// TCI attribution without invoking an external evaluator subprocess.
#[must_use]
pub fn estimate_source_violation(
    parent_src: &str,
    cand_src: &str,
    lang: &str,
    max_code_length: usize,
    max_ast_bloat_ratio: f64,
) -> f64 {
    let mut phi = 0.0;
    if max_code_length > 0 && cand_src.len() > max_code_length {
        phi += (cand_src.len() - max_code_length) as f64 / (max_code_length as f64);
    }
    let parent_tokens = normalize_structural_tokens(parent_src, lang).len();
    let cand_tokens = normalize_structural_tokens(cand_src, lang).len();
    if parent_tokens > 0 && max_ast_bloat_ratio >= 0.0 {
        let growth = (cand_tokens as f64 - parent_tokens as f64) / (parent_tokens as f64);
        if growth > max_ast_bloat_ratio {
            phi += growth - max_ast_bloat_ratio;
        }
    }
    let versioned = detect_new_versioned_symbols(parent_src, cand_src, lang);
    phi += versioned.len() as f64 * 1.5;

    // Penalize unbounded whole-file `.read().split()` bursts introduced relative to parent.
    let count_raw_splits = |s: &str| {
        s.lines()
            .filter(|l| l.contains(".read(") && l.contains(".split("))
            .count()
    };
    let extra_splits = count_raw_splits(cand_src).saturating_sub(count_raw_splits(parent_src));
    phi += extra_splits as f64 * 0.5;

    // Approximate hot-loop identifier density pressure from indented loop bodies.
    let count_long_loop_lines = |s: &str| {
        s.lines()
            .filter(|l| {
                let t = l.trim();
                (t.starts_with("for ") || t.starts_with("while ")) && t.len() > 80
            })
            .count()
    };
    let extra_hot =
        count_long_loop_lines(cand_src).saturating_sub(count_long_loop_lines(parent_src));
    phi += extra_hot as f64 * 0.25;
    phi
}

fn sanitize_phi(phi: f64) -> f64 {
    if phi.is_finite() && phi > 0.0 {
        phi
    } else if phi.is_nan() {
        1.0
    } else {
        0.0
    }
}

fn summarize_hunk(hunk: &DiffHunk) -> String {
    let added = hunk.new_text.lines().count();
    let removed = hunk.old_text.lines().count();
    let first_new = hunk
        .new_text
        .lines()
        .take(MAX_HUNK_PREVIEW_LINES)
        .next()
        .map(str::trim)
        .unwrap_or("");
    let preview: String = first_new.chars().take(60).collect();
    if preview.is_empty() {
        format!("-{removed}/+{added} lines (deletion)")
    } else {
        format!("-{removed}/+{added} lines (`{preview}`)")
    }
}

/// Applies simple binary shrinking on `hunk.new_text` lines to pinpoint the smallest offending
/// sub-slice responsible for the violation increase.
fn shrink_repair_hint(
    cand_src: &str,
    hunk: &DiffHunk,
    candidate_phi: f64,
    eval_violation: &impl Fn(&str) -> f64,
) -> String {
    let lines: Vec<&str> = hunk.new_text.split_inclusive('\n').collect();
    if lines.len() <= 1 {
        return format!(
            "revert or rewrite hunk {} at {}:{}..={} (removes {:.4} violation)",
            hunk.index,
            hunk.file_path,
            hunk.line_range.0,
            hunk.line_range.1,
            (candidate_phi - sanitize_phi(eval_violation(&revert_hunk(cand_src, hunk)))).max(0.0)
        );
    }

    let mut lo = 0usize;
    let mut hi = lines.len();
    let mut steps = 0usize;
    while hi - lo > 1 && steps < MAX_SHRINK_STEPS {
        steps += 1;
        let mid = lo + (hi - lo) / 2;
        let left_cf = replace_slice_with(cand_src, hunk, &lines[mid..hi].concat());
        let right_cf = replace_slice_with(cand_src, hunk, &lines[lo..mid].concat());
        let left_drop = candidate_phi - sanitize_phi(eval_violation(&left_cf));
        let right_drop = candidate_phi - sanitize_phi(eval_violation(&right_cf));
        if left_drop >= right_drop && left_drop > 1e-9 {
            hi = mid;
        } else if right_drop > 1e-9 {
            lo = mid;
        } else {
            break;
        }
    }
    let abs_start = hunk.line_range.0 + lo;
    let abs_end = hunk.line_range.0 + hi.saturating_sub(1);
    let snippet: String = lines[lo].trim().chars().take(48).collect();
    format!(
        "narrowed blame to {}:{}..={} (`{snippet}`): revert or simplify this block to lower phi",
        hunk.file_path, abs_start, abs_end
    )
}

fn replace_slice_with(cand_src: &str, hunk: &DiffHunk, replacement: &str) -> String {
    let (start, end) = hunk.cand_byte_range;
    if start > end || end > cand_src.len() {
        return cand_src.to_owned();
    }
    let mut out = String::with_capacity(cand_src.len());
    out.push_str(&cand_src[..start]);
    out.push_str(replacement);
    out.push_str(&cand_src[end..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counterfactual_tci_ranks_blamed_hunk_first_and_shrinks_hint() {
        let parent = "def a():\n    return 1\n\ndef b():\n    return 2\n";
        let cand = "def a():\n    return 10\n\ndef b():\n    x = open('f').read().split()\n    return len(x)\n";
        let report = compute_counterfactual_tci(
            CandidateId::new(),
            Some(CandidateId::new()),
            "solve.py",
            parent,
            cand,
            |src| estimate_source_violation(parent, src, "python", 0, 10.0),
        );
        assert_eq!(report.hunks.len(), 2);
        assert!(report.total_violation_phi > 0.0);
        assert!(
            report.hunks[0].tci_score > report.hunks[1].tci_score,
            "expected violating hunk ranked first: {:?}",
            report.hunks
        );
        assert!(report.hunks[0].minimal_repair_hint.contains("read()"));
        assert!(report.hunks[1].tci_score.abs() < 1e-9);
        assert_eq!(report.dominant_hunk, Some(1));
    }

    #[test]
    fn zero_phi_does_not_blame_docstring_hunk() {
        let parent = "\"\"\"old doc\"\"\"\ndef f():\n    return 1\n";
        let cand = "\"\"\"new doc\"\"\"\ndef f():\n    return 2\n";
        let report = compute_counterfactual_tci(
            CandidateId::new(),
            Some(CandidateId::new()),
            "solve.py",
            parent,
            cand,
            |_| -0.0,
        );
        assert_eq!(report.total_violation_phi.to_bits(), 0.0_f64.to_bits());
        assert_eq!(report.dominant_hunk, None);
        assert!(report.hunks.is_empty());
        assert!(
            report
                .attribution_note
                .as_deref()
                .is_some_and(|n| n.contains("runtime-only"))
        );
    }
}
