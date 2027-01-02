//! Counterfactual block-level Total Causal Impact (`TCI`) attribution.
//!
//! Decomposes a candidate edit relative to its parent into discrete diff hunks `h_1..h_m`,
//! constructs single-hunk counterfactuals `tau_cf^(k)` by reverting only hunk `h_k` back to the
//! parent text, and computes:
//!
//! `TCI(h_k) = phi(tau) - phi(tau_cf^(k))`
//!
//! Hunks are ranked descending by `tci_score` with actionable minimal repair hints.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use similar::{ChangeTag, TextDiff};

use crate::code::novelty::{detect_new_versioned_symbols, normalize_structural_tokens};
use crate::model::CandidateId;

/// Maximum hunk lines retained verbatim in compact summaries.
const MAX_HUNK_PREVIEW_LINES: usize = 6;
/// Shrinking cap when searching for a minimal violating sub-slice inside a large hunk.
const MAX_SHRINK_STEPS: usize = 16;
/// CPython `LOAD_FAST_LOAD_FAST` superinstruction fast-local slot window.
const CPYTHON_HOT_LOCAL_SLOT_LIMIT: usize = 16;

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
    /// Empirical score delta (`reverted_score - candidate_score` or `parent_score - forward_score`);
    /// positive indicates hunk caused regression, negative indicates hunk individually improved score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empirical_score_delta: Option<f64>,
    /// Empirical counterfactual per-phase timing deltas in milliseconds.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub phase_deltas_ms: BTreeMap<String, f64>,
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
    /// Hunk indices that individually improved primary score (`tci_score < -1e-9`) and can be salvaged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub salvageable_hunks: Vec<usize>,
    /// `true` when computed via live empirical counterfactual evaluation rather than static `phi`.
    #[serde(default)]
    pub empirical_mode: bool,
}

/// Extracts discrete contiguous diff hunks between `parent_src` and `cand_src`.
#[must_use]
pub fn extract_diff_hunks(file_path: &str, parent_src: &str, cand_src: &str) -> Vec<DiffHunk> {
    extract_diff_hunks_with_parent_spans(file_path, parent_src, cand_src)
        .into_iter()
        .map(|(hunk, _)| hunk)
        .collect()
}

fn extract_diff_hunks_with_parent_spans(
    file_path: &str,
    parent_src: &str,
    cand_src: &str,
) -> Vec<(DiffHunk, (usize, usize))> {
    let diff = TextDiff::from_lines(parent_src, cand_src);
    let mut hunks = Vec::new();
    let mut parent_offset = 0usize;
    let mut cand_offset = 0usize;
    let mut cand_line = 1usize;

    let mut in_hunk = false;
    let mut parent_start_byte = 0usize;
    let mut parent_end_byte = 0usize;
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
                    hunks.push((
                        DiffHunk {
                            index: hunks.len(),
                            file_path: file_path.to_owned(),
                            line_range: (hunk_start_line, hunk_end_line.max(hunk_start_line)),
                            old_text: std::mem::take(&mut old_buf),
                            new_text: std::mem::take(&mut new_buf),
                            cand_byte_range: (hunk_start_byte, hunk_end_byte),
                        },
                        (parent_start_byte, parent_end_byte),
                    ));
                    in_hunk = false;
                }
                parent_offset += val.len();
                cand_offset += val.len();
                cand_line += 1;
            }
            ChangeTag::Delete => {
                if !in_hunk {
                    in_hunk = true;
                    parent_start_byte = parent_offset;
                    hunk_start_byte = cand_offset;
                    hunk_end_byte = cand_offset;
                    hunk_start_line = cand_line;
                    hunk_end_line = cand_line;
                }
                old_buf.push_str(val);
                parent_offset += val.len();
                parent_end_byte = parent_offset;
            }
            ChangeTag::Insert => {
                if !in_hunk {
                    in_hunk = true;
                    parent_start_byte = parent_offset;
                    parent_end_byte = parent_offset;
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
        hunks.push((
            DiffHunk {
                index: hunks.len(),
                file_path: file_path.to_owned(),
                line_range: (hunk_start_line, hunk_end_line.max(hunk_start_line)),
                old_text: old_buf,
                new_text: new_buf,
                cand_byte_range: (hunk_start_byte, hunk_end_byte),
            },
            (parent_start_byte, parent_end_byte),
        ));
    }
    hunks
}

fn apply_hunk_forward(parent_src: &str, parent_span: (usize, usize), hunk: &DiffHunk) -> String {
    let (start, end) = parent_span;
    if start > end || end > parent_src.len() {
        return parent_src.to_owned();
    }
    let mut out = String::with_capacity(
        parent_src
            .len()
            .saturating_sub(end - start)
            .saturating_add(hunk.new_text.len()),
    );
    out.push_str(&parent_src[..start]);
    out.push_str(&hunk.new_text);
    out.push_str(&parent_src[end..]);
    out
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
            salvageable_hunks: Vec::new(),
            empirical_mode: false,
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
            empirical_score_delta: None,
            phase_deltas_ms: BTreeMap::new(),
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
        salvageable_hunks: Vec::new(),
        empirical_mode: false,
    }
}

/// Computes empirical counterfactual `TCI(h_k)` by actually evaluating single-hunk reversions
/// `revert_hunk(cand_src, hunk)` (falling back to forward single-hunk application from
/// `parent_src` when coupled syntax makes reversion un-evaluable).
///
/// Sign convention:
/// - Positive `tci_score = reverted_score - candidate_score` (or `parent_score - forward_score`)
///   means hunk `h_k` caused a score regression (highest becomes `dominant_hunk`).
/// - Negative `tci_score < -1e-9` means hunk `h_k` individually improved score and is recorded
///   in `salvageable_hunks`.
#[must_use]
pub fn compute_empirical_counterfactual_tci<F>(
    candidate_id: CandidateId,
    parent_id: Option<CandidateId>,
    file_path: &str,
    parent_src: &str,
    cand_src: &str,
    candidate_score: f64,
    mut eval_candidate: F,
) -> TciAttributionReport
where
    F: FnMut(&str) -> Option<(f64, BTreeMap<String, f64>)>,
{
    let hunks = extract_diff_hunks_with_parent_spans(file_path, parent_src, cand_src);
    if hunks.is_empty() {
        return TciAttributionReport {
            candidate_id,
            parent_id,
            total_violation_phi: 0.0,
            dominant_hunk: None,
            attribution_note: Some("no diff hunks between parent and candidate".to_owned()),
            hunks: Vec::new(),
            salvageable_hunks: Vec::new(),
            empirical_mode: true,
        };
    }

    let mut cand_phases_cache: Option<Option<BTreeMap<String, f64>>> = None;
    let mut parent_eval_cache: Option<Option<(f64, BTreeMap<String, f64>)>> = None;
    let mut attributions = Vec::with_capacity(hunks.len());

    for (hunk, parent_span) in &hunks {
        let cf_src = revert_hunk(cand_src, hunk);
        let backward_res = eval_candidate(&cf_src).filter(|(s, _)| s.is_finite());

        let (tci_score, emp_delta, phase_deltas_ms, minimal_repair_hint) = if let Some((
            rev_score,
            rev_phases,
        )) = backward_res
        {
            let raw = rev_score - candidate_score;
            let tci = if raw == 0.0 { 0.0 } else { raw };
            let phase_deltas = if rev_phases.is_empty() {
                BTreeMap::new()
            } else {
                let cand_phases = cand_phases_cache
                    .get_or_insert_with(|| eval_candidate(cand_src).map(|(_, p)| p));
                compute_phase_deltas(&rev_phases, cand_phases.as_ref())
            };
            let hint = format_empirical_hint(hunk, tci, false);
            (tci, Some(tci), phase_deltas, hint)
        } else {
            // Coupled syntax fallback: apply only this hunk onto `parent_src`.
            let fwd_src = apply_hunk_forward(parent_src, *parent_span, hunk);
            let parent_base = parent_eval_cache
                .get_or_insert_with(|| eval_candidate(parent_src).filter(|(s, _)| s.is_finite()))
                .clone();
            let fwd_res = eval_candidate(&fwd_src).filter(|(s, _)| s.is_finite());
            if let (Some((p_score, p_phases)), Some((fwd_score, fwd_phases))) =
                (parent_base, fwd_res)
            {
                let raw = p_score - fwd_score;
                let tci = if raw == 0.0 { 0.0 } else { raw };
                let phase_deltas = if fwd_phases.is_empty() {
                    BTreeMap::new()
                } else {
                    compute_phase_deltas(&p_phases, Some(&fwd_phases))
                };
                let hint = format_empirical_hint(hunk, tci, true);
                (tci, Some(tci), phase_deltas, hint)
            } else {
                (
                    0.0,
                    None,
                    BTreeMap::new(),
                    format!(
                        "hunk {} at {}:{}..={} could not be evaluated in isolation (coupled syntax)",
                        hunk.index, hunk.file_path, hunk.line_range.0, hunk.line_range.1
                    ),
                )
            }
        };

        let cand_phi = tci_score.max(0.0);
        attributions.push(HunkTciAttribution {
            hunk_index: hunk.index,
            file_path: hunk.file_path.clone(),
            line_range: hunk.line_range,
            tci_score,
            candidate_phi: cand_phi,
            counterfactual_phi: 0.0,
            hunk_summary: summarize_hunk(hunk),
            minimal_repair_hint,
            empirical_score_delta: emp_delta,
            phase_deltas_ms,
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
    let mut salvageable: Vec<(f64, usize)> = attributions
        .iter()
        .filter(|h| h.tci_score < -1e-9)
        .map(|h| (h.tci_score, h.hunk_index))
        .collect();
    salvageable.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let salvageable_hunks = salvageable.into_iter().map(|(_, idx)| idx).collect();
    let total_violation_phi: f64 = attributions.iter().map(|h| h.tci_score.max(0.0)).sum();

    TciAttributionReport {
        candidate_id,
        parent_id,
        total_violation_phi,
        dominant_hunk,
        attribution_note: None,
        hunks: attributions,
        salvageable_hunks,
        empirical_mode: true,
    }
}

fn compute_phase_deltas(
    reverted_phases: &BTreeMap<String, f64>,
    baseline_phases: Option<&BTreeMap<String, f64>>,
) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    let Some(base) = baseline_phases else {
        return out;
    };
    for (k, &rev_ms) in reverted_phases {
        if let Some(&base_ms) = base.get(k)
            && rev_ms.is_finite()
            && base_ms.is_finite()
        {
            let diff = rev_ms - base_ms;
            if diff.abs() > 1e-9 {
                out.insert(k.clone(), diff);
            }
        }
    }
    out
}

fn format_empirical_hint(hunk: &DiffHunk, tci: f64, forward_mode: bool) -> String {
    let mode_tag = if forward_mode {
        "forward-isolated"
    } else {
        "counterfactual-revert"
    };
    if tci > 1e-9 {
        format!(
            "revert hunk {} at {}:{}..={} (reverting recovers +{tci:.4} score; {mode_tag})",
            hunk.index, hunk.file_path, hunk.line_range.0, hunk.line_range.1
        )
    } else if tci < -1e-9 {
        let gain = -tci;
        format!(
            "keep/salvage hunk {} at {}:{}..={} (individually adds +{gain:.4} score; reverting loses -{gain:.4}; {mode_tag})",
            hunk.index, hunk.file_path, hunk.line_range.0, hunk.line_range.1
        )
    } else {
        format!(
            "hunk {} at {}:{}..={} had neutral empirical impact (delta={tci:+.4}; {mode_tag})",
            hunk.index, hunk.file_path, hunk.line_range.0, hunk.line_range.1
        )
    }
}

/// Pure-Rust static soft-constraint violation estimator `phi(src)` based strictly on configured
/// limits (`max_code_length`, `max_ast_bloat_ratio`, `detect_new_versioned_symbols`, and Python
/// hot-local slot excess above the 16-slot `LOAD_FAST_LOAD_FAST` window).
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

    if lang.to_ascii_lowercase().contains("py") {
        let parent_excess = python_hot_local_slot_excess(parent_src);
        let cand_excess = python_hot_local_slot_excess(cand_src);
        let delta_excess = cand_excess.saturating_sub(parent_excess);
        if delta_excess > 0 {
            phi += delta_excess as f64 * 0.25;
        }
    }
    phi
}

/// Pure-Rust Python hot-loop local-variable slot excess estimator above the 16-slot
/// CPython `LOAD_FAST_LOAD_FAST` superinstruction window.
fn python_hot_local_slot_excess(src: &str) -> usize {
    let lines: Vec<&str> = src.lines().collect();
    let mut max_excess = 0usize;
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim_start();
        let def_indent = line.len() - trimmed.len();
        if trimmed.starts_with("def ") || trimmed.starts_with("async def ") {
            let mut locals = BTreeSet::new();
            if let (Some(lp), Some(rp)) = (trimmed.find('('), trimmed.rfind(')'))
                && rp > lp
            {
                for param in trimmed[lp + 1..rp].split(',') {
                    let name = param
                        .trim()
                        .trim_start_matches('*')
                        .split([':', '='])
                        .next()
                        .unwrap_or("")
                        .trim();
                    if is_py_local_ident(name) {
                        locals.insert(name.to_owned());
                    }
                }
            }
            let mut loop_indents: Vec<usize> = Vec::new();
            let mut has_nested_loop = false;
            i += 1;
            while i < lines.len() {
                let body_line = lines[i];
                let body_trim = body_line.trim_start();
                if body_trim.is_empty() || body_trim.starts_with('#') {
                    i += 1;
                    continue;
                }
                let indent = body_line.len() - body_trim.len();
                if indent <= def_indent {
                    break;
                }
                while loop_indents.last().is_some_and(|&li| indent <= li) {
                    loop_indents.pop();
                }
                if body_trim.starts_with("for ")
                    || body_trim.starts_with("async for ")
                    || body_trim.starts_with("while ")
                {
                    if !loop_indents.is_empty() {
                        has_nested_loop = true;
                    }
                    loop_indents.push(indent);
                    if let Some(after_for) = body_trim
                        .strip_prefix("for ")
                        .or_else(|| body_trim.strip_prefix("async for "))
                        && let Some((lhs, _)) = after_for.split_once(" in ")
                    {
                        collect_py_targets(lhs, &mut locals);
                    }
                } else if let Some(lhs) = extract_py_assign_lhs(body_trim) {
                    collect_py_targets(lhs, &mut locals);
                }
                i += 1;
            }
            if has_nested_loop {
                max_excess =
                    max_excess.max(locals.len().saturating_sub(CPYTHON_HOT_LOCAL_SLOT_LIMIT));
            }
        } else {
            i += 1;
        }
    }
    max_excess
}

fn extract_py_assign_lhs(stmt: &str) -> Option<&str> {
    if stmt.starts_with("if ")
        || stmt.starts_with("elif ")
        || stmt.starts_with("return ")
        || stmt.starts_with("assert ")
        || stmt.starts_with("raise ")
    {
        return None;
    }
    let bytes = stmt.as_bytes();
    for idx in 0..bytes.len() {
        if bytes[idx] == b'=' {
            let prev = idx.checked_sub(1).map(|p| bytes[p]);
            let next = bytes.get(idx + 1).copied();
            if matches!(prev, Some(b'=' | b'!' | b'<' | b'>')) || next == Some(b'=') {
                continue;
            }
            let raw = stmt[..idx].trim_end();
            let stripped = raw
                .trim_end_matches(['+', '-', '*', '/', '%', '&', '|', '^', '<', '>'])
                .trim_end();
            let before_annot = stripped.split(':').next().unwrap_or(stripped).trim();
            if !before_annot.is_empty() {
                return Some(before_annot);
            }
            break;
        }
    }
    None
}

fn collect_py_targets(lhs: &str, out: &mut BTreeSet<String>) {
    for part in lhs.split([',', '(', ')', '[', ']']) {
        let tok = part.trim();
        if !tok.contains('.') && is_py_local_ident(tok) {
            out.insert(tok.to_owned());
        }
    }
}

fn is_py_local_ident(tok: &str) -> bool {
    let mut chars = tok.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return false;
    }
    !matches!(
        tok,
        "_" | "None"
            | "True"
            | "False"
            | "and"
            | "or"
            | "not"
            | "in"
            | "is"
            | "for"
            | "while"
            | "if"
            | "else"
            | "def"
            | "class"
            | "return"
    )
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
        let cand = "def a():\n    return 9\n\ndef b():\n    padding = 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'\n    return len(padding)\n";
        let report = compute_counterfactual_tci(
            CandidateId::new(),
            Some(CandidateId::new()),
            "solve.py",
            parent,
            cand,
            |src| estimate_source_violation(parent, src, "python", 80, 10.0),
        );
        assert_eq!(report.hunks.len(), 2);
        assert!(report.total_violation_phi > 0.0);
        assert!(
            report.hunks[0].tci_score > report.hunks[1].tci_score,
            "expected violating hunk ranked first: {:?}",
            report.hunks
        );
        assert!(report.hunks[0].minimal_repair_hint.contains("padding"));
        assert!(report.hunks[1].tci_score.abs() < 1e-9);
        assert_eq!(report.dominant_hunk, Some(1));
        assert!(!report.empirical_mode);
    }

    #[test]
    fn estimate_source_violation_drops_regex_heuristics_and_checks_hot_locals() {
        let parent = "def solve(n):\n    return n\n";
        let with_read_split = "def solve(n):\n    x = open('f').read().split()\n    for a_very_long_loop_identifier_name_over_eighty_characters_long_for_testing_purposes in x:\n        pass\n    return len(x)\n";
        let phi_no_limits = estimate_source_violation(parent, with_read_split, "python", 0, 10.0);
        assert_eq!(
            phi_no_limits, 0.0,
            "static regex penalties must be removed; got {phi_no_limits}"
        );

        let mut hot_fn = String::from("def hot(n):\n");
        for k in 0..19 {
            hot_fn.push_str(&format!("    v{k} = {k}\n"));
        }
        hot_fn.push_str("    for i in range(n):\n        for j in range(n):\n            v0 += i + j\n    return v0\n");
        let phi_hot = estimate_source_violation(parent, &hot_fn, "python", 0, 100.0);
        assert!(
            phi_hot > 0.0,
            "expected positive phi for >16 Python hot-loop local slots"
        );
    }

    #[test]
    fn empirical_tci_identifies_regressing_hunk_and_salvages_good_hunk() {
        let parent = "def fast_path():\n    return 10\n\ndef slow_path():\n    return 10\n";
        let cand = "def fast_path():\n    return 25\n\ndef slow_path():\n    return 1\n";
        let eval_fn = |src: &str| -> Option<(f64, BTreeMap<String, f64>)> {
            let mut score = 0.0;
            let mut solve_ms = 100.0;
            if src.contains("return 25") {
                score += 25.0;
                solve_ms -= 20.0;
            } else {
                score += 10.0;
            }
            if src.contains("return 1\n") {
                score += 1.0;
                solve_ms += 40.0;
            } else {
                score += 10.0;
            }
            Some((score, BTreeMap::from([("solve_ms".to_owned(), solve_ms)])))
        };
        let (cand_score, _) = eval_fn(cand).unwrap();
        let report = compute_empirical_counterfactual_tci(
            CandidateId::new(),
            Some(CandidateId::new()),
            "solve.py",
            parent,
            cand,
            cand_score,
            eval_fn,
        );
        assert!(report.empirical_mode);
        assert_eq!(report.dominant_hunk, Some(1));
        assert_eq!(report.salvageable_hunks, vec![0]);
        assert!(report.hunks[0].tci_score > 0.0);
        assert!(
            report.hunks[0]
                .empirical_score_delta
                .is_some_and(|d| d > 0.0)
        );
        assert!(report.hunks[1].tci_score < 0.0);
        assert!(report.hunks[0].phase_deltas_ms.contains_key("solve_ms"));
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
