//! `EVOLVE-BLOCK-START` / `EVOLVE-BLOCK-END` parsing and byte-identical enforcement.

use crate::error::{BrachisError, Result};

const MARKER_PREFIXES: [&str; 2] = ["BRACHIS-BLOCK-", "EVOLVE-BLOCK-"];
type ByteSpan = (usize, usize);

/// Kind of block marker discovered on a source line (`BRACHIS-BLOCK-*` or legacy `EVOLVE-BLOCK-*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerKind {
    Start,
    End,
}

/// Parsed editable region bounded by `BRACHIS-BLOCK-START`/`END` (or legacy `EVOLVE-BLOCK-*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvolveBlock {
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
    pub content_start_byte: usize,
    pub content_end_byte: usize,
}

/// Detects a block marker line across `#`, `//`, `/*`, `--`, `%`, `<!--`, etc.
pub fn evolve_marker(line: &str) -> Option<MarkerKind> {
    if !MARKER_PREFIXES.iter().any(|p| line.contains(p)) {
        return None;
    }
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let rest = trimmed.trim_start_matches(|c: char| !c.is_alphanumeric() && c != '_');
    for prefix in MARKER_PREFIXES {
        if let Some(after) = rest.strip_prefix(prefix) {
            if let Some(t) = after.strip_prefix("START")
                && is_word_boundary(t)
            {
                return Some(MarkerKind::Start);
            }
            if let Some(t) = after.strip_prefix("END")
                && is_word_boundary(t)
            {
                return Some(MarkerKind::End);
            }
        }
        if trimmed.contains(&format!("# {prefix}START")) {
            return Some(MarkerKind::Start);
        }
        if trimmed.contains(&format!("# {prefix}END")) {
            return Some(MarkerKind::End);
        }
    }
    None
}

#[inline]
fn is_word_boundary(tail: &str) -> bool {
    tail.chars()
        .next()
        .is_none_or(|c| !c.is_alphanumeric() && c != '_')
}

fn find_next_marker_offset(haystack: &str) -> Option<usize> {
    MARKER_PREFIXES
        .iter()
        .filter_map(|p| haystack.find(p))
        .min()
}

/// Jumps directly between lines containing `BRACHIS-BLOCK-` or `EVOLVE-BLOCK-`, avoiding full line splitting.
fn visit_markers(code: &str, mut f: impl FnMut(usize, usize, MarkerKind) -> bool) {
    let mut pos = 0;
    while let Some(rel) = find_next_marker_offset(&code[pos..]) {
        let abs = pos + rel;
        let line_start = code[..abs].rfind('\n').map_or(0, |i| i + 1);
        let line_end = code[abs..].find('\n').map_or(code.len(), |i| abs + i + 1);
        if let Some(kind) = evolve_marker(&code[line_start..line_end])
            && !f(line_start, line_end, kind)
        {
            return;
        }
        pos = line_end;
    }
}

/// Returns true if `code` contains at least one well-formed evolve block pair.
pub fn has_evolve_blocks(code: &str) -> bool {
    split_region_bytes(code).is_some_and(|(_, blocks)| !blocks.is_empty())
}

/// Parses all well-formed `EVOLVE-BLOCK-START` / `EVOLVE-BLOCK-END` pairs (lenient on stray markers).
pub fn parse_evolve_blocks(code: &str) -> Vec<EvolveBlock> {
    let (mut blocks, mut open, mut counted, mut line_idx) = (Vec::new(), None, 0usize, 0usize);
    visit_markers(code, |line_start, line_end, kind| {
        line_idx += code.as_bytes()[counted..line_start]
            .iter()
            .filter(|&&b| b == b'\n')
            .count();
        counted = line_start;
        match kind {
            MarkerKind::Start => open = Some((line_idx, line_end)),
            MarkerKind::End => {
                if let Some((start_line, cs)) = open.take() {
                    let raw = &code[cs..line_start];
                    let content = raw
                        .strip_suffix("\r\n")
                        .or_else(|| raw.strip_suffix('\n'))
                        .unwrap_or(raw);
                    blocks.push(EvolveBlock {
                        start_line,
                        end_line: line_idx,
                        content: content.to_owned(),
                        content_start_byte: cs,
                        content_end_byte: line_start,
                    });
                }
            }
        }
        true
    });
    blocks
}

fn split_region_bytes(code: &str) -> Option<(Vec<ByteSpan>, Vec<ByteSpan>)> {
    if !MARKER_PREFIXES.iter().any(|p| code.contains(p)) {
        return None;
    }
    let (mut outside, mut blocks) = (Vec::with_capacity(4), Vec::with_capacity(4));
    let (mut seg_start, mut open, mut ok) = (0usize, None, true);
    visit_markers(code, |ls, le, kind| match kind {
        MarkerKind::Start if open.is_none() => {
            outside.push((seg_start, le));
            open = Some(le);
            true
        }
        MarkerKind::End => match open.take() {
            Some(cs) => {
                blocks.push((cs, ls));
                seg_start = ls;
                true
            }
            None => {
                ok = false;
                false
            }
        },
        _ => {
            ok = false;
            false
        }
    });
    if !ok || open.is_some() {
        return None;
    }
    outside.push((seg_start, code.len()));
    Some((outside, blocks))
}

/// Restores every byte outside `EVOLVE-BLOCK` regions from `original_code`.
pub fn enforce_evolve_blocks(original_code: &str, new_code: &str) -> Result<String> {
    let Some((orig_out, orig_blk)) = split_region_bytes(original_code) else {
        return Ok(new_code.to_owned());
    };
    if orig_blk.is_empty() {
        return Ok(new_code.to_owned());
    }
    let Some((_, prop_blk)) = split_region_bytes(new_code) else {
        return Err(BrachisError::Validation(format!(
            "EVOLVE-BLOCK markers were changed or removed; expected {} evolve block(s)",
            orig_blk.len()
        )));
    };
    if prop_blk.len() != orig_blk.len() {
        return Err(BrachisError::Validation(format!(
            "EVOLVE-BLOCK markers were changed or removed; expected {} evolve block(s), found {}",
            orig_blk.len(),
            prop_blk.len()
        )));
    }
    let mut out = String::with_capacity(new_code.len().max(original_code.len()));
    for (&(os, oe), &(bs, be)) in orig_out.iter().zip(prop_blk.iter()) {
        out.push_str(&original_code[os..oe]);
        out.push_str(&new_code[bs..be]);
    }
    let &(ls, le) = orig_out.last().expect("outside spans non-empty");
    out.push_str(&original_code[ls..le]);
    Ok(out)
}

/// Returns `true` if all regions outside `EVOLVE-BLOCK` markers match byte-for-byte.
pub fn immutable_regions_identical(original_code: &str, candidate_code: &str) -> bool {
    let Some((orig_out, orig_blk)) = split_region_bytes(original_code) else {
        return true;
    };
    if orig_blk.is_empty() {
        return true;
    }
    let Some((cand_out, cand_blk)) = split_region_bytes(candidate_code) else {
        return false;
    };
    cand_blk.len() == orig_blk.len()
        && orig_out
            .iter()
            .zip(cand_out.iter())
            .all(|(&(os, oe), &(cs, ce))| original_code[os..oe] == candidate_code[cs..ce])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multiple_comment_styles() {
        let src = "\
// header
// EVOLVE-BLOCK-START
fn a() -> i32 { 1 }
// EVOLVE-BLOCK-END
-- sql header
-- EVOLVE-BLOCK-START
SELECT 1;
-- EVOLVE-BLOCK-END
/* block */
/* EVOLVE-BLOCK-START */
int x = 2;
/* EVOLVE-BLOCK-END */
x = 0  # EVOLVE-BLOCK-START
x = 3
# EVOLVE-BLOCK-END
";
        let blocks = parse_evolve_blocks(src);
        assert_eq!(blocks.len(), 4);
        assert_eq!(blocks[0].content, "fn a() -> i32 { 1 }");
        assert_eq!(blocks[1].content, "SELECT 1;");
        assert_eq!(blocks[2].content, "int x = 2;");
        assert_eq!(blocks[3].content, "x = 3");
    }

    #[test]
    fn enforces_byte_identical_outside_regions() {
        let orig =
            "HEADER = 1\r\n# EVOLVE-BLOCK-START\r\nx = 1\r\n# EVOLVE-BLOCK-END\r\nFOOTER = 2";
        let edited =
            "TAMPERED = 9\n# EVOLVE-BLOCK-START\r\nx = 42\r\n# EVOLVE-BLOCK-END\r\nTAMPERED = 8";
        let enforced = enforce_evolve_blocks(orig, edited).expect("should restore");
        assert_eq!(
            enforced,
            "HEADER = 1\r\n# EVOLVE-BLOCK-START\r\nx = 42\r\n# EVOLVE-BLOCK-END\r\nFOOTER = 2"
        );
        assert!(immutable_regions_identical(orig, &enforced));
        assert!(!immutable_regions_identical(orig, edited));
    }

    #[test]
    fn rejects_missing_or_nested_markers() {
        let orig = "# EVOLVE-BLOCK-START\na = 1\n# EVOLVE-BLOCK-END\n";
        assert!(enforce_evolve_blocks(orig, "a = 2\n").is_err());
        assert!(
            enforce_evolve_blocks(
                orig,
                "# EVOLVE-BLOCK-START\n# EVOLVE-BLOCK-START\na = 2\n# EVOLVE-BLOCK-END\n"
            )
            .is_err()
        );
    }

    #[test]
    fn passthrough_when_no_markers_in_original() {
        assert_eq!(
            enforce_evolve_blocks("def f(): return 1\n", "def f(): return 2\n").unwrap(),
            "def f(): return 2\n"
        );
    }
}
