//! `SEARCH/REPLACE` diff extraction, zero-copy tolerant application, full-rewrite parsing,
//! unified diffs, and language detection.

use std::fmt::Write as _;

use sha2::{Digest, Sha256};
use similar::{ChangeTag, TextDiff};

use crate::error::{BrachisError, Result};

const MARKER_SEARCH: &str = "<<<<<<< SEARCH";
const MARKER_SEP: &str = "=======";
const MARKER_REPLACE: &str = ">>>>>>> REPLACE";

/// A single extracted `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` edit block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffBlock {
    pub search: String,
    pub replace: String,
}

/// Computes the lowercase hex SHA-256 digest of `code`.
pub fn code_sha256(code: &str) -> String {
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(code.as_bytes()) {
        write!(&mut out, "{b:02x}").expect("infallible String fmt");
    }
    out
}

fn normalize_trim_end(raw: &str) -> String {
    if raw.contains("\r\n") {
        raw.replace("\r\n", "\n").trim_end().to_owned()
    } else {
        raw.trim_end().to_owned()
    }
}

/// Strictly extracts standard `SEARCH/REPLACE` blocks delimited by standalone marker lines.
pub fn extract_diffs(diff_text: &str) -> Result<Vec<DiffBlock>> {
    const TOKENS: [&str; 3] = [MARKER_SEARCH, MARKER_SEP, MARKER_REPLACE];
    let (mut blocks, mut texts, mut expected, mut sec_start, mut off) = (
        Vec::new(),
        [String::new(), String::new()],
        0usize,
        0usize,
        0usize,
    );
    for chunk in diff_text.split_inclusive('\n') {
        let next = off + chunk.len();
        let no_nl = chunk.strip_suffix('\n').unwrap_or(chunk);
        let trimmed = no_nl
            .strip_suffix('\r')
            .unwrap_or(no_nl)
            .trim_matches([' ', '\t']);
        if let Some(tok) = TOKENS.iter().copied().find(|&t| t == trimmed) {
            if tok != TOKENS[expected] {
                let msg = if tok == MARKER_SEP && expected == 2 {
                    "Malformed SEARCH/REPLACE delimiter sequence"
                } else {
                    "Unmatched SEARCH/REPLACE delimiter outside a diff block"
                };
                return Err(BrachisError::Validation(msg.to_owned()));
            }
            if expected > 0 {
                texts[expected - 1] = normalize_trim_end(&diff_text[sec_start..off]);
            }
            sec_start = next;
            expected = (expected + 1) % 3;
            if expected == 0 {
                blocks.push(DiffBlock {
                    search: std::mem::take(&mut texts[0]),
                    replace: std::mem::take(&mut texts[1]),
                });
            }
        }
        off = next;
    }
    if expected != 0 {
        return Err(BrachisError::Validation(
            "Unmatched SEARCH/REPLACE delimiter outside a diff block".to_owned(),
        ));
    }
    Ok(blocks)
}

/// Extracts diff blocks using custom literal `(search_marker, sep_marker, replace_marker)` delimiters.
pub fn extract_diffs_with_pattern(
    diff_text: &str,
    search_m: &str,
    sep_m: &str,
    replace_m: &str,
) -> Vec<DiffBlock> {
    fn strip_eol(s: &str) -> &str {
        s.strip_prefix("\r\n")
            .or_else(|| s.strip_prefix('\n'))
            .unwrap_or(s)
    }
    let (mut blocks, mut rest) = (Vec::new(), diff_text);
    while let Some(s_pos) = rest.find(search_m) {
        let after_s = strip_eol(&rest[s_pos + search_m.len()..]);
        let Some(sep_pos) = after_s.find(sep_m) else {
            break;
        };
        let after_sep = strip_eol(&after_s[sep_pos + sep_m.len()..]);
        let Some(r_pos) = after_sep.find(replace_m) else {
            break;
        };
        blocks.push(DiffBlock {
            search: normalize_trim_end(&after_s[..sep_pos]),
            replace: normalize_trim_end(&after_sep[..r_pos]),
        });
        rest = &after_sep[r_pos + replace_m.len()..];
    }
    blocks
}

fn find_block_byte_range(text: &str, needle: &str) -> Option<(usize, usize)> {
    let (bytes, nlen, mut from) = (text.as_bytes(), needle.len(), 0usize);
    while let Some(rel) = text[from..].find(needle) {
        let (pos, end) = (from + rel, from + rel + nlen);
        if (pos == 0 || bytes[pos - 1] == b'\n') && (end == bytes.len() || bytes[end] == b'\n') {
            return Some((pos, end));
        }
        if nlen == 0 && pos == bytes.len() {
            break;
        }
        from = pos + 1;
        while from < bytes.len() && !text.is_char_boundary(from) {
            from += 1;
        }
    }
    let needle_lines: Vec<&str> = needle.split('\n').collect();
    let (mut spans, mut off) = (Vec::new(), 0usize);
    for seg in text.split('\n') {
        spans.push((off, off + seg.len(), seg.trim_end()));
        off += seg.len() + 1;
    }
    let size = needle_lines.len();
    if size == 0 || size > spans.len() {
        return None;
    }
    (0..=(spans.len() - size))
        .find(|&i| {
            spans[i..i + size]
                .iter()
                .zip(&needle_lines)
                .all(|(h, n)| h.2 == n.trim_end())
        })
        .map(|i| (spans[i].0, spans[i + size - 1].1))
}

/// Applies parsed `DiffBlock` entries sequentially, returning `(new_text, applied_count)`.
pub fn apply_diff_blocks(original_text: &str, diff_blocks: &[DiffBlock]) -> (String, usize) {
    let extra: usize = diff_blocks
        .iter()
        .map(|b| b.replace.len().saturating_sub(b.search.len()))
        .sum();
    let mut out = String::with_capacity(original_text.len() + extra);
    out.push_str(original_text);
    let mut applied = 0usize;
    for b in diff_blocks {
        if let Some((s, e)) = find_block_byte_range(&out, &b.search) {
            out.replace_range(s..e, &b.replace);
            applied += 1;
        }
    }
    (out, applied)
}

/// Extracts and applies a `SEARCH/REPLACE` diff text to `original_code`.
pub fn apply_diff(original_code: &str, diff_text: &str) -> Result<String> {
    Ok(apply_diff_blocks(original_code, &extract_diffs(diff_text)?).0)
}

/// Routes diff blocks against `code_text` and `desc_text`, rejecting ambiguous blocks.
pub fn split_diffs_by_target(
    diff_blocks: &[DiffBlock],
    code_text: &str,
    desc_text: &str,
) -> Result<(Vec<DiffBlock>, Vec<DiffBlock>, Vec<DiffBlock>)> {
    let (mut code_b, mut desc_b, mut unmatched) = (Vec::new(), Vec::new(), Vec::new());
    for b in diff_blocks {
        match (
            find_block_byte_range(code_text, &b.search).is_some(),
            find_block_byte_range(desc_text, &b.search).is_some(),
        ) {
            (true, true) => {
                return Err(BrachisError::Validation(
                    "Ambiguous diff block: SEARCH matches both code and changes_description"
                        .to_owned(),
                ));
            }
            (true, false) => code_b.push(b.clone()),
            (false, true) => desc_b.push(b.clone()),
            (false, false) => unmatched.push(b.clone()),
        }
    }
    Ok((code_b, desc_b, unmatched))
}

/// Extracts code from a fenced LLM full-rewrite response (OpenEvolve 4-tier priority + raw).
pub fn parse_full_rewrite(llm_response: &str, language: &str) -> Option<String> {
    for (lang, standalone) in [
        (Some(language), true),
        (Some(language), false),
        (None, true),
        (None, false),
    ] {
        if let Some(s) = extract_fenced(llm_response, lang, standalone) {
            return Some(s);
        }
    }
    Some(llm_response.to_owned())
}

fn extract_fenced(text: &str, language: Option<&str>, standalone_close: bool) -> Option<String> {
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find("```") {
        let after = pos + rel + 3;
        let line_end_rel = text[after..].find('\n')?;
        let raw_info = &text[after..after + line_end_rel];
        let info = raw_info
            .strip_suffix('\r')
            .unwrap_or(raw_info)
            .trim_end_matches([' ', '\t']);
        let tag_ok = match language {
            Some(lang) => info == lang,
            None => info.chars().all(|c| !c.is_whitespace() && c != '`'),
        };
        let body_start = after + line_end_rel + 1;
        if tag_ok && body_start <= text.len() {
            if standalone_close {
                let mut cur = body_start;
                while cur <= text.len() {
                    let next_nl = text[cur..].find('\n').map(|i| cur + i);
                    let le = next_nl.unwrap_or(text.len());
                    let line = text[cur..le].strip_suffix('\r').unwrap_or(&text[cur..le]);
                    if line.trim_matches([' ', '\t']) == "```" && cur > body_start {
                        let b = &text[body_start..cur];
                        return Some(
                            b.strip_suffix("\r\n")
                                .or_else(|| b.strip_suffix('\n'))
                                .unwrap_or(b)
                                .trim()
                                .to_owned(),
                        );
                    }
                    cur = match next_nl {
                        Some(nl) => nl + 1,
                        None => break,
                    };
                }
            } else if let Some(cr) = text[body_start..].find("```") {
                return Some(text[body_start..body_start + cr].trim().to_owned());
            }
        }
        pos = after;
    }
    None
}

/// Renders a unified diff between `old` and `new` using `similar`.
pub fn unified_diff(old: &str, new: &str, old_label: &str, new_label: &str) -> String {
    TextDiff::from_lines(old, new)
        .unified_diff()
        .context_radius(3)
        .header(old_label, new_label)
        .to_string()
}

/// Counts `(added_lines, removed_lines)` between `old` and `new` using `similar`.
pub fn diff_stats(old: &str, new: &str) -> (usize, usize) {
    TextDiff::from_lines(old, new)
        .iter_all_changes()
        .fold((0, 0), |(a, r), ch| match ch.tag() {
            ChangeTag::Insert => (a + 1, r),
            ChangeTag::Delete => (a, r + 1),
            ChangeTag::Equal => (a, r),
        })
}

/// Formats a human-readable summary of extracted `DiffBlock` entries.
pub fn format_diff_summary(blocks: &[DiffBlock], max_line_len: usize, max_lines: usize) -> String {
    let mut out = String::new();
    for (idx, b) in blocks.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let (s, r): (Vec<&str>, Vec<&str>) = (
            b.search.trim().split('\n').collect(),
            b.replace.trim().split('\n').collect(),
        );
        if s.len() == 1 && r.len() == 1 {
            write!(&mut out, "Change {}: '{}' to '{}'", idx + 1, s[0], r[0])
                .expect("infallible String fmt");
        } else {
            writeln!(&mut out, "Change {}: Replace:", idx + 1).expect("infallible String fmt");
            push_block_lines(&mut out, &s, max_line_len, max_lines);
            out.push_str("\nwith:\n");
            push_block_lines(&mut out, &r, max_line_len, max_lines);
        }
    }
    out
}

fn push_block_lines(out: &mut String, lines: &[&str], max_line_len: usize, max_lines: usize) {
    if lines.is_empty() {
        out.push_str("  (empty)");
        return;
    }
    for (i, line) in lines.iter().take(max_lines).enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let t = line.trim_end();
        out.push_str("  ");
        if t.chars().count() > max_line_len {
            let end = t
                .char_indices()
                .nth(max_line_len.saturating_sub(3))
                .map_or(t.len(), |(p, _)| p);
            out.push_str(&t[..end]);
            out.push_str("...");
        } else {
            out.push_str(t);
        }
    }
    if lines.len() > max_lines {
        write!(out, "\n  ... ({} more lines)", lines.len() - max_lines)
            .expect("infallible String fmt");
    }
}

/// Heuristic source language detector matching OpenEvolve `extract_code_language`.
pub fn extract_code_language(code: &str) -> &'static str {
    let any_p = |l: &str, ps: &[&str]| ps.iter().any(|p| l.starts_with(p));
    let (mut java, mut cpp, mut rust, mut js_mod, mut py, mut js_kw, mut sql) =
        (false, false, false, false, false, false, false);
    for l in code.lines() {
        java |= (l.starts_with("package ") && l.contains(';'))
            || any_p(l, &["import java", "public class "]);
        cpp |= any_p(
            l,
            &[
                "#include",
                "int main(",
                "void main(",
                "int main ",
                "void main ",
                "template <",
                "template<",
            ],
        ) || (l.starts_with("class ")
            && [": public ", ": private ", ": protected ", ": virtual "]
                .iter()
                .any(|k| l.contains(k)));
        rust |= any_p(l, &["fn ", "pub fn ", "pub(", "let mut ", "impl ", "impl<"])
            || (l.starts_with("use ") && l.contains("::"))
            || (l.starts_with("pub ")
                && any_p(
                    &l[4..],
                    &[
                        "struct ", "enum ", "trait ", "mod ", "const ", "static ", "type ", "use ",
                    ],
                ));
        js_mod |= (l.starts_with("import ") && l.contains(" from "))
            || any_p(
                l,
                &["import '", "import \"", "import {", "import *", "export "],
            )
            || (l.starts_with("class ") && l.contains('{'));
        py |= any_p(l, &["import ", "from ", "def ", "class "]);
        js_kw |= any_p(l, &["function ", "var ", "let ", "const ", "console.log"]);
        sql |= any_p(l, &["SELECT ", "CREATE TABLE", "INSERT INTO"]);
    }
    if py && !java && !cpp && !js_mod {
        "python"
    } else if java {
        "java"
    } else if cpp {
        "cpp"
    } else if rust {
        "rust"
    } else if js_mod || js_kw {
        "javascript"
    } else if sql {
        "sql"
    } else {
        "unknown"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_and_applies_standard_diffs_ignoring_banner() {
        let orig = "def f():\n    # =======\n    return 1  \n";
        let diff = "<<<<<<< SEARCH\n    # =======\n    return 1\n=======\n    # =======\n    return 42\n>>>>>>> REPLACE\n";
        assert_eq!(extract_diffs(diff).unwrap().len(), 1);
        let updated = apply_diff(orig, diff).unwrap();
        assert!(updated.contains("return 42"));
        assert_eq!(diff_stats(orig, &updated), (1, 1));
    }

    #[test]
    fn rejects_unmatched_or_malformed_markers() {
        assert!(
            extract_diffs("<<<<<<< SEARCH\na\n=======\nb\n=======\nc\n>>>>>>> REPLACE\n").is_err()
        );
        assert!(extract_diffs("<<<<<<< SEARCH\na\n=======\nb\n").is_err());
    }

    #[test]
    fn parse_full_rewrite_preserves_embedded_backticks() {
        let code = parse_full_rewrite(
            "Sure!\n```python\ndef f():\n    \"\"\"```not closing```\"\"\"\n    return 7\n```\n",
            "python",
        )
        .unwrap();
        assert!(code.contains("```not closing```") && code.contains("return 7"));
    }

    #[test]
    fn detects_languages() {
        assert_eq!(
            extract_code_language("def foo():\n    return 1\n"),
            "python"
        );
        assert_eq!(extract_code_language("pub fn foo() -> i32 { 1 }\n"), "rust");
        assert_eq!(
            extract_code_language("#include <vector>\nint main() {}\n"),
            "cpp"
        );
        assert_eq!(extract_code_language("export const x = 1;\n"), "javascript");
    }
}
