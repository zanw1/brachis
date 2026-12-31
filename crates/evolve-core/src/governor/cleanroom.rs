//! Harlan Mills Cleanroom Box-Structure specification & SysSpec invariant compiler.
//!
//! Compiles an evolution run's winning algorithmic principles into a 4-section specification
//! without emitting verbatim champion source literals, preserving clean-room authorship provenance
//! while eliminating prose-rewrite bloat.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const REDACTED_MARKER: &str = "[REDACTED_SOURCE_LITERAL]";
const MIN_SOURCE_LITERAL_CHARS: usize = 24;

const SECTION_BLACK_BOX: &str = "## 1. Black-Box Algebraic Spec";
const SECTION_STATE_BOX: &str = "## 2. State-Box Data Layout Invariants";
const SECTION_CLEAR_BOX: &str = "## 3. Clear-Box VM & Bytecode Quotas";
const SECTION_VERIFICATION: &str = "## 4. Zero-Timeout Autonomous Verification Protocol";

/// Per-function VM slot and bytecode budget enforced in the Clear-Box specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanroomFunctionQuota {
    pub name: String,
    pub max_locals: usize,
    pub max_load_fast_check: usize,
    pub role_summary: String,
}

/// Structured input describing algebraic invariants, data layouts, and VM budgets to compile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanroomSpecInput {
    pub run_id: String,
    pub champion_id: String,
    pub language: String,
    pub problem_summary: String,
    pub algebraic_recurrences: Vec<String>,
    pub domain_invariants: Vec<String>,
    pub allowed_layouts: Vec<String>,
    pub forbidden_layouts: Vec<String>,
    pub function_quotas: Vec<CleanroomFunctionQuota>,
    pub max_total_bytes: usize,
    pub max_total_ast_nodes: usize,
    pub oracle_command: Option<String>,
    pub bytecode_audit_summary: Option<String>,
}

/// Compiled Cleanroom specification artifact with leak-sanitization status and SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanroomSpecArtifact {
    pub markdown: String,
    pub sha256: String,
    pub contains_source_literals: bool,
    pub sections_present: Vec<String>,
}

/// Compiles a 4-section Harlan Mills Cleanroom Box-Structure specification and enforces a strict
/// zero-source-literal leak sanitizer against `champion_source_lines`.
#[must_use]
pub fn compile_cleanroom_spec(
    input: &CleanroomSpecInput,
    champion_source_lines: &[&str],
) -> CleanroomSpecArtifact {
    let mut raw_md = String::with_capacity(1024);

    push_fmt(
        &mut raw_md,
        format_args!(
            "# Cleanroom Box-Structure Specification\n\
             - Run ID: `{}`\n\
             - Reference Champion: `{}`\n\
             - Target Language: `{}`\n\n",
            input.run_id.trim(),
            input.champion_id.trim(),
            input.language.trim(),
        ),
    );

    // 1. Black-Box Algebraic Spec
    push_fmt(
        &mut raw_md,
        format_args!(
            "{SECTION_BLACK_BOX}\n\n### Problem Contract\n{}\n\n",
            fallback_text(&input.problem_summary, "No problem summary supplied."),
        ),
    );
    write_bullet_group(
        &mut raw_md,
        "Algebraic Recurrences",
        &input.algebraic_recurrences,
        "No explicit recurrences specified.",
    );
    write_bullet_group(
        &mut raw_md,
        "Domain Invariants",
        &input.domain_invariants,
        "Preserve exact input-to-output equivalence over the valid problem domain.",
    );

    // 2. State-Box Data Layout Invariants
    push_fmt(&mut raw_md, format_args!("{SECTION_STATE_BOX}\n\n"));
    write_bullet_group(
        &mut raw_md,
        "Allowed Data Layouts",
        &input.allowed_layouts,
        "Flat primitive arrays, bitmasks, or contiguous buffers.",
    );
    write_bullet_group(
        &mut raw_md,
        "Forbidden Data Layouts",
        &input.forbidden_layouts,
        "Unbounded object graphs or heap-allocated per-element wrapper tuples in hot loops.",
    );

    // 3. Clear-Box VM & Bytecode Quotas
    push_fmt(
        &mut raw_md,
        format_args!(
            "{SECTION_CLEAR_BOX}\n\n\
             - Maximum Total Source Bytes: `{}`\n\
             - Maximum Total AST Nodes: `{}`\n\n",
            input.max_total_bytes, input.max_total_ast_nodes,
        ),
    );
    if input.function_quotas.is_empty() {
        raw_md.push_str("- Function Quotas: Single inlined entry kernel recommended.\n\n");
    } else {
        raw_md.push_str("| Function | Max Locals | Max `LOAD_FAST_CHECK` | Role |\n");
        raw_md.push_str("| --- | ---: | ---: | --- |\n");
        for quota in &input.function_quotas {
            push_fmt(
                &mut raw_md,
                format_args!(
                    "| `{}` | {} | {} | {} |\n",
                    quota.name.trim(),
                    quota.max_locals,
                    quota.max_load_fast_check,
                    quota.role_summary.trim(),
                ),
            );
        }
        raw_md.push('\n');
    }
    if let Some(audit) = input.bytecode_audit_summary.as_deref().map(str::trim)
        && !audit.is_empty()
    {
        push_fmt(
            &mut raw_md,
            format_args!("### Bytecode Audit Summary\n{audit}\n\n"),
        );
    }

    // 4. Zero-Timeout Autonomous Verification Protocol
    push_fmt(&mut raw_md, format_args!("{SECTION_VERIFICATION}\n\n"));
    match input.oracle_command.as_deref().map(str::trim) {
        Some(cmd) if !cmd.is_empty() => {
            push_fmt(&mut raw_md, format_args!("- Oracle Command: `{cmd}`\n"));
        }
        _ => {
            raw_md.push_str(
                "- Oracle Command: Run deterministic reference-oracle differential suite.\n",
            );
        }
    }
    raw_md.push_str(
        "- Gate Requirement: Pass full correctness, memory-bound, and zero-timeout latency checks without referencing raw champion source text.\n",
    );

    let (markdown, contains_source_literals) =
        sanitize_source_literals(&raw_md, champion_source_lines);
    let sha256 = sha256_hex(markdown.as_bytes());
    let sections_present = [
        SECTION_BLACK_BOX,
        SECTION_STATE_BOX,
        SECTION_CLEAR_BOX,
        SECTION_VERIFICATION,
    ]
    .into_iter()
    .filter(|sec| markdown.contains(sec))
    .map(str::to_owned)
    .collect();

    CleanroomSpecArtifact {
        markdown,
        sha256,
        contains_source_literals,
        sections_present,
    }
}

fn push_fmt(out: &mut String, args: std::fmt::Arguments<'_>) {
    // Writing to an in-memory String via `std::fmt::Write` is infallible.
    if out.write_fmt(args).is_err() {
        unreachable!("formatting into String cannot fail");
    }
}

fn write_bullet_group(out: &mut String, heading: &str, items: &[String], empty_fallback: &str) {
    push_fmt(out, format_args!("### {heading}\n"));
    let non_empty: Vec<&str> = items
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if non_empty.is_empty() {
        push_fmt(out, format_args!("- {empty_fallback}\n"));
    } else {
        for item in non_empty {
            push_fmt(out, format_args!("- {item}\n"));
        }
    }
    out.push('\n');
}

fn fallback_text<'a>(text: &'a str, fallback: &'a str) -> &'a str {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        fallback
    } else {
        trimmed
    }
}

fn sanitize_source_literals(markdown: &str, champion_source_lines: &[&str]) -> (String, bool) {
    let mut non_trivial_lines: Vec<&str> = champion_source_lines
        .iter()
        .map(|line| line.trim())
        .filter(|trimmed| is_non_trivial_source_line(trimmed))
        .collect();
    non_trivial_lines.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    non_trivial_lines.dedup();

    let mut sanitized = markdown.to_owned();
    let mut leaked = false;

    for literal in non_trivial_lines {
        if sanitized.contains(literal) {
            leaked = true;
            sanitized = sanitized.replace(literal, REDACTED_MARKER);
        }
    }

    (sanitized, leaked)
}

fn is_non_trivial_source_line(trimmed: &str) -> bool {
    if trimmed.chars().count() < MIN_SOURCE_LITERAL_CHARS {
        return false;
    }
    let is_comment = trimmed.starts_with('#')
        || trimmed.starts_with("//")
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
        || trimmed.starts_with("--")
        || trimmed.starts_with("\"\"\"")
        || trimmed.starts_with("'''");
    !is_comment
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        push_fmt(&mut out, format_args!("{byte:02x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_input() -> CleanroomSpecInput {
        CleanroomSpecInput {
            run_id: "run-cleanroom-alpha".to_owned(),
            champion_id: "cand-0196".to_owned(),
            language: "python".to_owned(),
            problem_summary: "Compute minimum toggle flips on an R x C binary grid.".to_owned(),
            algebraic_recurrences: vec![
                "Row state r+1 is determined by XOR of row r target and adjacent toggles."
                    .to_owned(),
            ],
            domain_invariants: vec![
                "All operations occur modulo 2 over C-bit unsigned integers.".to_owned(),
            ],
            allowed_layouts: vec!["Single integer bitmask per row (width <= 64).".to_owned()],
            forbidden_layouts: vec!["Nested 2D Python list of booleans.".to_owned()],
            function_quotas: vec![CleanroomFunctionQuota {
                name: "solve".to_owned(),
                max_locals: 16,
                max_load_fast_check: 2,
                role_summary: "Inlined row-chasing GF(2) boundary solver.".to_owned(),
            }],
            max_total_bytes: 2400,
            max_total_ast_nodes: 210,
            oracle_command: Some("pytest tests/test_grid_oracle.py -q".to_owned()),
            bytecode_audit_summary: Some("Zero global lookups in inner loop.".to_owned()),
        }
    }

    #[test]
    fn clean_input_has_all_four_sections_and_stable_sha256() {
        let input = sample_input();
        let source_lines = [
            "# trivial comment longer than twenty four chars",
            "short_line = 1",
            "mask = (mask ^ (mask << 1) ^ (mask >> 1)) & row_mask",
        ];

        let art_a = compile_cleanroom_spec(&input, &source_lines);
        let art_b = compile_cleanroom_spec(&input, &source_lines);

        assert!(!art_a.contains_source_literals);
        assert_eq!(art_a.sections_present.len(), 4);
        assert_eq!(art_a.sections_present[0], SECTION_BLACK_BOX);
        assert_eq!(art_a.sections_present[1], SECTION_STATE_BOX);
        assert_eq!(art_a.sections_present[2], SECTION_CLEAR_BOX);
        assert_eq!(art_a.sections_present[3], SECTION_VERIFICATION);
        assert_eq!(art_a.sha256.len(), 64);
        assert_eq!(art_a.sha256, art_b.sha256);
        assert_eq!(art_a.markdown, art_b.markdown);
    }

    #[test]
    fn leaked_source_literal_is_redacted_and_flagged() {
        let leaked_line = "mask = (mask ^ (mask << 1) ^ (mask >> 1)) & row_mask";
        assert!(leaked_line.chars().count() >= 30);

        let mut input = sample_input();
        input
            .algebraic_recurrences
            .push(format!("Avoid literal leak: {leaked_line}"));

        let artifact = compile_cleanroom_spec(&input, &[leaked_line]);
        assert!(artifact.contains_source_literals);
        assert!(!artifact.markdown.contains(leaked_line));
        assert!(artifact.markdown.contains(REDACTED_MARKER));
        assert_eq!(artifact.sections_present.len(), 4);
        assert_eq!(artifact.sha256, sha256_hex(artifact.markdown.as_bytes()));
    }
}
