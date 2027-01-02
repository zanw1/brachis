//! `Sketch-IR` structural template expansion performed BEFORE numeric parameter tuning.
//!
//! Covers six orthogonal structural transformations:
//! 1. Loop tiling / blocking (`Tiling`).
//! 2. Memory layout transposition (`LayoutSoaAos`).
//! 3. Bit-parallel mask packing & word ops (`BitParallelMasks`).
//! 4. Chunked streaming byte parsing (`ChunkedStreamingParse`).
//! 5. Tail-case hybrid solver routing (`TailCaseHybridSolver`).
//! 6. Scale-tiered multi-version dispatch (`MultiVersionDispatch`).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::eqsat::AegraphLang;
use crate::selection::BottleneckItem;

/// Six structural template families explored before numeric knob tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SketchTemplateKind {
    /// Loop tiling / cache-line blocking with symbolic tile size hole.
    Tiling,
    /// Struct-of-Arrays vs Array-of-Structs contiguous layout transformation.
    LayoutSoaAos,
    /// Bit-parallel word/bitset masks with branchless popcount/ctz kernels.
    BitParallelMasks,
    /// Fixed-buffer chunked streaming byte parsing eliminating allocation/page faults.
    ChunkedStreamingParse,
    /// Exact fast-path short-circuit plus specialized residual tail solver.
    TailCaseHybridSolver,
    /// Input-scale tiered multi-version kernel dispatch (`small / medium / large`).
    MultiVersionDispatch,
}

impl SketchTemplateKind {
    /// Returns all six structural template kinds in canonical order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::Tiling,
            Self::LayoutSoaAos,
            Self::BitParallelMasks,
            Self::ChunkedStreamingParse,
            Self::TailCaseHybridSolver,
            Self::MultiVersionDispatch,
        ]
    }

    /// Returns the canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tiling => "tiling",
            Self::LayoutSoaAos => "layout_soa_aos",
            Self::BitParallelMasks => "bit_parallel_masks",
            Self::ChunkedStreamingParse => "chunked_streaming_parse",
            Self::TailCaseHybridSolver => "tail_case_hybrid_solver",
            Self::MultiVersionDispatch => "multi_version_dispatch",
        }
    }
}

/// Symbolic parameter hole inside a [`SketchTemplate`] tuned only AFTER structural selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SketchHoleSpec {
    /// Symbolic placeholder name (e.g., `"TILE_SIZE"`, `"CHUNK_BYTES"`, `"SMALL_N_CUTOFF"`).
    pub name: String,
    /// Candidate integer/enum values for post-selection tuning.
    pub candidate_values: Vec<String>,
    /// Semantic role guiding TPE / search bounds.
    pub description: String,
}

/// Expanded structural code sketch with symbolic holes, preconditions, and rationale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchTemplate {
    /// Structural template family.
    pub kind: SketchTemplateKind,
    /// Target language for emitted skeleton code.
    pub language: AegraphLang,
    /// Short descriptive title.
    pub title: String,
    /// Engineering rationale explaining the structural gain.
    pub rationale: String,
    /// Symbolic parameter holes to instantiate after picking the structure.
    pub holes: Vec<SketchHoleSpec>,
    /// Correctness or applicability preconditions that must hold before adoption.
    pub preconditions: Vec<String>,
    /// Language-appropriate structural skeleton snippet with `{{HOLE}}` placeholders.
    pub skeleton_code: String,
    /// Priority score derived from bottleneck shares and problem signals.
    pub score: f64,
    /// Trigger tags explaining why this sketch ranked highly.
    pub matched_triggers: Vec<String>,
}

/// Context driving [`expand_sketches`].
#[derive(Debug, Clone)]
pub struct SketchQuery {
    /// Target language (`Python`, `Rust`, `C`, `Cpp`, `Cuda`, `Go`).
    pub language: AegraphLang,
    /// Measured phase bottlenecks (e.g., `io_parse`, `dual`, `search`, `compile_init`).
    pub bottlenecks: Vec<BottleneckItem>,
    /// Free-form problem signals/keywords (e.g., `["set-cover", "bitmask", "io", "large-n"]`).
    pub signals: Vec<String>,
    /// Representative maximum input scale (e.g., universe/case count) guiding dispatch holes.
    pub max_input_scale: usize,
    /// Template kinds already rejected or tried in the current branch.
    pub excluded_kinds: BTreeSet<SketchTemplateKind>,
}

impl Default for SketchQuery {
    fn default() -> Self {
        Self {
            language: AegraphLang::Rust,
            bottlenecks: Vec::new(),
            signals: Vec::new(),
            max_input_scale: 1_024,
            excluded_kinds: BTreeSet::new(),
        }
    }
}

/// Expands and ranks applicable `Sketch-IR` structural templates prior to numeric tuning.
#[must_use]
pub fn expand_sketches(query: &SketchQuery) -> Vec<SketchTemplate> {
    let mut out = Vec::new();
    for &kind in SketchTemplateKind::all() {
        if query.excluded_kinds.contains(&kind) {
            continue;
        }
        let (score, matched_triggers) = score_sketch(kind, query);
        let template = build_template(kind, query, score, matched_triggers);
        out.push(template);
    }
    out.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.kind.cmp(&b.kind))
    });
    out
}

/// Materializes a [`SketchTemplate`] by substituting concrete values for symbolic `{{HOLE}}` slots.
#[must_use]
pub fn instantiate_sketch(template: &SketchTemplate, assignments: &[(String, String)]) -> String {
    let mut code = template.skeleton_code.clone();
    for (name, val) in assignments {
        let token = format!("{{{{{name}}}}}");
        code = code.replace(&token, val);
    }
    code
}

fn score_sketch(kind: SketchTemplateKind, query: &SketchQuery) -> (f64, Vec<String>) {
    let mut score = 1.0_f64;
    let mut triggers = Vec::new();
    let lower_signals: Vec<String> = query
        .signals
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let has_sig = |needles: &[&str]| {
        lower_signals
            .iter()
            .any(|s| needles.iter().any(|n| s.contains(n)))
    };

    for item in &query.bottlenecks {
        let name = item.name.to_ascii_lowercase();
        let share = (item.pct / 100.0).clamp(0.0, 1.0);
        let boost = match kind {
            SketchTemplateKind::ChunkedStreamingParse
                if contains_any(&name, &["io", "parse", "read", "stdin", "fault"]) =>
            {
                3.2
            }
            SketchTemplateKind::BitParallelMasks
                if contains_any(&name, &["search", "cover", "mask", "bit", "inner", "dual"]) =>
            {
                2.8
            }
            SketchTemplateKind::Tiling
                if contains_any(&name, &["cache", "matrix", "loop", "kernel", "dual"]) =>
            {
                2.4
            }
            SketchTemplateKind::LayoutSoaAos
                if contains_any(&name, &["memory", "dual", "cache", "fault", "scan"]) =>
            {
                2.3
            }
            SketchTemplateKind::TailCaseHybridSolver
                if contains_any(&name, &["search", "tail", "bnb", "hard", "residual"]) =>
            {
                2.7
            }
            SketchTemplateKind::MultiVersionDispatch
                if contains_any(&name, &["compile", "init", "dispatch", "scale"]) =>
            {
                2.5
            }
            _ => 0.0,
        };
        if boost > 0.0 {
            score += boost * (0.4 + share);
            triggers.push(format!("bottleneck:{}", item.name));
        }
    }

    match kind {
        SketchTemplateKind::Tiling if has_sig(&["tile", "cache", "block", "matrix", "dense"]) => {
            score += 2.0;
            triggers.push("signal:cache_locality".to_owned());
        }
        SketchTemplateKind::LayoutSoaAos
            if has_sig(&["soa", "aos", "layout", "struct", "simd", "vector"]) =>
        {
            score += 2.0;
            triggers.push("signal:data_layout".to_owned());
        }
        SketchTemplateKind::BitParallelMasks
            if has_sig(&["set-cover", "set_cover", "bit", "mask", "subset", "popcnt"]) =>
        {
            score += 2.2;
            triggers.push("signal:bit_parallel".to_owned());
        }
        SketchTemplateKind::ChunkedStreamingParse
            if has_sig(&["io", "parse", "stdin", "split", "bytes", "stream"]) =>
        {
            score += 2.4;
            triggers.push("signal:streaming_io".to_owned());
        }
        SketchTemplateKind::TailCaseHybridSolver
            if has_sig(&["tail", "hybrid", "hard", "exact", "fallback", "bnb"]) =>
        {
            score += 2.1;
            triggers.push("signal:hybrid_tail".to_owned());
        }
        SketchTemplateKind::MultiVersionDispatch => {
            if has_sig(&["bimodal", "multi", "dispatch", "scale"]) {
                score += 1.9;
                triggers.push("signal:multi_version".to_owned());
            } else if query.max_input_scale >= 256 {
                score += 0.9;
                triggers.push(format!("scale:{}", query.max_input_scale));
            }
        }
        _ => {}
    }

    triggers.sort();
    triggers.dedup();
    (score, triggers)
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn build_template(
    kind: SketchTemplateKind,
    query: &SketchQuery,
    score: f64,
    matched_triggers: Vec<String>,
) -> SketchTemplate {
    let lang = query.language;
    match kind {
        SketchTemplateKind::Tiling => SketchTemplate {
            kind,
            language: lang,
            title: "Cache-Line Loop Tiling".to_owned(),
            rationale: "Keep active working sets resident in L1/L2 cache by stripping outer loops into contiguous tiles.".to_owned(),
            holes: vec![SketchHoleSpec {
                name: "TILE_SIZE".to_owned(),
                candidate_values: vec!["16", "32", "64", "128", "256"].into_iter().map(str::to_owned).collect(),
                description: "Elements processed per inner tile block".to_owned(),
            }],
            preconditions: vec!["Iteration order across tiles preserves reduction/associativity semantics.".to_owned()],
            skeleton_code: match lang {
                AegraphLang::Python => "for base in range(0, n, {{TILE_SIZE}}):\n    end = min(base + {{TILE_SIZE}}, n)\n    for i in range(base, end):\n        step(i)".to_owned(),
                _ => "for base in (0..n).step_by({{TILE_SIZE}}) {\n    let end = (base + {{TILE_SIZE}}).min(n);\n    for i in base..end {\n        step(i);\n    }\n}".to_owned(),
            },
            score,
            matched_triggers,
        },
        SketchTemplateKind::LayoutSoaAos => SketchTemplate {
            kind,
            language: lang,
            title: "SoA / AoS Memory Layout Transposition".to_owned(),
            rationale: "Pack hot fields into parallel contiguous arrays (SoA) to eliminate cache-line striding and enable auto-vectorization.".to_owned(),
            holes: vec![SketchHoleSpec {
                name: "LAYOUT_MODE".to_owned(),
                candidate_values: vec!["soa", "aos", "aosoa_8"].into_iter().map(str::to_owned).collect(),
                description: "Data layout strategy selected before numeric tuning".to_owned(),
            }],
            preconditions: vec!["No external ABI requires interleaved struct pointers.".to_owned()],
            skeleton_code: match lang {
                AegraphLang::Python => "# layout={{LAYOUT_MODE}}\ncosts = [item[0] for item in items]\nmasks = [item[1] for item in items]\n".to_owned(),
                _ => "// layout={{LAYOUT_MODE}}\nstruct ProblemSoa {\n    costs: Vec<u64>,\n    masks: Vec<u64>,\n    degrees: Vec<u32>,\n}".to_owned(),
            },
            score,
            matched_triggers,
        },
        SketchTemplateKind::BitParallelMasks => SketchTemplate {
            kind,
            language: lang,
            title: "Bit-Parallel Word/Bitset Mask Kernel".to_owned(),
            rationale: "Replace pointer-heavy set loops with 64-bit word operations (`&`, `|`, `^`, `popcnt`, `ctz`).".to_owned(),
            holes: vec![SketchHoleSpec {
                name: "WORD_LANES".to_owned(),
                candidate_values: vec!["1", "2", "4", "dynamic"].into_iter().map(str::to_owned).collect(),
                description: "Fixed unrolled 64-bit word count per universe bitset".to_owned(),
            }],
            preconditions: vec!["Universe cardinality fits within WORD_LANES * 64 bits (or falls back to dynamic slice).".to_owned()],
            skeleton_code: match lang {
                AegraphLang::Python => "# word_lanes={{WORD_LANES}}\nwhile rem:\n    lsb = rem & -rem\n    idx = (rem ^ (rem - 1)).bit_length() - 1\n    rem &= rem - 1\n    update(idx)\n".to_owned(),
                _ => "// word_lanes={{WORD_LANES}}\nlet mut rem: u64 = uncovered;\nwhile rem != 0 {\n    let idx = rem.trailing_zeros() as usize;\n    rem &= rem - 1;\n    update(idx);\n}".to_owned(),
            },
            score,
            matched_triggers,
        },
        SketchTemplateKind::ChunkedStreamingParse => SketchTemplate {
            kind,
            language: lang,
            title: "Chunked Streaming Byte Parser".to_owned(),
            rationale: "Avoid `.split()` / full-input string allocations and minor page faults via reusable fixed-size byte buffers.".to_owned(),
            holes: vec![SketchHoleSpec {
                name: "CHUNK_BYTES".to_owned(),
                candidate_values: vec!["16384", "32768", "65536", "131072"].into_iter().map(str::to_owned).collect(),
                description: "Reusable read buffer size in bytes".to_owned(),
            }],
            preconditions: vec!["Input grammar is single-pass whitespace/integer tokenized.".to_owned()],
            skeleton_code: match lang {
                AegraphLang::Python => "buf = bytearray({{CHUNK_BYTES}})\nwhile (nread := stream.readinto(buf)):\n    parse_chunk(memoryview(buf)[:nread])\n".to_owned(),
                _ => "let mut buf = [0u8; {{CHUNK_BYTES}}];\nloop {\n    let nread = reader.read(&mut buf)?;\n    if nread == 0 { break; }\n    parse_chunk(&buf[..nread]);\n}".to_owned(),
            },
            score,
            matched_triggers,
        },
        SketchTemplateKind::TailCaseHybridSolver => SketchTemplate {
            kind,
            language: lang,
            title: "Tail-Case Hybrid Solver Routing".to_owned(),
            rationale: "Solve trivial/reduced instances via O(n) exact peeling and route only irreducible tail residuals to branch-and-bound.".to_owned(),
            holes: vec![SketchHoleSpec {
                name: "TAIL_RESIDUAL_LIMIT".to_owned(),
                candidate_values: vec!["16", "32", "64", "128"].into_iter().map(str::to_owned).collect(),
                description: "Residual active-element threshold switching from exact DP/peel to BnB".to_owned(),
            }],
            preconditions: vec!["Both fast-path peeling and tail solver share an exact certificate/bound check.".to_owned()],
            skeleton_code: match lang {
                AegraphLang::Python => "residual = kernelize(problem)\nif residual.size == 0:\n    return residual.fixed_cost\nif residual.size <= {{TAIL_RESIDUAL_LIMIT}}:\n    return solve_exact_small(residual)\nreturn solve_bnb_dual(residual)\n".to_owned(),
                _ => "let residual = kernelize(problem);\nif residual.is_empty() {\n    return residual.fixed_cost;\n}\nif residual.len() <= {{TAIL_RESIDUAL_LIMIT}} {\n    solve_exact_small(&residual)\n} else {\n    solve_bnb_dual(&residual)\n}".to_owned(),
            },
            score,
            matched_triggers,
        },
        SketchTemplateKind::MultiVersionDispatch => SketchTemplate {
            kind,
            language: lang,
            title: "Scale-Tiered Multi-Version Dispatch".to_owned(),
            rationale: "Eliminate generic overhead across heterogeneous case sizes by compiling specialized kernels per scale tier.".to_owned(),
            holes: vec![
                SketchHoleSpec {
                    name: "SMALL_N_CUTOFF".to_owned(),
                    candidate_values: vec!["32", "64", "128"].into_iter().map(str::to_owned).collect(),
                    description: "Upper bound for single-word stack-only kernel".to_owned(),
                },
                SketchHoleSpec {
                    name: "MEDIUM_N_CUTOFF".to_owned(),
                    candidate_values: vec!["256", "512", "1024"].into_iter().map(str::to_owned).collect(),
                    description: "Upper bound for fixed-array SIMD/multiword kernel".to_owned(),
                },
            ],
            preconditions: vec!["Instance size `n` is known before entering the inner solver loop.".to_owned()],
            skeleton_code: match lang {
                AegraphLang::Python => "if n <= {{SMALL_N_CUTOFF}}:\n    return solve_small(inst)\nif n <= {{MEDIUM_N_CUTOFF}}:\n    return solve_medium(inst)\nreturn solve_large(inst)\n".to_owned(),
                _ => "if n <= {{SMALL_N_CUTOFF}} {\n    solve_small(inst)\n} else if n <= {{MEDIUM_N_CUTOFF}} {\n    solve_medium(inst)\n} else {\n    solve_large(inst)\n}".to_owned(),
            },
            score,
            matched_triggers,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_all_six_families_and_instantiates_holes() {
        let query = SketchQuery {
            language: AegraphLang::Rust,
            bottlenecks: vec![
                BottleneckItem {
                    name: "io_parse".to_owned(),
                    ms: 11.0,
                    pct: 21.0,
                    is_compile_tax: false,
                },
                BottleneckItem {
                    name: "search".to_owned(),
                    ms: 21.0,
                    pct: 39.0,
                    is_compile_tax: false,
                },
            ],
            signals: vec!["set-cover".to_owned(), "bitmask".to_owned()],
            max_input_scale: 761,
            excluded_kinds: BTreeSet::new(),
        };
        let sketches = expand_sketches(&query);
        assert_eq!(sketches.len(), 6);
        let top_three: BTreeSet<SketchTemplateKind> =
            sketches.iter().take(3).map(|s| s.kind).collect();
        assert_eq!(sketches[0].kind, SketchTemplateKind::BitParallelMasks);
        assert!(top_three.contains(&SketchTemplateKind::TailCaseHybridSolver));
        assert!(top_three.contains(&SketchTemplateKind::ChunkedStreamingParse));

        let chunked = sketches
            .iter()
            .find(|s| s.kind == SketchTemplateKind::ChunkedStreamingParse)
            .expect("chunked sketch");
        let rendered =
            instantiate_sketch(chunked, &[("CHUNK_BYTES".to_owned(), "65536".to_owned())]);
        assert!(rendered.contains("[0u8; 65536]"));
        assert!(!rendered.contains("{{CHUNK_BYTES}}"));
    }

    #[test]
    fn matched_triggers_and_bottleneck_ranking_match_dominant_phase() {
        let io_sketches = expand_sketches(&SketchQuery {
            language: AegraphLang::Rust,
            bottlenecks: vec![BottleneckItem {
                name: "io_parse".to_owned(),
                ms: 30.0,
                pct: 60.0,
                is_compile_tax: false,
            }],
            signals: vec!["stdin".to_owned()],
            max_input_scale: 64,
            excluded_kinds: BTreeSet::new(),
        });
        assert_eq!(
            io_sketches[0].kind,
            SketchTemplateKind::ChunkedStreamingParse
        );
        assert!(
            io_sketches[0]
                .matched_triggers
                .iter()
                .any(|t| t == "bottleneck:io_parse")
        );

        let search_sketches = expand_sketches(&SketchQuery {
            language: AegraphLang::Rust,
            bottlenecks: vec![
                BottleneckItem {
                    name: "search".to_owned(),
                    ms: 25.0,
                    pct: 45.0,
                    is_compile_tax: false,
                },
                BottleneckItem {
                    name: "dual".to_owned(),
                    ms: 15.0,
                    pct: 30.0,
                    is_compile_tax: false,
                },
            ],
            signals: vec!["set-cover".to_owned()],
            max_input_scale: 761,
            excluded_kinds: BTreeSet::new(),
        });
        assert_eq!(
            search_sketches[0].kind,
            SketchTemplateKind::BitParallelMasks
        );
        assert!(
            search_sketches[0]
                .matched_triggers
                .iter()
                .any(|t| t == "bottleneck:search")
        );
        assert!(
            search_sketches[0]
                .matched_triggers
                .iter()
                .any(|t| t == "bottleneck:dual")
        );
    }
}
