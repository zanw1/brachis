//! Parsed `brachis://` resources, universal `?lines=start-end` slicing, docs, and result helpers.

use rmcp::model::{ReadResourceResult, Resource, ResourceContents, ResourceTemplate};

/// Static Markdown contract explaining Python evaluators, multi-file staging, telemetry, and sandboxes.
pub const EVALUATOR_CONTRACT_MARKDOWN: &str = r#"# Brachis Evaluator Contract

## Entry Points
- **Single-stage**: `evaluate(program_path: str, **kwargs) -> dict | EvaluationResult`
- **Cascade**: `evaluate_stage1(program_path)`, `evaluate_stage2(program_path)`, `evaluate_stage3(program_path)` (enabled when `cascade_evaluation=true`; `tier="fast"` stops early on stage failure, `tier="full"` runs all stages; `tier="medium"` is accepted as an alias for `"full"`).

Extra `evaluator_args` keys are forwarded by `inspect.signature` matching.

## Multi-File Staging Environment
When evaluating multiple `candidate_paths`, files are staged side-by-side in an isolated temp directory (mode `0644`, traversal blocked) **without** concatenation:
- `BRACHIS_CANDIDATE_DIR` (legacy alias `EVOLVE_CANDIDATE_DIR`): directory containing all staged candidate files (`entrypoint_path` passed as `program_path`).
- `BRACHIS_CANDIDATE_FILES` (legacy alias `EVOLVE_CANDIDATE_FILES`): JSON array of workspace-relative paths staged in `BRACHIS_CANDIDATE_DIR`.
- `BRACHIS_WORKSPACE_DIR` (legacy alias `EVOLVE_WORKSPACE_DIR`): read-only reference to the run's workspace directory (or container `/workspace` in Docker mode).

## Rich Return Dict Keys
Return a flat dict (or `openevolve.evaluation_result.EvaluationResult`) with finite numeric scalars plus optional telemetry:
- `combined_score`: primary scalar fitness (higher is better).
- `per_task_scores` / `case_scores` / `bucket_scores`: `{name: score}` dict enabling Pareto disjoint specialist detection.
- `timing_ms` / `phase_breakdown_ms`: `{phase: ms}` dict driving Amdahl bottleneck attribution.
- `compile_load_ms` / `compile_tax_ms` / `null_entry_ms` / `imports_only_ms` / `full_solve_ms`: phase compile/load timing scalars.
- `hotspots`: list of `{"function", "location", "pct_time"}` (Top-5 stored, Top-3 surfaced inline).
- `samples` / `dev_passes`: list of replicate floats enabling Welch's t-test and Mann-Whitney U gates.
- `null_model_delta`: float checked by the anti-cheat null-model ablation gate.
- `error`: exact error string (or `artifacts["error"]`) propagated verbatim on failure.
- `artifacts`: dict of diagnostic strings/JSON values (served via `brachis://runs/{run_id}/programs/{id}/artifacts`).

Built-in MAP-Elites `feature_dimensions`: `complexity`, `code_bytes`, `code_kb`, `main_kb`, `file_count`, `diversity`, `score`.
Custom non-builtin dimensions require either `seed_metrics` or `evaluate_seed=true` (default when `evaluator_path` is set and `seed_metrics` is omitted).

## Sandbox Modes (`sandbox_mode`)
- `local` (default): macOS Seatbelt (`sandbox-exec`) with network denied unless `allow_unix_sockets` lists specific socket paths; Python runs with `-P -s` isolation.
- `trusted_host`: unsandboxed host execution (`python_isolated_flags=false` by default) for trusted local evaluators needing full host libraries/sockets.
- `docker`: hardened container (`--network=none`, `--cap-drop=ALL`, `--read-only`, `--pids-limit=128`, staged candidate dir mounted `:ro`). Configure `docker_image`, `docker_platform`, `docker_extra_mounts`, and `docker_env` in `brachis_run_init`.

## Size Limits (`max_code_length`)
- `brachis_run_init` defaults `max_code_length` to **`262144` bytes (256 KiB)** across all staged candidate files.
- Pass `max_code_length: 0` for unlimited candidate size.
"#;

/// Parsed target of an `brachis://` resource URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceTarget {
    Summary {
        run_id: String,
        lines: Option<(usize, usize)>,
    },
    Insights {
        run_id: String,
        lines: Option<(usize, usize)>,
    },
    ProgramSource {
        run_id: String,
        program_id: String,
        path: Option<String>,
        lines: Option<(usize, usize)>,
    },
    ProgramDiff {
        run_id: String,
        program_id: String,
        lines: Option<(usize, usize)>,
    },
    ProgramProfile {
        run_id: String,
        program_id: String,
        lines: Option<(usize, usize)>,
    },
    ProgramLog {
        run_id: String,
        program_id: String,
        lines: Option<(usize, usize)>,
    },
    ProgramArtifacts {
        run_id: String,
        program_id: String,
        lines: Option<(usize, usize)>,
    },
    DocsEvaluatorContract,
}

impl ResourceTarget {
    /// Returns the run/session ID encoded in this resource target, if scoped to a run.
    #[must_use]
    pub fn run_id(&self) -> Option<&str> {
        match self {
            Self::Summary { run_id, .. }
            | Self::Insights { run_id, .. }
            | Self::ProgramSource { run_id, .. }
            | Self::ProgramDiff { run_id, .. }
            | Self::ProgramProfile { run_id, .. }
            | Self::ProgramLog { run_id, .. }
            | Self::ProgramArtifacts { run_id, .. } => Some(run_id),
            Self::DocsEvaluatorContract => None,
        }
    }
}

/// Lists all 8 `brachis://` RFC 6570 URI templates.
#[must_use]
pub fn list_resource_templates() -> Vec<ResourceTemplate> {
    [
        ("brachis://runs/{run_id}/summary{?lines}", "run-summary", "Run Summary", "Compact JSON summary of run progress, islands, and best candidate, optionally line-sliced via `?lines=start-end` (1-indexed inclusive).", "application/json"),
        ("brachis://runs/{run_id}/insights{?lines}", "run-insights", "Run Insights", "Persisted meta-reflection insight snapshot and recorded dead-end paradigm attempts as JSON, optionally line-sliced via `?lines=start-end`.", "application/json"),
        ("brachis://runs/{run_id}/programs/{id}/source{?path,lines}", "program-source", "Program Source", "Candidate source code (multi-file candidates concatenated with headers unless `?path=<rel>` selects one file), optionally line-sliced via `?lines=start-end` (1-indexed inclusive).", "text/plain"),
        ("brachis://runs/{run_id}/programs/{id}/diff{?lines}", "program-diff", "Program Diff", "Unified diff between candidate and parent program (per-file for multi-file candidates), optionally line-sliced via `?lines=start-end`.", "text/x-diff"),
        ("brachis://runs/{run_id}/programs/{id}/profile{?lines}", "program-profile", "Program Profile", "Profiler hotspot report for the evaluated candidate, optionally line-sliced via `?lines=start-end`.", "application/json"),
        ("brachis://runs/{run_id}/programs/{id}/log{?lines}", "program-log", "Program Log", "Evaluation stdout, stderr, error, scalar scores, phase breakdown, artifacts, and raw JSON, optionally line-sliced via `?lines=start-end`.", "text/plain"),
        ("brachis://runs/{run_id}/programs/{id}/artifacts{?lines}", "program-artifacts", "Program Artifacts", "Formatted JSON of artifacts, phase_breakdown_ms, per_task_scores, and raw_json telemetry, optionally line-sliced via `?lines=start-end`.", "application/json"),
        ("brachis://docs/evaluator-contract", "evaluator-contract", "Evaluator Contract", "Static Markdown contract for Python evaluators, multi-file staging env vars, rich telemetry keys, sandbox modes, and max_code_length.", "text/markdown"),
    ].into_iter().map(|(u, n, t, d, m)| ResourceTemplate::new(u, n).with_title(t).with_description(d).with_mime_type(m)).collect()
}

/// Builds concrete resource descriptors for active runs plus static docs.
#[must_use]
pub fn summary_resources(run_ids: &[String]) -> Vec<Resource> {
    let mut out = vec![
        Resource::new(
            "brachis://docs/evaluator-contract",
            "docs:evaluator-contract",
        )
        .with_description(
            "Evaluator contract, multi-file staging, telemetry keys, and sandbox modes",
        )
        .with_mime_type("text/markdown"),
    ];
    out.extend(run_ids.iter().map(|id| {
        Resource::new(
            format!("brachis://runs/{id}/summary"),
            format!("summary:{id}"),
        )
        .with_description(format!("Run summary for {id}"))
        .with_mime_type("application/json")
    }));
    out
}

/// Parses a `brachis://` (or legacy `evolve://`) URI (supporting `?lines=start-end` on all 7 run-scoped resources,
/// plus `candidates/{id}/source` as an alias for `programs/{id}/source`).
pub fn parse_resource_uri(uri: &str) -> Result<ResourceTarget, String> {
    if uri == "brachis://docs/evaluator-contract" || uri == "evolve://docs/evaluator-contract" {
        return Ok(ResourceTarget::DocsEvaluatorContract);
    }
    let rest = uri
        .strip_prefix("brachis://runs/")
        .or_else(|| uri.strip_prefix("evolve://runs/"))
        .ok_or_else(|| format!("unsupported resource URI scheme/prefix: {uri:?}"))?;
    let (path, query) = rest
        .split_once('?')
        .map_or((rest, None), |(p, q)| (p, Some(q)));
    let lines = query.map(parse_lines_query).transpose()?.flatten();
    let rel_path = query.and_then(parse_path_query);
    let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    match segs.as_slice() {
        [r, "summary"] => Ok(ResourceTarget::Summary {
            run_id: (*r).to_owned(),
            lines,
        }),
        [r, "insights"] => Ok(ResourceTarget::Insights {
            run_id: (*r).to_owned(),
            lines,
        }),
        [r, "programs", pid, "source"] | [r, "candidates", pid, "source"] => {
            Ok(ResourceTarget::ProgramSource {
                run_id: (*r).to_owned(),
                program_id: (*pid).to_owned(),
                path: rel_path,
                lines,
            })
        }
        [r, "programs", pid, "diff"] => Ok(ResourceTarget::ProgramDiff {
            run_id: (*r).to_owned(),
            program_id: (*pid).to_owned(),
            lines,
        }),
        [r, "programs", pid, "profile"] => Ok(ResourceTarget::ProgramProfile {
            run_id: (*r).to_owned(),
            program_id: (*pid).to_owned(),
            lines,
        }),
        [r, "programs", pid, "log"] => Ok(ResourceTarget::ProgramLog {
            run_id: (*r).to_owned(),
            program_id: (*pid).to_owned(),
            lines,
        }),
        [r, "programs", pid, "artifacts"] => Ok(ResourceTarget::ProgramArtifacts {
            run_id: (*r).to_owned(),
            program_id: (*pid).to_owned(),
            lines,
        }),
        _ => Err(format!("invalid brachis:// resource URI: {uri:?}")),
    }
}

fn parse_path_query(query: &str) -> Option<String> {
    let raw = query
        .split('&')
        .find_map(|pair| pair.strip_prefix("path="))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(percent_decode_basic(trimmed))
}

fn percent_decode_basic(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((h << 4) | l);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_lines_query(query: &str) -> Result<Option<(usize, usize)>, String> {
    let Some(v) = query
        .split('&')
        .find_map(|pair| pair.strip_prefix("lines="))
    else {
        return Ok(None);
    };
    let (s, e) = v
        .split_once('-')
        .ok_or_else(|| format!("invalid lines range {v:?}; expected start-end"))?;
    let start: usize = s.parse().map_err(|_| format!("invalid start line {s:?}"))?;
    let end: usize = e.parse().map_err(|_| format!("invalid end line {e:?}"))?;
    if start == 0 || end < start {
        return Err(format!(
            "invalid lines range {start}-{end} (must satisfy 1 <= start <= end)"
        ));
    }
    Ok(Some((start, end)))
}

/// Slices text to 1-indexed inclusive `[start, end]` lines.
#[must_use]
pub fn slice_lines(text: &str, range: Option<(usize, usize)>) -> String {
    let Some((start, end)) = range else {
        return text.to_owned();
    };
    text.lines()
        .enumerate()
        .filter_map(|(i, line)| (i + 1 >= start && i < end).then_some(line))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Wraps text payload in an MCP [`ReadResourceResult`].
#[must_use]
pub fn text_resource_result(uri: String, mime_type: &str, text: String) -> ReadResourceResult {
    ReadResourceResult::new(vec![
        ResourceContents::text(text, uri).with_mime_type(mime_type),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_eight_templates_and_lines_query() {
        let templates = list_resource_templates();
        assert_eq!(templates.len(), 8);
        assert_eq!(
            templates
                .iter()
                .filter(|t| t.uri_template.contains("lines}"))
                .count(),
            7
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/candidates/p9/source?path=main.py&lines=1-5")
                .unwrap(),
            ResourceTarget::ProgramSource {
                run_id: "r1".into(),
                program_id: "p9".into(),
                path: Some("main.py".into()),
                lines: Some((1, 5)),
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/summary?lines=1-10").unwrap(),
            ResourceTarget::Summary {
                run_id: "r1".into(),
                lines: Some((1, 10)),
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/insights?lines=2-8").unwrap(),
            ResourceTarget::Insights {
                run_id: "r1".into(),
                lines: Some((2, 8)),
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/programs/p9/source?lines=10-25").unwrap(),
            ResourceTarget::ProgramSource {
                run_id: "r1".into(),
                program_id: "p9".into(),
                path: None,
                lines: Some((10, 25))
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/programs/p9/diff?lines=2-8").unwrap(),
            ResourceTarget::ProgramDiff {
                run_id: "r1".into(),
                program_id: "p9".into(),
                lines: Some((2, 8)),
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/programs/p9/profile?lines=1-5").unwrap(),
            ResourceTarget::ProgramProfile {
                run_id: "r1".into(),
                program_id: "p9".into(),
                lines: Some((1, 5)),
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/programs/p9/log?lines=3-9").unwrap(),
            ResourceTarget::ProgramLog {
                run_id: "r1".into(),
                program_id: "p9".into(),
                lines: Some((3, 9)),
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/programs/p9/artifacts?lines=4-12").unwrap(),
            ResourceTarget::ProgramArtifacts {
                run_id: "r1".into(),
                program_id: "p9".into(),
                lines: Some((4, 12)),
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://docs/evaluator-contract").unwrap(),
            ResourceTarget::DocsEvaluatorContract
        );
        assert_eq!(ResourceTarget::DocsEvaluatorContract.run_id(), None);
        assert!(parse_resource_uri("brachis://runs/r1/programs/p9/source?lines=0-5").is_err());
        assert!(parse_resource_uri("brachis://runs/r1/programs/p9/log?lines=9-3").is_err());
    }

    #[test]
    fn slices_lines_inclusively() {
        assert_eq!(slice_lines("a\nb\nc\nd\ne", Some((2, 4))), "b\nc\nd");
        assert_eq!(slice_lines("a\nb\nc", None), "a\nb\nc");
    }
}
