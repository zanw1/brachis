//! Canonical `brachis://` resource templates, URI parser, and `?lines=start-end` slicer.

use serde::{Deserialize, Serialize};

/// Static Markdown contract explaining Python evaluators, multi-file staging, telemetry, and sandboxes.
pub const EVALUATOR_CONTRACT_MARKDOWN: &str = r#"# Brachis Evaluator Contract

## Entry Points
- Single-stage: `evaluate(program_path: str, **kwargs) -> dict | EvaluationResult`
- Cascade: `evaluate_stage1`, `evaluate_stage2`, `evaluate_stage3` (`tier="fast"` stops early; `tier="full"` runs all stages)

## Staging Env Vars
- `BRACHIS_CANDIDATE_DIR`: staged candidate directory
- `BRACHIS_CANDIDATE_FILES`: JSON array of workspace-relative candidate paths
- `BRACHIS_WORKSPACE_DIR`: read-only workspace reference

## Return Dict Keys
`combined_score`, `per_task_scores`, `phase_breakdown_ms`, `compile_tax_ms`, `hotspots`, `samples`, `null_model_delta`, `error`, `artifacts`.

## Sandbox Modes & Size Limit
`local` (default), `trusted_host`, `docker`. Default `max_code_length`: `262144` bytes (256 KiB; pass `0` for unlimited).
"#;

/// Metadata descriptor for one read-only `brachis://` resource template.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceTemplateSpec {
    pub uri_template: &'static str,
    pub name: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub mime_type: &'static str,
}

/// Returns the canonical and artifact/schema `brachis://` resource templates.
#[must_use]
pub const fn canonical_resource_templates() -> &'static [ResourceTemplateSpec] {
    &[
        ResourceTemplateSpec {
            uri_template: "brachis://workspace/config",
            name: "workspace-config",
            title: "Workspace Config",
            description: "Active workspace configuration and engine capabilities.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/status{?lines}",
            name: "run-status",
            title: "Run Status",
            description: "Compact status snapshot for a run.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/supernet/dag{?lines}",
            name: "run-supernet-dag",
            title: "Supernet DAG",
            description: "True Supernet operator DAG, EBR state, and routing weights.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/archives/{island}/pareto{?lines}",
            name: "island-pareto",
            title: "Island Pareto Frontier",
            description: "Pareto frontier rows for a specific island.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/ledger/receipts/{ticket_id}{?lines}",
            name: "ledger-receipt",
            title: "Ledger Receipt",
            description: "Immutable receipt lookup by ticket, request, attempt, or evaluation ID.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/events{?lines}",
            name: "run-events",
            title: "Run Events",
            description: "Append-only ordered run event stream.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/summary{?lines}",
            name: "run-summary",
            title: "Run Summary",
            description: "Raw GlobalProgress JSON snapshot for a run.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/insights{?lines}",
            name: "run-insights",
            title: "Run Insights",
            description: "Persisted insights and Dead-End Ledger attempts.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/programs/{cid}/source{?path,lines}",
            name: "program-source",
            title: "Program Source",
            description: "Candidate source code (optional ?path= and ?lines= slicing).",
            mime_type: "text/plain",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/programs/{cid}/diff{?lines}",
            name: "program-diff",
            title: "Program Diff",
            description: "Unified diff between candidate and parent.",
            mime_type: "text/x-diff",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/programs/{cid}/profile{?lines}",
            name: "program-profile",
            title: "Program Profile",
            description: "Profiler hotspot report for candidate.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/programs/{cid}/log{?lines}",
            name: "program-log",
            title: "Program Log",
            description: "Evaluation stdout, stderr, error, scalars, and artifacts.",
            mime_type: "text/plain",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://runs/{id}/programs/{cid}/artifacts{?lines}",
            name: "program-artifacts",
            title: "Program Artifacts",
            description: "Artifacts, phase_breakdown_ms, per_task_scores, and raw_json.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://docs/evaluator-contract",
            name: "evaluator-contract",
            title: "Evaluator Contract",
            description: "Evaluator entry points, staging env vars, return keys, and limits.",
            mime_type: "text/markdown",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://tools/schemas",
            name: "tool-schemas",
            title: "Tool Action Schemas",
            description: "Per-action required/optional parameter schemas for all 6 domain tools.",
            mime_type: "application/json",
        },
        ResourceTemplateSpec {
            uri_template: "brachis://tools/{tool}/{action}/schema",
            name: "tool-action-schema",
            title: "Single Action Schema",
            description: "Required/optional parameter schema for one (tool, action) pair.",
            mime_type: "application/json",
        },
    ]
}

/// Parsed target of a `brachis://` resource URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceTarget {
    WorkspaceConfig,
    RunStatus {
        run_id: String,
        lines: Option<(usize, usize)>,
    },
    SupernetDag {
        run_id: String,
        lines: Option<(usize, usize)>,
    },
    IslandPareto {
        run_id: String,
        island: usize,
        lines: Option<(usize, usize)>,
    },
    LedgerReceipt {
        run_id: String,
        ticket_id: String,
        lines: Option<(usize, usize)>,
    },
    RunEvents {
        run_id: String,
        after_event_seq: u64,
        limit: usize,
        lines: Option<(usize, usize)>,
    },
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
    ToolSchemas,
    ToolActionSchema {
        tool: String,
        action: String,
    },
}

impl ResourceTarget {
    /// Returns the run/session ID encoded in this resource target, if scoped to a run.
    #[must_use]
    pub fn run_id(&self) -> Option<&str> {
        match self {
            Self::RunStatus { run_id, .. }
            | Self::SupernetDag { run_id, .. }
            | Self::IslandPareto { run_id, .. }
            | Self::LedgerReceipt { run_id, .. }
            | Self::RunEvents { run_id, .. }
            | Self::Summary { run_id, .. }
            | Self::Insights { run_id, .. }
            | Self::ProgramSource { run_id, .. }
            | Self::ProgramDiff { run_id, .. }
            | Self::ProgramProfile { run_id, .. }
            | Self::ProgramLog { run_id, .. }
            | Self::ProgramArtifacts { run_id, .. } => Some(run_id),
            Self::WorkspaceConfig
            | Self::DocsEvaluatorContract
            | Self::ToolSchemas
            | Self::ToolActionSchema { .. } => None,
        }
    }
}

/// Parses a `brachis://` (or legacy `evolve://`) resource URI.
pub fn parse_resource_uri(uri: &str) -> Result<ResourceTarget, String> {
    let clean = uri.trim();
    if clean == "brachis://workspace/config" || clean == "evolve://workspace/config" {
        return Ok(ResourceTarget::WorkspaceConfig);
    }
    if clean == "brachis://docs/evaluator-contract" || clean == "evolve://docs/evaluator-contract" {
        return Ok(ResourceTarget::DocsEvaluatorContract);
    }
    if clean == "brachis://tools/schemas" || clean == "evolve://tools/schemas" {
        return Ok(ResourceTarget::ToolSchemas);
    }
    if let Some(tools_rest) = clean
        .strip_prefix("brachis://tools/")
        .or_else(|| clean.strip_prefix("evolve://tools/"))
    {
        let segs: Vec<&str> = tools_rest.split('/').filter(|s| !s.is_empty()).collect();
        if let [tool, action, "schema"] = segs.as_slice() {
            return Ok(ResourceTarget::ToolActionSchema {
                tool: (*tool).to_owned(),
                action: (*action).to_owned(),
            });
        }
        return Err(format!("invalid brachis://tools/ URI: {uri:?}"));
    }
    let rest = clean
        .strip_prefix("brachis://runs/")
        .or_else(|| clean.strip_prefix("evolve://runs/"))
        .ok_or_else(|| format!("unsupported resource URI scheme/prefix: {uri:?}"))?;
    let (path, query) = rest
        .split_once('?')
        .map_or((rest, None), |(p, q)| (p, Some(q)));
    let lines = query.map(parse_lines_query).transpose()?.flatten();
    let rel_path = query.and_then(|q| parse_str_query(q, "path"));
    let after_event_seq = query
        .and_then(|q| parse_u64_query(q, "after_event_seq"))
        .unwrap_or(0);
    let limit = query
        .and_then(|q| parse_u64_query(q, "limit"))
        .map_or(50, |n| n.clamp(1, 500) as usize);
    let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    match segs.as_slice() {
        [r, "status"] => Ok(ResourceTarget::RunStatus {
            run_id: (*r).to_owned(),
            lines,
        }),
        [r, "supernet", "dag"] => Ok(ResourceTarget::SupernetDag {
            run_id: (*r).to_owned(),
            lines,
        }),
        [r, "archives", island_s, "pareto"] => {
            let island = island_s
                .parse::<usize>()
                .map_err(|_| format!("invalid island index {island_s:?}"))?;
            Ok(ResourceTarget::IslandPareto {
                run_id: (*r).to_owned(),
                island,
                lines,
            })
        }
        [r, "ledger", "receipts", ticket_id] => Ok(ResourceTarget::LedgerReceipt {
            run_id: (*r).to_owned(),
            ticket_id: (*ticket_id).to_owned(),
            lines,
        }),
        [r, "events"] => Ok(ResourceTarget::RunEvents {
            run_id: (*r).to_owned(),
            after_event_seq,
            limit,
            lines,
        }),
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

fn parse_str_query(query: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    let raw = query
        .split('&')
        .find_map(|pair| pair.strip_prefix(&prefix))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(percent_decode_basic(trimmed))
}

fn parse_u64_query(query: &str, key: &str) -> Option<u64> {
    parse_str_query(query, key)?.parse().ok()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_canonical_artifact_and_schema_resources() {
        assert_eq!(canonical_resource_templates().len(), 16);
        assert_eq!(
            parse_resource_uri("brachis://workspace/config").unwrap(),
            ResourceTarget::WorkspaceConfig
        );
        assert_eq!(
            parse_resource_uri("brachis://tools/schemas").unwrap(),
            ResourceTarget::ToolSchemas
        );
        assert_eq!(
            parse_resource_uri("brachis://tools/brachis_evolve/submit_observations/schema")
                .unwrap(),
            ResourceTarget::ToolActionSchema {
                tool: "brachis_evolve".into(),
                action: "submit_observations".into(),
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/status?lines=1-10").unwrap(),
            ResourceTarget::RunStatus {
                run_id: "r1".into(),
                lines: Some((1, 10)),
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/supernet/dag").unwrap(),
            ResourceTarget::SupernetDag {
                run_id: "r1".into(),
                lines: None,
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/archives/2/pareto").unwrap(),
            ResourceTarget::IslandPareto {
                run_id: "r1".into(),
                island: 2,
                lines: None,
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/ledger/receipts/t-9").unwrap(),
            ResourceTarget::LedgerReceipt {
                run_id: "r1".into(),
                ticket_id: "t-9".into(),
                lines: None,
            }
        );
        assert_eq!(
            parse_resource_uri("brachis://runs/r1/events?after_event_seq=7&limit=20").unwrap(),
            ResourceTarget::RunEvents {
                run_id: "r1".into(),
                after_event_seq: 7,
                limit: 20,
                lines: None,
            }
        );
        assert_eq!(slice_lines("a\nb\nc\nd", Some((2, 3))), "b\nc");
    }
}
