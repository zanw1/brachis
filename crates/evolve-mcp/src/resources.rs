//! MCP `evolve://` resource templates, URI parsing (`?lines=start-end`), and result helpers.

use rmcp::model::{ReadResourceResult, Resource, ResourceContents, ResourceTemplate};

/// Parsed target of an `evolve://` resource URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceTarget {
    Summary { run_id: String },
    ProgramSource { run_id: String, program_id: String, lines: Option<(usize, usize)> },
    ProgramDiff { run_id: String, program_id: String },
    ProgramProfile { run_id: String, program_id: String },
    ProgramLog { run_id: String, program_id: String },
}

impl ResourceTarget {
    /// Returns the run/session ID encoded in this resource target.
    pub fn run_id(&self) -> &str {
        match self {
            Self::Summary { run_id } | Self::ProgramSource { run_id, .. } | Self::ProgramDiff { run_id, .. }
            | Self::ProgramProfile { run_id, .. } | Self::ProgramLog { run_id, .. } => run_id,
        }
    }
}

/// Lists all 5 `evolve://` RFC 6570 URI templates.
pub fn list_resource_templates() -> Vec<ResourceTemplate> {
    [
        ("evolve://runs/{run_id}/summary", "run-summary", "Run Summary", "Compact JSON summary of run progress, islands, and best candidate.", "application/json"),
        ("evolve://runs/{run_id}/programs/{id}/source{?lines}", "program-source", "Program Source", "Candidate source code, optionally line-sliced via `?lines=start-end` (1-indexed inclusive).", "text/plain"),
        ("evolve://runs/{run_id}/programs/{id}/diff", "program-diff", "Program Diff", "Unified diff between candidate and parent program.", "text/x-diff"),
        ("evolve://runs/{run_id}/programs/{id}/profile", "program-profile", "Program Profile", "Profiler hotspot report for the evaluated candidate.", "application/json"),
        ("evolve://runs/{run_id}/programs/{id}/log", "program-log", "Program Log", "Evaluation stdout, stderr, and traceback log.", "text/plain"),
    ].into_iter().map(|(u, n, t, d, m)| ResourceTemplate::new(u, n).with_title(t).with_description(d).with_mime_type(m)).collect()
}

/// Builds concrete summary resource descriptors for all active run/session IDs.
pub fn summary_resources(run_ids: &[String]) -> Vec<Resource> {
    run_ids.iter().map(|id| Resource::new(format!("evolve://runs/{id}/summary"), format!("summary:{id}")).with_description(format!("Run summary for {id}")).with_mime_type("application/json")).collect()
}

/// Parses an `evolve://` URI (supporting `?lines=start-end` on `/source`).
pub fn parse_resource_uri(uri: &str) -> Result<ResourceTarget, String> {
    let rest = uri.strip_prefix("evolve://runs/").ok_or_else(|| format!("unsupported resource URI scheme/prefix: {uri:?}"))?;
    let (path, query) = rest.split_once('?').map_or((rest, None), |(p, q)| (p, Some(q)));
    let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    match segs.as_slice() {
        [r, "summary"] => Ok(ResourceTarget::Summary { run_id: (*r).to_owned() }),
        [r, "programs", pid, "source"] => Ok(ResourceTarget::ProgramSource { run_id: (*r).to_owned(), program_id: (*pid).to_owned(), lines: query.map(parse_lines_query).transpose()?.flatten() }),
        [r, "programs", pid, "diff"] => Ok(ResourceTarget::ProgramDiff { run_id: (*r).to_owned(), program_id: (*pid).to_owned() }),
        [r, "programs", pid, "profile"] => Ok(ResourceTarget::ProgramProfile { run_id: (*r).to_owned(), program_id: (*pid).to_owned() }),
        [r, "programs", pid, "log"] => Ok(ResourceTarget::ProgramLog { run_id: (*r).to_owned(), program_id: (*pid).to_owned() }),
        _ => Err(format!("invalid evolve:// resource URI: {uri:?}")),
    }
}

fn parse_lines_query(query: &str) -> Result<Option<(usize, usize)>, String> {
    let Some(v) = query.split('&').find_map(|pair| pair.strip_prefix("lines=")) else { return Ok(None) };
    let (s, e) = v.split_once('-').ok_or_else(|| format!("invalid lines range {v:?}; expected start-end"))?;
    let start: usize = s.parse().map_err(|_| format!("invalid start line {s:?}"))?;
    let end: usize = e.parse().map_err(|_| format!("invalid end line {e:?}"))?;
    if start == 0 || end < start { return Err(format!("invalid lines range {start}-{end} (must satisfy 1 <= start <= end)")); }
    Ok(Some((start, end)))
}

/// Slices text to 1-indexed inclusive `[start, end]` lines.
pub fn slice_lines(text: &str, range: Option<(usize, usize)>) -> String {
    let Some((start, end)) = range else { return text.to_owned() };
    text.lines().enumerate().filter_map(|(i, line)| (i + 1 >= start && i < end).then_some(line)).collect::<Vec<_>>().join("\n")
}

/// Wraps text payload in an MCP [`ReadResourceResult`].
pub fn text_resource_result(uri: String, mime_type: &str, text: String) -> ReadResourceResult {
    ReadResourceResult::new(vec![ResourceContents::text(text, uri).with_mime_type(mime_type)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_five_templates_and_lines_query() {
        assert_eq!(parse_resource_uri("evolve://runs/r1/summary").unwrap(), ResourceTarget::Summary { run_id: "r1".into() });
        assert_eq!(parse_resource_uri("evolve://runs/r1/programs/p9/source?lines=10-25").unwrap(), ResourceTarget::ProgramSource { run_id: "r1".into(), program_id: "p9".into(), lines: Some((10, 25)) });
        assert_eq!(parse_resource_uri("evolve://runs/r1/programs/p9/diff").unwrap(), ResourceTarget::ProgramDiff { run_id: "r1".into(), program_id: "p9".into() });
        assert_eq!(parse_resource_uri("evolve://runs/r1/programs/p9/profile").unwrap(), ResourceTarget::ProgramProfile { run_id: "r1".into(), program_id: "p9".into() });
        assert_eq!(parse_resource_uri("evolve://runs/r1/programs/p9/log").unwrap(), ResourceTarget::ProgramLog { run_id: "r1".into(), program_id: "p9".into() });
        assert!(parse_resource_uri("evolve://runs/r1/programs/p9/source?lines=0-5").is_err());
        assert!(parse_resource_uri("evolve://runs/r1/programs/p9/source?lines=9-3").is_err());
    }

    #[test]
    fn slices_lines_inclusively() {
        assert_eq!(slice_lines("a\nb\nc\nd\ne", Some((2, 4))), "b\nc\nd");
        assert_eq!(slice_lines("a\nb\nc", None), "a\nb\nc");
    }
}
