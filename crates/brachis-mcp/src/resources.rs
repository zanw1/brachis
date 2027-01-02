//! Thin `rmcp` wrapper around `brachis_api::resources` exposing the 6 canonical read-only templates.

pub use brachis_api::resources::{
    EVALUATOR_CONTRACT_MARKDOWN, ResourceTarget, canonical_resource_templates, parse_resource_uri,
    slice_lines,
};
use rmcp::model::{ReadResourceResult, Resource, ResourceContents, ResourceTemplate};

/// Returns all registered `brachis://` RFC 6570 URI templates (canonical, artifact, and tool schema).
#[must_use]
pub fn list_resource_templates() -> Vec<ResourceTemplate> {
    canonical_resource_templates()
        .iter()
        .map(|spec| {
            ResourceTemplate::new(spec.uri_template, spec.name)
                .with_title(spec.title)
                .with_description(spec.description)
                .with_mime_type(spec.mime_type)
        })
        .collect()
}

/// Builds concrete summary resource descriptors for workspace config and active runs.
#[must_use]
pub fn summary_resources(run_ids: &[String]) -> Vec<Resource> {
    let mut out = vec![
        Resource::new("brachis://workspace/config", "workspace-config")
            .with_description("Active workspace configuration and engine capabilities")
            .with_mime_type("application/json"),
    ];
    out.extend(run_ids.iter().map(|id| {
        Resource::new(
            format!("brachis://runs/{id}/status"),
            format!("status:{id}"),
        )
        .with_description(format!("Run status for {id}"))
        .with_mime_type("application/json")
    }));
    out
}

/// Wraps text payload in an MCP [`ReadResourceResult`].
#[must_use]
pub fn text_resource_result(uri: String, mime_type: &str, text: String) -> ReadResourceResult {
    ReadResourceResult::new(vec![
        ResourceContents::text(text, uri).with_mime_type(mime_type),
    ])
}
