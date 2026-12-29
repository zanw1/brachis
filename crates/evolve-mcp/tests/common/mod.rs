//! Shared integration-test harness helpers for `evolve-mcp` test suites.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use evolve_mcp::backend::McpBackend;
use evolve_mcp::tasks::EvalTaskCoordinator;
use evolve_mcp::tools;
use rmcp::model::{CallToolRequestParams, CallToolResponse, ContentBlock};
use serde_json::{Map, Value};

/// Creates a uniquely named temporary directory under the system temp dir.
pub fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "evolve-mcp-test-{label}-{}",
        uuid::Uuid::now_v7().simple()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Builds a `tools/call` parameter object from a tool name and JSON arguments object.
pub fn call_params(name: &str, args: Value) -> CallToolRequestParams {
    let map = match args {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    CallToolRequestParams::new(name.to_owned()).with_arguments(map)
}

/// Invokes a synchronous MCP tool and returns `(structured_json, content_blocks, is_error)`.
pub async fn invoke(
    backend: &Arc<dyn McpBackend>,
    tasks: &EvalTaskCoordinator,
    name: &str,
    args: Value,
    client_tasks: bool,
) -> (Value, Vec<ContentBlock>, bool) {
    let resp = tools::call_tool(backend, tasks, call_params(name, args), client_tasks)
        .await
        .expect("call_tool should succeed");
    match resp {
        CallToolResponse::Complete(res) => {
            let is_err = res.is_error.unwrap_or(false);
            let structured = res.structured_content.unwrap_or(Value::Null);
            (structured, res.content, is_err)
        }
        other => panic!("expected Complete response, got {other:?}"),
    }
}
