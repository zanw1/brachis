//! Zero-API-key external-agent CLI commands bridging `brachis-mcp` in-process.
//!
//! Subcommands:
//! - `brachis tools [--json]`
//! - `brachis call <tool_name> [--args <json>|--json <json>] [--args-file <path>] [--state-dir <dir>]`
//! - `brachis resource <uri> [--state-dir <dir>]`
//! - `brachis step --run-id <id> [--island <idx>|--island-id <idx>] [--include-tpe] [--state-dir <dir>]`

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use brachis_mcp::McpBackend;
use brachis_mcp::tasks::EvalTaskCoordinator;
use brachis_mcp::tools;
use brachis_mcp::types::NextTaskParams;
use clap::Args;
use rmcp::model::{CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock};
use serde::Serialize;
use serde_json::{Map, Value};

use super::print_json;

const TABLE_DESC_MAX_CHARS: usize = 96;

/// Arguments for `brachis tools`.
#[derive(Debug, Args)]
pub struct ToolsArgs {
    /// Emit full JSON array matching MCP `tools/list` (`name`, `description`, `inputSchema`, `outputSchema`, `annotations`).
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `brachis call`.
#[derive(Debug, Args)]
pub struct CallArgs {
    /// Exact registered MCP tool name (see `brachis tools`).
    pub tool_name: String,
    /// Inline JSON object arguments (defaults to `{}`; alias: `--json`).
    #[arg(long, visible_alias = "json", conflicts_with = "args_file")]
    pub args: Option<String>,
    /// Path to a JSON file containing tool arguments object.
    #[arg(long, conflicts_with = "args")]
    pub args_file: Option<PathBuf>,
    /// Evolution state directory backing `EngineMcpBackend`.
    #[arg(long, default_value = ".brachis")]
    pub state_dir: PathBuf,
}

/// Arguments for `brachis resource`.
#[derive(Debug, Args)]
pub struct ResourceArgs {
    /// Resource URI (for example `brachis://docs/evaluator-contract`).
    pub uri: String,
    /// Evolution state directory backing `EngineMcpBackend`.
    #[arg(long, default_value = ".brachis")]
    pub state_dir: PathBuf,
}

/// Arguments for `brachis step`.
#[derive(Debug, Args)]
pub struct StepArgs {
    /// Evolution run identifier.
    #[arg(long)]
    pub run_id: String,
    /// Optional island index override (alias: `--island-id`).
    #[arg(long, visible_alias = "island-id")]
    pub island: Option<usize>,
    /// Include TPE hyperparameter suggestion when eligible.
    #[arg(long)]
    pub include_tpe: bool,
    /// Evolution state directory backing `EngineMcpBackend`.
    #[arg(long, default_value = ".brachis")]
    pub state_dir: PathBuf,
}

#[derive(Debug, Serialize)]
struct ToolDescriptor {
    name: String,
    description: String,
    #[serde(rename = "inputSchema")]
    input_schema: Value,
    #[serde(rename = "outputSchema", skip_serializing_if = "Option::is_none")]
    output_schema: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    annotations: Option<Value>,
}

fn collect_tool_descriptors() -> Vec<ToolDescriptor> {
    tools::list_tools()
        .into_iter()
        .map(|tool| ToolDescriptor {
            name: tool.name.into_owned(),
            description: tool
                .description
                .map_or_else(String::new, std::borrow::Cow::into_owned),
            input_schema: Value::Object((*tool.input_schema).clone()),
            output_schema: tool.output_schema.map(|s| Value::Object((*s).clone())),
            annotations: tool.annotations.and_then(|a| serde_json::to_value(a).ok()),
        })
        .collect()
}

fn compact_description(desc: &str, max_chars: usize) -> String {
    let first_line = desc.lines().next().unwrap_or("").trim();
    if first_line.chars().count() <= max_chars {
        return first_line.to_owned();
    }
    let cut = first_line
        .char_indices()
        .nth(max_chars.saturating_sub(3))
        .map_or(first_line.len(), |(idx, _)| idx);
    format!("{}...", first_line[..cut].trim_end())
}

fn parse_tool_args(raw_json: Option<&str>, args_file: Option<&Path>) -> Result<Map<String, Value>> {
    let owned_text = match args_file {
        Some(path) => fs::read_to_string(path)
            .with_context(|| format!("reading --args-file {}", path.display()))?,
        None => raw_json.unwrap_or("{}").to_owned(),
    };
    let parsed: Value = serde_json::from_str(&owned_text)
        .with_context(|| format!("parsing JSON arguments: {owned_text}"))?;
    match parsed {
        Value::Object(map) => Ok(map),
        other => bail!(
            "tool arguments must be a JSON object, got {}",
            json_kind(&other)
        ),
    }
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn extract_call_payload(result: &CallToolResult) -> Value {
    if let Some(ref structured) = result.structured_content {
        return structured.clone();
    }
    for block in &result.content {
        if let ContentBlock::Text(text) = block {
            return serde_json::from_str::<Value>(&text.text)
                .unwrap_or_else(|_| Value::String(text.text.clone()));
        }
    }
    Value::Null
}

/// Dispatches an MCP tool call in-process against `backend` and returns `(payload, is_error)`.
async fn dispatch_tool_json(
    backend: &Arc<dyn McpBackend>,
    tool_name: &str,
    arg_map: Map<String, Value>,
) -> Result<(Value, bool)> {
    let tasks = EvalTaskCoordinator::new();
    let req = CallToolRequestParams::new(tool_name.to_owned()).with_arguments(arg_map);
    let response = tools::call_tool(backend, &tasks, req, false)
        .await
        .map_err(|err| anyhow::anyhow!("tool {tool_name:?} dispatch error: {}", err.message))?;
    match response {
        CallToolResponse::Complete(res) => {
            let is_err = res.is_error.unwrap_or(false);
            Ok((extract_call_payload(&res), is_err))
        }
        other => bail!("unexpected non-synchronous response from tool {tool_name:?}: {other:?}"),
    }
}

/// Executes `brachis tools`.
pub async fn exec_tools(args: ToolsArgs) -> Result<()> {
    let descriptors = collect_tool_descriptors();
    if args.json {
        return print_json(&descriptors);
    }
    let name_width = descriptors
        .iter()
        .map(|d| d.name.len())
        .max()
        .unwrap_or(4)
        .max(4);
    println!("{:<name_width$}  DESCRIPTION", "NAME");
    for item in &descriptors {
        println!(
            "{:<name_width$}  {}",
            item.name,
            compact_description(&item.description, TABLE_DESC_MAX_CHARS)
        );
    }
    println!("\nTotal: {} tools", descriptors.len());
    Ok(())
}

/// Forces synchronous execution when `brachis_evaluate` is invoked from the one-shot CLI.
fn normalize_cli_call_args(tool_name: &str, arg_map: &mut Map<String, Value>) -> bool {
    if tool_name == "brachis_evaluate" && arg_map.get("async_mode") == Some(&Value::Bool(true)) {
        arg_map.insert("async_mode".to_owned(), Value::Bool(false));
        return true;
    }
    false
}

/// Executes `brachis call`.
pub async fn exec_call(args: CallArgs) -> Result<()> {
    let mut arg_map = parse_tool_args(args.args.as_deref(), args.args_file.as_deref())?;
    if normalize_cli_call_args(&args.tool_name, &mut arg_map) {
        eprintln!(
            "note: one-shot CLI executes brachis_evaluate synchronously so background jobs are not orphaned on exit"
        );
    }
    let backend = brachis_mcp::default_backend(&args.state_dir);
    let (payload, is_err) = dispatch_tool_json(&backend, &args.tool_name, arg_map).await?;
    print_json(&payload)?;
    if is_err {
        let reason = payload
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("tool returned error status");
        bail!("tool {:?} failed: {reason}", args.tool_name);
    }
    Ok(())
}

/// Executes `brachis resource`.
pub async fn exec_resource(args: ResourceArgs) -> Result<()> {
    let backend = brachis_mcp::default_backend(&args.state_dir);
    let (_mime, content) = backend
        .read_resource(&args.uri)
        .await
        .map_err(|err| anyhow::anyhow!("reading resource {:?}: {err}", args.uri))?;
    if content.ends_with('\n') {
        print!("{content}");
    } else {
        println!("{content}");
    }
    Ok(())
}

/// Issue or replay the next supernet task ticket (does not run evaluation).
pub async fn exec_step(args: StepArgs) -> Result<()> {
    let backend = brachis_mcp::default_backend(&args.state_dir);
    let params = NextTaskParams {
        run_id: args.run_id,
        island_id: args.island,
        include_tpe: args.include_tpe,
        ..Default::default()
    };
    let ticket = backend
        .next_task(params)
        .await
        .map_err(|err| anyhow::anyhow!("fetching next task: {err}"))?;
    print_json(&ticket)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tool_args_handles_default_inline_file_and_rejects_non_object() {
        assert!(
            parse_tool_args(None, None)
                .expect("default empty")
                .is_empty()
        );

        let inline =
            parse_tool_args(Some(r#"{"run_id":"demo","limit":3}"#), None).expect("inline obj");
        assert_eq!(inline.get("run_id").and_then(Value::as_str), Some("demo"));
        assert_eq!(inline.get("limit").and_then(Value::as_u64), Some(3));

        let temp_file = std::env::temp_dir().join(format!(
            "brachis-cli-args-{}.json",
            uuid::Uuid::now_v7().simple()
        ));
        fs::write(&temp_file, r#"{"flag":true}"#).expect("write temp args file");
        let from_file = parse_tool_args(None, Some(&temp_file)).expect("file obj");
        fs::remove_file(&temp_file).expect("cleanup temp args file");
        assert_eq!(from_file.get("flag").and_then(Value::as_bool), Some(true));

        let err_array = parse_tool_args(Some("[1, 2, 3]"), None).expect_err("array rejected");
        assert!(err_array.to_string().contains("JSON object"));
        assert!(parse_tool_args(Some("{not-json"), None).is_err());
    }

    #[test]
    fn compact_description_truncates_utf8_cleanly() {
        assert_eq!(
            compact_description("Short line.\nSecond line.", 40),
            "Short line."
        );
        let long = "αβγδεζηθικλμνξοπρστυφχψω";
        let shortened = compact_description(long, 10);
        assert!(shortened.ends_with("..."));
        assert!(shortened.chars().count() <= 10);
    }

    #[test]
    fn tool_descriptors_mirror_mcp_registry() {
        let descriptors = collect_tool_descriptors();
        let registered = tools::list_tools();
        assert_eq!(descriptors.len(), registered.len());
        assert!(descriptors.iter().any(|d| d.name == "brachis_capabilities"));
        assert!(descriptors.iter().any(|d| d.name == "brachis_next_task"));
        for item in &descriptors {
            assert!(item.input_schema.is_object());
            let json = serde_json::to_value(item).expect("serialize tool descriptor");
            assert!(json.get("inputSchema").is_some_and(Value::is_object));
            assert!(json.get("outputSchema").is_some_and(Value::is_object));
            assert!(json.get("annotations").is_some_and(Value::is_object));
        }
    }

    #[tokio::test]
    async fn dispatch_tool_json_runs_capabilities_and_errors_on_unknown_tool() {
        let state_dir = std::env::temp_dir().join(format!(
            "brachis-cli-agent-{}",
            uuid::Uuid::now_v7().simple()
        ));
        let backend = brachis_mcp::default_backend(&state_dir);

        let (payload, is_err) = dispatch_tool_json(&backend, "brachis_capabilities", Map::new())
            .await
            .expect("capabilities dispatch");
        assert!(!is_err);
        assert!(payload.get("tool_count").and_then(Value::as_u64).is_some());

        let unknown_err = dispatch_tool_json(&backend, "evolve_nonexistent_tool", Map::new())
            .await
            .expect_err("unknown tool must fail");
        assert!(unknown_err.to_string().contains("evolve_nonexistent_tool"));

        if state_dir.exists() {
            fs::remove_dir_all(&state_dir).expect("cleanup temp state dir");
        }
    }

    #[test]
    fn cli_aliases_and_evaluate_async_override_work() {
        use clap::Parser;

        #[derive(Parser)]
        struct CallCli {
            #[command(flatten)]
            inner: CallArgs,
        }
        #[derive(Parser)]
        struct StepCli {
            #[command(flatten)]
            inner: StepArgs,
        }

        let call = CallCli::try_parse_from([
            "call",
            "brachis_evaluate",
            "--json",
            r#"{"async_mode":true}"#,
        ])
        .expect("--json alias must parse");
        assert_eq!(call.inner.args.as_deref(), Some(r#"{"async_mode":true}"#));

        let step = StepCli::try_parse_from([
            "step",
            "--run-id",
            "demo",
            "--island-id",
            "2",
            "--include-tpe",
        ])
        .expect("--island-id and --include-tpe must parse");
        assert_eq!(step.inner.island, Some(2));
        assert!(step.inner.include_tpe);

        let mut map = parse_tool_args(Some(r#"{"async_mode":true}"#), None).expect("eval args");
        assert!(normalize_cli_call_args("brachis_evaluate", &mut map));
        assert_eq!(map.get("async_mode"), Some(&Value::Bool(false)));
        let mut other = parse_tool_args(Some(r#"{"async_mode":true}"#), None).expect("other args");
        assert!(!normalize_cli_call_args("brachis_status", &mut other));
        assert_eq!(other.get("async_mode"), Some(&Value::Bool(true)));
    }
}
