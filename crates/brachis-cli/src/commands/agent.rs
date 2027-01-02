//! Zero-API-key CLI commands reusing `brachis-api`'s `CommandSpecRegistry` and `BrachisService`.
//!
//! Preserves `tools`, `call`, `resource`, and `step`, and exposes direct typed subcommands
//! for all 6 domain commands (`workspace`, `evolve`, `evaluate`, `synthesize`, `diagnose`, `exec`)
//! with `--json` and `--dry-run` support and zero duplicated parsing logic.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use brachis_api::BrachisService;
use brachis_api::commands::{
    CommandSpecRegistry, DiagnoseCommand, EvaluateCommand, EvolveCommand, ExecCommand,
    SynthesizeCommand, WorkspaceCommand,
};
use clap::Args;
use serde::Serialize;
use serde_json::{Map, Value};

use super::print_json;

const TABLE_DESC_MAX_CHARS: usize = 96;

/// Arguments for `brachis tools`.
#[derive(Debug, Args)]
pub struct ToolsArgs {
    /// Emit full JSON array of the 6 registered domain commands and their schemas.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `brachis call`.
#[derive(Debug, Args)]
pub struct CallArgs {
    /// Registered domain command name (see `brachis tools`).
    pub tool_name: String,
    /// Inline JSON object arguments (defaults to `{}`; alias: `--json`).
    #[arg(long, visible_alias = "json", conflicts_with = "args_file")]
    pub args: Option<String>,
    /// Path to a JSON file containing command arguments object.
    #[arg(long, conflicts_with = "args")]
    pub args_file: Option<PathBuf>,
    /// Preview the normalized request without mutating state.
    #[arg(long)]
    pub dry_run: bool,
    /// Evolution state directory backing `BrachisService`.
    #[arg(long, default_value = ".brachis")]
    pub state_dir: PathBuf,
}

/// Arguments for `brachis resource`.
#[derive(Debug, Args)]
pub struct ResourceArgs {
    /// Resource URI (for example `brachis://workspace/config`).
    pub uri: String,
    /// Emit output wrapped in a JSON object (`{uri, mime_type, content}`).
    #[arg(long)]
    pub json: bool,
    /// Evolution state directory backing `BrachisService`.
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
    /// Preview the normalized `ask_ticket` call without mutating state.
    #[arg(long)]
    pub dry_run: bool,
    /// Evolution state directory backing `BrachisService`.
    #[arg(long, default_value = ".brachis")]
    pub state_dir: PathBuf,
}

/// Shared wrapper attaching `--state-dir` and `--json` to any of the 6 domain commands.
#[derive(Debug, Args)]
pub struct DomainCliArgs<T: Args> {
    /// Evolution state directory backing `BrachisService`.
    #[arg(long, default_value = ".brachis")]
    pub state_dir: PathBuf,
    /// Emit compact single-line JSON instead of pretty-printed JSON.
    #[arg(long)]
    pub json: bool,
    #[command(flatten)]
    pub command: T,
}

#[derive(Debug, Serialize)]
struct CommandDescriptor {
    name: &'static str,
    title: &'static str,
    description: &'static str,
    actions: &'static [&'static str],
    #[serde(rename = "inputSchema")]
    input_schema: Value,
    read_only: bool,
    destructive: bool,
    idempotent: bool,
}

fn collect_descriptors() -> Vec<CommandDescriptor> {
    CommandSpecRegistry::build()
        .all()
        .iter()
        .map(|spec| CommandDescriptor {
            name: spec.name,
            title: spec.title,
            description: spec.description,
            actions: spec.actions,
            input_schema: Value::Object(spec.input_schema.clone()),
            read_only: spec.read_only,
            destructive: spec.destructive,
            idempotent: spec.idempotent,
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
        other => bail!("command arguments must be a JSON object, got {other}"),
    }
}

fn normalize_cli_call_args(tool_name: &str, arg_map: &mut Map<String, Value>, dry_run: bool) {
    if dry_run {
        arg_map.insert("dry_run".to_owned(), Value::Bool(true));
    }
    if tool_name == "brachis_evaluate" && arg_map.get("async_mode") == Some(&Value::Bool(true)) {
        arg_map.insert("async_mode".to_owned(), Value::Bool(false));
        eprintln!(
            "note: one-shot CLI executes brachis_evaluate synchronously so background jobs are not orphaned on exit"
        );
    }
}

fn emit_value(value: &Value, compact_json: bool) -> Result<()> {
    if compact_json {
        println!("{}", serde_json::to_string(value)?);
        Ok(())
    } else {
        print_json(value)
    }
}

/// Executes `brachis tools`.
pub async fn exec_tools(args: ToolsArgs) -> Result<()> {
    let descriptors = collect_descriptors();
    if args.json {
        return print_json(&descriptors);
    }
    let name_width = descriptors.iter().map(|d| d.name.len()).max().unwrap_or(4);
    println!("{:<name_width$}  DESCRIPTION", "NAME");
    for item in &descriptors {
        println!(
            "{:<name_width$}  {}",
            item.name,
            compact_description(item.description, TABLE_DESC_MAX_CHARS)
        );
    }
    println!("\nTotal: {} domain commands", descriptors.len());
    Ok(())
}

/// Executes `brachis call`.
pub async fn exec_call(args: CallArgs) -> Result<()> {
    let mut arg_map = parse_tool_args(args.args.as_deref(), args.args_file.as_deref())?;
    normalize_cli_call_args(&args.tool_name, &mut arg_map, args.dry_run);
    let service = brachis_mcp::default_service(&args.state_dir);
    let payload = service
        .execute_by_name(&args.tool_name, Value::Object(arg_map))
        .await
        .map_err(|err| anyhow::anyhow!("{}", err.to_structured_json()))?;
    print_json(&payload)
}

/// Executes `brachis resource`.
pub async fn exec_resource(args: ResourceArgs) -> Result<()> {
    let service = brachis_mcp::default_service(&args.state_dir);
    let (mime_type, content) = service
        .read_resource(&args.uri)
        .await
        .map_err(|err| anyhow::anyhow!("reading resource {:?}: {err}", args.uri))?;
    if args.json {
        return print_json(&serde_json::json!({
            "uri": args.uri,
            "mime_type": mime_type,
            "content": content,
        }));
    }
    if content.ends_with('\n') {
        print!("{content}");
    } else {
        println!("{content}");
    }
    Ok(())
}

/// Issues or replays the next evolution task ticket via `BrachisService::execute_evolve`.
pub async fn exec_step(args: StepArgs) -> Result<()> {
    let service = brachis_mcp::default_service(&args.state_dir);
    let mut params = std::collections::BTreeMap::new();
    params.insert("include_tpe".to_owned(), Value::Bool(args.include_tpe));
    if let Some(island) = args.island {
        params.insert("island_id".to_owned(), serde_json::json!(island));
    }
    let cmd = EvolveCommand {
        action: brachis_api::commands::EvolveAction::AskTicket,
        run_id: Some(args.run_id),
        ticket_id: None,
        dry_run: args.dry_run,
        params,
    };
    let out = service
        .execute_evolve(cmd, None)
        .await
        .map_err(|err| anyhow::anyhow!("fetching next task: {err}"))?;
    print_json(&out)
}

/// Executes `brachis workspace`.
pub async fn exec_workspace(args: DomainCliArgs<WorkspaceCommand>) -> Result<()> {
    let service = BrachisService::open(&args.state_dir);
    let out = service
        .execute_workspace(args.command)
        .await
        .map_err(|err| anyhow::anyhow!("{}", err.to_structured_json()))?;
    emit_value(&out, args.json)
}

/// Executes `brachis evolve`.
pub async fn exec_evolve(args: DomainCliArgs<EvolveCommand>) -> Result<()> {
    let service = BrachisService::open(&args.state_dir);
    let out = service
        .execute_evolve(args.command, None)
        .await
        .map_err(|err| anyhow::anyhow!("{}", err.to_structured_json()))?;
    emit_value(&out, args.json)
}

/// Executes `brachis evaluate`.
pub async fn exec_evaluate(mut args: DomainCliArgs<EvaluateCommand>) -> Result<()> {
    if args.command.async_mode {
        args.command.async_mode = false;
        eprintln!(
            "note: one-shot CLI executes evaluate synchronously so background jobs are not orphaned on exit"
        );
    }
    let service = BrachisService::open(&args.state_dir);
    let out = service
        .execute_evaluate(args.command, None)
        .await
        .map_err(|err| anyhow::anyhow!("{}", err.to_structured_json()))?;
    emit_value(&out, args.json)
}

/// Executes `brachis synthesize`.
pub async fn exec_synthesize(args: DomainCliArgs<SynthesizeCommand>) -> Result<()> {
    let service = BrachisService::open(&args.state_dir);
    let out = service
        .execute_synthesize(args.command)
        .await
        .map_err(|err| anyhow::anyhow!("{}", err.to_structured_json()))?;
    emit_value(&out, args.json)
}

/// Executes `brachis diagnose`.
pub async fn exec_diagnose(args: DomainCliArgs<DiagnoseCommand>) -> Result<()> {
    let service = BrachisService::open(&args.state_dir);
    let out = service
        .execute_diagnose(args.command)
        .await
        .map_err(|err| anyhow::anyhow!("{}", err.to_structured_json()))?;
    emit_value(&out, args.json)
}

/// Executes `brachis exec`.
pub async fn exec_script(args: DomainCliArgs<ExecCommand>) -> Result<()> {
    let service = BrachisService::open(&args.state_dir);
    let out = service
        .execute_exec(args.command)
        .await
        .map_err(|err| anyhow::anyhow!("{}", err.to_structured_json()))?;
    emit_value(&out, args.json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptors_mirror_six_command_registry() {
        let descriptors = collect_descriptors();
        assert_eq!(descriptors.len(), 6);
        assert!(descriptors.iter().any(|d| d.name == "brachis_workspace"));
        assert!(descriptors.iter().any(|d| d.name == "brachis_exec"));
        for item in &descriptors {
            assert!(item.input_schema.is_object());
        }
    }

    #[test]
    fn parse_tool_args_rejects_non_object() {
        assert!(parse_tool_args(None, None).unwrap().is_empty());
        assert!(parse_tool_args(Some("[1,2]"), None).is_err());
    }

    #[tokio::test]
    async fn call_supports_dry_run_and_typo_hints() {
        let state_dir = std::env::temp_dir().join(format!(
            "brachis-cli-agent-{}",
            uuid::Uuid::now_v7().simple()
        ));
        let service = brachis_mcp::default_service(&state_dir);
        let missing_err = service
            .execute_by_name(
                "brachis_workspace",
                serde_json::json!({"action": "init", "dry_run": true}),
            )
            .await
            .expect_err("dry run init without workspace_dir must fail validation");
        assert!(missing_err.to_string().contains("workspace_dir"));
        let preview = service
            .execute_by_name(
                "brachis_workspace",
                serde_json::json!({"action": "init", "workspace_dir": ".", "dry_run": true}),
            )
            .await
            .expect("dry run init");
        assert_eq!(preview.get("dry_run"), Some(&Value::Bool(true)));
        let err = service
            .execute_by_name("brachis_diagnoze", serde_json::json!({}))
            .await
            .expect_err("typo must fail with hint");
        assert_eq!(
            err.recovery_hint().and_then(|h| h.did_you_mean.as_deref()),
            Some("brachis_diagnose")
        );
        if state_dir.exists() {
            fs::remove_dir_all(&state_dir).expect("cleanup temp dir");
        }
    }
}
