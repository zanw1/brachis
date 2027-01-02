//! End-to-end integration tests for the thin 6-tool `brachis-mcp` adapter over `brachis-api`.

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::Arc;

use brachis_api::EngineBackend;
use brachis_api::idempotency::deterministic_idempotency_key;
use brachis_mcp::prompts;
use brachis_mcp::resources;
use brachis_mcp::server::{BrachisMcpServer, list_tools};
use brachis_mcp::{BrachisService, default_service};
use rmcp::model::{CallToolRequestParams, CallToolResponse, GetPromptRequestParams};
use serde_json::{Map, Value, json};

const BASELINE_TOOLS_LIST_BYTES: usize = 174_964;

fn temp_dir(label: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "brachis-six-tool-{label}-{}",
        uuid::Uuid::now_v7().simple()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn six_tools_three_prompts_six_resources_and_schema_shrink_over_80_pct() {
    let tools = list_tools();
    assert_eq!(tools.len(), 6, "expected strictly 6 MCP tools");
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
    assert_eq!(
        names,
        vec![
            "brachis_workspace",
            "brachis_evolve",
            "brachis_evaluate",
            "brachis_synthesize",
            "brachis_diagnose",
            "brachis_exec",
        ]
    );

    let serialized_bytes = serde_json::to_vec(&tools).expect("serialize tools").len();
    let approx_tokens = serialized_bytes.div_ceil(4);
    let reduction_pct =
        (1.0 - (serialized_bytes as f64 / BASELINE_TOOLS_LIST_BYTES as f64)) * 100.0;
    assert!(
        reduction_pct >= 80.0,
        "expected >= 80% schema reduction vs baseline {BASELINE_TOOLS_LIST_BYTES}B, got {serialized_bytes}B ({approx_tokens} tok, {reduction_pct:.2}%)"
    );

    let prompt_defs = prompts::list_prompts();
    assert_eq!(prompt_defs.len(), 3);
    let prompt_names: Vec<&str> = prompt_defs.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(
        prompt_names,
        vec!["/evolve_kernel", "/diagnose_rejection", "/audit_champion"]
    );
    for name in [
        "/evolve_kernel",
        "evolve_kernel",
        "/diagnose_rejection",
        "/audit_champion",
    ] {
        let mut args = Map::new();
        args.insert("run_id".to_owned(), json!("demo-run"));
        let rendered = prompts::get_prompt(&GetPromptRequestParams::new(name).with_arguments(args))
            .expect("render prompt");
        assert!(!rendered.messages.is_empty());
    }

    let templates = resources::list_resource_templates();
    assert_eq!(templates.len(), 16);
    let uris: Vec<&str> = templates.iter().map(|t| t.uri_template.as_str()).collect();
    assert!(
        uris.iter()
            .any(|u| u.starts_with("brachis://workspace/config"))
    );
    assert!(uris.iter().any(|u| u.contains("/status")));
    assert!(uris.iter().any(|u| u.contains("/supernet/dag")));
    assert!(uris.iter().any(|u| u.contains("/archives/{island}/pareto")));
    assert!(
        uris.iter()
            .any(|u| u.contains("/ledger/receipts/{ticket_id}"))
    );
    assert!(uris.iter().any(|u| u.contains("/events")));
    assert!(uris.contains(&"brachis://tools/schemas"));
    assert!(uris.contains(&"brachis://tools/{tool}/{action}/schema"));
    assert!(uris.iter().any(|u| u.contains("/programs/{cid}/source")));
}

#[tokio::test]
async fn tolerant_parsing_recovery_hints_secret_guard_and_idempotency() {
    let dir = temp_dir("guard");
    let service = default_service(&dir);

    // Unknown tool returns did_you_mean + valid_values
    let err = service
        .execute_by_name("brachis_diagnoze", json!({}))
        .await
        .expect_err("mistyped tool must fail");
    let err_json = err.to_structured_json();
    assert_eq!(err_json["did_you_mean"], "brachis_diagnose");
    assert!(err_json["valid_values"].is_array());

    // Unknown action returns did_you_mean + valid_values
    let action_err = service
        .execute_by_name("brachis_workspace", json!({"action": "stauts"}))
        .await
        .expect_err("mistyped action must fail");
    let action_json = action_err.to_structured_json();
    assert_eq!(action_json["did_you_mean"], "status");
    assert!(action_json["valid_values"].is_array());

    // Secret guard rejects credential fields and token literals
    assert!(
        service
            .execute_by_name(
                "brachis_workspace",
                json!({"action": "capabilities", "api_key": "should-fail"}),
            )
            .await
            .is_err()
    );
    assert!(
        service
            .execute_by_name(
                "brachis_exec",
                json!({"script": "log(\"ok\")", "vars": {"note": "sk-1234567890abcdefghij"}}),
            )
            .await
            .is_err()
    );

    // Deterministic idempotency via dry_run (validating required fields first!)
    assert!(
        service
            .execute_by_name(
                "brachis_evolve",
                json!({"action": "commit_external", "run_id": "r1", "dry_run": true}),
            )
            .await
            .is_err(),
        "commit_external dry_run must catch missing required fields"
    );
    assert!(
        service
            .execute_by_name(
                "brachis_evolve",
                json!({
                    "action": "submit_ticket",
                    "run_id": "r1",
                    "observations": [{"statement": "a"}],
                }),
            )
            .await
            .is_err_and(|e| e.to_string().contains("submit_observations")),
        "submit_ticket must reject observations and hint submit_observations"
    );
    let p1 = service
        .execute_by_name(
            "brachis_evolve",
            json!({"action": "ask_ticket", "run_id": "r1", "dry_run": true}),
        )
        .await
        .expect("dry run 1");
    let p2 = service
        .execute_by_name(
            "brachis_evolve",
            json!({"action": "ask_ticket", "run_id": "r1", "dry_run": true}),
        )
        .await
        .expect("dry run 2");
    assert_eq!(p1["idempotency_key"], p2["idempotency_key"]);
    assert_ne!(
        deterministic_idempotency_key("evolve", "ask_ticket", &json!({"a": 1})),
        deterministic_idempotency_key("evolve", "ask_ticket", &json!({"a": 2}))
    );

    // Sketch-IR accepts string bottlenecks as well as object bottlenecks
    let sk = service
        .execute_by_name(
            "brachis_synthesize",
            json!({
                "action": "sketch_expand",
                "language": "rust",
                "bottlenecks": ["io_parse", "search"],
            }),
        )
        .await
        .expect("sketch_expand with string bottlenecks");
    assert!(sk["template_count"].as_u64().unwrap_or(0) >= 1);

    // Tool schema introspection resources
    let (_, all_schemas) = service
        .read_resource("brachis://tools/schemas")
        .await
        .expect("read all tool schemas");
    assert!(all_schemas.contains("submit_observations"));
    let (_, one_schema) = service
        .read_resource("brachis://tools/brachis_evolve/submit_observations/schema")
        .await
        .expect("read single action schema");
    let one_val: Value = serde_json::from_str(&one_schema).expect("valid schema json");
    assert_eq!(one_val["action"], "submit_observations");

    // config_path derives workspace_dir when omitted on init dry_run
    let init_preview = service
        .execute_by_name(
            "brachis_workspace",
            json!({
                "action": "init",
                "config_path": "/tmp/demo_ws/brachis.toml",
                "dry_run": true,
            }),
        )
        .await
        .expect("init dry_run with config_path only");
    assert_eq!(init_preview["payload"]["workspace_dir"], "/tmp/demo_ws");

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn exec_code_mode_snapshot_rollback_and_canonical_resources_end_to_end() {
    let dir = temp_dir("e2e");
    let ws = dir.join("ws");
    fs::create_dir_all(&ws).expect("create ws");
    fs::write(ws.join("main.py"), "def solve(x):\n    return x + 1\n").expect("write seed");
    fs::write(
        ws.join("evaluator.py"),
        "def evaluate(path):\n    return {'combined_score': 10.0}\n",
    )
    .expect("write evaluator");

    let backend = Arc::new(EngineBackend::new(dir.join("state")));
    let service = BrachisService::new(backend);

    // Init run via canonical workspace command
    let init_out = service
        .execute_by_name(
            "brachis_workspace",
            json!({
                "action": "init",
                "run_id": "demo",
                "workspace_dir": ws.display().to_string(),
                "evaluator_path": ws.join("evaluator.py").display().to_string(),
                "candidate_paths": ["main.py"],
                "evaluate_seed": false,
                "sandbox_mode": "trusted_host"
            }),
        )
        .await
        .expect("workspace init");
    let run_id = init_out["run_id"]
        .as_str()
        .expect("init returns run_id")
        .to_owned();
    assert!(!run_id.is_empty());

    // Snapshot & rollback
    let snap = service
        .execute_by_name(
            "brachis_workspace",
            json!({"action": "snapshot", "run_id": &run_id}),
        )
        .await
        .expect("snapshot");
    let snap_id = snap["snapshot_id"].as_str().expect("snapshot_id");
    assert!(snap["blake3_hex"].as_str().is_some_and(|s| s.len() == 64));

    let rb = service
        .execute_by_name(
            "brachis_workspace",
            json!({"action": "rollback", "run_id": &run_id, "snapshot_id": snap_id}),
        )
        .await
        .expect("rollback");
    assert_eq!(rb["snapshot_id"], snap_id);

    // Diagnostics: gate_margins & replay
    let margins = service
        .execute_by_name(
            "brachis_diagnose",
            json!({"action": "gate_margins", "run_id": &run_id}),
        )
        .await
        .expect("gate_margins");
    assert_eq!(margins["run_id"], run_id);
    let replay = service
        .execute_by_name(
            "brachis_diagnose",
            json!({"action": "replay", "run_id": &run_id}),
        )
        .await
        .expect("replay");
    assert_eq!(replay["run_id"], run_id);

    // All 6 canonical resources resolve
    for uri in [
        "brachis://workspace/config".to_owned(),
        format!("brachis://runs/{run_id}/status"),
        format!("brachis://runs/{run_id}/supernet/dag"),
        format!("brachis://runs/{run_id}/archives/0/pareto"),
        format!("brachis://runs/{run_id}/ledger/receipts/nonexistent"),
        format!("brachis://runs/{run_id}/events"),
    ] {
        let (mime, body) = service
            .read_resource(&uri)
            .await
            .expect("read canonical resource");
        assert_eq!(mime, "application/json");
        assert!(
            serde_json::from_str::<Value>(&body).is_ok(),
            "invalid JSON for {uri}"
        );
    }

    // Bounded Rhai Code Mode composes domain + resource calls
    let exec_out = service
        .execute_by_name(
            "brachis_exec",
            json!({
                "script": r#"
                    let runs = workspace(#{ action: "list_runs" });
                    let cfg = read_resource("brachis://workspace/config");
                    #{ run_count: runs.runs.len(), cfg_len: cfg.len() }
                "#,
                "dry_run": false
            }),
        )
        .await
        .expect("brachis_exec");
    assert_eq!(exec_out["runtime"], "rhai");
    assert_eq!(exec_out["host_calls"], 2);
    assert!(exec_out["value"]["run_count"].as_u64().unwrap_or(0) >= 1);

    let server = BrachisMcpServer::new(service);
    assert_eq!(server.service().registry().all().len(), 6);
    let _req = CallToolRequestParams::new("brachis_workspace");
    let _ = CallToolResponse::Complete(rmcp::model::CallToolResult::structured(json!({})));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stdio_example_emits_only_jsonrpc_and_exact_six_tools() {
    let mut child = Command::new("cargo")
        .args([
            "run",
            "-q",
            "-p",
            "brachis-mcp",
            "--example",
            "stdio_server",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stdio_server");

    let stdin = child.stdin.as_mut().expect("stdin");
    let frames = [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0.1"}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
        json!({"jsonrpc":"2.0","id":3,"method":"prompts/list","params":{}}),
        json!({"jsonrpc":"2.0","id":4,"method":"resources/templates/list","params":{}}),
    ];
    for frame in frames {
        writeln!(stdin, "{frame}").expect("write jsonrpc frame");
    }
    let _ = stdin.flush();
    drop(child.stdin.take());

    let out = child.wait_with_output().expect("wait stdio_server");
    assert!(
        out.status.success(),
        "stdio_server failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut saw_tools = false;
    let mut saw_prompts = false;
    let mut saw_templates = false;
    for line in stdout.lines().filter(|l| !l.trim().is_empty()) {
        let msg: Value = serde_json::from_str(line).expect("every stdout line must be JSON-RPC");
        match msg.get("id").and_then(Value::as_u64) {
            Some(2) => {
                let tools = msg["result"]["tools"].as_array().expect("tools array");
                assert_eq!(tools.len(), 6);
                let bytes = serde_json::to_vec(tools).expect("serialize tools").len();
                let pct = (1.0 - (bytes as f64 / BASELINE_TOOLS_LIST_BYTES as f64)) * 100.0;
                assert!(
                    pct >= 80.0,
                    "wire schema reduction {pct:.2}% < 80% ({bytes}B)"
                );
                saw_tools = true;
            }
            Some(3) => {
                assert_eq!(msg["result"]["prompts"].as_array().unwrap().len(), 3);
                saw_prompts = true;
            }
            Some(4) => {
                assert_eq!(
                    msg["result"]["resourceTemplates"].as_array().unwrap().len(),
                    16
                );
                saw_templates = true;
            }
            _ => {}
        }
    }
    assert!(saw_tools && saw_prompts && saw_templates);
}
