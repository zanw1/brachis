//! Comprehensive test suite for `evolve-mcp` running directly against real
//! `EngineMcpBackend` (`EngineHandle` + `Governor` + `SqliteStore`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use chrono::Utc;
use evolve_core::code::code_sha256;
use evolve_core::model::{EvalEvidence, EvalReport, EvalStatus, EvalTier, MeasurementTensor, Proposal, SandboxHandle};
use evolve_core::traits::EvalPipeline;
use evolve_mcp::backend::{McpBackend, engine::EngineMcpBackend};
use evolve_mcp::prompts;
use evolve_mcp::resources::{list_resource_templates, parse_resource_uri};
use evolve_mcp::server::{HttpConfig, router};
use evolve_mcp::skills_install::{
    ALL_SKILL_NAMES, SkillScope, SkillTarget, install_skills, resolve_skills_dir,
};
use evolve_mcp::tasks::EvalTaskCoordinator;
use evolve_mcp::tools;
use evolve_mcp::types::{
    ARTIFACT_SIZE_CAP_BYTES, MAX_ERROR_EXCERPT_CHARS, MAX_HANDOFF_BRIEF_BYTES, estimate_tokens,
};
use rmcp::model::{CallToolRequestParams, CallToolResponse, GetPromptRequestParams};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "evolve-mcp-test-{label}-{}",
        uuid::Uuid::now_v7().simple()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

type EvalCallback = Arc<dyn Fn(&str, &str) -> Result<(BTreeMap<String, f64>, String, serde_json::Value), String> + Send + Sync>;

struct TestEvaluator(EvalCallback);

#[async_trait]
impl EvalPipeline for TestEvaluator {
    async fn evaluate(&self, proposal: &Proposal, _sandbox: &SandboxHandle, tier: EvalTier) -> evolve_core::error::Result<EvalReport> {
        let hyp = proposal.rationale.as_deref().unwrap_or("");
        match (self.0)(&proposal.proposed_code, hyp) {
            Ok((metrics, stdout, raw_json)) => {
                let score = metrics.get("combined_score").copied();
                Ok(EvalReport {
                    candidate_id: proposal.id,
                    status: EvalStatus::Passed,
                    tier,
                    primary_score: score,
                    measurements: MeasurementTensor { scalar_scores: metrics, ..Default::default() },
                    evidence: EvalEvidence { stdout, raw_json: Some(raw_json), ..Default::default() },
                    integrity: Default::default(),
                    duration_ms: 1,
                    evaluated_at: Utc::now(),
                    error_message: None,
                })
            }
            Err(err) => Ok(EvalReport {
                candidate_id: proposal.id,
                status: EvalStatus::Failed,
                tier,
                primary_score: None,
                measurements: MeasurementTensor::default(),
                evidence: EvalEvidence { stderr: err.clone(), ..Default::default() },
                integrity: Default::default(),
                duration_ms: 1,
                evaluated_at: Utc::now(),
                error_message: Some(err),
            }),
        }
    }
}

fn call_params(name: &str, args: Value) -> CallToolRequestParams {
    let map = match args {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    CallToolRequestParams::new(name.to_owned()).with_arguments(map)
}

async fn invoke(
    backend: &Arc<dyn McpBackend>,
    tasks: &EvalTaskCoordinator,
    name: &str,
    args: Value,
    client_tasks: bool,
) -> (Value, Vec<rmcp::model::ContentBlock>, bool) {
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

#[test]
fn tool_catalog_has_all_21_tools_schemas_and_annotations() {
    let catalog = tools::list_tools();
    assert_eq!(catalog.len(), 21, "expected 10 core + 11 compat tools");
    let expected = [
        // 10 Core
        "evolve_run_init",
        "evolve_next_task",
        "evolve_evaluate",
        "evolve_eval_poll",
        "evolve_record_insight",
        "evolve_probe",
        "evolve_tpe_suggest",
        "evolve_status",
        "evolve_search_archive",
        "evolve_handoff_brief",
        // 11 additional compat (evolve_status shared -> all 12 openevolve-mcp names present)
        "evolve_init",
        "evolve_propose",
        "evolve_commit",
        "evolve_apply_diff",
        "evolve_migrate",
        "evolve_checkpoint",
        "evolve_resume",
        "evolve_best",
        "evolve_inspect_program",
        "evolve_list_sessions",
        "evolve_close",
    ];
    for name in expected {
        let tool = catalog
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing tool {name}"));
        assert!(tool.output_schema.is_some(), "{name} missing outputSchema");
        let ann = tool
            .annotations
            .as_ref()
            .unwrap_or_else(|| panic!("{name} missing annotations"));
        assert!(ann.read_only_hint.is_some());
        assert!(ann.idempotent_hint.is_some());
        assert!(ann.destructive_hint.is_some());
        assert!(ann.open_world_hint.is_some());
        // Verify JSON Schema 2020-12 dialect and zero secret fields in inputSchema.
        let schema_str = serde_json::to_string(&*tool.input_schema).unwrap();
        assert!(
            !schema_str.to_ascii_lowercase().contains("api_key"),
            "{name} schema must not expose api_key"
        );
        assert!(
            !schema_str.to_ascii_lowercase().contains("password"),
            "{name} schema must not expose password"
        );
        let schema_val = Value::Object((*tool.input_schema).clone());
        assert_eq!(
            schema_val.get("$schema").and_then(Value::as_str),
            Some("https://json-schema.org/draft/2020-12/schema"),
            "{name} should emit JSON Schema 2020-12"
        );
    }
    // Verify strong enum schemas self-document valid values.
    let init_schema = serde_json::to_string(&*tools::get_tool("evolve_run_init").unwrap().input_schema).unwrap();
    for tok in ["hybrid", "evolution_kernel", "trusted_host", "docker", "local"] {
        assert!(init_schema.contains(tok), "evolve_run_init schema missing {tok}: {init_schema}");
    }
    let eval_schema = serde_json::to_string(&*tools::get_tool("evolve_evaluate").unwrap().input_schema).unwrap();
    for tok in ["fast", "medium", "full", "architectural_pivot", "merge_specialists", "local_tune"] {
        assert!(eval_schema.contains(tok), "evolve_evaluate schema missing {tok}: {eval_schema}");
    }
    let probe_schema = serde_json::to_string(&*tools::get_tool("evolve_probe").unwrap().input_schema).unwrap();
    for tok in ["decompose", "ab_bench", "record_only", "proposed", "won", "refuted", "abandoned"] {
        assert!(probe_schema.contains(tok), "evolve_probe schema missing {tok}: {probe_schema}");
    }
    assert_eq!(list_resource_templates().len(), 7);
}

#[tokio::test]
async fn core_round_trip_compact_budget_and_no_workspace_overwrite() {
    let ws = temp_dir("core-ws");
    // Distinct seed vs candidate vs error files exercise the real Governor novelty gate.
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x\n").unwrap();
    let mut big_source = String::from("def solve(x):\n    return x + 1\n");
    for i in 0..300 {
        big_source.push_str(&format!("# padding comment line {i:04} for token budget test\n"));
    }
    assert!(big_source.len() > 12_000 && big_source.len() < 20_000);
    let cand_path = ws.join("main.py");
    fs::write(&cand_path, &big_source).unwrap();
    let orig_sha = code_sha256(&big_source);
    fs::write(ws.join("broken.py"), "def solve(x):\n    raise RuntimeError('boom')\n").unwrap();

    let eval_cb: EvalCallback = Arc::new(|_code: &str, hyp: &str| {
        if hyp.contains("trigger-huge-error") {
            return Err(format!("Traceback: {}", "E".repeat(3000)));
        }
        let mut metrics = BTreeMap::new();
        metrics.insert("combined_score".to_owned(), 42.5);
        metrics.insert("complexity".to_owned(), 10.0);
        let profile = serde_json::json!({
            "hotspots": [
                {"function": "solve", "location": "main.py:1", "pct_time": 80.0},
                {"function": "loop", "location": "main.py:5", "pct_time": 12.0},
                {"function": "io", "location": "main.py:9", "pct_time": 5.0},
                {"function": "cold", "location": "main.py:20", "pct_time": 1.0}
            ]
        });
        Ok((metrics, "eval stdout ok\n".to_owned(), profile))
    });
    let backend: Arc<dyn McpBackend> =
        Arc::new(EngineMcpBackend::in_memory().with_evaluator(Arc::new(TestEvaluator(eval_cb))));
    let tasks = EvalTaskCoordinator::new();

    // S14: reject secret keys on evolve_run_init
    let (_, _, init_sec_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({ "workspace_dir": ws.display().to_string(), "api_key": "sk-bad" }),
        false,
    )
    .await;
    assert!(init_sec_err, "evolve_run_init must reject api_key");

    // 1. evolve_run_init
    let (init_val, init_links, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "budget-run",
            "initial_program_path": "seed.py",
            "seed_metrics": { "combined_score": 10.0, "complexity": 10.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");
    assert_eq!(init_val["workspace_modified"], false);
    assert!(estimate_tokens(&init_val.to_string()) < 400);
    assert!(init_links.iter().any(|c| c.as_resource_link().is_some()));
    let seed_id = init_val["seed_id"].as_str().unwrap().to_owned();

    // S14: reject secret keys on evolve_evaluate
    let (_, _, eval_sec_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "budget-run",
            "candidate_paths": ["main.py"],
            "hypothesis": "secret check",
            "openai_api_key": "sk-bad"
        }),
        false,
    )
    .await;
    assert!(eval_sec_err, "evolve_evaluate must reject secret keys");

    // 2. evolve_next_task (<400 tokens, NO source dump, no overwrite)
    let (task_val, task_links, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_next_task",
        json!({ "run_id": "budget-run", "include_tpe": true }),
        false,
    )
    .await;
    assert!(!is_err, "next_task failed: {task_val}");
    assert_eq!(task_val["workspace_modified"], false);
    assert!(task_val["inspirations"].as_array().unwrap().len() <= 2);
    assert!(task_val["hotspots"].as_array().unwrap().len() <= 3);
    assert!(task_val["recent_failures"].as_array().unwrap().len() <= 5);
    assert!(estimate_tokens(&task_val.to_string()) < 400);
    assert!(!task_val.to_string().contains("padding comment line"));
    assert!(task_links.iter().any(|c| c.as_resource_link().is_some()));

    // 3. evolve_evaluate (happy path + compact delta + sha256 + resource_links)
    let (eval_val, eval_links, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "budget-run",
            "candidate_paths": ["main.py"],
            "parent_id": seed_id,
            "hypothesis": "fast path"
        }),
        false,
    )
    .await;
    assert!(!is_err, "evaluate failed: {eval_val}");
    assert_eq!(eval_val["accepted"], true);
    assert_eq!(eval_val["is_new_best"], true);
    assert_eq!(eval_val["sha256"], orig_sha);
    assert_eq!(eval_val["delta_vs_parent"], 32.5);
    assert!(estimate_tokens(&eval_val.to_string()) < 400);
    assert_eq!(eval_links.iter().filter(|c| c.as_resource_link().is_some()).count(), 4);
    let cand_id = eval_val["candidate_id"].as_str().unwrap().to_owned();

    // Verify error_excerpt <= 800 chars on huge traceback
    let (err_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "budget-run",
            "candidate_paths": ["broken.py"],
            "parent_id": seed_id,
            "hypothesis": "trigger-huge-error"
        }),
        false,
    )
    .await;
    assert!(!is_err, "error eval call failed: {err_val}");
    assert_eq!(err_val["status"], "failed");
    let exc = err_val["error_excerpt"].as_str().unwrap();
    assert!(exc.chars().count() <= MAX_ERROR_EXCERPT_CHARS);
    assert!(estimate_tokens(&err_val.to_string()) < 400);

    // Path traversal rejected
    let (_, _, trav_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "budget-run",
            "candidate_paths": ["../escape.py"],
            "hypothesis": "bad path"
        }),
        false,
    )
    .await;
    assert!(trav_err);

    // 4. evolve_tpe_suggest (real ConstantTuner bounds check)
    let (tpe_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_tpe_suggest",
        json!({
            "run_id": "budget-run",
            "algorithm": "tpe",
            "params": [{ "name": "k", "kind": "int", "low": 2, "high": 16 }]
        }),
        false,
    )
    .await;
    assert!(!is_err, "tpe_suggest failed: {tpe_val}");
    assert!(estimate_tokens(&tpe_val.to_string()) < 400);
    let k = tpe_val["params"]["k"].as_i64().unwrap();
    assert!((2..=16).contains(&k), "expected k in 2..=16, got {k}");

    // 5. evolve_status (<400 tokens)
    let (st_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_status",
        json!({ "run_id": "budget-run" }),
        false,
    )
    .await;
    assert!(!is_err);
    assert_eq!(st_val["num_programs"], 3);
    assert!(estimate_tokens(&st_val.to_string()) < 400);

    // 6. evolve_search_archive (paginated, <400 tokens)
    let (arc_val, arc_links, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_search_archive",
        json!({ "run_id": "budget-run", "limit": 2 }),
        false,
    )
    .await;
    assert!(!is_err);
    assert_eq!(arc_val["items"].as_array().unwrap().len(), 2);
    assert_eq!(arc_val["next_offset"], 2);
    assert!(estimate_tokens(&arc_val.to_string()) < 400);
    assert_eq!(arc_links.iter().filter(|c| c.as_resource_link().is_some()).count(), 2);

    // 7. evolve_handoff_brief (<= 2560 bytes)
    let (brief_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_handoff_brief",
        json!({ "run_id": "budget-run" }),
        false,
    )
    .await;
    assert!(!is_err);
    assert!(brief_val["byte_len"].as_u64().unwrap() <= MAX_HANDOFF_BRIEF_BYTES as u64);

    // 8. Resources including line-slicing query and Top-3 hotspot truncation
    let (_, sliced) = backend
        .read_resource(&format!("evolve://runs/budget-run/programs/{cand_id}/source?lines=1-2"))
        .await
        .unwrap();
    assert_eq!(sliced, "def solve(x):\n    return x + 1");
    assert!(parse_resource_uri("evolve://runs/budget-run/programs/x/diff").is_ok());
    let (_, prof) = backend
        .read_resource(&format!("evolve://runs/budget-run/programs/{cand_id}/profile"))
        .await
        .unwrap();
    assert!(prof.contains("solve"));
    assert!(!prof.contains("\"cold\""), "hotspots must be capped to Top-3: {prof}");

    // 9. Prompts enforce 4-phase flow with no premature include_tpe=true in Step 1.
    assert_eq!(prompts::list_prompts().len(), 3);
    for pname in ["evolve_loop", "evolve_postmortem", "evolve_flush_restart"] {
        let res = prompts::get_prompt(&GetPromptRequestParams::new(pname.to_owned())).unwrap();
        assert!(!res.messages.is_empty());
        let txt = serde_json::to_string(&res.messages).unwrap();
        assert!(txt.contains("Diagnose"), "{pname} missing Diagnose phase");
        assert!(txt.contains("Specialist Merge"), "{pname} missing Specialist Merge phase");
        if pname == "evolve_loop" || pname == "evolve_flush_restart" {
            assert!(
                !txt.contains("1. **Diagnose**: Call `evolve_next_task(run_id=\"<run_id>\", include_tpe=true)`"),
                "{pname} must not ask for include_tpe=true in Step 1"
            );
            assert!(
                !txt.contains("evolve_next_task(run_id=\\\"<run_id>\\\", include_tpe=true)"),
                "{pname} must not pass include_tpe=true prematurely"
            );
        }
    }

    // Confirm workspace file was NEVER overwritten or modified!
    let after = fs::read_to_string(&cand_path).unwrap();
    assert_eq!(code_sha256(&after), orig_sha);

    let _ = fs::remove_dir_all(&ws);
}

#[tokio::test]
async fn async_eval_supports_fallback_poll_and_sep2663_tasks() {
    let ws = temp_dir("async-ws");
    fs::write(ws.join("main.py"), "print(0)\n").unwrap();
    fs::write(ws.join("cand1.py"), "print(1)\n").unwrap();
    fs::write(ws.join("cand2.py"), "print(2)\n").unwrap();

    let eval_cb: EvalCallback = Arc::new(|_c: &str, _h: &str| {
        std::thread::sleep(Duration::from_millis(60));
        let mut m = BTreeMap::new();
        m.insert("combined_score".to_owned(), 7.0);
        Ok((m, "done".to_owned(), json!({"hotspots":[]})))
    });
    let backend: Arc<dyn McpBackend> =
        Arc::new(EngineMcpBackend::in_memory().with_evaluator(Arc::new(TestEvaluator(eval_cb))));
    let tasks = EvalTaskCoordinator::new();

    invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({ "workspace_dir": ws.display().to_string(), "run_name": "async-run", "initial_program_path": "main.py" }),
        false,
    )
    .await;

    // Fallback polling path (client_tasks = false)
    let (queued, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "async-run",
            "candidate_paths": ["cand1.py"],
            "hypothesis": "async fallback",
            "async_mode": true
        }),
        false,
    )
    .await;
    assert!(!is_err);
    let job_id = queued["job_id"].as_str().unwrap().to_owned();
    let deadline = Instant::now() + Duration::from_secs(5);
    let final_poll = loop {
        let (poll, _, _) = invoke(&backend, &tasks, "evolve_eval_poll", json!({ "job_id": job_id }), false).await;
        if poll["status"] == "completed" {
            break poll;
        }
        assert!(Instant::now() < deadline, "fallback job timed out: {poll}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(final_poll["result"]["score"], 7.0);

    // SEP-2663 TaskManager path (client_tasks = true)
    let resp = tools::call_tool(
        &backend,
        &tasks,
        call_params(
            "evolve_evaluate",
            json!({
                "run_id": "async-run",
                "candidate_paths": ["cand2.py"],
                "hypothesis": "sep2663",
                "async_mode": true
            }),
        ),
        true,
    )
    .await
    .unwrap();
    let task_id = match resp {
        CallToolResponse::Task(created) => created.task.task_id,
        other => panic!("expected SEP-2663 Task response, got {other:?}"),
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let detailed = tasks.get_task(&task_id).unwrap();
        if format!("{:?}", detailed.task.task.status).eq_ignore_ascii_case("completed") {
            break;
        }
        assert!(Instant::now() < deadline, "SEP-2663 task timed out");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let _ = fs::remove_dir_all(&ws);
}

#[tokio::test]
async fn compat_primitives_enforce_openevolve_mcp_parity_and_secret_policy() {
    let ws = temp_dir("compat-ws");
    let ckpt = temp_dir("compat-ckpt");
    let init_file = ws.join("initial.py");
    fs::write(&init_file, "def f(x):\n    return x + 1\n").unwrap();

    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&ckpt));
    let tasks = EvalTaskCoordinator::new();

    // S14: Reject secret keys in compat_init config
    let (_, _, secret_err) = invoke(
        &backend,
        &tasks,
        "evolve_init",
        json!({
            "initial_program_path": init_file.display().to_string(),
            "feature_dimensions": ["complexity"],
            "config": { "api_key": "sk-secret" }
        }),
        false,
    )
    .await;
    assert!(secret_err, "api_key must be rejected");

    // Create session
    let (init, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_init",
        json!({
            "initial_program_path": init_file.display().to_string(),
            "feature_dimensions": ["complexity"],
            "output_dir": ckpt.display().to_string(),
            "config": { "num_islands": 2 },
            "session_name": "compat-test",
            "seed_metrics": { "combined_score": 1.0, "complexity": 1.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err);
    let sid = init["session_id"].as_str().unwrap().to_owned();

    // evolve_list_sessions
    let (sessions, _, _) = invoke(&backend, &tasks, "evolve_list_sessions", json!({}), false).await;
    assert_eq!(sessions["sessions"].as_array().unwrap().len(), 1);

    // S11: evolve_propose returns None when include_rendered_prompt=false and bounded prompt when true
    let (prop_no_prompt, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_propose",
        json!({ "session_id": sid, "include_rendered_prompt": false }),
        false,
    )
    .await;
    assert!(!is_err);
    assert!(prop_no_prompt["rendered_prompt"].is_null());

    let (prop, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_propose",
        json!({ "session_id": sid, "include_rendered_prompt": true }),
        false,
    )
    .await;
    assert!(!is_err);
    let parent_id = prop["parent"]["id"].as_str().unwrap().to_owned();
    let rendered = prop["rendered_prompt"].as_str().expect("rendered_prompt should be populated");
    assert!(rendered.len() <= 4096);
    assert!(rendered.contains(&parent_id));
    assert!(rendered.contains("complexity"));

    // S14: Reject secret keys in evolve_commit (metrics & artifacts)
    let (_, _, commit_sec_err) = invoke(
        &backend,
        &tasks,
        "evolve_commit",
        json!({
            "session_id": sid,
            "parent_id": parent_id,
            "child_code": "def f(x):\n    return x + 2\n",
            "metrics": { "combined_score": 2.0, "complexity": 1.0 },
            "artifacts": { "auth_token": "tok-bad" }
        }),
        false,
    )
    .await;
    assert!(commit_sec_err, "evolve_commit must reject secret keys");

    // evolve_apply_diff
    let diff_text = "<<<<<<< SEARCH\n    return x + 1\n=======\n    return x + 2\n>>>>>>> REPLACE\n";
    let (diff_out, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_apply_diff",
        json!({ "session_id": sid, "parent_id": parent_id, "diff_text": diff_text }),
        false,
    )
    .await;
    assert!(!is_err);
    assert_eq!(diff_out["num_blocks_applied"], 1);
    assert!(diff_out["child_code"].as_str().unwrap().contains("x + 2"));

    // Reject boolean metric
    let (_, _, bool_err) = invoke(
        &backend,
        &tasks,
        "evolve_commit",
        json!({
            "session_id": sid,
            "parent_id": parent_id,
            "child_code": "def f(x):\n    return x + 2\n",
            "metrics": { "combined_score": true, "complexity": 1.0 }
        }),
        false,
    )
    .await;
    assert!(bool_err, "boolean metric must be rejected");

    // Reject missing feature_dimensions
    let (_, _, dim_err) = invoke(
        &backend,
        &tasks,
        "evolve_commit",
        json!({
            "session_id": sid,
            "parent_id": parent_id,
            "child_code": "def f(x):\n    return x + 2\n",
            "metrics": { "combined_score": 2.0 }
        }),
        false,
    )
    .await;
    assert!(dim_err, "missing feature_dimension must be rejected");

    // Reject oversized artifacts (>32 KB)
    let huge = "a".repeat(ARTIFACT_SIZE_CAP_BYTES + 128);
    let (_, _, art_err) = invoke(
        &backend,
        &tasks,
        "evolve_commit",
        json!({
            "session_id": sid,
            "parent_id": parent_id,
            "child_code": "def f(x):\n    return x + 2\n",
            "metrics": { "combined_score": 2.0, "complexity": 1.0 },
            "artifacts": { "dump": huge }
        }),
        false,
    )
    .await;
    assert!(art_err, "artifact > 32 KB must be rejected");

    // Valid commit with oversized code (verifies truncation + resource_link on inspect/best)
    let big_child = format!("def f(x):\n    return x + 2\n{}", "# x\n".repeat(1500));
    let (commit, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_commit",
        json!({
            "session_id": sid,
            "parent_id": parent_id,
            "child_code": big_child,
            "metrics": { "combined_score": 5.0, "complexity": 2.0 },
            "change_description": "better"
        }),
        false,
    )
    .await;
    assert!(!is_err);
    assert_eq!(commit["is_new_best"], true);
    let child_id = commit["child_id"].as_str().unwrap().to_owned();

    // evolve_best & evolve_inspect_program truncate >4 KB inline code
    let (best, best_links, _) = invoke(&backend, &tasks, "evolve_best", json!({ "session_id": sid }), false).await;
    assert_eq!(best["found"], true);
    assert_eq!(best["id"], child_id);
    assert_eq!(best["code_truncated"], true);
    assert!(best_links.iter().any(|c| c.as_resource_link().is_some()));

    let (insp, insp_links, _) = invoke(
        &backend,
        &tasks,
        "evolve_inspect_program",
        json!({ "session_id": sid, "program_id": child_id }),
        false,
    )
    .await;
    assert_eq!(insp["program"]["code_truncated"], true);
    assert!(insp_links.iter().any(|c| c.as_resource_link().is_some()));

    // evolve_migrate (moves elite across islands; second call deduplicates exact code)
    let (mig1, _, _) = invoke(&backend, &tasks, "evolve_migrate", json!({ "session_id": sid }), false).await;
    assert_eq!(mig1["migrated"], true);
    assert!(mig1["island_sizes_after"][1].as_u64().unwrap() >= 1);
    let (mig2, _, _) = invoke(&backend, &tasks, "evolve_migrate", json!({ "session_id": sid }), false).await;
    assert_eq!(mig2["island_sizes_after"], mig1["island_sizes_after"]);

    // evolve_checkpoint -> evolve_close -> evolve_resume
    let (ck, _, _) = invoke(&backend, &tasks, "evolve_checkpoint", json!({ "session_id": sid }), false).await;
    let ck_path = ck["checkpoint_path"].as_str().unwrap().to_owned();
    let (_, _, _) = invoke(
        &backend,
        &tasks,
        "evolve_close",
        json!({ "session_id": sid, "checkpoint": true }),
        false,
    )
    .await;
    let (resumed, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_resume",
        json!({ "checkpoint_path": ck_path }),
        false,
    )
    .await;
    assert!(!is_err);
    let new_sid = resumed["session_id"].as_str().unwrap().to_owned();
    assert_eq!(new_sid, sid);
    assert!(resumed["num_programs"].as_u64().unwrap() >= 2);

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&ckpt);
}

async fn raw_http_post(addr: std::net::SocketAddr, host: &str, origin: Option<&str>, body: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let origin_line = origin
        .map(|o| format!("Origin: {o}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "POST /mcp HTTP/1.1\r\n\
         Host: {host}\r\n\
         {origin_line}\
         Content-Type: application/json\r\n\
         Accept: application/json, text/event-stream\r\n\
         Connection: close\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    String::from_utf8_lossy(&buf).into_owned()
}

#[tokio::test]
async fn streamable_http_validates_origin_and_host_headers() {
    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::in_memory());

    for legacy_session_mode in [true, false] {
        let cfg = HttpConfig {
            legacy_session_mode,
            json_response: true,
            ..HttpConfig::default()
        };
        let app = router(Arc::clone(&backend), cfg);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let init_body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "test", "version": "0.1" }
            }
        })
        .to_string();

        // Cross-site Origin rejected (403)
        let evil = raw_http_post(addr, &addr.to_string(), Some("https://evil.example"), &init_body).await;
        assert!(evil.starts_with("HTTP/1.1 403"), "expected 403 for evil Origin, got: {evil}");

        // Null Origin rejected (403)
        let null_org = raw_http_post(addr, &addr.to_string(), Some("null"), &init_body).await;
        assert!(null_org.starts_with("HTTP/1.1 403"), "expected 403 for null Origin, got: {null_org}");

        // DNS-rebinding Host rejected (403)
        let rebind = raw_http_post(addr, "attacker.example:8787", None, &init_body).await;
        assert!(rebind.starts_with("HTTP/1.1 403"), "expected 403 for bad Host, got: {rebind}");

        // Allowed loopback Origin + Host succeeds (200)
        let ok = raw_http_post(
            addr,
            &format!("127.0.0.1:{}", addr.port()),
            Some(&format!("http://127.0.0.1:{}", addr.port())),
            &init_body,
        )
        .await;
        assert!(ok.starts_with("HTTP/1.1 200"), "expected 200 for localhost Origin, got: {ok}");
        assert!(ok.contains("evolve-mcp"), "initialize response should identify evolve-mcp: {ok}");

        srv.abort();
    }
}

#[test]
fn stdio_transport_emits_zero_non_jsonrpc_bytes_to_stdout() {
    let example_exe = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("examples")
        .join("stdio_server");
    assert!(
        example_exe.is_file(),
        "expected compiled example binary at {} (cargo test compiles examples)",
        example_exe.display()
    );

    let mut child = Command::new(&example_exe)
        .env("EVOLVE_LOG", "debug")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stdio_server example");

    {
        use std::io::Write;
        let stdin = child.stdin.as_mut().unwrap();
        let frames = [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": { "name": "stdio-probe", "version": "0.1" }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "evolve_list_sessions", "arguments": {} }
            }),
        ];
        for frame in frames {
            writeln!(stdin, "{frame}").unwrap();
        }
        stdin.flush().unwrap();
    }
    // Wait briefly for responses before closing stdin so EOF shuts down cleanly.
    std::thread::sleep(Duration::from_millis(150));
    drop(child.stdin.take());

    let output = child.wait_with_output().expect("wait stdio_server");
    assert!(
        output.status.success(),
        "stdio_server exited {:?}; stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout_text = String::from_utf8(output.stdout).expect("stdout must be UTF-8");
    let stderr_text = String::from_utf8_lossy(&output.stderr);
    let lines: Vec<&str> = stdout_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert!(
        lines.len() >= 3,
        "expected >=3 JSON-RPC responses on stdout, got {} (stdout={stdout_text:?}, stderr={stderr_text:?})",
        lines.len()
    );
    let mut saw_list_tools = false;
    let mut saw_call_tool = false;
    for line in &lines {
        let parsed: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("non-JSON-RPC garbage on stdout line {line:?}: {e}"));
        assert_eq!(
            parsed.get("jsonrpc").and_then(Value::as_str),
            Some("2.0"),
            "stdout line missing jsonrpc 2.0: {line}"
        );
        if parsed.get("id") == Some(&json!(2)) {
            let tools_arr = parsed["result"]["tools"].as_array().unwrap();
            assert_eq!(tools_arr.len(), 21);
            saw_list_tools = true;
        }
        if parsed.get("id") == Some(&json!(3)) {
            assert_eq!(parsed["result"]["isError"], false);
            saw_call_tool = true;
        }
    }
    assert!(saw_list_tools, "missing tools/list response");
    assert!(saw_call_tool, "missing tools/call response");
    // Ensure debug tracing actually fired on stderr (proving logs went to stderr, NOT stdout!).
    assert!(
        !stderr_text.is_empty(),
        "expected tracing output on stderr when EVOLVE_LOG=debug"
    );
}

#[test]
fn init_skills_maps_exact_client_paths_in_isolated_temp_home() {
    let home = temp_dir("skills-home");
    let proj = temp_dir("skills-proj");

    // Verify exact global mapping rules explicitly
    assert_eq!(
        resolve_skills_dir(SkillTarget::Antigravity, SkillScope::Global, &home, &proj),
        home.join(".gemini/config/skills")
    );
    assert_ne!(
        resolve_skills_dir(SkillTarget::Antigravity, SkillScope::Global, &home, &proj),
        home.join(".agents/skills"),
        "Antigravity global MUST NEVER map to ~/.agents/skills"
    );
    assert_eq!(
        resolve_skills_dir(SkillTarget::Claude, SkillScope::Global, &home, &proj),
        home.join(".claude/skills")
    );
    assert_eq!(
        resolve_skills_dir(SkillTarget::Codex, SkillScope::Global, &home, &proj),
        home.join(".agents/skills")
    );
    assert_eq!(
        resolve_skills_dir(SkillTarget::Cursor, SkillScope::Global, &home, &proj),
        home.join(".agents/skills")
    );

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let skills_root = repo_root.join("skills");
    let mut bundled_skills: Vec<String> = fs::read_dir(&skills_root)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().is_dir())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| !n.starts_with('.'))
                .collect()
        })
        .unwrap_or_default();
    bundled_skills.sort();

    // Always verify exact client destination mapping via a self-contained temp fixture
    // (works identically with the 1 bundled skill `evolve-mcp` or 0 skills in empty fixtures).
    let fixture_skills = temp_dir("skills-fixture");
    let fix_skill = fixture_skills.join("demo-skill");
    fs::create_dir_all(fix_skill.join("agents")).unwrap();
    fs::write(fix_skill.join("SKILL.md"), "---\nname: demo-skill\n---\n").unwrap();
    fs::write(fix_skill.join("agents/openai.yaml"), "display_name: Demo\n").unwrap();
    let fix_home = temp_dir("skills-fix-home");
    let fix_proj = temp_dir("skills-fix-proj");
    let fix_g = install_skills(
        &fix_home,
        &fix_proj,
        SkillTarget::All,
        SkillScope::Global,
        Some(&fixture_skills),
    )
    .unwrap();
    assert_eq!(fix_g.targets.len(), 3, "codex+cursor share ~/.agents/skills");
    assert_eq!(fix_g.snippets.len(), 4);
    for dir in [
        fix_home.join(".gemini/config/skills"),
        fix_home.join(".claude/skills"),
        fix_home.join(".agents/skills"),
    ] {
        assert!(dir.join("demo-skill/SKILL.md").is_file(), "missing in {}", dir.display());
        assert!(dir.join("demo-skill/agents/openai.yaml").is_file());
    }
    let fix_p = install_skills(
        &fix_home,
        &fix_proj,
        SkillTarget::All,
        SkillScope::Project,
        Some(&fixture_skills),
    )
    .unwrap();
    assert_eq!(fix_p.targets.len(), 2, "antigravity+codex+cursor share .agents/skills");
    for dir in [fix_proj.join(".agents/skills"), fix_proj.join(".claude/skills")] {
        assert!(dir.join("demo-skill/SKILL.md").is_file(), "missing in {}", dir.display());
    }
    let _ = fs::remove_dir_all(&fixture_skills);
    let _ = fs::remove_dir_all(&fix_home);
    let _ = fs::remove_dir_all(&fix_proj);

    // Install bundled skills globally & per-project matching actual visible count (1 bundled `evolve-mcp` skill, or 0 in empty fixtures).
    let g_report = install_skills(&home, &proj, SkillTarget::All, SkillScope::Global, None).unwrap();
    assert_eq!(g_report.targets.len(), 3, "codex+cursor share ~/.agents/skills");
    assert_eq!(g_report.snippets.len(), 4);
    for t in &g_report.targets {
        assert_eq!(t.skills_installed, bundled_skills.len());
    }
    if !bundled_skills.is_empty() {
        assert_eq!(bundled_skills.len(), ALL_SKILL_NAMES.len());
    }
    for dir in [
        home.join(".gemini/config/skills"),
        home.join(".claude/skills"),
        home.join(".agents/skills"),
    ] {
        for skill in &bundled_skills {
            let skill_md = dir.join(skill).join("SKILL.md");
            let openai_yaml = dir.join(skill).join("agents/openai.yaml");
            assert!(skill_md.is_file(), "missing {}", skill_md.display());
            assert!(openai_yaml.is_file(), "missing {}", openai_yaml.display());
            let body = fs::read_to_string(&skill_md).unwrap();
            assert!(body.starts_with("---\nname: "), "bad frontmatter in {skill}");
        }
    }

    let p_report = install_skills(&home, &proj, SkillTarget::All, SkillScope::Project, None).unwrap();
    assert_eq!(p_report.targets.len(), 2, "antigravity+codex+cursor share .agents/skills");
    for t in &p_report.targets {
        assert_eq!(t.skills_installed, bundled_skills.len());
    }
    for dir in [proj.join(".agents/skills"), proj.join(".claude/skills")] {
        for skill in &bundled_skills {
            assert!(dir.join(skill).join("SKILL.md").is_file());
        }
    }

    // Verify plugin manifests exist & parse as valid JSON
    for rel in [
        ".claude-plugin/marketplace.json",
        ".claude-plugin/plugin.json",
        ".mcp.json",
        ".codex-plugin/plugin.json",
        ".agents/plugins/marketplace.json",
    ] {
        let content = fs::read_to_string(repo_root.join(rel)).unwrap();
        let _: Value = serde_json::from_str(&content)
            .unwrap_or_else(|e| panic!("invalid JSON in {rel}: {e}"));
    }

    // Ablation Condition C: empty skills/ dir containing only .gitkeep succeeds cleanly with snippets.
    let empty_skills = temp_dir("skills-empty");
    fs::write(empty_skills.join(".gitkeep"), "").unwrap();
    let abl_home = temp_dir("skills-abl-home");
    let abl_proj = temp_dir("skills-abl-proj");
    let abl_report = install_skills(
        &abl_home,
        &abl_proj,
        SkillTarget::All,
        SkillScope::Global,
        Some(&empty_skills),
    )
    .unwrap();
    assert_eq!(abl_report.snippets.len(), 4);
    for t in &abl_report.targets {
        assert_eq!(t.files_written, 0);
        assert_eq!(t.skills_installed, 0);
        assert!(!t.destination.join(".gitkeep").exists());
    }

    let _ = fs::remove_dir_all(&empty_skills);
    let _ = fs::remove_dir_all(&abl_home);
    let _ = fs::remove_dir_all(&abl_proj);
    let _ = fs::remove_dir_all(&home);
    let _ = fs::remove_dir_all(&proj);
}

#[tokio::test]
async fn engine_backend_integrates_with_real_governor_handle() {
    let ws = temp_dir("eng-ws");
    let state = temp_dir("eng-state");
    fs::write(ws.join("main.py"), "def solve(x):\n    return x * 2\n").unwrap();

    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "eng-smoke",
            "preset": "hybrid",
            "initial_program_path": "main.py",
            "num_islands": 2
        }),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");
    assert_eq!(init_val["run_id"], "eng-smoke");

    let (task_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_next_task",
        json!({ "run_id": "eng-smoke" }),
        false,
    )
    .await;
    assert!(!is_err, "next_task failed: {task_val}");
    assert_eq!(task_val["workspace_modified"], false);
    assert!(estimate_tokens(&task_val.to_string()) < 400);

    let (st_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_status",
        json!({ "run_id": "eng-smoke" }),
        false,
    )
    .await;
    assert!(!is_err);
    assert_eq!(st_val["run_id"], "eng-smoke");

    let (brief_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_handoff_brief",
        json!({ "run_id": "eng-smoke" }),
        false,
    )
    .await;
    assert!(!is_err);
    assert!(brief_val["byte_len"].as_u64().unwrap() <= MAX_HANDOFF_BRIEF_BYTES as u64);

    // Ensure Command & Stdio imports used by real subprocess probe test
    let _ = (Command::new("true"), Stdio::null());

    // Round 2 parity checks on EngineMcpBackend:
    // seed_metrics, config overrides, metric-ranked compat_best, changes_description,
    // actual island generation, stored num_programs, and persisted feature_dimensions on resume.
    let eng_ckpt = temp_dir("eng-compat");
    let eng_init = ws.join("seed.rs");
    fs::write(&eng_init, "fn f(x: i64) -> i64 { x }\n").unwrap();
    let (ci, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_init",
        json!({
            "initial_program_path": eng_init.display().to_string(),
            "feature_dimensions": ["speed", "size"],
            "output_dir": eng_ckpt.display().to_string(),
            "config": { "num_islands": 3 },
            "session_name": "eng-compat-run",
            "language": "rust",
            "seed_metrics": { "combined_score": 1.0, "speed": 10.0, "size": 5.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err, "engine compat_init failed: {ci}");
    assert_eq!(ci["num_islands"], 3);
    assert_eq!(ci["feature_dimensions"], json!(["speed", "size"]));

    let (prop, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_propose",
        json!({ "session_id": "eng-compat-run" }),
        false,
    )
    .await;
    assert!(!is_err, "engine compat_propose failed: {prop}");
    let seed_pid = prop["parent"]["id"].as_str().unwrap().to_owned();
    assert_eq!(prop["parent"]["metrics"]["speed"], 10.0);
    assert_eq!(prop["parent"]["changes_description"], "initial program");

    let (cm, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_commit",
        json!({
            "session_id": "eng-compat-run",
            "parent_id": seed_pid,
            "child_code": "fn f(x: i64) -> i64 { x + 1 }\n",
            "metrics": { "combined_score": 2.0, "speed": 3.0, "size": 99.0 },
            "change_description": "bigger but slower"
        }),
        false,
    )
    .await;
    assert!(!is_err, "engine compat_commit failed: {cm}");
    let child_pid = cm["child_id"].as_str().unwrap().to_owned();
    assert_eq!(cm["num_programs"], 2);

    // compat_best honors explicit metric override ("size" -> child 99.0, "speed" -> seed 10.0)
    let (best_size, _, _) = invoke(
        &backend,
        &tasks,
        "evolve_best",
        json!({ "session_id": "eng-compat-run", "metric": "size" }),
        false,
    )
    .await;
    assert_eq!(best_size["id"], child_pid);
    let (best_speed, _, _) = invoke(
        &backend,
        &tasks,
        "evolve_best",
        json!({ "session_id": "eng-compat-run", "metric": "speed" }),
        false,
    )
    .await;
    assert_eq!(best_speed["id"], seed_pid);

    // compat_inspect_program preserves changes_description
    let (insp, _, _) = invoke(
        &backend,
        &tasks,
        "evolve_inspect_program",
        json!({ "session_id": "eng-compat-run", "program_id": child_pid }),
        false,
    )
    .await;
    assert_eq!(insp["program"]["changes_description"], "bigger but slower");

    // compat_checkpoint -> compat_close -> compat_resume reloads persisted feature_dimensions
    let (ck, _, _) = invoke(
        &backend,
        &tasks,
        "evolve_checkpoint",
        json!({ "session_id": "eng-compat-run" }),
        false,
    )
    .await;
    let ck_dir = ck["checkpoint_path"].as_str().unwrap().to_owned();
    invoke(
        &backend,
        &tasks,
        "evolve_close",
        json!({ "session_id": "eng-compat-run", "checkpoint": true }),
        false,
    )
    .await;
    let (resumed, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_resume",
        json!({ "checkpoint_path": ck_dir }),
        false,
    )
    .await;
    assert!(!is_err, "engine compat_resume failed: {resumed}");
    assert_eq!(resumed["feature_dimensions"], json!(["speed", "size"]));
    assert_eq!(resumed["num_islands"], 3);
    assert_eq!(resumed["num_programs"], 2);

    // Verify embedded skill tightening synced from SKILL.md when present (absent in pruned B/C branches).
    let mcts_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../skills/algo-mcts-ahd/SKILL.md");
    if mcts_path.exists() {
        let mcts_skill = fs::read_to_string(&mcts_path).unwrap();
        assert!(mcts_skill.contains("|children(v)| < floor(max(1, v.visits ^ α))"));
    } else {
        let empty_home = temp_dir("eng-skills-home");
        let empty_proj = temp_dir("eng-skills-proj");
        let rep = install_skills(&empty_home, &empty_proj, SkillTarget::All, SkillScope::Global, None).unwrap();
        assert_eq!(rep.snippets.len(), 4);
        let _ = fs::remove_dir_all(&empty_home);
        let _ = fs::remove_dir_all(&empty_proj);
    }

    let _ = fs::remove_dir_all(&eng_ckpt);
    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}

#[tokio::test]
async fn seed_autoeval_with_custom_feature_dimensions() {
    let ws = temp_dir("seed-autoeval-ws");
    let state = temp_dir("seed-autoeval-state");
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x * 3\n").unwrap();
    fs::write(
        ws.join("evaluator.py"),
        r#"def evaluate(program_path):
    src = open(program_path, "r", encoding="utf-8").read()
    ns = {}
    exec(compile(src, program_path, "exec"), ns)
    val = ns["solve"](4)
    return {
        "combined_score": float(val),
        "synth_host_ms": 1.25,
        "phase_breakdown_ms": {"compile": 0.4, "solve": 0.85},
        "compile_load_ms": 0.4,
        "artifacts": {"note": "seed-ok"},
    }
"#,
    )
    .unwrap();

    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    // Exact session 3a7e138f L1577 repro: custom feature_dimensions with omitted seed_metrics.
    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "seed-custom-dims",
            "initial_program_path": "seed.py",
            "evaluator_path": "evaluator.py",
            "feature_dimensions": ["code_kb", "synth_host_ms"],
            "sandbox_mode": "trusted_host",
            "num_islands": 2
        }),
        false,
    )
    .await;
    assert!(!is_err, "seed auto-eval failed: {init_val}");
    assert_eq!(init_val["sandbox_mode"], "trusted_host");
    assert_eq!(init_val["seed_evaluated"], true);
    let seed_id = init_val["seed_id"].as_str().unwrap().to_owned();

    let (st_val, _, is_err) = invoke(&backend, &tasks, "evolve_status", json!({ "run_id": "seed-custom-dims" }), false).await;
    assert!(!is_err);
    assert_eq!(st_val["best_score"], 12.0);
    assert_eq!(st_val["best"]["metrics"]["synth_host_ms"], 1.25);

    // Omitting both evaluator_path and seed_metrics with custom dim avoids fake Passed MAP-Elites crash.
    let (pend_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "seed-pending-custom",
            "initial_program_path": "seed.py",
            "feature_dimensions": ["code_kb", "synth_host_ms"]
        }),
        false,
    )
    .await;
    assert!(!is_err, "pending custom-dim seed init must not crash: {pend_val}");
    assert_eq!(pend_val["seed_evaluated"], false);

    // Verify artifacts resource on auto-evaluated seed.
    let (mime, art_json) = backend
        .read_resource(&format!("evolve://runs/seed-custom-dims/programs/{seed_id}/artifacts"))
        .await
        .unwrap();
    assert_eq!(mime, "application/json");
    let art_val: Value = serde_json::from_str(&art_json).unwrap();
    assert_eq!(art_val["artifacts"]["note"], "seed-ok");
    assert_eq!(art_val["phase_breakdown_ms"]["solve"], 0.85);

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}

#[tokio::test]
async fn multifile_30kb_staging_without_concatenation_and_per_file_diff() {
    let ws = temp_dir("multifile-30kb-ws");
    let state = temp_dir("multifile-30kb-state");

    let seed_main = "from helper_mod import SCALE\n\ndef solve(x):\n    return x * SCALE\n";
    let seed_helper = "SCALE = 2\n";
    fs::write(ws.join("main.py"), seed_main).unwrap();
    fs::write(ws.join("helper_mod.py"), seed_helper).unwrap();

    // 18 KB main.py + 12 KB helper_mod.py = ~30 KB (> old 20 KB cap, << 262144 MCP default).
    let mut big_main = String::from("import os, sys\nfrom helper_mod import SCALE\n\ndef solve(x):\n    return x * (SCALE + 3)\n");
    while big_main.len() < 18 * 1024 {
        big_main.push_str("# main module padding line for 30kb multi-file staging test\n");
    }
    let mut big_helper = String::from("SCALE = 5\n");
    while big_helper.len() < 12 * 1024 {
        big_helper.push_str("# helper module padding line for side-by-side import test\n");
    }
    fs::write(ws.join("cand_main.py"), &big_main).unwrap();
    fs::write(ws.join("helper_big.py"), &big_helper).unwrap();

    // Subdirectory module layout: staged side-by-side without concatenation.
    fs::create_dir_all(ws.join("pkg_seed")).unwrap();
    fs::create_dir_all(ws.join("pkg_cand")).unwrap();
    fs::write(ws.join("pkg_seed/main.py"), seed_main).unwrap();
    fs::write(ws.join("pkg_seed/helper_mod.py"), seed_helper).unwrap();
    fs::write(ws.join("pkg_cand/main.py"), &big_main).unwrap();
    fs::write(ws.join("pkg_cand/helper_mod.py"), &big_helper).unwrap();

    fs::write(
        ws.join("evaluator.py"),
        r#"import importlib.util, json, os, sys
def evaluate(program_path):
    cdir = os.environ["EVOLVE_CANDIDATE_DIR"]
    files = json.loads(os.environ["EVOLVE_CANDIDATE_FILES"])
    src = open(program_path, "r", encoding="utf-8").read()
    assert "=== helper_mod.py ===" not in src, "files must NOT be concatenated"
    assert len(files) == 2, f"expected 2 staged files, got {files}"
    entry_dir = os.path.dirname(os.path.abspath(program_path))
    sys.path.insert(0, entry_dir)
    try:
        sys.modules.pop("helper_mod", None)
        spec = importlib.util.spec_from_file_location("cand_mod", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        score = float(mod.solve(4))
    finally:
        sys.path.pop(0)
    return {
        "combined_score": score,
        "per_task_scores": {"t1": score, "t2": score * 0.5},
        "phase_breakdown_ms": {"compile_load_ms": 1.2, "solve_ms": 0.6},
        "artifacts": {"staged_files": files},
    }
"#,
    )
    .unwrap();

    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "mf-30kb",
            "candidate_paths": ["pkg_seed/main.py", "pkg_seed/helper_mod.py"],
            "evaluator_path": "evaluator.py",
            "sandbox_mode": "trusted_host",
            "feature_dimensions": ["code_kb", "file_count"]
        }),
        false,
    )
    .await;
    assert!(!is_err, "multifile init failed: {init_val}");
    assert_eq!(init_val["seed_evaluated"], true);
    let seed_id = init_val["seed_id"].as_str().unwrap().to_owned();

    let (eval_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "mf-30kb",
            "candidate_paths": ["pkg_cand/main.py", "pkg_cand/helper_mod.py"],
            "parent_id": seed_id,
            "hypothesis": "30kb side-by-side multifile module",
            "tier": "full"
        }),
        false,
    )
    .await;
    assert!(!is_err, "multifile eval failed: {eval_val}");
    assert_eq!(eval_val["status"], "passed", "eval_val={eval_val}");
    assert_eq!(eval_val["accepted"], true);
    assert_eq!(eval_val["score"], 32.0);
    assert_eq!(eval_val["file_count"], 2);
    assert!(eval_val["code_kb"].as_f64().unwrap() >= 29.0);
    assert_eq!(eval_val["compile_tax_warning"], true, "main_kb grew > 2 KB vs seed");
    assert_eq!(eval_val["top_bottlenecks"][0]["name"], "compile_load_ms");
    let cand_id = eval_val["candidate_id"].as_str().unwrap().to_owned();

    // Per-file unified diff resource covers both candidate files.
    let (diff_mime, diff_text) = backend
        .read_resource(&format!("evolve://runs/mf-30kb/programs/{cand_id}/diff"))
        .await
        .unwrap();
    assert_eq!(diff_mime, "text/x-diff");
    assert!(diff_text.contains("a/pkg_cand/main.py"), "missing main diff: {diff_text}");
    assert!(diff_text.contains("a/pkg_cand/helper_mod.py"), "missing helper diff: {diff_text}");

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}

#[tokio::test]
async fn record_insight_probe_modes_and_handoff_dead_ends() {
    let ws = temp_dir("probe-ws");
    let state = temp_dir("probe-state");
    fs::write(ws.join("seed.py"), "import math\nprint(sum(math.sqrt(i) for i in range(1000)))\n").unwrap();
    fs::write(ws.join("fast.py"), "print(sum(range(5000)))\n").unwrap();
    fs::write(ws.join("slow.py"), "import math\nprint(sum(math.sqrt(i * 1.1) for i in range(400000)))\n").unwrap();

    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "probe-run",
            "initial_program_path": "seed.py",
            "sandbox_mode": "trusted_host",
            "python_bin": "python3"
        }),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");

    // Zero-secret guard on both new write tools.
    let (_, _, ins_sec) = invoke(
        &backend,
        &tasks,
        "evolve_record_insight",
        json!({ "run_id": "probe-run", "summary": "bad", "api_key": "sk-no" }),
        false,
    )
    .await;
    assert!(ins_sec);
    let (_, _, probe_sec) = invoke(
        &backend,
        &tasks,
        "evolve_probe",
        json!({ "run_id": "probe-run", "mode": "record_only", "paradigm": "x", "password": "pw" }),
        false,
    )
    .await;
    assert!(probe_sec);

    // 1. evolve_record_insight records insight + refuted paradigm.
    let (ins_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_record_insight",
        json!({
            "run_id": "probe-run",
            "summary": "Keep inner loop allocation-free",
            "avoid_patterns": ["per-row regex compile"],
            "promising_patterns": ["precomputed lookup table"],
            "short_term_notes": ["test table packing"],
            "long_term_notes": ["compile tax dominates small inputs"],
            "paradigm": "ctypes_codegen",
            "search_mode": "architectural_pivot",
            "status": "refuted",
            "hypothesis": "Emit C code via ctypes at runtime",
            "failure_reason": "gcc startup cost blew latency budget"
        }),
        false,
    )
    .await;
    assert!(!is_err, "record_insight failed: {ins_val}");
    assert_eq!(ins_val["insight_recorded"], true);
    assert_eq!(ins_val["paradigm_status"], "refuted");
    assert_eq!(ins_val["dead_end_count"], 1);
    assert!(ins_val["paradigm_attempt_id"].is_string());

    // 2. evolve_probe(mode="record_only") persists directly into paradigm_ledger.
    let (rec_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_probe",
        json!({
            "run_id": "probe-run",
            "mode": "record_only",
            "paradigm": "cython_bridge",
            "status": "abandoned",
            "hypothesis": "Compile hot path via Cython",
            "evidence_summary": "build took 4.2s",
            "failure_reason": "too slow to compile",
            "baseline_score": 1.0,
            "achieved_score": 0.8
        }),
        false,
    )
    .await;
    assert!(!is_err, "record_only failed: {rec_val}");
    assert_eq!(rec_val["archive_modified"], false);
    assert!(rec_val["paradigm_attempt_id"].is_string());

    // 3. evolve_probe(mode="decompose", persist_breakdown=true)
    let (dec_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_probe",
        json!({
            "run_id": "probe-run",
            "mode": "decompose",
            "target_path": "slow.py",
            "repeats": 2,
            "persist_breakdown": true
        }),
        false,
    )
    .await;
    assert!(!is_err, "decompose failed: {dec_val}");
    assert_eq!(dec_val["archive_modified"], false);
    assert_eq!(dec_val["breakdown_persisted"], true);
    assert!(dec_val["decompose"]["full_solve_ms"].as_f64().unwrap() >= 0.0);

    // 4. evolve_probe(mode="ab_bench")
    let (ab_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_probe",
        json!({
            "run_id": "probe-run",
            "mode": "ab_bench",
            "target_path": "fast.py",
            "compare_path": "slow.py",
            "warmup": 1,
            "repeats": 4,
            "null_repeats": 2
        }),
        false,
    )
    .await;
    assert!(!is_err, "ab_bench failed: {ab_val}");
    assert_eq!(ab_val["archive_modified"], false);
    assert_eq!(ab_val["ab_bench"]["repeats"], 4);
    assert_eq!(ab_val["ab_bench"]["target_samples_ms"].as_array().unwrap().len(), 4);
    assert!(ab_val["ab_bench"]["speedup"].as_f64().unwrap() > 1.0, "ab_val={ab_val}");

    // Confirm archive stayed at 1 program (seed only — zero pollution).
    let (st_val, _, _) = invoke(&backend, &tasks, "evolve_status", json!({ "run_id": "probe-run" }), false).await;
    assert_eq!(st_val["num_programs"], 1);

    // Dead-ends + bottleneck_attribution surfaced in evolve_next_task & evolve_handoff_brief.
    let (task_val, _, is_err) = invoke(&backend, &tasks, "evolve_next_task", json!({ "run_id": "probe-run" }), false).await;
    assert!(!is_err, "next_task failed: {task_val}");
    assert!(task_val["dead_ends"].as_array().unwrap().len() >= 2);
    assert!(!task_val["bottleneck_attribution"].as_array().unwrap().is_empty());
    assert!(task_val["insight_excerpt"].as_str().unwrap().contains("allocation-free"));

    let (brief_val, _, is_err) = invoke(&backend, &tasks, "evolve_handoff_brief", json!({ "run_id": "probe-run" }), false).await;
    assert!(!is_err);
    let brief = brief_val["brief"].as_str().unwrap();
    assert!(brief.contains("ctypes_codegen"), "brief missing dead-end: {brief}");
    assert!(brief.contains("Amdahl Bottlenecks"), "brief missing bottlenecks: {brief}");

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}

#[tokio::test]
async fn tier_island_pivot_failures_tpe_loop_and_enriched_resources() {
    let ws = temp_dir("v2-wiring-ws");
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x * 2 + 1\n").unwrap();
    fs::write(ws.join("literal_tweak.py"), "def solve(x):\n    return x * 2 + 2\n").unwrap();
    fs::write(ws.join("struct_good.py"), "def solve(x):\n    acc = 0\n    for _ in range(3):\n        acc += x\n    return acc + 10\n").unwrap();
    fs::write(ws.join("struct_regress.py"), "def solve(x):\n    if x < 0:\n        return 0\n    return x - 5\n").unwrap();

    type TierEvalFn = Arc<dyn Fn(&Proposal, EvalTier) -> evolve_core::error::Result<EvalReport> + Send + Sync>;

    let seen_tiers = Arc::new(std::sync::Mutex::new(Vec::<EvalTier>::new()));
    let tiers_cb = Arc::clone(&seen_tiers);
    let eval_cb: TierEvalFn = Arc::new(move |prop, tier| {
        tiers_cb.lock().unwrap().push(tier);
        let code = &prop.proposed_code;
        let (score, status, err) = if code.contains("x - 5") {
            (Some(1.0), EvalStatus::Passed, None)
        } else {
            (Some(25.0), EvalStatus::Passed, None)
        };
        Ok(EvalReport {
            candidate_id: prop.id,
            status,
            tier,
            primary_score: score,
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([("combined_score".to_owned(), score.unwrap())]),
                per_task_scores: BTreeMap::from([("case_a".to_owned(), score.unwrap())]),
                phase_breakdown_ms: BTreeMap::from([("solve_ms".to_owned(), 4.0), ("compile_load_ms".to_owned(), 1.0)]),
                compile_tax_ms: Some(1.0),
                ..Default::default()
            },
            evidence: EvalEvidence {
                stdout: "hello-stdout\n".to_owned(),
                stderr: "hello-stderr\n".to_owned(),
                artifacts: BTreeMap::from([("detail".to_owned(), "art-value".to_owned())]),
                raw_json: Some(json!({ "custom_flag": true })),
                ..Default::default()
            },
            integrity: Default::default(),
            duration_ms: 2,
            evaluated_at: Utc::now(),
            error_message: err,
        })
    });

    struct TierEval(TierEvalFn);
    #[async_trait]
    impl EvalPipeline for TierEval {
        async fn evaluate(&self, proposal: &Proposal, _sandbox: &SandboxHandle, tier: EvalTier) -> evolve_core::error::Result<EvalReport> {
            (self.0)(proposal, tier)
        }
    }

    let state = temp_dir("v2-wiring-state");
    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state).with_evaluator(Arc::new(TierEval(eval_cb))));
    let tasks = EvalTaskCoordinator::new();

    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "wiring-run",
            "initial_program_path": "seed.py",
            "num_islands": 3,
            "seed_metrics": { "combined_score": 10.0, "complexity": 10.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");
    let seed_id = init_val["seed_id"].as_str().unwrap().to_owned();

    // NextTaskParams.island_id respected (and out-of-range rejected).
    let (task_i2, _, is_err) = invoke(&backend, &tasks, "evolve_next_task", json!({ "run_id": "wiring-run", "island_id": 2 }), false).await;
    assert!(!is_err, "island_id=2 failed: {task_i2}");
    assert_eq!(task_i2["island_id"], 2);
    let (_, _, bad_isl) = invoke(&backend, &tasks, "evolve_next_task", json!({ "run_id": "wiring-run", "island_id": 99 }), false).await;
    assert!(bad_isl, "out-of-range island_id must error");

    // architectural_pivot rejects literal-only tweak and records dead-end.
    let (piv_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "wiring-run",
            "candidate_paths": ["literal_tweak.py"],
            "parent_id": seed_id,
            "hypothesis": "tiny constant bump",
            "search_mode": "architectural_pivot",
            "paradigm": "constant_bump",
            "tier": "fast"
        }),
        false,
    )
    .await;
    assert!(!is_err, "literal pivot call errored: {piv_val}");
    assert_eq!(piv_val["accepted"], false);
    assert!(piv_val["error_excerpt"].as_str().unwrap().contains("literal-only"));

    // Omitting parent_id in architectural_pivot must resolve default parent and still block literal-only tweaks.
    let (piv_no_parent, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "wiring-run",
            "candidate_paths": ["literal_tweak.py"],
            "hypothesis": "tiny constant bump without parent_id",
            "search_mode": "architectural_pivot",
            "paradigm": "constant_bump_no_parent",
            "tier": "fast"
        }),
        false,
    )
    .await;
    assert!(!is_err, "literal pivot without parent_id errored: {piv_no_parent}");
    assert_eq!(piv_no_parent["accepted"], false);
    assert_eq!(piv_no_parent["added_lines"], piv_val["added_lines"], "expected diff against default parent: {piv_no_parent}");
    assert_eq!(piv_no_parent["removed_lines"], piv_val["removed_lines"], "expected diff against default parent: {piv_no_parent}");
    assert!(piv_no_parent["error_excerpt"].as_str().unwrap().contains("literal-only"));

    // TPE suggest -> evaluate with tpe_trial_id + tier="full" closes loop.
    let (tpe_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_tpe_suggest",
        json!({
            "run_id": "wiring-run",
            "algorithm": "tpe",
            "params": [{ "name": "k", "kind": "int", "low": 1, "high": 5 }]
        }),
        false,
    )
    .await;
    assert!(!is_err);
    let trial_id = tpe_val["trial_id"].as_u64().unwrap();

    let (good_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "wiring-run",
            "candidate_paths": ["struct_good.py"],
            "parent_id": seed_id,
            "hypothesis": "loop accumulator rewrite",
            "search_mode": "architectural_pivot",
            "paradigm": "loop_accumulator",
            "tier": "full",
            "tpe_trial_id": trial_id
        }),
        false,
    )
    .await;
    assert!(!is_err, "good eval failed: {good_val}");
    assert_eq!(good_val["accepted"], true);
    let good_id = good_val["candidate_id"].as_str().unwrap().to_owned();
    assert!(seen_tiers.lock().unwrap().contains(&EvalTier::Full), "EvaluateParams.tier=full must reach evaluator");

    // Non-accepted regression (status=passed, accepted=false) surfaced in recent_failures.
    let (reg_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "wiring-run",
            "candidate_paths": ["struct_regress.py"],
            "parent_id": good_id,
            "hypothesis": "branchy regression test",
            "paradigm": "branch_prune",
            "tier": "fast"
        }),
        false,
    )
    .await;
    assert!(!is_err, "reg eval failed: {reg_val}");
    assert_eq!(reg_val["accepted"], false);
    assert!(seen_tiers.lock().unwrap().contains(&EvalTier::Fast));

    let (next_val, _, is_err) = invoke(&backend, &tasks, "evolve_next_task", json!({ "run_id": "wiring-run" }), false).await;
    assert!(!is_err);
    let fails = next_val["recent_failures"].as_array().unwrap();
    assert!(!fails.is_empty());
    assert_eq!(fails[0]["status"], "rejected");
    assert_eq!(fails[0]["hypothesis"], "branchy regression test");
    assert_eq!(fails[0]["paradigm"], "branch_prune");
    assert!(fails[0]["score_delta"].as_f64().unwrap() < 0.0);
    assert!(fails.iter().any(|f| f["paradigm"] == "constant_bump"));
    assert!(next_val["dead_ends"].as_array().unwrap().iter().any(|d| d["paradigm"] == "constant_bump"));

    // Verify evolve://docs/evaluator-contract, /artifacts, and enriched /log.
    let (doc_mime, doc_md) = backend.read_resource("evolve://docs/evaluator-contract").await.unwrap();
    assert_eq!(doc_mime, "text/markdown");
    for needle in ["EVOLVE_CANDIDATE_DIR", "trusted_host", "docker", "262144", "phase_breakdown_ms"] {
        assert!(doc_md.contains(needle), "docs missing {needle}");
    }
    let (art_mime, art_body) = backend
        .read_resource(&format!("evolve://runs/wiring-run/programs/{good_id}/artifacts"))
        .await
        .unwrap();
    assert_eq!(art_mime, "application/json");
    let art_json: Value = serde_json::from_str(&art_body).unwrap();
    assert_eq!(art_json["artifacts"]["detail"], "art-value");
    assert_eq!(art_json["per_task_scores"]["case_a"], 25.0);
    assert_eq!(art_json["raw_json"]["custom_flag"], true);

    let (_, log_text) = backend
        .read_resource(&format!("evolve://runs/wiring-run/programs/{good_id}/log"))
        .await
        .unwrap();
    for section in ["=== STDOUT ===", "=== STDERR ===", "=== ERROR ===", "=== SCALAR_SCORES ===", "=== PHASE_BREAKDOWN_MS ===", "=== ARTIFACTS ===", "=== RAW_JSON ==="] {
        assert!(log_text.contains(section), "enriched /log missing {section}: {log_text}");
    }

    // Confirm TPE trial_id closed loop persisted score=25.0 and state=Passed.
    let reopened = evolve_core::governor::EngineHandle::open_run(&state, evolve_core::model::RunId::from_slug("wiring-run"))
        .await
        .unwrap();
    let trials = reopened.list_tpe_trials().await.unwrap();
    let closed = trials.iter().find(|t| t.trial_id == trial_id).expect("persisted TPE trial");
    assert_eq!(closed.score, Some(25.0));
    assert_eq!(closed.state, EvalStatus::Passed);

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}

#[tokio::test]
async fn cooperative_cancel_sets_flag_and_waits_for_reap() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let saw_cancel = Arc::new(AtomicBool::new(false));
    let reaped = Arc::new(AtomicBool::new(false));
    let (sc, rp) = (Arc::clone(&saw_cancel), Arc::clone(&reaped));

    let tasks = EvalTaskCoordinator::new();
    let job_id = tasks.spawn_fallback_job_cancellable("slow-job".to_owned(), move |flag| async move {
        for _ in 0..100 {
            if flag.load(Ordering::SeqCst) {
                sc.store(true, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(80)).await;
                rp.store(true, Ordering::SeqCst);
                return Err("cancelled".to_owned());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        Err("timed out waiting for cancel".to_owned())
    });

    tokio::time::sleep(Duration::from_millis(30)).await;
    let poll = tasks.poll_or_cancel_async(&job_id, true).await.unwrap();
    assert_eq!(poll.status, "cancelled");
    assert!(saw_cancel.load(Ordering::SeqCst), "worker must observe cooperative cancel_flag");
    assert!(reaped.load(Ordering::SeqCst), "poll_or_cancel_async must wait for worker reap before returning");
}
