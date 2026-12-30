//! Core Workspace-First MCP tool catalog, round-trip budget, async cancellation,
//! multi-file staging, tier/pivot/TPE wiring, and resource integration tests.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use chrono::Utc;
use common::{call_params, invoke, temp_dir};
use evolve_core::code::code_sha256;
use evolve_core::model::{
    EvalEvidence, EvalReport, EvalStatus, EvalTier, MeasurementTensor, Proposal, SandboxHandle,
};
use evolve_core::traits::EvalPipeline;
use evolve_mcp::backend::{McpBackend, engine::EngineMcpBackend};
use evolve_mcp::prompts;
use evolve_mcp::resources::{list_resource_templates, parse_resource_uri};
use evolve_mcp::tasks::EvalTaskCoordinator;
use evolve_mcp::tools;
use evolve_mcp::types::{
    MAX_ERROR_EXCERPT_CHARS, MAX_HANDOFF_BRIEF_BYTES, estimate_tokens, sanitize_relative_path,
};
use rmcp::model::{CallToolResponse, GetPromptRequestParams};
use serde_json::{Value, json};

type EvalCallback = Arc<
    dyn Fn(&str, &str) -> Result<(BTreeMap<String, f64>, String, serde_json::Value), String>
        + Send
        + Sync,
>;

struct TestEvaluator(EvalCallback);

#[async_trait]
impl EvalPipeline for TestEvaluator {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        _sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> evolve_core::error::Result<EvalReport> {
        let hyp = proposal.rationale.as_deref().unwrap_or("");
        match (self.0)(&proposal.proposed_code, hyp) {
            Ok((metrics, stdout, raw_json)) => {
                let score = metrics.get("combined_score").copied();
                Ok(EvalReport {
                    candidate_id: proposal.id,
                    status: EvalStatus::Passed,
                    tier,
                    primary_score: score,
                    measurements: MeasurementTensor {
                        scalar_scores: metrics,
                        ..Default::default()
                    },
                    evidence: EvalEvidence {
                        stdout,
                        raw_json: Some(raw_json),
                        ..Default::default()
                    },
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
                evidence: EvalEvidence {
                    stderr: err.clone(),
                    ..Default::default()
                },
                integrity: Default::default(),
                duration_ms: 1,
                evaluated_at: Utc::now(),
                error_message: Some(err),
            }),
        }
    }
}

#[test]
fn tool_catalog_has_all_37_tools_schemas_and_annotations() {
    let catalog = tools::list_tools();
    assert_eq!(
        catalog.len(),
        37,
        "expected 26 core (incl. capabilities/external-evidence/synthesis/export/recovery/review/usage) + 11 compat tools"
    );
    let expected = [
        // 26 Core (including external_evidence_v1, Dream-RSI, physical branch, synthesis, export & recovery/usage tools)
        "evolve_capabilities",
        "evolve_freeze_proposal",
        "evolve_commit_external_result",
        "evolve_get_receipt",
        "evolve_events_since",
        "evolve_run_init",
        "evolve_next_task",
        "evolve_evaluate",
        "evolve_eval_poll",
        "evolve_record_insight",
        "evolve_probe",
        "evolve_tpe_suggest",
        "evolve_checkout_branch",
        "evolve_dream_replay",
        "evolve_promote_policy",
        "evolve_portfolio_dispatch",
        "evolve_adversarial_cegis",
        "evolve_extract_primitives",
        "evolve_eqsat_optimize",
        "evolve_export_champion",
        "evolve_status",
        "evolve_search_archive",
        "evolve_handoff_brief",
        "evolve_recovery_state",
        "evolve_review_measurement",
        "evolve_record_usage",
        // 11 stateful session & checkpoint primitives (plus shared evolve_status)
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
    let init_schema =
        serde_json::to_string(&*tools::get_tool("evolve_run_init").unwrap().input_schema).unwrap();
    for tok in [
        "hybrid",
        "evolution_kernel",
        "trusted_host",
        "docker",
        "local",
    ] {
        assert!(
            init_schema.contains(tok),
            "evolve_run_init schema missing {tok}: {init_schema}"
        );
    }
    let eval_schema =
        serde_json::to_string(&*tools::get_tool("evolve_evaluate").unwrap().input_schema).unwrap();
    for tok in [
        "fast",
        "medium",
        "full",
        "architectural_pivot",
        "merge_specialists",
        "local_tune",
    ] {
        assert!(
            eval_schema.contains(tok),
            "evolve_evaluate schema missing {tok}: {eval_schema}"
        );
    }
    let probe_schema =
        serde_json::to_string(&*tools::get_tool("evolve_probe").unwrap().input_schema).unwrap();
    for tok in [
        "decompose",
        "ab_bench",
        "record_only",
        "proposed",
        "won",
        "refuted",
        "abandoned",
    ] {
        assert!(
            probe_schema.contains(tok),
            "evolve_probe schema missing {tok}: {probe_schema}"
        );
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
        big_source.push_str(&format!(
            "# padding comment line {i:04} for token budget test\n"
        ));
    }
    assert!(big_source.len() > 12_000 && big_source.len() < 20_000);
    let cand_path = ws.join("main.py");
    fs::write(&cand_path, &big_source).unwrap();
    let orig_sha = code_sha256(&big_source);
    fs::write(
        ws.join("broken.py"),
        "def solve(x):\n    raise RuntimeError('boom')\n",
    )
    .unwrap();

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
    assert_eq!(
        eval_links
            .iter()
            .filter(|c| c.as_resource_link().is_some())
            .count(),
        4
    );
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
    assert_eq!(
        arc_links
            .iter()
            .filter(|c| c.as_resource_link().is_some())
            .count(),
        2
    );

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
        .read_resource(&format!(
            "evolve://runs/budget-run/programs/{cand_id}/source?lines=1-2"
        ))
        .await
        .unwrap();
    assert_eq!(sliced, "def solve(x):\n    return x + 1");
    assert!(parse_resource_uri("evolve://runs/budget-run/programs/x/diff").is_ok());
    let (_, prof) = backend
        .read_resource(&format!(
            "evolve://runs/budget-run/programs/{cand_id}/profile"
        ))
        .await
        .unwrap();
    assert!(prof.contains("solve"));
    assert!(
        !prof.contains("\"cold\""),
        "hotspots must be capped to Top-3: {prof}"
    );

    // 9. Prompts enforce 4-phase flow with no premature include_tpe=true in Step 1.
    assert_eq!(prompts::list_prompts().len(), 3);
    for pname in ["evolve_loop", "evolve_postmortem", "evolve_flush_restart"] {
        let res = prompts::get_prompt(&GetPromptRequestParams::new(pname.to_owned())).unwrap();
        assert!(!res.messages.is_empty());
        let txt = serde_json::to_string(&res.messages).unwrap();
        assert!(txt.contains("Diagnose"), "{pname} missing Diagnose phase");
        assert!(
            txt.contains("Specialist Merge"),
            "{pname} missing Specialist Merge phase"
        );
        if pname == "evolve_loop" || pname == "evolve_flush_restart" {
            assert!(
                !txt.contains(
                    "1. **Diagnose**: Call `evolve_next_task(run_id=\"<run_id>\", include_tpe=true)`"
                ),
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
        let (poll, _, _) = invoke(
            &backend,
            &tasks,
            "evolve_eval_poll",
            json!({ "job_id": job_id }),
            false,
        )
        .await;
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

    let (st_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_status",
        json!({ "run_id": "seed-custom-dims" }),
        false,
    )
    .await;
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
    assert!(
        !is_err,
        "pending custom-dim seed init must not crash: {pend_val}"
    );
    assert_eq!(pend_val["seed_evaluated"], false);

    // Verify artifacts resource on auto-evaluated seed.
    let (mime, art_json) = backend
        .read_resource(&format!(
            "evolve://runs/seed-custom-dims/programs/{seed_id}/artifacts"
        ))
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
    let mut big_main = String::from(
        "import os, sys\nfrom helper_mod import SCALE\n\ndef solve(x):\n    return x * (SCALE + 3)\n",
    );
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
    assert_eq!(
        eval_val["compile_tax_warning"], true,
        "main_kb grew > 2 KB vs seed"
    );
    assert_eq!(eval_val["top_bottlenecks"][0]["name"], "compile_load_ms");
    let cand_id = eval_val["candidate_id"].as_str().unwrap().to_owned();

    // Per-file unified diff resource covers both candidate files.
    let (diff_mime, diff_text) = backend
        .read_resource(&format!("evolve://runs/mf-30kb/programs/{cand_id}/diff"))
        .await
        .unwrap();
    assert_eq!(diff_mime, "text/x-diff");
    assert!(
        diff_text.contains("a/pkg_cand/main.py"),
        "missing main diff: {diff_text}"
    );
    assert!(
        diff_text.contains("a/pkg_cand/helper_mod.py"),
        "missing helper diff: {diff_text}"
    );

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}

#[tokio::test]
async fn tier_island_pivot_failures_tpe_loop_and_enriched_resources() {
    let ws = temp_dir("wiring-ws");
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x * 2 + 1\n").unwrap();
    fs::write(
        ws.join("literal_tweak.py"),
        "def solve(x):\n    return x * 2 + 2\n",
    )
    .unwrap();
    fs::write(
        ws.join("struct_good.py"),
        "def solve(x):\n    acc = 0\n    for _ in range(3):\n        acc += x\n    return acc + 10\n",
    )
    .unwrap();
    fs::write(
        ws.join("struct_regress.py"),
        "def solve(x):\n    if x < 0:\n        return 0\n    return x - 5\n",
    )
    .unwrap();

    type TierEvalFn =
        Arc<dyn Fn(&Proposal, EvalTier) -> evolve_core::error::Result<EvalReport> + Send + Sync>;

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
                phase_breakdown_ms: BTreeMap::from([
                    ("solve_ms".to_owned(), 4.0),
                    ("compile_load_ms".to_owned(), 1.0),
                ]),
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
        async fn evaluate(
            &self,
            proposal: &Proposal,
            _sandbox: &SandboxHandle,
            tier: EvalTier,
        ) -> evolve_core::error::Result<EvalReport> {
            (self.0)(proposal, tier)
        }
    }

    let state = temp_dir("wiring-state");
    let backend: Arc<dyn McpBackend> =
        Arc::new(EngineMcpBackend::new(&state).with_evaluator(Arc::new(TierEval(eval_cb))));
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
    let (task_i2, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_next_task",
        json!({ "run_id": "wiring-run", "island_id": 2 }),
        false,
    )
    .await;
    assert!(!is_err, "island_id=2 failed: {task_i2}");
    assert_eq!(task_i2["island_id"], 2);
    let (_, _, bad_isl) = invoke(
        &backend,
        &tasks,
        "evolve_next_task",
        json!({ "run_id": "wiring-run", "island_id": 99 }),
        false,
    )
    .await;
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
    assert!(
        piv_val["error_excerpt"]
            .as_str()
            .unwrap()
            .contains("literal-only")
    );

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
    assert!(
        !is_err,
        "literal pivot without parent_id errored: {piv_no_parent}"
    );
    assert_eq!(piv_no_parent["accepted"], false);
    assert_eq!(
        piv_no_parent["added_lines"], piv_val["added_lines"],
        "expected diff against default parent: {piv_no_parent}"
    );
    assert_eq!(
        piv_no_parent["removed_lines"], piv_val["removed_lines"],
        "expected diff against default parent: {piv_no_parent}"
    );
    assert!(
        piv_no_parent["error_excerpt"]
            .as_str()
            .unwrap()
            .contains("literal-only")
    );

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
    assert!(
        seen_tiers.lock().unwrap().contains(&EvalTier::Full),
        "EvaluateParams.tier=full must reach evaluator"
    );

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

    let (next_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_next_task",
        json!({ "run_id": "wiring-run" }),
        false,
    )
    .await;
    assert!(!is_err);
    let fails = next_val["recent_failures"].as_array().unwrap();
    assert!(!fails.is_empty());
    assert_eq!(fails[0]["status"], "rejected");
    assert_eq!(fails[0]["hypothesis"], "branchy regression test");
    assert_eq!(fails[0]["paradigm"], "branch_prune");
    assert!(fails[0]["score_delta"].as_f64().unwrap() < 0.0);
    assert!(fails.iter().any(|f| f["paradigm"] == "constant_bump"));
    // PreGate rejections must NOT pollute the Dead-End Ledger; real evaluated regressions do.
    let dead_ends = next_val["dead_ends"].as_array().unwrap();
    assert!(!dead_ends.iter().any(|d| d["paradigm"] == "constant_bump"));
    assert!(dead_ends.iter().any(|d| d["paradigm"] == "branch_prune"));

    // Verify evolve://docs/evaluator-contract, /artifacts, and enriched /log.
    let (doc_mime, doc_md) = backend
        .read_resource("evolve://docs/evaluator-contract")
        .await
        .unwrap();
    assert_eq!(doc_mime, "text/markdown");
    for needle in [
        "EVOLVE_CANDIDATE_DIR",
        "trusted_host",
        "docker",
        "262144",
        "phase_breakdown_ms",
    ] {
        assert!(doc_md.contains(needle), "docs missing {needle}");
    }
    let (art_mime, art_body) = backend
        .read_resource(&format!(
            "evolve://runs/wiring-run/programs/{good_id}/artifacts"
        ))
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
    for section in [
        "=== STDOUT ===",
        "=== STDERR ===",
        "=== ERROR ===",
        "=== SCALAR_SCORES ===",
        "=== PHASE_BREAKDOWN_MS ===",
        "=== ARTIFACTS ===",
        "=== RAW_JSON ===",
    ] {
        assert!(
            log_text.contains(section),
            "enriched /log missing {section}: {log_text}"
        );
    }

    // Confirm TPE trial_id closed loop persisted score=25.0 and state=Passed.
    let reopened = evolve_core::governor::EngineHandle::open_run(
        &state,
        evolve_core::model::RunId::from_slug("wiring-run"),
    )
    .await
    .unwrap();
    let trials = reopened.list_tpe_trials().await.unwrap();
    let closed = trials
        .iter()
        .find(|t| t.trial_id == trial_id)
        .expect("persisted TPE trial");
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
    let job_id =
        tasks.spawn_fallback_job_cancellable("slow-job".to_owned(), move |flag| async move {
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
    assert!(
        saw_cancel.load(Ordering::SeqCst),
        "worker must observe cooperative cancel_flag"
    );
    assert!(
        reaped.load(Ordering::SeqCst),
        "poll_or_cancel_async must wait for worker reap before returning"
    );
}

#[tokio::test]
async fn audit_regressions_single_file_diff_tpe_guard_and_compat_custom_dims() {
    // 1. sanitize_relative_path rejects ".", "./", and NUL bytes.
    assert!(sanitize_relative_path(".").is_err());
    assert!(sanitize_relative_path("./").is_err());
    assert!(sanitize_relative_path("./.").is_err());
    assert!(sanitize_relative_path("main.py\0bad").is_err());
    assert_eq!(
        sanitize_relative_path("./src/main.py").unwrap(),
        "src/main.py"
    );

    // 2. Single-file seed -> candidate diff reports exact line deltas (not full-file additions).
    let ws = temp_dir("audit-reg-ws");
    let state = temp_dir("audit-reg-state");
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x + 1\n").unwrap();
    fs::write(ws.join("cand.py"), "def solve(x):\n    return x + 2\n").unwrap();

    let eval_cb: EvalCallback = Arc::new(|_code: &str, _hyp: &str| {
        let mut metrics = BTreeMap::new();
        metrics.insert("combined_score".to_owned(), 20.0);
        metrics.insert("complexity".to_owned(), 5.0);
        Ok((metrics, String::new(), json!({})))
    });
    let backend: Arc<dyn McpBackend> =
        Arc::new(EngineMcpBackend::new(&state).with_evaluator(Arc::new(TestEvaluator(eval_cb))));
    let tasks = EvalTaskCoordinator::new();

    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "diff-audit-run",
            "initial_program_path": "seed.py",
            "seed_metrics": { "combined_score": 10.0, "complexity": 5.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");
    let seed_id = init_val["seed_id"].as_str().unwrap().to_owned();

    let (ev_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "diff-audit-run",
            "candidate_paths": ["cand.py"],
            "parent_id": seed_id,
            "hypothesis": "single line change"
        }),
        false,
    )
    .await;
    assert!(!is_err, "eval failed: {ev_val}");
    assert_eq!(ev_val["added_lines"], 1, "expected 1 added line: {ev_val}");
    assert_eq!(
        ev_val["removed_lines"], 1,
        "expected 1 removed line: {ev_val}"
    );
    let cand_id = ev_val["candidate_id"].as_str().unwrap().to_owned();
    let (_, diff_text) = backend
        .read_resource(&format!(
            "evolve://runs/diff-audit-run/programs/{cand_id}/diff"
        ))
        .await
        .unwrap();
    assert!(
        diff_text.contains("-    return x + 1") && diff_text.contains("+    return x + 2"),
        "expected real single-file diff against seed.code: {diff_text}"
    );

    // 3. evolve_tpe_suggest enforces S14 zero-secret guard and rejects inverted/empty bounds.
    let (_, _, sec_err) = invoke(
        &backend,
        &tasks,
        "evolve_tpe_suggest",
        json!({
            "run_id": "diff-audit-run",
            "api_key": "sk-1234567890abcdefghijklmnop"
        }),
        false,
    )
    .await;
    assert!(sec_err, "evolve_tpe_suggest must reject secret keys");

    let (_, _, bounds_err) = invoke(
        &backend,
        &tasks,
        "evolve_tpe_suggest",
        json!({
            "run_id": "diff-audit-run",
            "params": [{ "name": "k", "kind": "int", "low": 10, "high": 2 }]
        }),
        false,
    )
    .await;
    assert!(bounds_err, "evolve_tpe_suggest must reject low > high");

    let (_, _, cat_err) = invoke(
        &backend,
        &tasks,
        "evolve_tpe_suggest",
        json!({
            "run_id": "diff-audit-run",
            "params": [{ "name": "algo", "kind": "categorical", "choices": [] }]
        }),
        false,
    )
    .await;
    assert!(
        cat_err,
        "evolve_tpe_suggest must reject empty categorical choices"
    );

    // 4. compat_init with custom feature_dimensions and omitted seed_metrics avoids MAP-Elites crash.
    let (compat_val, _, compat_err) = invoke(
        &backend,
        &tasks,
        "evolve_init",
        json!({
            "initial_program_path": ws.join("seed.py").display().to_string(),
            "feature_dimensions": ["code_kb", "custom_latency_ms"],
            "session_name": "compat-custom-dims-no-seed"
        }),
        false,
    )
    .await;
    assert!(
        !compat_err,
        "compat_init with custom feature_dimensions and omitted seed_metrics must not crash: {compat_val}"
    );

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}
