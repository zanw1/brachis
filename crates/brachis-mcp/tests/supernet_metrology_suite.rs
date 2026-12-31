//! Integration tests for `Brachis` 31-tool Workspace-First MCP surface:
//! `brachis_list_runs`, `brachis_profile_task`, `brachis_precheck`, `brachis_submit_observations`,
//! `brachis_supernet`, zero-budget PreGate retries, 2-Bit `ChangeManifest`, and `cleanroom_spec` export.

mod common;

use std::fs;
use std::sync::Arc;

use brachis_mcp::backend::{McpBackend, engine::EngineMcpBackend};
use brachis_mcp::tasks::EvalTaskCoordinator;
use brachis_mcp::tools;
use common::{invoke, temp_dir};
use serde_json::json;

#[tokio::test]
async fn supernet_two_stage_precheck_and_cleanroom_export() {
    let catalog = tools::list_tools();
    assert_eq!(catalog.len(), 31);
    for removed in [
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
    ] {
        assert!(
            catalog.iter().all(|t| t.name != removed),
            "legacy compat tool {removed} must be removed"
        );
    }

    let ws = temp_dir("enext-mcp-ws");
    let state = temp_dir("enext-mcp-state");
    let export_dir = state.join("enext-mcp-export");
    fs::create_dir_all(&export_dir).unwrap();
    fs::write(ws.join("main.py"), "def solve(x):\n    return x * 2 + 1\n").unwrap();
    fs::write(
        ws.join("bad.py"),
        "def bloated(x):\n    data = open('f').read().split()\n    return len(data) + x\n",
    )
    .unwrap();
    fs::write(
        ws.join("eval.py"),
        "def evaluate(path):\n    return {'combined_score': 10.0, 'solve': 5.0}\n",
    )
    .unwrap();

    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    // 1. Initialize run using legacy alias `hybrid` -> normalized to `adaptive`.
    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "enext-run",
            "preset": "hybrid",
            "initial_program_path": "main.py",
            "evaluator_path": "eval.py",
            "seed_metrics": { "combined_score": 10.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err, "run_init failed: {init_val}");
    assert_eq!(init_val["preset"], "adaptive");
    let run_id = init_val["run_id"].as_str().unwrap().to_owned();

    // 2. brachis_list_runs surfaces the active run.
    let (listed, _, err) = invoke(&backend, &tasks, "brachis_list_runs", json!({}), false).await;
    assert!(!err);
    assert!(
        listed["runs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["run_id"] == run_id)
    );

    // 3. brachis_profile_task routes eta > 1.35x to concept_discovery.
    let (prof, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_profile_task",
        json!({
            "run_id": run_id,
            "problem_keywords": ["subset-sum", "bitmask"],
            "candidate_paths": ["main.py"],
            "incumbent_steady_ms": 250.0,
            "target_steady_ms": 143.3,
            "compile_load_ms_per_proc": 12.0,
            "solve_ms_per_instance": 0.08,
            "rival_submitted_earlier": true
        }),
        false,
    )
    .await;
    assert!(!err, "profile_task failed: {prof}");
    assert_eq!(prof["task_profile"]["supernet_tier"], "concept_discovery");
    assert!(prof["final_sim"]["final_win_prob"].as_f64().is_some());

    // 4. First task enters ideation phase until >= 3 observations are submitted.
    let (t1, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_next_task",
        json!({ "run_id": run_id }),
        false,
    )
    .await;
    assert!(!err, "next_task failed: {t1}");
    assert_eq!(t1["phase"], "ideation");

    let (obs_out, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_submit_observations",
        json!({
            "run_id": run_id,
            "observations": [
                { "id": "o1", "statement": "greedy break horizon bounds optimal cardinality tightly" },
                { "id": "o2", "statement": "pigeonhole gcd probe eliminates 85 percent random inputs" },
                { "id": "o3", "statement": "keep inner kernel under 16 local variable slots" }
            ]
        }),
        false,
    )
    .await;
    assert!(!err, "submit_observations failed: {obs_out}");
    assert!(obs_out["sketches"].as_array().unwrap().len() >= 3);

    // 5. Next task now enters implementation with a bound second-order sketch.
    let (t2, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_next_task",
        json!({ "run_id": run_id }),
        false,
    )
    .await;
    assert!(!err, "second next_task failed: {t2}");
    assert_eq!(t2["phase"], "implementation");
    assert!(t2["bound_sketch"]["combined_plan"].as_str().is_some());

    // 6. Zero-budget brachis_precheck warns on raw.split() and burns 0 iterations.
    let (st_before, _, _) = invoke(
        &backend,
        &tasks,
        "brachis_status",
        json!({ "run_id": run_id }),
        false,
    )
    .await;
    let (pre, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_precheck",
        json!({
            "run_id": run_id,
            "candidate_paths": ["bad.py"]
        }),
        false,
    )
    .await;
    assert!(!err, "precheck failed: {pre}");
    assert_eq!(pre["budget_burned"], false);
    assert!(
        pre["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("split"))
    );
    let (st_after, _, _) = invoke(
        &backend,
        &tasks,
        "brachis_status",
        json!({ "run_id": run_id }),
        false,
    )
    .await;
    assert_eq!(st_after["iteration"], st_before["iteration"]);

    // 7. Export champion in cleanroom_spec mode emits CLEANROOM_SPEC.md with zero source leakage.
    let (exp, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_export_champion",
        json!({
            "run_id": run_id,
            "target_dir": export_dir.display().to_string(),
            "export_mode": "cleanroom_spec"
        }),
        false,
    )
    .await;
    assert!(!err, "cleanroom export failed: {exp}");
    assert_eq!(exp["cleanroom_zero_source_leak"], true);
    assert!(export_dir.join("CLEANROOM_SPEC.md").is_file());
    assert!(!export_dir.join("main.py").exists());

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
    let _ = fs::remove_dir_all(&export_dir);
}

#[tokio::test]
async fn wave3_supernet_aegraph_and_autofolio_fallback() {
    let ws = temp_dir("wave3-mcp-ws");
    let state = temp_dir("wave3-mcp-state");
    fs::write(
        ws.join("kernel.py"),
        "def compute(a, b, n):\n    acc = 0\n    for i in range(n):\n        x = (a & ~b)\n        y = (a & ~b)\n        acc = acc + x + y\n    return acc\n",
    )
    .unwrap();
    fs::write(
        ws.join("eval.py"),
        "def evaluate(path):\n    return {'combined_score': 10.0}\n",
    )
    .unwrap();

    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "wave3-run",
            "preset": "adaptive",
            "initial_program_path": "kernel.py",
            "evaluator_path": "eval.py",
            "seed_metrics": { "combined_score": 10.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err, "run_init failed: {init_val}");
    let run_id = init_val["run_id"].as_str().unwrap().to_owned();

    // 1. brachis_supernet inspect (read-only) and reset_window_monitor (mutating).
    let (insp, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_supernet",
        json!({ "run_id": run_id, "action": "inspect" }),
        false,
    )
    .await;
    assert!(!err, "supernet inspect failed: {insp}");
    assert_eq!(insp["action"], "inspect");
    assert_eq!(insp["ok"], true);
    assert!(insp["detail"]["asg_state_count"].as_u64().is_some());

    let (reset, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_supernet",
        json!({ "run_id": run_id, "action": "reset_window_monitor" }),
        false,
    )
    .await;
    assert!(!err, "supernet reset failed: {reset}");
    assert_eq!(reset["action"], "reset_window_monitor");
    assert_eq!(reset["ok"], true);

    // 2. NextTaskOutput projects compact supernet fields and stays compact (< 400 tokens).
    let (task, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_next_task",
        json!({ "run_id": run_id }),
        false,
    )
    .await;
    assert!(!err, "next_task failed: {task}");
    if let Some(nodes) = task.get("sampled_dag_nodes").and_then(|v| v.as_array()) {
        assert!(nodes.len() <= 4, "sampled_dag_nodes must be capped at 4");
    }
    if let Some(asg_min) = task.get("asg_minimal").and_then(|v| v.as_str()) {
        assert!(asg_min.chars().count() <= 160, "asg_minimal too long");
    }
    if let Some(pd) = task
        .get("progressive_disclosure_summary")
        .and_then(|v| v.as_str())
    {
        assert!(pd.chars().count() <= 120, "progressive_disclosure too long");
    }
    let task_json = serde_json::to_string(&task).unwrap();
    let est_tokens = brachis_mcp::types::estimate_tokens(&task_json);
    assert!(
        est_tokens < 400,
        "NextTaskOutput exceeded 400 tokens ({est_tokens} tokens, {} bytes): {task_json}",
        task_json.len()
    );

    // 3. brachis_eqsat_optimize aegraph mode lifts kernel.py::compute with empty expr.
    let (ae, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_eqsat_optimize",
        json!({
            "run_id": run_id,
            "source_path": "kernel.py",
            "function_name": "compute"
        }),
        false,
    )
    .await;
    assert!(!err, "aegraph eqsat failed: {ae}");
    assert!(
        ae["aegraph_summary"]
            .as_str()
            .is_some_and(|s| s.contains("aegraph(compute):"))
    );
    assert!(ae["optimized_function_code"].as_str().is_some());
    assert!(ae["estimated_peak_locals"].as_u64().is_some());

    // Traversal and missing run_id must be rejected.
    let (_, _, trav_err) = invoke(
        &backend,
        &tasks,
        "brachis_eqsat_optimize",
        json!({
            "run_id": run_id,
            "source_path": "../escape.py",
            "function_name": "compute"
        }),
        false,
    )
    .await;
    assert!(trav_err, "path traversal must be rejected");
    let (_, _, norun_err) = invoke(
        &backend,
        &tasks,
        "brachis_eqsat_optimize",
        json!({
            "source_path": "kernel.py",
            "function_name": "compute"
        }),
        false,
    )
    .await;
    assert!(norun_err, "aegraph without run_id must be rejected");

    // 4. brachis_portfolio_dispatch falls back to AutoFolio LOOCV when tree CV does not pass.
    let (pf, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_portfolio_dispatch",
        json!({
            "run_id": run_id,
            "include_archive_members": false,
            "max_depth": 0,
            "target_lang": "rust",
            "members": [
                {
                    "candidate_id": "spec_a",
                    "label": "small_sum",
                    "per_instance_cost_ms": {
                        "i0": 2.0, "i1": 2.0, "i2": 2.0,
                        "i3": 50.0, "i4": 50.0, "i5": 50.0
                    }
                },
                {
                    "candidate_id": "spec_b",
                    "label": "large_sum",
                    "per_instance_cost_ms": {
                        "i0": 50.0, "i1": 50.0, "i2": 50.0,
                        "i3": 2.0, "i4": 2.0, "i5": 2.0
                    }
                }
            ],
            "instance_features": {
                "i0": { "x": 0.0, "y": 0.0 },
                "i1": { "x": 1.0, "y": 0.0 },
                "i2": { "x": 0.0, "y": 1.0 },
                "i3": { "x": 3.0, "y": 3.0 },
                "i4": { "x": 4.0, "y": 2.0 },
                "i5": { "x": 2.0, "y": 4.0 }
            }
        }),
        false,
    )
    .await;
    assert!(!err, "portfolio_dispatch failed: {pf}");
    assert_eq!(pf["cv_folds"], 6, "expected 6-fold AutoFolio LOOCV: {pf}");
    assert_eq!(
        pf["passes_anti_overfit_cv"], true,
        "AutoFolio LOOCV should beat single-best: {pf}"
    );
    assert!(
        pf["cv_dispatched_cost_ms"].as_f64().unwrap()
            < pf["single_best_total_cost_ms"].as_f64().unwrap()
    );
    assert!(
        pf["emitted_code"]
            .as_str()
            .is_some_and(|s| s.contains("fn ") || s.contains("pub fn "))
    );

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}
