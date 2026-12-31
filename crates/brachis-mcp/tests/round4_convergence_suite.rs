//! Regression suite for Round 4 Track D security, default parity, recovery DTOs,
//! skills sync, and DTO field exposure (`gap_ratio_eta`, `compile_tax_ms`, `paradigm_attempts`).

mod common;

use std::fs;
use std::sync::Arc;

use brachis_mcp::backend::{McpBackend, engine::EngineMcpBackend};
use brachis_mcp::skills_install::{SkillScope, SkillTarget, install_skills};
use brachis_mcp::tasks::EvalTaskCoordinator;
use brachis_mcp::types::{EvaluateOutput, NextTaskParams, PortfolioDispatchOutput, StatusOutput};
use common::{invoke, temp_dir};
use serde_json::json;

fn setup_basic_workspace(prefix: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let ws = temp_dir(&format!("{prefix}-ws"));
    let state = temp_dir(&format!("{prefix}-state"));
    fs::write(ws.join("main.py"), "def solve(x):\n    return x * 2 + 1\n").unwrap();
    fs::write(
        ws.join("alt.py"),
        "def solve(x):\n    return (x << 1) + 1\n",
    )
    .unwrap();
    fs::write(
        ws.join("eval.py"),
        "def evaluate(path):\n    return {'combined_score': 10.0, 'solve': 5.0}\n",
    )
    .unwrap();
    (ws, state)
}

#[tokio::test]
async fn eqsat_optimize_defaults_non_negative_inputs_false_preserving_signed_div() {
    let state = temp_dir("eqsat-default-state");
    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    let (out, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_eqsat_optimize",
        json!({
            "expr": "(div x 2)",
            "target": "cpython_bigint"
        }),
        false,
    )
    .await;
    assert!(!is_err, "eqsat_optimize failed: {out}");
    let opt = out["optimized_sexpr"].as_str().unwrap_or("");
    let py = out["python_code"].as_str().unwrap_or("");
    assert!(
        !opt.contains("shr") && !py.contains(">>"),
        "default non_negative_inputs=false must NOT rewrite signed x / 2 to shift: opt={opt} py={py}"
    );

    // Explicit non_negative_inputs=true still allows the unsigned shift rewrite.
    let (out_pos, _, is_err_pos) = invoke(
        &backend,
        &tasks,
        "brachis_eqsat_optimize",
        json!({
            "expr": "(div x 2)",
            "target": "native_word64",
            "non_negative_inputs": true
        }),
        false,
    )
    .await;
    assert!(
        !is_err_pos,
        "eqsat_optimize explicit true failed: {out_pos}"
    );
    let opt_pos = out_pos["optimized_sexpr"].as_str().unwrap_or("");
    assert!(
        opt_pos.contains("shr"),
        "explicit non_negative_inputs=true should optimize div by 2 to shr: {opt_pos}"
    );
}

#[tokio::test]
async fn probe_rejects_dangerous_env_docker_host_fallback_and_option_args() {
    let (ws, state) = setup_basic_workspace("probe-sec");
    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "probe-docker-sec",
            "initial_program_path": "main.py",
            "evaluator_path": "eval.py",
            "sandbox_mode": "docker",
            "seed_metrics": { "combined_score": 10.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");
    let run_id = init_val["run_id"].as_str().unwrap().to_owned();

    // 1. Dangerous env keys rejected across probe modes.
    for key in [
        "LD_PRELOAD",
        "ld_library_path",
        "DYLD_INSERT_LIBRARIES",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "BASH_ENV",
        "ENV",
        "BASH_FUNC_myfn%%",
        "BAD=KEY",
        "",
    ] {
        let mut env_map = serde_json::Map::new();
        env_map.insert(key.to_owned(), json!("evil"));
        let (resp, _, err) = invoke(
            &backend,
            &tasks,
            "brachis_probe",
            json!({
                "run_id": run_id,
                "mode": "ab_bench",
                "target_path": "main.py",
                "compare_path": "alt.py",
                "env": env_map
            }),
            false,
        )
        .await;
        assert!(err, "expected env key {key:?} to be rejected, got {resp}");
    }

    // 2. Host fallback refused when sandbox_mode=docker and docker_image is missing.
    for mode_args in [
        json!({
            "run_id": run_id,
            "mode": "ab_bench",
            "target_path": "main.py",
            "compare_path": "alt.py"
        }),
        json!({
            "run_id": run_id,
            "mode": "decompose",
            "target_path": "main.py"
        }),
    ] {
        let (resp, _, err) = invoke(&backend, &tasks, "brachis_probe", mode_args, false).await;
        assert!(err, "docker sandbox must refuse host fallback: {resp}");
        assert!(
            resp.to_string().contains("refuses host fallback"),
            "unexpected error message: {resp}"
        );
    }

    // 3. Option-like docker_image and platform arguments rejected before invoking docker.
    for (img, plat) in [
        ("-v", None),
        ("--privileged", None),
        ("python:3.12-slim", Some("--network=host")),
        ("python 3.12", None),
    ] {
        let mut args = json!({
            "run_id": run_id,
            "mode": "decompose",
            "target_path": "main.py",
            "docker_image": img
        });
        if let Some(p) = plat {
            args["platforms"] = json!([p]);
        }
        let (resp, _, err) = invoke(&backend, &tasks, "brachis_probe", args, false).await;
        assert!(
            err,
            "expected invalid docker arg img={img:?} plat={plat:?} to fail: {resp}"
        );
        assert!(
            resp.to_string().contains("invalid docker"),
            "unexpected docker arg error: {resp}"
        );
    }
}

#[tokio::test]
async fn recovery_state_exposes_paradigm_attempts_won_across_restart() {
    let (ws, state) = setup_basic_workspace("rec-paradigm");
    let run_id = {
        let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
        let tasks = EvalTaskCoordinator::new();
        let (init_val, _, is_err) = invoke(
            &backend,
            &tasks,
            "brachis_run_init",
            json!({
                "workspace_dir": ws.display().to_string(),
                "run_name": "rec-paradigm-run",
                "initial_program_path": "main.py",
                "evaluator_path": "eval.py",
                "seed_metrics": { "combined_score": 10.0 }
            }),
            false,
        )
        .await;
        assert!(!is_err, "init failed: {init_val}");
        let rid = init_val["run_id"].as_str().unwrap().to_owned();

        let (rec, _, rec_err) = invoke(
            &backend,
            &tasks,
            "brachis_probe",
            json!({
                "run_id": rid,
                "mode": "record_only",
                "paradigm": "bit_parallel_dp",
                "hypothesis": "pack DP states into integer words",
                "status": "won",
                "baseline_score": 10.0,
                "achieved_score": 25.0,
                "evidence_summary": "2.5x speedup on benchmark suite"
            }),
            false,
        )
        .await;
        assert!(!rec_err, "record_only failed: {rec}");
        rid
    };

    // Simulate MCP server restart with a brand new backend pointing at the same state dir.
    let restarted: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();
    let (state_out, _, err) = invoke(
        &restarted,
        &tasks,
        "brachis_recovery_state",
        json!({ "run_id": run_id }),
        false,
    )
    .await;
    assert!(!err, "recovery_state failed: {state_out}");
    let attempts = state_out["judgment"]["paradigm_attempts"]
        .as_array()
        .expect("judgment.paradigm_attempts array");
    let won = attempts
        .iter()
        .find(|a| a["paradigm"] == "bit_parallel_dp")
        .expect("bit_parallel_dp persisted in paradigm_attempts");
    assert_eq!(won["status"], "won");
    assert_eq!(won["achieved_score"], 25.0);
}

#[tokio::test]
async fn next_task_rejects_secret_keys_via_tool_dispatch() {
    let (ws, state) = setup_basic_workspace("guard-next-task");
    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();
    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "guard-next-task-run",
            "initial_program_path": "main.py",
            "evaluator_path": "eval.py",
            "seed_metrics": { "combined_score": 10.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");
    let run_id = init_val["run_id"].as_str().unwrap().to_owned();

    let (resp, _, err) = invoke(
        &backend,
        &tasks,
        "brachis_next_task",
        json!({
            "run_id": run_id,
            "api_key": "sk-test-secret-should-be-blocked"
        }),
        false,
    )
    .await;
    assert!(err, "brachis_next_task must reject secret keys: {resp}");
    assert!(
        resp.to_string().to_ascii_lowercase().contains("secret"),
        "expected secret rejection message: {resp}"
    );

    // Embedded `sk-...` literal at a token boundary is still rejected inside string values.
    let (lit_resp, _, lit_err) = invoke(
        &backend,
        &tasks,
        "brachis_next_task",
        json!({
            "run_id": run_id,
            "abandon_reason": "leak=sk-12345678901234567890"
        }),
        false,
    )
    .await;
    assert!(lit_err, "embedded sk- literal must be rejected: {lit_resp}");

    // Direct typed params with no secret fields pass cleanly.
    let ok = backend
        .next_task(NextTaskParams {
            run_id,
            ..Default::default()
        })
        .await;
    assert!(ok.is_ok(), "clean next_task failed: {ok:?}");
}

#[tokio::test]
async fn dto_parity_exposes_gap_ratio_eta_and_compile_tax_ms() {
    let (ws, state) = setup_basic_workspace("dto-parity");
    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();
    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "dto-parity-run",
            "initial_program_path": "main.py",
            "evaluator_path": "eval.py",
            "seed_metrics": { "combined_score": 10.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");
    let run_id = init_val["run_id"].as_str().unwrap().to_owned();

    let (prof, _, p_err) = invoke(
        &backend,
        &tasks,
        "brachis_profile_task",
        json!({
            "run_id": run_id,
            "incumbent_steady_ms": 20.0,
            "target_steady_ms": 5.0
        }),
        false,
    )
    .await;
    assert!(!p_err, "profile_task failed: {prof}");

    let (st_val, _, s_err) = invoke(
        &backend,
        &tasks,
        "brachis_status",
        json!({ "run_id": run_id }),
        false,
    )
    .await;
    assert!(!s_err, "status failed: {st_val}");
    let st: StatusOutput = serde_json::from_value(st_val).expect("StatusOutput");
    assert_eq!(st.gap_ratio_eta, Some(4.0));

    let (eval_val, _, e_err) = invoke(
        &backend,
        &tasks,
        "brachis_evaluate",
        json!({
            "run_id": run_id,
            "candidate_paths": ["alt.py"],
            "hypothesis": "test gap_ratio_eta parity",
            "allow_duplicate_code": true
        }),
        false,
    )
    .await;
    assert!(!e_err, "evaluate failed: {eval_val}");
    let ev: EvaluateOutput = serde_json::from_value(eval_val).expect("EvaluateOutput");
    assert_eq!(ev.gap_ratio_eta, Some(4.0));

    let (pf_val, _, pf_err) = invoke(
        &backend,
        &tasks,
        "brachis_portfolio_dispatch",
        json!({
            "run_id": run_id,
            "include_archive_members": false,
            "compile_tax_per_extra_member_ms": 1.25,
            "members": [
                { "candidate_id": "m1", "per_instance_cost_ms": { "a": 1.0, "b": 5.0 } },
                { "candidate_id": "m2", "per_instance_cost_ms": { "a": 5.0, "b": 1.0 } }
            ],
            "instance_features": {
                "a": { "n": 10.0 },
                "b": { "n": 100.0 }
            }
        }),
        false,
    )
    .await;
    assert!(!pf_err, "portfolio_dispatch failed: {pf_val}");
    let pf: PortfolioDispatchOutput =
        serde_json::from_value(pf_val).expect("PortfolioDispatchOutput");
    assert_eq!(pf.compile_tax_ms, Some(1.25));
}

#[test]
fn install_skills_syncs_codex_dir_only_when_present_in_home() {
    let home_without = temp_dir("skills-no-codex");
    let proj = temp_dir("skills-proj");
    let src = temp_dir("skills-src");
    fs::create_dir_all(src.join("brachis-mcp")).unwrap();
    fs::write(src.join("brachis-mcp/SKILL.md"), "# brachis-mcp\n").unwrap();

    let rep_without = install_skills(
        &home_without,
        &proj,
        SkillTarget::Codex,
        SkillScope::Global,
        Some(&src),
    )
    .expect("install without .codex");
    assert_eq!(rep_without.targets.len(), 1);
    assert_eq!(
        rep_without.targets[0].destination,
        home_without.join(".agents/skills")
    );
    assert!(!home_without.join(".codex/skills").exists());

    let home_with = temp_dir("skills-with-codex");
    fs::create_dir_all(home_with.join(".codex")).unwrap();
    let rep_with = install_skills(
        &home_with,
        &proj,
        SkillTarget::Codex,
        SkillScope::Global,
        Some(&src),
    )
    .expect("install with .codex");
    assert_eq!(rep_with.targets.len(), 2);
    assert!(
        home_with
            .join(".agents/skills/brachis-mcp/SKILL.md")
            .is_file()
    );
    assert!(
        home_with
            .join(".codex/skills/brachis-mcp/SKILL.md")
            .is_file()
    );
}
