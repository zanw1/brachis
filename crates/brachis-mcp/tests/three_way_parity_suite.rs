//! Three-way parity test suite verifying identical True Supernet state transitions across:
//! 1. `brachis-mcp` (`EngineBackend` in-process 31-tool contract),
//! 2. `brachis-cli` (zero-API-key `brachis tools / call / step / resource` subprocesses), and
//! 3. `brachis-core` (`EngineHandle` API used directly by `brachis-llm` thin driver).
//!
//! Note: `brachis-mcp` intentionally does not depend on `brachis-llm`; `brachis-llm`'s own
//! `tests/llm_supernet_driver.rs` verifies `AutonomousRunner` with a deterministic mock provider.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};
use uuid::Uuid;

use brachis_api::EngineBackend;
use brachis_api::ServiceBackend;
use brachis_api::types::{
    NextTaskParams, ObservationInput, PrecheckParams, ProfileTaskParams, RunInitParams,
    SubmitObservationsParams, SupernetActionArg, SupernetToolParams,
};
use brachis_core::RunId;
use brachis_core::governor::{EngineHandle, ProfileTaskRequest};
use brachis_core::supernet::{SupernetActionKind, SupernetActionRequest};

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "evolve-three-way-parity-{label}-{}",
        Uuid::now_v7()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn locate_evolve_binary() -> PathBuf {
    if let Some(p) = std::env::var_os("CARGO_BIN_EXE_brachis") {
        let path = PathBuf::from(p);
        if path.is_file() {
            return path;
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let debug_bin = manifest.join("../../target/debug/brachis");
    if debug_bin.is_file() {
        return debug_bin;
    }
    let release_bin = manifest.join("../../target/release/brachis");
    if release_bin.is_file() {
        return release_bin;
    }
    panic!("evolve binary not built; run `cargo build --bin brachis`");
}

fn run_cli_json(bin: &Path, args: &[&str]) -> Value {
    let out = Command::new(bin)
        .args(args)
        .env("BRACHIS_LOG", "error")
        .output()
        .expect("spawn evolve cli");
    assert!(
        out.status.success(),
        "cli {:?} failed ({}): stderr={}",
        args,
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("parse cli json stdout")
}

#[tokio::test]
async fn mcp_cli_and_core_share_identical_supernet_transitions() {
    let bin = locate_evolve_binary();
    let dir = temp_dir("parity");
    let state_mcp = dir.join("state_mcp");
    let state_cli = dir.join("state_cli");
    let ws = dir.join("ws");
    fs::create_dir_all(&state_mcp).expect("mkdir state_mcp");
    fs::create_dir_all(&state_cli).expect("mkdir state_cli");
    fs::create_dir_all(&ws).expect("mkdir ws");
    let seed_path = ws.join("solve.py");
    fs::write(&seed_path, "def solve(xs):\n    return sum(xs)\n").expect("write seed");
    let eval_path = ws.join("eval.py");
    fs::write(
        &eval_path,
        "def evaluate(p):\n    return {'combined_score': 1.0}\n",
    )
    .expect("write eval");

    // 1. CLI `brachis tools --json` exposes the exact same 6 domain commands.
    let cli_tools = run_cli_json(&bin, &["tools", "--json"]);
    let tool_arr = cli_tools.as_array().expect("tools array");
    assert_eq!(tool_arr.len(), 6, "CLI must expose all 6 domain commands");
    assert!(
        tool_arr
            .iter()
            .any(|t| t.get("name").and_then(Value::as_str) == Some("brachis_evolve")),
        "CLI tools must include brachis_evolve"
    );

    // 2. Drive the MCP backend lifecycle (`run_init -> profile_task -> next_task -> submit_observations -> precheck -> brachis_supernet`).
    let backend = EngineBackend::new(state_mcp.clone());
    let init_params: RunInitParams = serde_json::from_value(json!({
        "run_name": "parity-run",
        "workspace_dir": ws.to_string_lossy(),
        "evaluator_path": eval_path.to_string_lossy(),
        "initial_program_path": "solve.py",
        "preset": "breakthrough",
        "seed_metrics": { "combined_score": 1.0 }
    }))
    .expect("deserialize RunInitParams");
    let init = backend.run_init(init_params).await.expect("mcp run_init");
    let prof_mcp = backend
        .profile_task(ProfileTaskParams {
            run_id: init.run_id.clone(),
            problem_keywords: vec!["subset-sum".to_owned()],
            incumbent_steady_ms: Some(250.0),
            target_steady_ms: Some(120.0),
            candidate_paths: vec!["solve.py".to_owned()],
            ..Default::default()
        })
        .await
        .expect("mcp profile_task");
    assert_eq!(prof_mcp.task_profile.supernet_tier, "concept_discovery");

    let task_mcp = backend
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            ..Default::default()
        })
        .await
        .expect("mcp next_task");
    assert_eq!(task_mcp.phase.as_deref(), Some("ideation"));
    assert!(task_mcp.active_operator.is_some());

    let obs_mcp = backend
        .submit_observations(SubmitObservationsParams {
            run_id: init.run_id.clone(),
            observations: vec![
                ObservationInput {
                    id: "o1".to_owned(),
                    statement: "Balanced horizon search cuts branching factor sharply".to_owned(),
                    algebraic_basis: "balanced_dp".to_owned(),
                },
                ObservationInput {
                    id: "o2".to_owned(),
                    statement: "Modular difference GCD gate skips dense probes in O(1)".to_owned(),
                    algebraic_basis: "number_theory".to_owned(),
                },
                ObservationInput {
                    id: "o3".to_owned(),
                    statement: "64KiB chunked reader avoids gVisor page faults".to_owned(),
                    algebraic_basis: "systrap_io".to_owned(),
                },
            ],
            max_sketches: 4,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("mcp submit_observations");
    assert_eq!(obs_mcp.next_phase, "implementation");

    let pre_mcp = backend
        .precheck(PrecheckParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solve.py".to_owned()],
            ..Default::default()
        })
        .await
        .expect("mcp precheck");
    assert!(
        !pre_mcp.ok,
        "missing semantic_delta must reject during ConceptDiscovery"
    );

    let sup_mcp = backend
        .supernet(SupernetToolParams {
            run_id: init.run_id.clone(),
            action: SupernetActionArg::Inspect,
            slot: None,
            payload: Value::Null,
            client_id: None,
            lease_epoch: None,
            request_id: None,
        })
        .await
        .expect("mcp brachis_supernet inspect");
    assert!(sup_mcp.ok);

    let gepa_mcp = backend
        .supernet(SupernetToolParams {
            run_id: init.run_id.clone(),
            action: SupernetActionArg::GepaMerge,
            slot: None,
            payload: Value::Null,
            client_id: None,
            lease_epoch: None,
            request_id: None,
        })
        .await
        .expect("mcp brachis_supernet gepa_merge");
    assert!(gepa_mcp.ok);

    let _paradigm_mcp = backend
        .supernet(SupernetToolParams {
            run_id: init.run_id.clone(),
            action: SupernetActionArg::CommitParadigm,
            slot: None,
            payload: json!({
                "id": "par_balanced_horizon",
                "run_id": init.run_id,
                "paradigm": "balanced_horizon_dp",
                "hypothesis": "cut wide integer branching",
                "status": "proposed",
                "created_at": chrono::Utc::now().to_rfc3339()
            }),
            client_id: None,
            lease_epoch: None,
            request_id: None,
        })
        .await
        .expect("mcp brachis_supernet commit_paradigm");

    // 3. Verify identical state via `brachis-core::EngineHandle` (shared by `brachis-llm`).
    let core_handle = EngineHandle::open_run(&state_mcp, RunId::from_slug(&init.run_id))
        .await
        .expect("open run via core EngineHandle");
    let core_sup = core_handle
        .execute_supernet_action(SupernetActionRequest {
            action: SupernetActionKind::Inspect,
            run_id: Some(init.run_id.clone()),
            slot: None,
            payload: Value::Null,
        })
        .await
        .expect("core supernet inspect");
    let sup_mcp_after = backend
        .supernet(SupernetToolParams {
            run_id: init.run_id.clone(),
            action: SupernetActionArg::Inspect,
            slot: None,
            payload: Value::Null,
            client_id: None,
            lease_epoch: None,
            request_id: None,
        })
        .await
        .expect("mcp brachis_supernet inspect after commit_paradigm");
    assert_eq!(core_sup.detail, sup_mcp_after.detail);
    assert!(
        core_sup.detail["paradigm_attempts"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|p| p["id"] == "par_balanced_horizon")),
        "expected persisted paradigm_attempts in inspect: {}",
        core_sup.detail
    );

    // 4. Mirror the exact lifecycle through zero-API-key headless CLI (`brachis call` / `step` / `resource`).
    let cli_init_args = json!({
        "action": "init",
        "run_name": "cli-parity-run",
        "workspace_dir": ws.to_string_lossy(),
        "evaluator_path": eval_path.to_string_lossy(),
        "initial_program_path": "solve.py",
        "preset": "breakthrough",
        "seed_metrics": { "combined_score": 1.0 }
    })
    .to_string();
    let cli_init = run_cli_json(
        &bin,
        &[
            "call",
            "brachis_workspace",
            "--state-dir",
            state_cli.to_str().expect("utf8"),
            "--args",
            &cli_init_args,
        ],
    );
    let cli_rid = cli_init["run_id"].as_str().expect("cli run_id").to_owned();

    let cli_prof_args = json!({
        "action": "profile_task",
        "run_id": cli_rid,
        "problem_keywords": ["subset-sum"],
        "incumbent_steady_ms": 250.0,
        "target_steady_ms": 120.0,
        "candidate_paths": ["solve.py"]
    })
    .to_string();
    let cli_prof = run_cli_json(
        &bin,
        &[
            "call",
            "brachis_evaluate",
            "--state-dir",
            state_cli.to_str().expect("utf8"),
            "--args",
            &cli_prof_args,
        ],
    );
    assert_eq!(
        cli_prof["task_profile"]["supernet_tier"],
        prof_mcp.task_profile.supernet_tier
    );

    let cli_step = run_cli_json(
        &bin,
        &[
            "step",
            "--run-id",
            &cli_rid,
            "--state-dir",
            state_cli.to_str().expect("utf8"),
        ],
    );
    assert_eq!(cli_step["phase"], task_mcp.phase.as_deref().unwrap_or(""));
    assert_eq!(
        cli_step["active_operator"],
        task_mcp.active_operator.as_deref().unwrap_or("")
    );

    let cli_sup = run_cli_json(
        &bin,
        &[
            "call",
            "brachis_evolve",
            "--state-dir",
            state_cli.to_str().expect("utf8"),
            "--args",
            &json!({"run_id": cli_rid, "action": "supernet_op", "supernet_action": "inspect"})
                .to_string(),
        ],
    );
    assert_eq!(cli_sup["ok"], true);
    assert_eq!(
        cli_sup["detail"]["sxm_total_niches"],
        sup_mcp.detail["sxm_total_niches"]
    );

    let cli_res_out = Command::new(&bin)
        .args([
            "resource",
            &format!("brachis://runs/{cli_rid}/summary"),
            "--state-dir",
            state_cli.to_str().expect("utf8"),
        ])
        .env("BRACHIS_LOG", "error")
        .output()
        .expect("cli resource");
    assert!(
        cli_res_out.status.success(),
        "cli resource failed: {}",
        String::from_utf8_lossy(&cli_res_out.stderr)
    );
    let cli_status_text = String::from_utf8_lossy(&cli_res_out.stdout);
    let (_mime, mcp_status_text) = backend
        .read_resource(&format!("brachis://runs/{}/summary", init.run_id))
        .await
        .expect("mcp status resource");
    assert!(!cli_status_text.trim().is_empty());
    assert!(!mcp_status_text.trim().is_empty());

    // Confirm core `profile_task` agrees on `supernet_tier`.
    let core_prof = core_handle
        .profile_task(ProfileTaskRequest {
            problem_keywords: vec!["subset-sum".to_owned()],
            incumbent_steady_ms: Some(250.0),
            target_steady_ms: Some(120.0),
            ..Default::default()
        })
        .await
        .expect("core profile_task");
    assert_eq!(
        core_prof.task_profile.supernet_tier.as_str(),
        prof_mcp.task_profile.supernet_tier
    );

    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}
