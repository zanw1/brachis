//! Stateful session/checkpoint primitives, real Governor engine integration,
//! physical branch/replay/policy tools, and remediation regression tests.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use async_trait::async_trait;
use brachis_core::model::{
    EvalEvidence, EvalReport, EvalStatus, EvalTier, MeasurementTensor, Proposal, SandboxHandle,
};
use brachis_core::traits::EvalPipeline;
use brachis_mcp::backend::{McpBackend, engine::EngineMcpBackend};
use brachis_mcp::tasks::EvalTaskCoordinator;
use chrono::Utc;
use common::{invoke, temp_dir};
use serde_json::json;

#[tokio::test]
async fn mcp_dream_branch_ticket_binding_incubation_and_invalid_decompose_guard() {
    let ws = temp_dir("dream-mcp-ws");
    let run_git = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(&ws)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {:?} failed", args);
    };
    run_git(&["init", "-b", "main"]);
    run_git(&["config", "user.email", "mcp-test@example.com"]);
    run_git(&["config", "user.name", "MCP Test"]);

    fs::write(ws.join("seed.py"), "def solve(x):\n    return x + 10\n").unwrap();
    fs::write(
        ws.join("valley.py"),
        "def solve(x):\n    acc = [x * i for i in range(4)]\n    return sum(acc)\n",
    )
    .unwrap();
    fs::write(ws.join("bad_eval.py"), "import sys\nsys.exit(3)\n").unwrap();
    run_git(&["add", "."]);
    run_git(&["commit", "-m", "seed"]);

    struct ValleyEval;
    #[async_trait]
    impl EvalPipeline for ValleyEval {
        async fn evaluate(
            &self,
            proposal: &Proposal,
            _sandbox: &SandboxHandle,
            tier: EvalTier,
        ) -> brachis_core::error::Result<EvalReport> {
            let score = if proposal.proposed_code.contains("sum(acc)") {
                6.0
            } else {
                10.0
            };
            Ok(EvalReport {
                candidate_id: proposal.id,
                status: EvalStatus::Passed,
                tier,
                primary_score: Some(score),
                measurements: MeasurementTensor {
                    scalar_scores: BTreeMap::from([("combined_score".into(), score)]),
                    ..MeasurementTensor::default()
                },
                evidence: EvalEvidence::default(),
                integrity: Default::default(),
                duration_ms: 2,
                evaluated_at: Utc::now(),
                error_message: None,
            })
        }
    }

    let state = temp_dir("dream-mcp-state");
    let backend: Arc<dyn McpBackend> =
        Arc::new(EngineMcpBackend::new(&state).with_evaluator(Arc::new(ValleyEval)));
    let tasks = EvalTaskCoordinator::new();

    let shared_pool = temp_dir("dream-mcp-shared-pool");
    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "dream-mcp-run",
            "initial_program_path": "seed.py",
            "num_islands": 2,
            "branch_width": 3,
            "refine_steps": 3,
            "baseline_mode": "clean_with_champion_history",
            "shared_trace_pool_dir": shared_pool.display().to_string(),
            "seed_metrics": { "combined_score": 10.0 }
        }),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");

    // 1. Checkout physical branch b1 via MCP `brachis_checkout_branch`.
    let (br_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_checkout_branch",
        json!({
            "run_id": "dream-mcp-run",
            "branch_index": 1,
            "island_id": 1,
            "origin": "new",
            "direction_id": "valley_exploration",
            "baseline_mode": "clean_with_champion_history",
            "reset_to_base": true
        }),
        false,
    )
    .await;
    assert!(!is_err, "checkout_branch failed: {br_val}");
    assert_eq!(br_val["branch_index"], 1);
    let wt_path = PathBuf::from(br_val["worktree_path"].as_str().unwrap());
    assert!(
        wt_path.is_dir(),
        "physical branch worktree must exist on disk"
    );

    // 2. Request a TaskTicket on island 1 and bind `brachis_evaluate` to `ticket_id` + `branch_index`.
    let (task_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_next_task",
        json!({ "run_id": "dream-mcp-run", "island_id": 1 }),
        false,
    )
    .await;
    assert!(!is_err, "next_task failed: {task_val}");
    let ticket_id = task_val["ticket_id"].as_str().unwrap().to_owned();
    let dream_cands = task_val
        .get("dream_candidates")
        .and_then(|v| v.as_array())
        .expect("brachis_next_task must expose dream_candidates when DreamEngine has directions");
    assert!(
        !dream_cands.is_empty() && dream_cands.len() <= 3,
        "dream_candidates must be non-empty and compact (<=3): {dream_cands:?}"
    );
    assert!(
        serde_json::to_string(&task_val).unwrap().len() < 3200,
        "brachis_next_task payload must stay compact: {task_val}"
    );

    let (eval_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_evaluate",
        json!({
            "run_id": "dream-mcp-run",
            "candidate_paths": ["valley.py"],
            "ticket_id": ticket_id,
            "branch_index": 1,
            "paradigm": "valley_exploration",
            "hypothesis": "incubating first draft crossing fitness valley",
            "secondary_parent_ids": []
        }),
        false,
    )
    .await;
    assert!(!is_err, "evaluate failed: {eval_val}");
    assert_eq!(eval_val["valid_measurement"], true);
    assert_eq!(
        eval_val["stepping_stone"], true,
        "incubating draft must be admitted as stepping stone"
    );

    // Crucially: incubating draft must NOT be prematurely guillotined into `dead_ends` (`Refuted`)!
    let (task2_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_next_task",
        json!({ "run_id": "dream-mcp-run", "island_id": 1 }),
        false,
    )
    .await;
    assert!(!is_err);
    let dead_ends = task2_val
        .get("dead_ends")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    assert!(
        !dead_ends
            .iter()
            .any(|d| d["paradigm"] == "valley_exploration"),
        "incubating stepping stone must NOT be guillotined to Refuted: {dead_ends:?}"
    );

    // 3. Invoke `brachis_dream_replay` and verify offline replay comparison payload.
    let (replay_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_dream_replay",
        json!({
            "run_id": "dream-mcp-run",
            "policy": {
                "id": "candidate-pruner",
                "name": "sigmoid_mad_weighted",
                "parameters": { "prune_ratio": 0.75, "min_keep_fraction": 0.25 }
            },
            "archive_current_trace": true
        }),
        false,
    )
    .await;
    assert!(!is_err, "dream_replay failed: {replay_val}");
    assert_eq!(replay_val["candidate_policy_id"], "candidate-pruner");
    assert!(replay_val["n_traces_scored"].as_u64().unwrap() >= 1);

    // 4. `brachis_promote_policy` must enforce S14 zero-secret guard on Rhai scripts.
    let (sec_val, _, sec_err) = invoke(
        &backend,
        &tasks,
        "brachis_promote_policy",
        json!({
            "run_id": "dream-mcp-run",
            "policy": {
                "id": "secret-leak",
                "name": "sigmoid_mad_weighted",
                "rhai_script": "let k = \"sk-1234567890abcdefghijklmnop\"; #{ exploration_coeff: 1.0 }"
            }
        }),
        false,
    )
    .await;
    assert!(
        sec_err,
        "S14 secret guard must reject secret-bearing Rhai policy: {sec_val}"
    );

    // 5. `brachis_probe(mode="decompose", persist_breakdown=true)` on a failing script must refuse to persist!
    let (probe_val, _, probe_err) = invoke(
        &backend,
        &tasks,
        "brachis_probe",
        json!({
            "run_id": "dream-mcp-run",
            "mode": "decompose",
            "target_path": "bad_eval.py",
            "persist_breakdown": true
        }),
        false,
    )
    .await;
    assert!(
        probe_err || probe_val["decompose"]["valid"] == false,
        "invalid failing decompose script must NEVER persist valid phase breakdown: err={probe_err}, val={probe_val}"
    );

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
    let _ = fs::remove_dir_all(&shared_pool);
}

#[tokio::test]
async fn remediation_mcp_tpe_ab_bench_crash_annotations_and_partial_seed() {
    // M14: Tool annotations accurately mark mutating tools read_only=false / idempotent=false.
    let tools = brachis_mcp::tools::list_tools();
    for name in [
        "brachis_next_task",
        "brachis_dream_replay",
        "brachis_submit_observations",
    ] {
        let t = tools
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing tool {name}"));
        let ann = t.annotations.as_ref().expect("annotations");
        assert_eq!(
            ann.read_only_hint,
            Some(false),
            "{name} must have read_only=false"
        );
    }
    let replay_tool = tools
        .iter()
        .find(|t| t.name == "brachis_dream_replay")
        .expect("brachis_dream_replay");
    assert_eq!(
        replay_tool.annotations.as_ref().unwrap().idempotent_hint,
        Some(false),
        "brachis_dream_replay must have idempotent=false"
    );

    let ws = temp_dir("rem-mcp-ws");
    let state = temp_dir("rem-mcp-state");
    fs::write(
        ws.join("tunable.py"),
        "K = 4  # EVOLVE-PARAM(k, low=2, high=16, type=int)\ndef solve(x):\n    return x * K\n",
    )
    .unwrap();
    fs::write(ws.join("ok.py"), "print(1)\n").unwrap();
    fs::write(ws.join("crash.py"), "import sys\nsys.exit(1)\n").unwrap();

    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    // M14: evaluate_seed=false with partial seed_metrics missing custom dim must not crash MAP-Elites.
    let (partial_val, _, partial_err) = invoke(
        &backend,
        &tasks,
        "brachis_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "partial-custom-seed",
            "candidate_paths": ["tunable.py"],
            "feature_dimensions": ["code_kb", "custom_ms"],
            "seed_metrics": { "combined_score": 1.0 },
            "evaluate_seed": false,
            "use_shared_trace_pool": false
        }),
        false,
    )
    .await;
    assert!(
        !partial_err,
        "evaluate_seed=false with partial seed_metrics missing custom dim must not crash: {partial_val}"
    );

    // M3: brachis_next_task(include_tpe=true) populates tpe_suggestion & tpe_trial_id on EVOLVE-PARAM parent.
    let (tpe_init, _, tpe_init_err) = invoke(
        &backend,
        &tasks,
        "brachis_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "tpe-next-task-run",
            "candidate_paths": ["tunable.py"],
            "feature_dimensions": ["complexity"],
            "seed_metrics": { "combined_score": 1.0, "complexity": 1.0 },
            "evaluate_seed": false
        }),
        false,
    )
    .await;
    assert!(!tpe_init_err, "tpe run init failed: {tpe_init}");

    let (task_val, _, task_err) = invoke(
        &backend,
        &tasks,
        "brachis_next_task",
        json!({ "run_id": "tpe-next-task-run", "include_tpe": true }),
        false,
    )
    .await;
    assert!(!task_err, "next_task failed: {task_val}");
    assert!(
        task_val["tpe_suggestion"].is_object(),
        "include_tpe=true must return populated tpe_suggestion: {task_val}"
    );
    assert!(
        task_val["tpe_trial_id"].is_u64(),
        "include_tpe=true must return populated tpe_trial_id: {task_val}"
    );

    // M4: brachis_probe(mode="ab_bench") must REJECT crashing non-zero exit script.
    let (ab_val, _, ab_err) = invoke(
        &backend,
        &tasks,
        "brachis_probe",
        json!({
            "run_id": "tpe-next-task-run",
            "mode": "ab_bench",
            "target_path": "crash.py",
            "compare_path": "ok.py",
            "warmup": 1,
            "repeats": 2,
            "null_repeats": 1
        }),
        false,
    )
    .await;
    assert!(
        ab_err,
        "ab_bench must reject crashing non-zero exit script instead of fabricating speedup: {ab_val}"
    );

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}
