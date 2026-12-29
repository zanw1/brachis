//! `openevolve-mcp` compatibility primitives, real Governor engine integration,
//! Dream-RSI branch/replay/policy tools, and remediation regression tests.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use async_trait::async_trait;
use chrono::Utc;
use common::{invoke, temp_dir};
use evolve_core::model::{
    EvalEvidence, EvalReport, EvalStatus, EvalTier, MeasurementTensor, Proposal, SandboxHandle,
};
use evolve_core::traits::EvalPipeline;
use evolve_mcp::backend::{McpBackend, engine::EngineMcpBackend};
use evolve_mcp::skills_install::{SkillScope, SkillTarget, install_skills};
use evolve_mcp::tasks::EvalTaskCoordinator;
use evolve_mcp::types::{ARTIFACT_SIZE_CAP_BYTES, MAX_HANDOFF_BRIEF_BYTES, estimate_tokens};
use serde_json::json;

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
    let rendered = prop["rendered_prompt"]
        .as_str()
        .expect("rendered_prompt should be populated");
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
    let diff_text =
        "<<<<<<< SEARCH\n    return x + 1\n=======\n    return x + 2\n>>>>>>> REPLACE\n";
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
    let (best, best_links, _) = invoke(
        &backend,
        &tasks,
        "evolve_best",
        json!({ "session_id": sid }),
        false,
    )
    .await;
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
    let (mig1, _, _) = invoke(
        &backend,
        &tasks,
        "evolve_migrate",
        json!({ "session_id": sid }),
        false,
    )
    .await;
    assert_eq!(mig1["migrated"], true);
    assert!(mig1["island_sizes_after"][1].as_u64().unwrap() >= 1);
    let (mig2, _, _) = invoke(
        &backend,
        &tasks,
        "evolve_migrate",
        json!({ "session_id": sid }),
        false,
    )
    .await;
    assert_eq!(mig2["island_sizes_after"], mig1["island_sizes_after"]);

    // evolve_checkpoint -> evolve_close -> evolve_resume
    let (ck, _, _) = invoke(
        &backend,
        &tasks,
        "evolve_checkpoint",
        json!({ "session_id": sid }),
        false,
    )
    .await;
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
    let mcts_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../skills/algo-mcts-ahd/SKILL.md");
    if mcts_path.exists() {
        let mcts_skill = fs::read_to_string(&mcts_path).unwrap();
        assert!(mcts_skill.contains("|children(v)| < floor(max(1, v.visits ^ α))"));
    } else {
        let empty_home = temp_dir("eng-skills-home");
        let empty_proj = temp_dir("eng-skills-proj");
        let rep = install_skills(
            &empty_home,
            &empty_proj,
            SkillTarget::All,
            SkillScope::Global,
            None,
        )
        .unwrap();
        assert_eq!(rep.snippets.len(), 4);
        let _ = fs::remove_dir_all(&empty_home);
        let _ = fs::remove_dir_all(&empty_proj);
    }

    let _ = fs::remove_dir_all(&eng_ckpt);
    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}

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
        ) -> evolve_core::error::Result<EvalReport> {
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
        "evolve_run_init",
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

    // 1. Checkout physical branch b1 via MCP `evolve_checkout_branch`.
    let (br_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_checkout_branch",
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

    // 2. Request a TaskTicket on island 1 and bind `evolve_evaluate` to `ticket_id` + `branch_index`.
    let (task_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_next_task",
        json!({ "run_id": "dream-mcp-run", "island_id": 1 }),
        false,
    )
    .await;
    assert!(!is_err, "next_task failed: {task_val}");
    let ticket_id = task_val["ticket_id"].as_str().unwrap().to_owned();
    let dream_cands = task_val
        .get("dream_candidates")
        .and_then(|v| v.as_array())
        .expect("evolve_next_task must expose dream_candidates when DreamEngine has directions");
    assert!(
        !dream_cands.is_empty() && dream_cands.len() <= 3,
        "dream_candidates must be non-empty and compact (<=3): {dream_cands:?}"
    );
    assert!(
        serde_json::to_string(&task_val).unwrap().len() < 3200,
        "evolve_next_task payload must stay compact: {task_val}"
    );

    let (eval_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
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
        "evolve_next_task",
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

    // 3. Invoke `evolve_dream_replay` and verify offline replay comparison payload.
    let (replay_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "evolve_dream_replay",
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

    // 4. `evolve_promote_policy` must enforce S14 zero-secret guard on Rhai scripts.
    let (sec_val, _, sec_err) = invoke(
        &backend,
        &tasks,
        "evolve_promote_policy",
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

    // 5. `evolve_probe(mode="decompose", persist_breakdown=true)` on a failing script must refuse to persist!
    let (probe_val, _, probe_err) = invoke(
        &backend,
        &tasks,
        "evolve_probe",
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
    let tools = evolve_mcp::tools::list_tools();
    for name in ["evolve_next_task", "evolve_dream_replay", "evolve_propose"] {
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
        .find(|t| t.name == "evolve_dream_replay")
        .expect("evolve_dream_replay");
    assert_eq!(
        replay_tool.annotations.as_ref().unwrap().idempotent_hint,
        Some(false),
        "evolve_dream_replay must have idempotent=false"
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
        "evolve_run_init",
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

    // M3: evolve_next_task(include_tpe=true) populates tpe_suggestion & tpe_trial_id on EVOLVE-PARAM parent.
    let (tpe_init, _, tpe_init_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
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
        "evolve_next_task",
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

    // M4: evolve_probe(mode="ab_bench") must REJECT crashing non-zero exit script.
    let (ab_val, _, ab_err) = invoke(
        &backend,
        &tasks,
        "evolve_probe",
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

#[tokio::test]
async fn remediation_compat_best_excludes_rejected_and_concurrent_async_cancel_isolation() {
    let ws = temp_dir("rem-mcp-conc-ws");
    let state = temp_dir("rem-mcp-conc-state");
    fs::write(ws.join("seed.py"), "def solve(x): return x\n").unwrap();
    fs::write(ws.join("cand_a.py"), "def solve(x): return x + 1\n").unwrap();
    fs::write(ws.join("cand_b.py"), "def solve(x): return x + 2\n").unwrap();
    // Evaluator sleeps longer on cand_a so cancelling job A leaves job B running to completion.
    fs::write(
        ws.join("eval.py"),
        r#"import time
def evaluate(program_path):
    text = open(program_path).read()
    if "+ 1" in text:
        time.sleep(2.0)
        return {"combined_score": 5.0}
    if "+ 2" in text:
        time.sleep(0.35)
        return {"combined_score": 9.0}
    return {"combined_score": 1.0}
"#,
    )
    .unwrap();

    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    // 1. SkyOpt InfoClockEProcess Defer -> SteppingStone reports `accepted: true` in evolve_evaluate.
    let (sky_init, _, sky_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "sky-defer-run",
            "preset": "sky_opt",
            "candidate_paths": ["seed.py"],
            "evaluator_path": "eval.py",
            "sandbox_mode": "trusted_host",
            "exclusive_benchmark": false,
            "evaluate_seed": true
        }),
        false,
    )
    .await;
    assert!(!sky_err, "sky init failed: {sky_init}");

    // Replace seed with modest score=2.5 (delta=+1.5 < Ville threshold at t=1 -> Defer + SteppingStone).
    fs::write(ws.join("modest.py"), "def solve(x): return x + 99\n").unwrap();
    fs::write(
        ws.join("eval_modest.py"),
        r#"def evaluate(program_path):
    text = open(program_path).read()
    return {"combined_score": 2.5 if "+ 99" in text else 1.0}
"#,
    )
    .unwrap();
    let (sky2_init, _, sky2_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "sky-defer-2",
            "preset": "sky_opt",
            "candidate_paths": ["seed.py"],
            "evaluator_path": "eval_modest.py",
            "sandbox_mode": "trusted_host",
            "evaluate_seed": true
        }),
        false,
    )
    .await;
    assert!(!sky2_err, "sky2 init failed: {sky2_init}");
    let (ev_def, _, ev_def_err) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "sky-defer-2",
            "candidate_paths": ["modest.py"],
            "hypothesis": "modest step deferred by e-process"
        }),
        false,
    )
    .await;
    assert!(!ev_def_err, "deferred eval failed: {ev_def}");
    assert_eq!(ev_def["acceptance_state"], "stepping_stone");
    assert_eq!(ev_def["stepping_stone"], true);
    assert_eq!(
        ev_def["accepted"], true,
        "e-process deferred stepping stone must report accepted=true consistently: {ev_def}"
    );

    // 2. Concurrent async_mode=true with exclusive_benchmark=false: canceling job A must NOT disrupt job B.
    let (run_init, _, init_err) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "conc-cancel-run",
            "preset": "hybrid",
            "candidate_paths": ["seed.py"],
            "evaluator_path": "eval.py",
            "sandbox_mode": "trusted_host",
            "exclusive_benchmark": false,
            "evaluate_seed": true
        }),
        false,
    )
    .await;
    assert!(!init_err, "conc init failed: {run_init}");

    let (job_a, _, err_a) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "conc-cancel-run",
            "candidate_paths": ["cand_a.py"],
            "hypothesis": "slow job A to cancel",
            "async_mode": true
        }),
        false,
    )
    .await;
    assert!(!err_a, "submit A failed: {job_a}");
    let job_a_id = job_a["job_id"].as_str().expect("job_a_id").to_owned();

    let (job_b, _, err_b) = invoke(
        &backend,
        &tasks,
        "evolve_evaluate",
        json!({
            "run_id": "conc-cancel-run",
            "candidate_paths": ["cand_b.py"],
            "hypothesis": "fast job B must finish cleanly",
            "async_mode": true
        }),
        false,
    )
    .await;
    assert!(!err_b, "submit B failed: {job_b}");
    let job_b_id = job_b["job_id"].as_str().expect("job_b_id").to_owned();

    // Cancel job A immediately.
    let (cancel_a, _, cancel_err) = invoke(
        &backend,
        &tasks,
        "evolve_eval_poll",
        json!({ "job_id": job_a_id, "cancel": true }),
        false,
    )
    .await;
    assert!(!cancel_err, "cancel A failed: {cancel_a}");
    assert_eq!(cancel_a["status"], "cancelled");

    // Poll job B until terminal and assert it completed cleanly with score=9.0.
    let mut b_final = serde_json::Value::Null;
    for _ in 0..40 {
        let (poll_b, _, pb_err) = invoke(
            &backend,
            &tasks,
            "evolve_eval_poll",
            json!({ "job_id": job_b_id }),
            false,
        )
        .await;
        assert!(!pb_err, "poll B failed: {poll_b}");
        if poll_b["status"] != "working"
            && poll_b["status"] != "running"
            && poll_b["status"] != "queued"
        {
            b_final = poll_b;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert_eq!(
        b_final["status"], "completed",
        "canceling job A must not disrupt job B: {b_final}"
    );
    assert_eq!(b_final["result"]["score"], 9.0);

    // 3. compat_best must NEVER return a Rejected/Failed candidate even with a higher metric.
    let (cinit, _, cerr) = invoke(
        &backend,
        &tasks,
        "evolve_init",
        json!({
            "initial_program_path": ws.join("seed.py").display().to_string(),
            "session_name": "compat-best-filter",
            "feature_dimensions": ["complexity"],
            "seed_metrics": { "combined_score": 2.0, "complexity": 1.0 }
        }),
        false,
    )
    .await;
    assert!(!cerr, "compat init failed: {cinit}");
    let sid = cinit["session_id"].as_str().unwrap().to_owned();
    let (best_before, _, _) = invoke(
        &backend,
        &tasks,
        "evolve_best",
        json!({ "session_id": sid }),
        false,
    )
    .await;
    let seed_cid = best_before["id"].as_str().unwrap().to_owned();

    // Commit a lower-scoring non-improving child (rejected by gate with combined_score=0.5, custom metric=999.0).
    let _ = invoke(
        &backend,
        &tasks,
        "evolve_commit",
        json!({
            "session_id": sid,
            "parent_id": seed_cid,
            "child_code": "def solve(x): return x - 1\n",
            "metrics": { "combined_score": 0.5, "complexity": 1.0, "bogus_metric": 999.0 },
            "change_description": "regressing child rejected by gate"
        }),
        false,
    )
    .await;
    let (best_metric, _, bm_err) = invoke(
        &backend,
        &tasks,
        "evolve_best",
        json!({ "session_id": sid, "metric": "bogus_metric" }),
        false,
    )
    .await;
    assert!(!bm_err);
    assert_eq!(
        best_metric["found"], false,
        "compat_best must not return rejected candidate on custom metric: {best_metric}"
    );

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}

#[tokio::test]
async fn final_signoff_medium8_compat_commit_is_new_best_aligns_with_champion_promote() {
    let (ws, state) = (temp_dir("mcp-med8-ws"), temp_dir("mcp-med8-state"));
    fs::write(ws.join("seed.py"), "def solve(x): return x + 1\n").unwrap();
    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    // Initialize a run with SkyOpt preset (InfoClockEProcess defers small delta=+1.5 to SteppingStone),
    // then exercise `evolve_commit` (compat_commit) against it.
    let (cinit, _, cerr) = invoke(
        &backend,
        &tasks,
        "evolve_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "med8-sky-compat",
            "preset": "sky_opt",
            "initial_program_path": "seed.py",
            "feature_dimensions": ["complexity"],
            "seed_metrics": { "combined_score": 1.0, "complexity": 1.0 }
        }),
        false,
    )
    .await;
    assert!(!cerr, "sky_opt run_init failed: {cinit}");
    let sid = cinit["run_id"].as_str().unwrap().to_owned();
    let seed_cid = cinit["seed_id"].as_str().unwrap().to_owned();

    // Modest improvement (+1.5): admitted into archive as SteppingStone, NOT promoted to Champion!
    let (commit_out, _, commit_err) = invoke(
        &backend,
        &tasks,
        "evolve_commit",
        json!({
            "session_id": sid,
            "parent_id": seed_cid,
            "child_code": "def solve(x): return x + 2\n",
            "metrics": { "combined_score": 2.5, "complexity": 2.0 },
            "change_description": "modest stepping stone deferred by InfoClockEProcess"
        }),
        false,
    )
    .await;
    assert!(!commit_err, "compat commit failed: {commit_out}");
    assert_eq!(commit_out["stored"], true);
    assert_eq!(
        commit_out["is_new_best"], false,
        "compat_commit is_new_best must align with acceptance.champion_promoted (false for e-process deferred stepping stone): {commit_out}"
    );

    // Large improvement (+50.0): crosses Ville threshold -> ChampionPromoted -> is_new_best == true!
    let (champ_out, _, champ_err) = invoke(
        &backend,
        &tasks,
        "evolve_commit",
        json!({
            "session_id": sid,
            "parent_id": seed_cid,
            "child_code": "def solve(x): return x + 50\n",
            "metrics": { "combined_score": 51.0, "complexity": 3.0 },
            "change_description": "large gain crossing Ville threshold"
        }),
        false,
    )
    .await;
    assert!(!champ_err, "compat champion commit failed: {champ_out}");
    assert_eq!(champ_out["stored"], true);
    assert_eq!(
        champ_out["is_new_best"], true,
        "compat_commit must report is_new_best=true when ChampionPromote succeeds: {champ_out}"
    );

    // Verify MEDIUM-4: schema descriptions are populated on public DTO structs.
    let schema = evolve_mcp::types::schema_for_object::<evolve_mcp::types::EvaluateOutput>();
    assert!(
        schema
            .get("description")
            .and_then(|v| v.as_str())
            .is_some_and(|d| !d.trim().is_empty()),
        "EvaluateOutput JSON schema must carry doc description: {schema:?}"
    );

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}
