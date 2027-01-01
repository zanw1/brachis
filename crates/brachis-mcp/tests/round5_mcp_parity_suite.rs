//! Round 5 MCP parity, symlink containment, lease forwarding, skills self-copy safety,
//! local Make.fun `ab_bench` hygiene/paired stats, async schema/SEP-2663 polling,
//! precheck parity, and `ChangeManifest` polarity regression suite.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use brachis_core::eval::paired_ttest;
use brachis_core::governor::PredictedDirection;
use brachis_mcp::backend::{McpBackend, engine::EngineMcpBackend};
use brachis_mcp::skills_install::{SkillScope, SkillTarget, install_skills};
use brachis_mcp::tasks::EvalTaskCoordinator;
use brachis_mcp::tools;
use brachis_mcp::types::*;
use rmcp::model::{CallToolRequestParams, CallToolResponse};
use serde_json::{Value, json};
use uuid::Uuid;

fn temp_dir(prefix: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("evolve-r5-{prefix}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct DirGuard(PathBuf);
impl Drop for DirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn call_params(name: &str, args: Value) -> CallToolRequestParams {
    let mut req = CallToolRequestParams::new(name.to_owned());
    if let Value::Object(map) = args {
        req = req.with_arguments(map);
    }
    req
}

async fn invoke_tool(
    backend: &std::sync::Arc<dyn McpBackend>,
    tasks: &EvalTaskCoordinator,
    name: &str,
    args: Value,
    client_tasks: bool,
) -> (Value, bool) {
    match tools::call_tool(backend, tasks, call_params(name, args), client_tasks)
        .await
        .expect("call_tool transport ok")
    {
        CallToolResponse::Complete(res) => (
            res.structured_content.unwrap_or(Value::Null),
            res.is_error.unwrap_or(false),
        ),
        other => panic!("expected Complete response for {name}, got {other:?}"),
    }
}

fn basic_run_init(ws: &Path, run_name: &str) -> RunInitParams {
    RunInitParams {
        workspace_dir: ws.display().to_string(),
        run_name: Some(run_name.to_owned()),
        candidate_paths: vec!["seed.py".to_owned()],
        sandbox_mode: Some(SandboxModeArg::Local),
        disable_novelty_gate: Some(true),
        evaluate_seed: Some(false),
        ..Default::default()
    }
}

fn base_probe_params(run_id: &str) -> ProbeParams {
    ProbeParams {
        run_id: run_id.to_owned(),
        mode: ProbeModeArg::AbBench,
        target_path: None,
        compare_path: None,
        target_branch_index: None,
        compare_branch_index: None,
        target_candidate_id: None,
        compare_candidate_id: None,
        input_path: None,
        input_dir: None,
        io_protocol: None,
        env: BTreeMap::new(),
        docker_image: None,
        platforms: Vec::new(),
        warmup: None,
        repeats: None,
        null_repeats: None,
        alpha: None,
        timeout_secs: None,
        persist_breakdown: None,
        paradigm: None,
        status: None,
        hypothesis: None,
        evidence_summary: None,
        failure_reason: None,
        baseline_score: None,
        achieved_score: None,
        client_id: None,
        lease_epoch: None,
    }
}

fn base_freeze_params(
    run_id: &str,
    candidate_paths: Vec<String>,
    client_id: &str,
    lease_epoch: Option<u64>,
) -> FreezeProposalParams {
    FreezeProposalParams {
        run_id: run_id.to_owned(),
        request_id: None,
        client_id: Some(client_id.to_owned()),
        lease_epoch,
        expected_revision: None,
        ticket_id: None,
        tpe_trial_id: None,
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: None,
        branch_index: None,
        entrypoint_path: None,
        candidate_files: BTreeMap::new(),
        candidate_paths,
        generated_runtime_entries: Vec::new(),
        build_hash: None,
        protocol_hash: None,
        paradigm: None,
        search_mode: None,
        hypothesis: "escape".to_owned(),
        is_seed: true,
        thought: None,
    }
}

fn write_basic_eval_ws(ws: &Path) {
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x + 1\n").unwrap();
    fs::write(ws.join("cand.py"), "def solve(x):\n    return x * 2 + 1\n").unwrap();
    fs::write(
        ws.join("evaluator.py"),
        "def evaluate(program_path):\n    return {'combined_score': 5.0}\n",
    )
    .unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn symlink_escape_rejected_across_init_freeze_precheck_and_profile_task() {
    use std::os::unix::fs::symlink;

    let root = temp_dir("symlink");
    let _guard = DirGuard(root.clone());
    let ws = root.join("ws");
    let outside = root.join("outside");
    let state = root.join("state");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&outside).unwrap();
    fs::create_dir_all(&state).unwrap();

    fs::write(ws.join("seed.py"), "def solve(x):\n    return x\n").unwrap();
    fs::write(ws.join("cand.py"), "def solve(x):\n    return x + 10\n").unwrap();
    fs::write(
        ws.join("evaluator.py"),
        "def evaluate(program_path):\n    return {'combined_score': 1.0}\n",
    )
    .unwrap();
    fs::write(outside.join("secret.py"), "SECRET = 'nope'\n").unwrap();

    symlink(outside.join("secret.py"), ws.join("link_file.py")).unwrap();
    symlink(&outside, ws.join("link_dir")).unwrap();
    symlink(ws.join("seed.py"), ws.join("in_ws_link.py")).unwrap();

    let backend = EngineMcpBackend::new(&state);

    for bad in ["link_file.py", "link_dir/secret.py", "in_ws_link.py"] {
        let mut init_p = basic_run_init(&ws, "sym-bad");
        init_p.candidate_paths = vec![bad.to_owned()];
        let err = backend.run_init(init_p).await.unwrap_err().to_string();
        assert!(
            err.contains("symlink"),
            "brachis_run_init should reject {bad}: {err}"
        );
    }

    let mut init_ok = basic_run_init(&ws, "sym-ok");
    init_ok.evaluator_path = Some("evaluator.py".to_owned());
    let init = backend.run_init(init_ok).await.expect("valid init");

    for bad in ["link_file.py", "link_dir/secret.py", "in_ws_link.py"] {
        let pre_err = backend
            .precheck(PrecheckParams {
                run_id: init.run_id.clone(),
                candidate_paths: vec![bad.to_owned()],
                ..Default::default()
            })
            .await
            .unwrap_err()
            .to_string();
        assert!(
            pre_err.contains("symlink"),
            "brachis_precheck should reject {bad}: {pre_err}"
        );

        let prof_err = backend
            .profile_task(ProfileTaskParams {
                run_id: init.run_id.clone(),
                candidate_paths: vec![bad.to_owned()],
                ..Default::default()
            })
            .await
            .unwrap_err()
            .to_string();
        assert!(
            prof_err.contains("symlink"),
            "brachis_profile_task should reject {bad}: {prof_err}"
        );
    }

    // Freeze proposal check on external run.
    let mut ext_init = basic_run_init(&ws, "sym-ext");
    ext_init.execution_mode = Some(ExecutionModeArg::External);
    let ext = backend.run_init(ext_init).await.expect("ext init");
    let claim = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: ext.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            client_id: Some("owner".to_owned()),
            ttl_secs: 120,
            ..Default::default()
        })
        .await
        .expect("claim lease");
    let ep = claim.lease_epoch;
    for bad in ["link_file.py", "link_dir/secret.py", "in_ws_link.py"] {
        let frz_err = backend
            .freeze_proposal(base_freeze_params(
                &ext.run_id,
                vec![bad.to_owned()],
                "owner",
                ep,
            ))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            frz_err.contains("symlink"),
            "brachis_freeze_proposal should reject {bad}: {frz_err}"
        );
    }

    // Active unexpired lease on internal run must deny client_id=None on brachis_evaluate.
    let int_claim = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            client_id: Some("alice".to_owned()),
            ttl_secs: 120,
            ..Default::default()
        })
        .await
        .expect("internal claim lease");
    let deny_none = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["seed.py".to_owned()],
            hypothesis: "no client id".to_owned(),
            client_id: None,
            ..Default::default()
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(
        deny_none.contains("write_lease_denied"),
        "expected write_lease_denied for client_id=None, got: {deny_none}"
    );
    let allow_owner = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id,
            candidate_paths: vec!["cand.py".to_owned()],
            hypothesis: "owner eval".to_owned(),
            client_id: Some("alice".to_owned()),
            lease_epoch: int_claim.lease_epoch,
            ..Default::default()
        })
        .await
        .expect("lease owner should evaluate cleanly");
    assert_eq!(allow_owner.score, Some(1.0));
}

#[tokio::test]
async fn external_lease_forwarding_on_supernet_release_ticket_and_dream_replay() {
    let root = temp_dir("lease-fwd");
    let _guard = DirGuard(root.clone());
    let ws = root.join("ws");
    let state = root.join("state");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&state).unwrap();
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x\n").unwrap();
    fs::write(ws.join("cand.py"), "def solve(x):\n    return x + 10\n").unwrap();

    let backend = EngineMcpBackend::new(&state);
    let mut init_p = basic_run_init(&ws, "ext-lease");
    init_p.execution_mode = Some(ExecutionModeArg::External);
    init_p.candidate_paths = Vec::new();
    let init = backend.run_init(init_p).await.expect("init ext");

    let claim = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            client_id: Some("owner-a".to_owned()),
            ttl_secs: 120,
            ..Default::default()
        })
        .await
        .expect("claim lease");
    let ep = claim.lease_epoch.expect("lease epoch");

    let tk = backend
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            island_id: Some(0),
            include_tpe: false,
            client_id: Some("owner-a".to_owned()),
            lease_epoch: Some(ep),
            ..Default::default()
        })
        .await
        .expect("next_task");

    // 1. supernet(release_ticket) enforces lease forwarding.
    let err_none = backend
        .supernet(SupernetToolParams {
            run_id: init.run_id.clone(),
            action: SupernetActionArg::ReleaseTicket,
            slot: None,
            payload: json!({ "ticket_id": tk.ticket_id }),
            client_id: None,
            lease_epoch: None,
            request_id: None,
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err_none.contains("write_lease_denied"),
        "supernet without client_id must fail: {err_none}"
    );

    let err_other = backend
        .supernet(SupernetToolParams {
            run_id: init.run_id.clone(),
            action: SupernetActionArg::ReleaseTicket,
            slot: None,
            payload: json!({ "ticket_id": tk.ticket_id }),
            client_id: Some("intruder".to_owned()),
            lease_epoch: Some(ep),
            request_id: None,
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err_other.contains("write_lease_denied"),
        "supernet with wrong client_id must fail: {err_other}"
    );

    let rel_ok = backend
        .supernet(SupernetToolParams {
            run_id: init.run_id.clone(),
            action: SupernetActionArg::ReleaseTicket,
            slot: None,
            payload: json!({ "ticket_id": tk.ticket_id }),
            client_id: Some("owner-a".to_owned()),
            lease_epoch: Some(ep),
            request_id: Some("req-sup-rel-1".to_owned()),
        })
        .await
        .expect("supernet release_ticket with valid lease");
    assert!(rel_ok.ok);
    let rel_replay = backend
        .supernet(SupernetToolParams {
            run_id: init.run_id.clone(),
            action: SupernetActionArg::ReleaseTicket,
            slot: None,
            payload: json!({ "ticket_id": tk.ticket_id }),
            client_id: Some("owner-a".to_owned()),
            lease_epoch: Some(ep),
            request_id: Some("req-sup-rel-1".to_owned()),
        })
        .await
        .expect("idempotent supernet replay");
    assert_eq!(rel_replay.summary, rel_ok.summary);

    // 2. dream_replay(archive_current_trace=true) enforces lease forwarding.
    let policy = DreamPolicyInput {
        id: "cand-pol".to_owned(),
        name: Some("test_policy".to_owned()),
        exploration_coeff: Some(0.5),
        rhai_script: None,
        operator_weights: BTreeMap::new(),
        parameters: BTreeMap::new(),
    };
    let dr_none = backend
        .dream_replay(DreamReplayParams {
            run_id: init.run_id.clone(),
            policy: policy.clone(),
            include_shared_pool: false,
            archive_current_trace: true,
            client_id: None,
            lease_epoch: None,
            request_id: None,
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(
        dr_none.contains("write_lease_denied"),
        "dream_replay without client_id must fail: {dr_none}"
    );

    let dr_other = backend
        .dream_replay(DreamReplayParams {
            run_id: init.run_id.clone(),
            policy: policy.clone(),
            include_shared_pool: false,
            archive_current_trace: true,
            client_id: Some("intruder".to_owned()),
            lease_epoch: Some(ep),
            request_id: None,
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(
        dr_other.contains("write_lease_denied"),
        "dream_replay with wrong client_id must fail: {dr_other}"
    );

    let dr_ok = backend
        .dream_replay(DreamReplayParams {
            run_id: init.run_id.clone(),
            policy: policy.clone(),
            include_shared_pool: false,
            archive_current_trace: true,
            client_id: Some("owner-a".to_owned()),
            lease_epoch: Some(ep),
            request_id: Some("req-dream-1".to_owned()),
        })
        .await
        .expect("dream_replay with valid lease");
    let dr_replay = backend
        .dream_replay(DreamReplayParams {
            run_id: init.run_id,
            policy,
            include_shared_pool: false,
            archive_current_trace: true,
            client_id: Some("owner-a".to_owned()),
            lease_epoch: Some(ep),
            request_id: Some("req-dream-1".to_owned()),
        })
        .await
        .expect("idempotent dream_replay replay");
    assert_eq!(dr_replay.candidate_policy_id, dr_ok.candidate_policy_id);
}

#[cfg(unix)]
#[test]
fn install_skills_same_inode_symlink_does_not_truncate_skill_md() {
    use std::os::unix::fs::symlink;

    let root = temp_dir("skills-sym");
    let _guard = DirGuard(root.clone());

    // Case A: copy from source_dir where target skill dirs symlink to source skill dir.
    let home_a = root.join("home_a");
    let proj_a = root.join("proj_a");
    let src_dir = root.join("src_skills");
    let src_skill = src_dir.join("brachis-mcp");
    fs::create_dir_all(&src_skill).unwrap();
    let expected = b"# brachis-mcp skill content preserved across same-inode copy\n";
    fs::write(src_skill.join("SKILL.md"), expected).unwrap();
    fs::create_dir_all(home_a.join(".claude/skills")).unwrap();
    fs::create_dir_all(home_a.join(".agents/skills")).unwrap();
    symlink(&src_skill, home_a.join(".claude/skills/brachis-mcp")).unwrap();
    symlink(&src_skill, home_a.join(".agents/skills/brachis-mcp")).unwrap();

    let rep_a = install_skills(
        &home_a,
        &proj_a,
        SkillTarget::All,
        SkillScope::Global,
        Some(&src_dir),
    )
    .expect("install_skills copy with symlinks");
    assert_eq!(
        fs::read(src_skill.join("SKILL.md")).unwrap(),
        expected,
        "SKILL.md must never be truncated to 0 bytes on same-inode copy"
    );
    let merged = rep_a
        .targets
        .iter()
        .find(|t| t.clients.contains(&"claude".to_owned()))
        .expect("merged claude/codex/cursor target");
    assert!(merged.clients.contains(&"codex".to_owned()));
    assert!(merged.clients.contains(&"cursor".to_owned()));

    // Case B: embedded install where ~/.claude/skills/brachis-mcp symlinks to ~/.agents/skills/brachis-mcp.
    let home_b = root.join("home_b");
    let proj_b = root.join("proj_b");
    let agents_skill = home_b.join(".agents/skills/brachis-mcp");
    fs::create_dir_all(&agents_skill).unwrap();
    fs::create_dir_all(home_b.join(".claude/skills")).unwrap();
    symlink(&agents_skill, home_b.join(".claude/skills/brachis-mcp")).unwrap();

    let rep_b = install_skills(&home_b, &proj_b, SkillTarget::All, SkillScope::Global, None)
        .expect("embedded install_skills with symlink alias");
    let merged_b = rep_b
        .targets
        .iter()
        .find(|t| t.clients.contains(&"claude".to_owned()))
        .expect("merged target");
    assert!(merged_b.clients.contains(&"codex".to_owned()));
    assert!(merged_b.clients.contains(&"cursor".to_owned()));
    let skill_md = agents_skill.join("SKILL.md");
    assert!(
        skill_md.is_file() && fs::metadata(&skill_md).unwrap().len() > 0,
        "embedded SKILL.md must be non-empty"
    );
}

#[tokio::test]
async fn local_makefun_ab_bench_clears_output_dir_hashes_raw_bytes_and_defaults_paired_six() {
    let root = temp_dir("ab-bench");
    let _guard = DirGuard(root.clone());
    let ws = root.join("ws");
    let state = root.join("state");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&state).unwrap();
    fs::write(ws.join("seed.py"), "print('seed')\n").unwrap();

    // 1. target writes nothing; compare writes output file. Must detect parity_ok == false and default repeats == 6.
    fs::write(ws.join("empty_target.py"), "pass\n").unwrap();
    fs::write(
        ws.join("file_compare.py"),
        "import os, pathlib\npathlib.Path(os.environ['MAKEFUN_OUTPUT_DIR'], 'out.bin').write_bytes(b'ok')\n",
    )
    .unwrap();
    // 2. raw non-UTF-8 byte mismatch in MAKEFUN_OUTPUT_DIR: b"\xff\x01" vs b"\xfe\x01".
    fs::write(
        ws.join("bytes_ff.py"),
        "import os, pathlib\npathlib.Path(os.environ['MAKEFUN_OUTPUT_DIR'], 'out.bin').write_bytes(b'\\xff\\x01')\n",
    )
    .unwrap();
    fs::write(
        ws.join("bytes_fe.py"),
        "import os, pathlib\npathlib.Path(os.environ['MAKEFUN_OUTPUT_DIR'], 'out.bin').write_bytes(b'\\xfe\\x01')\n",
    )
    .unwrap();
    // 3. matching non-UTF-8 bytes with different speeds for paired test verification.
    fs::write(
        ws.join("bytes_ff_slow.py"),
        "import os, pathlib\n_ = sum(range(250000))\npathlib.Path(os.environ['MAKEFUN_OUTPUT_DIR'], 'out.bin').write_bytes(b'\\xff\\x01')\n",
    )
    .unwrap();
    // 4. raw non-UTF-8 stdout mismatch (non-Make.fun mode).
    fs::write(
        ws.join("stdout_ff.py"),
        "import sys\nsys.stdout.buffer.write(b'\\xff')\n",
    )
    .unwrap();
    fs::write(
        ws.join("stdout_fe.py"),
        "import sys\nsys.stdout.buffer.write(b'\\xfe')\n",
    )
    .unwrap();

    let backend = EngineMcpBackend::new(&state);
    let init = backend
        .run_init(basic_run_init(&ws, "ab-hygiene"))
        .await
        .expect("init");

    let empty_vs_file = backend
        .probe(ProbeParams {
            target_path: Some("empty_target.py".to_owned()),
            compare_path: Some("file_compare.py".to_owned()),
            io_protocol: Some(ProbeIoProtocolArg::MakefunDir),
            warmup: Some(1),
            repeats: None,
            null_repeats: Some(1),
            ..base_probe_params(&init.run_id)
        })
        .await
        .expect("empty vs file ab_bench")
        .ab_bench
        .expect("ab_bench stats");
    assert_eq!(empty_vs_file.repeats, 6, "default repeats must be 6");
    assert_eq!(empty_vs_file.output_parity_ok, Some(false));

    let raw_dir_diff = backend
        .probe(ProbeParams {
            target_path: Some("bytes_ff.py".to_owned()),
            compare_path: Some("bytes_fe.py".to_owned()),
            io_protocol: Some(ProbeIoProtocolArg::MakefunDir),
            warmup: Some(0),
            repeats: Some(2),
            null_repeats: Some(0),
            ..base_probe_params(&init.run_id)
        })
        .await
        .expect("raw dir diff")
        .ab_bench
        .expect("stats");
    assert_eq!(
        raw_dir_diff.output_parity_ok,
        Some(false),
        "0xff vs 0xfe in MAKEFUN_OUTPUT_DIR must hash raw bytes and mismatch"
    );

    let raw_stdout_diff = backend
        .probe(ProbeParams {
            target_path: Some("stdout_ff.py".to_owned()),
            compare_path: Some("stdout_fe.py".to_owned()),
            io_protocol: Some(ProbeIoProtocolArg::Argv),
            warmup: Some(0),
            repeats: Some(2),
            null_repeats: Some(0),
            ..base_probe_params(&init.run_id)
        })
        .await
        .expect("raw stdout diff")
        .ab_bench
        .expect("stats");
    assert_eq!(
        raw_stdout_diff.output_parity_ok,
        Some(false),
        "0xff vs 0xfe on stdout must hash raw bytes and mismatch"
    );

    let paired_match = backend
        .probe(ProbeParams {
            target_path: Some("bytes_ff.py".to_owned()),
            compare_path: Some("bytes_ff_slow.py".to_owned()),
            io_protocol: Some(ProbeIoProtocolArg::MakefunDir),
            warmup: Some(0),
            repeats: None,
            null_repeats: Some(0),
            ..base_probe_params(&init.run_id)
        })
        .await
        .expect("paired match")
        .ab_bench
        .expect("stats");
    assert_eq!(paired_match.repeats, 6);
    assert_eq!(paired_match.output_parity_ok, Some(true));
    let expected_pt = paired_ttest(
        &paired_match.target_samples_ms,
        &paired_match.compare_samples_ms,
        0.05,
        false,
        false,
    )
    .expect("paired t-test result");
    let expected_p = (expected_pt.p_value * 1_000_000.0).round() / 1_000_000.0;
    assert_eq!(
        paired_match.p_value,
        Some(expected_p),
        "ab_bench must report paired_ttest p_value"
    );
}

#[tokio::test]
async fn evaluate_output_schema_validates_sync_and_queued_outputs_and_sep2663_poll() {
    let eval_tool = tools::get_tool("brachis_evaluate").expect("brachis_evaluate tool");
    let schema = Value::Object(
        eval_tool
            .output_schema
            .as_deref()
            .expect("outputSchema")
            .clone(),
    );
    assert_eq!(schema["type"], "object");
    let props = schema["properties"].as_object().expect("properties");
    let any_of = schema["anyOf"].as_array().expect("anyOf");
    assert_eq!(any_of.len(), 2);

    let queued_json = serde_json::to_value(EvaluateQueuedOutput {
        run_id: "r1".to_owned(),
        job_id: "j1".to_owned(),
        status: "working".to_owned(),
        poll_tool: "brachis_eval_poll".to_owned(),
    })
    .unwrap();
    let sync_required: Vec<String> = any_of[0]["required"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    let queued_required: Vec<String> = any_of[1]["required"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        queued_required,
        vec!["run_id", "job_id", "status", "poll_tool"]
    );
    for key in sync_required.iter().chain(queued_required.iter()) {
        assert!(
            props.contains_key(key),
            "merged properties missing required key {key}"
        );
    }
    let queued_obj = queued_json.as_object().unwrap();
    assert!(queued_required.iter().all(|k| queued_obj.contains_key(k)));

    // Verify eqsat tool description clarification.
    let eq_desc = tools::get_tool("brachis_eqsat_optimize")
        .expect("eqsat tool")
        .description
        .unwrap();
    assert!(eq_desc.contains("run_id"));
    assert!(eq_desc.contains("word_popcnt"));
    assert!(eq_desc.contains("(popcnt x)"));

    // Verify SEP-2663 task_id polling through brachis_eval_poll returns completed EvaluateOutput.
    let root = temp_dir("sep2663-poll");
    let _guard = DirGuard(root.clone());
    let ws = root.join("ws");
    let state = root.join("state");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&state).unwrap();
    write_basic_eval_ws(&ws);

    let backend: std::sync::Arc<dyn McpBackend> =
        std::sync::Arc::new(EngineMcpBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();
    let mut init_p = basic_run_init(&ws, "sep-poll");
    init_p.evaluator_path = Some("evaluator.py".to_owned());
    let (init_val, is_err) = invoke_tool(
        &backend,
        &tasks,
        "brachis_run_init",
        serde_json::to_value(init_p).unwrap(),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");
    let run_id = init_val["run_id"].as_str().unwrap().to_owned();

    let resp = tools::call_tool(
        &backend,
        &tasks,
        call_params(
            "brachis_evaluate",
            json!({
                "run_id": run_id,
                "candidate_paths": ["cand.py"],
                "hypothesis": "sep2663 poll parity",
                "async_mode": true
            }),
        ),
        true,
    )
    .await
    .unwrap();
    let task_id = match resp {
        CallToolResponse::Task(created) => created.task.task_id,
        other => panic!("expected Task response, got {other:?}"),
    };

    let deadline = Instant::now() + Duration::from_secs(5);
    let polled = loop {
        let (val, is_err) = invoke_tool(
            &backend,
            &tasks,
            "brachis_eval_poll",
            json!({ "job_id": task_id }),
            true,
        )
        .await;
        assert!(!is_err, "poll error: {val}");
        if val["status"] == "completed" {
            break val;
        }
        assert!(Instant::now() < deadline, "SEP-2663 poll timed out: {val}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    let res_obj = &polled["result"];
    assert_eq!(res_obj["score"], 5.0);
    let res_map = res_obj.as_object().expect("EvaluateOutput object");
    assert!(
        sync_required.iter().all(|k| res_map.contains_key(k)),
        "completed EvaluateOutput must satisfy sync required keys"
    );

    // Check StatusOutput.best_candidate_id and NextTaskOutput.gap_ratio_eta.
    let (prof, p_err) = invoke_tool(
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
    assert!(!p_err, "profile failed: {prof}");

    let (st, s_err) = invoke_tool(
        &backend,
        &tasks,
        "brachis_status",
        json!({ "run_id": run_id }),
        false,
    )
    .await;
    assert!(!s_err, "status failed: {st}");
    assert_eq!(
        st["best_candidate_id"].as_str(),
        st["best"]["id"].as_str(),
        "StatusOutput.best_candidate_id must match best.id"
    );
    let (nt, n_err) = invoke_tool(
        &backend,
        &tasks,
        "brachis_next_task",
        json!({ "run_id": run_id }),
        false,
    )
    .await;
    assert!(!n_err, "next_task failed: {nt}");
    assert_eq!(nt["gap_ratio_eta"], 4.0);
}

#[tokio::test]
async fn precheck_rejects_unmaterialized_branch_and_forwards_ticket_mode_and_structural_flag() {
    let root = temp_dir("precheck-parity");
    let _guard = DirGuard(root.clone());
    let ws = root.join("ws");
    let state = root.join("state");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&state).unwrap();
    write_basic_eval_ws(&ws);

    let backend = EngineMcpBackend::new(&state);
    let mut init_p = basic_run_init(&ws, "pre-parity");
    init_p.evaluator_path = Some("evaluator.py".to_owned());
    let init = backend.run_init(init_p).await.expect("init");

    let unmat = backend
        .precheck(PrecheckParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["seed.py".to_owned()],
            branch_index: Some(3),
            ..Default::default()
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(
        unmat.contains("not checked out") && unmat.contains("brachis_checkout_branch"),
        "expected explicit unmaterialized branch error, got: {unmat}"
    );

    let bad_mode = backend
        .precheck(PrecheckParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["seed.py".to_owned()],
            search_mode: Some("bogus_mode".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(
        bad_mode.contains("invalid search_mode"),
        "expected invalid search_mode error, got: {bad_mode}"
    );

    // Evaluate distinct cand.py so parent exists in archive, then edit only a literal and test require_structural_change=true.
    let seed_eval = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["cand.py".to_owned()],
            hypothesis: "baseline".to_owned(),
            ..Default::default()
        })
        .await
        .expect("baseline eval");
    assert_eq!(seed_eval.score, Some(5.0), "baseline eval must pass");
    fs::write(ws.join("cand.py"), "def solve(x):\n    return x * 2 + 2\n").unwrap();
    let tk = backend
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            island_id: Some(0),
            include_tpe: false,
            ..Default::default()
        })
        .await
        .expect("next_task");

    let pre = backend
        .precheck(PrecheckParams {
            run_id: init.run_id,
            candidate_paths: vec!["cand.py".to_owned()],
            parent_id: Some(seed_eval.candidate_id),
            ticket_id: Some(tk.ticket_id),
            search_mode: Some("architectural_pivot".to_owned()),
            require_structural_change: Some(true),
            ..Default::default()
        })
        .await
        .expect("precheck with forwarded flags");
    assert!(
        !pre.ok && !pre.budget_burned,
        "literal-only edit with require_structural_change=true must reject at zero cost: {pre:?}"
    );
}

#[test]
fn change_manifest_polarity_defaults_and_rejects_unknown_direction() {
    let mk = |metric: &str, dir: Option<&str>| ChangeManifestInput {
        target_phase_or_cluster: "solve".to_owned(),
        predicted_metric: metric.to_owned(),
        predicted_direction: dir.map(str::to_owned),
        min_expected_delta_pct: 5.0,
        causal_mechanism: "hoist invariant".to_owned(),
    };

    assert_eq!(
        mk("combined_score", None)
            .into_core_with_polarity(true)
            .unwrap()
            .predicted_direction,
        PredictedDirection::Increase
    );
    assert_eq!(
        mk("combined_score", None)
            .into_core_with_polarity(false)
            .unwrap()
            .predicted_direction,
        PredictedDirection::Decrease
    );
    assert_eq!(
        mk("solve_ms", None)
            .into_core_with_polarity(true)
            .unwrap()
            .predicted_direction,
        PredictedDirection::Decrease
    );
    assert_eq!(
        mk("page_minflt", Some("improve"))
            .into_core_with_polarity(true)
            .unwrap()
            .predicted_direction,
        PredictedDirection::Decrease
    );
    assert_eq!(
        mk("throughput", Some("maximize"))
            .into_core_with_polarity(false)
            .unwrap()
            .predicted_direction,
        PredictedDirection::Increase
    );
    assert_eq!(
        mk("throughput", Some("minimize"))
            .into_core_with_polarity(true)
            .unwrap()
            .predicted_direction,
        PredictedDirection::Decrease
    );
    let err = mk("combined_score", Some("sideways"))
        .into_core_with_polarity(true)
        .unwrap_err();
    assert!(
        err.contains("sideways"),
        "expected explicit error for invalid direction, got: {err}"
    );
}

#[tokio::test]
async fn round6_run_init_hardens_docker_options_mounts_sockets_and_env() {
    let ws = temp_dir("r6-init-ws");
    let state = temp_dir("r6-init-state");
    let outside = temp_dir("r6-init-outside");
    let _g = (
        DirGuard(ws.clone()),
        DirGuard(state.clone()),
        DirGuard(outside.clone()),
    );
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x\n").unwrap();
    let regular_sock = ws.join("not_a_socket.txt");
    fs::write(&regular_sock, "plain file").unwrap();
    #[cfg(unix)]
    {
        fs::write(outside.join("secret.txt"), "nope").unwrap();
        std::os::unix::fs::symlink(outside.join("secret.txt"), ws.join("escape_link")).unwrap();
    }

    let backend = EngineMcpBackend::new(&state);

    let mut bad_mount = basic_run_init(&ws, "bad-mount");
    bad_mount.docker_extra_mounts = vec!["/:/host:rw".to_owned()];
    assert!(
        backend.run_init(bad_mount).await.is_err(),
        "rw root mount must be rejected"
    );

    #[cfg(unix)]
    {
        let mut bad_sym_mount = basic_run_init(&ws, "bad-sym-mount");
        bad_sym_mount.docker_extra_mounts = vec!["escape_link:/mnt/data:ro".to_owned()];
        assert!(
            backend.run_init(bad_sym_mount).await.is_err(),
            "escaping symlink mount must be rejected"
        );
    }

    let mut bad_sock = basic_run_init(&ws, "bad-sock");
    bad_sock.allow_unix_sockets = vec![regular_sock.display().to_string()];
    assert!(
        backend.run_init(bad_sock).await.is_err(),
        "regular file in allow_unix_sockets must be rejected"
    );

    let mut bad_env = basic_run_init(&ws, "bad-env");
    bad_env.docker_env = BTreeMap::from([("LD_PRELOAD".to_owned(), "/tmp/x.so".to_owned())]);
    let err = backend.run_init(bad_env).await.unwrap_err().to_string();
    assert!(
        err.contains("LD_PRELOAD"),
        "expected LD_PRELOAD rejection, got: {err}"
    );

    let mut bad_img = basic_run_init(&ws, "bad-img");
    bad_img.docker_image = Some("--privileged".to_owned());
    assert!(
        backend.run_init(bad_img).await.is_err(),
        "flag-injected docker_image must be rejected"
    );

    let mut bad_plat = basic_run_init(&ws, "bad-plat");
    bad_plat.docker_platform = Some("--network=host".to_owned());
    assert!(
        backend.run_init(bad_plat).await.is_err(),
        "flag-injected docker_platform must be rejected"
    );

    fs::write(
        ws.join("brachis.toml"),
        "[evaluator]\ndocker_env = { LD_PRELOAD = \"/tmp/evil.so\" }\n",
    )
    .unwrap();
    let toml_err = backend
        .run_init(basic_run_init(&ws, "bad-toml-env"))
        .await
        .unwrap_err()
        .to_string();
    assert!(
        toml_err.contains("LD_PRELOAD"),
        "brachis.toml docker_env must also be validated, got: {toml_err}"
    );
}

#[tokio::test]
async fn round6_probe_does_not_inherit_docker_env_on_host() {
    let ws = temp_dir("r6-probe-env-ws");
    let state = temp_dir("r6-probe-env-state");
    let _g = (DirGuard(ws.clone()), DirGuard(state.clone()));
    fs::write(
        ws.join("seed.py"),
        "import os, sys\nval = os.environ.get('LEAKED_DOCKER_ENV', '')\nsys.stdout.write(val if val else 'clean')\n",
    )
    .unwrap();
    fs::write(ws.join("cmp.py"), "import sys\nsys.stdout.write('clean')\n").unwrap();

    let backend = EngineMcpBackend::new(&state);
    let mut init_req = basic_run_init(&ws, "no-docker-env-leak");
    init_req.docker_env =
        BTreeMap::from([("LEAKED_DOCKER_ENV".to_owned(), "secret_token".to_owned())]);
    let init = backend.run_init(init_req).await.expect("run_init");

    let ab = backend
        .probe(ProbeParams {
            target_path: Some("seed.py".to_owned()),
            compare_path: Some("cmp.py".to_owned()),
            warmup: Some(0),
            repeats: Some(1),
            null_repeats: Some(0),
            ..base_probe_params(&init.run_id)
        })
        .await
        .expect("probe ab_bench")
        .ab_bench
        .expect("ab_bench stats");
    assert_eq!(
        ab.output_parity_ok,
        Some(true),
        "host probe must not inherit docker_env (seed output must match 'clean')"
    );
}

#[tokio::test]
async fn round6_evaluate_contains_external_runtime_dir_and_quarantines_suspects() {
    let ws = temp_dir("r6-eval-ws");
    let state = temp_dir("r6-eval-state");
    let outside = temp_dir("r6-eval-outside");
    let _g = (
        DirGuard(ws.clone()),
        DirGuard(state.clone()),
        DirGuard(outside.clone()),
    );
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x\n").unwrap();
    fs::write(outside.join("extra.txt"), "outside").unwrap();
    fs::write(
        ws.join("eval.py"),
        "import json\nprint(json.dumps({'status':'passed','score':5.0,'metrics':{'combined_score':5.0}}))\n",
    )
    .unwrap();

    let backend = EngineMcpBackend::new(&state);
    let mut req = basic_run_init(&ws, "eval-containment");
    req.evaluator_path = Some("eval.py".to_owned());
    req.evaluate_seed = Some(false);
    let init = backend.run_init(req).await.expect("run_init");

    let esc_err = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["seed.py".to_owned()],
            hypothesis: "escape runtime dir".to_owned(),
            external_runtime_dir: Some(outside.display().to_string()),
            ..Default::default()
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(
        esc_err.contains("escapes") || esc_err.contains("external_runtime_dir"),
        "out-of-workspace external_runtime_dir must be rejected, got: {esc_err}"
    );

    let seed_id = init.seed_id.expect("seed_id");
    backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReviewMeasurement,
            action: Some(ReviewActionArg::MarkSuspect),
            candidate_id: Some(seed_id),
            reason: Some("suspected noise spike".to_owned()),
            ..Default::default()
        })
        .await
        .expect("mark suspect");

    let q_err = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id,
            candidate_paths: vec!["seed.py".to_owned()],
            hypothesis: "blocked while suspect".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(
        q_err.contains("suspect_measurement_quarantine"),
        "expected suspect quarantine error, got: {q_err}"
    );
}

#[tokio::test]
async fn round6_mutating_tools_enforce_exclusive_write_lease() {
    let ws = temp_dir("r6-lease-ws");
    let state = temp_dir("r6-lease-state");
    let _g = (DirGuard(ws.clone()), DirGuard(state.clone()));
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x\n").unwrap();

    let backend = EngineMcpBackend::new(&state);
    let init = backend
        .run_init(basic_run_init(&ws, "lease-enforce"))
        .await
        .expect("run_init");
    let claim = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            client_id: Some("owner".to_owned()),
            ttl_secs: 120,
            ..Default::default()
        })
        .await
        .expect("claim lease");
    let epoch = claim.lease_epoch.expect("lease_epoch");

    assert!(
        backend
            .profile_task(ProfileTaskParams {
                run_id: init.run_id.clone(),
                problem_keywords: vec!["dp".to_owned()],
                ..Default::default()
            })
            .await
            .is_err(),
        "profile_task must fail without lease owner"
    );
    assert!(
        backend
            .submit_observations(SubmitObservationsParams {
                run_id: init.run_id.clone(),
                observations: vec![ObservationInput {
                    id: "o1".to_owned(),
                    statement: "obs".to_owned(),
                    algebraic_basis: "dp".to_owned(),
                }],
                max_sketches: 2,
                client_id: Some("intruder".to_owned()),
                lease_epoch: Some(epoch),
            })
            .await
            .is_err(),
        "submit_observations must fail for wrong client_id"
    );
    assert!(
        backend
            .portfolio_dispatch(PortfolioDispatchParams {
                run_id: init.run_id.clone(),
                members: vec![PortfolioMemberInput {
                    candidate_id: "m1".to_owned(),
                    label: None,
                    per_instance_cost_ms: BTreeMap::from([("i1".to_owned(), 10.0)]),
                    per_task_scores: BTreeMap::new(),
                }],
                instance_features: BTreeMap::new(),
                feature_cost_ms: BTreeMap::new(),
                compile_tax_per_extra_member_ms: None,
                max_depth: None,
                lambda_leaf: None,
                min_leaf_support: None,
                target_lang: DispatchTargetLangArg::Python,
                emit_to_branch: None,
                emit_filename: None,
                include_archive_members: false,
                client_id: None,
                lease_epoch: None,
            })
            .await
            .is_err(),
        "portfolio_dispatch must fail without lease owner"
    );
    assert!(
        backend
            .adversarial_cegis(AdversarialCegisParams {
                run_id: init.run_id.clone(),
                candidate_id: None,
                branch_index: None,
                target_path: Some("seed.py".to_owned()),
                seed_candidate_id: None,
                seed_path: Some("seed.py".to_owned()),
                inputs: vec!["1\n".to_owned()],
                input_files: Vec::new(),
                generator_path: None,
                generator_args: Vec::new(),
                hard_timeout_secs: 2,
                anytime_mult: 2.0,
                max_shrink_evals: 4,
                preserve_exact_failure_kind: true,
                io_protocol: None,
                env: BTreeMap::new(),
                python_bin: None,
                complexity_fuzz: false,
                client_id: Some("intruder".to_owned()),
                lease_epoch: None,
                ..Default::default()
            })
            .await
            .is_err(),
        "adversarial_cegis must fail for wrong client_id"
    );
    assert!(
        backend
            .extract_primitives(ExtractPrimitivesParams {
                run_id: init.run_id.clone(),
                ..Default::default()
            })
            .await
            .is_err(),
        "extract_primitives must fail without lease owner"
    );
    assert!(
        backend
            .probe(ProbeParams {
                mode: ProbeModeArg::Decompose,
                target_path: Some("seed.py".to_owned()),
                persist_breakdown: Some(true),
                repeats: Some(1),
                ..base_probe_params(&init.run_id)
            })
            .await
            .is_err(),
        "probe(persist_breakdown=true) must fail without lease owner"
    );
    assert!(
        backend
            .probe(ProbeParams {
                mode: ProbeModeArg::Decompose,
                target_path: Some("seed.py".to_owned()),
                persist_breakdown: Some(false),
                repeats: Some(1),
                ..base_probe_params(&init.run_id)
            })
            .await
            .is_ok(),
        "read-only probe(persist_breakdown=false) must succeed without lease"
    );
    assert!(
        backend
            .profile_task(ProfileTaskParams {
                run_id: init.run_id,
                problem_keywords: vec!["dp".to_owned()],
                client_id: Some("owner".to_owned()),
                lease_epoch: Some(epoch),
                ..Default::default()
            })
            .await
            .is_ok(),
        "lease owner must be allowed to call profile_task"
    );
}

#[tokio::test]
async fn round6_portfolio_dispatch_applies_archive_compile_tax_ms() {
    struct TaxEval;
    #[async_trait::async_trait]
    impl brachis_core::traits::EvalPipeline for TaxEval {
        async fn evaluate(
            &self,
            proposal: &brachis_core::model::Proposal,
            _sandbox: &brachis_core::model::SandboxHandle,
            tier: brachis_core::model::EvalTier,
        ) -> brachis_core::Result<brachis_core::model::EvalReport> {
            Ok(brachis_core::model::EvalReport {
                candidate_id: proposal.id,
                status: brachis_core::model::EvalStatus::Passed,
                tier,
                primary_score: Some(6.0),
                measurements: brachis_core::model::MeasurementTensor {
                    scalar_scores: BTreeMap::from([("combined_score".to_owned(), 6.0)]),
                    compile_tax_ms: Some(500.0),
                    ..Default::default()
                },
                evidence: Default::default(),
                integrity: Default::default(),
                duration_ms: 5,
                evaluated_at: chrono::Utc::now(),
                error_message: None,
            })
        }
    }

    let ws = temp_dir("r6-pf-tax-ws");
    let state = temp_dir("r6-pf-tax-state");
    let _g = (DirGuard(ws.clone()), DirGuard(state.clone()));
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x\n").unwrap();

    let backend = EngineMcpBackend::new(&state).with_evaluator(std::sync::Arc::new(TaxEval));
    let mut req = basic_run_init(&ws, "pf-tax");
    req.evaluate_seed = Some(true);
    let init = backend.run_init(req).await.expect("run_init");
    assert!(init.seed_evaluated, "seed must be evaluated by TaxEval");

    let mut feats = BTreeMap::new();
    let mut small = BTreeMap::new();
    let mut large = BTreeMap::new();
    for i in 0..8 {
        let key = format!("inst_{i}");
        feats.insert(key.clone(), BTreeMap::from([("n".to_owned(), i as f64)]));
        small.insert(key.clone(), if i < 4 { 1.0 } else { 5.0 });
        large.insert(key, if i < 4 { 5.0 } else { 1.0 });
    }
    let out = backend
        .portfolio_dispatch(PortfolioDispatchParams {
            run_id: init.run_id,
            members: vec![
                PortfolioMemberInput {
                    candidate_id: "small".to_owned(),
                    label: None,
                    per_instance_cost_ms: small,
                    per_task_scores: BTreeMap::new(),
                },
                PortfolioMemberInput {
                    candidate_id: "large".to_owned(),
                    label: None,
                    per_instance_cost_ms: large,
                    per_task_scores: BTreeMap::new(),
                },
            ],
            instance_features: feats,
            feature_cost_ms: BTreeMap::new(),
            compile_tax_per_extra_member_ms: None,
            max_depth: Some(2),
            lambda_leaf: Some(0.01),
            min_leaf_support: Some(2),
            target_lang: DispatchTargetLangArg::Python,
            emit_to_branch: None,
            emit_filename: None,
            include_archive_members: true,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("portfolio_dispatch");
    assert_eq!(out.compile_tax_ms, Some(500.0));
    if let Some(af) = out.autofolio_loocv {
        assert!(
            !af.selected_as_emitter,
            "autofolio must not select multi-member split under 500ms compile tax: {af:?}"
        );
    }
    assert!(
        !out.passes_anti_overfit_cv,
        "huge 500ms archive compile_tax_ms must block splitting for only 16ms VBS gain"
    );
}

#[tokio::test]
async fn round6_toml_default_max_code_len_replay_resume_list_and_status() {
    let ws = temp_dir("r6-misc-ws");
    let state = temp_dir("r6-misc-state");
    let _g = (DirGuard(ws.clone()), DirGuard(state.clone()));
    fs::write(ws.join("seed.py"), "def solve(x):\n    return x\n").unwrap();
    fs::write(
        ws.join("brachis.toml"),
        "max_iterations = 50\n[database]\nnum_islands = 2\n",
    )
    .unwrap();

    let backend = EngineMcpBackend::new(&state);
    let mut init_req = basic_run_init(&ws, "replay-me");
    init_req.request_id = Some("req-init-001".to_owned());
    let first = backend
        .run_init(init_req.clone())
        .await
        .expect("first init");
    assert!(!first.idempotent_replay);

    let store =
        brachis_core::storage::sqlite::SqliteStore::open_read_only(state.join("brachis.db"))
            .expect("open db");
    let rec = store
        .get_run(&brachis_core::model::RunId(first.run_id.clone()))
        .expect("get_run")
        .expect("run row");
    assert_eq!(
        rec.config.prompt.max_code_length, DEFAULT_MCP_MAX_CODE_LENGTH,
        "brachis.toml lacking prompt.max_code_length must keep DEFAULT_MCP_MAX_CODE_LENGTH"
    );

    // Default FreshSlug retry with identical request_id must replay first run instead of minting -run2.
    let replayed = backend.run_init(init_req).await.expect("replay init");
    assert!(replayed.idempotent_replay);
    assert_eq!(replayed.run_id, first.run_id);

    // Resume overlay must update max_iterations in effective_config.
    let mut resume_req = basic_run_init(&ws, "replay-me");
    resume_req.if_exists = Some(IfExistsPolicyArg::Resume);
    resume_req.max_iterations = Some(77);
    let resumed = backend.run_init(resume_req).await.expect("resume init");
    assert_eq!(resumed.run_id, first.run_id);
    assert_eq!(
        resumed.effective_config.expect("eff").max_iterations,
        77,
        "resume must apply max_iterations override"
    );

    // StatusOutput must expose status and lifecycle_state.
    let status = backend
        .status(StatusParams {
            run_id: first.run_id.clone(),
        })
        .await
        .expect("status");
    assert!(!status.status.is_empty());
    assert_eq!(status.lifecycle_state.as_deref(), Some("running"));

    // list_runs must discover persisted DBs under runs/<subdir>/brachis.db.
    let nested_dir = state.join("runs").join("nested-run");
    fs::create_dir_all(&nested_dir).unwrap();
    let nested_cfg = brachis_core::config::EvolutionConfig {
        workspace_dir: ws.clone(),
        state_dir: nested_dir.clone(),
        run_name: Some("nested-discovered".to_owned()),
        ..Default::default()
    };
    let _nested_handle = brachis_core::governor::EngineHandle::init_run(nested_cfg)
        .await
        .expect("init nested run");
    let listed = backend.list_runs().await.expect("list_runs");
    assert!(
        listed.runs.iter().any(|r| r.name == "nested-discovered"),
        "list_runs must discover runs/<subdir>/brachis.db: {:?}",
        listed.runs
    );
}

#[test]
fn round6_http_config_with_bind_addr_handles_lan_and_ipv6() {
    use brachis_mcp::server::HttpConfig;
    let base = HttpConfig::default();
    let loop_cfg = base
        .clone()
        .with_bind_addr("127.0.0.1:8080".parse().unwrap())
        .with_bind_addr("0.0.0.0:8080".parse().unwrap());
    assert_eq!(loop_cfg.allowed_hosts, base.allowed_hosts);

    let v4_cfg = base
        .clone()
        .with_bind_addr("192.168.1.10:8080".parse().unwrap())
        .with_bind_addr("192.168.1.10:9090".parse().unwrap());
    assert_eq!(
        v4_cfg
            .allowed_hosts
            .iter()
            .filter(|h| h.as_str() == "192.168.1.10")
            .count(),
        1
    );
    assert!(
        v4_cfg
            .allowed_origins
            .contains(&"http://192.168.1.10:*".to_owned())
    );

    let v6_cfg = base.with_bind_addr("[fd00::1]:8080".parse().unwrap());
    assert!(v6_cfg.allowed_hosts.contains(&"[fd00::1]".to_owned()));
    assert!(
        v6_cfg
            .allowed_origins
            .contains(&"http://[fd00::1]:*".to_owned())
    );
}
