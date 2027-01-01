//! End-to-end MCP regression suite verifying Round 1 remediations (D2, D3, D7, D8, D10, D11, D12):
//! `brachis.toml` auto-load, `if_exists` collision policies, corrupted worktree self-healing,
//! cross-process auto-resume and `list_sessions`, isolated `portfolio_dispatch`, Python-infix
//! EqSat with unary `neg`, `os._exit(0)`-safe `adversarial_cegis` with multi-case generator,
//! deduplicated `dream_replay`, cleared `direction_id` on branch reset, `tpe_suggest` on branches,
//! and rich `EvaluateOutput`/`StatusOutput` diagnostics.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use brachis_core::eval::manifest::sha256_hex;
use brachis_mcp::EngineMcpBackend;
use brachis_mcp::backend::McpBackend;
use brachis_mcp::types::{
    AdversarialCegisParams, BaselineModeArg, BranchOriginArg, CheckoutBranchParams,
    CommitExternalResultParams, CostTargetArg, DreamPolicyInput, DreamReplayParams,
    EqSatOptimizeParams, EvaluateParams, ExecutionModeArg, ExternalJobStateArg,
    ExternalManifestEntryDto, ExternalTierArg, ExtraCandidateSourceInput, ExtractPrimitivesParams,
    FreezeProposalParams, IfExistsPolicyArg, NextTaskParams, PortfolioDispatchParams,
    PortfolioMemberInput, PresetArg, ProbeIoProtocolArg, ProbeModeArg, ProbeParams,
    ProtocolContractDto, ReviewMeasurementParams, ReviewOperationArg, RunInitParams,
    SandboxModeArg, SourceLangArg, StatusParams, TpeSuggestParams,
};
use serde_json::json;
use uuid::Uuid;

struct TempGuard(PathBuf);

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(prefix: &str) -> (PathBuf, TempGuard) {
    let dir = std::env::temp_dir().join(format!("brachis-mcp-r1-{prefix}-{}", Uuid::now_v7()));
    fs::create_dir_all(&dir).expect("create temp dir");
    (dir.clone(), TempGuard(dir))
}

fn init_git_repo(dir: &Path) {
    for args in [
        &["init", "-b", "main"][..],
        &["config", "user.email", "mcp@example.com"],
        &["config", "user.name", "MCP Test"],
    ] {
        let out = Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .expect("git");
        assert!(out.status.success());
    }
    Command::new("git")
        .args(["add", "."])
        .current_dir(dir)
        .output()
        .expect("git add");
    let commit = Command::new("git")
        .args(["commit", "-m", "initial seed"])
        .current_dir(dir)
        .output()
        .expect("git commit");
    assert!(commit.status.success());
}

#[tokio::test]
async fn d3_toml_autoload_if_exists_policies_worktree_self_heal_and_cross_process_resume() {
    let (ws, _wg) = temp_dir("d3-ws");
    let (st, _sg) = temp_dir("d3-st");
    fs::write(
        ws.join("solver.py"),
        "# EVOLVE-PARAM(limit, type=int, low=4, high=32)\nLIMIT = 8\ndef solve(x):\n    return x + LIMIT\n",
    )
    .unwrap();
    fs::write(
        ws.join("evaluator.py"),
        r#"import pathlib
def evaluate(path):
    src = pathlib.Path(path).read_text()
    score = 20.0 if "LIMIT = 16" in src else 10.0
    return {
        "combined_score": score,
        "per_instance_cost_ms": {"case_a": 100.0 / score, "case_b": 150.0 / score},
        "instance_features": {"case_a": {"n": 10.0}, "case_b": {"n": 40.0}},
    }
"#,
    )
    .unwrap();
    fs::write(
        ws.join("brachis.toml"),
        r#"preset = "hybrid"
max_iterations = 77
[database]
num_islands = 3
migration_interval = 7
[dream]
branch_width = 3
refine_steps = 4
[evaluator]
sandbox_mode = "trusted_host"
paired_interleaved_eval = false
paired_abba_repeats = 0
"#,
    )
    .unwrap();
    init_git_repo(&ws);

    let backend_one = EngineMcpBackend::new(&st);
    let init_one = backend_one
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("toml-run".to_owned()),
            initial_program_path: Some("solver.py".to_owned()),
            evaluator_path: Some("evaluator.py".to_owned()),
            evaluate_seed: Some(true),
            exclusive_benchmark: Some(false),
            ..RunInitParams::default()
        })
        .await
        .expect("run_init with brachis.toml");
    assert_eq!(init_one.run_id, "toml-run");
    assert!(init_one.loaded_config_file.is_some());
    assert_eq!(init_one.num_islands, 3);
    let eff = init_one
        .effective_config
        .as_ref()
        .expect("effective_config");
    assert_eq!(eff.max_iterations, 77);
    assert_eq!(eff.migration_interval, 7);
    assert_eq!(eff.branch_width, 3);
    assert_eq!(eff.refine_steps, 4);
    assert!(!eff.paired_interleaved_eval);

    // Default `if_exists = FreshSlug` mints `toml-run-run2` without clobbering `toml-run`.
    let init_fresh = backend_one
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("toml-run".to_owned()),
            initial_program_path: Some("solver.py".to_owned()),
            evaluator_path: Some("evaluator.py".to_owned()),
            evaluate_seed: Some(false),
            if_exists: Some(IfExistsPolicyArg::FreshSlug),
            ..RunInitParams::default()
        })
        .await
        .expect("run_init fresh slug");
    assert_eq!(init_fresh.run_id, "toml-run-run2");
    assert_eq!(
        init_fresh.collision_action.as_deref(),
        Some("minted_fresh_slug:toml-run-run2")
    );

    // Checkout branch b0, then corrupt its `.git` pointer to simulate a moved/stale repo worktree.
    let br = backend_one
        .checkout_branch(CheckoutBranchParams {
            run_id: "toml-run".to_owned(),
            branch_index: 0,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: Some("stale_dir_alpha".to_owned()),
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: None,
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("checkout b0");
    let wt = PathBuf::from(&br.worktree_path);
    fs::write(
        wt.join(".git"),
        "gitdir: /nonexistent/old_repo/.git/worktrees/b0\n",
    )
    .unwrap();

    // Re-checking out b0 with `reset_to_base=true` and `origin=New` (no direction_id) MUST:
    // (a) self-heal the broken `.git` worktree without git exit 128, and
    // (b) clear the stale `stale_dir_alpha` direction_id (D11).
    let br_healed = backend_one
        .checkout_branch(CheckoutBranchParams {
            run_id: "toml-run".to_owned(),
            branch_index: 0,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: None,
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: None,
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("self-heal b0");
    assert!(PathBuf::from(&br_healed.worktree_path).is_dir());
    assert!(
        br_healed.direction_id.is_none(),
        "stale direction_id must be cleared on reset_to_base+New: {:?}",
        br_healed.direction_id
    );

    // D11: `brachis_tpe_suggest` works directly on `branch_index=0` without absolute-path error.
    let tpe = backend_one
        .tpe_suggest(TpeSuggestParams {
            run_id: "toml-run".to_owned(),
            branch_index: Some(0),
            ..TpeSuggestParams::default()
        })
        .await
        .expect("tpe_suggest on branch_index");
    assert!(tpe.params.contains_key("limit"));

    // Edit solver.py inside b0 worktree and evaluate via ticket.
    let task = backend_one
        .next_task(NextTaskParams {
            run_id: "toml-run".to_owned(),
            island_id: Some(0),
            include_tpe: false,
            ..Default::default()
        })
        .await
        .expect("next_task");
    assert!(task.active_regime.is_some());
    assert!(task.island_role.is_some());
    fs::write(
        PathBuf::from(&br_healed.worktree_path).join("solver.py"),
        "# EVOLVE-PARAM(limit, type=int, low=4, high=32)\nLIMIT = 16\ndef solve(x):\n    return x + LIMIT\n",
    )
    .unwrap();
    let eval_out = backend_one
        .evaluate_files(EvaluateParams {
            run_id: "toml-run".to_owned(),
            candidate_paths: vec!["solver.py".to_owned()],
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            ticket_id: Some(task.ticket_id),
            branch_index: Some(0),
            hypothesis: "double limit constant".to_owned(),
            tier: None,
            island_id: Some(0),
            async_mode: false,
            paradigm: Some("constant_tune".to_owned()),
            search_mode: None,
            require_structural_change: None,
            mcts_node_id: None,
            thought: None,
            tpe_trial_id: Some(tpe.trial_id),
            ..Default::default()
        })
        .await
        .expect("evaluate b0");
    assert!(eval_out.champion_promoted);
    assert!(eval_out.promotion_reason.is_some());
    assert!(eval_out.pes_summary.is_some());
    assert!(eval_out.saturation_status.is_some());
    assert_eq!(eval_out.source_root.as_deref(), Some("branch_worktree:b0"));

    // D10: `dream_replay(archive_current_trace=true)` must NOT double-count the current trace.
    let replay = backend_one
        .dream_replay(DreamReplayParams {
            run_id: "toml-run".to_owned(),
            policy: DreamPolicyInput {
                id: "candidate_ctrl".to_owned(),
                name: Some("adaptive_explore".to_owned()),
                exploration_coeff: Some(0.75),
                rhai_script: None,
                operator_weights: BTreeMap::new(),
                parameters: BTreeMap::new(),
            },
            include_shared_pool: false,
            archive_current_trace: true,
            client_id: None,
            lease_epoch: None,
            request_id: None,
        })
        .await
        .expect("dream_replay");
    assert_eq!(
        replay.n_traces_scored, 1,
        "archiving current trace must not duplicate the live trace snapshot"
    );

    // D3: Brand-new EngineMcpBackend (simulating MCP server restart) transparently auto-resumes
    // `toml-run` on `status` and surfaces persisted runs in `list_sessions`.
    let backend_two = EngineMcpBackend::new(&st);
    let listed = backend_two.list_runs().await.expect("list_runs");
    assert!(
        listed.runs.iter().any(|s| s.run_id == "toml-run"),
        "persisted run must appear after fresh server restart"
    );
    let status = backend_two
        .status(StatusParams {
            run_id: "toml-run".to_owned(),
        })
        .await
        .expect("auto-resume status");
    assert_eq!(status.run_id, "toml-run");
    assert!(status.active_regime.is_some());
    assert!(status.saturation_status.is_some());
    assert_eq!(status.max_iterations, Some(77));
    assert!(status.effective_eval_ratio.is_some());

    // `if_exists = Reset` cleanly purges prior candidates and restarts from scratch.
    let reset_out = backend_two
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("toml-run".to_owned()),
            initial_program_path: Some("solver.py".to_owned()),
            evaluator_path: Some("evaluator.py".to_owned()),
            evaluate_seed: Some(false),
            if_exists: Some(IfExistsPolicyArg::Reset),
            ..RunInitParams::default()
        })
        .await
        .expect("run_init reset");
    assert_eq!(
        reset_out.collision_action.as_deref(),
        Some("reset_existing")
    );
    let post_reset = backend_two
        .status(StatusParams {
            run_id: "toml-run".to_owned(),
        })
        .await
        .expect("status after reset");
    assert_eq!(post_reset.num_programs, 1);
}

#[tokio::test]
async fn d2_portfolio_dispatch_isolates_custom_members_when_include_archive_false() {
    let (ws, _wg) = temp_dir("d2-iso-ws");
    let (st, _sg) = temp_dir("d2-iso-st");
    fs::write(ws.join("main.py"), "def solve(x): return x\n").unwrap();
    fs::write(
        ws.join("eval.py"),
        r#"def evaluate(path):
    return {
        "combined_score": 10.0,
        "per_instance_cost_ms": {"archive_key_a": 10.0, "archive_key_b": 20.0},
        "instance_features": {"archive_key_a": {"k": 1.0}, "archive_key_b": {"k": 2.0}},
    }
"#,
    )
    .unwrap();
    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("iso-port".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("main.py".to_owned()),
            evaluator_path: Some("eval.py".to_owned()),
            evaluate_seed: Some(true),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            paired_interleaved_eval: Some(false),
            paired_abba_repeats: Some(0),
            ..RunInitParams::default()
        })
        .await
        .expect("init");

    // Archive now holds `archive_key_a`/`archive_key_b`. Custom call with disjoint instance keys
    // and `include_archive_members: false` MUST succeed cleanly without archive key pollution!
    let mut c_left = BTreeMap::new();
    let mut c_right = BTreeMap::new();
    let mut feats = BTreeMap::new();
    for i in 0..8 {
        let k = format!("custom_{i:02}");
        if i < 4 {
            c_left.insert(k.clone(), 2.0);
            c_right.insert(k.clone(), 50.0);
            feats.insert(k, BTreeMap::from([("size".into(), (10 + i) as f64)]));
        } else {
            c_left.insert(k.clone(), 60.0);
            c_right.insert(k.clone(), 3.0);
            feats.insert(k, BTreeMap::from([("size".into(), (500 + i) as f64)]));
        }
    }
    let out = backend
        .portfolio_dispatch(PortfolioDispatchParams {
            run_id: init.run_id,
            members: vec![
                PortfolioMemberInput {
                    candidate_id: "spec_left".into(),
                    label: Some("left".into()),
                    per_instance_cost_ms: c_left,
                    per_task_scores: BTreeMap::new(),
                },
                PortfolioMemberInput {
                    candidate_id: "spec_right".into(),
                    label: Some("right".into()),
                    per_instance_cost_ms: c_right,
                    per_task_scores: BTreeMap::new(),
                },
            ],
            instance_features: feats,
            feature_cost_ms: BTreeMap::new(),
            compile_tax_per_extra_member_ms: None,
            max_depth: Some(2),
            lambda_leaf: Some(1.0),
            min_leaf_support: Some(2),
            target_lang: brachis_mcp::types::DispatchTargetLangArg::Python,
            emit_to_branch: None,
            emit_filename: None,
            include_archive_members: false,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("isolated portfolio_dispatch must not fail on archive key mismatch");
    assert_eq!(out.member_count, 2);
    assert!(out.passes_anti_overfit_cv);
}

#[tokio::test]
async fn d7_eqsat_accepts_python_infix_and_unary_neg() {
    let backend = EngineMcpBackend::in_memory();
    let infix_out = backend
        .eqsat_optimize(EqSatOptimizeParams {
            run_id: None,
            expr: "((a | b) ^ b)".to_owned(),
            source_path: None,
            function_name: None,
            target: CostTargetArg::CpythonBigint,
            non_negative_inputs: true,
            positive_vars: Vec::new(),
            custom_rules: Vec::new(),
            node_limit: None,
            iter_limit: None,
            time_limit_ms: None,
            ..Default::default()
        })
        .await
        .expect("python infix eqsat");
    assert_eq!(infix_out.optimized_sexpr, "(and a (not b))");
    assert!(infix_out.cost_delta > 0.0);

    let keep_and_not = backend
        .eqsat_optimize(EqSatOptimizeParams {
            run_id: None,
            expr: "(a & ~b)".to_owned(),
            source_path: None,
            function_name: None,
            target: CostTargetArg::CpythonBigint,
            non_negative_inputs: true,
            positive_vars: Vec::new(),
            custom_rules: Vec::new(),
            node_limit: None,
            iter_limit: None,
            time_limit_ms: None,
            ..Default::default()
        })
        .await
        .expect("python infix and_not untouched");
    assert_eq!(keep_and_not.optimized_sexpr, "(and a (not b))");
    assert!(keep_and_not.cost_delta.abs() < 1e-9);

    let neg_out = backend
        .eqsat_optimize(EqSatOptimizeParams {
            run_id: None,
            expr: "(x & -x)".to_owned(),
            source_path: None,
            function_name: None,
            target: CostTargetArg::NativeWord64,
            non_negative_inputs: true,
            positive_vars: Vec::new(),
            custom_rules: Vec::new(),
            node_limit: None,
            iter_limit: None,
            time_limit_ms: None,
            ..Default::default()
        })
        .await
        .expect("unary neg eqsat");
    assert!(!neg_out.optimized_sexpr.is_empty());
    assert!(!neg_out.python_code.is_empty());
    assert!(neg_out.cost_delta >= -1e-9);
}

#[tokio::test]
async fn d8_cegis_survives_os_exit_in_makefun_dir_and_splits_multicase_generator() {
    let (ws, _wg) = temp_dir("d8-cegis-ws");
    let (st, _sg) = temp_dir("d8-cegis-st");
    let seed_py = r#"import os, pathlib
inp = pathlib.Path(os.environ["MAKEFUN_INPUT_DIR"])
out = pathlib.Path(os.environ["MAKEFUN_OUTPUT_DIR"])
for f in sorted(inp.glob("*.in")):
    n = int(f.read_text().strip())
    (out / (f.stem + ".out")).write_text(str(n * 2))
os._exit(0)
"#;
    let buggy_py = r#"import os, pathlib
inp = pathlib.Path(os.environ["MAKEFUN_INPUT_DIR"])
out = pathlib.Path(os.environ["MAKEFUN_OUTPUT_DIR"])
for f in sorted(inp.glob("*.in")):
    n = int(f.read_text().strip())
    ans = n * 2 + 1 if n == 77 else n * 2
    (out / (f.stem + ".out")).write_text(str(ans))
os._exit(0)
"#;
    let gen_py = r#"print("\n---CEGIS-CASE---\n".join(["10", "25", "77", "99"]))"#;
    fs::write(ws.join("seed.py"), seed_py).unwrap();
    fs::write(ws.join("buggy.py"), buggy_py).unwrap();
    fs::write(ws.join("gen.py"), gen_py).unwrap();

    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("cegis-os-exit".to_owned()),
            initial_program_path: Some("seed.py".to_owned()),
            evaluate_seed: Some(false),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            ..RunInitParams::default()
        })
        .await
        .expect("init");

    // Also test absolute seed_path acceptance!
    let abs_seed = ws.join("seed.py").to_string_lossy().into_owned();
    let out = backend
        .adversarial_cegis(AdversarialCegisParams {
            run_id: init.run_id,
            candidate_id: None,
            branch_index: None,
            target_path: Some("buggy.py".to_owned()),
            seed_candidate_id: None,
            seed_path: Some(abs_seed),
            inputs: Vec::new(),
            input_files: Vec::new(),
            generator_path: Some("gen.py".to_owned()),
            generator_args: Vec::new(),
            hard_timeout_secs: 5,
            anytime_mult: 5.0,
            max_shrink_evals: 24,
            preserve_exact_failure_kind: true,
            io_protocol: Some(ProbeIoProtocolArg::MakefunDir),
            env: BTreeMap::new(),
            python_bin: None,
            complexity_fuzz: false,
            client_id: None,
            lease_epoch: None,
            ..Default::default()
        })
        .await
        .expect("cegis makefun_dir with os._exit(0)");
    assert_eq!(out.verdict_kind, "wrong_output");
    assert!(
        out.inputs_tested >= 3,
        "expected multi-case generator split: {out:?}"
    );
    let shrunk = out.shrunk_counterexample.expect("counterexample caught");
    assert_eq!(shrunk.input_preview.trim(), "77");
}

#[tokio::test]
async fn dream_replay_content_dedup_migrant_restart_ratio_and_promoted_branch_binding() {
    let (ws, _wg) = temp_dir("dedup-mig-ws");
    let (st, _sg) = temp_dir("dedup-mig-st");
    fs::write(
        ws.join("solver.py"),
        "SCALE = 1\ndef solve(x):\n    return x * SCALE\n",
    )
    .unwrap();
    fs::write(
        ws.join("evaluator.py"),
        r#"import pathlib
def evaluate(path):
    src = pathlib.Path(path).read_text()
    if "BROKEN_SYNTAX" in src:
        return {"combined_score": 0.0, "error": "intentional failure"}
    scale = 3.0 if "SCALE = 3" in src else (2.0 if "SCALE = 2" in src else 1.0)
    return {
        "combined_score": 10.0 * scale,
        "phase_breakdown_ms": {"import_ms": 20.0, "solve_ms": 60.0},
        "per_instance_cost_ms": {"i0": 10.0 / scale, "i1": 40.0 / scale},
        "instance_features": {"i0": {"n": 10.0}, "i1": {"n": 50.0}},
    }
"#,
    )
    .unwrap();
    fs::write(
        ws.join("brachis.toml"),
        r#"preset = "hybrid"
max_iterations = 30
[database]
num_islands = 3
migration_interval = 2
[dream]
branch_width = 3
refine_steps = 3
[evaluator]
sandbox_mode = "trusted_host"
paired_interleaved_eval = false
paired_abba_repeats = 0
"#,
    )
    .unwrap();
    init_git_repo(&ws);

    let backend_one = EngineMcpBackend::new(&st);
    let init = backend_one
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("dedup-mig".to_owned()),
            initial_program_path: Some("solver.py".to_owned()),
            evaluator_path: Some("evaluator.py".to_owned()),
            evaluate_seed: Some(true),
            ..RunInitParams::default()
        })
        .await
        .expect("run_init");

    let br = backend_one
        .checkout_branch(CheckoutBranchParams {
            run_id: init.run_id.clone(),
            branch_index: 0,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: Some("scale_opt".to_owned()),
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: None,
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("checkout b0");
    let wt = PathBuf::from(&br.worktree_path);

    // 1. Failing evaluation so valid_evaluations < total_evaluations.
    fs::write(
        wt.join("solver.py"),
        "BROKEN_SYNTAX = 1\ndef solve(x):\n    return 0\n",
    )
    .unwrap();
    let fail_eval = backend_one
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            ticket_id: None,
            branch_index: Some(0),
            hypothesis: "intentional fail".to_owned(),
            tier: None,
            island_id: Some(0),
            async_mode: false,
            paradigm: Some("scale_opt".to_owned()),
            search_mode: None,
            require_structural_change: None,
            mcts_node_id: None,
            thought: None,
            tpe_trial_id: None,
            ..Default::default()
        })
        .await
        .expect("fail eval");
    assert!(!fail_eval.accepted);

    // 2. Two promoting evaluations to trigger migration (creating migrant clones) & promote b0.
    for (val, hyp) in [(2, "scale to 2"), (3, "scale to 3")] {
        fs::write(
            wt.join("solver.py"),
            format!("SCALE = {val}\ndef solve(x):\n    return x * SCALE\n"),
        )
        .unwrap();
        let ev = backend_one
            .evaluate_files(EvaluateParams {
                run_id: init.run_id.clone(),
                candidate_paths: vec!["solver.py".to_owned()],
                parent_id: None,
                secondary_parent_ids: Vec::new(),
                ticket_id: None,
                branch_index: Some(0),
                hypothesis: hyp.to_owned(),
                tier: None,
                island_id: Some(0),
                async_mode: false,
                paradigm: Some("scale_opt".to_owned()),
                search_mode: None,
                require_structural_change: None,
                mcts_node_id: None,
                thought: None,
                tpe_trial_id: None,
                ..Default::default()
            })
            .await
            .expect("promote eval");
        assert!(ev.champion_promoted);
    }

    // Back-to-back dream_replay(archive_current_trace=true) MUST deduplicate by content!
    let policy = DreamPolicyInput {
        id: "ctrl_test".to_owned(),
        name: Some("ctrl_test".to_owned()),
        exploration_coeff: Some(0.8),
        rhai_script: None,
        operator_weights: BTreeMap::new(),
        parameters: BTreeMap::new(),
    };
    let r1 = backend_one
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
        .expect("replay 1");
    let r2 = backend_one
        .dream_replay(DreamReplayParams {
            run_id: init.run_id.clone(),
            policy,
            include_shared_pool: false,
            archive_current_trace: true,
            client_id: None,
            lease_epoch: None,
            request_id: None,
        })
        .await
        .expect("replay 2");
    assert_eq!(r1.n_traces_scored, 1);
    assert_eq!(
        r2.n_traces_scored, 1,
        "repeated dream_replay without new evaluations must not double-count trace pool"
    );

    // After b0 promotes, next_task(island_id=0) MUST keep binding branch_index=Some(0) & surface regime_reason.
    let task = backend_one
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            island_id: Some(0),
            include_tpe: false,
            ..Default::default()
        })
        .await
        .expect("next_task after promote");
    assert_eq!(task.branch_index, Some(0));
    assert!(task.regime_reason.is_some());

    // Cold restart on a fresh EngineMcpBackend MUST NOT inflate valid_evaluations with migrants.
    let backend_two = EngineMcpBackend::new(&st);
    let status = backend_two
        .status(StatusParams {
            run_id: init.run_id,
        })
        .await
        .expect("cold restart status");
    assert_eq!(status.total_evaluations, Some(4));
    assert_eq!(status.valid_evaluations, Some(3));
    assert!(
        status.effective_eval_ratio.unwrap_or(1.0) < 0.99,
        "effective_eval_ratio must reflect the failed evaluation after restart: {status:?}"
    );
    assert!(status.regime_reason.is_some());
}

#[tokio::test]
async fn tpe_branch_scope_ignores_sibling_seed_and_keeps_contiguous_ids() {
    let (ws, _wg) = temp_dir("tpe-scope-ws");
    let (st, _sg) = temp_dir("tpe-scope-st");
    let solver_src = "# EVOLVE-PARAM(alpha, type=int, low=2, high=16)\nALPHA = 4\ndef solve(x): return x + ALPHA\n";
    // Sibling baseline file intentionally shares `alpha` AND adds an unrelated param to test scoping.
    let sibling_src = "# EVOLVE-PARAM(alpha, type=int, low=2, high=16)\n# EVOLVE-PARAM(seed_only_param, type=int, low=1, high=9)\nALPHA = 4\n";
    fs::write(ws.join("solver.py"), solver_src).unwrap();
    fs::write(ws.join("seed_baseline.py"), sibling_src).unwrap();
    fs::write(
        ws.join("evaluator.py"),
        "def evaluate(path): return {'combined_score': 10.0}\n",
    )
    .unwrap();
    init_git_repo(&ws);

    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("tpe-scope".to_owned()),
            initial_program_path: Some("solver.py".to_owned()),
            evaluator_path: Some("evaluator.py".to_owned()),
            evaluate_seed: Some(true),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            paired_interleaved_eval: Some(false),
            paired_abba_repeats: Some(0),
            ..RunInitParams::default()
        })
        .await
        .expect("init");
    let _br = backend
        .checkout_branch(CheckoutBranchParams {
            run_id: init.run_id.clone(),
            branch_index: 0,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: None,
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: None,
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("checkout b0");

    // 1. `branch_index=0` without `source_path` must scan ONLY `solver.py`, never `seed_baseline.py`.
    let t0 = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            branch_index: Some(0),
            algorithm: Some("tpe".to_owned()),
            ..TpeSuggestParams::default()
        })
        .await
        .expect("tpe_suggest on branch_index without source_path");
    assert!(t0.params.contains_key("alpha"));
    assert!(
        !t0.params.contains_key("seed_only_param"),
        "must not leak sibling seed_baseline.py parameters"
    );
    assert_eq!(t0.trial_id, 0);

    // 2. Switching algorithm (`gp_ego` when feature enabled, else `sobol`) continues contiguously at trial_id == 1.
    let alt_algo = if cfg!(feature = "gp-ego") {
        "gp_ego"
    } else {
        "sobol"
    };
    let t1 = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            branch_index: Some(0),
            algorithm: Some(alt_algo.to_owned()),
            ..TpeSuggestParams::default()
        })
        .await
        .expect("alt algorithm tpe_suggest");
    assert_eq!(t1.trial_id, 1);

    // 3. `candidate_id` must NOT double-parse `prog.code` + `candidate_files`.
    let t2 = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id,
            candidate_id: init.seed_id,
            ..TpeSuggestParams::default()
        })
        .await
        .expect("tpe_suggest on candidate_id");
    assert!(t2.params.contains_key("alpha"));
    assert_eq!(t2.trial_id, 2);
}

#[tokio::test]
async fn portfolio_dispatch_autoscales_lambda_leaf_and_extract_primitives_and_eqsat_cse_work() {
    let (ws, _wg) = temp_dir("subms-synth-ws");
    let (st, _sg) = temp_dir("subms-synth-st");
    fs::write(ws.join("main.py"), "def solve(x): return x\n").unwrap();
    fs::write(
        ws.join("eval.py"),
        "def evaluate(path): return {'combined_score': 10.0}\n",
    )
    .unwrap();
    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("subms-synth".to_owned()),
            initial_program_path: Some("main.py".to_owned()),
            evaluator_path: Some("eval.py".to_owned()),
            evaluate_seed: Some(false),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            ..RunInitParams::default()
        })
        .await
        .expect("init");

    // 1. Sub-millisecond costs with default `lambda_leaf: None` MUST split cleanly (not collapse to 1 leaf).
    let mut left_costs = BTreeMap::new();
    let mut right_costs = BTreeMap::new();
    let mut feats = BTreeMap::new();
    for i in 0..12 {
        let key = format!("sub_{i:02}");
        if i < 6 {
            left_costs.insert(key.clone(), 0.08);
            right_costs.insert(key.clone(), 0.45);
            feats.insert(
                key,
                BTreeMap::from([("density".into(), 0.1 + 0.02 * i as f64)]),
            );
        } else {
            left_costs.insert(key.clone(), 0.50);
            right_costs.insert(key.clone(), 0.09);
            feats.insert(
                key,
                BTreeMap::from([("density".into(), 0.7 + 0.02 * i as f64)]),
            );
        }
    }
    let port = backend
        .portfolio_dispatch(PortfolioDispatchParams {
            run_id: init.run_id.clone(),
            members: vec![
                PortfolioMemberInput {
                    candidate_id: "fast_sparse".into(),
                    label: Some("sparse".into()),
                    per_instance_cost_ms: left_costs,
                    per_task_scores: BTreeMap::new(),
                },
                PortfolioMemberInput {
                    candidate_id: "fast_dense".into(),
                    label: Some("dense".into()),
                    per_instance_cost_ms: right_costs,
                    per_task_scores: BTreeMap::new(),
                },
            ],
            instance_features: feats,
            feature_cost_ms: BTreeMap::new(),
            compile_tax_per_extra_member_ms: None,
            max_depth: Some(2),
            lambda_leaf: None,
            min_leaf_support: Some(3),
            target_lang: brachis_mcp::types::DispatchTargetLangArg::Python,
            emit_to_branch: None,
            emit_filename: None,
            include_archive_members: false,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("sub-ms portfolio_dispatch");
    assert!(
        !port.used_features.is_empty(),
        "auto-scaled lambda_leaf must split sub-ms specialists: {port:?}"
    );
    assert!(port.passes_anti_overfit_cv);
    assert!(port.training_dispatched_cost_ms < port.single_best_total_cost_ms);

    // 2. Multi-line procedural Python helpers extract, pass AST verification, and report diagnostics.
    let prim_out = backend
        .extract_primitives(ExtractPrimitivesParams {
            run_id: init.run_id,
            extra_candidates: vec![
                ExtraCandidateSourceInput {
                    candidate_id: "cand_a".into(),
                    score: 50.0,
                    code: "def score_rows(rows, mask):\n    acc = 0\n    for r in rows:\n        if (r & mask) != 0:\n            acc += (r & mask).bit_count()\n    return acc\n".into(),
                    language: SourceLangArg::Python,
                },
                ExtraCandidateSourceInput {
                    candidate_id: "cand_b".into(),
                    score: 60.0,
                    code: "def sum_hits(items, target):\n    total = 0\n    for it in items:\n        if (it & target) != 0:\n            total += (it & target).bit_count()\n    return total\n".into(),
                    language: SourceLangArg::Python,
                },
            ],
            problem_keywords: vec!["bitset".into()],
            max_primitives: 10,
            max_blueprints: 5,
            max_body_size: Some(240),
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("extract_primitives");
    assert!(!prim_out.extracted_primitives.is_empty());
    assert!(prim_out.extracted_primitives.iter().all(|p| p.verified));
    let diag = prim_out.diagnostics.expect("diagnostics present");
    assert!(diag.helpers_seen >= 2);
    assert!(diag.verified_count >= 1);

    // 3. EqSat emits python_cse_code for repeated compound subexpressions.
    let eq_out = backend
        .eqsat_optimize(EqSatOptimizeParams {
            run_id: None,
            expr: "((a ^ b) + ((a ^ b) | mask))".into(),
            source_path: None,
            function_name: None,
            target: CostTargetArg::CpythonBigint,
            non_negative_inputs: true,
            positive_vars: Vec::new(),
            custom_rules: Vec::new(),
            node_limit: None,
            iter_limit: None,
            time_limit_ms: None,
            ..Default::default()
        })
        .await
        .expect("eqsat cse");
    assert!(
        eq_out
            .python_cse_code
            .as_deref()
            .is_some_and(|s| s.contains("_cse0 :=")),
        "expected walrus CSE code: {eq_out:?}"
    );
    assert!(
        eq_out.cost_delta > 0.0,
        "expected positive cost_delta for CSE deduplication: {eq_out:?}"
    );
}

#[tokio::test]
async fn unticketed_exact_duplicate_blocked_parent_bottleneck_aligned_symmetric_shapley_and_sorted_blueprints()
 {
    let (ws, _wg) = temp_dir("rthree-conv-ws");
    let (st, _sg) = temp_dir("rthree-conv-st");
    let base_src = "LIMIT = 1\ndef helper_step(a, b):\n    return (a + b) * LIMIT\ndef solve(x):\n    return helper_step(x, 2)\n";
    fs::write(ws.join("solver.py"), base_src).unwrap();
    fs::write(
        ws.join("evaluator.py"),
        r#"import pathlib
def evaluate(path):
    src = pathlib.Path(path).read_text()
    if "LIMIT = 2" in src:
        return {
            "combined_score": 40.0,
            "phase_breakdown_ms": {"import_ms": 15.0, "solve_ms": 85.0},
            "per_instance_cost_ms": {"c0": 10.0, "c1": 30.0},
            "instance_features": {"c0": {"n": 10.0}, "c1": {"n": 50.0}},
        }
    return {
        "combined_score": 10.0,
        "phase_breakdown_ms": {"import_ms": 1.0, "solve_ms": 99.0},
        "per_instance_cost_ms": {"c0": 40.0, "c1": 60.0},
        "instance_features": {"c0": {"n": 10.0}, "c1": {"n": 50.0}},
    }
"#,
    )
    .unwrap();
    init_git_repo(&ws);

    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("conv-check".to_owned()),
            initial_program_path: Some("solver.py".to_owned()),
            evaluator_path: Some("evaluator.py".to_owned()),
            evaluate_seed: Some(true),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            paired_interleaved_eval: Some(false),
            paired_abba_repeats: Some(0),
            num_islands: Some(2),
            ..RunInitParams::default()
        })
        .await
        .expect("init");

    let br0 = backend
        .checkout_branch(CheckoutBranchParams {
            run_id: init.run_id.clone(),
            branch_index: 0,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: Some("tune_limit".to_owned()),
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: None,
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("checkout b0");
    let wt0 = PathBuf::from(&br0.worktree_path);

    // 1. Unticketed exact duplicate of seed MUST be rejected by PreGate (never admitted during incubation).
    let dup_eval = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            ticket_id: None,
            branch_index: Some(0),
            hypothesis: "accidental unmodified resubmission".to_owned(),
            tier: None,
            island_id: Some(0),
            async_mode: false,
            paradigm: Some("tune_limit".to_owned()),
            search_mode: None,
            require_structural_change: None,
            mcts_node_id: None,
            thought: None,
            tpe_trial_id: None,
            ..Default::default()
        })
        .await
        .expect("unticketed exact dup eval");
    assert!(
        !dup_eval.accepted && dup_eval.status == "rejected",
        "unticketed exact SHA-256 duplicate must be rejected by PreGate: {dup_eval:?}"
    );

    // 2. Unticketed genuine 1-line surgical edit on b0 MUST still be admitted and promote.
    fs::write(
        wt0.join("solver.py"),
        base_src.replace("LIMIT = 1", "LIMIT = 2"),
    )
    .unwrap();
    let real_eval = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            ticket_id: None,
            branch_index: Some(0),
            hypothesis: "genuine surgical limit edit".to_owned(),
            tier: None,
            island_id: Some(0),
            async_mode: false,
            paradigm: Some("tune_limit".to_owned()),
            search_mode: None,
            require_structural_change: None,
            mcts_node_id: None,
            thought: None,
            tpe_trial_id: None,
            ..Default::default()
        })
        .await
        .expect("unticketed surgical edit");
    assert!(real_eval.champion_promoted);

    // 3. Checkout b1 on Island 1 anchored cleanly to seed (import_ms=1%, solve_ms=99%).
    //    next_task(island_id=1) must align bottleneck_attribution & compile_tax_pct with seed parent!
    let _br1 = backend
        .checkout_branch(CheckoutBranchParams {
            run_id: init.run_id.clone(),
            branch_index: 1,
            island_id: Some(1),
            origin: BranchOriginArg::New,
            direction_id: Some("ortho_exp".to_owned()),
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: init.seed_id.clone(),
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("checkout b1");
    let task_b1 = backend
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            island_id: Some(1),
            include_tpe: false,
            ..Default::default()
        })
        .await
        .expect("next_task b1");
    assert!(
        task_b1
            .compile_tax_pct
            .is_some_and(|p| (p - 1.0).abs() < 0.2),
        "next_task compile_tax_pct must reflect ticket.parent (1.0%), not stale champion (15.0%): {task_b1:?}"
    );

    // 4. `brachis_extract_primitives` ranked_blueprints MUST be strictly non-increasing by score.
    let prims = backend
        .extract_primitives(ExtractPrimitivesParams {
            run_id: init.run_id.clone(),
            extra_candidates: Vec::new(),
            problem_keywords: vec!["bitset".into()],
            max_primitives: 8,
            max_blueprints: 5,
            max_body_size: None,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("extract_primitives sorted");
    for pair in prims.ranked_blueprints.windows(2) {
        assert!(
            pair[0].score >= pair[1].score,
            "extract_primitives ranked_blueprints must be sorted descending: {:?}",
            prims.ranked_blueprints
        );
    }

    // 5. Isolated 4-specialist `portfolio_dispatch` assigns strictly positive Shapley values to ALL 4 winners.
    let fam_names = ["lam", "dom", "den", "con"];
    let mut members = Vec::new();
    let mut feats = BTreeMap::new();
    for (f_idx, fam) in fam_names.iter().enumerate() {
        let mut costs = BTreeMap::new();
        for (i_idx, target_fam) in fam_names.iter().enumerate() {
            for k in 0..3 {
                let inst = format!("{target_fam}_{k}");
                costs.insert(inst.clone(), if f_idx == i_idx { 0.06 } else { 0.80 });
                feats.insert(
                    inst,
                    BTreeMap::from([
                        ("density".into(), 0.1 + 0.25 * i_idx as f64),
                        ("dom_ratio".into(), if i_idx == 1 { 0.8 } else { 0.1 }),
                    ]),
                );
            }
        }
        members.push(PortfolioMemberInput {
            candidate_id: format!("spec_{fam}"),
            label: Some((*fam).to_owned()),
            per_instance_cost_ms: costs,
            per_task_scores: BTreeMap::new(),
        });
    }
    let port = backend
        .portfolio_dispatch(PortfolioDispatchParams {
            run_id: init.run_id,
            members,
            instance_features: feats,
            feature_cost_ms: BTreeMap::new(),
            compile_tax_per_extra_member_ms: None,
            max_depth: Some(3),
            lambda_leaf: None,
            min_leaf_support: Some(2),
            target_lang: brachis_mcp::types::DispatchTargetLangArg::Python,
            emit_to_branch: None,
            emit_filename: None,
            include_archive_members: false,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("4-specialist isolated portfolio_dispatch");
    assert_eq!(port.member_count, 4);
    for fam in fam_names {
        let sv = port
            .shapley_values
            .get(&format!("spec_{fam}"))
            .copied()
            .unwrap_or(0.0);
        assert!(
            sv > 0.1,
            "every winning specialist (including first-submitted spec_{fam}) must have strictly positive Shapley value: {:?}",
            port.shapley_values
        );
    }
}

#[tokio::test]
async fn cegis_and_probe_branch_default_script_prefers_candidate_path_over_build_datasets() {
    let (ws, _wg) = temp_dir("cegis-branch-def-ws");
    let (st, _sg) = temp_dir("cegis-branch-def-st");
    let solver_py = r#"import os, pathlib
inp = pathlib.Path(os.environ["MAKEFUN_INPUT_DIR"])
out = pathlib.Path(os.environ["MAKEFUN_OUTPUT_DIR"])
for f in sorted(inp.glob("*.in")):
    n = int(f.read_text().strip())
    (out / (f.stem + ".out")).write_text(str(n * 3))
os._exit(0)
"#;
    // Alphabetically earlier auxiliary script that MUST NOT be selected over candidate_paths (`solver.py`).
    fs::write(
        ws.join("build_datasets.py"),
        "print('Generated noisy dataset')\n",
    )
    .unwrap();
    fs::write(ws.join("solver.py"), solver_py).unwrap();
    fs::write(ws.join("seed_baseline.py"), solver_py).unwrap();
    fs::write(
        ws.join("gen_cases.py"),
        "print('\\n---CEGIS-CASE---\\n'.join(['4', '9', '15']))\n",
    )
    .unwrap();
    init_git_repo(&ws);

    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("cegis-branch-def".to_owned()),
            initial_program_path: Some("solver.py".to_owned()),
            candidate_paths: vec!["solver.py".to_owned()],
            evaluate_seed: Some(false),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            ..RunInitParams::default()
        })
        .await
        .expect("init");
    let _br = backend
        .checkout_branch(CheckoutBranchParams {
            run_id: init.run_id.clone(),
            branch_index: 0,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: None,
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: None,
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("checkout b0");

    // 1. CEGIS with branch_index=0 and target_path=None MUST resolve solver.py (NOT build_datasets.py).
    let cegis_out = backend
        .adversarial_cegis(AdversarialCegisParams {
            run_id: init.run_id.clone(),
            candidate_id: None,
            branch_index: Some(0),
            target_path: None,
            seed_candidate_id: None,
            seed_path: Some("seed_baseline.py".to_owned()),
            inputs: Vec::new(),
            input_files: Vec::new(),
            generator_path: Some("gen_cases.py".to_owned()),
            generator_args: Vec::new(),
            hard_timeout_secs: 5,
            anytime_mult: 5.0,
            max_shrink_evals: 16,
            preserve_exact_failure_kind: true,
            io_protocol: Some(ProbeIoProtocolArg::MakefunDir),
            env: BTreeMap::new(),
            python_bin: None,
            complexity_fuzz: false,
            client_id: None,
            lease_epoch: None,
            ..Default::default()
        })
        .await
        .expect("cegis branch_index=0");
    assert_eq!(cegis_out.verdict_kind, "verified", "{cegis_out:?}");
    assert_eq!(cegis_out.verified_count, 3);
    assert_eq!(cegis_out.counterexample_count, 0);

    // 2. Probe decompose with target_branch_index=0 (target_path=None) and with absolute target_path both succeed.
    let probe_branch = backend
        .probe(ProbeParams {
            run_id: init.run_id.clone(),
            mode: ProbeModeArg::Decompose,
            target_path: None,
            compare_path: None,
            target_branch_index: Some(0),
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
            repeats: Some(1),
            null_repeats: None,
            alpha: None,
            timeout_secs: Some(5),
            persist_breakdown: Some(false),
            paradigm: None,
            status: None,
            hypothesis: None,
            evidence_summary: None,
            failure_reason: None,
            baseline_score: None,
            achieved_score: None,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("probe branch default script");
    assert!(probe_branch.decompose.is_some());

    let probe_abs = backend
        .probe(ProbeParams {
            run_id: init.run_id,
            mode: ProbeModeArg::Decompose,
            target_path: Some(ws.join("solver.py").to_string_lossy().into_owned()),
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
            repeats: Some(1),
            null_repeats: None,
            alpha: None,
            timeout_secs: Some(5),
            persist_breakdown: Some(false),
            paradigm: None,
            status: None,
            hypothesis: None,
            evidence_summary: None,
            failure_reason: None,
            baseline_score: None,
            achieved_score: None,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("probe absolute target_path");
    assert!(probe_abs.decompose.is_some());
}

#[tokio::test]
async fn cross_dataset_re_evaluation_mints_distinct_measurement_ids_and_preserves_search_trial_score()
 {
    let (ws, _wg) = temp_dir("xds-ws");
    let (st, _sg) = temp_dir("xds-st");
    let seed_code = "# EVOLVE-PARAM(alpha, type=int, low=1, high=10)\nALPHA = 1\ndef solve(x):\n    return x + ALPHA\n";
    fs::write(ws.join("main.py"), seed_code).unwrap();
    init_git_repo(&ws);

    let backend = EngineMcpBackend::new(&st);
    let protocol_spec = ProtocolContractDto {
        contract_version: 1,
        dataset_splits: BTreeMap::from([
            ("dev".to_owned(), format!("sha256:{}", "a".repeat(64))),
            ("val".to_owned(), format!("sha256:{}", "b".repeat(64))),
        ]),
        environment_id: "xds-test-env".to_owned(),
        timing_config: BTreeMap::from([("rounds".to_owned(), json!(6))]),
        primary_metric: "combined_score".to_owned(),
        maximize: true,
        metric_unit: "score".to_owned(),
        required_metrics: vec!["combined_score".to_owned()],
        statistical_method: "paired_t_and_wilcoxon".to_owned(),
        require_verified_manifest: true,
        require_null_ablation: false,
    };
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("cross-dataset-isolation".to_owned()),
            preset: Some(PresetArg::Adaptive),
            feature_dimensions: vec!["complexity".to_owned()],
            execution_mode: Some(ExecutionModeArg::External),
            external_run_id: Some("ops-xds".to_owned()),
            competition_id: Some("xds-comp".to_owned()),
            protocol_spec: Some(protocol_spec),
            paired_interleaved_eval: Some(true),
            paired_abba_repeats: Some(3),
            disable_novelty_gate: Some(true),
            ..Default::default()
        })
        .await
        .expect("external run_init");
    let proto_hash = init.protocol_hash.clone().expect("protocol_hash");
    let client_id = "xds-worker";
    let claim = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            request_id: Some("xds-claim".to_owned()),
            client_id: Some(client_id.to_owned()),
            ttl_secs: 300,
            ..Default::default()
        })
        .await
        .expect("claim_lease");
    let epoch = claim.lease_epoch.expect("lease_epoch");

    let mk_manifest = |content: &str| ExternalManifestEntryDto {
        relative_path: "main.py".to_owned(),
        file_kind: Some("file".to_owned()),
        executable: Some(json!(0)),
        byte_len: content.len() as u64,
        sha256: sha256_hex(content.as_bytes()),
    };

    // 1. Seed baseline.
    let seed_frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            request_id: Some("xds-freeze-seed".to_owned()),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), seed_code.to_owned())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "seed baseline".to_owned(),
            is_seed: true,
            ..Default::default()
        })
        .await
        .expect("freeze seed");
    let seed_prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            request_id: Some("xds-prep-seed".to_owned()),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some("eval-seed".to_owned()),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            source_hash: Some(seed_frozen.source_hash.clone()),
            expected_execution_hash: Some(seed_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .expect("prepare seed");
    backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("xds-commit-seed".to_owned()),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: seed_prep.attempt.unwrap().attempt_id,
            job_id: Some("job-seed".to_owned()),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            primary_score: Some(50.0),
            score_unit: Some("score".to_owned()),
            scalar_scores: BTreeMap::from([
                ("combined_score".to_owned(), 50.0),
                ("complexity".to_owned(), 10.0),
            ]),
            duration_ms: 100,
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(seed_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![mk_manifest(seed_code)]),
            candidate_samples: vec![49.9, 50.0, 50.1, 49.95, 50.05, 50.0],
            ..Default::default()
        })
        .await
        .expect("commit seed");

    // 2. Ask a TPE trial and freeze one candidate bound to it.
    let suggestion = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            source_path: None,
            branch_index: None,
            algorithm: Some("sobol".to_owned()),
            params: None,
            request_id: Some("xds-tpe-ask".to_owned()),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            expected_revision: None,
            protocol_hash: Some(proto_hash.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            dataset_version: None,
            n_startup_trials: Some(1),
            ..Default::default()
        })
        .await
        .expect("tpe_suggest");
    let trial_id = suggestion.trial_id;
    let alpha_val = suggestion
        .params
        .get("alpha")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(5);
    let cand_code = format!(
        "# EVOLVE-PARAM(alpha, type=int, low=1, high=10)\nALPHA = {alpha_val}\ndef solve(x):\n    return x + ALPHA\n"
    );
    let cand_frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            request_id: Some("xds-freeze-cand".to_owned()),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            tpe_trial_id: Some(trial_id),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), cand_code.clone())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "search trial candidate".to_owned(),
            ..Default::default()
        })
        .await
        .expect("freeze candidate");

    // 3. First attempt (search split, score = 100.0) binds and settles the TPE trial.
    let prep_search = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            request_id: Some("xds-prep-search".to_owned()),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some("eval-search-ds".to_owned()),
            candidate_id: Some(cand_frozen.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            trial_id: Some(trial_id),
            source_hash: Some(cand_frozen.source_hash.clone()),
            expected_execution_hash: Some(cand_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .expect("prepare search attempt");
    let receipt_search = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("xds-commit-search".to_owned()),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: prep_search.attempt.unwrap().attempt_id,
            job_id: Some("job-search".to_owned()),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(100.0),
            score_unit: Some("score".to_owned()),
            scalar_scores: BTreeMap::from([
                ("combined_score".to_owned(), 100.0),
                ("complexity".to_owned(), 10.0),
            ]),
            duration_ms: 110,
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![mk_manifest(&cand_code)]),
            baseline_runtime_hash: Some(seed_frozen.expected_execution_hash.clone()),
            baseline_runtime_entries: Some(vec![mk_manifest(seed_code)]),
            candidate_samples: vec![99.8, 100.0, 100.2, 99.9, 100.1, 100.0],
            baseline_samples: vec![49.9, 50.0, 50.1, 49.95, 50.05, 50.0],
            ..Default::default()
        })
        .await
        .expect("commit search attempt");

    // 4. Second attempt (validation split reusing candidate, protocol_hash, and trial_id, score = 42.0).
    let prep_val = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            request_id: Some("xds-prep-val".to_owned()),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some("eval-val-ds".to_owned()),
            candidate_id: Some(cand_frozen.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            trial_id: Some(trial_id),
            source_hash: Some(cand_frozen.source_hash.clone()),
            expected_execution_hash: Some(cand_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .expect("prepare validation attempt");
    let receipt_val = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("xds-commit-val".to_owned()),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: prep_val.attempt.unwrap().attempt_id,
            job_id: Some("job-val".to_owned()),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash,
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(42.0),
            score_unit: Some("score".to_owned()),
            scalar_scores: BTreeMap::from([
                ("combined_score".to_owned(), 42.0),
                ("complexity".to_owned(), 10.0),
            ]),
            duration_ms: 115,
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(cand_frozen.expected_execution_hash),
            candidate_runtime_entries: Some(vec![mk_manifest(&cand_code)]),
            baseline_runtime_hash: Some(seed_frozen.expected_execution_hash),
            baseline_runtime_entries: Some(vec![mk_manifest(seed_code)]),
            candidate_samples: vec![41.8, 42.0, 42.2, 41.9, 42.1, 42.0],
            baseline_samples: vec![49.9, 50.0, 50.1, 49.95, 50.05, 50.0],
            ..Default::default()
        })
        .await
        .expect("commit validation attempt");

    // Distinct per-attempt measurement IDs must be minted even for the same frozen candidate.
    assert!(receipt_search.measurement_id.is_some());
    assert!(receipt_val.measurement_id.is_some());
    assert_ne!(
        receipt_search.measurement_id, receipt_val.measurement_id,
        "multiple evaluation attempts of one candidate must not collide on measurement_id"
    );
    // Validation receipt retains trial_id for audit lineage...
    assert_eq!(receipt_val.trial_id, Some(trial_id));

    // ...while the persisted TPE trial retains its original search score (100.0, NOT 42.0).
    let store = brachis_core::storage::SqliteStore::open_read_only(st.join("brachis.db"))
        .expect("open brachis.db");
    let trials = store
        .list_tpe_trials(&brachis_core::RunId::from(init.run_id))
        .expect("list_tpe_trials");
    let saved = trials
        .iter()
        .find(|t| t.trial_id == trial_id)
        .expect("saved trial");
    assert_eq!(
        saved.score,
        Some(100.0),
        "secondary validation attempt must not overwrite the search trial's original score"
    );
}
