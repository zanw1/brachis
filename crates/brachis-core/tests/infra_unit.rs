//! Integration and unit verification suite for `brachis-core` infrastructure modules:
//! storage (WAL SQLite, JSONL ledger, SHA-256 blobs, single-writer actor), git worktree DAG,
//! `wait4` process-group timing & zombie-free kill, macOS Seatbelt sandbox, Python bridge,
//! make.fun runner, statistical gates Monte Carlo null calibration, and yardstick fidelity.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use rand::SeedableRng;
use rand::distr::Distribution;
use rand::rngs::StdRng;
use rand_chacha::ChaCha8Rng;
use statrs::distribution::Normal;

use brachis_core::config::EvolutionConfig;
use brachis_core::eval::gates::{
    CompositeGate, HardScalarRatchet, InfoClockEProcess, NullModelAblationGate, mann_whitney_u,
    welch_ttest,
};
use brachis_core::eval::makefun::{MakefunConfig, MakefunRunner, check_compliance, harmonic_mean};
use brachis_core::eval::profiler::{parse_staged_json_hotspots, profile_python_script};
use brachis_core::eval::protocol::JsonProtocolEvaluator;
use brachis_core::eval::python_bridge::PythonBridgeEvaluator;
use brachis_core::eval::sandbox::{SandboxProfile, query_process_memory_bytes, seatbelt_available};
use brachis_core::eval::timing::{
    ProcessSpec, normalize_max_rss_bytes, run_timed_process_blocking,
};
use brachis_core::eval::yardstick::{YardstickRegistry, kendall_tau_b, spearman_rho};
use brachis_core::model::{
    CandidateId, CommitMeta, EvalEvidence, EvalReport, EvalStatus, EvalTier, GateDecision,
    GlobalProgress, IntegrityChecks, IslandId, MeasurementTensor, Program, Proposal, RunId,
    ScopePolicy, VariationOpKind,
};
use brachis_core::storage::actor::{CandidateCommitBundle, PersistenceConfig, PersistenceHandle};
use brachis_core::storage::blobs::{BlobStore, EXTERNALIZE_THRESHOLD_BYTES};
use brachis_core::storage::ledger::JsonlLedger;
use brachis_core::storage::sqlite::{CandidateQuery, MapEliteCellRow, RunRecord, SqliteStore};
use brachis_core::traits::{AcceptanceGate, EvalPipeline, ForensicLedger, GitOidRef};
use brachis_core::workspace::{GitWorktreeConfig, GitWorktreeStore, check_scope_violations};

fn temp_dir(prefix: &str) -> TempDirGuard {
    let path = std::env::temp_dir().join(format!("Brachis-{prefix}-{}", uuid::Uuid::now_v7()));
    fs::create_dir_all(&path).expect("create temp dir");
    TempDirGuard(path)
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sample_run(run_id: &RunId) -> RunRecord {
    let now = Utc::now();
    RunRecord {
        id: run_id.clone(),
        name: Some("infra-test".to_owned()),
        preset: "hybrid".to_owned(),
        status: "running".to_owned(),
        config: EvolutionConfig::default(),
        workspace_dir: "/tmp/ws".to_owned(),
        baseline_score: Some(0.0),
        best_score: Some(0.0),
        best_candidate_id: None,
        iteration: 0,
        max_iterations: 1000,
        total_evaluations: 0,
        accepted_count: 0,
        rejected_count: 0,
        stagnation_steps: 0,
        total_cost_usd: 0.0,
        git_accepted_oid: None,
        created_at: now,
        updated_at: now,
    }
}

fn sample_program(run_id: &RunId, idx: u64, score: f64, code: String) -> Program {
    let id = CandidateId::new();
    let hash = BlobStore::sha256_hex(code.as_bytes());
    let mut metrics = BTreeMap::new();
    metrics.insert("combined_score".to_owned(), score);
    Program {
        id,
        run_id: run_id.clone(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new((idx % 3) as usize),
        generation: idx / 3,
        iteration_found: idx,
        code,
        language: "python".to_owned(),
        code_hash: hash,
        git_oid: None,
        metrics,
        features: BTreeMap::new(),
        eval_report: Some(EvalReport {
            candidate_id: id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(score),
            measurements: MeasurementTensor::default(),
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 10,
            evaluated_at: Utc::now(),
            error_message: None,
        }),
        variation_op: Some(VariationOpKind::Diff),
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: brachis_core::AcceptanceState::Pending,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    }
}

#[test]
fn sqlite_schema_has_all_10_tables() {
    let store = SqliteStore::open_in_memory().expect("in-memory sqlite");
    let tables = store.table_names().expect("table names");
    for expected in [
        "bandit_states",
        "candidates",
        "insights",
        "islands",
        "map_elites_cells",
        "measurements",
        "pareto_frontier",
        "runs",
        "strategy_history",
        "tpe_trials",
    ] {
        assert!(
            tables.iter().any(|t| t == expected),
            "missing table {expected}, got {tables:?}"
        );
    }
}

#[test]
fn blob_store_externalizes_large_payloads_and_rejects_traversal() {
    let tmp = temp_dir("blobs");
    let run_id = RunId::from_slug("run-blob-1");
    let blobs = BlobStore::open(&tmp.0, &run_id).expect("open blobs");
    let small = "print('hi')";
    let (inline, hash) = blobs.maybe_externalize_str(small).expect("small");
    assert_eq!(inline.as_deref(), Some(small));
    assert!(hash.is_none());

    let large = "x".repeat(EXTERNALIZE_THRESHOLD_BYTES + 1024);
    let (inline, hash) = blobs.maybe_externalize_str(&large).expect("large");
    assert!(inline.is_none());
    let h = hash.expect("blob hash");
    assert_eq!(blobs.get_str(&h).expect("read blob"), large);

    assert!(blobs.get_bytes("../etc/passwd").is_err());
    assert!(blobs.get_bytes("not-a-sha").is_err());
}

#[tokio::test]
async fn concurrent_1000_write_wal_and_jsonl_replay_consistency() {
    let tmp = temp_dir("persist-1000");
    let run_id = RunId::from_slug("concurrent-1k");
    let handle = PersistenceHandle::spawn(PersistenceConfig::from_state_dir(&tmp.0))
        .expect("spawn persistence actor");

    handle
        .upsert_run(sample_run(&run_id))
        .await
        .expect("seed run");

    let shared = Arc::new(handle.clone());
    let mut tasks = Vec::new();
    let workers = 8usize;
    let per_worker = 125usize; // 8 * 125 = 1000 candidate bundles
    for w in 0..workers {
        let h = Arc::clone(&shared);
        let rid = run_id.clone();
        tasks.push(tokio::spawn(async move {
            for i in 0..per_worker {
                let idx = (w * per_worker + i) as u64 + 1;
                let score = idx as f64 * 0.01;
                let code = if idx.is_multiple_of(200) {
                    // Exercise >64KB blob externalization inside concurrent writes too.
                    "a".repeat(EXTERNALIZE_THRESHOLD_BYTES + 512)
                } else {
                    format!("def f_{idx}(): return {idx}\n")
                };
                let prog = sample_program(&rid, idx, score, code);
                let report = prog.eval_report.clone().unwrap();
                let cell = MapEliteCellRow {
                    run_id: rid.clone(),
                    island_id: prog.island_id,
                    cell_key: format!("{}:{}", idx % 5, idx % 4),
                    candidate_id: prog.id,
                    score,
                    features: BTreeMap::new(),
                    updated_at: Utc::now(),
                };
                h.commit_bundle(CandidateCommitBundle::minimal(
                    rid.clone(),
                    prog,
                    Some(report),
                    Some(cell),
                    None,
                ))
                .await
                .expect("commit bundle");
            }
        }));
    }
    for t in tasks {
        t.await.expect("worker panicked");
    }

    handle.checkpoint(run_id.clone()).await.expect("checkpoint");

    // Verify SQLite read-only view, JSONL hash chain, and lossless replay match identically.
    let db_cands = handle
        .list_candidates(run_id.clone())
        .await
        .expect("list cands");
    assert_eq!(db_cands.len(), 1000);
    let db_meas = handle
        .count_measurements(run_id.clone())
        .await
        .expect("count meas");
    assert_eq!(db_meas, 1000);

    // Confirm externalized large blobs hydrate cleanly.
    let large_count = db_cands
        .iter()
        .filter(|p| p.code.len() == EXTERNALIZE_THRESHOLD_BYTES + 512)
        .count();
    assert_eq!(large_count, 5);

    let search = handle
        .search_candidates(
            run_id.clone(),
            CandidateQuery {
                min_score: Some(9.5),
                limit: 100,
                ..CandidateQuery::default()
            },
        )
        .await
        .expect("search");
    assert!(search.len() >= 50);

    let replay = handle.replay(run_id.clone()).await;
    let chain_ok = handle.verify_chain(&run_id).await.expect("verify chain");
    assert!(
        chain_ok,
        "JSONL ledger hash chain must be intact; replay={:?}",
        replay.as_ref().err()
    );
    let replay = replay.expect("replay");
    assert_eq!(replay.candidates.len(), db_cands.len());
    assert_eq!(replay.measurements.len(), 1000);
    let expected_best = 1000.0 * 0.01;
    assert!((replay.best_score.unwrap() - expected_best).abs() < 1e-9);
    for c in &db_cands {
        let rc = replay.candidates.get(&c.id).expect("replayed candidate");
        assert_eq!(rc.code_hash, c.code_hash);
        assert_eq!(rc.code, c.code);
    }

    // Tamper check: corrupting one line breaks verify_chain.
    let ledger = JsonlLedger::new(&tmp.0);
    let lpath = ledger.ledger_path(&run_id);
    let mut text = fs::read_to_string(&lpath).expect("read ledger");
    text = text.replacen("def f_1", "def f_X", 1);
    fs::write(&lpath, text).expect("tamper ledger");
    assert!(!handle.verify_chain(&run_id).await.expect("verify tampered"));

    handle.shutdown().await.expect("shutdown");
}

#[test]
fn git_worktree_dag_scope_and_ratchet() {
    let tmp = temp_dir("git-wt");
    let repo = tmp.0.join("repo");
    fs::create_dir_all(&repo).expect("mkdir repo");

    let git = |args: &[&str]| {
        let st = Command::new("git")
            .args(args)
            .current_dir(&repo)
            .status()
            .expect("spawn git");
        assert!(st.success(), "git {args:?} failed");
    };
    git(&["init", "-b", "main"]);
    git(&["config", "user.name", "test"]);
    git(&["config", "user.email", "test@local"]);
    fs::create_dir_all(repo.join("src")).expect("mkdir src");
    fs::write(repo.join("src/main.py"), "x = 1\n").expect("write main.py");
    fs::write(repo.join("README.md"), "doc\n").expect("write README");
    git(&["add", "-A"]);
    git(&["commit", "-m", "initial"]);

    let store = GitWorktreeStore::new(GitWorktreeConfig::new(&repo, tmp.0.join(".brachis")));
    let base = store.ensure_accepted_ref().expect("init accepted ref");
    let cid = CandidateId::new();
    let wt = store
        .create_worktree(cid, &GitOidRef::Oid(base.clone()))
        .expect("create worktree");

    // In-scope edit passes.
    fs::write(wt.worktree_path.join("src/main.py"), "x = 2\n").expect("edit main.py");
    let policy = ScopePolicy {
        allowed_paths: vec!["src/".to_owned()],
        forbidden_paths: vec!["src/secret.py".to_owned()],
        ..ScopePolicy::default()
    };
    let diff = store
        .verify_scope(&wt.worktree_path, &base, &policy)
        .expect("verify scope");
    assert!(diff.outside_scope_paths.is_empty());
    assert_eq!(diff.added_lines, 1);
    assert_eq!(diff.removed_lines, 1);
    assert!(diff.unified_diff.contains("-x = 1"));
    assert!(diff.unified_diff.contains("+x = 2"));

    // Out-of-scope edit flagged.
    fs::write(wt.worktree_path.join("README.md"), "tampered\n").expect("edit README");
    let bad_diff = store
        .verify_scope(&wt.worktree_path, &base, &policy)
        .expect("verify bad scope");
    assert_eq!(bad_diff.outside_scope_paths, vec!["README.md".to_owned()]);
    fs::write(wt.worktree_path.join("README.md"), "doc\n").expect("restore README");

    // Strict empty scope (evolution-kernel scope.py parity) rejects all edits and rejects `..`.
    let empty_policy = ScopePolicy::default();
    assert_eq!(
        check_scope_violations(&["src/a.py".to_owned()], &empty_policy, true),
        vec!["src/a.py".to_owned()]
    );
    assert_eq!(
        check_scope_violations(&["src/../etc/passwd".to_owned()], &policy, false),
        vec!["src/../etc/passwd".to_owned()]
    );

    let meta = CommitMeta {
        run_id: RunId::from_slug("r1"),
        candidate_id: Some(cid),
        island_id: Some(IslandId::new(0)),
        iteration: 1,
        score: Some(1.5),
        message: "candidate 1".to_owned(),
        tags: Vec::new(),
    };
    let cand_oid = store
        .commit_candidate(&wt, &meta)
        .expect("commit candidate");
    assert_ne!(cand_oid, base);
    let refs = store.list_candidate_refs().expect("list refs");
    assert_eq!(refs.len(), 1);
    assert_eq!(refs[0].1, cand_oid);

    // CAS ratchet promotion succeeds once and rejects stale expected_prev.
    store
        .promote_accepted(&cand_oid, Some(&base))
        .expect("promote");
    assert_eq!(
        store.accepted_oid().expect("accepted"),
        Some(cand_oid.clone())
    );
    assert!(store.promote_accepted(&base, Some(&base)).is_err());

    store.discard_worktree(&wt).expect("discard worktree");
    assert!(!wt.worktree_path.exists());
    let _ = store.prune().expect("prune");
}

#[test]
fn wait4_cpu_timing_and_maxrss_normalization() {
    let mut spec = ProcessSpec::new(
        "python3",
        vec![
            "-c".to_owned(),
            "s = 0\nfor i in range(400000):\n    s += i * i\nprint(s)\n".to_owned(),
        ],
    );
    spec.timeout = Duration::from_secs(10);
    let out = run_timed_process_blocking(&spec).expect("run python cpu");
    assert!(
        out.succeeded(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.total_cpu_us > 1_000,
        "expected measurable CPU us, got {}",
        out.total_cpu_us
    );
    assert!(
        out.max_rss_bytes > 1024 * 1024,
        "expected >1MB RSS, got {}",
        out.max_rss_bytes
    );

    #[cfg(target_os = "macos")]
    assert_eq!(normalize_max_rss_bytes(4096), 4096);
    #[cfg(target_os = "linux")]
    assert_eq!(normalize_max_rss_bytes(4096), 4096 * 1024);
}

#[test]
fn timeout_process_group_kill_leaves_no_live_grandchild_or_zombie() {
    let tmp = temp_dir("pg-kill");
    let pid_file = tmp.0.join("grandchild.pid");
    let script = format!(
        r#"import os, subprocess, sys, time
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open({:?}, "w").write(str(p.pid))
time.sleep(60)
"#,
        pid_file.to_string_lossy().into_owned()
    );
    let mut spec = ProcessSpec::new("python3", vec!["-c".to_owned(), script]);
    spec.timeout = Duration::from_millis(500);
    spec.grace_period = Duration::from_millis(100);

    let out = run_timed_process_blocking(&spec).expect("timed out run");
    assert!(out.timed_out);

    let gc_pid: i32 = fs::read_to_string(&pid_file)
        .expect("grandchild pid file written")
        .trim()
        .parse()
        .expect("parse pid");

    // Wait briefly for kernel process teardown after SIGKILL.
    std::thread::sleep(Duration::from_millis(100));
    let alive = unsafe { libc::kill(gc_pid, 0) } == 0;
    assert!(
        !alive,
        "grandchild pid {gc_pid} survived process-group kill!"
    );
}

#[test]
fn timeout_kills_sigterm_ignoring_grandchild_holding_pipes() {
    let tmp = temp_dir("pg-sigterm-ignore");
    let pid_file = tmp.0.join("grandchild.pid");
    let script = format!(
        r#"import subprocess, sys, time
gc_code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
p = subprocess.Popen([sys.executable, "-c", gc_code])
open({:?}, "w").write(str(p.pid))
time.sleep(30)
"#,
        pid_file.to_string_lossy().into_owned()
    );
    let mut spec = ProcessSpec::new("python3", vec!["-c".to_owned(), script]);
    spec.timeout = Duration::from_millis(300);
    spec.grace_period = Duration::from_millis(150);

    let start = std::time::Instant::now();
    let out = run_timed_process_blocking(&spec).expect("timed out run");
    let elapsed = start.elapsed();
    assert!(out.timed_out);
    assert!(
        elapsed < Duration::from_secs(2),
        "timeout stalled waiting on grandchild pipes: {elapsed:?}"
    );

    let gc_pid: i32 = fs::read_to_string(&pid_file)
        .expect("grandchild pid file written")
        .trim()
        .parse()
        .expect("parse pid");
    std::thread::sleep(Duration::from_millis(100));
    let alive = unsafe { libc::kill(gc_pid, 0) } == 0;
    assert!(!alive, "SIGTERM-ignoring grandchild pid {gc_pid} survived!");
}

#[test]
fn macos_seatbelt_blocks_external_write_and_network() {
    if !seatbelt_available() {
        eprintln!("skipping Seatbelt test: sandbox-exec unavailable");
        return;
    }
    let tmp = temp_dir("seatbelt");
    let allowed_dir = tmp.0.join("allowed");
    let forbidden_dir = tmp.0.join("forbidden");
    fs::create_dir_all(&allowed_dir).expect("mkdir allowed");
    fs::create_dir_all(&forbidden_dir).expect("mkdir forbidden");

    let script = format!(
        r#"import json, os, socket
res = {{}}
open({:?}, "w").write("ok")
res["allowed_ok"] = True
try:
    open({:?}, "w").write("escape")
    res["forbidden_blocked"] = False
except PermissionError:
    res["forbidden_blocked"] = True
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    s.connect(("1.1.1.1", 80))
    res["network_blocked"] = False
except OSError:
    res["network_blocked"] = True
print(json.dumps(res))
"#,
        allowed_dir.join("ok.txt").to_string_lossy().into_owned(),
        forbidden_dir.join("bad.txt").to_string_lossy().into_owned(),
    );

    let mut spec = ProcessSpec::new("python3", vec!["-c".to_owned(), script]);
    spec.cwd = Some(allowed_dir.clone());
    spec.sandbox = Some(SandboxProfile::restricted(vec![allowed_dir.clone()]));
    spec.timeout = Duration::from_secs(10);

    let out = run_timed_process_blocking(&spec).expect("run sandboxed python");
    assert!(
        out.succeeded(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("parse sandbox json");
    assert_eq!(parsed["allowed_ok"], true);
    assert_eq!(parsed["forbidden_blocked"], true);
    assert_eq!(parsed["network_blocked"], true);
    assert!(!forbidden_dir.join("bad.txt").exists());

    // Sanity check live physical memory query on our own process.
    let self_mem = query_process_memory_bytes(std::process::id() as libc::pid_t);
    assert!(self_mem.is_some_and(|b| b > 0));
}

#[tokio::test]
async fn protocol_evaluator_and_python_bridge_with_openevolve_shim() {
    let tmp = temp_dir("bridges");
    // 1. JSON stdio protocol evaluator
    let eval_script = tmp.0.join("proto_eval.py");
    fs::write(
        &eval_script,
        r#"import json, sys
req = json.loads(sys.stdin.read())
score = float(len(req["code"]))
print(json.dumps({"primary_score": score, "metrics": {"len": score}, "artifacts": {"ok": "yes"}}))
"#,
    )
    .expect("write proto eval");
    let proto = JsonProtocolEvaluator::new(
        "python3",
        vec![eval_script.to_string_lossy().into_owned()],
        Duration::from_secs(10),
        2,
    );
    let handle = brachis_core::model::SandboxHandle {
        id: "s1".to_owned(),
        worktree_path: tmp.0.clone(),
        branch: None,
        base_oid: brachis_core::model::GitOid::new("0000"),
        created_at: Utc::now(),
    };
    let proposal = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Seed,
        proposed_code: "abcdef".to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let report = proto
        .evaluate(&proposal, &handle, EvalTier::Fast)
        .await
        .expect("proto eval");
    assert_eq!(report.status, EvalStatus::Passed);
    assert_eq!(report.primary_score, Some(6.0));

    // 2. Python bridge against an OpenEvolve-style EvaluationResult + cascade evaluator
    let oe_eval = tmp.0.join("oe_eval.py");
    fs::write(
        &oe_eval,
        r#"from openevolve.evaluation_result import EvaluationResult
import importlib.util
def evaluate_stage1(path):
    spec = importlib.util.spec_from_file_location("cand", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    val = float(m.run())
    return EvaluationResult(metrics={"combined_score": val, "flag": True}, artifacts={"stage": "1"})
def evaluate_stage2(path):
    return EvaluationResult(metrics={"combined_score": 2.5, "bonus": 1.0}, artifacts={"stage": "2"})
"#,
    )
    .expect("write oe_eval");
    let bridge =
        PythonBridgeEvaluator::new(&oe_eval, Duration::from_secs(10)).with_cascade(true, vec![0.5]);

    let low = bridge
        .evaluate_code(
            CandidateId::new(),
            "def run(): return 0.2\n",
            Some(&tmp.0),
            EvalTier::Fast,
        )
        .await
        .expect("low eval");
    assert_eq!(low.status, EvalStatus::Passed);
    assert_eq!(low.primary_score, Some(0.2));
    assert!(!low.measurements.scalar_scores.contains_key("flag")); // bool excluded
    assert_eq!(
        low.evidence
            .artifacts
            .get("cascade_stopped_at")
            .map(String::as_str),
        Some("evaluate_stage1")
    );

    let high = bridge
        .evaluate_code(
            CandidateId::new(),
            "def run(): return 0.9\n",
            Some(&tmp.0),
            EvalTier::Full,
        )
        .await
        .expect("high eval");
    assert_eq!(high.primary_score, Some(2.5));
    assert_eq!(
        high.evidence.artifacts.get("stage").map(String::as_str),
        Some("2")
    );

    // 3. Also smoke-test the real upstream OpenEvolve function_minimization evaluator if present.
    let oe_example = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../references/openevolve/examples/function_minimization");
    let real_oe = oe_example.join("evaluator.py");
    let real_init = oe_example.join("initial_program.py");
    if real_oe.is_file() && real_init.is_file() {
        let code = fs::read_to_string(&real_init).expect("read initial_program.py");
        let real_bridge = PythonBridgeEvaluator::new(&real_oe, Duration::from_secs(15))
            .with_cascade(false, Vec::new());
        let rep = real_bridge
            .evaluate_code(CandidateId::new(), &code, None, EvalTier::Full)
            .await
            .expect("real openevolve bridge eval");
        assert_eq!(
            rep.status,
            EvalStatus::Passed,
            "err={:?} stderr={}",
            rep.error_message,
            rep.evidence.stderr
        );
        assert!(rep.primary_score.unwrap_or(0.0) > 0.5);
    }
}

#[test]
fn makefun_compliance_runner_and_profiler() {
    let tmp = temp_dir("makefun");
    let wt = tmp.0.join("proj");
    fs::create_dir_all(&wt).expect("mkdir proj");
    fs::write(
        wt.join("main.py"),
        r#"import sys
def work(n):
    s = 0
    for i in range(n):
        s += i * i
    return s
n = int(sys.stdin.read().strip() or "50000")
print(work(n))
"#,
    )
    .expect("write main.py");

    let cfg = MakefunConfig {
        warmup_runs: 1,
        timing_repeats: 3,
        sample_inputs: vec!["50000\n".to_owned()],
        check_determinism: true,
        ..MakefunConfig::default()
    };
    let rep = check_compliance(&wt, &cfg).expect("compliance ok");
    assert!(rep.ok);

    let runner = MakefunRunner::new(cfg.clone());
    let bench = runner.benchmark_dir(&wt).expect("benchmark");
    assert_eq!(bench.deterministic, Some(true));
    assert_eq!(bench.net_cpu_us_samples.len(), 3);
    assert_eq!(bench.oracle_failures, 0);

    // Forbidden token check + oracle mismatch repro saving
    let bad_dir = tmp.0.join("bad");
    fs::create_dir_all(&bad_dir).expect("mkdir bad");
    fs::write(bad_dir.join("main.py"), "import ctypes\nprint('x')\n").expect("write bad");
    let bad_rep = check_compliance(&bad_dir, &cfg).expect("bad compliance");
    assert!(!bad_rep.ok);
    assert!(bad_rep.violations.iter().any(|v| v.contains("ctypes")));

    // Harmonic mean sanity
    let hm = harmonic_mean(&[2.0, 4.0]).expect("hm");
    assert!((hm - 8.0 / 3.0).abs() < 1e-9);

    // Profiler: staged JSON + cProfile
    let staged =
        parse_staged_json_hotspots(r#"{"stages":{"parse":10.0,"solve":80.0,"emit":10.0}}"#)
            .expect("staged json");
    assert_eq!(staged.hotspots[0].function, "solve");
    assert!((staged.hotspots[0].pct_time - 80.0).abs() < 1e-6);

    let prof = profile_python_script(
        "python3",
        &wt.join("main.py"),
        Some(&wt),
        Duration::from_secs(10),
        false,
    )
    .expect("cProfile");
    assert!(!prof.hotspots.is_empty());
    assert!(prof.hotspots.len() <= 5);
}

#[test]
fn statistical_gates_monte_carlo_null_calibration() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xE01F_CAFE_2026);
    let mut std_rng = StdRng::seed_from_u64(0xBEEF_0042);
    let normal = Normal::new(0.0, 1.0).expect("normal");

    let trials = 1_000usize;
    let n = 15usize;
    let alpha = 0.05;

    let mut welch_fp = 0usize;
    let mut mw_fp = 0usize;
    let mut eproc_fp = 0usize;

    for _ in 0..trials {
        let a: Vec<f64> = (0..n).map(|_| normal.sample(&mut rng)).collect();
        let b: Vec<f64> = (0..n).map(|_| normal.sample(&mut std_rng)).collect();
        if welch_ttest(&a, &b, alpha, true, true).unwrap().significant {
            welch_fp += 1;
        }
        if mann_whitney_u(&a, &b, alpha, true, true)
            .unwrap()
            .significant
        {
            mw_fp += 1;
        }
        let mut ep = InfoClockEProcess::new(4.0, alpha, 1.0, true);
        let mut crossed = false;
        for step_idx in 0..20 {
            let z = if step_idx < a.len() {
                (a[step_idx] - b[step_idx]) / 2.0_f64.sqrt()
            } else {
                normal.sample(&mut rng)
            };
            if ep.observe(z).rejected_null {
                crossed = true;
                break;
            }
        }
        if crossed {
            eproc_fp += 1;
        }
    }

    let welch_rate = welch_fp as f64 / trials as f64;
    let mw_rate = mw_fp as f64 / trials as f64;
    let eproc_rate = eproc_fp as f64 / trials as f64;
    eprintln!(
        "null calibration (1000 trials, alpha=0.05): welch={welch_rate:.4}, mw_u={mw_rate:.4}, eproc={eproc_rate:.4}"
    );
    assert!(
        (0.03..=0.07).contains(&welch_rate),
        "Welch null FP rate {welch_rate} outside [0.03, 0.07]"
    );
    assert!(
        (0.03..=0.07).contains(&mw_rate),
        "Mann-Whitney null FP rate {mw_rate} outside [0.03, 0.07]"
    );
    assert!(
        eproc_rate <= 0.05,
        "InfoClockEProcess null FP rate {eproc_rate} exceeded 0.05"
    );

    // Real positive effect detected by all three gates.
    let treated: Vec<f64> = (0..25).map(|i| 3.0 + (i % 3) as f64 * 0.1).collect();
    let control: Vec<f64> = (0..25).map(|i| (i % 3) as f64 * 0.1).collect();
    assert!(
        welch_ttest(&treated, &control, alpha, true, true)
            .unwrap()
            .significant
    );
    assert!(
        mann_whitney_u(&treated, &control, alpha, true, true)
            .unwrap()
            .significant
    );
    let mut ep = InfoClockEProcess::new(4.0, alpha, 1.0, true);
    let diffs: Vec<f64> = treated.iter().zip(&control).map(|(x, y)| x - y).collect();
    assert!(ep.test_sequence(&diffs).rejected_null);

    // CompositeGate + NullModelAblationGate
    let rid = RunId::from_slug("g");
    let prog = sample_program(&rid, 1, 1.0, "x=1".to_owned());
    let mut report = prog.eval_report.clone().unwrap();
    report.integrity.null_model_delta = Some(0.42);
    let progress = GlobalProgress {
        run_id: rid,
        iteration: 1,
        max_iterations: 10,
        total_evaluations: 1,
        accepted_count: 0,
        rejected_count: 0,
        best_score: Some(0.5),
        best_candidate_id: None,
        best_observed_score: Some(0.5),
        best_observed_candidate_id: None,
        baseline_score: Some(0.5),
        stagnation_steps: 0,
        total_cost_usd: 0.0,
        islands: Vec::new(),
    };
    let gate = CompositeGate::new()
        .push(HardScalarRatchet::default())
        .push(NullModelAblationGate::default());
    match gate.decide(&prog, &report, &progress) {
        GateDecision::Reject { hard_stop, .. } => assert!(hard_stop),
        other => panic!("expected hard-stop reject, got {other:?}"),
    }
}

#[test]
fn yardstick_registry_detects_rank_drift() {
    assert!((kendall_tau_b(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0]) - 1.0).abs() < 1e-9);
    assert!((spearman_rho(&[1.0, 2.0, 3.0, 4.0], &[4.0, 3.0, 2.0, 1.0]) + 1.0).abs() < 1e-9);

    let mut reg = YardstickRegistry::new();
    reg.register("fast-proxy", EvalTier::Fast, 0.5, 5);
    for (p, r) in [(1.0, 4.0), (2.0, 3.0), (3.0, 2.0), (4.0, 1.0), (5.0, 0.5)] {
        reg.record_pair("fast-proxy", p, r);
    }
    assert!(!reg.is_active("fast-proxy"));
    let fid = reg.fidelity("fast-proxy").expect("fidelity");
    assert!(!fid.is_reliable);
    assert!(fid.rank_correlation < -0.9);
}

#[tokio::test]
async fn governor_all_12_presets_and_lifecycle() {
    use brachis_core::config::Preset;
    use brachis_core::governor::{EngineHandle, MAX_HANDOFF_BRIEF_BYTES, preset_profile};
    use brachis_core::tuner::TunerAlgorithm;

    let tmp = temp_dir("gov");
    let cfg = EvolutionConfig {
        run_name: Some("gov-life".to_owned()),
        preset: Preset::Adaptive,
        max_iterations: 20,
        workspace_dir: tmp.0.clone(),
        state_dir: tmp.0.join(".brachis"),
        ..EvolutionConfig::default()
    };

    // All 12 preset profiles construct cleanly.
    for &p in Preset::all() {
        let prof = preset_profile(p, &cfg);
        assert_eq!(prof.preset, p);
    }

    let handle = EngineHandle::init_run(cfg.clone()).await.expect("init_run");
    let ticket1 = handle.next_task().await.expect("next_task 1");
    let prop1 = Proposal {
        id: CandidateId::new(),
        parent_id: ticket1.selection.parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: ticket1.island_id,
        variation_op: VariationOpKind::Seed,
        proposed_code: "# EVOLVE-BLOCK-START\nx = 1.0 # EVOLVE-PARAM(x, low=0.0, high=10.0, type=float)\n# EVOLVE-BLOCK-END\n".to_owned(),
        diff_patch: None,
        rationale: Some("seed".to_owned()),
        thought: None,
        model: None,
        cost_usd: Some(0.01),
        latency_ms: Some(12),
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let rep1 = EvalReport {
        candidate_id: prop1.id,
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(1.0),
        measurements: MeasurementTensor::default(),
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 10,
        evaluated_at: Utc::now(),
        error_message: None,
    };
    let res1 = handle
        .evaluate_and_commit(prop1.clone(), Some(rep1))
        .await
        .expect("commit 1");
    assert!(matches!(
        res1.decision,
        GateDecision::Accept {
            is_new_best: true,
            ..
        }
    ));
    assert_eq!(res1.progress.best_score, Some(1.0));

    // Improved candidate accepted.
    let prop2 = Proposal {
        id: CandidateId::new(),
        parent_id: Some(prop1.id),
        secondary_parent_ids: Vec::new(),
        island_id: ticket1.island_id,
        variation_op: VariationOpKind::Diff,
        proposed_code: "# EVOLVE-BLOCK-START\nx = 3.5 # EVOLVE-PARAM(x, low=0.0, high=10.0, type=float)\n# EVOLVE-BLOCK-END\n".to_owned(),
        diff_patch: None,
        rationale: Some("improve".to_owned()),
        thought: None,
        model: None,
        cost_usd: Some(0.02),
        latency_ms: Some(15),
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let rep2 = EvalReport {
        candidate_id: prop2.id,
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(3.5),
        measurements: MeasurementTensor::default(),
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 10,
        evaluated_at: Utc::now(),
        error_message: None,
    };
    let res2 = handle
        .evaluate_and_commit(prop2.clone(), Some(rep2))
        .await
        .expect("commit 2");
    assert!(matches!(
        res2.decision,
        GateDecision::Accept {
            is_new_best: true,
            ..
        }
    ));

    // Diff + TPE suggest + brief + checkpoint + replay + reopen.
    let diff = handle
        .get_diff(prop2.id, Some(prop1.id))
        .await
        .expect("diff");
    assert!(diff.blocks_intact);
    assert!(diff.added_lines >= 1);

    let (trial, code_opt) = handle
        .tpe_suggest(
            Some(&prop2.proposed_code),
            None,
            TunerAlgorithm::MultivariateTpe,
        )
        .await
        .expect("tpe_suggest");
    assert!(trial.params.contains_key("x"));
    assert!(code_opt.is_some());

    let brief = handle.handoff_brief().await.expect("handoff_brief");
    assert!(brief.len() <= MAX_HANDOFF_BRIEF_BYTES);
    assert!(brief.contains("3.500000"));

    handle.checkpoint().await.expect("checkpoint");
    let replay = handle.replay().await.expect("replay");
    assert_eq!(replay.candidates.len(), 2);

    let reopened = EngineHandle::open_run(&cfg.state_dir, handle.run_id().clone())
        .await
        .expect("open_run");
    let st = reopened.status().await.expect("status");
    assert_eq!(st.best_score, Some(3.5));
    assert_eq!(st.accepted_count, 2);

    // Round 1A parity regression: hard_stop reject (null-model reward leak) must NOT enter archive.
    let cheat = Proposal {
        id: CandidateId::new(),
        parent_id: Some(prop2.id),
        secondary_parent_ids: Vec::new(),
        island_id: ticket1.island_id,
        variation_op: VariationOpKind::Diff,
        proposed_code: "# EVOLVE-BLOCK-START\nx = 9.9 # EVOLVE-PARAM(x, low=0.0, high=10.0, type=float)\n# EVOLVE-BLOCK-END\n".to_owned(),
        diff_patch: None,
        rationale: Some("cheat".to_owned()),
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let cheat_rep = EvalReport {
        candidate_id: cheat.id,
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(9.9),
        measurements: MeasurementTensor::default(),
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks {
            null_model_delta: Some(0.42),
            ..IntegrityChecks::default()
        },
        duration_ms: 5,
        evaluated_at: Utc::now(),
        error_message: None,
    };
    let cheat_res = reopened
        .evaluate_and_commit(cheat.clone(), Some(cheat_rep))
        .await
        .expect("cheat commit");
    assert!(matches!(
        cheat_res.decision,
        GateDecision::Reject {
            hard_stop: true,
            ..
        }
    ));
    assert!(cheat_res.admit.is_none());
}

#[tokio::test]
async fn python_bridge_nan_and_stage2_failure_parity() {
    let tmp = temp_dir("bridge-parity");
    let eval_py = tmp.0.join("parity_eval.py");
    fs::write(
        &eval_py,
        r#"import math
from openevolve.evaluation_result import EvaluationResult
def evaluate_stage1(path):
    code = open(path).read()
    if "NAN_CS" in code:
        return EvaluationResult(metrics={"combined_score": float("nan"), "acc": 0.9})
    if "STAGE1_FLAG_FAIL" in code:
        return EvaluationResult(metrics={"combined_score": 0.9, "stage1_passed": False})
    return EvaluationResult(metrics={"combined_score": 0.8})
def evaluate_stage2(path):
    code = open(path).read()
    if "STAGE2_BOOM" in code:
        raise RuntimeError("boom in stage2")
    return EvaluationResult(metrics={"combined_score": 1.2})
"#,
    )
    .expect("write parity_eval.py");

    let bridge =
        PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(10)).with_cascade(true, vec![0.5]);

    let nan_rep = bridge
        .evaluate_code(
            CandidateId::new(),
            "# NAN_CS\n",
            Some(&tmp.0),
            EvalTier::Fast,
        )
        .await
        .expect("nan eval");
    assert_eq!(nan_rep.status, EvalStatus::Failed);
    assert_eq!(nan_rep.primary_score, None);

    let flag_rep = bridge
        .evaluate_code(
            CandidateId::new(),
            "# STAGE1_FLAG_FAIL\n",
            Some(&tmp.0),
            EvalTier::Fast,
        )
        .await
        .expect("flag fail eval");
    assert_eq!(flag_rep.status, EvalStatus::Failed);
    assert_eq!(
        flag_rep
            .evidence
            .artifacts
            .get("cascade_stopped_at")
            .map(String::as_str),
        Some("evaluate_stage1")
    );

    let boom_rep = bridge
        .evaluate_code(
            CandidateId::new(),
            "# STAGE2_BOOM\n",
            Some(&tmp.0),
            EvalTier::Full,
        )
        .await
        .expect("stage2 boom eval");
    assert_eq!(boom_rep.status, EvalStatus::Failed);
    // Must not retain stale stage-1 combined_score=0.8.
    assert_eq!(boom_rep.primary_score, Some(0.0));
    assert_eq!(
        boom_rep
            .evidence
            .artifacts
            .get("cascade_failed_stage")
            .map(String::as_str),
        Some("evaluate_stage2")
    );
}

#[test]
fn preset_toml_round_trip_and_aliases() {
    use brachis_core::config::Preset;

    for &preset in Preset::all() {
        let cfg = EvolutionConfig {
            preset,
            ..EvolutionConfig::default()
        };
        let toml_str = cfg.to_toml_string().expect("serialize toml");
        let parsed = EvolutionConfig::from_toml_str(&toml_str).expect("deserialize toml");
        assert_eq!(parsed.preset, preset);
        let disp = preset.to_string();
        let from_disp = EvolutionConfig::from_toml_str(&format!("preset = \"{disp}\"\n"))
            .expect("parse Display form");
        assert_eq!(from_disp.preset, preset);
        assert_eq!(disp.parse::<Preset>().expect("FromStr Display"), preset);
    }

    for (raw, expected) in [
        ("hybrid", Preset::Adaptive),
        ("openevolve", Preset::Adaptive),
        ("open_evolve", Preset::Adaptive),
        ("shinkaevolve", Preset::Adaptive),
        ("shinka_evolve", Preset::Adaptive),
        ("adaevolve", Preset::Adaptive),
        ("ada_evolve", Preset::Adaptive),
        ("evox", Preset::Adaptive),
        ("evo_x", Preset::Adaptive),
        ("skyopt", Preset::Adaptive),
        ("sky_opt", Preset::Adaptive),
        ("eoh", Preset::Breakthrough),
        ("eo_h", Preset::Breakthrough),
        ("reevo", Preset::Breakthrough),
        ("re_evo", Preset::Breakthrough),
        ("mctsahd", Preset::Breakthrough),
        ("mcts_ahd", Preset::Breakthrough),
        ("auto_research", Preset::MicroKernel),
        ("evolutionkernel", Preset::MicroKernel),
        ("gepa", Preset::Portfolio),
    ] {
        let cfg = EvolutionConfig::from_toml_str(&format!("preset = \"{raw}\"\n"))
            .unwrap_or_else(|e| panic!("failed to parse preset alias {raw:?}: {e}"));
        assert_eq!(cfg.preset, expected);
    }
}

#[tokio::test]
async fn sandbox_trusted_host_and_unix_socket_allowlist() {
    use brachis_core::config::SandboxMode;
    use brachis_core::governor::Governor;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;

    if !seatbelt_available() {
        eprintln!("skipping Seatbelt AF_UNIX test: sandbox-exec unavailable");
        return;
    }

    let tmp = temp_dir("unix-sock");
    let short_sock = std::env::temp_dir().join(format!(
        "ev-s-{}.sock",
        &uuid::Uuid::now_v7().simple().to_string()[..12]
    ));
    let _sock_guard = TempDirGuard(short_sock.clone());
    let sock_path = short_sock;
    let listener = UnixListener::bind(&sock_path).expect("bind unix socket");
    listener.set_nonblocking(true).expect("nonblocking");
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let srv = std::thread::spawn(move || {
        while !stop_srv.load(std::sync::atomic::Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = [0u8; 4];
                    if stream.read(&mut buf).is_ok() {
                        let _ = stream.write_all(b"pong");
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let eval_py = tmp.0.join("sock_eval.py");
    let sock_lit = sock_path.to_string_lossy().into_owned();
    fs::write(
        &eval_py,
        format!(
            r#"import json, socket
def evaluate(_path):
    res = {{}}
    try:
        u = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        u.settimeout(2.0)
        u.connect({sock_lit:?})
        u.sendall(b"ping")
        res["unix"] = u.recv(4).decode()
        u.close()
    except OSError as e:
        res["unix_err"] = type(e).__name__
    try:
        t = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        t.settimeout(0.4)
        t.connect(("1.1.1.1", 80))
        res["tcp_blocked"] = False
    except OSError:
        res["tcp_blocked"] = True
    score = 1.0 if res.get("unix") == "pong" else 0.0
    return {{"combined_score": score, "artifacts": {{"probe": json.dumps(res)}}}}
"#
        ),
    )
    .expect("write sock_eval.py");

    let base_dir = tmp.0.clone();
    let run_mode = |mode: SandboxMode, allow_sockets: Vec<PathBuf>| {
        let eval_py = eval_py.clone();
        let ws = base_dir.clone();
        let st = base_dir.join(format!("state-{}-{}", mode.as_str(), allow_sockets.len()));
        async move {
            let mut cfg = EvolutionConfig {
                workspace_dir: ws.clone(),
                state_dir: st,
                evaluator_file: Some(eval_py),
                ..EvolutionConfig::default()
            };
            cfg.evaluator.sandbox_mode = mode;
            cfg.evaluator.allow_unix_sockets = allow_sockets;
            cfg.evaluator.cascade_evaluation = false;
            let gov = Governor::init_run(cfg).await.expect("init_run");
            let eval = gov.evaluator().cloned().expect("default evaluator wired");
            let sb = brachis_core::model::SandboxHandle {
                id: "sb".to_owned(),
                worktree_path: ws,
                branch: None,
                base_oid: brachis_core::model::GitOid::new("HEAD"),
                created_at: Utc::now(),
            };
            let prop = Proposal {
                id: CandidateId::new(),
                parent_id: None,
                secondary_parent_ids: Vec::new(),
                island_id: IslandId::new(0),
                variation_op: VariationOpKind::Seed,
                proposed_code: "def solve(): return 1\n".to_owned(),
                diff_patch: None,
                rationale: None,
                thought: None,
                model: None,
                cost_usd: None,
                latency_ms: None,
                tpe_trial: None,
                candidate_files: BTreeMap::new(),
                entrypoint_path: None,
                paradigm: None,
                search_mode: None,
                ticket_id: None,
                branch_index: None,
                mcts_node_id: None,
                tpe_trial_id: None,
                tokens_used: None,
                require_structural_change: false,
                metadata: BTreeMap::new(),
            };
            eval.evaluate(&prop, &sb, EvalTier::Full)
                .await
                .expect("eval")
        }
    };

    // 1. Local without allowlist blocks Unix socket.
    let rep_blocked = run_mode(SandboxMode::Local, Vec::new()).await;
    assert_eq!(
        rep_blocked.primary_score,
        Some(0.0),
        "Local should block Unix socket: {rep_blocked:?}"
    );

    // 2. Local with allow_unix_sockets permits Unix socket while blocking TCP.
    let rep_allow = run_mode(SandboxMode::Local, vec![sock_path.clone()]).await;
    let probe_allow: serde_json::Value = serde_json::from_str(
        rep_allow
            .evidence
            .artifacts
            .get("probe")
            .expect("probe artifact"),
    )
    .expect("probe json");
    assert_eq!(
        probe_allow["unix"], "pong",
        "allowlisted socket failed: {probe_allow}"
    );
    assert_eq!(
        probe_allow["tcp_blocked"], true,
        "TCP must remain blocked: {probe_allow}"
    );

    // 3. TrustedHost permits Unix socket directly without sandbox allowlist.
    let rep_trusted = run_mode(SandboxMode::TrustedHost, Vec::new()).await;
    assert_eq!(
        rep_trusted.primary_score,
        Some(1.0),
        "TrustedHost should allow socket: {rep_trusted:?}"
    );

    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = srv.join();
    let _ = fs::remove_file(&sock_path);
}

#[tokio::test]
async fn multifile_candidate_staging_and_no_concatenation() {
    let tmp = temp_dir("multifile");
    let eval_py = tmp.0.join("mf_eval.py");
    fs::write(
        &eval_py,
        r#"import importlib.util, json, os, sys
def evaluate(entry_path):
    cdir = os.environ["BRACHIS_CANDIDATE_DIR"]
    files = json.loads(os.environ["BRACHIS_CANDIDATE_FILES"])
    assert os.path.basename(entry_path) == "main.py", entry_path
    assert "helper.py" in [os.path.basename(f) for f in files], files
    sys.path.insert(0, cdir)
    try:
        spec = importlib.util.spec_from_file_location("cand_main", entry_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        total_len = sum(os.path.getsize(os.path.join(cdir, p)) for p in ("main.py", "helper.py"))
        assert total_len >= 32768, total_len
        return {"combined_score": float(mod.answer()), "staged_bytes": float(total_len)}
    finally:
        sys.path.remove(cdir)
        sys.modules.pop("helper", None)
"#,
    )
    .expect("write mf_eval.py");

    // Build a 32 KB+ 2-file Python candidate payload where main.py imports helper.py cleanly.
    let pad = "a".repeat(16 * 1024 + 128);
    let helper_src = format!("BLOB = {pad:?}\ndef bonus():\n    return len(BLOB) + 7\n");
    let main_src = format!(
        "import helper\nEXTRA = {pad:?}\ndef answer():\n    return helper.bonus() + len(EXTRA)\n"
    );
    let files = BTreeMap::from([
        ("main.py".to_owned(), main_src.clone()),
        ("helper.py".to_owned(), helper_src.clone()),
    ]);

    let bridge = PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(10))
        .with_cascade(false, Vec::new());
    let rep = bridge
        .evaluate_files(
            CandidateId::new(),
            "",
            &files,
            Some("main.py"),
            Some(&tmp.0),
            EvalTier::Full,
        )
        .await
        .expect("evaluate_files");
    assert_eq!(
        rep.status,
        EvalStatus::Passed,
        "err={:?} stderr={}",
        rep.error_message,
        rep.evidence.stderr
    );
    let expected = (pad.len() * 2 + 7) as f64;
    assert_eq!(rep.primary_score, Some(expected));
    assert!(rep.measurements.scalar_scores["staged_bytes"] >= 32_768.0);
}

#[tokio::test]
async fn python_bridge_rich_telemetry_and_error_propagation() {
    use brachis_core::archive::{
        EpsilonLexicaseSelector, EpsilonMode, FrontierType, LexicaseCase, MetricDirection,
        ParetoArchive,
    };

    let tmp = temp_dir("rich-telemetry");
    let eval_py = tmp.0.join("rich_eval.py");
    fs::write(
        &eval_py,
        r#"def evaluate(path):
    code = open(path).read()
    if "FAIL_MSG" in code:
        return {"error": "EXACT_COMPILER_ERR: missing semicolon on line 42", "combined_score": 0.0}
    if "CAND_A" in code:
        return {
            "combined_score": 10.0,
            "per_task_scores": {"t1": 9.0, "t2": 1.0},
            "phase_breakdown_ms": {"compile_load_ms": 20.0, "solve_ms": 80.0},
            "compile_tax_ms": 20.0,
            "samples": [10.0, 10.2, 9.8, 10.1],
            "null_model_delta": 0.01,
        }
    return {
        "combined_score": 9.5,
        "per_task_scores": {"t1": 2.0, "t2": 9.0},
        "phase_breakdown_ms": {"compile_load_ms": 15.0, "solve_ms": 85.0},
        "samples": [5.0, 5.1, 4.9, 5.0],
        "null_model_delta": 0.35,
    }
"#,
    )
    .expect("write rich_eval.py");

    let bridge = PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(10))
        .with_cascade(false, Vec::new());

    // 1. Verbatim rm["error"] propagation.
    let err_rep = bridge
        .evaluate_code(
            CandidateId::new(),
            "# FAIL_MSG\n",
            Some(&tmp.0),
            EvalTier::Full,
        )
        .await
        .expect("err eval");
    assert_eq!(err_rep.status, EvalStatus::Failed);
    assert_eq!(
        err_rep.error_message.as_deref(),
        Some("EXACT_COMPILER_ERR: missing semicolon on line 42")
    );

    // 2. per_task_scores -> GEPA Pareto & Lexicase, phase_breakdown_ms, samples -> Welch t-test, null_model_delta.
    let id_a = CandidateId::new();
    let id_b = CandidateId::new();
    let rep_a = bridge
        .evaluate_code(id_a, "# CAND_A\n", Some(&tmp.0), EvalTier::Full)
        .await
        .expect("eval A");
    let rep_b = bridge
        .evaluate_code(id_b, "# CAND_B\n", Some(&tmp.0), EvalTier::Full)
        .await
        .expect("eval B");
    assert_eq!(rep_a.status, EvalStatus::Passed);
    assert_eq!(rep_a.measurements.per_task_scores.get("t1"), Some(&9.0));
    assert_eq!(
        rep_a.measurements.phase_breakdown_ms.get("solve_ms"),
        Some(&80.0)
    );
    assert_eq!(rep_a.measurements.compile_tax_ms, Some(20.0));
    assert_eq!(rep_a.integrity.null_model_delta, Some(0.01));
    assert_eq!(rep_b.integrity.null_model_delta, Some(0.35));

    let samples_a = &rep_a.measurements.sample_stats["samples"].samples;
    let samples_b = &rep_b.measurements.sample_stats["samples"].samples;
    assert_eq!(samples_a.len(), 4);
    assert!(
        welch_ttest(samples_a, samples_b, 0.05, true, true)
            .unwrap()
            .significant
    );

    let mut pareto = ParetoArchive::new(FrontierType::Instance);
    pareto.update_candidate(
        id_a,
        10.0,
        &rep_a.measurements.per_task_scores,
        &BTreeMap::new(),
        None,
    );
    pareto.update_candidate(
        id_b,
        9.5,
        &rep_b.measurements.per_task_scores,
        &BTreeMap::new(),
        None,
    );
    let dom = pareto.dominators();
    assert!(
        dom.contains(&id_a) && dom.contains(&id_b),
        "both specialists must sit on Instance Pareto frontier"
    );

    let mut lex = EpsilonLexicaseSelector::new(
        vec![LexicaseCase {
            metric: "t2".to_owned(),
            direction: MetricDirection::Max,
        }],
        EpsilonMode::Fixed(0.0),
        7,
    );
    let picked = lex.select(&BTreeMap::from([
        (id_a, rep_a.measurements.per_task_scores.clone()),
        (id_b, rep_b.measurements.per_task_scores.clone()),
    ]));
    assert_eq!(picked, Some(id_b));
}

#[tokio::test]
async fn yardstick_zero_samples_does_not_lock_fast_tier() {
    use brachis_core::config::Preset;
    use brachis_core::governor::EngineHandle;

    let tmp = temp_dir("yardstick-zero");
    let mut cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: tmp.0.clone(),
        state_dir: tmp.0.join(".brachis"),
        ..EvolutionConfig::default()
    };
    cfg.evaluator.cascade_evaluation = true;
    let handle = EngineHandle::init_run(cfg).await.expect("init_run");
    let ticket = handle.next_task().await.expect("next_task");
    assert_eq!(
        ticket.recommended_tier,
        EvalTier::Full,
        "0-sample yardstick must not prematurely lock recommended_tier to Fast"
    );
}
