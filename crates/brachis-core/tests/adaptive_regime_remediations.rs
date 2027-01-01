//! Comprehensive regression suite covering forensic remediations (D1, D2, D4, D5, D6),
//! novelty changed-hunk admission, adaptive Boltzmann lineage momentum, Adaptive Problem-Regime
//! routing, and urgent cross-island migration.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use brachis_core::archive::composite::{ArchiveViewConfig, CompositeArchiveIndex};
use brachis_core::archive::pareto::{FrontierType, ParetoArchive};
use brachis_core::code::diff_novelty::changed_hunk_signature;
use brachis_core::code::novelty::NoveltyIndex;
use brachis_core::config::{BaselineMode, ComplianceMode, EvolutionConfig, Preset, SandboxMode};
use brachis_core::dream::BranchOrigin;
use brachis_core::eqsat::{CostTarget, EqSatConfig, EqSatOptimizer};
use brachis_core::eval::makefun::audit_code_authorship_and_blobs;
use brachis_core::eval::python_bridge::PythonBridgeEvaluator;
use brachis_core::governor::adaptive_arch::{AdaptiveArchController, ProblemRegime, RegimeSignals};
use brachis_core::governor::{BranchCheckoutRequest, Governor};
use brachis_core::model::{
    AcceptanceState, CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks,
    IslandId, MeasurementTensor, Program, Proposal, RunId, SandboxHandle, SearchMode,
    VariationOpKind,
};
use brachis_core::portfolio::{
    DispatchTargetLang, DispatcherConfig, DispatcherSynthesizer, HydraConfig, HydraPortfolio,
    InstanceObservation, PortfolioMember, ResidualCartAnalyzer,
};
use brachis_core::reformulate::{
    CandidateSource, PrimitiveBankConfig, SourceLang, VerifiedPrimitiveBank, verify_primitives,
};
use brachis_core::selection::boltzmann::BoltzmannSelectorState;
use brachis_core::selection::{ParadigmScheduler, compute_amdahl_attribution};
use brachis_core::storage::{RunRecord, SqliteStore};
use brachis_core::traits::EvalPipeline;
use brachis_core::tuner::{ConstantTuner, TunerConfig};
use chrono::Utc;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use uuid::Uuid;

struct TempGuard(PathBuf);

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(prefix: &str) -> (PathBuf, TempGuard) {
    let dir = std::env::temp_dir().join(format!("evolve-r1-{prefix}-{}", Uuid::now_v7()));
    fs::create_dir_all(&dir).expect("create temp dir");
    (dir.clone(), TempGuard(dir))
}

fn init_git_repo(dir: &Path) {
    for args in [
        &["init", "-b", "main"][..],
        &["config", "user.email", "test@example.com"],
        &["config", "user.name", "Evolve Test"],
    ] {
        let out = Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .expect("git init");
        assert!(out.status.success(), "git {:?} failed", args);
    }
}

fn mk_config(dir: &Path, preset: Preset) -> EvolutionConfig {
    let mut cfg = EvolutionConfig::default();
    cfg.apply_preset(preset);
    cfg.workspace_dir = dir.to_path_buf();
    cfg.state_dir = dir.join(".brachis");
    cfg.max_iterations = 40;
    cfg.database.num_islands = 3;
    cfg.database.feature_dimensions = vec!["complexity".to_owned(), "diversity".to_owned()];
    cfg.evaluator.sandbox_mode = SandboxMode::TrustedHost;
    cfg.evaluator.paired_interleaved_eval = false;
    cfg.evaluator.paired_abba_repeats = 0;
    cfg.dream.branch_width = 3;
    cfg.dream.refine_steps = 3;
    cfg
}

fn mk_proposal(
    parent_id: Option<CandidateId>,
    island: usize,
    branch: Option<usize>,
    code: &str,
) -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(island),
        variation_op: VariationOpKind::Diff,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: Some("test proposal".to_owned()),
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::from([("solver.py".to_owned(), code.to_owned())]),
        entrypoint_path: Some("solver.py".to_owned()),
        paradigm: Some("test_paradigm".to_owned()),
        search_mode: None,
        ticket_id: None,
        branch_index: branch,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    }
}

fn mk_report(
    cid: CandidateId,
    score: f64,
    scalars: BTreeMap<String, f64>,
    per_task: BTreeMap<String, f64>,
) -> EvalReport {
    let mut s = scalars;
    s.insert("combined_score".to_owned(), score);
    EvalReport {
        candidate_id: cid,
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(score),
        measurements: MeasurementTensor {
            scalar_scores: s,
            per_task_scores: per_task,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 4,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

fn mk_program(island: usize, score: f64, code: String, metrics: BTreeMap<String, f64>) -> Program {
    Program {
        id: CandidateId::new(),
        run_id: RunId::from_slug("prog-run"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(island),
        generation: 1,
        iteration_found: 1,
        code,
        code_hash: Uuid::now_v7().to_string(),
        language: "python".into(),
        git_oid: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: AcceptanceState::SteppingStone,
        metrics,
        features: BTreeMap::from([("complexity".into(), 10.0), ("diversity".into(), 0.5)]),
        eval_report: Some(mk_report(
            CandidateId::new(),
            score,
            BTreeMap::new(),
            BTreeMap::new(),
        )),
        variation_op: None,
        migrant: false,
        migrated_from_island: None,
        migration_reason: None,
        offspring_count: 0,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    }
}

#[tokio::test]
async fn d1_python_bridge_extracts_nested_and_indexed_instance_telemetry_and_abba() {
    let (ws, _g) = temp_dir("d1-bridge");
    let baseline_dir = ws.join("baseline_snap");
    fs::create_dir_all(&baseline_dir).unwrap();
    fs::write(baseline_dir.join("solver.py"), "SCALE = 1.0\n").unwrap();

    let eval_nested = ws.join("eval_nested.py");
    fs::write(
        &eval_nested,
        r#"import pathlib
def evaluate(path):
    src = pathlib.Path(path).read_text()
    val = 20.0 if "SCALE = 2.0" in src else 10.0
    return {
        "combined_score": val,
        "per_instance_cost_ms": {"inst_a": 4.5, "inst_b": 12.25},
        "instance_features": {
            "inst_a": {"n": 16.0, "density": 0.2},
            "inst_b": {"n": 64.0, "density": 0.8},
        },
        "authored_code_ratio": 0.94,
    }
"#,
    )
    .unwrap();

    let evaluator = PythonBridgeEvaluator::new(&eval_nested, Duration::from_secs(10))
        .with_paired_baseline_dir(Some(baseline_dir))
        .with_paired_baseline_entrypoint(Some("solver.py".to_owned()))
        .with_paired_abba_repeats(2)
        .with_sequential_abba_config(0, 0.05, 2);

    let prop = mk_proposal(None, 0, None, "SCALE = 2.0\n");
    let sandbox = SandboxHandle {
        id: "sb-nested".to_owned(),
        worktree_path: ws.clone(),
        branch: None,
        base_oid: brachis_core::model::GitOid::new("0000000"),
        created_at: Utc::now(),
    };
    let report = evaluator
        .evaluate(&prop, &sandbox, EvalTier::Full)
        .await
        .expect("evaluate nested");
    assert_eq!(report.status, EvalStatus::Passed);
    assert_eq!(report.measurements.per_instance_cost_ms.len(), 2);
    assert!((report.measurements.per_instance_cost_ms["inst_a"] - 4.5).abs() < 1e-6);
    assert_eq!(
        report.measurements.instance_feature_names,
        vec!["density".to_owned(), "n".to_owned()]
    );
    assert_eq!(
        report.measurements.instance_features["inst_b"],
        vec![0.8, 64.0]
    );
    assert_eq!(
        report.measurements.scalar_scores.get("authored_code_ratio"),
        Some(&0.94)
    );
    // Engine-managed ABBA (2 blocks = 4 paired samples) populated automatically!
    assert_eq!(report.measurements.paired_baseline_samples.len(), 4);
    assert!(
        report
            .measurements
            .paired_baseline_samples
            .iter()
            .all(|v| (*v - 10.0).abs() < 1e-6)
    );
    let cand_stats = report
        .measurements
        .sample_stats
        .get("samples")
        .expect("samples sample_stats");
    assert_eq!(cand_stats.samples.len(), 4);
    assert!(cand_stats.samples.iter().all(|v| (*v - 20.0).abs() < 1e-6));

    // Also verify indexed-array `instance_features` + `instance_feature_names` schema.
    let eval_indexed = ws.join("eval_indexed.py");
    fs::write(
        &eval_indexed,
        r#"def evaluate(path):
    return {
        "combined_score": 15.0,
        "per_instance_cost_ms": {"g0": 3.0, "g1": 9.0},
        "instance_feature_names": ["nodes", "edges"],
        "instance_features": {"g0": [10.0, 12.0], "g1": [40.0, 180.0]},
    }
"#,
    )
    .unwrap();
    let rep_idx = PythonBridgeEvaluator::new(&eval_indexed, Duration::from_secs(10))
        .evaluate(&prop, &sandbox, EvalTier::Full)
        .await
        .expect("evaluate indexed");
    assert_eq!(
        rep_idx.measurements.instance_feature_names,
        vec!["nodes".to_owned(), "edges".to_owned()]
    );
    assert_eq!(
        rep_idx.measurements.instance_features["g1"],
        vec![40.0, 180.0]
    );
}

#[test]
fn d2_hydra_upsert_champion_admit_explicit_and_single_member_dispatcher_fallback() {
    let mut portfolio = HydraPortfolio::with_config(HydraConfig {
        max_size: 2,
        min_vbs_gain_ratio: 0.05,
        min_instances: 1,
        baseline_costs_ms: BTreeMap::new(),
    });
    let seed = PortfolioMember::new(
        "seed_cand",
        "seed",
        BTreeMap::from([("i0".into(), 100.0), ("i1".into(), 100.0)]),
    );
    portfolio.admit_explicit(seed);
    // Global champion improves only 1% (< min_vbs_gain_ratio 5%), yet upsert_champion MUST retain it.
    let champ = PortfolioMember::new(
        "champ_cand",
        "champion",
        BTreeMap::from([("i0".into(), 99.0), ("i1".into(), 99.0)]),
    );
    portfolio.upsert_champion(champ);
    assert!(
        portfolio
            .members()
            .iter()
            .any(|m| m.candidate_id == "champ_cand")
    );

    // Single-member dispatcher fallback succeeds cleanly with a 1-leaf router.
    let solo = vec![PortfolioMember::new(
        "solo_cand",
        "solo",
        BTreeMap::from([("i0".into(), 5.0), ("i1".into(), 8.0)]),
    )];
    let synth = DispatcherSynthesizer::new(DispatcherConfig::default());
    let out = synth
        .synthesize(&solo, &BTreeMap::new(), DispatchTargetLang::Python)
        .expect("single-member fallback succeeds");
    assert!(out.emitted_code.contains("def dispatch_specialist"));
    assert_eq!(out.tree.leaf_count(), 1);
}

#[test]
fn d4_sqlite_sync_prunes_evicted_rows_and_primitive_verifier_marks_and_prunes() {
    let (dir, _g) = temp_dir("d4-sync");
    let store = SqliteStore::open(dir.join("brachis.db")).expect("open sqlite");
    let run_id = RunId::from_slug("sync-run");
    let cfg = EvolutionConfig::default();
    let rec = RunRecord {
        id: run_id.clone(),
        name: Some("sync-run".to_owned()),
        preset: "hybrid".to_owned(),
        status: "running".to_owned(),
        workspace_dir: dir.to_string_lossy().into_owned(),
        max_iterations: 40,
        config: cfg,
        baseline_score: None,
        best_score: None,
        best_candidate_id: None,
        iteration: 0,
        total_evaluations: 0,
        accepted_count: 0,
        rejected_count: 0,
        stagnation_steps: 0,
        total_cost_usd: 0.0,
        git_accepted_oid: None,
        created_at: Utc::now(),
        updated_at: Utc::now(),
    };
    store.upsert_run(&rec).expect("upsert run");

    store
        .sync_portfolio_specialists(
            &run_id,
            &[
                ("a".into(), serde_json::json!({"id": "a"})),
                ("b".into(), serde_json::json!({"id": "b"})),
                ("c".into(), serde_json::json!({"id": "c"})),
            ],
        )
        .expect("sync 3");
    assert_eq!(store.load_portfolio_specialists(&run_id).unwrap().len(), 3);

    // Syncing down to 1 row MUST physically prune evicted rows a and c.
    store
        .sync_portfolio_specialists(&run_id, &[("b".into(), serde_json::json!({"id": "b"}))])
        .expect("sync 1");
    let rows = store.load_portfolio_specialists(&run_id).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].item_id, "b");

    // Verify primitive bank marks valid helpers verified=true and rejects/prunes broken entries.
    let mut bank = VerifiedPrimitiveBank::new(PrimitiveBankConfig::default());
    bank.extract_from_candidates(&[
        CandidateSource {
            candidate_id: "c_alpha".into(),
            score: 10.0,
            code: "def blend_bits(a, b):\n    return (a + b) * (a + 1) - (a & b)\n".into(),
            language: SourceLang::Python,
        },
        CandidateSource {
            candidate_id: "c_beta".into(),
            score: 12.0,
            code: "def mix_bits(x, y):\n    return (x + y) * (x + 1) - (x & y)\n".into(),
            language: SourceLang::Python,
        },
    ]);
    let summary = verify_primitives(&mut bank, "python3");
    assert!(
        summary.verified >= 1,
        "expected verified primitive: {summary:?}"
    );
    assert!(bank.primitives().iter().all(|p| p.verified));
}

#[tokio::test]
async fn d5_pareto_hygiene_quality_floor_valley_crossing_and_bloat_guard() {
    // 1. ParetoArchive excludes ast_nodes, proxy_score, and negative physical durations.
    let mut pareto = ParetoArchive::new(FrontierType::Hybrid);
    let base_metrics = BTreeMap::from([
        ("combined_score".into(), 100.0),
        ("ast_nodes".into(), 50.0),
        ("proxy_score".into(), 10.0),
        ("compile_load_ms".into(), 5.0),
    ]);
    let _ = pareto.update_candidate(
        CandidateId::new(),
        100.0,
        &BTreeMap::new(),
        &base_metrics,
        None,
    );

    let bloat_metrics = BTreeMap::from([
        ("combined_score".into(), 70.0),
        ("ast_nodes".into(), 9000.0),
        ("proxy_score".into(), 999.0),
        ("compile_load_ms".into(), -0.19),
    ]);
    let entered = pareto.update_candidate(
        CandidateId::new(),
        70.0,
        &BTreeMap::new(),
        &bloat_metrics,
        None,
    );
    assert!(
        !entered,
        "bloated candidate with ast_nodes=9000, proxy_score=999, negative compile_load_ms MUST NOT win Pareto"
    );

    // 2. Governor quality_floor blocks low-score objective pareto/island wins on Island 0,
    //    while allowing CleanWithChampionHistory valley-crossing root on exploration Island 1.
    let (ws, _g) = temp_dir("d5-gov");
    init_git_repo(&ws);
    fs::write(ws.join("solver.py"), "def solve(x):\n    return x + 1\n").unwrap();
    Command::new("git")
        .args(["add", "."])
        .current_dir(&ws)
        .output()
        .unwrap();
    Command::new("git")
        .args(["commit", "-m", "seed"])
        .current_dir(&ws)
        .output()
        .unwrap();

    let mut cfg = mk_config(&ws, Preset::Adaptive);
    cfg.dream.stepping_stone_min_score_ratio = 0.85;
    cfg.evaluator.max_ast_bloat_ratio = 0.25;
    let mut gov = Governor::init_run(cfg).await.expect("gov");

    // Seed with > 50 AST tokens so AST-bloat guard is active.
    let seed_code = (0..18)
        .map(|i| format!("    acc += (x + {i}) * 2\n"))
        .fold("def solve(x):\n    acc = 0\n".to_owned(), |a, b| {
            a + b.as_str()
        })
        + "    return acc\n";
    let seed_prop = mk_proposal(None, 0, None, &seed_code);
    let seed_rep = mk_report(seed_prop.id, 100.0, BTreeMap::new(), BTreeMap::new());
    let seed_res = gov
        .evaluate_and_commit(seed_prop, Some(seed_rep))
        .await
        .expect("seed");
    assert!(seed_res.acceptance.champion_promoted);

    // Non-valley regression (80.0 < 85.0 floor) on Island 1 WITHOUT branch checkout must be rejected
    // even though Island 1 is currently empty (`is_island_best` would have fired before D5 fix).
    let low_prop = mk_proposal(
        Some(seed_res.candidate_id),
        1,
        None,
        "def solve(x):\n    return x * 3 + 7\n",
    );
    let low_rep = mk_report(low_prop.id, 80.0, BTreeMap::new(), BTreeMap::new());
    let low_res = gov
        .evaluate_and_commit(low_prop, Some(low_rep))
        .await
        .expect("low");
    assert!(
        !low_res.acceptance.stepping_stone_admitted,
        "non-valley 80.0 (< 85.0 floor) on empty Island 1 must be rejected"
    );

    // Bloated AST candidate (+100% AST tokens, slight drop) on Island 0 must be blocked.
    let bloated_code = (0..45)
        .map(|i| format!("    acc += (x + {i}) * 3 - (i if {i} > 0 else 0)\n"))
        .fold("def solve(x):\n    acc = 0\n".to_owned(), |a, b| {
            a + b.as_str()
        })
        + "    return acc\n";
    let bloat_prop = mk_proposal(Some(seed_res.candidate_id), 0, None, &bloated_code);
    let bloat_rep = mk_report(bloat_prop.id, 99.5, BTreeMap::new(), BTreeMap::new());
    let bloat_res = gov
        .evaluate_and_commit(bloat_prop, Some(bloat_rep))
        .await
        .expect("bloat");
    assert!(
        !bloat_res.acceptance.stepping_stone_admitted,
        "AST-bloated candidate without meaningful gain must be blocked"
    );
    assert!(
        bloat_res
            .report
            .integrity
            .notes
            .iter()
            .any(|n| n.starts_with("bloat_warning:"))
    );

    // CleanWithChampionHistory exploration branch on Island 1 gets protected valley-crossing root (65.0 >= 55.25)
    // and monotonic climb (75.0 > 65.0).
    gov.checkout_branch(BranchCheckoutRequest {
        branch_index: 1,
        island_id: Some(IslandId::new(1)),
        origin: BranchOrigin::New,
        direction_id: Some("new_family_dp".into()),
        baseline_mode: Some(BaselineMode::CleanWithChampionHistory),
        parent_candidate_id: Some(seed_res.candidate_id),
        reset_to_base: true,
    })
    .expect("checkout b1");

    let valley_root = mk_proposal(
        Some(seed_res.candidate_id),
        1,
        Some(1),
        "def solve(x):\n    dp = [0, x]\n    return dp[-1]\n",
    );
    let vr_res = gov
        .evaluate_and_commit(
            valley_root.clone(),
            Some(mk_report(
                valley_root.id,
                65.0,
                BTreeMap::new(),
                BTreeMap::new(),
            )),
        )
        .await
        .expect("valley root");
    assert!(
        vr_res.acceptance.stepping_stone_admitted,
        "CleanWithChampionHistory step-0 valley root (65.0) on exploration island must be protected"
    );

    let valley_climb = mk_proposal(
        Some(vr_res.candidate_id),
        1,
        Some(1),
        "def solve(x):\n    dp = [0, x, x * 2]\n    return dp[-1]\n",
    );
    let vc_res = gov
        .evaluate_and_commit(
            valley_climb.clone(),
            Some(mk_report(
                valley_climb.id,
                75.0,
                BTreeMap::new(),
                BTreeMap::new(),
            )),
        )
        .await
        .expect("valley climb");
    assert!(
        vc_res.acceptance.stepping_stone_admitted,
        "monotonic climb (75.0 > 65.0) during incubation must be admitted"
    );
}

#[tokio::test]
async fn d6_makefun_authorship_marshal_blob_audit_detects_and_blocks_violations() {
    let packed_py = "import marshal, zlib, base64\nexec(marshal.loads(zlib.decompress(base64.b64decode('eJxLzi9KTS5JLS4BABK8A1g='))))\n";
    let audit = audit_code_authorship_and_blobs(&BTreeMap::new(), packed_py);
    assert!(audit.has_marshal_or_blob_loader);
    assert!(!audit.findings.is_empty());

    let clean_py = "def solve(graph, weights):\n    best = 0\n    for w in weights:\n        best += w\n    return best\n";
    let ok = audit_code_authorship_and_blobs(&BTreeMap::new(), clean_py);
    assert!(!ok.has_marshal_or_blob_loader);
    assert!(ok.estimated_authorship_ratio > 0.8);

    // Also verify PreGate rejects packed marshal blobs when ComplianceMode::MakefunStrict is active.
    let (ws, _g) = temp_dir("d6-makefun");
    init_git_repo(&ws);
    fs::write(ws.join("solver.py"), clean_py).unwrap();
    Command::new("git")
        .args(["add", "."])
        .current_dir(&ws)
        .output()
        .unwrap();
    Command::new("git")
        .args(["commit", "-m", "seed"])
        .current_dir(&ws)
        .output()
        .unwrap();

    let mut cfg = mk_config(&ws, Preset::Adaptive);
    cfg.evaluator.compliance_mode = ComplianceMode::MakefunStrict;
    let mut gov = Governor::init_run(cfg).await.expect("gov");
    let packed_prop = mk_proposal(None, 0, None, packed_py);
    let rep = mk_report(packed_prop.id, 999.0, BTreeMap::new(), BTreeMap::new());
    let res = gov
        .evaluate_and_commit(packed_prop, Some(rep))
        .await
        .expect("pregate reject");
    assert_eq!(res.report.status, EvalStatus::Rejected);
    assert!(!res.acceptance.valid_measurement);
}

#[test]
fn novelty_changed_hunk_override_admits_surgical_tweaks_and_blocks_exact_duplicates() {
    let mut idx = NoveltyIndex::default();
    let base: String = (0..30)
        .map(|i| format!("def helper_{i}(x):\n    return (x + {i}) * 3\n"))
        .collect::<String>()
        + "THRESHOLD = 16\n";
    let c0 = CandidateId::new();
    idx.insert(c0, &base);

    // Exact duplicate MUST be rejected.
    let dup = idx.check_with_hunk(&base, Some(&base), VariationOpKind::Diff, "python");
    assert!(!dup.is_novel);

    // Distinct surgical constant tweak at sim > 0.99 MUST be admitted!
    let tweaked = base.replace("THRESHOLD = 16", "THRESHOLD = 24");
    let r1 = idx.check_with_hunk(&tweaked, Some(&base), VariationOpKind::Diff, "python");
    assert!(
        r1.is_novel,
        "distinct surgical hunk tweak must bypass high-similarity rejection: {r1:?}"
    );
    let sig = changed_hunk_signature(&base, &tweaked, "python");
    idx.insert_with_hunk(CandidateId::new(), &tweaked, sig);

    // Exact duplicate of the already-inserted tweak MUST be rejected.
    let r2 = idx.check_with_hunk(&tweaked, Some(&base), VariationOpKind::Diff, "python");
    assert!(!r2.is_novel);
}

#[test]
fn adaptive_boltzmann_momentum_regime_switch_and_urgent_migration() {
    // 1. Scale-invariant Boltzmann lineage momentum rewards improving lineages.
    let mut bm = BoltzmannSelectorState::new(1.0, 1.0);
    let root = CandidateId::new();
    let winner = CandidateId::new();
    let loser = CandidateId::new();
    let w_win = bm.update_lineage_weight(winner, Some(root), 150.0, Some(100.0), 5, 100);
    let w_lose = bm.update_lineage_weight(loser, Some(root), 80.0, Some(100.0), 5, 100);
    assert!(w_win > w_lose && w_win > 1.0);
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let chosen = bm.select_index(
        &[150.0, 100.0, 80.0],
        &[winner, root, loser],
        &[0, 2, 0],
        0.5,
        0,
        &mut rng,
    );
    assert!(chosen < 3);

    // 2. AdaptiveArchController switches regimes cleanly from live signals.
    let mut ctrl = AdaptiveArchController::new(true);
    let sw1 = ctrl.reconcile(&RegimeSignals {
        iteration: 1,
        compile_tax_pct: Some(26.0),
        ..RegimeSignals::default()
    });
    assert!(sw1.is_some());
    assert_eq!(ctrl.active_regime, ProblemRegime::ColdStartMicroConstant);

    let sw2 = ctrl.reconcile(&RegimeSignals {
        iteration: 6,
        compile_tax_pct: Some(4.0),
        per_instance_count: 16,
        vbs_gap_ratio: 0.25,
        instance_cost_cv: 0.45,
        ..RegimeSignals::default()
    });
    assert!(sw2.is_some());
    assert_eq!(ctrl.active_regime, ProblemRegime::HeterogeneousPortfolio);
    assert_eq!(ctrl.transitions.len(), 2);

    // 3. Urgent multi-island migration fires immediately on stagnation without waiting for interval=50.
    let mut cfg = EvolutionConfig::default();
    cfg.apply_preset(Preset::Adaptive);
    cfg.database.num_islands = 3;
    cfg.database.migration_interval = 50;
    let mut archive = CompositeArchiveIndex::new(&cfg.database, ArchiveViewConfig::default());
    for (isl, sc) in [(0, 120.0), (1, 80.0), (2, 70.0)] {
        let prog = mk_program(
            isl,
            sc,
            format!("def solve(x): return x + {isl}\n"),
            BTreeMap::from([("combined_score".into(), sc)]),
        );
        let _ = archive.admit_detailed(prog).expect("admit");
    }
    let urgent = archive.plan_migrations_urgent(5, "stagnation_rescue");
    assert!(
        !urgent.is_empty(),
        "urgent cross-island migration must emit transfers before interval=50"
    );
}

#[test]
fn procedural_python_helpers_extract_and_ast_verify_with_diagnostics() {
    let mut bank = VerifiedPrimitiveBank::new(PrimitiveBankConfig::default());
    let helper_a = r#"def greedy_pick(masks, weights, uncov):
    best_idx = -1
    best_ratio = 1e18
    for i in range(len(masks)):
        gain = (masks[i] & uncov).bit_count()
        if gain > 0:
            ratio = weights[i] / gain
            if ratio < best_ratio:
                best_ratio = ratio
                best_idx = i
    return best_idx
"#;
    let helper_b = r#"def choose_cover(cols, costs, rem):
    chosen = -1
    low_score = 1e18
    for j in range(len(cols)):
        hit = (cols[j] & rem).bit_count()
        if hit > 0:
            score = costs[j] / hit
            if score < low_score:
                low_score = score
                chosen = j
    return chosen
"#;
    let raw = bank.extract_from_candidates(&[
        CandidateSource {
            candidate_id: "elite_alpha".into(),
            score: 100.0,
            code: helper_a.into(),
            language: SourceLang::Python,
        },
        CandidateSource {
            candidate_id: "elite_beta".into(),
            score: 120.0,
            code: helper_b.into(),
            language: SourceLang::Python,
        },
    ]);
    assert!(
        !raw.is_empty(),
        "expected procedural Python helpers to extract primitives; stats={:?}",
        bank.last_stats()
    );
    assert!(bank.last_stats().helpers_seen >= 2);
    assert!(bank.last_stats().helpers_kept >= 2);

    let summary = verify_primitives(&mut bank, "python3");
    bank.record_verification_counts(summary.verified, summary.rejected);
    assert!(
        summary.verified >= 1,
        "indented multi-line Python helpers must pass python3 ast.parse: {summary:?}"
    );
    assert_eq!(summary.rejected, 0);
    assert!(bank.primitives().iter().all(|p| p.verified));
}

#[test]
fn novelty_explore_op_admits_surgical_edit_and_blocks_exact_duplicate() {
    let mut idx = NoveltyIndex::default();
    let base: String = (0..35)
        .map(|i| format!("def fn_step_{i}(x):\n    return (x * 2 + {i}) ^ 7\n"))
        .collect::<String>()
        + "LIMIT = 12\n";
    idx.insert(CandidateId::new(), &base);

    let surgical = base.replace("LIMIT = 12", "LIMIT = 20");
    let explore_res =
        idx.check_with_hunk(&surgical, Some(&base), VariationOpKind::E1Explore, "python");
    assert!(
        explore_res.is_novel,
        "surgical edit under E1Explore must not be rejected at high similarity: {explore_res:?}"
    );
    let exact_dup = idx.check_with_hunk(&base, Some(&base), VariationOpKind::E1Explore, "python");
    assert!(!exact_dup.is_novel);
}

#[test]
fn residual_cart_simplifies_redundant_same_feature_conjuncts() {
    let mut obs = Vec::new();
    for i in 0..12 {
        let density = (i as f64 + 1.0) / 13.0;
        let cost = if i < 4 {
            1.0
        } else if i < 8 {
            8.0
        } else {
            80.0
        };
        obs.push(InstanceObservation {
            instance_id: format!("inst_{i:02}"),
            features: BTreeMap::from([("density".to_owned(), density)]),
            residual_time_share: cost / 356.0,
            cost_ms: cost,
        });
    }
    let clusters = ResidualCartAnalyzer::new().analyze(&obs);
    assert!(!clusters.is_empty());
    for cluster in &clusters {
        let gt_count = cluster.predicate.matches("density > ").count();
        let le_count = cluster.predicate.matches("density <= ").count();
        assert!(
            gt_count <= 1 && le_count <= 1,
            "redundant same-feature conjuncts must be simplified: {}",
            cluster.predicate
        );
    }
}

#[test]
fn paradigm_scheduler_guards_rejected_diagnose_and_infers_import_tax_with_regime_reason() {
    let phases = BTreeMap::from([
        ("import_ms".to_owned(), 24.0),
        ("solve_ms".to_owned(), 56.0),
    ]);
    let (_items, inferred_tax) = compute_amdahl_attribution(&phases, None);
    let tax = inferred_tax.expect("import_ms must infer compile_tax_pct");
    assert!((tax - 30.0).abs() < 1e-6);

    let mut ctrl = AdaptiveArchController::new(true);
    let sw = ctrl.reconcile(&RegimeSignals {
        iteration: 1,
        compile_tax_pct: inferred_tax,
        ..RegimeSignals::default()
    });
    assert!(sw.is_some());
    assert_eq!(ctrl.active_regime, ProblemRegime::ColdStartMicroConstant);
    assert!(ctrl.regime_reason.contains("cold_start_micro_constant"));

    // During hysteresis hold, regime_reason explains the pending candidate cleanly.
    let held = ctrl.reconcile(&RegimeSignals {
        iteration: 2,
        compile_tax_pct: Some(2.0),
        per_instance_count: 16,
        vbs_gap_ratio: 0.25,
        ..RegimeSignals::default()
    });
    assert!(held.is_none());
    assert!(
        ctrl.regime_reason.contains("hysteresis"),
        "expected hysteresis explanation in regime_reason: {}",
        ctrl.regime_reason
    );

    // Rejected Diagnose candidate MUST NOT corrupt last_diagnosed_best_score.
    let mut sched = ParadigmScheduler::new();
    sched.observe_eval(Some(SearchMode::Diagnose), None, Some(200.0), true, true);
    sched.observe_eval(
        Some(SearchMode::Diagnose),
        Some(200.0),
        Some(115.5),
        false,
        true,
    );
    let next = sched.select_mode(Some(200.0), true, &phases, None, None);
    assert_ne!(
        next.mode,
        SearchMode::Diagnose,
        "rejected diagnose attempt must not manufacture a false score-jump Diagnose loop: {next:?}"
    );
}

#[test]
fn eqsat_python_cse_and_warm_start_contiguous_tpe_trial_ids() {
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        ..EqSatConfig::default()
    });
    let rep = opt
        .optimize("(((a + b) * c) ^ ((a + b) + d))")
        .expect("eqsat optimize");
    let cse = rep
        .python_cse_code
        .as_deref()
        .expect("repeated compound subexpression must emit python_cse_code");
    assert!(cse.contains("_cse0 :="), "expected walrus binding: {cse}");
    assert!(
        rep.cost_delta > 0.0,
        "CSE deduplication of repeated (a + b) must report positive cost_delta: {rep:?}"
    );

    let native_opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::NativeWord64,
        ..EqSatConfig::default()
    });
    let native_rep = native_opt
        .optimize("(x ^ (x | y))")
        .expect("native word64 xor-or");
    assert!(
        native_rep.optimized_cost <= native_rep.input_cost + 1e-9,
        "native word64 xor-or must not regress: {native_rep:?}"
    );

    let simple = opt.optimize("(a + b)").expect("simple eqsat");
    assert!(
        simple.python_cse_code.is_none(),
        "non-repeating expression should omit python_cse_code"
    );

    // Verify warm_start_from_programs does NOT inflate next_trial_id.
    let mut tpe = ConstantTuner::from_source(
        "# EVOLVE-PARAM(k, type=int, low=1, high=32)\nK = 4\n",
        TunerConfig::default(),
    )
    .expect("tuner from source");
    let seed_progs: Vec<Program> = (0..4)
        .map(|i| {
            let mut p = mk_program(0, 10.0 + i as f64, String::new(), BTreeMap::new());
            p.tpe_params = Some(BTreeMap::from([("k".to_owned(), serde_json::json!(4 + i))]));
            p
        })
        .collect();
    tpe.warm_start_from_programs(&seed_progs);
    let t0 = tpe.ask().expect("ask t0");
    let t1 = tpe.ask().expect("ask t1");
    assert_eq!(t0.trial_id, 0);
    assert_eq!(t1.trial_id, 1);
}
