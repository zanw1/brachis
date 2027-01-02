//! Integration tests verifying forensic remediations D1–D11, D13, D15, D18 and the
//! three SQLite synthesis tables (`portfolio_specialists`, `counterexample_archive`,
//! `verified_primitives`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use brachis_core::archive::map_elites::{compute_code_size_metrics, structural_complexity_score};
use brachis_core::archive::pareto::{
    FrontierType, ParetoArchive, is_excluded_pareto_objective, is_minimize_objective,
};
use brachis_core::code::diff_novelty::{changed_hunk_signature, changed_region_structural_ratio};
use brachis_core::code::novelty::NoveltyIndex;
use brachis_core::config::{BaselineMode, EvolutionConfig, Preset};
use brachis_core::dream::directions::{BranchOrigin, DirectionCatalog, OutcomeClass};
use brachis_core::dream::replay::{DreamReplayConfig, compare_policies_on_traces};
use brachis_core::dream::trace::{BranchStatus, TraceNode, TraceWorld};
use brachis_core::eval::docker::{DockerEvalConfig, DockerEvaluator};
use brachis_core::eval::gates::{NullModelAblationGate, StatisticalPromoteGate};
use brachis_core::eval::paired_gates::{check_guard_metrics, paired_ttest, wilcoxon_signed_rank};
use brachis_core::eval::python_bridge::PythonBridgeEvaluator;
use brachis_core::eval::{compute_sample_stats, is_champion_eligible_tier};
use brachis_core::governor::{BranchCheckoutRequest, Governor};
use brachis_core::model::{
    AcceptanceState, CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, GateDecision,
    GlobalProgress, IntegrityChecks, IslandId, MeasurementTensor, PreGateVerdict, Program,
    Proposal, RunId, SearchMode, StrategyPolicy, VariationOpKind,
};
use brachis_core::selection::paradigm::compute_amdahl_attribution;
use brachis_core::storage::actor::{CandidateCommitBundle, PersistenceConfig, PersistenceHandle};
use brachis_core::storage::sqlite::{RunRecord, SqliteStore};
use brachis_core::traits::AcceptanceGate;
use chrono::Utc;
use uuid::Uuid;

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("evolve-{label}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn mk_proposal(
    parent_id: Option<CandidateId>,
    code: &str,
    op: VariationOpKind,
    search_mode: Option<SearchMode>,
    branch_index: Option<usize>,
) -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: op,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: Some("forensic test proposal".to_owned()),
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("main.py".to_owned()),
        paradigm: None,
        search_mode,
        ticket_id: None,
        branch_index,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    }
}

fn mk_report(
    candidate_id: CandidateId,
    tier: EvalTier,
    score: f64,
    per_task: BTreeMap<String, f64>,
    scalars: BTreeMap<String, f64>,
) -> EvalReport {
    let mut scalar_scores = scalars;
    scalar_scores
        .entry("combined_score".to_owned())
        .or_insert(score);
    EvalReport {
        candidate_id,
        status: EvalStatus::Passed,
        tier,
        primary_score: Some(score),
        measurements: MeasurementTensor {
            scalar_scores,
            per_task_scores: per_task,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 5,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

fn mk_config(root: &Path, preset: Preset) -> EvolutionConfig {
    let mut cfg = EvolutionConfig {
        preset,
        workspace_dir: root.to_path_buf(),
        state_dir: root.join(".brachis"),
        language: Some("python".to_owned()),
        initial_program: Some(PathBuf::from("main.py")),
        ..EvolutionConfig::default()
    };
    cfg.database.num_islands = 2;
    cfg.dream.branch_width = 2;
    cfg.dream.refine_steps = 3;
    cfg
}

#[tokio::test]
async fn d1_d4_incubation_floor_pareto_escape_and_champion_locked_trackers() {
    let dir = temp_dir("d1-d4");
    let mut cfg = mk_config(&dir, Preset::Adaptive);
    cfg.dream.stepping_stone_min_score_ratio = 0.85;
    cfg.dream.pareto_rel_margin = 0.005;
    cfg.database.feature_dimensions = vec!["complexity".to_owned(), "runtime_ms".to_owned()];

    let mut gov = Governor::init_run(cfg).await.expect("governor");
    let seed_code = "def solve(x):\n    return x + 1\n";
    let seed_prop = mk_proposal(None, seed_code, VariationOpKind::Seed, None, Some(0));
    let mut seed_rep = mk_report(
        seed_prop.id,
        EvalTier::Full,
        100.0,
        BTreeMap::from([("easy".into(), 100.0), ("hard".into(), 20.0)]),
        BTreeMap::from([("runtime_ms".into(), 10.0)]),
    );
    seed_rep.measurements.runtime_ms = Some(10.0);
    let seed_res = gov
        .evaluate_and_commit(seed_prop, Some(seed_rep))
        .await
        .expect("seed commit");
    assert!(seed_res.acceptance.champion_promoted);
    let champ_id = seed_res.candidate_id;

    gov.checkout_branch(BranchCheckoutRequest {
        branch_index: 0,
        island_id: Some(IslandId::new(0)),
        origin: BranchOrigin::New,
        direction_id: Some("incubate_dir".into()),
        baseline_mode: Some(BaselineMode::RatchetChampion),
        parent_candidate_id: Some(champ_id),
        reset_to_base: true,
    })
    .expect("checkout b0");

    // Weak incubating candidate (70 < 85 floor) with no instance Pareto win must be rejected.
    let weak_prop = mk_proposal(
        Some(champ_id),
        "def solve(x):\n    y = x + 2\n    return y * 1\n",
        VariationOpKind::Diff,
        None,
        Some(0),
    );
    let mut weak_rep = mk_report(
        weak_prop.id,
        EvalTier::Full,
        70.0,
        BTreeMap::from([("easy".into(), 70.0), ("hard".into(), 10.0)]),
        BTreeMap::from([("runtime_ms".into(), 200.0)]),
    );
    weak_rep.measurements.runtime_ms = Some(200.0);
    let weak_res = gov
        .evaluate_and_commit(weak_prop, Some(weak_rep))
        .await
        .expect("weak commit");
    assert!(
        !weak_res.acceptance.stepping_stone_admitted,
        "70.0 below 85.0 floor without instance Pareto win and slower runtime_ms bin must be rejected"
    );

    // Weak candidate (70 < 85 floor) WITH instance Pareto win on "hard" survives incubation!
    let spec_prop = mk_proposal(
        Some(champ_id),
        "def solve(x):\n    if x > 10:\n        return x * 3\n    return x + 1\n",
        VariationOpKind::Diff,
        None,
        Some(0),
    );
    let spec_rep = mk_report(
        spec_prop.id,
        EvalTier::Full,
        70.0,
        BTreeMap::from([("easy".into(), 50.0), ("hard".into(), 95.0)]),
        BTreeMap::from([("runtime_ms".into(), 10.0)]),
    );
    let spec_res = gov
        .evaluate_and_commit(spec_prop, Some(spec_rep))
        .await
        .expect("spec commit");
    assert!(spec_res.acceptance.stepping_stone_admitted);
    assert!(!spec_res.acceptance.champion_promoted);

    // Non-champion Fast candidate scoring higher must NOT overwrite champion trackers.
    let fast_prop = mk_proposal(
        Some(champ_id),
        "def solve(x):\n    for _ in range(2):\n        x += 5\n    return x\n",
        VariationOpKind::Diff,
        None,
        Some(0),
    );
    let fast_rep = mk_report(
        fast_prop.id,
        EvalTier::Fast,
        250.0,
        BTreeMap::from([("easy".into(), 100.0)]),
        BTreeMap::from([("runtime_ms".into(), 9.0)]),
    );
    let fast_res = gov
        .evaluate_and_commit(fast_prop, Some(fast_rep))
        .await
        .expect("fast commit");
    assert!(!is_champion_eligible_tier(fast_res.report.tier));
    assert!(!fast_res.acceptance.champion_promoted);
    assert_eq!(gov.progress().best_candidate_id, Some(champ_id));
    assert_eq!(gov.archive().best_program_id(), Some(champ_id));
    assert_eq!(
        gov.archive().map_elites().unwrap().best_program_id(),
        Some(champ_id)
    );
    assert!((gov.progress().best_score.unwrap() - 100.0).abs() < 1e-9);
    assert!(gov.adaevolve().global_best_score() <= 100.0 + 1e-9);
    assert_eq!(gov.hard_stops().plateau_best, Some(100.0));

    // TraceWorld::from_programs uses Champion acceptance score when any champion exists.
    let champ_prog = Program {
        id: champ_id,
        run_id: RunId::from_slug("tr"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: 0,
        code: seed_code.to_owned(),
        language: "python".to_owned(),
        code_hash: "h1".to_owned(),
        git_oid: None,
        metrics: BTreeMap::from([("combined_score".into(), 100.0)]),
        features: BTreeMap::new(),
        eval_report: Some(mk_report(
            champ_id,
            EvalTier::Full,
            100.0,
            BTreeMap::new(),
            BTreeMap::new(),
        )),
        variation_op: Some(VariationOpKind::Seed),
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: Some(0),
        acceptance: AcceptanceState::Champion,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    };
    let mut stone_prog = champ_prog.clone();
    stone_prog.id = CandidateId::new();
    stone_prog.iteration_found = 1;
    stone_prog.acceptance = AcceptanceState::SteppingStone;
    stone_prog.metrics = BTreeMap::from([("combined_score".into(), 250.0)]);
    stone_prog.eval_report = Some(mk_report(
        stone_prog.id,
        EvalTier::Fast,
        250.0,
        BTreeMap::new(),
        BTreeMap::new(),
    ));
    let world = TraceWorld::from_programs("tr", 1, "task", 10.0, &[champ_prog, stone_prog]);
    assert!((world.best_score - 100.0).abs() < 1e-9);

    drop(gov);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn d2_pareto_minimize_suffixes_exclusions_and_rel_margin() {
    for name in [
        "minflt",
        "d_minflt",
        "page_minflt",
        "page_majflt",
        "cache_faults",
        "l1_misses",
        "heap_allocs",
        "net_retries",
        "io_errors",
        "stall_penalty",
    ] {
        assert!(is_minimize_objective(name), "expected minimize for {name}");
    }
    for name in [
        "code_bytes",
        "code_kb",
        "main_kb",
        "file_count",
        "null_entry_ms",
        "null_model_delta",
        "e_value",
        "stage1_passed",
        "stage2_passed",
        "stage3_passed",
        "ablation_unverified",
        "custom_check_passed",
    ] {
        assert!(
            is_excluded_pareto_objective(name),
            "expected excluded for {name}"
        );
    }

    let mut arch = ParetoArchive::new(FrontierType::Hybrid).with_rel_margin(0.005);
    let a = CandidateId::new();
    arch.update_candidate(
        a,
        100.0,
        &BTreeMap::from([("case_a".into(), 100.0)]),
        &BTreeMap::from([("throughput".into(), 100.0), ("code_bytes".into(), 50.0)]),
        None,
    );
    // Excluded metric alone never enters Pareto frontier.
    assert!(!arch.would_enter(
        &BTreeMap::new(),
        &BTreeMap::from([("code_kb".into(), 1.0), ("stage1_passed".into(), 1.0)]),
    ));
    // Sub-margin noise (0.2% < 0.5%) must NOT enter.
    assert!(!arch.would_enter(
        &BTreeMap::from([("case_a".into(), 100.2)]),
        &BTreeMap::from([("throughput".into(), 100.2)]),
    ));
    // Real gain (1.0% > 0.5%) enters.
    assert!(arch.would_enter(
        &BTreeMap::from([("case_a".into(), 101.0)]),
        &BTreeMap::from([("throughput".into(), 101.0)]),
    ));
}

#[test]
fn d3_structural_complexity_ignores_comments_and_length_rewards_control_flow() {
    let simple = "def f(x):\n    return x + 1\n";
    let verbose = "def very_long_descriptive_name(very_long_param_name):\n    # this is a very long comment explaining nothing about control flow\n    \"\"\"long docstring literal\"\"\"\n    return very_long_param_name + 1\n";
    let complex = "def f(xs):\n    out = 0\n    for x in xs:\n        if x > 0:\n            out += x * 2\n        elif x < 0:\n            out -= x\n        else:\n            continue\n    try:\n        return out / len(xs)\n    except ZeroDivisionError:\n        return 0\n";
    assert!(
        (structural_complexity_score(simple) - structural_complexity_score(verbose)).abs() < 1e-9,
        "long identifiers/comments should not alter structural complexity"
    );
    assert!(structural_complexity_score(complex) > structural_complexity_score(simple) + 6.0);
    let (sb, _, sm, _) = compute_code_size_metrics(simple, &BTreeMap::new(), None);
    let (vb, _, vm, _) = compute_code_size_metrics(verbose, &BTreeMap::new(), None);
    assert!(vb > sb && vm > sm, "size metrics remain raw byte sizes");
}

#[tokio::test]
async fn d5_d6_tpe_bypass_diff_novelty_and_pregate_rejected_isolation() {
    // Large (> 8 KiB) file with localized algorithmic rewrite (global sim in [0.90, 0.985])
    // passes changed-region & hunk novelty.
    let padding: String = (0..170)
        .map(|i| format!("def helper_stage_{i}(value):\n    return value + {i}\n"))
        .collect();
    let large_parent = format!("{padding}def core(xs):\n    return sum(xs)\n");
    let large_child = format!(
        "{padding}def core(xs):\n    acc = 0\n    evens = []\n    for x in xs:\n        if x % 2 == 0:\n            evens.append(x * x)\n        elif x > 10:\n            acc += x // 3\n        else:\n            acc -= x\n    for v in sorted(evens):\n        if v > 4:\n            acc += v\n    return acc\n"
    );
    assert!(large_parent.len() > 8_192);
    let region_ratio = changed_region_structural_ratio(
        &BTreeMap::new(),
        &large_parent,
        &BTreeMap::new(),
        &large_child,
        "python",
    );
    assert!(
        region_ratio > 0.30,
        "region ratio should detect rewrite: {region_ratio}"
    );
    let mut nidx = NoveltyIndex::default();
    let p_id = CandidateId::new();
    nidx.insert_with_hunk(p_id, &large_parent, Vec::new());
    let hrep = nidx.check_with_hunk(
        &large_child,
        Some(&large_parent),
        VariationOpKind::E1Explore,
        "python",
    );
    assert!(
        hrep.is_novel,
        "localized hunk rewrite should pass novelty override: {:?}",
        hrep
    );
    let _sig = changed_hunk_signature(&large_parent, &large_child, "python");

    // TPE trial bypasses BOTH structural change ratio and novelty gates in PreGate.
    let dir = temp_dir("d5-d6");
    let mut cfg = mk_config(&dir, Preset::Adaptive);
    cfg.dream.min_structural_change_ratio = 0.50;
    let mut gov = Governor::init_run(cfg).await.expect("governor");
    let seed = mk_proposal(None, &large_parent, VariationOpKind::Seed, None, Some(0));
    let seed_rep = mk_report(
        seed.id,
        EvalTier::Full,
        10.0,
        BTreeMap::new(),
        BTreeMap::new(),
    );
    let seed_res = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");
    let sid = seed_res.candidate_id;

    gov.checkout_branch(BranchCheckoutRequest {
        branch_index: 0,
        island_id: Some(IslandId::new(0)),
        origin: BranchOrigin::New,
        direction_id: Some("algo_dir".into()),
        baseline_mode: None,
        parent_candidate_id: Some(sid),
        reset_to_base: true,
    })
    .expect("checkout");

    // Exact SHA-256 duplicate with `tpe_trial_id` MUST be hard-rejected (no security bypass).
    let mut tpe_dup = mk_proposal(
        Some(sid),
        &large_parent,
        VariationOpKind::E1Explore,
        Some(SearchMode::ArchitecturalPivot),
        Some(0),
    );
    tpe_dup.tpe_trial_id = Some(42);
    tpe_dup.require_structural_change = true;
    let tpe_dup_res = gov
        .evaluate_and_commit(tpe_dup, None)
        .await
        .expect("tpe dup");
    assert!(matches!(
        tpe_dup_res.pre_gate,
        PreGateVerdict::Reject { .. }
    ));

    // Distinct numeric edit with `tpe_trial_id` may skip structural-pivot ratio check and pass.
    let mut tpe_prop = mk_proposal(
        Some(sid),
        &large_parent.replacen("1", "2", 1),
        VariationOpKind::E1Explore,
        Some(SearchMode::ArchitecturalPivot),
        Some(0),
    );
    tpe_prop.tpe_trial_id = Some(42);
    tpe_prop.require_structural_change = true;
    let tpe_rep = mk_report(
        tpe_prop.id,
        EvalTier::Full,
        11.0,
        BTreeMap::new(),
        BTreeMap::new(),
    );
    let tpe_res = gov
        .evaluate_and_commit(tpe_prop, Some(tpe_rep))
        .await
        .expect("tpe");
    assert_eq!(tpe_res.pre_gate, PreGateVerdict::Pass);

    let before_step = gov.dream_engine().branch_grid().get(0).unwrap().refine_step;
    let before_attempts = gov
        .dream_engine()
        .catalog()
        .direction("algo_dir")
        .map_or(0, |d| d.total_attempts);

    // PreGate-rejected duplicate must NOT increment refine_step or DirectionCatalog attempts.
    let bad_prop = mk_proposal(
        Some(sid),
        &large_parent,
        VariationOpKind::E1Explore,
        Some(SearchMode::ArchitecturalPivot),
        Some(0),
    );
    let bad_res = gov.evaluate_and_commit(bad_prop, None).await.expect("bad");
    assert!(matches!(bad_res.pre_gate, PreGateVerdict::Reject { .. }));
    assert_eq!(
        gov.dream_engine().branch_grid().get(0).unwrap().refine_step,
        before_step
    );
    assert_eq!(
        gov.dream_engine()
            .catalog()
            .direction("algo_dir")
            .map_or(0, |d| d.total_attempts),
        before_attempts
    );
    assert!(
        gov.dream_engine()
            .live_env()
            .trace()
            .nodes
            .iter()
            .any(|n| n.outcome_class == OutcomeClass::PreGateRejected)
    );
    assert!(!OutcomeClass::PreGateRejected.is_recoverable());

    let mut cat = DirectionCatalog::new("t");
    cat.record_attempt(&brachis_core::dream::DirectionAttempt {
        attempt_id: "x".into(),
        direction_id: "d".into(),
        mechanism: "m".into(),
        branch: 0,
        step: 0,
        outcome_class: OutcomeClass::PreGateRejected,
        score: None,
        improved_over_parent: false,
        improved_over_best: false,
        evidence: "static".into(),
    });
    assert!(cat.direction("d").is_none());

    drop(gov);
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn d7_d8_branch_reset_dirty_git_worktree_and_direction_inheritance() {
    let dir = temp_dir("d7-d8");
    let git_ok = |args: &[&str]| {
        assert!(
            Command::new("git")
                .args(args)
                .current_dir(&dir)
                .status()
                .expect("git")
                .success()
        );
    };
    git_ok(&["init", "-b", "main"]);
    git_ok(&["config", "user.name", "t"]);
    git_ok(&["config", "user.email", "t@local"]);
    fs::write(dir.join("main.py"), "def solve(x):\n    return x\n").unwrap();
    git_ok(&["add", "-A"]);
    git_ok(&["commit", "-m", "init"]);

    let mut cfg = mk_config(&dir, Preset::Adaptive);
    cfg.dream.refine_steps = 1;
    let mut gov = Governor::init_run(cfg).await.expect("governor");

    let seed = mk_proposal(
        None,
        "def solve(x):\n    return x\n",
        VariationOpKind::Seed,
        None,
        None,
    );
    let seed_rep = mk_report(
        seed.id,
        EvalTier::Full,
        10.0,
        BTreeMap::new(),
        BTreeMap::new(),
    );
    let seed_res = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");
    let sid = seed_res.candidate_id;

    let co1 = gov
        .checkout_branch(BranchCheckoutRequest {
            branch_index: 0,
            island_id: Some(IslandId::new(0)),
            origin: BranchOrigin::New,
            direction_id: Some("branch_dir_alpha".into()),
            baseline_mode: None,
            parent_candidate_id: Some(sid),
            reset_to_base: false,
        })
        .expect("co1");
    // Dirty both tracked file and untracked file inside the git branch worktree.
    fs::write(co1.worktree_path.join("main.py"), "DIRTY = True\n").unwrap();
    fs::write(co1.worktree_path.join("scratch.tmp"), "untracked\n").unwrap();

    // Eval with paradigm == None inherits branch_dir_alpha and exhausts the R=1 slot.
    let c1 = mk_proposal(
        Some(sid),
        "def solve(x):\n    return x + 10\n",
        VariationOpKind::Diff,
        None,
        Some(0),
    );
    let c1_rep = mk_report(
        c1.id,
        EvalTier::Full,
        12.0,
        BTreeMap::new(),
        BTreeMap::new(),
    );
    gov.evaluate_and_commit(c1, Some(c1_rep)).await.expect("c1");
    assert_eq!(
        gov.dream_engine()
            .catalog()
            .direction("branch_dir_alpha")
            .unwrap()
            .total_attempts,
        1
    );
    assert_eq!(
        gov.dream_engine().branch_grid().get(0).unwrap().status,
        BranchStatus::Promoted
    );

    // Re-checkout with reset_to_base=false MUST reset cleanly because slot is no longer incubating.
    let co2 = gov
        .checkout_branch(BranchCheckoutRequest {
            branch_index: 0,
            island_id: Some(IslandId::new(0)),
            origin: BranchOrigin::New,
            direction_id: Some("branch_dir_beta".into()),
            baseline_mode: None,
            parent_candidate_id: None,
            reset_to_base: false,
        })
        .expect("co2 reset");
    assert_eq!(co2.refine_step, 0);
    assert_eq!(co2.status, BranchStatus::Open);
    assert!(!co2.worktree_path.join("scratch.tmp").exists());

    // Proposal with a DIFFERENT explicit paradigm still records against registered branch_dir_beta.
    let mut c2 = mk_proposal(
        Some(sid),
        "def solve(x):\n    for _ in range(3):\n        x += 1\n    return x\n",
        VariationOpKind::Diff,
        None,
        Some(0),
    );
    c2.paradigm = Some("explicit_other_dir".into());
    let c2_rep = mk_report(
        c2.id,
        EvalTier::Full,
        13.0,
        BTreeMap::new(),
        BTreeMap::new(),
    );
    gov.evaluate_and_commit(c2, Some(c2_rep)).await.expect("c2");
    assert_eq!(
        gov.dream_engine()
            .catalog()
            .direction("branch_dir_beta")
            .unwrap()
            .total_attempts,
        1
    );
    assert_eq!(
        gov.dream_engine()
            .catalog()
            .direction("explicit_other_dir")
            .unwrap()
            .total_attempts,
        1
    );

    drop(gov);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn d9_replay_adaptive_prune_ratio_and_operator_affinity() {
    let mut nodes = Vec::new();
    let mut seq = 0usize;
    for b in 0..4 {
        let tag = if b == 0 { "e1explore" } else { "m2parameter" };
        for a in 0..4 {
            let score = if b == 0 {
                5.0 + 3.0 * a as f64
            } else {
                1.0 + 0.1 * a as f64
            };
            nodes.push(TraceNode {
                id: format!("b{b}_a{a}"),
                branch: b,
                seq,
                attempt: a,
                parent_id: (a > 0).then(|| format!("b{b}_a{}", a - 1)),
                score,
                valid: true,
                evaluated: true,
                outcome_class: OutcomeClass::Success,
                direction_id: Some(format!("dir_{b}")),
                mechanism: format!("mech_{b}"),
                tags: vec![tag.to_owned()],
                cost_usd: 0.01,
            });
            seq += 1;
        }
    }
    let trace = TraceWorld {
        schema_version: 1,
        run_id: "replay-adaptive".into(),
        cycle: 1,
        task_name: "bench".into(),
        baseline_score: 1.0,
        best_score: 14.0,
        nodes,
        created_at: Utc::now(),
    };
    let exploitative = StrategyPolicy {
        id: "exploit".into(),
        name: "exploit".into(),
        version: 1,
        prompt_template: None,
        operator_weights: BTreeMap::from([
            (VariationOpKind::E1Explore, 0.9),
            (VariationOpKind::M2Parameter, 0.1),
        ]),
        exploration_coeff: 0.5,
        rhai_script: None,
        parameters: BTreeMap::new(),
        score: None,
    };
    let exploratory = StrategyPolicy {
        id: "explore".into(),
        name: "explore".into(),
        version: 2,
        prompt_template: None,
        operator_weights: BTreeMap::from([
            (VariationOpKind::E1Explore, 0.1),
            (VariationOpKind::M2Parameter, 0.9),
        ]),
        exploration_coeff: 2.2,
        rhai_script: None,
        parameters: BTreeMap::new(),
        score: None,
    };
    let cmp = compare_policies_on_traces(
        &exploitative,
        &exploratory,
        &[trace],
        DreamReplayConfig::default(),
    )
    .expect("compare");
    assert!(cmp.candidate.mean_auc > 0.0);
    assert!(cmp.incumbent.mean_auc > 0.0);
    assert!(
        cmp.reward_delta.abs() > 1e-4,
        "distinct policies without explicit prune_ratio must differ: delta={}",
        cmp.reward_delta
    );
    assert!(
        cmp.should_promote,
        "expected exploitative policy to beat exploratory: cand={:?} inc={:?} delta={} reason={}",
        cmp.candidate.reward, cmp.incumbent.reward, cmp.reward_delta, cmp.reason
    );
}

#[tokio::test]
async fn d10_python_bridge_proxy_score_relative_cascade_and_paired_baseline() {
    let dir = temp_dir("d10-bridge");
    let base_dir = dir.join("baseline");
    fs::create_dir_all(&base_dir).unwrap();
    let eval_py = dir.join("eval.py");
    fs::write(
        &eval_py,
        r#"import os
def evaluate_stage1(path):
    assert os.environ.get("BRACHIS_BASELINE_DIR")
    return {
        "combined_score": 40.0,
        "phase_breakdown_ms": {"parse_ms": 10.0, "solve_ms": 30.0},
    }
def evaluate_stage2(path):
    return {
        "combined_score": 80.0,
        "paired_baseline_samples": [30.0, 31.0, 29.0, 30.5],
        "samples": [40.0, 41.0, 39.5, 40.5],
        "hotspots": [{"function": "hot_kernel", "pct_time": 90.0}],
    }
"#,
    )
    .unwrap();

    // Fast tier stops at stage 1 and tags fallback hotspot as benchmark_bucket.
    let fast_bridge = PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(10))
        .with_cascade(true, vec![0.5])
        .with_baseline_score(Some(50.0))
        .with_paired_baseline_dir(Some(base_dir.clone()));
    let fast_rep = fast_bridge
        .evaluate_code(CandidateId::new(), "x = 1\n", Some(&dir), EvalTier::Fast)
        .await
        .expect("fast");
    assert_eq!(fast_rep.status, EvalStatus::Passed);
    assert_eq!(
        fast_rep.evidence.raw_json.as_ref().unwrap()["stage_reached"],
        1
    );
    assert_eq!(
        fast_rep.evidence.raw_json.as_ref().unwrap()["hotspots"][0]["kind"],
        "benchmark_bucket"
    );
    assert_eq!(fast_rep.measurements.proxy_stage_score, Some(40.0));

    // Full tier with baseline_score=50 => relative threshold 25.0 => 40.0 passes to stage 2!
    let full_rep = fast_bridge
        .evaluate_code(CandidateId::new(), "x = 1\n", Some(&dir), EvalTier::Full)
        .await
        .expect("full");
    assert_eq!(
        full_rep.evidence.raw_json.as_ref().unwrap()["stage_reached"],
        2
    );
    assert_eq!(full_rep.primary_score, Some(80.0));
    assert_eq!(full_rep.measurements.proxy_stage_score, Some(40.0));
    assert_eq!(
        full_rep.measurements.paired_baseline_samples,
        vec![30.0, 31.0, 29.0, 30.5]
    );
    assert_eq!(
        full_rep.evidence.raw_json.as_ref().unwrap()["hotspots"][0]["kind"],
        "code_function"
    );

    // Relative threshold 0.5 * 100.0 = 50.0 stops 40.0 at stage 1.
    let strict_bridge = PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(10))
        .with_cascade(true, vec![0.5])
        .with_baseline_score(Some(100.0))
        .with_paired_baseline_dir(Some(base_dir));
    let stopped_rep = strict_bridge
        .evaluate_code(CandidateId::new(), "x = 1\n", Some(&dir), EvalTier::Full)
        .await
        .expect("stopped");
    assert_eq!(
        stopped_rep.evidence.raw_json.as_ref().unwrap()["stage_reached"],
        1
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn d11_d15_paired_gates_guard_metrics_and_ablation_unverified() {
    // High instance-to-instance variance masked unpaired Welch, but paired delta is +1.0 cleanly.
    let base = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0];
    let cand: Vec<f64> = base
        .iter()
        .enumerate()
        .map(|(i, b)| b + 1.0 + (i as f64) * 0.05)
        .collect();
    let pt = paired_ttest(&cand, &base, 0.05, true, true).expect("paired t");
    let wx = wilcoxon_signed_rank(&cand, &base, 0.05, true, true).expect("wilcoxon");
    assert!(pt.significant && pt.p_value < 0.001);
    assert!(wx.exact && wx.significant && wx.p_value < 0.01);

    let prog = Program {
        id: CandidateId::new(),
        run_id: RunId::from_slug("g"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: 0,
        code: "pass\n".into(),
        language: "python".into(),
        code_hash: "h".into(),
        git_oid: None,
        metrics: BTreeMap::new(),
        features: BTreeMap::new(),
        eval_report: None,
        variation_op: None,
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: AcceptanceState::Pending,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    };
    let mut rep = mk_report(
        prog.id,
        EvalTier::Full,
        51.0,
        BTreeMap::new(),
        BTreeMap::new(),
    );
    rep.measurements.paired_baseline_samples = base;
    rep.measurements
        .sample_stats
        .insert("combined_score".into(), compute_sample_stats(&cand));
    let progress = GlobalProgress {
        run_id: RunId::from_slug("g"),
        iteration: 1,
        max_iterations: 10,
        total_evaluations: 1,
        accepted_count: 1,
        rejected_count: 0,
        best_score: Some(50.0),
        best_candidate_id: None,
        best_observed_score: Some(50.0),
        best_observed_candidate_id: None,
        baseline_score: Some(50.0),
        stagnation_steps: 0,
        total_cost_usd: 0.0,
        islands: Vec::new(),
    };
    let gate = StatisticalPromoteGate::default();
    match gate.decide(&prog, &rep, &progress) {
        GateDecision::Accept {
            reason,
            is_new_best,
            ..
        } => {
            assert!(is_new_best);
            assert!(reason.starts_with("paired stat promote"), "got: {reason}");
        }
        other => panic!("expected paired accept, got {other:?}"),
    }

    // Guard metrics orient minimize vs maximize properly.
    let inc = BTreeMap::from([("accuracy".into(), 0.95), ("latency_ms".into(), 10.0)]);
    let bad_lat = BTreeMap::from([("accuracy".into(), 0.96), ("latency_ms".into(), 12.0)]);
    let guards = BTreeMap::from([("accuracy".into(), 0.01), ("latency_ms".into(), 0.05)]);
    assert!(check_guard_metrics(&bad_lat, &inc, &guards).is_err());
    let ok = BTreeMap::from([("accuracy".into(), 0.945), ("latency_ms".into(), 10.2)]);
    assert!(check_guard_metrics(&ok, &inc, &guards).is_ok());

    // NullModelAblationGate marks missing null_model_delta as ablation_unverified.
    let null_gate = NullModelAblationGate::default();
    match null_gate.decide(&prog, &rep, &progress) {
        GateDecision::Accept { reason, .. } => {
            assert!(reason.contains("ablation_unverified"), "got: {reason}");
        }
        other => panic!("expected unverified accept, got {other:?}"),
    }
}

#[test]
fn d13_d18_docker_init_flag_and_amdahl_overlap_stripping() {
    let ev = DockerEvaluator::new(DockerEvalConfig::new(
        "python:3.12-slim",
        vec!["python3".into(), "eval.py".into()],
    ));
    let args = ev.build_docker_args(&PathBuf::from("/tmp/wt"));
    assert!(args.iter().any(|a| a == "--init"));

    let phases = BTreeMap::from([
        ("synth_total_ms".into(), 100.0),
        ("inproc_p12_ms".into(), 60.0),
        ("inproc_p1_ms".into(), 20.0),
        ("inproc_p2_ms".into(), 40.0),
        ("dev_arm64_ms".into(), 40.0),
        ("dev_p1_ms".into(), 25.0),
        ("dev_p2_ms".into(), 15.0),
    ]);
    let (items, _) = compute_amdahl_attribution(&phases, None);
    let names: Vec<&str> = items.iter().map(|i| i.name.as_str()).collect();
    assert!(!names.contains(&"synth_total_ms"));
    assert!(!names.contains(&"inproc_p12_ms"));
    assert!(!names.contains(&"dev_arm64_ms"));
    let pct_sum: f64 = items.iter().map(|i| i.pct).sum();
    assert!((pct_sum - 100.0).abs() < 1e-6);
}

#[tokio::test]
async fn sqlite_synthesis_tables_and_actor_roundtrip() {
    let dir = temp_dir("sqlite-synth");
    let db_path = dir.join("brachis.db");
    let run_id = RunId::from_slug("synth-run");
    let now = Utc::now();
    let cfg = mk_config(&dir, Preset::Adaptive);
    let run = RunRecord {
        id: run_id.clone(),
        name: Some("synth".into()),
        preset: "hybrid".into(),
        status: "running".into(),
        config: cfg,
        workspace_dir: dir.to_string_lossy().into_owned(),
        baseline_score: None,
        best_score: None,
        best_candidate_id: None,
        iteration: 0,
        max_iterations: 10,
        total_evaluations: 0,
        accepted_count: 0,
        rejected_count: 0,
        stagnation_steps: 0,
        total_cost_usd: 0.0,
        git_accepted_oid: None,
        created_at: now,
        updated_at: now,
    };

    let store = SqliteStore::open(&db_path).expect("open sqlite");
    store.upsert_run(&run).expect("upsert run");
    let tables = store.table_names().expect("tables");
    for t in [
        "portfolio_specialists",
        "counterexample_archive",
        "verified_primitives",
    ] {
        assert!(tables.iter().any(|n| n == t), "missing table {t}");
    }
    store
        .save_portfolio_specialist(&run_id, "sp_fast", &serde_json::json!({"vbs_gain": 0.12}))
        .expect("save sp");
    store
        .save_counterexample(&run_id, "ce_edge", &serde_json::json!({"input": "0\n"}))
        .expect("save ce");
    store
        .save_verified_primitive(&run_id, "prim_gcd", &serde_json::json!({"speedup": 2.3}))
        .expect("save prim");
    assert_eq!(store.load_portfolio_specialists(&run_id).unwrap().len(), 1);
    assert_eq!(store.load_counterexamples(&run_id).unwrap().len(), 1);
    assert_eq!(store.load_verified_primitives(&run_id).unwrap().len(), 1);
    drop(store);

    let handle =
        PersistenceHandle::spawn(PersistenceConfig::from_state_dir(&dir)).expect("spawn actor");
    let p_id = CandidateId::new();
    let prog = Program {
        id: p_id,
        run_id: run_id.clone(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: 1,
        code: "def f(): return 1\n".into(),
        language: "python".into(),
        code_hash: "h".into(),
        git_oid: None,
        metrics: BTreeMap::new(),
        features: BTreeMap::new(),
        eval_report: None,
        variation_op: Some(VariationOpKind::Seed),
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: AcceptanceState::Pending,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: now,
    };
    let mut bundle = CandidateCommitBundle::minimal(run_id.clone(), prog, None, None, None);
    bundle
        .portfolio_specialists
        .push(("sp_mem".into(), serde_json::json!({"role": "mem"})));
    bundle
        .counterexamples
        .push(("ce_big".into(), serde_json::json!({"input": "999\n"})));
    bundle
        .verified_primitives
        .push(("prim_fft".into(), serde_json::json!({"verified": true})));
    handle.commit_bundle(bundle).await.expect("commit bundle");
    handle
        .save_portfolio_specialist(run_id.clone(), "sp_direct", serde_json::json!({"ok": true}))
        .await
        .expect("direct sp");

    assert_eq!(
        handle
            .load_portfolio_specialists(run_id.clone())
            .await
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        handle
            .load_counterexamples(run_id.clone())
            .await
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        handle
            .load_verified_primitives(run_id.clone())
            .await
            .unwrap()
            .len(),
        2
    );
    handle.shutdown().await.expect("shutdown");
    let _ = fs::remove_dir_all(&dir);
}
