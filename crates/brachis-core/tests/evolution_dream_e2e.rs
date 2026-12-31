//! End-to-end multi-generation integration tests covering:
//! 1. Synthetic two-peak fitness-valley escape with 3-layer orthogonal acceptance gates
//!    (`ValidMeasurement` / `SteppingStoneAdmit` / `ChampionPromote`) and automatic incumbent sample injection.
//! 2. Dream-RSI offline 5-point `beta` replay strict promotion + 9-state `DirectionCatalog`.
//! 3. Physical `BranchGrid W x R` git worktrees, atomic persistence (`offspring_count`, Pareto,
//!    migrant clones), and full `Governor::open_run` state restoration.
//! 4. `ConstantTuner` Sobol advancement across `Pending` trials + persistent multi-file/block-free GEPA merge.
//! 5. `decompose_python_script_with_options` exit-status validation + mutually exclusive Amdahl phases,
//!    `PythonBridgeEvaluator` `syn:`/`synth:` deduplication, and `PreGate` scope/structural/version guards.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use brachis_core::config::{
    BaselineMode, DatabaseConfig, DreamConfig, EvaluatorConfig, EvolutionConfig, Preset,
};
use brachis_core::dream::{
    BranchOrigin, DirectionAttempt, DirectionCatalog, DirectionStatus, OutcomeClass,
    TRACE_WORLD_SCHEMA_VERSION, TraceNode, TraceWorld,
};
use brachis_core::eval::makefun::compute_sample_stats;
use brachis_core::eval::python_bridge::PythonBridgeEvaluator;
use brachis_core::eval::timing::{DecomposeOptions, decompose_python_script_with_options};
use brachis_core::governor::{BranchCheckoutRequest, EngineHandle, Governor};
use brachis_core::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, GitOid, IntegrityChecks, IslandId,
    MeasurementTensor, PreGateVerdict, Proposal, RunId, SandboxHandle, ScopePolicy, SearchMode,
    StrategyPolicy, VariationOpKind,
};
use brachis_core::storage::SqliteStore;
use brachis_core::storage::ledger::{JsonlLedger, event_kinds};
use brachis_core::traits::{ArchiveIndex, EvalPipeline};
use brachis_core::tuner::{ConstantTuner, TunerAlgorithm, TunerConfig};
use chrono::Utc;
use uuid::Uuid;

struct TempDir(PathBuf);
impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("evolve-e2e-{prefix}-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn init_git_repo(dir: &Path) {
    let run = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .expect("git command");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(&["init", "-b", "main"]);
    run(&["config", "user.email", "evolve-test@example.com"]);
    run(&["config", "user.name", "Evolve Test"]);
    fs::write(dir.join("seed.py"), "def solve(x):\n    return x + 1\n").expect("write seed");
    run(&["add", "."]);
    run(&["commit", "-m", "initial seed"]);
}

fn make_report(
    candidate_id: CandidateId,
    tier: EvalTier,
    score: f64,
    samples: &[f64],
    per_task: BTreeMap<String, f64>,
) -> EvalReport {
    EvalReport {
        candidate_id,
        status: EvalStatus::Passed,
        tier,
        primary_score: Some(score),
        measurements: MeasurementTensor {
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
            per_task_scores: per_task,
            sample_stats: BTreeMap::from([(
                "combined_score".to_owned(),
                compute_sample_stats(samples),
            )]),
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 5,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

fn make_proposal(
    parent_id: Option<CandidateId>,
    island_id: IslandId,
    branch_index: Option<usize>,
    code: &str,
) -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id,
        secondary_parent_ids: Vec::new(),
        island_id,
        variation_op: VariationOpKind::FullRewrite,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: Some("e2e test proposal".to_owned()),
        thought: None,
        model: Some("test-model".to_owned()),
        cost_usd: Some(0.01),
        latency_ms: Some(10),
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: Some("valley_escape".to_owned()),
        search_mode: Some(SearchMode::ArchitecturalPivot),
        ticket_id: None,
        branch_index,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    }
}

#[tokio::test]
async fn two_peak_fitness_valley_escape_three_layer_gates_and_stat_promotion() {
    let tmp = TempDir::new("valley-escape");
    let cfg = EvolutionConfig {
        preset: Preset::MicroKernel,
        workspace_dir: tmp.path().to_path_buf(),
        state_dir: tmp.path().join("state"),
        database: DatabaseConfig {
            num_islands: 2,
            ..DatabaseConfig::default()
        },
        dream: DreamConfig {
            branch_width: 2,
            refine_steps: 3,
            min_structural_change_ratio: 0.0,
            ..DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };

    let mut gov = Governor::init_run(cfg).await.expect("init governor");

    // 1. Seed peak A (score = 10.0, 6 samples).
    let mut seed_prop = make_proposal(
        None,
        IslandId::new(0),
        Some(0),
        "def solve(x):\n    return x + 10\n",
    );
    seed_prop.variation_op = VariationOpKind::Seed;
    seed_prop.search_mode = None;
    let seed_id = seed_prop.id;
    let seed_rep = make_report(
        seed_id,
        EvalTier::Full,
        10.0,
        &[9.9, 10.0, 10.1, 9.95, 10.05, 10.0],
        BTreeMap::from([("t1".into(), 10.0), ("t2".into(), 10.0)]),
    );
    let seed_res = gov
        .evaluate_and_commit_with_tier(seed_prop, Some(seed_rep), Some(EvalTier::Full))
        .await
        .expect("commit seed");
    assert!(seed_res.acceptance.valid_measurement);
    assert!(seed_res.acceptance.champion_promoted);
    assert_eq!(gov.progress().best_score, Some(10.0));

    // Checkout branch 1 to incubate a new paradigm crossing a fitness valley (10.0 -> 6.0 -> 8.5 -> 18.0).
    let b1 = gov
        .checkout_branch(BranchCheckoutRequest {
            branch_index: 1,
            island_id: Some(IslandId::new(1)),
            origin: BranchOrigin::New,
            direction_id: Some("frequency_transform".to_owned()),
            baseline_mode: Some(BaselineMode::CleanWithChampionHistory),
            parent_candidate_id: Some(seed_id),
            reset_to_base: true,
        })
        .expect("checkout branch 1");
    assert_eq!(b1.branch_index, 1);

    // 2. Valley step 1: score drops from 10.0 to 6.0 on incubating branch b1.
    // Must pass Layer 1 (ValidMeasurement) and Layer 2 (SteppingStoneAdmit via incubation),
    // NOT Layer 3 (ChampionPromote), and MUST update Bandit n_completed (never n_failed!).
    let valley_prop = make_proposal(
        Some(seed_id),
        IslandId::new(1),
        Some(1),
        "def solve(x):\n    state = [x * i for i in range(4)]\n    return sum(state)\n",
    );
    let valley_id = valley_prop.id;
    let valley_rep = make_report(
        valley_id,
        EvalTier::Full,
        6.0,
        &[5.9, 6.0, 6.1, 6.0, 5.95, 6.05],
        BTreeMap::from([("t1".into(), 6.0), ("t2".into(), 6.0)]),
    );
    let valley_res = gov
        .evaluate_and_commit_with_tier(valley_prop, Some(valley_rep), Some(EvalTier::Full))
        .await
        .expect("commit valley");
    assert!(
        valley_res.acceptance.valid_measurement,
        "Layer 1 must mark valid measurement"
    );
    assert!(
        valley_res.acceptance.stepping_stone_admitted,
        "Layer 2 must admit incubating stepping stone: {:?}",
        valley_res.acceptance
    );
    assert!(
        !valley_res.acceptance.champion_promoted,
        "Layer 3 must not promote regression"
    );
    assert_eq!(gov.progress().best_score, Some(10.0));
    assert!(
        gov.archive().get(valley_id).is_some(),
        "incubating stepping stone must be retained in archive"
    );

    // Verify AsymmetricUcb / Bandit recorded a completed valid measurement, NOT a failed arm pull.
    let scheduler_state = gov.scheduler().export_state().expect("export scheduler");
    let st = &scheduler_state["state"];
    let completed_1 = st["n_completed"][1].as_f64().unwrap_or(0.0);
    let failed_1 = st["n_failed"][1].as_f64().unwrap_or(0.0);
    assert!(
        completed_1 >= 1.0,
        "valid passed measurement must increment n_completed for island 1: {scheduler_state}"
    );
    assert_eq!(
        failed_1, 0.0,
        "valid passed non-champion eval must NEVER route to update_failed: {scheduler_state}"
    );

    // 3. Valley step 2: refine branch b1 (6.0 -> 8.5, improving over branch parent 6.0).
    let climb_prop = make_proposal(
        Some(valley_id),
        IslandId::new(1),
        Some(1),
        "def solve(x):\n    state = [x * (i + 1) for i in range(6)]\n    return sum(state) // 2\n",
    );
    let climb_id = climb_prop.id;
    let climb_rep = make_report(
        climb_id,
        EvalTier::Full,
        8.5,
        &[8.4, 8.5, 8.6, 8.45, 8.55, 8.5],
        BTreeMap::from([("t1".into(), 8.5), ("t2".into(), 8.5)]),
    );
    let climb_res = gov
        .evaluate_and_commit_with_tier(climb_prop, Some(climb_rep), Some(EvalTier::Full))
        .await
        .expect("commit climb");
    assert!(climb_res.acceptance.valid_measurement);
    assert!(climb_res.acceptance.stepping_stone_admitted);
    assert!(!climb_res.acceptance.champion_promoted);
    assert_eq!(gov.progress().best_score, Some(10.0));

    // 4. Peak B candidate evaluated at EvalTier::Fast (score = 18.0):
    // Layer 3 MUST strictly forbid champion promotion on non-Full tier!
    let fast_prop = make_proposal(
        Some(climb_id),
        IslandId::new(1),
        Some(1),
        "def solve(x):\n    return (x * x) + 18\n",
    );
    let fast_id = fast_prop.id;
    let fast_rep = make_report(
        fast_id,
        EvalTier::Fast,
        18.0,
        &[17.9, 18.0, 18.1, 17.95, 18.05, 18.0],
        BTreeMap::from([("t1".into(), 18.0), ("t2".into(), 18.0)]),
    );
    let fast_res = gov
        .evaluate_and_commit_with_tier(fast_prop, Some(fast_rep), Some(EvalTier::Fast))
        .await
        .expect("commit fast peak");
    assert!(fast_res.acceptance.valid_measurement);
    assert!(fast_res.acceptance.stepping_stone_admitted);
    assert!(
        !fast_res.acceptance.champion_promoted,
        "EvalTier::Fast MUST NEVER promote global champion"
    );
    assert_eq!(gov.progress().best_score, Some(10.0));

    // 4b. Noisy overlapping `combined_score` candidate (mean 10.05 vs incumbent 10.0, p >> 0.05):
    // Layer 3 MUST pass incumbent `combined_score` sample_stats into Welch + Mann-Whitney and
    // REJECT champion promotion (proving it does NOT silently fall back to HardScalarRatchet)!
    let noisy_prop = make_proposal(
        Some(climb_id),
        IslandId::new(1),
        Some(1),
        "def solve(x):\n    return (x * x) + 10\n",
    );
    let noisy_id = noisy_prop.id;
    let noisy_rep = make_report(
        noisy_id,
        EvalTier::Full,
        10.05,
        &[9.0, 11.1, 9.2, 10.9, 9.5, 10.6],
        BTreeMap::from([("t1".into(), 10.05), ("t2".into(), 10.05)]),
    );
    let noisy_res = gov
        .evaluate_and_commit_with_tier(noisy_prop, Some(noisy_rep), Some(EvalTier::Full))
        .await
        .expect("commit noisy candidate");
    assert!(noisy_res.acceptance.valid_measurement);
    assert!(
        !noisy_res.acceptance.champion_promoted,
        "noisy non-significant combined_score candidate MUST NOT beat Welch + Mann-Whitney: {:?}",
        noisy_res.acceptance
    );
    assert_eq!(gov.progress().best_score, Some(10.0));

    // 5. Peak B evaluated at EvalTier::Full with 6 samples:
    // Incumbent champion sample_stats ([9.9..10.1]) are automatically passed to Welch + Mann-Whitney,
    // enabling strict statistical champion promotion to 18.0!
    let full_prop = make_proposal(
        Some(climb_id),
        IslandId::new(1),
        Some(1),
        "def solve(x):\n    return (x * x) + 19\n",
    );
    let full_id = full_prop.id;
    let full_rep = make_report(
        full_id,
        EvalTier::Full,
        18.0,
        &[17.9, 18.0, 18.1, 17.95, 18.05, 18.0],
        BTreeMap::from([("t1".into(), 18.0), ("t2".into(), 18.0)]),
    );
    let full_res = gov
        .evaluate_and_commit_with_tier(full_prop, Some(full_rep), Some(EvalTier::Full))
        .await
        .expect("commit full peak");
    assert!(full_res.acceptance.valid_measurement);
    assert!(
        full_res.acceptance.champion_promoted,
        "Full-tier statistically superior peak B must promote"
    );
    assert_eq!(gov.progress().best_score, Some(18.0));
    assert_eq!(gov.progress().best_candidate_id, Some(full_id));
}

#[tokio::test]
async fn dream_rsi_offline_replay_strict_promotion_and_direction_catalog() {
    let tmp = TempDir::new("dream-replay");
    let cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: tmp.path().to_path_buf(),
        state_dir: tmp.path().join("state"),
        dream: DreamConfig {
            branch_width: 4,
            refine_steps: 3,
            replay_max_workers: 4,
            replay_parallelism_penalty: 0.05,
            shared_trace_pool_dir: Some(tmp.path().join("shared_pool")),
            ..DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };

    let handle = EngineHandle::init_run(cfg.clone())
        .await
        .expect("init engine");

    // Seed a rich 4-branch x 4-step TraceWorld directly into the run's trace pool so offline replay
    // rewards aggressive pruning of dead branches (higher budget-attainment AUC).
    let mut nodes = Vec::new();
    let mut seq = 0usize;
    let branch_curves: [(usize, &str, [f64; 4]); 4] = [
        (0, "dead_branch_a", [1.02, 1.03, 1.04, 1.04]),
        (1, "dead_branch_b", [1.01, 1.02, 1.02, 1.03]),
        (2, "breakthrough_branch", [1.9, 2.8, 3.6, 4.0]),
        (3, "dead_branch_c", [1.05, 1.06, 1.07, 1.07]),
    ];
    for (branch, dir, scores) in branch_curves {
        for (attempt, score) in scores.into_iter().enumerate() {
            nodes.push(TraceNode {
                id: format!("b{branch}_a{attempt}"),
                branch,
                seq,
                attempt,
                parent_id: (attempt > 0).then(|| format!("b{branch}_a{}", attempt - 1)),
                score,
                valid: true,
                evaluated: true,
                outcome_class: OutcomeClass::Success,
                direction_id: Some(dir.to_owned()),
                mechanism: dir.to_owned(),
                tags: Vec::new(),
                cost_usd: 0.01,
            });
            seq += 1;
        }
    }
    let world = TraceWorld {
        schema_version: TRACE_WORLD_SCHEMA_VERSION,
        run_id: handle.run_id().as_str().to_owned(),
        cycle: 1,
        task_name: "synthetic_opt".to_owned(),
        baseline_score: 1.0,
        best_score: 4.0,
        nodes,
        created_at: Utc::now(),
    };

    let pool_dir = cfg
        .state_dir
        .join("runs")
        .join(handle.run_id().as_str())
        .join("trace_pool");
    fs::create_dir_all(&pool_dir).expect("create trace pool dir");
    fs::write(
        pool_dir.join("cycle_0001.json"),
        serde_json::to_string_pretty(&world).expect("serialize world"),
    )
    .expect("write trace world");

    // 1. Superior pruning policy opens all 4 roots in parallel then prunes dead branches aggressively
    //    to spend refinement budget directly on breakthrough_branch!
    let strong_policy = StrategyPolicy {
        id: "strong-pruner".to_owned(),
        name: "sigmoid_mad_weighted".to_owned(),
        version: 2,
        prompt_template: None,
        operator_weights: BTreeMap::new(),
        exploration_coeff: 2.0,
        rhai_script: None,
        parameters: BTreeMap::from([
            ("root_batch_fraction".to_owned(), 1.0),
            ("prune_ratio".to_owned(), 0.75),
            ("min_keep_fraction".to_owned(), 0.25),
        ]),
        score: None,
    };
    let (promoted_strong, cmp_strong) = handle
        .promote_policy_via_dream(strong_policy, false, false)
        .await
        .expect("replay strong policy");
    assert_eq!(
        cmp_strong.candidate.beta_points.len(),
        5,
        "must evaluate 5-point beta sweep"
    );
    assert!(
        promoted_strong && cmp_strong.reward_delta > 0.0,
        "superior pruning policy must strictly beat incumbent: cmp={cmp_strong:?}"
    );

    // 2. Now propose an inferior policy (stops at roots, never reaches breakthrough peak) against
    //    the promoted strong_policy incumbent — strict promotion MUST reject it!
    let weak_policy = StrategyPolicy {
        id: "weak-roots-only".to_owned(),
        name: "sigmoid_mad_weighted".to_owned(),
        version: 3,
        prompt_template: None,
        operator_weights: BTreeMap::new(),
        exploration_coeff: 0.5,
        rhai_script: None,
        parameters: BTreeMap::from([
            ("branch_count".to_owned(), 2.0),
            ("refine_count".to_owned(), 0.0),
            ("root_batch_fraction".to_owned(), 0.5),
        ]),
        score: None,
    };
    let (promoted_weak, cmp_weak) = handle
        .promote_policy_via_dream(weak_policy, false, false)
        .await
        .expect("replay weak policy");
    assert!(
        !promoted_weak && cmp_weak.reward_delta <= 0.0,
        "inferior policy must NOT beat promoted strong incumbent (delta={:.4})",
        cmp_weak.reward_delta
    );

    // Confirm DREAM_POLICY_PROMOTED forensic event was written to ledger.jsonl.
    let ledger = JsonlLedger::new(&cfg.state_dir);
    let events = ledger
        .read_all(handle.run_id())
        .expect("read ledger events");
    assert!(
        events
            .iter()
            .any(|e| e.kind == event_kinds::DREAM_POLICY_PROMOTED),
        "expected dream_policy_promoted event in ledger"
    );

    // 3. Verify 9-state DirectionCatalog saturation forcing Combination/New + Repair queue.
    let mut catalog = DirectionCatalog::new("synthetic_opt");
    for i in 0..4 {
        catalog.record_attempt(&DirectionAttempt {
            attempt_id: format!("a-{i}"),
            direction_id: "direction_a".into(),
            mechanism: "cache line tiling".into(),
            branch: 0,
            step: i,
            outcome_class: OutcomeClass::Success,
            score: Some(1.0),
            improved_over_parent: i == 0,
            improved_over_best: i == 0,
            evidence: "measured".into(),
        });
    }
    assert!(
        catalog.is_saturated("direction_a"),
        "repeated non-improving evaluations must mark direction Saturated: {:?}",
        catalog.directions().get("direction_a")
    );
    assert_eq!(
        catalog.directions()["direction_a"].status,
        DirectionStatus::Saturated
    );

    // Add a second promising direction so Combination is recommended at top priority.
    catalog.record_attempt(&DirectionAttempt {
        attempt_id: "b-0".into(),
        direction_id: "direction_b".into(),
        mechanism: "vectorized reduction".into(),
        branch: 1,
        step: 0,
        outcome_class: OutcomeClass::Success,
        score: Some(2.5),
        improved_over_parent: true,
        improved_over_best: true,
        evidence: "strong gain".into(),
    });
    let recs = catalog.recommend_candidates();
    assert!(!recs.is_empty());
    assert!(
        recs[0].origin == BranchOrigin::Combination || recs[0].origin == BranchOrigin::New,
        "saturated catalog must prioritize Combination or New: {recs:?}"
    );

    // Record a recoverable ImplementationFailure and confirm Repair queue is prioritized.
    catalog.record_attempt(&DirectionAttempt {
        attempt_id: "c-err".into(),
        direction_id: "direction_c".into(),
        mechanism: "radix bucket sort".into(),
        branch: 2,
        step: 0,
        outcome_class: OutcomeClass::ImplementationFailure,
        score: None,
        improved_over_parent: false,
        improved_over_best: false,
        evidence: "NameError: name 'buckets' is not defined".into(),
    });
    assert_eq!(
        catalog.directions()["direction_c"].status,
        DirectionStatus::FailedButRecoverable
    );
    assert_eq!(catalog.directions()["direction_c"].repair_queue.len(), 1);
    let recs_after_err = catalog.recommend_candidates();
    assert!(
        recs_after_err
            .iter()
            .any(|c| c.origin == BranchOrigin::Repair),
        "recoverable implementation error must enqueue Repair candidate: {recs_after_err:?}"
    );
}

#[tokio::test]
async fn physical_branch_worktrees_atomic_commit_and_full_restart_recovery() {
    let tmp = TempDir::new("worktree-recovery");
    let repo_dir = tmp.path().join("repo");
    fs::create_dir_all(&repo_dir).expect("create repo dir");
    init_git_repo(&repo_dir);

    let cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: repo_dir.clone(),
        state_dir: tmp.path().join("state"),
        database: DatabaseConfig {
            num_islands: 2,
            migration_interval: 2,
            migration_rate: 0.5,
            ..DatabaseConfig::default()
        },
        dream: DreamConfig {
            branch_width: 2,
            refine_steps: 3,
            min_structural_change_ratio: 0.0,
            ..DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };

    let run_id: RunId;
    let seed_id: CandidateId;
    {
        let mut gov = Governor::init_run(cfg.clone()).await.expect("init gov");
        run_id = gov.run_id().clone();

        // Guard: AdaEvolve::should_spawn_island MUST be false before any evaluations occur.
        assert!(
            !gov.adaevolve().should_spawn_island(),
            "should_spawn_island must not trigger at total_evaluations == 0"
        );

        // Seed candidate on island 0.
        let mut seed_prop = make_proposal(
            None,
            IslandId::new(0),
            Some(0),
            "def solve(x):\n    return x + 1\n",
        );
        seed_prop.variation_op = VariationOpKind::Seed;
        seed_prop.search_mode = None;
        seed_id = seed_prop.id;
        let seed_rep = make_report(
            seed_id,
            EvalTier::Full,
            1.0,
            &[1.0, 1.0, 1.0],
            BTreeMap::from([("t1".into(), 1.0), ("t2".into(), 0.5)]),
        );
        gov.evaluate_and_commit_with_tier(seed_prop, Some(seed_rep), Some(EvalTier::Full))
            .await
            .expect("commit seed");

        // Materialize two physical isolated git branch worktrees (b0 Clean, b1 Ratchet).
        let b0 = gov
            .checkout_branch(BranchCheckoutRequest {
                branch_index: 0,
                island_id: Some(IslandId::new(0)),
                origin: BranchOrigin::New,
                direction_id: Some("clean_branch".into()),
                baseline_mode: Some(BaselineMode::CleanWithChampionHistory),
                parent_candidate_id: Some(seed_id),
                reset_to_base: true,
            })
            .expect("checkout b0");
        let b1 = gov
            .checkout_branch(BranchCheckoutRequest {
                branch_index: 1,
                island_id: Some(IslandId::new(1)),
                origin: BranchOrigin::New,
                direction_id: Some("ratchet_branch".into()),
                baseline_mode: Some(BaselineMode::RatchetChampion),
                parent_candidate_id: Some(seed_id),
                reset_to_base: true,
            })
            .expect("checkout b1");

        assert!(b0.worktree_path.is_dir(), "b0 worktree dir must exist");
        assert!(b1.worktree_path.is_dir(), "b1 worktree dir must exist");
        assert_ne!(b0.worktree_path, b1.worktree_path);
        // Edit inside b0 and verify b1 stays isolated.
        fs::write(b0.worktree_path.join("branch_marker.txt"), "branch-0-only").expect("write b0");
        assert!(
            !b1.worktree_path.join("branch_marker.txt").exists(),
            "b0 and b1 worktrees must be physically isolated"
        );

        // Commit two children off seed_id (triggering offspring_count increment + Pareto frontier).
        for (idx, (t1, t2, code)) in [
            (3.0, 1.0, "def solve(x):\n    return x * 3 + 1\n"),
            (1.2, 4.0, "def solve(x):\n    return x * 4 + 2\n"),
        ]
        .into_iter()
        .enumerate()
        {
            let child = make_proposal(Some(seed_id), IslandId::new(0), Some(0), code);
            let cid = child.id;
            let score = (t1 + t2) / 2.0;
            let rep = make_report(
                cid,
                EvalTier::Full,
                score,
                &[score; 4],
                BTreeMap::from([("t1".into(), t1), ("t2".into(), t2)]),
            );
            gov.evaluate_and_commit_with_tier(child, Some(rep), Some(EvalTier::Full))
                .await
                .unwrap_or_else(|e| panic!("commit child {idx}: {e}"));
        }

        // Verify in-memory parent offspring_count == 2, and automatic migration at interval=2 ran.
        let seed_mem = gov.archive().get(seed_id).expect("seed in memory");
        assert_eq!(
            seed_mem.offspring_count, 2,
            "parent offspring_count must increment in memory"
        );
    }

    // Trigger explicit migration via EngineHandle too (proves EngineHandle::migrate persists clones).
    {
        let handle = EngineHandle::open_run(&cfg.state_dir, run_id.clone())
            .await
            .expect("open handle for migrate");
        let _ = handle.migrate(Some(4)).await.expect("explicit migrate");
    }

    // Inspect SQLite directly to prove atomic persistence of offspring_count, Pareto frontier,
    // migrant clones (zero ghost IDs), and all controller/dream states.
    let db_path = cfg.state_dir.join("brachis.db");
    let store = SqliteStore::open(&db_path).expect("open sqlite");
    let seed_db = store
        .get_candidate(seed_id, None)
        .expect("get seed")
        .expect("seed exists");
    assert_eq!(
        seed_db.offspring_count, 2,
        "parent offspring_count must persist in SQLite"
    );
    let pareto_rows = store
        .list_pareto_frontier(&run_id, None)
        .expect("list pareto frontier");
    assert!(
        !pareto_rows.is_empty(),
        "Pareto frontier rows must be persisted in SQLite"
    );
    let all_cands = store
        .list_candidates_for_run(&run_id, None)
        .expect("list candidates");
    let migrants: Vec<_> = all_cands.iter().filter(|c| c.migrant).collect();
    assert!(
        !migrants.is_empty(),
        "cross-island migrant clones must be persisted in SQLite (no ghost IDs)"
    );
    for m in &migrants {
        if let Some(pid) = m.parent_id {
            assert!(
                all_cands.iter().any(|c| c.id == pid),
                "migrant parent_id {pid} must reference a real persisted candidate"
            );
        }
    }
    drop(store);

    // Reopen Governor from disk and verify full state recovery.
    let reopened = Governor::open_run(&cfg.state_dir, run_id.clone())
        .await
        .expect("reopen governor");
    assert_eq!(
        reopened
            .archive()
            .get(seed_id)
            .expect("restored seed")
            .offspring_count,
        2
    );
    let total_raw_visits: u64 = reopened.adaevolve().raw_visits().iter().sum();
    assert!(
        total_raw_visits >= 3,
        "AdaEvolveController must restore raw_visits: {total_raw_visits}"
    );
    assert!(
        !reopened.window_monitor().scores().is_empty(),
        "WindowMonitor must restore score history"
    );
    assert_eq!(reopened.dream_engine().branch_grid().branches().len(), 2);
    assert_eq!(
        reopened
            .dream_engine()
            .branch_grid()
            .get(0)
            .and_then(|s| s.direction_id.as_deref()),
        Some("clean_branch"),
        "BranchGridState must restore across open_run"
    );
}

#[tokio::test]
async fn tuner_sobol_advances_across_pending_trials_and_gepa_merge_persists_tracker() {
    // 1. Sobol and TPE must advance their Sobol startup index across Pending trials in warm_start.
    let src = "x = 0.5  # EVOLVE-PARAM(x, type=float, low=0.0, high=1.0)\n";
    for algo in [TunerAlgorithm::Sobol, TunerAlgorithm::MultivariateTpe] {
        let cfg = TunerConfig {
            algorithm: algo,
            seed: 7,
            n_startup_trials: 8,
            ..TunerConfig::default()
        };
        let mut t1 = ConstantTuner::from_source(src, cfg.clone()).expect("t1");
        let first = t1.ask().expect("ask 0");
        assert_eq!(first.state, EvalStatus::Pending);

        // Fresh tuner warm-started with the still-Pending first trial MUST suggest a distinct point!
        let mut t2 = ConstantTuner::from_source(src, cfg).expect("t2");
        t2.warm_start(std::slice::from_ref(&first));
        let second = t2.ask().expect("ask 1");
        assert_ne!(
            first.params["x"], second.params["x"],
            "{algo:?} repeated Sobol index 0 across Pending trial!"
        );
    }

    // 2. Multi-file + block-free GEPA merge with persistent MergeTracker (no repeated triplets).
    let tmp = TempDir::new("gepa-merge-tracker");
    let cfg = EvolutionConfig {
        preset: Preset::Portfolio,
        workspace_dir: tmp.path().to_path_buf(),
        state_dir: tmp.path().join("state"),
        dream: DreamConfig {
            min_structural_change_ratio: 0.0,
            ..DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };
    let mut gov = Governor::init_run(cfg).await.expect("init gepa gov");

    let base_main = "def solve_a(x):\n    return x + 1\n\ndef solve_b(x):\n    return x + 2\n";
    let base_helper = "def aux(x):\n    return x\n";

    let mut p_root = make_proposal(None, IslandId::new(0), None, base_main);
    p_root.variation_op = VariationOpKind::Seed;
    p_root.search_mode = None;
    p_root.candidate_files = BTreeMap::from([
        ("main.py".into(), base_main.into()),
        ("helper.py".into(), base_helper.into()),
    ]);
    p_root.entrypoint_path = Some("main.py".into());
    let root_id = p_root.id;
    let r_root = make_report(
        root_id,
        EvalTier::Full,
        1.0,
        &[1.0],
        BTreeMap::from([("t1".into(), 1.0), ("t2".into(), 1.0)]),
    );
    gov.evaluate_and_commit_with_tier(p_root, Some(r_root), Some(EvalTier::Full))
        .await
        .expect("root");

    // Specialist A improves solve_a in main.py (no EVOLVE-BLOCK markers!).
    let main_a = "def solve_a(x):\n    return x * 10 + 1\n\ndef solve_b(x):\n    return x + 2\n";
    let mut p_a = make_proposal(Some(root_id), IslandId::new(0), None, main_a);
    p_a.candidate_files = BTreeMap::from([
        ("main.py".into(), main_a.into()),
        ("helper.py".into(), base_helper.into()),
    ]);
    p_a.entrypoint_path = Some("main.py".into());
    let id_a = p_a.id;
    let r_a = make_report(
        id_a,
        EvalTier::Full,
        3.0,
        &[3.0],
        BTreeMap::from([("t1".into(), 5.0), ("t2".into(), 1.0)]),
    );
    gov.evaluate_and_commit_with_tier(p_a, Some(r_a), Some(EvalTier::Full))
        .await
        .expect("specialist A");

    // Specialist B improves helper.py and solve_b in main.py.
    let main_b = "def solve_a(x):\n    return x + 1\n\ndef solve_b(x):\n    return x * 20 + 2\n";
    let helper_b = "def aux(x):\n    return x * 5\n";
    let mut p_b = make_proposal(Some(root_id), IslandId::new(0), None, main_b);
    p_b.candidate_files = BTreeMap::from([
        ("main.py".into(), main_b.into()),
        ("helper.py".into(), helper_b.into()),
    ]);
    p_b.entrypoint_path = Some("main.py".into());
    let id_b = p_b.id;
    let r_b = make_report(
        id_b,
        EvalTier::Full,
        3.0,
        &[3.0],
        BTreeMap::from([("t1".into(), 1.0), ("t2".into(), 5.0)]),
    );
    gov.evaluate_and_commit_with_tier(p_b, Some(r_b), Some(EvalTier::Full))
        .await
        .expect("specialist B");

    let merged = gov
        .try_gepa_merge()
        .expect("first try_gepa_merge should merge block-free multi-file specialists");
    assert!(
        merged.proposed_code.contains("x * 10 + 1"),
        "merged main missing specialist A"
    );
    assert!(
        merged.proposed_code.contains("x * 20 + 2"),
        "merged main missing specialist B"
    );
    assert_eq!(
        merged.candidate_files.get("helper.py").map(String::as_str),
        Some(helper_b),
        "merged candidate_files must preserve specialist B helper.py"
    );

    // Calling try_gepa_merge immediately again must return None because MergeTracker recorded the triplet!
    assert!(
        gov.try_gepa_merge().is_none(),
        "persistent MergeTracker must prevent repeating the same merge triplet"
    );
}

#[tokio::test]
async fn decompose_invalid_subprocess_mutually_exclusive_amdahl_python_dedup_and_pregate() {
    let tmp = TempDir::new("decompose-dedup-pregate");

    // 1. Failing Python script -> decompose_python_script_with_options marks valid == false.
    let bad_script = tmp.path().join("bad_eval.py");
    fs::write(&bad_script, "import sys\nsys.exit(2)\n").expect("write bad script");
    let bad_rep = decompose_python_script_with_options(&DecomposeOptions {
        python_bin: "python3",
        script_path: &bad_script,
        cwd: Some(tmp.path()),
        timeout: Duration::from_secs(10),
        repeats: 1,
        sandbox: None,
        isolated_flags: false,
        env: &[],
    })
    .expect("decompose bad script");
    assert!(
        !bad_rep.valid,
        "non-zero exit script must produce valid == false: {bad_rep:?}"
    );

    // 2. Valid Python script -> mutually_exclusive_phases() has disjoint non-negative deltas.
    let good_script = tmp.path().join("good_eval.py");
    fs::write(
        &good_script,
        "import math\n\ndef work():\n    return sum(math.sqrt(i) for i in range(500))\n\nif __name__ == '__main__':\n    work()\n",
    )
    .expect("write good script");
    let good_rep = decompose_python_script_with_options(&DecomposeOptions {
        python_bin: "python3",
        script_path: &good_script,
        cwd: Some(tmp.path()),
        timeout: Duration::from_secs(10),
        repeats: 1,
        sandbox: None,
        isolated_flags: false,
        env: &[],
    })
    .expect("decompose good script");
    assert!(good_rep.valid, "valid script must succeed: {good_rep:?}");
    let phases = good_rep.mutually_exclusive_phases();
    assert_eq!(phases.len(), 4);
    for key in [
        "null_entry_ms",
        "imports_delta_ms",
        "compile_delta_ms",
        "solve_net_ms",
    ] {
        assert!(
            phases.get(key).is_some_and(|v| *v >= 0.0),
            "missing/negative phase {key}"
        );
    }

    // 3. PythonBridgeEvaluator deduplicates syn: vs synth: keys.
    let eval_py = tmp.path().join("evaluator.py");
    fs::write(
        &eval_py,
        r#"def evaluate(program_path):
    return {
        "combined_score": 1.0,
        "syn_per_file": {"case_alpha": 0.9, "syn:case_beta": 0.8},
        "slowest_synth": [{"name": "case_alpha", "score": 0.9}, {"name": "synth:case_beta", "score": 0.8}],
    }
"#,
    )
    .expect("write evaluator.py");
    let bridge = PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(10));
    let bridge_prop = make_proposal(
        None,
        IslandId::new(0),
        None,
        "def solve(x):\n    return x\n",
    );
    let sb = SandboxHandle {
        id: "sb-dedup".into(),
        worktree_path: tmp.path().to_path_buf(),
        branch: Some("main".into()),
        base_oid: GitOid::new("0000000000000000000000000000000000000000"),
        created_at: Utc::now(),
    };
    let bridge_rep = bridge
        .evaluate(&bridge_prop, &sb, EvalTier::Full)
        .await
        .expect("python bridge eval");
    assert_eq!(bridge_rep.status, EvalStatus::Passed);
    let keys: Vec<&String> = bridge_rep.measurements.per_task_scores.keys().collect();
    assert!(
        keys.iter().all(|k| !k.starts_with("synth:")),
        "per_task_scores must canonicalize synth: into syn: without duplicates: {keys:?}"
    );
    assert!(
        bridge_rep
            .measurements
            .per_task_scores
            .contains_key("syn:case_alpha")
    );
    assert!(
        bridge_rep
            .measurements
            .per_task_scores
            .contains_key("syn:case_beta")
    );
    assert_eq!(bridge_rep.measurements.per_task_scores.len(), 2);

    // 4. PreGate enforces ScopePolicy::{max_changed_lines, max_diff_ratio},
    //    structural_change_ratio on ArchitecturalPivot, and anti-version-identifier rule.
    let gov_cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: tmp.path().to_path_buf(),
        state_dir: tmp.path().join("pregate_state"),
        scope: ScopePolicy {
            max_changed_lines: Some(6),
            max_diff_ratio: Some(0.9),
            ..ScopePolicy::default()
        },
        dream: DreamConfig {
            min_structural_change_ratio: 0.25,
            ..DreamConfig::default()
        },
        evaluator: EvaluatorConfig::default(),
        ..EvolutionConfig::default()
    };
    let mut gov = Governor::init_run(gov_cfg).await.expect("init pregate gov");
    let mut seed = make_proposal(
        None,
        IslandId::new(0),
        None,
        "def solve(x):\n    a = x + 1\n    b = a * 2\n    return b\n",
    );
    seed.variation_op = VariationOpKind::Seed;
    seed.search_mode = None;
    let seed_id = seed.id;
    let seed_rep = make_report(seed_id, EvalTier::Full, 1.0, &[1.0], BTreeMap::new());
    gov.evaluate_and_commit_with_tier(seed, Some(seed_rep), Some(EvalTier::Full))
        .await
        .expect("seed pregate");

    // 4a. Newly introduced versioned identifier `solve_v2` must be rejected by PreGate.
    let ver_prop = make_proposal(
        Some(seed_id),
        IslandId::new(0),
        None,
        "def solve_v2(x):\n    return x * 3\n",
    );
    let ver_res = gov
        .evaluate_and_commit_with_tier(
            ver_prop.clone(),
            Some(make_report(
                ver_prop.id,
                EvalTier::Full,
                2.0,
                &[2.0],
                BTreeMap::new(),
            )),
            Some(EvalTier::Full),
        )
        .await
        .expect("commit versioned prop");
    assert!(!ver_res.promoted);
    match &ver_res.pre_gate {
        PreGateVerdict::Reject { reasons } => assert!(
            reasons.iter().any(|e| e.contains("versioned symbol")),
            "expected anti-version-symbol PreGate error: {reasons:?}"
        ),
        other => panic!("expected PreGateVerdict::Reject for solve_v2, got {other:?}"),
    }

    // 4b. Tiny literal-only tweak under ArchitecturalPivot must be rejected by PreGate.
    let mut tiny_prop = make_proposal(
        Some(seed_id),
        IslandId::new(0),
        None,
        "def solve(x):\n    a = x + 2\n    b = a * 2\n    return b\n",
    );
    tiny_prop.require_structural_change = true;
    let tiny_res = gov
        .evaluate_and_commit_with_tier(
            tiny_prop.clone(),
            Some(make_report(
                tiny_prop.id,
                EvalTier::Full,
                2.0,
                &[2.0],
                BTreeMap::new(),
            )),
            Some(EvalTier::Full),
        )
        .await
        .expect("commit tiny pivot");
    assert!(!tiny_res.promoted);
    match &tiny_res.pre_gate {
        PreGateVerdict::Reject { reasons } => assert!(
            reasons
                .iter()
                .any(|e| e.contains("literal-only") || e.contains("structural")),
            "expected structural/literal-only PreGate rejection: {reasons:?}"
        ),
        other => panic!("expected PreGateVerdict::Reject for tiny pivot, got {other:?}"),
    }

    // 4b-ii. Non-literal cosmetic tweak below min_structural_change_ratio (0.25) must also be rejected.
    let mut low_ratio_prop = make_proposal(
        Some(seed_id),
        IslandId::new(0),
        None,
        "def solve(x):\n    a = x + 1\n    b = a * 2\n    c = b\n    return c\n",
    );
    low_ratio_prop.require_structural_change = true;
    let low_ratio_res = gov
        .evaluate_and_commit_with_tier(
            low_ratio_prop.clone(),
            Some(make_report(
                low_ratio_prop.id,
                EvalTier::Full,
                2.0,
                &[2.0],
                BTreeMap::new(),
            )),
            Some(EvalTier::Full),
        )
        .await
        .expect("commit low ratio pivot");
    assert!(!low_ratio_res.promoted);
    match &low_ratio_res.pre_gate {
        PreGateVerdict::Reject { reasons } => assert!(
            reasons
                .iter()
                .any(|e| e.contains("structural_change_ratio")),
            "expected structural_change_ratio PreGate rejection: {reasons:?}"
        ),
        other => panic!("expected PreGateVerdict::Reject for low-ratio pivot, got {other:?}"),
    }

    // 4c. Excessively large diff exceeding ScopePolicy::max_changed_lines must fail PreGate.
    let huge_code = (0..20)
        .map(|i| format!("    v_{i} = x + {i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let mut huge_prop = make_proposal(
        Some(seed_id),
        IslandId::new(0),
        None,
        &format!("def solve(x):\n{huge_code}\n    return v_19\n"),
    );
    huge_prop.search_mode = Some(SearchMode::LocalTune);
    let huge_res = gov
        .evaluate_and_commit_with_tier(
            huge_prop.clone(),
            Some(make_report(
                huge_prop.id,
                EvalTier::Full,
                5.0,
                &[5.0],
                BTreeMap::new(),
            )),
            Some(EvalTier::Full),
        )
        .await
        .expect("commit huge diff");
    assert!(!huge_res.promoted);
    match &huge_res.pre_gate {
        PreGateVerdict::Reject { reasons } => assert!(
            reasons.iter().any(|e| e.contains("max_changed_lines")),
            "expected ScopePolicy max_changed_lines error: {reasons:?}"
        ),
        other => panic!("expected PreGateVerdict::Reject for huge diff, got {other:?}"),
    }
}

#[tokio::test]
async fn archive_purity_rejects_polluting_candidates_open_run_fidelity_and_custom_db_path() {
    use brachis_core::selection::ParentStrategyKind;

    let tmp = TempDir::new("archive-purity-custom-db");
    let custom_db = tmp.path().join("custom_nested").join("my_custom.sqlite");
    let cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: tmp.path().to_path_buf(),
        state_dir: tmp.path().join("state"),
        database: DatabaseConfig {
            num_islands: 2,
            db_path: Some(custom_db.clone()),
            ..DatabaseConfig::default()
        },
        dream: DreamConfig {
            min_structural_change_ratio: 0.0,
            ..DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };

    let run_id;
    let seed_id;
    let rejected_id;
    let failed_id;
    {
        let mut gov = Governor::init_run(cfg.clone()).await.expect("init gov");
        run_id = gov.run_id().clone();
        assert!(
            custom_db.is_file(),
            "DatabaseConfig::db_path must be honored during init_run: {}",
            custom_db.display()
        );

        let mut seed = make_proposal(
            None,
            IslandId::new(0),
            None,
            "def solve(x):\n    return x\n",
        );
        seed.variation_op = VariationOpKind::Seed;
        seed.search_mode = None;
        seed_id = seed.id;
        let seed_rep = make_report(seed_id, EvalTier::Full, 10.0, &[10.0; 4], BTreeMap::new());
        gov.evaluate_and_commit_with_tier(seed, Some(seed_rep), Some(EvalTier::Full))
            .await
            .expect("seed");
        assert_eq!(gov.archive().all_programs().count(), 1);

        // 1. Catastrophic scalar regression on the exact same cell/feature footprint (not incubating,
        //    not Pareto, not new MAP-Elites cell) MUST be Rejected and MUST NOT pollute live archive!
        let mut reg = make_proposal(
            Some(seed_id),
            IslandId::new(0),
            None,
            "def solve(x):\n    return 0\n",
        );
        reg.search_mode = Some(SearchMode::LocalTune);
        rejected_id = reg.id;
        let reg_rep = make_report(rejected_id, EvalTier::Full, 1.0, &[1.0; 4], BTreeMap::new());
        let reg_outcome = gov
            .evaluate_and_commit_with_tier(reg, Some(reg_rep), Some(EvalTier::Full))
            .await
            .expect("commit reg");
        assert!(
            !reg_outcome.acceptance.stepping_stone_admitted
                && !reg_outcome.acceptance.champion_promoted,
            "regression must be rejected: {:?}",
            reg_outcome.acceptance
        );
        assert!(
            gov.archive().get(rejected_id).is_none(),
            "rejected regression MUST NOT pollute live archive"
        );
        assert_eq!(gov.archive().all_programs().count(), 1);

        // 2. Hard evaluation crash (EvalStatus::Failed) MUST NOT enter live archive either.
        let mut crashed = make_proposal(
            Some(seed_id),
            IslandId::new(0),
            None,
            "def solve(x):\n    raise RuntimeError('boom')\n",
        );
        crashed.search_mode = Some(SearchMode::LocalTune);
        failed_id = crashed.id;
        let mut crash_rep = make_report(failed_id, EvalTier::Full, 0.0, &[0.0], BTreeMap::new());
        crash_rep.status = EvalStatus::Failed;
        crash_rep.primary_score = None;
        crash_rep.error_message = Some("boom".to_owned());
        let crash_outcome = gov
            .evaluate_and_commit_with_tier(crashed, Some(crash_rep), Some(EvalTier::Full))
            .await
            .expect("commit crash");
        assert!(!crash_outcome.acceptance.valid_measurement);
        assert!(
            gov.archive().get(failed_id).is_none(),
            "failed crash MUST NOT enter live archive"
        );
        assert_eq!(gov.archive().all_programs().count(), 1);

        // Commit one real champion improvement so archive holds exactly {seed, imp}.
        let imp = make_proposal(
            Some(seed_id),
            IslandId::new(0),
            None,
            "def solve(x):\n    total = x * 5\n    return total + 1\n",
        );
        let imp_rep = make_report(imp.id, EvalTier::Full, 25.0, &[25.0; 4], BTreeMap::new());
        let imp_out = gov
            .evaluate_and_commit_with_tier(imp, Some(imp_rep), Some(EvalTier::Full))
            .await
            .expect("commit improvement");
        assert!(
            imp_out.acceptance.champion_promoted,
            "statistically superior improvement must promote champion: {:?}",
            imp_out.acceptance
        );
        assert!(
            imp_out
                .acceptance
                .promotion_reason
                .as_deref()
                .is_some_and(|r| r.contains("Welch")),
            "champion promotion must use Welch + Mann-Whitney on combined_score sample_stats: {:?}",
            imp_out.acceptance
        );
        assert_eq!(gov.archive().all_programs().count(), 2);
    }

    // 3. Reopen via EngineHandle::open_run_with_db, persist a StrategyPolicy switching parent
    //    strategy to `power_law`, and verify neither rejected_id nor failed_id entered map_elites_cells.
    {
        let handle = EngineHandle::open_run_with_db(&cfg.state_dir, &custom_db, run_id.clone())
            .await
            .expect("EngineHandle::open_run_with_db");
        let cells = handle
            .list_map_elite_cells(None)
            .await
            .expect("list map_elites_cells");
        assert!(
            cells
                .iter()
                .all(|c| c.candidate_id != rejected_id && c.candidate_id != failed_id),
            "rejected/failed candidates must never appear in map_elites_cells: {cells:?}"
        );
        let pol = StrategyPolicy {
            id: "power-law-policy".to_owned(),
            name: "power_law".to_owned(),
            version: 2,
            prompt_template: None,
            operator_weights: BTreeMap::from([(VariationOpKind::FullRewrite, 2.0)]),
            exploration_coeff: 1.4,
            rhai_script: None,
            parameters: BTreeMap::new(),
            score: Some(0.9),
        };
        handle
            .record_strategy(pol, None)
            .await
            .expect("record_strategy");
    }

    // Reopen from custom db_path: archive MUST contain ONLY the 2 accepted programs (seed + champion),
    // NOT rejected_id or failed_id, AND selector strategy MUST be restored to PowerLaw!
    let reopened = Governor::open_run_with_db(&cfg.state_dir, &custom_db, run_id)
        .await
        .expect("open_run_with_db");
    assert_eq!(
        reopened.archive().all_programs().count(),
        2,
        "reopened archive must restore exact accepted set without rejected/failed pollution"
    );
    assert!(reopened.archive().get(seed_id).is_some());
    assert!(reopened.archive().get(rejected_id).is_none());
    assert!(reopened.archive().get(failed_id).is_none());
    assert!(
        matches!(
            reopened.selector().strategy(),
            ParentStrategyKind::PowerLaw { .. }
        ),
        "reopened selector must restore promoted StrategyPolicy parent strategy, got {:?}",
        reopened.selector().strategy()
    );
}

#[tokio::test]
async fn cross_run_shared_trace_pool_pure_rhai_dream_promotion_and_negative_scores() {
    use brachis_core::dream::{DreamReplayConfig, TracePool, compare_policies_on_traces};

    let tmp = TempDir::new("shared-pool-pure-rhai");
    let shared_pool_dir = tmp.path().join("shared_trace_pool");

    let build_world = |run_id: &str,
                       task_name: &str,
                       baseline: f64,
                       best: f64,
                       curves: &[(usize, &str, &[f64])]| {
        let mut nodes = Vec::new();
        let mut seq = 0usize;
        for &(branch, dir, scores) in curves {
            for (attempt, &score) in scores.iter().enumerate() {
                nodes.push(TraceNode {
                    id: format!("b{branch}_a{attempt}"),
                    branch,
                    seq,
                    attempt,
                    parent_id: (attempt > 0).then(|| format!("b{branch}_a{}", attempt - 1)),
                    score,
                    valid: true,
                    evaluated: true,
                    outcome_class: OutcomeClass::Success,
                    direction_id: Some(dir.to_owned()),
                    mechanism: dir.to_owned(),
                    tags: Vec::new(),
                    cost_usd: 0.01,
                });
                seq += 1;
            }
        }
        TraceWorld {
            schema_version: TRACE_WORLD_SCHEMA_VERSION,
            run_id: run_id.to_owned(),
            cycle: 1,
            task_name: task_name.to_owned(),
            baseline_score: baseline,
            best_score: best,
            nodes,
            created_at: Utc::now(),
        }
    };

    // 1. Negative-score TraceWorld (e.g. negative latency / negative loss):
    //    Best branch reaches -1.0 (less negative is better), dead branches stay around -40..-50.
    let neg_trace = build_world(
        "neg-run",
        "minimize_loss",
        -10.0,
        -1.0,
        &[
            (0, "d0", &[-2.0, -1.5, -1.0]),
            (1, "d1", &[-40.0, -45.0, -48.0]),
            (2, "d2", &[-42.0, -48.0, -49.0]),
            (3, "d3", &[-44.0, -50.0, -50.0]),
        ],
    );
    let inc_neg = StrategyPolicy {
        id: "inc-neg".into(),
        name: "sigmoid_mad_weighted".into(),
        version: 1,
        prompt_template: None,
        operator_weights: BTreeMap::new(),
        exploration_coeff: 1.0,
        rhai_script: None,
        parameters: BTreeMap::from([("prune_ratio".into(), 0.0)]),
        score: None,
    };
    let rhai_pruner = StrategyPolicy {
        id: "rhai-neg-pruner".into(),
        name: "sigmoid_mad_weighted".into(),
        version: 2,
        prompt_template: None,
        operator_weights: BTreeMap::new(),
        exploration_coeff: 1.0,
        // Pure Rhai script (empty `parameters`!) returning dynamic per-wave `prune_ratio`!
        rhai_script: Some(
            "if wave >= 1 { #{ prune_ratio: 0.75, exploration_coeff: 1.2 } } else { #{ prune_ratio: 0.0 } }"
                .into(),
        ),
        parameters: BTreeMap::new(),
        score: None,
    };
    let neg_cmp = compare_policies_on_traces(
        &rhai_pruner,
        &inc_neg,
        &[neg_trace],
        DreamReplayConfig::default(),
    )
    .expect("negative-score pure Rhai replay must succeed");
    assert!(
        neg_cmp.should_promote && neg_cmp.reward_delta > 0.0,
        "pure Rhai per-wave pruner must strictly beat non-pruning incumbent on negative-score trace: {neg_cmp:?}"
    );

    // 2. Cross-run shared TracePool warm-start: Run 1 archives a positive multi-branch trace into
    //    `shared_pool_dir`; Run 2 (with empty local trace dir) promotes a PURE Rhai policy!
    let run1_trace = build_world(
        "run-alpha",
        "cross_run_task",
        1.0,
        50.0,
        &[
            (0, "fast", &[10.0, 25.0, 50.0]),
            (1, "slow1", &[1.0, 1.1, 1.1]),
            (2, "slow2", &[1.0, 1.0, 1.0]),
            (3, "slow3", &[0.9, 0.9, 0.9]),
        ],
    );
    let pool1 = TracePool::new(
        tmp.path().join("run1_traces"),
        Some(shared_pool_dir.clone()),
    );
    pool1
        .archive_trace(&run1_trace, true)
        .expect("archive run1 trace to shared pool");

    // Run 2 starts completely fresh with its own state_dir and shares ONLY `shared_pool_dir`.
    let cfg2 = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: tmp.path().to_path_buf(),
        state_dir: tmp.path().join("run2_state"),
        dream: DreamConfig {
            use_shared_trace_pool: true,
            shared_trace_pool_dir: Some(shared_pool_dir),
            ..DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };
    let handle2 = EngineHandle::init_run(cfg2).await.expect("init run2");

    // 2a. Broken/unsafe Rhai script MUST be rejected with Err even if force=true!
    let bad_rhai = StrategyPolicy {
        id: "bad-rhai".into(),
        name: "sigmoid_mad_weighted".into(),
        version: 2,
        prompt_template: None,
        operator_weights: BTreeMap::new(),
        exploration_coeff: 1.0,
        rhai_script: Some("this is not valid rhai {{{".into()),
        parameters: BTreeMap::new(),
        score: None,
    };
    assert!(
        handle2
            .promote_policy_via_dream(bad_rhai, true, true)
            .await
            .is_err(),
        "syntax-invalid Rhai script must fail validation even with force=true"
    );

    // 2b. Pure Rhai policy (empty `parameters`!) warm-starts from shared pool and wins promotion!
    let pure_rhai = StrategyPolicy {
        id: "pure-rhai-winner".into(),
        name: "sigmoid_mad_weighted".into(),
        version: 2,
        prompt_template: None,
        operator_weights: BTreeMap::new(),
        exploration_coeff: 1.0,
        rhai_script: Some(
            "if wave >= 1 { #{ prune_ratio: 0.75, exploration_coeff: 1.1 } } else { #{ prune_ratio: 0.0 } }"
                .into(),
        ),
        parameters: BTreeMap::new(),
        score: None,
    };
    let (promoted2, cmp2) = handle2
        .promote_policy_via_dream(pure_rhai, true, false)
        .await
        .expect("cross-run pure Rhai promotion");
    assert_eq!(cmp2.candidate.n_traces_scored, 1);
    assert!(
        promoted2 && cmp2.reward_delta > 0.0,
        "Run 2 must warm-start from Run 1 shared pool and promote pure Rhai script: {cmp2:?}"
    );
}

#[tokio::test]
async fn concurrent_multi_worker_branch_grid_git_worktrees_and_ticket_pregate_binding() {
    let tmp = TempDir::new("concurrent-worktrees");
    init_git_repo(tmp.path());

    let cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: tmp.path().to_path_buf(),
        state_dir: tmp.path().join("state"),
        database: DatabaseConfig {
            num_islands: 4,
            ..DatabaseConfig::default()
        },
        evaluator: EvaluatorConfig {
            parallel_evaluations: 4,
            ..EvaluatorConfig::default()
        },
        dream: DreamConfig {
            branch_width: 4,
            refine_steps: 3,
            min_structural_change_ratio: 0.25,
            ..DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };
    let engine = EngineHandle::init_run(cfg).await.expect("init concurrent");

    let mut seed = make_proposal(
        None,
        IslandId::new(0),
        None,
        "def solve(x):\n    return x + 1\n",
    );
    seed.variation_op = VariationOpKind::Seed;
    seed.search_mode = None;
    let seed_id = seed.id;
    let seed_rep = make_report(seed_id, EvalTier::Full, 10.0, &[10.0; 4], BTreeMap::new());
    engine
        .evaluate_and_commit_with_tier(seed, Some(seed_rep), Some(EvalTier::Full))
        .await
        .expect("seed");
    // Record phase breakdown + set pivot_cadence=1 so the very next ticket deterministically
    // schedules ArchitecturalPivot!
    engine
        .record_phase_breakdown(BTreeMap::from([("solve_net_ms".into(), 10.0)]), Some(1.0))
        .await
        .expect("record breakdown");
    engine.set_pivot_cadence(1).await;

    // Verify `ticket_id` binds ArchitecturalPivot BEFORE PreGate (rejecting literal-only tweaks even
    // when Proposal.search_mode was left None by caller), AND verify `release_ticket` cleans up!
    let pivot_ticket = engine
        .next_task_for_island(Some(IslandId::new(0)))
        .await
        .expect("pivot ticket");
    assert_eq!(
        pivot_ticket.search_mode_directive.mode,
        SearchMode::ArchitecturalPivot,
        "expected ArchitecturalPivot ticket with pivot_cadence=1"
    );
    let mut unbound_literal = make_proposal(
        Some(seed_id),
        IslandId::new(0),
        None,
        "def solve(x):\n    return x + 2\n",
    );
    unbound_literal.search_mode = None;
    unbound_literal.ticket_id = Some(pivot_ticket.ticket_id.clone());
    let piv_res = engine
        .evaluate_and_commit_with_tier(
            unbound_literal.clone(),
            Some(make_report(
                unbound_literal.id,
                EvalTier::Full,
                12.0,
                &[12.0; 4],
                BTreeMap::new(),
            )),
            Some(EvalTier::Full),
        )
        .await
        .expect("eval literal under ticket");
    assert!(
        matches!(piv_res.pre_gate, PreGateVerdict::Reject { .. }),
        "ticket-bound ArchitecturalPivot must enforce PreGate BEFORE evaluation: {:?}",
        piv_res.pre_gate
    );

    // Issue and explicitly release an unconsumed ticket (simulating LLM mutation failure).
    let leaked_ticket = engine
        .next_task_for_island(Some(IslandId::new(1)))
        .await
        .expect("issue ticket to release");
    assert!(
        engine.release_ticket(&leaked_ticket.ticket_id, false).await,
        "release_ticket must return true for an active ticket"
    );
    assert!(
        !engine.release_ticket(&leaked_ticket.ticket_id, false).await,
        "releasing the same ticket twice must return false"
    );

    // Restore standard pivot cadence for parallel worker checkout & evaluation stress test.
    engine.set_pivot_cadence(6).await;

    // Spawn 4 concurrent workers checking out separate physical branches and committing candidates.
    let mut tasks = Vec::new();
    for worker in 0..4usize {
        let eng = engine.clone();
        tasks.push(tokio::spawn(async move {
            let checkout = eng
                .checkout_branch(BranchCheckoutRequest {
                    branch_index: worker,
                    island_id: Some(IslandId::new(worker)),
                    origin: BranchOrigin::New,
                    direction_id: Some(format!("worker_dir_{worker}")),
                    baseline_mode: Some(BaselineMode::CleanWithChampionHistory),
                    parent_candidate_id: Some(seed_id),
                    reset_to_base: true,
                })
                .await
                .unwrap_or_else(|e| panic!("worker {worker} checkout failed: {e}"));
            assert!(checkout.worktree_path.is_dir());

            let ticket = eng
                .next_task_for_island(Some(IslandId::new(worker)))
                .await
                .unwrap_or_else(|e| panic!("worker {worker} next_task failed: {e}"));

            let code = format!(
                "def solve(x):\n    acc = [x + i * {w} for i in range({n})]\n    return sum(acc)\n",
                w = worker + 2,
                n = worker + 4
            );
            let mut prop = make_proposal(None, IslandId::new(0), None, &code);
            prop.search_mode = None;
            prop.ticket_id = Some(ticket.ticket_id.clone());
            prop.branch_index = Some(worker);
            let cid = prop.id;
            let score = 27.0 + worker as f64;
            let rep = make_report(cid, EvalTier::Full, score, &[score; 4], BTreeMap::new());
            let out = eng
                .evaluate_and_commit_with_tier(prop, Some(rep), Some(EvalTier::Full))
                .await
                .unwrap_or_else(|e| panic!("worker {worker} commit failed: {e}"));
            assert!(
                out.acceptance.valid_measurement,
                "worker {worker} must record valid measurement"
            );
            let admitted =
                out.acceptance.stepping_stone_admitted || out.acceptance.champion_promoted;
            let diag = format!(
                "worker={worker} score={score} pre_gate={:?} decision={:?} acceptance={:?}",
                out.pre_gate, out.decision, out.acceptance
            );
            (worker, checkout.worktree_path, admitted, diag)
        }));
    }

    let mut worktrees = std::collections::BTreeSet::new();
    for handle in tasks {
        let (_worker, wt, accepted, diag) = handle.await.expect("worker join");
        assert!(
            accepted,
            "concurrent worker candidate must be accepted: {diag}"
        );
        worktrees.insert(wt);
    }
    assert_eq!(
        worktrees.len(),
        4,
        "all 4 concurrent workers must operate on distinct physical branch worktrees"
    );
    let snap = engine.status().await.expect("status");
    assert!(
        snap.best_score.unwrap_or(0.0) >= 30.0,
        "highest concurrent worker score (30.0) must promote cleanly: {snap:?}"
    );
}

#[test]
fn paradigm_scheduler_merge_specialists_never_starves_architectural_pivot() {
    use brachis_core::selection::{ParadigmScheduler, SpecialistPair};

    let mut sched = ParadigmScheduler::new();
    sched.set_pivot_cadence(6);
    sched.set_stagnation_window(3);
    sched.set_evals_since_pivot(10);
    let phases = BTreeMap::from([("solve_net_ms".to_owned(), 10.0)]);
    sched.mark_diagnosed(Some(10.0));

    let make_pair = || SpecialistPair {
        primary_id: CandidateId::new(),
        secondary_id: CandidateId::new(),
        primary_wins: vec!["t1".into()],
        secondary_wins: vec!["t2".into()],
    };

    // First 2 consecutive turns may pick MergeSpecialists, but the 3rd turn MUST yield to
    // ArchitecturalPivot instead of starving it across many Pareto pairs!
    assert_eq!(
        sched
            .select_mode(Some(10.0), true, &phases, Some(make_pair()), None)
            .mode,
        SearchMode::MergeSpecialists
    );
    sched.observe_eval(
        Some(SearchMode::MergeSpecialists),
        Some(10.0),
        Some(10.0),
        false,
        true,
    );

    assert_eq!(
        sched
            .select_mode(Some(10.0), true, &phases, Some(make_pair()), None)
            .mode,
        SearchMode::MergeSpecialists
    );
    sched.observe_eval(
        Some(SearchMode::MergeSpecialists),
        Some(10.0),
        Some(10.0),
        false,
        true,
    );

    assert_eq!(
        sched
            .select_mode(Some(10.0), true, &phases, Some(make_pair()), None)
            .mode,
        SearchMode::ArchitecturalPivot,
        "MergeSpecialists must yield to ArchitecturalPivot after consecutive cap"
    );
    // Once ArchitecturalPivot executes, counter resets cleanly.
    sched.observe_eval(
        Some(SearchMode::ArchitecturalPivot),
        Some(10.0),
        Some(10.0),
        false,
        true,
    );
    assert_eq!(sched.consecutive_merge_specialists(), 0);
}
