//! Regression tests for Dream-RSI, persistence/recovery, merges, tuners, and multi-file diffs.

mod common;

use std::collections::BTreeMap;
use std::fs;

use brachis_core::archive::pareto::{FrontierType, ParetoArchive};
use brachis_core::code::{MergeTracker, SourceMergeMember, merge_source_sections};
use brachis_core::config::{EvolutionConfig, Preset};
use brachis_core::dream::{
    BranchOrigin, DirectionAttempt, DirectionCatalog, DreamPolicy, DreamReplayConfig, GridPlan,
    OutcomeClass, ReplayRunResult, SearchEnv, TraceEnv, TraceWorld, evaluate_policy_beta_sweep,
};
use brachis_core::governor::{BranchCheckoutRequest, EngineHandle, Governor};
use brachis_core::model::*;
use brachis_core::storage::sqlite::{CandidateAcceptanceFilter, CandidateQuery, SqliteStore};
use brachis_core::traits::ArchiveIndex;
use brachis_core::tuner::{ConstantTuner, TunerAlgorithm, TunerConfig};
use chrono::Utc;
use common::{make_program, make_proposal, make_report, temp_dir};
use serde_json::json;

#[test]
fn n5_candidate_acceptance_filter_excludes_failed_and_rejected() {
    let dir = temp_dir("n5-sqlite");
    let store = SqliteStore::open(dir.join("brachis.db")).expect("open sqlite");
    let run_id = RunId::from_slug("filter-run");
    let now = Utc::now();
    store
        .upsert_run(&brachis_core::storage::sqlite::RunRecord {
            id: run_id.clone(),
            name: Some("filter-run".into()),
            preset: "hybrid".into(),
            status: "running".into(),
            config: EvolutionConfig::default(),
            workspace_dir: dir.display().to_string(),
            baseline_score: Some(1.0),
            best_score: Some(2.0),
            best_candidate_id: None,
            iteration: 3,
            max_iterations: 10,
            total_evaluations: 3,
            accepted_count: 2,
            rejected_count: 1,
            stagnation_steps: 0,
            total_cost_usd: 0.0,
            git_accepted_oid: None,
            created_at: now,
            updated_at: now,
        })
        .expect("upsert run");

    let champ = make_program(
        &run_id,
        "def f(): return 2\n",
        EvalStatus::Passed,
        AcceptanceState::Champion,
        Some(2.0),
    );
    let stone = make_program(
        &run_id,
        "def f(): return 1\n",
        EvalStatus::Passed,
        AcceptanceState::SteppingStone,
        Some(1.0),
    );
    let failed = make_program(
        &run_id,
        "def f(): return 99\n",
        EvalStatus::Failed,
        AcceptanceState::Rejected,
        Some(99.0),
    );
    for p in [&champ, &stone, &failed] {
        store.upsert_candidate(p, None).expect("upsert candidate");
    }

    let accepted = store
        .search_candidates(&run_id, &CandidateQuery::default(), None)
        .expect("accepted only");
    assert_eq!(accepted.len(), 2);
    assert!(accepted.iter().all(|p| p.id != failed.id));

    let non_acc = store
        .search_candidates(
            &run_id,
            &CandidateQuery {
                acceptance: CandidateAcceptanceFilter::NonAcceptedOnly,
                ..Default::default()
            },
            None,
        )
        .expect("non accepted");
    assert_eq!(non_acc.len(), 1);
    assert_eq!(non_acc[0].id, failed.id);

    let all = store
        .search_candidates(
            &run_id,
            &CandidateQuery {
                acceptance: CandidateAcceptanceFilter::All,
                ..Default::default()
            },
            None,
        )
        .expect("all");
    assert_eq!(all.len(), 3);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn c3_open_run_preserves_dynamically_spawned_islands_and_bandit() {
    let dir = temp_dir("c3-spawn");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("c3-test".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    cfg.database.num_islands = 2;

    let mut gov = Governor::init_run(cfg).await.expect("init adaevolve");
    let run_id = gov.run_id().clone();
    let seed = make_proposal("def solve(): return 1\n", VariationOpKind::Seed, None);
    let srep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(1.0));
    let sc = gov
        .evaluate_and_commit(seed, Some(srep))
        .await
        .expect("seed");

    // Force a dynamic island spawn (2 -> 3 islands) via AdaEvolve stagnation tuning.
    gov.adaevolve_mut().set_spawn_cooldown(0);
    gov.adaevolve_mut().set_spawn_window(2);
    gov.adaevolve_mut().set_tau_spawn(10.0);
    for i in 0..4 {
        let mut p = make_proposal(
            &format!("def solve(): return {}\n", i + 2),
            VariationOpKind::Diff,
            Some(sc.candidate_id),
        );
        p.island_id = IslandId::new(i % 2);
        let rep = make_report(p.id, EvalStatus::Passed, EvalTier::Full, Some(1.0));
        let _ = gov
            .evaluate_and_commit(p, Some(rep))
            .await
            .expect("stag eval");
    }
    assert!(
        gov.archive().num_islands() >= 3,
        "expected dynamic island spawn >= 3, got {}",
        gov.archive().num_islands()
    );
    let spawned_island = IslandId::new(gov.archive().num_islands() - 1);
    let mut p_new = make_proposal(
        "def solve(): return 42\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    p_new.island_id = spawned_island;
    let rep_new = make_report(p_new.id, EvalStatus::Passed, EvalTier::Full, Some(42.0));
    let c_new = gov
        .evaluate_and_commit(p_new, Some(rep_new))
        .await
        .expect("commit on spawned island");
    let expected_islands = gov.archive().num_islands();
    drop(gov);

    // Reopen must reconstruct all spawned islands & bandit state losslessly without dropping candidates.
    let reopened = Governor::open_run(&dir, run_id)
        .await
        .expect("reopen after spawn");
    assert_eq!(reopened.archive().num_islands(), expected_islands);
    assert_eq!(reopened.adaevolve().island_count(), expected_islands);
    assert!(
        reopened.archive().get(c_new.candidate_id).is_some(),
        "spawned-island candidate must survive reopen"
    );
    assert_eq!(reopened.progress().best_score, Some(42.0));

    let _ = fs::remove_dir_all(&dir);
}

struct OutOfSupportPolicy;
impl DreamPolicy for OutOfSupportPolicy {
    fn id(&self) -> &str {
        "oversized-grid-policy"
    }
    fn plan_grid(&self, _trace: &TraceWorld) -> Option<GridPlan> {
        Some(GridPlan {
            branch_count: 99,
            refine_count: 99,
            reason: "oversized".into(),
            confidence: Some(1.0),
        })
    }
    fn solve(&self, env: &mut TraceEnv, _beta: f64) -> brachis_core::Result<ReplayRunResult> {
        Ok(ReplayRunResult {
            best: env.best_so_far(),
            total_budget: 0,
            reached_target: false,
            decision_rounds: 0,
            effective_sequential_rounds: 0,
            batch_sizes: Vec::new(),
        })
    }
}

struct ZeroProbePolicy;
impl DreamPolicy for ZeroProbePolicy {
    fn id(&self) -> &str {
        "zero-probe-policy"
    }
    fn solve(&self, _env: &mut TraceEnv, _beta: f64) -> brachis_core::Result<ReplayRunResult> {
        Ok(ReplayRunResult {
            best: None,
            total_budget: 0,
            reached_target: false,
            decision_rounds: 0,
            effective_sequential_rounds: 0,
            batch_sizes: Vec::new(),
        })
    }
}

#[test]
fn n6_h2_dream_direction_catalog_trace_world_and_replay_invariants() {
    // 1. DirectionCatalog must NEVER credit failed attempts or clear repair_queue.
    let mut cat = DirectionCatalog::new("test-task");
    cat.set_baseline_score(10.0);
    cat.register_direction("simd", "SIMD vectorization", "use AVX", "solve_net_ms");
    cat.record_attempt(&DirectionAttempt {
        attempt_id: "a1".into(),
        direction_id: "simd".into(),
        mechanism: "use AVX".into(),
        branch: 0,
        step: 0,
        outcome_class: OutcomeClass::ImplementationFailure,
        score: Some(0.0),
        improved_over_parent: false,
        improved_over_best: false,
        evidence: "syntax error".into(),
    });
    let rec = cat.directions().get("simd").expect("simd direction");
    assert_eq!(
        rec.valid_attempts, 0,
        "failed attempt must not increment valid_attempts"
    );
    assert_eq!(
        rec.improvements, 0,
        "failed attempt must not claim improvement"
    );
    assert!(
        !rec.repair_queue.is_empty(),
        "recoverable failure must keep repair_queue populated"
    );

    // 2. TraceWorld::from_programs includes failed attempts AND keeps parent_id strictly intra-branch.
    let run_id = RunId::from_slug("trace-branch");
    let mut p0 = make_program(
        &run_id,
        "a",
        EvalStatus::Passed,
        AcceptanceState::Champion,
        Some(1.0),
    );
    p0.branch_index = Some(0);
    let mut p1 = make_program(
        &run_id,
        "b",
        EvalStatus::Failed,
        AcceptanceState::Rejected,
        None,
    );
    p1.branch_index = Some(1);
    p1.parent_id = Some(p0.id); // cross-branch parent!
    let tw = TraceWorld::from_programs("tw-1", 0, "task", 0.0, &[p0, p1]);
    assert_eq!(
        tw.nodes.len(),
        2,
        "failed attempts must be preserved in TraceWorld"
    );
    let b1_node = tw
        .nodes
        .iter()
        .find(|n| n.branch == 1)
        .expect("branch 1 node");
    assert_eq!(
        b1_node.parent_id, None,
        "cross-branch ancestor must not leak into branch 1 parent_id"
    );

    // 3. H2: zero valid probes on negative-score trace must score 0.0 attainment (never 1.0!).
    let neg_prog = make_program(
        &run_id,
        "neg",
        EvalStatus::Passed,
        AcceptanceState::Champion,
        Some(-1.0),
    );
    let neg_tw = TraceWorld::from_programs("tw-neg", 0, "neg-task", -10.0, &[neg_prog]);
    let zero_rep =
        evaluate_policy_beta_sweep(&ZeroProbePolicy, &[neg_tw], DreamReplayConfig::default())
            .expect("evaluate zero probe on negative trace");
    assert_eq!(
        zero_rep.mean_auc, 0.0,
        "zero probes on negative trace must yield 0.0 attainment"
    );

    // 4. H2: out-of-support policy is penalized with 0.0 attainment (never skipped to game averages).
    let eval = evaluate_policy_beta_sweep(&OutOfSupportPolicy, &[tw], DreamReplayConfig::default())
        .expect("evaluate out-of-support");
    assert_eq!(eval.n_traces_scored, 1);
    assert_eq!(eval.mean_auc, 0.0);
    assert!(eval.reward <= 0.0);
}

#[tokio::test]
async fn h1_h6_m2_m11_m13_m16_governor_regressions() {
    let dir = temp_dir("gov-rem");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("gov-rem".to_owned()),
        max_total_tokens: Some(500),
        ..EvolutionConfig::default()
    };
    cfg.prompt.num_inspirations = Some(1);
    let mut gov = Governor::init_run(cfg).await.expect("init");
    let run_id = gov.run_id().clone();

    let seed = make_proposal(
        "def solve(x):\n    return x + 1\n",
        VariationOpKind::Seed,
        None,
    );
    let srep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(1.0));
    let sc = gov
        .evaluate_and_commit(seed, Some(srep))
        .await
        .expect("seed");

    // H1: checkout_branch(reset_to_base=false) preserves worktree edits and rejects versioned direction_id.
    let br0 = gov
        .checkout_branch(BranchCheckoutRequest {
            branch_index: 0,
            island_id: Some(IslandId::new(0)),
            origin: BranchOrigin::New,
            direction_id: Some("cache-blocking".into()),
            baseline_mode: None,
            parent_candidate_id: Some(sc.candidate_id),
            reset_to_base: true,
        })
        .expect("open branch 0");
    let sentinel = br0.worktree_path.join("sentinel.txt");
    fs::write(&sentinel, "keep-me").expect("write sentinel");
    let br0_again = gov
        .checkout_branch(BranchCheckoutRequest {
            branch_index: 0,
            island_id: Some(IslandId::new(0)),
            origin: BranchOrigin::New,
            direction_id: Some("cache-blocking".into()),
            baseline_mode: None,
            parent_candidate_id: Some(sc.candidate_id),
            reset_to_base: false,
        })
        .expect("re-select branch 0 without reset");
    assert_eq!(
        fs::read_to_string(&sentinel).expect("read sentinel"),
        "keep-me"
    );
    assert_eq!(br0_again.branch_index, 0);

    let bad_dir = format!("opt_{}2", "v");
    assert!(
        gov.checkout_branch(BranchCheckoutRequest {
            branch_index: 1,
            island_id: Some(IslandId::new(0)),
            origin: BranchOrigin::New,
            direction_id: Some(bad_dir),
            baseline_mode: None,
            parent_candidate_id: None,
            reset_to_base: true,
        })
        .is_err(),
        "versioned direction_id must be rejected"
    );

    // H6: PreGate-rejected ArchitecturalPivot must NOT reset evals_since_pivot to 0.
    let before_pivot_evals = gov.paradigm_scheduler().evals_since_pivot();
    let mut literal_only = make_proposal(
        "def solve(x):\n    return x + 2\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    literal_only.search_mode = Some(SearchMode::ArchitecturalPivot);
    literal_only.require_structural_change = true;
    let pivot_res = gov
        .evaluate_and_commit(literal_only, None)
        .await
        .expect("pivot reject");
    assert!(matches!(pivot_res.pre_gate, PreGateVerdict::Reject { .. }));
    assert_eq!(
        gov.paradigm_scheduler().evals_since_pivot(),
        before_pivot_evals,
        "PreGate-rejected pivot must preserve evals_since_pivot"
    );

    // M2: max_total_tokens triggers HardStopState halt.
    let mut tok_prop = make_proposal(
        "def solve(x):\n    return x * 3\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    tok_prop.tokens_used = Some(600);
    let trep = make_report(tok_prop.id, EvalStatus::Passed, EvalTier::Full, Some(3.0));
    let _ = gov
        .evaluate_and_commit(tok_prop, Some(trep))
        .await
        .expect("tok commit");
    assert!(
        gov.hard_stops().halted,
        "max_total_tokens must halt HardStopState"
    );
    assert!(
        gov.hard_stops()
            .halt_reason
            .as_deref()
            .is_some_and(|r| r.contains("max_total_tokens"))
    );
    let evals_seen_before = gov.selector().evals_seen();
    drop(gov);

    // M13 + M16 + M11: EngineHandle::set_max_code_length persists and promote_policy_via_dream assigns monotonic versions.
    let handle = EngineHandle::open_run(&dir, run_id.clone())
        .await
        .expect("open handle");
    handle.set_max_code_length(123_456).await;
    let pol = StrategyPolicy {
        id: "pol-a".into(),
        name: "pol-a".into(),
        version: 0,
        prompt_template: None,
        operator_weights: BTreeMap::new(),
        exploration_coeff: 1.1,
        rhai_script: None,
        parameters: BTreeMap::new(),
        score: None,
    };
    let (p1, _) = handle
        .promote_policy_via_dream(pol.clone(), false, true)
        .await
        .expect("force promote 1");
    assert!(p1);
    let (p2, _) = handle
        .promote_policy_via_dream(
            StrategyPolicy {
                id: "pol-b".into(),
                name: "pol-b".into(),
                ..pol
            },
            false,
            true,
        )
        .await
        .expect("force promote 2");
    assert!(p2);
    let strats = handle.list_strategies().await.expect("list strategies");
    let versions: Vec<u64> = strats.iter().map(|s| s.policy.version).collect();
    assert!(
        versions.len() >= 2 && versions.windows(2).all(|w| w[1] > w[0]),
        "strategy versions must be strictly monotonic: {versions:?}"
    );
    drop(handle);

    let reopened = Governor::open_run(&dir, run_id).await.expect("reopen");
    assert_eq!(reopened.config().prompt.max_code_length, 123_456);
    assert_eq!(reopened.selector().evals_seen(), evals_seen_before);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn h3_merge_source_sections_handles_rust_visibility_decorators_and_line1() {
    let mut tracker = MergeTracker::default();
    let anc_py =
        "@cached\nasync def solve(x):\n    return x + 1\n\ndef helper(y):\n    return y * 2\n";
    let a_py =
        "@cached\nasync def solve(x):\n    return x + 10\n\ndef helper(y):\n    return y * 2\n";
    let b_py =
        "@cached\nasync def solve(x):\n    return x + 1\n\ndef helper(y):\n    return y * 8\n";
    let merged_py = merge_source_sections(
        SourceMergeMember {
            id: CandidateId::new(),
            code: anc_py,
            score: 1.0,
        },
        SourceMergeMember {
            id: CandidateId::new(),
            code: a_py,
            score: 2.0,
        },
        SourceMergeMember {
            id: CandidateId::new(),
            code: b_py,
            score: 3.0,
        },
        &mut tracker,
        7,
    )
    .expect("merge line-1 decorated async def + helper");
    assert!(
        merged_py.contains("return x + 10"),
        "must keep A's solve: {merged_py}"
    );
    assert!(
        merged_py.contains("return y * 8"),
        "must keep B's helper: {merged_py}"
    );

    let anc_rs = "/// Docs\n#[inline]\npub fn alpha() -> i32 {\n    1\n}\n\npub(crate) fn beta() -> i32 {\n    2\n}\n";
    let a_rs = "/// Docs\n#[inline]\npub fn alpha() -> i32 {\n    11\n}\n\npub(crate) fn beta() -> i32 {\n    2\n}\n";
    let b_rs = "/// Docs\n#[inline]\npub fn alpha() -> i32 {\n    1\n}\n\npub(crate) fn beta() -> i32 {\n    22\n}\n";
    let merged_rs = merge_source_sections(
        SourceMergeMember {
            id: CandidateId::new(),
            code: anc_rs,
            score: 1.0,
        },
        SourceMergeMember {
            id: CandidateId::new(),
            code: a_rs,
            score: 2.0,
        },
        SourceMergeMember {
            id: CandidateId::new(),
            code: b_rs,
            score: 3.0,
        },
        &mut tracker,
        9,
    )
    .expect("merge Rust pub fn and pub(crate) fn");
    assert!(
        merged_rs.contains("11"),
        "must keep A's pub fn alpha: {merged_rs}"
    );
    assert!(
        merged_rs.contains("22"),
        "must keep B's pub(crate) fn beta: {merged_rs}"
    );
    assert!(
        merged_rs.contains("#[inline]"),
        "must preserve attributes: {merged_rs}"
    );
}

#[test]
fn m8_cmaes_and_nsga2_consecutive_warm_start_suggestions_do_not_repeat() {
    let space = TpeSpace {
        params: vec![
            TpeParamSpec::Float {
                name: "x".into(),
                low: 0.0,
                high: 10.0,
                log_scale: false,
            },
            TpeParamSpec::Float {
                name: "y".into(),
                low: 0.0,
                high: 10.0,
                log_scale: false,
            },
        ],
    };
    let history = vec![
        TpeTrial {
            trial_id: 1,
            params: BTreeMap::from([("x".into(), json!(2.0)), ("y".into(), json!(3.0))]),
            score: Some(1.0),
            state: EvalStatus::Passed,
        },
        TpeTrial {
            trial_id: 2,
            params: BTreeMap::from([("x".into(), json!(4.0)), ("y".into(), json!(5.0))]),
            score: Some(2.0),
            state: EvalStatus::Passed,
        },
    ];

    for algo in [TunerAlgorithm::CmaEs, TunerAlgorithm::Nsga2] {
        let mut tuner = ConstantTuner::new(
            space.clone(),
            TunerConfig {
                algorithm: algo,
                seed: 42,
                ..TunerConfig::default()
            },
        )
        .expect("init tuner");
        tuner.warm_start(&history);
        let t1 = tuner.ask().expect("suggest 1");
        let t2 = tuner.ask().expect("suggest 2");
        assert_ne!(
            t1.params, t2.params,
            "{algo:?} must not repeat identical suggestion across consecutive ask() calls"
        );
    }
}

#[tokio::test]
async fn h1_validate_mechanism_proposal_and_live_trace_reopen_hydration() {
    let dir = temp_dir("h1-live-reopen");
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("live-reopen".to_owned()),
        ..EvolutionConfig::default()
    };
    let mut gov = Governor::init_run(cfg).await.expect("init");
    let run_id = gov.run_id().clone();

    // Whitespace-only direction_id must be rejected by DirectionCatalog::validate_mechanism_proposal.
    assert!(
        gov.checkout_branch(BranchCheckoutRequest {
            branch_index: 0,
            island_id: Some(IslandId::new(0)),
            origin: BranchOrigin::New,
            direction_id: Some("   ".into()),
            baseline_mode: None,
            parent_candidate_id: None,
            reset_to_base: true,
        })
        .is_err(),
        "whitespace direction_id must be rejected via validate_mechanism_proposal"
    );
    // Combination origin on an empty catalog (< 2 combinable directions) must be rejected.
    assert!(
        gov.checkout_branch(BranchCheckoutRequest {
            branch_index: 0,
            island_id: Some(IslandId::new(0)),
            origin: BranchOrigin::Combination,
            direction_id: Some("hybrid_combo".into()),
            baseline_mode: None,
            parent_candidate_id: None,
            reset_to_base: true,
        })
        .is_err(),
        "Combination origin without >= 2 directions must be rejected"
    );

    // Negative-score task: live_env records best_score = -5.0 (not stuck at 0.0) and survives reopen.
    let p0 = make_proposal("def solve(): return -5\n", VariationOpKind::Seed, None);
    let r0 = make_report(p0.id, EvalStatus::Passed, EvalTier::Full, Some(-5.0));
    let c0 = gov.evaluate_and_commit(p0, Some(r0)).await.expect("c0");
    assert!(
        (gov.dream_engine().live_env().trace().best_score - (-5.0)).abs() < 1e-9,
        "live TraceEnv best_score must record negative first valid score, got {}",
        gov.dream_engine().live_env().trace().best_score
    );
    assert_eq!(gov.dream_engine().live_env().execution_rounds().len(), 1);
    drop(gov);

    let mut reopened = Governor::open_run(&dir, run_id).await.expect("reopen");
    assert_eq!(
        reopened.dream_engine().live_env().execution_rounds().len(),
        1,
        "open_run must hydrate live_env from persisted trace_history"
    );
    let p1 = make_proposal(
        "def solve(): return -2\n",
        VariationOpKind::Diff,
        Some(c0.candidate_id),
    );
    let r1 = make_report(p1.id, EvalStatus::Passed, EvalTier::Full, Some(-2.0));
    let _ = reopened
        .evaluate_and_commit(p1, Some(r1))
        .await
        .expect("c1");
    assert_eq!(
        reopened.dream_engine().live_env().execution_rounds().len(),
        2,
        "post-reopen eval must append b0_a1 instead of overwriting b0_a0"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn m8_stateless_post_warmup_tpe_and_nsga2_suggest_distinct_points() {
    let dir = temp_dir("m8-post-warmup");
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("m8-stateless".to_owned()),
        ..EvolutionConfig::default()
    };
    let engine = EngineHandle::init_run(cfg).await.expect("init");
    let space = TpeSpace {
        params: vec![
            TpeParamSpec::Float {
                name: "x".into(),
                low: 0.0,
                high: 10.0,
                log_scale: false,
            },
            TpeParamSpec::Float {
                name: "y".into(),
                low: 0.0,
                high: 10.0,
                log_scale: false,
            },
        ],
    };
    // Seed 18 completed trials so BOTH MultivariateTpe (startup=10) AND Nsga2 (pop=16) are post-warmup.
    for i in 0..18u64 {
        let trial = TpeTrial {
            trial_id: i,
            params: BTreeMap::from([
                ("x".into(), json!((i as f64) * 0.5)),
                ("y".into(), json!(9.5 - (i as f64) * 0.4)),
            ]),
            score: Some(10.0 - ((i as f64) - 5.0).abs()),
            state: EvalStatus::Passed,
        };
        engine
            .persistence()
            .upsert_tpe_trial(engine.run_id().clone(), trial, None)
            .await
            .expect("seed trial");
    }

    for algo in [TunerAlgorithm::MultivariateTpe, TunerAlgorithm::Nsga2] {
        let (t1, _) = engine
            .tpe_suggest(None, Some(space.clone()), algo)
            .await
            .expect("suggest 1");
        let (t2, _) = engine
            .tpe_suggest(None, Some(space.clone()), algo)
            .await
            .expect("suggest 2");
        assert_ne!(
            t1.params, t2.params,
            "stateless post-warmup {algo:?} must not repeat identical params before trial 1 completes"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn pareto_nan_guard_and_multifile_get_diff() {
    // 1. NaN/Inf objective scores must not allocate zombie empty Pareto buckets.
    let mut arch = ParetoArchive::new(FrontierType::Objective);
    arch.update_candidate(
        CandidateId::new(),
        1.0,
        &BTreeMap::new(),
        &BTreeMap::from([
            ("valid_obj".into(), 1.0),
            ("nan_obj".into(), f64::NAN),
            ("inf_obj".into(), f64::INFINITY),
        ]),
        None,
    );
    assert_eq!(
        arch.frontier_mapping().len(),
        1,
        "non-finite scores must not create zombie empty Pareto buckets"
    );

    // 2. EngineHandle::get_diff reports multi-file changed_files and detects auxiliary EVOLVE-BLOCK tamper.
    let dir = temp_dir("multifile-diff");
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("mf-diff".to_owned()),
        ..EvolutionConfig::default()
    };
    let engine = EngineHandle::init_run(cfg).await.expect("init");
    let main_src = "def solve(): return helper()\n";
    let helper_a = "# frozen\n# EVOLVE-BLOCK-START\ndef helper(): return 1\n# EVOLVE-BLOCK-END\n";
    let helper_b = "# frozen\n# EVOLVE-BLOCK-START\ndef helper(): return 2\n# EVOLVE-BLOCK-END\n";

    let mut seed = make_proposal(main_src, VariationOpKind::Seed, None);
    seed.entrypoint_path = Some("main.py".into());
    seed.candidate_files = BTreeMap::from([
        ("main.py".into(), main_src.into()),
        ("helper.py".into(), helper_a.into()),
    ]);
    let srep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(1.0));
    let sc = engine
        .evaluate_and_commit(seed, Some(srep))
        .await
        .expect("seed");

    let mut child = make_proposal(main_src, VariationOpKind::Diff, Some(sc.candidate_id));
    child.entrypoint_path = Some("main.py".into());
    child.candidate_files = BTreeMap::from([
        ("main.py".into(), main_src.into()),
        ("helper.py".into(), helper_b.into()),
    ]);
    let crep = make_report(child.id, EvalStatus::Passed, EvalTier::Full, Some(2.0));
    let cc = engine
        .evaluate_and_commit(child, Some(crep))
        .await
        .expect("child");

    let diff = engine
        .get_diff(cc.candidate_id, None)
        .await
        .expect("get_diff");
    assert_eq!(diff.changed_files, vec!["helper.py".to_owned()]);
    assert!(diff.blocks_intact);
    assert!(diff.unified_diff.contains("b/helper.py"));

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn final_signoff_high2_yardstick_lexicase_persistence_and_moved_state_dir() {
    // 1. YardstickRegistry invalidation survives atomic open_run (never resurrects).
    let dir_y = temp_dir("high2-yardstick");
    let cfg_y = EvolutionConfig {
        preset: Preset::Adaptive,
        state_dir: dir_y.clone(),
        workspace_dir: dir_y.clone(),
        run_name: Some("high2-yardstick".to_owned()),
        ..EvolutionConfig::default()
    };
    let mut gov_y = Governor::init_run(cfg_y).await.expect("init skyopt");
    for (idx, (proxy, truth)) in [
        (1.0, 6.0),
        (2.0, 5.0),
        (3.0, 4.0),
        (4.0, 3.0),
        (5.0, 2.0),
        (6.0, 1.0),
    ]
    .into_iter()
    .enumerate()
    {
        let prop = make_proposal(
            &format!("def f_{idx}(): return {idx}\n"),
            VariationOpKind::Diff,
            None,
        );
        let mut rep = make_report(prop.id, EvalStatus::Passed, EvalTier::Full, Some(truth));
        rep.measurements
            .scalar_scores
            .insert("proxy_score".into(), proxy);
        gov_y
            .evaluate_and_commit(prop, Some(rep))
            .await
            .expect("commit proxy pair");
    }
    let entry_before = gov_y
        .yardstick()
        .entries()
        .into_iter()
        .find(|e| e.name == "fast-proxy")
        .expect("fast-proxy entry");
    assert!(
        entry_before.invalidated,
        "anti-correlated proxy must be invalidated after 6 pairs"
    );
    assert!(!gov_y.yardstick().is_active("fast-proxy"));
    let run_y = gov_y.run_id().clone();
    drop(gov_y);

    let reopened_y = Governor::open_run(&dir_y, run_y).await.expect("reopen y");
    let entry_after = reopened_y
        .yardstick()
        .entries()
        .into_iter()
        .find(|e| e.name == "fast-proxy")
        .expect("fast-proxy entry restored");
    assert!(
        entry_after.invalidated,
        "invalidated YardstickRegistry entry must NOT resurrect after open_run"
    );
    assert_eq!(entry_after.observations.len(), 6);
    assert!(entry_after.invalidation_reason.is_some());
    assert!(!reopened_y.yardstick().is_active("fast-proxy"));
    drop(reopened_y);
    let _ = fs::remove_dir_all(&dir_y);

    // 2. EpsilonLexicaseSelector RNG state survives open_run identically.
    let dir_l = temp_dir("high2-lexicase");
    let mut cfg_l = EvolutionConfig {
        preset: Preset::Adaptive,
        state_dir: dir_l.clone(),
        workspace_dir: dir_l.clone(),
        run_name: Some("high2-lexicase".to_owned()),
        random_seed: 77,
        ..EvolutionConfig::default()
    };
    cfg_l.database.num_islands = 1;
    cfg_l.database.parent_strategy = Some("lexicase".to_owned());
    cfg_l.database.lexicase_cases = vec!["t1".into(), "t2".into()];
    let mut gov_l = Governor::init_run(cfg_l).await.expect("init lexicase");
    for (idx, (t1, t2)) in [(10.0, 0.0), (0.0, 10.0), (5.0, 5.0)]
        .into_iter()
        .enumerate()
    {
        let prop = make_proposal(
            &format!("def lex_{idx}(): return {idx}\n"),
            VariationOpKind::Diff,
            None,
        );
        let mut rep = make_report(
            prop.id,
            EvalStatus::Passed,
            EvalTier::Full,
            Some(5.0 + idx as f64),
        );
        rep.measurements.per_task_scores = BTreeMap::from([("t1".into(), t1), ("t2".into(), t2)]);
        gov_l
            .evaluate_and_commit(prop, Some(rep))
            .await
            .expect("commit lex candidate");
    }
    // Advance lexicase RNG several times via next_task, then commit one more candidate to persist state.
    for _ in 0..5 {
        let t = gov_l.next_task().expect("advance lex");
        let _ = gov_l.release_ticket(&t.ticket_id, false);
    }
    let prop_persist = make_proposal("def lex_save(): return 9\n", VariationOpKind::Diff, None);
    let mut rep_persist = make_report(
        prop_persist.id,
        EvalStatus::Passed,
        EvalTier::Full,
        Some(9.0),
    );
    rep_persist.measurements.per_task_scores =
        BTreeMap::from([("t1".into(), 9.0), ("t2".into(), 9.0)]);
    gov_l
        .evaluate_and_commit(prop_persist, Some(rep_persist))
        .await
        .expect("persist lex state");
    let state_before = gov_l
        .selector()
        .export_lexicase_state()
        .expect("export lex")
        .expect("some lex state");
    let expected_picks: Vec<_> = (0..6)
        .map(|_| {
            let t = gov_l.next_task().expect("pick before");
            let pid = t.selection.parent_id;
            let _ = gov_l.release_ticket(&t.ticket_id, false);
            pid
        })
        .collect();
    let run_l = gov_l.run_id().clone();
    drop(gov_l);

    let mut reopened_l = Governor::open_run(&dir_l, run_l).await.expect("reopen lex");
    let state_after = reopened_l
        .selector()
        .export_lexicase_state()
        .expect("export lex after")
        .expect("some lex state after");
    assert_eq!(
        state_after, state_before,
        "EpsilonLexicaseSelector RNG checkpoint must round-trip across open_run"
    );
    let restored_picks: Vec<_> = (0..6)
        .map(|_| {
            let t = reopened_l.next_task().expect("pick after");
            let pid = t.selection.parent_id;
            let _ = reopened_l.release_ticket(&t.ticket_id, false);
            pid
        })
        .collect();
    assert_eq!(restored_picks, expected_picks);
    drop(reopened_l);
    let _ = fs::remove_dir_all(&dir_l);

    // 3. open_run_with_db loads HardStopState from caller's moved state_dir (not stale record.config.state_dir).
    let dir_orig = temp_dir("high2-moved-orig");
    let dir_moved = temp_dir("high2-moved-dest");
    let cfg_m = EvolutionConfig {
        preset: Preset::Adaptive,
        state_dir: dir_orig.clone(),
        workspace_dir: dir_orig.clone(),
        run_name: Some("high2-moved".to_owned()),
        target_score: Some(5.0),
        ..EvolutionConfig::default()
    };
    let mut gov_m = Governor::init_run(cfg_m).await.expect("init moved");
    let win_prop = make_proposal("def win(): return 10\n", VariationOpKind::Seed, None);
    let win_rep = make_report(win_prop.id, EvalStatus::Passed, EvalTier::Full, Some(10.0));
    gov_m
        .evaluate_and_commit(win_prop, Some(win_rep))
        .await
        .expect("hit target");
    assert!(gov_m.is_halted());
    let run_m = gov_m.run_id().clone();
    drop(gov_m);

    // Move entire state directory to dir_moved and remove dir_orig completely.
    let _ = fs::remove_dir_all(&dir_moved);
    fs::rename(&dir_orig, &dir_moved).expect("rename state dir");
    assert!(!dir_orig.exists());

    let reopened_m = Governor::open_run_with_db(&dir_moved, dir_moved.join("brachis.db"), run_m)
        .await
        .expect("open moved run");
    assert!(
        reopened_m.is_halted(),
        "HardStopState must load from moved state_dir rather than stale record.config.state_dir"
    );
    assert!(
        reopened_m
            .hard_stops()
            .halt_reason
            .as_deref()
            .is_some_and(|r| r.contains("target_score")),
        "unexpected moved halt_reason: {:?}",
        reopened_m.hard_stops().halt_reason
    );
    assert!(
        reopened_m.run_dir().starts_with(&dir_moved),
        "reopened run_dir must point under moved state_dir: {}",
        reopened_m.run_dir().display()
    );
    drop(reopened_m);
    let _ = fs::remove_dir_all(&dir_moved);
}

#[tokio::test]
async fn final_signoff_medium5_ledger_replay_champion_only_best_score() {
    use brachis_core::storage::ledger::{JsonlLedger, event_kinds};
    use brachis_core::{AcceptanceState, ForensicLedger};

    let dir = temp_dir("med5-ledger-replay");
    let ledger = JsonlLedger::new(&dir);
    let run_id = brachis_core::RunId::from_slug("med5-replay");

    let mk_prog = |score: f64, tier: EvalTier, status: EvalStatus, acc: AcceptanceState| {
        let id = CandidateId::new();
        brachis_core::Program {
            id,
            run_id: run_id.clone(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            generation: 0,
            iteration_found: 1,
            code: format!("def f(): return {score}\n"),
            language: "python".into(),
            code_hash: format!("hash-{id}"),
            git_oid: None,
            metrics: BTreeMap::from([("combined_score".into(), score)]),
            features: BTreeMap::new(),
            eval_report: Some(make_report(id, status, tier, Some(score))),
            variation_op: Some(VariationOpKind::Diff),
            migrant: false,
            offspring_count: 0,
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
            paradigm: None,
            search_mode: None,
            branch_index: None,
            acceptance: acc,
            tokens_used: None,
            changes_description: None,
            tpe_params: None,
            migrated_from_island: None,
            migration_reason: None,
            metadata: BTreeMap::new(),
            created_at: Utc::now(),
        }
    };

    let champ = mk_prog(
        10.0,
        EvalTier::Full,
        EvalStatus::Passed,
        AcceptanceState::Champion,
    );
    let stepping = mk_prog(
        50.0,
        EvalTier::Fast,
        EvalStatus::Passed,
        AcceptanceState::SteppingStone,
    );
    let rejected = mk_prog(
        999.0,
        EvalTier::Full,
        EvalStatus::Passed,
        AcceptanceState::Rejected,
    );
    let mut legacy_rejected = mk_prog(
        500.0,
        EvalTier::Full,
        EvalStatus::Passed,
        AcceptanceState::Pending,
    );
    legacy_rejected
        .metadata
        .insert("accepted".into(), serde_json::Value::Bool(false));
    let legacy_failed = mk_prog(
        800.0,
        EvalTier::Full,
        EvalStatus::Failed,
        AcceptanceState::Pending,
    );

    for p in [
        &champ,
        &stepping,
        &rejected,
        &legacy_rejected,
        &legacy_failed,
    ] {
        ledger
            .append(
                &run_id,
                event_kinds::CANDIDATE_RECORDED,
                Some(p.id),
                Some(p.island_id),
                serde_json::json!({ "program": p }),
            )
            .await
            .expect("append event");
    }

    let replayed = ledger.replay(&run_id).expect("replay");
    assert_eq!(replayed.candidates.len(), 5);
    assert_eq!(
        replayed.best_score,
        Some(10.0),
        "replay must ignore SteppingStone, Rejected, failed, and legacy accepted=false candidates"
    );
    assert_eq!(replayed.best_candidate_id, Some(champ.id));

    let _ = fs::remove_dir_all(&dir);
}
