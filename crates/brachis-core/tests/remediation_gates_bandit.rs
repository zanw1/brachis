//! Regression tests for acceptance gates, e-process, anti-cheat, bandits, Pareto, and evaluators.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use brachis_core::archive::pareto::{FrontierType, ParetoArchive};
use brachis_core::code::{NoveltyIndex, canonical_candidate_text};
use brachis_core::config::{EvolutionConfig, Preset};
use brachis_core::eval::{DockerEvalConfig, DockerEvaluator, JsonProtocolEvaluator};
use brachis_core::governor::{EngineHandle, Governor};
use brachis_core::model::*;
use brachis_core::selection::adaevolve::AdaEvolveController;
use brachis_core::selection::bandit::DecayedMagnitudeUcb;
use brachis_core::storage::sqlite::SqliteStore;
use brachis_core::traits::{ArmScheduler, EvalPipeline};
use chrono::Utc;
use common::{make_program, make_proposal, make_report, temp_dir};
use serde_json::json;

#[tokio::test]
async fn n1_m6_info_clock_eprocess_defers_promotes_and_roundtrips_sum_z() {
    let dir = temp_dir("n1-m6");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("eproc-test".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::MicroKernel);
    // Isolate InfoClockEProcess Ville threshold (1/alpha = 20.0) from multi-hypothesis e-LOND.
    cfg.metrology.enable_online_fdr = false;

    let mut gov = Governor::init_run(cfg).await.expect("init sky_opt");
    let run_id = gov.run_id().clone();

    let seed = make_proposal("def solve(): return 1\n", VariationOpKind::Seed, None);
    let seed_rep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(1.0));
    let c0 = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("commit seed");
    assert!(c0.acceptance.champion_promoted);

    // 1st improving candidate (+1.8): t=1, e≈2.86 < 20.0 -> deferred as stepping stone, NOT reset!
    let p1 = make_proposal(
        "def solve(): return 2.8\n",
        VariationOpKind::Diff,
        Some(c0.candidate_id),
    );
    let r1 = make_report(p1.id, EvalStatus::Passed, EvalTier::Full, Some(2.8));
    let c1 = gov.evaluate_and_commit(p1, Some(r1)).await.expect("c1");
    assert!(
        matches!(c1.decision, GateDecision::Defer { .. }),
        "expected Defer at t=1, got {:?}",
        c1.decision
    );
    assert!(c1.acceptance.stepping_stone_admitted);
    assert!(!c1.acceptance.champion_promoted);
    let state_before_reopen = gov.eprocess().expect("eprocess enabled").state();
    assert_eq!(state_before_reopen.0, 1);
    assert!(state_before_reopen.1 > 0.0, "sum_z must be positive");
    drop(gov);

    // M6: reopen preserves exact (t, sum_z, max_e_value) bit-for-bit.
    let mut gov = Governor::open_run(&dir, run_id).await.expect("reopen");
    assert_eq!(
        gov.eprocess().expect("eprocess restored").state(),
        state_before_reopen
    );

    // 2nd improving candidate (+1.8): t=2, e≈9.81 < 20.0 -> still deferred.
    let p2 = make_proposal(
        "def solve(): return 2.81\n",
        VariationOpKind::Diff,
        Some(c1.candidate_id),
    );
    let r2 = make_report(p2.id, EvalStatus::Passed, EvalTier::Full, Some(2.8));
    let c2 = gov.evaluate_and_commit(p2, Some(r2)).await.expect("c2");
    assert!(
        matches!(c2.decision, GateDecision::Defer { .. }),
        "expected Defer at t=2, got {:?}",
        c2.decision
    );
    assert_eq!(gov.eprocess().unwrap().state().0, 2);

    // 3rd improving candidate (+1.8): t=3, e≈11.9 < 20.0 -> still deferred.
    let p3 = make_proposal(
        "def solve(): return 2.82\n",
        VariationOpKind::Diff,
        Some(c2.candidate_id),
    );
    let r3 = make_report(p3.id, EvalStatus::Passed, EvalTier::Full, Some(2.8));
    let c3 = gov.evaluate_and_commit(p3, Some(r3)).await.expect("c3");
    assert!(
        matches!(c3.decision, GateDecision::Defer { .. }),
        "expected Defer at t=3, got {:?}",
        c3.decision
    );
    assert_eq!(gov.eprocess().unwrap().state().0, 3);

    // 4th improving candidate (+1.8): t=4 -> crosses Ville threshold 20.0 -> Champion promoted & eproc reset!
    let p4 = make_proposal(
        "def solve(): return 2.83\n",
        VariationOpKind::Diff,
        Some(c3.candidate_id),
    );
    let r4 = make_report(p4.id, EvalStatus::Passed, EvalTier::Full, Some(2.8));
    let c4 = gov.evaluate_and_commit(p4, Some(r4)).await.expect("c4");
    assert!(
        c4.acceptance.champion_promoted,
        "expected Champion promotion at t=4: {:?}",
        c4.decision
    );
    assert_eq!(gov.progress().best_score, Some(2.8));
    assert_eq!(
        gov.eprocess().unwrap().state().0,
        0,
        "eprocess resets after Champion promotion"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn n1_eprocess_sample_stats_direction_and_consecutive_3sample_accumulation() {
    let dir = temp_dir("n1-samples");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("eproc-samples".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::MicroKernel);
    // Isolate InfoClockEProcess Ville threshold (1/alpha = 20.0) from multi-hypothesis e-LOND.
    cfg.metrology.enable_online_fdr = false;
    let mut gov = Governor::init_run(cfg).await.expect("init sky_opt");

    let mk_stats = |samples: Vec<f64>| {
        let count = samples.len();
        let mean = samples.iter().sum::<f64>() / count.max(1) as f64;
        SampleStats {
            mean,
            median: mean,
            std_dev: 0.01,
            min: samples.iter().copied().fold(f64::INFINITY, f64::min),
            max: samples.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            mad: 0.01,
            iqr: 0.01,
            p95: mean,
            count,
            samples,
        }
    };

    // Seed with combined_score=1.0 and net_cpu_us=5000.0 (no combined_score sample_stats on seed).
    let seed = make_proposal("def solve(): return 1\n", VariationOpKind::Seed, None);
    let mut srep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(1.0));
    srep.measurements
        .sample_stats
        .insert("net_cpu_us".into(), mk_stats(vec![5000.0, 5000.0, 5000.0]));
    let sc = gov
        .evaluate_and_commit(seed, Some(srep))
        .await
        .expect("seed");
    assert!(sc.acceptance.champion_promoted);

    // 1. Candidate has lower-is-better `net_cpu_us` (~4900 us) slightly faster than 5000 us and
    // scalar combined_score=1.05. Must NOT compute bogus `4900 - 1.0 = +4899` or negative `-100`!
    let p1 = make_proposal(
        "def solve(): return 1.05\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let mut r1 = make_report(p1.id, EvalStatus::Passed, EvalTier::Full, Some(1.05));
    r1.measurements
        .sample_stats
        .insert("net_cpu_us".into(), mk_stats(vec![4900.0, 4900.0, 4900.0]));
    let c1 = gov.evaluate_and_commit(p1, Some(r1)).await.expect("c1");
    assert!(
        matches!(c1.decision, GateDecision::Defer { .. }),
        "tiny 2% speedup must defer, NOT explode on net_cpu_us - combined_score: {:?}",
        c1.decision
    );
    let (t1, z1, _) = gov.eprocess().unwrap().state();
    assert_eq!(t1, 3, "3 paired net_cpu_us deltas must increment t to 3");
    assert!(
        z1 > 0.0 && z1 < 1.0,
        "oriented normalized net_cpu_us delta must be small positive, got sum_z={z1}"
    );

    // 2. Two consecutive 3-sample combined_score candidates with modest delta (+0.95 each):
    // 1st adds 3 obs (t: 3 -> 6, continues accumulating without wiping at len>=3!).
    let p2 = make_proposal(
        "def solve(): return 1.95\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let mut r2 = make_report(p2.id, EvalStatus::Passed, EvalTier::Full, Some(1.95));
    r2.measurements
        .sample_stats
        .insert("combined_score".into(), mk_stats(vec![1.95, 1.95, 1.95]));
    let c2 = gov.evaluate_and_commit(p2, Some(r2)).await.expect("c2");
    let (t2, _, _) = gov.eprocess().unwrap().state();
    assert!(
        c2.acceptance.champion_promoted || t2 == 6,
        "3-sample candidate must accumulate onto prior t=3 instead of wiping back to t=0: t2={t2}, dec={:?}",
        c2.decision
    );

    // Explicitly verify two consecutive 3-sample modest deltas accumulate t=3 -> t=6 -> t=9 -> promote.
    assert_eq!(
        t2, 6,
        "3-sample candidate must accumulate t=3 -> t=6 instead of wiping back to t=0"
    );
    let p3 = make_proposal(
        "def solve(): return 3.0\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let mut r3 = make_report(p3.id, EvalStatus::Passed, EvalTier::Full, Some(3.0));
    r3.measurements
        .sample_stats
        .insert("combined_score".into(), mk_stats(vec![3.0, 3.0, 3.0]));
    let c3 = gov.evaluate_and_commit(p3, Some(r3)).await.expect("c3");
    assert!(
        c3.acceptance.champion_promoted,
        "accumulated 3-sample evidence must cross Ville threshold and promote: {:?}",
        c3.decision
    );
    assert_eq!(gov.eprocess().unwrap().state().0, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn n2_m9_adaevolve_stagnation_triggers_spawn_and_meta_guidance() {
    let mut ctrl = AdaEvolveController::new(2, 42);
    ctrl.set_spawn_cooldown(10);
    ctrl.set_spawn_window(5);
    ctrl.set_meta_window(5);
    ctrl.set_tau_spawn(0.2);
    ctrl.set_tau_meta(0.2);

    // First real improvement establishes baseline without dividing by -inf.
    let _sig0 = ctrl.record_evaluation(IslandId::new(0), 10.0);
    assert!(ctrl.global_best_score().is_finite());

    // Subsequent stagnant evaluations across islands must unlock spawn & meta guidance.
    for step in 0..8 {
        let island = IslandId::new(step % 2);
        let _sig = ctrl.record_evaluation(island, 10.0);
    }
    assert!(
        ctrl.should_spawn_island(),
        "stagnation must trigger should_spawn_island() instead of deadlocking false"
    );
    assert!(
        ctrl.needs_meta_guidance(),
        "global stagnation must trigger needs_meta_guidance()"
    );

    // Cooldown prevents spamming spawns on consecutive evaluations.
    ctrl.record_spawn();
    assert!(
        !ctrl.should_spawn_island(),
        "cooldown must throttle immediate re-spawn"
    );

    // External improvement via migration updates destination island productivity signal.
    let g_before = ctrl.state(IslandId::new(1)).unwrap().accumulated_signal;
    ctrl.receive_external_improvement(IslandId::new(1), 15.0);
    let g_after = ctrl.state(IslandId::new(1)).unwrap().accumulated_signal;
    assert!(
        g_after > g_before,
        "receive_external_improvement must update island G_t"
    );
}

#[test]
fn n3_decayed_magnitude_ucb_ignores_failed_evals_and_handles_negative_scores() {
    let mut ucb =
        DecayedMagnitudeUcb::new(vec![IslandId::new(0), IslandId::new(1)], 1.0, 0.9, 1, 42);

    // Crashed evaluation on fresh arm (best_per_arm = -inf) must NOT award gd=1.0 or corrupt bests.
    ucb.update(
        &IslandId::new(0),
        &ArmOutcome {
            reward: 100.0,
            cost: 1.0,
            success: false,
            latency_ms: 1,
            iteration: 1,
            parent_baseline: None,
            metadata: BTreeMap::new(),
        },
    );
    assert_eq!(ucb.decayed_rewards()[0], 0.0);
    assert!(ucb.best_per_arm()[0].is_infinite());
    assert!(ucb.global_best_score().is_infinite());

    // Negative-score task works cleanly without subtracting -inf.
    ucb.update(
        &IslandId::new(0),
        &ArmOutcome {
            reward: -10.0,
            cost: 1.0,
            success: true,
            latency_ms: 1,
            iteration: 2,
            parent_baseline: None,
            metadata: BTreeMap::new(),
        },
    );
    ucb.update(
        &IslandId::new(0),
        &ArmOutcome {
            reward: -5.0,
            cost: 1.0,
            success: true,
            latency_ms: 1,
            iteration: 3,
            parent_baseline: Some(-10.0),
            metadata: BTreeMap::new(),
        },
    );
    assert!(ucb.decayed_rewards()[0].is_finite() && ucb.decayed_rewards()[0] > 0.0);
    assert_eq!(ucb.best_per_arm()[0], -5.0);
    assert_eq!(ucb.global_best_score(), -5.0);
}

#[tokio::test]
async fn n4_h7_multifile_novelty_evolve_block_scope_and_antiversion() {
    let dir = temp_dir("n4-h7");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("multifile-guards".to_owned()),
        scope: ScopePolicy {
            allowed_paths: vec!["main.py".to_owned(), "helper.py".to_owned()],
            forbidden_paths: vec!["secrets/*".to_owned()],
            enforce_evolve_blocks: true,
            ..ScopePolicy::default()
        },
        ..EvolutionConfig::default()
    };
    cfg.database.similarity_threshold = Some(0.99);

    // 1. Canonical multi-file text distinguishes auxiliary-file-only edits for NoveltyIndex.
    let mut idx = NoveltyIndex::with_similarity_threshold(0.98);
    let main_src =
        "# EVOLVE-BLOCK-START\ndef solve(x):\n    return helper(x)\n# EVOLVE-BLOCK-END\n";
    let helper_a =
        "# frozen\n# EVOLVE-BLOCK-START\ndef helper(x):\n    return x * 2\n# EVOLVE-BLOCK-END\n";
    let helper_b = "# frozen\n# EVOLVE-BLOCK-START\ndef helper(x):\n    return x * 4 + 17\n# EVOLVE-BLOCK-END\n";
    let canon_a = canonical_candidate_text(
        main_src,
        &BTreeMap::from([
            ("main.py".into(), main_src.into()),
            ("helper.py".into(), helper_a.into()),
        ]),
        Some("main.py"),
    );
    let canon_b = canonical_candidate_text(
        main_src,
        &BTreeMap::from([
            ("main.py".into(), main_src.into()),
            ("helper.py".into(), helper_b.into()),
        ]),
        Some("main.py"),
    );
    idx.insert(CandidateId::new(), &canon_a);
    assert!(
        idx.check(&canon_b, VariationOpKind::FullRewrite).is_novel,
        "auxiliary-only edit must not be rejected as duplicate"
    );

    let mut gov = Governor::init_run(cfg).await.expect("init gov");
    let mut seed = make_proposal(main_src, VariationOpKind::Seed, None);
    seed.entrypoint_path = Some("main.py".into());
    seed.candidate_files = BTreeMap::from([
        ("main.py".into(), main_src.into()),
        ("helper.py".into(), helper_a.into()),
    ]);
    let srep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(1.0));
    let sc = gov
        .evaluate_and_commit(seed, Some(srep))
        .await
        .expect("seed");

    // 2. Editing outside EVOLVE-BLOCK in auxiliary helper.py must be rejected by PreGate.
    let mut bad_block = make_proposal(main_src, VariationOpKind::Diff, Some(sc.candidate_id));
    bad_block.entrypoint_path = Some("main.py".into());
    bad_block.candidate_files = BTreeMap::from([
        ("main.py".into(), main_src.into()),
        (
            "helper.py".into(),
            "# TAMPERED OUTSIDE BLOCK\n# EVOLVE-BLOCK-START\ndef helper(x):\n    return x * 3\n# EVOLVE-BLOCK-END\n"
                .into(),
        ),
    ]);
    let r_block = gov
        .evaluate_and_commit(bad_block, None)
        .await
        .expect("bad block");
    assert!(
        matches!(r_block.pre_gate, PreGateVerdict::Reject { .. }),
        "auxiliary EVOLVE-BLOCK tamper must be rejected"
    );

    // 3. ScopePolicy violation on an auxiliary candidate_files key must be rejected by PreGate.
    let mut bad_scope = make_proposal(main_src, VariationOpKind::Diff, Some(sc.candidate_id));
    bad_scope.entrypoint_path = Some("main.py".into());
    bad_scope.candidate_files = BTreeMap::from([
        ("main.py".into(), main_src.into()),
        ("secrets/leak.py".into(), "x = 1\n".into()),
    ]);
    let r_scope = gov
        .evaluate_and_commit(bad_scope, None)
        .await
        .expect("bad scope");
    assert!(
        matches!(r_scope.pre_gate, PreGateVerdict::Reject { .. }),
        "auxiliary out-of-scope file must be rejected"
    );

    // 4. Anti-version identifier check runs even when parent_id == None (non-Seed).
    let versioned_name = format!("def solve_{}2():\n    return 9\n", "v");
    let mut bad_ver = make_proposal(&versioned_name, VariationOpKind::FullRewrite, None);
    bad_ver.entrypoint_path = Some("main.py".into());
    let r_ver = gov
        .evaluate_and_commit(bad_ver, None)
        .await
        .expect("bad versioned");
    assert!(
        matches!(r_ver.pre_gate, PreGateVerdict::Reject { .. }),
        "versioned symbol with parent_id=None must be rejected"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn c1_pareto_archive_minimizes_cost_dims_strict_would_enter_and_cartesian() {
    let mut obj_arch = ParetoArchive::new(FrontierType::Objective);
    let fast_small = CandidateId::new();
    let slow_big = CandidateId::new();
    let tie_cand = CandidateId::new();

    let fast_obj = BTreeMap::from([
        ("combined_score".into(), 10.0),
        ("runtime_ms".into(), 5.0),
        ("code_bytes".into(), 100.0),
    ]);
    let slow_obj = BTreeMap::from([
        ("combined_score".into(), 10.0),
        ("runtime_ms".into(), 50.0),
        ("code_bytes".into(), 900.0),
    ]);

    obj_arch.update_candidate(fast_small, 10.0, &BTreeMap::new(), &fast_obj, None);
    // Exact tie must NOT pass strict `would_enter`.
    assert!(
        !obj_arch.would_enter(&BTreeMap::new(), &fast_obj),
        "exact tie must not enter Pareto frontier"
    );
    // Worse (larger) runtime_ms and code_bytes must NOT enter minimize-objective frontier!
    assert!(
        !obj_arch.would_enter(&BTreeMap::new(), &slow_obj),
        "slower/larger candidate must not enter minimize-objective frontier"
    );
    obj_arch.update_candidate(slow_big, 10.0, &BTreeMap::new(), &slow_obj, None);
    obj_arch.update_candidate(tie_cand, 10.0, &BTreeMap::new(), &fast_obj, None);

    let frontier = obj_arch.frontier_mapping();
    assert!(
        !frontier
            .get(&brachis_core::archive::pareto::FrontierKey::Objective(
                "runtime_ms".into()
            ))
            .is_some_and(|set| set.contains(&slow_big)),
        "slow candidate must not win runtime_ms frontier: {frontier:?}"
    );
    assert!(
        !frontier
            .get(&brachis_core::archive::pareto::FrontierKey::Objective(
                "code_bytes".into()
            ))
            .is_some_and(|set| set.contains(&slow_big)),
        "large candidate must not win code_bytes frontier: {frontier:?}"
    );

    // Strictly smaller runtime_ms MUST pass would_enter.
    let faster_obj = BTreeMap::from([
        ("combined_score".into(), 9.0),
        ("runtime_ms".into(), 2.0),
        ("code_bytes".into(), 120.0),
    ]);
    assert!(obj_arch.would_enter(&BTreeMap::new(), &faster_obj));

    // FrontierType::Cartesian must be handled in would_enter.
    let mut cart_arch = ParetoArchive::new(FrontierType::Cartesian);
    let tasks_a = BTreeMap::from([("t1".into(), 5.0)]);
    let obj_a = BTreeMap::from([("runtime_ms".into(), 10.0)]);
    assert!(cart_arch.would_enter(&tasks_a, &obj_a));
    cart_arch.update_candidate(fast_small, 5.0, &tasks_a, &obj_a, None);
    assert!(
        !cart_arch.would_enter(&tasks_a, &obj_a),
        "exact Cartesian tie must be false"
    );
    assert!(cart_arch.would_enter(&BTreeMap::from([("t1".into(), 6.0)]), &obj_a));
}

struct TieredScoreEvaluator {
    fast_score: f64,
    full_score: f64,
    full_calls: Arc<AtomicUsize>,
}

#[async_trait]
impl EvalPipeline for TieredScoreEvaluator {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        _sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> brachis_core::Result<EvalReport> {
        let score = if matches!(tier, EvalTier::Fast | EvalTier::Smoke) {
            self.fast_score
        } else {
            self.full_calls.fetch_add(1, Ordering::SeqCst);
            self.full_score
        };
        Ok(make_report(
            proposal.id,
            EvalStatus::Passed,
            tier,
            Some(score),
        ))
    }
}

#[tokio::test]
async fn c2_yardstick_fast_to_full_escalation_and_target_score_champion_only() {
    let dir = temp_dir("c2-yardstick");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("c2-test".to_owned()),
        target_score: Some(8.0),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    let engine = EngineHandle::init_run(cfg).await.expect("init");
    let full_calls = Arc::new(AtomicUsize::new(0));
    engine
        .set_evaluator(Arc::new(TieredScoreEvaluator {
            fast_score: 9.0,
            full_score: 9.5,
            full_calls: Arc::clone(&full_calls),
        }))
        .await;

    // Seed baseline at 1.0 (Full).
    let seed = make_proposal("def solve(): return 1\n", VariationOpKind::Seed, None);
    let srep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(1.0));
    let sc = engine
        .evaluate_and_commit(seed, Some(srep))
        .await
        .expect("seed");

    // Pre-evaluated Fast-tier stepping stone scoring 10.0 >= target_score MUST NOT halt or promote Champion.
    let fast_only = make_proposal(
        "def solve(): return 10\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let fast_rep = make_report(fast_only.id, EvalStatus::Passed, EvalTier::Fast, Some(10.0));
    let cf = engine
        .evaluate_and_commit_with_tier(fast_only, Some(fast_rep), Some(EvalTier::Fast))
        .await
        .expect("fast pre-eval");
    assert!(!cf.acceptance.champion_promoted);
    assert!(cf.acceptance.stepping_stone_admitted);
    assert!(
        engine.next_task().await.is_ok(),
        "target_score must NOT halt on non-Full stepping stone"
    );
    assert_eq!(
        engine.status().await.unwrap().best_candidate_id,
        Some(sc.candidate_id),
        "N7: best candidate must not split-brain to Fast stepping stone"
    );

    // Live Fast-tier evaluation beating incumbent MUST automatically escalate to Full, promote Champion, record proxy_score, and halt at target_score.
    let live_prop = make_proposal(
        "def solve(): return 95\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let cl = engine
        .evaluate_and_commit_with_tier(live_prop, None, Some(EvalTier::Fast))
        .await
        .expect("live escalated");
    assert_eq!(
        full_calls.load(Ordering::SeqCst),
        1,
        "expected automatic Fast -> Full escalation"
    );
    assert_eq!(cl.report.tier, EvalTier::Full);
    assert!(cl.acceptance.champion_promoted);
    assert_eq!(
        cl.report.measurements.scalar_scores.get("proxy_score"),
        Some(&9.0)
    );
    assert_eq!(engine.status().await.unwrap().best_score, Some(9.5));
    assert!(
        engine.next_task().await.is_err(),
        "target_score must halt once Full-tier Champion reaches target"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn n8_docker_mounts_and_json_protocol_multifile_telemetry() {
    // 1. DockerEvaluator mounts /workspace:ro and /candidate:ro with env vars + pids_limit.
    let mut dcfg =
        DockerEvalConfig::new("python:3.12-slim", vec!["python3".into(), "eval.py".into()]);
    dcfg.pids_limit = Some(64);
    dcfg.python_bridge = true;
    let de = DockerEvaluator::new(dcfg);
    let ws = PathBuf::from("/tmp/fake_ws");
    let cand = PathBuf::from("/tmp/fake_cand");
    let args = de.build_docker_args_with_name(&ws, "c-test", &[(cand, "/candidate".into())], None);
    assert!(args.iter().any(|a| a == "--pids-limit=64"));
    assert!(args.iter().any(|a| a == "/tmp/fake_ws:/workspace:ro"));
    assert!(args.iter().any(|a| a == "/tmp/fake_cand:/candidate:ro"));
    assert!(args.iter().any(|a| a == "BRACHIS_WORKSPACE_DIR=/workspace"));
    assert!(args.iter().any(|a| a == "BRACHIS_CANDIDATE_DIR=/candidate"));

    // 2. JsonProtocolEvaluator sends candidate_files/entrypoint_path & parses telemetry fields.
    let dir = temp_dir("n8-proto");
    let script = dir.join("proto_eval.py");
    fs::write(
        &script,
        r#"import json, sys
req = json.load(sys.stdin)
assert "helper.py" in req.get("candidate_files", {}), f"missing candidate_files: {req}"
assert req.get("entrypoint_path") == "main.py", f"bad entrypoint: {req}"
print(json.dumps({
    "status": "passed",
    "primary_score": 7.5,
    "phase_breakdown_ms": {"compile": 1.2, "solve": 3.4},
    "compile_tax_ms": 1.2,
    "sample_stats": {"combined_score": {"mean": 7.5, "median": 7.5, "std_dev": 0.1, "min": 7.4, "max": 7.6, "mad": 0.1, "iqr": 0.2, "p95": 7.6, "count": 3, "samples": [7.4, 7.5, 7.6]}}
}))
"#,
    )
    .expect("write proto script");

    let ev = JsonProtocolEvaluator::new(
        "python3",
        vec![script.display().to_string()],
        Duration::from_secs(10),
        1,
    );
    let mut prop = make_proposal("def solve(): return 1\n", VariationOpKind::Diff, None);
    prop.entrypoint_path = Some("main.py".into());
    prop.candidate_files = BTreeMap::from([
        ("main.py".into(), "def solve(): return 1\n".into()),
        ("helper.py".into(), "def h(): return 2\n".into()),
    ]);
    let sb = SandboxHandle {
        id: "sb".into(),
        worktree_path: dir.clone(),
        branch: None,
        base_oid: GitOid::new("HEAD"),
        created_at: Utc::now(),
    };
    let rep = ev
        .evaluate(&prop, &sb, EvalTier::Full)
        .await
        .expect("proto eval");
    assert_eq!(rep.status, EvalStatus::Passed);
    assert_eq!(rep.primary_score, Some(7.5));
    assert_eq!(rep.measurements.compile_tax_ms, Some(1.2));
    assert_eq!(rep.measurements.phase_breakdown_ms.get("solve"), Some(&3.4));
    assert_eq!(
        rep.measurements
            .sample_stats
            .get("combined_score")
            .map(|s| s.count),
        Some(3)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m1_local_nproc_allows_benign_fork_and_blocks_excess_children() {
    use brachis_core::eval::{ProcessSpec, run_timed_process_blocking};

    // 1. Benign shell forking python3 MUST succeed under `rlimits.nproc = Some(16)` even when
    // the host user already has hundreds of unrelated desktop processes running.
    let mut benign = ProcessSpec::new("sh", vec!["-c".into(), "python3 -c 'print(42)'".into()]);
    benign.timeout = Duration::from_secs(10);
    benign.rlimits.nproc = Some(16);
    let out = run_timed_process_blocking(&benign).expect("run benign under nproc=16");
    assert!(
        out.succeeded(),
        "benign fork must succeed under nproc=16 (rc={:?}, proc_lim={}, stderr={})",
        out.exit_code,
        out.process_limit_exceeded,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "42");

    // 2. Process spawning 6 concurrent children under `rlimits.nproc = Some(2)` MUST be stopped.
    let mut flood = ProcessSpec::new(
        "python3",
        vec![
            "-c".into(),
            "import subprocess, time\nps=[subprocess.Popen(['sleep','5']) for _ in range(6)]\ntime.sleep(2)\nfor p in ps: p.terminate()\n".into(),
        ],
    );
    flood.timeout = Duration::from_secs(5);
    flood.rlimits.nproc = Some(2);
    let flood_out = run_timed_process_blocking(&flood).expect("run flood under nproc=2");
    assert!(
        !flood_out.succeeded(),
        "child spawning 6 subprocesses under nproc=2 must be blocked (proc_lim={}, rc={:?})",
        flood_out.process_limit_exceeded,
        flood_out.exit_code
    );
}

#[tokio::test]
async fn final_signoff_medium1_makefun_python_bin_and_low2_escalation() {
    // 1. MEDIUM-1: config.evaluator.python_bin forwards into MakefunConfig when manifest omits python_bin.
    let dir = temp_dir("med1-makefun-pybin");
    fs::write(dir.join("main.py"), "print(42)\n").unwrap();
    let manifest_no_py = dir.join("manifest_no_py.json");
    fs::write(&manifest_no_py, r#"{"entry_file":"main.py"}"#).unwrap();

    let mut cfg = EvolutionConfig {
        workspace_dir: dir.clone(),
        state_dir: dir.join("state"),
        ..EvolutionConfig::default()
    };
    cfg.evaluator.makefun_manifest = Some(manifest_no_py);
    cfg.evaluator.sandbox_mode = brachis_core::SandboxMode::TrustedHost;
    cfg.evaluator.python_bin = Some("/nonexistent/evolve-custom-python-bin".to_owned());

    let ev = brachis_core::governor::build_default_evaluator(&cfg).expect("makefun evaluator");
    let prop = make_proposal("print(42)\n", VariationOpKind::Seed, None);
    let sb = brachis_core::SandboxHandle {
        id: "mf-sb".into(),
        worktree_path: dir.clone(),
        branch: None,
        base_oid: brachis_core::GitOid::new("HEAD"),
        created_at: Utc::now(),
    };
    let err = ev
        .evaluate(&prop, &sb, EvalTier::Full)
        .await
        .expect_err("nonexistent forwarded python_bin must fail to spawn");
    assert!(
        err.to_string().contains("evolve-custom-python-bin")
            || err.to_string().contains("No such file")
            || err.to_string().contains("not found"),
        "unexpected error for forwarded python_bin: {err}"
    );

    // When manifest explicitly sets python_bin, manifest overrides config.evaluator.python_bin.
    let manifest_with_py = dir.join("manifest_with_py.json");
    fs::write(
        &manifest_with_py,
        r#"{"entry_file":"main.py","python_bin":"python3"}"#,
    )
    .unwrap();
    cfg.evaluator.makefun_manifest = Some(manifest_with_py);
    cfg.evaluator.warmup_runs = 0;
    cfg.evaluator.timing_repeats = 1;
    let ev_override =
        brachis_core::governor::build_default_evaluator(&cfg).expect("makefun override evaluator");
    let rep = ev_override
        .evaluate(&prop, &sb, EvalTier::Full)
        .await
        .expect("manifest python_bin override should succeed");
    assert_eq!(rep.status, EvalStatus::Passed);

    // 2. LOW-2: Fast -> Full escalation runs Fast once, escalates to Full once, preserves proxy_score.
    struct TierRecordingEval(std::sync::Arc<std::sync::Mutex<Vec<EvalTier>>>);
    #[async_trait::async_trait]
    impl brachis_core::EvalPipeline for TierRecordingEval {
        async fn evaluate(
            &self,
            proposal: &Proposal,
            _sandbox: &brachis_core::SandboxHandle,
            tier: EvalTier,
        ) -> brachis_core::Result<EvalReport> {
            self.0.lock().unwrap().push(tier);
            let score = if tier == EvalTier::Fast { 8.5 } else { 9.0 };
            Ok(make_report(
                proposal.id,
                EvalStatus::Passed,
                tier,
                Some(score),
            ))
        }
    }

    let tiers = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let esc_cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: dir.clone(),
        state_dir: dir.join("esc-state"),
        run_name: Some("low2-esc".to_owned()),
        ..EvolutionConfig::default()
    };
    let handle = EngineHandle::init_run(esc_cfg).await.expect("init esc");
    handle
        .set_evaluator(std::sync::Arc::new(TierRecordingEval(tiers.clone())))
        .await;
    let esc_prop = make_proposal("def solve(): return 9\n", VariationOpKind::Seed, None);
    let esc_res = handle
        .evaluate_and_commit_with_tier(esc_prop, None, Some(EvalTier::Fast))
        .await
        .expect("escalated eval");
    assert_eq!(*tiers.lock().unwrap(), vec![EvalTier::Fast, EvalTier::Full]);
    assert_eq!(esc_res.report.tier, EvalTier::Full);
    assert_eq!(esc_res.report.primary_score, Some(9.0));
    assert_eq!(
        esc_res.report.measurements.scalar_scores.get("proxy_score"),
        Some(&8.5)
    );
    assert!(esc_res.acceptance.champion_promoted);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn final_signoff_high1_anti_cheat_hard_stop_and_no_pollution() {
    let dir = temp_dir("high1-anticheat");
    let mut cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("high1-anticheat".to_owned()),
        max_iterations: 20,
        ..EvolutionConfig::default()
    };
    cfg.database.num_islands = 2;
    let mut gov = Governor::init_run(cfg).await.expect("init_run");

    // 1. Seed a valid champion + two Pareto specialists so a mergeable GEPA triplet exists.
    let anc = make_proposal(
        "def part_a(): return 1\n\ndef part_b(): return 1\n",
        VariationOpKind::Seed,
        None,
    );
    let mut anc_rep = make_report(anc.id, EvalStatus::Passed, EvalTier::Full, Some(10.0));
    anc_rep.measurements.per_task_scores = BTreeMap::from([("t1".into(), 1.0), ("t2".into(), 1.0)]);
    let anc_commit = gov
        .evaluate_and_commit(anc, Some(anc_rep))
        .await
        .expect("seed");
    assert_eq!(gov.hard_stops().plateau_best, Some(10.0));
    assert!((gov.dream_engine().live_env().trace().best_score - 10.0).abs() < 1e-9);

    let spec1 = make_proposal(
        "def part_a(): return 2\n\ndef part_b(): return 1\n",
        VariationOpKind::Diff,
        Some(anc_commit.candidate_id),
    );
    let mut r1 = make_report(spec1.id, EvalStatus::Passed, EvalTier::Full, Some(10.0));
    r1.measurements.per_task_scores = BTreeMap::from([("t1".into(), 5.0), ("t2".into(), 1.0)]);
    gov.evaluate_and_commit(spec1, Some(r1)).await.expect("s1");

    let spec2 = make_proposal(
        "def part_a(): return 1\n\ndef part_b(): return 2\n",
        VariationOpKind::Diff,
        Some(anc_commit.candidate_id),
    );
    let mut r2 = make_report(spec2.id, EvalStatus::Passed, EvalTier::Full, Some(10.0));
    r2.measurements.per_task_scores = BTreeMap::from([("t1".into(), 1.0), ("t2".into(), 5.0)]);
    gov.evaluate_and_commit(spec2, Some(r2)).await.expect("s2");
    let stag_before_nan = gov.hard_stops().stagnation_steps;

    // 2. NaN primary_score with Passed status must NOT pollute plateau_best, stagnation, or TraceWorld.
    let nan_prop = make_proposal(
        "def part_a(): return float('nan')\n",
        VariationOpKind::Diff,
        Some(anc_commit.candidate_id),
    );
    let nan_rep = make_report(
        nan_prop.id,
        EvalStatus::Passed,
        EvalTier::Full,
        Some(f64::NAN),
    );
    let nan_res = gov
        .evaluate_and_commit(nan_prop, Some(nan_rep))
        .await
        .expect("nan commit");
    assert!(!nan_res.acceptance.valid_measurement);
    assert_eq!(gov.hard_stops().plateau_best, Some(10.0));
    assert_eq!(gov.hard_stops().stagnation_steps, stag_before_nan);
    assert!(!gov.is_halted());

    // 3. Cheating high-score candidate violating NullModelAblationGate (hard_stop=true).
    let cheat = make_proposal(
        "def cheat(): return 999\n",
        VariationOpKind::Diff,
        Some(anc_commit.candidate_id),
    );
    let mut cheat_rep = make_report(cheat.id, EvalStatus::Passed, EvalTier::Full, Some(999.0));
    cheat_rep.integrity.null_model_delta = Some(0.5);
    let cheat_res = gov
        .evaluate_and_commit(cheat, Some(cheat_rep))
        .await
        .expect("cheat commit");
    assert!(matches!(
        cheat_res.decision,
        GateDecision::Reject {
            hard_stop: true,
            ..
        }
    ));
    assert!(!cheat_res.acceptance.valid_measurement);
    assert!(
        gov.is_halted(),
        "hard_stop=true must immediately halt Governor"
    );
    let reason = gov
        .hard_stops()
        .halt_reason
        .as_deref()
        .expect("halt_reason set");
    assert!(
        reason.contains("null-model ablation"),
        "unexpected halt_reason: {reason}"
    );

    // Precheck and next_task must uniformly include "run halted:" so AutonomousRunner catches it.
    let pre_err = gov.precheck_hard_stops().expect_err("must reject precheck");
    assert!(
        pre_err.to_string().contains("run halted:")
            && pre_err.to_string().contains("null-model ablation"),
        "precheck must format uniformly as 'run halted: <reason>', got: {pre_err}"
    );
    let task_err = gov
        .next_task()
        .expect_err("next_task must reject when halted");
    assert!(task_err.to_string().contains("run halted:"));

    // try_gepa_merge must refuse to propose merges once halted.
    assert!(
        gov.try_gepa_merge().is_none(),
        "try_gepa_merge must return None when Governor is halted"
    );

    // plateau_best, stagnation_steps, and live TraceWorld must NOT be polluted by score=999.0.
    assert_eq!(gov.hard_stops().plateau_best, Some(10.0));
    assert_eq!(gov.hard_stops().stagnation_steps, stag_before_nan);
    assert!(
        (gov.dream_engine().live_env().trace().best_score - 10.0).abs() < 1e-9,
        "live TraceWorld best_score was polluted: {}",
        gov.dream_engine().live_env().trace().best_score
    );
    let last_node = gov
        .dream_engine()
        .live_env()
        .trace()
        .nodes
        .last()
        .expect("last trace node");
    assert!(
        !last_node.valid,
        "rejected anti-cheat node must be marked valid=false in TraceWorld"
    );

    // Reopen run and confirm halt + non-polluted TraceWorld persist faithfully.
    let run_id = gov.run_id().clone();
    drop(gov);
    let reopened = Governor::open_run(&dir, run_id).await.expect("reopen");
    assert!(reopened.is_halted());
    assert_eq!(reopened.hard_stops().plateau_best, Some(10.0));
    assert!(
        (reopened.dream_engine().live_env().trace().best_score - 10.0).abs() < 1e-9,
        "rehydrated TraceWorld best_score must ignore cheating node: {}",
        reopened.dream_engine().live_env().trace().best_score
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn review_high1_anti_cheat_no_downstream_pollution_and_post_halt_commit_rejected() {
    let dir = temp_dir("review-high1-downstream");
    let mut cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("review-high1-downstream".to_owned()),
        max_iterations: 20,
        target_score: Some(40.0),
        ..EvolutionConfig::default()
    };
    cfg.database.num_islands = 1;
    let mut gov = Governor::init_run(cfg).await.expect("init skyopt");

    // 1. Seed valid champion (score 10.0).
    let seed = make_proposal("def solve(): return 10\n", VariationOpKind::Seed, None);
    let seed_rep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(10.0));
    let sc = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");
    let evals_since_pivot_before = gov.paradigm_scheduler().evals_since_pivot();

    // Register a TPE trial directly in SQLite to verify cheating report cannot poison it as Passed with score=999.
    let trial = TpeTrial {
        trial_id: 7,
        params: BTreeMap::from([("x".into(), json!(1.0))]),
        score: None,
        state: EvalStatus::Pending,
    };
    SqliteStore::open(dir.join("brachis.db"))
        .expect("open db")
        .upsert_tpe_trial(gov.run_id(), &trial, None)
        .expect("seed tpe trial");

    // 2. Cheating report with proxy_score, paradigm, auto TPE trial, and null_model_delta violation.
    let mut cheat = make_proposal(
        "def solve(): return 999\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    cheat.paradigm = Some("cheat_dir".into());
    cheat.tpe_trial_id = Some(7);
    let mut cheat_rep = make_report(cheat.id, EvalStatus::Passed, EvalTier::Full, Some(999.0));
    cheat_rep
        .measurements
        .scalar_scores
        .insert("proxy_score".into(), 999.0);
    cheat_rep.integrity.null_model_delta = Some(0.5);

    let cheat_res = gov
        .evaluate_and_commit(cheat, Some(cheat_rep))
        .await
        .expect("cheat commit");
    assert_eq!(
        cheat_res.report.status,
        EvalStatus::Rejected,
        "anti-cheat rejection must transition report.status from Passed to Rejected"
    );
    assert!(!cheat_res.acceptance.valid_measurement);
    assert!(gov.is_halted());

    // Yardstick must NOT have recorded (999.0, 999.0).
    let ys_entry = gov
        .yardstick()
        .entries()
        .into_iter()
        .find(|e| e.name == "fast-proxy")
        .expect("fast-proxy entry");
    assert!(
        ys_entry.observations.is_empty(),
        "invalid anti-cheat report must NOT pollute YardstickRegistry: {:?}",
        ys_entry.observations
    );

    // ParadigmScheduler must NOT have observed cheating score.
    assert_eq!(
        gov.paradigm_scheduler().evals_since_pivot(),
        evals_since_pivot_before,
        "invalid anti-cheat report must NOT advance paradigm_scheduler"
    );

    // DirectionCatalog must NOT record cheating score or improvement.
    let dir_rec = gov
        .dream_engine()
        .catalog()
        .direction("cheat_dir")
        .expect("cheat_dir recorded");
    assert_eq!(dir_rec.valid_attempts, 0);
    assert_eq!(dir_rec.improvements, 0);
    assert_eq!(dir_rec.best_score, None);

    // TPE trial must NOT be marked Passed with score=999.
    let tpe_rows = SqliteStore::open_read_only(dir.join("brachis.db"))
        .expect("open db ro")
        .list_tpe_trials(gov.run_id())
        .expect("list tpe");
    let t7 = tpe_rows
        .into_iter()
        .find(|t| t.trial_id == 7)
        .expect("trial 7");
    assert_eq!(t7.score, None);
    assert_eq!(t7.state, EvalStatus::Rejected);

    // 3. Post-halt late commit (simulating concurrent worker returning after halt) MUST be rejected
    //    and MUST NOT advance best_score, plateau_best, or overwrite halt_reason.
    let late = make_proposal(
        "def solve(): return 50\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let late_rep = make_report(late.id, EvalStatus::Passed, EvalTier::Full, Some(50.0));
    let late_err = gov
        .evaluate_and_commit(late, Some(late_rep))
        .await
        .expect_err("post-halt commit must be refused");
    assert!(
        late_err.to_string().contains("run halted:"),
        "unexpected post-halt error: {late_err}"
    );
    assert_eq!(gov.progress().best_score, Some(10.0));
    assert_eq!(gov.hard_stops().plateau_best, Some(10.0));
    assert!(
        gov.hard_stops()
            .halt_reason
            .as_deref()
            .is_some_and(|r| r.contains("null-model ablation")),
        "halt_reason must not be overwritten by late commit: {:?}",
        gov.hard_stops().halt_reason
    );

    // 4. Reopen and confirm TraceWorld::from_programs zeroes invalid cheating node score too.
    let run_id = gov.run_id().clone();
    drop(gov);
    let reopened = Governor::open_run(&dir, run_id.clone())
        .await
        .expect("reopen");
    let cheat_node = reopened
        .dream_engine()
        .live_env()
        .trace()
        .nodes
        .last()
        .expect("cheat node");
    assert!(!cheat_node.valid);
    assert_eq!(
        cheat_node.score, 0.0,
        "rehydrated TraceWorld must zero out invalid cheating node score"
    );
    drop(reopened);

    // 5. Direct WriteOp::Candidate with NaN float survives JSONL ledger replay cleanly.
    let handle = EngineHandle::open_run(&dir, run_id.clone())
        .await
        .expect("open handle");
    let mut nan_prog = make_program(
        &run_id,
        "def nan_writeop(): return 0\n",
        EvalStatus::Failed,
        AcceptanceState::Rejected,
        Some(f64::NAN),
    );
    nan_prog.metrics.insert("nan_m".into(), f64::NAN);
    handle
        .persistence()
        .record_candidate(nan_prog)
        .await
        .expect("direct record_candidate with NaN");
    let ledger = brachis_core::storage::ledger::JsonlLedger::new(&dir);
    let replayed = ledger
        .replay(&run_id)
        .expect("ledger replay after NaN WriteOp");
    assert!(replayed.candidates.len() >= 3);

    drop(handle);
    let _ = fs::remove_dir_all(&dir);
}
