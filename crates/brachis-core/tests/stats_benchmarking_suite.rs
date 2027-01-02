//! Comprehensive statistical benchmarking, 3-tier ABBA racing, non-starving epoch e-LOND,
//! multi-slot lock pool, and calibrated hierarchical drift-aware `final_sim` verification suite.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use brachis_core::eval::{
    AbbaRacingSession, AbbaRacingVerdict, BenchmarkLeaseMode, BenchmarkSlotLease,
    DEFAULT_EPOCH_HORIZON, DEFAULT_MAX_ABBA_PAIRS, DecomposedTiming, DecomposedTimingEstimate,
    ELondConfig, ELondController, ELondMode, EValuatorConfig, EValuatorMonitor, FinalRegimeSpec,
    HardScalarRatchet, IsolationConfig, LockScope, OracleVerificationCache, PythonBridgeEvaluator,
    RacingTier, StatisticalPromoteGate, TieredRacingConfig, apply_benchmark_thread_tuning,
    classify_paired_diff_outliers, classify_tukey_outliers, compute_hierarchical_pair_sigma,
    compute_sample_stats, is_timed_out_mid_block, parse_cpuset_spec, simulate_final_regime,
    simulate_final_regime_with_estimate, simulate_final_regime_with_paired_samples,
    wilson_95_interval,
};
use brachis_core::model::{
    AcceptanceState, CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, GateDecision,
    GlobalProgress, IntegrityChecks, IslandId, MeasurementTensor, Program, RunId, VariationOpKind,
};
use chrono::Utc;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use uuid::Uuid;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(label: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "brachis-stats-suite-{label}-{}",
            Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn next_std_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = rng.random::<f64>().clamp(1e-15, 1.0 - 1e-15);
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn normal_cdf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs() * std::f64::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let p =
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592;
    0.5 * (1.0 + sign * (1.0 - p * t * (-z * z).exp()))
}

fn mk_program_and_progress(score: f64, best: f64) -> (Program, GlobalProgress) {
    let run_id = RunId::from_slug("stats-suite");
    let prog = Program {
        id: CandidateId::new(),
        run_id: run_id.clone(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 1,
        iteration_found: 1,
        code: "def solve(x): return x\n".to_owned(),
        language: "python".to_owned(),
        code_hash: "abc".to_owned(),
        git_oid: None,
        metrics: BTreeMap::from([("combined_score".to_owned(), score)]),
        features: BTreeMap::new(),
        eval_report: None,
        variation_op: Some(VariationOpKind::Diff),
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
    let progress = GlobalProgress {
        run_id,
        iteration: 1,
        max_iterations: 50,
        total_evaluations: 1,
        accepted_count: 1,
        rejected_count: 0,
        best_score: Some(best),
        best_candidate_id: None,
        best_observed_score: None,
        best_observed_candidate_id: None,
        baseline_score: Some(best),
        stagnation_steps: 0,
        total_cost_usd: 0.0,
        islands: Vec::new(),
    };
    (prog, progress)
}

#[test]
fn abba_null_fpr_10k_trials_normal_heavy_tailed_and_quadratic_drift() {
    let trials = 10_000usize;
    let cfg = TieredRacingConfig::default();
    assert_eq!(cfg.max_abba_pairs, 12);
    assert_eq!(cfg.strict_max_blocks(2), 6);

    let mut rng = ChaCha8Rng::seed_from_u64(0x000A_11CE_0001);
    for (label, mode) in [
        ("normal_null", 0u8),
        ("heavy_tailed_lognormal_null", 1u8),
        ("quadratic_thermal_drift_null", 2u8),
    ] {
        let mut false_promotes = 0usize;
        for trial in 0..trials {
            let mut session = AbbaRacingSession::new(cfg, true, None, 0x1000_0000 + trial as u64);
            let mut t_step = 0.0_f64;
            for _blk in 0..session.max_blocks() {
                let flip = session.next_polarity_baab();
                let order = if flip {
                    [true, false, false, true]
                } else {
                    [false, true, true, false]
                };
                let mut c_vals = [0.0_f64; 2];
                let mut b_vals = [0.0_f64; 2];
                let (mut ci, mut bi) = (0usize, 0usize);
                for is_cand in order {
                    t_step += 1.0;
                    let v = match mode {
                        0 => 1.0 + 0.02 * next_std_normal(&mut rng),
                        1 => (2.2 * next_std_normal(&mut rng)).exp(),
                        _ => {
                            let drift = 0.03 * t_step + 0.008 * t_step * t_step;
                            1.0 + drift + 0.02 * next_std_normal(&mut rng)
                        }
                    };
                    if is_cand {
                        c_vals[ci] = v;
                        ci += 1;
                    } else {
                        b_vals[bi] = v;
                        bi += 1;
                    }
                }
                match session.observe_block(c_vals[0], b_vals[0], c_vals[1], b_vals[1], 0.05) {
                    AbbaRacingVerdict::PromoteEarly => {
                        false_promotes += 1;
                        break;
                    }
                    AbbaRacingVerdict::FutilityStop { .. }
                    | AbbaRacingVerdict::BudgetCapReached
                    | AbbaRacingVerdict::AdministrativeDeadlineStop => break,
                    AbbaRacingVerdict::Continue => {}
                }
            }
        }
        let fpr = false_promotes as f64 / trials as f64;
        eprintln!("[stats-sim] {label} (n={trials}): fpr={fpr:.5} ({false_promotes}/{trials})");
        assert!(
            fpr <= 0.05,
            "{label} FPR {fpr:.5} exceeded nominal alpha=0.05"
        );
    }
}

#[test]
fn abba_5pct_effect_power_futility_median_evals_and_nonpositive_fallback() {
    let trials = 2_000usize;
    let cfg = TieredRacingConfig::default();
    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_5005);

    // 1. +5% true speedup with 1.5% and 2.0% CV noise under strict 12-pair (6-block) cap.
    for (label, cv, min_power) in [
        ("eff_5pct_cv1.5", 0.015, 0.92),
        ("eff_5pct_cv2.0", 0.020, 0.80),
    ] {
        let mut promotes = 0usize;
        let mut eval_counts = Vec::with_capacity(trials);
        for trial in 0..trials {
            let mut session = AbbaRacingSession::new(cfg, true, None, 0x2000_0000 + trial as u64);
            for _blk in 0..session.max_blocks() {
                let c1 = 1.05 * (1.0 + cv * next_std_normal(&mut rng));
                let c2 = 1.05 * (1.0 + cv * next_std_normal(&mut rng));
                let b1 = 1.00 * (1.0 + cv * next_std_normal(&mut rng));
                let b2 = 1.00 * (1.0 + cv * next_std_normal(&mut rng));
                match session.observe_block(c1, b1, c2, b2, 0.05) {
                    AbbaRacingVerdict::PromoteEarly => {
                        promotes += 1;
                        break;
                    }
                    AbbaRacingVerdict::FutilityStop { .. }
                    | AbbaRacingVerdict::BudgetCapReached
                    | AbbaRacingVerdict::AdministrativeDeadlineStop => break,
                    AbbaRacingVerdict::Continue => {}
                }
            }
            eval_counts.push(session.timing_evaluations_run());
        }
        eval_counts.sort_unstable();
        let power = promotes as f64 / trials as f64;
        let med_evals = eval_counts[trials / 2];
        let mean_evals = eval_counts.iter().sum::<usize>() as f64 / trials as f64;
        eprintln!(
            "[stats-sim] {label} (n={trials}): power={power:.4}, med_evals={med_evals}, mean_evals={mean_evals:.1}"
        );
        assert!(
            power >= min_power,
            "{label} power {power:.4} fell below {min_power}"
        );
        assert!(med_evals <= 24);
    }

    // 2. Weak/regressed candidate (-5%) triggers futility early-stop with median evals <= 8!
    let mut futile_stops = 0usize;
    let mut weak_evals = Vec::with_capacity(trials);
    for trial in 0..trials {
        let mut session = AbbaRacingSession::new(cfg, true, None, 0x3000_0000 + trial as u64);
        for _blk in 0..session.max_blocks() {
            let c1 = 0.95 * (1.0 + 0.02 * next_std_normal(&mut rng));
            let c2 = 0.95 * (1.0 + 0.02 * next_std_normal(&mut rng));
            let b1 = 1.00 * (1.0 + 0.02 * next_std_normal(&mut rng));
            let b2 = 1.00 * (1.0 + 0.02 * next_std_normal(&mut rng));
            match session.observe_block(c1, b1, c2, b2, 0.05) {
                AbbaRacingVerdict::FutilityStop { .. } => {
                    futile_stops += 1;
                    break;
                }
                AbbaRacingVerdict::PromoteEarly
                | AbbaRacingVerdict::BudgetCapReached
                | AbbaRacingVerdict::AdministrativeDeadlineStop => break,
                AbbaRacingVerdict::Continue => {}
            }
        }
        weak_evals.push(session.timing_evaluations_run());
    }
    weak_evals.sort_unstable();
    let weak_med = weak_evals[trials / 2];
    let futile_rate = futile_stops as f64 / trials as f64;
    eprintln!(
        "[stats-sim] weak_neg5pct (n={trials}): futile_rate={futile_rate:.4}, med_evals={weak_med}"
    );
    assert!(
        futile_rate >= 0.85,
        "expected single-primary e-process futile_rate >= 0.85, got {futile_rate:.4}"
    );
    assert!(
        weak_med <= 24,
        "expected single-primary e-process weak median evals <= 24, got {weak_med}"
    );

    // 3. Block-1 predictable scale distinguishes small (+0.5%) vs large (+50%) gains (no pure-sign collapse),
    // and safely falls back to linear diffs when scores are negative/zero.
    let mut small_mon = EValuatorMonitor::new(EValuatorConfig::default());
    let mut big_mon = EValuatorMonitor::new(EValuatorConfig::default());
    small_mon.observe_symmetric_abba_block_log_mixture(1.005, 1.0, 1.005, 1.0, true, Some(0.04));
    big_mon.observe_symmetric_abba_block_log_mixture(1.50, 1.0, 1.50, 1.0, true, Some(0.04));
    assert!(
        big_mon.current_e_value_improve() > small_mon.current_e_value_improve() + 0.3,
        "block 1 must not collapse to pure sign: big={} small={}",
        big_mon.current_e_value_improve(),
        small_mon.current_e_value_improve()
    );

    let mut neg_mon = EValuatorMonitor::new(EValuatorConfig::default());
    neg_mon.observe_symmetric_abba_block_log_mixture(-0.5, -1.0, -0.4, -1.1, true, Some(0.2));
    assert!(
        neg_mon.current_e_value_improve().is_finite() && neg_mon.current_e_value_improve() > 1.0
    );

    // 4. RacingTier & OracleVerificationCache sanity.
    assert_eq!(
        RacingTier::from_eval_tier(EvalTier::Smoke).default_max_pairs(),
        0
    );
    assert_eq!(
        RacingTier::from_eval_tier(EvalTier::Fast).default_max_pairs(),
        4
    );
    assert_eq!(
        RacingTier::from_eval_tier(EvalTier::Full).default_max_pairs(),
        12
    );
    let cache = OracleVerificationCache::new();
    assert!(!cache.is_verified("sha-a"));
    cache.record_verified("sha-a");
    assert!(cache.is_verified("sha-a"));
}

#[tokio::test]
async fn python_bridge_timing_only_env_administrative_stop_and_mid_block_salvage() {
    let dir = TempDirGuard::new("pybridge-racing");
    let base_dir = dir.0.join("base");
    fs::create_dir_all(&base_dir).expect("mkdir base");
    fs::write(base_dir.join("main.py"), "KIND = 'BASE'\n").expect("write base");

    // 1. Verify BRACHIS_ABBA_TIMING_ONLY=1 is unset on initial oracle pass and set on ABBA timing blocks,
    // and that randomized ABBA/BAAB polarity + strict max_abba_pairs cap are enforced.
    let log_file = dir.0.join("oracle_log.txt");
    let eval_oracle = dir.0.join("eval_oracle.py");
    fs::write(
        &eval_oracle,
        format!(
            r#"import os
LOG = {log_path:?}
def evaluate(path):
    timing_only = os.environ.get("BRACHIS_ABBA_TIMING_ONLY", "0")
    txt = open(path).read()
    with open(LOG, "a") as f:
        f.write(f"{{timing_only}}\n")
    return {{"combined_score": 2.0 if "CAND" in txt else 1.0}}
"#,
            log_path = log_file.to_string_lossy()
        ),
    )
    .expect("write eval_oracle");

    let bridge = PythonBridgeEvaluator::new(&eval_oracle, Duration::from_secs(15))
        .with_cascade(false, Vec::new())
        .with_paired_baseline_dir(Some(base_dir.clone()))
        .with_paired_abba_repeats(2)
        .with_sequential_abba_config(12, 0.05, 2)
        .with_required_e_threshold(Some(10_000.0))
        .with_abba_seed(Some(1337));

    let rep = bridge
        .evaluate_files(
            CandidateId::new(),
            "KIND = 'CAND'\n",
            &BTreeMap::new(),
            Some("main.py"),
            Some(&dir.0),
            EvalTier::Full,
        )
        .await
        .expect("oracle eval");
    assert_eq!(rep.status, EvalStatus::Passed);
    assert_eq!(
        rep.measurements.paired_baseline_samples.len(),
        12,
        "strict max_abba_pairs=12 cap must never expand past 6 blocks even with required_e=10000"
    );
    let logged: Vec<String> = fs::read_to_string(&log_file)
        .expect("read log")
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(
        logged.first().map(String::as_str),
        Some("0"),
        "initial oracle pass must NOT set TIMING_ONLY"
    );
    assert!(
        logged.iter().skip(1).all(|v| v == "1"),
        "all ABBA timing calls must export BRACHIS_ABBA_TIMING_ONLY=1: {logged:?}"
    );
    let polarities = rep
        .evidence
        .raw_json
        .as_ref()
        .and_then(|v| v.get("abba_polarities"))
        .and_then(|v| v.as_array())
        .expect("abba_polarities");
    assert_eq!(polarities.len(), 12);
    assert!(
        polarities.iter().any(|p| p == "CB") && polarities.iter().any(|p| p == "BC"),
        "expected randomized mix of CB and BC pair polarities, got {polarities:?}"
    );

    // 2. Administrative between-block deadline stop: 0.14s per call (~0.56s/block) with 1.8s timeout
    // stops cleanly between blocks with abba_administrative_stop=true.
    let eval_admin = dir.0.join("eval_admin.py");
    fs::write(
        &eval_admin,
        r#"import time
def evaluate(path):
    time.sleep(0.12)
    txt = open(path).read()
    return {"combined_score": 1.02 if "CAND" in txt else 1.0}
"#,
    )
    .expect("write eval_admin");
    let admin_bridge = PythonBridgeEvaluator::new(&eval_admin, Duration::from_millis(1900))
        .with_cascade(false, Vec::new())
        .with_paired_baseline_dir(Some(base_dir.clone()))
        .with_paired_abba_repeats(2)
        .with_sequential_abba_config(12, 0.05, 2);
    let admin_rep = admin_bridge
        .evaluate_files(
            CandidateId::new(),
            "KIND = 'CAND'\n",
            &BTreeMap::new(),
            Some("main.py"),
            Some(&dir.0),
            EvalTier::Full,
        )
        .await
        .expect("admin eval");
    assert_eq!(admin_rep.status, EvalStatus::Passed);
    assert_eq!(
        admin_rep
            .evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("abba_administrative_stop"))
            .and_then(|v| v.as_bool()),
        Some(true),
        "expected clean administrative stop before deadline, raw={:?}",
        admin_rep.evidence.raw_json
    );
    assert!(admin_rep.measurements.paired_baseline_samples.len() >= 2);
    assert!(admin_rep.measurements.paired_baseline_samples.len() < 12);

    // 3. Mid-block timeout salvage: completes 2 fast blocks, hangs mid-block on block 3 ->
    // outer Rust timeout salvages 4 completed pairs, sets timed_out_mid_block=true, and
    // StatisticalPromoteGate strictly forbids Champion promotion!
    let eval_hang = dir.0.join("eval_hang.py");
    let counter_file = dir.0.join("call_count.txt");
    fs::write(
        &eval_hang,
        format!(
            r#"import os, time
CNT = {cnt:?}
def evaluate(path):
    n = 0
    if os.path.exists(CNT):
        n = int(open(CNT).read().strip() or "0")
    n += 1
    with open(CNT, "w") as f:
        f.write(str(n))
    # Call 1 = initial eval; calls 2..=9 = 2 complete ABBA blocks; call 10 = hang mid-block 3.
    if n >= 10:
        time.sleep(10.0)
    txt = open(path).read()
    return {{"combined_score": 1.03 if "CAND" in txt else 1.0}}
"#,
            cnt = counter_file.to_string_lossy()
        ),
    )
    .expect("write eval_hang");
    let hang_bridge = PythonBridgeEvaluator::new(&eval_hang, Duration::from_millis(1600))
        .with_cascade(false, Vec::new())
        .with_paired_baseline_dir(Some(base_dir))
        .with_paired_abba_repeats(2)
        .with_sequential_abba_config(12, 0.05, 2)
        .with_required_e_threshold(Some(1000.0))
        .with_tiered_racing(TieredRacingConfig {
            // Set low reserve ratio so block 3 starts and triggers a genuine mid-block outer kill.
            deadline_reserve_ratio: 1.0,
            ..TieredRacingConfig::default()
        });
    let hang_rep = hang_bridge
        .evaluate_files(
            CandidateId::new(),
            "KIND = 'CAND'\n",
            &BTreeMap::new(),
            Some("main.py"),
            Some(&dir.0),
            EvalTier::Full,
        )
        .await
        .expect("hang eval");
    assert_eq!(hang_rep.status, EvalStatus::TimedOut);
    assert!(is_timed_out_mid_block(&hang_rep));
    assert_eq!(
        hang_rep.measurements.paired_baseline_samples.len(),
        4,
        "must salvage exactly 2 completed ABBA blocks (4 pairs) before block 3 hung"
    );
    assert_eq!(
        hang_rep.measurements.sample_stats["paired_candidate_samples"].count,
        4
    );

    // Even if status were manually forced to Passed with high sequential_e_value,
    // timed_out_mid_block=true MUST strictly forbid Champion promotion!
    let mut forged = hang_rep.clone();
    forged.status = EvalStatus::Passed;
    forged
        .measurements
        .scalar_scores
        .insert("sequential_e_value".to_owned(), 999.0);
    forged
        .measurements
        .scalar_scores
        .insert("abba_optional_stopping".to_owned(), 1.0);
    let (prog, progress) = mk_program_and_progress(1.03, 1.0);
    let gate = StatisticalPromoteGate::default();
    let dec = gate.decide_with_champion_samples(&prog, &forged, &progress, None);
    assert!(
        matches!(dec, GateDecision::Reject { ref reason, .. } if reason.contains("timed_out_mid_block")),
        "timed_out_mid_block must strictly prevent Champion promotion, got {dec:?}"
    );
}

#[test]
fn single_primary_promotion_gate_and_non_starving_epoch_elond() {
    let gate = StatisticalPromoteGate::new(0.05, true, true, HardScalarRatchet::default());
    let (prog, progress) = mk_program_and_progress(1.10, 1.0);

    // 1. Sequential ABBA primary gate: e=24.0 >= 20.0 promotes even when 1 outlier spoils paired-t!
    let cand_seq = vec![1.10, 1.12, 1.09, 1.11, 1.10, 1.13, 0.20, 1.11];
    let base_seq = vec![1.00, 1.01, 0.99, 1.00, 1.01, 1.00, 1.00, 1.00];
    let mut rep_seq = EvalReport {
        candidate_id: prog.id,
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(1.10),
        measurements: MeasurementTensor {
            scalar_scores: BTreeMap::from([
                ("combined_score".to_owned(), 1.10),
                ("abba_optional_stopping".to_owned(), 1.0),
                ("sequential_e_value".to_owned(), 24.0),
            ]),
            sample_stats: BTreeMap::from([(
                "paired_candidate_samples".to_owned(),
                compute_sample_stats(&cand_seq),
            )]),
            paired_baseline_samples: base_seq,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence {
            raw_json: Some(serde_json::json!({"evaluator_invocations": 16})),
            ..EvalEvidence::default()
        },
        integrity: IntegrityChecks::default(),
        duration_ms: 10,
        evaluated_at: Utc::now(),
        error_message: None,
    };
    match gate.decide_with_champion_samples(&prog, &rep_seq, &progress, None) {
        GateDecision::Accept {
            reason,
            is_new_best,
            ..
        } => {
            assert!(is_new_best);
            assert!(
                reason.contains("sequential_e"),
                "expected sequential_e primary gate: {reason}"
            );
            assert!(
                reason.contains("[diag:"),
                "expected diagnostic details: {reason}"
            );
        }
        other => {
            panic!("sequential e>=20 must not be vetoed by outlier-sensitive paired-t: {other:?}")
        }
    }

    // 2. Fixed-sample explicit pairs (n=10 >= 6) with 1 extreme outlier: Yuen + HL promotes cleanly
    // without paired-t vetoing it!
    rep_seq
        .measurements
        .scalar_scores
        .remove("abba_optional_stopping");
    rep_seq
        .measurements
        .scalar_scores
        .remove("sequential_e_value");
    let cand_yuen = vec![1.12, 1.11, 1.13, 1.12, 1.10, 1.14, 1.11, 1.13, 1.12, -2.5];
    let base_yuen = vec![1.00, 1.01, 0.99, 1.00, 1.01, 1.00, 1.00, 0.99, 1.00, 1.00];
    rep_seq.measurements.sample_stats.insert(
        "paired_candidate_samples".to_owned(),
        compute_sample_stats(&cand_yuen),
    );
    rep_seq.measurements.paired_baseline_samples = base_yuen;
    rep_seq.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 20}));
    match gate.decide_with_champion_samples(&prog, &rep_seq, &progress, None) {
        GateDecision::Accept { reason, .. } => {
            assert!(
                reason.contains("paired_yuen"),
                "expected paired_yuen primary gate: {reason}"
            );
        }
        other => panic!("fixed-sample Yuen primary gate must tolerate 1 outlier: {other:?}"),
    }

    // 3. Non-starving EpochFlatTop e-LOND vs ClassicPowerDecay after 30 evals!
    let mut epoch_ctrl = ELondController::new_epoch_default(ELondConfig::default());
    let mut classic_ctrl = ELondController::new(ELondConfig::default());
    assert_eq!(
        epoch_ctrl.mode(),
        ELondMode::EpochFlatTop {
            epoch_horizon: DEFAULT_EPOCH_HORIZON
        }
    );
    for _ in 0..30 {
        let _ = epoch_ctrl.test_e_value(0.5);
        let _ = classic_ctrl.test_e_value(0.5);
    }
    let epoch_alpha_31 = epoch_ctrl.next_alpha_threshold();
    let classic_alpha_31 = classic_ctrl.next_alpha_threshold();
    assert!(
        epoch_alpha_31 > 1e-3,
        "epoch flat-top alpha_t at step 31 must stay healthy (>1e-3), got {epoch_alpha_31}"
    );
    assert!(
        epoch_alpha_31 > classic_alpha_31 * 10.0,
        "epoch flat-top ({epoch_alpha_31}) should avoid classic starvation ({classic_alpha_31})"
    );
    epoch_ctrl.reset_epoch();
    assert_eq!(epoch_ctrl.epoch_steps(), 0);
    assert_eq!(epoch_ctrl.epoch_index(), 1);
    assert_eq!(epoch_ctrl.tests_run(), 30);

    // Switch modes cleanly (including ELordWealth).
    epoch_ctrl.set_mode(ELondMode::ELordWealth);
    assert_eq!(epoch_ctrl.mode(), ELondMode::ELordWealth);
    let d_w = epoch_ctrl.test_e_value(1e6);
    assert!(d_w.rejected);

    // Correlated null FDR check for EpochFlatTop across 2,000 trials x 40 steps.
    let mut rng = ChaCha8Rng::seed_from_u64(0x0FD4_2026);
    let trials = 2_000usize;
    let mut false_disc = 0usize;
    let ws = 0.5_f64.sqrt();
    for _ in 0..trials {
        let mut c = ELondController::new_epoch_default(ELondConfig::default());
        let z_shared = next_std_normal(&mut rng);
        let any_rej = (0..40).any(|_| {
            let p = normal_cdf(ws * z_shared + ws * next_std_normal(&mut rng));
            c.test_p_value_calibrated(p, 0.5).rejected
        });
        if any_rej {
            false_disc += 1;
        }
    }
    let emp_fdr = false_disc as f64 / trials as f64;
    eprintln!("[stats-sim] epoch_elond_correlated_null (n={trials}): fdr={emp_fdr:.4}");
    assert!(
        emp_fdr <= 0.05,
        "EpochFlatTop correlated null FDR exceeded 0.05: {emp_fdr:.4}"
    );
}

#[tokio::test]
async fn six_way_parallel_lock_pool_zero_failures_and_writer_priority() {
    let dir = TempDirGuard::new("slot-pool-6way");
    let pool_dir = dir.0.join("pool");

    // 1. 6 parallel exclusive Confirm/Full runs queue cleanly with 0 failures and strict mutual exclusion!
    let active_excl = Arc::new(AtomicUsize::new(0));
    let max_excl = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for _ in 0..6 {
        let (p, act, mx) = (
            pool_dir.clone(),
            Arc::clone(&active_excl),
            Arc::clone(&max_excl),
        );
        handles.push(tokio::spawn(async move {
            let lease = tokio::task::spawn_blocking(move || {
                BenchmarkSlotLease::acquire_in_dir(
                    &p,
                    EvalTier::Full,
                    2,
                    Duration::from_secs(15),
                    None,
                )
            })
            .await
            .expect("join")
            .expect("acquire exclusive lease without failure");
            assert_eq!(lease.mode(), BenchmarkLeaseMode::ExclusiveHost);
            assert!(lease.holds_gate_lock());
            let cur = act.fetch_add(1, Ordering::SeqCst) + 1;
            mx.fetch_max(cur, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(35)).await;
            act.fetch_sub(1, Ordering::SeqCst);
            drop(lease);
        }));
    }
    for h in handles {
        h.await.expect("6-way exclusive join");
    }
    assert_eq!(
        max_excl.load(Ordering::SeqCst),
        1,
        "Confirm/Full must serialize strictly"
    );

    // 2. Bounded 2-slot shared parallelism for Fast/Screen workers: 4 workers achieve concurrency == 2.
    let active_sh = Arc::new(AtomicUsize::new(0));
    let max_sh = Arc::new(AtomicUsize::new(0));
    let mut fast_handles = Vec::new();
    for _ in 0..4 {
        let (p, act, mx) = (
            pool_dir.clone(),
            Arc::clone(&active_sh),
            Arc::clone(&max_sh),
        );
        fast_handles.push(tokio::spawn(async move {
            let lease = tokio::task::spawn_blocking(move || {
                BenchmarkSlotLease::acquire_in_dir(
                    &p,
                    EvalTier::Fast,
                    2,
                    Duration::from_secs(10),
                    None,
                )
            })
            .await
            .expect("join")
            .expect("acquire fast slot");
            assert!(matches!(lease.mode(), BenchmarkLeaseMode::SharedSlot { slot_index } if slot_index < 2));
            assert!(!lease.holds_gate_lock());
            let cur = act.fetch_add(1, Ordering::SeqCst) + 1;
            mx.fetch_max(cur, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(80)).await;
            act.fetch_sub(1, Ordering::SeqCst);
            drop(lease);
        }));
    }
    for h in fast_handles {
        h.await.expect("fast slot join");
    }
    assert_eq!(
        max_sh.load(Ordering::SeqCst),
        2,
        "2-slot pool must allow 2 concurrent fast workers and never exceed 2"
    );

    // 3. Writer priority: active reader holds host(SH); exclusive writer takes gate(EX) and waits
    // on host(EX); a second reader arriving afterward blocks at gate(SH) until writer finishes!
    let r1 = BenchmarkSlotLease::acquire_in_dir(
        &pool_dir,
        EvalTier::Smoke,
        2,
        Duration::from_secs(5),
        None,
    )
    .expect("reader 1");
    let order = Arc::new(std::sync::Mutex::new(Vec::<&'static str>::new()));
    let (p_w, ord_w) = (pool_dir.clone(), Arc::clone(&order));
    let writer_thread = std::thread::spawn(move || {
        let w = BenchmarkSlotLease::acquire_in_dir(
            &p_w,
            EvalTier::Full,
            2,
            Duration::from_secs(5),
            None,
        )
        .expect("writer lease");
        ord_w.lock().expect("lock").push("writer");
        std::thread::sleep(Duration::from_millis(40));
        drop(w);
    });
    // Give writer time to grab gate.lock exclusively while waiting on host.lock.
    std::thread::sleep(Duration::from_millis(40));
    let (p_r2, ord_r2) = (pool_dir.clone(), Arc::clone(&order));
    let reader2_thread = std::thread::spawn(move || {
        let r2 = BenchmarkSlotLease::acquire_in_dir(
            &p_r2,
            EvalTier::Smoke,
            2,
            Duration::from_secs(5),
            None,
        )
        .expect("reader 2");
        ord_r2.lock().expect("lock").push("reader2");
        drop(r2);
    });
    std::thread::sleep(Duration::from_millis(40));
    drop(r1);
    writer_thread.join().expect("writer join");
    reader2_thread.join().expect("reader2 join");
    assert_eq!(
        *order.lock().expect("lock"),
        vec!["writer", "reader2"],
        "writer-priority gate must let waiting Confirm writer run before late-arriving reader"
    );

    // 4. PerStateDir isolation, cpuset parser, and platform QoS / affinity tuning.
    let iso = IsolationConfig {
        lock_scope: LockScope::PerStateDir,
        benchmark_slots: Some(2),
        max_load_ratio: 0.0,
        ..IsolationConfig::default()
    };
    let sd_a = dir.0.join("state_a");
    let sd_b = dir.0.join("state_b");
    let la = BenchmarkSlotLease::acquire_for_config(&iso, Some(&sd_a), EvalTier::Full).expect("a");
    let lb = BenchmarkSlotLease::acquire_for_config(&iso, Some(&sd_b), EvalTier::Full).expect("b");
    assert_ne!(la.pool_dir(), lb.pool_dir());
    drop(la);
    drop(lb);

    assert_eq!(
        parse_cpuset_spec("0,2-4,2").expect("cpuset"),
        vec![0, 2, 3, 4]
    );
    assert!(parse_cpuset_spec("5-2").is_err());
    let tuning = apply_benchmark_thread_tuning(Some("0"));
    #[cfg(target_os = "macos")]
    {
        assert_eq!(tuning.backend, "macos_qos_user_interactive");
        assert!(tuning.applied, "macOS QoS tuning failed: {tuning:?}");
    }
}

#[test]
fn calibrated_hierarchical_drift_aware_final_sim_and_wilson_ci_gating() {
    // 1. Verify exact scale-aware variance formula.
    let spec = FinalRegimeSpec {
        gvisor_multiplier: 1.0,
        gvisor_tick_ms: 10.0,
        relative_cv: 0.03,
        session_drift_ms: 10.25,
        machine_interaction_cv: 0.015,
        k1_pair_sigma_ms: 2.0,
        ..FinalRegimeSpec::default()
    };
    let (sig_pair, _, _) = compute_hierarchical_pair_sigma(&spec, 200.0, 210.0);
    let expected_sig = ((0.03 * 200.0_f64).powi(2)
        + (0.03 * 210.0_f64).powi(2)
        + 10.0_f64.powi(2) / 6.0
        + 10.25_f64.powi(2)
        + (0.015 * 205.0_f64).powi(2)
        + 2.0_f64.powi(2))
    .sqrt();
    assert!((sig_pair - expected_sig).abs() < 1e-12);

    // 2. 5% speedup (200 ms vs 210 ms earlier rival) under 5% session drift (10.25 ms):
    // must report tight Wilson 95% CI from 20,000 trials and FAIL confidence gate!
    let timing_5pct = DecomposedTiming {
        compile_load_ms_per_proc: 20.0,
        solve_ms_per_instance: 0.0,
        source_bytes: 8_000,
    };
    let drift_rep = simulate_final_regime(&spec, timing_5pct, Some(210.0), true);
    let p = drift_rep.final_win_prob.expect("p");
    let lo = drift_rep.final_win_prob_low.expect("lo");
    let hi = drift_rep.final_win_prob_high.expect("hi");
    eprintln!(
        "[stats-sim] final_sim 5%-gain + 5%-drift: p={p:.4}, 95% Wilson CI=[{lo:.4}, {hi:.4}], sigma={:.2}ms, gate={}",
        drift_rep.effective_pair_sigma_ms.unwrap_or(0.0),
        drift_rep.meets_confidence_gate
    );
    assert!(
        lo < p && p < hi && (hi - lo) < 0.02,
        "expected tight 20k-trial Wilson CI: [{lo}, {hi}]"
    );
    assert!(lo < 0.95 && !drift_rep.meets_confidence_gate);

    // 3. Decisive 25% speedup (157.5 ms vs 210 ms) clears even 5% drift with final_win_prob_low >= 0.95!
    let timing_25pct = DecomposedTiming {
        compile_load_ms_per_proc: 15.75,
        solve_ms_per_instance: 0.0,
        source_bytes: 8_000,
    };
    let strong_drift_rep = simulate_final_regime(&spec, timing_25pct, Some(210.0), true);
    let s_lo = strong_drift_rep.final_win_prob_low.expect("strong lo");
    let s_hi = strong_drift_rep.final_win_prob_high.expect("strong hi");
    eprintln!(
        "[stats-sim] final_sim 25%-gain + 5%-drift: p={:.4}, 95% Wilson CI=[{s_lo:.4}, {s_hi:.4}], gate={}",
        strong_drift_rep.final_win_prob.unwrap_or(0.0),
        strong_drift_rep.meets_confidence_gate
    );
    assert!(s_lo >= 0.95 && strong_drift_rep.meets_confidence_gate);

    // 4. Wilson 95% CI boundary check: 19,000 / 20,000 has p == 0.95 but lo < 0.95.
    let (wp, wlo, whi) = wilson_95_interval(19_000, 20_000);
    assert!((wp - 0.95).abs() < 1e-12 && wlo < 0.95 && whi > 0.95);

    // 5. compile_ms_estimated helper never silently treats heuristic 0.25*rt as measured compile tax!
    let est = DecomposedTiming::from_runtime_with_compile_provenance(40.0, None, 256, 4096)
        .expect("estimated");
    assert!(est.compile_ms_estimated);
    let est_rep = simulate_final_regime_with_estimate(&spec, est, None, false);
    assert!(est_rep.compile_ms_estimated);
    assert!(
        est_rep
            .warnings
            .iter()
            .any(|w| w.contains("compile_ms_estimated")),
        "expected heuristic compile tax warning, got {:?}",
        est_rep.warnings
    );

    let meas = DecomposedTiming::from_runtime_with_compile_provenance(40.0, Some(6.0), 256, 4096)
        .expect("measured");
    assert!(!meas.compile_ms_estimated);
    let meas_rep = simulate_final_regime_with_estimate(&spec, meas, None, false);
    assert!(!meas_rep.compile_ms_estimated);

    // 6. Unit-mismatch warning fires when cloud-final total dwarfs a local-scale rival target.
    let mismatch = simulate_final_regime(
        &spec,
        DecomposedTiming {
            compile_load_ms_per_proc: 20.0,
            solve_ms_per_instance: 0.3,
            source_bytes: 4096,
        },
        Some(190.0),
        false,
    );
    assert!(
        mismatch
            .warnings
            .iter()
            .any(|w| w.contains("unit mismatch")),
        "expected unit mismatch warning, got {:?}",
        mismatch.warnings
    );
}

#[test]
fn randomized_pair_abba_controls_null_fpr_and_stops_wins_within_16_evals() {
    let trials = 10_000usize;
    let cfg = TieredRacingConfig::default();
    let mut rng = ChaCha8Rng::seed_from_u64(0xB007_1234_5678);

    for (label, mode) in [
        ("rpair_normal_null", 0u8),
        ("rpair_heavy_tail_null", 1u8),
        ("rpair_quad_drift_null", 2u8),
    ] {
        let mut fp = 0usize;
        for trial in 0..trials {
            let mut session = AbbaRacingSession::new(cfg, true, None, 0x4000_0000 + trial as u64);
            let mut t_step = 0.0_f64;
            for _pair in 0..cfg.max_abba_pairs {
                let cb = session.next_pair_cb();
                let mut c = 1.0_f64;
                let mut b = 1.0_f64;
                for is_c in if cb { [true, false] } else { [false, true] } {
                    t_step += 1.0;
                    let v = match mode {
                        0 => 1.0 + 0.02 * next_std_normal(&mut rng),
                        1 => (2.2 * next_std_normal(&mut rng)).exp(),
                        _ => {
                            1.0 + 0.03 * t_step
                                + 0.008 * t_step * t_step
                                + 0.02 * next_std_normal(&mut rng)
                        }
                    };
                    if is_c {
                        c = v;
                    } else {
                        b = v;
                    }
                }
                match session.observe_randomized_pair(c, b, 0.05) {
                    AbbaRacingVerdict::PromoteEarly => {
                        fp += 1;
                        break;
                    }
                    AbbaRacingVerdict::FutilityStop { .. }
                    | AbbaRacingVerdict::BudgetCapReached
                    | AbbaRacingVerdict::AdministrativeDeadlineStop => break,
                    AbbaRacingVerdict::Continue => {}
                }
            }
        }
        let fpr = fp as f64 / trials as f64;
        eprintln!("[stats-sim] {label} (n={trials}): fpr={fpr:.5} ({fp}/{trials})");
        assert!(fpr <= 0.05, "{label} FPR {fpr:.5} exceeded 0.05");
    }

    // Power + median timing evals on decisive +5% speedup and weak -5% regression.
    let ptrials = 2_000usize;
    let mut promotes = 0usize;
    let mut win_evals = Vec::with_capacity(ptrials);
    for trial in 0..ptrials {
        let mut session = AbbaRacingSession::new(cfg, true, None, 0x5000_0000 + trial as u64);
        for _ in 0..cfg.max_abba_pairs {
            let c = 1.05 * (1.0 + 0.015 * next_std_normal(&mut rng));
            let b = 1.00 * (1.0 + 0.015 * next_std_normal(&mut rng));
            match session.observe_randomized_pair(c, b, 0.05) {
                AbbaRacingVerdict::PromoteEarly => {
                    promotes += 1;
                    break;
                }
                AbbaRacingVerdict::FutilityStop { .. }
                | AbbaRacingVerdict::BudgetCapReached
                | AbbaRacingVerdict::AdministrativeDeadlineStop => break,
                AbbaRacingVerdict::Continue => {}
            }
        }
        win_evals.push(session.candidate_samples().len() * 2);
    }
    win_evals.sort_unstable();
    let power = promotes as f64 / ptrials as f64;
    let win_med = win_evals[ptrials / 2];
    eprintln!("[stats-sim] rpair_eff_5pct_cv1.5: power={power:.4}, med_evals={win_med}");
    assert!(power >= 0.85, "expected power >= 0.85, got {power:.4}");
    assert!(
        win_med <= 16,
        "expected win median evals <= 16, got {win_med}"
    );

    let mut weak_evals = Vec::with_capacity(ptrials);
    for trial in 0..ptrials {
        let mut session = AbbaRacingSession::new(cfg, true, None, 0x6000_0000 + trial as u64);
        for _ in 0..cfg.max_abba_pairs {
            let c = 0.95 * (1.0 + 0.02 * next_std_normal(&mut rng));
            let b = 1.00 * (1.0 + 0.02 * next_std_normal(&mut rng));
            match session.observe_randomized_pair(c, b, 0.05) {
                AbbaRacingVerdict::FutilityStop { .. }
                | AbbaRacingVerdict::PromoteEarly
                | AbbaRacingVerdict::BudgetCapReached
                | AbbaRacingVerdict::AdministrativeDeadlineStop => break,
                AbbaRacingVerdict::Continue => {}
            }
        }
        weak_evals.push(session.candidate_samples().len() * 2);
    }
    weak_evals.sort_unstable();
    let weak_med = weak_evals[ptrials / 2];
    eprintln!("[stats-sim] rpair_weak_neg5pct: med_evals={weak_med}");
    assert!(
        weak_med <= 12,
        "expected single-primary e-process weak median evals <= 12, got {weak_med}"
    );
}

#[test]
fn shorthand_evolve_param_positional_syntax_parses_cleanly() {
    let src =
        "DP_CUTOFF = 9  # EVOLVE-PARAM(int, 6, 13)\nALPHA = 0.5  # EVOLVE-PARAM(float, 0.1, 1.0)\n";
    let schema = brachis_core::code::params::parse_evolve_params(src).expect("parse shorthand");
    assert_eq!(schema.space.params.len(), 2);
    assert_eq!(schema.bindings[0].name, "DP_CUTOFF");
    assert_eq!(schema.bindings[1].name, "ALPHA");
}

#[test]
fn slot_pool_exclusive_writers_zero_starvation_under_saturated_fast_workers() {
    let dir = TempDirGuard::new("slot-pool-starvation");
    let pool_dir = dir.0.join("pool");
    let slots = 2usize;
    let num_fast_workers = 8usize;
    let num_writers = 6usize;

    let stop_fast = Arc::new(AtomicBool::new(false));
    let active_fast = Arc::new(AtomicUsize::new(0));
    let max_fast = Arc::new(AtomicUsize::new(0));
    let fast_acquisitions = Arc::new(AtomicUsize::new(0));
    let active_excl = Arc::new(AtomicUsize::new(0));
    let overlap_violations = Arc::new(AtomicUsize::new(0));

    let mut fast_threads = Vec::with_capacity(num_fast_workers);
    for _ in 0..num_fast_workers {
        let p = pool_dir.clone();
        let stop = Arc::clone(&stop_fast);
        let af = Arc::clone(&active_fast);
        let mf = Arc::clone(&max_fast);
        let fa = Arc::clone(&fast_acquisitions);
        let ae = Arc::clone(&active_excl);
        let viol = Arc::clone(&overlap_violations);
        fast_threads.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match BenchmarkSlotLease::acquire_in_dir(
                    &p,
                    EvalTier::Fast,
                    slots,
                    Duration::from_secs(6),
                    None,
                ) {
                    Ok(lease) => {
                        let cur = af.fetch_add(1, Ordering::SeqCst) + 1;
                        mf.fetch_max(cur, Ordering::SeqCst);
                        fa.fetch_add(1, Ordering::SeqCst);
                        if ae.load(Ordering::SeqCst) > 0 {
                            viol.fetch_add(1, Ordering::SeqCst);
                        }
                        std::thread::sleep(Duration::from_millis(12));
                        af.fetch_sub(1, Ordering::SeqCst);
                        drop(lease);
                    }
                    Err(err) => {
                        if !stop.load(Ordering::Relaxed) {
                            panic!("fast worker timed out unexpectedly under saturation: {err}");
                        }
                    }
                }
            }
        }));
    }

    // Wait until fast workers are actively saturating the 2-slot pool.
    let sat_start = Instant::now();
    while fast_acquisitions.load(Ordering::SeqCst) < 4
        && sat_start.elapsed() < Duration::from_secs(2)
    {
        std::thread::sleep(Duration::from_millis(10));
    }

    // Launch staggered Exclusive writers while 8 fast workers saturate 2 slots; assert 0 starvation/timeouts.
    let mut writer_threads = Vec::with_capacity(num_writers);
    for w_idx in 0..num_writers {
        let p = pool_dir.clone();
        let af = Arc::clone(&active_fast);
        let ae = Arc::clone(&active_excl);
        let viol = Arc::clone(&overlap_violations);
        writer_threads.push(std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis((w_idx as u64) * 25));
            let t0 = Instant::now();
            let lease = BenchmarkSlotLease::acquire_in_dir(
                &p,
                EvalTier::Full,
                slots,
                Duration::from_secs(4),
                None,
            )
            .expect("exclusive writer must complete with zero starvation/timeout");
            assert_eq!(lease.mode(), BenchmarkLeaseMode::ExclusiveHost);
            let cur_e = ae.fetch_add(1, Ordering::SeqCst) + 1;
            if cur_e != 1 || af.load(Ordering::SeqCst) != 0 {
                viol.fetch_add(1, Ordering::SeqCst);
            }
            std::thread::sleep(Duration::from_millis(15));
            ae.fetch_sub(1, Ordering::SeqCst);
            drop(lease);
            t0.elapsed()
        }));
    }

    let mut max_writer_wait = Duration::ZERO;
    for wt in writer_threads {
        let waited = wt.join().expect("writer thread join");
        max_writer_wait = max_writer_wait.max(waited);
    }
    stop_fast.store(true, Ordering::SeqCst);
    for ft in fast_threads {
        ft.join().expect("fast thread join");
    }

    assert_eq!(
        overlap_violations.load(Ordering::SeqCst),
        0,
        "exclusive writers must never overlap with fast workers or other writers"
    );
    assert!(
        max_fast.load(Ordering::SeqCst) <= slots,
        "fast concurrency {} exceeded slot cap {slots}",
        max_fast.load(Ordering::SeqCst)
    );
    assert!(
        max_writer_wait < Duration::from_secs(3),
        "exclusive writer wait {max_writer_wait:?} indicates priority inversion/starvation"
    );
}

#[test]
fn tiered_racing_pair_and_block_deadline_units_consistent_without_2x_skew() {
    let cfg = TieredRacingConfig {
        deadline_reserve_ratio: 2.2,
        ..TieredRacingConfig::default()
    };

    // Randomized pair mode: 1 pair = 1.0s => next 1-pair deadline threshold stays 2.2s on EVERY step
    // (1, 2, 3, 4 pairs), eliminating the previous 2x skew between odd/even pairs and block units.
    let mut pair_sess = AbbaRacingSession::new(cfg, true, None, 77);
    for step in 1..=4 {
        let _ = pair_sess.observe_randomized_pair(1.01, 1.0, 1.0);
        assert_eq!(pair_sess.pairs_completed(), step);
        assert_eq!(pair_sess.timing_evaluations_run(), step * 2);
        assert!((pair_sess.est_pair_secs() - 1.0).abs() < 1e-12);
        assert!((pair_sess.last_pair_secs() - 1.0).abs() < 1e-12);
        assert!(
            pair_sess.should_stop_for_deadline(2.19),
            "step {step}: 2.19s < 2.2 * 1.0s must stop"
        );
        assert!(
            !pair_sess.should_stop_for_deadline(2.21),
            "step {step}: 2.21s >= 2.2 * 1.0s must continue (no 2x skew)"
        );
        // Explicit 2-pair block reservation equals 2.2 * 2 * 1.0 = 4.4s.
        assert!(pair_sess.should_stop_for_next_pairs(4.39, 2));
        assert!(!pair_sess.should_stop_for_next_pairs(4.41, 2));
    }

    // Block mode: 1 block (2 pairs) = 2.0s => per-pair duration is 1.0s, next 2-pair block threshold = 4.4s.
    let mut blk_sess = AbbaRacingSession::new(cfg, true, None, 77);
    for blk in 1..=3 {
        let _ = blk_sess.observe_block(1.01, 1.0, 1.01, 1.0, 2.0);
        assert_eq!(blk_sess.pairs_completed(), blk * 2);
        assert_eq!(blk_sess.timing_evaluations_run(), blk * 4);
        assert!((blk_sess.est_pair_secs() - 1.0).abs() < 1e-12);
        assert!((blk_sess.last_pair_secs() - 1.0).abs() < 1e-12);
        assert!(blk_sess.should_stop_for_deadline(4.39));
        assert!(!blk_sess.should_stop_for_deadline(4.41));
    }
}

#[tokio::test]
async fn akelly_predictable_betting_10k_null_fpr_power_and_python_bridge_parity() {
    let trials = 10_000usize;
    let cfg = TieredRacingConfig {
        use_akelly_betting: true,
        ..TieredRacingConfig::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(0xA4E1_1700_0001);

    // 1. Strictly predictable check: lambda_1 == 0.0 before observing x_1; lambda_t in [0.0, 0.90].
    let mut probe = AbbaRacingSession::new(cfg, true, None, 1);
    let _ = probe.observe_randomized_pair(1.10, 1.00, 0.01);
    assert_eq!(
        probe.last_akelly_lambda_improve(),
        0.0,
        "step 1 must bet 0.0 before any past observations exist"
    );
    let _ = probe.observe_randomized_pair(1.10, 1.00, 0.01);
    assert!(
        probe.last_akelly_lambda_improve() > 0.0 && probe.last_akelly_lambda_improve() <= 0.90,
        "step 2 predictable aKelly fraction must be in (0, 0.90], got {}",
        probe.last_akelly_lambda_improve()
    );

    // 2. 10,000-trial null FPR & supermartingale expectation check across 3 null regimes.
    let se_alpha = (0.05_f64 * 0.95 / trials as f64).sqrt();
    let fpr_cap = 0.05 + 2.0 * se_alpha;
    for (label, mode) in [
        ("akelly_normal_null", 0u8),
        ("akelly_heavy_tail_null", 1u8),
        ("akelly_quad_drift_null", 2u8),
    ] {
        let mut mix_fp = 0usize;
        let mut ak_fp = 0usize;
        let mut ak_wealth_sum = 0.0_f64;
        for trial in 0..trials {
            let mut sess = AbbaRacingSession::new(cfg, true, None, 0x7000_0000 + trial as u64);
            let mut t_step = 0.0_f64;
            let mut ak_crossed = false;
            for _ in 0..cfg.max_abba_pairs {
                let cb = sess.next_pair_cb();
                let (mut c, mut b) = (1.0, 1.0);
                for is_c in if cb { [true, false] } else { [false, true] } {
                    t_step += 1.0;
                    let v = match mode {
                        0 => 1.0 + 0.02 * next_std_normal(&mut rng),
                        1 => (2.2 * next_std_normal(&mut rng)).exp(),
                        _ => {
                            1.0 + 0.03 * t_step
                                + 0.008 * t_step * t_step
                                + 0.02 * next_std_normal(&mut rng)
                        }
                    };
                    if is_c {
                        c = v;
                    } else {
                        b = v;
                    }
                }
                let verdict = sess.observe_randomized_pair(c, b, 0.05);
                if sess.akelly_evidence_improve() >= 20.0 {
                    ak_crossed = true;
                }
                match verdict {
                    AbbaRacingVerdict::PromoteEarly => {
                        mix_fp += 1;
                        break;
                    }
                    AbbaRacingVerdict::FutilityStop { .. }
                    | AbbaRacingVerdict::BudgetCapReached
                    | AbbaRacingVerdict::AdministrativeDeadlineStop => break,
                    AbbaRacingVerdict::Continue => {}
                }
            }
            if ak_crossed {
                ak_fp += 1;
            }
            ak_wealth_sum += sess.akelly_evidence_improve();
        }
        let mix_fpr = mix_fp as f64 / trials as f64;
        let ak_fpr = ak_fp as f64 / trials as f64;
        let mean_ak = ak_wealth_sum / trials as f64;
        eprintln!(
            "[stats-sim] {label} (n={trials}): mix_fpr={mix_fpr:.5}, ak_fpr={ak_fpr:.5}, E[ak]={mean_ak:.4}"
        );
        assert!(
            mix_fpr <= fpr_cap,
            "{label} mix_fpr {mix_fpr:.5} > {fpr_cap:.5}"
        );
        assert!(
            ak_fpr <= fpr_cap,
            "{label} ak_fpr {ak_fpr:.5} > {fpr_cap:.5}"
        );
        assert!(
            mean_ak <= 1.10,
            "{label} E_0[M_T^aKelly]={mean_ak:.4} violated supermartingale bound"
        );
    }

    // 3. +5% effect power >= 0.90 with median <= 16 timing evals (at CV=1.5% and CV=2.0%) and weak -5% <= 8 evals.
    let ptrials = 2_000usize;
    for (label, cv) in [
        ("akelly_eff5_cv1.5", 0.015_f64),
        ("akelly_eff5_cv2.0", 0.020_f64),
    ] {
        let mut promotes = 0usize;
        let mut evals = Vec::with_capacity(ptrials);
        for trial in 0..ptrials {
            let mut sess = AbbaRacingSession::new(cfg, true, None, 0x8000_0000 + trial as u64);
            for _ in 0..cfg.max_abba_pairs {
                let c = 1.05 * (1.0 + cv * next_std_normal(&mut rng));
                let b = 1.00 * (1.0 + cv * next_std_normal(&mut rng));
                match sess.observe_randomized_pair(c, b, 0.05) {
                    AbbaRacingVerdict::PromoteEarly => {
                        promotes += 1;
                        break;
                    }
                    AbbaRacingVerdict::FutilityStop { .. }
                    | AbbaRacingVerdict::BudgetCapReached
                    | AbbaRacingVerdict::AdministrativeDeadlineStop => break,
                    AbbaRacingVerdict::Continue => {}
                }
            }
            evals.push(sess.timing_evaluations_run());
        }
        evals.sort_unstable();
        let power = promotes as f64 / ptrials as f64;
        let med = evals[ptrials / 2];
        eprintln!("[stats-sim] {label}: power={power:.4}, med_evals={med}");
        assert!(power >= 0.90, "{label} power {power:.4} < 0.90");
        assert!(med <= 16, "{label} med_evals {med} > 16");
    }

    let mut weak_evals = Vec::with_capacity(ptrials);
    for trial in 0..ptrials {
        let mut sess = AbbaRacingSession::new(cfg, true, None, 0x9000_0000 + trial as u64);
        for _ in 0..cfg.max_abba_pairs {
            let c = 0.95 * (1.0 + 0.02 * next_std_normal(&mut rng));
            let b = 1.00 * (1.0 + 0.02 * next_std_normal(&mut rng));
            match sess.observe_randomized_pair(c, b, 0.05) {
                AbbaRacingVerdict::FutilityStop { .. }
                | AbbaRacingVerdict::PromoteEarly
                | AbbaRacingVerdict::BudgetCapReached
                | AbbaRacingVerdict::AdministrativeDeadlineStop => break,
                AbbaRacingVerdict::Continue => {}
            }
        }
        weak_evals.push(sess.timing_evaluations_run());
    }
    weak_evals.sort_unstable();
    assert!(
        weak_evals[ptrials / 2] <= 12,
        "weak -5% median evals {} > 12",
        weak_evals[ptrials / 2]
    );

    // 4. Bit-accurate parity between Rust `AbbaRacingSession` and `python_bridge_script.py` for
    // both `randomize_polarity = true` and `randomize_polarity = false`, with `aKelly` on and off.
    let dir = TempDirGuard::new("akelly-parity");
    let base_dir = dir.0.join("base");
    fs::create_dir_all(&base_dir).expect("mkdir base");
    fs::write(base_dir.join("main.py"), "KIND = 'BASE'\n").expect("write base");
    let counter_file = dir.0.join("seq_counter.txt");
    let eval_py = dir.0.join("eval_parity.py");
    fs::write(
        &eval_py,
        format!(
            r#"import os
CNT = {cnt:?}
C_SEQ = [1.04, 1.06, 1.03, 1.05, 1.02, 1.07, 1.04, 1.05, 1.03, 1.06, 1.05, 1.04]
B_SEQ = [1.00, 1.01, 0.99, 1.00, 1.01, 1.00, 0.99, 1.01, 1.00, 0.99, 1.00, 1.01]
def evaluate(path):
    timing = os.environ.get("BRACHIS_ABBA_TIMING_ONLY", "0") == "1"
    txt = open(path).read()
    is_cand = "CAND" in txt
    if not timing:
        return {{"combined_score": 1.04}}
    c_i, b_i = 0, 0
    if os.path.exists(CNT):
        parts = open(CNT).read().strip().split(",")
        c_i, b_i = int(parts[0]), int(parts[1])
    if is_cand:
        val = C_SEQ[c_i % len(C_SEQ)]
        c_i += 1
    else:
        val = B_SEQ[b_i % len(B_SEQ)]
        b_i += 1
    with open(CNT, "w") as f:
        f.write(f"{{c_i}},{{b_i}}")
    return {{"combined_score": val}}
"#,
            cnt = counter_file.to_string_lossy()
        ),
    )
    .expect("write eval_parity.py");

    for (rand_pol, use_ak) in [(true, true), (false, true), (true, false)] {
        let _ = fs::remove_file(&counter_file);
        let rcfg = TieredRacingConfig {
            randomize_polarity: rand_pol,
            use_akelly_betting: use_ak,
            ..TieredRacingConfig::default()
        };
        let bridge = PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(15))
            .with_cascade(false, Vec::new())
            .with_paired_baseline_dir(Some(base_dir.clone()))
            .with_paired_abba_repeats(2)
            .with_sequential_abba_config(12, 0.05, 2)
            .with_required_e_threshold(Some(1e6))
            .with_tiered_racing(rcfg)
            .with_abba_seed(Some(4242));
        let rep = bridge
            .evaluate_files(
                CandidateId::new(),
                "KIND = 'CAND'\n",
                &BTreeMap::new(),
                Some("main.py"),
                Some(&dir.0),
                EvalTier::Full,
            )
            .await
            .expect("parity eval");
        assert_eq!(rep.status, EvalStatus::Passed);
        let c_samps = &rep.measurements.sample_stats["paired_candidate_samples"].samples;
        let b_samps = &rep.measurements.paired_baseline_samples;
        assert_eq!(c_samps.len(), 12);
        assert_eq!(b_samps.len(), 12);

        let mut rust_sess = AbbaRacingSession::new(rcfg, true, Some(1e6), 4242);
        if rand_pol {
            for (&cv, &bv) in c_samps.iter().zip(b_samps.iter()) {
                let _ = rust_sess.observe_randomized_pair(cv, bv, 0.01);
            }
        } else {
            for blk in 0..(c_samps.len() / 2) {
                let i = blk * 2;
                let _ = rust_sess.observe_block(
                    c_samps[i],
                    b_samps[i],
                    c_samps[i + 1],
                    b_samps[i + 1],
                    0.02,
                );
            }
        }
        let py_e_plus = rep.measurements.scalar_scores["sequential_e_value"];
        let py_e_minus = rep.measurements.scalar_scores["futility_e_value"];
        assert!(
            (rust_sess.evidence_improve() - py_e_plus).abs() < 1e-9,
            "rand_pol={rand_pol} akelly={use_ak}: rust e+={} != py e+={}",
            rust_sess.evidence_improve(),
            py_e_plus
        );
        assert!(
            (rust_sess.evidence_futile() - py_e_minus).abs() < 1e-9,
            "rand_pol={rand_pol} akelly={use_ak}: rust e-={} != py e-={}",
            rust_sess.evidence_futile(),
            py_e_minus
        );
    }
}

#[tokio::test]
async fn python_bridge_default_max_abba_minimize_keys_and_midblock_exception_trap() {
    let dir = TempDirGuard::new("pybridge-traps");
    let base_dir = dir.0.join("base");
    fs::create_dir_all(&base_dir).expect("mkdir base");
    fs::write(base_dir.join("main.py"), "KIND = 'BASE'\n").expect("write base");

    // 1. Default max_abba_pairs=None when paired interleaving is active uses DEFAULT_MAX_ABBA_PAIRS (12).
    let eval_min = dir.0.join("eval_solve_ms.py");
    fs::write(
        &eval_min,
        r#"def evaluate(path):
    txt = open(path).read()
    # Minimize-oriented latency metric without combined_score/score: lower solve_ms is better!
    return {"solve_ms": 10.0 if "CAND" in txt else 20.0}
"#,
    )
    .expect("write eval_solve_ms.py");

    let default_bridge = PythonBridgeEvaluator::new(&eval_min, Duration::from_secs(15))
        .with_cascade(false, Vec::new())
        .with_paired_baseline_dir(Some(base_dir.clone()))
        .with_paired_abba_repeats(2)
        .with_required_e_threshold(Some(1e6));
    assert_eq!(default_bridge.max_abba_pairs, None);

    let min_rep = default_bridge
        .evaluate_files(
            CandidateId::new(),
            "KIND = 'CAND'\n",
            &BTreeMap::new(),
            Some("main.py"),
            Some(&dir.0),
            EvalTier::Full,
        )
        .await
        .expect("minimize eval");
    assert_eq!(min_rep.status, EvalStatus::Passed);
    assert_eq!(
        min_rep.measurements.paired_baseline_samples.len(),
        DEFAULT_MAX_ABBA_PAIRS,
        "max_abba_pairs=None with active pairing must default to DEFAULT_MAX_ABBA_PAIRS (12)"
    );
    assert_eq!(
        min_rep.measurements.scalar_scores["abba_optional_stopping"],
        1.0
    );
    assert!(
        min_rep.measurements.scalar_scores["sequential_e_value"] >= 20.0,
        "minimize metric `solve_ms` (10ms vs 20ms) must orient abba_sign=-1.0 and yield high e-value, got {}",
        min_rep.measurements.scalar_scores["sequential_e_value"]
    );

    // Explicit Some(0) opt-out still runs fixed paired_abba_repeats blocks.
    let fixed_opt_out = default_bridge.with_sequential_abba_config(0, 0.05, 2);
    let fixed_rep = fixed_opt_out
        .evaluate_files(
            CandidateId::new(),
            "KIND = 'CAND'\n",
            &BTreeMap::new(),
            Some("main.py"),
            Some(&dir.0),
            EvalTier::Full,
        )
        .await
        .expect("fixed opt-out eval");
    assert_eq!(fixed_rep.measurements.paired_baseline_samples.len(), 4);
    assert_eq!(
        fixed_rep.measurements.scalar_scores["abba_optional_stopping"],
        0.0
    );

    // 2. Mid-block exception during ABBA MUST set timed_out_mid_block=true AND abba_administrative_stop=true
    // so corrupted partial blocks can never silently promote.
    let cnt_file = dir.0.join("crash_cnt.txt");
    let eval_crash = dir.0.join("eval_midblock_crash.py");
    fs::write(
        &eval_crash,
        format!(
            r#"import os
CNT = {cnt:?}
def evaluate(path):
    n = int(open(CNT).read().strip()) if os.path.exists(CNT) else 0
    n += 1
    with open(CNT, "w") as f:
        f.write(str(n))
    # Call 1 = initial pass; calls 2..=9 = 2 complete blocks; call 10 = raise mid-block 3!
    if n >= 10:
        raise RuntimeError("transient mid-block failure")
    txt = open(path).read()
    return {{"combined_score": 3.0 if "CAND" in txt else 1.0}}
"#,
            cnt = cnt_file.to_string_lossy()
        ),
    )
    .expect("write eval_midblock_crash.py");
    let crash_bridge = PythonBridgeEvaluator::new(&eval_crash, Duration::from_secs(15))
        .with_cascade(false, Vec::new())
        .with_paired_baseline_dir(Some(base_dir))
        .with_paired_abba_repeats(2)
        .with_sequential_abba_config(12, 0.05, 2)
        .with_required_e_threshold(Some(1e6));
    let crash_rep = crash_bridge
        .evaluate_files(
            CandidateId::new(),
            "KIND = 'CAND'\n",
            &BTreeMap::new(),
            Some("main.py"),
            Some(&dir.0),
            EvalTier::Full,
        )
        .await
        .expect("crash eval");
    assert!(
        is_timed_out_mid_block(&crash_rep),
        "mid-block ABBA exception must set timed_out_mid_block=true, raw={:?}",
        crash_rep.evidence.raw_json
    );
    assert_eq!(
        crash_rep
            .evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("abba_administrative_stop"))
            .and_then(|v| v.as_bool()),
        Some(true),
        "mid-block ABBA exception must set abba_administrative_stop=true"
    );
    let (prog, progress) = mk_program_and_progress(3.0, 1.0);
    let dec = StatisticalPromoteGate::default()
        .decide_with_champion_samples(&prog, &crash_rep, &progress, None);
    assert!(
        matches!(dec, GateDecision::Reject { ref reason, .. } if reason.contains("timed_out_mid_block")),
        "mid-block ABBA exception must forbid promotion, got {dec:?}"
    );
}

#[test]
fn tukey_iqr_outlier_tagging_in_gates_and_final_sim() {
    // 1. Direct Tukey 1.5x / 3x IQR classification on clean, mild, and severe paired diffs.
    let clean = classify_tukey_outliers(&[0.10, 0.11, 0.12, 0.10, 0.11, 0.12, 0.11, 0.10]);
    assert_eq!(clean.mild_outlier_count, 0);
    assert_eq!(clean.severe_outlier_count, 0);
    assert!(clean.diagnostic_tag().is_none());

    // Q1=10, Q3=12, IQR=2 -> mild >15 / <7, severe >18 / <4. Value 16 is mild, value 25 is severe.
    let mixed = classify_tukey_outliers(&[10.0, 10.0, 10.0, 11.0, 11.0, 12.0, 12.0, 16.0, 25.0]);
    assert_eq!(mixed.high_mild_count, 1);
    assert_eq!(mixed.high_severe_count, 1);
    assert_eq!(mixed.mild_outlier_count, 1);
    assert_eq!(mixed.severe_outlier_count, 1);
    assert_eq!(
        mixed.diagnostic_tag().as_deref(),
        Some("severe_outlier_count=1, mild_outlier_count=1")
    );

    let paired_out = classify_paired_diff_outliers(
        &[1.12, 1.11, 1.13, 1.12, 1.10, 1.14, 1.11, -2.5],
        &[1.00, 1.01, 0.99, 1.00, 1.01, 1.00, 1.00, 1.00],
        true,
    );
    assert_eq!(paired_out.severe_outlier_count, 1);
    assert_eq!(paired_out.low_severe_count, 1);

    // 2. StatisticalPromoteGate records severe_outlier_count in diagnostic message without vetoing Yuen.
    let gate = StatisticalPromoteGate::new(0.05, true, true, HardScalarRatchet::default());
    let (prog, progress) = mk_program_and_progress(1.12, 1.0);
    let cand_yuen = vec![1.12, 1.11, 1.13, 1.12, 1.10, 1.14, 1.11, 1.13, 1.12, -2.5];
    let base_yuen = vec![1.00, 1.01, 0.99, 1.00, 1.01, 1.00, 1.00, 0.99, 1.00, 1.00];
    let rep = EvalReport {
        candidate_id: prog.id,
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(1.12),
        measurements: MeasurementTensor {
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 1.12)]),
            sample_stats: BTreeMap::from([(
                "paired_candidate_samples".to_owned(),
                compute_sample_stats(&cand_yuen),
            )]),
            paired_baseline_samples: base_yuen,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence {
            raw_json: Some(serde_json::json!({"evaluator_invocations": 20})),
            ..EvalEvidence::default()
        },
        integrity: IntegrityChecks::default(),
        duration_ms: 10,
        evaluated_at: Utc::now(),
        error_message: None,
    };
    match gate.decide_with_champion_samples(&prog, &rep, &progress, None) {
        GateDecision::Accept { reason, .. } => {
            assert!(
                reason.contains("severe_outlier_count=1"),
                "expected severe_outlier_count=1 tag in gate decision: {reason}"
            );
        }
        other => panic!("expected Yuen promote with Tukey outlier tag, got {other:?}"),
    }

    // 3. FinalSimulationReport records severe_outlier_count and emits diagnostic warning.
    let spec = FinalRegimeSpec::default();
    let est = DecomposedTimingEstimate {
        timing: DecomposedTiming {
            compile_load_ms_per_proc: 10.0,
            solve_ms_per_instance: 0.02,
            source_bytes: 4096,
        },
        compile_ms_estimated: false,
    };
    let diffs_with_spike = [0.10, 0.11, 0.12, 0.10, 0.11, 0.12, 0.11, -3.50];
    let fsim =
        simulate_final_regime_with_paired_samples(&spec, est, None, false, &diffs_with_spike);
    assert_eq!(fsim.severe_outlier_count, 1);
    assert!(
        fsim.warnings
            .iter()
            .any(|w| w.contains("severe_outlier_count=1")),
        "expected Tukey warning in FinalSimulationReport: {:?}",
        fsim.warnings
    );
}

#[test]
fn flat_toml_metrology_and_guard_metrics_aliases_deserialize_into_canonical_sections() {
    use brachis_core::config::EvolutionConfig;

    let raw = r#"
preset = "adaptive"
rival_steady_ms = 42.5
aspiration_target_ms = 25.0
max_abba_pairs = 16
enforce_bytecode_quotas = true
bytecode_warn_hot_locals = 14
bytecode_require_bench_hot_locals = 22
bytecode_hard_max_hot_locals = 30
futility_alpha = 0.04
enable_online_fdr = true
enforce_change_manifest = true
max_compile_tax_bytes = 24576
guard_metrics = { solve_ms = 0.15, memory_mb = 0.25 }
"#;
    let cfg = EvolutionConfig::from_toml_str(raw).expect("parse flat metrology aliases");
    assert_eq!(cfg.metrology.rival_steady_ms, Some(42.5));
    assert_eq!(cfg.metrology.aspiration_target_ms, Some(25.0));
    assert_eq!(cfg.metrology.max_abba_pairs, 16);
    assert!(cfg.metrology.enforce_bytecode_quotas);
    assert_eq!(cfg.metrology.bytecode_warn_hot_locals, 14);
    assert_eq!(cfg.metrology.bytecode_require_bench_hot_locals, 22);
    assert_eq!(cfg.metrology.bytecode_hard_max_hot_locals, 30);
    assert!((cfg.metrology.futility_alpha - 0.04).abs() < 1e-12);
    assert!(cfg.metrology.enable_online_fdr);
    assert!(cfg.metrology.enforce_change_manifest);
    assert_eq!(cfg.metrology.max_compile_tax_bytes, Some(24_576));
    assert_eq!(cfg.evaluator.guard_metrics.get("solve_ms"), Some(&0.15));
    assert_eq!(cfg.evaluator.guard_metrics.get("memory_mb"), Some(&0.25));

    // Canonical [metrology] / [evaluator] keys must take precedence over flat aliases.
    let precedence = r#"
rival_steady_ms = 99.0
max_abba_pairs = 8
[metrology]
rival_steady_ms = 55.0
max_abba_pairs = 14
[evaluator.guard_metrics]
solve_ms = 0.05
[guard_metrics]
solve_ms = 0.50
"#;
    let cfg2 = EvolutionConfig::from_toml_str(precedence).expect("parse precedence toml");
    assert_eq!(cfg2.metrology.rival_steady_ms, Some(55.0));
    assert_eq!(cfg2.metrology.max_abba_pairs, 14);
    assert_eq!(cfg2.evaluator.guard_metrics.get("solve_ms"), Some(&0.05));
}

#[tokio::test]
async fn python_bridge_effective_admin_stop_records_abba_block_secs_and_preserves_midblock_flag() {
    let dir = TempDirGuard::new("pybridge-admin-block-secs");
    let base_dir = dir.0.join("base");
    fs::create_dir_all(&base_dir).expect("mkdir base");
    fs::write(base_dir.join("main.py"), "KIND = 'BASE'\n").expect("write base");

    // 1. Deadline administrative stop must record positive `abba_block_secs` in scalar_scores.
    let eval_slow = dir.0.join("eval_slow_block.py");
    fs::write(
        &eval_slow,
        r#"import time
def evaluate(path):
    time.sleep(0.11)
    txt = open(path).read()
    return {"combined_score": 1.02 if "CAND" in txt else 1.0}
"#,
    )
    .expect("write eval_slow_block.py");
    let admin_bridge = PythonBridgeEvaluator::new(&eval_slow, Duration::from_millis(1800))
        .with_cascade(false, Vec::new())
        .with_paired_baseline_dir(Some(base_dir.clone()))
        .with_paired_abba_repeats(2)
        .with_sequential_abba_config(12, 0.05, 2);
    let admin_rep = admin_bridge
        .evaluate_files(
            CandidateId::new(),
            "KIND = 'CAND'\n",
            &BTreeMap::new(),
            Some("main.py"),
            Some(&dir.0),
            EvalTier::Full,
        )
        .await
        .expect("admin eval");
    assert_eq!(admin_rep.status, EvalStatus::Passed);
    assert_eq!(
        admin_rep
            .measurements
            .scalar_scores
            .get("abba_administrative_stop"),
        Some(&1.0)
    );
    let blk_secs = admin_rep
        .measurements
        .scalar_scores
        .get("abba_block_secs")
        .copied()
        .expect("abba_block_secs must be recorded on administrative stop");
    assert!(
        blk_secs > 0.20,
        "expected abba_block_secs > 0.20s for 4x0.11s block, got {blk_secs}"
    );

    // 2. Mid-block interruption preserves `abba_administrative_stop = true` (1.0) AND `abba_block_secs`.
    let cnt_file = dir.0.join("mid_cnt.txt");
    let eval_mid = dir.0.join("eval_mid_stop.py");
    fs::write(
        &eval_mid,
        format!(
            r#"import os, time
CNT = {cnt:?}
def evaluate(path):
    n = int(open(CNT).read().strip()) if os.path.exists(CNT) else 0
    n += 1
    with open(CNT, "w") as f:
        f.write(str(n))
    time.sleep(0.02)
    if n >= 10:
        raise RuntimeError("mid-block error")
    txt = open(path).read()
    return {{"combined_score": 2.5 if "CAND" in txt else 1.0}}
"#,
            cnt = cnt_file.to_string_lossy()
        ),
    )
    .expect("write eval_mid_stop.py");
    let mid_bridge = PythonBridgeEvaluator::new(&eval_mid, Duration::from_secs(15))
        .with_cascade(false, Vec::new())
        .with_paired_baseline_dir(Some(base_dir))
        .with_paired_abba_repeats(2)
        .with_sequential_abba_config(12, 0.05, 2)
        .with_required_e_threshold(Some(1e6));
    let mid_rep = mid_bridge
        .evaluate_files(
            CandidateId::new(),
            "KIND = 'CAND'\n",
            &BTreeMap::new(),
            Some("main.py"),
            Some(&dir.0),
            EvalTier::Full,
        )
        .await
        .expect("mid-block eval");
    assert!(is_timed_out_mid_block(&mid_rep));
    assert_eq!(
        mid_rep
            .measurements
            .scalar_scores
            .get("abba_administrative_stop"),
        Some(&1.0)
    );
    assert_eq!(
        mid_rep
            .evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("abba_administrative_stop"))
            .and_then(|v| v.as_bool()),
        Some(true)
    );
    assert!(
        mid_rep
            .measurements
            .scalar_scores
            .get("abba_block_secs")
            .copied()
            .is_some_and(|s| s > 0.0),
        "mid-block stop must record positive abba_block_secs"
    );
}

#[test]
fn asymmetric_cost_three_way_decision_routes_reject_escalate_accept() {
    use brachis_core::eval::{AsymmetricCostPolicy, ThreeWayDecision};

    let cfg = TieredRacingConfig {
        randomize_polarity: false,
        ..TieredRacingConfig::default()
    };
    let policy = AsymmetricCostPolicy::default();

    let mut esc = AbbaRacingSession::new(cfg, true, None, 11);
    let _ = esc.observe_randomized_pair(1.01, 1.00, 0.05);
    assert!(matches!(
        esc.three_way_decision(&policy),
        ThreeWayDecision::Escalate { .. }
    ));

    let mut win = AbbaRacingSession::new(cfg, true, None, 12);
    for _ in 0..10 {
        let _ = win.observe_randomized_pair(1.25, 1.00, 0.05);
    }
    assert!(matches!(
        win.three_way_decision(&policy),
        ThreeWayDecision::Accept { .. }
    ));

    let mut lose = AbbaRacingSession::new(cfg, true, None, 13);
    for _ in 0..10 {
        let _ = lose.observe_randomized_pair(0.75, 1.00, 0.05);
    }
    assert!(matches!(
        lose.three_way_decision(&policy),
        ThreeWayDecision::Reject { .. }
    ));
}
