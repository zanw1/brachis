//! Integration and property-based test suite covering Hydra portfolios, Shapley attribution,
//! residual CART clustering, exact depth-3 cost-sensitive dispatchers, CEGIS dual-oracle
//! anytime timeout enforcement, `ddmin` shrinking, and deduplicated smoke archives.

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;
use std::time::{Duration, Instant};

use brachis_core::cegis::{
    CegisVerdict, CommandTarget, CounterexampleArchive, CounterexampleShrinker, DualOracleVerifier,
    OracleConfig, ShrinkerConfig, complexity_regret,
};
use brachis_core::portfolio::{
    DispatchTargetLang, DispatcherConfig, DispatcherSynthesizer, HydraConfig, HydraPortfolio,
    InstanceObservation, PortfolioMember, ResidualCartAnalyzer, costs_from_task_scores,
};
use proptest::prelude::*;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use uuid::Uuid;

fn cost_map(entries: &[(&str, f64)]) -> BTreeMap<String, f64> {
    entries.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect()
}

fn feature_map(entries: &[(&str, f64)]) -> BTreeMap<String, f64> {
    entries.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect()
}

#[test]
fn hydra_vbs_admission_eviction_and_persistence() {
    let scores = BTreeMap::from([
        ("inst_a".to_owned(), 2.0),
        ("inst_b".to_owned(), 0.5),
        ("inst_fail".to_owned(), 0.0),
        ("inst_nan".to_owned(), f64::NAN),
    ]);
    let converted = costs_from_task_scores(&scores, 100.0);
    assert!((converted["inst_a"] - 50.0).abs() < 1e-9);
    assert!((converted["inst_b"] - 200.0).abs() < 1e-9);
    assert!(converted["inst_fail"] >= 99_999.0);
    assert!(converted["inst_nan"] >= 99_999.0);

    let baseline = cost_map(&[
        ("i1", 100.0),
        ("i2", 100.0),
        ("i3", 100.0),
        ("i4", 100.0),
        ("i5", 100.0),
        ("i6", 100.0),
    ]);
    let mut portfolio = HydraPortfolio::with_config(HydraConfig {
        max_size: 4,
        min_vbs_gain_ratio: 0.015,
        min_instances: 1,
        baseline_costs_ms: baseline,
    });

    // Seed member enters first.
    let m1 = PortfolioMember::new(
        "seed-alpha",
        "Seed",
        cost_map(&[
            ("i1", 80.0),
            ("i2", 80.0),
            ("i3", 80.0),
            ("i4", 80.0),
            ("i5", 80.0),
            ("i6", 80.0),
        ]),
    );
    let r1 = portfolio.try_admit(m1);
    assert!(r1.admitted);
    assert_eq!(r1.evicted_member_id, None);

    // Marginal candidate (< 1.5% VBS gain) must be rejected.
    let marginal = PortfolioMember::new(
        "marginal-one",
        "Marginal",
        cost_map(&[
            ("i1", 79.0),
            ("i2", 80.0),
            ("i3", 80.0),
            ("i4", 80.0),
            ("i5", 80.0),
            ("i6", 80.0),
        ]),
    );
    let r_rej = portfolio.try_admit(marginal);
    assert!(!r_rej.admitted);
    assert!(r_rej.vbs_rel_gain_ratio < 0.015);

    // Three strong complementary specialists fill the remaining slots.
    let s1 = PortfolioMember::new(
        "spec-one",
        "Spec One",
        cost_map(&[
            ("i1", 10.0),
            ("i2", 95.0),
            ("i3", 95.0),
            ("i4", 95.0),
            ("i5", 95.0),
            ("i6", 10.0),
        ]),
    );
    let s2 = PortfolioMember::new(
        "spec-two",
        "Spec Two",
        cost_map(&[
            ("i1", 95.0),
            ("i2", 10.0),
            ("i3", 95.0),
            ("i4", 95.0),
            ("i5", 95.0),
            ("i6", 95.0),
        ]),
    );
    let s3 = PortfolioMember::new(
        "spec-three",
        "Spec Three",
        cost_map(&[
            ("i1", 95.0),
            ("i2", 95.0),
            ("i3", 10.0),
            ("i4", 95.0),
            ("i5", 95.0),
            ("i6", 95.0),
        ]),
    );
    assert!(portfolio.try_admit(s1).admitted);
    assert!(portfolio.try_admit(s2).admitted);
    assert!(portfolio.try_admit(s3).admitted);
    assert_eq!(portfolio.len(), 4);

    // Full portfolio: strong specialist covering i4 and i5 should evict `seed-alpha`
    // because seed only helps i4/i5 marginally and strictly raises F(P).
    let s4 = PortfolioMember::new(
        "spec-four",
        "Spec Four",
        cost_map(&[
            ("i1", 95.0),
            ("i2", 95.0),
            ("i3", 95.0),
            ("i4", 8.0),
            ("i5", 8.0),
            ("i6", 95.0),
        ]),
    );
    let r_rep = portfolio.try_admit(s4);
    assert!(r_rep.admitted);
    assert_eq!(r_rep.evicted_member_id.as_deref(), Some("seed-alpha"));
    assert!(r_rep.utility_after > r_rep.utility_before);
    assert_eq!(portfolio.len(), 4);

    // A candidate that gains VBS on i1 (10 -> 5, > 1.5% VBS gain) yet drops i6 (10 -> 95)
    // loses more F(P) than it gains against every possible eviction, so it must be rejected.
    let weaker_tradeoff = PortfolioMember::new(
        "spec-weak",
        "Weak Tradeoff",
        cost_map(&[
            ("i1", 5.0),
            ("i2", 95.0),
            ("i3", 95.0),
            ("i4", 95.0),
            ("i5", 95.0),
            ("i6", 95.0),
        ]),
    );
    let r_tradeoff = portfolio.try_admit(weaker_tradeoff);
    assert!(!r_tradeoff.admitted);
    assert_eq!(r_tradeoff.evicted_member_id, None);

    // Persistence round-trip.
    let eval_before = portfolio.evaluate();
    let json = serde_json::to_string(&portfolio).expect("serialize portfolio");
    let restored: HydraPortfolio = serde_json::from_str(&json).expect("deserialize portfolio");
    let eval_after = restored.evaluate();
    assert_eq!(eval_before, eval_after);

    let share_sum: f64 = eval_after.per_instance_residual_share.values().sum();
    assert!((share_sum - 1.0).abs() < 1e-9);
    let phi_sum: f64 = eval_after.shapley_values.values().sum();
    assert!((phi_sum - eval_after.submodular_utility).abs() < 1e-9);
}

proptest! {
    #[test]
    fn hydra_shapley_satisfies_additivity_and_monotonicity(
        n_members in 1usize..=6,
        n_instances in 1usize..=10,
        cost_matrix in prop::collection::vec(1.0f64..500.0, 60),
        base_vec in prop::collection::vec(50.0f64..500.0, 10),
    ) {
        let mut baseline = BTreeMap::new();
        for (inst, &base_cost) in base_vec.iter().enumerate().take(n_instances) {
            baseline.insert(format!("x_{inst}"), base_cost);
        }
        let mut portfolio = HydraPortfolio::with_config(HydraConfig {
            max_size: 6,
            min_vbs_gain_ratio: 0.0,
            min_instances: 1,
            baseline_costs_ms: baseline,
        });
        for m in 0..n_members {
            let mut costs = BTreeMap::new();
            for inst in 0..n_instances {
                // Ensure member `m` wins its dedicated instance when `inst == m` so all
                // portfolio sizes 1..=6 are exercised directly during Shapley checks.
                let val = if inst == m {
                    (cost_matrix[m * 10 + inst] * 0.05).max(0.1)
                } else {
                    cost_matrix[m * 10 + inst] + 50.0
                };
                costs.insert(format!("x_{inst}"), val);
            }
            let _ = portfolio.try_admit(PortfolioMember::new(
                format!("member_{m}"),
                format!("Member {m}"),
                costs,
            ));
        }

        let eval = portfolio.evaluate();
        prop_assert!(!portfolio.is_empty());
        let phi_sum: f64 = eval.shapley_values.values().sum();
        prop_assert!(
            (phi_sum - eval.submodular_utility).abs() < 1e-9,
            "phi_sum={phi_sum} != utility={}",
            eval.submodular_utility
        );
        for (&_, &phi) in &eval.shapley_values {
            prop_assert!(phi >= -1e-12, "negative Shapley value: {phi}");
        }
    }
}

#[test]
fn hydra_shapley_null_player_receives_zero_value() {
    let baseline = cost_map(&[("a", 50.0), ("b", 50.0)]);
    let mut portfolio = HydraPortfolio::with_config(HydraConfig {
        max_size: 4,
        min_vbs_gain_ratio: 0.0,
        min_instances: 1,
        baseline_costs_ms: baseline,
    });
    assert!(
        portfolio
            .try_admit(PortfolioMember::new(
                "strong",
                "Strong",
                cost_map(&[("a", 10.0), ("b", 20.0)]),
            ))
            .admitted
    );
    // Strictly slower than baseline everywhere -> null player in F(S).
    let mut dominated_portfolio = HydraPortfolio::with_config(HydraConfig {
        max_size: 4,
        min_vbs_gain_ratio: 0.0,
        min_instances: 1,
        baseline_costs_ms: cost_map(&[("a", 50.0), ("b", 50.0)]),
    });
    assert!(
        dominated_portfolio
            .try_admit(PortfolioMember::new(
                "dominated",
                "Dominated",
                cost_map(&[("a", 120.0), ("b", 120.0)]),
            ))
            .admitted
    );
    assert!(
        dominated_portfolio
            .try_admit(PortfolioMember::new(
                "strong",
                "Strong",
                cost_map(&[("a", 10.0), ("b", 20.0)]),
            ))
            .admitted
    );
    let eval = dominated_portfolio.evaluate();
    assert!(eval.shapley_values["dominated"].abs() < 1e-12);
    assert!((eval.shapley_values["strong"] - eval.submodular_utility).abs() < 1e-12);
}

#[test]
fn residual_cart_extracts_ranked_clusters_and_bans_equality() {
    let mut obs = Vec::new();
    // 8 easy small instances
    for i in 0..8 {
        obs.push(InstanceObservation {
            instance_id: format!("easy_{i}"),
            features: feature_map(&[("num_vars", 10.0 + i as f64), ("density", 0.15)]),
            residual_time_share: 0.01,
            cost_ms: 5.0 + i as f64,
        });
    }
    // 8 medium instances
    for i in 0..8 {
        obs.push(InstanceObservation {
            instance_id: format!("med_{i}"),
            features: feature_map(&[("num_vars", 80.0 + i as f64), ("density", 0.30)]),
            residual_time_share: 0.03,
            cost_ms: 40.0 + i as f64,
        });
    }
    // 8 hard high-cost high-density instances
    for i in 0..8 {
        obs.push(InstanceObservation {
            instance_id: format!("hard_{i}"),
            features: feature_map(&[("num_vars", 220.0 + i as f64), ("density", 0.85)]),
            residual_time_share: 0.085,
            cost_ms: 500.0 + (i as f64) * 25.0,
        });
    }

    let min_support = ResidualCartAnalyzer::min_leaf_support(obs.len());
    assert_eq!(min_support, 3);

    let clusters = ResidualCartAnalyzer::new().analyze(&obs);
    assert!(clusters.len() >= 2 && clusters.len() <= 4);

    let pct_sum: f64 = clusters.iter().map(|c| c.residual_time_share_pct).sum();
    assert!((pct_sum - 100.0).abs() < 1e-9);

    for window in clusters.windows(2) {
        assert!(window[0].score >= window[1].score - 1e-12);
    }
    for cluster in &clusters {
        assert!(cluster.instance_count >= min_support);
        assert!(!cluster.predicate.contains("=="));
        assert!(cluster.slowest_instances.len() <= 5);
    }

    let top = &clusters[0];
    assert_eq!(top.instance_count, 8);
    assert!(top.mean_cost_ms > 500.0);
    assert_eq!(top.slowest_instances[0].0, "hard_7");
    assert_eq!(top.slowest_instances.len(), 5);
}

#[test]
fn dispatcher_bimodal_achieves_over_three_x_speedup_and_valid_emitted_code() {
    let mut fast_costs = BTreeMap::new();
    let mut heavy_costs = BTreeMap::new();
    let mut features = BTreeMap::new();

    // 10 easy instances: fast_easy=5ms, heavy_dp=45ms
    for i in 0..10 {
        let id = format!("easy_{i:02}");
        fast_costs.insert(id.clone(), 5.0);
        heavy_costs.insert(id.clone(), 45.0);
        features.insert(
            id,
            feature_map(&[("num_vars", 10.0 + i as f64), ("density", 0.2)]),
        );
    }
    // 10 hard instances: fast_easy=200ms, heavy_dp=12ms
    for i in 0..10 {
        let id = format!("hard_{i:02}");
        fast_costs.insert(id.clone(), 200.0);
        heavy_costs.insert(id.clone(), 12.0);
        features.insert(
            id,
            feature_map(&[("num_vars", 100.0 + i as f64), ("density", 0.8)]),
        );
    }

    let members = vec![
        PortfolioMember::new("fast-easy", "Fast Easy", fast_costs),
        PortfolioMember::new("heavy-dp", "Heavy DP", heavy_costs),
    ];
    let synth = DispatcherSynthesizer::new(DispatcherConfig {
        max_depth: 3,
        lambda_leaf: 1.0,
        compile_tax_per_extra_member_ms: 0.0,
        feature_cost_ms: BTreeMap::new(),
        min_leaf_support_override: None,
    });

    let py_disp = synth
        .synthesize(&members, &features, DispatchTargetLang::Python)
        .expect("synthesize python dispatcher");
    // Single best is heavy_dp (10*45 + 10*12 = 570ms); VBS is 10*5 + 10*12 = 170ms -> 3.35x.
    assert!((py_disp.training_dispatched_cost_ms - py_disp.vbs_cost_ms).abs() < 1e-9);
    assert_eq!(py_disp.cv_folds, 5);
    assert!(py_disp.passes_anti_overfit_cv);
    let speedup = py_disp.best_single_solver_cost_ms / py_disp.cv_dispatched_cost_ms;
    assert!(speedup > 3.0, "expected >3x speedup, got {speedup:.3}x");
    assert!(
        py_disp
            .emitted_code
            .contains("def dispatch_specialist(features):")
    );
    assert!(py_disp.emitted_code.contains("specialist_fast_easy"));
    assert!(py_disp.emitted_code.contains("specialist_heavy_dp"));

    // Execute generated Python code to prove syntactic & semantic correctness.
    let py_check = format!(
        "{}\ndef specialist_fast_easy(x): return ('fast', x)\ndef specialist_heavy_dp(x): return ('heavy', x)\nassert run_dispatched(1, {{'num_vars': 12.0, 'density': 0.2}}) == ('fast', 1)\nassert run_dispatched(2, {{'num_vars': 105.0, 'density': 0.8}}) == ('heavy', 2)\n",
        py_disp.emitted_code
    );
    let py_out = Command::new("python3")
        .args(["-c", &py_check])
        .output()
        .expect("run python3 verification");
    assert!(
        py_out.status.success(),
        "emitted Python failed: {}",
        String::from_utf8_lossy(&py_out.stderr)
    );

    // Emit and compile-check Rust dispatcher with rustc.
    let rs_disp = synth
        .synthesize(&members, &features, DispatchTargetLang::Rust)
        .expect("synthesize rust dispatcher");
    assert!(rs_disp.emitted_code.contains("pub fn dispatch_specialist"));
    assert!(rs_disp.emitted_code.contains("specialist_fast_easy"));
    assert!(rs_disp.emitted_code.contains("specialist_heavy_dp"));

    let tmp_dir = std::env::temp_dir().join(format!("evolve-disp-rs-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&tmp_dir).unwrap();
    let rs_path = tmp_dir.join("generated_dispatcher.rs");
    let lib_out = tmp_dir.join("libgenerated_dispatcher.rlib");
    let stubbed_rs = format!(
        "fn specialist_fast_easy<T, R>(_: T) -> R {{ unreachable!() }}\nfn specialist_heavy_dp<T, R>(_: T) -> R {{ unreachable!() }}\n{}\n",
        rs_disp.emitted_code
    );
    fs::write(&rs_path, stubbed_rs).unwrap();
    let rustc_out = Command::new("rustc")
        .args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "-o",
            lib_out.to_str().unwrap(),
            rs_path.to_str().unwrap(),
        ])
        .output()
        .expect("run rustc");
    let _ = fs::remove_dir_all(&tmp_dir);
    assert!(
        rustc_out.status.success(),
        "emitted Rust failed to compile: {}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );
}

#[test]
fn dispatcher_loo_cv_and_joint_paid_feature_cost() {
    let mut a_costs = BTreeMap::new();
    let mut b_costs = BTreeMap::new();
    let mut features = BTreeMap::new();

    // n = 8 triggers Leave-One-Out CV (`6 <= n < 10`).
    for i in 0..8 {
        let id = format!("inst_{i}");
        let is_low = i < 4;
        a_costs.insert(id.clone(), if is_low { 10.0 } else { 150.0 });
        b_costs.insert(id.clone(), if is_low { 150.0 } else { 10.0 });
        features.insert(
            id,
            feature_map(&[("cheap_signal", i as f64), ("expensive_signal", i as f64)]),
        );
    }

    let members = vec![
        PortfolioMember::new("solver_a", "A", a_costs),
        PortfolioMember::new("solver_b", "B", b_costs),
    ];
    let synth = DispatcherSynthesizer::new(DispatcherConfig {
        max_depth: 2,
        lambda_leaf: 1.0,
        compile_tax_per_extra_member_ms: 0.0,
        feature_cost_ms: feature_map(&[("cheap_signal", 0.5), ("expensive_signal", 50.0)]),
        min_leaf_support_override: Some(3),
    });

    let disp = synth
        .synthesize(&members, &features, DispatchTargetLang::Python)
        .expect("synthesize with paid features");
    assert_eq!(disp.cv_folds, 8);
    assert_eq!(disp.used_features, vec!["cheap_signal".to_owned()]);
    // Exact objective = VBS (80) + 8 * 0.5 (4) + 2 leaves * 1.0 (2) = 86.0.
    assert!((disp.training_objective_ms - 86.0).abs() < 1e-9);
    assert!(disp.passes_anti_overfit_cv);
}

#[test]
fn dispatcher_cv_rejects_random_noise_features() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xDEAD_BEEF_1234_5678);
    let mut a_costs = BTreeMap::new();
    let mut b_costs = BTreeMap::new();
    let mut features = BTreeMap::new();

    for i in 0..24 {
        let id = format!("noise_{i:02}");
        if i % 2 == 0 {
            a_costs.insert(id.clone(), 10.0);
            b_costs.insert(id.clone(), 30.0);
        } else {
            a_costs.insert(id.clone(), 30.0);
            b_costs.insert(id.clone(), 10.0);
        }
        features.insert(
            id,
            feature_map(&[
                ("f_one", rng.random_range(0.0..100.0)),
                ("f_two", rng.random_range(0.0..100.0)),
                ("f_three", rng.random_range(0.0..100.0)),
            ]),
        );
    }

    let members = vec![
        PortfolioMember::new("solver_a", "A", a_costs),
        PortfolioMember::new("solver_b", "B", b_costs),
    ];
    let synth = DispatcherSynthesizer::new(DispatcherConfig {
        max_depth: 3,
        lambda_leaf: 0.5,
        compile_tax_per_extra_member_ms: 0.0,
        feature_cost_ms: BTreeMap::new(),
        min_leaf_support_override: None,
    });
    let disp = synth
        .synthesize(&members, &features, DispatchTargetLang::Python)
        .expect("synthesize on noise");
    assert_eq!(disp.cv_folds, 5);
    assert!(
        !disp.passes_anti_overfit_cv,
        "random noise unexpectedly passed CV: cv={} vs single_best={}",
        disp.cv_dispatched_cost_ms, disp.best_single_solver_cost_ms
    );
}

#[test]
fn cegis_anytime_timeout_kills_infinite_python_loop() {
    let verifier = DualOracleVerifier::new(OracleConfig {
        hard_timeout: Duration::from_millis(100),
        anytime_mult: 4.0,
        grace_period: Duration::from_millis(25),
        max_capture_bytes: 64 * 1024,
        certificate_verifier: None,
        ..OracleConfig::default()
    });

    assert_eq!(verifier.anytime_timeout(2.0), Duration::from_millis(50));
    assert_eq!(verifier.anytime_timeout(20.0), Duration::from_millis(80));
    assert_eq!(verifier.anytime_timeout(500.0), Duration::from_millis(100));

    assert!((complexity_regret(40.0, &[10.0, 25.0]) - 4.0).abs() < 1e-9);
    assert!((complexity_regret(2.5, &[0.2]) - 2.5).abs() < 1e-9);

    let seed = CommandTarget::new("python3", vec!["-c".into(), "print('ok')".into()]);
    let hang_cand = CommandTarget::new("python3", vec!["-c".into(), "while True: pass".into()]);

    let start = Instant::now();
    let report = verifier
        .verify(&seed, &hang_cand, b"payload\n")
        .expect("verify timeout blowup");
    let wall_ms = start.elapsed().as_millis();

    assert!(matches!(report.verdict, CegisVerdict::TimeoutBlowup { .. }));
    assert!(report.is_counterexample());
    assert!(
        report.candidate_wall_ms < 1_500.0 && wall_ms < 1_500,
        "process-group kill took too long: cand={}ms total={}ms",
        report.candidate_wall_ms,
        wall_ms
    );
}

#[test]
fn cegis_ddmin_shrinks_fifty_line_input_and_archives_smoke_fixture() {
    let seed_script = r#"
import sys
nums = [int(tok) for line in sys.stdin for tok in line.split()]
print("SUM", sum(nums))
"#;
    let buggy_wrong_output = r#"
import sys
nums = [int(tok) for line in sys.stdin for tok in line.split()]
if any(x >= 50 for x in nums):
    print("SUM", sum(nums) + 1)
else:
    print("SUM", sum(nums))
"#;
    let buggy_crash = r#"
import sys
nums = [int(tok) for line in sys.stdin for tok in line.split()]
if any(x >= 50 for x in nums):
    raise RuntimeError("boom")
print("SUM", sum(nums))
"#;

    let mut lines: Vec<String> = (1..=50).map(|i| format!("{}", (i % 10) + 1)).collect();
    lines[36] = "100000".to_owned();
    let failing_input = format!("{}\n", lines.join("\n"));
    assert_eq!(failing_input.lines().count(), 50);

    let verifier = DualOracleVerifier::new(OracleConfig {
        hard_timeout: Duration::from_secs(2),
        anytime_mult: 10.0,
        grace_period: Duration::from_millis(25),
        max_capture_bytes: 64 * 1024,
        certificate_verifier: None,
        ..OracleConfig::default()
    });
    let shrinker = CounterexampleShrinker::new(ShrinkerConfig {
        max_oracle_evals: 200,
        preserve_exact_failure_kind: true,
    });

    let seed = CommandTarget::new("python3", vec!["-c".into(), seed_script.into()]);
    let wrong_cand = CommandTarget::new("python3", vec!["-c".into(), buggy_wrong_output.into()]);
    let crash_cand = CommandTarget::new("python3", vec!["-c".into(), buggy_crash.into()]);

    let shrunk_wrong = shrinker
        .shrink(&verifier, &seed, &wrong_cand, failing_input.as_bytes())
        .expect("shrink wrong output")
        .expect("counterexample expected");
    let shrunk_text = shrunk_wrong.input_utf8_lossy();
    let shrunk_lines: Vec<&str> = shrunk_text.lines().collect();
    assert!(
        (1..=2).contains(&shrunk_lines.len()),
        "expected 1-2 lines after ddmin, got {shrunk_lines:?}"
    );
    assert_eq!(shrunk_text.trim(), "50");
    assert_eq!(shrunk_wrong.verdict_kind, "wrong_output");
    assert_eq!(shrunk_wrong.expected_seed_stdout, b"SUM 50\n");

    let shrunk_crash = shrinker
        .shrink(&verifier, &seed, &crash_cand, failing_input.as_bytes())
        .expect("shrink crash")
        .expect("crash counterexample expected");
    assert_eq!(shrunk_crash.input_utf8_lossy().trim(), "50");
    assert_eq!(shrunk_crash.verdict_kind, "crash");

    // Verify bounded SHA-256 deduplicated Hall-of-Fame archive + serde round-trip.
    let mut archive = CounterexampleArchive::new(2);
    assert!(archive.insert(shrunk_wrong.clone()));
    // Duplicate bytes must be deduplicated even with stale input_sha256.
    let mut duplicate = shrunk_wrong;
    duplicate.input_sha256 = "stale".to_owned();
    assert!(!archive.insert(duplicate));
    assert_eq!(archive.len(), 1);

    let json = serde_json::to_string(&archive).expect("serialize archive");
    let restored: CounterexampleArchive = serde_json::from_str(&json).expect("deserialize archive");
    assert_eq!(
        restored.smoke_fixtures(),
        vec![(b"50\n".to_vec(), b"SUM 50\n".to_vec())]
    );
}

#[test]
fn cegis_certificate_verifier_accepts_equivalent_and_rejects_invalid() {
    let cert_script = r#"
import os, sys
raw_in = open(os.environ["CEGIS_INPUT_PATH"], "rb").read().decode()
target = sum(int(x) for x in raw_in.split())
cand_vals = [int(x) for x in sys.stdin.read().split()]
if sum(cand_vals) == target:
    sys.exit(0)
sys.stderr.write("sum mismatch")
sys.exit(1)
"#;
    let verifier = DualOracleVerifier::new(OracleConfig {
        hard_timeout: Duration::from_secs(2),
        anytime_mult: 10.0,
        grace_period: Duration::from_millis(25),
        max_capture_bytes: 64 * 1024,
        certificate_verifier: Some(CommandTarget::new(
            "python3",
            vec!["-c".into(), cert_script.into()],
        )),
        ..OracleConfig::default()
    });

    let seed = CommandTarget::new("python3", vec!["-c".into(), "print('10')".into()]);
    let alt_ok = CommandTarget::new("python3", vec!["-c".into(), "print('4 6')".into()]);
    let alt_bad = CommandTarget::new("python3", vec!["-c".into(), "print('4 5')".into()]);

    let ok_rep = verifier
        .verify(&seed, &alt_ok, b"2 8\n")
        .expect("verify ok");
    assert!(ok_rep.is_verified());

    let bad_rep = verifier
        .verify(&seed, &alt_bad, b"2 8\n")
        .expect("verify bad");
    assert!(matches!(
        bad_rep.verdict,
        CegisVerdict::CertificateRejected { .. }
    ));
    assert!(bad_rep.is_counterexample());
}
