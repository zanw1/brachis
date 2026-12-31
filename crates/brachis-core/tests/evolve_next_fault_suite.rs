//! Regression and fault-injection test suite covering all 7 `Brachis` production bottlenecks.

use std::collections::BTreeMap;
use std::time::Duration;

use brachis_core::config::Preset;
use brachis_core::eval::{
    DecomposedTiming, FinalRegimeSpec, GlobalBenchmarkLease, HedgedEbConfig, HedgedEbSequence,
    IsolationConfig, docker_resource_args, hodges_lehmann_shift, simulate_final_regime,
    yuen_paired_trimmed_ttest,
};
use brachis_core::governor::{
    AttributionOutcome, BytecodePolicy, ChangeManifest, FirstOrderObservation, PlanSearchTree,
    PredictedDirection, SupernetTier, TaskProfileInput, VoiStoppingInput, audit_python_sources,
    build_task_profile, evaluate_bytecode_policy, evaluate_voi_stop, verify_change_manifest,
};
use brachis_core::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, MeasurementTensor,
};
use brachis_core::portfolio::{
    DispatchTargetLang, DispatcherConfig, DispatcherSynthesizer, PortfolioMember,
    emit_inlined_single_file_python,
};
use chrono::Utc;
use uuid::Uuid;

fn mk_eval_report(primary: f64, solve_ms: f64, compile_ms: f64) -> EvalReport {
    let mut measurements = MeasurementTensor::default();
    measurements
        .phase_breakdown_ms
        .insert("solve".to_owned(), solve_ms);
    measurements.compile_tax_ms = Some(compile_ms);
    measurements.runtime_ms = Some(solve_ms + compile_ms);
    EvalReport {
        candidate_id: CandidateId::from_uuid(Uuid::now_v7()),
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(primary),
        measurements,
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: (solve_ms + compile_ms) as u64,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

#[test]
fn fault_1_supernet_eta_routing_and_plan_search_two_stage() {
    let kws = vec!["subset-sum".to_owned(), "bitmask".to_owned()];
    let profile = build_task_profile(TaskProfileInput {
        problem_keywords: &kws,
        compile_tax_pct: 31.0,
        instance_count: 10,
        instance_cost_cv: 0.2,
        max_integer_bits: 64,
        incumbent_steady_ms: Some(250.0),
        target_steady_ms: Some(143.3),
        stagnation_steps: 0,
        matched_card_ids: &[],
    });
    assert_eq!(profile.supernet_tier, SupernetTier::ConceptDiscovery);
    assert!(profile.gap_ratio_eta.unwrap() > 1.35);

    let mut tree = PlanSearchTree::default();
    let err = tree.submit_observations(
        vec![FirstOrderObservation {
            id: "o1".to_owned(),
            statement: "only one short observation".to_owned(),
            algebraic_basis: String::new(),
        }],
        6,
    );
    assert!(err.is_err(), "fewer than 3 observations must be rejected");

    let count = tree
        .submit_observations(
            vec![
                FirstOrderObservation {
                    id: "o1".to_owned(),
                    statement: "greedy break horizon bounds optimal cardinality tightly".to_owned(),
                    algebraic_basis: "Pisinger balanced core".to_owned(),
                },
                FirstOrderObservation {
                    id: "o2".to_owned(),
                    statement: "modular residue class filter kills 85% random inputs".to_owned(),
                    algebraic_basis: "pigeonhole gcd probe".to_owned(),
                },
                FirstOrderObservation {
                    id: "o3".to_owned(),
                    statement: "keep inner kernel locals <= 16 for LOAD_FAST_LOAD_FAST".to_owned(),
                    algebraic_basis: "CPython 3.13 superinstruction slots".to_owned(),
                },
            ],
            6,
        )
        .expect("valid observations");
    assert!(count >= 3);
    assert!(tree.next_sketch().is_some());
}

#[test]
fn fault_2_portfolio_compile_tax_and_single_file_inline_emission() {
    let mut fast = BTreeMap::new();
    let mut heavy = BTreeMap::new();
    let mut features = BTreeMap::new();
    for i in 0..10 {
        let id = format!("inst_{i:02}");
        if i < 8 {
            fast.insert(id.clone(), 5.0);
            heavy.insert(id.clone(), 40.0);
        } else {
            fast.insert(id.clone(), 50.0);
            heavy.insert(id.clone(), 12.0);
        }
        features.insert(id, BTreeMap::from([("size".to_owned(), i as f64)]));
    }
    let members = vec![
        PortfolioMember::new("fast", "Fast", fast),
        PortfolioMember::new("heavy", "Heavy", heavy),
    ];
    let synth = DispatcherSynthesizer::new(DispatcherConfig {
        max_depth: 2,
        lambda_leaf: 0.5,
        compile_tax_per_extra_member_ms: 500.0,
        feature_cost_ms: BTreeMap::new(),
        min_leaf_support_override: Some(2),
    });
    let disp = synth
        .synthesize(&members, &features, DispatchTargetLang::Python)
        .expect("synthesize");
    // Prohibitive compile tax per extra specialist must reject multi-specialist CV pass.
    assert!(!disp.passes_anti_overfit_cv);

    let inlined = emit_inlined_single_file_python(
        &disp,
        &BTreeMap::from([
            (
                "fast".to_owned(),
                "def solve(x):\n    return x\n".to_owned(),
            ),
            (
                "heavy".to_owned(),
                "def solve(x):\n    return x + 1\n".to_owned(),
            ),
        ]),
    );
    assert!(!inlined.contains("exec("));
    assert!(inlined.contains("def dispatch_specialist"));
}

#[test]
fn fault_3_bytecode_audit_flags_overflow_lfc_and_raw_split() {
    let mut src = String::from("def bloated(x):\n");
    for i in 0..20 {
        src.push_str(&format!("    v{i} = x + {i}\n"));
    }
    src.push_str("    if x:\n        y = v19\n    data = open('in').read().split()\n");
    src.push_str("    for _ in range(2):\n        for _ in range(2):\n            pass\n");
    src.push_str("    return (y if x else 0) + len(data)\n");

    let files = BTreeMap::from([("main.py".to_owned(), src)]);
    let report = audit_python_sources(&files, "python3", Duration::from_secs(5));
    assert!(!report.skipped);
    assert!(!report.raw_split_sites.is_empty());

    let verdict = evaluate_bytecode_policy(
        &report,
        &BytecodePolicy {
            enforce_hard: true,
            max_hot_locals: 16,
            forbid_load_fast_check_in_hot: true,
            max_compile_tax_bytes: Some(256),
            forbid_raw_split: true,
            hot_function_names: Vec::new(),
        },
    );
    assert!(!verdict.hard_violations.is_empty());
}

#[test]
fn fault_4_hedged_eb_futility_yuen_and_final_regime_cliff() {
    let mut seq = HedgedEbSequence::new(
        HedgedEbConfig {
            alpha: 0.05,
            bet_cap: 0.75,
            scale_bound: 10.0,
            min_pairs: 4,
            max_pairs: 20,
        },
        10.0,
    );
    for _ in 0..6 {
        seq.observe(-9.0);
    }
    assert!(seq.is_futile_early(0.15, 0.85, 4));

    let cand = [10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7, 10.8, 10.9];
    let base = [9.0, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 200.0];
    let yuen = yuen_paired_trimmed_ttest(&cand, &base, 0.10, 0.05).expect("yuen result");
    assert!(yuen.trimmed_mean_diff > 0.0);
    assert!(yuen.p_one_sided_gt < 0.05);
    let hl = hodges_lehmann_shift(&[1.0, 1.0, 1.0, -50.0]).expect("hl");
    assert!(hl > 0.0);

    let sim = simulate_final_regime(
        &FinalRegimeSpec::default(),
        DecomposedTiming {
            compile_load_ms_per_proc: 12.0,
            solve_ms_per_instance: 0.08,
            source_bytes: 18_000,
        },
        Some(143.3),
        true,
    );
    assert!(sim.final_win_prob.unwrap() < 0.5);
    assert!(!sim.meets_confidence_gate);
}

#[test]
fn fault_5_and_6_voi_stop_and_two_bit_accidental_noise_win() {
    let (stop_open, _) = evaluate_voi_stop(VoiStoppingInput {
        recent_best_rel_gain: 0.001,
        effective_eval_ratio: 0.9,
        valid_evals_since_champion: 20,
        patience: 12,
        gap_ratio_eta: Some(1.6),
        final_win_prob: Some(0.1),
        marginal_eval_cost_usd: 0.05,
        rival_submitted_earlier: true,
    });
    assert!(!stop_open);

    let (stop_done, _) = evaluate_voi_stop(VoiStoppingInput {
        recent_best_rel_gain: 0.0001,
        effective_eval_ratio: 0.85,
        valid_evals_since_champion: 10,
        patience: 12,
        gap_ratio_eta: Some(1.01),
        final_win_prob: Some(0.98),
        marginal_eval_cost_usd: 0.1,
        rival_submitted_earlier: true,
    });
    assert!(stop_done);

    let manifest = ChangeManifest {
        target_phase_or_cluster: "phase:solve".to_owned(),
        predicted_metric: "phase:solve".to_owned(),
        predicted_direction: PredictedDirection::Decrease,
        min_expected_delta_pct: 4.0,
        causal_mechanism: "inline inner loop into 14 local slots".to_owned(),
    };
    let base = mk_eval_report(-120.0, 90.0, 10.0);
    let noisy = mk_eval_report(-110.0, 90.0, 10.0);
    let attr = verify_change_manifest(&manifest, Some(&base), &noisy, true);
    assert_eq!(attr.outcome, AttributionOutcome::AccidentalNoiseWin);
}

#[test]
fn fault_7_global_flock_serialization_and_docker_resource_args() {
    let dir = std::env::temp_dir().join(format!("evolve-next-lock-{}", Uuid::now_v7().simple()));
    let lock_path = dir.join("bench.lock");
    let first = GlobalBenchmarkLease::acquire(&lock_path, Duration::from_secs(2)).expect("lock 1");
    let second = GlobalBenchmarkLease::acquire(&lock_path, Duration::from_millis(80));
    assert!(
        second.is_err(),
        "second exclusive lease must block until first drops"
    );
    drop(first);
    let reacquired =
        GlobalBenchmarkLease::acquire(&lock_path, Duration::from_secs(1)).expect("lock 2");
    drop(reacquired);
    if let Err(err) = std::fs::remove_dir_all(&dir) {
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
    }

    let iso = IsolationConfig::default();
    let args = docker_resource_args(
        iso.docker_cpus,
        iso.docker_memory_mb,
        Some(iso.docker_pids_limit),
        Some("0"),
        true,
    );
    assert!(args.iter().any(|a| a.starts_with("--cpus=")));
    assert!(args.iter().any(|a| a.starts_with("--memory=")));
    assert!(args.iter().any(|a| a.starts_with("--pids-limit=")));
    assert!(args.iter().any(|a| a == "--cpuset-cpus=0"));
    assert_eq!(Preset::all().len(), 4);
}
