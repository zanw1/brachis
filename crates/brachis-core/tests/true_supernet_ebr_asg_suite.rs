//! Mathematical and Governor integration tests for `Brachis True Supernet`:
//! - EBR unit-RMS sphere projection, tangent-gradient orthogonality, BCE early-stop calibration,
//!   and SXM 75%-quota reset.
//! - ASG right-congruence automaton `|Q| <= |A| + 1`, cycle interception, `<= 240B` compact digest,
//!   and cross-run SQLite prior round-trip.
//! - `e-LOND` online FDR control under correlated nulls (200 trials) and `ShiryaevRobertsDetector`
//!   `1.4x` baseline anchor drift recalibration inside `Governor`.
//! - Cranelift-style `aegraph` 16-slot CPython rematerialization + `LOAD_FAST_CHECK` pre-init and
//!   `AutoFolio` `n = 4..8` LOOCV beating single-best.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use chrono::Utc;
use uuid::Uuid;

use brachis_core::config::{EvolutionConfig, Preset};
use brachis_core::eqsat::{
    AegraphLang, ElaborationConfig, elaborate_aegraph, lift_function_from_source,
};
use brachis_core::eval::{
    DEFAULT_CALIBRATOR_KAPPA, ELondConfig, ELondController, p_value_to_conservative_e_value,
};
use brachis_core::governor::Governor;
use brachis_core::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, IslandId,
    MeasurementTensor, Proposal, VariationOpKind,
};
use brachis_core::portfolio::{AutoFolioConfig, PortfolioMember, evaluate_autofolio_loocv};
use brachis_core::supernet::{
    AsgAutomaton, ENERGY_DIM, EbrEnergyState, MINIMAL_PROMPT_MAX_LEN, TrueSupernetMode,
    project_rms_sphere,
};

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("evolve-true-supernet-{label}-{}", Uuid::now_v7()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn make_proposal(code: &str, op: VariationOpKind, parent_id: Option<CandidateId>) -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: op,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: Some("true supernet verification".to_owned()),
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
    }
}

fn make_report_with_baseline(
    cid: CandidateId,
    score: f64,
    baseline_samples: Vec<f64>,
) -> EvalReport {
    let mut scalar_scores = BTreeMap::new();
    scalar_scores.insert("combined_score".to_owned(), score);
    let mut sample_stats = BTreeMap::new();
    sample_stats.insert(
        "runtime_ms".to_owned(),
        brachis_core::model::SampleStats {
            count: baseline_samples.len(),
            samples: baseline_samples.clone(),
            ..brachis_core::model::SampleStats::default()
        },
    );
    EvalReport {
        candidate_id: cid,
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(score),
        measurements: MeasurementTensor {
            scalar_scores,
            sample_stats,
            paired_baseline_samples: baseline_samples,
            runtime_ms: Some(12.0),
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 12,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

#[test]
fn ebr_rms_sphere_tangent_orthogonality_bce_calibration_and_sxm_quota() {
    let raw = [3.0, -2.0, 0.5, 4.0, -1.0, 2.5, 0.25, 1.5];
    let z = project_rms_sphere(raw);
    let rms = (z.iter().map(|v| v * v).sum::<f64>() / ENERGY_DIM as f64).sqrt();
    assert!((rms - 1.0).abs() < 1e-12, "expected unit RMS, got {rms}");

    let mut ebr = EbrEnergyState::new();
    let tg = ebr.tangent_grad(&z);
    let dot: f64 = z.iter().zip(tg.iter()).map(|(a, b)| a * b).sum();
    assert!(
        dot.abs() < 1e-10,
        "tangent gradient must be orthogonal to sphere point z, dot={dot}"
    );

    // Flat trajectory with NO verified gains must NEVER permit early stopping.
    for _ in 0..5 {
        ebr.record_step(0, z, Some("stalled_niche".to_owned()), Some(false));
    }
    assert!(
        !ebr.can_early_stop(0),
        "flat unimproved basin must not trigger early stop"
    );

    // Flat trajectory with verified gains and BCE calibration qualifies once converged.
    let mut ebr_good = EbrEnergyState::new();
    ebr_good.tau_grad = 100.0;
    for _ in 0..5 {
        ebr_good.record_step(1, z, Some("winning_niche".to_owned()), Some(true));
    }
    assert!(
        ebr_good.can_early_stop(1),
        "calibrated flat basin with verified gains should permit early stop"
    );

    // SXM 75% quota pool clears automatically once assigned/total >= 3/4.
    let all_niches: Vec<String> = (0..4).map(|i| format!("niche_{i}")).collect();
    let mut seen = Vec::new();
    for i in 0..3 {
        let picked = ebr
            .assign_reverse_sxm(i, std::slice::from_ref(&all_niches[i]), &all_niches)
            .expect("assign niche");
        seen.push(picked);
    }
    assert_eq!(seen.len(), 3);
    assert!(
        ebr.sxm_assigned_niches.is_empty(),
        "3/4 = 75% quota must reset SXM assigned pool"
    );
}

#[test]
fn asg_quotient_bound_cycle_intercept_digest_and_sqlite_prior_roundtrip() {
    let dir = temp_dir("asg-prior");
    let db_path = dir.join("supernet_priors.db");
    let mut asg = AsgAutomaton::new();
    let traces = vec![
        vec![
            "profile:ok".to_owned(),
            "pivot:win".to_owned(),
            "refine:win".to_owned(),
        ],
        vec![
            "profile:ok".to_owned(),
            "pivot:stag".to_owned(),
            "eqsat:noop".to_owned(),
        ],
        vec![
            "profile:ok".to_owned(),
            "pivot:win".to_owned(),
            "cegis:ok".to_owned(),
        ],
    ];
    asg.rebuild_from_traces(&traces, &[true, false, true]);
    assert!(
        asg.states.len() <= 19,
        "|Q| must be bounded by |A| + 1, got {}",
        asg.states.len()
    );

    let cyclic_trace = vec![
        "pivot:stag".to_owned(),
        "eqsat:noop".to_owned(),
        "pivot:stag".to_owned(),
        "eqsat:noop".to_owned(),
        "pivot:stag".to_owned(),
        "eqsat:noop".to_owned(),
    ];
    let verdict = asg.monitor(&cyclic_trace);
    assert!(verdict.anomaly_alert, "cycle trace must raise anomaly");
    assert!(
        !verdict.tabu_symbols.is_empty(),
        "cycle trace must emit tabu symbols"
    );
    assert!(
        verdict.minimal_prompt.len() <= MINIMAL_PROMPT_MAX_LEN,
        "ASG-minimal digest must be <= {MINIMAL_PROMPT_MAX_LEN} bytes, got {}",
        verdict.minimal_prompt.len()
    );

    asg.save_global_prior(&db_path).expect("save prior");
    let mut restored = AsgAutomaton::new();
    let merged = restored
        .load_and_merge_global_prior(&db_path)
        .expect("load prior");
    assert!(merged > 0, "expected merged prior rows > 0");
    for (src, dst_map) in &asg.pos_counts {
        for (dst, &cnt) in dst_map {
            assert_eq!(restored.pos_counts[src][dst], cnt);
        }
    }
    for (src, dst_map) in &restored.pos_counts {
        for (dst, &cnt) in dst_map {
            let orig = asg
                .pos_counts
                .get(src)
                .and_then(|m| m.get(dst))
                .copied()
                .unwrap_or(0.0);
            assert_eq!(cnt, orig);
        }
    }

    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}

#[test]
fn elond_controls_correlated_null_fdr_across_200_trials() {
    // Correlated null simulation: shared latent shock rho=0.6 across 25 sequential hypotheses.
    let trials = 200usize;
    let steps = 25usize;
    let rho = 0.6_f64;
    let sqrt_rho = rho.sqrt();
    let sqrt_rem = (1.0 - rho).sqrt();
    let mut rng_state = 0x51A9_2345_DEAD_BEEFu64;
    let mut next_normal = || -> f64 {
        let mut next_u = || -> f64 {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((rng_state >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
        };
        let (u1, u2) = (next_u(), next_u());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };

    let mut fdp_sum = 0.0;
    for _ in 0..trials {
        let mut ctrl = ELondController::new(ELondConfig {
            alpha: 0.05,
            ..ELondConfig::default()
        });
        let common = next_normal();
        let mut false_disc = 0usize;
        for _ in 0..steps {
            let z = sqrt_rho * common + sqrt_rem * next_normal();
            // One-sided standard normal p-value approximation via erfc-free tail bound.
            let p = 0.5 * libm_erfc(z / std::f64::consts::SQRT_2);
            let e = p_value_to_conservative_e_value(p, DEFAULT_CALIBRATOR_KAPPA);
            if ctrl.test_e_value(e).rejected {
                false_disc += 1;
            }
        }
        if false_disc > 0 {
            fdp_sum += 1.0;
        }
    }
    let empirical_fdr = fdp_sum / trials as f64;
    assert!(
        empirical_fdr <= 0.05,
        "e-LOND empirical FDR under rho=0.6 correlated nulls exceeded 0.05: {empirical_fdr:.4}"
    );
}

fn libm_erfc(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error <= 1.5e-7).
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let r = poly * (-x * x).exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

#[tokio::test]
async fn governor_drift_detector_recalibrates_on_shift_and_persists_supernet_state() {
    let dir = temp_dir("gov-drift");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("drift-supernet".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    cfg.metrology.enable_drift_detector = true;
    cfg.metrology.enable_supernet_priors = true;

    let mut gov = Governor::init_run(cfg).await.expect("init run");
    let run_id = gov.run_id().clone();
    // Default mode is LightweightBandit (skips per-commit EBR sphere gradient calibration).
    assert_eq!(
        gov.true_supernet().mode,
        TrueSupernetMode::LightweightBandit
    );

    let seed = make_proposal("def solve(x):\n    return x\n", VariationOpKind::Seed, None);
    let seed_rep = make_report_with_baseline(seed.id, 1.0, vec![100.0, 100.5]);
    let _c0 = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed commit");
    assert_eq!(
        gov.true_supernet().ebr.updates_applied,
        0,
        "LightweightBandit default must skip per-commit EBR sphere calibration"
    );
    assert_eq!(
        gov.true_supernet().dag_policy.unmatched_commits,
        0,
        "ticketless seed commit must not increment unmatched_commits"
    );
    assert!(gov.true_supernet().automaton.states.len() >= 2);

    // Clean ticketed commit via `next_task()` after seed must ALSO keep unmatched_commits == 0.
    let ticket = gov.next_task().expect("next_task");
    let mut ticketed = make_proposal(
        "def solve(x):\n    return x + 100\n",
        VariationOpKind::Diff,
        gov.progress().best_candidate_id,
    );
    ticketed.ticket_id = Some(ticket.ticket_id);
    let ticketed_rep = make_report_with_baseline(ticketed.id, 1.02, vec![100.0, 100.2]);
    let _ct = gov
        .evaluate_and_commit(ticketed, Some(ticketed_rep))
        .await
        .expect("ticketed commit");
    assert_eq!(
        gov.true_supernet().dag_policy.unmatched_commits,
        0,
        "clean ticketed run after seed must keep unmatched_commits == 0"
    );
    assert!(
        gov.true_supernet().dag_policy.updates_applied >= 1,
        "clean ticketed run must credit dag_policy via matched ticket"
    );
    // Explicitly opt into FullTelemetry to verify EBR calibration + persistence round-trip.
    gov.set_supernet_mode(TrueSupernetMode::FullTelemetry);

    let mut saw_drift = false;
    let mut parent = gov.progress().best_candidate_id;
    for step in 0..8 {
        let p = make_proposal(
            &format!("def solve(x):\n    return x + {step}\n"),
            VariationOpKind::Diff,
            parent,
        );
        // Sustained 1.4x anchor shift simulating host thermal throttling / load jump.
        let r = make_report_with_baseline(p.id, 1.0 + 0.01 * step as f64, vec![140.0, 141.0]);
        let committed = gov.evaluate_and_commit(p, Some(r)).await.expect("commit");
        if committed
            .report
            .measurements
            .scalar_scores
            .get("drift_recalibrated")
            .copied()
            .unwrap_or(0.0)
            > 0.0
        {
            saw_drift = true;
        }
        if committed.acceptance.stepping_stone_admitted || committed.acceptance.champion_promoted {
            parent = Some(committed.candidate_id);
        }
    }
    assert!(
        saw_drift,
        "Shiryaev-Roberts / CUSUM e-detector must trigger recalibration on sustained 1.4x shift"
    );
    let saved_updates = gov.true_supernet().ebr.updates_applied;
    assert!(
        saved_updates >= 1,
        "FullTelemetry mode must apply EBR sphere updates across commits"
    );
    let saved_states = gov.true_supernet().automaton.states.len();
    drop(gov);

    let reopened = Governor::open_run(&dir, run_id).await.expect("reopen run");
    assert_eq!(
        reopened.true_supernet().mode,
        TrueSupernetMode::FullTelemetry
    );
    assert_eq!(reopened.true_supernet().ebr.updates_applied, saved_updates);
    assert_eq!(
        reopened.true_supernet().automaton.states.len(),
        saved_states
    );

    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}

#[test]
fn aegraph_remat_preinit_and_autofolio_loocv_beat_single_best() {
    let py_src = "\
def crowded(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, arr, k, flag):
    out = []
    for x in arr:
        mask = (1 << k) - 1
        if flag:
            acc = x & mask
        out.append(acc)
    return out
";
    let func = lift_function_from_source(py_src, "crowded", AegraphLang::Python).expect("lift");
    let report = elaborate_aegraph(&func, &ElaborationConfig::default());
    assert!(
        report.rematerialized_count >= 1,
        "expected 16-slot rematerialization: {report:?}"
    );
    assert!(
        report.load_fast_check_preinits >= 1,
        "expected conditional LOAD_FAST_CHECK pre-init: {report:?}"
    );

    let (mut m_a, mut m_b, mut feats) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for i in 0..8 {
        let id = format!("inst_{i}");
        let density = if i < 4 { i as f64 } else { 20.0 + i as f64 };
        m_a.insert(id.clone(), if i < 4 { 1.0 } else { 90.0 });
        m_b.insert(id.clone(), if i < 4 { 95.0 } else { 1.5 });
        feats.insert(id, BTreeMap::from([("density".to_owned(), density)]));
    }
    let members = vec![
        PortfolioMember::new("sparse", "Sparse", m_a),
        PortfolioMember::new("dense", "Dense", m_b),
    ];
    let af = evaluate_autofolio_loocv(&members, &feats, &AutoFolioConfig::default());
    assert_eq!(af.fold_count, 8);
    assert!(af.beats_single_best, "expected AutoFolio LOOCV win: {af:?}");
    assert!(af.loocv_cost_ms < af.single_best_cost_ms);
}
