//! Unit tests for 3-layer orthogonal acceptance gates, e-process epochs, and e-LOND rollback.

use std::collections::BTreeMap;

use chrono::Utc;

use crate::config::{EvolutionConfig, Preset};
use crate::eval::compute_sample_stats;
use crate::governor::Governor;
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, IslandId,
    MeasurementTensor, Proposal, VariationOpKind,
};

use super::acceptance::INTERNAL_FDR_DISCOVERY_STEP_KEY;
use super::acceptance_diagnostics::extract_eprocess_deltas;

fn mk_prop(code: &str, op: VariationOpKind, parent_id: Option<CandidateId>) -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: op,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("solve.py".to_owned()),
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

fn mk_score_report(id: CandidateId, score: f64, extra: &[(&str, f64)]) -> EvalReport {
    let mut scalar_scores = BTreeMap::from([("combined_score".to_owned(), score)]);
    for &(k, v) in extra {
        scalar_scores.insert(k.to_owned(), v);
    }
    EvalReport {
        candidate_id: id,
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(score),
        measurements: MeasurementTensor {
            scalar_scores,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 1,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

#[tokio::test]
async fn p2_1b_reads_fallback_sequential_e_value_and_p1_3_observes_negative_symmetrically() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-acceptance-round2-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::MicroKernel);
    cfg.database.disable_novelty_gate = true;
    cfg.metrology.enable_online_fdr = true;
    let mut gov = Governor::init_run(cfg).await.expect("init");

    let seed = mk_prop("def solve(): return 1\n", VariationOpKind::Seed, None);
    let seed_rep = mk_score_report(seed.id, 1.0, &[]);
    let sc = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");

    // Negative 3-sample candidate submitted while eproc.steps() == 0 must observe all 3 samples (n:n).
    let neg = mk_prop(
        "def solve(): return 0\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let neg_samples = vec![0.4, 0.5, 0.6];
    let mut neg_rep = mk_score_report(neg.id, 0.5, &[]);
    neg_rep.measurements.sample_stats.insert(
        "combined_score".to_owned(),
        compute_sample_stats(&neg_samples),
    );
    neg_rep.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 6}));
    let _ = gov
        .evaluate_and_commit(neg, Some(neg_rep))
        .await
        .expect("neg");
    assert_eq!(gov.eprocess().unwrap().state().0, 3);
    assert!(gov.eprocess().unwrap().state().1 < 0.0);

    // Explicit paired 4-sample candidate with abba_optional_stopping=1.0 and NO pre-populated
    // sequential_e_value: Rust fallback populates sequential_e_value (> 1.0), and because
    // primary optional-stopping threshold (1/alpha = 20) is not yet crossed, e-LOND MUST NOT step!
    let cand = mk_prop(
        "def solve(): return 5\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let c_samps = vec![5.0, 5.1, 5.2, 5.05];
    let b_samps = vec![1.0, 1.05, 0.98, 1.02];
    let mut cand_rep = mk_score_report(cand.id, 5.09, &[("abba_optional_stopping", 1.0)]);
    cand_rep.measurements.sample_stats.insert(
        "paired_candidate_samples".to_owned(),
        compute_sample_stats(&c_samps),
    );
    cand_rep.measurements.paired_baseline_samples = b_samps;
    cand_rep.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 8}));
    let committed = gov
        .evaluate_and_commit(cand, Some(cand_rep))
        .await
        .expect("cand");
    let seq_e = committed.report.measurements.scalar_scores["sequential_e_value"];
    assert!(
        seq_e > 1.0,
        "expected computed fallback sequential_e_value > 1, got {seq_e}"
    );
    assert_eq!(
        gov.online_fdr().tests_run(),
        0,
        "e-LOND must not drain alpha-wealth before primary gate passes"
    );

    // Decisive 8-block (16-pair) candidate crossing 1/alpha=20 without pre-populated sequential_e_value
    // MUST feed the computed fallback sequential_e_value straight into Tier 3 e-LOND.
    let strong = mk_prop(
        "def solve(): return 8\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let s_c = vec![
        8.0, 8.1, 8.2, 8.05, 8.15, 7.95, 8.08, 8.12, 8.01, 8.18, 8.04, 8.09, 8.06, 8.11, 8.03, 8.14,
    ];
    let s_b = vec![
        1.0, 1.02, 0.99, 1.01, 1.03, 0.98, 1.00, 1.02, 0.99, 1.01, 1.00, 1.02, 0.99, 1.01, 1.00,
        1.02,
    ];
    let mut strong_rep = mk_score_report(strong.id, 8.08, &[("abba_optional_stopping", 1.0)]);
    strong_rep.measurements.sample_stats.insert(
        "paired_candidate_samples".to_owned(),
        compute_sample_stats(&s_c),
    );
    strong_rep.measurements.paired_baseline_samples = s_b;
    strong_rep.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 32}));
    let strong_committed = gov
        .evaluate_and_commit(strong, Some(strong_rep))
        .await
        .expect("strong");
    let strong_seq_e = strong_committed.report.measurements.scalar_scores["sequential_e_value"];
    let fdr_e = strong_committed.report.measurements.scalar_scores["online_fdr_e_value"];
    assert!(
        strong_seq_e >= 20.0,
        "expected strong 6-block fallback sequential_e_value >= 20.0, got {strong_seq_e}"
    );
    assert!(
        (fdr_e - strong_seq_e).abs() < 1e-12,
        "online_fdr_e_value ({fdr_e}) must read fallback sequential_e_value ({strong_seq_e})"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn epoch_eprocess_controls_left_skewed_null_and_recovers_from_deep_valley() {
    use crate::eval::InfoClockEProcess;

    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let trials = 600usize;
    let mut false_alarms = 0usize;
    for _ in 0..trials {
        let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
        let mut rejected = false;
        for _cand in 0..30 {
            ep.begin_candidate_epoch();
            for _samp in 0..4 {
                let z = if next_u64() % 6 == 0 {
                    -2.236_068_f64
                } else {
                    0.447_213_6_f64
                };
                if ep.observe(z.min(8.0)).rejected_null {
                    rejected = true;
                    break;
                }
            }
            if rejected {
                break;
            }
        }
        if rejected {
            false_alarms += 1;
        }
    }
    let far = false_alarms as f64 / trials as f64;
    assert!(
        far <= 0.075,
        "left-skewed null false-alarm rate {far:.4} exceeded 0.075 ({false_alarms}/{trials})"
    );

    let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
    for _ in 0..15 {
        ep.begin_candidate_epoch();
        for _ in 0..6 {
            let _ = ep.observe(-10.0);
        }
    }
    let snapshot = ep.export_json();
    let mut restored = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
    restored.restore_json(&snapshot);
    assert_eq!(restored.export_json(), snapshot);

    restored.begin_candidate_epoch();
    let mut last = None;
    for _ in 0..6 {
        last = Some(restored.observe(8.0));
    }
    let step = last.expect("breakthrough step");
    assert!(
        step.rejected_null,
        "epoch mixture must recover from deep valley on first breakthrough: {step:?}"
    );
}

#[test]
fn unpaired_eprocess_null_monte_carlo_controls_false_promotions() {
    use crate::eval::InfoClockEProcess;

    let mut seed: u64 = 0x51A7_E0C1_9E37_79B9;
    let mut next_u = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
    };
    let mut next_normal = || {
        let (u1, u2) = (next_u(), next_u());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };

    let trials = 2_000usize;
    let n = 6usize;
    let candidates = 15usize;
    let mut false_promotions = 0usize;
    for _ in 0..trials {
        let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
        let mut rejected = false;
        for _ in 0..candidates {
            let c_vals: Vec<f64> = (0..n).map(|_| 10.0 + next_normal()).collect();
            let b_vals: Vec<f64> = (0..n).map(|_| 10.0 + next_normal()).collect();
            let c_mean = c_vals.iter().sum::<f64>() / n as f64;
            let b_mean = b_vals.iter().sum::<f64>() / n as f64;
            let mut cand_rep = mk_score_report(CandidateId::new(), c_mean, &[]);
            cand_rep
                .measurements
                .sample_stats
                .insert("combined_score".to_owned(), compute_sample_stats(&c_vals));
            let inc_stats =
                BTreeMap::from([("combined_score".to_owned(), compute_sample_stats(&b_vals))]);
            let extracted = extract_eprocess_deltas(&cand_rep, Some(&inc_stats), c_mean, b_mean);
            let scale_factor = extracted.emp_sigma.map_or(1.0, |s| ep.sigma() / s);
            let upper_cap = 8.0 * ep.sigma();
            ep.begin_candidate_epoch();
            let mut last = None;
            for d in extracted.deltas {
                last = Some(ep.observe((d * scale_factor).min(upper_cap)));
            }
            if last.is_some_and(|s| s.rejected_null) {
                rejected = true;
                break;
            }
        }
        false_promotions += usize::from(rejected);
    }
    let fpr = false_promotions as f64 / trials as f64;
    assert!(
        fpr <= 0.055,
        "unpaired i.i.d. N(10,1) n=6 x15 null FPR {fpr:.4} exceeded 0.055 ({false_promotions}/{trials})"
    );
}

#[test]
fn single_scalar_large_magnitude_delta_is_normalized() {
    let rep = mk_score_report(CandidateId::new(), 1005.0, &[]);
    let large = extract_eprocess_deltas(&rep, None, 1005.0, 1000.0);
    assert!(large.emp_sigma.is_none());
    assert!(!large.frozen_incumbent_summary);
    assert_eq!(large.deltas.len(), 1);
    assert!((large.deltas[0] - 0.01).abs() < 1e-12);

    let small = extract_eprocess_deltas(&rep, None, 2.8, 1.0);
    assert!(small.emp_sigma.is_none());
    assert!(!small.frozen_incumbent_summary);
    assert!((small.deltas[0] - 1.8).abs() < 1e-12);
}

#[tokio::test]
async fn finalize_promotion_accounting_resets_only_on_promotion_and_rolls_back_fdr() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-finalize-accounting-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::MicroKernel);
    cfg.metrology.enable_online_fdr = true;
    let mut gov = Governor::init_run(cfg).await.expect("init");

    let _ = gov.eprocess.as_mut().unwrap().observe(3.0);
    let thr = gov.online_fdr.next_e_threshold();
    let d = gov.online_fdr.test_e_value(thr + 1.0);
    assert!(d.rejected && gov.online_fdr.discoveries() == 1);

    let mut report = mk_score_report(
        CandidateId::new(),
        2.0,
        &[
            (INTERNAL_FDR_DISCOVERY_STEP_KEY, d.step as f64),
            ("online_fdr_discoveries", 1.0),
        ],
    );

    gov.finalize_promotion_accounting(&mut report, false);
    assert_eq!(gov.eprocess().unwrap().state().0, 1);
    assert_eq!(gov.online_fdr().discoveries(), 0);
    assert_eq!(
        report
            .measurements
            .scalar_scores
            .get("online_fdr_discoveries"),
        Some(&0.0)
    );
    assert!(
        !report
            .measurements
            .scalar_scores
            .contains_key(INTERNAL_FDR_DISCOVERY_STEP_KEY)
    );

    report
        .measurements
        .scalar_scores
        .insert(INTERNAL_FDR_DISCOVERY_STEP_KEY.to_owned(), 999.0);
    gov.finalize_promotion_accounting(&mut report, true);
    assert_eq!(gov.eprocess().unwrap().state().0, 0);
    assert!(
        !report
            .measurements
            .scalar_scores
            .contains_key(INTERNAL_FDR_DISCOVERY_STEP_KEY)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn full_tier_incumbent_comparison_populates_e_value_fallback() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-evalue-fallback-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    cfg.database.disable_novelty_gate = true;
    cfg.metrology.enable_online_fdr = false;
    let mut gov = Governor::init_run(cfg).await.expect("init");
    assert!(gov.eprocess().is_none());

    let seed = mk_prop("def solve(): return 1\n", VariationOpKind::Seed, None);
    let seed_rep = mk_score_report(seed.id, 1.0, &[]);
    let sc = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");

    let cand = mk_prop(
        "def solve(): return 2\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let cand_rep = mk_score_report(cand.id, 2.0, &[("sequential_e_value", 7.5)]);
    let committed = gov
        .evaluate_and_commit(cand, Some(cand_rep))
        .await
        .expect("cand");
    assert_eq!(
        committed.report.measurements.scalar_scores.get("e_value"),
        Some(&7.5)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn optional_stopping_without_eprocess_or_fdr_enforces_sequential_e_value() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-opt-stop-guard-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    cfg.database.disable_novelty_gate = true;
    cfg.metrology.enable_online_fdr = false;
    let mut gov = Governor::init_run(cfg).await.expect("init");
    assert!(gov.eprocess().is_none());

    let seed = mk_prop("def solve(): return 1\n", VariationOpKind::Seed, None);
    let seed_rep = mk_score_report(seed.id, 1.0, &[]);
    let sc = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");

    let weak = mk_prop(
        "def solve(): return 2\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let weak_rep = mk_score_report(
        weak.id,
        2.0,
        &[("abba_optional_stopping", 1.0), ("sequential_e_value", 3.0)],
    );
    let weak_res = gov
        .evaluate_and_commit(weak, Some(weak_rep))
        .await
        .expect("weak");
    assert!(
        matches!(weak_res.decision, crate::model::GateDecision::Defer { .. }),
        "expected Defer when sequential_e_value=3.0 < 20.0, got {:?}",
        weak_res.decision
    );
    assert!(!weak_res.acceptance.champion_promoted);

    let strong = mk_prop(
        "def solve(): return 3\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let strong_rep = mk_score_report(
        strong.id,
        3.0,
        &[
            ("abba_optional_stopping", 1.0),
            ("sequential_e_value", 25.0),
        ],
    );
    let strong_res = gov
        .evaluate_and_commit(strong, Some(strong_rep))
        .await
        .expect("strong");
    assert!(
        strong_res.acceptance.champion_promoted,
        "expected promotion when sequential_e_value=25.0 >= 20.0, got {:?}",
        strong_res.decision
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn micro_kernel_python_bridge_paired_abba_promotes_breakthrough_single_eval() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-mk-paired-abba-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::MicroKernel);
    cfg.database.disable_novelty_gate = true;
    let mut gov = Governor::init_run(cfg).await.expect("init");

    let seed = mk_prop("def solve(): return 0.5\n", VariationOpKind::Seed, None);
    let seed_rep = mk_score_report(seed.id, 0.50, &[]);
    let sc = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");
    assert!(sc.acceptance.champion_promoted);

    let base_samps = vec![
        0.50, 0.49, 0.51, 0.50, 0.495, 0.505, 0.50, 0.498, 0.502, 0.50, 0.499, 0.501,
    ];
    let cand_samps = vec![
        0.98, 0.97, 0.99, 0.98, 0.975, 0.985, 0.98, 0.978, 0.982, 0.98, 0.979, 0.981,
    ];
    let cand = mk_prop(
        "def solve(): return 0.98\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let mut cand_rep = mk_score_report(
        cand.id,
        0.98,
        &[
            ("sequential_e_value", 61.49),
            ("abba_optional_stopping", 1.0),
        ],
    );
    cand_rep.measurements.sample_stats.insert(
        "paired_candidate_samples".to_owned(),
        compute_sample_stats(&cand_samps),
    );
    cand_rep.measurements.paired_baseline_samples = base_samps;
    cand_rep.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 24}));
    let committed = gov
        .evaluate_and_commit(cand, Some(cand_rep))
        .await
        .expect("cand");
    assert!(
        committed.acceptance.champion_promoted,
        "paired ABBA +96% breakthrough (e=61.49 > 45.72) must promote on first eval: {:?}",
        committed.decision
    );
    assert_eq!(gov.progress().best_score, Some(0.98));
    assert_eq!(
        committed.report.measurements.scalar_scores.get("e_value"),
        Some(&61.49)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn frozen_incumbent_unpaired_monte_carlo_null_fpr_bounded() {
    use crate::eval::InfoClockEProcess;

    let mut seed: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next_u = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
    };
    let mut next_normal = || {
        let (u1, u2) = (next_u(), next_u());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };

    let (trials, candidates, n_b, n_c) = (200usize, 100usize, 8usize, 8usize);
    let mut false_promotions = 0usize;

    for _ in 0..trials {
        let b_vals: Vec<f64> = (0..n_b).map(|_| 10.0 + next_normal()).collect();
        let b_mean = b_vals.iter().sum::<f64>() / n_b as f64;
        let inc_stats =
            BTreeMap::from([("combined_score".to_owned(), compute_sample_stats(&b_vals))]);
        let ep = InfoClockEProcess::new(4.0, 0.05, 1.0, true);
        let mut rejected = false;
        for _ in 0..candidates {
            let c_vals: Vec<f64> = (0..n_c).map(|_| 10.0 + next_normal()).collect();
            let c_mean = c_vals.iter().sum::<f64>() / n_c as f64;
            let mut cand_rep = mk_score_report(CandidateId::new(), c_mean, &[]);
            cand_rep
                .measurements
                .sample_stats
                .insert("combined_score".to_owned(), compute_sample_stats(&c_vals));
            let extracted = extract_eprocess_deltas(&cand_rep, Some(&inc_stats), c_mean, b_mean);
            assert!(extracted.frozen_incumbent_summary);
            assert_eq!(extracted.deltas.len(), 1);
            let scale_factor = extracted.emp_sigma.map_or(1.0, |s| ep.sigma() / s);
            let upper_cap = 8.0 * ep.sigma();
            let mut cand_ep =
                InfoClockEProcess::new(ep.prior_info(), ep.alpha(), ep.sigma(), ep.is_one_sided());
            let mut last = None;
            for d in extracted.deltas {
                last = Some(cand_ep.observe((d * scale_factor).min(upper_cap)));
            }
            if last.is_some_and(|s| s.rejected_null) {
                rejected = true;
                break;
            }
        }
        false_promotions += usize::from(rejected);
    }
    let fpr = false_promotions as f64 / trials as f64;
    assert!(
        fpr <= 0.05,
        "frozen-incumbent null FPR {fpr:.4} exceeded 0.05 ({false_promotions}/{trials})"
    );

    let dir = std::env::temp_dir().join(format!(
        "evolve-frozen-inc-gov-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::MicroKernel);
    cfg.database.disable_novelty_gate = true;
    cfg.metrology.enable_online_fdr = false;
    let mut gov = Governor::init_run(cfg).await.expect("init");

    let b_vals = vec![9.5, 9.8, 10.1, 10.2, 9.9, 10.0, 10.3, 10.2];
    let seed = mk_prop("def solve(): return 10\n", VariationOpKind::Seed, None);
    let mut seed_rep = mk_score_report(seed.id, 10.0, &[]);
    seed_rep
        .measurements
        .sample_stats
        .insert("combined_score".to_owned(), compute_sample_stats(&b_vals));
    let sc = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");
    let c_vals = vec![10.1, 10.2, 10.3, 10.15, 10.25, 10.2, 10.1, 10.3];
    let cand = mk_prop(
        "def solve(): return 10.2\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    let mut cand_rep = mk_score_report(cand.id, 10.2, &[]);
    cand_rep
        .measurements
        .sample_stats
        .insert("combined_score".to_owned(), compute_sample_stats(&c_vals));
    let res = gov
        .evaluate_and_commit(cand, Some(cand_rep))
        .await
        .expect("cand");
    assert!(!res.acceptance.champion_promoted);
    assert_eq!(gov.eprocess().unwrap().state().0, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn online_fdr_never_drains_on_failed_regressing_or_retest_candidates() {
    use crate::eval::{DEFAULT_EPOCH_HORIZON, ELondMode};

    let dir = std::env::temp_dir().join(format!(
        "evolve-fdr-no-starve-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    assert_eq!(
        cfg.metrology.online_fdr_mode,
        ELondMode::EpochFlatTop {
            epoch_horizon: DEFAULT_EPOCH_HORIZON
        }
    );
    cfg.database.disable_novelty_gate = true;
    cfg.metrology.enable_online_fdr = true;
    let mut gov = Governor::init_run(cfg).await.expect("init");
    assert_eq!(
        gov.online_fdr().mode(),
        ELondMode::EpochFlatTop {
            epoch_horizon: DEFAULT_EPOCH_HORIZON
        }
    );
    let alpha_before = gov.online_fdr().next_alpha_threshold();

    let seed = mk_prop("def solve(): return 5\n", VariationOpKind::Seed, None);
    let sc = gov
        .evaluate_and_commit(seed.clone(), Some(mk_score_report(seed.id, 5.0, &[])))
        .await
        .expect("seed");
    assert!(sc.gate_receipt.is_some());

    // 1. Consecutive failed evaluations must never drain online_fdr alpha wealth.
    for i in 0..5 {
        let p = mk_prop(
            &format!("def solve(): raise RuntimeError({i})\n"),
            VariationOpKind::Diff,
            Some(sc.candidate_id),
        );
        let mut r = mk_score_report(p.id, 0.0, &[]);
        r.status = EvalStatus::Failed;
        r.primary_score = None;
        let _ = gov.evaluate_and_commit(p, Some(r)).await.expect("failed");
    }

    // 2. Consecutive regressing explicit-paired evaluations (t_stat < 0) must never drain FDR.
    for i in 0..5 {
        let p = mk_prop(
            &format!("def solve(): return {i} - 10\n"),
            VariationOpKind::Diff,
            Some(sc.candidate_id),
        );
        let mut r = mk_score_report(p.id, 2.0, &[]);
        r.measurements.sample_stats.insert(
            "paired_candidate_samples".to_owned(),
            compute_sample_stats(&[2.0, 2.1, 1.9, 2.05]),
        );
        r.measurements.paired_baseline_samples = vec![5.0, 5.1, 4.9, 5.05];
        r.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 8}));
        let _ = gov
            .evaluate_and_commit(p, Some(r))
            .await
            .expect("regressing");
    }

    // 3. Artifact retest of an improving pair must not step e-LOND either.
    let mut retest = mk_prop(
        "def solve(): return 9\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
    );
    retest
        .metadata
        .insert("is_artifact_retest".to_owned(), serde_json::json!(true));
    let mut rt_rep = mk_score_report(retest.id, 9.0, &[]);
    rt_rep.measurements.sample_stats.insert(
        "paired_candidate_samples".to_owned(),
        compute_sample_stats(&[9.0, 9.1, 8.95, 9.05]),
    );
    rt_rep.measurements.paired_baseline_samples = vec![5.0, 5.05, 4.95, 5.0];
    rt_rep.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 8}));
    let _ = gov
        .evaluate_and_commit(retest, Some(rt_rep))
        .await
        .expect("retest");

    assert_eq!(gov.online_fdr().tests_run(), 0);
    assert!((gov.online_fdr().next_alpha_threshold() - alpha_before).abs() < 1e-12);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn unevaluated_seed_skips_hard_reject_receipt_and_novelty_block() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-uneval-seed-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    let mut gov = Governor::init_run(cfg).await.expect("init");

    let seed = mk_prop("def solve(): return 1\n", VariationOpKind::Seed, None);
    let seed_rep = EvalReport {
        candidate_id: seed.id,
        status: EvalStatus::Pending,
        tier: EvalTier::Full,
        primary_score: None,
        measurements: MeasurementTensor::default(),
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 0,
        evaluated_at: Utc::now(),
        error_message: None,
    };
    let res = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("unevaluated seed commit");
    assert_eq!(res.progress.rejected_count, 0);
    assert_eq!(res.progress.total_evaluations, 0);
    assert!(res.gate_receipt.is_none());
    assert!(res.gate_diagnostics.is_empty());
    assert!(gov.gate_receipts.is_empty());

    // Re-submitting identical code as an evaluated candidate must NOT be blocked by novelty.
    let eval_seed = mk_prop("def solve(): return 1\n", VariationOpKind::Diff, None);
    let eval_rep = mk_score_report(eval_seed.id, 1.0, &[]);
    let res2 = gov
        .evaluate_and_commit(eval_seed, Some(eval_rep))
        .await
        .expect("evaluated commit");
    assert!(res2.acceptance.valid_measurement);
    assert_eq!(res2.progress.total_evaluations, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn evaluated_initial_seed_anchors_champion_without_self_paired_t_reject() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-seed-anchor-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    let mut gov = Governor::init_run(cfg).await.expect("init");

    let seed = mk_prop("def solve(): return 10\n", VariationOpKind::Seed, None);
    let mut seed_rep = mk_score_report(seed.id, 10.0, &[]);
    seed_rep.measurements.sample_stats.insert(
        "paired_candidate_samples".to_owned(),
        compute_sample_stats(&[10.0, 10.0]),
    );
    seed_rep.measurements.paired_baseline_samples = vec![10.0, 10.0];
    seed_rep.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 4}));
    let res = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed anchor");
    assert!(res.acceptance.champion_promoted);
    assert_eq!(res.progress.best_score, Some(10.0));
    assert_eq!(res.progress.best_candidate_id, Some(res.candidate_id));
    assert_eq!(gov.anchor_champion_id, Some(res.candidate_id));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn diag_measurement_validity_cites_evaluator_command_when_configured() {
    let rep = EvalReport {
        candidate_id: CandidateId::new(),
        status: EvalStatus::Failed,
        tier: EvalTier::Full,
        primary_score: None,
        measurements: MeasurementTensor::default(),
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 0,
        evaluated_at: Utc::now(),
        error_message: Some("boom".to_owned()),
    };
    let cmd_diag = super::acceptance_diagnostics::diag_measurement_validity(
        &rep,
        "status=failed",
        false,
        true,
    );
    assert_eq!(cmd_diag.config_key, "evaluator.command");
    let file_diag = super::acceptance_diagnostics::diag_measurement_validity(
        &rep,
        "status=failed",
        false,
        false,
    );
    assert_eq!(file_diag.config_key, "evaluator.evaluator_file");
}
