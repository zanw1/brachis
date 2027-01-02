//! Property-based invariant hunter probing ~25 implicit invariants across `brachis-core`
//! with adversarial inputs (`NaN`, `±inf`, `-0.0`, `i128::MAX/MIN`, empty sets, `../`, UTF-8).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use brachis_core::archive::{
    EpsilonLexicaseSelector, EpsilonMode, FeatureScaler, FrontierType, LexicaseCase,
    MapElitesArchive, MctsTree, MetricDirection, MetricValue, ParetoArchive,
    compute_pareto_frequencies,
};
use brachis_core::code::blocks::{
    enforce_evolve_blocks, has_evolve_blocks, immutable_regions_identical, parse_evolve_blocks,
};
use brachis_core::code::merge::{MergeTracker, ModularCandidate, merge_three_way_modules};
use brachis_core::code::params::{parse_evolve_params, substitute_evolve_params};
use brachis_core::config::{DatabaseConfig, EvolutionConfig, FeatureScaling};
use brachis_core::eval::gates::{InfoClockEProcess, mann_whitney_u, welch_ttest};
use brachis_core::eval::makefun::verify_compliance;
use brachis_core::governor::{Governor, MAX_HANDOFF_BRIEF_BYTES};
use brachis_core::model::{
    ArmOutcome, CandidateId, InsightSnapshot, IslandId, Program, RunId, ScopePolicy,
};
use brachis_core::selection::adaevolve::{AdaEvolveController, AdaptiveIslandState};
use brachis_core::selection::bandit::{
    AsymmetricUcb, BanditStateCodec, DecayedMagnitudeUcb, FixedWeighted, ThompsonSampler,
};
use brachis_core::storage::ledger::JsonlLedger;
use brachis_core::traits::{ArchiveIndex, ArmScheduler};
use brachis_core::workspace::check_scope_violations;
use chrono::Utc;
use proptest::prelude::*;
use uuid::Uuid;

struct TempDir(PathBuf);
impl TempDir {
    fn new(prefix: &str) -> Self {
        let p =
            std::env::temp_dir().join(format!("evolve-inv-{prefix}-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn nasty_f64() -> impl Strategy<Value = f64> {
    prop_oneof![
        -1e6f64..1e6,
        -1e308f64..1e308,
        Just(0.0),
        Just(-0.0),
        Just(f64::MIN_POSITIVE),
        Just(f64::NAN),
        Just(f64::INFINITY),
        Just(f64::NEG_INFINITY),
    ]
}

fn mk_prog(island: usize, code: &str, score: f64, c: f64, d: f64) -> Program {
    Program {
        id: CandidateId::new(),
        run_id: RunId::from_slug("inv"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(island),
        generation: 1,
        iteration_found: 1,
        code: code.to_owned(),
        language: "python".to_owned(),
        code_hash: brachis_core::code::code_sha256(code),
        git_oid: None,
        metrics: BTreeMap::from([("combined_score".into(), score)]),
        features: BTreeMap::from([("complexity".into(), c), ("diversity".into(), d)]),
        eval_report: None,
        variation_op: None,
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: brachis_core::AcceptanceState::Pending,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    // 1. MAP-Elites scaler bin bounds in 0..bins even on NaN / ±inf / -0.0 / 1e308.
    #[test]
    fn inv_map_elites_bin_bounds_and_cell_monotonicity(
        stream in prop::collection::vec(nasty_f64(), 1..25),
        bins in 1usize..32,
        method in prop_oneof![Just(FeatureScaling::MinMax), Just(FeatureScaling::ZScore), Just(FeatureScaling::Percentile)],
    ) {
        let mut s = FeatureScaler::default();
        for &v in &stream {
            s.observe(v);
            let scaled = s.scale(v, method);
            prop_assert!(scaled.is_finite() && (0.0..=1.0).contains(&scaled), "bad scale {scaled} for {v}");
            let b = s.bin_index(v, bins, method);
            prop_assert!(b < bins, "bin {b} out of 0..{bins}");
        }
        // Cell monotonicity: admitting higher score in identical fixed cell replaces weaker incumbent.
        let cfg = DatabaseConfig { num_islands: 1, feature_bins: 4, archive_size: 16, population_size: 100, ..DatabaseConfig::default() };
        let mut arch = MapElitesArchive::from_config(&cfg);
        let p_low = mk_prog(0, "a", 1.0, 0.5, 0.5);
        let p_mid = mk_prog(0, "b", 5.0, 0.5, 0.5);
        let p_bad = mk_prog(0, "c", 2.0, 0.5, 0.5);
        prop_assert!(arch.admit(p_low).unwrap().accepted);
        prop_assert!(arch.admit(p_mid.clone()).unwrap().accepted);
        prop_assert!(!arch.admit(p_bad).unwrap().accepted);
        prop_assert_eq!(arch.best_program_id(), Some(p_mid.id));
    }

    // 2. Pareto frontier non-empty, no dominated member on frontier, frequencies consistent, 3-way merge deterministic.
    #[test]
    fn inv_pareto_frontier_frequencies_and_merge_determinism(
        scores in prop::collection::vec((-100.0f64..100.0, -100.0f64..100.0), 1..12),
        seed in any::<u64>(),
    ) {
        // Test exact zero-margin Pareto dominance; noise-margin gating is covered separately.
        let mut arch = ParetoArchive::new(FrontierType::Objective).with_rel_margin(0.0);
        let mut ids = Vec::new();
        for (i, (a, b)) in scores.iter().enumerate() {
            let id = CandidateId::from_uuid(Uuid::from_u128((i + 1) as u128));
            ids.push(id);
            arch.update_candidate(id, a + b, &BTreeMap::new(), &BTreeMap::from([("a".into(), *a), ("b".into(), *b)]), None);
        }
        let dom = arch.dominators();
        prop_assert!(!dom.is_empty());
        let front = arch.frontier_mapping();
        let agg: BTreeMap<CandidateId, f64> = ids.iter().enumerate().map(|(i, &id)| (id, scores[i].0 + scores[i].1)).collect();
        let ref_freq = compute_pareto_frequencies(&front, &agg);
        prop_assert_eq!(arch.frequencies(), ref_freq);
        for (i, &id) in ids.iter().enumerate() {
            let strictly_dom = scores.iter().any(|&(oa, ob)| oa >= scores[i].0 && ob >= scores[i].1 && (oa > scores[i].0 || ob > scores[i].1));
            if strictly_dom {
                prop_assert!(!dom.contains(&id), "dominated id {id} remained on objective frontier");
            }
        }
        // Determinism of merge_three_way_modules.
        let (anc, c1, c2) = (CandidateId::from_uuid(Uuid::from_u128(1)), CandidateId::from_uuid(Uuid::from_u128(2)), CandidateId::from_uuid(Uuid::from_u128(3)));
        let cands = vec![
            ModularCandidate { id: anc, modules: BTreeMap::from([("m1".into(), "0".into()), ("m2".into(), "0".into())]), parent_ids: vec![], score: 0.0 },
            ModularCandidate { id: c1, modules: BTreeMap::from([("m1".into(), "1".into()), ("m2".into(), "x".into())]), parent_ids: vec![anc], score: 1.0 },
            ModularCandidate { id: c2, modules: BTreeMap::from([("m1".into(), "0".into()), ("m2".into(), "y".into())]), parent_ids: vec![anc], score: 1.0 },
        ];
        let (mut t1, mut t2) = (MergeTracker::default(), MergeTracker::default());
        let r1 = merge_three_way_modules(c1, c2, anc, &cands, &mut t1, seed);
        let r2 = merge_three_way_modules(c1, c2, anc, &cands, &mut t2, seed);
        prop_assert_eq!(r1, r2);
    }

    // 3. Bandits: arm in available, JSON v2 round-trip (incl. "NaN" arm name), virtual loss, cost monotonicity.
    #[test]
    fn inv_bandits_membership_serde_virtual_loss_and_cost(seed in any::<u64>(), low_c in 0.01f64..1.0, high_c in 2.0f64..50.0) {
        let arms = vec!["alpha".to_owned(), "NaN".to_owned(), "beta".to_owned()];
        let mut b = AsymmetricUcb::new(arms.clone(), arms.clone(), seed);
        let chosen = b.select_arm(&arms[..2], &Default::default()).unwrap();
        prop_assert!(arms[..2].contains(&chosen));
        let j = b.export_state().unwrap();
        let s = serde_json::to_string(&j).unwrap();
        prop_assert!(!s.contains(":NaN") && !s.contains(":Infinity"));
        let mut b2 = AsymmetricUcb::new(arms.clone(), arms.clone(), seed);
        b2.import_state(&j).unwrap();
        prop_assert_eq!(&b2.arm_names()[1], "NaN");

        // Virtual loss monotonicity.
        let n0 = b.effective_n()[0];
        let n1 = b.update_submitted_idx(0);
        prop_assert!(n1 > n0);

        // Higher cost never raises utility when cost_aware_coef > 0 and rewards are tied.
        let mut bc = AsymmetricUcb::new(vec![0u8, 1u8], vec!["cheap".into(), "pricey".into()], seed);
        bc.set_cost_aware_coef(0.5);
        bc.update(&0, &ArmOutcome { reward: 5.0, success: true, parent_baseline: None, cost: low_c, latency_ms: 1, iteration: 1, metadata: BTreeMap::new() });
        bc.update(&1, &ArmOutcome { reward: 5.0, success: true, parent_baseline: None, cost: high_c, latency_ms: 1, iteration: 2, metadata: BTreeMap::new() });
        if let (Some(scores), _) = bc.posterior_with_scores(&[0, 1]) {
            prop_assert!(scores[0] >= scores[1], "costlier arm beat cheaper tied arm: {scores:?}");
        }
        // Check poisoned FixedWeighted / DecayedMagnitudeUcb import_state rejects/resets NaN cleanly.
        let mut fw = FixedWeighted::new(vec![0u8, 1u8], vec!["a".into(), "b".into()], &[1.0, 1.0], seed).unwrap();
        let bad_fw = BanditStateCodec::encode_document(vec![], &[("p", &vec![f64::NAN, 1.0]), ("n_pulls", &vec![0.0, 0.0]), ("total_costs", &vec![0.0, 0.0])], &[]);
        fw.import_state(&bad_fw).unwrap();
        let _ = fw.select_arm(&[0, 1], &Default::default()).unwrap();
        let mut dm = DecayedMagnitudeUcb::new(vec![0u8, 1u8], 0.9, 1.4, 1, seed);
        let bad_dm = BanditStateCodec::encode_document(vec![("raw_visits", serde_json::json!([1, 1]))], &[("decayed_rewards", &vec![f64::NAN, 1.0]), ("decayed_visits", &vec![1.0, 1.0]), ("best_per_arm", &vec![1.0, 1.0])], &[("global_best_score", 1.0)]);
        dm.import_state(&bad_dm).unwrap();
        let _ = dm.select_arm(&[0, 1], &Default::default()).unwrap();
        let mut ts = ThompsonSampler::new(vec![0u8, 1u8], vec!["a".into(), "b".into()], seed);
        let bad_ts = BanditStateCodec::encode_document(vec![], &[("alpha", &vec![-5.0, 0.0]), ("beta", &vec![1.0, 1.0])], &[]);
        ts.import_state(&bad_ts).unwrap();
        prop_assert!(ts.alpha().iter().all(|&a| a.is_finite() && a > 0.0));
    }

    // 4. AdaEvolve: I_t strictly in [I_min, I_max] and G_t >= 0 finite for ANY finite or non-finite reward stream.
    #[test]
    fn inv_adaevolve_intensity_and_signal_bounds(stream in prop::collection::vec(nasty_f64(), 1..30), imin in 0.01f64..0.3, imax in 0.4f64..0.95) {
        let mut st = AdaptiveIslandState::new(0.9, imin, imax);
        let mut ctrl = AdaEvolveController::new(2, 7);
        for (i, &r) in stream.iter().enumerate() {
            let imp_before = st.improvement_count;
            let _ = st.record_evaluation(r);
            if !r.is_finite() {
                prop_assert_eq!(st.improvement_count, imp_before, "non-finite reward bumped improvement_count");
            }
            prop_assert!(!st.best_score.is_nan(), "best_score poisoned to NaN after r={}", r);
            let intensity = st.search_intensity();
            prop_assert!(st.accumulated_signal.is_finite() && st.accumulated_signal >= 0.0, "bad G_t={} after r={r}", st.accumulated_signal);
            prop_assert!(intensity.is_finite() && intensity >= imin - 1e-12 && intensity <= imax + 1e-12, "I_t={intensity} outside [{imin},{imax}] after r={r}");
            let _ = ctrl.record_evaluation(IslandId::new(i % 2), r);
            for cs in ctrl.states() {
                prop_assert!(!cs.best_score.is_nan(), "controller best_score poisoned to NaN after r={}", r);
                prop_assert!(cs.accumulated_signal.is_finite() && cs.accumulated_signal >= 0.0);
                let ci = cs.search_intensity();
                prop_assert!(ci.is_finite() && (cs.intensity_min - 1e-12..=cs.intensity_max + 1e-12).contains(&ci));
            }
        }
    }

    // 5. MCTS: Max-Backup Q(parent) >= max_c Q(c), visits(parent) >= sum(visits(children)), depth <= max_depth.
    #[test]
    fn inv_mcts_max_backup_visits_and_depth(vals in prop::collection::vec(-50.0f64..50.0, 1..25), max_depth in 1usize..=5) {
        let mut tree = MctsTree::new(0.5, 0.3, max_depth);
        for (i, q) in vals.into_iter().enumerate() {
            let pid = tree.select_node(1.0 - i as f64 / 30.0);
            if tree.nodes()[pid].depth < max_depth {
                let cid = tree.add_child(pid, CandidateId::new(), "n", q);
                tree.backpropagate(cid);
            }
        }
        for node in tree.nodes() {
            prop_assert!(node.depth <= max_depth);
            if !node.children.is_empty() {
                let max_cq = node.children.iter().map(|&c| tree.nodes()[c].q).fold(f64::NEG_INFINITY, f64::max);
                let sum_cv: usize = node.children.iter().map(|&c| tree.nodes()[c].visits).sum();
                prop_assert!(node.q + 1e-12 >= max_cq, "Q(parent)={} < max_c Q(c)={max_cq}", node.q);
                prop_assert!(node.visits >= sum_cv, "visits(parent)={} < sum(visits(children))={sum_cv}", node.visits);
            }
        }
    }

    // 6. InfoClockEProcess: e_value >= 0 finite on extreme/non-finite deltas.
    #[test]
    fn inv_eprocess_nonnegative_finite(deltas in prop::collection::vec(nasty_f64(), 1..30), one_sided in any::<bool>()) {
        let mut ep = InfoClockEProcess::new(4.0, 0.05, 1.0, one_sided);
        for d in deltas {
            let step = ep.observe(d);
            prop_assert!(step.e_value.is_finite() && step.e_value >= 0.0, "bad e_value={} for d={d}", step.e_value);
        }
    }

    // 7. Welch's t-test & Mann-Whitney U: p_value in [0, 1] finite or None, never panics.
    #[test]
    fn inv_welch_and_mw_safe_on_degenerate_and_extreme(
        a in prop::collection::vec(nasty_f64(), 0..12),
        b in prop::collection::vec(nasty_f64(), 0..12),
        one_sided in any::<bool>(),
        hib in any::<bool>(),
    ) {
        if let Some(w) = welch_ttest(&a, &b, 0.05, one_sided, hib) {
            prop_assert!(w.p_value.is_finite() && (0.0..=1.0).contains(&w.p_value), "bad welch p={}", w.p_value);
        }
        if let Some(m) = mann_whitney_u(&a, &b, 0.05, one_sided, hib) {
            prop_assert!(m.p_value.is_finite() && (0.0..=1.0).contains(&m.p_value), "bad mw p={}", m.p_value);
        }
    }

    // 8. EVOLVE-BLOCK: bytes outside markers are byte-for-byte identical after any accepted transform.
    #[test]
    fn inv_evolve_block_immutable_bytes_preserved(
        head in "[a-zA-Z0-9_ \u{4e2d}\u{6587}🦀]{0,20}",
        tail in "[a-zA-Z0-9_ \u{4e2d}\u{6587}🚀]{0,20}",
        new_body in "[a-z0-9 =+\n]{0,30}",
    ) {
        let orig = format!("{head}\r\n# EVOLVE-BLOCK-START\r\nx = 1\r\n# EVOLVE-BLOCK-END\r\n{tail}");
        let cand = format!("EVIL\n# EVOLVE-BLOCK-START\n{new_body}\n# EVOLVE-BLOCK-END\nEVIL2");
        if let Ok(enforced) = enforce_evolve_blocks(&orig, &cand) {
            prop_assert!(immutable_regions_identical(&orig, &enforced));
            prop_assert!(enforced.starts_with(&head) && enforced.ends_with(&tail));
        }
    }

    // 9. EVOLVE-PARAM: parse -> substitute -> parse bijection preserves parameter names and bounds.
    #[test]
    fn inv_evolve_param_bijection(v in 0.01f64..0.99, k in 2i64..16, mode in prop_oneof!["fast", "中文", "exact"]) {
        let src = "A = 0.5  # EVOLVE-PARAM(a, low=0.0, high=1.0, type=float)\n\
             # EVOLVE-PARAM(k, low=2, high=16, type=int, step=2)\n\
             K = 4\n\
             M = \"fast\"  # EVOLVE-PARAM(m, type=cat, choices=[\"fast\", \"中文\", \"exact\"])\n";
        let k_aligned = (k / 2) * 2;
        let s1 = parse_evolve_params(src).expect("parse1");
        let out = substitute_evolve_params(src, &BTreeMap::from([
            ("a".into(), serde_json::json!(v)),
            ("k".into(), serde_json::json!(k_aligned)),
            ("m".into(), serde_json::json!(mode)),
        ])).expect("sub");
        let s2 = parse_evolve_params(&out).expect("parse2");
        prop_assert_eq!(s1.space, s2.space);
    }

    // 10. ScopePolicy: NO path containing `..`, leading `/`, or denied prefix ever passes.
    #[test]
    fn inv_scope_policy_blocks_traversal_abs_and_forbidden(
        seg in "[a-z]{1,6}",
        strict_empty in any::<bool>(),
    ) {
        let policy = ScopePolicy { allowed_paths: Vec::new(), forbidden_paths: vec!["secret/".into()], ..ScopePolicy::default() };
        let bad_paths = vec![
            format!("../{seg}"),
            format!("a/../{seg}"),
            format!("/{seg}"),
            format!("//{seg}"),
            format!("secret/{seg}"),
        ];
        for p in bad_paths {
            let v = check_scope_violations(std::slice::from_ref(&p), &policy, strict_empty);
            prop_assert!(!v.is_empty(), "path {p:?} bypassed ScopePolicy (strict_empty={strict_empty})");
        }
    }

    // 11. Lexicase exact i128: never panics even on i128::MAX / i128::MIN under MAD or FixedInt.
    #[test]
    fn inv_lexicase_extreme_i128_no_panic(
        v1 in prop_oneof![Just(i128::MIN), Just(i128::MAX), Just(i128::MAX - 1), Just(i128::MIN + 1), -1000i128..1000],
        v2 in prop_oneof![Just(i128::MIN), Just(i128::MAX), Just(i128::MAX - 1), Just(i128::MIN + 1), -1000i128..1000],
        use_mad in any::<bool>(),
    ) {
        let (a, b) = (CandidateId::from_uuid(Uuid::from_u128(1)), CandidateId::from_uuid(Uuid::from_u128(2)));
        let cands = BTreeMap::from([
            (a, BTreeMap::from([("err".into(), MetricValue::Int(v1))])),
            (b, BTreeMap::from([("err".into(), MetricValue::Int(v2))])),
        ]);
        let mode = if use_mad { EpsilonMode::Mad } else { EpsilonMode::FixedInt(0) };
        let mut sel = EpsilonLexicaseSelector::new(vec![LexicaseCase { metric: "err".into(), direction: MetricDirection::Min }], mode, 1);
        let picked = sel.select_exact(&cands).unwrap();
        if !use_mad && v1 != v2 {
            let expected = if v1 < v2 { a } else { b };
            prop_assert_eq!(picked, expected, "exact FixedInt(0) failed to distinguish {} vs {}", v1, v2);
        }
    }
}

#[test]
fn inv_eprocess_ville_false_rejection_bound() {
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    let (alpha, trials, horizon) = (0.05, 400usize, 25usize);
    let mut rng = ChaCha8Rng::seed_from_u64(0xE0C1);
    let mut false_rejects = 0usize;
    for _ in 0..trials {
        let mut ep = InfoClockEProcess::new(4.0, alpha, 1.0, true);
        let mut rejected = false;
        for _ in 0..horizon {
            // Standard normal approximated via Irwin-Hall sum of 12 uniforms - 6.0 (mean 0, var 1).
            let z: f64 = (0..12).map(|_| rng.random::<f64>()).sum::<f64>() - 6.0;
            if ep.observe(z - 0.1).rejected_null {
                rejected = true;
                break;
            }
        }
        false_rejects += usize::from(rejected);
    }
    let fpr = false_rejects as f64 / trials as f64;
    assert!(
        fpr <= alpha + 0.025,
        "empirical Ville FPR {fpr:.4} violated alpha={alpha}"
    );
}

#[test]
fn inv_ledger_flipping_every_byte_breaks_verify_chain() {
    let tmp = TempDir::new("everybyte");
    let ledger = JsonlLedger::new(&tmp.0);
    let run_id = RunId::from_slug("byte-flip");
    let e1 = ledger
        .append_sync(brachis_core::storage::ledger::LedgerAppendRequest {
            run_id: &run_id,
            next_seq: brachis_core::model::EventSeq(1),
            prev_hash: None,
            kind: "run_created",
            candidate_id: None,
            island_id: None,
            payload: serde_json::json!({"msg": "中文🦀", "score": 1.25}),
        })
        .unwrap();
    let _e2 = ledger
        .append_sync(brachis_core::storage::ledger::LedgerAppendRequest {
            run_id: &run_id,
            next_seq: brachis_core::model::EventSeq(2),
            prev_hash: Some(&e1.hash),
            kind: "run_updated",
            candidate_id: None,
            island_id: None,
            payload: serde_json::json!({"iteration": 2, "score": 2.5}),
        })
        .unwrap();
    assert!(ledger.verify_chain_sync(&run_id).unwrap());
    let path = ledger.ledger_path(&run_id);
    let orig = fs::read(&path).unwrap();
    let mut unflagged = BTreeSet::new();
    for pos in 0..orig.len() {
        let mut buf = orig.clone();
        buf[pos] ^= 0x01;
        fs::write(&path, &buf).unwrap();
        if ledger.verify_chain_sync(&run_id).unwrap_or(false) {
            unflagged.insert((pos, orig[pos] as char));
        }
    }
    fs::write(&path, &orig).unwrap();
    assert!(
        unflagged.is_empty(),
        "1-byte flips escaped verify_chain: {unflagged:?}"
    );
}

#[test]
fn inv_handoff_brief_utf8_and_max_bytes_with_multibyte_chinese_emoji() {
    let tmp = TempDir::new("brief");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let cfg = EvolutionConfig {
            workspace_dir: tmp.0.clone(),
            state_dir: tmp.0.join("state"),
            ..EvolutionConfig::default()
        };
        let handle = brachis_core::EngineHandle::init_run(cfg).await.unwrap();
        let huge = "优化内核🚀🦀".repeat(500);
        handle
            .record_insight(InsightSnapshot {
                iteration: 1,
                summary: huge.clone(),
                recommendations: vec![huge.clone(), huge.clone(), huge.clone()],
                avoid_patterns: vec![huge.clone(), huge.clone(), huge],
                promising_patterns: Vec::new(),
                short_term_notes: Vec::new(),
                long_term_notes: Vec::new(),
                updated_at: Utc::now(),
            })
            .await
            .unwrap();
        let brief = handle.handoff_brief().await.unwrap();
        assert!(std::str::from_utf8(brief.as_bytes()).is_ok());
        assert!(
            brief.len() <= MAX_HANDOFF_BRIEF_BYTES,
            "brief len {} > {MAX_HANDOFF_BRIEF_BYTES}",
            brief.len()
        );
        let _ = Governor::open_run(tmp.0.join("state"), handle.run_id().clone())
            .await
            .unwrap();
    });
}

#[test]
fn verify_compliance_rejects_missing_and_regular_file() {
    let tmp = TempDir::new("comp-paths");
    let missing = tmp.0.join("does-not-exist");
    let missing_rep = verify_compliance(&missing);
    assert!(
        !missing_rep.ok,
        "missing path unexpectedly passed: {missing_rep:?}"
    );
    assert!(!missing_rep.violations.is_empty());

    let regular = tmp.0.join("main.py");
    fs::write(&regular, "def solve(x):\n    return x\n").unwrap();
    let file_rep = verify_compliance(&regular);
    assert!(
        !file_rep.ok,
        "regular file unexpectedly passed: {file_rep:?}"
    );
    assert!(!file_rep.violations.is_empty());
}

#[test]
fn ledger_single_pass_replay_rejects_tamper_and_unknown_fields() {
    let tmp = TempDir::new("ledger-replay");
    let ledger = JsonlLedger::new(&tmp.0);
    let run_id = RunId::from_slug("replay-sec");
    let e1 = ledger
        .append_sync(brachis_core::storage::ledger::LedgerAppendRequest {
            run_id: &run_id,
            next_seq: brachis_core::model::EventSeq(1),
            prev_hash: None,
            kind: "run_created",
            candidate_id: None,
            island_id: None,
            payload: serde_json::json!({"iteration": 1}),
        })
        .unwrap();
    let _e2 = ledger
        .append_sync(brachis_core::storage::ledger::LedgerAppendRequest {
            run_id: &run_id,
            next_seq: brachis_core::model::EventSeq(2),
            prev_hash: Some(&e1.hash),
            kind: "run_updated",
            candidate_id: None,
            island_id: None,
            payload: serde_json::json!({"iteration": 2}),
        })
        .unwrap();
    let clean = ledger.replay(&run_id).expect("clean replay");
    assert_eq!(clean.event_count, 2);
    assert_eq!(clean.last_seq, Some(brachis_core::model::EventSeq(2)));
    assert_eq!(clean.last_hash.as_deref().map(str::len), Some(64));

    let path = ledger.ledger_path(&run_id);
    let orig = fs::read_to_string(&path).unwrap();
    let flipped_last = if e1.hash.ends_with('0') { '1' } else { '0' };
    let tampered_cases = [
        (
            "unknown key",
            orig.replacen("\"candidate_id\"", "\"bandidate_id\"", 1),
        ),
        (
            "payload tamper",
            orig.replacen("\"iteration\":1", "\"iteration\":9", 1),
        ),
        (
            "hash tamper",
            orig.replacen(&e1.hash, &format!("{}{flipped_last}", &e1.hash[..63]), 1),
        ),
        (
            "oversized hash",
            orig.replacen(&e1.hash, &"a".repeat(512), 1),
        ),
    ];
    for (label, bad) in tampered_cases {
        assert_ne!(bad, orig, "tamper case {label} failed to mutate ledger");
        fs::write(&path, bad).unwrap();
        assert!(
            ledger.replay(&run_id).is_err(),
            "single-pass replay accepted {label}"
        );
    }
    fs::write(&path, orig).unwrap();
}

#[test]
fn evolve_block_marker_strict_vs_comment_substring() {
    let prose_only = "# note: mention EVOLVE-BLOCK- syntax without markers\n// docs say EVOLVE-BLOCK-FOO here\nx = 1\n";
    assert!(!has_evolve_blocks(prose_only));
    assert!(parse_evolve_blocks(prose_only).is_empty());
    assert!(immutable_regions_identical(prose_only, "x = 2\n"));

    let real = "# header EVOLVE-BLOCK- note\n# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n";
    let blocks = parse_evolve_blocks(real);
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].content, "x = 1");
    assert!(has_evolve_blocks(real));
    assert!(!immutable_regions_identical(
        real,
        "# changed\n# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n"
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn paradigm_scheduler_anti_tuning_collapse_proptest(
        tweak_count in 5usize..10,
        tweak_pct in 0.0005f64..0.004,
    ) {
        use brachis_core::model::{
            EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, MeasurementTensor,
            ParadigmAttempt, ParadigmStatus, PreGateVerdict, Proposal, SearchMode, VariationOpKind,
        };
        use brachis_core::selection::{ParadigmScheduler, find_disjoint_specialist_pair};
        use brachis_core::storage::ledger::event_kinds;

        let mut sched = ParadigmScheduler::new();
        sched.set_pivot_cadence(6);
        sched.set_stagnation_window(6);
        let phases = BTreeMap::from([("compile_load_ms".to_owned(), 25.0), ("solve_ms".to_owned(), 75.0)]);
        sched.observe_eval(Some(SearchMode::Diagnose), None, Some(1.0), true, true);
        let mut cur = 1.0;
        for _ in 0..tweak_count {
            let next = cur * (1.0 + tweak_pct); // strictly < 0.5% min_meaningful_delta
            sched.observe_eval(Some(SearchMode::LocalTune), Some(cur), Some(next), true, true);
            cur = next;
        }
        // Micro-tweaks never reset evals_since_pivot or evals_since_meaningful_gain.
        prop_assert!(sched.evals_since_pivot() >= 6);
        prop_assert_eq!(sched.evals_since_meaningful_gain(), tweak_count as u64);
        prop_assert_eq!(
            sched.select_mode(Some(cur), true, &phases, None, None).mode,
            SearchMode::ArchitecturalPivot
        );

        // Disjoint Pareto pair takes priority as MergeSpecialists.
        let mk_spec = |score: f64, t1: f64, t2: f64| {
            let id = CandidateId::new();
            let mut p = mk_prog(0, "def f(): return 1\n", score, 10.0, 1.0);
            p.id = id;
            p.eval_report = Some(EvalReport {
                candidate_id: id,
                status: EvalStatus::Passed,
                tier: EvalTier::Full,
                primary_score: Some(score),
                measurements: MeasurementTensor {
                    per_task_scores: BTreeMap::from([("t1".into(), t1), ("t2".into(), t2)]),
                    phase_breakdown_ms: phases.clone(),
                    ..MeasurementTensor::default()
                },
                evidence: EvalEvidence::default(),
                integrity: IntegrityChecks::default(),
                duration_ms: 5,
                evaluated_at: Utc::now(),
                error_message: None,
            });
            p
        };
        let pair = find_disjoint_specialist_pair(&[mk_spec(2.0, 10.0, 1.0), mk_spec(1.8, 1.0, 9.0)])
            .expect("disjoint specialist pair");
        prop_assert_eq!(
            sched.select_mode(Some(cur), true, &phases, Some(pair), None).mode,
            SearchMode::MergeSpecialists
        );

        // Governor pre-gate rejects literal-only diff during ArchitecturalPivot, and persists paradigm_ledger + JSONL replay.
        let tmp = TempDir::new("paradigm-anti");
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let cfg = EvolutionConfig {
                workspace_dir: tmp.0.clone(),
                state_dir: tmp.0.join("state"),
                ..EvolutionConfig::default()
            };
            let handle = brachis_core::EngineHandle::init_run(cfg.clone()).await.unwrap();
            let parent = Proposal {
                id: CandidateId::new(),
                parent_id: None,
                secondary_parent_ids: Vec::new(),
                island_id: IslandId::new(0),
                variation_op: VariationOpKind::Seed,
                proposed_code: "def solve(x):\n    return x * 2 + 1\n".to_owned(),
                diff_patch: None,
                rationale: None,
                thought: None,
                model: None,
                cost_usd: None,
                latency_ms: None,
                tpe_trial: None,
                candidate_files: BTreeMap::new(),
                entrypoint_path: None,
                paradigm: Some("baseline".to_owned()),
                search_mode: Some(SearchMode::Diagnose),
                ticket_id: None,
                branch_index: None,
                mcts_node_id: None,
                tpe_trial_id: None,
                tokens_used: None,
                require_structural_change: false,
                metadata: BTreeMap::new(),
            };
            let parent_rep = EvalReport {
                candidate_id: parent.id,
                status: EvalStatus::Passed,
                tier: EvalTier::Full,
                primary_score: Some(1.0),
                measurements: MeasurementTensor {
                    phase_breakdown_ms: phases.clone(),
                    ..MeasurementTensor::default()
                },
                evidence: EvalEvidence::default(),
                integrity: IntegrityChecks::default(),
                duration_ms: 5,
                evaluated_at: Utc::now(),
                error_message: None,
            };
            handle.evaluate_and_commit(parent.clone(), Some(parent_rep)).await.unwrap();

            let lit_only = Proposal {
                id: CandidateId::new(),
                parent_id: Some(parent.id),
                secondary_parent_ids: Vec::new(),
                island_id: IslandId::new(0),
                variation_op: VariationOpKind::Diff,
                proposed_code: "def solve(x):\n    return x * 3 + 7\n".to_owned(),
                diff_patch: None,
                rationale: None,
                thought: None,
                model: None,
                cost_usd: None,
                latency_ms: None,
                tpe_trial: None,
                candidate_files: BTreeMap::new(),
                entrypoint_path: None,
                paradigm: Some("literal_tweak".to_owned()),
                search_mode: Some(SearchMode::ArchitecturalPivot),
                ticket_id: None,
                branch_index: None,
                mcts_node_id: None,
                tpe_trial_id: None,
                tokens_used: None,
                require_structural_change: false,
                metadata: BTreeMap::new(),
            };
            let rejected = handle.evaluate_and_commit(lit_only.clone(), None).await.unwrap();
            match rejected.pre_gate {
                PreGateVerdict::Reject { ref reasons } => {
                    assert!(reasons.iter().any(|r| r.contains("architectural_pivot")), "reasons={reasons:?}");
                }
                other => panic!("expected pre-gate reject for literal-only pivot, got {other:?}"),
            }

            // Omitting parent_id must still enforce the literal-only gate against the archived best program.
            let mut lit_no_parent = lit_only.clone();
            lit_no_parent.id = CandidateId::new();
            lit_no_parent.parent_id = None;
            let rejected_no_parent = handle.evaluate_and_commit(lit_no_parent, None).await.unwrap();
            match rejected_no_parent.pre_gate {
                PreGateVerdict::Reject { ref reasons } => {
                    assert!(reasons.iter().any(|r| r.contains("architectural_pivot")), "reasons={reasons:?}");
                }
                other => panic!("expected pre-gate reject for literal-only pivot without parent_id, got {other:?}"),
            }

            // require_structural_change metadata without parent_id must likewise reject literal-only tweaks.
            let mut req_struct_no_parent = lit_only;
            req_struct_no_parent.id = CandidateId::new();
            req_struct_no_parent.parent_id = None;
            req_struct_no_parent.search_mode = Some(SearchMode::LocalTune);
            req_struct_no_parent
                .metadata
                .insert("require_structural_change".to_owned(), serde_json::json!(true));
            let rejected_meta = handle.evaluate_and_commit(req_struct_no_parent, None).await.unwrap();
            match rejected_meta.pre_gate {
                PreGateVerdict::Reject { ref reasons } => {
                    assert!(reasons.iter().any(|r| r.contains("architectural_pivot")), "reasons={reasons:?}");
                }
                other => panic!("expected pre-gate reject for require_structural_change without parent_id, got {other:?}"),
            }

            let attempt = ParadigmAttempt {
                id: "att-1".to_owned(),
                run_id: handle.run_id().to_string(),
                paradigm: "literal_tweak".to_owned(),
                search_mode: Some(SearchMode::ArchitecturalPivot),
                hypothesis: "bump constants".to_owned(),
                candidate_id: Some(parent.id.to_string()),
                status: ParadigmStatus::Refuted,
                baseline_score: Some(1.0),
                achieved_score: Some(1.0),
                bottleneck_delta: None,
                failure_reason: Some("blocked literal-only".to_owned()),
                evidence_summary: None,
                created_at: Utc::now(),
            };
            handle.record_paradigm_attempt(attempt).await.unwrap();
            assert_eq!(event_kinds::PARADIGM_RECORDED, "paradigm_recorded");
            let dead = handle.list_dead_ends(10).await.unwrap();
            assert_eq!(dead.len(), 1);
            let replay = handle.replay().await.unwrap();
            assert_eq!(replay.paradigms.len(), 1);
        });
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn prop_search_spine_low_budget_no_island_starvation_and_zero_llm_priority(
        low_budget in 1u64..49,
        num_islands in 3usize..=8,
        cegis_count in 1usize..=6,
        seed in any::<u64>(),
        high_compile_ms in 40.0f64..200.0,
    ) {
        use brachis_core::governor::{
            HotspotTarget, SearchSpine, SearchSpineAction, SearchSpineInput,
            effective_active_islands,
        };

        // Stage A: low budget focuses active islands rather than starving all islands, while
        // keeping 1 <= active <= num_islands and remaining monotone in max_iterations.
        let active = effective_active_islands(low_budget, num_islands);
        prop_assert!(active >= 1 && active <= num_islands);
        if low_budget < 25 && num_islands >= 4 {
            prop_assert!(
                active < num_islands,
                "low budget {low_budget} starved all {num_islands} islands (active={active})"
            );
        }
        let high_active = effective_active_islands(low_budget.saturating_add(200), num_islands);
        prop_assert!(high_active >= active && high_active <= num_islands);

        // Stage B + C: Tier-0 zero-LLM counterexample verification preempts LLM calls.
        let mut spine_cegis = SearchSpine::new();
        let dec_cegis = spine_cegis.route(&SearchSpineInput {
            max_iterations: low_budget,
            num_islands,
            iteration: 1,
            unverified_counterexamples: cegis_count,
            has_disjoint_specialists: true,
            has_tunable_params: true,
            has_eqsat_candidates: true,
            seed,
            ..SearchSpineInput::default()
        });
        prop_assert_eq!(dec_cegis.tier, 0);
        prop_assert_eq!(dec_cegis.effective_active_islands, active);
        prop_assert_eq!(dec_cegis.hotspot, HotspotTarget::CounterexampleRepair);
        prop_assert_eq!(dec_cegis.action, SearchSpineAction::ZeroLlmCegisVerify);
        prop_assert!(dec_cegis.action.is_zero_llm());

        // Tier-0 specialist portfolio merge takes priority when disjoint specialists exist.
        let mut spine_port = SearchSpine::new();
        let dec_port = spine_port.route(&SearchSpineInput {
            max_iterations: low_budget,
            num_islands,
            iteration: 1,
            has_disjoint_specialists: true,
            seed,
            ..SearchSpineInput::default()
        });
        prop_assert_eq!(dec_port.tier, 0);
        prop_assert!(dec_port.action.is_zero_llm());
        prop_assert_eq!(dec_port.action, SearchSpineAction::ZeroLlmPortfolioMerge);

        // Tier-0 eqsat splice or param sweep preempts LLM calls when eligible.
        let mut spine_eqsat = SearchSpine::new();
        let dec_eqsat = spine_eqsat.route(&SearchSpineInput {
            max_iterations: low_budget,
            num_islands,
            iteration: 1,
            has_eqsat_candidates: true,
            seed,
            ..SearchSpineInput::default()
        });
        prop_assert_eq!(dec_eqsat.tier, 0);
        prop_assert!(dec_eqsat.action.is_zero_llm());

        let mut spine_param = SearchSpine::new();
        let dec_param = spine_param.route(&SearchSpineInput {
            max_iterations: low_budget,
            num_islands,
            iteration: 1,
            has_tunable_params: true,
            seed,
            ..SearchSpineInput::default()
        });
        prop_assert_eq!(dec_param.tier, 0);
        prop_assert!(dec_param.action.is_zero_llm());

        // Without Tier-0 preconditions, falls through cleanly to Tier-1 hotspot-guided bandit.
        let phases = BTreeMap::from([
            ("compile_load_ms".to_owned(), high_compile_ms),
            ("solve_ms".to_owned(), 10.0),
        ]);
        let mut spine_t1 = SearchSpine::new();
        let dec_t1 = spine_t1.route(&SearchSpineInput {
            max_iterations: low_budget,
            num_islands,
            iteration: 1,
            phase_breakdown_ms: Some(&phases),
            compile_tax_ms: Some(high_compile_ms),
            seed,
            ..SearchSpineInput::default()
        });
        prop_assert_eq!(dec_t1.tier, 1);
        prop_assert_eq!(dec_t1.hotspot, HotspotTarget::CompileOrImportTax);
        prop_assert!(!dec_t1.action.is_zero_llm());
        prop_assert_eq!(dec_t1.effective_active_islands, active);
    }

    #[test]
    fn prop_linux_bwrap_sandbox_profile_invariants(
        allow_network in any::<bool>(),
        ro_segs in prop::collection::vec("[a-z]{2,8}", 0..4),
        rw_segs in prop::collection::vec("[a-z]{2,8}", 0..4),
        prog in "[a-z]{2,10}",
        extra_args in prop::collection::vec("[a-z0-9_=-]{1,8}", 0..4),
    ) {
        use brachis_core::eval::sandbox::{SandboxProfile, render_bwrap_args};

        let mut ro_dirs: Vec<PathBuf> = ro_segs
            .iter()
            .map(|s| PathBuf::from(format!("/work/ro/{s}")))
            .collect();
        let mut rw_dirs: Vec<PathBuf> = rw_segs
            .iter()
            .map(|s| PathBuf::from(format!("/work/rw/{s}")))
            .collect();
        // Inject root `/`, raw `/tmp`, and `/private/tmp` into both lists plus an overlapping path
        // and a dedicated `/tmp/evolve-decomp-probe` subdir to verify bwrap mount safety.
        ro_dirs.push(PathBuf::from("/"));
        rw_dirs.push(PathBuf::from("/"));
        ro_dirs.push(PathBuf::from("/tmp"));
        rw_dirs.push(PathBuf::from("/tmp"));
        rw_dirs.push(PathBuf::from("/private/tmp"));
        rw_dirs.push(PathBuf::from("/tmp/evolve-decomp-probe"));
        ro_dirs.push(PathBuf::from("/work/shared"));
        rw_dirs.push(PathBuf::from("/work/shared"));

        let mut profile = SandboxProfile::restricted(rw_dirs.clone())
            .with_read_only_dirs(ro_dirs.clone());
        profile.allow_network = allow_network;

        let out = render_bwrap_args(&prog, &extra_args, &profile);

        // Mandatory namespace isolation flags.
        for req in ["--unshare-ipc", "--unshare-uts", "--unshare-pid", "--die-with-parent"] {
            prop_assert!(out.iter().any(|a| a == req), "missing {req} in {out:?}");
        }
        // Network isolation matches `!allow_network` strictly.
        prop_assert_eq!(
            out.iter().any(|a| a == "--unshare-net"),
            !allow_network,
            "--unshare-net mismatch for allow_network={}: {:?}",
            allow_network,
            out
        );

        // Mandatory system mounts.
        prop_assert!(out.windows(3).any(|w| w == ["--ro-bind", "/usr", "/usr"]));
        prop_assert!(out.windows(2).any(|w| w == ["--proc", "/proc"]));
        prop_assert!(out.windows(2).any(|w| w == ["--dev", "/dev"]));
        prop_assert!(out.windows(2).any(|w| w == ["--tmpfs", "/tmp"]));

        // Root `/` and bare `/tmp` / `/private/tmp` must NEVER be bind-mounted over `--tmpfs /tmp`.
        prop_assert!(!out.windows(3).any(|w| w == ["--bind", "/", "/"]));
        prop_assert!(!out.windows(3).any(|w| w == ["--ro-bind", "/", "/"]));
        prop_assert!(
            !out.windows(3).any(|w| w == ["--bind", "/tmp", "/tmp"]),
            "render_bwrap_args must never bind-mount host /tmp over --tmpfs /tmp: {out:?}"
        );
        prop_assert!(
            !out.windows(3).any(|w| w == ["--ro-bind", "/tmp", "/tmp"]),
            "render_bwrap_args must never ro-bind host /tmp over --tmpfs /tmp: {out:?}"
        );
        prop_assert!(
            !out.windows(3).any(|w| w == ["--bind", "/private/tmp", "/private/tmp"]),
            "render_bwrap_args must never bind-mount /private/tmp over --tmpfs /tmp: {out:?}"
        );
        // Specific scratch subdirectories under /tmp ARE allowed.
        let has_tmp_subdir = out
            .windows(3)
            .any(|w| w == ["--bind", "/tmp/evolve-decomp-probe", "/tmp/evolve-decomp-probe"]);
        prop_assert!(
            has_tmp_subdir,
            "missing /tmp/evolve-decomp-probe bind in {out:?}"
        );

        // Overlapping `/work/shared` is mounted writable once and NEVER duplicated as --ro-bind.
        prop_assert!(out.windows(3).any(|w| w == ["--bind", "/work/shared", "/work/shared"]));
        prop_assert!(!out.windows(3).any(|w| w == ["--ro-bind", "/work/shared", "/work/shared"]));

        // Every non-root writable dir is bound RW; every strictly read-only dir is bound RO only.
        for s in &rw_segs {
            let p = format!("/work/rw/{s}");
            prop_assert!(out.windows(3).any(|w| w == ["--bind", p.as_str(), p.as_str()]));
            prop_assert!(!out.windows(3).any(|w| w == ["--ro-bind", p.as_str(), p.as_str()]));
        }
        for s in &ro_segs {
            let p = format!("/work/ro/{s}");
            prop_assert!(out.windows(3).any(|w| w == ["--ro-bind", p.as_str(), p.as_str()]));
            prop_assert!(!out.windows(3).any(|w| w == ["--bind", p.as_str(), p.as_str()]));
        }

        // Command separator `--` isolates guest argv verbatim.
        let sep = out.iter().position(|a| a == "--").expect("missing `--` separator");
        prop_assert_eq!(&out[sep + 1], &prog);
        prop_assert_eq!(&out[sep + 2..], extra_args.as_slice());
    }
}
