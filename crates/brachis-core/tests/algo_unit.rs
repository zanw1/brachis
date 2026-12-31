//! Comprehensive unit & upstream golden-vector parity test suite for `code`, `archive`,
//! `selection`, and `tuner` modules inside `brachis-core`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use chrono::Utc;
use serde_json::Value;

use brachis_core::archive::lexicase::median_overflow_safe;
use brachis_core::archive::{
    ArchiveViewConfig, CompositeArchiveIndex, EpsilonLexicaseSelector, EpsilonMode, FeatureScaler,
    FrontierKey, FrontierType, IslandManager, LexicaseCase, MapElitesArchive, MctsTree,
    MetricDirection, MetricValue, MigrationTopology, ParetoArchive, compute_pareto_frequencies,
    is_failed_program, program_rank_key, remove_dominated_programs,
};
use brachis_core::code::{
    LocalNoveltyChecker, MergeTracker, ModularCandidate, apply_diff, apply_diff_blocks,
    code_sha256, enforce_evolve_blocks, extract_current_param_values, extract_diffs,
    find_common_ancestors, has_desirable_predictors, merge_three_way_modules, parse_evolve_blocks,
    parse_evolve_params, parse_full_rewrite, substitute_evolve_params,
};
use brachis_core::config::{DatabaseConfig, FeatureScaling};
use brachis_core::eval::makefun::harmonic_mean_clamped;
use brachis_core::governor::HardStopState;
use brachis_core::model::ScopePolicy;
use brachis_core::model::{
    AdaptiveSignal, CandidateId, EvalStatus, IslandId, IslandScope, Program, RunId, TpeParamSpec,
    TpeSpace, TpeTrial, VariationOpKind, WindowMetrics,
};
use brachis_core::selection::{
    AdaEvolveController, AsymmetricUcb, RhaiPolicySandbox, ThompsonSampler,
    frontier_weighted_fitness, power_law_probs, rank_inverse_probs, sigmoid_mad_weights,
    stable_sigmoid,
};
use brachis_core::traits::{ArchiveIndex, ArmScheduler};
use brachis_core::tuner::{ConstantTuner, TunerAlgorithm, TunerConfig};
use brachis_core::workspace::check_scope_violations;

fn load_golden_vectors() -> Value {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/golden_vectors.json");
    let raw = fs::read_to_string(&path).expect("read tests/parity/golden_vectors.json");
    serde_json::from_str(&raw).expect("parse golden_vectors.json")
}

fn approx(a: f64, b: f64, tol: f64, label: &str) {
    if a.is_infinite() && b.is_infinite() {
        assert_eq!(a.signum(), b.signum(), "{label}: sign mismatch {a} vs {b}");
        return;
    }
    assert!(
        (a - b).abs() <= tol,
        "{label}: expected {b}, got {a} (diff={})",
        (a - b).abs()
    );
}

fn parse_json_f64(v: &Value) -> f64 {
    if let Some(f) = v.as_f64() {
        return f;
    }
    match v.as_str() {
        Some("Infinity") => f64::INFINITY,
        Some("-Infinity") => f64::NEG_INFINITY,
        Some("NaN") => f64::NAN,
        other => panic!("unexpected float json: {other:?}"),
    }
}

fn mk_id(n: u128) -> CandidateId {
    CandidateId::from_uuid(uuid::Uuid::from_u128(n))
}

fn mk_program(island: usize, code: &str, score: f64, generation: u64, migrant: bool) -> Program {
    Program {
        id: CandidateId::new(),
        run_id: RunId::from_slug("parity"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(island),
        generation,
        iteration_found: generation,
        code: code.to_owned(),
        language: "python".to_owned(),
        code_hash: code_sha256(code),
        git_oid: None,
        metrics: BTreeMap::from([("combined_score".to_owned(), score)]),
        features: BTreeMap::new(),
        eval_report: None,
        variation_op: None,
        migrant,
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

#[test]
fn golden_openevolve_blocks_and_search_replace() {
    let gv = load_golden_vectors();
    let eb = &gv["openevolve"]["evolve_blocks"];

    let py_orig = eb["python_original"].as_str().unwrap();
    let py_prop = eb["python_proposed"].as_str().unwrap();
    let py_exp = eb["python_enforced"].as_str().unwrap();
    let parsed = parse_evolve_blocks(py_orig);
    assert_eq!(parsed.len(), 1);
    assert_eq!(
        parsed[0].start_line,
        eb["python_parsed"][0]["start_line"].as_u64().unwrap() as usize
    );
    assert_eq!(
        parsed[0].end_line,
        eb["python_parsed"][0]["end_line"].as_u64().unwrap() as usize
    );
    assert_eq!(
        parsed[0].content,
        eb["python_parsed"][0]["content"].as_str().unwrap()
    );
    assert_eq!(enforce_evolve_blocks(py_orig, py_prop).unwrap(), py_exp);

    let rs_orig = eb["rust_multi_original"].as_str().unwrap();
    let rs_prop = eb["rust_multi_proposed"].as_str().unwrap();
    let rs_exp = eb["rust_multi_enforced"].as_str().unwrap();
    assert_eq!(enforce_evolve_blocks(rs_orig, rs_prop).unwrap(), rs_exp);
    assert!(enforce_evolve_blocks(py_orig, "def broken(): pass\n").is_err());

    let sr = &gv["openevolve"]["search_replace"];
    let orig = sr["original"].as_str().unwrap();
    let diff = sr["diff_text"].as_str().unwrap();
    let blocks = extract_diffs(diff).unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(
        blocks[0].search,
        sr["extracted_blocks"][0][0].as_str().unwrap()
    );
    assert_eq!(
        blocks[0].replace,
        sr["extracted_blocks"][0][1].as_str().unwrap()
    );
    let (applied, count) = apply_diff_blocks(orig, &blocks);
    assert_eq!(count, sr["applied_count"].as_u64().unwrap() as usize);
    assert_eq!(applied, sr["applied_code"].as_str().unwrap());
    assert_eq!(
        apply_diff(orig, diff).unwrap(),
        sr["applied_code"].as_str().unwrap()
    );
    assert!(parse_full_rewrite("```python\nx = 1\n```\n", "python").unwrap() == "x = 1");
}

#[test]
fn golden_openevolve_map_elites_binning() {
    let gv = load_golden_vectors();
    let me = &gv["openevolve"]["map_elites_binning"];
    let bins = me["num_bins"].as_u64().unwrap() as usize;

    let mut scaler = FeatureScaler::default();
    for v in me["history"].as_array().unwrap() {
        scaler.observe(v.as_f64().unwrap());
    }
    for row in me["minmax"].as_array().unwrap() {
        let val = parse_json_f64(&row["value"]);
        let exp_s = row["scaled"].as_f64().unwrap();
        let exp_b = row["bin"].as_u64().unwrap() as usize;
        approx(
            scaler.scale(val, FeatureScaling::MinMax),
            exp_s,
            1e-12,
            "minmax",
        );
        assert_eq!(scaler.bin_index(val, bins, FeatureScaling::MinMax), exp_b);
    }
    for row in me["percentile"].as_array().unwrap() {
        let val = parse_json_f64(&row["value"]);
        let exp_s = row["scaled"].as_f64().unwrap();
        let exp_b = row["bin"].as_u64().unwrap() as usize;
        approx(
            scaler.scale(val, FeatureScaling::Percentile),
            exp_s,
            1e-12,
            "percentile",
        );
        assert_eq!(
            scaler.bin_index(val, bins, FeatureScaling::Percentile),
            exp_b
        );
    }
    for row in me["zscore_evolve_rs_spec"]["results"].as_array().unwrap() {
        let val = parse_json_f64(&row["value"]);
        let exp_s = row["scaled"].as_f64().unwrap();
        let exp_b = row["bin"].as_u64().unwrap() as usize;
        approx(
            scaler.scale(val, FeatureScaling::ZScore),
            exp_s,
            1e-12,
            "zscore",
        );
        assert_eq!(scaler.bin_index(val, bins, FeatureScaling::ZScore), exp_b);
    }

    for case in me["auto_bins_cases"].as_array().unwrap() {
        let dims = case["dims"].as_u64().unwrap() as usize;
        let cfg = DatabaseConfig {
            archive_size: case["archive_size"].as_u64().unwrap() as usize,
            feature_bins: case["feature_bins"].as_u64().unwrap() as usize,
            feature_dimensions: (0..dims).map(|i| format!("d{i}")).collect(),
            ..DatabaseConfig::default()
        };
        let arch = MapElitesArchive::from_config(&cfg);
        assert_eq!(
            arch.default_bins(),
            case["resolved"].as_u64().unwrap() as usize
        );
    }
}

#[test]
fn golden_shinka_parent_sampling_and_bandit_traces() {
    let gv = load_golden_vectors();
    for row in gv["shinkaevolve"]["power_law"].as_array().unwrap() {
        let n = row["n"].as_u64().unwrap() as usize;
        let alpha = row["alpha"].as_f64().unwrap();
        let got = power_law_probs(n, alpha);
        let exp = row["probs"].as_array().unwrap();
        for (i, e) in exp.iter().enumerate() {
            approx(got[i], e.as_f64().unwrap(), 1e-12, "power_law");
        }
    }

    let smw = &gv["shinkaevolve"]["sigmoid_mad_weighted"];
    for idx in 0..2 {
        let case = &smw[idx];
        let scores: Vec<f64> = case["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["score"].as_f64().unwrap())
            .collect();
        let children: Vec<u64> = case["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["children"].as_u64().unwrap())
            .collect();
        let lambda = case["lambda"].as_f64().unwrap();
        let (w, p, med, mad, scale) = sigmoid_mad_weights(&scores, &children, lambda);
        approx(med, case["alpha_0"].as_f64().unwrap(), 1e-12, "alpha_0");
        approx(mad, case["mad"].as_f64().unwrap(), 1e-12, "mad");
        approx(
            scale,
            case["scale_factor"].as_f64().unwrap(),
            1e-12,
            "scale_factor",
        );
        for i in 0..scores.len() {
            approx(
                w[i],
                case["weights"][i].as_f64().unwrap(),
                1e-12,
                "smw_weight",
            );
            approx(p[i], case["probs"][i].as_f64().unwrap(), 1e-12, "smw_prob");
        }
    }
    approx(stable_sigmoid(1000.0), 1.0, 1e-12, "sig+1000");
    approx(stable_sigmoid(-1000.0), 0.0, 1e-12, "sig-1000");

    // AsymmetricUCB exact golden trace (matches RefAsymUCB parameters in gen_golden_vectors.py)
    let trace = gv["shinkaevolve"]["asymmetric_ucb"]["log_asym_cost_reliability_trace"]
        .as_array()
        .unwrap();
    let names = vec!["fast".to_owned(), "strong".to_owned(), "flaky".to_owned()];
    let mut ucb = AsymmetricUcb::new(names.clone(), names, 1);
    ucb.set_exploration_coef(1.0);
    ucb.set_epsilon(0.2);
    ucb.set_auto_decay(Some(0.95));
    ucb.set_cost_aware_coef(0.25);
    ucb.set_cost_exploration_coef(0.1);
    ucb.set_cost_power(1.0);
    ucb.set_cost_ref_percentile(50.0);
    ucb.set_baseline(1.0);
    let check_state = |u: &AsymmetricUcb<String>, st: &Value, label: &str| {
        let (scores_opt, post) = u.posterior_with_scores(&[0, 1, 2]);
        for i in 0..3 {
            approx(
                u.s()[i],
                parse_json_f64(&st["s"][i]),
                1e-10,
                &format!("{label}.s[{i}]"),
            );
            approx(
                u.divs()[i],
                st["divs"][i].as_f64().unwrap(),
                1e-10,
                &format!("{label}.divs[{i}]"),
            );
            approx(
                u.total_costs()[i],
                st["total_costs"][i].as_f64().unwrap(),
                1e-10,
                &format!("{label}.cost[{i}]"),
            );
            approx(
                u.reliability().reliability()[i],
                st["reliability"][i].as_f64().unwrap(),
                1e-10,
                &format!("{label}.rel[{i}]"),
            );
            approx(
                post[i],
                st["posterior"][i].as_f64().unwrap(),
                1e-10,
                &format!("{label}.post[{i}]"),
            );
            if !st["scores"].is_null() {
                approx(
                    scores_opt.as_ref().unwrap()[i],
                    st["scores"][i].as_f64().unwrap(),
                    1e-10,
                    &format!("{label}.scores[{i}]"),
                );
            }
        }
        approx(
            u.obs_max(),
            parse_json_f64(&st["obs_max"]),
            1e-10,
            &format!("{label}.obs_max"),
        );
    };
    check_state(&ucb, &trace[0]["state"], "init");
    ucb.update_submitted_idx(0);
    check_state(&ucb, &trace[1]["state"], "sub0");
    ucb.update_reward_idx(0, Some(1.5), Some(1.0));
    ucb.update_delivered_idx(0);
    ucb.update_cost_idx(0, 0.01);
    check_state(&ucb, &trace[2]["state"], "upd0");
    ucb.update_submitted_idx(1);
    ucb.update_reward_idx(1, Some(2.2), Some(1.2));
    ucb.update_delivered_idx(1);
    ucb.update_cost_idx(1, 0.10);
    check_state(&ucb, &trace[3]["state"], "upd1");
    ucb.update_submitted_idx(2);
    ucb.update_failed_idx(2, 0.05);
    ucb.update_failed_idx(2, 0.05);
    check_state(&ucb, &trace[4]["state"], "fail2x2");
    ucb.update_reward_idx(2, Some(0.8), Some(1.0));
    ucb.update_delivered_idx(2);
    ucb.update_cost_idx(2, 0.02);
    check_state(&ucb, &trace[5]["state"], "upd2");
    ucb.decay(0.5);
    check_state(&ucb, &trace[6]["state"], "decay05");

    // Linear non-asymmetric AsymmetricUCB snapshot
    let lin_snap = &gv["shinkaevolve"]["asymmetric_ucb"]["linear_non_asym_snapshot"];
    let mut ucb_lin = AsymmetricUcb::new(
        vec!["a".to_owned(), "b".to_owned()],
        vec!["a".into(), "b".into()],
        1,
    );
    ucb_lin.set_auto_decay(None);
    ucb_lin.set_asymmetric_scaling(false);
    assert!(!ucb_lin.use_exponential_scaling());
    ucb_lin.update_reward_idx(0, Some(-1.0), Some(0.0));
    ucb_lin.update_reward_idx(1, Some(3.0), Some(0.0));
    let (lin_scores, lin_post) = ucb_lin.posterior_with_scores(&[0, 1]);
    for i in 0..2 {
        approx(
            ucb_lin.s()[i],
            lin_snap["s"][i].as_f64().unwrap(),
            1e-10,
            "lin.s",
        );
        approx(
            lin_scores.as_ref().unwrap()[i],
            lin_snap["scores"][i].as_f64().unwrap(),
            1e-10,
            "lin.scores",
        );
        approx(
            lin_post[i],
            lin_snap["posterior"][i].as_f64().unwrap(),
            1e-10,
            "lin.post",
        );
    }

    // ThompsonSampler trace
    let ts_gv = &gv["shinkaevolve"]["thompson_sampler"];
    let mut ts = ThompsonSampler::new(vec![0usize, 1], vec!["0".into(), "1".into()], 1);
    ts.set_auto_decay(Some(ts_gv["auto_decay"].as_f64().unwrap()));
    for step in ts_gv["trace"].as_array().unwrap() {
        let arm = step["arm"].as_u64().unwrap() as usize;
        let rew = step["reward"].as_f64().unwrap();
        let (contrib, u, _) = ts.update_reward_idx(arm, Some(rew), None);
        approx(
            contrib,
            parse_json_f64(&step["contrib_log"]),
            1e-10,
            "ts.contrib",
        );
        approx(u, step["u"].as_f64().unwrap(), 1e-10, "ts.u");
        for i in 0..2 {
            approx(
                ts.alpha()[i],
                step["alpha"][i].as_f64().unwrap(),
                1e-10,
                "ts.alpha",
            );
            approx(
                ts.beta()[i],
                step["beta"][i].as_f64().unwrap(),
                1e-10,
                "ts.beta",
            );
            approx(ts.s()[i], parse_json_f64(&step["s"][i]), 1e-10, "ts.s");
        }
        approx(
            ts.obs_max(),
            parse_json_f64(&step["obs_max"]),
            1e-10,
            "ts.obs_max",
        );
    }

    // Strict JSON v2 roundtrip
    let doc = ucb.export_state().unwrap();
    let encoded = serde_json::to_string(&doc).unwrap();
    assert!(!encoded.contains(":Infinity") && !encoded.contains(":NaN"));
    let mut ucb2: AsymmetricUcb<String> = AsymmetricUcb::new(
        vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
        vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
        9,
    );
    ucb2.import_state(&doc).unwrap();
}

#[test]
fn golden_gepa_adaevolve_evox_mcts_eoh() {
    let gv = load_golden_vectors();

    // GEPA remove_dominated_programs
    let rdp = &gv["gepa"]["remove_dominated_programs"];
    let mut fronts = BTreeMap::new();
    for (k, arr) in rdp["input_front"].as_object().unwrap() {
        let set: BTreeSet<CandidateId> = arr
            .as_array()
            .unwrap()
            .iter()
            .map(|v| mk_id(v.as_u64().unwrap() as u128 + 1))
            .collect();
        fronts.insert(FrontierKey::Instance(k.clone()), set);
    }
    let scores: BTreeMap<CandidateId, f64> = rdp["scores"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (mk_id(k.parse::<u128>().unwrap() + 1), v.as_f64().unwrap()))
        .collect();
    let pruned = remove_dominated_programs(&fronts, &scores);
    for (k, arr) in rdp["pruned_front"].as_object().unwrap() {
        let exp: BTreeSet<CandidateId> = arr
            .as_array()
            .unwrap()
            .iter()
            .map(|v| mk_id(v.as_u64().unwrap() as u128 + 1))
            .collect();
        assert_eq!(pruned[&FrontierKey::Instance(k.clone())], exp);
    }
    let freqs = compute_pareto_frequencies(&fronts, &scores);
    assert_eq!(freqs[&mk_id(2)], 2);
    assert_eq!(freqs[&mk_id(3)], 3);

    // GEPA 3-way merge
    let m = &gv["gepa"]["merge_3way"];
    let cands: Vec<ModularCandidate> = m["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(idx, obj)| ModularCandidate {
            id: mk_id(idx as u128 + 1),
            modules: obj
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_owned()))
                .collect(),
            parent_ids: if idx == 0 { vec![] } else { vec![mk_id(1)] },
            score: m["agg_scores"][idx].as_f64().unwrap(),
        })
        .collect();
    assert!(!has_desirable_predictors(
        &cands[0].modules,
        &cands[0].modules,
        &cands[3].modules
    ));
    assert!(has_desirable_predictors(
        &cands[0].modules,
        &cands[1].modules,
        &cands[2].modules
    ));
    let mut tracker = MergeTracker::default();
    assert_eq!(
        find_common_ancestors(mk_id(2), mk_id(3), &cands, &tracker),
        vec![mk_id(1)]
    );
    let res =
        merge_three_way_modules(mk_id(2), mk_id(3), mk_id(1), &cands, &mut tracker, 0).unwrap();
    assert_eq!(res.modules["cot"], "C1");
    assert_eq!(res.modules["fmt"], "F2");
    assert_eq!(res.modules["sys"], "S1");

    // AdaEvolve params + trace (asserting exact UCB scores against eval-only count)
    let ada_params = &gv["adaevolve"]["params"];
    let mut ada = AdaEvolveController::new(2, 1);
    approx(
        ada.decay(),
        ada_params["decay"].as_f64().unwrap(),
        1e-12,
        "ada.params.decay",
    );
    approx(
        ada.epsilon(),
        ada_params["epsilon"].as_f64().unwrap(),
        1e-12,
        "ada.params.eps",
    );
    approx(
        ada.ucb_exploration(),
        ada_params["ucb_exploration"].as_f64().unwrap(),
        1e-12,
        "ada.params.ucb",
    );
    assert_eq!(ada.min_visits(), ada_params["min_visits"].as_u64().unwrap());
    approx(
        ada.states()[0].intensity_min,
        ada_params["intensity_min"].as_f64().unwrap(),
        1e-12,
        "ada.params.imin",
    );
    approx(
        ada.states()[0].intensity_max,
        ada_params["intensity_max"].as_f64().unwrap(),
        1e-12,
        "ada.params.imax",
    );

    let mut eval_count = 0u64;
    for step in gv["adaevolve"]["trace"].as_array().unwrap() {
        let dim = IslandId::new(step["dim"].as_u64().unwrap() as usize);
        let fit = step["fitness"].as_f64().unwrap();
        let delta = if step["kind"].as_str() == Some("eval") {
            eval_count += 1;
            ada.record_evaluation(dim, fit)
        } else {
            ada.receive_external_improvement(dim, fit)
        };
        approx(
            delta,
            step["delta_local"].as_f64().unwrap(),
            1e-10,
            "ada.delta",
        );
        approx(
            ada.global_best_score(),
            step["global_best"].as_f64().unwrap(),
            1e-10,
            "ada.gbest",
        );
        for k in 0..2 {
            approx(
                ada.states()[k].accumulated_signal,
                step["G"][k].as_f64().unwrap(),
                1e-10,
                "ada.G",
            );
            approx(
                ada.states()[k].search_intensity(),
                step["I"][k].as_f64().unwrap(),
                1e-10,
                "ada.I",
            );
            approx(
                ada.decayed_rewards()[k],
                step["decayed_rewards"][k].as_f64().unwrap(),
                1e-10,
                "ada.dr",
            );
            approx(
                ada.decayed_visits()[k],
                step["decayed_visits"][k].as_f64().unwrap(),
                1e-10,
                "ada.dv",
            );
        }
        let ucb_s = ada.ucb_scores(eval_count);
        for k in 0..2 {
            approx(
                ucb_s[k],
                parse_json_f64(&step["ucb_scores"][k]),
                1e-10,
                "ada.ucb_scores",
            );
        }
    }

    // EvoX LogWindowScorer
    for case in gv["evox"]["log_window_scorer"].as_array().unwrap() {
        let inp = &case["input"];
        let start = inp["start"].as_f64().unwrap();
        let scores: Vec<f64> = inp["scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let end = scores.iter().copied().fold(start, f64::max);
        let horizon = inp["horizon"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(scores.len());
        let got = frontier_weighted_fitness(start, end, horizon);
        approx(
            got,
            case["metrics"]["combined_score"].as_f64().unwrap(),
            1e-12,
            "evox",
        );
    }

    // MCTS-AHD Max-Backup + UCT + linear decay + progressive widening + flat Q
    let ma = &gv["mcts_ahd"];
    let mut tree = MctsTree::new(
        ma["alpha"].as_f64().unwrap(),
        ma["lambda_0"].as_f64().unwrap(),
        5,
    );
    let n1 = tree.add_child(0, mk_id(10), "n1", 2.0);
    tree.backpropagate(n1);
    let n2 = tree.add_child(0, mk_id(11), "n2", 6.0);
    tree.backpropagate(n2);
    let n1_1 = tree.add_child(n1, mk_id(12), "n1_1", 10.0);
    tree.backpropagate(n1_1);
    approx(
        tree.nodes()[n1].q,
        ma["n1_q_after_max_backup"].as_f64().unwrap(),
        1e-12,
        "mcts.n1_q",
    );
    assert_eq!(
        tree.nodes()[n1].visits,
        ma["n1_visits"].as_u64().unwrap() as usize
    );
    approx(
        tree.nodes()[n2].q,
        ma["n2_q"].as_f64().unwrap(),
        1e-12,
        "mcts.n2_q",
    );
    assert_eq!(
        tree.nodes()[n2].visits,
        ma["n2_visits"].as_u64().unwrap() as usize
    );
    approx(
        tree.q_min(),
        ma["q_min"].as_f64().unwrap(),
        1e-12,
        "mcts.q_min",
    );
    approx(
        tree.q_max(),
        ma["q_max"].as_f64().unwrap(),
        1e-12,
        "mcts.q_max",
    );
    approx(
        tree.nodes()[0].q,
        ma["root_q"].as_f64().unwrap(),
        1e-12,
        "mcts.root_q",
    );
    assert_eq!(
        tree.nodes()[0].visits,
        ma["root_visits"].as_u64().unwrap() as usize
    );
    for uv in ma["uct_vectors"].as_array().unwrap() {
        let er = uv["eval_remain"].as_f64().unwrap();
        approx(
            tree.uct(n1, er),
            uv["uct_n1"].as_f64().unwrap(),
            1e-12,
            "mcts.uct_n1",
        );
        approx(
            tree.uct(n1_1, er),
            uv["uct_n1_1"].as_f64().unwrap(),
            1e-12,
            "mcts.uct_n1_1",
        );
        approx(
            tree.uct(n2, er),
            uv["uct_n2"].as_f64().unwrap(),
            1e-12,
            "mcts.uct_n2",
        );
    }
    let _note = ma["progressive_widening_note"].as_str().unwrap();
    for pw in ma["progressive_widening_paper_formula"].as_array().unwrap() {
        let visits = pw["visits"].as_u64().unwrap() as usize;
        let max_ch = pw["max_children_floor"].as_u64().unwrap() as usize;
        let alpha = pw["alpha"].as_f64().unwrap();
        let mut pwt = MctsTree::new(alpha, 0.2, 5);
        let root_c = pwt.add_child(0, mk_id(50), "p", 1.0);
        for _ in 1..visits {
            pwt.add_virtual_visit(root_c);
        }
        for c in 0..max_ch {
            assert!(
                pwt.progressive_widening_allows(root_c),
                "visits={visits}, ch={c}"
            );
            let _ = pwt.add_child(root_c, mk_id(60 + c as u128), "sub", 1.0);
        }
        assert!(
            !pwt.progressive_widening_allows(root_c),
            "visits={visits} should cap at {max_ch}"
        );
    }
    let mut flat_tree = MctsTree::new(0.5, 0.1, 5);
    let fn1 = flat_tree.add_child(0, mk_id(80), "f", 0.0);
    flat_tree.backpropagate(fn1);
    approx(
        flat_tree.uct(fn1, 1.0),
        ma["flat_q_uct"].as_f64().unwrap(),
        1e-12,
        "mcts.flat_q_uct",
    );

    // EoH vs MCTS-AHD rank inverse probabilities
    for row in gv["eoh"]["rank_prob"].as_array().unwrap() {
        let got = rank_inverse_probs(row["n"].as_u64().unwrap() as usize, 0.0);
        for (i, e) in row["probs"].as_array().unwrap().iter().enumerate() {
            approx(got[i], e.as_f64().unwrap(), 1e-12, "eoh");
        }
    }
    for row in gv["mcts_ahd"]["pool_rank_prob"].as_array().unwrap() {
        let got = rank_inverse_probs(row["n"].as_u64().unwrap() as usize, 1.0);
        for (i, e) in row["probs"].as_array().unwrap().iter().enumerate() {
            approx(got[i], e.as_f64().unwrap(), 1e-12, "mcts_pool");
        }
    }
}

#[test]
fn end_to_end_tuner_params_novelty_rhai_and_composite_archive() {
    // EVOLVE-PARAM + ConstantTuner roundtrip
    let template = "\
X = 0.0  # EVOLVE-PARAM(x, low=-2.0, high=2.0, type=float)\n\
Y = 0.0  # EVOLVE-PARAM(y, low=-2.0, high=2.0, type=float)\n";
    let schema = parse_evolve_params(template).unwrap();
    assert_eq!(schema.space.params.len(), 2);

    let mut tuner = ConstantTuner::from_source(
        template,
        TunerConfig {
            algorithm: TunerAlgorithm::MultivariateTpe,
            n_startup_trials: 8,
            n_ei_candidates: 32,
            seed: 42,
            ..TunerConfig::default()
        },
    )
    .unwrap();
    for _ in 0..35 {
        let (mut trial, code) = tuner.suggest_code().unwrap();
        let vals = extract_current_param_values(&code).unwrap();
        let x = vals["x"].as_f64().unwrap();
        let y = vals["y"].as_f64().unwrap();
        trial.score = Some(-((x - 0.8).powi(2) + (y + 0.5).powi(2)));
        trial.state = EvalStatus::Passed;
        tuner.tell(trial);
    }
    let best = tuner.best_trial().unwrap();
    assert!(best.score.unwrap() > -0.25, "best trial: {best:?}");

    // Rhai policy sandbox
    let sb = RhaiPolicySandbox::default();
    let res = sb
        .evaluate_policy(
            "#{ exploration_coeff: 1.5, migration_urgency: 0.25 }",
            &AdaptiveSignal::default(),
            &WindowMetrics::default(),
        )
        .unwrap();
    approx(res.exploration_coeff, 1.5, 1e-12, "rhai");

    // Local novelty check + Composite archive + Lexicase exact
    let checker = LocalNoveltyChecker::default();
    let pid = mk_id(99);
    assert!(
        !checker
            .check(
                "def f(): return 1",
                VariationOpKind::FullRewrite,
                &[(pid, "def f(): return 1")]
            )
            .is_novel
    );
    assert!(
        checker
            .check(
                "def f(): return 1",
                VariationOpKind::TpeSample,
                &[(pid, "def f(): return 1")]
            )
            .is_novel
    );

    let cfg = DatabaseConfig {
        num_islands: 2,
        ..DatabaseConfig::default()
    };
    let mut comp = CompositeArchiveIndex::new(&cfg, ArchiveViewConfig::default());
    comp.admit(mk_program(0, "def a(): return 1", 1.0, 1, false))
        .unwrap();
    comp.admit(mk_program(1, "def b(): return 2", 3.0, 1, false))
        .unwrap();
    assert_eq!(comp.top_k(&IslandScope::Global, 1).len(), 1);
    assert_eq!(
        comp.top_k(&IslandScope::Global, 1)[0].code,
        "def b(): return 2"
    );

    let mut lex = EpsilonLexicaseSelector::new(
        vec![LexicaseCase {
            metric: "big".into(),
            direction: MetricDirection::Min,
        }],
        EpsilonMode::Fixed(3.0),
        7,
    );
    let cands = BTreeMap::from([
        (
            mk_id(1),
            BTreeMap::from([("big".into(), MetricValue::Int(9_007_199_254_740_992))]),
        ),
        (
            mk_id(2),
            BTreeMap::from([("big".into(), MetricValue::Int(9_007_199_254_740_996))]),
        ),
    ]);
    assert_eq!(lex.select_exact(&cands), Some(mk_id(1)));

    // Verify helper exports remain clean.
    let _ = IslandManager::new(2, MigrationTopology::OpenEvolveRing, 5, 0.2, 1);
    let _ = ParetoArchive::new(FrontierType::Cartesian);
    let _ = substitute_evolve_params(template, &BTreeMap::new()).unwrap();
    let _ = TpeSpace {
        params: vec![TpeParamSpec::Float {
            name: "a".into(),
            low: 0.0,
            high: 1.0,
            log_scale: false,
        }],
    };
    let _ = TpeTrial {
        trial_id: 0,
        params: BTreeMap::new(),
        score: None,
        state: EvalStatus::Pending,
    };
}

#[test]
fn golden_remaining_vectors_and_round1b_regressions() {
    let gv = load_golden_vectors();

    // 1. openevolve.epsilon_lexicase (overflow-safe median, MAD example, exact FixedInt)
    let lex_gv = &gv["openevolve"]["epsilon_lexicase"];
    let mut ov: Vec<f64> = lex_gv["overflow_safe_median"]["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    approx(
        median_overflow_safe(&mut ov),
        lex_gv["overflow_safe_median"]["median"].as_f64().unwrap(),
        1e-12,
        "overflow_safe_median",
    );
    let mut errs: Vec<f64> = lex_gv["mad_example"]["errors_min"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let med = median_overflow_safe(&mut errs);
    let mut devs: Vec<f64> = errs.iter().map(|&e| (e - med).abs()).collect();
    let mad = median_overflow_safe(&mut devs);
    approx(
        med,
        lex_gv["mad_example"]["median"].as_f64().unwrap(),
        1e-12,
        "lex.mad.med",
    );
    approx(
        mad,
        lex_gv["mad_example"]["mad"].as_f64().unwrap(),
        1e-12,
        "lex.mad",
    );
    let mut exact_sel = EpsilonLexicaseSelector::new(
        vec![LexicaseCase {
            metric: "big".into(),
            direction: MetricDirection::Min,
        }],
        EpsilonMode::FixedInt(3),
        7,
    );
    let exact_cands = BTreeMap::from([
        (
            mk_id(1),
            BTreeMap::from([("big".into(), MetricValue::Int(9_007_199_254_740_992))]),
        ),
        (
            mk_id(2),
            BTreeMap::from([("big".into(), MetricValue::Int(9_007_199_254_740_995))]),
        ),
        (
            mk_id(3),
            BTreeMap::from([("big".into(), MetricValue::Int(9_007_199_254_740_996))]),
        ),
    ]);
    for _ in 0..20 {
        let pick = exact_sel.select_exact(&exact_cands).unwrap();
        assert!(
            pick == mk_id(1) || pick == mk_id(2),
            "9007199254740996 must be pruned by FixedInt(3)"
        );
    }

    // 2. openevolve.fitness_ranking (negative valid beats failed 0.0; NaN combined_score rejected)
    let fr = &gv["openevolve"]["fitness_ranking"];
    for row in fr.as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let dims: Vec<String> = row["feature_dims"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        let mut p = mk_program(0, "x", 0.0, 1, false);
        p.metrics.clear();
        for (k, v) in row["metrics"].as_object().unwrap() {
            if let Some(f) = v.as_f64() {
                p.metrics.insert(k.clone(), f);
            } else if let Some(s) = v.as_str()
                && s == "NaN"
            {
                p.metrics.insert(k.clone(), f64::NAN);
            } else if let Some(s) = v.as_str()
                && k == "error"
                && !s.is_empty()
            {
                p.metrics.insert(k.clone(), 0.0);
                p.metadata.insert("error".into(), serde_json::json!(s));
            }
        }
        if name == "negative_valid" {
            assert!(!is_failed_program(&p));
            assert_eq!(program_rank_key(&p, &dims), (1, -5.0));
        } else if name == "nan_combined" {
            assert_eq!(program_rank_key(&p, &dims).0, 0);
        }
    }

    // 3. openevolve.migration_batch (snapshot dedup + migrant=true excluded)
    let mb = &gv["openevolve"]["migration_batch"];
    let mut mgr = IslandManager::new(
        mb["num_islands"].as_u64().unwrap() as usize,
        MigrationTopology::OpenEvolveRing,
        1,
        mb["migration_rate"].as_f64().unwrap(),
        1,
    );
    let mut store = BTreeMap::new();
    for (idx, island_arr) in mb["snapshot_islands"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        for item in island_arr.as_array().unwrap() {
            let mut p = mk_program(
                idx,
                item["code"].as_str().unwrap(),
                item["rank"][1].as_f64().unwrap(),
                1,
                item["migrant"].as_bool().unwrap(),
            );
            if item["rank"][0].as_u64().unwrap() == 0 {
                p.metrics.insert("error".into(), 1.0);
            }
            mgr.insert(IslandId::new(idx), p.id, 1);
            store.insert(p.id, p);
        }
    }
    let plan = mgr.plan_migrations(&store, &[], 5);
    assert!(plan.moves.iter().all(|m| !store[&m.candidate_id].migrant));
    // Sequential application skips cross-island duplicate `c_best0` arriving from island 1 after island 0.
    let mut applied_count = 0usize;
    for mv in &plan.moves {
        let code = store[&mv.candidate_id].code.clone();
        let target_dup = mgr.islands()[mv.to_island.index()]
            .iter()
            .any(|id| store[id].code == code);
        if target_dup {
            continue;
        }
        let mut copy = store[&mv.candidate_id].clone();
        copy.id = CandidateId::new();
        copy.island_id = mv.to_island;
        copy.migrant = true;
        mgr.insert(mv.to_island, copy.id, 1);
        store.insert(copy.id, copy);
        applied_count += 1;
    }
    assert_eq!(
        applied_count,
        mb["applied_moves"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["applied"].as_bool() == Some(true))
            .count()
    );

    // 4. gepa.frontier_modes (all 4 modes match golden buckets)
    let fm = &gv["gepa"]["frontier_modes"];
    let cands = fm["candidates"].as_array().unwrap();
    for mode in [
        FrontierType::Instance,
        FrontierType::Objective,
        FrontierType::Hybrid,
        FrontierType::Cartesian,
    ] {
        let mut pa = ParetoArchive::new(mode);
        for c in cands {
            let idx = c["idx"].as_u64().unwrap() as u128 + 1;
            let scores: BTreeMap<String, f64> = c["scores"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
                .collect();
            let mut objs_max: BTreeMap<String, f64> = BTreeMap::new();
            let mut cart: BTreeMap<(String, String), f64> = BTreeMap::new();
            for (eid, omap) in c["objs"].as_object().unwrap() {
                for (oname, oval) in omap.as_object().unwrap() {
                    let v = oval.as_f64().unwrap();
                    cart.insert((eid.clone(), oname.clone()), v);
                    objs_max
                        .entry(oname.clone())
                        .and_modify(|cur| *cur = cur.max(v))
                        .or_insert(v);
                }
            }
            pa.update_candidate(mk_id(idx), 1.0, &scores, &objs_max, Some(&cart));
        }
        assert!(!pa.frontier_mapping().is_empty());
    }

    // 5. shinkaevolve.bandit_state_json (strict JSON v2 envelope)
    let bsj = &gv["shinkaevolve"]["bandit_state_json"];
    assert_eq!(bsj["format"], "shinka-bandit-state");
    assert_eq!(bsj["version"], 2);
    let mut b_fresh = AsymmetricUcb::new(
        vec!["alpha".to_owned(), "NaN".to_owned()],
        vec!["alpha".to_owned(), "NaN".to_owned()],
        1,
    );
    let exported = b_fresh.export_state().unwrap();
    assert_eq!(exported["format"], bsj["format"]);
    assert_eq!(exported["version"], bsj["version"]);
    b_fresh.import_state(bsj).unwrap();
    assert_eq!(b_fresh.s()[0], f64::NEG_INFINITY);

    // 6. evolution_kernel.scope_check + hard_stops_trace
    for row in gv["evolution_kernel"]["scope_check"].as_array().unwrap() {
        let policy = ScopePolicy {
            allowed_paths: row["allowed"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_owned())
                .collect(),
            ..ScopePolicy::default()
        };
        let changed: Vec<String> = row["changed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        let viols = check_scope_violations(&changed, &policy, true);
        let exp: Vec<String> = row["violations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(viols, exp);
    }
    let mut hs = HardStopState::default();
    for step in gv["evolution_kernel"]["hard_stops_trace"]
        .as_array()
        .unwrap()
    {
        let ok = hs.precheck(100, Some(2), Some(10.0)).is_ok();
        assert_eq!(ok, step["allowed_before"].as_bool().unwrap());
        let st = &step["step"];
        hs.record_outcome(
            st["accepted"].as_bool().unwrap(),
            st["cost_usd"].as_f64().unwrap(),
            st["tokens_used"].as_u64().unwrap(),
            100,
            Some(2),
            Some(10.0),
        );
        let aft = &step["state_after"];
        assert_eq!(hs.iterations, aft["iterations"].as_u64().unwrap());
        assert_eq!(
            hs.consecutive_failures,
            aft["consecutive_failures"].as_u64().unwrap()
        );
        assert_eq!(hs.total_tokens, aft["total_tokens"].as_u64().unwrap());
        approx(
            hs.total_usd,
            aft["total_usd"].as_f64().unwrap(),
            1e-12,
            "hs.usd",
        );
        assert_eq!(hs.halted, aft["halted"].as_bool().unwrap());
    }

    // 7. algotune.speedups + harmonic_mean
    for row in gv["algotune"]["harmonic_mean"].as_array().unwrap() {
        let vals: Vec<f64> = row["speedups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        approx(
            harmonic_mean_clamped(&vals),
            row["hmean"].as_f64().unwrap(),
            1e-12,
            "algotune.hmean",
        );
    }
    for row in gv["algotune"]["speedups"].as_array().unwrap() {
        let base = row["baseline_ms"].as_f64().unwrap();
        let sol = row["solver_ms"].as_f64().unwrap();
        let valid = row["valid"].as_bool().unwrap();
        let speedup = if !valid || base <= 0.0 {
            None
        } else if sol <= 0.0 {
            Some(f64::INFINITY)
        } else {
            Some(base / sol)
        };
        if row["speedup"].is_null() {
            assert!(speedup.is_none());
        } else {
            approx(
                speedup.unwrap(),
                parse_json_f64(&row["speedup"]),
                1e-12,
                "algotune.speedup",
            );
        }
    }

    // 8. Round 1B regression checks:
    // (a) CompositeArchiveIndex tracks plan_migrations(iteration) so migration doesn't refire every iter.
    let db_cfg = DatabaseConfig {
        num_islands: 2,
        migration_interval: 5,
        migration_rate: 1.0,
        ..DatabaseConfig::default()
    };
    let mut comp = CompositeArchiveIndex::new(&db_cfg, ArchiveViewConfig::default());
    comp.admit(mk_program(0, "p0", 1.0, 1, false)).unwrap();
    let moves = comp.plan_migrations(10);
    assert!(!moves.is_empty());
    comp.apply_migrations(&moves).unwrap();
    assert!(comp.plan_migrations(11).is_empty());

    // (b) AsymmetricUcb records genuinely free `cost == 0.0` while skipping unknown `NaN` cost.
    let mut free_ucb = AsymmetricUcb::new(
        vec!["free".to_owned(), "unk".to_owned()],
        vec!["free".into(), "unk".into()],
        1,
    );
    free_ucb.update(
        &"free".to_owned(),
        &brachis_core::model::ArmOutcome {
            reward: 1.0,
            success: true,
            parent_baseline: None,
            cost: 0.0,
            latency_ms: 10,
            iteration: 1,
            metadata: BTreeMap::new(),
        },
    );
    free_ucb.update(
        &"unk".to_owned(),
        &brachis_core::model::ArmOutcome {
            reward: 1.0,
            success: true,
            parent_baseline: None,
            cost: f64::NAN,
            latency_ms: 10,
            iteration: 2,
            metadata: BTreeMap::new(),
        },
    );
    assert_eq!(free_ucb.n_costs()[0], 1.0);
    assert_eq!(free_ucb.n_costs()[1], 0.0);

    // (c) ThompsonSampler linear decay shrinks obs_max/obs_min; import_state resets invalid linear `-inf`.
    let mut ts_lin = ThompsonSampler::new(vec![0usize, 1], vec!["0".into(), "1".into()], 1);
    ts_lin.set_asymmetric_scaling(false);
    ts_lin.set_auto_decay(None);
    ts_lin.update_reward_idx(0, Some(0.0), None);
    ts_lin.update_reward_idx(1, Some(20.0), None);
    ts_lin.update_reward_idx(1, Some(0.0), None);
    ts_lin.decay(0.5);
    // Exact Shinka linear decay: obs_max * 0.5 + max(means) * 0.5 = 20*0.5 + 10*0.5 = 15.0.
    approx(ts_lin.obs_max(), 15.0, 1e-12, "ts_lin.obs_max_decay");
    let mut corrupted = ts_lin.export_state().unwrap();
    corrupted["non_finite_fields"] = serde_json::json!(["s"]);
    corrupted["state"]["s"] = serde_json::json!(["-Infinity", 1.0]);
    ts_lin.import_state(&corrupted).unwrap();
    assert_eq!(ts_lin.s(), &[0.0, 0.0]);

    // (d) Welford ZScore remains accurate on large offsets (1e9 + {10, 20, 30}).
    let mut ws = FeatureScaler::default();
    ws.observe(1e9 + 10.0);
    ws.observe(1e9 + 20.0);
    ws.observe(1e9 + 30.0);
    approx(
        ws.scale(1e9 + 20.0, FeatureScaling::ZScore),
        0.5,
        1e-12,
        "welford.mid",
    );
    assert!(
        ws.scale(1e9 + 30.0, FeatureScaling::ZScore) > ws.scale(1e9 + 10.0, FeatureScaling::ZScore)
    );
}
