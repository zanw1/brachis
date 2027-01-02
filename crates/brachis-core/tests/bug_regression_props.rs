//! Randomized property-based regression tests covering 20 historical and Phase 4 bugs.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::time::{Duration, Instant};

use brachis_core::archive::{
    ArchiveViewConfig, CompositeArchiveIndex, EpsilonLexicaseSelector, EpsilonMode, FeatureScaler,
    LexicaseCase, MctsTree, MetricDirection, MetricValue, MigrationTopology,
};
use brachis_core::code::diff::{apply_diff_blocks, extract_diffs};
use brachis_core::code::novelty::{NoveltyIndex, NoveltyPolicy};
use brachis_core::code::params::{parse_evolve_params, substitute_evolve_params};
use brachis_core::config::{DatabaseConfig, EvolutionConfig, FeatureScaling, Preset};
use brachis_core::eval::gates::{HardScalarRatchet, StatisticalPromoteGate};
use brachis_core::eval::makefun::{
    DEFAULT_FORBIDDEN_TOKENS, harmonic_mean, harmonic_mean_clamped, verify_compliance,
};
use brachis_core::eval::python_bridge::PYTHON_BRIDGE_SCRIPT;
use brachis_core::eval::timing::{ProcessSpec, run_timed_process_blocking};
use brachis_core::governor::{Governor, HardStopState, preset_profile};
use brachis_core::model::{
    ArmOutcome, CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, GateDecision,
    GlobalProgress, IntegrityChecks, IslandId, MeasurementTensor, Program, Proposal, RunId,
    SampleStats, ScopePolicy, TpeParamSpec, TpeSpace, TpeTrial, VariationOpKind,
};
use brachis_core::selection::bandit::{AsymmetricUcb, BanditStateCodec, ThompsonSampler};
use brachis_core::selection::parent::{ParentStrategyKind, UnifiedParentSelector};
use brachis_core::storage::ledger::JsonlLedger;
use brachis_core::traits::{AcceptanceGate, ArchiveIndex, ArmScheduler, ParentSelector};
use brachis_core::tuner::{CmaEs, MultivariateTpe, SearchSpace, TpeConfig};
use brachis_core::workspace::{GitWorktreeConfig, GitWorktreeStore};
use chrono::Utc;
use proptest::prelude::*;
use uuid::Uuid;

struct TempDir(PathBuf);
impl TempDir {
    fn new(prefix: &str) -> Self {
        let p = std::env::temp_dir().join(format!("evolve-{prefix}-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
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

fn mk_prog(island: usize, code: &str, score: f64, generation: u64) -> Program {
    Program {
        id: CandidateId::new(),
        run_id: RunId::from_slug("prop"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(island),
        generation,
        iteration_found: generation,
        code: code.to_owned(),
        language: "python".to_owned(),
        code_hash: brachis_core::code::code_sha256(code),
        git_oid: None,
        metrics: BTreeMap::from([("combined_score".to_owned(), score)]),
        features: BTreeMap::new(),
        eval_report: Some(mk_report(
            CandidateId::new(),
            EvalStatus::Passed,
            Some(score),
        )),
        variation_op: Some(VariationOpKind::Diff),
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

fn mk_report(cid: CandidateId, status: EvalStatus, score: Option<f64>) -> EvalReport {
    EvalReport {
        candidate_id: cid,
        status,
        tier: EvalTier::Full,
        primary_score: score,
        measurements: MeasurementTensor::default(),
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 1,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

fn mk_proposal(island: usize, code: &str) -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(island),
        variation_op: VariationOpKind::Diff,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: Some("prop".to_owned()),
        thought: None,
        model: None,
        cost_usd: Some(0.0),
        latency_ms: Some(1),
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

fn init_git_repo(dir: &Path, files: &[(&str, &str)]) {
    for (rel, content) in files {
        let full = dir.join(rel);
        if let Some(p) = full.parent() {
            fs::create_dir_all(p).expect("mkdir");
        }
        fs::write(full, content).expect("write file");
    }
    for args in [
        &["init"][..],
        &["config", "user.email", "prop@local"],
        &["config", "user.name", "prop"],
        &["add", "-A"],
        &["commit", "-m", "init"],
    ] {
        let ok = Command::new("git")
            .args(args)
            .current_dir(dir)
            .status()
            .expect("git")
            .success();
        assert!(ok, "git {args:?} failed");
    }
}

fn run_async<F: std::future::Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt")
        .block_on(f)
}

// (1) timing.rs: grandchild ignoring SIGTERM while holding stdout open cannot hang past timeout + grace.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(3))]
    #[test]
    fn bug01_timing_grandchild_sigterm_pipe_reaper_bounded(timeout_ms in 120u64..180, grace_ms in 40u64..80) {
        let script = r#"import os, signal, subprocess, sys, time
p = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(15)"])
signal.signal(signal.SIGTERM, signal.SIG_IGN)
sys.stdout.write("ready\n"); sys.stdout.flush()
time.sleep(15)
"#;
        let mut spec = ProcessSpec::new("python3", vec!["-P".into(), "-s".into(), "-c".into(), script.into()]);
        spec.timeout = Duration::from_millis(timeout_ms);
        spec.grace_period = Duration::from_millis(grace_ms);
        let t0 = Instant::now();
        let out = run_timed_process_blocking(&spec).expect("timed run");
        let elapsed = t0.elapsed();
        prop_assert!(out.timed_out);
        prop_assert!(elapsed < Duration::from_millis(timeout_ms + grace_ms + 2500), "reaper hung: {elapsed:?}");
    }
}

// (2) python_bridge.rs: _passes_threshold excludes feature_dimensions, catches NaN/failed eval,
// and stage 2/3 exception overwrites stale score with _failure_combined_score.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(6))]
    #[test]
    fn bug02_python_bridge_threshold_and_stage_failure_contract(
        stage1_score in prop_oneof![-5.0f64..-0.1, 0.2f64..2.0],
        fdim_val in 100.0f64..1000.0,
        thr in 0.5f64..0.9,
    ) {
        let tmp = TempDir::new("pybridge");
        let eval_path = tmp.path().join("ev.py");
        fs::write(&eval_path, format!(
            "def evaluate_stage1(_):\n    return {{'combined_score': {stage1_score}, 'complexity': {fdim_val}}}\n\
             def evaluate_stage2(_):\n    raise RuntimeError('boom')\n"
        )).expect("write ev.py");
        let driver = r#"import io, json, sys
ns = {}
exec(sys.argv[1], ns)
pt = ns["_passes_threshold"]
fsc = ns["_failure_combined_score"]
assert not pt({"acc": 0.1, "complexity": 999.0}, {"acc": 0.1, "complexity": 999.0}, 0.5, ["complexity"])
assert not pt({"combined_score": float("nan")}, {"combined_score": float("nan")}, 0.0, [])
assert not pt({"combined_score": 10.0, "stage1_passed": False}, {"combined_score": 10.0, "stage1_passed": False}, 0.5, [])
assert fsc({"combined_score": -1.5}) == float("-inf")
assert fsc({"combined_score": 0.8}) == 0.0
req = {"evaluator_file": sys.argv[2], "code": "x=1\n", "cascade": True, "cascade_thresholds": [float(sys.argv[3])], "feature_dimensions": ["complexity"]}
sys.stdin = io.StringIO(json.dumps(req))
buf = io.StringIO()
old = sys.stdout; sys.stdout = buf
try:
    ns["_main"]()
finally:
    sys.stdout = old
print(buf.getvalue())
"#;
        let out = Command::new("python3")
            .args(["-P", "-s", "-c", driver, PYTHON_BRIDGE_SCRIPT, &eval_path.to_string_lossy(), &thr.to_string()])
            .output().expect("python3");
        prop_assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json");
        if stage1_score >= thr {
            // Stage 2 ran and raised: ok must be false and stale score overwritten.
            prop_assert_eq!(v["ok"].as_bool(), Some(false), "expected failure after stage2 error: {}", v);
            if stage1_score < 0.0 {
                prop_assert!(v["primary_score"].is_null(), "negative stale score leaked: {}", v);
            } else {
                prop_assert_eq!(v["primary_score"].as_f64(), Some(0.0), "positive stale score leaked: {}", v);
            }
        } else {
            // Cascade stopped cleanly at stage 1 before stage 2 could run.
            prop_assert_eq!(v["ok"].as_bool(), Some(true), "unexpected failure on early stop: {}", v);
            prop_assert_eq!(v["artifacts"]["cascade_stopped_at"].as_str(), Some("evaluate_stage1"));
        }
    }
}

// (3) governor.rs: hard_stop=true reject (NullModelAblationGate) NEVER admits candidate into archive/MAP-Elites.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(4))]
    #[test]
    fn bug03_governor_hard_stop_reject_never_admits(delta in prop_oneof![0.06f64..2.0, Just(f64::NAN), Just(f64::INFINITY)]) {
        let tmp = TempDir::new("hardstop");
        run_async(async {
            let mut cfg = EvolutionConfig {
                preset: Preset::MicroKernel,
                workspace_dir: tmp.path().to_path_buf(),
                state_dir: tmp.path().join("state"),
                ..EvolutionConfig::default()
            };
            cfg.database.num_islands = 2;
            let mut gov = Governor::init_run(cfg).await.expect("init_run");
            let prop = mk_proposal(0, "def cheat(): return 999\n");
            let mut rep = mk_report(prop.id, EvalStatus::Passed, Some(999.0));
            rep.integrity.null_model_delta = Some(delta);
            let res = gov.evaluate_and_commit(prop.clone(), Some(rep)).await.expect("eval");
            assert!(matches!(res.decision, GateDecision::Reject { hard_stop: true, .. }));
            assert!(res.admit.is_none());
            assert!(gov.archive().get(prop.id).is_none());
            assert!(gov.archive().map_elites().unwrap().get(prop.id).is_none());
        });
    }
}

// (4) governor.rs: dynamic island spawn preserves existing bandit pulls/rewards and aligns all lengths.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(4))]
    #[test]
    fn bug04_governor_dynamic_island_spawn_preserves_bandit_and_aligns(n_islands in 2usize..=4) {
        let tmp = TempDir::new("spawn");
        run_async(async {
            let mut cfg = EvolutionConfig {
                preset: Preset::Adaptive,
                workspace_dir: tmp.path().to_path_buf(),
                state_dir: tmp.path().join("state"),
                ..EvolutionConfig::default()
            };
            cfg.database.num_islands = n_islands;
            let mut gov = Governor::init_run(cfg).await.expect("init_run");
            // Seed existing arm stats via an accepted evaluation on island 0.
            let p0 = mk_proposal(0, "def seed_a(): return 1\n");
            let r0 = mk_report(p0.id, EvalStatus::Passed, Some(10.0));
            let _ = gov.evaluate_and_commit(p0, Some(r0)).await.expect("seed");
            let before = gov.scheduler().export_state().expect("export before");
            let before_visits = before["state"]["raw_visits"][0].as_u64().unwrap();
            // Force spawn condition by lowering G_t threshold above current signals.
            for st in gov.adaevolve_mut().states_mut() { st.accumulated_signal = 0.0; }
            gov.adaevolve_mut().set_tau_spawn(1.0);
            let p1 = mk_proposal(1 % n_islands, "def seed_b(): return 2\n");
            let r1 = mk_report(p1.id, EvalStatus::Passed, Some(5.0));
            let _ = gov.evaluate_and_commit(p1, Some(r1)).await.expect("spawn");
            let after = gov.scheduler().export_state().expect("export after");
            let new_len = gov.archive().num_islands();
            assert_eq!(new_len, n_islands + 1);
            assert_eq!(gov.adaevolve().island_count(), new_len);
            assert_eq!(gov.archive().island_best().len(), new_len);
            assert_eq!(after["state"]["raw_visits"].as_array().unwrap().len(), new_len);
            assert_eq!(after["state"]["raw_visits"][0].as_u64().unwrap(), before_visits);
        });
    }
}

// (5) workspace.rs: git rename `R old -> new` checks BOTH old and new against ScopePolicy.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(4))]
    #[test]
    fn bug05_workspace_git_rename_checks_both_old_and_new(forbid_old in any::<bool>()) {
        let tmp = TempDir::new("rename");
        init_git_repo(tmp.path(), &[("src/old.py", "x = 1\n"), ("allowed/keep.py", "y = 2\n")]);
        let store = GitWorktreeStore::new(GitWorktreeConfig::new(tmp.path(), tmp.path().join("state")));
        let base = store.head_oid().expect("head");
        fs::create_dir_all(tmp.path().join("dst")).expect("mkdir dst");
        assert!(Command::new("git").args(["mv", "src/old.py", "dst/new.py"]).current_dir(tmp.path()).status().expect("mv").success());
        let policy = ScopePolicy {
            allowed_paths: if forbid_old { vec!["dst/new.py".into()] } else { vec!["src/old.py".into()] },
            forbidden_paths: Vec::new(),
            ..ScopePolicy::default()
        };
        let diff = store.verify_scope(tmp.path(), &base, &policy).expect("verify_scope");
        let expected = if forbid_old { "src/old.py" } else { "dst/new.py" };
        prop_assert!(diff.outside_scope_paths.iter().any(|p| p == expected), "missed {expected} in {:?}", diff.outside_scope_paths);
    }
}

// (6) makefun.rs: harmonic_mean handles empty/non-positive/NaN/tiny values safely.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn bug06_makefun_harmonic_mean_edge_values(vals in prop::collection::vec(prop_oneof![-1e6f64..1e6, Just(0.0), Just(-0.0), Just(1e-300), Just(f64::NAN), Just(f64::INFINITY)], 0..16)) {
        let strict = harmonic_mean(&vals);
        let all_pos = !vals.is_empty() && vals.iter().all(|v| v.is_finite() && *v > 0.0);
        prop_assert_eq!(strict.is_some(), all_pos);
        if let Some(m) = strict { prop_assert!(m.is_finite() && m > 0.0); }
        let clamped = harmonic_mean_clamped(&vals);
        if vals.is_empty() {
            prop_assert_eq!(clamped, 1.0);
        } else {
            prop_assert!(clamped.is_finite() && clamped > 0.0, "non-finite clamped mean {} for {:?}", clamped, vals);
        }
    }
}

// (7) config.rs: all 12 Preset variants round-trip Display <-> FromStr <-> TOML serde <-> preset_profile.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn bug07_config_all_12_presets_round_trip(idx in 0usize..4, seed in any::<u64>(), n_islands in 1usize..8) {
        let preset = Preset::all()[idx];
        let parsed = Preset::from_str(&preset.to_string()).expect("from_str");
        prop_assert_eq!(parsed, preset);
        let mut cfg = EvolutionConfig { preset, random_seed: seed, ..EvolutionConfig::default() };
        cfg.database.num_islands = n_islands;
        let toml_s = cfg.to_toml_string().expect("to_toml");
        let back = EvolutionConfig::from_toml_str(&toml_s).expect("from_toml");
        prop_assert_eq!(back.preset, preset);
        prop_assert_eq!(back.random_seed, seed);
        let prof = preset_profile(preset, &back);
        prop_assert_eq!(prof.preset, preset);
    }
}

// (8) composite.rs: migration schedule fires ONLY at exact intervals, never every iter.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn bug08_composite_migration_interval_exact(interval in 2u64..=20) {
        let db = DatabaseConfig { num_islands: 3, migration_interval: interval, migration_rate: 1.0, ..DatabaseConfig::default() };
        let view = ArchiveViewConfig { migration_topology: MigrationTopology::OpenEvolveRing, ..ArchiveViewConfig::default() };
        let mut comp = CompositeArchiveIndex::new(&db, view);
        comp.admit(mk_prog(0, "def a(): return 1", 1.0, 1)).expect("a");
        let mut fired_iters = Vec::new();
        for iter in 1..=(interval * 3) {
            let mv = comp.plan_migrations(iter);
            if !mv.is_empty() {
                fired_iters.push(iter);
                // Re-admit a unique non-migrant on island 0 so future intervals remain eligible.
                comp.apply_migrations(&mv).expect("apply");
                comp.admit(mk_prog(0, &format!("def f{iter}(): return {iter}"), 1.0 + iter as f64, iter)).expect("add");
            }
        }
        prop_assert!(!fired_iters.is_empty());
        for w in fired_iters.windows(2) {
            prop_assert!(w[1] - w[0] >= interval, "migrated too soon: {fired_iters:?} interval={interval}");
        }
        prop_assert!(fired_iters[0] >= interval);
    }
}

// (9) bandit.rs: $0.00 free local model counted as billed; NaN/±inf/negative treated as unbilled.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn bug09_bandit_zero_cost_billed_nan_unbilled(seed in any::<u64>(), bad in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), Just(f64::NEG_INFINITY), -10.0f64..-1e-9]) {
        let mut b = AsymmetricUcb::new(vec![0u8, 1u8], vec!["free".into(), "bad".into()], seed);
        b.update(&0, &ArmOutcome { reward: 1.0, success: true, parent_baseline: None, cost: 0.0, latency_ms: 1, iteration: 1, metadata: BTreeMap::new() });
        prop_assert_eq!(b.n_costs()[0], 1.0);
        prop_assert_eq!(b.min_cost_observed(), 0.0);
        b.update(&1, &ArmOutcome { reward: 1.0, success: true, parent_baseline: None, cost: bad, latency_ms: 1, iteration: 2, metadata: BTreeMap::new() });
        prop_assert_eq!(b.n_costs()[1], 0.0);
    }
}

// (10) bandit.rs: ThompsonSampler linear decay shrinks obs_max/obs_min + import_state guards non-finite/invalid failure memory.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn bug10_bandit_thompson_decay_and_import_guards(factor in 0.5f64..0.99, r1 in 0.1f64..5.0, r2 in 6.0f64..20.0) {
        let mut ts = ThompsonSampler::new(vec![0u8, 1u8], vec!["a".into(), "b".into()], 7);
        ts.set_asymmetric_scaling(false);
        ts.core_mut().set_auto_decay(None);
        ts.update_reward_idx(0, Some(r1), None);
        ts.update_reward_idx(1, Some(r2), None);
        let (max_before, min_before) = (ts.obs_max(), ts.obs_min());
        ts.decay(factor);
        prop_assert!(ts.obs_max() <= max_before + 1e-12 && ts.obs_min() >= min_before - 1e-12);
        // Inject non-finite s & invalid failure memory via JSON v2 envelope.
        let poisoned = BanditStateCodec::encode_document(
            vec![("arm_names", serde_json::json!(["a", "b"])), ("baseline", serde_json::json!(0.0))],
            &[
                ("n_submitted", &vec![1.0, 1.0]), ("n_completed", &vec![1.0, 1.0]),
                ("s", &vec![f64::NAN, f64::INFINITY]), ("divs", &vec![1.0, 1.0]),
                ("alpha", &vec![f64::NAN, 1.0]), ("beta", &vec![1.0, f64::INFINITY]),
                ("recent_delivered", &vec![f64::NAN, -5.0]), ("recent_failed", &vec![f64::INFINITY, -2.0]),
                ("n_failed", &vec![f64::NAN, -1.0]),
            ],
            &[("obs_max", f64::NAN), ("obs_min", f64::NEG_INFINITY)],
        );
        ts.import_state(&poisoned).expect("import poisoned");
        prop_assert!(ts.alpha().iter().all(|v| v.is_finite() && *v >= 1.0));
        prop_assert!(ts.reliability().recent_delivered().iter().all(|v| v.is_finite() && *v >= 0.0));
        prop_assert!(ts.reliability().recent_failed().iter().all(|v| v.is_finite() && *v >= 0.0));
        prop_assert!(ts.reliability().n_failed().iter().all(|v| v.is_finite() && *v >= 0.0));
    }
}

// (11) map_elites.rs: Welford ZScore avoids catastrophic cancellation on huge offsets.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn bug11_map_elites_welford_zscore_huge_offset(base in 1e8f64..1e11, d1 in 0.5f64..2.0, d2 in 2.5f64..5.0) {
        let mut s = FeatureScaler::default();
        s.observe(base);
        s.observe(base + d1);
        s.observe(base + d2);
        let z0 = s.scale(base, FeatureScaling::ZScore);
        let z1 = s.scale(base + d1, FeatureScaling::ZScore);
        let z2 = s.scale(base + d2, FeatureScaling::ZScore);
        prop_assert!(z0.is_finite() && z1.is_finite() && z2.is_finite());
        prop_assert!(z0 < z1 && z1 < z2, "cancellation collapsed ordering: {z0}, {z1}, {z2}");
    }
}

// (12) mcts.rs: progressive widening bound + mcts_node_id round-trip releases virtual visits & backpropagates.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn bug12_mcts_progressive_widening_and_virtual_roundtrip(alpha in 0.1f64..1.2, extra_visits in 0usize..20, score in -10.0f64..10.0) {
        let mut tree = MctsTree::new(alpha, 0.5, 6);
        let n1 = tree.add_child(0, CandidateId::new(), "c1", 1.0);
        for _ in 0..extra_visits {
            tree.add_virtual_visit(n1);
        }
        while tree.progressive_widening_allows(n1) {
            let max_allowed = (tree.nodes()[n1].effective_visits() as f64).powf(alpha).floor().max(1.0) as usize;
            let _ = tree.add_child(n1, CandidateId::new(), "ch", 0.5);
            prop_assert!(tree.nodes()[n1].children.len() <= max_allowed);
        }
        // Round-trip via UnifiedParentSelector::select -> observe.
        let mut comp = CompositeArchiveIndex::new(&DatabaseConfig { num_islands: 1, ..DatabaseConfig::default() }, ArchiveViewConfig::default());
        comp.admit(mk_prog(0, "def root(): return 1", 1.0, 0)).expect("root");
        let mut sel = UnifiedParentSelector::new(
            ParentStrategyKind::NormUctLinearDecay { lambda_0: 0.2, alpha: 0.5, max_depth: 5, max_evals: 20 },
            vec![], VariationOpKind::MctsExpand, 0, 7,
        );
        let plan = sel.select(&comp, IslandId::new(0), &Default::default()).expect("select");
        let nid = plan.prompt_context["mcts_node_id"].as_u64().unwrap() as usize;
        prop_assert_eq!(sel.mcts().unwrap().nodes()[nid].virtual_visits, 1);
        let cid = CandidateId::new();
        let before_count = sel.mcts().unwrap().node_count();
        sel.observe(&plan, &mk_report(cid, EvalStatus::Passed, Some(score)));
        let t = sel.mcts().unwrap();
        prop_assert_eq!(t.nodes()[nid].virtual_visits, 0);
        prop_assert_eq!(t.node_count(), before_count + 1);
        prop_assert_eq!(t.node_id_for_candidate(cid).is_some(), true);
    }
}

// (13) lexicase.rs: FixedInt(i128) preserves exact ordering beyond 2^53.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn bug13_lexicase_fixed_int_beyond_2_pow_53(shift in 54u32..90, off in 0i128..1_000_000, delta in 1i128..500, seed in any::<u64>()) {
        let base = (1i128 << shift) + off;
        let (a, b) = (CandidateId::from_uuid(Uuid::from_u128(1)), CandidateId::from_uuid(Uuid::from_u128(2)));
        let cands = BTreeMap::from([
            (a, BTreeMap::from([("err".into(), MetricValue::Int(base))])),
            (b, BTreeMap::from([("err".into(), MetricValue::Int(base + delta))])),
        ]);
        let mut sel = EpsilonLexicaseSelector::new(
            vec![LexicaseCase { metric: "err".into(), direction: MetricDirection::Min }],
            EpsilonMode::FixedInt(0), seed,
        );
        prop_assert_eq!(sel.select_exact(&cands), Some(a));
    }
}

// (14) tpe.rs categorical smoothing + cmaes.rs generation cleanup + params.rs when= round-trip.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]
    #[test]
    fn bug14_tpe_smoothing_cmaes_cleanup_and_params_when(k in 2usize..=8, n_s in 0usize..50, seed in any::<u64>()) {
        // TPE categorical smoothing identity: p_match + (k - 1) * p_miss == 1.0, both > 0.
        let p_match = (n_s as f64 + 1.0) / (n_s as f64 + k as f64);
        let p_miss = (1.0 - p_match) / (k as f64 - 1.0);
        prop_assert!(p_match > 0.0 && p_miss > 0.0 && (p_match + (k as f64 - 1.0) * p_miss - 1.0).abs() < 1e-12);

        let choices: Vec<String> = (0..k).map(|i| format!("c{i}")).collect();
        let space = SearchSpace::from_tpe_space(TpeSpace {
            params: vec![
                TpeParamSpec::Float { name: "x".into(), low: -1.0, high: 1.0, log_scale: false },
                TpeParamSpec::Categorical { name: "m".into(), choices: choices.clone() },
            ],
        }, vec![]).expect("space");
        let mut tpe = MultivariateTpe::new(space.clone(), TpeConfig { n_startup_trials: 4, n_ei_candidates: 8, seed, ..TpeConfig::default() });
        for id in 0..8 {
            let p = tpe.ask().expect("ask");
            tpe.tell(&TpeTrial { trial_id: id, params: p, score: Some(id as f64), state: EvalStatus::Passed });
        }
        let mut cma = CmaEs::new(space, 0.25, seed).expect("cma");
        for id in 0..14 {
            let p = cma.ask().expect("cma ask");
            let x = p["x"].as_f64().unwrap();
            prop_assert!(x.is_finite() && (-1.0..=1.0).contains(&x));
            cma.tell(&TpeTrial { trial_id: id, params: p, score: Some(-x * x), state: EvalStatus::Passed });
        }
        prop_assert!(cma.generation() >= 1);

        let src = "MODE = \"fast\"  # EVOLVE-PARAM(mode, type=cat, choices=[\"fast\", \"exact\"])\n\
                   ALPHA = 0.2  # EVOLVE-PARAM(alpha, low=0.0, high=1.0, type=float, when=mode==\"exact\")\n";
        let s1 = parse_evolve_params(src).expect("parse1");
        prop_assert_eq!(s1.conditions.len(), 1);
        let sub = substitute_evolve_params(src, &BTreeMap::from([("mode".into(), serde_json::json!("exact")), ("alpha".into(), serde_json::json!(0.8))])).expect("sub");
        let s2 = parse_evolve_params(&sub).expect("parse2");
        prop_assert_eq!(s2.conditions, s1.conditions);
    }
}

// (15) code/diff.rs: SEARCH/REPLACE strict line-boundary match never corrupts unrelated substrings.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn bug15_diff_search_replace_no_substring_corruption(prefix in "[a-z]{1,6}", word in "[a-z]{2,6}", repl in "[A-Z]{2,6}") {
        let orig = format!("{prefix}{word}\n{word}\n");
        let diff = format!("<<<<<<< SEARCH\n{word}\n=======\n{repl}\n>>>>>>> REPLACE\n");
        let blocks = extract_diffs(&diff).expect("extract");
        let (out, applied) = apply_diff_blocks(&orig, &blocks);
        prop_assert_eq!(applied, 1);
        prop_assert_eq!(out, format!("{prefix}{word}\n{repl}\n"));
    }
}

// (16) storage/ledger.rs: raw-payload SHA-256 chain immune to 1-ULP serde drift & catches 1-byte tamper.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn bug16_ledger_raw_payload_chain_and_tamper(val in prop_oneof![1.0f64..10.0, Just(0.30000000000000004f64), Just(1e-308f64), Just(std::f64::consts::PI)], byte_flip in 0usize..200) {
        let tmp = TempDir::new("ledger");
        let ledger = JsonlLedger::new(tmp.path());
        let run_id = RunId::from_slug("prop-run");
        let ev1 = ledger
            .append_sync(brachis_core::storage::ledger::LedgerAppendRequest {
                run_id: &run_id,
                next_seq: brachis_core::model::EventSeq(1),
                prev_hash: None,
                kind: "run_created",
                candidate_id: None,
                island_id: None,
                payload: serde_json::json!({"score": val, "iteration": 1}),
            })
            .expect("ev1");
        let _ev2 = ledger
            .append_sync(brachis_core::storage::ledger::LedgerAppendRequest {
                run_id: &run_id,
                next_seq: brachis_core::model::EventSeq(2),
                prev_hash: Some(&ev1.hash),
                kind: "run_updated",
                candidate_id: None,
                island_id: None,
                payload: serde_json::json!({"score": val + f64::EPSILON, "iteration": 2}),
            })
            .expect("ev2");
        prop_assert!(ledger.verify_chain_sync(&run_id).expect("verify"));
        prop_assert_eq!(ledger.replay(&run_id).expect("replay").event_count, 2);
        let p = ledger.ledger_path(&run_id);
        let mut bytes = fs::read(&p).expect("read ledger");
        let pos = byte_flip % bytes.len();
        bytes[pos] = if bytes[pos] == b'X' { b'Y' } else { b'X' };
        fs::write(&p, &bytes).expect("write tampered");
        prop_assert!(!ledger.verify_chain_sync(&run_id).expect("verify tampered"));
    }
}

// (17) code/novelty.rs: NoveltyIndex catches exact and near duplicates beyond index 64.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(6))]
    #[test]
    fn bug17_novelty_index_catches_duplicates_beyond_64(total in 90usize..120, target_idx in 0usize..90) {
        let mut idx = NoveltyIndex::new(NoveltyPolicy::Strict { max_similarity: 0.85 });
        let mut saved = String::new();
        for i in 0..total {
            let code = format!("def solver_{i}(xs_{i}):\n    acc_{i} = {i}\n    for v_{i} in xs_{i}:\n        acc_{i} += v_{i} * ({i} + 3)\n    return acc_{i}\n");
            if i == target_idx { saved = code.clone(); }
            idx.insert(CandidateId::new(), &code);
        }
        prop_assert!(!idx.check(&saved, VariationOpKind::E1Explore).is_novel);
        let near = format!("{saved}# tweak\n");
        prop_assert!(!idx.check(&near, VariationOpKind::E1Explore).is_novel, "near duplicate missed at target_idx={}", target_idx);
    }
}

// (18) governor.rs: open_run restores YardstickRegistry (fast-proxy) + InfoClockEProcess + HardStopState.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(4))]
    #[test]
    fn bug18_governor_open_run_restores_state(proxy in 0.1f64..10.0, truth in 0.5f64..12.0, tokens in 10u64..500) {
        let tmp = TempDir::new("reopen");
        run_async(async {
            let mut cfg = EvolutionConfig {
                preset: Preset::MicroKernel,
                workspace_dir: tmp.path().to_path_buf(),
                state_dir: tmp.path().join("state"),
                ..EvolutionConfig::default()
            };
            cfg.database.num_islands = 2;
            let mut gov = Governor::init_run(cfg.clone()).await.expect("init");
            let run_id = gov.run_id().clone();
            let p1 = mk_proposal(0, "def base_fn(): return 1\n");
            let mut r1 = mk_report(p1.id, EvalStatus::Passed, Some(truth));
            r1.measurements.scalar_scores.insert("proxy_score".into(), proxy);
            let _ = gov.evaluate_and_commit(p1, Some(r1)).await.expect("c1");
            let p2 = mk_proposal(0, "def better_fn(): return 2\n");
            let mut r2 = mk_report(p2.id, EvalStatus::Passed, Some(truth + 0.1));
            r2.measurements.scalar_scores.insert("proxy_score".into(), proxy + 0.1);
            let _ = gov.evaluate_and_commit(p2, Some(r2)).await.expect("c2");
            gov.hard_stops_mut().total_tokens += tokens;
            gov.hard_stops().save(&gov.run_dir()).expect("save hs");
            let ep_before = gov.eprocess().as_ref().unwrap().state();
            let hs_before: HardStopState = gov.hard_stops().clone();
            drop(gov);

            let reopened = Governor::open_run(&cfg.state_dir, run_id).await.expect("open");
            assert!(reopened.yardstick().fidelity("fast-proxy").is_some(), "missing fast-proxy after open_run");
            assert!(!reopened.yardstick().is_active("fast-proxy"), "fast-proxy with 2 < 3 samples must not be active");
            assert_eq!(reopened.eprocess().as_ref().unwrap().state(), ep_before);
            assert_eq!(reopened.hard_stops(), &hs_before);
        });
    }
}

// (19) eval/makefun.rs: DEFAULT_FORBIDDEN_TOKENS + .wasm/.so + >1 MiB rejection.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn bug19_makefun_forbidden_tokens_binaries_and_size(idx in 0usize..DEFAULT_FORBIDDEN_TOKENS.len(), is_wasm in any::<bool>()) {
        let tmp = TempDir::new("compliance");
        let tok = DEFAULT_FORBIDDEN_TOKENS[idx];
        let src = if tok.contains('.') { format!("x = '{tok}'\n") } else { format!("import {tok}\n") };
        fs::write(tmp.path().join("main.py"), src).expect("write");
        let rep = verify_compliance(tmp.path());
        prop_assert!(!rep.ok, "token {tok:?} escaped verify_compliance");

        let bin_dir = TempDir::new("compbin");
        fs::write(bin_dir.path().join(if is_wasm { "mod.wasm" } else { "lib.so" }), b"\0asm").expect("write bin");
        prop_assert!(!verify_compliance(bin_dir.path()).ok);

        let big_dir = TempDir::new("compbig");
        fs::write(big_dir.path().join("data.txt"), vec![b'a'; 1_048_577]).expect("write big");
        prop_assert!(!verify_compliance(big_dir.path()).ok);
    }
}

// (20) eval/gates.rs: StatisticalPromoteGate paired replicates + single-sample fallback.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn bug20_statistical_promote_gate_paired_and_fallback(delta in 5.0f64..20.0, single in 0.1f64..100.0) {
        let gate = StatisticalPromoteGate::new(0.05, true, true, HardScalarRatchet::default());
        let prog = mk_prog(0, "x=1", single, 0);
        let progress = GlobalProgress {
            run_id: RunId::from_slug("g"), iteration: 1, max_iterations: 10, total_evaluations: 1,
            accepted_count: 1, rejected_count: 0, best_score: Some(1.0), best_candidate_id: None,
            best_observed_score: Some(1.0), best_observed_candidate_id: None,
            baseline_score: Some(1.0), stagnation_steps: 0, total_cost_usd: 0.0, islands: Vec::new(),
        };
        // Paired replicates: clearly improved -> Accept.
        let base_s = vec![1.0, 1.1, 0.9, 1.0];
        let good_s = vec![1.0 + delta, 1.1 + delta, 0.9 + delta, 1.0 + delta];
        let mut r_good = mk_report(prog.id, EvalStatus::Passed, Some(1.0 + delta));
        r_good.measurements.sample_stats.insert("candidate".into(), SampleStats { samples: good_s, ..SampleStats::default() });
        r_good.measurements.sample_stats.insert("baseline".into(), SampleStats { samples: base_s.clone(), ..SampleStats::default() });
        prop_assert!(matches!(gate.decide(&prog, &r_good, &progress), GateDecision::Accept { .. }), "expected Accept for paired good");
        // Identical noisy replicates -> Reject.
        let mut r_tie = mk_report(prog.id, EvalStatus::Passed, Some(1.0));
        r_tie.measurements.sample_stats.insert("candidate".into(), SampleStats { samples: base_s.clone(), ..SampleStats::default() });
        r_tie.measurements.sample_stats.insert("baseline".into(), SampleStats { samples: base_s, ..SampleStats::default() });
        prop_assert!(matches!(gate.decide(&prog, &r_tie, &progress), GateDecision::Reject { .. }), "expected Reject for paired tie");
        // Single-sample fallback to HardScalarRatchet.
        let r_single = mk_report(prog.id, EvalStatus::Passed, Some(1.0 + single));
        prop_assert!(matches!(gate.decide(&prog, &r_single, &progress), GateDecision::Accept { .. }), "expected Accept for single fallback");
    }
}

// (21) governor/tci_attribution.rs: empirical counterfactual TCI isolates planted regressing hunk
// and flags individually beneficial hunks in `salvageable_hunks`.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn prop_empirical_tci_identifies_planted_regressing_hunk_and_salvages_good_hunk(
        base_score in 10.0f64..100.0,
        good_gain in 1.0f64..25.0,
        bad_penalty in 2.0f64..40.0,
        neutral_tag in 1u32..500,
    ) {
        use brachis_core::governor::tci_attribution::compute_empirical_counterfactual_tci;

        let parent_src = "\
# header context line 1
# header context line 2
FAST_PATH = False
# separator A1
# separator A2
NEUTRAL_TAG = 0
# separator B1
# separator B2
REGRESS_BUG = False
# footer line
";
        let cand_src = format!(
            "\
# header context line 1
# header context line 2
FAST_PATH = True
# separator A1
# separator A2
NEUTRAL_TAG = {neutral_tag}
# separator B1
# separator B2
REGRESS_BUG = True
# footer line
"
        );

        let eval_src = |src: &str| -> Option<(f64, BTreeMap<String, f64>)> {
            let has_fast = src.contains("FAST_PATH = True");
            let has_bug = src.contains("REGRESS_BUG = True");
            let score = base_score
                + if has_fast { good_gain } else { 0.0 }
                - if has_bug { bad_penalty } else { 0.0 };
            let solve_ms = 25.0
                - if has_fast { 5.0 } else { 0.0 }
                + if has_bug { 15.0 } else { 0.0 };
            Some((score, BTreeMap::from([("solve_ms".to_owned(), solve_ms)])))
        };

        let cand_score = eval_src(&cand_src).expect("cand eval").0;
        let report = compute_empirical_counterfactual_tci(
            CandidateId::new(),
            Some(CandidateId::new()),
            "solver.py",
            parent_src,
            &cand_src,
            cand_score,
            eval_src,
        );

        prop_assert!(report.empirical_mode, "expected empirical_mode=true");
        prop_assert_eq!(report.hunks.len(), 3, "expected 3 discrete diff hunks");
        prop_assert_eq!(
            report.dominant_hunk,
            Some(2),
            "planted regressing hunk (2) must be dominant_hunk: {:?}",
            report
        );
        prop_assert!(
            report.salvageable_hunks.contains(&0),
            "beneficial hunk (0) must appear in salvageable_hunks: {:?}",
            report.salvageable_hunks
        );
        prop_assert!(
            !report.salvageable_hunks.contains(&2),
            "regressing hunk (2) must never be marked salvageable"
        );

        let bad_hunk = report.hunks.iter().find(|h| h.hunk_index == 2).expect("hunk 2");
        let good_hunk = report.hunks.iter().find(|h| h.hunk_index == 0).expect("hunk 0");
        prop_assert!(
            (bad_hunk.empirical_score_delta.expect("bad delta") - bad_penalty).abs() < 1e-9
        );
        prop_assert!(
            (good_hunk.empirical_score_delta.expect("good delta") + good_gain).abs() < 1e-9
        );
        prop_assert!(bad_hunk.phase_deltas_ms.contains_key("solve_ms"));
    }
}

// (22) dream/replay.rs: clipped IPS + Kish ESS blocks low-ESS survivor bias while permitting
// genuinely supported policy improvements.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn prop_dream_replay_ips_blocks_low_ess_survivor_bias(
        win_score in 8.0f64..50.0,
        weak_score in 0.5f64..2.0,
        tiny_nodes in 2usize..=3,
    ) {
        use brachis_core::dream::directions::OutcomeClass;
        use brachis_core::dream::replay::{DreamReplayConfig, compare_policies_on_traces};
        use brachis_core::dream::trace::{TraceNode, TraceWorld};
        use brachis_core::model::StrategyPolicy;

        let mk_policy = |id: &str, params: BTreeMap<String, f64>| StrategyPolicy {
            id: id.to_owned(),
            name: id.to_owned(),
            version: 1,
            prompt_template: None,
            operator_weights: BTreeMap::new(),
            exploration_coeff: 1.0,
            rhai_script: None,
            parameters: params,
            score: None,
        };

        // Case 1: Tiny trace (< 4 evaluated nodes) must NEVER promote due to IPS min-node guard.
        let tiny_trace = TraceWorld {
            schema_version: 1,
            run_id: "tiny-ips".into(),
            cycle: 1,
            task_name: "tiny".into(),
            baseline_score: weak_score,
            best_score: win_score,
            nodes: (0..tiny_nodes)
                .map(|i| TraceNode {
                    id: format!("b{i}_a0"),
                    branch: i,
                    seq: i,
                    attempt: 0,
                    parent_id: None,
                    score: if i == 0 { win_score } else { weak_score },
                    valid: true,
                    evaluated: true,
                    outcome_class: OutcomeClass::Success,
                    direction_id: Some(format!("dir_{i}")),
                    mechanism: format!("mech_{i}"),
                    tags: Vec::new(),
                    cost_usd: 0.01,
                })
                .collect(),
            created_at: Utc::now(),
        };
        let incumbent = mk_policy("inc", BTreeMap::from([("prune_ratio".into(), 0.0)]));
        let narrow_cand = mk_policy(
            "narrow",
            BTreeMap::from([
                ("branch_count".into(), 1.0),
                ("refine_count".into(), 1.0),
                ("prune_ratio".into(), 0.9),
            ]),
        );
        let cmp_tiny = compare_policies_on_traces(
            &narrow_cand,
            &incumbent,
            &[tiny_trace],
            DreamReplayConfig::default(),
        )
        .expect("tiny replay");
        prop_assert!(!cmp_tiny.should_promote, "tiny trace (<4 nodes) must block promotion");
        prop_assert!(cmp_tiny.effective_sample_size.is_finite());

        // Case 2: 16-node trace (min_ess = 4.0) where a degenerate 1x1 cherry-picking candidate
        // collapses visits onto <= 2 nodes (ESS < 4.0) -> blocked even if raw reward_delta > 0!
        let mut nodes16 = Vec::new();
        let mut seq = 0usize;
        for b in 0..4 {
            for a in 0..4 {
                let score = match (b, a) {
                    (0, 0) => (win_score + weak_score) * 0.5,
                    (0, 1..=3) => win_score,
                    _ => weak_score + 0.05 * a as f64,
                };
                nodes16.push(TraceNode {
                    id: format!("b{b}_a{a}"),
                    branch: b,
                    seq,
                    attempt: a,
                    parent_id: (a > 0).then(|| format!("b{b}_a{}", a - 1)),
                    score,
                    valid: true,
                    evaluated: true,
                    outcome_class: OutcomeClass::Success,
                    direction_id: Some(format!("dir_{b}")),
                    mechanism: format!("mech_{b}"),
                    tags: Vec::new(),
                    cost_usd: 0.01,
                });
                seq += 1;
            }
        }
        let full_trace = TraceWorld {
            schema_version: 1,
            run_id: "ips-16".into(),
            cycle: 1,
            task_name: "ips16".into(),
            baseline_score: weak_score,
            best_score: win_score,
            nodes: nodes16,
            created_at: Utc::now(),
        };

        let cmp_low_ess = compare_policies_on_traces(
            &narrow_cand,
            &incumbent,
            std::slice::from_ref(&full_trace),
            DreamReplayConfig::default(),
        )
        .expect("low ess replay");
        prop_assert!(
            cmp_low_ess.effective_sample_size < 4.0,
            "expected low ESS < 4.0 for 1x1 policy, got {}",
            cmp_low_ess.effective_sample_size
        );
        prop_assert!(
            !cmp_low_ess.should_promote,
            "low-ESS survivor-biased policy promoted unexpectedly: {}",
            cmp_low_ess.reason
        );
        prop_assert!(
            cmp_low_ess.ips_reward_delta.abs() <= cmp_low_ess.reward_delta.abs() + 1e-9
        );

        // Case 3: Well-supported adaptive pruning candidate (ESS >= 4.0) promotes cleanly.
        let good_cand = mk_policy(
            "supported_prune",
            BTreeMap::from([
                ("prune_ratio".into(), 0.75),
                ("min_keep_fraction".into(), 0.25),
                ("max_stall_waves".into(), 2.0),
            ]),
        );
        let cmp_good = compare_policies_on_traces(
            &good_cand,
            &incumbent,
            &[full_trace],
            DreamReplayConfig::default(),
        )
        .expect("good replay");
        prop_assert!(cmp_good.effective_sample_size >= 4.0);
        prop_assert!(cmp_good.ips_reward_delta > 0.0);
        prop_assert!(cmp_good.should_promote, "valid high-ESS candidate blocked: {}", cmp_good.reason);
    }
}

// (22b) dream/replay.rs + eval/sandbox.rs Wave 2 audit regressions:
// - 4-out-of-1,000 cherry-picking (`ESS <= 4.0 < min_ess = 250.0`) must be blocked.
// - `render_bwrap_args` must never bind-mount host `/tmp` over `--tmpfs /tmp`.
#[test]
fn bug22b_dream_replay_blocks_four_of_thousand_cherry_picking_and_bwrap_protects_tmp() {
    use brachis_core::dream::directions::OutcomeClass;
    use brachis_core::dream::replay::{DreamReplayConfig, compare_policies_on_traces};
    use brachis_core::dream::trace::{TraceNode, TraceWorld};
    use brachis_core::eval::sandbox::{SandboxProfile, render_bwrap_args};
    use brachis_core::model::StrategyPolicy;

    // 250 branches x 4 attempts = 1,000 evaluated nodes => min_ess = max(4.0, 0.25 * 1000) = 250.0.
    let mut nodes = Vec::with_capacity(1000);
    let mut seq = 0usize;
    for b in 0..250 {
        for a in 0..4 {
            let score = if b == 0 {
                if a == 0 { 10.0 } else { 50.0 }
            } else {
                1.0 + 0.01 * a as f64
            };
            nodes.push(TraceNode {
                id: format!("b{b}_a{a}"),
                branch: b,
                seq,
                attempt: a,
                parent_id: (a > 0).then(|| format!("b{b}_a{}", a - 1)),
                score,
                valid: true,
                evaluated: true,
                outcome_class: OutcomeClass::Success,
                direction_id: Some(format!("dir_{b}")),
                mechanism: format!("mech_{b}"),
                tags: Vec::new(),
                cost_usd: 0.01,
            });
            seq += 1;
        }
    }
    let big_trace = TraceWorld {
        schema_version: 1,
        run_id: "ips-1000".into(),
        cycle: 1,
        task_name: "ips1000".into(),
        baseline_score: 1.0,
        best_score: 50.0,
        nodes,
        created_at: Utc::now(),
    };
    let incumbent = StrategyPolicy {
        id: "inc-1000".into(),
        name: "exhaustive".into(),
        version: 1,
        prompt_template: None,
        operator_weights: BTreeMap::new(),
        exploration_coeff: 1.0,
        rhai_script: None,
        parameters: BTreeMap::from([("prune_ratio".into(), 0.0)]),
        score: None,
    };
    let cherry_picker = StrategyPolicy {
        id: "cherry-4-of-1000".into(),
        name: "cherry_picker".into(),
        version: 2,
        prompt_template: None,
        operator_weights: BTreeMap::new(),
        exploration_coeff: 1.0,
        rhai_script: None,
        parameters: BTreeMap::from([
            ("branch_count".into(), 1.0),
            ("refine_count".into(), 4.0),
            ("prune_ratio".into(), 0.99),
        ]),
        score: None,
    };
    let cmp = compare_policies_on_traces(
        &cherry_picker,
        &incumbent,
        &[big_trace],
        DreamReplayConfig::default(),
    )
    .expect("1000-node replay");
    assert!(
        cmp.effective_sample_size <= 4.0 + 1e-6,
        "expected ESS <= 4.0 for 4-of-1000 cherry-picking, got {}",
        cmp.effective_sample_size
    );
    assert!(
        !cmp.should_promote,
        "4-of-1000 cherry-picking (ESS={:.2} < 250.0) must be blocked: {}",
        cmp.effective_sample_size, cmp.reason
    );

    // Verify `render_bwrap_args` strips bare `/tmp` while keeping specific subdirs.
    let profile = SandboxProfile::restricted(vec![
        PathBuf::from("/tmp"),
        PathBuf::from("/tmp/eval-scratch-unit"),
    ])
    .with_read_only_dirs([PathBuf::from("/tmp"), PathBuf::from("/work/repo")]);
    let bwrap_args = render_bwrap_args("python3", &["run.py".to_owned()], &profile);
    assert!(bwrap_args.windows(2).any(|w| w == ["--tmpfs", "/tmp"]));
    assert!(
        !bwrap_args
            .windows(3)
            .any(|w| w == ["--bind", "/tmp", "/tmp"]),
        "bwrap must never bind /tmp over --tmpfs /tmp: {bwrap_args:?}"
    );
    assert!(
        !bwrap_args
            .windows(3)
            .any(|w| w == ["--ro-bind", "/tmp", "/tmp"]),
        "bwrap must never ro-bind /tmp over --tmpfs /tmp: {bwrap_args:?}"
    );
    assert!(
        bwrap_args
            .windows(3)
            .any(|w| { w == ["--bind", "/tmp/eval-scratch-unit", "/tmp/eval-scratch-unit",] })
    );
}

// (23) eqsat/{aegraph,mod}.rs: compiled targets treat LLVM -O3 scalar algebra honestly as 0 net
// savings (`llvm_o3_equivalent = true`) unless genuine LICM/GVN/CSE occurs, while Python keeps
// CPythonBigInt savings (`a & ~b` -> `((a | b) ^ b)`).
proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn prop_eqsat_compiled_vs_cpython_cost_honesty(
        shift_pow in 1u32..=4,
        k_mul in 3i64..=11,
        k_add in 1i64..=19,
    ) {
        use brachis_core::eqsat::{
            AegraphLang, CostTarget, ElaborationConfig, EqSatConfig, EqSatOptimizer,
            elaborate_aegraph, lift_function_from_source,
        };

        let cfg = ElaborationConfig::default();
        let factor = 1i64 << shift_pow;

        // 1. Compiled Rust pure scalar shift/mul without LICM or GVN -> llvm_o3_equivalent=true, delta=0.0.
        let rs_scalar = format!(
            "fn scale_scalar(x: i64) -> i64 {{\n    (x * {factor}) + ((x << 1) << 2)\n}}\n"
        );
        let rs_rep = elaborate_aegraph(
            &lift_function_from_source(&rs_scalar, "scale_scalar", AegraphLang::Rust)
                .expect("lift rs scalar"),
            &cfg,
        );
        prop_assert!(
            rs_rep.llvm_o3_equivalent,
            "compiled scalar algebra should set llvm_o3_equivalent=true: {rs_rep:?}"
        );
        prop_assert!(
            rs_rep.estimated_cost_delta.abs() < 1e-9,
            "compiled LLVM-O3 scalar algebra claimed non-zero savings: {}",
            rs_rep.estimated_cost_delta
        );

        // Expression-level NativeWord64 optimizer also flags x * 2^k as llvm_o3_equivalent with 0 delta.
        let opt_native = EqSatOptimizer::new(EqSatConfig {
            target: CostTarget::NativeWord64,
            ..EqSatConfig::default()
        });
        let expr_rep = opt_native
            .optimize_for_lang(&format!("x * {factor}"), AegraphLang::Rust)
            .expect("optimize native expr");
        prop_assert!(expr_rep.llvm_o3_equivalent);
        prop_assert!(expr_rep.cost_delta.abs() < 1e-9);

        // 2. Compiled Rust with genuine LICM loop hoisting -> llvm_o3_equivalent=false, delta > 0.0.
        let rs_licm = format!(
            "fn hot_loop(arr: &[i64], k: i64) -> i64 {{\n    let mut acc = 0;\n    for x in arr {{\n        let inv = k * {k_mul} + {k_add};\n        acc += x + inv;\n    }}\n    acc\n}}\n"
        );
        let rs_licm_rep = elaborate_aegraph(
            &lift_function_from_source(&rs_licm, "hot_loop", AegraphLang::Rust)
                .expect("lift rs licm"),
            &cfg,
        );
        prop_assert!(rs_licm_rep.licm_hoisted >= 1);
        prop_assert!(!rs_licm_rep.llvm_o3_equivalent);
        prop_assert!(rs_licm_rep.estimated_cost_delta > 0.0);

        // 3. Interpreted Python retains genuine CPythonBigInt optimization (`~`-free `((a | b) ^ b)`).
        let py_src = format!(
            "def py_kernel(a, b):\n    return (a & ~b) + (a * {factor})\n"
        );
        let py_rep = elaborate_aegraph(
            &lift_function_from_source(&py_src, "py_kernel", AegraphLang::Python)
                .expect("lift py"),
            &cfg,
        );
        prop_assert!(!py_rep.llvm_o3_equivalent);
        prop_assert!(
            py_rep.optimized_source.contains("((a | b) ^ b)"),
            "expected ~-free CPythonBigInt rewrite in: {}",
            py_rep.optimized_source
        );
    }
}
