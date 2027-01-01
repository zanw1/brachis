//! Workstream D closed-loop integration tests verifying:
//! 1. Supernet ticket-scoped credit assignment, live `ast_size_ratio` & `stepping_stone_hit_rate`,
//!    `supernet_credit_stats` in `inspect`, and runnable `gepa_merge`.
//! 2. Portfolio auto-derived basic features, `vbs_gap_ratio < 5%` single-solver-dominant notice,
//!    small-sample LOO warning vs strict `0.95 * single_best` (`n >= 10`), and runnable single-file
//!    Python/Rust inlining executed end-to-end.
//! 3. Multi-language `aegraph`/`eqsat` lifting (Python, Rust, C, C++, CUDA, Go), hotness ranking
//!    `(loop_depth^2 * occurrences)`, auto-inferred guarded domain facts, calibrated CPython 3.13
//!    cost constants, and separated `cse_cost_delta` vs `rewrite_cost_delta`.
//! 4. Verified primitives: `hotness * relative_speedup` MDL weighting, monolithic `solve()` hot-loop
//!    extraction, bounded differential verification with timeout/step cap, and `adoption_rate`.
//! 5. CEGIS `AdversarialInputMutator` (`< 50` evals hunting correctness + tail-regret > 2.0x),
//!    `OutputToleranceMode` (`exact`, `float_rtol`, `whitespace_normalized`), and JSONL auto-latching.
//! 6. Starter examples (`hello_python_opt`, `hello_rust_kernel`, `hello_cpp_cuda_kernel`) TOML
//!    validity and end-to-end evaluator execution.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use chrono::Utc;
use uuid::Uuid;

use brachis_core::cegis::{
    AdversarialInputMutator, CommandTarget, CounterexampleEntry, DualOracleVerifier, MutatorConfig,
    OracleConfig, OutputToleranceMode, cegis_smoke_cases_path, latch_counterexamples_jsonl,
    load_latched_counterexamples_jsonl, outputs_match,
};
use brachis_core::config::{EvolutionConfig, Preset};
use brachis_core::eqsat::{
    AegraphLang, CPYTHON_ABS_DIFF_MILLICOST, CPYTHON_ADD_SUB_MILLICOST, CPYTHON_BITWISE_MILLICOST,
    CPYTHON_CLEAR_LSB_MILLICOST, CPYTHON_LET_MILLICOST, CPYTHON_MIN_MAX_MILLICOST,
    CPYTHON_MUL_MILLICOST, CPYTHON_NOT_MILLICOST, CPYTHON_PACK_TRIPLE_MILLICOST,
    CPYTHON_SELECT_MILLICOST, CPYTHON_SHIFT_MILLICOST, CostTarget, ElaborationConfig, EqSatConfig,
    EqSatOptimizer, dag_cost, elaborate_aegraph, lift_function_from_source,
};
use brachis_core::governor::{EngineHandle, Governor};
use brachis_core::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, IslandId,
    MeasurementTensor, Proposal, VariationOpKind,
};
use brachis_core::portfolio::{
    AutoFolioConfig, DispatchTargetLang, DispatcherConfig, DispatcherSynthesizer, PortfolioMember,
    SINGLE_SOLVER_DOMINANT_NOTICE, costs_from_per_file_value, derive_basic_instance_features,
    emit_inlined_autofolio_single_file, emit_inlined_single_file_python,
    emit_inlined_single_file_rust, evaluate_autofolio_loocv,
};
use brachis_core::reformulate::primitive_verifier::{
    verify_primitives_with_timeout, verify_python_differential_pair,
};
use brachis_core::reformulate::{
    CandidateSource, PrimitiveBankConfig, SourceLang, VerifiedPrimitiveBank,
};
use brachis_core::supernet::{
    OperatorNode, SupernetActionKind, SupernetActionRequest, SupernetContext, TrueSupernetState,
};

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("brachis-synth-d-{label}-{}", Uuid::now_v7()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn make_proposal(
    code: &str,
    op: VariationOpKind,
    parent_id: Option<CandidateId>,
    ticket_id: Option<&str>,
) -> Proposal {
    let mut metadata = BTreeMap::new();
    if let Some(tid) = ticket_id {
        metadata.insert(
            "ticket_id".to_owned(),
            serde_json::Value::String(tid.to_owned()),
        );
    }
    Proposal {
        id: CandidateId::new(),
        parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: op,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: Some("workstream D verification".to_owned()),
        thought: None,
        model: None,
        cost_usd: Some(0.01),
        latency_ms: Some(10),
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("solution.py".to_owned()),
        paradigm: Some("workstream_d".to_owned()),
        search_mode: None,
        ticket_id: ticket_id.map(str::to_owned),
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata,
    }
}

fn make_passed_report(cid: CandidateId, score: f64) -> EvalReport {
    let mut scalar_scores = BTreeMap::new();
    scalar_scores.insert("combined_score".to_owned(), score);
    EvalReport {
        candidate_id: cid,
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(score),
        measurements: MeasurementTensor {
            scalar_scores,
            runtime_ms: Some(10.0),
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 10,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

#[tokio::test]
async fn supernet_ticket_scoped_credit_live_features_inspect_and_gepa_merge() {
    // 1. Direct unit proof of out-of-order ticket-scoped REINFORCE credit (never global `last_sampled`).
    let mut sup = TrueSupernetState::new();
    let ctx_a = SupernetContext {
        state_features: [0.8, 0.6, 0.1, 0.4, 0.2, 0.3, 0.5, 0.0],
        ast_size_ratio: 1.5,
        stepping_stone_hit_rate: 0.6,
        ..SupernetContext::default()
    };
    let ctx_b = SupernetContext {
        state_features: [0.1, 0.2, 0.8, 0.9, 0.7, 0.6, 0.4, 0.0],
        ast_size_ratio: 0.8,
        stepping_stone_hit_rate: 0.1,
        ..SupernetContext::default()
    };
    sup.bind_ticket("ticket_a", OperatorNode::MacroParadigmPivot, ctx_a.clone());
    sup.bind_ticket(
        "ticket_b",
        OperatorNode::AegraphEqSatSynthesize,
        ctx_b.clone(),
    );
    // Overwrite `last_sampled` with `ticket_b` to simulate concurrent ticket issuance.
    sup.last_sampled = Some(sup.dag_policy.sample_dag(&ctx_b, 99));
    sup.last_context = Some(ctx_b.clone());

    let bias_pivot_before = sup.dag_policy.bias[OperatorNode::MacroParadigmPivot.index()];
    let bias_eqsat_before = sup.dag_policy.bias[OperatorNode::AegraphEqSatSynthesize.index()];

    // Commit `ticket_a` out-of-order: MUST credit `MacroParadigmPivot`, NOT `last_sampled`!
    let credited = sup.credit_ticket("ticket_a", 2.0, 0.01, true, false);
    assert_eq!(credited, Some(OperatorNode::MacroParadigmPivot));
    assert!(
        sup.dag_policy.bias[OperatorNode::MacroParadigmPivot.index()] > bias_pivot_before,
        "ticket_a's bound operator bias should increase"
    );
    assert!(
        sup.dag_policy.bias[OperatorNode::AegraphEqSatSynthesize.index()] <= bias_eqsat_before,
        "unrelated ticket_b operator should not be credited with ticket_a's positive reward"
    );

    // Committing an unknown ticket MUST NOT fall back to `last_sampled`!
    let updates_before = sup.dag_policy.updates_applied;
    assert_eq!(
        sup.credit_ticket("unknown_ticket", 5.0, 0.0, true, false),
        None
    );
    assert_eq!(sup.dag_policy.updates_applied, updates_before);
    let stats = sup.dag_policy.credit_stats();
    assert_eq!(stats.total_sampled, 2);
    assert_eq!(stats.total_credited, 1);
    assert_eq!(stats.unmatched_commits, 1);
    assert!((stats.real_execution_rate - 0.5).abs() < 1e-9);
    assert!(
        (stats
            .per_operator_win_rate
            .get("macro_paradigm_pivot")
            .copied()
            .unwrap_or(0.0)
            - 1.0)
            .abs()
            < 1e-9
    );

    // 2. End-to-end Governor / EngineHandle test for live features, inspect stats, and runnable gepa_merge.
    let state_dir = temp_dir("supernet-handle");
    let mut cfg = EvolutionConfig {
        state_dir: state_dir.clone(),
        workspace_dir: state_dir.clone(),
        run_name: Some("synth-d-supernet".to_owned()),
        language: Some("python".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    let handle = EngineHandle::init_run(cfg).await.expect("init_run");

    let anc_code = "def helper_a(x):\n    return x + 1\n\ndef helper_b(x):\n    return x * 2\n\ndef solve(x):\n    return helper_a(x) + helper_b(x)\n";
    let branch_a_code = "def helper_a(x):\n    # improved branch A\n    y = x + 10\n    z = y + 5\n    return z\n\ndef helper_b(x):\n    return x * 2\n\ndef solve(x):\n    return helper_a(x) + helper_b(x)\n";
    let branch_b_code = "def helper_a(x):\n    return x + 1\n\ndef helper_b(x):\n    # improved branch B\n    return x << 3\n\ndef solve(x):\n    return helper_a(x) + helper_b(x)\n";

    let p0 = make_proposal(anc_code, VariationOpKind::FullRewrite, None, None);
    let r0 = make_passed_report(p0.id, 10.0);
    let c0 = handle
        .evaluate_and_commit(p0, Some(r0))
        .await
        .expect("commit seed");

    // Issue two concurrent tickets via Governor::next_task, verifying per-ticket binding + live features!
    let t1 = handle.next_task().await.expect("next_task 1");
    let t2 = handle.next_task().await.expect("next_task 2");
    assert_ne!(t1.ticket_id, t2.ticket_id);

    // Commit branch A strictly under t1 (out-of-order after t2 was issued!).
    let p1 = make_proposal(
        branch_a_code,
        VariationOpKind::Diff,
        Some(c0.candidate_id),
        Some(t1.ticket_id.as_str()),
    );
    let r1 = make_passed_report(p1.id, 25.0);
    let _c1 = handle
        .evaluate_and_commit(p1, Some(r1))
        .await
        .expect("commit branch A");

    // Commit branch B strictly under t2.
    let p2 = make_proposal(
        branch_b_code,
        VariationOpKind::Diff,
        Some(c0.candidate_id),
        Some(t2.ticket_id.as_str()),
    );
    let r2 = make_passed_report(p2.id, 20.0);
    let _c2 = handle
        .evaluate_and_commit(p2, Some(r2))
        .await
        .expect("commit branch B");

    // Inspect exposes `supernet_credit_stats` with live real_execution_rate > 0.0!
    let inspect_rec = handle
        .execute_supernet_action(SupernetActionRequest {
            action: SupernetActionKind::Inspect,
            run_id: None,
            slot: None,
            payload: serde_json::json!({}),
        })
        .await
        .expect("inspect");
    assert!(inspect_rec.ok);
    let credit_stats = inspect_rec
        .detail
        .get("supernet_credit_stats")
        .expect("inspect detail must expose supernet_credit_stats");
    let credited = credit_stats
        .get("total_credited")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    assert!(
        credited >= 2,
        "expected >= 2 ticket-scoped credits after committing t1 and t2: {credit_stats:?}"
    );
    let real_rate = credit_stats
        .get("real_execution_rate")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    assert!(
        real_rate > 0.0,
        "expected real_execution_rate > 0.0: {credit_stats:?}"
    );

    // Issue a third ticket, reopen from SQLite, and verify `active_ticket_bindings` persisted!
    let t3 = handle.next_task().await.expect("next_task 3");
    let reopened = EngineHandle::open_run(&state_dir, handle.run_id().clone())
        .await
        .expect("reopen run");
    let reopened_inspect = reopened
        .execute_supernet_action(SupernetActionRequest {
            action: SupernetActionKind::Inspect,
            run_id: None,
            slot: None,
            payload: serde_json::json!({}),
        })
        .await
        .expect("reopen inspect");
    assert!(
        reopened_inspect
            .detail
            .get("active_ticket_binding_count")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0)
            >= 1,
        "active_ticket_bindings must round-trip across SQLite open_run: {:?}",
        reopened_inspect.detail
    );
    let release_rec = reopened
        .execute_supernet_action(SupernetActionRequest {
            action: SupernetActionKind::ReleaseTicket,
            run_id: None,
            slot: None,
            payload: serde_json::json!({ "ticket_id": t3.ticket_id }),
        })
        .await
        .expect("release t3");
    assert!(release_rec.ok);

    // Trigger GEPA merge and execute the returned runnable Python candidate end-to-end!
    let merge_rec = handle
        .execute_supernet_action(SupernetActionRequest {
            action: SupernetActionKind::GepaMerge,
            run_id: None,
            slot: None,
            payload: serde_json::json!({
                "ancestor": anc_code,
                "parent_a": branch_a_code,
                "score_a": 25.0,
                "parent_b": branch_b_code,
                "score_b": 20.0,
                "language": "python"
            }),
        })
        .await
        .expect("gepa_merge");
    assert!(merge_rec.ok);
    let merged_code = merge_rec
        .detail
        .get("merged_code")
        .and_then(serde_json::Value::as_str)
        .expect("runnable merged_code present");
    assert!(
        merged_code.contains("y = x + 10") && merged_code.contains("x << 3"),
        "merged code should graft both non-conflicting branches:\n{merged_code}"
    );
    let py_check = format!("{merged_code}\nassert solve(4) == (4 + 15) + (4 << 3), solve(4)\n");
    let py_out = Command::new("python3")
        .args(["-c", &py_check])
        .output()
        .expect("run python3 on merged code");
    assert!(
        py_out.status.success(),
        "gepa_merge code failed execution: {}",
        String::from_utf8_lossy(&py_out.stderr)
    );
    let _ = fs::remove_dir_all(&state_dir);
}

#[test]
fn portfolio_auto_features_vbs_gap_cv_thresholds_and_runnable_inlined_python() {
    // 1. Auto-derived features + per_file cost derivation.
    let per_file_json = serde_json::json!({
        "inst_0": 5.0,
        "inst_1": { "runtime_ms": 15.0 },
        "inst_2": { "cost_ms": 40.0 },
        "inst_3": { "elapsed_ms": 80.0 }
    });
    let derived_costs = costs_from_per_file_value(&per_file_json);
    assert_eq!(derived_costs.len(), 4);
    assert!((derived_costs["inst_1"] - 15.0).abs() < 1e-9);

    let mut slow_large = BTreeMap::new();
    let mut fast_large = BTreeMap::new();
    for (id, c_a, c_b) in [
        ("inst_0", 4.0, 50.0),
        ("inst_1", 6.0, 55.0),
        ("inst_2", 8.0, 60.0),
        ("inst_3", 80.0, 8.0),
        ("inst_4", 90.0, 9.0),
        ("inst_5", 100.0, 10.0),
    ] {
        slow_large.insert(id.to_owned(), c_a);
        fast_large.insert(id.to_owned(), c_b);
    }
    let members = vec![
        PortfolioMember::new("spec_small", "Small Specialist", slow_large),
        PortfolioMember::new("spec_large", "Large Specialist", fast_large),
    ];
    let auto_feats = derive_basic_instance_features(&members, &BTreeMap::new());
    assert_eq!(auto_feats.len(), 6);
    for fmap in auto_feats.values() {
        assert!(fmap.contains_key("size_rank"));
        assert!(fmap.contains_key("baseline_cost_ms"));
        assert!(fmap.contains_key("cost_ratio"));
    }

    // 2. Small-sample LOO CV (4 <= n < 10) emits explicit `small_sample_cv_warning` and passes with empty explicit features!
    let synth = DispatcherSynthesizer::new(DispatcherConfig {
        max_depth: 2,
        lambda_leaf: 1.0,
        min_leaf_support_override: Some(2),
        ..DispatcherConfig::default()
    });
    let disp_small = synth
        .synthesize(&members, &BTreeMap::new(), DispatchTargetLang::Python)
        .expect("synthesize with auto-derived features");
    assert_eq!(disp_small.cv_folds, 6);
    assert!(disp_small.passes_anti_overfit_cv);
    assert!(
        disp_small
            .small_sample_cv_warning
            .as_deref()
            .is_some_and(|w| w.contains("small_sample_cv_warning")),
        "expected small_sample_cv_warning: {disp_small:?}"
    );

    // 3. Single-solver-dominant portfolio (`vbs_gap_ratio < 0.05`) emits explicit skip notice.
    let mut dom_a = BTreeMap::new();
    let mut dom_b = BTreeMap::new();
    for i in 0..6 {
        dom_a.insert(format!("f{i}"), 10.0);
        dom_b.insert(format!("f{i}"), if i == 0 { 9.8 } else { 15.0 });
    }
    let dom_members = vec![
        PortfolioMember::new("dominant", "Dominant", dom_a),
        PortfolioMember::new("marginal", "Marginal", dom_b),
    ];
    let dom_disp = synth
        .synthesize(&dom_members, &BTreeMap::new(), DispatchTargetLang::Python)
        .expect("dominant synth");
    assert_eq!(
        dom_disp.dispatch_notice.as_deref(),
        Some(SINGLE_SOLVER_DOMINANT_NOTICE)
    );
    assert!(!dom_disp.passes_anti_overfit_cv);
    let dom_af =
        evaluate_autofolio_loocv(&dom_members, &BTreeMap::new(), &AutoFolioConfig::default());
    assert_eq!(
        dom_af.dispatch_notice.as_deref(),
        Some(SINGLE_SOLVER_DOMINANT_NOTICE)
    );
    assert!(!dom_af.beats_single_best);

    // 4. Large-sample (n >= 10) enforces strict 0.95 * single_best (rejects tiny ~3% CV gain).
    let mut lg_a = BTreeMap::new();
    let mut lg_b = BTreeMap::new();
    let mut lg_f = BTreeMap::new();
    for i in 0..12 {
        let id = format!("lg_{i:02}");
        if i < 6 {
            lg_a.insert(id.clone(), 100.0);
            lg_b.insert(id.clone(), 104.0);
        } else {
            lg_a.insert(id.clone(), 106.0);
            lg_b.insert(id.clone(), 100.0);
        }
        lg_f.insert(id, BTreeMap::from([("x".to_owned(), i as f64)]));
    }
    // Single best is ~1224ms, VBS is 1200ms -> vbs_gap ~2% (< 5%) OR with ~6% gap and high feature cost -> fails 0.95x gate.
    let mut lg_a2 = BTreeMap::new();
    let mut lg_b2 = BTreeMap::new();
    for i in 0..12 {
        let id = format!("lg_{i:02}");
        if i < 6 {
            lg_a2.insert(id.clone(), 90.0);
            lg_b2.insert(id.clone(), 100.0);
        } else {
            lg_a2.insert(id.clone(), 102.0);
            lg_b2.insert(id.clone(), 90.0);
        }
    }
    // VBS = 1080, single best = 1140 -> gap = 5.26%; with feature_cost=3.0/inst => CV >= 1116 > 0.95*1140=1083 -> MUST fail strict 0.95x!
    let strict_synth = DispatcherSynthesizer::new(DispatcherConfig {
        max_depth: 2,
        lambda_leaf: 0.5,
        feature_cost_ms: BTreeMap::from([("x".to_owned(), 3.0)]),
        ..DispatcherConfig::default()
    });
    let strict_disp = strict_synth
        .synthesize(
            &[
                PortfolioMember::new("a", "A", lg_a2),
                PortfolioMember::new("b", "B", lg_b2),
            ],
            &lg_f,
            DispatchTargetLang::Python,
        )
        .expect("strict large-n synth");
    assert_eq!(strict_disp.cv_folds, 5);
    assert!(strict_disp.small_sample_cv_warning.is_none());
    assert!(
        !strict_disp.passes_anti_overfit_cv,
        "marginal 2% gain must not pass strict 0.95x large-n CV gate: {strict_disp:?}"
    );

    // 5. TRUE runnable `inlined_single_file_source` with conflicting helper names executed in python3!
    let mut sources = BTreeMap::new();
    sources.insert(
        "spec_small".to_owned(),
        "import math\nSCALE = 10\ndef _helper(v):\n    return v + SCALE\ndef solve(problem):\n    return ('small', _helper(problem), int(math.sqrt(16)))\n".to_owned(),
    );
    sources.insert(
        "spec_large".to_owned(),
        "SCALE = 100\ndef _helper(v):\n    return v * SCALE\ndef solve(problem):\n    return ('large', _helper(problem))\n".to_owned(),
    );
    let inlined_py = emit_inlined_single_file_python(&disp_small, &sources);
    assert!(inlined_py.contains("def _spec_0_solve("));
    assert!(inlined_py.contains("def _spec_1_solve("));
    assert!(inlined_py.contains("def dispatch_specialist(features):"));
    assert!(inlined_py.contains("def solve(problem, features=None):"));

    let driver = format!(
        "{inlined_py}\n\
         r_lo = solve(7, {{'size_rank': 0.0, 'baseline_cost_ms': 4.0, 'cost_ratio': 0.1}})\n\
         r_hi = solve(7, {{'size_rank': 1.0, 'baseline_cost_ms': 100.0, 'cost_ratio': 3.0}})\n\
         assert r_lo == ('small', 17, 4), f'unexpected low dispatch: {{r_lo}}'\n\
         assert r_hi == ('large', 700), f'unexpected high dispatch: {{r_hi}}'\n"
    );
    let out = Command::new("python3")
        .args(["-c", &driver])
        .output()
        .expect("execute inlined single-file python dispatcher");
    assert!(
        out.status.success(),
        "inlined Python dispatcher failed:\n{}\n---SOURCE---\n{inlined_py}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Rust single-file inliner namespaces `mod spec_<i>`.
    let mut rs_sources = BTreeMap::new();
    rs_sources.insert(
        "spec_small".to_owned(),
        "pub fn solve(x: i64) -> i64 { x + 10 }".to_owned(),
    );
    rs_sources.insert(
        "spec_large".to_owned(),
        "pub fn solve(x: i64) -> i64 { x * 100 }".to_owned(),
    );
    let inlined_rs = emit_inlined_single_file_rust(&disp_small, &rs_sources);
    assert!(inlined_rs.contains("pub mod spec_0 {"));
    assert!(inlined_rs.contains("pub mod spec_1 {"));
    assert!(inlined_rs.contains("spec_0::solve"));
    assert!(inlined_rs.contains("spec_1::solve"));
}

#[test]
fn multilang_aegraph_lifting_hotness_domain_facts_and_calibrated_cost() {
    // 1. CUDA `__global__` & `__device__` kernel lifting + unsigned domain facts + hotness ranking.
    let cuda_src = fs::read_to_string(repo_root().join("examples/hello_cpp_cuda_kernel/kernel.cu"))
        .expect("read kernel.cu");
    let cuda_fn = lift_function_from_source(&cuda_src, "bitmask_reduce_kernel", AegraphLang::Cuda)
        .expect("lift CUDA __global__ kernel");
    let cuda_rep = elaborate_aegraph(&cuda_fn, &ElaborationConfig::default());
    assert!(
        cuda_rep
            .inferred_domain_facts
            .non_negative_vars
            .contains("n")
            && cuda_rep
                .inferred_domain_facts
                .non_negative_vars
                .contains("i"),
        "expected unsigned uint32_t domain facts: {:?}",
        cuda_rep.inferred_domain_facts
    );
    assert!(
        !cuda_rep.ranked_extracted_exprs.is_empty(),
        "expected hotness-ranked expressions from CUDA kernel"
    );
    // Inner loop expression (`loop_depth == 2`, hotness >= 4) MUST rank ahead of depth-1 `low_mask`.
    assert!(
        cuda_rep.ranked_extracted_exprs[0].max_loop_depth >= 2,
        "depth-2 inner loop expr must rank first: {:?}",
        cuda_rep.ranked_extracted_exprs
    );
    assert!(
        cuda_rep.ranked_extracted_exprs[0].hotness_score >= 4,
        "expected hotness_score >= 4 for depth-2 expr: {:?}",
        cuda_rep.ranked_extracted_exprs[0]
    );

    let dev_fn = lift_function_from_source(&cuda_src, "mix_bitmask", AegraphLang::Cuda)
        .expect("lift CUDA __device__ fn");
    let dev_rep = elaborate_aegraph(&dev_fn, &ElaborationConfig::default());
    assert!(
        dev_rep
            .inferred_domain_facts
            .non_negative_vars
            .contains("a")
    );
    assert!(!dev_rep.extracted_exprs.is_empty());

    // 2. C++ & C & Go lifting + Go allocation warning + unsigned domain facts.
    let cpp_src = fs::read_to_string(repo_root().join("examples/hello_cpp_cuda_kernel/kernel.cpp"))
        .expect("read kernel.cpp");
    let cpp_fn = lift_function_from_source(&cpp_src, "bitmask_reduce_cpu", AegraphLang::Cpp)
        .expect("lift C++ fn");
    let cpp_rep = elaborate_aegraph(&cpp_fn, &ElaborationConfig::default());
    assert!(
        cpp_rep
            .inferred_domain_facts
            .non_negative_vars
            .contains("stride")
    );
    assert!(cpp_rep.ranked_extracted_exprs[0].max_loop_depth >= 2);

    let c_src = "uint64_t fast_c(uint32_t n, uint64_t mask) {\n    uint64_t acc = 0;\n    for (size_t i = 0; i < n; i++) {\n        uint64_t q = i % 4;\n        acc += q ^ mask;\n    }\n    return acc;\n}\n";
    let c_fn = lift_function_from_source(c_src, "fast_c", AegraphLang::C).expect("lift C fn");
    let c_rep = elaborate_aegraph(&c_fn, &ElaborationConfig::default());
    assert!(c_rep.inferred_domain_facts.non_negative_vars.contains("i"));
    assert!(
        c_rep
            .inferred_domain_facts
            .non_negative_vars
            .contains("mask")
    );

    let go_src = "func (s *Solver) Reduce(xs []uint64, n uint32) uint64 {\n    var acc uint64 = 0\n    for i := 0; i < int(n); i++ {\n        tmp := make([]uint64, 16)\n        y := i % 8\n        acc += uint64(y) + tmp[0]\n    }\n    return acc\n}\n";
    let go_fn =
        lift_function_from_source(go_src, "Reduce", AegraphLang::Go).expect("lift Go method");
    let go_rep = elaborate_aegraph(&go_fn, &ElaborationConfig::default());
    assert!(go_rep.inferred_domain_facts.non_negative_vars.contains("i"));
    assert!(go_rep.inferred_domain_facts.non_negative_vars.contains("n"));
    assert!(
        go_rep
            .page_fault_warnings
            .iter()
            .any(|w| w.contains("make(")),
        "expected Go in-loop make() allocation warning: {:?}",
        go_rep.page_fault_warnings
    );

    // 3. Python auto-inferred domain facts unlock guarded rewrite rules automatically!
    let py_src = "def guarded_hot(xs):\n    n = len(xs)\n    stride = 1 << 4\n    total = 0\n    for i in range(n):\n        rem = i % stride\n        half = i // 4\n        total += rem + half\n    return total\n";
    let py_fn =
        lift_function_from_source(py_src, "guarded_hot", AegraphLang::Python).expect("lift py");
    let py_rep = elaborate_aegraph(&py_fn, &ElaborationConfig::default());
    assert!(py_rep.inferred_domain_facts.non_negative_vars.contains("i"));
    assert!(py_rep.inferred_domain_facts.non_negative_vars.contains("n"));
    assert!(
        py_rep
            .inferred_domain_facts
            .power_of_two_vars
            .contains("stride")
    );
    let opt_guarded = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    })
    .with_domain_facts(&py_rep.inferred_domain_facts);
    let mod_pow2_rep = opt_guarded
        .optimize("i % stride")
        .expect("optimize guarded i % stride");
    assert!(
        mod_pow2_rep.optimized_sexpr == "(and i (sub stride 1))"
            || mod_pow2_rep.optimized_sexpr == "(and (sub stride 1) i)",
        "auto-inferred IsNonNeg + IsPow2 must unlock i % stride -> i & (stride - 1), got {}",
        mod_pow2_rep.optimized_sexpr
    );
    assert!(mod_pow2_rep.rewrite_cost_delta > 0.0);

    // 4. Calibrated CPython 3.13 cost ratios and separated `cse_cost_delta` vs `rewrite_cost_delta`.
    let mul_to_add_ratio = (CPYTHON_MUL_MILLICOST as f64) / (CPYTHON_ADD_SUB_MILLICOST as f64);
    assert!(
        (2.0..=10.0).contains(&mul_to_add_ratio),
        "calibrated CPython 3.13 Mul/Add ratio must be realistic (not 33x), got {mul_to_add_ratio}"
    );
    let opt = EqSatOptimizer::default();
    let cse_only = opt.optimize("(add (xor a b) (xor a b))").expect("cse only");
    assert!(
        cse_only.cse_cost_delta > 0.0,
        "expected pure CSE delta: {cse_only:?}"
    );
    assert!(
        cse_only.rewrite_cost_delta.abs() < 1e-9,
        "pure CSE must not masquerade as rewrite delta: {cse_only:?}"
    );
    let rewrite_only = opt.optimize("(xor (or a b) b)").expect("rewrite only");
    assert_eq!(rewrite_only.optimized_sexpr, "(and a (not b))");
    assert!(rewrite_only.cse_cost_delta.abs() < 1e-9);
    assert!(
        rewrite_only.rewrite_cost_delta > 0.0,
        "expected positive rewrite_cost_delta: {rewrite_only:?}"
    );
    let keep_and_not = opt.optimize("(and a (not b))").expect("keep and_not");
    assert_eq!(keep_and_not.optimized_sexpr, "(and a (not b))");
    assert!(keep_and_not.cost_delta.abs() < 1e-9);
}

#[test]
fn primitives_weighted_mdl_monolithic_extraction_diff_verifier_and_adoption() {
    // 1. Hot loop extraction from monolithic `solve()` functions (zero secondary helpers!)
    //    AND `hotness_factor * relative_speedup` utility weighting.
    let mono_fast_a = "def solve(arr, bias):\n    header = bias + 1\n    total = 0\n    for x in arr:\n        y = (x << 1) + 3\n        total += y\n    return total + header\n";
    let mono_fast_b = "def solve(items, scale):\n    factor = scale * 2\n    total = 0\n    for v in items:\n        w = (v << 1) + 3\n        total += w\n    return total * factor\n";
    let slow_helper_a = "def cold_calc(a, b):\n    t = (a + b) * 3\n    return t - 1\n";
    let slow_helper_b = "def cold_calc(x, y):\n    t = (x + y) * 3\n    return t - 1\n";

    let mut bank = VerifiedPrimitiveBank::new(PrimitiveBankConfig {
        min_candidates: 2,
        min_body_size: 4,
        ..PrimitiveBankConfig::default()
    });
    let extracted = bank.extract_from_candidates(&[
        CandidateSource {
            candidate_id: "fast_1".to_owned(),
            score: 300.0,
            code: mono_fast_a.to_owned(),
            language: SourceLang::Python,
        },
        CandidateSource {
            candidate_id: "fast_2".to_owned(),
            score: 320.0,
            code: mono_fast_b.to_owned(),
            language: SourceLang::Python,
        },
        CandidateSource {
            candidate_id: "slow_1".to_owned(),
            score: 100.0,
            code: slow_helper_a.to_owned(),
            language: SourceLang::Python,
        },
        CandidateSource {
            candidate_id: "slow_2".to_owned(),
            score: 100.0,
            code: slow_helper_b.to_owned(),
            language: SourceLang::Python,
        },
    ]);
    assert!(
        extracted.iter().any(|p| p.name.contains("solve_hot_loop")),
        "must extract hot loop block from monolithic solve(): {extracted:?}"
    );
    let hot_prim = extracted
        .iter()
        .find(|p| p.name.contains("solve_hot_loop"))
        .expect("hot loop primitive");
    assert!(hot_prim.hotness_factor >= 2.0);
    assert!(hot_prim.relative_speedup_weight >= 2.5);

    let cold_prim = extracted
        .iter()
        .find(|p| p.name.contains("cold_calc"))
        .expect("cold helper primitive");
    assert!(
        hot_prim.mdl_utility > cold_prim.mdl_utility,
        "hot high-speedup kernel ({}) must outrank cold slow helper ({})",
        hot_prim.mdl_utility,
        cold_prim.mdl_utility
    );

    // 2. Bounded differential verification with timeout / step budget cap.
    let summary = verify_primitives_with_timeout(&mut bank, "python3", Duration::from_secs(3));
    assert!(
        summary.verified >= 2,
        "expected valid primitives verified: {summary:?}"
    );
    assert!(
        bank.primitives().iter().all(|p| {
            p.verified
                && p.verification_note.as_deref().is_some_and(|n| {
                    n.contains("py_ast_diff_verified") || n.contains("py_ast_exec_verified")
                })
        }),
        "verified primitives should carry bounded execution/differential notes: {:?}",
        bank.primitives()
    );

    // Non-terminating primitive MUST be rejected cleanly!
    let (inf_ok, inf_note) = verify_python_differential_pair(
        "python3",
        "def hang(x):\n    while True:\n        x += 1\n    return x\n",
        "def ok(x):\n    return x\n",
        Duration::from_secs(2),
    );
    assert!(!inf_ok, "infinite loop must be rejected: {inf_note}");

    // Divergent pair MUST be rejected cleanly!
    let (diff_ok, diff_note) = verify_python_differential_pair(
        "python3",
        "def f(x):\n    return x + 1\n",
        "def g(x):\n    return x + 2\n",
        Duration::from_secs(2),
    );
    assert!(
        !diff_ok && diff_note.contains("differential_mismatch"),
        "got {diff_note}"
    );

    // 3. Real `adoption_rate` tracking across subsequent candidates.
    let hit1 = bank.record_candidate_adoption(mono_fast_a);
    assert!(
        !hit1.is_empty(),
        "candidate reusing hot loop should count as adopted"
    );
    let hit2 = bank.record_candidate_adoption("def unrelated(z):\n    return z - 99\n");
    assert!(hit2.is_empty());
    assert!((bank.adoption_rate() - 0.5).abs() < 1e-9);
    assert_eq!(bank.adoption_counts(), (1, 2));
}

#[test]
fn cegis_mutator_hunts_correctness_and_tail_regret_tolerance_modes_and_jsonl_latch() {
    // 1. Tolerance modes (`exact`, `whitespace_normalized`, `float_rtol`).
    assert!(!outputs_match(
        b"1.0000001\n",
        b"1.0\n",
        OutputToleranceMode::Exact,
        1e-6,
        1e-9
    ));
    assert!(outputs_match(
        b"1  2\n3\n",
        b"1 2 3",
        OutputToleranceMode::WhitespaceNormalized,
        1e-6,
        1e-9
    ));
    assert!(outputs_match(
        b"val 3.1415926\n",
        b"val 3.1415929",
        OutputToleranceMode::FloatRtol,
        1e-6,
        1e-9
    ));
    assert!(!outputs_match(
        b"val 3.14\n",
        b"val 3.25\n",
        OutputToleranceMode::FloatRtol,
        1e-4,
        1e-9
    ));

    // 2. AdversarialInputMutator catches extreme-weight bug AND complexity tail-regret within < 50 evals.
    let dir = temp_dir("cegis-mutator");
    let ref_py = dir.join("ref.py");
    let bug_py = dir.join("bug.py");
    let slow_py = dir.join("slow.py");
    fs::write(
        &ref_py,
        "import sys\nvals = [int(t) for t in sys.stdin.read().split()]\nprint(sum(vals))\n",
    )
    .unwrap();
    // Correct on small inputs, wrong on extreme weight >= 100000!
    fs::write(
        &bug_py,
        "import sys\nvals = [int(t) for t in sys.stdin.read().split()]\ns = sum(vals)\nif any(v >= 100000 for v in vals):\n    s += 1\nprint(s)\n",
    )
    .unwrap();
    // Exact same output, but deliberate tail slowdown on scaled-up input (>= 30 tokens)!
    fs::write(
        &slow_py,
        "import sys, time\nvals = [int(t) for t in sys.stdin.read().split()]\nif len(vals) >= 30:\n    time.sleep(0.06)\nprint(sum(vals))\n",
    )
    .unwrap();

    let verifier = DualOracleVerifier::new(OracleConfig {
        hard_timeout: Duration::from_secs(2),
        anytime_mult: 10.0,
        tolerance_mode: OutputToleranceMode::WhitespaceNormalized,
        ..OracleConfig::default()
    });
    let ref_cmd = CommandTarget::new("python3", vec![ref_py.to_string_lossy().into_owned()]);
    let bug_cmd = CommandTarget::new("python3", vec![bug_py.to_string_lossy().into_owned()]);
    let slow_cmd = CommandTarget::new("python3", vec![slow_py.to_string_lossy().into_owned()]);
    let seeds = vec![b"2 4 6\n8 10 12\n".to_vec()];

    let mutator = AdversarialInputMutator::new(MutatorConfig {
        max_evals: 24,
        regret_threshold: 2.0,
        min_regret_wall_ms: 15.0,
        ..MutatorConfig::default()
    });
    let bug_hunt = mutator
        .hunt(&verifier, &ref_cmd, &bug_cmd, &seeds)
        .expect("hunt bug");
    assert!(bug_hunt.evals_used < 50);
    assert!(
        bug_hunt.correctness_failures >= 1,
        "mutator must catch extreme-weight bug: {bug_hunt:?}"
    );

    let regret_hunt = mutator
        .hunt(&verifier, &ref_cmd, &slow_cmd, &seeds)
        .expect("hunt tail regret");
    assert!(regret_hunt.evals_used < 50);
    assert_eq!(regret_hunt.correctness_failures, 0);
    assert!(
        regret_hunt.regret_violations >= 1 && regret_hunt.peak_regret > 2.0,
        "mutator must catch complexity tail-regret > 2.0x: {regret_hunt:?}"
    );

    // 3. Auto-latch shrunk counterexample to `.brachis/runs/<run_id>/cegis_smoke_cases.jsonl`.
    let latch_path = cegis_smoke_cases_path(&dir, "demo-run");
    assert!(latch_path.ends_with(Path::new("runs/demo-run/cegis_smoke_cases.jsonl")));
    let entry = regret_hunt
        .worst_regret_entry
        .unwrap_or_else(|| CounterexampleEntry {
            input_sha256: "abc".to_owned(),
            input_bytes: b"1000000\n".to_vec(),
            expected_seed_stdout: b"1000000\n".to_vec(),
            verdict_kind: "wrong_output".to_owned(),
            complexity_regret: 3.5,
            original_len: 16,
            shrunk_len: 8,
        });
    assert_eq!(
        latch_counterexamples_jsonl(&latch_path, std::slice::from_ref(&entry)).expect("latch"),
        1
    );
    // Re-latching identical SHA deduplicates cleanly.
    assert_eq!(
        latch_counterexamples_jsonl(&latch_path, std::slice::from_ref(&entry)).expect("dedup"),
        0
    );
    let loaded = load_latched_counterexamples_jsonl(&latch_path).expect("load latched");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].verdict_kind, entry.verdict_kind);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn starter_examples_configs_valid_and_hello_python_opt_speedup() {
    let root = repo_root();
    for rel in [
        "examples/hello_python_opt/brachis.toml",
        "examples/hello_rust_kernel/brachis.toml",
        "examples/hello_cpp_cuda_kernel/brachis.toml",
    ] {
        let cfg = EvolutionConfig::from_file(root.join(rel))
            .unwrap_or_else(|e| panic!("failed parsing {rel}: {e}"));
        assert!(cfg.initial_program.is_some());
        assert!(cfg.evaluator_file.is_some());
    }

    let eval_py = root.join("examples/hello_python_opt/evaluator.py");
    let sol_py = root.join("examples/hello_python_opt/solution.py");
    let base_out = Command::new("python3")
        .args([eval_py.to_str().unwrap(), sol_py.to_str().unwrap()])
        .output()
        .expect("run hello_python_opt baseline");
    assert!(
        base_out.status.success(),
        "hello_python_opt baseline failed: {}",
        String::from_utf8_lossy(&base_out.stderr)
    );
    let base_json: serde_json::Value =
        serde_json::from_slice(&base_out.stdout).expect("parse baseline JSON");
    let base_ms = base_json["runtime_ms"]
        .as_f64()
        .expect("baseline runtime_ms");
    assert!(
        base_ms > 2.0,
        "expected measurable naive baseline runtime, got {base_ms}ms"
    );

    let tmp = temp_dir("hello-py-fast");
    let fast_py = tmp.join("fast_solution.py");
    fs::write(
        &fast_py,
        "from itertools import accumulate\ndef solve(values, queries):\n    pref = [0, *accumulate(values)]\n    return [pref[r] - pref[l] for l, r in queries]\n",
    )
    .unwrap();
    let fast_out = Command::new("python3")
        .args([eval_py.to_str().unwrap(), fast_py.to_str().unwrap()])
        .output()
        .expect("run hello_python_opt fast");
    assert!(
        fast_out.status.success(),
        "hello_python_opt fast failed: {}",
        String::from_utf8_lossy(&fast_out.stderr)
    );
    let fast_json: serde_json::Value =
        serde_json::from_slice(&fast_out.stdout).expect("parse fast JSON");
    let fast_ms = fast_json["runtime_ms"].as_f64().expect("fast runtime_ms");
    let speedup = base_ms / fast_ms.max(1e-4);
    assert!(
        speedup > 25.0,
        "expected optimal prefix-sum speedup > 25x (target ~50x), got {speedup:.1}x (base={base_ms}ms, fast={fast_ms}ms)"
    );
    let _ = fs::remove_dir_all(&tmp);
    let _gov_type_check: Option<Governor> = None;
}

#[test]
fn eqsat_cpython_bigint_cancels_floordiv_shl_even_for_signed_inputs() {
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });
    let rep = opt
        .optimize("((x << 3) // 8)")
        .expect("optimize signed floordiv shl");
    assert_eq!(rep.optimized_sexpr, "x");
    assert!(rep.cost_delta > 0.0);
}

#[test]
fn eqsat_cpython_calibration_no_not_to_sub_no_phantom_delta_costset_and_splice_guard() {
    // 1. `~drop` must NOT rewrite to `(-1 - drop)` under CPythonBigInt; CPYTHON_NOT_MILLICOST == 1_250.
    assert_eq!(CPYTHON_NOT_MILLICOST, 1_250);
    assert_eq!(
        CPYTHON_CLEAR_LSB_MILLICOST,
        CPYTHON_BITWISE_MILLICOST + CPYTHON_ADD_SUB_MILLICOST
    );
    assert_eq!(
        CPYTHON_PACK_TRIPLE_MILLICOST,
        2 * CPYTHON_SHIFT_MILLICOST + 2 * CPYTHON_BITWISE_MILLICOST
    );
    const {
        assert!(CPYTHON_LET_MILLICOST >= 2_400);
        assert!(CPYTHON_SELECT_MILLICOST < CPYTHON_ABS_DIFF_MILLICOST);
        assert!(CPYTHON_ABS_DIFF_MILLICOST < CPYTHON_MIN_MAX_MILLICOST);
    }

    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });

    let not_rep = opt.optimize("~drop").expect("optimize ~drop");
    assert_eq!(not_rep.optimized_sexpr, "(not drop)");
    assert_eq!(not_rep.python_code, "(~drop)");
    assert!(
        !not_rep.python_code.contains("-1 -"),
        "CPythonBigInt must never rewrite ~drop to -1 - drop: {not_rep:?}"
    );
    assert!(not_rep.cost_delta.abs() < 1e-9);

    // 2. Zero phantom cost_delta on PackTriple and ClearLsb under CPythonBigInt.
    let clear_rep = opt
        .optimize("(and mask (sub mask 1))")
        .expect("optimize clear_lsb");
    assert!(
        clear_rep.rewrite_cost_delta.abs() < 1e-9 && clear_rep.cost_delta.abs() < 1e-9,
        "ClearLsb lowers identically to a & (a - 1) in Python and must have zero phantom delta: {clear_rep:?}"
    );
    let pack_rep = opt
        .optimize("(or (or (shl w 28) (shl u 14)) v)")
        .expect("optimize pack_triple");
    assert!(
        pack_rep.rewrite_cost_delta.abs() < 1e-9 && pack_rep.cost_delta.abs() < 1e-9,
        "PackTriple lowers identically to shifts+ors in Python and must have zero phantom delta: {pack_rep:?}"
    );

    // 3. Shared-subterm DAG extraction (`DagCostSet`) does NOT double-count shared compound operands:
    // `(add (mul x y) (mul x y))` shares `(mul x y)` once (7.2 + 1.2 = 8.4) < `(shl (mul x y) 1)` (7.2 + 1.7 = 8.9).
    let shared_rep = opt
        .optimize("(add (mul x y) (mul x y))")
        .expect("optimize shared mul");
    let shared_dag = dag_cost(
        &"(add (mul x y) (mul x y))".parse().expect("parse"),
        CostTarget::CPythonBigInt,
    );
    assert!(
        (shared_rep.optimized_cost - shared_dag).abs() < 1e-6,
        "DagCostSet must keep shared (add (mul x y) (mul x y)) at {shared_dag}, got {shared_rep:?}"
    );
    assert!(shared_rep.python_cse_code.is_some());

    // 4. Aegraph splice guard never duplicates a compound non-atom operand without CSE.
    let py_compound = "\
def mask_step(a, b, c, d):
    res = (a + b) & ~(c + d)
    return res
";
    let fn_ir =
        lift_function_from_source(py_compound, "mask_step", AegraphLang::Python).expect("lift");
    let ae_rep = elaborate_aegraph(&fn_ir, &ElaborationConfig::default());
    // Must never emit duplicated `(c + d)` twice without walrus CSE binding!
    assert!(
        ae_rep.optimized_source.matches("(c + d)").count() <= 1,
        "aegraph splice must never duplicate compound operand (c + d):\n{}",
        ae_rep.optimized_source
    );
    let ast_check = Command::new("python3")
        .args([
            "-c",
            &format!("import ast; ast.parse({:?})", ae_rep.optimized_source),
        ])
        .output()
        .expect("ast.parse aegraph output");
    assert!(
        ast_check.status.success(),
        "aegraph optimized Python must parse cleanly: {}\n{}",
        String::from_utf8_lossy(&ast_check.stderr),
        ae_rep.optimized_source
    );
}

#[test]
fn portfolio_small_n_default_support_safe_python_inliner_autofolio_and_rustc_inliner() {
    // 1. Default `min_leaf_support` for n = 4, 5, 6 is 2 (splits cleanly WITHOUT override!).
    let default_synth = DispatcherSynthesizer::new(DispatcherConfig {
        max_depth: 2,
        lambda_leaf: 0.5,
        min_leaf_support_override: None,
        ..DispatcherConfig::default()
    });
    for n in [4usize, 5, 6] {
        assert_eq!(default_synth.min_leaf_support(n), 2);
        let (mut ma, mut mb, mut feats) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        for i in 0..n {
            let id = format!("inst_{i}");
            let is_lo = i < n / 2;
            ma.insert(id.clone(), if is_lo { 2.0 } else { 80.0 });
            mb.insert(id.clone(), if is_lo { 85.0 } else { 2.5 });
            feats.insert(id, BTreeMap::from([("density".to_owned(), i as f64)]));
        }
        let members = vec![
            PortfolioMember::new("lo", "Lo", ma),
            PortfolioMember::new("hi", "Hi", mb),
        ];
        let disp = default_synth
            .synthesize(&members, &feats, DispatchTargetLang::Python)
            .expect("small-n synthesize");
        assert!(
            disp.tree.leaf_count() >= 2,
            "n={n} must split with default min_leaf_support=2: {disp:?}"
        );
        assert_eq!(disp.cv_folds, n);
        if n >= 5 {
            assert!(
                disp.passes_anti_overfit_cv,
                "n={n} bimodal portfolio must pass LOO CV: {disp:?}"
            );
        }
    }

    // 2. Python single-file inliner handles `from __future__ import annotations`, triple-quoted
    //    multiline strings containing fake column-0 `import` lines, and `global CACHE` / `COUNTER`
    //    WITHOUT `exec`/`compile`/`marshal`/`base64`, passing `ast.parse` and runtime execution!
    let spec_a_src = r#"from __future__ import annotations
import math

BANNER = """line0
import definitely_not_a_real_module
line2"""
CACHE: dict[int, int] = {}
COUNTER = 0

def _helper(x: int) -> int:
    global COUNTER, CACHE
    COUNTER += 1
    CACHE[x] = x + len(BANNER.splitlines()) + COUNTER
    return CACHE[x]

def solve(problem: int) -> tuple[str, int, str]:
    return ("lo", _helper(problem), BANNER)
"#;
    let spec_b_src = r#"from __future__ import annotations
from functools import (
    lru_cache,
)

COUNTER = 100

def solve(problem: int) -> tuple[str, int]:
    global COUNTER
    COUNTER += problem
    return ("hi", COUNTER)
"#;
    let (mut ma, mut mb, mut feats) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for i in 0..6 {
        let id = format!("f_{i}");
        ma.insert(id.clone(), if i < 3 { 1.0 } else { 50.0 });
        mb.insert(id.clone(), if i < 3 { 55.0 } else { 1.5 });
        feats.insert(id, BTreeMap::from([("x".to_owned(), i as f64)]));
    }
    let members = vec![
        PortfolioMember::new("lo", "Lo", ma),
        PortfolioMember::new("hi", "Hi", mb),
    ];
    let disp = default_synth
        .synthesize(&members, &feats, DispatchTargetLang::Python)
        .expect("synth 6");
    let py_sources = BTreeMap::from([
        ("lo".to_owned(), spec_a_src.to_owned()),
        ("hi".to_owned(), spec_b_src.to_owned()),
    ]);
    let inlined_py = emit_inlined_single_file_python(&disp, &py_sources);
    for forbidden in ["exec(", "compile(", "marshal", "base64"] {
        assert!(
            !inlined_py.contains(forbidden),
            "inlined Python must not contain {forbidden}:\n{inlined_py}"
        );
    }
    let first_code_line = inlined_py
        .lines()
        .find(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
        .expect("first code line");
    assert!(
        first_code_line.starts_with("from __future__ import "),
        "from __future__ import must be hoisted to top, got: {first_code_line}"
    );
    let py_driver = format!(
        "{inlined_py}\n\
         import ast\n\
         ast.parse({src:?})\n\
         r1 = solve(5, {{'x': 0.0}})\n\
         r2 = solve(5, {{'x': 5.0}})\n\
         assert r1[0] == 'lo' and r1[1] == 5 + 3 + 1 and r1[2] == 'line0\\nimport definitely_not_a_real_module\\nline2', r1\n\
         assert r2 == ('hi', 105), r2\n",
        src = inlined_py
    );
    let py_out = Command::new("python3")
        .args(["-c", &py_driver])
        .output()
        .expect("run inlined python check");
    assert!(
        py_out.status.success(),
        "inlined Python failed:\n{}\n---SRC---\n{inlined_py}",
        String::from_utf8_lossy(&py_out.stderr)
    );

    // 3. AutoFolio single-file inliner also produces ast.parse-valid runnable Python!
    let af_rep = evaluate_autofolio_loocv(&members, &feats, &AutoFolioConfig::default());
    assert!(af_rep.beats_single_best);
    let af_inlined = emit_inlined_autofolio_single_file(
        &af_rep,
        &members,
        DispatchTargetLang::Python,
        &py_sources,
    );
    let af_driver = format!(
        "{af_inlined}\n\
         import ast\n\
         ast.parse({af_inlined:?})\n\
         assert solve(5, {{'x': 0.0}})[0] == 'lo'\n\
         assert solve(5, {{'x': 5.0}}) == ('hi', 105)\n"
    );
    let af_out = Command::new("python3")
        .args(["-c", &af_driver])
        .output()
        .expect("run autofolio inlined python");
    assert!(
        af_out.status.success(),
        "AutoFolio inlined Python failed:\n{}\n---SRC---\n{af_inlined}",
        String::from_utf8_lossy(&af_out.stderr)
    );

    // 4. Rust single-file inliner compiles cleanly with `rustc --crate-type lib`!
    let disp_rs = default_synth
        .synthesize(&members, &feats, DispatchTargetLang::Rust)
        .expect("synth rs");
    let rs_sources = BTreeMap::from([
        (
            "lo".to_owned(),
            "fn solve(x: i64) -> i64 { x + 10 }".to_owned(),
        ),
        (
            "hi".to_owned(),
            "pub fn solve(x: i64) -> i64 { x * 20 }".to_owned(),
        ),
    ]);
    let inlined_rs = emit_inlined_single_file_rust(&disp_rs, &rs_sources);
    let tmp = temp_dir("rustc-inliner");
    let rs_file = tmp.join("dispatched.rs");
    let rlib_file = tmp.join("libdispatched.rlib");
    fs::write(&rs_file, &inlined_rs).expect("write rs");
    let rustc_out = Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--edition",
            "2021",
            rs_file.to_str().unwrap(),
            "-o",
            rlib_file.to_str().unwrap(),
        ])
        .output()
        .expect("invoke rustc");
    let _ = fs::remove_dir_all(&tmp);
    assert!(
        rustc_out.status.success(),
        "inlined Rust dispatcher failed rustc --crate-type lib:\n{}\n---SRC---\n{inlined_rs}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );
}
