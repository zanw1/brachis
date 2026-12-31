//! Framework Fault-Injection Acceptance Suite — Batch P1 (`E14` through `E17`)
//! and the 3-Mode Final Equivalence Proof (`Continuous` vs `Chat Wipe` vs `MCP Restart`).
//!
//! All tests use deterministic in-process mock evaluators without executing competition
//! solutions on macOS (`Plan 01 Sections 6–8`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use brachis_core::governor::EngineHandle;
use brachis_core::model::{
    EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, MeasurementTensor, Proposal,
    RunId, SandboxHandle,
};
use brachis_core::traits::EvalPipeline;
use brachis_mcp::EngineMcpBackend;
use brachis_mcp::backend::McpBackend;
use brachis_mcp::types::*;
use chrono::Utc;
use uuid::Uuid;

struct TempGuard(PathBuf);
impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> (PathBuf, TempGuard) {
    let dir = std::env::temp_dir().join(format!("evolve-plan-p1-{tag}-{}", Uuid::now_v7()));
    fs::create_dir_all(&dir).expect("create temp dir");
    (dir.clone(), TempGuard(dir))
}

type EvalFn =
    dyn Fn(&Proposal, EvalTier) -> brachis_core::Result<EvalReport> + Send + Sync + 'static;

struct CountingEvaluator {
    calls: Arc<AtomicUsize>,
    handler: Box<EvalFn>,
}

impl CountingEvaluator {
    fn new(
        calls: Arc<AtomicUsize>,
        f: impl Fn(&Proposal, EvalTier) -> brachis_core::Result<EvalReport> + Send + Sync + 'static,
    ) -> Self {
        Self {
            calls,
            handler: Box::new(f),
        }
    }
}

#[async_trait]
impl EvalPipeline for CountingEvaluator {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        _sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> brachis_core::Result<EvalReport> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        (self.handler)(proposal, tier)
    }
}

fn extract_int_assign(code: &str, var: &str) -> Option<i64> {
    for line in code.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix(var) {
            let rest = rest.trim_start();
            if let Some(rhs) = rest.strip_prefix('=') {
                let num_part = rhs.split('#').next().unwrap_or("").trim();
                if let Ok(val) = num_part.parse::<i64>() {
                    return Some(val);
                }
            }
        }
    }
    None
}

fn render_tunable_solver(beam: i64, budget: i64, depth: i64) -> String {
    format!(
        r#"# EVOLVE-PARAM(name="beam_w", type=int, low=16, high=32)
BEAM_W = {beam}
# EVOLVE-PARAM(name="node_budget", type=int, low=20000, high=30000)
NODE_BUDGET = {budget}
# EVOLVE-PARAM(name="depth_cap", type=int, low=10, high=16)
DEPTH_CAP = {depth}

def solve(board):
    return (BEAM_W, NODE_BUDGET, DEPTH_CAP)
"#
    )
}

#[tokio::test]
async fn e14_tuner_algorithm_strict_parsing_gp_ego_aliases_and_zero_silent_fallback() {
    let (ws, _wg) = temp_dir("e14-ws");
    let (st, _sg) = temp_dir("e14-st");
    fs::write(ws.join("solver.py"), render_tunable_solver(20, 25000, 12)).unwrap();

    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("e14-algo".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("solver.py".to_owned()),
            feature_dimensions: vec!["complexity".to_owned()],
            seed_metrics: Some(BTreeMap::from([
                ("combined_score".to_owned(), 25.0),
                ("complexity".to_owned(), 2.0),
            ])),
            evaluate_seed: Some(false),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            ..Default::default()
        })
        .await
        .unwrap();

    // 1. Misspelled / unrecognized algorithm names MUST fail explicitly and NEVER fall back to TPE!
    for bad_name in ["gp-egoo", "bayesian_magic", "tpe_turbo"] {
        let err = backend
            .tpe_suggest(TpeSuggestParams {
                run_id: init.run_id.clone(),
                source_path: Some("solver.py".to_owned()),
                algorithm: Some(bad_name.to_owned()),
                ..Default::default()
            })
            .await
            .expect_err("unknown tuner algorithm must fail instead of silently using TPE");
        assert!(
            err.to_string().contains("unrecognized tuner algorithm"),
            "unexpected error for {bad_name}: {err}"
        );
    }

    // 2. `gp-ego` and `gp_ego` MUST behave identically: both succeed with `resolved_algorithm = "gp_ego"`
    // when `--features gp-ego` is enabled, or both return an explicit missing-feature error otherwise!
    let res_hyphen = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            source_path: Some("solver.py".to_owned()),
            algorithm: Some("gp-ego".to_owned()),
            ..Default::default()
        })
        .await;
    let res_underscore = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            source_path: Some("solver.py".to_owned()),
            algorithm: Some("gp_ego".to_owned()),
            ..Default::default()
        })
        .await;

    #[cfg(feature = "gp-ego")]
    {
        let out_h = res_hyphen.expect("gp-ego must succeed with feature gp-ego");
        let out_u = res_underscore.expect("gp_ego must succeed with feature gp-ego");
        assert_eq!(out_h.requested_algorithm.as_deref(), Some("gp-ego"));
        assert_eq!(out_u.requested_algorithm.as_deref(), Some("gp_ego"));
        assert_eq!(out_h.resolved_algorithm.as_deref(), Some("gp_ego"));
        assert_eq!(out_u.resolved_algorithm.as_deref(), Some("gp_ego"));
        assert_eq!(out_h.sampling_phase.as_deref(), Some("sobol_warmup"));
        assert_eq!(out_h.space_hash, out_u.space_hash);
        assert_eq!(out_h.skeleton_hash, out_u.skeleton_hash);
    }
    #[cfg(not(feature = "gp-ego"))]
    {
        let err_h = res_hyphen.expect_err("gp-ego without feature must error, never become TPE");
        let err_u =
            res_underscore.expect_err("gp_ego without feature must error, never become TPE");
        assert!(err_h.to_string().contains("--features gp-ego"));
        assert!(err_u.to_string().contains("--features gp-ego"));
    }
}

#[tokio::test]
async fn e15_tuner_phases_oob_isolation_hand_edited_rebind_closed_trial_guard_and_restart_warmstart()
 {
    let (ws, _wg) = temp_dir("e15-ws");
    let (st, _sg) = temp_dir("e15-st");
    fs::write(ws.join("solver.py"), render_tunable_solver(20, 24000, 12)).unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let mk_backend = || {
        let c = Arc::clone(&calls);
        EngineMcpBackend::new(&st).with_evaluator(Arc::new(CountingEvaluator::new(c, |p, tier| {
            let beam = extract_int_assign(&p.proposed_code, "BEAM_W").unwrap_or(20) as f64;
            let budget =
                extract_int_assign(&p.proposed_code, "NODE_BUDGET").unwrap_or(24000) as f64;
            let depth = extract_int_assign(&p.proposed_code, "DEPTH_CAP").unwrap_or(12) as f64;
            let score = 25.0 + (beam - 16.0) * 0.1 + (budget - 20000.0) / 5000.0 + depth * 0.05;
            Ok(EvalReport {
                candidate_id: p.id,
                status: EvalStatus::Passed,
                tier,
                primary_score: Some(score),
                measurements: MeasurementTensor {
                    scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
                    ..Default::default()
                },
                evidence: EvalEvidence::default(),
                integrity: IntegrityChecks::default(),
                duration_ms: 3,
                evaluated_at: Utc::now(),
                error_message: None,
            })
        })))
    };

    let backend = mk_backend();
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("e15-tuner-lifecycle".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("solver.py".to_owned()),
            feature_dimensions: vec!["complexity".to_owned()],
            seed_metrics: Some(BTreeMap::from([
                ("combined_score".to_owned(), 25.0),
                ("complexity".to_owned(), 2.0),
            ])),
            evaluate_seed: Some(false),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            disable_novelty_gate: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();

    // 1. Initialization phase (`sobol_warmup`, `valid_observations == 1` from seeded EVOLVE-PARAM baseline):
    let sug0 = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            source_path: Some("solver.py".to_owned()),
            ..Default::default()
        })
        .await
        .expect("suggest 0");
    assert_eq!(sug0.sampling_phase.as_deref(), Some("sobol_warmup"));
    assert_eq!(sug0.valid_observations, Some(1));
    let b0 = sug0.params["beam_w"].as_i64().unwrap();
    let n0 = sug0.params["node_budget"].as_i64().unwrap();
    let d0 = sug0.params["depth_cap"].as_i64().unwrap();
    fs::write(ws.join("solver.py"), render_tunable_solver(b0, n0, d0)).unwrap();
    let ev0 = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            hypothesis: "apply exact trial 0".to_owned(),
            tier: Some(TierArg::Full),
            tpe_trial_id: Some(sug0.trial_id),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(ev0.valid_measurement);

    // Completed trial MUST NOT be re-tested (`E15`)!
    let calls_before_retest = calls.load(Ordering::SeqCst);
    let closed_err = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            hypothesis: "illegal repeat of completed trial".to_owned(),
            tpe_trial_id: Some(sug0.trial_id),
            ..Default::default()
        })
        .await
        .expect_err("completed trial must not be re-evaluated");
    assert!(closed_err.to_string().contains("tpe_trial_already_closed"));
    assert_eq!(calls.load(Ordering::SeqCst), calls_before_retest);

    // 2. Out-of-bounds parameter (`BEAM_W = 999` outside `[16, 32]`) MUST be rejected and NOT trained!
    let sug_oob = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            source_path: Some("solver.py".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(sug_oob.valid_observations, Some(2));
    fs::write(ws.join("solver.py"), render_tunable_solver(999, 25000, 12)).unwrap();
    let oob_err = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            hypothesis: "out of bounds beam_w".to_owned(),
            tpe_trial_id: Some(sug_oob.trial_id),
            ..Default::default()
        })
        .await
        .expect_err("OOB trial must fail pre-gate");
    assert!(oob_err.to_string().contains("out_of_bounds_tpe_param"));

    // 3. Hand-edited valid parameters (e.g. suggested `(23, 25638, 13)` edited to `(20, 28000, 12)`):
    // Original trial must close with `score = None` (not trained on wrong vector!), while candidate
    // is re-registered under a fresh `resolved_tpe_trial_id` (`tpe_param_rebound == true`)!
    fs::write(ws.join("solver.py"), render_tunable_solver(23, 25638, 13)).unwrap();
    let sug_edit = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            source_path: Some("solver.py".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        sug_edit.valid_observations,
        Some(2),
        "OOB trial must NOT increment valid_observations"
    );
    // Pick in-bounds values guaranteed to differ from `sug_edit.params`!
    let edited_beam = if sug_edit.params["beam_w"].as_i64() == Some(20) {
        21
    } else {
        20
    };
    fs::write(
        ws.join("solver.py"),
        render_tunable_solver(edited_beam, 28000, 12),
    )
    .unwrap();
    let rebound_out = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            hypothesis: "hand-edited parameters to (20/21, 28000, 12)".to_owned(),
            tier: Some(TierArg::Full),
            tpe_trial_id: Some(sug_edit.trial_id),
            ..Default::default()
        })
        .await
        .expect("rebound hand-edited trial");
    assert!(rebound_out.tpe_param_rebound);
    assert_ne!(rebound_out.resolved_tpe_trial_id, Some(sug_edit.trial_id));

    let handle_chk = EngineHandle::open_run(&st, RunId(init.run_id.clone()))
        .await
        .unwrap();
    let persisted_trials = handle_chk.list_tpe_trials().await.unwrap();
    let orig_trial = persisted_trials
        .iter()
        .find(|t| t.trial_id == sug_edit.trial_id)
        .unwrap();
    assert_eq!(orig_trial.state, EvalStatus::Rejected);
    assert!(
        orig_trial.score.is_none(),
        "superseded mismatched trial must have score=None so surrogate never trains on wrong vector"
    );
    drop(handle_chk);

    // 4. Accumulate enough valid trials (>= 10), restart MCP backend, and verify `model_guided` warm-start!
    for step in 0..9 {
        let s = backend
            .tpe_suggest(TpeSuggestParams {
                run_id: init.run_id.clone(),
                source_path: Some("solver.py".to_owned()),
                ..Default::default()
            })
            .await
            .unwrap();
        let bw = s.params["beam_w"].as_i64().unwrap();
        let nb = s.params["node_budget"].as_i64().unwrap();
        let dc = s.params["depth_cap"].as_i64().unwrap();
        fs::write(
            ws.join("solver.py"),
            format!("{}\n# step={step}\n", render_tunable_solver(bw, nb, dc)),
        )
        .unwrap();
        let _ev = backend
            .evaluate_files(EvaluateParams {
                run_id: init.run_id.clone(),
                candidate_paths: vec!["solver.py".to_owned()],
                hypothesis: format!("valid warmup step {step}"),
                tier: Some(TierArg::Full),
                tpe_trial_id: Some(s.trial_id),
                ..Default::default()
            })
            .await
            .unwrap();
    }
    drop(backend);

    // Restart MCP backend and verify persisted warm-start transitions into `model_guided`!
    let restarted = mk_backend();
    let model_sug = restarted
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            source_path: Some("solver.py".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        model_sug.valid_observations.unwrap_or(0) >= 10,
        "expected >= 10 valid observations after restart, got {:?}",
        model_sug.valid_observations
    );
    assert_eq!(model_sug.sampling_phase.as_deref(), Some("model_guided"));
}

#[tokio::test]
async fn e16_real_submission_path_reaches_parametric_continuous_then_switches_on_stronger_signal() {
    let (ws, _wg) = temp_dir("e16-ws");
    let (st, _sg) = temp_dir("e16-st");
    fs::write(ws.join("solver.py"), render_tunable_solver(18, 22000, 11)).unwrap();

    fs::write(
        ws.join("brachis.toml"),
        r#"preset = "hybrid"
[adaptive_arch]
enabled = true
"#,
    )
    .unwrap();

    let eval = Arc::new(CountingEvaluator::new(
        Arc::new(AtomicUsize::new(0)),
        |p, tier| {
            let high_compile_tax = p.proposed_code.contains("INJECT_HIGH_COMPILE_TAX");
            let phase_breakdown_ms = if high_compile_tax {
                BTreeMap::from([
                    ("import_ms".to_owned(), 45.0),
                    ("solve_ms".to_owned(), 55.0),
                ])
            } else {
                BTreeMap::from([("import_ms".to_owned(), 2.0), ("solve_ms".to_owned(), 98.0)])
            };
            let compile_tax_ms = Some(if high_compile_tax { 45.0 } else { 2.0 });
            let beam = extract_int_assign(&p.proposed_code, "BEAM_W").unwrap_or(18) as f64;
            let score = 20.0 + beam * 0.2;
            Ok(EvalReport {
                candidate_id: p.id,
                status: EvalStatus::Passed,
                tier,
                primary_score: Some(score),
                measurements: MeasurementTensor {
                    scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
                    phase_breakdown_ms,
                    compile_tax_ms,
                    per_instance_cost_ms: BTreeMap::from([
                        ("c1".to_owned(), 25.0),
                        ("c2".to_owned(), 26.0),
                    ]),
                    ..Default::default()
                },
                evidence: EvalEvidence::default(),
                integrity: IntegrityChecks::default(),
                duration_ms: 4,
                evaluated_at: Utc::now(),
                error_message: None,
            })
        },
    ));

    let backend = EngineMcpBackend::new(&st).with_evaluator(eval);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("e16-regime".to_owned()),
            initial_program_path: Some("solver.py".to_owned()),
            feature_dimensions: vec!["complexity".to_owned()],
            seed_metrics: Some(BTreeMap::from([
                ("combined_score".to_owned(), 20.0),
                ("complexity".to_owned(), 2.0),
            ])),
            evaluate_seed: Some(false),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            disable_novelty_gate: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();

    // Submit 2 real TPE parameter evaluations via `brachis_tpe_suggest` + `brachis_evaluate`!
    let mut last_regime = String::new();
    for idx in 0..2 {
        let sug = backend
            .tpe_suggest(TpeSuggestParams {
                run_id: init.run_id.clone(),
                source_path: Some("solver.py".to_owned()),
                ..Default::default()
            })
            .await
            .unwrap();
        let bw = (20 + idx * 4) as i64;
        let nb = sug.params["node_budget"].as_i64().unwrap();
        let dc = sug.params["depth_cap"].as_i64().unwrap();
        fs::write(ws.join("solver.py"), render_tunable_solver(bw, nb, dc)).unwrap();
        let out = backend
            .evaluate_files(EvaluateParams {
                run_id: init.run_id.clone(),
                candidate_paths: vec!["solver.py".to_owned()],
                hypothesis: format!("real parametric trial #{idx}"),
                tier: Some(TierArg::Full),
                tpe_trial_id: Some(sug.trial_id),
                ..Default::default()
            })
            .await
            .unwrap();
        last_regime = out.active_regime.unwrap_or_default();
    }
    assert_eq!(
        last_regime, "parametric_continuous",
        "two real parameter trials via commit_evaluated must reach parametric_continuous (never stuck at 0/1)"
    );

    // Inject stronger higher-priority signal (`compile_tax_pct = 45% >= 25%`):
    // First commit inside hysteresis window records `"held parametric_continuous ... pending=cold_start_micro_constant"`,
    // then once the 3-step hysteresis window clears, transitions to `"cold_start_micro_constant"` (`E16` both hold & switch recorded!).
    fs::write(
        ws.join("solver.py"),
        format!(
            "# INJECT_HIGH_COMPILE_TAX_STEP_A\n{}",
            render_tunable_solver(28, 25500, 13)
        ),
    )
    .unwrap();
    let held_out = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            hypothesis: "heavy table import inside hysteresis window".to_owned(),
            tier: Some(TierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        held_out.active_regime.as_deref(),
        Some("parametric_continuous")
    );
    let st_held = backend
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();
    assert!(
        st_held
            .regime_reason
            .as_deref()
            .unwrap_or("")
            .contains("held parametric_continuous"),
        "expected hysteresis hold record, got {:?}",
        st_held.regime_reason
    );

    for step in 0..2 {
        fs::write(
            ws.join("solver.py"),
            format!(
                "# INJECT_HIGH_COMPILE_TAX_CLEAR_{step}\n{}",
                render_tunable_solver(29 + step, 26000 + step * 100, 14)
            ),
        )
        .unwrap();
        let _ = backend
            .evaluate_files(EvaluateParams {
                run_id: init.run_id.clone(),
                candidate_paths: vec!["solver.py".to_owned()],
                hypothesis: format!("compile tax step {step}"),
                tier: Some(TierArg::Full),
                ..Default::default()
            })
            .await
            .unwrap();
    }

    let st_out = backend
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();
    assert_eq!(
        st_out.active_regime.as_deref(),
        Some("cold_start_micro_constant")
    );
    assert!(
        st_out
            .regime_reason
            .as_deref()
            .unwrap_or("")
            .contains("compile_tax")
            || st_out
                .regime_reason
                .as_deref()
                .unwrap_or("")
                .contains("cold_start_micro_constant"),
        "transition reason must be recorded: {:?}",
        st_out.regime_reason
    );
}

#[tokio::test]
async fn e17_three_way_outcome_separation_pregate_vs_regression_vs_distribution_specialist() {
    let (ws, _wg) = temp_dir("e17-ws");
    let (st, _sg) = temp_dir("e17-st");
    fs::write(
        ws.join("solver.py"),
        "# SEED_CHAMP\ndef solve(board):\n    return ['SEED']\n",
    )
    .unwrap();

    let eval = Arc::new(CountingEvaluator::new(
        Arc::new(AtomicUsize::new(0)),
        |p, tier| {
            let code = p.proposed_code.as_str();
            let (score, costs) = if code.contains("IMPL_REGRESSION") {
                // Uniformly worse on every instance
                (
                    24.0,
                    BTreeMap::from([
                        ("easy_a".to_owned(), 25.0),
                        ("easy_b".to_owned(), 25.0),
                        ("hard_c".to_owned(), 60.0),
                        ("hard_d".to_owned(), 60.0),
                    ]),
                )
            } else if code.contains("DIST_SPECIALIST") {
                // Globally slightly lower scalar score than champion (29.7 vs 30.0),
                // BUT dramatically faster on `hard_c` & `hard_d` (12 ms vs 45 ms)!
                (
                    29.7,
                    BTreeMap::from([
                        ("easy_a".to_owned(), 24.0),
                        ("easy_b".to_owned(), 24.0),
                        ("hard_c".to_owned(), 12.0),
                        ("hard_d".to_owned(), 12.0),
                    ]),
                )
            } else {
                // Champion baseline
                (
                    30.0,
                    BTreeMap::from([
                        ("easy_a".to_owned(), 10.0),
                        ("easy_b".to_owned(), 10.0),
                        ("hard_c".to_owned(), 45.0),
                        ("hard_d".to_owned(), 45.0),
                    ]),
                )
            };
            Ok(EvalReport {
                candidate_id: p.id,
                status: EvalStatus::Passed,
                tier,
                primary_score: Some(score),
                measurements: MeasurementTensor {
                    scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
                    per_instance_cost_ms: costs,
                    instance_features: BTreeMap::from([
                        ("easy_a".to_owned(), vec![12.0]),
                        ("easy_b".to_owned(), vec![14.0]),
                        ("hard_c".to_owned(), vec![38.0]),
                        ("hard_d".to_owned(), vec![42.0]),
                    ]),
                    instance_feature_names: vec!["md".to_owned()],
                    ..Default::default()
                },
                evidence: EvalEvidence::default(),
                integrity: IntegrityChecks::default(),
                duration_ms: 4,
                evaluated_at: Utc::now(),
                error_message: None,
            })
        },
    ));

    let backend = EngineMcpBackend::new(&st).with_evaluator(eval);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("e17-outcomes".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("solver.py".to_owned()),
            feature_dimensions: vec!["complexity".to_owned()],
            seed_metrics: Some(BTreeMap::from([
                ("combined_score".to_owned(), 25.0),
                ("complexity".to_owned(), 2.0),
            ])),
            evaluate_seed: Some(true),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            max_code_length: Some(512),
            stepping_stone_min_score_ratio: Some(0.95),
            disable_novelty_gate: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();

    let paradigm_name = "bidirectional_korf".to_owned();

    // Scenario 1: PreGate failure (oversized file > 512 bytes) -> must NOT close paradigm direction or enter Dream-RSI!
    fs::write(
        ws.join("solver.py"),
        format!("# {}\ndef solve(board):\n    return []\n", "P".repeat(700)),
    )
    .unwrap();
    let pregate_fail = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            hypothesis: "oversized bidirectional draft".to_owned(),
            paradigm: Some(paradigm_name.clone()),
            search_mode: Some(SearchModeArg::ArchitecturalPivot),
            tier: Some(TierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(!pregate_fail.accepted && !pregate_fail.valid_measurement);
    let task_after_pregate = backend
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            island_id: Some(0),
            include_tpe: false,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        !task_after_pregate
            .dead_ends
            .iter()
            .any(|d| d.paradigm == paradigm_name),
        "PreGate rejection must NEVER refute or close the paradigm direction!"
    );

    // Scenario 2: Implementation regression (valid measurement, uniformly slower across all instances).
    fs::write(
        ws.join("solver.py"),
        "# IMPL_REGRESSION\ndef solve(board):\n    return ['SLOW_IMPL']\n",
    )
    .unwrap();
    let reg_out = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            ticket_id: Some(task_after_pregate.ticket_id),
            hypothesis: "unoptimized python dict queue".to_owned(),
            paradigm: Some("dict_queue_attempt".to_owned()),
            tier: Some(TierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(reg_out.valid_measurement);
    assert!(!reg_out.champion_promoted);

    // Scenario 3: Distribution specialist (29.7 vs 30.0 global, wins `hard_c` & `hard_d` 12ms vs 45ms!).
    fs::write(
        ws.join("solver.py"),
        "# DIST_SPECIALIST\ndef solve(board):\n    if len(board) > 0:\n        return ['HARD_FAST']\n    return []\n",
    )
    .unwrap();
    let spec_out = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            hypothesis: "bidirectional specialist on high-Manhattan hard boards".to_owned(),
            paradigm: Some(paradigm_name),
            tier: Some(TierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(spec_out.valid_measurement);
    assert!(
        spec_out.stepping_stone || spec_out.accepted,
        "distribution specialist must be retained as stepping stone / specialist: {spec_out:?}"
    );

    let rec = backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        rec.judgment
            .distribution_specialists
            .contains(&spec_out.candidate_id),
        "specialist must remain selectable in recovery judgment: {:?}",
        rec.judgment.distribution_specialists
    );

    // Dream-RSI trace world must exclude the PreGate-rejected record (`score == 0 / None`)!
    let handle = EngineHandle::open_run(&st, RunId(init.run_id.clone()))
        .await
        .unwrap();
    let (trace, _) = handle.archive_dream_trace(false).await.unwrap();
    assert!(
        trace.nodes.iter().all(|n| n.score >= 24.0),
        "Dream-RSI policy trace must exclude PreGate-rejected records, got {:?}",
        trace.nodes
    );
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NormalizedPlaybookOutcome {
    valid_candidate_hashes_and_scores: BTreeSet<(String, i64, String)>,
    valid_measurement_scores_milli: Vec<i64>,
    known_cost_micro_usd: i64,
    unknown_cost_events: u64,
    zero_cost_events: u64,
    total_tokens: u64,
    best_score_milli: Option<i64>,
    next_action: String,
}

#[derive(Clone, Copy)]
enum PlaybookMode {
    Continuous,
    ChatContextWiped,
    McpServerRestarted,
}

async fn run_equivalence_playbook(mode: PlaybookMode) -> NormalizedPlaybookOutcome {
    let (ws, _wg) = temp_dir("eq-ws");
    let (st, _sg) = temp_dir("eq-st");
    fs::write(ws.join("solver.py"), render_tunable_solver(18, 22000, 11)).unwrap();

    let mk_backend = || {
        EngineMcpBackend::new(&st).with_evaluator(Arc::new(CountingEvaluator::new(
            Arc::new(AtomicUsize::new(0)),
            |p, tier| {
                let score = if p.proposed_code.contains("FALSE_SPIKE") {
                    95.0
                } else {
                    let bw = extract_int_assign(&p.proposed_code, "BEAM_W").unwrap_or(18) as f64;
                    let dc = extract_int_assign(&p.proposed_code, "DEPTH_CAP").unwrap_or(11) as f64;
                    25.0 + bw * 0.25 + dc * 0.1
                };
                Ok(EvalReport {
                    candidate_id: p.id,
                    status: EvalStatus::Passed,
                    tier,
                    primary_score: Some(score),
                    measurements: MeasurementTensor {
                        scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
                        ..Default::default()
                    },
                    evidence: EvalEvidence::default(),
                    integrity: IntegrityChecks::default(),
                    duration_ms: 2,
                    evaluated_at: Utc::now(),
                    error_message: None,
                })
            },
        )))
    };

    let mut live = mk_backend();
    let refresh = |b: &mut EngineMcpBackend| {
        if matches!(mode, PlaybookMode::McpServerRestarted) {
            *b = mk_backend();
        }
    };

    let init = live
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("equiv-playbook".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("solver.py".to_owned()),
            feature_dimensions: vec!["complexity".to_owned()],
            seed_metrics: Some(BTreeMap::from([
                ("combined_score".to_owned(), 28.0),
                ("complexity".to_owned(), 2.0),
            ])),
            evaluate_seed: Some(false),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            branch_width: Some(2),
            disable_novelty_gate: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();
    let run_id = init.run_id;

    // Step 1: Checkout b0 + inject E01 bad branch prefix fault (must fail identically in all 3 modes).
    refresh(&mut live);
    let br0 = live
        .checkout_branch(CheckoutBranchParams {
            run_id: run_id.clone(),
            branch_index: 0,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: None,
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: None,
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .unwrap();
    let b0_wt = PathBuf::from(&br0.worktree_path);
    assert!(
        live.evaluate_files(EvaluateParams {
            run_id: run_id.clone(),
            candidate_paths: vec!["branches/b0/solver.py".to_owned()],
            branch_index: Some(0),
            hypothesis: "fault injection E01".to_owned(),
            ..Default::default()
        })
        .await
        .is_err()
    );

    // Step 2: Request TPE trial 0, simulate chat wipe / MCP restart, recover pending trial from `recovery_state`, and apply!
    refresh(&mut live);
    let _sug = live
        .tpe_suggest(TpeSuggestParams {
            run_id: run_id.clone(),
            branch_index: Some(0),
            ..Default::default()
        })
        .await
        .unwrap();

    refresh(&mut live);
    let rec_t0 = live
        .recovery_state(RecoveryStateParams {
            run_id: run_id.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    if matches!(mode, PlaybookMode::ChatContextWiped) {
        let _brief = live
            .handoff_brief(StatusParams {
                run_id: run_id.clone(),
            })
            .await
            .unwrap();
    }
    assert_eq!(rec_t0.next_step.next_action, "apply_trial");
    let pending_t = &rec_t0.in_flight.pending_valid_trials[0];
    let bw = pending_t.params["beam_w"].as_i64().unwrap();
    let nb = pending_t.params["node_budget"].as_i64().unwrap();
    let dc = pending_t.params["depth_cap"].as_i64().unwrap();
    fs::write(b0_wt.join("solver.py"), render_tunable_solver(bw, nb, dc)).unwrap();
    let valid_one = live
        .evaluate_files(EvaluateParams {
            run_id: run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            branch_index: Some(0),
            tpe_trial_id: Some(pending_t.trial_id),
            tier: Some(TierArg::Full),
            request_id: Some("playbook-eval-1".to_owned()),
            hypothesis: "apply recovered pending TPE trial".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(valid_one.champion_promoted);

    // Step 3: Record usage (unknown + actual + duplicate retry).
    refresh(&mut live);
    let _u1 = live
        .record_usage(RecordUsageParams {
            run_id: run_id.clone(),
            usage_id: "pb-u-unknown".to_owned(),
            source: "codex".to_owned(),
            input_tokens: Some(800),
            output_tokens: Some(200),
            ..Default::default()
        })
        .await
        .unwrap();
    for _ in 0..2 {
        let _u2 = live
            .record_usage(RecordUsageParams {
                run_id: run_id.clone(),
                usage_id: "pb-u-paid".to_owned(),
                source: "claude".to_owned(),
                input_tokens: Some(1000),
                output_tokens: Some(500),
                actual_cost_usd: Some(0.15),
                cost_basis: Some(CostBasisArg::Actual),
                ..Default::default()
            })
            .await
            .unwrap();
    }

    // Step 4: Inject false high-score champion, then invalidate it across restart/chat-wipe!
    refresh(&mut live);
    fs::write(
        b0_wt.join("solver.py"),
        format!("# FALSE_SPIKE\n{}", render_tunable_solver(24, 25000, 12)),
    )
    .unwrap();
    let false_champ = live
        .evaluate_files(EvaluateParams {
            run_id: run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            branch_index: Some(0),
            tier: Some(TierArg::Full),
            hypothesis: "contaminated spike".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(false_champ.champion_promoted);

    refresh(&mut live);
    let _inv = live
        .review_measurement(ReviewMeasurementParams {
            run_id: run_id.clone(),
            operation: ReviewOperationArg::ReviewMeasurement,
            request_id: Some("pb-inv-false".to_owned()),
            candidate_id: Some(false_champ.candidate_id.clone()),
            action: Some(ReviewActionArg::ConfirmInvalidated),
            reason: Some("playbook invalidation".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();

    // Step 5: Submit one more clean improvement (32, 27000, 15).
    refresh(&mut live);
    fs::write(
        b0_wt.join("solver.py"),
        render_tunable_solver(32, 27000, 15),
    )
    .unwrap();
    let valid_two = live
        .evaluate_files(EvaluateParams {
            run_id: run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            branch_index: Some(0),
            tier: Some(TierArg::Full),
            request_id: Some("playbook-eval-2".to_owned()),
            hypothesis: "verified final improvement".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(valid_two.champion_promoted);

    // Step 6: Collect normalized state excluding timestamps and random UUIDs (`Section 8`).
    refresh(&mut live);
    let final_rec = live
        .recovery_state(RecoveryStateParams {
            run_id: run_id.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    let handle = EngineHandle::open_run(&st, RunId(run_id)).await.unwrap();
    let all_progs = handle
        .search_archive(brachis_core::storage::CandidateQuery {
            limit: 50,
            ..Default::default()
        })
        .await
        .unwrap();

    let mut valid_set = BTreeSet::new();
    let mut valid_scores = Vec::new();
    for p in all_progs {
        if p.id.to_string() == false_champ.candidate_id {
            assert_eq!(
                p.acceptance,
                brachis_core::AcceptanceState::Rejected,
                "invalidated false champion must remain rejected in archive"
            );
            continue;
        }
        if let Some(ref r) = p.eval_report
            && r.status == EvalStatus::Passed
            && let Some(sc) = r.primary_score
        {
            let sc_milli = (sc * 1000.0).round() as i64;
            valid_set.insert((p.code_hash.clone(), sc_milli, format!("{:?}", p.acceptance)));
            valid_scores.push(sc_milli);
        }
    }
    valid_scores.sort_unstable();

    NormalizedPlaybookOutcome {
        valid_candidate_hashes_and_scores: valid_set,
        valid_measurement_scores_milli: valid_scores,
        known_cost_micro_usd: (final_rec.resources.usage.known_total_cost_usd * 1_000_000.0).round()
            as i64,
        unknown_cost_events: final_rec.resources.usage.unknown_cost_events,
        zero_cost_events: final_rec.resources.usage.zero_cost_events,
        total_tokens: final_rec.resources.usage.total_tokens,
        best_score_milli: final_rec
            .judgment
            .verified_champion_score
            .map(|s| (s * 1000.0).round() as i64),
        next_action: final_rec.next_step.next_action,
    }
}

#[tokio::test]
async fn final_acceptance_three_mode_fault_playbook_equivalence() {
    let continuous = run_equivalence_playbook(PlaybookMode::Continuous).await;
    let chat_wiped = run_equivalence_playbook(PlaybookMode::ChatContextWiped).await;
    let mcp_restarted = run_equivalence_playbook(PlaybookMode::McpServerRestarted).await;

    assert_eq!(
        continuous, chat_wiped,
        "continuous run vs wiped agent chat context diverged!"
    );
    assert_eq!(
        continuous, mcp_restarted,
        "continuous run vs restarted MCP server diverged!"
    );
    assert_eq!(continuous.next_action, "request_ticket");
    assert_eq!(continuous.known_cost_micro_usd, 150_000);
    assert!(continuous.unknown_cost_events >= 1);
    assert_eq!(continuous.total_tokens, 2500);
}
