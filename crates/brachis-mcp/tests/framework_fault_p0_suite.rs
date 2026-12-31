//! Framework Fault-Injection Acceptance Suite — Batch P0 (`E01` through `E13` + `22:44` 5-cutpoint matrix).
//!
//! Exercises deterministic mock evaluators and historical 15-Puzzle ledger fixtures without
//! running competition benchmarks on macOS (`Plan 01 Sections 2–8`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use brachis_core::eval::manifest::{ArtifactManifest, ManifestEntry, engine_build_id, sha256_hex};
use brachis_core::governor::EngineHandle;
use brachis_core::model::{
    EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, MeasurementTensor, Proposal,
    RunId, SandboxHandle, TpeTrial,
};
use brachis_core::traits::EvalPipeline;
use brachis_mcp::EngineMcpBackend;
use brachis_mcp::backend::McpBackend;
use brachis_mcp::tasks::EvalTaskCoordinator;
use brachis_mcp::tools;
use brachis_mcp::types::*;
use chrono::Utc;
use rmcp::model::CallToolRequestParams;
use serde_json::{Value, json};
use uuid::Uuid;

struct TempGuard(PathBuf);
impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> (PathBuf, TempGuard) {
    let dir = std::env::temp_dir().join(format!("evolve-plan-p0-{tag}-{}", Uuid::now_v7()));
    fs::create_dir_all(&dir).expect("create temp dir");
    (dir.clone(), TempGuard(dir))
}

/// Structured audit record capturing per-case fixture metadata, engine build ID,
/// before/after event sequence & revision, and external evaluator call counts (`Section 8`).
#[derive(Debug)]
struct CaseEvidenceRecord {
    case_id: &'static str,
    build_id: &'static str,
    before_rev: u64,
    after_rev: u64,
    before_seq: u64,
    after_seq: u64,
    calls_before: usize,
    calls_after: usize,
}

impl CaseEvidenceRecord {
    fn assert_valid_build(&self) {
        assert!(!self.case_id.is_empty());
        assert!(self.build_id.starts_with("brachis-core-"));
        assert!(self.after_rev >= self.before_rev);
        assert!(self.after_seq >= self.before_seq);
        assert!(self.calls_after >= self.calls_before);
    }
}

type EvalFn =
    dyn Fn(&Proposal, EvalTier) -> brachis_core::Result<EvalReport> + Send + Sync + 'static;

/// Deterministic counting mock evaluator recording every external invocation.
struct CountingMockEvaluator {
    calls: Arc<AtomicUsize>,
    handler: Box<EvalFn>,
}

impl CountingMockEvaluator {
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
impl EvalPipeline for CountingMockEvaluator {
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

fn parse_score_tag(code: &str, default_score: f64) -> f64 {
    for line in code.lines() {
        if let Some(rest) = line.trim().strip_prefix("# SCORE=")
            && let Ok(val) = rest.trim().parse::<f64>()
        {
            return val;
        }
    }
    default_score
}

fn make_passed_report(
    proposal: &Proposal,
    tier: EvalTier,
    score: f64,
    runtime_entries: Option<Vec<ManifestEntry>>,
    raw_extra: Option<Value>,
) -> EvalReport {
    let mut scalar_scores = BTreeMap::from([("combined_score".to_owned(), score)]);
    let mut raw_map = serde_json::Map::new();
    if let Some(entries) = runtime_entries {
        let exec_hash = brachis_core::eval::manifest::compute_manifest_hash(
            &entries,
            proposal.entrypoint_path.as_deref(),
        );
        raw_map.insert("actual_execution_hash".to_owned(), json!(exec_hash));
        raw_map.insert(
            "actual_execution_entries".to_owned(),
            serde_json::to_value(&entries).unwrap(),
        );
    }
    if let Some(Value::Object(extra)) = raw_extra {
        for (k, v) in extra {
            if let Some(num) = v.as_f64() {
                scalar_scores.insert(k.clone(), num);
            }
            raw_map.insert(k, v);
        }
    }
    EvalReport {
        candidate_id: proposal.id,
        status: EvalStatus::Passed,
        tier,
        primary_score: Some(score),
        measurements: MeasurementTensor {
            scalar_scores,
            ..Default::default()
        },
        evidence: EvalEvidence {
            raw_json: (!raw_map.is_empty()).then_some(Value::Object(raw_map)),
            ..Default::default()
        },
        integrity: IntegrityChecks::default(),
        duration_ms: 5,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

async fn init_standard_run(
    backend: &EngineMcpBackend,
    ws: &Path,
    run_name: &str,
    seed_score: f64,
) -> RunInitOutput {
    fs::write(
        ws.join("puzzle15.py"),
        format!("# SCORE={seed_score}\ndef solve(board):\n    return []\n"),
    )
    .unwrap();
    backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some(run_name.to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("puzzle15.py".to_owned()),
            feature_dimensions: vec!["complexity".to_owned()],
            num_islands: Some(2),
            max_iterations: Some(50),
            seed_metrics: Some(BTreeMap::from([
                ("combined_score".to_owned(), seed_score),
                ("complexity".to_owned(), 2.0),
            ])),
            evaluate_seed: Some(false),
            language: Some("python".to_owned()),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            branch_width: Some(3),
            disable_novelty_gate: Some(true),
            ..Default::default()
        })
        .await
        .expect("run_init")
}

#[tokio::test]
async fn e01_repeated_branch_prefix_and_missing_branch_file_never_fallback_to_root() {
    let (ws, _wg) = temp_dir("e01-ws");
    let (st, _sg) = temp_dir("e01-st");
    let calls = Arc::new(AtomicUsize::new(0));
    let eval = Arc::new(CountingMockEvaluator::new(Arc::clone(&calls), |p, tier| {
        Ok(make_passed_report(p, tier, 99.0, None, None))
    }));
    let backend = EngineMcpBackend::new(&st).with_evaluator(eval);
    let init = init_standard_run(&backend, &ws, "puzzle15-e01", 28.849904).await;

    let br1 = backend
        .checkout_branch(CheckoutBranchParams {
            run_id: init.run_id.clone(),
            branch_index: 1,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: None,
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: None,
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("checkout b1");

    // Plant decoy files under root workspace matching both repeated prefix forms AND an extra module
    // present ONLY in root workspace (`only_in_root.py`) to guarantee zero root fallback!
    let decoy_nested_a = ws.join(".brachis/runs/puzzle15-e01/branches/b1");
    let decoy_nested_b = ws.join("branches/b1");
    fs::create_dir_all(&decoy_nested_a).unwrap();
    fs::create_dir_all(&decoy_nested_b).unwrap();
    fs::write(
        decoy_nested_a.join("puzzle15.py"),
        "# SCORE=99.9\ndef solve(b):\n    return ['ROOT_DECOY_A']\n",
    )
    .unwrap();
    fs::write(
        decoy_nested_b.join("puzzle15.py"),
        "# SCORE=99.9\ndef solve(b):\n    return ['ROOT_DECOY_B']\n",
    )
    .unwrap();
    fs::write(ws.join("only_in_root.py"), "ROOT_FALLBACK = True\n").unwrap();
    fs::write(
        Path::new(&br1.worktree_path).join("puzzle15.py"),
        "# SCORE=30.407678\ndef solve(b):\n    return ['REAL_B1']\n",
    )
    .unwrap();

    let snap_before = backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    let status_before = backend
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();

    for bad_path in [
        ".brachis/runs/puzzle15-e01/branches/b1/puzzle15.py",
        "branches/b1/puzzle15.py",
        "only_in_root.py",
    ] {
        let err = backend
            .evaluate_files(EvaluateParams {
                run_id: init.run_id.clone(),
                candidate_paths: vec![bad_path.to_owned()],
                branch_index: Some(1),
                hypothesis: format!("E01 fault injection for {bad_path}"),
                ..Default::default()
            })
            .await
            .expect_err("must reject invalid or root-only path on b1");
        assert!(
            err.to_string().contains("pre_gate_rejected"),
            "expected pre_gate_rejected prefix, got {err}"
        );
    }

    let snap_after = backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    let status_after = backend
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();

    let ev = CaseEvidenceRecord {
        case_id: "E01",
        build_id: engine_build_id(),
        before_rev: snap_before.identity.revision,
        after_rev: snap_after.identity.revision,
        before_seq: snap_before.identity.last_event_seq,
        after_seq: snap_after.identity.last_event_seq,
        calls_before: 0,
        calls_after: calls.load(Ordering::SeqCst),
    };
    ev.assert_valid_build();
    assert_eq!(ev.calls_after, 0, "evaluator must be called 0 times on E01");
    assert_eq!(status_after.best_score, status_before.best_score);
    assert_eq!(
        status_after.stagnation_steps,
        status_before.stagnation_steps
    );
}

#[tokio::test]
async fn e02_and_e03_runtime_manifest_mismatch_quarantine_and_same_artifact_retest_isolation() {
    let (ws, _wg) = temp_dir("e02-ws");
    let (st, _sg) = temp_dir("e02-st");
    let ext_good = ws.join("runtime_pdb_good");
    let ext_wrong = ws.join("runtime_pdb_wrong");
    fs::create_dir_all(&ext_good).unwrap();
    fs::create_dir_all(&ext_wrong).unwrap();

    fs::write(ext_good.join("pdb.txt"), b"EXPECTED_CORNER_FRINGE_PDB_DATA").unwrap();
    fs::write(ext_wrong.join("pdb.txt"), b"WRONG_STALE_PDB_TABLE_BYTES").unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let wrong_dir_clone = ext_wrong.clone();
    let good_dir_clone = ext_good.clone();

    let eval = Arc::new(CountingMockEvaluator::new(
        Arc::clone(&calls),
        move |p, tier| {
            let score = parse_score_tag(&p.proposed_code, 30.0);
            let use_wrong_pdb = p.proposed_code.contains("TRIGGER_WRONG_PDB");
            let runtime_pdb_dir = if use_wrong_pdb {
                &wrong_dir_clone
            } else {
                &good_dir_clone
            };
            // Build independent runtime entries combining actual executed code + loaded PDB.
            let executed_code = if p.proposed_code.contains("RETEST_SAME_ARTIFACT") {
                "# canonical compiled artifact\ndef solve(board):\n    return ['CANONICAL']\n"
            } else {
                p.proposed_code.as_str()
            };
            let code_map = BTreeMap::from([("puzzle15.py".to_owned(), executed_code.to_owned())]);
            let mut entries = ArtifactManifest::from_in_memory_files(
                &code_map,
                executed_code,
                Some("puzzle15.py"),
            )?
            .entries;
            let pdb_entries =
                ArtifactManifest::scan_runtime_directory(runtime_pdb_dir, None)?.entries;
            entries.extend(pdb_entries);
            entries.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
            Ok(make_passed_report(p, tier, score, Some(entries), None))
        },
    ));

    let backend = EngineMcpBackend::new(&st).with_evaluator(eval);
    let init = init_standard_run(&backend, &ws, "puzzle15-e02-e03", 28.849904).await;

    // --- E02: Correct source paired with wrong runtime PDB ---
    fs::write(
        ws.join("puzzle15.py"),
        "# SCORE=34.50\n# TRIGGER_WRONG_PDB\ndef solve(board):\n    return ['CAND_MISMATCH']\n",
    )
    .unwrap();
    let status_pre_e02 = backend
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();
    let out_e02 = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["puzzle15.py".to_owned()],
            hypothesis: "E02 wrong PDB loaded at runtime".to_owned(),
            tier: Some(TierArg::Full),
            external_runtime_dir: Some(ext_good.to_string_lossy().into_owned()),
            require_verified_manifest: true,
            ..Default::default()
        })
        .await
        .expect("E02 quarantined commit");
    assert!(!out_e02.accepted);
    assert!(!out_e02.valid_measurement);
    assert!(!out_e02.champion_promoted);
    assert!(out_e02.expected_execution_hash.is_some());
    assert!(out_e02.actual_execution_hash.is_some());
    assert_ne!(
        out_e02.expected_execution_hash, out_e02.actual_execution_hash,
        "E02 must record both distinct expected and actual execution digests"
    );
    let status_post_e02 = backend
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();
    assert_eq!(status_post_e02.best_score, status_pre_e02.best_score);
    assert_eq!(
        status_post_e02.stagnation_steps, status_pre_e02.stagnation_steps,
        "quarantined E02 mismatch must make 0 bandit/stagnation updates"
    );

    // --- E03: Same verified runtime artifact re-measured +0.84% faster ---
    fs::write(
        ws.join("puzzle15.py"),
        "# SCORE=30.407678\n# RETEST_SAME_ARTIFACT\ndef solve(board):\n    return ['CANONICAL']\n",
    )
    .unwrap();
    let first_valid = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["puzzle15.py".to_owned()],
            hypothesis: "first verified artifact".to_owned(),
            tier: Some(TierArg::Full),
            paradigm: Some("additive_fringe".to_owned()),
            ..Default::default()
        })
        .await
        .expect("first valid eval");
    assert!(first_valid.champion_promoted);

    // Second submission has a different source comment so SHA-256 differs, yet executes the exact same runtime artifact +0.84% faster!
    let faster_noise_score = 30.407678 * 1.0084;
    fs::write(
        ws.join("puzzle15.py"),
        format!(
            "# SCORE={faster_noise_score:.6}\n# RETEST_SAME_ARTIFACT_NOISE_SAMPLE\ndef solve(board):\n    return ['CANONICAL']\n"
        ),
    )
    .unwrap();
    let retest_out = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["puzzle15.py".to_owned()],
            hypothesis: "second measurement of identical runtime artifact".to_owned(),
            tier: Some(TierArg::Full),
            paradigm: Some("spurious_new_paradigm".to_owned()),
            ..Default::default()
        })
        .await
        .expect("E03 retest eval");
    assert!(
        retest_out.is_artifact_retest,
        "must detect identical execution artifact retest: {retest_out:?}"
    );
    assert!(
        !retest_out.champion_promoted && !retest_out.accepted,
        "0.84% timing noise on identical runtime artifact must not promote or mint structural win"
    );
    let final_status = backend
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();
    assert!((final_status.best_score.unwrap() - 30.407678).abs() < 1e-5);
}

#[tokio::test]
async fn e04_false_champion_invalidation_shadow_rebuild_and_idempotent_replay() {
    let (ws, _wg) = temp_dir("e04-ws");
    let (st, _sg) = temp_dir("e04-st");
    let calls = Arc::new(AtomicUsize::new(0));
    let eval = Arc::new(CountingMockEvaluator::new(Arc::clone(&calls), |p, tier| {
        let score = parse_score_tag(&p.proposed_code, 29.0);
        Ok(make_passed_report(p, tier, score, None, None))
    }));
    let backend = EngineMcpBackend::new(&st).with_evaluator(eval);
    let init = init_standard_run(&backend, &ws, "puzzle15-e04", 28.849904).await;

    // 1. Valid Champion #5 (30.407678)
    fs::write(
        ws.join("puzzle15.py"),
        "# SCORE=30.407678\ndef solve(board):\n    return ['VALID_CHAMP_5']\n",
    )
    .unwrap();
    let cand5 = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["puzzle15.py".to_owned()],
            hypothesis: "genuine corner+fringe champion".to_owned(),
            tier: Some(TierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(cand5.champion_promoted);

    // 2. False Champion #6 (30.662605 — contaminated measurement later discovered)
    fs::write(
        ws.join("puzzle15.py"),
        "# SCORE=30.662605\ndef solve(board):\n    return ['CONTAMINATED_6']\n",
    )
    .unwrap();
    let cand6 = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["puzzle15.py".to_owned()],
            parent_id: Some(cand5.candidate_id.clone()),
            hypothesis: "contaminated false champion #6".to_owned(),
            tier: Some(TierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(cand6.champion_promoted);

    // 3. Independently verified code descendant #7 (30.25 stepping stone / rejected vs 30.66)
    fs::write(
        ws.join("puzzle15.py"),
        "# SCORE=30.250000\ndef solve(board):\n    return ['DESCENDANT_7']\n",
    )
    .unwrap();
    let cand7 = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["puzzle15.py".to_owned()],
            parent_id: Some(cand6.candidate_id.clone()),
            hypothesis: "child derived from #6 code".to_owned(),
            tier: Some(TierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();

    let calls_before_review = calls.load(Ordering::SeqCst);

    // Step A: Mark #6 `mark_suspect` -> VerifiedDeployment export blocked & recovery_state flags review.
    let suspect_res = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReviewMeasurement,
            candidate_id: Some(cand6.candidate_id.clone()),
            action: Some(ReviewActionArg::MarkSuspect),
            reason: Some("suspected root workspace evaluation mismatch".to_owned()),
            ..Default::default()
        })
        .await
        .expect("mark_suspect");
    assert_eq!(suspect_res.new_state.as_deref(), Some("suspect"));

    let rec_suspect = backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        rec_suspect.next_step.next_action,
        "review_suspect_measurement"
    );
    assert_eq!(
        rec_suspect.judgment.comparison_baseline_id.as_deref(),
        Some(cand5.candidate_id.as_str()),
        "trusted comparison baseline must immediately fall back to valid #5"
    );

    let exp_dir = st.join("e04-exp");
    fs::create_dir_all(&exp_dir).unwrap();
    assert!(
        backend
            .export_champion(ExportChampionParams {
                run_id: init.run_id.clone(),
                target_dir: Some(exp_dir.to_string_lossy().into_owned()),
                ..Default::default()
            })
            .await
            .is_err(),
        "suspect champion must block VerifiedDeployment export"
    );

    // Step B: Confirm invalidation with explicit `request_id` -> zero evaluator calls, #5 restored!
    let inv_first = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReviewMeasurement,
            request_id: Some("req-invalidate-cand6".to_owned()),
            candidate_id: Some(cand6.candidate_id.clone()),
            action: Some(ReviewActionArg::ConfirmInvalidated),
            reason: Some("confirmed SHA-256 81ce0c8 evaluated root workspace".to_owned()),
            ..Default::default()
        })
        .await
        .expect("confirm_invalidated");
    assert!(!inv_first.idempotent_replay);
    assert!(inv_first.rebuilt_derived_state);
    assert_eq!(
        inv_first.restored_champion_id.as_deref(),
        Some(cand5.candidate_id.as_str())
    );
    assert!((inv_first.restored_best_score.unwrap() - 30.407678).abs() < 1e-6);
    assert!(
        inv_first
            .preserved_descendant_candidates
            .contains(&cand7.candidate_id),
        "independently evaluated code descendant #7 must be preserved"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        calls_before_review,
        "state rebuild must invoke 0 evaluator calls"
    );

    // Step C: Replay exact same `request_id` -> idempotent replay returns identical receipt!
    let inv_second = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReviewMeasurement,
            request_id: Some("req-invalidate-cand6".to_owned()),
            candidate_id: Some(cand6.candidate_id.clone()),
            action: Some(ReviewActionArg::ConfirmInvalidated),
            reason: Some("confirmed SHA-256 81ce0c8 evaluated root workspace".to_owned()),
            ..Default::default()
        })
        .await
        .expect("idempotent replay");
    assert!(inv_second.idempotent_replay);
    assert_eq!(inv_second.committed_revision, inv_first.committed_revision);
    assert_eq!(
        inv_second.restored_champion_id,
        inv_first.restored_champion_id
    );

    // Dream-RSI offline replay must exclude invalidated #6 from archived TraceWorld!
    let handle = EngineHandle::open_run(&st, RunId(init.run_id.clone()))
        .await
        .unwrap();
    let (trace, _) = handle.archive_dream_trace(false).await.unwrap();
    assert!(
        !trace
            .nodes
            .iter()
            .any(|n| (n.score - 30.662605).abs() < 1e-5),
        "invalidated false champion score must never enter Dream-RSI policy training traces"
    );
}

#[tokio::test]
async fn e05_three_restart_cutpoints_preserve_single_ticket_and_idempotent_submission() {
    let (ws, _wg) = temp_dir("e05-ws");
    let (st, _sg) = temp_dir("e05-st");
    let calls = Arc::new(AtomicUsize::new(0));
    let mk_backend = || {
        let c = Arc::clone(&calls);
        EngineMcpBackend::new(&st).with_evaluator(Arc::new(CountingMockEvaluator::new(
            c,
            |p, tier| {
                let sc = parse_score_tag(&p.proposed_code, 29.5);
                Ok(make_passed_report(p, tier, sc, None, None))
            },
        )))
    };

    let backend_a = mk_backend();
    let init = init_standard_run(&backend_a, &ws, "puzzle15-e05", 28.85).await;
    let ticket = backend_a
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            island_id: Some(0),
            include_tpe: false,
            ..Default::default()
        })
        .await
        .expect("issue ticket");
    drop(backend_a);

    // Cutpoint 1: Restart immediately after issuing ticket -> ticket persisted, no duplicate ticket!
    let backend_b = mk_backend();
    let rec_after_issue = backend_b
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        rec_after_issue.in_flight.active_ticket_ids,
        vec![ticket.ticket_id.clone()]
    );
    assert_eq!(
        rec_after_issue.next_step.next_action,
        "complete_active_ticket"
    );
    drop(backend_b);

    // Cutpoint 2: Restart right before submission -> submit with `ticket_id` + `request_id`.
    fs::write(
        ws.join("puzzle15.py"),
        "# SCORE=30.10\ndef solve(board):\n    return ['E05_SUBMIT']\n",
    )
    .unwrap();
    let backend_c = mk_backend();
    let eval_req = EvaluateParams {
        run_id: init.run_id.clone(),
        candidate_paths: vec!["puzzle15.py".to_owned()],
        ticket_id: Some(ticket.ticket_id.clone()),
        request_id: Some("e05-commit-req-1".to_owned()),
        hypothesis: "E05 single settlement submission".to_owned(),
        tier: Some(TierArg::Full),
        ..Default::default()
    };
    let first_out = backend_c
        .evaluate_files(eval_req.clone())
        .await
        .expect("first submit");
    assert!(first_out.champion_promoted);
    assert!(!first_out.idempotent_replay);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    drop(backend_c);

    // Cutpoint 3: Restart after DB commit (lost response) -> retry same `request_id` returns cached receipt!
    let backend_d = mk_backend();
    let replay_out = backend_d
        .evaluate_files(eval_req)
        .await
        .expect("lost-response retry");
    assert!(replay_out.idempotent_replay);
    assert_eq!(replay_out.candidate_id, first_out.candidate_id);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "lost-response retry must not re-run evaluator"
    );

    // Reusing the consumed ticket with a new request_id MUST be rejected with ticket_conflict!
    let reuse_err = backend_d
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["puzzle15.py".to_owned()],
            ticket_id: Some(ticket.ticket_id),
            request_id: Some("e05-commit-req-2".to_owned()),
            hypothesis: "illegal ticket reuse".to_owned(),
            ..Default::default()
        })
        .await
        .expect_err("consumed ticket reuse must fail");
    assert!(reuse_err.to_string().contains("ticket_conflict"));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn e06_and_section_5_3_forensic_2244_five_cutpoints_and_mechanism_failure_search() {
    let (ws, _wg) = temp_dir("e06-ws");
    let (st, _sg) = temp_dir("e06-st");
    let calls = Arc::new(AtomicUsize::new(0));
    let backend = EngineMcpBackend::new(&st).with_evaluator(Arc::new(CountingMockEvaluator::new(
        Arc::clone(&calls),
        |p, tier| {
            Ok(make_passed_report(
                p,
                tier,
                parse_score_tag(&p.proposed_code, 30.2),
                None,
                None,
            ))
        },
    )));
    let init = init_standard_run(&backend, &ws, "puzzle15-2244", 30.407678).await;

    // Record historical b0 4-reflection symmetry cache failure (+4.15 ms DEV, +16.6 ms MULTI).
    let _b0_fail = backend
        .record_insight(RecordInsightParams {
            run_id: init.run_id.clone(),
            summary: Some(
                "b0 four-reflection symmetry lookup cache regressed DEV +4.15 ms and MULTI +16.6 ms"
                    .to_owned(),
            ),
            avoid_patterns: vec![
                "four-reflection symmetry cache adds +4.15 ms per-move canonicalization overhead"
                    .to_owned(),
            ],
            paradigm: Some("symmetry_reflection_cache".to_owned()),
            status: Some(ParadigmStatusArg::Refuted),
            hypothesis: Some("4-way board reflection symmetry cache".to_owned()),
            failure_reason: Some("DEV +4.15 ms, MULTI +16.6 ms".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();

    // Flood with 20 newer unrelated insights so `latest_insight` no longer holds b0!
    for idx in 0..20 {
        let _noise = backend
            .record_insight(RecordInsightParams {
                run_id: init.run_id.clone(),
                summary: Some(format!(
                    "unrelated scratchpad note #{idx} about queue layout"
                )),
                recommendations: vec![format!("misc note {idx}")],
                ..Default::default()
            })
            .await
            .unwrap();
    }

    // Seed malformed Trial 0 (`name="bad"` legacy corrupted key) + valid pending b2 Trial 1 (23, 25638, 13).
    let handle = EngineHandle::open_run(&st, RunId(init.run_id.clone()))
        .await
        .unwrap();
    handle
        .persistence()
        .upsert_tpe_trial(
            RunId(init.run_id.clone()),
            TpeTrial {
                trial_id: 0,
                params: BTreeMap::from([("name=\"malformed\"".to_owned(), json!(19))]),
                score: None,
                state: EvalStatus::Pending,
            },
            None,
        )
        .await
        .unwrap();
    handle
        .persistence()
        .upsert_tpe_trial(
            RunId(init.run_id.clone()),
            TpeTrial {
                trial_id: 1,
                params: BTreeMap::from([
                    ("beam_width".to_owned(), json!(23)),
                    ("node_budget".to_owned(), json!(25638)),
                    ("fringe_depth".to_owned(), json!(13)),
                ]),
                score: None,
                state: EvalStatus::Pending,
            },
            None,
        )
        .await
        .unwrap();
    drop(handle);

    // Fresh backend simulating full chat wipe (`E06`):
    let fresh_backend = EngineMcpBackend::new(&st);

    // First, invalid Trial 0 is surfaced for explicit auditable closure (`Section 5.3`).
    let snap_invalid_t0 = fresh_backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            mechanism_query: Some("reflection symmetry cache".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(snap_invalid_t0.next_step.next_action, "close_invalid_trial");
    assert_eq!(
        snap_invalid_t0.next_step.target_object_id.as_deref(),
        Some("trial_0")
    );
    assert!(
        snap_invalid_t0
            .judgment
            .matched_failures
            .iter()
            .any(|m| m.summary.contains("+4.15 ms") || m.summary.contains("reflection")),
        "must retrieve b0 +4.15 ms reflection failure despite 20 newer unrelated insights: {:?}",
        snap_invalid_t0.judgment.matched_failures
    );

    // Close malformed Trial 0 -> Cutpoint 1 (`Trial 1` generated, no candidate yet -> `apply_trial` 1!).
    let _closed_t0 = fresh_backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::CloseInvalidTrial,
            trial_id: Some(0),
            reason: Some("malformed parameter identifier from legacy parser".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();

    let cutpoint_one = fresh_backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            mechanism_query: Some("symmetry reflection".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(cutpoint_one.next_step.next_action, "apply_trial");
    assert_eq!(
        cutpoint_one.next_step.target_object_id.as_deref(),
        Some("trial_1")
    );
    assert!(
        cutpoint_one
            .next_step
            .forbidden_actions
            .iter()
            .any(|a| a.contains("tpe_suggest")),
        "must forbid requesting Trial 2 while Trial 1 is pending"
    );

    // Cutpoint 2: Candidate frozen (`PrepareAttempt`), not yet dispatched -> `dispatch_prepared_evaluation`.
    let seed_cid = init.seed_id.clone().unwrap();
    let prep = fresh_backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            candidate_id: Some(seed_cid.clone()),
            evaluation_id: Some("eval_trial_1_frozen".to_owned()),
            trial_id: Some(1),
            source_hash: Some("sha_frozen_t1".to_owned()),
            expected_execution_hash: Some("sha_exec_t1".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    let att_id = prep.attempt.unwrap().attempt_id;
    let cutpoint_two = fresh_backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        cutpoint_two.next_step.next_action,
        "dispatch_prepared_evaluation"
    );
    assert_eq!(
        cutpoint_two.next_step.target_object_id.as_deref(),
        Some("eval_trial_1_frozen")
    );

    // Cutpoint 3: Executor accepted job, client lost receipt -> `reconcile_external_job`.
    let _dispatched = fresh_backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReconcileJob,
            attempt_id: Some(att_id.clone()),
            job_id: Some("kvm_job_2244".to_owned()),
            job_status: Some(ExternalJobStateArg::Running),
            settle: false,
            ..Default::default()
        })
        .await
        .unwrap();
    let cutpoint_three = fresh_backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        cutpoint_three.next_step.next_action,
        "reconcile_external_job"
    );

    // Cutpoint 4: Settle once with `request_id`, then simulate lost response -> idempotent receipt!
    let settled_once = fresh_backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReconcileJob,
            request_id: Some("settle-2244-req".to_owned()),
            attempt_id: Some(att_id.clone()),
            job_id: Some("kvm_job_2244".to_owned()),
            job_status: Some(ExternalJobStateArg::Succeeded),
            settle: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(!settled_once.idempotent_replay);
    let settled_replay = fresh_backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReconcileJob,
            request_id: Some("settle-2244-req".to_owned()),
            attempt_id: Some(att_id),
            job_id: Some("kvm_job_2244".to_owned()),
            job_status: Some(ExternalJobStateArg::Succeeded),
            settle: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(settled_replay.idempotent_replay);
}

#[tokio::test]
async fn e07_and_e08_dual_client_lease_arbitration_stale_archive_and_unknown_async_job_recovery() {
    let (ws, _wg) = temp_dir("e07-ws");
    let (st, _sg) = temp_dir("e07-st");
    let calls = Arc::new(AtomicUsize::new(0));
    let backend_one = EngineMcpBackend::new(&st).with_evaluator(Arc::new(
        CountingMockEvaluator::new(Arc::clone(&calls), |p, tier| {
            Ok(make_passed_report(
                p,
                tier,
                parse_score_tag(&p.proposed_code, 31.0),
                None,
                None,
            ))
        }),
    ));
    let init = init_standard_run(&backend_one, &ws, "puzzle15-e07-e08", 28.85).await;

    // --- E07: Two simultaneous recovery clients ---
    let lease_a = backend_one
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            client_id: Some("client-alpha".to_owned()),
            ttl_secs: 300,
            force_takeover: false,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(lease_a.lease_granted, Some(true));
    let epoch_alpha = lease_a.lease_epoch.unwrap();

    let lease_b_denied = backend_one
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            client_id: Some("client-beta".to_owned()),
            ttl_secs: 300,
            force_takeover: false,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(lease_b_denied.lease_granted, Some(false));

    let rec_beta = backend_one
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            client_id: Some("client-beta".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(rec_beta.identity.read_only_mode);
    assert!(!rec_beta.in_flight.has_write_lease);
    assert_eq!(rec_beta.next_step.next_action, "read_only_wait_lease");

    // Client Beta attempts unleased write -> denied!
    let denied_write = backend_one
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["puzzle15.py".to_owned()],
            client_id: Some("client-beta".to_owned()),
            hypothesis: "unleased write must fail".to_owned(),
            ..Default::default()
        })
        .await
        .expect_err("unleased client write must fail");
    assert!(denied_write.to_string().contains("write_lease_denied"));

    // Client Beta performs authorized takeover (`epoch_beta > epoch_alpha`), then late result from `epoch_alpha` arrives!
    let lease_b_takeover = backend_one
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            client_id: Some("client-beta".to_owned()),
            ttl_secs: 300,
            force_takeover: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(lease_b_takeover.lease_granted, Some(true));
    let epoch_beta = lease_b_takeover.lease_epoch.unwrap();
    assert!(epoch_beta > epoch_alpha);

    fs::write(
        ws.join("puzzle15.py"),
        "# SCORE=99.99\ndef solve(board):\n    return ['LATE_STALE_EPOCH']\n",
    )
    .unwrap();
    let late_stale = backend_one
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["puzzle15.py".to_owned()],
            client_id: Some("client-beta".to_owned()),
            lease_epoch: Some(epoch_alpha),
            hypothesis: "late result from old lease epoch".to_owned(),
            ..Default::default()
        })
        .await
        .expect("late stale-epoch result archived cleanly");
    assert!(late_stale.stale_lease_archived);
    assert!(!late_stale.champion_promoted && !late_stale.accepted);
    let st_after_late = backend_one
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();
    assert!((st_after_late.best_score.unwrap() - 28.85).abs() < 1e-6);

    // --- E08: Async job running when MCP restarts & external executor temporarily unreachable ---
    let seed_cid = init.seed_id.unwrap();
    let prep = backend_one
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            candidate_id: Some(seed_cid),
            source_hash: Some("sha_async_src".to_owned()),
            expected_execution_hash: Some("sha_async_exec".to_owned()),
            client_id: Some("client-beta".to_owned()),
            lease_epoch: Some(3),
            ..Default::default()
        })
        .await
        .unwrap();
    let att_id = prep.attempt.unwrap().attempt_id;
    let _running = backend_one
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReconcileJob,
            attempt_id: Some(att_id.clone()),
            job_id: Some("remote_kvm_job_77".to_owned()),
            job_status: Some(ExternalJobStateArg::Running),
            settle: false,
            client_id: Some("client-beta".to_owned()),
            lease_epoch: Some(3),
            ..Default::default()
        })
        .await
        .unwrap();
    drop(backend_one);

    // Restart MCP backend + fresh empty in-memory EvalTaskCoordinator!
    let restarted_backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&st));
    let fresh_tasks = EvalTaskCoordinator::new();
    let mut poll_req = CallToolRequestParams::new("brachis_eval_poll");
    poll_req.arguments = Some(
        json!({ "job_id": "remote_kvm_job_77", "cancel": false })
            .as_object()
            .unwrap()
            .clone(),
    );
    let poll_resp = tools::call_tool(&restarted_backend, &fresh_tasks, poll_req, false)
        .await
        .expect("poll across restart");
    let rmcp::model::CallToolResponse::Complete(poll_res) = poll_resp else {
        panic!("expected synchronous poll response");
    };
    let poll_json: EvalPollOutput =
        serde_json::from_value(poll_res.structured_content.unwrap()).unwrap();
    assert_eq!(
        poll_json.status, "unknown",
        "restarted server with unreachable executor must return 'unknown', not fail or launch duplicate"
    );
    assert!(poll_json.reconcile_required);
    assert_eq!(poll_json.attempt_id.as_deref(), Some(att_id.as_str()));

    // Once external executor reconnects, reconcile original job without launching a second job!
    let _reconciled = restarted_backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReconcileJob,
            attempt_id: Some(att_id),
            job_id: Some("remote_kvm_job_77".to_owned()),
            job_status: Some(ExternalJobStateArg::Succeeded),
            settle: true,
            client_id: Some("client-beta".to_owned()),
            lease_epoch: Some(3),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "reconciling remote job must launch 0 duplicate evaluations"
    );
}

#[tokio::test]
async fn e09_oversized_handoff_brief_preserves_first_screen_actions_and_rolls_back_unpersisted_tickets()
 {
    let (ws, _wg) = temp_dir("e09-ws");
    let (st, _sg) = temp_dir("e09-st");
    let backend = EngineMcpBackend::new(&st);
    let init = init_standard_run(&backend, &ws, "puzzle15-e09", 30.407678).await;

    // Push > 4 KB of long insights and dead-end descriptions.
    for i in 0..24 {
        let long_note = "X".repeat(160);
        let _ins = backend
            .record_insight(RecordInsightParams {
                run_id: init.run_id.clone(),
                summary: Some(format!("long forensic summary #{i}: {long_note}")),
                avoid_patterns: vec![format!("avoid_pattern_{i}_{long_note}")],
                paradigm: Some(format!("dead_end_paradigm_{i}")),
                status: Some(ParadigmStatusArg::Refuted),
                hypothesis: Some(format!("long hypothesis {i} {long_note}")),
                failure_reason: Some(format!("regressed latency {i} {long_note}")),
                ..Default::default()
            })
            .await
            .unwrap();
    }

    let brief = backend
        .handoff_brief(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .expect("handoff_brief");
    assert!(
        brief.byte_len <= MAX_HANDOFF_BRIEF_BYTES,
        "handoff brief exceeded 2560 B cap: {}",
        brief.byte_len
    );
    // First screen MUST retain critical action header intact without truncation!
    let header_slice = &brief.brief[..brief.brief.len().min(600)];
    assert!(
        header_slice.contains("**Next Action**")
            && header_slice.contains("Trusted Baseline")
            && header_slice.contains("Verified Best"),
        "critical first-screen action fields missing from top of brief:\n{header_slice}"
    );

    // Machine snapshot paginates cleanly without truncating fields.
    let page1 = backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            page_limit: 5,
            insight_offset: 0,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(page1.cursors.has_more_insights);
    assert_eq!(page1.cursors.next_insight_offset, 5);

    // Inject persistence write failure during `next_task` -> unpersisted ticket MUST NOT be emitted!
    let handle = EngineHandle::open_run(&st, RunId(init.run_id.clone()))
        .await
        .unwrap();
    handle.persistence().set_simulate_write_failure(true);
    let ticket_err = handle.next_task().await;
    assert!(
        ticket_err.is_err(),
        "next_task must fail when persistence write fails"
    );
    handle.persistence().set_simulate_write_failure(false);
    let snap_after_fail = handle
        .recovery_state(brachis_core::RecoveryStateQuery::default())
        .await
        .unwrap();
    assert!(
        snap_after_fail.in_flight.active_ticket_ids.is_empty(),
        "failed persistence write must roll back in-memory ticket so no phantom ticket leaks"
    );
}

#[tokio::test]
async fn e10_and_e11_cascade_stage2_downgrade_required_metrics_and_paired_sample_integrity() {
    // --- E10 Part A: 3-stage Python cascade stops at Stage 2 on a `Full` request ---
    let (ws, _wg) = temp_dir("e10-ws");
    let (st, _sg) = temp_dir("e10-st");
    fs::write(
        ws.join("solver.py"),
        "STAGE2_SCORE = 0.40\ndef solve(x):\n    return x\n",
    )
    .unwrap();
    fs::write(
        ws.join("evaluator.py"),
        r#"import importlib.util

def _load(path):
    spec = importlib.util.spec_from_file_location("cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def evaluate_stage1(path):
    return {"combined_score": 8.0}

def evaluate_stage2(path):
    mod = _load(path)
    return {"combined_score": float(getattr(mod, "STAGE2_SCORE", 6.0))}

def evaluate_stage3(path):
    return {"combined_score": 99.0}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("brachis.toml"),
        r#"preset = "hybrid"
[evaluator]
cascade_evaluation = true
cascade_thresholds = [0.5, 0.8]
paired_interleaved_eval = false
required_metrics = ["p99_ms"]
guard_metrics = { max_mem_mb = 0.15 }
"#,
    )
    .unwrap();

    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("e10-cascade".to_owned()),
            initial_program_path: Some("solver.py".to_owned()),
            evaluator_path: Some("evaluator.py".to_owned()),
            feature_dimensions: vec!["complexity".to_owned()],
            seed_metrics: Some(BTreeMap::from([
                ("combined_score".to_owned(), 10.0),
                ("p99_ms".to_owned(), 5.0),
                ("max_mem_mb".to_owned(), 32.0),
                ("complexity".to_owned(), 1.0),
            ])),
            evaluate_seed: Some(false),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            disable_novelty_gate: Some(true),
            ..Default::default()
        })
        .await
        .expect("init e10");

    // Stage 2 returns 6.0 < scaled threshold 8.0 (10.0 * 0.80) -> passes stage 1 (8.0 >= 5.0) and stops at stage 2!
    fs::write(
        ws.join("solver.py"),
        "STAGE2_SCORE = 6.0\ndef solve(x):\n    return x + 1\n",
    )
    .unwrap();
    let stage2_out = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["solver.py".to_owned()],
            hypothesis: "Full request stopped at stage 2".to_owned(),
            tier: Some(TierArg::Full),
            ..Default::default()
        })
        .await
        .expect("stage2 cascade stop");
    assert_eq!(stage2_out.requested_tier.as_deref(), Some("full"));
    assert_eq!(stage2_out.stage_reached, Some(2));
    assert_eq!(
        stage2_out.effective_tier.as_deref(),
        Some("fast"),
        "Full request stopped at stage 2 of 3 must downgrade effective_tier to fast"
    );
    assert!(!stage2_out.champion_promoted);

    // --- E10 Part B & E11: Missing required/guard metrics, round-ID misalignment, single/cloned samples ---
    let (ws2, _wg2) = temp_dir("e11-ws");
    let (st2, _sg2) = temp_dir("e11-st");
    fs::write(
        ws2.join("brachis.toml"),
        r#"preset = "hybrid"
[evaluator]
paired_interleaved_eval = true
min_paired_samples = 4
required_metrics = ["p99_ms"]
guard_metrics = { max_mem_mb = 0.10 }
"#,
    )
    .unwrap();
    let mock_e11 = Arc::new(CountingMockEvaluator::new(
        Arc::new(AtomicUsize::new(0)),
        |p, tier| {
            let code = p.proposed_code.as_str();
            if code.contains("MISSING_REQUIRED_METRIC") {
                return Ok(make_passed_report(
                    p,
                    tier,
                    40.0,
                    None,
                    Some(json!({ "max_mem_mb": 30.0 })),
                ));
            }
            if code.contains("MISALIGNED_ROUNDS") {
                return Ok(make_passed_report(
                    p,
                    tier,
                    40.0,
                    None,
                    Some(json!({
                        "p99_ms": 4.0,
                        "max_mem_mb": 30.0,
                        "paired_candidate_samples": [40.1, 39.9, 40.2, 40.0],
                        "paired_baseline_samples": [30.1, 29.9, 30.2, 30.0],
                        "paired_round_ids": ["r1", "r2", "r3", "r4"],
                        "paired_baseline_round_ids": ["r1", "r3", "r2", "r4"]
                    })),
                ));
            }
            if code.contains("SINGLE_SAMPLE_ONLY") {
                return Ok(make_passed_report(
                    p,
                    tier,
                    40.0,
                    None,
                    Some(json!({
                        "p99_ms": 4.0,
                        "max_mem_mb": 30.0,
                        "paired_candidate_samples": [40.0],
                        "paired_baseline_samples": [30.0],
                        "paired_round_ids": ["r1"],
                        "paired_baseline_round_ids": ["r1"]
                    })),
                ));
            }
            // Cloned zero-variance samples
            Ok(make_passed_report(
                p,
                tier,
                40.0,
                None,
                Some(json!({
                    "p99_ms": 4.0,
                    "max_mem_mb": 30.0,
                    "paired_candidate_samples": [40.0, 40.0, 40.0, 40.0],
                    "paired_baseline_samples": [30.0, 30.0, 30.0, 30.0],
                    "paired_round_ids": ["r1", "r2", "r3", "r4"],
                    "paired_baseline_round_ids": ["r1", "r2", "r3", "r4"]
                })),
            ))
        },
    ));
    let backend2 = EngineMcpBackend::new(&st2).with_evaluator(mock_e11);
    let init2 = init_standard_run(&backend2, &ws2, "e10-e11-gates", 30.0).await;

    for (marker, label) in [
        ("MISSING_REQUIRED_METRIC", "missing required p99_ms"),
        ("MISALIGNED_ROUNDS", "misaligned paired round IDs"),
        ("SINGLE_SAMPLE_ONLY", "single paired sample"),
        ("CLONED_SAMPLES", "cloned zero-variance scalar samples"),
    ] {
        fs::write(
            ws2.join("puzzle15.py"),
            format!("# {marker}\ndef solve(board):\n    return ['{marker}']\n"),
        )
        .unwrap();
        let out = backend2
            .evaluate_files(EvaluateParams {
                run_id: init2.run_id.clone(),
                candidate_paths: vec!["puzzle15.py".to_owned()],
                hypothesis: label.to_owned(),
                tier: Some(TierArg::Full),
                ..Default::default()
            })
            .await
            .expect(label);
        assert!(
            !out.champion_promoted,
            "{label} must NOT promote to champion: {out:?}"
        );
        let reason_combined = format!(
            "{} {}",
            out.promotion_reason.as_deref().unwrap_or(""),
            out.gate_reason.as_deref().unwrap_or("")
        );
        assert!(
            !reason_combined.contains("TIE") && !reason_combined.contains("[10.0000, 10.0000]"),
            "{label} must never emit misleading TIE or zero-width CI: {reason_combined}"
        );
    }

    // Also verify `ablation_unverified` is preserved on the candidate report when `null_model_delta` is absent.
    let handle2 = EngineHandle::open_run(&st2, RunId(init2.run_id.clone()))
        .await
        .unwrap();
    let progs = handle2
        .search_archive(brachis_core::storage::CandidateQuery {
            acceptance: brachis_core::storage::CandidateAcceptanceFilter::All,
            order_by_recent: true,
            limit: 10,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        progs.iter().any(|p| p
            .eval_report
            .as_ref()
            .is_some_and(|r| r.integrity.ablation_unverified
                && r.integrity.notes.iter().any(|n| n == "ablation_unverified"))),
        "missing null_model_delta must preserve ablation_unverified note; got={:?}",
        progs
            .iter()
            .map(|p| (
                &p.changes_description,
                p.eval_report.as_ref().map(|r| (
                    &r.status,
                    r.integrity.ablation_unverified,
                    &r.integrity.notes
                ))
            ))
            .collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn e12_and_e13_external_pairing_no_extra_abba_verified_pdb_export_and_usage_ledger() {
    let (ws, _wg) = temp_dir("e12-ws");
    let (st, _sg) = temp_dir("e12-st");
    let pdb_empty = ws.join("e12-pdb-missing");
    let pdb_ready = ws.join("e12-pdb-ready");
    fs::create_dir_all(&pdb_empty).unwrap();
    fs::create_dir_all(&pdb_ready).unwrap();
    fs::write(pdb_ready.join("pdb.txt"), b"VERIFIED_EXTERNAL_PDB_555").unwrap();

    fs::write(
        ws.join("brachis.toml"),
        r#"preset = "hybrid"
[evaluator]
paired_interleaved_eval = false
require_external_pairing = true
min_paired_samples = 4
"#,
    )
    .unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let eval = Arc::new(CountingMockEvaluator::new(Arc::clone(&calls), |p, tier| {
        let score = parse_score_tag(&p.proposed_code, 32.0);
        Ok(make_passed_report(
            p,
            tier,
            score,
            None,
            Some(json!({
                "paired_candidate_samples": [32.10, 31.95, 32.05, 31.90, 32.08, 31.98],
                "paired_baseline_samples": [28.90, 28.80, 28.85, 28.85, 28.82, 28.88],
                "paired_round_ids": ["h1", "h2", "h3", "h4", "h5", "h6"],
                "paired_baseline_round_ids": ["h1", "h2", "h3", "h4", "h5", "h6"]
            })),
        ))
    }));
    let backend = EngineMcpBackend::new(&st).with_evaluator(eval);
    let init = init_standard_run(&backend, &ws, "e12-e13-run", 28.85).await;

    fs::write(
        ws.join("puzzle15.py"),
        "# SCORE=32.00\ndef solve(board):\n    return ['EXTERNAL_PAIRED_CHAMP']\n",
    )
    .unwrap();
    let promoted = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["puzzle15.py".to_owned()],
            hypothesis: "externally paired KVM evaluation".to_owned(),
            tier: Some(TierArg::Full),
            ..Default::default()
        })
        .await
        .expect("external paired eval");
    assert!(promoted.champion_promoted);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "external pairing must invoke evaluator once with 0 duplicate internal ABBA calls"
    );

    // 1. Export requiring `pdb.txt` when `pdb.txt` is missing -> MUST block release (`E12`)!
    let target_missing = st.join("e12-out-missing");
    fs::create_dir_all(&target_missing).unwrap();
    let missing_err = backend
        .export_champion(ExportChampionParams {
            run_id: init.run_id.clone(),
            target_dir: Some(target_missing.join("rel").to_string_lossy().into_owned()),
            external_artifact_dir: Some(pdb_empty.to_string_lossy().into_owned()),
            required_runtime_files: vec!["pdb.txt".to_owned()],
            require_isolated_target_dir: true,
            ..Default::default()
        })
        .await;
    assert!(
        missing_err.is_err(),
        "missing external pdb.txt must block VerifiedDeployment export"
    );

    // 2. Non-empty target dir with `require_isolated_target_dir = true` -> MUST block without overwriting!
    let occupied_dir = st.join("e12-occupied");
    fs::create_dir_all(&occupied_dir).unwrap();
    fs::write(occupied_dir.join("existing_release.py"), "KEEP_ME\n").unwrap();
    assert!(
        backend
            .export_champion(ExportChampionParams {
                run_id: init.run_id.clone(),
                target_dir: Some(occupied_dir.to_string_lossy().into_owned()),
                external_artifact_dir: Some(pdb_ready.to_string_lossy().into_owned()),
                required_runtime_files: vec!["pdb.txt".to_owned()],
                require_isolated_target_dir: true,
                ..Default::default()
            })
            .await
            .is_err()
    );
    assert_eq!(
        fs::read_to_string(occupied_dir.join("existing_release.py")).unwrap(),
        "KEEP_ME\n"
    );

    // 3. Fresh isolated target dir + complete `pdb.txt` -> VerifiedDeployment export succeeds & hashes match!
    let fresh_release_dir = target_missing.join("verified-release");
    let exported = backend
        .export_champion(ExportChampionParams {
            run_id: init.run_id.clone(),
            target_dir: Some(fresh_release_dir.to_string_lossy().into_owned()),
            external_artifact_dir: Some(pdb_ready.to_string_lossy().into_owned()),
            required_runtime_files: vec!["pdb.txt".to_owned()],
            require_isolated_target_dir: true,
            ..Default::default()
        })
        .await
        .expect("verified export with pdb.txt");
    assert_eq!(exported.deployment_verified, Some(true));
    assert!(fresh_release_dir.join("puzzle15.py").is_file());
    assert!(fresh_release_dir.join("pdb.txt").is_file());
    let pdb_entry = exported
        .files
        .iter()
        .find(|f| f.relative_path == "pdb.txt")
        .expect("pdb.txt in manifest");
    assert_eq!(
        pdb_entry.sha256,
        sha256_hex(&fs::read(fresh_release_dir.join("pdb.txt")).unwrap())
    );

    // --- E13: External usage ledger — unknown vs $0.00, duplicate receipt dedup, failed attempt cost accrual ---
    let u_unknown = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-codex-empty-cost".to_owned(),
            source: "codex_cli".to_owned(),
            model: Some("gpt-5.3-codex".to_owned()),
            input_tokens: Some(1500),
            output_tokens: Some(500),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(u_unknown.newly_recorded);
    assert_eq!(u_unknown.resolved_cost_basis, "unknown");
    assert_eq!(
        u_unknown.summary.by_source["codex_cli"].unknown_cost_events,
        1
    );
    assert!(u_unknown.summary.unknown_cost_events >= 1);
    assert_eq!(u_unknown.summary.zero_cost_events, 0);

    let u_zero = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-local-zero".to_owned(),
            source: "local_verifier".to_owned(),
            actual_cost_usd: Some(0.0),
            cost_basis: Some(CostBasisArg::Zero),
            execution_ms: Some(120),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(u_zero.resolved_cost_basis, "zero");
    assert_eq!(u_zero.summary.zero_cost_events, 1);
    assert_eq!(
        u_zero.summary.unknown_cost_events,
        u_unknown.summary.unknown_cost_events
    );

    let u_failed = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-failed-attempt-1".to_owned(),
            source: "external_agent".to_owned(),
            attempt_id: Some("att_failed_compile".to_owned()),
            input_tokens: Some(2000),
            output_tokens: Some(1000),
            actual_cost_usd: Some(0.24),
            cost_basis: Some(CostBasisArg::Actual),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(u_failed.newly_recorded);
    assert!((u_failed.summary.known_total_cost_usd - 0.24).abs() < 1e-9);
    assert_eq!(u_failed.summary.total_tokens, 5000);

    // Duplicate replay with identical `usage_id` must count ONLY ONCE!
    let u_dup = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-failed-attempt-1".to_owned(),
            source: "external_agent".to_owned(),
            actual_cost_usd: Some(0.24),
            cost_basis: Some(CostBasisArg::Actual),
            input_tokens: Some(2000),
            output_tokens: Some(1000),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(!u_dup.newly_recorded);
    assert!((u_dup.summary.known_total_cost_usd - 0.24).abs() < 1e-9);
    assert_eq!(u_dup.summary.total_tokens, 5000);
}
