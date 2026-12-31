//! `Plan 03 Section 5.2` Framework Integration & Fault-Injection Regression Suite (`R01`–`R08`).
//!
//! Covers:
//! - `R01`: Dual `0.1.0` build/capability handshake, schema SHA-256, and incompatible rejection
//! - `R02`: Exact request replay vs 4 single-field mutation conflicts (zero revision inflation)
//! - `R03`: Strict `external` empty-archive init, 0 internal evals, single active ticket, wrong-branch rejection
//! - `R04`: 5 incomplete `Succeeded` payloads never promote or close trial with NULL score; amend settles
//! - `R05`: 3 engine kill/failure cutpoints (pre-validate, pre-SQLite-commit rollback, post-commit lost reply)
//! - `R06`: `Paused` lifecycle blocks research writes, old tickets & expired leases while allowing fact reconciliation
//! - `R07`: Concurrent `prepare_attempt` on same `evaluation_id` (1 active attempt) + late stale attempt isolation
//! - `R08`: Dual-client disconnect, lease expiry, explicit takeover + in-flight attempt adoption, zombie return block

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use brachis_core::eval::manifest::sha256_hex;
use brachis_core::governor::EngineHandle;
use brachis_core::model::{EvalReport, EvalTier, Proposal, RunId, SandboxHandle};
use brachis_core::traits::EvalPipeline;
use brachis_mcp::backend::{McpBackend, engine::EngineMcpBackend};
use brachis_mcp::tasks::EvalTaskCoordinator;
use brachis_mcp::types::*;
use common::{inspect_real_db_counts, invoke, temp_dir, write_forensic_case_evidence};
use rusqlite::{Connection, params};
use serde_json::json;

struct TripwireInternalEvaluator(Arc<AtomicUsize>);

#[async_trait]
impl EvalPipeline for TripwireInternalEvaluator {
    async fn evaluate(
        &self,
        _proposal: &Proposal,
        _sandbox: &SandboxHandle,
        _tier: EvalTier,
    ) -> brachis_core::error::Result<EvalReport> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err(brachis_core::BrachisError::InvalidState(
            "TRIPWIRE: internal evaluator must never execute on strict external runs".to_owned(),
        ))
    }
}

fn sample_protocol_spec(comp_id: &str) -> ProtocolContractDto {
    ProtocolContractDto {
        contract_version: 1,
        dataset_splits: BTreeMap::from([
            ("dev".to_owned(), format!("sha256:{}", "a".repeat(64))),
            (
                "holdout_guard".to_owned(),
                format!("sha256:{}", "b".repeat(64)),
            ),
        ]),
        environment_id: format!("kvm-x86_64-gvisor-{comp_id}"),
        timing_config: BTreeMap::from([
            ("warmup".to_owned(), json!(1)),
            ("rounds".to_owned(), json!(6)),
            ("amplify".to_owned(), json!(8)),
        ]),
        primary_metric: "combined_score".to_owned(),
        maximize: true,
        metric_unit: "score".to_owned(),
        required_metrics: vec!["combined_score".to_owned()],
        statistical_method: "paired_t_and_wilcoxon".to_owned(),
        require_verified_manifest: true,
        require_null_ablation: false,
    }
}

fn ops_manifest_entry(rel_path: &str, content: &str) -> ExternalManifestEntryDto {
    ExternalManifestEntryDto {
        relative_path: rel_path.to_owned(),
        file_kind: Some("file".to_owned()),
        executable: Some(json!(0)),
        byte_len: content.len() as u64,
        sha256: sha256_hex(content.as_bytes()),
    }
}

fn make_paired_rounds(
    cand_id: &str,
    base_id: &str,
    cand_vals: &[f64],
    base_vals: &[f64],
) -> Vec<PairedRoundSampleDto> {
    cand_vals
        .iter()
        .zip(base_vals.iter())
        .enumerate()
        .map(|(idx, (&cv, &bv))| PairedRoundSampleDto {
            round_index: idx as u32,
            candidate_id: Some(cand_id.to_owned()),
            baseline_id: Some(base_id.to_owned()),
            candidate_value: cv,
            baseline_value: Some(bv),
            null_value: Some(0.05),
            invocation_id: Some(format!("kvm_inv_{cand_id}_{idx}")),
            warmup: false,
        })
        .collect()
}

async fn setup_leased_external_run(
    st: &std::path::Path,
    ws: &std::path::Path,
    slug: &str,
    client_id: &str,
) -> (
    EngineMcpBackend,
    Arc<AtomicUsize>,
    RunInitOutput,
    u64,
    String,
) {
    let eval_calls = Arc::new(AtomicUsize::new(0));
    let backend = EngineMcpBackend::new(st)
        .with_evaluator(Arc::new(TripwireInternalEvaluator(Arc::clone(&eval_calls))));
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some(slug.to_owned()),
            preset: Some(PresetArg::Adaptive),
            feature_dimensions: vec!["complexity".to_owned()],
            execution_mode: Some(ExecutionModeArg::External),
            external_run_id: Some(format!("ops-{slug}")),
            competition_id: Some("sudoku-bench".to_owned()),
            protocol_spec: Some(sample_protocol_spec("sudoku")),
            paired_interleaved_eval: Some(true),
            paired_abba_repeats: Some(3),
            disable_novelty_gate: Some(true),
            ..Default::default()
        })
        .await
        .expect("external run_init");
    let proto_hash = init.protocol_hash.clone().expect("protocol_hash computed");
    let claim = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            request_id: Some(format!("claim-{slug}")),
            client_id: Some(client_id.to_owned()),
            ttl_secs: 300,
            ..Default::default()
        })
        .await
        .expect("claim_lease");
    assert_eq!(claim.lease_granted, Some(true));
    let epoch = claim.lease_epoch.unwrap();
    (backend, eval_calls, init, epoch, proto_hash)
}

async fn freeze_and_commit_seed_baseline(
    backend: &EngineMcpBackend,
    run_id: &str,
    client_id: &str,
    epoch: u64,
    proto_hash: &str,
    seed_code: &str,
    seed_score: f64,
) -> (FreezeProposalOutput, CommitExternalResultOutput) {
    let uid = uuid::Uuid::now_v7().simple().to_string();
    let frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: run_id.to_owned(),
            request_id: Some(format!("freeze-seed-{run_id}-{uid}")),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), seed_code.to_owned())]),
            protocol_hash: Some(proto_hash.to_owned()),
            hypothesis: "verified external seed baseline".to_owned(),
            is_seed: true,
            ..Default::default()
        })
        .await
        .expect("freeze seed");
    let prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: run_id.to_owned(),
            operation: ReviewOperationArg::PrepareAttempt,
            request_id: Some(format!("prep-seed-{run_id}-{uid}")),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some(format!("eval-seed-{run_id}-{uid}")),
            candidate_id: Some(frozen.candidate_id.clone()),
            source_hash: Some(frozen.source_hash.clone()),
            expected_execution_hash: Some(frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.to_owned()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .expect("prepare seed attempt");
    let att_id = prep.attempt.unwrap().attempt_id;
    let committed = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: run_id.to_owned(),
            request_id: Some(format!("commit-seed-{run_id}-{uid}")),
            client_id: Some(client_id.to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_id,
            job_id: Some(format!("kvm-seed-{run_id}")),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.to_owned(),
            primary_score: Some(seed_score),
            score_unit: Some("score".to_owned()),
            scalar_scores: BTreeMap::from([
                ("combined_score".to_owned(), seed_score),
                ("complexity".to_owned(), 10.0),
            ]),
            duration_ms: 120,
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", seed_code)]),
            candidate_samples: vec![
                seed_score - 0.02,
                seed_score + 0.01,
                seed_score,
                seed_score + 0.02,
                seed_score - 0.01,
                seed_score,
            ],
            ..Default::default()
        })
        .await
        .expect("commit seed baseline");
    assert_eq!(committed.measurement_verdict, "committed");
    assert_eq!(committed.promotion_verdict, "promoted_champion");
    (frozen, committed)
}

#[tokio::test]
async fn r01_capability_handshake_build_identity_schema_digest_and_incompatible_rejection() {
    let st = temp_dir("r01-st");
    let backend: Arc<dyn McpBackend> = Arc::new(EngineMcpBackend::new(&st));
    let tasks = EvalTaskCoordinator::new();
    let before = inspect_real_db_counts(&st, "none");

    let (caps_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_capabilities",
        json!({
            "min_contract_version": 1,
            "required_capabilities": [
                "external_evidence_v1",
                "brachis_freeze_proposal",
                "brachis_commit_external_result",
                "brachis_get_receipt",
                "brachis_events_since"
            ],
            "required_optimizers": ["sobol", "multivariate_tpe"],
            "fail_on_incompatible": true
        }),
        false,
    )
    .await;
    assert!(!is_err, "brachis_capabilities failed: {caps_val}");
    let caps: CapabilitiesOutput = serde_json::from_value(caps_val.clone()).unwrap();
    assert_eq!(caps.contract_version, 1);
    assert_eq!(caps.package_version, "0.1.0");
    assert!(caps.engine_build_id.starts_with("brachis-core-0.1.0+"));
    assert_eq!(caps.source_tree_sha256.len(), 64);
    assert_eq!(caps.tool_count, 31);
    assert_eq!(caps.tools_schema_sha256.len(), 64);
    assert_eq!(caps.process_pid, std::process::id());
    assert!(caps.process_instance_id.starts_with("proc_"));
    assert!(
        caps.executable_sha256
            .as_deref()
            .is_some_and(|h| h.len() == 64)
    );
    assert!(caps.compatible);

    // Simulated old/incompatible capability requirement MUST fail fast when `fail_on_incompatible = true`.
    let (rej_val, _, rej_err) = invoke(
        &backend,
        &tasks,
        "brachis_capabilities",
        json!({
            "min_contract_version": 99,
            "required_capabilities": ["nonexistent_future_protocol"],
            "fail_on_incompatible": true
        }),
        false,
    )
    .await;
    assert!(rej_err, "must reject incompatible contract requirement");
    assert!(
        rej_val["error"]
            .as_str()
            .unwrap_or("")
            .contains("INCOMPATIBLE_ENGINE_CAPABILITIES")
    );

    // Also reject machine-specific absolute paths in `protocol_spec` (`Section 2.1`).
    let mut bad_proto = sample_protocol_spec("abs-check");
    bad_proto.dataset_splits.insert(
        "dev".to_owned(),
        "/Users/example/local/only/path".to_owned(),
    );
    let abs_err = backend
        .run_init(RunInitParams {
            workspace_dir: st.to_string_lossy().into_owned(),
            run_name: Some("r01-bad-proto".to_owned()),
            execution_mode: Some(ExecutionModeArg::External),
            protocol_spec: Some(bad_proto),
            ..Default::default()
        })
        .await
        .expect_err("absolute host path in protocol_spec must be rejected");
    assert!(abs_err.to_string().contains("machine absolute path"));

    write_forensic_case_evidence(
        "R01",
        "R",
        "capabilities-handshake",
        vec![
            "incompatible_contract_v99_probe",
            "machine_absolute_path_protocol_reject",
        ],
        &before,
        &before,
        (
            json!({ "process_instance_id": caps.process_instance_id, "tools_schema_sha256": caps.tools_schema_sha256 }),
            json!({ "required_capabilities": ["external_evidence_v1"], "min_contract_version": 1 }),
            json!({ "engine_build_id": caps.engine_build_id, "tool_count": caps.tool_count, "rejected_error": rej_val["error"] }),
        ),
    );
}

#[tokio::test]
async fn r02_idempotent_replay_and_four_single_field_mutation_conflicts_without_revision_inflation()
{
    let ws = temp_dir("r02-ws");
    let st = temp_dir("r02-st");
    let (backend, eval_calls, init, epoch, proto_hash) =
        setup_leased_external_run(&st, &ws, "r02-run", "ops-writer").await;
    let seed_code = "def solve(grid):\n    return grid\n";
    let (seed_frozen, _) = freeze_and_commit_seed_baseline(
        &backend,
        &init.run_id,
        "ops-writer",
        epoch,
        &proto_hash,
        seed_code,
        20.0,
    )
    .await;

    let alt_base_code = "def solve(grid):\n    return list(grid)\n";
    let (alt_base_frozen, _) = freeze_and_commit_seed_baseline(
        &backend,
        &init.run_id,
        "ops-writer",
        epoch,
        &proto_hash,
        alt_base_code,
        20.5,
    )
    .await;

    let cand_code =
        "def solve(grid):\n    # bitmask propagation\n    return [row[:] for row in grid]\n";
    let cand_frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            request_id: Some("r02-freeze-cand".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            parent_id: Some(alt_base_frozen.candidate_id.clone()),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), cand_code.to_owned())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "bitmask propagation candidate".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    let prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            request_id: Some("r02-prep-cand".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some("eval-r02-cand".to_owned()),
            candidate_id: Some(cand_frozen.candidate_id.clone()),
            baseline_id: Some(alt_base_frozen.candidate_id.clone()),
            source_hash: Some(cand_frozen.source_hash.clone()),
            expected_execution_hash: Some(cand_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let att_id = prep.attempt.unwrap().attempt_id;
    let before = inspect_real_db_counts(&st, &init.run_id);

    let base_req = CommitExternalResultParams {
        run_id: init.run_id.clone(),
        request_id: Some("r02-commit-req-1".to_owned()),
        client_id: Some("ops-writer".to_owned()),
        lease_epoch: Some(epoch),
        attempt_id: att_id.clone(),
        job_id: Some("kvm-job-r02".to_owned()),
        job_status: ExternalJobStateArg::Succeeded,
        requested_tier: Some(ExternalTierArg::Full),
        effective_tier: Some(ExternalTierArg::Full),
        protocol_hash: proto_hash.clone(),
        baseline_id: Some(alt_base_frozen.candidate_id.clone()),
        primary_score: Some(24.0),
        score_unit: Some("score".to_owned()),
        scalar_scores: BTreeMap::from([
            ("combined_score".to_owned(), 24.0),
            ("complexity".to_owned(), 12.0),
        ]),
        duration_ms: 95,
        correctness_passed: Some(true),
        determinism_passed: Some(true),
        resource_limits_passed: Some(true),
        candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
        candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", cand_code)]),
        baseline_runtime_hash: Some(alt_base_frozen.expected_execution_hash.clone()),
        baseline_runtime_entries: Some(vec![ops_manifest_entry("main.py", alt_base_code)]),
        paired_rounds: make_paired_rounds(
            &cand_frozen.candidate_id,
            &alt_base_frozen.candidate_id,
            &[23.9, 24.1, 24.0, 24.2, 23.8, 24.0],
            &[20.4, 20.6, 20.5, 20.5, 20.4, 20.6],
        ),
        ..Default::default()
    };

    let first = backend
        .commit_external_result(base_req.clone())
        .await
        .expect("first commit");
    assert!(!first.idempotent_replay);
    assert_eq!(first.promotion_verdict, "promoted_champion");
    let after_first = inspect_real_db_counts(&st, &init.run_id);

    // 1. Exact replay with same `request_id` -> identical receipt, `idempotent_replay = true`, 0 revision bump!
    let replay = backend
        .commit_external_result(base_req.clone())
        .await
        .expect("idempotent replay");
    assert!(replay.idempotent_replay);
    assert_eq!(replay.receipt_id, first.receipt_id);
    assert_eq!(replay.committed_revision, first.committed_revision);
    let after_replay = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(after_replay.revision, after_first.revision);
    assert_eq!(
        after_replay.measurements_total,
        after_first.measurements_total
    );

    // 2. Four single-field mutations under the SAME `request_id` MUST each fail with REQUEST_CONFLICT!
    let mut mut_baseline = base_req.clone();
    mut_baseline.baseline_id = Some(seed_frozen.candidate_id.clone());

    let mut mut_tier = base_req.clone();
    mut_tier.effective_tier = Some(ExternalTierArg::Fast);

    let mut mut_hash = base_req.clone();
    mut_hash.candidate_runtime_hash = Some("f".repeat(64));

    let mut mut_evidence = base_req.clone();
    mut_evidence.primary_score = Some(29.5);

    for (label, mutated) in [
        ("baseline_id", mut_baseline),
        ("effective_tier", mut_tier),
        ("candidate_runtime_hash", mut_hash),
        ("evidence_score", mut_evidence),
    ] {
        let err = backend.commit_external_result(mutated).await.unwrap_err();
        assert!(
            err.to_string().contains("REQUEST_CONFLICT"),
            "mutation on {label} must trigger REQUEST_CONFLICT, got: {err}"
        );
    }

    let after_conflicts = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(
        after_conflicts.revision, after_first.revision,
        "conflicting replays must not increment run_control.revision"
    );
    assert_eq!(
        after_conflicts.measurements_total,
        after_first.measurements_total
    );
    assert_eq!(eval_calls.load(Ordering::SeqCst), 0);

    write_forensic_case_evidence(
        "R02",
        "R",
        &init.run_id,
        vec![
            "exact_request_replay",
            "mutate_baseline_id",
            "mutate_effective_tier",
            "mutate_candidate_runtime_hash",
            "mutate_evidence_score",
        ],
        &before,
        &after_conflicts,
        (
            json!({ "attempt_id": att_id, "candidate_id": cand_frozen.candidate_id, "receipt_id": first.receipt_id }),
            json!({ "request_id": "r02-commit-req-1" }),
            json!({ "committed_revision": first.committed_revision, "conflicts_rejected": 4 }),
        ),
    );
}

#[tokio::test]
async fn r03_external_empty_init_zero_internal_evals_single_active_ticket_and_wrong_branch_reject()
{
    let ws = temp_dir("r03-ws");
    let st = temp_dir("r03-st");
    fs::write(ws.join("main.py"), "def solve(x):\n    return x\n").unwrap();

    let eval_calls = Arc::new(AtomicUsize::new(0));
    let backend = EngineMcpBackend::new(&st)
        .with_evaluator(Arc::new(TripwireInternalEvaluator(Arc::clone(&eval_calls))));

    // `evaluate_seed = true` in external mode MUST be rejected before running anything.
    let bad_seed_eval = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("r03-forbid-eval-seed".to_owned()),
            execution_mode: Some(ExecutionModeArg::External),
            initial_program_path: Some("main.py".to_owned()),
            evaluate_seed: Some(true),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(bad_seed_eval.to_string().contains("strict_external_mode"));
    assert_eq!(eval_calls.load(Ordering::SeqCst), 0);

    // Empty-archive strict external initialization: 0 candidates, 0 internal evaluations.
    let (backend, eval_calls, init, epoch, proto_hash) =
        setup_leased_external_run(&st, &ws, "r03-external-clean", "ops-writer").await;
    assert_eq!(init.seed_id, None);
    assert!(!init.seed_evaluated);
    let empty_counts = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(empty_counts.candidates_total, 0);
    assert_eq!(empty_counts.measurements_total, 0);

    // Direct `brachis_evaluate` and `evolve_commit` MUST be rejected on strict external runs!
    let internal_eval_err = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["main.py".to_owned()],
            hypothesis: "illegal internal eval".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(
        internal_eval_err
            .to_string()
            .contains("strict_external_mode")
    );

    // Freeze & externally verify Seed baseline, checkout branch b0, and request ticket twice.
    let seed_code = "def solve(x):\n    return x + 1\n";
    let (seed_frozen, _) = freeze_and_commit_seed_baseline(
        &backend,
        &init.run_id,
        "ops-writer",
        epoch,
        &proto_hash,
        seed_code,
        15.0,
    )
    .await;

    // Initialize git in workspace so physical branch worktree b0 & b1 materialize cleanly.
    std::process::Command::new("git")
        .args(["init", "-q"])
        .current_dir(&ws)
        .status()
        .unwrap();
    let _b0 = backend
        .checkout_branch(CheckoutBranchParams {
            run_id: init.run_id.clone(),
            branch_index: 0,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: Some("bitboard_propagation".to_owned()),
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: Some(seed_frozen.candidate_id.clone()),
            reset_to_base: true,
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
        })
        .await
        .expect("checkout b0");

    let tk_one = backend
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            island_id: Some(0),
            request_id: Some("r03-tk-1".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            ..Default::default()
        })
        .await
        .expect("ticket 1");
    let tk_two = backend
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            island_id: Some(0),
            request_id: Some("r03-tk-2".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            ..Default::default()
        })
        .await
        .expect("ticket 2 reuses single active ticket");
    assert_eq!(
        tk_one.ticket_id, tk_two.ticket_id,
        "external single-active-ticket policy must return the unique active ticket"
    );
    assert_eq!(tk_one.branch_index, Some(0));

    // Passing wrong `branch_index = 1` for a ticket bound to `b0` MUST be rejected BEFORE prepare/dispatch!
    let wrong_branch_err = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            request_id: Some("r03-freeze-wrong-branch".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            ticket_id: Some(tk_one.ticket_id.clone()),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            branch_index: Some(1),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([(
                "main.py".to_owned(),
                "def solve(x):\n    return x + 2\n".to_owned(),
            )]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "wrong branch test".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(wrong_branch_err.to_string().contains("branch_conflict"));

    // Correct branch `b0` freeze succeeds with 0 internal evaluations.
    let valid_frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            request_id: Some("r03-freeze-b0".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            ticket_id: Some(tk_one.ticket_id.clone()),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            branch_index: Some(0),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([(
                "main.py".to_owned(),
                "def solve(x):\n    return x + 2\n".to_owned(),
            )]),
            protocol_hash: Some(proto_hash),
            hypothesis: "correct b0 freeze".to_owned(),
            ..Default::default()
        })
        .await
        .expect("freeze b0 candidate");
    assert_eq!(eval_calls.load(Ordering::SeqCst), 0);

    let after = inspect_real_db_counts(&st, &init.run_id);
    write_forensic_case_evidence(
        "R03",
        "R",
        &init.run_id,
        vec![
            "forbid_evaluate_seed_on_external",
            "forbid_internal_evolve_evaluate",
            "duplicate_next_task_reuses_active_ticket",
            "wrong_branch_rejected_before_prepare",
        ],
        &empty_counts,
        &after,
        (
            json!({ "ticket_id": tk_one.ticket_id, "frozen_candidate_id": valid_frozen.candidate_id }),
            json!({ "branch_bound": 0, "wrong_branch_attempted": 1 }),
            json!({ "internal_eval_calls": eval_calls.load(Ordering::SeqCst), "candidates_total": after.candidates_total }),
        ),
    );
}

#[tokio::test]
async fn r04_five_incomplete_succeeded_payloads_never_promote_or_pass_null_trial_then_amend_settles()
 {
    let ws = temp_dir("r04-ws");
    let st = temp_dir("r04-st");
    let (backend, eval_calls, init, epoch, proto_hash) =
        setup_leased_external_run(&st, &ws, "r04-run", "ops-writer").await;

    let seed_code = concat!(
        "# EVOLVE-PARAM(name=\"beam_w\", type=int, low=8, high=32)\n",
        "BEAM_W = 16\n",
        "def solve(x):\n    return x * BEAM_W\n"
    );
    let (seed_frozen, _) = freeze_and_commit_seed_baseline(
        &backend,
        &init.run_id,
        "ops-writer",
        epoch,
        &proto_hash,
        seed_code,
        20.0,
    )
    .await;

    let sug = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            request_id: Some("r04-tpe-0".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            protocol_hash: Some(proto_hash.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            ..Default::default()
        })
        .await
        .expect("tpe_suggest");
    let bw = sug.params["beam_w"].as_i64().unwrap();
    let cand_code = format!(
        "# EVOLVE-PARAM(name=\"beam_w\", type=int, low=8, high=32)\nBEAM_W = {bw}\ndef solve(x):\n    return x * BEAM_W\n"
    );
    let cand_frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            request_id: Some("r04-freeze".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            tpe_trial_id: Some(sug.trial_id),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), cand_code.clone())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "apply trial 0".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    let prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            request_id: Some("r04-prep".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some("eval-r04-t0".to_owned()),
            candidate_id: Some(cand_frozen.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            trial_id: Some(sug.trial_id),
            source_hash: Some(cand_frozen.source_hash.clone()),
            expected_execution_hash: Some(cand_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let att_id = prep.attempt.unwrap().attempt_id;
    let before = inspect_real_db_counts(&st, &init.run_id);

    // Direct `reconcile_job(settle=true, Succeeded)` MUST be blocked on strict external runs!
    let bypass_err = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReconcileJob,
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: Some(att_id.clone()),
            job_status: Some(ExternalJobStateArg::Succeeded),
            settle: true,
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(
        bypass_err
            .to_string()
            .contains("brachis_commit_external_result")
    );

    let valid_rounds = make_paired_rounds(
        &cand_frozen.candidate_id,
        &seed_frozen.candidate_id,
        &[25.1, 25.2, 25.0, 25.3, 25.1, 25.2],
        &[19.9, 20.1, 20.0, 20.0, 19.9, 20.1],
    );

    // Case 1: Missing score (`primary_score = None`, empty `scalar_scores`) -> `evidence_pending`, unsettled!
    let r_no_score = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r04-missing-score".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_id.clone(),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: None,
            candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", &cand_code)]),
            paired_rounds: valid_rounds.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(r_no_score.measurement_verdict, "evidence_pending");
    assert_eq!(r_no_score.trial_state.as_deref(), Some("pending"));

    // Case 2: Wrong protocol_hash -> held in `evidence_pending` with auditable `protocol_mismatch` reason!
    let r_wrong_proto = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r04-wrong-proto".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_id.clone(),
            job_status: ExternalJobStateArg::Succeeded,
            protocol_hash: "wrong_protocol_digest".to_owned(),
            primary_score: Some(25.15),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(r_wrong_proto.measurement_verdict, "evidence_pending");
    assert!(
        r_wrong_proto
            .reject_or_hold_reasons
            .iter()
            .any(|r| r.contains("protocol_mismatch"))
    );

    // Case 3: Missing baseline on an unbound attempt -> `evidence_pending`!
    let unbound_prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            request_id: Some("r04-prep-unbound".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some("eval-r04-unbound".to_owned()),
            candidate_id: Some(cand_frozen.candidate_id.clone()),
            baseline_id: None,
            source_hash: Some(cand_frozen.source_hash.clone()),
            expected_execution_hash: Some(cand_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let unbound_att = unbound_prep.attempt.unwrap().attempt_id;
    let r_no_base = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r04-missing-base".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: unbound_att,
            job_status: ExternalJobStateArg::Succeeded,
            protocol_hash: proto_hash.clone(),
            baseline_id: None,
            primary_score: Some(25.15),
            candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", &cand_code)]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(r_no_base.measurement_verdict, "evidence_pending");

    // Case 4: Missing runtime manifest (`candidate_runtime_hash = None`, `candidate_runtime_entries = None`) -> `evidence_pending`!
    let r_no_mf = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r04-missing-manifest".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_id.clone(),
            job_status: ExternalJobStateArg::Succeeded,
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(25.15),
            paired_rounds: valid_rounds.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(r_no_mf.measurement_verdict, "evidence_pending");

    // Case 5: Empty paired results (`paired_rounds = []`, `candidate_samples = []`) when paired gate requires evidence -> `evidence_pending`!
    let r_empty_results = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r04-empty-results".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_id.clone(),
            job_status: ExternalJobStateArg::Succeeded,
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(25.15),
            candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", &cand_code)]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(r_empty_results.measurement_verdict, "evidence_pending");

    // Verify DB invariant after all 5 incomplete attempts: `passed + score=NULL` count MUST BE ZERO,
    // Trial 0 is STILL `pending`, and champion is STILL seed (`20.0`)!
    let mid_counts = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(mid_counts.tpe_trials_passed, 0);
    assert_eq!(mid_counts.tpe_trials_pending, 1);
    let st_mid = backend
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();
    assert!((st_mid.best_score.unwrap() - 20.0).abs() < 1e-6);

    // Now amend and deliver complete verified evidence on the SAME `att_id` with a NEW `request_id`!
    let amended = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r04-amended-complete".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_id.clone(),
            job_id: Some("kvm-job-r04".to_owned()),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(25.15),
            score_unit: Some("score".to_owned()),
            scalar_scores: BTreeMap::from([
                ("combined_score".to_owned(), 25.15),
                ("complexity".to_owned(), 11.0),
            ]),
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", &cand_code)]),
            baseline_runtime_hash: Some(seed_frozen.expected_execution_hash.clone()),
            baseline_runtime_entries: Some(vec![ops_manifest_entry("main.py", seed_code)]),
            paired_rounds: valid_rounds,
            ..Default::default()
        })
        .await
        .expect("amended complete evidence settles attempt");
    assert_eq!(amended.attempt_id, att_id);
    assert_eq!(amended.measurement_verdict, "committed");
    assert_eq!(amended.promotion_verdict, "promoted_champion");
    assert_eq!(amended.trial_state.as_deref(), Some("passed"));
    assert_eq!(eval_calls.load(Ordering::SeqCst), 0);

    let after = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(after.tpe_trials_passed, 1);
    assert_eq!(after.tpe_trials_pending, 0);

    write_forensic_case_evidence(
        "R04",
        "R",
        &init.run_id,
        vec![
            "missing_score_held",
            "wrong_protocol_rejected",
            "missing_baseline_held",
            "missing_runtime_manifest_held",
            "empty_paired_rounds_held",
            "amended_evidence_settled_same_attempt",
        ],
        &before,
        &after,
        (
            json!({ "attempt_id": att_id, "trial_id": sug.trial_id, "receipt_id": amended.receipt_id }),
            json!({ "amend_request_id": "r04-amended-complete" }),
            json!({ "final_score": amended.primary_score, "tpe_trials_passed": after.tpe_trials_passed }),
        ),
    );
}

#[tokio::test]
async fn r05_three_kill_cutpoints_preserve_single_measurement_verdict_and_tpe_observation() {
    let ws = temp_dir("r05-ws");
    let st = temp_dir("r05-st");
    let (backend_a, _eval_calls, init, epoch, proto_hash) =
        setup_leased_external_run(&st, &ws, "r05-run", "ops-writer").await;

    let seed_code = "# EVOLVE-PARAM(name=\"alpha\", type=int, low=10, high=50)\nALPHA = 11\ndef solve(x):\n    return x + ALPHA\n";
    let (seed_frozen, _) = freeze_and_commit_seed_baseline(
        &backend_a,
        &init.run_id,
        "ops-writer",
        epoch,
        &proto_hash,
        seed_code,
        10.0,
    )
    .await;

    let sug = backend_a
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            request_id: Some("r05-tpe".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            ..Default::default()
        })
        .await
        .unwrap();
    let alpha = sug.params["alpha"].as_i64().unwrap();
    let cand_code = format!(
        "# EVOLVE-PARAM(name=\"alpha\", type=int, low=10, high=50)\nALPHA = {alpha}\ndef solve(x):\n    return x + ALPHA\n"
    );
    let cand_frozen = backend_a
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            request_id: Some("r05-freeze".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            tpe_trial_id: Some(sug.trial_id),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), cand_code.clone())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "r05 cutpoint candidate".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    let prep = backend_a
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            request_id: Some("r05-prep".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some("eval-r05-cutpoint".to_owned()),
            candidate_id: Some(cand_frozen.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            trial_id: Some(sug.trial_id),
            source_hash: Some(cand_frozen.source_hash.clone()),
            expected_execution_hash: Some(cand_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let att_id = prep.attempt.unwrap().attempt_id;
    let before = inspect_real_db_counts(&st, &init.run_id);

    let mk_commit_params = |req_id: &str| CommitExternalResultParams {
        run_id: init.run_id.clone(),
        request_id: Some(req_id.to_owned()),
        client_id: Some("ops-writer".to_owned()),
        lease_epoch: Some(epoch),
        attempt_id: att_id.clone(),
        job_id: Some("kvm-job-r05".to_owned()),
        job_status: ExternalJobStateArg::Succeeded,
        requested_tier: Some(ExternalTierArg::Full),
        effective_tier: Some(ExternalTierArg::Full),
        protocol_hash: proto_hash.clone(),
        baseline_id: Some(seed_frozen.candidate_id.clone()),
        primary_score: Some(14.5),
        score_unit: Some("score".to_owned()),
        scalar_scores: BTreeMap::from([
            ("combined_score".to_owned(), 14.5),
            ("complexity".to_owned(), 6.0),
        ]),
        correctness_passed: Some(true),
        determinism_passed: Some(true),
        resource_limits_passed: Some(true),
        candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
        candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", &cand_code)]),
        baseline_runtime_hash: Some(seed_frozen.expected_execution_hash.clone()),
        baseline_runtime_entries: Some(vec![ops_manifest_entry("main.py", seed_code)]),
        paired_rounds: make_paired_rounds(
            &cand_frozen.candidate_id,
            &seed_frozen.candidate_id,
            &[14.4, 14.6, 14.5, 14.5, 14.6, 14.4],
            &[9.9, 10.1, 10.0, 10.0, 10.1, 9.9],
        ),
        ..Default::default()
    };

    // Cutpoint 1: Engine killed BEFORE validation completes (drop `backend_a` before commit).
    drop(backend_a);

    // Cutpoint 2: Engine fails right BEFORE SQLite transaction commit!
    // Inject persistence failure directly on `EngineHandle` to verify atomic rollback of both DB & Governor!
    let handle_fail = EngineHandle::open_run(&st, RunId(init.run_id.clone()))
        .await
        .unwrap();
    handle_fail.persistence().set_simulate_write_failure(true);
    let backend_b = EngineMcpBackend::new(&st);
    backend_b
        .attach_handle(
            handle_fail.clone(),
            brachis_mcp::backend::engine::AttachedRunMeta {
                workspace_dir: ws.clone(),
                output_dir: st.join("runs").join(&init.run_id),
                feature_dimensions: vec!["complexity".to_owned()],
                num_islands: 1,
                name: init.run_id.clone(),
            },
        )
        .await;
    let pre_commit_crash = backend_b
        .commit_external_result(mk_commit_params("r05-req-abort"))
        .await;
    assert!(
        pre_commit_crash.is_err(),
        "simulated pre-commit crash must fail"
    );
    handle_fail.persistence().set_simulate_write_failure(false);

    let after_abort = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(
        after_abort.measurements_total, before.measurements_total,
        "pre-commit crash must write 0 measurements"
    );
    assert_eq!(after_abort.tpe_trials_passed, 0);
    assert_eq!(
        after_abort.settled_valid_attempts,
        before.settled_valid_attempts
    );
    let st_after_abort = backend_b
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();
    assert!(
        (st_after_abort.best_score.unwrap() - 10.0).abs() < 1e-6,
        "in-memory Governor best_score must roll back to 10.0 after DB commit failure"
    );
    drop(backend_b);
    drop(handle_fail);

    // Deliver cleanly on fresh engine (`backend_c`), then simulate Cutpoint 3 (engine killed AFTER commit, BEFORE caller receives reply!).
    let backend_c = EngineMcpBackend::new(&st);
    let committed = backend_c
        .commit_external_result(mk_commit_params("r05-req-committed"))
        .await
        .expect("commit after recovery");
    assert!(!committed.idempotent_replay);
    assert_eq!(committed.promotion_verdict, "promoted_champion");
    drop(backend_c);

    // Caller wakes up on fresh engine `backend_d`:
    // 1) Read-only `brachis_get_receipt` by `attempt_id` recovers the committed receipt without re-running!
    // 2) Re-sending the SAME evidence even with a DIFFERENT `request_id` deduplicates by `(attempt_id, evidence_hash)`!
    let backend_d = EngineMcpBackend::new(&st);
    let rec_lookup = backend_d
        .get_receipt(GetReceiptParams {
            run_id: init.run_id.clone(),
            attempt_id: Some(att_id.clone()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(rec_lookup.found);

    let redelivered_new_req = backend_d
        .commit_external_result(mk_commit_params("r05-req-retry-after-lost-reply"))
        .await
        .expect("redelivery with new request_id must replay by attempt+evidence_hash");
    assert!(redelivered_new_req.idempotent_replay);
    assert_eq!(redelivered_new_req.receipt_id, committed.receipt_id);

    let after = inspect_real_db_counts(&st, &init.run_id);
    // 1 seed measurement + 1 candidate measurement = 2 total across all 3 cutpoints!
    assert_eq!(after.measurements_total, before.measurements_total + 1);
    assert_eq!(
        after.settled_valid_attempts,
        before.settled_valid_attempts + 1
    );
    assert_eq!(after.tpe_trials_passed, 1);

    write_forensic_case_evidence(
        "R05",
        "R",
        &init.run_id,
        vec![
            "cutpoint1_drop_before_validation",
            "cutpoint2_abort_before_sqlite_commit_and_governor_rollback",
            "cutpoint3_kill_after_commit_before_reply_and_new_req_redelivery",
        ],
        &before,
        &after,
        (
            json!({ "attempt_id": att_id, "receipt_id": committed.receipt_id }),
            json!({ "retry_request_id": "r05-req-retry-after-lost-reply" }),
            json!({
                "candidate_measurements_added": after.measurements_total - before.measurements_total,
                "tpe_trials_passed": after.tpe_trials_passed,
                "settled_valid_attempts": after.settled_valid_attempts
            }),
        ),
    );
}

#[tokio::test]
async fn r06_paused_lifecycle_blocks_research_writes_and_expired_leases_while_allowing_fact_reconcile()
 {
    let ws = temp_dir("r06-ws");
    let st = temp_dir("r06-st");
    let (backend, _eval_calls, init, epoch, proto_hash) =
        setup_leased_external_run(&st, &ws, "r06-run", "ops-writer").await;

    let seed_code = "# EVOLVE-PARAM(name=\"k\", type=int, low=1, high=8)\nK = 2\ndef solve(x):\n    return x + K\n";
    let (seed_frozen, _) = freeze_and_commit_seed_baseline(
        &backend,
        &init.run_id,
        "ops-writer",
        epoch,
        &proto_hash,
        seed_code,
        12.0,
    )
    .await;

    // Issue a ticket and prepare an in-flight job BEFORE pausing.
    let old_ticket = backend
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            ..Default::default()
        })
        .await
        .unwrap();
    let inflight_code = "# EVOLVE-PARAM(name=\"k\", type=int, low=1, high=8)\nK = 5\ndef solve(x):\n    return x + K\n";
    let inflight_frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), inflight_code.to_owned())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "already in flight before pause".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    let prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some("eval-r06-inflight".to_owned()),
            candidate_id: Some(inflight_frozen.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            source_hash: Some(inflight_frozen.source_hash.clone()),
            expected_execution_hash: Some(inflight_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let inflight_att_id = prep.attempt.unwrap().attempt_id;
    let before = inspect_real_db_counts(&st, &init.run_id);

    // Transition run to `Paused`.
    let paused = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::SetLifecycle,
            request_id: Some("r06-pause".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            lifecycle_state: Some(RunLifecycleStateArg::Paused),
            reason: Some("user_requested_budget_pause".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(paused.lifecycle_state.as_deref(), Some("paused"));

    // 1. All new research writes MUST be rejected while `Paused` (even carrying `old_ticket`!):
    assert!(
        backend
            .next_task(NextTaskParams {
                run_id: init.run_id.clone(),
                client_id: Some("ops-writer".to_owned()),
                lease_epoch: Some(epoch),
                ..Default::default()
            })
            .await
            .unwrap_err()
            .to_string()
            .contains("run_not_running")
    );
    assert!(
        backend
            .tpe_suggest(TpeSuggestParams {
                run_id: init.run_id.clone(),
                candidate_id: Some(seed_frozen.candidate_id.clone()),
                client_id: Some("ops-writer".to_owned()),
                lease_epoch: Some(epoch),
                ..Default::default()
            })
            .await
            .unwrap_err()
            .to_string()
            .contains("run_not_running")
    );
    assert!(
        backend
            .freeze_proposal(FreezeProposalParams {
                run_id: init.run_id.clone(),
                client_id: Some("ops-writer".to_owned()),
                lease_epoch: Some(epoch),
                ticket_id: Some(old_ticket.ticket_id.clone()),
                parent_id: Some(seed_frozen.candidate_id.clone()),
                entrypoint_path: Some("main.py".to_owned()),
                candidate_files: BTreeMap::from([(
                    "main.py".to_owned(),
                    "def solve(x):\n    return x + 9\n".to_owned()
                )]),
                protocol_hash: Some(proto_hash.clone()),
                hypothesis: "attempt freeze with old ticket while paused".to_owned(),
                ..Default::default()
            })
            .await
            .unwrap_err()
            .to_string()
            .contains("run_not_running")
    );

    // 2. Calling without `client_id` / recovery lease credentials MUST be rejected!
    assert!(
        backend
            .review_measurement(ReviewMeasurementParams {
                run_id: init.run_id.clone(),
                operation: ReviewOperationArg::PrepareAttempt,
                candidate_id: Some(inflight_frozen.candidate_id.clone()),
                source_hash: Some(inflight_frozen.source_hash.clone()),
                expected_execution_hash: Some(inflight_frozen.expected_execution_hash.clone()),
                protocol_hash: Some(proto_hash.clone()),
                ..Default::default()
            })
            .await
            .unwrap_err()
            .to_string()
            .contains("write_lease_denied")
    );

    // 3. Fact reconciliation (`reconcile_job`, `record_usage`, `commit_external_result` on already-running attempt)
    // IS allowed while `Paused`, and MUST NOT implicitly unpause the run!
    let _rec_running = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReconcileJob,
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: Some(inflight_att_id.clone()),
            job_id: Some("kvm-inflight-r06".to_owned()),
            job_status: Some(ExternalJobStateArg::Running),
            ..Default::default()
        })
        .await
        .expect("reconcile in-flight job while paused");
    let _usage = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "r06-paused-kvm-usage".to_owned(),
            source: "remote_kvm".to_owned(),
            attempt_id: Some(inflight_att_id.clone()),
            actual_cost_usd: Some(0.05),
            cost_basis: Some(CostBasisArg::Actual),
            execution_ms: Some(1500),
            ..Default::default()
        })
        .await
        .expect("record usage while paused");
    let settled_while_paused = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r06-settle-inflight".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: inflight_att_id.clone(),
            job_id: Some("kvm-inflight-r06".to_owned()),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(16.0),
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 16.0)]),
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(inflight_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", inflight_code)]),
            baseline_runtime_hash: Some(seed_frozen.expected_execution_hash.clone()),
            baseline_runtime_entries: Some(vec![ops_manifest_entry("main.py", seed_code)]),
            paired_rounds: make_paired_rounds(
                &inflight_frozen.candidate_id,
                &seed_frozen.candidate_id,
                &[15.9, 16.1, 16.0, 16.0, 16.1, 15.9],
                &[11.9, 12.1, 12.0, 12.0, 12.1, 11.9],
            ),
            ..Default::default()
        })
        .await
        .expect("archive pre-existing in-flight attempt while paused without auto-promoting");
    assert_eq!(settled_while_paused.measurement_verdict, "evidence_pending");
    assert_eq!(settled_while_paused.promotion_verdict, "not_evaluated");
    assert!(
        settled_while_paused
            .reject_or_hold_reasons
            .iter()
            .any(|r| r.contains("run_paused_evidence_archived_pending_resume"))
    );

    let snap = backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-writer".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        snap.identity.lifecycle_state, "paused",
        "settling in-flight facts must NEVER implicitly resume a paused run"
    );

    // 4. Resume lifecycle, then force lease expiry in SQLite and prove expired lease rejects research mutations!
    let _resumed = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::SetLifecycle,
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            lifecycle_state: Some(RunLifecycleStateArg::Running),
            ..Default::default()
        })
        .await
        .unwrap();
    {
        let conn = Connection::open(st.join("brachis.db")).unwrap();
        conn.execute(
            "UPDATE run_control SET lease_expires_at = '2020-01-01T00:00:00+00:00' WHERE run_id = ?1",
            params![init.run_id],
        )
        .unwrap();
    }
    let expired_err = backend
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(expired_err.to_string().contains("write_lease_expired"));

    let after = inspect_real_db_counts(&st, &init.run_id);
    write_forensic_case_evidence(
        "R06",
        "R",
        &init.run_id,
        vec![
            "paused_blocks_next_task_tpe_and_freeze",
            "missing_client_id_denied",
            "fact_reconciliation_allowed_without_unpausing",
            "expired_lease_rejected",
        ],
        &before,
        &after,
        (
            json!({ "inflight_attempt_id": inflight_att_id, "old_ticket_id": old_ticket.ticket_id }),
            json!({ "pause_reason": "user_requested_budget_pause" }),
            json!({ "lifecycle_preserved_paused": true, "expired_lease_error": expired_err.to_string() }),
        ),
    );
}

#[tokio::test]
async fn r07_concurrent_prepare_same_evaluation_id_and_late_old_attempt_packet_isolation() {
    let ws = temp_dir("r07-ws");
    let st = temp_dir("r07-st");
    let (backend, _eval_calls, init, epoch, proto_hash) =
        setup_leased_external_run(&st, &ws, "r07-run", "ops-writer").await;

    let seed_code = "def solve(x):\n    return x\n";
    let (seed_frozen, _) = freeze_and_commit_seed_baseline(
        &backend,
        &init.run_id,
        "ops-writer",
        epoch,
        &proto_hash,
        seed_code,
        18.0,
    )
    .await;

    let cand_code = "def solve(x):\n    return x + 10\n";
    let cand_frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), cand_code.to_owned())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "r07 concurrent prepare candidate".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    let before = inspect_real_db_counts(&st, &init.run_id);

    // First attempt fails remotely (transport failure), freeing `eval-r07-shared` for legitimate retry,
    // while keeping `failed_att_id` on record to simulate a late ghost packet later!
    let first_prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            request_id: Some("r07-prep-initial".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some("eval-r07-shared".to_owned()),
            candidate_id: Some(cand_frozen.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            source_hash: Some(cand_frozen.source_hash.clone()),
            expected_execution_hash: Some(cand_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let old_att_id = first_prep.attempt.unwrap().attempt_id;
    let _marked_failed = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReconcileJob,
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: Some(old_att_id.clone()),
            job_status: Some(ExternalJobStateArg::Failed),
            stop_reason: Some("ssh_disconnect_before_worker".to_owned()),
            settle: true,
            ..Default::default()
        })
        .await
        .unwrap();

    // Now TWO concurrent `prepare_attempt` calls with DIFFERENT `request_id`s race on `"eval-r07-shared"`!
    let mk_prep = |req_id: &str| ReviewMeasurementParams {
        run_id: init.run_id.clone(),
        operation: ReviewOperationArg::PrepareAttempt,
        request_id: Some(req_id.to_owned()),
        client_id: Some("ops-writer".to_owned()),
        lease_epoch: Some(epoch),
        evaluation_id: Some("eval-r07-shared".to_owned()),
        candidate_id: Some(cand_frozen.candidate_id.clone()),
        baseline_id: Some(seed_frozen.candidate_id.clone()),
        source_hash: Some(cand_frozen.source_hash.clone()),
        expected_execution_hash: Some(cand_frozen.expected_execution_hash.clone()),
        protocol_hash: Some(proto_hash.clone()),
        requested_external_tier: Some(ExternalTierArg::Full),
        ..Default::default()
    };
    let (p1, p2) = tokio::join!(
        backend.review_measurement(mk_prep("r07-race-req-a")),
        backend.review_measurement(mk_prep("r07-race-req-b")),
    );
    let att_a = p1.expect("race prep a").attempt.unwrap().attempt_id;
    let att_b = p2.expect("race prep b").attempt.unwrap().attempt_id;
    assert_eq!(
        att_a, att_b,
        "concurrent prepare_attempt with distinct request_ids MUST converge on a single active attempt_id"
    );
    let mid_counts = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(mid_counts.active_attempts, 1);

    // Settle the active attempt (`score = 22.0`).
    let valid_commit = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r07-settle-active".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_a.clone(),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(22.0),
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 22.0)]),
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", cand_code)]),
            baseline_runtime_hash: Some(seed_frozen.expected_execution_hash.clone()),
            baseline_runtime_entries: Some(vec![ops_manifest_entry("main.py", seed_code)]),
            paired_rounds: make_paired_rounds(
                &cand_frozen.candidate_id,
                &seed_frozen.candidate_id,
                &[21.9, 22.1, 22.0, 22.0, 22.1, 21.9],
                &[17.9, 18.1, 18.0, 18.0, 18.1, 17.9],
            ),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(valid_commit.promotion_verdict, "promoted_champion");
    let counts_after_valid = inspect_real_db_counts(&st, &init.run_id);

    // Late packet from `old_att_id` claiming a bogus `99.0` score arrives AFTER `att_a` settled!
    let late_res = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r07-late-old-attempt".to_owned()),
            client_id: Some("ops-writer".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: old_att_id.clone(),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(99.0),
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 99.0)]),
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", cand_code)]),
            paired_rounds: make_paired_rounds(
                &cand_frozen.candidate_id,
                &seed_frozen.candidate_id,
                &[99.0, 99.1, 98.9, 99.0, 99.1, 98.9],
                &[17.9, 18.1, 18.0, 18.0, 18.1, 17.9],
            ),
            ..Default::default()
        })
        .await
        .expect("late old attempt archived as audit-only without replacing valid result");
    assert_eq!(late_res.measurement_verdict, "late_audit_only");
    assert_ne!(late_res.promotion_verdict, "promoted_champion");

    let st_final = backend
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .unwrap();
    assert!(
        (st_final.best_score.unwrap() - 22.0).abs() < 1e-6,
        "late old attempt must NEVER overwrite valid champion score 22.0"
    );
    let after = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(
        after.measurements_total, counts_after_valid.measurements_total,
        "late old attempt must add 0 candidate measurements"
    );
    assert_eq!(
        after.settled_valid_attempts,
        counts_after_valid.settled_valid_attempts
    );

    write_forensic_case_evidence(
        "R07",
        "R",
        &init.run_id,
        vec![
            "concurrent_prepare_distinct_request_ids_single_active_attempt",
            "late_superseded_attempt_packet_audit_only",
        ],
        &before,
        &after,
        (
            json!({ "active_attempt_id": att_a, "superseded_old_attempt_id": old_att_id }),
            json!({ "race_requests": ["r07-race-req-a", "r07-race-req-b"] }),
            json!({ "late_verdict": late_res.measurement_verdict, "preserved_best_score": st_final.best_score }),
        ),
    );
}

#[tokio::test]
async fn r08_dual_client_disconnect_expiry_takeover_in_flight_adoption_and_zombie_return_block() {
    let ws = temp_dir("r08-ws");
    let st = temp_dir("r08-st");
    let (backend, _eval_calls, init, epoch_alpha, proto_hash) =
        setup_leased_external_run(&st, &ws, "r08-run", "client-alpha").await;

    let seed_code = "def solve(x):\n    return x\n";
    let (seed_frozen, _) = freeze_and_commit_seed_baseline(
        &backend,
        &init.run_id,
        "client-alpha",
        epoch_alpha,
        &proto_hash,
        seed_code,
        15.0,
    )
    .await;

    // `client-alpha` freezes candidate, prepares attempt, and dispatches `kvm-job-alpha-1` (`Running`).
    let cand_code = "def solve(x):\n    return x * 3\n";
    let cand_frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            client_id: Some("client-alpha".to_owned()),
            lease_epoch: Some(epoch_alpha),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), cand_code.to_owned())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "alpha running job".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    let prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            client_id: Some("client-alpha".to_owned()),
            lease_epoch: Some(epoch_alpha),
            evaluation_id: Some("eval-r08-running".to_owned()),
            candidate_id: Some(cand_frozen.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            source_hash: Some(cand_frozen.source_hash.clone()),
            expected_execution_hash: Some(cand_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let running_att_id = prep.attempt.unwrap().attempt_id;
    let _running = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReconcileJob,
            client_id: Some("client-alpha".to_owned()),
            lease_epoch: Some(epoch_alpha),
            attempt_id: Some(running_att_id.clone()),
            job_id: Some("kvm-job-alpha-1".to_owned()),
            job_status: Some(ExternalJobStateArg::Running),
            ..Default::default()
        })
        .await
        .unwrap();
    let before = inspect_real_db_counts(&st, &init.run_id);

    // `client-alpha` disconnects and its lease TTL expires; `client-beta` recovers, claims lease
    // with `adopt_in_flight = true`, advancing `lease_epoch` and adopting `running_att_id`!
    {
        let conn = Connection::open(st.join("brachis.db")).unwrap();
        conn.execute(
            "UPDATE run_control SET lease_expires_at = '2020-01-01T00:00:00+00:00' WHERE run_id = ?1",
            params![init.run_id],
        )
        .unwrap();
    }
    let claim_beta = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            request_id: Some("r08-beta-claim".to_owned()),
            client_id: Some("client-beta".to_owned()),
            ttl_secs: 300,
            force_takeover: false,
            adopt_in_flight: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(claim_beta.lease_granted, Some(true));
    let epoch_beta = claim_beta.lease_epoch.unwrap();
    assert!(epoch_beta > epoch_alpha);
    assert_eq!(claim_beta.adopted_attempt_ids, vec![running_att_id.clone()]);

    // Recovery snapshot for `client-beta` points to `reconcile_external_job` on the existing job (never re-dispatch!).
    let snap_beta = backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            client_id: Some("client-beta".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(snap_beta.in_flight.has_write_lease);
    assert_eq!(snap_beta.next_step.next_action, "reconcile_external_job");

    // If `client-beta` mistakenly calls `prepare_attempt` on `"eval-r08-running"`, it gets back `running_att_id` (no duplicate job!).
    let dup_prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            client_id: Some("client-beta".to_owned()),
            lease_epoch: Some(epoch_beta),
            evaluation_id: Some("eval-r08-running".to_owned()),
            candidate_id: Some(cand_frozen.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            source_hash: Some(cand_frozen.source_hash.clone()),
            expected_execution_hash: Some(cand_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(dup_prep.attempt.unwrap().attempt_id, running_att_id);

    // Zombie `client-alpha` returns and tries to request a ticket, prepare, or settle under `epoch_alpha`:
    // research mutations are rejected, and stale-epoch settlement is archived without mutating live state!
    assert!(
        backend
            .next_task(NextTaskParams {
                run_id: init.run_id.clone(),
                client_id: Some("client-alpha".to_owned()),
                lease_epoch: Some(epoch_alpha),
                ..Default::default()
            })
            .await
            .unwrap_err()
            .to_string()
            .contains("stale_lease_epoch")
    );
    let zombie_commit = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r08-alpha-zombie-commit".to_owned()),
            client_id: Some("client-alpha".to_owned()),
            lease_epoch: Some(epoch_alpha),
            attempt_id: running_att_id.clone(),
            job_id: Some("kvm-job-alpha-1".to_owned()),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(25.0),
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 25.0)]),
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", cand_code)]),
            paired_rounds: make_paired_rounds(
                &cand_frozen.candidate_id,
                &seed_frozen.candidate_id,
                &[24.9, 25.1, 25.0, 25.0, 25.1, 24.9],
                &[14.9, 15.1, 15.0, 15.0, 15.1, 14.9],
            ),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(zombie_commit.measurement_verdict, "late_audit_only");
    assert_ne!(zombie_commit.promotion_verdict, "promoted_champion");
    assert!(
        zombie_commit
            .reject_or_hold_reasons
            .iter()
            .any(|r| r.contains("stale_lease_epoch"))
    );

    // Active holder `client-beta` (`epoch_beta`) settles `running_att_id` cleanly!
    let beta_commit = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r08-beta-valid-commit".to_owned()),
            client_id: Some("client-beta".to_owned()),
            lease_epoch: Some(epoch_beta),
            attempt_id: running_att_id.clone(),
            job_id: Some("kvm-job-alpha-1".to_owned()),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash,
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(25.0),
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 25.0)]),
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(cand_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![ops_manifest_entry("main.py", cand_code)]),
            baseline_runtime_hash: Some(seed_frozen.expected_execution_hash.clone()),
            baseline_runtime_entries: Some(vec![ops_manifest_entry("main.py", seed_code)]),
            paired_rounds: make_paired_rounds(
                &cand_frozen.candidate_id,
                &seed_frozen.candidate_id,
                &[24.9, 25.1, 25.0, 25.0, 25.1, 24.9],
                &[14.9, 15.1, 15.0, 15.0, 15.1, 14.9],
            ),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(beta_commit.promotion_verdict, "promoted_champion");

    // Verify `attempt_lease_adopted` event is recorded in `brachis_events_since`.
    let evs = backend
        .events_since(EventsSinceParams {
            run_id: init.run_id.clone(),
            after_event_seq: 0,
            limit: 100,
            include_payload: true,
        })
        .await
        .unwrap();
    assert!(
        evs.events
            .iter()
            .any(|e| e.event_type == "attempt_lease_adopted"
                && e.object_id.as_deref() == Some(running_att_id.as_str())),
        "run_events must record attempt_lease_adopted for {running_att_id}"
    );

    let after = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(after.settled_valid_attempts, 2); // 1 seed + 1 adopted running attempt

    write_forensic_case_evidence(
        "R08",
        "R",
        &init.run_id,
        vec![
            "alpha_lease_expired",
            "beta_claim_with_adopt_in_flight",
            "duplicate_prepare_returns_existing_attempt",
            "alpha_zombie_stale_epoch_blocked_and_archived",
        ],
        &before,
        &after,
        (
            json!({ "adopted_attempt_id": running_att_id, "epoch_alpha": epoch_alpha, "epoch_beta": epoch_beta }),
            json!({ "active_owner": "client-beta" }),
            json!({ "zombie_verdict": zombie_commit.measurement_verdict, "beta_verdict": beta_commit.promotion_verdict }),
        ),
    );
}
