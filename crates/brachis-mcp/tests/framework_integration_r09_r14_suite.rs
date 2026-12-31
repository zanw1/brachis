//! `Plan 03 Section 5.2` Framework Integration & Fault-Injection Regression Suite (`R09`–`R14`).
//!
//! Covers:
//! - `R09`: 20 unrelated insights + suspect false champion + pending trial -> isolate suspect first, then resume trial & retrieve `b0` mechanism failure + pinned revision consistency
//! - `R10`: Fixed search space initialization -> >=2 post-warmup `model_guided` suggestions (`multivariate_tpe` & `--features gp-ego`), crash replay, manual param override rebind, zero NULL-score training contamination
//! - `R11`: External paired rounds rejecting mixed baseline & duplicate round_index, then settling valid rounds once with 0 internal evaluations
//! - `R12`: Post-export `confirm_invalidated` revokes `export_receipts`, preserves spend & disk files, idempotent across restart (0 LLM/solver calls), PLUS read-only 15-Puzzle historical DB backup rollback (`01a2c22f` -> `01a2c1eb`, preserving `01a2c232`)
//! - `R13`: Headless exhaustion of last authorized trial + budget stop -> drain existing facts only, 0 new tickets/trials across restart
//! - `R14`: Multi-source usage deduplication, conflict detection, simultaneous `actual`/`estimated`/`list`/`zero`/`unknown` & failed-attempt spend accounting

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use brachis_core::eval::manifest::sha256_hex;
use brachis_core::model::{EvalReport, EvalTier, Proposal, SandboxHandle};
use brachis_core::storage::list_export_receipts;
use brachis_core::traits::EvalPipeline;
use brachis_mcp::backend::{McpBackend, engine::EngineMcpBackend};
use brachis_mcp::types::*;
use common::{inspect_real_db_counts, temp_dir, write_forensic_case_evidence};
use rusqlite::{Connection, OpenFlags, backup::Backup};
use serde_json::json;

struct ZeroSolverTripwire(Arc<AtomicUsize>);

#[async_trait]
impl EvalPipeline for ZeroSolverTripwire {
    async fn evaluate(
        &self,
        _proposal: &Proposal,
        _sandbox: &SandboxHandle,
        _tier: EvalTier,
    ) -> brachis_core::error::Result<EvalReport> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err(brachis_core::BrachisError::InvalidState(
            "TRIPWIRE: internal solver must never run on external runs".to_owned(),
        ))
    }
}

fn protocol_spec_for(tag: &str) -> ProtocolContractDto {
    ProtocolContractDto {
        contract_version: 1,
        dataset_splits: BTreeMap::from([("dev".to_owned(), format!("sha256:{}", "c".repeat(64)))]),
        environment_id: format!("kvm-x86_64-{tag}"),
        timing_config: BTreeMap::from([
            ("warmup".to_owned(), json!(1)),
            ("rounds".to_owned(), json!(6)),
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

fn manifest_item(rel_path: &str, content: &str) -> ExternalManifestEntryDto {
    ExternalManifestEntryDto {
        relative_path: rel_path.to_owned(),
        file_kind: Some("file".to_owned()),
        executable: Some(json!(0)),
        byte_len: content.len() as u64,
        sha256: sha256_hex(content.as_bytes()),
    }
}

fn paired_rounds_six(
    cand_id: &str,
    base_id: &str,
    cand_vals: [f64; 6],
    base_vals: [f64; 6],
) -> Vec<PairedRoundSampleDto> {
    cand_vals
        .into_iter()
        .zip(base_vals)
        .enumerate()
        .map(|(i, (c, b))| PairedRoundSampleDto {
            round_index: i as u32,
            candidate_id: Some(cand_id.to_owned()),
            baseline_id: Some(base_id.to_owned()),
            candidate_value: c,
            baseline_value: Some(b),
            null_value: Some(0.02),
            invocation_id: Some(format!("inv_{cand_id}_{i}")),
            warmup: false,
        })
        .collect()
}

async fn init_leased_external(
    st: &Path,
    ws: &Path,
    slug: &str,
    max_trials: Option<u64>,
) -> (
    EngineMcpBackend,
    Arc<AtomicUsize>,
    RunInitOutput,
    u64,
    String,
) {
    let tripwire = Arc::new(AtomicUsize::new(0));
    let backend = EngineMcpBackend::new(st)
        .with_evaluator(Arc::new(ZeroSolverTripwire(Arc::clone(&tripwire))));
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some(slug.to_owned()),
            preset: Some(PresetArg::Adaptive),
            feature_dimensions: vec!["complexity".to_owned()],
            execution_mode: Some(ExecutionModeArg::External),
            external_run_id: Some(format!("ops-{slug}")),
            competition_id: Some(format!("comp-{slug}")),
            protocol_spec: Some(protocol_spec_for(slug)),
            paired_interleaved_eval: Some(true),
            paired_abba_repeats: Some(3),
            disable_novelty_gate: Some(true),
            max_authorized_trials: max_trials,
            ..Default::default()
        })
        .await
        .unwrap();
    let proto_hash = init.protocol_hash.clone().unwrap();
    let lease = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ClaimLease,
            client_id: Some("ops-controller".to_owned()),
            ttl_secs: 300,
            ..Default::default()
        })
        .await
        .unwrap();
    let epoch = lease.lease_epoch.unwrap();
    (backend, tripwire, init, epoch, proto_hash)
}

async fn commit_external_candidate(
    backend: &EngineMcpBackend,
    run_id: &str,
    epoch: u64,
    proto_hash: &str,
    parent_id: Option<&str>,
    trial_id: Option<u64>,
    payload: (&str, [f64; 6], Option<[f64; 6]>),
) -> (FreezeProposalOutput, CommitExternalResultOutput) {
    let (code, cand_samples, base_samples_opt) = payload;
    let mean_score = cand_samples.iter().sum::<f64>() / 6.0;
    let frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: run_id.to_owned(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            tpe_trial_id: trial_id,
            parent_id: parent_id.map(str::to_owned),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), code.to_owned())]),
            protocol_hash: Some(proto_hash.to_owned()),
            hypothesis: format!("external candidate score={mean_score:.3}"),
            is_seed: parent_id.is_none(),
            ..Default::default()
        })
        .await
        .unwrap();
    let prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: run_id.to_owned(),
            operation: ReviewOperationArg::PrepareAttempt,
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            candidate_id: Some(frozen.candidate_id.clone()),
            baseline_id: parent_id.map(str::to_owned),
            trial_id,
            source_hash: Some(frozen.source_hash.clone()),
            expected_execution_hash: Some(frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.to_owned()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let att_id = prep.attempt.unwrap().attempt_id;
    let paired_rounds = match (parent_id, base_samples_opt) {
        (Some(bid), Some(bs)) => paired_rounds_six(&frozen.candidate_id, bid, cand_samples, bs),
        _ => Vec::new(),
    };
    let baseline_entries = match parent_id {
        Some(pid) => {
            let (_, p_code) = backend
                .read_resource(&format!("brachis://runs/{run_id}/programs/{pid}/source"))
                .await
                .unwrap();
            let entry = manifest_item("main.py", &p_code);
            let b_hash = brachis_core::eval::manifest::ArtifactManifest::from_in_memory_files(
                &BTreeMap::from([("main.py".to_owned(), p_code)]),
                "",
                Some("main.py"),
            )
            .unwrap()
            .manifest_hash;
            Some((b_hash, vec![entry]))
        }
        None => None,
    };
    let committed = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: run_id.to_owned(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_id,
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.to_owned(),
            baseline_id: parent_id.map(str::to_owned),
            primary_score: Some(mean_score),
            score_unit: Some("score".to_owned()),
            scalar_scores: BTreeMap::from([
                ("combined_score".to_owned(), mean_score),
                ("complexity".to_owned(), code.len() as f64),
            ]),
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![manifest_item("main.py", code)]),
            baseline_runtime_hash: baseline_entries.as_ref().map(|(h, _)| h.clone()),
            baseline_runtime_entries: baseline_entries.map(|(_, es)| es),
            paired_rounds,
            candidate_samples: if parent_id.is_none() {
                cand_samples.to_vec()
            } else {
                Vec::new()
            },
            ..Default::default()
        })
        .await
        .unwrap();
    (frozen, committed)
}

#[tokio::test]
async fn r09_twenty_insights_false_champion_isolated_first_then_pending_trial_and_b0_mechanism_recall()
 {
    let ws = temp_dir("r09-ws");
    let st = temp_dir("r09-st");
    let (backend, _tripwire, init, epoch, proto_hash) =
        init_leased_external(&st, &ws, "r09-run", None).await;

    let seed_code = concat!(
        "# EVOLVE-PARAM(name=\"t0_max_md\", type=int, low=16, high=28)\n",
        "_T0_MD = 20\n",
        "def solve(board):\n    return _T0_MD\n"
    );
    let (true_base, _) = commit_external_candidate(
        &backend,
        &init.run_id,
        epoch,
        &proto_hash,
        None,
        None,
        (seed_code, [30.40, 30.42, 30.41, 30.40, 30.41, 30.41], None),
    )
    .await;

    // Record historical `b0` parent tuple cache regression (+4.15 ms dev slowdown despite -26% lookups).
    let _b0_dead_end = backend
        .record_insight(RecordInsightParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            paradigm: Some("b0_parent_tuple_register_cache".to_owned()),
            status: Some(ParadigmStatusArg::Refuted),
            hypothesis: Some("wide tuple enqueue parent cache cuts table lookups by 26%".to_owned()),
            failure_reason: Some(
                "b0 wide tuple copy on every enqueue regressed dev by +4.15 ms despite 26% fewer lookups"
                    .to_owned(),
            ),
            avoid_patterns: vec!["enqueue wide tuple parent_tuple_register_cache".to_owned()],
            ..Default::default()
        })
        .await
        .unwrap();

    // Write 20 newer unrelated insights so brief tail truncation would bury `b0`.
    for idx in 0..20 {
        let _noise = backend
            .record_insight(RecordInsightParams {
                run_id: init.run_id.clone(),
                client_id: Some("ops-controller".to_owned()),
                lease_epoch: Some(epoch),
                summary: Some(format!("unrelated bucket queue note #{idx}")),
                recommendations: vec![format!("unrelated micro-note {idx}")],
                ..Default::default()
            })
            .await
            .unwrap();
    }

    // Commit a false champion (`30.66`) and suggest a pending `Trial 0`.
    let false_code = concat!(
        "# EVOLVE-PARAM(name=\"t0_max_md\", type=int, low=16, high=28)\n",
        "_T0_MD = 21\n",
        "def solve(board):\n    return _T0_MD  # false root fallback\n"
    );
    let (false_champ, false_rec) = commit_external_candidate(
        &backend,
        &init.run_id,
        epoch,
        &proto_hash,
        Some(&true_base.candidate_id),
        None,
        (
            false_code,
            [30.66, 30.67, 30.66, 30.65, 30.67, 30.66],
            Some([30.40, 30.42, 30.41, 30.40, 30.41, 30.41]),
        ),
    )
    .await;
    assert_eq!(false_rec.promotion_verdict, "promoted_champion");

    let pending_trial = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            candidate_id: Some(true_base.candidate_id.clone()),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            ..Default::default()
        })
        .await
        .unwrap();
    let before = inspect_real_db_counts(&st, &init.run_id);

    // Flag `false_champ` as `suspect` before restart/compaction!
    let _marked_suspect = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReviewMeasurement,
            candidate_id: Some(false_champ.candidate_id.clone()),
            action: Some(ReviewActionArg::MarkSuspect),
            reason: Some("root workspace fallback suspect".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    drop(backend);

    // Fresh recovery backend:
    let recovered_backend = EngineMcpBackend::new(&st);
    let snap1 = recovered_backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            mechanism_query: Some("parent_tuple_register_cache".to_owned()),
            page_limit: 5,
            ..Default::default()
        })
        .await
        .unwrap();
    // 1) Must prescribe `review_suspect_measurement` FIRST, before applying pending trial!
    assert_eq!(snap1.next_step.next_action, "review_suspect_measurement");
    assert_eq!(
        snap1.next_step.target_object_id.as_deref(),
        Some(false_champ.candidate_id.as_str())
    );
    // 2) Must retrieve `b0` `+4.15 ms` mechanism failure despite 20 newer unrelated insights!
    assert!(
        snap1
            .judgment
            .matched_failures
            .iter()
            .any(|m| m.summary.contains("+4.15 ms")
                || m.object_id.contains("b0")
                || m.paradigm.as_deref() == Some("b0_parent_tuple_register_cache")),
        "must retrieve b0 +4.15 ms mechanism failure: {:?}",
        snap1.judgment.matched_failures
    );
    let pinned_rev = snap1.cursors.pinned_revision;

    // 3) Confirm invalidation of `false_champ` -> advances revision, so paginated read with old `pinned_rev` rejects mixed-version splicing (`Section 4.2`)!
    let inv_out = recovered_backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReviewMeasurement,
            candidate_id: Some(false_champ.candidate_id.clone()),
            action: Some(ReviewActionArg::ConfirmInvalidated),
            reason: Some("confirmed root fallback false champion".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        inv_out.restored_champion_id.as_deref(),
        Some(true_base.candidate_id.as_str())
    );

    let stale_page_err = recovered_backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            insight_offset: 5,
            expected_snapshot_revision: Some(pinned_rev),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(
        stale_page_err
            .to_string()
            .contains("snapshot_revision_changed")
    );

    // 4) Fresh recovery snapshot now returns to `apply_trial` targeting `pending_trial.trial_id` with `true_base` as champion!
    let snap2 = recovered_backend
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(snap2.next_step.next_action, "apply_trial");
    assert_eq!(
        snap2.next_step.target_object_id,
        Some(format!("trial_{}", pending_trial.trial_id))
    );
    assert_eq!(
        snap2.judgment.verified_champion_id.as_deref(),
        Some(true_base.candidate_id.as_str())
    );

    let after = inspect_real_db_counts(&st, &init.run_id);
    write_forensic_case_evidence(
        "R09",
        "R",
        &init.run_id,
        vec![
            "20_unrelated_insights_flood",
            "suspect_champion_prioritized_over_pending_trial",
            "pinned_snapshot_revision_guard",
            "post_invalidation_resumes_pending_trial",
        ],
        &before,
        &after,
        (
            json!({ "false_champion_id": false_champ.candidate_id, "restored_champion_id": true_base.candidate_id, "pending_trial_id": pending_trial.trial_id }),
            json!({ "mechanism_query": "parent_tuple_register_cache" }),
            json!({ "first_action": snap1.next_step.next_action, "second_action": snap2.next_step.next_action }),
        ),
    );
}

#[tokio::test]
async fn r10_real_post_warmup_tpe_and_gp_ego_crash_replay_manual_override_and_null_score_exclusion()
{
    let ws = temp_dir("r10-ws");
    let st = temp_dir("r10-st");
    let (backend, tripwire, init, epoch, proto_hash) =
        init_leased_external(&st, &ws, "r10-tuner", None).await;

    let render_code = |bw: i64, nb: i64, dc: i64| -> String {
        format!(
            "# EVOLVE-PARAM(name=\"beam_w\", type=int, low=10, high=30)\nBEAM_W = {bw}\n# EVOLVE-PARAM(name=\"node_budget\", type=int, low=10000, high=30000)\nNODE_BUDGET = {nb}\n# EVOLVE-PARAM(name=\"depth_cap\", type=int, low=8, high=20)\nDEPTH_CAP = {dc}\ndef solve(x):\n    return x + BEAM_W + DEPTH_CAP\n"
        )
    };
    let base_scores = [20.0, 20.1, 19.9, 20.0, 20.1, 19.9];
    let (seed_frozen, _) = commit_external_candidate(
        &backend,
        &init.run_id,
        epoch,
        &proto_hash,
        None,
        None,
        (&render_code(16, 20000, 12), base_scores, None),
    )
    .await;
    let before = inspect_real_db_counts(&st, &init.run_id);

    // 1. Run 3 warmup trials (`n_startup_trials = 3`) -> `sampling_phase == "sobol_warmup"`.
    for step in 0..3 {
        let sug = backend
            .tpe_suggest(TpeSuggestParams {
                run_id: init.run_id.clone(),
                candidate_id: Some(seed_frozen.candidate_id.clone()),
                algorithm: Some("multivariate_tpe".to_owned()),
                request_id: Some(format!("r10-warmup-{step}")),
                client_id: Some("ops-controller".to_owned()),
                lease_epoch: Some(epoch),
                protocol_hash: Some(proto_hash.clone()),
                baseline_id: Some(seed_frozen.candidate_id.clone()),
                dataset_version: Some("dev-split-sha1".to_owned()),
                n_startup_trials: Some(3),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(sug.resolved_algorithm.as_deref(), Some("multivariate_tpe"));
        assert_eq!(sug.sampling_phase.as_deref(), Some("sobol_warmup"));
        assert_eq!(sug.valid_observations, Some(step));

        let bw = sug.params["beam_w"].as_i64().unwrap();
        let nb = sug.params["node_budget"].as_i64().unwrap();
        let dc = sug.params["depth_cap"].as_i64().unwrap();
        let sc = 21.0 + (bw as f64) * 0.05 + (dc as f64) * 0.02;
        let _ = commit_external_candidate(
            &backend,
            &init.run_id,
            epoch,
            &proto_hash,
            Some(&seed_frozen.candidate_id),
            Some(sug.trial_id),
            (
                &render_code(bw, nb, dc),
                [sc, sc + 0.02, sc - 0.02, sc, sc + 0.01, sc - 0.01],
                Some(base_scores),
            ),
        )
        .await;
    }

    // 2. Inject a failed external execution (NULL score) on Trial 3 -> MUST NOT increase `valid_observations`!
    let failed_sug = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            algorithm: Some("multivariate_tpe".to_owned()),
            request_id: Some("r10-failed-trial".to_owned()),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            protocol_hash: Some(proto_hash.clone()),
            n_startup_trials: Some(3),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(failed_sug.sampling_phase.as_deref(), Some("model_guided"));
    assert_eq!(failed_sug.valid_observations, Some(3));
    let fb = failed_sug.params["beam_w"].as_i64().unwrap();
    let fn_b = failed_sug.params["node_budget"].as_i64().unwrap();
    let fd = failed_sug.params["depth_cap"].as_i64().unwrap();
    let failed_code = render_code(fb, fn_b, fd);
    let failed_frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            tpe_trial_id: Some(failed_sug.trial_id),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), failed_code.clone())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "trial that times out remotely".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    let failed_prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            candidate_id: Some(failed_frozen.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            trial_id: Some(failed_sug.trial_id),
            source_hash: Some(failed_frozen.source_hash.clone()),
            expected_execution_hash: Some(failed_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let _failed_commit = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: failed_prep.attempt.unwrap().attempt_id,
            job_status: ExternalJobStateArg::TimedOut,
            protocol_hash: proto_hash.clone(),
            error_message: Some("remote solver timeout".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();

    // 3. Two verified post-warmup `model_guided` suggestions + crash-after-sample idempotent replay!
    let mg_one = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            algorithm: Some("multivariate_tpe".to_owned()),
            request_id: Some("r10-mg-crash-replay".to_owned()),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            protocol_hash: Some(proto_hash.clone()),
            n_startup_trials: Some(3),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(mg_one.sampling_phase.as_deref(), Some("model_guided"));
    assert_eq!(
        mg_one.valid_observations,
        Some(3),
        "timed-out NULL-score trial must NOT enter surrogate training count"
    );

    // Simulate crash right after sampling: reopen fresh backend and replay `"r10-mg-crash-replay"`!
    let restarted = EngineMcpBackend::new(&st);
    let mg_one_replay = restarted
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            algorithm: Some("multivariate_tpe".to_owned()),
            request_id: Some("r10-mg-crash-replay".to_owned()),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            protocol_hash: Some(proto_hash.clone()),
            n_startup_trials: Some(3),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(mg_one_replay.idempotent_replay);
    assert_eq!(mg_one_replay.trial_id, mg_one.trial_id);
    assert_eq!(mg_one_replay.params, mg_one.params);

    // 4. Manual parameter edit on `mg_one`: change `beam_w` away from `mg_one.params["beam_w"]`!
    let sug_bw = mg_one.params["beam_w"].as_i64().unwrap();
    let manual_bw = if sug_bw < 28 { sug_bw + 1 } else { sug_bw - 1 };
    let nb1 = mg_one.params["node_budget"].as_i64().unwrap();
    let dc1 = mg_one.params["depth_cap"].as_i64().unwrap();
    let rebound_frozen = restarted
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            tpe_trial_id: Some(mg_one.trial_id),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([(
                "main.py".to_owned(),
                render_code(manual_bw, nb1, dc1),
            )]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "manual beam_w adjustment".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(rebound_frozen.tpe_param_rebound);
    assert_eq!(
        rebound_frozen.closed_original_trial_id,
        Some(mg_one.trial_id)
    );
    let rebound_tid = rebound_frozen.resolved_tpe_trial_id.unwrap();
    assert_ne!(rebound_tid, mg_one.trial_id);

    // Settle the rebound trial (`valid_observations` advances from 3 -> 4).
    let prep_rebound = restarted
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            candidate_id: Some(rebound_frozen.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            trial_id: Some(rebound_tid),
            source_hash: Some(rebound_frozen.source_hash.clone()),
            expected_execution_hash: Some(rebound_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let _ = restarted
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: prep_rebound.attempt.unwrap().attempt_id,
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(24.5),
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 24.5)]),
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(rebound_frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![manifest_item(
                "main.py",
                &render_code(manual_bw, nb1, dc1),
            )]),
            baseline_runtime_hash: Some(seed_frozen.expected_execution_hash.clone()),
            baseline_runtime_entries: Some(vec![manifest_item(
                "main.py",
                &render_code(16, 20000, 12),
            )]),
            paired_rounds: paired_rounds_six(
                &rebound_frozen.candidate_id,
                &seed_frozen.candidate_id,
                [24.4, 24.6, 24.5, 24.5, 24.6, 24.4],
                base_scores,
            ),
            ..Default::default()
        })
        .await
        .unwrap();

    // Second post-warmup `model_guided` suggestion (`valid_observations == 4`)!
    let next_algo = if cfg!(feature = "gp-ego") {
        "gp-ego"
    } else {
        "multivariate_tpe"
    };
    let mg_two = restarted
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            algorithm: Some(next_algo.to_owned()),
            request_id: Some("r10-mg-second".to_owned()),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            protocol_hash: Some(proto_hash.clone()),
            n_startup_trials: Some(3),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(mg_two.sampling_phase.as_deref(), Some("model_guided"));
    assert_eq!(mg_two.valid_observations, Some(4));
    #[cfg(feature = "gp-ego")]
    assert_eq!(mg_two.resolved_algorithm.as_deref(), Some("gp_ego"));
    #[cfg(not(feature = "gp-ego"))]
    assert_eq!(
        mg_two.resolved_algorithm.as_deref(),
        Some("multivariate_tpe")
    );
    assert_eq!(tripwire.load(Ordering::SeqCst), 0);

    let after = inspect_real_db_counts(&st, &init.run_id);
    write_forensic_case_evidence(
        "R10",
        "R",
        &init.run_id,
        vec![
            "3_sobol_warmup_trials",
            "timed_out_null_score_excluded_from_observations",
            "crash_after_sample_idempotent_replay",
            "manual_override_closed_orig_and_rebound",
            "post_warmup_model_guided_verified",
        ],
        &before,
        &after,
        (
            json!({ "closed_original_trial_id": mg_one.trial_id, "rebound_trial_id": rebound_tid, "second_model_guided_trial_id": mg_two.trial_id }),
            json!({ "requested_algorithm": next_algo, "n_startup_trials": 3 }),
            json!({ "resolved_algorithm": mg_two.resolved_algorithm, "sampling_phase": mg_two.sampling_phase, "valid_observations": mg_two.valid_observations }),
        ),
    );
}

#[tokio::test]
async fn r11_external_pairing_rejects_mixed_baseline_and_duplicate_rounds_then_judges_valid_once() {
    let ws = temp_dir("r11-ws");
    let st = temp_dir("r11-st");
    let (backend, tripwire, init, epoch, proto_hash) =
        init_leased_external(&st, &ws, "r11-pairing", None).await;

    let seed_code = "def solve(x):\n    return x\n";
    let (seed_a, _) = commit_external_candidate(
        &backend,
        &init.run_id,
        epoch,
        &proto_hash,
        None,
        None,
        (seed_code, [15.0, 15.1, 14.9, 15.0, 15.1, 14.9], None),
    )
    .await;

    let cand_code = "def solve(x):\n    return x + 7\n";
    let frozen = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            parent_id: Some(seed_a.candidate_id.clone()),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), cand_code.to_owned())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "paired validation candidate".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    let prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            candidate_id: Some(frozen.candidate_id.clone()),
            baseline_id: Some(seed_a.candidate_id.clone()),
            source_hash: Some(frozen.source_hash.clone()),
            expected_execution_hash: Some(frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let att_id = prep.attempt.unwrap().attempt_id;
    let before = inspect_real_db_counts(&st, &init.run_id);

    // 1. Mixed foreign `baseline_id` on round 3 -> held without promotion with `paired_round_baseline_mismatch`!
    let mut mixed_rounds = paired_rounds_six(
        &frozen.candidate_id,
        &seed_a.candidate_id,
        [20.0, 20.1, 19.9, 20.0, 20.2, 19.8],
        [15.0, 15.1, 14.9, 15.0, 15.1, 14.9],
    );
    mixed_rounds[3].baseline_id = Some(uuid::Uuid::now_v7().to_string());
    let mixed_res = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r11-mixed-baseline".to_owned()),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_id.clone(),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_a.candidate_id.clone()),
            primary_score: Some(20.0),
            candidate_runtime_hash: Some(frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![manifest_item("main.py", cand_code)]),
            baseline_runtime_hash: Some(seed_a.expected_execution_hash.clone()),
            baseline_runtime_entries: Some(vec![manifest_item("main.py", seed_code)]),
            paired_rounds: mixed_rounds,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(mixed_res.measurement_verdict, "evidence_pending");
    assert!(
        mixed_res
            .reject_or_hold_reasons
            .iter()
            .any(|r| r.contains("paired_round_baseline_mismatch"))
    );

    // 2. Duplicate `round_index = 1` -> held without promotion with `duplicate_paired_round`!
    let mut dup_rounds = paired_rounds_six(
        &frozen.candidate_id,
        &seed_a.candidate_id,
        [20.0, 20.1, 19.9, 20.0, 20.2, 19.8],
        [15.0, 15.1, 14.9, 15.0, 15.1, 14.9],
    );
    dup_rounds[4].round_index = 1;
    let dup_res = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r11-dup-round".to_owned()),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_id.clone(),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash.clone(),
            baseline_id: Some(seed_a.candidate_id.clone()),
            primary_score: Some(20.0),
            candidate_runtime_hash: Some(frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![manifest_item("main.py", cand_code)]),
            baseline_runtime_hash: Some(seed_a.expected_execution_hash.clone()),
            baseline_runtime_entries: Some(vec![manifest_item("main.py", seed_code)]),
            paired_rounds: dup_rounds,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(dup_res.measurement_verdict, "evidence_pending");
    assert!(
        dup_res
            .reject_or_hold_reasons
            .iter()
            .any(|r| r.contains("duplicate_paired_round"))
    );

    // 3. Clean paired rounds -> judged ONCE, 0 internal solver calls!
    let clean = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            request_id: Some("r11-clean-rounds".to_owned()),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att_id.clone(),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash,
            baseline_id: Some(seed_a.candidate_id.clone()),
            primary_score: Some(20.0),
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 20.0)]),
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(frozen.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![manifest_item("main.py", cand_code)]),
            baseline_runtime_hash: Some(seed_a.expected_execution_hash.clone()),
            baseline_runtime_entries: Some(vec![manifest_item("main.py", seed_code)]),
            paired_rounds: paired_rounds_six(
                &frozen.candidate_id,
                &seed_a.candidate_id,
                [20.0, 20.1, 19.9, 20.0, 20.2, 19.8],
                [15.0, 15.1, 14.9, 15.0, 15.1, 14.9],
            ),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(clean.measurement_verdict, "committed");
    assert_eq!(clean.promotion_verdict, "promoted_champion");
    assert_eq!(tripwire.load(Ordering::SeqCst), 0);

    let after = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(after.measurements_total, before.measurements_total + 1);

    write_forensic_case_evidence(
        "R11",
        "R",
        &init.run_id,
        vec![
            "mixed_foreign_baseline_rejected",
            "duplicate_round_index_rejected",
            "clean_paired_rounds_judged_once",
        ],
        &before,
        &after,
        (
            json!({ "attempt_id": att_id, "candidate_id": frozen.candidate_id }),
            json!({ "rounds": 6 }),
            json!({ "promotion_verdict": clean.promotion_verdict, "internal_solver_calls": 0 }),
        ),
    );
}

#[tokio::test]
async fn r12_export_receipt_invalidation_spend_preservation_and_readonly_15puzzle_backup_rollback()
{
    // --- Part A: External champion export invalidation + spend preservation + restart replay ---
    let ws = temp_dir("r12-ws");
    let st = temp_dir("r12-st");
    let export_dir = st.join("r12-export").join("bundle");
    let (backend, tripwire, init, epoch, proto_hash) =
        init_leased_external(&st, &ws, "r12-invalidation", None).await;

    let base_code = "def solve(x):\n    return x + 1\n";
    let (true_base, _) = commit_external_candidate(
        &backend,
        &init.run_id,
        epoch,
        &proto_hash,
        None,
        None,
        (base_code, [28.4, 28.5, 28.4, 28.4, 28.5, 28.4], None),
    )
    .await;

    let bad_code = "def solve(x):\n    return x + 99  # leaky split measurement\n";
    let (bad_champ, bad_rec) = commit_external_candidate(
        &backend,
        &init.run_id,
        epoch,
        &proto_hash,
        Some(&true_base.candidate_id),
        None,
        (
            bad_code,
            [31.0, 31.1, 30.9, 31.0, 31.1, 30.9],
            Some([28.4, 28.5, 28.4, 28.4, 28.5, 28.4]),
        ),
    )
    .await;
    assert_eq!(bad_rec.promotion_verdict, "promoted_champion");

    // Record $1.25 spend associated with `bad_champ`.
    let _usage = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "r12-bad-champ-spend".to_owned(),
            source: "antigravity_agent".to_owned(),
            candidate_id: Some(bad_champ.candidate_id.clone()),
            actual_cost_usd: Some(1.25),
            cost_basis: Some(CostBasisArg::Actual),
            total_tokens: Some(42_000),
            ..Default::default()
        })
        .await
        .unwrap();

    // Export `verified_deployment` for `bad_champ`.
    let exported = backend
        .export_champion(ExportChampionParams {
            run_id: init.run_id.clone(),
            target_dir: Some(export_dir.to_string_lossy().into_owned()),
            export_kind: Some(ExportKindArg::VerifiedDeployment),
            require_isolated_target_dir: true,
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            ..Default::default()
        })
        .await
        .expect("verified_deployment export");
    assert_eq!(exported.candidate_id, bad_champ.candidate_id);
    let exp_rec_id = exported
        .export_receipt_id
        .clone()
        .expect("export_receipt_id");
    assert_eq!(exported.receipt_status.as_deref(), Some("valid"));
    let before = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(before.valid_export_receipts, 1);

    // Invalidate `bad_champ` -> restores `true_base`, revokes `exp_rec_id`, preserves $1.25 spend & disk audit files!
    let inv1 = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReviewMeasurement,
            request_id: Some("r12-inv-req".to_owned()),
            candidate_id: Some(bad_champ.candidate_id.clone()),
            action: Some(ReviewActionArg::ConfirmInvalidated),
            reason: Some("post-hoc measurement leak audit".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        inv1.restored_champion_id.as_deref(),
        Some(true_base.candidate_id.as_str())
    );
    assert_eq!(
        inv1.invalidated_export_receipt_ids,
        vec![exp_rec_id.clone()]
    );
    assert!(
        export_dir.join("main.py").is_file(),
        "exported audit artifact on disk must NOT be deleted when receipt is revoked"
    );
    {
        let conn = Connection::open(st.join("brachis.db")).unwrap();
        let rows =
            list_export_receipts(&conn, &brachis_core::model::RunId(init.run_id.clone())).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].status, "invalidated");
    }

    // Restart engine and repeat invalidation -> 0 LLM calls, 0 solver calls, spend preserved!
    drop(backend);
    let backend_restarted = EngineMcpBackend::new(&st)
        .with_evaluator(Arc::new(ZeroSolverTripwire(Arc::clone(&tripwire))));
    let inv2 = backend_restarted
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::ReviewMeasurement,
            request_id: Some("r12-inv-req-after-restart".to_owned()),
            candidate_id: Some(bad_champ.candidate_id.clone()),
            action: Some(ReviewActionArg::ConfirmInvalidated),
            reason: Some("repeat invalidation after restart".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        inv2.restored_champion_id.as_deref(),
        Some(true_base.candidate_id.as_str())
    );
    let snap = backend_restarted
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!((snap.resources.usage.known_total_cost_usd - 1.25).abs() < 1e-9);
    assert_eq!(tripwire.load(Ordering::SeqCst), 0);

    // --- Part B: Read-only online backup of real historical 15-Puzzle DB (`Section 5.3`) ---
    let historical_db = std::env::var_os("EVOLVE_HISTORICAL_PUZZLE_DB");
    let mut puzzle15_verified = false;
    if let Some(hist_db) = historical_db
        .as_deref()
        .map(Path::new)
        .filter(|p| p.is_file())
    {
        let orig_sha_before = sha256_hex(&fs::read(hist_db).unwrap());
        let backup_st = temp_dir("r12-puzzle15-backup");
        let dst_db_path = backup_st.join("brachis.db");
        {
            let src_conn =
                Connection::open_with_flags(hist_db, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
            let mut dst_conn = Connection::open(&dst_db_path).unwrap();
            let bkp = Backup::new(&src_conn, &mut dst_conn).unwrap();
            bkp.run_to_completion(128, Duration::from_millis(0), None)
                .unwrap();
        }
        let hist_backend = EngineMcpBackend::new(&backup_st)
            .with_evaluator(Arc::new(ZeroSolverTripwire(Arc::clone(&tripwire))));
        let p15_inv = hist_backend
            .review_measurement(ReviewMeasurementParams {
                run_id: "puzzle15-mcp-breakthrough".to_owned(),
                operation: ReviewOperationArg::ReviewMeasurement,
                candidate_id: Some("01a2c22f-613d-77d9-a5dd-ffb15eaa1523".to_owned()),
                action: Some(ReviewActionArg::ConfirmInvalidated),
                reason: Some("historical 15-puzzle root fallback false champion".to_owned()),
                ..Default::default()
            })
            .await
            .expect("invalidate 01a2c22f on legacy 15-puzzle backup");
        assert_eq!(
            p15_inv.restored_champion_id.as_deref(),
            Some("01a2c1eb-2ae2-7268-9ccf-e53922a9816e")
        );
        assert!((p15_inv.restored_best_score.unwrap() - 30.407678).abs() < 1e-5);

        let archived = hist_backend
            .search_archive(SearchArchiveParams {
                run_id: "puzzle15-mcp-breakthrough".to_owned(),
                island_id: None,
                status: None,
                accepted_only: None,
                min_score: None,
                text_contains: None,
                limit: 50,
                offset: 0,
            })
            .await
            .expect("search legacy 15-puzzle archive");
        let preserved = archived
            .items
            .into_iter()
            .find(|p| p.id == "01a2c232-3e2d-7102-bb7a-1cdc8703cefe")
            .expect("valid descendant/sibling 01a2c232 preserved");
        assert!(
            (preserved.metrics["combined_score"] - 28.849904).abs() < 1e-5,
            "01a2c232 score 28.849904 must remain intact"
        );
        let orig_sha_after = sha256_hex(&fs::read(hist_db).unwrap());
        assert_eq!(
            orig_sha_before, orig_sha_after,
            "original historical 15-Puzzle brachis.db MUST NOT be modified"
        );
        puzzle15_verified = true;
    }

    let after = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(after.valid_export_receipts, 0);
    assert_eq!(after.invalidated_export_receipts, 1);

    write_forensic_case_evidence(
        "R12",
        "R",
        &init.run_id,
        vec![
            "post_export_confirm_invalidated_revokes_receipt",
            "restart_repeat_invalidation_zero_solver_zero_llm",
            "historical_15puzzle_backup_01a2c22f_to_01a2c1eb_verified",
        ],
        &before,
        &after,
        (
            json!({ "invalidated_export_receipt_id": exp_rec_id, "puzzle15_backup_verified": puzzle15_verified }),
            json!({ "invalidated_candidate": bad_champ.candidate_id }),
            json!({ "restored_champion": true_base.candidate_id, "preserved_spend_usd": 1.25 }),
        ),
    );
}

#[tokio::test]
async fn r13_headless_last_authorized_trial_and_budget_stop_drain_only_across_restart() {
    let ws = temp_dir("r13-ws");
    let st = temp_dir("r13-st");
    let (backend, tripwire, init, epoch, proto_hash) =
        init_leased_external(&st, &ws, "r13-cap-stop", Some(2)).await;

    let base_code = "# EVOLVE-PARAM(name=\"step_w\", type=int, low=1, high=10)\nSTEP_W = 4\ndef solve(x):\n    return x + STEP_W\n";
    let (seed_frozen, _) = commit_external_candidate(
        &backend,
        &init.run_id,
        epoch,
        &proto_hash,
        None,
        None,
        (base_code, [12.0, 12.1, 11.9, 12.0, 12.1, 11.9], None),
    )
    .await;

    // Trial 0 (1 of 2 authorized): suggested & settled.
    let t0 = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            ..Default::default()
        })
        .await
        .unwrap();
    let w0 = t0.params["step_w"].as_i64().unwrap();
    let code0 = format!(
        "# EVOLVE-PARAM(name=\"step_w\", type=int, low=1, high=10)\nSTEP_W = {w0}\ndef solve(x):\n    return x + STEP_W\n"
    );
    let _ = commit_external_candidate(
        &backend,
        &init.run_id,
        epoch,
        &proto_hash,
        Some(&seed_frozen.candidate_id),
        Some(t0.trial_id),
        (
            &code0,
            [13.0, 13.1, 12.9, 13.0, 13.1, 12.9],
            Some([12.0, 12.1, 11.9, 12.0, 12.1, 11.9]),
        ),
    )
    .await;

    // Trial 1 (2 of 2 authorized — the LAST authorized trial!): suggested & frozen + prepared in flight.
    let t1 = backend
        .tpe_suggest(TpeSuggestParams {
            run_id: init.run_id.clone(),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            ..Default::default()
        })
        .await
        .unwrap();
    let w1 = t1.params["step_w"].as_i64().unwrap();
    let code1 = format!(
        "# EVOLVE-PARAM(name=\"step_w\", type=int, low=1, high=10)\nSTEP_W = {w1}\ndef solve(x):\n    return x + STEP_W\n"
    );
    let frozen1 = backend
        .freeze_proposal(FreezeProposalParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            tpe_trial_id: Some(t1.trial_id),
            parent_id: Some(seed_frozen.candidate_id.clone()),
            entrypoint_path: Some("main.py".to_owned()),
            candidate_files: BTreeMap::from([("main.py".to_owned(), code1.clone())]),
            protocol_hash: Some(proto_hash.clone()),
            hypothesis: "last authorized trial".to_owned(),
            ..Default::default()
        })
        .await
        .unwrap();
    let prep1 = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            candidate_id: Some(frozen1.candidate_id.clone()),
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            trial_id: Some(t1.trial_id),
            source_hash: Some(frozen1.source_hash.clone()),
            expected_execution_hash: Some(frozen1.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let att1 = prep1.attempt.unwrap().attempt_id;
    let before = inspect_real_db_counts(&st, &init.run_id);

    // Headless check: requesting a 3rd ticket or trial MUST fail with `authorized_trial_cap_reached`!
    let cap_err = backend
        .next_task(NextTaskParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(cap_err.to_string().contains("authorized_trial_cap_reached"));

    // Settling the already-in-flight last authorized Trial 1 succeeds!
    let settled1 = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: att1.clone(),
            job_status: ExternalJobStateArg::Succeeded,
            requested_tier: Some(ExternalTierArg::Full),
            effective_tier: Some(ExternalTierArg::Full),
            protocol_hash: proto_hash,
            baseline_id: Some(seed_frozen.candidate_id.clone()),
            primary_score: Some(15.0),
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 15.0)]),
            correctness_passed: Some(true),
            determinism_passed: Some(true),
            resource_limits_passed: Some(true),
            candidate_runtime_hash: Some(frozen1.expected_execution_hash.clone()),
            candidate_runtime_entries: Some(vec![manifest_item("main.py", &code1)]),
            baseline_runtime_hash: Some(seed_frozen.expected_execution_hash.clone()),
            baseline_runtime_entries: Some(vec![manifest_item("main.py", base_code)]),
            paired_rounds: paired_rounds_six(
                &frozen1.candidate_id,
                &seed_frozen.candidate_id,
                [15.0, 15.1, 14.9, 15.0, 15.1, 14.9],
                [12.0, 12.1, 11.9, 12.0, 12.1, 11.9],
            ),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(settled1.trial_state.as_deref(), Some("passed"));

    // Restart engine from disk: stop condition (`2/2` authorized trials consumed) MUST persist!
    drop(backend);
    let restarted = EngineMcpBackend::new(&st)
        .with_evaluator(Arc::new(ZeroSolverTripwire(Arc::clone(&tripwire))));
    let snap = restarted
        .recovery_state(RecoveryStateParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(!snap.resources.budget_authorized);
    assert_eq!(snap.resources.max_authorized_trials, Some(2));
    assert_eq!(snap.resources.consumed_or_pending_trials, 2);
    assert_eq!(snap.next_step.next_action, "organize_existing_results");
    assert!(
        restarted
            .tpe_suggest(TpeSuggestParams {
                run_id: init.run_id.clone(),
                candidate_id: Some(seed_frozen.candidate_id),
                client_id: Some("ops-controller".to_owned()),
                lease_epoch: Some(epoch),
                ..Default::default()
            })
            .await
            .is_err(),
        "post-restart tpe_suggest must remain blocked after authorized cap exhaustion"
    );
    assert_eq!(tripwire.load(Ordering::SeqCst), 0);

    let after = inspect_real_db_counts(&st, &init.run_id);
    assert_eq!(after.tpe_trials_total, 2);
    assert_eq!(after.tpe_trials_passed, 2);

    write_forensic_case_evidence(
        "R13",
        "R",
        &init.run_id,
        vec![
            "2_of_2_authorized_trials_cap_blocks_new_ticket",
            "in_flight_last_trial_settled_cleanly",
            "post_restart_stop_condition_persists",
        ],
        &before,
        &after,
        (
            json!({ "last_attempt_id": att1, "max_authorized_trials": 2 }),
            json!({ "consumed_trials": 2 }),
            json!({ "next_action_after_restart": snap.next_step.next_action }),
        ),
    );
}

#[tokio::test]
async fn r14_multi_source_usage_dedup_conflict_actual_estimated_list_unknown_zero_and_failed_spend()
{
    let ws = temp_dir("r14-ws");
    let st = temp_dir("r14-st");
    let (backend, _tripwire, init, epoch, proto_hash) =
        init_leased_external(&st, &ws, "r14-usage", None).await;

    let seed_code = "def solve(x):\n    return x\n";
    let (seed_frozen, _) = commit_external_candidate(
        &backend,
        &init.run_id,
        epoch,
        &proto_hash,
        None,
        None,
        (seed_code, [10.0, 10.1, 9.9, 10.0, 10.1, 9.9], None),
    )
    .await;

    // Create a failed external attempt so we can link failed-job compute/model spend to it!
    let failed_prep = backend
        .review_measurement(ReviewMeasurementParams {
            run_id: init.run_id.clone(),
            operation: ReviewOperationArg::PrepareAttempt,
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            evaluation_id: Some("eval-r14-failed-job".to_owned()),
            candidate_id: Some(seed_frozen.candidate_id.clone()),
            source_hash: Some(seed_frozen.source_hash.clone()),
            expected_execution_hash: Some(seed_frozen.expected_execution_hash.clone()),
            protocol_hash: Some(proto_hash.clone()),
            requested_external_tier: Some(ExternalTierArg::Full),
            ..Default::default()
        })
        .await
        .unwrap();
    let failed_att_id = failed_prep.attempt.unwrap().attempt_id;
    let _ = backend
        .commit_external_result(CommitExternalResultParams {
            run_id: init.run_id.clone(),
            client_id: Some("ops-controller".to_owned()),
            lease_epoch: Some(epoch),
            attempt_id: failed_att_id.clone(),
            job_status: ExternalJobStateArg::Failed,
            protocol_hash: proto_hash,
            error_message: Some("OOM killed inside cgroup".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
    let before = inspect_real_db_counts(&st, &init.run_id);

    // 1. Actual cost + list price (`$0.40` actual, `$0.55` list).
    let u1 = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-agent-turn-1".to_owned(),
            source: "antigravity_agent".to_owned(),
            model: Some("gemini-pro".to_owned()),
            input_tokens: Some(10_000),
            output_tokens: Some(2_000),
            actual_cost_usd: Some(0.40),
            list_cost_usd: Some(0.55),
            cost_basis: Some(CostBasisArg::Actual),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(u1.newly_recorded);

    // Exact replay of `"usage-agent-turn-1"` -> deduplicated (`newly_recorded == false`), 0 double billing!
    let u1_dup = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-agent-turn-1".to_owned(),
            source: "antigravity_agent".to_owned(),
            model: Some("gemini-pro".to_owned()),
            input_tokens: Some(10_000),
            output_tokens: Some(2_000),
            actual_cost_usd: Some(0.40),
            list_cost_usd: Some(0.55),
            cost_basis: Some(CostBasisArg::Actual),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(!u1_dup.newly_recorded);

    // Conflicting replay of `"usage-agent-turn-1"` with `$0.99` -> MUST error (`REQUEST_CONFLICT`)!
    let conflict_err = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-agent-turn-1".to_owned(),
            source: "antigravity_agent".to_owned(),
            actual_cost_usd: Some(0.99),
            cost_basis: Some(CostBasisArg::Actual),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(conflict_err.to_string().contains("REQUEST_CONFLICT"));

    // 2. Estimated cost (`$0.25` estimated from list `$0.25`).
    let _u2 = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-codex-est-1".to_owned(),
            source: "codex_cli".to_owned(),
            total_tokens: Some(8_000),
            list_cost_usd: Some(0.25),
            cost_basis: Some(CostBasisArg::Estimated),
            ..Default::default()
        })
        .await
        .unwrap();

    // 3. Unknown subscription cost (NEVER coerced to `$0.00`!).
    let _u3 = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-sub-unknown-1".to_owned(),
            source: "subscription_session".to_owned(),
            total_tokens: Some(5_000),
            cost_basis: Some(CostBasisArg::Unknown),
            missing_reason: Some("subscription_plan_without_dollar_meter".to_owned()),
            ..Default::default()
        })
        .await
        .unwrap();

    // 4. Verified `$0.00` self-hosted KVM compute event.
    let _u4 = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-kvm-zero-1".to_owned(),
            source: "home_debian_fw_kvm".to_owned(),
            actual_cost_usd: Some(0.0),
            cost_basis: Some(CostBasisArg::Zero),
            execution_ms: Some(4_200),
            ..Default::default()
        })
        .await
        .unwrap();

    // 5. Failed-attempt spend (`$0.15` actual, `$0.20` list, linked to `failed_att_id`).
    let final_u = backend
        .record_usage(RecordUsageParams {
            run_id: init.run_id.clone(),
            usage_id: "usage-failed-job-spend".to_owned(),
            source: "antigravity_agent".to_owned(),
            attempt_id: Some(failed_att_id.clone()),
            total_tokens: Some(3_000),
            actual_cost_usd: Some(0.15),
            list_cost_usd: Some(0.20),
            cost_basis: Some(CostBasisArg::Actual),
            ..Default::default()
        })
        .await
        .unwrap();

    let s = &final_u.summary;
    assert!(s.total_events >= 5);
    assert!((s.actual_cost_usd - 0.55).abs() < 1e-9); // 0.40 + 0.00 + 0.15
    assert!((s.estimated_cost_usd - 0.25).abs() < 1e-9);
    assert!((s.known_total_cost_usd - 0.80).abs() < 1e-9); // 0.55 + 0.25
    assert!((s.list_cost_usd - 1.00).abs() < 1e-9); // 0.55 + 0.25 + 0.20
    assert!((s.failed_attempt_cost_usd - 0.15).abs() < 1e-9);
    assert_eq!(s.failed_attempt_events, 1);
    assert!(s.unknown_cost_events >= 1);
    assert_eq!(s.zero_cost_events, 1);
    assert_eq!(s.total_tokens, 28_000);
    assert_eq!(s.by_source["antigravity_agent"].events, 2);
    assert!((s.by_source["antigravity_agent"].actual_cost_usd - 0.55).abs() < 1e-9);
    assert_eq!(s.by_source["subscription_session"].unknown_cost_events, 1);

    let after = inspect_real_db_counts(&st, &init.run_id);
    assert!(after.usage_events_total >= 5);

    write_forensic_case_evidence(
        "R14",
        "R",
        &init.run_id,
        vec![
            "duplicate_usage_id_deduplicated",
            "conflicting_usage_id_rejected",
            "unknown_vs_zero_separated",
            "failed_attempt_spend_retained",
        ],
        &before,
        &after,
        (
            json!({ "failed_attempt_id": failed_att_id }),
            json!({ "sources": ["antigravity_agent", "codex_cli", "subscription_session", "home_debian_fw_kvm"] }),
            serde_json::to_value(s).unwrap(),
        ),
    );
}
