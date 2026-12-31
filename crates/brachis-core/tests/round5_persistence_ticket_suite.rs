//! Round 5 Track B2 verification suite:
//! - Drift-triggered `clear_program_sample_stats` persisted atomically across `Governor::open_run`.
//! - Stateless `release_ticket` persists ticket removal and MCTS virtual-visit rollback.
//! - Stateless `pregate_retries` persists across restarts and releases ticket + MCTS visit at exhaustion.
//! - External single-ticket rehydration leaves `plan_search`, `true_supernet`, and `selector` untouched.
//! - Exact-hash tracking blocks byte-identical rejected/failed candidates across restarts while allowing 1-line fixes.
//! - `record_usage` and `set_max_code_length` preserve `"completed"`, `"paused"`, and `"cancelled"` run statuses.
//! - `gap_ratio_eta` stays in steady-state units (`4.2`) across non-promoting commits after `profile_task`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use chrono::Utc;
use rusqlite::params;
use uuid::Uuid;

use brachis_core::config::{EvolutionConfig, Preset};
use brachis_core::eval::contract::ExecutionMode;
use brachis_core::eval::{FinalRegimeSpec, compute_sample_stats};
use brachis_core::governor::{
    EngineHandle, FirstOrderObservation, Governor, NextTaskOptions, ProfileTaskRequest,
    RecordUsageRequest, SupernetTier,
};
use brachis_core::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, IslandId,
    MeasurementTensor, PreGateVerdict, Proposal, VariationOpKind,
};
use brachis_core::storage::{RunExternalBinding, SqliteStore, set_run_external_binding};
use brachis_core::traits::ArchiveIndex;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("evolve-round5-b2-{label}-{}", Uuid::now_v7()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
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
        rationale: Some("round5 track b2 test".to_owned()),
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

fn make_report_with_stats(
    cid: CandidateId,
    score: f64,
    baseline_samples: Vec<f64>,
    runtime_ms: f64,
    steady_ms: Option<f64>,
) -> EvalReport {
    let mut scalar_scores = BTreeMap::new();
    scalar_scores.insert("combined_score".to_owned(), score);
    if let Some(s) = steady_ms {
        scalar_scores.insert("steady_ms".to_owned(), s);
    }
    let mut sample_stats = BTreeMap::new();
    if !baseline_samples.is_empty() {
        sample_stats.insert(
            "runtime_ms".to_owned(),
            compute_sample_stats(&baseline_samples),
        );
    }
    EvalReport {
        candidate_id: cid,
        status: EvalStatus::Passed,
        tier: EvalTier::Full,
        primary_score: Some(score),
        measurements: MeasurementTensor {
            scalar_scores,
            sample_stats,
            paired_baseline_samples: baseline_samples,
            runtime_ms: Some(runtime_ms),
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: runtime_ms.max(1.0) as u64,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

#[tokio::test]
async fn drift_trigger_clears_incumbent_sample_stats_persistently_across_open_run() {
    let tmp = TempDirGuard::new("drift-clear");
    let mut cfg = EvolutionConfig {
        state_dir: tmp.0.clone(),
        workspace_dir: tmp.0.clone(),
        run_name: Some("round5-drift-clear".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    cfg.metrology.enable_drift_detector = true;

    let mut gov = Governor::init_run(cfg).await.expect("init_run");
    let run_id = gov.run_id().clone();

    let seed = make_proposal("def solve(x):\n    return x\n", VariationOpKind::Seed, None);
    let seed_id = seed.id;
    let mut seed_rep = make_report_with_stats(seed_id, 1.0, vec![100.0, 100.5], 100.0, Some(100.0));
    seed_rep.measurements.sample_stats.insert(
        "runtime_ms".to_owned(),
        compute_sample_stats(&[100.0, 100.5]),
    );
    let seed_committed = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed commit");
    let _ = seed_committed;
    // Ensure a promoted incumbent exists before drift fires.
    let champ = make_proposal(
        "def champ_base(x):\n    return x + 10\ndef solve(x):\n    return champ_base(x)\n",
        VariationOpKind::E1Explore,
        Some(seed_id),
    );
    let champ_id = champ.id;
    let mut champ_rep = make_report_with_stats(champ_id, 2.0, vec![100.0, 100.5], 90.0, Some(90.0));
    champ_rep
        .measurements
        .sample_stats
        .insert("runtime_ms".to_owned(), compute_sample_stats(&[90.0, 90.5]));
    let champ_committed = gov
        .evaluate_and_commit(champ, Some(champ_rep))
        .await
        .expect("champ commit");
    assert!(
        champ_committed.acceptance.champion_promoted,
        "expected champ promoted, got {:?}",
        champ_committed.decision
    );

    let mut triggered_incumbent: Option<CandidateId> = None;
    let mut parent = Some(champ_id);
    let mut debug_log = Vec::new();
    for step in 0..10 {
        let prev_best = gov.progress().best_candidate_id;
        let p = make_proposal(
            &format!(
                "def step_{step}(x):\n    acc = x\n{}\n    return acc\ndef solve(x):\n    return step_{step}(x)\n",
                (0..=step)
                    .map(|k| format!("    acc = acc + ({k} * 2) - {k}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            ),
            VariationOpKind::E1Explore,
            parent,
        );
        // Keep score flat so `prev_best` remains incumbent while anchor jumps 1.45x.
        let r = make_report_with_stats(p.id, 1.5, vec![145.0, 146.0], 145.0, Some(145.0));
        let committed = gov.evaluate_and_commit(p, Some(r)).await.expect("commit");
        debug_log.push(format!(
            "step={step} prev_best={prev_best:?} valid={} promo={} dec={:?} drift={:?}",
            committed.acceptance.valid_measurement,
            committed.acceptance.champion_promoted,
            committed.decision,
            committed
                .report
                .measurements
                .scalar_scores
                .get("drift_recalibrated")
        ));
        if committed
            .report
            .measurements
            .scalar_scores
            .get("drift_recalibrated")
            .copied()
            .unwrap_or(0.0)
            > 0.0
        {
            triggered_incumbent = prev_best;
            break;
        }
        if committed.acceptance.stepping_stone_admitted || committed.acceptance.champion_promoted {
            parent = Some(committed.candidate_id);
        }
    }
    let cleared_id = triggered_incumbent
        .unwrap_or_else(|| panic!("expected drift recalibration trigger; trace={debug_log:?}"));
    drop(gov);

    let reopened = Governor::open_run(&tmp.0, run_id.clone())
        .await
        .expect("open_run");
    let prog = reopened
        .archive()
        .get(cleared_id)
        .expect("incumbent exists after reopen");
    let rep = prog.eval_report.as_ref().expect("incumbent eval_report");
    assert!(
        rep.measurements.sample_stats.is_empty(),
        "sample_stats must stay cleared after open_run: {:?}",
        rep.measurements.sample_stats
    );
    assert!(
        rep.measurements.paired_baseline_samples.is_empty(),
        "paired_baseline_samples must stay cleared after open_run: {:?}",
        rep.measurements.paired_baseline_samples
    );

    let store = SqliteStore::open(tmp.0.join("brachis.db")).expect("open sqlite");
    let raw_meas_stats: String = store
        .connection()
        .query_row(
            "SELECT sample_stats_json FROM measurements WHERE run_id = ?1 AND candidate_id = ?2 LIMIT 1",
            params![run_id.as_str(), cleared_id.to_string()],
            |r| r.get(0),
        )
        .expect("query measurements.sample_stats_json");
    assert_eq!(raw_meas_stats, "{}");
}

#[tokio::test]
async fn stateless_release_ticket_persists_removal_and_mcts_visit_rollback() {
    let tmp = TempDirGuard::new("release-ticket");
    let mut cfg = EvolutionConfig {
        state_dir: tmp.0.clone(),
        workspace_dir: tmp.0.clone(),
        run_name: Some("round5-release-mcts".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.database.parent_strategy = Some("norm_uct".to_owned());

    let handle = EngineHandle::init_run(cfg).await.expect("init_run");
    let run_id = handle.run_id().clone();
    let seed = make_proposal("def solve(x):\n    return x\n", VariationOpKind::Seed, None);
    let seed_rep = make_report_with_stats(seed.id, 1.0, Vec::new(), 10.0, Some(10.0));
    handle
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed commit");

    let ticket = handle.next_task().await.expect("next_task");
    let node_id = ticket
        .selection
        .mcts_node_id
        .expect("norm_uct should attach mcts_node_id");
    assert!(handle.resolve_ticket(&ticket.ticket_id).await.is_some());
    drop(handle);

    let reopened1 = EngineHandle::open_run(&tmp.0, run_id.clone())
        .await
        .expect("reopen 1");
    assert!(reopened1.resolve_ticket(&ticket.ticket_id).await.is_some());
    assert!(reopened1.release_ticket(&ticket.ticket_id, false).await);
    assert!(reopened1.resolve_ticket(&ticket.ticket_id).await.is_none());
    drop(reopened1);

    let reopened2 = Governor::open_run(&tmp.0, run_id).await.expect("reopen 2");
    assert!(reopened2.resolve_ticket(&ticket.ticket_id).is_none());
    let tree = reopened2.selector().mcts().expect("mcts restored");
    assert_eq!(
        tree.nodes()[node_id].virtual_visits,
        0,
        "MCTS virtual_visits must be rolled back and persisted on release_ticket"
    );
}

#[tokio::test]
async fn stateless_pregate_retries_persist_and_release_mcts_visit_at_exhaustion() {
    let tmp = TempDirGuard::new("pregate-retries");
    let mut cfg = EvolutionConfig {
        state_dir: tmp.0.clone(),
        workspace_dir: tmp.0.clone(),
        run_name: Some("round5-pregate-retries".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.database.parent_strategy = Some("norm_uct".to_owned());
    cfg.prompt.max_code_length = 40;
    cfg.metrology.max_pregate_retries = 2;

    let handle = EngineHandle::init_run(cfg).await.expect("init_run");
    let run_id = handle.run_id().clone();
    let seed = make_proposal("def solve(x):\n    return x\n", VariationOpKind::Seed, None);
    let seed_rep = make_report_with_stats(seed.id, 1.0, Vec::new(), 10.0, Some(10.0));
    handle
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed commit");

    let ticket = handle.next_task().await.expect("next_task");
    let node_id = ticket
        .selection
        .mcts_node_id
        .expect("norm_uct should attach mcts_node_id");
    let oversized_code = format!("def solve(x):\n    return x # {}\n", "a".repeat(80));
    let mut bad1 = make_proposal(
        &oversized_code,
        VariationOpKind::Diff,
        ticket.selection.parent_id,
    );
    bad1.ticket_id = Some(ticket.ticket_id.clone());
    let res1 = handle
        .evaluate_and_commit(bad1, None)
        .await
        .expect("pregate 1");
    assert!(matches!(res1.pre_gate, PreGateVerdict::Reject { .. }));
    assert_eq!(res1.pregate_retries_remaining, Some(1));
    drop(handle);

    // Reopen fresh handle (simulating stateless CLI call) — retry count must persist.
    let handle2 = EngineHandle::open_run(&tmp.0, run_id.clone())
        .await
        .expect("reopen handle2");
    let mut bad2 = make_proposal(
        &oversized_code,
        VariationOpKind::Diff,
        ticket.selection.parent_id,
    );
    bad2.ticket_id = Some(ticket.ticket_id.clone());
    let res2 = handle2
        .evaluate_and_commit(bad2, None)
        .await
        .expect("pregate 2");
    assert!(matches!(res2.pre_gate, PreGateVerdict::Reject { .. }));
    assert_eq!(res2.pregate_retries_remaining, Some(0));
    assert!(handle2.resolve_ticket(&ticket.ticket_id).await.is_none());
    drop(handle2);

    let reopened = Governor::open_run(&tmp.0, run_id)
        .await
        .expect("reopen governor");
    assert!(reopened.resolve_ticket(&ticket.ticket_id).is_none());
    let tree = reopened.selector().mcts().expect("mcts restored");
    assert_eq!(
        tree.nodes()[node_id].virtual_visits,
        0,
        "MCTS virtual visit must be released when pregate_retries exhausts"
    );
}

#[tokio::test]
async fn external_single_ticket_rehydration_is_side_effect_free() {
    let tmp = TempDirGuard::new("external-rehydrate");
    let mut cfg = EvolutionConfig {
        state_dir: tmp.0.clone(),
        workspace_dir: tmp.0.clone(),
        run_name: Some("round5-ext-rehydrate".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Breakthrough);
    cfg.database.parent_strategy = Some("norm_uct".to_owned());

    let handle = EngineHandle::init_run(cfg).await.expect("init_run");
    let run_id = handle.run_id().clone();
    let seed = make_proposal("def solve(x):\n    return x\n", VariationOpKind::Seed, None);
    let seed_rep = make_report_with_stats(seed.id, 1.0, Vec::new(), 10.0, Some(10.0));
    handle
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed commit");

    // Seed PlanSearch sketches so a minted ticket would consume `cursor`.
    let _tree = handle
        .submit_observations(
            vec![
                FirstOrderObservation {
                    id: "obs1".to_owned(),
                    statement: "hot loop performs repeated modulo division on constant".to_owned(),
                    algebraic_basis: "barrett_reduction".to_owned(),
                },
                FirstOrderObservation {
                    id: "obs2".to_owned(),
                    statement: "inner matrix scan causes cache line thrashing".to_owned(),
                    algebraic_basis: "blocked_tiling".to_owned(),
                },
                FirstOrderObservation {
                    id: "obs3".to_owned(),
                    statement: "repeated sorting of nearly sorted candidate buffer".to_owned(),
                    algebraic_basis: "insertion_fast_path".to_owned(),
                },
            ],
            3,
        )
        .await
        .expect("submit_observations");

    let store = SqliteStore::open(tmp.0.join("brachis.db")).expect("open sqlite");
    set_run_external_binding(
        store.connection(),
        &run_id,
        &RunExternalBinding {
            execution_mode: ExecutionMode::External,
            external_run_id: Some("ext-run-b2".to_owned()),
            ..RunExternalBinding::default()
        },
    )
    .expect("bind external");
    drop(store);

    let lease = handle
        .claim_write_lease("round5-client".to_owned(), 300, false)
        .await
        .expect("claim_write_lease");
    let opts = NextTaskOptions {
        client_id: Some("round5-client".to_owned()),
        lease_epoch: Some(lease.lease_epoch),
        ..NextTaskOptions::default()
    };
    let (t1, replayed1) = handle
        .next_task_with_options(opts.clone())
        .await
        .expect("first external ticket");
    assert!(!replayed1);

    let before_gov = Governor::open_run(&tmp.0, run_id.clone())
        .await
        .expect("snapshot before rehydrate");
    let before_cursor = before_gov.plan_search().cursor;
    let before_supernet_json =
        serde_json::to_value(before_gov.true_supernet()).expect("serialize supernet");
    let before_mcts_json =
        serde_json::to_value(before_gov.selector().mcts().expect("mcts")).expect("serialize mcts");
    let node_id = t1.selection.mcts_node_id.expect("mcts node id");
    drop(before_gov);

    // Second call must reuse `t1` without mutating plan_search, true_supernet, or selector/MCTS.
    let (t2, _) = handle
        .next_task_with_options(opts)
        .await
        .expect("rehydrated external ticket");
    assert_eq!(t2.ticket_id, t1.ticket_id);
    assert_eq!(t2.selection.mcts_node_id, Some(node_id));
    drop(handle);

    let after_gov = Governor::open_run(&tmp.0, run_id)
        .await
        .expect("snapshot after rehydrate");
    assert_eq!(after_gov.plan_search().cursor, before_cursor);
    assert_eq!(
        serde_json::to_value(after_gov.true_supernet()).expect("serialize supernet"),
        before_supernet_json
    );
    assert_eq!(
        serde_json::to_value(after_gov.selector().mcts().expect("mcts")).expect("serialize mcts"),
        before_mcts_json
    );
}

#[tokio::test]
async fn rejected_candidate_exact_hash_blocks_duplicate_across_restart_but_allows_one_line_fix() {
    let tmp = TempDirGuard::new("exact-rejected");
    let cfg = EvolutionConfig {
        state_dir: tmp.0.clone(),
        workspace_dir: tmp.0.clone(),
        run_name: Some("round5-exact-rej".to_owned()),
        ..EvolutionConfig::default()
    };

    let mut gov = Governor::init_run(cfg).await.expect("init_run");
    let run_id = gov.run_id().clone();

    let seed = make_proposal(
        "def solve(xs):\n    return sum(xs)\n",
        VariationOpKind::Seed,
        None,
    );
    let seed_id = seed.id;
    let seed_rep = make_report_with_stats(seed_id, 1.0, Vec::new(), 10.0, Some(10.0));
    gov.evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed commit");

    let crashing_code = "def solve(xs):\n    total = 0\n    for i in range(len(xs)):\n        total += xs[i]\n    return total / 0\n";
    let bad = make_proposal(crashing_code, VariationOpKind::E1Explore, Some(seed_id));
    let bad_rep = EvalReport {
        candidate_id: bad.id,
        status: EvalStatus::Failed,
        tier: EvalTier::Full,
        primary_score: None,
        measurements: MeasurementTensor::default(),
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 5,
        evaluated_at: Utc::now(),
        error_message: Some("ZeroDivisionError".to_owned()),
    };
    gov.evaluate_and_commit(bad, Some(bad_rep))
        .await
        .expect("failed commit");
    drop(gov);

    let handle = EngineHandle::open_run(&tmp.0, run_id)
        .await
        .expect("reopen handle");
    let dup = make_proposal(crashing_code, VariationOpKind::E1Explore, Some(seed_id));
    let dup_check = handle.precheck_proposal(dup).await.expect("precheck dup");
    assert!(
        !dup_check.ok,
        "byte-identical failed candidate must be blocked"
    );
    assert!(
        dup_check
            .hard_rejections
            .iter()
            .any(|r| r.contains("exact SHA-256 duplicate")),
        "expected exact duplicate rejection, got {:?}",
        dup_check.hard_rejections
    );

    let one_line_fix = "def solve(xs):\n    total = 0\n    for i in range(len(xs)):\n        total += xs[i]\n    return total / 1\n";
    let fixed = make_proposal(one_line_fix, VariationOpKind::E1Explore, Some(seed_id));
    let fix_check = handle.precheck_proposal(fixed).await.expect("precheck fix");
    assert!(
        fix_check.ok,
        "1-line fix of a crashing candidate must NOT be blocked by MinHash: {:?}",
        fix_check.hard_rejections
    );
}

#[tokio::test]
async fn record_usage_and_set_max_code_length_preserve_terminal_and_paused_statuses() {
    for expected in ["completed", "paused", "cancelled"] {
        let tmp = TempDirGuard::new(&format!("status-{expected}"));
        let cfg = EvolutionConfig {
            state_dir: tmp.0.clone(),
            workspace_dir: tmp.0.clone(),
            run_name: Some(format!("round5-status-{expected}")),
            ..EvolutionConfig::default()
        };
        let handle = EngineHandle::init_run(cfg).await.expect("init_run");
        let run_id = handle.run_id().clone();

        let store = SqliteStore::open(tmp.0.join("brachis.db")).expect("open sqlite");
        store
            .connection()
            .execute(
                "UPDATE runs SET status = ?2 WHERE id = ?1",
                params![run_id.as_str(), expected],
            )
            .expect("update runs.status");
        drop(store);

        handle
            .record_usage(RecordUsageRequest {
                request_id: None,
                usage_id: format!("u-{expected}"),
                source: "external_llm".to_owned(),
                candidate_id: None,
                attempt_id: None,
                model: Some("test-model".to_owned()),
                input_tokens: Some(100),
                output_tokens: Some(50),
                total_tokens: Some(150),
                actual_cost_usd: Some(0.01),
                list_cost_usd: None,
                cost_basis: None,
                missing_reason: None,
                execution_ms: Some(12),
                credibility: None,
            })
            .await
            .expect("record_usage");

        let store = SqliteStore::open(tmp.0.join("brachis.db")).expect("open sqlite");
        let st_after_usage: String = store
            .connection()
            .query_row(
                "SELECT status FROM runs WHERE id = ?1",
                params![run_id.as_str()],
                |r| r.get(0),
            )
            .expect("read status after usage");
        assert_eq!(
            st_after_usage, expected,
            "record_usage must preserve {expected}"
        );
        drop(store);

        handle.set_max_code_length(8192).await;
        let store = SqliteStore::open(tmp.0.join("brachis.db")).expect("open sqlite");
        let st_after_max_len: String = store
            .connection()
            .query_row(
                "SELECT status FROM runs WHERE id = ?1",
                params![run_id.as_str()],
                |r| r.get(0),
            )
            .expect("read status after set_max_code_length");
        assert_eq!(
            st_after_max_len, expected,
            "set_max_code_length must preserve {expected}"
        );
    }
}

#[tokio::test]
async fn gap_ratio_eta_stays_in_steady_state_units_across_non_promoting_commits() {
    let tmp = TempDirGuard::new("gap-ratio-eta");
    let mut cfg = EvolutionConfig {
        state_dir: tmp.0.clone(),
        workspace_dir: tmp.0.clone(),
        run_name: Some("round5-gap-ratio".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    cfg.metrology.rival_steady_ms = Some(10.0);

    let handle = EngineHandle::init_run(cfg).await.expect("init_run");
    let seed = make_proposal("def solve(x):\n    return x\n", VariationOpKind::Seed, None);
    let seed_rep = make_report_with_stats(seed.id, 10.0, Vec::new(), 42.0, Some(42.0));
    handle
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed commit");

    let prof = handle
        .profile_task(ProfileTaskRequest {
            problem_keywords: vec!["loop".to_owned()],
            incumbent_steady_ms: Some(42.0),
            target_steady_ms: Some(10.0),
            compile_load_ms_per_proc: Some(120.0),
            solve_ms_per_instance: Some(4.0),
            final_regime: Some(FinalRegimeSpec::default()),
            ..ProfileTaskRequest::default()
        })
        .await
        .expect("profile_task");
    assert!((prof.task_profile.gap_ratio_eta.expect("eta") - 4.2).abs() < 1e-6);
    assert!(prof.final_sim.as_ref().expect("final_sim").est_cloud_dev_ms > 100.0);

    // Non-promoting commit must NOT replace incumbent_steady_ms (42.0) with est_cloud_dev_ms.
    let best_id = handle.status().await.expect("status").best_candidate_id;
    let worse = make_proposal(
        "def solve(x):\n    return x - 1\n",
        VariationOpKind::Diff,
        best_id,
    );
    let worse_rep = make_report_with_stats(worse.id, 5.0, Vec::new(), 80.0, Some(80.0));
    handle
        .evaluate_and_commit(worse, Some(worse_rep))
        .await
        .expect("non-promoting commit");

    let after = handle
        .task_profile_snapshot()
        .await
        .expect("task_profile_snapshot");
    assert!(
        (after.gap_ratio_eta.expect("eta after") - 4.2).abs() < 1e-6,
        "gap_ratio_eta must remain 4.2 steady-state, got {:?}",
        after.gap_ratio_eta
    );
    assert_eq!(after.incumbent_steady_ms, Some(42.0));
    assert_eq!(after.supernet_tier, SupernetTier::ConceptDiscovery);
}
