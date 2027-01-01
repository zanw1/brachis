//! Unit tests for governor recovery, DB staleness stamps, and restart persistence.

use super::*;
use crate::model::{AcceptanceState, IslandId};

fn make_trace_prog(iter: u64) -> Program {
    Program {
        id: CandidateId::new(),
        run_id: RunId::from_slug("trim-unit"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: iter,
        code: String::new(),
        language: "python".to_owned(),
        code_hash: String::new(),
        git_oid: None,
        metrics: BTreeMap::new(),
        features: BTreeMap::new(),
        eval_report: None,
        variation_op: None,
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: AcceptanceState::Pending,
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
fn trim_trace_history_pins_seed_champion_and_tail() {
    let total = MAX_TRACE_HISTORY + 100;
    let mut hist: Vec<Program> = (0..total as u64).map(make_trace_prog).collect();
    let seed_id = hist[0].id;
    let best_id = hist[10].id;
    let newest_id = hist[total - 1].id;

    trim_trace_history(&mut hist, Some(best_id));
    assert_eq!(hist.len(), MAX_TRACE_HISTORY);
    assert_eq!(hist[0].id, seed_id);
    assert_eq!(hist[1].id, best_id);
    assert_eq!(hist[MAX_TRACE_HISTORY - 1].id, newest_id);
}

struct TempDirGuard(std::path::PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.0) {
            tracing::debug!(error = %err, dir = %self.0.display(), "temp dir cleanup skipped");
        }
    }
}

#[tokio::test]
async fn hard_stop_sqlite_anchor_id_and_db_stamp_sync_round_trip() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-recovery-sync-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempDirGuard(dir.clone());
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("track-c-sync".to_owned()),
        ..EvolutionConfig::default()
    };

    let handle = super::super::EngineHandle::init_run(cfg)
        .await
        .expect("init_run");
    let run_id = handle.run_id().clone();
    assert!(
        !handle.sync_with_db_if_stale().await.expect("initial sync"),
        "fresh run should match its loaded DB stamp"
    );

    let anchor_id = CandidateId::new();
    {
        let mut gov = handle.inner.lock().await;
        gov.anchor_champion_id = Some(anchor_id);
        gov.anchor_ref_ms = Some(12.5);
        let states = gov.collect_persisted_states();
        let ed = states
            .iter()
            .find(|(k, _)| k == E_DETECTOR_KEY)
            .map(|(_, v)| v.clone())
            .expect("e_detector_state persisted");
        gov.persistence
            .upsert_bandit_state(run_id.clone(), E_DETECTOR_KEY, ed)
            .await
            .expect("upsert e_detector_state");
    }

    handle.sync_budget_usage(4200, 1.25).await;
    assert!(
        !handle
            .sync_with_db_if_stale()
            .await
            .expect("post-budget sync"),
        "sync_budget_usage should refresh loaded_db_stamp"
    );

    let run_dir = dir.join("runs").join("track-c-sync");
    let stale = HardStopState {
        total_tokens: 1,
        total_usd: 0.01,
        ..HardStopState::default()
    };
    stale.save(&run_dir).expect("write stale file");

    let reopened = Governor::open_run(&dir, run_id.clone())
        .await
        .expect("open_run");
    assert_eq!(reopened.hard_stops.total_tokens, 4200);
    assert!((reopened.hard_stops.total_usd - 1.25).abs() < 1e-12);
    assert!((reopened.progress.total_cost_usd - 1.25).abs() < 1e-12);
    assert_eq!(reopened.anchor_champion_id, Some(anchor_id));
    assert_eq!(reopened.anchor_ref_ms, Some(12.5));

    let peer_handle = super::super::EngineHandle::open_run(&dir, run_id)
        .await
        .expect("peer open_run");
    peer_handle.sync_budget_usage(9999, 2.5).await;
    assert!(
        handle.sync_with_db_if_stale().await.expect("stale sync"),
        "external DB write must trigger reload"
    );
    let (tokens, cost) = handle.persisted_budget_usage().await;
    assert_eq!(tokens, 9999);
    assert!((cost - 2.5).abs() < 1e-12);
}

#[tokio::test]
async fn track3_db_stamp_in_place_mcts_supernet_usage_drift_and_gap_refresh() {
    use super::super::supernet::SupernetTier;
    use crate::model::{ParadigmAttempt, ParadigmStatus};
    use crate::supernet::{SupernetActionKind, SupernetActionRequest};

    let dir = std::env::temp_dir().join(format!(
        "evolve-track3-regression-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempDirGuard(dir.clone());
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("track3-reg".to_owned()),
        max_cost_usd: Some(0.50),
        ..EvolutionConfig::default()
    };

    let handle = super::super::EngineHandle::init_run(cfg)
        .await
        .expect("init_run");
    let run_id = handle.run_id().clone();

    let cid = CandidateId::new();
    {
        let mut tree = MctsTree::new(0.5, 1.0, 4);
        let nid = tree.add_child(0, cid, "initial thought", f64::NEG_INFINITY);
        let mut legacy_json = serde_json::to_value(&tree).expect("serialize MctsTree");
        legacy_json["nodes"][0]["best_child_q"] = serde_json::Value::Null;
        legacy_json["nodes"][nid]["best_child_q"] = serde_json::Value::Null;
        handle
            .persistence
            .upsert_bandit_state(run_id.clone(), MCTS_TREE_KEY, legacy_json)
            .await
            .expect("persist legacy mcts");
    }
    let reopened_mcts = Governor::open_run(&dir, run_id.clone())
        .await
        .expect("open_run with legacy null MctsTree");
    assert!(
        reopened_mcts.selector.mcts().is_some(),
        "MctsTree must restore cleanly despite null best_child_q"
    );
    let peer = super::super::EngineHandle::open_run(&dir, run_id.clone())
        .await
        .expect("peer handle");

    let align_receipt = peer
        .execute_supernet_action(SupernetActionRequest {
            action: SupernetActionKind::MctsThoughtAlign,
            run_id: Some(run_id.as_str().to_owned()),
            slot: None,
            payload: serde_json::json!({
                "candidate_id": cid.to_string(),
                "thought": "aligned cross-process thought"
            }),
        })
        .await
        .expect("mcts_thought_align");
    assert!(align_receipt.ok, "mcts_thought_align must hit active node");

    let attempt = ParadigmAttempt {
        id: uuid::Uuid::now_v7().to_string(),
        run_id: run_id.as_str().to_owned(),
        paradigm: "bitboard_gf2".to_owned(),
        search_mode: None,
        hypothesis: "Replace DFS with Gaussian bitboard elimination".to_owned(),
        candidate_id: Some(cid.to_string()),
        status: ParadigmStatus::Won,
        baseline_score: Some(1.0),
        achieved_score: Some(2.0),
        bottleneck_delta: None,
        failure_reason: None,
        evidence_summary: None,
        created_at: Utc::now(),
    };
    let para_receipt = peer
        .execute_supernet_action(SupernetActionRequest {
            action: SupernetActionKind::CommitParadigm,
            run_id: Some(run_id.as_str().to_owned()),
            slot: None,
            payload: serde_json::to_value(&attempt).expect("serialize attempt"),
        })
        .await
        .expect("commit_paradigm");
    assert!(para_receipt.ok);

    let reopened_after_actions = Governor::open_run(&dir, run_id.clone())
        .await
        .expect("reopen after supernet actions");
    let restored_tree = reopened_after_actions
        .selector
        .mcts()
        .expect("persisted MctsTree");
    let restored_nid = restored_tree
        .node_id_for_candidate(cid)
        .expect("active node present");
    assert_eq!(
        restored_tree.nodes()[restored_nid].algorithm_desc,
        "aligned cross-process thought"
    );
    assert!(
        reopened_after_actions
            .ada_paradigm_pool
            .entries
            .iter()
            .any(|e| e.idea == "bitboard_gf2"),
        "CommitParadigm must persist ADA_PARADIGM_POOL_KEY"
    );
    assert!(
        reopened_after_actions
            .true_supernet
            .automaton
            .pos_counts
            .values()
            .any(|m| m.contains_key("diagnose:ok")),
        "MctsThoughtAlign must persist TRUE_SUPERNET_KEY"
    );

    let s1 = Governor::query_db_stamp(&handle.persistence, &run_id)
        .await
        .expect("stamp1");
    handle
        .persistence
        .upsert_bandit_state(
            run_id.clone(),
            "custom_probe",
            serde_json::json!({ "flag": 1 }),
        )
        .await
        .expect("probe 1");
    let s2 = Governor::query_db_stamp(&handle.persistence, &run_id)
        .await
        .expect("stamp2");
    assert_ne!(s1, s2);
    handle
        .persistence
        .upsert_bandit_state(
            run_id.clone(),
            "custom_probe",
            serde_json::json!({ "flag": 2 }),
        )
        .await
        .expect("probe 2");
    let s3 = Governor::query_db_stamp(&handle.persistence, &run_id)
        .await
        .expect("stamp3");
    assert_ne!(
        s2, s3,
        "in-place equal-length bandit_states edit must alter stamp"
    );

    let _usage = peer
        .record_usage(super::super::RecordUsageRequest {
            request_id: None,
            usage_id: "u-cost-1".to_owned(),
            source: "external".to_owned(),
            candidate_id: Some(cid),
            attempt_id: None,
            model: Some("test-model".to_owned()),
            input_tokens: Some(100),
            output_tokens: Some(50),
            total_tokens: Some(150),
            actual_cost_usd: Some(0.60),
            list_cost_usd: None,
            cost_basis: None,
            missing_reason: None,
            execution_ms: Some(10),
            credibility: None,
        })
        .await
        .expect("record_usage");
    let run_row = peer
        .persistence
        .get_run(run_id.clone())
        .await
        .expect("get_run")
        .expect("run row exists");
    assert!((run_row.total_cost_usd - 0.60).abs() < 1e-12);
    assert_eq!(run_row.status, "halted");
    assert!(peer.is_halted().await);

    {
        let mut gov = reopened_after_actions;
        gov.true_supernet
            .automaton
            .pos_counts
            .entry("init".to_owned())
            .or_default()
            .insert("refine:win".to_owned(), 4.0);
        gov.true_supernet
            .automaton
            .neg_counts
            .entry("init".to_owned())
            .or_default()
            .insert("refine:stag".to_owned(), 1.0);
        let priors = gov.compute_fsm_prefix_priors("init");
        let refine_prior = priors.get("refine").copied().expect("prefix key 'refine'");
        let expected = (5.0_f64 / 2.0_f64).ln().clamp(-2.0, 2.0);
        assert!((refine_prior - expected).abs() < 1e-12);
        assert!(!priors.contains_key("refine:win"));

        gov.config.metrology.enable_drift_detector = true;
        gov.progress.best_score = Some(10.0);
        gov.anchor_ref_ms = Some(10.0);
        gov.anchor_champion_id = Some(cid);
        let mut saw_drift = false;
        for _ in 0..10 {
            if gov.check_baseline_drift_on_commit_for_champion(
                super::super::supernet_ops::DriftAnchorCheck {
                    paired_baseline_samples: &[14.5, 14.6],
                    candidate_samples: &[],
                    prev_best_id: Some(cid),
                    champion_promoted: false,
                    current_best_id: Some(cid),
                    is_time_metric: true,
                },
            ) {
                saw_drift = true;
            }
        }
        assert!(saw_drift, "expected drift recalibration");
        assert_eq!(gov.progress.best_score, Some(10.0));
        assert!(gov.anchor_ref_ms.unwrap() > 14.0);

        gov.task_profile = Some(super::super::supernet::TaskProfile {
            incumbent_steady_ms: Some(1665.5),
            target_steady_ms: Some(50.0),
            gap_ratio_eta: Some(33.31),
            supernet_tier: SupernetTier::ConceptDiscovery,
            notes: vec!["gap_ratio_eta=33.31x routed to concept_discovery".to_owned()],
            ..Default::default()
        });
        gov.adaptive_arch.saturation.valid_evals_since_champion = 4;
        gov.adaptive_arch.saturation.reason =
            "gap_ratio_eta=33.31x > 1.35x: algorithm gap remains open".to_owned();
        gov.update_true_supernet_on_commit(super::super::supernet_ops::SupernetCommitUpdate {
            slot: 0,
            parent_id: None,
            child_id: cid,
            op_used: None,
            supernet_context: None,
            paradigm_label: "test",
            compile_tax_pct: 5.0,
            bitwise_density: 0.2,
            accepted: true,
            champion_promoted: true,
            improved_parent: true,
            novel_niche: false,
            valid_measurement: true,
            rel_gain: 0.5,
            cost_usd: 0.01,
            runtime_ms: 46.76,
            pregate_rejected: false,
        });
        let tp = gov.task_profile.as_ref().expect("task_profile present");
        assert!((tp.gap_ratio_eta.unwrap() - (46.76 / 50.0)).abs() < 1e-6);
        assert_eq!(tp.supernet_tier, SupernetTier::LockDefense);
        assert!(
            !gov.adaptive_arch.saturation.reason.contains("33.31"),
            "stale eta must not linger in saturation.reason: {}",
            gov.adaptive_arch.saturation.reason
        );
    }
}

#[tokio::test]
async fn sync_budget_usage_enforces_max_cost_preserves_terminal_status_and_tracks_tpe_stamp() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-track-c-budget-tpe-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempDirGuard(dir.clone());
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        max_cost_usd: Some(5.0),
        run_name: Some("budget-tpe".to_owned()),
        ..EvolutionConfig::default()
    };
    let handle = super::super::EngineHandle::init_run(cfg)
        .await
        .expect("init_run");
    let (run_id, persistence) = {
        let gov = handle.inner.lock().await;
        (gov.run_id().clone(), gov.persistence.clone())
    };

    for preserved in ["completed", "paused"] {
        let mut rec = persistence
            .get_run(run_id.clone())
            .await
            .expect("get_run")
            .expect("run exists");
        rec.status = preserved.to_owned();
        persistence.upsert_run(rec).await.expect("set status");
        handle.sync_budget_usage(100, 1.0).await;
        let after = persistence
            .get_run(run_id.clone())
            .await
            .expect("get_run")
            .expect("run exists");
        assert_eq!(
            after.status, preserved,
            "sync_budget_usage must preserve {preserved} status"
        );
    }

    let stamp_before = Governor::query_db_stamp(&persistence, &run_id)
        .await
        .expect("stamp before tpe");
    assert!(stamp_before.2.contains("|tpe:0:-1:0"));
    persistence
        .upsert_tpe_trial(
            run_id.clone(),
            crate::model::TpeTrial {
                trial_id: 0,
                params: BTreeMap::new(),
                score: None,
                state: crate::model::EvalStatus::Pending,
            },
            None,
        )
        .await
        .expect("insert tpe trial");
    let stamp_inserted = Governor::query_db_stamp(&persistence, &run_id)
        .await
        .expect("stamp after tpe insert");
    assert_ne!(stamp_before, stamp_inserted);
    assert!(stamp_inserted.2.contains("|tpe:1:0:7"));

    persistence
        .upsert_tpe_trial(
            run_id.clone(),
            crate::model::TpeTrial {
                trial_id: 0,
                params: BTreeMap::new(),
                score: Some(1.0),
                state: crate::model::EvalStatus::TimedOut,
            },
            None,
        )
        .await
        .expect("update tpe trial");
    let stamp_updated = Governor::query_db_stamp(&persistence, &run_id)
        .await
        .expect("stamp after tpe update");
    assert_ne!(stamp_inserted, stamp_updated);
    assert!(stamp_updated.2.contains("|tpe:1:0:9"));

    handle.sync_budget_usage(150, 5.0).await;
    let halted_rec = persistence
        .get_run(run_id.clone())
        .await
        .expect("get_run")
        .expect("run exists");
    assert_eq!(halted_rec.status, "halted");
    let inner = handle.inner.lock().await;
    assert!(inner.hard_stops.halted);
    assert!(
        inner
            .hard_stops
            .halt_reason
            .as_deref()
            .is_some_and(|r| r.contains("max_cost_usd reached"))
    );
}

#[tokio::test]
async fn drift_guard_skips_dimensionless_maximize_scores() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-track-c-drift-guard-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir,
        ..EvolutionConfig::default()
    };
    cfg.metrology.enable_drift_detector = true;
    let mut gov = Governor::init_run(cfg).await.expect("init_run");
    let cid = CandidateId::new();

    let score_only = crate::model::MeasurementTensor {
        scalar_scores: BTreeMap::from([("combined_score".to_owned(), 0.92)]),
        paired_baseline_samples: vec![0.85, 0.86],
        runtime_ms: None,
        ..Default::default()
    };
    assert!(!super::super::supernet_ops::has_time_dimensioned_metric(
        &score_only
    ));
    assert!(!gov.check_baseline_drift_on_commit_for_champion(
        super::super::supernet_ops::DriftAnchorCheck {
            paired_baseline_samples: &score_only.paired_baseline_samples,
            candidate_samples: &[],
            prev_best_id: Some(cid),
            champion_promoted: false,
            current_best_id: Some(cid),
            is_time_metric: false,
        }
    ));
    assert!(
        gov.anchor_ref_ms.is_none(),
        "dimensionless score evaluator must not populate anchor_ref_ms"
    );

    let timed = crate::model::MeasurementTensor {
        scalar_scores: BTreeMap::from([("net_cpu_us".to_owned(), 1200.0)]),
        ..Default::default()
    };
    assert!(super::super::supernet_ops::has_time_dimensioned_metric(
        &timed
    ));
}
