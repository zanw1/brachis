//! Regression tests for `brachis-ui` view models: paradigm/phase telemetry, legacy DB
//! compatibility, Pareto objective directions, crash-stub filtering, BlobStore loading,
//! Champion curve gating, budget accounting, and bandit state decoding.

mod common;

use std::collections::BTreeMap;

use brachis_core::ParadigmScheduler;
use brachis_core::config::{EvolutionConfig, Preset};
use brachis_core::model::{
    AcceptanceState, CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks,
    IslandId, MeasurementTensor, ParadigmAttempt, ParadigmStatus, Program, RunId, SearchMode,
    VariationOpKind,
};
use brachis_core::storage::blobs::BlobStore;
use brachis_core::storage::sqlite::{ParetoRow, RunRecord, SqliteStore};
use brachis_core::{
    AttributionOutcome, AttributionVerdict, ChangeManifest, FinalRegimeSpec, PredictedDirection,
    SupernetTier, TaskProfile,
};
use brachis_ui::{UiState, router};
use chrono::Utc;
use common::{TestDir, seed_wal_db, spawn_server};
use serde_json::{Value, json};

#[tokio::test]
async fn snapshot_and_insights_expose_paradigm_and_phase_fields() {
    let tmp = TestDir::new("brachis-ui-paradigm");
    let db_path = tmp
        .path()
        .join("runs")
        .join("run-paradigm")
        .join("brachis.db");
    let seeded = seed_wal_db(&db_path, tmp.path(), "run-paradigm");
    assert_ne!(seeded.seed_id, seeded.child_id);

    // Populate phase_breakdown_ms, compile_tax_ms, search_mode, paradigm_scheduler_state, and paradigm_ledger.
    let store = SqliteStore::open(&db_path).expect("reopen wal db");
    let run_id = RunId::from_slug(&seeded.run_id);
    let mut best = store
        .get_candidate(seeded.merge_id, None)
        .expect("get merge")
        .expect("merge exists");
    best.paradigm = Some("simd_tiled".to_owned());
    best.search_mode = Some(SearchMode::StructuralRefactor);
    if let Some(rep) = best.eval_report.as_mut() {
        rep.measurements.phase_breakdown_ms = BTreeMap::from([
            ("compile_ms".to_owned(), 25.0),
            ("kernel_ms".to_owned(), 75.0),
        ]);
        rep.measurements.compile_tax_ms = Some(25.0);
    }
    store
        .upsert_candidate(&best, None)
        .expect("update merge candidate");

    let mut sched = ParadigmScheduler::new();
    sched.set_pivot_cadence(6);
    sched.set_evals_since_pivot(6);
    store
        .upsert_bandit_state(
            &run_id,
            "paradigm_scheduler_state",
            &serde_json::to_value(&sched).expect("serialize scheduler"),
        )
        .expect("upsert paradigm_scheduler_state");

    let now = Utc::now();
    store
        .insert_paradigm_attempt(
            &run_id,
            &ParadigmAttempt {
                id: "pa-won".to_owned(),
                run_id: seeded.run_id.clone(),
                paradigm: "simd_tiled".to_owned(),
                search_mode: Some(SearchMode::StructuralRefactor),
                hypothesis: "Vectorize inner accumulator".to_owned(),
                candidate_id: Some(seeded.merge_id.to_string()),
                status: ParadigmStatus::Won,
                baseline_score: Some(1.0),
                achieved_score: Some(1.42),
                bottleneck_delta: Some("-49% kernel".to_owned()),
                failure_reason: None,
                evidence_summary: Some("Passed full suite".to_owned()),
                created_at: now,
            },
        )
        .expect("insert won attempt");
    store
        .insert_paradigm_attempt(
            &run_id,
            &ParadigmAttempt {
                id: "pa-refuted".to_owned(),
                run_id: seeded.run_id.clone(),
                paradigm: "lookup_table".to_owned(),
                search_mode: Some(SearchMode::ArchitecturalPivot),
                hypothesis: "Replace math with 16MB LUT".to_owned(),
                candidate_id: Some(seeded.rejected_id.to_string()),
                status: ParadigmStatus::Refuted,
                baseline_score: Some(1.0),
                achieved_score: Some(0.92),
                bottleneck_delta: Some("+30% cache miss".to_owned()),
                failure_reason: Some("L3 thrashing exceeded compute savings".to_owned()),
                evidence_summary: Some("3/3 runs regressed".to_owned()),
                created_at: now,
            },
        )
        .expect("insert refuted attempt");
    store
        .insert_paradigm_attempt(
            &run_id,
            &ParadigmAttempt {
                id: "pa-abandoned".to_owned(),
                run_id: seeded.run_id.clone(),
                paradigm: "gpu_offload".to_owned(),
                search_mode: Some(SearchMode::ArchitecturalPivot),
                hypothesis: "Offload tiny kernel to GPU".to_owned(),
                candidate_id: None,
                status: ParadigmStatus::Abandoned,
                baseline_score: Some(1.0),
                achieved_score: None,
                bottleneck_delta: None,
                failure_reason: Some("Transfer latency dominated".to_owned()),
                evidence_summary: None,
                created_at: now,
            },
        )
        .expect("insert abandoned attempt");
    drop(store);

    // Seed a second run without `paradigm_scheduler_state` to verify fallback to candidate.search_mode
    // and `phase_breakdown_state` in `bandit_states`.
    let fb_db = tmp
        .path()
        .join("runs")
        .join("run-fallback")
        .join("brachis.db");
    let fb = seed_wal_db(&fb_db, tmp.path(), "run-fallback");
    let fb_store = SqliteStore::open(&fb_db).expect("reopen fallback db");
    let fb_run_id = RunId::from_slug(&fb.run_id);
    let mut fb_best = fb_store
        .get_candidate(fb.merge_id, None)
        .expect("get fb merge")
        .expect("fb merge exists");
    fb_best.search_mode = Some(SearchMode::LocalTune);
    fb_store
        .upsert_candidate(&fb_best, None)
        .expect("update fb merge");
    fb_store
        .upsert_bandit_state(
            &fb_run_id,
            "phase_breakdown_state",
            &json!({
                "phase_breakdown_ms": { "compile": 40.0, "run": 60.0 },
                "compile_tax_ms": 40.0
            }),
        )
        .expect("upsert phase_breakdown_state");
    drop(fb_store);

    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;
    let client = reqwest::Client::new();

    // Primary run: scheduler-derived search_mode + candidate phase breakdown + filtered dead_ends.
    let snap: Value = client
        .get(format!("{base}/api/runs/{}/snapshot", seeded.run_id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(snap["search_mode"], "architectural_pivot");
    assert_eq!(snap["phase_breakdown_ms"]["compile_ms"], 25.0);
    assert_eq!(snap["phase_breakdown_ms"]["kernel_ms"], 75.0);
    let tax = snap["compile_tax_pct"]
        .as_f64()
        .expect("compile_tax_pct present");
    assert!((tax - 25.0).abs() < 1e-6, "expected 25.0%, got {tax}");

    let ins: Value = client
        .get(format!("{base}/api/runs/{}/insights", seeded.run_id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let dead_ends = ins["dead_ends"].as_array().expect("dead_ends array");
    assert_eq!(
        dead_ends.len(),
        2,
        "only refuted and abandoned attempts should appear"
    );
    let refuted = dead_ends
        .iter()
        .find(|d| d["id"] == "pa-refuted")
        .expect("refuted row");
    assert_eq!(refuted["paradigm"], "lookup_table");
    assert_eq!(refuted["search_mode"], "architectural_pivot");
    assert_eq!(refuted["status"], "refuted");
    assert_eq!(refuted["baseline_score"], 1.0);
    assert_eq!(refuted["achieved_score"], 0.92);
    assert!((refuted["delta"].as_f64().unwrap() - (-0.08)).abs() < 1e-6);
    assert_eq!(refuted["hypothesis"], "Replace math with 16MB LUT");
    assert_eq!(
        refuted["failure_reason"],
        "L3 thrashing exceeded compute savings"
    );
    assert_eq!(refuted["evidence_summary"], "3/3 runs regressed");
    assert!(refuted["created_at"].is_string());

    let abandoned = dead_ends
        .iter()
        .find(|d| d["id"] == "pa-abandoned")
        .expect("abandoned row");
    assert_eq!(abandoned["status"], "abandoned");
    assert!(abandoned["delta"].is_null());

    // Fallback run: candidate.search_mode + bandit_states phase_breakdown_state.
    let fb_snap: Value = client
        .get(format!("{base}/api/runs/{}/snapshot", fb.run_id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fb_snap["search_mode"], "local_tune");
    assert_eq!(fb_snap["phase_breakdown_ms"]["compile"], 40.0);
    assert_eq!(fb_snap["phase_breakdown_ms"]["run"], 60.0);
    let fb_tax = fb_snap["compile_tax_pct"]
        .as_f64()
        .expect("fallback compile_tax_pct");
    assert!((fb_tax - 40.0).abs() < 1e-6, "expected 40.0%, got {fb_tax}");
}

#[tokio::test]
async fn legacy_db_without_paradigm_ledger_serves_empty_paradigm_fields() {
    let tmp = TestDir::new("brachis-ui-legacy");
    let db_path = tmp
        .path()
        .join("runs")
        .join("run-legacy")
        .join("brachis.db");
    let seeded = seed_wal_db(&db_path, tmp.path(), "run-legacy");

    // Simulate legacy DB by dropping paradigm_ledger (read-only open skips DDL migrations).
    let store = SqliteStore::open(&db_path).expect("reopen wal db");
    store
        .connection()
        .execute_batch("DROP TABLE paradigm_ledger;")
        .expect("drop paradigm_ledger");
    drop(store);

    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;
    let client = reqwest::Client::new();

    let snap_resp = client
        .get(format!("{base}/api/runs/{}/snapshot", seeded.run_id))
        .send()
        .await
        .expect("GET legacy snapshot");
    assert_eq!(snap_resp.status(), 200);
    let snap: Value = snap_resp.json().await.unwrap();
    assert!(snap["search_mode"].is_null());
    assert_eq!(snap["phase_breakdown_ms"], json!({}));
    assert!(snap["compile_tax_pct"].is_null());

    let ins_resp = client
        .get(format!("{base}/api/runs/{}/insights", seeded.run_id))
        .send()
        .await
        .expect("GET legacy insights");
    assert_eq!(ins_resp.status(), 200);
    let ins: Value = ins_resp.json().await.unwrap();
    assert_eq!(ins["dead_ends"], json!([]));
}

#[tokio::test]
async fn pareto_fallback_minimizes_code_bytes_and_cpu_while_maximizing_score() {
    let tmp = TestDir::new("brachis-ui-pareto-dir");
    let db_path = tmp
        .path()
        .join("runs")
        .join("run-pareto")
        .join("brachis.db");
    let seeded = seed_wal_db(&db_path, tmp.path(), "run-pareto");

    let store = SqliteStore::open(&db_path).expect("open db");
    // Clear persisted pareto_frontier so UI computes fallback Pareto frontier from candidates.
    store
        .connection()
        .execute("DELETE FROM pareto_frontier", [])
        .expect("clear pareto_frontier");

    let run_id = RunId::from_slug(&seeded.run_id);
    // Delete seeded candidates and insert 3 controlled candidates:
    // - A: score=10.0, code_bytes=100 (non-dominated: highest score AND smallest)
    // - B: score=8.0,  code_bytes=50  (non-dominated: smaller code_bytes than A)
    // - C: score=8.0,  code_bytes=500 (DOMINATED by A: worse score AND larger code_bytes!)
    store
        .connection()
        .execute("DELETE FROM candidates", [])
        .expect("clear candidates");

    let mk = |score: f64, code_bytes: f64, cpu_us: f64| {
        let mut p = Program {
            id: CandidateId::new(),
            run_id: run_id.clone(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            generation: 1,
            iteration_found: 1,
            code: "x".repeat(code_bytes as usize),
            language: "python".into(),
            code_hash: format!("h-{score}-{code_bytes}"),
            git_oid: None,
            metrics: BTreeMap::from([
                ("combined_score".into(), score),
                ("code_bytes".into(), code_bytes),
                ("cpu_us".into(), cpu_us),
            ]),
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
            acceptance: AcceptanceState::Champion,
            tokens_used: None,
            changes_description: None,
            tpe_params: None,
            migrated_from_island: None,
            migration_reason: None,
            metadata: BTreeMap::new(),
            created_at: Utc::now(),
        };
        p.eval_report = Some(EvalReport {
            candidate_id: p.id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(score),
            measurements: MeasurementTensor {
                scalar_scores: p.metrics.clone(),
                runtime_ms: Some(cpu_us / 1000.0),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        });
        p
    };

    let cand_a = mk(10.0, 100.0, 1000.0);
    let cand_b = mk(8.0, 50.0, 500.0);
    let cand_c = mk(8.0, 500.0, 2000.0);
    for c in [&cand_a, &cand_b, &cand_c] {
        store.upsert_candidate(c, None).expect("upsert candidate");
    }
    drop(store);

    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;
    let client = reqwest::Client::new();
    let pareto: Value = client
        .get(format!("{base}/api/runs/{}/pareto", seeded.run_id))
        .send()
        .await
        .expect("GET pareto")
        .json()
        .await
        .expect("pareto json");

    assert_eq!(pareto["source"], "computed");
    let pts = pareto["candidates"].as_array().expect("pareto candidates");
    let front_ids: Vec<&str> = pts
        .iter()
        .filter(|p| p["is_frontier"] == true)
        .filter_map(|p| p["candidate_id"].as_str())
        .collect();
    assert!(
        front_ids.contains(&cand_a.id.to_string().as_str()),
        "cand_a (high score, moderate size) must be on frontier: {pts:?}"
    );
    assert!(
        front_ids.contains(&cand_b.id.to_string().as_str()),
        "cand_b (smallest code_bytes/cpu_us) must be on frontier: {pts:?}"
    );
    assert!(
        !front_ids.contains(&cand_c.id.to_string().as_str()),
        "cand_c (lower score AND larger code_bytes/cpu_us) must be dominated: {pts:?}"
    );
}

#[tokio::test]
async fn remediation_ui_blobstore_champion_curve_pareto_bandits_and_budget() {
    let tmp = TestDir::new("brachis-ui-rem");
    let run_slug = "run-ui-rem";
    let run_dir = tmp.path().join("runs").join(run_slug);
    let db_path = run_dir.join("brachis.db");
    let blobs = BlobStore::at_dir(run_dir.join("blobs")).expect("blobs");
    let store = SqliteStore::open(&db_path).expect("open sqlite");
    let run_id = RunId::from_slug(run_slug);
    let now = Utc::now();

    let cfg = EvolutionConfig {
        max_total_tokens: Some(50_000),
        ..EvolutionConfig::default()
    };
    store
        .upsert_run(&RunRecord {
            id: run_id.clone(),
            name: Some(run_slug.into()),
            preset: "hybrid".into(), // legacy alias must normalize to "adaptive"
            status: "running".into(),
            config: cfg,
            workspace_dir: tmp.path().display().to_string(),
            baseline_score: Some(5.0),
            best_score: Some(10.0),
            best_candidate_id: None,
            iteration: 3,
            max_iterations: 10,
            total_evaluations: 3,
            accepted_count: 2,
            rejected_count: 1,
            stagnation_steps: 0,
            total_cost_usd: 0.1,
            git_accepted_oid: None,
            created_at: now,
            updated_at: now,
        })
        .expect("upsert run");

    // 1. >64 KiB Champion candidate stored via BlobStore with multi-file + paradigm fields + typed tokens_used.
    let big_id = CandidateId::new();
    let big_code = format!("# {}\ndef solve(): return 10\n", "a".repeat(70_000));
    let mut big = Program {
        id: big_id,
        run_id: run_id.clone(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: 0,
        code: big_code.clone(),
        language: "python".into(),
        code_hash: "big-champ".into(),
        git_oid: None,
        metrics: BTreeMap::from([
            ("combined_score".into(), 10.0),
            ("code_bytes".into(), 100.0),
        ]),
        features: BTreeMap::new(),
        eval_report: Some(EvalReport {
            candidate_id: big_id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(10.0),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([
                    ("combined_score".into(), 10.0),
                    ("code_bytes".into(), 100.0),
                ]),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: now,
            error_message: None,
        }),
        variation_op: Some(VariationOpKind::Seed),
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::from([("main.py".into(), big_code)]),
        entrypoint_path: Some("main.py".into()),
        paradigm: Some("simd-blocking".into()),
        search_mode: Some(SearchMode::ArchitecturalPivot),
        branch_index: Some(1),
        acceptance: AcceptanceState::Champion,
        tokens_used: Some(1234),
        changes_description: Some("seed champion".into()),
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: now,
    };
    store
        .upsert_candidate(&big, Some(&blobs))
        .expect("upsert big champ");

    // 2. Fast-tier SteppingStone scoring 99.0 MUST NOT advance Champion incumbent_score / is_new_best!
    let fast_id = CandidateId::new();
    big.id = fast_id;
    big.code = "def solve(): return 99\n".into();
    big.code_hash = "fast-stone".into();
    big.iteration_found = 1;
    big.acceptance = AcceptanceState::SteppingStone;
    big.tokens_used = Some(500);
    big.candidate_files.clear();
    big.metrics = BTreeMap::from([
        ("combined_score".into(), 99.0),
        ("code_bytes".into(), 500.0),
    ]);
    big.eval_report = Some(EvalReport {
        candidate_id: fast_id,
        status: EvalStatus::Passed,
        tier: EvalTier::Fast,
        primary_score: Some(99.0),
        measurements: MeasurementTensor {
            scalar_scores: big.metrics.clone(),
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 1,
        evaluated_at: now,
        error_message: None,
    });
    store
        .upsert_candidate(&big, Some(&blobs))
        .expect("upsert fast stone");

    // 3. Rejected candidate scoring 200.0 MUST be excluded from top_candidates!
    let rej_id = CandidateId::new();
    big.id = rej_id;
    big.code_hash = "rej".into();
    big.iteration_found = 2;
    big.acceptance = AcceptanceState::Rejected;
    big.tokens_used = Some(266);
    big.metrics = BTreeMap::from([
        ("combined_score".into(), 200.0),
        ("code_bytes".into(), 900.0),
    ]);
    big.eval_report = Some(EvalReport {
        candidate_id: rej_id,
        status: EvalStatus::Rejected,
        tier: EvalTier::Full,
        primary_score: Some(200.0),
        measurements: MeasurementTensor {
            scalar_scores: big.metrics.clone(),
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 1,
        evaluated_at: now,
        error_message: Some("rejected".into()),
    });
    store
        .upsert_candidate(&big, Some(&blobs))
        .expect("upsert rejected");

    // Persist a stale persisted Pareto row where code_bytes=500 wrongly beat code_bytes=100; UI must reconcile!
    store
        .replace_pareto_frontier(
            &run_id,
            "objective",
            &[ParetoRow {
                run_id: run_id.clone(),
                frontier_type: "objective".into(),
                frontier_key: "objective:code_bytes".into(),
                candidate_id: fast_id,
                score: Some(99.0),
                objective_values: BTreeMap::from([("code_bytes".into(), 500.0)]),
                updated_at: now,
            }],
        )
        .expect("replace pareto");

    // Persist FixedWeighted ("p"/"n_pulls") and DecayedMagnitudeUcb (no "arm_names") bandit states.
    store
        .upsert_bandit_state(
            &run_id,
            "fixed_weighted",
            &json!({ "arm_names": ["diff", "explore"], "p": [0.7, 0.3], "n_pulls": [14.0, 6.0] }),
        )
        .expect("upsert fixed_weighted");
    store
        .upsert_bandit_state(
            &run_id,
            "decayed_magnitude_ucb",
            &json!({ "raw_visits": [5.0, 3.0], "decayed_rewards": [2.5, 0.9], "decayed_visits": [4.0, 2.0], "best_per_arm": [10.0, 8.0] }),
        )
        .expect("upsert decayed_ucb");
    drop(store);

    // Also verify pointing UiState directly at the `.db` file still resolves sibling BlobStore cleanly.
    let base = spawn_server(router(UiState::from_state_dir(&db_path))).await;
    let client = reqwest::Client::new();

    // Verify Snapshot: BlobStore restored acceptance, Champion curve ignores Fast stone, top_candidates excludes Rejected, budget reads max_total_tokens.
    let snap: Value = client
        .get(format!("{base}/api/runs/{run_slug}/snapshot"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(snap["run"]["preset"], "adaptive");
    assert_eq!(snap["budget"]["max_total_tokens"], 50_000);
    assert_eq!(snap["budget"]["total_tokens"], 2_000);
    let curve = snap["curve"].as_array().unwrap();
    assert_eq!(curve[0]["gate_label"], "Champion");
    assert_eq!(curve[0]["is_new_best"], true);
    assert_eq!(curve[1]["gate_label"], "SteppingStone");
    assert_eq!(curve[1]["is_new_best"], false);
    assert_eq!(curve[1]["incumbent_score"], 10.0);
    assert_eq!(curve[2]["gate_label"], "Rejected");
    let top_ids: Vec<&str> = snap["top_candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["id"].as_str())
        .collect();
    assert!(
        !top_ids.contains(&rej_id.to_string().as_str()),
        "rejected candidate must not appear in top_candidates"
    );

    // Verify ProgramDetailDto exposes candidate_files, entrypoint_path, paradigm, search_mode, branch_index, acceptance.
    let detail: Value = client
        .get(format!("{base}/api/runs/{run_slug}/programs/{big_id}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(detail["entrypoint_path"], "main.py");
    assert_eq!(detail["paradigm"], "simd-blocking");
    assert_eq!(detail["search_mode"], "architectural_pivot");
    assert_eq!(detail["branch_index"], 1);
    assert_eq!(detail["acceptance"], "champion");
    assert!(detail["candidate_files"]["main.py"].is_string());

    // Verify persisted Pareto reconciles minimize direction on code_bytes & returns objective_directions.
    let pareto: Value = client
        .get(format!("{base}/api/runs/{run_slug}/pareto"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(pareto["source"], "persisted");
    assert_eq!(pareto["objective_directions"]["code_bytes"], "minimize");
    let front_ids: Vec<&str> = pareto["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["is_frontier"] == true)
        .filter_map(|c| c["candidate_id"].as_str())
        .collect();
    assert!(
        front_ids.contains(&big_id.to_string().as_str()),
        "code_bytes=100 must win persisted minimize frontier: {pareto:?}"
    );
    assert!(
        !front_ids.contains(&fast_id.to_string().as_str()),
        "code_bytes=500 must not win persisted minimize frontier"
    );

    // Verify parse_bandit_state decodes FixedWeighted ("p"/"n_pulls") and DecayedMagnitudeUcb (no "arm_names").
    let bandit: Value = client
        .get(format!("{base}/api/runs/{run_slug}/bandit"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let scheds = bandit["schedulers"].as_array().unwrap();
    let fw = scheds
        .iter()
        .find(|s| s["name"] == "fixed_weighted")
        .expect("fixed_weighted");
    assert_eq!(fw["arms"].as_array().unwrap().len(), 2);
    assert_eq!(fw["arms"][0]["score"], 0.7);
    assert_eq!(fw["arms"][0]["n_completed"], 14.0);
    let dm = scheds
        .iter()
        .find(|s| s["name"] == "decayed_magnitude_ucb")
        .expect("decayed_magnitude_ucb");
    assert_eq!(dm["arms"].as_array().unwrap().len(), 2);
    assert_eq!(dm["arms"][0]["name"], "island_0");
    assert_eq!(dm["arms"][0]["score"], 0.625);
}

#[tokio::test]
async fn failed_crash_candidate_never_evicts_valid_pareto_frontier_winner() {
    let tmp = TestDir::new("brachis-ui-pareto-crash");
    let run_slug = "pareto-crash-guard";
    let run_dir = tmp.path().join("runs").join(run_slug);
    let db_path = run_dir.join("brachis.db");
    let store = SqliteStore::open(&db_path).expect("open db");
    let blobs = BlobStore::open(tmp.path(), &RunId::from_slug(run_slug)).expect("blobs");
    let run_id = RunId::from_slug(run_slug);
    let now = Utc::now();

    store
        .upsert_run(&RunRecord {
            id: run_id.clone(),
            name: Some(run_slug.into()),
            preset: Preset::MicroKernel.to_string(),
            status: "running".into(),
            config: EvolutionConfig::default(),
            workspace_dir: tmp.path().display().to_string(),
            baseline_score: Some(10.0),
            best_score: Some(10.0),
            best_candidate_id: None,
            iteration: 2,
            max_iterations: 10,
            total_evaluations: 2,
            accepted_count: 1,
            rejected_count: 1,
            stagnation_steps: 0,
            total_cost_usd: 0.0,
            git_accepted_oid: None,
            created_at: now,
            updated_at: now,
        })
        .expect("upsert run");

    let valid_id = CandidateId::new();
    let mut valid = Program {
        id: valid_id,
        run_id: run_id.clone(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: 1,
        code: "def solve(x):\n    return x * 2\n".into(),
        language: "python".into(),
        code_hash: "valid-hash".into(),
        git_oid: None,
        metrics: BTreeMap::from([
            ("combined_score".into(), 10.0),
            ("runtime_ms".into(), 50.0),
            ("code_bytes".into(), 500.0),
        ]),
        features: BTreeMap::new(),
        eval_report: Some(EvalReport {
            candidate_id: valid_id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(10.0),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([
                    ("combined_score".into(), 10.0),
                    ("runtime_ms".into(), 50.0),
                    ("code_bytes".into(), 500.0),
                ]),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 50,
            evaluated_at: now,
            error_message: None,
        }),
        variation_op: Some(VariationOpKind::Seed),
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("main.py".into()),
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: AcceptanceState::Champion,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: now,
    };
    let crash_id = CandidateId::new();
    let crash = Program {
        id: crash_id,
        code: "syntax error(".into(),
        code_hash: "crash-hash".into(),
        iteration_found: 2,
        metrics: BTreeMap::from([
            ("combined_score".into(), 0.0),
            ("runtime_ms".into(), 1.0),
            ("code_bytes".into(), 10.0),
        ]),
        eval_report: Some(EvalReport {
            candidate_id: crash_id,
            status: EvalStatus::Failed,
            tier: EvalTier::Full,
            primary_score: Some(0.0),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([
                    ("combined_score".into(), 0.0),
                    ("runtime_ms".into(), 1.0),
                    ("code_bytes".into(), 10.0),
                ]),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: now,
            error_message: Some("SyntaxError".into()),
        }),
        acceptance: AcceptanceState::Rejected,
        ..valid.clone()
    };
    valid.acceptance = AcceptanceState::Champion;
    store.upsert_candidate(&valid, Some(&blobs)).unwrap();
    store.upsert_candidate(&crash, Some(&blobs)).unwrap();

    // 1. Computed mode (no persisted pareto rows): crash stub (runtime_ms=1, code_bytes=10) must NOT win!
    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;
    let client = reqwest::Client::new();
    let computed: Value = client
        .get(format!("{base}/api/runs/{run_slug}/pareto"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(computed["source"], "computed");
    let comp_winners: Vec<&str> = computed["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["is_frontier"] == true)
        .filter_map(|c| c["candidate_id"].as_str())
        .collect();
    assert!(comp_winners.contains(&valid_id.to_string().as_str()));
    assert!(
        !comp_winners.contains(&crash_id.to_string().as_str()),
        "failed crash candidate must NOT win computed Pareto frontier: {computed:?}"
    );

    // 2. Persisted mode: crash stub must NOT evict valid candidate from persisted runtime_ms/code_bytes frontier!
    store
        .replace_pareto_frontier(
            &run_id,
            "objective",
            &[ParetoRow {
                run_id: run_id.clone(),
                frontier_type: "objective".into(),
                frontier_key: "objective:runtime_ms".into(),
                candidate_id: valid_id,
                score: Some(10.0),
                objective_values: BTreeMap::from([
                    ("combined_score".into(), 10.0),
                    ("runtime_ms".into(), 50.0),
                    ("code_bytes".into(), 500.0),
                ]),
                updated_at: now,
            }],
        )
        .unwrap();

    let persisted: Value = client
        .get(format!("{base}/api/runs/{run_slug}/pareto"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(persisted["source"], "persisted");
    let pers_winners: Vec<&str> = persisted["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["is_frontier"] == true)
        .filter_map(|c| c["candidate_id"].as_str())
        .collect();
    assert!(
        pers_winners.contains(&valid_id.to_string().as_str()),
        "valid candidate must stay on persisted Pareto frontier: {persisted:?}"
    );
    assert!(
        !pers_winners.contains(&crash_id.to_string().as_str()),
        "failed crash candidate must NOT evict valid candidate in persisted mode: {persisted:?}"
    );

    // 3. Even if a stale persisted row pointed directly at crash_id, reconciliation must drop crash_id
    //    and promote the eligible valid_id winner for objective:runtime_ms.
    store
        .replace_pareto_frontier(
            &run_id,
            "objective",
            &[ParetoRow {
                run_id: run_id.clone(),
                frontier_type: "objective".into(),
                frontier_key: "objective:runtime_ms".into(),
                candidate_id: crash_id,
                score: Some(0.0),
                objective_values: BTreeMap::from([("runtime_ms".into(), 1.0)]),
                updated_at: now,
            }],
        )
        .unwrap();
    drop(store);

    let reconciled: Value = client
        .get(format!("{base}/api/runs/{run_slug}/pareto"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rec_winners: Vec<&str> = reconciled["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["is_frontier"] == true)
        .filter_map(|c| c["candidate_id"].as_str())
        .collect();
    assert!(
        rec_winners.contains(&valid_id.to_string().as_str()),
        "valid candidate must replace stale persisted crash candidate: {reconciled:?}"
    );
    assert!(
        !rec_winners.contains(&crash_id.to_string().as_str()),
        "persisted crash candidate must be evicted: {reconciled:?}"
    );
}

#[tokio::test]
async fn four_presets_and_evolve_next_telemetry_surface_in_snapshot_and_architecture() {
    let tmp = TestDir::new("brachis-ui-next");
    let client = reqwest::Client::new();

    // Verify all 4 canonical Preset variants round-trip cleanly through RunSummaryDto & ArchitectureViewDto.
    for (idx, preset) in Preset::all().iter().enumerate() {
        let slug = format!("preset-run-{idx}");
        let db_path = tmp.path().join("runs").join(&slug).join("brachis.db");
        let store = SqliteStore::open(&db_path).expect("open preset sqlite");
        let run_id = RunId::from_slug(&slug);
        let now = Utc::now();
        let mut cfg = EvolutionConfig::default();
        cfg.apply_preset(*preset);
        store
            .upsert_run(&RunRecord {
                id: run_id,
                name: Some(slug),
                preset: preset.to_string(),
                status: "running".into(),
                config: cfg,
                workspace_dir: tmp.path().display().to_string(),
                baseline_score: None,
                best_score: None,
                best_candidate_id: None,
                iteration: 0,
                max_iterations: 10,
                total_evaluations: 0,
                accepted_count: 0,
                rejected_count: 0,
                stagnation_steps: 0,
                total_cost_usd: 0.0,
                git_accepted_oid: None,
                created_at: now,
                updated_at: now,
            })
            .expect("upsert preset run");
    }

    // Seed a rich Brachis run with TaskProfile, FinalRegimeSpec, ChangeManifest, and AdaptiveArchController.
    let next_slug = "run-evolve-next";
    let next_db = tmp.path().join("runs").join(next_slug).join("brachis.db");
    let store = SqliteStore::open(&next_db).expect("open next sqlite");
    let run_id = RunId::from_slug(next_slug);
    let now = Utc::now();

    let mut cfg = EvolutionConfig::default();
    cfg.apply_preset(Preset::Breakthrough);
    cfg.metrology.final_regime = Some(FinalRegimeSpec {
        dev_invocations: 1,
        dev_instances_per_file: 10,
        final_invocations: 10,
        final_instances_per_file: 10,
        gvisor_multiplier: 1.0,
        ..FinalRegimeSpec::default()
    });
    cfg.metrology.rival_steady_ms = Some(1000.0);
    cfg.metrology.rival_submitted_earlier = false;

    let base_id = CandidateId::new();
    let best_id = CandidateId::new();

    store
        .upsert_run(&RunRecord {
            id: run_id.clone(),
            name: Some("Evolve Next Demo".into()),
            preset: Preset::Breakthrough.to_string(),
            status: "running".into(),
            config: cfg,
            workspace_dir: tmp.path().display().to_string(),
            baseline_score: Some(1.0),
            best_score: Some(2.5),
            best_candidate_id: Some(best_id),
            iteration: 2,
            max_iterations: 20,
            total_evaluations: 2,
            accepted_count: 2,
            rejected_count: 0,
            stagnation_steps: 0,
            total_cost_usd: 0.25,
            git_accepted_oid: None,
            created_at: now,
            updated_at: now,
        })
        .expect("upsert next run");

    let base_prog = Program {
        id: base_id,
        run_id: run_id.clone(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: 0,
        code: "def solve(x): return x\n".into(),
        language: "python".into(),
        code_hash: "base-next".into(),
        git_oid: None,
        metrics: BTreeMap::from([
            ("combined_score".into(), 1.0),
            ("solve_net_ms".into(), 120.0),
        ]),
        features: BTreeMap::new(),
        eval_report: Some(EvalReport {
            candidate_id: base_id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(1.0),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([("solve_net_ms".into(), 120.0)]),
                phase_breakdown_ms: BTreeMap::from([("solve_net_ms".into(), 120.0)]),
                runtime_ms: Some(150.0),
                compile_tax_ms: Some(30.0),
                cost_usd: Some(0.10),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 150,
            evaluated_at: now,
            error_message: None,
        }),
        variation_op: Some(VariationOpKind::Seed),
        migrant: false,
        offspring_count: 1,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: Some(SearchMode::Diagnose),
        branch_index: None,
        acceptance: AcceptanceState::Champion,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: now,
    };

    let manifest = ChangeManifest {
        target_phase_or_cluster: "phase:solve_net_ms".into(),
        predicted_metric: "solve_net_ms".into(),
        predicted_direction: PredictedDirection::Decrease,
        min_expected_delta_pct: 20.0,
        causal_mechanism: "Replace O(n^2) scan with GF(2) bitboard shifts".into(),
    };
    let best_prog = Program {
        id: best_id,
        parent_id: Some(base_id),
        generation: 1,
        iteration_found: 1,
        code_hash: "best-next".into(),
        metrics: BTreeMap::from([
            ("combined_score".into(), 2.5),
            ("solve_net_ms".into(), 45.0),
        ]),
        eval_report: Some(EvalReport {
            candidate_id: best_id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(2.5),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([("solve_net_ms".into(), 45.0)]),
                phase_breakdown_ms: BTreeMap::from([("solve_net_ms".into(), 45.0)]),
                runtime_ms: Some(55.0),
                compile_tax_ms: Some(10.0),
                cost_usd: Some(0.15),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 55,
            evaluated_at: now,
            error_message: None,
        }),
        variation_op: Some(VariationOpKind::Diff),
        offspring_count: 0,
        search_mode: Some(SearchMode::ArchitecturalPivot),
        metadata: BTreeMap::from([(
            "change_manifest".into(),
            serde_json::to_value(&manifest).expect("serialize manifest"),
        )]),
        ..base_prog.clone()
    };

    store
        .upsert_candidate(&base_prog, None)
        .expect("upsert base");
    store
        .upsert_candidate(&best_prog, None)
        .expect("upsert best");

    let task_profile = TaskProfile {
        problem_keywords: vec!["gf2".into(), "grid".into()],
        compile_tax_pct: 18.2,
        instance_count: 10,
        instance_cost_cv: 0.2,
        is_grid_or_gf2: true,
        is_sparse_graph: false,
        max_integer_bits: 64,
        incumbent_steady_ms: Some(55.0),
        target_steady_ms: Some(100.0),
        gap_ratio_eta: Some(0.55),
        supernet_tier: SupernetTier::LockDefense,
        recommended_mode: "breakthrough".into(),
        matched_card_ids: vec!["card_gf2".into()],
        notes: vec!["bitboard shift active".into()],
    };
    store
        .upsert_bandit_state(
            &run_id,
            "task_profile_state",
            &serde_json::to_value(&task_profile).expect("serialize task_profile"),
        )
        .expect("upsert task_profile");

    store
        .upsert_bandit_state(
            &run_id,
            "adaptive_arch",
            &json!({
                "enabled": true,
                "active_regime": "bitwise_numeric_kernel",
                "saturation": {
                    "valid_evals_since_champion": 1,
                    "pregate_rejected_streak": 0,
                    "valid_evaluations": 2,
                    "total_evaluations": 2,
                    "effective_eval_ratio": 1.0,
                    "recent_best_rel_gain": 1.5,
                    "advice": "continue",
                    "reason": "strong causal gain"
                }
            }),
        )
        .expect("upsert adaptive_arch");

    let mut supernet = brachis_core::supernet::TrueSupernetState::new();
    supernet.ebr.updates_applied = 7;
    supernet.ebr.delta_conv = 0.042;
    supernet.ebr.sxm_assigned_niches.insert("niche_a".into());
    supernet.ebr.sxm_assigned_niches.insert("niche_b".into());
    supernet.automaton.states.insert("eqsat:win".into());
    supernet.automaton.recent_trace.push("eqsat:win".into());
    supernet.dag_policy.updates_applied = 5;
    supernet.last_sampled = Some(brachis_core::supernet::SampledOperatorDag {
        active_operator: brachis_core::supernet::OperatorNode::AegraphEqSatSynthesize,
        ordered_nodes: vec![brachis_core::supernet::OperatorNode::AegraphEqSatSynthesize],
        edge_density: 0.0,
        early_exit_eligible: false,
        recommended_compute_tier: "fast".into(),
        action_probs: BTreeMap::new(),
        log_prob: 0.0,
    });
    supernet.strategy_space.descriptors.insert(
        best_id,
        brachis_core::supernet::StrategyDescriptor::new(
            "bitwise_stall",
            "aegraph_rewrite",
            "equality_saturation",
        ),
    );
    store
        .upsert_bandit_state(
            &run_id,
            "true_supernet_state",
            &serde_json::to_value(&supernet).expect("serialize true_supernet_state"),
        )
        .expect("upsert true_supernet_state");

    store
        .upsert_bandit_state(
            &run_id,
            "online_fdr_state",
            &json!({
                "config": { "alpha": 0.05, "alpha_max": 0.25, "gamma_exponent": 1.6 },
                "gamma_normalizer": 0.5,
                "state": {
                    "tests_run": 6,
                    "discoveries": 2,
                    "last_alpha_t": 0.015,
                    "last_e_value": 120.0,
                    "last_rejected": true,
                    "history_summary": []
                }
            }),
        )
        .expect("upsert online_fdr_state");

    store
        .upsert_bandit_state(
            &run_id,
            "e_detector_state",
            &json!({
                "sr": { "state": { "triggers_count": 1 } },
                "cusum": { "state": { "triggers_count": 2 } },
                "anchor_ref_ms": 12.5
            }),
        )
        .expect("upsert e_detector_state");

    store
        .upsert_bandit_state(
            &run_id,
            "final_sim_state",
            &json!({
                "local_dev_total_ms": 55.0,
                "local_final_total_ms": 550.0,
                "est_cloud_dev_ms": 55.0,
                "est_cloud_final_ms": 550.0,
                "est_cloud_dev_single_proc_ms": 55.0,
                "dev_compile_tax_pct": 18.2,
                "final_compile_tax_pct": 1.8,
                "dev_k100_trigger_prob": 0.0,
                "rival_cloud_ms": 1000.0,
                "rival_submitted_earlier": false,
                "final_win_prob": 0.98,
                "meets_confidence_gate": true,
                "warnings": []
            }),
        )
        .expect("upsert final_sim_state");
    drop(store);

    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;

    let runs: Vec<Value> = client
        .get(format!("{base}/api/runs"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    for preset in Preset::all() {
        let p_str = preset.to_string();
        assert!(
            runs.iter().any(|r| r["preset"] == p_str),
            "expected preset {p_str} in /api/runs: {runs:?}"
        );
    }

    let snap: Value = client
        .get(format!("{base}/api/runs/{next_slug}/snapshot"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(snap["run"]["preset"], "breakthrough");
    assert_eq!(snap["supernet_tier"], "lock_defense");
    assert!((snap["gap_ratio_eta"].as_f64().unwrap() - 0.55).abs() < 1e-6);
    assert!(snap["final_win_prob"].as_f64().unwrap() > 0.9);
    assert!(snap["roi_ms_per_usd"].as_f64().unwrap() > 0.0);
    assert_eq!(snap["attribution"]["outcome"], "confirmed_win");
    assert_eq!(snap["saturation_status"]["advice"], "continue");
    assert_eq!(snap["task_profile"]["is_grid_or_gf2"], true);
    assert_eq!(snap["supernet_summary"]["ebr_updates"], 7);
    assert!((snap["supernet_summary"]["ebr_delta_conv"].as_f64().unwrap() - 0.042).abs() < 1e-6);
    assert_eq!(snap["supernet_summary"]["asg_state_count"], 2);
    assert_eq!(snap["supernet_summary"]["asg_last_state"], "eqsat:win");
    assert_eq!(snap["supernet_summary"]["dag_policy_updates"], 5);
    assert_eq!(
        snap["supernet_summary"]["last_active_operator"],
        "aegraph_eq_sat_synthesize"
    );
    assert_eq!(snap["supernet_summary"]["strategy_candidate_count"], 1);
    assert_eq!(snap["supernet_summary"]["sxm_assigned_count"], 2);
    assert_eq!(snap["online_fdr_discoveries"], 2);
    assert!((snap["online_fdr_alpha_t"].as_f64().unwrap() - 0.015).abs() < 1e-6);
    assert_eq!(snap["online_fdr_tests_run"], 6);
    assert_eq!(snap["drift_triggers"], 3);
    assert!((snap["anchor_ref_ms"].as_f64().unwrap() - 12.5).abs() < 1e-6);

    let arch: Value = client
        .get(format!("{base}/api/runs/{next_slug}/architecture"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(arch["preset"], "breakthrough");
    assert_eq!(arch["supernet_tier"], "lock_defense");
    assert!((arch["gap_ratio_eta"].as_f64().unwrap() - 0.55).abs() < 1e-6);
    assert!(arch["final_win_prob"].as_f64().unwrap() > 0.9);
    assert!(arch["roi_ms_per_usd"].as_f64().unwrap() > 0.0);
    assert_eq!(arch["attribution"]["outcome"], "confirmed_win");
    assert_eq!(arch["saturation_status"]["advice"], "continue");
    assert_eq!(arch["task_profile"]["max_integer_bits"], 64);
    assert_eq!(arch["supernet_summary"]["ebr_updates"], 7);
    assert_eq!(
        arch["supernet_summary"]["last_active_operator"],
        "aegraph_eq_sat_synthesize"
    );
    assert_eq!(arch["online_fdr_discoveries"], 2);
    assert_eq!(arch["online_fdr_tests_run"], 6);
    assert_eq!(arch["drift_triggers"], 3);
    assert!((arch["anchor_ref_ms"].as_f64().unwrap() - 12.5).abs() < 1e-6);

    let prog: Value = client
        .get(format!("{base}/api/runs/{next_slug}/programs/{best_id}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(prog["attribution"]["outcome"], "confirmed_win");
    assert_eq!(
        AttributionOutcome::ConfirmedWin,
        serde_json::from_value::<AttributionVerdict>(json!({
            "outcome": prog["attribution"]["outcome"],
            "score_improved": prog["attribution"]["score_improved"],
            "prediction_hit": prog["attribution"]["prediction_hit"],
            "observed_metric": prog["attribution"]["observed_metric"],
            "baseline_value": prog["attribution"]["baseline_value"],
            "candidate_value": prog["attribution"]["candidate_value"],
            "observed_delta_pct": prog["attribution"]["observed_delta_pct"],
            "reason": prog["attribution"]["reason"],
        }))
        .unwrap()
        .outcome
    );
}
