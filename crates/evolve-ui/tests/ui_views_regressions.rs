//! Regression tests for `evolve-ui` view models: paradigm/phase telemetry, legacy DB
//! compatibility, Pareto objective directions, crash-stub filtering, BlobStore loading,
//! Champion curve gating, budget accounting, and bandit state decoding.

mod common;

use std::collections::BTreeMap;

use chrono::Utc;
use common::{TestDir, seed_wal_db, spawn_server};
use evolve_core::ParadigmScheduler;
use evolve_core::config::EvolutionConfig;
use evolve_core::model::{
    AcceptanceState, CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks,
    IslandId, MeasurementTensor, ParadigmAttempt, ParadigmStatus, Program, RunId, SearchMode,
    VariationOpKind,
};
use evolve_core::storage::blobs::BlobStore;
use evolve_core::storage::sqlite::{ParetoRow, RunRecord, SqliteStore};
use evolve_ui::{UiState, router};
use serde_json::{Value, json};

#[tokio::test]
async fn snapshot_and_insights_expose_paradigm_and_phase_fields() {
    let tmp = TestDir::new("evolve-ui-paradigm");
    let db_path = tmp
        .path()
        .join("runs")
        .join("run-paradigm")
        .join("evolve.db");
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
        .join("evolve.db");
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
    let tmp = TestDir::new("evolve-ui-legacy");
    let db_path = tmp.path().join("runs").join("run-legacy").join("evolve.db");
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
    let tmp = TestDir::new("evolve-ui-pareto-dir");
    let db_path = tmp.path().join("runs").join("run-pareto").join("evolve.db");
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
    let tmp = TestDir::new("evolve-ui-rem");
    let run_slug = "run-ui-rem";
    let run_dir = tmp.path().join("runs").join(run_slug);
    let db_path = run_dir.join("evolve.db");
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
            preset: "hybrid".into(),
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
    let tmp = TestDir::new("evolve-ui-pareto-crash");
    let run_slug = "pareto-crash-guard";
    let run_dir = tmp.path().join("runs").join(run_slug);
    let db_path = run_dir.join("evolve.db");
    let store = SqliteStore::open(&db_path).expect("open db");
    let blobs = BlobStore::open(tmp.path(), &RunId::from_slug(run_slug)).expect("blobs");
    let run_id = RunId::from_slug(run_slug);
    let now = Utc::now();

    store
        .upsert_run(&RunRecord {
            id: run_id.clone(),
            name: Some(run_slug.into()),
            preset: "hybrid".into(),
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
