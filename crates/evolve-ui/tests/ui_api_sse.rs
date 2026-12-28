//! Integration tests for `evolve-ui` REST API, dual-mode SSE, security headers,
//! XSS safety of embedded HTML, and combined `/mcp` + `/` router composition.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Duration;

use axum::routing::post;
use axum::{Json, Router};
use chrono::Utc;
use evolve_core::config::{EvolutionConfig, Preset};
use evolve_core::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, GitOid, InsightSnapshot,
    IntegrityChecks, IslandId, MeasurementTensor, Program, RunId, StrategyPolicy, TpeTrial,
    VariationOpKind, WindowMetrics,
};
use evolve_core::storage::ledger::JsonlLedger;
use evolve_core::storage::sqlite::{
    IslandStateRow, MapEliteCellRow, ParetoRow, RunRecord, SqliteStore,
};
use evolve_ui::{UiSseEvent, UiState, embedded_index_html, router};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::broadcast;
use uuid::Uuid;

struct TestDir(std::path::PathBuf);

impl TestDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::now_v7()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct SeededRun {
    run_id: String,
    seed_id: CandidateId,
    child_id: CandidateId,
    rejected_id: CandidateId,
    merge_id: CandidateId,
}

fn seed_wal_db(db_path: &Path, ledger_root: &Path, run_slug: &str) -> SeededRun {
    let store = SqliteStore::open(db_path).expect("open WAL sqlite");
    let run_id = RunId::from_slug(run_slug);
    let now = Utc::now();

    let mut cfg = EvolutionConfig::default();
    cfg.apply_preset(Preset::Hybrid);
    cfg.max_iterations = 50;
    cfg.max_cost_usd = Some(5.0);
    cfg.database.num_islands = 2;
    cfg.database.feature_dimensions = vec!["complexity".to_owned(), "diversity".to_owned()];
    cfg.database.feature_bins = 5;

    let seed_id = CandidateId::new();
    let child_id = CandidateId::new();
    let rejected_id = CandidateId::new();
    let merge_id = CandidateId::new();

    let run = RunRecord {
        id: run_id.clone(),
        name: Some("Sprint Kernel".to_owned()),
        preset: "hybrid".to_owned(),
        status: "running".to_owned(),
        config: cfg,
        workspace_dir: "/tmp/ws".to_owned(),
        baseline_score: Some(1.0),
        best_score: Some(1.42),
        best_candidate_id: Some(merge_id),
        iteration: 3,
        max_iterations: 50,
        total_evaluations: 4,
        accepted_count: 3,
        rejected_count: 1,
        stagnation_steps: 0,
        total_cost_usd: 0.75,
        git_accepted_oid: Some(GitOid::new("abc123def456")),
        created_at: now,
        updated_at: now,
    };
    store.upsert_run(&run).expect("upsert run");

    let mk_report = |cid, status, score: f64, cpu_us: f64, hotspots: Option<Value>, err: Option<String>| {
        let mut scalar = BTreeMap::new();
        scalar.insert("cpu_us".to_owned(), cpu_us);
        scalar.insert("accuracy".to_owned(), score);
        let mut per_task = BTreeMap::new();
        per_task.insert("t1".to_owned(), score);
        per_task.insert("t2".to_owned(), score * 0.9);
        EvalReport {
            candidate_id: cid,
            status,
            tier: EvalTier::Full,
            primary_score: Some(score),
            measurements: MeasurementTensor {
                scalar_scores: scalar,
                per_task_scores: per_task,
                sample_stats: BTreeMap::new(),
                runtime_ms: Some(cpu_us / 1000.0),
                cost_usd: Some(0.15),
                artifacts: BTreeMap::new(),
            },
            evidence: EvalEvidence {
                stdout: "ok output".to_owned(),
                stderr: err.clone().unwrap_or_default(),
                trace_summary: None,
                artifacts: BTreeMap::new(),
                raw_json: hotspots,
            },
            integrity: IntegrityChecks::default(),
            duration_ms: 42,
            evaluated_at: now,
            error_message: err,
        }
    };

    let seed = Program {
        id: seed_id,
        run_id: run_id.clone(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: 0,
        code: "def solve(xs):\n    return sum(xs)\n".to_owned(),
        language: "python".to_owned(),
        code_hash: "1111aaaa".to_owned(),
        git_oid: Some(GitOid::new("00001111")),
        metrics: BTreeMap::from([("combined_score".to_owned(), 1.0), ("cpu_us".to_owned(), 1200.0)]),
        features: BTreeMap::from([("complexity".to_owned(), 0.2), ("diversity".to_owned(), 0.1)]),
        eval_report: Some(mk_report(seed_id, EvalStatus::Passed, 1.0, 1200.0, None, None)),
        variation_op: Some(VariationOpKind::Seed),
        migrant: false,
        offspring_count: 2,
        metadata: BTreeMap::from([("total_tokens".to_owned(), json!(1200)), ("max_total_tokens".to_owned(), json!(10000))]),
        created_at: now,
    };

    let hotspots_json = json!({
        "hotspots": [
            { "function": "inner_loop", "location": "main.py:12", "pct_time": 62.5, "self_time_ms": 0.44 },
            { "function": "sort_keys", "location": "main.py:29", "pct_time": 21.0, "self_time_ms": 0.15 }
        ]
    });
    let child = Program {
        id: child_id,
        run_id: run_id.clone(),
        parent_id: Some(seed_id),
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 1,
        iteration_found: 1,
        code: "def solve(xs):\n    # fast path\n    acc = 0\n    for x in xs:\n        acc += x\n    return acc\n".to_owned(),
        language: "python".to_owned(),
        code_hash: "2222bbbb".to_owned(),
        git_oid: Some(GitOid::new("00002222")),
        metrics: BTreeMap::from([("combined_score".to_owned(), 1.25), ("cpu_us".to_owned(), 840.0)]),
        features: BTreeMap::from([("complexity".to_owned(), 0.5), ("diversity".to_owned(), 0.6)]),
        eval_report: Some(mk_report(child_id, EvalStatus::Passed, 1.25, 840.0, Some(hotspots_json), None)),
        variation_op: Some(VariationOpKind::Diff),
        migrant: false,
        offspring_count: 1,
        metadata: BTreeMap::from([("gate_decision".to_owned(), json!("accept")), ("total_tokens".to_owned(), json!(2100))]),
        created_at: now,
    };

    let rejected = Program {
        id: rejected_id,
        run_id: run_id.clone(),
        parent_id: Some(seed_id),
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(1),
        generation: 1,
        iteration_found: 2,
        code: "def solve(xs):\n    # <script>alert(1)</script>\n    return 0\n".to_owned(),
        language: "python".to_owned(),
        code_hash: "3333cccc".to_owned(),
        git_oid: None,
        metrics: BTreeMap::from([("combined_score".to_owned(), 0.4), ("cpu_us".to_owned(), 2500.0)]),
        features: BTreeMap::from([("complexity".to_owned(), 0.1), ("diversity".to_owned(), 0.9)]),
        eval_report: Some(mk_report(
            rejected_id,
            EvalStatus::Rejected,
            0.4,
            2500.0,
            None,
            Some("<img src=x onerror=alert(1)>".to_owned()),
        )),
        variation_op: Some(VariationOpKind::E1Explore),
        migrant: false,
        offspring_count: 0,
        metadata: BTreeMap::from([("accepted".to_owned(), json!(false)), ("total_tokens".to_owned(), json!(900))]),
        created_at: now,
    };

    let merged = Program {
        id: merge_id,
        run_id: run_id.clone(),
        parent_id: Some(child_id),
        secondary_parent_ids: vec![rejected_id],
        island_id: IslandId::new(1),
        generation: 2,
        iteration_found: 3,
        code: "def solve(xs):\n    return sum(x for x in xs if x)\n".to_owned(),
        language: "python".to_owned(),
        code_hash: "4444dddd".to_owned(),
        git_oid: Some(GitOid::new("00004444")),
        metrics: BTreeMap::from([("combined_score".to_owned(), 1.42), ("cpu_us".to_owned(), 610.0)]),
        features: BTreeMap::from([("complexity".to_owned(), 0.8), ("diversity".to_owned(), 0.7)]),
        eval_report: Some(mk_report(merge_id, EvalStatus::Passed, 1.42, 610.0, None, None)),
        variation_op: Some(VariationOpKind::Merge3Way),
        migrant: true,
        offspring_count: 0,
        metadata: BTreeMap::from([
            ("from_island".to_owned(), json!(0)),
            ("migration_reason".to_owned(), json!("ring snapshot migration")),
            ("total_tokens".to_owned(), json!(1500)),
        ]),
        created_at: now,
    };

    for p in [&seed, &child, &rejected, &merged] {
        store.upsert_candidate(p, None).expect("upsert candidate");
        if let Some(rep) = &p.eval_report {
            store.insert_measurement(&run_id, rep, None).expect("insert measurement");
        }
    }

    store
        .upsert_island(&IslandStateRow {
            run_id: run_id.clone(),
            island_id: IslandId::new(0),
            size: 2,
            generation: 1,
            best_score: Some(1.25),
            mean_score: Some(1.125),
            diversity: Some(0.65),
            stagnation_steps: 0,
            archive_fill_ratio: 0.08,
            rmsprop_g: 0.042,
            local_exploration_i: 0.48,
            updated_at: now,
        })
        .expect("upsert island 0");
    store
        .upsert_island(&IslandStateRow {
            run_id: run_id.clone(),
            island_id: IslandId::new(1),
            size: 2,
            generation: 2,
            best_score: Some(1.42),
            mean_score: Some(0.91),
            diversity: Some(0.82),
            stagnation_steps: 1,
            archive_fill_ratio: 0.04,
            rmsprop_g: 0.11,
            local_exploration_i: 0.36,
            updated_at: now,
        })
        .expect("upsert island 1");

    store
        .upsert_map_elite_cell(&MapEliteCellRow {
            run_id: run_id.clone(),
            island_id: IslandId::new(0),
            cell_key: "2:3".to_owned(),
            candidate_id: child_id,
            score: 1.25,
            features: child.features.clone(),
            updated_at: now,
        })
        .expect("upsert cell 0");
    store
        .upsert_map_elite_cell(&MapEliteCellRow {
            run_id: run_id.clone(),
            island_id: IslandId::new(1),
            cell_key: "4:3".to_owned(),
            candidate_id: merge_id,
            score: 1.42,
            features: merged.features.clone(),
            updated_at: now,
        })
        .expect("upsert cell 1");

    store
        .replace_pareto_frontier(
            &run_id,
            "instance",
            &[ParetoRow {
                run_id: run_id.clone(),
                frontier_type: "instance".to_owned(),
                frontier_key: "t1".to_owned(),
                candidate_id: merge_id,
                score: Some(1.42),
                objective_values: BTreeMap::from([("t1".to_owned(), 1.42), ("t2".to_owned(), 1.278)]),
                updated_at: now,
            }],
        )
        .expect("replace pareto");

    // Shinka strict JSON v2 bandit state containing tagged non-finite fields.
    let bandit_json = json!({
        "format": "shinka-bandit-state",
        "version": 2,
        "non_finite_fields": ["s", "obs_max"],
        "state": {
            "arm_names": ["diff", "e1_explore"],
            "baseline": 1.0,
            "n_submitted": [5.0, 2.0],
            "n_completed": [4.0, 1.0],
            "s": [2.4, "-Infinity"],
            "divs": [4.0, 1.0],
            "n_costs": [4.0, 1.0],
            "total_costs": [0.6, 0.25],
            "recent_delivered": [3.5, 0.8],
            "recent_failed": [0.5, 1.2],
            "n_failed": [1.0, 1.0],
            "obs_max": "Infinity",
            "obs_min": 0.0
        }
    });
    store
        .upsert_bandit_state(&run_id, "asymmetric_ucb", &bandit_json)
        .expect("upsert bandit");

    store
        .insert_insight(
            &run_id,
            &InsightSnapshot {
                iteration: 3,
                summary: "Vectorized loop reduced CPU by 49%. <script>alert('xss')</script>".to_owned(),
                recommendations: vec!["Eliminate allocations in inner_loop".to_owned()],
                avoid_patterns: vec!["Returning constant 0".to_owned()],
                promising_patterns: vec!["Zero-copy iteration".to_owned()],
                short_term_notes: vec!["Keep branch count low".to_owned()],
                long_term_notes: vec!["Focus on cache locality".to_owned()],
                updated_at: now,
            },
        )
        .expect("insert insight");

    store
        .upsert_tpe_trial(
            &run_id,
            &TpeTrial {
                trial_id: 1,
                params: BTreeMap::from([("tile".to_owned(), json!(64))]),
                score: Some(1.38),
                state: EvalStatus::Passed,
            },
            Some(child_id),
        )
        .expect("upsert tpe");

    store
        .insert_strategy(
            &run_id,
            &StrategyPolicy {
                id: "s1".to_owned(),
                name: "hybrid-v1".to_owned(),
                version: 1,
                prompt_template: None,
                operator_weights: BTreeMap::new(),
                exploration_coeff: 1.0,
                rhai_script: None,
                parameters: BTreeMap::new(),
                score: Some(1.42),
            },
            Some(&WindowMetrics {
                window_start: 0,
                window_end: 3,
                evaluations: 4,
                accepted: 3,
                rejected: 1,
                best_score: Some(1.42),
                score_delta: 0.42,
                mean_reward: 0.25,
                cost_usd: 0.75,
                diversity: Some(0.72),
            }),
        )
        .expect("insert strategy");

    let ledger = JsonlLedger::new(ledger_root);
    let _ = ledger.append_sync(
        &run_id,
        evolve_core::EventSeq(1),
        None,
        "migration_completed",
        Some(merge_id),
        Some(IslandId::new(1)),
        json!({ "from_island": 0, "to_island": 1, "reason": "ring snapshot" }),
    );

    SeededRun {
        run_id: run_slug.to_owned(),
        seed_id,
        child_id,
        rejected_id,
        merge_id,
    }
}

async fn spawn_server(app: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn rest_api_serves_all_ten_endpoints_from_per_run_and_shared_wal_dbs() {
    let tmp = TestDir::new("evolve-ui-api");
    let per_run_db = tmp.path().join("runs").join("run-alpha").join("evolve.db");
    let seeded = seed_wal_db(&per_run_db, tmp.path(), "run-alpha");

    // Also seed a second run in the shared `<state_dir>/evolve.db` layout.
    let shared_db = tmp.path().join("evolve.db");
    let _ = seed_wal_db(&shared_db, tmp.path(), "run-shared");

    let app = router(UiState::from_state_dir(tmp.path()));
    let base = spawn_server(app).await;
    let client = reqwest::Client::new();

    // Index HTML + security headers
    let idx = client.get(format!("{base}/")).send().await.expect("GET /");
    assert_eq!(idx.status(), 200);
    assert!(idx.headers().contains_key("content-security-policy"));
    assert_eq!(idx.headers().get("x-content-type-options").unwrap(), "nosniff");
    assert_eq!(idx.headers().get("x-frame-options").unwrap(), "DENY");
    assert_eq!(idx.headers().get("referrer-policy").unwrap(), "no-referrer");
    let html = idx.text().await.expect("html body");
    assert!(html.contains("evolve-rs"));

    // /api/health
    let health: Value = client.get(format!("{base}/api/health")).send().await.unwrap().json().await.unwrap();
    assert_eq!(health["ok"], true);
    assert_eq!(health["mode"], "poll");

    // 1. /api/runs discovers both DB layouts
    let runs_resp = client.get(format!("{base}/api/runs")).send().await.unwrap();
    assert_eq!(runs_resp.status(), 200);
    assert!(runs_resp.headers().get("cache-control").unwrap().to_str().unwrap().contains("no-store"));
    let runs: Vec<Value> = runs_resp.json().await.unwrap();
    assert_eq!(runs.len(), 2);

    let rid = &seeded.run_id;
    // 2. /api/runs/{id}/snapshot
    let snap: Value = client.get(format!("{base}/api/runs/{rid}/snapshot")).send().await.unwrap().json().await.unwrap();
    assert_eq!(snap["run"]["id"], "run-alpha");
    assert_eq!(snap["curve"].as_array().unwrap().len(), 4);
    assert_eq!(snap["budget"]["total_tokens"], 5700);
    assert_eq!(snap["budget"]["max_total_tokens"], 10000);
    assert_eq!(snap["map_elites_occupied"], 2);
    assert_eq!(snap["pareto_count"], 1);

    // 3. /api/runs/{id}/programs/{pid}
    let prog: Value = client
        .get(format!("{base}/api/runs/{rid}/programs/{}", seeded.child_id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(prog["hotspots"].as_array().unwrap().len(), 2);
    assert_eq!(prog["hotspots"][0]["function"], "inner_loop");
    assert_eq!(prog["measurements"].as_array().unwrap().len(), 1);

    // 4. /api/runs/{id}/diff/{pid}
    let diff: Value = client
        .get(format!("{base}/api/runs/{rid}/diff/{}", seeded.child_id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(diff["is_seed"], false);
    assert!(diff["added"].as_u64().unwrap() >= 3);
    assert!(diff["unified"].as_str().unwrap().contains("fast path"));

    // Seed diff
    let seed_diff: Value = client
        .get(format!("{base}/api/runs/{rid}/diff/{}", seeded.seed_id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(seed_diff["is_seed"], true);

    // 5. /api/runs/{id}/map-elites (+ island filter)
    let me: Value = client.get(format!("{base}/api/runs/{rid}/map-elites")).send().await.unwrap().json().await.unwrap();
    assert_eq!(me["occupied_cells"], 2);
    let me0: Value = client.get(format!("{base}/api/runs/{rid}/map-elites?island=0")).send().await.unwrap().json().await.unwrap();
    assert_eq!(me0["occupied_cells"], 1);

    // 6. /api/runs/{id}/pareto
    let pareto: Value = client.get(format!("{base}/api/runs/{rid}/pareto?frontier_type=instance")).send().await.unwrap().json().await.unwrap();
    assert_eq!(pareto["source"], "persisted");
    assert_eq!(pareto["frontier_count"], 1);
    assert_eq!(pareto["dominated_count"], 3);

    // 7. /api/runs/{id}/tree (including 3-way merge edge)
    let tree: Value = client.get(format!("{base}/api/runs/{rid}/tree")).send().await.unwrap().json().await.unwrap();
    assert_eq!(tree["nodes"].as_array().unwrap().len(), 4);
    assert!(tree["edges"].as_array().unwrap().iter().any(|e| e["kind"] == "merge"));
    assert!(tree["edges"].as_array().unwrap().iter().any(|e| e["kind"] == "primary"));

    // 8. /api/runs/{id}/bandit (strict JSON v2 non-finite fields + virtual loss + failure EMA)
    let bandit: Value = client.get(format!("{base}/api/runs/{rid}/bandit")).send().await.unwrap().json().await.unwrap();
    assert_eq!(bandit["schedulers"][0]["format"], "shinka-bandit-state");
    assert_eq!(bandit["schedulers"][0]["non_finite_fields"].as_array().unwrap().len(), 2);
    let arm0 = &bandit["schedulers"][0]["arms"][0];
    assert_eq!(arm0["virtual_loss"], 1.0);
    assert!((arm0["failure_ema"].as_f64().unwrap() - 0.125).abs() < 1e-6);

    // 9. /api/runs/{id}/migrations
    let mig: Value = client.get(format!("{base}/api/runs/{rid}/migrations")).send().await.unwrap().json().await.unwrap();
    assert_eq!(mig["islands"].as_array().unwrap().len(), 2);
    assert_eq!(mig["migrations"].as_array().unwrap().len(), 1);
    assert_eq!(mig["migrations"][0]["kind"], "migration_completed");
    assert_eq!(mig["migrations"][0]["from_island"], 0);
    assert_eq!(mig["migrations"][0]["to_island"], 1);

    // 10. /api/runs/{id}/insights
    let ins: Value = client.get(format!("{base}/api/runs/{rid}/insights")).send().await.unwrap().json().await.unwrap();
    assert_eq!(ins["history"].as_array().unwrap().len(), 1);
    assert_eq!(ins["strategies"].as_array().unwrap().len(), 1);
    assert_eq!(ins["tpe_trials"].as_array().unwrap().len(), 1);

    // Error / validation checks
    let bad_uuid = client.get(format!("{base}/api/runs/{rid}/programs/not-a-uuid")).send().await.unwrap();
    assert_eq!(bad_uuid.status(), 400);
    let missing_run = client.get(format!("{base}/api/runs/does-not-exist/snapshot")).send().await.unwrap();
    assert_eq!(missing_run.status(), 404);
    let traversal = client.get(format!("{base}/api/runs/..%2Fetc/snapshot")).send().await.unwrap();
    assert!(traversal.status().is_client_error());
    let _ = seeded.rejected_id;
}

#[tokio::test]
async fn empty_state_dir_returns_empty_runs_cleanly() {
    let tmp = TestDir::new("evolve-ui-empty");
    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;
    let runs: Vec<Value> = reqwest::get(format!("{base}/api/runs")).await.unwrap().json().await.unwrap();
    assert!(runs.is_empty());
}

#[tokio::test]
async fn sse_broadcast_emits_live_events_and_lag_resync() {
    let tmp = TestDir::new("evolve-ui-sse-bcast");
    let (tx, _) = broadcast::channel::<UiSseEvent>(2);
    let state = UiState::from_state_dir(tmp.path());
    let state = UiState::with_data_source(state.data_source, Some(tx.clone()));
    let base = spawn_server(router(state)).await;

    let mut resp = reqwest::get(format!("{base}/events?run_id=r1")).await.expect("GET /events");
    assert_eq!(resp.status(), 200);

    // First event is `connected`.
    let first = tokio::time::timeout(Duration::from_secs(2), resp.chunk())
        .await
        .expect("timeout waiting connected")
        .unwrap()
        .unwrap();
    let first_txt = String::from_utf8_lossy(&first);
    assert!(first_txt.contains("event: connected"), "got: {first_txt}");

    // Send a matching event and verify delivery.
    tx.send(UiSseEvent {
        event: "update".to_owned(),
        seq: Some(7),
        run_id: Some("r1".to_owned()),
        kind: "candidate_recorded".to_owned(),
        data: json!({ "seq": 7, "run_id": "r1" }),
    })
    .unwrap();
    let ev_bytes = tokio::time::timeout(Duration::from_secs(2), resp.chunk())
        .await
        .expect("timeout waiting update")
        .unwrap()
        .unwrap();
    let ev_txt = String::from_utf8_lossy(&ev_bytes);
    assert!(ev_txt.contains("event: update"), "got: {ev_txt}");
    assert!(ev_txt.contains("id: 7"), "got: {ev_txt}");

    // Overflow channel capacity (2) to trigger `BroadcastStreamRecvError::Lagged` -> `event: resync`.
    for i in 10..20 {
        let _ = tx.send(UiSseEvent {
            event: "update".to_owned(),
            seq: Some(i),
            run_id: Some("r1".to_owned()),
            kind: "candidate_recorded".to_owned(),
            data: json!({ "seq": i }),
        });
    }
    let mut saw_resync = false;
    for _ in 0..5 {
        let chunk = tokio::time::timeout(Duration::from_secs(2), resp.chunk())
            .await
            .expect("timeout waiting resync")
            .unwrap()
            .unwrap();
        let txt = String::from_utf8_lossy(&chunk);
        if txt.contains("event: resync") && txt.contains("lagged") {
            saw_resync = true;
            break;
        }
    }
    assert!(saw_resync, "expected SSE event: resync on broadcast lag");
}

#[tokio::test]
async fn sse_poll_detects_cross_process_wal_data_version_changes() {
    let tmp = TestDir::new("evolve-ui-sse-wal");
    let db_path = tmp.path().join("runs").join("wal-run").join("evolve.db");
    let seeded = seed_wal_db(&db_path, tmp.path(), "wal-run");

    let state = UiState::from_state_dir(tmp.path()).with_poll_interval(Duration::from_millis(50));
    let base = spawn_server(router(state)).await;

    let mut resp = reqwest::get(format!("{base}/events?run_id=wal-run")).await.expect("GET /events");
    let first = tokio::time::timeout(Duration::from_secs(2), resp.chunk())
        .await
        .expect("connected timeout")
        .unwrap()
        .unwrap();
    assert!(String::from_utf8_lossy(&first).contains("event: connected"));

    // Write from an independent SQLite connection (simulating `evolve run` process).
    let writer = SqliteStore::open(&db_path).expect("open writer conn");
    let extra_id = CandidateId::new();
    let extra = Program {
        id: extra_id,
        run_id: RunId::from_slug(&seeded.run_id),
        parent_id: Some(seeded.merge_id),
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 3,
        iteration_found: 4,
        code: "def solve(xs):\n    return 42\n".to_owned(),
        language: "python".to_owned(),
        code_hash: "5555eeee".to_owned(),
        git_oid: None,
        metrics: BTreeMap::from([("combined_score".to_owned(), 1.55)]),
        features: BTreeMap::new(),
        eval_report: None,
        variation_op: Some(VariationOpKind::Diff),
        migrant: false,
        offspring_count: 0,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    };
    writer.upsert_candidate(&extra, None).expect("write cross-conn candidate");
    drop(writer);

    let mut saw_update = false;
    for _ in 0..4 {
        let chunk = tokio::time::timeout(Duration::from_secs(3), resp.chunk())
            .await
            .expect("data_version SSE timeout")
            .unwrap()
            .unwrap();
        let txt = String::from_utf8_lossy(&chunk);
        if txt.contains("event: update") && txt.contains("data_version") {
            saw_update = true;
            break;
        }
    }
    assert!(saw_update, "expected SSE update event triggered by PRAGMA data_version");
}

#[test]
fn embedded_html_is_self_contained_and_free_of_xss_sinks() {
    let html = embedded_index_html().expect("embedded index.html present");
    // All 6 required interactive views present.
    assert!(html.contains("Overview &amp; Curves"));
    assert!(html.contains("MAP-Elites"));
    assert!(html.contains("GEPA Pareto"));
    assert!(html.contains("Lineage &amp; Diff"));
    assert!(html.contains("Islands &amp; Migrations"));
    assert!(html.contains("Bandit &amp; Insights"));

    // No unsafe DOM/HTML injection sinks or eval.
    for forbidden in [
        ".innerHTML",
        ".outerHTML",
        "insertAdjacentHTML",
        "document.write(",
        "eval(",
        "new Function(",
    ] {
        assert!(!html.contains(forbidden), "forbidden XSS sink found: {forbidden}");
    }

    // No external CDN script/style dependencies (allow only the W3C SVG namespace URI).
    let stripped = html.replace("http://www.w3.org/2000/svg", "");
    assert!(!stripped.contains("https://"), "unexpected external https:// URL");
    assert!(!stripped.contains("http://"), "unexpected external http:// URL");
}

#[tokio::test]
async fn dashboard_router_merges_cleanly_with_mcp_route() {
    let tmp = TestDir::new("evolve-ui-merge");
    let mcp_stub = Router::new().route(
        "/mcp",
        post(|| async { Json(json!({ "jsonrpc": "2.0", "id": 1, "result": { "ok": true } })) }),
    );
    let combined = router(UiState::from_state_dir(tmp.path())).merge(mcp_stub);
    let base = spawn_server(combined).await;
    let client = reqwest::Client::new();

    let html_resp = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(html_resp.status(), 200);
    let runs_resp = client.get(format!("{base}/api/runs")).send().await.unwrap();
    assert_eq!(runs_resp.status(), 200);
    let mcp_resp = client
        .post(format!("{base}/mcp"))
        .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }))
        .send()
        .await
        .unwrap();
    assert_eq!(mcp_resp.status(), 200);
    let body: Value = mcp_resp.json().await.unwrap();
    assert_eq!(body["result"]["ok"], true);
}
