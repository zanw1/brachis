//! Integration tests for `brachis-ui` REST API, dual-mode SSE, modular embedded assets,
//! security/CSP headers, XSS safety, and combined `/mcp` + `/` router composition.

mod common;

use std::collections::BTreeMap;
use std::time::Duration;

use axum::routing::post;
use axum::{Json, Router};
use brachis_core::model::{
    AcceptanceState, CandidateId, IslandId, Program, RunId, VariationOpKind,
};
use brachis_core::storage::sqlite::SqliteStore;
use brachis_ui::{UiSseEvent, UiState, embedded_index_html, router};
use chrono::Utc;
use common::{TestDir, seed_wal_db, spawn_server};
use serde_json::{Value, json};
use tokio::sync::broadcast;

fn assert_strict_security_headers(headers: &reqwest::header::HeaderMap) {
    let csp = headers
        .get("content-security-policy")
        .expect("CSP header present")
        .to_str()
        .unwrap();
    assert!(
        csp.contains("default-src 'self'"),
        "csp missing default-src: {csp}"
    );
    assert!(
        csp.contains("object-src 'none'"),
        "csp missing object-src: {csp}"
    );
    assert!(
        csp.contains("base-uri 'none'"),
        "csp missing base-uri: {csp}"
    );
    assert!(
        csp.contains("frame-ancestors 'none'"),
        "csp missing frame-ancestors: {csp}"
    );
    assert_eq!(headers.get("x-content-type-options").unwrap(), "nosniff");
    assert_eq!(headers.get("x-frame-options").unwrap(), "DENY");
    assert_eq!(headers.get("referrer-policy").unwrap(), "no-referrer");
}

fn assert_asset_free_of_xss_and_external_urls(name: &str, body: &str) {
    for forbidden in [
        ".innerHTML",
        ".outerHTML",
        "insertAdjacentHTML",
        "document.write(",
        "eval(",
        "new Function(",
    ] {
        assert!(
            !body.contains(forbidden),
            "forbidden XSS sink {forbidden} found in {name}"
        );
    }
    let stripped = body.replace("http://www.w3.org/2000/svg", "");
    assert!(
        !stripped.contains("https://"),
        "unexpected external https:// URL in {name}"
    );
    assert!(
        !stripped.contains("http://"),
        "unexpected external http:// URL in {name}"
    );
}

#[tokio::test]
async fn rest_api_serves_all_ten_endpoints_from_per_run_and_shared_wal_dbs() {
    let tmp = TestDir::new("brachis-ui-api");
    let per_run_db = tmp.path().join("runs").join("run-alpha").join("brachis.db");
    let seeded = seed_wal_db(&per_run_db, tmp.path(), "run-alpha");

    // Also seed a second run in the shared `<state_dir>/brachis.db` layout.
    let shared_db = tmp.path().join("brachis.db");
    let _ = seed_wal_db(&shared_db, tmp.path(), "run-shared");

    let app = router(UiState::from_state_dir(tmp.path()));
    let base = spawn_server(app).await;
    let client = reqwest::Client::new();

    // Index HTML + security headers
    let idx = client.get(format!("{base}/")).send().await.expect("GET /");
    assert_eq!(idx.status(), 200);
    assert_strict_security_headers(idx.headers());
    let html = idx.text().await.expect("html body");
    assert!(html.contains("Brachis"));

    // /api/health
    let health: Value = client
        .get(format!("{base}/api/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["ok"], true);
    assert_eq!(health["mode"], "poll");

    // 1. /api/runs discovers both DB layouts
    let runs_resp = client.get(format!("{base}/api/runs")).send().await.unwrap();
    assert_eq!(runs_resp.status(), 200);
    assert!(
        runs_resp
            .headers()
            .get("cache-control")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("no-store")
    );
    let runs: Vec<Value> = runs_resp.json().await.unwrap();
    assert_eq!(runs.len(), 2);

    let rid = &seeded.run_id;
    // 2. /api/runs/{id}/snapshot
    let snap: Value = client
        .get(format!("{base}/api/runs/{rid}/snapshot"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(snap["run"]["id"], "run-alpha");
    assert_eq!(snap["run"]["preset"], "adaptive");
    assert_eq!(
        snap["available_presets"],
        json!(["adaptive", "breakthrough", "micro_kernel", "portfolio"])
    );
    assert_eq!(snap["curve"].as_array().unwrap().len(), 4);
    assert_eq!(snap["budget"]["total_tokens"], 5700);
    assert_eq!(snap["budget"]["max_total_tokens"], 10000);
    assert_eq!(snap["map_elites_occupied"], 2);
    assert_eq!(snap["pareto_count"], 1);

    // 3. /api/runs/{id}/programs/{pid}
    let prog: Value = client
        .get(format!(
            "{base}/api/runs/{rid}/programs/{}",
            seeded.child_id
        ))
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
    let me: Value = client
        .get(format!("{base}/api/runs/{rid}/map-elites"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(me["occupied_cells"], 2);
    let me0: Value = client
        .get(format!("{base}/api/runs/{rid}/map-elites?island=0"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(me0["occupied_cells"], 1);

    // 6. /api/runs/{id}/pareto
    let pareto: Value = client
        .get(format!(
            "{base}/api/runs/{rid}/pareto?frontier_type=instance"
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(pareto["source"], "persisted");
    assert_eq!(pareto["frontier_count"], 1);
    assert_eq!(pareto["dominated_count"], 3);

    // 7. /api/runs/{id}/tree (including 3-way merge edge)
    let tree: Value = client
        .get(format!("{base}/api/runs/{rid}/tree"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(tree["nodes"].as_array().unwrap().len(), 4);
    assert!(
        tree["edges"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "merge")
    );
    assert!(
        tree["edges"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "primary")
    );

    // 8. /api/runs/{id}/bandit (strict JSON non-finite fields + virtual loss + failure EMA)
    let bandit: Value = client
        .get(format!("{base}/api/runs/{rid}/bandit"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bandit["schedulers"][0]["format"], "shinka-bandit-state");
    assert_eq!(
        bandit["schedulers"][0]["non_finite_fields"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let arm0 = &bandit["schedulers"][0]["arms"][0];
    assert_eq!(arm0["virtual_loss"], 1.0);
    assert!((arm0["failure_ema"].as_f64().unwrap() - 0.125).abs() < 1e-6);

    // 9. /api/runs/{id}/migrations
    let mig: Value = client
        .get(format!("{base}/api/runs/{rid}/migrations"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mig["islands"].as_array().unwrap().len(), 2);
    assert_eq!(mig["migrations"].as_array().unwrap().len(), 1);
    assert_eq!(mig["migrations"][0]["kind"], "migration_completed");
    assert_eq!(mig["migrations"][0]["from_island"], 0);
    assert_eq!(mig["migrations"][0]["to_island"], 1);

    // 10. /api/runs/{id}/insights
    let ins: Value = client
        .get(format!("{base}/api/runs/{rid}/insights"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ins["history"].as_array().unwrap().len(), 1);
    assert_eq!(ins["strategies"].as_array().unwrap().len(), 1);
    assert_eq!(ins["tpe_trials"].as_array().unwrap().len(), 1);

    // Error / validation checks
    let bad_uuid = client
        .get(format!("{base}/api/runs/{rid}/programs/not-a-uuid"))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_uuid.status(), 400);
    let missing_run = client
        .get(format!("{base}/api/runs/does-not-exist/snapshot"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_run.status(), 404);
    let traversal = client
        .get(format!("{base}/api/runs/..%2Fetc/snapshot"))
        .send()
        .await
        .unwrap();
    assert!(traversal.status().is_client_error());
    assert_ne!(seeded.rejected_id, seeded.merge_id);
}

#[tokio::test]
async fn empty_state_dir_returns_empty_runs_cleanly() {
    let tmp = TestDir::new("brachis-ui-empty");
    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;
    let runs: Vec<Value> = reqwest::get(format!("{base}/api/runs"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(runs.is_empty());
}

#[tokio::test]
async fn sse_broadcast_emits_live_events_and_lag_resync() {
    let tmp = TestDir::new("brachis-ui-sse-bcast");
    let (tx, _) = broadcast::channel::<UiSseEvent>(2);
    let state = UiState::from_state_dir(tmp.path());
    let state = UiState::with_data_source(state.data_source, Some(tx.clone()));
    let base = spawn_server(router(state)).await;

    let mut resp = reqwest::get(format!("{base}/events?run_id=r1"))
        .await
        .expect("GET /events");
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
    let tmp = TestDir::new("brachis-ui-sse-wal");
    let db_path = tmp.path().join("runs").join("wal-run").join("brachis.db");
    let seeded = seed_wal_db(&db_path, tmp.path(), "wal-run");

    let state = UiState::from_state_dir(tmp.path()).with_poll_interval(Duration::from_millis(50));
    let base = spawn_server(router(state)).await;

    let mut resp = reqwest::get(format!("{base}/events?run_id=wal-run"))
        .await
        .expect("GET /events");
    let first = tokio::time::timeout(Duration::from_secs(2), resp.chunk())
        .await
        .expect("connected timeout")
        .unwrap()
        .unwrap();
    assert!(String::from_utf8_lossy(&first).contains("event: connected"));

    // Write from an independent SQLite connection (simulating `brachis run` process).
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
    writer
        .upsert_candidate(&extra, None)
        .expect("write cross-conn candidate");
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
    assert!(
        saw_update,
        "expected SSE update event triggered by PRAGMA data_version"
    );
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
    for preset_label in ["Adaptive", "Breakthrough", "MicroKernel", "Portfolio"] {
        assert!(
            html.contains(preset_label),
            "embedded index.html missing 4-mode preset label {preset_label}"
        );
    }

    assert_asset_free_of_xss_and_external_urls("index.html", &html);
}

#[tokio::test]
async fn dashboard_router_merges_cleanly_with_mcp_route() {
    let tmp = TestDir::new("brachis-ui-merge");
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

#[tokio::test]
async fn index_html_exposes_bilingual_toggle_and_strict_csp_headers() {
    let tmp = TestDir::new("brachis-ui-i18n-csp");
    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;
    let resp = reqwest::get(format!("{base}/")).await.expect("GET /");
    assert_eq!(resp.status(), 200);
    assert_strict_security_headers(resp.headers());

    let html = resp.text().await.expect("read index html");
    assert!(
        html.contains(r#"id="lang-toggle""#),
        "missing EN/中文 toggle button"
    );
    assert!(
        html.contains(r#"src="/assets/boot.js""#),
        "missing external /assets/boot.js script tag"
    );
    assert!(
        !html.contains("<script>"),
        "index.html must not contain inline <script> blocks"
    );
    let csp = resp_csp_str(&base).await;
    assert!(
        !csp.contains("'unsafe-inline'") || !csp.contains("script-src 'self' 'unsafe-inline'"),
        "CSP must forbid unsafe-inline scripts: {csp}"
    );
    let boot_resp = reqwest::get(format!("{base}/assets/boot.js"))
        .await
        .expect("GET /assets/boot.js");
    assert_eq!(boot_resp.status(), 200);
    assert_strict_security_headers(boot_resp.headers());
    let boot_js = boot_resp.text().await.expect("read boot.js");
    assert!(
        boot_js.contains("brachis_ui_lang"),
        "missing localStorage key brachis_ui_lang in /assets/boot.js"
    );
}

async fn resp_csp_str(base: &str) -> String {
    let r = reqwest::get(format!("{base}/")).await.expect("GET /");
    r.headers()
        .get("content-security-policy")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned()
}

#[tokio::test]
async fn embedded_modular_assets_served_with_mime_types_and_strict_csp_headers() {
    let tmp = TestDir::new("brachis-ui-assets");
    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;
    let client = reqwest::Client::new();

    let html = client
        .get(format!("{base}/"))
        .send()
        .await
        .expect("GET /")
        .text()
        .await
        .expect("read html");

    let css_pos = html
        .find(r#"href="/assets/styles.css""#)
        .expect("index.html must link /assets/styles.css");
    let i18n_pos = html
        .find(r#"src="/assets/i18n.js""#)
        .expect("index.html must load /assets/i18n.js");
    let charts_pos = html
        .find(r#"src="/assets/charts.js""#)
        .expect("index.html must load /assets/charts.js");
    let arch_pos = html
        .find(r#"src="/assets/arch_views.js""#)
        .expect("index.html must load /assets/arch_views.js");
    let app_pos = html
        .find(r#"src="/assets/app.js""#)
        .expect("index.html must load /assets/app.js");
    assert!(
        css_pos < i18n_pos && i18n_pos < charts_pos && charts_pos < arch_pos && arch_pos < app_pos,
        "modular assets must load in deterministic order: styles.css -> i18n.js -> charts.js -> arch_views.js -> app.js"
    );

    let expected_assets = [
        ("styles.css", "text/css; charset=utf-8", ".topbar"),
        ("i18n.js", "text/javascript; charset=utf-8", "EvolveUiI18n"),
        (
            "charts.js",
            "text/javascript; charset=utf-8",
            "EvolveUiCharts",
        ),
        (
            "arch_views.js",
            "text/javascript; charset=utf-8",
            "EvolveUiArch",
        ),
        ("app.js", "text/javascript; charset=utf-8", "loadRuns"),
    ];
    for (file, expected_mime, marker) in expected_assets {
        let resp = client
            .get(format!("{base}/assets/{file}"))
            .send()
            .await
            .expect("GET asset");
        assert_eq!(resp.status(), 200, "asset {file} must return 200 OK");
        assert_eq!(
            resp.headers()
                .get("content-type")
                .expect("content-type header")
                .to_str()
                .unwrap(),
            expected_mime,
            "unexpected Content-Type for {file}"
        );
        assert_strict_security_headers(resp.headers());
        let body = resp.text().await.expect("read asset body");
        assert!(
            body.contains(marker),
            "asset {file} missing expected marker {marker}"
        );
        assert_asset_free_of_xss_and_external_urls(file, &body);
    }

    let missing = client
        .get(format!("{base}/assets/missing.js"))
        .send()
        .await
        .expect("GET missing asset");
    assert_eq!(missing.status(), 404);

    let traversal = client
        .get(format!("{base}/assets/..%2FCargo.toml"))
        .send()
        .await
        .expect("GET traversal asset");
    assert_eq!(traversal.status(), 400);
}

#[tokio::test]
async fn architecture_endpoint_exposes_adaptive_regime_roles_branches_and_synthesis() {
    let tmp = TestDir::new("brachis-ui-arch");
    let db_path = tmp.path().join("runs").join("run-arch").join("brachis.db");
    let seeded = seed_wal_db(&db_path, tmp.path(), "run-arch");
    let store = SqliteStore::open(&db_path).expect("reopen wal db");
    let run_id = RunId::from_slug(&seeded.run_id);

    // Enrich candidate metadata/metrics to test ProgramDetailDto additions.
    let mut best = store
        .get_candidate(seeded.merge_id, None)
        .expect("get merge")
        .expect("merge exists");
    best.metrics.insert("ast_tokens".to_owned(), 128.0);
    best.metadata.insert(
        "promotion_reason".to_owned(),
        json!("paired ABBA t-test significant (p=0.008)"),
    );
    if let Some(rep) = best.eval_report.as_mut() {
        rep.measurements
            .per_instance_cost_ms
            .insert("sparse_tree".to_owned(), 4.2);
        rep.measurements
            .per_instance_cost_ms
            .insert("dense_clique".to_owned(), 9.7);
    }
    store.upsert_candidate(&best, None).expect("upsert best");

    // Seed adaptive_arch + synthesis tables.
    store
        .upsert_bandit_state(
            &run_id,
            "adaptive_arch",
            &json!({
                "enabled": true,
                "active_regime": "heterogeneous_portfolio",
                "calibrated": true,
                "last_switch_iter": 4,
                "last_urgent_migration_iter": 4,
                "transitions": [{
                    "iteration": 4,
                    "from_regime": "combinatorial_search",
                    "to_regime": "heterogeneous_portfolio",
                    "reason": "VBS gap 38% across 16 instances",
                    "trigger_signals": { "vbs_gap_ratio": 0.38 }
                }],
                "saturation": {
                    "valid_evals_since_champion": 2,
                    "pregate_rejected_streak": 0,
                    "effective_eval_ratio": 0.85,
                    "recent_best_rel_gain": 0.14,
                    "advice": "continue",
                    "reason": "healthy progress"
                },
                "last_pes_summary": {
                    "iteration": 5,
                    "outcome_nature": "champion_promoted",
                    "causal_factor": "degree-order pruning cut dense branch factor",
                    "sibling_rank": 1,
                    "lineage_weight": 1.35,
                    "recommended_next_action": "fuse tree DP specialist into island 2"
                }
            }),
        )
        .expect("upsert adaptive_arch");

    store
        .save_portfolio_specialist(
            &run_id,
            "cand_sparse",
            &json!({
                "candidate_id": "cand_sparse",
                "label": "tree_dp_specialist",
                "per_instance_cost_ms": { "sparse_tree": 2.0, "dense_clique": 40.0 }
            }),
        )
        .expect("save specialist 1");
    store
        .save_portfolio_specialist(
            &run_id,
            "cand_dense",
            &json!({
                "candidate_id": "cand_dense",
                "label": "clique_bnb_specialist",
                "per_instance_cost_ms": { "sparse_tree": 22.0, "dense_clique": 5.0 }
            }),
        )
        .expect("save specialist 2");
    store
        .save_verified_primitive(
            &run_id,
            "prim_deg",
            &json!({
                "id": "prim_deg",
                "name": "order_by_weight_deg",
                "language": "python",
                "arity": 2,
                "param_types": ["any", "any"],
                "return_type": "any",
                "body_sexpr": "(sort v0)",
                "body_size": 6,
                "occurrence_count": 3,
                "source_candidate_ids": ["c1", "c2"],
                "mdl_utility": 12,
                "verified": true,
                "verification_note": "python ast.parse OK",
                "raw_source_snippet": "def order_by_weight_deg(w, deg): return sorted(range(len(w)), key=lambda i: -w[i]/(deg[i]+1))"
            }),
        )
        .expect("save verified primitive");
    store
        .save_counterexample(
            &run_id,
            "ce-1",
            &json!({ "hash": "abc", "verdict": "wrong_output" }),
        )
        .expect("save counterexample");

    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;
    let client = reqwest::Client::new();

    let arch: Value = client
        .get(format!("{base}/api/runs/{}/architecture", seeded.run_id))
        .send()
        .await
        .expect("GET architecture")
        .json()
        .await
        .expect("parse architecture");
    assert_eq!(arch["active_regime"], "heterogeneous_portfolio");
    assert_eq!(arch["preset"], "adaptive");
    assert_eq!(
        arch["available_presets"],
        json!(["adaptive", "breakthrough", "micro_kernel", "portfolio"])
    );
    assert!(arch["saturation_status"].is_object());
    assert_eq!(arch["saturation_status"]["advice"], "continue");
    assert_eq!(arch["regime_transitions"].as_array().unwrap().len(), 1);
    assert_eq!(
        arch["last_pes_summary"]["outcome_nature"],
        "champion_promoted"
    );
    assert_eq!(arch["island_roles"].as_array().unwrap().len(), 2);
    assert_eq!(arch["portfolio"]["member_count"], 2);
    assert!(arch["portfolio"]["vbs_gap_pct"].as_f64().unwrap() > 50.0);
    assert_eq!(arch["counterexample_count"], 1);
    assert_eq!(arch["verified_primitives_passed"], 1);
    assert_eq!(arch["verified_primitives_total"], 1);

    let prog: Value = client
        .get(format!(
            "{base}/api/runs/{}/programs/{}",
            seeded.run_id, seeded.merge_id
        ))
        .send()
        .await
        .expect("GET program")
        .json()
        .await
        .expect("parse program");
    assert_eq!(prog["ast_tokens"], 128.0);
    assert!(
        prog["promotion_reason"]
            .as_str()
            .unwrap()
            .contains("paired ABBA")
    );
    assert_eq!(prog["per_instance_cost_ms"]["sparse_tree"], 4.2);
}

#[tokio::test]
async fn dns_rebinding_guard_blocks_untrusted_host_and_origin_headers() {
    let tmp = TestDir::new("brachis-ui-dns-guard");
    let db = tmp.path().join("brachis.db");
    let _ = seed_wal_db(&db, tmp.path(), "run-dns");

    let base = spawn_server(router(UiState::from_state_dir(tmp.path()))).await;
    let client = reqwest::Client::new();

    for path in ["/api/runs", "/events"] {
        let evil_host = client
            .get(format!("{base}{path}"))
            .header("host", "evil.example:8787")
            .send()
            .await
            .expect("send evil host");
        assert_eq!(
            evil_host.status(),
            403,
            "expected 403 for evil Host on {path}"
        );
        assert_strict_security_headers(evil_host.headers());

        let evil_origin = client
            .get(format!("{base}{path}"))
            .header("origin", "http://evil.example")
            .send()
            .await
            .expect("send evil origin");
        assert_eq!(
            evil_origin.status(),
            403,
            "expected 403 for evil Origin on {path}"
        );

        let userinfo_origin = client
            .get(format!("{base}{path}"))
            .header("origin", "http://localhost@evil.example")
            .send()
            .await
            .expect("send userinfo origin");
        assert_eq!(
            userinfo_origin.status(),
            403,
            "expected 403 for userinfo Origin on {path}"
        );
    }

    for (host, origin) in [
        ("127.0.0.1:8787", "http://127.0.0.1:8787"),
        ("localhost:8787", "http://localhost:8787"),
        ("[::1]:8787", "http://[::1]:8787"),
    ] {
        let ok = client
            .get(format!("{base}/api/runs"))
            .header("host", host)
            .header("origin", origin)
            .send()
            .await
            .expect("send valid loopback host/origin");
        assert_eq!(ok.status(), 200, "expected 200 for {host} / {origin}");
    }
}
