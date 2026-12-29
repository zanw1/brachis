//! Integration tests for `evolve-ui` REST API, dual-mode SSE, modular embedded assets,
//! security/CSP headers, XSS safety, and combined `/mcp` + `/` router composition.

mod common;

use std::collections::BTreeMap;
use std::time::Duration;

use axum::routing::post;
use axum::{Json, Router};
use chrono::Utc;
use common::{TestDir, seed_wal_db, spawn_server};
use evolve_core::model::{AcceptanceState, CandidateId, IslandId, Program, RunId, VariationOpKind};
use evolve_core::storage::sqlite::SqliteStore;
use evolve_ui::{UiSseEvent, UiState, embedded_index_html, router};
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
    assert_strict_security_headers(idx.headers());
    let html = idx.text().await.expect("html body");
    assert!(html.contains("evolve-rs"));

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
    let tmp = TestDir::new("evolve-ui-empty");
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
    let tmp = TestDir::new("evolve-ui-sse-bcast");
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
    let tmp = TestDir::new("evolve-ui-sse-wal");
    let db_path = tmp.path().join("runs").join("wal-run").join("evolve.db");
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

    assert_asset_free_of_xss_and_external_urls("index.html", &html);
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

#[tokio::test]
async fn index_html_exposes_bilingual_toggle_and_strict_csp_headers() {
    let tmp = TestDir::new("evolve-ui-i18n-csp");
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
        html.contains("evolve_ui_lang"),
        "missing localStorage key evolve_ui_lang"
    );
}

#[tokio::test]
async fn embedded_modular_assets_served_with_mime_types_and_strict_csp_headers() {
    let tmp = TestDir::new("evolve-ui-assets");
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
    let app_pos = html
        .find(r#"src="/assets/app.js""#)
        .expect("index.html must load /assets/app.js");
    assert!(
        css_pos < i18n_pos && i18n_pos < charts_pos && charts_pos < app_pos,
        "modular assets must load in deterministic order: styles.css -> i18n.js -> charts.js -> app.js"
    );

    let expected_assets = [
        ("styles.css", "text/css; charset=utf-8", ".topbar"),
        ("i18n.js", "text/javascript; charset=utf-8", "EvolveUiI18n"),
        (
            "charts.js",
            "text/javascript; charset=utf-8",
            "EvolveUiCharts",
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
