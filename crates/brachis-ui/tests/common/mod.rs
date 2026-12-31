//! Shared fixtures and ephemeral HTTP server helpers for `brachis-ui` integration tests.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use axum::Router;
use brachis_core::config::{EvolutionConfig, Preset};
use brachis_core::model::{
    AcceptanceState, CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, GitOid,
    InsightSnapshot, IntegrityChecks, IslandId, MeasurementTensor, Program, RunId, StrategyPolicy,
    TpeTrial, VariationOpKind, WindowMetrics,
};
use brachis_core::storage::ledger::{JsonlLedger, LedgerAppendRequest};
use brachis_core::storage::sqlite::{
    IslandStateRow, MapEliteCellRow, ParetoRow, RunRecord, SqliteStore,
};
use chrono::Utc;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use uuid::Uuid;

/// Temporary workspace directory automatically cleaned up on drop.
pub struct TestDir(PathBuf);

impl TestDir {
    pub fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::now_v7()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Identifiers of candidates seeded into a test WAL SQLite database.
pub struct SeededRun {
    pub run_id: String,
    pub seed_id: CandidateId,
    pub child_id: CandidateId,
    pub rejected_id: CandidateId,
    pub merge_id: CandidateId,
}

/// Populates a WAL SQLite database and JSONL ledger with a complete multi-island evolution run.
pub fn seed_wal_db(db_path: &Path, ledger_root: &Path, run_slug: &str) -> SeededRun {
    let store = SqliteStore::open(db_path).expect("open WAL sqlite");
    let run_id = RunId::from_slug(run_slug);
    let now = Utc::now();

    let mut cfg = EvolutionConfig::default();
    cfg.apply_preset(Preset::Adaptive);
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
        preset: Preset::Adaptive.to_string(),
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

    let mk_report =
        |cid, status, score: f64, cpu_us: f64, hotspots: Option<Value>, err: Option<String>| {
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
                    phase_breakdown_ms: BTreeMap::new(),
                    compile_tax_ms: None,
                    ..MeasurementTensor::default()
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
        metrics: BTreeMap::from([
            ("combined_score".to_owned(), 1.0),
            ("cpu_us".to_owned(), 1200.0),
        ]),
        features: BTreeMap::from([
            ("complexity".to_owned(), 0.2),
            ("diversity".to_owned(), 0.1),
        ]),
        eval_report: Some(mk_report(
            seed_id,
            EvalStatus::Passed,
            1.0,
            1200.0,
            None,
            None,
        )),
        variation_op: Some(VariationOpKind::Seed),
        migrant: false,
        offspring_count: 2,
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
        metadata: BTreeMap::from([
            ("total_tokens".to_owned(), json!(1200)),
            ("max_total_tokens".to_owned(), json!(10000)),
        ]),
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
        metrics: BTreeMap::from([
            ("combined_score".to_owned(), 0.4),
            ("cpu_us".to_owned(), 2500.0),
        ]),
        features: BTreeMap::from([
            ("complexity".to_owned(), 0.1),
            ("diversity".to_owned(), 0.9),
        ]),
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
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: AcceptanceState::Rejected,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::from([
            ("accepted".to_owned(), json!(false)),
            ("total_tokens".to_owned(), json!(900)),
        ]),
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
        metrics: BTreeMap::from([
            ("combined_score".to_owned(), 1.42),
            ("cpu_us".to_owned(), 610.0),
        ]),
        features: BTreeMap::from([
            ("complexity".to_owned(), 0.8),
            ("diversity".to_owned(), 0.7),
        ]),
        eval_report: Some(mk_report(
            merge_id,
            EvalStatus::Passed,
            1.42,
            610.0,
            None,
            None,
        )),
        variation_op: Some(VariationOpKind::Merge3Way),
        migrant: true,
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
        metadata: BTreeMap::from([
            ("from_island".to_owned(), json!(0)),
            (
                "migration_reason".to_owned(),
                json!("ring snapshot migration"),
            ),
            ("total_tokens".to_owned(), json!(1500)),
        ]),
        created_at: now,
    };

    for p in [&seed, &child, &rejected, &merged] {
        store.upsert_candidate(p, None).expect("upsert candidate");
        if let Some(rep) = &p.eval_report {
            store
                .insert_measurement(&run_id, rep, None)
                .expect("insert measurement");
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
                objective_values: BTreeMap::from([
                    ("t1".to_owned(), 1.42),
                    ("t2".to_owned(), 1.278),
                ]),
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
                summary: "Vectorized loop reduced CPU by 49%. <script>alert('xss')</script>"
                    .to_owned(),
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
                name: "hybrid-baseline".to_owned(),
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
    let _ = ledger.append_sync(LedgerAppendRequest {
        run_id: &run_id,
        next_seq: brachis_core::EventSeq(1),
        prev_hash: None,
        kind: "migration_completed",
        candidate_id: Some(merge_id),
        island_id: Some(IslandId::new(1)),
        payload: json!({ "from_island": 0, "to_island": 1, "reason": "ring snapshot" }),
    });

    SeededRun {
        run_id: run_slug.to_owned(),
        seed_id,
        child_id,
        rejected_id,
        merge_id,
    }
}

/// Spawns an Axum router on a random loopback port and returns its base URL.
pub async fn spawn_server(app: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}
