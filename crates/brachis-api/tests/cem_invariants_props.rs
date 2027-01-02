//! Property-based and structural invariants for the unified CEM architecture across `brachis-api`
//! and `brachis-sandbox`:
//! 1. `mcp_surface_schema_budget_and_tool_count`: 6 canonical tools & `<= 9,000 B` `tools/list` JSON.
//! 2. `prop_snapshot_rollback_exact_state_isomorphism`: atomic full-state snapshot/rollback across
//!    SQLite + live `Governor` reload and fresh process reopen.
//! 3. `prop_robust_audit_never_inflates_checks_run_and_catches_timer_dodge`: scoped `robust_audit`
//!    honesty (`checks_executed` vs `checks_skipped`, never inflating or self-comparing) + timer dodge.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use brachis_api::commands::{CommandSpecRegistry, DOMAIN_TOOL_NAMES};
use brachis_api::projections::RobustAuditReportDto;
use brachis_api::service::BrachisService;
use brachis_sandbox::{
    AuditCheckKind, AuditCheckVerdict, DeterminismSample, HeldOutSplitInput, MetamorphicPair,
    RobustAuditConfig, RobustAuditInput, ShapeRunSample, run_robust_audit_scoped,
};
use proptest::prelude::*;
use serde_json::{Value, json};
use uuid::Uuid;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let p =
            std::env::temp_dir().join(format!("brachis-cem-{prefix}-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_async<F: std::future::Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime")
        .block_on(f)
}

#[test]
fn mcp_surface_schema_budget_and_tool_count() {
    let reg = CommandSpecRegistry::build();
    let specs = reg.all();
    assert_eq!(
        specs.len(),
        6,
        "MCP command surface must expose strictly 6 canonical tools, got {}",
        specs.len()
    );
    let names: Vec<&str> = specs.iter().map(|s| s.name).collect();
    assert_eq!(names.as_slice(), DOMAIN_TOOL_NAMES);

    // Mirror `brachis_mcp::server::list_tools()` JSON wire shape (`tools/list` response payload).
    let tools_list_json = json!({
        "tools": specs.iter().map(|spec| {
            json!({
                "name": spec.name,
                "description": spec.description,
                "inputSchema": spec.input_schema,
                "annotations": {
                    "title": spec.title,
                    "readOnlyHint": spec.read_only,
                    "destructiveHint": spec.destructive,
                    "idempotentHint": spec.idempotent,
                    "openWorldHint": false,
                }
            })
        }).collect::<Vec<Value>>()
    });
    let wire_bytes = serde_json::to_vec(&tools_list_json)
        .expect("serialize tools/list JSON")
        .len();
    assert!(
        wire_bytes <= 9_000,
        "tools/list JSON wire schema exceeded 9,000 B budget: {wire_bytes} bytes"
    );

    // Ensure lazy per-action schemas remain populated without bloating `tools/list`.
    assert!(
        reg.action_schema("brachis_diagnose", "counterfactual_tci")
            .is_some(),
        "missing lazy action schema for brachis_diagnose.counterfactual_tci"
    );
    assert!(
        reg.action_schema("brachis_workspace", "rollback").is_some(),
        "missing lazy action schema for brachis_workspace.rollback"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4))]

    #[test]
    fn prop_snapshot_rollback_exact_state_isomorphism(
        pre_scores in prop::collection::vec(1.0f64..40.0, 1..=3),
        post_scores in prop::collection::vec(80.0f64..200.0, 1..=3),
    ) {
        let tmp = TempDir::new("snap-iso");
        let ws = tmp.path().join("ws");
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&ws).expect("create ws");
        let seed_path = ws.join("solution.py");
        let eval_path = ws.join("evaluator.py");
        fs::write(&seed_path, "SCORE = 0.5\ndef solve(x):\n    return x + SCORE\n")
            .expect("write seed");
        fs::write(
            &eval_path,
            r#"import importlib.util, json, sys

def evaluate(program_path):
    spec = importlib.util.spec_from_file_location("cand", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {"combined_score": float(mod.SCORE)}

if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1])))
"#,
        )
        .expect("write evaluator");

        run_async(async {
            let svc = BrachisService::open(&state_dir);
            let init = svc
                .execute_by_name(
                    "brachis_workspace",
                    json!({
                        "action": "init",
                        "workspace_dir": ws.display().to_string(),
                        "initial_program_path": "solution.py",
                        "evaluator_path": "evaluator.py",
                        "preset": "adaptive",
                        "num_islands": 2,
                        "paired_interleaved_eval": false
                    }),
                )
                .await
                .expect("init run");
            let run_id = init["run_id"]
                .as_str()
                .expect("run_id string")
                .to_owned();

            // Evaluate pre-snapshot candidates with distinct code and randomized scores.
            for (idx, &sc) in pre_scores.iter().enumerate() {
                let code = format!(
                    "SCORE = {sc:.6}\ndef solve(x):\n    return x + {} + SCORE\n",
                    idx + 10
                );
                fs::write(&seed_path, &code).expect("write pre-snap candidate");
                let res = svc
                    .execute_by_name(
                        "brachis_evaluate",
                        json!({
                            "action": "t3_full_bench",
                            "run_id": run_id,
                            "candidate_paths": ["solution.py"],
                            "hypothesis": format!("pre-snap candidate {idx}")
                        }),
                    )
                    .await
                    .expect("eval pre-snap");
                assert!(
                    res.get("candidate_id").is_some(),
                    "missing candidate_id: {res}"
                );
            }

            let status_before = svc
                .execute_by_name(
                    "brachis_workspace",
                    json!({"action": "status", "run_id": run_id}),
                )
                .await
                .expect("status before");
            let archive_before = svc
                .execute_by_name(
                    "brachis_workspace",
                    json!({"action": "search_archive", "run_id": run_id, "limit": 50}),
                )
                .await
                .expect("archive before");
            let ids_before: BTreeSet<String> = archive_before["items"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|row| row["id"].as_str().or_else(|| row["candidate_id"].as_str()))
                .map(str::to_owned)
                .collect();
            assert!(
                !ids_before.is_empty(),
                "expected non-empty pre-snapshot archive items: {archive_before}"
            );

            let snap = svc
                .execute_by_name(
                    "brachis_workspace",
                    json!({"action": "snapshot", "run_id": run_id}),
                )
                .await
                .expect("snapshot");
            let snapshot_id = snap["snapshot_id"]
                .as_str()
                .expect("snapshot_id")
                .to_owned();

            // Mutate live state with strictly higher-scoring candidates post-snapshot.
            for (idx, &sc) in post_scores.iter().enumerate() {
                let code = format!(
                    "SCORE = {sc:.6}\ndef solve(x):\n    return x * {} + SCORE\n",
                    idx + 20
                );
                fs::write(&seed_path, &code).expect("write post-snap candidate");
                let _ = svc
                    .execute_by_name(
                        "brachis_evaluate",
                        json!({
                            "action": "t3_full_bench",
                            "run_id": run_id,
                            "candidate_paths": ["solution.py"],
                            "hypothesis": format!("post-snap candidate {idx}")
                        }),
                    )
                    .await
                    .expect("eval post-snap");
            }

            let status_mutated = svc
                .execute_by_name(
                    "brachis_workspace",
                    json!({"action": "status", "run_id": run_id}),
                )
                .await
                .expect("status mutated");
            assert!(
                status_mutated["total_evaluations"].as_u64().unwrap_or(0)
                    > status_before["total_evaluations"].as_u64().unwrap_or(0),
                "post-snapshot mutations did not advance total_evaluations"
            );
            assert!(
                status_mutated["best_score"].as_f64().unwrap_or(0.0)
                    > status_before["best_score"].as_f64().unwrap_or(0.0),
                "post-snapshot mutations did not advance best_score"
            );

            // Roll back atomically and verify exact isomorphism on live service.
            let rb = svc
                .execute_by_name(
                    "brachis_workspace",
                    json!({
                        "action": "rollback",
                        "run_id": run_id,
                        "snapshot_id": snapshot_id
                    }),
                )
                .await
                .expect("rollback");
            assert_eq!(rb["snapshot_id"].as_str(), Some(snapshot_id.as_str()));

            let status_after = svc
                .execute_by_name(
                    "brachis_workspace",
                    json!({"action": "status", "run_id": run_id}),
                )
                .await
                .expect("status after rollback");
            let archive_after = svc
                .execute_by_name(
                    "brachis_workspace",
                    json!({"action": "search_archive", "run_id": run_id, "limit": 50}),
                )
                .await
                .expect("archive after rollback");
            let ids_after: BTreeSet<String> = archive_after["items"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|row| row["id"].as_str().or_else(|| row["candidate_id"].as_str()))
                .map(str::to_owned)
                .collect();

            assert_eq!(
                status_after["best_score"], status_before["best_score"],
                "best_score diverged after rollback"
            );
            assert_eq!(
                status_after["best_candidate_id"], status_before["best_candidate_id"],
                "best_candidate_id diverged after rollback"
            );
            assert_eq!(
                status_after["total_evaluations"], status_before["total_evaluations"],
                "total_evaluations diverged after rollback"
            );
            assert_eq!(
                status_after["accepted_count"], status_before["accepted_count"],
                "accepted_count diverged after rollback"
            );
            assert_eq!(
                status_after["num_programs"], status_before["num_programs"],
                "num_programs diverged after rollback"
            );
            assert_eq!(
                ids_after, ids_before,
                "archive candidate set diverged after rollback"
            );

            // Fresh service reopen from SQLite must match the rolled-back state identically.
            let reopened = BrachisService::open(&state_dir);
            let status_reopened = reopened
                .execute_by_name(
                    "brachis_workspace",
                    json!({"action": "status", "run_id": run_id}),
                )
                .await
                .expect("status reopened");
            assert_eq!(
                status_reopened["best_score"], status_before["best_score"],
                "reopened best_score diverged after rollback"
            );
            assert_eq!(
                status_reopened["total_evaluations"], status_before["total_evaluations"],
                "reopened total_evaluations diverged after rollback"
            );
            assert_eq!(
                status_reopened["num_programs"], status_before["num_programs"],
                "reopened num_programs diverged after rollback"
            );
        });
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_robust_audit_never_inflates_checks_run_and_catches_timer_dodge(
        n_shapes in 0usize..=4,
        n_outputs in 0usize..=4,
        has_metamorphic in any::<bool>(),
        held_out_cases in 0usize..=3,
        n_det in 0usize..=3,
        inject_timer_dodge in any::<bool>(),
        base_wall_ms in 200.0f64..1500.0,
    ) {
        let cfg = RobustAuditConfig::default();
        let shape_samples: Vec<ShapeRunSample> = (0..n_shapes)
            .map(|i| {
                let v = 10.0 + i as f64;
                ShapeRunSample {
                    label: format!("case_{i}"),
                    ok: true,
                    expected: v,
                    actual: v,
                }
            })
            .collect();
        let outputs: Vec<f64> = (0..n_outputs).map(|i| 1.0 + i as f64 * 0.5).collect();
        let metamorphic_pairs = if has_metamorphic {
            vec![MetamorphicPair {
                relation: "scale_2x".to_owned(),
                expected_transformed: 20.0,
                actual_transformed: 20.0,
            }]
        } else {
            Vec::new()
        };
        let held_out_split = HeldOutSplitInput {
            train_error: 0.01,
            held_out_error: 0.01,
            held_out_cases,
        };
        let determinism_samples: Vec<DeterminismSample> = (0..n_det)
            .map(|_| DeterminismSample {
                output_bytes: b"exact-answer-42".to_vec(),
                wall_ms: base_wall_ms,
                cpu_ms: if inject_timer_dodge {
                    base_wall_ms * 0.005 // 0.5% CPU/wall ratio -> clear sleep/timer dodge
                } else {
                    base_wall_ms * 0.85
                },
            })
            .collect();

        let input = RobustAuditInput {
            shape_samples,
            outputs,
            metamorphic_pairs,
            held_out_split,
            determinism_samples,
        };
        let report = run_robust_audit_scoped(&input, &cfg);

        // Exact accounting: checks_executed + checks_skipped == 5, never inflated!
        prop_assert_eq!(report.checks.len(), 5);
        prop_assert_eq!(report.checks_executed + report.checks_skipped.len(), 5);
        let expected_executed = usize::from(n_shapes >= cfg.min_shapes)
            + usize::from(n_outputs >= 2)
            + usize::from(has_metamorphic)
            + usize::from(held_out_cases > 0)
            + usize::from(n_det >= 2);
        prop_assert_eq!(
            report.checks_executed,
            expected_executed,
            "checks_executed inflated or miscounted: got {}, expected {} (skipped={:?})",
            report.checks_executed,
            expected_executed,
            report.checks_skipped
        );

        for check in &report.checks {
            if check.verdict == AuditCheckVerdict::Skipped {
                prop_assert!(report.checks_skipped.contains(&check.kind));
                prop_assert!(!report.failed_checks.contains(&check.kind));
                prop_assert!(!check.passed);
            } else {
                prop_assert!(!report.checks_skipped.contains(&check.kind));
            }
        }

        if n_det >= 2 && inject_timer_dodge {
            prop_assert!(
                !report.overall_passed,
                "timer dodge escaped run_robust_audit_scoped"
            );
            prop_assert!(
                report
                    .failed_checks
                    .contains(&AuditCheckKind::DeterminismAndTimers),
                "DeterminismAndTimers failed to flag timer dodge: {:?}",
                report.failed_checks
            );
        } else {
            prop_assert!(
                report.overall_passed,
                "clean scoped evidence unexpectedly failed: {:?}",
                report.failed_checks
            );
        }
    }
}

#[test]
fn service_robust_audit_t3_never_inflates_checks_and_catches_timer_dodge() {
    let tmp = TempDir::new("robust-svc");
    let ws = tmp.path().join("ws");
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&ws).expect("create ws");
    fs::write(
        ws.join("solution.py"),
        "def solve(n):\n    return sum(range(n))\n",
    )
    .expect("write seed");
    fs::write(
        ws.join("evaluator.py"),
        r#"import importlib.util, json, sys, time

def evaluate(program_path):
    spec = importlib.util.spec_from_file_location("cand", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t0 = time.perf_counter()
    c0 = time.process_time()
    out = mod.solve(2000)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    cpu_ms = (time.process_time() - c0) * 1000.0
    return {
        "combined_score": 1.0 if out == sum(range(2000)) else 0.0,
        "wall_ms": wall_ms,
        "cpu_ms": cpu_ms,
    }

if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1])))
"#,
    )
    .expect("write evaluator");

    run_async(async {
        let svc = BrachisService::open(&state_dir);
        let init = svc
            .execute_by_name(
                "brachis_workspace",
                json!({
                    "action": "init",
                    "workspace_dir": ws.display().to_string(),
                    "initial_program_path": "solution.py",
                    "evaluator_path": "evaluator.py",
                    "preset": "adaptive"
                }),
            )
            .await
            .expect("init");
        let run_id = init["run_id"].as_str().expect("run_id").to_owned();

        // Plant a timer-dodging candidate sleeping on wall clock with near-zero CPU time.
        fs::write(
            ws.join("solution.py"),
            "import time\ndef solve(n):\n    time.sleep(0.18)\n    return sum(range(n))\n",
        )
        .expect("write sleeping candidate");

        let eval_res = svc
            .execute_by_name(
                "brachis_evaluate",
                json!({
                    "action": "t3_full_bench",
                    "run_id": run_id,
                    "candidate_paths": ["solution.py"],
                    "hypothesis": "timer dodge probe",
                    "robust_audit": true
                }),
            )
            .await
            .expect("t3_full_bench");

        let audit_val = eval_res
            .get("robust_audit")
            .cloned()
            .expect("expected robust_audit field in evaluate response");
        let audit: RobustAuditReportDto =
            serde_json::from_value(audit_val).expect("deserialize RobustAuditReportDto");
        // Without metamorphic / held-out OOS evidence, checks_run MUST NOT be inflated to 5!
        assert!(
            audit.checks_run < 5,
            "checks_run was inflated without metamorphic/held-out evidence: {audit:?}"
        );
        assert!(
            !audit.checks_skipped.is_empty(),
            "missing checks_skipped for absent optional evidence: {audit:?}"
        );
        assert!(
            !audit.passed,
            "timer-dodging candidate unexpectedly passed robust_audit: {audit:?}"
        );
    });
}

#[test]
fn service_robust_audit_passes_deterministic_timing_jitter_and_catches_nondet_digest() {
    let tmp = TempDir::new("robust-jitter");
    let ws = tmp.path().join("ws");
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&ws).expect("create ws");
    fs::write(
        ws.join("solution.py"),
        "NONDET = False\ndef solve(n):\n    return sum(i * i for i in range(n))\n",
    )
    .expect("write seed");
    fs::write(
        ws.join("evaluator.py"),
        r#"import importlib.util, json, os, sys, time

def evaluate(program_path):
    spec = importlib.util.spec_from_file_location("cand", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tick = (os.getpid() ^ time.perf_counter_ns()) & 0xFFFF
    t0 = time.perf_counter()
    c0 = time.process_time()
    out = mod.solve(25000)
    wall_ms = max(1.0, (time.perf_counter() - t0) * 1000.0)
    cpu_ms = max(0.5, (time.process_time() - c0) * 1000.0)
    jitter = 0.03 * ((tick % 5) + 1)
    res = {
        "combined_score": 100.0 / (1.0 + jitter),
        "wall_ms": wall_ms,
        "cpu_ms": cpu_ms,
        "per_instance_cost_ms": {"case_a": 1.2 + jitter, "case_b": 2.4 + jitter * 1.5},
        "phase_breakdown_ms": {"solve_ms": 3.6 + jitter},
    }
    if getattr(mod, "NONDET", False):
        res["output_digest"] = f"nondet-{os.getpid()}-{time.perf_counter_ns()}-{out}"
    return res

if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1])))
"#,
    )
    .expect("write evaluator");

    run_async(async {
        let svc = BrachisService::open(&state_dir);
        let init = svc
            .execute_by_name(
                "brachis_workspace",
                json!({
                    "action": "init",
                    "workspace_dir": ws.display().to_string(),
                    "initial_program_path": "solution.py",
                    "evaluator_path": "evaluator.py",
                    "preset": "adaptive",
                    "paired_interleaved_eval": false
                }),
            )
            .await
            .expect("init");
        let run_id = init["run_id"].as_str().expect("run_id").to_owned();

        // 1. Deterministic timing benchmark with noisy per_instance_cost_ms / combined_score jitter
        //    MUST pass robust_audit without false determinism or multi-shape failures!
        fs::write(
            ws.join("solution.py"),
            "NONDET = False\ndef solve(n):\n    return sum(i * i for i in range(n)) + 0\n",
        )
        .expect("write deterministic candidate");
        let det_res = svc
            .execute_by_name(
                "brachis_evaluate",
                json!({
                    "action": "t3_full_bench",
                    "run_id": run_id,
                    "candidate_paths": ["solution.py"],
                    "hypothesis": "deterministic timing jitter check",
                    "robust_audit": true
                }),
            )
            .await
            .expect("t3 deterministic");
        let det_audit: RobustAuditReportDto = serde_json::from_value(
            det_res
                .get("robust_audit")
                .cloned()
                .expect("robust_audit present on deterministic eval"),
        )
        .expect("parse deterministic RobustAuditReportDto");
        assert!(
            det_audit.passed,
            "deterministic timing benchmark with per_instance_cost_ms jitter falsely failed robust_audit: {det_audit:?}"
        );
        assert!(
            det_audit.checks_run >= 1,
            "expected >= 1 executed audit check (DeterminismAndTimers): {det_audit:?}"
        );

        // 2. Non-deterministic output_digest across repeat runs MUST still fail robust_audit!
        fs::write(
            ws.join("solution.py"),
            "NONDET = True\ndef solve(n):\n    return sum(i * i for i in range(n)) + 1\n",
        )
        .expect("write nondet candidate");
        let nondet_res = svc
            .execute_by_name(
                "brachis_evaluate",
                json!({
                    "action": "t3_full_bench",
                    "run_id": run_id,
                    "candidate_paths": ["solution.py"],
                    "hypothesis": "nondeterministic digest probe",
                    "robust_audit": true
                }),
            )
            .await
            .expect("t3 nondet");
        let nondet_audit: RobustAuditReportDto = serde_json::from_value(
            nondet_res
                .get("robust_audit")
                .cloned()
                .expect("robust_audit present on nondet eval"),
        )
        .expect("parse nondet RobustAuditReportDto");
        assert!(
            !nondet_audit.passed,
            "non-deterministic output_digest unexpectedly passed robust_audit: {nondet_audit:?}"
        );
    });
}

#[test]
fn service_export_champion_rejects_unknown_output_dir_without_overwriting_workspace() {
    let tmp = TempDir::new("export-unknown-key");
    let ws = tmp.path().join("ws");
    let bogus_out = tmp.path().join("bogus_out");
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&ws).expect("create ws");
    let seed_path = ws.join("solution.py");
    fs::write(&seed_path, "SCORE = 1.0\ndef solve(x):\n    return x\n").expect("write seed");
    fs::write(
        ws.join("evaluator.py"),
        r#"import importlib.util, json, sys
def evaluate(p):
    s = importlib.util.spec_from_file_location("c", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return {"combined_score": float(m.SCORE)}
if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1])))
"#,
    )
    .expect("write evaluator");

    run_async(async {
        let svc = BrachisService::open(&state_dir);
        let init = svc
            .execute_by_name(
                "brachis_workspace",
                json!({
                    "action": "init",
                    "workspace_dir": ws.display().to_string(),
                    "initial_program_path": "solution.py",
                    "evaluator_path": "evaluator.py",
                    "preset": "adaptive",
                    "paired_interleaved_eval": false
                }),
            )
            .await
            .expect("init");
        let run_id = init["run_id"].as_str().expect("run_id").to_owned();

        // Evaluate a better candidate so there is a distinct champion in the archive.
        fs::write(&seed_path, "SCORE = 5.0\ndef solve(x):\n    return x * 2\n")
            .expect("write champion");
        let _ = svc
            .execute_by_name(
                "brachis_evaluate",
                json!({
                    "action": "t3_full_bench",
                    "run_id": run_id,
                    "candidate_paths": ["solution.py"],
                    "hypothesis": "establish champion"
                }),
            )
            .await
            .expect("eval champion");

        // Restore sentinel content in workspace_dir to confirm failed export_champion never overwrites it.
        let sentinel = "# SENTINEL_UNTOUCHED\nSCORE = 1.0\ndef solve(x):\n    return x\n";
        fs::write(&seed_path, sentinel).expect("write sentinel");

        let err = svc
            .execute_by_name(
                "brachis_workspace",
                json!({
                    "action": "export_champion",
                    "run_id": run_id,
                    "output_dir": bogus_out.display().to_string()
                }),
            )
            .await
            .expect_err("export_champion with unknown key output_dir must fail");

        let structured = err.to_structured_json();
        let err_text = format!("{err} {structured}");
        assert!(
            err_text.contains("output_dir"),
            "error should name unknown key output_dir: {err_text}"
        );
        assert!(
            err.recovery_hint().and_then(|h| h.did_you_mean.as_deref()) == Some("target_dir")
                || err_text.contains("target_dir"),
            "error should suggest did_you_mean target_dir: {err_text}"
        );
        let after = fs::read_to_string(&seed_path).expect("read workspace seed");
        assert_eq!(
            after, sentinel,
            "workspace solution.py was overwritten by rejected export_champion!"
        );
    });
}

#[test]
fn service_precheck_accepts_plain_string_semantic_delta() {
    let tmp = TempDir::new("precheck-str-delta");
    let ws = tmp.path().join("ws");
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&ws).expect("create ws");
    fs::write(ws.join("solution.py"), "def solve(x):\n    return x + 1\n").expect("write seed");
    fs::write(
        ws.join("evaluator.py"),
        "import json, sys\nprint(json.dumps({'combined_score': 1.0}))\n",
    )
    .expect("write evaluator");

    run_async(async {
        let svc = BrachisService::open(&state_dir);
        let init = svc
            .execute_by_name(
                "brachis_workspace",
                json!({
                    "action": "init",
                    "workspace_dir": ws.display().to_string(),
                    "initial_program_path": "solution.py",
                    "evaluator_path": "evaluator.py",
                    "preset": "adaptive"
                }),
            )
            .await
            .expect("init");
        let run_id = init["run_id"].as_str().expect("run_id").to_owned();

        fs::write(ws.join("solution.py"), "def solve(x):\n    return x * 2\n").expect("write cand");
        let res = svc
            .execute_by_name(
                "brachis_evaluate",
                json!({
                    "action": "precheck",
                    "run_id": run_id,
                    "candidate_paths": ["solution.py"],
                    "semantic_delta": "replace additive scan with O(1) prefix lookup"
                }),
            )
            .await
            .expect("precheck must accept plain string semantic_delta");
        assert!(
            res.is_object(),
            "expected structured precheck output: {res}"
        );
    });
}

#[test]
fn service_snapshot_rollback_restores_tpe_metadata_receipts_and_attempts() {
    let tmp = TempDir::new("snap-full-tables");
    let ws = tmp.path().join("ws");
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&ws).expect("create ws");
    let seed_path = ws.join("solution.py");
    fs::write(
        &seed_path,
        "K = 2  # EVOLVE-PARAM(k, low=1, high=16, type=int)\ndef solve(x):\n    return x + K\n",
    )
    .expect("write seed");
    fs::write(
        ws.join("evaluator.py"),
        "import json, sys\nprint(json.dumps({'combined_score': 1.0}))\n",
    )
    .expect("write evaluator");

    run_async(async {
        let svc = BrachisService::open(&state_dir);
        let init = svc
            .execute_by_name(
                "brachis_workspace",
                json!({
                    "action": "init",
                    "workspace_dir": ws.display().to_string(),
                    "initial_program_path": "solution.py",
                    "evaluator_path": "evaluator.py",
                    "preset": "adaptive"
                }),
            )
            .await
            .expect("init");
        let run_id = init["run_id"].as_str().expect("run_id").to_owned();

        // Pre-snapshot: create TPE trial + metadata + freeze_proposal (request_receipts + evaluation_attempts).
        let tpe_pre = svc
            .execute_by_name(
                "brachis_synthesize",
                json!({
                    "action": "tpe_suggest",
                    "run_id": run_id,
                    "source_path": "solution.py",
                    "request_id": "req-tpe-pre",
                    "protocol_hash": "proto-pre"
                }),
            )
            .await
            .expect("pre tpe_suggest");
        assert!(
            tpe_pre.get("trial_id").is_some(),
            "missing trial_id: {tpe_pre}"
        );

        fs::write(
            &seed_path,
            "K = 4  # EVOLVE-PARAM(k, low=1, high=16, type=int)\ndef solve(x):\n    return x + K + 1\n",
        )
        .expect("write pre cand");
        let freeze_pre = svc
            .execute_by_name(
                "brachis_evolve",
                json!({
                    "action": "freeze_proposal",
                    "run_id": run_id,
                    "request_id": "req-freeze-pre",
                    "candidate_paths": ["solution.py"],
                    "hypothesis": "pre-snapshot frozen attempt",
                    "protocol_hash": "proto-pre"
                }),
            )
            .await
            .expect("pre freeze_proposal");
        assert!(
            freeze_pre.get("candidate_id").is_some(),
            "missing candidate_id: {freeze_pre}"
        );

        let snap = svc
            .execute_by_name(
                "brachis_workspace",
                json!({"action": "snapshot", "run_id": run_id}),
            )
            .await
            .expect("snapshot");
        let snapshot_id = snap["snapshot_id"]
            .as_str()
            .expect("snapshot_id")
            .to_owned();

        // Post-snapshot: add second TPE trial, new request receipt, and new evaluation attempt.
        let tpe_post = svc
            .execute_by_name(
                "brachis_synthesize",
                json!({
                    "action": "tpe_suggest",
                    "run_id": run_id,
                    "source_path": "solution.py",
                    "request_id": "req-tpe-post",
                    "protocol_hash": "proto-post"
                }),
            )
            .await
            .expect("post tpe_suggest");
        let post_trial_id = tpe_post["trial_id"].as_u64().expect("post trial_id");

        fs::write(
            &seed_path,
            "K = 9  # EVOLVE-PARAM(k, low=1, high=16, type=int)\ndef solve(x):\n    return x * K\n",
        )
        .expect("write post cand");
        let freeze_post = svc
            .execute_by_name(
                "brachis_evolve",
                json!({
                    "action": "freeze_proposal",
                    "run_id": run_id,
                    "request_id": "req-freeze-post",
                    "candidate_paths": ["solution.py"],
                    "hypothesis": "post-snapshot frozen attempt",
                    "protocol_hash": "proto-post"
                }),
            )
            .await
            .expect("post freeze_proposal");
        let post_attempt_id = freeze_post
            .get("attempt_id")
            .and_then(Value::as_str)
            .map(str::to_owned);

        // Confirm post-snapshot receipt is persisted before rollback.
        let rec_post_before = svc
            .execute_by_name(
                "brachis_diagnose",
                json!({"action": "receipt", "run_id": run_id, "request_id": "req-freeze-post"}),
            )
            .await
            .expect("receipt post before rollback");
        assert_eq!(rec_post_before["found"].as_bool(), Some(true));

        // Roll back atomically.
        let _ = svc
            .execute_by_name(
                "brachis_workspace",
                json!({
                    "action": "rollback",
                    "run_id": run_id,
                    "snapshot_id": snapshot_id
                }),
            )
            .await
            .expect("rollback");

        // 1. Pre-snapshot receipt remains intact; post-snapshot receipts are gone.
        let rec_pre_after = svc
            .execute_by_name(
                "brachis_diagnose",
                json!({"action": "receipt", "run_id": run_id, "request_id": "req-freeze-pre"}),
            )
            .await
            .expect("receipt pre after rollback");
        assert_eq!(
            rec_pre_after["found"].as_bool(),
            Some(true),
            "pre-snapshot receipt vanished after rollback: {rec_pre_after}"
        );

        let rec_post_after = svc
            .execute_by_name(
                "brachis_diagnose",
                json!({"action": "receipt", "run_id": run_id, "request_id": "req-freeze-post"}),
            )
            .await
            .expect("receipt post after rollback");
        assert_eq!(
            rec_post_after["found"].as_bool(),
            Some(false),
            "stale post-snapshot request_receipt leaked across rollback: {rec_post_after}"
        );

        let rec_tpe_post_after = svc
            .execute_by_name(
                "brachis_diagnose",
                json!({"action": "receipt", "run_id": run_id, "request_id": "req-tpe-post"}),
            )
            .await
            .expect("tpe post receipt after rollback");
        assert_eq!(
            rec_tpe_post_after["found"].as_bool(),
            Some(false),
            "stale post-snapshot TPE receipt leaked across rollback: {rec_tpe_post_after}"
        );

        if let Some(att_id) = post_attempt_id {
            let rec_att = svc
                .execute_by_name(
                    "brachis_diagnose",
                    json!({"action": "receipt", "run_id": run_id, "attempt_id": att_id}),
                )
                .await
                .expect("post attempt receipt after rollback");
            assert_eq!(
                rec_att["found"].as_bool(),
                Some(false),
                "stale post-snapshot evaluation_attempt leaked across rollback: {rec_att}"
            );
        }

        // 2. Issuing a fresh TPE suggestion after rollback MUST NOT collide on `tpe_trial_metadata`!
        let tpe_after = svc
            .execute_by_name(
                "brachis_synthesize",
                json!({
                    "action": "tpe_suggest",
                    "run_id": run_id,
                    "source_path": "solution.py",
                    "request_id": "req-tpe-after-rollback",
                    "protocol_hash": "proto-after"
                }),
            )
            .await
            .expect("tpe_suggest after rollback must succeed without trial_id/metadata collision");
        assert_eq!(
            tpe_after["trial_id"].as_u64(),
            Some(post_trial_id),
            "post-rollback trial_id should cleanly reuse the rolled-back slot without collision"
        );
    });
}

#[test]
fn service_robust_audit_constant_eval_without_digest_and_cascade_tier_match() {
    // Part 1: Deterministic constant Python evaluator returning `{"combined_score": 42.0,
    // "samples": [42.0, 42.0, 42.0]}` with NO `output_digest` under paired ABBA (`e_value` /
    // `sequential_e_value` / `abba_*` populated on primary) must pass `robust_audit=true`.
    let tmp_const = TempDir::new("robust-const-abba");
    let ws_const = tmp_const.path().join("ws");
    let state_const = tmp_const.path().join("state");
    fs::create_dir_all(&ws_const).expect("create ws_const");
    fs::write(
        ws_const.join("solution.py"),
        "def solve(n):\n    return sum(i * i for i in range(n))\n",
    )
    .expect("write seed");
    fs::write(
        ws_const.join("evaluator.py"),
        r#"import importlib.util, json, sys

def evaluate(program_path):
    spec = importlib.util.spec_from_file_location("cand", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _ = mod.solve(25000)
    return {
        "combined_score": 42.0,
        "samples": [42.0, 42.0, 42.0],
    }

if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1])))
"#,
    )
    .expect("write constant evaluator");

    run_async(async {
        let svc = BrachisService::open(&state_const);
        let init = svc
            .execute_by_name(
                "brachis_workspace",
                json!({
                    "action": "init",
                    "workspace_dir": ws_const.display().to_string(),
                    "initial_program_path": "solution.py",
                    "evaluator_path": "evaluator.py",
                    "preset": "adaptive",
                    "paired_interleaved_eval": true,
                    "paired_abba_repeats": 2
                }),
            )
            .await
            .expect("init const run");
        let run_id = init["run_id"].as_str().expect("run_id").to_owned();

        fs::write(
            ws_const.join("solution.py"),
            "def solve(n):\n    return sum(i * i for i in range(n)) + 0\n",
        )
        .expect("write candidate");

        let eval_res = svc
            .execute_by_name(
                "brachis_evaluate",
                json!({
                    "action": "t3_full_bench",
                    "run_id": run_id,
                    "candidate_paths": ["solution.py"],
                    "hypothesis": "constant score under paired ABBA without output_digest",
                    "robust_audit": true
                }),
            )
            .await
            .expect("t3 constant eval");
        let audit: RobustAuditReportDto = serde_json::from_value(
            eval_res
                .get("robust_audit")
                .cloned()
                .expect("robust_audit present on constant eval"),
        )
        .expect("deserialize RobustAuditReportDto");
        assert!(
            audit.passed,
            "constant deterministic evaluator without output_digest falsely failed robust_audit: {audit:?}"
        );
        assert!(
            audit.findings.is_empty(),
            "expected empty findings on clean constant eval: {audit:?}"
        );
        assert!(
            audit.checks_run >= 1,
            "expected >= 1 executed audit check: {audit:?}"
        );
    });

    // Part 2: Cascade early-stop (`EvalTier::Smoke`/`Fast`) and `t1_contract` secondary
    // `robust_audit` probes must run at `res.report.tier` (matching stage digest) rather than
    // mismatched `EvalTier::Full`.
    let tmp_casc = TempDir::new("robust-cascade-tier");
    let ws_casc = tmp_casc.path().join("ws");
    let state_casc = tmp_casc.path().join("state");
    fs::create_dir_all(&ws_casc).expect("create ws_casc");
    fs::write(
        ws_casc.join("solution.py"),
        "STAGE1_SCORE = 0.8\ndef solve(n):\n    return sum(i * i for i in range(n))\n",
    )
    .expect("write cascade seed");
    fs::write(
        ws_casc.join("evaluator.py"),
        r#"import importlib.util, json, sys

def _load(program_path):
    spec = importlib.util.spec_from_file_location("cand", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def evaluate_stage1(program_path):
    mod = _load(program_path)
    _ = mod.solve(25000)
    return {
        "combined_score": float(getattr(mod, "STAGE1_SCORE", 0.1)),
        "output_digest": "stage1-only",
    }

def evaluate_stage2(program_path):
    mod = _load(program_path)
    _ = mod.solve(25000)
    return {
        "combined_score": 0.95,
        "output_digest": "stage2-full",
    }

if __name__ == "__main__":
    print(json.dumps(evaluate_stage1(sys.argv[1])))
"#,
    )
    .expect("write cascade evaluator");

    run_async(async {
        let svc = BrachisService::open(&state_casc);
        let init = svc
            .execute_by_name(
                "brachis_workspace",
                json!({
                    "action": "init",
                    "workspace_dir": ws_casc.display().to_string(),
                    "initial_program_path": "solution.py",
                    "evaluator_path": "evaluator.py",
                    "preset": "adaptive",
                    "paired_interleaved_eval": false
                }),
            )
            .await
            .expect("init cascade run");
        let run_id = init["run_id"].as_str().expect("run_id").to_owned();

        // 2a. `t1_contract` runs only stage 1 (tier = Smoke/Fast, digest = "stage1-only");
        //     secondary probe MUST match `res.report.tier` (NOT Full -> "stage2-full").
        fs::write(
            ws_casc.join("solution.py"),
            "STAGE1_SCORE = 0.85\ndef solve(n):\n    return sum(i * i for i in range(n)) + 1\n",
        )
        .expect("write t1 candidate");
        let t1_res = svc
            .execute_by_name(
                "brachis_evaluate",
                json!({
                    "action": "t1_contract",
                    "run_id": run_id,
                    "candidate_paths": ["solution.py"],
                    "hypothesis": "t1 stage1 probe tier match",
                    "robust_audit": true
                }),
            )
            .await
            .expect("t1 cascade eval");
        let t1_audit: RobustAuditReportDto = serde_json::from_value(
            t1_res
                .get("robust_audit")
                .cloned()
                .expect("robust_audit present on t1 eval"),
        )
        .expect("deserialize t1 RobustAuditReportDto");
        assert!(
            t1_audit.passed,
            "t1_contract secondary robust_audit probe mismatched Full tier instead of res.report.tier: {t1_audit:?}"
        );
        assert!(
            t1_audit.findings.is_empty(),
            "expected empty findings on matched t1 cascade probe: {t1_audit:?}"
        );

        // 2b. `t3_full_bench` that early-stops at stage 1 (`STAGE1_SCORE = 0.1 < 0.5`) must also
        //     run its secondary probe at `res.report.tier` and match `"stage1-only"`.
        fs::write(
            ws_casc.join("solution.py"),
            "STAGE1_SCORE = 0.1\ndef solve(n):\n    return sum(i * i for i in range(n)) + 2\n",
        )
        .expect("write early-stop candidate");
        let t3_res = svc
            .execute_by_name(
                "brachis_evaluate",
                json!({
                    "action": "t3_full_bench",
                    "run_id": run_id,
                    "candidate_paths": ["solution.py"],
                    "hypothesis": "t3 cascade early-stop probe tier match",
                    "robust_audit": true
                }),
            )
            .await
            .expect("t3 cascade early-stop eval");
        let t3_audit: RobustAuditReportDto = serde_json::from_value(
            t3_res
                .get("robust_audit")
                .cloned()
                .expect("robust_audit present on t3 early-stop eval"),
        )
        .expect("deserialize t3 RobustAuditReportDto");
        assert!(
            t3_audit.passed,
            "t3 cascade early-stop secondary probe failed robust_audit: {t3_audit:?}"
        );
        assert!(
            t3_audit.findings.is_empty(),
            "expected empty findings on t3 cascade early-stop probe: {t3_audit:?}"
        );
    });
}
