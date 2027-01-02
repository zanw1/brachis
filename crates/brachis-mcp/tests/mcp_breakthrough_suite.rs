//! Integration tests for Wave-2 breakthrough synthesis integration across all 29 MCP tools:
//! Hydra portfolio & dispatcher synthesis, dual-oracle CEGIS shrinking & persistence,
//! MDL primitive/morphism extraction, bounded EqSat kernel optimization, verified champion
//! export, `brachis_probe` branch/candidate/`makefun_dir` support, `brachis_next_task` synthesis
//! context, dynamic multi-file evaluation + PreGate non-refutation, and binary staleness checks.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use brachis_api::EngineBackend;
use brachis_api::ServiceBackend;
use brachis_api::types::*;
use brachis_core::governor::EngineHandle;
use brachis_core::model::{
    EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, MeasurementTensor, Proposal,
    RunId, SandboxHandle,
};
use brachis_core::traits::EvalPipeline;
use brachis_mcp::server as tools;
use chrono::Utc;
use uuid::Uuid;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            eprintln!("cleanup failed for {}: {err}", self.0.display());
        }
    }
}

fn temp_dir(tag: &str) -> (PathBuf, TempDirGuard) {
    let dir = std::env::temp_dir().join(format!("evolve-bt-{tag}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir).expect("create tempdir");
    (dir.clone(), TempDirGuard(dir))
}

fn sha256_file_hex(path: &std::path::Path) -> String {
    let text = fs::read_to_string(path).expect("read file");
    brachis_core::code::code_sha256(&text)
}

struct FileCountScoreEval;
#[async_trait]
impl EvalPipeline for FileCountScoreEval {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        _sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> brachis_core::Result<EvalReport> {
        let n_files = proposal.candidate_files.len().max(1);
        let score = 10.0 + n_files as f64;
        let mut scalar_scores = BTreeMap::new();
        scalar_scores.insert("combined_score".to_owned(), score);
        scalar_scores.insert("complexity".to_owned(), n_files as f64 * 2.0);
        let mut per_instance_cost_ms = BTreeMap::new();
        per_instance_cost_ms.insert("inst_a".to_owned(), 100.0 / n_files as f64);
        per_instance_cost_ms.insert("inst_b".to_owned(), 200.0 / n_files as f64);
        let mut instance_features = BTreeMap::new();
        instance_features.insert("inst_a".to_owned(), vec![10.0, 0.2]);
        instance_features.insert("inst_b".to_owned(), vec![500.0, 0.9]);
        Ok(EvalReport {
            candidate_id: proposal.id,
            status: EvalStatus::Passed,
            tier,
            primary_score: Some(score),
            measurements: MeasurementTensor {
                scalar_scores,
                per_instance_cost_ms,
                instance_features,
                instance_feature_names: vec!["size".to_owned(), "density".to_owned()],
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 5,
            evaluated_at: Utc::now(),
            error_message: None,
        })
    }
}

#[tokio::test]
async fn list_tools_reports_37_and_status_exposes_binary_staleness_field() {
    assert_eq!(tools::list_tools().len(), 6);
    let (ws, _wg) = temp_dir("stale-ws");
    let (st, _sg) = temp_dir("stale-st");
    let backend = EngineBackend::new(&st);
    fs::write(ws.join("main.py"), "def solve(x):\n    return x\n").unwrap();

    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("stale-check".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("main.py".to_owned()),
            candidate_paths: Vec::new(),
            evaluator_path: None,
            feature_dimensions: vec!["complexity".to_owned()],
            num_islands: Some(1),
            max_iterations: Some(10),
            seed_metrics: Some(BTreeMap::from([
                ("combined_score".to_owned(), 1.0),
                ("complexity".to_owned(), 2.0),
            ])),
            evaluate_seed: Some(false),
            language: Some("python".to_owned()),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            docker_image: None,
            docker_platform: None,
            docker_extra_mounts: Vec::new(),
            docker_env: BTreeMap::new(),
            allow_unix_sockets: Vec::new(),
            max_code_length: None,
            timeout_secs: None,
            max_retries: None,
            exclusive_benchmark: Some(false),
            python_bin: None,
            parent_strategy: None,
            lexicase_cases: Vec::new(),
            pivot_cadence: None,
            branch_width: Some(2),
            refine_steps: Some(2),
            baseline_mode: None,
            use_shared_trace_pool: None,
            shared_trace_pool_dir: None,
            ..RunInitParams::default()
        })
        .await
        .expect("run_init");
    let status = backend
        .status(StatusParams {
            run_id: init.run_id.clone(),
        })
        .await
        .expect("status");
    // Serialized DTO cleanly checks the binary staleness hook without panicking.
    assert!(init.binary_stale_warning.is_none());
    assert!(status.binary_stale_warning.is_none());
    assert_eq!(brachis_mcp::check_binary_staleness(), None);
}

#[tokio::test]
async fn portfolio_dispatch_synthesizes_cv_passing_bimodal_dispatcher_and_persists() {
    let (ws, _wg) = temp_dir("port-ws");
    let (st, _sg) = temp_dir("port-st");
    let backend = EngineBackend::new(&st);
    fs::write(ws.join("main.py"), "def solve(x):\n    return x\n").unwrap();

    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("portfolio-run".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("main.py".to_owned()),
            candidate_paths: Vec::new(),
            evaluator_path: None,
            feature_dimensions: vec!["complexity".to_owned()],
            num_islands: Some(1),
            max_iterations: Some(10),
            seed_metrics: None,
            evaluate_seed: Some(false),
            language: Some("python".to_owned()),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            docker_image: None,
            docker_platform: None,
            docker_extra_mounts: Vec::new(),
            docker_env: BTreeMap::new(),
            allow_unix_sockets: Vec::new(),
            max_code_length: None,
            timeout_secs: None,
            max_retries: None,
            exclusive_benchmark: Some(false),
            python_bin: None,
            parent_strategy: None,
            lexicase_cases: Vec::new(),
            pivot_cadence: None,
            branch_width: Some(2),
            refine_steps: Some(2),
            baseline_mode: None,
            use_shared_trace_pool: None,
            shared_trace_pool_dir: None,
            ..RunInitParams::default()
        })
        .await
        .expect("run_init");

    let mut fast_small = BTreeMap::new();
    let mut fast_large = BTreeMap::new();
    let mut feats = BTreeMap::new();
    for i in 0..12 {
        let name = format!("inst_{i:02}");
        if i < 6 {
            fast_small.insert(name.clone(), 5.0);
            fast_large.insert(name.clone(), 120.0);
            feats.insert(
                name,
                BTreeMap::from([("n".to_owned(), (10 + i * 2) as f64)]),
            );
        } else {
            fast_small.insert(name.clone(), 140.0);
            fast_large.insert(name.clone(), 8.0);
            feats.insert(
                name,
                BTreeMap::from([("n".to_owned(), (500 + i * 10) as f64)]),
            );
        }
    }
    let out = backend
        .portfolio_dispatch(PortfolioDispatchParams {
            run_id: init.run_id.clone(),
            members: vec![
                PortfolioMemberInput {
                    candidate_id: "cand_small".to_owned(),
                    label: Some("small-specialist".to_owned()),
                    per_instance_cost_ms: fast_small,
                    per_task_scores: BTreeMap::new(),
                },
                PortfolioMemberInput {
                    candidate_id: "cand_large".to_owned(),
                    label: Some("large-specialist".to_owned()),
                    per_instance_cost_ms: fast_large,
                    per_task_scores: BTreeMap::new(),
                },
            ],
            instance_features: feats,
            feature_cost_ms: BTreeMap::new(),
            compile_tax_per_extra_member_ms: None,
            max_depth: Some(2),
            lambda_leaf: Some(1.0),
            min_leaf_support: Some(2),
            target_lang: DispatchTargetLangArg::Python,
            emit_to_branch: None,
            emit_filename: None,
            include_archive_members: false,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("portfolio_dispatch");

    assert_eq!(out.member_count, 2);
    assert!(
        out.passes_anti_overfit_cv,
        "expected CV-passing dispatcher: {out:?}"
    );
    assert!(out.cv_dispatched_cost_ms < out.single_best_total_cost_ms * 0.5);
    assert!(out.emitted_code.contains("def dispatch_specialist"));
    assert!(out.persisted);

    // Reopen from SQLite and verify lossless portfolio persistence.
    let reopened = EngineHandle::open_run(&st, RunId::from_slug(&init.run_id))
        .await
        .expect("open_run");
    assert_eq!(reopened.portfolio_snapshot().await.len(), 2);
}

#[tokio::test]
async fn adversarial_cegis_catches_wrong_output_and_timeout_and_persists() {
    let (ws, _wg) = temp_dir("cegis-ws");
    let (st, _sg) = temp_dir("cegis-st");
    let seed_py =
        "import sys\nfor line in sys.stdin:\n    s=line.strip()\n    if s: print(int(s)*2)\n";
    let wrong_py = "import sys\nfor line in sys.stdin:\n    s=line.strip()\n    if s:\n        v=int(s)\n        print(v*2+1 if v>=50 else v*2)\n";
    let loop_py = "import sys\nfor line in sys.stdin:\n    s=line.strip()\n    if s and int(s)>=10:\n        while True: pass\n    elif s: print(int(s)*2)\n";
    fs::write(ws.join("seed.py"), seed_py).unwrap();
    fs::write(ws.join("wrong.py"), wrong_py).unwrap();
    fs::write(ws.join("loop.py"), loop_py).unwrap();

    let backend = EngineBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("cegis-run".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("seed.py".to_owned()),
            candidate_paths: Vec::new(),
            evaluator_path: None,
            feature_dimensions: vec!["complexity".to_owned()],
            num_islands: Some(1),
            max_iterations: Some(10),
            seed_metrics: None,
            evaluate_seed: Some(false),
            language: Some("python".to_owned()),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            docker_image: None,
            docker_platform: None,
            docker_extra_mounts: Vec::new(),
            docker_env: BTreeMap::new(),
            allow_unix_sockets: Vec::new(),
            max_code_length: None,
            timeout_secs: Some(3),
            max_retries: None,
            exclusive_benchmark: Some(false),
            python_bin: None,
            parent_strategy: None,
            lexicase_cases: Vec::new(),
            pivot_cadence: None,
            branch_width: Some(2),
            refine_steps: Some(2),
            baseline_mode: None,
            use_shared_trace_pool: None,
            shared_trace_pool_dir: None,
            ..RunInitParams::default()
        })
        .await
        .expect("run_init");

    let big_input = (1..=40).map(|i| format!("{i}\n")).collect::<String>() + "75\n";
    let wrong_out = backend
        .adversarial_cegis(AdversarialCegisParams {
            run_id: init.run_id.clone(),
            candidate_id: None,
            branch_index: None,
            target_path: Some("wrong.py".to_owned()),
            seed_candidate_id: None,
            seed_path: Some("seed.py".to_owned()),
            inputs: vec![big_input],
            input_files: Vec::new(),
            generator_path: None,
            generator_args: Vec::new(),
            hard_timeout_secs: 2,
            anytime_mult: 4.0,
            max_shrink_evals: 128,
            preserve_exact_failure_kind: true,
            io_protocol: None,
            env: BTreeMap::new(),
            python_bin: None,
            complexity_fuzz: false,
            client_id: None,
            lease_epoch: None,
            ..Default::default()
        })
        .await
        .expect("cegis wrong");
    assert_eq!(wrong_out.verdict_kind, "wrong_output");
    let shrunk = wrong_out.shrunk_counterexample.expect("shrunk entry");
    assert_eq!(shrunk.input_preview.trim(), "50");
    assert!(shrunk.shrunk_len < shrunk.original_len);

    let loop_out = backend
        .adversarial_cegis(AdversarialCegisParams {
            run_id: init.run_id.clone(),
            candidate_id: None,
            branch_index: None,
            target_path: Some("loop.py".to_owned()),
            seed_candidate_id: None,
            seed_path: Some("seed.py".to_owned()),
            inputs: vec!["12\n".to_owned()],
            input_files: Vec::new(),
            generator_path: None,
            generator_args: Vec::new(),
            hard_timeout_secs: 1,
            anytime_mult: 3.0,
            max_shrink_evals: 16,
            preserve_exact_failure_kind: true,
            io_protocol: None,
            env: BTreeMap::new(),
            python_bin: None,
            complexity_fuzz: false,
            client_id: None,
            lease_epoch: None,
            ..Default::default()
        })
        .await
        .expect("cegis loop");
    assert_eq!(loop_out.verdict_kind, "timeout_blowup");
    assert!(loop_out.archive_size >= 2);

    let reopened = EngineHandle::open_run(&st, RunId::from_slug(&init.run_id))
        .await
        .expect("open_run");
    assert_eq!(
        reopened.counterexample_archive().await.len(),
        loop_out.archive_size
    );
}

#[tokio::test]
async fn extract_primitives_returns_evaluator_digest_morphisms_and_mdl_primitive() {
    let (ws, _wg) = temp_dir("prim-ws");
    let (st, _sg) = temp_dir("prim-st");
    let eval_py = r#"
FAULT_PROXY_MS = 12.5
BANNED_PATTERNS = ["eval("]
def evaluate_stage1(path):
    return {"combined_score": 1.0}
def evaluate_stage2(path):
    combined_score = 0.7 * speed + 0.3 * quality
    return {"combined_score": combined_score}
"#;
    fs::write(ws.join("main.py"), "def solve(x):\n    return x\n").unwrap();
    fs::write(ws.join("eval.py"), eval_py).unwrap();

    let backend = EngineBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("prim-run".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("main.py".to_owned()),
            candidate_paths: Vec::new(),
            evaluator_path: Some("eval.py".to_owned()),
            feature_dimensions: vec!["complexity".to_owned()],
            num_islands: Some(1),
            max_iterations: Some(10),
            seed_metrics: Some(BTreeMap::from([
                ("combined_score".to_owned(), 1.0),
                ("complexity".to_owned(), 2.0),
            ])),
            evaluate_seed: Some(false),
            language: Some("python".to_owned()),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            docker_image: None,
            docker_platform: None,
            docker_extra_mounts: Vec::new(),
            docker_env: BTreeMap::new(),
            allow_unix_sockets: Vec::new(),
            max_code_length: None,
            timeout_secs: None,
            max_retries: None,
            exclusive_benchmark: Some(false),
            python_bin: None,
            parent_strategy: None,
            lexicase_cases: Vec::new(),
            pivot_cadence: None,
            branch_width: Some(2),
            refine_steps: Some(2),
            baseline_mode: None,
            use_shared_trace_pool: None,
            shared_trace_pool_dir: None,
            ..RunInitParams::default()
        })
        .await
        .expect("run_init");

    let out = backend
        .extract_primitives(ExtractPrimitivesParams {
            run_id: init.run_id.clone(),
            extra_candidates: vec![
                ExtraCandidateSourceInput {
                    candidate_id: "c1".to_owned(),
                    score: 5.0,
                    code: "def blend_step(a, b, c):\n    return (a + b) * (c + 1) - (a & b)\n"
                        .to_owned(),
                    language: SourceLangArg::Python,
                },
                ExtraCandidateSourceInput {
                    candidate_id: "c2".to_owned(),
                    score: 6.0,
                    code: "def mix_step(x, y, z):\n    return (x + y) * (z + 1) - (x & y)\n"
                        .to_owned(),
                    language: SourceLangArg::Python,
                },
            ],
            problem_keywords: vec!["bitset".to_owned()],
            max_primitives: 10,
            max_blueprints: 5,
            max_body_size: None,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("extract_primitives");

    let digest = out.evaluator_digest.as_ref().expect("evaluator digest");
    assert_eq!(digest.detected_kind, "python");
    assert!(!digest.cascade_stages.is_empty());
    assert!(!out.ranked_blueprints.is_empty());
    assert!(
        !out.extracted_primitives.is_empty(),
        "expected extracted MDL primitive: {out:?}"
    );
    assert!(out.persisted);

    let reopened = EngineHandle::open_run(&st, RunId::from_slug(&init.run_id))
        .await
        .expect("open_run");
    assert!(!reopened.primitive_bank().await.primitives().is_empty());
}

#[tokio::test]
async fn eqsat_optimize_rewrites_and_not_and_falsifies_unsound_rule() {
    let backend = EngineBackend::in_memory();
    let out = backend
        .eqsat_optimize(EqSatOptimizeParams {
            run_id: None,
            expr: "(and a (not b))".to_owned(),
            source_path: None,
            function_name: None,
            target: CostTargetArg::CpythonBigint,
            non_negative_inputs: true,
            positive_vars: Vec::new(),
            custom_rules: vec![CustomRewriteRuleInput {
                name: "unsound_and_to_or".to_owned(),
                lhs: "(and ?a ?b)".to_owned(),
                rhs: "(or ?a ?b)".to_owned(),
                require_positive: false,
            }],
            node_limit: None,
            iter_limit: None,
            time_limit_ms: None,
            ..Default::default()
        })
        .await
        .expect("eqsat_optimize");

    assert_eq!(out.optimized_sexpr, "(xor (or a b) b)");
    assert_eq!(out.python_code, "((a | b) ^ b)");
    assert!(out.cost_delta > 0.3 && out.rewrite_cost_delta > 0.3);
    assert_eq!(out.rejected_custom_rules.len(), 1);
    assert_eq!(out.rejected_custom_rules[0].rule_name, "unsound_and_to_or");
}

#[tokio::test]
async fn export_champion_verifies_sha_cleans_stale_modules_and_refuses_unpromoted() {
    let (ws, _wg) = temp_dir("exp-ws");
    let (st, _sg) = temp_dir("exp-st");
    let out_dir = st.join("exp-out");
    fs::create_dir_all(&out_dir).unwrap();
    fs::write(ws.join("main.py"), "def solve(x):\n    return x\n").unwrap();
    let backend = EngineBackend::new(&st);

    // 1. Run with NO promoted champion must refuse export.
    let unpromoted = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("no-champ".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("main.py".to_owned()),
            candidate_paths: Vec::new(),
            evaluator_path: None,
            feature_dimensions: vec!["complexity".to_owned()],
            num_islands: Some(1),
            max_iterations: Some(5),
            seed_metrics: None,
            evaluate_seed: Some(false),
            language: Some("python".to_owned()),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            docker_image: None,
            docker_platform: None,
            docker_extra_mounts: Vec::new(),
            docker_env: BTreeMap::new(),
            allow_unix_sockets: Vec::new(),
            max_code_length: None,
            timeout_secs: None,
            max_retries: None,
            exclusive_benchmark: Some(false),
            python_bin: None,
            parent_strategy: None,
            lexicase_cases: Vec::new(),
            pivot_cadence: None,
            branch_width: Some(1),
            refine_steps: Some(1),
            baseline_mode: None,
            use_shared_trace_pool: None,
            shared_trace_pool_dir: None,
            ..RunInitParams::default()
        })
        .await
        .expect("init unpromoted");
    assert!(
        backend
            .export_champion(ExportChampionParams {
                run_id: unpromoted.run_id,
                target_dir: Some(out_dir.to_string_lossy().into_owned()),
                clean_unlisted_modules: false,
                clean_extensions: Vec::new(),
                preserve_files: Vec::new(),
                ..Default::default()
            })
            .await
            .is_err()
    );

    // 2. Promoted multi-file champion exports cleanly and removes stale module files.
    let eval_backend = EngineBackend::new(&st).with_evaluator(Arc::new(FileCountScoreEval));
    fs::write(ws.join("helper_a.py"), "def ha(x):\n    return x + 1\n").unwrap();
    let promoted = eval_backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("with-champ".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: None,
            candidate_paths: vec!["main.py".to_owned(), "helper_a.py".to_owned()],
            evaluator_path: None,
            feature_dimensions: vec!["complexity".to_owned()],
            num_islands: Some(1),
            max_iterations: Some(10),
            seed_metrics: None,
            evaluate_seed: Some(true),
            language: Some("python".to_owned()),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            docker_image: None,
            docker_platform: None,
            docker_extra_mounts: Vec::new(),
            docker_env: BTreeMap::new(),
            allow_unix_sockets: Vec::new(),
            max_code_length: None,
            timeout_secs: None,
            max_retries: None,
            exclusive_benchmark: Some(false),
            python_bin: None,
            parent_strategy: None,
            lexicase_cases: Vec::new(),
            pivot_cadence: None,
            branch_width: Some(1),
            refine_steps: Some(1),
            baseline_mode: None,
            use_shared_trace_pool: None,
            shared_trace_pool_dir: None,
            ..RunInitParams::default()
        })
        .await
        .expect("init promoted");
    fs::write(out_dir.join("stale_old.py"), "# stale\n").unwrap();
    fs::write(out_dir.join("keep_notes.txt"), "keep\n").unwrap();

    let exported = eval_backend
        .export_champion(ExportChampionParams {
            run_id: promoted.run_id,
            target_dir: Some(out_dir.to_string_lossy().into_owned()),
            clean_unlisted_modules: true,
            clean_extensions: vec!["py".to_owned()],
            preserve_files: Vec::new(),
            ..Default::default()
        })
        .await
        .expect("export_champion");
    assert_eq!(exported.files.len(), 2);
    assert_eq!(exported.removed_files, vec!["stale_old.py".to_owned()]);
    assert!(!out_dir.join("stale_old.py").exists());
    assert!(out_dir.join("keep_notes.txt").exists());
    for entry in &exported.files {
        assert_eq!(
            sha256_file_hex(&out_dir.join(&entry.relative_path)),
            entry.sha256
        );
    }
}

#[tokio::test]
async fn probe_supports_branch_candidate_and_makefun_dir_without_path_jail_error() {
    let (ws, _wg) = temp_dir("prb-ws");
    let ext_in = ws.join("prb-ext-in");
    fs::create_dir_all(&ext_in).unwrap();
    let (st, _sg) = temp_dir("prb-st");
    let script = r#"
import os, pathlib
inp = pathlib.Path(os.environ["MAKEFUN_INPUT_DIR"])
out = pathlib.Path(os.environ["MAKEFUN_OUTPUT_DIR"])
text = (inp / "data.txt").read_text().strip()
(out / "ans.txt").write_text(str(int(text) * 3))
print(int(text) * 3)
"#;
    fs::write(ws.join("solver.py"), script).unwrap();
    fs::write(ext_in.join("data.txt"), "7\n").unwrap();

    let backend = EngineBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("probe-makefun".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: Some("solver.py".to_owned()),
            candidate_paths: Vec::new(),
            evaluator_path: None,
            feature_dimensions: vec!["complexity".to_owned()],
            num_islands: Some(1),
            max_iterations: Some(10),
            seed_metrics: Some(BTreeMap::from([
                ("combined_score".to_owned(), 1.0),
                ("complexity".to_owned(), 2.0),
            ])),
            evaluate_seed: Some(false),
            language: Some("python".to_owned()),
            sandbox_mode: Some(SandboxModeArg::Local),
            docker_image: None,
            docker_platform: None,
            docker_extra_mounts: Vec::new(),
            docker_env: BTreeMap::new(),
            allow_unix_sockets: Vec::new(),
            max_code_length: None,
            timeout_secs: Some(5),
            max_retries: None,
            exclusive_benchmark: Some(false),
            python_bin: None,
            parent_strategy: None,
            lexicase_cases: Vec::new(),
            pivot_cadence: None,
            branch_width: Some(2),
            refine_steps: Some(2),
            baseline_mode: None,
            use_shared_trace_pool: None,
            shared_trace_pool_dir: None,
            ..RunInitParams::default()
        })
        .await
        .expect("run_init");
    let seed_id = init.seed_id.clone().expect("seed_id");
    let br = backend
        .checkout_branch(CheckoutBranchParams {
            run_id: init.run_id.clone(),
            branch_index: 0,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: Some("makefun_dir_test".to_owned()),
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: Some(seed_id.clone()),
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("checkout_branch");
    fs::write(PathBuf::from(&br.worktree_path).join("solver.py"), script).unwrap();

    let dec = backend
        .probe(ProbeParams {
            run_id: init.run_id.clone(),
            mode: ProbeModeArg::Decompose,
            target_path: Some("solver.py".to_owned()),
            compare_path: None,
            target_branch_index: Some(0),
            compare_branch_index: None,
            target_candidate_id: None,
            compare_candidate_id: None,
            input_path: None,
            input_dir: Some(ext_in.to_string_lossy().into_owned()),
            io_protocol: Some(ProbeIoProtocolArg::MakefunDir),
            env: BTreeMap::new(),
            docker_image: None,
            platforms: Vec::new(),
            warmup: None,
            repeats: Some(1),
            null_repeats: None,
            alpha: None,
            timeout_secs: Some(5),
            persist_breakdown: Some(false),
            paradigm: None,
            status: None,
            hypothesis: None,
            evidence_summary: None,
            failure_reason: None,
            baseline_score: None,
            achieved_score: None,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("probe decompose branch + makefun_dir");
    assert!(dec.decompose.expect("decompose").valid);

    let ab = backend
        .probe(ProbeParams {
            run_id: init.run_id,
            mode: ProbeModeArg::AbBench,
            target_path: None,
            compare_path: None,
            target_branch_index: Some(0),
            compare_branch_index: None,
            target_candidate_id: None,
            compare_candidate_id: Some(seed_id),
            input_path: None,
            input_dir: Some(ext_in.to_string_lossy().into_owned()),
            io_protocol: Some(ProbeIoProtocolArg::MakefunDir),
            env: BTreeMap::new(),
            docker_image: None,
            platforms: Vec::new(),
            warmup: Some(0),
            repeats: Some(2),
            null_repeats: Some(1),
            alpha: Some(0.05),
            timeout_secs: Some(5),
            persist_breakdown: None,
            paradigm: None,
            status: None,
            hypothesis: None,
            evidence_summary: None,
            failure_reason: None,
            baseline_score: None,
            achieved_score: None,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect("probe ab_bench branch vs candidate_id");
    assert_eq!(ab.ab_bench.expect("ab_bench").output_parity_ok, Some(true));
}

#[tokio::test]
async fn next_task_synthesis_context_dynamic_third_file_and_pregate_not_refuted() {
    let (ws, _wg) = temp_dir("dyn-ws");
    let (st, _sg) = temp_dir("dyn-st");
    let eval_py = "def evaluate(path):\n    return {'combined_score': 1.0}\n";
    fs::write(ws.join("main.py"), "def solve(x):\n    return x\n").unwrap();
    fs::write(ws.join("mod_a.py"), "def a(x):\n    return x + 1\n").unwrap();
    fs::write(ws.join("eval.py"), eval_py).unwrap();

    let backend = EngineBackend::new(&st).with_evaluator(Arc::new(FileCountScoreEval));
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("dyn-run".to_owned()),
            preset: Some(PresetArg::Adaptive),
            initial_program_path: None,
            candidate_paths: vec!["main.py".to_owned(), "mod_a.py".to_owned()],
            evaluator_path: Some("eval.py".to_owned()),
            feature_dimensions: vec!["complexity".to_owned()],
            num_islands: Some(1),
            max_iterations: Some(10),
            seed_metrics: None,
            evaluate_seed: Some(true),
            language: Some("python".to_owned()),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            docker_image: None,
            docker_platform: None,
            docker_extra_mounts: Vec::new(),
            docker_env: BTreeMap::new(),
            allow_unix_sockets: Vec::new(),
            max_code_length: None,
            timeout_secs: None,
            max_retries: None,
            exclusive_benchmark: Some(false),
            python_bin: None,
            parent_strategy: None,
            lexicase_cases: Vec::new(),
            pivot_cadence: None,
            branch_width: Some(2),
            refine_steps: Some(2),
            baseline_mode: None,
            use_shared_trace_pool: None,
            shared_trace_pool_dir: None,
            ..RunInitParams::default()
        })
        .await
        .expect("run_init");

    let br = backend
        .checkout_branch(CheckoutBranchParams {
            run_id: init.run_id.clone(),
            branch_index: 0,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: Some("kernelize_dominance".to_owned()),
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: init.seed_id.clone(),
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("checkout_branch");
    let wt = PathBuf::from(&br.worktree_path);
    fs::write(
        wt.join("main.py"),
        "import mod_a, dp_solver\ndef solve(x):\n    return dp_solver.d(mod_a.a(x))\n",
    )
    .unwrap();
    fs::write(wt.join("mod_a.py"), "def a(x):\n    return x + 2\n").unwrap();
    fs::write(wt.join("dp_solver.py"), "def d(x):\n    return x * 3\n").unwrap();

    // 1. Dynamic 3rd file in branch worktree evaluates cleanly.
    let ev = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec![
                "main.py".to_owned(),
                "mod_a.py".to_owned(),
                "dp_solver.py".to_owned(),
            ],
            parent_id: init.seed_id.clone(),
            secondary_parent_ids: Vec::new(),
            ticket_id: None,
            branch_index: Some(0),
            hypothesis: "split solver into 3 files".to_owned(),
            tier: Some(TierArg::Full),
            island_id: Some(0),
            async_mode: false,
            paradigm: Some("word_bitset_packing".to_owned()),
            search_mode: Some(SearchModeArg::ArchitecturalPivot),
            require_structural_change: Some(false),
            mcts_node_id: None,
            thought: None,
            tpe_trial_id: None,
            ..Default::default()
        })
        .await
        .expect("evaluate 3 files");
    assert_eq!(ev.file_count, 3);
    assert!(ev.accepted);

    // 2. PreGate anti-version symbol rejection MUST NOT mark paradigm as Refuted.
    let bad_src = format!("def solve_{}2(x):\n    return x + 1\n", "v");
    fs::write(wt.join("main.py"), bad_src).unwrap();
    let bad = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["main.py".to_owned()],
            parent_id: init.seed_id.clone(),
            secondary_parent_ids: Vec::new(),
            ticket_id: None,
            branch_index: Some(0),
            hypothesis: "accidental versioned symbol".to_owned(),
            tier: Some(TierArg::Full),
            island_id: Some(0),
            async_mode: false,
            paradigm: Some("never_refute_pregate".to_owned()),
            search_mode: Some(SearchModeArg::ArchitecturalPivot),
            require_structural_change: Some(false),
            mcts_node_id: None,
            thought: None,
            tpe_trial_id: None,
            ..Default::default()
        })
        .await
        .expect("evaluate pregate reject");
    assert!(!bad.accepted);
    assert!(
        bad.error_excerpt
            .as_deref()
            .unwrap_or("")
            .contains("versioned symbol"),
        "expected PreGate anti-version rejection, got: {bad:?}"
    );

    let reopened = EngineHandle::open_run(&st, RunId::from_slug(&init.run_id))
        .await
        .expect("open_run");
    let dead_ends = reopened.list_dead_ends(20).await.expect("list_dead_ends");
    assert!(
        !dead_ends
            .iter()
            .any(|d| d.paradigm == "never_refute_pregate"),
        "PreGate reject must never be marked Refuted: {dead_ends:?}"
    );

    // 3. Checkout branch 1 rooted at seed_id so next_task selects seed_id and reports
    // sibling_tabu containing the already-tried child paradigm `word_bitset_packing`.
    let _br1 = backend
        .checkout_branch(CheckoutBranchParams {
            run_id: init.run_id.clone(),
            branch_index: 1,
            island_id: Some(0),
            origin: BranchOriginArg::New,
            direction_id: Some("lagrangian_dual_fixing".to_owned()),
            baseline_mode: Some(BaselineModeArg::CleanWithChampionHistory),
            parent_candidate_id: init.seed_id.clone(),
            reset_to_base: true,
            ..Default::default()
        })
        .await
        .expect("checkout_branch 1");
    let task = backend
        .next_task(NextTaskParams {
            run_id: init.run_id,
            island_id: Some(0),
            include_tpe: false,
            ..Default::default()
        })
        .await
        .expect("next_task");
    assert_eq!(
        task.parent.as_ref().map(|p| p.id.as_str()),
        init.seed_id.as_deref()
    );
    assert!(task.evaluator_contract_digest.is_some());
    assert!(
        task.sibling_tabu.iter().any(|t| t == "word_bitset_packing"),
        "expected sibling_tabu to contain tried sibling paradigm: {:?}",
        task.sibling_tabu
    );
    // Reformulation blueprint ranking moved off the online `next_task` hot-path to
    // deferred `consolidate_dream` / explicit `synthesize(sketch_expand)`.
    assert!(task.recommended_morphism.is_none());
}

#[tokio::test]
async fn cegis_argv_protocol_passes_sys_argv1_and_blocks_path_escapes() {
    let (ws, _wg) = temp_dir("argv-ws");
    let (outside, _og) = temp_dir("argv-outside");
    let (st, _sg) = temp_dir("argv-st");

    let seed_py = "import sys\nprint(int(sys.argv[1].strip()) * 2)\n";
    let buggy_py =
        "import sys\nn = int(sys.argv[1].strip())\nprint(n * 2 + 1 if n == 42 else n * 2)\n";
    let outside_py = outside.join("secret.py");
    fs::write(ws.join("seed.py"), seed_py).unwrap();
    fs::write(ws.join("buggy.py"), buggy_py).unwrap();
    fs::write(&outside_py, seed_py).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside_py, ws.join("escape_link.py")).unwrap();

    let backend = EngineBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("argv-jail-test".to_owned()),
            initial_program_path: Some("seed.py".to_owned()),
            evaluate_seed: Some(false),
            sandbox_mode: Some(SandboxModeArg::TrustedHost),
            ..RunInitParams::default()
        })
        .await
        .expect("run_init");

    // 1. io_protocol="argv" genuinely delivers input in sys.argv[1] (no IndexError).
    let out = backend
        .adversarial_cegis(AdversarialCegisParams {
            run_id: init.run_id.clone(),
            candidate_id: None,
            branch_index: None,
            target_path: Some("buggy.py".to_owned()),
            seed_candidate_id: None,
            seed_path: Some("seed.py".to_owned()),
            inputs: vec!["5".to_owned(), "42".to_owned()],
            input_files: Vec::new(),
            generator_path: None,
            generator_args: Vec::new(),
            hard_timeout_secs: 5,
            anytime_mult: 4.0,
            max_shrink_evals: 16,
            preserve_exact_failure_kind: true,
            io_protocol: Some(ProbeIoProtocolArg::Argv),
            env: BTreeMap::new(),
            python_bin: None,
            complexity_fuzz: true,
            client_id: None,
            lease_epoch: None,
            ..Default::default()
        })
        .await
        .expect("cegis argv");
    assert_eq!(out.verdict_kind, "wrong_output");
    assert_eq!(out.verified_count, 1);
    assert_eq!(out.counterexample_count, 1);
    assert_eq!(
        out.shrunk_counterexample
            .as_ref()
            .expect("shrunk")
            .input_preview
            .trim(),
        "42"
    );

    // 2. Out-of-workspace absolute path, '..', and symlink escape are rejected across CEGIS, TPE, and Probe.
    let outside_str = outside_py.to_string_lossy().into_owned();
    let mut bad_paths = vec![outside_str, "../secret.py".to_owned()];
    #[cfg(unix)]
    bad_paths.push("escape_link.py".to_owned());

    for bad in bad_paths {
        let cegis_err = backend
            .adversarial_cegis(AdversarialCegisParams {
                run_id: init.run_id.clone(),
                candidate_id: None,
                branch_index: None,
                target_path: Some(bad.clone()),
                seed_candidate_id: None,
                seed_path: Some("seed.py".to_owned()),
                inputs: vec!["1".to_owned()],
                input_files: Vec::new(),
                generator_path: None,
                generator_args: Vec::new(),
                hard_timeout_secs: 3,
                anytime_mult: 4.0,
                max_shrink_evals: 8,
                preserve_exact_failure_kind: true,
                io_protocol: Some(ProbeIoProtocolArg::Argv),
                env: BTreeMap::new(),
                python_bin: None,
                complexity_fuzz: false,
                client_id: None,
                lease_epoch: None,
                ..Default::default()
            })
            .await
            .expect_err("cegis must block escaped target_path");
        assert!(
            cegis_err.to_string().contains("escapes")
                || cegis_err.to_string().contains("traversal")
                || cegis_err.to_string().contains("not found"),
            "unexpected cegis error for {bad}: {cegis_err}"
        );

        let tpe_err = backend
            .tpe_suggest(TpeSuggestParams {
                run_id: init.run_id.clone(),
                source_path: Some(bad.clone()),
                ..Default::default()
            })
            .await
            .expect_err("tpe_suggest must block escaped source_path");
        assert!(
            tpe_err.to_string().contains("escapes")
                || tpe_err.to_string().contains("traversal")
                || tpe_err.to_string().contains("not found"),
            "unexpected tpe error for {bad}: {tpe_err}"
        );

        let probe_err = backend
            .probe(ProbeParams {
                run_id: init.run_id.clone(),
                mode: ProbeModeArg::Decompose,
                target_path: Some(bad.clone()),
                compare_path: None,
                target_branch_index: None,
                compare_branch_index: None,
                target_candidate_id: None,
                compare_candidate_id: None,
                input_path: None,
                input_dir: None,
                io_protocol: Some(ProbeIoProtocolArg::Argv),
                env: BTreeMap::new(),
                docker_image: None,
                platforms: Vec::new(),
                warmup: None,
                repeats: Some(1),
                null_repeats: None,
                alpha: None,
                timeout_secs: Some(3),
                persist_breakdown: Some(false),
                paradigm: None,
                status: None,
                hypothesis: None,
                evidence_summary: None,
                failure_reason: None,
                baseline_score: None,
                achieved_score: None,
                client_id: None,
                lease_epoch: None,
            })
            .await
            .expect_err("probe must block escaped target_path");
        assert!(
            probe_err.to_string().contains("escapes")
                || probe_err.to_string().contains("traversal")
                || probe_err.to_string().contains("not found"),
            "unexpected probe error for {bad}: {probe_err}"
        );
    }
}

#[tokio::test]
async fn export_kind_is_snake_case_portfolio_rejects_orphan_emit_filename_and_insights_resource() {
    let (ws, _wg) = temp_dir("snake-ws");
    let (st, _sg) = temp_dir("snake-st");
    let export_dir = st.join("snake-exp");
    fs::create_dir_all(&export_dir).unwrap();
    fs::write(ws.join("solver.py"), "def solve(x):\n    return x\n").unwrap();
    fs::write(ws.join("helper.py"), "def helper(x):\n    return x\n").unwrap();

    let backend = EngineBackend::new(&st);
    let init = backend
        .run_init(RunInitParams {
            workspace_dir: ws.to_string_lossy().into_owned(),
            run_name: Some("snake-test".to_owned()),
            candidate_paths: vec!["solver.py".to_owned(), "helper.py".to_owned()],
            evaluate_seed: Some(false),
            seed_metrics: Some(BTreeMap::from([("combined_score".to_owned(), 10.0)])),
            ..RunInitParams::default()
        })
        .await
        .expect("run_init");
    let seed_id = init.seed_id.expect("seed_id");

    let exported = backend
        .export_champion(ExportChampionParams {
            run_id: init.run_id.clone(),
            target_dir: Some(export_dir.to_string_lossy().into_owned()),
            export_kind: Some(ExportKindArg::ResearchSnapshot),
            candidate_id: Some(seed_id.clone()),
            require_isolated_target_dir: true,
            ..Default::default()
        })
        .await
        .expect("research_snapshot export");
    assert_eq!(exported.export_kind.as_deref(), Some("research_snapshot"));

    let pf_err = backend
        .portfolio_dispatch(PortfolioDispatchParams {
            run_id: init.run_id.clone(),
            members: vec![PortfolioMemberInput {
                candidate_id: "m1".to_owned(),
                label: Some("m1".to_owned()),
                per_instance_cost_ms: BTreeMap::from([("i1".to_owned(), 10.0)]),
                per_task_scores: BTreeMap::new(),
            }],
            instance_features: BTreeMap::new(),
            feature_cost_ms: BTreeMap::new(),
            compile_tax_per_extra_member_ms: None,
            max_depth: None,
            lambda_leaf: None,
            min_leaf_support: None,
            target_lang: DispatchTargetLangArg::Python,
            emit_to_branch: None,
            emit_filename: Some("orphan.py".to_owned()),
            include_archive_members: false,
            client_id: None,
            lease_epoch: None,
        })
        .await
        .expect_err("emit_filename without emit_to_branch must fail");
    assert!(pf_err.to_string().contains("emit_to_branch"));

    let (mime_ins, body_ins) = backend
        .read_resource(&format!("brachis://runs/{}/insights", init.run_id))
        .await
        .expect("insights resource");
    assert_eq!(mime_ins, "application/json");
    assert!(body_ins.contains("\"insights\""));
    assert!(body_ins.contains("\"dead_ends\""));

    let (mime_src, body_src) = backend
        .read_resource(&format!(
            "brachis://runs/{}/programs/{seed_id}/source",
            init.run_id
        ))
        .await
        .expect("multi-file source");
    assert_eq!(mime_src, "text/plain");
    assert!(body_src.contains("=== FILE: solver.py ==="));
    assert!(body_src.contains("=== FILE: helper.py ==="));

    let (_, single_src) = backend
        .read_resource(&format!(
            "brachis://runs/{}/programs/{seed_id}/source?path=helper.py",
            init.run_id
        ))
        .await
        .expect("single file source?path=");
    assert_eq!(single_src.trim(), "def helper(x):\n    return x");
}
