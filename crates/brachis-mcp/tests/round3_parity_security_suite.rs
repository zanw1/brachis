//! Round 3 parity & security regression suite covering Track D deliverables:
//! 1. `brachis_probe` `input_path` / `input_dir` workspace containment (both `decompose` and `ab_bench`, plus escaping symlink).
//! 2. `brachis_adversarial_cegis` Seatbelt loopback TCP blocking, dangerous env/`python_bin` rejection, and `argv` file-open shrinking.
//! 3. `brachis_export_champion` `target_dir` & `external_artifact_dir` containment.
//! 4. `brachis_evaluate` `executed_operator` validation & persistence.
//! 5. `brachis_supernet(commit_paradigm)` without `created_at` + `status="won"` visibility in `inspect`.
//! 6. `brachis://runs/{run_id}/candidates/{id}/source` alias parity.
//! 7. `brachis-ui` strict CSP (`script-src 'self'`, no `'unsafe-inline'`) & externalized `/assets/boot.js`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use brachis_core::model::{
    EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, MeasurementTensor, Proposal,
    SandboxHandle,
};
use brachis_core::traits::EvalPipeline;
use brachis_mcp::backend::McpBackend;
use brachis_mcp::backend::engine::EngineMcpBackend;
use brachis_mcp::resources::{ResourceTarget, parse_resource_uri};
use brachis_mcp::types::*;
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
    let dir = std::env::temp_dir().join(format!("evolve-r3-{tag}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir).expect("create tempdir");
    (dir.clone(), TempDirGuard(dir))
}

struct SimpleScoreEval;

#[async_trait]
impl EvalPipeline for SimpleScoreEval {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        _sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> brachis_core::Result<EvalReport> {
        let score = if proposal.proposed_code.contains("return x + 1") {
            20.0
        } else {
            10.0
        };
        Ok(EvalReport {
            candidate_id: proposal.id,
            tier,
            status: EvalStatus::Passed,
            primary_score: Some(score),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([
                    ("combined_score".to_owned(), score),
                    ("complexity".to_owned(), 2.0),
                ]),
                ..Default::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            error_message: None,
            duration_ms: 5,
            evaluated_at: Utc::now(),
        })
    }
}

fn base_init_params(ws: &Path, name: &str, sandbox_mode: SandboxModeArg) -> RunInitParams {
    RunInitParams {
        workspace_dir: ws.to_string_lossy().into_owned(),
        run_name: Some(name.to_owned()),
        initial_program_path: Some("main.py".to_owned()),
        feature_dimensions: vec!["complexity".to_owned()],
        num_islands: Some(1),
        max_iterations: Some(10),
        seed_metrics: Some(BTreeMap::from([
            ("combined_score".to_owned(), 10.0),
            ("complexity".to_owned(), 2.0),
        ])),
        evaluate_seed: Some(false),
        language: Some("python".to_owned()),
        sandbox_mode: Some(sandbox_mode),
        exclusive_benchmark: Some(false),
        ..Default::default()
    }
}

fn base_probe_params(run_id: &str, mode: ProbeModeArg) -> ProbeParams {
    ProbeParams {
        run_id: run_id.to_owned(),
        mode,
        target_path: None,
        compare_path: None,
        target_branch_index: None,
        compare_branch_index: None,
        target_candidate_id: None,
        compare_candidate_id: None,
        input_path: None,
        input_dir: None,
        io_protocol: None,
        env: BTreeMap::new(),
        docker_image: None,
        platforms: Vec::new(),
        warmup: None,
        repeats: None,
        null_repeats: None,
        alpha: None,
        timeout_secs: None,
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
    }
}

fn base_cegis_params(run_id: &str) -> AdversarialCegisParams {
    AdversarialCegisParams {
        run_id: run_id.to_owned(),
        candidate_id: None,
        branch_index: None,
        target_path: None,
        seed_candidate_id: None,
        seed_path: None,
        inputs: Vec::new(),
        input_files: Vec::new(),
        generator_path: None,
        generator_args: Vec::new(),
        hard_timeout_secs: 5,
        anytime_mult: 1.5,
        max_shrink_evals: 64,
        preserve_exact_failure_kind: true,
        io_protocol: None,
        env: BTreeMap::new(),
        python_bin: None,
        complexity_fuzz: false,
        client_id: None,
        lease_epoch: None,
        ..Default::default()
    }
}

#[tokio::test]
async fn probe_rejects_outside_input_path_input_dir_and_escaping_symlink() {
    let (ws, _wg) = temp_dir("probe-ws");
    let (st, _sg) = temp_dir("probe-st");
    let (outside, _og) = temp_dir("probe-outside");
    let outside_file = outside.join("secret.txt");
    fs::write(&outside_file, "42\n").unwrap();
    fs::write(
        ws.join("main.py"),
        "import sys\nprint(sys.argv[1] if len(sys.argv) > 1 else 'ok')\n",
    )
    .unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside_file, ws.join("escape_link.txt")).unwrap();

    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(base_init_params(
            &ws,
            "probe-contain",
            SandboxModeArg::Local,
        ))
        .await
        .expect("run_init");

    // Both decompose and ab_bench must reject /etc/hosts, outside dir, `..`, and escaping symlink.
    for mode in [ProbeModeArg::Decompose, ProbeModeArg::AbBench] {
        let compare_path = (mode == ProbeModeArg::AbBench).then(|| "main.py".to_owned());
        let err_hosts = backend
            .probe(ProbeParams {
                target_path: Some("main.py".to_owned()),
                compare_path: compare_path.clone(),
                input_path: Some("/etc/hosts".to_owned()),
                repeats: Some(2),
                warmup: Some(0),
                timeout_secs: Some(5),
                ..base_probe_params(&init.run_id, mode)
            })
            .await
            .expect_err("expected /etc/hosts rejection");
        assert!(
            err_hosts.to_string().contains("escapes") || err_hosts.to_string().contains("root"),
            "unexpected error for /etc/hosts in {mode:?}: {err_hosts}"
        );

        let err_dir = backend
            .probe(ProbeParams {
                target_path: Some("main.py".to_owned()),
                compare_path: compare_path.clone(),
                input_dir: Some(outside.to_string_lossy().into_owned()),
                repeats: Some(2),
                warmup: Some(0),
                timeout_secs: Some(5),
                ..base_probe_params(&init.run_id, mode)
            })
            .await
            .expect_err("expected outside input_dir rejection");
        assert!(
            err_dir.to_string().contains("escapes") || err_dir.to_string().contains("root"),
            "unexpected error for outside dir in {mode:?}: {err_dir}"
        );

        let err_trav = backend
            .probe(ProbeParams {
                target_path: Some("main.py".to_owned()),
                compare_path: compare_path.clone(),
                input_path: Some("../outside/secret.txt".to_owned()),
                repeats: Some(2),
                warmup: Some(0),
                timeout_secs: Some(5),
                ..base_probe_params(&init.run_id, mode)
            })
            .await
            .expect_err("expected .. traversal rejection");
        assert!(
            err_trav.to_string().contains(".."),
            "unexpected error for .. traversal in {mode:?}: {err_trav}"
        );

        #[cfg(unix)]
        {
            let err_sym = backend
                .probe(ProbeParams {
                    target_path: Some("main.py".to_owned()),
                    compare_path,
                    input_path: Some("escape_link.txt".to_owned()),
                    repeats: Some(2),
                    warmup: Some(0),
                    timeout_secs: Some(5),
                    ..base_probe_params(&init.run_id, mode)
                })
                .await
                .expect_err("expected escaping symlink rejection");
            assert!(
                err_sym.to_string().contains("escapes") || err_sym.to_string().contains("root"),
                "unexpected error for escaping symlink in {mode:?}: {err_sym}"
            );
        }
    }
}

#[tokio::test]
async fn cegis_rejects_dangerous_env_custom_python_and_blocks_loopback_tcp() {
    let (ws, _wg) = temp_dir("cegis-sec-ws");
    let (st, _sg) = temp_dir("cegis-sec-st");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("local addr").port();

    let seed_py = "import sys\nprint('ok')\n";
    let cand_py = format!(
        "import socket, sys\ntry:\n    s = socket.create_connection(('127.0.0.1', {port}), timeout=0.5)\n    s.close()\n    print('CONNECTED')\nexcept OSError:\n    print('ok')\n"
    );
    fs::write(ws.join("main.py"), seed_py).unwrap();
    fs::write(ws.join("cand.py"), cand_py).unwrap();

    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(base_init_params(&ws, "cegis-sec", SandboxModeArg::Local))
        .await
        .expect("run_init");

    // Dangerous env keys must be rejected regardless of casing.
    for key in [
        "DYLD_INSERT_LIBRARIES",
        "ld_preload",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONHOME",
    ] {
        let err = backend
            .adversarial_cegis(AdversarialCegisParams {
                target_path: Some("cand.py".to_owned()),
                seed_path: Some("main.py".to_owned()),
                inputs: vec!["x".to_owned()],
                env: BTreeMap::from([(key.to_owned(), "/tmp/evil".to_owned())]),
                ..base_cegis_params(&init.run_id)
            })
            .await
            .expect_err("dangerous env key must be rejected");
        assert!(
            err.to_string().contains("disallowed"),
            "unexpected env rejection message for {key}: {err}"
        );
    }

    // Custom python_bin must be rejected in local sandbox mode.
    let py_err = backend
        .adversarial_cegis(AdversarialCegisParams {
            target_path: Some("cand.py".to_owned()),
            seed_path: Some("main.py".to_owned()),
            inputs: vec!["x".to_owned()],
            python_bin: Some("/bin/echo".to_owned()),
            ..base_cegis_params(&init.run_id)
        })
        .await
        .expect_err("custom python_bin must be rejected in local mode");
    assert!(
        py_err.to_string().contains("python_bin"),
        "unexpected python_bin error: {py_err}"
    );

    // On macOS local mode with sandbox-exec available, Seatbelt must block loopback TCP!
    #[cfg(target_os = "macos")]
    if brachis_core::eval::seatbelt_available() {
        let rep = backend
            .adversarial_cegis(AdversarialCegisParams {
                target_path: Some("cand.py".to_owned()),
                seed_path: Some("main.py".to_owned()),
                inputs: vec!["probe".to_owned()],
                hard_timeout_secs: 5,
                ..base_cegis_params(&init.run_id)
            })
            .await
            .expect("sandboxed cegis run");
        assert_eq!(
            rep.verified_count, 1,
            "expected Seatbelt to block loopback TCP so candidate outputs 'ok', got {rep:?}"
        );
        assert_eq!(rep.counterexample_count, 0);
    }
    drop(listener);
}

#[tokio::test]
async fn cegis_argv_file_open_protocol_stages_file_and_shrinks() {
    let (ws, _wg) = temp_dir("cegis-argv-ws");
    let (st, _sg) = temp_dir("cegis-argv-st");
    let seed = r#"import sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = fh.read().strip()
print(len(data))
"#;
    let buggy = r#"import sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = fh.read().strip()
if "Z" in data:
    print("BAD")
else:
    print(len(data))
"#;
    fs::write(ws.join("main.py"), seed).unwrap();
    fs::write(ws.join("cand.py"), buggy).unwrap();

    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(base_init_params(&ws, "cegis-argv", SandboxModeArg::Local))
        .await
        .expect("run_init");

    let rep = backend
        .adversarial_cegis(AdversarialCegisParams {
            target_path: Some("cand.py".to_owned()),
            seed_path: Some("main.py".to_owned()),
            inputs: vec!["AAAA\nZ\nBBBB\n".to_owned()],
            io_protocol: Some(ProbeIoProtocolArg::Argv),
            hard_timeout_secs: 5,
            max_shrink_evals: 64,
            ..base_cegis_params(&init.run_id)
        })
        .await
        .expect("argv file-open cegis");
    assert_eq!(rep.counterexample_count, 1);
    assert_eq!(rep.verdict_kind, "wrong_output");
    let shrunk = rep.shrunk_counterexample.expect("shrunk counterexample");
    assert!(
        shrunk.shrunk_len < shrunk.original_len,
        "expected shrinking to reduce length: {shrunk:?}"
    );
    assert!(shrunk.input_preview.contains('Z'));
}

#[tokio::test]
async fn export_champion_rejects_outside_target_and_external_artifact_dirs() {
    let (ws, _wg) = temp_dir("exp-sec-ws");
    let (st, _sg) = temp_dir("exp-sec-st");
    let (outside, _og) = temp_dir("exp-sec-out");
    fs::write(ws.join("main.py"), "def solve(x):\n    return x\n").unwrap();

    let backend = EngineMcpBackend::new(&st).with_evaluator(Arc::new(SimpleScoreEval));
    let mut params = base_init_params(&ws, "exp-sec", SandboxModeArg::Local);
    params.evaluate_seed = Some(true);
    let init = backend.run_init(params).await.expect("run_init");

    let err_target = backend
        .export_champion(ExportChampionParams {
            run_id: init.run_id.clone(),
            target_dir: Some(outside.join("escaped").to_string_lossy().into_owned()),
            ..Default::default()
        })
        .await
        .expect_err("outside target_dir must be rejected");
    assert!(err_target.to_string().contains("escapes"));

    let err_ext = backend
        .export_champion(ExportChampionParams {
            run_id: init.run_id,
            target_dir: Some(ws.join("dist").to_string_lossy().into_owned()),
            external_artifact_dir: Some(outside.to_string_lossy().into_owned()),
            ..Default::default()
        })
        .await
        .expect_err("outside external_artifact_dir must be rejected");
    assert!(err_ext.to_string().contains("escapes"));
}

#[tokio::test]
async fn evaluate_validates_executed_operator_and_resource_alias_matches() {
    let (ws, _wg) = temp_dir("op-ws");
    let (st, _sg) = temp_dir("op-st");
    fs::write(ws.join("main.py"), "def solve(x):\n    return x\n").unwrap();

    let backend = EngineMcpBackend::new(&st).with_evaluator(Arc::new(SimpleScoreEval));
    let mut params = base_init_params(&ws, "exec-op", SandboxModeArg::TrustedHost);
    params.evaluate_seed = Some(true);
    let init = backend.run_init(params).await.expect("run_init");

    // Unknown executed_operator must be rejected cleanly.
    let bad = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["main.py".to_owned()],
            hypothesis: "bad op".to_owned(),
            executed_operator: Some("not_a_real_operator".to_owned()),
            ..Default::default()
        })
        .await
        .expect_err("unknown executed_operator must fail");
    assert!(bad.to_string().contains("unknown executed_operator"));

    // Valid executed_operator persists in metadata["executed_supernet_operator"].
    fs::write(ws.join("main.py"), "def solve(x):\n    return x + 1\n").unwrap();
    let ok = backend
        .evaluate_files(EvaluateParams {
            run_id: init.run_id.clone(),
            candidate_paths: vec!["main.py".to_owned()],
            hypothesis: "valid op".to_owned(),
            executed_operator: Some("micro_slot_refine".to_owned()),
            ..Default::default()
        })
        .await
        .expect("valid executed_operator eval");

    let run_handle = brachis_core::governor::EngineHandle::open_run(
        &st,
        brachis_core::model::RunId(init.run_id.clone()),
    )
    .await
    .expect("open run");
    let cid: brachis_core::model::CandidateId = ok.candidate_id.parse().expect("parse cid");
    let stored = run_handle
        .inspect_program(cid)
        .await
        .expect("inspect")
        .expect("stored candidate");
    assert_eq!(
        stored
            .metadata
            .get("executed_supernet_operator")
            .and_then(serde_json::Value::as_str),
        Some("micro_slot_refine")
    );

    // `candidates/{id}/source` parses identically to `programs/{id}/source`.
    let alias_uri = format!(
        "brachis://runs/{}/candidates/{}/source?lines=1-2",
        init.run_id, ok.candidate_id
    );
    let canon_uri = format!(
        "brachis://runs/{}/programs/{}/source?lines=1-2",
        init.run_id, ok.candidate_id
    );
    assert_eq!(
        parse_resource_uri(&alias_uri).expect("parse alias"),
        ResourceTarget::ProgramSource {
            run_id: init.run_id.clone(),
            program_id: ok.candidate_id.clone(),
            path: None,
            lines: Some((1, 2)),
        }
    );
    let (_, alias_text) = backend.read_resource(&alias_uri).await.expect("read alias");
    let (_, canon_text) = backend.read_resource(&canon_uri).await.expect("read canon");
    assert_eq!(alias_text, canon_text);
    assert!(alias_text.contains("return x + 1"));
}

#[tokio::test]
async fn commit_paradigm_without_created_at_surfaces_won_status_in_inspect() {
    let (ws, _wg) = temp_dir("par-ws");
    let (st, _sg) = temp_dir("par-st");
    fs::write(ws.join("main.py"), "def solve(x):\n    return x\n").unwrap();

    let backend = EngineMcpBackend::new(&st);
    let init = backend
        .run_init(base_init_params(&ws, "par-won", SandboxModeArg::Local))
        .await
        .expect("run_init");

    let committed = backend
        .supernet(SupernetToolParams {
            run_id: init.run_id.clone(),
            action: SupernetActionArg::CommitParadigm,
            slot: None,
            payload: serde_json::json!({
                "paradigm": "bit_parallel_dp",
                "hypothesis": "pack state transitions into machine words",
                "status": "won",
                "achieved_score": 42.0,
            }),
            client_id: None,
            lease_epoch: None,
            request_id: None,
        })
        .await
        .expect("commit_paradigm without created_at");
    assert!(committed.ok);

    let inspected = backend
        .supernet(SupernetToolParams {
            run_id: init.run_id,
            action: SupernetActionArg::Inspect,
            slot: None,
            payload: serde_json::json!({}),
            client_id: None,
            lease_epoch: None,
            request_id: None,
        })
        .await
        .expect("inspect supernet");
    let detail_str = inspected.detail.to_string();
    assert!(
        detail_str.contains("bit_parallel_dp") && detail_str.contains("won"),
        "expected won paradigm attempt to be visible in inspect detail: {detail_str}"
    );
}

#[test]
fn ui_csp_forbids_unsafe_inline_scripts_and_loads_external_boot_js() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ui_lib = fs::read_to_string(manifest_dir.join("../brachis-ui/src/lib.rs"))
        .expect("read brachis-ui/src/lib.rs");
    let index_html = fs::read_to_string(manifest_dir.join("../brachis-ui/assets/index.html"))
        .expect("read brachis-ui/assets/index.html");
    let boot_js = fs::read_to_string(manifest_dir.join("../brachis-ui/assets/boot.js"))
        .expect("read brachis-ui/assets/boot.js");

    let csp_line = ui_lib
        .lines()
        .find(|l| l.starts_with("const CSP_HEADER:"))
        .expect("CSP_HEADER constant present");
    let script_src = csp_line
        .split(';')
        .find(|part| part.contains("script-src"))
        .expect("script-src directive present");
    assert!(
        script_src.contains("script-src 'self'") && !script_src.contains("'unsafe-inline'"),
        "script-src must forbid 'unsafe-inline': {script_src}"
    );
    assert!(
        !index_html.contains("<script>"),
        "index.html must not contain inline <script> blocks"
    );
    assert!(
        index_html.contains(r#"<script src="/assets/boot.js"></script>"#),
        "index.html must load /assets/boot.js"
    );
    assert!(boot_js.contains("brachis-ui-theme"));
}
