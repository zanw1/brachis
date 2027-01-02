//! End-to-end CLI regression tests exercising the real compiled `evolve` binary.

use brachis_core::EvolutionConfig;
use brachis_core::eval::{
    sandbox::SandboxProfile,
    timing::{ProcessSpec, run_timed_process_blocking},
};
use std::{fs, process::Command, time::Duration};
use uuid::Uuid;

#[test]
fn final_signoff_high3_init_makefun_and_bench_end_to_end_under_sandbox() {
    let evolve_bin = env!("CARGO_BIN_EXE_brachis");
    let root = std::env::temp_dir().join(format!("evolve-high3-e2e-{}", Uuid::now_v7().simple()));
    let kit_dir = root.join("kit");
    let proj_dir = root.join("proj");
    let lock_path = root.join("bench.lock");
    fs::create_dir_all(&kit_dir).unwrap();
    fs::write(kit_dir.join("RULES.txt"), "timeout: 10s\n").unwrap();
    fs::write(
        kit_dir.join("entry.py"),
        "total = sum(i * i for i in range(500))\nprint(total)\n",
    )
    .unwrap();

    // 1. Run `brachis init --makefun <kit> <proj>`
    let init_out = Command::new(evolve_bin)
        .args([
            "init",
            "--makefun",
            &kit_dir.to_string_lossy(),
            &proj_dir.to_string_lossy(),
            "--force",
        ])
        .output()
        .expect("run brachis init --makefun");
    assert!(
        init_out.status.success(),
        "brachis init --makefun failed: stdout={} stderr={}",
        String::from_utf8_lossy(&init_out.stdout),
        String::from_utf8_lossy(&init_out.stderr)
    );

    let cfg =
        EvolutionConfig::from_file(proj_dir.join("brachis.toml")).expect("parse brachis.toml");
    let eval_cmd = cfg
        .evaluator
        .command
        .as_deref()
        .expect("evaluator.command must be configured");
    let entry_path = cfg
        .initial_program
        .as_deref()
        .expect("initial_program detected");

    // 2. Run `brachis bench --entry <entry.py> --json` directly and verify score fields.
    let bench_out = Command::new(evolve_bin)
        .env("BRACHIS_BENCH_LOCK_PATH", &lock_path)
        .args([
            "bench",
            "--entry",
            &entry_path.to_string_lossy(),
            "--warmup",
            "0",
            "--repeats",
            "2",
            "--json",
        ])
        .output()
        .expect("run brachis bench --json");
    assert!(
        bench_out.status.success(),
        "brachis bench failed: stdout={} stderr={}",
        String::from_utf8_lossy(&bench_out.stdout),
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let bench_json: serde_json::Value =
        serde_json::from_slice(&bench_out.stdout).expect("bench emits valid pretty JSON");
    assert_eq!(bench_json["status"], "passed");
    assert!(
        bench_json["combined_score"]
            .as_f64()
            .is_some_and(f64::is_finite),
        "bench --json must emit finite combined_score: {bench_json}"
    );
    assert!(
        bench_json["primary_score"]
            .as_f64()
            .is_some_and(f64::is_finite),
        "bench --json must emit finite primary_score: {bench_json}"
    );

    // 3. Execute generated `eval_makefun.sh` inside SandboxProfile::restricted (macOS Seatbelt / Linux)
    //    exactly as ShellEvaluator does (EVOLVE_CANDIDATE_PATH + EVOLVE_BENCH_SANDBOX=trusted-host + EVOLVE_BIN).
    let staged_cand = proj_dir.join("candidate_staged.py");
    fs::copy(entry_path, &staged_cand).unwrap();
    let mut spec = ProcessSpec::new("sh", vec!["-c".to_owned(), eval_cmd.to_owned()]);
    spec.cwd = Some(proj_dir.clone());
    spec.timeout = Duration::from_secs(30);
    spec.env.push((
        "EVOLVE_CANDIDATE_PATH".to_owned(),
        staged_cand.display().to_string(),
    ));
    spec.env
        .push(("EVOLVE_BIN".to_owned(), evolve_bin.to_owned()));
    spec.env
        .push(("EVOLVE_BENCH_SANDBOX".to_owned(), "trusted-host".to_owned()));
    spec.env.push((
        "BRACHIS_BENCH_LOCK_PATH".to_owned(),
        lock_path.display().to_string(),
    ));
    spec.sandbox = Some(SandboxProfile::restricted(vec![proj_dir.clone()]));

    let timed = run_timed_process_blocking(&spec).expect("run sandboxed eval_makefun.sh");
    let stdout = String::from_utf8_lossy(&timed.stdout);
    let stderr = String::from_utf8_lossy(&timed.stderr);
    assert!(
        timed.succeeded(),
        "sandboxed eval_makefun.sh failed (exit={:?}, timed_out={}): stdout={stdout} stderr={stderr}",
        timed.exit_code,
        timed.timed_out
    );
    let parsed: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("eval_makefun.sh emitted parseable JSON");
    assert_eq!(parsed["status"], "passed");
    assert!(
        parsed["combined_score"]
            .as_f64()
            .is_some_and(f64::is_finite),
        "eval_makefun.sh must emit finite combined_score: {parsed}"
    );

    // 4. Full end-to-end `brachis run` against the `brachis init --makefun` project with a local mock OpenAI server.
    use std::io::{Read, Write};
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock openai");
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop_srv = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_flag = stop_srv.clone();
    let srv_handle = std::thread::spawn(move || {
        let body = serde_json::json!({
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "```python\ntotal = sum(i * i for i in range(300))\nprint(total)\n```"
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 18, "total_tokens": 30}
        })
        .to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        while !stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf);
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let state_dir = root.join("run_state");
    let run_out = Command::new(evolve_bin)
        .env("BRACHIS_BENCH_LOCK_PATH", &lock_path)
        .args([
            "run",
            "-c",
            &proj_dir.join("brachis.toml").to_string_lossy(),
            "--state-dir",
            &state_dir.to_string_lossy(),
            "--api-base",
            &format!("http://127.0.0.1:{port}/v1"),
            "--iterations",
            "2",
            "--concurrency",
            "1",
        ])
        .env("GEMINI_API_KEY", "dummy-local-key")
        .output()
        .expect("run brachis run on init --makefun project");
    stop_srv.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = srv_handle.join();

    let run_stdout = String::from_utf8_lossy(&run_out.stdout);
    let run_stderr = String::from_utf8_lossy(&run_out.stderr);
    assert!(
        run_out.status.success(),
        "brachis run on init --makefun failed: stdout={run_stdout}\nstderr={run_stderr}"
    );
    let run_summary: serde_json::Value =
        serde_json::from_str(run_stdout.trim()).expect("brachis run prints JSON summary");
    assert!(
        run_summary["total_evaluations"].as_u64().unwrap_or(0) >= 1,
        "expected >= 1 completed evaluations: {run_summary}"
    );
    assert!(
        run_summary["accepted_count"].as_u64().unwrap_or(0) >= 1,
        "expected >= 1 accepted candidate (seed/mutation): {run_summary}"
    );
    assert!(
        run_summary["best_score"]
            .as_f64()
            .is_some_and(f64::is_finite),
        "expected finite best_score from makefun bench: {run_summary}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn review_high3_relative_makefun_init_and_medium3_resume_exhausted_budget_zero_http_calls() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    let evolve_bin = env!("CARGO_BIN_EXE_brachis");
    let root = std::env::temp_dir().join(format!("evolve-rev-e2e-{}", Uuid::now_v7().simple()));
    let kit_dir = root.join("rel_kit");
    let proj_dir = root.join("rel_proj");
    let lock_path = root.join("bench.lock");
    fs::create_dir_all(&kit_dir).unwrap();
    fs::write(kit_dir.join("entry.py"), "print(sum(range(100)))\n").unwrap();

    // 1. Relative `brachis init --makefun ./rel_kit ./rel_proj` must store canonical initial_program
    //    so running from inside `rel_proj` resolves it cleanly.
    let init_out = Command::new(evolve_bin)
        .current_dir(&root)
        .args(["init", "--makefun", "./rel_kit", "./rel_proj", "--force"])
        .output()
        .expect("run relative brachis init --makefun");
    assert!(
        init_out.status.success(),
        "relative init failed: stderr={}",
        String::from_utf8_lossy(&init_out.stderr)
    );
    let cfg =
        EvolutionConfig::from_file(proj_dir.join("brachis.toml")).expect("parse brachis.toml");
    let entry_path = cfg.initial_program.expect("initial_program set");
    assert!(
        entry_path.is_absolute() && entry_path.exists(),
        "initial_program from relative --makefun kit must be canonicalized: {}",
        entry_path.display()
    );

    // 2. Start counting mock OpenAI HTTP server.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock openai");
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop_srv = Arc::new(AtomicBool::new(false));
    let http_hits = Arc::new(AtomicUsize::new(0));
    let stop_flag = stop_srv.clone();
    let hits_srv = http_hits.clone();
    let srv_handle = std::thread::spawn(move || {
        let body = serde_json::json!({
            "id": "chatcmpl-budget",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "```python\nprint(sum(range(50)))\n```"
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 6000, "completion_tokens": 6000, "total_tokens": 12000}
        })
        .to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        while !stop_flag.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    hits_srv.fetch_add(1, Ordering::SeqCst);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf);
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    // Run 1 from inside `proj_dir` with `--max-total-tokens 12000`: first LLM call spends 12,000
    // tokens and exhausts the persisted token budget.
    let state_dir = root.join("budget_state");
    let run1 = Command::new(evolve_bin)
        .env("BRACHIS_BENCH_LOCK_PATH", &lock_path)
        .current_dir(&proj_dir)
        .args([
            "run",
            "-c",
            "brachis.toml",
            "--state-dir",
            &state_dir.to_string_lossy(),
            "--api-base",
            &format!("http://127.0.0.1:{port}/v1"),
            "--iterations",
            "5",
            "--concurrency",
            "1",
            "--max-total-tokens",
            "12000",
        ])
        .env("GEMINI_API_KEY", "dummy-local-key")
        .output()
        .expect("run1");
    assert!(
        run1.status.success(),
        "run1 failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run1.stdout),
        String::from_utf8_lossy(&run1.stderr)
    );
    assert_eq!(
        http_hits.load(Ordering::SeqCst),
        1,
        "run1 should perform exactly 1 LLM call before hitting 12,000-token budget"
    );

    // Run 2A: `--resume` WITHOUT repeating `--max-total-tokens` on CLI!
    // Must inherit persisted max_total_tokens=12000, seed spent=12000, and send ZERO HTTP requests!
    http_hits.store(0, Ordering::SeqCst);
    let run2 = Command::new(evolve_bin)
        .env("BRACHIS_BENCH_LOCK_PATH", &lock_path)
        .current_dir(&proj_dir)
        .args([
            "run",
            "-c",
            "brachis.toml",
            "--resume",
            "--state-dir",
            &state_dir.to_string_lossy(),
            "--api-base",
            &format!("http://127.0.0.1:{port}/v1"),
            "--iterations",
            "10",
            "--concurrency",
            "1",
        ])
        .env("GEMINI_API_KEY", "dummy-local-key")
        .output()
        .expect("run2 resume");
    let run2_stdout = String::from_utf8_lossy(&run2.stdout);
    let run2_stderr = String::from_utf8_lossy(&run2.stderr);
    assert!(
        run2.status.success(),
        "run2 resume failed: stdout={run2_stdout}\nstderr={run2_stderr}"
    );
    assert_eq!(
        http_hits.load(Ordering::SeqCst),
        0,
        "resumed run inheriting exhausted persisted budget must send ZERO LLM HTTP requests"
    );
    let run2_summary: serde_json::Value =
        serde_json::from_str(run2_stdout.trim()).expect("parse run2 json summary");
    assert_eq!(
        run2_summary["stopped_by_budget"], true,
        "resumed run must report stopped_by_budget=true: {run2_summary}"
    );
    assert_eq!(run2_summary["spent_tokens"], 12000);

    // Run 2B: Separate run that stopped ONLY due to `--iterations 2` (NOT halted on budget),
    // then resumed with `--iterations 5 --max-total-tokens 10000` (< persisted 12,000 tokens).
    // HardStopState is NOT halted after extending iterations, so ONLY BudgetGuard::seed_spent
    // blocks LLM dispatch with ZERO HTTP calls!
    let state_dir_b = root.join("budget_state_b");
    http_hits.store(0, Ordering::SeqCst);
    let run_b1 = Command::new(evolve_bin)
        .env("BRACHIS_BENCH_LOCK_PATH", &lock_path)
        .current_dir(&proj_dir)
        .args([
            "run",
            "-c",
            "brachis.toml",
            "--state-dir",
            &state_dir_b.to_string_lossy(),
            "--api-base",
            &format!("http://127.0.0.1:{port}/v1"),
            "--iterations",
            "2",
            "--concurrency",
            "1",
        ])
        .env("GEMINI_API_KEY", "dummy-local-key")
        .output()
        .expect("run_b1");
    assert!(
        run_b1.status.success(),
        "run_b1 failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run_b1.stdout),
        String::from_utf8_lossy(&run_b1.stderr)
    );
    assert!(http_hits.load(Ordering::SeqCst) >= 1);

    http_hits.store(0, Ordering::SeqCst);
    let run_b2 = Command::new(evolve_bin)
        .env("BRACHIS_BENCH_LOCK_PATH", &lock_path)
        .current_dir(&proj_dir)
        .args([
            "run",
            "-c",
            "brachis.toml",
            "--resume",
            "--state-dir",
            &state_dir_b.to_string_lossy(),
            "--api-base",
            &format!("http://127.0.0.1:{port}/v1"),
            "--iterations",
            "5",
            "--concurrency",
            "1",
            "--max-total-tokens",
            "10000",
        ])
        .env("GEMINI_API_KEY", "dummy-local-key")
        .output()
        .expect("run_b2");
    stop_srv.store(true, Ordering::Relaxed);
    let _ = srv_handle.join();

    let run_b2_stdout = String::from_utf8_lossy(&run_b2.stdout);
    let run_b2_stderr = String::from_utf8_lossy(&run_b2.stderr);
    assert!(
        run_b2.status.success(),
        "run_b2 failed: stdout={run_b2_stdout}\nstderr={run_b2_stderr}"
    );
    assert_eq!(
        http_hits.load(Ordering::SeqCst),
        0,
        "resumed run whose persisted tokens (12000) exceed CLI --max-total-tokens (10000) must send ZERO HTTP calls"
    );
    let run_b2_summary: serde_json::Value =
        serde_json::from_str(run_b2_stdout.trim()).expect("parse run_b2 json summary");
    assert_eq!(run_b2_summary["stopped_by_budget"], true);
    assert!(run_b2_summary["spent_tokens"].as_u64().unwrap_or(0) >= 12000);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cli_six_domain_subcommands_accept_params_json_without_clap_panic() {
    let brachis_bin = env!("CARGO_BIN_EXE_brachis");
    let root = std::env::temp_dir().join(format!("brachis-cli-params-{}", Uuid::now_v7().simple()));
    let state_dir = root.join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let state_str = state_dir.to_string_lossy().into_owned();

    let cases: &[(&str, Vec<&str>)] = &[
        (
            "workspace (explicit --params '{}')",
            vec![
                "workspace",
                "--state-dir",
                &state_str,
                "--action",
                "list-runs",
                "--params",
                "{}",
                "--dry-run",
                "--json",
            ],
        ),
        (
            "workspace (default --params omitted)",
            vec![
                "workspace",
                "--state-dir",
                &state_str,
                "--action",
                "list-runs",
                "--dry-run",
                "--json",
            ],
        ),
        (
            "evolve",
            vec![
                "evolve",
                "--state-dir",
                &state_str,
                "--action",
                "handoff-brief",
                "--run-id",
                "demo-run",
                "--params",
                "{}",
                "--dry-run",
                "--json",
            ],
        ),
        (
            "evaluate",
            vec![
                "evaluate",
                "--state-dir",
                &state_str,
                "--action",
                "precheck",
                "--run-id",
                "demo-run",
                "--params",
                r#"{"candidate_paths":["solution.py"]}"#,
                "--dry-run",
                "--json",
            ],
        ),
        (
            "synthesize",
            vec![
                "synthesize",
                "--state-dir",
                &state_str,
                "--action",
                "extract-primitives",
                "--run-id",
                "demo-run",
                "--params",
                "{}",
                "--dry-run",
                "--json",
            ],
        ),
        (
            "diagnose",
            vec![
                "diagnose",
                "--state-dir",
                &state_str,
                "--action",
                "replay",
                "--run-id",
                "demo-run",
                "--params",
                "{}",
                "--dry-run",
                "--json",
            ],
        ),
        (
            "exec (explicit --vars '{}')",
            vec![
                "exec",
                "--state-dir",
                &state_str,
                "--language",
                "rhai",
                "--script",
                r#"log("ok"); 42"#,
                "--vars",
                "{}",
                "--dry-run",
                "--json",
            ],
        ),
    ];

    for (label, args) in cases {
        let out = Command::new(brachis_bin)
            .args(args)
            .output()
            .unwrap_or_else(|e| panic!("failed spawning brachis for {label}: {e}"));
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "CLI domain subcommand {label} failed (exit={:?}): stdout={stdout}\nstderr={stderr}",
            out.status.code()
        );
        let parsed: serde_json::Value = serde_json::from_str(stdout.trim())
            .unwrap_or_else(|e| panic!("{label} emitted non-JSON stdout ({e}): {stdout}"));
        assert!(
            parsed.is_object(),
            "{label} expected JSON object output, got: {parsed}"
        );
    }

    let _ = fs::remove_dir_all(&root);
}
