//! Transport security (Streamable HTTP Origin/Host validation, stdio zero-pollution),
//! cross-client skill installer, and `brachis_record_insight` / `brachis_probe` integration tests.

mod common;

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use brachis_api::{EngineBackend, ServiceBackend};
use brachis_mcp::server::{HttpConfig, router};
use brachis_mcp::skills_install::{
    ALL_SKILL_NAMES, SkillScope, SkillTarget, install_skills, resolve_skills_dir,
};
use brachis_mcp::tasks::EvalTaskCoordinator;
use common::{invoke, temp_dir};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

async fn raw_http_post(
    addr: std::net::SocketAddr,
    host: &str,
    origin: Option<&str>,
    body: &str,
) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let origin_line = origin
        .map(|o| format!("Origin: {o}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "POST /mcp HTTP/1.1\r\n\
         Host: {host}\r\n\
         {origin_line}\
         Content-Type: application/json\r\n\
         Accept: application/json, text/event-stream\r\n\
         Connection: close\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    String::from_utf8_lossy(&buf).into_owned()
}

#[tokio::test]
async fn streamable_http_validates_origin_and_host_headers() {
    let backend: Arc<dyn ServiceBackend> = Arc::new(EngineBackend::in_memory());

    for legacy_session_mode in [true, false] {
        let cfg = HttpConfig {
            legacy_session_mode,
            json_response: true,
            ..HttpConfig::default()
        };
        let app = router(brachis_api::BrachisService::new(Arc::clone(&backend)), cfg);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let init_body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "test", "version": "0.1" }
            }
        })
        .to_string();

        // Cross-site Origin rejected (403)
        let evil = raw_http_post(
            addr,
            &addr.to_string(),
            Some("https://evil.example"),
            &init_body,
        )
        .await;
        assert!(
            evil.starts_with("HTTP/1.1 403"),
            "expected 403 for evil Origin, got: {evil}"
        );

        // Null Origin rejected (403)
        let null_org = raw_http_post(addr, &addr.to_string(), Some("null"), &init_body).await;
        assert!(
            null_org.starts_with("HTTP/1.1 403"),
            "expected 403 for null Origin, got: {null_org}"
        );

        // DNS-rebinding Host rejected (403)
        let rebind = raw_http_post(addr, "attacker.example:8787", None, &init_body).await;
        assert!(
            rebind.starts_with("HTTP/1.1 403"),
            "expected 403 for bad Host, got: {rebind}"
        );

        // Allowed loopback Origin + Host succeeds (200)
        let ok = raw_http_post(
            addr,
            &format!("127.0.0.1:{}", addr.port()),
            Some(&format!("http://127.0.0.1:{}", addr.port())),
            &init_body,
        )
        .await;
        assert!(
            ok.starts_with("HTTP/1.1 200"),
            "expected 200 for localhost Origin, got: {ok}"
        );
        assert!(
            ok.contains("brachis-mcp"),
            "initialize response should identify brachis-mcp: {ok}"
        );

        srv.abort();
    }
}

#[test]
fn stdio_transport_emits_zero_non_jsonrpc_bytes_to_stdout() {
    let cur = std::env::current_exe().unwrap();
    let example_exe = cur
        .ancestors()
        .skip(1)
        .take(6)
        .map(|anc| anc.join("examples").join("stdio_server"))
        .find(|cand| cand.is_file())
        .unwrap_or_else(|| {
            cur.parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("examples")
                .join("stdio_server")
        });
    assert!(
        example_exe.is_file(),
        "expected compiled example binary at {} (cargo test compiles examples)",
        example_exe.display()
    );

    let mut child = Command::new(&example_exe)
        .env("BRACHIS_LOG", "debug")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stdio_server example");

    {
        use std::io::Write;
        let stdin = child.stdin.as_mut().unwrap();
        let frames = [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": { "name": "stdio-probe", "version": "0.1" }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "brachis_workspace", "arguments": { "action": "list_runs" } }
            }),
        ];
        for frame in frames {
            writeln!(stdin, "{frame}").unwrap();
        }
        stdin.flush().unwrap();
    }
    // Wait briefly for responses before closing stdin so EOF shuts down cleanly.
    std::thread::sleep(Duration::from_millis(150));
    drop(child.stdin.take());

    let output = child.wait_with_output().expect("wait stdio_server");
    assert!(
        output.status.success(),
        "stdio_server exited {:?}; stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout_text = String::from_utf8(output.stdout).expect("stdout must be UTF-8");
    let stderr_text = String::from_utf8_lossy(&output.stderr);
    let lines: Vec<&str> = stdout_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert!(
        lines.len() >= 3,
        "expected >=3 JSON-RPC responses on stdout, got {} (stdout={stdout_text:?}, stderr={stderr_text:?})",
        lines.len()
    );
    let mut saw_list_tools = false;
    let mut saw_call_tool = false;
    for line in &lines {
        let parsed: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("non-JSON-RPC garbage on stdout line {line:?}: {e}"));
        assert_eq!(
            parsed.get("jsonrpc").and_then(Value::as_str),
            Some("2.0"),
            "stdout line missing jsonrpc 2.0: {line}"
        );
        if parsed.get("id") == Some(&json!(2)) {
            let tools_arr = parsed["result"]["tools"].as_array().unwrap();
            assert_eq!(tools_arr.len(), 6);
            saw_list_tools = true;
        }
        if parsed.get("id") == Some(&json!(3)) {
            assert_eq!(parsed["result"]["isError"], false);
            saw_call_tool = true;
        }
    }
    assert!(saw_list_tools, "missing tools/list response");
    assert!(saw_call_tool, "missing tools/call response");
    // Ensure debug tracing actually fired on stderr (proving logs went to stderr, NOT stdout!).
    assert!(
        !stderr_text.is_empty(),
        "expected tracing output on stderr when BRACHIS_LOG=debug"
    );
}

#[test]
fn init_skills_maps_exact_client_paths_in_isolated_temp_home() {
    let home = temp_dir("skills-home");
    let proj = temp_dir("skills-proj");

    // Verify exact global mapping rules explicitly
    assert_eq!(
        resolve_skills_dir(SkillTarget::Antigravity, SkillScope::Global, &home, &proj),
        home.join(".gemini/config/skills")
    );
    assert_ne!(
        resolve_skills_dir(SkillTarget::Antigravity, SkillScope::Global, &home, &proj),
        home.join(".agents/skills"),
        "Antigravity global MUST NEVER map to ~/.agents/skills"
    );
    assert_eq!(
        resolve_skills_dir(SkillTarget::Claude, SkillScope::Global, &home, &proj),
        home.join(".claude/skills")
    );
    assert_eq!(
        resolve_skills_dir(SkillTarget::Codex, SkillScope::Global, &home, &proj),
        home.join(".agents/skills")
    );
    assert_eq!(
        resolve_skills_dir(SkillTarget::Cursor, SkillScope::Global, &home, &proj),
        home.join(".agents/skills")
    );

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let skills_root = repo_root.join("skills");
    let mut bundled_skills: Vec<String> = fs::read_dir(&skills_root)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().is_dir())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| !n.starts_with('.'))
                .collect()
        })
        .unwrap_or_default();
    bundled_skills.sort();

    // Always verify exact client destination mapping via a self-contained temp fixture
    // (works identically with the 1 bundled skill `brachis-mcp` or 0 skills in empty fixtures).
    let fixture_skills = temp_dir("skills-fixture");
    let fix_skill = fixture_skills.join("demo-skill");
    fs::create_dir_all(fix_skill.join("agents")).unwrap();
    fs::write(fix_skill.join("SKILL.md"), "---\nname: demo-skill\n---\n").unwrap();
    fs::write(fix_skill.join("agents/openai.yaml"), "display_name: Demo\n").unwrap();
    let fix_home = temp_dir("skills-fix-home");
    let fix_proj = temp_dir("skills-fix-proj");
    let fix_g = install_skills(
        &fix_home,
        &fix_proj,
        SkillTarget::All,
        SkillScope::Global,
        Some(&fixture_skills),
    )
    .unwrap();
    assert_eq!(
        fix_g.targets.len(),
        3,
        "codex+cursor share ~/.agents/skills"
    );
    assert_eq!(fix_g.snippets.len(), 4);
    for dir in [
        fix_home.join(".gemini/config/skills"),
        fix_home.join(".claude/skills"),
        fix_home.join(".agents/skills"),
    ] {
        assert!(
            dir.join("demo-skill/SKILL.md").is_file(),
            "missing in {}",
            dir.display()
        );
        assert!(dir.join("demo-skill/agents/openai.yaml").is_file());
    }
    let fix_p = install_skills(
        &fix_home,
        &fix_proj,
        SkillTarget::All,
        SkillScope::Project,
        Some(&fixture_skills),
    )
    .unwrap();
    assert_eq!(
        fix_p.targets.len(),
        2,
        "antigravity+codex+cursor share .agents/skills"
    );
    for dir in [
        fix_proj.join(".agents/skills"),
        fix_proj.join(".claude/skills"),
    ] {
        assert!(
            dir.join("demo-skill/SKILL.md").is_file(),
            "missing in {}",
            dir.display()
        );
    }
    let _ = fs::remove_dir_all(&fixture_skills);
    let _ = fs::remove_dir_all(&fix_home);
    let _ = fs::remove_dir_all(&fix_proj);

    // Install bundled skills globally & per-project matching actual visible count (1 bundled `brachis-mcp` skill, or 0 in empty fixtures).
    let g_report =
        install_skills(&home, &proj, SkillTarget::All, SkillScope::Global, None).unwrap();
    assert_eq!(
        g_report.targets.len(),
        3,
        "codex+cursor share ~/.agents/skills"
    );
    assert_eq!(g_report.snippets.len(), 4);
    for t in &g_report.targets {
        assert_eq!(t.skills_installed, bundled_skills.len());
    }
    if !bundled_skills.is_empty() {
        assert_eq!(bundled_skills.len(), ALL_SKILL_NAMES.len());
    }
    for dir in [
        home.join(".gemini/config/skills"),
        home.join(".claude/skills"),
        home.join(".agents/skills"),
    ] {
        for skill in &bundled_skills {
            let skill_md = dir.join(skill).join("SKILL.md");
            let openai_yaml = dir.join(skill).join("agents/openai.yaml");
            assert!(skill_md.is_file(), "missing {}", skill_md.display());
            assert!(openai_yaml.is_file(), "missing {}", openai_yaml.display());
            let body = fs::read_to_string(&skill_md).unwrap();
            assert!(
                body.starts_with("---\nname: "),
                "bad frontmatter in {skill}"
            );
        }
    }

    let p_report =
        install_skills(&home, &proj, SkillTarget::All, SkillScope::Project, None).unwrap();
    assert_eq!(
        p_report.targets.len(),
        2,
        "antigravity+codex+cursor share .agents/skills"
    );
    for t in &p_report.targets {
        assert_eq!(t.skills_installed, bundled_skills.len());
    }
    for dir in [proj.join(".agents/skills"), proj.join(".claude/skills")] {
        for skill in &bundled_skills {
            assert!(dir.join(skill).join("SKILL.md").is_file());
        }
    }

    // Verify plugin manifests exist & parse as valid JSON
    for rel in [
        ".claude-plugin/marketplace.json",
        ".claude-plugin/plugin.json",
        ".mcp.json",
        ".codex-plugin/plugin.json",
        ".agents/plugins/marketplace.json",
    ] {
        let content = fs::read_to_string(repo_root.join(rel)).unwrap();
        let _: Value =
            serde_json::from_str(&content).unwrap_or_else(|e| panic!("invalid JSON in {rel}: {e}"));
    }

    // Ablation Condition C: empty skills/ dir containing only .gitkeep succeeds cleanly with snippets.
    let empty_skills = temp_dir("skills-empty");
    fs::write(empty_skills.join(".gitkeep"), "").unwrap();
    let abl_home = temp_dir("skills-abl-home");
    let abl_proj = temp_dir("skills-abl-proj");
    let abl_report = install_skills(
        &abl_home,
        &abl_proj,
        SkillTarget::All,
        SkillScope::Global,
        Some(&empty_skills),
    )
    .unwrap();
    assert_eq!(abl_report.snippets.len(), 4);
    for t in &abl_report.targets {
        assert_eq!(t.files_written, 0);
        assert_eq!(t.skills_installed, 0);
        assert!(!t.destination.join(".gitkeep").exists());
    }

    let _ = fs::remove_dir_all(&empty_skills);
    let _ = fs::remove_dir_all(&abl_home);
    let _ = fs::remove_dir_all(&abl_proj);
    let _ = fs::remove_dir_all(&home);
    let _ = fs::remove_dir_all(&proj);
}

#[tokio::test]
async fn record_insight_probe_modes_and_handoff_dead_ends() {
    let ws = temp_dir("probe-ws");
    let state = temp_dir("probe-state");
    fs::write(
        ws.join("seed.py"),
        "import math\nprint(sum(math.sqrt(i) for i in range(1000)))\n",
    )
    .unwrap();
    fs::write(ws.join("fast.py"), "print(sum(range(5000)))\n").unwrap();
    fs::write(
        ws.join("slow.py"),
        "import math\nprint(sum(math.sqrt(i * 1.1) for i in range(400000)))\n",
    )
    .unwrap();

    let backend: Arc<dyn ServiceBackend> = Arc::new(EngineBackend::new(&state));
    let tasks = EvalTaskCoordinator::new();

    let (init_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_run_init",
        json!({
            "workspace_dir": ws.display().to_string(),
            "run_name": "probe-run",
            "initial_program_path": "seed.py",
            "sandbox_mode": "trusted_host",
            "python_bin": "python3"
        }),
        false,
    )
    .await;
    assert!(!is_err, "init failed: {init_val}");

    // Zero-secret guard on both new write tools.
    let (_, _, ins_sec) = invoke(
        &backend,
        &tasks,
        "brachis_record_insight",
        json!({ "run_id": "probe-run", "summary": "bad", "api_key": "sk-no" }),
        false,
    )
    .await;
    assert!(ins_sec);
    let (_, _, probe_sec) = invoke(
        &backend,
        &tasks,
        "brachis_probe",
        json!({ "run_id": "probe-run", "mode": "record_only", "paradigm": "x", "password": "pw" }),
        false,
    )
    .await;
    assert!(probe_sec);

    // 1. brachis_record_insight records insight + refuted paradigm.
    let (ins_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_record_insight",
        json!({
            "run_id": "probe-run",
            "summary": "Keep inner loop allocation-free",
            "avoid_patterns": ["per-row regex compile"],
            "promising_patterns": ["precomputed lookup table"],
            "short_term_notes": ["test table packing"],
            "long_term_notes": ["compile tax dominates small inputs"],
            "paradigm": "ctypes_codegen",
            "search_mode": "architectural_pivot",
            "status": "refuted",
            "hypothesis": "Emit C code via ctypes at runtime",
            "failure_reason": "gcc startup cost blew latency budget"
        }),
        false,
    )
    .await;
    assert!(!is_err, "record_insight failed: {ins_val}");
    assert_eq!(ins_val["insight_recorded"], true);
    assert_eq!(ins_val["paradigm_status"], "refuted");
    assert_eq!(ins_val["dead_end_count"], 1);
    assert!(ins_val["paradigm_attempt_id"].is_string());

    // 2. brachis_probe(mode="record_only") persists directly into paradigm_ledger.
    let (rec_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_probe",
        json!({
            "run_id": "probe-run",
            "mode": "record_only",
            "paradigm": "cython_bridge",
            "status": "abandoned",
            "hypothesis": "Compile hot path via Cython",
            "evidence_summary": "build took 4.2s",
            "failure_reason": "too slow to compile",
            "baseline_score": 1.0,
            "achieved_score": 0.8
        }),
        false,
    )
    .await;
    assert!(!is_err, "record_only failed: {rec_val}");
    assert_eq!(rec_val["archive_modified"], false);
    assert!(rec_val["paradigm_attempt_id"].is_string());

    // 3. brachis_probe(mode="decompose", persist_breakdown=true)
    let (dec_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_probe",
        json!({
            "run_id": "probe-run",
            "mode": "decompose",
            "target_path": "slow.py",
            "repeats": 2,
            "persist_breakdown": true
        }),
        false,
    )
    .await;
    assert!(!is_err, "decompose failed: {dec_val}");
    assert_eq!(dec_val["archive_modified"], false);
    assert_eq!(dec_val["breakdown_persisted"], true);
    assert!(dec_val["decompose"]["full_solve_ms"].as_f64().unwrap() >= 0.0);

    // 4. brachis_probe(mode="ab_bench")
    let (ab_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_probe",
        json!({
            "run_id": "probe-run",
            "mode": "ab_bench",
            "target_path": "fast.py",
            "compare_path": "slow.py",
            "warmup": 1,
            "repeats": 4,
            "null_repeats": 2
        }),
        false,
    )
    .await;
    assert!(!is_err, "ab_bench failed: {ab_val}");
    assert_eq!(ab_val["archive_modified"], false);
    assert_eq!(ab_val["ab_bench"]["repeats"], 4);
    assert_eq!(
        ab_val["ab_bench"]["target_samples_ms"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    assert!(
        ab_val["ab_bench"]["speedup"].as_f64().unwrap() > 1.0,
        "ab_val={ab_val}"
    );

    // Confirm archive stayed at 1 program (seed only — zero pollution).
    let (st_val, _, _) = invoke(
        &backend,
        &tasks,
        "brachis_status",
        json!({ "run_id": "probe-run" }),
        false,
    )
    .await;
    assert_eq!(st_val["num_programs"], 1);

    // Dead-ends + bottleneck_attribution surfaced in brachis_next_task & brachis_handoff_brief.
    let (task_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_next_task",
        json!({ "run_id": "probe-run" }),
        false,
    )
    .await;
    assert!(!is_err, "next_task failed: {task_val}");
    assert!(task_val["dead_ends"].as_array().unwrap().len() >= 2);
    assert!(
        !task_val["bottleneck_attribution"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert!(
        task_val["insight_excerpt"]
            .as_str()
            .unwrap()
            .contains("allocation-free")
    );

    let (brief_val, _, is_err) = invoke(
        &backend,
        &tasks,
        "brachis_handoff_brief",
        json!({ "run_id": "probe-run" }),
        false,
    )
    .await;
    assert!(!is_err);
    let brief = brief_val["brief"].as_str().unwrap();
    assert!(
        brief.contains("ctypes_codegen"),
        "brief missing dead-end: {brief}"
    );
    assert!(
        brief.contains("Amdahl Bottlenecks"),
        "brief missing bottlenecks: {brief}"
    );

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state);
}
