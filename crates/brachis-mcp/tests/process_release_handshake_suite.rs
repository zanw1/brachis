//! `Plan 03 Section 5.1` P-Level Real Process Integration Suite (`stdio` & Streamable `HTTP /mcp`).
//!
//! Exercises the compiled `evolve` binary out-of-process:
//! - `P01`: Legacy `0.1.0` (24-tool) process vs new `0.1.0` (37-tool) release process on the same
//!   isolated localhost TCP port, proving version-blind checks fail while `brachis_capabilities`
//!   verifies build ID, executable SHA-256, `gp-ego`, and `external_evidence_v1`.
//! - `P02`: Real `stdio` child-process full `external_evidence_v1` round-trip + post-warmup
//!   `gp-ego` (`model_guided`) tuning + zero stdout non-JSON-RPC pollution.
//! - `P03`: Real Streamable `HTTP /mcp` child-process `SIGKILL` kill & restart on the same SQLite
//!   state directory, proving OS `process_pid` and `process_instance_id` change while preserving
//!   receipt recovery and strictly single measurement/settlement counts.

mod common;

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use brachis_core::eval::manifest::sha256_hex;
use common::{inspect_real_db_counts, temp_dir};
use serde_json::{Value, json};

struct ChildProcessGuard(Option<Child>);

impl ChildProcessGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn pid(&self) -> u32 {
        self.0.as_ref().expect("active child").id()
    }

    fn kill_and_wait(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for ChildProcessGuard {
    fn drop(&mut self) {
        self.kill_and_wait();
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn locate_evolve_binary() -> (PathBuf, bool) {
    if let Some(explicit) = std::env::var_os("BRACHIS_RELEASE_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return (p, true);
        }
    }
    let root = workspace_root();
    let release_bin = root.join("target").join("release").join("brachis");
    let debug_bin = root.join("target").join("debug").join("brachis");
    match (release_bin.is_file(), debug_bin.is_file()) {
        (true, true) => {
            let rel_m = fs::metadata(&release_bin).and_then(|m| m.modified()).ok();
            let dbg_m = fs::metadata(&debug_bin).and_then(|m| m.modified()).ok();
            if dbg_m > rel_m {
                (debug_bin, false)
            } else {
                (release_bin, true)
            }
        }
        (true, false) => (release_bin, true),
        (false, true) => (debug_bin, false),
        (false, false) => panic!(
            "no compiled `evolve` binary found at {} or {}; build `cargo build --release --bin brachis` first",
            release_bin.display(),
            debug_bin.display()
        ),
    }
}

fn locate_legacy_backup_binary() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("BRACHIS_LEGACY_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn allocate_ephemeral_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().unwrap().port()
}

async fn wait_for_http_mcp_ready(port: u16, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    let addr = format!("127.0.0.1:{port}");
    while Instant::now() < deadline {
        if tokio::net::TcpStream::connect(&addr).await.is_ok() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    panic!("MCP HTTP process did not start listening on {addr} within {timeout:?}");
}

/// Minimal external HTTP `/mcp` JSON-RPC client supporting both plain JSON and SSE `data:` responses,
/// recording an out-of-process transcript of requests and responses (`Plan 03 Section 5.1`).
struct ExternalHttpMcpClient {
    http: reqwest::Client,
    endpoint: String,
    host_header: String,
    origin_header: String,
    session_id: Option<String>,
    next_id: u64,
    pub transcript: Vec<Value>,
}

impl ExternalHttpMcpClient {
    fn new(port: u16) -> Self {
        Self {
            http: reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(15))
                .build()
                .expect("reqwest client"),
            endpoint: format!("http://127.0.0.1:{port}/mcp"),
            host_header: format!("127.0.0.1:{port}"),
            origin_header: format!("http://127.0.0.1:{port}"),
            session_id: None,
            next_id: 1,
            transcript: Vec::new(),
        }
    }

    async fn send_rpc(
        &mut self,
        method: &str,
        params: Option<Value>,
        is_notification: bool,
    ) -> Value {
        let req_id = if is_notification {
            None
        } else {
            let id = self.next_id;
            self.next_id += 1;
            Some(id)
        };
        let mut body = json!({
            "jsonrpc": "2.0",
            "method": method,
        });
        if let Some(id) = req_id {
            body["id"] = json!(id);
        }
        if let Some(p) = params {
            body["params"] = p;
        }

        let mut req = self
            .http
            .post(&self.endpoint)
            .header("Host", &self.host_header)
            .header("Origin", &self.origin_header)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .body(body.to_string());
        if let Some(ref sid) = self.session_id {
            req = req.header("Mcp-Session-Id", sid);
        }

        let resp = req.send().await.expect("HTTP POST /mcp");
        let status = resp.status().as_u16();
        if let Some(sid_hdr) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|h| h.to_str().ok())
        {
            self.session_id = Some(sid_hdr.to_owned());
        }
        let raw_text = resp.text().await.expect("read HTTP body");
        let parsed = parse_jsonrpc_from_http_or_sse(&raw_text);
        self.transcript.push(json!({
            "transport": "http",
            "endpoint": self.endpoint,
            "http_status": status,
            "request": body,
            "response": parsed,
        }));
        assert!(
            (200..300).contains(&status),
            "unexpected HTTP status {status} on {method}: {raw_text}"
        );
        parsed
    }

    async fn initialize(&mut self) -> Value {
        let init = self
            .send_rpc(
                "initialize",
                Some(json!({
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": { "name": "plan03-http-verifier", "version": "1.0.0" }
                })),
                false,
            )
            .await;
        let _ = self.send_rpc("notifications/initialized", None, true).await;
        init
    }

    async fn list_tools(&mut self) -> Vec<Value> {
        let res = self.send_rpc("tools/list", Some(json!({})), false).await;
        res["result"]["tools"]
            .as_array()
            .cloned()
            .unwrap_or_default()
    }

    async fn call_tool(&mut self, name: &str, arguments: Value) -> (Value, bool) {
        let res = self
            .send_rpc(
                "tools/call",
                Some(json!({
                    "name": name,
                    "arguments": arguments,
                })),
                false,
            )
            .await;
        if res.get("error").is_some() {
            return (res["error"].clone(), true);
        }
        let is_err = res["result"]["isError"].as_bool().unwrap_or(false);
        let structured = res["result"]
            .get("structuredContent")
            .cloned()
            .or_else(|| {
                res["result"]["content"]
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(|b| b["text"].as_str())
                    .and_then(|t| serde_json::from_str::<Value>(t).ok())
            })
            .unwrap_or(Value::Null);
        (structured, is_err)
    }
}

fn parse_jsonrpc_from_http_or_sse(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Value::Null;
    }
    if let Ok(direct) = serde_json::from_str::<Value>(trimmed) {
        return direct;
    }
    let mut last_json = Value::Null;
    for line in trimmed.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("data:") {
            let payload = rest.trim();
            if !payload.is_empty()
                && let Ok(val) = serde_json::from_str::<Value>(payload)
            {
                last_json = val;
            }
        }
    }
    last_json
}

fn write_process_forensic_artifact(case_id: &str, payload: &Value) {
    let out_dir = std::env::var_os("EVOLVE_FORENSIC_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root().join("target").join("plan03-forensic"));
    if fs::create_dir_all(&out_dir).is_ok()
        && let Ok(bytes) = serde_json::to_vec_pretty(payload)
    {
        let _ = fs::write(out_dir.join(format!("{case_id}.json")), bytes);
    }
}

fn ops_manifest_json(rel: &str, content: &str) -> Value {
    json!({
        "path": rel,
        "type": "file",
        "exec": 0,
        "bytes": content.len(),
        "sha256": sha256_hex(content.as_bytes()),
    })
}

fn paired_rounds_json(
    cand_id: &str,
    base_id: &str,
    c_vals: [f64; 6],
    b_vals: [f64; 6],
) -> Vec<Value> {
    c_vals
        .into_iter()
        .zip(b_vals)
        .enumerate()
        .map(|(i, (c, b))| {
            json!({
                "round_index": i,
                "candidate_id": cand_id,
                "baseline_id": base_id,
                "candidate_value": c,
                "baseline_value": b,
                "null_value": 0.01,
                "invocation_id": format!("proc_inv_{cand_id}_{i}"),
                "warmup": false,
            })
        })
        .collect()
}

#[tokio::test]
async fn p01_dual_010_legacy_process_vs_new_release_process_port_cutover_handshake() {
    let (new_bin, is_release) = locate_evolve_binary();
    let new_bin_sha = sha256_hex(&fs::read(&new_bin).expect("read new evolve binary"));
    let port = allocate_ephemeral_port();

    let mut legacy_summary = Value::Null;
    if let Some(legacy_bin) = locate_legacy_backup_binary() {
        let legacy_sha = sha256_hex(&fs::read(&legacy_bin).expect("read legacy backup binary"));
        assert_ne!(
            legacy_sha, new_bin_sha,
            "legacy backup binary and new evolve binary must have distinct SHA-256 digests"
        );
        let legacy_st = temp_dir("p01-legacy-st");
        let child = Command::new(&legacy_bin)
            .args([
                "mcp",
                "--transport",
                "http",
                "--bind",
                &format!("127.0.0.1:{port}"),
                "--state-dir",
                &legacy_st.to_string_lossy(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn legacy 0.1.0 binary on test port");
        let mut legacy_guard = ChildProcessGuard::new(child);
        let legacy_pid = legacy_guard.pid();
        wait_for_http_mcp_ready(port, Duration::from_secs(10)).await;

        let mut client = ExternalHttpMcpClient::new(port);
        let init_res = client.initialize().await;
        let legacy_ver = init_res["result"]["serverInfo"]["version"]
            .as_str()
            .unwrap_or("")
            .to_owned();
        assert_eq!(
            legacy_ver, "0.1.0",
            "legacy binary also reports package version 0.1.0"
        );
        let legacy_tools = client.list_tools().await;
        assert_eq!(
            legacy_tools.len(),
            24,
            "legacy Dec 29 release binary exposes 24 tools"
        );
        let (_cap_err_payload, cap_failed) = client
            .call_tool(
                "brachis_capabilities",
                json!({
                    "min_contract_version": 1,
                    "required_capabilities": ["external_evidence_v1"],
                    "fail_on_incompatible": true
                }),
            )
            .await;
        assert!(
            cap_failed,
            "legacy 0.1.0 process MUST fail brachis_capabilities handshake so Ops refuses new tasks"
        );
        legacy_summary = json!({
            "binary_path": legacy_bin.display().to_string(),
            "binary_sha256": legacy_sha,
            "pid": legacy_pid,
            "reported_version": legacy_ver,
            "tool_count": legacy_tools.len(),
            "capabilities_handshake_rejected": cap_failed,
        });
        legacy_guard.kill_and_wait();
        tokio::time::sleep(Duration::from_millis(120)).await;
    }

    // Now start the NEW compiled `evolve` binary on the EXACT SAME port with an isolated fresh state_dir!
    let new_st = temp_dir("p01-new-st");
    let child = Command::new(&new_bin)
        .args([
            "mcp",
            "--transport",
            "http",
            "--bind",
            &format!("127.0.0.1:{port}"),
            "--state-dir",
            &new_st.to_string_lossy(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn new evolve binary on test port");
    let mut new_guard = ChildProcessGuard::new(child);
    let expected_pid = new_guard.pid();
    wait_for_http_mcp_ready(port, Duration::from_secs(10)).await;

    let mut client = ExternalHttpMcpClient::new(port);
    let init_res = client.initialize().await;
    assert_eq!(init_res["result"]["serverInfo"]["version"], "0.1.0");
    let new_tools = client.list_tools().await;
    assert_eq!(
        new_tools.len(),
        6,
        "new brachis binary must expose all 6 domain tools"
    );

    let (caps, is_err) = client
        .call_tool(
            "brachis_workspace",
            json!({
                "action": "capabilities",
                "min_contract_version": 1,
                "required_capabilities": [
                    "external_evidence_v1",
                    "brachis_workspace",
                    "brachis_evolve",
                    "brachis_evaluate",
                    "brachis_diagnose"
                ],
                "required_optimizers": ["sobol", "multivariate_tpe", "gp_ego"],
                "fail_on_incompatible": true
            }),
        )
        .await;
    assert!(
        !is_err,
        "new evolve binary capabilities handshake failed: {caps}"
    );
    assert_eq!(caps["compatible"], true);
    assert_eq!(caps["tool_count"], 6);
    assert_eq!(caps["process_pid"], expected_pid);
    assert_eq!(caps["executable_sha256"], new_bin_sha);
    if is_release {
        assert_eq!(caps["build_profile"], "release");
    }
    assert!(
        caps["compiled_features"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "gp-ego"),
        "compiled evolve binary must include gp-ego feature: {caps}"
    );

    write_process_forensic_artifact(
        "P01_dual_010_port_cutover",
        &json!({
            "case_id": "P01",
            "tier": "P",
            "port": port,
            "legacy_process": legacy_summary,
            "new_process": {
                "binary_path": new_bin.display().to_string(),
                "binary_sha256": new_bin_sha,
                "is_release_binary": is_release,
                "capabilities": caps,
            },
            "transcript_entries": client.transcript.len(),
            "verdict": "PASS",
        }),
    );
    new_guard.kill_and_wait();
}

#[test]
fn p02_stdio_process_zero_stdout_pollution_external_roundtrip_and_gp_ego_model_guided() {
    let (bin, _is_release) = locate_evolve_binary();
    let ws = temp_dir("p02-stdio-ws");
    let st = temp_dir("p02-stdio-st");

    let mut child = Command::new(&bin)
        .env("BRACHIS_LOG", "debug")
        .args([
            "mcp",
            "--transport",
            "stdio",
            "--state-dir",
            &st.to_string_lossy(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn brachis mcp --transport stdio");
    let child_pid = child.id();

    let mut stdin = child.stdin.take().expect("child stdin");
    let stdout = child.stdout.take().expect("child stdout");
    let mut reader = BufReader::new(stdout);
    let mut next_id = 1u64;
    let mut transcript = Vec::new();

    let mut rpc = |method: &str, params: Option<Value>, notify: bool| -> Value {
        let mut msg = json!({
            "jsonrpc": "2.0",
            "method": method,
        });
        if !notify {
            msg["id"] = json!(next_id);
            next_id += 1;
        }
        if let Some(p) = params {
            msg["params"] = p;
        }
        writeln!(stdin, "{msg}").expect("write jsonrpc line");
        stdin.flush().expect("flush stdin");
        if notify {
            return Value::Null;
        }
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .expect("read jsonrpc stdout line");
        assert!(n > 0, "unexpected EOF from evolve stdio server on {method}");
        let parsed: Value = serde_json::from_str(line.trim()).unwrap_or_else(|e| {
            panic!("stdout frame polluted with non-JSON-RPC text on {method}: {e}: {line:?}")
        });
        transcript.push(json!({ "request": msg, "response": parsed }));
        parsed
    };

    let init_resp = rpc(
        "initialize",
        Some(json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "plan03-stdio-verifier", "version": "1.0.0" }
        })),
        false,
    );
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "brachis-mcp");
    let _ = rpc("notifications/initialized", None, true);

    let tools_resp = rpc("tools/list", Some(json!({})), false);
    assert_eq!(tools_resp["result"]["tools"].as_array().unwrap().len(), 6);

    let mut call_tool = |name: &str, args: Value| -> Value {
        let resp = rpc(
            "tools/call",
            Some(json!({ "name": name, "arguments": args })),
            false,
        );
        assert_ne!(
            resp["result"]["isError"],
            json!(true),
            "stdio tool {name} returned error: {resp}"
        );
        resp["result"]["structuredContent"].clone()
    };

    let caps = call_tool(
        "brachis_workspace",
        json!({
            "action": "capabilities",
            "min_contract_version": 1,
            "required_capabilities": ["external_evidence_v1"],
            "required_optimizers": ["gp_ego"],
            "fail_on_incompatible": true
        }),
    );
    assert_eq!(caps["process_pid"], child_pid);
    assert_eq!(caps["compatible"], true);

    let proto_spec = json!({
        "contract_version": 1,
        "dataset_splits": { "dev": format!("sha256:{}", "d".repeat(64)) },
        "environment_id": "kvm-x86_64-gvisor-stdio",
        "timing_config": { "warmup": 1, "rounds": 6 },
        "primary_metric": "combined_score",
        "maximize": true,
        "metric_unit": "score",
        "required_metrics": ["combined_score"],
        "statistical_method": "paired_t_and_wilcoxon",
        "require_verified_manifest": true,
        "require_null_ablation": false
    });
    let run_init = call_tool(
        "brachis_workspace",
        json!({
            "action": "init",
            "workspace_dir": ws.to_string_lossy(),
            "run_name": "p02-stdio-gp-ego",
            "execution_mode": "external",
            "external_run_id": "ops-p02-stdio",
            "competition_id": "sudoku-stdio",
            "protocol_spec": proto_spec,
            "paired_interleaved_eval": true,
            "paired_abba_repeats": 3,
            "disable_novelty_gate": true
        }),
    );
    let run_id = run_init["run_id"].as_str().unwrap().to_owned();
    let proto_hash = run_init["protocol_hash"].as_str().unwrap().to_owned();

    let lease = call_tool(
        "brachis_evaluate",
        json!({
            "action": "review_measurement",
            "run_id": run_id,
            "operation": "claim_lease",
            "client_id": "stdio-ops",
            "ttl_secs": 300
        }),
    );
    let epoch = lease["lease_epoch"].as_u64().unwrap();

    let render = |bw: i64, dc: i64| -> String {
        format!(
            "# EVOLVE-PARAM(name=\"beam_w\", type=int, low=10, high=30)\nBEAM_W = {bw}\n# EVOLVE-PARAM(name=\"depth_cap\", type=int, low=6, high=18)\nDEPTH_CAP = {dc}\ndef solve(x):\n    return x + BEAM_W + DEPTH_CAP\n"
        )
    };
    let seed_src = render(15, 10);
    let base_vals = [20.0, 20.1, 19.9, 20.0, 20.1, 19.9];
    let seed_frz = call_tool(
        "brachis_evolve",
        json!({
            "action": "freeze_proposal",
            "run_id": run_id,
            "client_id": "stdio-ops",
            "lease_epoch": epoch,
            "entrypoint_path": "main.py",
            "candidate_files": { "main.py": seed_src },
            "protocol_hash": proto_hash,
            "hypothesis": "stdio seed baseline",
            "is_seed": true
        }),
    );
    let seed_cid = seed_frz["candidate_id"].as_str().unwrap().to_owned();
    let seed_exec_h = seed_frz["expected_execution_hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let seed_prep = call_tool(
        "brachis_evaluate",
        json!({
            "action": "review_measurement",
            "run_id": run_id,
            "operation": "prepare_attempt",
            "client_id": "stdio-ops",
            "lease_epoch": epoch,
            "candidate_id": seed_cid,
            "source_hash": seed_frz["source_hash"],
            "expected_execution_hash": seed_exec_h,
            "protocol_hash": proto_hash
        }),
    );
    let _seed_commit = call_tool(
        "brachis_evolve",
        json!({
            "action": "commit_external",
            "run_id": run_id,
            "client_id": "stdio-ops",
            "lease_epoch": epoch,
            "attempt_id": seed_prep["attempt"]["attempt_id"],
            "job_status": "succeeded",
            "protocol_hash": proto_hash,
            "primary_score": 20.0,
            "scalar_scores": { "combined_score": 20.0 },
            "correctness_passed": true,
            "determinism_passed": true,
            "resource_limits_passed": true,
            "candidate_runtime_hash": seed_exec_h,
            "candidate_runtime_entries": [ops_manifest_json("main.py", &seed_src)],
            "candidate_samples": base_vals
        }),
    );

    // Execute 3 Sobol warmup trials + 2 real `gp-ego` `model_guided` trials over stdio!
    let mut gp_ego_phases = Vec::new();
    for step in 0..5 {
        let sug = call_tool(
            "brachis_synthesize",
            json!({
                "action": "tpe_suggest",
                "run_id": run_id,
                "candidate_id": seed_cid,
                "algorithm": "gp-ego",
                "client_id": "stdio-ops",
                "lease_epoch": epoch,
                "protocol_hash": proto_hash,
                "n_startup_trials": 3
            }),
        );
        assert_eq!(sug["resolved_algorithm"], "gp_ego");
        let phase = sug["sampling_phase"].as_str().unwrap().to_owned();
        gp_ego_phases.push(phase.clone());
        if step < 3 {
            assert_eq!(phase, "sobol_warmup");
        } else {
            assert_eq!(phase, "model_guided");
        }
        let tid = sug["trial_id"].as_u64().unwrap();
        let bw = sug["params"]["beam_w"].as_i64().unwrap();
        let dc = sug["params"]["depth_cap"].as_i64().unwrap();
        let src = render(bw, dc);
        let sc = 21.0 + (bw as f64) * 0.08 + (dc as f64) * 0.04;
        let frz = call_tool(
            "brachis_evolve",
            json!({
                "action": "freeze_proposal",
                "run_id": run_id,
                "client_id": "stdio-ops",
                "lease_epoch": epoch,
                "tpe_trial_id": tid,
                "parent_id": seed_cid,
                "entrypoint_path": "main.py",
                "candidate_files": { "main.py": src },
                "protocol_hash": proto_hash,
                "hypothesis": format!("gp-ego trial {tid}")
            }),
        );
        let prep = call_tool(
            "brachis_evaluate",
            json!({
                "action": "review_measurement",
                "run_id": run_id,
                "operation": "prepare_attempt",
                "client_id": "stdio-ops",
                "lease_epoch": epoch,
                "candidate_id": frz["candidate_id"],
                "baseline_id": seed_cid,
                "trial_id": tid,
                "source_hash": frz["source_hash"],
                "expected_execution_hash": frz["expected_execution_hash"],
                "protocol_hash": proto_hash
            }),
        );
        let c_vals = [sc, sc + 0.02, sc - 0.02, sc, sc + 0.01, sc - 0.01];
        let cid_s = frz["candidate_id"].as_str().unwrap();
        let _ = call_tool(
            "brachis_evolve",
            json!({
                "action": "commit_external",
                "run_id": run_id,
                "request_id": format!("stdio-commit-{step}"),
                "client_id": "stdio-ops",
                "lease_epoch": epoch,
                "attempt_id": prep["attempt"]["attempt_id"],
                "job_status": "succeeded",
                "protocol_hash": proto_hash,
                "baseline_id": seed_cid,
                "primary_score": sc,
                "scalar_scores": { "combined_score": sc },
                "correctness_passed": true,
                "determinism_passed": true,
                "resource_limits_passed": true,
                "candidate_runtime_hash": frz["expected_execution_hash"],
                "candidate_runtime_entries": [ops_manifest_json("main.py", &src)],
                "baseline_runtime_hash": seed_exec_h,
                "baseline_runtime_entries": [ops_manifest_json("main.py", &seed_src)],
                "paired_rounds": paired_rounds_json(cid_s, &seed_cid, c_vals, base_vals)
            }),
        );
    }

    let rec = call_tool(
        "brachis_diagnose",
        json!({ "action": "receipt", "run_id": run_id, "request_id": "stdio-commit-4" }),
    );
    assert_eq!(rec["found"], true);
    let evs = call_tool(
        "brachis_diagnose",
        json!({ "action": "events_since", "run_id": run_id, "after_event_seq": 0, "limit": 100 }),
    );
    assert!(evs["events"].as_array().unwrap().len() >= 10);

    drop(stdin);
    let _ = child.kill();
    let _ = child.wait();

    let counts = inspect_real_db_counts(&st, &run_id);
    assert_eq!(counts.tpe_trials_passed, 5);
    assert_eq!(counts.settled_valid_attempts, 6);

    write_process_forensic_artifact(
        "P02_stdio_gp_ego_roundtrip",
        &json!({
            "case_id": "P02",
            "tier": "P",
            "process_pid": child_pid,
            "run_id": run_id,
            "gp_ego_phases": gp_ego_phases,
            "real_db_counts": counts,
            "transcript_entries": transcript.len(),
            "verdict": "PASS",
        }),
    );
}

#[tokio::test]
async fn p03_http_real_sigkill_process_restart_changes_pid_and_instance_id_with_zero_duplicates() {
    let (bin, _is_release) = locate_evolve_binary();
    let ws = temp_dir("p03-http-ws");
    let st = temp_dir("p03-http-st");
    let port = allocate_ephemeral_port();

    // --- Spawn Process #1 ---
    let child_one = Command::new(&bin)
        .args([
            "mcp",
            "--transport",
            "http",
            "--stateless",
            "--bind",
            &format!("127.0.0.1:{port}"),
            "--state-dir",
            &st.to_string_lossy(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn HTTP MCP process #1");
    let mut guard_one = ChildProcessGuard::new(child_one);
    let os_pid_one = guard_one.pid();
    wait_for_http_mcp_ready(port, Duration::from_secs(10)).await;

    let mut client_one = ExternalHttpMcpClient::new(port);
    let _ = client_one.initialize().await;
    let (caps_one, err1) = client_one
        .call_tool("brachis_workspace", json!({ "action": "capabilities" }))
        .await;
    assert!(!err1);
    let proc_inst_one = caps_one["process_instance_id"].as_str().unwrap().to_owned();
    assert_eq!(caps_one["process_pid"], os_pid_one);

    let proto_spec = json!({
        "contract_version": 1,
        "dataset_splits": { "dev": format!("sha256:{}", "e".repeat(64)) },
        "environment_id": "kvm-x86_64-gvisor-http-kill",
        "timing_config": { "warmup": 1, "rounds": 6 },
        "primary_metric": "combined_score",
        "maximize": true,
        "metric_unit": "score",
        "required_metrics": ["combined_score"],
        "statistical_method": "paired_t_and_wilcoxon",
        "require_verified_manifest": true,
        "require_null_ablation": false
    });
    let (run_init, _) = client_one
        .call_tool(
            "brachis_workspace",
            json!({
                "action": "init",
                "workspace_dir": ws.to_string_lossy(),
                "run_name": "p03-http-kill-recovery",
                "execution_mode": "external",
                "external_run_id": "ops-p03-http",
                "competition_id": "puzzle-http",
                "protocol_spec": proto_spec,
                "paired_interleaved_eval": true,
                "paired_abba_repeats": 3,
                "disable_novelty_gate": true
            }),
        )
        .await;
    let run_id = run_init["run_id"].as_str().unwrap().to_owned();
    let proto_hash = run_init["protocol_hash"].as_str().unwrap().to_owned();

    let (lease, _) = client_one
        .call_tool(
            "brachis_evaluate",
            json!({
                "action": "review_measurement",
                "run_id": run_id,
                "operation": "claim_lease",
                "client_id": "http-ops",
                "ttl_secs": 300
            }),
        )
        .await;
    let epoch = lease["lease_epoch"].as_u64().unwrap();

    let seed_src = "def solve(x):\n    return x + 1\n";
    let (seed_frz, _) = client_one
        .call_tool(
            "brachis_evolve",
            json!({
                "action": "freeze_proposal",
                "run_id": run_id,
                "client_id": "http-ops",
                "lease_epoch": epoch,
                "entrypoint_path": "main.py",
                "candidate_files": { "main.py": seed_src },
                "protocol_hash": proto_hash,
                "hypothesis": "seed baseline",
                "is_seed": true
            }),
        )
        .await;
    let seed_cid = seed_frz["candidate_id"].as_str().unwrap().to_owned();
    let seed_exec_h = seed_frz["expected_execution_hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let (seed_prep, _) = client_one
        .call_tool(
            "brachis_evaluate",
            json!({
                "action": "review_measurement",
                "run_id": run_id,
                "operation": "prepare_attempt",
                "client_id": "http-ops",
                "lease_epoch": epoch,
                "candidate_id": seed_cid,
                "source_hash": seed_frz["source_hash"],
                "expected_execution_hash": seed_exec_h,
                "protocol_hash": proto_hash
            }),
        )
        .await;
    let _ = client_one
        .call_tool(
            "brachis_evolve",
            json!({
                "action": "commit_external",
                "run_id": run_id,
                "client_id": "http-ops",
                "lease_epoch": epoch,
                "attempt_id": seed_prep["attempt"]["attempt_id"],
                "job_status": "succeeded",
                "protocol_hash": proto_hash,
                "primary_score": 15.0,
                "scalar_scores": { "combined_score": 15.0 },
                "correctness_passed": true,
                "determinism_passed": true,
                "resource_limits_passed": true,
                "candidate_runtime_hash": seed_exec_h,
                "candidate_runtime_entries": [ops_manifest_json("main.py", seed_src)],
                "candidate_samples": [15.0, 15.1, 14.9, 15.0, 15.1, 14.9]
            }),
        )
        .await;

    // Prepare candidate attempt #1 (committed right before SIGKILL) AND candidate attempt #2 (in-flight Running across SIGKILL!).
    let cand_one_src = "def solve(x):\n    return x + 10\n";
    let (cand_one_frz, _) = client_one
        .call_tool(
            "brachis_evolve",
            json!({
                "action": "freeze_proposal",
                "run_id": run_id,
                "client_id": "http-ops",
                "lease_epoch": epoch,
                "parent_id": seed_cid,
                "entrypoint_path": "main.py",
                "candidate_files": { "main.py": cand_one_src },
                "protocol_hash": proto_hash,
                "hypothesis": "committed before kill"
            }),
        )
        .await;
    let c1_cid = cand_one_frz["candidate_id"].as_str().unwrap().to_owned();
    let c1_exec_h = cand_one_frz["expected_execution_hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let (c1_prep, _) = client_one
        .call_tool(
            "brachis_evaluate",
            json!({
                "action": "review_measurement",
                "run_id": run_id,
                "operation": "prepare_attempt",
                "client_id": "http-ops",
                "lease_epoch": epoch,
                "evaluation_id": "eval-p03-c1",
                "candidate_id": c1_cid,
                "baseline_id": seed_cid,
                "source_hash": cand_one_frz["source_hash"],
                "expected_execution_hash": c1_exec_h,
                "protocol_hash": proto_hash
            }),
        )
        .await;
    let c1_att_id = c1_prep["attempt"]["attempt_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let c1_commit_payload = json!({
        "action": "commit_external",
        "run_id": run_id,
        "request_id": "p03-c1-commit",
        "client_id": "http-ops",
        "lease_epoch": epoch,
        "attempt_id": c1_att_id,
        "job_id": "kvm-p03-c1",
        "job_status": "succeeded",
        "protocol_hash": proto_hash,
        "baseline_id": seed_cid,
        "primary_score": 21.0,
        "scalar_scores": { "combined_score": 21.0 },
        "correctness_passed": true,
        "determinism_passed": true,
        "resource_limits_passed": true,
        "candidate_runtime_hash": c1_exec_h,
        "candidate_runtime_entries": [ops_manifest_json("main.py", cand_one_src)],
        "baseline_runtime_hash": seed_exec_h,
        "baseline_runtime_entries": [ops_manifest_json("main.py", seed_src)],
        "paired_rounds": paired_rounds_json(
            &c1_cid,
            &seed_cid,
            [21.0, 21.1, 20.9, 21.0, 21.1, 20.9],
            [15.0, 15.1, 14.9, 15.0, 15.1, 14.9],
        )
    });
    let (c1_first, c1_err) = client_one
        .call_tool("brachis_evolve", c1_commit_payload.clone())
        .await;
    assert!(!c1_err, "c1 commit failed: {c1_first}");
    let c1_receipt_id = c1_first["receipt_id"].as_str().unwrap().to_owned();

    // Also leave candidate #2 `Running` remotely right when Process #1 gets SIGKILLed!
    let cand_two_src = "def solve(x):\n    return x + 25\n";
    let (cand_two_frz, _) = client_one
        .call_tool(
            "brachis_evolve",
            json!({
                "action": "freeze_proposal",
                "run_id": run_id,
                "client_id": "http-ops",
                "lease_epoch": epoch,
                "parent_id": c1_cid,
                "entrypoint_path": "main.py",
                "candidate_files": { "main.py": cand_two_src },
                "protocol_hash": proto_hash,
                "hypothesis": "running across sigkill"
            }),
        )
        .await;
    let c2_cid = cand_two_frz["candidate_id"].as_str().unwrap().to_owned();
    let c2_exec_h = cand_two_frz["expected_execution_hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let (c2_prep, _) = client_one
        .call_tool(
            "brachis_evaluate",
            json!({
                "action": "review_measurement",
                "run_id": run_id,
                "operation": "prepare_attempt",
                "client_id": "http-ops",
                "lease_epoch": epoch,
                "evaluation_id": "eval-p03-c2-inflight",
                "candidate_id": c2_cid,
                "baseline_id": c1_cid,
                "source_hash": cand_two_frz["source_hash"],
                "expected_execution_hash": c2_exec_h,
                "protocol_hash": proto_hash
            }),
        )
        .await;
    let c2_att_id = c2_prep["attempt"]["attempt_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let _ = client_one
        .call_tool(
            "brachis_evaluate",
            json!({
                "action": "review_measurement",
                "run_id": run_id,
                "operation": "reconcile_job",
                "client_id": "http-ops",
                "lease_epoch": epoch,
                "attempt_id": c2_att_id,
                "job_id": "kvm-p03-c2-running",
                "job_status": "running"
            }),
        )
        .await;
    let counts_before_kill = inspect_real_db_counts(&st, &run_id);

    // --- HARD SIGKILL Process #1 ---
    guard_one.kill_and_wait();
    tokio::time::sleep(Duration::from_millis(120)).await;

    // --- Spawn Process #2 on the SAME port and SAME `--state-dir` ---
    let child_two = Command::new(&bin)
        .args([
            "mcp",
            "--transport",
            "http",
            "--stateless",
            "--bind",
            &format!("127.0.0.1:{port}"),
            "--state-dir",
            &st.to_string_lossy(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn HTTP MCP process #2");
    let mut guard_two = ChildProcessGuard::new(child_two);
    let os_pid_two = guard_two.pid();
    assert_ne!(
        os_pid_one, os_pid_two,
        "restarted OS process MUST have a new PID"
    );
    wait_for_http_mcp_ready(port, Duration::from_secs(10)).await;

    let mut client_two = ExternalHttpMcpClient::new(port);
    let _ = client_two.initialize().await;
    let (caps_two, err2) = client_two
        .call_tool("brachis_workspace", json!({ "action": "capabilities" }))
        .await;
    assert!(!err2);
    let proc_inst_two = caps_two["process_instance_id"].as_str().unwrap().to_owned();
    assert_eq!(caps_two["process_pid"], os_pid_two);
    assert_ne!(
        proc_inst_one, proc_inst_two,
        "restarted OS process MUST mint a fresh process_instance_id"
    );

    // 1. Read-only receipt check + lost-reply redelivery for `c1_att_id` on Process #2 -> 0 duplicate measurements!
    let (rec_c1, _) = client_two
        .call_tool(
            "brachis_diagnose",
            json!({ "action": "receipt", "run_id": run_id, "attempt_id": c1_att_id }),
        )
        .await;
    assert_eq!(rec_c1["found"], true);
    let mut redeliver_c1 = c1_commit_payload;
    redeliver_c1["request_id"] = json!("p03-c1-post-restart-redelivery");
    let (c1_replay, c1_rep_err) = client_two.call_tool("brachis_evolve", redeliver_c1).await;
    assert!(!c1_rep_err);
    assert_eq!(c1_replay["idempotent_replay"], true);
    assert_eq!(c1_replay["receipt_id"], c1_receipt_id);

    // 2. Recovery snapshot on Process #2 prescribes `reconcile_external_job` for in-flight `c2_att_id`,
    // and settling `c2_att_id` promotes cleanly without duplicate dispatch!
    let (snap, _) = client_two
        .call_tool(
            "brachis_diagnose",
            json!({ "action": "recovery_state", "run_id": run_id, "client_id": "http-ops" }),
        )
        .await;
    assert_eq!(snap["identity"]["process_instance_id"], proc_inst_two);
    assert_eq!(snap["next_step"]["next_action"], "reconcile_external_job");

    let (c2_settled, c2_set_err) = client_two
        .call_tool(
            "brachis_evolve",
            json!({
                "action": "commit_external",
                "run_id": run_id,
                "request_id": "p03-c2-settle-after-restart",
                "client_id": "http-ops",
                "lease_epoch": epoch,
                "attempt_id": c2_att_id,
                "job_id": "kvm-p03-c2-running",
                "job_status": "succeeded",
                "protocol_hash": proto_hash,
                "baseline_id": c1_cid,
                "primary_score": 26.0,
                "scalar_scores": { "combined_score": 26.0 },
                "correctness_passed": true,
                "determinism_passed": true,
                "resource_limits_passed": true,
                "candidate_runtime_hash": c2_exec_h,
                "candidate_runtime_entries": [ops_manifest_json("main.py", cand_two_src)],
                "baseline_runtime_hash": c1_exec_h,
                "baseline_runtime_entries": [ops_manifest_json("main.py", cand_one_src)],
                "paired_rounds": paired_rounds_json(
                    &c2_cid,
                    &c1_cid,
                    [26.0, 26.1, 25.9, 26.0, 26.1, 25.9],
                    [21.0, 21.1, 20.9, 21.0, 21.1, 20.9],
                )
            }),
        )
        .await;
    assert!(!c2_set_err, "c2 settle after restart failed: {c2_settled}");
    assert_eq!(c2_settled["promotion_verdict"], "promoted_champion");

    guard_two.kill_and_wait();

    let counts_after = inspect_real_db_counts(&st, &run_id);
    // Exactly 3 valid measurements: seed (15.0) + c1 (21.0) + c2 (26.0)!
    assert_eq!(counts_after.measurements_total, 3);
    assert_eq!(counts_after.settled_valid_attempts, 3);
    assert_eq!(counts_after.active_attempts, 0);

    write_process_forensic_artifact(
        "P03_http_sigkill_restart",
        &json!({
            "case_id": "P03",
            "tier": "P",
            "port": port,
            "run_id": run_id,
            "process_one": { "pid": os_pid_one, "process_instance_id": proc_inst_one },
            "process_two": { "pid": os_pid_two, "process_instance_id": proc_inst_two },
            "counts_before_kill": counts_before_kill,
            "counts_after_restart_settlement": counts_after,
            "transcript_entries_total": client_one.transcript.len() + client_two.transcript.len(),
            "verdict": "PASS",
        }),
    );
}
