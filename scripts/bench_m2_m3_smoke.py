#!/usr/bin/env python3
"""M2 + M3 live binary verification for `brachis mcp`, `brachis ui`, and `brachis init-skills`.

Checks:
1. `brachis mcp --transport http --with-ui --bind 127.0.0.1:<port>` coexisting `/`, `/api/runs`,
   `/events` (SSE), and `/mcp` (Origin rejection 403 for evil origin, valid loopback initialize).
2. `brachis mcp --transport stdio` under `BRACHIS_LOG=debug` emitting strictly valid JSON-RPC on stdout.
3. `brachis init-skills --target all --scope global` under an isolated temp HOME verifying:
   - Antigravity -> $HOME/.gemini/config/skills/
   - Claude Code -> $HOME/.claude/skills/
   - Codex & Cursor -> $HOME/.agents/skills/
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_http(port: int, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
            conn.request("GET", "/api/health")
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            if resp.status == 200:
                return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"server on 127.0.0.1:{port} did not become ready within {timeout}s")


def check_http_mcp_with_ui(evolve_bin: Path, tmp: Path) -> dict:
    port = pick_free_port()
    state_dir = tmp / "http_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(evolve_bin),
        "mcp",
        "--transport",
        "http",
        "--with-ui",
        "--bind",
        f"127.0.0.1:{port}",
        "--state-dir",
        str(state_dir),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_http(port)

        # 1. GET /
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
        conn.request("GET", "/")
        r_root = conn.getresponse()
        body_root = r_root.read().decode("utf-8", errors="replace")
        ct_root = r_root.getheader("Content-Type", "")
        conn.close()

        # 2. GET /api/runs
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
        conn.request("GET", "/api/runs")
        r_runs = conn.getresponse()
        body_runs = r_runs.read().decode("utf-8", errors="replace")
        conn.close()

        # 3. GET /events (SSE header check)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
        conn.request("GET", "/events")
        r_sse = conn.getresponse()
        ct_sse = r_sse.getheader("Content-Type", "")
        status_sse = r_sse.status
        conn.close()

        # 4. POST /mcp with evil Origin -> must be 403
        init_payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "verify", "version": "0.1.0"},
                },
            }
        )
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
        conn.request(
            "POST",
            "/mcp",
            body=init_payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "Origin": "https://evil.example.com",
            },
        )
        r_evil = conn.getresponse()
        _ = r_evil.read()
        evil_status = r_evil.status
        conn.close()

        # 5. POST /mcp with valid loopback Origin -> must NOT be 403
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
        conn.request(
            "POST",
            "/mcp",
            body=init_payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "Origin": f"http://127.0.0.1:{port}",
            },
        )
        r_ok = conn.getresponse()
        ok_body = r_ok.read().decode("utf-8", errors="replace")
        ok_status = r_ok.status
        conn.close()

        ok = (
            r_root.status == 200
            and "text/html" in ct_root
            and "<!doctype html>" in body_root.lower()
            and r_runs.status == 200
            and status_sse == 200
            and "text/event-stream" in ct_sse
            and evil_status == 403
            and ok_status in (200, 202)
            and "jsonrpc" in ok_body
        )
        return {
            "ok": ok,
            "root_status": r_root.status,
            "root_ct": ct_root,
            "runs_status": r_runs.status,
            "runs_body_len": len(body_runs),
            "sse_status": status_sse,
            "sse_ct": ct_sse,
            "evil_origin_status": evil_status,
            "valid_origin_status": ok_status,
            "valid_origin_body_prefix": ok_body[:200],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)


def check_stdio_clean(evolve_bin: Path, tmp: Path) -> dict:
    state_dir = tmp / "stdio_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["BRACHIS_LOG"] = "debug"
    env["RUST_LOG"] = "debug"
    init_line = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "stdio-verify", "version": "0.1.0"},
            },
        }
    )
    proc = subprocess.run(
        [str(evolve_bin), "mcp", "--transport", "stdio", "--state-dir", str(state_dir)],
        input=init_line + "\n",
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    stdout_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    parsed_ok = len(stdout_lines) >= 1
    bad_lines = []
    for ln in stdout_lines:
        try:
            obj = json.loads(ln)
            if obj.get("jsonrpc") != "2.0":
                bad_lines.append(ln[:120])
                parsed_ok = False
        except Exception:
            bad_lines.append(ln[:120])
            parsed_ok = False
    return {
        "ok": proc.returncode == 0 and parsed_ok and not bad_lines,
        "returncode": proc.returncode,
        "stdout_line_count": len(stdout_lines),
        "bad_stdout_lines": bad_lines,
        "stderr_len": len(proc.stderr),
        "stderr_prefix": proc.stderr[:240],
    }


def check_init_skills_isolated_home(evolve_bin: Path, tmp: Path) -> dict:
    fake_home = tmp / "fake_home"
    fake_home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(fake_home)
    proc = subprocess.run(
        [str(evolve_bin), "init-skills", "--target", "all", "--scope", "global"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    agy_skills = sorted(p.name for p in (fake_home / ".gemini" / "config" / "skills").glob("*") if p.is_dir()) if (fake_home / ".gemini" / "config" / "skills").is_dir() else []
    claude_skills = sorted(p.name for p in (fake_home / ".claude" / "skills").glob("*") if p.is_dir()) if (fake_home / ".claude" / "skills").is_dir() else []
    agents_skills = sorted(p.name for p in (fake_home / ".agents" / "skills").glob("*") if p.is_dir()) if (fake_home / ".agents" / "skills").is_dir() else []
    ok = (
        proc.returncode == 0
        and len(agy_skills) >= 1
        and len(claude_skills) >= 1
        and len(agents_skills) >= 1
        and "brachis-mcp" in agy_skills
        and "brachis-mcp" in claude_skills
        and "brachis-mcp" in agents_skills
    )
    return {
        "ok": ok,
        "returncode": proc.returncode,
        "antigravity_count": len(agy_skills),
        "claude_count": len(claude_skills),
        "agents_count": len(agents_skills),
        "antigravity_skills": agy_skills,
        "stderr": proc.stderr[:300],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brachis-bin", "--evolve-bin", dest="brachis_bin", type=Path, required=True)
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="brachis-m2m3-verify-"))
    try:
        report = {
            "http_mcp_with_ui": check_http_mcp_with_ui(args.brachis_bin, tmp),
            "stdio_clean": check_stdio_clean(args.brachis_bin, tmp),
            "init_skills_global": check_init_skills_isolated_home(args.brachis_bin, tmp),
        }
        report["all_ok"] = all(v["ok"] for v in report.values() if isinstance(v, dict))
        print(json.dumps(report, indent=2))
        return 0 if report["all_ok"] else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
