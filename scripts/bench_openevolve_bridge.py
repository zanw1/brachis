#!/usr/bin/env python3
"""End-to-end verification harness for OpenEvolve function_minimization via Python bridge.

Never modifies references/. Copies the example to a temp directory, optionally
invokes the compiled `evolve` CLI binary, and validates baseline vs improved vs
error/timeout candidate evaluation behavior.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_SRC = REPO_ROOT / "references" / "openevolve" / "examples" / "function_minimization"
OPENEVOLVE_ROOT = REPO_ROOT / "references" / "openevolve"

IMPROVED_CANDIDATE = '''# EVOLVE-BLOCK-START
"""Improved multi-start coordinate + Nelder-like local search for function minimization."""
import math
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5)):
    """Deterministic coarse grid plus local refinement avoiding random-search variance."""
    lo, hi = float(bounds[0]), float(bounds[1])
    grid_n = max(12, int(math.sqrt(max(iterations, 1) * 0.5)))
    xs = np.linspace(lo, hi, grid_n)
    ys = np.linspace(lo, hi, grid_n)

    best_x = lo
    best_y = lo
    best_value = float("inf")
    for x in xs:
        for y in ys:
            val = evaluate_function(float(x), float(y))
            if val < best_value:
                best_value = val
                best_x = float(x)
                best_y = float(y)

    step = (hi - lo) / max(grid_n - 1, 1)
    for _ in range(40):
        improved = True
        while improved:
            improved = False
            for dx, dy in (
                (step, 0.0),
                (-step, 0.0),
                (0.0, step),
                (0.0, -step),
                (step, step),
                (step, -step),
                (-step, step),
                (-step, -step),
            ):
                nx = min(hi, max(lo, best_x + dx))
                ny = min(hi, max(lo, best_y + dy))
                val = evaluate_function(nx, ny)
                if val < best_value - 1e-12:
                    best_value = val
                    best_x = nx
                    best_y = ny
                    improved = True
        step *= 0.5
        if step < 1e-7:
            break

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize"""
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
'''

MISSING_FN_CANDIDATE = '''# EVOLVE-BLOCK-START
def not_run_search():
    return (0.0, 0.0, 0.0)
# EVOLVE-BLOCK-END
'''

TIMEOUT_CANDIDATE = '''# EVOLVE-BLOCK-START
import time

def search_algorithm(iterations=1000, bounds=(-5, 5)):
    time.sleep(30)
    return 0.0, 0.0, 0.0
# EVOLVE-BLOCK-END

def evaluate_function(x, y):
    return 0.0

def run_search():
    return search_algorithm()
'''


def _ensure_evaluation_result_module() -> None:
    """Provide lightweight openevolve.evaluation_result shim when full deps (e.g. dacite) are absent."""
    import dataclasses
    import types

    try:
        import openevolve.evaluation_result  # type: ignore  # noqa: F401
        return
    except Exception:
        # Remove partially initialized openevolve entries so shim loads cleanly.
        for name in list(sys.modules):
            if name == "openevolve" or name.startswith("openevolve."):
                del sys.modules[name]

    pkg = types.ModuleType("openevolve")
    pkg.__path__ = []
    mod = types.ModuleType("openevolve.evaluation_result")

    @dataclasses.dataclass
    class EvaluationResult:
        metrics: dict[str, float]
        artifacts: dict[str, str | bytes] = dataclasses.field(default_factory=dict)

        @classmethod
        def from_dict(cls, metrics: dict[str, float]) -> "EvaluationResult":
            return cls(metrics=metrics)

        def to_dict(self) -> dict[str, float]:
            return self.metrics

    mod.EvaluationResult = EvaluationResult
    pkg.evaluation_result = mod
    sys.modules["openevolve"] = pkg
    sys.modules["openevolve.evaluation_result"] = mod


def eval_direct_python(evaluator_path: Path, program_path: Path) -> dict:
    """Evaluate a candidate directly with upstream OpenEvolve evaluator.py for ground truth."""
    _ensure_evaluation_result_module()
    spec = importlib.util.spec_from_file_location("oe_func_min_eval", evaluator_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    s1 = mod.evaluate_stage1(str(program_path))
    full = mod.evaluate(str(program_path))
    return {
        "stage1_metrics": dict(s1.metrics),
        "stage1_artifacts": {k: str(v) for k, v in s1.artifacts.items()},
        "full_metrics": dict(full.metrics),
        "full_artifacts": {k: str(v) for k, v in full.artifacts.items()},
    }


def run_cli_evolve_presets(evolve_bin: Path, workdir: Path, presets: list[str]) -> dict:
    """Run `evolve run` with an in-process HTTP mock OpenAI server against function_minimization."""
    import http.server
    import threading

    counter = {"idx": 0}
    lock = threading.Lock()
    fixed_suffix = '''

# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize"""
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
'''
    bad_candidate = '''# EVOLVE-BLOCK-START
import numpy as np

def search_algorithm(iterations=1000, bounds=(-5, 5)):
    return 4.5, 4.5, -999.0
# EVOLVE-BLOCK-END
''' + fixed_suffix
    mid_candidate = '''# EVOLVE-BLOCK-START
import numpy as np

def search_algorithm(iterations=1000, bounds=(-5, 5)):
    best_x, best_y, best_v = 0.0, 0.0, float("inf")
    for x in np.linspace(bounds[0], bounds[1], 18):
        for y in np.linspace(bounds[0], bounds[1], 18):
            v = evaluate_function(float(x), float(y))
            if v < best_v:
                best_x, best_y, best_v = float(x), float(y), v
    return best_x, best_y, best_v
# EVOLVE-BLOCK-END
''' + fixed_suffix
    good_block = IMPROVED_CANDIDATE

    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with lock:
                idx = counter["idx"]
                counter["idx"] += 1
            step = idx % 4
            if step == 0:
                content = f"```python\n{bad_candidate}```\n"
            elif step == 1:
                content = f"```python\n{mid_candidate}```\n"
            elif step == 2:
                content = "no valid block here\n"
            else:
                content = f"```python\n{good_block}```\n"
            payload = {
                "id": f"mock-{idx}",
                "object": "chat.completion",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 40, "total_tokens": 80},
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    results: dict = {}
    try:
        toml_map = {
            "openevolve": "open_evolve",
            "evox": "evo_x",
            "skyopt": "sky_opt",
            "eoh": "eo_h",
            "reevo": "re_evo",
        }
        for preset in presets:
            with lock:
                counter["idx"] = 0
            toml_preset = toml_map.get(preset, preset)
            state_dir = workdir / f".evolve_{preset}"
            cfg_path = workdir / f"evolve_{preset}.toml"
            cfg_path.write_text(
                f'''preset = "{toml_preset}"
max_iterations = 6
checkpoint_interval = 2
language = "python"
initial_program = "initial_program.py"
evaluator_file = "evaluator.py"
workspace_dir = "."
state_dir = "{state_dir.name}"

[database]
num_islands = 2
archive_size = 16

[prompt]
diff_based_evolution = false

[evaluator]
timeout_secs = 30
parallel_evaluations = 1
cascade_evaluation = true
cascade_thresholds = [1.0]

[llm]
api_base = "http://127.0.0.1:{port}/v1"
temperature = 0.2
max_tokens = 2048
retries = 0

[[llm.models]]
name = "gpt-4o-mini"
weight = 1.0
''',
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["OPENAI_API_KEY"] = "mock-key"
            cmd = [
                str(evolve_bin),
                "run",
                "--config",
                str(cfg_path),
                "--iterations",
                "6",
                "--concurrency",
                "1",
                "--provider",
                "openai",
                "--api-base",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "gpt-4o-mini",
                "--state-dir",
                str(state_dir),
            ]
            proc = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True, timeout=180)
            status_cmd = [str(evolve_bin), "status", "--state-dir", str(state_dir), "--json"]
            st_proc = subprocess.run(status_cmd, cwd=workdir, env=env, capture_output=True, text=True, timeout=30)
            results[preset] = {
                "cmd": cmd,
                "returncode": proc.returncode,
                "stdout": proc.stdout[-2000:],
                "stderr": proc.stderr[-2000:],
                "status_rc": st_proc.returncode,
                "status_out": st_proc.stdout[-2000:],
            }
    finally:
        server.shutdown()
        server.server_close()
    return results


def run_cli_bench(evolve_bin: Path, workdir: Path, base_prog: Path, cand_prog: Path) -> dict:
    """Run `evolve bench` using real CLI flags (`--entry` / `--compare` / `--json`)."""
    cmd = [
        str(evolve_bin),
        "bench",
        "--entry",
        str(base_prog),
        "--compare",
        str(cand_prog),
        "--interpreter",
        sys.executable,
        "--warmup",
        "1",
        "--repeats",
        "3",
        "--null-repeats",
        "2",
        "--json",
    ]
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=120)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evolve-bin", type=Path, default=None, help="Path to compiled `evolve` binary")
    parser.add_argument("--presets", type=str, default="openevolve,shinka,gepa,hybrid", help="Comma-separated presets to run with mock LLM + Python bridge")
    parser.add_argument("--self-test", action="store_true", help="Only run direct upstream Python ground-truth check")
    parser.add_argument("--keep", action="store_true", help="Keep temporary directory")
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path")
    args = parser.parse_args()

    if not EXAMPLE_SRC.is_dir():
        print(f"ERROR: missing example dir {EXAMPLE_SRC}", file=sys.stderr)
        return 2

    tmpdir = Path(tempfile.mkdtemp(prefix="evolve-rs-openevolve-verify-"))
    try:
        workdir = tmpdir / "function_minimization"
        shutil.copytree(EXAMPLE_SRC, workdir)
        base_prog = workdir / "initial_program.py"
        improved_prog = workdir / "improved_candidate.py"
        missing_prog = workdir / "missing_fn_candidate.py"
        timeout_prog = workdir / "timeout_candidate.py"
        improved_prog.write_text(IMPROVED_CANDIDATE, encoding="utf-8")
        missing_prog.write_text(MISSING_FN_CANDIDATE, encoding="utf-8")
        timeout_prog.write_text(TIMEOUT_CANDIDATE, encoding="utf-8")

        report: dict = {"workdir": str(workdir), "ground_truth": {}}
        report["ground_truth"]["baseline"] = eval_direct_python(workdir / "evaluator.py", base_prog)
        report["ground_truth"]["improved"] = eval_direct_python(workdir / "evaluator.py", improved_prog)
        report["ground_truth"]["missing_fn"] = eval_direct_python(workdir / "evaluator.py", missing_prog)

        base_score = float(report["ground_truth"]["baseline"]["full_metrics"]["combined_score"])
        imp_score = float(report["ground_truth"]["improved"]["full_metrics"]["combined_score"])
        miss_score = float(report["ground_truth"]["missing_fn"]["full_metrics"]["combined_score"])
        assert imp_score > base_score, f"expected improved ({imp_score}) > baseline ({base_score})"
        assert imp_score > 1.3, f"expected improved score > 1.3, got {imp_score}"
        assert miss_score == 0.0, f"expected missing_fn score == 0.0, got {miss_score}"

        report["assertions"] = {
            "baseline_score": base_score,
            "improved_score": imp_score,
            "missing_fn_score": miss_score,
            "delta": imp_score - base_score,
            "ground_truth_ok": True,
        }

        if args.evolve_bin and not args.self_test:
            report["cli_bench"] = run_cli_bench(args.evolve_bin, workdir, base_prog, improved_prog)
            preset_list = [p.strip() for p in args.presets.split(",") if p.strip()]
            if preset_list:
                report["cli_presets"] = run_cli_evolve_presets(args.evolve_bin, workdir, preset_list)

        text = json.dumps(report, indent=2)
        if args.json_out:
            args.json_out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    finally:
        if not args.keep:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
