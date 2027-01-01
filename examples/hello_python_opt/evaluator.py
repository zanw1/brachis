"""Brachis evaluator for examples/hello_python_opt.

Verifies 100% exact oracle parity across deterministic range-sum instances, replays any
latched CEGIS cases from BRACHIS_CEGIS_CASES_FILE, and measures per-instance runtime.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path


def _build_instances() -> list[tuple[str, list[int], list[tuple[int, int]]]]:
    specs = [
        ("small_a", 600, 120, 101),
        ("small_b", 800, 140, 102),
        ("medium_a", 1200, 180, 201),
        ("medium_b", 1500, 200, 202),
        ("large_a", 1800, 220, 301),
        ("large_b", 2200, 260, 302),
    ]
    instances = []
    for name, n, q, seed in specs:
        rng = random.Random(seed)
        values = [rng.randint(-1000, 1000) for _ in range(n)]
        queries = []
        for _ in range(q):
            a = rng.randint(0, n)
            b = rng.randint(0, n)
            if a > b:
                a, b = b, a
            queries.append((a, b))
        instances.append((name, values, queries))
    return instances


def _reference_solve(values: list[int], queries: list[tuple[int, int]]) -> list[int]:
    pref = [0] * (len(values) + 1)
    running = 0
    for idx, val in enumerate(values):
        running += val
        pref[idx + 1] = running
    return [pref[r] - pref[l] for l, r in queries]


def _load_candidate(program_path: str):
    path = Path(program_path).resolve()
    spec = importlib.util.spec_from_file_location("hello_py_candidate", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "solve"):
        raise RuntimeError("candidate module must define solve(values, queries)")
    return mod


def evaluate(program_path: str) -> dict:
    """Standard Brachis PythonEvaluator entrypoint."""
    t_load0 = time.perf_counter()
    mod = _load_candidate(program_path)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    # Edge cases (empty array, singleton, empty range).
    edge_cases = [
        ([], [(0, 0)]),
        ([42], [(0, 0), (0, 1), (1, 1)]),
        ([3, -5, 7, 11], [(0, 4), (1, 3), (2, 2)]),
    ]
    for vals, qs in edge_cases:
        expected = _reference_solve(vals, qs)
        got = mod.solve(list(vals), list(qs))
        if got != expected:
            return {
                "combined_score": 0.0,
                "error": f"edge case mismatch: expected {expected}, got {got}",
            }

    instances = _build_instances()
    per_instance_cost_ms: dict[str, float] = {}
    instance_features: dict[str, list[float]] = {}
    total_solve_ms = 0.0

    for name, vals, qs in instances:
        expected = _reference_solve(vals, qs)
        t0 = time.perf_counter()
        got = mod.solve(vals, qs)
        elapsed_ms = max((time.perf_counter() - t0) * 1000.0, 1e-4)
        if got != expected:
            return {
                "combined_score": 0.0,
                "error": f"oracle mismatch on {name}",
            }
        per_instance_cost_ms[name] = round(elapsed_ms, 4)
        avg_span = sum(r - l for l, r in qs) / max(len(qs), 1)
        instance_features[name] = [float(len(vals)), float(len(qs)), float(avg_span)]
        total_solve_ms += elapsed_ms

    # Optional replay of auto-latched CEGIS smoke cases if exported by the engine.
    cegis_file = os.environ.get("BRACHIS_CEGIS_CASES_FILE")
    if cegis_file and Path(cegis_file).is_file():
        for raw_line in Path(cegis_file).read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            lines = [ln.strip() for ln in rec.get("input_utf8", "").splitlines() if ln.strip()]
            if not lines:
                continue
            vals = [int(tok) for tok in lines[0].split()]
            qs = []
            for ln in lines[1:]:
                parts = ln.split()
                if len(parts) >= 2:
                    l, r = int(parts[0]), int(parts[1])
                    l = max(0, min(l, len(vals)))
                    r = max(l, min(r, len(vals)))
                    qs.append((l, r))
            if mod.solve(vals, qs) != _reference_solve(vals, qs):
                return {"combined_score": 0.0, "error": "latched CEGIS smoke case failed"}

    combined_score = 1000.0 / max(total_solve_ms, 0.05)
    return {
        "combined_score": round(combined_score, 4),
        "runtime_ms": round(total_solve_ms, 4),
        "compile_tax_ms": round(load_ms, 4),
        "per_instance_cost_ms": per_instance_cost_ms,
        "instance_features": instance_features,
        "instance_feature_names": ["n_values", "n_queries", "avg_span"],
        "phase_breakdown_ms": {
            "load_ms": round(load_ms, 4),
            "solve_ms": round(total_solve_ms, 4),
        },
    }


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("solution.py"))
    print(json.dumps(evaluate(target), indent=2))
