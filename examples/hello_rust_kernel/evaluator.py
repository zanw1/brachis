"""Brachis evaluator for examples/hello_rust_kernel.

Compiles candidate Rust source via `rustc -O`, verifies exact oracle output against a
reference implementation, and measures steady per-instance execution latency.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _reference_kernel(masks: list[int], stride: int) -> int:
    mask64 = (1 << 64) - 1
    low_mask = (1 << 5) - 1
    inv_stride = (~stride) & mask64
    acc = 0
    for x in masks:
        scaled = (x * 2) & mask64
        cleaned = x & inv_stride
        folded = (scaled & low_mask) ^ (cleaned % 4)
        acc = (acc + folded) & mask64
    return acc


def _build_instances() -> list[tuple[str, int, list[int]]]:
    specs = [
        ("small_a", 4000, 17, 11),
        ("small_b", 8000, 31, 12),
        ("medium_a", 16000, 63, 21),
        ("medium_b", 24000, 127, 22),
    ]
    out = []
    for name, n, stride, seed in specs:
        rng = random.Random(seed)
        masks = [rng.getrandbits(48) for _ in range(n)]
        out.append((name, stride, masks))
    return out


def evaluate(program_path: str) -> dict:
    """Compiles and benchmarks `kernel.rs`."""
    if shutil.which("rustc") is None:
        return {"combined_score": 0.0, "error": "rustc not found in PATH"}
    src = Path(program_path).resolve()
    with tempfile.TemporaryDirectory(prefix="brachis-rust-kernel-") as td:
        bin_path = Path(td) / "kernel_bin"
        t_c0 = time.perf_counter()
        comp = subprocess.run(
            ["rustc", "-O", str(src), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        compile_ms = (time.perf_counter() - t_c0) * 1000.0
        if comp.returncode != 0:
            return {
                "combined_score": 0.0,
                "error": f"rustc compile failed: {comp.stderr[:300]}",
            }

        per_instance_cost_ms: dict[str, float] = {}
        instance_features: dict[str, list[float]] = {}
        total_ms = 0.0
        for name, stride, masks in _build_instances():
            expected = str(_reference_kernel(masks, stride))
            payload = f"{stride} " + " ".join(str(v) for v in masks) + "\n"
            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(bin_path)],
                input=payload,
                capture_output=True,
                text=True,
                timeout=10,
            )
            elapsed_ms = max((time.perf_counter() - t0) * 1000.0, 1e-4)
            if proc.returncode != 0 or proc.stdout.strip() != expected:
                return {
                    "combined_score": 0.0,
                    "error": f"oracle mismatch on {name}: expected {expected}, got {proc.stdout.strip()!r}",
                }
            per_instance_cost_ms[name] = round(elapsed_ms, 4)
            instance_features[name] = [float(len(masks)), float(stride)]
            total_ms += elapsed_ms

    return {
        "combined_score": round(1000.0 / max(total_ms, 0.05), 4),
        "runtime_ms": round(total_ms, 4),
        "compile_tax_ms": round(compile_ms, 4),
        "per_instance_cost_ms": per_instance_cost_ms,
        "instance_features": instance_features,
        "instance_feature_names": ["n_masks", "stride"],
    }


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("kernel.rs"))
    print(json.dumps(evaluate(target), indent=2))
