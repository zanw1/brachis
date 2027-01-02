"""Brachis evaluator for examples/hello_cpp_cuda_kernel.

Compiles `kernel.cpp` with c++/clang++/g++ (or checks `kernel.cu` via nvcc when available)
and verifies exact 64-bit oracle parity across deterministic workloads.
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


def _reference_cpu(masks: list[int], stride: int) -> int:
    mask64 = (1 << 64) - 1
    low_mask = (1 << 6) - 1
    acc = 0
    for i, base in enumerate(masks):
        for _ in range(4):
            step = ((base * 2) & mask64) ^ ((i + stride) % 4)
            acc = (acc + (step & low_mask)) & mask64
    return acc


def _build_instances() -> list[tuple[str, int, list[int]]]:
    specs = [
        ("small_a", 4000, 3, 71),
        ("small_b", 8000, 5, 72),
        ("medium_a", 16000, 7, 81),
        ("medium_b", 24000, 11, 82),
    ]
    out = []
    for name, n, stride, seed in specs:
        rng = random.Random(seed)
        out.append((name, stride, [rng.getrandbits(48) for _ in range(n)]))
    return out


def _find_cpp_compiler() -> str | None:
    for cand in ("c++", "clang++", "g++"):
        if shutil.which(cand):
            return cand
    return None


def evaluate(program_path: str) -> dict:
    """Evaluates C++ host kernel (or static-checks CUDA kernel when nvcc is absent)."""
    src = Path(program_path).resolve()
    if src.suffix.lower() == ".cu":
        if shutil.which("nvcc") is None:
            text = src.read_text(encoding="utf-8")
            ok = "__global__" in text and "bitmask_reduce_kernel" in text
            return {
                "combined_score": 1.0 if ok else 0.0,
                "runtime_ms": 1.0,
                "note": "nvcc unavailable; validated CUDA kernel structure (use brachis_synthesize action=eqsat_fuse for lifting)",
            }

    compiler = _find_cpp_compiler()
    if compiler is None:
        return {"combined_score": 0.0, "error": "no C++ compiler (c++/clang++/g++) found"}

    with tempfile.TemporaryDirectory(prefix="brachis-cpp-kernel-") as td:
        bin_path = Path(td) / "kernel_cpp_bin"
        t_c0 = time.perf_counter()
        comp = subprocess.run(
            [compiler, "-O2", "-std=c++17", str(src), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        compile_ms = (time.perf_counter() - t_c0) * 1000.0
        if comp.returncode != 0:
            return {
                "combined_score": 0.0,
                "error": f"{compiler} compile failed: {comp.stderr[:300]}",
            }

        per_instance_cost_ms: dict[str, float] = {}
        instance_features: dict[str, list[float]] = {}
        total_ms = 0.0
        for name, stride, masks in _build_instances():
            expected = str(_reference_cpu(masks, stride))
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
    target = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("kernel.cpp"))
    print(json.dumps(evaluate(target), indent=2))
