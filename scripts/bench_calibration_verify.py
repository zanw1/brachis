#!/usr/bin/env python3
"""Independent reference math & JSON summary validator for M1 statistical calibration.

Checks acceptance criteria emitted by the Rust verification harness:
  (a) Monte Carlo 1,000-trial null FPR:
      - FixedSampleWelch in [0.03, 0.07]
      - MannWhitneyU in [0.03, 0.07]
      - InfoClockEProcess <= 0.05
  (b) MultivariateTpe + CmaEs vs Random Search (100 trials each):
      - Rosenbrock, Rastrigin, mixed discrete-threshold
  (c) Mock-backed Autonomous runs across openevolve, shinka, gepa, adaevolve, hybrid
  (d) Sandbox escape/timeout/grandchild zombie & 1,000-write WAL/JSONL replay hash equality
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def rosenbrock(x: list[float]) -> float:
    return sum(100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1.0 - x[i]) ** 2 for i in range(len(x) - 1))


def rastrigin(x: list[float]) -> float:
    return 10.0 * len(x) + sum(xi * xi - 10.0 * math.cos(2.0 * math.pi * xi) for xi in x)


def mixed_discrete_threshold(mode: str, threshold: int, gain: float, bias: float) -> float:
    """Mixed categorical + integer threshold + log-scale float objective (minimize)."""
    if mode == "fast":
        branch_penalty = 0.0 if 14 <= threshold <= 18 else 0.5 * abs(threshold - 16)
        return branch_penalty + (math.log10(gain) - (-1.0)) ** 2 + (bias - 0.25) ** 2
    if mode == "balanced":
        branch_penalty = 2.0 + 0.3 * abs(threshold - 10)
        return branch_penalty + (math.log10(gain) - 0.0) ** 2 + bias * bias
    return 5.0 + 0.2 * abs(threshold - 24) + (math.log10(gain) - 1.0) ** 2 + (bias + 0.5) ** 2


def validate_calibration_report(path: Path) -> list[str]:
    """Validate JSON metrics emitted by the Rust calibration harness."""
    data = json.loads(path.read_text(encoding="utf-8"))
    failures: list[str] = []

    null_fpr = data.get("null_fpr", {})
    welch = float(null_fpr.get("fixed_sample_welch", float("nan")))
    mwu = float(null_fpr.get("mann_whitney_u", float("nan")))
    eproc = float(null_fpr.get("info_clock_e_process", float("nan")))
    if not (0.03 <= welch <= 0.07):
        failures.append(f"FixedSampleWelch FPR out of [0.03, 0.07]: {welch}")
    if not (0.03 <= mwu <= 0.07):
        failures.append(f"MannWhitneyU FPR out of [0.03, 0.07]: {mwu}")
    if not (0.0 <= eproc <= 0.05):
        failures.append(f"InfoClockEProcess FPR > 0.05: {eproc}")

    tuner = data.get("tuner_vs_random", {})
    for fn_name in ("rosenbrock", "rastrigin", "mixed_discrete_threshold"):
        row = tuner.get(fn_name)
        if not row:
            failures.append(f"missing tuner benchmark: {fn_name}")
            continue
        tuner_med = float(row["tuner_median_best"])
        rand_med = float(row["random_median_best"])
        if not (tuner_med < rand_med):
            failures.append(f"{fn_name}: expected tuner median ({tuner_med}) < random median ({rand_med})")

    presets = data.get("autonomous_presets", {})
    for preset in ("openevolve", "shinka", "gepa", "ada_evolve", "hybrid"):
        row = presets.get(preset)
        if not row:
            failures.append(f"missing preset run: {preset}")
            continue
        if not row.get("monotonic_best", False):
            failures.append(f"{preset}: best score was not monotonic")
        if not row.get("noise_rejected", False):
            failures.append(f"{preset}: noisy/regressing candidate was not rejected")

    infra = data.get("infra_stress", {})
    for key in ("timeout_zero_zombies", "wal_jsonl_replay_hash_equal", "hash_chain_valid"):
        if not infra.get(key, False):
            failures.append(f"infra check failed: {key}")

    return failures


def self_check() -> int:
    assert abs(rosenbrock([1.0, 1.0, 1.0])) < 1e-12
    assert abs(rastrigin([0.0, 0.0, 0.0])) < 1e-12
    assert abs(mixed_discrete_threshold("fast", 16, 0.1, 0.25)) < 1e-12
    assert mixed_discrete_threshold("balanced", 16, 0.1, 0.25) > 2.0
    print(json.dumps({"self_check": "ok"}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", type=Path, default=None, help="Path to Rust harness JSON report")
    parser.add_argument("--self-test", action="store_true", help="Run objective sanity checks")
    args = parser.parse_args()

    if args.self_test:
        return self_check()
    if args.validate:
        failures = validate_calibration_report(args.validate)
        if failures:
            print(json.dumps({"ok": False, "failures": failures}, indent=2))
            return 1
        print(json.dumps({"ok": True, "failures": []}, indent=2))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
