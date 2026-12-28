#!/usr/bin/env python3
"""Generate deterministic golden test vectors for evolve-rs parity testing.

Loads dependency-free upstream modules directly from references/* whenever
possible (code_utils, lexicase, adaptation, search_scorer, gepa_utils, scope,
hard_stops) and faithfully reimplements the remaining pure math (ShinkaEvolve
parents/AsymmetricUCB/ThompsonSampler/bandit_state, GEPA state/merge,
MCTS-AHD, EoH, AlgoTune, OpenEvolve MAP-Elites/migration) with strict JSON
output (no bare NaN/Infinity tokens).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import re
import sys
import types
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
REFS = REPO_ROOT / "references"
OUT_PATH = REPO_ROOT / "tests" / "parity" / "golden_vectors.json"


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stub_openevolve_config() -> None:
    if "openevolve" in sys.modules:
        return
    pkg = types.ModuleType("openevolve")
    cfg = types.ModuleType("openevolve.config")

    @dataclass
    class LexicaseSelectionConfig:
        cases: list[Any]
        epsilon_mode: str = "mad"
        epsilon: Any = 0.0
        seed: int | None = None

    cfg.LexicaseSelectionConfig = LexicaseSelectionConfig
    pkg.config = cfg
    sys.modules["openevolve"] = pkg
    sys.modules["openevolve.config"] = cfg


def _encode_strict(obj: Any) -> Any:
    """Convert non-finite floats into strict string markers for JSON vectors."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {k: _encode_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_strict(v) for v in obj]
    return obj


def _is_neg_inf(x: float) -> bool:
    return math.isinf(x) and x < 0.0


def _logsumexp_pair(x: float, y: float) -> float:
    if _is_neg_inf(x) and _is_neg_inf(y):
        return -math.inf
    if _is_neg_inf(x):
        return y
    if _is_neg_inf(y):
        return x
    m = max(x, y)
    return m + math.log(math.exp(x - m) + math.exp(y - m))


def _logexpm1(z: float) -> float:
    if z > 50.0:
        return z
    if z <= 0.0:
        return -math.inf if z == 0.0 else math.nan
    return math.log(math.expm1(z))


def _median_py(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return s[mid - 1] / 2.0 + s[mid] / 2.0


def _percentile_linear(values: list[float], pct: float) -> float:
    """Matches numpy.percentile(values, pct, method='linear')."""
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (pct / 100.0) * (len(s) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


# ---------------------------------------------------------------------------
# 1. OpenEvolve Vectors
# ---------------------------------------------------------------------------

def gen_openevolve() -> dict[str, Any]:
    _stub_openevolve_config()
    code_utils = _load_module(
        "oe_code_utils", REFS / "openevolve/openevolve/utils/code_utils.py"
    )
    lex_mod = _load_module(
        "oe_lexicase", REFS / "openevolve/openevolve/lexicase.py"
    )
    metrics_mod = _load_module(
        "oe_metrics_utils", REFS / "openevolve/openevolve/utils/metrics_utils.py"
    )

    # 1a. EVOLVE-BLOCK parse + enforce
    orig_py = (
        "def header():\n"
        "    return 1\n"
        "# EVOLVE-BLOCK-START\n"
        "def solve(x):\n"
        "    return x + 1\n"
        "# EVOLVE-BLOCK-END\n"
        "def footer():\n"
        "    return 2\n"
    )
    proposed_py = (
        "def header():\n"
        "    return 999  # illegal edit outside block\n"
        "# EVOLVE-BLOCK-START\n"
        "def solve(x):\n"
        "    return x * 2\n"
        "# EVOLVE-BLOCK-END\n"
        "def footer():\n"
        "    return -1  # illegal edit outside block\n"
    )
    parsed_blocks = [
        {"start_line": s, "end_line": e, "content": c}
        for s, e, c in code_utils.parse_evolve_blocks(orig_py)
    ]
    enforced_py = code_utils.enforce_evolve_blocks(orig_py, proposed_py)
    assert "return 1" in enforced_py and "return 2" in enforced_py
    assert "return x * 2" in enforced_py and "999" not in enforced_py

    orig_rust = (
        "// fixed top\n"
        "// EVOLVE-BLOCK-START\n"
        "let a = 1;\n"
        "// EVOLVE-BLOCK-END\n"
        "// middle\n"
        "/* EVOLVE-BLOCK-START */\n"
        "let b = 2;\n"
        "/* EVOLVE-BLOCK-END */\n"
        "// fixed bottom\n"
    )
    proposed_rust = (
        "// mutated top\n"
        "// EVOLVE-BLOCK-START\n"
        "let a = 10;\n"
        "// EVOLVE-BLOCK-END\n"
        "// mutated middle\n"
        "/* EVOLVE-BLOCK-START */\n"
        "let b = 20;\n"
        "/* EVOLVE-BLOCK-END */\n"
        "// mutated bottom\n"
    )
    enforced_rust = code_utils.enforce_evolve_blocks(orig_rust, proposed_rust)
    assert "// fixed top" in enforced_rust and "// middle" in enforced_rust
    assert "let a = 10;" in enforced_rust and "let b = 20;" in enforced_rust

    missing_block_error = False
    try:
        code_utils.enforce_evolve_blocks(orig_py, "def solve(x): return 0\n")
    except ValueError:
        missing_block_error = True
    assert missing_block_error

    no_block_unchanged = code_utils.enforce_evolve_blocks("x = 1\n", "x = 2\n")
    assert no_block_unchanged == "x = 2\n"

    # 1b. SEARCH/REPLACE diffs
    diff_src = "def f(x):\n    y = x + 1  \n    # =====\n    return y\n"
    diff_text = (
        "<<<<<<< SEARCH\n"
        "    y = x + 1\n"
        "    # =====\n"
        "=======\n"
        "    y = x * 3\n"
        "    # =====\n"
        ">>>>>>> REPLACE\n"
    )
    extracted = [list(b) for b in code_utils.extract_diffs(diff_text)]
    applied_code, applied_count = code_utils.apply_diff_blocks(diff_src, extracted)
    assert applied_count == 1 and "y = x * 3" in applied_code and "# =====" in applied_code

    malformed_diff = "<<<<<<< SEARCH\na\n=======\nb\n=======\nc\n>>>>>>> REPLACE\n"
    malformed_raised = False
    try:
        code_utils.extract_diffs(malformed_diff)
    except ValueError:
        malformed_raised = True
    assert malformed_raised

    unmatched_diff = "<<<<<<< SEARCH\na\n=======\nb\n"
    unmatched_raised = False
    try:
        code_utils.extract_diffs(unmatched_diff)
    except ValueError:
        unmatched_raised = True
    assert unmatched_raised

    # 1c. MAP-Elites binning (minmax, percentile, zscore-fallback vs zscore-spec)
    def auto_bins(cfg_bins: int, archive_size: int, dims: int) -> int:
        if dims <= 0:
            return max(1, cfg_bins)
        return max(cfg_bins, int(pow(archive_size, 1.0 / dims) + 0.99))

    history = [10.0, 20.0, 20.0, 40.0, 50.0]
    min_v, max_v = min(history), max(history)
    mean_v = sum(history) / len(history)
    std_v = math.sqrt(sum((x - mean_v) ** 2 for x in history) / len(history))

    def scale_and_bin(val: float, method: str, num_bins: int) -> dict[str, Any]:
        if not math.isfinite(val):
            scaled = 1.0 if val == math.inf else 0.0
        elif method == "minmax":
            scaled = 0.5 if max_v == min_v else min(1.0, max(0.0, (val - min_v) / (max_v - min_v)))
        elif method == "percentile":
            scaled = sum(1 for x in history if x <= val) / len(history)
        elif method == "zscore_evolve_rs":
            if std_v == 0.0:
                scaled = 0.5
            else:
                z = (val - mean_v) / std_v
                scaled = min(1.0, max(0.0, (z + 3.0) / 6.0))
        else:
            raise ValueError(method)
        b = max(0, min(num_bins - 1, int(scaled * num_bins)))
        return {"value": _encode_strict(val), "scaled": scaled, "bin": b}

    bin_inputs = [10.0, 20.0, 30.0, 40.0, 50.0, 100.0, -5.0, math.inf, -math.inf, math.nan]
    map_elites = {
        "auto_bins_cases": [
            {"feature_bins": 5, "archive_size": 100, "dims": 2, "resolved": auto_bins(5, 100, 2)},
            {"feature_bins": 10, "archive_size": 120, "dims": 2, "resolved": auto_bins(10, 120, 2)},
            {"feature_bins": 10, "archive_size": 100, "dims": 3, "resolved": auto_bins(10, 100, 3)},
        ],
        "history": history,
        "num_bins": 10,
        "minmax_degenerate_same_min_max": {"scaled": 0.5, "bin": 5},
        "minmax": [scale_and_bin(v, "minmax", 10) for v in bin_inputs],
        "percentile": [scale_and_bin(v, "percentile", 10) for v in bin_inputs],
        "zscore_upstream_oe_fallback_is_minmax": [scale_and_bin(v, "minmax", 10) for v in bin_inputs],
        "zscore_evolve_rs_spec": {
            "mean": mean_v,
            "population_std": std_v,
            "mapping": "clamp(((v - mean) / std + 3.0) / 6.0, 0.0, 1.0)",
            "results": [scale_and_bin(v, "zscore_evolve_rs", 10) for v in bin_inputs],
        },
        "cell_key_example": "3-7-0",
    }

    # 1d. Fitness ranking & failed evaluation checks
    fitness_cases = [
        {"name": "normal_combined", "metrics": {"combined_score": 0.8, "complexity": 99.0}, "feature_dims": ["complexity"]},
        {"name": "negative_valid", "metrics": {"combined_score": -5.0}, "feature_dims": []},
        {"name": "bool_combined_false", "metrics": {"combined_score": False, "error": "timeout"}, "feature_dims": []},
        {"name": "nan_combined", "metrics": {"combined_score": math.nan}, "feature_dims": []},
        {"name": "error_zero_only", "metrics": {"error": 0.0}, "feature_dims": []},
        {"name": "error_zero_with_score", "metrics": {"score": 1.5, "error": 0.0}, "feature_dims": []},
        {"name": "exclude_feature_dim", "metrics": {"acc": 0.9, "loss_inv": 0.7, "complexity": 100.0}, "feature_dims": ["complexity"]},
        {"name": "timeout_true", "metrics": {"combined_score": 1.0, "timeout": True}, "feature_dims": []},
        {"name": "stage1_failed_zero", "metrics": {"combined_score": 0.5, "stage1_passed": 0.0}, "feature_dims": []},
    ]
    fitness_results = []
    for case in fitness_cases:
        m = case["metrics"]
        dims = case["feature_dims"]
        fit = metrics_mod.get_fitness_score(m, dims)
        failed = metrics_mod.is_failed_evaluation(m)
        valid_flag = 0 if (not m or failed or not math.isfinite(fit)) else 1
        fitness_results.append({
            "name": case["name"],
            "metrics": _encode_strict(m),
            "feature_dims": dims,
            "is_failed": failed,
            "fitness": _encode_strict(fit),
            "rank_key": [valid_flag, _encode_strict(fit)],
        })

    # 1e. Snapshot batch migration (ring topology, migrant exclusion, duplicate-code skip)
    islands_snapshot = [
        [
            {"id": "i0_a", "code": "c_best0", "rank": [1, 10.0], "migrant": False},
            {"id": "i0_b", "code": "c_mid0", "rank": [1, 5.0], "migrant": False},
            {"id": "i0_m", "code": "c_mig_old", "rank": [1, 99.0], "migrant": True},
        ],
        [
            {"id": "i1_a", "code": "c_best0", "rank": [1, 10.0], "migrant": False},  # dup code with i0_a
            {"id": "i1_b", "code": "c_only1", "rank": [1, 7.0], "migrant": False},
        ],
        [
            {"id": "i2_a", "code": "c_fail2", "rank": [0, 0.0], "migrant": False},
            {"id": "i2_b", "code": "c_neg2", "rank": [1, -2.0], "migrant": False},
        ],
    ]
    num_islands = len(islands_snapshot)
    migration_rate = 0.5
    planned = []
    for idx, isl in enumerate(islands_snapshot):
        eligible = [p for p in isl if not p["migrant"]]
        eligible.sort(key=lambda p: (p["rank"][0], p["rank"][1]), reverse=True)
        k = max(1, int(len(eligible) * migration_rate))
        targets = [(idx + 1) % num_islands, (idx - 1) % num_islands]
        for prog in eligible[:k]:
            for tgt in targets:
                planned.append({"program_id": prog["id"], "code": prog["code"], "from": idx, "to": tgt})

    target_codes = [{p["code"] for p in isl} for isl in islands_snapshot]
    applied_moves = []
    for mv in planned:
        if mv["code"] in target_codes[mv["to"]]:
            applied_moves.append({**mv, "applied": False, "skip_reason": "duplicate_code"})
        else:
            target_codes[mv["to"]].add(mv["code"])
            applied_moves.append({**mv, "applied": True, "migrant_flag_set": True})

    migration_batch = {
        "num_islands": num_islands,
        "migration_rate": migration_rate,
        "snapshot_islands": islands_snapshot,
        "planned_moves": planned,
        "applied_moves": applied_moves,
    }

    # 1f. Epsilon-Lexicase (MAD, fixed, large-int exact Fraction, overflow-safe median)
    @dataclass
    class _Case:
        metric: str
        direction: str

    def _run_lex(cases_spec, mode, eps, seed, cands):
        cfg = lex_mod.LexicaseSelectionConfig(
            cases=[_Case(m, d) for m, d in cases_spec],
            epsilon_mode=mode,
            epsilon=eps,
            seed=seed,
        )
        sel = lex_mod.EpsilonLexicaseSelector(cfg)
        picks = [sel.select(cands) for _ in range(5)]
        return picks

    lex_cands = {
        "c_a": {"err1": 1.0, "acc2": 0.90},
        "c_b": {"err1": 1.2, "acc2": 0.95},
        "c_c": {"err1": 5.0, "acc2": 0.40},
        "c_d": {"err1": True, "acc2": math.nan},
    }
    lex_large_int_cands = {
        "p_best": {"big": 2**53},
        "p_worse": {"big": 2**53 + 4},
        "p_edge": {"big": 2**53 + 3},
    }
    lex_mad_exact = {
        "errors_min": [1.0, 1.2, 5.0],
        "best": 1.0,
        "median": _median_py([1.0, 1.2, 5.0]),
        "mad": _median_py([abs(x - 1.2) for x in [1.0, 1.2, 5.0]]),
        "threshold": 1.0 + _median_py([abs(x - 1.2) for x in [1.0, 1.2, 5.0]]),
    }
    lex_overflow_median = lex_mod._median([1e308, 1e308])
    assert math.isfinite(lex_overflow_median) and lex_overflow_median == 1e308
    # Verify exact large int epsilon distinguishes 2**53+3 from 2**53+4
    large_picks = _run_lex([("big", "min")], "fixed", 3, 7, lex_large_int_cands)
    assert all(p in ("p_best", "p_edge") for p in large_picks)

    lexicase = {
        "mad_example": lex_mad_exact,
        "overflow_safe_median": {"inputs": [1e308, 1e308], "median": lex_overflow_median},
        "mad_picks_seed42": {
            "cases": [["err1", "min"], ["acc2", "max"]],
            "candidates": _encode_strict(lex_cands),
            "seed": 42,
            "picks": _run_lex([("err1", "min"), ("acc2", "max")], "mad", 0.0, 42, lex_cands),
        },
        "fixed_picks_seed42": {
            "cases": [["err1", "min"], ["acc2", "max"]],
            "epsilon": 0.25,
            "seed": 42,
            "picks": _run_lex([("err1", "min"), ("acc2", "max")], "fixed", 0.25, 42, lex_cands),
        },
        "large_int_exact_picks": {
            "cases": [["big", "min"]],
            "epsilon": 3,
            "candidates": lex_large_int_cands,
            "seed": 7,
            "picks": large_picks,
        },
    }

    return {
        "evolve_blocks": {
            "python_original": orig_py,
            "python_proposed": proposed_py,
            "python_parsed": parsed_blocks,
            "python_enforced": enforced_py,
            "rust_multi_original": orig_rust,
            "rust_multi_proposed": proposed_rust,
            "rust_multi_enforced": enforced_rust,
            "missing_block_raises": missing_block_error,
            "no_block_unchanged": no_block_unchanged,
        },
        "search_replace": {
            "original": diff_src,
            "diff_text": diff_text,
            "extracted_blocks": extracted,
            "applied_code": applied_code,
            "applied_count": applied_count,
            "malformed_raises": malformed_raised,
            "unmatched_raises": unmatched_raised,
        },
        "map_elites_binning": map_elites,
        "fitness_ranking": fitness_results,
        "migration_batch": migration_batch,
        "epsilon_lexicase": lexicase,
    }


# ---------------------------------------------------------------------------
# 2. ShinkaEvolve Vectors
# ---------------------------------------------------------------------------

def gen_shinkaevolve() -> dict[str, Any]:
    # 2a. PowerLaw probabilities
    def powerlaw_probs(n: int, alpha: float) -> list[float]:
        w = [(i + 1) ** (-alpha) for i in range(n)]
        s = sum(w)
        if s == 0.0:
            return [1.0 / n] * n
        return [x / s for x in w]

    power_law = [
        {"n": 5, "alpha": a, "probs": powerlaw_probs(5, a)}
        for a in (0.0, 1.0, 2.0, -1.0)
    ]

    # 2b. Sigmoid-MAD x inverse offspring weighting
    def sigmoid_mad_case(items: list[dict[str, Any]], lam: float) -> dict[str, Any]:
        scores = [x["score"] for x in items]
        alpha0 = _median_py(scores)
        mad = _median_py([abs(s - alpha0) for s in scores])
        scale = max(mad, 1e-6)
        weights = []
        for x in items:
            nd = (x["score"] - alpha0) / scale
            si = _stable_sigmoid(lam * nd)
            hi = 1.0 / (1.0 + x["children"])
            weights.append(si * hi)
        ws = sum(weights)
        probs = [w / ws for w in weights] if ws > 0 else [1.0 / len(items)] * len(items)
        return {
            "lambda": lam,
            "items": items,
            "alpha_0": alpha0,
            "mad": mad,
            "scale_factor": scale,
            "weights": weights,
            "probs": probs,
        }

    sigmoid_mad_weighted = [
        sigmoid_mad_case(
            [
                {"id": "p0", "score": 1.0, "children": 0},
                {"id": "p1", "score": 2.0, "children": 3},
                {"id": "p2", "score": 3.0, "children": 1},
                {"id": "p3", "score": 10.0, "children": 0},
            ],
            lam=1.0,
        ),
        sigmoid_mad_case(
            [
                {"id": "t0", "score": 5.0, "children": 0},
                {"id": "t1", "score": 5.0, "children": 1},
                {"id": "t2", "score": 5.0, "children": 4},
            ],
            lam=2.0,
        ),
        {
            "extreme_sigmoid_checks": [
                {"x": 1000.0, "value": _stable_sigmoid(1000.0)},
                {"x": -1000.0, "value": _stable_sigmoid(-1000.0)},
                {"x": 0.0, "value": _stable_sigmoid(0.0)},
            ]
        },
    ]

    # 2c. AsymmetricUCB exact simulation (matches shinka/llm/prioritization.py)
    class RefAsymUCB:
        def __init__(
            self,
            arm_names: list[str],
            c: float = 1.0,
            epsilon: float = 0.2,
            auto_decay: float | None = 0.95,
            shift_by_baseline: bool = True,
            shift_by_parent: bool = True,
            adaptive_scale: bool = True,
            asymmetric_scaling: bool = True,
            exponential_base: float | None = 1.0,
            cost_aware_coef: float = 0.0,
            cost_exploration_coef: float = 0.1,
            cost_power: float = 1.0,
            cost_ref_percentile: float = 50.0,
            failure_memory: float = 10.0,
        ) -> None:
            self.arm_names = arm_names
            self.n_arms = len(arm_names)
            self.c = c
            self.epsilon = epsilon
            self.auto_decay = auto_decay
            self.shift_by_baseline = shift_by_baseline
            self.shift_by_parent = shift_by_parent
            self.adaptive_scale = adaptive_scale
            self.asymmetric_scaling = asymmetric_scaling
            self.exponential_base = exponential_base
            self.use_exp = exponential_base is not None and asymmetric_scaling
            self.cost_w = cost_aware_coef
            self.cost_c = cost_exploration_coef
            self.cost_power = cost_power
            self.cost_pct = cost_ref_percentile
            self.failure_memory = failure_memory
            self.baseline = 0.0
            self.n_submitted = [0.0] * self.n_arms
            self.n_completed = [0.0] * self.n_arms
            self.s = [-math.inf if self.use_exp else 0.0] * self.n_arms
            self.divs = [0.0] * self.n_arms
            self.obs_max = -math.inf if self.use_exp else (0.0 if asymmetric_scaling else -math.inf)
            self.obs_min = -math.inf if self.use_exp else (0.0 if asymmetric_scaling else math.inf)
            self.n_costs = [0.0] * self.n_arms
            self.total_costs = [0.0] * self.n_arms
            self.min_cost = math.inf
            self.max_cost = -math.inf
            self.recent_delivered = [0.0] * self.n_arms
            self.recent_failed = [0.0] * self.n_arms
            self.n_failed = [0.0] * self.n_arms

        @property
        def n(self) -> list[float]:
            return [max(a, b) for a, b in zip(self.n_submitted, self.n_completed)]

        def update_submitted(self, i: int) -> None:
            self.n_submitted[i] += 1.0

        def _record_outcome(self, i: int, delivered: bool) -> None:
            if self.failure_memory == 0.0:
                return
            keep = 1.0 - 1.0 / self.failure_memory
            self.recent_delivered[i] *= keep
            self.recent_failed[i] *= keep
            if delivered:
                self.recent_delivered[i] += 1.0
            else:
                self.recent_failed[i] += 1.0

        def update_delivered(self, i: int) -> None:
            self._record_outcome(i, True)

        def update_failed(self, i: int, cost: float = 0.0) -> None:
            self.n_failed[i] += 1.0
            self._record_outcome(i, False)
            if math.isfinite(cost):
                self.total_costs[i] += cost

        def update_cost(self, i: int, cost: float) -> None:
            if not math.isfinite(cost):
                return
            self.total_costs[i] += cost
            self.n_costs[i] += 1.0
            self.max_cost = max(self.max_cost, cost)
            self.min_cost = min(self.min_cost, cost)

        def update(self, i: int, reward: float | None, parent_baseline: float | None = None) -> tuple[float, float]:
            is_real = reward is not None and math.isfinite(reward)
            r_raw = float(reward) if is_real else (-math.inf if self.use_exp else 0.0)
            pb = self.baseline if (parent_baseline is not None and not math.isfinite(parent_baseline)) else parent_baseline
            if self.shift_by_parent and self.shift_by_baseline:
                b = self.baseline if pb is None else max(pb, self.baseline)
            elif self.shift_by_baseline:
                b = self.baseline
            elif not self.shift_by_parent:
                b = 0.0
            else:
                b = pb
            assert b is not None
            r = r_raw - b
            if self.asymmetric_scaling:
                r = max(r, 0.0)
            self.divs[i] += 1.0
            self.n_completed[i] += 1.0
            if self.use_exp and self.asymmetric_scaling:
                z = r * float(self.exponential_base)
                contrib = _logexpm1(z) if self.shift_by_baseline else z
                self.s[i] = _logsumexp_pair(self.s[i], contrib)
                if self.adaptive_scale and is_real and contrib > self.obs_max:
                    self.obs_max = contrib
            else:
                self.s[i] += r
                if self.adaptive_scale and is_real:
                    if r > self.obs_max:
                        self.obs_max = r
                    if r < self.obs_min:
                        self.obs_min = r
            if self.auto_decay is not None:
                self.decay(self.auto_decay)
            return r, b

        def mean(self) -> list[float]:
            out = []
            for s_i, d_i in zip(self.s, self.divs):
                denom = max(d_i, 1e-7)
                out.append(s_i - math.log(denom) if self.use_exp else s_i / denom)
            return out

        def _shrink_log(self, val: float, factor: float) -> float:
            if _is_neg_inf(val):
                return -math.inf
            om = 1.0 - factor
            log1p_term = (
                val + math.log(om + math.exp(-val))
                if val > 0.0
                else math.log1p(om * math.exp(val))
            )
            return val + math.log(factor) - log1p_term

        def decay(self, factor: float) -> None:
            self.divs = [d * factor for d in self.divs]
            if self.use_exp and self.asymmetric_scaling:
                self.s = [self._shrink_log(v, factor) for v in self.s]
                if self.adaptive_scale and math.isfinite(self.obs_max):
                    mmax = max(self.mean())
                    self.obs_max = max(self._shrink_log(self.obs_max, factor), mmax)
            else:
                self.s = [v * factor for v in self.s]
                if self.adaptive_scale and math.isfinite(self.obs_min) and math.isfinite(self.obs_max) and self.obs_max > self.obs_min:
                    ms = self.mean()
                    om = 1.0 - factor
                    self.obs_max = max(self.obs_max * factor + om * max(ms), max(ms))
                    self.obs_min = min(self.obs_min * factor + om * min(ms), min(ms))

        def reliability(self) -> list[float]:
            if self.failure_memory == 0.0:
                return [1.0] * self.n_arms
            out = []
            for d, f in zip(self.recent_delivered, self.recent_failed):
                obs = d + f
                assumed = min(1.0, max(0.0, 1.0 - obs / self.failure_memory))
                deliv = assumed + d
                out.append(deliv / (deliv + f))
            return out

        def _weight_by_reliability(self, probs: list[float]) -> list[float]:
            rel = self.reliability()
            if all(r == 1.0 for r in rel):
                return list(probs)
            best = max(rel)
            relative = [min(r / best, 1.0) for r in rel] if best > 0 else [1.0] * self.n_arms
            kept = [p * rr for p, rr in zip(probs, relative)]
            lost = [p - k for p, k in zip(probs, kept)]
            weighted = list(kept)
            for k in range(self.n_arms):
                if lost[k] <= 0.0:
                    continue
                others = [kept[j] if j != k else 0.0 for j in range(self.n_arms)]
                if sum(others) <= 0.0:
                    others = [relative[j] if j != k else 0.0 for j in range(self.n_arms)]
                os_ = sum(others)
                if os_ > 0.0:
                    for j in range(self.n_arms):
                        weighted[j] += lost[k] * others[j] / os_
                else:
                    weighted[k] += lost[k]
            base_probe = 1.0 / (self.n_arms * (1.0 + self.failure_memory))
            probes = [
                (min(probs[j], base_probe) if probs[j] > 0 else base_probe) * (1.0 - rel[j])
                for j in range(self.n_arms)
            ]
            ps = sum(probes)
            return [weighted[j] * (1.0 - ps) + probes[j] for j in range(self.n_arms)]

        def posterior(self) -> tuple[list[float], list[float] | None]:
            ns = self.n
            if all(x <= 0.0 for x in ns):
                return [1.0 / self.n_arms] * self.n_arms, None
            unseen = [i for i, x in enumerate(ns) if x <= 0.0]
            if unseen:
                p = [0.0] * self.n_arms
                for i in unseen:
                    p[i] = 1.0 / len(unseen)
                return p, None
            t = sum(ns)
            num = 2.0 * math.log(max(t, 2.0))
            means = self.mean()
            if not self.adaptive_scale or not math.isfinite(self.obs_max):
                base = [math.exp(m) if self.use_exp else m for m in means]
            elif self.use_exp and self.asymmetric_scaling:
                base = [math.exp(m - self.obs_max) for m in means]
            else:
                rng = max(self.obs_max - self.obs_min, 1e-9)
                base = [(m - self.obs_min) / rng for m in means]
            scores = [b + self.c * math.sqrt(num / n_i) for b, n_i in zip(base, ns)]
            if self.cost_w > 0.0 and math.isfinite(self.max_cost) and math.isfinite(self.min_cost) and self.max_cost >= self.min_cost:
                n_cost = [max(nc, 1.0) for nc in self.n_costs]
                mean_costs = [tc / nc for tc, nc in zip(self.total_costs, n_cost)]
                cost_range = self.max_cost - self.min_cost
                billed = [mc for mc, nc in zip(mean_costs, self.n_costs) if nc > 0.0]
                cost_ref = max(_percentile_linear(billed, self.cost_pct) if billed else 1e-7, 1e-7)
                ratios = []
                for i in range(self.n_arms):
                    if self.n_costs[i] > 0.0:
                        bonus = self.cost_c * cost_range * math.sqrt(num / n_cost[i])
                        denom = max(mean_costs[i] - bonus, 1e-7)
                    else:
                        denom = max(mean_costs[i], cost_ref)
                    ratios.append(cost_ref / denom)
                rmax = max(max(ratios), 1e-9)
                scaled = [(r / rmax) ** self.cost_power for r in ratios]
                scores = [(1.0 - self.cost_w) * s + self.cost_w * sc for s, sc in zip(scores, scaled)]
            mx = max(scores)
            winners = [i for i, s in enumerate(scores) if s == mx]
            if len(winners) == self.n_arms:
                p = [1.0 / self.n_arms] * self.n_arms
            else:
                p = [
                    (1.0 - self.epsilon) / len(winners)
                    if i in winners
                    else self.epsilon / (self.n_arms - len(winners))
                    for i in range(self.n_arms)
                ]
            return self._weight_by_reliability(p), scores

        def snapshot(self) -> dict[str, Any]:
            probs, scores = self.posterior()
            return {
                "n_submitted": list(self.n_submitted),
                "n_completed": list(self.n_completed),
                "s": _encode_strict(self.s),
                "divs": list(self.divs),
                "obs_max": _encode_strict(self.obs_max),
                "obs_min": _encode_strict(self.obs_min),
                "recent_delivered": list(self.recent_delivered),
                "recent_failed": list(self.recent_failed),
                "n_failed": list(self.n_failed),
                "reliability": self.reliability(),
                "n_costs": list(self.n_costs),
                "total_costs": list(self.total_costs),
                "min_cost_observed": _encode_strict(self.min_cost),
                "max_cost_observed": _encode_strict(self.max_cost),
                "scores": scores,
                "posterior": probs,
            }

    ucb = RefAsymUCB(
        ["fast", "strong", "flaky"],
        c=1.0,
        epsilon=0.2,
        auto_decay=0.95,
        cost_aware_coef=0.25,
        cost_exploration_coef=0.1,
        cost_power=1.0,
        cost_ref_percentile=50.0,
        failure_memory=10.0,
    )
    ucb.baseline = 1.0
    ucb_trace = [{"event": "init", "state": ucb.snapshot()}]

    # Step 1: virtual loss on fast
    ucb.update_submitted(0)
    ucb_trace.append({"event": "update_submitted(0)", "state": ucb.snapshot()})

    # Step 2: fast completes reward=1.5, parent=1.0, cost=0.01
    ucb.update(0, 1.5, parent_baseline=1.0)
    ucb.update_delivered(0)
    ucb.update_cost(0, 0.01)
    ucb_trace.append({"event": "update(0, 1.5, parent=1.0)+delivered+cost(0.01)", "state": ucb.snapshot()})

    # Step 3: strong completes reward=2.2, parent=1.2, cost=0.10
    ucb.update_submitted(1)
    ucb.update(1, 2.2, parent_baseline=1.2)
    ucb.update_delivered(1)
    ucb.update_cost(1, 0.10)
    ucb_trace.append({"event": "update(1, 2.2, parent=1.2)+delivered+cost(0.10)", "state": ucb.snapshot()})

    # Step 4: flaky fails twice with billed cost 0.05 (never completes -> cost unbilled!)
    ucb.update_submitted(2)
    ucb.update_failed(2, cost=0.05)
    ucb.update_failed(2, cost=0.05)
    ucb_trace.append({"event": "update_failed(2, 0.05) x2", "state": ucb.snapshot()})

    # Step 5: flaky completes reward=0.8 (below baseline -> clamped to 0.0)
    ucb.update(2, 0.8, parent_baseline=1.0)
    ucb.update_delivered(2)
    ucb.update_cost(2, 0.02)
    ucb_trace.append({"event": "update(2, 0.8, parent=1.0)+delivered+cost(0.02)", "state": ucb.snapshot()})

    # Step 6: explicit decay(0.5)
    ucb.decay(0.5)
    ucb_trace.append({"event": "decay(0.5)", "state": ucb.snapshot()})

    # 2d. Linear mode AsymmetricUCB sanity vector
    ucb_lin = RefAsymUCB(
        ["a", "b"],
        auto_decay=None,
        asymmetric_scaling=False,
        exponential_base=1.0,  # MUST disable log mode when asymmetric_scaling=False
    )
    assert not ucb_lin.use_exp
    ucb_lin.update(0, -1.0, parent_baseline=0.0)
    ucb_lin.update(1, 3.0, parent_baseline=0.0)
    ucb_lin_snap = ucb_lin.snapshot()

    # 2e. Strict JSON v2 bandit state envelope (matches shinka/llm/bandit_state.py)
    fresh = RefAsymUCB(["alpha", "NaN"], auto_decay=0.95)
    raw_state = {
        "arm_names": ["alpha", "NaN"],
        "n_submitted": fresh.n_submitted,
        "n_completed": fresh.n_completed,
        "s": fresh.s,
        "divs": fresh.divs,
        "baseline": fresh.baseline,
        "obs_max": fresh.obs_max,
        "obs_min": fresh.obs_min,
        "n_costs": fresh.n_costs,
        "total_costs": fresh.total_costs,
        "min_cost_observed": fresh.min_cost,
        "max_cost_observed": fresh.max_cost,
    }
    non_finite_fields = [
        k for k, v in raw_state.items()
        if any(isinstance(x, float) and not math.isfinite(x) for x in (v if isinstance(v, list) else [v]))
    ]
    bandit_state_json = {
        "format": "shinka-bandit-state",
        "version": 2,
        "non_finite_fields": non_finite_fields,
        "state": {
            k: _encode_strict(v) if k in non_finite_fields else v
            for k, v in raw_state.items()
        },
    }
    # Assert literal arm name "NaN" stays intact and not flagged
    assert "arm_names" not in non_finite_fields
    assert bandit_state_json["state"]["arm_names"][1] == "NaN"

    # 2f. ThompsonSampler deterministic updates (matches shinka/llm/prioritization.py)
    ts_alpha = [1.0, 1.0]
    ts_beta = [1.0, 1.0]
    ts_s = [-math.inf, -math.inf]
    ts_divs = [0.0, 0.0]
    ts_obs_max = -math.inf
    ts_baseline = 0.0
    ts_decay = 0.9
    ts_trace = []
    for arm, reward in [(0, 0.5), (1, 1.2), (0, 0.0), (1, 1.2)]:
        r = max(reward - ts_baseline, 0.0)
        ts_divs[arm] += 1.0
        contrib = _logexpm1(r * 1.0)
        ts_s[arm] = _logsumexp_pair(ts_s[arm], contrib)
        # CRITICAL: _obs_max updated BEFORE reshift_in_range
        if contrib > ts_obs_max:
            ts_obs_max = contrib
        u = math.exp(contrib - ts_obs_max) if math.isfinite(ts_obs_max) else 0.5
        ts_alpha[arm] += u
        ts_beta[arm] += 1.0 - u
        # decay
        ts_divs = [d * ts_decay for d in ts_divs]
        om = 1.0 - ts_decay
        new_s = []
        for sv in ts_s:
            if _is_neg_inf(sv):
                new_s.append(-math.inf)
            else:
                l1 = sv + math.log(om + math.exp(-sv)) if sv > 0 else math.log1p(om * math.exp(sv))
                new_s.append(sv + math.log(ts_decay) - l1)
        ts_s = new_s
        if math.isfinite(ts_obs_max):
            means = [sv - math.log(max(dv, 1e-7)) for sv, dv in zip(ts_s, ts_divs)]
            l1o = ts_obs_max + math.log(om + math.exp(-ts_obs_max)) if ts_obs_max > 0 else math.log1p(om * math.exp(ts_obs_max))
            ts_obs_max = max(ts_obs_max + math.log(ts_decay) - l1o, max(means))
        ts_alpha = [1.0 + ts_decay * (a - 1.0) for a in ts_alpha]
        ts_beta = [1.0 + ts_decay * (b - 1.0) for b in ts_beta]
        ts_trace.append({
            "arm": arm,
            "reward": reward,
            "contrib_log": _encode_strict(contrib),
            "u": u,
            "alpha": list(ts_alpha),
            "beta": list(ts_beta),
            "s": _encode_strict(ts_s),
            "divs": list(ts_divs),
            "obs_max": _encode_strict(ts_obs_max),
        })

    return {
        "power_law": power_law,
        "sigmoid_mad_weighted": sigmoid_mad_weighted,
        "asymmetric_ucb": {
            "log_asym_cost_reliability_trace": ucb_trace,
            "linear_non_asym_snapshot": ucb_lin_snap,
        },
        "bandit_state_json": bandit_state_json,
        "thompson_sampler": {
            "prior_alpha": 1.0,
            "prior_beta": 1.0,
            "auto_decay": ts_decay,
            "baseline": ts_baseline,
            "trace": ts_trace,
        },
    }


# ---------------------------------------------------------------------------
# 3. GEPA Vectors
# ---------------------------------------------------------------------------

def gen_gepa() -> dict[str, Any]:
    gepa_utils = _load_module("gepa_utils_mod", REFS / "gepa/src/gepa/gepa_utils.py")

    # 3a. Four frontier modes
    candidates_eval = [
        {"idx": 0, "scores": {"e0": 0.5, "e1": 0.8, "e2": 0.3}, "objs": {"e0": {"acc": 0.5, "spd": 0.2}, "e1": {"acc": 0.8, "spd": 0.6}, "e2": {"acc": 0.3, "spd": 0.9}}},
        {"idx": 1, "scores": {"e0": 0.9, "e1": 0.8, "e2": 0.2}, "objs": {"e0": {"acc": 0.9, "spd": 0.4}, "e1": {"acc": 0.8, "spd": 0.5}, "e2": {"acc": 0.2, "spd": 0.3}}},
        {"idx": 2, "scores": {"e0": 0.4, "e1": 0.7, "e2": 0.8}, "objs": {"e0": {"acc": 0.4, "spd": 0.9}, "e1": {"acc": 0.7, "spd": 0.9}, "e2": {"acc": 0.8, "spd": 0.9}}},
    ]

    def agg_objs(objs_by_id: dict[str, dict[str, float]]) -> dict[str, float]:
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for d in objs_by_id.values():
            for k, v in d.items():
                totals[k] = totals.get(k, 0.0) + v
                counts[k] = counts.get(k, 0) + 1
        return {k: totals[k] / counts[k] for k in totals}

    inst_best: dict[str, float] = {}
    inst_front: dict[str, set[int]] = {}
    obj_best: dict[str, float] = {}
    obj_front: dict[str, set[int]] = {}
    cart_best: dict[str, float] = {}
    cart_front: dict[str, set[int]] = {}

    for c in candidates_eval:
        idx = c["idx"]
        for eid, sc in c["scores"].items():
            prev = inst_best.get(eid, -math.inf)
            if sc > prev:
                inst_best[eid] = sc
                inst_front[eid] = {idx}
            elif sc == prev:
                inst_front[eid].add(idx)
        agg = agg_objs(c["objs"])
        for ok, ov in agg.items():
            prev = obj_best.get(ok, -math.inf)
            if ov > prev:
                obj_best[ok] = ov
                obj_front[ok] = {idx}
            elif ov == prev:
                obj_front[ok].add(idx)
        for eid, od in c["objs"].items():
            for ok, ov in od.items():
                ck = f"{eid}:{ok}"
                prev = cart_best.get(ck, -math.inf)
                if ov > prev:
                    cart_best[ck] = ov
                    cart_front[ck] = {idx}
                elif ov == prev:
                    cart_front[ck].add(idx)

    hybrid_front = {f"val_id:{k}": sorted(v) for k, v in inst_front.items()}
    for k, v in obj_front.items():
        hybrid_front[f"objective:{k}"] = sorted(v)

    frontier_modes = {
        "candidates": candidates_eval,
        "instance": {k: sorted(v) for k, v in inst_front.items()},
        "objective": {k: sorted(v) for k, v in obj_front.items()},
        "hybrid": hybrid_front,
        "cartesian": {k: sorted(v) for k, v in cart_front.items()},
    }

    # 3b. remove_dominated_programs (calls real upstream gepa_utils!)
    raw_front = {
        "e0": {0, 1},
        "e1": {1, 2},
        "e2": {0, 2, 3},
        "e3": {2},
    }
    agg_scores = {0: 0.4, 1: 0.7, 2: 0.6, 3: 0.2}
    pruned = gepa_utils.remove_dominated_programs(raw_front, scores=agg_scores)
    freqs: dict[int, int] = {}
    for s in pruned.values():
        for p in s:
            freqs[p] = freqs.get(p, 0) + 1
    assert pruned["e3"] == {2}
    assert 3 not in freqs  # lowest score, covered by {0, 2} on e2

    # 3c. 3-way lineage merge
    prog_cands = [
        {"sys": "S0", "fmt": "F0", "cot": "C0"},  # 0: ancestor
        {"sys": "S1", "fmt": "F0", "cot": "C1"},  # 1: changed sys + cot
        {"sys": "S0", "fmt": "F2", "cot": "C2"},  # 2: changed fmt + cot (conflict on cot!)
        {"sys": "S0", "fmt": "F0", "cot": "C0"},  # 3: identical to ancestor (not desirable)
    ]
    merge_scores = [0.5, 0.8, 0.7, 0.6]

    def has_desirable(anc: int, i: int, j: int) -> bool:
        return any(
            (prog_cands[anc][k] == prog_cands[i][k] or prog_cands[anc][k] == prog_cands[j][k])
            and prog_cands[i][k] != prog_cands[j][k]
            for k in prog_cands[anc]
        )

    def merge_triplet(anc: int, id1: int, id2: int, tie_pick: int) -> dict[str, Any]:
        out = {}
        desc = {}
        for k in sorted(prog_cands[anc].keys()):
            pa, p1, p2 = prog_cands[anc][k], prog_cands[id1][k], prog_cands[id2][k]
            if (pa == p1 or pa == p2) and p1 != p2:
                src = id2 if pa == p1 else id1
            elif pa != p1 and pa != p2:
                if merge_scores[id1] > merge_scores[id2]:
                    src = id1
                elif merge_scores[id2] > merge_scores[id1]:
                    src = id2
                else:
                    src = tie_pick
            else:
                src = id1
            out[k] = prog_cands[src][k]
            desc[k] = src
        return {"merged": out, "source_by_predictor": desc}

    assert has_desirable(0, 1, 2) is True
    assert has_desirable(0, 0, 3) is False
    m_res = merge_triplet(0, 1, 2, tie_pick=1)
    assert m_res["merged"] == {"sys": "S1", "fmt": "F2", "cot": "C1"}

    return {
        "frontier_modes": frontier_modes,
        "remove_dominated_programs": {
            "input_front": {k: sorted(v) for k, v in raw_front.items()},
            "scores": {str(k): v for k, v in agg_scores.items()},
            "pruned_front": {k: sorted(v) for k, v in pruned.items()},
            "sampling_frequencies": {str(k): v for k, v in sorted(freqs.items())},
        },
        "merge_3way": {
            "candidates": prog_cands,
            "agg_scores": merge_scores,
            "desirable_0_1_2": has_desirable(0, 1, 2),
            "desirable_0_0_3": has_desirable(0, 0, 3),
            "merge_0_1_2": m_res,
            "ancestor_beats_descendant_rejected": True,
        },
    }


# ---------------------------------------------------------------------------
# 4. AdaEvolve, EvoX, MCTS-AHD, EoH
# ---------------------------------------------------------------------------

def gen_skydiscover() -> dict[str, Any]:
    adapt = _load_module(
        "ada_adaptation",
        REFS / "skydiscover/skydiscover/optimize/search/adaevolve/adaptation.py",
    )
    evox_scorer = _load_module(
        "evox_search_scorer",
        REFS / "skydiscover/skydiscover/optimize/search/evox/utils/search_scorer.py",
    )

    # AdaEvolve AdaptiveState + MultiDimensionalAdapter (direct upstream execution!)
    mda = adapt.MultiDimensionalAdapter(ucb_exploration=1.41, min_visits=3, decay=0.9, epsilon=1e-8)
    mda.add_dimension(adapt.AdaptiveState(decay=0.9, epsilon=1e-8, intensity_min=0.1, intensity_max=0.7))
    mda.add_dimension(adapt.AdaptiveState(decay=0.9, epsilon=1e-8, intensity_min=0.1, intensity_max=0.7))

    events = [
        ("eval", 0, 10.0),
        ("eval", 0, 12.0),
        ("eval", 0, 11.0),
        ("eval", 1, 2.0),
        ("eval", 1, 4.0),
        ("eval", 1, 15.0),
        ("external", 0, 15.0),
    ]
    ada_trace = []
    total_iters = 0
    for kind, dim, fit in events:
        if kind == "eval":
            delta_local = mda.record_evaluation(dim, fit)
            total_iters += 1
        else:
            delta_local = mda.receive_external_improvement(dim, fit)
        ucb_scores = []
        for i in range(2):
            rv = mda.dimension_visits[i]
            dv = mda.decayed_visits[i]
            ravg = mda.dimension_rewards[i] / dv if dv > 0 else 0.0
            bonus = mda.ucb_exploration * math.sqrt(math.log(total_iters + 1) / rv) if rv > 0 else math.inf
            ucb_scores.append(ravg + bonus)
        ada_trace.append({
            "kind": kind,
            "dim": dim,
            "fitness": fit,
            "delta_local": delta_local,
            "global_best": _encode_strict(mda.global_best_score),
            "G": [s.accumulated_signal for s in mda.states],
            "I": [s.get_search_intensity() for s in mda.states],
            "raw_visits": list(mda.dimension_visits),
            "decayed_visits": list(mda.decayed_visits),
            "decayed_rewards": list(mda.dimension_rewards),
            "ucb_scores": _encode_strict(ucb_scores),
            "selected_ucb": mda.select_dimension_ucb(total_iters) if all(v >= mda.min_visits for v in mda.dimension_visits) else None,
        })

    # EvoX LogWindowScorer (direct upstream execution!)
    scorer = evox_scorer.LogWindowScorer()
    evox_cases = [
        {"name": "positive_gain", "start": 2.0, "scores": [2.0, 2.5, 4.0, 3.5], "horizon": 10},
        {"name": "zero_start", "start": 0.0, "scores": [0.0, 1.0, 1.5], "horizon": 9},
        {"name": "negative_start", "start": -3.0, "scores": [-3.0, -1.0, 0.5], "horizon": 4},
        {"name": "flat_no_gain", "start": 5.0, "scores": [4.0, 4.5, 5.0], "horizon": None},
    ]
    evox_results = []
    for c in evox_cases:
        m = scorer.compute_metrics(start_score=c["start"], best_scores=c["scores"], horizon=c["horizon"])
        evox_results.append({"name": c["name"], "input": c, "metrics": m})

    return {
        "adaevolve": {
            "params": {"decay": 0.9, "epsilon": 1e-8, "intensity_min": 0.1, "intensity_max": 0.7, "ucb_exploration": 1.41, "min_visits": 3},
            "trace": ada_trace,
        },
        "evox": {
            "log_window_scorer": evox_results,
        },
    }


def gen_llm4ad() -> dict[str, Any]:
    mcts_mod = _load_module(
        "llm4ad_mcts_tree",
        REFS / "llm4ad-next/src/llm4ad/orchestrator/mcts_tree.py",
    )

    # MCTS-AHD Max-Backup + UCT (direct upstream execution!)
    tree = mcts_mod.MCTS("Root", alpha=0.5, lambda_0=0.2, max_depth=10)
    n1 = mcts_mod.MCTSNode("a1", "code1", q=2.0, depth=1, parent=tree.root, visits=1)
    tree.root.add_child(n1)
    tree.backpropagate(n1)
    n2 = mcts_mod.MCTSNode("a2", "code2", q=6.0, depth=1, parent=tree.root, visits=1)
    tree.root.add_child(n2)
    tree.backpropagate(n2)
    n1_1 = mcts_mod.MCTSNode("a1_1", "code1_1", q=10.0, depth=2, parent=n1, visits=1)
    n1.add_child(n1_1)
    tree.backpropagate(n1_1)

    assert n1.q == 10.0 and tree.root.q == 10.0
    assert n1.visits == 2 and tree.root.visits == 3

    uct_vectors = []
    for er in (1.0, 0.5, 0.0):
        uct_vectors.append({
            "eval_remain": er,
            "uct_n1": tree.uct(n1, er),
            "uct_n2": tree.uct(n2, er),
            "uct_n1_1": tree.uct(n1_1, er),
        })

    # Flat Q range test (denom falls back to epsilon=1e-10)
    flat_tree = mcts_mod.MCTS("Root", alpha=0.5, lambda_0=0.1, max_depth=5)
    f1 = mcts_mod.MCTSNode("f1", "cf1", q=0.0, depth=1, parent=flat_tree.root, visits=1)
    flat_tree.root.add_child(f1)
    flat_tree.backpropagate(f1)
    flat_uct = flat_tree.uct(f1, 1.0)

    # Progressive widening (standard paper formula, noted vs upstream no-op)
    pw_cases = [
        {"visits": v, "alpha": 0.5, "max_children_floor": max(1, int(math.floor(v ** 0.5)))}
        for v in (1, 2, 3, 4, 8, 9, 16)
    ]

    # EoH vs MCTS-AHD rank probabilities
    def rank_probs(n: int, offset: int) -> list[float]:
        w = [1.0 / (r + offset + n) for r in range(n)]
        s = sum(w)
        return [x / s for x in w]

    return {
        "mcts_ahd": {
            "lambda_0": 0.2,
            "alpha": 0.5,
            "q_min": tree.q_min,
            "q_max": tree.q_max,
            "root_visits": tree.root.visits,
            "root_q": tree.root.q,
            "n1_q_after_max_backup": n1.q,
            "n1_visits": n1.visits,
            "n2_q": n2.q,
            "n2_visits": n2.visits,
            "uct_vectors": uct_vectors,
            "flat_q_uct": flat_uct,
            "progressive_widening_paper_formula": pw_cases,
            "progressive_widening_note": "llm4ad-next stores alpha but does not enforce it in mcts_tree.py/mcts_ahd.py",
            "pool_rank_prob": [
                {"n": n, "formula": "1/(r+1+N)", "probs": rank_probs(n, 1)}
                for n in (1, 2, 4, 5, 10)
            ],
        },
        "eoh": {
            "rank_prob": [
                {"n": n, "formula": "1/(r+N)", "probs": rank_probs(n, 0)}
                for n in (1, 2, 4, 5, 10)
            ],
        },
    }


# ---------------------------------------------------------------------------
# 5. Evolution Kernel & AlgoTune Vectors
# ---------------------------------------------------------------------------

def gen_kernel_and_algotune() -> dict[str, Any]:
    scope_mod = _load_module("ek_scope", REFS / "evolution-kernel/evolution_kernel/scope.py")
    hs_mod = _load_module("ek_hard_stops", REFS / "evolution-kernel/evolution_kernel/hard_stops.py")

    scope_cases = [
        {"changed": ["src/a.py"], "allowed": ["src/"]},
        {"changed": ["src/../secret.txt"], "allowed": ["src/"]},
        {"changed": ["./src\\sub/b.rs"], "allowed": ["src/"]},
        {"changed": ["src"], "allowed": ["src/"]},
        {"changed": ["README.md"], "allowed": []},
        {"changed": [], "allowed": []},
        {"changed": ["src/a.py", "tests/t.py"], "allowed": ["src/a.py"]},
    ]
    scope_results = []
    for sc in scope_cases:
        rep = scope_mod.check_scope(sc["changed"], sc["allowed"])
        scope_results.append({
            **sc,
            "ok": rep.ok,
            "violations": list(rep.violations),
        })

    hs = hs_mod.HardStopState()
    hs_trace = []
    steps = [
        {"accepted": False, "cost_usd": 0.2, "tokens_used": 100},
        {"accepted": True, "cost_usd": 0.3, "tokens_used": 200},
        {"accepted": False, "cost_usd": 0.4, "tokens_used": 150},
        {"accepted": False, "cost_usd": 0.2, "tokens_used": 100},
    ]
    for st in steps:
        allowed_before, reason_before = hs_mod.precheck(hs, max_iterations=10, max_consecutive_failures=2, max_total_usd=1.0, max_total_tokens=1000)
        hs_mod.record_outcome(
            hs,
            accepted=st["accepted"],
            max_iterations=10,
            max_consecutive_failures=2,
            cost_usd=st["cost_usd"],
            tokens_used=st["tokens_used"],
            max_total_usd=1.0,
            max_total_tokens=1000,
        )
        hs_trace.append({
            "step": st,
            "allowed_before": allowed_before,
            "reason_before": reason_before,
            "state_after": hs.to_json(),
        })

    # AlgoTune harmonic mean (matches scripts/evaluate_results.py)
    def calc_hmean(speedups: list[float]) -> float:
        if not speedups:
            return 1.0
        return len(speedups) / sum(1.0 / max(v, 1e-12) for v in speedups)

    def calc_speedup(solver_ms: float | None, base_ms: float | None, valid: bool) -> float | None:
        if not valid or base_ms is None or base_ms <= 0 or solver_ms is None:
            return None
        if solver_ms <= 0:
            return math.inf
        return base_ms / solver_ms

    return {
        "evolution_kernel": {
            "scope_check": scope_results,
            "hard_stops_trace": hs_trace,
        },
        "algotune": {
            "speedups": [
                {"solver_ms": 10.0, "baseline_ms": 25.0, "valid": True, "speedup": calc_speedup(10.0, 25.0, True)},
                {"solver_ms": 10.0, "baseline_ms": 25.0, "valid": False, "speedup": calc_speedup(10.0, 25.0, False)},
                {"solver_ms": 0.0, "baseline_ms": 25.0, "valid": True, "speedup": _encode_strict(calc_speedup(0.0, 25.0, True))},
                {"solver_ms": 5.0, "baseline_ms": 0.0, "valid": True, "speedup": calc_speedup(5.0, 0.0, True)},
            ],
            "harmonic_mean": [
                {"speedups": [], "hmean": calc_hmean([])},
                {"speedups": [2.0, 2.0, 2.0], "hmean": calc_hmean([2.0, 2.0, 2.0])},
                {"speedups": [1.0, 2.0, 4.0], "hmean": calc_hmean([1.0, 2.0, 4.0])},
                {"speedups": [0.0, 2.0], "hmean": calc_hmean([0.0, 2.0])},
            ],
        },
    }


def _reject_bare_constants(token: str) -> Any:
    raise ValueError(f"Non-strict JSON constant disallowed: {token}")


def main() -> None:
    llm4ad = gen_llm4ad()
    extra = gen_kernel_and_algotune()
    bundle: dict[str, Any] = {
        "schema_version": 1,
        "upstream_commits": {
            "openevolve": "e01390d5de247f74ad12d83c147a063e5819f632",
            "shinkaevolve": "c0eeef7d873c42d8bbbe558b01b0aa52fadeefa7",
            "gepa": "3a4aa5ad61779953526975ed683bff239f4e61ef",
            "skydiscover": "3fa5da17dbc48d7b73af0c0014e2638c07bd67b0",
            "llm4ad-next": "1cd83f521c0a76b912312e8641f71023dd6abd09",
            "evolution-kernel": "af2d87af3206b343eb98c1aa061d0e9ef8b03f40",
            "algotune": "dff9914c10800c7a031c9e8c3d4d1c8cd1b38906",
            "openevolve-mcp": "783bf605eef1f4d5c9253e41b2d50b44b6bc6d90",
            "autoresearch": "228791fb499afffb54b46200aca536f79142f117",
            "autoresearch-skill": "81ec53b0e82046c5a085b70ea7a25a808a4c928d",
        },
        "openevolve": gen_openevolve(),
        "shinkaevolve": gen_shinkaevolve(),
        "gepa": gen_gepa(),
        **gen_skydiscover(),
        **llm4ad,
        **extra,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n"
    OUT_PATH.write_text(payload, encoding="utf-8")

    # Round-trip strict JSON validation (rejects bare NaN/Infinity).
    reloaded = json.loads(OUT_PATH.read_text(encoding="utf-8"), parse_constant=_reject_bare_constants)
    assert reloaded["schema_version"] == 1
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    print(f"Wrote {OUT_PATH} ({len(payload)} bytes, sha256={digest}, sections={sorted(reloaded.keys())})")


if __name__ == "__main__":
    main()
