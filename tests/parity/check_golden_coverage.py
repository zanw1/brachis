#!/usr/bin/env python3
"""Validate tests/parity/golden_vectors.json strictness and report Rust test coverage."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "parity" / "golden_vectors.json"
ALGO_TEST = ROOT / "crates" / "brachis-core" / "tests" / "algo_unit.rs"
CRATE_TESTS = [
    ALGO_TEST,
    ROOT / "crates" / "brachis-core" / "src" / "selection" / "bandit.rs",
    ROOT / "crates" / "brachis-core" / "src" / "archive" / "lexicase.rs",
    ROOT / "crates" / "brachis-core" / "src" / "archive" / "islands.rs",
    ROOT / "crates" / "brachis-core" / "src" / "archive" / "mcts.rs",
    ROOT / "crates" / "brachis-core" / "src" / "governor.rs",
    ROOT / "crates" / "brachis-core" / "src" / "eval" / "makefun.rs",
]


def reject_bare_constants(token: str) -> None:
    raise ValueError(f"strict JSON violation: bare constant {token!r}")


def main() -> int:
    raw = GOLDEN.read_bytes()
    data = json.loads(raw.decode("utf-8"), parse_constant=reject_bare_constants)
    sha = hashlib.sha256(raw).hexdigest()[:16]
    print(f"golden_vectors.json: ok (bytes={len(raw)}, sha256={sha}, schema={data.get('schema_version')})")

    algo_text = ALGO_TEST.read_text(encoding="utf-8")
    all_text = "\n".join(p.read_text(encoding="utf-8") for p in CRATE_TESTS if p.exists())

    missing_in_algo: list[str] = []
    missing_everywhere: list[str] = []
    for top, val in data.items():
        if top in ("schema_version", "upstream_commits") or not isinstance(val, dict):
            continue
        for key in val:
            needle = f'"{key}"'
            if needle not in algo_text:
                missing_in_algo.append(f"{top}.{key}")
                if needle not in all_text:
                    missing_everywhere.append(f"{top}.{key}")

    print(f"missing_in_algo_unit ({len(missing_in_algo)}):")
    for item in missing_in_algo:
        print(f"  - {item}")
    if missing_everywhere:
        print(f"missing_key_ref_across_checked_tests ({len(missing_everywhere)}):")
        for item in missing_everywhere:
            print(f"  - {item}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
