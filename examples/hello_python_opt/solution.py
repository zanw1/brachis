"""Naive O(Q * N) range-sum baseline for Brachis hello_python_opt.

An optimal O(N + Q) prefix-sum solution achieves ~50x-80x speedup with 100% exact parity.
"""

from __future__ import annotations
import sys


def solve(values: list[int], queries: list[tuple[int, int]]) -> list[int]:
    """Return exact range sums sum(values[l:r]) for each (l, r) query."""
    out: list[int] = []
    for left, right in queries:
        acc = 0
        for idx in range(left, right):
            acc += values[idx]
        out.append(acc)
    return out


def _cli() -> None:
    lines = [line.strip() for line in sys.stdin if line.strip()]
    if not lines:
        return
    vals = [int(tok) for tok in lines[0].split()]
    queries: list[tuple[int, int]] = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) >= 2:
            l, r = int(parts[0]), int(parts[1])
            l = max(0, min(l, len(vals)))
            r = max(l, min(r, len(vals)))
            queries.append((l, r))
    print(" ".join(str(x) for x in solve(vals, queries)))


if __name__ == "__main__":
    _cli()
