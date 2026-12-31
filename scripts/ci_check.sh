#!/usr/bin/env bash
set -euo pipefail

# 1. Formatting, build, lint, and test (default + optional gp-ego feature)
cargo fmt --all -- --check
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --bin brachis
cargo test --workspace
cargo check -p brachis-core --features gp-ego
cargo test -p brachis-core --features gp-ego

# 2. Parity golden-vector coverage
PYTHONDONTWRITEBYTECODE=1 python3 tests/parity/check_golden_coverage.py

# 3. Architecture & contract lints
cargo test -p brachis-core --test arch_lints

# 4. Hygiene: forbid tracked build/state/reference/secret paths
if git ls-files | grep -Eq '^(target/|references/|\.brachis/|\.evolve/|\.env$)|(\.db-wal|\.db-shm)$'; then
  echo "ERROR: forbidden tracked artifact detected" >&2
  exit 1
fi

# 5. Optional extended verification (--full)
if [[ "${1:-}" == "--full" ]]; then
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/bench_calibration_verify.py --self-test
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/bench_m2_m3_smoke.py --brachis-bin target/debug/brachis
fi
