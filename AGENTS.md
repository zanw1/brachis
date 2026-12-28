# `evolve-rs`

Run `./scripts/ci_check.sh` before finishing (`check`, `clippy -D warnings`, `test`, `gp-ego`, golden vectors, `arch_lints`, git hygiene).

Hard invariants (enforced by tests/CI):
- `evolve-mcp` must not depend on `evolve-llm`; stdio logs only to `stderr`.
- `evolve-ui` depends on neither `evolve-llm` nor `evolve-mcp`.
- Never edit `references/*`; never commit `target/`, `references/`, `.evolve/`, `*.db-{wal,shm}`, or `.env`.

Coordinate `evolve-core/src/{error,model,config,traits}.rs` edits across crates.
