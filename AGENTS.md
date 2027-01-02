# Brachis Engineering Standards

Run `./scripts/ci_check.sh` (or `./scripts/ci_check.sh --full` before release) before finishing any code change, then run `cargo clean` immediately after build/test/binary use finishes so `target/` does not remain on disk.

## Irreducible Rules & Design Discipline

- **Mechanical CI Invariants**: `arch_lints` and `clippy -D warnings` enforce RFC 430 naming, zero `#[allow(clippy::too_many_arguments)]`, zero silent `let _ =` Result discards in `crates/*/src/`, zero internal versioned symbols (`_v1`, `_v2`, `V2`), `<= 2,000` lines per code file, zero unwired fields in `brachis-core/src/config.rs`, zero zombie `wasmtime`/`wat` dependencies, and all 7-crate boundaries (`brachis-mcp` never depends on `brachis-llm` and writes JSON-RPC only to `stdout`; `brachis-ui` never depends on `brachis-llm`/`brachis-mcp` and forbids unsafe DOM/external URLs).
- **API Encapsulation**: Keep stateful engine internals private (`C-STRUCT-PRIVATE`), prefer typed structs/enums over stringly-typed maps (`C-NEWTYPE`), mark pure queries `#[must_use]`, and separate Functional Core from Imperative Shell.
- **Honest Metrology & Gates**: Never inflate `checks_run` on skipped `robust_audit` checks; never count LLVM `-O3`-equivalent scalar rewrites as compiled `eqsat` speedups; keep `snapshot`/`rollback` atomic across SQLite + live `Governor` reload; preserve 3-layer orthogonal acceptance gates (`ValidMeasurement` / `SteppingStoneAdmit` / `ChampionPromote`).
- **Workspace Hygiene**: Coordinate edits to `brachis-core/src/{error,model,config,traits}.rs` across all workspace crates. Never edit `references/*`. Never commit `target/`, `references/`, `.brachis/`, `*.db-wal`, `*.db-shm`, or `.env`.
