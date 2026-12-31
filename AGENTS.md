# `Brachis` Engineering Standards & Invariants

Run `./scripts/ci_check.sh` (or `./scripts/ci_check.sh --full` before release) before finishing any change.
It enforces formatting (`cargo fmt --all -- --check`), `cargo check --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `--features gp-ego`, golden-vector parity coverage, `arch_lints`, and git hygiene.

## 1. Official Rust Conventions (Strictly Enforced)

- **RFC 430 Naming (100% Official Rust — NO camelCase override)**:
  - Crates, modules, functions, methods, variables, and struct fields: `snake_case`.
  - Types, traits, enums, and enum variants: `UpperCamelCase`.
  - Constants and statics: `SCREAMING_SNAKE_CASE`.
  - Acronyms count as single words (`HttpConfig`, `JsonRpc`, `McpBackend`, `TpeTrial`).
- **Zero Versioned Internal Identifiers**:
  - Never name internal types, constants, functions, run fixtures, or generated candidate symbols with version suffixes (`_v1`, `_v2`, `-v1`, `-v2`, `v0.2`, `V2`, `V16`). Use descriptive semantic names (`CANDIDATE_COLUMNS`, `hybrid-baseline`, `engine_handle`).
  - Only external OS/RFC/vendor identifiers (`Uuid::now_v7`, macOS `rusage_info_v2`, `/v1beta/openai`, external model IDs, or external format version integers) are exempt.
  - Enforced by `arch_lints::no_internal_versioned_identifiers_in_workspace` and `PreGate` anti-version symbol checks.
- **2,000-Line File Modularization Limit (Mandatory)**:
  - If a single code file exceeds 2000 lines, avoid adding more code to that file. Instead, refactor by modularizing: create modules via folders or encapsulate logic into new files/classes/functions to keep the code readable and low in complexity.
  - Applies across all `.rs`, `.py`, `.sh`, `.html`, `.js`, and `.css` files under `crates/`, `scripts/`, `tests/`, and `skills/`.
  - Enforced in CI by `arch_lints::no_code_file_exceeds_2000_lines_in_workspace`.
- **Rust API Guidelines & Formatting**:
  - Format all code with `cargo fmt --all` (`cargo fmt --all -- --check` is a required CI gate).
  - **Zero `#[allow(clippy::too_many_arguments)]`**: Functions needing more than ~5–7 inputs MUST take a dedicated typed config, request, input, or builder struct (`C-BUILDER`). Enforced by `arch_lints::no_too_many_arguments_allows_in_workspace`.
  - **Zero Silent Error Swallowing**: Never discard fallible `Result` values with `let _ = ...` in production code (`crates/*/src/`). Propagate with `?`, handle explicitly, or log with `tracing::{debug,warn}` on best-effort cleanup paths.
  - **Field Encapsulation (`C-STRUCT-PRIVATE`)**: Keep internal state fields private on stateful engines (`Governor`, archives, controllers, schedulers); expose narrow, documented `#[must_use]` accessors and command methods instead of bare `pub` fields.
  - **Strong Types over Stringly-Typed Bags (`C-NEWTYPE`)**: Prefer typed fields and enums over free-form `HashMap<String, Value>` metadata keys or clustered booleans.
  - **Pure Query Annotations (`C-MUST-USE`) & Docs (`C-DOCUMENTED`)**: Mark pure constructors, builders, and queries `#[must_use]`, expand macro-hidden public DTOs with doc comments, and keep functions cohesive via Functional Core / Imperative Shell separation.

## 2. Zero Dead Code & Zero Unwired Config Invariant

- Every configuration field in `brachis-core/src/config.rs`, every scheduler/controller policy output, and every persisted state blob MUST have a live production consumer (and round-trip persistence across `Governor::open_run`).
- Never leave stubbed or uncalled helpers, duplicate runner loops, or unread config fields behind. If a field is superseded, wire it cleanly or remove it with coordinated tests.

## 3. Core Evolutionary & Architecture Invariants

- **3-Layer Orthogonal Acceptance Gates**:
  1. `ValidMeasurement` (`EvalStatus::Passed`): always updates Bandit `n_completed` and relative-to-parent reward (`parent_baseline`); never routes valid non-champion measurements into `AsymmetricUcb::update_failed`.
  2. `SteppingStoneAdmit`: admits candidates improving over their branch parent during `R`-step incubation, occupying/improving a MAP-Elites cell, or entering the GEPA Pareto frontier — preserving stepping stones without prematurely guillotining incubating branches.
  3. `ChampionPromote`: strictly requires `EvalTier::Full` AND passes incumbent champion `sample_stats` into `StatisticalPromoteGate` before advancing global `best_score` / `best_candidate_id` / `refs/evo/accepted`.
- **Pure-Rust Dream-RSI Dual-Mode Engine (`brachis-core::dream`)**:
  - `BranchGrid W × R` physical branch worktrees under `.brachis/runs/<run_id>/branches/b<idx>/`, 9-state `DirectionCatalog`, 4 `BranchOrigin`s (`New`, `Underexplored`, `Combination`, `Repair`), and `OutcomeClass` (`ConceptualFailure` vs recoverable `ImplementationFailure`).
  - Offline 5-point $\beta \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$ replay evaluator promotes a candidate policy strictly when its replay reward beats the incumbent (`reward_delta > 0.0`).
  - Wired into both `brachis-llm` (`AutonomousRunner::run_engine`) and `brachis-mcp` (`brachis_checkout_branch`, `brachis_dream_replay`, `brachis_promote_policy`).
- **Four Pure-Rust Breakthrough Synthesis Engines (`brachis-core::{portfolio,cegis,reformulate,eqsat}`)**:
  - `portfolio`: `HydraPortfolio` (submodular log-speedup, exact Shapley, VBS niche stepping-stone admission), `ResidualCartAnalyzer` (depth `<= 2` weighted clusters), `AutoFolio` pairwise regret LOOCV (`n >= 4`), and exact depth `<= 3` cost-sensitive `DispatcherSynthesizer` with stratified CV.
  - `cegis`: `DualOracleVerifier` (anytime timeout enforcement + complexity regret) and `CounterexampleShrinker` (`ddmin` + numeric bisection) backed by SHA-256 deduplicated `CounterexampleArchive`.
  - `reformulate`: `EvaluatorInspector` (`<240`-char contract digest), `ReformulationCatalog` (8 morphisms avoiding dead ends & sibling tabu), 13 built-in global KB micro-kernel cards, and `VerifiedPrimitiveBank` (MDL anti-unification extraction).
  - `eqsat`: Cranelift-style `aegraph` + bounded equality saturation (`egglog 3.0.0`, accepting `source_path` + `function_name` on `brachis_eqsat_optimize`) with Datalog domain facts, RVSDG `Loop`/`Gamma`/`Let` LICM hoisting, 4,096-valuation custom rule falsification, and slot-aware `NativeWord64` / `CPythonBigInt` DAG extraction.
  - Wired atomically into `Governor` / `EngineHandle`, SQLite tables (`portfolio_specialists`, `counterexample_archive`, `verified_primitives`), and 6 synthesis/supernet MCP tools (`brachis_portfolio_dispatch`, `brachis_adversarial_cegis`, `brachis_extract_primitives`, `brachis_eqsat_optimize`, `brachis_export_champion`, `brachis_supernet`; **31 pure Workspace-First MCP tools total**, 4 orthogonal modes: `Adaptive`, `Breakthrough`, `MicroKernel`, `Portfolio`, plus headless zero-API-key CLI parity: `brachis tools`, `brachis call`, `brachis resource`, `brachis step`).
- **Unified True Supernet (`brachis-core::supernet`) & 3-Layer Anytime-Valid Statistics (`brachis-core::eval`)**:
  - `TrueSupernetState` integrates `EBR` (unit-RMS sphere + SXM 75% pool), `ASG/FSM-D/Hier-IB` trace automaton, `MaAS/AgentConductor` 14-operator DAG policy, and `SeaEvo/Evade/DGM` strategy space, persisted under `true_supernet_state` and controlled via `brachis_supernet` (7 actions: `inspect`, `gepa_merge`, `mcts_thought_align`, `evolve_strategy`, `reset_window_monitor`, `commit_paradigm`, `release_ticket`).
  - 3-layer anytime-valid statistics: `E-valuator` sequential gate, `ShiryaevRobertsDetector` / `CusumEDetector` anchor drift detection (`e_detector_state`), and `e-LOND` online FDR control (`online_fdr_state`).
- **Atomic Persistence & Restart Recovery**:
  - `Governor::commit_evaluated` persists candidate, measurement, MAP-Elites cell, parent `offspring_count`, run state, islands, all scheduler/controller/dream states, Pareto frontier, TPE trial completion, migrated clones, and synthesis state (`portfolio_specialists`, `counterexample_archive`, `verified_primitives`) atomically in one SQLite transaction, and `Governor::open_run` restores them faithfully.
- **Hard Crate Boundaries (Enforced by `arch_lints`)**:
  - `brachis-mcp` MUST NOT depend on `brachis-llm`; stdio mode writes JSON-RPC strictly to `stdout` and all logs strictly to `stderr`.
  - `brachis-ui` MUST NOT depend on `brachis-llm` or `brachis-mcp`, and `assets/*` (including `assets/index.html`, `styles.css`, and `*.js`) must never use `.innerHTML`, `eval(`, `document.write(`, or external asset URLs.
- **Cross-Crate Coordination & Git Hygiene**:
  - Coordinate edits to `brachis-core/src/{error,model,config,traits}.rs` across all workspace crates.
  - Never edit `references/*` (read-only upstream reference checkouts).
  - Never commit or track `target/`, `references/`, `.brachis/`, `*.db-wal`, `*.db-shm`, or `.env`.
