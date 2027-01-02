<div align="center">

# Brachis

**Autonomous algorithm discovery and statistically verified code optimization in Rust.**

*7-crate hexagonal microkernel · Problem-adaptive multi-island evolution · Unified True Supernet · Physical Git branch worktrees · Takahama-Sakai soft gates & anytime-valid statistics · `ast-grep` / `egglog` / `oxiz` / `Sketch-IR` synthesis · 6-tool low-context MCP adapter (`~8.1 KB`) · Monty & Rhai Code Mode · 21-subcommand CLI parity · Embedded zero-Node Web UI*

[![Rust 2024](https://img.shields.io/badge/Rust-2024_%281.90%2B_%2F_1.98%2B_sandbox%29-0F766E?logo=rust&logoColor=white)](./Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-1E40AF)](./Cargo.toml)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25-1F2937)](./crates/brachis-mcp)
[![Zero-Node UI](https://img.shields.io/badge/Dashboard-Embedded_Zero--Node-B45309)](./crates/brachis-ui)

**English** | [简体中文](./README_CN.md)

[Highlights](#highlights) · [Benchmarks](#benchmarks) · [Quickstart](#quickstart) · [Architecture](#architecture) · [Core Engine](#core-engine) · [MCP & Agents](#mcp-server--coding-agents) · [Configuration](#configuration) · [CLI Reference](#cli-reference) · [Live Dashboard](#embedded-live-dashboard) · [Verification](#verification)

</div>

---

`Brachis` (single native binary `brachis`) is a Rust engine for discovering faster algorithms, refactoring multi-file codebases, and optimizing performance-critical kernels with microsecond net-CPU telemetry, formal statistical promotion gates, and isolated synthesis sandboxes.

One deterministic hexagonal kernel (`brachis-core` + `brachis-sandbox` + `brachis-api`) powers **three first-class workflows**:

- **Autonomous CLI runner (`brachis run`)** driving 13 LLM providers with hard budget ceilings, reflective multi-file diffs, isolated tempdir candidate staging, and pure-Rust hyperparameter sweeps.
- **Thin 6-tool MCP adapter (`brachis mcp`) & 21-subcommand CLI parity** exposing **strictly 6 canonical domain tools** (`brachis_workspace`, `brachis_evolve`, `brachis_evaluate`, `brachis_synthesize`, `brachis_diagnose`, `brachis_exec` — `~8.1 KB` `tools/list` schema, **~95.4% smaller** than the legacy multi-tool surface), **1 static + 16 templated read-only `brachis://` resources** (with lazy action schemas and `?lines=start-end` slicing), **3 workflow prompts**, and **bounded Monty Python + Rhai Code Mode** — all callable with zero API key via `brachis workspace|evolve|evaluate|synthesize|diagnose|exec` and `brachis tools|call|resource|step`.
- **Embedded live Web UI (`brachis ui`)** consuming shared `brachis-api` read projections over crash-safe WAL SQLite and SHA-256 hash-chained lineage storage with zero Node or external frontend dependencies.

```bash
# Build the native binary (Rust 2024; workspace MSRV 1.90, full workspace with brachis-sandbox requires >= 1.98)
cargo build --release

# Scaffold a project, decompose compile vs. solve overhead, and start optimizing
brachis init my-opt --preset adaptive --name kernel-sprint
brachis bench --entry ./src/solver.py --decompose
brachis run -c my-opt/brachis.toml --candidate-files src/solver.py --iterations 60 --with-ui
```

## Highlights

Single-file iterative tuning loops break down in four predictable ways: overwriting one working copy traps search in local optima, benchmark jitter promotes lucky outliers into false champions, opaque hard gates reject promising stepping stones without actionable attribution, and bloated tool surfaces burn agent context windows before code is even read. `Brachis` addresses all four at the systems level:

- **7-Crate Hexagonal Microkernel & Single-Source-of-Truth API (`brachis-api`)**: Centralizes command registration (`CommandSpecRegistry`), typed domain schemas, `Uuid::new_v5` + pure-Rust `blake3` idempotency and workspace snapshots, shared UI/MCP projections, lazy resource routing, and pluggable Code Mode (`MultiExecRuntime`) in `brachis-api` — shrinking `brachis-mcp` to a ~1.5k-line thin `rmcp` protocol adapter.
- **Unified `SearchSpine` & Problem-Adaptive Multi-Island Control (`brachis-core::governor::search_spine`)**: Unifies low-budget search routing (10–100 evals) into one 2-tier causal router: Stage A dynamically focuses active islands (`effective_active_islands`) so low budgets never starve 5 islands; Stage B extracts `HotspotTarget` (`CompileOrImportTax`, `IoParse`, `CoreSearchOrDual`, `HotBytecodeSlots`, `CounterexampleRepair`, `SpecialistNiche`) from live phase telemetry, compile tax, hot-local slots, and `CounterexampleArchive`; Stage C prioritizes Tier-0 deterministic zero-LLM synthesis (`ZeroLlmCegisVerify`, `ZeroLlmParamSweep`, `ZeroLlmEqSatSplice`, `ZeroLlmPortfolioMerge`) before sampling Tier-1 hotspot-guided LLM actions via a 6-arm discounted bandit. Physical `W × R` Git branch worktrees (`.brachis/runs/<run_id>/branches/b<idx>/`) isolate competing hypotheses under a 9-state direction catalog, while role-differentiated islands split champion refinement (Island `0`), orthogonal exploration (Islands `1..N-2`), and synergistic fusion (Island `N-1`).
- **IPS-Gated Dream-RSI Replay & True Supernet Compatibility (`brachis-core::{dream,supernet}`)**: Offline 5-point $\beta$ replay weights historical trace nodes with clipped inverse-propensity scores (`w_i = clamp(pi_cand / max(pi_beh, 0.05), 0.1, 10.0)`) and Kish effective sample size `ESS = (sum w_i)^2 / sum(w_i^2)`, promoting candidate policies strictly when `ips_reward_delta > 0.0 && effective_sample_size >= min_ess` to block low-ESS survivor bias. `SearchSpine` integrates cleanly with `StrategySupernet` (`brachis_evolve(action="supernet_op")` and `brachis://runs/{id}/supernet/dag`).
- **Soft-Margin Takahama-Sakai Gates, Empirical Counterfactual `TCI(h_k)` & Non-Starving Anytime-Valid Statistics**: Decouples *valid measurement* (parent-relative bandit rewards), *stepping-stone preservation* (Takahama-Sakai dynamic soft gate $\epsilon_t$, quality floor, soft-margin bytecode/AST diagnostics, MAP-Elites / `DnsPareto` containers), and *global champion promotion* (strictly `EvalTier::Full` with engine-managed `[B, C, C, B] × repeats` paired ABBA interleaving, `E-valuator` / `aKelly` sequential betting or fixed-sample paired Yuen / paired *t*-test with Hodges-Lehmann shift > 0, `ShiryaevRobertsDetector`/`CusumEDetector` anchor drift recalibration, non-starving `ELondMode::EpochFlatTop { epoch_horizon: 40 }` online FDR invoked strictly on Tier-3 positive champion attempts, `guard_metrics` regression ceilings, and scoped anti-reward-hacking `robust_audit`). Every evaluation emits a unified `GateReceipt` (with `required_delta_to_pass` on failed gates) and real empirical single-hunk counterfactual `TCI(h_k)` (`compute_empirical_counterfactual_tci`, isolating regressing `dominant_hunk` and flagging `salvageable_hunks` with `empirical_score_delta` and `phase_deltas_ms`) queryable via `brachis_diagnose(action="gate_margins" | "counterfactual_tci")`.
- **Four Native Pure-Rust Synthesis Engines**:
  - *Portfolio & Dispatcher (`brachis-core::portfolio`)*: Marginal VBS gain, exact Shapley attribution, `AutoFolio` pairwise regret LOOCV (`n >= 4`), depth `≤ 2` residual CART, and exact depth `≤ 3` cost-sensitive single-file Python/Rust dispatchers (`brachis_synthesize(action="portfolio_dispatch")`) — emitted directly as zero-LLM proposals in `AutonomousRunner` when beating the single best specialist.
  - *Adversarial CEGIS & Pure-Rust SMT (`brachis-core::cegis`)*: Dual-oracle verification under process-group timeouts, pure-Rust `oxiz 0.3.5` `QF_BV` bitvector SMT checking with falsifier fallback, and `ddmin` + numeric bisection counterexample shrinking latched into `cegis_smoke_cases.jsonl` (`brachis_synthesize(action="cegis_verify")`).
  - *Evaluator-Aware Reformulation, `Sketch-IR` & MDL Primitives (`brachis-core::reformulate`)*: 2-stage PlanSearch observations (`brachis_evolve(action="submit_observations")`), **6-family `Sketch-IR`** algorithmic templates with automatic target-language inference from run entrypoints (`brachis_synthesize(action="sketch_expand")`), **13 built-in global KB micro-kernel cards**, and AST-verified MDL procedural primitives (`brachis_synthesize(action="extract_primitives")`).
  - *Multi-Language CST `aegraph` + `egglog 3.0.0` (`brachis-core::eqsat`)*: Powered by `ast-grep 0.51` + `tree-sitter-cuda` with Luminal loop/fusion markers, `PreservedAnalysesCache`, lossless CST splicing back into `optimized_source`, and honest compiled vs. interpreted cost calibration: for compiled targets (`Rust`, `C`, `C++`, `CUDA`, `Go` / `NativeWord64`), LLVM `-O3`-canonical scalar algebra (`x * 2` vs `x << 1`, unsigned `x % 4` vs `x & 3`) is treated as zero net runtime savings (`llvm_o3_equivalent = true`) unless genuine LICM hoisting, dead-code elimination, or multi-use CSE occurs; for `Python`, calibrated `CPythonBigInt` costs (`a & ~b` → `~`-free `((a | b) ^ b)`, 16 fast-local slot guard) and empirical Python 3.13 verification deliver genuine interpreter savings (`brachis_synthesize(action="eqsat_fuse")`).
- **Isolated Sandboxes, Scoped `robust_audit` & Honest Metrology (`brachis-sandbox`, `brachis-core::eval`)**: Combines fixed-allowlist `cel 0.16` predicate evaluation, `monty 1.8` Python Code Mode (`MontyLimitedAllocator` 2 GiB ceiling, bounded suspensions, auto-parsed JSON `read_resource`), and honest scoped `robust_audit` (`run_robust_audit_scoped` emitting explicit `Passed` / `Failed` / `Skipped` verdicts, `checks_executed`, and `checks_skipped` over real repeated runs and homogeneous per-case outputs — never inflating `checks_run` or self-comparing `score` to `score`). Subprocess execution supports macOS Seatbelt, lightweight Linux `bwrap` (`bubblewrap`) namespace isolation (`--unshare-ipc/uts/pid`, optional `--unshare-net`, `--die-with-parent`, read-only system/workspace binds), `rlimit`, and hardened Docker, paired with cross-platform `ru_minflt`/`ru_majflt` page-fault counters and real Linux child `perf_event_open` measurement.
- **Full Atomic `snapshot`/`rollback` & Single-Binary Systems Engineering**: `brachis_workspace(action="snapshot"|"rollback")` exports and restores complete BLAKE3-verified `FullRunSnapshot` bundles across all SQLite tables (`run_row`, `programs`, `measurements`, `islands`, `map_elites`, `pareto_frontier`, `bandit_states`, `tpe_trials`, `portfolio_specialists`, `counterexample_archive`, `verified_primitives`, plus `git_accepted_oid`) in one SQLite transaction and atomically reloads the live `Governor` (`EngineHandle::reload_from_db`). Zero-Python core, process-group `wait4` net-CPU timing with grandchild reaping, deadlock-free `gate → slot → host` cross-process slot-pool isolation, pure-Rust `# EVOLVE-PARAM` tuners (`sobol`, `tpe`, `cmaes`, `nsga2`, `gp-ego`), and compile-time `arch_lints` crate boundaries.

## Benchmarks

### End-to-End Algorithmic Discovery (Unseen Holdouts)

Evaluated across heterogeneous NP-hard benchmark suites with interleaved paired A/B timing against unmodified baselines and **100% exact oracle verification** on every instance:

| Problem Suite | Baseline Median | Discovered Champion | Speedup | Exact Parity | Key Discovered Mechanisms |
| --- | ---: | ---: | ---: | :---: | --- |
| **Exact Weighted Min Set Cover (761 cases, `p1+p2`, 21,863 subsets — Pure `std` Rust Kernel)** | `190.0 ms` *(ref baseline)* / `5.35 ms` *(Rust starter)* | **`1.5826 ms`** *(e2e)* / `1.1619 ms` *(pure solve)* | **120.06×** *(vs. `190 ms`)* / **3.38×** *(vs. starter)* | 4/4 ref + 5/5 oracle + 11/11 syn + **5,000/5,000 DP fuzz** | Zero-`unsafe` SoA `u64` bitmask kernel, unique/dominance peeling, hybrid DFBB + lazy A* lower bounds |
| **Exact Minimum Graph Coloring** | `38.70 ms` | `0.386 ms` | **100.15×** | `16/16` exact | DSATUR ordering + clique lower bound + structural Mycielski solver + exact tree/bipartite DP |
| **Exact Weighted Max Independent Set** | `105.93 ms` | `2.14 ms` | **49.57×** | `16/16` exact | Exact degree-0/1/2 graph kernelization + connected-component split + weighted tree DP + bitset B&B |
| **Exact Weighted Min Set Cover (Python Holdout Suite)** | `23.72 ms` | `2.44 ms` | **9.70×** | `16/16` exact | Forced-element & dominated-set reductions + bitmask branch-and-bound with LP/greedy lower bounds |

### Deterministic Core Hot-Path Throughput

Measured in `--release` profile across the core-8 engine benchmark suite (`cargo run --release --example bench_hotpaths`). Total batch wall time drops from **`66,132.28 ms` to `1,252.21 ms` (`52.81×` faster)** with **8/8 exact parity checksums**:

| Benchmark | Workload | Median (µs) | Speedup vs. Baseline |
| --- | --- | ---: | ---: |
| `novelty_check_500` | 500 × 200-line files, 200 novelty queries | `90,042.21` | **654.93×** |
| `map_elites_admit_rebin_5000` | 5,000 admits (pop 1,000) + `rebin_all` + 500 `top_k` | `9,768.58` | **23.22×** |
| `pareto_admit_and_freq_500` | 500 admits × 64 buckets + `frequencies()` | `877.83` | **14.73×** |
| `parent_select_1000` | 3 strategies × 1,000 selects over 500 programs | `6,077.29` | **7.34×** |
| `bandit_and_mcts_10000` | Asymmetric UCB + MCTS × 10,000 steps | `21,486.67` | **6.60×** |
| `code_ops_1000` | Diff + block guard + param subst × 1,000 (300 lines) | `6,673.02` | **5.60×** |
| `sqlite_commit_batch_500` | 500 atomic `commit_bundle` + 500 `search_candidates` | `99,220.08` | **3.00×** |
| `tpe_ask_tell_300` | Multivariate TPE ask+tell, 300 trials × 12 mixed params | `18,012.75` | **2.77×** |

## Installation

Workspace crates target Rust 2024 with `rust-version = "1.90"`; building the full workspace including `brachis-sandbox` (`monty 1.8`) requires Rust `>= 1.98`. Gaussian-process Bayesian optimization (`gp-ego`) is enabled by default in `brachis-cli`:

```bash
# Clone and build the optimized release binary
git clone https://github.com/zanw1/brachis.git
cd brachis
cargo build --release

# Or install `brachis` directly into ~/.cargo/bin
cargo install --path crates/brachis-cli

# Install the bundled MCP workflow skill for coding agents
brachis init-skills --target all --scope global
```

## Quickstart

```bash
# 1. Scaffold configuration and starter evaluator harness
brachis init my-opt --preset adaptive --name kernel-sprint

# 2. Profile 4-phase Amdahl overhead (null entry / imports / compile / net solve)
brachis bench --entry ./src/kernel.py --decompose

# 3. Run paired statistical A/B comparison against a baseline
brachis bench --entry ./candidate.py --compare ./baseline.py \
  --warmup 2 --repeats 7 --null-repeats 3 --alpha 0.05

# 4. Run autonomous multi-file evolution with the embedded live Web UI
brachis run -c my-opt/brachis.toml \
  --candidate-files src/kernel.py,src/helpers.py \
  --iterations 60 --with-ui

# 5. Sweep `# EVOLVE-PARAM(name, low=4, high=32, type=int, step=2)` constants in pure Rust (use `low=`/`high=`, not `min=`/`max=`)
brachis tune ./src/kernel.py \
  --eval-cmd 'python3 eval.py "$EVOLVE_CANDIDATE_PATH"' \
  --algo tpe --trials 40 --write-best ./src/kernel.best.py

# 6. Serve the 6-tool MCP adapter + live dashboard over loopback HTTP (or invoke directly via CLI)
brachis mcp --transport http --bind 127.0.0.1:8787 --with-ui
brachis tools --json
brachis diagnose --action gate-margins --run-id <run_id> --json
brachis exec --language python --script 'read_resource("brachis://workspace/config")'
```

### Starter Examples

- [examples/hello_python_opt](./examples/hello_python_opt/README.md) — Naive `O(Q * N)` Python range-sum baseline (`~50x` speedup target) ready for `brachis call` / `brachis step` / MCP.
- [examples/hello_rust_kernel](./examples/hello_rust_kernel/README.md) — Rust bitmask kernel demonstrating `aegraph` LICM + `egglog` strength reduction via `brachis_synthesize(action="eqsat_fuse")`.
- [examples/hello_cpp_cuda_kernel](./examples/hello_cpp_cuda_kernel/README.md) — C++ & CUDA `__global__`/`__device__` kernels demonstrating multi-language `ast-grep` + `aegraph`/`eqsat` lifting.

## Architecture

`Brachis` is structured as **7 strictly bounded Rust crates** organized around a hexagonal service core (`brachis-api`). Compile-time architecture lints (`arch_lints`) enforce crate isolation, zero `too_many_arguments` overrides, zero internal versioned symbols, and a hard `≤ 2,000`-line modularization ceiling across every source, test, script, and frontend file.

### Workspace Topology & Enforced Boundaries

```mermaid
flowchart TB
  CLI["brachis-cli\nSingle Binary · 21 Subcommands"]
  API["brachis-api\nSSoT Command Registry · Service Facade\nIdempotency · Projections · Code Mode"]
  CORE["brachis-core\nDeterministic Evolutionary & Synthesis Kernel"]
  SANDBOX["brachis-sandbox\nCEL · Monty Python · Scoped Robust Audit"]
  LLM["brachis-llm\n13 Backends · AutonomousRunner · Ticket Consumer"]
  MCP["brachis-mcp\nThin rmcp 3.17 Adapter · 6 Tools · 1+16 Resources · 3 Prompts"]
  UI["brachis-ui\nAxum · 12 REST Endpoints · SSE · Embedded Assets"]

  CLI --> API
  CLI --> CORE
  CLI --> LLM
  CLI --> MCP
  CLI --> UI

  API --> CORE
  API --> SANDBOX

  LLM --> API
  LLM --> CORE
  MCP --> API
  MCP --> CORE
  UI --> API
  UI --> CORE

  AGENTS["Coding Agents\n(stdio JSON-RPC or HTTP /mcp)"] <--> MCP
  BROWSER["Live Browser Dashboard\n(Strict CSP · EN / 中文)"] <--> UI
  CORE --> STORAGE[("Atomic WAL SQLite\n+ SHA-256 ledger.jsonl\n+ Content-Addressed blobs/\n+ Git Branch Worktrees")]
```

| Crate | Key Modules | Responsibility | Enforced Boundary (`arch_lints`) |
| --- | --- | --- | --- |
| **`brachis-core`** | `governor/` (acceptance, pregate, commit, `search_spine.rs`, `gate_receipt.rs`, `tci_attribution.rs`, `gate_diagnostics.rs`, `adaptive_arch.rs`, recovery), `portfolio/`, `cegis/` (incl. `smt_check.rs` via `oxiz`), `reformulate/` (incl. `sketch_ir.rs`, `primitive_verifier.rs`), `eqsat/` (incl. `cst.rs` via `ast-grep` + `tree-sitter-cuda`, `cache.rs`, `multilang_lift.rs`), `archive/` (`MapElites`, `DnsPareto`, MCTS, islands), `selection/` (`OperatorBanditPolicy`, `boltzmann.rs`, Rhai sandbox), `dream/` (IPS/ESS replay), `eval/` (`soft_gate.rs`, `tiered_racing.rs`, `slot_pool.rs`, `EpochFlatTop` `e-LOND`, `E-valuator`, Seatbelt/Linux `bwrap`/rlimit/Docker, child `perf_event_open` + page faults), `tuner/`, `storage/` (`FullRunSnapshot`) | Pure-Rust deterministic kernel, unified `SearchSpine`, 4 synthesis engines, Git branch worktrees, Takahama-Sakai soft gates & paired statistical gates, empirical counterfactual TCI attribution, IPS-gated offline replay, and full atomic snapshot/rollback persistence. | Zero workspace crate dependencies; zero Python runtime dependency; zero LLM network dependency; single-transaction atomic commits. |
| **`brachis-sandbox`** | `cel_gate.rs`, `code_mode.rs`, `robust_audit.rs` | Isolated policy/script execution and verification: `cel 0.16` allowlisted predicates, `monty 1.8` Python Code Mode (`MontyLimitedAllocator` + bounded suspensions), and scoped anti-reward-hacking `robust_audit` (`AuditCheckVerdict::{Passed, Failed, Skipped}`). | Zero workspace crate dependencies; `rust-version = "1.98"`; zero `wasmtime`/`wat` dependency (`no_zombie_wasmtime_dependency`); zero filesystem/network access inside guest sandboxes. |
| **`brachis-api`** | `commands.rs`, `service.rs`, `backend.rs`, `engine/` (modularized `init_status`, `next_task`, `evaluate`, `workspace_diag`, `synthesis/`, `dream`, `external_ops`, `recovery_ops`), `idempotency.rs`, `projections.rs`, `resources.rs`, `exec_runtime.rs`, `provenance.rs`, `types/` | Single-source-of-truth hexagonal application layer: 6 typed domain commands, `CommandSpecRegistry`, `Uuid::new_v5` + pure `blake3` idempotency & workspace snapshots, shared UI/MCP read projections, `brachis://` resource & lazy action-schema router, and `MultiExecRuntime` (Monty + Rhai). | Depends only on `brachis-core` and `brachis-sandbox`. |
| **`brachis-llm`** | `providers/` (13 backends + weighted ensemble + atomic `BudgetGuard`), `prompt/`, `judge.rs`, `runner.rs`, `ticket_consumer.rs` | Autonomous multi-branch evolution loop, isolated tempdir candidate staging, Reflexion retries, multi-file diff/rewrite synthesis, and LLM-as-Judge cascade blending. | Depends only on `brachis-api` and `brachis-core`. |
| **`brachis-mcp`** | `server.rs`, `resources.rs`, `prompts.rs`, `tasks.rs`, `skills_install.rs`, `lib.rs` (~1.5k LOC) | Thin `rmcp 3.17` protocol adapter over `brachis-api` exposing **strictly 6 tools** (`~8.1 KB` schema), 1 static + 16 templated `brachis://` resources, 3 prompts, async MCP tasks, secret-argument guard, DNS-rebinding checks, and embedded skill installer. | **Never** depends on `brachis-llm`; `stdio` writes JSON-RPC strictly to `stdout` and all logs strictly to `stderr`. |
| **`brachis-ui`** | `state/` (consuming `brachis_api::projections`), `api.rs`, `sse.rs`, `lib.rs`, `assets/` (`index.html`, `boot.js`, `styles.css`, `i18n.js`, `charts.js`, `arch_views.js`, `app.js`) | Read-only WAL SQLite observer, cross-process `PRAGMA data_version` SSE stream, Architecture & Synthesis diagnostics, interactive SVG island migration ring, and embedded dashboard. | **Never** depends on `brachis-llm` or `brachis-mcp`; zero `.innerHTML`, `eval(`, `document.write(`, or external asset URLs. |
| **`brachis-cli`** | `main.rs` (installs `MontyLimitedAllocator`), `commands/` (`init`, `run`, `tune`, `bench`, `status`, `inspect`, `migrate`, `replay`, `mcp`, `ui`, `init_skills`, `agent` -> `tools`/`call`/`resource`/`step` + 6 typed domain subcommands) | Unified user-facing binary (`brachis`) assembling all 21 CLI subcommands, MCP transport, and co-hosted live UI. | Thin imperative shell over the six library crates. |

### End-to-End Evolutionary Lifecycle

```mermaid
flowchart LR
  P0["0. Diagnose\n4-Phase Amdahl\nCompile vs. Solve"] --> P1["1. Route & Branch\n5-Regime Router\nW × R Git Worktrees\nStrategySupernet Authority"]
  P1 --> P2["2. Mutate & PreGate\nMulti-File Diff/Rewrite\nScope · Blocks · Novelty\nSoft Bytecode & Compliance"]
  P2 --> P3["3. Sandboxed Eval\nT1 -> T2 -> T3 Escalation\nEngine-Managed ABBA\nwait4 Net-CPU · Robust Audit"]
  P3 --> G1["4a. ValidMeasurement\nParent-Relative\nBandit & Lineage Update"]
  G1 --> G2["4b. SteppingStoneAdmit\nTakahama-Sakai Soft ε_t\nMAP-Elites · DnsPareto"]
  G2 --> G3["4c. ChampionPromote\nFull-Tier Only\nE-Process / Paired Yuen\nEpochFlatTop e-LOND"]
  G3 --> P5["5. Atomic Commit & TCI\nSingle SQLite Tx\nGateReceipt + Hunk TCI(h_k)\nSHA-256 Ledger + Blobs"]
  P5 -->|"Deferred Consolidation"| REPLAY["6. Dream Replay\n5-Point β Sweep on TraceEnv\nPromote iff AUC > Incumbent"]
  REPLAY --> P1
```

## Core Engine

### Adaptive Problem-Regime Routing & Role-Differentiated Islands
`AdaptiveArchController` monitors live telemetry (`compile_tax_pct`, per-instance VBS gap and cost CV, bitwise operator density, active tuner trials) and routes automatically across five regimes with hysteresis:

| Regime | Trigger Signal | Primary Strategy & Tooling Bias |
| --- | --- | --- |
| `cold_start_micro_constant` | `compile_tax_pct >= 18%` | `SigmoidMadWeighted` + surgical `Diff` / `M3Simplify` + strict AST parsimony |
| `combinatorial_search` | Default discrete search | `AdaptiveBoltzmann` lineage momentum + `E1Explore` / `Diff` / `Crossover` |
| `heterogeneous_portfolio` | Multi-instance VBS gap `>= 10%` or high cost CV | `ParetoFrequency` + 3-way structural merge + `brachis_synthesize(action="portfolio_dispatch")` |
| `bitwise_numeric_kernel` | High bitwise/word-op density | `AdaptiveBoltzmann` + `brachis_synthesize(action="eqsat_fuse")` + `M3Simplify` |
| `parametric_continuous` | Active late-stage TPE / GP-EGO sweeps | `SigmoidMadWeighted` + `M2Parameter` / `TpeSample` |

When `num_islands >= 3` and `role_specialized_islands = true`:
- **Island `0` (`champion_refinement`)**: focused diffs, simplification, and constant tuning around the incumbent champion.
- **Islands `1..N-2` (`orthogonal_exploration`)**: protected valley-crossing root incubation (`CleanWithChampionHistory` down to `0.65 × floor`, monotonic climb across steps `1..R`) so genuinely new algorithmic families mature before competing globally.
- **Island `N-1` (`synergistic_fusion`)**: ingests migrated elites and disjoint specialists for 3-way structural merging, crossover, and multi-specialist dispatcher synthesis.

### 3-Layer Orthogonal Gates, Takahama-Sakai Soft Margins & Engine-Managed ABBA
Every evaluated candidate clears three decoupled stages and emits a unified `GateReceipt` + counterfactual hunk attribution `TCI(h_k)`:
1. **`ValidMeasurement`**: Updates bandit completion counts, parent-relative reward (`parent_baseline`), and `AdaptiveBoltzmann` lineage weights without treating exploratory dips as arm failures. Unevaluated `pending` seeds never poison exact-SHA novelty dedup or emit false hard rejects, and evaluated seeds anchor `best_score` immediately.
2. **`SteppingStoneAdmit`**: Preserves branch-incubating intermediates, MAP-Elites behavioral elites, and `DnsPareto` winners using a Takahama-Sakai dynamic soft constraint threshold $\epsilon_t$ (`brachis-core::eval::soft_gate`), demoting non-syntax bytecode / AST-bloat / `require_measured_gain` violations into signed soft margins inspectable via `brachis_diagnose(action="gate_margins")` with optional fixed-allowlist `cel_predicate` checks.
3. **`ChampionPromote`**: Strictly requires `EvalTier::Full`, `guard_metrics` non-regression checks against the incumbent champion, null-model anti-cheat verification, optional scoped `robust_audit` (`run_robust_audit_scoped` reporting `checks_executed` vs. `checks_skipped` across real verification replicates, never inflating checks or comparing a score to itself), and a **single primary statistical promotion gate**: anytime-valid sequential `E-valuator` / predictable `aKelly` betting under ABBA optional stopping (default `max_abba_pairs = 12` = 6 blocks, gated by non-starving `ELondMode::EpochFlatTop { epoch_horizon: 40 }` online FDR invoked strictly on Tier-3 positive champion attempts and `InfoClockEProcess`), or fixed-sample paired Yuen trimmed *t*-test (`n >= 6`, e.g., `paired_abba_repeats = 3`) / paired *t*-test (`n < 6`) with Hodges-Lehmann shift > 0 (Wilcoxon signed-rank and Criterion-style Tukey `1.5×`/`3×` IQR outlier counts are reported diagnostically). Escalating a `Fast`/`Smoke` candidate (or one in `pending_confirm_ids`) to `Full` is automatically exempted from exact-SHA novelty rejection (emitting a soft `confirm_tier_escalation` warning without setting `is_artifact_retest`, while `brachis_evaluate` also accepts explicit `is_artifact_retest = true` and `database.disable_novelty_gate = true` skips exact-SHA dedup completely).

When `paired_interleaved_eval = true` and `paired_abba_repeats >= 1`, the Python evaluator bridge automatically interleaves `[B, C, C, B] × repeats` using the persisted champion staged in `BRACHIS_BASELINE_DIR` (mounted read-only at `/baseline` in Docker) whenever the user evaluator does not emit custom `paired_baseline_samples`.

### Four Pure-Rust Synthesis Engines
All four engines run inside `brachis-core` and persist atomically across restarts in SQLite (`portfolio_specialists`, `counterexample_archive`, `verified_primitives`):
- **Specialist Portfolio & Dispatcher (`brachis-core::portfolio`)**: Admits complementary specialists by marginal VBS gain, monotone submodular log-speedup, and exact Shapley value; applies `AutoFolio` pairwise regret LOOCV (`n >= 4`); supports small-`n` `min_leaf_support = 2` for `4 <= n <= 9`; segments slow residual instances via depth `<= 2` weighted CART; and synthesizes exact depth `<= 3` cost-sensitive dispatchers validated with deterministic stratified CV (emitting zero-dependency single-file inlined Python or Rust routers via `inlined_single_file_source`).
- **Dual-Oracle Adversarial CEGIS & Pure-Rust `oxiz` SMT (`brachis-core::cegis`)**: Runs reference vs. candidate programs under anytime process-group timeouts (both `stdin` and isolated subprocess `makefun_dir` protocols), pairs bitvector verification via pure-Rust `oxiz 0.3.5` (`QF_BV`) with falsifier fallback (`smt_check.rs`), tracks complexity regret and PEP 669 back-edges, shrinks failing witnesses via deterministic `ddmin` + numeric bisection, latches them into `cegis_smoke_cases.jsonl`, and archives SHA-256 deduplicated fixtures.
- **Evaluator-Aware Reformulation, `Sketch-IR` & MDL Primitive Bank (`brachis-core::reformulate`)**: Statically digests evaluator contracts (`EvaluatorInspector`), ranks 8 structural algorithmic morphisms while suppressing dead ends and sibling tabu, expands **6 `Sketch-IR` algorithmic template families** (auto-inferring target language from the run entrypoint when omitted), ships **13 built-in global KB micro-kernel cards**, and extracts AST-verified procedural helpers via top-down MDL anti-unification.
- **Multi-Language CST `aegraph` & Bounded Equality Saturation (`brachis-core::eqsat`)**: Parses `Python`/`Rust`/`C`/`C++`/`CUDA`/`Go` with `ast-grep 0.51` + `tree-sitter-cuda`, tracks Luminal `LoopStart`/`LoopEnd`/`FusionStart`/`FusionEnd` markers and `PreservedAnalysesCache`, runs `egglog 3.0.0` with interval + `Cvec` abstract interpretation and 4,096-valuation custom rule falsification, and splices rewritten blocks losslessly back into `optimized_source` (preserving Rust block syntax, destructured `for &(mk, _c)` loop binders, unsigned `trunc_rem`, and Python domination-checked preinits). Compiled targets (`NativeWord64`: Rust/C/C++/CUDA/Go) explicitly set `llvm_o3_equivalent = true` and report zero net runtime savings for LLVM `-O3`-canonical scalar algebra (`x * 2` vs `x << 1`, unsigned `x % 4` vs `x & 3`), claiming savings only for genuine LICM hoisting, dead-code elimination, or multi-use CSE; for `Python`, calibrated `CPythonBigInt` costs simplify `a & ~b` to `~`-free `((a | b) ^ b)` with automatic `:=` walrus CSE and empirical `verify_python` differential + `timeit` checks.

### Pure-Rust Hyperparameter Optimizers & Built-in Search Profiles
Sweep `# EVOLVE-PARAM(name, low=..., high=..., type=int|float|cat, step=...)` constants (use `low=`/`high=`, not `min=`/`max=`) directly inside source files with zero Python dependencies:
- **`sobol`** (low-discrepancy quasi-random sequence with persistent cursor), **`tpe`** (multivariate KDE Tree-structured Parzen Estimator), **`cmaes`** (Covariance Matrix Adaptation), **`nsga2`** (non-dominated sorting multi-objective optimizer), and **`gp-ego`** (Gaussian-process Bayesian optimization, enabled by default in `brachis-cli`).

Select a base search mode via `--preset <NAME>` or `preset = "..."` in `brachis.toml` (4 orthogonal modes with full backward-compatible aliases for all 12 legacy preset names):

| Orthogonal Mode | Archive & Topology | Parent Selector | Primary Use Case |
| --- | --- | --- | --- |
| `adaptive` *(default)* | MAP-Elites + Directional Pareto + Role-Specialized Islands | `AdaptiveBoltzmann` / `SigmoidMadWeighted` (`AdaEvolve` UCB) | General-purpose optimization with gap-ratio `eta` routing, Takahama-Sakai soft gates, paired Hedged-EB/Yuen gates, and deferred Dream replay |
| `breakthrough` | Progressive-widening `MctsTree` + `AdaEvolveRing` | `NormUctLinearDecay` | Large algorithmic gaps (`eta > 1.35x`) with forced 2-stage `PlanSearch` sketches and valley-crossing incubation |
| `micro_kernel` | Objective Pareto + Elitist Island Ring + `InfoClockEProcess` | `SigmoidMadWeighted` | High compile-tax / CPython 3.13 16-slot bytecode & `ast-grep` + `egglog 3.0` kernel pushing |
| `portfolio` | MAP-Elites + Directional Pareto | `ParetoFrequency` + `ThompsonSampler` | Multi-instance heterogeneous specialist synthesis & single-file inlined dispatcher routing |

## MCP Server & Coding Agents

Install the bundled [`brachis-mcp`](./skills/brachis-mcp/SKILL.md) skill across Antigravity, Claude Code, Codex, and Cursor:

```bash
brachis init-skills --target all --scope global
# Or install into the current project workspace only:
brachis init-skills --target all --scope project
```

Register `brachis` in your MCP client (`stdio` keeps `stdout` strictly pure JSON-RPC; HTTP `/mcp` enforces loopback binding and Host/Origin DNS-rebinding checks):

```json
{
  "mcpServers": {
    "brachis": {
      "command": "brachis",
      "args": ["mcp", "--transport", "stdio"],
      "env": { "BRACHIS_LOG": "warn" }
    }
  }
}
```

**Codex CLI** (`~/.codex/config.toml`):

```toml
[mcp_servers.brachis]
command = "brachis"
args = ["mcp", "--transport", "stdio"]
env = { BRACHIS_LOG = "warn" }
```

### 6 Canonical Domain Tools (`~8.1 KB` `tools/list`, -95.4% Schema Footprint)

| Tool | Actions | Purpose |
| --- | --- | --- |
| **`brachis_workspace`** | `capabilities`, `init`, `status`, `list_runs`, `search_archive`, `snapshot`, `rollback`, `export_champion` | Run initialization (auto-derives `workspace_dir` from `config_path`, supports `[evaluator].command` native seed eval), full atomic BLAKE3 `FullRunSnapshot` snapshots/rollback + live `Governor` reload, archive search, verified export |
| **`brachis_evolve`** | `ask_ticket`, `submit_ticket`, `submit_observations`, `freeze_proposal`, `commit_external`, `checkout_branch`, `dream_replay`, `consolidate_dream`, `promote_policy`, `supernet_op`, `record_insight`, `record_usage`, `release_ticket`, `handoff_brief` | Ticket loop, 2-stage PlanSearch observations, isolated Git branch worktrees, IPS/ESS-gated offline Dream-RSI replay & consolidation, `SearchSpine`/`StrategySupernet` operations, external evaluation commits |
| **`brachis_evaluate`** | `t1_contract`, `t2_racing`, `t3_full_bench`, `probe_env`, `precheck`, `profile_task`, `review_measurement` | Tiered evaluation (`async_mode` / `poll_job`), zero-budget `precheck`, 4-phase profiling, optional scoped `robust_audit` (`checks_executed` / `checks_skipped`) |
| **`brachis_synthesize`** | `sketch_expand`, `eqsat_fuse`, `cegis_verify`, `portfolio_dispatch`, `extract_primitives`, `tpe_suggest` | `Sketch-IR` 6-family templates, `ast-grep` + `egglog 3.0` lossless CST splicing (with `llvm_o3_equivalent` honesty), dual-oracle + `oxiz` `QF_BV` CEGIS, Hydra/AutoFolio dispatchers, MDL primitives, TPE suggestions |
| **`brachis_diagnose`** | `counterfactual_tci`, `gate_margins`, `lineage_diff`, `recovery_state`, `receipt`, `events_since`, `replay` | Read-only diagnostics: empirical single-hunk `TCI(h_k)` (`empirical_score_delta`, `salvageable_hunks`), soft $\epsilon_t$ margins + `GateReceipt`s + `cel_predicate`, lineage diffs, ledger replay |
| **`brachis_exec`** | `language` or `action` alias: `"python" \| "monty"` (Monty sandbox) or `"rhai"` (default) | Bounded Code Mode composing domain calls (`workspace`, `evolve`, `evaluate`, `synthesize`, `diagnose`, `call`, `read_resource`, `log`) in one turn with zero filesystem/network access |

- **1 Static + 16 Templated Read-Only `brachis://` Resources**:
  - Static: `brachis://workspace/config`.
  - Core & Lazy Schemas: `brachis://runs/{id}/status{?lines}`, `brachis://runs/{id}/supernet/dag{?lines}`, `brachis://runs/{id}/archives/{island}/pareto{?lines}`, `brachis://runs/{id}/ledger/receipts/{ticket_id}{?lines}`, `brachis://runs/{id}/events{?lines}`, `brachis://tools/schemas`, `brachis://tools/{tool}/{action}/schema`.
  - Artifact Slicing (`?lines=start-end`): `runs/{id}/summary{?lines}`, `runs/{id}/insights{?lines}`, `runs/{id}/programs/{cid}/{source,diff,profile,log,artifacts}{?lines}`, `docs/evaluator-contract`.
- **3 Built-in Prompts**: `/evolve_kernel`, `/diagnose_rejection`, `/audit_champion`.
- **Headless Zero-API-Key CLI Parity**: Direct typed commands (`brachis workspace|evolve|evaluate|synthesize|diagnose|exec`) plus generic helpers (`brachis tools`, `brachis call`, `brachis resource`, `brachis step`).
- **Cross-Process Resilience, Dry-Run & Security**: Every tool supports `dry_run: true` (validating required fields before previewing idempotency keys), returns structured `valid_values` / `did_you_mean` hints on unknown actions, auto-resumes persisted runs transparently from SQLite after restarts, and rejects credential/secret keys in raw JSON arguments before execution.

## Configuration

`Brachis` uses a strongly typed `brachis.toml` schema automatically loaded by both CLI runs and MCP `brachis_workspace(action="init")` (overridable via `config_path` or explicit tool arguments). Flat top-level aliases for `[metrology]` keys (`rival_steady_ms`, `aspiration_target_ms`, `max_abba_pairs`, `enforce_bytecode_quotas`, `bytecode_warn_hot_locals`, `bytecode_require_bench_hot_locals`, `bytecode_hard_max_hot_locals`, `futility_alpha`, `futility_se_z`, `enable_online_fdr`, `enforce_change_manifest`, `max_compile_tax_bytes`) and top-level `guard_metrics` normalize cleanly into `[metrology]` / `[evaluator]`. Existing YAML configs or checkpoint directories can be converted via `brachis migrate <INPUT> -o brachis.toml`:

```toml
preset = "adaptive"
max_iterations = 80
target_score = 0.98
early_stopping_patience = 12
convergence_threshold = 0.001
early_stopping_metric = "combined_score"
candidate_paths = ["src/kernel.py", "src/helpers.py"]

[llm]
api_base = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
temperature = 0.7
top_p = 0.95
max_tokens = 4096
timeout_secs = 120
retries = 3

[[llm.models]]
provider = "openai"
name = "gpt-5"
api_base = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
weight = 1.0

[database]
num_islands = 4
feature_dimensions = ["complexity", "diversity"]
feature_bins = 8

[dream]
enable_dream_replay = true
branch_width = 4
refine_steps = 3
baseline_mode = "clean_with_champion_history"
use_shared_trace_pool = true

[adaptive_arch]
enabled = true
saturation_patience = 24
urgent_migration_cooldown = 4
role_specialized_islands = true

[evaluator]
sandbox_mode = "local" # local | trusted_host | docker
paired_interleaved_eval = true
paired_abba_repeats = 2 # default 2 => n=4 fixed-sample paired-t; set 3 => n=6 paired Yuen (or sequential ABBA e-process/aKelly up to max_abba_pairs = 12)
compliance_mode = "auto" # auto | makefun_strict | off
max_ast_bloat_ratio = 0.25
# Max allowed relative regression vs. incumbent champion (0.25 => +25% max latency regression)
guard_metrics = { max_case_ms = 0.25 }
cascade_evaluation = true
cascade_thresholds = [0.5, 0.75, 0.9]
parallel_evaluations = 4
use_llm_feedback = false

[prompt]
diff_based_evolution = true
full_rewrite_probability = 0.15
# MCP `brachis_workspace(action="init")` defaults `max_code_length` to 262144 bytes (256 KiB) for multi-file
# workspaces unless explicitly set here or in tool parameters.
max_code_length = 262144
```

## CLI Reference

All **21 subcommands** accept global `--log-level <LEVEL>` (`BRACHIS_LOG`, default `info`, written strictly to `stderr`):

| Command | Purpose | Key Flags |
| --- | --- | --- |
| `brachis init [DIR]` | Scaffold `brachis.toml` and starter evaluation harness | `--preset`, `--makefun`, `--name`, `--force` |
| `brachis run [PROGRAM] [EVALUATOR]` | Execute autonomous evolutionary optimization | `-c/--config`, `-o/--output`, `-t/--target-score`, `--preset`, `--iterations`, `--concurrency`, `--resume`, `--run-id`, `--with-ui`, `--ui-bind`, `--provider`, `--model`, `--primary-model`, `--secondary-model`, `--api-base`, `--max-budget-usd`, `--max-total-tokens`, `--state-dir`, `--sandbox <local\|trusted-host\|docker>`, `--docker-image`, `--makefun-manifest`, `--candidate-files`, `--evaluator-args`, `--enforce-change-manifest`, `--dry-run` |
| `brachis tune <TARGET>` | Sweep `# EVOLVE-PARAM(name, low=..., high=..., type=int, step=...)` constants in pure Rust (`low=`/`high=`, not `min=`/`max=`) | `--eval-cmd`, `--algo <sobol\|tpe\|cmaes\|nsga2\|gp-ego>`, `--trials`, `--startup-trials`, `--objectives`, `--seed`, `--write-best`, `--json` |
| `brachis bench --entry <PATH>` | `wait4` net-CPU benchmark, 4-phase Amdahl decomposition, oracle & A/B stats | `--compare`, `--decompose`, `--input`, `--interpreter`, `--warmup`, `--repeats`, `--null-repeats`, `--timeout-secs`, `--oracle`, `--alpha`, `--sandbox <local\|trusted-host\|docker>`, `--docker-image`, `--makefun-manifest`, `--verify-compliance`, `--json` |
| `brachis status` | Inspect run progress, archive elites & spend | `--state-dir`, `--run-id`, `--json` |
| `brachis inspect` | Inspect candidate source, multi-file diff, insights or ledger events | `--state-dir`, `--run-id`, `--candidate`, `--insights`, `--code`, `--diff`, `--events <N>`, `--json` |
| `brachis migrate <INPUT>` | Convert YAML/TOML configs or checkpoint directories (`metadata.json` + `programs/`) | `-o/--output` |
| `brachis replay <PATH>` | Replay and verify SHA-256 hash-chained `ledger.jsonl` or SQLite `brachis.db` | `--until-seq`, `--verify`, `--json` |
| `brachis mcp` | Start the 6-tool MCP adapter (`stdio` or Streamable `http`) | `--transport <stdio\|http>`, `--state-dir`, `--bind`, `--with-ui`, `--stateless`, `--legacy-session-mode <true\|false>` |
| `brachis ui` | Launch embedded real-time Web UI dashboard | `--dir`, `--bind`, `--poll-ms`, `--run-id` |
| `brachis init-skills` | Install bundled `brachis-mcp` skill & print client config snippets | `--target <all\|antigravity\|claude\|codex\|cursor>`, `--scope <global\|project>`, `--project-dir`, `--skills-dir` |
| `brachis workspace` / `evolve` / `evaluate` / `synthesize` / `diagnose` / `exec` | Direct typed CLI subcommands for all 6 `brachis-api` domains | `--action`, `--run-id`, `--state-dir`, `--dry-run`, `--json` (`--language` / `--script` on `exec`) |
| `brachis tools` / `call` / `resource` / `step` | Headless zero-API-key parity over the 6 domain commands & `brachis://` resources | Tool name + `--args '{...}'` / `--args-file` / URI + `--json` |

## LLM Backends

All 13 backends enforce atomic pre-call `BudgetGuard` ceilings (`--max-budget-usd`, `--max-total-tokens`, persisted across `--resume`) and compose inside weighted `EnsembleProvider` pools:

| Backend (`ProviderKind`) | Default Endpoint / Transport | Capabilities |
| --- | --- | --- |
| `openai` | `https://api.openai.com/v1` | Chat Completions, Embeddings, reasoning effort, 429 retry |
| `openai_responses` | `https://api.openai.com/v1` | Responses API |
| `anthropic` | `https://api.anthropic.com` | Prompt caching & extended thinking |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | OpenAI-compatible Gemini endpoint |
| `openrouter` | `https://openrouter.ai/api/v1` | Multi-vendor routing |
| `deepseek` | `https://api.deepseek.com/v1` | DeepSeek API |
| `ollama` | `http://localhost:11434/v1` | Local Ollama server |
| `mlx` | `http://127.0.0.1:8080/v1` | Local Apple Silicon MLX-LM server |
| `claude_code` | Headless CLI subprocess | NDJSON streaming + process-group timeout reap |
| `codex_exec` | Headless `codex exec --json` | Sandboxed CLI execution + reasoning effort |
| `codex_app_server` | JSON-RPC 2.0 `app-server` | Auto-declines interactive approvals |
| `copilot_cli` | GitHub Copilot CLI | Per-call credit hard stop + reasoning effort |
| `manual` | Local file queue (`extra.queue_dir`) | Human-in-the-loop or external agent handoff |

Any other OpenAI-compatible server (vLLM, Groq, LiteLLM) works through `openai` with `--api-base`.

## Embedded Live Dashboard

Launch `brachis ui --dir .brachis`, or append `--with-ui` to `brachis run` or `brachis mcp --transport http` to share one loopback port. All frontend assets (`index.html`, `styles.css`, `i18n.js`, `charts.js`, `arch_views.js`, `app.js`) are compiled into the binary via `rust-embed` under strict CSP (`default-src 'self'`, `X-Frame-Options: DENY`, `nosniff`, `no-referrer`, `no-store`):

- **7 Real-Time Views**: `Overview` (champion curve + 4-phase Amdahl breakdown), `Architecture & Synthesis` (live ProblemRegime timeline, PES causal digest, specialist portfolio, AST-verified primitives, CEGIS counterexamples), `MAP-Elites` (interactive behavior grid), `Pareto` (direction-aware `(↑)`/`(↓)` frontier scatter & table), `Lineage` (multi-branch ancestor tree + multi-file Unified/Split Diff + candidate inspector), `Islands` (interactive SVG role-differentiated migration ring), and `Bandit` (arm reliability + dead-end paradigm ledger), with instant **EN / 中文** toggling.
- **12 Read-Only REST Routes + SSE**: `/api/health`, `/api/runs`, `/api/runs/{id}/snapshot`, `/api/runs/{id}/architecture`, `/api/runs/{id}/programs/{pid}`, `/api/runs/{id}/diff/{pid}`, `/api/runs/{id}/map-elites`, `/api/runs/{id}/pareto`, `/api/runs/{id}/tree`, `/api/runs/{id}/bandit`, `/api/runs/{id}/migrations`, `/api/runs/{id}/insights`, and `/events`.

## Verification

Run the full CI verification suite (formatting, `clippy -D warnings`, workspace + `--features gp-ego` tests, golden-vector parity coverage, architecture/security/`≤ 2,000`-LOC/wired-config/zero-silent-discard lints, CEM property suites, git hygiene, statistical calibration self-tests, and live HTTP/SSE/stdio/skills smoke checks):

```bash
./scripts/ci_check.sh          # Standard gate
./scripts/ci_check.sh --full   # Extended gate with live binary, MCP & Web UI smoke checks
```

## License

Licensed under the [Apache-2.0 License](./Cargo.toml).
