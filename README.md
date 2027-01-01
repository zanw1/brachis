<div align="center">

# Brachis

**Autonomous algorithm discovery and statistically verified code optimization in Rust.**

*Problem-adaptive multi-island evolution · Unified True Supernet · Physical Git branch worktrees · 3-layer anytime-valid gates · Four native synthesis engines · 31-tool MCP server · Headless CLI parity · Embedded zero-Node Web UI*

[![Rust 2024](https://img.shields.io/badge/Rust-2024_%28%E2%89%A51.90%29-0F766E?logo=rust&logoColor=white)](./Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-1E40AF)](./Cargo.toml)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25-1F2937)](./crates/brachis-mcp)
[![Zero-Node UI](https://img.shields.io/badge/Dashboard-Embedded_Zero--Node-B45309)](./crates/brachis-ui)

**English** | [简体中文](./README_CN.md)

[Highlights](#highlights) · [Benchmarks](#benchmarks) · [Quickstart](#quickstart) · [Architecture](#architecture) · [Core Engine](#core-engine) · [MCP & Agents](#mcp-server--coding-agents) · [Configuration](#configuration) · [CLI Reference](#cli-reference) · [Live Dashboard](#embedded-live-dashboard) · [Verification](#verification)

</div>

---

`Brachis` (`evolve`) is a single-binary Rust engine for discovering faster algorithms, refactoring multi-file codebases, and optimizing performance-critical kernels with microsecond net-CPU telemetry and formal statistical promotion gates.

One deterministic Rust kernel powers **three first-class workflows**:

- **Autonomous CLI runner (`brachis run`)** driving 13 LLM providers with budget ceilings, reflective multi-file diffs, and automated hyperparameter sweeps.
- **Low-context MCP server (`brachis mcp`) & headless CLI parity** exposing **31 pure Workspace-First tools** (including `brachis_supernet`), 8 line-sliced `brachis://` resources, and 3 prompts — directly callable with zero API key via `brachis tools`, `brachis call`, `brachis resource`, and `brachis step` — so coding agents edit files in isolated Git worktrees at `<400` tokens per turn.
- **Embedded live Web UI (`brachis ui`)** streaming real-time telemetry from crash-safe WAL SQLite and SHA-256 hash-chained lineage storage with zero Node or external frontend dependencies.

```bash
# Build the native binary (Rust >= 1.90, edition 2024)
cargo build --release

# Scaffold a project, decompose compile vs. solve overhead, and start optimizing
brachis init my-opt --preset hybrid --name kernel-sprint
brachis bench --entry ./src/solver.py --decompose
brachis run -c my-opt/brachis.toml --candidate-files src/solver.py --iterations 60 --with-ui
```

## Highlights

Single-file iterative tuning loops break down in four predictable ways: overwriting one working copy traps search in local optima, benchmark jitter promotes lucky outliers into false champions, fixed search heuristics stall as workloads shift, and unguarded edits accumulate bloated code that regresses out-of-sample. `Brachis` addresses all four at the systems level:

- **Problem-Adaptive Regime Routing**: Continuously inspects compile/import tax (`compile_tax_pct`), multi-instance cost heterogeneity (Virtual Best Solver gap and CV), bitwise operator density, and active constant-tuning trials to switch across **5 search regimes** (`cold_start_micro_constant`, `combinatorial_search`, `heterogeneous_portfolio`, `bitwise_numeric_kernel`, `parametric_continuous`) with hysteresis, updating parent selection, variation weights, and saturation advice (`continue`, `pivot_paradigm`, `switch_regime`, `stop_saturated`).
- **Physical `W × R` Git Worktrees & Role-Differentiated Islands**: Materializes competing algorithmic hypotheses in isolated Git branch worktrees (`.brachis/runs/<run_id>/branches/b<idx>/`) backed by a 9-state semantic direction catalog that separates conceptual dead ends from recoverable implementation bugs. Multi-island runs specialize Island `0` for champion refinement, Islands `1..N-2` for valley-crossing orthogonal exploration, and Island `N-1` for synergistic fusion, with both periodic and stagnation-triggered urgent cross-island migration.
- **Unified True Supernet (`brachis-core::supernet`)**: Unifies a `lightweight_bandit` default fast-path (with `full_telemetry` opt-in for Energy-Based Reasoner `EBR` on the unit-RMS sphere + SXM 75% niche pool), deterministic `ASG/FSM-D/Hier-IB` trace automaton, `MaAS/AgentConductor` 14-operator DAG policy, and `SeaEvo/Evade/DGM` strategy space — persisted under `true_supernet_state` and controlled via `brachis_supernet` (8 actions: `inspect`, `gepa_merge`, `mcts_thought_align`, `evolve_strategy`, `reset_window_monitor`, `commit_paradigm`, `release_ticket`, and deterministic zero-LLM `vary_candidate` supporting `gepa_merge`/`perturb_params`/`aegraph_simplify` with branch worktree staging).
- **3-Layer Orthogonal Acceptance & Anytime-Valid Statistics**: Decouples *valid measurement* (parent-relative bandit rewards), *stepping-stone preservation* (quality floor, `+25%` AST bloat guard, tiered bytecode `require_measured_gain`, MAP-Elites cells, direction-aware Pareto frontiers), and *global champion promotion* (strictly `EvalTier::Full` with engine-managed `[B, C, C, B] × repeats` paired ABBA interleaving, a single primary promotion gate — anytime-valid sequential `E-valuator` / predictable `aKelly` betting under optional stopping with default `max_abba_pairs = 12`, or fixed-sample paired Yuen trimmed *t*-test at `n >= 6` / paired *t*-test at `n < 6` with Hodges-Lehmann shift > 0 plus Tukey `1.5×`/`3×` IQR outlier tagging — `ShiryaevRobertsDetector`/`CusumEDetector` anchor drift recalibration, `e-LOND` online FDR control, `guard_metrics` regression ceilings, end-to-end structured `gate_diagnostics`, Proxy Mirage Guard, and null-model anti-cheat hard stops).
- **Four Native Pure-Rust Synthesis Engines**: Specialist portfolio selection & exact depth `≤ 3` cost-sensitive decision-tree dispatchers (marginal VBS, exact Shapley attribution, `AutoFolio` pairwise regret LOOCV for `n >= 4`, small-`n` `min_leaf_support = 2` for `4 <= n <= 9`, depth `≤ 2` residual CART, and single-file inlined Python/Rust code emission); dual-oracle adversarial CEGIS (`target_path`/`source_path` alias) with `ddmin` + numeric bisection counterexample shrinking and latched smoke cases; static evaluator-contract digestion, **13 built-in global KB micro-kernel cards**, & AST-verified procedural MDL primitive extraction; and multi-language Cranelift-style `aegraph` (`Python`/`Rust`/`C`/`C++`/`CUDA`/`Go`) + bounded `egglog 3.0.0` equality saturation with shared-subterm DAG extraction, automatic `:=` walrus CSE, and empirical Python 3.13 verification (`verify_python`).
- **PES Causal Diagnostics & Offline Policy Replay**: Emits structured `Plan → Execute → Evaluate → Summarize` post-evaluation digests alongside scale-invariant `AdaptiveBoltzmann` lineage momentum, and evaluates candidate Rhai/controller policies offline across a 5-point budget sweep (β ∈ `{0.0, 0.25, 0.5, 0.75, 1.0}`) on `TraceEnv` before hot-swapping.
- **Single-Binary Systems Engineering**: Zero-Python core, process-group `wait4` net-CPU timing with grandchild reaping, deadlock-free `gate → slot → host` cross-process slot-pool isolation, macOS Seatbelt / Linux `rlimit` / hardened Docker (`--read-only`, `--cap-drop=ALL`, container `RUSAGE_CHILDREN` + `minflt`) sandboxes, pure-Rust `# EVOLVE-PARAM` tuners (`sobol`, `tpe`, `cmaes`, `nsga2`, `gp-ego`) with per-file source patching, atomic single-transaction WAL SQLite, and strict compile-time crate boundaries.

## Benchmarks

### End-to-End Algorithmic Discovery (Unseen Holdouts)

Evaluated across heterogeneous NP-hard benchmark suites with independent 7-round interleaved paired A/B timing against unmodified baselines and **100% exact oracle verification** on every unseen holdout instance:

| Problem Suite | Baseline Median | Discovered Champion | Unseen Speedup | Oracle Parity | Key Discovered Mechanisms |
| --- | ---: | ---: | ---: | :---: | --- |
| **Exact Minimum Graph Coloring** | `38.70 ms` | `0.386 ms` | **100.15×** | `16/16` exact | DSATUR ordering + clique lower bound + structural Mycielski solver + exact tree/bipartite DP |
| **Exact Weighted Max Independent Set** | `105.93 ms` | `2.14 ms` | **49.57×** | `16/16` exact | Exact degree-0/1/2 graph kernelization + connected-component split + weighted tree DP + bitset B&B |
| **Exact Weighted Min Set Cover** | `23.72 ms` | `2.44 ms` | **9.70×** | `16/16` exact | Forced-element & dominated-set reductions + bitmask branch-and-bound with LP/greedy lower bounds |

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

Requires Rust `>= 1.90` (edition 2024). Gaussian-process Bayesian optimization (`gp-ego`) is enabled by default in `brachis-cli`:

```bash
# Clone and build the optimized release binary
git clone https://github.com/zanw1/brachis.git
cd Brachis
cargo build --release

# Or install `evolve` directly into ~/.cargo/bin
cargo install --path crates/brachis-cli

# Install the bundled MCP workflow skill for coding agents
brachis init-skills --target all --scope global
```

## Quickstart

```bash
# 1. Scaffold configuration and starter evaluator harness
brachis init my-opt --preset hybrid --name kernel-sprint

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

# 6. Serve the 31-tool MCP server + live dashboard over loopback HTTP (or run headless via `brachis tools/call/resource/step`)
brachis mcp --transport http --bind 127.0.0.1:8787 --with-ui
```

### Starter Examples

- [examples/hello_python_opt](./examples/hello_python_opt/README.md) — Naive `O(Q * N)` Python range-sum baseline (`~50x` speedup target) ready for `brachis step` / MCP.
- [examples/hello_rust_kernel](./examples/hello_rust_kernel/README.md) — Rust bitmask kernel demonstrating `aegraph` LICM + `egglog` strength reduction.
- [examples/hello_cpp_cuda_kernel](./examples/hello_cpp_cuda_kernel/README.md) — C++ & CUDA `__global__`/`__device__` kernels demonstrating multi-language `aegraph`/`eqsat` lifting.

## Architecture

`Brachis` is structured as five strictly bounded Rust crates. Compile-time architecture lints (`arch_lints`) enforce crate isolation, zero `too_many_arguments` overrides, zero internal versioned symbols, and a hard `≤ 2,000`-line modularization ceiling across every source, test, script, and frontend file.

### Workspace Topology & Enforced Boundaries

```mermaid
flowchart TB
  CLI["brachis-cli\nSingle Binary · 15 Commands"]
  CORE["brachis-core\nDeterministic Evolutionary & Synthesis Kernel"]
  LLM["brachis-llm\n13 Backends · AutonomousRunner · Judge"]
  MCP["brachis-mcp\nrmcp 3.17 · 31 Tools · 8 Resources · 3 Prompts"]
  UI["brachis-ui\nAxum · 12 REST Endpoints · SSE · Embedded Assets"]

  CLI --> CORE
  CLI --> LLM
  CLI --> MCP
  CLI --> UI

  LLM --> CORE
  MCP --> CORE
  UI --> CORE

  AGENTS["Coding Agents\n(stdio JSON-RPC or HTTP /mcp)"] <--> MCP
  BROWSER["Live Browser Dashboard\n(Strict CSP · EN / 中文)"] <--> UI
  CORE --> STORAGE[("Atomic WAL SQLite\n+ SHA-256 ledger.jsonl\n+ Content-Addressed blobs/\n+ Git Branch Worktrees")]
```

| Crate | Key Modules | Responsibility | Enforced Boundary (`arch_lints`) |
| --- | --- | --- | --- |
| **`brachis-core`** | `governor/` (modularized acceptance, pregate, commit, handle, handoff, recovery, `gate_diagnostics.rs`, `adaptive_arch.rs`), `portfolio/`, `cegis/`, `reformulate/` (incl. `primitive_verifier.rs`, `procedural_norm.rs`), `eqsat/` (incl. `multilang_lift.rs`, `parser.rs`), `archive/` (MAP-Elites, directional Pareto, MCTS, islands, Lexicase), `selection/` (bandits, `operator_bandit.rs`, `boltzmann.rs`, paradigm scheduler, Rhai sandbox), `dream/` (`BranchGrid`, 9-state `DirectionCatalog`, `TraceEnv`), `eval/` (`slot_pool.rs`, `tiered_racing.rs`, `bridge_telemetry.rs`, timing, Amdahl, statistical gates, Seatbelt/rlimit/Docker), `tuner/`, `code/` (incl. `local_variation.rs`), `storage/` | Pure-Rust deterministic kernel, adaptive regime router, 4 synthesis engines, Git branch worktrees, paired statistical gates, offline replay evaluator, and atomic persistence. | Zero Python runtime dependency; zero LLM network dependency; single-transaction atomic commits. |
| **`brachis-llm`** | `providers/` (13 backends + weighted ensemble + atomic `BudgetGuard`), `prompt/` (sampler, contrastive/3-stage reflector, templates), `judge.rs`, `runner.rs` | Autonomous multi-branch evolution loop, Reflexion retries, multi-file diff/rewrite synthesis, and LLM-as-Judge cascade blending. | Depends only on `brachis-core`. |
| **`brachis-mcp`** | `backend/engine/` (modularized `evaluate.rs`, `init_status.rs`, `next_task.rs`, `probe_tpe.rs`, `supernet_ops.rs`, `synthesis/`, `external_ops.rs`, `recovery_ops.rs`, `probe_docker.rs`), `tools.rs`, `resources.rs`, `prompts.rs`, `types.rs`, `types_adaptive.rs`, `types_external.rs`, `types_recovery.rs`, `types_supernet.rs`, `types_synthesis.rs`, `server.rs`, `tasks.rs`, `skills_install.rs` | Workspace-first 31-tool MCP server (`stdio` and Streamable HTTP `/mcp`), unified `brachis_supernet` control plane, recoverable external evaluations, lease/receipt recovery, transparent SQLite auto-resume, binary staleness checks, secret-argument guard, DNS-rebinding checks, and skill installer. | **Never** depends on `brachis-llm`; `stdio` writes JSON-RPC strictly to `stdout` and all logs strictly to `stderr`. |
| **`brachis-ui`** | `state/` (7 modules incl. `architecture.rs`), `api.rs`, `sse.rs`, `lib.rs`, `assets/` (`index.html`, `boot.js`, `styles.css`, `i18n.js`, `charts.js`, `arch_views.js`, `app.js`) | Read-only WAL SQLite observer, cross-process `PRAGMA data_version` SSE stream, Architecture & Synthesis diagnostics, interactive SVG island migration ring, and embedded dashboard. | **Never** depends on `brachis-llm` or `brachis-mcp`; zero `.innerHTML`, `eval(`, `document.write(`, or external asset URLs. |
| **`brachis-cli`** | `commands/` (`init`, `run`, `shell_eval`, `tune`, `bench`, `status`, `inspect`, `migrate`, `replay`, `ui`, `init_skills`) | Unified user-facing binary assembling CLI workflows, MCP transport, and co-hosted live UI. | Thin imperative shell over the four library crates. |

### End-to-End Evolutionary Lifecycle

```mermaid
flowchart LR
  P0["0. Diagnose\n4-Phase Amdahl\nCompile vs. Solve"] --> P1["1. Route & Branch\n5-Regime Router\nW × R Git Worktrees\n9-State Directions"]
  P1 --> P2["2. Mutate & PreGate\nMulti-File Diff/Rewrite\nScope · Blocks · Novelty\nBloat & Compliance"]
  P2 --> P3["3. Sandboxed Eval\nFast -> Full Escalation\nEngine-Managed ABBA\nwait4 Net-CPU · Oracle"]
  P3 --> G1["4a. ValidMeasurement\nParent-Relative\nBandit & Lineage Update"]
  G1 --> G2["4b. SteppingStoneAdmit\nR-Step Incubation\nMAP-Elites · Pareto"]
  G2 --> G3["4c. ChampionPromote\nFull-Tier Only\nE-Process / Paired Yuen · Guard"]
  G3 --> P5["5. Atomic Commit\nSingle SQLite Tx\nSHA-256 Ledger + Blobs"]
  P5 -->|"Cycle End"| REPLAY["6. PES Digest & Replay\n5-Point β Sweep on TraceEnv\nPromote iff AUC > Incumbent"]
  REPLAY --> P1
```

## Core Engine

### Adaptive Problem-Regime Routing & Role-Differentiated Islands
`AdaptiveArchController` monitors live telemetry (`compile_tax_pct`, per-instance VBS gap and cost CV, bitwise operator density, active tuner trials) and routes automatically across five regimes with hysteresis:

| Regime | Trigger Signal | Primary Strategy & Tooling Bias |
| --- | --- | --- |
| `cold_start_micro_constant` | `compile_tax_pct >= 18%` | `SigmoidMadWeighted` + surgical `Diff` / `M3Simplify` + strict AST parsimony |
| `combinatorial_search` | Default discrete search | `AdaptiveBoltzmann` lineage momentum + `E1Explore` / `Diff` / `Crossover` |
| `heterogeneous_portfolio` | Multi-instance VBS gap `>= 10%` or high cost CV | `ParetoFrequency` + 3-way structural merge + `brachis_portfolio_dispatch` |
| `bitwise_numeric_kernel` | High bitwise/word-op density | `AdaptiveBoltzmann` + `brachis_eqsat_optimize` + `M3Simplify` |
| `parametric_continuous` | Active late-stage TPE / GP-EGO sweeps | `SigmoidMadWeighted` + `M2Parameter` / `TpeSample` |

When `num_islands >= 3` and `role_specialized_islands = true`:
- **Island `0` (`champion_refinement`)**: focused diffs, simplification, and constant tuning around the incumbent champion.
- **Islands `1..N-2` (`orthogonal_exploration`)**: protected valley-crossing root incubation (`CleanWithChampionHistory` down to `0.65 × floor`, monotonic climb across steps `1..R`) so genuinely new algorithmic families mature before competing globally.
- **Island `N-1` (`synergistic_fusion`)**: ingests migrated elites and disjoint specialists for 3-way structural merging, crossover, and multi-specialist dispatcher synthesis.

### 3-Layer Orthogonal Gates & Engine-Managed ABBA
Every evaluated candidate clears three decoupled stages:
1. **`ValidMeasurement`**: Updates bandit completion counts, parent-relative reward (`parent_baseline`), and `AdaptiveBoltzmann` lineage weights without treating exploratory dips as arm failures.
2. **`SteppingStoneAdmit`**: Preserves branch-incubating intermediates, MAP-Elites behavioral elites, and direction-aware Pareto winners while enforcing `stepping_stone_min_score_ratio` (`0.85` default), `max_ast_bloat_ratio` (`+25%` AST growth requires `>= 0.5%` gain), and tiered bytecode `require_measured_gain` (hot inner-loop locals expanded into `25..=32` above parent must prove positive measured gain).
3. **`ChampionPromote`**: Strictly requires `EvalTier::Full`, `guard_metrics` non-regression checks against the incumbent champion, null-model anti-cheat verification, and a **single primary statistical promotion gate**: anytime-valid sequential `E-valuator` / predictable `aKelly` betting under ABBA optional stopping (default `max_abba_pairs = 12` = 6 blocks, gated by `e-LOND` online FDR and `InfoClockEProcess`, with a `racing_deadline` diagnostic if `abba_administrative_stop` halts early), or fixed-sample paired Yuen trimmed *t*-test (`n >= 6`, e.g., `paired_abba_repeats = 3`) / paired *t*-test (`n < 6`) with Hodges-Lehmann shift > 0 (Wilcoxon signed-rank and Criterion-style Tukey `1.5×`/`3×` IQR outlier counts are reported diagnostically). Escalating a `Fast`/`Smoke` candidate (or one in `pending_confirm_ids`) to `Full` is automatically exempted from exact-SHA novelty rejection (emitting a soft `confirm_tier_escalation` warning without setting `is_artifact_retest`, while `brachis_evaluate` also accepts explicit `is_artifact_retest = true`). Every gate layer emits structured `gate_diagnostics`, and the Proxy Mirage Guard flags recurring proxy-vs-confirm reversals (`proxy_mirage_detected`).

When `paired_interleaved_eval = true` and `paired_abba_repeats >= 1`, the Python evaluator bridge automatically interleaves `[B, C, C, B] × repeats` using the persisted champion staged in `BRACHIS_BASELINE_DIR` (mounted read-only at `/baseline` in Docker) whenever the user evaluator does not emit custom `paired_baseline_samples`.

### Four Pure-Rust Synthesis Engines
All four engines run inside `brachis-core` and persist atomically across restarts in SQLite (`portfolio_specialists`, `counterexample_archive`, `verified_primitives`):
- **Specialist Portfolio & Dispatcher (`brachis-core::portfolio`)**: Admits complementary specialists by marginal VBS gain, monotone submodular log-speedup, and exact Shapley value; applies `AutoFolio` pairwise regret LOOCV (`n >= 4`); supports small-`n` `min_leaf_support = 2` for `4 <= n <= 9`; segments slow residual instances via depth `<= 2` weighted CART; and synthesizes exact depth `<= 3` cost-sensitive dispatchers validated with deterministic stratified CV (emitting zero-dependency single-file inlined Python or Rust routers via `inlined_single_file_source`).
- **Dual-Oracle Adversarial CEGIS (`brachis-core::cegis`)**: Runs reference vs. candidate programs (`target_path` / `source_path` alias) under anytime process-group timeouts (both `stdin` and isolated subprocess `makefun_dir` protocols), tracks complexity regret and PEP 669 back-edges, shrinks failing witnesses via deterministic `ddmin` + numeric bisection, latches them into `cegis_smoke_cases.jsonl`, and archives SHA-256 deduplicated fixtures.
- **Evaluator-Aware Reformulation & MDL Primitive Bank (`brachis-core::reformulate`)**: Statically digests evaluator contracts (`EvaluatorInspector`), ranks 8 structural algorithmic morphisms while suppressing dead ends and sibling tabu, ships **13 built-in global KB micro-kernel cards**, and extracts AST-verified procedural helpers via top-down MDL anti-unification.
- **Multi-Language `aegraph` & Bounded Equality Saturation (`brachis-core::eqsat`)**: Runs `egglog 3.0.0` with interval + `Cvec` abstract interpretation, shared-subterm DAG cost extraction, and 4,096-valuation custom rule falsification (calibrated to CPython 3.13 where `a & ~b` is faster than `(a | b) ^ b`, so `(a | b) ^ b` simplifies to `a & ~b`), accepting Lisp S-expressions, Python/Rust infix syntax, or `source_path` + `function_name` across `Python`/`Rust`/`C`/`C++`/`CUDA`/`Go` on `brachis_eqsat_optimize`, extracting optimal `NativeWord64` / `CPythonBigInt` kernels with automatic Python `:=` walrus CSE and empirical Python 3.13 differential + `timeit` verification (`verify_python`, returning `"verified_faster"`, `"equivalent_not_faster"`, `"empirical_slowdown"` when measured speedup `< -2.0%`, `"semantic_mismatch"`, or `"skipped"`).

### Pure-Rust Hyperparameter Optimizers & Built-in Search Profiles
Sweep `# EVOLVE-PARAM(name, low=..., high=..., type=int|float|cat, step=...)` constants (use `low=`/`high=`, not `min=`/`max=`) directly inside source files with zero Python dependencies:
- **`sobol`** (low-discrepancy quasi-random sequence with persistent cursor), **`tpe`** (multivariate KDE Tree-structured Parzen Estimator), **`cmaes`** (Covariance Matrix Adaptation), **`nsga2`** (non-dominated sorting multi-objective optimizer), and **`gp-ego`** (Gaussian-process Bayesian optimization, enabled by default in `brachis-cli`).

Select a base search mode via `--preset <NAME>` or `preset = "..."` in `brachis.toml` (4 orthogonal modes with full backward-compatible aliases for all 12 legacy preset names):

| Orthogonal Mode | Archive & Topology | Parent Selector | Primary Use Case |
| --- | --- | --- | --- |
| `adaptive` *(default)* | MAP-Elites + Directional Pareto + Role-Specialized Islands | `AdaptiveBoltzmann` / `SigmoidMadWeighted` (`AdaEvolve` UCB) | General-purpose optimization with gap-ratio `eta` routing, paired Hedged-EB/Yuen gates, Final simulator, and offline policy replay |
| `breakthrough` | Progressive-widening `MctsTree` + `AdaEvolveRing` | `NormUctLinearDecay` | Large algorithmic gaps (`eta > 1.35x`) with forced 2-stage `PlanSearch` sketches and valley-crossing incubation |
| `micro_kernel` | Objective Pareto + Elitist Island Ring + `InfoClockEProcess` | `SigmoidMadWeighted` | High compile-tax / CPython 3.13 16-slot bytecode & `egglog 3.0` kernel pushing |
| `portfolio` | MAP-Elites + Directional Pareto | `ParetoFrequency` + `ThompsonSampler` | Multi-instance heterogeneous specialist synthesis & single-file inlined dispatcher routing |

## MCP Server & Coding Agents

Install the bundled [`brachis-mcp`](./skills/brachis-mcp/SKILL.md) skill across Antigravity, Claude Code, Codex, and Cursor:

```bash
brachis init-skills --target all --scope global
# Or install into the current project workspace only:
brachis init-skills --target all --scope project
```

Register `evolve` in your MCP client (`stdio` keeps `stdout` strictly pure JSON-RPC; HTTP `/mcp` enforces loopback binding and Host/Origin DNS-rebinding checks):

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

- **Core Evolution Loop (8)**: `brachis_run_init`, `brachis_next_task` (`detail="compact"` default or `"full"` surfacing `top_cegis_counterexample` & `proxy_mirage_detected`), `brachis_evaluate` (end-to-end `gate_diagnostics` & Proxy Mirage Guard), `brachis_eval_poll`, `brachis_tpe_suggest` (`return_patched_source` / `apply_to_branch`), `brachis_status` & `brachis_handoff_brief` (`speedup_vs_seed`, `gate_attribution_summary`, `operator_bandit_weights`, `pending_confirm_count`/`pending_confirm_ids`, `proxy_mirage_events`, `latched_cegis_count`), `brachis_search_archive`.
- **Supernet & Zero-Budget Precheck Control Plane (5)**: `brachis_list_runs`, `brachis_profile_task`, `brachis_precheck` (tiered bytecode policy), `brachis_submit_observations`, `brachis_supernet` (8 actions: `inspect`, `gepa_merge`, `mcts_thought_align`, `evolve_strategy`, `reset_window_monitor`, `commit_paradigm`, `release_ticket`, `vary_candidate`; `lightweight_bandit` default mode).
- **Diagnostics, Branching & Policy Replay (5)**: `brachis_probe`, `brachis_record_insight`, `brachis_checkout_branch`, `brachis_dream_replay`, `brachis_promote_policy`.
- **Program Synthesis & Verified Export (5)**: `brachis_portfolio_dispatch` (`AutoFolio` pairwise regret LOOCV `n >= 4` + single-file Python/Rust inliner), `brachis_adversarial_cegis` (`target_path`/`source_path` alias + latched smoke cases), `brachis_extract_primitives` (13 built-in global KB micro-kernel cards), `brachis_eqsat_optimize` (multi-language `aegraph` + `egglog 3.0.0`, `source_path` + `function_name`, empirical `verify_python`), `brachis_export_champion`.
- **External Evaluation, Provenance & Transactional Recovery (8)**: `brachis_capabilities`, `brachis_freeze_proposal`, `brachis_commit_external_result`, `brachis_get_receipt`, `brachis_events_since`, `brachis_recovery_state`, `brachis_review_measurement`, `brachis_record_usage`.
- **Headless Zero-API-Key CLI Parity**: `brachis tools`, `brachis call`, `brachis resource`, `brachis step`.
- **8 Line-Sliced `brachis://` Resources** (7 run-scoped + 1 static contract doc): `summary`, `insights{?lines}`, `programs/{id}/source{?path,lines}` (alias: `candidates/{id}/source{?path,lines}`), `programs/{id}/diff`, `programs/{id}/profile`, `programs/{id}/log`, `programs/{id}/artifacts`, and `brachis://docs/evaluator-contract` (1-indexed `?lines=start-end` keeps context under `<400` tokens per turn).
- **3 Built-in Prompts**: `brachis_loop`, `brachis_postmortem`, `brachis_flush_restart`.
- **Cross-Process Resilience & Security**: Persisted runs auto-resume transparently from SQLite on any tool call after server restart (preserving tickets, islands, regime state, and synthesis tables), and all mutating tools reject credential/secret keys in raw JSON arguments before execution.

## Configuration

`Brachis` uses a strongly typed `brachis.toml` schema automatically loaded by both CLI runs and MCP `brachis_run_init` (overridable via `config_path` or explicit tool arguments). Flat top-level aliases for `[metrology]` keys (`rival_steady_ms`, `aspiration_target_ms`, `max_abba_pairs`, `enforce_bytecode_quotas`, `bytecode_warn_hot_locals`, `bytecode_require_bench_hot_locals`, `bytecode_hard_max_hot_locals`, `futility_alpha`, `futility_se_z`, `enable_online_fdr`, `enforce_change_manifest`, `max_compile_tax_bytes`) and top-level `guard_metrics` normalize cleanly into `[metrology]` / `[evaluator]`. Existing YAML configs or checkpoint directories can be converted via `brachis migrate <INPUT> -o brachis.toml`:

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
# MCP `brachis_run_init` defaults `max_code_length` to 262144 bytes (256 KiB) for multi-file
# workspaces unless explicitly set here or in tool parameters.
max_code_length = 262144
```

## CLI Reference

All 15 subcommands accept global `--log-level <LEVEL>` (`BRACHIS_LOG`, default `info`, written strictly to `stderr`):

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
| `brachis mcp` | Start MCP server (`stdio` or Streamable `http`) | `--transport <stdio\|http>`, `--state-dir`, `--bind`, `--with-ui`, `--stateless`, `--legacy-session-mode <true\|false>` |
| `brachis ui` | Launch embedded real-time Web UI dashboard | `--dir`, `--bind`, `--poll-ms`, `--run-id` |
| `brachis init-skills` | Install bundled `brachis-mcp` skill & print client config snippets | `--target <all\|antigravity\|claude\|codex\|cursor>`, `--scope <global\|project>`, `--project-dir`, `--skills-dir` |
| `brachis tools` / `call` / `resource` / `step` | Headless zero-API-key parity over the 31 MCP tools & 8 `brachis://` resources | Tool name / URI + JSON arguments |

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

Run the full CI verification suite (formatting, `clippy -D warnings`, workspace + `--features gp-ego` tests, golden-vector parity coverage, 14 architecture/security/`≤ 2,000`-LOC lints, git hygiene, statistical calibration self-tests, and live HTTP/SSE/stdio/skills smoke checks):

```bash
./scripts/ci_check.sh          # Standard gate
./scripts/ci_check.sh --full   # Extended gate with live binary, MCP & Web UI smoke checks
```

## License

Licensed under the [Apache-2.0 License](./Cargo.toml).
