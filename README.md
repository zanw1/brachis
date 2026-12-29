<div align="center">

# evolve-rs

**High-performance autonomous algorithm discovery and code optimization engine in Rust.**

*Multi-branch Git worktrees · Offline trace-replay policy evolution · 4 synthesis engines · 3-layer statistical gates · 29-tool MCP server · Embedded live Web UI*

[![Rust 2024](https://img.shields.io/badge/Rust-2024_%28%E2%89%A51.90%29-0F766E?logo=rust&logoColor=white)](./Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-1E40AF)](./Cargo.toml)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25-1F2937)](./crates/evolve-mcp)
[![Zero-Node UI](https://img.shields.io/badge/Dashboard-Embedded_Zero--Node-B45309)](./crates/evolve-ui)

**English** | [简体中文](./README_CN.md)

</div>

---

`evolve-rs` is a standalone Rust engine (`evolve`) for discovering faster algorithms, optimizing multi-file codebases, and verifying every gain with microsecond net-CPU telemetry and statistical rigor.

It ships as a single native binary with **three first-class interfaces** over the same deterministic core: an autonomous LLM-driven CLI runner, a low-context Workspace-First MCP server (`<400` tokens per step) for coding agents, and an embedded real-time Web UI backed by crash-safe SQLite WAL + SHA-256 hash-chained lineage storage.

## Why `evolve-rs`?

Naive iterative code-optimization loops stall quickly: editing a single working copy traps search inside the initial algorithm's local optimum, noisy benchmarks ratchet lucky outliers into false champions, and static heuristics never adapt to the problem structure. `evolve-rs` is engineered from the ground up to solve all four failure modes:

- **Escape Local Optima by Construction**: Isolates parallel algorithmic hypotheses in physical `W × R` Git branch worktrees (`.evolve/runs/<run_id>/branches/b<idx>/`) with optional clean-baseline restarts, `R`-step incubation budgets, and a 9-state semantic direction catalog that forces paradigm switches when a direction saturates.
- **3-Layer Orthogonal Acceptance & Statistical Rigor**: Decouples *valid measurement* (relative-to-parent bandit updates), *stepping-stone preservation* (incubating branches, MAP-Elites cells, directional Pareto frontiers), and *global champion promotion* (strictly full-tier evaluation + paired Welch's *t*-test / exact Mann-Whitney *U* / anytime-valid Robbins e-process + null-model anti-cheat hard stops).
- **Self-Evolving Search Policies**: Freezes historical branch trees into an offline trace simulator (`TraceEnv`) and evaluates candidate Rhai/controller policies across a 5-point budget sweep (β ∈ {0.0, 0.25, 0.5, 0.75, 1.0}), promoting a new search policy only when its attainment AUC strictly beats the incumbent.
- **Single-Binary Systems Craft**: Zero-Python core, strict compile-time crate boundaries, process-group `wait4` net-CPU timing, macOS Seatbelt / Linux rlimit / hardened Docker sandboxes, pure-Rust hyperparameter tuners, and a zero-Node embedded dashboard.

## Quickstart

```bash
# 1. Build the release binary (Rust >= 1.90, edition 2024)
#    Include `--features gp-ego` to enable Gaussian-process Bayesian optimization
cargo build --release --features gp-ego

# 2. Scaffold a workspace configuration and starter harness
./target/release/evolve init my-opt --preset hybrid --name kernel-sprint

# 3. Run autonomous multi-file evolution with the live dashboard attached
./target/release/evolve run -c my-opt/evolve.toml \
  --candidate-files src/kernel.py,src/helpers.py \
  --iterations 60 --with-ui

# 4. Decompose Amdahl compile/import/solve phases or run statistical A/B benchmarks
./target/release/evolve bench --entry ./src/kernel.py --decompose
./target/release/evolve bench --entry ./candidate.py --compare ./baseline.py \
  --warmup 2 --repeats 7 --null-repeats 3 --alpha 0.05

# 5. Sweep `# EVOLVE-PARAM(...)` constants with pure-Rust optimizers
./target/release/evolve tune ./src/kernel.py \
  --eval-cmd 'python3 eval.py "$EVOLVE_CANDIDATE_PATH"' \
  --algo tpe --trials 40 --write-best ./src/kernel.best.py

# 6. Open the live dashboard over any persisted WAL SQLite state directory
./target/release/evolve ui --dir .evolve --bind 127.0.0.1:8787
```

## System Architecture

`evolve-rs` is organized as five strictly bounded Rust crates with modular internal directories (every source, test, script, and UI asset file is CI-enforced to stay `≤ 2,000` lines).

### 1. Workspace Topology & Crate Boundaries

```mermaid
flowchart TB
  CLI["evolve-cli\nSingle Binary · 11 Commands"]
  CORE["evolve-core\nDeterministic Evolutionary Kernel"]
  LLM["evolve-llm\n13 Backends · AutonomousRunner · Judge"]
  MCP["evolve-mcp\nrmcp 3.17 · 29 Tools · 7 Resources · 3 Prompts"]
  UI["evolve-ui\nAxum · 11 REST Endpoints · SSE · Embedded Assets"]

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

| Crate | Internal Modules | Responsibility | Enforced Boundary (`arch_lints`) |
| --- | --- | --- | --- |
| **`evolve-core`** | `governor/` (13 modules), `portfolio/`, `cegis/`, `reformulate/`, `eqsat/`, `archive/` (MAP-Elites, directional Pareto, MCTS, islands, Lexicase), `selection/` (8-module bandits, paradigm scheduler, Rhai policy sandbox), `dream/` (BranchGrid, 9-state DirectionCatalog, Live/Replay TraceEnv), `eval/` (timing, Amdahl profiler, statistical gates, Seatbelt/rlimit/Docker), `tuner/` (Sobol, TPE, CMA-ES, NSGA-II, GP-EGO), `code/` (structural diff, 3-way module merge, novelty LSH, blocks/params), `storage/` (atomic SQLite actor, hash-chained JSONL ledger, BlobStore) | Pure-Rust deterministic engine, 4 breakthrough synthesis subsystems, multi-branch worktrees, statistical promotion gates, offline replay evaluator, and crash-safe persistence. | Zero Python runtime dependency; zero LLM network dependency; single-transaction atomic commits. |
| **`evolve-llm`** | `providers/` (13 backends + weighted ensemble + atomic `BudgetGuard`), `prompt/` (sampler, contrastive/3-stage reflector, templates), `judge.rs`, `runner.rs` | Autonomous multi-branch evolution loop, Reflexion retries, multi-file patch/rewrite synthesis, and LLM-as-Judge cascade blending. | Depends only on `evolve-core`. |
| **`evolve-mcp`** | `backend/engine/` (8 modules), `tools.rs`, `resources.rs`, `prompts.rs`, `types.rs`, `types_synthesis.rs`, `server.rs`, `tasks.rs`, `skills_install.rs` | Workspace-First 29-tool MCP server (`stdio` and Streamable HTTP `/mcp`), binary staleness checks, secret-argument guard, DNS-rebinding protection, and cross-client skill installer. | **Never** depends on `evolve-llm`; `stdio` writes JSON-RPC strictly to `stdout` and all logs strictly to `stderr`. |
| **`evolve-ui`** | `state/` (6 modules), `api.rs`, `sse.rs`, `lib.rs`, `assets/` (`index.html`, `styles.css`, `i18n.js`, `charts.js`, `app.js`) | Read-only WAL SQLite observer, live SSE event stream (`PRAGMA data_version` cross-process polling), and zero-Node embedded dashboard. | **Never** depends on `evolve-llm` or `evolve-mcp`; zero `.innerHTML`, `eval(`, `document.write(`, or external asset URLs. |
| **`evolve-cli`** | `commands/` (`init`, `run`, `shell_eval`, `tune`, `bench`, `status`, `inspect`, `migrate`, `replay`, `ui`, `init_skills`) | Unified user-facing binary assembling CLI workflows, MCP transport, and optional co-hosted live UI. | Thin imperative shell over the four library crates. |

### 2. End-to-End Evolutionary Lifecycle

```mermaid
flowchart LR
  P0["0. Diagnose\n4-Phase Amdahl\nCompile vs Solve"] --> P1["1. Branch & Direct\nW × R Git Worktrees\n9-State Direction Catalog"]
  P1 --> P2["2. Mutate & PreGate\nMulti-File Diff/Rewrite\nScope · Blocks · Novelty\nStructural Ratio"]
  P2 --> P3["3. Sandboxed Eval\nFast -> Full Escalation\nwait4 Net-CPU · Oracle\nNull-Model Anti-Cheat"]
  P3 --> G1["4a. ValidMeasurement\nRelative-to-Parent\nBandit Reward Update"]
  G1 --> G2["4b. SteppingStoneAdmit\nR-Step Incubation\nMAP-Elites · Pareto"]
  G2 --> G3["4c. ChampionPromote\nFull-Tier Only\nWelch · MW-U · e-Process"]
  G3 --> P5["5. Atomic Commit\nSingle SQLite Tx\nSHA-256 Ledger + Blobs"]
  P5 -->|"Cycle End"| REPLAY["6. Offline Policy Replay\n5-Point β Sweep on TraceEnv\nPromote iff AUC > Incumbent"]
  REPLAY --> P1
```

## Core Subsystems

### 3-Layer Orthogonal Acceptance & Statistical Rigor
Every candidate evaluation passes through three decoupled layers rather than a single greedy scalar ratchet:
1. **`ValidMeasurement`**: Any evaluation passing correctness, sandbox limits, and null-model anti-cheat checks updates bandit `n_completed` and relative-to-parent reward (`parent_baseline`). Valid exploratory dips never pollute failure reliability counters.
2. **`SteppingStoneAdmit`**: Preserves promising intermediates—candidates improving over their branch parent during `R`-step incubation, occupying or improving a MAP-Elites behavioral cell, or strictly advancing a direction-aware Pareto frontier (automatically minimizing latency/runtime/cost/size metrics while maximizing primary scores).
3. **`ChampionPromote`**: Global `best_score`, `best_candidate_id`, and `refs/evo/accepted` advance **only** on `EvalTier::Full` evaluations backed by paired Welch's *t*-test, exact Mann-Whitney *U* DP (`n1 + n2 ≤ 16`), and anytime-valid Robbins `InfoClockEProcess` against the incumbent champion's persisted sample distribution.

### Physical Multi-Branch Exploration & 9-State Direction Catalog
- **`BranchGrid (W × R)`**: Materializes isolated per-branch working trees under `.evolve/runs/<run_id>/branches/b<idx>/` via `GitWorktreeStore`, supporting both `clean_with_champion_history` (fresh-skeleton restarts with read-only access to prior champions) and `ratchet_champion` baselines.
- **Semantic Direction Catalog**: Classifies every algorithmic direction across 9 states (`unexplored`, `underexplored`, `promising`, `promising_but_fragile`, `promising_but_underexplored`, `well_explored`, `saturated`, `failed_but_recoverable`, `unpromising`), separating `ConceptualFailure` from recoverable `ImplementationFailure` (routed to a targeted repair queue) and forcing `Combination` or `New` branches upon saturation.
- **Diagnostic Paradigm Scheduler**: Transitions cleanly across 5 search modes (`diagnose`, `architectural_pivot`, `structural_refactor`, `merge_specialists`, `local_tune`) using dual stagnation, fixed pivot cadence, bounded specialist merge caps, and multi-file weighted `structural_change_ratio` gates.

### Offline Trace-Replay Policy Evolution
- **Unified `TraceEnv` (`Live | Replay`)**: Captures each cycle's `branch × attempt` exploration tree (including failures and recoverable outcomes) into a persistent trace pool (`~/.local/share/evolve/trace_pool/` supports cross-run warm-start).
- **Zero-Cost β-Sweep Promotion**: Candidate Rhai policy scripts (executed inside a zero-IO operation-bounded `RhaiPolicySandbox`) or parametric controllers are replayed across β ∈ {0.0, 0.25, 0.5, 0.75, 1.0} and scored by normalized budget-attainment AUC minus sequential-round parallelism penalty. Live hot-swap occurs strictly when `reward_delta > 0.0`.

### Sandboxed Multi-File Evaluation & 4-Phase Amdahl Profiling
- **Multi-File Staging**: Stages co-evolving files natively with `EVOLVE_CANDIDATE_DIR`, `EVOLVE_CANDIDATE_FILES`, and `EVOLVE_WORKSPACE_DIR`; enforces per-file `ScopePolicy`, `# EVOLVE-BLOCK-START/END` immutability, MinHash/LSH multi-file novelty filtering, and anti-version symbol checks.
- **4-Phase Decomposition (`evolve bench --decompose` / `evolve_probe`)**: Validates process exit status (failed/crashed runs are never persisted) and decomposes mutually exclusive `null_entry_ms`, `imports_delta_ms`, `compile_delta_ms`, and `solve_net_ms` with Amdahl percentage shares.
- **Execution Isolation**: Process-group `wait4` net-CPU timing with grandchild reaping (`setpgid`/`killpg`), macOS Seatbelt profiles (with Unix socket allowlists), safe UID-headroom + process-group `max_processes` watchdog, `SandboxMode::TrustedHost` for external container harnesses, and hardened native `DockerEvaluator` (`--read-only`, `--cap-drop=ALL`, `--pids-limit`, `/workspace:ro` + `/candidate:ro` mounts, container-side `RUSAGE_CHILDREN`).

### Breakthrough Synthesis Engines
Four pure-Rust synthesis subsystems run directly inside `evolve-core` and persist atomically across restarts in SQLite (`portfolio_specialists`, `counterexample_archive`, `verified_primitives`):
- **Hydra Specialist Portfolio & Dispatcher Synthesis (`evolve-core::portfolio`)**: Tracks complementary specialists by marginal Virtual Best Solver (VBS) gain, monotone submodular log-speedup, and exact coalitional Shapley values; clusters slow bottlenecks via depth `<= 2` weighted residual CART; and learns exact depth `<= 3` cost-sensitive dispatchers with deterministic stratified CV and zero-dependency Python/Rust code generation.
- **Dual-Oracle Adversarial CEGIS (`evolve-core::cegis`)**: Executes reference vs. candidate programs under anytime process-group timeouts, measures complexity regret, shrinks failing inputs via deterministic `ddmin` + numeric bisection, and stores deduplicated SHA-256 smoke fixtures.
- **Problem Reformulation & MDL Primitive Bank (`evolve-core::reformulate`)**: Statically digests evaluator contracts (`EvaluatorInspector`), ranks 8 structural algorithmic morphisms while suppressing dead ends and sibling tabu, and extracts reusable helpers via top-down MDL anti-unification.
- **Bounded Equality-Saturation Kernel Optimizer (`evolve-core::eqsat`)**: Uses `egg` with interval + `Cvec` analysis and 4,096-valuation custom rule falsification to extract optimal `NativeWord64` and `CPythonBigInt` kernels in Python and Rust.

### Pure-Rust Hyperparameter Optimizers
Sweep annotated `# EVOLVE-PARAM(name, min, max, ...)` constants directly inside code without Python dependencies:
- **`sobol`**: Low-discrepancy quasi-random sequence with persistent cursor advancement across pending trials.
- **`tpe`**: Multivariate Tree-structured Parzen Estimator with KDE acquisition and program warm-starting.
- **`cmaes`**: Covariance Matrix Adaptation Evolution Strategy for continuous/mixed search spaces.
- **`nsga2`**: Non-dominated sorting + crowding distance multi-objective optimizer.
- **`gp-ego`** *(optional `--features gp-ego`)*: Gaussian-process Bayesian optimization (`egobox-ego`).

## Built-in Search Presets

Select a search topology via `--preset <NAME>` or `preset = "..."` in `evolve.toml`:

| Preset | Archive & Topology | Parent Selector | Controller & Gates |
| --- | --- | --- | --- |
| `hybrid` *(default)* | MAP-Elites + Directional Pareto + Islands | `SigmoidMadWeighted` | Asymmetric UCB, null-model ablation, window monitor, adaptive spawning, proxy yardstick, offline policy replay |
| `openevolve` | MAP-Elites + Islands | `ThreeWayRatio` | Balanced exploration/exploitation multi-island loop |
| `shinka` | MAP-Elites + Elitist Island Ring | `SigmoidMadWeighted` | Asymmetric UCB with reproduction-count decay |
| `gepa` | Multi-Task Pareto Frontier | `ParetoFrequency` | Thompson sampling, reflective synthesis, zero-LLM 3-way AST/module merge |
| `ada_evolve` | MAP-Elites + Adaptive Ring | `AdaLocal` | Decayed-magnitude UCB, productivity-gated dynamic island spawning & meta-guidance |
| `evo_x` | MAP-Elites + Objective Pareto + Ring | `PowerLaw` | Asymmetric UCB, sliding-window monitor, zero-IO Rhai policy hot-swap |
| `sky_opt` | MAP-Elites + Objective Pareto + Elitist | `PowerLaw` | Asymmetric UCB, null-model ablation, proxy yardstick, anytime-valid `InfoClockEProcess` |
| `eoh` | Diversity-First Population Archive | `RankInverse` | Rotating evolutionary heuristic operators (`E1`/`E2`/`M1`/`M2`/`M3`) |
| `re_evo` | Contrastive Population Archive | `PairwiseContrast` | Short/long contrastive reflection over high- vs. low-performing pairs |
| `mcts_ahd` | `MctsTree` Arena | `NormUctLinearDecay` | Progressive widening, incremental Max-Backup, virtual visits, thought alignment |
| `autoresearch` | Fast Linear Ratchet | `ThreeWayRatio` (0.1 / 0.85) | Lightweight low-overhead loop with local novelty bypass |
| `evolution_kernel` | MAP-Elites + Elitist Ring | `ThreeWayRatio` (0.1 / 0.8) | Asymmetric UCB, strict empty-scope guard, null-model ablation gate |

## MCP Server & Agent Integration

Install the bundled [`evolve-mcp`](./skills/evolve-mcp/SKILL.md) workflow skill across Antigravity, Claude Code, Codex, and Cursor:

```bash
evolve init-skills --target all --scope global
# Or install into the current workspace only:
evolve init-skills --target all --scope project
```

Configure `evolve-mcp` in your agent client (`stdio` keeps `stdout` strictly pure JSON-RPC; HTTP `/mcp` enforces loopback binding and Host/Origin DNS-rebinding checks):

```json
{
  "mcpServers": {
    "evolve": {
      "command": "evolve",
      "args": ["mcp", "--transport", "stdio"],
      "env": { "EVOLVE_LOG": "warn" }
    }
  }
}
```

**Codex CLI** (`~/.codex/config.toml`):

```toml
[mcp_servers.evolve]
command = "evolve"
args = ["mcp", "--transport", "stdio"]
env = { EVOLVE_LOG = "warn" }
```

- **Core Loop Tools (8)**: `evolve_run_init`, `evolve_next_task`, `evolve_evaluate`, `evolve_eval_poll`, `evolve_tpe_suggest`, `evolve_status`, `evolve_search_archive`, `evolve_handoff_brief`.
- **Diagnostics, Branching & Policy Replay Tools (5)**: `evolve_probe`, `evolve_record_insight`, `evolve_checkout_branch`, `evolve_dream_replay`, `evolve_promote_policy`.
- **Breakthrough Synthesis & Verified Export Tools (5)**: `evolve_portfolio_dispatch`, `evolve_adversarial_cegis`, `evolve_extract_primitives`, `evolve_eqsat_optimize`, `evolve_export_champion`.
- **Session & Checkpoint Tools (11)**: `evolve_init`, `evolve_resume`, `evolve_propose`, `evolve_commit`, `evolve_apply_diff`, `evolve_migrate`, `evolve_checkpoint`, `evolve_best`, `evolve_inspect_program`, `evolve_list_sessions`, `evolve_close`.
- **7 Sliced `evolve://` Resources**: `summary`, `programs/{id}/source{?lines}`, `programs/{id}/diff`, `programs/{id}/profile`, `programs/{id}/log`, `programs/{id}/artifacts`, `evolve://docs/evaluator-contract` (1-indexed `?lines=start-end` keeps context under `<400` tokens).
- **3 Built-in Prompts**: `evolve_loop`, `evolve_postmortem`, `evolve_flush_restart`.
- **Secret Guard**: All mutating tools reject credential/secret-like keys in raw JSON arguments before execution.

## Configuration (`evolve.toml`)

`evolve-rs` uses a strongly typed `evolve.toml` schema (and also imports existing YAML configs or legacy checkpoint directories via `evolve migrate <INPUT> -o evolve.toml`):

```toml
preset = "hybrid"
max_iterations = 80
target_score = 0.98
early_stopping_patience = 12
convergence_threshold = 0.001
early_stopping_metric = "combined_score"
candidate_paths = ["src/kernel.py", "src/helpers.py"]

[llm]
provider = "openai"
model = "gpt-5"
api_base = "https://api.openai.com/v1"
api_key = "$OPENAI_API_KEY"

[database]
num_islands = 4
feature_dimensions = ["complexity", "diversity"]
feature_bins = 8

[dream]
enabled = true
branch_width = 4
refine_depth = 3
baseline_mode = "clean_with_champion_history"
use_shared_trace_pool = true

[evaluator]
sandbox_mode = "local" # local | trusted-host | docker
cascade_evaluation = true
cascade_thresholds = [0.5, 0.75, 0.9]
parallel_evaluations = 4
use_llm_feedback = false

[prompt]
diff_based_evolution = true
full_rewrite_probability = 0.15
```

## CLI Reference

All 11 subcommands accept global `--log-level <LEVEL>` (`EVOLVE_LOG`, default `info`, written strictly to `stderr`):

| Command | Purpose | Key Flags |
| --- | --- | --- |
| `evolve init [DIR]` | Scaffold `evolve.toml` and starter evaluation harness | `--preset`, `--makefun`, `--name`, `--force` |
| `evolve run [PROGRAM] [EVALUATOR]` | Execute autonomous evolutionary optimization | `-c/--config`, `-o/--output`, `-t/--target-score`, `--preset`, `--iterations`, `--concurrency`, `--resume`, `--run-id`, `--with-ui`, `--ui-bind`, `--provider`, `--model`, `--primary-model`, `--secondary-model`, `--api-base`, `--max-budget-usd`, `--max-total-tokens`, `--state-dir`, `--sandbox <local\|trusted-host\|docker>`, `--docker-image`, `--makefun-manifest`, `--candidate-files`, `--evaluator-args`, `--dry-run` |
| `evolve tune <TARGET>` | Sweep `# EVOLVE-PARAM(...)` constants | `--eval-cmd`, `--algo <sobol\|tpe\|cmaes\|nsga2\|gp-ego>`, `--trials`, `--startup-trials`, `--objectives`, `--seed`, `--write-best`, `--json` |
| `evolve bench --entry <PATH>` | `wait4` net-CPU benchmark, 4-phase Amdahl decomposition, oracle & A/B stats | `--compare`, `--decompose`, `--input`, `--interpreter`, `--warmup`, `--repeats`, `--null-repeats`, `--timeout-secs`, `--oracle`, `--alpha`, `--sandbox <local\|trusted-host\|docker>`, `--docker-image`, `--makefun-manifest`, `--verify-compliance`, `--json` |
| `evolve status` | Inspect run progress, archive elites & spend | `--state-dir`, `--run-id`, `--json` |
| `evolve inspect` | Inspect candidate code, multi-file diff, insights or ledger events | `--state-dir`, `--run-id`, `--candidate`, `--insights`, `--code`, `--diff`, `--events <N>`, `--json` |
| `evolve migrate <INPUT>` | Convert YAML/TOML configs or legacy checkpoint directories (`metadata.json` + `programs/`) | `-o/--output` |
| `evolve replay <PATH>` | Replay and verify SHA-256 hash-chained `ledger.jsonl` or SQLite `evolve.db` | `--until-seq`, `--verify`, `--json` |
| `evolve mcp` | Start MCP server (`stdio` or Streamable `http`) | `--transport <stdio\|http>`, `--state-dir`, `--bind`, `--with-ui`, `--stateless`, `--legacy-session-mode <true\|false>` |
| `evolve ui` | Launch embedded real-time Web UI dashboard | `--dir`, `--bind`, `--poll-ms`, `--run-id` |
| `evolve init-skills` | Install bundled `evolve-mcp` skill & print client config snippets | `--target <all\|antigravity\|claude\|codex\|cursor>`, `--scope <global\|project>`, `--project-dir`, `--skills-dir` |

## 13 LLM Backends

Every backend enforces atomic pre-call `BudgetGuard` spend ceilings (`--max-budget-usd`, `--max-total-tokens`, persisted across `--resume`) and can be mixed inside weighted `EnsembleProvider` pools:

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

Any other OpenAI-compatible endpoint (vLLM, Groq, LiteLLM, etc.) works via `openai` with `--api-base`.

## Embedded Live Web UI

Launch `evolve ui --dir .evolve` (or add `--with-ui` to `evolve run` / `evolve mcp --transport http` to share one loopback port). All frontend assets (`index.html`, `styles.css`, `i18n.js`, `charts.js`, `app.js`) are compiled directly into the binary via `rust-embed` under strict CSP (`default-src 'self'`, `X-Frame-Options: DENY`, `nosniff`, `no-referrer`, `no-store`):

- **6 Real-Time Views**: `Overview` (Champion curve + Amdahl compile-tax breakdown), `MAP-Elites` (interactive behavior grid), `Pareto` (objective-oriented `(↑)`/`(↓)` frontier scatter & table), `Lineage` (multi-branch ancestor tree + multi-file Unified/Split Diff + Candidate Inspector), `Islands` (migration topology), and `Bandit` (arm reliability + Dead-End Paradigm Ledger), with live **EN / 中文** switching.
- **11 Read-Only REST Routes + SSE**: `/api/health`, `/api/runs`, `/api/runs/{id}/snapshot`, `/api/runs/{id}/programs/{pid}`, `/api/runs/{id}/diff/{pid}`, `/api/runs/{id}/map-elites`, `/api/runs/{id}/pareto`, `/api/runs/{id}/tree`, `/api/runs/{id}/bandit`, `/api/runs/{id}/migrations`, `/api/runs/{id}/insights`, and `/events`.

## Performance & Verification

Measured in `--release` profile across the core-8 hot-path suite (`cargo run --release --example bench_hotpaths`), total batch wall time dropped from **`66,132.28 ms` to `1,252.21 ms` (`52.81×` faster)** with **8/8 exact parity checksums**:

| Benchmark | Workload | Median (µs) | Speedup vs. Unoptimized Baseline |
| --- | --- | ---: | ---: |
| `novelty_check_500` | 500 × 200-line files, 200 novelty queries | 90,042.21 | **654.93×** |
| `map_elites_admit_rebin_5000` | 5,000 admits (pop 1,000) + `rebin_all` + 500 `top_k` | 9,768.58 | **23.22×** |
| `pareto_admit_and_freq_500` | 500 admits × 64 buckets + `frequencies()` | 877.83 | **14.73×** |
| `parent_select_1000` | 3 strategies × 1,000 selects over 500 programs | 6,077.29 | **7.34×** |
| `bandit_and_mcts_10000` | Asymmetric UCB + MCTS × 10,000 steps | 21,486.67 | **6.60×** |
| `code_ops_1000` | Diff + block guard + param subst × 1,000 (300 lines) | 6,673.02 | **5.60×** |
| `sqlite_commit_batch_500` | 500 atomic `commit_bundle` + 500 `search_candidates` | 99,220.08 | **3.00×** |
| `tpe_ask_tell_300` | Multivariate TPE ask+tell, 300 trials × 12 mixed params | 18,012.75 | **2.77×** |

Run the full CI verification suite (formatting, `clippy -D warnings`, workspace + `gp-ego` tests, golden-vector coverage, 14 architecture/security/`≤ 2,000`-LOC lints, git hygiene, calibration self-test, and live HTTP/SSE/stdio/skills smoke checks):

```bash
./scripts/ci_check.sh          # Standard gate
./scripts/ci_check.sh --full   # Extended gate with live binary, MCP & UI smoke checks
```

## License

Licensed under the [Apache-2.0 License](./Cargo.toml).
