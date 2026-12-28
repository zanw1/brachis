<div align="center">

# evolve-rs

**One native Rust binary, MCP server, and live dashboard unifying modern evolutionary code optimization.**

[![Rust 2024](https://img.shields.io/badge/Rust-2024_(≥1.90)-0F766E?logo=rust&logoColor=white)](./Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-1E40AF)](./Cargo.toml)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25-1F2937)](./crates/evolve-mcp)
[![Zero-Python Core](https://img.shields.io/badge/Core-Zero%20Python-B45309)](./crates/evolve-core)

**English** | [简体中文](./README_CN.md)

</div>

---

`evolve-rs` consolidates the core search, reflection, evaluation, and observability ideas from **OpenEvolve**, **ShinkaEvolve**, **GEPA**, **AdaEvolve**, **EvoX**, **SkyOpt**, **EoH**, **ReEvo**, **MCTS-AHD**, **Evolution Kernel**, **AlgoTune**, and **Autoresearch** into a single Rust workspace (`evolve`, `25.1 MiB` release binary).

Run autonomous LLM-guided evolution from the CLI, drive iterative edits natively from any MCP agent through a `<400`-token Workspace-First interface, sweep tunable constants with pure-Rust optimizers, or watch live MAP-Elites, Pareto frontiers, and lineage trees in an embedded zero-Node Web UI.

## Architecture

Five tightly scoped crates enforce strict dependency and transport boundaries verified on every CI run (`cargo test -p evolve-core --test arch_lints`).

```mermaid
flowchart LR
  CLI["evolve-cli (single binary)"] --> CORE["evolve-core (engine, archives, gates, SQLite)"]
  CLI --> LLM["evolve-llm (13 providers + runner)"]
  CLI --> MCP["evolve-mcp (rmcp 3.17, 21 tools)"]
  CLI --> UI["evolve-ui (Axum + SSE, read-only WAL)"]

  LLM --> CORE
  MCP --> CORE
  UI --> CORE

  AGENT["MCP Agents (Claude / Codex / Cursor / Antigravity)"] <-->|"stdio (stderr-only logs) or HTTP /mcp"| MCP
  BROWSER["Browser Dashboard"] <-->|"11 /api/* + /events SSE (strict CSP)"| UI
  CORE --> DB[("SQLite WAL + ledger.jsonl + blobs/ + Git worktree")]
```

- **Hard crate boundaries**: `evolve-mcp` **never** depends on `evolve-llm`; `evolve-ui` **never** depends on `evolve-llm` or `evolve-mcp`.
- **Clean stdio transport**: in `stdio` mode, `stdout` carries exclusively JSON-RPC frames; all tracing is locked to `stderr`.
- **Read-only live observability**: `evolve-ui` embeds `assets/index.html` via `rust-embed` (no Node/npm build step) and polls cross-process `PRAGMA data_version` on a read-only WAL SQLite handle.

## Feature Highlights

- **OpenEvolve Compatibility & LLM-as-Judge Blending**
  - Exact **`0.7 * accuracy + 0.3 * llm_average`** cascade blending when `combined_score` is present (skips failed evaluations including standalone `{"error": 0.0}`), configurable `llm_feedback_weight`, `llm_score_bounds`, `llm_feedback_strip_comments` (strips `#` comments and standalone docstrings while preserving valid Python indentation), and weighted `evaluator_models`.
  - Weighted multi-model ensembles, `primary_model` / `secondary_model` YAML mapping, uniform or per-dimension `feature_bins` (integer or `{dim: N}` map), `diff_based_evolution`, `target_score` and plateau early stopping (`early_stopping_patience`, `convergence_threshold`, `early_stopping_metric`), `evaluator_args` signature filtering, `evolve migrate` for YAML configs (and OpenEvolve checkpoint directories), and `<output_dir>/best/best_program.<ext>` export.
- **Multi-Paradigm Search & Evolution**
  - MAP-Elites grid archives with island rings & Shinka elitist migration, exact `i128` Epsilon-Lexicase selection, GEPA Pareto frontiers + zero-LLM 3-way AST/module merge (`merge_three_way_modules`).
  - Bandit & adaptive schedulers: Shinka `AsymmetricUcb` / `ThompsonSampler`, `DecayedMagnitudeUcb`, `AdaEvolveController` dynamic island spawning, and `EvoX` sliding-window stagnation monitor with zero-IO `RhaiPolicySandbox` hot-swap.
  - Heuristic tree/contrastive operators: EoH (`E1Explore`), ReEvo contrastive reflection, and `MctsTree` with incremental Max-Backup, virtual visits, progressive widening, and `ThoughtAlign`.
- **Pure-Rust Hyperparameter Tuning**
  - `Sobol`, `MultivariateTpe`, `CmaEs`, `Nsga2` multi-objective tuning, and optional `--features gp-ego` (`egobox-ego` Gaussian-process Bayesian optimization) over `# EVOLVE-PARAM(...)` markers.
- **Diagnostic-First Paradigm Scheduling & Multi-File Staging (v0.2)**
  - `ParadigmScheduler` coordinates 5 `SearchMode`s (`diagnose`, `architectural_pivot`, `structural_refactor`, `merge_specialists`, `local_tune`), Dual Stagnation + fixed-cadence Fork-and-Flush, a persistent Dead-End Paradigm Ledger (`evolve_record_insight`), and the `is_literal_only_diff` structural gate.
  - 4-phase compile-tax decomposition (`evolve bench --decompose` and `evolve_probe(mode="decompose")`) breaks down `null_entry_ms`, `imports_only_ms`, `compile_load_ms`, and `full_solve_ms` with Amdahl `%` shares.
  - Native multi-file staging exports `EVOLVE_CANDIDATE_DIR`, `EVOLVE_CANDIDATE_FILES`, and `EVOLVE_WORKSPACE_DIR`; `max_code_length` is configurable up to unlimited (`0`, MCP default `256 KiB` / `262144` bytes).
  - Closed-loop hyperparameter tuning binds `evolve_tpe_suggest` trials directly to `evolve_evaluate(tpe_trial_id=...)` once search enters `local_tune`.
- **Microsecond Benchmarking & Statistical Gates**
  - Isolated process-group `wait4` net-CPU timing (`setpgid`/`killpg` grandchild cleanup), null-entry calibration subtraction, exact-oracle checking, Welch's t-test, Mann-Whitney U (exact DP for untied `n1 + n2 <= 16`), anytime-valid Robbins `InfoClockEProcess`, `NullModelAblationGate`, `YardstickRegistry` proxy-rank fidelity, plus `SandboxMode::TrustedHost` (Docker-backed harnesses), Seatbelt `allow_unix_sockets`, Linux rlimit, and hardened native `DockerEvaluator` (`--read-only`, `--cap-drop=ALL`, `--pids-limit`, container-side `RUSAGE_CHILDREN`, and `docker rm -f` cleanup).
- **Crash-Safe Forensic Ledger**
  - SQLite WAL state + append-only SHA-256 hash-chained `ledger.jsonl` + content-addressed `blobs/` (externalizing payloads `>64 KiB`) + `GitWorktreeStore` strict-ratchet promotion + `ScopePolicy` traversal protection.

## 60-Second Quickstart

```bash
# 1. Build the release binary (Rust >= 1.90, edition 2024)
cargo build --release
# Optional: enable Gaussian-process Bayesian tuning (egobox-ego)
# cargo build --release --features gp-ego

# 2. Scaffold a project
./target/release/evolve init my-exp --preset hybrid --name demo

# 3. Run autonomous evolution (evolve.toml or OpenEvolve YAML)
./target/release/evolve run -c config.yaml --iterations 40 --with-ui
# Drop-in OpenEvolve-style invocation (supported with positional program/evaluator wiring):
# ./target/release/evolve run initial_program.py evaluator.py -c config.yaml

# 4. Measure net-CPU latency with null-entry calibration and optional A/B stats
./target/release/evolve bench --entry ./candidate.py --compare ./baseline.py \
  --warmup 1 --repeats 5 --null-repeats 3 --alpha 0.05

# 5. Sweep tunable EVOLVE-PARAM(...) constants
./target/release/evolve tune ./candidate.py \
  --eval-cmd 'python3 eval.py "$EVOLVE_CANDIDATE_PATH"' --algo tpe --trials 30 --write-best best.py

# 6. Open the embedded live dashboard over persisted WAL SQLite state
./target/release/evolve ui --dir .evolve --bind 127.0.0.1:8787
```

## OpenEvolve `use_llm_feedback` YAML Example

`evolve-rs` parses OpenEvolve YAML configurations directly (or converts them via `evolve migrate config.yaml -o evolve.toml`):

```yaml
max_iterations: 50
target_score: 0.98
early_stopping_patience: 10
convergence_threshold: 0.001
early_stopping_metric: combined_score

llm:
  api_base: "https://api.openai.com/v1"
  api_key: "$OPENAI_API_KEY"
  primary_model: "gpt-4.1-mini"
  primary_model_weight: 0.8
  secondary_model: "gpt-4.1"
  secondary_model_weight: 0.2
  evaluator_models:
    - name: "gpt-4.1-mini"
      weight: 1.0

database:
  num_islands: 5
  feature_dimensions: ["complexity", "diversity"]
  feature_bins:
    complexity: 10
    diversity: 8

evaluator:
  cascade_evaluation: true
  cascade_thresholds: [0.5, 0.75, 0.9]
  parallel_evaluations: 4
  use_llm_feedback: true
  llm_feedback_weight: 0.1
  llm_score_bounds: [0.0, 1.0]
  llm_feedback_strip_comments: true
  evaluator_args:
    split: "validation"

prompt:
  diff_based_evolution: true
```

## CLI Reference

All 11 subcommands accept global `--log-level <LEVEL>` (`EVOLVE_LOG`, default `info`, written strictly to `stderr`):

| Command | Purpose | Key Flags |
| --- | --- | --- |
| `evolve init [OUTPUT_DIR]` | Scaffold `evolve.toml` and starter files | `--preset`, `--name`, `--force` |
| `evolve run [INITIAL_PROGRAM] [EVALUATOR_FILE]` | Run autonomous evolutionary optimization | `-c/--config`, `-o/--output`, `-t/--target-score`, `--primary-model`, `--secondary-model`, `--evaluator-args`, `--preset`, `--iterations`, `--concurrency`, `--resume`, `--run-id`, `--with-ui`, `--ui-bind`, `--provider`, `--model`, `--api-base`, `--max-budget-usd`, `--max-total-tokens`, `--state-dir`, `--sandbox <local\|docker>`, `--docker-image`, `--dry-run` |
| `evolve tune <TARGET>` | Sweep `EVOLVE-PARAM(...)` constants | `--eval-cmd`, `--algo <sobol\|tpe\|cmaes\|nsga2\|gp-ego>`, `--trials`, `--startup-trials`, `--objectives`, `--seed`, `--write-best`, `--json` |
| `evolve bench --entry <PATH>` | `wait4` net-CPU benchmark, 4-phase decomposition, oracle & A/B stats | `--compare`, `--decompose`, `--input`, `--interpreter`, `--warmup`, `--repeats`, `--null-repeats`, `--timeout-secs`, `--oracle`, `--alpha`, `--sandbox <local\|docker>`, `--docker-image`, `--json` |
| `evolve status` | Show run progress, archive elites & spend | `--state-dir`, `--run-id`, `--json` |
| `evolve inspect` | Inspect candidate, diff, insights or ledger slice | `--state-dir`, `--run-id`, `--candidate`, `--insights`, `--code`, `--diff`, `--events <N>`, `--json` |
| `evolve migrate <INPUT>` | Convert OpenEvolve YAML/TOML configs or checkpoint directories (`metadata.json` + `programs/`) | `-o/--output` |
| `evolve replay <PATH>` | Replay & verify SHA-256 hash-chained ledgers | `--until-seq`, `--verify`, `--json` |
| `evolve mcp` | Start `evolve-mcp` (`stdio` or Streamable `http`) | `--transport <stdio\|http>`, `--state-dir`, `--bind`, `--with-ui`, `--stateless`, `--legacy-session-mode <true\|false>` |
| `evolve ui` | Launch embedded live Web UI dashboard | `--dir`, `--bind`, `--poll-ms`, `--run-id` |
| `evolve init-skills` | Install the bundled `evolve-mcp` skill & snippets | `--target <all\|antigravity\|claude\|codex\|cursor>`, `--scope <global\|project>`, `--project-dir`, `--skills-dir` |

## 12 Built-in Presets

| Preset | Archive / Topology | Parent Selector | Bandit / Control |
| --- | --- | --- | --- |
| `hybrid` *(default)* | MAP-Elites + Pareto | `SigmoidMadWeighted` | `AsymmetricUcb`, null-ablation gate, window monitor, AdaEvolve, Yardstick |
| `openevolve` | MAP-Elites + islands | Default ratio | Standard OpenEvolve loop |
| `shinka` | MAP-Elites + `ShinkaElitist` | `SigmoidMadWeighted` | `AsymmetricUcb` |
| `gepa` | Pareto frontier | `ParetoFrequency` | `ThompsonSampler`, reflection op, zero-LLM 3-way merge |
| `ada_evolve` | MAP-Elites + `AdaEvolveRing` | `AdaLocal` | `DecayedMagnitudeUcb`, dynamic island spawning |
| `evo_x` | MAP-Elites + Objective Pareto + ring | `PowerLaw` | `AsymmetricUcb`, window monitor, Rhai policy hot-swap |
| `sky_opt` | MAP-Elites + Objective Pareto + elitist | `PowerLaw` | `AsymmetricUcb`, null-ablation gate, Yardstick, `InfoClockEProcess` |
| `eoh` | Standard archive | `RankInverse` | `E1Explore` diversity-first heuristic search |
| `re_evo` | Standard archive | `PairwiseContrast` | `ReEvoShort` contrastive reflection |
| `mcts_ahd` | `MctsTree` arena | `NormUctLinearDecay` | `MctsExpand` + progressive widening + `ThoughtAlign` |
| `autoresearch` | Lightweight ratchet | `ThreeWayRatio` (0.1 / 0.85) | Local novelty disabled for fast linear loops |
| `evolution_kernel` | MAP-Elites + `ShinkaElitist` | `ThreeWayRatio` (0.1 / 0.8) | `AsymmetricUcb`, strict empty scope, null-ablation gate |

## 13 LLM Backends

Every provider in `ProviderKind` supports atomic pre-call `BudgetGuard` ceilings (`--max-budget-usd`, `--max-total-tokens`) and can be mixed inside a weighted `EnsembleProvider`.

| Backend (`ProviderKind`) | Transport / Default Endpoint | Notes |
| --- | --- | --- |
| `openai` | `https://api.openai.com/v1` | Chat Completions + Embeddings + 429 retry |
| `openai_responses` | `https://api.openai.com/v1` | OpenAI Responses API |
| `anthropic` | `https://api.anthropic.com` | Prompt caching + extended thinking |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | OpenAI-compatible Gemini endpoint |
| `openrouter` | `https://openrouter.ai/api/v1` | Multi-vendor routing |
| `deepseek` | `https://api.deepseek.com/v1` | DeepSeek API |
| `ollama` | `http://localhost:11434/v1` | Local Ollama server |
| `mlx` | `http://127.0.0.1:8080/v1` | Local MLX-LM server |
| `claude_code` | Headless CLI subprocess | NDJSON streaming + process-group kill |
| `codex_exec` | Headless `codex exec --json` | Sandboxed CLI execution |
| `codex_app_server` | Codex JSON-RPC 2.0 `app-server` | Auto-declines approval requests |
| `copilot_cli` | GitHub Copilot CLI | Per-call AI-credit hard stop |
| `manual` | Local file queue (`extra.queue_dir`) | Human-in-the-loop or external agent handoff |

Any other OpenAI-compatible server (e.g., vLLM, Groq, LiteLLM) works via `openai` with a custom `--api-base`.

## MCP Server & Cross-Client Skill Setup

Install the bundled [`evolve-mcp`](./skills/evolve-mcp/SKILL.md) skill across Antigravity, Claude Code, Codex, and Cursor:

```bash
evolve init-skills --target all --scope global
# Or install into the current workspace (.claude/skills & .agents/skills):
evolve init-skills --target all --scope project
```

Configure the MCP server (`stdio` keeps `stdout` pure JSON-RPC; HTTP serves `/mcp` with Host/Origin DNS-rebinding guards):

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

For **Codex CLI** (`~/.codex/config.toml`):

```toml
[mcp_servers.evolve]
command = "evolve"
args = ["mcp", "--transport", "stdio"]
env = { EVOLVE_LOG = "warn" }
```

- **8 Core Workspace-First Tools**: `evolve_run_init` (accepts `evaluator_path`, auto-evaluates seed when `seed_metrics` is omitted, configurable `max_code_length` with default `262144` / `0` = unlimited), `evolve_next_task` (exposes `search_mode`, `specialist_pairs`, and hotspots), `evolve_evaluate` (multi-file `candidate_paths`, closed-loop `tpe_trial_id`), `evolve_eval_poll`, `evolve_tpe_suggest`, `evolve_status`, `evolve_search_archive`, `evolve_handoff_brief`.
- **2 Search-Intelligence Tools**: `evolve_probe` (`decompose` / `record_only` 4-phase cost & paradigm probing), `evolve_record_insight` (persist refuted hypotheses & dead-end paradigms).
- **11 OpenEvolve-Compatible Tools**: `evolve_init`, `evolve_propose`, `evolve_commit`, `evolve_apply_diff`, `evolve_migrate`, `evolve_checkpoint`, `evolve_resume`, `evolve_best`, `evolve_inspect_program`, `evolve_list_sessions`, `evolve_close`.
- **7 `evolve://` Resource Templates**: `summary`, `programs/{id}/source{?lines}`, `programs/{id}/diff`, `programs/{id}/profile`, `programs/{id}/log`, `programs/{id}/artifacts`, and `evolve://docs/evaluator-contract` (1-indexed inclusive `?lines=start-end` slicing keeps responses `<400` tokens).
- **3 Built-in Prompts**: `evolve_loop`, `evolve_postmortem`, `evolve_flush_restart`.
- **Security**: mutating tools reject credential/secret-like keys in raw JSON arguments; `--transport http` enforces loopback binding and origin validation.

## Embedded Live Web UI

Run `evolve ui --dir .evolve` (or pass `--with-ui` to `evolve run` / `evolve mcp --transport http` to share one port). All assets are embedded in the binary with strict CSP (`default-src 'self'`, `X-Frame-Options: DENY`, `nosniff`, `no-referrer`, `no-store`), featuring a live **EN / 中文** bilingual toggle (`localStorage`: `evolve_ui_lang`), **Search Mode** badge, **Amdahl cost & compile-tax breakdown** bars (`overview`), and **Dead-End Paradigm Ledger** table (`bandit`) across 6 tabs (`overview`, `map-elites`, `pareto`, `lineage`, `islands`, `bandit`) backed by:

- `GET /api/health` · `GET /api/runs` · `GET /api/runs/{id}/snapshot`
- `GET /api/runs/{id}/programs/{pid}` · `GET /api/runs/{id}/diff/{pid}`
- `GET /api/runs/{id}/map-elites?island=` · `GET /api/runs/{id}/pareto?frontier_type=`
- `GET /api/runs/{id}/tree` · `GET /api/runs/{id}/bandit` · `GET /api/runs/{id}/migrations` · `GET /api/runs/{id}/insights`
- `GET /events` (live Server-Sent Events stream)

## Release Benchmark Results

Measured in `--release` profile against baseline commit `9bcb821`. Total core-8 batch wall time dropped from **`66,132.28 ms` to `1,252.21 ms` (`52.81×` faster)** with **8/8 exact parity checksum matches**:

| Benchmark | Workload | Baseline Median (µs) | After Median (µs) | Speedup | Checksum Match |
| --- | --- | ---: | ---: | ---: | :---: |
| `novelty_check_500` | `LocalNoveltyChecker::check` (500 × 200-line Python, 200 queries) | 58,971,653.00 | 90,042.21 | **654.93×** | `193.66` (10/10 novel) |
| `pareto_admit_and_freq_500` | 500 admits × 64 buckets + `frequencies()` | 12,931.42 | 877.83 | **14.73×** | `3472.23` |
| `map_elites_admit_rebin_5000` | 5,000 admits (pop=1000) + `rebin_all` + 500 `top_k` | 226,812.29 | 9,768.58 | **23.22×** | `6975.0` |
| `tpe_ask_tell_300` | `MultivariateTpe` ask+tell, 300 trials × 12 mixed params | 49,977.46 | 18,012.75 | **2.77×** | `12.4` |
| `sqlite_commit_batch_500` | 500 `commit_bundle` + 500 `search_candidates` | 297,681.33 | 99,220.08 | **3.00×** | `2960.0` |
| `code_ops_1000` | diff + block guard + param subst × 1,000 (300-line file) | 37,351.38 | 6,673.02 | **5.60×** | `73030.6` |
| `parent_select_1000` | 3 strategies × 1,000 selects over 500 programs | 44,602.71 | 6,077.29 | **7.34×** | `135000.0` |
| `bandit_and_mcts_10000` | `AsymmetricUcb` + `MctsTree` × 10,000 steps | 141,863.71 | 21,486.67 | **6.60×** | `53.65` |

> **Honest benchmark notes**
> - Inside `map_elites_admit_rebin_5000`, `admit` is `19.55×` faster and `top_k_500` is `423.46×` faster, while the `rebin_all` sub-metric regressed slightly (`307.50 µs` → `665.04 µs`, `0.46×`).
> - Extra LSH benchmark `novelty_index_check_500` (`NoveltyIndex::check`, `verify_near=true`) ran in `106,966.96 µs` batch (`551.31×` vs baseline) with faster per-query median (`287.33 µs` vs `368.65 µs`) but higher tail latency (`p95 1,778.16 µs` vs `805.37 µs`) and shifted `novel_count` (`0` vs `10`, checksum `194.55` vs `193.66`) because it recomputes exact shingle Jaccard for borderline near-duplicates (`combined > threshold - 0.08`), whereas `LocalNoveltyChecker::check` uses MinHash estimates only.
> - `tpe_ask_tell_300` (`2.77×`) and `sqlite_commit_batch_500` (`3.00×`: `2.15×` commit, `5.38×` search) reflect real algorithmic and SQLite WAL transaction bounds rather than artificial skipping.

## Build, CI & License

```bash
# Full verification gate: workspace check, clippy -D warnings, tests, gp-ego feature,
# golden parity coverage, architecture boundary lints, and tracked-artifact hygiene
./scripts/ci_check.sh
```

Licensed under **Apache-2.0**.
