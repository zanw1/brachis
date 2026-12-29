---
name: evolve-mcp
description: Drive the 29-tool evolve-mcp server (7 evolve:// resources, 3 prompts) with diagnostic-first 4-phase search, W×R physical branch worktrees, Hydra portfolio/dispatcher synthesis, adversarial CEGIS verification, MDL primitive/morphism extraction, bounded equality-saturation kernel optimization, verified champion export, offline trace-replay policy promotion, and <400-token context discipline.
---

# evolve-mcp

Workspace-First optimization backend: edit files natively (or inside per-branch Git worktrees); the server tracks archives, diffs, mutually exclusive Amdahl compile-tax breakdowns, 3-layer orthogonal acceptance gates, dead-end paradigms, Hydra specialist portfolios, shrunk CEGIS counterexamples, MDL primitive banks, bounded equality-saturation rewrites, offline replay policy promotion, TPE trials, and atomic SQLite/JSONL lineage.

```bash
evolve init-skills --target all --scope global
evolve mcp --transport stdio --state-dir .evolve            # stdout = JSON-RPC only
evolve mcp --transport http --bind 127.0.0.1:8787 --with-ui # /mcp + EN/中文 UI
```

## 4-Phase Diagnostic-First + Synthesis & Replay Workflow

- **Phase 0 — Diagnose** (no premature `include_tpe: true`): call `evolve_probe(mode="decompose")` (supports `target_branch_index`, `target_candidate_id`, read-only `input_dir`, and `io_protocol="makefun_dir"`) and `evolve_extract_primitives` to inspect `evaluator_contract_digest` and ranked untried reformulation morphisms avoiding `dead_ends` and `sibling_tabu`.
- **Phase 1 — Multi-Branch Architectural Search (`BranchGrid W × R`)**: call `evolve_checkout_branch` to open isolated physical worktrees (`.evolve/runs/<run_id>/branches/b<idx>/`) with `baseline_mode` (`clean_with_champion_history` vs `ratchet_champion`). Pass `ticket_id` from `evolve_next_task` into `evolve_evaluate` (supports dynamic multi-file splits inside branch worktrees) so `island_id`, `variation_op`, `branch_index`, and virtual-loss accounting stay closed-loop.
  - **3-Layer Orthogonal Acceptance Gates**: (1) `ValidMeasurement` updates bandit reliability/rewards for every passed evaluation; (2) `SteppingStoneAdmit` preserves parent-improving, incubating-branch (`R` steps), Hydra VBS niche specialist, Pareto, and MAP-Elites stepping stones; (3) `ChampionPromote` strictly requires `EvalTier::Full` + statistical promotion (`paired_ttest` / `wilcoxon_signed_rank` / Welch / MW-U / e-process) + `guard_metrics` before updating the global champion.
- **Phase 2 — Specialist Synthesis, Adversarial CEGIS, EqSat & Policy Replay**:
  - Use `evolve_portfolio_dispatch` to evaluate Hydra submodular VBS gap / Shapley attribution, cluster residual CART bottlenecks, and synthesize a CV-verified zero-dependency Python/Rust dispatcher (optionally emitted directly into a branch worktree).
  - Use `evolve_adversarial_cegis` to run dual-oracle differential verification with anytime timeouts, shrink failing/timeout counterexamples via `ddmin`, and persist deduplicated smoke fixtures into `counterexample_archive`.
  - Use `evolve_eqsat_optimize` for bounded equality-saturation kernel rewrites (`native_word64` or `cpython_bigint`) with 4,096-valuation custom rule falsification.
  - Periodically run `evolve_dream_replay` / `evolve_promote_policy` (5-point β ∈ {0.0, 0.25, 0.5, 0.75, 1.0} offline AUC minus parallelism penalty) to strictly validate controller/Rhai policies before live hot-swap.
- **Phase 3 — Late-Stage Tuning & Verified Export**: only after entering `local_tune`, tune `EVOLVE-PARAM(...)` via closed-loop `evolve_tpe_suggest` -> `evolve_evaluate(tpe_trial_id=...)`. Finish with `evolve_export_champion` to atomically write SHA-256 verified champion files (and optionally clean stale unlisted module files).

## Tools (29)

- **Core Loop (8)**: `evolve_run_init`, `evolve_next_task`, `evolve_evaluate`, `evolve_eval_poll`, `evolve_tpe_suggest`, `evolve_status`, `evolve_search_archive`, `evolve_handoff_brief`.
- **Diagnostics, Branching & Policy Replay (5)**: `evolve_probe`, `evolve_record_insight`, `evolve_checkout_branch`, `evolve_dream_replay`, `evolve_promote_policy`.
- **Breakthrough Synthesis & Verified Export (5)**: `evolve_portfolio_dispatch`, `evolve_adversarial_cegis`, `evolve_extract_primitives`, `evolve_eqsat_optimize`, `evolve_export_champion`.
- **Session & Checkpoint Tools (11)**: `evolve_init`, `evolve_resume`, `evolve_propose`, `evolve_commit`, `evolve_apply_diff`, `evolve_migrate`, `evolve_checkpoint`, `evolve_best`, `evolve_inspect_program`, `evolve_list_sessions`, `evolve_close`.

## Resources (7 `evolve://`) & Prompts (3)

Slice lazily via `resource_link` URIs:
- `evolve://runs/{run_id}/summary` · `.../programs/{id}/source{?lines}` (`?lines=40-90`)
- `.../programs/{id}/diff` · `.../profile` · `.../log` · `.../artifacts`
- `evolve://docs/evaluator-contract`

Prompts: `evolve_loop`, `evolve_postmortem`, `evolve_flush_restart`.

## Python Evaluator Contract

Set `evaluator_path` in `evolve_run_init` (auto-evaluates seed if `seed_metrics` omitted). Define `evaluate(program_path)` or `evaluate_stage1..3(program_path)`. Env vars: `EVOLVE_CANDIDATE_DIR`, `EVOLVE_CANDIDATE_FILES`, `EVOLVE_WORKSPACE_DIR`, `EVOLVE_BASELINE_DIR` (when `paired_interleaved_eval` is enabled). Return keys: `combined_score`, `per_task_scores` / `per_instance_cost_ms` / `instance_features`, `timing_ms` / `phase_breakdown_ms`, `compile_load_ms`, `hotspots`, `samples`, `null_model_delta`, `error`, `artifacts`. Spec: `evolve://docs/evaluator-contract`.

## Rules

- Keep calls `<400` tokens (`?lines=start-end`); no secrets in tool args; `EVOLVE_LOG` to `stderr` in `stdio` mode.
- Watch `binary_stale_warning` in `evolve_run_init` / `evolve_status` and restart the MCP server if rebuilt on disk.
- Never introduce version-suffixed code/symbol names (`_v1`, `_v2`, `V16`) — use descriptive semantic names matching the language's official style.
- CLI: `evolve bench --decompose` for 4-phase timing. On stagnation: `evolve_handoff_brief` + fresh context (Fork-and-Flush).
