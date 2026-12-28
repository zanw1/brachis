---
name: evolve-mcp
description: Drive the 21-tool evolve-mcp server (7 evolve:// resources, 3 prompts) with diagnostic-first 4-phase search, multi-file staging, and <400-token context discipline.
---

# evolve-mcp

Workspace-First optimization backend: edit files natively; the server tracks archives, diffs, compile-tax breakdowns, dead-end paradigms, TPE trials, and SQLite/JSONL lineage.

```bash
evolve init-skills --target all --scope global
evolve mcp --transport stdio --state-dir .evolve            # stdout = JSON-RPC only
evolve mcp --transport http --bind 127.0.0.1:8787 --with-ui # /mcp + EN/中文 UI
```

## 4-Phase Diagnostic-First Workflow

- **Phase 0 — Diagnose** (no premature `include_tpe: true`): call `evolve_probe(mode="decompose")` (or inspect `phase_breakdown_ms`) before mutating. Quantify `null_entry_ms`, `imports_only_ms`, `compile_load_ms`, `full_solve_ms`, and Amdahl `%`.
- **Phase 1 — Architectural & Algorithmic Search**: configure `sandbox_mode: "trusted_host"` (Docker-backed harnesses) or `"docker"` (native hardened container); pass co-evolving files in `candidate_paths` (MCP default `max_code_length: 262144`, `0` = unlimited). Honor `evolve_next_task.search_mode` (`diagnose`, `architectural_pivot`, `structural_refactor`, `merge_specialists`, `local_tune`). Log refuted ideas via `evolve_record_insight` or `evolve_probe(mode="record_only")`.
- **Phase 2 — Specialist Synthesis**: when `specialist_pairs` win disjoint buckets, synthesize adaptive dispatch or merge.
- **Phase 3 — Late-Stage Tuning**: only after entering `local_tune`, tune `EVOLVE-PARAM(...)` via closed-loop `evolve_tpe_suggest` -> `evolve_evaluate(tpe_trial_id=...)`.

## Tools (21)

- **Core (8)**: `evolve_run_init`, `evolve_next_task`, `evolve_evaluate`, `evolve_eval_poll`, `evolve_tpe_suggest`, `evolve_status`, `evolve_search_archive`, `evolve_handoff_brief`.
- **Search-Intelligence (2)**: `evolve_probe`, `evolve_record_insight`.
- **OpenEvolve-Compat (11)**: `evolve_init`, `evolve_resume`, `evolve_propose`, `evolve_commit`, `evolve_apply_diff`, `evolve_migrate`, `evolve_checkpoint`, `evolve_best`, `evolve_inspect_program`, `evolve_list_sessions`, `evolve_close`.

## Resources (7 `evolve://`) & Prompts (3)

Slice lazily via `resource_link` URIs:
- `evolve://runs/{run_id}/summary` · `.../programs/{id}/source{?lines}` (`?lines=40-90`)
- `.../programs/{id}/diff` · `.../profile` · `.../log` · `.../artifacts`
- `evolve://docs/evaluator-contract`

Prompts: `evolve_loop`, `evolve_postmortem`, `evolve_flush_restart`.

## Python Evaluator Contract

Set `evaluator_path` in `evolve_run_init` (auto-evaluates seed if `seed_metrics` omitted). Define `evaluate(program_path)` or `evaluate_stage1..3(program_path)`. Env vars: `EVOLVE_CANDIDATE_DIR`, `EVOLVE_CANDIDATE_FILES`, `EVOLVE_WORKSPACE_DIR`. Return keys: `combined_score`, `per_task_scores` / `case_scores` / `bucket_scores`, `timing_ms` / `phase_breakdown_ms`, `compile_load_ms`, `hotspots`, `samples`, `null_model_delta`, `error`, `artifacts`. Spec: `evolve://docs/evaluator-contract`.

## Rules

- Keep calls `<400` tokens (`?lines=start-end`); no secrets in tool args; `EVOLVE_LOG` to `stderr` in `stdio` mode.
- CLI: `evolve bench --decompose` for 4-phase timing. On stagnation: `evolve_handoff_brief` + fresh context (Fork-and-Flush).
