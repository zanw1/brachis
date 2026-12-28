---
name: evolve-mcp
description: Drive the Workspace-First evolve-mcp server (19 tools, 5 evolve:// resources, 3 prompts) to optimize algorithms and code with native workspace edits, statistical gates, and bounded <400-token context discipline.
---

# evolve-mcp

Use `evolve-mcp` as a **Workspace-First** evolutionary optimization backend. Edit candidate source files natively in your workspace; let the server manage archives, diffs, profiler hotspots, TPE parameter hints, and SQLite/JSONL lineage.

## Quick Setup

```bash
evolve init-skills --target all --scope global   # installs evolve-mcp + prints client snippets
evolve mcp --transport stdio --state-dir .evolve # stdio (stdout = JSON-RPC only, logs = stderr)
evolve mcp --transport http --bind 127.0.0.1:8787 --with-ui  # Streamable HTTP /mcp + live UI
```

## Core 8-Tool Workspace-First Loop

1. `evolve_run_init` — register a run (`workspace_dir`, `run_name`, `preset`, `initial_program_path`, `num_islands`) without modifying workspace files.
2. `evolve_next_task` — fetch metadata-only parent, up to 2 inspirations, Top-3 profiler hotspots, up to 5 recent failures, and optional TPE trial (`include_tpe: true`).
3. Edit candidate files directly with your native file editor (never pass full code blobs into `evolve_run_init`).
4. `evolve_evaluate` — hash, diff, execute evaluator + profiler, and commit `candidate_paths` (`parent_id`, `hypothesis`; set `async_mode: true` for long runs).
5. `evolve_eval_poll` — poll or cancel an async `job_id` / SEP-2663 `task_id`.
6. `evolve_tpe_suggest` — request hyperparameter trials (TPE / Sobol / CMA-ES / NSGA-II) for tunable constants without mutating files.
7. `evolve_status` / `evolve_search_archive` — inspect compact run snapshots or paginated archive metadata (`limit` default `5`, max `20`).
8. `evolve_handoff_brief` — emit a stateless 1–2 KB Fork-and-Flush Markdown brief after stagnation (e.g., 5 non-improving evaluations) to resume in a fresh context.

## 11 OpenEvolve-Compatible Tools

`evolve_init`, `evolve_resume`, `evolve_propose`, `evolve_commit`, `evolve_apply_diff`, `evolve_migrate`, `evolve_checkpoint`, `evolve_best`, `evolve_inspect_program`, `evolve_list_sessions`, `evolve_close`. (`evolve_status` serves both `run_id` and `session_id`.)

## Progressive `evolve://` Resources & 3 Prompts

Never dump full files or logs into context. Follow `resource_link` URIs and slice lines lazily:

- `evolve://runs/{run_id}/summary` — compact JSON snapshot
- `evolve://runs/{run_id}/programs/{id}/source{?lines}` — 1-indexed inclusive slice (e.g. `?lines=40-90`)
- `evolve://runs/{run_id}/programs/{id}/diff` — unified diff vs parent
- `evolve://runs/{run_id}/programs/{id}/profile` — profiler hotspot report
- `evolve://runs/{run_id}/programs/{id}/log` — stdout/stderr/traceback log

Built-in MCP prompts: `evolve_loop` (`run_id`, optional `goal`), `evolve_postmortem` (`run_id`, optional `program_id`), `evolve_flush_restart` (`run_id`).

## Operating Rules

- **<400-token discipline**: keep tool calls minimal; request `?lines=start-end` only for lines you plan to inspect or edit.
- **Zero-secret input guard**: never pass API keys, tokens, or credentials in tool arguments (`evolve_run_init`, `evolve_evaluate`, `evolve_init`, `evolve_commit` reject secret-like keys).
- **Clean stdio transport**: in `stdio` mode, `stdout` is strictly JSON-RPC frames; keep `EVOLVE_LOG` diagnostics on `stderr`.
- **CLI checks**: run `evolve bench --entry <file> --warmup 1 --repeats 5 --null-repeats 3` for wait4 net-CPU timing, or `evolve tune <target> --eval-cmd <cmd> --algo tpe --trials 30` for constant sweeps.
- **Fork-and-Flush**: on stagnation, call `evolve_handoff_brief`, open a fresh context, and continue strictly from persisted run state.
