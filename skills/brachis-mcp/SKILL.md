---
name: brachis-mcp
description: >-
  Drive the thin 6-tool Brachis MCP adapter (`brachis_workspace`, `brachis_evolve`,
  `brachis_evaluate`, `brachis_synthesize`, `brachis_diagnose`, `brachis_exec`),
  1 static + 16 templated read-only `brachis://` resources, 3 prompts (`/evolve_kernel`,
  `/diagnose_rejection`, `/audit_champion`), bounded Monty Python & Rhai Code Mode, and unified
  CLI parity (`brachis workspace|evolve|evaluate|synthesize|diagnose|exec`, `tools`, `call`,
  `resource`, `step`) backed by `brachis-api`.
---

# brachis-mcp — 6-Tool Unified Brachis Adapter

All optimization state, evaluation, idempotency (`Uuid::new_v5` + pure `blake3`), projections, and
Code Mode orchestration live in the single-source-of-truth `brachis-api` crate. `brachis-mcp` is a
thin `rmcp` protocol adapter exposing **strictly 6 tools**, **1 static + 16 templated read-only
`brachis://` resources**, and **3 prompts** (>95% smaller `tools/list` schema footprint than the
legacy multi-tool surface).

```bash
brachis mcp --transport stdio --state-dir .brachis            # stdout = JSON-RPC only
brachis mcp --transport http --bind 127.0.0.1:8787 --with-ui  # /mcp + Web UI
brachis tools --json                                          # Single-source-of-truth registry
brachis call brachis_workspace --args '{"action":"init","dry_run":true}'
brachis resource brachis://workspace/config --json
brachis step --run-id <id> [--island-id <idx>] [--include-tpe] [--dry-run]
brachis diagnose --action gate-margins --run-id <id> --json
brachis exec --script 'workspace(#{ action: "list_runs" })' --dry-run
```

## 6 Canonical MCP Tools

| Tool | Actions | Purpose |
|---|---|---|
| `brachis_workspace` | `capabilities`, `init`, `status`, `list_runs`, `search_archive`, `snapshot`, `rollback`, `export_champion` | Workspace lifecycle, BLAKE3 snapshots/rollback, archive search, verified export |
| `brachis_evolve` | `ask_ticket`, `submit_ticket`, `submit_observations`, `freeze_proposal`, `commit_external`, `checkout_branch`, `dream_replay`, `consolidate_dream`, `promote_policy`, `supernet_op`, `record_insight`, `record_usage`, `release_ticket`, `handoff_brief` | Ticket loop, PlanSearch observations, isolated branch worktrees, Dream-RSI replay & deferred consolidation, supernet & ledger writes |
| `brachis_evaluate` | `t1_contract`, `t2_racing`, `t3_full_bench`, `probe_env`, `precheck`, `profile_task`, `review_measurement` | Tiered evaluation, `async_mode` / `poll_job`, optional 5-check `robust_audit` |
| `brachis_synthesize` | `sketch_expand` (PlanSearch observations OR `Sketch-IR` 6 families), `eqsat_fuse` (Luminal markers + lossless CST splice), `cegis_verify` (dual-oracle + `oxiz` `QF_BV` SMT), `portfolio_dispatch`, `extract_primitives`, `tpe_suggest` | PlanSearch/`Sketch-IR` templates, `aegraph` + `egglog`, `oxiz`/CEGIS, Hydra/AutoFolio, MDL, TPE |
| `brachis_diagnose` | `counterfactual_tci` (hunk `TCI` + repair hints), `gate_margins` ($\epsilon_t$, signed margins, `GateReceipt`s, optional `cel_predicate`), `lineage_diff`, `recovery_state`, `receipt`, `events_since`, `replay` | Read-only diagnostics, counterfactual TCI, soft margins, CEL check, receipts, ledger replay |
| `brachis_exec` | `language` or `action` alias: `"python" \| "monty"` (Monty sandbox) or `"rhai"` (default) | Bounded Code Mode composing domain calls and `read_resource` in one turn |

Every tool supports `dry_run: true` for deterministic preview with idempotency key derivation.
Unknown tool names or mistyped `action` values return structured error JSON with `valid_values`
and `did_you_mean` recovery hints. Legacy `evolve_*` prefixes and common action aliases normalize
automatically.

## Read-Only `brachis://` Resources (1 Static + 16 Templates)

- `brachis://workspace/config` — state dir, engine capabilities, and discovered runs.
- `brachis://runs/{id}/status{?lines}` — compact run status snapshot.
- `brachis://runs/{id}/supernet/dag{?lines}` — True Supernet operator DAG, EBR, and weights.
- `brachis://runs/{id}/archives/{island}/pareto{?lines}` — Pareto frontier entries for an island.
- `brachis://runs/{id}/ledger/receipts/{ticket_id}{?lines}` — receipt lookup by ticket/request/attempt ID.
- `brachis://runs/{id}/events{?lines}` — ordered append-only run events (`?after_event_seq=&limit=`).

- `brachis://tools/schemas` — required/optional parameter schemas for every `(tool, action)` pair.
- `brachis://tools/{tool}/{action}/schema` — single-action parameter schema without bloating `tools/list`.

Artifact detail templates (`runs/{id}/summary{?lines}`, `insights{?lines}`, `programs/{cid}/{source,diff,profile,log,artifacts}{?lines}`,
`docs/evaluator-contract`) are also listed in `resources/templates/list` for lazy `?lines=start-end` fetching.

## 3 MCP Prompts

- `/evolve_kernel` — Profile → Ideation/Sketch → Branch Edit → Precheck → Tiered Evaluate loop.
- `/diagnose_rejection` — Counterfactual TCI, gate margins, lineage diff, and insight logging.
- `/audit_champion` — Ledger replay, CEGIS, `t3_full_bench` (`robust_audit=true`), and export.

## Code Mode (`brachis_exec`)

`brachis_exec` executes bounded scripts via the pluggable `ExecRuntime` trait (`python`/`monty`
sandbox or resource-bounded `rhai` with op, depth, size, and host-call limits; zero filesystem/network
access). Exposed host helpers: `workspace(args)`, `evolve(args)`, `evaluate(args)`, `synthesize(args)`,
`diagnose(args)`, `call(domain, args)`, `read_resource(uri)` (auto-parses JSON in Monty), and
`log(msg)`. Setting `dry_run: true` propagates `dry_run: true` to all host calls.

## Operational Rules

1. Never pass credentials, API keys, or token literals in tool arguments (S14 zero-secret guard).
2. Always run `brachis_evaluate(action="precheck")` before burning evaluation budget.
3. Isolate parallel candidate edits in branch worktrees via `brachis_evolve(action="checkout_branch")`.
4. Use `brachis_diagnose(action="replay")` and `brachis_evaluate(action="t3_full_bench", robust_audit=true)` before `export_champion`.
5. Never introduce versioned internal identifiers (`_v1`, `_v2`, `V2`).
