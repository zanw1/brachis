---
name: brachis-mcp
description: >-
  Drive the 6-tool Brachis MCP adapter (`brachis_workspace`, `brachis_evolve`,
  `brachis_evaluate`, `brachis_synthesize`, `brachis_diagnose`, `brachis_exec`),
  `brachis://` resources, bounded Monty/Rhai Code Mode, and zero-API-key CLI parity.
---

# brachis-mcp — Operator Workflow

Discover exact tool actions and parameter schemas dynamically via `tools/list`,
`brachis tools --json`, or `brachis://tools/{tool}/{action}/schema` instead of guessing fields.

## Headless CLI Entrypoints

```bash
brachis mcp --transport stdio --state-dir .brachis            # stdout = JSON-RPC only
brachis mcp --transport http --bind 127.0.0.1:8787 --with-ui  # /mcp + Web UI
brachis tools --json
brachis call brachis_workspace --args '{"action":"init","dry_run":true}'
brachis resource brachis://workspace/config --json
brachis step --run-id <id>
```

## Non-Negotiable Operator Rules

1. Run `brachis_evaluate(action="precheck")` before spending evaluation budget.
2. Isolate competing candidate edits in branch worktrees (`brachis_evolve(action="checkout_branch")`).
3. Before `export_champion`, verify `brachis_diagnose(action="replay")` and `brachis_evaluate(action="t3_full_bench", robust_audit=true)`.
4. Use `brachis_workspace(action="snapshot" | "rollback")` for full atomic SQLite + Governor state checkpoints.
5. Never pass secrets in tool args or introduce versioned symbol suffixes (`_v1`/`_v2`/`V2`).
