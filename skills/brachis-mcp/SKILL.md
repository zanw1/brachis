---
name: brachis-mcp
description: >-
  Drive the 31-tool pure Workspace-First brachis-mcp server (8 brachis:// resources, 3 prompts)
  and headless zero-API-key CLI parity (`brachis tools`, `brachis call`, `brachis resource`, `brachis step`)
  with 4 orthogonal modes (adaptive, breakthrough, micro_kernel, portfolio), unified True Supernet
  (`EBR` unit-RMS sphere + SXM 75% pool + `ASG/FSM-D/Hier-IB` automaton + `MaAS/AgentConductor`
  14-operator DAG + `SeaEvo/Evade/DGM` strategy space), `brachis_supernet` (7 actions), 3-layer
  anytime-valid statistics (`E-valuator`, `ShiryaevRobertsDetector`/`CusumEDetector`, `e-LOND`
  online FDR), forced two-stage PlanSearch ideation, zero-budget CPython 3.13 bytecode precheck,
  Hedged-EB/Yuen paired ABBA + FinalRegimeSimulator, cross-process flock isolation, AHE 2-Bit
  ChangeManifest attribution, AutoFolio pairwise regret LOOCV (`n >= 4`), Cranelift-style `aegraph`
  + `egglog 3.0.0` (`source_path` + `function_name`), PEP 669 complexity CEGIS, 13 built-in global
  micro-kernel KB cards, cleanroom_spec export, and <400-token discipline.
---

# brachis-mcp — Unified Brachis Backend

Workspace-First optimization engine: edit candidate files natively inside workspace or isolated per-branch Git worktrees (`.brachis/runs/<run_id>/branches/b<idx>/`), while the Rust kernel manages the unified True Supernet (`EBR` unit-RMS sphere + SXM 75% pool + `ASG/FSM-D/Hier-IB` automaton + `MaAS/AgentConductor` 14-operator DAG + `SeaEvo/Evade/DGM` strategy space), 3-layer anytime-valid statistics (`E-valuator`, `ShiryaevRobertsDetector`/`CusumEDetector`, `e-LOND` online FDR), gap-ratio `eta` routing, two-stage `PlanSearch` sketches, zero-budget `PreGate` + CPython 3.13 bytecode quotas, global `flock` + Docker resource isolation, Hedged-EB / Yuen paired ABBA gates, Final-regime simulation, AHE 2-Bit `ChangeManifest` attribution, automatic `usage_events` ROI accounting, VoI stopping, 5 synthesis engines (Cranelift-style `aegraph` + `egglog 3.0.0`, `AutoFolio` pairwise regret LOOCV, 13 built-in global KB cards), and atomic SQLite/JSONL persistence.

```bash
brachis init-skills --target all --scope global
brachis mcp --transport stdio --state-dir .brachis            # stdout = JSON-RPC only
brachis mcp --transport http --bind 127.0.0.1:8787 --with-ui # /mcp + EN/中文 UI
brachis tools                                                # headless zero-API-key parity
brachis call <tool> --args '{...}'                           # direct tool invocation (alias: --json; brachis_evaluate runs synchronously)
brachis resource <uri>                                       # read brachis:// resource (supports ?lines=start-end)
brachis step --run-id <id> [--island-id <idx>] [--include-tpe] # issue or replay next supernet task ticket (does not run evaluation)
```

## Iron Laws

1. **Profile before mutating**: call `brachis_run_init` → `brachis_profile_task` to establish `supernet_tier` (`concept_discovery` / `micro_arch_push` / `lock_defense`), `gap_ratio_eta = T_inc / T_target`, CPython 3.13 bytecode health, and `FinalRegimeSimulator` projections.
2. **Respect 2-stage `PlanSearch`**: when `brachis_next_task` returns `phase="ideation"` (`eta > 1.35x` or stalled), call `brachis_submit_observations` with `>= 3` distinct mathematical/VM observations to unlock pairwise second-order `bound_sketch` tickets before editing code.
3. **Precheck at zero budget**: run `brachis_precheck` before `brachis_evaluate` to catch syntax, `co_nlocals > 16`, `LOAD_FAST_CHECK`, `raw.split()`, compliance, or literal-only diffs with `budget_burned=false` (0 iterations consumed; `PreGate` also allows up to 5 free retries on the active ticket).
4. **Always close the loop with `change_manifest`**: pass `ticket_id` and a falsifiable `change_manifest` into `brachis_evaluate`; `AccidentalNoiseWin` (`score_up=true, prediction_hit=false`) blocks silent promotion.
5. **Respect `source_root` & `<400`-token discipline**: when `branch_index` is bound, edit inside `worktree_path`, slice large artifacts lazily via `?lines=start-end` on any of the 7 run-scoped `brachis://` resources, and never pass secrets/API keys.

## Quick Decision Matrix

| Goal / Signal | Exact Tool Call | Key Parameters |
|---|---|---|
| Initialize run (auto-loads `brachis.toml`) | `brachis_run_init` | `workspace_dir`, `preset` (`adaptive`/`breakthrough`/`micro_kernel`/`portfolio`), `if_exists`, `guard_metrics`, `compliance_mode`, `enforce_change_manifest` |
| Profile invariants, `eta`, bytecode & Final cliff | `brachis_profile_task` | `run_id`, `problem_keywords`, `candidate_paths`, `incumbent_steady_ms`, `target_steady_ms`, `compile_load_ms_per_proc`, `solve_ms_per_instance` |
| Zero-budget dry-run (0 iterations burned) | `brachis_precheck` | `run_id`, `candidate_paths`, `branch_index`, `semantic_delta`, `change_manifest` |
| Unlock `ConceptDiscovery` tickets | `brachis_submit_observations` | `run_id`, `observations` (`>= 3` objects `{"statement": "...", "id"?: "...", "algebraic_basis"?: "..."}`), `max_sketches` |
| Open isolated physical branch worktree | `brachis_checkout_branch` | `branch_index`, `island_id`, `origin`, `direction_id`, `baseline_mode`, `reset_to_base` |
| Get next ticket + `phase` + `bound_sketch` | `brachis_next_task` | `run_id`, `island_id`, `include_tpe` |
| Evaluate with paired ABBA + 2-Bit attribution | `brachis_evaluate` | `run_id`, `candidate_paths`, `ticket_id`, `branch_index`, `hypothesis`, `change_manifest`, `semantic_delta` |
| 4-phase decompose or paired A/B probe | `brachis_probe` | `mode` (`decompose`/`ab_bench`/`record_only`), `docker_image`, `io_protocol`, `repeats` |
| Synthesize compile-tax-aware specialist router | `brachis_portfolio_dispatch` | `run_id`, `include_archive_members`, `max_depth`, `emit_to_branch` |
| Differential oracle + PEP 669 complexity fuzz | `brachis_adversarial_cegis` | `run_id`, `target_path`/`branch_index`, `seed_path`, `generator_path`, `complexity_fuzz` |
| Extract MDL primitives + global zero-frame cards | `brachis_extract_primitives` | `run_id`, `problem_keywords`, `max_primitives`, `max_blueprints`, `max_body_size` |
| Unified True Supernet control plane | `brachis_supernet` | `action` (`inspect`/`gepa_merge`/`mcts_thought_align`/`evolve_strategy`/`reset_window_monitor`/`commit_paradigm`/`release_ticket`), `run_id`, `slot`, `payload` |
| Optimize bitwise/RVSDG kernel (`aegraph` + `egglog 3.0.0`) | `brachis_eqsat_optimize` | `expr` (S-expr OR infix) or `source_path` + `function_name`, `target` (`cpython_bigint`/`native_word64`) |
| Tune `EVOLVE-PARAM(...)` constants on a branch | `brachis_tpe_suggest` | `run_id`, `branch_index` or `candidate_id`, `algorithm` (`tpe`/`gp_ego`) |
| Offline 5-point β policy replay & hot-swap | `brachis_dream_replay` → `brachis_promote_policy` | `policy`, `archive_current_trace` |
| Export verified files or zero-leak `cleanroom_spec` | `brachis_export_champion` | `run_id`, `target_dir`, `export_mode` (`verified_files`/`cleanroom_spec`/`both`) |
| List active + persisted runs / hand off context | `brachis_list_runs` / `brachis_handoff_brief` | Transparent SQLite auto-resume on any tool call |

## All 31 Pure Workspace-First MCP Tools, 8 Resources & 3 Prompts

- **Core Loop (8)**: `brachis_run_init`, `brachis_next_task`, `brachis_evaluate`, `brachis_eval_poll`, `brachis_tpe_suggest`, `brachis_status`, `brachis_search_archive`, `brachis_handoff_brief`.
- **Supernet & Zero-Budget Control Plane (5)**: `brachis_list_runs`, `brachis_profile_task`, `brachis_precheck`, `brachis_submit_observations`, `brachis_supernet` (7 actions: `inspect`, `gepa_merge`, `mcts_thought_align`, `evolve_strategy`, `reset_window_monitor`, `commit_paradigm`, `release_ticket`).
- **Diagnostics, Branching & Policy Replay (5)**: `brachis_probe`, `brachis_record_insight`, `brachis_checkout_branch`, `brachis_dream_replay`, `brachis_promote_policy`.
- **Breakthrough Synthesis & Export (5)**: `brachis_portfolio_dispatch` (`AutoFolio` pairwise regret LOOCV, `n >= 4`), `brachis_adversarial_cegis`, `brachis_extract_primitives` (13 built-in global KB micro-kernel cards), `brachis_eqsat_optimize` (Cranelift-style `aegraph` + `egglog 3.0.0`, `source_path` + `function_name`), `brachis_export_champion`.
- **External Evaluation, Provenance & Recovery (8)**: `brachis_capabilities`, `brachis_freeze_proposal`, `brachis_commit_external_result`, `brachis_get_receipt`, `brachis_events_since`, `brachis_recovery_state`, `brachis_review_measurement`, `brachis_record_usage`.
- **Resources (8)**: `brachis://runs/{run_id}/summary{?lines}`, `.../insights{?lines}`, `.../programs/{id}/source{?path,lines}` (alias: `.../candidates/{id}/source{?path,lines}`), `.../diff{?lines}`, `.../profile{?lines}`, `.../log{?lines}`, `.../artifacts{?lines}`, `brachis://docs/evaluator-contract`.
- **Prompts (3)**: `brachis_loop`, `brachis_postmortem`, `brachis_flush_restart`.
- **Headless Zero-API-Key CLI Parity**: `brachis tools`, `brachis call` (`--args` / alias `--json`; forces `async_mode=false` on `brachis_evaluate` so background jobs are not orphaned on exit), `brachis resource`, `brachis step` (issues or replays the next supernet task ticket without running evaluation).

## Key Operational Notes

- **4 Orthogonal Modes**: `adaptive`, `breakthrough`, `micro_kernel`, `portfolio` (all 12 legacy preset names deserialize cleanly via aliases).
- **Change Manifest Gate (`enforce_change_manifest`)**: defaults to `false` in `MetrologyConfig`; pass `enforce_change_manifest=true` in `brachis_run_init` (or `--enforce-change-manifest` in `brachis run`) to require a falsifiable `change_manifest` before evaluation and block `AccidentalNoiseWin` promotion.
- **3-Layer Anytime-Valid Statistics**: `E-valuator` sequential gate, `ShiryaevRobertsDetector` / `CusumEDetector` anchor drift recalibration (`e_detector_state`), and `e-LOND` online FDR control (`online_fdr_state`).
- **Cross-Process Isolation**: full-tier benchmarks acquire a global `flock` lease (`BRACHIS_BENCH_LOCK_PATH`), apply `getloadavg` backoff, and pass Docker `--cpus`, `--memory`, `--pids-limit`, and optional `--cpuset-cpus`.
- **Auto Usage & VoI Stop**: every evaluation and probe auto-records an idempotent `usage_events` row (`CostBasis::Unknown` when unpriced), reports `roi_ms_per_usd`, and drives VoI-aware `saturation_status.advice`.
- **Cleanroom Export**: `export_mode="cleanroom_spec"` writes `CLEANROOM_SPEC.md` (Black/State/Clear-Box quotas + zero source literals) without copying raw `.py`/`.rs` champion text.
- **Zero Versioned Identifiers**: never introduce `_v1`, `_v2`, `-v2`, `V16` in candidate symbols or direction IDs — `PreGate` rejects them.
