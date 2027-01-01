---
name: brachis-mcp
description: >-
  Drive the 31-tool pure Workspace-First brachis-mcp server (8 brachis:// resources, 3 prompts)
  and headless zero-API-key CLI parity (`brachis tools`, `brachis call`, `brachis resource`, `brachis step`)
  with 4 orthogonal modes (adaptive, breakthrough, micro_kernel, portfolio), unified True Supernet
  (`lightweight_bandit` default fast-path vs `full_telemetry`; `EBR` unit-RMS sphere + SXM 75% pool +
  `ASG/FSM-D/Hier-IB` automaton + `MaAS/AgentConductor` 14-operator DAG + `SeaEvo/Evade/DGM` strategy
  space), `brachis_supernet` (8 actions incl. deterministic zero-LLM `vary_candidate`), single primary
  anytime-valid promotion gates (`E-valuator`/predictable `aKelly` sequential ABBA with `max_abba_pairs=12`,
  paired Yuen at `n>=6`, Tukey IQR outlier tagging, `ShiryaevRobertsDetector`/`CusumEDetector`, `e-LOND`
  online FDR), end-to-end structured `gate_diagnostics` + Proxy Mirage Guard, forced two-stage PlanSearch
  ideation, zero-budget tiered CPython 3.13 bytecode precheck (`<=16` optimal / `17..=24` warn /
  `25..=32` `require_measured_gain` / `>32` hard cap), deadlock-free `gate->slot->host` isolation,
  AHE 2-Bit ChangeManifest attribution, AutoFolio pairwise regret LOOCV (`n >= 4`) + single-file inliner,
  multi-language `aegraph` + `egglog 3.0.0` (`source_path` + `function_name` + empirical `verify_python`),
  PEP 669 complexity CEGIS (`source_path` alias), 13 built-in global micro-kernel KB cards, per-file
  `brachis_tpe_suggest` patching, cleanroom_spec export, and <400-token discipline.
---

# brachis-mcp — Unified Brachis Backend

Workspace-First optimization engine: edit candidate files natively inside workspace or isolated per-branch Git worktrees (`.brachis/runs/<run_id>/branches/b<idx>/`), while the Rust kernel manages the unified True Supernet (`lightweight_bandit` default fast-path vs `full_telemetry`; `EBR` unit-RMS sphere + SXM 75% pool + `ASG/FSM-D/Hier-IB` automaton + `MaAS/AgentConductor` 14-operator DAG + `SeaEvo/Evade/DGM` strategy space), single primary anytime-valid promotion gates (`E-valuator` / predictable `aKelly` betting sequential ABBA with `max_abba_pairs=12`, paired Yuen at `n>=6` / paired-t at `n<6` with Hodges-Lehmann shift > 0, Tukey IQR outlier tagging, `ShiryaevRobertsDetector`/`CusumEDetector`, `e-LOND` online FDR), end-to-end structured `gate_diagnostics` & Proxy Mirage Guard, gap-ratio `eta` routing, two-stage `PlanSearch` sketches, zero-budget `PreGate` + tiered CPython 3.13 bytecode policy, deadlock-free `gate->slot->host` flock + Docker isolation, Final-regime simulation, AHE 2-Bit `ChangeManifest` attribution, automatic `usage_events` ROI accounting, VoI stopping, 5 synthesis engines (multi-language Cranelift-style `aegraph` + `egglog 3.0.0` with empirical `verify_python`, `AutoFolio` pairwise regret LOOCV + single-file inliner, 13 built-in global KB cards), and atomic SQLite/JSONL persistence.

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
3. **Precheck at zero budget (tiered bytecode policy)**: run `brachis_precheck` before `brachis_evaluate` to catch syntax errors, compliance issues, `LOAD_FAST_CHECK`, `raw.split()`, literal-only diffs, and parent-relative hot-loop local pressure (`<= 16` optimal; `17..=24` soft warning; `25..=32` warning + `require_measured_gain=true` requiring measured speedup over parent to admit/promote; `> 32` hard reject when `enforce_hard=true`; nested loops inspect inner-loop locals only) with `budget_burned=false` (0 iterations consumed; `PreGate` also allows up to 5 free retries on the active ticket and emits structured `gate_diagnostics`).
4. **Always close the loop with `change_manifest` & watch `gate_diagnostics`**: pass `ticket_id` and a falsifiable `change_manifest` into `brachis_evaluate`; `AccidentalNoiseWin` (`score_up=true, prediction_hit=false`) blocks silent promotion. Inspect `gate_diagnostics` across all gate layers and `proxy_mirage_detected` (when proxy/fast wins repeatedly regress on confirm/full ABBA).
5. **Respect `source_root` & `<400`-token discipline**: when `branch_index` is bound, edit inside `worktree_path`, slice large artifacts lazily via `?lines=start-end` on any of the 7 run-scoped `brachis://` resources, and never pass secrets/API keys.

## Quick Decision Matrix

| Goal / Signal | Exact Tool Call | Key Parameters |
|---|---|---|
| Initialize run (auto-loads `brachis.toml`) | `brachis_run_init` | `workspace_dir`, `preset` (`adaptive`/`breakthrough`/`micro_kernel`/`portfolio`), `if_exists`, `guard_metrics`, `compliance_mode`, `enforce_change_manifest` (supports flat `[metrology]` keys & top-level `guard_metrics` in `brachis.toml`) |
| Profile invariants, `eta`, bytecode & Final cliff | `brachis_profile_task` | `run_id`, `problem_keywords`, `candidate_paths`, `incumbent_steady_ms`, `target_steady_ms`, `compile_load_ms_per_proc`, `solve_ms_per_instance` |
| Zero-budget dry-run (0 iterations burned) | `brachis_precheck` | `run_id`, `candidate_paths`, `branch_index`, `semantic_delta`, `change_manifest` |
| Unlock `ConceptDiscovery` tickets | `brachis_submit_observations` | `run_id`, `observations` (`>= 3` objects `{"statement": "...", "id"?: "...", "algebraic_basis"?: "..."}`), `max_sketches` |
| Open isolated physical branch worktree | `brachis_checkout_branch` | `branch_index`, `island_id`, `origin`, `direction_id`, `baseline_mode`, `reset_to_base` |
| Get next ticket + `phase` + `bound_sketch` | `brachis_next_task` | `run_id`, `island_id`, `include_tpe`, `detail` (`compact` default vs `full` for `top_cegis_counterexample`, `proxy_mirage_detected`, `proxy_mirage_events`) |
| Evaluate with paired ABBA + 2-Bit attribution | `brachis_evaluate` | `run_id`, `candidate_paths`, `ticket_id`, `branch_index`, `hypothesis`, `change_manifest`, `semantic_delta`, `is_artifact_retest` (auto-exempts `Fast/Smoke -> Full` tier escalations from exact-SHA novelty reject; emits `gate_diagnostics`, `racing_deadline`, `proxy_mirage_detected`) |
| 4-phase decompose or paired A/B probe | `brachis_probe` | `mode` (`decompose`/`ab_bench`/`record_only`), `docker_image`, `io_protocol`, `repeats` |
| Synthesize compile-tax-aware specialist router | `brachis_portfolio_dispatch` | `run_id`, `include_archive_members`, `max_depth`, `emit_to_branch` (small-n `min_leaf_support=2` for `4<=n<=9`; emits `inlined_single_file_source`) |
| Differential oracle + PEP 669 complexity fuzz | `brachis_adversarial_cegis` | `run_id`, `target_path` (alias: `source_path`)/`branch_index`, `seed_path`, `generator_path`, `complexity_fuzz` |
| Extract MDL primitives + global zero-frame cards | `brachis_extract_primitives` | `run_id`, `problem_keywords`, `max_primitives`, `max_blueprints`, `max_body_size` |
| Unified True Supernet control plane | `brachis_supernet` | `action` (`inspect`/`gepa_merge`/`mcts_thought_align`/`evolve_strategy`/`reset_window_monitor`/`commit_paradigm`/`release_ticket`/`vary_candidate`), `run_id`, `slot`, `payload` (`vary_candidate`: `mode`=`gepa_merge`/`perturb_params`/`aegraph_simplify`, optional `write_to_branch`) |
| Optimize bitwise/RVSDG kernel (`aegraph` + `egglog 3.0.0`) | `brachis_eqsat_optimize` | `expr` (S-expr OR infix; CPython 3.13 treats `a & ~b` as faster than `(a | b) ^ b`) or `source_path` + `function_name`, `language` (`python`/`rust`/`c`/`cpp`/`cuda`/`go`), `target` (`cpython_bigint`/`native_word64`), `verify_python` (`verified_equiv`, `measured_speedup_pct`, `empirical_verdict`: `verified_faster`/`equivalent_not_faster`/`empirical_slowdown` at `< -2.0%`/`semantic_mismatch`/`skipped`) |
| Tune `EVOLVE-PARAM(name, low=..., high=..., type=int, step=...)` | `brachis_tpe_suggest` | `run_id`, `branch_index` or `candidate_id`, `algorithm` (`tpe`/`gp_ego`), `return_patched_source`, `apply_to_branch` (use `low=`/`high=`, NOT `min=`/`max=`) |
| Offline 5-point β policy replay & hot-swap | `brachis_dream_replay` → `brachis_promote_policy` | `policy`, `archive_current_trace` |
| Export verified files or zero-leak `cleanroom_spec` | `brachis_export_champion` | `run_id`, `target_dir`, `export_mode` (`verified_files`/`cleanroom_spec`/`both`) |
| Run observability, attribution & handoff | `brachis_status` / `brachis_handoff_brief` / `brachis_list_runs` | `speedup_vs_seed`, `gate_attribution_summary`, `operator_bandit_weights`, `pending_confirm_count`/`pending_confirm_ids`, `proxy_mirage_events`, `latched_cegis_count` |

## All 31 Pure Workspace-First MCP Tools, 8 Resources & 3 Prompts

- **Core Loop (8)**: `brachis_run_init`, `brachis_next_task`, `brachis_evaluate`, `brachis_eval_poll`, `brachis_tpe_suggest`, `brachis_status`, `brachis_search_archive`, `brachis_handoff_brief`.
- **Supernet & Zero-Budget Control Plane (5)**: `brachis_list_runs`, `brachis_profile_task`, `brachis_precheck`, `brachis_submit_observations`, `brachis_supernet` (8 actions: `inspect`, `gepa_merge`, `mcts_thought_align`, `evolve_strategy`, `reset_window_monitor`, `commit_paradigm`, `release_ticket`, `vary_candidate`; defaults to `lightweight_bandit` mode).
- **Diagnostics, Branching & Policy Replay (5)**: `brachis_probe`, `brachis_record_insight`, `brachis_checkout_branch`, `brachis_dream_replay`, `brachis_promote_policy`.
- **Breakthrough Synthesis & Export (5)**: `brachis_portfolio_dispatch` (`AutoFolio` pairwise regret LOOCV `n >= 4` + single-file Python/Rust inliner), `brachis_adversarial_cegis` (`target_path`/`source_path` alias + latched smoke cases), `brachis_extract_primitives` (13 built-in global KB micro-kernel cards), `brachis_eqsat_optimize` (multi-language `aegraph` + `egglog 3.0.0`, `source_path` + `function_name`, empirical `verify_python`), `brachis_export_champion`.
- **External Evaluation, Provenance & Recovery (8)**: `brachis_capabilities`, `brachis_freeze_proposal`, `brachis_commit_external_result`, `brachis_get_receipt`, `brachis_events_since`, `brachis_recovery_state`, `brachis_review_measurement`, `brachis_record_usage`.
- **Resources (8)**: `brachis://runs/{run_id}/summary{?lines}`, `.../insights{?lines}`, `.../programs/{id}/source{?path,lines}` (alias: `.../candidates/{id}/source{?path,lines}`), `.../diff{?lines}`, `.../profile{?lines}`, `.../log{?lines}`, `.../artifacts{?lines}`, `brachis://docs/evaluator-contract`.
- **Prompts (3)**: `brachis_loop`, `brachis_postmortem`, `brachis_flush_restart`.
- **Headless Zero-API-Key CLI Parity**: `brachis tools`, `brachis call` (`--args` / alias `--json`; forces `async_mode=false` on `brachis_evaluate` so background jobs are not orphaned on exit), `brachis resource`, `brachis step` (issues or replays the next supernet task ticket without running evaluation).

## Key Operational Notes

- **4 Orthogonal Modes & Flat `brachis.toml` Aliases**: `adaptive`, `breakthrough`, `micro_kernel`, `portfolio` (all 12 legacy preset names deserialize cleanly via aliases). Top-level `brachis.toml` keys for `[metrology]` (`rival_steady_ms`, `aspiration_target_ms`, `max_abba_pairs`, `enforce_bytecode_quotas`, `bytecode_warn_hot_locals`, `bytecode_require_bench_hot_locals`, `bytecode_hard_max_hot_locals`, `futility_alpha`, `futility_se_z`, `enable_online_fdr`, `enforce_change_manifest`, `max_compile_tax_bytes`) and `guard_metrics` normalize cleanly into `[metrology]` / `[evaluator]`.
- **Tier-Escalation Novelty Exemption & `is_artifact_retest`**: escalating an archived `Fast`/`Smoke` candidate (or one in `pending_confirm_ids`) to `Full` is automatically exempted from exact-SHA novelty rejection (emitting a soft `confirm_tier_escalation` warning without setting `is_artifact_retest`). Pass `is_artifact_retest=true` on `brachis_evaluate` to explicitly mark deliberate retests.
- **Exact `EVOLVE-PARAM` Syntax**: annotate tunable literals with `# EVOLVE-PARAM(name, low=..., high=..., type=int|float|cat, step=...)` (always `low=`/`high=`, NEVER `min=`/`max=`).
- **Change Manifest Gate (`enforce_change_manifest`)**: defaults to `false` in `MetrologyConfig`; pass `enforce_change_manifest=true` in `brachis_run_init` (or `--enforce-change-manifest` in `brachis run`) to require a falsifiable `change_manifest` before evaluation and block `AccidentalNoiseWin` promotion.
- **Single Primary Promotion Gate & Anytime-Valid Statistics**: sequential ABBA optional stopping promotes via anytime-valid `E-valuator` / predictable `aKelly` betting (default `max_abba_pairs = 12` = 6 blocks) with `ShiryaevRobertsDetector` / `CusumEDetector` anchor drift recalibration (`e_detector_state`) and `e-LOND` online FDR (`online_fdr_state`); fixed-sample explicit pairs use paired Yuen trimmed *t*-test (`n >= 6`) or paired *t*-test (`n < 6`) with Hodges-Lehmann shift > 0 (Wilcoxon & Criterion-style Tukey `1.5x`/`3x` IQR outlier counts reported diagnostically). Every gate layer emits structured `gate_diagnostics`, and the Proxy Mirage Guard tracks proxy-vs-confirm reversals (`proxy_mirage_detected`).
- **Cross-Process Isolation**: deadlock-free `gate -> slot -> host` flock hierarchy (`BRACHIS_BENCH_LOCK_PATH`) prevents writer starvation while fast workers saturate slots, paired with `getloadavg` backoff and Docker `--cpus`, `--memory`, `--pids-limit`, and optional `--cpuset-cpus`.
- **Auto Usage & VoI Stop**: every evaluation and probe auto-records an idempotent `usage_events` row (`CostBasis::Unknown` when unpriced), reports `roi_ms_per_usd`, and drives VoI-aware `saturation_status.advice`.
- **Cleanroom Export**: `export_mode="cleanroom_spec"` writes `CLEANROOM_SPEC.md` (Black/State/Clear-Box quotas + zero source literals) without copying raw `.py`/`.rs` champion text.
- **Zero Versioned Identifiers**: never introduce `_v1`, `_v2`, `-v2`, `V16` in candidate symbols or direction IDs — `PreGate` rejects them.
