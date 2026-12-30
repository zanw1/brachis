---
name: evolve-mcp
description: >-
  Drive the 37-tool evolve-mcp evolutionary optimization server (7 evolve:// resources, 3 prompts)
  with Adaptive Problem-Regime Routing, PES Cognitive Loop + Adaptive Boltzmann selection, role-differentiated
  multi-island migration, W×R physical branch worktrees, engine-managed ABBA paired interleaving,
  Hydra portfolio/dispatcher synthesis, adversarial CEGIS, verified MDL primitives, Python-infix EqSat,
  verified champion export, and <400-token context discipline.
---

# evolve-mcp — Unified Adaptive Evolution Backend

Workspace-First optimization engine: edit candidate files natively inside workspace or isolated per-branch Git worktrees (`.evolve/runs/<run_id>/branches/b<idx>/`), while the Rust kernel manages adaptive regime switching, the PES cognitive loop (`Plan → Execute → Evaluate → Summarize`), Adaptive Boltzmann lineage selection, role-differentiated multi-island migration, 3-layer orthogonal acceptance gates, paired ABBA statistical testing, compliance/bloat guards, breakthrough synthesis, and atomic SQLite/JSONL persistence.

```bash
evolve init-skills --target all --scope global
evolve mcp --transport stdio --state-dir .evolve            # stdout = JSON-RPC only
evolve mcp --transport http --bind 127.0.0.1:8787 --with-ui # /mcp + EN/中文 UI
```

## Iron Laws

1. **Always close the loop**: call `evolve_next_task` first and pass its `ticket_id` into `evolve_evaluate` so `island_id`, `variation_op`, `branch_index`, virtual loss, and bandit accounting stay synchronized.
2. **Respect `source_root`**: when `branch_index` is bound, edit files inside `worktree_path` returned by `evolve_checkout_branch` — NOT the main workspace root! Verify `source_root` returned by `evolve_evaluate`.
3. **Obey saturation & pre-gate signals**: inspect `saturation_status.advice` (`continue` / `pivot_paradigm` / `switch_regime` / `stop_saturated`). Stop or pivot when `stop_saturated` fires instead of burning budget to `max_iterations`.
4. **Never submit proxy illusions**: enforce `guard_metrics`, inspect `compliance_warnings` & `bloat_warning`, and validate final candidates with paired interleaved A/B (`evolve_probe(mode="ab_bench")`) on target architecture/container before external submission.
5. **Stay `<400` tokens per tool turn**: slice large code/diffs/logs lazily via `evolve://` `resource_link` URIs (`?lines=start-end`); never pass secrets or API keys in tool arguments.

## Quick Decision Matrix

| Goal / Signal | Exact Tool Call | Key Parameters |
|---|---|---|
| Initialize run (auto-loads `evolve.toml`) | `evolve_run_init` | `workspace_dir`, `config_path`, `if_exists` (`fresh_slug`/`resume`/`reset`/`error`), `guard_metrics`, `compliance_mode` |
| Profile 4-phase compile/parse/solve breakdown | `evolve_probe(mode="decompose")` | `target_path` or `target_branch_index`, `docker_image`, `io_protocol` (`stdin`/`makefun_dir`) |
| Paired A/B timing with `RUSAGE_CHILDREN` + `minflt` | `evolve_probe(mode="ab_bench")` | `target_branch_index`, `compare_candidate_id`, `docker_image`, `platforms`, `repeats` |
| Open isolated physical branch worktree | `evolve_checkout_branch` | `branch_index`, `island_id`, `origin`, `direction_id`, `baseline_mode`, `reset_to_base` |
| Get next task ticket + regime/PES guidance | `evolve_next_task` | `run_id`, `island_id`, `include_tpe` (Phase 3 only) |
| Evaluate candidate (engine-managed ABBA paired) | `evolve_evaluate` | `run_id`, `candidate_paths`, `ticket_id`, `branch_index`, `hypothesis`, `paradigm` |
| Synthesize multi-specialist router (VBS + CART) | `evolve_portfolio_dispatch` | `run_id`, `include_archive_members` (`false` isolates custom members), `max_depth`, `emit_to_branch` |
| Differential oracle + `ddmin` counterexample shrinker | `evolve_adversarial_cegis` | `run_id`, `target_path`/`branch_index`, `seed_path`, `generator_path`, `io_protocol` |
| Extract AST-verified MDL primitives & morphisms | `evolve_extract_primitives` | `run_id`, `problem_keywords`, `max_primitives`, `max_blueprints`, `max_body_size` (default 240; returns `diagnostics`) |
| Optimize bitwise/integer inner kernel expression | `evolve_eqsat_optimize` | `expr` (S-expr OR Python/Rust infix!), `target` (`cpython_bigint`/`native_word64`); emits `python_cse_code` when CSE applies |
| Tune `EVOLVE-PARAM(...)` constants on a branch | `evolve_tpe_suggest` | `run_id`, `branch_index` or `candidate_id` or `source_path`, `algorithm` (`tpe`/`gp_ego`) |
| Offline 5-point β policy replay & hot-swap | `evolve_dream_replay` → `evolve_promote_policy` | `policy`, `archive_current_trace` |
| Export SHA-256 verified champion files cleanly | `evolve_export_champion` | `run_id`, `target_dir`, `clean_unlisted_modules` |
| Recover after restart or hand off to fresh agent | `evolve_list_sessions` / `evolve_handoff_brief` | Persisted runs auto-resume transparently on any tool call |

## Adaptive Problem-Regime Router & Role-Differentiated Islands

`AdaptiveArchController` continuously monitors `compile_tax_pct`, `per_instance_cost_ms` VBS gap / CV, bitwise operator density, and active TPE trials to auto-switch across **5 regimes**:

1. **`cold_start_micro_constant`** (`compile_tax_pct >= 18%`): favors `Diff` + `M3Simplify` + `SigmoidMadWeighted` + strict AST parsimony.
2. **`combinatorial_search`** (default): favors `AdaptiveBoltzmann` lineage-weighted selection + `E1Explore`/`Diff`/`Crossover`.
3. **`heterogeneous_portfolio`** (multi-instance VBS gap `>= 10%` or high cost CV): favors `ParetoFrequency` + 3-way structural module merge + `evolve_portfolio_dispatch`.
4. **`bitwise_numeric_kernel`** (high bitwise density): favors `AdaptiveBoltzmann` + `evolve_eqsat_optimize` + `M3Simplify`.
5. **`parametric_continuous`** (active late-stage TPE/GP-EGO sweeps): favors `M2Parameter` + `TpeSample`.

With `num_islands >= 3` and `role_specialized_islands = true`:
- **Island 0 (`champion_refinement`)**: surgical diffs, simplification, and constant tuning around the incumbent champion.
- **Islands `1..N-2` (`orthogonal_exploration`)**: protected valley-crossing (`CleanWithChampionHistory` Step-0 root down to `0.65 * floor`, monotonic climb on steps `1..R`) for genuinely new algorithmic families.
- **Island `N-1` (`synergistic_fusion`)**: receives migrated elites & disjoint specialists for 3-way structural module merge / `Crossover` / Hydra dispatcher synthesis.

## PES Cognitive Loop + Adaptive 4-Phase Workflow

1. **Phase 0 — Diagnose (`Plan`)**:
   - Call `evolve_run_init` (auto-reads `<workspace>/evolve.toml` unless overridden; verify `loaded_config_file`, `collision_action`, and `effective_config`).
   - Run `evolve_probe(mode="decompose")` (set `docker_image` when container parity matters) and `evolve_extract_primitives` to inspect `evaluator_contract_digest` and ranked reformulation blueprints.
2. **Phase 1 — Multi-Branch Exploration (`Execute → Evaluate → Summarize`)**:
   - Open `W` parallel branches via `evolve_checkout_branch` (`b0` on Island 0 for refinement; `b1..` on exploration/fusion islands for orthogonal families).
   - Loop: `evolve_next_task` → edit code in `worktree_path` → `evolve_evaluate(ticket_id=..., branch_index=...)`.
   - Read `pes_summary` (`outcome_nature`, `causal_factor`, `lineage_weight`, `recommended_next_action`), `stepping_stone_reason`, `promotion_reason`, `gate_reason`, and `saturation_status` every turn.
   - **3-Layer Orthogonal Gates**:
     1. `ValidMeasurement`: updates bandit reliability & parent-relative rewards.
     2. `SteppingStoneAdmit`: enforces `stepping_stone_min_score_ratio` (`0.85` default) + `max_ast_bloat_ratio` (`+25%` without `>= 0.5%` gain), with protected escapes only for genuine `pareto_instance_win` specialists and exploration-island valley-crossing drafts.
     3. `ChampionPromote`: strictly requires `EvalTier::Full` + statistical promotion (paired ABBA `paired_ttest`, plus `wilcoxon_signed_rank` at `n >= 6` via `paired_abba_repeats = 3`, + median check) + `guard_metrics` (relative regression tolerances vs champion, e.g. `{"max_case_ms": 0.25}` allows at most `+25%` regression on a lower-is-better latency metric).
3. **Phase 2 — Synthesis, Adversarial CEGIS & Policy Replay**:
   - **`evolve_portfolio_dispatch`**: uses archive `per_instance_cost_ms` + `instance_features` (`include_archive_members=true`) or isolated custom specialist matrices (`include_archive_members=false`) to synthesize CV-verified Python/Rust dispatchers.
   - **`evolve_adversarial_cegis`**: supports both workspace-relative and absolute `seed_path`/`input_files`/`generator_path`, multi-case generator output separated by `\n---CEGIS-CASE---\n` (or JSON array), and `io_protocol="makefun_dir"` (writes `case_0.in` and executes target in a child subprocess so `os._exit(0)` never kills the wrapper!).
   - **`evolve_eqsat_optimize`**: optimizes inner bitwise/integer kernels using `egg` + 4,096-valuation custom rule falsification.
   - **`evolve_dream_replay` → `evolve_promote_policy`**: offline 5-point β ∈ `{0.0, 0.25, 0.5, 0.75, 1.0}` replay (automatically deduplicates archived current trace) and live hot-swap (`exploration_coeff` applies even without Rhai scripts).
4. **Phase 3 — Local Tune & Verified Export**:
   - Run `evolve_tpe_suggest(branch_index=...)` (works directly on branch worktrees with `tpe` or default-enabled `gp_ego`) → update `EVOLVE-PARAM(...)` → `evolve_evaluate(tpe_trial_id=...)`.
   - Validate champion vs baseline with `evolve_probe(mode="ab_bench", docker_image=...)`, then export via `evolve_export_champion`.

## EqSat Supported Operators & Python/Rust Infix Reference

`evolve_eqsat_optimize` accepts **either** Lisp S-expressions OR Python/Rust infix expressions!

| Category | S-Expr Op | Accepted Aliases / Infix | Example Input |
|---|---|---|---|
| Arithmetic | `add`, `sub`, `mul`, `div`, `rem`, `neg` | `+`, `-`, `*`, `//`, `/`, `%`, unary `-x` | `(x + y) * 2 - x` |
| Bitwise | `and`, `or`, `xor`, `not`, `shl`, `shr` | `&`, `\|`, `^`, `~`, `<<`, `>>`, `bitand`, `bitor`, `bitxor`, `bitnot` | `(a & ~b) \| (a & b)` |
| Aggregates / Bits | `min`, `max`, `abs`, `popcount`, `bitlen`, `ctz` | `.bit_count()`, `.bit_length()`, `.count_ones()`, `.trailing_zeros()` | `(x & -x).bit_length()` |

## Python Evaluator Contract & Engine-Managed ABBA

Define `evaluate(program_path)` (or `evaluate_stage1..3(program_path)`).
- **Env vars**: `EVOLVE_CANDIDATE_DIR`, `EVOLVE_CANDIDATE_FILES`, `EVOLVE_WORKSPACE_DIR`, `EVOLVE_BASELINE_DIR` (also mounted read-only at `/baseline` in Docker).
- **Engine-managed ABBA**: when `paired_interleaved_eval=true` and `paired_abba_repeats >= 1` (default `2`, yielding `n = 4`; set `paired_abba_repeats = 3` for `n = 6` to enable dual `paired_ttest` + `wilcoxon_signed_rank` `p < 0.05` gating), the Python bridge automatically interleaves `[B, C, C, B] × repeats` when your evaluator does not emit its own `paired_baseline_samples`, populating `paired_baseline_samples` + `paired_candidate_samples` with zero boilerplate!
- **`guard_metrics` semantics**: keys name any reported metric/sub-metric and values specify the **maximum allowed relative regression vs champion** (e.g. `guard_metrics = { max_case_ms = 0.25 }` rejects candidates whose `max_case_ms` regresses by `> 25%` vs the incumbent champion; `0.0` forbids any regression).
- **`EVOLVE-PARAM` syntax**: annotate tunable constants with `# EVOLVE-PARAM(name, type=int, low=4, high=32)` (use `low=` / `high=`, NOT `min=` / `max=`).
- **Rich return keys**: `combined_score`, `per_instance_cost_ms` (`{inst: ms}`), `instance_features` (nested `{inst: {feat: val}}` OR `{inst: [v0, v1]}` + `instance_feature_names`), `per_task_scores`, `phase_breakdown_ms`, `compile_load_ms`, `hotspots`, `samples`, `paired_baseline_samples`, `paired_candidate_samples`, `authored_code_ratio`, `null_model_delta`, `error`, `artifacts`. Full spec: `evolve://docs/evaluator-contract`.

## All 37 MCP Tools, 7 Resources & 3 Prompts

- **Core Loop (8)**: `evolve_run_init`, `evolve_next_task`, `evolve_evaluate`, `evolve_eval_poll`, `evolve_tpe_suggest`, `evolve_status`, `evolve_search_archive`, `evolve_handoff_brief`.
- **Diagnostics, Branching & Replay (5)**: `evolve_probe`, `evolve_record_insight`, `evolve_checkout_branch`, `evolve_dream_replay`, `evolve_promote_policy`.
- **Breakthrough Synthesis & Export (5)**: `evolve_portfolio_dispatch`, `evolve_adversarial_cegis`, `evolve_extract_primitives`, `evolve_eqsat_optimize`, `evolve_export_champion`.
- **External Evaluation, Provenance & Transactional Recovery (8)**: `evolve_capabilities`, `evolve_freeze_proposal`, `evolve_commit_external_result`, `evolve_get_receipt`, `evolve_events_since`, `evolve_recovery_state`, `evolve_review_measurement`, `evolve_record_usage`.
- **Session & Compat Tools (11)**: `evolve_init`, `evolve_resume`, `evolve_propose`, `evolve_commit`, `evolve_apply_diff`, `evolve_migrate`, `evolve_checkpoint`, `evolve_best`, `evolve_inspect_program`, `evolve_list_sessions`, `evolve_close`.
- **Resources (7)**: `evolve://runs/{run_id}/summary`, `.../programs/{id}/source{?lines}`, `.../diff`, `.../profile`, `.../log`, `.../artifacts`, `evolve://docs/evaluator-contract`.
- **Prompts (3)**: `evolve_loop`, `evolve_postmortem`, `evolve_flush_restart`.

## Sessions, Cross-Process Recovery & Subagent Handoff

- **Transparent Auto-Resume**: if the MCP server restarts, any tool call referencing a persisted `run_id` automatically reopens the run from SQLite (including persisted `active_tickets`, `adaptive_arch`, islands, and synthesis tables). `evolve_list_sessions` merges both live and persisted runs.
- **Fork-and-Flush**: before spawning a fresh subagent or compacting context, call `evolve_handoff_brief(run_id=...)` and pass the compact brief + `run_id` + `state_dir`.

## 10 Sharp Gotchas

1. **Worktree vs Workspace Confusion**: when `branch_index` is set, `evolve_evaluate` reads from the branch worktree if the file exists there; always edit inside `worktree_path` and verify `EvaluateOutput.source_root`.
2. **`run_name` Collisions**: default `if_exists="fresh_slug"` mints `<slug>-run2` instead of silently mixing old SQLite rows; pass `if_exists="resume"` to continue or `if_exists="reset"` to purge cleanly.
3. **`evolve_migrate` Key**: legacy compat tools (`evolve_migrate`, `evolve_close`, etc.) take `session_id` (while core tools accept `run_id` or alias `session_id`).
4. **Surgical Edits & Novelty Gate**: distinct changed hunks pass even at high similarity (`> 0.985`), while exact SHA-256 duplicates and identical repeated hunks are still blocked. Set `disable_novelty_gate=true` only for pure parameter sweeps.
5. **Make.fun Authorship & Packed Blobs**: `compliance_mode="auto"` / `"makefun_strict"` flags or rejects `marshal`/`zlib`/`base64` payloads with low authored-code ratio before burning benchmark budget.
6. **AST Bloat Guard**: candidates growing `ast_tokens` beyond `max_ast_bloat_ratio` (`+25%`) without `>= 0.5%` gain or per-instance Pareto wins are blocked from polluting the archive.
7. **Concurrent Cross-Run Noise**: running 6 heavy benchmark runs simultaneously drives host load up and invalidates timing (`exclusive_benchmark` only serializes within one run); run CPU benchmarks serially or pin isolated CPUs.
8. **Never Fit Proxy Weights From 2 Points**: fabricating huge `minflt` weights causes the optimizer to split files and regress real runtime; measure real container CPU/wall time directly via `evolve_probe(mode="ab_bench", docker_image=...)`.
9. **Check `binary_stale_warning`**: if `evolve` was rebuilt on disk while an MCP server process stayed alive, restart the server so new fixes take effect.
10. **Zero Versioned Identifiers**: never introduce `_v1`, `_v2`, `-v2`, `V16` in candidate symbols or direction IDs — `PreGate` rejects versioned identifiers.
