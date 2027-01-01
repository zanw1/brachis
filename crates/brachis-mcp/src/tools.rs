//! Tool registry (31 pure Workspace-First/external-evidence tools),
//! JSON Schema 2020-12 definitions, annotations, S14 zero-secret guard, and dispatch.

use std::sync::Arc;

use rmcp::ErrorData as McpError;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Tool, ToolAnnotations,
};
use serde::Serialize;

use crate::backend::{BackendError, McpBackend};
use crate::tasks::EvalTaskCoordinator;
use crate::types::*;

fn build_tool<In: schemars::JsonSchema, Out: schemars::JsonSchema>(
    name: &'static str,
    desc: &'static str,
    title: &str,
    ro: bool,
    destr: bool,
    idem: bool,
) -> Tool {
    Tool::new(name, desc, schema_for_object::<In>())
        .with_raw_output_schema(schema_for_object::<Out>())
        .with_annotations(
            ToolAnnotations::with_title(title)
                .read_only(ro)
                .destructive(destr)
                .idempotent(idem)
                .open_world(false),
        )
}

fn build_evaluate_tool() -> Tool {
    let sync_schema = schema_for_object::<EvaluateOutput>();
    let queued_schema = schema_for_object::<EvaluateQueuedOutput>();
    let mut merged = serde_json::Map::new();
    merged.insert(
        "$schema".to_owned(),
        sync_schema
            .get("$schema")
            .cloned()
            .unwrap_or_else(|| serde_json::json!("https://json-schema.org/draft/2020-12/schema")),
    );
    merged.insert(
        "title".to_owned(),
        serde_json::json!("EvaluateOrQueuedOutput"),
    );
    merged.insert("type".to_owned(), serde_json::json!("object"));

    let mut properties = serde_json::Map::new();
    if let Some(serde_json::Value::Object(p)) = queued_schema.get("properties") {
        properties.extend(p.clone());
    }
    if let Some(serde_json::Value::Object(p)) = sync_schema.get("properties") {
        properties.extend(p.clone());
    }
    merged.insert(
        "properties".to_owned(),
        serde_json::Value::Object(properties),
    );

    let mut defs = serde_json::Map::new();
    if let Some(serde_json::Value::Object(d)) = queued_schema.get("$defs") {
        defs.extend(d.clone());
    }
    if let Some(serde_json::Value::Object(d)) = sync_schema.get("$defs") {
        defs.extend(d.clone());
    }
    if !defs.is_empty() {
        merged.insert("$defs".to_owned(), serde_json::Value::Object(defs));
    }

    let sync_req = sync_schema
        .get("required")
        .cloned()
        .unwrap_or_else(|| serde_json::json!([]));
    let queued_req = serde_json::json!(["run_id", "job_id", "status", "poll_tool"]);
    merged.insert(
        "anyOf".to_owned(),
        serde_json::json!([
            { "required": sync_req },
            { "required": queued_req }
        ]),
    );

    Tool::new(
        "brachis_evaluate",
        "Read workspace-relative candidate_paths edited natively by the client (or checked-out branch worktree), SHA-256 hash, diff per file, run evaluator+profiler, apply 3-layer orthogonal acceptance gates (ValidMeasurement / SteppingStoneAdmit / ChampionPromote) with end-to-end structured gate_diagnostics across all layers (PreGate, tiered bytecode require_measured_gain, Layer 1/2/3, racing_deadline on abba_administrative_stop, stale-lease) and Proxy Mirage Guard (proxy_mirage_detected / proxy_mirage_events), and return compact deltas, bottlenecks, and resource_links. Fast/Smoke -> Full tier escalations are automatically exempted from exact-SHA novelty rejection (emitting a soft confirm_tier_escalation warning without marking is_artifact_retest); pass explicit is_artifact_retest=true to mark deliberate retests. Supports ticket_id, branch_index, secondary_parent_ids, paradigm/search_mode/MCTS/TPE closed loops and async_mode with cooperative cancellation.",
        schema_for_object::<EvaluateParams>(),
    )
    .with_raw_output_schema(Arc::new(merged))
    .with_annotations(
        ToolAnnotations::with_title("Evaluate Workspace Candidate")
            .read_only(false)
            .destructive(false)
            .idempotent(false)
            .open_world(false),
    )
}

/// Returns all 31 registered pure Workspace-First MCP tools.
#[must_use]
pub fn list_tools() -> Vec<Tool> {
    vec![
        build_tool::<CapabilitiesParams, CapabilitiesOutput>(
            "brachis_capabilities",
            "Return authoritative runtime build/process provenance (`engine_build_id`, `git_head`, `git_dirty`, `source_tree_sha256`, `compiled_features`, `executable_sha256`, `process_pid`, `process_instance_id`, `tool_count`, `tools_schema_sha256`, `binary_stale_warning`) and negotiate required capabilities/optimizers (`external_evidence_v1`, `gp_ego`, etc.).",
            "Engine Capabilities & Build Handshake",
            true,
            false,
            true,
        ),
        build_tool::<FreezeProposalParams, FreezeProposalOutput>(
            "brachis_freeze_proposal",
            "Validate and freeze an immutable candidate proposal (ticket/branch/parent lineage, clean-room source + generated runtime manifests, and TPE trial parameter consistency) without executing any internal evaluator. Required prior to `prepare_attempt` and external KVM evaluation.",
            "Freeze External Candidate Proposal",
            false,
            false,
            true,
        ),
        build_tool::<CommitExternalResultParams, CommitExternalResultOutput>(
            "brachis_commit_external_result",
            "Verify and settle external executor evidence in a single atomic SQLite transaction through the 3-layer acceptance core (runtime manifest check, single primary promotion gate — anytime-valid sequential e-process under ABBA optional stopping or paired Yuen trimmed t-test at n>=6 / paired t-test at n<6 with Hodges-Lehmann shift > 0 and Tukey IQR outlier tagging — guard_metrics specialist archiving, effective_tier promotion gate, structured gate_diagnostics, TPE feedback, and persisted receipt).",
            "Commit Verified External Evaluation Result",
            false,
            false,
            true,
        ),
        build_tool::<GetReceiptParams, GetReceiptOutput>(
            "brachis_get_receipt",
            "Read-only lookup of a committed write/settlement receipt by `request_id`, `attempt_id`, or `evaluation_id` without mutating run state or triggering duplicate settlement.",
            "Read Committed Request Receipt",
            true,
            false,
            true,
        ),
        build_tool::<EventsSinceParams, EventsSinceOutput>(
            "brachis_events_since",
            "Read-only paginated stream of append-only `run_events` strictly after `after_event_seq` for cross-process reconciliation and forensic audit.",
            "Read Ordered Run Events",
            true,
            false,
            true,
        ),
        build_tool::<RunInitParams, RunInitOutput>(
            "brachis_run_init",
            "Initialize a Workspace-First evolution run without modifying workspace files. Automatically loads `<workspace_dir>/brachis.toml` (or explicit `config_path`, supporting flat top-level aliases for `[metrology]` keys such as `rival_steady_ms`, `aspiration_target_ms`, `max_abba_pairs`, `enforce_bytecode_quotas`, `enable_online_fdr`, `enforce_change_manifest`, plus top-level `guard_metrics`), overlays MCP parameters (`paired_interleaved_eval`, `paired_abba_repeats` — single primary promotion gate: anytime-valid sequential e-process/aKelly betting under ABBA optional stopping with default `max_abba_pairs=12`, or fixed-sample paired Yuen trimmed t-test at `n>=6` via `paired_abba_repeats=3` / paired t-test at `n<6` with Hodges-Lehmann shift > 0, `guard_metrics` — map of metric name to max allowed relative regression ratio vs champion e.g. `0.25` = max +25% latency regression, `migration_interval`, `cascade_*`, `novelty_threshold`, `disable_novelty_gate`, `compliance_mode`, `adaptive_arch_enabled`, etc.), handles existing run_id collisions via `if_exists` (`fresh_slug`|`resume`|`reset`|`error`), and echoes `effective_config`.",
            "Initialize Evolution Run",
            false,
            false,
            false,
        ),
        build_tool::<NextTaskParams, NextTaskOutput>(
            "brachis_next_task",
            "Return tracked ticket_id, metadata-only parent, <=2 inspirations, search_mode directive, Amdahl bottlenecks, dead-ends, specialist pairs, ReEvo contrast pair, MCTS node id, EvoX/AdaEvolve signals, Top-3 hotspots, and <=5 recent failures (incl. rejected regressions). Supports `detail` (`\"compact\"` default <=400 tokens vs `\"full\"` surfacing full telemetry, `top_cegis_counterexample`, `proxy_mirage_detected`, and `proxy_mirage_events`). Never dumps full source or modifies workspace files.",
            "Next Evolution Task",
            false,
            false,
            false,
        ),
        build_evaluate_tool(),
        build_tool::<EvalPollParams, EvalPollOutput>(
            "brachis_eval_poll",
            "Poll status/result or cooperatively cancel an async evaluation job_id or SEP-2663 task_id (waiting boundedly for child/container reap).",
            "Poll Async Evaluation",
            false,
            false,
            true,
        ),
        build_tool::<RecordInsightParams, RecordInsightOutput>(
            "brachis_record_insight",
            "Persist meta-scratchpad insights (summary, avoid/promising patterns, short/long-term notes) and/or a ParadigmAttempt into the Dead-End Ledger.",
            "Record Insight / Paradigm",
            false,
            false,
            false,
        ),
        build_tool::<ProbeParams, ProbeOutput>(
            "brachis_probe",
            "Lightweight non-polluting diagnostic/ablation tool: decompose (4-phase wait4 compile/load tax with mutually exclusive phase deltas), ab_bench (interleaved A/B Welch + Mann-Whitney timing), or record_only (persist micro-benchmark into paradigm_ledger). Never modifies the main archive.",
            "Diagnostic Probe & A/B Bench",
            false,
            false,
            false,
        ),
        build_tool::<TpeSuggestParams, TpeSuggestOutput>(
            "brachis_tpe_suggest",
            "Suggest next hyperparameter trial via TPE/Sobol/CMA-ES/NSGA-II/GP-EGO. Reads `EVOLVE-PARAM(name, low=..., high=..., type=int|float|cat, step=...)` markers (use `low=`/`high=`, NOT `min=`/`max=`) from `source_path` (workspace or branch worktree via `branch_index`), `candidate_id`, or explicit `params`. Supports `return_patched_source` (default `true` for single-file, returning per-file `patched_files` and `patched_source`) and `apply_to_branch` (default `false`; when `true` with `branch_index`, writes patched files into that branch worktree and returns `applied_branch_paths` without mutating the main workspace). Pass returned `trial_id` as `tpe_trial_id` in `brachis_evaluate`.",
            "Suggest TPE Parameters",
            false,
            false,
            false,
        ),
        build_tool::<CheckoutBranchParams, CheckoutBranchOutput>(
            "brachis_checkout_branch",
            "Materialize or switch a physical per-branch worktree (.brachis/runs/<run_id>/branches/b<idx>/) with baseline_mode (clean_with_champion_history or ratchet_champion) and R-step incubation protection.",
            "Checkout Exploration Branch",
            false,
            false,
            false,
        ),
        build_tool::<DreamReplayParams, DreamReplayOutput>(
            "brachis_dream_replay",
            "Evaluate a candidate Rhai/controller StrategyPolicy against the incumbent over historical TraceWorld pools using a deterministic 5-point beta sweep (normalized budget-attainment AUC minus parallelism penalty). Zero LLM calls.",
            "Offline Policy Replay",
            false,
            false,
            false,
        ),
        build_tool::<PromotePolicyParams, PromotePolicyOutput>(
            "brachis_promote_policy",
            "Run 5-point beta offline replay comparison and promote the candidate StrategyPolicy ONLY when its replay reward strictly exceeds the incumbent (or force=true).",
            "Promote Strategy Policy",
            false,
            false,
            false,
        ),
        build_tool::<PortfolioDispatchParams, PortfolioDispatchOutput>(
            "brachis_portfolio_dispatch",
            "Run Hydra submodular specialist portfolio evaluation, AutoFolio pairwise regret LOOCV (`n>=4`), residual CART bottleneck clustering, and exact depth<=3 cost-sensitive decision-tree dispatcher synthesis (with `min_leaf_support=2` for `4<=n<=9`) with stratified CV and zero-dependency single-file inlined Python/Rust code emission (`inlined_single_file_source`). Optionally writes dispatcher code to a branch worktree (`emit_to_branch`) and persists portfolio state atomically.",
            "Hydra Portfolio & Dispatcher Synthesis",
            false,
            false,
            false,
        ),
        build_tool::<AdversarialCegisParams, AdversarialCegisOutput>(
            "brachis_adversarial_cegis",
            "Run dual-oracle differential verification, PEP 669 complexity fuzzing, and anytime timeout enforcement against a candidate/branch (`target_path`, alias `source_path`, or `branch_index`) using caller inputs, files, or a generator script. Shrinks failing/crashing/timeout counterexamples via ddmin + numeric bisection, latches them into `cegis_smoke_cases.jsonl`, and persists deduplicated entries into counterexample_archive.",
            "Adversarial CEGIS Verification",
            false,
            false,
            false,
        ),
        build_tool::<ExtractPrimitivesParams, ExtractPrimitivesOutput>(
            "brachis_extract_primitives",
            "Run top-down MDL anti-unification primitive extraction across archive elites (including multi-line procedural Python helpers up to `max_body_size`, default 240) and return the static evaluator contract digest, extraction `diagnostics`, and ranked untried reformulation blueprints avoiding dead ends and sibling tabu. Persists verified primitives atomically.",
            "Extract Primitives & Morphisms",
            false,
            false,
            false,
        ),
        build_tool::<EqSatOptimizeParams, EqSatOptimizeOutput>(
            "brachis_eqsat_optimize",
            "Run bounded pure-Rust equality saturation (`native_word64` or `cpython_bigint` cost model; on CPython 3.13 `a & ~b` is faster than `(a | b) ^ b`, so `(a | b) ^ b` simplifies to `a & ~b`) with shared-subterm DAG cost extraction and 4,096-valuation custom rule falsification, emitting `python_code`, optional walrus-CSE `python_cse_code` when compound subexpressions repeat, and `rust_code`. Accepts either canonical S-expressions (`and`, `or`, `xor`, `not`, `neg`, `shl`, `shr`, `popcnt`, `word_popcnt`, `tzcnt`, `bit_len`, `clear_lsb`, `isolate_lsb`, `lsb_index_plus1`, `add`, `sub`, `mul`, `div`, `rem`, `floor_div`, `floor_mod`, `min`, `max`, `abs_diff`, `select`, plus aliases `+ - * // % & | ^ ~ << >> bitand bitor bitxor bitnot bit_length bit_count`) OR Python/Rust infix expressions such as `(a & ~b)` or `(x & -x).bit_length()`. `(word_popcnt x)` models 64-bit two's-complement popcount whereas `(popcnt x)` models Python `abs(x).bit_count()`. `FloorDiv`/`FloorMod` model Python floored division/modulo (`//`, `%`), distinct from truncating `Div`/`Rem`. Custom rules with `require_positive: true` restrict falsification to strictly positive assignments for variables listed in `positive_vars` (or all free variables when omitted). Also accepts optional `source_path` + `function_name` (`run_id` is required when `source_path` + `function_name` is passed; optional `language`: `python`|`rust`|`c`|`cpp`|`cuda`|`go`) to run multi-language Cranelift-style `aegraph` elaboration (counted loops are handled when `cond` omits `_acc`) and extract pure expressions. Supports empirical Python 3.13 verification (`verify_python`, default `true` for `cpython_bigint` when Python is available), returning `verified_equiv`, `measured_speedup_pct`, `empirical_verdict` (`verified_faster`|`equivalent_not_faster`|`empirical_slowdown` when measured speedup `< -2.0%`|`semantic_mismatch`|`skipped`), and `verification_warnings`.",
            "EqSat Kernel Optimizer",
            true,
            false,
            true,
        ),
        build_tool::<ExportChampionParams, ExportChampionOutput>(
            "brachis_export_champion",
            "Verify the global promoted Champion (EvalTier::Full, Passed, guard_metrics), atomically write all champion files to target_dir (defaulting to workspace_dir), optionally delete stale unlisted module files, and verify SHA-256 checksums for every exported file plus a manifest digest.",
            "Export Verified Champion",
            false,
            true,
            true,
        ),
        build_tool::<StatusParams, StatusOutput>(
            "brachis_status",
            "Return compact snapshot of an evolution run/session: total programs, per-island stats, best metadata, `speedup_vs_seed`, `gate_attribution_summary` (per-gate `hard_rejects`/`defers`/`warnings`), `operator_bandit_weights`, `pending_confirm_count`/`pending_confirm_ids`, `proxy_mirage_detected`/`proxy_mirage_events`, `latched_cegis_count`, and summary resource_link. Accepts run_id or session_id.",
            "Run Status",
            true,
            false,
            true,
        ),
        build_tool::<SearchArchiveParams, SearchArchiveOutput>(
            "brachis_search_archive",
            "Paginated metadata search over archived candidates (default limit=5, max 20) with source resource_links.",
            "Search Archive",
            true,
            false,
            true,
        ),
        build_tool::<HandoffBriefParams, HandoffBriefOutput>(
            "brachis_handoff_brief",
            "Generate a stateless <=2.5 KB Fork-and-Flush Markdown brief (incl. Next SearchMode, `speedup_vs_seed`, `gate_attribution_summary`, `operator_bandit_weights`, `pending_confirm_ids`, `proxy_mirage_events`, `latched_cegis_count`, Amdahl bottlenecks, dead-ends, and specialist pair) for continuing in a fresh agent context.",
            "Fork-and-Flush Handoff Brief",
            true,
            false,
            true,
        ),
        build_tool::<RecoveryStateParams, RecoveryStateOutput>(
            "brachis_recovery_state",
            "Return a strictly read-only, paginated machine-readable recovery snapshot (identity, in_flight, unprocessed, judgment incl. mechanism-matched failures, resources, next_step prescription, and cursors) across context compactions, MCP restarts, and model switches.",
            "Read-Only Recovery State Snapshot",
            true,
            false,
            true,
        ),
        build_tool::<ReviewMeasurementParams, ReviewMeasurementOutput>(
            "brachis_review_measurement",
            "Execute transactional run recovery and measurement governance: mark_suspect / confirm_invalidated (zero-LLM shadow-verified state rebuild) / restore_valid, claim_lease (exclusive write-lease arbitration), prepare_attempt, reconcile_job (stale-lease archive & unknown job recovery), or close_invalid_trial.",
            "Review Measurement & Reconcile Run",
            false,
            false,
            true,
        ),
        build_tool::<RecordUsageParams, RecordUsageOutput>(
            "brachis_record_usage",
            "Idempotently register external or internal model/compute resource usage by usage_id, keeping unknown costs explicitly separated from verified $0.00 and accruing failed-attempt costs.",
            "Record External Resource Usage",
            false,
            false,
            true,
        ),
        build_tool::<EmptyParams, ListRunsOutput>(
            "brachis_list_runs",
            "List all active and persisted SQLite evolution runs available for transparent resume.",
            "List Evolution Runs",
            true,
            false,
            true,
        ),
        build_tool::<ProfileTaskParams, ProfileTaskOutput>(
            "brachis_profile_task",
            "Profile problem invariants, gap ratio eta = T_inc / T_target, SupernetTier routing, CPython 3.13 bytecode health, global KB zero-frame cards, and Final-regime compile-tax dilution simulation.",
            "Profile Task & Supernet Tier",
            false,
            false,
            true,
        ),
        build_tool::<PrecheckParams, PrecheckOutput>(
            "brachis_precheck",
            "Zero-budget static, compliance, novelty, ChangeManifest, SemanticDelta, and CPython 3.13 bytecode audit dry-run without burning any iteration or ticket.",
            "Zero-Budget Candidate Precheck",
            true,
            false,
            true,
        ),
        build_tool::<SubmitObservationsParams, SubmitObservationsOutput>(
            "brachis_submit_observations",
            "Submit >= 3 distinct first-order mathematical/VM observations during Ideation phase (each entry is an object `{\"statement\": \"...\", \"id\"?: \"...\", \"algebraic_basis\"?: \"...\"}`) to generate pairwise second-order PlanSearch composite sketches and unlock Implementation tickets.",
            "Submit PlanSearch Observations",
            false,
            false,
            false,
        ),
        build_tool::<SupernetToolParams, SupernetToolOutput>(
            "brachis_supernet",
            "Invoke unified supernet control actions (`inspect`, `gepa_merge`, `mcts_thought_align`, `evolve_strategy`, `reset_window_monitor`, `commit_paradigm`, `release_ticket`, `vary_candidate`). Defaults to `lightweight_bandit` mode (vs `full_telemetry`, shown in `inspect`). `vary_candidate` runs deterministic zero-LLM variation (`payload.mode`: `gepa_merge`|`perturb_params`|`aegraph_simplify`, optional `payload.write_to_branch`) returning lineage, `changed_files`, and `conflicts`. `inspect` is read-only; mutating actions enforce run write guards. For `commit_paradigm`, `id` and `created_at` default automatically if omitted.",
            "Supernet Control Plane",
            false,
            false,
            false,
        ),
    ]
}

/// Looks up a single tool definition by exact name.
#[must_use]
pub fn get_tool(name: &str) -> Option<Tool> {
    list_tools().into_iter().find(|t| t.name == name)
}

fn structured_ok<T: Serialize>(
    value: &T,
    links: Vec<ContentBlock>,
) -> Result<CallToolResult, McpError> {
    let json = serde_json::to_value(value)
        .map_err(|e| McpError::internal_error(format!("serialize tool output: {e}"), None))?;
    let mut content = vec![ContentBlock::text(json.to_string())];
    content.extend(links);
    let mut res = CallToolResult::structured(json);
    res.content = content;
    Ok(res)
}

fn tool_err(err: BackendError) -> CallToolResult {
    CallToolResult::structured_error(serde_json::json!({ "error": err.to_string() }))
}

fn parse_args<T: serde::de::DeserializeOwned>(
    params: &CallToolRequestParams,
) -> Result<T, McpError> {
    let value = params
        .arguments
        .clone()
        .map_or_else(|| serde_json::json!({}), serde_json::Value::Object);
    serde_json::from_value(value).map_err(|e| {
        McpError::invalid_params(format!("invalid arguments for {}: {e}", params.name), None)
    })
}

fn eval_links(out: &EvaluateOutput) -> Vec<ContentBlock> {
    vec![
        make_resource_link(
            &out.diff_uri,
            "candidate-diff",
            "Unified diff",
            "text/x-diff",
        ),
        make_resource_link(
            &out.profile_uri,
            "candidate-profile",
            "Profiler hotspots",
            "application/json",
        ),
        make_resource_link(
            &out.log_uri,
            "candidate-log",
            "Evaluation log",
            "text/plain",
        ),
        make_resource_link(
            &out.artifacts_uri,
            "candidate-artifacts",
            "Evaluation artifacts & telemetry",
            "application/json",
        ),
    ]
}

fn link_src(uri: &str, name: &str, desc: &str) -> Vec<ContentBlock> {
    vec![make_resource_link(uri, name, desc, "text/plain")]
}

fn finish<T: Serialize>(
    res: Result<T, BackendError>,
    links: impl FnOnce(&T) -> Vec<ContentBlock>,
) -> Result<CallToolResult, McpError> {
    match res {
        Ok(out) => {
            let ls = links(&out);
            structured_ok(&out, ls)
        }
        Err(e) => Ok(tool_err(e)),
    }
}

/// Dispatches an incoming `tools/call` request to the backend or async task coordinator.
pub async fn call_tool(
    backend: &Arc<dyn McpBackend>,
    tasks: &EvalTaskCoordinator,
    request: CallToolRequestParams,
    client_supports_tasks: bool,
) -> Result<CallToolResponse, McpError> {
    let raw_name = request.name.as_ref();
    let normalized_name;
    let name = if let Some(rest) = raw_name.strip_prefix("evolve_") {
        normalized_name = format!("brachis_{rest}");
        normalized_name.as_str()
    } else {
        raw_name
    };
    // S14 zero-secret guard enforced on ALL MCP tools over raw JSON arguments.
    if let Some(ref map) = request.arguments
        && let Err(msg) = reject_secret_keys(&serde_json::Value::Object(map.clone()))
    {
        return Ok(CallToolResponse::Complete(tool_err(
            BackendError::InvalidInput(msg),
        )));
    }
    let res = match name {
        "brachis_capabilities" => finish(
            backend.capabilities(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_freeze_proposal" => {
            finish(backend.freeze_proposal(parse_args(&request)?).await, |o| {
                link_src(&o.source_uri, &o.candidate_id, "Frozen candidate source")
            })?
        }
        "brachis_commit_external_result" => finish(
            backend.commit_external_result(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_get_receipt" => {
            finish(backend.get_receipt(parse_args(&request)?).await, |_| vec![])?
        }
        "brachis_events_since" => finish(
            backend.events_since(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_run_init" => finish(backend.run_init(parse_args(&request)?).await, |o| {
            vec![make_resource_link(
                &o.summary_uri,
                "run-summary",
                "Run progress summary",
                "application/json",
            )]
        })?,
        "brachis_next_task" => finish(backend.next_task(parse_args(&request)?).await, |o| {
            o.parent
                .iter()
                .map(|p| {
                    make_resource_link(
                        &p.source_uri,
                        "parent-source",
                        "Parent source (use ?lines=start-end)",
                        "text/plain",
                    )
                })
                .chain(o.inspirations.iter().enumerate().map(|(i, p)| {
                    make_resource_link(
                        &p.source_uri,
                        format!("inspiration-{}", i + 1),
                        "Inspiration source (use ?lines=start-end)",
                        "text/plain",
                    )
                }))
                .collect()
        })?,
        "brachis_evaluate" => {
            let args: EvaluateParams = parse_args(&request)?;
            if !args.async_mode {
                finish(backend.evaluate_files(args).await, eval_links)?
            } else {
                let (run_id, b, label) = (
                    args.run_id.clone(),
                    Arc::clone(backend),
                    format!(
                        "evaluating {} file(s) in {}",
                        args.candidate_paths.len(),
                        args.run_id
                    ),
                );
                if client_supports_tasks {
                    let created = tasks.spawn_eval_mcp_task(
                        label,
                        move |flag| async move {
                            b.evaluate_files_cancellable(args, Some(flag))
                                .await
                                .map_err(|e| e.to_string())
                        },
                        |res| match res {
                            Ok(out) => {
                                let ls = eval_links(out);
                                structured_ok(out, ls).map_err(|e| e.message.into_owned())
                            }
                            Err(msg) => Ok(tool_err(BackendError::Internal(msg.clone()))),
                        },
                    );
                    backend
                        .register_async_job(&run_id, &created.task.task_id)
                        .await;
                    return Ok(CallToolResponse::Task(created));
                }
                let job_id = tasks.spawn_fallback_job_cancellable(label, move |flag| async move {
                    b.evaluate_files_cancellable(args, Some(flag))
                        .await
                        .map_err(|e| e.to_string())
                });
                backend.register_async_job(&run_id, &job_id).await;
                structured_ok(
                    &EvaluateQueuedOutput {
                        run_id,
                        job_id,
                        status: "working".to_owned(),
                        poll_tool: "brachis_eval_poll".to_owned(),
                    },
                    vec![],
                )?
            }
        }
        "brachis_eval_poll" => {
            let a: EvalPollParams = parse_args(&request)?;
            let polled = match tasks.poll_or_cancel_async(&a.job_id, a.cancel).await {
                Ok(out) => Ok(out),
                Err(_) => backend.poll_persisted_job(a).await,
            };
            finish(polled, |o| {
                o.result.as_ref().map(eval_links).unwrap_or_default()
            })?
        }
        "brachis_record_insight" => {
            finish(backend.record_insight(parse_args(&request)?).await, |o| {
                vec![make_resource_link(
                    &o.summary_uri,
                    "run-summary",
                    "Run progress summary",
                    "application/json",
                )]
            })?
        }
        "brachis_probe" => finish(backend.probe(parse_args(&request)?).await, |_| vec![])?,
        "brachis_tpe_suggest" => {
            finish(backend.tpe_suggest(parse_args(&request)?).await, |_| vec![])?
        }
        "brachis_checkout_branch" => finish(
            backend.checkout_branch(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_dream_replay" => finish(
            backend.dream_replay(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_promote_policy" => finish(
            backend.promote_policy(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_portfolio_dispatch" => finish(
            backend.portfolio_dispatch(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_adversarial_cegis" => finish(
            backend.adversarial_cegis(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_extract_primitives" => finish(
            backend.extract_primitives(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_eqsat_optimize" => finish(
            backend.eqsat_optimize(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_export_champion" => finish(
            backend.export_champion(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_status" => finish(backend.status(parse_args(&request)?).await, |o| {
            vec![make_resource_link(
                &o.summary_uri,
                "run-summary",
                "Run summary JSON",
                "application/json",
            )]
        })?,
        "brachis_search_archive" => {
            finish(backend.search_archive(parse_args(&request)?).await, |o| {
                o.items
                    .iter()
                    .map(|i| {
                        make_resource_link(&i.source_uri, &i.id, "Candidate source", "text/plain")
                    })
                    .collect()
            })?
        }
        "brachis_handoff_brief" => {
            finish(backend.handoff_brief(parse_args(&request)?).await, |o| {
                vec![make_resource_link(
                    &o.summary_uri,
                    "run-summary",
                    "Run summary JSON",
                    "application/json",
                )]
            })?
        }
        "brachis_recovery_state" => finish(
            backend.recovery_state(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_review_measurement" => finish(
            backend.review_measurement(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_record_usage" => finish(
            backend.record_usage(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_list_runs" => {
            let _: EmptyParams = parse_args(&request)?;
            finish(backend.list_runs().await, |_| vec![])?
        }
        "brachis_profile_task" => finish(
            backend.profile_task(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_precheck" => finish(backend.precheck(parse_args(&request)?).await, |_| vec![])?,
        "brachis_submit_observations" => finish(
            backend.submit_observations(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "brachis_supernet" => finish(backend.supernet(parse_args(&request)?).await, |_| vec![])?,
        _ => {
            return Err(McpError::method_not_found::<
                rmcp::model::CallToolRequestMethod,
            >());
        }
    };
    Ok(CallToolResponse::Complete(res))
}
