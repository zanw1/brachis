//! Tool registry (26 core Workspace-First/external-evidence tools + 11 stateful session/checkpoint primitives = 37),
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

/// Returns all 37 registered MCP tools (26 core incl. capabilities/external-evidence/recovery/review/usage + 11 compat; `evolve_status` serves both).
#[must_use]
pub fn list_tools() -> Vec<Tool> {
    vec![
        build_tool::<CapabilitiesParams, CapabilitiesOutput>(
            "evolve_capabilities",
            "Return authoritative runtime build/process provenance (`engine_build_id`, `git_head`, `git_dirty`, `source_tree_sha256`, `compiled_features`, `executable_sha256`, `process_pid`, `process_instance_id`, `tool_count`, `tools_schema_sha256`, `binary_stale_warning`) and negotiate required capabilities/optimizers (`external_evidence_v1`, `gp_ego`, etc.).",
            "Engine Capabilities & Build Handshake",
            true,
            false,
            true,
        ),
        build_tool::<FreezeProposalParams, FreezeProposalOutput>(
            "evolve_freeze_proposal",
            "Validate and freeze an immutable candidate proposal (ticket/branch/parent lineage, clean-room source + generated runtime manifests, and TPE trial parameter consistency) without executing any internal evaluator. Required prior to `prepare_attempt` and external KVM evaluation.",
            "Freeze External Candidate Proposal",
            false,
            false,
            true,
        ),
        build_tool::<CommitExternalResultParams, CommitExternalResultOutput>(
            "evolve_commit_external_result",
            "Verify and settle external executor evidence in a single atomic SQLite transaction through the 3-layer acceptance core (runtime manifest check, paired-round t-test + Wilcoxon, guard_metrics specialist archiving, effective_tier promotion gate, TPE feedback, and persisted receipt).",
            "Commit Verified External Evaluation Result",
            false,
            false,
            true,
        ),
        build_tool::<GetReceiptParams, GetReceiptOutput>(
            "evolve_get_receipt",
            "Read-only lookup of a committed write/settlement receipt by `request_id`, `attempt_id`, or `evaluation_id` without mutating run state or triggering duplicate settlement.",
            "Read Committed Request Receipt",
            true,
            false,
            true,
        ),
        build_tool::<EventsSinceParams, EventsSinceOutput>(
            "evolve_events_since",
            "Read-only paginated stream of append-only `run_events` strictly after `after_event_seq` for cross-process reconciliation and forensic audit.",
            "Read Ordered Run Events",
            true,
            false,
            true,
        ),
        build_tool::<RunInitParams, RunInitOutput>(
            "evolve_run_init",
            "Initialize a Workspace-First evolution run without modifying workspace files. Automatically loads `<workspace_dir>/evolve.toml` (or explicit `config_path`), overlays MCP parameters (`paired_interleaved_eval`, `paired_abba_repeats` — use `3` for n=6 dual paired-t + Wilcoxon promotion, `guard_metrics` — map of metric name to max allowed relative regression ratio vs champion e.g. `0.25` = max +25% latency regression, `migration_interval`, `cascade_*`, `novelty_threshold`, `disable_novelty_gate`, `compliance_mode`, `adaptive_arch_enabled`, etc.), handles existing run_id collisions via `if_exists` (`fresh_slug`|`resume`|`reset`|`error`), and echoes `effective_config`.",
            "Initialize Evolution Run",
            false,
            false,
            false,
        ),
        build_tool::<NextTaskParams, NextTaskOutput>(
            "evolve_next_task",
            "Return tracked ticket_id, metadata-only parent, <=2 inspirations, search_mode directive, Amdahl bottlenecks, dead-ends, specialist pairs, ReEvo contrast pair, MCTS node id, EvoX/AdaEvolve signals, Top-3 hotspots, and <=5 recent failures (incl. rejected regressions). Never dumps full source or modifies workspace files.",
            "Next Evolution Task",
            false,
            false,
            false,
        ),
        build_tool::<EvaluateParams, EvaluateOutput>(
            "evolve_evaluate",
            "Read workspace-relative candidate_paths edited natively by the client (or checked-out branch worktree), SHA-256 hash, diff per file, run evaluator+profiler, apply 3-layer orthogonal acceptance gates (ValidMeasurement / SteppingStoneAdmit / ChampionPromote), and return compact deltas, bottlenecks, and resource_links. Supports ticket_id, branch_index, secondary_parent_ids, paradigm/search_mode/MCTS/TPE closed loops and async_mode with cooperative cancellation.",
            "Evaluate Workspace Candidate",
            false,
            false,
            false,
        ),
        build_tool::<EvalPollParams, EvalPollOutput>(
            "evolve_eval_poll",
            "Poll status/result or cooperatively cancel an async evaluation job_id or SEP-2663 task_id (waiting boundedly for child/container reap).",
            "Poll Async Evaluation",
            false,
            false,
            true,
        ),
        build_tool::<RecordInsightParams, RecordInsightOutput>(
            "evolve_record_insight",
            "Persist meta-scratchpad insights (summary, avoid/promising patterns, short/long-term notes) and/or a ParadigmAttempt into the Dead-End Ledger.",
            "Record Insight / Paradigm",
            false,
            false,
            false,
        ),
        build_tool::<ProbeParams, ProbeOutput>(
            "evolve_probe",
            "Lightweight non-polluting diagnostic/ablation tool: decompose (4-phase wait4 compile/load tax with mutually exclusive phase deltas), ab_bench (interleaved A/B Welch + Mann-Whitney timing), or record_only (persist micro-benchmark into paradigm_ledger). Never modifies the main archive.",
            "Diagnostic Probe & A/B Bench",
            false,
            false,
            false,
        ),
        build_tool::<TpeSuggestParams, TpeSuggestOutput>(
            "evolve_tpe_suggest",
            "Suggest next hyperparameter trial via TPE/Sobol/CMA-ES/NSGA-II/GP-EGO without mutating workspace files. Reads `EVOLVE-PARAM(...)` markers from `source_path` (workspace or branch worktree via `branch_index`), `candidate_id`, or explicit `params`. Pass returned `trial_id` as `tpe_trial_id` in `evolve_evaluate`.",
            "Suggest TPE Parameters",
            false,
            false,
            false,
        ),
        build_tool::<CheckoutBranchParams, CheckoutBranchOutput>(
            "evolve_checkout_branch",
            "Materialize or switch a physical per-branch worktree (.evolve/runs/<run_id>/branches/b<idx>/) with Dream-RSI baseline_mode (clean_with_champion_history or ratchet_champion) and R-step incubation protection.",
            "Checkout Exploration Branch",
            false,
            false,
            false,
        ),
        build_tool::<DreamReplayParams, DreamReplayOutput>(
            "evolve_dream_replay",
            "Evaluate a candidate Rhai/controller StrategyPolicy against the incumbent over historical TraceWorld pools using Dream-RSI's deterministic 5-point beta sweep (normalized budget-attainment AUC minus parallelism penalty). Zero LLM calls.",
            "Dream-RSI Offline Policy Replay",
            false,
            false,
            false,
        ),
        build_tool::<PromotePolicyParams, PromotePolicyOutput>(
            "evolve_promote_policy",
            "Run Dream-RSI 5-point beta replay comparison and promote the candidate StrategyPolicy ONLY when its replay reward strictly exceeds the incumbent (or force=true).",
            "Dream-RSI Promote Policy",
            false,
            false,
            false,
        ),
        build_tool::<PortfolioDispatchParams, PortfolioDispatchOutput>(
            "evolve_portfolio_dispatch",
            "Run Hydra submodular specialist portfolio evaluation, residual CART bottleneck clustering, and exact depth<=3 cost-sensitive decision-tree dispatcher synthesis with stratified CV and zero-dependency Python/Rust code emission. Optionally writes dispatcher code to a branch worktree and persists portfolio state atomically.",
            "Hydra Portfolio & Dispatcher Synthesis",
            false,
            false,
            false,
        ),
        build_tool::<AdversarialCegisParams, AdversarialCegisOutput>(
            "evolve_adversarial_cegis",
            "Run dual-oracle differential verification and anytime timeout enforcement against a candidate/branch using caller inputs, files, or a generator script. Shrinks failing/crashing/timeout counterexamples via ddmin + numeric bisection and persists deduplicated entries into counterexample_archive.",
            "Adversarial CEGIS Verification",
            false,
            false,
            false,
        ),
        build_tool::<ExtractPrimitivesParams, ExtractPrimitivesOutput>(
            "evolve_extract_primitives",
            "Run top-down MDL anti-unification primitive extraction across archive elites (including multi-line procedural Python helpers up to `max_body_size`, default 240) and return the static evaluator contract digest, extraction `diagnostics`, and ranked untried reformulation blueprints avoiding dead ends and sibling tabu. Persists verified primitives atomically.",
            "Extract Primitives & Morphisms",
            false,
            false,
            false,
        ),
        build_tool::<EqSatOptimizeParams, EqSatOptimizeOutput>(
            "evolve_eqsat_optimize",
            "Run bounded pure-Rust equality saturation (`native_word64` or `cpython_bigint` cost model) with 4,096-valuation custom rule falsification, emitting `python_code`, optional walrus-CSE `python_cse_code` when compound subexpressions repeat, and `rust_code`. Accepts either canonical S-expressions (`and`, `or`, `xor`, `not`, `neg`, `shl`, `shr`, `popcnt`, `tzcnt`, `bit_len`, `clear_lsb`, `isolate_lsb`, `lsb_index_plus1`, `add`, `sub`, `mul`, `div`, `rem`, `min`, `max`, `abs_diff`, `select`, plus aliases `+ - * // % & | ^ ~ << >> bitand bitor bitxor bitnot bit_length bit_count`) OR Python/Rust infix expressions such as `(a & ~b)` or `(x & -x).bit_length()`.",
            "EqSat Kernel Optimizer",
            true,
            false,
            true,
        ),
        build_tool::<ExportChampionParams, ExportChampionOutput>(
            "evolve_export_champion",
            "Verify the global promoted Champion (EvalTier::Full, Passed, guard_metrics), atomically write all champion files to target_dir (defaulting to workspace_dir), optionally delete stale unlisted module files, and verify SHA-256 checksums for every exported file plus a manifest digest.",
            "Export Verified Champion",
            false,
            true,
            true,
        ),
        build_tool::<StatusParams, StatusOutput>(
            "evolve_status",
            "Return compact snapshot of an evolution run/session: total programs, per-island stats, best metadata, and summary resource_link. Accepts run_id or session_id.",
            "Run Status",
            true,
            false,
            true,
        ),
        build_tool::<SearchArchiveParams, SearchArchiveOutput>(
            "evolve_search_archive",
            "Paginated metadata search over archived candidates (default limit=5, max 20) with source resource_links.",
            "Search Archive",
            true,
            false,
            true,
        ),
        build_tool::<HandoffBriefParams, HandoffBriefOutput>(
            "evolve_handoff_brief",
            "Generate a stateless <=2.5 KB Fork-and-Flush Markdown brief (incl. Next SearchMode, Amdahl bottlenecks, dead-ends, and specialist pair) for continuing in a fresh agent context.",
            "Fork-and-Flush Handoff Brief",
            true,
            false,
            true,
        ),
        build_tool::<RecoveryStateParams, RecoveryStateOutput>(
            "evolve_recovery_state",
            "Return a strictly read-only, paginated machine-readable recovery snapshot (identity, in_flight, unprocessed, judgment incl. mechanism-matched failures, resources, next_step prescription, and cursors) across context compactions, MCP restarts, and model switches.",
            "Read-Only Recovery State Snapshot",
            true,
            false,
            true,
        ),
        build_tool::<ReviewMeasurementParams, ReviewMeasurementOutput>(
            "evolve_review_measurement",
            "Execute transactional run recovery and measurement governance: mark_suspect / confirm_invalidated (zero-LLM shadow-verified state rebuild) / restore_valid, claim_lease (exclusive write-lease arbitration), prepare_attempt, reconcile_job (stale-lease archive & unknown job recovery), or close_invalid_trial.",
            "Review Measurement & Reconcile Run",
            false,
            false,
            true,
        ),
        build_tool::<RecordUsageParams, RecordUsageOutput>(
            "evolve_record_usage",
            "Idempotently register external or internal model/compute resource usage by usage_id, keeping unknown costs explicitly separated from verified $0.00 and accruing failed-attempt costs.",
            "Record External Resource Usage",
            false,
            false,
            true,
        ),
        build_tool::<CompatInitParams, CompatInitOutput>(
            "evolve_init",
            "Create a stateful session seeded with initial_program_path and authoritative feature_dimensions. Rejects credential/secret keys in config.",
            "Init Session",
            false,
            false,
            false,
        ),
        build_tool::<CompatProposeParams, CompatProposeOutput>(
            "evolve_propose",
            "Sample parent + inspirations from an island. Oversized code is truncated with resource_link. Renders bounded preview prompt when include_rendered_prompt=true.",
            "Propose Parent",
            false,
            false,
            false,
        ),
        build_tool::<CompatCommitParams, CompatCommitOutput>(
            "evolve_commit",
            "Submit a mutated child program with numeric metrics covering all feature_dimensions (rejects booleans, secrets, and artifacts >32 KB). Auto-checks island migration.",
            "Commit Program (Compat)",
            false,
            false,
            false,
        ),
        build_tool::<CompatApplyDiffParams, CompatApplyDiffOutput>(
            "evolve_apply_diff",
            "Pure helper applying SEARCH/REPLACE diff blocks to a parent program without committing or modifying workspace files.",
            "Apply SEARCH/REPLACE Diff",
            true,
            false,
            true,
        ),
        build_tool::<CompatMigrateParams, CompatMigrateOutput>(
            "evolve_migrate",
            "Force snapshot-based island migration immediately (non-migrant elites only, exact-code dedup).",
            "Force Island Migration",
            false,
            false,
            false,
        ),
        build_tool::<CompatCheckpointParams, CompatCheckpointOutput>(
            "evolve_checkpoint",
            "Persist session database/manifest to its output_dir. Safe to call repeatedly.",
            "Checkpoint Session",
            false,
            false,
            true,
        ),
        build_tool::<CompatResumeParams, CompatResumeOutput>(
            "evolve_resume",
            "Rehydrate a session from a checkpoint directory and issue a fresh session_id.",
            "Resume Checkpoint",
            false,
            false,
            false,
        ),
        build_tool::<CompatBestParams, CompatBestOutput>(
            "evolve_best",
            "Return the best program in a session (optionally ranked by metric). Oversized code is truncated with a source resource_link.",
            "Best Program (Compat)",
            true,
            false,
            true,
        ),
        build_tool::<CompatInspectProgramParams, CompatInspectProgramOutput>(
            "evolve_inspect_program",
            "Inspect a historical program record by id. Oversized code/artifacts link to evolve:// resources.",
            "Inspect Program",
            true,
            false,
            true,
        ),
        build_tool::<EmptyParams, ListSessionsOutput>(
            "evolve_list_sessions",
            "List all active sessions/runs currently loaded in memory.",
            "List Active Sessions",
            true,
            false,
            true,
        ),
        build_tool::<CompatCloseParams, CompatCloseOutput>(
            "evolve_close",
            "Close an active session and remove it from memory (checkpointing first when checkpoint=true).",
            "Close Session",
            false,
            true,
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
    let name = request.name.as_ref();
    // S14 zero-secret guard enforced on ALL mutating MCP tools over raw JSON arguments.
    if matches!(
        name,
        "evolve_run_init"
            | "evolve_freeze_proposal"
            | "evolve_commit_external_result"
            | "evolve_evaluate"
            | "evolve_record_insight"
            | "evolve_probe"
            | "evolve_tpe_suggest"
            | "evolve_checkout_branch"
            | "evolve_dream_replay"
            | "evolve_promote_policy"
            | "evolve_portfolio_dispatch"
            | "evolve_adversarial_cegis"
            | "evolve_extract_primitives"
            | "evolve_eqsat_optimize"
            | "evolve_export_champion"
            | "evolve_review_measurement"
            | "evolve_record_usage"
            | "evolve_commit"
            | "evolve_init"
    ) && let Some(ref map) = request.arguments
        && let Err(msg) = reject_secret_keys(&serde_json::Value::Object(map.clone()))
    {
        return Ok(CallToolResponse::Complete(tool_err(
            BackendError::InvalidInput(msg),
        )));
    }
    let res = match name {
        "evolve_capabilities" => finish(
            backend.capabilities(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_freeze_proposal" => {
            finish(backend.freeze_proposal(parse_args(&request)?).await, |o| {
                link_src(&o.source_uri, &o.candidate_id, "Frozen candidate source")
            })?
        }
        "evolve_commit_external_result" => finish(
            backend.commit_external_result(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_get_receipt" => {
            finish(backend.get_receipt(parse_args(&request)?).await, |_| vec![])?
        }
        "evolve_events_since" => finish(
            backend.events_since(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_run_init" => finish(backend.run_init(parse_args(&request)?).await, |o| {
            vec![make_resource_link(
                &o.summary_uri,
                "run-summary",
                "Run progress summary",
                "application/json",
            )]
        })?,
        "evolve_next_task" => finish(backend.next_task(parse_args(&request)?).await, |o| {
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
        "evolve_evaluate" => {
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
                    return Ok(CallToolResponse::Task(tasks.spawn_mcp_task_cancellable(
                        label,
                        move |flag| async move {
                            match b.evaluate_files_cancellable(args, Some(flag)).await {
                                Ok(out) => {
                                    let ls = eval_links(&out);
                                    structured_ok(&out, ls).map_err(|e| e.message.into_owned())
                                }
                                Err(e) => Ok(tool_err(e)),
                            }
                        },
                    )));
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
                        poll_tool: "evolve_eval_poll".to_owned(),
                    },
                    vec![],
                )?
            }
        }
        "evolve_eval_poll" => {
            let a: EvalPollParams = parse_args(&request)?;
            let polled = match tasks.poll_or_cancel_async(&a.job_id, a.cancel).await {
                Ok(out) => Ok(out),
                Err(_) => backend.poll_persisted_job(a).await,
            };
            finish(polled, |o| {
                o.result.as_ref().map(eval_links).unwrap_or_default()
            })?
        }
        "evolve_record_insight" => {
            finish(backend.record_insight(parse_args(&request)?).await, |o| {
                vec![make_resource_link(
                    &o.summary_uri,
                    "run-summary",
                    "Run progress summary",
                    "application/json",
                )]
            })?
        }
        "evolve_probe" => finish(backend.probe(parse_args(&request)?).await, |_| vec![])?,
        "evolve_tpe_suggest" => {
            finish(backend.tpe_suggest(parse_args(&request)?).await, |_| vec![])?
        }
        "evolve_checkout_branch" => finish(
            backend.checkout_branch(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_dream_replay" => finish(
            backend.dream_replay(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_promote_policy" => finish(
            backend.promote_policy(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_portfolio_dispatch" => finish(
            backend.portfolio_dispatch(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_adversarial_cegis" => finish(
            backend.adversarial_cegis(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_extract_primitives" => finish(
            backend.extract_primitives(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_eqsat_optimize" => finish(
            backend.eqsat_optimize(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_export_champion" => finish(
            backend.export_champion(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_status" => finish(backend.status(parse_args(&request)?).await, |o| {
            vec![make_resource_link(
                &o.summary_uri,
                "run-summary",
                "Run summary JSON",
                "application/json",
            )]
        })?,
        "evolve_search_archive" => {
            finish(backend.search_archive(parse_args(&request)?).await, |o| {
                o.items
                    .iter()
                    .map(|i| {
                        make_resource_link(&i.source_uri, &i.id, "Candidate source", "text/plain")
                    })
                    .collect()
            })?
        }
        "evolve_handoff_brief" => {
            finish(backend.handoff_brief(parse_args(&request)?).await, |o| {
                vec![make_resource_link(
                    &o.summary_uri,
                    "run-summary",
                    "Run summary JSON",
                    "application/json",
                )]
            })?
        }
        "evolve_recovery_state" => finish(
            backend.recovery_state(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_review_measurement" => finish(
            backend.review_measurement(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_record_usage" => finish(
            backend.record_usage(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_init" => finish(backend.compat_init(parse_args(&request)?).await, |_| vec![])?,
        "evolve_propose" => finish(backend.compat_propose(parse_args(&request)?).await, |o| {
            link_src(
                &o.parent.source_uri,
                "parent-source",
                "Full parent source (supports ?lines=start-end)",
            )
        })?,
        "evolve_commit" => finish(backend.compat_commit(parse_args(&request)?).await, |o| {
            link_src(&o.source_uri, &o.child_id, "Committed program source")
        })?,
        "evolve_apply_diff" => finish(
            backend.compat_apply_diff(parse_args(&request)?).await,
            |o| link_src(&o.parent_source_uri, "parent-source", "Parent source"),
        )?,
        "evolve_migrate" => finish(
            backend.compat_migrate(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_checkpoint" => finish(
            backend.compat_checkpoint(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_resume" => finish(
            backend.compat_resume(parse_args(&request)?).await,
            |_| vec![],
        )?,
        "evolve_best" => finish(backend.compat_best(parse_args(&request)?).await, |o| {
            o.source_uri
                .as_deref()
                .map(|u| link_src(u, "best-source", "Full best program source"))
                .unwrap_or_default()
        })?,
        "evolve_inspect_program" => finish(
            backend.compat_inspect_program(parse_args(&request)?).await,
            |o| {
                link_src(
                    &o.program.source_uri,
                    &o.program.id,
                    "Full program source (supports ?lines=start-end)",
                )
            },
        )?,
        "evolve_list_sessions" => {
            let _: EmptyParams = parse_args(&request)?;
            finish(backend.compat_list_sessions().await, |_| vec![])?
        }
        "evolve_close" => finish(
            backend.compat_close(parse_args(&request)?).await,
            |_| vec![],
        )?,
        _ => {
            return Err(McpError::method_not_found::<
                rmcp::model::CallToolRequestMethod,
            >());
        }
    };
    Ok(CallToolResponse::Complete(res))
}
