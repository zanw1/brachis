//! MCP Prompt templates for Workspace-First loops, postmortems, and Fork-and-Flush restarts.

use rmcp::ErrorData as McpError;
use rmcp::model::{
    GetPromptRequestParams, GetPromptResult, Prompt, PromptArgument, PromptMessage, Role,
};

fn arg(name: &str, desc: &str, required: bool) -> PromptArgument {
    PromptArgument::new(name)
        .with_description(desc)
        .with_required(required)
}

/// Returns all registered MCP prompt definitions.
#[must_use]
pub fn list_prompts() -> Vec<Prompt> {
    vec![
        Prompt::new("brachis_loop", Some("Workspace-First 4-phase optimization loop (Diagnose -> Architectural Search -> Specialist Merge -> Late-Stage Tune)."), Some(vec![
            arg("run_id", "Active run ID returned by brachis_run_init.", true),
            arg("goal", "Target optimization objective or metric direction.", false),
        ])).with_title("Workspace-First Evolution Loop"),
        Prompt::new("brachis_postmortem", Some("Diagnose recent evaluation failures, bottlenecks, dead-ends, and stagnant islands."), Some(vec![
            arg("run_id", "Active run ID to diagnose.", true),
            arg("program_id", "Optional failing or slow candidate ID.", false),
        ])).with_title("Evolution Failure Postmortem"),
        Prompt::new("brachis_flush_restart", Some("Stateless Fork-and-Flush handoff prompt to continue in a clean agent context."), Some(vec![
            arg("run_id", "Active run ID whose handoff brief should be loaded.", true),
        ])).with_title("Fork-and-Flush Restart"),
    ]
}

/// Renders a named prompt template with caller-supplied arguments.
pub fn get_prompt(params: &GetPromptRequestParams) -> Result<GetPromptResult, McpError> {
    let get = |k: &str| {
        params
            .arguments
            .as_ref()
            .and_then(|m| m.get(k))
            .and_then(|v| v.as_str())
    };
    let run_id = get("run_id").unwrap_or("<run_id>");
    let (desc, text) = match params.name.as_str() {
        "brachis_loop" | "evolve_loop" => (
            "Workspace-First 4-phase optimization loop",
            format!(
                "Run a Workspace-First evolutionary optimization loop on run `{run_id}`.\nGoal: {}\n\n\
             Follow the unified True Supernet loop (Profile -> Ideation -> Zero-Budget Precheck -> Evaluate -> Coordinate):\n\
             1. **Profile & Diagnose**: Call `brachis_profile_task(run_id=\"{run_id}\", ...)` to establish `supernet_tier`, gap-ratio `eta`, CPython 3.13 bytecode health, and Final-regime projections. Call `brachis_next_task(run_id=\"{run_id}\")` for tracked `ticket_id`, `phase`, `bound_sketch`, metadata-only parent, <=2 inspirations, `search_mode`, `bottleneck_attribution`, `compile_tax_pct`, `dead_ends`, `dream_candidates`, and <=5 `recent_failures` (do NOT pass `include_tpe=true` early). When `phase_breakdown_ms` is missing or score jumped sharply, call `brachis_probe(run_id=\"{run_id}\", mode=\"decompose\", target_path=\"...\", persist_breakdown=true)`.\n\
             2. **Two-Stage Ideation & Architectural Search**: When `brachis_next_task` returns `phase=\"ideation\"`, call `brachis_submit_observations(run_id=\"{run_id}\", observations=[...])` with >=3 distinct mathematical/VM observations before mutating code. When `search_mode` is `architectural_pivot` or `structural_refactor`, make genuine algorithmic/data-structure/control-flow changes (literal-only tweaks are rejected). Use `brachis_checkout_branch` for `W x R` branch isolation, slice any run resource lazily with `?lines=start-end` (across `/summary`, `/source`, `/diff`, `/profile`, `/log`, `/artifacts`), and record refuted ideas with `brachis_record_insight(..., status=\"refuted\")`.\n\
             3. **Zero-Budget Precheck & Specialist Merge**: Before calling `brachis_evaluate`, dry-run edits with `brachis_precheck(run_id=\"{run_id}\", candidate_paths=[...], branch_index=..., semantic_delta=..., change_manifest=...)` (`budget_burned=false`). When `specialist_pairs` is populated (or `search_mode=\"merge_specialists\"`), synthesize both specialists passing `secondary_parent_ids`.\n\
             4. **Supernet Control Plane, Late-Stage Tune & Policy Replay**: Use `brachis_supernet(action=\"inspect|gepa_merge|mcts_thought_align|evolve_strategy|reset_window_monitor|commit_paradigm|release_ticket\", run_id=\"{run_id}\", ...)` to inspect or drive the True Supernet DAG. Only in `local_tune`, call `brachis_tpe_suggest` (or `brachis_next_task(include_tpe=true)`). On strategy drift, test candidate policies offline with `brachis_dream_replay` and promote strictly superior policies with `brachis_promote_policy`.\n\
             5. Edit workspace or branch-worktree files natively, then call `brachis_evaluate(run_id=\"{run_id}\", ticket_id=\"...\", candidate_paths=[...], parent_id=\"...\", secondary_parent_ids=[...], branch_index=..., hypothesis=\"...\", paradigm=\"...\", search_mode=\"...\", semantic_delta={{...}}, change_manifest={{...}})`. If queued with `job_id`, poll `brachis_eval_poll` (or SEP-2663 `tasks/get`). On stagnation, call `brachis_handoff_brief(run_id=\"{run_id}\")` and fork into a fresh context.",
                get("goal").unwrap_or("maximize primary score without regressions")
            ),
        ),
        "brachis_postmortem" | "evolve_postmortem" => (
            "Failure, dead-end & bottleneck postmortem",
            format!(
                "Perform a root-cause postmortem on run `{run_id}` (focus candidate `{}`).\n\n\
             1. **Diagnose**: Read `brachis://runs/{run_id}/summary?lines=1-120`, call `brachis_supernet(action=\"inspect\", run_id=\"{run_id}\")` and `brachis_profile_task(run_id=\"{run_id}\")` if profiling telemetry is stale, inspect `recent_failures` / `dead_ends` from `brachis_next_task(run_id=\"{run_id}\")`, and call `brachis_search_archive(run_id=\"{run_id}\", status=\"failed\", limit=5)`.\n\
             2. Read targeted slices via `?lines=start-end` on `brachis://runs/{run_id}/programs/{}/source`, `/diff`, `/profile`, `/log`, and `/artifacts` (plus `brachis://docs/evaluator-contract` if sandbox or telemetry format looks wrong).\n\
             3. **Specialist Merge & Root-Cause Classification**: Check whether top candidates should be merged (`brachis_portfolio_dispatch` / `brachis_supernet(action=\"gepa_merge\")`) or isolated as regressions. Classify root cause: syntax/bytecode quota violation (`brachis_precheck`), missing `change_manifest` / `semantic_delta` or `AccidentalNoiseWin`, literal-only pivot rejection, oracle mismatch, timeout, compile/load bloat, or regression.\n\
             4. Record refuted hypotheses with `brachis_record_insight(run_id=\"{run_id}\", paradigm=\"...\", status=\"refuted\", failure_reason=\"...\")` and release stuck tickets with `brachis_supernet(action=\"release_ticket\", run_id=\"{run_id}\", payload={{\"ticket_id\":\"...\",\"record_failure\":true}})`.\n\
             5. Propose 2 falsifiable edits (unlocking ideation via `brachis_submit_observations` first if `phase=\"ideation\"`) verified via `brachis_precheck` before calling `brachis_evaluate` with `change_manifest` and `semantic_delta`.",
                get("program_id").unwrap_or("<candidate_id>"),
                get("program_id").unwrap_or("<candidate_id>"),
            ),
        ),
        "brachis_flush_restart" | "evolve_flush_restart" => (
            "Stateless Fork-and-Flush restart",
            format!(
                "Fresh Fork-and-Flush context for run `{run_id}`. Trust only grounded run state:\n\n\
             1. **Diagnose & Reload Grounded State**: Call `brachis_handoff_brief(run_id=\"{run_id}\")` and `brachis_supernet(action=\"inspect\", run_id=\"{run_id}\")` to reload active operator, EBR convergence, `Next SearchMode`, Amdahl bottlenecks, dead-end ledger, and specialist pairs.\n\
             2. Call `brachis_profile_task(run_id=\"{run_id}\")` if task tier / bytecode health is missing, then call `brachis_next_task(run_id=\"{run_id}\")` (do NOT pass `include_tpe=true` during ideation or architectural search).\n\
             3. **Ideation, Precheck & Specialist Merge**: Follow `brachis_submit_observations` on `phase=\"ideation\"` -> native workspace/worktree edit -> `brachis_precheck` (`budget_burned=false`) -> merge complementary specialists when `specialist_pairs` is populated -> `brachis_evaluate` passing `ticket_id`, `change_manifest`, and `semantic_delta`.\n\
             4. Slice any run resource lazily with `?lines=start-end` (`/summary`, `/source`, `/diff`, `/profile`, `/log`, `/artifacts`) before editing.\n\
             5. Avoid refuted paradigms in `dead_ends`; use `brachis_tpe_suggest` only in `local_tune`, and prefer the simpler branch on a statistical tie."
            ),
        ),
        other => {
            return Err(McpError::invalid_params(
                format!("unknown prompt: {other}"),
                None,
            ));
        }
    };
    Ok(
        GetPromptResult::new(vec![PromptMessage::new_text(Role::User, text)])
            .with_description(desc),
    )
}
