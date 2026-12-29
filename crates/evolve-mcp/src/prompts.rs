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
        Prompt::new("evolve_loop", Some("Workspace-First 4-phase optimization loop (Diagnose -> Architectural Search -> Specialist Merge -> Late-Stage Tune)."), Some(vec![
            arg("run_id", "Active run ID returned by evolve_run_init.", true),
            arg("goal", "Target optimization objective or metric direction.", false),
        ])).with_title("Workspace-First Evolution Loop"),
        Prompt::new("evolve_postmortem", Some("Diagnose recent evaluation failures, bottlenecks, dead-ends, and stagnant islands."), Some(vec![
            arg("run_id", "Active run ID to diagnose.", true),
            arg("program_id", "Optional failing or slow candidate ID.", false),
        ])).with_title("Evolution Failure Postmortem"),
        Prompt::new("evolve_flush_restart", Some("Stateless Fork-and-Flush handoff prompt to continue in a clean agent context."), Some(vec![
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
        "evolve_loop" => (
            "Workspace-First 4-phase optimization loop",
            format!(
                "Run a Workspace-First evolutionary optimization loop on run `{run_id}`.\nGoal: {}\n\n\
             Follow the 4-phase flow (Diagnose -> Architectural/Paradigm Search -> Specialist Merge -> Late-Stage Tune):\n\
             1. **Diagnose**: Call `evolve_next_task(run_id=\"{run_id}\")` for tracked `ticket_id`, metadata-only parent, <=2 inspirations, `search_mode`, `mode_directive`, `bottleneck_attribution`, `compile_tax_pct`, `dead_ends`, `dream_candidates`, and <=5 `recent_failures` (do NOT request TPE early). If `phase_breakdown_ms` is missing or score jumped sharply, call `evolve_probe(run_id=\"{run_id}\", mode=\"decompose\", target_path=\"...\", persist_breakdown=true)`.\n\
             2. **Architectural / Paradigm Search**: When `search_mode` is `architectural_pivot` or `structural_refactor`, make algorithmic/data-structure/control-flow changes (literal-only tweaks are rejected in `architectural_pivot`). Use `evolve_checkout_branch(run_id=\"{run_id}\", branch_index=..., origin=\"new|underexplored|combination|repair\", direction_id=\"...\")` to isolate incubating branches under `W x R`, use `evolve_probe(mode=\"ab_bench\")` for fast non-polluting micro-benchmarks, read slices via `evolve://runs/{run_id}/programs/<id>/source?lines=start-end`, and record refuted ideas with `evolve_record_insight(run_id=\"{run_id}\", paradigm=\"...\", status=\"refuted\", failure_reason=\"...\")`.\n\
             3. **Specialist Merge**: When `specialist_pairs` is populated (or `search_mode=\"merge_specialists\"`), read both specialists' winning logic and synthesize a combined candidate passing `search_mode=\"merge_specialists\"` and `secondary_parent_ids=[\"<secondary_id>\"]`.\n\
             4. **Late-Stage Tune & Policy Replay**: Only after structural wins settle (`search_mode=\"local_tune\"`), call `evolve_tpe_suggest(run_id=\"{run_id}\", ...)` (or `evolve_next_task(include_tpe=true)`) and pass `tpe_trial_id` back to `evolve_evaluate` to close the Bayesian loop. When `evox_needs_strategy_evolution=true`, test candidate search policies offline with `evolve_dream_replay(run_id=\"{run_id}\", policy=...)` and promote strictly superior policies with `evolve_promote_policy(run_id=\"{run_id}\", policy=...)`.\n\
             5. Edit workspace or branch-worktree files natively, then call `evolve_evaluate(run_id=\"{run_id}\", ticket_id=\"...\", candidate_paths=[...], parent_id=\"...\", secondary_parent_ids=[...], branch_index=..., hypothesis=\"...\", paradigm=\"...\", search_mode=\"...\")`. If queued with `job_id`, poll `evolve_eval_poll` (or SEP-2663 `tasks/get`). On stagnation, call `evolve_handoff_brief(run_id=\"{run_id}\")` and fork into a fresh context.",
                get("goal").unwrap_or("maximize primary score without regressions")
            ),
        ),
        "evolve_postmortem" => (
            "Failure, dead-end & bottleneck postmortem",
            format!(
                "Perform a root-cause postmortem on run `{run_id}` (focus candidate `{}`).\n\n\
             1. **Diagnose**: Read `evolve://runs/{run_id}/summary`, call `evolve_next_task(run_id=\"{run_id}\")` to inspect `recent_failures` (including rejected regressions) and `dead_ends`, and call `evolve_search_archive(run_id=\"{run_id}\", status=\"failed\", limit=5)`.\n\
             2. Read `evolve://runs/{run_id}/programs/{}/diff`, `/profile`, `/log`, and `/artifacts` (and `evolve://docs/evaluator-contract` if sandbox or telemetry format looks wrong).\n\
             3. Classify root cause: syntax/block violation, literal-only pivot rejection, oracle mismatch, timeout, compile/load bloat, or regression.\n\
             4. Record refuted hypotheses with `evolve_record_insight(run_id=\"{run_id}\", paradigm=\"...\", status=\"refuted\", failure_reason=\"...\")`.\n\
             5. Propose 2 falsifiable edits advancing the 4-phase flow (Diagnose -> Architectural/Paradigm Search -> Specialist Merge -> Late-Stage Tune) targeting the top Amdahl bottleneck.",
                get("program_id").unwrap_or("<candidate_id>"),
                get("program_id").unwrap_or("<candidate_id>"),
            ),
        ),
        "evolve_flush_restart" => (
            "Stateless Fork-and-Flush restart",
            format!(
                "Fresh Fork-and-Flush context for run `{run_id}`. Trust only grounded run state:\n\n\
             1. Call `evolve_handoff_brief(run_id=\"{run_id}\")` (<=2.5 KB brief with `Next SearchMode`, `Amdahl Bottlenecks`, `Dead-End Ledger`, and `Pareto Specialist Pair`).\n\
             2. Call `evolve_next_task(run_id=\"{run_id}\")` (do NOT pass `include_tpe=true` during early diagnosis or architectural search).\n\
             3. Follow the 4-phase flow: Diagnose (`evolve_probe(mode=\"decompose\")`) -> Architectural/Paradigm Search (`search_mode=\"architectural_pivot\"`) -> Specialist Merge (`search_mode=\"merge_specialists\"`) -> Late-Stage Tune (`evolve_tpe_suggest` only in `local_tune`).\n\
             4. Inspect targeted `/source?lines=start-end` slices and `/artifacts` before native workspace edits.\n\
             5. Avoid refuted paradigms in `dead_ends`; on a tie with the incumbent, prefer the simpler branch."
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
