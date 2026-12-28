//! MCP Prompt templates for Workspace-First loops, postmortems, and Fork-and-Flush restarts.

use rmcp::ErrorData as McpError;
use rmcp::model::{GetPromptRequestParams, GetPromptResult, Prompt, PromptArgument, PromptMessage, Role};

fn arg(name: &str, desc: &str, required: bool) -> PromptArgument {
    PromptArgument::new(name).with_description(desc).with_required(required)
}

/// Returns all registered MCP prompt definitions.
pub fn list_prompts() -> Vec<Prompt> {
    vec![
        Prompt::new("evolve_loop", Some("Workspace-First iterative optimization loop using compact MCP tools."), Some(vec![
            arg("run_id", "Active run ID returned by evolve_run_init.", true),
            arg("goal", "Target optimization objective or metric direction.", false),
        ])).with_title("Workspace-First Evolution Loop"),
        Prompt::new("evolve_postmortem", Some("Diagnose recent evaluation failures, bottlenecks, and stagnant islands."), Some(vec![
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
    let get = |k: &str| params.arguments.as_ref().and_then(|m| m.get(k)).and_then(|v| v.as_str());
    let run_id = get("run_id").unwrap_or("<run_id>");
    let (desc, text) = match params.name.as_str() {
        "evolve_loop" => ("Workspace-First optimization loop", format!(
            "Run a Workspace-First evolutionary optimization loop on run `{run_id}`.\nGoal: {}\n\n\
             1. Call `evolve_next_task(run_id=\"{run_id}\", include_tpe=true)` for metadata-only parent, <=2 inspirations, Top-3 hotspots, and <=5 recent failures.\n\
             2. Read slices via `evolve://runs/{run_id}/programs/<id>/source?lines=start-end` only when needed.\n\
             3. Edit workspace files directly with native editor tools.\n\
             4. Call `evolve_evaluate(run_id=\"{run_id}\", candidate_paths=[...], parent_id=\"...\", hypothesis=\"...\")`.\n\
             5. If queued with `job_id`, poll `evolve_eval_poll` (or SEP-2663 `tasks/get`).\n\
             6. On stagnation (5 non-improving steps), call `evolve_handoff_brief(run_id=\"{run_id}\")` and fork into a fresh context.",
            get("goal").unwrap_or("maximize primary score without regressions")
        )),
        "evolve_postmortem" => ("Failure & hotspot postmortem", format!(
            "Perform a root-cause postmortem on run `{run_id}` (focus candidate `{}`).\n\n\
             1. Read `evolve://runs/{run_id}/summary` for run progress and stagnation.\n\
             2. Call `evolve_search_archive(run_id=\"{run_id}\", status=\"failed\", limit=5)`.\n\
             3. Read `evolve://runs/{run_id}/programs/{}/diff`, `/profile`, and `/log`.\n\
             4. Classify failure: syntax/block violation, oracle mismatch, timeout, or regression.\n\
             5. Propose 2 falsifiable edits targeting the top bottleneck.",
            get("program_id").unwrap_or("<candidate_id>"),
            get("program_id").unwrap_or("<candidate_id>"),
        )),
        "evolve_flush_restart" => ("Stateless Fork-and-Flush restart", format!(
            "Fresh Fork-and-Flush context for run `{run_id}`. Trust only grounded run state:\n\n\
             1. Call `evolve_handoff_brief(run_id=\"{run_id}\")` (<=2 KB brief).\n\
             2. Read `evolve://runs/{run_id}/summary` if needed.\n\
             3. Call `evolve_next_task(run_id=\"{run_id}\", include_tpe=true)`.\n\
             4. Inspect targeted source line slices before native workspace edits.\n\
             5. On a tie with the incumbent, prefer the simpler branch."
        )),
        other => return Err(McpError::invalid_params(format!("unknown prompt: {other}"), None)),
    };
    Ok(GetPromptResult::new(vec![PromptMessage::new_text(Role::User, text)]).with_description(desc))
}
