//! The 3 canonical MCP prompt templates: `/evolve_kernel`, `/diagnose_rejection`, `/audit_champion`.

use rmcp::ErrorData as McpError;
use rmcp::model::{
    GetPromptRequestParams, GetPromptResult, Prompt, PromptArgument, PromptMessage, Role,
};

fn arg(name: &str, desc: &str, required: bool) -> PromptArgument {
    PromptArgument::new(name)
        .with_description(desc)
        .with_required(required)
}

/// Returns the 3 canonical MCP prompt definitions.
#[must_use]
pub fn list_prompts() -> Vec<Prompt> {
    vec![
        Prompt::new(
            "/evolve_kernel",
            Some("Drive the 6-tool evolutionary kernel loop (profile, ideation, precheck, branch, evaluate, synthesize)."),
            Some(vec![
                arg("run_id", "Active run ID.", true),
                arg("goal", "Optimization objective or target latency.", false),
            ]),
        )
        .with_title("Evolve Kernel"),
        Prompt::new(
            "/diagnose_rejection",
            Some("Root-cause a rejected or regressed candidate via counterfactual TCI, gate margins, and ledger events."),
            Some(vec![
                arg("run_id", "Active run ID.", true),
                arg("candidate_id", "Rejected or regressed candidate ID.", true),
            ]),
        )
        .with_title("Diagnose Rejection"),
        Prompt::new(
            "/audit_champion",
            Some("Audit the promoted champion for robustness, provenance, replay integrity, and export readiness."),
            Some(vec![
                arg("run_id", "Active run ID.", true),
                arg("target_dir", "Optional export target directory.", false),
            ]),
        )
        .with_title("Audit Champion"),
    ]
}

/// Renders one of the 3 canonical prompts (accepting names with or without leading `/`).
pub fn get_prompt(params: &GetPromptRequestParams) -> Result<GetPromptResult, McpError> {
    let get = |k: &str| {
        params
            .arguments
            .as_ref()
            .and_then(|m| m.get(k))
            .and_then(|v| v.as_str())
    };
    let run_id = get("run_id").unwrap_or("<run_id>");
    let normalized = params.name.trim().trim_start_matches('/');
    let (desc, text) = match normalized {
        "evolve_kernel" => (
            "Drive the 6-tool evolutionary kernel loop",
            format!(
                "Optimize run `{run_id}` (goal: {}).\n\
                 1. Inspect `brachis://runs/{run_id}/status` and `brachis://runs/{run_id}/supernet/dag`.\n\
                 2. Run `brachis_evaluate(action=\"profile_task\", run_id=\"{run_id}\")` before mutating code.\n\
                 3. Request a ticket via `brachis_evolve(action=\"ask_ticket\", run_id=\"{run_id}\")`. If in ideation phase, call `brachis_synthesize(action=\"sketch_expand\", ...)`.\n\
                 4. Edit candidate files in an isolated branch worktree (`brachis_evolve(action=\"checkout_branch\", ...)`), run `brachis_evaluate(action=\"precheck\", ...)`, then submit via `brachis_evaluate(action=\"t2_racing\"|\"t3_full_bench\", ...)`.\n\
                 5. Compose multi-step read/search loops inside `brachis_exec` (bounded Rhai) to minimize context.",
                get("goal").unwrap_or("maximize primary score without guard regressions"),
            ),
        ),
        "diagnose_rejection" => (
            "Root-cause a rejected or regressed candidate",
            format!(
                "Diagnose candidate `{}` in run `{run_id}`.\n\
                 1. Call `brachis_diagnose(action=\"counterfactual_tci\", run_id=\"{run_id}\", candidate_id=\"{}\")` to rank hunk contributions and repair hints.\n\
                 2. Call `brachis_diagnose(action=\"gate_margins\", run_id=\"{run_id}\")` for guard tolerances, proxy mirage flags, e-detector drift, and online FDR state.\n\
                 3. Read `brachis://runs/{run_id}/events` and `brachis_diagnose(action=\"lineage_diff\", run_id=\"{run_id}\", from_id=\"<parent>\", to_id=\"{}\")`.\n\
                 4. Record refuted hypotheses with `brachis_evolve(action=\"record_insight\", ...)` before proposing the next edit.",
                get("candidate_id").unwrap_or("<candidate_id>"),
                get("candidate_id").unwrap_or("<candidate_id>"),
                get("candidate_id").unwrap_or("<candidate_id>"),
            ),
        ),
        "audit_champion" => (
            "Audit champion robustness, provenance, and export readiness",
            format!(
                "Audit the champion of run `{run_id}` (export dir: `{}`).\n\
                 1. Verify ledger hash-chain integrity with `brachis_diagnose(action=\"replay\", run_id=\"{run_id}\")`.\n\
                 2. Check `brachis_diagnose(action=\"gate_margins\", run_id=\"{run_id}\")` and `brachis://runs/{run_id}/archives/0/pareto`.\n\
                 3. Run `brachis_synthesize(action=\"cegis_verify\", run_id=\"{run_id}\")` and `brachis_evaluate(action=\"t3_full_bench\", run_id=\"{run_id}\", robust_audit=true)`.\n\
                 4. Export only after checks pass via `brachis_workspace(action=\"export_champion\", run_id=\"{run_id}\", target_dir=\"{}\")`.",
                get("target_dir").unwrap_or("<workspace_dir>"),
                get("target_dir").unwrap_or("<workspace_dir>"),
            ),
        ),
        other => {
            let hint = brachis_api::did_you_mean(
                other,
                &["evolve_kernel", "diagnose_rejection", "audit_champion"],
            )
            .map_or_else(String::new, |s| format!("; did you mean '/{s}'?"));
            return Err(McpError::invalid_params(
                format!(
                    "unknown prompt: {other}{hint} (valid: /evolve_kernel, /diagnose_rejection, /audit_champion)"
                ),
                None,
            ));
        }
    };
    Ok(
        GetPromptResult::new(vec![PromptMessage::new_text(Role::User, text)])
            .with_description(desc),
    )
}
