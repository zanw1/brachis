//! Single Source of Truth `CommandSpecRegistry` and the 6 canonical domain commands.
//!
//! All 6 commands derive `Serialize`, `Deserialize`, `JsonSchema`, and map cleanly to `clap`
//! CLI flags so MCP, CLI, and Code Mode (`ExecCommand`) share one contract without duplication.

use std::collections::BTreeMap;

use clap::{Args, ValueEnum};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::ApiError;
use crate::idempotency::canonical_json_blake3;

/// Valid action names for `brachis_workspace`.
pub const WORKSPACE_ACTIONS: &[&str] = &[
    "capabilities",
    "init",
    "status",
    "list_runs",
    "search_archive",
    "snapshot",
    "rollback",
    "export_champion",
];

/// Valid action names for `brachis_evolve`.
pub const EVOLVE_ACTIONS: &[&str] = &[
    "ask_ticket",
    "submit_ticket",
    "submit_observations",
    "freeze_proposal",
    "commit_external",
    "checkout_branch",
    "dream_replay",
    "consolidate_dream",
    "promote_policy",
    "supernet_op",
    "record_insight",
    "record_usage",
    "release_ticket",
    "handoff_brief",
];

/// Valid action names for `brachis_evaluate`.
pub const EVALUATE_ACTIONS: &[&str] = &[
    "t1_contract",
    "t2_racing",
    "t3_full_bench",
    "probe_env",
    "precheck",
    "profile_task",
    "review_measurement",
];

/// Valid action names for `brachis_synthesize`.
pub const SYNTHESIZE_ACTIONS: &[&str] = &[
    "sketch_expand",
    "eqsat_fuse",
    "cegis_verify",
    "portfolio_dispatch",
    "extract_primitives",
    "tpe_suggest",
];

/// Valid action names for `brachis_diagnose`.
pub const DIAGNOSE_ACTIONS: &[&str] = &[
    "counterfactual_tci",
    "gate_margins",
    "lineage_diff",
    "recovery_state",
    "receipt",
    "events_since",
    "replay",
];

/// All 6 canonical MCP tool / domain command names.
pub const DOMAIN_TOOL_NAMES: &[&str] = &[
    "brachis_workspace",
    "brachis_evolve",
    "brachis_evaluate",
    "brachis_synthesize",
    "brachis_diagnose",
    "brachis_exec",
];

/// Parses a JSON object string for `clap` `--params` / `--vars` flags.
pub fn parse_json_object_arg(raw: &str) -> Result<BTreeMap<String, Value>, String> {
    let value: Value = serde_json::from_str(raw).map_err(|e| format!("invalid JSON: {e}"))?;
    match value {
        Value::Object(map) => Ok(map.into_iter().collect()),
        _ => Err("expected a JSON object".to_owned()),
    }
}

/// Generates a compact JSON Schema object for any `JsonSchema` command type.
#[must_use]
pub fn json_schema_map<T: JsonSchema>() -> Map<String, Value> {
    match serde_json::to_value(schemars::schema_for!(T)) {
        Ok(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

/// Action selector for [`WorkspaceCommand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceAction {
    Capabilities,
    #[serde(alias = "run_init")]
    Init,
    Status,
    ListRuns,
    SearchArchive,
    Snapshot,
    Rollback,
    ExportChampion,
}

impl WorkspaceAction {
    /// Returns the canonical `snake_case` action identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Capabilities => "capabilities",
            Self::Init => "init",
            Self::Status => "status",
            Self::ListRuns => "list_runs",
            Self::SearchArchive => "search_archive",
            Self::Snapshot => "snapshot",
            Self::Rollback => "rollback",
            Self::ExportChampion => "export_champion",
        }
    }
}

/// Workspace lifecycle, status, archive search, snapshot/rollback, and champion export command.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, Args)]
pub struct WorkspaceCommand {
    /// Action to perform.
    #[arg(long, value_enum)]
    pub action: WorkspaceAction,
    /// Target run identifier (optional for `capabilities`, `list_runs`, `init`).
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Workspace directory path (used by `init`, `export_champion`).
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_dir: Option<String>,
    /// Snapshot identifier (used by `rollback`).
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<String>,
    /// Preview the normalized request without mutating run state.
    #[arg(long, default_value_t = false)]
    #[serde(default)]
    pub dry_run: bool,
    /// Action-specific JSON fields (for example `preset`, `limit`, `export_mode`, `query`).
    #[arg(long, default_value = "{}", value_parser = parse_json_object_arg)]
    #[serde(default, flatten)]
    pub params: BTreeMap<String, Value>,
}

/// Action selector for [`EvolveCommand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum EvolveAction {
    #[serde(alias = "next_task")]
    AskTicket,
    #[serde(alias = "evaluate")]
    SubmitTicket,
    SubmitObservations,
    FreezeProposal,
    #[serde(alias = "commit_external_result")]
    CommitExternal,
    CheckoutBranch,
    DreamReplay,
    ConsolidateDream,
    PromotePolicy,
    #[serde(alias = "supernet")]
    SupernetOp,
    RecordInsight,
    RecordUsage,
    ReleaseTicket,
    HandoffBrief,
}

impl EvolveAction {
    /// Returns the canonical `snake_case` action identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AskTicket => "ask_ticket",
            Self::SubmitTicket => "submit_ticket",
            Self::SubmitObservations => "submit_observations",
            Self::FreezeProposal => "freeze_proposal",
            Self::CommitExternal => "commit_external",
            Self::CheckoutBranch => "checkout_branch",
            Self::DreamReplay => "dream_replay",
            Self::ConsolidateDream => "consolidate_dream",
            Self::PromotePolicy => "promote_policy",
            Self::SupernetOp => "supernet_op",
            Self::RecordInsight => "record_insight",
            Self::RecordUsage => "record_usage",
            Self::ReleaseTicket => "release_ticket",
            Self::HandoffBrief => "handoff_brief",
        }
    }
}

/// Evolution scheduling, ticket submission, branching, replay, supernet, and ledger command.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, Args)]
pub struct EvolveCommand {
    /// Action to perform.
    #[arg(long, value_enum)]
    pub action: EvolveAction,
    /// Target run identifier.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Active task ticket identifier.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    /// Preview without mutating state or burning budget.
    #[arg(long, default_value_t = false)]
    #[serde(default)]
    pub dry_run: bool,
    /// Action-specific JSON fields (for example `candidate_paths`, `branch_index`, `policy`, `payload`).
    #[arg(long, default_value = "{}", value_parser = parse_json_object_arg)]
    #[serde(default, flatten)]
    pub params: BTreeMap<String, Value>,
}

/// Action selector for [`EvaluateCommand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum EvaluateAction {
    #[serde(alias = "t1", alias = "fast", alias = "smoke")]
    T1Contract,
    #[serde(alias = "t2", alias = "racing", alias = "medium")]
    T2Racing,
    #[serde(alias = "t3", alias = "full", alias = "holdout")]
    T3FullBench,
    #[serde(alias = "probe")]
    ProbeEnv,
    Precheck,
    ProfileTask,
    ReviewMeasurement,
}

impl EvaluateAction {
    /// Returns the canonical `snake_case` action identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::T1Contract => "t1_contract",
            Self::T2Racing => "t2_racing",
            Self::T3FullBench => "t3_full_bench",
            Self::ProbeEnv => "probe_env",
            Self::Precheck => "precheck",
            Self::ProfileTask => "profile_task",
            Self::ReviewMeasurement => "review_measurement",
        }
    }
}

/// Evaluation pipeline, async job polling, precheck, probe, profiling, and robustness audit command.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, Args)]
pub struct EvaluateCommand {
    /// Evaluation action to perform.
    #[arg(long, value_enum)]
    pub action: EvaluateAction,
    /// Target run identifier.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Run evaluation asynchronously and return a pollable job ID.
    #[arg(long, default_value_t = false)]
    #[serde(default)]
    pub async_mode: bool,
    /// Poll or cancel an existing async `job_id` instead of starting a new evaluation.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poll_job: Option<String>,
    /// Run the built-in 5-check anti-reward-hacking robustness audit on evaluation output.
    #[arg(long, default_value_t = false)]
    #[serde(default)]
    pub robust_audit: bool,
    /// Preview the normalized evaluation plan without executing evaluators.
    #[arg(long, default_value_t = false)]
    #[serde(default)]
    pub dry_run: bool,
    /// Action-specific JSON fields (for example `candidate_paths`, `ticket_id`, `change_manifest`, `cancel`).
    #[arg(long, default_value = "{}", value_parser = parse_json_object_arg)]
    #[serde(default, flatten)]
    pub params: BTreeMap<String, Value>,
}

/// Action selector for [`SynthesizeCommand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum SynthesizeAction {
    #[serde(alias = "submit_observations", alias = "sketch")]
    SketchExpand,
    #[serde(alias = "eqsat_optimize", alias = "eqsat")]
    EqsatFuse,
    #[serde(alias = "adversarial_cegis", alias = "cegis")]
    CegisVerify,
    PortfolioDispatch,
    ExtractPrimitives,
    TpeSuggest,
}

impl SynthesizeAction {
    /// Returns the canonical `snake_case` action identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SketchExpand => "sketch_expand",
            Self::EqsatFuse => "eqsat_fuse",
            Self::CegisVerify => "cegis_verify",
            Self::PortfolioDispatch => "portfolio_dispatch",
            Self::ExtractPrimitives => "extract_primitives",
            Self::TpeSuggest => "tpe_suggest",
        }
    }
}

/// Program synthesis, eqsat fusion, CEGIS verification, portfolio dispatch, and TPE command.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, Args)]
pub struct SynthesizeCommand {
    /// Synthesis action to perform.
    #[arg(long, value_enum)]
    pub action: SynthesizeAction,
    /// Target run identifier (required for run-scoped synthesis actions).
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Preview without writing branch files or mutating archives.
    #[arg(long, default_value_t = false)]
    #[serde(default)]
    pub dry_run: bool,
    /// Action-specific JSON fields (for example `expr`, `source_path`, `function_name`, `observations`).
    #[arg(long, default_value = "{}", value_parser = parse_json_object_arg)]
    #[serde(default, flatten)]
    pub params: BTreeMap<String, Value>,
}

/// Action selector for [`DiagnoseCommand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum DiagnoseAction {
    #[serde(alias = "tci")]
    CounterfactualTci,
    GateMargins,
    LineageDiff,
    RecoveryState,
    #[serde(alias = "get_receipt")]
    Receipt,
    EventsSince,
    Replay,
}

impl DiagnoseAction {
    /// Returns the canonical `snake_case` action identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CounterfactualTci => "counterfactual_tci",
            Self::GateMargins => "gate_margins",
            Self::LineageDiff => "lineage_diff",
            Self::RecoveryState => "recovery_state",
            Self::Receipt => "receipt",
            Self::EventsSince => "events_since",
            Self::Replay => "replay",
        }
    }
}

/// Read-only diagnostics, gate margin inspection, lineage diffs, receipts, events, and replay command.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, Args)]
pub struct DiagnoseCommand {
    /// Diagnostic action to perform.
    #[arg(long, value_enum)]
    pub action: DiagnoseAction,
    /// Target run identifier.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Candidate identifier (used by `counterfactual_tci` and `lineage_diff`).
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
    /// Optional dry-run flag for consistent command contract.
    #[arg(long, default_value_t = false)]
    #[serde(default)]
    pub dry_run: bool,
    /// Action-specific JSON fields (for example `from_id`, `to_id`, `request_id`, `after_event_seq`).
    #[arg(long, default_value = "{}", value_parser = parse_json_object_arg)]
    #[serde(default, flatten)]
    pub params: BTreeMap<String, Value>,
}

/// Code Mode script runner command invoking `BrachisService` via the pluggable `ExecRuntime`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, Args)]
pub struct ExecCommand {
    /// Script runtime language (defaults to `"rhai"`, or inferred from `action` alias).
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Optional alias for `language` (`"python"`, `"monty"`, or `"rhai"`).
    #[arg(long, hide = true)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    /// Bounded script source calling `workspace/evolve/evaluate/synthesize/diagnose/read_resource`.
    #[arg(long)]
    pub script: String,
    /// JSON object bound to `vars` inside the script.
    #[arg(long, default_value = "{}", value_parser = parse_json_object_arg)]
    #[serde(default)]
    pub vars: BTreeMap<String, Value>,
    /// Optional override for maximum VM operations.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_operations: Option<u64>,
    /// Optional override for maximum host service calls.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_host_calls: Option<usize>,
    /// Expose `dry_run = true` and prevent mutating host calls inside the script.
    #[arg(long, default_value_t = false)]
    #[serde(default)]
    pub dry_run: bool,
}

/// Authoritative metadata record for one domain command in [`CommandSpecRegistry`].
#[derive(Debug, Clone, Serialize)]
pub struct CommandSpec {
    pub name: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub actions: &'static [&'static str],
    pub read_only: bool,
    pub destructive: bool,
    pub idempotent: bool,
    pub input_schema: Map<String, Value>,
}

/// Single Source of Truth registry of the 6 canonical Brachis domain commands.
#[derive(Debug, Clone)]
pub struct CommandSpecRegistry {
    specs: Vec<CommandSpec>,
}

impl CommandSpecRegistry {
    /// Builds the canonical 6-command registry from live `JsonSchema` definitions.
    #[must_use]
    pub fn build() -> Self {
        Self {
            specs: vec![
                CommandSpec {
                    name: "brachis_workspace",
                    title: "Brachis Workspace",
                    description: "Workspace lifecycle: capabilities, init, status, list_runs, search_archive, snapshot, rollback, export_champion.",
                    actions: WORKSPACE_ACTIONS,
                    read_only: false,
                    destructive: false,
                    idempotent: false,
                    input_schema: json_schema_map::<WorkspaceCommand>(),
                },
                CommandSpec {
                    name: "brachis_evolve",
                    title: "Brachis Evolve",
                    description: "Evolution loop: ask_ticket, submit_ticket, submit_observations, freeze_proposal, commit_external, checkout_branch, dream_replay, consolidate_dream, promote_policy, supernet_op, record_insight, record_usage, release_ticket, handoff_brief.",
                    actions: EVOLVE_ACTIONS,
                    read_only: false,
                    destructive: false,
                    idempotent: false,
                    input_schema: json_schema_map::<EvolveCommand>(),
                },
                CommandSpec {
                    name: "brachis_evaluate",
                    title: "Brachis Evaluate",
                    description: "Evaluation & profiling: t1_contract, t2_racing, t3_full_bench, probe_env, precheck, profile_task, review_measurement (supports async_mode, poll_job, robust_audit).",
                    actions: EVALUATE_ACTIONS,
                    read_only: false,
                    destructive: false,
                    idempotent: false,
                    input_schema: json_schema_map::<EvaluateCommand>(),
                },
                CommandSpec {
                    name: "brachis_synthesize",
                    title: "Brachis Synthesize",
                    description: "Synthesis & tuning: sketch_expand, eqsat_fuse, cegis_verify, portfolio_dispatch, extract_primitives, tpe_suggest.",
                    actions: SYNTHESIZE_ACTIONS,
                    read_only: false,
                    destructive: false,
                    idempotent: false,
                    input_schema: json_schema_map::<SynthesizeCommand>(),
                },
                CommandSpec {
                    name: "brachis_diagnose",
                    title: "Brachis Diagnose",
                    description: "Read-only diagnostics: counterfactual_tci, gate_margins, lineage_diff, recovery_state, receipt, events_since, replay.",
                    actions: DIAGNOSE_ACTIONS,
                    read_only: true,
                    destructive: false,
                    idempotent: true,
                    input_schema: json_schema_map::<DiagnoseCommand>(),
                },
                CommandSpec {
                    name: "brachis_exec",
                    title: "Brachis Exec",
                    description: "Bounded Code Mode runner (python/monty sandbox or rhai) composing workspace/evolve/evaluate/synthesize/diagnose and read_resource calls.",
                    actions: &["python", "monty", "rhai"],
                    read_only: false,
                    destructive: false,
                    idempotent: false,
                    input_schema: json_schema_map::<ExecCommand>(),
                },
            ],
        }
    }

    /// Returns all 6 registered command specifications.
    #[must_use]
    pub fn all(&self) -> &[CommandSpec] {
        &self.specs
    }

    /// Looks up a command specification by exact name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&CommandSpec> {
        self.specs.iter().find(|spec| spec.name == name)
    }

    /// Computes `(tool_count, sorted_tool_names, blake3_schema_digest)` across the registry.
    #[must_use]
    pub fn fingerprint(&self) -> (usize, Vec<String>, String) {
        let mut names: Vec<String> = self.specs.iter().map(|s| s.name.to_owned()).collect();
        names.sort();
        let entries: Vec<Value> = self
            .specs
            .iter()
            .map(|s| {
                serde_json::json!({
                    "name": s.name,
                    "actions": s.actions,
                    "input_schema": s.input_schema,
                })
            })
            .collect();
        (
            self.specs.len(),
            names,
            canonical_json_blake3(&Value::Array(entries)),
        )
    }

    /// Validates a command name and returns an actionable typo hint on mismatch.
    pub fn resolve_name<'a>(&self, raw: &str) -> Result<&'a str, ApiError> {
        let trimmed = raw.trim().to_ascii_lowercase().replace('-', "_");
        let normalized = trimmed
            .strip_prefix("evolve_")
            .map_or_else(|| trimmed.clone(), |rest| format!("brachis_{rest}"));
        if let Some(spec) = self.specs.iter().find(|s| s.name == normalized) {
            return Ok(spec.name);
        }
        Err(ApiError::unknown_value("command", raw, DOMAIN_TOOL_NAMES))
    }

    /// Returns a compact per-action parameter schema map for all 6 domain commands.
    #[must_use]
    pub fn all_action_schemas(&self) -> Value {
        let mut tools = Map::new();
        for spec in &self.specs {
            let mut actions = Map::new();
            for &action in spec.actions {
                if let Some(schema) = self.action_schema(spec.name, action) {
                    actions.insert(action.to_owned(), schema);
                }
            }
            tools.insert(
                spec.name.to_owned(),
                serde_json::json!({
                    "title": spec.title,
                    "description": spec.description,
                    "read_only": spec.read_only,
                    "actions": actions,
                }),
            );
        }
        serde_json::json!({
            "schema_note": "Read brachis://tools/{tool}/{action}/schema for single-action schemas.",
            "tools": tools,
        })
    }

    /// Returns required and optional parameter names for one `(tool, action)` pair.
    #[must_use]
    pub fn action_schema(&self, tool_name: &str, action: &str) -> Option<Value> {
        let spec = self.get(tool_name)?;
        if !spec.actions.contains(&action) {
            return None;
        }
        let (required, optional, notes): (&[&str], &[&str], &str) = match (tool_name, action) {
            ("brachis_workspace", "capabilities") => (
                &[],
                &[
                    "min_contract_version",
                    "required_capabilities",
                    "required_optimizers",
                    "fail_on_incompatible",
                ],
                "Build provenance & capability negotiation.",
            ),
            ("brachis_workspace", "init") => (
                &["workspace_dir (or config_path)"],
                &[
                    "run_name",
                    "preset",
                    "config_path",
                    "evaluator_path",
                    "candidate_paths",
                    "initial_program_path",
                    "sandbox_mode",
                    "evaluate_seed",
                    "seed_metrics",
                    "max_iterations",
                    "num_islands",
                    "guard_metrics",
                    "execution_mode",
                    "if_exists",
                ],
                "Derives workspace_dir from config_path parent when omitted.",
            ),
            ("brachis_workspace", "status") => (
                &["run_id"],
                &[],
                "Compact run progress, best candidate, and gate summary.",
            ),
            ("brachis_workspace", "list_runs") => (&[], &[], "List active and persisted runs."),
            ("brachis_workspace", "search_archive") => (
                &["run_id"],
                &["status", "island_id", "limit", "offset", "order_by"],
                "Paginated archive metadata search.",
            ),
            ("brachis_workspace", "snapshot") => (
                &["run_id"],
                &[],
                "Persist BLAKE3-checksummed metadata snapshot.",
            ),
            ("brachis_workspace", "rollback") => (
                &["run_id", "snapshot_id"],
                &["include_payload"],
                "Atomically restore full SQLite + governor state from snapshot. Returns compact summary (<2 KB) by default; pass include_payload=true for raw blob.",
            ),
            ("brachis_workspace", "export_champion") => (
                &["run_id"],
                &[
                    "target_dir",
                    "export_mode",
                    "delete_stale",
                    "external_artifact_dir",
                ],
                "Export verified champion files or cleanroom_spec.",
            ),
            ("brachis_evolve", "ask_ticket") => (
                &["run_id"],
                &[
                    "island_id",
                    "include_tpe",
                    "detail",
                    "client_id",
                    "lease_epoch",
                    "request_id",
                ],
                "Issue next tracked ticket (phase=ideation or implementation).",
            ),
            ("brachis_evolve", "submit_ticket") => (
                &["run_id", "candidate_paths", "hypothesis"],
                &[
                    "ticket_id",
                    "branch_index",
                    "parent_id",
                    "secondary_parent_ids",
                    "tier",
                    "change_manifest",
                    "semantic_delta",
                    "tpe_trial_id",
                    "executed_operator",
                    "async_mode",
                ],
                "Evaluate & commit candidate; use submit_observations for observations.",
            ),
            ("brachis_evolve", "submit_observations") => (
                &["run_id", "observations"],
                &[
                    "max_sketches",
                    "client_id",
                    "lease_epoch",
                    "observations[].{id, statement, algebraic_basis}",
                ],
                "Submit >=3 distinct first-order observations to unlock ideation. Each observation object uses {statement (required), id (optional), algebraic_basis (optional)}.",
            ),
            ("brachis_evolve", "freeze_proposal") => (
                &["run_id", "candidate_paths"],
                &[
                    "ticket_id",
                    "branch_index",
                    "parent_id",
                    "tpe_trial_id",
                    "change_manifest",
                    "request_id",
                ],
                "Freeze immutable proposal for external evaluation.",
            ),
            ("brachis_evolve", "commit_external") => (
                &["run_id", "attempt_id", "candidate_id"],
                &[
                    "evaluation_id",
                    "paired_samples",
                    "tier",
                    "metrics",
                    "request_id",
                ],
                "Atomically settle external executor evidence.",
            ),
            ("brachis_evolve", "checkout_branch") => (
                &["run_id", "branch_index"],
                &[
                    "island_id",
                    "origin",
                    "direction_id",
                    "baseline_mode",
                    "parent_candidate_id",
                    "reset_to_base",
                ],
                "Materialize isolated per-branch worktree.",
            ),
            ("brachis_evolve", "dream_replay") => (
                &["run_id", "policy"],
                &[
                    "include_shared_pool",
                    "archive_current_trace",
                    "policy.{id?, name?, exploration_coeff?, operator_weights?, parameters?, rhai_script?}",
                ],
                "Offline 5-point beta policy replay; policy.id auto-defaults from policy.name or UUID when omitted.",
            ),
            ("brachis_evolve", "consolidate_dream") => (
                &["run_id"],
                &["force"],
                "Deferred Dream-RSI & primitive-bank consolidation.",
            ),
            ("brachis_evolve", "promote_policy") => (
                &["run_id", "policy"],
                &["force", "include_shared_pool"],
                "Promote strictly superior StrategyPolicy.",
            ),
            ("brachis_evolve", "supernet_op") => (
                &["run_id", "supernet_action (or action)"],
                &["slot", "payload", "client_id", "lease_epoch"],
                "Control True Supernet (inspect, gepa_merge, vary_candidate, etc.).",
            ),
            ("brachis_evolve", "record_insight") => (
                &["run_id"],
                &[
                    "summary",
                    "avoid_patterns",
                    "promising_patterns",
                    "paradigm",
                    "status",
                    "failure_reason",
                ],
                "Persist meta-insight or Dead-End Ledger entry.",
            ),
            ("brachis_evolve", "record_usage") => (
                &["run_id", "source"],
                &[
                    "usage_id",
                    "total_tokens",
                    "actual_cost_usd",
                    "list_cost_usd",
                    "cost_basis",
                ],
                "Idempotent resource usage recording.",
            ),
            ("brachis_evolve", "release_ticket") => (
                &["run_id", "ticket_id"],
                &["record_failure", "client_id", "lease_epoch"],
                "Release active ticket lock.",
            ),
            ("brachis_evolve", "handoff_brief") => (
                &["run_id"],
                &[],
                "Compact <=2.5 KB Fork-and-Flush handoff markdown.",
            ),
            ("brachis_evaluate", "t1_contract" | "t2_racing" | "t3_full_bench") => (
                &["run_id", "candidate_paths", "hypothesis"],
                &[
                    "ticket_id",
                    "branch_index",
                    "parent_id",
                    "tier",
                    "change_manifest",
                    "semantic_delta",
                    "is_artifact_retest",
                    "async_mode",
                    "poll_job",
                    "robust_audit",
                ],
                "Run contract, racing, or full evaluation tier.",
            ),
            ("brachis_evaluate", "probe_env") => (
                &["run_id", "mode"],
                &[
                    "target_path",
                    "compare_path",
                    "input_path",
                    "input_dir",
                    "repeats",
                    "docker_image",
                    "env",
                ],
                "Decompose, A/B bench, or record_only probe.",
            ),
            ("brachis_evaluate", "precheck") => (
                &["run_id", "candidate_paths"],
                &[
                    "branch_index",
                    "semantic_delta",
                    "change_manifest",
                    "parent_id",
                ],
                "Zero-budget static/compliance/bytecode dry-run.",
            ),
            ("brachis_evaluate", "profile_task") => (
                &["run_id"],
                &[
                    "problem_keywords",
                    "candidate_paths",
                    "incumbent_steady_ms",
                    "target_steady_ms",
                    "compile_load_ms_per_proc",
                ],
                "Profile gap ratio eta, supernet tier, and bytecode health.",
            ),
            ("brachis_evaluate", "review_measurement") => (
                &["run_id", "operation"],
                &[
                    "attempt_id",
                    "candidate_id",
                    "evaluation_id",
                    "job_id",
                    "action",
                    "client_id",
                    "reason",
                ],
                "Lease, prepare_attempt, reconcile_job, or measurement review.",
            ),
            ("brachis_synthesize", "sketch_expand") => (
                &[],
                &[
                    "run_id",
                    "observations",
                    "mode",
                    "language",
                    "bottlenecks",
                    "signals",
                    "family",
                    "assignments",
                    "max_input_scale",
                ],
                "Accepts PlanSearch observations OR Sketch-IR query (bottlenecks accepts strings or {name,pct,ms}).",
            ),
            ("brachis_synthesize", "eqsat_fuse") => (
                &["expr (or source_path + function_name)"],
                &[
                    "run_id",
                    "language",
                    "target",
                    "verify_python",
                    "positive_vars",
                    "custom_rules",
                ],
                "Bounded aegraph + egglog optimization.",
            ),
            ("brachis_synthesize", "cegis_verify") => (
                &["run_id (or lhs_expr+rhs_expr / mask_a+mask_b)"],
                &[
                    "target_path",
                    "source_path",
                    "branch_index",
                    "inputs",
                    "input_files",
                    "generator_path",
                    "complexity_fuzz",
                    "bit_width",
                ],
                "Dual-oracle CEGIS or pure-Rust oxiz QF_BV SMT check.",
            ),
            ("brachis_synthesize", "portfolio_dispatch") => (
                &["run_id"],
                &[
                    "include_archive_members",
                    "max_depth",
                    "target_lang",
                    "emit_to_branch",
                    "members",
                ],
                "Hydra/AutoFolio specialist portfolio & single-file dispatcher.",
            ),
            ("brachis_synthesize", "extract_primitives") => (
                &["run_id"],
                &[
                    "problem_keywords",
                    "max_primitives",
                    "max_blueprints",
                    "max_body_size",
                    "extra_sources",
                ],
                "MDL anti-unification & global micro-kernel KB cards.",
            ),
            ("brachis_synthesize", "tpe_suggest") => (
                &["run_id"],
                &[
                    "source_path",
                    "branch_index",
                    "candidate_id",
                    "params",
                    "algorithm",
                    "return_patched_source",
                    "apply_to_branch",
                ],
                "Hyperparameter suggestion & per-file patching. params item shape: {name, kind|type: \"int\"|\"float\"|\"categorical\", low?, high?, log_scale?, default?, choices?}.",
            ),
            ("brachis_diagnose", "counterfactual_tci") => (
                &["run_id", "candidate_id"],
                &["empirical"],
                "Per-hunk counterfactual TCI attribution & repair hints (auto-runs Tier-1 empirical hunk ablations when phi==0 and <=8 hunks unless empirical=false).",
            ),
            ("brachis_diagnose", "gate_margins") => (
                &["run_id"],
                &["cel_predicate", "limit"],
                "Soft margins, epsilon_t, recent receipts (default limit=3), drift, online FDR, optional CEL predicate.",
            ),
            ("brachis_diagnose", "lineage_diff") => (
                &["run_id", "from_id", "to_id"],
                &[],
                "Multi-file unified diff and score delta.",
            ),
            ("brachis_diagnose", "recovery_state") => (
                &["run_id"],
                &[
                    "after_event_seq",
                    "page_limit",
                    "client_id",
                    "mechanism_query",
                ],
                "Read-only paginated recovery snapshot.",
            ),
            ("brachis_diagnose", "receipt") => (
                &["run_id"],
                &["request_id", "attempt_id", "evaluation_id"],
                "Read-only committed receipt lookup.",
            ),
            ("brachis_diagnose", "events_since") => (
                &["run_id"],
                &["after_event_seq", "limit"],
                "Ordered append-only run events.",
            ),
            ("brachis_diagnose", "replay") => {
                (&["run_id"], &[], "Verify JSONL forensic ledger hash chain.")
            }
            ("brachis_exec", "python" | "monty" | "rhai") => (
                &["script"],
                &[
                    "language",
                    "vars",
                    "max_operations",
                    "max_host_calls",
                    "dry_run",
                ],
                "1-arg dict calling convention: workspace({\"action\":\"status\",\"run_id\":...}) in Monty / workspace(#{action:\"status\",run_id:...}) in Rhai. Helpers: workspace/evolve/evaluate/synthesize/diagnose/call/read_resource/log.",
            ),
            _ => return None,
        };
        Some(serde_json::json!({
            "tool": tool_name,
            "action": action,
            "required": required,
            "optional": optional,
            "notes": notes,
        }))
    }
}

impl Default for CommandSpecRegistry {
    fn default() -> Self {
        Self::build()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_exposes_exactly_six_compact_domain_commands() {
        let reg = CommandSpecRegistry::build();
        assert_eq!(reg.all().len(), 6);
        let total_bytes = serde_json::to_vec(reg.all())
            .expect("serialize specs")
            .len();
        assert!(
            total_bytes < 25_000,
            "6-command registry schema unexpectedly large: {total_bytes} bytes"
        );
        assert_eq!(
            reg.resolve_name("brachis_workspace").unwrap(),
            "brachis_workspace"
        );
        assert_eq!(
            reg.resolve_name("evolve_diagnose").unwrap(),
            "brachis_diagnose"
        );
        let err = reg.resolve_name("brachis_diagnoze").unwrap_err();
        assert_eq!(
            err.recovery_hint().and_then(|h| h.did_you_mean.as_deref()),
            Some("brachis_diagnose")
        );
    }
}
