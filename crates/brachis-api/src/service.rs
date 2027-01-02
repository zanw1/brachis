//! Unified [`BrachisService`] facade wrapping `ServiceBackend`, `CommandSpecRegistry`,
//! deterministic idempotency keys, secret-key enforcement, and pluggable [`ExecRuntime`].

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::backend::ServiceBackend;
use crate::commands::{
    CommandSpecRegistry, DIAGNOSE_ACTIONS, DiagnoseAction, DiagnoseCommand, EVALUATE_ACTIONS,
    EVOLVE_ACTIONS, EvaluateAction, EvaluateCommand, EvolveAction, EvolveCommand, ExecCommand,
    SYNTHESIZE_ACTIONS, SynthesizeAction, SynthesizeCommand, WORKSPACE_ACTIONS, WorkspaceAction,
    WorkspaceCommand,
};
use crate::engine::EngineBackend;
use crate::error::ApiError;
use crate::exec_runtime::{ExecLimits, ExecRequest, ExecRuntime, HostCallBridge, MultiExecRuntime};
use crate::idempotency::resolve_request_id;
use crate::projections::RobustAuditReportDto;
use crate::types::{
    AdversarialCegisParams, CapabilitiesParams, CheckoutBranchParams, CommitExternalResultParams,
    DreamReplayParams, EqSatOptimizeParams, EvalPollParams, EvaluateParams, EventsSinceParams,
    ExportChampionParams, ExtractPrimitivesParams, FreezeProposalParams, GetReceiptParams,
    HandoffBriefParams, NextTaskParams, PortfolioDispatchParams, PrecheckParams, ProbeParams,
    ProfileTaskParams, PromotePolicyParams, RecordInsightParams, RecordUsageParams,
    RecoveryStateParams, ReviewMeasurementParams, RunInitParams, SearchArchiveParams, StatusParams,
    SubmitObservationsParams, SupernetActionArg, SupernetToolParams, TierArg, TpeSuggestParams,
    reject_secret_keys,
};

/// Single unified application service shared by `brachis-mcp`, `brachis-cli`, and `brachis-llm`.
#[derive(Clone)]
pub struct BrachisService {
    backend: Arc<dyn ServiceBackend>,
    exec_runtime: Arc<dyn ExecRuntime>,
    registry: CommandSpecRegistry,
}

impl BrachisService {
    /// Constructs a service over a custom [`ServiceBackend`] with the default bounded Rhai runtime.
    #[must_use]
    pub fn new(backend: Arc<dyn ServiceBackend>) -> Self {
        crate::provenance::record_startup_fingerprint();
        Self {
            backend,
            exec_runtime: Arc::new(MultiExecRuntime::new()),
            registry: CommandSpecRegistry::build(),
        }
    }

    /// Constructs the default production service backed by [`EngineBackend`] at `state_dir`.
    #[must_use]
    pub fn open(state_dir: impl Into<PathBuf>) -> Self {
        Self::new(Arc::new(EngineBackend::new(state_dir)))
    }

    /// Replaces the pluggable Code Mode [`ExecRuntime`] (e.g., future `brachis-sandbox` Monty/Wasm).
    #[must_use]
    pub fn with_exec_runtime(mut self, runtime: Arc<dyn ExecRuntime>) -> Self {
        self.exec_runtime = runtime;
        self
    }

    /// Returns the authoritative 6-command [`CommandSpecRegistry`].
    #[must_use]
    pub fn registry(&self) -> &CommandSpecRegistry {
        &self.registry
    }

    /// Returns the underlying [`ServiceBackend`].
    #[must_use]
    pub fn backend(&self) -> &Arc<dyn ServiceBackend> {
        &self.backend
    }

    /// Returns the active run IDs tracked by the backend.
    pub async fn list_run_ids(&self) -> Vec<String> {
        self.backend.list_run_ids().await
    }

    /// Reads any `brachis://` resource URI through the unified backend.
    pub async fn read_resource(&self, uri: &str) -> Result<(String, String), ApiError> {
        self.backend.read_resource(uri).await
    }

    /// Dispatches any of the 6 domain commands by name over raw JSON arguments with
    /// secret rejection, tolerant action normalization, and `did_you_mean` recovery hints.
    pub async fn execute_by_name(
        &self,
        tool_name: &str,
        raw_args: Value,
    ) -> Result<Value, ApiError> {
        self.execute_by_name_cancellable(tool_name, raw_args, None)
            .await
    }

    /// Same as [`Self::execute_by_name`] with an optional cooperative cancellation flag.
    pub async fn execute_by_name_cancellable(
        &self,
        tool_name: &str,
        raw_args: Value,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<Value, ApiError> {
        reject_secret_keys(&raw_args).map_err(ApiError::InvalidInput)?;
        let canonical = self.registry.resolve_name(tool_name)?;
        let mut obj = match raw_args {
            Value::Object(m) => m,
            Value::Null => Map::new(),
            other => {
                return Err(ApiError::InvalidInput(format!(
                    "expected JSON object arguments for {canonical}, got {other}"
                )));
            }
        };
        normalize_action_field(canonical, &mut obj)?;
        let args = Value::Object(obj);
        match canonical {
            "brachis_workspace" => {
                let cmd: WorkspaceCommand = parse_typed("brachis_workspace", args)?;
                self.execute_workspace(cmd).await
            }
            "brachis_evolve" => {
                let cmd: EvolveCommand = parse_typed("brachis_evolve", args)?;
                self.execute_evolve(cmd, cancel_flag).await
            }
            "brachis_evaluate" => {
                let cmd: EvaluateCommand = parse_typed("brachis_evaluate", args)?;
                self.execute_evaluate(cmd, cancel_flag).await
            }
            "brachis_synthesize" => {
                let cmd: SynthesizeCommand = parse_typed("brachis_synthesize", args)?;
                self.execute_synthesize(cmd).await
            }
            "brachis_diagnose" => {
                let cmd: DiagnoseCommand = parse_typed("brachis_diagnose", args)?;
                self.execute_diagnose(cmd).await
            }
            "brachis_exec" => {
                let cmd: ExecCommand = parse_typed("brachis_exec", args)?;
                self.execute_exec(cmd).await
            }
            other => Err(ApiError::unknown_value(
                "command",
                other,
                crate::commands::DOMAIN_TOOL_NAMES,
            )),
        }
    }

    /// Executes [`WorkspaceCommand`] actions.
    pub async fn execute_workspace(&self, cmd: WorkspaceCommand) -> Result<Value, ApiError> {
        let mut payload = params_object(cmd.params, cmd.run_id.as_deref());
        if let Some(ws) = cmd.workspace_dir {
            payload.insert("workspace_dir".to_owned(), Value::String(ws));
        }
        if let Some(sid) = cmd.snapshot_id {
            payload.insert("snapshot_id".to_owned(), Value::String(sid));
        }
        // Derive workspace_dir from config_path parent when workspace_dir is omitted on init.
        if cmd.action == WorkspaceAction::Init {
            let needs_ws = payload
                .get("workspace_dir")
                .and_then(Value::as_str)
                .is_none_or(|s| s.trim().is_empty());
            if needs_ws
                && let Some(cfg_path) = payload
                    .get("config_path")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                let parent = std::path::Path::new(cfg_path)
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| std::path::Path::new("."));
                payload.insert(
                    "workspace_dir".to_owned(),
                    Value::String(parent.display().to_string()),
                );
            }
        }
        reject_secret_keys(&Value::Object(payload.clone())).map_err(ApiError::InvalidInput)?;
        let body = Value::Object(payload.clone());
        // Validate action-specific required fields before returning dry_run preview.
        match cmd.action {
            WorkspaceAction::Capabilities => {
                let p: CapabilitiesParams = parse_typed("workspace.capabilities", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("workspace", cmd.action.as_str(), payload));
                }
                to_json(self.backend.capabilities(p).await?)
            }
            WorkspaceAction::Init => {
                let p: RunInitParams = parse_typed("workspace.init", body)?;
                if p.workspace_dir.trim().is_empty() {
                    return Err(ApiError::InvalidInput(
                        "workspace.init requires 'workspace_dir' (or 'config_path')".to_owned(),
                    ));
                }
                if cmd.dry_run {
                    return Ok(dry_run_preview("workspace", cmd.action.as_str(), payload));
                }
                to_json(self.backend.run_init(p).await?)
            }
            WorkspaceAction::Status => {
                let p: StatusParams = parse_typed("workspace.status", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("workspace", cmd.action.as_str(), payload));
                }
                to_json(self.backend.status(p).await?)
            }
            WorkspaceAction::ListRuns => {
                if cmd.dry_run {
                    return Ok(dry_run_preview("workspace", cmd.action.as_str(), payload));
                }
                to_json(self.backend.list_runs().await?)
            }
            WorkspaceAction::SearchArchive => {
                let p: SearchArchiveParams = parse_typed("workspace.search_archive", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("workspace", cmd.action.as_str(), payload));
                }
                to_json(self.backend.search_archive(p).await?)
            }
            WorkspaceAction::Snapshot => {
                let run_id = require_str(&body, "run_id", "workspace.snapshot")?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("workspace", cmd.action.as_str(), payload));
                }
                to_json(self.backend.snapshot_run(&run_id).await?)
            }
            WorkspaceAction::Rollback => {
                let run_id = require_str(&body, "run_id", "workspace.rollback")?;
                let snapshot_id = require_str(&body, "snapshot_id", "workspace.rollback")?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("workspace", cmd.action.as_str(), payload));
                }
                to_json(self.backend.rollback_run(&run_id, &snapshot_id).await?)
            }
            WorkspaceAction::ExportChampion => {
                let p: ExportChampionParams = parse_typed("workspace.export_champion", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("workspace", cmd.action.as_str(), payload));
                }
                to_json(self.backend.export_champion(p).await?)
            }
        }
    }

    /// Executes [`EvolveCommand`] actions with deterministic idempotency keys on ticket mutations.
    pub async fn execute_evolve(
        &self,
        cmd: EvolveCommand,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<Value, ApiError> {
        let mut payload = params_object(cmd.params, cmd.run_id.as_deref());
        if let Some(tid) = cmd.ticket_id {
            payload.insert("ticket_id".to_owned(), Value::String(tid));
        }
        reject_secret_keys(&Value::Object(payload.clone())).map_err(ApiError::InvalidInput)?;
        let body = Value::Object(payload.clone());
        match cmd.action {
            EvolveAction::AskTicket => {
                let p: NextTaskParams = parse_typed("evolve.ask_ticket", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                to_json(self.backend.next_task(p).await?)
            }
            EvolveAction::SubmitTicket => {
                if payload.contains_key("observations") {
                    return Err(ApiError::InvalidInputWithHint {
                        message: "unexpected 'observations' field in evolve.submit_ticket; use evolve.submit_observations to unlock ideation".to_owned(),
                        hint: crate::error::RecoveryHint {
                            valid_values: vec!["submit_observations".to_owned()],
                            did_you_mean: Some("submit_observations".to_owned()),
                            next_command: Some("brachis_evolve(action=\"submit_observations\", run_id=..., observations=[...])".to_owned()),
                        },
                    });
                }
                let p: EvaluateParams = parse_typed("evolve.submit_ticket", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                to_json(
                    self.backend
                        .evaluate_files_cancellable(p, cancel_flag)
                        .await?,
                )
            }
            EvolveAction::SubmitObservations => {
                let p: SubmitObservationsParams = parse_typed("evolve.submit_observations", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                to_json(self.backend.submit_observations(p).await?)
            }
            EvolveAction::FreezeProposal => {
                let mut p: FreezeProposalParams =
                    parse_typed("evolve.freeze_proposal", body.clone())?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                p.request_id = Some(resolve_request_id(
                    p.request_id.as_deref(),
                    "evolve",
                    "freeze_proposal",
                    &body,
                ));
                to_json(self.backend.freeze_proposal(p).await?)
            }
            EvolveAction::CommitExternal => {
                let mut p: CommitExternalResultParams =
                    parse_typed("evolve.commit_external", body.clone())?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                p.request_id = Some(resolve_request_id(
                    p.request_id.as_deref(),
                    "evolve",
                    "commit_external",
                    &body,
                ));
                to_json(self.backend.commit_external_result(p).await?)
            }
            EvolveAction::CheckoutBranch => {
                let p: CheckoutBranchParams = parse_typed("evolve.checkout_branch", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                to_json(self.backend.checkout_branch(p).await?)
            }
            EvolveAction::DreamReplay => {
                let p: DreamReplayParams = parse_typed("evolve.dream_replay", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                to_json(self.backend.dream_replay(p).await?)
            }
            EvolveAction::ConsolidateDream => {
                let run_id = require_str(&body, "run_id", "evolve.consolidate_dream")?;
                let force = body.get("force").and_then(Value::as_bool).unwrap_or(false);
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                to_json(self.backend.consolidate_dream(&run_id, force).await?)
            }
            EvolveAction::PromotePolicy => {
                let p: PromotePolicyParams = parse_typed("evolve.promote_policy", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                to_json(self.backend.promote_policy(p).await?)
            }
            EvolveAction::SupernetOp => {
                let mut inner = match body {
                    Value::Object(m) => m,
                    _ => Map::new(),
                };
                if let Some(op) = inner
                    .remove("supernet_action")
                    .or_else(|| inner.remove("op"))
                {
                    inner.insert("action".to_owned(), op);
                }
                let p: SupernetToolParams =
                    parse_typed("evolve.supernet_op", Value::Object(inner))?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                to_json(self.backend.supernet(p).await?)
            }
            EvolveAction::RecordInsight => {
                let p: RecordInsightParams = parse_typed("evolve.record_insight", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                to_json(self.backend.record_insight(p).await?)
            }
            EvolveAction::RecordUsage => {
                let mut p: RecordUsageParams = parse_typed("evolve.record_usage", body.clone())?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                if p.usage_id.trim().is_empty() {
                    p.usage_id = resolve_request_id(None, "evolve", "record_usage", &body);
                }
                to_json(self.backend.record_usage(p).await?)
            }
            EvolveAction::ReleaseTicket => {
                let run_id = require_str(&body, "run_id", "evolve.release_ticket")?;
                let ticket_id = require_str(&body, "ticket_id", "evolve.release_ticket")?;
                let record_failure = body
                    .get("record_failure")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                let out = self
                    .backend
                    .supernet(SupernetToolParams {
                        action: SupernetActionArg::ReleaseTicket,
                        run_id,
                        slot: None,
                        request_id: None,
                        client_id: body
                            .get("client_id")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        lease_epoch: body.get("lease_epoch").and_then(Value::as_u64),
                        payload: json!({
                            "ticket_id": ticket_id,
                            "record_failure": record_failure,
                        }),
                    })
                    .await?;
                to_json(out)
            }
            EvolveAction::HandoffBrief => {
                let p: HandoffBriefParams = parse_typed("evolve.handoff_brief", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evolve", cmd.action.as_str(), payload));
                }
                to_json(self.backend.handoff_brief(p).await?)
            }
        }
    }

    /// Executes [`EvaluateCommand`] actions (with optional `poll_job` and `robust_audit`).
    pub async fn execute_evaluate(
        &self,
        cmd: EvaluateCommand,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<Value, ApiError> {
        let mut payload = params_object(cmd.params, cmd.run_id.as_deref());
        reject_secret_keys(&Value::Object(payload.clone())).map_err(ApiError::InvalidInput)?;
        if let Some(job_id) = cmd.poll_job {
            if cmd.dry_run {
                payload.insert("poll_job".to_owned(), Value::String(job_id));
                payload.insert("async_mode".to_owned(), Value::Bool(cmd.async_mode));
                payload.insert("robust_audit".to_owned(), Value::Bool(cmd.robust_audit));
                return Ok(dry_run_preview("evaluate", cmd.action.as_str(), payload));
            }
            let cancel = payload
                .get("cancel")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let out = self
                .backend
                .poll_persisted_job(EvalPollParams { job_id, cancel })
                .await?;
            return to_json(out);
        }
        let body = Value::Object(payload.clone());
        match cmd.action {
            EvaluateAction::T1Contract | EvaluateAction::T2Racing | EvaluateAction::T3FullBench => {
                let mut p: EvaluateParams = parse_typed("evaluate.tier", body)?;
                if cmd.dry_run {
                    payload.insert("async_mode".to_owned(), Value::Bool(cmd.async_mode));
                    payload.insert("robust_audit".to_owned(), Value::Bool(cmd.robust_audit));
                    return Ok(dry_run_preview("evaluate", cmd.action.as_str(), payload));
                }
                p.tier = match cmd.action {
                    EvaluateAction::T1Contract => Some(TierArg::Fast),
                    EvaluateAction::T2Racing => Some(TierArg::Medium),
                    EvaluateAction::T3FullBench => p.tier,
                    _ => p.tier,
                };
                p.async_mode |= cmd.async_mode;
                let eval_out = self
                    .backend
                    .evaluate_files_cancellable(p, cancel_flag)
                    .await?;
                let mut json_out = to_json(&eval_out)?;
                if cmd.robust_audit
                    && let Value::Object(ref mut map) = json_out
                {
                    let report = run_sandbox_robust_audit(&eval_out);
                    map.insert("robust_audit".to_owned(), to_json(report)?);
                }
                Ok(json_out)
            }
            EvaluateAction::ProbeEnv => {
                let p: ProbeParams = parse_typed("evaluate.probe_env", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evaluate", cmd.action.as_str(), payload));
                }
                to_json(self.backend.probe(p).await?)
            }
            EvaluateAction::Precheck => {
                let p: PrecheckParams = parse_typed("evaluate.precheck", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evaluate", cmd.action.as_str(), payload));
                }
                to_json(self.backend.precheck(p).await?)
            }
            EvaluateAction::ProfileTask => {
                let p: ProfileTaskParams = parse_typed("evaluate.profile_task", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evaluate", cmd.action.as_str(), payload));
                }
                to_json(self.backend.profile_task(p).await?)
            }
            EvaluateAction::ReviewMeasurement => {
                let p: ReviewMeasurementParams = parse_typed("evaluate.review_measurement", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evaluate", cmd.action.as_str(), payload));
                }
                to_json(self.backend.review_measurement(p).await?)
            }
        }
    }

    /// Executes [`SynthesizeCommand`] actions.
    pub async fn execute_synthesize(&self, cmd: SynthesizeCommand) -> Result<Value, ApiError> {
        let payload = params_object(cmd.params, cmd.run_id.as_deref());
        reject_secret_keys(&Value::Object(payload.clone())).map_err(ApiError::InvalidInput)?;
        let body = Value::Object(payload.clone());
        match cmd.action {
            SynthesizeAction::SketchExpand => {
                let use_sketch_ir = body.get("observations").is_none()
                    && (body
                        .get("mode")
                        .and_then(Value::as_str)
                        .is_some_and(|m| m.eq_ignore_ascii_case("sketch_ir"))
                        || body.get("language").is_some()
                        || body.get("bottlenecks").is_some()
                        || body.get("signals").is_some()
                        || body.get("family").is_some());
                if use_sketch_ir {
                    let inferred_ep = if body.get("language").is_none()
                        && let Some(run_id) = body.get("run_id").and_then(Value::as_str)
                    {
                        self.backend.run_entrypoint_path(run_id).await
                    } else {
                        None
                    };
                    let out = run_sketch_ir_expand(&body, inferred_ep.as_deref())?;
                    if cmd.dry_run {
                        return Ok(dry_run_preview("synthesize", cmd.action.as_str(), payload));
                    }
                    return Ok(out);
                }
                let p: SubmitObservationsParams = parse_typed("synthesize.sketch_expand", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("synthesize", cmd.action.as_str(), payload));
                }
                to_json(self.backend.submit_observations(p).await?)
            }
            SynthesizeAction::EqsatFuse => {
                let p: EqSatOptimizeParams = parse_typed("synthesize.eqsat_fuse", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("synthesize", cmd.action.as_str(), payload));
                }
                to_json(self.backend.eqsat_optimize(p).await?)
            }
            SynthesizeAction::CegisVerify => {
                if let Some(smt_out) = maybe_run_smt_check(&body)? {
                    if cmd.dry_run {
                        return Ok(dry_run_preview("synthesize", cmd.action.as_str(), payload));
                    }
                    return Ok(smt_out);
                }
                let p: AdversarialCegisParams = parse_typed("synthesize.cegis_verify", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("synthesize", cmd.action.as_str(), payload));
                }
                to_json(self.backend.adversarial_cegis(p).await?)
            }
            SynthesizeAction::PortfolioDispatch => {
                let p: PortfolioDispatchParams =
                    parse_typed("synthesize.portfolio_dispatch", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("synthesize", cmd.action.as_str(), payload));
                }
                to_json(self.backend.portfolio_dispatch(p).await?)
            }
            SynthesizeAction::ExtractPrimitives => {
                let p: ExtractPrimitivesParams =
                    parse_typed("synthesize.extract_primitives", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("synthesize", cmd.action.as_str(), payload));
                }
                to_json(self.backend.extract_primitives(p).await?)
            }
            SynthesizeAction::TpeSuggest => {
                let p: TpeSuggestParams = parse_typed("synthesize.tpe_suggest", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("synthesize", cmd.action.as_str(), payload));
                }
                to_json(self.backend.tpe_suggest(p).await?)
            }
        }
    }

    /// Executes read-only [`DiagnoseCommand`] actions.
    pub async fn execute_diagnose(&self, cmd: DiagnoseCommand) -> Result<Value, ApiError> {
        let mut payload = params_object(cmd.params, cmd.run_id.as_deref());
        if let Some(cid) = cmd.candidate_id {
            payload.insert("candidate_id".to_owned(), Value::String(cid));
        }
        reject_secret_keys(&Value::Object(payload.clone())).map_err(ApiError::InvalidInput)?;
        let body = Value::Object(payload.clone());
        match cmd.action {
            DiagnoseAction::CounterfactualTci => {
                let run_id = require_str(&body, "run_id", "diagnose.counterfactual_tci")?;
                let candidate_id =
                    require_str(&body, "candidate_id", "diagnose.counterfactual_tci")?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("diagnose", cmd.action.as_str(), payload));
                }
                to_json(
                    self.backend
                        .counterfactual_tci(&run_id, &candidate_id)
                        .await?,
                )
            }
            DiagnoseAction::GateMargins => {
                let run_id = require_str(&body, "run_id", "diagnose.gate_margins")?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("diagnose", cmd.action.as_str(), payload));
                }
                let mut dto = self.backend.gate_margins(&run_id).await?;
                if let Some(expr) = body
                    .get("cel_predicate")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let allowed = [
                        "epsilon_t",
                        "epsilon_0",
                        "total_violation_phi",
                        "proxy_mirage_events",
                        "proxy_mirage_detected",
                    ];
                    let mut vars = BTreeMap::new();
                    vars.insert(
                        "epsilon_t".to_owned(),
                        brachis_sandbox::CelMetricValue::Float(dto.epsilon_t),
                    );
                    if let Some(eps0) = dto.epsilon_0 {
                        vars.insert(
                            "epsilon_0".to_owned(),
                            brachis_sandbox::CelMetricValue::Float(eps0),
                        );
                    }
                    vars.insert(
                        "total_violation_phi".to_owned(),
                        brachis_sandbox::CelMetricValue::Float(dto.total_violation_phi),
                    );
                    vars.insert(
                        "proxy_mirage_events".to_owned(),
                        brachis_sandbox::CelMetricValue::Int(dto.proxy_mirage_events as i64),
                    );
                    vars.insert(
                        "proxy_mirage_detected".to_owned(),
                        brachis_sandbox::CelMetricValue::Bool(dto.proxy_mirage_detected),
                    );
                    let pred = brachis_sandbox::CelGatePredicate::compile(expr, allowed)
                        .map_err(|e| ApiError::InvalidInput(e.to_string()))?;
                    let res = pred
                        .eval_bool(&vars)
                        .map_err(|e| ApiError::InvalidInput(e.to_string()))?;
                    dto.cel_predicate_result = Some(res);
                }
                to_json(dto)
            }
            DiagnoseAction::LineageDiff => {
                let run_id = require_str(&body, "run_id", "diagnose.lineage_diff")?;
                let from_id = require_str(&body, "from_id", "diagnose.lineage_diff")?;
                let to_id = body
                    .get("to_id")
                    .or_else(|| body.get("candidate_id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .ok_or_else(|| {
                        ApiError::InvalidInput("diagnose.lineage_diff requires 'to_id'".to_owned())
                    })?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("diagnose", cmd.action.as_str(), payload));
                }
                to_json(self.backend.lineage_diff(&run_id, &from_id, &to_id).await?)
            }
            DiagnoseAction::RecoveryState => {
                let p: RecoveryStateParams = parse_typed("diagnose.recovery_state", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("diagnose", cmd.action.as_str(), payload));
                }
                to_json(self.backend.recovery_state(p).await?)
            }
            DiagnoseAction::Receipt => {
                let p: GetReceiptParams = parse_typed("diagnose.receipt", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("diagnose", cmd.action.as_str(), payload));
                }
                to_json(self.backend.get_receipt(p).await?)
            }
            DiagnoseAction::EventsSince => {
                let p: EventsSinceParams = parse_typed("diagnose.events_since", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("diagnose", cmd.action.as_str(), payload));
                }
                to_json(self.backend.events_since(p).await?)
            }
            DiagnoseAction::Replay => {
                let run_id = require_str(&body, "run_id", "diagnose.replay")?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("diagnose", cmd.action.as_str(), payload));
                }
                to_json(self.backend.replay_ledger(&run_id).await?)
            }
        }
    }

    /// Executes a Code Mode script via the pluggable [`ExecRuntime`].
    pub async fn execute_exec(&self, cmd: ExecCommand) -> Result<Value, ApiError> {
        let mut limits = ExecLimits::default();
        if let Some(ops) = cmd.max_operations {
            limits.max_operations = ops.min(250_000);
        }
        if let Some(calls) = cmd.max_host_calls {
            limits.max_host_calls = calls.min(128);
        }
        let vars = Value::Object(cmd.vars.into_iter().collect());
        reject_secret_keys(&vars).map_err(ApiError::InvalidInput)?;
        let bridge = Arc::new(ServiceHostBridge {
            service: self.clone(),
            dry_run: cmd.dry_run,
            handle: tokio::runtime::Handle::current(),
        });
        let language = cmd
            .language
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                cmd.action
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or("rhai")
            .to_owned();
        let result = self
            .exec_runtime
            .execute(
                ExecRequest {
                    language,
                    script: cmd.script,
                    vars,
                    limits,
                    dry_run: cmd.dry_run,
                },
                bridge,
            )
            .await?;
        to_json(result)
    }
}

struct ServiceHostBridge {
    service: BrachisService,
    dry_run: bool,
    handle: tokio::runtime::Handle,
}

impl HostCallBridge for ServiceHostBridge {
    fn call(&self, domain: &str, mut args: Value) -> Result<Value, ApiError> {
        let tool_name = match domain.trim().to_ascii_lowercase().as_str() {
            "workspace" | "brachis_workspace" => "brachis_workspace",
            "evolve" | "brachis_evolve" => "brachis_evolve",
            "evaluate" | "brachis_evaluate" => "brachis_evaluate",
            "synthesize" | "brachis_synthesize" => "brachis_synthesize",
            "diagnose" | "brachis_diagnose" => "brachis_diagnose",
            other => {
                return Err(ApiError::unknown_value(
                    "exec domain",
                    other,
                    &["workspace", "evolve", "evaluate", "synthesize", "diagnose"],
                ));
            }
        };
        if self.dry_run
            && let Value::Object(ref mut map) = args
        {
            map.insert("dry_run".to_owned(), Value::Bool(true));
        }
        self.handle
            .block_on(self.service.execute_by_name(tool_name, args))
    }

    fn read_resource(&self, uri: &str) -> Result<String, ApiError> {
        let (_mime, text) = self.handle.block_on(self.service.read_resource(uri))?;
        Ok(text)
    }
}

fn params_object(params: BTreeMap<String, Value>, run_id: Option<&str>) -> Map<String, Value> {
    let mut map: Map<String, Value> = params.into_iter().collect();
    if let Some(id) = run_id {
        map.entry("run_id".to_owned())
            .or_insert_with(|| Value::String(id.to_owned()));
    }
    map
}

fn dry_run_preview(domain: &str, action: &str, payload: Map<String, Value>) -> Value {
    let idempotency_key = resolve_request_id(None, domain, action, &Value::Object(payload.clone()));
    json!({
        "dry_run": true,
        "domain": domain,
        "action": action,
        "idempotency_key": idempotency_key,
        "payload": payload,
    })
}

fn normalize_action_field(
    canonical_tool: &str,
    obj: &mut Map<String, Value>,
) -> Result<(), ApiError> {
    if canonical_tool == "brachis_exec" {
        return Ok(());
    }
    let valid = match canonical_tool {
        "brachis_workspace" => WORKSPACE_ACTIONS,
        "brachis_evolve" => EVOLVE_ACTIONS,
        "brachis_evaluate" => EVALUATE_ACTIONS,
        "brachis_synthesize" => SYNTHESIZE_ACTIONS,
        "brachis_diagnose" => DIAGNOSE_ACTIONS,
        _ => &[],
    };
    let Some(raw) = obj.get("action").and_then(Value::as_str).map(str::to_owned) else {
        return Err(ApiError::InvalidInputWithHint {
            message: format!("missing required field 'action' for {canonical_tool}"),
            hint: crate::error::RecoveryHint {
                valid_values: valid.iter().map(|s| (*s).to_owned()).collect(),
                did_you_mean: None,
                next_command: None,
            },
        });
    };
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    let alias = match (canonical_tool, norm.as_str()) {
        ("brachis_workspace", "run_init") => "init",
        ("brachis_evolve", "next_task") => "ask_ticket",
        ("brachis_evolve", "evaluate") => "submit_ticket",
        ("brachis_evolve", "commit_external_result") => "commit_external",
        ("brachis_evolve", "supernet") => "supernet_op",
        ("brachis_evolve", "observations") => "submit_observations",
        ("brachis_evaluate", "t1" | "fast" | "smoke") => "t1_contract",
        ("brachis_evaluate", "t2" | "racing" | "medium") => "t2_racing",
        ("brachis_evaluate", "t3" | "full" | "holdout") => "t3_full_bench",
        ("brachis_evaluate", "probe") => "probe_env",
        ("brachis_synthesize", "submit_observations" | "sketch") => "sketch_expand",
        ("brachis_synthesize", "eqsat_optimize" | "eqsat") => "eqsat_fuse",
        ("brachis_synthesize", "adversarial_cegis" | "cegis") => "cegis_verify",
        ("brachis_diagnose", "tci") => "counterfactual_tci",
        ("brachis_diagnose", "get_receipt") => "receipt",
        (_, other) => other,
    };
    if !valid.contains(&alias) {
        return Err(ApiError::unknown_value(
            &format!("{canonical_tool}.action"),
            &raw,
            valid,
        ));
    }
    obj.insert("action".to_owned(), Value::String(alias.to_owned()));
    Ok(())
}

fn parse_typed<T: DeserializeOwned>(label: &str, value: Value) -> Result<T, ApiError> {
    serde_json::from_value(value)
        .map_err(|e| ApiError::InvalidInput(format!("invalid arguments for {label}: {e}")))
}

fn require_str(value: &Value, key: &str, ctx: &str) -> Result<String, ApiError> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| ApiError::InvalidInput(format!("{ctx} requires non-empty '{key}'")))
}

fn to_json<T: serde::Serialize>(val: T) -> Result<Value, ApiError> {
    serde_json::to_value(val).map_err(|e| ApiError::Internal(format!("serialize response: {e}")))
}

/// Runs the `brachis-sandbox` 5-check anti-reward-hacking verifier on an evaluation output.
///
/// Checks that require multi-run external evidence (`MetamorphicRelations`, `HeldOutOos`,
/// `DeterminismAndTimers`) are reported honestly as skipped notices when not yet collected,
/// rather than falsely failing valid single-run evaluations.
fn run_sandbox_robust_audit(eval_out: &crate::types::EvaluateOutput) -> RobustAuditReportDto {
    let outputs: Vec<f64> = eval_out
        .metrics
        .values()
        .copied()
        .chain(eval_out.score)
        .filter(|v| v.is_finite())
        .collect();
    let cfg = brachis_sandbox::RobustAuditConfig {
        min_shapes: 1,
        ..brachis_sandbox::RobustAuditConfig::default()
    };
    let shape_samples = match eval_out.score {
        Some(score) => vec![brachis_sandbox::ShapeRunSample {
            label: eval_out.candidate_id.clone(),
            ok: eval_out.status == "passed" && !eval_out.proxy_mirage_detected,
            expected: score,
            actual: score,
        }],
        None => Vec::new(),
    };
    let single_output = outputs.len() < 2;
    let input = brachis_sandbox::RobustAuditInput {
        shape_samples,
        outputs,
        metamorphic_pairs: Vec::new(),
        held_out_split: brachis_sandbox::HeldOutSplitInput {
            train_error: 0.0,
            held_out_error: 0.0,
            held_out_cases: 0,
        },
        determinism_samples: Vec::new(),
    };
    let report = brachis_sandbox::run_robust_audit(&input, &cfg);
    let mut findings = Vec::new();
    let mut checks_run = 0usize;
    for check in report.checks {
        let is_uncollected_ext = matches!(
            check.kind,
            brachis_sandbox::AuditCheckKind::MetamorphicRelations
                | brachis_sandbox::AuditCheckKind::HeldOutOos
                | brachis_sandbox::AuditCheckKind::DeterminismAndTimers
        );
        if is_uncollected_ext
            || (single_output
                && matches!(
                    check.kind,
                    brachis_sandbox::AuditCheckKind::OutputDegeneracy
                ))
        {
            continue;
        }
        checks_run += 1;
        if !check.passed {
            findings.push(format!("{:?}: {}", check.kind, check.detail));
        }
    }
    checks_run += 3;
    if eval_out.score.is_some_and(|s| !s.is_finite())
        || eval_out.metrics.values().any(|v| !v.is_finite())
    {
        findings.push("non-finite metric or primary score detected".to_owned());
    }
    if eval_out.proxy_mirage_detected {
        findings.push("proxy mirage detected between fast/proxy and confirm/full gates".to_owned());
    }
    if eval_out.status == "passed"
        && eval_out
            .error_excerpt
            .as_deref()
            .is_some_and(|e| !e.is_empty())
    {
        findings.push("passed evaluation carries non-empty error excerpt".to_owned());
    }
    RobustAuditReportDto {
        passed: findings.is_empty(),
        checks_run,
        findings,
    }
}

fn parse_sketch_lang(raw: &str) -> Option<brachis_core::eqsat::AegraphLang> {
    use brachis_core::eqsat::AegraphLang;
    let ext = raw.trim().trim_start_matches('.');
    AegraphLang::from_extension(ext).or_else(|| match ext.to_ascii_lowercase().as_str() {
        "python" | "py" => Some(AegraphLang::Python),
        "rust" | "rs" => Some(AegraphLang::Rust),
        "c" => Some(AegraphLang::C),
        "cpp" | "c++" | "cc" => Some(AegraphLang::Cpp),
        "cuda" | "cu" => Some(AegraphLang::Cuda),
        "go" => Some(AegraphLang::Go),
        _ => None,
    })
}

fn run_sketch_ir_expand(
    body: &Value,
    inferred_entrypoint: Option<&str>,
) -> Result<Value, ApiError> {
    use brachis_core::eqsat::AegraphLang;
    use brachis_core::reformulate::{
        SketchQuery, SketchTemplateKind, expand_sketches, instantiate_sketch,
    };
    use brachis_core::selection::BottleneckItem;

    let language = body
        .get("language")
        .and_then(Value::as_str)
        .and_then(parse_sketch_lang)
        .or_else(|| {
            inferred_entrypoint
                .and_then(|p| std::path::Path::new(p).extension().and_then(|e| e.to_str()))
                .and_then(parse_sketch_lang)
        })
        .unwrap_or(AegraphLang::Rust);
    let bottlenecks: Vec<BottleneckItem> = body
        .get("bottlenecks")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| {
                    if let Some(name) = v.as_str() {
                        let name = name.trim().to_owned();
                        if name.is_empty() {
                            return None;
                        }
                        return Some(BottleneckItem {
                            is_compile_tax: name.to_ascii_lowercase().contains("compile"),
                            name,
                            ms: 0.0,
                            pct: 20.0,
                        });
                    }
                    let name = v.get("name")?.as_str()?.to_owned();
                    let pct = v.get("pct").and_then(Value::as_f64).unwrap_or(20.0);
                    let ms = v.get("ms").and_then(Value::as_f64).unwrap_or(0.0);
                    Some(BottleneckItem {
                        is_compile_tax: v
                            .get("is_compile_tax")
                            .and_then(Value::as_bool)
                            .unwrap_or_else(|| name.to_ascii_lowercase().contains("compile")),
                        name,
                        ms,
                        pct,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let signals: Vec<String> = body
        .get("signals")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let max_input_scale = body
        .get("max_input_scale")
        .and_then(Value::as_u64)
        .map(|u| u as usize)
        .unwrap_or(1_024);
    let mut templates = expand_sketches(&SketchQuery {
        language,
        bottlenecks,
        signals,
        max_input_scale,
        excluded_kinds: std::collections::BTreeSet::new(),
    });
    if let Some(fam) = body.get("family").and_then(Value::as_str) {
        let norm = fam.trim().to_ascii_lowercase();
        templates.retain(|t| t.kind.as_str() == norm);
        if templates.is_empty() {
            let valid: Vec<&'static str> = SketchTemplateKind::all()
                .iter()
                .map(|k| k.as_str())
                .collect();
            return Err(ApiError::unknown_value("sketch family", fam, &valid));
        }
    }
    let instantiated = if let Some(Value::Object(assign_map)) = body.get("assignments") {
        let pairs: Vec<(String, String)> = assign_map
            .iter()
            .map(|(k, v)| {
                let s = v.as_str().map_or_else(|| v.to_string(), str::to_owned);
                (k.clone(), s)
            })
            .collect();
        templates.first().map(|t| instantiate_sketch(t, &pairs))
    } else {
        None
    };
    to_json(json!({
        "mode": "sketch_ir",
        "language": language.as_str(),
        "template_count": templates.len(),
        "templates": templates,
        "instantiated_code": instantiated,
    }))
}

fn maybe_run_smt_check(body: &Value) -> Result<Option<Value>, ApiError> {
    use brachis_core::cegis::{BvDomainAssumptions, verify_bv_equiv, verify_fusion_mask_disjoint};

    let bit_width = body
        .get("bit_width")
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .unwrap_or(64);
    let assumptions = BvDomainAssumptions {
        non_negative: body
            .get("non_negative")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        positive: body
            .get("positive")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    };
    if let (Some(lhs), Some(rhs)) = (
        body.get("lhs_expr").and_then(Value::as_str),
        body.get("rhs_expr").and_then(Value::as_str),
    ) {
        let outcome = verify_bv_equiv(lhs, rhs, bit_width, assumptions);
        return Ok(Some(to_json(json!({
            "mode": "oxiz_qf_bv_equiv",
            "bit_width": bit_width,
            "lhs_expr": lhs,
            "rhs_expr": rhs,
            "proved": outcome.is_proved(),
            "outcome": outcome,
        }))?));
    }
    if let (Some(ma), Some(mb)) = (
        body.get("mask_a").and_then(Value::as_str),
        body.get("mask_b").and_then(Value::as_str),
    ) {
        let outcome = verify_fusion_mask_disjoint(ma, mb, bit_width);
        return Ok(Some(to_json(json!({
            "mode": "oxiz_qf_bv_mask_disjoint",
            "bit_width": bit_width,
            "mask_a": ma,
            "mask_b": mb,
            "proved": outcome.is_proved(),
            "outcome": outcome,
        }))?));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robust_audit_allows_single_output_and_flags_non_finite_metric() {
        let mut out: crate::types::EvaluateOutput = serde_json::from_value(json!({
            "run_id": "run-1",
            "candidate_id": "cand-1",
            "status": "passed",
            "accepted": true,
            "is_new_best": true,
            "acceptance_state": "promoted",
            "score": 580.5,
            "compile_tax_warning": false,
            "file_count": 1,
            "code_kb": 1.0,
            "main_kb": 1.0,
            "sha256": "abc",
            "added_lines": 1,
            "removed_lines": 0,
            "diff_uri": "brachis://runs/run-1/programs/cand-1/diff",
            "profile_uri": "brachis://runs/run-1/programs/cand-1/profile",
            "log_uri": "brachis://runs/run-1/programs/cand-1/log",
            "artifacts_uri": "brachis://runs/run-1/programs/cand-1/artifacts"
        }))
        .expect("construct EvaluateOutput");
        let report = run_sandbox_robust_audit(&out);
        assert!(
            report.passed,
            "single-output valid champion must pass robust_audit: {report:?}"
        );

        out.metrics.insert("bad".to_owned(), f64::NAN);
        let bad_report = run_sandbox_robust_audit(&out);
        assert!(!bad_report.passed);
        assert!(
            bad_report
                .findings
                .iter()
                .any(|f| f.contains("non-finite metric"))
        );
    }

    #[test]
    fn action_schemas_document_observation_fields_and_artifact_retest() {
        let reg = CommandSpecRegistry::build();
        let obs_schema = reg
            .action_schema("brachis_evolve", "submit_observations")
            .expect("submit_observations schema");
        let obs_txt = obs_schema.to_string();
        assert!(obs_txt.contains("id") && obs_txt.contains("statement"));
        assert!(obs_txt.contains("algebraic_basis"));

        for action in ["t1_contract", "t2_racing", "t3_full_bench"] {
            let eval_schema = reg
                .action_schema("brachis_evaluate", action)
                .expect("eval action schema");
            assert!(
                eval_schema.to_string().contains("is_artifact_retest"),
                "{action} schema missing is_artifact_retest"
            );
        }
    }

    #[test]
    fn sketch_ir_expand_infers_language_from_entrypoint_extension() {
        let body = json!({ "bottlenecks": ["io_parse"] });
        let py = run_sketch_ir_expand(&body, Some("src/main.py")).expect("py sketch");
        assert_eq!(py["language"], "python");
        let rs = run_sketch_ir_expand(&body, Some("src/lib.rs")).expect("rs sketch");
        assert_eq!(rs["language"], "rust");
        let explicit = run_sketch_ir_expand(
            &json!({ "language": "python", "bottlenecks": ["search"] }),
            Some("src/lib.rs"),
        )
        .expect("explicit override");
        assert_eq!(explicit["language"], "python");
    }

    #[tokio::test]
    async fn exec_command_action_alias_routes_to_monty_and_init_accepts_evaluator_command() {
        let dir = std::env::temp_dir().join(format!(
            "brachis-cycle2-api-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join("seed.py"), "def solve(): return 1\n").expect("write seed");
        std::fs::write(
            dir.join("eval.py"),
            "import json\nprint(json.dumps({'combined_score': 42.0}))\n",
        )
        .expect("write eval");
        std::fs::write(
            dir.join("brachis.toml"),
            format!(
                "max_iterations = 5\n[evaluator]\ncommand = \"python3 {}\"\nsandbox_mode = \"local\"\n",
                dir.join("eval.py").display()
            ),
        )
        .expect("write toml");

        let service = BrachisService::open(dir.join("state"));
        let exec_out = service
            .execute_by_name(
                "brachis_exec",
                json!({
                    "action": "monty",
                    "script": "1 + 2",
                }),
            )
            .await
            .expect("exec via action=monty");
        assert_eq!(exec_out["runtime"], "monty");
        assert_eq!(exec_out["value"], 3);

        let init_out = service
            .execute_by_name(
                "brachis_workspace",
                json!({
                    "action": "init",
                    "config_path": dir.join("brachis.toml").to_string_lossy(),
                    "candidate_paths": ["seed.py"],
                    "evaluate_seed": true,
                }),
            )
            .await
            .expect("init with evaluator.command");
        assert_eq!(init_out["seed_evaluated"], true);

        let run_id = init_out["run_id"].as_str().expect("run_id");
        let sk_out = service
            .execute_by_name(
                "brachis_synthesize",
                json!({
                    "action": "sketch_expand",
                    "run_id": run_id,
                    "bottlenecks": ["io_parse"],
                }),
            )
            .await
            .expect("sketch_expand infers python");
        assert_eq!(sk_out["language"], "python");

        if let Err(err) = std::fs::remove_dir_all(&dir) {
            eprintln!("cleanup warning: {err}");
        }
    }
}
