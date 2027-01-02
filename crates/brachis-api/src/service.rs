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
                reject_unknown_keys("workspace.init", &payload, INIT_ALLOWED_KEYS)?;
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
                reject_unknown_keys("workspace.rollback", &payload, ROLLBACK_ALLOWED_KEYS)?;
                let run_id = require_str(&body, "run_id", "workspace.rollback")?;
                let snapshot_id = require_str(&body, "snapshot_id", "workspace.rollback")?;
                let include_payload = body
                    .get("include_payload")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if cmd.dry_run {
                    return Ok(dry_run_preview("workspace", cmd.action.as_str(), payload));
                }
                to_json(
                    crate::engine::ROLLBACK_INCLUDE_PAYLOAD
                        .scope(
                            include_payload,
                            self.backend.rollback_run(&run_id, &snapshot_id),
                        )
                        .await?,
                )
            }
            WorkspaceAction::ExportChampion => {
                reject_unknown_keys(
                    "workspace.export_champion",
                    &payload,
                    EXPORT_CHAMPION_ALLOWED_KEYS,
                )?;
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
                reject_unknown_keys(
                    "evolve.checkout_branch",
                    &payload,
                    CHECKOUT_BRANCH_ALLOWED_KEYS,
                )?;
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
                reject_unknown_keys(
                    &format!("evaluate.{}", cmd.action.as_str()),
                    &payload,
                    EVALUATE_ALLOWED_KEYS,
                )?;
                let mut p: EvaluateParams = parse_typed("evaluate.tier", body)?;
                if cmd.dry_run {
                    payload.insert("async_mode".to_owned(), Value::Bool(cmd.async_mode));
                    payload.insert("robust_audit".to_owned(), Value::Bool(cmd.robust_audit));
                    return Ok(dry_run_preview("evaluate", cmd.action.as_str(), payload));
                }
                p.tier = match cmd.action {
                    EvaluateAction::T1Contract => Some(TierArg::Fast),
                    EvaluateAction::T2Racing => Some(TierArg::Medium),
                    EvaluateAction::T3FullBench => Some(TierArg::Full),
                    _ => p.tier,
                };
                p.async_mode |= cmd.async_mode;
                let (mut eval_out, captured_audit) = if cmd.robust_audit {
                    let ctx = Arc::new(crate::engine::RobustAuditContext {
                        is_t3_full_bench: cmd.action == EvaluateAction::T3FullBench,
                        captured: std::sync::Mutex::new(None),
                    });
                    let out = crate::engine::ROBUST_AUDIT_CTX
                        .scope(
                            Arc::clone(&ctx),
                            self.backend.evaluate_files_cancellable(p, cancel_flag),
                        )
                        .await?;
                    let captured = ctx.captured.lock().ok().and_then(|mut slot| slot.take());
                    (out, captured)
                } else {
                    (
                        self.backend
                            .evaluate_files_cancellable(p, cancel_flag)
                            .await?,
                        None,
                    )
                };
                if cmd.robust_audit {
                    eval_out.robust_audit = Some(run_sandbox_robust_audit_with_evidence(
                        &eval_out,
                        captured_audit,
                    ));
                }
                to_json(&eval_out)
            }
            EvaluateAction::ProbeEnv => {
                let p: ProbeParams = parse_typed("evaluate.probe_env", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("evaluate", cmd.action.as_str(), payload));
                }
                to_json(self.backend.probe(p).await?)
            }
            EvaluateAction::Precheck => {
                reject_unknown_keys("evaluate.precheck", &payload, PRECHECK_ALLOWED_KEYS)?;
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
                let explicit_target = body.get("target").is_some();
                let p: EqSatOptimizeParams = parse_typed("synthesize.eqsat_fuse", body)?;
                if cmd.dry_run {
                    return Ok(dry_run_preview("synthesize", cmd.action.as_str(), payload));
                }
                to_json(
                    crate::engine::EQSAT_EXPLICIT_TARGET
                        .scope(explicit_target, self.backend.eqsat_optimize(p))
                        .await?,
                )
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
                let empirical = body.get("empirical").and_then(Value::as_bool);
                if cmd.dry_run {
                    return Ok(dry_run_preview("diagnose", cmd.action.as_str(), payload));
                }
                let dto = crate::engine::EMPIRICAL_TCI_OVERRIDE
                    .scope(
                        empirical,
                        self.backend.counterfactual_tci(&run_id, &candidate_id),
                    )
                    .await?;
                to_json(dto)
            }
            DiagnoseAction::GateMargins => {
                let run_id = require_str(&body, "run_id", "diagnose.gate_margins")?;
                let limit = body
                    .get("limit")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize);
                if cmd.dry_run {
                    return Ok(dry_run_preview("diagnose", cmd.action.as_str(), payload));
                }
                let mut dto = crate::engine::GATE_MARGINS_LIMIT
                    .scope(limit, self.backend.gate_margins(&run_id))
                    .await?;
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

const EXPORT_CHAMPION_ALLOWED_KEYS: &[&str] = &[
    "run_id",
    "session_id",
    "target_dir",
    "clean_unlisted_modules",
    "clean_extensions",
    "preserve_files",
    "export_kind",
    "export_mode",
    "candidate_id",
    "external_artifact_dir",
    "required_runtime_files",
    "require_isolated_target_dir",
    "client_id",
    "lease_epoch",
    "workspace_dir",
];

const ROLLBACK_ALLOWED_KEYS: &[&str] = &["run_id", "session_id", "snapshot_id", "include_payload"];

const CHECKOUT_BRANCH_ALLOWED_KEYS: &[&str] = &[
    "run_id",
    "session_id",
    "branch_index",
    "island_id",
    "origin",
    "direction_id",
    "baseline_mode",
    "parent_candidate_id",
    "reset_to_base",
    "client_id",
    "lease_epoch",
];

const PRECHECK_ALLOWED_KEYS: &[&str] = &[
    "run_id",
    "session_id",
    "candidate_paths",
    "parent_id",
    "branch_index",
    "entrypoint_path",
    "ticket_id",
    "search_mode",
    "require_structural_change",
    "semantic_delta",
    "change_manifest",
];

const EVALUATE_ALLOWED_KEYS: &[&str] = &[
    "run_id",
    "session_id",
    "candidate_paths",
    "parent_id",
    "secondary_parent_ids",
    "ticket_id",
    "branch_index",
    "hypothesis",
    "tier",
    "island_id",
    "async_mode",
    "paradigm",
    "search_mode",
    "require_structural_change",
    "mcts_node_id",
    "thought",
    "tpe_trial_id",
    "request_id",
    "expected_revision",
    "client_id",
    "lease_epoch",
    "entrypoint_path",
    "external_runtime_dir",
    "require_verified_manifest",
    "is_artifact_retest",
    "change_manifest",
    "semantic_delta",
    "executed_operator",
    "poll_job",
    "robust_audit",
    "allow_duplicate_code",
];

const INIT_ALLOWED_KEYS: &[&str] = &[
    "run_id",
    "session_id",
    "workspace_dir",
    "run_name",
    "preset",
    "initial_program_path",
    "candidate_paths",
    "evaluator_path",
    "feature_dimensions",
    "num_islands",
    "max_iterations",
    "seed_metrics",
    "evaluate_seed",
    "language",
    "sandbox_mode",
    "docker_image",
    "docker_platform",
    "docker_extra_mounts",
    "docker_env",
    "allow_unix_sockets",
    "max_code_length",
    "timeout_secs",
    "max_retries",
    "exclusive_benchmark",
    "python_bin",
    "parent_strategy",
    "lexicase_cases",
    "pivot_cadence",
    "branch_width",
    "refine_steps",
    "baseline_mode",
    "use_shared_trace_pool",
    "shared_trace_pool_dir",
    "config_path",
    "if_exists",
    "paired_interleaved_eval",
    "paired_abba_repeats",
    "guard_metrics",
    "migration_interval",
    "migration_rate",
    "population_size",
    "archive_size",
    "feature_bins",
    "cascade_evaluation",
    "cascade_thresholds",
    "timing_repeats",
    "warmup_runs",
    "early_stopping_patience",
    "convergence_threshold",
    "random_seed",
    "full_rewrite_probability",
    "stepping_stone_min_score_ratio",
    "pareto_rel_margin",
    "novelty_threshold",
    "disable_novelty_gate",
    "compliance_mode",
    "max_ast_bloat_ratio",
    "adaptive_arch_enabled",
    "saturation_patience",
    "enforce_change_manifest",
    "execution_mode",
    "external_run_id",
    "competition_id",
    "protocol_hash",
    "protocol_spec",
    "max_authorized_trials",
    "max_authorized_tickets",
    "request_id",
];

fn reject_unknown_keys(
    ctx: &str,
    payload: &Map<String, Value>,
    allowed: &[&str],
) -> Result<(), ApiError> {
    for key in payload.keys() {
        if allowed.contains(&key.as_str()) {
            continue;
        }
        let norm = key.trim().to_ascii_lowercase().replace('-', "_");
        let synonym_hint = match norm.as_str() {
            "output_dir" | "out_dir" | "dest_dir" | "export_dir" | "destination_dir"
                if allowed.contains(&"target_dir") =>
            {
                Some("target_dir")
            }
            "delete_stale" if allowed.contains(&"clean_unlisted_modules") => {
                Some("clean_unlisted_modules")
            }
            "eval_path" | "evaluator" if allowed.contains(&"evaluator_path") => {
                Some("evaluator_path")
            }
            _ => None,
        };
        if let Some(hint) = synonym_hint {
            return Err(ApiError::InvalidInputWithHint {
                message: format!(
                    "unknown {ctx} parameter '{key}'; did you mean '{hint}'? (valid values: {})",
                    allowed.join(", ")
                ),
                hint: crate::error::RecoveryHint {
                    valid_values: allowed.iter().map(|s| (*s).to_owned()).collect(),
                    did_you_mean: Some(hint.to_owned()),
                    next_command: None,
                },
            });
        }
        return Err(ApiError::unknown_value(
            &format!("{ctx} parameter"),
            key,
            allowed,
        ));
    }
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

/// Runs the `brachis-sandbox` scoped 5-check anti-reward-hacking verifier on an evaluation output
/// using only real measured evidence (never comparing `score` to itself or inflating `checks_run`).
#[cfg(test)]
fn run_sandbox_robust_audit(eval_out: &crate::types::EvaluateOutput) -> RobustAuditReportDto {
    run_sandbox_robust_audit_with_evidence(eval_out, None)
}

fn audit_check_kind_slug(kind: brachis_sandbox::AuditCheckKind) -> String {
    match kind {
        brachis_sandbox::AuditCheckKind::MultiShapeSweep => "multi_shape_sweep",
        brachis_sandbox::AuditCheckKind::OutputDegeneracy => "output_degeneracy",
        brachis_sandbox::AuditCheckKind::MetamorphicRelations => "metamorphic_relations",
        brachis_sandbox::AuditCheckKind::HeldOutOos => "held_out_oos",
        brachis_sandbox::AuditCheckKind::DeterminismAndTimers => "determinism_and_timers",
    }
    .to_owned()
}

fn run_sandbox_robust_audit_with_evidence(
    eval_out: &crate::types::EvaluateOutput,
    captured: Option<brachis_sandbox::RobustAuditInput>,
) -> RobustAuditReportDto {
    let input = captured.unwrap_or_else(|| {
        let train_error = eval_out.metrics.get("train_error").copied().unwrap_or(0.0);
        let held_out_error = eval_out
            .metrics
            .get("held_out_error")
            .or_else(|| eval_out.metrics.get("oos_error"))
            .copied()
            .unwrap_or(0.0);
        let held_out_cases = eval_out
            .metrics
            .get("held_out_cases")
            .or_else(|| eval_out.metrics.get("oos_cases"))
            .filter(|v| v.is_finite() && **v >= 0.0)
            .map_or(0, |v| *v as usize);
        brachis_sandbox::RobustAuditInput {
            shape_samples: Vec::new(),
            outputs: Vec::new(),
            metamorphic_pairs: Vec::new(),
            held_out_split: brachis_sandbox::HeldOutSplitInput {
                train_error,
                held_out_error,
                held_out_cases,
            },
            determinism_samples: Vec::new(),
        }
    });
    let cfg = brachis_sandbox::RobustAuditConfig {
        min_shapes: 2,
        ..brachis_sandbox::RobustAuditConfig::default()
    };
    let report = brachis_sandbox::run_robust_audit_scoped(&input, &cfg);
    let mut findings = Vec::new();
    let mut check_details = Vec::with_capacity(report.checks.len());
    for check in &report.checks {
        let verdict_label = match check.verdict {
            brachis_sandbox::AuditCheckVerdict::Passed => "passed",
            brachis_sandbox::AuditCheckVerdict::Failed => "failed",
            brachis_sandbox::AuditCheckVerdict::Skipped => "skipped",
        };
        check_details.push(format!(
            "{} ({verdict_label}): {}",
            audit_check_kind_slug(check.kind),
            check.detail
        ));
        if check.verdict == brachis_sandbox::AuditCheckVerdict::Failed {
            findings.push(format!("{:?}: {}", check.kind, check.detail));
        }
    }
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
    let passed = findings.is_empty();
    let verdict = if !passed {
        "failed"
    } else if report.checks_executed == 0 {
        "inconclusive_all_skipped"
    } else {
        "passed"
    };
    RobustAuditReportDto {
        passed,
        verdict: Some(verdict.to_owned()),
        checks_run: report.checks_executed,
        checks_skipped: report
            .checks_skipped
            .into_iter()
            .map(audit_check_kind_slug)
            .collect(),
        check_details,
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
        assert_eq!(
            report.checks_run, 0,
            "uncollected checks must not inflate checks_run"
        );
        assert_eq!(report.checks_skipped.len(), 5);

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

    #[test]
    fn helium_addendum_schemas_aliases_and_inconclusive_verdict() {
        let reg = CommandSpecRegistry::build();
        let rb = reg
            .action_schema("brachis_workspace", "rollback")
            .expect("rollback schema");
        assert!(
            rb["optional"]
                .as_array()
                .expect("opt")
                .iter()
                .any(|v| v == "include_payload")
        );
        let gm = reg
            .action_schema("brachis_diagnose", "gate_margins")
            .expect("gate_margins schema");
        assert!(
            gm["optional"]
                .as_array()
                .expect("opt")
                .iter()
                .any(|v| v == "limit")
        );
        let ex = reg
            .action_schema("brachis_exec", "monty")
            .expect("exec schema");
        assert!(
            ex["notes"]
                .as_str()
                .unwrap_or_default()
                .contains("1-arg dict")
        );
        let tpe = reg
            .action_schema("brachis_synthesize", "tpe_suggest")
            .expect("tpe schema");
        assert!(
            tpe["notes"]
                .as_str()
                .unwrap_or_default()
                .contains("kind|type")
        );

        let parsed_param: crate::types::TpeParamInput = serde_json::from_value(json!({
            "name": "tile_size",
            "type": "int",
            "low": 4,
            "high": 64,
            "default": 16
        }))
        .expect("TpeParamInput must accept `type` alias");
        assert_eq!(parsed_param.kind, "int");

        let parsed_policy: crate::types::DreamPolicyInput = serde_json::from_value(json!({
            "name": "explore_high",
            "exploration_coeff": 1.6
        }))
        .expect("DreamPolicyInput must allow omitted id");
        assert!(parsed_policy.id.is_empty());

        let eval: crate::types::EvaluateOutput = serde_json::from_value(json!({
            "run_id": "r1",
            "candidate_id": "c1",
            "status": "passed",
            "accepted": true,
            "is_new_best": true,
            "acceptance_state": "promoted",
            "score": 1.0,
            "compile_tax_warning": false,
            "file_count": 1,
            "code_kb": 1.0,
            "main_kb": 1.0,
            "sha256": "abc",
            "added_lines": 1,
            "removed_lines": 0,
            "diff_uri": "brachis://runs/r1/programs/c1/diff",
            "profile_uri": "brachis://runs/r1/programs/c1/profile",
            "log_uri": "brachis://runs/r1/programs/c1/log",
            "artifacts_uri": "brachis://runs/r1/programs/c1/artifacts"
        }))
        .expect("construct EvaluateOutput");
        let audit = run_sandbox_robust_audit(&eval);
        assert_eq!(audit.checks_run, 0);
        assert_eq!(audit.verdict.as_deref(), Some("inconclusive_all_skipped"));
    }
}
