//! Workspace/worktree candidate evaluation (`brachis_evaluate`), strict branch/path &
//! manifest verification, idempotent request receipts, write-lease guards, TPE parameter
//! integrity checks, 3-layer acceptance reporting, and paradigm outcome recording.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use brachis_core::archive::compute_code_size_metrics;
use brachis_core::code::params::{is_valid_param_identifier, parse_evolve_params};
use brachis_core::eval::manifest::{
    ArtifactManifest, ManifestEntry, normalize_strict_relative_path,
};
use brachis_core::governor::{MEASUREMENT_TRUST_KEY, MeasurementTrustState, SettlementBuilder};
use brachis_core::model::*;
use brachis_core::storage::actor::{LedgerSettlementCommit, PendingReceiptCommit};
use brachis_core::storage::sqlite::CandidateQuery;
use brachis_core::storage::{
    EvaluationAttemptRow, ExternalJobState, MeasurementLifecycleState, NewRunEvent,
    RunLifecycleState, append_run_event, check_and_advance_revision, ensure_run_control,
    get_run_control, lookup_or_verify_receipt, upsert_evaluation_attempt,
};
use brachis_core::tuner::SearchSpace;
use chrono::Utc;
use serde_json::Value;
use uuid::Uuid;

use super::evaluate_format::{
    EvalParadigmContext, EvalSettlementBuildCtx, build_evaluate_output_from_commit,
    compute_eval_request_hash, enforce_evaluate_token_budget, json_values_match,
    record_eval_paradigm_outcome,
};
use super::{EngineBackend, ProposalDraft, round_dp};
use crate::backend::{canonical_files_sha256, compute_multifile_diff};
use crate::error::ApiError;
use crate::types::*;

impl EngineBackend {
    /// Records an in-flight async `job_id` in SQLite `evaluation_attempts` before background
    /// execution starts so a server restart can detect it as `"unknown"` rather than losing it (`E08`).
    pub(super) async fn register_async_job_impl(&self, run_id: &str, job_id: &str) {
        let Ok(run) = self.get_run(run_id).await else {
            return;
        };
        let rid = run.handle.run_id().clone();
        let jid = job_id.to_owned();
        let _registered = run
            .handle
            .persistence()
            .execute_tx(move |store, _| {
                let conn = store.connection();
                let ctrl = ensure_run_control(conn, &rid)?;
                let now = Utc::now();
                let row = EvaluationAttemptRow {
                    attempt_id: format!("att_{jid}"),
                    evaluation_id: format!("eval_{jid}"),
                    run_id: rid,
                    ticket_id: None,
                    candidate_id: CandidateId::new(),
                    baseline_id: None,
                    trial_id: None,
                    source_hash: "async_queued".to_owned(),
                    build_hash: None,
                    expected_execution_hash: "async_queued".to_owned(),
                    actual_execution_hash: None,
                    manifest_verified: false,
                    is_retest: false,
                    protocol_hash: "default_protocol".to_owned(),
                    job_id: Some(jid),
                    lease_epoch: ctrl.lease_epoch,
                    requested_tier: EvalTier::Full,
                    stage_reached: None,
                    effective_tier: None,
                    stop_reason: None,
                    job_status: ExternalJobState::Running,
                    measurement_state: MeasurementLifecycleState::Pending,
                    settled: false,
                    evidence: serde_json::json!({}),
                    created_at: now,
                    updated_at: now,
                };
                upsert_evaluation_attempt(conn, &row)
            })
            .await;
    }

    pub(super) async fn evaluate_files_cancellable_impl(
        &self,
        params: EvaluateParams,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<EvaluateOutput, ApiError> {
        Self::reject_ser(&params)?;
        if params.candidate_paths.is_empty() {
            return Err(ApiError::InvalidInput(
                "pre_gate_rejected: candidate_paths must contain at least one file".to_owned(),
            ));
        }
        if cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(AtomicOrdering::SeqCst))
        {
            return Err(ApiError::Internal(
                "evaluation cancelled before start".to_owned(),
            ));
        }

        let run = self.get_run(&params.run_id).await?;
        Self::ensure_not_strict_external(&run, "brachis_evaluate").await?;
        let req_hash = compute_eval_request_hash(&params);

        // 1. Check `request_receipts` BEFORE `expected_revision` or ticket lookup so lost-response
        // retries return the original committed receipt without double-evaluating (`Section 4.2`, `E05`).
        if let Some(ref req_id) = params.request_id {
            let rid = run.handle.run_id().clone();
            let req_id_cl = req_id.clone();
            let req_hash_cl = req_hash.clone();
            let existing = run
                .handle
                .persistence()
                .query_store(move |s, _| {
                    lookup_or_verify_receipt(s.connection(), &rid, &req_id_cl, &req_hash_cl)
                })
                .await
                .map_err(|e| ApiError::InvalidInput(e.to_string()))?;
            if let Some(receipt) = existing {
                let mut out: EvaluateOutput = serde_json::from_value(receipt.response)
                    .map_err(|e| ApiError::Internal(e.to_string()))?;
                out.idempotent_replay = true;
                return Ok(out);
            }
        }

        // 2. Check write-lease ownership, stale `lease_epoch`, `expected_revision`, and suspect quarantine (`E07`, `5.2`).
        let rid_ctrl = run.handle.run_id().clone();
        let (ctrl_opt, has_suspect) = run
            .handle
            .persistence()
            .query_store(move |s, _| {
                let ctrl = get_run_control(s.connection(), &rid_ctrl)?;
                let suspect = s
                    .list_bandit_states(&rid_ctrl)
                    .ok()
                    .and_then(|rows| {
                        rows.into_iter()
                            .find(|r| r.name == MEASUREMENT_TRUST_KEY)
                            .and_then(|r| {
                                serde_json::from_value::<MeasurementTrustState>(r.state).ok()
                            })
                    })
                    .is_some_and(|ts| !ts.suspect_candidates.is_empty());
                Ok((ctrl, suspect))
            })
            .await?;
        if let Some(ref ctrl) = ctrl_opt {
            let now = Utc::now();
            if ctrl.lifecycle_state != RunLifecycleState::Running {
                return Err(ApiError::InvalidInput(format!(
                    "run_not_running: run '{}' is '{}' (reason={:?}); internal evaluation is blocked",
                    params.run_id,
                    ctrl.lifecycle_state.as_str(),
                    ctrl.pause_reason
                )));
            }
            if let Some(owner) = ctrl.lease_owner.as_deref()
                && ctrl.lease_expires_at.is_some_and(|exp| exp > now)
            {
                match params.client_id.as_deref() {
                    Some(caller) if caller == owner => {}
                    Some(caller) => {
                        return Err(ApiError::InvalidInput(format!(
                            "write_lease_denied: active write lease belongs to '{owner}' (epoch {}), got '{caller}'",
                            ctrl.lease_epoch
                        )));
                    }
                    None => {
                        return Err(ApiError::InvalidInput(format!(
                            "write_lease_denied: client_id is required while active write lease belongs to '{owner}' (epoch {})",
                            ctrl.lease_epoch
                        )));
                    }
                }
            }
            if let Some(ref owner) = ctrl.lease_owner
                && ctrl.lease_expires_at.is_some_and(|exp| exp <= now)
                && params.lease_epoch.is_none_or(|ep| ep >= ctrl.lease_epoch)
            {
                return Err(ApiError::InvalidInput(format!(
                    "write_lease_expired: write lease for '{owner}' (epoch {}) expired; claim_lease before mutating",
                    ctrl.lease_epoch
                )));
            }
            if let Some(ep) = params.lease_epoch
                && ep < ctrl.lease_epoch
            {
                // Archive stale-lease submission without running promotion or mutating live state (`E07`).
                let stale_cid = CandidateId::new();
                let rid_tx = run.handle.run_id().clone();
                let active_ep = ctrl.lease_epoch;
                let hyp = params.hypothesis.clone();
                let committed_rev = run
                    .handle
                    .persistence()
                    .execute_tx(move |store, _| {
                        let conn = store.connection();
                        let (rev, _) = check_and_advance_revision(conn, &rid_tx, None)?;
                        let ts = Utc::now();
                        let att_id = format!("att_stale_{}", Uuid::now_v7().simple());
                        let row = EvaluationAttemptRow {
                            attempt_id: att_id.clone(),
                            evaluation_id: format!("eval_stale_{}", Uuid::now_v7().simple()),
                            run_id: rid_tx.clone(),
                            ticket_id: None,
                            candidate_id: stale_cid,
                            baseline_id: None,
                            trial_id: None,
                            source_hash: "stale_lease".to_owned(),
                            build_hash: None,
                            expected_execution_hash: "stale_lease".to_owned(),
                            actual_execution_hash: None,
                            manifest_verified: false,
                            is_retest: false,
                            protocol_hash: "stale_lease".to_owned(),
                            job_id: None,
                            lease_epoch: ep,
                            requested_tier: EvalTier::Full,
                            stage_reached: None,
                            effective_tier: None,
                            stop_reason: Some(format!(
                                "stale_lease_archived: epoch {ep} < active {active_ep}"
                            )),
                            job_status: ExternalJobState::Succeeded,
                            measurement_state: MeasurementLifecycleState::Invalid,
                            settled: false,
                            evidence: serde_json::json!({ "hypothesis": hyp }),
                            created_at: ts,
                            updated_at: ts,
                        };
                        upsert_evaluation_attempt(conn, &row)?;
                        let payload = serde_json::to_value(&row)?;
                        let _ev = append_run_event(
                            conn,
                            rev,
                            NewRunEvent {
                                run_id: &rid_tx,
                                event_type: "stale_lease_result_archived",
                                object_id: Some(&att_id),
                                request_id: None,
                                payload: &payload,
                                reason: Some("stale lease epoch archived without promotion"),
                                operator: None,
                            },
                        )?;
                        Ok(rev)
                    })
                    .await?;
                let cid_str = stale_cid.to_string();
                return Ok(EvaluateOutput {
                    diff_uri: format!("brachis://runs/{}/programs/{cid_str}/diff", params.run_id),
                    profile_uri: format!(
                        "brachis://runs/{}/programs/{cid_str}/profile",
                        params.run_id
                    ),
                    log_uri: format!("brachis://runs/{}/programs/{cid_str}/log", params.run_id),
                    artifacts_uri: format!(
                        "brachis://runs/{}/programs/{cid_str}/artifacts",
                        params.run_id
                    ),
                    run_id: params.run_id,
                    candidate_id: cid_str,
                    status: "stale_lease_archived".to_owned(),
                    accepted: false,
                    is_new_best: false,
                    acceptance_state: "archived_stale_lease".to_owned(),
                    valid_measurement: false,
                    stepping_stone: false,
                    champion_promoted: false,
                    score: None,
                    delta_vs_parent: None,
                    delta_vs_best: None,
                    metrics: BTreeMap::new(),
                    top_bottlenecks: Vec::new(),
                    compile_tax_pct: None,
                    compile_tax_warning: false,
                    file_count: 0,
                    code_kb: 0.0,
                    main_kb: 0.0,
                    sha256: "stale_lease".to_owned(),
                    added_lines: 0,
                    removed_lines: 0,
                    error_excerpt: None,
                    stepping_stone_reason: None,
                    promotion_reason: None,
                    gate_reason: Some(format!(
                        "stale lease epoch {ep} archived without promotion (active epoch {active_ep})"
                    )),
                    active_regime: None,
                    island_role: None,
                    pes_summary: None,
                    saturation_status: None,
                    compliance_warnings: Vec::new(),
                    bloat_warning: false,
                    source_root: None,
                    requested_tier: None,
                    stage_reached: None,
                    effective_tier: None,
                    stop_reason: Some("stale_lease_archived".to_owned()),
                    source_hash: None,
                    expected_execution_hash: None,
                    actual_execution_hash: None,
                    is_artifact_retest: false,
                    stale_lease_archived: true,
                    idempotent_replay: false,
                    committed_revision: Some(committed_rev),
                    resolved_tpe_trial_id: None,
                    tpe_param_rebound: false,
                    attribution: None,
                    final_sim: None,
                    roi_ms_per_usd: None,
                    sequential_e_value: None,
                    runtime_ms: None,
                    abba_pairs: None,
                    timing_evals: None,
                    futility_stop: None,
                    gap_ratio_eta: None,
                    pregate_retries_remaining: None,
                    top_stepping_stones: Vec::new(),
                    recommended_recombination: None,
                    pregate_warnings: Vec::new(),
                    gate_diagnostics: vec![GateDiagnosticDto {
                        gate: "write_lease".to_owned(),
                        severity: "hard_reject".to_owned(),
                        metric: "lease_epoch".to_owned(),
                        observed: ep.to_string(),
                        threshold: format!(">= {active_ep}"),
                        parent_baseline: Some(active_ep.to_string()),
                        remediation_hint: "call brachis_claim_lease to acquire a current lease_epoch before submitting evaluations".to_owned(),
                        config_key: "recovery.lease_epoch".to_owned(),
                    }],
                    pending_confirm_ids: Vec::new(),
                    proxy_mirage_detected: false,
                    proxy_mirage_events: None,
                    robust_audit: None,
                });
            }
            if let Some(exp_rev) = params.expected_revision
                && exp_rev != ctrl.revision
            {
                return Err(ApiError::InvalidInput(format!(
                    "revision_conflict: expected_revision={exp_rev}, current_revision={}",
                    ctrl.revision
                )));
            }
        } else if let Some(exp_rev) = params.expected_revision
            && exp_rev > 0
        {
            return Err(ApiError::InvalidInput(format!(
                "revision_conflict: expected_revision={exp_rev}, actual_revision=0"
            )));
        }
        if has_suspect {
            return Err(ApiError::InvalidInput(
                "suspect_measurement_quarantine: unresolved suspect measurements exist; call brachis_evaluate(action=\"review_measurement\") first"
                    .to_owned(),
            ));
        }

        // 3. Strict candidate path normalization BEFORE acquiring benchmark locks or touching FS (`E01`).
        let sanitized: Vec<String> = params
            .candidate_paths
            .iter()
            .map(|p| {
                normalize_strict_relative_path(p)
                    .map_err(|e| ApiError::InvalidInput(format!("pre_gate_rejected: {e}")))
            })
            .collect::<Result<_, _>>()?;

        let _exclusive_guard = if run.exclusive_benchmark {
            Some(run.exclusive_eval_lock.lock().await)
        } else {
            None
        };
        if cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(AtomicOrdering::SeqCst))
        {
            return Err(ApiError::Internal(
                "evaluation cancelled before execution".to_owned(),
            ));
        }

        // 4. Strict ticket ownership, unconsumed check, and parent/branch conflict checks (`Section 6.1`, `E05`).
        let explicit_parent_id = params
            .parent_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let secondary_parent_ids: Vec<CandidateId> = params
            .secondary_parent_ids
            .iter()
            .map(|raw| Self::parse_cid(raw))
            .collect::<Result<_, _>>()?;

        let issued_ticket = match params.ticket_id.as_deref() {
            Some(tid) => {
                let ticket = run.handle.resolve_ticket(tid).await.ok_or_else(|| {
                    ApiError::InvalidInput(format!(
                        "ticket_conflict: ticket_id {tid:?} is unknown, expired, or already consumed"
                    ))
                })?;
                if let (Some(req_b), Some(tk_b)) = (params.branch_index, ticket.branch_index)
                    && req_b != tk_b
                {
                    return Err(ApiError::InvalidInput(format!(
                        "branch_conflict: ticket {tid:?} is bound to branch b{tk_b}, got branch b{req_b}"
                    )));
                }
                if let (Some(req_p), Some(tk_p)) = (explicit_parent_id, ticket.parent_id)
                    && req_p != tk_p
                {
                    return Err(ApiError::InvalidInput(format!(
                        "parent_conflict: ticket {tid:?} is bound to parent {tk_p}, got {req_p}"
                    )));
                }
                Some(ticket)
            }
            None => None,
        };

        if let Some(pid) = explicit_parent_id
            && run.handle.inspect_program(pid).await?.is_none()
        {
            return Err(ApiError::InvalidInput(format!(
                "parent_conflict: explicit parent_id {pid} does not exist in run {}",
                params.run_id
            )));
        }

        // 5. Strict branch worktree resolution with ZERO fallback to `run.workspace_dir` (`Section 3.1`, `E01`).
        let branch_index = params
            .branch_index
            .or_else(|| issued_ticket.as_ref().and_then(|t| t.branch_index));
        let branch_grid = run.handle.branch_grid_state().await;
        let (active_branch_slot, source_root, source_root_label) = match branch_index {
            Some(bidx) => {
                let slot = branch_grid.get(bidx).cloned().ok_or_else(|| {
                    ApiError::InvalidInput(format!(
                        "pre_gate_rejected: branch_index {bidx} is not checked out"
                    ))
                })?;
                let wt = slot
                    .worktree_path
                    .clone()
                    .filter(|p| p.is_dir())
                    .ok_or_else(|| {
                        ApiError::InvalidInput(format!(
                            "pre_gate_rejected: branch b{bidx} has no materialized worktree directory"
                        ))
                    })?;
                (Some(slot), wt, format!("branch_worktree:b{bidx}"))
            }
            None => (None, run.workspace_dir.clone(), "workspace".to_owned()),
        };

        let entrypoint = match params.entrypoint_path.as_deref() {
            Some(ep) => normalize_strict_relative_path(ep)
                .map_err(|e| ApiError::InvalidInput(format!("pre_gate_rejected: {e}")))?,
            None => sanitized[0].clone(),
        };
        let (source_manifest, raw_snapshots) =
            ArtifactManifest::from_directory_strict(&source_root, &sanitized, Some(&entrypoint))
                .map_err(|e| ApiError::InvalidInput(format!("pre_gate_rejected: {e}")))?;

        let mut candidate_files = BTreeMap::new();
        for (rel, bytes) in &raw_snapshots {
            let text = String::from_utf8(bytes.clone()).map_err(|e| {
                ApiError::InvalidInput(format!(
                    "pre_gate_rejected: candidate file '{rel}' is not valid UTF-8: {e}"
                ))
            })?;
            candidate_files.insert(rel.clone(), text);
        }
        let entry_code = candidate_files
            .get(&entrypoint)
            .cloned()
            .unwrap_or_default();
        let sha = canonical_files_sha256(&candidate_files, &entry_code);

        // Compute `expected_execution_manifest` (incorporating external runtime artifacts like `pdb.txt` if staged).
        let expected_execution_manifest = if let Some(ref ext_dir_raw) = params.external_runtime_dir
        {
            let allowed_roots = vec![run.workspace_dir.clone(), run.output_dir.clone()];
            let ext_dir = super::synthesis::resolve_contained_dir_in_roots(
                &allowed_roots,
                Path::new(ext_dir_raw),
                "external_runtime_dir",
            )?;
            let ext_manifest =
                ArtifactManifest::scan_runtime_directory(&ext_dir, None).map_err(|e| {
                    ApiError::InvalidInput(format!(
                        "pre_gate_rejected: failed scanning external_runtime_dir {}: {e}",
                        ext_dir.display()
                    ))
                })?;
            let mut merged_map: BTreeMap<String, ManifestEntry> = source_manifest
                .entries
                .iter()
                .map(|e| (e.relative_path.clone(), e.clone()))
                .collect();
            for e in ext_manifest.entries {
                merged_map.insert(e.relative_path.clone(), e);
            }
            ArtifactManifest::from_entries(
                merged_map.into_values().collect(),
                Some(entrypoint.clone()),
            )
            .map_err(|e| ApiError::InvalidInput(format!("pre_gate_rejected: {e}")))?
        } else {
            source_manifest.clone()
        };

        // 6. Strict `tpe_trial_id` lifecycle & parameter tamper check (`Section 6.2`, `E15`).
        let mut resolved_tpe_trial_id = params.tpe_trial_id;
        let mut bound_tpe_trial: Option<TpeTrial> = None;
        let mut tpe_param_rebound = false;
        if let Some(tid) = params.tpe_trial_id {
            let all_trials = run.handle.list_tpe_trials().await?;
            let trial = all_trials
                .iter()
                .find(|t| t.trial_id == tid)
                .cloned()
                .ok_or_else(|| {
                    ApiError::InvalidInput(format!(
                        "invalid_tpe_trial: trial_id {tid} does not exist in run {}",
                        params.run_id
                    ))
                })?;
            bound_tpe_trial = Some(trial.clone());
            if trial.state != EvalStatus::Pending {
                return Err(ApiError::InvalidInput(format!(
                    "tpe_trial_already_closed: trial_id {tid} is already settled ({:?}) and cannot be re-evaluated",
                    trial.state
                )));
            }
            if trial.params.is_empty() || !trial.params.keys().all(|k| is_valid_param_identifier(k))
            {
                return Err(ApiError::InvalidInput(format!(
                    "invalid_tpe_trial: trial_id {tid} contains invalid parameter identifiers; close via brachis_evaluate(action=\"review_measurement\")"
                )));
            }

            let mut combined_param_src = String::new();
            for content in candidate_files.values() {
                if content.contains("EVOLVE-PARAM(") {
                    combined_param_src.push_str(content);
                    combined_param_src.push('\n');
                }
            }
            if !combined_param_src.is_empty() {
                let schema = parse_evolve_params(&combined_param_src)
                    .map_err(|e| ApiError::InvalidInput(format!("pre_gate_rejected: {e}")))?;
                if !schema.bindings.is_empty() {
                    let space = SearchSpace::from_tpe_space(
                        schema.space.clone(),
                        schema.conditions.clone(),
                    )
                    .map_err(|e| ApiError::InvalidInput(format!("pre_gate_rejected: {e}")))?;

                    let mut actual_params = BTreeMap::new();
                    for b in &schema.bindings {
                        actual_params.insert(b.name.clone(), b.initial_value.clone());
                    }
                    if let Err(oob_err) = space.validate_trial_params(&actual_params) {
                        let _closed = run
                            .handle
                            .close_invalid_tpe_trial(
                                tid,
                                format!("out_of_bounds_candidate_params: {oob_err}"),
                            )
                            .await;
                        return Err(ApiError::InvalidInput(format!(
                            "pre_gate_rejected: out_of_bounds_tpe_param on trial_id {tid}: {oob_err}"
                        )));
                    }

                    let mismatched = trial.params.iter().any(|(name, expected_val)| {
                        schema.is_active(name, &actual_params)
                            && actual_params.get(name).is_some_and(|actual_val| {
                                !json_values_match(actual_val, expected_val)
                            })
                    });
                    if mismatched {
                        // Close original trial without polluting surrogate (`E15`) and re-register
                        // a fresh trial carrying the actual candidate parameters (`Section 6.2`).
                        let _closed = run
                            .handle
                            .close_invalid_tpe_trial(
                                tid,
                                "param_mismatch_superseded_by_re_registered_trial".to_owned(),
                            )
                            .await?;
                        let next_tid = all_trials
                            .iter()
                            .map(|t| t.trial_id)
                            .max()
                            .unwrap_or(0)
                            .saturating_add(1);
                        let fresh_trial = TpeTrial {
                            trial_id: next_tid,
                            params: actual_params,
                            score: None,
                            state: EvalStatus::Pending,
                        };
                        run.handle
                            .persistence()
                            .upsert_tpe_trial(
                                run.handle.run_id().clone(),
                                fresh_trial.clone(),
                                None,
                            )
                            .await?;
                        resolved_tpe_trial_id = Some(next_tid);
                        bound_tpe_trial = Some(fresh_trial);
                        tpe_param_rebound = true;
                    }
                }
            }
        }

        let prev = run.handle.status().await?;
        let parent_id = match explicit_parent_id {
            Some(pid) => Some(pid),
            None => issued_ticket
                .as_ref()
                .and_then(|t| t.parent_id)
                .or_else(|| {
                    active_branch_slot
                        .as_ref()
                        .and_then(|s| s.head_candidate_id)
                })
                .or(prev.best_candidate_id)
                .or(run
                    .handle
                    .search_archive(CandidateQuery {
                        order_by_recent: true,
                        limit: 1,
                        ..Default::default()
                    })
                    .await?
                    .into_iter()
                    .next()
                    .map(|p| p.id)),
        };
        let parent = match parent_id {
            Some(pid) => run.handle.inspect_program(pid).await?,
            None => None,
        };
        let (_, added_lines, removed_lines) =
            compute_multifile_diff(parent.as_ref(), &candidate_files, &entry_code);

        let (_code_bytes, code_kb_raw, main_kb_raw, file_count_raw) =
            compute_code_size_metrics(&entry_code, &candidate_files, Some(&entrypoint));
        let parent_main_kb = parent.as_ref().map(|p| {
            compute_code_size_metrics(&p.code, &p.candidate_files, p.entrypoint_path.as_deref()).2
        });
        // Warn on either substantial entrypoint growth (>2 KiB) or measured compile-tax >= 18%
        // (combined in `build_evaluate_output_from_commit`).
        let compile_tax_warning = parent_main_kb.is_some_and(|pm| main_kb_raw - pm > 2.0);

        let tier_override = params.tier.map(TierArg::into_eval_tier);
        let live_islands = run.handle.island_count().await;
        let inferred_island = if params.island_id.is_none()
            && issued_ticket.is_none()
            && active_branch_slot.is_none()
        {
            if let Some(parent_island) = parent
                .as_ref()
                .map(|p| p.island_id.index())
                .filter(|&i| i > 0)
            {
                Some(parent_island)
            } else if live_islands > 1 && params.paradigm.is_some() && prev.total_evaluations > 0 {
                prev.islands
                    .iter()
                    .filter(|d| d.island_id.index() > 0)
                    .min_by_key(|d| (d.size, d.island_id.index()))
                    .map(|d| d.island_id.index())
            } else {
                None
            }
        } else {
            None
        };
        let island = params
            .island_id
            .or_else(|| issued_ticket.as_ref().map(|t| t.island_id.index()))
            .or_else(|| active_branch_slot.as_ref().map(|s| s.island_id.index()))
            .or(inferred_island)
            .unwrap_or(0)
            .min(live_islands.saturating_sub(1));
        let variation_op = issued_ticket
            .as_ref()
            .map_or(VariationOpKind::Manual, |t| t.variation_op);
        let search_mode_core = params
            .search_mode
            .map(SearchModeArg::into_core)
            .or_else(|| issued_ticket.as_ref().map(|t| t.search_mode));
        let parsed_mcts_id = params
            .mcts_node_id
            .as_deref()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .or_else(|| issued_ticket.as_ref().and_then(|t| t.mcts_node_id));

        let mut metadata = BTreeMap::new();
        if let Some(t_arg) = params.tier {
            metadata.insert(
                "tier".to_owned(),
                Value::String(format!("{:?}", t_arg.into_eval_tier())),
            );
            if t_arg == TierArg::Medium {
                metadata.insert(
                    "requested_tier".to_owned(),
                    Value::String("medium".to_owned()),
                );
            }
        }
        if let Some(ref th) = params.thought {
            metadata.insert("thought".to_owned(), Value::String(th.clone()));
        }
        if let Some(ref cm) = params.change_manifest {
            let valid = cm
                .clone()
                .into_core_with_polarity(true)
                .map_err(|e| ApiError::InvalidInput(format!("pre_gate_rejected: {e}")))?;
            if let Ok(v) = serde_json::to_value(valid) {
                metadata.insert("change_manifest".to_owned(), v);
            }
        }
        if let Some(ref sd) = params.semantic_delta
            && let Ok(v) = serde_json::to_value(sd.clone().into_core())
        {
            metadata.insert("semantic_delta".to_owned(), v);
        }
        if let Some(ref raw_op) = params.executed_operator {
            let trimmed = raw_op.trim();
            let parsed = brachis_core::supernet::ALL_OPERATORS
                .iter()
                .copied()
                .find(|op| op.as_str() == trimmed)
                .ok_or_else(|| {
                    let valid: Vec<&str> = brachis_core::supernet::ALL_OPERATORS
                        .iter()
                        .map(brachis_core::supernet::OperatorNode::as_str)
                        .collect();
                    ApiError::InvalidInput(format!(
                        "pre_gate_rejected: unknown executed_operator {trimmed:?}; valid operators: {}",
                        valid.join(", ")
                    ))
                })?;
            metadata.insert(
                "executed_supernet_operator".to_owned(),
                Value::String(parsed.as_str().to_owned()),
            );
        }
        metadata.insert(
            "source_hash".to_owned(),
            Value::String(source_manifest.manifest_hash.clone()),
        );
        if params.require_verified_manifest || params.external_runtime_dir.is_some() {
            if let Ok(mf_json) = serde_json::to_value(&expected_execution_manifest) {
                metadata.insert("expected_execution_manifest".to_owned(), mf_json);
            }
            metadata.insert(
                "require_verified_execution_manifest".to_owned(),
                Value::Bool(params.require_verified_manifest),
            );
        }
        if params.is_artifact_retest {
            metadata.insert("is_artifact_retest".to_owned(), Value::Bool(true));
        }

        let mut prop = Self::make_proposal(ProposalDraft {
            parent_id,
            secondary_parent_ids,
            island,
            op: variation_op,
            code: entry_code,
            desc: params.hypothesis.clone(),
            candidate_files,
            entrypoint_path: Some(entrypoint),
            paradigm: params.paradigm.clone(),
            search_mode: search_mode_core,
            ticket_id: params.ticket_id.clone(),
            branch_index,
            mcts_node_id: parsed_mcts_id,
            tpe_trial_id: resolved_tpe_trial_id,
            require_structural_change: params.require_structural_change.unwrap_or(false),
            thought: params.thought.clone(),
            metadata,
        });
        if let Some(bt) = bound_tpe_trial {
            prop.tpe_trial = Some(bt);
        }

        let compliance_audit = run.handle.audit_proposal_compliance(&prop).await;
        let compliance_warnings = if compliance_audit.has_marshal_or_blob_loader
            || compliance_audit.has_generated_header
            || compliance_audit.estimated_authorship_ratio < 0.50
        {
            let mut w = compliance_audit.findings;
            w.push(format!(
                "estimated_authorship_ratio={:.1}%",
                compliance_audit.estimated_authorship_ratio * 100.0
            ));
            w
        } else {
            Vec::new()
        };

        let parent_score = parent
            .as_ref()
            .and_then(|p| p.eval_report.as_ref())
            .and_then(|r| r.primary_score);
        let include_revision = params.request_id.is_some()
            || params.expected_revision.is_some()
            || params.lease_epoch.is_some();
        let active_lease_epoch = ctrl_opt.as_ref().map_or(0, |c| c.lease_epoch);
        let build_ctx = Arc::new(EvalSettlementBuildCtx {
            run_id: params.run_id.clone(),
            parent_id,
            parent_score,
            prev_best: prev.best_score,
            compile_tax_warning,
            file_count: file_count_raw as usize,
            code_kb: round_dp(code_kb_raw, 2),
            main_kb: round_dp(main_kb_raw, 2),
            sha256: sha,
            added_lines,
            removed_lines,
            compliance_warnings,
            source_root_label,
            explicit_tier: params.tier.is_some(),
            require_verified_manifest: params.require_verified_manifest,
            has_external_runtime_dir: params.external_runtime_dir.is_some(),
            source_hash: source_manifest.manifest_hash.clone(),
            expected_execution_hash: expected_execution_manifest.manifest_hash.clone(),
            resolved_tpe_trial_id,
            tpe_param_rebound,
            ticket_id: params.ticket_id.clone(),
            request_id: params.request_id.clone(),
            client_id: params.client_id.clone(),
            request_hash: req_hash,
            expected_revision: params.expected_revision,
            lease_epoch: active_lease_epoch,
        });
        let captured_out: Arc<std::sync::Mutex<Option<EvaluateOutput>>> =
            Arc::new(std::sync::Mutex::new(None));
        let captured_out_cl = Arc::clone(&captured_out);
        let build_ctx_cl = Arc::clone(&build_ctx);
        let rid_for_att = run.handle.run_id().clone();

        let settlement_builder: SettlementBuilder =
            Box::new(move |prog, final_rep, _decision, acceptance, commit_res| {
                let (out_template, act_h, is_retest) =
                    build_evaluate_output_from_commit(&build_ctx_cl, Some(prog), commit_res);
                if let Ok(mut slot) = captured_out_cl.lock() {
                    *slot = Some(out_template.clone());
                }
                let now = Utc::now();
                let cand_id = commit_res.candidate_id;
                let status_ok = final_rep.status == EvalStatus::Passed;
                let valid_meas = acceptance.valid_measurement;
                let att_row = EvaluationAttemptRow {
                    attempt_id: format!("att_{cand_id}"),
                    evaluation_id: format!("eval_{cand_id}"),
                    run_id: rid_for_att,
                    ticket_id: build_ctx_cl.ticket_id.clone(),
                    candidate_id: cand_id,
                    baseline_id: build_ctx_cl.parent_id,
                    trial_id: build_ctx_cl.resolved_tpe_trial_id,
                    source_hash: build_ctx_cl.source_hash.clone(),
                    build_hash: None,
                    expected_execution_hash: build_ctx_cl.expected_execution_hash.clone(),
                    actual_execution_hash: act_h.clone(),
                    manifest_verified: act_h.as_deref()
                        == Some(build_ctx_cl.expected_execution_hash.as_str()),
                    is_retest,
                    protocol_hash: "default_protocol".to_owned(),
                    job_id: None,
                    lease_epoch: build_ctx_cl.lease_epoch,
                    requested_tier: final_rep.requested_eval_tier(),
                    stage_reached: final_rep.stage_reached(),
                    effective_tier: Some(final_rep.effective_eval_tier()),
                    stop_reason: final_rep.stop_reason(),
                    job_status: if status_ok {
                        ExternalJobState::Succeeded
                    } else {
                        ExternalJobState::Failed
                    },
                    measurement_state: if valid_meas {
                        MeasurementLifecycleState::Valid
                    } else {
                        MeasurementLifecycleState::Invalid
                    },
                    settled: true,
                    evidence: serde_json::json!({ "score": final_rep.primary_score }),
                    created_at: now,
                    updated_at: now,
                };
                let request_receipt =
                    build_ctx_cl
                        .request_id
                        .as_ref()
                        .map(|req_id| PendingReceiptCommit {
                            request_id: req_id.clone(),
                            caller_id: build_ctx_cl.client_id.clone(),
                            request_hash: build_ctx_cl.request_hash.clone(),
                            response_template: serde_json::to_value(&out_template)
                                .unwrap_or(serde_json::Value::Null),
                        });
                LedgerSettlementCommit {
                    expected_revision: build_ctx_cl.expected_revision,
                    attempt_row: Some(att_row),
                    evidence_hash: None,
                    measurement_id: None,
                    receipt_id_for_attempt: build_ctx_cl.request_id.clone(),
                    event_type: Some("candidate_committed".to_owned()),
                    event_object_id: Some(cand_id.to_string()),
                    event_payload: None,
                    request_receipt,
                }
            });

        let audit_ctx = super::ROBUST_AUDIT_CTX.try_with(Arc::clone).ok();
        let probe_prop = audit_ctx.as_ref().map(|_| prop.clone());
        let cancel_for_probe = cancel_flag.clone();
        let primary_start = std::time::Instant::now();

        let (res, bundle_receipt) = run
            .handle
            .evaluate_and_commit_cancellable_with_settlement(
                prop,
                None,
                tier_override,
                cancel_flag,
                Some(settlement_builder),
            )
            .await?;
        let primary_wall_ms = primary_start.elapsed().as_secs_f64() * 1000.0;

        if let Some(ctx) = audit_ctx {
            let mut audit_input =
                build_robust_audit_input(&res.report, Some(primary_wall_ms), None, None);
            // On `t3_full_bench` with `robust_audit=true`, trigger a real second verification
            // probe execution when the primary pass produced fewer than 2 determinism samples,
            // serialized under `run.exclusive_eval_lock` and honoring `cancel_flag`.
            let cancelled = cancel_for_probe
                .as_ref()
                .is_some_and(|f| f.load(AtomicOrdering::SeqCst));
            if !cancelled
                && ctx.is_t3_full_bench
                && res.report.status == EvalStatus::Passed
                && audit_input.determinism_samples.len() < 2
                && let Some(mut second_prop) = probe_prop
                && let Some(evaluator) = self.resolve_run_evaluator(&run)
            {
                let _probe_lock = if _exclusive_guard.is_none() {
                    Some(run.exclusive_eval_lock.lock().await)
                } else {
                    None
                };
                if !cancel_for_probe
                    .as_ref()
                    .is_some_and(|f| f.load(AtomicOrdering::SeqCst))
                {
                    second_prop.id = CandidateId::new();
                    let sb_handle = SandboxHandle {
                        id: format!("robust-probe-{}", second_prop.id),
                        worktree_path: source_root.clone(),
                        branch: None,
                        base_oid: GitOid::new("HEAD"),
                        created_at: Utc::now(),
                    };
                    let probe_start = std::time::Instant::now();
                    let probe_tier = res.report.tier;
                    match evaluator
                        .evaluate(&second_prop, &sb_handle, probe_tier)
                        .await
                    {
                        Ok(probe_rep) => {
                            let probe_wall_ms = probe_start.elapsed().as_secs_f64() * 1000.0;
                            audit_input = build_robust_audit_input(
                                &res.report,
                                Some(primary_wall_ms),
                                Some(&probe_rep),
                                Some(probe_wall_ms),
                            );
                        }
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                "robust_audit secondary verification probe failed"
                            );
                        }
                    }
                }
            }
            if let Ok(mut slot) = ctx.captured.lock() {
                *slot = Some(audit_input);
            }
        }

        if let Some(ref th) = params.thought {
            let _updated = run.handle.update_mcts_thought(res.candidate_id, th).await;
        }

        let mut output = match captured_out.lock().ok().and_then(|mut s| s.take()) {
            Some(built) => built,
            None => {
                let stored_prog = run.handle.inspect_program(res.candidate_id).await?;
                build_evaluate_output_from_commit(&build_ctx, stored_prog.as_ref(), &res).0
            }
        };
        if include_revision {
            output.committed_revision = Some(bundle_receipt.committed_revision);
        }
        output.gap_ratio_eta = run
            .handle
            .task_profile_snapshot()
            .await
            .and_then(|tp| tp.gap_ratio_eta)
            .filter(|v| v.is_finite())
            .map(|v| round_dp(v, 3));
        let stones = run.handle.top_stepping_stones(3).await;
        output.top_stepping_stones = stones
            .iter()
            .map(|p| SteppingStoneSummary {
                id: p.id.to_string(),
                score: p
                    .eval_report
                    .as_ref()
                    .and_then(|r| r.primary_score)
                    .or_else(|| p.metrics.get("combined_score").copied())
                    .filter(|s| s.is_finite())
                    .map(|s| round_dp(s, 4)),
                generation: p.generation,
                paradigm: p.paradigm.clone(),
                source_uri: format!("brachis://runs/{}/programs/{}/source", params.run_id, p.id),
            })
            .collect();
        output.recommended_recombination = run.handle.recommended_recombination().await;
        output.pending_confirm_ids = run
            .handle
            .pending_confirm_candidates()
            .await
            .into_iter()
            .map(|c| c.candidate_id.to_string())
            .collect();
        let mirage = run.handle.proxy_mirage_state().await;
        output.proxy_mirage_detected = mirage.mirage_detected;
        output.proxy_mirage_events =
            (mirage.mirage_events > 0 || mirage.mirage_detected).then_some(mirage.mirage_events);
        enforce_evaluate_token_budget(&mut output);

        let cid = output.candidate_id.clone();
        let post_grid = run.handle.branch_grid_state().await;
        let branch_incubating = branch_index
            .and_then(|idx| post_grid.get(idx))
            .is_some_and(|slot| slot.is_incubating());
        record_eval_paradigm_outcome(EvalParadigmContext {
            handle: &run.handle,
            run_id: &params.run_id,
            paradigm: params.paradigm,
            search_mode: search_mode_core,
            hypothesis: params.hypothesis,
            candidate_id: &cid,
            res: &res,
            prev_best: prev.best_score,
            branch_incubating,
        })
        .await;

        Ok(output)
    }
}

/// Builds a [`brachis_sandbox::RobustAuditInput`] strictly from real measured evaluation evidence
/// (never comparing a scalar score to itself or mixing heterogeneous metrics).
pub(crate) fn build_robust_audit_input(
    primary: &EvalReport,
    primary_wall_ms: Option<f64>,
    probe: Option<&EvalReport>,
    probe_wall_ms: Option<f64>,
) -> brachis_sandbox::RobustAuditInput {
    let raw = primary.evidence.raw_json.as_ref();

    // 1. Real determinism + dual-timer samples from explicit repeat telemetry or primary+probe runs.
    let mut determinism_samples = extract_explicit_determinism_samples(raw);
    if determinism_samples.len() < 2 {
        determinism_samples.clear();
        if let Some(s1) = extract_determinism_sample(primary, primary_wall_ms) {
            determinism_samples.push(s1);
        }
        if let Some(p2) = probe
            && let Some(s2) = extract_determinism_sample(p2, probe_wall_ms)
        {
            determinism_samples.push(s2);
        }
    }

    // 2. Real multi-shape / multi-case sweep samples (never comparing `score` to itself).
    let shape_samples = extract_shape_samples(primary, probe);

    // 3. Strictly homogeneous per-case numeric outputs (never mixing code_bytes/median_ms/score).
    let outputs = extract_homogeneous_outputs(primary);

    // 4. Held-out OOS split metrics when reported.
    let held_out_split = extract_held_out_split(primary);

    // 5. Metamorphic relation pairs when reported.
    let metamorphic_pairs = extract_metamorphic_pairs(raw);

    brachis_sandbox::RobustAuditInput {
        shape_samples,
        outputs,
        metamorphic_pairs,
        held_out_split,
        determinism_samples,
    }
}

fn extract_explicit_determinism_samples(
    raw: Option<&Value>,
) -> Vec<brachis_sandbox::DeterminismSample> {
    let Some(arr) = raw
        .and_then(|v| {
            v.get("determinism_samples")
                .or_else(|| v.get("repeat_runs"))
        })
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            let wall_ms = item
                .get("wall_ms")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)?;
            let cpu_ms = item
                .get("cpu_ms")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)?;
            let output_bytes = if let Some(bytes) = item
                .get("output_bytes")
                .and_then(Value::as_array)
                .and_then(|a| {
                    a.iter()
                        .map(|x| x.as_u64().and_then(|u| u8::try_from(u).ok()))
                        .collect::<Option<Vec<u8>>>()
                }) {
                bytes
            } else if let Some(s) = item
                .get("output")
                .or_else(|| item.get("stdout"))
                .and_then(Value::as_str)
            {
                s.as_bytes().to_vec()
            } else {
                item.to_string().into_bytes()
            };
            Some(brachis_sandbox::DeterminismSample {
                output_bytes,
                wall_ms,
                cpu_ms,
            })
        })
        .collect()
}

fn extract_determinism_sample(
    report: &EvalReport,
    measured_wall_ms: Option<f64>,
) -> Option<brachis_sandbox::DeterminismSample> {
    let raw = report.evidence.raw_json.as_ref();
    let wall_ms = raw
        .and_then(|v| v.get("wall_ms").and_then(Value::as_f64))
        .or_else(|| {
            raw.and_then(|v| v.get("container_wall_time_us").and_then(Value::as_f64))
                .map(|us| us / 1000.0)
        })
        .or_else(|| report.measurements.scalar_scores.get("wall_ms").copied())
        .or_else(|| (report.duration_ms > 0).then_some(report.duration_ms as f64))
        .or(measured_wall_ms)
        .filter(|v| v.is_finite() && *v > 0.0)?;
    let cpu_ms = raw
        .and_then(|v| v.get("cpu_ms").and_then(Value::as_f64))
        .or_else(|| report.measurements.scalar_scores.get("cpu_ms").copied())
        .or_else(|| {
            raw.and_then(|v| v.get("total_cpu_us").and_then(Value::as_f64))
                .map(|us| us / 1000.0)
        })
        .or_else(|| {
            raw.and_then(|v| v.get("container_child_cpu_us").and_then(Value::as_f64))
                .map(|us| us / 1000.0)
        })
        .or(report.measurements.runtime_ms)
        .filter(|v| v.is_finite() && *v >= 0.0)?;
    Some(brachis_sandbox::DeterminismSample {
        output_bytes: canonical_determinism_output_bytes(report),
        wall_ms,
        cpu_ms,
    })
}

fn is_noisy_timing_key(key: &str) -> bool {
    let low = key.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "combined_score"
            | "primary_score"
            | "score"
            | "compile_tax_ms"
            | "per_instance_cost_ms"
            | "instance_costs"
            | "phase_breakdown_ms"
            | "paired_candidate_samples"
            | "paired_baseline_samples"
            | "minor_page_faults"
            | "major_page_faults"
            | "hw_instructions"
            | "hw_cycles"
            | "max_rss_bytes"
            | "evaluated_at"
            | "timestamp"
            | "samples"
            | "dev_passes"
            | "abba_optional_stopping"
            | "abba_pairs"
            | "e_value"
            | "futility_e_value"
            | "sequential_e_value"
            | "online_fdr_e_value"
            | "online_fdr_threshold"
            | "paired_rounds"
            | "yuen_t"
            | "welch_t"
            | "wilcoxon_w"
            | "hodges_lehmann"
    ) || low.starts_with("abba_")
        || low.starts_with("paired_")
        || low.starts_with("timing_")
        || low.starts_with("confidence_")
        || low.ends_with("_ms")
        || low.ends_with("_us")
        || low.ends_with("_ns")
        || low.ends_with("_sec")
        || low.ends_with("_pct")
}

fn strip_noisy_timing_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut clean = serde_json::Map::new();
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for k in keys {
                if !is_noisy_timing_key(k) {
                    clean.insert(k.clone(), strip_noisy_timing_value(&map[k]));
                }
            }
            Value::Object(clean)
        }
        other => other.clone(),
    }
}

fn canonical_determinism_output_bytes(report: &EvalReport) -> Vec<u8> {
    const EXPLICIT_DIGEST_KEYS: &[&str] =
        &["output_digest", "answer_sha256", "deterministic_outputs"];
    for key in EXPLICIT_DIGEST_KEYS {
        if let Some(val) = report.evidence.raw_json.as_ref().and_then(|v| v.get(*key))
            && !val.is_null()
        {
            if let Some(s) = val.as_str() {
                if !s.is_empty() {
                    return s.as_bytes().to_vec();
                }
            } else if let Ok(bytes) = serde_json::to_vec(val) {
                return bytes;
            }
        }
        if let Some(s) = report
            .evidence
            .artifacts
            .get(*key)
            .or_else(|| report.measurements.artifacts.get(*key))
            .filter(|s| !s.is_empty())
        {
            return s.as_bytes().to_vec();
        }
    }
    let trimmed = report.evidence.stdout.trim();
    if !trimmed.is_empty() {
        if let Ok(parsed @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
            let cleaned = strip_noisy_timing_value(&parsed);
            if let Ok(bytes) = serde_json::to_vec(&cleaned) {
                return bytes;
            }
        }
        return trimmed.as_bytes().to_vec();
    }
    let non_timing_scalars: BTreeMap<&str, f64> = report
        .measurements
        .scalar_scores
        .iter()
        .filter(|(k, v)| !is_noisy_timing_key(k) && v.is_finite())
        .map(|(k, &v)| (k.as_str(), round_dp(v, 6)))
        .collect();
    let canonical = serde_json::json!({
        "status": format!("{:?}", report.status),
        "scalars": non_timing_scalars,
    });
    serde_json::to_vec(&canonical).unwrap_or_default()
}

fn extract_shape_samples(
    primary: &EvalReport,
    _probe: Option<&EvalReport>,
) -> Vec<brachis_sandbox::ShapeRunSample> {
    let raw = primary.evidence.raw_json.as_ref();
    if let Some(arr) = raw
        .and_then(|v| v.get("shape_samples"))
        .and_then(Value::as_array)
    {
        let parsed: Vec<brachis_sandbox::ShapeRunSample> = arr
            .iter()
            .filter_map(|v| serde_json::from_value(v.clone()).ok())
            .collect();
        if parsed.len() >= 2 {
            return parsed;
        }
    }
    let primary_ok = primary.status == EvalStatus::Passed;
    let extract_f64_map = |val: &Value| -> BTreeMap<String, f64> {
        val.as_object()
            .map(|m| {
                m.iter()
                    .filter_map(|(k, v)| {
                        v.as_f64().filter(|x| x.is_finite()).map(|x| (k.clone(), x))
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    if primary.measurements.per_task_scores.len() >= 2
        && let Some(ref_map) = raw
            .and_then(|v| {
                v.get("expected_per_task_scores")
                    .or_else(|| v.get("reference_scores"))
            })
            .map(extract_f64_map)
    {
        let paired: Vec<brachis_sandbox::ShapeRunSample> = primary
            .measurements
            .per_task_scores
            .iter()
            .filter(|(_, v)| v.is_finite())
            .filter_map(|(label, &actual)| {
                let &expected = ref_map.get(label)?;
                Some(brachis_sandbox::ShapeRunSample {
                    label: label.clone(),
                    ok: primary_ok,
                    expected,
                    actual,
                })
            })
            .collect();
        if paired.len() >= 2 {
            return paired;
        }
    }
    Vec::new()
}

fn extract_homogeneous_outputs(primary: &EvalReport) -> Vec<f64> {
    if let Some(arr) = primary
        .evidence
        .raw_json
        .as_ref()
        .and_then(|v| v.get("outputs"))
        .and_then(Value::as_array)
    {
        let vals: Vec<f64> = arr.iter().filter_map(Value::as_f64).collect();
        if vals.len() >= 2 {
            return vals;
        }
    }
    if primary.measurements.per_task_scores.len() >= 2 {
        return primary
            .measurements
            .per_task_scores
            .values()
            .copied()
            .collect();
    }
    if primary.measurements.per_instance_cost_ms.len() >= 2 {
        return primary
            .measurements
            .per_instance_cost_ms
            .values()
            .copied()
            .collect();
    }
    if let Some(obj) = primary
        .evidence
        .raw_json
        .as_ref()
        .and_then(|v| v.get("instance_costs"))
        .and_then(Value::as_object)
    {
        let vals: Vec<f64> = obj.values().filter_map(Value::as_f64).collect();
        if vals.len() >= 2 {
            return vals;
        }
    }
    Vec::new()
}

fn extract_held_out_split(primary: &EvalReport) -> brachis_sandbox::HeldOutSplitInput {
    let raw = primary.evidence.raw_json.as_ref();
    if let Some(split_val) = raw.and_then(|v| v.get("held_out_split"))
        && let Ok(parsed) =
            serde_json::from_value::<brachis_sandbox::HeldOutSplitInput>(split_val.clone())
    {
        return parsed;
    }
    let scalars = &primary.measurements.scalar_scores;
    let train_error = raw
        .and_then(|v| v.get("train_error").and_then(Value::as_f64))
        .or_else(|| scalars.get("train_error").copied())
        .unwrap_or(0.0);
    let held_out_error = raw
        .and_then(|v| {
            v.get("held_out_error")
                .or_else(|| v.get("oos_error"))
                .and_then(Value::as_f64)
        })
        .or_else(|| {
            scalars
                .get("held_out_error")
                .or_else(|| scalars.get("oos_error"))
                .copied()
        })
        .unwrap_or(0.0);
    let held_out_cases = raw
        .and_then(|v| {
            v.get("held_out_cases")
                .or_else(|| v.get("oos_cases"))
                .and_then(Value::as_u64)
        })
        .or_else(|| {
            scalars
                .get("held_out_cases")
                .or_else(|| scalars.get("oos_cases"))
                .filter(|v| v.is_finite() && **v >= 0.0)
                .map(|v| *v as u64)
        })
        .unwrap_or(0) as usize;
    brachis_sandbox::HeldOutSplitInput {
        train_error,
        held_out_error,
        held_out_cases,
    }
}

fn extract_metamorphic_pairs(raw: Option<&Value>) -> Vec<brachis_sandbox::MetamorphicPair> {
    raw.and_then(|v| v.get("metamorphic_pairs"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|item| serde_json::from_value(item.clone()).ok())
                .collect()
        })
        .unwrap_or_default()
}
