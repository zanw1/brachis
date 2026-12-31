//! Implementation of `brachis_capabilities`, `brachis_freeze_proposal`,
//! `brachis_commit_external_result`, `brachis_get_receipt`, `brachis_events_since`,
//! and unified write-lease / strict-external-mode guards (`Plan 03 Sections 1–4`, `R01–R14`).

use std::collections::BTreeMap;

use brachis_core::eval::contract::{
    canonical_payload_hash, engine_build_metadata, runtime_process_identity,
};
use brachis_core::eval::manifest::normalize_strict_relative_path;
use brachis_core::governor::{
    CommitExternalResultRequest, FreezeProposalRequest, MEASUREMENT_TRUST_KEY,
    MeasurementTrustState,
};
use brachis_core::storage::{
    RequestReceiptRow, UsageLedgerSummary, VerifiedWriteAccess, WriteAccessCategory,
    WriteAccessRequest, ensure_run_control, get_run_control, get_run_external_binding,
    insert_request_receipt, list_run_events_since, lookup_or_verify_receipt,
    lookup_receipt_flexible, verify_run_write_access,
};
use chrono::Utc;

use super::{EngineMcpBackend, ManagedRun, read_workspace_files};
use crate::backend::BackendError;
use crate::server::check_binary_staleness;
use crate::types::*;

pub(super) fn usage_summary_to_dto(u: &UsageLedgerSummary) -> UsageSummaryDto {
    UsageSummaryDto {
        known_total_cost_usd: u.known_total_cost_usd,
        actual_cost_usd: u.actual_cost_usd,
        estimated_cost_usd: u.estimated_cost_usd,
        list_cost_usd: u.list_cost_usd,
        failed_attempt_cost_usd: u.failed_attempt_cost_usd,
        failed_attempt_events: u.failed_attempt_events as u64,
        zero_cost_events: u.zero_cost_events as u64,
        unknown_cost_events: u.unknown_cost_events as u64,
        total_tokens: u.total_tokens,
        total_events: u.total_events as u64,
        by_source: u
            .by_source
            .iter()
            .map(|(k, v)| (k.clone(), SourceUsageSummaryDto::from(v)))
            .collect(),
    }
}

pub(super) fn compute_tools_catalog_fingerprint() -> (usize, Vec<String>, String) {
    let mut catalog = crate::tools::list_tools();
    catalog.sort_by(|a, b| a.name.cmp(&b.name));
    let tool_names: Vec<String> = catalog.iter().map(|t| t.name.to_string()).collect();
    let entries: Vec<serde_json::Value> = catalog
        .iter()
        .map(|t| {
            serde_json::json!({
                "name": t.name,
                "input_schema": &*t.input_schema,
                "output_schema": t.output_schema.as_deref(),
                "annotations": t.annotations,
            })
        })
        .collect();
    let schema_sha = canonical_payload_hash(&serde_json::Value::Array(entries));
    (catalog.len(), tool_names, schema_sha)
}

fn normalize_optimizer_alias(raw: &str) -> String {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    match norm.as_str() {
        "tpe" => "multivariate_tpe".to_owned(),
        "cma_es" => "cmaes".to_owned(),
        "nsga_ii" | "nsga_2" => "nsga2".to_owned(),
        other => other.to_owned(),
    }
}

impl EngineMcpBackend {
    /// Rejects internal local/Docker evaluation or manual unverified commit entrypoints on
    /// strict `execution_mode = external` runs (`Section 2.2`, `R02`).
    pub(super) async fn ensure_not_strict_external(
        run: &ManagedRun,
        tool_name: &str,
    ) -> Result<(), BackendError> {
        let rid = run.handle.run_id().clone();
        let binding = run
            .handle
            .persistence()
            .query_store(move |s, _| get_run_external_binding(s.connection(), &rid))
            .await?;
        if binding.execution_mode.is_external() {
            return Err(BackendError::InvalidInput(format!(
                "strict_external_mode: tool '{tool_name}' is forbidden on external_evidence_v1 run '{}'; use brachis_freeze_proposal -> brachis_review_measurement(prepare_attempt/reconcile_job) -> brachis_commit_external_result",
                run.handle.run_id()
            )));
        }
        Ok(())
    }

    /// Enforces single-writer lease ownership, TTL expiry, `lease_epoch`, `expected_revision`,
    /// lifecycle state (`Paused`/`Draining`/`Cancelled`/`Completed`), and suspect quarantine
    /// across MCP mutating tools (`Section 4.1`, `R06`, `R08`, `R13`).
    pub(super) async fn verify_mcp_write_guard(
        run: &ManagedRun,
        category: WriteAccessCategory,
        caller_id: Option<&str>,
        lease_epoch: Option<u64>,
        expected_revision: Option<u64>,
    ) -> Result<VerifiedWriteAccess, BackendError> {
        let rid = run.handle.run_id().clone();
        let caller_owned = caller_id.map(str::to_owned);
        run.handle
            .persistence()
            .query_store(move |store, _| {
                let conn = store.connection();
                let has_suspect = store
                    .list_bandit_states(&rid)
                    .ok()
                    .and_then(|rows| {
                        rows.into_iter()
                            .find(|r| r.name == MEASUREMENT_TRUST_KEY)
                            .and_then(|r| {
                                serde_json::from_value::<MeasurementTrustState>(r.state).ok()
                            })
                    })
                    .is_some_and(|ts| !ts.suspect_candidates.is_empty());
                verify_run_write_access(
                    conn,
                    &rid,
                    &WriteAccessRequest {
                        category: Some(category),
                        caller_id: caller_owned.as_deref(),
                        lease_epoch,
                        expected_revision,
                        has_suspect_measurements: has_suspect,
                    },
                )
            })
            .await
            .map_err(|e| BackendError::InvalidInput(e.to_string()))
    }

    /// Looks up a previously committed receipt for `request_id`, verifying payload hash parity.
    pub(super) async fn try_replay_receipt<T: serde::de::DeserializeOwned>(
        run: &ManagedRun,
        request_id: &str,
        request_hash: &str,
    ) -> Result<Option<T>, BackendError> {
        let rid = run.handle.run_id().clone();
        let req_id_cl = request_id.to_owned();
        let req_h_cl = request_hash.to_owned();
        let existing = run
            .handle
            .persistence()
            .query_store(move |s, _| {
                lookup_or_verify_receipt(s.connection(), &rid, &req_id_cl, &req_h_cl)
            })
            .await
            .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
        match existing {
            Some(receipt) => {
                let decoded = serde_json::from_value(receipt.response)
                    .map_err(|e| BackendError::Internal(e.to_string()))?;
                Ok(Some(decoded))
            }
            None => Ok(None),
        }
    }

    /// Persists a committed tool output receipt keyed by `request_id` for idempotent retries.
    pub(super) async fn persist_receipt<T: serde::Serialize>(
        run: &ManagedRun,
        request_id: String,
        caller_id: Option<String>,
        request_hash: String,
        response: &T,
    ) -> Result<(), BackendError> {
        let rid = run.handle.run_id().clone();
        let response_json =
            serde_json::to_value(response).map_err(|e| BackendError::Internal(e.to_string()))?;
        run.handle
            .persistence()
            .execute_tx(move |store, _| {
                let conn = store.connection();
                let ctrl = ensure_run_control(conn, &rid)?;
                insert_request_receipt(
                    conn,
                    &RequestReceiptRow {
                        run_id: rid,
                        request_id,
                        caller_id,
                        request_hash,
                        response: response_json,
                        committed_revision: ctrl.revision,
                        created_at: Utc::now(),
                    },
                )
            })
            .await
            .map_err(|e| BackendError::InvalidInput(e.to_string()))
    }

    pub(super) async fn capabilities_impl(
        &self,
        params: CapabilitiesParams,
    ) -> Result<CapabilitiesOutput, BackendError> {
        let meta = engine_build_metadata();
        let proc_id = runtime_process_identity();
        let (tool_count, tool_names, tools_schema_sha256) = compute_tools_catalog_fingerprint();
        let binary_stale_warning = check_binary_staleness();

        let mut missing_capabilities = Vec::new();
        let mut missing_optimizers = Vec::new();
        let mut incompatibility_reasons = Vec::new();

        if let Some(min_ver) = params.min_contract_version
            && meta.contract_version < min_ver
        {
            incompatibility_reasons.push(format!(
                "contract_version {} < required min_contract_version {min_ver}",
                meta.contract_version
            ));
        }
        for req_cap in &params.required_capabilities {
            let trimmed = req_cap.trim();
            if !trimmed.is_empty()
                && !meta.capabilities.iter().any(|c| c == trimmed)
                && !tool_names.iter().any(|t| t == trimmed)
            {
                missing_capabilities.push(trimmed.to_owned());
            }
        }
        if !missing_capabilities.is_empty() {
            incompatibility_reasons.push(format!(
                "missing required capabilities/tools: {}",
                missing_capabilities.join(", ")
            ));
        }
        for req_opt in &params.required_optimizers {
            let norm = normalize_optimizer_alias(req_opt);
            if !norm.is_empty() && !meta.supported_optimizers.iter().any(|o| o == &norm) {
                missing_optimizers.push(req_opt.clone());
            }
        }
        if !missing_optimizers.is_empty() {
            incompatibility_reasons.push(format!(
                "missing required compiled optimizers: {}",
                missing_optimizers.join(", ")
            ));
        }
        let compatible = incompatibility_reasons.is_empty();
        if !compatible && params.fail_on_incompatible {
            return Err(BackendError::InvalidInput(format!(
                "INCOMPATIBLE_ENGINE_CAPABILITIES: {}",
                incompatibility_reasons.join("; ")
            )));
        }

        Ok(CapabilitiesOutput {
            contract_version: meta.contract_version,
            package_version: meta.package_version,
            engine_build_id: meta.engine_build_id,
            git_head: meta.git_head,
            git_dirty: meta.git_dirty,
            source_tree_sha256: meta.source_tree_sha256,
            build_profile: meta.build_profile,
            target_triple: meta.target_triple,
            compiled_features: meta.compiled_features,
            capabilities: meta.capabilities,
            supported_optimizers: meta.supported_optimizers,
            supported_execution_modes: meta.supported_execution_modes,
            tool_count,
            tool_names,
            tools_schema_sha256,
            process_pid: proc_id.process_pid,
            process_instance_id: proc_id.process_instance_id.clone(),
            started_at_utc: proc_id.started_at_utc.clone(),
            executable_path: proc_id.executable_path.clone(),
            executable_sha256: proc_id.executable_sha256.clone(),
            binary_stale_warning,
            compatible,
            missing_capabilities,
            missing_optimizers,
            incompatibility_reasons,
        })
    }

    pub(super) async fn freeze_proposal_impl(
        &self,
        params: FreezeProposalParams,
    ) -> Result<FreezeProposalOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;

        let issued_ticket = match params.ticket_id.as_deref() {
            Some(tid) => run.handle.resolve_ticket(tid).await,
            None => None,
        };
        let resolved_branch = params
            .branch_index
            .or_else(|| issued_ticket.as_ref().and_then(|t| t.branch_index));

        let mut normalized_paths = Vec::new();
        let candidate_files: BTreeMap<String, String> = if !params.candidate_files.is_empty() {
            let mut map = BTreeMap::new();
            for (raw_rel, content) in params.candidate_files {
                let safe = normalize_strict_relative_path(&raw_rel)
                    .map_err(|e| BackendError::InvalidInput(format!("pre_gate_rejected: {e}")))?;
                map.insert(safe, content);
            }
            map
        } else if !params.candidate_paths.is_empty() {
            for raw_rel in &params.candidate_paths {
                let safe = normalize_strict_relative_path(raw_rel)
                    .map_err(|e| BackendError::InvalidInput(format!("pre_gate_rejected: {e}")))?;
                normalized_paths.push(safe);
            }
            let read_root = if let Some(bidx) = resolved_branch {
                let grid = run.handle.branch_grid_state().await;
                let slot = grid.get(bidx).ok_or_else(|| {
                    BackendError::InvalidInput(format!(
                        "branch_conflict: branch_index {bidx} is not initialized in branch_grid"
                    ))
                })?;
                let wt = slot.worktree_path.clone().ok_or_else(|| {
                    BackendError::InvalidInput(format!(
                        "branch_conflict: branch b{bidx} has no materialized worktree"
                    ))
                })?;
                if !wt.is_dir() {
                    return Err(BackendError::InvalidInput(format!(
                        "branch_conflict: branch b{bidx} worktree directory is missing at {}",
                        wt.display()
                    )));
                }
                wt
            } else {
                run.workspace_dir.clone()
            };
            read_workspace_files(&read_root, &normalized_paths)?
        } else {
            return Err(BackendError::InvalidInput(
                "freeze_proposal requires non-empty candidate_files or candidate_paths".to_owned(),
            ));
        };

        let entrypoint_path = if let Some(ref ep) = params.entrypoint_path {
            normalize_strict_relative_path(ep)
                .map_err(|e| BackendError::InvalidInput(format!("pre_gate_rejected: {e}")))?
        } else if let Some(first_p) = normalized_paths.first() {
            first_p.clone()
        } else if candidate_files.contains_key("main.py") {
            "main.py".to_owned()
        } else {
            candidate_files
                .keys()
                .next()
                .cloned()
                .ok_or_else(|| BackendError::InvalidInput("empty candidate_files".to_owned()))?
        };

        let parent_id = params
            .parent_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let secondary_parent_ids = params
            .secondary_parent_ids
            .iter()
            .map(|s| Self::parse_cid(s))
            .collect::<Result<Vec<_>, _>>()?;
        let generated_runtime_entries = params
            .generated_runtime_entries
            .into_iter()
            .map(ExternalManifestEntryDto::into_wire)
            .collect();

        let receipt = run
            .handle
            .freeze_proposal(FreezeProposalRequest {
                request_id: params.request_id,
                client_id: params.client_id,
                lease_epoch: params.lease_epoch,
                expected_revision: params.expected_revision,
                ticket_id: params.ticket_id,
                tpe_trial_id: params.tpe_trial_id,
                parent_id,
                secondary_parent_ids,
                island_id: params.island_id,
                branch_index: params.branch_index,
                entrypoint_path,
                candidate_files,
                generated_runtime_entries,
                build_hash: params.build_hash,
                protocol_hash: params.protocol_hash,
                paradigm: params.paradigm,
                search_mode: params.search_mode.map(SearchModeArg::into_core),
                hypothesis: params.hypothesis,
                is_seed: params.is_seed,
                thought: params.thought,
            })
            .await
            .map_err(|e| BackendError::InvalidInput(e.to_string()))?;

        let cid_str = receipt.candidate_id.to_string();
        Ok(FreezeProposalOutput {
            source_uri: format!(
                "brachis://runs/{}/programs/{cid_str}/source",
                receipt.run_id
            ),
            run_id: receipt.run_id,
            candidate_id: cid_str,
            parent_id: receipt.parent_id.map(|c| c.to_string()),
            ticket_id: receipt.ticket_id,
            resolved_tpe_trial_id: receipt.resolved_tpe_trial_id,
            tpe_param_rebound: receipt.tpe_param_rebound,
            closed_original_trial_id: receipt.closed_original_trial_id,
            source_hash: receipt.source_hash,
            build_hash: receipt.build_hash,
            expected_execution_hash: receipt.expected_execution_hash,
            protocol_hash: receipt.protocol_hash,
            committed_revision: receipt.committed_revision,
            event_seq: receipt.event_seq,
            idempotent_replay: receipt.idempotent_replay,
        })
    }

    pub(super) async fn commit_external_result_impl(
        &self,
        params: CommitExternalResultParams,
    ) -> Result<CommitExternalResultOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let baseline_id = params
            .baseline_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let phase_breakdown = params.phase_breakdown_ms.clone();
        let compile_tax = params.compile_tax_ms;

        let receipt = run
            .handle
            .commit_external_result(CommitExternalResultRequest {
                request_id: params.request_id,
                client_id: params.client_id,
                lease_epoch: params.lease_epoch,
                expected_revision: params.expected_revision,
                attempt_id: params.attempt_id,
                evaluation_id: params.evaluation_id,
                job_id: params.job_id,
                job_status: params.job_status.into_core(),
                requested_tier: params.requested_tier.map(ExternalTierArg::into_eval_tier),
                stage_reached: params.stage_reached,
                effective_tier: params.effective_tier.map(ExternalTierArg::into_eval_tier),
                stop_reason: params.stop_reason,
                protocol_hash: params.protocol_hash,
                baseline_id,
                primary_score: params.primary_score,
                score_unit: params.score_unit,
                scalar_scores: params.scalar_scores,
                per_task_scores: params.per_task_scores,
                phase_breakdown_ms: params.phase_breakdown_ms,
                compile_tax_ms: params.compile_tax_ms,
                duration_ms: params.duration_ms,
                correctness_passed: params.correctness_passed,
                determinism_passed: params.determinism_passed,
                resource_limits_passed: params.resource_limits_passed,
                candidate_runtime_hash: params.candidate_runtime_hash,
                candidate_runtime_entries: params.candidate_runtime_entries.map(|v| {
                    v.into_iter()
                        .map(ExternalManifestEntryDto::into_wire)
                        .collect()
                }),
                baseline_runtime_hash: params.baseline_runtime_hash,
                baseline_runtime_entries: params.baseline_runtime_entries.map(|v| {
                    v.into_iter()
                        .map(ExternalManifestEntryDto::into_wire)
                        .collect()
                }),
                paired_rounds: params
                    .paired_rounds
                    .into_iter()
                    .map(PairedRoundSampleDto::into_core)
                    .collect(),
                candidate_samples: params.candidate_samples,
                baseline_samples: params.baseline_samples,
                null_model_delta: params.null_model_delta,
                holdout_authorization_id: params.holdout_authorization_id,
                linked_usage_ids: params.linked_usage_ids,
                error_message: params.error_message,
                raw_evidence: params.raw_evidence,
            })
            .await
            .map_err(|e| BackendError::InvalidInput(e.to_string()))?;

        if !phase_breakdown.is_empty()
            && !receipt.idempotent_replay
            && matches!(
                receipt.measurement_verdict.as_str(),
                "committed" | "specialist_archived" | "measured_inconclusive"
            )
            && let Err(err) = run
                .handle
                .record_phase_breakdown(phase_breakdown, compile_tax)
                .await
        {
            tracing::warn!(error = %err, "failed updating phase breakdown from external result");
        }

        Ok(CommitExternalResultOutput {
            receipt_id: receipt.receipt_id,
            request_id: receipt.request_id,
            engine_run_id: receipt.engine_run_id,
            evaluation_id: receipt.evaluation_id,
            attempt_id: receipt.attempt_id,
            candidate_id: receipt.candidate_id.to_string(),
            baseline_id: receipt.baseline_id.map(|c| c.to_string()),
            ticket_id: receipt.ticket_id,
            trial_id: receipt.trial_id,
            trial_state: receipt.trial_state,
            measurement_id: receipt.measurement_id,
            protocol_hash: receipt.protocol_hash,
            evidence_hash: receipt.evidence_hash,
            requested_tier: receipt.requested_tier,
            stage_reached: receipt.stage_reached,
            effective_tier: receipt.effective_tier,
            primary_score: receipt.primary_score,
            score_unit: receipt.score_unit,
            ablation_unverified: receipt.ablation_unverified,
            measurement_verdict: receipt.measurement_verdict,
            promotion_verdict: receipt.promotion_verdict,
            reject_or_hold_reasons: receipt.reject_or_hold_reasons,
            linked_usage_ids: receipt.linked_usage_ids,
            committed_revision: receipt.committed_revision,
            event_seq: receipt.event_seq,
            idempotent_replay: receipt.idempotent_replay,
        })
    }

    pub(super) async fn get_receipt_impl(
        &self,
        params: GetReceiptParams,
    ) -> Result<GetReceiptOutput, BackendError> {
        if params.request_id.is_none()
            && params.attempt_id.is_none()
            && params.evaluation_id.is_none()
        {
            return Err(BackendError::InvalidInput(
                "brachis_get_receipt requires at least one of request_id, attempt_id, or evaluation_id"
                    .to_owned(),
            ));
        }
        let run = self.get_run(&params.run_id).await?;
        let rid = run.handle.run_id().clone();
        let req_id = params.request_id.clone();
        let att_id = params.attempt_id.clone();
        let eval_id = params.evaluation_id.clone();
        let found_row = run
            .handle
            .persistence()
            .query_store(move |s, _| {
                lookup_receipt_flexible(
                    s.connection(),
                    &rid,
                    req_id.as_deref(),
                    att_id.as_deref(),
                    eval_id.as_deref(),
                )
            })
            .await?;

        Ok(match found_row {
            Some(row) => GetReceiptOutput {
                run_id: params.run_id,
                found: true,
                request_id: Some(row.request_id),
                caller_id: row.caller_id,
                request_hash: Some(row.request_hash),
                committed_revision: Some(row.committed_revision),
                created_at: Some(row.created_at.to_rfc3339()),
                response: Some(row.response),
            },
            None => GetReceiptOutput {
                run_id: params.run_id,
                found: false,
                request_id: None,
                caller_id: None,
                request_hash: None,
                committed_revision: None,
                created_at: None,
                response: None,
            },
        })
    }

    pub(super) async fn events_since_impl(
        &self,
        params: EventsSinceParams,
    ) -> Result<EventsSinceOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let rid = run.handle.run_id().clone();
        let after_seq = params.after_event_seq;
        let limit = if params.limit == 0 {
            50
        } else {
            params.limit.clamp(1, 200)
        };
        let include_payload = params.include_payload;
        let (ctrl_opt, raw_events) = run
            .handle
            .persistence()
            .query_store(move |s, _| {
                let conn = s.connection();
                let ctrl = get_run_control(conn, &rid)?;
                let evs = list_run_events_since(conn, &rid, after_seq, limit + 1)?;
                Ok((ctrl, evs))
            })
            .await?;
        let (cur_rev, last_seq) = ctrl_opt.map_or((0, 0), |c| (c.revision, c.last_event_seq));
        let has_more = raw_events.len() > limit;
        let events: Vec<EventDetailDto> = raw_events
            .into_iter()
            .take(limit)
            .map(|ev| EventDetailDto {
                event_seq: ev.event_seq,
                revision: ev.revision,
                event_type: ev.event_type,
                object_id: ev.object_id,
                request_id: ev.request_id,
                payload_hash: ev.payload_hash,
                payload: if include_payload {
                    ev.payload
                } else {
                    serde_json::Value::Null
                },
                reason: ev.reason,
                operator: ev.operator,
                created_at: ev.created_at.to_rfc3339(),
            })
            .collect();
        let next_event_seq = events
            .last()
            .map_or(after_seq, |ev| ev.event_seq.max(after_seq));

        Ok(EventsSinceOutput {
            run_id: params.run_id,
            current_revision: cur_rev,
            last_event_seq: last_seq,
            next_event_seq,
            has_more,
            events,
        })
    }
}
