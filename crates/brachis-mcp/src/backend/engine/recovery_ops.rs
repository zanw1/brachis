//! Implementation of `brachis_recovery_state`, `brachis_review_measurement`,
//! `brachis_record_usage`, and persisted cross-restart job polling (`E04–E09`, `E13`).

use brachis_core::governor::{
    ClaimLeaseRequest, MeasurementReviewRequest, PrepareAttemptRequest, ReconcileJobRequest,
    RecordUsageRequest, RecoveryStateQuery, SetLifecycleRequest,
};
use brachis_core::model::EvalTier;
use brachis_core::storage::{EvaluationAttemptRow, ExternalJobState, list_evaluation_attempts};

use super::EngineMcpBackend;
use super::external_ops::usage_summary_to_dto;
use crate::backend::{BackendError, McpBackend};
use crate::types::*;

pub(super) fn attempt_to_dto(a: &EvaluationAttemptRow) -> EvaluationAttemptDto {
    EvaluationAttemptDto {
        attempt_id: a.attempt_id.clone(),
        evaluation_id: a.evaluation_id.clone(),
        candidate_id: a.candidate_id.to_string(),
        ticket_id: a.ticket_id.clone(),
        trial_id: a.trial_id,
        source_hash: a.source_hash.clone(),
        expected_execution_hash: a.expected_execution_hash.clone(),
        actual_execution_hash: a.actual_execution_hash.clone(),
        manifest_verified: a.manifest_verified,
        is_retest: a.is_retest,
        job_id: a.job_id.clone(),
        lease_epoch: a.lease_epoch,
        job_status: a.job_status.as_str().to_owned(),
        measurement_state: a.measurement_state.as_str().to_owned(),
        settled: a.settled,
    }
}

impl EngineMcpBackend {
    pub(super) async fn recovery_state_impl(
        &self,
        params: RecoveryStateParams,
    ) -> Result<RecoveryStateOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let parent_id_filter = params
            .parent_id_filter
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let snap = run
            .handle
            .recovery_state(RecoveryStateQuery {
                after_event_seq: params.after_event_seq,
                client_id: params.client_id,
                mechanism_query: params.mechanism_query,
                parent_id_filter,
                page_limit: if params.page_limit == 0 {
                    20
                } else {
                    params.page_limit
                },
                insight_offset: params.insight_offset,
                expected_snapshot_revision: params.expected_snapshot_revision,
            })
            .await
            .map_err(|e| BackendError::InvalidInput(e.to_string()))?;

        let map_trial = |t: brachis_core::model::TpeTrial| PendingTrialDto {
            trial_id: t.trial_id,
            params: t.params,
            state: format!("{:?}", t.state).to_ascii_lowercase(),
        };

        Ok(RecoveryStateOutput {
            identity: RecoveryIdentityDto {
                contract_version: snap.identity.contract_version,
                run_id: snap.identity.run_id.as_str().to_owned(),
                revision: snap.identity.revision,
                last_event_seq: snap.identity.last_event_seq,
                engine_build_id: snap.identity.engine_build_id,
                config_hash: snap.identity.config_hash,
                protocol_hash: snap.identity.protocol_hash,
                lifecycle_state: snap.identity.lifecycle_state.as_str().to_owned(),
                read_only_mode: snap.identity.read_only_mode,
                execution_mode: snap.identity.execution_mode,
                external_run_id: snap.identity.external_run_id,
                competition_id: snap.identity.competition_id,
                process_instance_id: snap.identity.process_instance_id,
                executable_sha256: snap.identity.executable_sha256,
            },
            in_flight: RecoveryInFlightDto {
                active_ticket_ids: snap.in_flight.active_ticket_ids,
                frozen_unprepared_candidates: snap
                    .in_flight
                    .frozen_unprepared_candidates
                    .into_iter()
                    .map(|c| c.to_string())
                    .collect(),
                prepared_attempts: snap
                    .in_flight
                    .prepared_attempts
                    .iter()
                    .map(attempt_to_dto)
                    .collect(),
                running_or_unknown_attempts: snap
                    .in_flight
                    .running_or_unknown_attempts
                    .iter()
                    .map(attempt_to_dto)
                    .collect(),
                pending_valid_trials: snap
                    .in_flight
                    .pending_valid_trials
                    .into_iter()
                    .map(map_trial)
                    .collect(),
                invalid_pending_trials: snap
                    .in_flight
                    .invalid_pending_trials
                    .into_iter()
                    .map(map_trial)
                    .collect(),
                lease_owner: snap.in_flight.lease_owner,
                lease_epoch: snap.in_flight.lease_epoch,
                lease_expires_at: snap.in_flight.lease_expires_at,
                has_write_lease: snap.in_flight.has_write_lease,
            },
            unprocessed: RecoveryUnprocessedDto {
                unsettled_completed_attempts: snap
                    .unprocessed
                    .unsettled_completed_attempts
                    .iter()
                    .map(attempt_to_dto)
                    .collect(),
                suspect_candidates: snap
                    .unprocessed
                    .suspect_candidates
                    .into_iter()
                    .map(|c| c.to_string())
                    .collect(),
                needs_retest_candidates: snap
                    .unprocessed
                    .needs_retest_candidates
                    .into_iter()
                    .map(|c| c.to_string())
                    .collect(),
                pending_outbox_count: snap.unprocessed.pending_outbox_count,
                delta_events: snap
                    .unprocessed
                    .delta_events
                    .into_iter()
                    .map(|ev| RunEventDto {
                        event_seq: ev.event_seq,
                        revision: ev.revision,
                        event_type: ev.event_type,
                        object_id: ev.object_id,
                        request_id: ev.request_id,
                        payload_hash: ev.payload_hash,
                    })
                    .collect(),
            },
            judgment: RecoveryJudgmentDto {
                verified_champion_id: snap.judgment.verified_champion_id.map(|c| c.to_string()),
                verified_champion_score: snap.judgment.verified_champion_score,
                comparison_baseline_id: snap.judgment.comparison_baseline_id.map(|c| c.to_string()),
                comparison_baseline_score: snap.judgment.comparison_baseline_score,
                distribution_specialists: snap
                    .judgment
                    .distribution_specialists
                    .into_iter()
                    .map(|c| c.to_string())
                    .collect(),
                matched_failures: snap
                    .judgment
                    .matched_failures
                    .into_iter()
                    .map(|m| MatchedFailureDto {
                        source_kind: m.source_kind,
                        object_id: m.object_id,
                        paradigm: m.paradigm,
                        summary: m.summary,
                        avoid_patterns: m.avoid_patterns,
                        match_reasons: m.match_reasons,
                    })
                    .collect(),
                paradigm_attempts: snap
                    .judgment
                    .paradigm_attempts
                    .into_iter()
                    .map(|p| ParadigmAttemptDto {
                        id: p.id,
                        run_id: p.run_id,
                        paradigm: p.paradigm,
                        search_mode: p.search_mode.map(|m| m.as_str().to_owned()),
                        hypothesis: p.hypothesis,
                        candidate_id: p.candidate_id,
                        status: p.status.as_str().to_owned(),
                        baseline_score: p.baseline_score,
                        achieved_score: p.achieved_score,
                        bottleneck_delta: p.bottleneck_delta,
                        failure_reason: p.failure_reason,
                        evidence_summary: p.evidence_summary,
                        created_at: p.created_at.to_rfc3339(),
                    })
                    .collect(),
            },
            resources: RecoveryResourceDto {
                pause_reason: snap.resources.pause_reason,
                usage: usage_summary_to_dto(&snap.resources.usage),
                max_cost_usd: snap.resources.max_cost_usd,
                remaining_budget_usd: snap.resources.remaining_budget_usd,
                max_authorized_trials: snap.resources.max_authorized_trials,
                consumed_or_pending_trials: snap.resources.consumed_or_pending_trials,
                budget_authorized: snap.resources.budget_authorized,
            },
            next_step: RecoveryNextStepDto {
                next_action: snap.next_step.next_action.as_str().to_owned(),
                target_object_id: snap.next_step.target_object_id,
                preconditions: snap.next_step.preconditions,
                reason: snap.next_step.reason,
                allowed_actions: snap.next_step.allowed_actions,
                forbidden_actions: snap.next_step.forbidden_actions,
                expected_revision: snap.next_step.expected_revision,
            },
            cursors: RecoveryCursorsDto {
                pinned_revision: snap.cursors.pinned_revision,
                next_event_seq: snap.cursors.next_event_seq,
                has_more_events: snap.cursors.has_more_events,
                insights_total: snap.cursors.insights_total,
                next_insight_offset: snap.cursors.next_insight_offset,
                has_more_insights: snap.cursors.has_more_insights,
            },
        })
    }

    pub(super) async fn review_measurement_impl(
        &self,
        params: ReviewMeasurementParams,
    ) -> Result<ReviewMeasurementOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        match params.operation {
            ReviewOperationArg::ReviewMeasurement => {
                let cid_raw = params.candidate_id.as_deref().ok_or_else(|| {
                    BackendError::InvalidInput(
                        "candidate_id is required for review_measurement".to_owned(),
                    )
                })?;
                let candidate_id = Self::parse_cid(cid_raw)?;
                let action = params.action.ok_or_else(|| {
                    BackendError::InvalidInput(
                        "action (mark_suspect | confirm_invalidated | restore_valid) is required"
                            .to_owned(),
                    )
                })?;
                let reason = params
                    .reason
                    .unwrap_or_else(|| "manual measurement integrity review".to_owned());
                let receipt = run
                    .handle
                    .review_measurement(MeasurementReviewRequest {
                        request_id: params.request_id,
                        expected_revision: params.expected_revision,
                        measurement_id: params
                            .measurement_id
                            .unwrap_or_else(|| format!("meas_{candidate_id}")),
                        candidate_id,
                        action: action.into_core(),
                        reason,
                        evidence: params.evidence.unwrap_or(serde_json::Value::Null),
                        replacement_measurement_id: params.replacement_measurement_id,
                        reviewer: params.reviewer.unwrap_or_else(|| "mcp_operator".to_owned()),
                    })
                    .await?;
                Ok(ReviewMeasurementOutput {
                    run_id: params.run_id,
                    operation: "review_measurement".to_owned(),
                    committed_revision: receipt.committed_revision,
                    event_seq: (receipt.event_seq > 0).then_some(receipt.event_seq),
                    idempotent_replay: receipt.idempotent_replay,
                    review_id: Some(receipt.review_id),
                    previous_state: Some(receipt.previous_state.as_str().to_owned()),
                    new_state: Some(receipt.new_state.as_str().to_owned()),
                    rebuilt_derived_state: receipt.rebuilt_derived_state,
                    restored_champion_id: receipt.restored_champion_id.map(|c| c.to_string()),
                    restored_best_score: receipt.restored_best_score,
                    baseline_dependent_retest_candidates: receipt
                        .baseline_dependent_retest_candidates
                        .into_iter()
                        .map(|c| c.to_string())
                        .collect(),
                    preserved_descendant_candidates: receipt
                        .preserved_descendant_candidates
                        .into_iter()
                        .map(|c| c.to_string())
                        .collect(),
                    invalidated_export_receipt_ids: receipt.invalidated_export_receipt_ids,
                    ..Default::default()
                })
            }
            ReviewOperationArg::ClaimLease => {
                let client_id = params.client_id.ok_or_else(|| {
                    BackendError::InvalidInput("client_id is required for claim_lease".to_owned())
                })?;
                let ttl = if params.ttl_secs <= 0 {
                    300
                } else {
                    params.ttl_secs
                };
                let claim_rec = run
                    .handle
                    .claim_write_lease_with_options(ClaimLeaseRequest {
                        request_id: params.request_id,
                        client_id,
                        ttl_secs: ttl,
                        force_takeover: params.force_takeover,
                        adopt_in_flight: params.adopt_in_flight,
                    })
                    .await
                    .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
                Ok(ReviewMeasurementOutput {
                    run_id: params.run_id,
                    operation: "claim_lease".to_owned(),
                    committed_revision: claim_rec.outcome.revision,
                    idempotent_replay: claim_rec.idempotent_replay,
                    lease_granted: Some(claim_rec.outcome.granted),
                    lease_owner: claim_rec.outcome.active_owner,
                    lease_epoch: Some(claim_rec.outcome.lease_epoch),
                    adopted_attempt_ids: claim_rec.adopted_attempt_ids,
                    ..Default::default()
                })
            }
            ReviewOperationArg::PrepareAttempt => {
                let cid_raw = params.candidate_id.as_deref().ok_or_else(|| {
                    BackendError::InvalidInput(
                        "candidate_id is required for prepare_attempt".to_owned(),
                    )
                })?;
                let candidate_id = Self::parse_cid(cid_raw)?;
                let baseline_id = params
                    .baseline_id
                    .as_deref()
                    .map(Self::parse_cid)
                    .transpose()?;
                let source_hash = params.source_hash.ok_or_else(|| {
                    BackendError::InvalidInput("source_hash is required".to_owned())
                })?;
                let expected_execution_hash = params
                    .expected_execution_hash
                    .unwrap_or_else(|| source_hash.clone());
                let protocol_hash = params
                    .protocol_hash
                    .unwrap_or_else(|| "default_protocol".to_owned());
                let requested_tier = params
                    .requested_external_tier
                    .map(ExternalTierArg::into_eval_tier)
                    .or_else(|| params.requested_tier.map(TierArg::into_eval_tier))
                    .unwrap_or(EvalTier::Full);
                let row = run
                    .handle
                    .prepare_evaluation_attempt(PrepareAttemptRequest {
                        request_id: params.request_id,
                        client_id: params.client_id,
                        lease_epoch: params.lease_epoch,
                        expected_revision: params.expected_revision,
                        evaluation_id: params.evaluation_id,
                        ticket_id: params.ticket_id,
                        candidate_id,
                        baseline_id,
                        trial_id: params.trial_id,
                        source_hash,
                        build_hash: params.build_hash,
                        expected_execution_hash,
                        protocol_hash,
                        requested_tier,
                    })
                    .await
                    .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
                Ok(ReviewMeasurementOutput {
                    run_id: params.run_id,
                    operation: "prepare_attempt".to_owned(),
                    committed_revision: 0,
                    attempt: Some(attempt_to_dto(&row)),
                    ..Default::default()
                })
            }
            ReviewOperationArg::ReconcileJob => {
                let attempt_id = params.attempt_id.ok_or_else(|| {
                    BackendError::InvalidInput(
                        "attempt_id is required for reconcile_job".to_owned(),
                    )
                })?;
                let effective_tier = params
                    .effective_external_tier
                    .map(ExternalTierArg::into_eval_tier)
                    .or_else(|| params.effective_tier.map(TierArg::into_eval_tier));
                let outcome = run
                    .handle
                    .reconcile_external_job(ReconcileJobRequest {
                        request_id: params.request_id,
                        client_id: params.client_id,
                        expected_revision: params.expected_revision,
                        attempt_id,
                        job_id: params.job_id,
                        lease_epoch: params.lease_epoch,
                        job_status: params.job_status.unwrap_or_default().into_core(),
                        actual_execution_hash: params.actual_execution_hash,
                        manifest_verified: params.manifest_verified,
                        stage_reached: params.stage_reached,
                        effective_tier,
                        stop_reason: params.stop_reason,
                        settle: params.settle,
                        evidence: params.evidence.unwrap_or(serde_json::Value::Null),
                    })
                    .await
                    .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
                Ok(ReviewMeasurementOutput {
                    run_id: params.run_id,
                    operation: "reconcile_job".to_owned(),
                    committed_revision: outcome.committed_revision,
                    idempotent_replay: outcome.idempotent_replay,
                    attempt: Some(attempt_to_dto(&outcome.attempt)),
                    stale_lease_archived: outcome.stale_lease_archived,
                    ..Default::default()
                })
            }
            ReviewOperationArg::CloseInvalidTrial => {
                let trial_id = params.trial_id.ok_or_else(|| {
                    BackendError::InvalidInput(
                        "trial_id is required for close_invalid_trial".to_owned(),
                    )
                })?;
                let reason = params
                    .reason
                    .unwrap_or_else(|| "invalid parameter specification".to_owned());
                let closed = run.handle.close_invalid_tpe_trial(trial_id, reason).await?;
                Ok(ReviewMeasurementOutput {
                    run_id: params.run_id,
                    operation: "close_invalid_trial".to_owned(),
                    committed_revision: 0,
                    closed_trial_id: Some(closed.trial_id),
                    ..Default::default()
                })
            }
            ReviewOperationArg::SetLifecycle => {
                let target_state = params.lifecycle_state.ok_or_else(|| {
                    BackendError::InvalidInput(
                        "lifecycle_state (running | paused | draining | cancelled | completed | reconciling) is required for set_lifecycle"
                            .to_owned(),
                    )
                })?;
                let rec = run
                    .handle
                    .set_lifecycle_with_options(SetLifecycleRequest {
                        request_id: params.request_id,
                        client_id: params.client_id,
                        lease_epoch: params.lease_epoch,
                        expected_revision: params.expected_revision,
                        state: target_state.into_core(),
                        reason: params.reason,
                        max_authorized_trials: params.max_authorized_trials,
                        max_authorized_tickets: params.max_authorized_tickets,
                    })
                    .await
                    .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
                Ok(ReviewMeasurementOutput {
                    run_id: params.run_id,
                    operation: "set_lifecycle".to_owned(),
                    committed_revision: rec.committed_revision,
                    event_seq: (rec.event_seq > 0).then_some(rec.event_seq),
                    idempotent_replay: rec.idempotent_replay,
                    lifecycle_state: Some(rec.lifecycle_state.as_str().to_owned()),
                    pause_reason: rec.pause_reason,
                    ..Default::default()
                })
            }
            ReviewOperationArg::AdoptAttempt => {
                let client_id = params.client_id.ok_or_else(|| {
                    BackendError::InvalidInput("client_id is required for adopt_attempt".to_owned())
                })?;
                let adopted = run
                    .handle
                    .adopt_in_flight_attempt(
                        params.attempt_id,
                        client_id,
                        params.lease_epoch,
                        params.request_id,
                    )
                    .await
                    .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
                Ok(ReviewMeasurementOutput {
                    run_id: params.run_id,
                    operation: "adopt_attempt".to_owned(),
                    committed_revision: 0,
                    adopted_attempt_ids: adopted,
                    ..Default::default()
                })
            }
        }
    }

    pub(super) async fn record_usage_impl(
        &self,
        params: RecordUsageParams,
    ) -> Result<RecordUsageOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let candidate_id = params
            .candidate_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let receipt = run
            .handle
            .record_usage(RecordUsageRequest {
                request_id: params.request_id,
                usage_id: params.usage_id,
                source: params.source,
                candidate_id,
                attempt_id: params.attempt_id,
                model: params.model,
                input_tokens: params.input_tokens,
                output_tokens: params.output_tokens,
                total_tokens: params.total_tokens,
                actual_cost_usd: params.actual_cost_usd,
                list_cost_usd: params.list_cost_usd,
                cost_basis: params.cost_basis.map(CostBasisArg::into_core),
                missing_reason: params.missing_reason,
                execution_ms: params.execution_ms,
                credibility: params.credibility,
            })
            .await?;
        Ok(RecordUsageOutput {
            run_id: params.run_id,
            usage_id: receipt.usage_id,
            newly_recorded: receipt.newly_recorded,
            resolved_cost_basis: receipt.resolved_cost_basis.as_str().to_owned(),
            summary: usage_summary_to_dto(&receipt.summary),
        })
    }

    /// Looks up a persisted `job_id` or `attempt_id` in SQLite `evaluation_attempts` after an MCP
    /// server restart when the in-memory `EvalTaskCoordinator` has no record of `job_id` (`E08`).
    pub(super) async fn poll_persisted_job_impl(
        &self,
        params: EvalPollParams,
    ) -> Result<EvalPollOutput, BackendError> {
        let run_ids = self.list_run_ids().await;
        for rid in run_ids {
            let Ok(run) = self.get_run(&rid).await else {
                continue;
            };
            let run_id_obj = run.handle.run_id().clone();
            let attempts = run
                .handle
                .persistence()
                .query_store(move |s, _| list_evaluation_attempts(s.connection(), &run_id_obj))
                .await
                .unwrap_or_default();
            if let Some(att) = attempts.into_iter().find(|a| {
                a.job_id.as_deref() == Some(params.job_id.as_str()) || a.attempt_id == params.job_id
            }) {
                // If an attempt was running/queued across a server restart or flagged unknown,
                // report `"unknown"` with `reconcile_required = true` instead of failing or spawning a second job (`E08`).
                let (status, msg, reconcile_req) = match att.job_status {
                    ExternalJobState::Queued
                    | ExternalJobState::Running
                    | ExternalJobState::Unknown => (
                        "unknown",
                        Some(format!(
                            "external or pre-restart job {} status is unknown; reconcile attempt {} before dispatching new work",
                            params.job_id, att.attempt_id
                        )),
                        true,
                    ),
                    ExternalJobState::Succeeded => (
                        "completed",
                        Some("persisted evaluation attempt succeeded".to_owned()),
                        !att.settled,
                    ),
                    ExternalJobState::Failed | ExternalJobState::TimedOut => {
                        ("failed", att.stop_reason.clone(), false)
                    }
                    ExternalJobState::Cancelled => ("cancelled", att.stop_reason.clone(), false),
                };
                if reconcile_req && att.job_status != ExternalJobState::Unknown {
                    let _updated = run
                        .handle
                        .reconcile_external_job(ReconcileJobRequest {
                            request_id: None,
                            client_id: None,
                            expected_revision: None,
                            attempt_id: att.attempt_id.clone(),
                            job_id: att.job_id.clone(),
                            lease_epoch: Some(att.lease_epoch),
                            job_status: ExternalJobState::Unknown,
                            actual_execution_hash: None,
                            manifest_verified: None,
                            stage_reached: None,
                            effective_tier: None,
                            stop_reason: Some("mcp_restarted_while_job_in_flight".to_owned()),
                            settle: false,
                            evidence: serde_json::Value::Null,
                        })
                        .await;
                }
                return Ok(EvalPollOutput {
                    job_id: params.job_id,
                    status: status.to_owned(),
                    message: msg,
                    result: None,
                    error_excerpt: None,
                    attempt_id: Some(att.attempt_id),
                    reconcile_required: reconcile_req,
                });
            }
        }
        Err(BackendError::NotFound(format!(
            "unknown job_id or task_id {:?}",
            params.job_id
        )))
    }
}
