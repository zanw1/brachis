//! Deterministic next-step recovery action planner and mechanism-aware historical failure retrieval.

use std::collections::BTreeSet;

use crate::model::{CandidateId, TpeTrial};
use crate::storage::sqlite::InsightHistoryRow;
use crate::storage::sqlite_ledger::{EvaluationAttemptRow, RunLifecycleState};

use super::recovery_types::{MatchedHistoricalFailure, NextRecoveryAction, RecoveryNextStepGroup};

pub(super) struct NextStepInputs<'a> {
    pub(super) revision: u64,
    pub(super) lifecycle_state: RunLifecycleState,
    pub(super) has_write_lease: bool,
    pub(super) lease_owner: Option<&'a str>,
    pub(super) champ_untrusted: bool,
    pub(super) best_candidate_id: Option<CandidateId>,
    pub(super) suspect_candidates: &'a [CandidateId],
    pub(super) running_or_unknown_attempts: &'a [EvaluationAttemptRow],
    pub(super) unsettled_completed_attempts: &'a [EvaluationAttemptRow],
    pub(super) prepared_attempts: &'a [EvaluationAttemptRow],
    pub(super) frozen_unprepared_candidates: &'a [CandidateId],
    pub(super) invalid_pending_trials: &'a [TpeTrial],
    pub(super) pending_valid_trials: &'a [TpeTrial],
    pub(super) active_ticket_ids: &'a [String],
    pub(super) budget_authorized: bool,
}

/// Computes the deterministic next recovery action given current run state (`Section 5.1–5.3`).
pub(super) fn compute_next_recovery_step(inp: NextStepInputs<'_>) -> RecoveryNextStepGroup {
    if !inp.has_write_lease {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::ReadOnlyWaitLease,
            target_object_id: inp.lease_owner.map(str::to_owned),
            preconditions: vec!["acquire_or_renew_exclusive_write_lease".to_owned()],
            reason: "no active unexpired write lease held by caller".to_owned(),
            allowed_actions: vec![
                "brachis_diagnose(action=\"recovery_state\")".to_owned(),
                "brachis_workspace(action=\"status\")".to_owned(),
                "brachis_workspace(action=\"search_archive\")".to_owned(),
                "brachis_diagnose(action=\"receipt\")".to_owned(),
                "brachis_diagnose(action=\"events_since\")".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_evolve(action=\"ask_ticket\")".to_owned(),
                "brachis_evaluate".to_owned(),
                "brachis_evolve(action=\"freeze_proposal\")".to_owned(),
                "brachis_synthesize(action=\"tpe_suggest\")".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if inp.champ_untrusted || !inp.suspect_candidates.is_empty() {
        let target = inp
            .suspect_candidates
            .first()
            .copied()
            .or(inp.best_candidate_id)
            .map(|c| c.to_string());
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::ReviewSuspectMeasurement,
            target_object_id: target,
            preconditions: vec!["isolate_or_invalidate_suspect_champion".to_owned()],
            reason: "anomalous/suspect measurement blocks champion-dependent selection and export"
                .to_owned(),
            allowed_actions: vec![
                "brachis_evaluate(action=\"review_measurement\")".to_owned(),
                "brachis_diagnose(action=\"recovery_state\")".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_workspace(action=\"export_champion\")".to_owned(),
                "propagate_suspect_champion_score".to_owned(),
                "brachis_evolve(action=\"ask_ticket\")".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    // Control lifecycle directives (`Paused`, `Cancelled`, `Completed`, `Failed`) take precedence over new research (`Section 4.2`, `R06`).
    if matches!(
        inp.lifecycle_state,
        RunLifecycleState::Paused
            | RunLifecycleState::Cancelled
            | RunLifecycleState::Completed
            | RunLifecycleState::Failed
    ) {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::OrganizeResultsOnly,
            target_object_id: None,
            preconditions: vec![format!("lifecycle_state={}", inp.lifecycle_state.as_str())],
            reason: format!(
                "run is '{}'; new dispatches and research mutations are halted while reconciliation/read queries remain available",
                inp.lifecycle_state.as_str()
            ),
            allowed_actions: vec![
                "brachis_workspace(action=\"status\")".to_owned(),
                "brachis_diagnose(action=\"recovery_state\")".to_owned(),
                "brachis_workspace(action=\"search_archive\")".to_owned(),
                "brachis_workspace(action=\"export_champion\")".to_owned(),
                "reconcile_external_job".to_owned(),
                "brachis_evolve(action=\"record_usage\")".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_evolve(action=\"ask_ticket\")".to_owned(),
                "brachis_synthesize(action=\"tpe_suggest\")".to_owned(),
                "brachis_evolve(action=\"freeze_proposal\")".to_owned(),
                "brachis_evaluate".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(att) = inp.running_or_unknown_attempts.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::ReconcileExternalJob,
            target_object_id: Some(att.attempt_id.clone()),
            preconditions: vec![format!("reconcile_job_status={}", att.job_status.as_str())],
            reason: format!(
                "external attempt '{}' (job={:?}) is '{}' and must be reconciled before new work",
                att.attempt_id,
                att.job_id,
                att.job_status.as_str()
            ),
            allowed_actions: vec![
                "brachis_evaluate(poll_job=true)".to_owned(),
                "reconcile_external_job".to_owned(),
                "brachis_evolve(action=\"commit_external\")".to_owned(),
            ],
            forbidden_actions: vec![
                "spawn_duplicate_remote_job".to_owned(),
                "brachis_evolve(action=\"ask_ticket\")".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(att) = inp.unsettled_completed_attempts.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::CollectSettledAttempt,
            target_object_id: Some(att.attempt_id.clone()),
            preconditions: vec!["verify_manifest_and_settle_result".to_owned()],
            reason: format!(
                "completed attempt '{}' (state={}) awaits verified evidence settlement",
                att.attempt_id,
                att.measurement_state.as_str()
            ),
            allowed_actions: vec![
                "brachis_evolve(action=\"commit_external\")".to_owned(),
                "brachis_diagnose(action=\"receipt\")".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_evolve(action=\"ask_ticket\")".to_owned(),
                "double_score_attempt".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(att) = inp.prepared_attempts.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::DispatchPreparedEvaluation,
            target_object_id: Some(att.evaluation_id.clone()),
            preconditions: vec![format!(
                "verify_frozen_execution_hash={}",
                att.expected_execution_hash
            )],
            reason: format!(
                "frozen candidate '{}' is already prepared under '{}' and awaits dispatch",
                att.candidate_id, att.evaluation_id
            ),
            allowed_actions: vec!["dispatch_prepared_evaluation".to_owned()],
            forbidden_actions: vec![
                "mutate_frozen_candidate_source".to_owned(),
                "brachis_synthesize(action=\"tpe_suggest\")".to_owned(),
                "brachis_evolve(action=\"ask_ticket\")".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(bad_trial) = inp.invalid_pending_trials.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::CloseInvalidTrial,
            target_object_id: Some(format!("trial_{}", bad_trial.trial_id)),
            preconditions: vec!["audit_and_close_malformed_trial".to_owned()],
            reason: format!(
                "pending trial {} has malformed parameter identifiers and must be closed cleanly",
                bad_trial.trial_id
            ),
            allowed_actions: vec!["close_invalid_tpe_trial".to_owned()],
            forbidden_actions: vec![
                "train_tpe_on_invalid_trial".to_owned(),
                "brachis_synthesize(action=\"tpe_suggest\")".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(trial) = inp.pending_valid_trials.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::ApplyPendingTrial,
            target_object_id: Some(format!("trial_{}", trial.trial_id)),
            preconditions: vec!["validate_skeleton_and_apply_suggested_params".to_owned()],
            reason: format!(
                "pending TPE trial {} is already suggested and must be applied before requesting new trials",
                trial.trial_id
            ),
            allowed_actions: vec![
                "brachis_evolve(action=\"freeze_proposal\")".to_owned(),
                "brachis_evaluate".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_synthesize(action=\"tpe_suggest\")".to_owned(),
                "reread_full_history".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(&frozen_cid) = inp.frozen_unprepared_candidates.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::CompleteActiveTicket,
            target_object_id: Some(frozen_cid.to_string()),
            preconditions: vec!["prepare_evaluation_attempt_for_frozen_candidate".to_owned()],
            reason: format!(
                "candidate '{frozen_cid}' is already frozen and awaits prepare_attempt before dispatch"
            ),
            allowed_actions: vec!["brachis_evaluate(action=\"review_measurement\")".to_owned()],
            forbidden_actions: vec![
                "brachis_evolve(action=\"ask_ticket\")".to_owned(),
                "brachis_evolve(action=\"freeze_proposal\")".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if !inp.budget_authorized || inp.lifecycle_state == RunLifecycleState::Draining {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::OrganizeResultsOnly,
            target_object_id: None,
            preconditions: vec!["budget_or_trial_cap_exhausted".to_owned()],
            reason: "run is draining or authorized budget/trial ceiling reached; only read/export operations allowed"
                .to_owned(),
            allowed_actions: vec![
                "brachis_workspace(action=\"status\")".to_owned(),
                "brachis_workspace(action=\"search_archive\")".to_owned(),
                "brachis_workspace(action=\"export_champion\")".to_owned(),
            ],
            forbidden_actions: vec![
                "brachis_evolve(action=\"ask_ticket\")".to_owned(),
                "brachis_synthesize(action=\"tpe_suggest\")".to_owned(),
                "brachis_evaluate".to_owned(),
            ],
            expected_revision: inp.revision,
        };
    }

    if let Some(tid) = inp.active_ticket_ids.first() {
        return RecoveryNextStepGroup {
            next_action: NextRecoveryAction::CompleteActiveTicket,
            target_object_id: Some(tid.clone()),
            preconditions: vec!["submit_or_release_existing_ticket".to_owned()],
            reason: format!(
                "active ticket '{tid}' is unconsumed; resume it instead of issuing a duplicate ticket"
            ),
            allowed_actions: vec![
                "brachis_evolve(action=\"freeze_proposal\")".to_owned(),
                "brachis_evaluate".to_owned(),
            ],
            forbidden_actions: vec!["brachis_evolve(action=\"ask_ticket\")".to_owned()],
            expected_revision: inp.revision,
        };
    }

    RecoveryNextStepGroup {
        next_action: NextRecoveryAction::RequestTicket,
        target_object_id: None,
        preconditions: Vec::new(),
        reason: "no blocking anomalies, in-flight jobs, pending trials, or unconsumed tickets"
            .to_owned(),
        allowed_actions: vec![
            "brachis_evolve(action=\"ask_ticket\")".to_owned(),
            "brachis_synthesize(action=\"tpe_suggest\")".to_owned(),
        ],
        forbidden_actions: Vec::new(),
        expected_revision: inp.revision,
    }
}

/// Retrieves mechanism-matched failures across ALL historical `insights`, `paradigm_ledger`,
/// and `recent_failures` rather than only inspecting `latest_insight` (`Section 5.1`, `E06`).
pub(super) fn match_historical_failures(
    insights: &[InsightHistoryRow],
    paradigms: &[crate::model::ParadigmAttempt],
    recent_failures: &[super::super::FailedAttemptSummary],
    mechanism_query: Option<&str>,
    parent_filter: Option<CandidateId>,
    offset: usize,
    limit: usize,
) -> Vec<MatchedHistoricalFailure> {
    let tokens: Vec<String> = mechanism_query
        .map(|q| {
            q.split(|c: char| !c.is_alphanumeric() && c != '_')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| s.len() >= 2)
                .collect()
        })
        .unwrap_or_default();

    let mut scored: Vec<(usize, MatchedHistoricalFailure)> = Vec::new();

    for p in paradigms {
        if p.status == crate::model::ParadigmStatus::Won {
            continue;
        }
        let hay = format!(
            "{} {} {}",
            p.paradigm,
            p.hypothesis,
            p.failure_reason.as_deref().unwrap_or("")
        )
        .to_ascii_lowercase();
        let mut reasons = Vec::new();
        for tok in &tokens {
            if hay.contains(tok) {
                reasons.push(format!("keyword:{tok}"));
            }
        }
        if let Some(pid) = parent_filter
            && p.candidate_id.as_deref() == Some(&pid.to_string())
        {
            reasons.push("lineage_match".to_owned());
        }
        if tokens.is_empty() && parent_filter.is_none() {
            reasons.push("dead_end_ledger".to_owned());
        }
        if !reasons.is_empty() {
            scored.push((
                reasons.len() * 10 + 2,
                MatchedHistoricalFailure {
                    source_kind: "paradigm_ledger".to_owned(),
                    object_id: p.id.clone(),
                    paradigm: Some(p.paradigm.clone()),
                    summary: p
                        .failure_reason
                        .clone()
                        .unwrap_or_else(|| p.hypothesis.clone()),
                    avoid_patterns: Vec::new(),
                    match_reasons: reasons,
                },
            ));
        }
    }

    for row in insights {
        let avoid_joined = row.insight.avoid_patterns.join(" ");
        let hay = format!("{} {}", row.insight.summary, avoid_joined).to_ascii_lowercase();
        let mut reasons = Vec::new();
        for tok in &tokens {
            if hay.contains(tok) {
                reasons.push(format!("keyword:{tok}"));
            }
        }
        if tokens.is_empty() && !row.insight.avoid_patterns.is_empty() {
            reasons.push("avoid_pattern".to_owned());
        }
        if !reasons.is_empty() {
            let bonus = usize::from(!row.insight.avoid_patterns.is_empty()) * 3;
            scored.push((
                reasons.len() * 10 + bonus,
                MatchedHistoricalFailure {
                    source_kind: "insight".to_owned(),
                    object_id: format!("insight_{}", row.id),
                    paradigm: None,
                    summary: row.insight.summary.clone(),
                    avoid_patterns: row.insight.avoid_patterns.clone(),
                    match_reasons: reasons,
                },
            ));
        }
    }

    for rf in recent_failures {
        let hay = format!(
            "{} {} {}",
            rf.paradigm.as_deref().unwrap_or(""),
            rf.rationale.as_deref().unwrap_or(""),
            rf.error_excerpt.as_deref().unwrap_or("")
        )
        .to_ascii_lowercase();
        let mut reasons = Vec::new();
        for tok in &tokens {
            if hay.contains(tok) {
                reasons.push(format!("keyword:{tok}"));
            }
        }
        if tokens.is_empty() && scored.len() < limit {
            reasons.push("recent_failure".to_owned());
        }
        if !reasons.is_empty() {
            scored.push((
                reasons.len() * 10 + 1,
                MatchedHistoricalFailure {
                    source_kind: "recent_failure".to_owned(),
                    object_id: rf.candidate_id.to_string(),
                    paradigm: rf.paradigm.clone(),
                    summary: rf
                        .error_excerpt
                        .clone()
                        .or_else(|| rf.rationale.clone())
                        .unwrap_or_else(|| format!("status={:?}", rf.status)),
                    avoid_patterns: Vec::new(),
                    match_reasons: reasons,
                },
            ));
        }
    }

    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    let mut seen = BTreeSet::new();
    scored
        .into_iter()
        .map(|(_, item)| item)
        .filter(|item| seen.insert((item.source_kind.clone(), item.object_id.clone())))
        .skip(offset)
        .take(limit)
        .collect()
}
