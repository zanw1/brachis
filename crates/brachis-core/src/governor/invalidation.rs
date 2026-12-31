//! Post-hoc measurement review (`suspect` / `invalidated` / `valid`), false-champion
//! quarantine, and deterministic zero-LLM, zero-evaluator state replay rebuild (`Section 4.3`, `E04`).

use std::collections::{BTreeMap, BTreeSet};

use chrono::Utc;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::archive::CompositeArchiveIndex;
use crate::code::NoveltyIndex;
use crate::code::novelty::canonical_candidate_text;
use crate::dream::{DirectionAttempt, DreamEngine, OutcomeClass, TraceNode};
use crate::error::{BrachisError, Result};
use crate::eval::is_champion_eligible_tier;
use crate::eval::manifest::{engine_build_id, sha256_hex};
use crate::model::{
    AcceptanceState, ArmOutcome, CandidateId, EvalStatus, ParadigmStatus, Program, RunId,
};
use crate::portfolio::HydraPortfolio;
use crate::selection::{AdaEvolveController, ParadigmScheduler, WindowMonitor};
use crate::storage::blobs::sanitize_segment;
use crate::storage::sqlite::{IslandStateRow, MapEliteCellRow};
use crate::storage::sqlite_external::invalidate_export_receipts_for_candidate;
use crate::storage::sqlite_ledger::{
    MeasurementLifecycleState, MeasurementReviewRow, NewRunEvent, OutboxRow, RequestReceiptRow,
    RunSnapshotRow, append_run_event, check_and_advance_revision, insert_measurement_review,
    insert_outbox_item, insert_request_receipt, insert_run_snapshot, lookup_or_verify_receipt,
    summarize_usage_events,
};
use crate::traits::ArchiveIndex;

use super::EngineHandle;
use super::Governor;
use super::presets::build_scheduler;
use super::recovery::{program_primary_score, slim_program_for_trace};

/// Persisted `bandit_states` key tracking suspect and invalidated candidate sets.
pub const MEASUREMENT_TRUST_KEY: &str = "measurement_trust_state";

/// Persisted trust ledger distinguishing `suspect`, `invalidated`, and `needs_retest` candidates.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasurementTrustState {
    #[serde(default)]
    pub suspect_candidates: BTreeSet<CandidateId>,
    #[serde(default)]
    pub invalidated_candidates: BTreeSet<CandidateId>,
    #[serde(default)]
    pub needs_retest_candidates: BTreeSet<CandidateId>,
}

/// Requested review transition on an existing measurement (`Section 4.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewAction {
    /// Quarantine measurement as suspect, halting dependent promotions and verified exports.
    MarkSuspect,
    /// Permanently invalidate measurement and deterministically rebuild all derived search state.
    ConfirmInvalidated,
    /// Clear suspect status after independent verification confirms validity.
    RestoreValid,
}

/// Request payload for [`EngineHandle::review_measurement`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasurementReviewRequest {
    pub request_id: Option<String>,
    pub expected_revision: Option<u64>,
    pub measurement_id: String,
    pub candidate_id: CandidateId,
    pub action: ReviewAction,
    pub reason: String,
    #[serde(default)]
    pub evidence: serde_json::Value,
    pub replacement_measurement_id: Option<String>,
    pub reviewer: String,
}

/// Receipt returned by [`EngineHandle::review_measurement`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasurementReviewReceipt {
    pub run_id: RunId,
    pub review_id: String,
    pub candidate_id: CandidateId,
    pub previous_state: MeasurementLifecycleState,
    pub new_state: MeasurementLifecycleState,
    pub committed_revision: u64,
    #[serde(default)]
    pub event_seq: u64,
    pub rebuilt_derived_state: bool,
    pub restored_champion_id: Option<CandidateId>,
    pub restored_best_score: Option<f64>,
    pub baseline_dependent_retest_candidates: Vec<CandidateId>,
    pub preserved_descendant_candidates: Vec<CandidateId>,
    #[serde(default)]
    pub invalidated_export_receipt_ids: Vec<String>,
    pub idempotent_replay: bool,
}

impl Governor {
    /// Returns `true` when `cid` is currently marked `suspect` or `invalidated`.
    #[must_use]
    pub fn is_candidate_untrusted(&self, cid: CandidateId) -> bool {
        self.trust_state.suspect_candidates.contains(&cid)
            || self.trust_state.invalidated_candidates.contains(&cid)
    }

    /// Returns the highest-scoring verified, non-suspect, non-invalidated Full-tier candidate
    /// eligible to serve as a comparison baseline (`Section 5.1`).
    #[must_use]
    pub fn trusted_comparison_baseline(&self) -> Option<(CandidateId, f64)> {
        if let Some(bid) = self.progress.best_candidate_id
            && !self.is_candidate_untrusted(bid)
            && let Some(prog) = self.archive.get(bid)
            && let Some(score) = program_primary_score(prog)
        {
            return Some((bid, score));
        }
        let mut best: Option<(CandidateId, f64)> = None;
        for prog in self.archive.all_programs() {
            if prog.migrant || self.is_candidate_untrusted(prog.id) || !prog.is_accepted() {
                continue;
            }
            let eligible = prog.eval_report.as_ref().is_some_and(|r| {
                r.status == EvalStatus::Passed && is_champion_eligible_tier(r.effective_eval_tier())
            });
            if !eligible {
                continue;
            }
            if let Some(sc) = program_primary_score(prog)
                && best.is_none_or(|(_, b)| sc > b)
            {
                best = Some((prog.id, sc));
            }
        }
        best
    }
}

impl EngineHandle {
    /// Reviews a measurement (`MarkSuspect`, `ConfirmInvalidated`, or `RestoreValid`),
    /// enforcing idempotent `request_id` receipts, `expected_revision` checks, and deterministic
    /// shadow-verified replay rebuild on invalidation (`Section 4.3`, `E04`).
    pub async fn review_measurement(
        &self,
        req: MeasurementReviewRequest,
    ) -> Result<MeasurementReviewReceipt> {
        let req_hash = compute_review_request_hash(&req)?;
        if let Some(ref req_id) = req.request_id {
            let rid = self.run_id.clone();
            let req_id_cl = req_id.clone();
            let req_hash_cl = req_hash.clone();
            let existing = self
                .persistence
                .query_store(move |store, _| {
                    lookup_or_verify_receipt(store.connection(), &rid, &req_id_cl, &req_hash_cl)
                })
                .await?;
            if let Some(receipt) = existing {
                let mut out: MeasurementReviewReceipt = serde_json::from_value(receipt.response)?;
                out.idempotent_replay = true;
                return Ok(out);
            }
        }

        let mut gov = self.inner.lock().await;
        let run_id = gov.run_id.clone();
        let all_candidates = self
            .persistence
            .query_store({
                let rid = run_id.clone();
                move |store, state_dir| {
                    let blobs = crate::storage::BlobStore::for_run_lazy(state_dir, &rid);
                    store.list_candidates_for_run(&rid, Some(&blobs))
                }
            })
            .await?;

        if !all_candidates.iter().any(|p| p.id == req.candidate_id) {
            return Err(BrachisError::NotFound(format!(
                "candidate {} not found in run {}",
                req.candidate_id, run_id
            )));
        }

        let prev_state = if gov
            .trust_state
            .invalidated_candidates
            .contains(&req.candidate_id)
        {
            MeasurementLifecycleState::Invalidated
        } else if gov
            .trust_state
            .suspect_candidates
            .contains(&req.candidate_id)
        {
            MeasurementLifecycleState::Suspect
        } else {
            MeasurementLifecycleState::Valid
        };

        let target_state = match req.action {
            ReviewAction::MarkSuspect => MeasurementLifecycleState::Suspect,
            ReviewAction::ConfirmInvalidated => MeasurementLifecycleState::Invalidated,
            ReviewAction::RestoreValid => MeasurementLifecycleState::Valid,
        };

        let review_id = format!("rev_{}", Uuid::now_v7().simple());
        let review_row = MeasurementReviewRow {
            review_id: review_id.clone(),
            run_id: run_id.clone(),
            measurement_id: req.measurement_id.clone(),
            candidate_id: req.candidate_id,
            old_state: prev_state,
            new_state: target_state,
            reason: req.reason.clone(),
            evidence: req.evidence.clone(),
            replacement_measurement_id: req.replacement_measurement_id.clone(),
            reviewer: req.reviewer.clone(),
            created_at: Utc::now(),
        };

        if req.action != ReviewAction::ConfirmInvalidated {
            match req.action {
                ReviewAction::MarkSuspect => {
                    gov.trust_state.suspect_candidates.insert(req.candidate_id);
                }
                ReviewAction::RestoreValid => {
                    if prev_state == MeasurementLifecycleState::Invalidated {
                        return Err(BrachisError::InvalidState(
                            "cannot restore a permanently invalidated measurement without a new evaluation"
                                .to_owned(),
                        ));
                    }
                    gov.trust_state.suspect_candidates.remove(&req.candidate_id);
                }
                ReviewAction::ConfirmInvalidated => unreachable!(),
            }
            let trust_json = serde_json::to_value(&gov.trust_state)?;
            let baseline_after = gov.trusted_comparison_baseline();
            let exp_rev = req.expected_revision;
            let req_id_opt = req.request_id.clone();
            let rid = run_id.clone();
            let rev_row_cl = review_row.clone();
            let receipt = self
                .persistence
                .execute_tx(move |store, _| {
                    let conn = store.connection();
                    let (new_rev, _) = check_and_advance_revision(conn, &rid, exp_rev)?;
                    insert_measurement_review(conn, &rev_row_cl)?;
                    store.upsert_bandit_state(&rid, MEASUREMENT_TRUST_KEY, &trust_json)?;
                    let inv_exports = if target_state == MeasurementLifecycleState::Suspect {
                        invalidate_export_receipts_for_candidate(
                            conn,
                            &rid,
                            rev_row_cl.candidate_id,
                            &rev_row_cl.review_id,
                            &rev_row_cl.reason,
                        )?
                    } else {
                        Vec::new()
                    };
                    let payload = serde_json::json!({
                        "review_id": rev_row_cl.review_id,
                        "candidate_id": rev_row_cl.candidate_id,
                        "old_state": rev_row_cl.old_state,
                        "new_state": rev_row_cl.new_state,
                        "reason": rev_row_cl.reason,
                        "invalidated_export_receipt_ids": inv_exports,
                    });
                    let cid_str = rev_row_cl.candidate_id.to_string();
                    let ev = append_run_event(
                        conn,
                        new_rev,
                        NewRunEvent {
                            run_id: &rid,
                            event_type: "measurement_reviewed",
                            object_id: Some(&cid_str),
                            request_id: req_id_opt.as_deref(),
                            payload: &payload,
                            reason: Some(&rev_row_cl.reason),
                            operator: Some(&rev_row_cl.reviewer),
                        },
                    )?;
                    let out = MeasurementReviewReceipt {
                        run_id: rid.clone(),
                        review_id: rev_row_cl.review_id.clone(),
                        candidate_id: rev_row_cl.candidate_id,
                        previous_state: prev_state,
                        new_state: target_state,
                        committed_revision: new_rev,
                        event_seq: ev.event_seq,
                        rebuilt_derived_state: false,
                        restored_champion_id: baseline_after.map(|(id, _)| id),
                        restored_best_score: baseline_after.map(|(_, sc)| sc),
                        baseline_dependent_retest_candidates: Vec::new(),
                        preserved_descendant_candidates: Vec::new(),
                        invalidated_export_receipt_ids: inv_exports,
                        idempotent_replay: false,
                    };
                    if let Some(req_id) = req_id_opt {
                        insert_request_receipt(
                            conn,
                            &RequestReceiptRow {
                                run_id: rid,
                                request_id: req_id,
                                caller_id: Some(rev_row_cl.reviewer),
                                request_hash: req_hash,
                                response: serde_json::to_value(&out)?,
                                committed_revision: new_rev,
                                created_at: Utc::now(),
                            },
                        )?;
                    }
                    Ok(out)
                })
                .await?;
            return Ok(receipt);
        }

        // === ConfirmInvalidated: Shadow Rebuild + Atomic Transaction Switch (Section 4.3) ===
        gov.trust_state.suspect_candidates.remove(&req.candidate_id);
        gov.trust_state
            .invalidated_candidates
            .insert(req.candidate_id);

        let attempts = self
            .persistence
            .query_store({
                let rid = run_id.clone();
                move |store, _| {
                    crate::storage::sqlite_ledger::list_evaluation_attempts(
                        store.connection(),
                        &rid,
                    )
                }
            })
            .await?;
        let mut baseline_dependents = BTreeSet::new();
        for att in &attempts {
            if att.baseline_id == Some(req.candidate_id)
                && !gov
                    .trust_state
                    .invalidated_candidates
                    .contains(&att.candidate_id)
            {
                baseline_dependents.insert(att.candidate_id);
            }
        }

        let mut preserved_descendants = Vec::new();
        let mut sorted_progs = all_candidates;
        sorted_progs.sort_by_key(|p| (p.iteration_found, p.created_at));

        let mut updated_programs: Vec<Program> = Vec::with_capacity(sorted_progs.len());
        for mut prog in sorted_progs {
            if gov.trust_state.invalidated_candidates.contains(&prog.id) {
                prog.acceptance = AcceptanceState::Rejected;
                prog.metadata.insert(
                    "invalidated_reason".to_owned(),
                    serde_json::Value::String(req.reason.clone()),
                );
                if let Some(ref mut rep) = prog.eval_report {
                    rep.status = EvalStatus::Rejected;
                    rep.error_message = Some(format!("invalidated: {}", req.reason));
                }
                updated_programs.push(prog);
                continue;
            }
            if prog.migrant
                && prog
                    .parent_id
                    .is_some_and(|pid| gov.trust_state.invalidated_candidates.contains(&pid))
            {
                prog.acceptance = AcceptanceState::Rejected;
                updated_programs.push(prog);
                continue;
            }
            if prog.parent_id == Some(req.candidate_id) && !prog.migrant {
                let has_valid_eval = prog
                    .eval_report
                    .as_ref()
                    .is_some_and(|r| r.status == EvalStatus::Passed && r.primary_score.is_some());
                if has_valid_eval {
                    preserved_descendants.push(prog.id);
                    if prog.acceptance == AcceptanceState::Rejected {
                        prog.acceptance = AcceptanceState::SteppingStone;
                    }
                }
            }
            let relied_on_bad_baseline = baseline_dependents.contains(&prog.id)
                || prog
                    .metadata
                    .get("paired_baseline_id")
                    .and_then(serde_json::Value::as_str)
                    .and_then(|s| s.parse::<CandidateId>().ok())
                    == Some(req.candidate_id);
            if relied_on_bad_baseline {
                gov.trust_state.needs_retest_candidates.insert(prog.id);
                prog.metadata
                    .insert("needs_retest".to_owned(), serde_json::Value::Bool(true));
                if prog.acceptance == AcceptanceState::Champion {
                    prog.acceptance = AcceptanceState::SteppingStone;
                }
            }
            updated_programs.push(prog);
        }

        // Build shadow derived state by replaying strictly valid non-invalidated observations.
        let num_islands = gov.archive.num_islands().max(1);
        let mut eff_db_cfg = gov.config.database.clone();
        eff_db_cfg.num_islands = num_islands;
        let mut shadow_archive =
            CompositeArchiveIndex::new(&eff_db_cfg, gov.profile.archive_view.clone());
        if let Some(me) = shadow_archive.map_elites_mut() {
            for (dim, &bins) in &gov.config.database.feature_bins_per_dim {
                me.set_dimension_bins(dim.clone(), bins);
            }
        }
        let mut shadow_novelty = match gov.config.database.similarity_threshold {
            Some(thr) => NoveltyIndex::with_similarity_threshold(thr),
            None => NoveltyIndex::default(),
        };
        let mut shadow_scheduler =
            build_scheduler(gov.profile.bandit_kind, num_islands, gov.config.random_seed)?;
        let mut shadow_ada = AdaEvolveController::new(num_islands, gov.config.random_seed);
        let mut shadow_win = WindowMonitor::new(10, 0.01);
        let mut shadow_paradigm = ParadigmScheduler::default();
        let mut shadow_portfolio = HydraPortfolio::new(Default::default());
        let run_dir = gov
            .config
            .state_dir
            .join("runs")
            .join(sanitize_segment(run_id.as_str()));
        let task_label = gov
            .config
            .run_name
            .clone()
            .unwrap_or_else(|| gov.config.preset.to_string());
        let mut shadow_dream = DreamEngine::new(task_label, run_dir, &gov.config.dream);

        let mut baseline_score: Option<f64> = None;
        let mut best_score: Option<f64> = None;
        let mut best_candidate_id: Option<CandidateId> = None;
        let mut best_git_oid = None;
        let mut accepted_count = 0u64;
        let mut rejected_count = 0u64;
        let mut stagnation_steps = 0u64;
        let mut total_evaluations = 0u64;
        let mut shadow_trace = Vec::new();
        let mut shadow_cells: Vec<MapEliteCellRow> = Vec::new();

        for prog in &mut updated_programs {
            if prog.migrant {
                if prog.is_accepted() {
                    let _m = shadow_archive.admit(prog.clone());
                }
                continue;
            }
            total_evaluations += 1;
            let is_inv = gov.trust_state.invalidated_candidates.contains(&prog.id);
            let valid_rep = (!is_inv)
                .then_some(prog.eval_report.as_ref())
                .flatten()
                .filter(|r| r.status == EvalStatus::Passed);

            if let Some(rep) = valid_rep
                && let Some(score) = rep.primary_score.filter(|s| s.is_finite())
            {
                if baseline_score.is_none() {
                    baseline_score = Some(score);
                    shadow_scheduler.set_baseline(score);
                    shadow_dream.catalog_mut().set_baseline_score(score);
                }
                let prev_best = best_score;
                let eligible_for_champ = is_champion_eligible_tier(rep.effective_eval_tier())
                    && !gov.trust_state.needs_retest_candidates.contains(&prog.id);
                let promoted = eligible_for_champ && best_score.is_none_or(|b| score > b);
                if promoted {
                    best_score = Some(score);
                    best_candidate_id = Some(prog.id);
                    best_git_oid = prog.git_oid.clone().or(best_git_oid);
                    prog.acceptance = AcceptanceState::Champion;
                    stagnation_steps = 0;
                } else {
                    if prog.acceptance == AcceptanceState::Champion {
                        prog.acceptance = AcceptanceState::SteppingStone;
                    }
                    stagnation_steps += 1;
                }

                if prog.is_accepted() {
                    accepted_count += 1;
                    let text = canonical_candidate_text(
                        &prog.code,
                        &prog.candidate_files,
                        prog.entrypoint_path.as_deref(),
                    );
                    shadow_novelty.insert(prog.id, &text);
                    if let Ok(detail) = shadow_archive.admit_detailed(prog.clone())
                        && let Some(ck) = detail.outcome.cell_key
                    {
                        shadow_cells.push(MapEliteCellRow {
                            run_id: run_id.clone(),
                            island_id: prog.island_id,
                            cell_key: ck,
                            candidate_id: prog.id,
                            score,
                            features: prog.features.clone(),
                            updated_at: Utc::now(),
                        });
                    }
                } else {
                    rejected_count += 1;
                }

                shadow_scheduler.update(
                    &prog.island_id,
                    &ArmOutcome {
                        reward: score,
                        success: true,
                        cost: rep.measurements.cost_usd.unwrap_or(0.0),
                        latency_ms: rep.duration_ms,
                        iteration: prog.iteration_found,
                        parent_baseline: baseline_score,
                        metadata: BTreeMap::new(),
                    },
                );
                if let Some(champ) = best_score {
                    shadow_ada.record_evaluation(prog.island_id, score.min(champ));
                    shadow_win.record(champ);
                }
                shadow_paradigm.observe_eval(
                    prog.search_mode,
                    prev_best,
                    Some(score),
                    prog.is_accepted(),
                    !rep.measurements.phase_breakdown_ms.is_empty(),
                );
                if let Some(costs) = super::collect_instance_costs(rep)
                    && !costs.is_empty()
                {
                    let label = prog
                        .paradigm
                        .clone()
                        .unwrap_or_else(|| format!("cand_{}", &prog.id.to_string()[..8]));
                    let member =
                        crate::portfolio::PortfolioMember::new(prog.id.to_string(), label, costs);
                    if promoted {
                        let _adm = shadow_portfolio.admit_explicit(member);
                    } else {
                        let _adm = shadow_portfolio.try_admit(member);
                    }
                }

                if let Some(ref dir) = prog.paradigm {
                    let b_idx = prog.branch_index.unwrap_or_else(|| prog.island_id.index());
                    shadow_dream
                        .catalog_mut()
                        .record_attempt(&DirectionAttempt {
                            attempt_id: prog.id.to_string(),
                            direction_id: dir.clone(),
                            mechanism: prog
                                .changes_description
                                .clone()
                                .unwrap_or_else(|| dir.clone()),
                            branch: b_idx,
                            step: prog.generation as usize,
                            outcome_class: OutcomeClass::classify(true, None, promoted),
                            score: Some(score),
                            improved_over_parent: promoted,
                            improved_over_best: promoted,
                            evidence: String::new(),
                        });
                }
                let b_idx = prog.branch_index.unwrap_or_else(|| prog.island_id.index());
                let att_idx = shadow_dream
                    .live_env()
                    .trace()
                    .nodes
                    .iter()
                    .filter(|n| n.branch == b_idx)
                    .count();
                shadow_dream.record_live_evaluation(TraceNode {
                    id: format!("b{b_idx}_a{att_idx}"),
                    branch: b_idx,
                    seq: shadow_trace.len(),
                    attempt: att_idx,
                    parent_id: (att_idx > 0).then(|| format!("b{b_idx}_a{}", att_idx - 1)),
                    score,
                    valid: true,
                    evaluated: true,
                    outcome_class: OutcomeClass::classify(true, None, promoted),
                    direction_id: prog.paradigm.clone(),
                    mechanism: prog.changes_description.clone().unwrap_or_default(),
                    tags: Vec::new(),
                    cost_usd: rep.measurements.cost_usd.unwrap_or(0.0),
                });
                shadow_trace.push(slim_program_for_trace(prog));
            } else {
                rejected_count += 1;
            }
        }

        // Demote older champions in updated_programs so only `best_candidate_id` holds `Champion`.
        for prog in &mut updated_programs {
            if Some(prog.id) != best_candidate_id && prog.acceptance == AcceptanceState::Champion {
                prog.acceptance = AcceptanceState::SteppingStone;
                if let Some(in_arch) = shadow_archive.get(prog.id).cloned() {
                    let mut demoted = in_arch;
                    demoted.acceptance = AcceptanceState::SteppingStone;
                    let _r = shadow_archive.admit(demoted);
                }
            }
        }
        shadow_archive.set_best_program_id(best_candidate_id);

        // Shadow invariant check before touching live Governor or SQLite.
        if let Some(champ_id) = best_candidate_id
            && gov.trust_state.invalidated_candidates.contains(&champ_id)
        {
            return Err(BrachisError::Internal(
                "shadow rebuild invariant violated: invalidated candidate remained champion"
                    .to_owned(),
            ));
        }

        // Preserve active physical branch worktrees while rolling back invalidated head/root pointers.
        let mut preserved_grid = gov.dream_engine.branch_grid().clone();
        let branch_indices: Vec<usize> = preserved_grid.branches().keys().copied().collect();
        for idx in branch_indices {
            if let Some(slot) = preserved_grid.get_mut(idx) {
                if slot
                    .head_candidate_id
                    .is_some_and(|id| gov.trust_state.invalidated_candidates.contains(&id))
                {
                    slot.head_candidate_id = best_candidate_id;
                    slot.head_score = best_score;
                }
                if slot
                    .root_candidate_id
                    .is_some_and(|id| gov.trust_state.invalidated_candidates.contains(&id))
                {
                    slot.root_candidate_id = best_candidate_id;
                }
            }
        }
        *shadow_dream.branch_grid_mut() = preserved_grid;

        // Apply shadow state to live Governor while preserving historical cumulative spend (`R12`).
        let preserved_cost_usd = gov.progress.total_cost_usd;
        gov.archive = shadow_archive;
        gov.novelty_index = shadow_novelty;
        gov.scheduler = shadow_scheduler;
        gov.adaevolve = shadow_ada;
        gov.window_monitor = shadow_win;
        gov.paradigm_scheduler = shadow_paradigm;
        gov.portfolio = shadow_portfolio;
        gov.dream_engine = shadow_dream;
        gov.trace_history = shadow_trace;
        gov.git_accepted_oid = best_git_oid;
        gov.progress.baseline_score = baseline_score;
        gov.progress.best_score = best_score;
        gov.progress.best_candidate_id = best_candidate_id;
        gov.progress.total_evaluations = total_evaluations;
        gov.progress.accepted_count = accepted_count;
        gov.progress.rejected_count = rejected_count;
        gov.progress.stagnation_steps = stagnation_steps;
        gov.progress.total_cost_usd = gov.progress.total_cost_usd.max(preserved_cost_usd);
        gov.progress.islands = gov.archive.populations();
        gov.adaptive_arch
            .sync_eval_counts(accepted_count, total_evaluations);

        // Update in-memory dead_ends / paradigm records for invalidated candidate.
        for de in &mut gov.dead_ends {
            if de.candidate_id.as_deref() == Some(&req.candidate_id.to_string()) {
                de.status = ParadigmStatus::Refuted;
                de.failure_reason = Some(format!("invalidated: {}", req.reason));
            }
        }

        let run_rec = gov.to_run_record(if gov.hard_stops.halted {
            "halted"
        } else {
            "running"
        });
        let island_rows: Vec<IslandStateRow> = gov.build_island_rows();
        let bandit_states = gov.collect_persisted_states();
        let pareto_rows = gov.archive.pareto_frontier_rows(&run_id);
        let portfolio_rows: Vec<(String, serde_json::Value)> = gov
            .portfolio
            .members()
            .iter()
            .filter_map(|m| {
                serde_json::to_value(m)
                    .ok()
                    .map(|v| (m.candidate_id.to_string(), v))
            })
            .collect();
        let config_hash = sha256_hex(gov.config.to_toml_string().unwrap_or_default().as_bytes());
        let rng_seed = gov.config.random_seed;
        let retest_vec: Vec<CandidateId> = baseline_dependents.into_iter().collect();
        let preserved_vec = preserved_descendants;
        let exp_rev = req.expected_revision;
        let req_id_opt = req.request_id.clone();
        let rid = run_id.clone();
        let bad_cid_str = req.candidate_id.to_string();
        let bad_trial_reason = format!("invalidated: {}", req.reason);

        let receipt = self
            .persistence
            .execute_tx(move |store, state_dir| {
                let conn = store.connection();
                let blobs = crate::storage::BlobStore::for_run_lazy(state_dir, &rid);
                let (new_rev, _) = check_and_advance_revision(conn, &rid, exp_rev)?;

                insert_measurement_review(conn, &review_row)?;

                for prog in &updated_programs {
                    store.upsert_candidate(prog, Some(&blobs))?;
                }
                conn.prepare_cached(
                    "UPDATE measurements SET status = 'rejected', error_message = ?3 WHERE run_id = ?1 AND candidate_id = ?2",
                )?
                .execute(params![rid.as_str(), bad_cid_str, bad_trial_reason])?;

                conn.prepare_cached(
                    "UPDATE paradigm_ledger SET status = 'refuted', failure_reason = ?3 WHERE run_id = ?1 AND candidate_id = ?2",
                )?
                .execute(params![rid.as_str(), bad_cid_str, bad_trial_reason])?;

                conn.prepare_cached(
                    "UPDATE tpe_trials SET state = 'rejected', score = NULL WHERE run_id = ?1 AND candidate_id = ?2",
                )?
                .execute(params![rid.as_str(), bad_cid_str])?;

                conn.prepare_cached("DELETE FROM map_elites_cells WHERE run_id = ?1")?
                    .execute(params![rid.as_str()])?;
                for cell in &shadow_cells {
                    store.upsert_map_elite_cell(cell)?;
                }

                conn.prepare_cached("DELETE FROM pareto_frontier WHERE run_id = ?1")?
                    .execute(params![rid.as_str()])?;
                if let Some((ref ft, ref rows)) = pareto_rows {
                    store.replace_pareto_frontier(&rid, ft, rows)?;
                }

                for isl in &island_rows {
                    store.upsert_island(isl)?;
                }
                for (name, val) in &bandit_states {
                    store.upsert_bandit_state(&rid, name, val)?;
                }
                store.sync_portfolio_specialists(&rid, &portfolio_rows)?;
                let usage_sum = summarize_usage_events(conn, &rid)?;
                let mut persisted_run_rec = run_rec;
                persisted_run_rec.total_cost_usd = persisted_run_rec
                    .total_cost_usd
                    .max(usage_sum.known_total_cost_usd);
                store.upsert_run(&persisted_run_rec)?;

                let inv_exports = invalidate_export_receipts_for_candidate(
                    conn,
                    &rid,
                    review_row.candidate_id,
                    &review_row.review_id,
                    &review_row.reason,
                )?;

                let ev_payload = serde_json::json!({
                    "review_id": review_row.review_id,
                    "invalidated_candidate_id": review_row.candidate_id,
                    "restored_champion_id": best_candidate_id,
                    "restored_best_score": best_score,
                    "preserved_descendants": preserved_vec,
                    "needs_retest": retest_vec,
                    "invalidated_export_receipt_ids": inv_exports,
                });
                let ev = append_run_event(
                    conn,
                    new_rev,
                    NewRunEvent {
                        run_id: &rid,
                        event_type: "measurement_invalidated_and_rebuilt",
                        object_id: Some(&bad_cid_str),
                        request_id: req_id_opt.as_deref(),
                        payload: &ev_payload,
                        reason: Some(&review_row.reason),
                        operator: Some(&review_row.reviewer),
                    },
                )?;
                let now_ob = Utc::now();
                insert_outbox_item(
                    conn,
                    &OutboxRow {
                        outbox_id: format!("ob_{}", Uuid::now_v7().simple()),
                        run_id: rid.clone(),
                        request_id: req_id_opt.clone(),
                        kind: "measurement_invalidated".to_owned(),
                        payload: ev_payload.clone(),
                        status: "pending".to_owned(),
                        created_at: now_ob,
                        updated_at: now_ob,
                    },
                )?;

                insert_run_snapshot(
                    conn,
                    &RunSnapshotRow {
                        snapshot_id: format!("snap_{}", Uuid::now_v7().simple()),
                        run_id: rid.clone(),
                        applied_event_seq: ev.event_seq,
                        revision: new_rev,
                        engine_build_id: engine_build_id().to_owned(),
                        config_hash: config_hash.clone(),
                        protocol_hash: "rebuilt".to_owned(),
                        rng_seed,
                        derived_state: ev_payload,
                        created_at: Utc::now(),
                    },
                )?;

                let out = MeasurementReviewReceipt {
                    run_id: rid.clone(),
                    review_id: review_row.review_id.clone(),
                    candidate_id: review_row.candidate_id,
                    previous_state: prev_state,
                    new_state: MeasurementLifecycleState::Invalidated,
                    committed_revision: new_rev,
                    event_seq: ev.event_seq,
                    rebuilt_derived_state: true,
                    restored_champion_id: best_candidate_id,
                    restored_best_score: best_score,
                    baseline_dependent_retest_candidates: retest_vec,
                    preserved_descendant_candidates: preserved_vec,
                    invalidated_export_receipt_ids: inv_exports,
                    idempotent_replay: false,
                };
                if let Some(req_id) = req_id_opt {
                    insert_request_receipt(
                        conn,
                        &RequestReceiptRow {
                            run_id: rid,
                            request_id: req_id,
                            caller_id: Some(review_row.reviewer),
                            request_hash: req_hash,
                            response: serde_json::to_value(&out)?,
                            committed_revision: new_rev,
                            created_at: Utc::now(),
                        },
                    )?;
                }
                Ok(out)
            })
            .await?;

        Ok(receipt)
    }
}

fn compute_review_request_hash(req: &MeasurementReviewRequest) -> Result<String> {
    let canonical = serde_json::json!({
        "measurement_id": req.measurement_id,
        "candidate_id": req.candidate_id,
        "action": req.action,
        "reason": req.reason,
        "replacement_measurement_id": req.replacement_measurement_id,
    });
    Ok(sha256_hex(serde_json::to_string(&canonical)?.as_bytes()))
}
