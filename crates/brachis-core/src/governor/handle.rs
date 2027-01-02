//! Thread-safe, cloneable [`EngineHandle`] facade shared identically by `brachis-llm`,
//! `brachis-mcp`, `brachis-ui`, and `brachis-cli`.
//!
//! Core lifecycle, task ticketing, Dream-RSI branch/replay operations, evaluation orchestration,
//! and mutation commands live here; read-only queries and TPE suggestion live in
//! `handle_queries.rs` and `handle_tpe.rs`.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use chrono::Utc;
use tokio::sync::{Mutex, broadcast};

use crate::config::EvolutionConfig;
use crate::error::{BrachisError, Result};
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, EventSeq, GateDecision,
    InsightSnapshot, IntegrityChecks, IslandId, MeasurementTensor, MigrationMove, PreGateVerdict,
    Program, Proposal, RunId, StrategyPolicy, WindowMetrics,
};
use crate::storage::actor::{PersistedMigrant, PersistenceEvent, PersistenceHandle};
use crate::storage::sqlite::MapEliteCellRow;
use crate::traits::{ArchiveIndex, EvalPipeline, VariationOperator, WorkspaceStore};

use super::Governor;
use super::adaptive_arch::AdaptiveArchController;
use super::eval_plan::{EvalPlanOverrides, execute_eval_plan};
use super::recovery::program_primary_score;
use super::types::{
    ACTIVE_TICKETS_KEY, ADAEVOLVE_STATE_KEY, CommitResult, HARD_STOP_STATE_KEY, MCTS_TREE_KEY,
    PLAN_SEARCH_KEY, TRUE_SUPERNET_KEY, TaskTicket, WINDOW_MONITOR_KEY,
};

/// Options for idempotent, lease-guarded [`EngineHandle::next_task_with_options`] (`Plan 03 Section 4.1`, `R03`, `R13`).
#[derive(Debug, Clone, Default)]
pub struct NextTaskOptions {
    pub request_id: Option<String>,
    pub client_id: Option<String>,
    pub lease_epoch: Option<u64>,
    pub expected_revision: Option<u64>,
    pub island_id: Option<IslandId>,
    pub abandon_ticket_id: Option<String>,
    pub abandon_reason: Option<String>,
}

/// Thread-safe, cloneable shared facade used identically by `brachis-llm`, `brachis-mcp`, `brachis-ui`, and `brachis-cli`.
#[derive(Clone)]
pub struct EngineHandle {
    pub(super) inner: Arc<Mutex<Governor>>,
    pub(super) persistence: PersistenceHandle,
    pub(super) run_id: RunId,
}

impl EngineHandle {
    /// Initializes a new run and returns a shared [`EngineHandle`].
    pub async fn init_run(config: EvolutionConfig) -> Result<Self> {
        let gov = Governor::init_run(config).await?;
        let (persistence, run_id) = (gov.persistence.clone(), gov.run_id.clone());
        Ok(Self {
            inner: Arc::new(Mutex::new(gov)),
            persistence,
            run_id,
        })
    }

    /// Re-opens an existing run from `state_dir`.
    pub async fn open_run(state_dir: impl AsRef<Path>, run_id: RunId) -> Result<Self> {
        let gov = Governor::open_run(state_dir, run_id).await?;
        let (persistence, run_id) = (gov.persistence.clone(), gov.run_id.clone());
        Ok(Self {
            inner: Arc::new(Mutex::new(gov)),
            persistence,
            run_id,
        })
    }

    /// Re-opens an existing run stored at an explicit SQLite `db_path`.
    pub async fn open_run_with_db(
        state_dir: impl AsRef<Path>,
        db_path: impl AsRef<Path>,
        run_id: RunId,
    ) -> Result<Self> {
        let gov = Governor::open_run_with_db(state_dir, db_path, run_id).await?;
        let (persistence, run_id) = (gov.persistence.clone(), gov.run_id.clone());
        Ok(Self {
            inner: Arc::new(Mutex::new(gov)),
            persistence,
            run_id,
        })
    }

    /// Returns the run identifier bound to this handle.
    #[must_use]
    pub fn run_id(&self) -> &RunId {
        &self.run_id
    }

    /// Returns the shared persistence actor handle.
    #[must_use]
    pub fn persistence(&self) -> &PersistenceHandle {
        &self.persistence
    }

    /// Subscribes to live persistence broadcast events (used by SSE UI streams).
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<PersistenceEvent> {
        self.persistence.subscribe()
    }

    /// Installs or replaces the live [`EvalPipeline`] on the underlying [`Governor`].
    pub async fn set_evaluator(&self, evaluator: Arc<dyn EvalPipeline>) {
        let mut gov = self.inner.lock().await;
        gov.evaluator = Some(evaluator);
        gov.uses_default_evaluator = false;
    }

    /// Refreshes the in-memory `loaded_db_stamp` after `self` writes directly to SQLite so
    /// subsequent `sync_with_db_if_stale` calls do not treat self-writes as external drift.
    pub(super) async fn refresh_loaded_db_stamp(&self) {
        if let Ok(stamp) = Governor::query_db_stamp(&self.persistence, &self.run_id).await {
            self.inner.lock().await.loaded_db_stamp = stamp;
        }
    }

    /// Checks SQLite stamp and reloads in-memory state while `gov` lock is already held.
    pub(super) async fn sync_if_stale_locked(gov: &mut Governor) -> Result<bool> {
        let db_stamp = Governor::query_db_stamp(&gov.persistence, &gov.run_id).await?;
        if db_stamp != gov.loaded_db_stamp {
            gov.reload_from_committed_db().await?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Reloads in-memory governor state when another process committed newer DB changes.
    pub async fn sync_with_db_if_stale(&self) -> Result<bool> {
        let mut gov = self.inner.lock().await;
        Self::sync_if_stale_locked(&mut gov).await
    }

    /// Atomically reloads the live in-memory [`Governor`] (progress, archive, MAP-Elites,
    /// Pareto frontier, islands, bandits, synthesis tables, supernet, `search_spine`, hard stops,
    /// and Git `refs/evo/accepted` OID) directly from SQLite after restoring a full snapshot.
    pub async fn reload_from_db(&self) -> Result<()> {
        let mut gov = self.inner.lock().await;
        gov.reload_from_committed_db_authoritative().await
    }

    /// Persists cumulative non-evaluation LLM spend (ideation, reflection, paradigm, strategy)
    /// into circuit-breaker state, SQLite `bandit_states`, and `runs.total_cost_usd` atomically
    /// under the `Governor` lock to avoid cross-process TOCTOU drift.
    pub async fn sync_budget_usage(&self, spent_tokens: u64, spent_usd: f64) {
        let mut gov = self.inner.lock().await;
        if let Err(err) = Self::sync_if_stale_locked(&mut gov).await {
            tracing::warn!(error = %err, "failed syncing stale DB state before sync_budget_usage");
        }
        if spent_tokens > gov.hard_stops.total_tokens {
            gov.hard_stops.total_tokens = spent_tokens;
        }
        if spent_usd.is_finite() {
            if spent_usd > gov.hard_stops.total_usd {
                gov.hard_stops.total_usd = spent_usd;
            }
            if spent_usd > gov.progress.total_cost_usd {
                gov.progress.total_cost_usd = spent_usd;
            }
        }
        let max_tok = gov.config.max_total_tokens;
        gov.hard_stops.check_token_limit(max_tok);
        if !gov.hard_stops.halted
            && let Some(cap) = gov.config.max_cost_usd
            && cap > 0.0
            && gov.hard_stops.total_usd >= cap
        {
            gov.hard_stops.halted = true;
            gov.hard_stops.halt_reason = Some(format!("max_cost_usd reached ({cap:.4})"));
        }
        let rid = self.run_id.clone();
        let existing_status = self
            .persistence
            .query_store(move |store, _| Ok(store.get_run(&rid)?.map(|r| r.status)))
            .await
            .unwrap_or_else(|err| {
                tracing::warn!(error = %err, "failed reading run status during sync_budget_usage");
                None
            });
        let status = if gov.hard_stops.halted {
            "halted"
        } else {
            match existing_status.as_deref() {
                Some("completed") => "completed",
                Some("paused") => "paused",
                Some("halted") => "halted",
                _ => "running",
            }
        };
        let hs_json = match serde_json::to_value(&gov.hard_stops) {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::warn!(error = %err, "failed serializing HardStopState in sync_budget_usage");
                None
            }
        };
        let run_rec = gov.to_run_record(status);
        let run_dir = gov.run_dir();
        if let Err(err) = gov.hard_stops.save(&run_dir) {
            tracing::warn!(error = %err, "failed saving HardStopState file during sync_budget_usage");
        }
        if let Some(val) = hs_json
            && let Err(err) = self
                .persistence
                .upsert_bandit_state(self.run_id.clone(), HARD_STOP_STATE_KEY, val)
                .await
        {
            tracing::warn!(error = %err, "failed persisting HardStopState to SQLite during sync_budget_usage");
        }
        if let Err(err) = self.persistence.upsert_run(run_rec).await {
            tracing::warn!(error = %err, "failed persisting updated run cost during sync_budget_usage");
        }
        if let Ok(stamp) = Governor::query_db_stamp(&self.persistence, &self.run_id).await {
            gov.loaded_db_stamp = stamp;
        }
    }

    /// Selects the next bandit-scheduled task ticket across active islands and persists active tickets.
    pub async fn next_task(&self) -> Result<TaskTicket> {
        self.next_task_for_island(None).await
    }

    /// Selects the next task targeting `island` when supplied, persisting `active_tickets`
    /// transactionally before returning; rolls back in-memory ticket & MCTS visit on failure (`E09`).
    pub async fn next_task_for_island(&self, island: Option<IslandId>) -> Result<TaskTicket> {
        let (ticket, _) = self
            .next_task_with_options(NextTaskOptions {
                island_id: island,
                ..Default::default()
            })
            .await?;
        Ok(ticket)
    }

    /// Selects or replays an active task ticket with idempotent `request_id` receipts,
    /// write-lease & lifecycle verification, explicit abandonment handling, and single-active-ticket
    /// reuse on strict external runs (`Plan 03 Section 2.2 & 4.1`, `R02`, `R03`, `R06`, `R13`).
    pub async fn next_task_with_options(
        &self,
        opts: NextTaskOptions,
    ) -> Result<(TaskTicket, bool)> {
        let req_hash = crate::storage::sqlite_external::semantic_request_hash(&serde_json::json!({
            "abandon_reason": opts.abandon_reason,
            "abandon_ticket_id": opts.abandon_ticket_id,
            "island_id": opts.island_id.map(IslandId::index),
            "operation": "next_task",
            "run_id": self.run_id.as_str(),
        }));
        if let Some(ref req_id) = opts.request_id {
            let rid = self.run_id.clone();
            let req_id_cl = req_id.clone();
            let req_hash_cl = req_hash.clone();
            if let Some(rec) = self
                .persistence
                .query_store(move |s, _| {
                    crate::storage::sqlite_ledger::lookup_or_verify_receipt(
                        s.connection(),
                        &rid,
                        &req_id_cl,
                        &req_hash_cl,
                    )
                })
                .await?
            {
                let ticket: TaskTicket = serde_json::from_value(rec.response)?;
                return Ok((ticket, true));
            }
        }

        let has_suspect = !self
            .inner
            .lock()
            .await
            .trust_state
            .suspect_candidates
            .is_empty();
        let (access, attempts) = {
            let rid = self.run_id.clone();
            let caller = opts.client_id.clone();
            let ep = opts.lease_epoch;
            let exp_rev = opts.expected_revision;
            self.persistence
                .query_store(move |s, _| {
                    let conn = s.connection();
                    let acc = crate::storage::sqlite_external::verify_run_write_access(
                        conn,
                        &rid,
                        &crate::storage::sqlite_external::WriteAccessRequest {
                            category: Some(
                                crate::storage::sqlite_external::WriteAccessCategory::NewTicketOrTrial,
                            ),
                            caller_id: caller.as_deref(),
                            lease_epoch: ep,
                            expected_revision: exp_rev,
                            has_suspect_measurements: has_suspect,
                        },
                    )?;
                    let atts = crate::storage::sqlite_ledger::list_evaluation_attempts(conn, &rid)?;
                    Ok((acc, atts))
                })
                .await?
        };

        if let Some(ref abandon_id) = opts.abandon_ticket_id {
            let bound_active = attempts.iter().any(|a| {
                a.ticket_id.as_deref() == Some(abandon_id.as_str())
                    && !a.settled
                    && !matches!(
                        a.job_status,
                        crate::storage::sqlite_ledger::ExternalJobState::Failed
                            | crate::storage::sqlite_ledger::ExternalJobState::TimedOut
                            | crate::storage::sqlite_ledger::ExternalJobState::Cancelled
                    )
            });
            if bound_active {
                return Err(BrachisError::InvalidState(format!(
                    "ticket_bound_to_active_attempt: ticket '{abandon_id}' has an in-flight evaluation attempt; reconcile job before releasing ticket"
                )));
            }
            let _released = self.inner.lock().await.release_ticket(abandon_id, false);
        }

        let (
            ticket,
            tickets_json,
            supernet_json,
            spine_json,
            plan_json,
            mcts_json,
            prev_plan,
            minted_new,
        ) = {
            let mut gov = self.inner.lock().await;
            if gov.plan_search.has_sketches() {
                let stale_ideation: Vec<String> = gov
                    .active_tickets
                    .iter()
                    .filter(|(_, t)| t.phase == super::supernet::TicketPhase::Ideation)
                    .map(|(id, _)| id.clone())
                    .collect();
                for tid in stale_ideation {
                    let _rel = gov.release_ticket(&tid, false);
                    let _rel_sup = gov.true_supernet.release_ticket_binding(&tid);
                }
            }
            if access.binding.execution_mode.is_external()
                && let Some(existing) = gov
                    .active_tickets
                    .values()
                    .find(|t| opts.island_id.is_none_or(|req_i| t.island_id == req_i))
                    .cloned()
            {
                let rehydrated = gov.rehydrate_existing_ticket(&existing)?;
                (rehydrated, None, None, None, None, None, None, false)
            } else {
                let prev_plan = gov.plan_search.clone();
                let ticket = gov.next_task_for_island(opts.island_id)?;
                let json = serde_json::to_value(&gov.active_tickets)?;
                let sup_json = serde_json::to_value(&gov.true_supernet)?;
                let sp_json = serde_json::to_value(&gov.search_spine)?;
                let plan_json = serde_json::to_value(&gov.plan_search)?;
                let mcts_json = gov.selector.mcts().map(serde_json::to_value).transpose()?;
                (
                    ticket,
                    Some(json),
                    Some(sup_json),
                    Some(sp_json),
                    Some(plan_json),
                    mcts_json,
                    Some(prev_plan),
                    true,
                )
            }
        };

        let rid = self.run_id.clone();
        let req_id_opt = opts.request_id;
        let caller_opt = opts.client_id;
        let exp_rev = opts.expected_revision;
        let ticket_cl = ticket.clone();
        let persist_res = self
            .persistence
            .execute_tx(move |store, _| {
                let conn = store.connection();
                if let Some(ref req_id) = req_id_opt
                    && let Some(rec) = crate::storage::sqlite_ledger::lookup_or_verify_receipt(
                        conn, &rid, req_id, &req_hash,
                    )?
                {
                    let existing_tk: TaskTicket = serde_json::from_value(rec.response)?;
                    return Ok((existing_tk, true));
                }
                if minted_new {
                    if let Some(ref v) = tickets_json {
                        store.upsert_bandit_state(&rid, ACTIVE_TICKETS_KEY, v)?;
                    }
                    if let Some(ref v) = supernet_json {
                        store.upsert_bandit_state(&rid, TRUE_SUPERNET_KEY, v)?;
                    }
                    if let Some(ref v) = spine_json {
                        store.upsert_bandit_state(
                            &rid,
                            super::search_spine::SEARCH_SPINE_STATE_KEY,
                            v,
                        )?;
                    }
                    if let Some(ref v) = plan_json {
                        store.upsert_bandit_state(&rid, PLAN_SEARCH_KEY, v)?;
                    }
                    if let Some(ref v) = mcts_json {
                        store.upsert_bandit_state(&rid, MCTS_TREE_KEY, v)?;
                    }
                }
                let rev = if minted_new || req_id_opt.is_some() {
                    let (new_rev, _) = crate::storage::sqlite_ledger::check_and_advance_revision(
                        conn, &rid, exp_rev,
                    )?;
                    let ev_payload = serde_json::json!({
                        "ticket_id": ticket_cl.ticket_id,
                        "island_id": ticket_cl.island_id.index(),
                        "branch_index": ticket_cl.branch_index,
                        "parent_id": ticket_cl.selection.parent_id,
                        "reused_active": !minted_new,
                    });
                    let _ev = crate::storage::sqlite_ledger::append_run_event(
                        conn,
                        new_rev,
                        crate::storage::sqlite_ledger::NewRunEvent {
                            run_id: &rid,
                            event_type: if minted_new {
                                "ticket_issued"
                            } else {
                                "active_ticket_reused"
                            },
                            object_id: Some(&ticket_cl.ticket_id),
                            request_id: req_id_opt.as_deref(),
                            payload: &ev_payload,
                            reason: None,
                            operator: caller_opt.as_deref(),
                        },
                    )?;
                    new_rev
                } else {
                    access.control.revision
                };
                if let Some(req_id) = req_id_opt {
                    crate::storage::sqlite_ledger::insert_request_receipt(
                        conn,
                        &crate::storage::sqlite_ledger::RequestReceiptRow {
                            run_id: rid,
                            request_id: req_id,
                            caller_id: caller_opt,
                            request_hash: req_hash,
                            response: serde_json::to_value(&ticket_cl)?,
                            committed_revision: rev,
                            created_at: Utc::now(),
                        },
                    )?;
                }
                Ok((ticket_cl, false))
            })
            .await;

        match persist_res {
            Ok((tk, replayed)) => {
                if replayed && minted_new {
                    let mut gov = self.inner.lock().await;
                    gov.release_ticket(&ticket.ticket_id, false);
                    if let Some(p) = prev_plan {
                        gov.plan_search = p;
                    }
                }
                if let Ok(stamp) = Governor::query_db_stamp(&self.persistence, &self.run_id).await {
                    self.inner.lock().await.loaded_db_stamp = stamp;
                }
                Ok((tk, replayed))
            }
            Err(err) => {
                if minted_new {
                    let mut gov = self.inner.lock().await;
                    gov.release_ticket(&ticket.ticket_id, false);
                    if let Some(p) = prev_plan {
                        gov.plan_search = p;
                    }
                }
                Err(err)
            }
        }
    }

    /// Releases an unconsumed issued ticket, preventing virtual-loss or MCTS visit leaks,
    /// and persists updated ticket, MCTS, and scheduler states atomically.
    pub async fn release_ticket(&self, ticket_id: &str, record_failure: bool) -> bool {
        let state = {
            let mut gov = self.inner.lock().await;
            if !gov.release_ticket(ticket_id, record_failure) {
                return false;
            }
            Self::capture_ticket_persist_state(&gov, true)
        };
        self.persist_ticket_snapshot(state, "release_ticket").await;
        true
    }

    /// Evaluates and commits `proposal` in three phases without holding the mutex across evaluation.
    pub async fn evaluate_and_commit(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
    ) -> Result<CommitResult> {
        self.evaluate_and_commit_with_tier(proposal, pre_evaluated, None)
            .await
    }

    /// Evaluates and commits `proposal` using an explicit [`EvalTier`] override when supplied.
    pub async fn evaluate_and_commit_with_tier(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
    ) -> Result<CommitResult> {
        self.evaluate_and_commit_with_evaluator(proposal, pre_evaluated, tier, None)
            .await
    }

    /// Runs static Make.fun authorship & packed-blob compliance audit on `proposal`.
    pub async fn audit_proposal_compliance(
        &self,
        proposal: &Proposal,
    ) -> crate::eval::AuthorshipAudit {
        self.inner.lock().await.audit_proposal_compliance(proposal)
    }

    /// Evaluates and commits `proposal` with cooperative cancellation while preserving
    /// engine-managed paired baseline ABBA staging (for both Local and Docker modes).
    pub async fn evaluate_and_commit_cancellable(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Result<CommitResult> {
        Ok(self
            .evaluate_and_commit_cancellable_with_settlement(
                proposal,
                pre_evaluated,
                tier,
                cancel_flag,
                None,
            )
            .await?
            .0)
    }

    /// Evaluates and commits `proposal` with cooperative cancellation and an optional atomic
    /// single-transaction [`super::commit::SettlementBuilder`] (`Section 2.3`, `R05`).
    pub async fn evaluate_and_commit_cancellable_with_settlement(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
        cancel_flag: Option<Arc<AtomicBool>>,
        settlement_builder: Option<super::commit::SettlementBuilder>,
    ) -> Result<(CommitResult, crate::storage::actor::BundleCommitReceipt)> {
        self.evaluate_and_commit_inner_with_settlement(
            proposal,
            pre_evaluated,
            tier,
            EvalPlanOverrides {
                evaluator_override: None,
                cancel_flag,
            },
            settlement_builder,
        )
        .await
    }

    /// Evaluates and commits `proposal` with an optional per-call [`EvalPipeline`] override.
    pub async fn evaluate_and_commit_with_evaluator(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
        evaluator_override: Option<Arc<dyn EvalPipeline>>,
    ) -> Result<CommitResult> {
        self.evaluate_and_commit_inner(
            proposal,
            pre_evaluated,
            tier,
            EvalPlanOverrides {
                evaluator_override,
                cancel_flag: None,
            },
        )
        .await
    }

    async fn evaluate_and_commit_inner(
        &self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
        overrides: EvalPlanOverrides,
    ) -> Result<CommitResult> {
        Ok(self
            .evaluate_and_commit_inner_with_settlement(
                proposal,
                pre_evaluated,
                tier,
                overrides,
                None,
            )
            .await?
            .0)
    }

    async fn evaluate_and_commit_inner_with_settlement(
        &self,
        mut proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
        overrides: EvalPlanOverrides,
        settlement_builder: Option<super::commit::SettlementBuilder>,
    ) -> Result<(CommitResult, crate::storage::actor::BundleCommitReceipt)> {
        let had_pre_eval = pre_evaluated.is_some();
        let (pre_gate_report, plan, ticket_id, iso_cfg, eval_excl, state_dir) = {
            let mut short_circuit = None;
            let prep = {
                let mut gov = self.inner.lock().await;
                gov.apply_ticket_fields(&mut proposal);
                let tid = proposal.ticket_id.clone();
                let iso = gov.config.isolation.clone();
                let eval_excl = gov.config.evaluator.exclusive_benchmark;
                let state_dir = gov.config.state_dir.clone();
                match gov.prepare_evaluation(&proposal, pre_evaluated, tier, overrides.clone()) {
                    Ok((pg_report, pl)) => {
                        // Zero-budget PreGate short-circuit: reuse `pg_report.diagnostics` directly
                        // without running a duplicate bytecode audit subprocess.
                        if !had_pre_eval
                            && settlement_builder.is_none()
                            && let PreGateVerdict::Reject { ref reasons } = pg_report.verdict
                        {
                            let max_retries = gov.config.metrology.max_pregate_retries;
                            let (remaining, released_exhausted) = if let Some(ref t) = tid
                                && let Some(ticket) = gov.active_tickets.get_mut(t)
                            {
                                ticket.pregate_retries = ticket.pregate_retries.saturating_add(1);
                                let exhausted = ticket.pregate_retries >= max_retries;
                                let rem = max_retries.saturating_sub(ticket.pregate_retries);
                                if exhausted {
                                    let _released = gov.release_ticket(t, false);
                                    (Some(0), true)
                                } else {
                                    (Some(rem), false)
                                }
                            } else {
                                (None, false)
                            };
                            let snap = remaining.map(|_| {
                                Self::capture_ticket_persist_state(&gov, released_exhausted)
                            });
                            let joined_reasons = reasons.join("; ");
                            let report = EvalReport {
                                candidate_id: proposal.id,
                                status: EvalStatus::Rejected,
                                tier: tier.unwrap_or(EvalTier::Smoke),
                                primary_score: None,
                                measurements: MeasurementTensor::default(),
                                evidence: EvalEvidence::default(),
                                integrity: IntegrityChecks::default(),
                                duration_ms: 0,
                                evaluated_at: Utc::now(),
                                error_message: Some(joined_reasons.clone()),
                            };
                            let res = CommitResult {
                                candidate_id: proposal.id,
                                pre_gate: pg_report.verdict,
                                report,
                                decision: GateDecision::Reject {
                                    reason: joined_reasons,
                                    hard_stop: false,
                                },
                                acceptance: crate::model::AcceptanceLayers::default(),
                                admit: None,
                                git_oid: None,
                                promoted: false,
                                migrations: Vec::new(),
                                progress: gov.progress.clone(),
                                active_regime: gov.adaptive_arch.active_regime,
                                island_role: AdaptiveArchController::island_role(
                                    proposal.island_id,
                                    gov.archive.num_islands().max(1),
                                    gov.config.adaptive_arch.role_specialized_islands,
                                ),
                                saturation_status: gov.adaptive_arch.saturation.clone(),
                                pes_summary: None,
                                attribution: None,
                                final_sim: None,
                                roi_ms_per_usd: None,
                                pregate_retries_remaining: remaining,
                                gate_diagnostics: pg_report.diagnostics,
                                gate_receipt: None,
                            };
                            let receipt = crate::storage::actor::BundleCommitReceipt {
                                ledger_seq: EventSeq(0),
                                committed_revision: 0,
                                run_event_seq: 0,
                            };
                            short_circuit = Some((res, receipt, snap));
                            Ok(None)
                        } else {
                            Ok(Some((pg_report, pl, tid, iso, eval_excl, state_dir)))
                        }
                    }
                    Err(err) => {
                        if let Some(ref t) = tid {
                            gov.release_ticket(t, false);
                        }
                        Err(err)
                    }
                }
            };
            if let Some((res, receipt, snap_opt)) = short_circuit {
                if let Some(snap) = snap_opt {
                    self.persist_ticket_snapshot(snap, "pregate_short_circuit")
                        .await;
                }
                self.record_pregate_diagnostic_counts(&res.gate_diagnostics)
                    .await;
                return Ok((res, receipt));
            }
            match prep? {
                Some(v) => v,
                None => unreachable!("short_circuit handles None"),
            }
        };
        let (plan_tier, plan_needs_lease) = match &plan {
            super::eval_plan::EvalPlan::Run(rp) if !had_pre_eval => {
                (rp.tier, rp.evaluator.requires_global_benchmark_lease())
            }
            _ => (EvalTier::Smoke, false),
        };
        let bench_lease = crate::eval::slot_pool::acquire_eval_window_lease(
            &iso_cfg,
            eval_excl,
            Some(&state_dir),
            plan_tier,
            plan_needs_lease,
        )
        .await?;
        let eval_res = execute_eval_plan(&proposal, plan).await;
        drop(bench_lease);
        let (mut sandbox, mut report) = match eval_res {
            Ok(v) => v,
            Err(err) => {
                if let Some(ref tid) = ticket_id {
                    self.inner.lock().await.release_ticket(tid, false);
                }
                return Err(err);
            }
        };
        if iso_cfg.enable_linux_perf && !had_pre_eval {
            let perf = crate::eval::sample_hardware_perf(&iso_cfg);
            report.integrity.notes.push(format!(
                "hardware_perf backend={} instructions={:?} cycles={:?} page_faults={:?} cgroup_partition={:?}",
                perf.backend,
                perf.instructions,
                perf.cycles,
                perf.page_faults,
                perf.cgroup_partition
            ));
        }
        if !had_pre_eval {
            let escalation_plan = {
                let mut gov = self.inner.lock().await;
                let has_eval = overrides.evaluator_override.is_some() || gov.evaluator.is_some();
                if has_eval
                    && gov.should_escalate_fast_to_full(&report)
                    && let Some(fast_score) = report.primary_score.filter(|s| s.is_finite())
                {
                    let ws = gov.workspace.clone();
                    match gov.build_run_eval_plan(&proposal, EvalTier::Full, overrides) {
                        Ok(full_plan) => Ok(Some((fast_score, ws, full_plan))),
                        Err(err) => {
                            if let Some(ref tid) = ticket_id {
                                gov.release_ticket(tid, false);
                            }
                            Err((ws, err))
                        }
                    }
                } else {
                    Ok(None)
                }
            };
            let escalation_plan = match escalation_plan {
                Ok(plan) => plan,
                Err((ws, err)) => {
                    if let (Some(ws), Some(sb)) = (ws.as_ref(), sandbox.take())
                        && let Err(clean_err) = ws.cleanup(&sb).await
                    {
                        tracing::warn!(error = %clean_err, sandbox = %sb.id, "failed cleaning up fast-tier sandbox after escalation plan error");
                    }
                    return Err(err);
                }
            };
            if let Some((fast_score, ws, full_plan)) = escalation_plan {
                if let (Some(ws), Some(sb)) = (ws.as_ref(), sandbox.take())
                    && let Err(err) = ws.cleanup(&sb).await
                {
                    tracing::warn!(error = %err, sandbox = %sb.id, "failed cleaning up fast-tier sandbox before full escalation");
                }
                let esc_needs_lease = matches!(
                    &full_plan,
                    super::eval_plan::EvalPlan::Run(rp) if rp.evaluator.requires_global_benchmark_lease()
                );
                let esc_lease = crate::eval::slot_pool::acquire_eval_window_lease(
                    &iso_cfg,
                    eval_excl,
                    Some(&state_dir),
                    EvalTier::Full,
                    esc_needs_lease,
                )
                .await?;
                let esc_res = execute_eval_plan(&proposal, full_plan).await;
                drop(esc_lease);
                match esc_res {
                    Ok((full_sb, mut full_rep)) => {
                        full_rep
                            .measurements
                            .scalar_scores
                            .entry("proxy_score".to_owned())
                            .or_insert(fast_score);
                        sandbox = full_sb;
                        report = full_rep;
                    }
                    Err(err) => {
                        if let Some(ref tid) = ticket_id {
                            self.inner.lock().await.release_ticket(tid, false);
                        }
                        return Err(err);
                    }
                }
            }
        }
        self.inner
            .lock()
            .await
            .commit_evaluated_with_settlement(
                proposal,
                pre_gate_report,
                sandbox,
                report,
                settlement_builder,
            )
            .await
    }

    /// Executes one full deterministic 8-step cycle without holding the mutex across proposal or evaluation.
    pub async fn step_once(&self, proposer: &dyn VariationOperator) -> Result<CommitResult> {
        let ticket = self.next_task().await?;
        let insp_refs: Vec<&Program> = ticket.inspirations.iter().collect();
        let mut proposal = match proposer
            .propose(
                &ticket.selection,
                ticket.parent.as_ref(),
                &insp_refs,
                ticket.insights.as_ref(),
            )
            .await
        {
            Ok(p) => p,
            Err(err) => {
                self.release_ticket(&ticket.ticket_id, true).await;
                return Err(err);
            }
        };
        if proposal.ticket_id.is_none() {
            proposal.ticket_id = Some(ticket.ticket_id.clone());
        }
        if proposal.branch_index.is_none() {
            proposal.branch_index = ticket.branch_index;
        }
        self.evaluate_and_commit_with_tier(proposal, None, Some(ticket.recommended_tier))
            .await
    }

    /// Exports the current best program and metadata to `<out_dir>/best/best_program.<ext>`
    /// and `<out_dir>/best/best_program_info.json`.
    pub async fn export_best_files(&self, out_dir: &Path) -> Result<()> {
        self.inner.lock().await.export_best_files(out_dir)
    }

    /// Attempts a deterministic zero-LLM GEPA 3-way merge of two Pareto-frontier programs.
    pub async fn try_gepa_merge(&self) -> Option<Proposal> {
        self.inner.lock().await.try_gepa_merge()
    }

    /// Updates MCTS-AHD `ThoughtAlign` rationale on the node owning `candidate_id`.
    pub async fn update_mcts_thought(&self, candidate_id: CandidateId, thought: &str) -> bool {
        self.inner
            .lock()
            .await
            .update_mcts_thought(candidate_id, thought)
    }

    /// Plans, applies, and atomically persists cross-island elite migrations.
    pub async fn migrate(&self, iteration: Option<u64>) -> Result<Vec<MigrationMove>> {
        let (moves, persisted_migrants, island_rows, ada_state) = {
            let mut gov = self.inner.lock().await;
            let moves = gov
                .archive
                .plan_migrations(iteration.unwrap_or(gov.progress.iteration));
            if moves.is_empty() {
                return Ok(moves);
            }
            let now = Utc::now();
            let raw_created = gov.archive.apply_migrations_returning(&moves)?;
            let ada_updated = if gov.profile.enable_adaevolve {
                for (m_prog, _, _) in &raw_created {
                    if let Some(m_score) = program_primary_score(m_prog) {
                        let _delta = gov
                            .adaevolve
                            .receive_external_improvement(m_prog.island_id, m_score);
                    }
                }
                Some(gov.adaevolve.export_state())
            } else {
                None
            };
            let created: Vec<PersistedMigrant> = raw_created
                .into_iter()
                .map(|(m_prog, cell_key, move_record)| {
                    let map_elite_cell = cell_key.and_then(|ck| {
                        Some(MapEliteCellRow {
                            run_id: gov.run_id.clone(),
                            island_id: m_prog.island_id,
                            cell_key: ck,
                            candidate_id: m_prog.id,
                            score: program_primary_score(&m_prog)?,
                            features: m_prog.features.clone(),
                            updated_at: now,
                        })
                    });
                    PersistedMigrant {
                        program: m_prog,
                        map_elite_cell,
                        move_record,
                    }
                })
                .collect();
            gov.progress.islands = gov.archive.populations();
            let rows = gov.build_island_rows();
            (moves, created, rows, ada_updated)
        };
        if !persisted_migrants.is_empty() {
            let _seq = self
                .persistence
                .persist_migrations(self.run_id.clone(), persisted_migrants, island_rows)
                .await?;
            if let Some(ada) = ada_state {
                self.persistence
                    .upsert_bandit_state(self.run_id.clone(), ADAEVOLVE_STATE_KEY, ada)
                    .await?;
            }
        }
        Ok(moves)
    }

    /// Persists a WAL checkpoint, ledger fsync, and hard-stop snapshot (disk + SQLite).
    pub async fn checkpoint(&self) -> Result<()> {
        let (run_id, hs_json) = {
            let gov = self.inner.lock().await;
            gov.hard_stops.save(&gov.run_dir())?;
            let hs_json = serde_json::to_value(&gov.hard_stops).ok();
            (gov.run_id.clone(), hs_json)
        };
        if let Some(val) = hs_json {
            self.persistence
                .upsert_bandit_state(run_id.clone(), HARD_STOP_STATE_KEY, val)
                .await?;
        }
        self.persistence.checkpoint(run_id).await
    }

    /// Stores a new meta-reflection [`InsightSnapshot`].
    pub async fn record_insight(&self, insight: InsightSnapshot) -> Result<()> {
        self.persistence
            .insert_insight(self.run_id.clone(), insight.clone())
            .await?;
        self.inner.lock().await.latest_insight = Some(insight);
        Ok(())
    }

    /// Records an evolved [`StrategyPolicy`], hot-swapping live selector weights/strategy,
    /// enforcing monotonically incrementing versions, and persisting `WindowMonitor` state.
    pub async fn record_strategy(
        &self,
        mut policy: StrategyPolicy,
        window: Option<WindowMetrics>,
    ) -> Result<()> {
        let max_persisted_ver = self
            .persistence
            .list_strategies(self.run_id.clone())
            .await
            .unwrap_or_default()
            .iter()
            .map(|r| r.policy.version)
            .max()
            .unwrap_or(0);
        let (applied, wm_state) = {
            let mut gov = self.inner.lock().await;
            let min_next = max_persisted_ver.max(gov.strategy.version) + 1;
            if policy.version < min_next {
                policy.version = min_next;
            }
            let applied = gov.apply_live_strategy(policy);
            let wm = match gov.window_monitor.export_state() {
                Ok(v) => Some(v),
                Err(err) => {
                    tracing::warn!(error = %err, "failed serializing WindowMonitor after record_strategy");
                    None
                }
            };
            (applied, wm)
        };
        self.persistence
            .insert_strategy(self.run_id.clone(), applied, window)
            .await?;
        if let Some(wm) = wm_state {
            self.persistence
                .upsert_bandit_state(self.run_id.clone(), WINDOW_MONITOR_KEY, wm)
                .await?;
        }
        if let Ok(stamp) = Governor::query_db_stamp(&self.persistence, &self.run_id).await {
            self.inner.lock().await.loaded_db_stamp = stamp;
        }
        Ok(())
    }
}
