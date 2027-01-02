//! SQLite staleness stamps, atomic state-blob encoding/decoding, strategy parameter
//! application, and Dream-RSI trace trimming helpers for [`Governor`].

use std::collections::BTreeMap;

use chrono::Utc;

use crate::archive::CompositeArchiveIndex;
use crate::config::EvolutionConfig;
use crate::dream::{DreamEngine, TraceWorld};
use crate::error::Result;
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, IntegrityChecks, MeasurementTensor, Program, RunId,
    StrategyPolicy,
};
use crate::selection::UnifiedParentSelector;
use crate::storage::actor::PersistenceHandle;
use crate::storage::sqlite::{IslandStateRow, RunRecord};

use super::super::Governor;
use super::super::invalidation::MEASUREMENT_TRUST_KEY;
use super::super::presets::parse_parent_strategy;
use super::super::two_stage_promote::CONFIRM_QUEUE_STATE_KEY;
use super::super::types::{
    ACTIVE_TICKETS_KEY, ADA_PARADIGM_POOL_KEY, ADAEVOLVE_STATE_KEY, ADAPTIVE_ARCH_KEY,
    ADAPTIVE_BOLTZMANN_KEY, DNS_ARCHIVE_KEY, DREAM_ENGINE_KEY, E_DETECTOR_KEY, EPROCESS_STATE_KEY,
    FINAL_SIM_KEY, GATE_RECEIPTS_STATE_KEY, HARD_STOP_STATE_KEY, LEXICASE_STATE_KEY,
    MAX_TRACE_HISTORY, MCTS_TREE_KEY, MERGE_TRACKER_KEY, ONLINE_FDR_KEY, PARADIGM_SCHEDULER_KEY,
    PHASE_BREAKDOWN_KEY, PLAN_SEARCH_KEY, SCHEDULER_STATE_KEY, SOFT_GATE_STATE_KEY,
    TASK_PROFILE_KEY, TRUE_SUPERNET_KEY, WINDOW_MONITOR_KEY, WindowAccum, YARDSTICK_STATE_KEY,
};

impl Governor {
    /// Queries the committed `(run_control.revision, runs.total_evaluations, fingerprint)` stamp
    /// covering `runs`, `bandit_states`, `strategy_history`, `insights`, `paradigm_ledger`, and
    /// synthesis tables for reliable cross-process staleness detection.
    pub(in super::super) async fn query_db_stamp(
        persistence: &PersistenceHandle,
        run_id: &RunId,
    ) -> Result<(u64, u64, String)> {
        let rid = run_id.clone();
        persistence
            .query_store(move |store, _| {
                let conn = store.connection();
                let rev = crate::storage::sqlite_ledger::get_run_control(conn, &rid)?
                    .map_or(0, |c| c.revision);
                let (total_evals, updated_at) =
                    store.get_run(&rid)?.map_or((0, String::new()), |r| {
                        (r.total_evaluations, r.updated_at.to_rfc3339())
                    });
                let bandit_sig = bandit_states_stamp(conn, &rid)?;
                let (strat_cnt, strat_max_id, strat_max_ts): (i64, i64, String) = conn
                    .prepare_cached(
                        "SELECT COUNT(*), COALESCE(MAX(id), 0), COALESCE(MAX(created_at), '') FROM strategy_history WHERE run_id = ?1",
                    )?
                    .query_row(rusqlite::params![rid.as_str()], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                    })?;
                let (ins_cnt, ins_max_id, ins_max_ts): (i64, i64, String) = conn
                    .prepare_cached(
                        "SELECT COUNT(*), COALESCE(MAX(id), 0), COALESCE(MAX(updated_at), '') FROM insights WHERE run_id = ?1",
                    )?
                    .query_row(rusqlite::params![rid.as_str()], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                    })?;
                let para_sig = if sqlite_table_exists(conn, "paradigm_ledger")? {
                    let (cnt, max_ts): (i64, String) = conn
                        .prepare_cached(
                            "SELECT COUNT(*), COALESCE(MAX(created_at), '') FROM paradigm_ledger WHERE run_id = ?1",
                        )?
                        .query_row(rusqlite::params![rid.as_str()], |r| {
                            Ok((r.get(0)?, r.get(1)?))
                        })?;
                    format!("{cnt}:{max_ts}")
                } else {
                    "0:".to_owned()
                };
                let port_sig = synthesis_table_stamp(conn, "portfolio_specialists", &rid)?;
                let ceg_sig = synthesis_table_stamp(conn, "counterexample_archive", &rid)?;
                let prim_sig = synthesis_table_stamp(conn, "verified_primitives", &rid)?;
                let tpe_sig = if sqlite_table_exists(conn, "tpe_trials")? {
                    let (cnt, max_tid, state_len): (i64, i64, i64) = conn
                        .prepare_cached(
                            "SELECT COUNT(*), COALESCE(MAX(trial_id), -1), COALESCE(SUM(LENGTH(state)), 0) FROM tpe_trials WHERE run_id = ?1",
                        )?
                        .query_row(rusqlite::params![rid.as_str()], |r| {
                            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                        })?;
                    format!("{cnt}:{max_tid}:{state_len}")
                } else {
                    "0:-1:0".to_owned()
                };
                let fingerprint = format!(
                    "{updated_at}|b:{bandit_sig}|s:{strat_cnt}:{strat_max_id}:{strat_max_ts}|i:{ins_cnt}:{ins_max_id}:{ins_max_ts}|pl:{para_sig}|p:{port_sig}|c:{ceg_sig}|v:{prim_sig}|tpe:{tpe_sig}"
                );
                Ok((rev, total_evals, fingerprint))
            })
            .await
    }

    pub(in super::super) fn collect_persisted_states(&self) -> Vec<(String, serde_json::Value)> {
        let mut states = Vec::new();
        match self.scheduler.export_state() {
            Ok(v) => states.push((SCHEDULER_STATE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing scheduler state"),
        }
        match serde_json::to_value(&self.confirm_queue) {
            Ok(v) => states.push((CONFIRM_QUEUE_STATE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing confirm_queue"),
        }
        match serde_json::to_value(&self.paradigm_scheduler) {
            Ok(v) => states.push((PARADIGM_SCHEDULER_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing paradigm scheduler"),
        }
        if let Some(ref ep) = self.eprocess {
            states.push((EPROCESS_STATE_KEY.to_owned(), ep.export_json()));
        }
        if !self.active_phase_breakdown_ms.is_empty() || self.active_compile_tax_ms.is_some() {
            states.push((
                PHASE_BREAKDOWN_KEY.to_owned(),
                serde_json::json!({
                    "phase_breakdown_ms": self.active_phase_breakdown_ms,
                    "compile_tax_ms": self.active_compile_tax_ms,
                }),
            ));
        }
        states.push((
            ADAEVOLVE_STATE_KEY.to_owned(),
            self.adaevolve.export_state(),
        ));
        match self.window_monitor.export_state() {
            Ok(v) => states.push((WINDOW_MONITOR_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing WindowMonitor"),
        }
        if let Some(mcts) = self.selector.mcts() {
            match serde_json::to_value(mcts) {
                Ok(v) => states.push((MCTS_TREE_KEY.to_owned(), v)),
                Err(err) => tracing::warn!(error = %err, "failed serializing MctsTree"),
            }
        }
        match serde_json::to_value(&self.merge_tracker) {
            Ok(v) => states.push((MERGE_TRACKER_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing MergeTracker"),
        }
        match self.dream_engine.export_state() {
            Ok(v) => states.push((DREAM_ENGINE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing DreamEngine"),
        }
        if self.profile.enable_yardstick || !self.yardstick.entries().is_empty() {
            match serde_json::to_value(&self.yardstick) {
                Ok(v) => states.push((YARDSTICK_STATE_KEY.to_owned(), v)),
                Err(err) => tracing::warn!(error = %err, "failed serializing YardstickRegistry"),
            }
        }
        match self.selector.export_lexicase_state() {
            Ok(Some(v)) => states.push((LEXICASE_STATE_KEY.to_owned(), v)),
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(error = %err, "failed serializing EpsilonLexicaseSelector")
            }
        }
        match self.selector.export_boltzmann_state() {
            Ok(v) => states.push((ADAPTIVE_BOLTZMANN_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing BoltzmannSelectorState"),
        }
        match serde_json::to_value(&self.adaptive_arch) {
            Ok(v) => states.push((ADAPTIVE_ARCH_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing AdaptiveArchController"),
        }
        match serde_json::to_value(&self.active_tickets) {
            Ok(v) => states.push((ACTIVE_TICKETS_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing active_tickets"),
        }
        match serde_json::to_value(&self.dns_archive) {
            Ok(v) => states.push((DNS_ARCHIVE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing DominatedNoveltyArchive"),
        }
        match serde_json::to_value(&self.plan_search) {
            Ok(v) => states.push((PLAN_SEARCH_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing PlanSearchTree"),
        }
        if let Some(ref tp) = self.task_profile {
            match serde_json::to_value(tp) {
                Ok(v) => states.push((TASK_PROFILE_KEY.to_owned(), v)),
                Err(err) => tracing::warn!(error = %err, "failed serializing TaskProfile"),
            }
        }
        if let Some(ref sim) = self.last_final_sim {
            match serde_json::to_value(sim) {
                Ok(v) => states.push((FINAL_SIM_KEY.to_owned(), v)),
                Err(err) => {
                    tracing::warn!(error = %err, "failed serializing FinalSimulationReport")
                }
            }
        }
        match serde_json::to_value(&self.true_supernet) {
            Ok(v) => states.push((TRUE_SUPERNET_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing TrueSupernetState"),
        }
        match serde_json::to_value(&self.search_spine) {
            Ok(v) => states.push((
                super::super::search_spine::SEARCH_SPINE_STATE_KEY.to_owned(),
                v,
            )),
            Err(err) => tracing::warn!(error = %err, "failed serializing SearchSpine"),
        }
        match serde_json::to_value(&self.online_fdr) {
            Ok(v) => states.push((ONLINE_FDR_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing ELondController"),
        }
        match serde_json::to_value(&self.soft_gate_schedule) {
            Ok(v) => states.push((SOFT_GATE_STATE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing EpsilonSchedule"),
        }
        if !self.gate_receipts.is_empty() {
            match serde_json::to_value(&self.gate_receipts) {
                Ok(v) => states.push((GATE_RECEIPTS_STATE_KEY.to_owned(), v)),
                Err(err) => tracing::warn!(error = %err, "failed serializing gate_receipts"),
            }
        }
        match (
            serde_json::to_value(&self.drift_sr),
            serde_json::to_value(&self.drift_cusum),
        ) {
            (Ok(sr), Ok(cusum)) => states.push((
                E_DETECTOR_KEY.to_owned(),
                serde_json::json!({
                    "sr": sr,
                    "cusum": cusum,
                    "anchor_ref_ms": self.anchor_ref_ms,
                    "anchor_ref_unit": self.anchor_ref_ms.map(|_| "ms"),
                    "anchor_ref_score": self.progress.best_score,
                    "anchor_champion_id": self.anchor_champion_id.map(|id| id.to_string()),
                }),
            )),
            (Err(err), _) | (_, Err(err)) => {
                tracing::warn!(error = %err, "failed serializing drift detectors");
            }
        }
        match serde_json::to_value(&self.hard_stops) {
            Ok(v) => states.push((HARD_STOP_STATE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing HardStopState"),
        }
        match serde_json::to_value(&self.ada_paradigm_pool) {
            Ok(v) => states.push((ADA_PARADIGM_POOL_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing AdaParadigmPool"),
        }
        match serde_json::to_value(&self.trust_state) {
            Ok(v) => states.push((MEASUREMENT_TRUST_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing measurement_trust_state"),
        }
        states
    }

    pub(in super::super) fn build_island_rows(&self) -> Vec<IslandStateRow> {
        let now = Utc::now();
        self.progress
            .islands
            .iter()
            .map(|desc| {
                let st = self.adaevolve.state(desc.island_id);
                IslandStateRow {
                    run_id: self.run_id.clone(),
                    island_id: desc.island_id,
                    size: desc.size,
                    generation: desc.generation,
                    best_score: desc.best_score,
                    mean_score: desc.mean_score,
                    diversity: desc.diversity,
                    stagnation_steps: desc.stagnation_steps,
                    archive_fill_ratio: desc.archive_fill_ratio,
                    rmsprop_g: st.map_or(0.0, |s| s.accumulated_signal),
                    local_exploration_i: st.map_or(0.1, |s| s.search_intensity()),
                    updated_at: now,
                }
            })
            .collect()
    }

    pub(in super::super) fn to_run_record(&self, status: &str) -> RunRecord {
        RunRecord {
            id: self.run_id.clone(),
            name: self.config.run_name.clone(),
            preset: self.config.preset.to_string(),
            status: status.to_owned(),
            config: self.config.clone(),
            workspace_dir: self.config.workspace_dir.to_string_lossy().into_owned(),
            baseline_score: self.progress.baseline_score,
            best_score: self.progress.best_score,
            best_candidate_id: self.progress.best_candidate_id,
            iteration: self.progress.iteration,
            max_iterations: self.config.max_iterations,
            total_evaluations: self.progress.total_evaluations,
            accepted_count: self.progress.accepted_count,
            rejected_count: self.progress.rejected_count,
            stagnation_steps: self.progress.stagnation_steps,
            total_cost_usd: self.progress.total_cost_usd,
            git_accepted_oid: self.git_accepted_oid.clone(),
            created_at: self.created_at,
            updated_at: Utc::now(),
        }
    }

    pub(in super::super) fn current_trace_snapshot(&self) -> TraceWorld {
        let baseline = self.progress.baseline_score.unwrap_or(0.0);
        TraceWorld::from_programs(
            self.run_id.as_str(),
            self.dream_engine.cycle().saturating_add(1),
            self.dream_engine.catalog().task(),
            baseline,
            &self.trace_history,
        )
    }

    pub(in super::super) fn apply_live_strategy(
        &mut self,
        mut policy: StrategyPolicy,
    ) -> StrategyPolicy {
        if policy.score.is_none() {
            policy.score = Some(self.window_monitor.window_fitness());
        }
        self.selector
            .set_operator_weights(policy.operator_weights.clone());
        apply_strategy_parameters(
            &mut self.selector,
            &mut self.archive,
            &mut self.dream_engine,
            &policy,
            &self.config,
        );
        self.strategy = policy.clone();
        self.win = WindowAccum {
            start_iter: self.progress.iteration,
            ..WindowAccum::default()
        };
        let iter = self.progress.iteration;
        if let Some(best) = self.progress.best_score {
            self.window_monitor.reset(best, iter);
        }
        let _verdict = self
            .true_supernet
            .automaton
            .observe_and_monitor("strategy:evolved", true);
        policy
    }
}

fn sqlite_table_exists(conn: &rusqlite::Connection, table: &str) -> Result<bool> {
    let exists: i64 = conn
        .prepare_cached("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?1")?
        .query_row(rusqlite::params![table], |r| r.get(0))?;
    Ok(exists > 0)
}

fn bandit_states_stamp(conn: &rusqlite::Connection, run_id: &RunId) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::fmt::Write as _;

    let mut stmt = conn.prepare_cached(
        "SELECT name, state_json, updated_at FROM bandit_states WHERE run_id = ?1 ORDER BY name ASC",
    )?;
    let mut rows = stmt.query(rusqlite::params![run_id.as_str()])?;
    let mut hasher = Sha256::new();
    let mut count = 0u64;
    while let Some(row) = rows.next()? {
        let name: String = row.get(0)?;
        let state_json: String = row.get(1)?;
        let updated_at: String = row.get(2)?;
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update((state_json.len() as u64).to_le_bytes());
        hasher.update(state_json.as_bytes());
        hasher.update((updated_at.len() as u64).to_le_bytes());
        hasher.update(updated_at.as_bytes());
        count += 1;
    }
    let mut out = String::with_capacity(80);
    write!(out, "{count}:").expect("infallible String fmt");
    for b in hasher.finalize() {
        write!(out, "{b:02x}").expect("infallible String fmt");
    }
    Ok(out)
}

fn synthesis_table_stamp(
    conn: &rusqlite::Connection,
    table: &str,
    run_id: &RunId,
) -> Result<String> {
    if !sqlite_table_exists(conn, table)? {
        return Ok("0:0:".to_owned());
    }
    let sql = format!(
        "SELECT COUNT(*), COALESCE(SUM(length(payload_json)), 0), COALESCE(MAX(updated_at), '') FROM {table} WHERE run_id = ?1"
    );
    let (cnt, sum_len, max_ts): (i64, i64, String) = conn
        .prepare_cached(&sql)?
        .query_row(rusqlite::params![run_id.as_str()], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?;
    Ok(format!("{cnt}:{sum_len}:{max_ts}"))
}

/// Applies persisted or live [`StrategyPolicy`] parameters across selector, archive, and branch grid.
pub(in super::super) fn apply_strategy_parameters(
    selector: &mut UnifiedParentSelector,
    archive: &mut CompositeArchiveIndex,
    dream_engine: &mut DreamEngine,
    policy: &StrategyPolicy,
    config: &EvolutionConfig,
) {
    if !policy.operator_weights.is_empty() {
        selector.set_operator_weights(policy.operator_weights.clone());
    }
    if let Some(strat) = parse_parent_strategy(&policy.name, config) {
        selector.set_strategy(strat);
    }
    if let (Some(&expl), Some(&expt)) = (
        policy.parameters.get("exploration_ratio"),
        policy.parameters.get("exploitation_ratio"),
    ) && expl.is_finite()
        && expt.is_finite()
        && (expl + expt) <= 1.0 + 1e-6
        && expl >= 0.0
        && expt >= 0.0
    {
        selector.set_strategy(crate::selection::ParentStrategyKind::ThreeWayRatio {
            exploration_ratio: expl,
            exploitation_ratio: expt,
        });
    }
    if let Some(&mig) = policy.parameters.get("migration_rate")
        && mig.is_finite()
    {
        archive.set_migration_rate(mig);
    }
    let branch_opt = policy
        .parameters
        .get("branch_count")
        .copied()
        .filter(|v| v.is_finite() && *v >= 1.0)
        .map(|v| v.round() as usize);
    let refine_opt = policy
        .parameters
        .get("refine_count")
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v.round() as usize);
    if branch_opt.is_some() || refine_opt.is_some() {
        dream_engine
            .branch_grid_mut()
            .set_grid_dimensions(branch_opt, refine_opt);
    }
}

/// Bounds `trace_history` to `MAX_TRACE_HISTORY`, keeping seed index `0`, `best_candidate_id`,
/// and the newest entries in original chronological order.
pub(in super::super) fn trim_trace_history(
    history: &mut Vec<Program>,
    best_candidate_id: Option<CandidateId>,
) {
    if history.len() <= MAX_TRACE_HISTORY {
        return;
    }
    let best_idx = best_candidate_id.and_then(|bid| history.iter().position(|p| p.id == bid));
    let mut pinned = vec![0usize];
    if let Some(bi) = best_idx
        && bi != 0
    {
        pinned.push(bi);
    }
    let tail_keep = MAX_TRACE_HISTORY.saturating_sub(pinned.len());
    let tail_start = history.len().saturating_sub(tail_keep);
    let mut keep = Vec::with_capacity(MAX_TRACE_HISTORY);
    for (idx, prog) in history.drain(..).enumerate() {
        if pinned.contains(&idx) || idx >= tail_start {
            keep.push(prog);
        }
    }
    *history = keep;
}

/// Strips large source blobs from a [`Program`] while retaining metadata needed by Dream-RSI traces.
pub(in super::super) fn slim_program_for_trace(p: &Program) -> Program {
    let eval_report = p.eval_report.as_ref().map(|r| EvalReport {
        candidate_id: r.candidate_id,
        status: r.status,
        tier: r.tier,
        primary_score: r.primary_score,
        measurements: MeasurementTensor {
            scalar_scores: r.measurements.scalar_scores.clone(),
            cost_usd: r.measurements.cost_usd,
            runtime_ms: r.measurements.runtime_ms,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks {
            notes: Vec::new(),
            ..r.integrity
        },
        duration_ms: r.duration_ms,
        evaluated_at: r.evaluated_at,
        error_message: r.error_message.clone(),
    });
    Program {
        id: p.id,
        run_id: p.run_id.clone(),
        parent_id: p.parent_id,
        secondary_parent_ids: p.secondary_parent_ids.clone(),
        island_id: p.island_id,
        generation: p.generation,
        iteration_found: p.iteration_found,
        code: String::new(),
        language: p.language.clone(),
        code_hash: p.code_hash.clone(),
        git_oid: p.git_oid.clone(),
        metrics: p.metrics.clone(),
        features: BTreeMap::new(),
        eval_report,
        variation_op: p.variation_op,
        migrant: p.migrant,
        offspring_count: p.offspring_count,
        candidate_files: BTreeMap::new(),
        entrypoint_path: p.entrypoint_path.clone(),
        paradigm: p.paradigm.clone(),
        search_mode: p.search_mode,
        branch_index: p.branch_index,
        acceptance: p.acceptance,
        tokens_used: p.tokens_used,
        changes_description: p.effective_changes_description().map(str::to_owned),
        tpe_params: None,
        migrated_from_island: p.migrated_from_island,
        migration_reason: p.migration_reason.clone(),
        metadata: BTreeMap::new(),
        created_at: p.created_at,
    }
}

/// Extracts the finite primary score for an archived [`Program`].
pub(in super::super) fn program_primary_score(p: &Program) -> Option<f64> {
    p.eval_report
        .as_ref()
        .and_then(|r| r.primary_score)
        .or_else(|| p.metrics.get("combined_score").copied())
        .filter(|s| s.is_finite())
}
