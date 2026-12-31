//! Public [`EngineHandle`] APIs for `Brachis` task profiling, zero-budget precheck,
//! two-stage `PlanSearch` observation submission, and compact status telemetry.

use std::collections::BTreeMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::eqsat::{
    AegraphLang, AegraphReport, ElaborationConfig, EqSatConfig, EqSatOptimizer, EqSatReport,
    elaborate_aegraph, lift_function_from_source,
};
use crate::error::{BrachisError, Result};
use crate::eval::{
    DecomposedTiming, FinalRegimeSpec, FinalSimulationReport, simulate_final_regime,
};
use crate::model::{ParadigmAttempt, PreGateVerdict, Proposal, StrategyPolicy};
use crate::portfolio::{
    AutoFolioConfig, AutoFolioCvReport, PortfolioMember, evaluate_autofolio_loocv,
};
use crate::reformulate::GlobalPrimitiveStore;
use crate::supernet::{
    ENERGY_DIM, OperatorNode, StrategyDescriptor, StrategyOutcome, SupernetActionKind,
    SupernetActionReceipt, SupernetActionRequest, SupernetContext, SupernetInspectionDto,
    SupernetTicketExt, classify_activity, validate_strategy_policy_ir,
};
use crate::traits::ArchiveIndex;

use super::Governor;
use super::adaptive_arch::compute_instance_cost_cv;
use super::bytecode_audit::{
    BytecodeAuditReport, BytecodePolicy, audit_python_sources, evaluate_bytecode_policy,
};
use super::handle::EngineHandle;
use super::supernet::{
    FirstOrderObservation, PlanSearchTree, TaskProfile, TaskProfileInput, build_task_profile,
    compute_gap_ratio_eta, route_supernet_tier,
};
use super::types::{
    ADA_PARADIGM_POOL_KEY, FINAL_SIM_KEY, MCTS_TREE_KEY, PLAN_SEARCH_KEY, TASK_PROFILE_KEY,
    TRUE_SUPERNET_KEY,
};

/// Request payload for [`EngineHandle::profile_task`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileTaskRequest {
    pub problem_keywords: Vec<String>,
    pub incumbent_steady_ms: Option<f64>,
    pub target_steady_ms: Option<f64>,
    pub compile_load_ms_per_proc: Option<f64>,
    pub solve_ms_per_instance: Option<f64>,
    pub max_integer_bits: Option<usize>,
    pub rival_submitted_earlier: Option<bool>,
    pub source_files: BTreeMap<String, String>,
    pub final_regime: Option<FinalRegimeSpec>,
}

/// Output returned by [`EngineHandle::profile_task`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileTaskOutput {
    pub task_profile: TaskProfile,
    pub bytecode_audit: Option<BytecodeAuditReport>,
    pub bytecode_warnings: Vec<String>,
    pub final_sim: Option<FinalSimulationReport>,
    pub matched_cards: Vec<String>,
}

/// Output returned by [`EngineHandle::precheck_proposal`] without burning any iteration or ticket.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecheckOutput {
    pub ok: bool,
    pub hard_rejections: Vec<String>,
    pub warnings: Vec<String>,
    pub bytecode_audit: Option<BytecodeAuditReport>,
}

impl EngineHandle {
    /// Profiles task invariants, gap-ratio `eta`, CPython 3.13 bytecode health, global KB cards,
    /// and optional Final-regime simulation, persisting the resulting [`TaskProfile`].
    pub async fn profile_task(&self, req: ProfileTaskRequest) -> Result<ProfileTaskOutput> {
        let (profile, bc_report, bc_warnings, sim, matched_cards, bandit_state) = {
            let mut gov = self.inner.lock().await;
            let py_bin = gov
                .config
                .evaluator
                .python_bin
                .clone()
                .unwrap_or_else(|| "python3".to_owned());

            let mut py_files: BTreeMap<String, String> = req
                .source_files
                .iter()
                .filter(|(k, _)| k.ends_with(".py"))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            if py_files.is_empty()
                && let Some(best) = gov.best_program()
            {
                if !best.candidate_files.is_empty() {
                    for (k, v) in &best.candidate_files {
                        if k.ends_with(".py") {
                            py_files.insert(k.clone(), v.clone());
                        }
                    }
                } else if best.language.eq_ignore_ascii_case("python") {
                    let ep = best
                        .entrypoint_path
                        .clone()
                        .unwrap_or_else(|| "main.py".to_owned());
                    py_files.insert(ep, best.code.clone());
                }
            }

            let (bc_report, bc_warnings) = if !py_files.is_empty() {
                let audit = audit_python_sources(&py_files, &py_bin, Duration::from_secs(5));
                let policy_verdict = evaluate_bytecode_policy(
                    &audit,
                    &BytecodePolicy {
                        enforce_hard: false,
                        max_hot_locals: 16,
                        forbid_load_fast_check_in_hot: true,
                        max_compile_tax_bytes: gov.config.metrology.max_compile_tax_bytes,
                        forbid_raw_split: true,
                        hot_function_names: Vec::new(),
                    },
                );
                let mut warns = policy_verdict.warnings;
                warns.extend(policy_verdict.hard_violations);
                (Some(audit), warns)
            } else {
                (None, Vec::new())
            };

            let eval_summary = gov.portfolio.evaluate();
            let compile_tax_pct = match (req.compile_load_ms_per_proc, req.solve_ms_per_instance) {
                (Some(c), Some(s)) if c + s > 0.0 => {
                    let n = req
                        .final_regime
                        .as_ref()
                        .or(gov.config.metrology.final_regime.as_ref())
                        .map_or(256.0, |spec| spec.dev_instances_per_file.max(1) as f64);
                    100.0 * c / (c + n * s).max(1e-9)
                }
                _ => crate::selection::compute_amdahl_attribution(
                    &gov.active_phase_breakdown_ms,
                    gov.active_compile_tax_ms,
                )
                .1
                .unwrap_or(0.0),
            };
            let live_cost_cv = if !eval_summary.per_instance_vbs_ms.is_empty() {
                compute_instance_cost_cv(&eval_summary.per_instance_vbs_ms)
            } else {
                gov.best_program()
                    .and_then(|p| p.eval_report.as_ref())
                    .and_then(super::synthesis::collect_instance_costs)
                    .map_or(0.0, |c| compute_instance_cost_cv(&c))
            };
            let source_bytes = bc_report.as_ref().map_or_else(
                || req.source_files.values().map(String::len).sum(),
                |a| a.total_source_bytes,
            );
            let spec_opt = req
                .final_regime
                .clone()
                .or_else(|| gov.config.metrology.final_regime.clone());
            let final_sim = spec_opt.and_then(|spec| {
                let compile = req.compile_load_ms_per_proc.or(gov.active_compile_tax_ms)?;
                let solve = req.solve_ms_per_instance?;
                Some(simulate_final_regime(
                    &spec,
                    DecomposedTiming {
                        compile_load_ms_per_proc: compile,
                        solve_ms_per_instance: solve,
                        source_bytes,
                    },
                    req.target_steady_ms
                        .or(gov.config.metrology.rival_steady_ms),
                    req.rival_submitted_earlier
                        .unwrap_or(gov.config.metrology.rival_submitted_earlier),
                ))
            });

            let inc_ms = req
                .incumbent_steady_ms
                .or_else(|| final_sim.as_ref().map(|s| s.est_cloud_dev_ms));
            let tgt_ms = req
                .target_steady_ms
                .or(gov.config.metrology.rival_steady_ms);

            let matched_cards = match GlobalPrimitiveStore::open_default() {
                Ok(store) => {
                    if let Err(err) = store.seed_builtin_cards() {
                        tracing::debug!(error = %err, "global KB seed skipped");
                    }
                    let lang = gov.config.language.as_deref().unwrap_or("python");
                    store
                        .query_matching(&req.problem_keywords, lang, 4)
                        .unwrap_or_default()
                        .into_iter()
                        .map(|c| c.card_id)
                        .collect::<Vec<_>>()
                }
                Err(err) => {
                    tracing::debug!(error = %err, "global KB unavailable during profile_task");
                    Vec::new()
                }
            };

            let profile = build_task_profile(TaskProfileInput {
                problem_keywords: &req.problem_keywords,
                compile_tax_pct,
                instance_count: eval_summary.instance_count,
                instance_cost_cv: live_cost_cv,
                max_integer_bits: req.max_integer_bits.unwrap_or(0),
                incumbent_steady_ms: inc_ms,
                target_steady_ms: tgt_ms,
                stagnation_steps: gov.progress.stagnation_steps,
                matched_card_ids: &matched_cards,
            });
            gov.task_profile = Some(profile.clone());
            if let Some(ref s) = final_sim {
                gov.last_final_sim = Some(s.clone());
            }
            let payload = serde_json::to_value(&profile)?;
            (
                profile,
                bc_report,
                bc_warnings,
                final_sim,
                matched_cards,
                payload,
            )
        };
        let _ev = self
            .persistence
            .upsert_bandit_state(
                self.run_id.clone(),
                TASK_PROFILE_KEY.to_owned(),
                bandit_state,
            )
            .await?;
        if let Some(ref s) = sim {
            let sim_json = serde_json::to_value(s)?;
            let _ev_sim = self
                .persistence
                .upsert_bandit_state(self.run_id.clone(), FINAL_SIM_KEY.to_owned(), sim_json)
                .await?;
        }
        self.refresh_loaded_db_stamp().await;
        Ok(ProfileTaskOutput {
            task_profile: profile,
            bytecode_audit: bc_report,
            bytecode_warnings: bc_warnings,
            final_sim: sim,
            matched_cards,
        })
    }

    /// Runs zero-budget static, compliance, novelty, and CPython 3.13 bytecode checks without
    /// consuming any `iteration`, `ticket_id`, or `total_evaluations`.
    pub async fn precheck_proposal(&self, mut proposal: Proposal) -> Result<PrecheckOutput> {
        let (py_bin, max_compile_tax_bytes) = {
            let gov = self.inner.lock().await;
            gov.apply_ticket_fields(&mut proposal);
            if proposal.parent_id.is_none()
                && (proposal.effective_require_structural_change()
                    || gov.config.scope.enforce_evolve_blocks)
            {
                proposal.parent_id = gov.best_program().map(|p| p.id);
            }
            (
                gov.config
                    .evaluator
                    .python_bin
                    .as_deref()
                    .unwrap_or("python3")
                    .to_owned(),
                gov.config.metrology.max_compile_tax_bytes,
            )
        };
        let mut py_files = BTreeMap::new();
        for (k, v) in &proposal.candidate_files {
            if k.ends_with(".py") {
                py_files.insert(k.clone(), v.clone());
            }
        }
        if py_files.is_empty()
            && proposal
                .effective_target_file()
                .is_some_and(|f| f.ends_with(".py"))
            && !proposal.proposed_code.is_empty()
        {
            py_files.insert(
                proposal
                    .effective_target_file()
                    .unwrap_or("main.py")
                    .to_owned(),
                proposal.proposed_code.clone(),
            );
        }
        // Run the Python bytecode audit once outside the Governor lock, then pass it into pre-gate.
        let (bc_report, bc_warnings) = if !py_files.is_empty() {
            let audit = audit_python_sources(&py_files, &py_bin, Duration::from_secs(5));
            let pol = evaluate_bytecode_policy(
                &audit,
                &BytecodePolicy {
                    enforce_hard: false,
                    max_hot_locals: 16,
                    forbid_load_fast_check_in_hot: true,
                    max_compile_tax_bytes,
                    forbid_raw_split: true,
                    hot_function_names: Vec::new(),
                },
            );
            (Some(audit), pol.warnings)
        } else {
            (None, Vec::new())
        };
        let verdict = {
            let gov = self.inner.lock().await;
            let parent = proposal
                .parent_id
                .and_then(|pid| gov.archive.get(pid))
                .or_else(|| gov.best_program());
            gov.pre_gate_check_with_audit(&proposal, parent, bc_report.as_ref())
        };
        let (hard_rejections, mut warnings) = match verdict {
            PreGateVerdict::Pass => (Vec::new(), Vec::new()),
            PreGateVerdict::Warn { warnings } => (Vec::new(), warnings),
            PreGateVerdict::Reject { reasons } => (reasons, Vec::new()),
        };
        warnings.extend(bc_warnings);
        Ok(PrecheckOutput {
            ok: hard_rejections.is_empty(),
            hard_rejections,
            warnings,
            bytecode_audit: bc_report,
        })
    }

    /// Submits first-order mathematical/VM observations into the run's [`PlanSearchTree`],
    /// generating second-order composite sketches and persisting them atomically.
    pub async fn submit_observations(
        &self,
        observations: Vec<FirstOrderObservation>,
        max_sketches: usize,
    ) -> Result<PlanSearchTree> {
        let (tree, json_val) = {
            let mut gov = self.inner.lock().await;
            gov.plan_search
                .submit_observations(observations, max_sketches)
                .map_err(BrachisError::Validation)?;
            let snapshot = gov.plan_search.clone();
            let val = serde_json::to_value(&snapshot)?;
            (snapshot, val)
        };
        let _ev = self
            .persistence
            .upsert_bandit_state(self.run_id.clone(), PLAN_SEARCH_KEY.to_owned(), json_val)
            .await?;
        self.refresh_loaded_db_stamp().await;
        Ok(tree)
    }

    /// Returns the persisted [`TaskProfile`] snapshot for this run, if profiled.
    pub async fn task_profile_snapshot(&self) -> Option<TaskProfile> {
        self.inner.lock().await.task_profile.clone()
    }

    /// Returns the latest simulated [`FinalSimulationReport`] for this run, if computed.
    pub async fn last_final_sim_snapshot(&self) -> Option<FinalSimulationReport> {
        self.inner.lock().await.last_final_sim.clone()
    }

    /// Returns a read-only inspection snapshot of the unified true supernet.
    pub async fn supernet_inspection(&self) -> SupernetInspectionDto {
        self.inner.lock().await.true_supernet.inspect()
    }

    /// Executes a unified supernet control action across MCP, CLI, and LLM callers.
    pub async fn execute_supernet_action(
        &self,
        req: SupernetActionRequest,
    ) -> Result<SupernetActionReceipt> {
        let action = req.action;
        match action {
            SupernetActionKind::Inspect => {
                let dto = self.supernet_inspection().await;
                let paradigm_attempts = self.list_paradigm_attempts(50).await.unwrap_or_default();
                let mut detail = serde_json::to_value(dto.clone())?;
                if let Some(obj) = detail.as_object_mut() {
                    obj.insert(
                        "paradigm_attempts".to_owned(),
                        serde_json::to_value(paradigm_attempts)?,
                    );
                }
                Ok(SupernetActionReceipt {
                    action,
                    ok: true,
                    summary: format!(
                        "supernet inspect: ebr_updates={}, asg_states={}, dag_updates={}",
                        dto.ebr_updates, dto.asg_state_count, dto.dag_policy_updates
                    ),
                    detail,
                })
            }
            SupernetActionKind::GepaMerge => {
                let prop = self.try_gepa_merge().await;
                let found = prop.is_some();
                Ok(SupernetActionReceipt {
                    action,
                    ok: true,
                    summary: if found {
                        "gepa Pareto merge proposal generated".to_owned()
                    } else {
                        "no complementary GEPA merge pair available".to_owned()
                    },
                    detail: serde_json::json!({ "proposal": prop }),
                })
            }
            SupernetActionKind::MctsThoughtAlign => {
                let cid_raw = req
                    .payload
                    .get("candidate_id")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| {
                        BrachisError::Validation(
                            "mcts_thought_align requires payload.candidate_id".to_owned(),
                        )
                    })?;
                let cid: crate::model::CandidateId = cid_raw.parse().map_err(|e| {
                    BrachisError::Validation(format!("invalid candidate_id '{cid_raw}': {e}"))
                })?;
                let thought = req
                    .payload
                    .get("thought")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                let updated = self.update_mcts_thought(cid, &thought).await;
                let (mcts_json, supernet_json) = {
                    let mut gov = self.inner.lock().await;
                    let _v = gov
                        .true_supernet
                        .automaton
                        .observe_and_monitor("diagnose:ok", updated);
                    let mcts = if updated {
                        gov.selector.mcts().map(serde_json::to_value).transpose()?
                    } else {
                        None
                    };
                    let sup = serde_json::to_value(&gov.true_supernet)?;
                    (mcts, sup)
                };
                if let Some(mcts_val) = mcts_json {
                    self.persistence
                        .upsert_bandit_state(
                            self.run_id.clone(),
                            MCTS_TREE_KEY.to_owned(),
                            mcts_val,
                        )
                        .await?;
                }
                self.persistence
                    .upsert_bandit_state(
                        self.run_id.clone(),
                        TRUE_SUPERNET_KEY.to_owned(),
                        supernet_json,
                    )
                    .await?;
                self.refresh_loaded_db_stamp().await;
                Ok(SupernetActionReceipt {
                    action,
                    ok: updated,
                    summary: if updated {
                        format!("aligned MCTS thought for {cid}")
                    } else {
                        format!("candidate {cid} not found in active MCTS tree")
                    },
                    detail: serde_json::json!({ "candidate_id": cid, "updated": updated }),
                })
            }
            SupernetActionKind::EvolveStrategy => {
                let policy_val = req
                    .payload
                    .get("policy")
                    .cloned()
                    .unwrap_or_else(|| req.payload.clone());
                let policy: StrategyPolicy = serde_json::from_value(policy_val).map_err(|e| {
                    BrachisError::Validation(format!("invalid strategy policy payload: {e}"))
                })?;
                let (signal, window) = {
                    let gov = self.inner.lock().await;
                    (gov.current_signal(None), gov.current_window_metrics())
                };
                validate_strategy_policy_ir(&policy, &signal, &window)
                    .map_err(BrachisError::Validation)?;
                let use_dream = req
                    .payload
                    .get("use_dream_replay")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let force = req
                    .payload
                    .get("force")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                if use_dream {
                    let include_shared = req
                        .payload
                        .get("include_shared_pool")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    let (promoted, cmp) = self
                        .promote_policy_via_dream(policy, include_shared, force)
                        .await?;
                    Ok(SupernetActionReceipt {
                        action,
                        ok: promoted,
                        summary: if promoted {
                            format!(
                                "strategy promoted via dream replay (delta={:+.4})",
                                cmp.reward_delta
                            )
                        } else {
                            format!(
                                "strategy deferred by dream replay (delta={:+.4})",
                                cmp.reward_delta
                            )
                        },
                        detail: serde_json::to_value(cmp)?,
                    })
                } else {
                    self.record_strategy(policy, Some(window)).await?;
                    Ok(SupernetActionReceipt {
                        action,
                        ok: true,
                        summary: "strategy policy validated, applied, and window monitor reset"
                            .to_owned(),
                        detail: serde_json::json!({ "applied": true }),
                    })
                }
            }
            SupernetActionKind::ResetWindowMonitor => {
                self.reset_window_monitor().await?;
                Ok(SupernetActionReceipt {
                    action,
                    ok: true,
                    summary: "window monitor reset".to_owned(),
                    detail: serde_json::json!({ "reset": true }),
                })
            }
            SupernetActionKind::CommitParadigm => {
                let mut payload = req.payload.clone();
                if let Some(obj) = payload.as_object_mut()
                    && !obj.contains_key("run_id")
                {
                    obj.insert(
                        "run_id".to_owned(),
                        serde_json::Value::String(self.run_id.to_string()),
                    );
                }
                let attempt: ParadigmAttempt = serde_json::from_value(payload).map_err(|e| {
                    BrachisError::Validation(format!("invalid paradigm_attempt payload: {e}"))
                })?;
                let paradigm_name = attempt.paradigm.clone();
                let cur_iter = self.inner.lock().await.progress.iteration;
                self.record_paradigm_attempt(attempt).await?;
                let (pool_json, supernet_json) = {
                    let mut gov = self.inner.lock().await;
                    gov.ada_paradigm_pool.enqueue(&paradigm_name, cur_iter, 3);
                    let pool = serde_json::to_value(&gov.ada_paradigm_pool)?;
                    let sup = serde_json::to_value(&gov.true_supernet)?;
                    (pool, sup)
                };
                self.persistence
                    .upsert_bandit_state(
                        self.run_id.clone(),
                        ADA_PARADIGM_POOL_KEY.to_owned(),
                        pool_json,
                    )
                    .await?;
                self.persistence
                    .upsert_bandit_state(
                        self.run_id.clone(),
                        TRUE_SUPERNET_KEY.to_owned(),
                        supernet_json,
                    )
                    .await?;
                self.refresh_loaded_db_stamp().await;
                Ok(SupernetActionReceipt {
                    action,
                    ok: true,
                    summary: format!("recorded paradigm attempt '{paradigm_name}'"),
                    detail: serde_json::json!({ "paradigm": paradigm_name }),
                })
            }
            SupernetActionKind::ReleaseTicket => {
                let tid = req
                    .payload
                    .get("ticket_id")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| {
                        BrachisError::Validation(
                            "release_ticket requires payload.ticket_id".to_owned(),
                        )
                    })?;
                let record_failure = req
                    .payload
                    .get("record_failure")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let released = self.release_ticket(tid, record_failure).await;
                Ok(SupernetActionReceipt {
                    action,
                    ok: released,
                    summary: if released {
                        format!("released ticket {tid}")
                    } else {
                        format!("ticket {tid} not active")
                    },
                    detail: serde_json::json!({ "ticket_id": tid, "released": released }),
                })
            }
        }
    }

    /// Lifts a function into Cranelift-style `aegraph`, elaborates GVN/LICM/16-slot remat/page-fault
    /// passes, and runs bounded `egglog` optimization on up to 4 extracted pure expressions.
    pub async fn optimize_function_aegraph(
        &self,
        source: &str,
        function_name: &str,
        lang: AegraphLang,
        eqsat_cfg: Option<EqSatConfig>,
    ) -> Result<(AegraphReport, Vec<EqSatReport>)> {
        let func = lift_function_from_source(source, function_name, lang)
            .map_err(BrachisError::Validation)?;
        let report = elaborate_aegraph(&func, &ElaborationConfig::default());
        let cfg = eqsat_cfg.unwrap_or_default();
        let optimizer = EqSatOptimizer::new(cfg);
        let mut expr_reports = Vec::new();
        for expr in report.extracted_exprs.iter().take(4) {
            match optimizer.optimize_with_rules(expr, &[]) {
                Ok(rep) => expr_reports.push(rep),
                Err(err) => {
                    tracing::debug!(expr = %expr, error = %err, "aegraph expr eqsat skipped")
                }
            }
        }
        Ok((report, expr_reports))
    }

    /// Gathers portfolio and accepted archive members with aligned instance timings/features and
    /// runs Leave-One-Out CV `AutoFolio` pairwise regret dispatcher synthesis (`n >= 4`).
    pub async fn synthesize_autofolio_dispatch(
        &self,
        feature_costs_ms: BTreeMap<String, f64>,
    ) -> Result<AutoFolioCvReport> {
        let (members, features, compile_tax_ms) = {
            let gov = self.inner.lock().await;
            let mut by_id: BTreeMap<String, PortfolioMember> = gov
                .portfolio
                .members()
                .iter()
                .map(|m| (m.candidate_id.clone(), m.clone()))
                .collect();
            let mut feats = BTreeMap::new();
            for prog in gov.archive.all_programs() {
                if !prog.is_accepted() {
                    continue;
                }
                let Some(ref rep) = prog.eval_report else {
                    continue;
                };
                for (inst, fmap) in super::synthesis::extract_instance_features(rep) {
                    feats.entry(inst).or_insert(fmap);
                }
                if let Some(costs) = super::synthesis::collect_instance_costs(rep) {
                    let cid = prog.id.to_string();
                    let label = prog
                        .paradigm
                        .clone()
                        .unwrap_or_else(|| format!("cand_{}", prog.iteration_found));
                    by_id
                        .entry(cid.clone())
                        .or_insert_with(|| PortfolioMember::new(cid, label, costs));
                }
            }
            let list: Vec<PortfolioMember> = by_id.into_values().collect();
            let tax = gov.active_compile_tax_ms.unwrap_or(0.0).max(0.0);
            (list, feats, tax)
        };
        let cfg = AutoFolioConfig {
            feature_costs_ms,
            compile_tax_ms_per_specialist: compile_tax_ms,
            ..AutoFolioConfig::default()
        };
        Ok(evaluate_autofolio_loocv(&members, &features, &cfg))
    }
}

/// Returns `true` when `measurements` carries a time-dimensioned metric suitable for
/// anchoring baseline-drift detectors reported as `anchor_ref_ms`.
pub(super) fn has_time_dimensioned_metric(measurements: &crate::model::MeasurementTensor) -> bool {
    measurements.runtime_ms.is_some()
        || [
            "net_cpu_us",
            "cpu_us",
            "runtime_ms",
            "solve_ms",
            "wall_time_ms",
        ]
        .iter()
        .any(|k| {
            measurements.sample_stats.contains_key(*k)
                || measurements.scalar_scores.contains_key(*k)
        })
}

/// Inputs for Shiryaev-Roberts / CUSUM baseline-anchor drift detection on commit.
pub(super) struct DriftAnchorCheck<'a> {
    pub(super) paired_baseline_samples: &'a [f64],
    pub(super) candidate_samples: &'a [f64],
    pub(super) prev_best_id: Option<crate::model::CandidateId>,
    pub(super) champion_promoted: bool,
    pub(super) current_best_id: Option<crate::model::CandidateId>,
    pub(super) is_time_metric: bool,
}

pub(super) struct SupernetCommitUpdate<'a> {
    pub(super) slot: usize,
    pub(super) parent_id: Option<crate::model::CandidateId>,
    pub(super) child_id: crate::model::CandidateId,
    pub(super) op_used: Option<OperatorNode>,
    pub(super) supernet_context: Option<SupernetContext>,
    pub(super) paradigm_label: &'a str,
    pub(super) compile_tax_pct: f64,
    pub(super) bitwise_density: f64,
    pub(super) accepted: bool,
    pub(super) champion_promoted: bool,
    pub(super) improved_parent: bool,
    pub(super) novel_niche: bool,
    pub(super) valid_measurement: bool,
    pub(super) rel_gain: f64,
    pub(super) cost_usd: f64,
    pub(super) runtime_ms: f64,
    pub(super) pregate_rejected: bool,
}

impl Governor {
    /// Builds a latent [`SupernetContext`], samples the unified MaAS/AgentConductor operator DAG,
    /// and packs a compact [`SupernetTicketExt`] for the issued ticket.
    pub(super) fn sample_supernet_for_ticket(
        &mut self,
        slot: usize,
        compile_tax_pct: f64,
        exploration_intensity: f64,
        strategy_cluster: Option<String>,
    ) -> (SupernetTicketExt, SupernetContext) {
        let gap_ratio_eta = self
            .task_profile
            .as_ref()
            .and_then(|tp| tp.gap_ratio_eta)
            .or_else(|| {
                compute_gap_ratio_eta(
                    self.last_final_sim.as_ref().map(|s| s.est_cloud_dev_ms),
                    self.config.metrology.rival_steady_ms,
                )
            });
        let verdict = self
            .true_supernet
            .automaton
            .monitor(&self.true_supernet.automaton.recent_trace);
        let tabu_operators = verdict
            .tabu_symbols
            .iter()
            .flat_map(|s| operators_for_asg_symbol(s))
            .collect::<Vec<_>>();
        let slot_state = self.true_supernet.ebr.trajectories.get(&slot);
        let diversity = if self.dns_archive.is_empty() {
            0.5
        } else {
            self.dns_archive.normalized_diversity()
        };
        let state_features =
            self.build_latent_features(compile_tax_pct, 0.0, 0.0, diversity, false);
        let fsm_pos_priors = self.compute_fsm_prefix_priors(&verdict.current_state);
        let ebr_reference_energy = slot_state
            .and_then(|t| {
                t.initial_energy.or_else(|| {
                    t.history
                        .first()
                        .map(|z0| self.true_supernet.ebr.energy(z0))
                })
            })
            .filter(|e| e.is_finite() && *e > 0.0);
        let ctx = SupernetContext {
            state_features,
            current_asg_state: verdict.current_state.clone(),
            gap_ratio_eta,
            exploration_intensity: exploration_intensity.clamp(0.0, 1.0),
            is_stagnating: self.window_monitor.is_stagnating()
                || self.progress.stagnation_steps >= 4,
            has_specialists: !self.portfolio.is_empty(),
            has_mcts_active: self.selector.mcts().is_some(),
            compile_tax_pct,
            tabu_operators,
            fsm_pos_priors,
            ebr_energy: slot_state.map(|t| t.energy),
            ebr_reference_energy,
            ebr_converged: slot_state.is_some_and(|t| t.converged),
        };
        let seed = self
            .config
            .random_seed
            .wrapping_add(self.progress.iteration.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(slot as u64);
        let sampled = self.true_supernet.dag_policy.sample_dag(&ctx, seed);
        self.true_supernet.last_context = Some(ctx.clone());
        self.true_supernet.last_sampled = Some(sampled.clone());
        let ext = self
            .true_supernet
            .build_ticket_ext(&sampled, &verdict, slot, strategy_cluster);
        (ext, ctx)
    }

    /// Checks baseline-anchor drift using Shiryaev-Roberts and CUSUM changepoint e-detectors.
    ///
    /// Checks baseline-anchor drift using Shiryaev-Roberts and CUSUM changepoint e-detectors.
    ///
    /// First evaluates `paired_baseline_samples` against the pre-commit incumbent (`prev_best_id`)
    /// so a sustained anchor shift is observed even on iterations that promote a new champion.
    /// On promotion, updates `anchor_champion_id`; only re-anchors `anchor_ref_ms` and resets the
    /// detectors when explicit runtime `candidate_samples` exist for the new champion.
    pub(super) fn check_baseline_drift_on_commit_for_champion(
        &mut self,
        input: DriftAnchorCheck<'_>,
    ) -> bool {
        // Never feed dimensionless maximize-score baselines into `observe_anchor_ms` / `anchor_ref_ms`.
        if self.champion_gate.higher_is_better && !input.is_time_metric {
            return false;
        }
        let mean_positive = |vals: &[f64]| -> Option<f64> {
            let finite: Vec<f64> = vals
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .collect();
            (!finite.is_empty()).then(|| finite.iter().sum::<f64>() / finite.len() as f64)
        };
        let mean_opt = mean_positive(input.paired_baseline_samples);
        let cand_mean_opt = mean_positive(input.candidate_samples);
        let mut triggered = false;

        if self.config.metrology.enable_drift_detector
            && let Some(mean_val) = mean_opt
        {
            if let Some(ref_ms) = self.anchor_ref_ms {
                if self.anchor_champion_id == input.prev_best_id {
                    let sr_act = self.drift_sr.observe_anchor_ms(mean_val, ref_ms);
                    let cu_act = self.drift_cusum.observe_anchor_ms(mean_val, ref_ms);
                    triggered = matches!(
                        sr_act,
                        crate::eval::DriftRecalibrationAction::RecalibrateAnchor { .. }
                    ) || matches!(
                        cu_act,
                        crate::eval::DriftRecalibrationAction::RecalibrateAnchor { .. }
                    );
                    if triggered {
                        tracing::warn!(
                            old_ref_ms = ref_ms,
                            new_ref_ms = mean_val,
                            sr_stat = self.drift_sr.statistic(),
                            cusum_stat = self.drift_cusum.statistic(),
                            "baseline anchor drift detected; recalibrating reference anchor"
                        );
                        self.anchor_ref_ms = Some(mean_val);
                        self.drift_sr.reset_after_trigger();
                        self.drift_cusum.reset_after_trigger();
                        if let Some(prev_id) = input.prev_best_id {
                            self.archive.clear_program_sample_stats(prev_id);
                        }
                    }
                }
            } else {
                self.anchor_ref_ms = Some(mean_val);
                self.anchor_champion_id = input.current_best_id;
            }
        }

        if input.champion_promoted {
            self.anchor_champion_id = input.current_best_id;
            if let Some(cand_mean) = cand_mean_opt {
                self.anchor_ref_ms = Some(cand_mean);
            } else {
                self.anchor_ref_ms = None;
            }
            self.drift_sr.reset_after_trigger();
            self.drift_cusum.reset_after_trigger();
        }
        triggered
    }

    /// Updates EBR, ASG automaton, MaAS DAG policy, strategy space, `TaskProfile` tier routing,
    /// and optional cross-run SQLite priors after a candidate evaluation commits.
    pub(super) fn update_true_supernet_on_commit(&mut self, upd: SupernetCommitUpdate<'_>) {
        let diversity = if self.dns_archive.is_empty() {
            0.5
        } else {
            self.dns_archive.normalized_diversity()
        };
        let z_child = self.build_latent_features(
            upd.compile_tax_pct,
            upd.bitwise_density,
            upd.runtime_ms,
            diversity,
            upd.pregate_rejected,
        );
        let z_prev = self
            .true_supernet
            .ebr
            .trajectories
            .get(&upd.slot)
            .and_then(|s| s.history.last().copied());
        let verified_gain = upd.valid_measurement && (upd.champion_promoted || upd.improved_parent);
        let slot_state = self.true_supernet.ebr.record_step(
            upd.slot,
            z_child,
            Some(upd.paradigm_label.to_owned()),
            upd.valid_measurement.then_some(verified_gain),
        );
        let (z_better, z_worse) = match (z_prev, verified_gain) {
            (Some(p), true) => (Some(z_child), Some(p)),
            (Some(p), false) => (Some(p), Some(z_child)),
            (None, _) => (None, None),
        };
        self.true_supernet.ebr.online_update_with_calibration(
            z_better,
            z_worse,
            slot_state.last_residual,
            verified_gain,
            false,
        );
        if upd.novel_niche {
            let mut all_niches: Vec<String> = self
                .true_supernet
                .strategy_space
                .cluster_counts
                .keys()
                .cloned()
                .collect();
            if !all_niches.iter().any(|n| n == upd.paradigm_label) {
                all_niches.push(upd.paradigm_label.to_owned());
            }
            let _assigned = self.true_supernet.ebr.assign_reverse_sxm(
                upd.slot,
                &[upd.paradigm_label.to_owned()],
                &all_niches,
            );
        }

        let op_node = upd
            .op_used
            .or_else(|| {
                self.true_supernet
                    .last_sampled
                    .as_ref()
                    .map(|s| s.active_operator)
            })
            .unwrap_or(OperatorNode::MicroSlotRefine);
        let outcome_str = if upd.pregate_rejected {
            "block"
        } else if !upd.valid_measurement {
            "fail"
        } else if upd.champion_promoted || upd.improved_parent {
            "win"
        } else {
            "stag"
        };
        let sym = if upd.pregate_rejected {
            "pregate:block".to_owned()
        } else {
            classify_activity(op_node.asg_prefix(), outcome_str)
        };
        let _verdict = self
            .true_supernet
            .automaton
            .observe_and_monitor(&sym, verified_gain);

        let reward = if upd.champion_promoted {
            1.0 + upd.rel_gain.clamp(0.0, 2.0)
        } else if upd.improved_parent {
            0.5
        } else if upd.accepted {
            0.15
        } else if upd.pregate_rejected {
            -0.3
        } else {
            -0.1
        };
        if let Some(ctx) = upd
            .supernet_context
            .clone()
            .or_else(|| self.true_supernet.last_context.clone())
        {
            self.true_supernet.dag_policy.reinforce_update(
                &ctx,
                op_node,
                reward,
                upd.cost_usd,
                0.05,
                0.02,
            );
        }
        let diagnose_axis = self
            .task_profile
            .as_ref()
            .map_or(self.adaptive_arch.active_regime.as_str(), |tp| {
                tp.supernet_tier.as_str()
            });
        self.true_supernet
            .strategy_space
            .record_outcome(StrategyOutcome {
                parent_id: upd.parent_id,
                child_id: upd.child_id,
                descriptor: StrategyDescriptor::new(
                    diagnose_axis,
                    op_node.as_str(),
                    upd.paradigm_label,
                ),
                improved: verified_gain,
                novel_niche: upd.novel_niche,
                functioning: upd.valid_measurement,
            });
        // Re-route live TaskProfile tier and saturation advice whenever gap_ratio_eta updates.
        if upd.champion_promoted {
            // Invalidate cached seed Final simulation so gap_ratio_eta never freezes at seed.
            self.last_final_sim = None;
        }
        let last_final_win_prob = self.last_final_sim.as_ref().and_then(|s| s.final_win_prob);
        let rival_steady_ms = self.config.metrology.rival_steady_ms;
        let rival_submitted_earlier = self.config.metrology.rival_submitted_earlier;
        let patience = self
            .config
            .early_stopping_patience
            .unwrap_or(self.config.adaptive_arch.saturation_patience);
        let stagnation_steps = self.progress.stagnation_steps;
        let promoted_runtime = upd
            .champion_promoted
            .then_some(upd.runtime_ms)
            .filter(|v| v.is_finite() && *v > 0.0);
        let best_steady_ms = self
            .best_program()
            .and_then(|p| p.eval_report.as_ref())
            .map(super::commit::extract_domain_steady_ms)
            .filter(|v| v.is_finite() && *v > 0.0);
        if let Some(ref mut tp) = self.task_profile {
            let new_inc = if upd.champion_promoted {
                best_steady_ms
                    .or(promoted_runtime)
                    .or(tp.incumbent_steady_ms)
            } else {
                tp.incumbent_steady_ms
            };
            let new_eta = compute_gap_ratio_eta(new_inc, rival_steady_ms.or(tp.target_steady_ms));
            tp.incumbent_steady_ms = new_inc;
            tp.gap_ratio_eta = new_eta;
            tp.compile_tax_pct = upd.compile_tax_pct;
            tp.supernet_tier = route_supernet_tier(new_eta, stagnation_steps);
            if let Some(e) = new_eta {
                let updated_note = format!(
                    "gap_ratio_eta={e:.2}x routed to {}",
                    tp.supernet_tier.as_str()
                );
                if let Some(note) = tp
                    .notes
                    .iter_mut()
                    .find(|n| n.starts_with("gap_ratio_eta="))
                {
                    *note = updated_note;
                } else {
                    tp.notes.push(updated_note);
                }
            }
            self.adaptive_arch.refresh_saturation_gap(
                &super::adaptive_arch::SaturationAdviceInput {
                    patience,
                    gap_ratio_eta: new_eta,
                    final_win_prob: last_final_win_prob,
                    marginal_eval_cost_usd: upd.cost_usd,
                    rival_submitted_earlier,
                },
            );
        }
        if self.config.metrology.enable_supernet_priors
            && (upd.champion_promoted
                || (upd.accepted && self.progress.accepted_count.is_multiple_of(8)))
            && let Err(err) = self
                .true_supernet
                .save_global_priors(&self.config.state_dir)
        {
            tracing::debug!(error = %err, "failed saving supernet global priors");
        }
    }

    /// Computes smoothed log-odds priors `ln((pos + 1) / (neg + 1))` clamped to `[-2.0, 2.0]`
    /// keyed by canonical ASG operator prefix (`op.asg_prefix()`), stripping outcome suffixes
    /// such as `:win`.
    pub(super) fn compute_fsm_prefix_priors(&self, current_state: &str) -> BTreeMap<String, f64> {
        let mut counts: BTreeMap<String, (f64, f64)> = BTreeMap::new();
        for (sym, &cnt) in self
            .true_supernet
            .automaton
            .pos_counts
            .get(current_state)
            .into_iter()
            .flatten()
        {
            let prefix = sym
                .strip_suffix(":win")
                .or_else(|| sym.split_once(':').map(|(p, _)| p))
                .unwrap_or(sym.as_str());
            counts.entry(prefix.to_owned()).or_default().0 += cnt.max(0.0);
        }
        for (sym, &cnt) in self
            .true_supernet
            .automaton
            .neg_counts
            .get(current_state)
            .into_iter()
            .flatten()
        {
            let prefix = sym
                .strip_suffix(":win")
                .or_else(|| sym.split_once(':').map(|(p, _)| p))
                .unwrap_or(sym.as_str());
            counts.entry(prefix.to_owned()).or_default().1 += cnt.max(0.0);
        }
        counts
            .into_iter()
            .map(|(prefix, (pos, neg))| {
                let log_odds = ((pos + 1.0) / (neg + 1.0)).ln().clamp(-2.0, 2.0);
                (prefix, log_odds)
            })
            .collect()
    }

    fn build_latent_features(
        &self,
        compile_tax_pct: f64,
        bitwise_density: f64,
        runtime_ms: f64,
        diversity: f64,
        pregate_rejected: bool,
    ) -> [f64; ENERGY_DIM] {
        let total = self.progress.total_evaluations.max(1) as f64;
        let acc_rate = (self.progress.accepted_count as f64 / total).clamp(0.0, 1.0);
        let stag = (self.progress.stagnation_steps as f64 / 20.0).clamp(0.0, 1.0);
        let norm_tax = (compile_tax_pct / 100.0).clamp(0.0, 1.0);
        let norm_rt = (runtime_ms.max(0.0) / 1_000.0).min(1.0);
        let gap = self
            .task_profile
            .as_ref()
            .and_then(|t| t.gap_ratio_eta)
            .map_or(0.5, |e| ((e - 1.0) / 2.0).clamp(0.0, 1.0));
        let pregate_f = if pregate_rejected { 1.0 } else { 0.0 };
        [
            gap,
            norm_rt,
            norm_tax,
            1.0 - bitwise_density.clamp(0.0, 1.0),
            stag,
            1.0 - diversity.clamp(0.0, 1.0),
            1.0 - acc_rate.clamp(0.0, 1.0),
            pregate_f,
        ]
    }
}

fn operators_for_asg_symbol(sym: &str) -> Vec<OperatorNode> {
    if sym.starts_with("profile:") {
        vec![OperatorNode::ProfileAndDecompose]
    } else if sym.starts_with("diagnose:") {
        vec![OperatorNode::DiagnoseStrategy]
    } else if sym.starts_with("pivot:") {
        vec![OperatorNode::MacroParadigmPivot]
    } else if sym.starts_with("crossover:") {
        vec![OperatorNode::ContrastiveCrossover]
    } else if sym.starts_with("gepa:") {
        vec![OperatorNode::GepaParetoMerge]
    } else if sym.starts_with("mcts_expand:") {
        vec![OperatorNode::MctsProgressiveExpand]
    } else if sym.starts_with("mcts_align:") {
        vec![OperatorNode::MctsThoughtAlign]
    } else if sym.starts_with("refine:") {
        vec![OperatorNode::MicroSlotRefine]
    } else if sym.starts_with("eqsat:") {
        vec![OperatorNode::AegraphEqSatSynthesize]
    } else if sym.starts_with("cegis:") {
        vec![OperatorNode::AdversarialCegisFuzz]
    } else if sym.starts_with("portfolio:") {
        vec![OperatorNode::AutoFolioDispatch]
    } else if sym.starts_with("tpe:") {
        vec![OperatorNode::ParametricTpeSweep]
    } else if sym.starts_with("strategy:") {
        vec![OperatorNode::EvolveSearchStrategy]
    } else if sym.starts_with("early_exit:") {
        vec![OperatorNode::EarlyExitConverged]
    } else {
        Vec::new()
    }
}
