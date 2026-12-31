//! Thin protocol helpers connecting `AutonomousRunner` to `brachis-core`'s unified
//! True Supernet (`SupernetActionKind`, `supernet_ext`, `PlanSearch`, `aegraph`, `AutoFolio`,
//! `SemanticDelta`, and zero-budget precheck repair).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use brachis_core::code::params::parse_evolve_params;
use brachis_core::eqsat::{AegraphLang, AegraphReport, EqSatReport};
use brachis_core::governor::{
    ChangeManifest, FirstOrderObservation, PredictedDirection, ProfileTaskRequest,
    SaturationAdvice, SemanticDelta, SupernetTier, TicketPhase, TpeSuggestOptions,
};
use brachis_core::portfolio::AutoFolioCvReport;
use brachis_core::selection::BottleneckItem;
use brachis_core::supernet::{
    OperatorNode, SupernetActionKind, SupernetActionReceipt, SupernetActionRequest,
    validate_strategy_policy_ir,
};
use brachis_core::tuner::TunerAlgorithm;
use brachis_core::{
    BrachisError, CandidateId, EngineHandle, GlobalProgress, ParadigmAttempt, ParadigmStatus,
    Program, Proposal, Result, SearchMode, StrategyEvolver, TaskTicket, TpeTrial, VariationOpKind,
};
use chrono::Utc;
use tracing::{debug, info, warn};

use crate::prompt::reflector::{LlmMetaReflector, forward_mcts_context};
use crate::runner::{EngineWorkerTask, default_strategy_policy, is_halt_error};

/// Maximum zero-budget repair retries after `precheck_proposal` reports hard rejections.
pub(crate) const MAX_PRECHECK_REPAIRS: usize = 2;

/// Number of iterations to suppress repeated AdaEvolve L3 paradigm synthesis after a proposal.
const PARADIGM_COOLDOWN_ITERS: u64 = 4;

/// Maximum sketches requested from `PlanSearchTree::submit_observations`.
const MAX_PLAN_SEARCH_SKETCHES: usize = 6;

/// Dispatches a typed [`SupernetActionRequest`] through [`EngineHandle::execute_supernet_action`].
pub(crate) async fn execute_action(
    engine: &EngineHandle,
    action: SupernetActionKind,
    slot: Option<usize>,
    payload: serde_json::Value,
) -> Result<SupernetActionReceipt> {
    engine
        .execute_supernet_action(SupernetActionRequest {
            action,
            run_id: None,
            slot,
            payload,
        })
        .await
}

/// Releases an active scheduling ticket via `SupernetActionKind::ReleaseTicket`.
pub(crate) async fn release_ticket_action(
    engine: &EngineHandle,
    ticket_id: &str,
    record_failure: bool,
) -> bool {
    match execute_action(
        engine,
        SupernetActionKind::ReleaseTicket,
        None,
        serde_json::json!({
            "ticket_id": ticket_id,
            "record_failure": record_failure,
        }),
    )
    .await
    {
        Ok(receipt) => receipt.ok,
        Err(err) => {
            warn!(error = %err, ticket_id, "supernet release_ticket action failed");
            false
        }
    }
}

/// Resets the EvoX window monitor via `SupernetActionKind::ResetWindowMonitor`.
pub(crate) async fn reset_window_monitor_action(engine: &EngineHandle) -> Result<()> {
    let _receipt = execute_action(
        engine,
        SupernetActionKind::ResetWindowMonitor,
        None,
        serde_json::json!({}),
    )
    .await?;
    Ok(())
}

/// Requests a complementary GEPA Pareto merge proposal via `SupernetActionKind::GepaMerge`.
pub(crate) async fn try_gepa_merge_action(engine: &EngineHandle) -> Result<Option<Proposal>> {
    let receipt = execute_action(
        engine,
        SupernetActionKind::GepaMerge,
        None,
        serde_json::json!({}),
    )
    .await?;
    let Some(prop_val) = receipt.detail.get("proposal") else {
        return Ok(None);
    };
    if prop_val.is_null() {
        return Ok(None);
    }
    let prop: Proposal = serde_json::from_value(prop_val.clone()).map_err(|err| {
        BrachisError::InvalidState(format!("invalid gepa_merge proposal payload: {err}"))
    })?;
    Ok(Some(prop))
}

/// Records an AdaEvolve L3 paradigm proposal via `SupernetActionKind::CommitParadigm`.
pub(crate) async fn commit_paradigm_action(
    engine: &EngineHandle,
    ticket: &TaskTicket,
    paradigm_val: &serde_json::Value,
) -> Result<()> {
    let paradigm = paradigm_val
        .get("idea")
        .or_else(|| paradigm_val.get("name"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("macro-paradigm-pivot")
        .to_owned();
    let hypothesis = paradigm_val
        .get("description")
        .or_else(|| paradigm_val.get("hypothesis"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| paradigm_val.to_string(), str::to_owned);
    let attempt = ParadigmAttempt {
        id: format!("{}-iter-{}", ticket.run_id.as_str(), ticket.iteration),
        run_id: ticket.run_id.as_str().to_owned(),
        paradigm,
        search_mode: Some(ticket.search_mode_directive.mode),
        hypothesis,
        candidate_id: None,
        status: ParadigmStatus::Proposed,
        baseline_score: None,
        achieved_score: None,
        bottleneck_delta: None,
        failure_reason: None,
        evidence_summary: None,
        created_at: Utc::now(),
    };
    let payload = serde_json::to_value(attempt)?;
    let _receipt = execute_action(
        engine,
        SupernetActionKind::CommitParadigm,
        ticket.branch_index,
        payload,
    )
    .await?;
    Ok(())
}

/// Aligns an MCTS node's thought summary via `SupernetActionKind::MctsThoughtAlign`.
pub(crate) async fn align_mcts_thought_action(
    engine: &EngineHandle,
    candidate_id: CandidateId,
    thought: &str,
) -> Result<bool> {
    let receipt = execute_action(
        engine,
        SupernetActionKind::MctsThoughtAlign,
        None,
        serde_json::json!({
            "candidate_id": candidate_id.to_string(),
            "thought": thought,
        }),
    )
    .await?;
    Ok(receipt.ok)
}

/// Obtains or reuses persisted AdaEvolve L3 paradigm guidance without local mutex caching.
pub(crate) async fn resolve_paradigm_guidance(
    task: &EngineWorkerTask,
    ticket: &TaskTicket,
) -> Option<serde_json::Value> {
    if !ticket.ada_needs_meta_guidance {
        return None;
    }
    let refl = task.reflector.as_ref()?;
    if task.budget.is_exhausted() {
        return None;
    }
    // Check persisted attempts first so guidance is reused across iterations and restarts.
    if let Ok(attempts) = task.engine.list_paradigm_attempts(6).await
        && let Some(active) = attempts.into_iter().find(|a| {
            a.status == ParadigmStatus::Proposed
                && a.id
                    .rsplit_once("-iter-")
                    .and_then(|(_, n)| n.parse::<u64>().ok())
                    .is_some_and(|iter| {
                        ticket.iteration.saturating_sub(iter) < PARADIGM_COOLDOWN_ITERS
                    })
        })
    {
        return Some(serde_json::json!({
            "idea": active.paradigm,
            "description": active.hypothesis,
        }));
    }
    let Ok(_guard) = task.evo_guard.try_lock() else {
        return None;
    };
    let progress: GlobalProgress = task.engine.status().await.ok()?;
    let recent = task
        .engine
        .search_archive(brachis_core::storage::sqlite::CandidateQuery {
            limit: 6,
            ..Default::default()
        })
        .await
        .unwrap_or_default();
    match refl.propose_paradigm(&progress, &recent).await {
        Ok(paradigm_val) => {
            if let Err(err) = commit_paradigm_action(&task.engine, ticket, &paradigm_val).await {
                warn!(error = %err, "failed committing AdaEvolve paradigm via supernet action");
            }
            Some(paradigm_val)
        }
        Err(err) => {
            warn!(error = %err, "AdaEvolve L3 paradigm proposal failed");
            None
        }
    }
}

/// Copies `ticket.supernet_ext` telemetry into `ticket.selection.prompt_context`.
pub(crate) fn inject_supernet_ext_context(ticket: &mut TaskTicket) {
    let Some(ref ext) = ticket.supernet_ext else {
        return;
    };
    let ctx = &mut ticket.selection.prompt_context;
    ctx.insert(
        "active_operator".to_owned(),
        serde_json::Value::String(ext.active_operator.as_str().to_owned()),
    );
    if !ext.asg_minimal.trim().is_empty() {
        ctx.insert(
            "asg_minimal".to_owned(),
            serde_json::Value::String(ext.asg_minimal.clone()),
        );
    }
    ctx.insert("ebr_energy".to_owned(), serde_json::json!(ext.ebr_energy));
    ctx.insert(
        "ebr_converged".to_owned(),
        serde_json::Value::Bool(ext.ebr_converged),
    );
    if !ext.recommended_compute_tier.trim().is_empty() {
        ctx.insert(
            "recommended_compute_tier".to_owned(),
            serde_json::Value::String(ext.recommended_compute_tier.clone()),
        );
    }
}

/// Result of preparing the active `OperatorNode` before mutating a candidate.
#[derive(Clone, Default)]
pub(crate) struct OperatorPrep {
    pub(crate) executed_operator: Option<OperatorNode>,
    pub(crate) tpe_suggestion: Option<(TpeTrial, Option<String>)>,
    /// `true` when `ParametricTpeSweep` emitted executable `substituted_code` directly (zero LLM).
    pub(crate) tpe_direct_code: Option<(TpeTrial, String)>,
    /// Secondary `candidate_files` key matched by `maybe_inject_tpe_hint` (when not `parent.code`).
    pub(crate) tpe_target_file: Option<String>,
    /// `true` when `EarlyExitConverged` observed converged EBR + `StopSaturated` advice.
    pub(crate) early_exit_stop: bool,
}

/// Executes or configures all 14 `OperatorNode` variants explicitly before candidate mutation.
///
/// Leaves `executed_operator` as `None` whenever a deterministic or gated operator skips/falls
/// back so `executed_supernet_operator` credits only the operator that actually ran.
pub(crate) async fn prepare_supernet_operator(
    task: &EngineWorkerTask,
    ticket: &mut TaskTicket,
    lang: &str,
    already_ideated: bool,
) -> OperatorPrep {
    let Some(active_op) = ticket.supernet_ext.as_ref().map(|e| e.active_operator) else {
        return OperatorPrep::default();
    };
    let mut prep = OperatorPrep::default();
    match active_op {
        OperatorNode::ProfileAndDecompose => {
            if run_profile_task_hint(&task.engine, ticket, lang).await {
                prep.executed_operator = Some(OperatorNode::ProfileAndDecompose);
            }
        }
        OperatorNode::DiagnoseStrategy => {
            if already_ideated
                || submit_ideation_if_needed(
                    &task.engine,
                    task.reflector.as_deref(),
                    &task.plan_search_populated,
                    ticket,
                    lang,
                    task.budget.is_exhausted(),
                )
                .await
            {
                prep.executed_operator = Some(OperatorNode::DiagnoseStrategy);
            }
        }
        OperatorNode::MacroParadigmPivot => {
            if ticket.selection.mcts_node_id.is_none() {
                ticket.selection.variation_op = VariationOpKind::FullRewrite;
            }
            ticket.search_mode_directive.mode = SearchMode::ArchitecturalPivot;
            ticket.selection.prompt_context.insert(
                "operator_directive".to_owned(),
                serde_json::Value::String(
                    "Macro paradigm pivot: replace the core algorithm or data representation (do not make literal-only tweaks)."
                        .to_owned(),
                ),
            );
            prep.executed_operator = Some(OperatorNode::MacroParadigmPivot);
        }
        OperatorNode::ContrastiveCrossover => {
            if ticket.selection.mcts_node_id.is_none() {
                ticket.selection.variation_op = VariationOpKind::Crossover;
            }
            ticket.selection.prompt_context.insert(
                "operator_directive".to_owned(),
                serde_json::Value::String(
                    "Contrastive crossover: compare parent and inspirations, combine complementary strengths, and discard weaker mechanisms."
                        .to_owned(),
                ),
            );
            prep.executed_operator = Some(OperatorNode::ContrastiveCrossover);
        }
        OperatorNode::GepaParetoMerge => {
            // Attempted in `runner.rs` before calling this helper; reaching here means no pair merged.
        }
        OperatorNode::MctsProgressiveExpand => {
            ticket.selection.variation_op = VariationOpKind::MctsExpand;
            ticket.selection.prompt_context.insert(
                "operator_directive".to_owned(),
                serde_json::Value::String(
                    "MCTS progressive expand: introduce one distinct unexplored branching hypothesis from this node."
                        .to_owned(),
                ),
            );
            prep.executed_operator = Some(OperatorNode::MctsProgressiveExpand);
        }
        OperatorNode::MctsThoughtAlign => {
            ticket.selection.variation_op = VariationOpKind::MctsExpand;
            ticket.selection.prompt_context.insert(
                "operator_directive".to_owned(),
                serde_json::Value::String(
                    "MCTS thought align: align the next hypothesis directly with the parent's measured evaluation feedback."
                        .to_owned(),
                ),
            );
            if let Some(refl) = task.reflector.as_deref()
                && !task.budget.is_exhausted()
                && let Some(parent) = ticket.parent.as_ref()
                && let Some(report) = parent.eval_report.as_ref()
            {
                let seed_prop = Proposal {
                    id: parent.id,
                    parent_id: parent.parent_id,
                    secondary_parent_ids: Vec::new(),
                    island_id: parent.island_id,
                    variation_op: parent.variation_op.unwrap_or(VariationOpKind::MctsExpand),
                    proposed_code: parent.code.clone(),
                    diff_patch: None,
                    rationale: None,
                    thought: None,
                    model: None,
                    cost_usd: None,
                    latency_ms: None,
                    tpe_trial: None,
                    candidate_files: parent.candidate_files.clone(),
                    entrypoint_path: parent.entrypoint_path.clone(),
                    paradigm: parent.paradigm.clone(),
                    search_mode: Some(ticket.search_mode_directive.mode),
                    ticket_id: Some(ticket.ticket_id.clone()),
                    branch_index: ticket.branch_index,
                    mcts_node_id: ticket.selection.mcts_node_id,
                    tpe_trial_id: None,
                    tokens_used: None,
                    require_structural_change: false,
                    metadata: BTreeMap::new(),
                };
                if let Ok(aligned) = refl.align_thought(&seed_prop, report, lang).await
                    && !aligned.trim().is_empty()
                    && let Ok(true) =
                        align_mcts_thought_action(&task.engine, parent.id, &aligned).await
                {
                    ticket
                        .selection
                        .prompt_context
                        .insert("thought".to_owned(), serde_json::Value::String(aligned));
                    prep.executed_operator = Some(OperatorNode::MctsThoughtAlign);
                }
            }
        }
        OperatorNode::MicroSlotRefine => {
            if ticket.selection.mcts_node_id.is_none() {
                ticket.selection.variation_op = VariationOpKind::Diff;
            }
            ticket.search_mode_directive.mode = SearchMode::LocalTune;
            ticket.selection.prompt_context.insert(
                "operator_directive".to_owned(),
                serde_json::Value::String(
                    "Micro-slot refine: apply a minimal, focused diff inside the single hottest slot while keeping surrounding logic unchanged."
                        .to_owned(),
                ),
            );
            prep.executed_operator = Some(OperatorNode::MicroSlotRefine);
        }
        OperatorNode::AegraphEqSatSynthesize => {
            if maybe_inject_aegraph_hint(&task.engine, ticket, lang).await {
                prep.executed_operator = Some(OperatorNode::AegraphEqSatSynthesize);
            }
        }
        OperatorNode::AdversarialCegisFuzz => {
            let archive = task.engine.counterexample_archive().await;
            let count = archive.len();
            if count > 0 {
                let samples: Vec<String> = archive
                    .entries()
                    .iter()
                    .take(3)
                    .map(|e| {
                        format!(
                            "{}(len={}, regret={:.3})",
                            e.verdict_kind, e.shrunk_len, e.complexity_regret
                        )
                    })
                    .collect();
                ticket.selection.prompt_context.insert(
                    "counterexample_summary".to_owned(),
                    serde_json::Value::String(format!(
                        "counterexamples={count}; samples=[{}]",
                        samples.join(", ")
                    )),
                );
                prep.executed_operator = Some(OperatorNode::AdversarialCegisFuzz);
            } else {
                // Do not credit AdversarialCegisFuzz when no verifier/counterexamples actually ran.
                ticket.selection.prompt_context.insert(
                    "counterexample_summary".to_owned(),
                    serde_json::Value::String(
                        "counterexamples=0 (no minimized adversarial failures archived yet)"
                            .to_owned(),
                    ),
                );
            }
        }
        OperatorNode::AutoFolioDispatch => {
            if maybe_inject_autofolio_hint(&task.engine, ticket, lang).await {
                prep.executed_operator = Some(OperatorNode::AutoFolioDispatch);
            }
        }
        OperatorNode::ParametricTpeSweep => {
            if let Some((trial, sub_code_opt, target_file)) =
                maybe_inject_tpe_hint(&task.engine, ticket).await
            {
                if let Some(sub_code) = sub_code_opt.filter(|s| !s.trim().is_empty()) {
                    prep.tpe_direct_code = Some((trial.clone(), sub_code.clone()));
                    prep.tpe_target_file = target_file;
                    prep.tpe_suggestion = Some((trial, Some(sub_code)));
                    prep.executed_operator = Some(OperatorNode::ParametricTpeSweep);
                } else {
                    // Never bind `tpe_trial_id` to a free LLM mutation fallback.
                    ticket.selection.tpe_trial = None;
                    prep.tpe_suggestion = None;
                }
            }
        }
        OperatorNode::EvolveSearchStrategy => {
            if task.evolver.is_some() && !task.budget.is_exhausted() {
                ticket.selection.prompt_context.insert(
                    "operator_directive".to_owned(),
                    serde_json::Value::String(
                        "Strategy evolution scheduled post-commit; produce a clean diagnostic candidate."
                            .to_owned(),
                    ),
                );
                prep.executed_operator = Some(OperatorNode::EvolveSearchStrategy);
            }
        }
        OperatorNode::EarlyExitConverged => {
            let ebr_converged = ticket
                .supernet_ext
                .as_ref()
                .is_some_and(|e| e.ebr_converged);
            let advice = ticket.saturation_status.advice;
            let status_note = match task.engine.status().await {
                Ok(progress) => format!(
                    "ebr_converged={ebr_converged} evals={} stagnation={} advice={advice:?}",
                    progress.total_evaluations, progress.stagnation_steps,
                ),
                Err(err) => format!("status unavailable: {err}"),
            };
            info!(check = %status_note, "early_exit_converged operator inspected convergence");
            ticket.selection.prompt_context.insert(
                "convergence_check".to_owned(),
                serde_json::Value::String(status_note),
            );
            if ebr_converged && advice == SaturationAdvice::StopSaturated {
                prep.early_exit_stop = true;
            }
            prep.executed_operator = Some(OperatorNode::EarlyExitConverged);
        }
    }
    prep
}

/// Maps the actual proposal variation operator and search mode to the credited `OperatorNode`.
#[must_use]
pub(crate) fn fallback_operator_for(
    variation_op: VariationOpKind,
    search_mode: SearchMode,
) -> OperatorNode {
    match variation_op {
        VariationOpKind::Crossover | VariationOpKind::Merge3Way => {
            OperatorNode::ContrastiveCrossover
        }
        VariationOpKind::GepaMerge => OperatorNode::GepaParetoMerge,
        VariationOpKind::MctsExpand => OperatorNode::MctsProgressiveExpand,
        VariationOpKind::TpeSample => OperatorNode::ParametricTpeSweep,
        VariationOpKind::FullRewrite | VariationOpKind::E1Explore => {
            OperatorNode::MacroParadigmPivot
        }
        _ if search_mode == SearchMode::ArchitecturalPivot => OperatorNode::MacroParadigmPivot,
        _ => OperatorNode::MicroSlotRefine,
    }
}

async fn run_profile_task_hint(engine: &EngineHandle, ticket: &mut TaskTicket, lang: &str) -> bool {
    let mut source_files = BTreeMap::new();
    if let Some(parent) = ticket.parent.as_ref() {
        if !parent.candidate_files.is_empty() {
            source_files = parent.candidate_files.clone();
        } else if !parent.code.is_empty() {
            let key = parent.entrypoint_path.clone().unwrap_or_else(|| {
                if lang.to_ascii_lowercase().contains("rust") {
                    "candidate.rs".to_owned()
                } else {
                    "candidate.py".to_owned()
                }
            });
            source_files.insert(key, parent.code.clone());
        }
    }
    let req = ProfileTaskRequest {
        source_files,
        ..ProfileTaskRequest::default()
    };
    match engine.profile_task(req).await {
        Ok(out) => {
            let summary = format!(
                "tier={} eta={:?} bytecode_warnings={} matched_cards={}",
                out.task_profile.supernet_tier.as_str(),
                out.task_profile.gap_ratio_eta,
                out.bytecode_warnings.len(),
                out.matched_cards.len(),
            );
            ticket.selection.prompt_context.insert(
                "profile_task_summary".to_owned(),
                serde_json::Value::String(summary),
            );
            ticket.task_profile = Some(out.task_profile);
            true
        }
        Err(err) => {
            debug!(error = %err, "profile_task operator hint skipped");
            false
        }
    }
}

/// Scans `parent.code` and every `(path, content)` in `parent.candidate_files` for `# EVOLVE-PARAM`.
fn find_tpe_target_source(parent: &Program) -> Option<(Option<&str>, &str)> {
    if let Ok(schema) = parse_evolve_params(&parent.code)
        && !schema.space.params.is_empty()
    {
        return Some((None, parent.code.as_str()));
    }
    for (path, content) in &parent.candidate_files {
        if let Ok(schema) = parse_evolve_params(content)
            && !schema.space.params.is_empty()
        {
            return Some((Some(path.as_str()), content.as_str()));
        }
    }
    None
}

async fn maybe_inject_tpe_hint(
    engine: &EngineHandle,
    ticket: &mut TaskTicket,
) -> Option<(TpeTrial, Option<String>, Option<String>)> {
    let parent = ticket.parent.as_ref()?;
    let (target_file, target_code) = find_tpe_target_source(parent)?;
    let target_file_owned = target_file.map(str::to_owned);
    match engine
        .tpe_suggest_with_options(
            Some(target_code),
            None,
            TunerAlgorithm::MultivariateTpe,
            TpeSuggestOptions::default(),
        )
        .await
    {
        Ok(detail) => {
            if detail
                .substituted_code
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            {
                let params_json = serde_json::to_string(&detail.trial.params).unwrap_or_default();
                let file_note = target_file_owned
                    .as_deref()
                    .map(|p| format!(" file={p}"))
                    .unwrap_or_default();
                let hint = format!(
                    "trial_id={} algo={} phase={}{file_note} params={params_json}",
                    detail.trial.trial_id, detail.resolved_algorithm, detail.sampling_phase
                );
                ticket
                    .selection
                    .prompt_context
                    .insert("tpe_hint".to_owned(), serde_json::Value::String(hint));
                ticket.selection.tpe_trial = Some(detail.trial.clone());
            }
            Some((detail.trial, detail.substituted_code, target_file_owned))
        }
        Err(err) => {
            debug!(error = %err, "tpe_suggest_with_options skipped");
            None
        }
    }
}

/// Runs `PlanSearch` first-order observation ideation when required and sketches are absent.
/// Returns `true` when observations were submitted on this call.
pub(crate) async fn submit_ideation_if_needed(
    engine: &EngineHandle,
    reflector: Option<&LlmMetaReflector>,
    plan_search_populated: &AtomicBool,
    ticket: &mut TaskTicket,
    lang: &str,
    budget_exhausted: bool,
) -> bool {
    let active_op = ticket.supernet_ext.as_ref().map(|e| e.active_operator);
    let needs_ideation = ticket.phase == TicketPhase::Ideation
        || (ticket.bound_sketch.is_none()
            && active_op == Some(OperatorNode::DiagnoseStrategy)
            && !plan_search_populated.load(Ordering::SeqCst));
    if !needs_ideation || budget_exhausted {
        return false;
    }
    let Some(refl) = reflector else {
        return false;
    };
    let (llm_obs, llm_failed) = match refl.propose_observations(ticket, lang).await {
        Ok(obs) => (obs, false),
        Err(err) => {
            warn!(error = %err, "PlanSearch LLM ideation failed; using structured fallback observations");
            (Vec::new(), true)
        }
    };
    let (obs, padded_with_fallback) = ensure_min_distinct_observations(llm_obs, ticket, lang);
    let used_fallback = llm_failed || padded_with_fallback;
    match engine
        .submit_observations(obs, MAX_PLAN_SEARCH_SKETCHES)
        .await
    {
        Ok(tree) => {
            if !used_fallback {
                plan_search_populated.store(true, Ordering::SeqCst);
            }
            if let Some(first) = tree.sketches.first().cloned() {
                ticket.bound_sketch = Some(first);
                ticket.phase = TicketPhase::Implementation;
            }
            info!(
                observations = tree.observations.len(),
                sketches = tree.sketches.len(),
                used_fallback,
                "submitted PlanSearch observations"
            );
            true
        }
        Err(err) => {
            warn!(error = %err, "submit_observations failed");
            false
        }
    }
}

/// Ensures at least 3 distinct `>= 12`-char observations, padding from ticket diagnostics on fallback.
/// Returns `(observations, padded_with_fallback)`.
pub(crate) fn ensure_min_distinct_observations(
    incoming: Vec<FirstOrderObservation>,
    ticket: &TaskTicket,
    lang: &str,
) -> (Vec<FirstOrderObservation>, bool) {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for obs in incoming {
        let stmt = obs.statement.trim();
        if stmt.len() < 12 {
            continue;
        }
        let norm = stmt.to_ascii_lowercase();
        if seen.insert(norm) {
            out.push(FirstOrderObservation {
                id: if obs.id.trim().is_empty() {
                    format!("obs_{}", out.len() + 1)
                } else {
                    obs.id.trim().to_owned()
                },
                statement: stmt.to_owned(),
                algebraic_basis: obs.algebraic_basis.trim().to_owned(),
            });
        }
    }
    let mut padded = false;
    if out.len() < 3 {
        for fb in fallback_observations(ticket, lang) {
            if out.len() >= 3 {
                break;
            }
            let norm = fb.statement.trim().to_ascii_lowercase();
            if seen.insert(norm) {
                padded = true;
                out.push(fb);
            }
        }
    }
    (out, padded)
}

/// Builds deterministic domain-grounded fallback observations from ticket diagnostics.
#[must_use]
pub(crate) fn fallback_observations(ticket: &TaskTicket, lang: &str) -> Vec<FirstOrderObservation> {
    let bottleneck = ticket.bottleneck_attribution.first().map_or_else(
        || format!("dominant {lang} hot loop"),
        |b| format!("{} ({:.1}% of runtime)", b.name, b.pct),
    );
    let morphism = ticket.recommended_morphism.as_ref().map_or_else(
        || "replace repeated inner-loop work with a lower-complexity representation".to_owned(),
        |m| format!("apply {} ({})", m.blueprint.direction_id, m.blueprint.title),
    );
    let avoid = ticket.dead_ends.first().map_or_else(
        || "unbounded per-iteration allocations and redundant passes".to_owned(),
        |d| format!("refuted paradigm '{}'", d.paradigm),
    );
    vec![
        FirstOrderObservation {
            id: "obs_fb_1".to_owned(),
            statement: format!("Primary execution bottleneck concentrates in {bottleneck}."),
            algebraic_basis: "profile_attribution".to_owned(),
        },
        FirstOrderObservation {
            id: "obs_fb_2".to_owned(),
            statement: format!("Structural reformulation candidate: {morphism}."),
            algebraic_basis: "morphism_catalog".to_owned(),
        },
        FirstOrderObservation {
            id: "obs_fb_3".to_owned(),
            statement: format!(
                "Search must avoid repeating {avoid} while preserving exact contract outputs."
            ),
            algebraic_basis: "negative_evidence".to_owned(),
        },
    ]
}

/// Scans `parent.code` and every `(path, content)` in `parent.candidate_files` for the hottest
/// function matching `bottlenecks` (falling back to preferred entrypoints or first function found).
fn find_aegraph_target<'a>(
    parent: &'a Program,
    lang: &str,
    bottlenecks: &[BottleneckItem],
) -> Option<(Option<&'a str>, &'a str, AegraphLang, String)> {
    let mut sources: Vec<(Option<&'a str>, &'a str, AegraphLang)> = Vec::new();
    if let Some(ae_lang) = detect_aegraph_lang(lang, parent.entrypoint_path.as_deref()) {
        sources.push((
            parent.entrypoint_path.as_deref(),
            parent.code.as_str(),
            ae_lang,
        ));
    }
    for (path, content) in &parent.candidate_files {
        if parent.entrypoint_path.as_deref() == Some(path.as_str()) {
            continue;
        }
        if let Some(ae_lang) = detect_aegraph_lang(lang, Some(path.as_str())) {
            sources.push((Some(path.as_str()), content.as_str(), ae_lang));
        }
    }
    if sources.is_empty() {
        return None;
    }
    // Prefer an explicit bottleneck function match across all candidate files.
    for b in bottlenecks {
        let label = b.name.to_ascii_lowercase();
        for &(path, code, ae_lang) in &sources {
            if let Some(fn_name) =
                find_hottest_function_name(code, ae_lang, std::slice::from_ref(b))
                && label.contains(&fn_name.to_ascii_lowercase())
            {
                return Some((path, code, ae_lang, fn_name));
            }
        }
    }
    for (path, code, ae_lang) in sources {
        if let Some(fn_name) = find_hottest_function_name(code, ae_lang, bottlenecks) {
            return Some((path, code, ae_lang, fn_name));
        }
    }
    None
}

/// Runs `optimize_function_aegraph` on the hottest candidate function when requested by the DAG.
/// Returns `true` when an `aegraph_hint` was generated and injected into the ticket prompt context.
pub(crate) async fn maybe_inject_aegraph_hint(
    engine: &EngineHandle,
    ticket: &mut TaskTicket,
    lang: &str,
) -> bool {
    let active_op = ticket.supernet_ext.as_ref().map(|e| e.active_operator);
    if active_op != Some(OperatorNode::AegraphEqSatSynthesize) {
        return false;
    }
    let Some(ref parent) = ticket.parent else {
        return false;
    };
    let Some((target_path, target_code, ae_lang, fn_name)) =
        find_aegraph_target(parent, lang, &ticket.bottleneck_attribution)
    else {
        return false;
    };
    match engine
        .optimize_function_aegraph(target_code, &fn_name, ae_lang, None)
        .await
    {
        Ok((report, eqsat_reports)) => {
            let mut hint = format_aegraph_hint(&fn_name, &report, &eqsat_reports);
            if let Some(path) = target_path {
                hint = format!("file={path} {hint}");
            }
            ticket
                .selection
                .prompt_context
                .insert("aegraph_hint".to_owned(), serde_json::Value::String(hint));
            true
        }
        Err(err) => {
            debug!(fn_name = %fn_name, error = %err, "aegraph optimization hint skipped");
            false
        }
    }
}

/// Runs `synthesize_autofolio_dispatch` when `AutoFolioDispatch` is the active operator.
/// Returns `true` when `synthesize_autofolio_dispatch` completed successfully.
pub(crate) async fn maybe_inject_autofolio_hint(
    engine: &EngineHandle,
    ticket: &mut TaskTicket,
    lang: &str,
) -> bool {
    let active_op = ticket.supernet_ext.as_ref().map(|e| e.active_operator);
    if active_op != Some(OperatorNode::AutoFolioDispatch) {
        return false;
    }
    match engine.synthesize_autofolio_dispatch(BTreeMap::new()).await {
        Ok(report) if report.beats_single_best || report.fold_count >= 4 => {
            let hint = format_autofolio_hint(&report, lang);
            ticket
                .selection
                .prompt_context
                .insert("autofolio_hint".to_owned(), serde_json::Value::String(hint));
            true
        }
        Ok(report) => {
            debug!(
                folds = report.fold_count,
                beats = report.beats_single_best,
                "autofolio dispatcher did not meet injection threshold"
            );
            false
        }
        Err(err) => {
            debug!(error = %err, "autofolio dispatcher synthesis skipped");
            false
        }
    }
}

/// Detects whether candidate source targets Python or Rust for `aegraph` elaboration.
#[must_use]
pub(crate) fn detect_aegraph_lang(lang: &str, entrypoint: Option<&str>) -> Option<AegraphLang> {
    let low = lang.to_ascii_lowercase();
    if low.contains("python") || low == "py" || entrypoint.is_some_and(|p| p.ends_with(".py")) {
        return Some(AegraphLang::Python);
    }
    if low.contains("rust") || low == "rs" || entrypoint.is_some_and(|p| p.ends_with(".rs")) {
        return Some(AegraphLang::Rust);
    }
    None
}

/// Picks the hottest `def` / `fn` name matching bottleneck labels, common entrypoints, or first found.
#[must_use]
pub(crate) fn find_hottest_function_name(
    source: &str,
    lang: AegraphLang,
    bottlenecks: &[BottleneckItem],
) -> Option<String> {
    let mut names = Vec::new();
    for line in source.lines() {
        let trimmed = line.trim_start();
        let rest = match lang {
            AegraphLang::Python => trimmed
                .strip_prefix("async def ")
                .or_else(|| trimmed.strip_prefix("def ")),
            AegraphLang::Rust => {
                let after_vis = trimmed
                    .strip_prefix("pub(crate) ")
                    .or_else(|| trimmed.strip_prefix("pub "))
                    .unwrap_or(trimmed);
                after_vis
                    .strip_prefix("async fn ")
                    .or_else(|| after_vis.strip_prefix("fn "))
            }
        };
        let Some(after_kw) = rest else {
            continue;
        };
        let name: String = after_kw
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() && !names.contains(&name) {
            names.push(name);
        }
    }
    if names.is_empty() {
        return None;
    }
    for b in bottlenecks {
        let label = b.name.to_ascii_lowercase();
        if let Some(hit) = names
            .iter()
            .find(|n| label.contains(&n.to_ascii_lowercase()))
        {
            return Some(hit.clone());
        }
    }
    for preferred in ["solve", "compute", "kernel", "run", "main"] {
        if let Some(hit) = names.iter().find(|n| n.as_str() == preferred) {
            return Some(hit.clone());
        }
    }
    names.into_iter().next()
}

/// Formats a compact `aegraph` + `eqsat` optimization hint for the mutation prompt.
#[must_use]
pub(crate) fn format_aegraph_hint(
    fn_name: &str,
    report: &AegraphReport,
    eqsat_reports: &[EqSatReport],
) -> String {
    let mut summary = format!(
        "fn={fn_name} gvn={} licm={} remat={} peak_locals={} pf_warnings={} cost_delta={:+.2}",
        report.gvn_eliminated,
        report.licm_hoisted,
        report.rematerialized_count,
        report.estimated_peak_locals,
        report.page_fault_warnings.len(),
        report.estimated_cost_delta
    );
    if let Some(best) = eqsat_reports
        .iter()
        .max_by(|a, b| a.cost_delta.total_cmp(&b.cost_delta))
    {
        summary.push_str(&format!(
            " | eqsat: {} -> {} (delta={:+.2})",
            best.input_sexpr, best.optimized_sexpr, best.cost_delta
        ));
    }
    summary.chars().take(420).collect()
}

/// Formats a compact `AutoFolio` LOOCV dispatcher summary for the mutation prompt.
#[must_use]
pub(crate) fn format_autofolio_hint(report: &AutoFolioCvReport, lang: &str) -> String {
    let is_rust = lang.to_ascii_lowercase().contains("rust") || lang.eq_ignore_ascii_case("rs");
    let snippet = if is_rust {
        &report.emitted_rust
    } else {
        &report.emitted_python
    };
    let head: String = snippet.trim().chars().take(280).collect();
    let header = format!(
        "folds={} members={} vbs={:.2}ms single_best={:.2}ms loocv={:.2}ms beats_single={}",
        report.fold_count,
        report.member_count,
        report.vbs_cost_ms,
        report.single_best_cost_ms,
        report.loocv_cost_ms,
        report.beats_single_best
    );
    if head.is_empty() {
        header
    } else {
        format!("{header}\n{head}")
    }
}

/// Binds ticket, branch, paradigm, search mode, MCTS lineage, TPE metadata, `executed_supernet_operator`,
/// and `ConceptDiscovery` delta metadata.
pub(crate) fn bind_proposal_to_ticket(
    proposal: &mut Proposal,
    ticket: &TaskTicket,
    active_branch: Option<&(usize, Option<String>)>,
    prep: &OperatorPrep,
) {
    proposal.ticket_id = Some(ticket.ticket_id.clone());
    if let Some((idx, _)) = active_branch {
        proposal.branch_index = Some(*idx);
    } else if proposal.branch_index.is_none() {
        proposal.branch_index = ticket.branch_index;
    }
    if proposal.paradigm.is_none() {
        proposal.paradigm = active_branch.and_then(|(_, dir)| dir.clone()).or_else(|| {
            ticket
                .dream_candidates
                .first()
                .filter(|c| !c.id.trim().is_empty())
                .map(|c| c.id.clone())
        });
    }
    if proposal.search_mode.is_none() {
        proposal.search_mode = Some(ticket.search_mode_directive.mode);
    }
    if let Some((ref trial, _)) = prep.tpe_direct_code {
        proposal.tpe_trial_id = Some(trial.trial_id);
        proposal.tpe_trial = Some(trial.clone());
    } else if proposal.variation_op != VariationOpKind::TpeSample {
        // Guard against attaching a TPE trial ID to free LLM mutations.
        proposal.tpe_trial_id = None;
        proposal.tpe_trial = None;
    }
    let executed_op = prep.executed_operator.unwrap_or_else(|| {
        fallback_operator_for(proposal.variation_op, ticket.search_mode_directive.mode)
    });
    proposal.metadata.insert(
        "executed_supernet_operator".to_owned(),
        serde_json::Value::String(executed_op.as_str().to_owned()),
    );
    forward_mcts_context(&ticket.selection, proposal);
    ensure_semantic_delta(proposal, ticket);
}

/// Attaches a valid structured `semantic_delta` during `SupernetTier::ConceptDiscovery`
/// only when the LLM emitted one or when a bound sketch pairs with an explicit distinct
/// `paradigm` and non-empty `rationale` (never fabricating placeholder mechanism names).
pub(crate) fn ensure_semantic_delta(proposal: &mut Proposal, ticket: &TaskTicket) {
    let is_concept_discovery = ticket
        .task_profile
        .as_ref()
        .is_some_and(|tp| tp.supernet_tier == SupernetTier::ConceptDiscovery);
    if !is_concept_discovery {
        return;
    }
    if let Some(existing) = proposal.metadata.get("semantic_delta")
        && serde_json::from_value::<SemanticDelta>(existing.clone())
            .is_ok_and(|d| d.is_valid_structural())
    {
        return;
    }
    let (Some(sketch), Some(rationale)) = (
        ticket.bound_sketch.as_ref(),
        proposal
            .rationale
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty()),
    ) else {
        return;
    };
    let explicit_prop_paradigm = proposal
        .paradigm
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let parent_paradigm = ticket
        .parent
        .as_ref()
        .and_then(|p| p.paradigm.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let (Some(pp), Some(cp)) = (parent_paradigm, explicit_prop_paradigm)
        && pp.eq_ignore_ascii_case(cp)
    {
        return;
    }
    let parent_code = ticket.parent.as_ref().map_or("", |p| p.code.as_str());
    let lang = ticket
        .parent
        .as_ref()
        .map_or("python", |p| p.language.as_str());
    let (from_mechanism, to_mechanism) = if let Some(prop_paradigm) = explicit_prop_paradigm {
        let from_m = match parent_paradigm {
            Some(pp) => pp.to_owned(),
            None => match ticket
                .bottleneck_attribution
                .first()
                .map(|b| b.name.trim())
                .filter(|s| !s.is_empty())
            {
                Some(name) => format!("incumbent_{name}"),
                None => match summarize_constructs(parent_code) {
                    Some(summary) => summary,
                    None => return,
                },
            },
        };
        (from_m, prop_paradigm.chars().take(120).collect::<String>())
    } else {
        // Without an explicit paradigm label, attach only on verified AST/structural changes.
        if parent_code.is_empty()
            || brachis_core::code::novelty::structural_change_ratio(
                parent_code,
                &proposal.proposed_code,
                lang,
            ) < 0.15
        {
            return;
        }
        let from_m = match parent_paradigm {
            Some(pp) => pp.to_owned(),
            None => match summarize_constructs(parent_code) {
                Some(summary) => summary,
                None => return,
            },
        };
        let Some(to_m) = summarize_constructs(&proposal.proposed_code) else {
            return;
        };
        (from_m, to_m)
    };
    if to_mechanism.eq_ignore_ascii_case(&from_mechanism) {
        return;
    }
    let delta = SemanticDelta {
        from_mechanism,
        to_mechanism,
        algebraic_invariant: rationale.chars().take(160).collect(),
        sketch_id: Some(sketch.sketch_id.clone()),
    };
    if let Ok(val) = serde_json::to_value(delta) {
        proposal.metadata.insert("semantic_delta".to_owned(), val);
    }
}

/// Extracts a deterministic, code-grounded mechanism label from definitions and control-flow/bit ops.
fn summarize_constructs(code: &str) -> Option<String> {
    let mut tags: Vec<String> = Vec::new();
    let lower = code.to_ascii_lowercase();
    for (needle, tag) in [
        (">>", "rshift"),
        ("<<", "lshift"),
        ("for ", "loop"),
        ("while ", "while"),
        ("dict(", "dict"),
        ("set(", "set"),
        ("heapq", "heap"),
        ("bisect", "bisect"),
    ] {
        if lower.contains(needle) {
            tags.push(tag.to_owned());
        }
    }
    let mut fn_names = Vec::new();
    for line in code.lines() {
        let trimmed = line.trim_start();
        let name = trimmed
            .strip_prefix("def ")
            .or_else(|| trimmed.strip_prefix("fn "))
            .or_else(|| trimmed.strip_prefix("pub fn "))
            .and_then(|rest| {
                rest.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .next()
            })
            .filter(|s| !s.is_empty());
        if let Some(n) = name
            && !fn_names.contains(&n)
        {
            fn_names.push(n);
            if fn_names.len() >= 2 {
                break;
            }
        }
    }
    for n in fn_names {
        tags.push(n.to_ascii_lowercase());
    }
    if tags.is_empty() {
        return None;
    }
    let label: String = tags.join("_").chars().take(60).collect();
    (!label.is_empty()).then_some(label)
}

/// Attaches a deterministic valid [`ChangeManifest`] for engine-synthesized proposals
/// (`ParametricTpeSweep` / `GepaParetoMerge`) when `enforce_change_manifest` is active.
pub(crate) fn ensure_engine_change_manifest(
    proposal: &mut Proposal,
    higher_is_better: bool,
    target_phase_or_cluster: &str,
    causal_mechanism: &str,
) {
    if let Some(existing) = proposal.metadata.get("change_manifest")
        && serde_json::from_value::<ChangeManifest>(existing.clone())
            .is_ok_and(|m| m.validate().is_ok())
    {
        return;
    }
    let manifest = ChangeManifest {
        target_phase_or_cluster: target_phase_or_cluster.to_owned(),
        predicted_metric: "combined_score".to_owned(),
        predicted_direction: if higher_is_better {
            PredictedDirection::Increase
        } else {
            PredictedDirection::Decrease
        },
        min_expected_delta_pct: 0.0,
        causal_mechanism: causal_mechanism.to_owned(),
    };
    if let Ok(val) = serde_json::to_value(manifest) {
        proposal.metadata.insert("change_manifest".to_owned(), val);
    }
}

/// Runs up to `MAX_PRECHECK_REPAIRS` zero-budget `precheck_proposal` repair passes before commit.
pub(crate) async fn precheck_and_repair_proposal(
    task: &EngineWorkerTask,
    ticket: &TaskTicket,
    active_branch: Option<&(usize, Option<String>)>,
    prep: &OperatorPrep,
    insp_refs: &[&Program],
    mut proposal: Proposal,
) -> Option<Proposal> {
    let mut active_prep = prep.clone();
    for attempt in 0..=MAX_PRECHECK_REPAIRS {
        match task.engine.precheck_proposal(proposal.clone()).await {
            Ok(check) if check.hard_rejections.is_empty() => return Some(proposal),
            Ok(check) => {
                if attempt == MAX_PRECHECK_REPAIRS {
                    warn!(
                        rejections = ?check.hard_rejections,
                        "proposal exhausted zero-budget precheck repair retries"
                    );
                    return None;
                }
                if task.budget.is_exhausted()
                    || task.budget_stopped.load(Ordering::SeqCst)
                    || task.halted.load(Ordering::SeqCst)
                {
                    return None;
                }
                let feedback = format!(
                    "Zero-budget precheck hard rejections (fix all before returning code):\n- {}",
                    check.hard_rejections.join("\n- ")
                );
                match task
                    .mutator
                    .mutate(
                        &ticket.selection,
                        ticket.parent.as_ref(),
                        insp_refs,
                        ticket.insights.as_ref(),
                        Some(&feedback),
                    )
                    .await
                {
                    Ok(mut repaired) => {
                        // Free LLM fallback must never inherit direct TPE trial metadata.
                        active_prep.tpe_direct_code = None;
                        active_prep.tpe_target_file = None;
                        if active_prep.executed_operator == Some(OperatorNode::ParametricTpeSweep) {
                            active_prep.executed_operator = None;
                        }
                        repaired.tpe_trial = None;
                        repaired.tpe_trial_id = None;
                        bind_proposal_to_ticket(&mut repaired, ticket, active_branch, &active_prep);
                        proposal = repaired;
                    }
                    Err(BrachisError::Cancelled(msg)) => {
                        if msg.contains("budget") {
                            task.budget_stopped.store(true, Ordering::SeqCst);
                        }
                        return None;
                    }
                    Err(err) => {
                        warn!(error = %err, attempt, "precheck repair mutation failed");
                        return None;
                    }
                }
            }
            Err(err) => {
                warn!(error = %err, "precheck_proposal failed; continuing to evaluate_and_commit");
                return Some(proposal);
            }
        }
    }
    None
}

/// Evaluates and commits a GEPA merge proposal, setting `halted` on hard-stop errors.
pub(crate) async fn commit_gepa_merge_proposal(task: &EngineWorkerTask, merge_prop: Proposal) {
    if let Err(err) = task.engine.evaluate_and_commit(merge_prop, None).await {
        if is_halt_error(&err) {
            info!(error = %err, "engine halted during GEPA 3-way merge; stopping dispatch loop");
            task.halted.store(true, Ordering::SeqCst);
        } else {
            warn!(error = %err, "GEPA 3-way merge evaluation failed");
        }
    } else if task.engine.is_halted().await {
        info!("engine halted after GEPA merge; stopping dispatch loop");
        task.halted.store(true, Ordering::SeqCst);
    }
}

/// Runs EvoX strategy evolution and commits via `SupernetActionKind::EvolveStrategy`.
pub(crate) async fn maybe_evolve_strategy(
    task: &EngineWorkerTask,
    ticket: &TaskTicket,
    force_operator: bool,
) {
    let Some(ev) = &task.evolver else {
        return;
    };
    if task.budget.is_exhausted() {
        return;
    }
    let should_run = force_operator
        || ticket.evox_needs_strategy_evolution
        || task.engine.needs_strategy_evolution().await;
    if !should_run {
        return;
    }
    let Ok(_guard) = task.evo_guard.try_lock() else {
        return;
    };
    let win = task.engine.current_window_metrics().await;
    let cur_policy = ticket
        .strategy_policy
        .clone()
        .unwrap_or_else(default_strategy_policy);
    let next_pol = match ev
        .evolve_strategy(&cur_policy, &win, ticket.insights.as_ref())
        .await
    {
        Ok(pol) => pol,
        Err(err) => {
            warn!(error = %err, "EvoX strategy evolution failed");
            if let Err(reset_err) = reset_window_monitor_action(&task.engine).await {
                warn!(error = %reset_err, "failed resetting window monitor after strategy error");
            }
            return;
        }
    };
    if let Err(err) = validate_strategy_policy_ir(&next_pol, &ticket.adaptive_signal, &win) {
        warn!(error = %err, "rejected invalid evolved strategy policy");
        if let Err(reset_err) = reset_window_monitor_action(&task.engine).await {
            warn!(error = %reset_err, "failed resetting window monitor after policy rejection");
        }
        return;
    }
    let payload = serde_json::json!({
        "policy": next_pol,
        "use_dream_replay": task.enable_dream_replay,
        "include_shared_pool": task.include_shared_pool,
        "force": false,
    });
    match execute_action(
        &task.engine,
        SupernetActionKind::EvolveStrategy,
        None,
        payload,
    )
    .await
    {
        Ok(receipt) => {
            info!(
                ok = receipt.ok,
                summary = %receipt.summary,
                "supernet strategy evolution action completed"
            );
            if !receipt.ok
                && let Err(reset_err) = reset_window_monitor_action(&task.engine).await
            {
                warn!(error = %reset_err, "failed resetting window monitor after replay defer");
            }
        }
        Err(err) => {
            warn!(error = %err, "supernet evolve_strategy action failed");
            if let Err(reset_err) = reset_window_monitor_action(&task.engine).await {
                warn!(error = %reset_err, "failed resetting window monitor after action error");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brachis_core::governor::{CompositeSketch, ProblemRegime, SaturationStatus, TaskProfile};
    use brachis_core::selection::SearchModeDirective;
    use brachis_core::{AcceptanceState, AdaptiveSignal, EvalTier, IslandId, RunId, SelectionPlan};

    fn minimal_ticket(tier: SupernetTier, sketch: Option<CompositeSketch>) -> TaskTicket {
        TaskTicket {
            ticket_id: "tk-1".to_owned(),
            run_id: RunId::from_slug("demo"),
            iteration: 1,
            island_id: IslandId::new(0),
            branch_index: None,
            selection: SelectionPlan {
                island_id: IslandId::new(0),
                parent_id: None,
                inspirations: Vec::new(),
                secondary_parents: Vec::new(),
                variation_op: VariationOpKind::FullRewrite,
                prompt_context: BTreeMap::new(),
                tpe_trial: None,
                strategy_id: None,
                mcts_node_id: None,
                branch_index: None,
                heterogeneous_genesis: false,
                operator_weights: BTreeMap::new(),
            },
            parent: Some(Program {
                id: CandidateId::new(),
                run_id: RunId::from_slug("demo"),
                parent_id: None,
                secondary_parent_ids: Vec::new(),
                island_id: IslandId::new(0),
                generation: 0,
                iteration_found: 0,
                code: "def solve(): return 1\n".to_owned(),
                language: "python".to_owned(),
                code_hash: "hash-demo".to_owned(),
                git_oid: None,
                metrics: BTreeMap::new(),
                features: BTreeMap::new(),
                eval_report: None,
                variation_op: None,
                migrant: false,
                offspring_count: 0,
                candidate_files: BTreeMap::new(),
                entrypoint_path: Some("candidate.py".to_owned()),
                paradigm: Some("naive_scan".to_owned()),
                search_mode: Some(SearchMode::ArchitecturalPivot),
                branch_index: None,
                acceptance: AcceptanceState::SteppingStone,
                tokens_used: None,
                changes_description: None,
                tpe_params: None,
                migrated_from_island: None,
                migration_reason: None,
                metadata: BTreeMap::new(),
                created_at: Utc::now(),
            }),
            inspirations: Vec::new(),
            adaptive_signal: AdaptiveSignal::default(),
            insights: None,
            recommended_tier: EvalTier::Full,
            strategy_policy: None,
            search_mode_directive: SearchModeDirective {
                mode: SearchMode::ArchitecturalPivot,
                reason: "test".to_owned(),
                target_bottleneck: None,
                specialist_pair: None,
                evals_since_pivot: 0,
                evals_since_meaningful_gain: 0,
            },
            bottleneck_attribution: Vec::new(),
            compile_tax_pct: None,
            dead_ends: Vec::new(),
            recent_failures: Vec::new(),
            specialist_pair: None,
            dream_candidates: Vec::new(),
            evaluator_contract_digest: None,
            top_residual_cluster: None,
            recommended_morphism: None,
            sibling_tabu: Vec::new(),
            slowest_instances: Vec::new(),
            evox_needs_strategy_evolution: false,
            ada_needs_meta_guidance: false,
            ada_exploration_intensity: 0.5,
            active_regime: ProblemRegime::CombinatorialSearch,
            regime_reason: None,
            island_role: brachis_core::governor::IslandRole::OrthogonalExploration,
            saturation_status: SaturationStatus::default(),
            phase: TicketPhase::Implementation,
            bound_sketch: sketch,
            task_profile: Some(TaskProfile {
                supernet_tier: tier,
                ..TaskProfile::default()
            }),
            progressive_disclosure: None,
            bytecode_quotas_active: false,
            supernet_ext: None,
        }
    }

    fn minimal_proposal(paradigm: Option<&str>, rationale: Option<&str>) -> Proposal {
        Proposal {
            id: CandidateId::new(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::FullRewrite,
            proposed_code: "def solve(): return 2\n".to_owned(),
            diff_patch: None,
            rationale: rationale.map(str::to_owned),
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::new(),
            entrypoint_path: Some("candidate.py".to_owned()),
            paradigm: paradigm.map(str::to_owned),
            search_mode: Some(SearchMode::ArchitecturalPivot),
            ticket_id: Some("tk-1".to_owned()),
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: true,
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn ensure_semantic_delta_never_fabricates_placeholders() {
        let no_sketch = minimal_ticket(SupernetTier::ConceptDiscovery, None);
        let mut p1 = minimal_proposal(Some("fenwick_tree"), Some("prefix sums preserve total"));
        ensure_semantic_delta(&mut p1, &no_sketch);
        assert!(!p1.metadata.contains_key("semantic_delta"));

        let sketch = CompositeSketch {
            sketch_id: "sk-1".to_owned(),
            observation_ids: vec!["o1".to_owned(), "o2".to_owned()],
            combined_plan: "use Fenwick tree".to_owned(),
            dispatched_count: 0,
            best_score_bits: None,
        };
        let with_sketch = minimal_ticket(SupernetTier::ConceptDiscovery, Some(sketch));

        let mut same_para = minimal_proposal(Some("naive_scan"), Some("unchanged paradigm"));
        ensure_semantic_delta(&mut same_para, &with_sketch);
        assert!(!same_para.metadata.contains_key("semantic_delta"));

        let mut no_rationale = minimal_proposal(Some("fenwick_tree"), None);
        ensure_semantic_delta(&mut no_rationale, &with_sketch);
        assert!(!no_rationale.metadata.contains_key("semantic_delta"));

        let mut valid = minimal_proposal(Some("fenwick_tree"), Some("prefix sums preserve total"));
        ensure_semantic_delta(&mut valid, &with_sketch);
        let raw = valid
            .metadata
            .get("semantic_delta")
            .expect("semantic delta attached");
        let parsed: SemanticDelta = serde_json::from_value(raw.clone()).expect("decode delta");
        assert_eq!(parsed.from_mechanism, "naive_scan");
        assert_eq!(parsed.to_mechanism, "fenwick_tree");
        assert_eq!(parsed.sketch_id.as_deref(), Some("sk-1"));
    }

    #[test]
    fn ensure_min_distinct_observations_flags_fallback_padding() {
        let ticket = minimal_ticket(SupernetTier::ConceptDiscovery, None);
        let (padded, used_fb) = ensure_min_distinct_observations(
            vec![FirstOrderObservation {
                id: "o1".to_owned(),
                statement: "Only one observation provided by model.".to_owned(),
                algebraic_basis: "math".to_owned(),
            }],
            &ticket,
            "python",
        );
        assert!(used_fb);
        assert_eq!(padded.len(), 3);

        let (full, used_fb_full) = ensure_min_distinct_observations(
            vec![
                FirstOrderObservation {
                    id: "o1".to_owned(),
                    statement: "First distinct observation about loop bounds.".to_owned(),
                    algebraic_basis: "math".to_owned(),
                },
                FirstOrderObservation {
                    id: "o2".to_owned(),
                    statement: "Second distinct observation about memory layout.".to_owned(),
                    algebraic_basis: "vm".to_owned(),
                },
                FirstOrderObservation {
                    id: "o3".to_owned(),
                    statement: "Third distinct observation about algebraic invariant.".to_owned(),
                    algebraic_basis: "invariant".to_owned(),
                },
            ],
            &ticket,
            "python",
        );
        assert!(!used_fb_full);
        assert_eq!(full.len(), 3);
    }

    #[test]
    fn bind_proposal_never_attaches_tpe_trial_id_to_free_llm_mutation() {
        let ticket = minimal_ticket(SupernetTier::MicroArchPush, None);
        let mut proposal = minimal_proposal(None, Some("free llm tweak"));
        proposal.variation_op = VariationOpKind::Diff;
        proposal.tpe_trial_id = Some(99);
        let fake_trial = TpeTrial {
            trial_id: 99,
            params: BTreeMap::new(),
            score: None,
            state: brachis_core::EvalStatus::Pending,
        };
        let prep = OperatorPrep {
            executed_operator: None,
            tpe_suggestion: Some((fake_trial, None)),
            tpe_direct_code: None,
            tpe_target_file: None,
            early_exit_stop: false,
        };
        bind_proposal_to_ticket(&mut proposal, &ticket, None, &prep);
        assert_eq!(proposal.tpe_trial_id, None);
        assert!(proposal.tpe_trial.is_none());
    }

    #[test]
    fn engine_change_manifest_respects_direction_and_validates() {
        let mut up = minimal_proposal(None, Some("tpe sweep"));
        ensure_engine_change_manifest(
            &mut up,
            true,
            "operator:parametric_tpe_sweep",
            "ParametricTpeSweep direct substitution from multivariate TPE surrogate",
        );
        let parsed_up: ChangeManifest =
            serde_json::from_value(up.metadata["change_manifest"].clone()).expect("manifest");
        assert!(parsed_up.validate().is_ok());
        assert_eq!(parsed_up.predicted_direction, PredictedDirection::Increase);

        let mut down = minimal_proposal(None, Some("gepa merge"));
        ensure_engine_change_manifest(
            &mut down,
            false,
            "operator:gepa_pareto_merge",
            "GepaParetoMerge complementary Pareto frontier recombination",
        );
        let parsed_down: ChangeManifest =
            serde_json::from_value(down.metadata["change_manifest"].clone()).expect("manifest");
        assert!(parsed_down.validate().is_ok());
        assert_eq!(
            parsed_down.predicted_direction,
            PredictedDirection::Decrease
        );
    }

    #[test]
    fn tpe_and_aegraph_target_finders_scan_secondary_candidate_files() {
        let mut parent: Program = serde_json::from_value(serde_json::json!({
            "id": brachis_core::CandidateId::new(),
            "run_id": brachis_core::RunId::from_slug("r"),
            "parent_id": null,
            "island_id": 0,
            "generation": 0,
            "iteration_found": 0,
            "code": "# plain entrypoint\nentry_val = 1\n",
            "language": "python",
            "code_hash": "seed",
            "git_oid": null,
            "eval_report": null,
            "variation_op": null,
            "created_at": chrono::Utc::now(),
        }))
        .expect("seed program");
        parent.entrypoint_path = Some("main.py".to_owned());
        parent
            .candidate_files
            .insert("main.py".to_owned(), parent.code.clone());
        parent.candidate_files.insert(
            "tuning.py".to_owned(),
            "THRESHOLD = 8  # EVOLVE-PARAM(THRESHOLD, type=int, low=2, high=32)\ndef hot_kernel(x):\n    return x * THRESHOLD\n"
                .to_owned(),
        );
        let (tpe_file, tpe_code) = find_tpe_target_source(&parent).expect("found in tuning.py");
        assert_eq!(tpe_file, Some("tuning.py"));
        assert!(tpe_code.contains("EVOLVE-PARAM"));

        let bottlenecks = vec![BottleneckItem {
            name: "tuning.py::hot_kernel".to_owned(),
            ms: 12.0,
            pct: 82.0,
            is_compile_tax: false,
        }];
        let (ae_file, ae_code, ae_lang, ae_fn) =
            find_aegraph_target(&parent, "python", &bottlenecks).expect("found hot_kernel");
        assert_eq!(ae_file, Some("tuning.py"));
        assert_eq!(ae_lang, AegraphLang::Python);
        assert_eq!(ae_fn, "hot_kernel");
        assert!(ae_code.contains("def hot_kernel"));
    }
}
