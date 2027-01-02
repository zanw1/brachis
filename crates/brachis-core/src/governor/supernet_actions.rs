//! Unified supernet control actions (`execute_supernet_action`), `aegraph` / `AutoFolio`
//! handle entrypoints, GEPA 3-way merge discovery, and deterministic `VaryCandidate` staging.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::eqsat::{
    AegraphLang, AegraphReport, ElaborationConfig, EqSatConfig, EqSatOptimizer, EqSatReport,
    elaborate_aegraph, lift_function_from_source,
};
use crate::error::{BrachisError, Result};
use crate::model::{ParadigmAttempt, Proposal, StrategyPolicy};
use crate::portfolio::{
    AutoFolioConfig, AutoFolioCvReport, PortfolioMember, evaluate_autofolio_loocv,
};
use crate::supernet::{
    SupernetActionKind, SupernetActionReceipt, SupernetActionRequest, validate_strategy_policy_ir,
};
use crate::traits::ArchiveIndex;

use super::super::handle::EngineHandle;
use super::super::types::{ADA_PARADIGM_POOL_KEY, MCTS_TREE_KEY, TRUE_SUPERNET_KEY};

/// Output returned by `brachis_evolve(action="supernet_op", supernet_action="gepa_merge")` carrying runnable merged code.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GepaMergeActionResult {
    pub proposal: Option<Proposal>,
    pub merged_code: Option<String>,
    #[serde(default)]
    pub candidate_files: BTreeMap<String, String>,
    #[serde(default)]
    pub grafted_from_a: Vec<String>,
    #[serde(default)]
    pub grafted_from_b: Vec<String>,
    #[serde(default)]
    pub conflicts: Vec<String>,
    #[serde(default)]
    pub ancestor_id: Option<String>,
    #[serde(default)]
    pub parent_a_id: Option<String>,
    #[serde(default)]
    pub parent_b_id: Option<String>,
}

/// Deterministic function/section-level 3-way merge delegating to
/// [`crate::code::local_variation::gepa_three_way_merge_scored`].
#[must_use]
pub fn gepa_merge_sources(
    ancestor: &str,
    parent_a: &str,
    score_a: f64,
    parent_b: &str,
    score_b: f64,
    lang: &str,
) -> GepaMergeActionResult {
    let out = crate::code::local_variation::gepa_three_way_merge_scored(
        ancestor, parent_a, score_a, parent_b, score_b, lang,
    );
    let conflicts = out
        .conflicts
        .into_iter()
        .map(|c| {
            format!(
                "{}: both branches modified; kept {}",
                c.unit_key, c.chosen_branch
            )
        })
        .collect();
    GepaMergeActionResult {
        proposal: None,
        merged_code: (!out.merged_code.is_empty()).then_some(out.merged_code),
        candidate_files: BTreeMap::new(),
        grafted_from_a: out.grafted_from_a,
        grafted_from_b: out.grafted_from_b,
        conflicts,
        ancestor_id: None,
        parent_a_id: None,
        parent_b_id: None,
    }
}

impl EngineHandle {
    /// Executes a unified supernet control action across MCP, CLI, and LLM callers.
    pub async fn execute_supernet_action(
        &self,
        req: SupernetActionRequest,
    ) -> Result<SupernetActionReceipt> {
        let action = req.action;
        match action {
            SupernetActionKind::Inspect => {
                let (dto, binding_count) = {
                    let gov = self.inner.lock().await;
                    (
                        gov.true_supernet.inspect(),
                        gov.true_supernet.active_ticket_bindings.len(),
                    )
                };
                let paradigm_attempts = self.list_paradigm_attempts(50).await.unwrap_or_default();
                let mut detail = serde_json::to_value(dto.clone())?;
                if let Some(obj) = detail.as_object_mut() {
                    obj.insert(
                        "supernet_credit_stats".to_owned(),
                        serde_json::to_value(&dto.supernet_credit_stats)?,
                    );
                    obj.insert(
                        "active_ticket_binding_count".to_owned(),
                        serde_json::Value::from(binding_count),
                    );
                    obj.insert(
                        "paradigm_attempts".to_owned(),
                        serde_json::to_value(paradigm_attempts)?,
                    );
                }
                Ok(SupernetActionReceipt {
                    action,
                    ok: true,
                    summary: format!(
                        "supernet inspect: mode={}, ebr_updates={}, asg_states={}, dag_updates={}, exec_rate={:.2}",
                        dto.mode.as_str(),
                        dto.ebr_updates,
                        dto.asg_state_count,
                        dto.dag_policy_updates,
                        dto.supernet_credit_stats.real_execution_rate
                    ),
                    detail,
                })
            }
            SupernetActionKind::GepaMerge => {
                let merged = self.gepa_merge_with_code(&req.payload).await;
                let found = merged.merged_code.is_some();
                Ok(SupernetActionReceipt {
                    action,
                    ok: true,
                    summary: if found {
                        format!(
                            "gepa 3-way merge generated runnable candidate ({} bytes, {} conflicts)",
                            merged.merged_code.as_ref().map_or(0, String::len),
                            merged.conflicts.len()
                        )
                    } else {
                        "no complementary GEPA merge pair available".to_owned()
                    },
                    detail: serde_json::to_value(merged)?,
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
                let (binding_released, supernet_json) = {
                    let mut gov = self.inner.lock().await;
                    let rel = gov.true_supernet.release_ticket_binding(tid);
                    let json = if rel {
                        Some(serde_json::to_value(&gov.true_supernet)?)
                    } else {
                        None
                    };
                    (rel, json)
                };
                if let Some(sup_val) = supernet_json {
                    self.persistence
                        .upsert_bandit_state(
                            self.run_id.clone(),
                            TRUE_SUPERNET_KEY.to_owned(),
                            sup_val,
                        )
                        .await?;
                    self.refresh_loaded_db_stamp().await;
                }
                let any_released = released || binding_released;
                Ok(SupernetActionReceipt {
                    action,
                    ok: any_released,
                    summary: if any_released {
                        format!("released ticket {tid}")
                    } else {
                        format!("ticket {tid} not active")
                    },
                    detail: serde_json::json!({ "ticket_id": tid, "released": any_released }),
                })
            }
            SupernetActionKind::VaryCandidate => self.execute_vary_candidate(&req).await,
        }
    }

    /// Lifts a function into Cranelift-style `aegraph`, elaborates GVN/LICM/16-slot remat/page-fault
    /// passes, auto-infers guarded domain facts, and runs bounded `egglog` optimization across all
    /// hotness-ranked extracted pure expressions (capped at 16).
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
        let mut cfg = eqsat_cfg.unwrap_or_else(|| EqSatConfig {
            target: lang.default_cost_target(),
            ..EqSatConfig::default()
        });
        if cfg.target == crate::eqsat::CostTarget::CPythonBigInt && lang != AegraphLang::Python {
            cfg.target = lang.default_cost_target();
        }
        let optimizer = EqSatOptimizer::new(cfg).with_domain_facts(&report.inferred_domain_facts);
        let mut expr_reports = Vec::new();
        for expr in report.extracted_exprs.iter().take(16) {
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
                for (inst, fmap) in super::super::synthesis::extract_instance_features(rep) {
                    feats.entry(inst).or_insert(fmap);
                }
                if let Some(costs) = super::super::synthesis::collect_instance_costs(rep) {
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

    /// Generates a runnable GEPA 3-way merged candidate, falling back from Pareto triplets to
    /// explicit payload sources/IDs or top-2 archive stepping stones with common ancestor/seed.
    pub async fn gepa_merge_with_code(&self, payload: &serde_json::Value) -> GepaMergeActionResult {
        // 1. Direct explicit source merge when caller supplies `ancestor`, `parent_a`, `parent_b`.
        if let (Some(anc), Some(pa), Some(pb)) = (
            payload.get("ancestor").and_then(serde_json::Value::as_str),
            payload.get("parent_a").and_then(serde_json::Value::as_str),
            payload.get("parent_b").and_then(serde_json::Value::as_str),
        ) {
            let lang = payload
                .get("language")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("python");
            let sa = payload
                .get("score_a")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(1.0);
            let sb = payload
                .get("score_b")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            let mut out = gepa_merge_sources(anc, pa, sa, pb, sb, lang);
            out.ancestor_id = payload
                .get("ancestor_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            out.parent_a_id = payload
                .get("parent_a_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            out.parent_b_id = payload
                .get("parent_b_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            return out;
        }

        // 2. Native Pareto triplet merge via `Governor::try_gepa_merge`.
        if let Some(prop) = self.try_gepa_merge().await {
            let merged_code = Some(prop.proposed_code.clone());
            let candidate_files = prop.candidate_files.clone();
            let parent_a_id = prop.parent_id.map(|id| id.to_string());
            let parent_b_id = prop.secondary_parent_ids.first().map(|id| id.to_string());
            return GepaMergeActionResult {
                proposal: Some(prop),
                merged_code,
                candidate_files,
                grafted_from_a: Vec::new(),
                grafted_from_b: Vec::new(),
                conflicts: Vec::new(),
                ancestor_id: None,
                parent_a_id,
                parent_b_id,
            };
        }

        // 3. GEPA `filter_ancestors` triplet discovery over Pareto + accepted archive programs:
        // prefers non-ancestor Pareto pairs (i, j) sharing a strictly weaker common ancestor a
        // whose diffs touch disjoint functions/blocks cleanly.
        let pareto_ids: BTreeSet<String> = self
            .pareto_frontier(None)
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|r| r.candidate_id.to_string())
            .collect();
        let gov = self.inner.lock().await;
        let progs: Vec<&crate::model::Program> = gov
            .archive
            .all_programs()
            .filter(|p| {
                p.is_accepted() && (!p.code.trim().is_empty() || !p.candidate_files.is_empty())
            })
            .collect();
        if progs.len() < 3 {
            return GepaMergeActionResult::default();
        }
        let lineage: Vec<crate::code::local_variation::LineageCandidate<'_>> = progs
            .iter()
            .map(|p| {
                let id_str = p.id.to_string();
                crate::code::local_variation::LineageCandidate {
                    is_pareto: pareto_ids.contains(&id_str),
                    id: id_str,
                    parent_id: p.parent_id.map(|id| id.to_string()),
                    secondary_parent_ids: p
                        .secondary_parent_ids
                        .iter()
                        .map(ToString::to_string)
                        .collect(),
                    score: p
                        .eval_report
                        .as_ref()
                        .and_then(|r| r.primary_score)
                        .unwrap_or(f64::NEG_INFINITY),
                    code: p.code.as_str(),
                    candidate_files: &p.candidate_files,
                    language: p.language.as_str(),
                }
            })
            .collect();

        let (p1, p2, seed) = if let Some(triplet) =
            crate::code::local_variation::select_gepa_merge_triplet(&lineage)
        {
            (
                progs[triplet.parent_a_idx],
                progs[triplet.parent_b_idx],
                progs[triplet.ancestor_idx],
            )
        } else {
            let mut sorted = progs.clone();
            sorted.sort_by(|a, b| {
                let sa = a
                    .eval_report
                    .as_ref()
                    .and_then(|r| r.primary_score)
                    .unwrap_or(f64::NEG_INFINITY);
                let sb = b
                    .eval_report
                    .as_ref()
                    .and_then(|r| r.primary_score)
                    .unwrap_or(f64::NEG_INFINITY);
                sb.total_cmp(&sa)
                    .then_with(|| a.iteration_found.cmp(&b.iteration_found))
            });
            let p1 = sorted[0];
            let Some(p2) = sorted
                .iter()
                .copied()
                .find(|p| p.id != p1.id && p.code != p1.code)
            else {
                return GepaMergeActionResult::default();
            };
            let Some(seed) = gov
                .archive
                .all_programs()
                .filter(|p| p.id != p1.id && p.id != p2.id)
                .min_by_key(|p| (p.iteration_found, p.created_at))
            else {
                return GepaMergeActionResult::default();
            };
            (p1, p2, seed)
        };
        let s1 = p1
            .eval_report
            .as_ref()
            .and_then(|r| r.primary_score)
            .unwrap_or(1.0);
        let s2 = p2
            .eval_report
            .as_ref()
            .and_then(|r| r.primary_score)
            .unwrap_or(0.0);
        let mut out = if !p1.candidate_files.is_empty() && !p2.candidate_files.is_empty() {
            let mf = crate::code::local_variation::gepa_three_way_merge_files(
                &seed.candidate_files,
                &p1.candidate_files,
                s1,
                &p2.candidate_files,
                s2,
                &p1.language,
            );
            let ep = p1
                .entrypoint_path
                .as_deref()
                .and_then(|k| mf.merged_files.get(k).cloned())
                .or_else(|| mf.merged_files.values().next().cloned());
            GepaMergeActionResult {
                merged_code: ep,
                candidate_files: mf.merged_files,
                grafted_from_a: mf.grafted_from_a,
                grafted_from_b: mf.grafted_from_b,
                conflicts: mf
                    .conflicts
                    .into_iter()
                    .map(|c| {
                        format!(
                            "{}: both branches modified; kept {}",
                            c.unit_key, c.chosen_branch
                        )
                    })
                    .collect(),
                ..GepaMergeActionResult::default()
            }
        } else {
            gepa_merge_sources(&seed.code, &p1.code, s1, &p2.code, s2, &p1.language)
        };
        out.ancestor_id = Some(seed.id.to_string());
        out.parent_a_id = Some(p1.id.to_string());
        out.parent_b_id = Some(p2.id.to_string());
        if let Some(ref code) = out.merged_code
            && out.conflicts.is_empty()
            && !out.grafted_from_a.is_empty()
            && !out.grafted_from_b.is_empty()
            && (code != &p1.code || out.candidate_files != p1.candidate_files)
            && (code != &p2.code || out.candidate_files != p2.candidate_files)
            && (code != &seed.code || out.candidate_files != seed.candidate_files)
            && !gov.novelty_index.contains_exact(code)
        {
            out.proposal = Some(Proposal {
                id: crate::model::CandidateId::new(),
                parent_id: Some(p1.id),
                secondary_parent_ids: vec![p2.id],
                island_id: p1.island_id,
                variation_op: crate::model::VariationOpKind::GepaMerge,
                proposed_code: code.clone(),
                diff_patch: None,
                rationale: Some(format!(
                    "GEPA 3-way merge of {} and {} over ancestor {}",
                    p1.id, p2.id, seed.id
                )),
                thought: None,
                model: Some("gepa-three-way-merge".to_owned()),
                cost_usd: Some(0.0),
                latency_ms: Some(0),
                tpe_trial: None,
                candidate_files: out.candidate_files.clone(),
                entrypoint_path: p1.entrypoint_path.clone(),
                paradigm: p1.paradigm.clone(),
                search_mode: Some(crate::model::SearchMode::MergeSpecialists),
                ticket_id: None,
                branch_index: p1.branch_index,
                mcts_node_id: None,
                tpe_trial_id: None,
                tokens_used: None,
                require_structural_change: false,
                metadata: BTreeMap::new(),
            });
        }
        out
    }

    /// Executes `SupernetActionKind::VaryCandidate` for deterministic zero-LLM variation modes
    /// (`gepa_merge`, `perturb_params`, `aegraph_simplify`) with optional direct branch staging.
    async fn execute_vary_candidate(
        &self,
        req: &SupernetActionRequest,
    ) -> Result<SupernetActionReceipt> {
        let mode = req
            .payload
            .get("mode")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("gepa_merge")
            .trim()
            .to_ascii_lowercase();
        let write_to_branch = req
            .payload
            .get("write_to_branch")
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize);

        let (ok, summary, lineage, files_to_stage, conflicts, extra) = if mode == "gepa_merge" {
            let merged = self.gepa_merge_with_code(&req.payload).await;
            let mut files = merged.candidate_files.clone();
            if files.is_empty()
                && let Some(ref code) = merged.merged_code
            {
                let ep = self.resolve_default_entrypoint_name(write_to_branch).await;
                files.insert(ep, code.clone());
            }
            let ok = !files.is_empty();
            let msg = if ok {
                format!(
                    "vary_candidate(gepa_merge): {} file(s), {} conflicts",
                    files.len(),
                    merged.conflicts.len()
                )
            } else {
                "vary_candidate(gepa_merge): no complementary merge triplet available".to_owned()
            };
            let extra = serde_json::json!({
                "merged_code": merged.merged_code,
                "grafted_from_a": merged.grafted_from_a,
                "grafted_from_b": merged.grafted_from_b,
            });
            (
                ok,
                msg,
                (merged.parent_a_id, merged.parent_b_id, merged.ancestor_id),
                files,
                merged.conflicts,
                extra,
            )
        } else {
            let (pid, base_files, default_lang) = self
                .resolve_variation_source_files(&req.payload, write_to_branch)
                .await?;
            let out = crate::code::local_variation::run_local_variation_mode(
                &mode,
                &req.payload,
                &base_files,
                &default_lang,
            )?;
            (
                out.ok,
                out.summary,
                (pid, None, None),
                out.files,
                Vec::new(),
                out.extra,
            )
        };

        let staged_paths = if let Some(bidx) = write_to_branch
            && !files_to_stage.is_empty()
        {
            let wt = self
                .branch_grid_state()
                .await
                .get(bidx)
                .and_then(|s| s.worktree_path.clone())
                .filter(|p| p.is_dir())
                .ok_or_else(|| {
                    BrachisError::Validation(format!(
                        "write_to_branch={bidx} has no materialized branch worktree"
                    ))
                })?;
            crate::code::local_variation::stage_variation_files_into_worktree(&wt, &files_to_stage)?
        } else {
            Vec::new()
        };
        let detail = crate::code::local_variation::build_vary_candidate_detail(
            &mode,
            lineage,
            &files_to_stage,
            &conflicts,
            write_to_branch,
            &staged_paths,
            &extra,
        );
        Ok(SupernetActionReceipt {
            action: SupernetActionKind::VaryCandidate,
            ok,
            summary,
            detail,
        })
    }

    async fn resolve_default_entrypoint_name(&self, branch_index: Option<usize>) -> String {
        let gov = self.inner.lock().await;
        if let Some(bidx) = branch_index
            && let Some(hid) = gov
                .dream_engine
                .branch_grid()
                .get(bidx)
                .and_then(|s| s.head_candidate_id)
            && let Some(ep) = gov.archive.get(hid).and_then(|p| p.entrypoint_path.clone())
        {
            return ep;
        }
        gov.best_program()
            .and_then(|p| p.entrypoint_path.clone())
            .or_else(|| {
                gov.config
                    .initial_program
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| "solve.py".to_owned())
    }

    async fn resolve_variation_source_files(
        &self,
        payload: &serde_json::Value,
        branch_index: Option<usize>,
    ) -> Result<(Option<String>, BTreeMap<String, String>, String)> {
        if let Some(src) = payload.get("source").and_then(serde_json::Value::as_str) {
            let lang = payload
                .get("language")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("python")
                .to_owned();
            let ep = payload
                .get("entrypoint_path")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| if lang == "rust" { "lib.rs" } else { "solve.py" }.to_owned());
            return Ok((None, BTreeMap::from([(ep, src.to_owned())]), lang));
        }
        let gov = self.inner.lock().await;
        let prog = if let Some(cid_raw) = payload
            .get("candidate_id")
            .and_then(serde_json::Value::as_str)
        {
            let cid: crate::model::CandidateId = cid_raw.parse().map_err(|e| {
                BrachisError::Validation(format!("invalid candidate_id '{cid_raw}': {e}"))
            })?;
            gov.archive
                .get(cid)
                .ok_or_else(|| BrachisError::Validation(format!("candidate {cid_raw} not found")))?
        } else if let Some(bidx) = branch_index
            && let Some(p) = gov
                .dream_engine
                .branch_grid()
                .get(bidx)
                .and_then(|s| s.head_candidate_id)
                .and_then(|h| gov.archive.get(h))
        {
            p
        } else {
            gov.best_program().ok_or_else(|| {
                BrachisError::Validation("vary_candidate requires payload.source, payload.candidate_id, or an archive champion".to_owned())
            })?
        };
        let mut files = prog.candidate_files.clone();
        if files.is_empty() && !prog.code.is_empty() {
            let ep = prog.entrypoint_path.clone().unwrap_or_else(|| {
                if prog.language.eq_ignore_ascii_case("rust") {
                    "lib.rs"
                } else {
                    "solve.py"
                }
                .to_owned()
            });
            files.insert(ep, prog.code.clone());
        }
        Ok((Some(prog.id.to_string()), files, prog.language.clone()))
    }
}
