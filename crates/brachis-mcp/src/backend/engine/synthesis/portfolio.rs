//! Backend implementation for `brachis_portfolio_dispatch` (Hydra submodular portfolio,
//! residual CART bottlenecks, exact depth-bounded dispatcher, AutoFolio LOOCV, and
//! self-contained single-file specialist inlining).

use std::collections::BTreeMap;
use std::fs;

use brachis_core::governor::{collect_instance_costs, extract_instance_features};
use brachis_core::portfolio::{
    AutoFolioConfig, DispatchTargetLang, DispatcherConfig, DispatcherSynthesizer,
    InstanceObservation, MIN_VBS_GAP_FOR_DISPATCH, PortfolioMember, ResidualCartAnalyzer,
    SINGLE_SOLVER_DOMINANT_NOTICE, costs_from_per_file_value, costs_from_task_scores,
    derive_basic_instance_features, emit_inlined_autofolio_single_file, emit_inlined_single_file,
    evaluate_autofolio_loocv, hydra::canonical_instance_key,
};
use brachis_core::storage::WriteAccessCategory;
use brachis_core::storage::sqlite::CandidateQuery;

use super::resolve_contained_dir_in_roots;
use crate::backend::BackendError;
use crate::backend::engine::{EngineMcpBackend, round_dp};
use crate::types::*;

impl EngineMcpBackend {
    pub(in crate::backend::engine) async fn portfolio_dispatch_impl(
        &self,
        params: PortfolioDispatchParams,
    ) -> Result<PortfolioDispatchOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::ResearchMutation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        let mut portfolio = if params.include_archive_members {
            run.handle.portfolio_snapshot().await
        } else {
            brachis_core::portfolio::HydraPortfolio::with_config(
                brachis_core::portfolio::HydraConfig {
                    max_size: brachis_core::portfolio::MAX_PORTFOLIO_SIZE,
                    min_vbs_gain_ratio: 0.0,
                    min_instances: 1,
                    baseline_costs_ms: BTreeMap::new(),
                },
            )
        };
        let mut instance_features = params.instance_features.clone();
        let mut archive_compile_tax_ms: Option<f64> = None;
        let mut specialist_sources: BTreeMap<String, String> = BTreeMap::new();

        if params.include_archive_members {
            let candidates = run
                .handle
                .search_archive(CandidateQuery {
                    limit: 64,
                    ..Default::default()
                })
                .await?;
            for prog in &candidates {
                if !prog.code.trim().is_empty() {
                    specialist_sources.insert(prog.id.to_string(), prog.code.clone());
                }
                if let Some(ref rep) = prog.eval_report {
                    if archive_compile_tax_ms.is_none() {
                        archive_compile_tax_ms = rep
                            .measurements
                            .compile_tax_ms
                            .filter(|v| v.is_finite() && *v >= 0.0);
                    }
                    for (inst, fmap) in extract_instance_features(rep) {
                        instance_features.entry(inst).or_insert(fmap);
                    }
                    let derived_costs = collect_instance_costs(rep).or_else(|| {
                        rep.evidence
                            .raw_json
                            .as_ref()
                            .and_then(|v| v.get("per_file"))
                            .map(costs_from_per_file_value)
                            .filter(|m| !m.is_empty())
                    });
                    if prog.is_accepted()
                        && let Some(costs) = derived_costs
                    {
                        let label = prog
                            .paradigm
                            .clone()
                            .unwrap_or_else(|| format!("cand_{}", prog.iteration_found));
                        let member = PortfolioMember::new(prog.id.to_string(), label, costs);
                        let _outcome = portfolio.try_admit(member);
                    }
                }
            }
        }

        let mut resolved_members: Vec<(String, String, BTreeMap<String, f64>)> = Vec::new();
        for m in params.members {
            let costs = if !m.per_instance_cost_ms.is_empty() {
                m.per_instance_cost_ms
            } else if !m.per_task_scores.is_empty() {
                costs_from_task_scores(&m.per_task_scores, 1_000.0)
            } else {
                continue;
            };
            let label = m.label.unwrap_or_else(|| m.candidate_id.clone());
            resolved_members.push((m.candidate_id, label, costs));
        }

        // Seed an order-invariant worst-case reference envelope for isolated multi-member calls
        // so the first admitted specialist receives its true symmetric Shapley attribution.
        // Preserve any archive members that were already admitted when `include_archive_members=true`.
        if portfolio.baseline_costs_ms().is_empty() && resolved_members.len() >= 2 {
            let prior_members: Vec<PortfolioMember> = portfolio.members().to_vec();
            let mut baseline_env: BTreeMap<String, f64> = BTreeMap::new();
            for m in &prior_members {
                for (inst, &cost) in &m.per_instance_cost_ms {
                    if cost.is_finite() && cost > 0.0 {
                        baseline_env
                            .entry(inst.clone())
                            .and_modify(|prev| *prev = prev.max(cost))
                            .or_insert(cost);
                    }
                }
            }
            for (_, _, costs) in &resolved_members {
                for (inst, &cost) in costs {
                    if cost.is_finite() && cost > 0.0 {
                        baseline_env
                            .entry(inst.clone())
                            .and_modify(|prev| *prev = prev.max(cost))
                            .or_insert(cost);
                    }
                }
            }
            if !baseline_env.is_empty() {
                portfolio = brachis_core::portfolio::HydraPortfolio::with_config(
                    brachis_core::portfolio::HydraConfig {
                        max_size: brachis_core::portfolio::MAX_PORTFOLIO_SIZE,
                        min_vbs_gain_ratio: 0.0,
                        min_instances: 1,
                        baseline_costs_ms: baseline_env,
                    },
                );
                for prior in prior_members {
                    let _outcome = portfolio.admit_explicit(prior);
                }
            }
        }

        for (candidate_id, label, costs) in resolved_members {
            let member = PortfolioMember::new(candidate_id, label, costs);
            let _outcome = portfolio.admit_explicit(member);
        }

        if portfolio.is_empty() {
            return Err(BackendError::InvalidInput(
                "portfolio has no specialists with per-instance costs or per-task scores"
                    .to_owned(),
            ));
        }

        let instance_features =
            derive_basic_instance_features(portfolio.members(), &instance_features);
        let eval = portfolio.evaluate();
        let obs: Vec<InstanceObservation> = eval
            .per_instance_vbs_ms
            .iter()
            .map(|(inst, &cost)| InstanceObservation {
                instance_id: inst.clone(),
                features: instance_features.get(inst).cloned().unwrap_or_default(),
                residual_time_share: eval
                    .per_instance_residual_share
                    .get(inst)
                    .copied()
                    .unwrap_or(0.0),
                cost_ms: cost,
            })
            .collect();
        let top_residual_cluster = ResidualCartAnalyzer::new()
            .analyze(&obs)
            .into_iter()
            .next()
            .map(|c| ResidualClusterSummary {
                predicate: c.predicate,
                residual_time_share_pct: round_dp(c.residual_time_share_pct, 1),
                mean_cost_ms: round_dp(c.mean_cost_ms, 2),
                instance_count: c.instance_count,
            });

        let auto_lambda =
            if eval.single_best_total_cost_ms.is_finite() && eval.single_best_total_cost_ms > 0.0 {
                (eval.single_best_total_cost_ms * 0.005).clamp(1e-4, 1.0)
            } else {
                1.0
            };
        let compile_tax_ms = params
            .compile_tax_per_extra_member_ms
            .filter(|v| v.is_finite() && *v >= 0.0)
            .or(archive_compile_tax_ms)
            .unwrap_or(0.0);
        let feature_costs_for_af = params.feature_cost_ms.clone();
        let target_lang = params.target_lang.into_core();
        let synth = DispatcherSynthesizer::new(DispatcherConfig {
            max_depth: params.max_depth.unwrap_or(3),
            lambda_leaf: params.lambda_leaf.unwrap_or(auto_lambda),
            compile_tax_per_extra_member_ms: compile_tax_ms,
            feature_cost_ms: params.feature_cost_ms,
            min_leaf_support_override: params.min_leaf_support,
        });
        let dispatched = synth.synthesize(portfolio.members(), &instance_features, target_lang)?;

        let mut used_features = dispatched.used_features.clone();
        let mut cv_folds = dispatched.cv_folds;
        let mut cv_dispatched_cost_ms = round_dp(dispatched.cv_dispatched_cost_ms, 3);
        let mut passes_anti_overfit_cv = dispatched.passes_anti_overfit_cv;
        let mut emitted_code = dispatched.emitted_code.clone();
        let mut dispatch_notice = dispatched.dispatch_notice.clone();
        let mut small_sample_cv_warning = dispatched.small_sample_cv_warning.clone();
        let mut inlined_single_file_source = if !specialist_sources.is_empty() {
            Some(emit_inlined_single_file(&dispatched, &specialist_sources))
        } else {
            dispatched.inlined_single_file_source.clone()
        };
        let mut autofolio_loocv = None;

        let aligned_instances = instance_features
            .keys()
            .filter(|inst| {
                portfolio
                    .members()
                    .iter()
                    .all(|m| m.cost_on(inst).is_some())
                    || portfolio
                        .members()
                        .iter()
                        .all(|m| m.cost_on(canonical_instance_key(inst)).is_some())
            })
            .count();
        if eval.vbs_gap_ratio < MIN_VBS_GAP_FOR_DISPATCH && dispatch_notice.is_none() {
            dispatch_notice = Some(SINGLE_SOLVER_DOMINANT_NOTICE.to_owned());
        }
        if eval.vbs_gap_ratio >= MIN_VBS_GAP_FOR_DISPATCH
            && (cv_folds == 0 || !passes_anti_overfit_cv)
            && portfolio.members().len() >= 2
            && aligned_instances >= 4
        {
            let af = evaluate_autofolio_loocv(
                portfolio.members(),
                &instance_features,
                &AutoFolioConfig {
                    feature_costs_ms: feature_costs_for_af,
                    compile_tax_ms_per_specialist: compile_tax_ms,
                    ..AutoFolioConfig::default()
                },
            );
            let selected = af.fold_count >= 4 && af.beats_single_best;
            if selected {
                cv_folds = af.fold_count;
                cv_dispatched_cost_ms = round_dp(af.loocv_cost_ms, 3);
                passes_anti_overfit_cv = af.beats_single_best;
                small_sample_cv_warning = af.small_sample_cv_warning.clone();
                used_features = af.used_features.iter().cloned().collect();
                emitted_code = match target_lang {
                    DispatchTargetLang::Python => af.emitted_python.clone(),
                    DispatchTargetLang::Rust => af.emitted_rust.clone(),
                };
                if !specialist_sources.is_empty() {
                    inlined_single_file_source = Some(emit_inlined_autofolio_single_file(
                        &af,
                        portfolio.members(),
                        target_lang,
                        &specialist_sources,
                    ));
                }
            }
            autofolio_loocv = Some(AutoFolioLoocvSummaryDto {
                fold_count: af.fold_count,
                member_count: af.member_count,
                vbs_cost_ms: round_dp(af.vbs_cost_ms, 3),
                single_best_cost_ms: round_dp(af.single_best_cost_ms, 3),
                raw_loocv_runtime_ms: round_dp(af.raw_loocv_runtime_ms, 3),
                total_feature_cost_ms: round_dp(af.total_feature_cost_ms, 3),
                compile_tax_ms: round_dp(af.compile_tax_ms, 3),
                loocv_cost_ms: round_dp(af.loocv_cost_ms, 3),
                beats_single_best: af.beats_single_best,
                used_specialists: af.used_specialists.into_iter().collect(),
                selected_as_emitter: selected,
            });
        }

        if params.emit_filename.is_some() && params.emit_to_branch.is_none() {
            return Err(BackendError::InvalidInput(
                "emit_filename requires emit_to_branch to specify the target branch worktree"
                    .to_owned(),
            ));
        }
        let emitted_path = if let Some(bidx) = params.emit_to_branch {
            let grid = run.handle.branch_grid_state().await;
            let wt = grid
                .get(bidx)
                .and_then(|s| s.worktree_path.clone())
                .ok_or_else(|| {
                    BackendError::InvalidInput(format!(
                        "branch {bidx} has no materialized worktree"
                    ))
                })?;
            let default_name = match target_lang {
                DispatchTargetLang::Python => "dispatcher.py",
                DispatchTargetLang::Rust => "dispatcher.rs",
            };
            let rel =
                sanitize_relative_path(params.emit_filename.as_deref().unwrap_or(default_name))
                    .map_err(BackendError::InvalidInput)?;
            let dest = resolve_contained_dir_in_roots(
                std::slice::from_ref(&wt),
                &wt.join(&rel),
                "emit_to_branch destination",
            )?;
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| BackendError::Internal(format!("failed creating dir: {e}")))?;
            }
            // Prefer runnable self-contained single-file source when available.
            let payload = inlined_single_file_source
                .as_deref()
                .unwrap_or(&emitted_code);
            fs::write(&dest, payload)
                .map_err(|e| BackendError::Internal(format!("failed writing dispatcher: {e}")))?;
            Some(dest.to_string_lossy().into_owned())
        } else {
            None
        };

        let persisted =
            if params.include_archive_members || run.handle.portfolio_snapshot().await.is_empty() {
                run.handle
                    .persist_portfolio_state(portfolio.clone())
                    .await?;
                true
            } else {
                false
            };

        Ok(PortfolioDispatchOutput {
            run_id: params.run_id,
            member_count: portfolio.len(),
            vbs_total_cost_ms: round_dp(eval.vbs_total_cost_ms, 3),
            single_best_member_id: eval.single_best_member_id,
            single_best_total_cost_ms: round_dp(eval.single_best_total_cost_ms, 3),
            vbs_gap_ms: round_dp(eval.vbs_gap_ms, 3),
            vbs_gap_ratio: round_dp(eval.vbs_gap_ratio, 4),
            submodular_utility: round_dp(eval.submodular_utility, 4),
            shapley_values: eval
                .shapley_values
                .into_iter()
                .map(|(k, v)| (k, round_dp(v, 4)))
                .collect(),
            top_residual_cluster,
            used_features,
            training_dispatched_cost_ms: round_dp(dispatched.training_dispatched_cost_ms, 3),
            cv_folds,
            cv_dispatched_cost_ms,
            passes_anti_overfit_cv,
            target_lang: params.target_lang,
            emitted_path,
            emitted_code,
            needs_tail_micro_specialist: dispatched.needs_tail_micro_specialist,
            inlined_single_file_source,
            compile_tax_ms: params
                .compile_tax_per_extra_member_ms
                .filter(|v| v.is_finite() && *v >= 0.0)
                .or(archive_compile_tax_ms)
                .or_else(|| autofolio_loocv.as_ref().map(|af| af.compile_tax_ms))
                .map(|v| round_dp(v, 3)),
            autofolio_loocv,
            dispatch_notice,
            small_sample_cv_warning,
            persisted,
        })
    }
}
