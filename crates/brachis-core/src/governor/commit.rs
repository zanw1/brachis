//! Steps 4–8 (`PreGate -> Evaluate -> AcceptGate -> Commit -> MetaHooks`), atomic SQLite
//! commit bundle assembly, git snapshot promotion, `step_once`, and TPE trial updates.

use std::collections::BTreeMap;

use chrono::Utc;

use crate::archive::compute_code_size_metrics;
use crate::code::code_sha256;
use crate::code::diff_novelty::changed_hunk_signature;
use crate::code::novelty::canonical_candidate_text;
use crate::dream::{DirectionAttempt, OutcomeClass, TraceNode, normalize_direction_id};
use crate::error::{BrachisError, Result};
use crate::eval::manifest::{
    ArtifactManifest, ManifestEntry, ManifestVerificationVerdict, verify_runtime_manifest,
};
use crate::eval::{MeasurementValidity, evaluate_measurement_validity, is_champion_eligible_tier};
use crate::model::{
    AcceptanceLayers, AcceptanceState, ArmOutcome, CandidateId, CommitMeta, EvalReport, EvalStatus,
    EvalTier, GateDecision, GitOid, PreGateVerdict, Program, Proposal, SandboxHandle, SearchMode,
    SelectionPlan,
};
use crate::storage::actor::{
    BundleCommitReceipt, CandidateCommitBundle, LedgerSettlementCommit, PersistedMigrant,
    SynthesisTableSync,
};
use crate::storage::sqlite::MapEliteCellRow;
use crate::traits::{ArchiveIndex, ParentSelector, VariationOperator, WorkspaceStore};

use super::Governor;
use super::adaptive_arch::{
    AdaptiveArchController, IslandRole, PesSummaryDto, RegimeSignals, SaturationAdvice,
    compute_instance_cost_cv, estimate_bitwise_density,
};
use super::branches::write_program_files_to_dir;
use super::eval_plan::{EvalPlanOverrides, execute_eval_plan};
use super::recovery::{program_primary_score, slim_program_for_trace};
use super::types::{
    CommitResult, FAST_PROXY_YARDSTICK, FailedAttemptSummary, GitCommitContext,
    MAX_RECENT_FAILURES, ProgressUpdateContext, ProposalCommitMeta,
};

struct PesSummaryContext<'a> {
    program: &'a Program,
    report: &'a EvalReport,
    parent_score: Option<f64>,
    prev_best: Option<f64>,
    is_pregate_rejected: bool,
    accepted: bool,
    champion_promoted: bool,
    lineage_weight: f64,
    island_role: IslandRole,
    compile_tax_pct: Option<f64>,
    next_iter: u64,
}

/// Closure building an atomic [`LedgerSettlementCommit`] from the finalized candidate commit result (`Section 2.3`).
pub type SettlementBuilder = Box<
    dyn FnOnce(
            &Program,
            &EvalReport,
            &GateDecision,
            &AcceptanceLayers,
            &CommitResult,
        ) -> LedgerSettlementCommit
        + Send,
>;

impl Governor {
    fn build_program_from_proposal(
        &self,
        proposal: Proposal,
        report: &EvalReport,
        next_iter: u64,
    ) -> (Program, ProposalCommitMeta) {
        let parent_generation = proposal
            .parent_id
            .and_then(|id| self.archive.get(id))
            .map(|p| p.generation);
        let mut metrics: BTreeMap<String, f64> = report
            .measurements
            .scalar_scores
            .iter()
            .filter(|(_, v)| v.is_finite())
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        if let Some(s) = report.primary_score.filter(|s| s.is_finite()) {
            metrics.entry("combined_score".to_owned()).or_insert(s);
        }
        let auto_tpe_id = proposal.effective_tpe_trial_id();
        let mcts_node_id = proposal.effective_mcts_node_id();
        let tokens_used_opt = proposal.effective_tokens_used();
        let Proposal {
            id: prop_id,
            parent_id: prop_parent_id,
            secondary_parent_ids: prop_secondary_parents,
            island_id: prop_island_id,
            variation_op: prop_variation_op,
            proposed_code: prop_code,
            rationale: prop_rationale,
            thought: prop_thought,
            cost_usd: prop_cost_usd,
            tpe_trial: prop_tpe_trial,
            candidate_files: prop_candidate_files,
            entrypoint_path: prop_entrypoint_path,
            paradigm: prop_paradigm,
            search_mode: prop_search_mode,
            branch_index: prop_branch_index,
            metadata: prop_metadata,
            ..
        } = proposal;

        let (code_bytes, code_kb, main_kb, file_count) = compute_code_size_metrics(
            &prop_code,
            &prop_candidate_files,
            prop_entrypoint_path.as_deref(),
        );
        metrics.entry("code_bytes".to_owned()).or_insert(code_bytes);
        metrics.entry("code_kb".to_owned()).or_insert(code_kb);
        metrics.entry("main_kb".to_owned()).or_insert(main_kb);
        metrics.entry("file_count".to_owned()).or_insert(file_count);

        let tokens_used = tokens_used_opt.unwrap_or(0);
        let canonical_for_hash = canonical_candidate_text(
            &prop_code,
            &prop_candidate_files,
            prop_entrypoint_path.as_deref(),
        );
        let lang_for_ast = self.config.language.as_deref().unwrap_or("python");
        let ast_tokens =
            crate::code::novelty::normalize_structural_tokens(&canonical_for_hash, lang_for_ast)
                .len() as f64;
        metrics.entry("ast_tokens".to_owned()).or_insert(ast_tokens);
        let code_hash = code_sha256(&canonical_for_hash);
        let tpe_params = prop_tpe_trial.as_ref().map(|t| t.params.clone());
        let mut prop_metadata = prop_metadata;
        if let Some(tid) = auto_tpe_id {
            prop_metadata
                .entry("tpe_trial_id".to_owned())
                .or_insert_with(|| serde_json::json!(tid));
        }
        let changes_description = prop_rationale.clone().or_else(|| {
            prop_metadata
                .get("changes_description")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        });

        let change_manifest = prop_metadata.get("change_manifest").and_then(|v| {
            serde_json::from_value::<super::attribution::ChangeManifest>(v.clone()).ok()
        });
        let mut program = Program {
            id: prop_id,
            run_id: self.run_id.clone(),
            parent_id: prop_parent_id,
            secondary_parent_ids: prop_secondary_parents,
            island_id: prop_island_id,
            generation: parent_generation.map_or(0, |g| g + 1),
            iteration_found: next_iter,
            code: prop_code,
            language: self
                .config
                .language
                .clone()
                .unwrap_or_else(|| "python".to_owned()),
            code_hash,
            git_oid: None,
            metrics,
            features: BTreeMap::new(),
            eval_report: Some(report.clone()),
            variation_op: Some(prop_variation_op),
            migrant: false,
            offspring_count: 0,
            candidate_files: prop_candidate_files,
            entrypoint_path: prop_entrypoint_path,
            paradigm: prop_paradigm,
            search_mode: prop_search_mode,
            branch_index: prop_branch_index,
            acceptance: AcceptanceState::Pending,
            tokens_used: tokens_used_opt,
            changes_description,
            tpe_params,
            migrated_from_island: None,
            migration_reason: None,
            metadata: prop_metadata,
            created_at: Utc::now(),
        };
        if let Some(me) = self.archive.map_elites() {
            program.features = me.resolve_features(&program);
        }
        let meta = ProposalCommitMeta {
            rationale: prop_rationale,
            thought: prop_thought,
            cost_usd: prop_cost_usd,
            tokens_used,
            tpe_trial: prop_tpe_trial,
            auto_tpe_id,
            mcts_node_id,
            variation_op: prop_variation_op,
            search_mode: prop_search_mode,
            change_manifest,
        };
        (program, meta)
    }

    async fn commit_git_snapshot(
        &mut self,
        program: &mut Program,
        report: &EvalReport,
        sandbox: Option<&SandboxHandle>,
        ctx: GitCommitContext<'_>,
    ) -> (Option<GitOid>, bool) {
        let GitCommitContext {
            next_iter,
            rationale,
            accepted,
            champion_promoted,
        } = ctx;
        let (mut git_oid, mut promoted) = (None, false);
        if let (Some(ws), Some(handle)) = (&self.workspace, sandbox) {
            if accepted {
                let meta = CommitMeta {
                    run_id: self.run_id.clone(),
                    candidate_id: Some(program.id),
                    island_id: Some(program.island_id),
                    iteration: next_iter,
                    score: report.primary_score,
                    message: rationale
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("accepted candidate iter {next_iter}")),
                    tags: Vec::new(),
                };
                match ws.commit_candidate(handle, &meta) {
                    Ok(oid) => {
                        program.git_oid = Some(oid.clone());
                        git_oid = Some(oid.clone());
                        if champion_promoted {
                            match ws.promote_accepted(&oid, self.git_accepted_oid.as_ref()) {
                                Ok(_) => {
                                    self.git_accepted_oid = Some(oid);
                                    promoted = true;
                                }
                                Err(err) => {
                                    tracing::warn!(error = %err, "failed promoting refs/evo/accepted");
                                }
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "failed committing accepted candidate snapshot");
                    }
                }
            }
            if let Err(err) = ws.cleanup(handle).await {
                tracing::warn!(error = %err, sandbox = %handle.id, "failed cleaning up evaluation sandbox");
            }
        }
        // Keep physical branch worktree aligned with newly admitted stepping stone / champion.
        if accepted
            && let Some(bidx) = program.branch_index
            && let Some(wt_path) = self
                .dream_engine
                .branch_grid()
                .get(bidx)
                .and_then(|s| s.worktree_path.clone())
            && wt_path.is_dir()
            && let Err(err) = write_program_files_to_dir(
                &wt_path,
                program,
                self.config.initial_program.as_deref(),
            )
        {
            tracing::warn!(error = %err, branch = bidx, "failed syncing accepted program into branch worktree");
        }
        (git_oid, promoted)
    }

    pub(super) async fn commit_evaluated(
        &mut self,
        proposal: Proposal,
        pre_gate: PreGateVerdict,
        sandbox: Option<SandboxHandle>,
        report: EvalReport,
    ) -> Result<CommitResult> {
        let (res, _) = self
            .commit_evaluated_with_settlement(proposal, pre_gate, sandbox, report, None)
            .await?;
        Ok(res)
    }

    pub(crate) async fn commit_evaluated_with_settlement(
        &mut self,
        mut proposal: Proposal,
        pre_gate: PreGateVerdict,
        sandbox: Option<SandboxHandle>,
        mut report: EvalReport,
        settlement_builder: Option<SettlementBuilder>,
    ) -> Result<(CommitResult, BundleCommitReceipt)> {
        if self.hard_stops.halted {
            if let Some(ref tid) = proposal.ticket_id {
                self.release_ticket(tid, false);
            }
            if let (Some(ws), Some(handle)) = (&self.workspace, sandbox.as_ref())
                && let Err(err) = ws.cleanup(handle).await
            {
                tracing::warn!(error = %err, sandbox = %handle.id, "failed cleaning up sandbox for post-halt commit");
            }
            return Err(self
                .precheck_hard_stops()
                .err()
                .unwrap_or_else(|| BrachisError::InvalidState("run halted".to_owned())));
        }
        let bound_supernet_op = proposal
            .ticket_id
            .as_deref()
            .and_then(|tid| self.active_tickets.get(tid))
            .and_then(|t| t.supernet_operator);
        let bound_supernet_slot = proposal
            .ticket_id
            .as_deref()
            .and_then(|tid| self.active_tickets.get(tid))
            .and_then(|t| t.supernet_slot)
            .or(proposal.branch_index);
        let bound_supernet_context = proposal
            .ticket_id
            .as_deref()
            .and_then(|tid| self.active_tickets.get(tid))
            .and_then(|t| t.supernet_context.clone());
        self.bind_proposal_ticket(&mut proposal);
        let next_iter = self.progress.iteration + 1;

        if self.config.evaluator.enable_profiler
            && !matches!(pre_gate, PreGateVerdict::Reject { .. })
        {
            self.attach_profiler_hotspots(&mut report, sandbox.as_ref());
        }

        let is_pregate_rejected = matches!(pre_gate, PreGateVerdict::Reject { .. });
        let active_branch_dir = proposal
            .branch_index
            .and_then(|bidx| self.dream_engine.branch_grid().get(bidx))
            .and_then(|s| s.direction_id.clone());
        if proposal.paradigm.is_none()
            && let Some(ref dir) = active_branch_dir
        {
            proposal.paradigm = Some(dir.clone());
        }
        let parent_prog_ref = proposal.parent_id.and_then(|id| self.archive.get(id));
        let parent_score = parent_prog_ref.and_then(program_primary_score);
        let parent_novelty_text = parent_prog_ref.map(|p| {
            canonical_candidate_text(&p.code, &p.candidate_files, p.entrypoint_path.as_deref())
        });
        let ref_prog_cloned = parent_prog_ref.or_else(|| self.best_program()).cloned();
        let prev_best = self.progress.best_score;
        let (mut program, meta) = self.build_program_from_proposal(proposal, &report, next_iter);
        if is_pregate_rejected {
            program
                .metadata
                .insert("pregate_rejected".to_owned(), serde_json::Value::Bool(true));
        }

        // Verify runtime execution manifest BEFORE any derived state updates (`Section 3.1–3.2`, `E02`, `E03`).
        let (manifest_mismatch_reason, verified_exec_hash) =
            verify_proposal_runtime_manifest(&program, &report, is_pregate_rejected);
        if let Some((mismatch_msg, exp_h, act_h)) = manifest_mismatch_reason {
            program.acceptance = AcceptanceState::Rejected;
            program.metadata.insert(
                "manifest_quarantined".to_owned(),
                serde_json::Value::Bool(true),
            );
            program.metadata.insert(
                "expected_execution_hash".to_owned(),
                serde_json::Value::String(exp_h),
            );
            program.metadata.insert(
                "actual_execution_hash".to_owned(),
                serde_json::Value::String(act_h),
            );
            report.status = EvalStatus::Rejected;
            report.error_message = Some(mismatch_msg.clone());
            program.eval_report = Some(report.clone());
            if let (Some(ws), Some(handle)) = (&self.workspace, sandbox.as_ref())
                && let Err(err) = ws.cleanup(handle).await
            {
                tracing::warn!(error = %err, sandbox = %handle.id, "failed cleaning up quarantined sandbox");
            }
            let cost = meta
                .cost_usd
                .or(report.measurements.cost_usd)
                .unwrap_or(0.0);
            if cost > 0.0 {
                self.progress.total_cost_usd += cost;
                self.hard_stops.total_usd =
                    self.hard_stops.total_usd.max(self.progress.total_cost_usd);
            }
            if meta.tokens_used > 0 {
                self.hard_stops.total_tokens = self
                    .hard_stops
                    .total_tokens
                    .saturating_add(meta.tokens_used);
            }
            let run_update = self.to_run_record(self.effective_run_status().await);
            let reject_decision = GateDecision::Reject {
                reason: mismatch_msg,
                hard_stop: false,
            };
            let reject_layers = AcceptanceLayers::default();
            let island_role = AdaptiveArchController::island_role(
                program.island_id,
                self.archive.num_islands().max(1),
                self.config.adaptive_arch.role_specialized_islands,
            );
            let quarantine_res = CommitResult {
                candidate_id: program.id,
                pre_gate,
                report: report.clone(),
                decision: reject_decision.clone(),
                acceptance: reject_layers.clone(),
                admit: None,
                git_oid: None,
                promoted: false,
                migrations: Vec::new(),
                progress: self.progress.clone(),
                active_regime: self.adaptive_arch.active_regime,
                island_role,
                saturation_status: self.adaptive_arch.saturation.clone(),
                pes_summary: None,
                attribution: None,
                final_sim: None,
                roi_ms_per_usd: None,
                pregate_retries_remaining: None,
            };
            let mut quarantine_bundle = CandidateCommitBundle::minimal(
                self.run_id.clone(),
                program.clone(),
                Some(report.clone()),
                None,
                Some(run_update),
            );
            quarantine_bundle.ledger_settlement = settlement_builder.map(|build| {
                build(
                    &program,
                    &report,
                    &reject_decision,
                    &reject_layers,
                    &quarantine_res,
                )
            });
            let bundle_receipt = match self
                .persistence
                .commit_bundle_detailed(quarantine_bundle)
                .await
            {
                Ok(rec) => rec,
                Err(err) => {
                    if let Err(reload_err) = self.reload_from_committed_db().await {
                        tracing::warn!(error = %reload_err, "failed rehydrating governor after quarantine commit error");
                    }
                    return Err(err);
                }
            };
            self.hard_stops.save(&self.run_dir())?;
            if let Ok(stamp) = Self::query_db_stamp(&self.persistence, &self.run_id).await {
                self.loaded_db_stamp = stamp;
            }
            return Ok((quarantine_res, bundle_receipt));
        }

        let is_artifact_retest = verified_exec_hash.as_ref().is_some_and(|eh| {
            self.verified_execution_hashes
                .get(eh)
                .is_some_and(|&prior_id| prior_id != program.id)
        });
        if is_artifact_retest {
            program.metadata.insert(
                "is_artifact_retest".to_owned(),
                serde_json::Value::Bool(true),
            );
        }
        if let Some(ref eh) = verified_exec_hash {
            program.metadata.insert(
                "verified_execution_hash".to_owned(),
                serde_json::Value::String(eh.clone()),
            );
        }

        // Keep Pareto relative margin aligned with live configuration before preview/admission.
        if let Some(p) = self.archive.pareto_mut() {
            p.set_rel_margin(self.config.dream.pareto_rel_margin);
        }

        // Non-mutating Layer 1/2/3 decision BEFORE mutating live archive views so rejected
        // or failed candidates never pollute MAP-Elites, Pareto frontiers, or island pools.
        let validity = evaluate_measurement_validity(&report, true, self.null_ablation_max_delta);
        let preview =
            if matches!(validity, MeasurementValidity::Valid { .. }) && !is_artifact_retest {
                Some(self.archive.preview_admission_with_options(
                    &program,
                    ref_prog_cloned.as_ref(),
                    Some(self.config.dream.pareto_rel_margin),
                )?)
            } else {
                None
            };

        let prev_best_id = self.progress.best_candidate_id;
        let (mut decision, mut acceptance, hard_stop_reject) = self
            .evaluate_three_layer_acceptance(
                &mut program,
                &mut report,
                parent_score,
                preview,
                prev_best,
            );
        // AHE 2-Bit prediction verification: block silent promotion on AccidentalNoiseWin.
        let attribution = meta.change_manifest.as_ref().map(|manifest| {
            let base_rep = self
                .progress
                .best_candidate_id
                .and_then(|cid| self.archive.get(cid))
                .and_then(|p| p.eval_report.as_ref());
            let score_improved = acceptance.champion_promoted
                || report
                    .primary_score
                    .zip(prev_best)
                    .is_some_and(|(s, b)| s > b);
            super::attribution::verify_change_manifest(manifest, base_rep, &report, score_improved)
        });
        let unobservable_block = self.config.metrology.enforce_change_manifest
            && matches!(
                attribution.as_ref().map(|a| a.outcome),
                Some(super::attribution::AttributionOutcome::UnobservablePrediction)
            );
        if let Some(ref attr) = attribution
            && (attr.outcome == super::attribution::AttributionOutcome::AccidentalNoiseWin
                || unobservable_block)
            && acceptance.champion_promoted
        {
            acceptance.champion_promoted = false;
            let block_reason = if unobservable_block {
                format!(
                    "{}; declare a predicted_metric emitted by the evaluator before champion promotion",
                    attr.reason
                )
            } else {
                attr.reason.clone()
            };
            acceptance.promotion_reason = Some(block_reason.clone());
            if unobservable_block && acceptance.stepping_stone_admitted {
                acceptance.stepping_stone_reason = Some(block_reason.clone());
            }
            program.acceptance = if acceptance.stepping_stone_admitted {
                AcceptanceState::SteppingStone
            } else {
                AcceptanceState::Rejected
            };
            decision = GateDecision::Defer {
                reason: block_reason,
                next_tier: EvalTier::Holdout,
            };
        }
        if is_artifact_retest && acceptance.valid_measurement {
            // Same runtime artifact retest (`Section 3.1`, `E03`): record noise observation without
            // minting a new Champion, structural novelty credit, or algorithmic win label.
            acceptance.champion_promoted = false;
            acceptance.stepping_stone_admitted = false;
            acceptance.promotion_reason = None;
            acceptance.stepping_stone_reason =
                Some("artifact_retest_recorded_for_noise_estimation".to_owned());
            program.acceptance = AcceptanceState::Rejected;
            decision = GateDecision::Reject {
                reason: "artifact_retest: identical execution_hash already evaluated; recorded as replicate noise observation without structural credit".to_owned(),
                hard_stop: false,
            };
        }
        // Finalize promotion accounting (online FDR / ledger hooks) after attribution & retest gates.
        self.finalize_promotion_accounting(&mut report, acceptance.champion_promoted);
        // Check baseline anchor drift before freezing `program.eval_report` so `"drift_recalibrated"` persists.
        let mut drift_recalibrated = false;
        if acceptance.valid_measurement {
            let candidate_samples: &[f64] = [
                "net_cpu_us",
                "cpu_us",
                "runtime_ms",
                "solve_ms",
                "wall_time_ms",
                "paired_candidate_samples",
                "samples",
            ]
            .iter()
            .find_map(|k| {
                report
                    .measurements
                    .sample_stats
                    .get(*k)
                    .map(|s| s.samples.as_slice())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or(&[]);
            let current_best_id = if acceptance.champion_promoted {
                Some(program.id)
            } else {
                prev_best_id
            };
            let is_time_metric =
                super::supernet_ops::has_time_dimensioned_metric(&report.measurements);
            if self.check_baseline_drift_on_commit_for_champion(
                super::supernet_ops::DriftAnchorCheck {
                    paired_baseline_samples: &report.measurements.paired_baseline_samples,
                    candidate_samples,
                    prev_best_id,
                    champion_promoted: acceptance.champion_promoted,
                    current_best_id,
                    is_time_metric,
                },
            ) {
                drift_recalibrated = true;
                report
                    .measurements
                    .scalar_scores
                    .insert("drift_recalibrated".to_owned(), 1.0);
            }
        }
        program.eval_report = Some(report.clone());
        if self.profile.enable_yardstick
            && acceptance.valid_measurement
            && is_champion_eligible_tier(report.tier)
            && let (Some(proxy), Some(truth)) = (
                report
                    .measurements
                    .scalar_scores
                    .get("proxy_score")
                    .copied()
                    .or(report.measurements.proxy_stage_score),
                report.primary_score,
            )
            && proxy.is_finite()
            && truth.is_finite()
            && let Some(fidelity) = self
                .yardstick
                .record_pair(FAST_PROXY_YARDSTICK, proxy, truth)
        {
            tracing::debug!(
                tau = fidelity.rank_correlation,
                reliable = fidelity.is_reliable,
                "yardstick fidelity updated"
            );
        }
        let hard_stop_reason = hard_stop_reject.then(|| match &decision {
            GateDecision::Reject { reason, .. } => reason.clone(),
            _ => "hard stop triggered by acceptance gate".to_owned(),
        });
        let accepted =
            matches!(decision, GateDecision::Accept { .. }) || acceptance.stepping_stone_admitted;
        let champion_promoted = acceptance.champion_promoted;
        program.eval_report = Some(report.clone());

        let (git_oid, promoted) = self
            .commit_git_snapshot(
                &mut program,
                &report,
                sandbox.as_ref(),
                GitCommitContext {
                    next_iter,
                    rationale: meta.rationale.as_deref(),
                    accepted,
                    champion_promoted,
                },
            )
            .await;

        let admit_detail = if accepted {
            if let Some(ref eh) = verified_exec_hash {
                self.verified_execution_hashes
                    .entry(eh.clone())
                    .or_insert(program.id);
            }
            let novelty_text = canonical_candidate_text(
                &program.code,
                &program.candidate_files,
                program.entrypoint_path.as_deref(),
            );
            let hunk_sig = parent_novelty_text
                .as_deref()
                .map(|pt| changed_hunk_signature(pt, &novelty_text, &program.language))
                .unwrap_or_default();
            self.novelty_index
                .insert_with_hunk(program.id, &novelty_text, hunk_sig);
            self.selector.set_seed_candidate_id(program.id);
            Some(self.archive.admit_detailed(program.clone())?)
        } else {
            if !is_pregate_rejected && !is_artifact_retest {
                let novelty_text = canonical_candidate_text(
                    &program.code,
                    &program.candidate_files,
                    program.entrypoint_path.as_deref(),
                );
                self.novelty_index.insert_exact(&novelty_text);
            }
            None
        };
        if !is_pregate_rejected && !is_artifact_retest {
            self.trace_history.push(slim_program_for_trace(&program));
        }
        // Increment parent offspring_count in memory + atomic SQLite bundle.
        let parent_offspring_increment = (!is_pregate_rejected && !is_artifact_retest)
            .then_some(program.parent_id)
            .flatten()
            .filter(|&pid| self.archive.increment_offspring_count(pid));

        let cost = meta
            .cost_usd
            .or(report.measurements.cost_usd)
            .unwrap_or(0.0);
        let saved_stagnation = self.progress.stagnation_steps;
        let saved_hard_stagnation = self.hard_stops.stagnation_steps;
        self.update_progress_and_hard_stops(
            &program,
            &report,
            ProgressUpdateContext {
                valid_measurement: acceptance.valid_measurement,
                accepted,
                champion_promoted,
                hard_stop_reason,
                cost,
                tokens_used: meta.tokens_used,
                next_iter,
            },
        );
        if is_pregate_rejected || is_artifact_retest {
            // PreGate rejections and same-artifact retests must NEVER advance algorithmic stagnation (`E01`, `E03`, `Section 6.1`).
            self.progress.stagnation_steps = saved_stagnation;
            self.hard_stops.stagnation_steps = saved_hard_stagnation;
        }
        // Keep archive best_program_id authoritative with champion progress after admit_detailed.
        self.archive
            .set_best_program_id(self.progress.best_candidate_id);

        // Update failure buffer for TaskTicket::recent_failures.
        if !accepted {
            let delta = report
                .primary_score
                .zip(parent_score.or(prev_best))
                .map(|(s, r)| s - r);
            self.recent_failures.insert(
                0,
                FailedAttemptSummary {
                    candidate_id: program.id,
                    iteration: next_iter,
                    status: if report.status == EvalStatus::Passed {
                        EvalStatus::Rejected
                    } else {
                        report.status
                    },
                    score: report.primary_score,
                    score_delta: delta,
                    paradigm: program.paradigm.clone(),
                    rationale: meta.rationale.clone(),
                    error_excerpt: report.error_message.clone().or_else(|| match &decision {
                        GateDecision::Reject { reason, .. }
                        | GateDecision::Defer { reason, .. }
                        | GateDecision::Rollback { reason, .. } => Some(reason.clone()),
                        GateDecision::Accept { .. } => None,
                    }),
                },
            );
            self.recent_failures.truncate(MAX_RECENT_FAILURES);
        }

        // Layer 1 feeds bandits cleanly: valid measurements NEVER go to update_failed,
        // and PreGate rejections / same-artifact retests do not distort bandit rewards (`E01`, `E03`).
        if !is_pregate_rejected && !is_artifact_retest {
            self.scheduler.update(
                &program.island_id,
                &ArmOutcome {
                    reward: report.primary_score.unwrap_or(0.0),
                    success: acceptance.valid_measurement,
                    parent_baseline: parent_score.or(self.progress.baseline_score),
                    cost,
                    latency_ms: report.duration_ms,
                    iteration: next_iter,
                    metadata: BTreeMap::new(),
                },
            );
        }
        if self.profile.enable_adaevolve
            && acceptance.valid_measurement
            && let Some(score) = report.primary_score.filter(|s| s.is_finite())
        {
            // Preserve local stepping-stone signal (`<= champion`) while capping unpromoted
            // candidates (e.g. Fast-tier spikes) so `adaevolve.global_best_score()` stays
            // strictly locked to verified Champions.
            let ada_score = if champion_promoted {
                score
            } else {
                self.progress
                    .best_score
                    .map_or(score, |best| score.min(best))
            };
            self.adaevolve
                .record_evaluation(program.island_id, ada_score);
            // Upsert candidate into zero-grid DNS archive with behavioral signature.
            let mut bdims = vec![
                program.metrics.get("code_bytes").copied().unwrap_or(0.0),
                estimate_bitwise_density(&program.code),
                report.measurements.compile_tax_ms.unwrap_or(0.0),
                report.measurements.runtime_ms.unwrap_or(0.0),
            ];
            for &v in report.measurements.per_instance_cost_ms.values().take(4) {
                if v.is_finite() {
                    bdims.push(v);
                }
            }
            if let Ok(bv) = crate::archive::BehaviorVector::new(bdims) {
                self.dns_archive.upsert(crate::archive::DnsEntry {
                    id: program.id,
                    fitness: score,
                    behavior: bv,
                    lineage_tag: program.paradigm.clone(),
                });
            }
            if self.adaevolve.should_spawn_island()
                && self.archive.num_islands() < self.archive.islands().max_islands()
            {
                let seeds = self.dns_archive.select_fission_seeds(3, &[]);
                let new_id = self.archive.spawn_island_seeded(next_iter, &seeds);
                self.adaevolve.record_spawn();
                let _added = self.adaevolve.add_island();
                while self.adaevolve.island_count() < self.archive.num_islands() {
                    let _extra = self.adaevolve.add_island();
                }
                self.scheduler
                    .add_arm(new_id, format!("island-{}", new_id.index()));
            }
        }
        if self.profile.enable_window_monitor
            && let Some(best) = self.progress.best_score
        {
            self.window_monitor.record(best);
        }

        // Paradigm scheduler + phase breakdown + Dream-RSI catalog & branch grid updates.
        // PreGate-rejected proposals never executed an evaluation and must NOT reset pivot cadence.
        let has_breakdown = !report.measurements.phase_breakdown_ms.is_empty();
        if !matches!(pre_gate, PreGateVerdict::Reject { .. })
            && acceptance.valid_measurement
            && report.status != EvalStatus::Rejected
        {
            self.paradigm_scheduler.observe_eval(
                meta.search_mode,
                prev_best,
                report.primary_score,
                accepted,
                has_breakdown,
            );
        }
        if meta.search_mode == Some(SearchMode::MergeSpecialists) {
            let pair_ids = match (program.parent_id, program.secondary_parent_ids.first()) {
                (Some(pid), Some(&sec_id)) => Some((pid, sec_id)),
                _ => self
                    .find_specialist_pair()
                    .map(|p| (p.primary_id, p.secondary_id)),
            };
            if let Some((pid, sec_id)) = pair_ids {
                self.paradigm_scheduler.mark_pair_attempted(pid, sec_id);
                if accepted {
                    self.paradigm_scheduler.mark_pair_merged(pid, sec_id);
                }
            }
        }
        if has_breakdown
            && (champion_promoted || (accepted && self.active_phase_breakdown_ms.is_empty()))
        {
            self.active_phase_breakdown_ms = report.measurements.phase_breakdown_ms.clone();
            self.active_compile_tax_ms = report.measurements.compile_tax_ms;
        }
        if !is_pregate_rejected && let Some(bidx) = program.branch_index {
            self.dream_engine.branch_grid_mut().record_branch_eval(
                bidx,
                program.id,
                report.primary_score,
                accepted,
                champion_promoted,
                git_oid.clone(),
            );
        }
        let mut target_directions = Vec::<String>::new();
        if let Some(ref dir_name) = program.paradigm {
            target_directions.push(dir_name.clone());
        }
        if let Some(ref branch_dir) = active_branch_dir {
            let norm_branch = normalize_direction_id(branch_dir);
            if !target_directions
                .iter()
                .any(|d| normalize_direction_id(d) == norm_branch)
            {
                target_directions.push(branch_dir.clone());
            }
        }
        let valid_score = acceptance
            .valid_measurement
            .then_some(report.primary_score)
            .flatten()
            .filter(|s| s.is_finite());
        let improved_parent = parent_score.zip(valid_score).is_some_and(|(ps, s)| s > ps);
        let outcome_class = if is_pregate_rejected {
            OutcomeClass::PreGateRejected
        } else {
            OutcomeClass::classify(
                acceptance.valid_measurement,
                report.error_message.as_deref(),
                champion_promoted || improved_parent,
            )
        };
        if !is_pregate_rejected && !is_artifact_retest && !target_directions.is_empty() {
            let branch_idx = program
                .branch_index
                .unwrap_or_else(|| program.island_id.index());
            let step = self
                .dream_engine
                .branch_grid()
                .get(branch_idx)
                .map_or(next_iter as usize, |s| s.refine_step);
            for dir_name in target_directions {
                self.dream_engine
                    .catalog_mut()
                    .record_attempt(&DirectionAttempt {
                        attempt_id: program.id.to_string(),
                        direction_id: dir_name.clone(),
                        mechanism: meta.rationale.clone().unwrap_or(dir_name),
                        branch: branch_idx,
                        step,
                        outcome_class,
                        score: valid_score,
                        improved_over_parent: improved_parent,
                        improved_over_best: champion_promoted,
                        evidence: report.error_message.clone().unwrap_or_default(),
                    });
            }
        }
        let live_branch = program
            .branch_index
            .unwrap_or_else(|| program.island_id.index());
        let live_attempt = self
            .dream_engine
            .live_env()
            .trace()
            .nodes
            .iter()
            .filter(|n| n.branch == live_branch)
            .count();
        let live_parent =
            (live_attempt > 0).then(|| format!("b{live_branch}_a{}", live_attempt - 1));
        let live_passed = acceptance.valid_measurement;
        let live_score = if live_passed {
            report
                .primary_score
                .filter(|s| s.is_finite())
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let live_outcome = outcome_class;
        if !is_artifact_retest {
            self.dream_engine.record_live_evaluation(TraceNode {
                id: format!("b{live_branch}_a{live_attempt}"),
                branch: live_branch,
                seq: self.trace_history.len().saturating_sub(1),
                attempt: live_attempt,
                parent_id: live_parent,
                score: live_score,
                valid: live_passed && !is_pregate_rejected,
                evaluated: !is_pregate_rejected,
                outcome_class: live_outcome,
                direction_id: program.paradigm.clone(),
                mechanism: meta.rationale.clone().unwrap_or_default(),
                tags: Vec::new(),
                cost_usd: cost,
            });
        }

        let trace_cadence =
            (self.config.dream.branch_width * self.config.dream.refine_steps.max(1)).max(4) as u64;
        if self.config.dream.enable_dream_replay
            && self
                .progress
                .total_evaluations
                .is_multiple_of(trace_cadence)
            && self.trace_history.len() >= 2
        {
            let base = self.progress.baseline_score.unwrap_or(0.0);
            let mirror_shared = self.config.dream.shared_pool_enabled();
            if let Err(err) = self.dream_engine.archive_cycle_trace(
                self.run_id.as_str(),
                base,
                &self.trace_history,
                mirror_shared,
            ) {
                tracing::warn!(error = %err, "failed archiving Dream-RSI cycle trace");
            }
        }

        // Observe in selector (updates MCTS tree using typed mcts_node_id).
        let mut prompt_context = BTreeMap::new();
        if let Some(nid) = meta.mcts_node_id {
            prompt_context.insert("mcts_node_id".to_owned(), serde_json::json!(nid));
        }
        if let Some(th) = meta.thought.or_else(|| {
            program
                .metadata
                .get("thought")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        }) {
            prompt_context.insert("thought".to_owned(), serde_json::Value::String(th));
        }
        self.selector.observe(
            &SelectionPlan {
                island_id: program.island_id,
                parent_id: program.parent_id,
                inspirations: Vec::new(),
                secondary_parents: program.secondary_parent_ids.clone(),
                variation_op: meta.variation_op,
                prompt_context,
                tpe_trial: meta.tpe_trial,
                strategy_id: Some(self.strategy.id.clone()),
                mcts_node_id: meta.mcts_node_id,
                branch_index: program.branch_index,
                heterogeneous_genesis: false,
                operator_weights: BTreeMap::new(),
            },
            &report,
        );

        // Update adaptive Boltzmann lineage weight & adaptive architecture router + PES summary.
        let lineage_weight = if acceptance.valid_measurement
            && let Some(score) = report.primary_score.filter(|s| s.is_finite())
        {
            self.selector.boltzmann_state_mut().update_lineage_weight(
                program.id,
                program.parent_id,
                score,
                parent_score.or(prev_best),
                next_iter,
                self.config.max_iterations,
            )
        } else {
            self.selector.boltzmann_state().lineage_weight(program.id)
        };

        let rel_champion_gain = match (champion_promoted, report.primary_score, prev_best) {
            (true, Some(sc), Some(pb)) if sc.is_finite() && pb.is_finite() => {
                (sc - pb) / pb.abs().max(1.0)
            }
            _ => 0.0,
        };
        let valid_total = self
            .trace_history
            .iter()
            .filter(|p| {
                !p.migrant
                    && p.eval_report
                        .as_ref()
                        .is_some_and(|r| r.status == EvalStatus::Passed)
            })
            .count() as u64;
        // Update Final-regime simulation when configured and timing metrics are available.
        let final_sim = self
            .config
            .metrology
            .final_regime
            .as_ref()
            .and_then(|spec| {
                let rt_ms = report.measurements.runtime_ms.filter(|v| *v > 0.0)?;
                let compile_ms = report
                    .measurements
                    .compile_tax_ms
                    .or(self.active_compile_tax_ms)
                    .unwrap_or(rt_ms * 0.25)
                    .min(rt_ms);
                let n_inst = spec.dev_instances_per_file.max(1) as f64;
                let solve_per_inst = ((rt_ms - compile_ms).max(0.0)) / n_inst;
                let code_bytes = program
                    .metrics
                    .get("code_bytes")
                    .copied()
                    .unwrap_or(program.code.len() as f64) as usize;
                Some(crate::eval::simulate_final_regime(
                    spec,
                    crate::eval::DecomposedTiming {
                        compile_load_ms_per_proc: compile_ms,
                        solve_ms_per_instance: solve_per_inst,
                        source_bytes: code_bytes,
                    },
                    self.config.metrology.rival_steady_ms,
                    self.config.metrology.rival_submitted_earlier,
                ))
            });
        let prev_final_sim = self.last_final_sim.clone();
        if let Some(ref sim) = final_sim
            && (champion_promoted || self.last_final_sim.is_none())
        {
            self.last_final_sim = Some(sim.clone());
        }
        let gap_ratio_eta = self
            .task_profile
            .as_ref()
            .and_then(|tp| tp.gap_ratio_eta)
            .or_else(|| {
                super::supernet::compute_gap_ratio_eta(
                    self.last_final_sim.as_ref().map(|s| s.est_cloud_dev_ms),
                    self.config.metrology.rival_steady_ms,
                )
            });
        let roi_ms_per_usd = match (final_sim.as_ref(), prev_final_sim.as_ref(), meta.cost_usd) {
            (Some(cur), Some(base), cost_opt) if champion_promoted => {
                super::attribution::compute_roi_ms_per_usd(
                    base.est_cloud_final_ms - cur.est_cloud_final_ms,
                    cost_opt.or(report.measurements.cost_usd),
                )
            }
            _ => None,
        };
        self.adaptive_arch
            .update_saturation(super::adaptive_arch::SaturationUpdateInput {
                valid_measurement: acceptance.valid_measurement,
                champion_promoted,
                pregate_rejected: is_pregate_rejected,
                rel_champion_gain,
                total_evaluations: self.progress.total_evaluations,
                valid_total,
                patience: self
                    .config
                    .early_stopping_patience
                    .unwrap_or(self.config.adaptive_arch.saturation_patience),
                gap_ratio_eta,
                final_win_prob: self.last_final_sim.as_ref().and_then(|s| s.final_win_prob),
                marginal_eval_cost_usd: cost,
                rival_submitted_earlier: self.config.metrology.rival_submitted_earlier,
            });

        let portfolio_specialists_sync = if acceptance.valid_measurement && !is_artifact_retest {
            self.record_portfolio_member_if_gained(&program, &report, champion_promoted)
        } else {
            None
        };

        // Keep `active_phase_breakdown_ms` current when a valid champion reports live phase timings.
        if acceptance.valid_measurement
            && !report.measurements.phase_breakdown_ms.is_empty()
            && (champion_promoted || self.active_phase_breakdown_ms.is_empty())
        {
            self.active_phase_breakdown_ms = report.measurements.phase_breakdown_ms.clone();
            if report.measurements.compile_tax_ms.is_some() {
                self.active_compile_tax_ms = report.measurements.compile_tax_ms;
            }
        }
        // Reconcile adaptive problem-regime controller from fresh telemetry & switch strategy if needed.
        let (phase_src, compile_src) =
            if acceptance.valid_measurement && !report.measurements.phase_breakdown_ms.is_empty() {
                (
                    &report.measurements.phase_breakdown_ms,
                    report.measurements.compile_tax_ms,
                )
            } else {
                (&self.active_phase_breakdown_ms, self.active_compile_tax_ms)
            };
        let (_, live_compile_tax_pct) =
            crate::selection::compute_amdahl_attribution(phase_src, compile_src);
        let eval_summary = self.portfolio.evaluate();
        let inst_costs = crate::governor::collect_instance_costs(&report).unwrap_or_default();
        let bitwise_density = estimate_bitwise_density(&program.code);
        // Count valid parameter observations within the recent rolling window sharing compatible
        // parameter keys (`Section 6.1`, `E16`) instead of collapsing `auto_tpe_id.is_some()` to 0/1.
        let active_param_keys: Option<Vec<&String>> = program
            .tpe_params
            .as_ref()
            .filter(|m| !m.is_empty())
            .map(|m| m.keys().collect());
        let window_floor = next_iter.saturating_sub(12);
        let window_valid_param_trials = self
            .archive
            .all_programs()
            .filter(|p| {
                !p.migrant
                    && p.iteration_found >= window_floor
                    && p.eval_report
                        .as_ref()
                        .is_some_and(|r| r.status == EvalStatus::Passed)
                    && (p.tpe_params.as_ref().is_some_and(|tp| {
                        !tp.is_empty()
                            && active_param_keys
                                .as_ref()
                                .is_none_or(|ak| &tp.keys().collect::<Vec<_>>() == ak)
                    }) || p.metadata.contains_key("tpe_trial_id"))
            })
            .count()
            + usize::from(
                !accepted
                    && acceptance.valid_measurement
                    && (meta.auto_tpe_id.is_some()
                        || program.tpe_params.as_ref().is_some_and(|m| !m.is_empty())),
            );

        let regime_signals = RegimeSignals {
            iteration: next_iter,
            compile_tax_pct: live_compile_tax_pct,
            per_instance_count: eval_summary.instance_count.max(inst_costs.len()),
            vbs_gap_ratio: eval_summary.vbs_gap_ratio,
            instance_cost_cv: compute_instance_cost_cv(
                if !eval_summary.per_instance_vbs_ms.is_empty() {
                    &eval_summary.per_instance_vbs_ms
                } else {
                    &inst_costs
                },
            ),
            bitwise_op_density: bitwise_density,
            active_tpe_trials: window_valid_param_trials,
            stagnation_steps: self.progress.stagnation_steps,
        };
        if let Some(transition) = self.adaptive_arch.reconcile(&regime_signals) {
            // Only auto-switch parent strategy in Adaptive mode when no custom Rhai/explicit strategy overrides it.
            if self.config.preset == crate::config::Preset::Adaptive
                && self.strategy.rhai_script.is_none()
                && self.config.database.parent_strategy.is_none()
            {
                self.selector
                    .set_strategy(transition.to_regime.recommended_parent_strategy());
            }
        }

        let island_role = AdaptiveArchController::island_role(
            program.island_id,
            self.archive.num_islands().max(1),
            self.config.adaptive_arch.role_specialized_islands,
        );
        let pes_summary = self.build_pes_summary(&PesSummaryContext {
            program: &program,
            report: &report,
            parent_score,
            prev_best,
            is_pregate_rejected,
            accepted,
            champion_promoted,
            lineage_weight,
            island_role,
            compile_tax_pct: live_compile_tax_pct,
            next_iter,
        });
        self.adaptive_arch.last_pes_summary = Some(pes_summary.clone());

        let executed_supernet_op = program
            .metadata
            .get("executed_supernet_operator")
            .and_then(|v| serde_json::from_value::<crate::supernet::OperatorNode>(v.clone()).ok());
        let supernet_op_used = executed_supernet_op.or(bound_supernet_op);
        let supernet_slot_used = bound_supernet_slot
            .or(program.branch_index)
            .unwrap_or(program.island_id.index());
        let supernet_novel_niche = preview.is_some_and(|d| {
            d.map_elites_accepted || d.pareto_entered || d.pareto_instance_entered
        });
        let domain_runtime_ms = extract_domain_steady_ms(&report);
        self.update_true_supernet_on_commit(super::supernet_ops::SupernetCommitUpdate {
            slot: supernet_slot_used,
            parent_id: program.parent_id,
            child_id: program.id,
            op_used: supernet_op_used,
            supernet_context: bound_supernet_context,
            paradigm_label: program
                .paradigm
                .as_deref()
                .unwrap_or(self.adaptive_arch.active_regime.as_str()),
            compile_tax_pct: live_compile_tax_pct.unwrap_or(0.0),
            bitwise_density,
            accepted,
            champion_promoted,
            improved_parent,
            novel_niche: supernet_novel_niche,
            valid_measurement: acceptance.valid_measurement,
            rel_gain: rel_champion_gain,
            cost_usd: cost,
            runtime_ms: domain_runtime_ms,
            pregate_rejected: is_pregate_rejected,
        });

        // Apply scheduled migrations AND adaptive urgency/divergence migrations when needed.
        let mut migrations = self.archive.plan_migrations(next_iter);
        if migrations.is_empty() {
            let island_bests: Vec<Option<f64>> = self
                .archive
                .populations()
                .iter()
                .map(|p| p.best_score)
                .collect();
            let urgency_trigger = self
                .window_monitor
                .is_stagnating()
                .then_some("stagnation_urgency");
            if let Some(reason) = self
                .adaptive_arch
                .should_trigger_urgent_migration(
                    next_iter,
                    self.archive.num_islands(),
                    &island_bests,
                    self.config.adaptive_arch.urgent_migration_cooldown,
                )
                .or(urgency_trigger)
            {
                migrations = self.archive.plan_migrations_urgent(next_iter, reason);
                if !migrations.is_empty() {
                    self.adaptive_arch.record_urgent_migration(next_iter);
                }
            }
        }
        let migrated_programs: Vec<PersistedMigrant> = if !migrations.is_empty() {
            let now = Utc::now();
            let created = self.archive.apply_migrations_returning(&migrations)?;
            if self.profile.enable_adaevolve
                && let Some(champ) = self.progress.best_score
            {
                for (m_prog, _, _) in &created {
                    if let Some(m_score) = program_primary_score(m_prog) {
                        let _delta = self
                            .adaevolve
                            .receive_external_improvement(m_prog.island_id, m_score.min(champ));
                    }
                }
            }
            created
                .into_iter()
                .map(|(m_prog, cell_key, move_record)| {
                    let map_elite_cell = cell_key.and_then(|ck| {
                        Some(MapEliteCellRow {
                            run_id: self.run_id.clone(),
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
                .collect()
        } else {
            Vec::new()
        };

        // Resolve optional TPE trial update so it commits inside the SAME atomic transaction.
        // Never overwrite an already-settled search trial score on secondary/retest/holdout/final runs.
        let tpe_trial_update = if is_artifact_retest
            || matches!(
                report.effective_eval_tier(),
                EvalTier::Holdout | EvalTier::Final
            ) {
            None
        } else if let Some(tid) = meta.auto_tpe_id {
            let valid_tpe_score = acceptance
                .valid_measurement
                .then_some(report.primary_score)
                .flatten()
                .filter(|s| s.is_finite());
            self.persistence
                .list_tpe_trials(self.run_id.clone())
                .await?
                .into_iter()
                .find(|t| t.trial_id == tid)
                .filter(|trial| !(trial.state == EvalStatus::Passed && trial.score.is_some()))
                .map(|mut trial| {
                    trial.score = valid_tpe_score;
                    trial.state = if valid_tpe_score.is_some() {
                        report.status
                    } else if report.status == EvalStatus::Passed {
                        EvalStatus::Rejected
                    } else {
                        report.status
                    };
                    (trial, Some(program.id))
                })
        } else {
            None
        };

        self.progress.islands = self.archive.populations();
        let admit = admit_detail.map(|d| d.outcome);
        let map_cell = admit.as_ref().and_then(|a| {
            Some(MapEliteCellRow {
                run_id: self.run_id.clone(),
                island_id: program.island_id,
                cell_key: a.cell_key.clone()?,
                candidate_id: program.id,
                score: report.primary_score?,
                features: program.features.clone(),
                updated_at: Utc::now(),
            })
        });
        let run_update = self.to_run_record(self.effective_run_status().await);
        let islands = self.build_island_rows();
        let bandit_states = self.collect_persisted_states();
        let pareto_update = self.archive.pareto_frontier_rows(&self.run_id);
        let promoted_payload = promoted.then(|| {
            serde_json::json!({
                "candidate_id": program.id,
                "git_oid": git_oid,
                "score": report.primary_score,
            })
        });

        let verified_primitives_sync = self.maybe_extract_primitives_on_commit(accepted);
        let commit_res = CommitResult {
            candidate_id: program.id,
            pre_gate,
            report: report.clone(),
            decision: decision.clone(),
            acceptance: acceptance.clone(),
            admit,
            git_oid,
            promoted,
            migrations,
            progress: self.progress.clone(),
            active_regime: self.adaptive_arch.active_regime,
            island_role,
            saturation_status: self.adaptive_arch.saturation.clone(),
            pes_summary: Some(pes_summary),
            attribution,
            final_sim,
            roi_ms_per_usd,
            pregate_retries_remaining: None,
        };
        let is_external_settlement = settlement_builder.is_some();
        let ledger_settlement = settlement_builder
            .map(|build| build(&program, &report, &decision, &acceptance, &commit_res));

        let bundle_receipt = match self
            .persistence
            .commit_bundle_detailed(CandidateCommitBundle {
                run_id: self.run_id.clone(),
                program: program.clone(),
                measurement: Some(report.clone()),
                map_elite_cell: map_cell,
                run_update: Some(run_update),
                parent_offspring_increment,
                islands,
                bandit_states,
                pareto_update,
                tpe_trial_update,
                migrated_programs,
                promoted_payload,
                portfolio_specialists: Vec::new(),
                counterexamples: Vec::new(),
                verified_primitives: Vec::new(),
                synthesis_sync: SynthesisTableSync {
                    portfolio_specialists: portfolio_specialists_sync,
                    counterexamples: None,
                    verified_primitives: verified_primitives_sync,
                },
                cleared_sample_stats_candidate_id: drift_recalibrated
                    .then_some(prev_best_id)
                    .flatten(),
                ledger_settlement,
            })
            .await
        {
            Ok(rec) => rec,
            Err(err) => {
                if let Err(reload_err) = self.reload_from_committed_db().await {
                    tracing::warn!(error = %reload_err, "failed rehydrating governor after commit_bundle error");
                }
                return Err(err);
            }
        };

        if !is_external_settlement {
            let auto_usage_row = crate::storage::sqlite_ledger::UsageEventRow {
                run_id: self.run_id.clone(),
                usage_id: format!("auto_eval_{}", program.id),
                source: "auto_eval".to_owned(),
                candidate_id: Some(program.id),
                attempt_id: None,
                model: program
                    .metadata
                    .get("model")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned),
                input_tokens: None,
                output_tokens: None,
                total_tokens: (meta.tokens_used > 0).then_some(meta.tokens_used),
                actual_cost_usd: meta.cost_usd.filter(|c| c.is_finite() && *c > 0.0),
                list_cost_usd: report
                    .measurements
                    .cost_usd
                    .filter(|c| c.is_finite() && *c > 0.0),
                cost_basis: if meta.cost_usd.is_some_and(|c| c.is_finite() && c > 0.0) {
                    crate::storage::sqlite_ledger::CostBasis::Actual
                } else if report
                    .measurements
                    .cost_usd
                    .is_some_and(|c| c.is_finite() && c > 0.0)
                {
                    crate::storage::sqlite_ledger::CostBasis::Estimated
                } else {
                    crate::storage::sqlite_ledger::CostBasis::Unknown
                },
                missing_reason: if meta.cost_usd.is_none() && report.measurements.cost_usd.is_none()
                {
                    Some("unpriced_or_external_mcp_eval".to_owned())
                } else {
                    None
                },
                execution_ms: Some(report.duration_ms),
                credibility: "engine_auto".to_owned(),
                created_at: Utc::now(),
            };
            if let Err(err) = self
                .persistence
                .execute_tx(move |store, _| {
                    crate::storage::sqlite_ledger::record_usage_event_idempotent(
                        store.connection(),
                        &auto_usage_row,
                    )
                })
                .await
            {
                tracing::warn!(error = %err, candidate = %program.id, "auto usage_event recording failed");
            }
        }

        self.hard_stops.save(&self.run_dir())?;
        super::recovery::trim_trace_history(
            &mut self.trace_history,
            self.progress.best_candidate_id,
        );
        if self.config.checkpoint_interval > 0
            && next_iter.is_multiple_of(self.config.checkpoint_interval)
            && let Err(err) = self.persistence.checkpoint(self.run_id.clone()).await
        {
            tracing::warn!(error = %err, "periodic persistence checkpoint failed");
        }
        if let Ok(stamp) = Self::query_db_stamp(&self.persistence, &self.run_id).await {
            self.loaded_db_stamp = stamp;
        }
        Ok((commit_res, bundle_receipt))
    }

    fn build_pes_summary(&self, ctx: &PesSummaryContext<'_>) -> PesSummaryDto {
        let outcome_nature = if ctx.is_pregate_rejected {
            "pregate_blocked"
        } else if ctx.champion_promoted {
            "champion_breakthrough"
        } else if ctx.accepted {
            "stepping_stone_progress"
        } else if ctx.report.status == EvalStatus::Passed {
            "measurement_regression"
        } else {
            "eval_failure"
        }
        .to_owned();

        let ref_score = ctx.parent_score.or(ctx.prev_best);
        let causal_factor = if ctx.is_pregate_rejected {
            ctx.report
                .error_message
                .clone()
                .unwrap_or_else(|| "blocked by pre-gate".to_owned())
        } else if let (Some(sc), Some(rs)) = (ctx.report.primary_score, ref_score) {
            let rel_pct = 100.0 * (sc - rs) / rs.abs().max(1.0);
            if let Some(tax) = ctx.compile_tax_pct
                && tax >= 18.0
            {
                format!(
                    "score {rel_pct:+.2}% vs ref ({rs:.3} -> {sc:.3}); compile_tax={tax:.1}% dominant"
                )
            } else {
                format!("score {rel_pct:+.2}% vs ref ({rs:.3} -> {sc:.3})")
            }
        } else if let Some(ref err) = ctx.report.error_message {
            err.chars().take(120).collect()
        } else {
            format!("status={:?}", ctx.report.status)
        };

        let sibling_rank = ctx.program.parent_id.and_then(|pid| {
            let my_score = ctx.report.primary_score.filter(|s| s.is_finite())?;
            let mut better = 0usize;
            for p in self.trace_history.iter() {
                if p.parent_id == Some(pid)
                    && p.id != ctx.program.id
                    && let Some(ps) = program_primary_score(p)
                    && ps > my_score
                {
                    better += 1;
                }
            }
            Some(better + 1)
        });

        let recommended_next_action = match self.adaptive_arch.saturation.advice {
            SaturationAdvice::StopSaturated => "stop_and_export_champion",
            SaturationAdvice::SwitchRegime => "fuse_migrated_elites_or_switch_regime",
            SaturationAdvice::PivotParadigm => "pivot_orthogonal_island_branch",
            SaturationAdvice::Continue => {
                if ctx.champion_promoted {
                    match ctx.island_role {
                        IslandRole::ChampionRefinement => "refine_champion_or_tpe_on_branch",
                        IslandRole::OrthogonalExploration => "incubate_breakthrough_branch",
                        IslandRole::SynergisticFusion => "synthesize_portfolio_or_merge",
                    }
                } else if ctx.accepted {
                    "continue_branch_incubation"
                } else if ctx.is_pregate_rejected {
                    "mutate_distinct_hunk_or_orthogonal_branch"
                } else {
                    "inspect_residual_and_retry_orthogonal"
                }
            }
        }
        .to_owned();

        PesSummaryDto {
            iteration: ctx.next_iter,
            outcome_nature,
            causal_factor,
            sibling_rank,
            lineage_weight: (ctx.lineage_weight * 1000.0).round() / 1000.0,
            recommended_next_action,
        }
    }

    /// Executes Steps 4–8 (`PreGate -> Evaluate -> AcceptGate -> Commit -> MetaHooks`) for `proposal`.
    pub async fn evaluate_and_commit(
        &mut self,
        proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
    ) -> Result<CommitResult> {
        self.evaluate_and_commit_with_tier(proposal, pre_evaluated, None)
            .await
    }

    /// Executes Steps 4–8 using an explicit evaluation tier override when provided.
    /// Automatically escalates `EvalTier::Fast` candidates to `EvalTier::Full` when a live
    /// evaluator ran and the candidate beats the incumbent best or triggers periodic calibration.
    pub async fn evaluate_and_commit_with_tier(
        &mut self,
        mut proposal: Proposal,
        pre_evaluated: Option<EvalReport>,
        tier: Option<EvalTier>,
    ) -> Result<CommitResult> {
        let had_pre_eval = pre_evaluated.is_some();
        self.apply_ticket_fields(&mut proposal);
        let ticket_id = proposal.ticket_id.clone();
        let (pre_gate, plan) = match self.prepare_evaluation(
            &proposal,
            pre_evaluated,
            tier,
            EvalPlanOverrides::default(),
        ) {
            Ok(v) => v,
            Err(err) => {
                if let Some(ref tid) = ticket_id {
                    self.release_ticket(tid, false);
                }
                return Err(err);
            }
        };
        let (mut sandbox, mut report) = match execute_eval_plan(&proposal, plan).await {
            Ok(v) => v,
            Err(err) => {
                if let Some(ref tid) = ticket_id {
                    self.release_ticket(tid, false);
                }
                return Err(err);
            }
        };
        if !had_pre_eval
            && self.evaluator.is_some()
            && self.should_escalate_fast_to_full(&report)
            && let Some(fast_score) = report.primary_score.filter(|s| s.is_finite())
        {
            if let (Some(ws), Some(sb)) = (&self.workspace, sandbox.take())
                && let Err(err) = ws.cleanup(&sb).await
            {
                tracing::warn!(error = %err, sandbox = %sb.id, "failed cleaning up fast-tier sandbox before full escalation");
            }
            let full_plan = match self.build_run_eval_plan(
                &proposal,
                EvalTier::Full,
                EvalPlanOverrides::default(),
            ) {
                Ok(pl) => pl,
                Err(err) => {
                    if let Some(ref tid) = ticket_id {
                        self.release_ticket(tid, false);
                    }
                    return Err(err);
                }
            };
            match execute_eval_plan(&proposal, full_plan).await {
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
                        self.release_ticket(tid, false);
                    }
                    return Err(err);
                }
            }
        }
        self.commit_evaluated(proposal, pre_gate, sandbox, report)
            .await
    }

    pub(super) async fn tell_tpe_trial_inner(
        &self,
        trial_id: &str,
        score: f64,
        candidate_id: Option<CandidateId>,
        status: Option<EvalStatus>,
    ) -> Result<bool> {
        if !score.is_finite() {
            return Err(BrachisError::Validation(format!(
                "tpe trial score must be finite, got {score}"
            )));
        }
        let Ok(tid) = trial_id.trim().parse::<u64>() else {
            return Ok(false);
        };
        let trials = self
            .persistence
            .list_tpe_trials(self.run_id.clone())
            .await?;
        let Some(mut trial) = trials.into_iter().find(|t| t.trial_id == tid) else {
            return Ok(false);
        };
        trial.score = Some(score);
        trial.state = status.unwrap_or(EvalStatus::Passed);
        self.persistence
            .upsert_tpe_trial(self.run_id.clone(), trial, candidate_id)
            .await?;
        Ok(true)
    }

    /// Executes one full deterministic 8-step cycle using the provided [`VariationOperator`].
    pub async fn step_once(&mut self, proposer: &dyn VariationOperator) -> Result<CommitResult> {
        let ticket = self.next_task()?;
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
                self.release_ticket(&ticket.ticket_id, true);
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
}

/// Extracts steady domain runtime in milliseconds without mixing outer subprocess wall time.
pub(super) fn extract_domain_steady_ms(report: &EvalReport) -> f64 {
    for key in ["steady_ms", "solve_net_ms", "net_ms", "avg_total_ms"] {
        if let Some(v) = report
            .measurements
            .scalar_scores
            .get(key)
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            return v;
        }
    }
    let inst_sum: f64 = report
        .measurements
        .per_instance_cost_ms
        .values()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if inst_sum > 0.0 {
        return inst_sum;
    }
    if !report.measurements.phase_breakdown_ms.is_empty() {
        let (items, _) = crate::selection::compute_amdahl_attribution(
            &report.measurements.phase_breakdown_ms,
            report.measurements.compile_tax_ms,
        );
        let phase_sum: f64 = items
            .iter()
            .map(|i| i.ms)
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        if phase_sum > 0.0 {
            return phase_sum;
        }
    }
    report
        .measurements
        .runtime_ms
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn verify_proposal_runtime_manifest(
    program: &Program,
    report: &EvalReport,
    is_pregate_rejected: bool,
) -> (Option<(String, String, String)>, Option<String>) {
    if is_pregate_rejected || report.status != EvalStatus::Passed {
        return (None, None);
    }
    let raw_obj = report.evidence.raw_json.as_ref();
    let reported_hash = raw_obj
        .and_then(|v| v.get("actual_execution_hash"))
        .and_then(serde_json::Value::as_str);
    let reported_entries: Option<Vec<ManifestEntry>> = raw_obj
        .and_then(|v| {
            v.get("actual_execution_entries")
                .or_else(|| v.get("runtime_entries"))
        })
        .and_then(|v| serde_json::from_value::<Vec<ManifestEntry>>(v.clone()).ok())
        .filter(|es| !es.is_empty());

    let expected_opt: Option<ArtifactManifest> = program
        .metadata
        .get("expected_execution_manifest")
        .and_then(|v| serde_json::from_value::<ArtifactManifest>(v.clone()).ok());

    if let Some(ref expected) = expected_opt {
        match verify_runtime_manifest(expected, reported_hash, reported_entries.as_deref()) {
            ManifestVerificationVerdict::VerifiedMatch { execution_hash } => {
                return (None, Some(execution_hash));
            }
            ManifestVerificationVerdict::Mismatch {
                expected_hash,
                actual_hash,
                diff_paths,
            } => {
                let msg = format!(
                    "execution_manifest_mismatch: expected={expected_hash}, actual={actual_hash}, diff_paths={diff_paths:?}"
                );
                return (Some((msg, expected_hash, actual_hash)), None);
            }
            ManifestVerificationVerdict::UnverifiedEcho {
                expected_hash,
                echoed_hash,
                reason,
            } => {
                if program
                    .metadata
                    .get("require_verified_execution_manifest")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
                {
                    let act = echoed_hash.unwrap_or_else(|| "unverified_echo".to_owned());
                    let msg = format!(
                        "execution_manifest_unverified: expected={expected_hash}, echoed={act} ({reason})"
                    );
                    return (Some((msg, expected_hash, act)), None);
                }
                return (None, None);
            }
        }
    }

    if let Some(ref entries) = reported_entries {
        let computed = crate::eval::manifest::compute_manifest_hash(
            entries,
            program.entrypoint_path.as_deref(),
        );
        if reported_hash.is_none_or(|rh| {
            rh == computed || rh == crate::eval::manifest::compute_manifest_hash(entries, None)
        }) {
            return (None, Some(computed));
        }
    }
    (None, None)
}
