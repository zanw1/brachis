//! Steps 4–8 (`PreGate -> Evaluate -> AcceptGate -> Commit -> MetaHooks`), atomic SQLite
//! commit bundle assembly, git snapshot promotion, and `step_once`.

use std::collections::BTreeMap;

use chrono::Utc;

use crate::archive::compute_code_size_metrics;
use crate::code::code_sha256;
use crate::code::diff_novelty::changed_hunk_signature;
use crate::code::novelty::canonical_candidate_text;
use crate::error::{BrachisError, Result};
use crate::eval::{MeasurementValidity, evaluate_measurement_validity, is_champion_eligible_tier};
use crate::model::{
    AcceptanceLayers, AcceptanceState, CommitMeta, EvalReport, EvalStatus, EvalTier, GateDecision,
    GitOid, PreGateVerdict, Program, Proposal, SandboxHandle,
};
use crate::storage::actor::{
    BundleCommitReceipt, CandidateCommitBundle, LedgerSettlementCommit, SynthesisTableSync,
};
use crate::storage::sqlite::MapEliteCellRow;
use crate::traits::{ArchiveIndex, ForensicLedger, VariationOperator, WorkspaceStore};

use super::Governor;
use super::acceptance::AcceptanceEvalInput;
use super::adaptive_arch::AdaptiveArchController;
use super::branches::write_program_files_to_dir;
use super::commit_post_gates::{
    ManifestQuarantineInput, PostAcceptanceGateInput, ProxyMirageEvalInput,
    verify_proposal_runtime_manifest,
};
use super::commit_telemetry::CommitMetaHooksInput;
pub(super) use super::commit_telemetry::extract_domain_steady_ms;
use super::eval_plan::{EvalPlanOverrides, execute_eval_plan};
use super::gate_diagnostics::{
    GATE_COUNTS_STATE_KEY, PROXY_MIRAGE_STATE_KEY, PreGateReport, accumulate_gate_counts,
};
use super::recovery::{program_primary_score, slim_program_for_trace};
use super::types::{
    CommitResult, FAST_PROXY_YARDSTICK, FailedAttemptSummary, GitCommitContext,
    MAX_RECENT_FAILURES, ProgressUpdateContext, ProposalCommitMeta,
};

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
        pre_gate_report: PreGateReport,
        sandbox: Option<SandboxHandle>,
        report: EvalReport,
    ) -> Result<CommitResult> {
        let (res, _) = self
            .commit_evaluated_with_settlement(proposal, pre_gate_report, sandbox, report, None)
            .await?;
        Ok(res)
    }

    pub(crate) async fn commit_evaluated_with_settlement(
        &mut self,
        mut proposal: Proposal,
        pre_gate_report: impl Into<PreGateReport>,
        sandbox: Option<SandboxHandle>,
        mut report: EvalReport,
        settlement_builder: Option<SettlementBuilder>,
    ) -> Result<(CommitResult, BundleCommitReceipt)> {
        let pre_gate_report = pre_gate_report.into();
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
        let PreGateReport {
            verdict: pre_gate,
            diagnostics: mut gate_diagnostics,
            require_measured_gain,
            soft_margins: pre_gate_soft_margins,
            ..
        } = pre_gate_report;

        let ticket_id_for_receipt = proposal.ticket_id.clone();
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

        let is_pregate_rejected = matches!(pre_gate, PreGateVerdict::Reject { .. });
        if self.config.evaluator.enable_profiler && !is_pregate_rejected {
            self.attach_profiler_hotspots(&mut report, sandbox.as_ref());
        }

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
        if let Some((mismatch_msg, expected_hash, actual_hash)) = manifest_mismatch_reason {
            return self
                .commit_manifest_quarantine(
                    &mut program,
                    &mut report,
                    ManifestQuarantineInput {
                        mismatch_msg,
                        expected_hash,
                        actual_hash,
                        pre_gate,
                        sandbox: sandbox.as_ref(),
                        meta: &meta,
                        gate_diagnostics,
                        settlement_builder,
                    },
                )
                .await;
        }

        let explicit_retest = program
            .metadata
            .get("is_artifact_retest")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let current_is_champion_eligible =
            crate::eval::is_champion_eligible_tier(report.effective_eval_tier());
        let has_prior_same_artifact = verified_exec_hash.as_ref().is_some_and(|eh| {
            self.verified_execution_hashes
                .get(eh)
                .is_some_and(|&prior_id| prior_id != program.id)
        });
        let prior_had_champion_eligible_tier = verified_exec_hash.as_ref().is_some_and(|eh| {
            self.archive.all_programs().any(|p| {
                p.id != program.id
                    && p.metadata
                        .get("verified_execution_hash")
                        .and_then(serde_json::Value::as_str)
                        == Some(eh.as_str())
                    && p.eval_report
                        .as_ref()
                        .map_or(p.acceptance == AcceptanceState::Champion, |r| {
                            crate::eval::is_champion_eligible_tier(r.effective_eval_tier())
                        })
            })
        });
        let is_artifact_retest = explicit_retest
            || (has_prior_same_artifact
                && (!current_is_champion_eligible || prior_had_champion_eligible_tier));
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

        // Non-mutating Layer 1/2/3 decision BEFORE mutating live archive views.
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
        let acc_out = self.evaluate_three_layer_acceptance(
            &mut program,
            &mut report,
            AcceptanceEvalInput {
                parent_score,
                preview,
                prev_best,
                require_measured_gain,
                is_artifact_retest,
                soft_margins: pre_gate_soft_margins,
            },
        );
        let is_unevaluated_seed = super::acceptance::is_unevaluated_seed(&program, &report);
        let mut decision = acc_out.decision;
        let mut acceptance = acc_out.layers;
        let hard_stop_reject = acc_out.hard_stop;
        let acc_soft_margins = acc_out.soft_margins;
        let acc_total_phi = acc_out.total_violation_phi;
        let acc_epsilon_t = acc_out.epsilon_t;
        if !is_unevaluated_seed {
            self.last_gate_margins = acc_soft_margins.clone();
        }
        if !is_pregate_rejected && !is_unevaluated_seed {
            gate_diagnostics.extend(acc_out.diagnostics);
        }

        // Post-acceptance AHE 2-Bit prediction & identical-artifact retest vetoes.
        let attribution = if is_unevaluated_seed {
            None
        } else {
            self.apply_post_acceptance_gates(
                &mut program,
                &report,
                &mut decision,
                &mut acceptance,
                &mut gate_diagnostics,
                PostAcceptanceGateInput {
                    manifest: meta.change_manifest.as_ref(),
                    prev_best,
                    is_artifact_retest,
                    verified_exec_hash: verified_exec_hash.as_deref(),
                },
            )
        };

        // Finalize promotion accounting (online FDR / ledger hooks) after attribution & retest gates.
        self.finalize_promotion_accounting(&mut report, acceptance.champion_promoted);

        // Update SkyDiscover-inspired Proxy Mirage Guard & aggregate per-gate diagnostic counts.
        let (mut proxy_mirage, mut gate_counts) = self.load_gate_observability_states().await;
        if !is_unevaluated_seed {
            self.evaluate_proxy_mirage_guard(
                &mut proxy_mirage,
                &mut gate_diagnostics,
                ProxyMirageEvalInput {
                    program: &program,
                    report: &report,
                    prev_best,
                    parent_score,
                    valid_measurement: acceptance.valid_measurement,
                    is_pregate_rejected,
                    is_artifact_retest,
                },
            );
            accumulate_gate_counts(&mut gate_counts, &gate_diagnostics);
        }

        // Check baseline anchor drift before freezing `program.eval_report` so `"drift_recalibrated"` persists.
        let mut drift_recalibrated = false;
        if acceptance.valid_measurement {
            let time_sample_keys = [
                "net_cpu_us",
                "cpu_us",
                "runtime_ms",
                "solve_ms",
                "wall_time_ms",
            ];
            let has_explicit_time_samples = time_sample_keys.iter().any(|k| {
                report
                    .measurements
                    .sample_stats
                    .get(*k)
                    .is_some_and(|s| !s.samples.is_empty())
            });
            let candidate_samples: &[f64] = time_sample_keys
                .iter()
                .chain(["paired_candidate_samples", "samples"].iter())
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
            // Never classify dimensionless maximize-score paired baselines as milliseconds.
            let is_time_metric = has_explicit_time_samples
                || (!self.champion_gate.higher_is_better
                    && super::supernet_ops::has_time_dimensioned_metric(&report.measurements));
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

        let prev_observed_best = self.progress.best_observed_score;
        let new_paradigm = accepted
            && !program.migrant
            && super::two_stage_promote::is_new_paradigm_family(&program, &self.archive);
        let admit_detail = if is_unevaluated_seed {
            self.selector.set_seed_candidate_id(program.id);
            None
        } else if accepted {
            if let Some(ref eh) = verified_exec_hash {
                if current_is_champion_eligible {
                    self.verified_execution_hashes
                        .insert(eh.clone(), program.id);
                } else {
                    self.verified_execution_hashes
                        .entry(eh.clone())
                        .or_insert(program.id);
                }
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
        if !is_pregate_rejected && !is_artifact_retest && !is_unevaluated_seed {
            self.trace_history.push(slim_program_for_trace(&program));
        }
        let parent_offspring_increment = (!is_pregate_rejected && !is_artifact_retest)
            .then_some(program.parent_id)
            .flatten()
            .filter(|&pid| self.archive.increment_offspring_count(pid));

        let cost = meta
            .cost_usd
            .or(report.measurements.cost_usd)
            .unwrap_or(0.0);
        let meta_cost_usd = meta.cost_usd;
        let meta_tokens_used = meta.tokens_used;
        let meta_auto_tpe_id = meta.auto_tpe_id;
        let stepping_stone_progress = self.classify_stepping_stone_progress(
            &super::two_stage_promote::SteppingStoneProgressInput {
                program: &program,
                report: &report,
                admit_detail: admit_detail.as_ref(),
                prev_observed_best,
                valid_measurement: acceptance.valid_measurement,
                accepted,
                champion_promoted,
                is_pregate_rejected,
                is_artifact_retest,
                new_paradigm,
            },
        );
        let (saved_stagnation, saved_hard_stagnation) = (
            self.progress.stagnation_steps,
            self.hard_stops.stagnation_steps,
        );
        self.update_progress_and_hard_stops(
            &program,
            &report,
            ProgressUpdateContext {
                valid_measurement: acceptance.valid_measurement,
                accepted,
                champion_promoted,
                stepping_stone_progress,
                hard_stop_reason,
                cost,
                tokens_used: meta_tokens_used,
                next_iter,
            },
        );
        let _queued_confirm = self.update_confirm_queue_on_eval(
            &program,
            &report,
            acceptance.valid_measurement,
            champion_promoted,
        );
        if is_pregate_rejected || is_artifact_retest {
            self.progress.stagnation_steps = saved_stagnation;
            self.hard_stops.stagnation_steps = saved_hard_stagnation;
        }
        self.archive
            .set_best_program_id(self.progress.best_candidate_id);

        if !accepted && !is_unevaluated_seed {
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

        let island_role = AdaptiveArchController::island_role(
            program.island_id,
            self.archive.num_islands().max(1),
            self.config.adaptive_arch.role_specialized_islands,
        );
        let hooks = self.run_post_commit_meta_hooks(CommitMetaHooksInput {
            program: &program,
            report: &report,
            pre_gate: &pre_gate,
            acceptance: &acceptance,
            meta,
            parent_score,
            prev_best,
            preview,
            active_branch_dir,
            git_oid: git_oid.clone(),
            island_role,
            is_pregate_rejected,
            is_artifact_retest,
            accepted,
            champion_promoted,
            stepping_stone_progress,
            cost,
            next_iter,
            bound_ticket_id: ticket_id_for_receipt.clone(),
            bound_supernet_op,
            bound_supernet_slot,
            bound_supernet_context,
        })?;

        let tpe_trial_update = if is_artifact_retest
            || matches!(
                report.effective_eval_tier(),
                EvalTier::Holdout | EvalTier::Final
            ) {
            None
        } else if let Some(tid) = meta_auto_tpe_id {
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
        let tci_attributions = if acc_total_phi > 0.0 && !is_artifact_retest && !is_unevaluated_seed
        {
            let parent_src = ref_prog_cloned.as_ref().map_or("", |p| p.code.as_str());
            let file_path = program.entrypoint_path.as_deref().unwrap_or("main.py");
            let max_len = self.config.prompt.max_code_length;
            let max_bloat = self.config.evaluator.max_ast_bloat_ratio;
            let lang = program.language.as_str();
            super::tci_attribution::compute_counterfactual_tci(
                program.id,
                ref_prog_cloned.as_ref().map(|p| p.id),
                file_path,
                parent_src,
                &program.code,
                |src| {
                    super::tci_attribution::estimate_source_violation(
                        parent_src, src, lang, max_len, max_bloat,
                    )
                },
            )
            .hunks
        } else {
            Vec::new()
        };
        let receipt_opt = if is_unevaluated_seed {
            None
        } else {
            let receipt = super::gate_receipt::GateReceipt::build(
                super::gate_receipt::GateReceiptBuildInput {
                    run_id: self.run_id.clone(),
                    candidate_id: program.id,
                    ticket_id: ticket_id_for_receipt,
                    iteration: next_iter,
                    decision: decision.clone(),
                    layers: acceptance.clone(),
                    pre_gate_verdict: pre_gate.clone(),
                    diagnostics: gate_diagnostics.clone(),
                    soft_margins: acc_soft_margins,
                    total_violation_phi: acc_total_phi,
                    epsilon_t: acc_epsilon_t,
                    attribution: attribution.clone(),
                    tci_attributions,
                },
            );
            super::gate_receipt::push_receipt_ring(&mut self.gate_receipts, receipt.clone());
            Some(receipt)
        };

        let run_update = self.to_run_record(self.effective_run_status().await);
        let islands = self.build_island_rows();
        let mut bandit_states = self.collect_persisted_states();
        match serde_json::to_value(&proxy_mirage) {
            Ok(v) => bandit_states.push((PROXY_MIRAGE_STATE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing proxy_mirage_state"),
        }
        match serde_json::to_value(&gate_counts) {
            Ok(v) => bandit_states.push((GATE_COUNTS_STATE_KEY.to_owned(), v)),
            Err(err) => tracing::warn!(error = %err, "failed serializing gate_attribution_counts"),
        }
        let pareto_update = self.archive.pareto_frontier_rows(&self.run_id);
        let promoted_payload = promoted.then(|| {
            serde_json::json!({
                "candidate_id": program.id,
                "git_oid": git_oid,
                "score": report.primary_score,
            })
        });

        // Reformulate/primitive extraction is decoupled off the online commit hot-path into
        // `Governor::consolidate_dream`; pass `None` here so online commits stay lean.
        let verified_primitives_sync = None;
        let commit_res = CommitResult {
            candidate_id: program.id,
            pre_gate,
            report: report.clone(),
            decision: decision.clone(),
            acceptance: acceptance.clone(),
            admit,
            git_oid,
            promoted,
            migrations: hooks.migrations,
            progress: self.progress.clone(),
            active_regime: self.adaptive_arch.active_regime,
            island_role,
            saturation_status: self.adaptive_arch.saturation.clone(),
            pes_summary: Some(hooks.pes_summary),
            attribution,
            final_sim: hooks.final_sim,
            roi_ms_per_usd: hooks.roi_ms_per_usd,
            pregate_retries_remaining: None,
            gate_diagnostics,
            gate_receipt: receipt_opt.clone(),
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
                migrated_programs: hooks.migrated_programs,
                promoted_payload,
                portfolio_specialists: Vec::new(),
                counterexamples: Vec::new(),
                verified_primitives: Vec::new(),
                synthesis_sync: SynthesisTableSync {
                    portfolio_specialists: hooks.portfolio_specialists_sync,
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
            self.record_auto_usage_event(&program, &report, meta_cost_usd, meta_tokens_used)
                .await;
        }
        if let Some(ref receipt) = receipt_opt
            && let Err(err) = self
                .persistence
                .append(
                    &self.run_id,
                    super::gate_receipt::EVENT_GATE_RECEIPT_RECORDED,
                    Some(program.id),
                    Some(program.island_id),
                    serde_json::json!({
                        "receipt_id": receipt.receipt_id,
                        "ticket_id": receipt.ticket_id,
                        "total_violation_phi": receipt.total_violation_phi,
                        "epsilon_t": receipt.epsilon_t,
                        "diagnostics_count": receipt.diagnostics.len(),
                    }),
                )
                .await
        {
            tracing::warn!(error = %err, receipt_id = %receipt.receipt_id, "failed appending gate_receipt_recorded ledger event");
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
        if let Some(effective_req_tier) =
            tier.or_else(|| pre_evaluated.as_ref().map(EvalReport::effective_eval_tier))
        {
            proposal
                .metadata
                .entry("tier".to_owned())
                .or_insert_with(|| serde_json::Value::String(format!("{effective_req_tier:?}")));
        }
        let ticket_id = proposal.ticket_id.clone();
        let (pre_gate_report, plan) = match self.prepare_evaluation(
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
                    let req_tier = report.requested_eval_tier();
                    let req_tier_label = format!("{req_tier:?}").to_ascii_lowercase();
                    let upgrade_note = format!(
                        "tier_upgraded: requested={req_tier_label} -> effective=full (beats incumbent or periodic calibration)"
                    );
                    if !full_rep
                        .integrity
                        .notes
                        .iter()
                        .any(|n| n.starts_with("tier_upgraded:"))
                    {
                        full_rep.integrity.notes.push(upgrade_note.clone());
                    }
                    let raw_obj = full_rep
                        .evidence
                        .raw_json
                        .get_or_insert_with(|| serde_json::json!({}));
                    if let Some(map) = raw_obj.as_object_mut() {
                        map.insert(
                            "requested_tier".to_owned(),
                            serde_json::Value::String(req_tier_label),
                        );
                        map.insert(
                            "effective_tier".to_owned(),
                            serde_json::Value::String("full".to_owned()),
                        );
                        map.insert(
                            "tier_upgrade_note".to_owned(),
                            serde_json::Value::String(upgrade_note),
                        );
                    }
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
        self.commit_evaluated(proposal, pre_gate_report, sandbox, report)
            .await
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
