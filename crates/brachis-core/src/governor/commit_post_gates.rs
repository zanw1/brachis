//! Post-acceptance gates (runtime execution manifest verification & quarantine,
//! AHE 2-Bit causal attribution veto, same-artifact retest suppression, SkyDiscover-inspired
//! Proxy Mirage Guard, and persisted gate-attribution count aggregation).

use std::collections::BTreeMap;

use crate::error::Result;
use crate::eval::is_champion_eligible_tier;
use crate::eval::manifest::{
    ArtifactManifest, ManifestEntry, ManifestVerificationVerdict, verify_runtime_manifest,
};
use crate::model::{
    AcceptanceLayers, AcceptanceState, EvalReport, EvalStatus, EvalTier, GateDecision,
    PreGateVerdict, Program, SandboxHandle,
};
use crate::storage::actor::{BundleCommitReceipt, CandidateCommitBundle};
use crate::traits::{ArchiveIndex, WorkspaceStore};

use super::Governor;
use super::acceptance_diagnostics::{
    diag_artifact_retest, diag_attribution_veto, diag_execution_manifest_mismatch,
};
use super::adaptive_arch::AdaptiveArchController;
use super::attribution::{AttributionOutcome, AttributionVerdict, ChangeManifest};
use super::commit::SettlementBuilder;
use super::gate_diagnostics::{
    GATE_COUNTS_STATE_KEY, GateCountSummary, GateDiagnosticEntry, PROXY_MIRAGE_STATE_KEY,
    ProxyMirageState, accumulate_gate_counts,
};
use super::types::{CommitResult, ProposalCommitMeta};

/// Context for committing a quarantined candidate whose runtime execution hash mismatched.
pub(super) struct ManifestQuarantineInput<'a> {
    pub(super) mismatch_msg: String,
    pub(super) expected_hash: String,
    pub(super) actual_hash: String,
    pub(super) pre_gate: PreGateVerdict,
    pub(super) sandbox: Option<&'a SandboxHandle>,
    pub(super) meta: &'a ProposalCommitMeta,
    pub(super) gate_diagnostics: Vec<GateDiagnosticEntry>,
    pub(super) settlement_builder: Option<SettlementBuilder>,
}

/// Inputs for applying post-acceptance attribution and artifact-retest gates.
pub(super) struct PostAcceptanceGateInput<'a> {
    pub(super) manifest: Option<&'a ChangeManifest>,
    pub(super) prev_best: Option<f64>,
    pub(super) is_artifact_retest: bool,
    pub(super) verified_exec_hash: Option<&'a str>,
}

/// Inputs for updating the SkyDiscover-inspired Proxy Mirage Guard on settled evaluations.
pub(super) struct ProxyMirageEvalInput<'a> {
    pub(super) program: &'a Program,
    pub(super) report: &'a EvalReport,
    pub(super) prev_best: Option<f64>,
    pub(super) parent_score: Option<f64>,
    pub(super) valid_measurement: bool,
    pub(super) is_pregate_rejected: bool,
    pub(super) is_artifact_retest: bool,
}

impl Governor {
    /// Loads persisted [`ProxyMirageState`] and per-gate [`GateCountSummary`] counts from
    /// SQLite `bandit_states` (returning clean defaults when absent).
    pub(super) async fn load_gate_observability_states(
        &self,
    ) -> (ProxyMirageState, BTreeMap<String, GateCountSummary>) {
        let rows = match self
            .persistence
            .list_bandit_states(self.run_id.clone())
            .await
        {
            Ok(r) => r,
            Err(err) => {
                tracing::warn!(error = %err, "failed loading gate observability states from bandit_states");
                return (ProxyMirageState::default(), BTreeMap::new());
            }
        };
        let mut mirage = ProxyMirageState::default();
        let mut counts = BTreeMap::new();
        for row in rows {
            if row.name == PROXY_MIRAGE_STATE_KEY {
                match serde_json::from_value::<ProxyMirageState>(row.state) {
                    Ok(parsed) => mirage = parsed,
                    Err(err) => tracing::warn!(error = %err, "failed decoding proxy_mirage_state"),
                }
            } else if row.name == GATE_COUNTS_STATE_KEY {
                match serde_json::from_value::<BTreeMap<String, GateCountSummary>>(row.state) {
                    Ok(parsed) => counts = parsed,
                    Err(err) => {
                        tracing::warn!(error = %err, "failed decoding gate_attribution_counts")
                    }
                }
            }
        }
        (mirage, counts)
    }

    /// Returns the persisted SkyDiscover-inspired [`ProxyMirageState`] for this run.
    pub async fn proxy_mirage_state(&self) -> ProxyMirageState {
        self.load_gate_observability_states().await.0
    }

    /// Returns the persisted per-gate diagnostic count aggregation for this run.
    pub async fn gate_attribution_summary(&self) -> BTreeMap<String, GateCountSummary> {
        self.load_gate_observability_states().await.1
    }

    /// Quarantines and atomically commits a candidate whose runtime execution manifest mismatched.
    pub(super) async fn commit_manifest_quarantine(
        &mut self,
        program: &mut Program,
        report: &mut EvalReport,
        input: ManifestQuarantineInput<'_>,
    ) -> Result<(CommitResult, BundleCommitReceipt)> {
        let ManifestQuarantineInput {
            mismatch_msg,
            expected_hash,
            actual_hash,
            pre_gate,
            sandbox,
            meta,
            mut gate_diagnostics,
            settlement_builder,
        } = input;

        gate_diagnostics.push(diag_execution_manifest_mismatch(
            &expected_hash,
            &actual_hash,
            &mismatch_msg,
        ));
        let (_mirage, mut gate_counts) = self.load_gate_observability_states().await;
        accumulate_gate_counts(&mut gate_counts, &gate_diagnostics);

        program.acceptance = AcceptanceState::Rejected;
        program.metadata.insert(
            "manifest_quarantined".to_owned(),
            serde_json::Value::Bool(true),
        );
        program.metadata.insert(
            "expected_execution_hash".to_owned(),
            serde_json::Value::String(expected_hash),
        );
        program.metadata.insert(
            "actual_execution_hash".to_owned(),
            serde_json::Value::String(actual_hash),
        );
        report.status = EvalStatus::Rejected;
        report.error_message = Some(mismatch_msg.clone());
        program.eval_report = Some(report.clone());
        if let (Some(ws), Some(handle)) = (&self.workspace, sandbox)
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
            self.hard_stops.total_usd = self.hard_stops.total_usd.max(self.progress.total_cost_usd);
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
            gate_diagnostics,
            gate_receipt: None,
        };
        let mut quarantine_bundle = CandidateCommitBundle::minimal(
            self.run_id.clone(),
            program.clone(),
            Some(report.clone()),
            None,
            Some(run_update),
        );
        match serde_json::to_value(&gate_counts) {
            Ok(v) => quarantine_bundle
                .bandit_states
                .push((GATE_COUNTS_STATE_KEY.to_owned(), v)),
            Err(err) => {
                tracing::warn!(error = %err, "failed serializing gate_attribution_counts on quarantine")
            }
        }
        quarantine_bundle.ledger_settlement = settlement_builder.map(|build| {
            build(
                program,
                report,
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
        Ok((quarantine_res, bundle_receipt))
    }

    /// Applies post-acceptance AHE 2-Bit prediction verification and identical-artifact retest
    /// vetoes, emitting structured [`GateDiagnosticEntry`] items for every triggered guard.
    pub(super) fn apply_post_acceptance_gates(
        &self,
        program: &mut Program,
        report: &EvalReport,
        decision: &mut GateDecision,
        acceptance: &mut AcceptanceLayers,
        gate_diagnostics: &mut Vec<GateDiagnosticEntry>,
        input: PostAcceptanceGateInput<'_>,
    ) -> Option<AttributionVerdict> {
        let attribution = input.manifest.map(|manifest| {
            let base_rep = self
                .progress
                .best_candidate_id
                .and_then(|cid| self.archive.get(cid))
                .and_then(|p| p.eval_report.as_ref());
            let score_improved = acceptance.champion_promoted
                || report
                    .primary_score
                    .zip(input.prev_best)
                    .is_some_and(|(s, b)| s > b);
            super::attribution::verify_change_manifest(manifest, base_rep, report, score_improved)
        });
        let unobservable_block = self.config.metrology.enforce_change_manifest
            && matches!(
                attribution.as_ref().map(|a| a.outcome),
                Some(AttributionOutcome::UnobservablePrediction)
            );
        if let Some(ref attr) = attribution
            && (attr.outcome == AttributionOutcome::AccidentalNoiseWin || unobservable_block)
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
            let outcome_label = match attr.outcome {
                AttributionOutcome::AccidentalNoiseWin => "accidental_noise_win",
                AttributionOutcome::UnobservablePrediction => "unobservable_prediction",
                _ => "attribution_block",
            };
            let metric_name = input.manifest.map_or(attr.observed_metric.as_str(), |m| {
                m.predicted_metric.as_str()
            });
            gate_diagnostics.push(diag_attribution_veto(
                outcome_label,
                &block_reason,
                metric_name,
                unobservable_block,
            ));
            acceptance.promotion_reason = Some(block_reason.clone());
            if acceptance.stepping_stone_admitted {
                acceptance.stepping_stone_reason = Some(block_reason.clone());
            }
            program.acceptance = if acceptance.stepping_stone_admitted {
                AcceptanceState::SteppingStone
            } else {
                AcceptanceState::Rejected
            };
            *decision = GateDecision::Defer {
                reason: block_reason,
                next_tier: EvalTier::Holdout,
            };
        }
        if input.is_artifact_retest && acceptance.valid_measurement {
            let exec_hash = input.verified_exec_hash.unwrap_or("duplicate_artifact");
            gate_diagnostics.push(diag_artifact_retest(exec_hash));
            acceptance.champion_promoted = false;
            acceptance.stepping_stone_admitted = false;
            acceptance.promotion_reason = None;
            acceptance.stepping_stone_reason =
                Some("artifact_retest_recorded_for_noise_estimation".to_owned());
            program.acceptance = AcceptanceState::Rejected;
            *decision = GateDecision::Reject {
                reason: "artifact_retest: identical execution_hash already evaluated; recorded as replicate noise observation without structural credit".to_owned(),
                hard_stop: false,
            };
        }
        attribution
    }

    /// Evaluates whether a confirm/full-tier paired outcome contradicts a prior proxy/fast-tier
    /// improvement, updating [`ProxyMirageState`] and emitting a warning diagnostic when detected.
    pub(super) fn evaluate_proxy_mirage_guard(
        &self,
        mirage: &mut ProxyMirageState,
        gate_diagnostics: &mut Vec<GateDiagnosticEntry>,
        input: ProxyMirageEvalInput<'_>,
    ) {
        if !input.valid_measurement
            || input.is_pregate_rejected
            || input.is_artifact_retest
            || input.program.migrant
            || !is_champion_eligible_tier(input.report.effective_eval_tier())
        {
            return;
        }

        let incumbent_prog = self
            .trusted_comparison_baseline()
            .and_then(|(id, _)| self.archive.get(id));
        let incumbent_stats = incumbent_prog
            .and_then(|p| p.eval_report.as_ref())
            .map(|r| &r.measurements.sample_stats);
        let incumbent_proxy = incumbent_prog
            .and_then(|p| p.eval_report.as_ref())
            .and_then(|r| {
                r.measurements
                    .scalar_scores
                    .get("proxy_score")
                    .copied()
                    .or(r.measurements.proxy_stage_score)
                    .or(r.primary_score)
            })
            .filter(|v| v.is_finite());

        let proxy_baseline = incumbent_proxy.or(input.prev_best).or(input.parent_score);
        let inline_proxy = input
            .report
            .measurements
            .scalar_scores
            .get("proxy_score")
            .copied()
            .or(input.report.measurements.proxy_stage_score)
            .filter(|v| v.is_finite());

        let inline_proxy_improved = inline_proxy.zip(proxy_baseline).is_some_and(|(p, b)| p > b);

        // Also detect two-stage confirm runs where the same candidate code was previously scored
        // higher on a non-Full (Fast/Smoke) tier or queued in `confirm_queue`.
        let prior_fast_improved = if inline_proxy_improved {
            false
        } else {
            let base_ref = input.prev_best.or(input.parent_score);
            let from_queue = self.confirm_queue.pending().iter().any(|entry| {
                let same_code = self
                    .archive
                    .get(entry.candidate_id)
                    .is_some_and(|p| p.code_hash == input.program.code_hash);
                (entry.candidate_id == input.program.id
                    || input.program.parent_id == Some(entry.candidate_id)
                    || same_code)
                    && base_ref.is_some_and(|b| entry.score > b)
            });
            let from_trace = !from_queue
                && self.trace_history.iter().rev().any(|prev| {
                    prev.id != input.program.id
                        && prev.code_hash == input.program.code_hash
                        && prev.eval_report.as_ref().is_some_and(|r| {
                            r.status == EvalStatus::Passed
                                && !is_champion_eligible_tier(r.effective_eval_tier())
                                && r.primary_score
                                    .filter(|s| s.is_finite())
                                    .zip(base_ref)
                                    .is_some_and(|(s, b)| s > b)
                        })
                });
            from_queue || from_trace
        };

        let proxy_improved = inline_proxy_improved || prior_fast_improved;
        if !proxy_improved {
            return;
        }

        let futility_stop = input
            .report
            .evidence
            .raw_json
            .as_ref()
            .and_then(|v| v.get("abba_futility_stop"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
            || (input
                .report
                .measurements
                .scalar_scores
                .get("futility_e_value")
                .copied()
                .unwrap_or(0.0)
                >= 3.0
                && input
                    .report
                    .measurements
                    .scalar_scores
                    .get("sequential_e_value")
                    .copied()
                    .unwrap_or(1.0)
                    < 0.25);

        let paired_hl_regressed = crate::eval::gates::extract_paired_samples_for_fdr(
            input.report,
            incumbent_stats,
            self.champion_gate.higher_is_better,
        )
        .is_some_and(|(_, cand, base, hib, _)| {
            let mut diffs: Vec<f64> = cand
                .iter()
                .zip(base.iter())
                .map(|(c, b)| if hib { c - b } else { b - c })
                .filter(|d| d.is_finite())
                .collect();
            if diffs.is_empty() {
                return false;
            }
            diffs.sort_by(f64::total_cmp);
            let median = if diffs.len() % 2 == 1 {
                diffs[diffs.len() / 2]
            } else {
                0.5 * (diffs[diffs.len() / 2 - 1] + diffs[diffs.len() / 2])
            };
            let hl = crate::eval::sequential_cs::hodges_lehmann_shift(&diffs).unwrap_or(median);
            hl < 0.0
        });

        let has_paired_samples = !input.report.measurements.paired_baseline_samples.is_empty();
        let confirm_scalar_regressed = has_paired_samples
            && input
                .report
                .primary_score
                .filter(|s| s.is_finite())
                .zip(input.prev_best.or(input.parent_score))
                .is_some_and(|(s, b)| s < b);

        let confirm_regressed = futility_stop || paired_hl_regressed || confirm_scalar_regressed;
        if mirage.record_confirm_outcome(input.program.id, true, confirm_regressed)
            && let Some(diag) = mirage.to_diagnostic()
        {
            gate_diagnostics.push(diag);
        }
    }
}

/// Verifies a candidate's runtime execution manifest against its frozen expected manifest.
pub(super) fn verify_proposal_runtime_manifest(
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
