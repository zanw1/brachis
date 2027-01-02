//! Step 4 (`PreGate`) static checks (length, structural pivot ratio, anti-version symbol guard,
//! scope diff limits, multi-file `EVOLVE-BLOCK` immutability, path scope, local novelty,
//! `ConceptDiscovery`, bytecode quotas, authorship compliance) and profiler hotspot attachment.

use std::time::Duration;

use crate::code::diff_novelty::{LARGE_CANDIDATE_BYTES, changed_region_structural_ratio};
use crate::code::novelty::{detect_new_versioned_symbols, weighted_structural_change_ratio};
use crate::code::{has_evolve_blocks, immutable_regions_identical};
use crate::config::ComplianceMode;
use crate::eval::{
    AuthorshipAudit, audit_code_authorship_and_blobs, parse_staged_json_hotspots,
    profile_python_script, py_spy_available,
};
use crate::model::{EvalReport, PreGateVerdict, Program, Proposal, SandboxHandle, VariationOpKind};
use crate::workspace::check_scope_violations;

use super::Governor;
use super::gate_diagnostics::{
    GateDiagnosticEntry, GateSeverity, PreGateAccumulator, PreGateReport,
    cached_parent_bytecode_audit, collect_python_files_from_program,
    collect_python_files_from_proposal, measure_proposal_diff_lines, proposal_is_literal_only,
};

impl Governor {
    /// Runs all PreGate checks and returns a structured [`PreGateReport`] containing
    /// the verdict, soft warnings, machine-readable [`GateDiagnosticEntry`] items, and
    /// measured-gain hints.
    #[must_use]
    pub fn pre_gate_report(&self, proposal: &Proposal, parent: Option<&Program>) -> PreGateReport {
        self.pre_gate_report_with_audit(proposal, parent, None)
    }

    /// Runs all PreGate checks, optionally reusing a precomputed bytecode audit report,
    /// and returns a structured [`PreGateReport`].
    #[must_use]
    pub fn pre_gate_report_with_audit(
        &self,
        proposal: &Proposal,
        parent: Option<&Program>,
        precomputed_audit: Option<&super::bytecode_audit::BytecodeAuditReport>,
    ) -> PreGateReport {
        let mut acc = PreGateAccumulator::default();
        let total_bytes: usize = if !proposal.candidate_files.is_empty() {
            proposal.candidate_files.values().map(String::len).sum()
        } else {
            proposal.proposed_code.len()
        };
        if self.config.prompt.max_code_length > 0
            && total_bytes > self.config.prompt.max_code_length
        {
            let max_len = self.config.prompt.max_code_length;
            let parent_bytes = parent.map(|p| {
                if !p.candidate_files.is_empty() {
                    p.candidate_files.values().map(String::len).sum::<usize>()
                } else {
                    p.code.len()
                }
            });
            acc.push_reject(
                format!("code length {total_bytes} exceeds max_code_length {max_len}"),
                GateDiagnosticEntry {
                    gate: "code_length".to_owned(),
                    severity: GateSeverity::HardReject,
                    metric: "total_bytes".to_owned(),
                    observed: total_bytes.to_string(),
                    threshold: format!("<= {max_len}"),
                    parent_baseline: parent_bytes.map(|b| b.to_string()),
                    remediation_hint: format!(
                        "reduce candidate size below {max_len} bytes or raise prompt.max_code_length"
                    ),
                    config_key: "prompt.max_code_length".to_owned(),
                    required_delta_to_pass: Some(total_bytes.saturating_sub(max_len) as f64),
                },
            );
        }

        let is_tpe_trial = proposal.effective_tpe_trial_id().is_some();
        let reference_parent = parent.or_else(|| self.best_program());
        if !is_tpe_trial
            && proposal.effective_require_structural_change()
            && let Some(p) = reference_parent
        {
            if proposal_is_literal_only(p, proposal) {
                acc.push_reject(
                    "literal-only tweaks are blocked during architectural_pivot mode; change the algorithm, data structure, or control flow"
                        .to_owned(),
                    GateDiagnosticEntry {
                        gate: "architectural_pivot".to_owned(),
                        severity: GateSeverity::HardReject,
                        metric: "literal_only_diff".to_owned(),
                        observed: "true".to_owned(),
                        threshold: "false".to_owned(),
                        parent_baseline: Some(p.id.to_string()),
                        remediation_hint: "change the algorithm, data structure, or control flow rather than tweaking constants".to_owned(),
                        config_key: "dream.min_structural_change_ratio".to_owned(),
                        required_delta_to_pass: Some(self.config.dream.min_structural_change_ratio),
                    },
                );
            } else {
                let global_ratio = weighted_structural_change_ratio(
                    &p.candidate_files,
                    &p.code,
                    &proposal.candidate_files,
                    &proposal.proposed_code,
                    &p.language,
                );
                let ratio =
                    if total_bytes > LARGE_CANDIDATE_BYTES || proposal.candidate_files.len() > 1 {
                        let region_ratio = changed_region_structural_ratio(
                            &p.candidate_files,
                            &p.code,
                            &proposal.candidate_files,
                            &proposal.proposed_code,
                            &p.language,
                        );
                        global_ratio.max(region_ratio)
                    } else {
                        global_ratio
                    };
                let min_ratio = self.config.dream.min_structural_change_ratio;
                if min_ratio > 0.0 && ratio < min_ratio {
                    acc.push_reject(
                        format!(
                            "structural change ratio {ratio:.3} is below min_structural_change_ratio {min_ratio:.3} during architectural_pivot mode"
                        ),
                        GateDiagnosticEntry {
                            gate: "architectural_pivot".to_owned(),
                            severity: GateSeverity::HardReject,
                            metric: "structural_change_ratio".to_owned(),
                            observed: format!("{ratio:.3}"),
                            threshold: format!(">= {min_ratio:.3}"),
                            parent_baseline: Some(p.id.to_string()),
                            remediation_hint: format!(
                                "make a larger structural rewrite (>= {min_ratio:.3}) or lower dream.min_structural_change_ratio"
                            ),
                            config_key: "dream.min_structural_change_ratio".to_owned(),
                            required_delta_to_pass: Some((min_ratio - ratio).max(0.0)),
                        },
                    );
                }
            }
        }

        // Anti-version-identifier naming guard: block newly introduced versioned symbols
        // even when `parent_id == None` (for all non-Seed proposals).
        let diff_base = parent.or_else(|| {
            (proposal.variation_op != VariationOpKind::Seed)
                .then_some(reference_parent)
                .flatten()
        });
        if proposal.variation_op != VariationOpKind::Seed {
            let lang = diff_base
                .map(|p| p.language.as_str())
                .or(self.config.language.as_deref())
                .unwrap_or("python");
            let base_code = diff_base.map_or("", |p| p.code.as_str());
            let mut bad_syms =
                detect_new_versioned_symbols(base_code, &proposal.proposed_code, lang);
            for (path, child_src) in &proposal.candidate_files {
                let old_src = diff_base
                    .and_then(|p| p.candidate_files.get(path))
                    .map_or("", String::as_str);
                bad_syms.extend(detect_new_versioned_symbols(old_src, child_src, lang));
            }
            bad_syms.sort();
            bad_syms.dedup();
            if !bad_syms.is_empty() {
                let joined = bad_syms.join(", ");
                acc.push_reject(
                    format!(
                        "versioned symbol identifiers are forbidden (use descriptive semantic names instead of _v1/_v2): {joined}"
                    ),
                    GateDiagnosticEntry {
                        gate: "anti_version".to_owned(),
                        severity: GateSeverity::HardReject,
                        metric: "versioned_symbols".to_owned(),
                        observed: joined,
                        threshold: "0 versioned symbols".to_owned(),
                        parent_baseline: diff_base.map(|p| p.id.to_string()),
                        remediation_hint: "rename newly introduced versioned symbols to descriptive semantic names (built-in non-configurable naming invariant)".to_owned(),
                        config_key: "invariant.anti_version_identifiers".to_owned(),
                        required_delta_to_pass: Some(bad_syms.len() as f64),
                    },
                );
            }
        }

        // Enforce ScopePolicy::{max_changed_lines, max_diff_ratio} when configured.
        if let Some(p) = diff_base
            && (self.config.scope.max_changed_lines.is_some()
                || self.config.scope.max_diff_ratio.is_some())
        {
            let (changed_lines, base_lines) = measure_proposal_diff_lines(p, proposal);
            if let Some(max_lines) = self.config.scope.max_changed_lines
                && changed_lines > max_lines
            {
                acc.push_reject(
                    format!(
                        "scope violation: changed lines {changed_lines} exceeds max_changed_lines {max_lines}"
                    ),
                    GateDiagnosticEntry {
                        gate: "scope".to_owned(),
                        severity: GateSeverity::HardReject,
                        metric: "changed_lines".to_owned(),
                        observed: changed_lines.to_string(),
                        threshold: format!("<= {max_lines}"),
                        parent_baseline: Some(format!("{base_lines} lines")),
                        remediation_hint: format!(
                            "keep edits within {max_lines} changed lines or raise scope.max_changed_lines"
                        ),
                        config_key: "scope.max_changed_lines".to_owned(),
                        required_delta_to_pass: Some(changed_lines.saturating_sub(max_lines) as f64),
                    },
                );
            }
            if let Some(max_ratio) = self.config.scope.max_diff_ratio
                && max_ratio.is_finite()
            {
                let ratio = changed_lines as f64 / base_lines.max(1) as f64;
                if ratio > max_ratio {
                    acc.push_reject(
                        format!(
                            "scope violation: diff ratio {ratio:.3} exceeds max_diff_ratio {max_ratio:.3}"
                        ),
                        GateDiagnosticEntry {
                            gate: "scope".to_owned(),
                            severity: GateSeverity::HardReject,
                            metric: "diff_ratio".to_owned(),
                            observed: format!("{ratio:.3}"),
                            threshold: format!("<= {max_ratio:.3}"),
                            parent_baseline: Some(format!("{base_lines} lines")),
                            remediation_hint: format!(
                                "narrow diff below {max_ratio:.3} or raise scope.max_diff_ratio"
                            ),
                            config_key: "scope.max_diff_ratio".to_owned(),
                            required_delta_to_pass: Some((ratio - max_ratio).max(0.0)),
                        },
                    );
                }
            }
        }

        // Enforce EVOLVE-BLOCK immutability across both entrypoint code and EVERY candidate_file.
        if self.config.scope.enforce_evolve_blocks
            && let Some(p) = parent
        {
            if has_evolve_blocks(&p.code) {
                let child_entry = if !proposal.proposed_code.is_empty() {
                    proposal.proposed_code.as_str()
                } else {
                    proposal
                        .entrypoint_path
                        .as_deref()
                        .or(p.entrypoint_path.as_deref())
                        .and_then(|ep| proposal.candidate_files.get(ep))
                        .map_or("", String::as_str)
                };
                if !immutable_regions_identical(&p.code, child_entry) {
                    acc.push_reject(
                        "EVOLVE-BLOCK immutable regions were modified".to_owned(),
                        GateDiagnosticEntry {
                            gate: "evolve_block".to_owned(),
                            severity: GateSeverity::HardReject,
                            metric: "immutable_regions_modified".to_owned(),
                            observed: "entrypoint".to_owned(),
                            threshold: "identical outside EVOLVE-BLOCK".to_owned(),
                            parent_baseline: Some(p.id.to_string()),
                            remediation_hint:
                                "edit only inside EVOLVE-BLOCK-START..EVOLVE-BLOCK-END markers"
                                    .to_owned(),
                            config_key: "scope.enforce_evolve_blocks".to_owned(),
                            required_delta_to_pass: None,
                        },
                    );
                }
            }
            for (path, parent_src) in &p.candidate_files {
                if !has_evolve_blocks(parent_src) {
                    continue;
                }
                let child_src = proposal
                    .candidate_files
                    .get(path)
                    .map(String::as_str)
                    .or_else(|| {
                        (proposal.entrypoint_path.as_deref() == Some(path.as_str()))
                            .then_some(proposal.proposed_code.as_str())
                    });
                if child_src.is_none_or(|c| !immutable_regions_identical(parent_src, c)) {
                    acc.push_reject(
                        format!("EVOLVE-BLOCK immutable regions were modified in {path}"),
                        GateDiagnosticEntry {
                            gate: "evolve_block".to_owned(),
                            severity: GateSeverity::HardReject,
                            metric: "immutable_regions_modified".to_owned(),
                            observed: path.clone(),
                            threshold: "identical outside EVOLVE-BLOCK".to_owned(),
                            parent_baseline: Some(p.id.to_string()),
                            remediation_hint: format!(
                                "preserve frozen code outside EVOLVE-BLOCK markers in {path}"
                            ),
                            config_key: "scope.enforce_evolve_blocks".to_owned(),
                            required_delta_to_pass: None,
                        },
                    );
                }
            }
        }

        // Enforce ScopePolicy path rules across ALL candidate_files and target/entrypoint path.
        let mut scope_paths: Vec<String> = proposal.candidate_files.keys().cloned().collect();
        if let Some(target) = proposal.effective_target_file()
            && !target.is_empty()
            && !scope_paths.iter().any(|p| p == target)
        {
            scope_paths.push(target.to_owned());
        }
        if !scope_paths.is_empty() {
            let violations = check_scope_violations(
                &scope_paths,
                &self.config.scope,
                self.profile.strict_empty_scope,
            );
            if !violations.is_empty() {
                let joined = violations.join(", ");
                acc.push_reject(
                    format!("scope violation: {joined}"),
                    GateDiagnosticEntry {
                        gate: "scope".to_owned(),
                        severity: GateSeverity::HardReject,
                        metric: "path_violations".to_owned(),
                        observed: joined,
                        threshold: "within scope.allowed_paths and outside scope.forbidden_paths"
                            .to_owned(),
                        parent_baseline: None,
                        remediation_hint: "restrict edits to configured scope.allowed_paths"
                            .to_owned(),
                        config_key: "scope.allowed_paths".to_owned(),
                        required_delta_to_pass: Some(violations.len() as f64),
                    },
                );
            }
        }

        // Local novelty gate: exact SHA-256 duplicate is hard-rejected unless explicit retest,
        // unevaluated pending seed, or `database.disable_novelty_gate = true`; non-exact checks
        // also skip on `NoveltyPolicy::Bypass` and emit soft Warnings when `soft_novelty_gate = true`.
        self.check_novelty_gate(proposal, parent, is_tpe_trial, &mut acc);

        // Enforce AHE ChangeManifest presence and validity when `metrology.enforce_change_manifest` is enabled.
        // Never allow `tpe_trial_id` to bypass manifest, safety, or compliance gates.
        if self.config.metrology.enforce_change_manifest
            && proposal.variation_op != VariationOpKind::Seed
        {
            match proposal.metadata.get("change_manifest") {
                Some(raw_manifest) => {
                    match serde_json::from_value::<super::attribution::ChangeManifest>(
                        raw_manifest.clone(),
                    ) {
                        Ok(manifest) => {
                            if let Err(err) = manifest.validate() {
                                acc.push_reject(
                                    format!("invalid change_manifest: {err}"),
                                    GateDiagnosticEntry {
                                        gate: "change_manifest".to_owned(),
                                        severity: GateSeverity::HardReject,
                                        metric: "change_manifest".to_owned(),
                                        observed: err,
                                        threshold: "valid ChangeManifest".to_owned(),
                                        parent_baseline: None,
                                        remediation_hint: "supply target_phase_or_cluster, predicted_metric, and causal_mechanism".to_owned(),
                                        config_key: "metrology.enforce_change_manifest".to_owned(),
                                        required_delta_to_pass: None,
                                    },
                                );
                            }
                        }
                        Err(err) => {
                            acc.push_reject(
                                format!("invalid change_manifest payload: {err}"),
                                GateDiagnosticEntry {
                                    gate: "change_manifest".to_owned(),
                                    severity: GateSeverity::HardReject,
                                    metric: "change_manifest".to_owned(),
                                    observed: err.to_string(),
                                    threshold: "valid ChangeManifest JSON".to_owned(),
                                    parent_baseline: None,
                                    remediation_hint:
                                        "fix JSON schema for metadata.change_manifest".to_owned(),
                                    config_key: "metrology.enforce_change_manifest".to_owned(),
                                    required_delta_to_pass: None,
                                },
                            );
                        }
                    }
                }
                None => {
                    acc.push_reject(
                        "change_manifest gate rejected: missing change_manifest metadata while metrology.enforce_change_manifest is enabled".to_owned(),
                        GateDiagnosticEntry {
                            gate: "change_manifest".to_owned(),
                            severity: GateSeverity::HardReject,
                            metric: "change_manifest".to_owned(),
                            observed: "missing".to_owned(),
                            threshold: "present".to_owned(),
                            parent_baseline: None,
                            remediation_hint: "attach metadata.change_manifest or set metrology.enforce_change_manifest = false".to_owned(),
                            config_key: "metrology.enforce_change_manifest".to_owned(),
                            required_delta_to_pass: None,
                        },
                    );
                }
            }
        }

        // Stage-aware ConceptDiscovery gate + advisory-only aspiration target diagnostics.
        self.check_concept_discovery_gate(proposal, reference_parent, is_tpe_trial, &mut acc);

        // Parent-relative tiered CPython bytecode & page-fault anti-pattern audit.
        // Syntax errors remain hard rejects (including for TPE trials); soft quotas feed `soft_margins`.
        self.check_bytecode_gate(proposal, reference_parent, precomputed_audit, &mut acc);

        // Make.fun authorship & packed-blob compliance pre-gate.
        self.check_compliance_gate(proposal, &mut acc);

        acc.finish()
    }

    pub(super) fn run_pre_gate(
        &self,
        proposal: &Proposal,
        parent: Option<&Program>,
    ) -> PreGateVerdict {
        self.pre_gate_report(proposal, parent).verdict
    }

    /// Runs static, structural, novelty, manifest, `ConceptDiscovery`, bytecode, and compliance
    /// pre-gate checks, optionally reusing a precomputed [`super::bytecode_audit::BytecodeAuditReport`].
    #[cfg(test)]
    pub(super) fn pre_gate_check_with_audit(
        &self,
        proposal: &Proposal,
        parent: Option<&Program>,
        precomputed_audit: Option<&super::bytecode_audit::BytecodeAuditReport>,
    ) -> PreGateVerdict {
        self.pre_gate_report_with_audit(proposal, parent, precomputed_audit)
            .verdict
    }

    fn check_concept_discovery_gate(
        &self,
        proposal: &Proposal,
        reference_parent: Option<&Program>,
        is_tpe_trial: bool,
        acc: &mut PreGateAccumulator,
    ) {
        if is_tpe_trial || proposal.variation_op == VariationOpKind::Seed {
            return;
        }
        // Emit advisory-only aspiration gap note when configured (never triggers lockdown).
        if let Some(asp_ms) = self.config.metrology.aspiration_target_ms {
            let inc_ms = self
                .task_profile
                .as_ref()
                .and_then(|tp| tp.incumbent_steady_ms)
                .or_else(|| {
                    self.best_program()
                        .and_then(|p| p.eval_report.as_ref())
                        .and_then(|r| r.measurements.runtime_ms)
                });
            let dual = super::supernet::compute_dual_eta(
                inc_ms,
                self.config.metrology.rival_steady_ms,
                Some(asp_ms),
            );
            if let Some(eta_asp) = dual.eta_aspiration
                && eta_asp > super::supernet::ALGORITHMIC_GAP_THRESHOLD
            {
                let note = dual.aspiration_note.unwrap_or_else(|| {
                    format!("advisory eta_aspiration={eta_asp:.2}x (advisory only)")
                });
                acc.push_warn(
                    note,
                    GateDiagnosticEntry {
                        gate: "aspiration_advisory".to_owned(),
                        severity: GateSeverity::Warning,
                        metric: "eta_aspiration".to_owned(),
                        observed: format!("{eta_asp:.2}x"),
                        threshold: format!(
                            "<= {:.2}x (advisory only; eta_rival={})",
                            super::supernet::ALGORITHMIC_GAP_THRESHOLD,
                            dual.eta_rival
                                .map_or_else(|| "none".to_owned(), |e| format!("{e:.2}x"))
                        ),
                        parent_baseline: inc_ms.map(|m| format!("{m:.3}ms")),
                        remediation_hint: "aspiration_target_ms is advisory only and never blocks candidates; set metrology.rival_steady_ms to gate ConceptDiscovery".to_owned(),
                        config_key: "metrology.aspiration_target_ms".to_owned(),
                        required_delta_to_pass: None,
                    },
                );
            }
        }

        let in_concept_discovery = self
            .task_profile
            .as_ref()
            .is_some_and(|tp| tp.supernet_tier == super::supernet::SupernetTier::ConceptDiscovery);
        if !in_concept_discovery {
            return;
        }

        let eta_rival_str = self
            .task_profile
            .as_ref()
            .and_then(|tp| tp.gap_ratio_eta)
            .map_or_else(|| "unknown".to_owned(), |e| format!("{e:.2}x"));

        if !self.plan_search.has_sketches() {
            acc.push_reject(
                "concept_discovery ideation gate: submit >= 3 distinct first-order observations before evaluating candidate code".to_owned(),
                GateDiagnosticEntry {
                    gate: "concept_discovery".to_owned(),
                    severity: GateSeverity::HardReject,
                    metric: "plan_search_observations".to_owned(),
                    observed: self.plan_search.observations.len().to_string(),
                    threshold: format!(">= {}", super::supernet::MIN_FIRST_ORDER_OBSERVATIONS),
                    parent_baseline: Some(format!("eta_rival={eta_rival_str}")),
                    remediation_hint: "call brachis_evolve(action=\"submit_observations\") with >= 3 distinct observations before coding in ConceptDiscovery".to_owned(),
                    config_key: "metrology.rival_steady_ms".to_owned(),
                    required_delta_to_pass: Some(
                        super::supernet::MIN_FIRST_ORDER_OBSERVATIONS
                            .saturating_sub(self.plan_search.observations.len())
                            as f64,
                    ),
                },
            );
        }

        if let Some(p) = reference_parent
            && proposal_is_literal_only(p, proposal)
        {
            let used = self.recent_consecutive_literal_tweaks();
            let quota = self.config.metrology.concept_literal_quota;
            if used < quota {
                acc.push_warn(
                    format!(
                        "concept_discovery advisory: literal-only tweak {}/{quota} allowed within concept_literal_quota",
                        used + 1
                    ),
                    GateDiagnosticEntry {
                        gate: "concept_discovery".to_owned(),
                        severity: GateSeverity::Warning,
                        metric: "consecutive_literal_tweaks".to_owned(),
                        observed: format!("{}/{quota}", used + 1),
                        threshold: format!("<= {quota}"),
                        parent_baseline: Some(p.id.to_string()),
                        remediation_hint: format!(
                            "literal tweak allowed ({} remaining before structural pivot enforcement); tune metrology.concept_literal_quota",
                            quota.saturating_sub(used + 1)
                        ),
                        config_key: "metrology.concept_literal_quota".to_owned(),
                        required_delta_to_pass: None,
                    },
                );
            } else {
                acc.push_reject(
                    format!(
                        "concept_discovery lockdown: literal-only tweak quota exhausted ({used}/{quota} consecutive literal-only tweaks) while eta_rival={eta_rival_str} > 1.35x; propose a macro algorithmic pivot"
                    ),
                    GateDiagnosticEntry {
                        gate: "concept_discovery".to_owned(),
                        severity: GateSeverity::HardReject,
                        metric: "consecutive_literal_tweaks".to_owned(),
                        observed: used.to_string(),
                        threshold: format!("< {quota}"),
                        parent_baseline: Some(p.id.to_string()),
                        remediation_hint: "propose a structural/algorithmic pivot or raise metrology.concept_literal_quota".to_owned(),
                        config_key: "metrology.concept_literal_quota".to_owned(),
                        required_delta_to_pass: Some((used.saturating_sub(quota) + 1) as f64),
                    },
                );
            }
        }

        let require_delta = self.config.metrology.require_semantic_delta;
        match proposal.metadata.get("semantic_delta") {
            Some(raw_delta) => {
                match serde_json::from_value::<super::supernet::SemanticDelta>(raw_delta.clone()) {
                    Ok(delta) => {
                        if !delta.is_valid_structural() {
                            let msg = "concept_discovery semantic_delta rejected: from_mechanism and to_mechanism must be non-empty and distinct".to_owned();
                            let entry = GateDiagnosticEntry {
                                gate: "concept_discovery".to_owned(),
                                severity: if require_delta {
                                    GateSeverity::HardReject
                                } else {
                                    GateSeverity::Warning
                                },
                                metric: "semantic_delta".to_owned(),
                                observed: format!(
                                    "{} -> {}",
                                    delta.from_mechanism, delta.to_mechanism
                                ),
                                threshold: "non-empty distinct from_mechanism -> to_mechanism"
                                    .to_owned(),
                                parent_baseline: Some(format!("eta_rival={eta_rival_str}")),
                                remediation_hint: "provide distinct from_mechanism and to_mechanism or keep metrology.require_semantic_delta = false".to_owned(),
                                config_key: "metrology.require_semantic_delta".to_owned(),
                                required_delta_to_pass: None,
                            };
                            if require_delta {
                                acc.push_reject(msg, entry);
                            } else {
                                acc.push_warn(msg, entry);
                            }
                        }
                    }
                    Err(err) => {
                        let msg = format!("invalid semantic_delta payload: {err}");
                        let entry = GateDiagnosticEntry {
                            gate: "concept_discovery".to_owned(),
                            severity: if require_delta {
                                GateSeverity::HardReject
                            } else {
                                GateSeverity::Warning
                            },
                            metric: "semantic_delta".to_owned(),
                            observed: err.to_string(),
                            threshold: "valid SemanticDelta JSON".to_owned(),
                            parent_baseline: Some(format!("eta_rival={eta_rival_str}")),
                            remediation_hint: "fix metadata.semantic_delta fields or keep metrology.require_semantic_delta = false".to_owned(),
                            config_key: "metrology.require_semantic_delta".to_owned(),
                            required_delta_to_pass: None,
                        };
                        if require_delta {
                            acc.push_reject(msg, entry);
                        } else {
                            acc.push_warn(msg, entry);
                        }
                    }
                }
            }
            None => {
                let msg = if require_delta {
                    "concept_discovery lockdown: missing semantic_delta metadata describing from_mechanism -> to_mechanism".to_owned()
                } else {
                    "concept_discovery advisory: semantic_delta metadata not provided (optional unless metrology.require_semantic_delta = true)".to_owned()
                };
                let entry = GateDiagnosticEntry {
                    gate: "concept_discovery".to_owned(),
                    severity: if require_delta {
                        GateSeverity::HardReject
                    } else {
                        GateSeverity::Warning
                    },
                    metric: "semantic_delta".to_owned(),
                    observed: "missing".to_owned(),
                    threshold: if require_delta {
                        "required".to_owned()
                    } else {
                        "recommended (optional)".to_owned()
                    },
                    parent_baseline: Some(format!("eta_rival={eta_rival_str}")),
                    remediation_hint: "attach metadata.semantic_delta with from_mechanism -> to_mechanism, or configure metrology.require_semantic_delta".to_owned(),
                    config_key: "metrology.require_semantic_delta".to_owned(),
                    required_delta_to_pass: None,
                };
                if require_delta {
                    acc.push_reject(msg, entry);
                } else {
                    acc.push_warn(msg, entry);
                }
            }
        }
    }

    fn check_bytecode_gate(
        &self,
        proposal: &Proposal,
        reference_parent: Option<&Program>,
        precomputed_audit: Option<&super::bytecode_audit::BytecodeAuditReport>,
        acc: &mut PreGateAccumulator,
    ) {
        if proposal.variation_op == VariationOpKind::Seed {
            return;
        }
        let py_files = collect_python_files_from_proposal(proposal);
        if py_files.is_empty() {
            return;
        }
        // Demote non-syntax bytecode quota findings to soft signed margins in `soft_gate.rs`;
        // syntax errors remain unconditional hard rejects inside `evaluate_bytecode_policy_with_parent`.
        let enforce_hard = false;
        let py_bin = self
            .config
            .evaluator
            .python_bin
            .as_deref()
            .unwrap_or("python3");
        let owned_audit;
        let bc_report = if let Some(audit) = precomputed_audit {
            audit
        } else {
            owned_audit = super::bytecode_audit::audit_python_sources(
                &py_files,
                py_bin,
                Duration::from_secs(5),
            );
            &owned_audit
        };

        let parent_audit = reference_parent.and_then(|p| {
            let parent_py = collect_python_files_from_program(p);
            if parent_py.is_empty() {
                None
            } else {
                Some(cached_parent_bytecode_audit(
                    p.id,
                    &parent_py,
                    py_bin,
                    Duration::from_secs(5),
                ))
            }
        });

        let policy = super::bytecode_audit::TieredBytecodePolicy::from_metrology(
            &self.config.metrology,
            enforce_hard,
        );
        let verdict = super::bytecode_audit::evaluate_bytecode_policy_with_parent(
            bc_report,
            parent_audit.as_ref(),
            &policy,
        );
        if verdict.require_measured_gain {
            acc.require_measured_gain = true;
        }
        for err in verdict.hard_violations {
            acc.reasons.push(format!("bytecode gate rejected: {err}"));
        }
        for warn in verdict.warnings {
            acc.warnings.push(format!("bytecode gate warning: {warn}"));
        }
        acc.diagnostics.extend(verdict.diagnostics);
        acc.soft_margins.extend(verdict.soft_margins);
    }

    fn check_compliance_gate(&self, proposal: &Proposal, acc: &mut PreGateAccumulator) {
        if self.config.evaluator.compliance_mode == ComplianceMode::Off {
            return;
        }
        let audit = self.audit_proposal_compliance(proposal);
        let strict_enforce = match self.config.evaluator.compliance_mode {
            ComplianceMode::MakefunStrict => true,
            ComplianceMode::Auto => {
                self.config.evaluator.makefun_manifest.is_some()
                    || self
                        .config
                        .workspace_dir
                        .to_string_lossy()
                        .to_ascii_lowercase()
                        .contains("make.fun")
                    || self.config.evaluator_file.as_ref().is_some_and(|p| {
                        p.to_string_lossy()
                            .to_ascii_lowercase()
                            .contains("make.fun")
                    })
            }
            ComplianceMode::Off => false,
        };
        let findings_str = audit.findings.join("; ");
        let observed = format!(
            "{:.3} (byte={:.3}, line={:.3})",
            audit.estimated_authorship_ratio,
            audit.byte_authorship_ratio,
            audit.line_authorship_ratio
        );
        if strict_enforce
            && audit.has_marshal_or_blob_loader
            && audit.estimated_authorship_ratio < 0.35
        {
            acc.push_reject(
                format!(
                    "compliance gate rejected: packed/marshal loader drops estimated_authorship_ratio to {:.1}% (< 35.0% Make.fun threshold): {findings_str}",
                    audit.estimated_authorship_ratio * 100.0,
                ),
                GateDiagnosticEntry {
                    gate: "compliance".to_owned(),
                    severity: GateSeverity::HardReject,
                    metric: "estimated_authorship_ratio".to_owned(),
                    observed,
                    threshold: ">= 0.350".to_owned(),
                    parent_baseline: None,
                    remediation_hint: format!(
                        "replace marshal/compressed/exec loaders with readable human-authored code ({findings_str})"
                    ),
                    config_key: "evaluator.compliance_mode".to_owned(),
                    required_delta_to_pass: Some((0.35 - audit.estimated_authorship_ratio).max(0.0)),
                },
            );
        } else if audit.has_marshal_or_blob_loader || audit.has_generated_header {
            acc.push_warn(
                format!(
                    "compliance gate warning: authorship/blob finding (estimated_authorship_ratio={:.1}%): {findings_str}",
                    audit.estimated_authorship_ratio * 100.0,
                ),
                GateDiagnosticEntry {
                    gate: "compliance".to_owned(),
                    severity: GateSeverity::Warning,
                    metric: "estimated_authorship_ratio".to_owned(),
                    observed,
                    threshold: ">= 0.350 (advisory outside makefun_strict)".to_owned(),
                    parent_baseline: None,
                    remediation_hint: format!(
                        "remove generated headers or packed/marshal loaders ({findings_str})"
                    ),
                    config_key: "evaluator.compliance_mode".to_owned(),
                    required_delta_to_pass: Some((0.35 - audit.estimated_authorship_ratio).max(0.0)),
                },
            );
        }
    }

    /// Runs static authorship & packed-blob compliance audit on `proposal`.
    #[must_use]
    pub fn audit_proposal_compliance(&self, proposal: &Proposal) -> AuthorshipAudit {
        audit_code_authorship_and_blobs(&proposal.candidate_files, &proposal.proposed_code)
    }

    pub(super) fn attach_profiler_hotspots(
        &self,
        report: &mut EvalReport,
        sandbox: Option<&SandboxHandle>,
    ) {
        if let Some(raw) = report.evidence.raw_json.as_ref()
            && let Ok(raw_s) = serde_json::to_string(raw)
            && let Ok(summary) = parse_staged_json_hotspots(&raw_s)
            && !summary.hotspots.is_empty()
        {
            report
                .evidence
                .trace_summary
                .get_or_insert_with(|| summary.to_prompt_summary());
            if let Ok(js) = serde_json::to_string(&summary) {
                report
                    .evidence
                    .artifacts
                    .insert("profiler_hotspots".to_owned(), js);
            }
            return;
        }
        let py_bin = self
            .config
            .evaluator
            .python_bin
            .as_deref()
            .unwrap_or("python3");
        if let Some(eval_file) = self.config.evaluator_file.as_ref()
            && eval_file.extension().and_then(|e| e.to_str()) == Some("py")
            && let Ok(summary) = profile_python_script(
                py_bin,
                eval_file,
                sandbox.map(|h| h.worktree_path.as_path()),
                Duration::from_secs(self.config.evaluator.timeout_secs.min(15)),
                py_spy_available(),
            )
            && !summary.hotspots.is_empty()
        {
            report
                .evidence
                .trace_summary
                .get_or_insert_with(|| summary.to_prompt_summary());
            if let Ok(js) = serde_json::to_string(&summary) {
                report
                    .evidence
                    .artifacts
                    .insert("profiler_hotspots".to_owned(), js);
            }
        }
    }
}
