//! Step 4 (`PreGate`) static checks (length, structural pivot ratio, anti-version symbol guard,
//! scope diff limits, multi-file `EVOLVE-BLOCK` immutability, path scope, local novelty) and
//! profiler hotspot attachment.

use std::time::Duration;

use similar::TextDiff;

use crate::code::diff_novelty::{LARGE_CANDIDATE_BYTES, changed_region_structural_ratio};
use crate::code::novelty::{
    canonical_candidate_text, detect_new_versioned_symbols, is_literal_only_diff,
    weighted_structural_change_ratio,
};
use crate::code::{has_evolve_blocks, immutable_regions_identical};
use crate::config::ComplianceMode;
use crate::eval::{
    AuthorshipAudit, audit_code_authorship_and_blobs, parse_staged_json_hotspots,
    profile_python_script, py_spy_available,
};
use crate::model::{EvalReport, PreGateVerdict, Program, Proposal, SandboxHandle, VariationOpKind};
use crate::traits::ArchiveIndex;
use crate::workspace::check_scope_violations;

use super::Governor;

impl Governor {
    pub(super) fn run_pre_gate(
        &self,
        proposal: &Proposal,
        parent: Option<&Program>,
    ) -> PreGateVerdict {
        self.pre_gate_check_with_audit(proposal, parent, None)
    }

    /// Runs static, structural, novelty, manifest, `ConceptDiscovery`, bytecode, and compliance
    /// pre-gate checks, optionally reusing a precomputed [`super::bytecode_audit::BytecodeAuditReport`].
    pub(super) fn pre_gate_check_with_audit(
        &self,
        proposal: &Proposal,
        parent: Option<&Program>,
        precomputed_audit: Option<&super::bytecode_audit::BytecodeAuditReport>,
    ) -> PreGateVerdict {
        let mut reasons = Vec::new();
        let total_bytes: usize = if !proposal.candidate_files.is_empty() {
            proposal.candidate_files.values().map(String::len).sum()
        } else {
            proposal.proposed_code.len()
        };
        if self.config.prompt.max_code_length > 0
            && total_bytes > self.config.prompt.max_code_length
        {
            reasons.push(format!(
                "code length {total_bytes} exceeds max_code_length {}",
                self.config.prompt.max_code_length
            ));
        }

        let is_tpe_trial = proposal.effective_tpe_trial_id().is_some();
        let reference_parent = parent.or_else(|| self.best_program());
        if !is_tpe_trial
            && proposal.effective_require_structural_change()
            && let Some(p) = reference_parent
        {
            if proposal_is_literal_only(p, proposal) {
                reasons.push(
                    "literal-only tweaks are blocked during architectural_pivot mode; change the algorithm, data structure, or control flow"
                        .to_owned(),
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
                    reasons.push(format!(
                        "structural change ratio {ratio:.3} is below min_structural_change_ratio {min_ratio:.3} during architectural_pivot mode"
                    ));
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
                reasons.push(format!(
                    "versioned symbol identifiers are forbidden (use descriptive semantic names instead of _v1/_v2): {}",
                    bad_syms.join(", ")
                ));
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
                reasons.push(format!(
                    "scope violation: changed lines {changed_lines} exceeds max_changed_lines {max_lines}"
                ));
            }
            if let Some(max_ratio) = self.config.scope.max_diff_ratio
                && max_ratio.is_finite()
            {
                let ratio = changed_lines as f64 / base_lines.max(1) as f64;
                if ratio > max_ratio {
                    reasons.push(format!(
                        "scope violation: diff ratio {ratio:.3} exceeds max_diff_ratio {max_ratio:.3}"
                    ));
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
                    reasons.push("EVOLVE-BLOCK immutable regions were modified".to_owned());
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
                    reasons.push(format!(
                        "EVOLVE-BLOCK immutable regions were modified in {path}"
                    ));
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
                reasons.push(format!("scope violation: {}", violations.join(", ")));
            }
        }
        if self.profile.use_local_novelty
            && !is_tpe_trial
            && proposal.variation_op != VariationOpKind::Seed
        {
            let novelty_text = canonical_candidate_text(
                &proposal.proposed_code,
                &proposal.candidate_files,
                proposal.entrypoint_path.as_deref(),
            );
            let is_explicit_retest = proposal
                .metadata
                .get("is_artifact_retest")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            if self.novelty_index.contains_exact(&novelty_text) {
                if !is_explicit_retest {
                    reasons.push("novelty gate rejected: exact SHA-256 duplicate".to_owned());
                }
            } else if !is_explicit_retest
                && (!self.config.database.disable_novelty_gate
                    || proposal.require_structural_change)
            {
                let effective_parent = parent
                    .or_else(|| {
                        proposal
                            .branch_index
                            .and_then(|b| self.dream_engine.branch_grid().get(b))
                            .and_then(|s| s.head_candidate_id.or(s.root_candidate_id))
                            .and_then(|cid| self.archive.get(cid))
                    })
                    .or_else(|| self.best_program());
                // Deduplicated parent/champion refs feed hunk-override checks; extend with recent
                // archive entries for alpha-skeleton clone checks independent of raw MinHash.
                let mut novelty_refs: Vec<(&Program, bool)> = Vec::new();
                if let Some(p) = effective_parent {
                    novelty_refs.push((p, false));
                }
                if let Some(champ) = self.best_program()
                    && !novelty_refs.iter().any(|(r, _)| r.id == champ.id)
                {
                    novelty_refs.push((champ, true));
                }
                const MAX_ALPHA_ARCHIVE_REFS: usize = 256;
                let mut alpha_refs: Vec<&Program> = novelty_refs.iter().map(|(r, _)| *r).collect();
                let mut extra_archive: Vec<&Program> = self
                    .archive
                    .all_programs()
                    .filter(|p| !alpha_refs.iter().any(|r| r.id == p.id))
                    .collect();
                extra_archive.sort_by_key(|p| std::cmp::Reverse((p.iteration_found, p.created_at)));
                extra_archive.truncate(MAX_ALPHA_ARCHIVE_REFS);
                alpha_refs.extend(extra_archive);

                let fallback_lang = self.config.language.as_deref().unwrap_or("python");
                let mut cand_skel_cache: std::collections::BTreeMap<&str, (String, usize)> =
                    std::collections::BTreeMap::new();
                cand_skel_cache.insert(
                    fallback_lang,
                    alpha_normalize_skeleton_with_count(&novelty_text, fallback_lang),
                );
                let mut alpha_rejected = false;
                for ref_prog in alpha_refs {
                    let ref_text = canonical_candidate_text(
                        &ref_prog.code,
                        &ref_prog.candidate_files,
                        ref_prog.entrypoint_path.as_deref(),
                    );
                    let lang = if !ref_prog.language.is_empty() {
                        ref_prog.language.as_str()
                    } else {
                        fallback_lang
                    };
                    let (cand_skel, cand_tok_count) =
                        cand_skel_cache.entry(lang).or_insert_with(|| {
                            alpha_normalize_skeleton_with_count(&novelty_text, lang)
                        });
                    if *cand_tok_count < 8 {
                        continue;
                    }
                    let (ref_alpha_skel, _) = alpha_normalize_skeleton_with_count(&ref_text, lang);
                    if !ref_alpha_skel.is_empty() && ref_alpha_skel == *cand_skel {
                        reasons.push(format!(
                            "novelty gate rejected (vs {}): alpha-renamed/comment/docstring clone",
                            ref_prog.id
                        ));
                        alpha_rejected = true;
                        break;
                    }
                }
                if !alpha_rejected && !self.config.database.disable_novelty_gate {
                    let raw_report = self
                        .novelty_index
                        .check(&novelty_text, proposal.variation_op);
                    if !raw_report.is_novel {
                        // First confirm against the MinHash nearest archived sibling when distinct
                        // from both `effective_parent` and the current champion, so a large hunk
                        // relative to `effective_parent` cannot bypass a clone of an archived
                        // stepping stone.
                        let mut sibling_rejected = false;
                        if let Some(nearest_id) = raw_report.closest_id
                            && effective_parent.is_none_or(|p| p.id != nearest_id)
                            && self.best_program().is_none_or(|c| c.id != nearest_id)
                            && let Some(nearest_prog) = self.archive.get(nearest_id)
                        {
                            let nearest_text = canonical_candidate_text(
                                &nearest_prog.code,
                                &nearest_prog.candidate_files,
                                nearest_prog.entrypoint_path.as_deref(),
                            );
                            let nearest_lang = if !nearest_prog.language.is_empty() {
                                nearest_prog.language.as_str()
                            } else {
                                fallback_lang
                            };
                            let sib_report = self.novelty_index.check_with_hunk(
                                &novelty_text,
                                Some(&nearest_text),
                                proposal.variation_op,
                                nearest_lang,
                            );
                            if !sib_report.is_novel {
                                reasons.push(format!(
                                    "novelty gate rejected (vs {}): near-duplicate clone of archived sibling ({})",
                                    nearest_prog.id, sib_report.reason
                                ));
                                sibling_rejected = true;
                            }
                        }
                        if !sibling_rejected {
                            // Check direct/effective parent with full hunk override; also guard against
                            // comment/whitespace-only or >=128B near-duplicate clones of the Champion
                            // even when a ticket is bound to an older parent.
                            for (ref_prog, is_champion_ref) in novelty_refs {
                                let ref_text = canonical_candidate_text(
                                    &ref_prog.code,
                                    &ref_prog.candidate_files,
                                    ref_prog.entrypoint_path.as_deref(),
                                );
                                let lang = if !ref_prog.language.is_empty() {
                                    ref_prog.language.as_str()
                                } else {
                                    fallback_lang
                                };
                                if is_champion_ref {
                                    let champ_sig =
                                        crate::code::diff_novelty::changed_hunk_signature(
                                            &ref_text,
                                            &novelty_text,
                                            lang,
                                        );
                                    if champ_sig.is_empty() {
                                        reasons.push(format!(
                                            "novelty gate rejected (vs {}): comment/whitespace clone of champion",
                                            ref_prog.id
                                        ));
                                        break;
                                    }
                                    if novelty_text.len() < 128
                                        && !crate::code::diff_novelty::is_large_or_multifile_text(
                                            &novelty_text,
                                        )
                                        && crate::code::novelty::is_literal_only_diff(
                                            &ref_text,
                                            &novelty_text,
                                            lang,
                                        )
                                    {
                                        continue;
                                    }
                                }
                                let report = self.novelty_index.check_with_hunk(
                                    &novelty_text,
                                    Some(&ref_text),
                                    proposal.variation_op,
                                    lang,
                                );
                                if !report.is_novel {
                                    reasons.push(format!(
                                        "novelty gate rejected (vs {}): {}",
                                        ref_prog.id, report.reason
                                    ));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Enforce AHE ChangeManifest presence and validity when `metrology.enforce_change_manifest` is enabled.
        if self.config.metrology.enforce_change_manifest
            && !is_tpe_trial
            && proposal.variation_op != VariationOpKind::Seed
        {
            match proposal.metadata.get("change_manifest") {
                Some(raw_manifest) => {
                    match serde_json::from_value::<super::attribution::ChangeManifest>(
                        raw_manifest.clone(),
                    ) {
                        Ok(manifest) => {
                            if let Err(err) = manifest.validate() {
                                reasons.push(format!("invalid change_manifest: {err}"));
                            }
                        }
                        Err(err) => {
                            reasons.push(format!("invalid change_manifest payload: {err}"));
                        }
                    }
                }
                None => {
                    reasons.push(
                        "change_manifest gate rejected: missing change_manifest metadata while metrology.enforce_change_manifest is enabled".to_owned(),
                    );
                }
            }
        }
        // Stage-aware ConceptDiscovery lockdown: enforce PlanSearch ideation gate,
        // require explicit macro/structural SemanticDelta, and block pure literal diffs.
        if !is_tpe_trial
            && proposal.variation_op != VariationOpKind::Seed
            && self.task_profile.as_ref().is_some_and(|tp| {
                tp.supernet_tier == super::supernet::SupernetTier::ConceptDiscovery
            })
        {
            if !self.plan_search.has_sketches() {
                reasons.push(
                    "concept_discovery ideation gate: submit >= 3 distinct first-order observations before evaluating candidate code".to_owned(),
                );
            }
            if let Some(p) = reference_parent
                && proposal_is_literal_only(p, proposal)
            {
                reasons.push(
                    "concept_discovery lockdown: literal-only tweaks are blocked while gap_ratio_eta > 1.35x; propose a macro algorithmic pivot".to_owned(),
                );
            }
            match proposal.metadata.get("semantic_delta") {
                Some(raw_delta) => {
                    match serde_json::from_value::<super::supernet::SemanticDelta>(
                        raw_delta.clone(),
                    ) {
                        Ok(delta) => {
                            if !delta.is_valid_structural() {
                                reasons.push(
                                    "concept_discovery semantic_delta rejected: from_mechanism and to_mechanism must be non-empty and distinct".to_owned(),
                                );
                            }
                        }
                        Err(err) => {
                            reasons.push(format!("invalid semantic_delta payload: {err}"));
                        }
                    }
                }
                None => {
                    reasons.push(
                        "concept_discovery lockdown: missing semantic_delta metadata describing from_mechanism -> to_mechanism".to_owned(),
                    );
                }
            }
        }
        // Stage-aware CPython 3.13 bytecode & page-fault anti-pattern audit (only for Python candidates).
        if !is_tpe_trial && proposal.variation_op != VariationOpKind::Seed {
            let mut py_files = std::collections::BTreeMap::new();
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
                let name = proposal
                    .effective_target_file()
                    .unwrap_or("main.py")
                    .to_owned();
                py_files.insert(name, proposal.proposed_code.clone());
            }
            if !py_files.is_empty() {
                let is_concept_draft = self.task_profile.as_ref().is_some_and(|tp| {
                    tp.supernet_tier == super::supernet::SupernetTier::ConceptDiscovery
                }) && proposal.branch_index.is_some_and(|b| {
                    self.dream_engine
                        .branch_grid()
                        .get(b)
                        .is_some_and(|s| s.refine_step == 0)
                });
                let enforce_hard = self.config.metrology.enforce_bytecode_quotas
                    && !is_concept_draft
                    && (self.config.preset == crate::config::Preset::MicroKernel
                        || self.task_profile.as_ref().is_some_and(|tp| {
                            tp.supernet_tier == super::supernet::SupernetTier::MicroArchPush
                        })
                        || self.config.metrology.max_compile_tax_bytes.is_some());
                let owned_audit;
                let bc_report = if let Some(audit) = precomputed_audit {
                    audit
                } else {
                    let py_bin = self
                        .config
                        .evaluator
                        .python_bin
                        .as_deref()
                        .unwrap_or("python3");
                    owned_audit = super::bytecode_audit::audit_python_sources(
                        &py_files,
                        py_bin,
                        Duration::from_secs(5),
                    );
                    &owned_audit
                };
                let verdict = super::bytecode_audit::evaluate_bytecode_policy(
                    bc_report,
                    &super::bytecode_audit::BytecodePolicy {
                        enforce_hard,
                        max_hot_locals: 16,
                        forbid_load_fast_check_in_hot: true,
                        max_compile_tax_bytes: self.config.metrology.max_compile_tax_bytes,
                        forbid_raw_split: true,
                        hot_function_names: Vec::new(),
                    },
                );
                for err in verdict.hard_violations {
                    reasons.push(format!("bytecode gate rejected: {err}"));
                }
            }
        }
        // Make.fun authorship & packed-blob compliance pre-gate.
        if self.config.evaluator.compliance_mode != ComplianceMode::Off {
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
            if strict_enforce
                && audit.has_marshal_or_blob_loader
                && audit.estimated_authorship_ratio < 0.35
            {
                reasons.push(format!(
                    "compliance gate rejected: packed/marshal loader drops estimated_authorship_ratio to {:.1}% (< 35.0% Make.fun threshold): {}",
                    audit.estimated_authorship_ratio * 100.0,
                    audit.findings.join("; ")
                ));
            }
        }
        if reasons.is_empty() {
            PreGateVerdict::Pass
        } else {
            PreGateVerdict::Reject { reasons }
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
        if let Some(eval_file) = self.config.evaluator_file.as_ref()
            && eval_file.extension().and_then(|e| e.to_str()) == Some("py")
            && let Ok(summary) = profile_python_script(
                "python3",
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

/// Counts total changed lines and baseline lines across single-file or multi-file proposals,
/// falling back to the entrypoint source when only one side populates `candidate_files`.
fn measure_proposal_diff_lines(parent: &Program, proposal: &Proposal) -> (usize, usize) {
    let diff_pair = |a: &str, b: &str| -> (usize, usize) {
        let mut changed = 0usize;
        for ch in TextDiff::from_lines(a, b).iter_all_changes() {
            if !matches!(ch.tag(), similar::ChangeTag::Equal) {
                changed += 1;
            }
        }
        (changed, a.lines().count())
    };
    if !parent.candidate_files.is_empty() || !proposal.candidate_files.is_empty() {
        let mut keys = std::collections::BTreeSet::new();
        keys.extend(parent.candidate_files.keys().cloned());
        keys.extend(proposal.candidate_files.keys().cloned());
        let fallback_parent_ep = parent
            .candidate_files
            .is_empty()
            .then(|| {
                parent
                    .entrypoint_path
                    .as_deref()
                    .or(proposal.entrypoint_path.as_deref())
            })
            .flatten();
        let fallback_prop_ep = proposal
            .candidate_files
            .is_empty()
            .then(|| {
                proposal
                    .entrypoint_path
                    .as_deref()
                    .or(parent.entrypoint_path.as_deref())
            })
            .flatten();
        let (mut total_changed, mut total_base) = (0usize, 0usize);
        for key in keys {
            let a = parent
                .candidate_files
                .get(&key)
                .map(String::as_str)
                .or_else(|| {
                    (fallback_parent_ep == Some(key.as_str())).then_some(parent.code.as_str())
                })
                .unwrap_or("");
            let b = proposal
                .candidate_files
                .get(&key)
                .map(String::as_str)
                .or_else(|| {
                    (fallback_prop_ep == Some(key.as_str()))
                        .then_some(proposal.proposed_code.as_str())
                })
                .unwrap_or("");
            let (c, bl) = diff_pair(a, b);
            total_changed += c;
            total_base += bl;
        }
        (total_changed, total_base)
    } else {
        diff_pair(&parent.code, &proposal.proposed_code)
    }
}

fn proposal_is_literal_only(parent: &Program, proposal: &Proposal) -> bool {
    if !parent.candidate_files.is_empty() && !proposal.candidate_files.is_empty() {
        if parent.candidate_files.len() != proposal.candidate_files.len() {
            return false;
        }
        for (path, child_src) in &proposal.candidate_files {
            let Some(parent_src) = parent.candidate_files.get(path) else {
                return false;
            };
            if parent_src != child_src
                && !is_literal_only_diff(parent_src, child_src, &parent.language)
            {
                return false;
            }
        }
        true
    } else {
        !proposal.proposed_code.is_empty()
            && is_literal_only_diff(&parent.code, &proposal.proposed_code, &parent.language)
    }
}

/// Returns a canonical token skeleton with comments and standalone Python docstrings stripped
/// and non-keyword identifiers mapped to `$id0`, `$id1`, ... in first-appearance order while
/// keeping value literals and operators verbatim.
#[cfg(test)]
fn alpha_normalize_skeleton(src: &str, language: &str) -> String {
    alpha_normalize_skeleton_with_count(src, language).0
}

/// Same as `alpha_normalize_skeleton`, returning `(skeleton, token_count)` so literal strings
/// containing spaces do not inflate the minimum-token check.
fn alpha_normalize_skeleton_with_count(src: &str, language: &str) -> (String, usize) {
    let lower_lang = language.to_ascii_lowercase();
    let is_python_like = lower_lang.contains("py")
        || lower_lang.contains("sh")
        || lower_lang.contains("toml")
        || lower_lang.contains("yaml");
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut tokens: Vec<String> = Vec::new();
    let mut ident_map: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut next_id = 0usize;
    let mut at_stmt_start = true;
    let mut delim_depth = 0usize;
    let mut saw_suite_header_kw = false;
    let mut last_non_ws_was_backslash = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            if is_python_like && b == b'\n' && delim_depth == 0 && !last_non_ws_was_backslash {
                at_stmt_start = true;
                saw_suite_header_kw = false;
            }
            if b == b'\n' {
                last_non_ws_was_backslash = false;
            }
            i += 1;
            continue;
        }
        // Comments.
        if is_python_like && b == b'#' {
            last_non_ws_was_backslash = false;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if !is_python_like && b == b'/' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'/' {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if bytes[i + 1] == b'*' {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
                continue;
            }
        }
        // String literals (strip standalone Python docstrings; preserve value/expression strings).
        if b == b'"' || b == b'\'' {
            let start = i;
            let quote = b;
            let triple = is_python_like
                && i + 2 < bytes.len()
                && bytes[i + 1] == quote
                && bytes[i + 2] == quote;
            if triple {
                i += 3;
                while i + 2 < bytes.len()
                    && !(bytes[i] == quote && bytes[i + 1] == quote && bytes[i + 2] == quote)
                {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                    } else {
                        i += 1;
                    }
                }
                i = (i + 3).min(bytes.len());
            } else {
                i += 1;
                while i < bytes.len() && bytes[i] != quote && bytes[i] != b'\n' {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                    } else {
                        i += 1;
                    }
                }
                if i < bytes.len() && bytes[i] == quote {
                    i += 1;
                }
            }
            let is_standalone_docstring = is_python_like && at_stmt_start && {
                let mut j = i;
                while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\r') {
                    j += 1;
                }
                j == bytes.len() || matches!(bytes[j], b'\n' | b'#' | b';')
            };
            last_non_ws_was_backslash = false;
            if !is_standalone_docstring {
                tokens.push(String::from_utf8_lossy(&bytes[start..i]).into_owned());
                at_stmt_start = false;
            }
            continue;
        }
        // Numeric literals (preserved verbatim so literal sweeps remain distinct).
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
            {
                i += 1;
            }
            tokens.push(String::from_utf8_lossy(&bytes[start..i]).into_owned());
            at_stmt_start = false;
            last_non_ws_was_backslash = false;
            continue;
        }
        // Identifiers / keywords.
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = String::from_utf8_lossy(&bytes[start..i]);
            if is_python_like && delim_depth == 0 && is_python_suite_header_keyword(word.as_ref()) {
                saw_suite_header_kw = true;
            }
            if is_reserved_keyword(word.as_ref(), is_python_like) {
                tokens.push(word.into_owned());
            } else {
                let id = *ident_map.entry(word.into_owned()).or_insert_with(|| {
                    let cur = next_id;
                    next_id += 1;
                    cur
                });
                tokens.push(format!("$id{id}"));
            }
            at_stmt_start = false;
            last_non_ws_was_backslash = false;
            continue;
        }
        // Operators / punctuation (UTF-8 safe advance).
        let ch = src[i..].chars().next().unwrap_or(' ');
        match ch {
            '(' | '[' | '{' => {
                delim_depth += 1;
                at_stmt_start = false;
            }
            ')' | ']' | '}' => {
                delim_depth = delim_depth.saturating_sub(1);
                at_stmt_start = false;
            }
            ';' if is_python_like && delim_depth == 0 => {
                at_stmt_start = true;
                saw_suite_header_kw = false;
            }
            ':' if is_python_like && delim_depth == 0 && saw_suite_header_kw => {
                at_stmt_start = true;
                saw_suite_header_kw = false;
            }
            _ => {
                at_stmt_start = false;
            }
        }
        last_non_ws_was_backslash = is_python_like && ch == '\\';
        tokens.push(ch.to_string());
        i += ch.len_utf8();
    }
    let count = tokens.len();
    (tokens.join(" "), count)
}

fn is_python_suite_header_keyword(word: &str) -> bool {
    matches!(
        word,
        "async"
            | "case"
            | "class"
            | "def"
            | "elif"
            | "else"
            | "except"
            | "finally"
            | "for"
            | "if"
            | "match"
            | "try"
            | "while"
            | "with"
    )
}

fn is_reserved_keyword(word: &str, is_python_like: bool) -> bool {
    if is_python_like {
        matches!(
            word,
            "False"
                | "None"
                | "True"
                | "and"
                | "as"
                | "assert"
                | "async"
                | "await"
                | "break"
                | "class"
                | "continue"
                | "def"
                | "del"
                | "elif"
                | "else"
                | "except"
                | "finally"
                | "for"
                | "from"
                | "global"
                | "if"
                | "import"
                | "in"
                | "is"
                | "lambda"
                | "nonlocal"
                | "not"
                | "or"
                | "pass"
                | "raise"
                | "return"
                | "try"
                | "while"
                | "with"
                | "yield"
                | "match"
                | "case"
        )
    } else {
        matches!(
            word,
            "as" | "async"
                | "await"
                | "break"
                | "const"
                | "continue"
                | "crate"
                | "else"
                | "enum"
                | "extern"
                | "false"
                | "fn"
                | "for"
                | "if"
                | "impl"
                | "in"
                | "let"
                | "loop"
                | "match"
                | "mod"
                | "move"
                | "mut"
                | "pub"
                | "ref"
                | "return"
                | "self"
                | "Self"
                | "static"
                | "struct"
                | "super"
                | "trait"
                | "true"
                | "type"
                | "unsafe"
                | "use"
                | "where"
                | "while"
                | "var"
                | "function"
                | "class"
                | "switch"
                | "case"
                | "default"
                | "do"
                | "void"
                | "int"
                | "long"
                | "double"
                | "float"
                | "bool"
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use chrono::Utc;

    use crate::model::{
        AcceptanceState, CandidateId, IslandId, Program, Proposal, RunId, VariationOpKind,
    };
    use crate::traits::ArchiveIndex;

    use super::measure_proposal_diff_lines;

    fn sample_program(code: &str, entrypoint: Option<&str>) -> Program {
        Program {
            id: CandidateId::new(),
            run_id: RunId::from_slug("pregate-unit"),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            generation: 0,
            iteration_found: 0,
            code: code.to_owned(),
            language: "python".to_owned(),
            code_hash: String::new(),
            git_oid: None,
            metrics: BTreeMap::new(),
            features: BTreeMap::new(),
            eval_report: None,
            variation_op: None,
            migrant: false,
            offspring_count: 0,
            candidate_files: BTreeMap::new(),
            entrypoint_path: entrypoint.map(str::to_owned),
            paradigm: None,
            search_mode: None,
            branch_index: None,
            acceptance: AcceptanceState::Champion,
            tokens_used: None,
            changes_description: None,
            tpe_params: None,
            migrated_from_island: None,
            migration_reason: None,
            metadata: BTreeMap::new(),
            created_at: Utc::now(),
        }
    }

    #[test]
    fn measure_proposal_diff_lines_matches_entrypoint_when_only_child_has_candidate_files() {
        let parent_code = "def solve(x):\n    a = x + 1\n    b = a * 2\n    return b\n";
        let child_code = "def solve(x):\n    a = x + 1\n    b = a * 3\n    return b\n";
        let parent = sample_program(parent_code, Some("solve.py"));
        let proposal = Proposal {
            id: CandidateId::new(),
            parent_id: Some(parent.id),
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Diff,
            proposed_code: child_code.to_owned(),
            diff_patch: None,
            rationale: None,
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::from([("solve.py".to_owned(), child_code.to_owned())]),
            entrypoint_path: Some("solve.py".to_owned()),
            paradigm: None,
            search_mode: None,
            ticket_id: None,
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };
        let (changed, base_lines) = measure_proposal_diff_lines(&parent, &proposal);
        assert_eq!(base_lines, 4);
        assert_eq!(
            changed, 2,
            "single modified line yields 1 delete + 1 insert"
        );
    }

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            if let Err(err) = std::fs::remove_dir_all(&self.0) {
                tracing::debug!(error = %err, dir = %self.0.display(), "temp dir cleanup skipped");
            }
        }
    }

    #[tokio::test]
    async fn pregate_enforces_change_manifest_when_enabled() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-pregate-manifest-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let _guard = TempDirGuard(dir.clone());
        let mut cfg = crate::config::EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir,
            ..crate::config::EvolutionConfig::default()
        };
        cfg.metrology.enforce_change_manifest = true;
        cfg.database.disable_novelty_gate = true;
        let gov = crate::governor::Governor::init_run(cfg)
            .await
            .expect("init_run");

        let mut proposal = Proposal {
            id: CandidateId::new(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Diff,
            proposed_code: "def solve(x):\n    return x + 1\n".to_owned(),
            diff_patch: None,
            rationale: None,
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::new(),
            entrypoint_path: Some("solve.py".to_owned()),
            paradigm: None,
            search_mode: None,
            ticket_id: None,
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };

        let missing = gov.run_pre_gate(&proposal, None);
        assert!(
            matches!(missing, crate::model::PreGateVerdict::Reject { ref reasons } if reasons.iter().any(|r| r.contains("missing change_manifest")))
        );

        proposal.metadata.insert(
            "change_manifest".to_owned(),
            serde_json::json!({
                "target_phase_or_cluster": "phase:hot_loop",
                "predicted_metric": "runtime_ms",
                "causal_mechanism": "hoist invariant computation outside loop"
            }),
        );
        let valid = gov.run_pre_gate(&proposal, None);
        assert!(
            matches!(valid, crate::model::PreGateVerdict::Pass),
            "expected Pass with valid change_manifest, got {valid:?}"
        );
    }

    #[tokio::test]
    async fn pregate_blocks_concept_discovery_without_ticket_and_checks_champion_novelty() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-pregate-round2-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let _guard = TempDirGuard(dir.clone());
        let mut cfg = crate::config::EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir,
            ..crate::config::EvolutionConfig::default()
        };
        cfg.metrology.enforce_change_manifest = true;
        let mut gov = crate::governor::Governor::init_run(cfg)
            .await
            .expect("init_run");

        let base_body: String = (0..30)
            .map(|i| format!("def helper_{i}(x):\n    return (x + {i}) * 3\n"))
            .collect();
        let v3_code = format!("{base_body}def solve(x):\n    return x + 1\n");
        let v5_code = format!("{base_body}def solve(x):\n    acc = x * 2\n    return acc + 3\n");
        let mk_prop = |code: &str, op: VariationOpKind, parent_id: Option<CandidateId>| Proposal {
            id: CandidateId::new(),
            parent_id,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: op,
            proposed_code: code.to_owned(),
            diff_patch: None,
            rationale: None,
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::new(),
            entrypoint_path: Some("solve.py".to_owned()),
            paradigm: None,
            search_mode: None,
            ticket_id: None,
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };
        let mk_rep = |cid: CandidateId, score: f64| crate::model::EvalReport {
            candidate_id: cid,
            status: crate::model::EvalStatus::Passed,
            tier: crate::model::EvalTier::Full,
            primary_score: Some(score),
            measurements: crate::model::MeasurementTensor {
                scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
                runtime_ms: Some(10.0),
                ..crate::model::MeasurementTensor::default()
            },
            evidence: crate::model::EvalEvidence::default(),
            integrity: crate::model::IntegrityChecks::default(),
            duration_ms: 10,
            evaluated_at: Utc::now(),
            error_message: None,
        };

        let p3 = mk_prop(&v3_code, VariationOpKind::Seed, None);
        let c3 = gov
            .evaluate_and_commit(p3.clone(), Some(mk_rep(p3.id, 1.0)))
            .await
            .expect("commit v3");
        assert!(c3.acceptance.champion_promoted);

        // UnobservablePrediction must block champion promotion when enforce_change_manifest is enabled.
        let mut p5 = mk_prop(&v5_code, VariationOpKind::Diff, Some(c3.candidate_id));
        p5.metadata.insert(
            "change_manifest".to_owned(),
            serde_json::json!({
                "target_phase_or_cluster": "phase:missing",
                "predicted_metric": "nonexistent_metric",
                "causal_mechanism": "predict an unemitted metric to test fail-closed block"
            }),
        );
        let c5_unobs = gov
            .evaluate_and_commit(p5.clone(), Some(mk_rep(p5.id, 5.0)))
            .await
            .expect("commit unobservable");
        assert!(!c5_unobs.acceptance.champion_promoted);
        assert_eq!(
            c5_unobs.attribution.as_ref().map(|a| a.outcome),
            Some(crate::governor::AttributionOutcome::UnobservablePrediction)
        );
        assert!(matches!(
            c5_unobs.decision,
            crate::model::GateDecision::Defer { .. }
        ));

        // Promote a real champion v5 with observable metric `runtime_ms`.
        let v5_real = format!("{base_body}def solve(x):\n    y = x * 3\n    return y + 7\n");
        let mut p5r = mk_prop(&v5_real, VariationOpKind::Diff, Some(c3.candidate_id));
        p5r.metadata.insert(
            "change_manifest".to_owned(),
            serde_json::json!({
                "target_phase_or_cluster": "phase:solve",
                "predicted_metric": "runtime_ms",
                "min_expected_delta_pct": 1.0,
                "causal_mechanism": "reduce operations in solve entrypoint for measurable win"
            }),
        );
        let mut r5r = mk_rep(p5r.id, 5.0);
        r5r.measurements.runtime_ms = Some(8.0);
        let c5 = gov
            .evaluate_and_commit(p5r, Some(r5r))
            .await
            .expect("commit v5");
        assert!(c5.acceptance.champion_promoted);

        // Near-duplicate comment/whitespace variant of Champion v5 bound to OLD parent v3 must be rejected.
        let mut v6 = mk_prop(
            &format!("{v5_real}# noise noop comment\n\n"),
            VariationOpKind::Diff,
            Some(c3.candidate_id),
        );
        v6.metadata.insert(
            "change_manifest".to_owned(),
            serde_json::json!({
                "target_phase_or_cluster": "phase:solve",
                "predicted_metric": "runtime_ms",
                "causal_mechanism": "test novelty rejection against champion despite stale parent"
            }),
        );
        let v3_ref = gov.archive.get(c3.candidate_id);
        let v6_verdict = gov.pre_gate_check_with_audit(&v6, v3_ref, None);
        assert!(
            matches!(v6_verdict, crate::model::PreGateVerdict::Reject { ref reasons } if reasons.iter().any(|r| r.contains("novelty gate rejected"))),
            "expected novelty rejection vs champion, got {v6_verdict:?}"
        );

        // Exact artifact retest explicitly flagged must pass novelty gate.
        let mut retest = mk_prop(&v5_real, VariationOpKind::Diff, Some(c5.candidate_id));
        retest
            .metadata
            .insert("is_artifact_retest".to_owned(), serde_json::json!(true));
        retest.metadata.insert(
            "change_manifest".to_owned(),
            serde_json::json!({
                "target_phase_or_cluster": "phase:solve",
                "predicted_metric": "runtime_ms",
                "causal_mechanism": "explicit replicate noise retest of identical artifact"
            }),
        );
        assert!(matches!(
            gov.pre_gate_check_with_audit(&retest, gov.archive.get(c5.candidate_id), None),
            crate::model::PreGateVerdict::Pass
        ));

        // ConceptDiscovery with NO ticket_id and NO sketches must block non-Seed non-TPE proposal.
        gov.task_profile = Some(crate::governor::build_task_profile(
            crate::governor::TaskProfileInput {
                problem_keywords: &[],
                compile_tax_pct: 0.0,
                instance_count: 1,
                instance_cost_cv: 0.0,
                max_integer_bits: 0,
                incumbent_steady_ms: Some(200.0),
                target_steady_ms: Some(100.0),
                stagnation_steps: 0,
                matched_card_ids: &[],
            },
        ));
        let mut cd_prop = mk_prop(
            &format!("{base_body}def solve(x):\n    return sum(range(x))\n"),
            VariationOpKind::Diff,
            Some(c5.candidate_id),
        );
        cd_prop.metadata.insert(
            "change_manifest".to_owned(),
            serde_json::json!({
                "target_phase_or_cluster": "phase:solve",
                "predicted_metric": "runtime_ms",
                "causal_mechanism": "switch linear arithmetic to range sum pivot"
            }),
        );
        cd_prop.metadata.insert(
            "semantic_delta".to_owned(),
            serde_json::json!({
                "from_mechanism": "linear formula",
                "to_mechanism": "loop summation"
            }),
        );
        let precomputed = crate::governor::BytecodeAuditReport {
            python_version: "3.13.0".to_owned(),
            syntax_error: Some("synthetic precomputed syntax error".to_owned()),
            total_source_bytes: 0,
            total_ast_nodes: 0,
            functions: Vec::new(),
            raw_split_sites: Vec::new(),
            audit_elapsed_ms: 0.0,
            skipped: false,
            skip_reason: None,
        };
        let cd_verdict = gov.pre_gate_check_with_audit(
            &cd_prop,
            gov.archive.get(c5.candidate_id),
            Some(&precomputed),
        );
        assert!(
            matches!(cd_verdict, crate::model::PreGateVerdict::Reject { ref reasons } if reasons.iter().any(|r| r.contains("concept_discovery ideation gate")) && reasons.iter().any(|r| r.contains("synthetic precomputed syntax error"))),
            "expected empty-ticket ConceptDiscovery block and reused precomputed audit, got {cd_verdict:?}"
        );
    }

    #[test]
    fn alpha_normalize_rejects_renamed_comment_clone_but_keeps_literal_sweeps_distinct() {
        let a = "def solve(n):\n    # first comment\n    back = [0] * n\n    for i in range(n):\n        back[i] = i + 2\n    return back\n";
        let renamed = "def solve(m):\n    # completely rewritten comment\n    tbl_back = [0] * m\n    for j in range(m):\n        tbl_back[j] = j + 2\n    return tbl_back\n";
        let with_docs = "\"\"\"Module doc.\"\"\"\ndef solve(m): \"\"\"Inline doc.\"\"\"\n    '''Body\n    docstring'''  # trailing note\n    tbl_back = [0] * m\n    for j in range(m):\n        tbl_back[j] = j + 2\n    return tbl_back\n";
        let literal_sweep = "def solve(n):\n    back = [0] * n\n    for i in range(n):\n        back[i] = i + 3\n    return back\n";
        assert_eq!(
            super::alpha_normalize_skeleton(a, "python"),
            super::alpha_normalize_skeleton(renamed, "python")
        );
        assert_eq!(
            super::alpha_normalize_skeleton(a, "python"),
            super::alpha_normalize_skeleton(with_docs, "python")
        );
        assert_ne!(
            super::alpha_normalize_skeleton(a, "python"),
            super::alpha_normalize_skeleton(literal_sweep, "python")
        );
        // Value strings, dict entries, lambdas, method receivers, and line continuations stay verbatim.
        let val_a = "def f(x):\n    d = {\"k\": \"v1\"}\n    g = lambda y: \"a\"\n    \"lead\".strip()\n    s = \"p\" \\\n\"q\"\n    return \"alpha\"\n";
        let val_b = "def f(x):\n    d = {\"k\": \"v2\"}\n    g = lambda y: \"b\"\n    \"tail\".strip()\n    s = \"p\" \\\n\"r\"\n    return \"beta\"\n";
        assert_ne!(
            super::alpha_normalize_skeleton(val_a, "python"),
            super::alpha_normalize_skeleton(val_b, "python")
        );
        assert!(super::alpha_normalize_skeleton(val_a, "python").contains("\"v1\""));
        assert!(super::alpha_normalize_skeleton(val_a, "python").contains("\"a\""));
        assert!(super::alpha_normalize_skeleton(val_a, "python").contains("\"lead\""));
        assert!(super::alpha_normalize_skeleton(val_a, "python").contains("\"q\""));
        assert!(super::alpha_normalize_skeleton(val_a, "python").contains("\"alpha\""));
    }

    #[tokio::test]
    async fn pregate_rejects_alpha_docstring_clone_even_when_minhash_passes() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-pregate-alpha-doc-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let _guard = TempDirGuard(dir.clone());
        let cfg = crate::config::EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir,
            ..crate::config::EvolutionConfig::default()
        };
        let mut gov = crate::governor::Governor::init_run(cfg)
            .await
            .expect("init_run");

        let seed_code = "def solve(n):\n    acc = 0\n    for i in range(n):\n        acc += i * 2\n    return acc\n";
        let mk_prop = |code: &str, op: VariationOpKind, parent_id: Option<CandidateId>| Proposal {
            id: CandidateId::new(),
            parent_id,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: op,
            proposed_code: code.to_owned(),
            diff_patch: None,
            rationale: None,
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
            paradigm: None,
            search_mode: None,
            ticket_id: None,
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };
        let mk_rep = |cid: CandidateId, score: f64| crate::model::EvalReport {
            candidate_id: cid,
            status: crate::model::EvalStatus::Passed,
            tier: crate::model::EvalTier::Full,
            primary_score: Some(score),
            measurements: crate::model::MeasurementTensor {
                scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
                runtime_ms: Some(5.0),
                ..crate::model::MeasurementTensor::default()
            },
            evidence: crate::model::EvalEvidence::default(),
            integrity: crate::model::IntegrityChecks::default(),
            duration_ms: 5,
            evaluated_at: Utc::now(),
            error_message: None,
        };
        let seed = mk_prop(seed_code, VariationOpKind::Seed, None);
        let seed_out = gov
            .evaluate_and_commit(seed.clone(), Some(mk_rep(seed.id, 1.0)))
            .await
            .expect("commit seed");
        // Commit a distinct champion so `seed` is neither parent nor champion in the next check.
        let champ_code = "def solve(n):\n    return n * (n - 1)\n";
        let champ = mk_prop(
            champ_code,
            VariationOpKind::FullRewrite,
            Some(seed_out.candidate_id),
        );
        let champ_out = gov
            .evaluate_and_commit(champ.clone(), Some(mk_rep(champ.id, 2.0)))
            .await
            .expect("commit champ");

        // Rename every identifier and inject a massive docstring so raw MinHash treats it as novel.
        let pad_doc: String = (0..80)
            .map(|k| format!("narrative padding clause number {k} describing unrelated words"))
            .collect::<Vec<_>>()
            .join("\n");
        let clone_code = format!(
            "\"\"\"\n{pad_doc}\n\"\"\"\ndef compute(limit):\n    \"\"\"inner summary\"\"\"\n    total = 0\n    for idx in range(limit):\n        total += idx * 2\n    return total\n"
        );
        assert!(
            gov.novelty_index
                .check(&clone_code, VariationOpKind::FullRewrite)
                .is_novel,
            "expected large docstring to make raw MinHash report novel"
        );
        let clone_prop = mk_prop(
            &clone_code,
            VariationOpKind::FullRewrite,
            Some(champ_out.candidate_id),
        );
        let verdict = gov.run_pre_gate(&clone_prop, gov.archive.get(champ_out.candidate_id));
        assert!(
            matches!(verdict, crate::model::PreGateVerdict::Reject { ref reasons } if reasons.iter().any(|r| r.contains("alpha-renamed/comment/docstring clone"))),
            "expected alpha-skeleton rejection against archived seed even when MinHash says novel, got {verdict:?}"
        );

        // Changing a value string keeps the candidate distinct.
        let val_seed = mk_prop(
            "def label(x):\n    if x > 0:\n        return \"positive_label\"\n    return \"negative_label\"\n",
            VariationOpKind::FullRewrite,
            Some(champ_out.candidate_id),
        );
        let val_out = gov
            .evaluate_and_commit(val_seed.clone(), Some(mk_rep(val_seed.id, 1.5)))
            .await
            .expect("commit val seed");
        let val_changed = mk_prop(
            "def label(x):\n    if x > 0:\n        return \"plus_label\"\n    return \"minus_label\"\n",
            VariationOpKind::FullRewrite,
            Some(val_out.candidate_id),
        );
        let val_verdict = gov.run_pre_gate(&val_changed, gov.archive.get(val_out.candidate_id));
        assert!(
            matches!(val_verdict, crate::model::PreGateVerdict::Pass),
            "expected value string change to pass alpha gate, got {val_verdict:?}"
        );
    }
}
