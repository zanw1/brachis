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
            if self.novelty_index.contains_exact(&novelty_text) {
                reasons.push("novelty gate rejected: exact SHA-256 duplicate".to_owned());
            } else if !self.config.database.disable_novelty_gate {
                let effective_parent = parent
                    .or_else(|| {
                        proposal
                            .branch_index
                            .and_then(|b| self.dream_engine.branch_grid().get(b))
                            .and_then(|s| s.head_candidate_id.or(s.root_candidate_id))
                            .and_then(|cid| self.archive.get(cid))
                    })
                    .or_else(|| self.best_program());
                if let Some(p) = effective_parent {
                    let parent_text = canonical_candidate_text(
                        &p.code,
                        &p.candidate_files,
                        p.entrypoint_path.as_deref(),
                    );
                    let lang = if !p.language.is_empty() {
                        p.language.as_str()
                    } else {
                        self.config.language.as_deref().unwrap_or("python")
                    };
                    let report = self.novelty_index.check_with_hunk(
                        &novelty_text,
                        Some(&parent_text),
                        proposal.variation_op,
                        lang,
                    );
                    if !report.is_novel {
                        reasons.push(format!("novelty gate rejected: {}", report.reason));
                    }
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use chrono::Utc;

    use crate::model::{
        AcceptanceState, CandidateId, IslandId, Program, Proposal, RunId, VariationOpKind,
    };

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
}
