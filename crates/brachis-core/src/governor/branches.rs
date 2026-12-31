//! Physical `BranchGrid` worktree checkout, deterministic zero-LLM GEPA 3-way merging,
//! best-candidate artifact export, and git/filesystem workspace helpers.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use chrono::Utc;

use crate::code::{
    FileMergeMember, MergeTriplet, SourceMergeMember, has_evolve_blocks, merge_candidate_files,
    merge_evolve_blocks, merge_source_sections,
};
use crate::config::{BaselineMode, EvolutionConfig};
use crate::dream::{BranchOrigin, BranchSlot, BranchStatus, MechanismProposal};
use crate::error::{BrachisError, Result};
use crate::eval::python_bridge::validate_candidate_rel_path;
use crate::model::{
    CandidateId, IslandId, IslandScope, Program, Proposal, SearchMode, VariationOpKind,
};
use crate::traits::{ArchiveIndex, GitOidRef};
use crate::workspace::{GitWorktreeConfig, GitWorktreeStore};

use super::Governor;
use super::presets::PresetProfile;
use super::recovery::program_primary_score;
use super::types::{BranchCheckoutRequest, BranchCheckoutResult};

struct GepaMergeProposalInput<'a> {
    primary: &'a Program,
    secondary_id: CandidateId,
    ancestor_id: CandidateId,
    proposed_code: String,
    candidate_files: BTreeMap<String, String>,
    entrypoint_path: Option<String>,
    kind_label: &'a str,
}

fn build_gepa_merge_proposal(input: GepaMergeProposalInput<'_>) -> Proposal {
    let GepaMergeProposalInput {
        primary,
        secondary_id,
        ancestor_id,
        proposed_code,
        candidate_files,
        entrypoint_path,
        kind_label,
    } = input;
    let mut metadata = BTreeMap::new();
    metadata.insert("merge_ancestor".to_owned(), serde_json::json!(ancestor_id));
    metadata.insert("zero_llm_merge".to_owned(), serde_json::json!(true));
    Proposal {
        id: CandidateId::new(),
        parent_id: Some(primary.id),
        secondary_parent_ids: vec![secondary_id, ancestor_id],
        island_id: primary.island_id,
        variation_op: VariationOpKind::GepaMerge,
        proposed_code,
        diff_patch: None,
        rationale: Some(format!(
            "GEPA 3-way {kind_label} merge of {} + {secondary_id} (ancestor {ancestor_id})",
            primary.id
        )),
        thought: None,
        model: Some("gepa-merge-3way".to_owned()),
        cost_usd: Some(0.0),
        latency_ms: Some(0),
        tpe_trial: None,
        candidate_files,
        entrypoint_path,
        paradigm: primary.paradigm.clone(),
        search_mode: Some(SearchMode::MergeSpecialists),
        ticket_id: None,
        branch_index: primary.branch_index,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata,
    }
}

impl Governor {
    /// Attempts a deterministic zero-LLM GEPA 3-way merge of two Pareto-frontier programs sharing
    /// a common ancestor, supporting `EVOLVE-BLOCK`, multi-file `candidate_files`, and block-free sections.
    pub fn try_gepa_merge(&mut self) -> Option<Proposal> {
        if self.precheck_hard_stops().is_err() {
            return None;
        }
        let seed = self
            .config
            .random_seed
            .wrapping_add(self.progress.iteration);
        for (id1, id2, anc_id) in self.archive.pareto_merge_candidates() {
            let triplet = MergeTriplet::new(id1, id2, anc_id);
            if self.merge_tracker.has_triplet(&triplet) {
                continue;
            }
            let (Some(p1), Some(p2), Some(anc)) = (
                self.archive.get(id1).cloned(),
                self.archive.get(id2).cloned(),
                self.archive.get(anc_id).cloned(),
            ) else {
                continue;
            };
            let s_anc = program_primary_score(&anc).unwrap_or(0.0);
            let s1 = program_primary_score(&p1).unwrap_or(0.0);
            let s2 = program_primary_score(&p2).unwrap_or(0.0);

            // 1. Multi-file 3-way merge when candidate_files are populated.
            if !anc.candidate_files.is_empty()
                && !p1.candidate_files.is_empty()
                && !p2.candidate_files.is_empty()
                && let Some(merged_files) = merge_candidate_files(
                    FileMergeMember {
                        id: anc_id,
                        files: &anc.candidate_files,
                        score: s_anc,
                    },
                    FileMergeMember {
                        id: id1,
                        files: &p1.candidate_files,
                        score: s1,
                    },
                    FileMergeMember {
                        id: id2,
                        files: &p2.candidate_files,
                        score: s2,
                    },
                    &mut self.merge_tracker,
                    seed,
                )
            {
                let entry_key = p1
                    .entrypoint_path
                    .clone()
                    .or_else(|| anc.entrypoint_path.clone())
                    .or_else(|| merged_files.keys().next().cloned());
                let entry_code = entry_key
                    .as_ref()
                    .and_then(|k| merged_files.get(k))
                    .cloned()
                    .unwrap_or_else(|| p1.code.clone());
                return Some(build_gepa_merge_proposal(GepaMergeProposalInput {
                    primary: &p1,
                    secondary_id: id2,
                    ancestor_id: anc_id,
                    proposed_code: entry_code,
                    candidate_files: merged_files,
                    entrypoint_path: entry_key,
                    kind_label: "multi-file",
                }));
            }

            // 2. EVOLVE-BLOCK 3-way merge.
            if has_evolve_blocks(&anc.code) {
                self.merge_tracker.mark_triplet(triplet);
                if let Ok(Some(merged)) =
                    merge_evolve_blocks(&anc.code, &p1.code, s1, &p2.code, s2, seed)
                    && merged != p1.code
                    && merged != p2.code
                {
                    return Some(build_gepa_merge_proposal(GepaMergeProposalInput {
                        primary: &p1,
                        secondary_id: id2,
                        ancestor_id: anc_id,
                        proposed_code: merged,
                        candidate_files: BTreeMap::new(),
                        entrypoint_path: p1.entrypoint_path.clone(),
                        kind_label: "block",
                    }));
                }
                continue;
            }

            // 3. Block-free top-level section 3-way merge.
            if let Some(merged) = merge_source_sections(
                SourceMergeMember {
                    id: anc_id,
                    code: &anc.code,
                    score: s_anc,
                },
                SourceMergeMember {
                    id: id1,
                    code: &p1.code,
                    score: s1,
                },
                SourceMergeMember {
                    id: id2,
                    code: &p2.code,
                    score: s2,
                },
                &mut self.merge_tracker,
                seed,
            ) && merged != p1.code
                && merged != p2.code
            {
                return Some(build_gepa_merge_proposal(GepaMergeProposalInput {
                    primary: &p1,
                    secondary_id: id2,
                    ancestor_id: anc_id,
                    proposed_code: merged,
                    candidate_files: BTreeMap::new(),
                    entrypoint_path: p1.entrypoint_path.clone(),
                    kind_label: "section",
                }));
            }
        }
        None
    }

    /// Materializes or switches a physical exploration branch under `.brachis/runs/<run_id>/branches/b<idx>/`.
    pub fn checkout_branch(&mut self, req: BranchCheckoutRequest) -> Result<BranchCheckoutResult> {
        let max_width = self.config.dream.branch_width.max(1);
        if req.branch_index >= max_width {
            return Err(BrachisError::Validation(format!(
                "branch_index {} out of range (branch_width={max_width})",
                req.branch_index
            )));
        }
        let num_islands = self.archive.num_islands().max(1);
        let island_id = match req.island_id {
            Some(id) if id.index() < num_islands => id,
            Some(id) => {
                return Err(BrachisError::Validation(format!(
                    "island {} out of range (num_islands={num_islands})",
                    id.index()
                )));
            }
            None => IslandId::new(req.branch_index % num_islands),
        };

        // Read existing slot state FIRST and validate DirectionCatalog rules before touching files.
        let existing = self
            .dream_engine
            .branch_grid()
            .get(req.branch_index)
            .cloned();
        if let Some(ref dir_id) = req.direction_id {
            let combine_with = if req.origin == BranchOrigin::Combination {
                self.dream_engine
                    .catalog()
                    .recommend_candidates()
                    .into_iter()
                    .find(|c| c.origin == BranchOrigin::Combination)
                    .map(|c| c.related_direction_ids)
                    .filter(|ids| ids.len() >= 2)
                    .unwrap_or_else(|| {
                        let mut scored: Vec<(&str, f64)> = self
                            .dream_engine
                            .catalog()
                            .directions()
                            .values()
                            .filter_map(|d| d.best_score.map(|s| (d.id.as_str(), s)))
                            .collect();
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
                        scored
                            .into_iter()
                            .take(2)
                            .map(|(id, _)| id.to_owned())
                            .collect()
                    })
            } else {
                Vec::new()
            };
            let mechanism_proposal = MechanismProposal {
                direction_id: dir_id.clone(),
                title: dir_id.clone(),
                hypothesis: format!("checkout branch direction '{dir_id}'"),
                target_bottleneck: String::new(),
                origin: req.origin,
                combine_with,
            };
            self.dream_engine
                .catalog()
                .validate_mechanism_proposal(&mechanism_proposal)?;
        }

        if !req.reset_to_base
            && req.baseline_mode.is_none()
            && let Some(slot) = existing.clone()
            && slot.is_incubating()
            && (req.parent_candidate_id.is_none()
                || req.parent_candidate_id == slot.root_candidate_id)
            && (req.direction_id.is_none() || req.direction_id == slot.direction_id)
            && let Some(wt_path) = slot.worktree_path.clone().filter(|p| p.is_dir())
        {
            let result = BranchCheckoutResult {
                branch_index: slot.branch_index,
                island_id: slot.island_id,
                origin: slot.origin,
                direction_id: slot.direction_id.clone(),
                baseline_mode: slot.baseline_mode,
                base_candidate_id: slot.head_candidate_id,
                worktree_path: wt_path,
                refine_step: slot.refine_step,
                max_refine_steps: slot.max_refine_steps,
                status: slot.status,
            };
            self.dream_engine.branch_grid_mut().open_branch(slot);
            return Ok(result);
        }

        let should_reset_worktree = req.reset_to_base || existing.is_some();

        let baseline_mode = req.baseline_mode.unwrap_or(self.config.dream.baseline_mode);
        let base_candidate_id = req.parent_candidate_id.or_else(|| match baseline_mode {
            BaselineMode::CleanWithChampionHistory => {
                self.selector.seed_candidate_id().or_else(|| {
                    self.archive
                        .all_programs()
                        .min_by_key(|p| (p.iteration_found, p.created_at))
                        .map(|p| p.id)
                })
            }
            BaselineMode::RatchetChampion => self
                .progress
                .best_candidate_id
                .or_else(|| self.best_program().map(|p| p.id)),
        });
        let base_prog = base_candidate_id.and_then(|id| self.archive.get(id).cloned());

        let (wt_path, base_oid) = if let Some(ref ws) = self.workspace {
            let base_ref = base_prog
                .as_ref()
                .and_then(|p| p.git_oid.clone())
                .map_or(GitOidRef::Head, GitOidRef::Oid);
            let handle = ws.checkout_branch_worktree(
                &self.run_id,
                req.branch_index,
                &base_ref,
                should_reset_worktree,
            )?;
            if let Some(ref prog) = base_prog {
                let target_rel = prog
                    .entrypoint_path
                    .as_deref()
                    .map(Path::new)
                    .or(self.config.initial_program.as_deref());
                ws.sync_files_into_worktree(
                    &handle.worktree_path,
                    &prog.candidate_files,
                    Some(&prog.code),
                    target_rel,
                )?;
            }
            (handle.worktree_path, Some(handle.base_oid))
        } else {
            let branch_dir = self
                .run_dir()
                .join("branches")
                .join(format!("b{}", req.branch_index));
            if should_reset_worktree && branch_dir.exists() {
                fs::remove_dir_all(&branch_dir)
                    .map_err(|e| BrachisError::io_path(&branch_dir, e))?;
            }
            let needs_copy = !branch_dir.exists()
                || fs::read_dir(&branch_dir)
                    .map(|mut it| it.next().is_none())
                    .unwrap_or(true);
            fs::create_dir_all(&branch_dir).map_err(|e| BrachisError::io_path(&branch_dir, e))?;
            if needs_copy {
                copy_workspace_into_branch(
                    &self.config.workspace_dir,
                    &branch_dir,
                    &self.config.state_dir,
                )?;
            }
            if let Some(ref prog) = base_prog {
                write_program_files_to_dir(
                    &branch_dir,
                    prog,
                    self.config.initial_program.as_deref(),
                )?;
            }
            (branch_dir, None)
        };

        let inherit_direction = !req.reset_to_base
            && matches!(
                req.origin,
                BranchOrigin::Repair | BranchOrigin::Underexplored
            );
        let slot = BranchSlot {
            branch_index: req.branch_index,
            island_id,
            origin: req.origin,
            direction_id: req.direction_id.clone().or_else(|| {
                inherit_direction
                    .then(|| existing.as_ref().and_then(|e| e.direction_id.clone()))
                    .flatten()
            }),
            baseline_mode,
            root_candidate_id: base_candidate_id,
            head_candidate_id: base_candidate_id,
            head_score: base_prog.as_ref().and_then(program_primary_score),
            refine_step: 0,
            max_refine_steps: self.config.dream.refine_steps,
            worktree_path: Some(wt_path.clone()),
            git_oid: base_oid,
            status: BranchStatus::Open,
        };
        if let Some(ref dir_id) = slot.direction_id {
            self.dream_engine
                .catalog_mut()
                .register_direction(dir_id, dir_id, "", "");
        }
        let result = BranchCheckoutResult {
            branch_index: slot.branch_index,
            island_id: slot.island_id,
            origin: slot.origin,
            direction_id: slot.direction_id.clone(),
            baseline_mode: slot.baseline_mode,
            base_candidate_id: slot.head_candidate_id,
            worktree_path: wt_path,
            refine_step: slot.refine_step,
            max_refine_steps: slot.max_refine_steps,
            status: slot.status,
        };
        self.dream_engine.branch_grid_mut().open_branch(slot);
        Ok(result)
    }

    /// Exports the current best program and metadata to `<out_dir>/best/best_program.<ext>`,
    /// `<out_dir>/best/best_program_info.json`, and any multi-file `candidate_files` preserving relative paths.
    pub fn export_best_files(&self, out_dir: &Path) -> Result<()> {
        let Some(program) = self
            .progress
            .best_candidate_id
            .and_then(|id| self.archive.get(id))
            .or_else(|| {
                self.archive
                    .top_k(&IslandScope::Global, 1)
                    .into_iter()
                    .next()
            })
        else {
            tracing::warn!("no best program found to export");
            return Ok(());
        };
        let ext = resolve_best_extension(&self.config, &program.language);
        let best_dir = out_dir.join("best");
        fs::create_dir_all(&best_dir).map_err(|e| BrachisError::io_path(&best_dir, e))?;
        let code_path = best_dir.join(format!("best_program.{ext}"));
        fs::write(&code_path, &program.code).map_err(|e| BrachisError::io_path(&code_path, e))?;
        for (rel, content) in &program.candidate_files {
            let safe_rel = validate_candidate_rel_path(rel)?;
            let dest = best_dir.join(&safe_rel);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            }
            fs::write(&dest, content).map_err(|e| BrachisError::io_path(&dest, e))?;
        }
        let info = serde_json::json!({
            "id": program.id,
            "generation": program.generation,
            "iteration": program.iteration_found,
            "timestamp": program.created_at,
            "parent_id": program.parent_id,
            "metrics": program.metrics,
            "features": program.features,
            "language": program.language,
            "entrypoint_path": program.entrypoint_path,
            "candidate_files": program.candidate_files.keys().collect::<Vec<_>>(),
            "saved_at": Utc::now(),
        });
        let info_path = best_dir.join("best_program_info.json");
        fs::write(
            &info_path,
            format!("{}\n", serde_json::to_string_pretty(&info)?),
        )
        .map_err(|e| BrachisError::io_path(&info_path, e))?;
        Ok(())
    }
}

/// Copies a non-git workspace into a branch directory while excluding VCS/state/build trees.
fn copy_workspace_into_branch(src: &Path, dst: &Path, state_dir: &Path) -> Result<()> {
    let dst_canon = fs::canonicalize(dst).unwrap_or_else(|_| dst.to_path_buf());
    let state_canon = fs::canonicalize(state_dir).unwrap_or_else(|_| state_dir.to_path_buf());
    copy_workspace_into_branch_inner(src, dst, &dst_canon, &state_canon)
}

fn copy_workspace_into_branch_inner(
    src: &Path,
    dst: &Path,
    dst_canon: &Path,
    state_canon: &Path,
) -> Result<()> {
    if !src.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(src).map_err(|e| BrachisError::io_path(src, e))? {
        let entry = entry.map_err(|e| BrachisError::io_path(src, e))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if matches!(
            name_str.as_ref(),
            ".git"
                | ".brachis"
                | "target"
                | "references"
                | "__pycache__"
                | ".venv"
                | "node_modules"
        ) {
            continue;
        }
        let src_path = entry.path();
        let src_canon = fs::canonicalize(&src_path).unwrap_or_else(|_| src_path.clone());
        // Prevent recursive copy when `state_dir` or `dst` resides inside `workspace_dir`.
        if src_canon == state_canon
            || src_canon.starts_with(state_canon)
            || dst_canon.starts_with(&src_canon)
            || src_canon.starts_with(dst_canon)
        {
            continue;
        }
        let dst_path = dst.join(&name);
        let meta = entry
            .metadata()
            .map_err(|e| BrachisError::io_path(&src_path, e))?;
        if meta.is_dir() {
            fs::create_dir_all(&dst_path).map_err(|e| BrachisError::io_path(&dst_path, e))?;
            copy_workspace_into_branch_inner(&src_path, &dst_path, dst_canon, state_canon)?;
        } else if meta.is_file() {
            fs::copy(&src_path, &dst_path).map_err(|e| BrachisError::io_path(&dst_path, e))?;
        }
    }
    Ok(())
}

/// Syncs single-file or multi-file program contents into `dir` using validated relative paths.
pub(super) fn write_program_files_to_dir(
    dir: &Path,
    program: &Program,
    default_target: Option<&Path>,
) -> Result<()> {
    if !program.candidate_files.is_empty() {
        for (rel, content) in &program.candidate_files {
            let safe_rel = validate_candidate_rel_path(rel)?;
            let dest = dir.join(&safe_rel);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            }
            fs::write(&dest, content).map_err(|e| BrachisError::io_path(&dest, e))?;
        }
    } else if let Some(rel) = program
        .entrypoint_path
        .as_deref()
        .map(Path::new)
        .or(default_target)
    {
        let rel_str = rel.to_string_lossy();
        if !rel.is_absolute()
            && !rel_str.is_empty()
            && let Ok(safe_rel) = validate_candidate_rel_path(&rel_str)
        {
            let dest = dir.join(&safe_rel);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            }
            fs::write(&dest, &program.code).map_err(|e| BrachisError::io_path(&dest, e))?;
        }
    }
    Ok(())
}

fn resolve_best_extension<'a>(config: &'a EvolutionConfig, language: &str) -> &'a str {
    if let Some(ext) = config
        .file_suffix
        .as_deref()
        .map(|s| s.trim_start_matches('.'))
        .filter(|s| !s.is_empty())
    {
        return ext;
    }
    if let Some(ext) = config
        .initial_program
        .as_ref()
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .filter(|s| !s.is_empty())
    {
        return ext;
    }
    match language.trim().to_ascii_lowercase().as_str() {
        "python" | "py" => "py",
        "rust" | "rs" => "rs",
        "javascript" | "js" => "js",
        "typescript" | "ts" => "ts",
        "cpp" | "c++" | "cc" => "cpp",
        "c" => "c",
        "go" => "go",
        "java" => "java",
        "julia" | "jl" => "jl",
        _ => "txt",
    }
}

/// Initializes a [`GitWorktreeStore`] when `workspace_dir` is a git repository.
pub(super) fn build_workspace_if_git(
    config: &EvolutionConfig,
    profile: &PresetProfile,
) -> Option<GitWorktreeStore> {
    if !config.workspace_dir.join(".git").exists() {
        return None;
    }
    let mut ws_cfg = GitWorktreeConfig::new(&config.workspace_dir, &config.state_dir);
    ws_cfg.strict_empty_scope = profile.strict_empty_scope;
    ws_cfg.target_file = config.initial_program.clone();
    Some(GitWorktreeStore::new(ws_cfg))
}
