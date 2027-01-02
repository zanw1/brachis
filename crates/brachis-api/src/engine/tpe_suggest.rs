//! Hyperparameter search (`brachis_synthesize(action="tpe_suggest")`) and search-space validation helpers.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use brachis_core::governor::TpeSuggestOptions;
use brachis_core::model::{TpeParamSpec, TpeSpace};
use brachis_core::tuner::TunerAlgorithm;

use super::{EngineBackend, resolve_contained_path_in_root, resolve_contained_source_path};
use crate::error::ApiError;
use crate::types::*;

fn validate_tpe_space(items: Vec<TpeParamInput>) -> Result<TpeSpace, ApiError> {
    let mut params = Vec::with_capacity(items.len());
    for p in items {
        if p.name.trim().is_empty() {
            return Err(ApiError::InvalidInput(
                "TPE parameter name must not be empty".to_owned(),
            ));
        }
        match p.kind.to_ascii_lowercase().as_str() {
            "int" => {
                let low_f = p.low.unwrap_or(0.0);
                let high_f = p.high.unwrap_or(10.0);
                if !low_f.is_finite() || !high_f.is_finite() {
                    return Err(ApiError::InvalidInput(format!(
                        "TPE int parameter {:?} bounds must be finite",
                        p.name
                    )));
                }
                let (low, high) = (low_f as i64, high_f as i64);
                if low > high {
                    return Err(ApiError::InvalidInput(format!(
                        "TPE int parameter {:?} has low ({low}) > high ({high})",
                        p.name
                    )));
                }
                params.push(TpeParamSpec::Int {
                    name: p.name,
                    low,
                    high,
                    step: None,
                });
            }
            "categorical" => {
                if p.choices.is_empty() {
                    return Err(ApiError::InvalidInput(format!(
                        "TPE categorical parameter {:?} must provide non-empty choices",
                        p.name
                    )));
                }
                params.push(TpeParamSpec::Categorical {
                    name: p.name,
                    choices: p.choices,
                });
            }
            _ => {
                let low = p.low.unwrap_or(0.0);
                let high = p.high.unwrap_or(1.0);
                if !low.is_finite() || !high.is_finite() || low > high {
                    return Err(ApiError::InvalidInput(format!(
                        "TPE float parameter {:?} has invalid bounds [{low}, {high}]",
                        p.name
                    )));
                }
                if p.log_scale && low <= 0.0 {
                    return Err(ApiError::InvalidInput(format!(
                        "TPE log_scale parameter {:?} requires low > 0 (got {low})",
                        p.name
                    )));
                }
                params.push(TpeParamSpec::Float {
                    name: p.name,
                    low,
                    high,
                    log_scale: p.log_scale,
                });
            }
        }
    }
    Ok(TpeSpace { params })
}

impl EngineBackend {
    pub(super) async fn tpe_suggest_impl(
        &self,
        params: TpeSuggestParams,
    ) -> Result<TpeSuggestOutput, ApiError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        if params.apply_to_branch && params.branch_index.is_none() {
            return Err(ApiError::InvalidInput(
                "apply_to_branch=true requires branch_index".to_owned(),
            ));
        }
        let mut source_files: BTreeMap<String, String> = BTreeMap::new();
        let mut branch_worktree: Option<PathBuf> = None;

        if let Some(ref cid_raw) = params.candidate_id {
            let cid = Self::parse_cid(cid_raw)?;
            let prog = run.handle.inspect_program(cid).await?.ok_or_else(|| {
                ApiError::NotFound(format!("candidate {cid_raw} not found for tpe_suggest"))
            })?;
            if !prog.candidate_files.is_empty() {
                for (rel, content) in prog.candidate_files {
                    source_files.insert(rel, content);
                }
            } else {
                let ep = prog
                    .entrypoint_path
                    .unwrap_or_else(|| "solve.py".to_owned());
                source_files.insert(ep, prog.code);
            }
        } else if let Some(bidx) = params.branch_index {
            let grid = run.handle.branch_grid_state().await;
            let slot = grid.get(bidx).cloned().ok_or_else(|| {
                ApiError::InvalidInput(format!("branch_index {bidx} out of range"))
            })?;
            let wt = slot.worktree_path.clone().ok_or_else(|| {
                ApiError::InvalidInput(format!("branch_index {bidx} has no materialized worktree"))
            })?;
            branch_worktree = Some(wt.clone());
            if let Some(ref rel) = params.source_path {
                let target = resolve_contained_path_in_root(&wt, rel, "source_path")?;
                let text = fs::read_to_string(&target).map_err(|e| {
                    ApiError::InvalidInput(format!(
                        "failed to read branch source_path {}: {e}",
                        target.display()
                    ))
                })?;
                let norm_rel = target
                    .strip_prefix(&wt)
                    .unwrap_or(Path::new(rel))
                    .to_string_lossy()
                    .into_owned();
                source_files.insert(norm_rel, text);
            } else {
                // Scope scanning strictly to active candidate files in the branch worktree
                // (never sibling baselines, evaluators, or test harnesses).
                let mut target_rels: Vec<PathBuf> = Vec::new();
                if !run.base_config.candidate_paths.is_empty() {
                    for cp in &run.base_config.candidate_paths {
                        let rel = cp.strip_prefix(&run.workspace_dir).unwrap_or(cp.as_path());
                        target_rels.push(rel.to_path_buf());
                    }
                } else if let Some(ref init_p) = run.base_config.initial_program {
                    let rel = init_p
                        .strip_prefix(&run.workspace_dir)
                        .unwrap_or(init_p.as_path());
                    target_rels.push(rel.to_path_buf());
                } else if let Some(head_id) = slot.head_candidate_id
                    && let Ok(Some(head)) = run.handle.inspect_program(head_id).await
                {
                    if !head.candidate_files.is_empty() {
                        target_rels.extend(head.candidate_files.keys().map(PathBuf::from));
                    } else if let Some(ep) = head.entrypoint_path {
                        target_rels.push(PathBuf::from(ep));
                    }
                }

                for rel in &target_rels {
                    let candidate_file = wt.join(rel);
                    if candidate_file.is_file()
                        && let Ok(text) = fs::read_to_string(&candidate_file)
                    {
                        source_files.insert(rel.to_string_lossy().into_owned(), text);
                    }
                }
                if source_files.is_empty()
                    && let Ok(entries) = fs::read_dir(&wt)
                {
                    let mut fallback_paths: Vec<PathBuf> = entries
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            if !p.is_file() {
                                return false;
                            }
                            let is_code =
                                matches!(p.extension().and_then(|e| e.to_str()), Some("py" | "rs"));
                            let name = p
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("")
                                .to_ascii_lowercase();
                            let ignored = name.starts_with("seed_baseline")
                                || name.starts_with("evaluator")
                                || name.starts_with("verify_")
                                || name.starts_with("gen_")
                                || name.starts_with("test_");
                            is_code && !ignored
                        })
                        .collect();
                    fallback_paths.sort();
                    for p in fallback_paths {
                        if let Ok(text) = fs::read_to_string(&p)
                            && text.contains("EVOLVE-PARAM(")
                        {
                            let rel = p
                                .strip_prefix(&wt)
                                .unwrap_or(&p)
                                .to_string_lossy()
                                .into_owned();
                            source_files.insert(rel, text);
                        }
                    }
                }
            }
        } else if let Some(ref raw) = params.source_path {
            let target = resolve_contained_source_path(&run, raw, "source_path").await?;
            let text = fs::read_to_string(&target).map_err(|e| {
                ApiError::InvalidInput(format!(
                    "failed to read source_path {}: {e}",
                    target.display()
                ))
            })?;
            let rel = target
                .strip_prefix(&run.workspace_dir)
                .unwrap_or(Path::new(raw))
                .to_string_lossy()
                .into_owned();
            source_files.insert(rel, text);
        }

        let src = if source_files.is_empty() {
            None
        } else {
            let mut combined = String::new();
            for content in source_files.values() {
                combined.push_str(content);
                combined.push('\n');
            }
            Some(combined)
        };
        let space = params.params.map(validate_tpe_space).transpose()?;
        let requested_algorithm = params.algorithm.clone();
        let algo = match params.algorithm.as_deref() {
            Some(raw) => TunerAlgorithm::parse_strict(raw)
                .map_err(|e| ApiError::InvalidInput(e.to_string()))?,
            None => TunerAlgorithm::MultivariateTpe,
        };
        let baseline_id = params
            .baseline_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let client_id_for_write = params.client_id.clone();
        let lease_epoch_for_write = params.lease_epoch;
        let detail = run
            .handle
            .tpe_suggest_with_options(
                src.as_deref(),
                space,
                algo,
                TpeSuggestOptions {
                    request_id: params.request_id,
                    client_id: params.client_id,
                    lease_epoch: params.lease_epoch,
                    expected_revision: params.expected_revision,
                    requested_algorithm: requested_algorithm.clone(),
                    protocol_hash: params.protocol_hash,
                    baseline_id,
                    dataset_version: params.dataset_version,
                    n_startup_trials: params.n_startup_trials,
                },
            )
            .await
            .map_err(|e| ApiError::InvalidInput(e.to_string()))?;

        let want_patched = params.return_patched_source.unwrap_or_else(|| {
            params.apply_to_branch
                || (source_files.len() == 1
                    && (params.source_path.is_some() || params.branch_index.is_some()))
        });
        let mut patched_files = BTreeMap::new();
        let mut patched_source = None;
        let mut applied_branch_paths = Vec::new();
        if want_patched && !source_files.is_empty() && !detail.trial.params.is_empty() {
            let perturbed = brachis_core::code::local_variation::perturb_parameters_files(
                &source_files,
                &detail.trial.params,
                source_files.len() == 1,
            )
            .map_err(|e| ApiError::InvalidInput(e.to_string()))?;
            patched_files = perturbed.patched_files;
            if patched_files.len() == 1 {
                patched_source = patched_files.values().next().cloned();
            }
            if params.apply_to_branch && !patched_files.is_empty() {
                let _guard = Self::verify_mcp_write_guard(
                    &run,
                    brachis_core::storage::WriteAccessCategory::ResearchMutation,
                    client_id_for_write.as_deref(),
                    lease_epoch_for_write,
                    None,
                )
                .await?;
                if let Some(ref wt) = branch_worktree {
                    applied_branch_paths =
                        brachis_core::code::local_variation::stage_variation_files_into_worktree(
                            wt,
                            &patched_files,
                        )
                        .map_err(|e| ApiError::InvalidInput(e.to_string()))?;
                }
            }
        }
        Ok(TpeSuggestOutput {
            run_id: params.run_id,
            trial_id: detail.trial.trial_id,
            algorithm: detail.resolved_algorithm.clone(),
            params: detail.trial.params,
            note:
                "apply values natively (or use patched_files / apply_to_branch) and pass tpe_trial_id to brachis_evolve(action=\"freeze_proposal\") or brachis_evaluate to close the loop"
                    .to_owned(),
            requested_algorithm,
            resolved_algorithm: Some(detail.resolved_algorithm),
            sampling_phase: Some(detail.sampling_phase),
            valid_observations: Some(detail.valid_observations),
            space_hash: Some(detail.space_hash),
            skeleton_hash: detail.skeleton_hash,
            rng_state_digest: (!detail.rng_state_digest.is_empty())
                .then_some(detail.rng_state_digest),
            committed_revision: (detail.committed_revision > 0)
                .then_some(detail.committed_revision),
            idempotent_replay: detail.idempotent_replay,
            patched_files,
            patched_source,
            applied_branch_paths,
        })
    }
}
