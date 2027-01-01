//! Non-polluting diagnostic probes (`brachis_probe`: decompose, interleaved A/B bench,
//! optional same-container Docker multi-platform `A-B-B-A`, record-only evidence) and
//! hyperparameter search (`brachis_tpe_suggest`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use brachis_core::config::SandboxMode;
use brachis_core::eval::manifest::sha256_hex as core_sha256_hex;
use brachis_core::eval::{
    DecomposeOptions, ProcessSpec, SandboxProfile, decompose_python_script_with_options,
    mann_whitney_u, measure_null_entry_us, paired_ttest, run_timed_process_blocking, welch_ttest,
    wilcoxon_signed_rank,
};
use brachis_core::governor::TpeSuggestOptions;
use brachis_core::model::{ParadigmAttempt, ParadigmStatus, Program, TpeParamSpec, TpeSpace};
use brachis_core::storage::WriteAccessCategory;
use brachis_core::tuner::TunerAlgorithm;
use chrono::Utc;
use uuid::Uuid;

use super::probe_docker::{
    DockerAbRequest, DockerDecomposeRequest, run_docker_ab_on_platform, run_docker_decompose,
};
use super::{
    EngineMcpBackend, ManagedRun, contained_roots, resolve_contained_path_in_root,
    resolve_contained_source_path, round_dp,
};
use crate::backend::BackendError;
use crate::types::*;

struct TempProbeDirGuard(PathBuf);
impl Drop for TempProbeDirGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(
                path = %self.0.display(),
                error = %err,
                "failed removing temporary probe directory"
            );
        }
    }
}

struct ResolvedTarget {
    script_path: PathBuf,
    root_dir: PathBuf,
    source_text: String,
    _guard: Option<TempProbeDirGuard>,
}

struct MakefunIoEnv {
    input_dir: PathBuf,
    output_dir: PathBuf,
    _guard: TempProbeDirGuard,
}

struct ProbeExecContext {
    sandbox: Option<SandboxProfile>,
    isolated: bool,
    env: Vec<(String, String)>,
    py_bin: String,
    ws: PathBuf,
    timeout: Duration,
}

fn sha256_hex(bytes: &[u8]) -> String {
    core_sha256_hex(bytes)
}

fn clear_dir_contents(dir: &Path) -> std::io::Result<()> {
    if !dir.exists() {
        return fs::create_dir_all(dir);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            fs::remove_dir_all(&path)?;
        } else {
            fs::remove_file(&path)?;
        }
    }
    Ok(())
}

fn median(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) * 0.5
    } else {
        sorted[mid]
    }
}

fn stage_program_to_temp(program: &Program, label: &str) -> Result<ResolvedTarget, BackendError> {
    let dir =
        std::env::temp_dir().join(format!("evolve-probe-{label}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir)
        .map_err(|e| BackendError::Internal(format!("failed creating probe staging dir: {e}")))?;
    let entry_rel = if !program.candidate_files.is_empty() {
        for (rel, content) in &program.candidate_files {
            let safe = sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?;
            let dest = dir.join(&safe);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    BackendError::Internal(format!("failed creating parent dir: {e}"))
                })?;
            }
            fs::write(&dest, content).map_err(|e| {
                BackendError::Internal(format!("failed staging probe file {safe}: {e}"))
            })?;
        }
        program
            .entrypoint_path
            .clone()
            .filter(|ep| program.candidate_files.contains_key(ep))
            .or_else(|| program.candidate_files.keys().next().cloned())
            .ok_or_else(|| {
                BackendError::InvalidInput("candidate has no files to probe".to_owned())
            })?
    } else {
        let ep = program
            .entrypoint_path
            .clone()
            .unwrap_or_else(|| "candidate.py".to_owned());
        let safe = sanitize_relative_path(&ep).map_err(BackendError::InvalidInput)?;
        let dest = dir.join(&safe);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| BackendError::Internal(format!("failed creating parent dir: {e}")))?;
        }
        fs::write(&dest, &program.code)
            .map_err(|e| BackendError::Internal(format!("failed staging candidate code: {e}")))?;
        safe
    };
    let script_path = dir.join(&entry_rel);
    let source_text = fs::read_to_string(&script_path).unwrap_or_else(|_| program.code.clone());
    Ok(ResolvedTarget {
        script_path,
        root_dir: dir.clone(),
        source_text,
        _guard: Some(TempProbeDirGuard(dir)),
    })
}

fn is_auxiliary_probe_script(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "build_datasets",
        "evaluator",
        "eval_",
        "verify_",
        "gen_",
        "test_",
        "seed_baseline",
        "bench",
    ]
    .iter()
    .any(|prefix| lower.starts_with(prefix))
}

fn find_default_script(run: &ManagedRun, dir: &Path) -> Result<String, BackendError> {
    for raw in &run.base_config.candidate_paths {
        let p = Path::new(raw);
        let rel = p
            .strip_prefix(&run.workspace_dir)
            .unwrap_or(p)
            .to_string_lossy();
        let trimmed = rel.trim_start_matches("./");
        if !trimmed.is_empty() && dir.join(trimmed).is_file() {
            return Ok(trimmed.to_owned());
        }
    }
    if let Some(ref init_prog) = run.base_config.initial_program {
        let rel = init_prog
            .strip_prefix(&run.workspace_dir)
            .ok()
            .or_else(|| init_prog.file_name().map(Path::new));
        if let Some(r) = rel
            && dir.join(r).is_file()
        {
            return Ok(r.to_string_lossy().into_owned());
        }
    }
    for candidate in [
        "solver.py",
        "solve.py",
        "solution.py",
        "main.py",
        "program.py",
        "entry/main.py",
    ] {
        if dir.join(candidate).is_file() {
            return Ok(candidate.to_owned());
        }
    }
    let mut py_files = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension().and_then(|e| e.to_str()) == Some("py")
                && let Some(name) = p.file_name().and_then(|n| n.to_str())
            {
                py_files.push(name.to_owned());
            }
        }
    }
    py_files.sort();
    py_files
        .iter()
        .find(|name| !is_auxiliary_probe_script(name))
        .cloned()
        .or_else(|| py_files.into_iter().next())
        .ok_or_else(|| {
            BackendError::InvalidInput(format!(
                "no target_path supplied and no Python script found in {}",
                dir.display()
            ))
        })
}

async fn resolve_probe_target(
    run: &ManagedRun,
    raw_path: Option<&str>,
    branch_index: Option<usize>,
    candidate_id: Option<&str>,
    label: &str,
) -> Result<ResolvedTarget, BackendError> {
    if let Some(cid_raw) = candidate_id {
        let cid = EngineMcpBackend::parse_cid(cid_raw)?;
        let prog = run
            .handle
            .inspect_program(cid)
            .await?
            .ok_or_else(|| BackendError::NotFound(format!("candidate {cid_raw} not found")))?;
        return stage_program_to_temp(&prog, label);
    }
    if let Some(bidx) = branch_index {
        let grid = run.handle.branch_grid_state().await;
        let slot = grid.get(bidx).ok_or_else(|| {
            BackendError::InvalidInput(format!("branch_index {bidx} not initialized"))
        })?;
        let wt = slot.worktree_path.clone().ok_or_else(|| {
            BackendError::InvalidInput(format!("branch {bidx} has no materialized worktree"))
        })?;
        if !wt.is_dir() {
            return Err(BackendError::InvalidInput(format!(
                "branch {bidx} worktree missing at {}",
                wt.display()
            )));
        }
        let abs = match raw_path {
            Some(p) => resolve_contained_path_in_root(&wt, p, &format!("{label}_path"))?,
            None => wt.join(find_default_script(run, &wt)?),
        };
        if !abs.is_file() {
            return Err(BackendError::InvalidInput(format!(
                "{label} script not found in branch {bidx}: {}",
                abs.display()
            )));
        }
        let source_text = fs::read_to_string(&abs).unwrap_or_default();
        return Ok(ResolvedTarget {
            script_path: abs,
            root_dir: wt,
            source_text,
            _guard: None,
        });
    }
    let raw = raw_path.ok_or_else(|| {
        BackendError::InvalidInput(format!(
            "probe {label} requires {label}_path, {label}_branch_index, or {label}_candidate_id"
        ))
    })?;
    let abs = resolve_contained_source_path(run, raw, &format!("{label}_path")).await?;
    let root_dir = abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| run.workspace_dir.clone());
    let source_text = fs::read_to_string(&abs).unwrap_or_default();
    Ok(ResolvedTarget {
        script_path: abs,
        root_dir,
        source_text,
        _guard: None,
    })
}

/// Validates one optional read-only `input_path` or `input_dir` strictly inside the run's
/// workspace directory or materialized branch worktrees (rejecting `..`, NUL, out-of-root
/// absolute paths such as `/etc/hosts`, and symlink escapes).
fn resolve_contained_input_in_roots(
    roots: &[PathBuf],
    raw: &str,
    label: &str,
    expect_dir: bool,
) -> Result<PathBuf, BackendError> {
    if raw.contains('\0') {
        return Err(BackendError::InvalidInput(format!(
            "NUL byte rejected in {label}"
        )));
    }
    let canon_roots: Vec<PathBuf> = roots
        .iter()
        .filter_map(|r| fs::canonicalize(r).ok())
        .collect();
    let p = PathBuf::from(raw);
    let matches_kind = |path: &Path| {
        if expect_dir {
            path.is_dir()
        } else {
            path.is_file()
        }
    };
    let kind_label = if expect_dir { "directory" } else { "file" };
    if p.is_absolute() {
        if p.components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(BackendError::InvalidInput(format!(
                "path traversal '..' rejected in {label}"
            )));
        }
        if !matches_kind(&p) {
            return Err(BackendError::InvalidInput(format!(
                "{label} does not exist or is not a {kind_label}: {}",
                p.display()
            )));
        }
        let cand_canon = fs::canonicalize(&p).map_err(|e| {
            BackendError::InvalidInput(format!("failed canonicalizing {label} {raw:?}: {e}"))
        })?;
        if canon_roots.iter().any(|r| cand_canon.starts_with(r)) {
            return Ok(cand_canon);
        }
        return Err(BackendError::InvalidInput(format!(
            "{label} {raw:?} escapes workspace or branch worktree root"
        )));
    }
    let rel = sanitize_relative_path(raw).map_err(BackendError::InvalidInput)?;
    for (root, root_canon) in roots.iter().zip(canon_roots.iter()) {
        let candidate = root.join(&rel);
        if !matches_kind(&candidate) {
            continue;
        }
        let cand_canon = fs::canonicalize(&candidate).map_err(|e| {
            BackendError::InvalidInput(format!("failed canonicalizing {label} {rel:?}: {e}"))
        })?;
        if !cand_canon.starts_with(root_canon) {
            return Err(BackendError::InvalidInput(format!(
                "{label} {rel:?} escapes workspace or branch worktree root"
            )));
        }
        return Ok(cand_canon);
    }
    Err(BackendError::InvalidInput(format!(
        "{label} {rel:?} not found as a {kind_label} inside workspace or branch worktrees"
    )))
}

/// Validates optional read-only workspace/worktree-contained `input_path` / `input_dir`.
async fn resolve_external_inputs(
    run: &ManagedRun,
    input_path: Option<&str>,
    input_dir: Option<&str>,
) -> Result<(Option<PathBuf>, Option<PathBuf>), BackendError> {
    if input_path.is_none() && input_dir.is_none() {
        return Ok((None, None));
    }
    let roots = contained_roots(run).await;
    let resolved_file = input_path
        .map(|raw| resolve_contained_input_in_roots(&roots, raw, "input_path", false))
        .transpose()?;
    let resolved_dir = input_dir
        .map(|raw| resolve_contained_input_in_roots(&roots, raw, "input_dir", true))
        .transpose()?;
    Ok((resolved_file, resolved_dir))
}

fn prepare_makefun_env(
    input_file: Option<&Path>,
    input_dir: Option<&Path>,
) -> Result<MakefunIoEnv, BackendError> {
    let base = std::env::temp_dir().join(format!("evolve-makefun-{}", Uuid::now_v7().simple()));
    let staged_in = base.join("input");
    let staged_out = base.join("output");
    fs::create_dir_all(&staged_in)
        .map_err(|e| BackendError::Internal(format!("failed creating MAKEFUN_INPUT_DIR: {e}")))?;
    fs::create_dir_all(&staged_out)
        .map_err(|e| BackendError::Internal(format!("failed creating MAKEFUN_OUTPUT_DIR: {e}")))?;
    let active_input_dir = if let Some(dir) = input_dir {
        dir.to_path_buf()
    } else if let Some(file) = input_file {
        let name = file
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new("input.txt"));
        fs::copy(file, staged_in.join(name)).map_err(|e| {
            BackendError::InvalidInput(format!(
                "failed staging input file {} into MAKEFUN_INPUT_DIR: {e}",
                file.display()
            ))
        })?;
        staged_in
    } else {
        staged_in
    };
    Ok(MakefunIoEnv {
        input_dir: active_input_dir,
        output_dir: staged_out,
        _guard: TempProbeDirGuard(base),
    })
}

fn detect_makefun_protocol(
    requested: Option<ProbeIoProtocolArg>,
    source_texts: &[&str],
    has_input_dir: bool,
) -> bool {
    match requested {
        Some(ProbeIoProtocolArg::MakefunDir) => true,
        Some(ProbeIoProtocolArg::Argv) => false,
        None => {
            has_input_dir
                || source_texts
                    .iter()
                    .any(|s| s.contains("MAKEFUN_INPUT_DIR") || s.contains("MAKEFUN_OUTPUT_DIR"))
        }
    }
}

const EMPTY_OUTPUT_DIR_SENTINEL: &[u8] = b"__EMPTY_MAKEFUN_OUTPUT_DIR__";

fn hash_output_dir(dir: &Path) -> Option<String> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    if entries.is_empty() {
        return Some(sha256_hex(EMPTY_OUTPUT_DIR_SENTINEL));
    }
    entries.sort();
    let mut combined = Vec::new();
    for path in entries {
        if let Some(name) = path.file_name() {
            combined.extend_from_slice(name.as_encoded_bytes());
            combined.push(0);
        }
        if let Ok(bytes) = fs::read(&path) {
            combined.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            combined.extend_from_slice(&bytes);
            combined.push(b'\n');
        }
    }
    Some(sha256_hex(&combined))
}

pub(super) fn build_sandbox_for_run(
    run: &ManagedRun,
    extra_writable: &[PathBuf],
) -> Option<SandboxProfile> {
    if run.sandbox_mode == SandboxMode::TrustedHost {
        return None;
    }
    let mut writable = vec![run.workspace_dir.clone()];
    writable.extend(run.sandbox_writable_dirs.iter().cloned());
    writable.extend(extra_writable.iter().cloned());
    Some(
        SandboxProfile::restricted(writable)
            .with_unix_sockets(run.allow_unix_sockets.iter().cloned()),
    )
}

fn probe_exec_context(
    run: &ManagedRun,
    timeout_override: Option<u64>,
    extra_env: &BTreeMap<String, String>,
    extra_writable: &[PathBuf],
) -> ProbeExecContext {
    let sandbox = build_sandbox_for_run(run, extra_writable);
    let isolated = run
        .base_config
        .evaluator
        .python_isolated_flags
        .unwrap_or_else(|| {
            sandbox.is_some()
                && brachis_core::eval::python_bridge::is_python_interpreter_bin(&run.python_bin)
        });
    let mut env_map = BTreeMap::new();
    for (k, v) in extra_env {
        env_map.insert(k.clone(), v.clone());
    }
    ProbeExecContext {
        sandbox,
        isolated,
        env: env_map.into_iter().collect(),
        py_bin: run.python_bin.clone(),
        ws: run.workspace_dir.clone(),
        timeout: Duration::from_secs(timeout_override.unwrap_or(run.timeout_secs).max(1)),
    }
}

fn validate_tpe_space(items: Vec<TpeParamInput>) -> Result<TpeSpace, BackendError> {
    let mut params = Vec::with_capacity(items.len());
    for p in items {
        if p.name.trim().is_empty() {
            return Err(BackendError::InvalidInput(
                "TPE parameter name must not be empty".to_owned(),
            ));
        }
        match p.kind.to_ascii_lowercase().as_str() {
            "int" => {
                let low_f = p.low.unwrap_or(0.0);
                let high_f = p.high.unwrap_or(10.0);
                if !low_f.is_finite() || !high_f.is_finite() {
                    return Err(BackendError::InvalidInput(format!(
                        "TPE int parameter {:?} bounds must be finite",
                        p.name
                    )));
                }
                let (low, high) = (low_f as i64, high_f as i64);
                if low > high {
                    return Err(BackendError::InvalidInput(format!(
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
                    return Err(BackendError::InvalidInput(format!(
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
                    return Err(BackendError::InvalidInput(format!(
                        "TPE float parameter {:?} has invalid bounds [{low}, {high}]",
                        p.name
                    )));
                }
                if p.log_scale && low <= 0.0 {
                    return Err(BackendError::InvalidInput(format!(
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

impl EngineMcpBackend {
    pub(super) async fn probe_impl(
        &self,
        params: ProbeParams,
    ) -> Result<ProbeOutput, BackendError> {
        Self::reject_ser(&params)?;
        super::validate_user_env_vars(&params.env, "brachis_probe")?;
        let run = self.get_run(&params.run_id).await?;
        match params.mode {
            ProbeModeArg::RecordOnly => {
                let _guard = Self::verify_mcp_write_guard(
                    &run,
                    WriteAccessCategory::FactReconciliation,
                    params.client_id.as_deref(),
                    params.lease_epoch,
                    None,
                )
                .await?;
                self.probe_record_only(&run, params).await
            }
            ProbeModeArg::Decompose => {
                Self::ensure_not_strict_external(&run, "brachis_probe(decompose)").await?;
                self.probe_decompose(&run, params).await
            }
            ProbeModeArg::AbBench => {
                Self::ensure_not_strict_external(&run, "brachis_probe(ab_bench)").await?;
                self.probe_ab_bench(&run, params).await
            }
        }
    }

    async fn probe_record_only(
        &self,
        run: &ManagedRun,
        params: ProbeParams,
    ) -> Result<ProbeOutput, BackendError> {
        let pname = params
            .paradigm
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                BackendError::InvalidInput(
                    "mode=record_only requires non-empty paradigm".to_owned(),
                )
            })?;
        let id = format!("par_{}", Uuid::now_v7().simple());
        let hypothesis = params
            .hypothesis
            .or_else(|| params.evidence_summary.clone())
            .unwrap_or_else(|| pname.to_owned());
        run.handle
            .record_paradigm_attempt(ParadigmAttempt {
                id: id.clone(),
                run_id: params.run_id.clone(),
                paradigm: pname.to_owned(),
                search_mode: None,
                hypothesis,
                candidate_id: None,
                status: params
                    .status
                    .map(ParadigmStatusArg::into_core)
                    .unwrap_or(ParadigmStatus::Proposed),
                baseline_score: params.baseline_score,
                achieved_score: params.achieved_score,
                bottleneck_delta: None,
                failure_reason: params.failure_reason,
                evidence_summary: params.evidence_summary,
                created_at: Utc::now(),
            })
            .await?;
        Ok(ProbeOutput {
            run_id: params.run_id,
            mode: ProbeModeArg::RecordOnly,
            archive_modified: false,
            decompose: None,
            breakdown_persisted: None,
            ab_bench: None,
            platform_results: Vec::new(),
            paradigm_attempt_id: Some(id),
            notes: Vec::new(),
        })
    }

    async fn probe_decompose(
        &self,
        run: &ManagedRun,
        params: ProbeParams,
    ) -> Result<ProbeOutput, BackendError> {
        if params.persist_breakdown.unwrap_or(false) {
            let _guard = Self::verify_mcp_write_guard(
                run,
                WriteAccessCategory::ResearchMutation,
                params.client_id.as_deref(),
                params.lease_epoch,
                None,
            )
            .await?;
        }
        let target = resolve_probe_target(
            run,
            params.target_path.as_deref(),
            params.target_branch_index,
            params.target_candidate_id.as_deref(),
            "target",
        )
        .await?;
        let (input_file, input_dir) = resolve_external_inputs(
            run,
            params.input_path.as_deref(),
            params.input_dir.as_deref(),
        )
        .await?;
        let use_makefun = detect_makefun_protocol(
            params.io_protocol,
            &[&target.source_text],
            input_dir.is_some(),
        );
        let mut extra_env = params.env.clone();
        let mut extra_writable = Vec::new();
        let _makefun_guard = if use_makefun {
            let mf = prepare_makefun_env(input_file.as_deref(), input_dir.as_deref())?;
            extra_env.insert(
                "MAKEFUN_INPUT_DIR".to_owned(),
                mf.input_dir.to_string_lossy().into_owned(),
            );
            extra_env.insert(
                "MAKEFUN_OUTPUT_DIR".to_owned(),
                mf.output_dir.to_string_lossy().into_owned(),
            );
            extra_writable.push(mf.output_dir.clone());
            Some(mf)
        } else {
            None
        };

        let _guard = if run.exclusive_benchmark {
            Some(run.exclusive_eval_lock.lock().await)
        } else {
            None
        };
        let repeats = params.repeats.unwrap_or(3).clamp(1, 20);
        let docker_img = params.docker_image.clone().or_else(|| {
            (run.sandbox_mode == SandboxMode::Docker)
                .then(|| run.base_config.evaluator.docker_image.clone())
                .flatten()
        });
        if run.sandbox_mode == SandboxMode::Docker && docker_img.is_none() {
            return Err(BackendError::InvalidInput(
                "run sandbox_mode is 'docker', so brachis_probe requires a configured docker_image and refuses host fallback"
                    .to_owned(),
            ));
        }
        if let Some(image) = docker_img {
            let mut env_vec: Vec<(String, String)> = run
                .base_config
                .evaluator
                .docker_env
                .clone()
                .into_iter()
                .collect();
            for (k, v) in params.env {
                env_vec.push((k, v));
            }
            let dreq = DockerDecomposeRequest {
                image,
                platform: params
                    .platforms
                    .into_iter()
                    .next()
                    .or_else(|| run.base_config.evaluator.docker_platform.clone()),
                script: target.script_path.clone(),
                script_root: target.root_dir.clone(),
                input_file,
                input_dir,
                makefun_mode: use_makefun,
                env: env_vec,
                py_bin: run.python_bin.clone(),
                repeats,
                timeout: Duration::from_secs(
                    params.timeout_secs.unwrap_or(run.timeout_secs).max(1),
                ),
            };
            let iso_cfg = run.base_config.isolation.clone();
            let dto = tokio::task::spawn_blocking(move || run_docker_decompose(&dreq, &iso_cfg))
                .await
                .map_err(|e| {
                    BackendError::Internal(format!("docker decompose join error: {e}"))
                })??;
            let mut probe_notes =
                vec!["executed 4-phase decompose inside Docker container".to_owned()];
            let persisted = if params.persist_breakdown.unwrap_or(false) {
                if dto.valid {
                    let breakdown = BTreeMap::from([
                        ("imports".to_owned(), dto.imports_delta_ms),
                        ("compile".to_owned(), dto.compile_delta_ms),
                        ("solve".to_owned(), dto.solve_net_ms),
                    ]);
                    run.handle
                        .record_phase_breakdown(breakdown, Some(dto.compile_load_ms))
                        .await?;
                    true
                } else {
                    probe_notes.push("docker decompose failed; refused to persist".to_owned());
                    false
                }
            } else {
                false
            };
            return Ok(ProbeOutput {
                run_id: params.run_id,
                mode: ProbeModeArg::Decompose,
                archive_modified: false,
                decompose: Some(dto),
                breakdown_persisted: Some(persisted),
                ab_bench: None,
                platform_results: Vec::new(),
                paradigm_attempt_id: None,
                notes: probe_notes,
            });
        }
        let exec = probe_exec_context(run, params.timeout_secs, &extra_env, &extra_writable);
        let script_path = target.script_path.clone();
        let cwd_path = target.root_dir.clone();
        let rep = tokio::task::spawn_blocking(move || {
            decompose_python_script_with_options(&DecomposeOptions {
                python_bin: &exec.py_bin,
                script_path: &script_path,
                cwd: Some(&cwd_path),
                timeout: exec.timeout,
                repeats,
                sandbox: exec.sandbox.as_ref(),
                isolated_flags: exec.isolated,
                env: &exec.env,
            })
        })
        .await
        .map_err(|e| BackendError::Internal(format!("decompose join error: {e}")))??;
        let mut probe_notes = Vec::new();
        if use_makefun {
            probe_notes
                .push("executed with isolated MAKEFUN_INPUT_DIR/MAKEFUN_OUTPUT_DIR".to_owned());
        }
        let script_expects_input = fs::read_to_string(&target.script_path)
            .map(|src| {
                src.contains("if __name__")
                    || src.contains("sys.stdin")
                    || src.contains("sys.argv")
                    || src.contains("MAKEFUN_INPUT_DIR")
                    || src.contains("def solve")
            })
            .unwrap_or(false);
        let empty_input_anomaly = params.input_path.is_none()
            && params.input_dir.is_none()
            && script_expects_input
            && (rep.full_solve_ms <= rep.compile_load_ms * 1.05 || rep.solve_net_ms <= 0.05);
        if empty_input_anomaly {
            probe_notes.push(
                "empty-input anomaly: full_solve_ms <= compile_load_ms without input_path/input_dir; compile_tax_pct reflects zero-workload startup and was not persisted"
                    .to_owned(),
            );
        }
        let persisted = if params.persist_breakdown.unwrap_or(false) {
            if rep.valid && !empty_input_anomaly {
                let breakdown = rep.mutually_exclusive_phases();
                run.handle
                    .record_phase_breakdown(breakdown, Some(rep.compile_load_ms))
                    .await?;
                true
            } else if !rep.valid {
                probe_notes.push(
                    "decompose subprocess exited non-zero; refused to persist invalid breakdown"
                        .to_owned(),
                );
                false
            } else {
                false
            }
        } else {
            false
        };
        Ok(ProbeOutput {
            run_id: params.run_id,
            mode: ProbeModeArg::Decompose,
            archive_modified: false,
            decompose: Some(DecomposeReportDto {
                null_entry_ms: round_dp(rep.null_entry_ms, 3),
                imports_only_ms: round_dp(rep.imports_only_ms, 3),
                compile_load_ms: round_dp(rep.compile_load_ms, 3),
                full_solve_ms: round_dp(rep.full_solve_ms, 3),
                imports_delta_ms: round_dp(rep.imports_delta_ms, 3),
                compile_delta_ms: round_dp(rep.compile_delta_ms, 3),
                solve_net_ms: round_dp(rep.solve_net_ms, 3),
                compile_tax_pct: round_dp(rep.compile_tax_pct, 1),
                valid: rep.valid,
                notes: rep.notes,
            }),
            breakdown_persisted: Some(persisted),
            ab_bench: None,
            platform_results: Vec::new(),
            paradigm_attempt_id: None,
            notes: probe_notes,
        })
    }

    async fn probe_ab_bench(
        &self,
        run: &ManagedRun,
        params: ProbeParams,
    ) -> Result<ProbeOutput, BackendError> {
        let target = resolve_probe_target(
            run,
            params.target_path.as_deref(),
            params.target_branch_index,
            params.target_candidate_id.as_deref(),
            "target",
        )
        .await?;
        let compare = resolve_probe_target(
            run,
            params.compare_path.as_deref(),
            params.compare_branch_index,
            params.compare_candidate_id.as_deref(),
            "compare",
        )
        .await?;
        let (input_file, input_dir) = resolve_external_inputs(
            run,
            params.input_path.as_deref(),
            params.input_dir.as_deref(),
        )
        .await?;
        let use_makefun = detect_makefun_protocol(
            params.io_protocol,
            &[&target.source_text, &compare.source_text],
            input_dir.is_some(),
        );
        let warmup = params.warmup.unwrap_or(1).min(10);
        let repeats = params.repeats.unwrap_or(6).clamp(2, 50);
        let null_repeats = params.null_repeats.unwrap_or(3).min(20);
        let alpha = params.alpha.unwrap_or(0.05).clamp(1e-6, 0.5);

        let _guard = if run.exclusive_benchmark {
            Some(run.exclusive_eval_lock.lock().await)
        } else {
            None
        };

        let docker_img = params.docker_image.clone().or_else(|| {
            (run.sandbox_mode == SandboxMode::Docker)
                .then(|| run.base_config.evaluator.docker_image.clone())
                .flatten()
        });
        if run.sandbox_mode == SandboxMode::Docker && docker_img.is_none() {
            return Err(BackendError::InvalidInput(
                "run sandbox_mode is 'docker', so brachis_probe requires a configured docker_image and refuses host fallback"
                    .to_owned(),
            ));
        }
        if let Some(docker_image) = docker_img {
            let mut env_vec: Vec<(String, String)> = run
                .base_config
                .evaluator
                .docker_env
                .clone()
                .into_iter()
                .collect();
            for (k, v) in params.env {
                env_vec.push((k, v));
            }
            let dreq = DockerAbRequest {
                image: docker_image,
                platforms: params.platforms,
                target: target.script_path.clone(),
                target_root: target.root_dir.clone(),
                compare: compare.script_path.clone(),
                compare_root: compare.root_dir.clone(),
                input_file,
                input_dir,
                makefun_mode: use_makefun,
                env: env_vec,
                py_bin: run.python_bin.clone(),
                warmup,
                repeats,
                null_repeats,
                alpha,
                timeout: Duration::from_secs(
                    params.timeout_secs.unwrap_or(run.timeout_secs).max(1),
                ),
            };
            let iso_cfg = run.base_config.isolation.clone();
            let (platform_results, primary_stats) = tokio::task::spawn_blocking(
                move || -> Result<(Vec<PlatformAbResult>, AbBenchStats), BackendError> {
                    let plats: Vec<Option<String>> = if dreq.platforms.is_empty() {
                        vec![None]
                    } else {
                        dreq.platforms.iter().cloned().map(Some).collect()
                    };
                    let mut summaries = Vec::with_capacity(plats.len());
                    let mut first_stats = None;
                    for p in plats {
                        let (sum, st) = run_docker_ab_on_platform(&dreq, p.as_deref(), &iso_cfg)?;
                        if first_stats.is_none() {
                            first_stats = Some(st);
                        }
                        summaries.push(sum);
                    }
                    Ok((
                        summaries,
                        first_stats.ok_or_else(|| {
                            BackendError::Internal("no docker platforms executed".to_owned())
                        })?,
                    ))
                },
            )
            .await
            .map_err(|e| BackendError::Internal(format!("docker ab_bench join error: {e}")))??;
            return Ok(ProbeOutput {
                run_id: params.run_id,
                mode: ProbeModeArg::AbBench,
                archive_modified: false,
                decompose: None,
                breakdown_persisted: None,
                ab_bench: Some(primary_stats),
                platform_results,
                paradigm_attempt_id: None,
                notes: vec!["docker same-container A-B-B-A benchmark completed".to_owned()],
            });
        }

        let mut extra_env = params.env.clone();
        let mut extra_writable = Vec::new();
        let mf_env = if use_makefun {
            let mf = prepare_makefun_env(input_file.as_deref(), input_dir.as_deref())?;
            extra_env.insert(
                "MAKEFUN_INPUT_DIR".to_owned(),
                mf.input_dir.to_string_lossy().into_owned(),
            );
            extra_env.insert(
                "MAKEFUN_OUTPUT_DIR".to_owned(),
                mf.output_dir.to_string_lossy().into_owned(),
            );
            extra_writable.push(mf.output_dir.clone());
            Some(mf)
        } else {
            None
        };
        let exec = probe_exec_context(run, params.timeout_secs, &extra_env, &extra_writable);
        let t_script = target.script_path.clone();
        let c_script = compare.script_path.clone();
        let t_root = target.root_dir.clone();
        let c_root = compare.root_dir.clone();
        let mf_out_dir = mf_env.as_ref().map(|m| m.output_dir.clone());

        let (stats, mut notes) = tokio::task::spawn_blocking(
            move || -> Result<(AbBenchStats, Vec<String>), BackendError> {
                let prefix = |tail: Vec<String>| -> Vec<String> {
                    let mut a = if exec.isolated {
                        vec!["-P".into(), "-s".into()]
                    } else {
                        Vec::new()
                    };
                    a.extend(tail);
                    a
                };
                let mk_spec = |cwd: &Path, args: Vec<String>| {
                    let mut s = ProcessSpec::new(&exec.py_bin, prefix(args));
                    s.cwd = Some(cwd.to_path_buf());
                    s.timeout = exec.timeout;
                    s.sandbox = exec.sandbox.clone();
                    s.env = exec.env.clone();
                    s
                };
                let null_us = if null_repeats > 0 {
                    measure_null_entry_us(
                        &mk_spec(&exec.ws, vec!["-c".into(), "pass".into()]),
                        null_repeats,
                    )?
                } else {
                    0
                };
                let run_script = |script: &Path, cwd: &Path| {
                    if let Some(ref out_dir) = mf_out_dir {
                        clear_dir_contents(out_dir)?;
                    }
                    let mut args = vec![script.to_string_lossy().into_owned()];
                    if !use_makefun
                        && let Some(ref inp) = input_file
                    {
                        args.push(inp.to_string_lossy().into_owned());
                    }
                    run_timed_process_blocking(&mk_spec(cwd, args))
                };
                let mut notes = Vec::new();
                for w in 0..warmup {
                    let wt = run_script(&t_script, &t_root)?;
                    if !wt.succeeded() {
                        return Err(BackendError::InvalidInput(format!(
                            "ab_bench target failed during warmup {w} (exit={:?}, timed_out={}): {}",
                            wt.exit_code,
                            wt.timed_out,
                            compact_excerpt(&String::from_utf8_lossy(&wt.stderr), 200)
                        )));
                    }
                    let wc = run_script(&c_script, &c_root)?;
                    if !wc.succeeded() {
                        return Err(BackendError::InvalidInput(format!(
                            "ab_bench compare failed during warmup {w} (exit={:?}, timed_out={}): {}",
                            wc.exit_code,
                            wc.timed_out,
                            compact_excerpt(&String::from_utf8_lossy(&wc.stderr), 200)
                        )));
                    }
                }
                let mut target_ms = Vec::with_capacity(repeats);
                let mut compare_ms = Vec::with_capacity(repeats);
                let mut raw_target_ms = Vec::with_capacity(repeats);
                let mut raw_compare_ms = Vec::with_capacity(repeats);
                let mut parity_ok = true;
                for r in 0..repeats {
                    let (t_out, t_dir_hash, c_out, c_dir_hash) = if r.is_multiple_of(2) {
                        let t = run_script(&t_script, &t_root)?;
                        let th = mf_out_dir.as_deref().and_then(hash_output_dir);
                        let c = run_script(&c_script, &c_root)?;
                        let ch = mf_out_dir.as_deref().and_then(hash_output_dir);
                        (t, th, c, ch)
                    } else {
                        let c = run_script(&c_script, &c_root)?;
                        let ch = mf_out_dir.as_deref().and_then(hash_output_dir);
                        let t = run_script(&t_script, &t_root)?;
                        let th = mf_out_dir.as_deref().and_then(hash_output_dir);
                        (t, th, c, ch)
                    };
                    if !t_out.succeeded() {
                        return Err(BackendError::InvalidInput(format!(
                            "ab_bench target exited non-zero on repeat {r} (exit={:?}, timed_out={}): {}",
                            t_out.exit_code,
                            t_out.timed_out,
                            compact_excerpt(&String::from_utf8_lossy(&t_out.stderr), 200)
                        )));
                    }
                    if !c_out.succeeded() {
                        return Err(BackendError::InvalidInput(format!(
                            "ab_bench compare exited non-zero on repeat {r} (exit={:?}, timed_out={}): {}",
                            c_out.exit_code,
                            c_out.timed_out,
                            compact_excerpt(&String::from_utf8_lossy(&c_out.stderr), 200)
                        )));
                    }
                    let t_sig = t_dir_hash.unwrap_or_else(|| sha256_hex(&t_out.stdout));
                    let c_sig = c_dir_hash.unwrap_or_else(|| sha256_hex(&c_out.stdout));
                    if t_sig != c_sig {
                        parity_ok = false;
                    }
                    target_ms.push(round_dp(t_out.net_cpu_us(null_us) as f64 / 1000.0, 3));
                    compare_ms.push(round_dp(c_out.net_cpu_us(null_us) as f64 / 1000.0, 3));
                    raw_target_ms.push(t_out.total_cpu_us as f64 / 1000.0);
                    raw_compare_ms.push(c_out.total_cpu_us as f64 / 1000.0);
                }
                let net_t_mean = target_ms.iter().sum::<f64>() / repeats as f64;
                let net_c_mean = compare_ms.iter().sum::<f64>() / repeats as f64;
                let raw_t_mean = raw_target_ms.iter().sum::<f64>() / repeats as f64;
                let raw_c_mean = raw_compare_ms.iter().sum::<f64>() / repeats as f64;
                let speedup = if net_t_mean > 0.05 && net_c_mean > 0.0 {
                    net_c_mean / net_t_mean
                } else if raw_t_mean > 0.0 && raw_c_mean > 0.0 {
                    notes.push(
                        "net CPU time saturated near null_entry baseline; speedup falls back to raw CPU ratio"
                            .to_owned(),
                    );
                    raw_c_mean / raw_t_mean
                } else {
                    1.0
                };
                let paired_t = paired_ttest(&target_ms, &compare_ms, alpha, false, false);
                let wilcoxon = wilcoxon_signed_rank(&target_ms, &compare_ms, alpha, false, false);
                let welch = welch_ttest(&target_ms, &compare_ms, alpha, false, false);
                let mw = mann_whitney_u(&target_ms, &compare_ms, alpha, false, false);
                let p_value = paired_t
                    .as_ref()
                    .map(|p| round_dp(p.p_value, 6))
                    .or_else(|| welch.as_ref().map(|w| round_dp(w.p_value, 6)));
                let mw_p_value = wilcoxon
                    .as_ref()
                    .map(|w| round_dp(w.p_value, 6))
                    .or_else(|| mw.as_ref().map(|m| round_dp(m.p_value, 6)));
                let significant = match (&paired_t, &wilcoxon) {
                    (Some(pt), Some(wx)) if repeats >= 6 => pt.significant && wx.significant,
                    (Some(pt), _) => pt.significant,
                    _ => welch.as_ref().is_some_and(|w| w.significant),
                };
                Ok((
                    AbBenchStats {
                        target_mean_ms: round_dp(net_t_mean, 3),
                        compare_mean_ms: round_dp(net_c_mean, 3),
                        target_median_ms: round_dp(median(&target_ms), 3),
                        compare_median_ms: round_dp(median(&compare_ms), 3),
                        speedup: round_dp(speedup, 4),
                        p_value,
                        mann_whitney_p_value: mw_p_value,
                        significant,
                        null_entry_ms: round_dp(null_us as f64 / 1000.0, 3),
                        repeats,
                        target_samples_ms: target_ms,
                        compare_samples_ms: compare_ms,
                        output_parity_ok: Some(parity_ok),
                    },
                    notes,
                ))
            },
        )
        .await
        .map_err(|e| BackendError::Internal(format!("ab_bench join error: {e}")))??;
        if use_makefun {
            notes.push("executed with isolated MAKEFUN_INPUT_DIR/MAKEFUN_OUTPUT_DIR".to_owned());
        }
        let elapsed_ms = (stats
            .target_samples_ms
            .iter()
            .chain(stats.compare_samples_ms.iter())
            .sum::<f64>())
        .round() as u64;
        if let Err(err) = run
            .handle
            .record_usage(brachis_core::governor::RecordUsageRequest {
                usage_id: format!("auto_probe_{}", Uuid::now_v7().simple()),
                request_id: None,
                source: "auto_probe".to_owned(),
                candidate_id: None,
                attempt_id: None,
                model: None,
                input_tokens: None,
                output_tokens: None,
                total_tokens: None,
                actual_cost_usd: None,
                list_cost_usd: None,
                cost_basis: Some(brachis_core::storage::CostBasis::Unknown),
                missing_reason: Some("local_cpu_probe".to_owned()),
                execution_ms: Some(elapsed_ms),
                credibility: Some("engine_auto".to_owned()),
            })
            .await
        {
            tracing::debug!(error = %err, "auto probe usage_event recording skipped");
        }

        Ok(ProbeOutput {
            run_id: params.run_id,
            mode: ProbeModeArg::AbBench,
            archive_modified: false,
            decompose: None,
            breakdown_persisted: None,
            ab_bench: Some(stats),
            platform_results: Vec::new(),
            paradigm_attempt_id: None,
            notes,
        })
    }

    pub(super) async fn tpe_suggest_impl(
        &self,
        params: TpeSuggestParams,
    ) -> Result<TpeSuggestOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        if params.apply_to_branch && params.branch_index.is_none() {
            return Err(BackendError::InvalidInput(
                "apply_to_branch=true requires branch_index".to_owned(),
            ));
        }
        let mut source_files: BTreeMap<String, String> = BTreeMap::new();
        let mut branch_worktree: Option<PathBuf> = None;

        if let Some(ref cid_raw) = params.candidate_id {
            let cid = Self::parse_cid(cid_raw)?;
            let prog = run.handle.inspect_program(cid).await?.ok_or_else(|| {
                BackendError::NotFound(format!("candidate {cid_raw} not found for tpe_suggest"))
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
                BackendError::InvalidInput(format!("branch_index {bidx} out of range"))
            })?;
            let wt = slot.worktree_path.clone().ok_or_else(|| {
                BackendError::InvalidInput(format!(
                    "branch_index {bidx} has no materialized worktree"
                ))
            })?;
            branch_worktree = Some(wt.clone());
            if let Some(ref rel) = params.source_path {
                let target = resolve_contained_path_in_root(&wt, rel, "source_path")?;
                let text = fs::read_to_string(&target).map_err(|e| {
                    BackendError::InvalidInput(format!(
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
                BackendError::InvalidInput(format!(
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
                .map_err(|e| BackendError::InvalidInput(e.to_string()))?,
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
            .map_err(|e| BackendError::InvalidInput(e.to_string()))?;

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
            .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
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
                        .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
                }
            }
        }
        Ok(TpeSuggestOutput {
            run_id: params.run_id,
            trial_id: detail.trial.trial_id,
            algorithm: detail.resolved_algorithm.clone(),
            params: detail.trial.params,
            note:
                "apply values natively (or use patched_files / apply_to_branch) and pass tpe_trial_id to brachis_freeze_proposal or brachis_evaluate to close the loop"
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
