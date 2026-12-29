//! Non-polluting diagnostic probes (`evolve_probe`: decompose, interleaved A/B bench,
//! optional same-container Docker multi-platform `A-B-B-A`, record-only evidence) and
//! hyperparameter search (`evolve_tpe_suggest`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use chrono::Utc;
use evolve_core::code::code_sha256;
use evolve_core::config::SandboxMode;
use evolve_core::eval::{
    DecomposeOptions, ProcessSpec, SandboxProfile, decompose_python_script_with_options,
    mann_whitney_u, measure_null_entry_us, run_timed_process_blocking, welch_ttest,
};
use evolve_core::model::{ParadigmAttempt, ParadigmStatus, Program, TpeParamSpec, TpeSpace};
use evolve_core::tuner::TunerAlgorithm;
use uuid::Uuid;

use super::{EngineMcpBackend, ManagedRun, round_dp};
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

struct DockerProbeReaper(String);
impl Drop for DockerProbeReaper {
    fn drop(&mut self) {
        if let Err(err) = Command::new("docker").args(["rm", "-f", &self.0]).output() {
            tracing::debug!(
                container = %self.0,
                error = %err,
                "failed removing temporary Docker probe container"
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

struct DockerAbRequest {
    image: String,
    platforms: Vec<String>,
    target: PathBuf,
    target_root: PathBuf,
    compare: PathBuf,
    compare_root: PathBuf,
    input_file: Option<PathBuf>,
    input_dir: Option<PathBuf>,
    makefun_mode: bool,
    env: Vec<(String, String)>,
    py_bin: String,
    warmup: usize,
    repeats: usize,
    alpha: f64,
    timeout: Duration,
}

fn sha256_hex(bytes: &[u8]) -> String {
    code_sha256(&String::from_utf8_lossy(bytes))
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

fn find_default_script(dir: &Path) -> Result<String, BackendError> {
    for candidate in ["solve.py", "solution.py", "main.py", "program.py"] {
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
    py_files.into_iter().next().ok_or_else(|| {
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
        let rel = match raw_path {
            Some(p) => sanitize_relative_path(p).map_err(BackendError::InvalidInput)?,
            None => find_default_script(&wt)?,
        };
        let abs = wt.join(&rel);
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
    let rel = sanitize_relative_path(raw).map_err(BackendError::InvalidInput)?;
    let abs = run.workspace_dir.join(&rel);
    if !abs.is_file() {
        return Err(BackendError::InvalidInput(format!(
            "{label}_path not found: {}",
            abs.display()
        )));
    }
    let source_text = fs::read_to_string(&abs).unwrap_or_default();
    Ok(ResolvedTarget {
        script_path: abs,
        root_dir: run.workspace_dir.clone(),
        source_text,
        _guard: None,
    })
}

/// Validates an optional read-only external or workspace-relative `input_path` / `input_dir`.
fn resolve_external_inputs(
    run: &ManagedRun,
    input_path: Option<&str>,
    input_dir: Option<&str>,
) -> Result<(Option<PathBuf>, Option<PathBuf>), BackendError> {
    let resolved_file = match input_path {
        Some(raw) => {
            let p = PathBuf::from(raw);
            let candidate = if p.is_absolute() {
                p
            } else if run.workspace_dir.join(&p).exists() {
                run.workspace_dir.join(&p)
            } else {
                p
            };
            if !candidate.is_file() {
                return Err(BackendError::InvalidInput(format!(
                    "input_path does not exist or is not a file: {}",
                    candidate.display()
                )));
            }
            Some(fs::canonicalize(&candidate).unwrap_or(candidate))
        }
        None => None,
    };
    let resolved_dir = match input_dir {
        Some(raw) => {
            let p = PathBuf::from(raw);
            let candidate = if p.is_absolute() {
                p
            } else if run.workspace_dir.join(&p).exists() {
                run.workspace_dir.join(&p)
            } else {
                p
            };
            if !candidate.is_dir() {
                return Err(BackendError::InvalidInput(format!(
                    "input_dir does not exist or is not a directory: {}",
                    candidate.display()
                )));
            }
            Some(fs::canonicalize(&candidate).unwrap_or(candidate))
        }
        None => None,
    };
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

fn hash_output_dir(dir: &Path) -> Option<String> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    if entries.is_empty() {
        return None;
    }
    entries.sort();
    let mut combined = String::new();
    for path in entries {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            combined.push_str(name);
            combined.push('\0');
        }
        if let Ok(bytes) = fs::read(&path) {
            combined.push_str(&String::from_utf8_lossy(&bytes));
            combined.push('\n');
        }
    }
    Some(code_sha256(&combined))
}

fn build_sandbox_for_run(run: &ManagedRun, extra_writable: &[PathBuf]) -> Option<SandboxProfile> {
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
        .unwrap_or_else(|| sandbox.is_some() && run.python_bin == "python3");
    let mut env_map = run.base_config.evaluator.docker_env.clone();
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

fn run_docker_ab_on_platform(
    req: &DockerAbRequest,
    platform: Option<&str>,
) -> Result<(PlatformAbResult, AbBenchStats), BackendError> {
    let cname = format!("evolve-probe-{}", Uuid::now_v7().simple());
    let mut args = vec![
        "run".to_owned(),
        "-d".to_owned(),
        "--init".to_owned(),
        "--network=none".to_owned(),
        "--name".to_owned(),
        cname.clone(),
    ];
    if let Some(plat) = platform {
        args.push("--platform".to_owned());
        args.push(plat.to_owned());
    }
    args.extend([
        "-v".to_owned(),
        format!("{}:/evo/target:ro", req.target_root.display()),
        "-v".to_owned(),
        format!("{}:/evo/compare:ro", req.compare_root.display()),
    ]);
    let in_mount = req
        .input_dir
        .as_deref()
        .or_else(|| req.input_file.as_ref().and_then(|f| f.parent()));
    if let Some(dir) = in_mount {
        args.push("-v".to_owned());
        args.push(format!("{}:/input:ro", dir.display()));
    }
    for (k, v) in &req.env {
        args.push("-e".to_owned());
        args.push(format!("{k}={v}"));
    }
    args.push(req.image.clone());
    args.extend(["sleep".to_owned(), "300".to_owned()]);

    let start_out = Command::new("docker").args(&args).output().map_err(|e| {
        BackendError::Internal(format!("failed launching docker probe container: {e}"))
    })?;
    if !start_out.status.success() {
        return Err(BackendError::InvalidInput(format!(
            "docker run failed for image {:?}: {}",
            req.image,
            compact_excerpt(&String::from_utf8_lossy(&start_out.stderr), 240)
        )));
    }
    let _reaper = DockerProbeReaper(cname.clone());

    let t_rel = req
        .target
        .strip_prefix(&req.target_root)
        .unwrap_or(&req.target)
        .to_string_lossy()
        .into_owned();
    let c_rel = req
        .compare
        .strip_prefix(&req.compare_root)
        .unwrap_or(&req.compare)
        .to_string_lossy()
        .into_owned();
    let input_arg = req.input_file.as_ref().and_then(|f| {
        let name = f.file_name()?.to_str()?;
        Some(format!("/input/{name}"))
    });

    let exec_one =
        |script_container_path: &str, out_subdir: &str| -> Result<(f64, String), BackendError> {
            let mut cmd = Command::new("docker");
            cmd.args(["exec"]);
            if req.makefun_mode {
                cmd.args(["-e", "MAKEFUN_INPUT_DIR=/input"]);
                cmd.args(["-e", &format!("MAKEFUN_OUTPUT_DIR=/tmp/{out_subdir}")]);
            }
            cmd.arg(&cname);
            cmd.arg(&req.py_bin);
            cmd.arg(script_container_path);
            if !req.makefun_mode
                && let Some(ref inp) = input_arg
            {
                cmd.arg(inp);
            }
            let started = Instant::now();
            let out = cmd.output().map_err(|e| {
                BackendError::Internal(format!("docker exec failed in {cname}: {e}"))
            })?;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            if started.elapsed() > req.timeout {
                return Err(BackendError::InvalidInput(format!(
                    "docker probe exceeded timeout {}s",
                    req.timeout.as_secs()
                )));
            }
            if !out.status.success() {
                return Err(BackendError::InvalidInput(format!(
                    "docker probe script failed (exit={:?}): {}",
                    out.status.code(),
                    compact_excerpt(&String::from_utf8_lossy(&out.stderr), 200)
                )));
            }
            Ok((elapsed_ms, sha256_hex(&out.stdout)))
        };

    for _ in 0..req.warmup {
        exec_one(&format!("/evo/target/{t_rel}"), "out_t")?;
        exec_one(&format!("/evo/compare/{c_rel}"), "out_c")?;
    }

    let mut target_ms = Vec::with_capacity(req.repeats);
    let mut compare_ms = Vec::with_capacity(req.repeats);
    let mut parity_ok = true;
    for r in 0..req.repeats {
        let ((t_t, t_sha), (c_t, c_sha)) = if r.is_multiple_of(2) {
            (
                exec_one(&format!("/evo/target/{t_rel}"), "out_t")?,
                exec_one(&format!("/evo/compare/{c_rel}"), "out_c")?,
            )
        } else {
            let c = exec_one(&format!("/evo/compare/{c_rel}"), "out_c")?;
            let t = exec_one(&format!("/evo/target/{t_rel}"), "out_t")?;
            (t, c)
        };
        if t_sha != c_sha {
            parity_ok = false;
        }
        target_ms.push(round_dp(t_t, 3));
        compare_ms.push(round_dp(c_t, 3));
    }

    let t_mean = target_ms.iter().sum::<f64>() / req.repeats as f64;
    let c_mean = compare_ms.iter().sum::<f64>() / req.repeats as f64;
    let speedup = if t_mean > 0.0 { c_mean / t_mean } else { 1.0 };
    let welch = welch_ttest(&target_ms, &compare_ms, req.alpha, false, false);
    let mw = mann_whitney_u(&target_ms, &compare_ms, req.alpha, false, false);
    let significant = match (&welch, &mw) {
        (Some(w), Some(m)) if req.repeats * 2 >= 8 => w.significant && m.significant,
        (Some(w), _) => w.significant,
        _ => false,
    };
    let plat_label = platform.unwrap_or("default").to_owned();
    let stats = AbBenchStats {
        target_mean_ms: round_dp(t_mean, 3),
        compare_mean_ms: round_dp(c_mean, 3),
        target_median_ms: round_dp(median(&target_ms), 3),
        compare_median_ms: round_dp(median(&compare_ms), 3),
        speedup: round_dp(speedup, 4),
        p_value: welch.map(|w| round_dp(w.p_value, 6)),
        mann_whitney_p_value: mw.map(|m| round_dp(m.p_value, 6)),
        significant,
        null_entry_ms: 0.0,
        repeats: req.repeats,
        target_samples_ms: target_ms,
        compare_samples_ms: compare_ms,
        output_parity_ok: Some(parity_ok),
    };
    let summary = PlatformAbResult {
        platform: plat_label,
        target_mean_ms: stats.target_mean_ms,
        compare_mean_ms: stats.compare_mean_ms,
        speedup: stats.speedup,
        output_parity_ok: parity_ok,
        repeats: req.repeats,
        notes: vec!["interleaved A-B-B-A same-container wall timing".to_owned()],
    };
    Ok((summary, stats))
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
        let run = self.get_run(&params.run_id).await?;
        match params.mode {
            ProbeModeArg::RecordOnly => self.probe_record_only(&run, params).await,
            ProbeModeArg::Decompose => self.probe_decompose(&run, params).await,
            ProbeModeArg::AbBench => self.probe_ab_bench(&run, params).await,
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
        )?;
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
        let exec = probe_exec_context(run, params.timeout_secs, &extra_env, &extra_writable);
        let repeats = params.repeats.unwrap_or(3).clamp(1, 20);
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
        let persisted = if params.persist_breakdown.unwrap_or(false) {
            if rep.valid {
                let breakdown = rep.mutually_exclusive_phases();
                run.handle
                    .record_phase_breakdown(breakdown, Some(rep.compile_load_ms))
                    .await?;
                true
            } else {
                probe_notes.push(
                    "decompose subprocess exited non-zero; refused to persist invalid breakdown"
                        .to_owned(),
                );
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
        )?;
        let use_makefun = detect_makefun_protocol(
            params.io_protocol,
            &[&target.source_text, &compare.source_text],
            input_dir.is_some(),
        );
        let warmup = params.warmup.unwrap_or(1).min(10);
        let repeats = params.repeats.unwrap_or(5).clamp(2, 50);
        let null_repeats = params.null_repeats.unwrap_or(3).min(20);
        let alpha = params.alpha.unwrap_or(0.05).clamp(1e-6, 0.5);

        let _guard = if run.exclusive_benchmark {
            Some(run.exclusive_eval_lock.lock().await)
        } else {
            None
        };

        if let Some(docker_image) = params.docker_image {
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
                alpha,
                timeout: Duration::from_secs(
                    params.timeout_secs.unwrap_or(run.timeout_secs).max(1),
                ),
            };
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
                        let (sum, st) = run_docker_ab_on_platform(&dreq, p.as_deref())?;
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
                let welch = welch_ttest(&target_ms, &compare_ms, alpha, false, false);
                let mw = mann_whitney_u(&target_ms, &compare_ms, alpha, false, false);
                let significant = match (&welch, &mw) {
                    (Some(w), Some(m)) if repeats * 2 >= 8 => w.significant && m.significant,
                    (Some(w), _) => w.significant,
                    _ => false,
                };
                Ok((
                    AbBenchStats {
                        target_mean_ms: round_dp(net_t_mean, 3),
                        compare_mean_ms: round_dp(net_c_mean, 3),
                        target_median_ms: round_dp(median(&target_ms), 3),
                        compare_median_ms: round_dp(median(&compare_ms), 3),
                        speedup: round_dp(speedup, 4),
                        p_value: welch.map(|w| round_dp(w.p_value, 6)),
                        mann_whitney_p_value: mw.map(|m| round_dp(m.p_value, 6)),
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
        let src = params
            .source_path
            .as_deref()
            .map(|rel| {
                let safe = sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?;
                fs::read_to_string(run.workspace_dir.join(safe)).map_err(|e| {
                    BackendError::InvalidInput(format!("failed to read source_path: {e}"))
                })
            })
            .transpose()?;
        let space = params.params.map(validate_tpe_space).transpose()?;
        let algo = match params
            .algorithm
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("sobol") => TunerAlgorithm::Sobol,
            Some("cmaes" | "cma_es") => TunerAlgorithm::CmaEs,
            Some("nsga2") => TunerAlgorithm::Nsga2,
            #[cfg(feature = "gp-ego")]
            Some("gp_ego" | "gpego" | "ego") => TunerAlgorithm::GpEgo,
            #[cfg(not(feature = "gp-ego"))]
            Some("gp_ego" | "gpego" | "ego") => {
                return Err(BackendError::InvalidInput(
                    "algorithm 'gp_ego' requires building evolve-mcp/evolve-core with --features gp-ego"
                        .to_owned(),
                ));
            }
            _ => TunerAlgorithm::MultivariateTpe,
        };
        let (trial, _) = run.handle.tpe_suggest(src.as_deref(), space, algo).await?;
        Ok(TpeSuggestOutput {
            run_id: params.run_id,
            trial_id: trial.trial_id,
            algorithm: format!("{algo:?}").to_ascii_lowercase(),
            params: trial.params,
            note:
                "apply values natively and pass tpe_trial_id to evolve_evaluate to close the loop"
                    .to_owned(),
        })
    }
}
