//! Backend implementations for the 5 breakthrough synthesis and verified export MCP tools:
//! `brachis_portfolio_dispatch`, `brachis_adversarial_cegis`, `brachis_extract_primitives`,
//! `brachis_eqsat_optimize`, and `brachis_export_champion`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use brachis_core::cegis::{
    CegisVerdict, CommandTarget, CounterexampleEntry, CounterexampleShrinker, DualOracleVerifier,
    OracleConfig, ShrinkerConfig,
};
use brachis_core::config::SandboxMode;
use brachis_core::eqsat::{AegraphLang, CandidateRewriteRule, EqSatConfig, EqSatOptimizer};
use brachis_core::eval::{ProcessSpec, RlimitConfig, run_timed_process_blocking};
use brachis_core::governor::{
    ExportChampionRequest, collect_instance_costs, extract_instance_features,
};
use brachis_core::model::Program;
use brachis_core::portfolio::{
    AutoFolioConfig, DispatchTargetLang, DispatcherConfig, DispatcherSynthesizer,
    InstanceObservation, PortfolioMember, ResidualCartAnalyzer, costs_from_task_scores,
    evaluate_autofolio_loocv, hydra::canonical_instance_key,
};
use brachis_core::reformulate::{CandidateSource, SourceLang};
use brachis_core::storage::WriteAccessCategory;
use brachis_core::storage::sqlite::CandidateQuery;
use uuid::Uuid;

use super::probe_tpe::build_sandbox_for_run;
use super::{
    EngineMcpBackend, ManagedRun, resolve_contained_path_in_root, resolve_contained_source_path,
    round_dp,
};
use crate::backend::BackendError;
use crate::types::*;

struct TempStageGuard(PathBuf);
impl Drop for TempStageGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(path = %self.0.display(), error = %err, "failed removing CEGIS temp dir");
        }
    }
}

struct StagedCommand {
    target: CommandTarget,
    fuzz_script_path: PathBuf,
    source: String,
    _guard: Option<TempStageGuard>,
}

const MAKEFUN_STDIN_WRAPPER: &str = r#"
import os, subprocess, sys, tempfile
script = sys.argv[1]
data = sys.stdin.buffer.read()
base_dir = os.environ.get("EVOLVE_CEGIS_IO_DIR") or None
with tempfile.TemporaryDirectory(dir=base_dir) as td:
    in_d = os.path.join(td, "in")
    out_d = os.path.join(td, "out")
    os.makedirs(in_d, exist_ok=True)
    os.makedirs(out_d, exist_ok=True)
    with open(os.path.join(in_d, "case_0.in"), "wb") as f:
        f.write(data)
    env = os.environ.copy()
    env["MAKEFUN_INPUT_DIR"] = in_d
    env["MAKEFUN_OUTPUT_DIR"] = out_d
    proc = subprocess.run([sys.executable, script], env=env, cwd=os.path.dirname(os.path.abspath(script)) or None)
    if proc.returncode != 0:
        sys.exit(proc.returncode)
    outs = sorted(f for f in os.listdir(out_d) if os.path.isfile(os.path.join(out_d, f)))
    if outs:
        with open(os.path.join(out_d, outs[0]), "rb") as f:
            sys.stdout.buffer.write(f.read())
"#;

const MAKEFUN_INPROC_FUZZ_WRAPPER: &str = r#"
import os, runpy, sys, tempfile
script = sys.argv[1]
data = sys.stdin.buffer.read()
base_dir = os.environ.get("EVOLVE_CEGIS_IO_DIR") or None
with tempfile.TemporaryDirectory(dir=base_dir) as td:
    in_d = os.path.join(td, "in")
    out_d = os.path.join(td, "out")
    os.makedirs(in_d, exist_ok=True)
    os.makedirs(out_d, exist_ok=True)
    with open(os.path.join(in_d, "case_0.in"), "wb") as f:
        f.write(data)
    os.environ["MAKEFUN_INPUT_DIR"] = in_d
    os.environ["MAKEFUN_OUTPUT_DIR"] = out_d
    sys.argv = [script]
    script_dir = os.path.dirname(os.path.abspath(script))
    if script_dir and script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    runpy.run_path(script, run_name="__main__")
"#;

const ARGV_STDIN_WRAPPER: &str = r#"
import os, subprocess, sys, tempfile
script = sys.argv[1]
data = sys.stdin.buffer.read()
cwd = os.path.dirname(os.path.abspath(script)) or None
if os.environ.get("EVOLVE_CEGIS_ARGV_MODE") == "file":
    base_dir = os.environ.get("EVOLVE_CEGIS_IO_DIR") or None
    with tempfile.TemporaryDirectory(dir=base_dir) as td:
        inp = os.path.join(td, "case_0.in")
        with open(inp, "wb") as f:
            f.write(data)
        proc = subprocess.run([sys.executable, script, inp], cwd=cwd)
        sys.exit(proc.returncode)
arg = data.decode("utf-8", "surrogateescape")
proc = subprocess.run([sys.executable, script, arg], cwd=cwd)
sys.exit(proc.returncode)
"#;

const ARGV_INPROC_FUZZ_WRAPPER: &str = r#"
import os, runpy, sys, tempfile
script = sys.argv[1]
data = sys.stdin.buffer.read()
script_dir = os.path.dirname(os.path.abspath(script))
if script_dir and script_dir not in sys.path:
    sys.path.insert(0, script_dir)
if os.environ.get("EVOLVE_CEGIS_ARGV_MODE") == "file":
    base_dir = os.environ.get("EVOLVE_CEGIS_IO_DIR") or None
    with tempfile.TemporaryDirectory(dir=base_dir) as td:
        inp = os.path.join(td, "case_0.in")
        with open(inp, "wb") as f:
            f.write(data)
        sys.argv = [script, inp]
        runpy.run_path(script, run_name="__main__")
else:
    arg = data.decode("utf-8", "surrogateescape")
    sys.argv = [script, arg]
    runpy.run_path(script, run_name="__main__")
"#;

/// Returns `true` when Python source reads `sys.argv` as a filesystem path.
fn source_opens_argv_as_file(source: &str) -> bool {
    source.contains("fileinput")
        || (source.contains("sys.argv")
            && ["open(", "Path(", "os.open(", "os.stat("]
                .iter()
                .any(|pat| source.contains(pat)))
}

/// Resolves an executable name or path to its canonical path on disk for equality checks.
fn resolve_exec_canonical(bin: &str) -> Option<PathBuf> {
    let p = Path::new(bin);
    if p.components().count() > 1 || p.is_absolute() {
        return fs::canonicalize(p).ok();
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return fs::canonicalize(&candidate).ok();
        }
    }
    None
}

/// Verifies `target` stays inside at least one canonicalized root in `roots` by checking its
/// deepest existing ancestor (blocks `..`, out-of-root absolute paths, and symlink escapes).
pub(super) fn resolve_contained_dir_in_roots(
    roots: &[PathBuf],
    raw: &Path,
    label: &str,
) -> Result<PathBuf, BackendError> {
    let raw_str = raw.to_string_lossy();
    if raw_str.contains('\0') {
        return Err(BackendError::InvalidInput(format!(
            "NUL byte rejected in {label}"
        )));
    }
    if raw
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(BackendError::InvalidInput(format!(
            "path traversal '..' rejected in {label}"
        )));
    }
    let canon_roots: Vec<PathBuf> = roots
        .iter()
        .filter_map(|r| fs::canonicalize(r).ok())
        .collect();
    if canon_roots.is_empty() {
        return Err(BackendError::InvalidInput(format!(
            "no valid containment roots available for {label}"
        )));
    }
    let abs = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        roots[0].join(raw)
    };
    let mut existing = abs.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            return Err(BackendError::InvalidInput(format!(
                "{label} {} has no existing ancestor",
                abs.display()
            )));
        };
        tail.push(name.to_os_string());
        existing = existing.parent().ok_or_else(|| {
            BackendError::InvalidInput(format!(
                "{label} {} has no existing parent directory",
                abs.display()
            ))
        })?;
    }
    // Also detect dangling symlinks directly at `abs` (`.exists()` is false for broken symlinks).
    if existing != abs
        && let Ok(meta) = fs::symlink_metadata(&abs)
        && meta.file_type().is_symlink()
    {
        return Err(BackendError::InvalidInput(format!(
            "{label} {} is a dangling symlink",
            abs.display()
        )));
    }
    let anc_canon = fs::canonicalize(existing).map_err(|e| {
        BackendError::InvalidInput(format!(
            "failed canonicalizing {label} {}: {e}",
            existing.display()
        ))
    })?;
    if !canon_roots.iter().any(|r| anc_canon.starts_with(r)) {
        return Err(BackendError::InvalidInput(format!(
            "{label} {} escapes allowed workspace/state roots",
            raw.display()
        )));
    }
    let mut resolved = anc_canon;
    for comp in tail.into_iter().rev() {
        resolved.push(comp);
    }
    Ok(resolved)
}

/// Writes wrapper script into a temp directory owned by `TempStageGuard` so `args[0]` is always
/// a real file path (never `-c`), enabling both `argv`/`makefun_dir` protocols and PEP 669 fuzzing.
fn write_wrapper_script(dir: &Path, name: &str, body: &str) -> Result<PathBuf, BackendError> {
    let path = dir.join(name);
    fs::write(&path, body)
        .map_err(|e| BackendError::Internal(format!("failed writing CEGIS wrapper {name}: {e}")))?;
    Ok(path)
}

struct StagedPythonCommandRequest<'a> {
    py_bin: &'a str,
    script: &'a Path,
    cwd: &'a Path,
    source: &'a str,
    io_protocol: Option<ProbeIoProtocolArg>,
    extra_env: &'a [(String, String)],
    wrap_dir: Option<PathBuf>,
    label: &'a str,
}

fn build_staged_python_command(
    req: StagedPythonCommandRequest<'_>,
) -> Result<StagedCommand, BackendError> {
    let StagedPythonCommandRequest {
        py_bin,
        script,
        cwd,
        source,
        io_protocol,
        extra_env,
        wrap_dir,
        label,
    } = req;
    let use_makefun = io_protocol == Some(ProbeIoProtocolArg::MakefunDir)
        || (io_protocol.is_none()
            && (source.contains("MAKEFUN_INPUT_DIR") || source.contains("MAKEFUN_OUTPUT_DIR")));
    let use_argv = !use_makefun && io_protocol == Some(ProbeIoProtocolArg::Argv);

    let (target_args, fuzz_script_path, guard) = if use_makefun || use_argv {
        let dir = match wrap_dir {
            Some(d) => d,
            None => {
                let d = std::env::temp_dir().join(format!(
                    "evolve-cegis-wrap-{label}-{}",
                    Uuid::now_v7().simple()
                ));
                fs::create_dir_all(&d).map_err(|e| {
                    BackendError::Internal(format!("failed creating CEGIS wrapper dir: {e}"))
                })?;
                d
            }
        };
        let (exec_body, fuzz_body) = if use_makefun {
            (MAKEFUN_STDIN_WRAPPER, MAKEFUN_INPROC_FUZZ_WRAPPER)
        } else {
            (ARGV_STDIN_WRAPPER, ARGV_INPROC_FUZZ_WRAPPER)
        };
        let exec_wrap = write_wrapper_script(&dir, "__evolve_cegis_exec__.py", exec_body)?;
        let fuzz_wrap = write_wrapper_script(&dir, "__evolve_cegis_fuzz__.py", fuzz_body)?;
        (
            vec![
                exec_wrap.to_string_lossy().into_owned(),
                script.to_string_lossy().into_owned(),
            ],
            fuzz_wrap,
            Some(TempStageGuard(dir)),
        )
    } else {
        (
            vec![script.to_string_lossy().into_owned()],
            script.to_path_buf(),
            wrap_dir.map(TempStageGuard),
        )
    };
    let mut target = CommandTarget::new(py_bin, target_args);
    target.cwd = Some(cwd.to_path_buf());
    target.env = extra_env.to_vec();
    Ok(StagedCommand {
        target,
        fuzz_script_path,
        source: source.to_owned(),
        _guard: guard,
    })
}

fn stage_program_script(
    program: &Program,
    py_bin: &str,
    io_protocol: Option<ProbeIoProtocolArg>,
    extra_env: &[(String, String)],
    label: &str,
) -> Result<StagedCommand, BackendError> {
    let dir =
        std::env::temp_dir().join(format!("evolve-cegis-{label}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir)
        .map_err(|e| BackendError::Internal(format!("failed creating CEGIS stage dir: {e}")))?;
    let entry_rel = if !program.candidate_files.is_empty() {
        for (rel, content) in &program.candidate_files {
            let safe = sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?;
            let dest = dir.join(&safe);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| BackendError::Internal(format!("failed creating subdir: {e}")))?;
            }
            fs::write(&dest, content)
                .map_err(|e| BackendError::Internal(format!("failed writing {safe}: {e}")))?;
        }
        program
            .entrypoint_path
            .clone()
            .filter(|ep| program.candidate_files.contains_key(ep))
            .or_else(|| program.candidate_files.keys().next().cloned())
            .ok_or_else(|| BackendError::InvalidInput("candidate has no files".to_owned()))?
    } else {
        let ep = program
            .entrypoint_path
            .clone()
            .unwrap_or_else(|| "candidate.py".to_owned());
        let safe = sanitize_relative_path(&ep).map_err(BackendError::InvalidInput)?;
        let dest = dir.join(&safe);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| BackendError::Internal(format!("failed creating subdir: {e}")))?;
        }
        fs::write(&dest, &program.code)
            .map_err(|e| BackendError::Internal(format!("failed writing {safe}: {e}")))?;
        safe
    };
    let abs = dir.join(&entry_rel);
    let source = fs::read_to_string(&abs).unwrap_or_default();
    build_staged_python_command(StagedPythonCommandRequest {
        py_bin,
        script: &abs,
        cwd: &dir,
        source: &source,
        io_protocol,
        extra_env,
        wrap_dir: Some(dir.clone()),
        label,
    })
}

fn is_auxiliary_py_script(name: &str) -> bool {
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

fn find_default_py(run: &ManagedRun, dir: &Path) -> Result<PathBuf, BackendError> {
    for raw in &run.base_config.candidate_paths {
        let p = Path::new(raw);
        let rel = p
            .strip_prefix(&run.workspace_dir)
            .unwrap_or(p)
            .to_string_lossy();
        let trimmed = rel.trim_start_matches("./");
        if !trimmed.is_empty() {
            let candidate = dir.join(trimmed);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    if let Some(ref init_prog) = run.base_config.initial_program {
        let rel = init_prog
            .strip_prefix(&run.workspace_dir)
            .ok()
            .or_else(|| init_prog.file_name().map(Path::new));
        if let Some(r) = rel {
            let candidate = dir.join(r);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    for name in [
        "solver.py",
        "solve.py",
        "solution.py",
        "main.py",
        "program.py",
        "entry/main.py",
    ] {
        let p = dir.join(name);
        if p.is_file() {
            return Ok(p);
        }
    }
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| BackendError::InvalidInput(format!("failed reading {}: {e}", dir.display())))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("py"))
        .collect();
    found.sort();
    found
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_none_or(|name| !is_auxiliary_py_script(name))
        })
        .cloned()
        .or_else(|| found.into_iter().next())
        .ok_or_else(|| {
            BackendError::InvalidInput(format!("no Python script found in {}", dir.display()))
        })
}

struct CegisCommandRequest<'a> {
    candidate_id: Option<&'a str>,
    branch_index: Option<usize>,
    target_path: Option<&'a str>,
    py_bin: &'a str,
    io_protocol: Option<ProbeIoProtocolArg>,
    extra_env: &'a [(String, String)],
    label: &'a str,
}

async fn resolve_cegis_command(
    run: &ManagedRun,
    req: CegisCommandRequest<'_>,
) -> Result<StagedCommand, BackendError> {
    let CegisCommandRequest {
        candidate_id,
        branch_index,
        target_path,
        py_bin,
        io_protocol,
        extra_env,
        label,
    } = req;
    if let Some(cid_raw) = candidate_id {
        let cid = EngineMcpBackend::parse_cid(cid_raw)?;
        let prog = run.handle.inspect_program(cid).await?.ok_or_else(|| {
            BackendError::NotFound(format!("{label} candidate {cid_raw} not found"))
        })?;
        return stage_program_script(&prog, py_bin, io_protocol, extra_env, label);
    }
    if let Some(bidx) = branch_index {
        let grid = run.handle.branch_grid_state().await;
        let slot = grid.get(bidx).ok_or_else(|| {
            BackendError::InvalidInput(format!("branch_index {bidx} not initialized"))
        })?;
        let wt = slot
            .worktree_path
            .clone()
            .ok_or_else(|| BackendError::InvalidInput(format!("branch {bidx} has no worktree")))?;
        let script = match target_path {
            Some(rel) => resolve_contained_path_in_root(&wt, rel, &format!("{label}_path"))?,
            None => find_default_py(run, &wt)?,
        };
        if !script.is_file() {
            return Err(BackendError::InvalidInput(format!(
                "{label} script missing in branch {bidx}: {}",
                script.display()
            )));
        }
        let source = fs::read_to_string(&script).unwrap_or_default();
        return build_staged_python_command(StagedPythonCommandRequest {
            py_bin,
            script: &script,
            cwd: &wt,
            source: &source,
            io_protocol,
            extra_env,
            wrap_dir: None,
            label,
        });
    }
    let raw = target_path.ok_or_else(|| {
        BackendError::InvalidInput(format!(
            "CEGIS {label} requires {label}_candidate_id, branch_index, or {label}_path"
        ))
    })?;
    let script = resolve_contained_source_path(run, raw, &format!("{label}_path")).await?;
    let script_cwd = script
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| run.workspace_dir.clone());
    let source = fs::read_to_string(&script).unwrap_or_default();
    build_staged_python_command(StagedPythonCommandRequest {
        py_bin,
        script: &script,
        cwd: &script_cwd,
        source: &source,
        io_protocol,
        extra_env,
        wrap_dir: None,
        label,
    })
}

fn cegis_verdict_detail(verdict: &CegisVerdict) -> String {
    match verdict {
        CegisVerdict::Verified => "all inputs verified within anytime cap".to_owned(),
        CegisVerdict::WrongOutput {
            expected_sha256,
            actual_sha256,
        } => format!(
            "stdout mismatch (expected {}.., actual {}..)",
            &expected_sha256[..expected_sha256.len().min(12)],
            &actual_sha256[..actual_sha256.len().min(12)]
        ),
        CegisVerdict::CertificateRejected { exit_code, reason } => {
            format!("certificate rejected (exit={exit_code:?}): {reason}")
        }
        CegisVerdict::Crash {
            exit_code,
            signal,
            stderr_excerpt,
        } => format!(
            "crash (exit={exit_code:?}, signal={signal:?}): {}",
            compact_excerpt(stderr_excerpt, 160)
        ),
        CegisVerdict::TimeoutBlowup {
            elapsed_ms,
            timeout_cap_ms,
        } => format!("timeout blowup ({elapsed_ms}ms > cap {timeout_cap_ms}ms)"),
        CegisVerdict::SeedFailed { exit_code, reason } => {
            format!("seed failed (exit={exit_code:?}): {reason}")
        }
    }
}

impl EngineMcpBackend {
    pub(super) async fn portfolio_dispatch_impl(
        &self,
        params: PortfolioDispatchParams,
    ) -> Result<PortfolioDispatchOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::ResearchMutation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        let mut portfolio = if params.include_archive_members {
            run.handle.portfolio_snapshot().await
        } else {
            brachis_core::portfolio::HydraPortfolio::with_config(
                brachis_core::portfolio::HydraConfig {
                    max_size: brachis_core::portfolio::MAX_PORTFOLIO_SIZE,
                    min_vbs_gain_ratio: 0.0,
                    min_instances: 1,
                    baseline_costs_ms: std::collections::BTreeMap::new(),
                },
            )
        };
        let mut instance_features = params.instance_features.clone();
        let mut archive_compile_tax_ms: Option<f64> = None;

        if params.include_archive_members {
            let candidates = run
                .handle
                .search_archive(CandidateQuery {
                    limit: 64,
                    ..Default::default()
                })
                .await?;
            for prog in &candidates {
                if let Some(ref rep) = prog.eval_report {
                    if archive_compile_tax_ms.is_none() {
                        archive_compile_tax_ms = rep
                            .measurements
                            .compile_tax_ms
                            .filter(|v| v.is_finite() && *v >= 0.0);
                    }
                    for (inst, fmap) in extract_instance_features(rep) {
                        instance_features.entry(inst).or_insert(fmap);
                    }
                    if prog.is_accepted()
                        && let Some(costs) = collect_instance_costs(rep)
                    {
                        let label = prog
                            .paradigm
                            .clone()
                            .unwrap_or_else(|| format!("cand_{}", prog.iteration_found));
                        let member = PortfolioMember::new(prog.id.to_string(), label, costs);
                        let _outcome = portfolio.try_admit(member);
                    }
                }
            }
        }

        let mut resolved_members: Vec<(String, String, std::collections::BTreeMap<String, f64>)> =
            Vec::new();
        for m in params.members {
            let costs = if !m.per_instance_cost_ms.is_empty() {
                m.per_instance_cost_ms
            } else if !m.per_task_scores.is_empty() {
                costs_from_task_scores(&m.per_task_scores, 1_000.0)
            } else {
                continue;
            };
            let label = m.label.unwrap_or_else(|| m.candidate_id.clone());
            resolved_members.push((m.candidate_id, label, costs));
        }

        // Seed an order-invariant worst-case reference envelope for isolated multi-member calls
        // so the first admitted specialist receives its true symmetric Shapley attribution.
        // Preserve any archive members that were already admitted when `include_archive_members=true`.
        if portfolio.baseline_costs_ms().is_empty() && resolved_members.len() >= 2 {
            let prior_members: Vec<PortfolioMember> = portfolio.members().to_vec();
            let mut baseline_env: std::collections::BTreeMap<String, f64> =
                std::collections::BTreeMap::new();
            for m in &prior_members {
                for (inst, &cost) in &m.per_instance_cost_ms {
                    if cost.is_finite() && cost > 0.0 {
                        baseline_env
                            .entry(inst.clone())
                            .and_modify(|prev| *prev = prev.max(cost))
                            .or_insert(cost);
                    }
                }
            }
            for (_, _, costs) in &resolved_members {
                for (inst, &cost) in costs {
                    if cost.is_finite() && cost > 0.0 {
                        baseline_env
                            .entry(inst.clone())
                            .and_modify(|prev| *prev = prev.max(cost))
                            .or_insert(cost);
                    }
                }
            }
            if !baseline_env.is_empty() {
                portfolio = brachis_core::portfolio::HydraPortfolio::with_config(
                    brachis_core::portfolio::HydraConfig {
                        max_size: brachis_core::portfolio::MAX_PORTFOLIO_SIZE,
                        min_vbs_gain_ratio: 0.0,
                        min_instances: 1,
                        baseline_costs_ms: baseline_env,
                    },
                );
                for prior in prior_members {
                    let _outcome = portfolio.admit_explicit(prior);
                }
            }
        }

        for (candidate_id, label, costs) in resolved_members {
            let member = PortfolioMember::new(candidate_id, label, costs);
            let _outcome = portfolio.admit_explicit(member);
        }

        if portfolio.is_empty() {
            return Err(BackendError::InvalidInput(
                "portfolio has no specialists with per-instance costs or per-task scores"
                    .to_owned(),
            ));
        }

        let eval = portfolio.evaluate();
        let obs: Vec<InstanceObservation> = eval
            .per_instance_vbs_ms
            .iter()
            .map(|(inst, &cost)| InstanceObservation {
                instance_id: inst.clone(),
                features: instance_features.get(inst).cloned().unwrap_or_default(),
                residual_time_share: eval
                    .per_instance_residual_share
                    .get(inst)
                    .copied()
                    .unwrap_or(0.0),
                cost_ms: cost,
            })
            .collect();
        let top_residual_cluster = ResidualCartAnalyzer::new()
            .analyze(&obs)
            .into_iter()
            .next()
            .map(|c| ResidualClusterSummary {
                predicate: c.predicate,
                residual_time_share_pct: round_dp(c.residual_time_share_pct, 1),
                mean_cost_ms: round_dp(c.mean_cost_ms, 2),
                instance_count: c.instance_count,
            });

        let auto_lambda =
            if eval.single_best_total_cost_ms.is_finite() && eval.single_best_total_cost_ms > 0.0 {
                (eval.single_best_total_cost_ms * 0.005).clamp(1e-4, 1.0)
            } else {
                1.0
            };
        let compile_tax_ms = params
            .compile_tax_per_extra_member_ms
            .filter(|v| v.is_finite() && *v >= 0.0)
            .or(archive_compile_tax_ms)
            .unwrap_or(0.0);
        let feature_costs_for_af = params.feature_cost_ms.clone();
        let synth = DispatcherSynthesizer::new(DispatcherConfig {
            max_depth: params.max_depth.unwrap_or(3),
            lambda_leaf: params.lambda_leaf.unwrap_or(auto_lambda),
            compile_tax_per_extra_member_ms: compile_tax_ms,
            feature_cost_ms: params.feature_cost_ms,
            min_leaf_support_override: params.min_leaf_support,
        });
        let dispatched = synth.synthesize(
            portfolio.members(),
            &instance_features,
            params.target_lang.into_core(),
        )?;

        let mut used_features = dispatched.used_features;
        let mut cv_folds = dispatched.cv_folds;
        let mut cv_dispatched_cost_ms = round_dp(dispatched.cv_dispatched_cost_ms, 3);
        let mut passes_anti_overfit_cv = dispatched.passes_anti_overfit_cv;
        let mut emitted_code = dispatched.emitted_code;
        let mut inlined_single_file_source = dispatched.inlined_single_file_source;
        let mut autofolio_loocv = None;

        let aligned_instances = instance_features
            .keys()
            .filter(|inst| {
                portfolio
                    .members()
                    .iter()
                    .all(|m| m.cost_on(inst).is_some())
                    || portfolio
                        .members()
                        .iter()
                        .all(|m| m.cost_on(canonical_instance_key(inst)).is_some())
            })
            .count();
        if (cv_folds == 0 || !passes_anti_overfit_cv)
            && portfolio.members().len() >= 2
            && aligned_instances >= 4
        {
            let af = evaluate_autofolio_loocv(
                portfolio.members(),
                &instance_features,
                &AutoFolioConfig {
                    feature_costs_ms: feature_costs_for_af,
                    compile_tax_ms_per_specialist: compile_tax_ms,
                    ..AutoFolioConfig::default()
                },
            );
            let selected = af.fold_count >= 4 && af.loocv_cost_ms < eval.single_best_total_cost_ms;
            if selected {
                cv_folds = af.fold_count;
                cv_dispatched_cost_ms = round_dp(af.loocv_cost_ms, 3);
                passes_anti_overfit_cv = af.beats_single_best;
                used_features = af.used_features.into_iter().collect();
                emitted_code = match params.target_lang.into_core() {
                    DispatchTargetLang::Python => af.emitted_python,
                    DispatchTargetLang::Rust => af.emitted_rust,
                };
                // Clear stale CART inlined source so it never contradicts AutoFolio `emitted_code`.
                inlined_single_file_source = None;
            }
            autofolio_loocv = Some(AutoFolioLoocvSummaryDto {
                fold_count: af.fold_count,
                member_count: af.member_count,
                vbs_cost_ms: round_dp(af.vbs_cost_ms, 3),
                single_best_cost_ms: round_dp(af.single_best_cost_ms, 3),
                raw_loocv_runtime_ms: round_dp(af.raw_loocv_runtime_ms, 3),
                total_feature_cost_ms: round_dp(af.total_feature_cost_ms, 3),
                compile_tax_ms: round_dp(af.compile_tax_ms, 3),
                loocv_cost_ms: round_dp(af.loocv_cost_ms, 3),
                beats_single_best: af.beats_single_best,
                used_specialists: af.used_specialists.into_iter().collect(),
                selected_as_emitter: selected,
            });
        }

        if params.emit_filename.is_some() && params.emit_to_branch.is_none() {
            return Err(BackendError::InvalidInput(
                "emit_filename requires emit_to_branch to specify the target branch worktree"
                    .to_owned(),
            ));
        }
        let emitted_path = if let Some(bidx) = params.emit_to_branch {
            let grid = run.handle.branch_grid_state().await;
            let wt = grid
                .get(bidx)
                .and_then(|s| s.worktree_path.clone())
                .ok_or_else(|| {
                    BackendError::InvalidInput(format!(
                        "branch {bidx} has no materialized worktree"
                    ))
                })?;
            let default_name = match params.target_lang.into_core() {
                DispatchTargetLang::Python => "dispatcher.py",
                DispatchTargetLang::Rust => "dispatcher.rs",
            };
            let rel =
                sanitize_relative_path(params.emit_filename.as_deref().unwrap_or(default_name))
                    .map_err(BackendError::InvalidInput)?;
            let dest = resolve_contained_dir_in_roots(
                std::slice::from_ref(&wt),
                &wt.join(&rel),
                "emit_to_branch destination",
            )?;
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| BackendError::Internal(format!("failed creating dir: {e}")))?;
            }
            fs::write(&dest, &emitted_code)
                .map_err(|e| BackendError::Internal(format!("failed writing dispatcher: {e}")))?;
            Some(dest.to_string_lossy().into_owned())
        } else {
            None
        };

        let persisted =
            if params.include_archive_members || run.handle.portfolio_snapshot().await.is_empty() {
                run.handle
                    .persist_portfolio_state(portfolio.clone())
                    .await?;
                true
            } else {
                false
            };

        Ok(PortfolioDispatchOutput {
            run_id: params.run_id,
            member_count: portfolio.len(),
            vbs_total_cost_ms: round_dp(eval.vbs_total_cost_ms, 3),
            single_best_member_id: eval.single_best_member_id,
            single_best_total_cost_ms: round_dp(eval.single_best_total_cost_ms, 3),
            vbs_gap_ms: round_dp(eval.vbs_gap_ms, 3),
            vbs_gap_ratio: round_dp(eval.vbs_gap_ratio, 4),
            submodular_utility: round_dp(eval.submodular_utility, 4),
            shapley_values: eval
                .shapley_values
                .into_iter()
                .map(|(k, v)| (k, round_dp(v, 4)))
                .collect(),
            top_residual_cluster,
            used_features,
            training_dispatched_cost_ms: round_dp(dispatched.training_dispatched_cost_ms, 3),
            cv_folds,
            cv_dispatched_cost_ms,
            passes_anti_overfit_cv,
            target_lang: params.target_lang,
            emitted_path,
            emitted_code,
            needs_tail_micro_specialist: dispatched.needs_tail_micro_specialist,
            inlined_single_file_source,
            compile_tax_ms: params
                .compile_tax_per_extra_member_ms
                .filter(|v| v.is_finite() && *v >= 0.0)
                .or(archive_compile_tax_ms)
                .or_else(|| autofolio_loocv.as_ref().map(|af| af.compile_tax_ms))
                .map(|v| round_dp(v, 3)),
            autofolio_loocv,
            persisted,
        })
    }

    pub(super) async fn adversarial_cegis_impl(
        &self,
        params: AdversarialCegisParams,
    ) -> Result<AdversarialCegisOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::ResearchMutation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        Self::ensure_not_strict_external(&run, "brachis_adversarial_cegis").await?;
        if run.sandbox_mode == SandboxMode::Docker {
            return Err(BackendError::InvalidInput(
                "brachis_adversarial_cegis refuses host execution when sandbox_mode=docker; use sandbox_mode=local or trusted_host"
                    .to_owned(),
            ));
        }
        super::validate_user_env_vars(&params.env, "brachis_adversarial_cegis")?;
        if let Some(ref custom_py) = params.python_bin
            && run.sandbox_mode != SandboxMode::TrustedHost
            && custom_py != &run.python_bin
        {
            let matches_canon = resolve_exec_canonical(custom_py)
                .zip(resolve_exec_canonical(&run.python_bin))
                .is_some_and(|(a, b)| a == b);
            if !matches_canon {
                return Err(BackendError::InvalidInput(format!(
                    "custom python_bin {custom_py:?} is not permitted when sandbox_mode={:?} (expected {:?})",
                    run.sandbox_mode, run.python_bin
                )));
            }
        }
        let py_bin = params.python_bin.unwrap_or_else(|| run.python_bin.clone());
        let io_protocol = params.io_protocol;
        let has_input_files = !params.input_files.is_empty();
        let mut extra_env: Vec<(String, String)> = params.env.into_iter().collect();
        let io_temp_dir =
            std::env::temp_dir().join(format!("evolve-cegis-io-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&io_temp_dir).map_err(|e| {
            BackendError::Internal(format!("failed creating CEGIS temp IO dir: {e}"))
        })?;
        let _io_temp_guard = TempStageGuard(io_temp_dir.clone());
        extra_env.push((
            "EVOLVE_CEGIS_IO_DIR".to_owned(),
            io_temp_dir.to_string_lossy().into_owned(),
        ));
        let sandbox = build_sandbox_for_run(&run, std::slice::from_ref(&io_temp_dir));
        let rlimits = (run.sandbox_mode != SandboxMode::TrustedHost).then(|| RlimitConfig {
            cpu_secs: Some(params.hard_timeout_secs.clamp(1, 60).saturating_add(2)),
            nofile: Some(256),
            nproc: None,
            address_space_bytes: None,
        });

        let mut cand_cmd = resolve_cegis_command(
            &run,
            CegisCommandRequest {
                candidate_id: params.candidate_id.as_deref(),
                branch_index: params.branch_index,
                target_path: params.target_path.as_deref(),
                py_bin: &py_bin,
                io_protocol,
                extra_env: &extra_env,
                label: "target",
            },
        )
        .await?;

        let seed_cid_fallback = if params.seed_candidate_id.is_none() && params.seed_path.is_none()
        {
            let mut progs = run
                .handle
                .search_archive(CandidateQuery {
                    limit: 64,
                    ..Default::default()
                })
                .await?;
            progs.sort_by_key(|p| (p.iteration_found, p.created_at));
            progs.first().map(|p| p.id.to_string())
        } else {
            None
        };
        let mut seed_cmd = resolve_cegis_command(
            &run,
            CegisCommandRequest {
                candidate_id: params
                    .seed_candidate_id
                    .as_deref()
                    .or(seed_cid_fallback.as_deref()),
                branch_index: None,
                target_path: params.seed_path.as_deref(),
                py_bin: &py_bin,
                io_protocol,
                extra_env: &extra_env,
                label: "seed",
            },
        )
        .await?;

        let argv_as_file = io_protocol == Some(ProbeIoProtocolArg::Argv)
            && (has_input_files
                || source_opens_argv_as_file(&cand_cmd.source)
                || source_opens_argv_as_file(&seed_cmd.source));
        if argv_as_file {
            cand_cmd
                .target
                .env
                .push(("EVOLVE_CEGIS_ARGV_MODE".to_owned(), "file".to_owned()));
            seed_cmd
                .target
                .env
                .push(("EVOLVE_CEGIS_ARGV_MODE".to_owned(), "file".to_owned()));
        }
        cand_cmd.target.sandbox = sandbox.clone();
        cand_cmd.target.rlimits = rlimits.clone();
        seed_cmd.target.sandbox = sandbox.clone();
        seed_cmd.target.rlimits = rlimits.clone();

        let mut test_inputs: Vec<Vec<u8>> =
            params.inputs.into_iter().map(String::into_bytes).collect();
        for raw_file in params.input_files {
            let abs = resolve_contained_source_path(&run, &raw_file, "input_files").await?;
            let bytes = fs::read(&abs).map_err(|e| {
                BackendError::InvalidInput(format!(
                    "failed reading CEGIS input file {}: {e}",
                    abs.display()
                ))
            })?;
            test_inputs.push(bytes);
        }
        if let Some(ref gen_raw) = params.generator_path {
            let gen_abs = resolve_contained_source_path(&run, gen_raw, "generator_path").await?;
            let mut gargs = vec![gen_abs.to_string_lossy().into_owned()];
            gargs.extend(params.generator_args);
            let mut gspec = ProcessSpec::new(py_bin.clone(), gargs);
            gspec.cwd = Some(run.workspace_dir.clone());
            gspec.timeout = Duration::from_secs(params.hard_timeout_secs.clamp(1, 30));
            gspec.sandbox = sandbox.clone();
            if let Some(ref rl) = rlimits {
                gspec.rlimits = rl.clone();
            }
            let gen_out = tokio::task::spawn_blocking(move || run_timed_process_blocking(&gspec))
                .await
                .map_err(|e| BackendError::Internal(format!("generator join error: {e}")))??;
            if !gen_out.succeeded() {
                return Err(BackendError::InvalidInput(format!(
                    "CEGIS generator exited non-zero (exit={:?}): {}",
                    gen_out.exit_code,
                    compact_excerpt(&String::from_utf8_lossy(&gen_out.stderr), 200)
                )));
            }
            if !gen_out.stdout.is_empty() {
                let raw_text = String::from_utf8_lossy(&gen_out.stdout);
                let trimmed = raw_text.trim();
                if trimmed.starts_with('[')
                    && let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed)
                    && !arr.is_empty()
                {
                    for item in arr {
                        if !item.is_empty() {
                            test_inputs.push(item.into_bytes());
                        }
                    }
                } else if raw_text.contains("\n---CEGIS-CASE---\n") {
                    for chunk in raw_text.split("\n---CEGIS-CASE---\n") {
                        if !chunk.trim().is_empty() {
                            test_inputs.push(chunk.as_bytes().to_vec());
                        }
                    }
                } else {
                    test_inputs.push(gen_out.stdout);
                }
            }
        }
        if test_inputs.is_empty() {
            return Err(BackendError::InvalidInput(
                "brachis_adversarial_cegis requires inputs, input_files, or a non-empty generator_path output"
                    .to_owned(),
            ));
        }

        let oracle_cfg = OracleConfig {
            hard_timeout: Duration::from_secs(params.hard_timeout_secs.clamp(1, 60)),
            anytime_mult: params.anytime_mult.max(1.0),
            ..OracleConfig::default()
        };
        let shrink_cfg = ShrinkerConfig {
            max_oracle_evals: params.max_shrink_evals.clamp(1, 512),
            preserve_exact_failure_kind: params.preserve_exact_failure_kind,
        };
        let seed_target = seed_cmd.target.clone();
        let cand_target = cand_cmd.target.clone();
        let cand_fuzz_script = cand_cmd.fuzz_script_path.clone();
        let cand_raw_script = cand_cmd.target.args.get(1).cloned().filter(|_| {
            cand_cmd.fuzz_script_path
                != Path::new(cand_cmd.target.args.first().map_or("", String::as_str))
        });

        struct CegisBatchOutcome {
            verified: usize,
            failures: usize,
            peak_regret: f64,
            first_verdict: CegisVerdict,
            shrunk: Option<CounterexampleEntry>,
            peak_back_edge_hits: Option<u64>,
        }
        let complexity_fuzz = params.complexity_fuzz;
        let py_bin_for_fuzz = py_bin.clone();
        let fuzz_sandbox = sandbox.clone();
        let fuzz_rlimits = rlimits.clone();
        let fuzz_env = cand_target.env.clone();
        let outcome =
            tokio::task::spawn_blocking(move || -> Result<CegisBatchOutcome, BackendError> {
                let verifier = DualOracleVerifier::new(oracle_cfg);
                let shrinker = CounterexampleShrinker::new(shrink_cfg);
                let mut verified = 0usize;
                let mut failures = 0usize;
                let mut peak = 0.0f64;
                let mut worst_input: Option<Vec<u8>> = None;
                let mut worst_regret = f64::NEG_INFINITY;
                let mut worst_len = usize::MAX;
                let mut first_verdict = CegisVerdict::Verified;
                let mut peak_edges: Option<u64> = None;

                for inp in &test_inputs {
                    let rep = verifier.verify(&seed_target, &cand_target, inp)?;
                    let rep_regret = if rep.complexity_regret.is_finite() {
                        rep.complexity_regret
                    } else {
                        0.0
                    };
                    if rep_regret > peak {
                        peak = rep_regret;
                    }
                    if complexity_fuzz && cand_fuzz_script.is_file() {
                        let tmp_in = std::env::temp_dir()
                            .join(format!("evolve-cegis-fuzz-{}.bin", Uuid::now_v7().simple()));
                        if fs::write(&tmp_in, inp).is_ok() {
                            let prof_args = cand_raw_script
                                .as_ref()
                                .map(|s| vec![s.clone()])
                                .unwrap_or_default();
                            let prof = brachis_core::eval::run_pep669_profile(
                                &brachis_core::eval::Pep669ProfileRequest {
                                    script_path: cand_fuzz_script.clone(),
                                    input_path: Some(tmp_in.clone()),
                                    args: prof_args,
                                    python_bin: py_bin_for_fuzz.clone(),
                                    timeout: verifier.config().hard_timeout,
                                    mode: brachis_core::eval::Pep669Mode::ComplexityCounts,
                                    max_hot_edges: 64,
                                    env: fuzz_env.clone(),
                                    sandbox: fuzz_sandbox.clone(),
                                    rlimits: fuzz_rlimits.clone(),
                                },
                            );
                            if let Err(err) = fs::remove_file(&tmp_in) {
                                tracing::debug!(error = %err, "cleanup temp cegis fuzz input");
                            }
                            if prof.supported {
                                peak_edges =
                                    Some(peak_edges.unwrap_or(0).max(prof.total_back_edge_hits));
                            }
                        }
                    }
                    if rep.is_verified() {
                        verified += 1;
                    } else if rep.is_counterexample() {
                        failures += 1;
                        let is_worse = worst_input.is_none()
                            || rep_regret > worst_regret + 1e-9
                            || ((rep_regret - worst_regret).abs() <= 1e-9 && inp.len() < worst_len);
                        if is_worse {
                            first_verdict = rep.verdict.clone();
                            worst_input = Some(inp.clone());
                            worst_regret = rep_regret;
                            worst_len = inp.len();
                        }
                    } else if failures == 0 {
                        first_verdict = rep.verdict.clone();
                    }
                }
                let shrunk = match worst_input {
                    Some(inp) => shrinker.shrink(&verifier, &seed_target, &cand_target, &inp)?,
                    None => None,
                };
                Ok(CegisBatchOutcome {
                    verified,
                    failures,
                    peak_regret: peak,
                    first_verdict,
                    shrunk,
                    peak_back_edge_hits: peak_edges,
                })
            })
            .await
            .map_err(|e| BackendError::Internal(format!("cegis join error: {e}")))??;
        let CegisBatchOutcome {
            verified: verified_count,
            failures: counterexample_count,
            peak_regret,
            first_verdict,
            shrunk: shrunk_opt,
            peak_back_edge_hits,
        } = outcome;

        let mut persisted_count = 0usize;
        let shrunk_dto = if let Some(entry) = shrunk_opt {
            let dto = CegisCounterexampleDto {
                input_sha256: entry.input_sha256.clone(),
                input_preview: compact_excerpt(&entry.input_utf8_lossy(), 200),
                verdict_kind: entry.verdict_kind.clone(),
                complexity_regret: round_dp(entry.complexity_regret, 3),
                original_len: entry.original_len,
                shrunk_len: entry.shrunk_len,
            };
            persisted_count = run.handle.persist_counterexamples(vec![entry]).await?;
            Some(dto)
        } else {
            None
        };
        let archive_size = run.handle.counterexample_archive().await.len();

        Ok(AdversarialCegisOutput {
            run_id: params.run_id,
            inputs_tested: verified_count + counterexample_count,
            verified_count,
            counterexample_count,
            verdict_kind: first_verdict.kind().to_owned(),
            verdict_detail: cegis_verdict_detail(&first_verdict),
            peak_complexity_regret: round_dp(peak_regret, 3),
            shrunk_counterexample: shrunk_dto,
            archive_size,
            persisted_count,
            peak_back_edge_hits,
        })
    }

    pub(super) async fn extract_primitives_impl(
        &self,
        params: ExtractPrimitivesParams,
    ) -> Result<ExtractPrimitivesOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::ResearchMutation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        let extra: Vec<CandidateSource> = params
            .extra_candidates
            .into_iter()
            .map(|c| CandidateSource {
                candidate_id: c.candidate_id,
                score: c.score,
                code: c.code,
                language: c.language.into_core(),
            })
            .collect();
        let bundle = run
            .handle
            .extract_primitives_and_morphisms(extra, params.problem_keywords, params.max_body_size)
            .await?;
        let max_prims = params.max_primitives.clamp(1, 64);
        let max_bps = params.max_blueprints.clamp(1, 8);
        let evaluator_digest = bundle.evaluator_digest.map(|d| EvaluatorDigestSummary {
            detected_kind: d.detected_kind.as_str().to_owned(),
            cascade_stages: d.cascade_stages,
            banned_patterns: d.banned_patterns,
            summary: d.summary,
        });
        let ranked_blueprints = bundle
            .ranked_blueprints
            .into_iter()
            .take(max_bps)
            .map(|rb| MorphismRecommendationSummary {
                kind: rb.blueprint.kind.as_str().to_owned(),
                direction_id: rb.blueprint.direction_id,
                title: rb.blueprint.title,
                score: round_dp(rb.score, 2),
                matched_triggers: rb.matched_triggers,
            })
            .collect();
        let extracted_primitives: Vec<ExtractedPrimitiveDto> = bundle
            .extracted_primitives
            .into_iter()
            .take(max_prims)
            .map(|p| ExtractedPrimitiveDto {
                id: p.id,
                name: p.name,
                language: match p.language {
                    SourceLang::Python => "python".to_owned(),
                    SourceLang::Rust => "rust".to_owned(),
                },
                arity: p.arity,
                body_sexpr: p.body_sexpr,
                occurrence_count: p.occurrence_count,
                mdl_utility: p.mdl_utility,
                verified: p.verified,
            })
            .collect();
        let persisted = bundle.total_primitives > 0;
        let diagnostics = Some(PrimitiveExtractionStatsDto {
            helpers_seen: bundle.diagnostics.helpers_seen,
            helpers_kept: bundle.diagnostics.helpers_kept,
            rejected_impure: bundle.diagnostics.rejected_impure,
            rejected_too_long: bundle.diagnostics.rejected_too_long,
            rejected_parse: bundle.diagnostics.rejected_parse,
            rejected_size_bounds: bundle.diagnostics.rejected_size_bounds,
            verified_count: bundle.diagnostics.verified_count,
            verification_rejected: bundle.diagnostics.verification_rejected,
        });
        let global_kb_cards = bundle
            .global_kb_cards
            .into_iter()
            .map(|c| MicroKernelCardDto {
                card_id: c.card_id,
                title: c.title,
                language: c.language,
                max_local_slots: c.max_local_slots,
                speedup_hint: c.speedup_hint,
                avoids_overhead: c.avoids_overhead,
                inline_invariant_spec: c.inline_invariant_spec,
            })
            .collect();
        Ok(ExtractPrimitivesOutput {
            run_id: params.run_id,
            evaluator_digest,
            ranked_blueprints,
            extracted_primitives,
            total_primitives: bundle.total_primitives,
            candidates_scanned: bundle.candidates_scanned,
            sibling_tabu: bundle.sibling_tabu,
            diagnostics,
            global_kb_cards,
            persisted,
        })
    }

    pub(super) async fn eqsat_optimize_impl(
        &self,
        params: EqSatOptimizeParams,
    ) -> Result<EqSatOptimizeOutput, BackendError> {
        Self::reject_ser(&params)?;
        let positive_vars: BTreeSet<String> = params.positive_vars.into_iter().collect();
        let mut cfg = EqSatConfig {
            target: params.target.into_core(),
            non_negative_inputs: params.non_negative_inputs,
            positive_vars,
            ..EqSatConfig::default()
        };
        if let Some(n) = params.node_limit {
            cfg.node_limit = n;
        }
        if let Some(i) = params.iter_limit {
            cfg.iter_limit = i;
        }
        if let Some(ms) = params.time_limit_ms {
            cfg.time_limit_ms = ms;
        }
        let custom_rules: Vec<CandidateRewriteRule> = params
            .custom_rules
            .into_iter()
            .map(|r| CandidateRewriteRule {
                name: r.name,
                lhs: r.lhs,
                rhs: r.rhs,
                require_positive: r.require_positive,
            })
            .collect();

        let source_path = params
            .source_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let function_name = params
            .function_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if source_path.is_some() != function_name.is_some() {
            return Err(BackendError::InvalidInput(
                "brachis_eqsat_optimize requires both source_path and function_name for aegraph optimization"
                    .to_owned(),
            ));
        }

        let mut aegraph_summary = None;
        let mut optimized_function_code = None;
        let mut estimated_peak_locals = None;
        let mut page_fault_warnings = Vec::new();
        let mut first_ae_expr_report = None;
        let mut ae_lang = AegraphLang::Python;
        let mut ae_cost_delta = 0.0;

        if let (Some(sp), Some(fn_name)) = (source_path, function_name) {
            let run_id = params
                .run_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    BackendError::InvalidInput(
                        "brachis_eqsat_optimize aegraph mode requires run_id".to_owned(),
                    )
                })?;
            let run = self.get_run(run_id).await?;
            let full = resolve_contained_source_path(&run, sp, "source_path").await?;
            let src = fs::read_to_string(&full)
                .map_err(|e| BackendError::InvalidInput(format!("failed reading {sp}: {e}")))?;
            ae_lang = if Path::new(sp)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("rs"))
            {
                AegraphLang::Rust
            } else {
                AegraphLang::Python
            };
            let (ae_rep, expr_reps) = run
                .handle
                .optimize_function_aegraph(&src, fn_name, ae_lang, Some(cfg.clone()))
                .await?;
            ae_cost_delta = ae_rep.estimated_cost_delta;
            aegraph_summary = Some(format!(
                "aegraph({fn_name}): gvn={}, licm={}, remat={}, preinits={}, extracted={}, peak_locals={}, est_delta={:+.2}",
                ae_rep.gvn_eliminated,
                ae_rep.licm_hoisted,
                ae_rep.rematerialized_count,
                ae_rep.load_fast_check_preinits,
                ae_rep.extracted_exprs.len(),
                ae_rep.estimated_peak_locals,
                ae_rep.estimated_cost_delta
            ));
            optimized_function_code = Some(ae_rep.optimized_source);
            estimated_peak_locals = Some(ae_rep.estimated_peak_locals);
            page_fault_warnings = ae_rep.page_fault_warnings;
            first_ae_expr_report = expr_reps.into_iter().next();
        }

        let optimizer = EqSatOptimizer::new(cfg);
        let report_opt = if !params.expr.trim().is_empty() {
            Some(optimizer.optimize_with_rules(&params.expr, &custom_rules)?)
        } else if let Some(rep) = first_ae_expr_report {
            if custom_rules.is_empty() {
                Some(rep)
            } else {
                Some(optimizer.optimize_with_rules(&rep.input_sexpr, &custom_rules)?)
            }
        } else if function_name.is_some() {
            None
        } else {
            return Err(BackendError::InvalidInput(
                "brachis_eqsat_optimize requires non-empty expr or both source_path and function_name"
                    .to_owned(),
            ));
        };

        if let Some(report) = report_opt {
            return Ok(EqSatOptimizeOutput {
                run_id: params.run_id,
                target: params.target,
                input_sexpr: report.input_sexpr,
                optimized_sexpr: report.optimized_sexpr,
                python_code: report.python_code,
                python_cse_code: report.python_cse_code,
                rust_code: report.rust_code,
                input_cost: round_dp(report.input_cost, 3),
                optimized_cost: round_dp(report.optimized_cost, 3),
                cost_delta: round_dp(report.cost_delta, 3),
                iterations: report.iterations,
                egraph_nodes: report.egraph_nodes,
                egraph_classes: report.egraph_classes,
                stop_reason: report.stop_reason,
                accepted_custom_rules: report.accepted_custom_rules,
                rejected_custom_rules: report
                    .rejected_custom_rules
                    .into_iter()
                    .map(|f| RuleFalsificationDto {
                        rule_name: f.rule_name,
                        bindings: f.bindings,
                        lhs_val: f.lhs_val.map(|v| v.to_string()),
                        rhs_val: f.rhs_val.map(|v| v.to_string()),
                        reason: f.reason,
                    })
                    .collect(),
                aegraph_summary,
                optimized_function_code,
                estimated_peak_locals,
                page_fault_warnings,
            });
        }

        let fn_label = function_name.unwrap_or("fn");
        let opt_src = optimized_function_code.clone().unwrap_or_default();
        let (python_code, rust_code) = match ae_lang {
            AegraphLang::Python => (opt_src, String::new()),
            AegraphLang::Rust => (String::new(), opt_src),
        };
        Ok(EqSatOptimizeOutput {
            run_id: params.run_id,
            target: params.target,
            input_sexpr: format!("(fn {fn_label})"),
            optimized_sexpr: format!("(fn {fn_label})"),
            python_code,
            python_cse_code: None,
            rust_code,
            input_cost: 0.0,
            optimized_cost: round_dp(-ae_cost_delta, 3),
            cost_delta: round_dp(ae_cost_delta, 3),
            iterations: 0,
            egraph_nodes: 0,
            egraph_classes: 0,
            stop_reason: "aegraph_no_pure_expr".to_owned(),
            accepted_custom_rules: Vec::new(),
            rejected_custom_rules: Vec::new(),
            aegraph_summary,
            optimized_function_code,
            estimated_peak_locals,
            page_fault_warnings,
        })
    }

    pub(super) async fn export_champion_impl(
        &self,
        params: ExportChampionParams,
    ) -> Result<ExportChampionOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::FactReconciliation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        let export_kind = params.export_kind.unwrap_or_default().into_core();
        let candidate_id = params
            .candidate_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let allowed_roots = vec![
            run.workspace_dir.clone(),
            self.state_dir.clone(),
            run.base_config.state_dir.clone(),
        ];
        let target_dir = params
            .target_dir
            .as_deref()
            .map(|raw| resolve_contained_dir_in_roots(&allowed_roots, Path::new(raw), "target_dir"))
            .transpose()?;
        let external_artifact_dir = params
            .external_artifact_dir
            .as_deref()
            .map(|raw| {
                resolve_contained_dir_in_roots(
                    &allowed_roots,
                    Path::new(raw),
                    "external_artifact_dir",
                )
            })
            .transpose()?;
        let out = run
            .handle
            .export_champion(ExportChampionRequest {
                target_dir,
                clean_unlisted_modules: params.clean_unlisted_modules,
                clean_extensions: params.clean_extensions,
                preserve_files: params.preserve_files,
                export_kind,
                export_mode: params
                    .export_mode
                    .unwrap_or_else(|| "verified_files".to_owned()),
                candidate_id,
                external_artifact_dir,
                required_runtime_files: params.required_runtime_files,
                require_isolated_target_dir: params.require_isolated_target_dir,
            })
            .await?;
        Ok(ExportChampionOutput {
            run_id: params.run_id,
            candidate_id: out.candidate_id.to_string(),
            target_dir: out.target_dir.to_string_lossy().into_owned(),
            files: out
                .files
                .into_iter()
                .map(|f| ExportChampionFileDto {
                    relative_path: f.relative_path,
                    bytes: f.bytes,
                    sha256: f.sha256,
                })
                .collect(),
            removed_files: out.removed_files,
            manifest_sha256: out.manifest_sha256,
            export_kind: Some(
                match out.export_kind {
                    brachis_core::governor::ExportKind::VerifiedDeployment => "verified_deployment",
                    brachis_core::governor::ExportKind::ResearchSnapshot => "research_snapshot",
                }
                .to_owned(),
            ),
            deployment_verified: Some(out.deployment_verified),
            export_receipt_id: out.export_receipt_id,
            receipt_status: out.receipt_status,
            cleanroom_spec_markdown: out.cleanroom_spec_markdown,
            cleanroom_spec_sha256: out.cleanroom_spec_sha256,
            cleanroom_zero_source_leak: out.cleanroom_zero_source_leak,
        })
    }
}
