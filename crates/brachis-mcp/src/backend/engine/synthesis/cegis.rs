//! Backend implementation for `brachis_adversarial_cegis`: in-process `runpy` stdin wrappers,
//! multi-file `MAKEFUN_INPUT_DIR` detection, dual-oracle verification, ddmin counterexample
//! shrinking, adversarial mutation hunting, and unified `run.base_config.state_dir` smoke latching.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use brachis_core::cegis::{
    AdversarialInputMutator, CegisVerdict, CommandTarget, CounterexampleEntry,
    CounterexampleShrinker, DualOracleVerifier, MutatorConfig, OracleConfig, ShrinkerConfig,
    cegis_smoke_cases_path, latch_counterexamples_jsonl,
};
use brachis_core::config::SandboxMode;
use brachis_core::eval::{ProcessSpec, RlimitConfig, run_timed_process_blocking};
use brachis_core::model::Program;
use brachis_core::storage::WriteAccessCategory;
use brachis_core::storage::sqlite::CandidateQuery;
use uuid::Uuid;

use super::{TempStageGuard, resolve_exec_canonical};
use crate::backend::BackendError;
use crate::backend::engine::probe_tpe::build_sandbox_for_run;
use crate::backend::engine::{
    EngineMcpBackend, ManagedRun, resolve_contained_path_in_root, resolve_contained_source_path,
    round_dp,
};
use crate::types::*;

struct StagedCommand {
    target: CommandTarget,
    fuzz_script_path: PathBuf,
    combined_source: String,
    stage_dir: Option<PathBuf>,
    _guard: Option<TempStageGuard>,
}

/// In-process `runpy` wrapper for `MAKEFUN_INPUT_DIR`/`MAKEFUN_OUTPUT_DIR` scripts: eliminates
/// nested Python subprocess spawn overhead (~50ms timing distortion), intercepts `os._exit` so
/// fast-exit Make.Fun solvers still flush `MAKEFUN_OUTPUT_DIR`, and isolates stdout cleanly.
const MAKEFUN_STDIN_WRAPPER: &str = r#"
import io, os, runpy, sys, tempfile
class _BrachisOsExit(BaseException):
    def __init__(self, code=0):
        self.code = code
script = sys.argv[1]
data = sys.stdin.buffer.read()
base_dir = os.environ.get("EVOLVE_CEGIS_IO_DIR") or None
real_stdout = sys.stdout
real_stdout_buf = sys.stdout.buffer
_real_os_exit = os._exit
def _intercepted_os_exit(code=0):
    raise _BrachisOsExit(code)
with tempfile.TemporaryDirectory(dir=base_dir) as td:
    in_d = os.path.join(td, "in")
    out_d = os.path.join(td, "out")
    os.makedirs(in_d, exist_ok=True)
    os.makedirs(out_d, exist_ok=True)
    with open(os.path.join(in_d, "case_0.in"), "wb") as f:
        f.write(data)
    os.environ["MAKEFUN_INPUT_DIR"] = in_d
    os.environ["MAKEFUN_OUTPUT_DIR"] = out_d
    script_abs = os.path.abspath(script)
    script_dir = os.path.dirname(script_abs)
    if script_dir and script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    ws_dir = os.environ.get("BRACHIS_CEGIS_WORKSPACE_DIR")
    if ws_dir and ws_dir not in sys.path:
        sys.path.insert(0, ws_dir)
    if script_dir:
        os.chdir(script_dir)
    sys.argv = [script_abs]
    cap_buf = io.BytesIO()
    cap = io.TextIOWrapper(cap_buf, encoding="utf-8", errors="replace", write_through=True)
    sys.stdout = cap
    os._exit = _intercepted_os_exit
    exit_code = 0
    try:
        runpy.run_path(script_abs, run_name="__main__")
    except (_BrachisOsExit, SystemExit) as exc:
        if exc.code is None or exc.code == 0:
            exit_code = 0
        elif isinstance(exc.code, int):
            exit_code = exc.code
        else:
            sys.stderr.write(f"{exc.code}\n")
            exit_code = 1
    finally:
        os._exit = _real_os_exit
        sys.stdout = real_stdout
    if exit_code != 0:
        sys.exit(exit_code)
    outs = sorted(f for f in os.listdir(out_d) if os.path.isfile(os.path.join(out_d, f)))
    if outs:
        with open(os.path.join(out_d, outs[0]), "rb") as f:
            real_stdout_buf.write(f.read())
        real_stdout_buf.flush()
    else:
        cap.flush()
        captured = cap_buf.getvalue()
        if captured:
            real_stdout_buf.write(captured)
            real_stdout_buf.flush()
"#;

const MAKEFUN_INPROC_FUZZ_WRAPPER: &str = r#"
import os, runpy, sys, tempfile
class _BrachisOsExit(BaseException):
    def __init__(self, code=0):
        self.code = code
script = sys.argv[1]
data = sys.stdin.buffer.read()
base_dir = os.environ.get("EVOLVE_CEGIS_IO_DIR") or None
_real_os_exit = os._exit
def _intercepted_os_exit(code=0):
    raise _BrachisOsExit(code)
with tempfile.TemporaryDirectory(dir=base_dir) as td:
    in_d = os.path.join(td, "in")
    out_d = os.path.join(td, "out")
    os.makedirs(in_d, exist_ok=True)
    os.makedirs(out_d, exist_ok=True)
    with open(os.path.join(in_d, "case_0.in"), "wb") as f:
        f.write(data)
    os.environ["MAKEFUN_INPUT_DIR"] = in_d
    os.environ["MAKEFUN_OUTPUT_DIR"] = out_d
    script_abs = os.path.abspath(script)
    script_dir = os.path.dirname(script_abs)
    if script_dir and script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    ws_dir = os.environ.get("BRACHIS_CEGIS_WORKSPACE_DIR")
    if ws_dir and ws_dir not in sys.path:
        sys.path.insert(0, ws_dir)
    if script_dir:
        os.chdir(script_dir)
    sys.argv = [script_abs]
    os._exit = _intercepted_os_exit
    exit_code = 0
    try:
        runpy.run_path(script_abs, run_name="__main__")
    except (_BrachisOsExit, SystemExit) as exc:
        if exc.code is None or exc.code == 0:
            exit_code = 0
        elif isinstance(exc.code, int):
            exit_code = exc.code
        else:
            sys.stderr.write(f"{exc.code}\n")
            exit_code = 1
    finally:
        os._exit = _real_os_exit
    if exit_code != 0:
        sys.exit(exit_code)
"#;

/// In-process `runpy` wrapper for positional-argv Python scripts (no nested subprocess spawn).
const ARGV_STDIN_WRAPPER: &str = r#"
import os, runpy, sys, tempfile
class _BrachisOsExit(BaseException):
    def __init__(self, code=0):
        self.code = code
script = sys.argv[1]
data = sys.stdin.buffer.read()
script_abs = os.path.abspath(script)
script_dir = os.path.dirname(script_abs)
if script_dir and script_dir not in sys.path:
    sys.path.insert(0, script_dir)
ws_dir = os.environ.get("BRACHIS_CEGIS_WORKSPACE_DIR")
if ws_dir and ws_dir not in sys.path:
    sys.path.insert(0, ws_dir)
if script_dir:
    os.chdir(script_dir)
_real_os_exit = os._exit
def _intercepted_os_exit(code=0):
    raise _BrachisOsExit(code)
def _run(argv):
    sys.argv = argv
    os._exit = _intercepted_os_exit
    exit_code = 0
    try:
        runpy.run_path(script_abs, run_name="__main__")
    except (_BrachisOsExit, SystemExit) as exc:
        if exc.code is None or exc.code == 0:
            exit_code = 0
        elif isinstance(exc.code, int):
            exit_code = exc.code
        else:
            sys.stderr.write(f"{exc.code}\n")
            exit_code = 1
    finally:
        os._exit = _real_os_exit
        sys.stdout.flush()
    if exit_code != 0:
        sys.exit(exit_code)
if os.environ.get("EVOLVE_CEGIS_ARGV_MODE") == "file":
    base_dir = os.environ.get("EVOLVE_CEGIS_IO_DIR") or None
    with tempfile.TemporaryDirectory(dir=base_dir) as td:
        inp = os.path.join(td, "case_0.in")
        with open(inp, "wb") as f:
            f.write(data)
        _run([script_abs, inp])
else:
    arg = data.decode("utf-8", "surrogateescape")
    _run([script_abs, arg])
"#;

const ARGV_INPROC_FUZZ_WRAPPER: &str = ARGV_STDIN_WRAPPER;

/// Returns `true` when Python source reads `sys.argv` as a filesystem path.
fn source_opens_argv_as_file(source: &str) -> bool {
    source.contains("fileinput")
        || (source.contains("sys.argv")
            && ["open(", "Path(", "os.open(", "os.stat("]
                .iter()
                .any(|pat| source.contains(pat)))
}

fn source_uses_makefun_dirs(source: &str) -> bool {
    source.contains("MAKEFUN_INPUT_DIR") || source.contains("MAKEFUN_OUTPUT_DIR")
}

/// Scans candidate directory (and explicit `candidate_paths`) so multi-file projects declaring
/// `MAKEFUN_INPUT_DIR` in a helper module are accurately detected.
fn collect_multifile_source_text(run: &ManagedRun, root: &Path, entry_script: &Path) -> String {
    let mut combined = fs::read_to_string(entry_script).unwrap_or_default();
    let mut scanned = std::collections::BTreeSet::new();
    if let Ok(canon) = fs::canonicalize(entry_script) {
        scanned.insert(canon);
    }
    let mut extra_paths: Vec<PathBuf> = Vec::new();
    for raw in &run.base_config.candidate_paths {
        let p = Path::new(raw);
        let rel = p.strip_prefix(&run.workspace_dir).unwrap_or(p);
        let cand = root.join(rel);
        if cand.is_file() {
            extra_paths.push(cand);
        }
    }
    if let Some(parent) = entry_script.parent()
        && let Ok(entries) = fs::read_dir(parent)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension().and_then(|e| e.to_str()) == Some("py")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_none_or(|name| !is_auxiliary_py_script(name))
            {
                extra_paths.push(p);
            }
        }
    }
    extra_paths.sort();
    for p in extra_paths.into_iter().take(24) {
        let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if scanned.insert(canon)
            && let Ok(text) = fs::read_to_string(&p)
        {
            combined.push('\n');
            combined.push_str(&text);
        }
    }
    combined
}

fn write_wrapper_script(dir: &Path, name: &str, body: &str) -> Result<PathBuf, BackendError> {
    let path = dir.join(name);
    fs::write(&path, body)
        .map_err(|e| BackendError::Internal(format!("failed writing CEGIS wrapper {name}: {e}")))?;
    Ok(path)
}

fn build_pythonpath_env(
    script_dir: &Path,
    workspace_dir: &Path,
    extra_env: &[(String, String)],
) -> String {
    let sep = if cfg!(windows) { ";" } else { ":" };
    let mut entries: Vec<String> = vec![
        script_dir.to_string_lossy().into_owned(),
        workspace_dir.to_string_lossy().into_owned(),
    ];
    if let Some((_, existing)) = extra_env.iter().find(|(k, _)| k == "PYTHONPATH")
        && !existing.is_empty()
    {
        entries.push(existing.clone());
    } else if let Ok(existing) = std::env::var("PYTHONPATH")
        && !existing.is_empty()
    {
        entries.push(existing);
    }
    entries.join(sep)
}

struct StagedPythonCommandRequest<'a> {
    py_bin: &'a str,
    script: &'a Path,
    cwd: &'a Path,
    workspace_dir: &'a Path,
    combined_source: &'a str,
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
        workspace_dir,
        combined_source,
        io_protocol,
        extra_env,
        wrap_dir,
        label,
    } = req;
    let use_makefun = io_protocol == Some(ProbeIoProtocolArg::MakefunDir)
        || (io_protocol.is_none() && source_uses_makefun_dirs(combined_source));
    let use_argv = !use_makefun && io_protocol == Some(ProbeIoProtocolArg::Argv);

    let (target_args, fuzz_script_path, stage_dir, guard) = if use_makefun || use_argv {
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
            Some(dir.clone()),
            Some(TempStageGuard(dir)),
        )
    } else {
        let sd = wrap_dir.clone();
        (
            vec![script.to_string_lossy().into_owned()],
            script.to_path_buf(),
            sd,
            wrap_dir.map(TempStageGuard),
        )
    };
    let mut target = CommandTarget::new(py_bin, target_args);
    target.cwd = Some(cwd.to_path_buf());
    let script_dir = script.parent().unwrap_or(cwd);
    let mut env: Vec<(String, String)> = extra_env
        .iter()
        .filter(|(k, _)| k != "PYTHONPATH" && k != "BRACHIS_CEGIS_WORKSPACE_DIR")
        .cloned()
        .collect();
    env.push((
        "PYTHONPATH".to_owned(),
        build_pythonpath_env(script_dir, workspace_dir, extra_env),
    ));
    env.push((
        "BRACHIS_CEGIS_WORKSPACE_DIR".to_owned(),
        workspace_dir.to_string_lossy().into_owned(),
    ));
    target.env = env;
    Ok(StagedCommand {
        target,
        fuzz_script_path,
        combined_source: combined_source.to_owned(),
        stage_dir,
        _guard: guard,
    })
}

fn stage_program_script(
    program: &Program,
    workspace_dir: &Path,
    py_bin: &str,
    io_protocol: Option<ProbeIoProtocolArg>,
    extra_env: &[(String, String)],
    label: &str,
) -> Result<StagedCommand, BackendError> {
    let dir =
        std::env::temp_dir().join(format!("evolve-cegis-{label}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir)
        .map_err(|e| BackendError::Internal(format!("failed creating CEGIS stage dir: {e}")))?;
    let mut combined_source = String::new();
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
            combined_source.push_str(content);
            combined_source.push('\n');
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
        combined_source.push_str(&program.code);
        safe
    };
    let abs = dir.join(&entry_rel);
    build_staged_python_command(StagedPythonCommandRequest {
        py_bin,
        script: &abs,
        cwd: &dir,
        workspace_dir,
        combined_source: &combined_source,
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
        return stage_program_script(
            &prog,
            &run.workspace_dir,
            py_bin,
            io_protocol,
            extra_env,
            label,
        );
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
        let combined_source = collect_multifile_source_text(run, &wt, &script);
        return build_staged_python_command(StagedPythonCommandRequest {
            py_bin,
            script: &script,
            cwd: &wt,
            workspace_dir: &run.workspace_dir,
            combined_source: &combined_source,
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
    let combined_source = collect_multifile_source_text(run, &run.workspace_dir, &script);
    build_staged_python_command(StagedPythonCommandRequest {
        py_bin,
        script: &script,
        cwd: &script_cwd,
        workspace_dir: &run.workspace_dir,
        combined_source: &combined_source,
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
    pub(in crate::backend::engine) async fn adversarial_cegis_impl(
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
        crate::backend::engine::validate_user_env_vars(&params.env, "brachis_adversarial_cegis")?;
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

        let (seed_cid_fallback, reference_target_kind) =
            if params.seed_candidate_id.is_none() && params.seed_path.is_none() {
                let status = run.handle.status().await?;
                let champ = status
                    .best_candidate_id
                    .map(|id| id.to_string())
                    .filter(|cid| params.candidate_id.as_deref() != Some(cid.as_str()));
                if let Some(champ_id) = champ {
                    (Some(champ_id), Some("incumbent_champion".to_owned()))
                } else {
                    let mut progs = run
                        .handle
                        .search_archive(CandidateQuery {
                            limit: 64,
                            ..Default::default()
                        })
                        .await?;
                    let distinct_best = progs
                        .iter()
                        .filter(|p| {
                            p.is_accepted()
                                && params.candidate_id.as_deref() != Some(p.id.to_string().as_str())
                        })
                        .max_by(|a, b| {
                            let sa = a
                                .eval_report
                                .as_ref()
                                .and_then(|r| r.primary_score)
                                .unwrap_or(f64::NEG_INFINITY);
                            let sb = b
                                .eval_report
                                .as_ref()
                                .and_then(|r| r.primary_score)
                                .unwrap_or(f64::NEG_INFINITY);
                            sa.total_cmp(&sb)
                        })
                        .map(|p| p.id.to_string());
                    if let Some(best_id) = distinct_best {
                        (Some(best_id), Some("best_accepted_distinct".to_owned()))
                    } else {
                        progs.sort_by_key(|p| (p.iteration_found, p.created_at));
                        (
                            progs.first().map(|p| p.id.to_string()),
                            Some("oldest_seed".to_owned()),
                        )
                    }
                }
            } else {
                (None, Some("explicit".to_owned()))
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

        let mut sandbox_writable = vec![io_temp_dir.clone()];
        if let Some(ref d) = cand_cmd.stage_dir {
            sandbox_writable.push(d.clone());
        }
        if let Some(ref d) = seed_cmd.stage_dir {
            sandbox_writable.push(d.clone());
        }
        let sandbox = build_sandbox_for_run(&run, &sandbox_writable);

        let argv_as_file = io_protocol == Some(ProbeIoProtocolArg::Argv)
            && (has_input_files
                || source_opens_argv_as_file(&cand_cmd.combined_source)
                || source_opens_argv_as_file(&seed_cmd.combined_source));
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
            tolerance_mode: params.tolerance_mode.into_core(),
            float_rtol: params
                .float_rtol
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(1e-6),
            ..OracleConfig::default()
        };
        let enable_mutation_hunt =
            params.enable_mutation_hunt || params.max_mutation_evals.is_some_and(|n| n > 0);
        let max_mutation_evals = params.max_mutation_evals.unwrap_or(32).clamp(1, 49);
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
            regret_violations: usize,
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
                let mut regret_violations = 0usize;
                let mut peak = 0.0f64;
                let mut worst_input: Option<Vec<u8>> = None;
                let mut worst_regret = f64::NEG_INFINITY;
                let mut worst_len = usize::MAX;
                let mut first_verdict = CegisVerdict::Verified;
                let mut peak_edges: Option<u64> = None;
                let mut regret_entry: Option<CounterexampleEntry> = None;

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
                if enable_mutation_hunt {
                    let mutator = AdversarialInputMutator::new(MutatorConfig {
                        max_evals: max_mutation_evals,
                        ..MutatorConfig::default()
                    });
                    let hunt = mutator.hunt(&verifier, &seed_target, &cand_target, &test_inputs)?;
                    failures += hunt.correctness_failures;
                    regret_violations += hunt.regret_violations;
                    verified += hunt.evals_used.saturating_sub(hunt.correctness_failures);
                    if hunt.peak_regret > peak {
                        peak = hunt.peak_regret;
                    }
                    if worst_input.is_none()
                        && let Some(wi) = hunt.worst_correctness_input
                    {
                        worst_input = Some(wi);
                        if let Some(wv) = hunt.worst_correctness_verdict {
                            first_verdict = wv;
                        }
                    }
                    regret_entry = hunt.worst_regret_entry;
                }
                let shrunk = match worst_input {
                    Some(inp) => shrinker.shrink(&verifier, &seed_target, &cand_target, &inp)?,
                    None => regret_entry,
                };
                Ok(CegisBatchOutcome {
                    verified,
                    failures,
                    regret_violations,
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
            regret_violations,
            peak_regret,
            first_verdict,
            shrunk: shrunk_opt,
            peak_back_edge_hits,
        } = outcome;

        let mut persisted_count = 0usize;
        let mut latched_cases_path = None;
        let shrunk_dto = if let Some(entry) = shrunk_opt {
            let dto = CegisCounterexampleDto {
                input_sha256: entry.input_sha256.clone(),
                input_preview: compact_excerpt(&entry.input_utf8_lossy(), 200),
                verdict_kind: entry.verdict_kind.clone(),
                complexity_regret: round_dp(entry.complexity_regret, 3),
                original_len: entry.original_len,
                shrunk_len: entry.shrunk_len,
            };
            // Unify latch path with `eval_plan.rs` (`run.base_config.state_dir`).
            let latch_path = cegis_smoke_cases_path(&run.base_config.state_dir, &params.run_id);
            if let Err(err) = latch_counterexamples_jsonl(&latch_path, std::slice::from_ref(&entry))
            {
                tracing::warn!(
                    error = %err,
                    path = %latch_path.display(),
                    "failed latching CEGIS smoke case JSONL"
                );
            } else {
                latched_cases_path = Some(latch_path.to_string_lossy().into_owned());
            }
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
            regret_violations,
            latched_cases_path,
            reference_target_kind,
        })
    }
}
