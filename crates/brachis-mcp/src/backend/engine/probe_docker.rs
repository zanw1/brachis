//! Docker-native 4-phase compile/load decomposition (`brachis_probe(mode="decompose")`)
//! and in-container `RUSAGE_CHILDREN` + `ru_minflt` + `null_entry` interleaved ABBA
//! benchmarking (`brachis_probe(mode="ab_bench")`).

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use brachis_core::eval::{
    GlobalBenchmarkLease, IsolationConfig, docker_resource_args, mann_whitney_u, paired_ttest,
    probe_docker_cpuset_support, resolve_lock_path, wait_for_host_load, welch_ttest,
    wilcoxon_signed_rank,
};
use serde::Deserialize;
use uuid::Uuid;

use super::round_dp;
use crate::backend::BackendError;
use crate::types::*;

/// Inputs for running 4-phase Python decomposition inside a Docker container.
pub(super) struct DockerDecomposeRequest {
    pub(super) image: String,
    pub(super) platform: Option<String>,
    pub(super) script: PathBuf,
    pub(super) script_root: PathBuf,
    pub(super) input_file: Option<PathBuf>,
    pub(super) input_dir: Option<PathBuf>,
    pub(super) makefun_mode: bool,
    pub(super) env: Vec<(String, String)>,
    pub(super) py_bin: String,
    pub(super) repeats: usize,
    pub(super) timeout: Duration,
}

/// Inputs for running same-container interleaved ABBA benchmarking with child CPU & fault stats.
pub(super) struct DockerAbRequest {
    pub(super) image: String,
    pub(super) platforms: Vec<String>,
    pub(super) target: PathBuf,
    pub(super) target_root: PathBuf,
    pub(super) compare: PathBuf,
    pub(super) compare_root: PathBuf,
    pub(super) input_file: Option<PathBuf>,
    pub(super) input_dir: Option<PathBuf>,
    pub(super) makefun_mode: bool,
    pub(super) env: Vec<(String, String)>,
    pub(super) py_bin: String,
    pub(super) warmup: usize,
    pub(super) repeats: usize,
    pub(super) null_repeats: usize,
    pub(super) alpha: f64,
    pub(super) timeout: Duration,
}

const DOCKER_DECOMPOSE_DRIVER: &str = r#"
import ast, json, os, resource, statistics, subprocess, sys, tempfile
cfg = json.loads(sys.argv[1])
script = cfg["script"]
py_bin = cfg["py_bin"]
repeats = max(1, int(cfg["repeats"]))
timeout = max(1.0, float(cfg["timeout_secs"]))
makefun = bool(cfg["makefun"])
input_arg = cfg.get("input_arg")

def measure_cmd(cmd, cwd, env):
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout)
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_ms = max(0.0, ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) * 1000.0)
    minflt = max(0, int(ru1.ru_minflt - ru0.ru_minflt))
    return proc.returncode == 0, cpu_ms, minflt, proc.stderr.decode("utf-8", errors="replace")[:200]

src = open(script, "r", encoding="utf-8", errors="replace").read()
import_lines = []
try:
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seg = ast.get_source_segment(src, node)
            if seg:
                import_lines.append(seg)
except Exception:
    for ln in src.splitlines():
        st = ln.strip()
        if st.startswith("import ") or st.startswith("from "):
            import_lines.append(st)
imports_code = "\n".join(import_lines) if import_lines else "pass"
compile_code = f"import py_compile; compile(open({script!r}, 'rb').read(), {script!r}, 'exec')"

cwd = os.path.dirname(os.path.abspath(script)) or "/evo/target"
env = os.environ.copy()
if makefun:
    out_d = tempfile.mkdtemp(prefix="mf_dec_", dir="/tmp")
    env["MAKEFUN_INPUT_DIR"] = "/input"
    env["MAKEFUN_OUTPUT_DIR"] = out_d

def run_phase(cmd):
    samples, faults = [], []
    ok_all = True
    err_msg = ""
    for _ in range(repeats):
        ok, ms, flt, err = measure_cmd(cmd, cwd, env)
        if not ok:
            ok_all = False
            err_msg = err
        samples.append(ms)
        faults.append(flt)
    return ok_all, statistics.median(samples), int(statistics.median(faults)), err_msg

_, null_ms, null_flt, _ = run_phase([py_bin, "-c", "pass"])
_, imp_ms, imp_flt, _ = run_phase([py_bin, "-c", imports_code])
_, comp_ms, comp_flt, _ = run_phase([py_bin, "-c", compile_code])
full_cmd = [py_bin, script] + ([input_arg] if (not makefun and input_arg) else [])
full_ok, full_ms, full_flt, full_err = run_phase(full_cmd)

imp_net = max(0.0, imp_ms - null_ms)
comp_net = max(0.0, comp_ms - null_ms)
full_net = max(0.0, full_ms - null_ms)
imports_delta = max(0.0, imp_net)
compile_delta = max(0.0, comp_net - imports_delta)
solve_net = max(0.0, full_net - comp_net)
tax_pct = (100.0 * comp_net / full_net) if full_net > 1e-6 else 0.0
notes = [f"docker in-container RUSAGE_CHILDREN (minflt: null={null_flt}, compile={comp_flt}, full={full_flt})"]
if not full_ok:
    notes.append(f"full_solve failed: {full_err}")
print(json.dumps({
    "null_entry_ms": null_ms,
    "imports_only_ms": imp_net,
    "compile_load_ms": comp_net,
    "full_solve_ms": full_net,
    "imports_delta_ms": imports_delta,
    "compile_delta_ms": compile_delta,
    "solve_net_ms": solve_net,
    "compile_tax_pct": min(100.0, max(0.0, tax_pct)),
    "valid": full_ok,
    "notes": notes,
}))
"#;

const DOCKER_AB_DRIVER: &str = r#"
import hashlib, json, os, resource, shutil, statistics, subprocess, sys, tempfile
cfg = json.loads(sys.argv[1])
py_bin = cfg["py_bin"]
t_script = cfg["target"]
c_script = cfg["compare"]
warmup = int(cfg["warmup"])
repeats = max(2, int(cfg["repeats"]))
null_repeats = max(0, int(cfg["null_repeats"]))
timeout = max(1.0, float(cfg["timeout_secs"]))
makefun = bool(cfg["makefun"])
input_arg = cfg.get("input_arg")

def hash_dir(d):
    h = hashlib.sha256()
    if not os.path.isdir(d):
        return h.hexdigest()
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            h.update(name.encode("utf-8"))
            h.update(open(p, "rb").read())
    return h.hexdigest()

def run_once(cmd, cwd, out_dir):
    env = os.environ.copy()
    if makefun and out_dir:
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir, exist_ok=True)
        env["MAKEFUN_INPUT_DIR"] = "/input"
        env["MAKEFUN_OUTPUT_DIR"] = out_dir
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[:200]
        raise RuntimeError(f"script {cmd} exited {proc.returncode}: {err}")
    cpu_ms = max(0.0, ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) * 1000.0)
    minflt = max(0, int(ru1.ru_minflt - ru0.ru_minflt))
    sig = hash_dir(out_dir) if (makefun and out_dir) else hashlib.sha256(proc.stdout).hexdigest()
    return cpu_ms, minflt, sig

null_ms = 0.0
if null_repeats > 0:
    ns = [run_once([py_bin, "-c", "pass"], "/tmp", None)[0] for _ in range(null_repeats)]
    null_ms = statistics.median(ns)

t_cwd = os.path.dirname(os.path.abspath(t_script)) or "/evo/target"
c_cwd = os.path.dirname(os.path.abspath(c_script)) or "/evo/compare"
t_cmd = [py_bin, t_script] + ([input_arg] if (not makefun and input_arg) else [])
c_cmd = [py_bin, c_script] + ([input_arg] if (not makefun and input_arg) else [])
t_out = "/tmp/evolve_ab_t" if makefun else None
c_out = "/tmp/evolve_ab_c" if makefun else None

for _ in range(warmup):
    run_once(t_cmd, t_cwd, t_out)
    run_once(c_cmd, c_cwd, c_out)

t_net, c_net, t_raw, c_raw, t_flt, c_flt = [], [], [], [], [], []
parity_ok = True
for r in range(repeats):
    if r % 2 == 0:
        tm, tf, ts = run_once(t_cmd, t_cwd, t_out)
        cm, cf, cs = run_once(c_cmd, c_cwd, c_out)
    else:
        cm, cf, cs = run_once(c_cmd, c_cwd, c_out)
        tm, tf, ts = run_once(t_cmd, t_cwd, t_out)
    if ts != cs:
        parity_ok = False
    t_raw.append(tm); c_raw.append(cm)
    t_net.append(max(0.0, tm - null_ms)); c_net.append(max(0.0, cm - null_ms))
    t_flt.append(tf); c_flt.append(cf)

print(json.dumps({
    "null_entry_ms": null_ms,
    "target_samples_ms": t_net,
    "compare_samples_ms": c_net,
    "target_raw_ms": t_raw,
    "compare_raw_ms": c_raw,
    "target_minflt_med": int(statistics.median(t_flt)),
    "compare_minflt_med": int(statistics.median(c_flt)),
    "output_parity_ok": parity_ok,
}))
"#;

#[derive(Deserialize)]
struct DockerDecomposeJson {
    null_entry_ms: f64,
    imports_only_ms: f64,
    compile_load_ms: f64,
    full_solve_ms: f64,
    imports_delta_ms: f64,
    compile_delta_ms: f64,
    solve_net_ms: f64,
    compile_tax_pct: f64,
    valid: bool,
    #[serde(default)]
    notes: Vec<String>,
}

#[derive(Deserialize)]
struct DockerAbJson {
    null_entry_ms: f64,
    target_samples_ms: Vec<f64>,
    compare_samples_ms: Vec<f64>,
    target_raw_ms: Vec<f64>,
    compare_raw_ms: Vec<f64>,
    target_minflt_med: i64,
    compare_minflt_med: i64,
    output_parity_ok: bool,
}

fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

/// Rejects empty, option-like (`-`-prefixed), whitespace-containing, or NUL-containing Docker CLI arguments.
pub(super) fn validate_docker_arg(value: &str, label: &str) -> Result<(), BackendError> {
    if value.is_empty()
        || value.starts_with('-')
        || value.chars().any(|c| c.is_ascii_whitespace() || c == '\0')
    {
        return Err(BackendError::InvalidInput(format!(
            "invalid docker {label} argument {value:?}: must be non-empty, not start with '-', and contain no whitespace or NUL bytes"
        )));
    }
    Ok(())
}

/// Spawns `docker` with piped stdout/stderr drained on background threads and enforces `timeout`,
/// killing the child process and force-removing `cname` if the deadline elapses.
fn run_docker_with_timeout(
    args: &[String],
    cname: &str,
    timeout: Duration,
    label: &str,
) -> Result<Output, BackendError> {
    let mut child = Command::new("docker")
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            BackendError::Internal(format!("failed spawning docker {label} container: {e}"))
        })?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut out) = stdout_pipe
            && let Err(err) = out.read_to_end(&mut buf)
        {
            tracing::warn!(error = %err, "failed reading docker stdout pipe");
        }
        buf
    });
    let stderr_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut err_r) = stderr_pipe
            && let Err(err) = err_r.read_to_end(&mut buf)
        {
            tracing::warn!(error = %err, "failed reading docker stderr pipe");
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    if let Err(err) = child.kill() {
                        tracing::warn!(container = cname, error = %err, "failed killing timed-out docker CLI process");
                    }
                    if let Err(err) = child.wait() {
                        tracing::warn!(container = cname, error = %err, "failed reaping timed-out docker CLI process");
                    }
                    match Command::new("docker").args(["rm", "-f", cname]).output() {
                        Ok(rm_out) if !rm_out.status.success() => {
                            tracing::warn!(
                                container = cname,
                                code = ?rm_out.status.code(),
                                stderr = %compact_excerpt(&String::from_utf8_lossy(&rm_out.stderr), 160),
                                "docker rm -f returned non-zero after timeout"
                            );
                        }
                        Err(err) => {
                            tracing::warn!(container = cname, error = %err, "failed invoking docker rm -f after timeout");
                        }
                        Ok(_) => {}
                    }
                    if stdout_thread.join().is_err() {
                        tracing::warn!(
                            container = cname,
                            "docker stdout drain thread panicked after timeout"
                        );
                    }
                    if stderr_thread.join().is_err() {
                        tracing::warn!(
                            container = cname,
                            "docker stderr drain thread panicked after timeout"
                        );
                    }
                    return Err(BackendError::Internal(format!(
                        "docker {label} timed out after {:.1}s (container {cname} terminated)",
                        timeout.as_secs_f64()
                    )));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(err) => {
                return Err(BackendError::Internal(format!(
                    "failed polling docker {label} container: {err}"
                )));
            }
        }
    };
    let stdout = stdout_thread.join().unwrap_or_else(|_| {
        tracing::warn!(container = cname, "docker stdout drain thread panicked");
        Vec::new()
    });
    let stderr = stderr_thread.join().unwrap_or_else(|_| {
        tracing::warn!(container = cname, "docker stderr drain thread panicked");
        Vec::new()
    });
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// Runs 4-phase compile/load/solve decomposition inside a single ephemeral Docker container.
pub(super) fn run_docker_decompose(
    req: &DockerDecomposeRequest,
    iso_cfg: &IsolationConfig,
) -> Result<DecomposeReportDto, BackendError> {
    validate_docker_arg(&req.image, "image")?;
    if let Some(ref plat) = req.platform {
        validate_docker_arg(plat, "platform")?;
    }
    let _lease = GlobalBenchmarkLease::acquire(
        &resolve_lock_path(iso_cfg),
        Duration::from_secs(iso_cfg.max_load_wait_secs.max(10)),
    )
    .map_err(|e| BackendError::Internal(format!("benchmark lease error: {e}")))?;
    let _load = wait_for_host_load(iso_cfg);
    let cname = format!("evolve-dec-{}", Uuid::now_v7().simple());
    let mut args = vec![
        "run".to_owned(),
        "--rm".to_owned(),
        "--init".to_owned(),
        "--network=none".to_owned(),
        "--cap-drop=ALL".to_owned(),
        "--security-opt=no-new-privileges:true".to_owned(),
        "--read-only".to_owned(),
        "--tmpfs".to_owned(),
        "/tmp:rw,nosuid,nodev,noexec,size=256m".to_owned(),
        "--name".to_owned(),
        cname.clone(),
    ];
    let cpuset_ok = iso_cfg.cpuset_cpus.is_some() && probe_docker_cpuset_support();
    args.extend(docker_resource_args(
        iso_cfg.docker_cpus,
        iso_cfg.docker_memory_mb,
        Some(iso_cfg.docker_pids_limit),
        iso_cfg.cpuset_cpus.as_deref(),
        cpuset_ok,
    ));
    if let Some(ref plat) = req.platform {
        args.push("--platform".to_owned());
        args.push(plat.clone());
    }
    args.extend([
        "-v".to_owned(),
        format!("{}:/evo/target:ro", req.script_root.display()),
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
    let rel = req
        .script
        .strip_prefix(&req.script_root)
        .unwrap_or(&req.script)
        .to_string_lossy()
        .into_owned();
    let input_arg = req.input_file.as_ref().and_then(|f| {
        let name = f.file_name()?.to_str()?;
        Some(format!("/input/{name}"))
    });
    let payload = serde_json::json!({
        "script": format!("/evo/target/{rel}"),
        "py_bin": req.py_bin,
        "repeats": req.repeats,
        "timeout_secs": req.timeout.as_secs().max(1),
        "makefun": req.makefun_mode,
        "input_arg": input_arg,
    })
    .to_string();
    args.push(req.image.clone());
    args.extend([
        req.py_bin.clone(),
        "-c".to_owned(),
        DOCKER_DECOMPOSE_DRIVER.to_owned(),
        payload,
    ]);

    let host_timeout = req
        .timeout
        .saturating_mul(req.repeats as u32 + 2)
        .saturating_add(Duration::from_secs(15));
    let out = run_docker_with_timeout(&args, &cname, host_timeout, "decompose")?;
    if !out.status.success() {
        return Err(BackendError::InvalidInput(format!(
            "docker decompose failed (exit={:?}): {}",
            out.status.code(),
            compact_excerpt(&String::from_utf8_lossy(&out.stderr), 240)
        )));
    }
    let parsed: DockerDecomposeJson = serde_json::from_slice(&out.stdout).map_err(|e| {
        BackendError::Internal(format!(
            "invalid JSON from docker decompose driver: {e}; stdout={}",
            compact_excerpt(&String::from_utf8_lossy(&out.stdout), 200)
        ))
    })?;
    Ok(DecomposeReportDto {
        null_entry_ms: round_dp(parsed.null_entry_ms, 3),
        imports_only_ms: round_dp(parsed.imports_only_ms, 3),
        compile_load_ms: round_dp(parsed.compile_load_ms, 3),
        full_solve_ms: round_dp(parsed.full_solve_ms, 3),
        imports_delta_ms: round_dp(parsed.imports_delta_ms, 3),
        compile_delta_ms: round_dp(parsed.compile_delta_ms, 3),
        solve_net_ms: round_dp(parsed.solve_net_ms, 3),
        compile_tax_pct: round_dp(parsed.compile_tax_pct, 1),
        valid: parsed.valid,
        notes: parsed.notes,
    })
}

/// Runs interleaved ABBA benchmarking inside a single container using child `RUSAGE_CHILDREN`
/// CPU timing, `ru_minflt` tracking, `null_entry` subtraction, and paired statistical tests.
pub(super) fn run_docker_ab_on_platform(
    req: &DockerAbRequest,
    platform: Option<&str>,
    iso_cfg: &IsolationConfig,
) -> Result<(PlatformAbResult, AbBenchStats), BackendError> {
    validate_docker_arg(&req.image, "image")?;
    if let Some(plat) = platform {
        validate_docker_arg(plat, "platform")?;
    }
    let _lease = GlobalBenchmarkLease::acquire(
        &resolve_lock_path(iso_cfg),
        Duration::from_secs(iso_cfg.max_load_wait_secs.max(10)),
    )
    .map_err(|e| BackendError::Internal(format!("benchmark lease error: {e}")))?;
    let _load = wait_for_host_load(iso_cfg);
    let cname = format!("evolve-probe-{}", Uuid::now_v7().simple());
    let mut args = vec![
        "run".to_owned(),
        "--rm".to_owned(),
        "--init".to_owned(),
        "--network=none".to_owned(),
        "--cap-drop=ALL".to_owned(),
        "--security-opt=no-new-privileges:true".to_owned(),
        "--read-only".to_owned(),
        "--tmpfs".to_owned(),
        "/tmp:rw,nosuid,nodev,noexec,size=256m".to_owned(),
        "--name".to_owned(),
        cname.clone(),
    ];
    let cpuset_ok = iso_cfg.cpuset_cpus.is_some() && probe_docker_cpuset_support();
    args.extend(docker_resource_args(
        iso_cfg.docker_cpus,
        iso_cfg.docker_memory_mb,
        Some(iso_cfg.docker_pids_limit),
        iso_cfg.cpuset_cpus.as_deref(),
        cpuset_ok,
    ));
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
    let payload = serde_json::json!({
        "py_bin": req.py_bin,
        "target": format!("/evo/target/{t_rel}"),
        "compare": format!("/evo/compare/{c_rel}"),
        "warmup": req.warmup,
        "repeats": req.repeats,
        "null_repeats": req.null_repeats,
        "timeout_secs": req.timeout.as_secs().max(1),
        "makefun": req.makefun_mode,
        "input_arg": input_arg,
    })
    .to_string();

    args.push(req.image.clone());
    args.extend([
        req.py_bin.clone(),
        "-c".to_owned(),
        DOCKER_AB_DRIVER.to_owned(),
        payload,
    ]);

    let host_timeout = req
        .timeout
        .saturating_mul(req.repeats as u32 + 2)
        .saturating_add(Duration::from_secs(15));
    let out = run_docker_with_timeout(&args, &cname, host_timeout, "ab_bench")?;
    if !out.status.success() {
        return Err(BackendError::InvalidInput(format!(
            "docker ab_bench failed (exit={:?}): {}",
            out.status.code(),
            compact_excerpt(&String::from_utf8_lossy(&out.stderr), 240)
        )));
    }
    let parsed: DockerAbJson = serde_json::from_slice(&out.stdout).map_err(|e| {
        BackendError::Internal(format!(
            "invalid JSON from docker ab_bench driver: {e}; stdout={}",
            compact_excerpt(&String::from_utf8_lossy(&out.stdout), 200)
        ))
    })?;
    let target_ms: Vec<f64> = parsed
        .target_samples_ms
        .iter()
        .map(|&v| round_dp(v, 3))
        .collect();
    let compare_ms: Vec<f64> = parsed
        .compare_samples_ms
        .iter()
        .map(|&v| round_dp(v, 3))
        .collect();
    let n = target_ms.len().max(1);
    let t_mean = target_ms.iter().sum::<f64>() / n as f64;
    let c_mean = compare_ms.iter().sum::<f64>() / n as f64;
    let raw_t_mean =
        parsed.target_raw_ms.iter().sum::<f64>() / parsed.target_raw_ms.len().max(1) as f64;
    let raw_c_mean =
        parsed.compare_raw_ms.iter().sum::<f64>() / parsed.compare_raw_ms.len().max(1) as f64;
    let speedup = if t_mean > 0.05 && c_mean > 0.0 {
        c_mean / t_mean
    } else if raw_t_mean > 0.0 && raw_c_mean > 0.0 {
        raw_c_mean / raw_t_mean
    } else {
        1.0
    };

    let paired_t = paired_ttest(&target_ms, &compare_ms, req.alpha, false, false);
    let wilcoxon = wilcoxon_signed_rank(&target_ms, &compare_ms, req.alpha, false, false);
    let welch = welch_ttest(&target_ms, &compare_ms, req.alpha, false, false);
    let mw = mann_whitney_u(&target_ms, &compare_ms, req.alpha, false, false);
    let p_value = paired_t
        .as_ref()
        .map(|p| round_dp(p.p_value, 6))
        .or_else(|| welch.as_ref().map(|w| round_dp(w.p_value, 6)));
    let mw_p_value = wilcoxon
        .as_ref()
        .map(|w| round_dp(w.p_value, 6))
        .or_else(|| mw.as_ref().map(|m| round_dp(m.p_value, 6)));
    let significant = match (&paired_t, &wilcoxon) {
        (Some(pt), Some(wx)) if n >= 6 => pt.significant && wx.significant,
        (Some(pt), _) => pt.significant,
        _ => welch.as_ref().is_some_and(|w| w.significant),
    };

    let stats = AbBenchStats {
        target_mean_ms: round_dp(t_mean, 3),
        compare_mean_ms: round_dp(c_mean, 3),
        target_median_ms: round_dp(median_f64(&target_ms), 3),
        compare_median_ms: round_dp(median_f64(&compare_ms), 3),
        speedup: round_dp(speedup, 4),
        p_value,
        mann_whitney_p_value: mw_p_value,
        significant,
        null_entry_ms: round_dp(parsed.null_entry_ms, 3),
        repeats: n,
        target_samples_ms: target_ms,
        compare_samples_ms: compare_ms,
        output_parity_ok: Some(parsed.output_parity_ok),
    };
    let d_flt = parsed.target_minflt_med - parsed.compare_minflt_med;
    let summary = PlatformAbResult {
        platform: platform.unwrap_or("default").to_owned(),
        target_mean_ms: stats.target_mean_ms,
        compare_mean_ms: stats.compare_mean_ms,
        speedup: stats.speedup,
        output_parity_ok: parsed.output_parity_ok,
        repeats: n,
        notes: vec![format!(
            "in-container RUSAGE_CHILDREN ABBA (null={:.2}ms, minflt target={} vs compare={}, delta={:+})",
            parsed.null_entry_ms, parsed.target_minflt_med, parsed.compare_minflt_med, d_flt
        )],
    };
    Ok((summary, stats))
}
