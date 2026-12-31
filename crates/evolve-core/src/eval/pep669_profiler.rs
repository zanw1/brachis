//! Isolated CPython 3.12+ `sys.monitoring` (PEP 669) branch coverage and back-edge
//! complexity profiler. Runs strictly in its own non-timed Python subprocess and is never
//! injected into timed evaluation loops.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::eval::sandbox::SandboxProfile;
use crate::eval::timing::{ProcessSpec, RlimitConfig, run_timed_process_blocking};

/// Execution mode for PEP 669 `sys.monitoring` instrumentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pep669Mode {
    /// Coverage-guided edge tracking: disables `BRANCH` callbacks on CPython 3.12/3.13 only
    /// after both destination offsets at `(code, src_offset)` have been observed, or uses
    /// independent `BRANCH_LEFT`/`BRANCH_RIGHT` events on CPython 3.14+.
    CoverageEdges,
    /// PerfFuzz-style complexity profiling: keeps hot loops enabled and counts all branch
    /// hits plus back-edge `JUMP` hits (`dst_offset < src_offset`).
    ComplexityCounts,
}

/// Single observed control-flow edge and its hit count.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotEdge {
    /// Qualified name of the enclosing Python code object.
    pub qualname: String,
    /// Bytecode instruction offset of the branch/jump origin.
    pub src_offset: usize,
    /// Bytecode instruction offset of the target destination.
    pub dst_offset: usize,
    /// Number of dynamic traversals recorded during the run.
    pub hits: u64,
    /// `true` when `dst_offset < src_offset` (loop back-edge).
    pub is_back_edge: bool,
}

/// Request parameters for [`run_pep669_profile`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pep669ProfileRequest {
    /// Path to the target Python entry script to execute under `runpy.run_path`.
    pub script_path: PathBuf,
    /// Optional path whose bytes are fed to the target process on `stdin`.
    pub input_path: Option<PathBuf>,
    /// Positional command-line arguments passed after `script_path` in `sys.argv`.
    pub args: Vec<String>,
    /// Python interpreter binary name or path (e.g. `"python3"`).
    pub python_bin: String,
    /// Subprocess wall-clock timeout.
    pub timeout: Duration,
    /// Instrumentation strategy (`CoverageEdges` vs `ComplexityCounts`).
    pub mode: Pep669Mode,
    /// Maximum number of edges returned in [`Pep669ProfileReport::hot_edges`].
    pub max_hot_edges: usize,
    /// Optional extra environment variable pairs passed to the profiler subprocess.
    #[serde(default)]
    pub env: Vec<(String, String)>,
    /// Optional OS sandbox profile enforced when launching the profiler subprocess.
    #[serde(skip)]
    pub sandbox: Option<SandboxProfile>,
    /// Optional POSIX resource limits enforced in child `pre_exec`.
    #[serde(skip)]
    pub rlimits: Option<RlimitConfig>,
}

impl PartialEq for Pep669ProfileRequest {
    fn eq(&self, other: &Self) -> bool {
        let sandbox_match = match (&self.sandbox, &other.sandbox) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.enabled == b.enabled
                    && a.writable_dirs == b.writable_dirs
                    && a.allow_network == b.allow_network
                    && a.strict == b.strict
                    && a.allow_unix_sockets == b.allow_unix_sockets
            }
            _ => false,
        };
        let rlimits_match = match (&self.rlimits, &other.rlimits) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.cpu_secs == b.cpu_secs
                    && a.nofile == b.nofile
                    && a.nproc == b.nproc
                    && a.address_space_bytes == b.address_space_bytes
            }
            _ => false,
        };
        self.script_path == other.script_path
            && self.input_path == other.input_path
            && self.args == other.args
            && self.python_bin == other.python_bin
            && self.timeout == other.timeout
            && self.mode == other.mode
            && self.max_hot_edges == other.max_hot_edges
            && self.env == other.env
            && sandbox_match
            && rlimits_match
    }
}

impl Eq for Pep669ProfileRequest {}

/// Structured output from an isolated PEP 669 profiling run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pep669ProfileReport {
    /// Whether `sys.monitoring` is supported by the target Python runtime.
    pub supported: bool,
    /// Python runtime `major.minor.micro` version string.
    pub python_version: String,
    /// Total number of distinct `(qualname, src_offset, dst_offset)` edges observed.
    pub unique_edges: usize,
    /// Cumulative dynamic hits across branch events.
    pub total_branch_hits: u64,
    /// Cumulative dynamic hits across back-edges (`dst_offset < src_offset`).
    pub total_back_edge_hits: u64,
    /// Maximum hit count observed on any single edge.
    pub max_edge_hits: u64,
    /// Top edges ordered by descending `hits` (truncated to `max_hot_edges`).
    pub hot_edges: Vec<HotEdge>,
    /// Total elapsed profiler wall-clock duration in milliseconds.
    pub elapsed_ms: f64,
    /// Non-fatal or fatal diagnostic message if profiling failed or was unsupported.
    pub error: Option<String>,
}

const PEP669_RUNNER_SCRIPT: &str = r#"import atexit, json, os, runpy, sys, time

t0 = time.perf_counter()
out_path = os.environ["EVOLVE_PEP669_OUT"]
mode = os.environ.get("EVOLVE_PEP669_MODE", "coverage")
max_edges = int(os.environ.get("EVOLVE_PEP669_MAX_EDGES", "64"))
target_path = os.environ["EVOLVE_PEP669_TARGET"]
py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

if not hasattr(sys, "monitoring"):
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({
            "supported": False,
            "python_version": py_ver,
            "unique_edges": 0,
            "total_branch_hits": 0,
            "total_back_edge_hits": 0,
            "max_edge_hits": 0,
            "hot_edges": [],
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "error": "sys.monitoring (PEP 669) requires Python 3.12 or newer",
        }, fh)
    raise SystemExit(0)

m = sys.monitoring
tool_id = None
for cand_id in (5, 4, 3, 2, 1, 0):
    try:
        m.use_tool_id(cand_id, "evolve_pep669")
        tool_id = cand_id
        break
    except ValueError:
        continue

if tool_id is None:
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({
            "supported": False,
            "python_version": py_ver,
            "unique_edges": 0,
            "total_branch_hits": 0,
            "total_back_edge_hits": 0,
            "max_edge_hits": 0,
            "hot_edges": [],
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "error": "no free sys.monitoring tool_id available",
        }, fh)
    raise SystemExit(0)

stdlib_dir = os.path.realpath(os.path.dirname(os.__file__))
stdlib_prefix = stdlib_dir + os.sep
allowed_cache = {}
edge_counts = {}
branch_seen = {}
counters = {"branch": 0, "back": 0}
state = {"flushed": False, "error": None}

def is_user_code(code):
    fn = code.co_filename
    cached = allowed_cache.get(fn)
    if cached is not None:
        return cached
    if not fn or fn.startswith("<"):
        allowed_cache[fn] = False
        return False
    real = os.path.realpath(fn)
    ok = not real.startswith(stdlib_prefix)
    allowed_cache[fn] = ok
    return ok

def record_edge(code, src, dst, count_as_branch):
    qname = getattr(code, "co_qualname", code.co_name)
    key = (qname, src, dst)
    edge_counts[key] = edge_counts.get(key, 0) + 1
    if count_as_branch:
        counters["branch"] += 1
    if dst < src:
        counters["back"] += 1

def on_branch_unified(code, offset, dst):
    if not is_user_code(code):
        return m.DISABLE
    record_edge(code, offset, dst, True)
    if mode == "coverage":
        seen = branch_seen.get((code, offset))
        if seen is None:
            seen = set()
            branch_seen[(code, offset)] = seen
        seen.add(dst)
        if len(seen) >= 2:
            return m.DISABLE
    return None

def on_branch_split(code, offset, dst):
    if not is_user_code(code):
        return m.DISABLE
    record_edge(code, offset, dst, True)
    if mode == "coverage":
        return m.DISABLE
    return None

def on_jump(code, offset, dst):
    if not is_user_code(code):
        return m.DISABLE
    if dst < offset:
        record_edge(code, offset, dst, False)
        if mode == "coverage":
            return m.DISABLE
    elif mode == "coverage":
        return m.DISABLE
    return None

def flush_report():
    if state["flushed"]:
        return
    state["flushed"] = True
    rows = []
    max_hits = 0
    for (qname, src, dst), hits in edge_counts.items():
        if hits > max_hits:
            max_hits = hits
        rows.append({
            "qualname": qname,
            "src_offset": src,
            "dst_offset": dst,
            "hits": hits,
            "is_back_edge": dst < src,
        })
    rows.sort(key=lambda r: (-r["hits"], r["qualname"], r["src_offset"], r["dst_offset"]))
    payload = {
        "supported": True,
        "python_version": py_ver,
        "unique_edges": len(edge_counts),
        "total_branch_hits": counters["branch"],
        "total_back_edge_hits": counters["back"],
        "max_edge_hits": max_hits,
        "hot_edges": rows[:max_edges] if max_edges > 0 else [],
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "error": state["error"],
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)

atexit.register(flush_report)

has_split = hasattr(m.events, "BRANCH_LEFT") and hasattr(m.events, "BRANCH_RIGHT")
try:
    if has_split:
        m.register_callback(tool_id, m.events.BRANCH_LEFT, on_branch_split)
        m.register_callback(tool_id, m.events.BRANCH_RIGHT, on_branch_split)
        event_mask = m.events.BRANCH_LEFT | m.events.BRANCH_RIGHT | m.events.JUMP
    else:
        m.register_callback(tool_id, m.events.BRANCH, on_branch_unified)
        event_mask = m.events.BRANCH | m.events.JUMP
    m.register_callback(tool_id, m.events.JUMP, on_jump)
    sys.argv = [target_path] + sys.argv[1:]
    m.set_events(tool_id, event_mask)
    try:
        runpy.run_path(target_path, run_name="__main__")
    except SystemExit:
        pass
    except BaseException as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
finally:
    m.set_events(tool_id, 0)
    m.free_tool_id(tool_id)
    flush_report()
"#;

struct TempOutGuard(PathBuf);

impl Drop for TempOutGuard {
    fn drop(&mut self) {
        if self.0.exists() {
            let res = if self.0.is_dir() {
                fs::remove_dir_all(&self.0)
            } else {
                fs::remove_file(&self.0)
            };
            if let Err(err) = res {
                tracing::debug!(path = %self.0.display(), ?err, "cleanup temp pep669 output");
            }
        }
    }
}

fn error_report(elapsed_ms: f64, error: String) -> Pep669ProfileReport {
    Pep669ProfileReport {
        supported: false,
        python_version: String::new(),
        unique_edges: 0,
        total_branch_hits: 0,
        total_back_edge_hits: 0,
        max_edge_hits: 0,
        hot_edges: Vec::new(),
        elapsed_ms,
        error: Some(error),
    }
}

fn read_input_bytes(path: Option<&Path>) -> std::result::Result<Option<Vec<u8>>, String> {
    match path {
        Some(p) => fs::read(p)
            .map(Some)
            .map_err(|err| format!("failed to read input_path {}: {err}", p.display())),
        None => Ok(None),
    }
}

/// Executes `req.script_path` inside an isolated non-timed `sys.monitoring` subprocess and
/// returns branch coverage or back-edge complexity metrics.
///
/// Cleans up the registered `sys.monitoring` tool ID on exit and handles `sys.exit(...)`
/// cleanly via an `EVOLVE_PEP669_OUT` report file flushed from `finally` and `atexit`.
#[must_use]
pub fn run_pep669_profile(req: &Pep669ProfileRequest) -> Pep669ProfileReport {
    let started = Instant::now();
    let stdin_bytes = match read_input_bytes(req.input_path.as_deref()) {
        Ok(bytes) => bytes,
        Err(msg) => return error_report(started.elapsed().as_secs_f64() * 1000.0, msg),
    };

    let out_dir = std::env::temp_dir().join(format!("evolve-pep669-{}", Uuid::now_v7().simple()));
    if let Err(err) = fs::create_dir_all(&out_dir) {
        return error_report(
            started.elapsed().as_secs_f64() * 1000.0,
            format!("failed creating temp pep669 dir: {err}"),
        );
    }
    let out_path = out_dir.join("report.json");
    let _guard = TempOutGuard(out_dir.clone());

    let mode_str = match req.mode {
        Pep669Mode::CoverageEdges => "coverage",
        Pep669Mode::ComplexityCounts => "complexity",
    };

    let mut args = vec![
        "-P".to_owned(),
        "-s".to_owned(),
        "-B".to_owned(),
        "-c".to_owned(),
        PEP669_RUNNER_SCRIPT.to_owned(),
    ];
    args.extend(req.args.iter().cloned());

    let mut spec = ProcessSpec::new(&req.python_bin, args);
    spec.stdin_bytes = stdin_bytes;
    spec.timeout = req.timeout;
    spec.sandbox = req
        .sandbox
        .as_ref()
        .map(|profile| profile.with_writable_dirs(std::slice::from_ref(&out_dir)));
    if let Some(ref rl) = req.rlimits {
        spec.rlimits = rl.clone();
    }
    spec.env = req.env.clone();
    spec.env.extend([
        (
            "EVOLVE_PEP669_OUT".to_owned(),
            out_path.to_string_lossy().into_owned(),
        ),
        ("EVOLVE_PEP669_MODE".to_owned(), mode_str.to_owned()),
        (
            "EVOLVE_PEP669_MAX_EDGES".to_owned(),
            req.max_hot_edges.to_string(),
        ),
        (
            "EVOLVE_PEP669_TARGET".to_owned(),
            req.script_path.to_string_lossy().into_owned(),
        ),
    ]);

    let out = match run_timed_process_blocking(&spec) {
        Ok(out) => out,
        Err(err) => {
            return error_report(
                started.elapsed().as_secs_f64() * 1000.0,
                format!("failed to spawn `{}`: {err}", req.python_bin),
            );
        }
    };

    if out.timed_out {
        return error_report(
            started.elapsed().as_secs_f64() * 1000.0,
            format!(
                "PEP 669 profiler timed out after {} ms",
                req.timeout.as_millis()
            ),
        );
    }

    let raw_json = match fs::read(&out_path) {
        Ok(bytes) if !bytes.is_empty() => bytes,
        Ok(_) | Err(_) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return error_report(
                started.elapsed().as_secs_f64() * 1000.0,
                format!(
                    "PEP 669 profiler produced no output (exit={:?}): {}",
                    out.exit_code,
                    stderr.trim()
                ),
            );
        }
    };

    match serde_json::from_slice::<Pep669ProfileReport>(&raw_json) {
        Ok(mut report) => {
            report.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            report
        }
        Err(err) => error_report(
            started.elapsed().as_secs_f64() * 1000.0,
            format!("failed to parse PEP 669 report JSON: {err}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            if self.0.exists()
                && let Err(err) = fs::remove_dir_all(&self.0)
            {
                tracing::debug!(path = %self.0.display(), ?err, "cleanup temp test dir");
            }
        }
    }

    fn write_test_script(dir: &Path) -> PathBuf {
        let script = dir.join("target.py");
        let code = r#"import sys

def classify_loop(n):
    even_sum = 0
    odd_sum = 0
    for i in range(n):
        if i % 2 == 0:
            even_sum += i
        else:
            odd_sum += i
    return even_sum, odd_sum

def main():
    raw = sys.stdin.read().strip()
    n = int(raw) if raw else int(sys.argv[1])
    classify_loop(n)
    sys.exit(0)

if __name__ == "__main__":
    main()
"#;
        fs::write(&script, code).expect("write test script");
        script
    }

    #[test]
    fn coverage_edges_collects_both_branch_directions_and_handles_sys_exit() {
        let dir =
            std::env::temp_dir().join(format!("evolve-pep669-test-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let _dir_guard = TempDirGuard(dir.clone());
        let script = write_test_script(&dir);
        let input_file = dir.join("input.txt");
        fs::write(&input_file, "10\n").expect("write input");

        let req = Pep669ProfileRequest {
            script_path: script,
            input_path: Some(input_file),
            args: Vec::new(),
            python_bin: "python3".to_owned(),
            timeout: Duration::from_secs(5),
            mode: Pep669Mode::CoverageEdges,
            max_hot_edges: 64,
            env: Vec::new(),
            sandbox: None,
            rlimits: None,
        };
        let report = run_pep669_profile(&req);
        assert!(
            report.supported,
            "expected PEP 669 support: {:?}",
            report.error
        );
        assert!(
            report.error.is_none(),
            "unexpected error: {:?}",
            report.error
        );

        let classify_edges: Vec<&HotEdge> = report
            .hot_edges
            .iter()
            .filter(|e| e.qualname == "classify_loop")
            .collect();
        assert!(
            !classify_edges.is_empty(),
            "expected classify_loop edges, got {:?}",
            report.hot_edges
        );

        let mut distinct_dsts_by_src: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for edge in &classify_edges {
            distinct_dsts_by_src
                .entry(edge.src_offset)
                .or_default()
                .push(edge.dst_offset);
        }
        assert!(
            distinct_dsts_by_src.values().any(|dsts| dsts.len() >= 2),
            "expected at least one branch src_offset with both true and false dst_offsets: {:?}",
            distinct_dsts_by_src
        );
    }

    #[test]
    fn complexity_counts_separates_n200_from_n20_back_edge_hits() {
        let dir =
            std::env::temp_dir().join(format!("evolve-pep669-cmp-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let _dir_guard = TempDirGuard(dir.clone());
        let script = write_test_script(&dir);

        let input_20 = dir.join("n20.txt");
        let input_200 = dir.join("n200.txt");
        fs::write(&input_20, "20\n").expect("write n20");
        fs::write(&input_200, "200\n").expect("write n200");

        let run_for = |inp: PathBuf| {
            run_pep669_profile(&Pep669ProfileRequest {
                script_path: script.clone(),
                input_path: Some(inp),
                args: Vec::new(),
                python_bin: "python3".to_owned(),
                timeout: Duration::from_secs(5),
                mode: Pep669Mode::ComplexityCounts,
                max_hot_edges: 16,
                env: Vec::new(),
                sandbox: None,
                rlimits: None,
            })
        };

        let rep_20 = run_for(input_20);
        let rep_200 = run_for(input_200);
        assert!(rep_20.supported && rep_200.supported);
        assert!(rep_20.error.is_none(), "n20 err: {:?}", rep_20.error);
        assert!(rep_200.error.is_none(), "n200 err: {:?}", rep_200.error);
        assert!(
            rep_200.total_back_edge_hits > rep_20.total_back_edge_hits * 5,
            "expected strictly higher back-edge hits for N=200 ({}) vs N=20 ({})",
            rep_200.total_back_edge_hits,
            rep_20.total_back_edge_hits
        );
        assert!(rep_200.total_branch_hits > rep_20.total_branch_hits * 5);
        assert!(rep_200.hot_edges.iter().any(|e| e.is_back_edge));
    }
}
