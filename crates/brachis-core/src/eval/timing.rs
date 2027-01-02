//! Process-group isolated execution with exact `libc::wait4` CPU timing and null-entry calibration.
use crate::error::{BrachisError, Result};
use crate::eval::isolation::{HardwarePerfSnapshot, IsolationConfig, LinuxChildPerfCounters};
use crate::eval::sandbox::{self, SandboxProfile};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

/// Execution specification passed to [`run_timed_process_blocking`].
#[derive(Debug, Clone)]
pub struct ProcessSpec {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub env: Vec<(String, String)>,
    pub env_clear: bool,
    pub stdin_bytes: Option<Vec<u8>>,
    pub timeout: Duration,
    pub grace_period: Duration,
    pub max_memory_bytes: Option<u64>,
    pub max_capture_bytes: usize,
    pub sandbox: Option<SandboxProfile>,
    pub rlimits: RlimitConfig,
    pub cancel_flag: Option<Arc<AtomicBool>>,
    /// Attach Linux `perf_event_open` child counters when running on Linux.
    pub enable_linux_perf: bool,
}
impl ProcessSpec {
    /// Builds a default [`ProcessSpec`] for the given executable and arguments.
    pub fn new(program: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            args,
            cwd: None,
            env: Vec::new(),
            env_clear: false,
            stdin_bytes: None,
            timeout: Duration::from_secs(30),
            grace_period: Duration::from_millis(150),
            max_memory_bytes: None,
            max_capture_bytes: 512 * 1024,
            sandbox: None,
            rlimits: RlimitConfig::default(),
            cancel_flag: None,
            enable_linux_perf: false,
        }
    }

    /// Propagates host isolation settings (such as `enable_linux_perf`) onto this [`ProcessSpec`].
    #[must_use]
    pub fn with_isolation_config(mut self, cfg: &IsolationConfig) -> Self {
        self.enable_linux_perf = cfg.enable_linux_perf;
        self
    }
}

/// Optional POSIX resource limits applied in child `pre_exec` (skip `RLIMIT_AS` on macOS).
#[derive(Debug, Clone, Default)]
pub struct RlimitConfig {
    pub cpu_secs: Option<u64>,
    pub nofile: Option<u64>,
    pub nproc: Option<u64>,
    pub address_space_bytes: Option<u64>,
}

/// Exact kernel-reported CPU, memory, and page-fault metrics captured via `libc::wait4`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TimedOutput {
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub timed_out: bool,
    pub memory_exceeded: bool,
    pub process_limit_exceeded: bool,
    pub cancelled: bool,
    pub wall_time_us: u64,
    pub user_cpu_us: u64,
    pub sys_cpu_us: u64,
    pub total_cpu_us: u64,
    pub max_rss_bytes: u64,
    pub minor_page_faults: u64,
    pub major_page_faults: u64,
    pub hardware_perf: Option<HardwarePerfSnapshot>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
    pub sandbox_warning: Option<String>,
}
impl TimedOutput {
    /// Computes net CPU microseconds after subtracting a null-entry calibration baseline.
    #[must_use]
    pub fn net_cpu_us(&self, null_entry_us: u64) -> u64 {
        self.total_cpu_us.saturating_sub(null_entry_us)
    }
    /// Returns `true` if the child exited cleanly with code 0 and without timeout/OOM/nproc/cancel kill.
    #[must_use]
    pub fn succeeded(&self) -> bool {
        !self.timed_out
            && !self.memory_exceeded
            && !self.process_limit_exceeded
            && !self.cancelled
            && self.exit_code == Some(0)
    }
}

/// Normalizes `rusage.ru_maxrss` across Unix platforms (Linux reports KiB, macOS reports bytes).
#[inline]
pub fn normalize_max_rss_bytes(raw_maxrss: libc::c_long) -> u64 {
    if raw_maxrss <= 0 {
        return 0;
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos"
    ))]
    {
        raw_maxrss as u64
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos"
    )))]
    {
        (raw_maxrss as u64).saturating_mul(1024)
    }
}

/// Extracts `(user_us, sys_us, total_us)` from a `libc::rusage` struct.
#[inline]
pub fn rusage_cpu_us(rusage: &libc::rusage) -> (u64, u64, u64) {
    let us = |tv: libc::timeval| {
        (tv.tv_sec.max(0) as u64)
            .saturating_mul(1_000_000)
            .saturating_add(tv.tv_usec.max(0) as u64)
    };
    let (u, s) = (us(rusage.ru_utime), us(rusage.ru_stime));
    (u, s, u.saturating_add(s))
}

/// Extracts `(minor_page_faults, major_page_faults)` from a `libc::rusage` struct on macOS & Linux.
#[inline]
#[must_use]
pub fn rusage_page_faults(rusage: &libc::rusage) -> (u64, u64) {
    (
        u64::try_from(rusage.ru_minflt).unwrap_or(0),
        u64::try_from(rusage.ru_majflt).unwrap_or(0),
    )
}

struct ProcessGroupGuard {
    pid: libc::pid_t,
    reaped: bool,
    rusage: libc::rusage,
    status: libc::c_int,
}
impl ProcessGroupGuard {
    fn new(pid: libc::pid_t) -> Self {
        // SAFETY: `libc::rusage` is plain C POD where zero-initialization is valid.
        Self {
            pid,
            reaped: false,
            rusage: unsafe { std::mem::zeroed() },
            status: 0,
        }
    }
    fn try_reap(&mut self) -> Result<bool> {
        while !self.reaped {
            // SAFETY: valid pid and aligned mutable pointers.
            let rc =
                unsafe { libc::wait4(self.pid, &mut self.status, libc::WNOHANG, &mut self.rusage) };
            if rc == 0 {
                return Ok(false);
            }
            if rc == self.pid {
                self.reaped = true;
                return Ok(true);
            }
            let err = std::io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(libc::ECHILD) => {
                    self.reaped = true;
                    return Ok(true);
                }
                _ => {
                    return Err(BrachisError::Evaluation(format!(
                        "wait4(WNOHANG) failed for pid {}: {err}",
                        self.pid
                    )));
                }
            }
        }
        Ok(true)
    }
    fn kill_group_and_reap(&mut self, grace: Duration) {
        if self.reaped {
            return;
        }
        // Keep leader un-reaped until after SIGKILL so its PGID cannot be recycled.
        if unsafe { libc::killpg(self.pid, libc::SIGTERM) } != 0 {
            tracing::debug!(pid = self.pid, error = %std::io::Error::last_os_error(), "killpg(SIGTERM) failed");
        }
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            thread::sleep(
                Duration::from_millis(5).min(deadline.saturating_duration_since(Instant::now())),
            );
        }
        if unsafe { libc::killpg(self.pid, libc::SIGKILL) } != 0 {
            tracing::debug!(pid = self.pid, error = %std::io::Error::last_os_error(), "killpg(SIGKILL) failed");
        }
        self.reap_blocking();
    }
    fn reap_blocking(&mut self) {
        while !self.reaped {
            let rc = unsafe { libc::wait4(self.pid, &mut self.status, 0, &mut self.rusage) };
            if rc == self.pid
                || (rc < 0 && std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR))
            {
                self.reaped = true;
            }
        }
    }
}
impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        if !self.reaped {
            if unsafe { libc::killpg(self.pid, libc::SIGKILL) } != 0 {
                tracing::debug!(pid = self.pid, error = %std::io::Error::last_os_error(), "drop killpg(SIGKILL) failed");
            }
            self.reap_blocking();
        }
    }
}

/// Spawns and measures a child process synchronously via `std::process::Command` + `libc::wait4`.
pub fn run_timed_process_blocking(spec: &ProcessSpec) -> Result<TimedOutput> {
    if spec
        .cancel_flag
        .as_ref()
        .is_some_and(|f| f.load(Ordering::Relaxed))
    {
        return Ok(TimedOutput {
            cancelled: true,
            ..TimedOutput::default()
        });
    }
    let (program, args, sandbox_warning) = match &spec.sandbox {
        Some(p) => sandbox::wrap_command(&spec.program, &spec.args, p)?,
        None => (spec.program.clone(), spec.args.clone(), None),
    };
    let mut cmd = Command::new(&program);
    cmd.args(&args)
        .stdin(if spec.stdin_bytes.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(ref cwd) = spec.cwd {
        cmd.current_dir(cwd);
    }
    if spec.env_clear {
        cmd.env_clear();
    }
    for (k, v) in &spec.env {
        cmd.env(k, v);
    }
    // POSIX RLIMIT_NPROC caps total processes per UID across the host; add the current UID
    // baseline so legitimate child forks still run while fork-bombs hit both the kernel backstop
    // and the per-process-group watchdog below.
    let nproc_cap = spec.rlimits.nproc.map(|v| v.max(1));
    let kernel_nproc_lim = nproc_cap.map(|cap| {
        sandbox::query_uid_process_count().map_or(cap, |cur_uid| cur_uid.saturating_add(cap))
    });
    let (cpu_lim, nofile_lim, nproc_lim) =
        (spec.rlimits.cpu_secs, spec.rlimits.nofile, kernel_nproc_lim);
    #[cfg(target_os = "linux")]
    let as_lim = spec.rlimits.address_space_bytes;
    // On Linux with `enable_linux_perf`, synchronize child exec via a 1-byte start-barrier pipe
    // so the parent attaches `LinuxChildPerfCounters::open_for_child_before_exec(pid)` (with
    // `enable_on_exec=1`) strictly BEFORE the child calls `execve` (0 missed instructions).
    #[cfg(target_os = "linux")]
    let (perf_barrier_read_file, mut perf_barrier_write_file, barrier_fds) =
        if spec.enable_linux_perf && crate::eval::isolation::probe_linux_perf_available() {
            open_linux_perf_start_barrier()
        } else {
            (None, None, None)
        };
    // SAFETY: Async-signal-safe `pre_exec` copies only pure scalar integers and fds.
    unsafe {
        cmd.pre_exec(move || {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            macro_rules! set_lim {
                ($res:expr, $val:expr) => {
                    if let Some(v) = $val {
                        let mut cur = libc::rlimit {
                            rlim_cur: 0,
                            rlim_max: 0,
                        };
                        let target = if libc::getrlimit($res, &mut cur) == 0 {
                            (v as libc::rlim_t).min(cur.rlim_max)
                        } else {
                            v as libc::rlim_t
                        };
                        let l = libc::rlimit {
                            rlim_cur: target,
                            rlim_max: target,
                        };
                        if libc::setrlimit($res, &l) != 0 {
                            return Err(std::io::Error::last_os_error());
                        }
                    }
                };
            }
            set_lim!(libc::RLIMIT_CPU, cpu_lim);
            set_lim!(libc::RLIMIT_NOFILE, nofile_lim);
            set_lim!(libc::RLIMIT_NPROC, nproc_lim);
            #[cfg(target_os = "linux")]
            set_lim!(libc::RLIMIT_AS, as_lim);
            #[cfg(target_os = "linux")]
            if let Some((read_fd, write_fd)) = barrier_fds {
                // Close parent write end in child so EOF wakes us immediately if parent dies.
                let _close_w = libc::close(write_fd);
                let mut token = 0_u8;
                loop {
                    let n = libc::read(read_fd, (&raw mut token).cast(), 1);
                    if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
                    {
                        continue;
                    }
                    break;
                }
                let _close_r = libc::close(read_fd);
            }
            Ok(())
        });
    }
    let start = Instant::now();
    let mut child = cmd
        .spawn()
        .map_err(|e| BrachisError::Evaluation(format!("failed to spawn {program}: {e}")))?;
    let pid = child.id() as libc::pid_t;
    if unsafe { libc::setpgid(pid, pid) } != 0 {
        tracing::debug!(pid, error = %std::io::Error::last_os_error(), "parent setpgid race ignored");
    }
    #[cfg(target_os = "linux")]
    let child_perf = {
        drop(perf_barrier_read_file);
        if let Some(mut barrier_w) = perf_barrier_write_file.take() {
            let counters = LinuxChildPerfCounters::open_for_child_before_exec(pid);
            if let Err(err) = barrier_w.write_all(&[1_u8]) {
                tracing::debug!(pid, error = %err, "linux perf start barrier write failed");
            }
            drop(barrier_w);
            counters
        } else if spec.enable_linux_perf {
            LinuxChildPerfCounters::open_for_child(pid)
        } else {
            None
        }
    };
    #[cfg(not(target_os = "linux"))]
    let child_perf = if spec.enable_linux_perf {
        LinuxChildPerfCounters::open_for_child(pid)
    } else {
        None
    };
    let mut guard = ProcessGroupGuard::new(pid);
    let stdin_h = match (child.stdin.take(), spec.stdin_bytes.clone()) {
        (Some(mut s), Some(d)) => Some(thread::spawn(move || {
            if let Err(err) = s.write_all(&d) {
                tracing::debug!(error = %err, "child stdin closed before full payload write");
                return;
            }
            if let Err(err) = s.flush() {
                tracing::debug!(error = %err, "child stdin flush failed");
            }
        })),
        _ => None,
    };
    let cap = spec.max_capture_bytes;
    let stdout_h = child
        .stdout
        .take()
        .map(|p| thread::spawn(move || read_capped(p, cap)));
    let stderr_h = child
        .stderr
        .take()
        .map(|p| thread::spawn(move || read_capped(p, cap)));
    drop(child);

    let (mut timed_out, mut memory_exceeded, mut process_limit_exceeded, mut cancelled, mut sleep) =
        (false, false, false, false, Duration::from_millis(1));
    while !guard.try_reap()? {
        if spec
            .cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
        {
            cancelled = true;
            guard.kill_group_and_reap(spec.grace_period);
            break;
        }
        if start.elapsed() >= spec.timeout {
            timed_out = true;
            guard.kill_group_and_reap(spec.grace_period);
            break;
        }
        if let Some(lim) = spec.max_memory_bytes
            && let Some(fp) = sandbox::query_process_memory_bytes(pid)
            && fp > lim
        {
            memory_exceeded = true;
            guard.kill_group_and_reap(spec.grace_period);
            break;
        }
        if let Some(cap) = nproc_cap
            && let Some(count) = sandbox::query_pgrp_process_count(pid)
            && count > cap
        {
            process_limit_exceeded = true;
            guard.kill_group_and_reap(spec.grace_period);
            break;
        }
        thread::sleep(sleep);
        sleep = (sleep * 2).min(Duration::from_millis(10));
    }
    let wall_time_us = start.elapsed().as_micros() as u64;
    let (user_cpu_us, sys_cpu_us, total_cpu_us) = rusage_cpu_us(&guard.rusage);
    let (minor_page_faults, major_page_faults) = rusage_page_faults(&guard.rusage);
    let hardware_perf = child_perf.map(LinuxChildPerfCounters::read_after_wait);
    let exit_code = libc::WIFEXITED(guard.status).then(|| libc::WEXITSTATUS(guard.status));
    let signal = libc::WIFSIGNALED(guard.status).then(|| libc::WTERMSIG(guard.status));
    if let Some(h) = stdin_h
        && let Err(err) = h.join()
    {
        tracing::debug!(?err, "stdin writer thread panicked");
    }
    let (stdout, stdout_truncated) = stdout_h.and_then(|h| h.join().ok()).unwrap_or_default();
    let (stderr, stderr_truncated) = stderr_h.and_then(|h| h.join().ok()).unwrap_or_default();
    Ok(TimedOutput {
        exit_code,
        signal,
        timed_out,
        memory_exceeded,
        process_limit_exceeded,
        cancelled,
        wall_time_us,
        user_cpu_us,
        sys_cpu_us,
        total_cpu_us,
        max_rss_bytes: normalize_max_rss_bytes(guard.rusage.ru_maxrss),
        minor_page_faults,
        major_page_faults,
        hardware_perf,
        stdout,
        stderr,
        stdout_truncated,
        stderr_truncated,
        sandbox_warning,
    })
}

fn read_capped<R: Read>(mut reader: R, max_bytes: usize) -> (Vec<u8>, bool) {
    let (mut out, mut buf, mut truncated) = (Vec::new(), [0u8; 8192], false);
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) if out.len() < max_bytes => {
                let take = (max_bytes - out.len()).min(n);
                out.extend_from_slice(&buf[..take]);
                truncated |= take < n;
            }
            Ok(_) => truncated = true,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    (out, truncated)
}

/// Opens an `O_CLOEXEC` 1-byte start-barrier pipe used on Linux to pause the child in `pre_exec`
/// until the parent attaches `enable_on_exec` perf counters.
#[cfg(target_os = "linux")]
fn open_linux_perf_start_barrier() -> (Option<fs::File>, Option<fs::File>, Option<(i32, i32)>) {
    use std::os::fd::FromRawFd;

    let mut fds = [-1_i32; 2];
    // SAFETY: `fds` is a valid 2-element mutable array for `pipe2(2)`.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        tracing::debug!(
            error = %std::io::Error::last_os_error(),
            "pipe2 failed for linux perf start barrier; falling back to post-spawn attach"
        );
        return (None, None, None);
    }
    // SAFETY: `pipe2` succeeded and returned two freshly opened valid descriptors.
    let read_file = unsafe { fs::File::from_raw_fd(fds[0]) };
    // SAFETY: `fds[1]` is owned solely by `write_file`.
    let write_file = unsafe { fs::File::from_raw_fd(fds[1]) };
    (Some(read_file), Some(write_file), Some((fds[0], fds[1])))
}

/// Async bounded wrapper executing [`run_timed_process_blocking`] under a `tokio::sync::Semaphore`.
#[derive(Clone)]
pub struct BoundedTimingRunner {
    permits: Arc<Semaphore>,
}
impl BoundedTimingRunner {
    /// Creates a runner capping concurrent child evaluations to `max_parallel`.
    pub fn new(max_parallel: usize) -> Self {
        Self {
            permits: Arc::new(Semaphore::new(max_parallel.max(1))),
        }
    }
    /// Runs a process inside `spawn_blocking` guarded by the concurrency semaphore.
    pub async fn run(&self, spec: ProcessSpec) -> Result<TimedOutput> {
        let _permit = self.acquire_permit().await?;
        tokio::task::spawn_blocking(move || run_timed_process_blocking(&spec))
            .await
            .map_err(|e| BrachisError::Internal(format!("timed process join error: {e}")))?
    }
    /// Acquires a bounded concurrency permit for external `spawn_blocking` tasks.
    pub async fn acquire_permit(&self) -> Result<tokio::sync::OwnedSemaphorePermit> {
        Arc::clone(&self.permits)
            .acquire_owned()
            .await
            .map_err(|_| BrachisError::Cancelled("timing runner semaphore closed".into()))
    }
}

/// Periodic null-entry baseline calibrator subtracting interpreter/runtime startup overhead.
#[derive(Debug, Clone)]
pub struct NullCalibrator {
    pub repeats: usize,
    pub recalibrate_every: u64,
    pub ttl: Duration,
    last_baseline_us: Option<u64>,
    last_calibrated_at: Option<Instant>,
    calls_since_calibration: u64,
}
impl Default for NullCalibrator {
    fn default() -> Self {
        Self {
            repeats: 5,
            recalibrate_every: 25,
            ttl: Duration::from_secs(120),
            last_baseline_us: None,
            last_calibrated_at: None,
            calls_since_calibration: 0,
        }
    }
}
impl NullCalibrator {
    /// Returns the cached baseline if still within call-count and TTL bounds.
    pub fn cached_if_fresh(&mut self) -> Option<u64> {
        let (b, at) = (self.last_baseline_us?, self.last_calibrated_at?);
        (self.calls_since_calibration < self.recalibrate_every && at.elapsed() < self.ttl).then(
            || {
                self.calls_since_calibration += 1;
                b
            },
        )
    }
    /// Stores a newly calibrated baseline value.
    pub fn record(&mut self, baseline_us: u64) {
        self.last_baseline_us = Some(baseline_us);
        self.last_calibrated_at = Some(Instant::now());
        self.calls_since_calibration = 1;
    }
}

/// Executes `probe` `repeats` times (after 1 warmup) and returns the minimum total CPU us.
pub fn measure_null_entry_us(probe: &ProcessSpec, repeats: usize) -> Result<u64> {
    let _warmup_out = run_timed_process_blocking(probe)?;
    let mut best = u64::MAX;
    for _ in 0..repeats.max(1) {
        best = best.min(run_timed_process_blocking(probe)?.total_cpu_us);
    }
    Ok(if best == u64::MAX { 0 } else { best })
}

/// 4-phase compile/load-tax decomposition measured with kernel `libc::wait4` CPU timing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecomposeReport {
    pub null_entry_ms: f64,
    pub imports_only_ms: f64,
    pub compile_load_ms: f64,
    pub full_solve_ms: f64,
    #[serde(default)]
    pub imports_delta_ms: f64,
    #[serde(default)]
    pub compile_delta_ms: f64,
    #[serde(default)]
    pub solve_net_ms: f64,
    pub compile_tax_pct: f64,
    #[serde(default = "default_true_valid")]
    pub valid: bool,
    #[serde(default)]
    pub notes: Vec<String>,
}

const fn default_true_valid() -> bool {
    true
}

impl DecomposeReport {
    /// Returns mutually exclusive Amdahl phase deltas whose sum equals total CPU time.
    #[must_use]
    pub fn mutually_exclusive_phases(&self) -> std::collections::BTreeMap<String, f64> {
        std::collections::BTreeMap::from([
            ("null_entry_ms".to_owned(), self.null_entry_ms.max(0.0)),
            (
                "imports_delta_ms".to_owned(),
                self.imports_delta_ms.max(0.0),
            ),
            (
                "compile_delta_ms".to_owned(),
                self.compile_delta_ms.max(0.0),
            ),
            ("solve_net_ms".to_owned(), self.solve_net_ms.max(0.0)),
        ])
    }
}

struct TempDirCleanupGuard(PathBuf);
impl Drop for TempDirCleanupGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(path = %self.0.display(), error = %err, "failed to remove temporary decompose directory");
        }
    }
}

/// Splits top-level Python imports into `(future_imports, other_imports)` so `sys.path` can be
/// injected after `__future__` directives and before module imports.
fn extract_python_imports(source: &str) -> (String, String) {
    let mut future_lines = Vec::new();
    let mut other_lines = Vec::new();
    let mut in_paren_import = false;
    let mut in_future_import = false;
    for line in source.lines() {
        let trimmed = line.trim();
        if in_paren_import {
            if in_future_import {
                future_lines.push(trimmed.to_owned());
            } else {
                other_lines.push(trimmed.to_owned());
            }
            if trimmed.contains(')') {
                in_paren_import = false;
                in_future_import = false;
            }
            continue;
        }
        if line.starts_with(' ') || line.starts_with('\t') {
            continue;
        }
        if trimmed.starts_with("import ") || trimmed.starts_with("from ") {
            let is_future = trimmed.starts_with("from __future__ import ");
            if trimmed.contains('(') && !trimmed.contains(')') {
                in_paren_import = true;
                in_future_import = is_future;
            }
            if is_future {
                future_lines.push(trimmed.to_owned());
            } else {
                other_lines.push(trimmed.to_owned());
            }
        }
    }
    (future_lines.join("\n"), other_lines.join("\n"))
}

fn format_phase_failure_note(prefix: &str, out: &TimedOutput) -> String {
    let err_raw = String::from_utf8_lossy(&out.stderr);
    let err_line = err_raw
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map(str::trim)
        .unwrap_or("");
    let base = format!(
        "{prefix} exited {:?} (timed_out={}, cancelled={})",
        out.exit_code, out.timed_out, out.cancelled
    );
    if err_line.is_empty() {
        base
    } else {
        format!("{base}: {}", err_line.chars().take(160).collect::<String>())
    }
}

/// Execution parameters for [`decompose_python_script_with_options`].
#[derive(Debug, Clone)]
pub struct DecomposeOptions<'a> {
    pub python_bin: &'a str,
    pub script_path: &'a Path,
    pub cwd: Option<&'a Path>,
    pub timeout: Duration,
    pub repeats: usize,
    pub sandbox: Option<&'a SandboxProfile>,
    pub isolated_flags: bool,
    pub env: &'a [(String, String)],
}

/// Measures null-entry, imports-only, compile+load, and full-solve CPU phases for a Python script.
pub fn decompose_python_script(
    python_bin: &str,
    script_path: &Path,
    cwd: Option<&Path>,
    timeout: Duration,
    repeats: usize,
    sandbox: Option<&SandboxProfile>,
    isolated_flags: bool,
) -> Result<DecomposeReport> {
    decompose_python_script_with_options(&DecomposeOptions {
        python_bin,
        script_path,
        cwd,
        timeout,
        repeats,
        sandbox,
        isolated_flags,
        env: &[],
    })
}

/// Measures 4-phase CPU breakdown using typed [`DecomposeOptions`] (honoring harness env vars).
pub fn decompose_python_script_with_options(
    opts: &DecomposeOptions<'_>,
) -> Result<DecomposeReport> {
    let DecomposeOptions {
        python_bin,
        script_path,
        cwd,
        timeout,
        repeats,
        sandbox,
        isolated_flags,
        env,
    } = *opts;
    let src = fs::read_to_string(script_path).map_err(|e| BrachisError::io_path(script_path, e))?;
    let tag = uuid::Uuid::now_v7().simple();
    let probe_dir = std::env::temp_dir().join(format!("evolve-decomp-{tag}"));
    fs::create_dir_all(&probe_dir).map_err(|e| BrachisError::io_path(&probe_dir, e))?;
    let _probe_dir_guard = TempDirCleanupGuard(probe_dir.clone());
    let imports_path = probe_dir.join("imports.py");
    let compile_path = probe_dir.join("compile.py");
    let script_dir = script_path
        .canonicalize()
        .ok()
        .or_else(|| cwd.and_then(|c| c.join(script_path).canonicalize().ok()))
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .or_else(|| {
            script_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
        })
        .or_else(|| cwd.map(Path::to_path_buf));
    let effective_sandbox = sandbox.map(|p| {
        let mut ro = vec![probe_dir.clone()];
        if let Some(ref sd) = script_dir {
            ro.push(sd.clone());
        }
        p.clone().with_read_only_dirs(ro)
    });
    let base_flags = |tail: Vec<String>| -> Vec<String> {
        let mut args = if isolated_flags {
            vec!["-P".into(), "-s".into()]
        } else {
            Vec::new()
        };
        args.extend(tail);
        args
    };
    let make_spec = |args: Vec<String>| {
        let mut s = ProcessSpec::new(python_bin, base_flags(args));
        s.cwd = cwd.map(Path::to_path_buf);
        s.timeout = timeout;
        s.sandbox = effective_sandbox.clone();
        s.env = env.to_vec();
        s
    };
    let repeats = repeats.max(1);
    let mut notes = Vec::new();
    let probe_min =
        |args: Vec<String>, label: &str, notes: &mut Vec<String>| -> Result<(u64, bool)> {
            let spec = make_spec(args);
            let warm = run_timed_process_blocking(&spec)?;
            if !warm.succeeded() {
                notes.push(format_phase_failure_note(&format!("{label} warmup"), &warm));
            }
            let mut best_ok = u64::MAX;
            let mut succeeded_runs = 0usize;
            for _ in 0..repeats {
                let out = run_timed_process_blocking(&spec)?;
                if out.succeeded() {
                    succeeded_runs += 1;
                    best_ok = best_ok.min(out.total_cpu_us);
                } else {
                    notes.push(format_phase_failure_note(label, &out));
                }
            }
            if succeeded_runs == 0 {
                Ok((0, false))
            } else {
                Ok((best_ok, true))
            }
        };

    let sys_path_setup = match script_dir {
        Some(ref dir) => {
            let dir_lit = serde_json::to_string(&dir.to_string_lossy())?;
            format!(
                "import sys\nif {dir_lit} not in sys.path:\n    sys.path.insert(0, {dir_lit})\n"
            )
        }
        None => String::new(),
    };
    let (future_imports, other_imports) = extract_python_imports(&src);
    let mut imports_code = String::new();
    if !future_imports.is_empty() {
        imports_code.push_str(&future_imports);
        imports_code.push('\n');
    }
    imports_code.push_str(&sys_path_setup);
    if !other_imports.is_empty() {
        imports_code.push_str(&other_imports);
        imports_code.push('\n');
    } else if imports_code.is_empty() {
        imports_code.push_str("pass\n");
    }
    let target_lit = serde_json::to_string(&script_path.to_string_lossy())?;
    let compile_code = format!(
        "import ast\n{sys_path_setup}with open({target_lit}, 'rb') as _f:\n    _src = _f.read()\n_tree = ast.parse(_src, {target_lit})\n_code = compile(_tree, {target_lit}, 'exec')\nexec(_code, {{'__name__': '_evolve_probe', '__file__': {target_lit}}})\n"
    );
    fs::write(&imports_path, &imports_code).map_err(|e| BrachisError::io_path(&imports_path, e))?;
    fs::write(&compile_path, &compile_code).map_err(|e| BrachisError::io_path(&compile_path, e))?;

    let (null_us, null_ok) = probe_min(vec!["-c".into(), "pass".into()], "null_entry", &mut notes)?;
    let (imports_raw_us, imports_ok) = probe_min(
        vec![imports_path.to_string_lossy().into_owned()],
        "imports_only",
        &mut notes,
    )?;
    let (compile_raw_us, compile_ok) = probe_min(
        vec![compile_path.to_string_lossy().into_owned()],
        "compile_load",
        &mut notes,
    )?;
    let (full_raw_us, full_ok) = probe_min(
        vec![script_path.to_string_lossy().into_owned()],
        "full_solve",
        &mut notes,
    )?;
    let valid = null_ok && imports_ok && compile_ok && full_ok;

    let null_entry_ms = null_us as f64 / 1000.0;
    let imports_only_ms = imports_raw_us.saturating_sub(null_us) as f64 / 1000.0;
    let compile_load_ms = compile_raw_us.saturating_sub(null_us) as f64 / 1000.0;
    let full_solve_ms = full_raw_us.saturating_sub(null_us) as f64 / 1000.0;

    // Mutually exclusive phase deltas for sound Amdahl attribution.
    let imports_delta_ms = imports_only_ms;
    let compile_delta_ms =
        compile_raw_us.saturating_sub(imports_raw_us.max(null_us)) as f64 / 1000.0;
    let solve_net_ms =
        full_raw_us.saturating_sub(compile_raw_us.max(imports_raw_us).max(null_us)) as f64 / 1000.0;

    if valid && (imports_raw_us < null_us || compile_raw_us < null_us || full_raw_us < null_us) {
        notes.push(
            "one or more phases finished below null_entry baseline and were clamped to 0.0 ms"
                .to_owned(),
        );
    }
    if !valid {
        notes.push("one or more decompose phases exited non-zero; breakdown is invalid and must not be persisted".to_owned());
    }
    let compile_tax_pct = if valid && full_solve_ms > 0.0 {
        (compile_load_ms / full_solve_ms * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    Ok(DecomposeReport {
        null_entry_ms,
        imports_only_ms,
        compile_load_ms,
        full_solve_ms,
        imports_delta_ms,
        compile_delta_ms,
        solve_net_ms,
        compile_tax_pct,
        valid,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_flag_terminates_process_group_promptly() {
        let flag = Arc::new(AtomicBool::new(false));
        let trigger = Arc::clone(&flag);
        let t = thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            trigger.store(true, Ordering::Relaxed);
        });
        let mut spec = ProcessSpec::new(
            "python3",
            vec!["-c".into(), "import time; time.sleep(15)".into()],
        );
        spec.timeout = Duration::from_secs(10);
        spec.grace_period = Duration::from_millis(50);
        spec.cancel_flag = Some(flag);
        let start = Instant::now();
        let out = run_timed_process_blocking(&spec).expect("cancelled run");
        let _ = t.join();
        assert!(out.cancelled);
        assert!(!out.succeeded());
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn decompose_python_script_reports_four_phases() {
        let path = std::env::temp_dir().join(format!(
            "evolve-decomp-src-{}.py",
            uuid::Uuid::now_v7().simple()
        ));
        fs::write(&path, "import math\n\ndef work():\n    return sum(math.sqrt(i) for i in range(50000))\n\nwork()\n").expect("write script");
        let rep = decompose_python_script(
            "python3",
            &path,
            None,
            Duration::from_secs(10),
            2,
            None,
            false,
        )
        .expect("decompose");
        let _ = fs::remove_file(&path);
        assert!(rep.null_entry_ms >= 0.0 && rep.null_entry_ms.is_finite());
        assert!(rep.imports_only_ms >= 0.0 && rep.imports_only_ms.is_finite());
        assert!(rep.compile_load_ms >= 0.0 && rep.compile_load_ms.is_finite());
        assert!(rep.full_solve_ms >= 0.0 && rep.full_solve_ms.is_finite());
        assert!((0.0..=100.0).contains(&rep.compile_tax_pct));
    }

    #[test]
    fn decompose_python_script_supports_sibling_imports() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-decomp-multi-{}",
            uuid::Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&dir).expect("create tempdir");
        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _guard = TempDirGuard(dir.clone());
        let helper_path = dir.join("helper.py");
        let main_path = dir.join("main.py");
        let marker_path = dir.join("main_runs.txt");
        let marker_lit = serde_json::to_string(&marker_path.to_string_lossy()).expect("json path");
        fs::write(
            &helper_path,
            "def compute(n):\n    return sum(i * i for i in range(n))\n",
        )
        .expect("write helper");
        fs::write(
            &main_path,
            format!(
                "from __future__ import annotations\nimport helper\n\ndef solve() -> int:\n    return helper.compute(10000)\n\nif __name__ == '__main__':\n    assert solve() > 0\n    with open({marker_lit}, 'a', encoding='utf-8') as _f:\n        _f.write('1\\n')\n"
            ),
        )
        .expect("write main");
        let rep = decompose_python_script(
            "python3",
            &main_path,
            None,
            Duration::from_secs(10),
            2,
            None,
            false,
        )
        .expect("decompose multi-file");
        assert!(
            rep.notes.iter().all(|n| !n.contains("exited")),
            "unexpected phase failures in notes: {:?}",
            rep.notes
        );
        let marker = fs::read_to_string(&marker_path).expect("read main marker");
        assert_eq!(
            marker.lines().count(),
            3,
            "compile_load must not invoke __main__ guard"
        );
        assert!(rep.null_entry_ms >= 0.0 && rep.null_entry_ms.is_finite());
        assert!(rep.imports_only_ms >= 0.0 && rep.imports_only_ms.is_finite());
        assert!(rep.compile_load_ms >= 0.0 && rep.compile_load_ms.is_finite());
        assert!(rep.full_solve_ms >= 0.0 && rep.full_solve_ms.is_finite());
        assert!((0.0..=100.0).contains(&rep.compile_tax_pct));
    }

    #[test]
    fn timed_process_captures_rusage_page_faults() {
        let spec = ProcessSpec::new(
            "python3",
            vec![
                "-c".into(),
                "buf = bytearray(2 * 1024 * 1024); print(len(buf))".into(),
            ],
        );
        let out = run_timed_process_blocking(&spec).expect("timed python allocation");
        assert!(out.succeeded());
        assert!(
            out.minor_page_faults > 0,
            "expected >0 minor_page_faults from 2 MiB allocation, got {}",
            out.minor_page_faults
        );
        assert!(out.max_rss_bytes > 0);
        #[cfg(not(target_os = "linux"))]
        assert!(out.hardware_perf.is_none());
    }
}
