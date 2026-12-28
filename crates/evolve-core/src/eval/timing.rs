//! Process-group isolated execution with exact `libc::wait4` CPU timing and null-entry calibration.
use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, Semaphore};
use crate::error::{EvolveError, Result};
use crate::eval::sandbox::{self, SandboxProfile};

/// Execution specification passed to [`run_timed_process_blocking`].
#[derive(Debug, Clone)]
pub struct ProcessSpec {
    pub program: String, pub args: Vec<String>, pub cwd: Option<PathBuf>,
    pub env: Vec<(String, String)>, pub env_clear: bool, pub stdin_bytes: Option<Vec<u8>>,
    pub timeout: Duration, pub grace_period: Duration, pub max_memory_bytes: Option<u64>,
    pub max_capture_bytes: usize, pub sandbox: Option<SandboxProfile>, pub rlimits: RlimitConfig,
}
impl ProcessSpec {
    /// Builds a default [`ProcessSpec`] for the given executable and arguments.
    pub fn new(program: impl Into<String>, args: Vec<String>) -> Self {
        Self { program: program.into(), args, cwd: None, env: Vec::new(), env_clear: false, stdin_bytes: None, timeout: Duration::from_secs(30), grace_period: Duration::from_millis(150), max_memory_bytes: None, max_capture_bytes: 512 * 1024, sandbox: None, rlimits: RlimitConfig::default() }
    }
}

/// Optional POSIX resource limits applied in child `pre_exec` (skip `RLIMIT_AS` on macOS).
#[derive(Debug, Clone, Default)]
pub struct RlimitConfig { pub cpu_secs: Option<u64>, pub nofile: Option<u64>, pub address_space_bytes: Option<u64> }

/// Exact kernel-reported CPU and memory metrics captured via `libc::wait4`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimedOutput {
    pub exit_code: Option<i32>, pub signal: Option<i32>, pub timed_out: bool, pub memory_exceeded: bool,
    pub wall_time_us: u64, pub user_cpu_us: u64, pub sys_cpu_us: u64, pub total_cpu_us: u64,
    pub max_rss_bytes: u64, pub stdout: Vec<u8>, pub stderr: Vec<u8>,
    pub stdout_truncated: bool, pub stderr_truncated: bool, pub sandbox_warning: Option<String>,
}
impl TimedOutput {
    /// Computes net CPU microseconds after subtracting a null-entry calibration baseline.
    pub fn net_cpu_us(&self, null_entry_us: u64) -> u64 { self.total_cpu_us.saturating_sub(null_entry_us) }
    /// Returns `true` if the child exited cleanly with code 0 and without timeout/OOM kill.
    pub fn succeeded(&self) -> bool { !self.timed_out && !self.memory_exceeded && self.exit_code == Some(0) }
}

/// Normalizes `rusage.ru_maxrss` across Unix platforms (Linux reports KiB, macOS reports bytes).
#[inline]
pub fn normalize_max_rss_bytes(raw_maxrss: libc::c_long) -> u64 {
    if raw_maxrss <= 0 { return 0; }
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "tvos", target_os = "watchos"))]
    { raw_maxrss as u64 }
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos", target_os = "watchos")))]
    { (raw_maxrss as u64).saturating_mul(1024) }
}

/// Extracts `(user_us, sys_us, total_us)` from a `libc::rusage` struct.
#[inline]
pub fn rusage_cpu_us(rusage: &libc::rusage) -> (u64, u64, u64) {
    let us = |tv: libc::timeval| (tv.tv_sec.max(0) as u64).saturating_mul(1_000_000).saturating_add(tv.tv_usec.max(0) as u64);
    let (u, s) = (us(rusage.ru_utime), us(rusage.ru_stime));
    (u, s, u.saturating_add(s))
}

struct ProcessGroupGuard { pid: libc::pid_t, reaped: bool, rusage: libc::rusage, status: libc::c_int }
impl ProcessGroupGuard {
    fn new(pid: libc::pid_t) -> Self {
        // SAFETY: `libc::rusage` is plain C POD where zero-initialization is valid.
        Self { pid, reaped: false, rusage: unsafe { std::mem::zeroed() }, status: 0 }
    }
    fn try_reap(&mut self) -> Result<bool> {
        while !self.reaped {
            // SAFETY: valid pid and aligned mutable pointers.
            let rc = unsafe { libc::wait4(self.pid, &mut self.status, libc::WNOHANG, &mut self.rusage) };
            if rc == 0 { return Ok(false); }
            if rc == self.pid { self.reaped = true; return Ok(true); }
            let err = std::io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(libc::ECHILD) => { self.reaped = true; return Ok(true); }
                _ => return Err(EvolveError::Evaluation(format!("wait4(WNOHANG) failed for pid {}: {err}", self.pid))),
            }
        }
        Ok(true)
    }
    fn kill_group_and_reap(&mut self, grace: Duration) {
        if self.reaped { return; }
        // Keep leader un-reaped until after SIGKILL so its PGID cannot be recycled.
        unsafe { let _ = libc::killpg(self.pid, libc::SIGTERM); }
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline { thread::sleep(Duration::from_millis(5).min(deadline.saturating_duration_since(Instant::now()))); }
        unsafe { let _ = libc::killpg(self.pid, libc::SIGKILL); }
        self.reap_blocking();
    }
    fn reap_blocking(&mut self) {
        while !self.reaped {
            let rc = unsafe { libc::wait4(self.pid, &mut self.status, 0, &mut self.rusage) };
            if rc == self.pid || (rc < 0 && std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR)) { self.reaped = true; }
        }
    }
}
impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        if !self.reaped { unsafe { let _ = libc::killpg(self.pid, libc::SIGKILL); } self.reap_blocking(); }
    }
}

/// Spawns and measures a child process synchronously via `std::process::Command` + `libc::wait4`.
pub fn run_timed_process_blocking(spec: &ProcessSpec) -> Result<TimedOutput> {
    let (program, args, sandbox_warning) = match &spec.sandbox {
        Some(p) => sandbox::wrap_command(&spec.program, &spec.args, p)?,
        None => (spec.program.clone(), spec.args.clone(), None),
    };
    let mut cmd = Command::new(&program);
    cmd.args(&args).stdin(if spec.stdin_bytes.is_some() { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Some(ref cwd) = spec.cwd { cmd.current_dir(cwd); }
    if spec.env_clear { cmd.env_clear(); }
    for (k, v) in &spec.env { cmd.env(k, v); }
    let (cpu_lim, nofile_lim) = (spec.rlimits.cpu_secs, spec.rlimits.nofile);
    #[cfg(target_os = "linux")]
    let as_lim = spec.rlimits.address_space_bytes;
    // SAFETY: Async-signal-safe `pre_exec` copies only pure scalar integers.
    unsafe {
        cmd.pre_exec(move || {
            if libc::setpgid(0, 0) != 0 { return Err(std::io::Error::last_os_error()); }
            macro_rules! set_lim { ($res:expr, $val:expr) => { if let Some(v) = $val { let l = libc::rlimit { rlim_cur: v as libc::rlim_t, rlim_max: v as libc::rlim_t }; if libc::setrlimit($res, &l) != 0 { return Err(std::io::Error::last_os_error()); } } }; }
            set_lim!(libc::RLIMIT_CPU, cpu_lim);
            set_lim!(libc::RLIMIT_NOFILE, nofile_lim);
            #[cfg(target_os = "linux")]
            set_lim!(libc::RLIMIT_AS, as_lim);
            Ok(())
        });
    }
    let start = Instant::now();
    let mut child = cmd.spawn().map_err(|e| EvolveError::Evaluation(format!("failed to spawn {program}: {e}")))?;
    let pid = child.id() as libc::pid_t;
    unsafe { let _ = libc::setpgid(pid, pid); }
    let mut guard = ProcessGroupGuard::new(pid);
    let stdin_h = match (child.stdin.take(), spec.stdin_bytes.clone()) {
        (Some(mut s), Some(d)) => Some(thread::spawn(move || { let _ = s.write_all(&d); let _ = s.flush(); })),
        _ => None,
    };
    let cap = spec.max_capture_bytes;
    let stdout_h = child.stdout.take().map(|p| thread::spawn(move || read_capped(p, cap)));
    let stderr_h = child.stderr.take().map(|p| thread::spawn(move || read_capped(p, cap)));
    drop(child);

    let (mut timed_out, mut memory_exceeded, mut sleep) = (false, false, Duration::from_millis(1));
    while !guard.try_reap()? {
        if start.elapsed() >= spec.timeout { timed_out = true; guard.kill_group_and_reap(spec.grace_period); break; }
        if let Some(lim) = spec.max_memory_bytes && let Some(fp) = sandbox::query_process_memory_bytes(pid) && fp > lim {
            memory_exceeded = true; guard.kill_group_and_reap(spec.grace_period); break;
        }
        thread::sleep(sleep);
        sleep = (sleep * 2).min(Duration::from_millis(10));
    }
    let wall_time_us = start.elapsed().as_micros() as u64;
    let (user_cpu_us, sys_cpu_us, total_cpu_us) = rusage_cpu_us(&guard.rusage);
    let exit_code = libc::WIFEXITED(guard.status).then(|| libc::WEXITSTATUS(guard.status));
    let signal = libc::WIFSIGNALED(guard.status).then(|| libc::WTERMSIG(guard.status));
    if let Some(h) = stdin_h { let _ = h.join(); }
    let (stdout, stdout_truncated) = stdout_h.and_then(|h| h.join().ok()).unwrap_or_default();
    let (stderr, stderr_truncated) = stderr_h.and_then(|h| h.join().ok()).unwrap_or_default();
    Ok(TimedOutput { exit_code, signal, timed_out, memory_exceeded, wall_time_us, user_cpu_us, sys_cpu_us, total_cpu_us, max_rss_bytes: normalize_max_rss_bytes(guard.rusage.ru_maxrss), stdout, stderr, stdout_truncated, stderr_truncated, sandbox_warning })
}

fn read_capped<R: Read>(mut reader: R, max_bytes: usize) -> (Vec<u8>, bool) {
    let (mut out, mut buf, mut truncated) = (Vec::new(), [0u8; 8192], false);
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) if out.len() < max_bytes => { let take = (max_bytes - out.len()).min(n); out.extend_from_slice(&buf[..take]); truncated |= take < n; }
            Ok(_) => truncated = true,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    (out, truncated)
}

/// Async bounded wrapper executing [`run_timed_process_blocking`] under a `tokio::sync::Semaphore`.
#[derive(Clone)]
pub struct BoundedTimingRunner { permits: Arc<Semaphore>, calibrator: Arc<Mutex<NullCalibrator>> }
impl BoundedTimingRunner {
    /// Creates a runner capping concurrent child evaluations to `max_parallel`.
    pub fn new(max_parallel: usize) -> Self { Self { permits: Arc::new(Semaphore::new(max_parallel.max(1))), calibrator: Arc::new(Mutex::new(NullCalibrator::default())) } }
    /// Runs a process inside `spawn_blocking` guarded by the concurrency semaphore.
    pub async fn run(&self, spec: ProcessSpec) -> Result<TimedOutput> {
        let _permit = self.acquire_permit().await?;
        tokio::task::spawn_blocking(move || run_timed_process_blocking(&spec)).await.map_err(|e| EvolveError::Internal(format!("timed process join error: {e}")))?
    }
    /// Acquires a bounded concurrency permit for external `spawn_blocking` tasks.
    pub async fn acquire_permit(&self) -> Result<tokio::sync::OwnedSemaphorePermit> {
        Arc::clone(&self.permits).acquire_owned().await.map_err(|_| EvolveError::Cancelled("timing runner semaphore closed".into()))
    }
    /// Returns the cached or refreshed null-entry CPU baseline (microseconds) for `probe_spec`.
    pub async fn null_entry_baseline_us(&self, probe_spec: ProcessSpec) -> Result<u64> {
        let mut cal = self.calibrator.lock().await;
        if let Some(cached) = cal.cached_if_fresh() { return Ok(cached); }
        let repeats = cal.repeats;
        let _permit = self.permits.acquire().await.map_err(|_| EvolveError::Cancelled("timing runner semaphore closed".into()))?;
        let measured = tokio::task::spawn_blocking(move || measure_null_entry_us(&probe_spec, repeats)).await.map_err(|e| EvolveError::Internal(format!("calibration join error: {e}")))??;
        cal.record(measured);
        Ok(measured)
    }
}

/// Periodic null-entry baseline calibrator subtracting interpreter/runtime startup overhead.
#[derive(Debug, Clone)]
pub struct NullCalibrator { pub repeats: usize, pub recalibrate_every: u64, pub ttl: Duration, last_baseline_us: Option<u64>, last_calibrated_at: Option<Instant>, calls_since_calibration: u64 }
impl Default for NullCalibrator {
    fn default() -> Self { Self { repeats: 5, recalibrate_every: 25, ttl: Duration::from_secs(120), last_baseline_us: None, last_calibrated_at: None, calls_since_calibration: 0 } }
}
impl NullCalibrator {
    /// Returns the cached baseline if still within call-count and TTL bounds.
    pub fn cached_if_fresh(&mut self) -> Option<u64> {
        let (b, at) = (self.last_baseline_us?, self.last_calibrated_at?);
        (self.calls_since_calibration < self.recalibrate_every && at.elapsed() < self.ttl).then(|| { self.calls_since_calibration += 1; b })
    }
    /// Stores a newly calibrated baseline value.
    pub fn record(&mut self, baseline_us: u64) { self.last_baseline_us = Some(baseline_us); self.last_calibrated_at = Some(Instant::now()); self.calls_since_calibration = 1; }
}

/// Executes `probe` `repeats` times (after 1 warmup) and returns the minimum total CPU us.
pub fn measure_null_entry_us(probe: &ProcessSpec, repeats: usize) -> Result<u64> {
    let _ = run_timed_process_blocking(probe)?;
    let mut best = u64::MAX;
    for _ in 0..repeats.max(1) { best = best.min(run_timed_process_blocking(probe)?.total_cpu_us); }
    Ok(if best == u64::MAX { 0 } else { best })
}
