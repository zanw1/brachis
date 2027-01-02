//! Benchmark isolation, host load gating, cross-process lease locking, Docker resource flags,
//! and optional hardware performance counter probing.

use crate::error::{BrachisError, Result};
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static DOCKER_CPUSET_SUPPORT_CACHE: OnceLock<bool> = OnceLock::new();

/// Scope determining where multi-slot benchmark pool lock files reside.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LockScope {
    /// Shared across all runs on the host (derived from `resolve_lock_path`).
    #[default]
    GlobalPool,
    /// Scoped inside each run's `state_dir` for isolated parallel workspaces.
    PerStateDir,
}

/// Configuration for host isolation, benchmark serialization, and container resource limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IsolationConfig {
    /// Whether benchmarks coordinate via the tiered lock pool / [`GlobalBenchmarkLease`].
    pub exclusive_benchmark: bool,
    /// Optional explicit filesystem path for the cross-process benchmark lock file.
    pub global_lock_path: Option<PathBuf>,
    /// Maximum seconds to queue for a benchmark lock lease before timing out (default `600`).
    pub lock_wait_secs: u64,
    /// Concurrent slot count for fast/screen benchmarks (`None` => `max(1, min(4, logical_cpus / 2))`).
    pub benchmark_slots: Option<usize>,
    /// Lock pool directory scope (`GlobalPool` default, or `PerStateDir`).
    pub lock_scope: LockScope,
    /// Maximum `load_1m / logical_cpus` ratio before backoff (`<= 0.0` disables).
    pub max_load_ratio: f64,
    /// Maximum seconds to wait for host load to settle below `max_load_ratio`.
    pub max_load_wait_secs: u64,
    /// Optional CPU pinning set (e.g. `"0"` or `"0-1"`) passed to Docker or Linux affinity.
    pub cpuset_cpus: Option<String>,
    /// Whether to probe Linux `perf_event_open` counters when permitted by the kernel.
    pub enable_linux_perf: bool,
    /// CPU quota passed to Docker `--cpus`.
    pub docker_cpus: f64,
    /// Memory limit in MiB passed to Docker `--memory` and `--memory-swap`.
    pub docker_memory_mb: u64,
    /// Process/PID limit passed to Docker `--pids-limit`.
    pub docker_pids_limit: u32,
}

impl Default for IsolationConfig {
    fn default() -> Self {
        Self {
            exclusive_benchmark: true,
            global_lock_path: None,
            lock_wait_secs: 600,
            benchmark_slots: None,
            lock_scope: LockScope::GlobalPool,
            max_load_ratio: 1.25,
            max_load_wait_secs: 30,
            cpuset_cpus: None,
            enable_linux_perf: false,
            docker_cpus: 1.0,
            docker_memory_mb: 512,
            docker_pids_limit: 128,
        }
    }
}

impl IsolationConfig {
    /// Resolves effective concurrent fast-tier benchmark slot count:
    /// `benchmark_slots.unwrap_or_else(|| (logical_cpus / 2).clamp(1, 4)).max(1)`.
    #[must_use]
    pub fn effective_benchmark_slots(&self) -> usize {
        if let Some(explicit) = self.benchmark_slots {
            return explicit.max(1);
        }
        let logical = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        (logical / 2).clamp(1, 4)
    }

    /// Resolves effective lock queueing timeout from `lock_wait_secs` (clamped `>= 1s`).
    #[must_use]
    pub fn effective_lock_wait(&self) -> Duration {
        Duration::from_secs(self.lock_wait_secs.max(1))
    }
}

/// Resolves the lock path (`BRACHIS_BENCH_LOCK_PATH` / legacy `EVOLVE_BENCH_LOCK_PATH` -> `cfg.global_lock_path` -> `$HOME/.brachis/locks/global_benchmark.lock` -> temp dir).
#[must_use]
pub fn resolve_lock_path(cfg: &IsolationConfig) -> PathBuf {
    let env_override = std::env::var_os("BRACHIS_BENCH_LOCK_PATH")
        .or_else(|| std::env::var_os("EVOLVE_BENCH_LOCK_PATH"));
    let home_dir = std::env::var_os("HOME");
    resolve_lock_path_from(env_override.as_deref(), cfg, home_dir.as_deref())
}

fn resolve_lock_path_from(
    env_override: Option<&OsStr>,
    cfg: &IsolationConfig,
    home_dir: Option<&OsStr>,
) -> PathBuf {
    if let Some(val) = env_override.filter(|s| !s.is_empty()) {
        return PathBuf::from(val);
    }
    if let Some(explicit) = cfg
        .global_lock_path
        .as_ref()
        .filter(|p| !p.as_os_str().is_empty())
    {
        return explicit.clone();
    }
    if let Some(home) = home_dir.filter(|s| !s.is_empty()) {
        return PathBuf::from(home).join(".brachis/locks/global_benchmark.lock");
    }
    std::env::temp_dir().join("evolve-locks/global_benchmark.lock")
}

/// RAII cross-process advisory file lock backed by `libc::flock` (`LOCK_EX | LOCK_NB`).
/// Keeps the underlying [`File`] descriptor open until [`Drop`], where `LOCK_UN` is released.
#[derive(Debug)]
pub struct GlobalBenchmarkLease {
    file: File,
    path: PathBuf,
}

impl GlobalBenchmarkLease {
    /// Returns the filesystem path of the acquired lock file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Acquires an exclusive advisory benchmark lock at `path`, polling with jittered sleep up to `timeout`.
    pub fn acquire(path: &Path, timeout: Duration) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| BrachisError::io_path(parent, err))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(|err| BrachisError::io_path(path, err))?;

        let fd = file.as_raw_fd();
        let deadline = Instant::now() + timeout;
        let mut jitter_state = seed_jitter(fd);

        loop {
            // SAFETY: `fd` is a valid open file descriptor owned by `file`.
            if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } == 0 {
                return Ok(Self {
                    file,
                    path: path.to_path_buf(),
                });
            }
            let err = std::io::Error::last_os_error();
            let raw = err.raw_os_error();
            if raw == Some(libc::EINTR) {
                continue;
            }
            if err.kind() != std::io::ErrorKind::WouldBlock
                && !matches!(raw, Some(libc::EWOULDBLOCK))
            {
                return Err(BrachisError::io_path(path, err));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(BrachisError::Timeout(
                    u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
                ));
            }
            std::thread::sleep(
                jittered_duration(&mut jitter_state, 5, 25)
                    .min(deadline.saturating_duration_since(now)),
            );
        }
    }

    /// Async wrapper around [`Self::acquire`] executed via `tokio::task::spawn_blocking`.
    pub async fn acquire_async(path: &Path, timeout: Duration) -> Result<Self> {
        let owned_path = path.to_path_buf();
        tokio::task::spawn_blocking(move || Self::acquire(&owned_path, timeout))
            .await
            .map_err(|err| BrachisError::Internal(format!("benchmark lock task failed: {err}")))?
    }
}

impl Drop for GlobalBenchmarkLease {
    fn drop(&mut self) {
        // SAFETY: `self.file` remains open until after `Drop::drop` returns.
        if unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) } != 0 {
            let err = std::io::Error::last_os_error();
            tracing::warn!(path = %self.path.display(), error = %err, "failed to release benchmark flock");
        }
    }
}

/// Snapshot of host CPU load average and backoff state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostLoadSnapshot {
    /// 1-minute system load average reported by `libc::getloadavg`.
    pub load_1m: f64,
    /// Logical CPU count reported by `std::thread::available_parallelism`.
    pub logical_cpus: usize,
    /// Normalized load ratio (`load_1m / logical_cpus`).
    pub load_ratio: f64,
    /// Total milliseconds spent waiting for host load to settle.
    pub waited_ms: u64,
    /// Whether host load still exceeded `max_load_ratio` when waiting terminated.
    pub overloaded: bool,
}

/// Samples the current host 1-minute load average and logical CPU count.
#[must_use]
pub fn sample_host_load() -> HostLoadSnapshot {
    let mut loads = [0.0_f64; 1];
    // SAFETY: `loads` is a valid 1-element `f64` array and `nelem` is 1.
    let rc = unsafe { libc::getloadavg(loads.as_mut_ptr(), 1) };
    let load_1m = if rc >= 1 && loads[0].is_finite() && loads[0] >= 0.0 {
        loads[0]
    } else {
        0.0
    };
    let logical_cpus = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .max(1);
    let cpu_count = f64::from(u32::try_from(logical_cpus).unwrap_or(u32::MAX));
    HostLoadSnapshot {
        load_1m,
        logical_cpus,
        load_ratio: load_1m / cpu_count,
        waited_ms: 0,
        overloaded: false,
    }
}

/// Waits with bounded jittered backoff until `load_ratio <= cfg.max_load_ratio` or `max_load_wait_secs` elapses.
#[must_use]
pub fn wait_for_host_load(cfg: &IsolationConfig) -> HostLoadSnapshot {
    let mut snapshot = sample_host_load();
    if !cfg.max_load_ratio.is_finite() || cfg.max_load_ratio <= 0.0 {
        return snapshot;
    }

    let start = Instant::now();
    let max_wait = Duration::from_secs(cfg.max_load_wait_secs);
    let mut jitter_state = seed_jitter(i32::try_from(snapshot.logical_cpus).unwrap_or(1));

    while snapshot.load_ratio > cfg.max_load_ratio {
        let elapsed = start.elapsed();
        if elapsed >= max_wait {
            snapshot.waited_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
            snapshot.overloaded = true;
            return snapshot;
        }
        std::thread::sleep(
            jittered_duration(&mut jitter_state, 200, 800).min(max_wait.saturating_sub(elapsed)),
        );
        snapshot = sample_host_load();
    }

    snapshot.waited_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    snapshot.overloaded = false;
    snapshot
}

/// Typed builder for Docker CPU, memory, PID, and cpuset resource flags.
#[derive(Debug, Clone, PartialEq)]
pub struct DockerResourceFlags {
    /// CPU quota passed to `--cpus`.
    pub cpus: f64,
    /// Memory limit in MiB passed to `--memory` and `--memory-swap`.
    pub memory_mb: u64,
    /// Optional PID limit passed to `--pids-limit`.
    pub pids_limit: Option<u32>,
    /// Optional CPU set passed to `--cpuset-cpus` when supported.
    pub cpuset_cpus: Option<String>,
    /// Whether the local Docker daemon supports `--cpuset-cpus`.
    pub cpuset_supported: bool,
}

impl DockerResourceFlags {
    /// Builds [`DockerResourceFlags`] from an [`IsolationConfig`] and probed cpuset support.
    #[must_use]
    pub fn from_config(cfg: &IsolationConfig, cpuset_supported: bool) -> Self {
        Self {
            cpus: cfg.docker_cpus,
            memory_mb: cfg.docker_memory_mb,
            pids_limit: Some(cfg.docker_pids_limit),
            cpuset_cpus: cfg.cpuset_cpus.clone(),
            cpuset_supported,
        }
    }

    /// Renders CLI resource flags for `docker run`.
    #[must_use]
    pub fn to_args(&self) -> Vec<String> {
        docker_resource_args(
            self.cpus,
            self.memory_mb,
            self.pids_limit,
            self.cpuset_cpus.as_deref(),
            self.cpuset_supported,
        )
    }
}

/// Formats Docker CLI resource flags (`--cpus`, `--memory`, `--memory-swap`, `--pids-limit`,
/// and conditionally `--cpuset-cpus`).
#[must_use]
pub fn docker_resource_args(
    cpus: f64,
    memory_mb: u64,
    pids_limit: Option<u32>,
    cpuset_cpus: Option<&str>,
    cpuset_supported: bool,
) -> Vec<String> {
    let safe_cpus = if cpus.is_finite() { cpus.max(0.1) } else { 1.0 };
    let safe_mem = memory_mb.max(64);
    let mut args = vec![
        format!("--cpus={safe_cpus:.2}"),
        format!("--memory={safe_mem}m"),
        format!("--memory-swap={safe_mem}m"),
    ];
    if let Some(pids) = pids_limit {
        args.push(format!("--pids-limit={}", pids.max(1)));
    }
    if cpuset_supported && let Some(cpuset) = cpuset_cpus.map(str::trim).filter(|s| !s.is_empty()) {
        args.push(format!("--cpuset-cpus={cpuset}"));
    }
    args
}

/// Probes (with process-wide `OnceLock` caching) whether the Docker daemon reports cpuset support.
#[must_use]
pub fn probe_docker_cpuset_support() -> bool {
    *DOCKER_CPUSET_SUPPORT_CACHE.get_or_init(|| {
        Command::new("docker")
            .args(["info", "--format", "{{.Cpuset}}"])
            .output()
            .map_err(|err| tracing::debug!(error = %err, "docker cpuset probe failed to spawn"))
            .is_ok_and(|out| {
                out.status.success()
                    && String::from_utf8_lossy(&out.stdout)
                        .trim()
                        .eq_ignore_ascii_case("true")
            })
    })
}

/// Optional hardware performance counter and cgroup isolation snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwarePerfSnapshot {
    /// Retired instructions counter if available.
    pub instructions: Option<u64>,
    /// CPU cycles counter if available.
    pub cycles: Option<u64>,
    /// Page faults observed via hardware/software counter if available.
    pub page_faults: Option<u64>,
    /// Cgroup unified hierarchy `cpuset.cpus.partition` mode (e.g. `"isolated"` or `"member"`).
    pub cgroup_partition: Option<String>,
    /// Name of the active perf collection backend (`"perf_event_open"` or `"unsupported"`).
    pub backend: String,
}

/// Returns a safe fallback [`HardwarePerfSnapshot`] when hardware perf counters are unsupported.
#[must_use]
pub fn unsupported_perf_snapshot() -> HardwarePerfSnapshot {
    HardwarePerfSnapshot {
        backend: "unsupported".to_owned(),
        ..HardwarePerfSnapshot::default()
    }
}

/// Detects the current process's cgroup unified `cpuset.cpus.partition` setting on Linux.
#[must_use]
pub fn detect_cgroup_partition() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        detect_cgroup_partition_in(Path::new("/proc/self/cgroup"), Path::new("/sys/fs/cgroup"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// `perf_event_attr.flags` bitmask for Linux child-process measurement:
/// `disabled (0) | inherit (1) | exclude_kernel (5) | exclude_hv (6) | enable_on_exec (12)`.
pub const LINUX_CHILD_PERF_ATTR_FLAGS: u64 = (1 << 0) | (1 << 1) | (1 << 5) | (1 << 6) | (1 << 12);

/// Capability check returning `true` iff Linux `perf_event_open` can be opened for user-space
/// counters in the current kernel/security context. Does not fabricate host counter readings.
#[must_use]
pub fn probe_linux_perf_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `libc::geteuid()` has no preconditions and always succeeds.
        if unsafe { libc::geteuid() } != 0
            && !fs::read_to_string("/proc/sys/kernel/perf_event_paranoid")
                .ok()
                .and_then(|s| s.trim().parse::<i32>().ok())
                .is_some_and(|lvl| lvl <= 2)
        {
            return false;
        }
        let strict_seccomp = fs::read_to_string("/proc/self/status").ok().and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("Seccomp:"))
                .and_then(|v| v.trim().parse::<u8>().ok())
        }) == Some(1);
        if strict_seccomp {
            return false;
        }
        // Capability probe only: open disabled, verify fd >= 0, close immediately without reading.
        open_perf_event_fd(
            0,
            0,
            1,
            (1 << 0) | (1 << 5) | (1 << 6), // disabled | exclude_kernel | exclude_hv
        )
        .is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Active Linux `perf_event_open` counter descriptors attached to a child process execution window
/// (`disabled=1, inherit=1, enable_on_exec=1, exclude_kernel=1, exclude_hv=1`), read after `wait4`.
#[derive(Debug)]
pub struct LinuxChildPerfCounters {
    #[cfg(target_os = "linux")]
    instructions_fd: Option<File>,
    #[cfg(target_os = "linux")]
    cycles_fd: Option<File>,
    #[cfg(target_os = "linux")]
    page_faults_fd: Option<File>,
}

impl LinuxChildPerfCounters {
    /// Opens hardware/software perf counters targeting child process `pid` with
    /// `disabled=1, inherit=1, enable_on_exec=1, exclude_kernel=1, exclude_hv=1` WITHOUT
    /// enabling immediately. Use when the child is paused before `execve` (e.g., via a
    /// pre-exec start-barrier pipe) so the kernel atomically enables counters on `exec`
    /// with zero missed instructions.
    #[must_use]
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub fn open_for_child_before_exec(pid: libc::pid_t) -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            if pid <= 0 || !probe_linux_perf_available() {
                return None;
            }
            // PERF_TYPE_HARDWARE=0 (INSTRUCTIONS=1, CPU_CYCLES=0), PERF_TYPE_SOFTWARE=1 (PAGE_FAULTS=2).
            let instructions_fd = open_perf_event_fd(pid, 0, 1, LINUX_CHILD_PERF_ATTR_FLAGS);
            let cycles_fd = open_perf_event_fd(pid, 0, 0, LINUX_CHILD_PERF_ATTR_FLAGS);
            let page_faults_fd = open_perf_event_fd(pid, 1, 2, LINUX_CHILD_PERF_ATTR_FLAGS);
            if instructions_fd.is_none() && cycles_fd.is_none() && page_faults_fd.is_none() {
                return None;
            }
            Some(Self {
                instructions_fd,
                cycles_fd,
                page_faults_fd,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// Opens and immediately enables hardware/software perf counters targeting an already-running
    /// child process `pid`. Returns `None` on non-Linux hosts, invalid PIDs, or when unavailable.
    #[must_use]
    pub fn open_for_child(pid: libc::pid_t) -> Option<Self> {
        let counters = Self::open_for_child_before_exec(pid)?;
        #[cfg(target_os = "linux")]
        for fd in [
            &counters.instructions_fd,
            &counters.cycles_fd,
            &counters.page_faults_fd,
        ]
        .into_iter()
        .flatten()
        {
            reset_and_enable_perf_fd(fd);
        }
        Some(counters)
    }

    /// Disables and reads 64-bit counter totals AFTER child `wait4` completes.
    #[must_use]
    pub fn read_after_wait(self) -> HardwarePerfSnapshot {
        #[cfg(target_os = "linux")]
        {
            let instructions = self
                .instructions_fd
                .as_ref()
                .and_then(disable_and_read_perf_fd);
            let cycles = self.cycles_fd.as_ref().and_then(disable_and_read_perf_fd);
            let page_faults = self
                .page_faults_fd
                .as_ref()
                .and_then(disable_and_read_perf_fd);
            HardwarePerfSnapshot {
                instructions,
                cycles,
                page_faults,
                cgroup_partition: detect_cgroup_partition(),
                backend: "perf_event_open".to_owned(),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            unsupported_perf_snapshot()
        }
    }
}

/// Probes hardware performance counter capability and cgroup partition info according to `cfg`.
#[must_use]
#[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
pub fn sample_hardware_perf(cfg: &IsolationConfig) -> HardwarePerfSnapshot {
    #[cfg(target_os = "linux")]
    {
        sample_linux_hardware_perf(cfg)
    }
    #[cfg(not(target_os = "linux"))]
    {
        unsupported_perf_snapshot()
    }
}

#[cfg(any(target_os = "linux", test))]
fn detect_cgroup_partition_in(proc_cgroup_path: &Path, cgroup_root: &Path) -> Option<String> {
    let raw = fs::read_to_string(proc_cgroup_path).ok()?;
    let rel = raw
        .lines()
        .find_map(|line| line.strip_prefix("0::"))
        .map(|p| p.trim().trim_start_matches('/'))?;
    let base = if rel.is_empty() {
        cgroup_root.to_path_buf()
    } else {
        cgroup_root.join(rel)
    };
    let content = fs::read_to_string(base.join("cpuset.cpus.partition")).ok()?;
    let trimmed = content.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

#[cfg(target_os = "linux")]
fn sample_linux_hardware_perf(cfg: &IsolationConfig) -> HardwarePerfSnapshot {
    let cgroup_partition = detect_cgroup_partition();
    if cfg.enable_linux_perf && probe_linux_perf_available() {
        return HardwarePerfSnapshot {
            instructions: None,
            cycles: None,
            page_faults: None,
            cgroup_partition,
            backend: "perf_event_open".to_owned(),
        };
    }
    let mut snap = unsupported_perf_snapshot();
    snap.cgroup_partition = cgroup_partition;
    snap
}

#[cfg(target_os = "linux")]
const PERF_EVENT_IOC_ENABLE: libc::c_ulong = 0x2400;
#[cfg(target_os = "linux")]
const PERF_EVENT_IOC_DISABLE: libc::c_ulong = 0x2401;
#[cfg(target_os = "linux")]
const PERF_EVENT_IOC_RESET: libc::c_ulong = 0x2403;

#[cfg(target_os = "linux")]
#[repr(C)]
struct PerfEventAttr {
    kind: u32,
    size: u32,
    config: u64,
    // Layout: [sample_period_or_freq, sample_type, read_format, flags, ...remaining ABI fields].
    rest: [u64; 14],
}

#[cfg(target_os = "linux")]
fn open_perf_event_fd(pid: libc::pid_t, kind: u32, config: u64, flags: u64) -> Option<File> {
    use std::os::fd::FromRawFd;

    let mut attr = PerfEventAttr {
        kind,
        size: u32::try_from(std::mem::size_of::<PerfEventAttr>()).ok()?,
        config,
        rest: [0_u64; 14],
    };
    attr.rest[3] = flags;
    // SAFETY: `attr` matches kernel ABI size; `PERF_FLAG_FD_CLOEXEC = 8`.
    let raw_fd =
        unsafe { libc::syscall(libc::SYS_perf_event_open, &attr, pid, -1_i32, -1_i32, 8_u64) };
    if raw_fd < 0 {
        let err = std::io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(
                libc::EACCES
                    | libc::ENOSYS
                    | libc::EPERM
                    | libc::ENOENT
                    | libc::EOPNOTSUPP
                    | libc::ESRCH
            )
        ) {
            tracing::debug!(pid, error = %err, "linux perf_event_open unavailable");
        }
        return None;
    }
    let fd = i32::try_from(raw_fd).ok()?;
    // SAFETY: `fd` is a freshly opened valid descriptor owned solely by the returned `File`.
    Some(unsafe { File::from_raw_fd(fd) })
}

#[cfg(target_os = "linux")]
fn reset_and_enable_perf_fd(file: &File) {
    let fd = file.as_raw_fd();
    // SAFETY: `fd` is a valid `perf_event_open` descriptor owned by `file`.
    if unsafe { libc::ioctl(fd, PERF_EVENT_IOC_RESET, 0_i32) } != 0 {
        tracing::debug!(error = %std::io::Error::last_os_error(), "perf_event reset ioctl failed");
    }
    // SAFETY: `fd` is a valid `perf_event_open` descriptor owned by `file`.
    if unsafe { libc::ioctl(fd, PERF_EVENT_IOC_ENABLE, 0_i32) } != 0 {
        tracing::debug!(error = %std::io::Error::last_os_error(), "perf_event enable ioctl failed");
    }
}

#[cfg(target_os = "linux")]
fn disable_and_read_perf_fd(file: &File) -> Option<u64> {
    let fd = file.as_raw_fd();
    // SAFETY: `fd` is a valid `perf_event_open` descriptor owned by `file`.
    if unsafe { libc::ioctl(fd, PERF_EVENT_IOC_DISABLE, 0_i32) } != 0 {
        tracing::debug!(error = %std::io::Error::last_os_error(), "perf_event disable ioctl failed");
    }
    let mut count = 0_u64;
    // SAFETY: `count` is a valid 8-byte buffer for `read(2)`.
    let nread = unsafe { libc::read(fd, (&raw mut count).cast(), 8) };
    (nread == 8).then_some(count)
}

fn seed_jitter(salt: i32) -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u64, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
    let pid = u64::from(std::process::id());
    nanos ^ (pid << 16) ^ u64::from(salt.cast_unsigned()).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn jittered_duration(state: &mut u64, min_ms: u64, max_ms: u64) -> Duration {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let span = max_ms.saturating_sub(min_ms).saturating_add(1);
    Duration::from_millis(min_ms.saturating_add(if span > 0 { z % span } else { 0 }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use uuid::Uuid;

    struct CleanupDir(PathBuf);
    impl CleanupDir {
        fn new(label: &str) -> Self {
            Self(
                std::env::temp_dir()
                    .join(format!("evolve-iso-{label}-{}", Uuid::now_v7().simple())),
            )
        }
    }
    impl Drop for CleanupDir {
        fn drop(&mut self) {
            if let Err(err) = fs::remove_dir_all(&self.0) {
                tracing::debug!(error = %err, "cleanup temp test dir");
            }
        }
    }

    #[test]
    fn isolation_config_serde_defaults() {
        let empty: IsolationConfig = serde_json::from_str("{}").expect("empty json");
        assert_eq!(empty, IsolationConfig::default());
        assert!(empty.exclusive_benchmark && !empty.enable_linux_perf);
        assert!((empty.max_load_ratio - 1.25).abs() < f64::EPSILON);
        assert_eq!(empty.max_load_wait_secs, 30);
        assert_eq!(empty.lock_wait_secs, 600);
        assert_eq!(empty.benchmark_slots, None);
        assert_eq!(empty.lock_scope, LockScope::GlobalPool);
        assert!((1..=4).contains(&empty.effective_benchmark_slots()));
        assert_eq!(empty.docker_memory_mb, 512);
        assert_eq!(empty.docker_pids_limit, 128);
        let partial: IsolationConfig = serde_json::from_str(
            r#"{"exclusive_benchmark": false, "cpuset_cpus": "0-1", "docker_memory_mb": 1024}"#,
        )
        .expect("partial json");
        assert!(!partial.exclusive_benchmark && partial.cpuset_cpus.as_deref() == Some("0-1"));
        assert_eq!(partial.docker_memory_mb, 1024);
        assert_eq!(partial.docker_pids_limit, 128);
    }

    #[test]
    fn lock_path_resolution_precedence() {
        let cfg = IsolationConfig {
            global_lock_path: Some(PathBuf::from("/custom/cfg.lock")),
            ..IsolationConfig::default()
        };
        let home = OsStr::new("/home/tester");
        assert_eq!(
            resolve_lock_path_from(Some(OsStr::new("/env/a.lock")), &cfg, Some(home)),
            PathBuf::from("/env/a.lock")
        );
        assert_eq!(
            resolve_lock_path_from(Some(OsStr::new("")), &cfg, Some(home)),
            PathBuf::from("/custom/cfg.lock")
        );
        let def = IsolationConfig::default();
        assert_eq!(
            resolve_lock_path_from(None, &def, Some(home)),
            PathBuf::from("/home/tester/.brachis/locks/global_benchmark.lock")
        );
        assert_eq!(
            resolve_lock_path_from(None, &def, None),
            std::env::temp_dir().join("evolve-locks/global_benchmark.lock")
        );
        assert!(!resolve_lock_path(&cfg).as_os_str().is_empty());
    }

    #[tokio::test]
    async fn global_benchmark_lease_serializes_concurrent_async_callers() {
        let dir = CleanupDir::new("async-mutex");
        let lock_path = dir.0.join("bench.lock");
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..2 {
            let (p, a, m) = (
                lock_path.clone(),
                Arc::clone(&active),
                Arc::clone(&max_active),
            );
            handles.push(tokio::spawn(async move {
                let lease = GlobalBenchmarkLease::acquire_async(&p, Duration::from_secs(5))
                    .await
                    .expect("acquire async lease");
                assert_eq!(lease.path(), p.as_path());
                let cur = a.fetch_add(1, Ordering::SeqCst) + 1;
                m.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(60)).await;
                a.fetch_sub(1, Ordering::SeqCst);
                drop(lease);
            }));
        }
        for h in handles {
            h.await.expect("worker join");
        }
        assert_eq!(
            (
                max_active.load(Ordering::SeqCst),
                active.load(Ordering::SeqCst)
            ),
            (1, 0)
        );
    }

    #[test]
    fn global_benchmark_lease_timeout_and_reacquire() {
        let dir = CleanupDir::new("timeout");
        let lock_path = dir.0.join("bench.lock");
        let first =
            GlobalBenchmarkLease::acquire(&lock_path, Duration::from_secs(1)).expect("first lease");
        let blocked = GlobalBenchmarkLease::acquire(&lock_path, Duration::from_millis(40));
        assert!(matches!(blocked, Err(BrachisError::Timeout(_))));
        drop(first);
        let reacquired = GlobalBenchmarkLease::acquire(&lock_path, Duration::from_secs(1))
            .expect("reacquire after drop");
        drop(reacquired);
    }

    #[test]
    fn host_load_sampling_is_positive_and_wait_respects_thresholds() {
        let snap = sample_host_load();
        assert!(snap.logical_cpus >= 1 && snap.load_1m >= 0.0 && snap.load_ratio >= 0.0);
        assert!(snap.load_1m.is_finite() && snap.load_ratio.is_finite());
        assert!(!snap.overloaded && snap.waited_ms == 0);
        assert!(
            !wait_for_host_load(&IsolationConfig {
                max_load_ratio: 1_000_000.0,
                ..Default::default()
            })
            .overloaded
        );
        assert!(
            !wait_for_host_load(&IsolationConfig {
                max_load_ratio: 0.0,
                ..Default::default()
            })
            .overloaded
        );
    }

    #[test]
    fn docker_resource_args_with_and_without_cpuset() {
        assert_eq!(
            docker_resource_args(2.0, 1024, Some(64), Some("0-1"), false).join(" "),
            "--cpus=2.00 --memory=1024m --memory-swap=1024m --pids-limit=64"
        );
        assert_eq!(
            docker_resource_args(1.5, 512, Some(128), Some("0,2"), true).join(" "),
            "--cpus=1.50 --memory=512m --memory-swap=512m --pids-limit=128 --cpuset-cpus=0,2"
        );
        let cfg = IsolationConfig {
            docker_memory_mb: 256,
            docker_pids_limit: 32,
            cpuset_cpus: Some("0".into()),
            ..Default::default()
        };
        assert_eq!(
            DockerResourceFlags::from_config(&cfg, true)
                .to_args()
                .join(" "),
            "--cpus=1.00 --memory=256m --memory-swap=256m --pids-limit=32 --cpuset-cpus=0"
        );
    }

    #[test]
    fn hardware_perf_fallback_and_cgroup_partition_parser() {
        let fallback = unsupported_perf_snapshot();
        assert_eq!(fallback.backend, "unsupported");
        assert!(
            fallback.instructions.is_none()
                && fallback.cycles.is_none()
                && fallback.page_faults.is_none()
        );
        assert_eq!(
            sample_hardware_perf(&IsolationConfig::default()).backend,
            "unsupported"
        );

        let dir = CleanupDir::new("cgroup");
        let proc_cgroup = dir.0.join("proc_cgroup");
        let slice_dir = dir.0.join("cgroup_root/user.slice/bench.scope");
        fs::create_dir_all(&slice_dir).expect("create cgroup dirs");
        fs::write(&proc_cgroup, "0::/user.slice/bench.scope\n").expect("write proc cgroup");
        fs::write(slice_dir.join("cpuset.cpus.partition"), "isolated\n").expect("write partition");
        assert_eq!(
            detect_cgroup_partition_in(&proc_cgroup, &dir.0.join("cgroup_root")).as_deref(),
            Some("isolated")
        );
        // Verify child perf attribute flags encode disabled, inherit, exclude_kernel, exclude_hv, enable_on_exec.
        assert_eq!(
            LINUX_CHILD_PERF_ATTR_FLAGS,
            (1 << 0) | (1 << 1) | (1 << 5) | (1 << 6) | (1 << 12)
        );
        assert!(LinuxChildPerfCounters::open_for_child(0).is_none());
        #[cfg(not(target_os = "linux"))]
        assert!(!probe_linux_perf_available());
    }
}
