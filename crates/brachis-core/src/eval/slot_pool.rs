//! Tiered reader-writer and multi-slot benchmark lock pool with fair writer-priority queueing
//! and OS-specific thread QoS / CPU affinity tuning.
//!
//! Protocol (strictly acyclic lock hierarchy `gate.lock -> slot_k.lock -> host.lock`):
//! - `Smoke` / `Fast` (Screen) workers:
//!   `LOCK_SH(gate.lock)` -> non-blocking scan `LOCK_EX|LOCK_NB(slot_k.lock)`.
//!   If all slots are busy, drop `gate.lock` immediately, backoff sleep, and retry (NEVER holding
//!   `host.lock` or `gate.lock` while waiting for a slot). Once `slot_k.lock` is held, acquire
//!   `LOCK_SH(host.lock)` and release `gate.lock`.
//! - `Full` / `Holdout` / `Final` (Confirm) workers:
//!   `LOCK_EX(gate.lock)` -> `LOCK_EX(host.lock)` (writer-priority exclusive host isolation so a
//!   stream of fast-tier workers saturating slots cannot starve confirmation benchmarks).

use std::fs::{self, File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};
use crate::eval::isolation::{IsolationConfig, LockScope, resolve_lock_path, wait_for_host_load};
use crate::model::EvalTier;

/// Acquisition mode held by a [`BenchmarkSlotLease`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkLeaseMode {
    /// Concurrent bounded slot lease for Smoke / Screen / Fast tiers.
    SharedSlot { slot_index: usize },
    /// Exclusive whole-host lease for Confirm / Full / Holdout / Final tiers.
    ExclusiveHost,
}

/// Outcome of platform-specific thread QoS or CPU affinity tuning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadTuningOutcome {
    /// Tuning backend identifier (`"macos_qos_user_interactive"`, `"linux_sched_setaffinity"`, `"unsupported"`).
    pub backend: String,
    /// Whether the OS call succeeded.
    pub applied: bool,
    /// Parsed logical CPU indices when Linux CPU affinity was requested.
    pub cpuset_applied: Option<Vec<usize>>,
    /// Diagnostic detail or failure note.
    pub note: Option<String>,
}

/// RAII `flock` guard releasing `LOCK_UN` on drop.
#[derive(Debug)]
struct FlockGuard {
    file: File,
    path: PathBuf,
}

impl FlockGuard {
    fn open_lock_file(path: &Path) -> Result<File> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| BrachisError::io_path(parent, err))?;
        }
        OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(|err| BrachisError::io_path(path, err))
    }

    fn try_lock(path: &Path, op: libc::c_int) -> Result<Option<Self>> {
        let file = Self::open_lock_file(path)?;
        let fd = file.as_raw_fd();
        loop {
            // SAFETY: `fd` is a valid open file descriptor owned by `file`.
            if unsafe { libc::flock(fd, op | libc::LOCK_NB) } == 0 {
                return Ok(Some(Self {
                    file,
                    path: path.to_path_buf(),
                }));
            }
            let err = std::io::Error::last_os_error();
            let raw = err.raw_os_error();
            if raw == Some(libc::EINTR) {
                continue;
            }
            if err.kind() == std::io::ErrorKind::WouldBlock
                || matches!(raw, Some(libc::EWOULDBLOCK))
            {
                return Ok(None);
            }
            return Err(BrachisError::io_path(path, err));
        }
    }

    fn acquire_until(
        path: &Path,
        op: libc::c_int,
        deadline: Instant,
        timeout: Duration,
        jitter_state: &mut u64,
    ) -> Result<Self> {
        let file = Self::open_lock_file(path)?;
        let fd = file.as_raw_fd();
        loop {
            // SAFETY: `fd` is a valid open file descriptor owned by `file`.
            if unsafe { libc::flock(fd, op | libc::LOCK_NB) } == 0 {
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
                jittered_duration(jitter_state, 3, 18).min(deadline.saturating_duration_since(now)),
            );
        }
    }
}

impl Drop for FlockGuard {
    fn drop(&mut self) {
        // SAFETY: `self.file` stays open until after `Drop::drop` finishes.
        if unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) } != 0 {
            let err = std::io::Error::last_os_error();
            tracing::warn!(path = %self.path.display(), error = %err, "failed releasing slot pool flock");
        }
    }
}

/// Resolves the directory containing `gate.lock`, `host.lock`, and `slot_<k>.lock`.
#[must_use]
pub fn resolve_pool_dir(cfg: &IsolationConfig, state_dir: Option<&Path>) -> PathBuf {
    if cfg.lock_scope == LockScope::PerStateDir
        && let Some(sd) = state_dir.filter(|p| !p.as_os_str().is_empty())
    {
        return sd.join("locks/pool");
    }
    let lock_path = resolve_lock_path(cfg);
    let stem = lock_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("global_benchmark");
    let parent = lock_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(std::env::temp_dir);
    parent.join(format!("{stem}_pool"))
}

/// RAII lease representing either a bounded concurrent fast-tier slot or exclusive host ownership.
#[derive(Debug)]
pub struct BenchmarkSlotLease {
    pool_dir: PathBuf,
    tier: EvalTier,
    mode: BenchmarkLeaseMode,
    waited_ms: u64,
    tuning: ThreadTuningOutcome,
    // Rust drops fields in declaration order: release inner locks first (`host` -> `slot` -> `gate`),
    // strictly reversing the `gate -> slot -> host` acquisition hierarchy.
    host_lock: FlockGuard,
    slot_lock: Option<FlockGuard>,
    gate_lock: Option<FlockGuard>,
}

impl BenchmarkSlotLease {
    /// Acquires a tiered lease from `pool_dir` for `tier` with up to `timeout` queueing wait.
    pub fn acquire_in_dir(
        pool_dir: &Path,
        tier: EvalTier,
        slots: usize,
        timeout: Duration,
        cpuset_cpus: Option<&str>,
    ) -> Result<Self> {
        fs::create_dir_all(pool_dir).map_err(|err| BrachisError::io_path(pool_dir, err))?;
        let start = Instant::now();
        let deadline = start + timeout;
        let mut jitter = seed_jitter(slots as i32);

        let gate_path = pool_dir.join("gate.lock");
        let host_path = pool_dir.join("host.lock");

        let is_exclusive = matches!(tier, EvalTier::Full | EvalTier::Holdout | EvalTier::Final);
        let (mode, slot_lock, host_lock, gate_lock) = if is_exclusive {
            // Writer-priority exclusive isolation: LOCK_EX(gate) -> LOCK_EX(host).
            let gate = FlockGuard::acquire_until(
                &gate_path,
                libc::LOCK_EX,
                deadline,
                timeout,
                &mut jitter,
            )?;
            let host = FlockGuard::acquire_until(
                &host_path,
                libc::LOCK_EX,
                deadline,
                timeout,
                &mut jitter,
            )?;
            (BenchmarkLeaseMode::ExclusiveHost, None, host, Some(gate))
        } else {
            // Bounded concurrent fast/screen slot under strict `gate -> slot -> host` order:
            // 1) LOCK_SH(gate)
            // 2) Non-blocking scan LOCK_EX|LOCK_NB(slot_k); if all busy, DROP gate immediately,
            //    backoff sleep, and retry (never holding host.lock while waiting for a slot!)
            // 3) Once slot_k is held, acquire LOCK_SH(host) and release gate.
            let slot_count = slots.max(1);
            let (slot_idx, slot_guard, host) = loop {
                let gate = FlockGuard::acquire_until(
                    &gate_path,
                    libc::LOCK_SH,
                    deadline,
                    timeout,
                    &mut jitter,
                )?;
                let start_idx = (jitter as usize) % slot_count;
                if let Some((idx, slot_guard)) =
                    try_acquire_any_slot(pool_dir, slot_count, start_idx)?
                {
                    let host = FlockGuard::acquire_until(
                        &host_path,
                        libc::LOCK_SH,
                        deadline,
                        timeout,
                        &mut jitter,
                    )?;
                    drop(gate);
                    break (idx, slot_guard, host);
                }
                drop(gate);
                let now = Instant::now();
                if now >= deadline {
                    return Err(BrachisError::Timeout(
                        u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
                    ));
                }
                std::thread::sleep(
                    jittered_duration(&mut jitter, 3, 18)
                        .min(deadline.saturating_duration_since(now)),
                );
            };
            (
                BenchmarkLeaseMode::SharedSlot {
                    slot_index: slot_idx,
                },
                Some(slot_guard),
                host,
                None,
            )
        };

        let tuning = apply_benchmark_thread_tuning(cpuset_cpus);
        let waited_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(Self {
            pool_dir: pool_dir.to_path_buf(),
            tier,
            mode,
            waited_ms,
            tuning,
            host_lock,
            slot_lock,
            gate_lock,
        })
    }

    /// Acquires a tiered lease using [`IsolationConfig`] settings (`lock_wait_secs`,
    /// `benchmark_slots`, `lock_scope`, and host-load settle wait on exclusive confirmation tiers).
    pub fn acquire_for_config(
        cfg: &IsolationConfig,
        state_dir: Option<&Path>,
        tier: EvalTier,
    ) -> Result<Self> {
        let pool_dir = resolve_pool_dir(cfg, state_dir);
        let slots = cfg.effective_benchmark_slots();
        let timeout = cfg.effective_lock_wait();
        let lease =
            Self::acquire_in_dir(&pool_dir, tier, slots, timeout, cfg.cpuset_cpus.as_deref())?;
        if matches!(lease.mode, BenchmarkLeaseMode::ExclusiveHost) {
            let _load = wait_for_host_load(cfg);
        }
        Ok(lease)
    }

    /// Async wrapper running [`Self::acquire_for_config`] on Tokio's blocking pool.
    pub async fn acquire_for_config_async(
        cfg: &IsolationConfig,
        state_dir: Option<&Path>,
        tier: EvalTier,
    ) -> Result<Self> {
        let owned_cfg = cfg.clone();
        let owned_state = state_dir.map(Path::to_path_buf);
        tokio::task::spawn_blocking(move || {
            Self::acquire_for_config(&owned_cfg, owned_state.as_deref(), tier)
        })
        .await
        .map_err(|err| BrachisError::Internal(format!("slot pool lock join failed: {err}")))?
    }

    /// Returns the lock pool directory path.
    #[must_use]
    pub fn pool_dir(&self) -> &Path {
        &self.pool_dir
    }

    /// Returns the evaluation tier associated with this lease.
    #[must_use]
    pub const fn tier(&self) -> EvalTier {
        self.tier
    }

    /// Returns whether this lease holds a shared fast slot or exclusive host isolation.
    #[must_use]
    pub const fn mode(&self) -> BenchmarkLeaseMode {
        self.mode
    }

    /// Returns how many milliseconds were spent queueing before acquiring this lease.
    #[must_use]
    pub const fn waited_ms(&self) -> u64 {
        self.waited_ms
    }

    /// Returns the platform QoS / CPU affinity tuning result applied for this lease.
    #[must_use]
    pub fn tuning(&self) -> &ThreadTuningOutcome {
        &self.tuning
    }

    /// Returns the backing host lock file path (diagnostic helper keeping fields live).
    #[must_use]
    pub fn host_lock_path(&self) -> &Path {
        &self.host_lock.path
    }

    /// Returns the acquired slot lock file path when holding a [`BenchmarkLeaseMode::SharedSlot`].
    #[must_use]
    pub fn slot_lock_path(&self) -> Option<&Path> {
        self.slot_lock.as_ref().map(|g| g.path.as_path())
    }

    /// Returns whether this lease currently holds the writer-priority admission gate lock.
    #[must_use]
    pub const fn holds_gate_lock(&self) -> bool {
        self.gate_lock.is_some()
    }
}

/// Acquires an optional [`BenchmarkSlotLease`] for an `EngineHandle` timed evaluation window.
pub(crate) async fn acquire_eval_window_lease(
    iso_cfg: &IsolationConfig,
    evaluator_exclusive: bool,
    state_dir: Option<&Path>,
    tier: EvalTier,
    requires_lease: bool,
) -> Result<Option<BenchmarkSlotLease>> {
    if !iso_cfg.exclusive_benchmark || !evaluator_exclusive || !requires_lease {
        return Ok(None);
    }
    BenchmarkSlotLease::acquire_for_config_async(iso_cfg, state_dir, tier)
        .await
        .map(Some)
}

/// Scans all `slot_count` slot files once non-blockingly starting from `start_idx`.
fn try_acquire_any_slot(
    pool_dir: &Path,
    slot_count: usize,
    start_idx: usize,
) -> Result<Option<(usize, FlockGuard)>> {
    for offset in 0..slot_count {
        let idx = (start_idx + offset) % slot_count;
        let slot_path = pool_dir.join(format!("slot_{idx}.lock"));
        if let Some(guard) = FlockGuard::try_lock(&slot_path, libc::LOCK_EX)? {
            return Ok(Some((idx, guard)));
        }
    }
    Ok(None)
}

/// Parses a Linux cpuset specification such as `"0"`, `"0-3"`, or `"0,2-4"` into sorted unique CPU IDs.
pub fn parse_cpuset_spec(spec: &str) -> Result<Vec<usize>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(BrachisError::Validation(
            "empty cpuset_cpus specification".to_owned(),
        ));
    }
    let mut cpus = Vec::new();
    for part in trimmed.split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = token.split_once('-') {
            let lo: usize = lo_s.trim().parse().map_err(|_| {
                BrachisError::Validation(format!("invalid cpuset range start: {token:?}"))
            })?;
            let hi: usize = hi_s.trim().parse().map_err(|_| {
                BrachisError::Validation(format!("invalid cpuset range end: {token:?}"))
            })?;
            if hi < lo || hi > 4096 {
                return Err(BrachisError::Validation(format!(
                    "out-of-range cpuset specification: {token:?}"
                )));
            }
            for cpu in lo..=hi {
                cpus.push(cpu);
            }
        } else {
            let cpu: usize = token.parse().map_err(|_| {
                BrachisError::Validation(format!("invalid cpuset index: {token:?}"))
            })?;
            if cpu > 4096 {
                return Err(BrachisError::Validation(format!(
                    "cpuset index exceeds limit: {cpu}"
                )));
            }
            cpus.push(cpu);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    if cpus.is_empty() {
        return Err(BrachisError::Validation(format!(
            "no CPUs parsed from cpuset specification: {spec:?}"
        )));
    }
    Ok(cpus)
}

/// Applies platform-appropriate thread scheduling tuning for benchmark workers:
/// - macOS: `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)`
/// - Linux: `sched_setaffinity(0, ...)` when `cpuset_cpus` is provided
#[must_use]
#[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
pub fn apply_benchmark_thread_tuning(cpuset_cpus: Option<&str>) -> ThreadTuningOutcome {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `pthread_set_qos_class_self_np` operates only on the calling thread and
        // takes value-typed QoS class + relative priority (`0`).
        let rc = unsafe {
            libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0)
        };
        ThreadTuningOutcome {
            backend: "macos_qos_user_interactive".to_owned(),
            applied: rc == 0,
            cpuset_applied: None,
            note: (rc != 0).then(|| format!("pthread_set_qos_class_self_np returned {rc}")),
        }
    }
    #[cfg(target_os = "linux")]
    {
        apply_linux_cpuset_affinity(cpuset_cpus)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        ThreadTuningOutcome {
            backend: "unsupported".to_owned(),
            applied: false,
            cpuset_applied: None,
            note: Some("no platform benchmark thread tuning available".to_owned()),
        }
    }
}

#[cfg(target_os = "linux")]
fn apply_linux_cpuset_affinity(cpuset_cpus: Option<&str>) -> ThreadTuningOutcome {
    let Some(spec) = cpuset_cpus.map(str::trim).filter(|s| !s.is_empty()) else {
        return ThreadTuningOutcome {
            backend: "linux_sched_setaffinity".to_owned(),
            applied: false,
            cpuset_applied: None,
            note: Some("cpuset_cpus not configured".to_owned()),
        };
    };
    let cpus = match parse_cpuset_spec(spec) {
        Ok(list) => list,
        Err(err) => {
            return ThreadTuningOutcome {
                backend: "linux_sched_setaffinity".to_owned(),
                applied: false,
                cpuset_applied: None,
                note: Some(err.to_string()),
            };
        }
    };
    // SAFETY: zero-initialized `cpu_set_t` populated only with validated CPU indices.
    let rc = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in &cpus {
            if cpu < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set)
    };
    ThreadTuningOutcome {
        backend: "linux_sched_setaffinity".to_owned(),
        applied: rc == 0,
        cpuset_applied: Some(cpus),
        note: (rc != 0).then(|| {
            format!(
                "sched_setaffinity error: {}",
                std::io::Error::last_os_error()
            )
        }),
    }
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
