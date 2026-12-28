//! Cross-platform process sandbox: macOS Seatbelt (`sandbox-exec`) + `proc_pid_rusage`, Linux `VmRSS`.
use std::path::PathBuf;
use crate::error::Result;

/// Filesystem and network isolation policy for evaluated candidate subprocesses.
#[derive(Debug, Clone)]
pub struct SandboxProfile {
    pub enabled: bool, pub writable_dirs: Vec<PathBuf>, pub allow_network: bool, pub strict: bool, pub extra_read_dirs: Vec<PathBuf>,
}
impl Default for SandboxProfile {
    fn default() -> Self { Self { enabled: true, writable_dirs: Vec::new(), allow_network: false, strict: false, extra_read_dirs: Vec::new() } }
}
impl SandboxProfile {
    /// Creates a sandbox profile permitting writes strictly inside `writable_dirs` with network denied.
    pub fn restricted(writable_dirs: Vec<PathBuf>) -> Self { Self { writable_dirs, ..Self::default() } }
    /// Clones this profile while appending extra writable directories.
    pub(crate) fn with_writable_dirs(&self, dirs: &[PathBuf]) -> Self {
        let mut p = self.clone();
        p.writable_dirs.extend(dirs.iter().cloned());
        p
    }
}

/// Returns `true` if macOS `sandbox-exec` exists on this machine.
pub fn seatbelt_available() -> bool {
    #[cfg(target_os = "macos")] { std::path::Path::new("/usr/bin/sandbox-exec").is_file() }
    #[cfg(not(target_os = "macos"))] { false }
}

/// Renders a macOS Seatbelt (SBPL) policy for `profile`.
pub fn render_sbpl_profile(profile: &SandboxProfile) -> String {
    let mut sbpl = String::from(
        "(version 1)\n(deny default)\n\
         (allow process-fork process-exec signal sysctl-read mach-lookup ipc-posix-shm*)\n\
         (allow file-read*)\n(allow file-read-metadata)\n\
         (allow file-ioctl (literal \"/dev/null\") (literal \"/dev/zero\") (literal \"/dev/urandom\") (literal \"/dev/random\") (literal \"/dev/tty\"))\n\
         (allow file-write* (literal \"/dev/null\") (literal \"/dev/zero\") (literal \"/dev/dtracehelper\"))\n",
    );
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    for dir in &profile.writable_dirs {
        let abs = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.clone()).to_string_lossy().into_owned();
        sbpl.push_str(&format!("(allow file-write* (subpath \"{}\"))\n", esc(&abs)));
        if let Some(rest) = abs.strip_prefix("/private/") {
            sbpl.push_str(&format!("(allow file-write* (subpath \"{}\"))\n", esc(&format!("/{rest}"))));
        } else if abs.starts_with("/tmp/") || abs == "/tmp" || abs.starts_with("/var/") {
            sbpl.push_str(&format!("(allow file-write* (subpath \"{}\"))\n", esc(&format!("/private{abs}"))));
        }
    }
    sbpl.push_str(if profile.allow_network { "(allow network*)\n" } else { "(deny network*)\n" });
    sbpl
}

/// Wraps `(program, args)` with the platform sandbox launcher when enabled.
pub fn wrap_command(program: &str, args: &[String], profile: &SandboxProfile) -> Result<(String, Vec<String>, Option<String>)> {
    if !profile.enabled { return Ok((program.to_owned(), args.to_vec(), None)); }
    #[cfg(target_os = "macos")]
    {
        if seatbelt_available() {
            let mut wrapped = vec!["-p".into(), render_sbpl_profile(profile), "--".into(), program.into()];
            wrapped.extend(args.iter().cloned());
            return Ok(("/usr/bin/sandbox-exec".to_owned(), wrapped, None));
        }
        let msg = "macOS sandbox-exec unavailable; running unsandboxed".to_owned();
        if profile.strict { return Err(crate::error::EvolveError::Sandbox(msg)); }
        tracing::warn!("{msg}");
        Ok((program.to_owned(), args.to_vec(), Some(msg)))
    }
    #[cfg(not(target_os = "macos"))]
    { let _ = profile; Ok((program.to_owned(), args.to_vec(), Some("no OS launcher wrapper configured on this platform; relying on rlimits/parent watchdog".to_owned()))) }
}

/// Queries live physical memory footprint (bytes) of `pid` for the parent memory watchdog.
pub fn query_process_memory_bytes(pid: libc::pid_t) -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // Matches `struct rusage_info_v2` in macOS `<sys/resource.h>` (296 bytes on v4, 160 bytes on v2).
        #[repr(C)]
        struct RusageInfoV2 { _uuid: [u8; 16], _a: [u64; 7], ri_phys_footprint: u64, _b: [u64; 10] }
        unsafe extern "C" { fn proc_pid_rusage(pid: libc::c_int, flavor: libc::c_int, buffer: *mut libc::c_void) -> libc::c_int; }
        // SAFETY: `RusageInfoV2` is repr(C) POD; zero initialization is valid.
        let mut info: RusageInfoV2 = unsafe { std::mem::zeroed() };
        (unsafe { proc_pid_rusage(pid as libc::c_int, 2, (&mut info as *mut RusageInfoV2).cast()) } == 0).then_some(info.ri_phys_footprint)
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        text.lines().find_map(|l| l.strip_prefix("VmRSS:"))?.split_whitespace().next()?.parse::<u64>().ok().map(|kb| kb.saturating_mul(1024))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    { let _ = pid; None }
}
