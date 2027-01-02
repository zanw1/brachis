//! Cross-platform process sandbox: macOS Seatbelt (`sandbox-exec`) + `proc_pid_rusage`,
//! Linux `bwrap` (`bubblewrap`) + `VmRSS`.
use crate::error::{BrachisError, Result};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Filesystem and network isolation policy for evaluated candidate subprocesses.
#[derive(Debug, Clone)]
pub struct SandboxProfile {
    pub enabled: bool,
    pub writable_dirs: Vec<PathBuf>,
    pub read_only_dirs: Vec<PathBuf>,
    pub allow_network: bool,
    pub strict: bool,
    pub allow_unix_sockets: Vec<PathBuf>,
}
impl Default for SandboxProfile {
    fn default() -> Self {
        Self {
            enabled: true,
            writable_dirs: Vec::new(),
            read_only_dirs: Vec::new(),
            allow_network: false,
            strict: false,
            allow_unix_sockets: Vec::new(),
        }
    }
}
impl SandboxProfile {
    /// Creates a sandbox profile permitting writes strictly inside `writable_dirs` with network denied.
    #[must_use]
    pub fn restricted(writable_dirs: Vec<PathBuf>) -> Self {
        Self {
            writable_dirs,
            ..Self::default()
        }
    }
    /// Appends read-only workspace/input roots mounted via `--ro-bind` under Linux `bwrap`.
    #[must_use]
    pub fn with_read_only_dirs(mut self, dirs: impl IntoIterator<Item = PathBuf>) -> Self {
        self.read_only_dirs.extend(dirs);
        self
    }
    /// Appends allowlisted Unix domain socket paths while keeping TCP/UDP network access denied.
    #[must_use]
    pub fn with_unix_sockets(mut self, sockets: impl IntoIterator<Item = PathBuf>) -> Self {
        self.allow_unix_sockets.extend(sockets);
        self
    }
    /// Clones this profile while appending extra writable directories.
    pub(crate) fn with_writable_dirs(&self, dirs: &[PathBuf]) -> Self {
        let mut p = self.clone();
        p.writable_dirs.extend(dirs.iter().cloned());
        p
    }
}

/// Returns `true` if macOS `sandbox-exec` exists on this machine.
#[must_use]
pub fn seatbelt_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        std::path::Path::new("/usr/bin/sandbox-exec").is_file()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Resolves the `bwrap` (`bubblewrap`) executable on Linux (`/usr/bin/bwrap` or `PATH`).
#[cfg(target_os = "linux")]
fn resolve_bwrap_bin() -> Option<String> {
    if Path::new("/usr/bin/bwrap").is_file() {
        return Some("/usr/bin/bwrap".to_owned());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join("bwrap");
        if candidate.is_file() {
            return Some(candidate.to_string_lossy().into_owned());
        }
    }
    None
}

/// Returns `true` if Linux `bwrap` (`bubblewrap`) is available at `/usr/bin/bwrap` or in `PATH`.
#[cfg(target_os = "linux")]
fn bwrap_available() -> bool {
    resolve_bwrap_bin().is_some()
}

/// Returns `true` when `raw` refers to `/` or a global `/tmp` root that must never be
/// bind-mounted into `bwrap` over `--tmpfs /tmp`. Specific subdirectories such as
/// `/tmp/evolve-decomp-<uuid>` or `/tmp/brachis-eval-scratch-<uuid>` return `false`.
fn is_forbidden_bwrap_bind_root(raw: &str) -> bool {
    let norm = raw.trim_end_matches('/');
    if norm.is_empty() || norm == "/" || norm == "/tmp" || norm == "/private/tmp" {
        return true;
    }
    let host_tmp = std::env::temp_dir();
    let host_tmp_str = host_tmp.to_string_lossy();
    let host_tmp_norm = host_tmp_str.trim_end_matches('/');
    !host_tmp_norm.is_empty() && norm == host_tmp_norm
}

/// Computes an optional read-only toolchain prefix to mount via `--ro-bind-try` when `program`
/// is an absolute path located outside the base OS prefixes (`/usr`, `/bin`, `/lib`, `/lib64`,
/// `/etc`, `/proc`, `/dev`, `/tmp`).
fn toolchain_prefix_for_program(program: &str) -> Option<String> {
    let path = Path::new(program);
    if !path.is_absolute() {
        return None;
    }
    for sys_prefix in [
        "/usr/",
        "/bin/",
        "/lib/",
        "/lib64/",
        "/etc/",
        "/proc/",
        "/dev/",
        "/tmp/",
        "/private/tmp/",
    ] {
        if program.starts_with(sys_prefix) {
            return None;
        }
    }
    if program.starts_with("/nix/store/") {
        return Some("/nix/store".to_owned());
    }
    let parent = path.parent()?;
    let preferred = match parent.file_name().and_then(|n| n.to_str()) {
        Some("bin" | "sbin") => match parent.parent() {
            Some(gp)
                if !matches!(
                    gp.to_string_lossy().trim_end_matches('/'),
                    "" | "/" | "/home" | "/Users" | "/var"
                ) =>
            {
                gp
            }
            _ => parent,
        },
        _ => parent,
    };
    let s = preferred.to_string_lossy().trim_end_matches('/').to_owned();
    (!is_forbidden_bwrap_bind_root(&s)).then_some(s)
}

/// Renders deterministic Linux `bwrap` (`bubblewrap`) CLI arguments isolating `(program, args)`
/// according to `profile`. Available unconditionally across platforms for testing and inspection.
#[must_use]
pub fn render_bwrap_args(program: &str, args: &[String], profile: &SandboxProfile) -> Vec<String> {
    let mut out = Vec::with_capacity(32 + args.len());
    if profile.allow_unix_sockets.is_empty() {
        out.push("--unshare-ipc".to_owned());
    }
    out.extend(
        ["--unshare-uts", "--unshare-pid", "--die-with-parent"]
            .into_iter()
            .map(str::to_owned),
    );
    if !profile.allow_network {
        out.push("--unshare-net".to_owned());
    }
    out.extend(
        [
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind-try",
            "/bin",
            "/bin",
            "--ro-bind-try",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
            "--ro-bind-try",
            "/etc",
            "/etc",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
        ]
        .into_iter()
        .map(str::to_owned),
    );
    let writable_set: BTreeSet<String> = profile
        .writable_dirs
        .iter()
        .map(|p| p.to_string_lossy().trim_end_matches('/').to_owned())
        .filter(|s| !is_forbidden_bwrap_bind_root(s))
        .collect();
    let mut seen_ro = BTreeSet::new();
    if let Some(prefix) = toolchain_prefix_for_program(program)
        && !writable_set.contains(&prefix)
        && seen_ro.insert(prefix.clone())
    {
        out.push("--ro-bind-try".to_owned());
        out.push(prefix.clone());
        out.push(prefix);
    }
    for dir in &profile.read_only_dirs {
        let p = dir.to_string_lossy().trim_end_matches('/').to_owned();
        if is_forbidden_bwrap_bind_root(&p)
            || writable_set.contains(&p)
            || !seen_ro.insert(p.clone())
        {
            continue;
        }
        out.push("--ro-bind".to_owned());
        out.push(p.clone());
        out.push(p);
    }
    let mut seen_rw = BTreeSet::new();
    for dir in &profile.writable_dirs {
        let p = dir.to_string_lossy().trim_end_matches('/').to_owned();
        if is_forbidden_bwrap_bind_root(&p) || !seen_rw.insert(p.clone()) {
            continue;
        }
        out.push("--bind".to_owned());
        out.push(p.clone());
        out.push(p);
    }
    for sock in &profile.allow_unix_sockets {
        let p = sock.to_string_lossy().trim_end_matches('/').to_owned();
        if is_forbidden_bwrap_bind_root(&p) || !seen_rw.insert(p.clone()) {
            continue;
        }
        out.push("--bind".to_owned());
        out.push(p.clone());
        out.push(p);
    }
    out.push("--".to_owned());
    out.push(program.to_owned());
    out.extend(args.iter().cloned());
    out
}

/// Verifies that `path` exists and resolves to a Unix domain socket rather than a regular file
/// or directory, returning its canonical path for safe SBPL emission.
pub fn validate_unix_socket_path(path: &Path) -> Result<PathBuf> {
    let meta = std::fs::metadata(path).map_err(|err| {
        BrachisError::Sandbox(format!(
            "allowlisted unix socket path is inaccessible ({}): {err}",
            path.display()
        ))
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if !meta.file_type().is_socket() {
            return Err(BrachisError::Sandbox(format!(
                "allowlisted unix socket path is not a unix domain socket: {}",
                path.display()
            )));
        }
        std::fs::canonicalize(path).map_err(|err| {
            BrachisError::Sandbox(format!(
                "failed to canonicalize allowlisted unix socket path ({}): {err}",
                path.display()
            ))
        })
    }
    #[cfg(not(unix))]
    {
        drop(meta);
        Err(BrachisError::Sandbox(
            "unix domain sockets are not supported on this platform".to_owned(),
        ))
    }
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
        let abs = std::fs::canonicalize(dir)
            .unwrap_or_else(|_| dir.clone())
            .to_string_lossy()
            .into_owned();
        sbpl.push_str(&format!(
            "(allow file-write* (subpath \"{}\"))\n",
            esc(&abs)
        ));
        if let Some(rest) = abs.strip_prefix("/private/") {
            sbpl.push_str(&format!(
                "(allow file-write* (subpath \"{}\"))\n",
                esc(&format!("/{rest}"))
            ));
        } else if abs.starts_with("/tmp/") || abs == "/tmp" || abs.starts_with("/var/") {
            sbpl.push_str(&format!(
                "(allow file-write* (subpath \"{}\"))\n",
                esc(&format!("/private{abs}"))
            ));
        }
    }
    sbpl.push_str(if profile.allow_network {
        "(allow network*)\n"
    } else {
        "(deny network*)\n"
    });
    // Emit allowlisted Unix sockets after `(deny network*)` so SBPL permits them while blocking TCP/UDP.
    for sock in &profile.allow_unix_sockets {
        let canonical = match validate_unix_socket_path(sock) {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(
                    path = %sock.display(),
                    error = %err,
                    "skipping invalid unix socket in SBPL profile"
                );
                continue;
            }
        };
        let abs = canonical.to_string_lossy().into_owned();
        let mut candidates = vec![abs.clone()];
        if let Some(rest) = abs.strip_prefix("/private/") {
            candidates.push(format!("/{rest}"));
        } else if abs.starts_with("/tmp/") || abs == "/tmp" || abs.starts_with("/var/") {
            candidates.push(format!("/private{abs}"));
        }
        for path in candidates {
            let escaped = esc(&path);
            sbpl.push_str(&format!(
                "(allow network-outbound (local unix-socket (path-literal \"{escaped}\")))\n\
                 (allow file-write* (literal \"{escaped}\"))\n"
            ));
        }
    }
    sbpl
}

/// Wraps `(program, args)` with the platform sandbox launcher when enabled.
pub fn wrap_command(
    program: &str,
    args: &[String],
    profile: &SandboxProfile,
) -> Result<(String, Vec<String>, Option<String>)> {
    if !profile.enabled {
        return Ok((program.to_owned(), args.to_vec(), None));
    }
    #[cfg(target_os = "macos")]
    {
        if seatbelt_available() {
            let mut wrapped = vec![
                "-p".into(),
                render_sbpl_profile(profile),
                "--".into(),
                program.into(),
            ];
            wrapped.extend(args.iter().cloned());
            return Ok(("/usr/bin/sandbox-exec".to_owned(), wrapped, None));
        }
        let msg = "macOS sandbox-exec unavailable; running unsandboxed".to_owned();
        if profile.strict {
            return Err(crate::error::BrachisError::Sandbox(msg));
        }
        tracing::warn!("{msg}");
        Ok((program.to_owned(), args.to_vec(), Some(msg)))
    }
    #[cfg(target_os = "linux")]
    {
        if bwrap_available()
            && let Some(bwrap_bin) = resolve_bwrap_bin()
        {
            return Ok((bwrap_bin, render_bwrap_args(program, args, profile), None));
        }
        let msg = "Linux bwrap (bubblewrap) unavailable; running unsandboxed (relying on rlimits/parent watchdog)".to_owned();
        if profile.strict {
            return Err(BrachisError::Sandbox(msg));
        }
        tracing::warn!("{msg}");
        Ok((program.to_owned(), args.to_vec(), Some(msg)))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        if profile.strict {
            return Err(BrachisError::Sandbox(
                "no OS launcher wrapper configured on this platform".to_owned(),
            ));
        }
        Ok((
            program.to_owned(),
            args.to_vec(),
            Some(
                "no OS launcher wrapper configured on this platform; relying on rlimits/parent watchdog"
                    .to_owned(),
            ),
        ))
    }
}

/// Queries live physical memory footprint (bytes) of `pid` for the parent memory watchdog.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux")),
    allow(unused_variables)
)]
pub fn query_process_memory_bytes(pid: libc::pid_t) -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // Matches `struct rusage_info_v2` in macOS `<sys/resource.h>` (296 bytes on v4, 160 bytes on v2).
        #[repr(C)]
        struct RusageInfoV2 {
            _uuid: [u8; 16],
            _a: [u64; 7],
            ri_phys_footprint: u64,
            _b: [u64; 10],
        }
        unsafe extern "C" {
            fn proc_pid_rusage(
                pid: libc::c_int,
                flavor: libc::c_int,
                buffer: *mut libc::c_void,
            ) -> libc::c_int;
        }
        // SAFETY: `RusageInfoV2` is repr(C) POD; zero initialization is valid.
        let mut info: RusageInfoV2 = unsafe { std::mem::zeroed() };
        (unsafe {
            proc_pid_rusage(
                pid as libc::c_int,
                2,
                (&mut info as *mut RusageInfoV2).cast(),
            )
        } == 0)
            .then_some(info.ri_phys_footprint)
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        text.lines()
            .find_map(|l| l.strip_prefix("VmRSS:"))?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()
            .map(|kb| kb.saturating_mul(1024))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
fn query_macos_proc_count(kind: u32, typeinfo: u32) -> Option<u64> {
    unsafe extern "C" {
        fn proc_listpids(
            kind: u32,
            typeinfo: u32,
            buffer: *mut libc::c_void,
            buffersize: libc::c_int,
        ) -> libc::c_int;
    }
    // SAFETY: Passing null buffer with size 0 queries the upper-bound allocation size.
    let hint = unsafe { proc_listpids(kind, typeinfo, std::ptr::null_mut(), 0) };
    if hint <= 0 {
        return None;
    }
    let cap = (hint as usize / std::mem::size_of::<libc::pid_t>()).saturating_add(64);
    let mut buf = vec![0 as libc::pid_t; cap];
    let buf_bytes = (buf.len() * std::mem::size_of::<libc::pid_t>()).min(libc::c_int::MAX as usize)
        as libc::c_int;
    // SAFETY: `buf` is a valid mutable allocation of `buf_bytes` bytes.
    let bytes = unsafe { proc_listpids(kind, typeinfo, buf.as_mut_ptr().cast(), buf_bytes) };
    if bytes < 0 {
        return None;
    }
    let slots = (bytes as usize / std::mem::size_of::<libc::pid_t>()).min(buf.len());
    Some(buf[..slots].iter().filter(|&&p| p > 0).count() as u64)
}

/// Queries the total number of live processes currently owned by the effective UID.
#[must_use]
pub fn query_uid_process_count() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        const PROC_UID_ONLY: u32 = 4;
        // SAFETY: `geteuid` has no preconditions and always succeeds.
        let uid = unsafe { libc::geteuid() };
        query_macos_proc_count(PROC_UID_ONLY, uid)
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `geteuid` has no preconditions and always succeeds.
        let uid = unsafe { libc::geteuid() }.to_string();
        let mut count = 0u64;
        let entries = std::fs::read_dir("/proc").ok()?;
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            if let Ok(status) = std::fs::read_to_string(entry.path().join("status"))
                && status
                    .lines()
                    .find_map(|l| l.strip_prefix("Uid:"))
                    .and_then(|rest| rest.split_whitespace().next())
                    == Some(uid.as_str())
            {
                count += 1;
            }
        }
        Some(count)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Queries the number of live processes belonging to process group `pgid`.
#[must_use]
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux")),
    allow(unused_variables)
)]
pub fn query_pgrp_process_count(pgid: libc::pid_t) -> Option<u64> {
    if pgid <= 0 {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        const PROC_PGRP_ONLY: u32 = 2;
        query_macos_proc_count(PROC_PGRP_ONLY, pgid as u32)
    }
    #[cfg(target_os = "linux")]
    {
        let mut count = 0u64;
        let entries = std::fs::read_dir("/proc").ok()?;
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            if let Ok(stat) = std::fs::read_to_string(entry.path().join("stat"))
                && let Some((_, tail)) = stat.rsplit_once(')')
                && tail
                    .split_whitespace()
                    .nth(2)
                    .and_then(|s| s.parse::<libc::pid_t>().ok())
                    == Some(pgid)
            {
                count += 1;
            }
        }
        Some(count)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_bwrap_args_enforces_namespaces_mounts_and_writable_paths() {
        let profile = SandboxProfile::restricted(vec![PathBuf::from("/work/out")])
            .with_read_only_dirs([PathBuf::from("/work/input"), PathBuf::from("/work/out")]);
        let args = render_bwrap_args(
            "python3",
            &["-c".to_owned(), "print(1)".to_owned()],
            &profile,
        );
        assert!(args.contains(&"--unshare-ipc".to_owned()));
        assert!(args.contains(&"--unshare-uts".to_owned()));
        assert!(args.contains(&"--unshare-pid".to_owned()));
        assert!(args.contains(&"--die-with-parent".to_owned()));
        assert!(args.contains(&"--unshare-net".to_owned()));
        assert!(args.windows(3).any(|w| w == ["--ro-bind", "/usr", "/usr"]));
        assert!(
            args.windows(3)
                .any(|w| w == ["--ro-bind-try", "/bin", "/bin"])
        );
        assert!(
            args.windows(3)
                .any(|w| w == ["--ro-bind-try", "/lib", "/lib"])
        );
        assert!(
            args.windows(3)
                .any(|w| w == ["--ro-bind-try", "/lib64", "/lib64"])
        );
        assert!(
            args.windows(3)
                .any(|w| w == ["--ro-bind-try", "/etc", "/etc"])
        );
        assert!(args.windows(2).any(|w| w == ["--proc", "/proc"]));
        assert!(args.windows(2).any(|w| w == ["--dev", "/dev"]));
        assert!(args.windows(2).any(|w| w == ["--tmpfs", "/tmp"]));
        assert!(
            args.windows(3)
                .any(|w| w == ["--ro-bind", "/work/input", "/work/input"])
        );
        assert!(
            args.windows(3)
                .any(|w| w == ["--bind", "/work/out", "/work/out"])
        );
        // Writable path must not also be duplicated as --ro-bind.
        assert!(
            !args
                .windows(3)
                .any(|w| w == ["--ro-bind", "/work/out", "/work/out"])
        );
        let sep = args
            .iter()
            .position(|a| a == "--")
            .expect("-- separator present");
        assert_eq!(&args[sep + 1..], ["python3", "-c", "print(1)"]);

        let mut net_ok = profile;
        net_ok.allow_network = true;
        let net_args = render_bwrap_args("python3", &[], &net_ok);
        assert!(!net_args.contains(&"--unshare-net".to_owned()));
    }

    #[test]
    fn render_bwrap_args_blocks_tmp_root_mounts_custom_toolchain_and_unix_sockets() {
        let profile = SandboxProfile::restricted(vec![
            PathBuf::from("/tmp"),
            PathBuf::from("/tmp/"),
            PathBuf::from("/private/tmp"),
            std::env::temp_dir(),
            PathBuf::from("/tmp/brachis-eval-scratch-abc"),
        ])
        .with_read_only_dirs([PathBuf::from("/tmp"), PathBuf::from("/tmp/evolve-decomp-1")])
        .with_unix_sockets([PathBuf::from("/var/run/brachis.sock")]);
        let args = render_bwrap_args(
            "/home/alice/miniconda3/bin/python3",
            &["-c".to_owned(), "pass".to_owned()],
            &profile,
        );
        // Bare /tmp must NEVER be bind-mounted over --tmpfs /tmp.
        assert!(!args.windows(3).any(|w| w == ["--bind", "/tmp", "/tmp"]));
        assert!(
            !args
                .windows(3)
                .any(|w| w == ["--bind", "/private/tmp", "/private/tmp"])
        );
        assert!(!args.windows(3).any(|w| w == ["--ro-bind", "/tmp", "/tmp"]));
        // Specific subdirs under /tmp remain allowed.
        assert!(args.windows(3).any(|w| {
            w == [
                "--bind",
                "/tmp/brachis-eval-scratch-abc",
                "/tmp/brachis-eval-scratch-abc",
            ]
        }));
        assert!(
            args.windows(3)
                .any(|w| w == ["--ro-bind", "/tmp/evolve-decomp-1", "/tmp/evolve-decomp-1"])
        );
        // Custom toolchain ancestor prefix is mounted read-only via --ro-bind-try.
        assert!(args.windows(3).any(|w| {
            w == [
                "--ro-bind-try",
                "/home/alice/miniconda3",
                "/home/alice/miniconda3",
            ]
        }));
        // Unix socket is bound and --unshare-ipc is skipped so host IPC sockets stay reachable.
        assert!(!args.contains(&"--unshare-ipc".to_owned()));
        assert!(
            args.windows(3)
                .any(|w| w == ["--bind", "/var/run/brachis.sock", "/var/run/brachis.sock"])
        );

        // Nix store toolchains mount /nix/store read-only.
        let nix_args = render_bwrap_args(
            "/nix/store/1234-python3/bin/python3",
            &[],
            &SandboxProfile::default(),
        );
        assert!(
            nix_args
                .windows(3)
                .any(|w| w == ["--ro-bind-try", "/nix/store", "/nix/store"])
        );
    }

    #[cfg(unix)]
    #[test]
    fn sbpl_emits_unix_socket_allowlist_after_deny_network() {
        use std::os::unix::net::UnixListener;
        let id = uuid::Uuid::now_v7().simple().to_string();
        let sock = std::env::temp_dir().join(format!("ev-{}.sock", &id[..12]));
        let _listener = UnixListener::bind(&sock).expect("bind test unix socket");
        let canon = std::fs::canonicalize(&sock).expect("canonicalize test socket");
        let profile = SandboxProfile::restricted(vec![PathBuf::from("/tmp/evolve-ws")])
            .with_unix_sockets([sock.clone()]);
        let sbpl = render_sbpl_profile(&profile);
        let _ = std::fs::remove_file(&sock);
        let deny_idx = sbpl.find("(deny network*)").expect("deny network* present");
        let allow_rule = format!(
            "(allow network-outbound (local unix-socket (path-literal \"{}\")))",
            canon.display()
        );
        let allow_idx = sbpl
            .find(&allow_rule)
            .expect("unix socket allow rule present");
        assert!(
            allow_idx > deny_idx,
            "unix socket allow rule must follow (deny network*)"
        );
        assert!(sbpl.contains(&format!(
            "(allow file-write* (literal \"{}\"))",
            canon.display()
        )));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_seatbelt_allows_unix_socket_while_blocking_tcp() {
        use std::io::{Read, Write};
        use std::os::unix::net::UnixListener;
        use std::process::Command;
        if !seatbelt_available() {
            return;
        }
        let sock_path = std::env::temp_dir().join(format!(
            "evolve-sb-sock-{}.sock",
            uuid::Uuid::now_v7().simple()
        ));
        let listener = UnixListener::bind(&sock_path).expect("bind unix socket");
        listener.set_nonblocking(true).expect("set nonblocking");
        let srv = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while std::time::Instant::now() < deadline {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                        let mut buf = [0u8; 4];
                        let _ = stream.read(&mut buf);
                        let _ = stream.write_all(b"pong");
                        break;
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        let profile = SandboxProfile::restricted(Vec::new()).with_unix_sockets([sock_path.clone()]);
        let sbpl_dbg = render_sbpl_profile(&profile);
        let py = format!(
            r#"import json, socket
out = {{}}
try:
    u = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    u.settimeout(2.0)
    u.connect({:?})
    u.sendall(b'ping')
    out['unix'] = u.recv(4).decode()
    u.close()
except Exception as e:
    out['unix_err'] = repr(e)
try:
    t = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    t.settimeout(0.5)
    t.connect(('1.1.1.1', 80))
    out['tcp_blocked'] = False
except OSError:
    out['tcp_blocked'] = True
print(json.dumps(out))
"#,
            sock_path.to_string_lossy().into_owned(),
        );
        let (prog, args, _) = wrap_command("python3", &["-c".into(), py], &profile).expect("wrap");
        let output = Command::new(prog)
            .args(args)
            .output()
            .expect("run sandbox-exec");
        let _ = srv.join();
        let _ = std::fs::remove_file(&sock_path);
        assert!(
            output.status.success(),
            "stderr={} sbpl={sbpl_dbg}",
            String::from_utf8_lossy(&output.stderr)
        );
        let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).expect("parse json");
        assert_eq!(parsed["tcp_blocked"], true);
        assert_eq!(
            parsed["unix"], "pong",
            "seatbelt unix socket connect failed: {parsed} sbpl={sbpl_dbg}"
        );
    }
}
