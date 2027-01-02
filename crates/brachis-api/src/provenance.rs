//! Running-binary provenance fingerprint and staleness detection shared by API/MCP/CLI.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::UNIX_EPOCH;

#[derive(Debug, Clone)]
struct BinaryFingerprint {
    canonical_path: PathBuf,
    dev: u64,
    ino: u64,
    mtime_unix_secs: u64,
    version: &'static str,
}

static STARTUP_BINARY_FINGERPRINT: OnceLock<Option<BinaryFingerprint>> = OnceLock::new();

fn capture_current_binary_fingerprint() -> Option<BinaryFingerprint> {
    let exe = std::env::current_exe().ok()?;
    let canonical_path = std::fs::canonicalize(&exe).unwrap_or(exe);
    let meta = std::fs::metadata(&canonical_path).ok()?;
    let mtime_unix_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    #[cfg(unix)]
    let (dev, ino) = {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino())
    };
    #[cfg(not(unix))]
    let (dev, ino) = (0u64, meta.len());
    Some(BinaryFingerprint {
        canonical_path,
        dev,
        ino,
        mtime_unix_secs,
        version: env!("CARGO_PKG_VERSION"),
    })
}

/// Initializes the startup binary fingerprint once per process.
pub fn record_startup_fingerprint() {
    let _initialized = STARTUP_BINARY_FINGERPRINT.get_or_init(capture_current_binary_fingerprint);
}

/// Checks whether the running executable has been replaced or rebuilt on disk since startup.
#[must_use]
pub fn check_binary_staleness() -> Option<String> {
    let start = STARTUP_BINARY_FINGERPRINT
        .get_or_init(capture_current_binary_fingerprint)
        .as_ref()?;
    let Some(now) = capture_current_binary_fingerprint() else {
        return Some(format!(
            "running binary {} (v{}) is no longer readable on disk; restart the MCP server",
            start.canonical_path.display(),
            start.version
        ));
    };
    if now.dev != start.dev || now.ino != start.ino || now.mtime_unix_secs != start.mtime_unix_secs
    {
        return Some(format!(
            "MCP server binary {} (v{}) changed on disk since startup (ino {}->{}, mtime {}->{}); restart the server to load the latest build",
            start.canonical_path.display(),
            start.version,
            start.ino,
            now.ino,
            start.mtime_unix_secs,
            now.mtime_unix_secs,
        ));
    }
    None
}
