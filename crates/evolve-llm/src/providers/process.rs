//! Shared subprocess helpers for CLI LLM backends with process-group isolation and cleanup.

use std::{path::Path, process::{ExitStatus, Stdio}, time::Duration};
use evolve_core::{EvolveError, Result};
use tokio::{io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader}, process::{Child, Command}};
use crate::providers::http::truncate_error;

/// Spawns a child process in its own Unix process group with `kill_on_drop(true)`.
pub fn configure_isolated_command(program: &str, args: &[String], cwd: Option<&Path>) -> Command {
    let mut cmd = Command::new(program);
    cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    if let Some(dir) = cwd { cmd.current_dir(dir); }
    #[cfg(unix)]
    cmd.process_group(0);
    cmd
}

/// Runs an isolated CLI subprocess, streaming stdout lines to `on_line` with group-kill on timeout.
pub async fn run_cli_streaming(
    program: &str, args: &[String], cwd: Option<&Path>, stdin_data: Option<&[u8]>,
    timeout_dur: Duration, label: &str, mut on_line: impl FnMut(&str),
) -> Result<(ExitStatus, String)> {
    let mut child = configure_isolated_command(program, args, cwd).spawn()
        .map_err(|e| EvolveError::Llm(format!("failed to spawn '{program}': {e}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        if let Some(bytes) = stdin_data { let _ = stdin.write_all(bytes).await; }
        let _ = stdin.shutdown().await;
    }
    let stdout = child.stdout.take().ok_or_else(|| EvolveError::Llm(format!("{label} stdout pipe unavailable")))?;
    let stderr = child.stderr.take();
    let stderr_task = tokio::spawn(async move {
        let mut buf = String::new();
        if let Some(mut ep) = stderr { let _ = ep.read_to_string(&mut buf).await; }
        buf
    });
    let outcome = tokio::time::timeout(timeout_dur, async {
        let mut lines = BufReader::new(stdout).lines();
        while let Some(line) = lines.next_line().await.map_err(|e| EvolveError::Llm(format!("{label} stdout read error: {e}")))? { on_line(&line); }
        child.wait().await.map_err(|e| EvolveError::Llm(format!("{label} wait error: {e}")))
    }).await;
    match outcome {
        Ok(Ok(status)) => Ok((status, stderr_task.await.unwrap_or_default())),
        res => {
            terminate_process_group(&mut child, Duration::from_millis(500)).await;
            let _ = stderr_task.await;
            match res {
                Ok(Err(e)) => Err(e),
                _ => Err(EvolveError::Timeout(timeout_dur.as_millis() as u64)),
            }
        }
    }
}

pub(crate) fn check_cli_exit(status: ExitStatus, stderr: &str, label: &str) -> Result<()> {
    if status.success() { Ok(()) } else {
        Err(EvolveError::Llm(format!("{label} exited with status {status}: {}", truncate_error(stderr.trim(), 500))))
    }
}

/// Sends SIGTERM to the child's process group (on Unix), waits briefly, then escalates to SIGKILL.
pub async fn terminate_process_group(child: &mut Child, grace: Duration) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let _ = send_group_signal(pid, "-TERM");
        tokio::select! { _ = child.wait() => return, _ = tokio::time::sleep(grace) => {} }
        let _ = send_group_signal(pid, "-KILL");
    }
    let _ = child.kill().await;
    let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
}

/// Best-effort synchronous process-group SIGKILL used on drop paths when no async runtime drives shutdown.
#[cfg(unix)]
pub fn force_kill_pgid(pid: u32) { let _ = send_group_signal(pid, "-KILL"); }

#[cfg(unix)]
fn send_group_signal(pid: u32, flag: &str) -> std::io::Result<()> {
    let status = std::process::Command::new("kill").args([flag, "--", &format!("-{pid}")])
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status()?;
    status.success().then_some(()).ok_or_else(|| std::io::Error::other("kill returned non-zero status"))
}
