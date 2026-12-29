//! `evolve ui`: launch the standalone embedded HTTP + SSE dashboard over WAL SQLite state.

use anyhow::Result;
use clap::Args;
use evolve_ui::{DEFAULT_BIND_ADDR, UiState, serve};
use std::{net::SocketAddr, path::PathBuf, time::Duration};

/// Arguments for `evolve ui`.
#[derive(Debug, Args)]
pub struct UiArgs {
    /// Evolution state directory containing `evolve.db` or `runs/<id>/evolve.db` (or a direct `.db` file path).
    #[arg(long, default_value = ".evolve")]
    pub dir: PathBuf,
    /// TCP bind address for the embedded web dashboard (default loopback only).
    #[arg(long, default_value = DEFAULT_BIND_ADDR)]
    pub bind: String,
    /// Cross-process SQLite `PRAGMA data_version` polling interval in milliseconds.
    #[arg(long, default_value_t = 500)]
    pub poll_ms: u64,
    /// Optional default run ID to select on initial page load.
    #[arg(long)]
    pub run_id: Option<String>,
}

/// Executes `evolve ui`.
pub async fn exec(args: UiArgs) -> Result<()> {
    let addr: SocketAddr = args
        .bind
        .parse()
        .map_err(|e| anyhow::anyhow!("invalid --bind address '{}': {e}", args.bind))?;
    if !addr.ip().is_loopback() {
        eprintln!(
            "WARNING: binding evolve-ui to non-loopback address {addr}; expose only on a trusted network."
        );
    }
    let state = UiState::from_state_dir(&args.dir)
        .with_poll_interval(Duration::from_millis(args.poll_ms.max(50)))
        .with_default_run_id(args.run_id);
    eprintln!(
        "evolve-ui dashboard listening at http://{addr} (state dir: {}, read-only WAL mode)",
        args.dir.display()
    );
    serve(state, &args.bind).await
}
