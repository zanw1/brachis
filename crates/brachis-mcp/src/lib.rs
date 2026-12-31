//! MCP server crate (`rmcp 3.17`) and cross-client skill installer for `Brachis`.
//!
//! In stdio transport mode, `stdout` carries exclusively JSON-RPC frames;
//! all tracing MUST go to `stderr`. This crate MUST NEVER depend on `brachis-llm`.

pub mod backend;
pub mod prompts;
pub mod resources;
pub mod server;
pub mod skills_install;
pub mod tasks;
pub mod tools;
pub mod types;
pub mod types_adaptive;
pub mod types_external;
pub mod types_recovery;
pub mod types_supernet;
pub mod types_synthesis;

use std::path::PathBuf;
use std::sync::Arc;

pub use backend::McpBackend;
pub use backend::engine::EngineMcpBackend;
pub use brachis_core;
pub use server::{
    BrachisMcpServer, HttpConfig, check_binary_staleness, router, run_http, run_stdio,
};

/// Initializes tracing directed strictly to `std::io::stderr` for MCP stdio safety.
pub fn init_stderr_tracing(default_filter: &str) {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        let effective = if default_filter.contains("egglog=") {
            default_filter.to_owned()
        } else {
            format!("{default_filter},egglog=warn")
        };
        tracing_subscriber::EnvFilter::new(effective)
    });
    // Idempotent: a global subscriber may already be installed by tests or caller binaries.
    if tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .try_init()
        .is_err()
    {
        tracing::debug!("tracing subscriber already initialized");
    }
}

/// Constructs the default production backend backed by `brachis_core::governor::EngineHandle`.
#[must_use]
pub fn default_backend(state_dir: impl Into<PathBuf>) -> Arc<dyn McpBackend> {
    Arc::new(EngineMcpBackend::new(state_dir))
}
