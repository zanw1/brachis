//! Thin `rmcp 3.17` MCP protocol adapter exposing strictly 6 domain tools,
//! 3 prompts (`/evolve_kernel`, `/diagnose_rejection`, `/audit_champion`),
//! and 6 canonical read-only `brachis://` resources over [`brachis_api::BrachisService`].
//!
//! In stdio transport mode, `stdout` carries exclusively JSON-RPC frames;
//! all tracing MUST go to `stderr`. This crate MUST NEVER depend on `brachis-llm`.

pub mod prompts;
pub mod resources;
pub mod server;
pub mod skills_install;
pub mod tasks;

use std::path::PathBuf;

pub use brachis_api;
pub use brachis_api::{BrachisService, check_binary_staleness};
pub use brachis_core;
pub use server::{BrachisMcpServer, HttpConfig, router, run_http, run_stdio};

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

/// Constructs the default production [`BrachisService`] backed by `EngineBackend`.
#[must_use]
pub fn default_service(state_dir: impl Into<PathBuf>) -> BrachisService {
    BrachisService::open(state_dir)
}
