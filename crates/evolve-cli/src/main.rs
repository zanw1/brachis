//! Main CLI entry point (`evolve`) for the `evolve-rs` workspace.

mod commands;

use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "evolve",
    version,
    about = "Native Rust evolutionary algorithm discovery and code optimization engine with CLI, 24-tool MCP server, and live Web UI"
)]
struct Cli {
    /// Tracing verbosity level (written strictly to stderr).
    #[arg(long, global = true, env = "EVOLVE_LOG", default_value = "info")]
    log_level: String,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Scaffold a new evolve-rs project or make.fun evaluation kit.
    Init(commands::init::InitArgs),
    /// Execute an autonomous evolutionary optimization run.
    Run(Box<commands::run::RunArgs>),
    /// Sweep tunable `# EVOLVE-PARAM(...)` constants via TPE / CMA-ES / NSGA-II / optional gp-ego.
    Tune(commands::tune::TuneArgs),
    /// Standalone wait4 net-CPU microsecond benchmark, null calibration, oracle, and A/B stats.
    Bench(commands::bench::BenchArgs),
    /// Inspect current run progress, archive elites, and budget spend.
    Status(commands::status::StatusArgs),
    /// Inspect a specific candidate, evaluation report, insights, or ledger slice.
    Inspect(commands::inspect::InspectArgs),
    /// Migrate external YAML/TOML configs or checkpoint directories (`metadata.json` + `programs/`) to evolve-rs format.
    Migrate(commands::migrate::MigrateArgs),
    /// Replay and verify tamper-evident forensic ledger hash chains.
    Replay(commands::replay::ReplayArgs),
    /// Start the MCP server (`stdio` or Streamable `http`, optionally merged with `evolve-ui`).
    Mcp(McpArgs),
    /// Launch the embedded web dashboard over live/persisted WAL SQLite state.
    Ui(commands::ui::UiArgs),
    /// Install the evolve-rs MCP workflow skill across agent clients.
    InitSkills(commands::init_skills::InitSkillsArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum McpTransport {
    Stdio,
    Http,
}

#[derive(Debug, Args)]
struct McpArgs {
    /// Transport protocol (`stdio` keeps stdout strictly reserved for JSON-RPC frames).
    #[arg(long, value_enum, default_value_t = McpTransport::Stdio)]
    transport: McpTransport,
    /// Evolution state directory backing `EngineMcpBackend` (and `--with-ui`).
    #[arg(long, default_value = ".evolve")]
    state_dir: PathBuf,
    /// TCP bind address for `--transport http` (loopback only by default).
    #[arg(long, default_value = evolve_ui::DEFAULT_BIND_ADDR)]
    bind: String,
    /// Merge the embedded `evolve-ui` dashboard onto the exact same HTTP port (`--transport http`).
    #[arg(long)]
    with_ui: bool,
    /// Disable legacy MCP session IDs for stateless streamable HTTP mode.
    #[arg(long)]
    stateless: bool,
    /// Explicitly enable or disable legacy MCP session IDs (overrides default `true`).
    #[arg(long)]
    legacy_session_mode: Option<bool>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    evolve_mcp::init_stderr_tracing(&cli.log_level);
    match cli.command {
        Commands::Init(a) => commands::init::exec(a).await,
        Commands::Run(a) => commands::run::exec(*a).await,
        Commands::Tune(a) => commands::tune::exec(a).await,
        Commands::Bench(a) => commands::bench::exec(a).await,
        Commands::Status(a) => commands::status::exec(a).await,
        Commands::Inspect(a) => commands::inspect::exec(a).await,
        Commands::Migrate(a) => commands::migrate::exec(a).await,
        Commands::Replay(a) => commands::replay::exec(a).await,
        Commands::Mcp(a) => exec_mcp(a).await,
        Commands::Ui(a) => commands::ui::exec(a).await,
        Commands::InitSkills(a) => commands::init_skills::exec(a).await,
    }
}

async fn exec_mcp(args: McpArgs) -> anyhow::Result<()> {
    let backend = evolve_mcp::default_backend(&args.state_dir);
    match args.transport {
        McpTransport::Stdio => {
            if args.with_ui {
                let (ui_state, bind) = (
                    evolve_ui::UiState::from_state_dir(&args.state_dir),
                    args.bind.clone(),
                );
                tokio::spawn(async move {
                    if let Err(e) = evolve_ui::serve(ui_state, &bind).await {
                        tracing::error!(error = %e, "embedded evolve-ui server failed");
                    }
                });
            }
            evolve_mcp::run_stdio(backend).await
        }
        McpTransport::Http => {
            let http_cfg = evolve_mcp::HttpConfig {
                legacy_session_mode: args.legacy_session_mode.unwrap_or(!args.stateless),
                ..evolve_mcp::HttpConfig::default()
            };
            if args.with_ui {
                evolve_ui::serve_with_extra(
                    evolve_ui::UiState::from_state_dir(&args.state_dir),
                    &args.bind,
                    Some(evolve_mcp::router(backend, http_cfg)),
                )
                .await
            } else {
                let addr = args
                    .bind
                    .parse()
                    .map_err(|e| anyhow::anyhow!("invalid --bind '{}': {e}", args.bind))?;
                evolve_mcp::run_http(backend, addr, http_cfg).await
            }
        }
    }
}
