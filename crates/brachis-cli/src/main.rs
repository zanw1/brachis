//! Main CLI entry point (`evolve`) for the `Brachis` workspace.

mod commands;

use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

#[global_allocator]
static ALLOC: brachis_api::MontyLimitedAllocator = brachis_api::MontyLimitedAllocator;

#[derive(Debug, Parser)]
#[command(
    name = "brachis",
    version,
    about = "Native Rust evolutionary algorithm discovery and synthesis engine with CLI, 6-tool MCP adapter, and live Web UI"
)]
struct Cli {
    /// Tracing verbosity level (written strictly to stderr).
    #[arg(long, global = true, env = "BRACHIS_LOG", default_value = "info")]
    log_level: String,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Scaffold a new Brachis project or make.fun evaluation kit.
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
    /// Migrate external YAML/TOML configs or checkpoint directories (`metadata.json` + `programs/`) to Brachis format.
    Migrate(commands::migrate::MigrateArgs),
    /// Replay and verify tamper-evident forensic ledger hash chains.
    Replay(commands::replay::ReplayArgs),
    /// Start the MCP server (`stdio` or Streamable `http`, optionally merged with `brachis-ui`).
    Mcp(McpArgs),
    /// Launch the embedded web dashboard over live/persisted WAL SQLite state.
    Ui(commands::ui::UiArgs),
    /// Install the Brachis MCP workflow skill across agent clients.
    InitSkills(commands::init_skills::InitSkillsArgs),
    /// List registered domain commands and optionally emit their JSON input schemas.
    Tools(commands::agent::ToolsArgs),
    /// Invoke any registered domain command in-process with zero API key required.
    Call(commands::agent::CallArgs),
    /// Read any `brachis://` resource directly from local state without an LLM key.
    Resource(commands::agent::ResourceArgs),
    /// Fetch the next evolution task ticket for a run/island.
    Step(commands::agent::StepArgs),
    /// Unified workspace lifecycle command (`brachis-api::WorkspaceCommand`).
    Workspace(commands::agent::DomainCliArgs<brachis_api::WorkspaceCommand>),
    /// Unified evolution loop command (`brachis-api::EvolveCommand`).
    Evolve(commands::agent::DomainCliArgs<brachis_api::EvolveCommand>),
    /// Unified evaluation command (`brachis-api::EvaluateCommand`).
    Evaluate(commands::agent::DomainCliArgs<brachis_api::EvaluateCommand>),
    /// Unified synthesis command (`brachis-api::SynthesizeCommand`).
    Synthesize(commands::agent::DomainCliArgs<brachis_api::SynthesizeCommand>),
    /// Unified diagnostics command (`brachis-api::DiagnoseCommand`).
    Diagnose(commands::agent::DomainCliArgs<brachis_api::DiagnoseCommand>),
    /// Bounded Code Mode script runner (`brachis-api::ExecCommand`).
    Exec(commands::agent::DomainCliArgs<brachis_api::ExecCommand>),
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
    #[arg(long, default_value = ".brachis")]
    state_dir: PathBuf,
    /// TCP bind address for `--transport http` (loopback only by default).
    #[arg(long, default_value = brachis_ui::DEFAULT_BIND_ADDR)]
    bind: String,
    /// Merge the embedded `brachis-ui` dashboard onto the exact same HTTP port (`--transport http`).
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
    use std::io::IsTerminal;
    // Arm a generous global ceiling so Monty's per-script `ResourceLimits::max_memory` stays active.
    if let Err(err) = brachis_api::arm_hard_memory_limit(Some(2 * 1024 * 1024 * 1024)) {
        eprintln!("warning: failed arming MontyLimitedAllocator hard limit: {err}");
    }
    let cli = Cli::parse();
    let default_spec = format!("{},egglog=warn", cli.log_level);
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .or_else(|_| {
            std::env::var("EVOLVE_LOG")
                .map(|legacy| tracing_subscriber::EnvFilter::new(format!("{legacy},egglog=warn")))
        })
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_spec));
    if tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(std::io::stderr().is_terminal())
        .try_init()
        .is_err()
    {
        tracing::debug!("tracing subscriber already initialized");
    }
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
        Commands::Tools(a) => commands::agent::exec_tools(a).await,
        Commands::Call(a) => commands::agent::exec_call(a).await,
        Commands::Resource(a) => commands::agent::exec_resource(a).await,
        Commands::Step(a) => commands::agent::exec_step(a).await,
        Commands::Workspace(a) => commands::agent::exec_workspace(a).await,
        Commands::Evolve(a) => commands::agent::exec_evolve(a).await,
        Commands::Evaluate(a) => commands::agent::exec_evaluate(a).await,
        Commands::Synthesize(a) => commands::agent::exec_synthesize(a).await,
        Commands::Diagnose(a) => commands::agent::exec_diagnose(a).await,
        Commands::Exec(a) => commands::agent::exec_script(a).await,
    }
}

async fn exec_mcp(args: McpArgs) -> anyhow::Result<()> {
    let service = brachis_mcp::default_service(&args.state_dir);
    match args.transport {
        McpTransport::Stdio => {
            if args.with_ui {
                let (ui_state, bind) = (
                    brachis_ui::UiState::from_state_dir(&args.state_dir),
                    args.bind.clone(),
                );
                tokio::spawn(async move {
                    if let Err(e) = brachis_ui::serve(ui_state, &bind).await {
                        tracing::error!(error = %e, "embedded brachis-ui server failed");
                    }
                });
            }
            brachis_mcp::run_stdio(service).await
        }
        McpTransport::Http => {
            let addr: std::net::SocketAddr = args
                .bind
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid --bind '{}': {e}", args.bind))?;
            let http_cfg = brachis_mcp::HttpConfig {
                legacy_session_mode: args.legacy_session_mode.unwrap_or(!args.stateless),
                ..brachis_mcp::HttpConfig::default()
            }
            .with_bind_addr(addr);
            if args.with_ui {
                brachis_ui::serve_with_extra(
                    brachis_ui::UiState::from_state_dir(&args.state_dir),
                    &args.bind,
                    Some(brachis_mcp::router(service, http_cfg)),
                )
                .await
            } else {
                brachis_mcp::run_http(service, addr, http_cfg).await
            }
        }
    }
}
