//! CLI handler for `brachis init-skills [--target all|antigravity|claude|codex|cursor] [--scope global|project]`.

use anyhow::{Context, bail};
use brachis_mcp::skills_install::{SkillScope, SkillTarget, install_skills};
use clap::{Args, ValueEnum};
use std::path::PathBuf;

/// CLI client selector for `brachis init-skills`.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum TargetArg {
    All,
    Antigravity,
    Claude,
    Codex,
    Cursor,
}
impl From<TargetArg> for SkillTarget {
    fn from(v: TargetArg) -> Self {
        match v {
            TargetArg::All => Self::All,
            TargetArg::Antigravity => Self::Antigravity,
            TargetArg::Claude => Self::Claude,
            TargetArg::Codex => Self::Codex,
            TargetArg::Cursor => Self::Cursor,
        }
    }
}

/// CLI scope selector for `brachis init-skills`.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ScopeArg {
    Global,
    Project,
}
impl From<ScopeArg> for SkillScope {
    fn from(v: ScopeArg) -> Self {
        match v {
            ScopeArg::Global => Self::Global,
            ScopeArg::Project => Self::Project,
        }
    }
}

/// Arguments for `brachis init-skills`.
#[derive(Debug, Args)]
pub struct InitSkillsArgs {
    /// Target client(s) to install the Brachis MCP workflow skill for.
    #[arg(long, value_enum, default_value_t = TargetArg::All)]
    pub target: TargetArg,
    /// Install globally under `$HOME` or locally into `--project-dir`.
    #[arg(long, value_enum, default_value_t = ScopeArg::Project)]
    pub scope: ScopeArg,
    /// Project root directory used when `--scope project` is selected.
    #[arg(long, default_value = ".")]
    pub project_dir: PathBuf,
    /// Optional external `skills/` source directory overriding the embedded single source of truth.
    #[arg(long)]
    pub skills_dir: Option<PathBuf>,
}

/// Executes `brachis init-skills`.
pub async fn exec(args: InitSkillsArgs) -> anyhow::Result<()> {
    let home = match (
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty()),
        args.scope,
    ) {
        (Some(h), _) => h,
        (None, ScopeArg::Project) => PathBuf::new(),
        (None, ScopeArg::Global) => {
            bail!("HOME environment variable is not set for --scope global")
        }
    };
    let report = install_skills(
        &home,
        &args.project_dir,
        args.target.into(),
        args.scope.into(),
        args.skills_dir.as_deref(),
    )
    .context("failed to install Brachis skills")?;
    for item in &report.targets {
        println!(
            "Installed {} skills ({} files) for [{}] -> {}",
            item.skills_installed,
            item.files_written,
            item.clients.join(", "),
            item.destination.display()
        );
    }
    println!("\n--- Ready-to-paste MCP server config snippets ---");
    for (client, snippet) in &report.snippets {
        println!("\n[{client}]\n{snippet}");
    }
    Ok(())
}
