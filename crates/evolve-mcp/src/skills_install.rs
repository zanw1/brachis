//! Cross-client skill installer backed by ablation-safe `rust-embed` over `../../skills`.
//! Ignores dotfiles (e.g., `.gitkeep`) and handles 0 bundled skills cleanly with snippets.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use rust_embed::Embed;
use serde::{Deserialize, Serialize};

#[derive(Embed)]
#[folder = "../../skills"]
#[allow_missing = true]
struct EmbeddedSkills;

/// Supported client targets for `evolve init-skills`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SkillTarget {
    All,
    Antigravity,
    Claude,
    Codex,
    Cursor,
}

impl SkillTarget {
    /// Expands [`SkillTarget::All`] into all concrete client targets.
    #[must_use]
    pub fn expand(self) -> &'static [Self] {
        match self {
            Self::All => &[Self::Antigravity, Self::Claude, Self::Codex, Self::Cursor],
            Self::Antigravity => &[Self::Antigravity],
            Self::Claude => &[Self::Claude],
            Self::Codex => &[Self::Codex],
            Self::Cursor => &[Self::Cursor],
        }
    }
    /// Returns the canonical lowercase CLI name for this target.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Antigravity => "antigravity",
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Cursor => "cursor",
        }
    }
}

/// Installation scope (`global` under `$HOME` or `project` under `<project_dir>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SkillScope {
    Global,
    Project,
}

/// Canonical list of bundled skill directory names.
pub const ALL_SKILL_NAMES: &[&str] = &["evolve-mcp"];

/// Resolves the exact installation directory for a concrete client target and scope.
#[must_use]
pub fn resolve_skills_dir(
    target: SkillTarget,
    scope: SkillScope,
    home: &Path,
    project_dir: &Path,
) -> PathBuf {
    match (target, scope) {
        (SkillTarget::Antigravity, SkillScope::Global) => home.join(".gemini/config/skills"),
        (SkillTarget::Claude, SkillScope::Global) => home.join(".claude/skills"),
        (SkillTarget::Claude, SkillScope::Project) => project_dir.join(".claude/skills"),
        (SkillTarget::Codex | SkillTarget::Cursor, SkillScope::Global) => {
            home.join(".agents/skills")
        }
        (
            SkillTarget::Antigravity | SkillTarget::Codex | SkillTarget::Cursor,
            SkillScope::Project,
        ) => project_dir.join(".agents/skills"),
        (SkillTarget::All, _) => unreachable!("call target.expand() before resolve_skills_dir"),
    }
}

/// Per-destination installation summary returned by [`install_skills`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstalledTarget {
    pub clients: Vec<String>,
    pub destination: PathBuf,
    pub files_written: usize,
    pub skills_installed: usize,
}

/// Aggregated report of installed skill destinations and MCP client config snippets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallReport {
    pub targets: Vec<InstalledTarget>,
    pub snippets: Vec<(String, String)>,
}

fn is_hidden(rel: &str) -> bool {
    rel.split('/').any(|seg| seg.starts_with('.'))
}

/// Installs bundled (or `source_dir`) skills into exact target directories, deduplicating shared dirs.
pub fn install_skills(
    home: &Path,
    project_dir: &Path,
    target: SkillTarget,
    scope: SkillScope,
    source_dir: Option<&Path>,
) -> std::io::Result<InstallReport> {
    let mut dirs: Vec<(PathBuf, Vec<String>)> = Vec::new();
    for c in target.expand() {
        let dest = resolve_skills_dir(*c, scope, home, project_dir);
        if let Some((_, list)) = dirs.iter_mut().find(|(p, _)| p == &dest) {
            list.push(c.as_str().to_owned());
        } else {
            dirs.push((dest, vec![c.as_str().to_owned()]));
        }
    }
    let mut targets = Vec::with_capacity(dirs.len());
    for (dest, clients) in dirs {
        let (files_written, skills_installed) = match source_dir {
            Some(src) => copy_skills_from_dir(src, &dest)?,
            None => write_embedded_skills(&dest)?,
        };
        targets.push(InstalledTarget {
            clients,
            destination: dest,
            files_written,
            skills_installed,
        });
    }
    let snippets = target
        .expand()
        .iter()
        .map(|c| (c.as_str().to_owned(), mcp_config_snippet(*c)))
        .collect();
    Ok(InstallReport { targets, snippets })
}

fn write_embedded_skills(dest: &Path) -> std::io::Result<(usize, usize)> {
    let (mut skills, mut files) = (BTreeSet::new(), 0usize);
    for raw in EmbeddedSkills::iter() {
        let rel = raw.replace('\\', "/");
        if is_hidden(&rel) {
            continue;
        }
        let Some(asset) = EmbeddedSkills::get(raw.as_ref()) else {
            continue;
        };
        let out = dest.join(&rel);
        if let Some(p) = out.parent() {
            fs::create_dir_all(p)?;
        }
        fs::write(&out, asset.data.as_ref())?;
        if let Some(s) = rel.split('/').next() {
            skills.insert(s.to_owned());
        }
        files += 1;
    }
    Ok((files, skills.len()))
}

fn copy_skills_from_dir(src: &Path, dest: &Path) -> std::io::Result<(usize, usize)> {
    if !src.exists() {
        return Ok((0, 0));
    }
    let (mut files, mut skills) = (0usize, 0usize);
    for e in fs::read_dir(src)? {
        let e = e?;
        if e.file_name().to_string_lossy().starts_with('.') || !e.file_type()?.is_dir() {
            continue;
        }
        let n = copy_tree(&e.path(), &dest.join(e.file_name()))?;
        if n > 0 {
            skills += 1;
            files += n;
        }
    }
    Ok((files, skills))
}

fn copy_tree(src: &Path, dest: &Path) -> std::io::Result<usize> {
    let mut n = 0usize;
    for e in fs::read_dir(src)? {
        let e = e?;
        if e.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let (ty, target) = (e.file_type()?, dest.join(e.file_name()));
        if ty.is_dir() {
            n += copy_tree(&e.path(), &target)?;
        } else if ty.is_file() {
            fs::create_dir_all(dest)?;
            fs::copy(e.path(), target)?;
            n += 1;
        }
    }
    Ok(n)
}

/// Returns a ready-to-paste MCP server configuration snippet for the given client.
#[must_use]
pub fn mcp_config_snippet(target: SkillTarget) -> String {
    let json = |hdr: &str| {
        format!(
            "# {hdr}\n{{\n  \"mcpServers\": {{\n    \"evolve\": {{\n      \"command\": \"evolve\",\n      \"args\": [\"mcp\", \"--transport\", \"stdio\"],\n      \"env\": {{ \"EVOLVE_LOG\": \"warn\" }}\n    }}\n  }}\n}}"
        )
    };
    match target {
        SkillTarget::Antigravity => json("Antigravity (~/.gemini/antigravity/mcp_config.json or Workspace MCP config)"),
        SkillTarget::Claude => json("Claude Code (.mcp.json or `claude mcp add`)"),
        SkillTarget::Cursor => json("Cursor (.cursor/mcp.json or ~/.cursor/mcp.json)"),
        SkillTarget::Codex => "# Codex CLI (~/.codex/config.toml)\n[mcp_servers.evolve]\ncommand = \"evolve\"\nargs = [\"mcp\", \"--transport\", \"stdio\"]\nenv = { EVOLVE_LOG = \"warn\" }".to_owned(),
        SkillTarget::All => "Pass a concrete SkillTarget to render a single snippet.".to_owned(),
    }
}
