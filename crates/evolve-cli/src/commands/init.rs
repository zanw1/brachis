//! `evolve init`: scaffold `evolve.toml` for any of the 12 presets or a read-only `make.fun` kit.

use std::{fs, path::{Path, PathBuf}};
use anyhow::{Context, Result};
use clap::Args;
use evolve_core::{EvolutionConfig, ModelEndpointConfig, Preset};

/// Arguments for `evolve init`.
#[derive(Debug, Args)]
pub struct InitArgs {
    /// Target directory where `evolve.toml` and starter files are written.
    #[arg(default_value = ".")] pub output_dir: PathBuf,
    /// Evolutionary preset (all 12 presets supported).
    #[arg(long, default_value = "hybrid")] pub preset: String,
    /// Optional read-only `make.fun` contest kit directory (reads RULES.txt & examples/).
    #[arg(long)] pub makefun: Option<PathBuf>,
    /// Run name written into `evolve.toml`.
    #[arg(long)] pub name: Option<String>,
    /// Overwrite existing `evolve.toml` if present.
    #[arg(long)] pub force: bool,
}

/// Executes `evolve init`.
pub async fn exec(args: InitArgs) -> Result<()> {
    let preset: Preset = args.preset.parse().with_context(|| format!("invalid preset '{}'", args.preset))?;
    fs::create_dir_all(&args.output_dir).with_context(|| format!("creating {}", args.output_dir.display()))?;
    let mut cfg = EvolutionConfig::default();
    cfg.apply_preset(preset);
    cfg.run_name = args.name.clone().or_else(|| args.makefun.as_deref().and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned()));
    cfg.llm.models = vec![ModelEndpointConfig {
        name: "gpt-4.1-mini".to_owned(), api_base: Some("https://api.openai.com/v1".to_owned()),
        api_key_env: Some("OPENAI_API_KEY".to_owned()), ..ModelEndpointConfig::default()
    }];
    let mut notes = Vec::new();
    if let Some(kit_dir) = &args.makefun {
        inspect_makefun_kit(kit_dir, &mut cfg, &mut notes)?;
        let eval_script = args.output_dir.join("eval_makefun.sh");
        if !eval_script.exists() || args.force {
            fs::write(&eval_script, format!("#!/bin/sh\nset -eu\n# Read-only wrapper generated from {}\nevolve bench --entry \"$1\"\n", kit_dir.display()))
                .with_context(|| format!("writing {}", eval_script.display()))?;
            #[cfg(unix)] {
                use std::os::unix::fs::PermissionsExt;
                let mut perms = fs::metadata(&eval_script)?.permissions();
                perms.set_mode(0o755);
                fs::set_permissions(&eval_script, perms)?;
            }
            cfg.evaluator.command = Some(format!("sh {}", eval_script.display()));
            cfg.evaluator_file = Some(eval_script);
        }
    } else {
        cfg.initial_program = Some(PathBuf::from("initial_program.py"));
        cfg.evaluator_file = Some(PathBuf::from("evaluator.py"));
        cfg.evaluator.command = Some("python3 evaluator.py".to_owned());
        cfg.language = Some("python".to_owned());
    }
    let config_path = args.output_dir.join("evolve.toml");
    if config_path.exists() && !args.force { anyhow::bail!("{} already exists (pass --force to overwrite)", config_path.display()); }
    fs::write(&config_path, cfg.to_toml_string()?).with_context(|| format!("writing {}", config_path.display()))?;
    println!("Initialized evolve-rs project at {}\nPreset: {preset}", config_path.display());
    for note in notes { println!("  - {note}"); }
    Ok(())
}

fn inspect_makefun_kit(kit_dir: &Path, cfg: &mut EvolutionConfig, notes: &mut Vec<String>) -> Result<()> {
    if !kit_dir.exists() { anyhow::bail!("make.fun kit directory not found: {}", kit_dir.display()); }
    cfg.language = Some("python".to_owned());
    let rules_path = kit_dir.join("RULES.txt");
    if rules_path.exists() {
        let rules = fs::read_to_string(&rules_path).with_context(|| format!("reading {}", rules_path.display()))?;
        notes.push(format!("read RULES.txt ({} bytes)", rules.len()));
        if rules.to_ascii_lowercase().contains("timeout") { notes.push("RULES.txt mentions timeout constraints".to_owned()); }
    } else {
        notes.push("RULES.txt not found (using defaults)".to_owned());
    }
    let examples_dir = kit_dir.join("examples");
    if examples_dir.is_dir() {
        notes.push(format!("found examples/ ({} entries)", fs::read_dir(&examples_dir).map(|rd| rd.flatten().count()).unwrap_or(0)));
    }
    if let Some((c, p)) = ["entry.py", "main.py", "solution.py", "solve.py"].into_iter().map(|c| (c, kit_dir.join(c))).find(|(_, p)| p.exists()) {
        cfg.initial_program = Some(p);
        notes.push(format!("detected initial candidate: {c}"));
    }
    Ok(())
}
