//! `brachis init`: scaffold `brachis.toml` for any of the 4 orthogonal modes (`adaptive`, `breakthrough`, `micro_kernel`, `portfolio`) or a read-only `make.fun` kit.

use anyhow::{Context, Result};
use brachis_core::{EvolutionConfig, Preset};
use clap::Args;
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Arguments for `brachis init`.
#[derive(Debug, Args)]
pub struct InitArgs {
    /// Target directory where `brachis.toml` and starter files are written.
    #[arg(default_value = ".")]
    pub output_dir: PathBuf,
    /// Evolutionary mode (`adaptive`, `breakthrough`, `micro_kernel`, `portfolio`; legacy aliases accepted).
    #[arg(long, default_value = "adaptive")]
    pub preset: String,
    /// Optional read-only `make.fun` contest kit directory (reads RULES.txt & examples/).
    #[arg(long)]
    pub makefun: Option<PathBuf>,
    /// Run name written into `brachis.toml`.
    #[arg(long)]
    pub name: Option<String>,
    /// Overwrite existing `brachis.toml` if present.
    #[arg(long)]
    pub force: bool,
}

/// Executes `brachis init`.
pub async fn exec(args: InitArgs) -> Result<()> {
    let preset: Preset = args
        .preset
        .parse()
        .with_context(|| format!("invalid preset '{}'", args.preset))?;
    fs::create_dir_all(&args.output_dir)
        .with_context(|| format!("creating {}", args.output_dir.display()))?;
    let mut cfg = EvolutionConfig::default();
    cfg.apply_preset(preset);
    cfg.run_name = args.name.clone().or_else(|| {
        args.makefun
            .as_deref()
            .and_then(Path::file_name)
            .map(|n| n.to_string_lossy().into_owned())
    });
    cfg.llm.models = brachis_llm::default_gemini_model_pool();
    let mut notes = Vec::new();
    if let Some(kit_dir) = &args.makefun {
        inspect_makefun_kit(kit_dir, &mut cfg, &mut notes)?;
        let eval_script = args.output_dir.join("eval_makefun.sh");
        if !eval_script.exists() || args.force {
            fs::write(
                &eval_script,
                format!(
                    "#!/bin/sh\nset -eu\n# Read-only wrapper generated from {}\nTARGET=\"${{EVOLVE_CANDIDATE_PATH:-${{1:-}}}}\"\nSANDBOX=\"${{EVOLVE_BENCH_SANDBOX:-local}}\"\nexec \"${{BRACHIS_BIN:-${{EVOLVE_BIN:-brachis}}}}\" bench --entry \"$TARGET\" --interpreter \"${{EVOLVE_PYTHON_BIN:-python3}}\" --sandbox \"$SANDBOX\" --json\n",
                    kit_dir.display()
                ),
            )
            .with_context(|| format!("writing {}", eval_script.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mut perms = fs::metadata(&eval_script)?.permissions();
                perms.set_mode(0o755);
                fs::set_permissions(&eval_script, perms)?;
            }
        }
        let abs_script = fs::canonicalize(&eval_script).unwrap_or(eval_script);
        let script_str = abs_script.to_string_lossy();
        let eval_cmd = if script_str
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/-_.:@".contains(&b))
        {
            format!("sh {script_str}")
        } else {
            format!("sh '{}'", script_str.replace('\'', "'\\''"))
        };
        cfg.evaluator.command = Some(eval_cmd);
        cfg.evaluator_file = None;
    } else {
        cfg.initial_program = Some(PathBuf::from("initial_program.py"));
        cfg.evaluator_file = Some(PathBuf::from("evaluator.py"));
        cfg.evaluator.command = None;
        cfg.language = Some("python".to_owned());
    }
    let config_path = args.output_dir.join("brachis.toml");
    if config_path.exists() && !args.force {
        anyhow::bail!(
            "{} already exists (pass --force to overwrite)",
            config_path.display()
        );
    }
    fs::write(&config_path, cfg.to_toml_string()?)
        .with_context(|| format!("writing {}", config_path.display()))?;
    println!(
        "Initialized Brachis project at {}\nPreset: {preset}",
        config_path.display()
    );
    for note in notes {
        println!("  - {note}");
    }
    Ok(())
}

fn inspect_makefun_kit(
    kit_dir: &Path,
    cfg: &mut EvolutionConfig,
    notes: &mut Vec<String>,
) -> Result<()> {
    if !kit_dir.exists() {
        anyhow::bail!("make.fun kit directory not found: {}", kit_dir.display());
    }
    cfg.language = Some("python".to_owned());
    let rules_path = kit_dir.join("RULES.txt");
    if rules_path.exists() {
        let rules = fs::read_to_string(&rules_path)
            .with_context(|| format!("reading {}", rules_path.display()))?;
        notes.push(format!("read RULES.txt ({} bytes)", rules.len()));
        if rules.to_ascii_lowercase().contains("timeout") {
            notes.push("RULES.txt mentions timeout constraints".to_owned());
        }
    } else {
        notes.push("RULES.txt not found (using defaults)".to_owned());
    }
    let examples_dir = kit_dir.join("examples");
    if examples_dir.is_dir() {
        notes.push(format!(
            "found examples/ ({} entries)",
            fs::read_dir(&examples_dir)
                .map(|rd| rd.flatten().count())
                .unwrap_or(0)
        ));
    }
    if let Some((c, p)) = ["entry.py", "main.py", "solution.py", "solve.py"]
        .into_iter()
        .map(|c| (c, kit_dir.join(c)))
        .find(|(_, p)| p.exists())
    {
        cfg.initial_program = Some(fs::canonicalize(&p).unwrap_or(p));
        notes.push(format!("detected initial candidate: {c}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[tokio::test]
    async fn m15_init_default_and_makefun_templates_are_consistent() {
        let dir = std::env::temp_dir().join(format!("evolve-init-rem-{}", Uuid::now_v7()));
        let default_dir = dir.join("default");
        exec(InitArgs {
            output_dir: default_dir.clone(),
            preset: "adaptive".into(),
            makefun: None,
            name: Some("demo".into()),
            force: true,
        })
        .await
        .expect("default init");
        let toml_text =
            fs::read_to_string(default_dir.join("brachis.toml")).expect("read brachis.toml");
        assert!(toml_text.contains("preset = \"adaptive\""));
        assert!(toml_text.contains("[metrology]"));
        assert!(toml_text.contains("[isolation]"));
        assert!(toml_text.contains("gemini-2.5-flash"));
        assert!(toml_text.contains("gemini-2.5-pro"));
        assert!(!toml_text.to_ascii_lowercase().contains("claude"));
        let cfg = EvolutionConfig::from_file(default_dir.join("brachis.toml")).expect("parse toml");
        assert_eq!(cfg.preset, Preset::Adaptive);
        assert_eq!(cfg.evaluator_file, Some(PathBuf::from("evaluator.py")));
        assert!(
            cfg.evaluator.command.is_none(),
            "default template must not set conflicting evaluator.command alongside evaluator_file"
        );

        let kit_dir = dir.join("kit");
        fs::create_dir_all(&kit_dir).unwrap();
        fs::write(kit_dir.join("entry.py"), "print(1)\n").unwrap();
        let mf_dir = dir.join("mf");
        exec(InitArgs {
            output_dir: mf_dir.clone(),
            preset: "adaptive".into(),
            makefun: Some(kit_dir),
            name: Some("mf-demo".into()),
            force: true,
        })
        .await
        .expect("makefun init");
        let script = fs::read_to_string(mf_dir.join("eval_makefun.sh")).expect("read script");
        assert!(script.contains("EVOLVE_CANDIDATE_PATH"));
        assert!(script.contains("--json"));

        let _ = fs::remove_dir_all(&dir);
    }
}
