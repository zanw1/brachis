//! Architecture, dependency-boundary, stdio cleanliness, UI security, hygiene, and parity lints.
//! Safe for Wave 3 Condition C (0 skills, 0 docs).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;

use evolve_core::config::{EvolutionConfig, Preset};
use evolve_core::eval::makefun::verify_compliance;
use evolve_core::governor::preset_profile;
use uuid::Uuid;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repo root")
}

fn load_metadata() -> serde_json::Value {
    let out = Command::new("cargo")
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .current_dir(repo_root())
        .output()
        .expect("cargo metadata");
    assert!(out.status.success(), "cargo metadata failed: {}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).expect("metadata JSON")
}

fn transitive_workspace_deps(meta: &serde_json::Value, root_pkg: &str) -> HashSet<String> {
    let pkgs = meta["packages"].as_array().expect("packages");
    let mut direct: HashMap<String, Vec<String>> = HashMap::new();
    let ws_names: HashSet<String> = pkgs.iter().filter_map(|p| p["name"].as_str().map(str::to_owned)).collect();
    for p in pkgs {
        let name = p["name"].as_str().unwrap().to_owned();
        let deps = p["dependencies"].as_array().unwrap().iter()
            .filter_map(|d| d["name"].as_str())
            .filter(|n| ws_names.contains(*n))
            .map(str::to_owned)
            .collect();
        direct.insert(name, deps);
    }
    let (mut seen, mut q) = (HashSet::new(), VecDeque::from([root_pkg.to_owned()]));
    while let Some(cur) = q.pop_front() {
        if let Some(ds) = direct.get(&cur) {
            for d in ds {
                if seen.insert(d.clone()) { q.push_back(d.clone()); }
            }
        }
    }
    seen
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.is_dir() { return; }
    for entry in fs::read_dir(dir).expect("read_dir").flatten() {
        let p = entry.path();
        if p.is_dir() { collect_rs_files(&p, out); }
        else if p.extension().and_then(|e| e.to_str()) == Some("rs") { out.push(p); }
    }
}

fn strip_cfg_test(src: &str) -> &str {
    src.find("#[cfg(test)]").map_or(src, |idx| &src[..idx])
}

#[test]
fn mcp_must_not_depend_on_llm() {
    let deps = transitive_workspace_deps(&load_metadata(), "evolve-mcp");
    assert!(!deps.contains("evolve-llm"), "evolve-mcp transitively depends on evolve-llm: {deps:?}");
}

#[test]
fn ui_dep_boundary() {
    let deps = transitive_workspace_deps(&load_metadata(), "evolve-ui");
    assert!(!deps.contains("evolve-llm"), "evolve-ui depends on evolve-llm: {deps:?}");
    assert!(!deps.contains("evolve-mcp"), "evolve-ui depends on evolve-mcp: {deps:?}");
}

#[test]
fn mcp_stdio_no_stdout_prints() {
    let root = repo_root();
    let mut files = Vec::new();
    collect_rs_files(&root.join("crates/evolve-mcp/src"), &mut files);
    collect_rs_files(&root.join("crates/evolve-mcp/examples"), &mut files);
    assert!(!files.is_empty(), "expected evolve-mcp source files");
    for file in files {
        let raw = fs::read_to_string(&file).expect("read rs");
        let prod = strip_cfg_test(&raw);
        for (line_no, line) in prod.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") { continue; }
            for bad in ["println!", "print!", "std::io::stdout"] {
                assert!(!trimmed.contains(bad), "forbidden {bad} in {}:{}: {trimmed}", file.display(), line_no + 1);
            }
        }
    }
}

#[test]
fn ui_no_unsafe_dom_or_external_urls() {
    let assets_dir = repo_root().join("crates/evolve-ui/assets");
    assert!(assets_dir.is_dir(), "missing crates/evolve-ui/assets");
    for entry in fs::read_dir(&assets_dir).expect("read assets").flatten() {
        let p = entry.path();
        if !p.is_file() { continue; }
        let text = fs::read_to_string(&p).expect("read asset");
        for bad in [".innerHTML", "eval(", "document.write("] {
            assert!(!text.contains(bad), "unsafe DOM sink {bad} in {}", p.display());
        }
        for line in text.lines() {
            let lower = line.to_ascii_lowercase();
            if (lower.contains("http://") || lower.contains("https://"))
                && (lower.contains("<script") || lower.contains("<link") || lower.contains("<img") || lower.contains("src=") || lower.contains("href=") || lower.contains("@import") || lower.contains("url("))
            {
                panic!("external URL asset ref in {}: {line}", p.display());
            }
        }
    }
}

#[test]
fn repo_hygiene_gitignore_and_tracked() {
    let root = repo_root();
    let gitignore = fs::read_to_string(root.join(".gitignore")).expect("read .gitignore");
    for req in ["/target", "/references/", "/.evolve/", "*.db-wal", "*.db-shm", ".env"] {
        assert!(gitignore.lines().any(|l| l.trim() == req), ".gitignore missing {req:?}");
    }
    let out = Command::new("git").args(["ls-files"]).current_dir(&root).output().expect("git ls-files");
    assert!(out.status.success());
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let bad = line.starts_with("target/")
            || line.starts_with("references/")
            || line.starts_with(".evolve/")
            || line == ".env"
            || line.ends_with(".db-wal")
            || line.ends_with(".db-shm");
        assert!(!bad, "forbidden tracked artifact: {line}");
    }
}

#[test]
fn preset_and_config_bijection() {
    assert_eq!(Preset::all().len(), 12);
    for &preset in Preset::all() {
        assert_eq!(Preset::from_str(&preset.to_string()).expect("round-trip"), preset);
        let cfg = EvolutionConfig { preset, ..EvolutionConfig::default() };
        let back = EvolutionConfig::from_toml_str(&cfg.to_toml_string().expect("to_toml")).expect("from_toml");
        assert_eq!(back.preset, preset);
        assert_eq!(preset_profile(preset, &back).preset, preset);
    }
}

#[test]
fn golden_vectors_fully_covered() {
    let out = Command::new("python3")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .arg("tests/parity/check_golden_coverage.py")
        .current_dir(repo_root())
        .output()
        .expect("run check_golden_coverage.py");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "check_golden_coverage failed: {stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("missing_in_algo_unit (0)"), "missing golden vector coverage:\n{stdout}");
}

#[test]
fn makefun_compliance_enforced() {
    let base = std::env::temp_dir().join(format!("evolve-arch-comp-{}", Uuid::now_v7().simple()));
    let (clean, dirty) = (base.join("clean"), base.join("dirty"));
    fs::create_dir_all(&clean).unwrap();
    fs::create_dir_all(&dirty).unwrap();
    fs::write(clean.join("main.py"), "def solve(x):\n    return x + 1\n").unwrap();
    fs::write(dirty.join("main.py"), "import socket\n").unwrap();
    let ok_rep = verify_compliance(&clean);
    let bad_rep = verify_compliance(&dirty);
    let _ = fs::remove_dir_all(&base);
    assert!(ok_rep.ok, "clean dir failed: {ok_rep:?}");
    assert!(!bad_rep.ok, "dirty dir unexpectedly passed: {bad_rep:?}");
}

#[test]
fn skills_manifests_valid_if_present() {
    let skills_dir = repo_root().join("skills");
    if !skills_dir.is_dir() { return; }
    for entry in fs::read_dir(&skills_dir).expect("read skills").flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || !entry.path().is_dir() { continue; }
        let skill_md = entry.path().join("SKILL.md");
        assert!(skill_md.is_file(), "skill {name} missing SKILL.md");
        let text = fs::read_to_string(&skill_md).unwrap();
        assert!(text.starts_with("---\n"), "skill {name} missing YAML frontmatter");
    }
}

#[test]
fn strategy_names_consistent_across_evox_and_governor() {
    let evox_src = fs::read_to_string(repo_root().join("crates/evolve-core/src/selection/evox.rs"))
        .expect("read evox.rs");
    let start = evox_src.find("const KNOWN: &[&str] = &[").expect("KNOWN table in evox.rs");
    let tail = &evox_src[start + "const KNOWN: &[&str] = &[".len()..];
    let body = &tail[..tail.find("];").expect("closing ];")];
    let known: Vec<&str> = body
        .split('"')
        .enumerate()
        .filter_map(|(i, part)| (i % 2 == 1).then_some(part))
        .collect();
    assert!(!known.is_empty(), "parsed zero strategy names from evox.rs");

    for strat in known {
        // Pick a base preset whose default variant differs from `strat` so silent `_ => {}` fallthrough fails.
        let base_preset = if strat == "pareto_frequency" { Preset::Hybrid } else { Preset::Gepa };
        let base_default = preset_profile(base_preset, &EvolutionConfig { preset: base_preset, ..EvolutionConfig::default() }).parent_strategy;
        let mut cfg = EvolutionConfig { preset: base_preset, ..EvolutionConfig::default() };
        cfg.database.parent_strategy = Some(strat.to_owned());
        let resolved = preset_profile(base_preset, &cfg).parent_strategy;
        assert_ne!(
            std::mem::discriminant(&resolved),
            std::mem::discriminant(&base_default),
            "evox KNOWN strategy {strat:?} silently fell through in governor::preset_profile",
        );
    }
}

#[test]
fn database_config_no_duplicate_generic_aliases() {
    let cfg_src = fs::read_to_string(repo_root().join("crates/evolve-core/src/config.rs"))
        .expect("read config.rs");
    assert!(
        !cfg_src.contains(r#"alias = "temperature""#),
        "config.rs must not declare overly generic #[serde(alias = \"temperature\")]",
    );
}
