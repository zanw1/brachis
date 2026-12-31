//! Build-time provenance script emitting Git HEAD, dirty status, source tree SHA-256,
//! target/profile, and compiled features for `brachis-core` (`Plan 03 §2.2`, `R01`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};

fn run_git(repo_root: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let out = Command::new("git")
        .args(args)
        .current_dir(repo_root)
        .output()
        .ok()?;
    out.status.success().then_some(out.stdout)
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if matches!(
            name_str.as_ref(),
            "target" | ".git" | ".brachis" | "references"
        ) {
            continue;
        }
        if p.is_dir() {
            collect_rs_files(&p, out);
        } else if matches!(
            p.extension().and_then(|e| e.to_str()),
            Some("rs" | "toml" | "json")
        ) {
            out.push(p);
        }
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_owned());
    let repo_root = Path::new(&manifest_dir)
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| Path::new(&manifest_dir).to_path_buf());

    println!("cargo:rerun-if-changed=build.rs");
    let git_head_path = repo_root.join(".git/HEAD");
    if git_head_path.exists() {
        println!("cargo:rerun-if-changed={}", git_head_path.display());
    }

    let git_head = run_git(&repo_root, &["rev-parse", "--short=12", "HEAD"])
        .and_then(|b| String::from_utf8(b).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());

    let status_bytes = run_git(&repo_root, &["status", "--porcelain"]).unwrap_or_default();
    let git_dirty = !status_bytes.iter().all(|b| b.is_ascii_whitespace());

    let mut files = Vec::new();
    collect_rs_files(&repo_root.join("crates"), &mut files);
    files.sort();
    let mut hasher = Sha256::new();
    hasher.update(b"brachis-source-tree\0");
    for f in files {
        if let Ok(rel) = f.strip_prefix(&repo_root)
            && let Ok(bytes) = fs::read(&f)
        {
            hasher.update(rel.to_string_lossy().replace('\\', "/").as_bytes());
            hasher.update(b"\0");
            hasher.update(&bytes);
            hasher.update(b"\0");
        }
    }
    let source_tree_sha256 = hex_encode(hasher.finalize().as_slice());

    let mut features = Vec::new();
    if env::var_os("CARGO_FEATURE_GP_EGO").is_some() {
        features.push("gp-ego");
    }
    let compiled_features = features.join(",");
    let feat_suffix = if features.is_empty() {
        String::new()
    } else {
        format!("+{}", features.join("."))
    };
    let profile = env::var("PROFILE").unwrap_or_else(|_| "unknown".to_owned());
    let target = env::var("TARGET").unwrap_or_else(|_| "unknown".to_owned());
    let pkg_ver = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.1.0".to_owned());
    let dirty_tag = if git_dirty { "dirty" } else { "clean" };
    let build_id = format!(
        "brachis-core-{pkg_ver}+{git_head}.{dirty_tag}.{}{feat_suffix}.{profile}",
        &source_tree_sha256[..12]
    );

    println!("cargo:rustc-env=BRACHIS_GIT_HEAD={git_head}");
    println!("cargo:rustc-env=BRACHIS_GIT_DIRTY={git_dirty}");
    println!("cargo:rustc-env=BRACHIS_SOURCE_TREE_SHA256={source_tree_sha256}");
    println!("cargo:rustc-env=BRACHIS_BUILD_PROFILE={profile}");
    println!("cargo:rustc-env=BRACHIS_BUILD_TARGET={target}");
    println!("cargo:rustc-env=BRACHIS_COMPILED_FEATURES={compiled_features}");
    println!("cargo:rustc-env=BRACHIS_ENGINE_BUILD_ID={build_id}");
}
