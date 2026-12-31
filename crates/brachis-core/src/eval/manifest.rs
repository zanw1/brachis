//! Content-addressed candidate, build, protocol, and runtime execution manifests
//! enforcing strict pre-evaluation source resolution and post-evaluation artifact identity.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{BrachisError, Result};
use crate::model::CandidateId;

/// Cross-system wire contract version (`contract_version = 1`), decoupled from crate semver.
pub const CONTRACT_VERSION: u32 = 1;

/// Compile-time engine build identifier reported in recovery snapshots, capabilities, and status handshakes.
#[must_use]
pub const fn engine_build_id() -> &'static str {
    env!("BRACHIS_ENGINE_BUILD_ID")
}

/// Logical file classification recorded in a deterministic [`ArtifactManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManifestFileKind {
    /// Standard regular file.
    Regular,
    /// Executable regular file.
    Executable,
}

impl ManifestFileKind {
    /// Canonical stable string tag used in deterministic manifest hashing.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Regular => "regular",
            Self::Executable => "executable",
        }
    }
}

/// Single normalized file entry inside an [`ArtifactManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestEntry {
    /// Normalized `/` relative path under the frozen root.
    pub relative_path: String,
    /// Logical file type tag.
    pub file_kind: ManifestFileKind,
    /// Executable permission bit (platform-normalized).
    pub executable: bool,
    /// Exact byte length of raw file content.
    pub byte_len: u64,
    /// Lowercase hex SHA-256 digest of raw file bytes.
    pub sha256: String,
}

/// Content-addressed manifest over a sorted set of relative files, free of host paths,
/// timestamps, or machine usernames.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ArtifactManifest {
    /// Deterministically sorted file entries (`relative_path` ascending).
    pub entries: Vec<ManifestEntry>,
    /// Explicit normalized entrypoint relative path when applicable.
    pub entrypoint: Option<String>,
    /// Canonical SHA-256 digest of the encoded manifest.
    pub manifest_hash: String,
}

/// Deterministic build recipe and dependency digest producing `build_hash`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildDescriptor {
    /// Canonical recipe or builder script digest.
    pub recipe_hash: String,
    /// Runtime/compiler toolchain fingerprint (e.g. Python/Clang target tuple).
    pub toolchain_fingerprint: String,
    /// Named external data or precomputed table digests.
    #[serde(default)]
    pub dependency_hashes: BTreeMap<String, String>,
    /// Canonical SHA-256 digest over recipe, toolchain, and sorted dependencies.
    pub build_hash: String,
}

impl BuildDescriptor {
    /// Computes a deterministic [`BuildDescriptor`] from recipe, toolchain, and dependency hashes.
    #[must_use]
    pub fn new(
        recipe_hash: impl Into<String>,
        toolchain_fingerprint: impl Into<String>,
        dependency_hashes: BTreeMap<String, String>,
    ) -> Self {
        let recipe_hash = recipe_hash.into();
        let toolchain_fingerprint = toolchain_fingerprint.into();
        let mut hasher = Sha256::new();
        hasher.update(b"evolve-build-manifest\0");
        hasher.update(recipe_hash.as_bytes());
        hasher.update(b"\0");
        hasher.update(toolchain_fingerprint.as_bytes());
        hasher.update(b"\0");
        for (k, v) in &dependency_hashes {
            hasher.update(k.as_bytes());
            hasher.update(b"=");
            hasher.update(v.as_bytes());
            hasher.update(b"\n");
        }
        let build_hash = hex_sha256(hasher.finalize().as_slice());
        Self {
            recipe_hash,
            toolchain_fingerprint,
            dependency_hashes,
            build_hash,
        }
    }
}

/// Evaluation protocol fingerprint binding evaluator, dataset, timing, formula, and required metrics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolDescriptor {
    /// SHA-256 digest of the evaluator script or binary specification.
    pub evaluator_hash: String,
    /// Dataset / fixture suite version tag.
    pub dataset_version: String,
    /// Timing and pairing protocol identifier (e.g. `paired_external` or `abba_bridge`).
    pub timing_protocol: String,
    /// Primary score formula identifier.
    pub scoring_formula: String,
    /// Execution sandbox / container / host environment tag.
    pub environment_id: String,
    /// Mandatory scalar metrics required for promotion eligibility.
    #[serde(default)]
    pub required_metrics: Vec<String>,
    /// Canonical SHA-256 digest of all protocol fields.
    pub protocol_hash: String,
}

impl ProtocolDescriptor {
    /// Constructs a canonical [`ProtocolDescriptor`] and computes its `protocol_hash`.
    #[must_use]
    pub fn new(
        evaluator_hash: impl Into<String>,
        dataset_version: impl Into<String>,
        timing_protocol: impl Into<String>,
        scoring_formula: impl Into<String>,
        environment_id: impl Into<String>,
        mut required_metrics: Vec<String>,
    ) -> Self {
        let evaluator_hash = evaluator_hash.into();
        let dataset_version = dataset_version.into();
        let timing_protocol = timing_protocol.into();
        let scoring_formula = scoring_formula.into();
        let environment_id = environment_id.into();
        required_metrics.sort();
        required_metrics.dedup();

        let mut hasher = Sha256::new();
        hasher.update(b"evolve-protocol-descriptor\0");
        for field in [
            evaluator_hash.as_str(),
            dataset_version.as_str(),
            timing_protocol.as_str(),
            scoring_formula.as_str(),
            environment_id.as_str(),
        ] {
            hasher.update(field.as_bytes());
            hasher.update(b"\0");
        }
        for req in &required_metrics {
            hasher.update(req.as_bytes());
            hasher.update(b",");
        }
        let protocol_hash = hex_sha256(hasher.finalize().as_slice());
        Self {
            evaluator_hash,
            dataset_version,
            timing_protocol,
            scoring_formula,
            environment_id,
            required_metrics,
            protocol_hash,
        }
    }
}

/// Complete frozen identity bound to an evaluation attempt prior to dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenCandidateIdentity {
    /// Wire contract version (`1`).
    pub contract_version: u32,
    /// Frozen source manifest.
    pub source_manifest: ArtifactManifest,
    /// Shortcut for `source_manifest.manifest_hash`.
    pub source_hash: String,
    /// Optional build recipe and external dependency manifest.
    pub build: Option<BuildDescriptor>,
    /// Expected runtime artifact manifest (including built tables/assets).
    pub expected_execution_manifest: ArtifactManifest,
    /// Shortcut for `expected_execution_manifest.manifest_hash`.
    pub expected_execution_hash: String,
    /// Evaluation protocol digest.
    pub protocol_hash: String,
    /// Fixed incumbent/comparison baseline candidate ID (empty only for initial seed).
    pub baseline_id: Option<CandidateId>,
}

/// Outcome of verifying the executor's independently computed runtime manifest against the
/// expected frozen execution manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManifestVerificationVerdict {
    /// Executor independently hashed loaded files and every entry matched `expected_execution_hash`.
    VerifiedMatch { execution_hash: String },
    /// Executor merely echoed a hash string or omitted independent per-file entries.
    UnverifiedEcho {
        expected_hash: String,
        echoed_hash: Option<String>,
        reason: String,
    },
    /// Executor independently reported an actual runtime manifest that differs from expected.
    Mismatch {
        expected_hash: String,
        actual_hash: String,
        diff_paths: Vec<String>,
    },
}

impl ManifestVerificationVerdict {
    /// Returns `true` strictly when independent per-file manifest verification succeeded.
    #[must_use]
    pub const fn is_verified_match(&self) -> bool {
        matches!(self, Self::VerifiedMatch { .. })
    }
}

/// Normalizes a candidate path strictly relative to an explicit root, rejecting traversal,
/// absolute paths, internal `.brachis/` state prefixes, and empty segments.
pub fn normalize_strict_relative_path(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(BrachisError::Validation(
            "candidate relative path must not be empty".to_owned(),
        ));
    }
    if trimmed.contains('\\') {
        return Err(BrachisError::Validation(format!(
            "candidate path {raw:?} must use '/' separators without backslashes"
        )));
    }
    let path = Path::new(trimmed);
    if path.is_absolute() {
        return Err(BrachisError::Validation(format!(
            "candidate path {raw:?} must be relative to the active source root, not absolute"
        )));
    }
    let mut parts = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(os) => {
                let seg = os.to_str().ok_or_else(|| {
                    BrachisError::Validation(format!("non-UTF-8 segment in candidate path {raw:?}"))
                })?;
                if seg.is_empty() {
                    return Err(BrachisError::Validation(format!(
                        "empty path segment in {raw:?}"
                    )));
                }
                parts.push(seg);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(BrachisError::Validation(format!(
                    "path traversal is forbidden in candidate path {raw:?}"
                )));
            }
        }
    }
    if parts.is_empty() {
        return Err(BrachisError::Validation(format!(
            "candidate path {raw:?} resolves to root directory"
        )));
    }
    if parts[0] == ".brachis"
        || parts
            .windows(2)
            .any(|w| w[0] == "branches" && is_branch_slot_segment(w[1]))
    {
        return Err(BrachisError::Validation(format!(
            "candidate path {raw:?} contains internal '.brachis' or repeated branch worktree prefix; pass paths relative to the bound branch root"
        )));
    }
    Ok(parts.join("/"))
}

fn is_branch_slot_segment(seg: &str) -> bool {
    seg.strip_prefix('b')
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

impl ArtifactManifest {
    /// Builds an [`ArtifactManifest`] from deterministic entries and optional explicit `entrypoint`.
    pub fn from_entries(
        mut entries: Vec<ManifestEntry>,
        entrypoint: Option<String>,
    ) -> Result<Self> {
        entries.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
        for pair in entries.windows(2) {
            if pair[0].relative_path == pair[1].relative_path {
                return Err(BrachisError::Validation(format!(
                    "duplicate logical path '{}' in artifact manifest",
                    pair[0].relative_path
                )));
            }
        }
        let normalized_ep = match entrypoint {
            Some(ep) => {
                let norm = normalize_strict_relative_path(&ep)?;
                if !entries.is_empty() && !entries.iter().any(|e| e.relative_path == norm) {
                    return Err(BrachisError::Validation(format!(
                        "explicit entrypoint '{norm}' is missing from candidate manifest"
                    )));
                }
                Some(norm)
            }
            None => None,
        };
        let manifest_hash = compute_manifest_hash(&entries, normalized_ep.as_deref());
        Ok(Self {
            entries,
            entrypoint: normalized_ep,
            manifest_hash,
        })
    }

    /// Freezes an in-memory multi-file (or single-file fallback) candidate into a canonical [`ArtifactManifest`].
    pub fn from_in_memory_files(
        files: &BTreeMap<String, String>,
        fallback_code: &str,
        entrypoint: Option<&str>,
    ) -> Result<Self> {
        let mut entries = Vec::new();
        let mut seen = BTreeSet::new();
        if files.is_empty() {
            let ep = entrypoint.unwrap_or("main.py");
            let norm = normalize_strict_relative_path(ep)?;
            let bytes = fallback_code.as_bytes();
            entries.push(ManifestEntry {
                relative_path: norm.clone(),
                file_kind: ManifestFileKind::Regular,
                executable: false,
                byte_len: bytes.len() as u64,
                sha256: sha256_hex(bytes),
            });
            return Self::from_entries(entries, Some(norm));
        }
        for (raw_path, content) in files {
            let norm = normalize_strict_relative_path(raw_path)?;
            if !seen.insert(norm.clone()) {
                return Err(BrachisError::Validation(format!(
                    "duplicate logical candidate path '{norm}'"
                )));
            }
            let bytes = content.as_bytes();
            entries.push(ManifestEntry {
                relative_path: norm,
                file_kind: ManifestFileKind::Regular,
                executable: false,
                byte_len: bytes.len() as u64,
                sha256: sha256_hex(bytes),
            });
        }
        let ep_opt = match entrypoint {
            Some(ep) => Some(normalize_strict_relative_path(ep)?),
            None => entries.first().map(|e| e.relative_path.clone()),
        };
        Self::from_entries(entries, ep_opt)
    }

    /// Strictly resolves and freezes `relative_paths` under `root` WITHOUT falling back to any
    /// parent workspace directory. Rejects symlinks, escaping files, duplicates, and missing files.
    pub fn from_directory_strict(
        root: &Path,
        relative_paths: &[String],
        explicit_entrypoint: Option<&str>,
    ) -> Result<(Self, BTreeMap<String, Vec<u8>>)> {
        if relative_paths.is_empty() {
            return Err(BrachisError::Validation(
                "candidate_paths must contain at least one relative file".to_owned(),
            ));
        }
        if !root.is_dir() {
            return Err(BrachisError::Validation(format!(
                "bound source root '{}' does not exist or is not a directory",
                root.display()
            )));
        }
        let canonical_root = fs::canonicalize(root).map_err(|e| BrachisError::io_path(root, e))?;
        let mut seen = BTreeSet::new();
        let mut entries = Vec::with_capacity(relative_paths.len());
        let mut raw_snapshots = BTreeMap::new();

        for raw in relative_paths {
            let norm = normalize_strict_relative_path(raw)?;
            if !seen.insert(norm.clone()) {
                return Err(BrachisError::Validation(format!(
                    "duplicate logical candidate path '{norm}'"
                )));
            }
            let full = root.join(&norm);
            let symlink_meta = fs::symlink_metadata(&full).map_err(|_| {
                BrachisError::Validation(format!(
                    "missing candidate file '{norm}' under bound root '{}'",
                    root.display()
                ))
            })?;
            if symlink_meta.file_type().is_symlink() {
                return Err(BrachisError::Validation(format!(
                    "symlink candidate file '{norm}' is forbidden in frozen snapshot"
                )));
            }
            if !symlink_meta.is_file() {
                return Err(BrachisError::Validation(format!(
                    "candidate path '{norm}' is not a regular file"
                )));
            }
            let canon_file =
                fs::canonicalize(&full).map_err(|e| BrachisError::io_path(&full, e))?;
            if !canon_file.starts_with(&canonical_root) {
                return Err(BrachisError::Validation(format!(
                    "candidate path '{norm}' escapes bound root '{}'",
                    root.display()
                )));
            }
            let bytes = fs::read(&canon_file).map_err(|e| BrachisError::io_path(&canon_file, e))?;
            let executable = is_executable_metadata(&symlink_meta);
            let file_kind = if executable {
                ManifestFileKind::Executable
            } else {
                ManifestFileKind::Regular
            };
            entries.push(ManifestEntry {
                relative_path: norm.clone(),
                file_kind,
                executable,
                byte_len: bytes.len() as u64,
                sha256: sha256_hex(&bytes),
            });
            raw_snapshots.insert(norm, bytes);
        }

        let ep = match explicit_entrypoint {
            Some(raw_ep) => Some(normalize_strict_relative_path(raw_ep)?),
            None if relative_paths.len() == 1 => {
                Some(normalize_strict_relative_path(&relative_paths[0])?)
            }
            None => Some(normalize_strict_relative_path(&relative_paths[0])?),
        };
        let manifest = Self::from_entries(entries, ep)?;
        Ok((manifest, raw_snapshots))
    }

    /// Independently scans a staged runtime directory (including built artifacts like `pdb.txt`)
    /// to compute the actual runtime [`ArtifactManifest`].
    pub fn scan_runtime_directory(root: &Path, entrypoint: Option<&str>) -> Result<Self> {
        if !root.is_dir() {
            return Err(BrachisError::Validation(format!(
                "runtime directory '{}' does not exist",
                root.display()
            )));
        }
        let mut entries = Vec::new();
        collect_runtime_entries(root, root, &mut entries)?;
        let ep = match entrypoint {
            Some(e) => {
                let norm = normalize_strict_relative_path(e)?;
                entries
                    .iter()
                    .any(|item| item.relative_path == norm)
                    .then_some(norm)
            }
            None => None,
        };
        Self::from_entries(entries, ep)
    }
}

fn collect_runtime_entries(base: &Path, dir: &Path, out: &mut Vec<ManifestEntry>) -> Result<()> {
    let rd = fs::read_dir(dir).map_err(|e| BrachisError::io_path(dir, e))?;
    for item in rd {
        let entry = item.map_err(|e| BrachisError::io_path(dir, e))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == ".git"
            || name_str == "__pycache__"
            || name_str == ".brachis"
            || name_str.ends_with(".pyc")
            || name_str.starts_with(".evolve_tmp_")
        {
            continue;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| BrachisError::io_path(&path, e))?;
        if meta.file_type().is_symlink() {
            return Err(BrachisError::Validation(format!(
                "illegal symlink '{}' found in runtime directory",
                path.display()
            )));
        }
        if meta.is_dir() {
            collect_runtime_entries(base, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(base)
                .map_err(|_| {
                    BrachisError::Validation(format!(
                        "runtime file '{}' outside base '{}'",
                        path.display(),
                        base.display()
                    ))
                })?
                .to_string_lossy()
                .replace('\\', "/");
            let bytes = fs::read(&path).map_err(|e| BrachisError::io_path(&path, e))?;
            let executable = is_executable_metadata(&meta);
            out.push(ManifestEntry {
                relative_path: rel,
                file_kind: if executable {
                    ManifestFileKind::Executable
                } else {
                    ManifestFileKind::Regular
                },
                executable,
                byte_len: bytes.len() as u64,
                sha256: sha256_hex(&bytes),
            });
        }
    }
    Ok(())
}

/// Verifies an executor-reported runtime manifest against `expected`.
///
/// Echoing `reported_hash` without independent `reported_entries` is classified as
/// [`ManifestVerificationVerdict::UnverifiedEcho`] and never treated as verified.
#[must_use]
pub fn verify_runtime_manifest(
    expected: &ArtifactManifest,
    reported_hash: Option<&str>,
    reported_entries: Option<&[ManifestEntry]>,
) -> ManifestVerificationVerdict {
    let Some(raw_entries) = reported_entries else {
        return ManifestVerificationVerdict::UnverifiedEcho {
            expected_hash: expected.manifest_hash.clone(),
            echoed_hash: reported_hash.map(str::to_owned),
            reason: "executor did not return independently hashed file entries".to_owned(),
        };
    };
    let mut sorted = raw_entries.to_vec();
    sorted.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    let recomputed_with_ep = compute_manifest_hash(&sorted, expected.entrypoint.as_deref());
    let recomputed_no_ep = compute_manifest_hash(&sorted, None);
    let actual_hash = if reported_hash == Some(recomputed_no_ep.as_str())
        && recomputed_with_ep != expected.manifest_hash
    {
        recomputed_no_ep
    } else {
        recomputed_with_ep
    };

    if let Some(rep_h) = reported_hash
        && rep_h != actual_hash
        && rep_h != compute_manifest_hash(&sorted, None)
    {
        return ManifestVerificationVerdict::UnverifiedEcho {
            expected_hash: expected.manifest_hash.clone(),
            echoed_hash: Some(rep_h.to_owned()),
            reason: format!(
                "reported execution_hash {rep_h} does not match recomputed entries digest {actual_hash}"
            ),
        };
    }

    if sorted == expected.entries {
        return ManifestVerificationVerdict::VerifiedMatch {
            execution_hash: expected.manifest_hash.clone(),
        };
    }

    let exp_map: BTreeMap<&str, (&str, u64)> = expected
        .entries
        .iter()
        .map(|e| (e.relative_path.as_str(), (e.sha256.as_str(), e.byte_len)))
        .collect();
    let act_map: BTreeMap<&str, (&str, u64)> = sorted
        .iter()
        .map(|e| (e.relative_path.as_str(), (e.sha256.as_str(), e.byte_len)))
        .collect();
    let mut all_keys: BTreeSet<&str> = exp_map.keys().copied().collect();
    all_keys.extend(act_map.keys().copied());
    let mut diff_paths = Vec::new();
    for k in all_keys {
        if exp_map.get(k) != act_map.get(k) {
            diff_paths.push(k.to_owned());
        }
    }
    ManifestVerificationVerdict::Mismatch {
        expected_hash: expected.manifest_hash.clone(),
        actual_hash,
        diff_paths,
    }
}

/// Computes the canonical manifest SHA-256 digest from sorted entries and optional entrypoint.
#[must_use]
pub fn compute_manifest_hash(entries: &[ManifestEntry], entrypoint: Option<&str>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"evolve-artifact-manifest\0");
    if let Some(ep) = entrypoint {
        hasher.update(b"entrypoint:");
        hasher.update(ep.as_bytes());
    }
    hasher.update(b"\0");
    for e in entries {
        hasher.update(e.relative_path.as_bytes());
        hasher.update(b"\0");
        hasher.update(e.file_kind.as_str().as_bytes());
        hasher.update(b"\0");
        hasher.update(if e.executable { b"1" } else { b"0" });
        hasher.update(b"\0");
        hasher.update(e.byte_len.to_string().as_bytes());
        hasher.update(b"\0");
        hasher.update(e.sha256.as_bytes());
        hasher.update(b"\n");
    }
    hex_sha256(hasher.finalize().as_slice())
}

/// Computes lowercase hex SHA-256 of arbitrary bytes.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_sha256(hasher.finalize().as_slice())
}

fn hex_sha256(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(digest.len() * 2);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(unix)]
fn is_executable_metadata(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    (meta.permissions().mode() & 0o111) != 0
}

#[cfg(not(unix))]
fn is_executable_metadata(_meta: &fs::Metadata) -> bool {
    false
}
