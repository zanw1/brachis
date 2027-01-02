//! Cross-process wire contract (`contract_version = 1` + `external_evidence_v1`),
//! runtime executable/process identity, canonical UTF-8 JSON hashing, Ops/Rust manifest
//! interoperability, and protocol fingerprint verification (`Plan 03 Sections 1–3`, `R01–R04`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::error::{BrachisError, Result};
use crate::eval::manifest::{
    ArtifactManifest, CONTRACT_VERSION, ManifestEntry, ManifestFileKind, engine_build_id,
    normalize_strict_relative_path, sha256_hex,
};

/// Strict external evaluation capability negotiated between `Brachis` and `makefun-ops`.
pub const CAPABILITY_EXTERNAL_EVIDENCE: &str = "external_evidence_v1";

/// Additional capability tokens surfaced by `brachis_workspace(action="capabilities")`.
pub const ENGINE_CAPABILITY_TOKENS: &[&str] = &[
    CAPABILITY_EXTERNAL_EVIDENCE,
    "commit_external_result",
    "freeze_proposal",
    "receipt_and_event_replay",
    "run_lifecycle_control",
    "shadow_invalidation_rebuild",
    "strict_single_writer_lease",
    "verified_manifest_gate",
];

/// Execution mode governing a persisted evolution run (`Section 2.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// Internal evaluator execution (`brachis_evaluate` / `AutonomousRunner`).
    #[default]
    Internal,
    /// Strict external evidence execution (`brachis_evolve(action="freeze_proposal")` -> `prepare_attempt` -> `brachis_evolve(action="commit_external")`).
    External,
}

impl ExecutionMode {
    /// Canonical lowercase snake_case representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Internal => "internal",
            Self::External => "external",
        }
    }

    /// Parses a persisted execution mode string.
    #[must_use]
    pub fn from_db(raw: &str) -> Self {
        match raw {
            "external" => Self::External,
            _ => Self::Internal,
        }
    }

    /// Returns `true` when the run enforces strict `external_evidence_v1` invariants.
    #[must_use]
    pub const fn is_external(self) -> bool {
        matches!(self, Self::External)
    }
}

/// Compile-time build provenance reported by [`engine_build_metadata`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineBuildMetadata {
    pub contract_version: u32,
    pub package_version: String,
    pub engine_build_id: String,
    pub git_head: String,
    pub git_dirty: bool,
    pub source_tree_sha256: String,
    pub build_profile: String,
    pub target_triple: String,
    pub compiled_features: Vec<String>,
    pub capabilities: Vec<String>,
    pub supported_optimizers: Vec<String>,
    pub supported_execution_modes: Vec<String>,
}

/// Runtime process and executable fingerprint captured once at process startup (`R01`, `I11`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeProcessIdentity {
    pub process_pid: u32,
    pub process_instance_id: String,
    pub started_at_utc: String,
    pub executable_path: Option<String>,
    pub executable_sha256: Option<String>,
}

static PROCESS_IDENTITY: OnceLock<RuntimeProcessIdentity> = OnceLock::new();

/// Returns compile-time build provenance and supported feature/optimizer capabilities.
#[must_use]
pub fn engine_build_metadata() -> EngineBuildMetadata {
    let raw_feats = env!("BRACHIS_COMPILED_FEATURES");
    let mut compiled_features: Vec<String> = raw_feats
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if cfg!(feature = "gp-ego") && !compiled_features.iter().any(|f| f == "gp-ego") {
        compiled_features.push("gp-ego".to_owned());
    }
    compiled_features.sort();
    compiled_features.dedup();

    let mut supported_optimizers = vec![
        "sobol".to_owned(),
        "multivariate_tpe".to_owned(),
        "cmaes".to_owned(),
        "nsga2".to_owned(),
    ];
    if cfg!(feature = "gp-ego") {
        supported_optimizers.push("gp_ego".to_owned());
    }

    let mut capabilities: Vec<String> = ENGINE_CAPABILITY_TOKENS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    capabilities.sort();

    EngineBuildMetadata {
        contract_version: CONTRACT_VERSION,
        package_version: env!("CARGO_PKG_VERSION").to_owned(),
        engine_build_id: engine_build_id().to_owned(),
        git_head: env!("BRACHIS_GIT_HEAD").to_owned(),
        git_dirty: env!("BRACHIS_GIT_DIRTY") == "true",
        source_tree_sha256: env!("BRACHIS_SOURCE_TREE_SHA256").to_owned(),
        build_profile: env!("BRACHIS_BUILD_PROFILE").to_owned(),
        target_triple: env!("BRACHIS_BUILD_TARGET").to_owned(),
        compiled_features,
        capabilities,
        supported_optimizers,
        supported_execution_modes: vec!["internal".to_owned(), "external".to_owned()],
    }
}

/// Returns the cached runtime process identity (`PID`, unique startup UUID, and executable SHA-256).
#[must_use]
pub fn runtime_process_identity() -> &'static RuntimeProcessIdentity {
    PROCESS_IDENTITY.get_or_init(|| {
        let exe = std::env::current_exe().ok();
        let canon = exe.map(|p| fs::canonicalize(&p).unwrap_or(p));
        let executable_sha256 = canon
            .as_ref()
            .and_then(|p| fs::read(p).ok())
            .map(|bytes| sha256_hex(&bytes));
        let executable_path = canon.map(|p| p.to_string_lossy().into_owned());
        RuntimeProcessIdentity {
            process_pid: std::process::id(),
            process_instance_id: format!("proc_{}", Uuid::now_v7().simple()),
            started_at_utc: Utc::now().to_rfc3339(),
            executable_path,
            executable_sha256,
        }
    })
}

/// Recursively normalizes a JSON [`Value`] so Rust `serde_json` and Python
/// `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` emit
/// identical UTF-8 bytes (`Section 2.1`).
#[must_use]
pub fn canonicalize_json_value(val: &Value) -> Value {
    match val {
        Value::Null | Value::Bool(_) | Value::String(_) => val.clone(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::Number(i.into())
            } else if let Some(u) = n.as_u64() {
                Value::Number(u.into())
            } else if let Some(f) = n.as_f64() {
                let norm = if f == 0.0 { 0.0 } else { f };
                serde_json::Number::from_f64(norm).map_or(Value::Null, Value::Number)
            } else {
                val.clone()
            }
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json_value).collect()),
        Value::Object(map) => {
            let mut sorted = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json_value(v));
            }
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
    }
}

/// Encodes `val` as compact canonical UTF-8 JSON with sorted object keys.
#[must_use]
pub fn canonical_json_string(val: &Value) -> String {
    let norm = canonicalize_json_value(val);
    serde_json::to_string(&norm).unwrap_or_else(|_| "null".to_owned())
}

/// Computes the lowercase hex SHA-256 digest of `val`'s canonical UTF-8 JSON encoding.
#[must_use]
pub fn canonical_payload_hash(val: &Value) -> String {
    sha256_hex(canonical_json_string(val).as_bytes())
}

/// Wire adapter accepting either `brachis-core` [`ManifestEntry`] fields
/// (`relative_path`, `file_kind`, `executable`, `byte_len`, `sha256`) OR `makefun-ops`
/// directory manifest fields (`path`, `type`, `exec`, `bytes`, `sha256`) (`Section 2.1`, `3.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalManifestEntryWire {
    #[serde(alias = "path")]
    pub relative_path: String,
    #[serde(default, alias = "type")]
    pub file_kind: Option<String>,
    #[serde(default, alias = "exec")]
    pub executable: Option<Value>,
    #[serde(alias = "bytes")]
    pub byte_len: u64,
    pub sha256: String,
}

impl ExternalManifestEntryWire {
    /// Validates and normalizes a wire entry into a canonical [`ManifestEntry`].
    pub fn into_manifest_entry(self) -> Result<ManifestEntry> {
        let relative_path = normalize_strict_relative_path(&self.relative_path)?;
        let sha = self.sha256.trim().to_ascii_lowercase();
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(BrachisError::Validation(format!(
                "manifest entry '{relative_path}' has invalid 64-hex sha256 {:?}",
                self.sha256
            )));
        }
        let exec_flag = match self.executable {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => b,
            Some(Value::Number(n)) => match n.as_u64() {
                Some(0) => false,
                Some(1) => true,
                _ => {
                    return Err(BrachisError::Validation(format!(
                        "manifest entry '{relative_path}' has invalid exec bit {n}"
                    )));
                }
            },
            Some(other) => {
                return Err(BrachisError::Validation(format!(
                    "manifest entry '{relative_path}' has invalid executable value {other}"
                )));
            }
        };
        let kind = match self
            .file_kind
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("file" | "regular") => {
                if exec_flag {
                    ManifestFileKind::Executable
                } else {
                    ManifestFileKind::Regular
                }
            }
            Some("executable") => ManifestFileKind::Executable,
            Some(bad) => {
                return Err(BrachisError::Validation(format!(
                    "manifest entry '{relative_path}' has forbidden non-regular file type '{bad}' (symlinks and special files are rejected)"
                )));
            }
        };
        let executable = exec_flag || kind == ManifestFileKind::Executable;
        let file_kind = if executable {
            ManifestFileKind::Executable
        } else {
            ManifestFileKind::Regular
        };
        Ok(ManifestEntry {
            relative_path,
            file_kind,
            executable,
            byte_len: self.byte_len,
            sha256: sha,
        })
    }
}

/// Converts wire manifest entries (Rust or Ops format) into a verified [`ArtifactManifest`].
pub fn parse_wire_manifest_entries(
    raw_entries: &[ExternalManifestEntryWire],
    entrypoint: Option<&str>,
) -> Result<ArtifactManifest> {
    if raw_entries.is_empty() {
        return Err(BrachisError::Validation(
            "runtime manifest entries must not be empty".to_owned(),
        ));
    }
    let mut converted = Vec::with_capacity(raw_entries.len());
    for item in raw_entries {
        converted.push(item.clone().into_manifest_entry()?);
    }
    let ep = entrypoint.map(str::to_owned);
    ArtifactManifest::from_entries(converted, ep)
}

/// Merges a frozen `source` manifest with generated build/runtime artifacts (such as `pdb.txt`),
/// strictly rejecting any generated file that overwrites a source file of the same relative path
/// (`Plan 03 Section 2.1`: "拒绝重复、链接、越界及源文件与生成文件同名覆盖").
pub fn merge_source_and_generated_manifests(
    source: &ArtifactManifest,
    generated: &[ManifestEntry],
    entrypoint: Option<&str>,
) -> Result<ArtifactManifest> {
    let source_paths: BTreeSet<&str> = source
        .entries
        .iter()
        .map(|e| e.relative_path.as_str())
        .collect();
    let mut combined = source.entries.clone();
    let mut seen_gen = BTreeSet::new();
    for g in generated {
        let norm = normalize_strict_relative_path(&g.relative_path)?;
        if source_paths.contains(norm.as_str()) {
            return Err(BrachisError::Validation(format!(
                "generated runtime artifact '{norm}' collides with frozen source path '{norm}'; overwriting source files with generated artifacts is forbidden"
            )));
        }
        if !seen_gen.insert(norm.clone()) {
            return Err(BrachisError::Validation(format!(
                "duplicate generated runtime artifact path '{norm}'"
            )));
        }
        let mut clean = g.clone();
        clean.relative_path = norm;
        combined.push(clean);
    }
    let ep = entrypoint
        .map(str::to_owned)
        .or_else(|| source.entrypoint.clone());
    ArtifactManifest::from_entries(combined, ep)
}

/// Returns `true` when `s` looks like a host-specific absolute filesystem path (`/Users/...`, `C:\...`),
/// which is forbidden as a portable dataset or environment identity (`Section 2.1`).
#[must_use]
pub fn looks_like_machine_absolute_path(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with('/') || trimmed.starts_with("\\\\") {
        return true;
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        return true;
    }
    Path::new(trimmed).is_absolute()
}

/// Versioned evaluation protocol specification shared across `Brachis` and `makefun-ops` (`Section 2.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolContractSpec {
    pub contract_version: u32,
    /// Partition name -> content digest (e.g. `{"dev": "sha256:...", "multi": "sha256:..."}`).
    pub dataset_splits: BTreeMap<String, String>,
    /// Portable sandbox / container / KVM environment tag (never a host path).
    pub environment_id: String,
    /// Timing and pairing parameters (warmup, repeats, trim, pairing mode).
    pub timing_config: BTreeMap<String, Value>,
    /// Primary comparison metric name (e.g. `combined_score` or `dev_gv_ms`).
    pub primary_metric: String,
    /// `true` when higher primary metric values are better; `false` when lower is better.
    pub maximize: bool,
    /// Physical or logical score unit (`score`, `ms`, `us`).
    pub metric_unit: String,
    /// Mandatory metrics required for promotion eligibility.
    #[serde(default)]
    pub required_metrics: Vec<String>,
    /// Statistical decision rule identifier (e.g. `paired_t_and_wilcoxon`).
    pub statistical_method: String,
    /// Whether independent runtime file manifest verification is mandatory.
    pub require_verified_manifest: bool,
    /// Whether null-model ablation verification is mandatory.
    pub require_null_ablation: bool,
}

impl ProtocolContractSpec {
    /// Validates portable identity rules (no machine absolute paths) and computes the canonical
    /// cross-language `protocol_hash`.
    pub fn compute_protocol_hash(&self) -> Result<String> {
        if self.contract_version != CONTRACT_VERSION {
            return Err(BrachisError::Validation(format!(
                "unsupported protocol contract_version {} (expected {})",
                self.contract_version, CONTRACT_VERSION
            )));
        }
        if self.environment_id.trim().is_empty()
            || looks_like_machine_absolute_path(&self.environment_id)
        {
            return Err(BrachisError::Validation(format!(
                "environment_id {:?} must be a non-empty portable identifier, not a machine absolute path",
                self.environment_id
            )));
        }
        if self.dataset_splits.is_empty() {
            return Err(BrachisError::Validation(
                "protocol dataset_splits must contain at least one partition digest".to_owned(),
            ));
        }
        for (split, digest) in &self.dataset_splits {
            if split.trim().is_empty() || digest.trim().is_empty() {
                return Err(BrachisError::Validation(
                    "protocol dataset_splits keys and digests must be non-empty".to_owned(),
                ));
            }
            if looks_like_machine_absolute_path(split) || looks_like_machine_absolute_path(digest) {
                return Err(BrachisError::Validation(format!(
                    "protocol dataset_splits entry ({split:?}: {digest:?}) uses a machine absolute path instead of a content digest"
                )));
            }
        }
        if self.primary_metric.trim().is_empty() {
            return Err(BrachisError::Validation(
                "protocol primary_metric must not be empty".to_owned(),
            ));
        }
        let mut req_metrics = self.required_metrics.clone();
        req_metrics.sort();
        req_metrics.dedup();

        let canonical_obj = serde_json::json!({
            "contract_version": self.contract_version,
            "dataset_splits": self.dataset_splits,
            "environment_id": self.environment_id.trim(),
            "maximize": self.maximize,
            "metric_unit": self.metric_unit.trim(),
            "primary_metric": self.primary_metric.trim(),
            "require_null_ablation": self.require_null_ablation,
            "require_verified_manifest": self.require_verified_manifest,
            "required_metrics": req_metrics,
            "statistical_method": self.statistical_method.trim(),
            "timing_config": self.timing_config,
        });
        Ok(canonical_payload_hash(&canonical_obj))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_metadata_and_process_identity_are_populated() {
        let meta = engine_build_metadata();
        assert_eq!(meta.contract_version, 1);
        assert!(meta.engine_build_id.starts_with("brachis-core-0.1.0+"));
        assert_eq!(meta.source_tree_sha256.len(), 64);
        assert!(
            meta.capabilities
                .contains(&CAPABILITY_EXTERNAL_EVIDENCE.to_owned())
        );

        let proc_id = runtime_process_identity();
        assert!(proc_id.process_pid > 0);
        assert!(proc_id.process_instance_id.starts_with("proc_"));
    }

    #[test]
    fn wire_manifest_accepts_both_ops_and_rust_entries_and_blocks_source_collision() {
        let sha_main = sha256_hex(b"def solve(): return 1\n");
        let sha_pdb = sha256_hex(b"PDB_DATA");

        let ops_entries: Vec<ExternalManifestEntryWire> =
            serde_json::from_value(serde_json::json!([
                {
                    "path": "pdb.txt",
                    "type": "file",
                    "exec": 0,
                    "bytes": 8,
                    "sha256": sha_pdb
                },
                {
                    "path": "main.py",
                    "type": "file",
                    "exec": 0,
                    "bytes": 22,
                    "sha256": sha_main
                }
            ]))
            .expect("parse ops wire entries");

        let mf_ops =
            parse_wire_manifest_entries(&ops_entries, Some("main.py")).expect("valid manifest");
        assert_eq!(mf_ops.entries[0].relative_path, "main.py");
        assert_eq!(mf_ops.entries[1].relative_path, "pdb.txt");

        let rust_entries: Vec<ExternalManifestEntryWire> =
            serde_json::from_value(serde_json::json!([
                {
                    "relative_path": "main.py",
                    "file_kind": "regular",
                    "executable": false,
                    "byte_len": 22,
                    "sha256": sha_main
                },
                {
                    "relative_path": "pdb.txt",
                    "file_kind": "regular",
                    "executable": false,
                    "byte_len": 8,
                    "sha256": sha_pdb
                }
            ]))
            .expect("parse rust wire entries");

        let mf_rust =
            parse_wire_manifest_entries(&rust_entries, Some("main.py")).expect("valid manifest");
        assert_eq!(mf_ops, mf_rust);

        // Symlink / non-regular type rejected:
        let symlink_wire: Vec<ExternalManifestEntryWire> =
            serde_json::from_value(serde_json::json!([{
                "path": "main.py",
                "type": "symlink",
                "exec": 0,
                "bytes": 22,
                "sha256": sha_main
            }]))
            .unwrap();
        assert!(parse_wire_manifest_entries(&symlink_wire, Some("main.py")).is_err());

        // Generated file colliding with source file rejected:
        let src_only = ArtifactManifest::from_entries(
            vec![mf_rust.entries[0].clone()],
            Some("main.py".to_owned()),
        )
        .unwrap();
        let colliding_gen = vec![ManifestEntry {
            relative_path: "main.py".to_owned(),
            file_kind: ManifestFileKind::Regular,
            executable: false,
            byte_len: 8,
            sha256: sha_pdb,
        }];
        assert!(
            merge_source_and_generated_manifests(&src_only, &colliding_gen, Some("main.py"))
                .is_err()
        );
    }

    #[test]
    fn protocol_contract_rejects_machine_absolute_paths() {
        let mut spec = ProtocolContractSpec {
            contract_version: 1,
            dataset_splits: BTreeMap::from([(
                "dev".to_owned(),
                "sha256:1122334455667788".to_owned(),
            )]),
            environment_id: "gvisor-kvm-x86_64-py313".to_owned(),
            timing_config: BTreeMap::from([
                ("warmup".to_owned(), serde_json::json!(1)),
                ("rounds".to_owned(), serde_json::json!(5)),
                ("trim".to_owned(), serde_json::json!(1)),
            ]),
            primary_metric: "combined_score".to_owned(),
            maximize: true,
            metric_unit: "score".to_owned(),
            required_metrics: vec!["combined_score".to_owned(), "dev_gv_ms".to_owned()],
            statistical_method: "paired_t_and_wilcoxon".to_owned(),
            require_verified_manifest: true,
            require_null_ablation: false,
        };
        let h1 = spec.compute_protocol_hash().expect("valid protocol");
        assert_eq!(h1.len(), 64);

        spec.dataset_splits.insert(
            "dev".to_owned(),
            "/Users/example/project/sudoku/dev".to_owned(),
        );
        assert!(
            spec.compute_protocol_hash().is_err(),
            "machine absolute path must be rejected as dataset identity"
        );
    }

    #[test]
    fn shared_cross_language_golden_contract_vectors_match_python_sha256() {
        let raw = include_str!("../../tests/fixtures/external_contract_samples.json");
        let doc: Value = serde_json::from_str(raw).expect("parse golden fixture JSON");

        // 1. Manifest hash parity (both canonical Rust wire entries and Ops wire entries)
        let mv = &doc["manifest_vector"];
        let ep = mv["entrypoint"].as_str();
        let ops_wire: Vec<ExternalManifestEntryWire> =
            serde_json::from_value(mv["ops_wire_entries"].clone()).expect("ops wire");
        let rust_wire: Vec<ExternalManifestEntryWire> =
            serde_json::from_value(mv["canonical_entries"].clone()).expect("rust wire");
        let parsed_ops = parse_wire_manifest_entries(&ops_wire, ep).expect("parse ops");
        let parsed_rust = parse_wire_manifest_entries(&rust_wire, ep).expect("parse rust");
        assert_eq!(parsed_ops, parsed_rust);
        assert_eq!(
            parsed_ops.manifest_hash,
            mv["expected_manifest_hash_with_entrypoint"]
                .as_str()
                .unwrap()
        );
        let parsed_no_ep = parse_wire_manifest_entries(&ops_wire, None).expect("parse no ep");
        assert_eq!(
            parsed_no_ep.manifest_hash,
            mv["expected_manifest_hash_without_entrypoint"]
                .as_str()
                .unwrap()
        );

        // 2. Protocol hash & canonical JSON parity
        let pv = &doc["protocol_vector"];
        let spec: ProtocolContractSpec =
            serde_json::from_value(pv["spec"].clone()).expect("parse protocol spec");
        assert_eq!(
            spec.compute_protocol_hash().expect("compute protocol hash"),
            pv["expected_protocol_hash"].as_str().unwrap()
        );
        assert_eq!(
            canonical_json_string(&pv["spec"]),
            pv["canonical_json"].as_str().unwrap()
        );

        // 3. Request payload canonical JSON & hash parity
        let rv = &doc["request_payload_vector"];
        assert_eq!(
            canonical_json_string(&rv["payload"]),
            rv["canonical_json"].as_str().unwrap()
        );
        assert_eq!(
            canonical_payload_hash(&rv["payload"]),
            rv["expected_payload_hash"].as_str().unwrap()
        );
    }
}
