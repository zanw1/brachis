//! Native `make.fun` runner: compliance checks, determinism double-run, oracle fuzzing, and `wait4` timing.
use crate::error::{BrachisError, Result};
use crate::eval::sandbox::SandboxProfile;
use crate::eval::timing::{
    BoundedTimingRunner, ProcessSpec, measure_null_entry_us, run_timed_process_blocking,
};
use crate::model::{
    EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, MeasurementTensor, Proposal,
    SampleStats, SandboxHandle,
};
use crate::storage::blobs::hex_encode;
use crate::traits::EvalPipeline;
use async_trait::async_trait;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Default forbidden tokens checked against candidate Python source for make.fun compliance.
pub const DEFAULT_FORBIDDEN_TOKENS: &[&str] = &[
    "ctypes",
    "_ctypes",
    "cffi",
    "ExtensionFileLoader",
    "create_dynamic",
    ".so",
    "subprocess",
    "os.system",
    "os.popen",
    "socket",
    "urllib",
    "http.client",
    "requests",
    "os.exec",
    "pty",
    "wasm",
    "ffi",
];

/// Configuration for [`MakefunRunner`].
#[derive(Debug, Clone)]
pub struct MakefunConfig {
    pub python_bin: String,
    pub entry_file: PathBuf,
    pub sample_inputs: Vec<String>,
    pub warmup_runs: usize,
    pub timing_repeats: usize,
    pub timeout: Duration,
    pub max_memory_bytes: Option<u64>,
    pub max_processes: Option<u32>,
    pub max_repo_bytes: u64,
    pub forbidden_tokens: Vec<String>,
    pub max_line_length_for_minification: usize,
    pub check_determinism: bool,
    pub oracle_cmd: Option<Vec<String>>,
    pub repros_dir: Option<PathBuf>,
    pub sandbox: Option<SandboxProfile>,
}
impl Default for MakefunConfig {
    fn default() -> Self {
        Self {
            python_bin: "python3".into(),
            entry_file: PathBuf::from("main.py"),
            sample_inputs: Vec::new(),
            warmup_runs: 1,
            timing_repeats: 5,
            timeout: Duration::from_secs(30),
            max_memory_bytes: Some(2 << 30),
            max_processes: None,
            max_repo_bytes: 1_048_576,
            forbidden_tokens: DEFAULT_FORBIDDEN_TOKENS
                .iter()
                .map(|s| (*s).into())
                .collect(),
            max_line_length_for_minification: 600,
            check_determinism: true,
            oracle_cmd: None,
            repros_dir: None,
            sandbox: None,
        }
    }
}

/// Result of static compliance checking on a repository or single source file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComplianceReport {
    pub ok: bool,
    pub repo_bytes: u64,
    pub violations: Vec<String>,
    pub warnings: Vec<String>,
}

/// Static authorship & packed-blob audit catching `marshal.loads`, compressed/encoded bytecode
/// loaders (including split-line variants), and auto-generated payload files while explicitly
/// whitelisting benign stdlib calls such as `itertools.compress`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuthorshipAudit {
    /// Conservative authored ratio (`min(byte_authorship_ratio, line_authorship_ratio)`).
    pub estimated_authorship_ratio: f64,
    /// Byte-level ratio of non-blob authored bytes to total source bytes.
    #[serde(default)]
    pub byte_authorship_ratio: f64,
    /// Line-level ratio of non-blob authored code lines to total non-empty source lines.
    #[serde(default)]
    pub line_authorship_ratio: f64,
    pub has_marshal_or_blob_loader: bool,
    pub has_generated_header: bool,
    pub findings: Vec<String>,
}

/// Strips Python `#` comments outside quoted strings so comments cannot spoof or hide loaders.
fn strip_python_comments_for_audit(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'"' || b == b'\'' {
            let q = b;
            let triple = i + 2 < len && bytes[i + 1] == q && bytes[i + 2] == q;
            let start = i;
            if triple {
                i += 3;
                while i + 2 < len && !(bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q) {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(len);
                    } else {
                        i += 1;
                    }
                }
                i = (i + 3).min(len);
            } else {
                i += 1;
                while i < len && bytes[i] != q && bytes[i] != b'\n' {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(len);
                    } else {
                        i += 1;
                    }
                }
                if i < len && bytes[i] == q {
                    i += 1;
                }
            }
            out.push_str(&src[start..i]);
            continue;
        }
        let ch = src[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Collapses split-line continuations and whitespace around `.` and `(` for loader detection.
fn compact_call_surface(clean_src: &str) -> String {
    let without_cont = clean_src.replace("\\\r\n", " ").replace("\\\n", " ");
    let mut out = String::with_capacity(without_cont.len());
    let mut prev_ws = false;
    for ch in without_cont.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    // Remove spaces immediately adjacent to `.` and `(` so `marshal .\n loads (` -> `marshal.loads(`.
    let mut normalized = String::with_capacity(out.len());
    let chars: Vec<char> = out.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == ' ' {
            let prev = idx.checked_sub(1).and_then(|j| chars.get(j)).copied();
            let next = chars.get(idx + 1).copied();
            if matches!(prev, Some('.' | '(')) || matches!(next, Some('.' | '(' | ')')) {
                continue;
            }
        }
        normalized.push(ch);
    }
    // Explicitly whitelist `itertools.compress` so it can never be mistaken for a blob decompressor.
    normalized.replace("itertools.compress(", "itertools._whitelisted_selector(")
}

#[derive(Default)]
struct ImportAliases {
    marshal_mods: Vec<String>,
    marshal_loads_syms: Vec<String>,
    decompress_mods: Vec<String>,
    decompress_syms: Vec<String>,
    b64_mods: Vec<String>,
    b64_syms: Vec<String>,
    importlib_mods: Vec<String>,
    import_module_syms: Vec<String>,
    itertools_compress_only: bool,
}

fn collect_import_aliases(clean_src: &str) -> ImportAliases {
    let mut aliases = ImportAliases::default();
    let flattened = clean_src.replace("\\\r\n", " ").replace("\\\n", " ");
    // Join parenthesized multi-line `from x import (\n a, b\n)` blocks into single logical statements.
    let mut logical_stmts = Vec::new();
    let mut cur = String::new();
    let mut paren_depth = 0usize;
    for line in flattened.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() && paren_depth == 0 {
            continue;
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(trimmed);
        for ch in trimmed.chars() {
            match ch {
                '(' => paren_depth += 1,
                ')' => paren_depth = paren_depth.saturating_sub(1),
                _ => {}
            }
        }
        if paren_depth == 0 {
            for stmt in cur.split(';') {
                let s = stmt.trim();
                if !s.is_empty() {
                    logical_stmts.push(s.to_owned());
                }
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        logical_stmts.push(cur);
    }

    for stmt in logical_stmts {
        if let Some(rest) = stmt.strip_prefix("import ") {
            for item in rest.split(',') {
                let parts: Vec<&str> = item.split_whitespace().collect();
                if parts.is_empty() {
                    continue;
                }
                let mod_name = parts[0];
                let alias = if parts.len() >= 3 && parts[1] == "as" {
                    parts[2]
                } else {
                    mod_name
                };
                match mod_name {
                    "marshal" => aliases.marshal_mods.push(alias.to_owned()),
                    "zlib" | "lzma" | "bz2" | "gzip" => {
                        aliases.decompress_mods.push(alias.to_owned());
                    }
                    "base64" => aliases.b64_mods.push(alias.to_owned()),
                    "importlib" => aliases.importlib_mods.push(alias.to_owned()),
                    _ => {}
                }
            }
        } else if let Some(rest) = stmt.strip_prefix("from ")
            && let Some((mod_part, imp_part)) = rest.split_once(" import ")
        {
            let mod_name = mod_part.trim();
            let cleaned_imp = imp_part
                .trim()
                .trim_start_matches('(')
                .trim_end_matches(')');
            if mod_name == "itertools" {
                for item in cleaned_imp.split(',') {
                    let parts: Vec<&str> = item.split_whitespace().collect();
                    if parts.first().copied() == Some("compress") {
                        aliases.itertools_compress_only = true;
                    }
                }
                continue;
            }
            for item in cleaned_imp.split(',') {
                let parts: Vec<&str> = item.split_whitespace().collect();
                if parts.is_empty() {
                    continue;
                }
                let sym = parts[0];
                let alias = if parts.len() >= 3 && parts[1] == "as" {
                    parts[2]
                } else {
                    sym
                };
                match (mod_name, sym) {
                    ("marshal", "loads") => aliases.marshal_loads_syms.push(alias.to_owned()),
                    ("zlib" | "lzma" | "bz2" | "gzip", "decompress") => {
                        aliases.decompress_syms.push(alias.to_owned());
                    }
                    ("base64", "b64decode" | "b85decode" | "a85decode" | "z85decode") => {
                        aliases.b64_syms.push(alias.to_owned());
                    }
                    ("importlib", "import_module") => {
                        aliases.import_module_syms.push(alias.to_owned());
                    }
                    _ => {}
                }
            }
        }
    }
    aliases
}

fn contains_call_ident(compact: &str, ident: &str) -> bool {
    let needle = format!("{ident}(");
    compact.match_indices(&needle).any(|(idx, _)| {
        compact[..idx]
            .chars()
            .next_back()
            .is_none_or(|ch| !ch.is_ascii_alphanumeric() && ch != '_' && ch != '.')
    })
}

fn contains_qualified_call(compact: &str, qualifier: &str, method: &str) -> bool {
    let needle = format!("{qualifier}.{method}(");
    compact.match_indices(&needle).any(|(idx, _)| {
        compact[..idx]
            .chars()
            .next_back()
            .is_none_or(|ch| !ch.is_ascii_alphanumeric() && ch != '_')
    })
}

fn is_dense_encoded_payload_line(trimmed: &str, file_has_loader: bool) -> bool {
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return false;
    }
    let long_dense = trimmed.len() >= 180
        && (trimmed.matches(' ').count() <= 3
            || trimmed.contains("\\x")
            || trimmed.contains("b'")
            || trimmed.contains("b\""));
    if long_dense {
        return true;
    }
    if !file_has_loader {
        return false;
    }
    // Split-line base64/hex string literal chunks inside a file with a loader.
    let stripped = trimmed
        .trim_end_matches([',', ')', ']'])
        .trim_start_matches(['(', '[']);
    let unprefixed = stripped
        .strip_prefix("b\"")
        .or_else(|| stripped.strip_prefix("b'"))
        .or_else(|| stripped.strip_prefix('"'))
        .or_else(|| stripped.strip_prefix('\''));
    let Some(body) = unprefixed.and_then(|s| s.strip_suffix('"').or_else(|| s.strip_suffix('\'')))
    else {
        return false;
    };
    if body.len() < 36 {
        return false;
    }
    if body.contains("\\x") {
        return true;
    }
    let b64_chars = body
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_'))
        .count();
    body.matches(' ').count() <= 1 && (b64_chars as f64 / body.len() as f64) >= 0.90
}

/// Audits candidate files (or fallback source) for `marshal`/compressed-blob loaders
/// (including split-line and aliased variants), dynamic bytecode `exec(compile(...))`,
/// generated headers, and both byte-based and line-based human-authored ratios.
///
/// Explicitly whitelists `itertools.compress` so standard selector iteration is never
/// falsely flagged as a compressed blob loader.
#[must_use]
pub fn audit_code_authorship_and_blobs(
    files: &BTreeMap<String, String>,
    fallback_code: &str,
) -> AuthorshipAudit {
    let mut sources: Vec<(&str, &str)> = Vec::new();
    if files.is_empty() {
        sources.push(("main.py", fallback_code));
    } else {
        for (name, content) in files {
            sources.push((name.as_str(), content.as_str()));
        }
    }

    let mut total_bytes = 0usize;
    let mut blob_bytes = 0usize;
    let mut total_lines = 0usize;
    let mut blob_lines = 0usize;
    let mut has_marshal_or_blob_loader = false;
    let mut has_generated_header = false;
    let mut findings = Vec::new();

    for (name, content) in sources {
        total_bytes = total_bytes.saturating_add(content.len());
        let clean = strip_python_comments_for_audit(content);
        let compact = compact_call_surface(&clean);
        let aliases = collect_import_aliases(&clean);
        let _whitelisted_itertools = aliases.itertools_compress_only;

        let has_dynamic_marshal = compact.contains("__import__(\"marshal\")")
            || compact.contains("__import__('marshal')")
            || compact.contains("import_module(\"marshal\")")
            || compact.contains("import_module('marshal')")
            || aliases.importlib_mods.iter().any(|m| {
                compact.contains(&format!("{m}.import_module(\"marshal\")"))
                    || compact.contains(&format!("{m}.import_module('marshal')"))
            })
            || aliases.import_module_syms.iter().any(|sym| {
                compact.contains(&format!("{sym}(\"marshal\")"))
                    || compact.contains(&format!("{sym}('marshal')"))
            });
        let has_marshal = contains_qualified_call(&compact, "marshal", "loads")
            || aliases
                .marshal_mods
                .iter()
                .any(|m| contains_qualified_call(&compact, m, "loads"))
            || aliases
                .marshal_loads_syms
                .iter()
                .any(|sym| contains_call_ident(&compact, sym))
            || (!aliases.marshal_mods.is_empty()
                && compact.contains("getattr(")
                && (compact.contains("\"loads\"") || compact.contains("'loads'")))
            || has_dynamic_marshal;

        let has_decompress = ["zlib", "lzma", "bz2", "gzip"]
            .iter()
            .any(|m| contains_qualified_call(&compact, m, "decompress"))
            || aliases
                .decompress_mods
                .iter()
                .any(|m| contains_qualified_call(&compact, m, "decompress"))
            || aliases
                .decompress_syms
                .iter()
                .any(|sym| contains_call_ident(&compact, sym));

        let has_b64_decode = ["b64decode", "b85decode", "a85decode", "z85decode"]
            .iter()
            .any(|fn_name| {
                contains_call_ident(&compact, fn_name)
                    || contains_qualified_call(&compact, "base64", fn_name)
                    || aliases
                        .b64_mods
                        .iter()
                        .any(|m| contains_qualified_call(&compact, m, fn_name))
            })
            || aliases
                .b64_syms
                .iter()
                .any(|sym| contains_call_ident(&compact, sym));

        let has_exec_call = contains_call_ident(&compact, "exec");
        let has_compile_call = contains_call_ident(&compact, "compile");
        let has_exec_loader = compact.contains("exec(marshal")
            || compact.contains("exec(compile(")
            || compact.contains("types.CodeType")
            || (has_exec_call && has_compile_call)
            || (has_decompress && has_exec_call);

        let file_has_loader = has_marshal
            || has_exec_loader
            || (has_decompress && (has_b64_decode || has_exec_call || has_marshal));

        if has_marshal {
            has_marshal_or_blob_loader = true;
            findings.push(format!("marshal bytecode loader detected in {name}"));
        }
        if has_decompress && (has_b64_decode || has_exec_call || has_marshal) {
            has_marshal_or_blob_loader = true;
            findings.push(format!(
                "compressed/encoded code blob loader detected in {name}"
            ));
        }
        if has_exec_loader && !has_marshal {
            has_marshal_or_blob_loader = true;
            findings.push(format!(
                "dynamic bytecode exec/compile loader detected in {name}"
            ));
        }

        let mut file_lines = 0usize;
        let mut file_blob_lines = 0usize;
        let mut file_blob_bytes = 0usize;
        for line in content.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                file_lines += 1;
            }
            let upper = trimmed.to_ascii_uppercase();
            if trimmed.starts_with('#')
                && (upper.contains("AUTO-GENERATED")
                    || upper.contains("GENERATED BY")
                    || upper.contains("DO NOT EDIT"))
            {
                has_generated_header = true;
                findings.push(format!("generated-file header detected in {name}"));
            }
            if is_dense_encoded_payload_line(trimmed, file_has_loader) {
                file_blob_bytes = file_blob_bytes.saturating_add(line.len() + 1);
                file_blob_lines += 1;
            }
        }
        if has_marshal || has_exec_loader || (has_decompress && has_b64_decode) {
            // Even when split across short lines or variable-assigned expressions, packed/marshal
            // loaders effectively replace human-authored source.
            file_blob_bytes = file_blob_bytes.max((content.len() * 3) / 4);
            file_blob_lines = file_blob_lines.max((file_lines * 3).div_ceil(4).min(file_lines));
        }
        total_lines = total_lines.saturating_add(file_lines);
        blob_lines = blob_lines.saturating_add(file_blob_lines);
        blob_bytes = blob_bytes.saturating_add(file_blob_bytes);
    }

    let byte_authorship_ratio = if total_bytes == 0 {
        1.0
    } else {
        (total_bytes.saturating_sub(blob_bytes) as f64 / total_bytes as f64).clamp(0.0, 1.0)
    };
    let line_authorship_ratio = if total_lines == 0 {
        1.0
    } else {
        (total_lines.saturating_sub(blob_lines) as f64 / total_lines as f64).clamp(0.0, 1.0)
    };

    if (blob_bytes > 0 && total_bytes > 0 && (1.0 - byte_authorship_ratio) > 0.35)
        || (blob_lines > 0 && total_lines > 0 && (1.0 - line_authorship_ratio) > 0.35)
    {
        has_marshal_or_blob_loader = true;
    }

    let estimated_authorship_ratio = byte_authorship_ratio
        .min(line_authorship_ratio)
        .clamp(0.0, 1.0);
    findings.sort();
    findings.dedup();

    AuthorshipAudit {
        estimated_authorship_ratio,
        byte_authorship_ratio,
        line_authorship_ratio,
        has_marshal_or_blob_loader,
        has_generated_header,
        findings,
    }
}

/// Full summary produced by [`MakefunRunner::benchmark_dir`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MakefunBenchReport {
    pub compliance: ComplianceReport,
    pub deterministic: Option<bool>,
    pub null_entry_us: u64,
    pub raw_cpu_us_samples: Vec<u64>,
    pub net_cpu_us_samples: Vec<u64>,
    pub min_net_cpu_us: u64,
    pub median_net_cpu_us: u64,
    pub max_rss_bytes: u64,
    pub oracle_failures: usize,
    #[serde(default)]
    pub execution_failures: usize,
    pub saved_repros: Vec<PathBuf>,
}

/// Verifies `run_dir` compliance using default rules without returning a `Result`.
pub fn verify_compliance(run_dir: &Path) -> ComplianceReport {
    check_compliance(run_dir, &MakefunConfig::default()).unwrap_or_else(|e| ComplianceReport {
        ok: false,
        repo_bytes: 0,
        violations: vec![e.to_string()],
        warnings: Vec::new(),
    })
}

/// Runs static compliance checks against `repo_dir` (forbidden tokens, binary extensions, size cap).
pub fn check_compliance(repo_dir: &Path, config: &MakefunConfig) -> Result<ComplianceReport> {
    if !repo_dir.exists() {
        return Err(BrachisError::NotFound(format!(
            "makefun directory not found: {}",
            repo_dir.display()
        )));
    }
    let (mut violations, mut warnings, mut repo_bytes, mut files) =
        (Vec::new(), Vec::new(), 0u64, Vec::new());
    collect_files(repo_dir, &mut files)?;
    for path in files {
        repo_bytes = repo_bytes.saturating_add(
            fs::metadata(&path)
                .map_err(|e| BrachisError::io_path(&path, e))?
                .len(),
        );
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if file_name.ends_with(".so")
            || file_name.ends_with(".wasm")
            || matches!(ext.as_str(), "so" | "dylib" | "dll" | "pyd" | "wasm")
        {
            violations.push(format!("forbidden binary extension: {}", path.display()));
            continue;
        }
        if matches!(ext.as_str(), "py" | "pyi") {
            let content = fs::read_to_string(&path).unwrap_or_default();
            for token in config
                .forbidden_tokens
                .iter()
                .filter(|t| !t.is_empty() && contains_token(&content, t))
            {
                violations.push(format!("forbidden token {token:?} found in {file_name}"));
            }
            if is_likely_minified(&content, config.max_line_length_for_minification) {
                warnings.push(format!("minification heuristic triggered in {file_name}"));
            }
        }
    }
    if repo_bytes > config.max_repo_bytes {
        violations.push(format!(
            "repo size {repo_bytes} bytes exceeds limit {} bytes",
            config.max_repo_bytes
        ));
    }
    Ok(ComplianceReport {
        ok: violations.is_empty(),
        repo_bytes,
        violations,
        warnings,
    })
}

fn contains_token(content: &str, token: &str) -> bool {
    if token.contains('.') {
        return content.contains(token);
    }
    content.match_indices(token).any(|(idx, _)| {
        let boundary =
            |c: Option<char>| c.is_none_or(|ch| !ch.is_ascii_alphanumeric() && ch != '_');
        boundary(content[..idx].chars().next_back())
            && boundary(content[idx + token.len()..].chars().next())
    })
}

fn is_likely_minified(code: &str, max_line_len: usize) -> bool {
    let (mut long_lines, mut total_lines, mut semi_heavy) = (0usize, 0usize, 0usize);
    for t in code
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        total_lines += 1;
        long_lines += usize::from(t.len() >= max_line_len);
        semi_heavy += usize::from(t.matches(';').count() >= 5);
    }
    total_lines > 0 && (long_lines >= 2 || (semi_heavy >= 2 && total_lines <= 20))
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).map_err(|e| BrachisError::io_path(dir, e))? {
        let path = entry.map_err(|e| BrachisError::io_path(dir, e))?.path();
        if let Some(n) = path.file_name().map(|s| s.to_string_lossy())
            && (matches!(
                n.as_ref(),
                ".git" | ".brachis" | "__pycache__" | "repros" | ".env"
            ) || n.ends_with(".db-wal")
                || n.ends_with(".db-shm"))
        {
            continue;
        }
        if path.is_dir() {
            collect_files(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

/// Computes sample statistics over a non-empty slice of measurements.
pub fn compute_sample_stats(samples: &[f64]) -> SampleStats {
    if samples.is_empty() {
        return SampleStats::default();
    }
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    let mean = s.iter().sum::<f64>() / n as f64;
    let median = percentile_sorted(&s, 0.5);
    let var = if n > 1 {
        s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0)
    } else {
        0.0
    };
    let mut devs: Vec<f64> = s.iter().map(|x| (x - median).abs()).collect();
    devs.sort_by(|a, b| a.total_cmp(b));
    SampleStats {
        mean,
        median,
        std_dev: var.sqrt(),
        min: s[0],
        max: s[n - 1],
        mad: percentile_sorted(&devs, 0.5),
        iqr: percentile_sorted(&s, 0.75) - percentile_sorted(&s, 0.25),
        p95: percentile_sorted(&s, 0.95),
        count: n,
        samples: samples.to_vec(),
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] * (1.0 - (pos - lo as f64)) + sorted[hi] * (pos - lo as f64)
}

/// Computes the harmonic mean of positive speedups (AlgoTune-style aggregate metric).
pub fn harmonic_mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty() && values.iter().all(|&v| v.is_finite() && v > 0.0))
        .then(|| values.len() as f64 / values.iter().map(|v| 1.0 / v).sum::<f64>())
}

/// Computes the harmonic mean of positive speedups (`1.0` on empty, clamping non-finite/tiny entries to `1e-12`).
pub fn harmonic_mean_clamped(values: &[f64]) -> f64 {
    if values.is_empty() {
        1.0
    } else {
        values.len() as f64
            / values
                .iter()
                .map(|&v| 1.0 / if v.is_finite() { v.max(1e-12) } else { 1e-12 })
                .sum::<f64>()
    }
}

/// Native `make.fun` runner implementing [`EvalPipeline`] plus standalone benchmark helpers.
#[derive(Clone)]
pub struct MakefunRunner {
    config: MakefunConfig,
    runner: BoundedTimingRunner,
}

impl MakefunRunner {
    /// Creates a new [`MakefunRunner`].
    pub fn new(config: MakefunConfig) -> Self {
        Self {
            config,
            runner: BoundedTimingRunner::new(1),
        }
    }

    /// Runs compliance, determinism double-run, optional oracle check, and net CPU benchmarking.
    pub fn benchmark_dir(&self, wt: &Path) -> Result<MakefunBenchReport> {
        let compliance = check_compliance(wt, &self.config)?;
        let entry = wt.join(&self.config.entry_file);
        if !entry.is_file() {
            return Err(BrachisError::NotFound(format!(
                "entry file not found: {}",
                entry.display()
            )));
        }
        let wt_slice = [wt.to_path_buf()];
        let sandbox = self
            .config
            .sandbox
            .as_ref()
            .map(|p| p.with_writable_dirs(&wt_slice));
        let mut probe = ProcessSpec::new(
            self.config.python_bin.clone(),
            ["-P", "-s", "-c", "pass"]
                .into_iter()
                .map(Into::into)
                .collect(),
        );
        probe.cwd = Some(wt.to_path_buf());
        probe.timeout = Duration::from_secs(10);
        probe.grace_period = Duration::from_millis(100);
        probe.max_memory_bytes = self.config.max_memory_bytes;
        probe.max_capture_bytes = 16 * 1024;
        probe.sandbox = sandbox.clone();
        let null_entry_us = measure_null_entry_us(&probe, 3).unwrap_or(0);
        let inputs: Vec<Option<Vec<u8>>> = if self.config.sample_inputs.is_empty() {
            vec![None]
        } else {
            self.config
                .sample_inputs
                .iter()
                .map(|s| Some(s.as_bytes().to_vec()))
                .collect()
        };
        let build_spec = |stdin: Option<Vec<u8>>| {
            let mut s = ProcessSpec::new(
                self.config.python_bin.clone(),
                vec![
                    "-P".into(),
                    "-s".into(),
                    self.config.entry_file.to_string_lossy().into_owned(),
                ],
            );
            s.cwd = Some(wt.to_path_buf());
            s.stdin_bytes = stdin;
            s.timeout = self.config.timeout;
            s.max_memory_bytes = self.config.max_memory_bytes;
            s.rlimits.nproc = self.config.max_processes.map(u64::from);
            s.sandbox = sandbox.clone();
            s
        };
        let (mut saved_repros, mut oracle_failures, mut execution_failures) =
            (Vec::new(), 0usize, 0usize);
        let deterministic = self
            .config
            .check_determinism
            .then(|| -> Result<bool> {
                for input in &inputs {
                    let (r1, r2) = (
                        run_timed_process_blocking(&build_spec(input.clone()))?,
                        run_timed_process_blocking(&build_spec(input.clone()))?,
                    );
                    if !r1.succeeded() || !r2.succeeded() || r1.stdout != r2.stdout {
                        if let Some(inp) = input
                            && let Some(p) =
                                self.save_repro(wt, "nondet", inp, &r1.stdout, &r2.stdout)
                        {
                            saved_repros.push(p);
                        }
                        return Ok(false);
                    }
                }
                Ok(true)
            })
            .transpose()?;
        if let Some(ref argv) = self.config.oracle_cmd
            && let Some((prog, args)) = argv.split_first()
        {
            for input in &inputs {
                let cand = run_timed_process_blocking(&build_spec(input.clone()))?;
                let mut o = ProcessSpec::new(prog.clone(), args.to_vec());
                o.cwd = Some(wt.to_path_buf());
                o.stdin_bytes = input.clone();
                o.timeout = self.config.timeout;
                let oracle = run_timed_process_blocking(&o)?;
                if cand.timed_out
                    || !cand.succeeded()
                    || cand.stdout.trim_ascii() != oracle.stdout.trim_ascii()
                {
                    oracle_failures += 1;
                    if let Some(p) = self.save_repro(
                        wt,
                        if cand.timed_out {
                            "timeout"
                        } else {
                            "mismatch"
                        },
                        input.as_deref().unwrap_or(b""),
                        &cand.stdout,
                        &oracle.stdout,
                    ) {
                        saved_repros.push(p);
                    }
                }
            }
        }
        for _ in 0..self.config.warmup_runs {
            for input in &inputs {
                let out = run_timed_process_blocking(&build_spec(input.clone()))?;
                if !out.succeeded() || out.timed_out {
                    execution_failures += 1;
                }
            }
        }
        let repeats = self.config.timing_repeats.max(1);
        let (mut raw_samples, mut net_samples, mut max_rss_bytes) = (
            Vec::with_capacity(repeats),
            Vec::with_capacity(repeats),
            0u64,
        );
        for _ in 0..repeats {
            let (mut raw, mut net) = (0u64, 0u64);
            for input in &inputs {
                let out = run_timed_process_blocking(&build_spec(input.clone()))?;
                if !out.succeeded() || out.timed_out {
                    execution_failures += 1;
                }
                raw = raw.saturating_add(out.total_cpu_us);
                net = net.saturating_add(out.net_cpu_us(null_entry_us));
                max_rss_bytes = max_rss_bytes.max(out.max_rss_bytes);
            }
            raw_samples.push(raw);
            net_samples.push(net);
        }
        let stats =
            compute_sample_stats(&net_samples.iter().map(|&v| v as f64).collect::<Vec<_>>());
        Ok(MakefunBenchReport {
            compliance,
            deterministic,
            null_entry_us,
            min_net_cpu_us: net_samples.iter().copied().min().unwrap_or(0),
            median_net_cpu_us: stats.median.round() as u64,
            raw_cpu_us_samples: raw_samples,
            net_cpu_us_samples: net_samples,
            max_rss_bytes,
            oracle_failures,
            execution_failures,
            saved_repros,
        })
    }

    fn save_repro(
        &self,
        wt: &Path,
        kind: &str,
        input: &[u8],
        actual: &[u8],
        expected: &[u8],
    ) -> Option<PathBuf> {
        let dir = self
            .config
            .repros_dir
            .clone()
            .unwrap_or_else(|| wt.join("repros"));
        fs::create_dir_all(&dir).ok()?;
        let path = dir.join(format!(
            "{kind}-{}.json",
            &hex_encode(&Sha256::digest(input))[..12]
        ));
        let payload = serde_json::json!({ "kind": kind, "input": String::from_utf8_lossy(input), "actual_stdout": String::from_utf8_lossy(actual), "expected_stdout": String::from_utf8_lossy(expected), "saved_at": Utc::now().to_rfc3339() });
        fs::write(&path, serde_json::to_string_pretty(&payload).ok()?).ok()?;
        Some(path)
    }
}

#[async_trait]
impl EvalPipeline for MakefunRunner {
    fn requires_global_benchmark_lease(&self) -> bool {
        true
    }

    async fn evaluate(
        &self,
        proposal: &Proposal,
        sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> Result<EvalReport> {
        let (this, wt, cand_id) = (self.clone(), sandbox.worktree_path.clone(), proposal.id);
        let _permit = this.runner.acquire_permit().await?;
        let bench = tokio::task::spawn_blocking(move || this.benchmark_dir(&wt))
            .await
            .map_err(|e| BrachisError::Internal(format!("makefun join error: {e}")))??;
        let ok = bench.compliance.ok
            && bench.deterministic.unwrap_or(true)
            && bench.oracle_failures == 0
            && bench.execution_failures == 0;
        // Use median/Hodges-Lehmann steady-state CPU rather than chasing lower-tail min noise.
        let net_f64: Vec<f64> = bench.net_cpu_us_samples.iter().map(|&v| v as f64).collect();
        let steady_us = crate::eval::sequential_cs::hodges_lehmann_shift(&net_f64)
            .unwrap_or(bench.median_net_cpu_us as f64);
        let net_ms = steady_us / 1000.0;
        let scalar_scores = BTreeMap::from([
            ("min_net_cpu_us".into(), bench.min_net_cpu_us as f64),
            ("median_net_cpu_us".into(), bench.median_net_cpu_us as f64),
            ("steady_net_cpu_us".into(), steady_us),
            ("null_entry_us".into(), bench.null_entry_us as f64),
            ("max_rss_bytes".into(), bench.max_rss_bytes as f64),
            ("oracle_failures".into(), bench.oracle_failures as f64),
            ("execution_failures".into(), bench.execution_failures as f64),
        ]);
        Ok(EvalReport {
            candidate_id: cand_id,
            status: if ok {
                EvalStatus::Passed
            } else {
                EvalStatus::Rejected
            },
            tier,
            primary_score: ok.then_some(-net_ms),
            measurements: MeasurementTensor {
                scalar_scores,
                sample_stats: BTreeMap::from([(
                    "net_cpu_us".into(),
                    compute_sample_stats(&net_f64),
                )]),
                runtime_ms: Some(net_ms),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence {
                raw_json: serde_json::to_value(&bench).ok(),
                ..EvalEvidence::default()
            },
            integrity: IntegrityChecks {
                no_forbidden_edits: bench.compliance.ok,
                deterministic_check: bench.deterministic,
                notes: [bench.compliance.violations, bench.compliance.warnings].concat(),
                ..IntegrityChecks::default()
            },
            duration_ms: net_ms.round() as u64,
            evaluated_at: Utc::now(),
            error_message: (!ok).then(|| {
                "make.fun compliance, determinism, oracle, or execution check failed".into()
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{CandidateId, GitOid, IslandId, VariationOpKind};
    use uuid::Uuid;

    #[tokio::test]
    async fn crashing_entry_without_determinism_or_oracle_is_rejected() {
        let dir = std::env::temp_dir().join(format!("evolve-makefun-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&dir).expect("create temp dir");
        fs::write(dir.join("main.py"), "import sys\nsys.exit(1)\n").expect("write crashing script");

        let cfg = MakefunConfig {
            entry_file: PathBuf::from("main.py"),
            warmup_runs: 1,
            timing_repeats: 2,
            check_determinism: false,
            oracle_cmd: None,
            ..MakefunConfig::default()
        };
        let runner = MakefunRunner::new(cfg);
        let bench = runner.benchmark_dir(&dir).expect("benchmark_dir");
        assert_eq!(
            bench.execution_failures, 3,
            "1 warmup + 2 timing repeats must all record execution failures"
        );

        let proposal = Proposal {
            id: CandidateId::new(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Diff,
            proposed_code: "import sys\nsys.exit(1)\n".into(),
            diff_patch: None,
            rationale: None,
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
            paradigm: None,
            search_mode: None,
            ticket_id: None,
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };
        let sandbox = SandboxHandle {
            id: "mf-crash".into(),
            worktree_path: dir.clone(),
            branch: None,
            base_oid: GitOid::new("HEAD"),
            created_at: Utc::now(),
        };
        let report = runner
            .evaluate(&proposal, &sandbox, EvalTier::Full)
            .await
            .expect("evaluate");
        assert_eq!(report.status, EvalStatus::Rejected);
        assert_eq!(report.primary_score, None);
        assert_eq!(
            report.measurements.scalar_scores.get("execution_failures"),
            Some(&3.0)
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
