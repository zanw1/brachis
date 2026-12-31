//! Content-addressed SHA-256 blob store for externalizing large sources, logs, and profiler dumps.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::{BrachisError, Result};
use crate::model::RunId;

/// Threshold above which candidate source code or log payloads are externalized to blobs.
pub const EXTERNALIZE_THRESHOLD_BYTES: usize = 64 * 1024;

/// Content-addressed blob store laid out at `<state_dir>/runs/<run_id>/blobs/<sha256>`.
#[derive(Debug, Clone)]
pub struct BlobStore {
    root: PathBuf,
}

impl BlobStore {
    /// Opens (creating directories if needed) the blob store for a run.
    pub fn open(state_dir: impl AsRef<Path>, run_id: &RunId) -> Result<Self> {
        Self::at_dir(Self::run_root(state_dir.as_ref(), run_id))
    }

    /// Creates a blob store rooted at `blobs_dir`, creating directories if needed.
    pub fn at_dir(blobs_dir: impl Into<PathBuf>) -> Result<Self> {
        let root = blobs_dir.into();
        fs::create_dir_all(&root).map_err(|e| BrachisError::io_path(&root, e))?;
        Ok(Self { root })
    }

    /// Constructs a run blob store handle without touching the filesystem until a write occurs.
    pub(crate) fn for_run_lazy(state_dir: &Path, run_id: &RunId) -> Self {
        Self {
            root: Self::run_root(state_dir, run_id),
        }
    }

    fn run_root(state_dir: &Path, run_id: &RunId) -> PathBuf {
        state_dir
            .join("runs")
            .join(sanitize_segment(run_id.as_str()))
            .join("blobs")
    }

    /// Returns the filesystem root directory containing blob objects.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Computes the lowercase hexadecimal SHA-256 digest of `bytes`.
    pub fn sha256_hex(bytes: &[u8]) -> String {
        hex_encode(&Sha256::digest(bytes))
    }

    /// Stores raw bytes under their SHA-256 digest atomically and returns the hex digest.
    pub fn put_bytes(&self, data: &[u8]) -> Result<String> {
        let hash = Self::sha256_hex(data);
        let target = self.blob_path(&hash)?;
        if target.exists() {
            return Ok(hash);
        }
        fs::create_dir_all(&self.root).map_err(|e| BrachisError::io_path(&self.root, e))?;
        let tmp = self.root.join(format!(
            ".{hash}.{}.{}.tmp",
            std::process::id(),
            uuid::Uuid::now_v7()
        ));
        {
            let mut file = File::create(&tmp).map_err(|e| BrachisError::io_path(&tmp, e))?;
            file.write_all(data)
                .map_err(|e| BrachisError::io_path(&tmp, e))?;
            file.flush().map_err(|e| BrachisError::io_path(&tmp, e))?;
        }
        if let Err(err) = fs::rename(&tmp, &target) {
            if let Err(rm_err) = fs::remove_file(&tmp) {
                tracing::warn!(path = %tmp.display(), error = %rm_err, "failed to remove temporary blob file after rename failure");
            }
            if !target.exists() {
                return Err(BrachisError::io_path(&target, err));
            }
        }
        Ok(hash)
    }

    /// Stores UTF-8 text under its SHA-256 digest and returns the hex digest.
    pub fn put_str(&self, text: &str) -> Result<String> {
        self.put_bytes(text.as_bytes())
    }

    /// Reads blob bytes and verifies the SHA-256 digest matches `hash`.
    pub fn get_bytes(&self, hash: &str) -> Result<Vec<u8>> {
        let path = self.blob_path(hash)?;
        let bytes = fs::read(&path).map_err(|e| BrachisError::io_path(&path, e))?;
        let actual = Self::sha256_hex(&bytes);
        if actual != hash {
            return Err(BrachisError::InvalidState(format!(
                "blob integrity mismatch at {}: expected {hash}, got {actual}",
                path.display()
            )));
        }
        Ok(bytes)
    }

    /// Reads a UTF-8 blob and verifies its SHA-256 digest.
    pub fn get_str(&self, hash: &str) -> Result<String> {
        String::from_utf8(self.get_bytes(hash)?)
            .map_err(|e| BrachisError::InvalidState(format!("blob {hash} is not valid UTF-8: {e}")))
    }

    /// Returns true if a blob with the given validated SHA-256 digest exists.
    pub fn exists(&self, hash: &str) -> bool {
        self.blob_path(hash).is_ok_and(|p| p.exists())
    }

    /// Externalizes `text` when its byte length exceeds [`EXTERNALIZE_THRESHOLD_BYTES`].
    pub fn maybe_externalize_str(&self, text: &str) -> Result<(Option<String>, Option<String>)> {
        if text.len() > EXTERNALIZE_THRESHOLD_BYTES {
            Ok((None, Some(self.put_str(text)?)))
        } else {
            Ok((Some(text.to_owned()), None))
        }
    }

    /// Resolves a string stored either inline or via a blob hash.
    pub fn hydrate_str(&self, inline: Option<&str>, blob_hash: Option<&str>) -> Result<String> {
        match (inline, blob_hash) {
            (Some(s), _) => Ok(s.to_owned()),
            (None, Some(h)) => self.get_str(h),
            (None, None) => Ok(String::new()),
        }
    }

    /// Resolves the path for a validated 64-hex SHA-256 digest.
    pub fn blob_path(&self, hash: &str) -> Result<PathBuf> {
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(BrachisError::Validation(format!(
                "invalid sha256 blob digest: {hash:?}"
            )));
        }
        Ok(self.root.join(hash.to_ascii_lowercase()))
    }
}

/// Encodes raw bytes as lowercase hexadecimal.
pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Prevents path traversal in run identifiers mapped to directory names.
pub fn sanitize_segment(raw: &str) -> String {
    let out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() || out == "." || out == ".." {
        "default".to_owned()
    } else {
        out
    }
}
