//! Error types shared across the `Brachis` workspace.

use std::path::PathBuf;

use thiserror::Error;

/// Unified result alias using [`BrachisError`].
pub type Result<T> = std::result::Result<T, BrachisError>;

/// Backwards-compatibility alias for [`BrachisError`].
pub type EvolveError = BrachisError;

/// Workspace-wide error type for configuration, storage, evaluation, and evolution logic.
#[derive(Debug, Error)]
pub enum BrachisError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("validation error: {0}")]
    Validation(String),

    #[error("I/O error at {path:?}: {source}")]
    IoPath {
        path: Option<PathBuf>,
        #[source]
        source: std::io::Error,
    },

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("YAML serialization error: {0}")]
    Yaml(#[from] serde_yaml_ng::Error),

    #[error("TOML deserialization error: {0}")]
    TomlDe(#[from] toml::de::Error),

    #[error("TOML serialization error: {0}")]
    TomlSer(#[from] toml::ser::Error),

    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("git/workspace error: {0}")]
    Git(String),

    #[error("sandbox error: {0}")]
    Sandbox(String),

    #[error("evaluation error: {0}")]
    Evaluation(String),

    #[error("pre-evaluation gate rejected candidate: {0}")]
    PreGate(String),

    #[error("acceptance gate error: {0}")]
    Gate(String),

    #[error("archive error: {0}")]
    Archive(String),

    #[error("variation operator error: {0}")]
    Variation(String),

    #[error("LLM provider error: {0}")]
    Llm(String),

    #[error("policy/script error: {0}")]
    Policy(String),

    #[error("entity not found: {0}")]
    NotFound(String),

    #[error("invalid state: {0}")]
    InvalidState(String),

    #[error("operation timed out after {0}ms")]
    Timeout(u64),

    #[error("operation cancelled: {0}")]
    Cancelled(String),

    #[error("internal error: {0}")]
    Internal(String),
}

impl BrachisError {
    /// Attaches a filesystem path context to an `std::io::Error`.
    pub fn io_path(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::IoPath {
            path: Some(path.into()),
            source,
        }
    }
}
