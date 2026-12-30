//! Persistent storage layer: WAL SQLite archive, JSONL forensic ledger, SHA-256 blobs, and single-writer actor.

pub mod actor;
pub mod blobs;
pub mod ledger;
pub mod sqlite;
pub mod sqlite_synthesis;

pub use actor::{
    CandidateCommitBundle, PersistenceConfig, PersistenceEvent, PersistenceHandle,
    SynthesisTableSync,
};
pub use blobs::{BlobStore, EXTERNALIZE_THRESHOLD_BYTES, sanitize_segment};
pub use ledger::{JsonlLedger, ReplayState};
pub use sqlite::{
    BanditStateRow, CandidateAcceptanceFilter, CandidateQuery, InsightHistoryRow, IslandStateRow,
    MapEliteCellRow, MeasurementDetailRow, ParetoRow, RunRecord, SqliteStore, StrategyHistoryRow,
};
pub use sqlite_synthesis::SynthesisItemRow;
