//! Persistent storage layer: WAL SQLite archive, JSONL forensic ledger, SHA-256 blobs, and single-writer actor.

pub mod actor;
pub mod blobs;
pub mod ledger;
pub mod sqlite;
pub mod sqlite_external;
pub mod sqlite_ledger;
pub mod sqlite_synthesis;

pub use actor::{
    BundleCommitReceipt, CandidateCommitBundle, LedgerSettlementCommit, PendingReceiptCommit,
    PersistenceConfig, PersistenceEvent, PersistenceHandle, SynthesisTableSync,
};
pub use blobs::{BlobStore, EXTERNALIZE_THRESHOLD_BYTES, sanitize_segment};
pub use ledger::{JsonlLedger, ReplayState};
pub use sqlite::{
    BanditStateRow, CandidateAcceptanceFilter, CandidateQuery, FullRunSnapshot, InsightHistoryRow,
    IslandStateRow, MapEliteCellRow, MeasurementDetailRow, MeasurementSnapshotRow, ParetoRow,
    RunRecord, SqliteStore, StrategyHistoryRow, TpeTrialSnapshotRow,
};
pub use sqlite_external::{
    ExportReceiptRow, RunExternalBinding, TpeTrialMetadataRow, VerifiedWriteAccess,
    WriteAccessCategory, WriteAccessRequest, adopt_in_flight_attempts,
    assert_pinned_snapshot_revision, find_active_or_settled_attempt_for_eval,
    find_settled_receipt_by_attempt_evidence, get_run_external_binding, insert_export_receipt,
    invalidate_export_receipts_for_candidate, list_export_receipts, list_tpe_trial_metadata,
    lookup_receipt_by_id, lookup_receipt_flexible, semantic_request_hash, set_run_external_binding,
    update_attempt_settlement_refs, upsert_tpe_trial_metadata, verify_run_write_access,
};
pub use sqlite_ledger::{
    CandidatePurpose, CostBasis, EvaluationAttemptRow, ExternalJobState, LeaseClaimOutcome,
    MeasurementLifecycleState, MeasurementReviewRow, NewRunEvent, OutboxRow, RequestReceiptRow,
    RunControlRow, RunEventRow, RunLifecycleState, RunSnapshotRow, SourceUsageSummary,
    TicketLifecycleState, UsageEventRow, UsageLedgerSummary, append_run_event,
    check_and_advance_revision, claim_write_lease, ensure_run_control, get_run_control,
    has_prior_verified_execution_artifact, insert_measurement_review, insert_outbox_item,
    insert_request_receipt, insert_run_snapshot, latest_run_snapshot, list_all_outbox,
    list_evaluation_attempts, list_measurement_reviews, list_pending_outbox, list_request_receipts,
    list_run_events_since, list_usage_events, lookup_or_verify_receipt, set_run_lifecycle_state,
    upsert_evaluation_attempt,
};
pub use sqlite_synthesis::SynthesisItemRow;
