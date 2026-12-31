//! Append-only, hash-chained JSONL forensic event ledger with lossless state replay.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{BrachisError, Result};
use crate::model::{
    CandidateId, EvalReport, EventSeq, GitOid, InsightSnapshot, IslandId, LedgerEvent,
    ParadigmAttempt, Program, RunId, StrategyPolicy, TpeTrial,
};
use crate::storage::blobs::{hex_encode, sanitize_segment};
use crate::traits::ForensicLedger;

/// Well-known ledger event kinds written by [`crate::storage::actor::PersistenceHandle`] and the governor.
pub mod event_kinds {
    pub const RUN_CREATED: &str = "run_created";
    pub const RUN_UPDATED: &str = "run_updated";
    pub const CANDIDATE_RECORDED: &str = "candidate_recorded";
    pub const MEASUREMENT_RECORDED: &str = "measurement_recorded";
    pub const ISLAND_UPDATED: &str = "island_updated";
    pub const MAP_ELITE_UPDATED: &str = "map_elite_updated";
    pub const PARETO_REPLACED: &str = "pareto_replaced";
    pub const BANDIT_UPDATED: &str = "bandit_updated";
    pub const INSIGHT_RECORDED: &str = "insight_recorded";
    pub const TPE_TRIAL_RECORDED: &str = "tpe_trial_recorded";
    pub const STRATEGY_RECORDED: &str = "strategy_recorded";
    pub const CHECKPOINT_CREATED: &str = "checkpoint_created";
    pub const CANDIDATE_PROMOTED: &str = "candidate_promoted";
    pub const PARADIGM_RECORDED: &str = crate::model::EVENT_PARADIGM_RECORDED;
    pub const MIGRATION_APPLIED: &str = crate::model::EVENT_MIGRATION_APPLIED;
    pub const DREAM_POLICY_PROMOTED: &str = crate::model::EVENT_DREAM_POLICY_PROMOTED;
}

/// Borrowed event header fields passed to ledger hashing and serialization helpers.
#[derive(Debug, Clone, Copy)]
pub struct EventHashInput<'a> {
    pub seq: EventSeq,
    pub run_id: &'a RunId,
    pub timestamp_rfc3339: &'a str,
    pub kind: &'a str,
    pub candidate_id: Option<CandidateId>,
    pub island_id: Option<IslandId>,
    pub prev_hash: Option<&'a str>,
}

/// Typed request for synchronously appending a hash-chained event to [`JsonlLedger`].
#[derive(Debug, Clone)]
pub struct LedgerAppendRequest<'a> {
    pub run_id: &'a RunId,
    pub next_seq: EventSeq,
    pub prev_hash: Option<&'a str>,
    pub kind: &'a str,
    pub candidate_id: Option<CandidateId>,
    pub island_id: Option<IslandId>,
    pub payload: serde_json::Value,
}

struct EventLineFields<'a> {
    seq: EventSeq,
    run_id: &'a RunId,
    timestamp: DateTime<Utc>,
    kind: &'a str,
    candidate_id: Option<CandidateId>,
    island_id: Option<IslandId>,
    payload_json: &'a str,
    prev_hash: Option<&'a str>,
    hash: &'a str,
}

/// Lossless state reconstructed by replaying a run's append-only JSONL ledger.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReplayState {
    pub run_id: RunId,
    pub event_count: u64,
    pub last_seq: Option<EventSeq>,
    pub last_hash: Option<String>,
    pub iteration: u64,
    pub total_evaluations: u64,
    pub accepted_count: u64,
    pub rejected_count: u64,
    pub total_cost_usd: f64,
    pub best_score: Option<f64>,
    pub best_candidate_id: Option<CandidateId>,
    pub accepted_oid: Option<GitOid>,
    pub candidates: BTreeMap<CandidateId, Program>,
    pub measurements: Vec<EvalReport>,
    pub map_elites: BTreeMap<String, CandidateId>,
    pub bandit_states: BTreeMap<String, serde_json::Value>,
    pub insights: Vec<InsightSnapshot>,
    pub tpe_trials: BTreeMap<u64, TpeTrial>,
    pub strategies: Vec<StrategyPolicy>,
    #[serde(default)]
    pub paradigms: Vec<ParadigmAttempt>,
}

/// Buffered single-writer handle kept open per run inside the persistence actor.
pub(crate) struct RunLedgerWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    next_seq: EventSeq,
    prev_hash: Option<String>,
    buf: Vec<u8>,
}

impl RunLedgerWriter {
    /// Opens a run's JSONL ledger in append mode, reading its tail cursor once.
    pub(crate) fn open(ledger: &JsonlLedger, run_id: &RunId) -> Result<Self> {
        let path = ledger.ledger_path(run_id);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
        }
        let (next_seq, prev_hash) = ledger.tail_state(run_id)?;
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| BrachisError::io_path(&path, e))?;
        Ok(Self {
            path,
            writer: BufWriter::with_capacity(64 * 1024, file),
            next_seq,
            prev_hash,
            buf: Vec::with_capacity(1024),
        })
    }

    /// Formats and buffers one hash-chained event line using pre-canonicalized `payload_json`.
    pub(crate) fn write_event(
        &mut self,
        run_id: &RunId,
        kind: &str,
        candidate_id: Option<CandidateId>,
        island_id: Option<IslandId>,
        payload_json: &str,
    ) -> Result<(EventSeq, DateTime<Utc>, Option<String>, String)> {
        let (seq, timestamp) = (self.next_seq, Utc::now());
        let ts_str = timestamp.to_rfc3339();
        let hash = JsonlLedger::compute_event_hash_raw(
            &EventHashInput {
                seq,
                run_id,
                timestamp_rfc3339: &ts_str,
                kind,
                candidate_id,
                island_id,
                prev_hash: self.prev_hash.as_deref(),
            },
            payload_json,
        );
        write_event_line(
            &mut self.buf,
            &EventLineFields {
                seq,
                run_id,
                timestamp,
                kind,
                candidate_id,
                island_id,
                payload_json,
                prev_hash: self.prev_hash.as_deref(),
                hash: &hash,
            },
        )?;
        self.writer
            .write_all(&self.buf)
            .map_err(|e| BrachisError::io_path(&self.path, e))?;
        let prev = self.prev_hash.replace(hash.clone());
        self.next_seq = seq.next();
        Ok((seq, timestamp, prev, hash))
    }

    /// Flushes buffered bytes to the OS and optionally calls `sync_data`.
    pub(crate) fn flush(&mut self, fsync: bool) -> Result<()> {
        self.writer
            .flush()
            .map_err(|e| BrachisError::io_path(&self.path, e))?;
        if fsync {
            self.writer
                .get_ref()
                .sync_data()
                .map_err(|e| BrachisError::io_path(&self.path, e))?;
        }
        Ok(())
    }
}

/// Filesystem-backed append-only JSONL forensic ledger.
#[derive(Debug, Clone)]
pub struct JsonlLedger {
    state_dir: PathBuf,
    fsync_on_append: bool,
}

impl JsonlLedger {
    /// Creates a ledger rooted at `state_dir`, storing logs under `runs/<run_id>/ledger.jsonl`.
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        Self {
            state_dir: state_dir.into(),
            fsync_on_append: false,
        }
    }

    /// Enables or disables `fsync` (`sync_data`) on every appended line.
    pub fn with_fsync(mut self, enabled: bool) -> Self {
        self.fsync_on_append = enabled;
        self
    }

    /// Returns the filesystem path to the JSONL ledger for `run_id`.
    pub fn ledger_path(&self, run_id: &RunId) -> PathBuf {
        self.state_dir
            .join("runs")
            .join(sanitize_segment(run_id.as_str()))
            .join("ledger.jsonl")
    }

    /// Computes the canonical SHA-256 hash for a parsed [`LedgerEvent`] using the raw
    /// serialized payload substring from `raw_line` when present (preserving key order).
    pub fn compute_line_event_hash(raw_line: &str, ev: &LedgerEvent) -> Result<String> {
        let ts_str = ev.timestamp.to_rfc3339();
        let input = EventHashInput {
            seq: ev.seq,
            run_id: &ev.run_id,
            timestamp_rfc3339: &ts_str,
            kind: &ev.kind,
            candidate_id: ev.candidate_id,
            island_id: ev.island_id,
            prev_hash: ev.prev_hash.as_deref(),
        };
        match extract_raw_payload(raw_line) {
            Some(raw) => Ok(Self::compute_event_hash_raw(&input, raw)),
            None => Self::compute_event_hash(&input, &ev.payload),
        }
    }

    /// Computes the canonical SHA-256 hash linking an event to `prev_hash`.
    pub fn compute_event_hash(
        input: &EventHashInput<'_>,
        payload: &serde_json::Value,
    ) -> Result<String> {
        let json = serde_json::to_string(payload)?;
        Ok(Self::compute_event_hash_raw(input, &json))
    }

    /// Computes the canonical SHA-256 hash from pre-canonicalized `payload_json`.
    #[must_use]
    pub fn compute_event_hash_raw(input: &EventHashInput<'_>, payload_json: &str) -> String {
        let mut h = Sha256::new();
        let seq_s = input.seq.0.to_string();
        for part in [
            input.prev_hash.unwrap_or("GENESIS"),
            seq_s.as_str(),
            input.run_id.as_str(),
            input.timestamp_rfc3339,
            input.kind,
        ] {
            h.update(part.as_bytes());
            h.update(b"\n");
        }
        if let Some(cid) = input.candidate_id {
            h.update(cid.to_string().as_bytes());
        }
        h.update(b"\n");
        if let Some(iid) = input.island_id {
            h.update(iid.index().to_string().as_bytes());
        }
        h.update(b"\n");
        h.update(payload_json.as_bytes());
        hex_encode(&h.finalize())
    }

    /// Synchronously reads the `(next_seq, prev_hash)` tail for `run_id`.
    pub fn tail_state(&self, run_id: &RunId) -> Result<(EventSeq, Option<String>)> {
        let path = self.ledger_path(run_id);
        if !path.exists() {
            return Ok((EventSeq(1), None));
        }
        let mut last = None;
        for_each_event(&path, |ev| {
            last = Some((ev.seq.next(), ev.hash));
            Ok(true)
        })?;
        Ok(last.map_or((EventSeq(1), None), |(s, h)| (s, Some(h))))
    }

    /// Synchronously appends a single event line with explicit `next_seq`/`prev_hash` cursor.
    pub fn append_sync(&self, req: LedgerAppendRequest<'_>) -> Result<LedgerEvent> {
        let path = self.ledger_path(req.run_id);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
        }
        let timestamp = Utc::now();
        let ts_str = timestamp.to_rfc3339();
        let payload_json = serde_json::to_string(&req.payload)?;
        let hash = Self::compute_event_hash_raw(
            &EventHashInput {
                seq: req.next_seq,
                run_id: req.run_id,
                timestamp_rfc3339: &ts_str,
                kind: req.kind,
                candidate_id: req.candidate_id,
                island_id: req.island_id,
                prev_hash: req.prev_hash,
            },
            &payload_json,
        );
        let mut line = Vec::with_capacity(payload_json.len() + 256);
        write_event_line(
            &mut line,
            &EventLineFields {
                seq: req.next_seq,
                run_id: req.run_id,
                timestamp,
                kind: req.kind,
                candidate_id: req.candidate_id,
                island_id: req.island_id,
                payload_json: &payload_json,
                prev_hash: req.prev_hash,
                hash: &hash,
            },
        )?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| BrachisError::io_path(&path, e))?;
        file.write_all(&line)
            .map_err(|e| BrachisError::io_path(&path, e))?;
        file.flush().map_err(|e| BrachisError::io_path(&path, e))?;
        if self.fsync_on_append {
            file.sync_data()
                .map_err(|e| BrachisError::io_path(&path, e))?;
        }
        Ok(LedgerEvent {
            seq: req.next_seq,
            run_id: req.run_id.clone(),
            timestamp,
            kind: req.kind.to_owned(),
            candidate_id: req.candidate_id,
            island_id: req.island_id,
            payload: req.payload,
            prev_hash: req.prev_hash.map(ToOwned::to_owned),
            hash,
        })
    }

    /// Reads all events for `run_id` in append order.
    pub fn read_all(&self, run_id: &RunId) -> Result<Vec<LedgerEvent>> {
        self.read_since_sync(run_id, None, usize::MAX)
    }

    /// Reads events strictly after `after_seq`, bounded by `limit`.
    pub fn read_since_sync(
        &self,
        run_id: &RunId,
        after_seq: Option<EventSeq>,
        limit: usize,
    ) -> Result<Vec<LedgerEvent>> {
        let path = self.ledger_path(run_id);
        if !path.exists() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut events = Vec::new();
        for_each_event(&path, |ev| {
            if after_seq.is_none_or(|c| ev.seq > c) {
                events.push(ev);
            }
            Ok(events.len() < limit)
        })?;
        Ok(events)
    }

    /// Verifies monotonic `EventSeq` continuity and SHA-256 hash chaining.
    pub fn verify_chain_sync(&self, run_id: &RunId) -> Result<bool> {
        let path = self.ledger_path(run_id);
        if !path.exists() {
            return Ok(true);
        }
        let (mut expected_seq, mut expected_prev, mut ok) = (EventSeq(1), None::<String>, true);
        let res = for_each_event_raw(&path, |ev, raw_payload| {
            let ts_str = ev.timestamp.to_rfc3339();
            let input = EventHashInput {
                seq: ev.seq,
                run_id: &ev.run_id,
                timestamp_rfc3339: &ts_str,
                kind: &ev.kind,
                candidate_id: ev.candidate_id,
                island_id: ev.island_id,
                prev_hash: ev.prev_hash.as_deref(),
            };
            let computed = match raw_payload {
                Some(raw) => Self::compute_event_hash_raw(&input, raw),
                None => Self::compute_event_hash(&input, &ev.payload)?,
            };
            let valid = ev.seq == expected_seq
                && ev.prev_hash == expected_prev
                && &ev.run_id == run_id
                && computed == ev.hash;
            if !valid {
                ok = false;
                return Ok(false);
            }
            expected_prev = Some(ev.hash);
            expected_seq = expected_seq.next();
            Ok(true)
        });
        Ok(res.is_ok() && ok)
    }

    /// Forces `sync_data` on the run's ledger file if it exists.
    pub fn sync_run(&self, run_id: &RunId) -> Result<()> {
        let path = self.ledger_path(run_id);
        if !path.exists() {
            return Ok(());
        }
        OpenOptions::new()
            .read(true)
            .open(&path)
            .map_err(|e| BrachisError::io_path(&path, e))?
            .sync_data()
            .map_err(|e| BrachisError::io_path(&path, e))
    }

    /// Replays all events in `run_id`'s JSONL ledger into a full [`ReplayState`] with hash verification.
    pub fn replay(&self, run_id: &RunId) -> Result<ReplayState> {
        let path = self.ledger_path(run_id);
        if !path.exists() {
            return Ok(ReplayState {
                run_id: run_id.clone(),
                ..ReplayState::default()
            });
        }
        replay_path(&path, run_id, true)
    }

    /// Replays a ledger directly from an explicit JSONL file path.
    pub fn replay_file(path: impl AsRef<Path>, run_id: &RunId) -> Result<ReplayState> {
        replay_path(path.as_ref(), run_id, false)
    }
}

fn extract_raw_payload(line: &str) -> Option<&str> {
    let after_island = line.find(",\"island_id\":")?;
    let p_marker = line[after_island..].find(",\"payload\":")?;
    let start = after_island + p_marker + ",\"payload\":".len();
    let (body, _) = line[start..].rsplit_once(",\"prev_hash\":")?;
    Some(body)
}

fn for_each_event(path: &Path, mut f: impl FnMut(LedgerEvent) -> Result<bool>) -> Result<()> {
    for_each_event_raw(path, |ev, _| f(ev))
}

fn for_each_event_raw(
    path: &Path,
    mut f: impl FnMut(LedgerEvent, Option<&str>) -> Result<bool>,
) -> Result<()> {
    let mut reader = BufReader::with_capacity(
        64 * 1024,
        File::open(path).map_err(|e| BrachisError::io_path(path, e))?,
    );
    let (mut line, mut line_no) = (String::new(), 0usize);
    loop {
        line.clear();
        if reader
            .read_line(&mut line)
            .map_err(|e| BrachisError::io_path(path, e))?
            == 0
        {
            break;
        }
        line_no += 1;
        if line.trim().is_empty() {
            continue;
        }
        let ev: LedgerEvent = serde_json::from_str(&line).map_err(|e| {
            BrachisError::InvalidState(format!(
                "corrupt ledger line {line_no} in {}: {e}",
                path.display()
            ))
        })?;
        if !f(ev, extract_raw_payload(&line))? {
            break;
        }
    }
    Ok(())
}

fn replay_path(path: &Path, run_id: &RunId, verify_hash: bool) -> Result<ReplayState> {
    let mut state = ReplayState {
        run_id: run_id.clone(),
        ..ReplayState::default()
    };
    let (mut expected_seq, mut expected_prev) = (EventSeq(1), None::<String>);
    for_each_event_raw(path, |ev, raw_payload| {
        if ev.seq != expected_seq || ev.prev_hash != expected_prev {
            return Err(BrachisError::InvalidState(format!(
                "ledger chain broken at seq {} (expected {}) in {}",
                ev.seq,
                expected_seq,
                path.display()
            )));
        }
        if verify_hash {
            let ts_str = ev.timestamp.to_rfc3339();
            let input = EventHashInput {
                seq: ev.seq,
                run_id: &ev.run_id,
                timestamp_rfc3339: &ts_str,
                kind: &ev.kind,
                candidate_id: ev.candidate_id,
                island_id: ev.island_id,
                prev_hash: ev.prev_hash.as_deref(),
            };
            let computed = match raw_payload {
                Some(raw) => JsonlLedger::compute_event_hash_raw(&input, raw),
                None => JsonlLedger::compute_event_hash(&input, &ev.payload)?,
            };
            if computed != ev.hash {
                return Err(BrachisError::InvalidState(format!(
                    "ledger hash mismatch at seq {} for run {} (ts={}, kind={})",
                    ev.seq,
                    run_id,
                    ev.timestamp.to_rfc3339(),
                    ev.kind
                )));
            }
        }
        state.event_count += 1;
        state.last_seq = Some(ev.seq);
        state.last_hash = Some(ev.hash.clone());
        expected_prev = Some(ev.hash);
        expected_seq = expected_seq.next();
        apply_event_to_state(&mut state, ev.kind.as_str(), ev.payload);
        Ok(true)
    })?;
    Ok(state)
}

fn write_event_line(buf: &mut Vec<u8>, fields: &EventLineFields<'_>) -> Result<()> {
    buf.clear();
    buf.extend_from_slice(b"{\"seq\":");
    buf.extend_from_slice(fields.seq.0.to_string().as_bytes());
    buf.extend_from_slice(b",\"run_id\":");
    serde_json::to_writer(&mut *buf, fields.run_id.as_str())?;
    buf.extend_from_slice(b",\"timestamp\":");
    serde_json::to_writer(&mut *buf, &fields.timestamp)?;
    buf.extend_from_slice(b",\"kind\":");
    serde_json::to_writer(&mut *buf, fields.kind)?;
    buf.extend_from_slice(b",\"candidate_id\":");
    match fields.candidate_id {
        Some(cid) => {
            buf.push(b'"');
            buf.extend_from_slice(cid.to_string().as_bytes());
            buf.push(b'"');
        }
        None => buf.extend_from_slice(b"null"),
    }
    buf.extend_from_slice(b",\"island_id\":");
    match fields.island_id {
        Some(iid) => buf.extend_from_slice(iid.index().to_string().as_bytes()),
        None => buf.extend_from_slice(b"null"),
    }
    buf.extend_from_slice(b",\"payload\":");
    buf.extend_from_slice(fields.payload_json.as_bytes());
    buf.extend_from_slice(b",\"prev_hash\":");
    match fields.prev_hash {
        Some(p) => serde_json::to_writer(&mut *buf, p)?,
        None => buf.extend_from_slice(b"null"),
    }
    buf.extend_from_slice(b",\"hash\":\"");
    buf.extend_from_slice(fields.hash.as_bytes());
    buf.extend_from_slice(b"\"}\n");
    Ok(())
}

fn apply_event_to_state(state: &mut ReplayState, kind: &str, mut payload: serde_json::Value) {
    let Some(m) = payload.as_object_mut() else {
        return;
    };
    macro_rules! take_typed {
        ($key:expr, $ty:ty) => {
            m.remove($key)
                .and_then(|v| serde_json::from_value::<$ty>(v).ok())
        };
    }
    match kind {
        event_kinds::RUN_CREATED | event_kinds::RUN_UPDATED => {
            if let Some(v) = m.get("iteration").and_then(|v| v.as_u64()) {
                state.iteration = v;
            }
            if let Some(v) = m.get("total_evaluations").and_then(|v| v.as_u64()) {
                state.total_evaluations = v;
            }
            if let Some(v) = m.get("accepted_count").and_then(|v| v.as_u64()) {
                state.accepted_count = v;
            }
            if let Some(v) = m.get("rejected_count").and_then(|v| v.as_u64()) {
                state.rejected_count = v;
            }
            if let Some(v) = m.get("total_cost_usd").and_then(|v| v.as_f64()) {
                state.total_cost_usd = v;
            }
            if let Some(v) = m.get("best_score").and_then(|v| v.as_f64()) {
                state.best_score = Some(v);
            }
            if let Some(c) = m
                .get("best_candidate_id")
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse().ok())
            {
                state.best_candidate_id = Some(c);
            }
            if let Some(s) = m.get("git_accepted_oid").and_then(|v| v.as_str()) {
                state.accepted_oid = Some(GitOid::new(s));
            }
        }
        event_kinds::CANDIDATE_RECORDED => {
            if let Some(prog) = take_typed!("program", Program) {
                let eval_passed = prog
                    .eval_report
                    .as_ref()
                    .is_none_or(|r| r.status == crate::model::EvalStatus::Passed);
                let champion_eligible_tier = prog
                    .eval_report
                    .as_ref()
                    .is_none_or(|r| crate::eval::is_champion_eligible_tier(r.tier));
                let legacy_accepted = prog
                    .metadata
                    .get("accepted")
                    .and_then(serde_json::Value::as_bool)
                    != Some(false);
                let can_update_best = match prog.acceptance {
                    crate::model::AcceptanceState::Champion => eval_passed,
                    crate::model::AcceptanceState::SteppingStone
                    | crate::model::AcceptanceState::Rejected => false,
                    crate::model::AcceptanceState::Pending => {
                        eval_passed && champion_eligible_tier && legacy_accepted
                    }
                };
                if can_update_best
                    && let Some(score) = prog
                        .eval_report
                        .as_ref()
                        .and_then(|r| r.primary_score)
                        .or_else(|| prog.metrics.get("combined_score").copied())
                        .filter(|s| s.is_finite())
                    && state.best_score.is_none_or(|b| score > b)
                {
                    state.best_score = Some(score);
                    state.best_candidate_id = Some(prog.id);
                }
                state.candidates.insert(prog.id, prog);
            }
        }
        event_kinds::MEASUREMENT_RECORDED => {
            if let Some(r) = take_typed!("report", EvalReport) {
                state.measurements.push(r);
            }
        }
        event_kinds::MAP_ELITE_UPDATED => {
            if let (Some(i), Some(k), Some(c)) = (
                m.get("island_id").and_then(|v| v.as_u64()),
                m.get("cell_key").and_then(|v| v.as_str()),
                m.get("candidate_id")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.parse().ok()),
            ) {
                state.map_elites.insert(format!("{i}:{k}"), c);
            }
        }
        event_kinds::BANDIT_UPDATED => {
            if let (Some(n), Some(st)) = (
                m.get("name")
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned),
                m.remove("state"),
            ) {
                state.bandit_states.insert(n, st);
            }
        }
        event_kinds::INSIGHT_RECORDED => {
            if let Some(ins) = take_typed!("insight", InsightSnapshot) {
                state.insights.push(ins);
            }
        }
        event_kinds::TPE_TRIAL_RECORDED => {
            if let Some(t) = take_typed!("trial", TpeTrial) {
                state.tpe_trials.insert(t.trial_id, t);
            }
        }
        event_kinds::STRATEGY_RECORDED => {
            if let Some(p) = take_typed!("policy", StrategyPolicy) {
                state.strategies.push(p);
            }
        }
        event_kinds::PARADIGM_RECORDED => {
            if let Some(a) = take_typed!("attempt", ParadigmAttempt) {
                state.paradigms.push(a);
            }
        }
        event_kinds::CANDIDATE_PROMOTED => {
            if let Some(s) = m.get("git_oid").and_then(|v| v.as_str()) {
                state.accepted_oid = Some(GitOid::new(s));
            }
            if let Some(c) = m
                .get("candidate_id")
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse().ok())
            {
                state.best_candidate_id = Some(c);
            }
            if let Some(s) = m.get("score").and_then(|v| v.as_f64()) {
                state.best_score = Some(s);
            }
        }
        _ => {}
    }
}

#[async_trait]
impl ForensicLedger for JsonlLedger {
    async fn append(
        &self,
        run_id: &RunId,
        kind: &str,
        candidate_id: Option<CandidateId>,
        island_id: Option<IslandId>,
        payload: serde_json::Value,
    ) -> Result<LedgerEvent> {
        let (this, run_id, kind) = (self.clone(), run_id.clone(), kind.to_owned());
        tokio::task::spawn_blocking(move || {
            let (seq, prev) = this.tail_state(&run_id)?;
            this.append_sync(LedgerAppendRequest {
                run_id: &run_id,
                next_seq: seq,
                prev_hash: prev.as_deref(),
                kind: &kind,
                candidate_id,
                island_id,
                payload,
            })
        })
        .await
        .map_err(|e| BrachisError::Internal(format!("ledger join error: {e}")))?
    }
    async fn read_since(
        &self,
        run_id: &RunId,
        after_seq: Option<EventSeq>,
        limit: usize,
    ) -> Result<Vec<LedgerEvent>> {
        let (this, run_id) = (self.clone(), run_id.clone());
        tokio::task::spawn_blocking(move || this.read_since_sync(&run_id, after_seq, limit))
            .await
            .map_err(|e| BrachisError::Internal(format!("ledger join error: {e}")))?
    }
    async fn verify_chain(&self, run_id: &RunId) -> Result<bool> {
        let (this, run_id) = (self.clone(), run_id.clone());
        tokio::task::spawn_blocking(move || this.verify_chain_sync(&run_id))
            .await
            .map_err(|e| BrachisError::Internal(format!("ledger join error: {e}")))?
    }
}
