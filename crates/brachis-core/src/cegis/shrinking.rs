//! Deterministic counterexample shrinking (`ddmin` line-block delta debugging plus
//! whitespace-token numeric bisection toward 0/1) and bounded SHA-256 Hall-of-Fame archiving.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::cegis::oracle::{CegisReport, CommandTarget, DualOracleVerifier, sha256_hex};
use crate::error::Result;

/// Strict margin preventing noisy tie-swaps inside [`CounterexampleArchive`].
const EPS: f64 = 1e-12;

/// Stored shrunk counterexample together with expected reference seed output for `EvalTier::Smoke`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CounterexampleEntry {
    /// Content-addressed SHA-256 hex digest of `input_bytes`.
    pub input_sha256: String,
    /// Minimized counterexample input bytes.
    pub input_bytes: Vec<u8>,
    /// Exact stdout produced by the reference seed on `input_bytes`.
    pub expected_seed_stdout: Vec<u8>,
    /// Stable verdict tag (`wrong_output`, `crash`, `timeout_blowup`, or `certificate_rejected`).
    pub verdict_kind: String,
    /// Normalized complexity regret `S_adv` observed on the shrunk input.
    pub complexity_regret: f64,
    /// Original unshrunk input byte length.
    pub original_len: usize,
    /// Shrunk input byte length.
    pub shrunk_len: usize,
}

impl CounterexampleEntry {
    /// Returns a lossy UTF-8 rendering of `input_bytes` for logs and prompt feedback.
    #[must_use]
    pub fn input_utf8_lossy(&self) -> String {
        String::from_utf8_lossy(&self.input_bytes).into_owned()
    }

    /// Exports `(input_bytes, expected_seed_stdout)` for `EvalTier::Smoke` regression replay.
    #[must_use]
    pub fn to_smoke_fixture(&self) -> (Vec<u8>, Vec<u8>) {
        (self.input_bytes.clone(), self.expected_seed_stdout.clone())
    }
}

/// Bounded, SHA-256 deduplicated Hall-of-Fame archive storing shrunk counterexamples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CounterexampleArchive {
    max_entries: usize,
    entries: Vec<CounterexampleEntry>,
}

impl CounterexampleArchive {
    /// Creates an empty archive holding at most `max_entries` unique counterexamples.
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: Vec::new(),
        }
    }

    /// Maximum number of deduplicated entries retained.
    #[must_use]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Current count of archived counterexamples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the archive contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Immutable view of archived counterexamples sorted by descending regret, then shortest input.
    #[must_use]
    pub fn entries(&self) -> &[CounterexampleEntry] {
        &self.entries
    }

    /// Checks whether an entry with the given SHA-256 hex digest is already stored.
    #[must_use]
    pub fn contains_sha256(&self, sha256: &str) -> bool {
        self.entries.iter().any(|e| e.input_sha256 == sha256)
    }

    /// Inserts `entry` using true SHA-256 deduplication on `entry.input_bytes`.
    ///
    /// Returns `true` when a brand-new unique entry was added and kept inside `max_entries`.
    /// Duplicate digests update the stored entry only if the newcomer has higher regret or shorter bytes.
    pub fn insert(&mut self, mut entry: CounterexampleEntry) -> bool {
        let canonical_sha = sha256_hex(&entry.input_bytes);
        entry.input_sha256 = canonical_sha.clone();
        entry.shrunk_len = entry.input_bytes.len();

        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.input_sha256 == canonical_sha)
        {
            if is_stronger_entry(&entry, existing) {
                *existing = entry;
                self.sort_entries();
            }
            return false;
        }

        self.entries.push(entry);
        self.sort_entries();
        if self.entries.len() > self.max_entries {
            self.entries.truncate(self.max_entries);
        }
        self.contains_sha256(&canonical_sha)
    }

    /// Exports all stored counterexamples as `(input_bytes, expected_seed_stdout)` smoke fixtures.
    #[must_use]
    pub fn smoke_fixtures(&self) -> Vec<(Vec<u8>, Vec<u8>)> {
        self.entries
            .iter()
            .map(CounterexampleEntry::to_smoke_fixture)
            .collect()
    }

    fn sort_entries(&mut self) {
        self.entries.sort_by(|a, b| {
            cmp_f64_desc(a.complexity_regret, b.complexity_regret)
                .then_with(|| a.input_bytes.len().cmp(&b.input_bytes.len()))
                .then_with(|| a.input_sha256.cmp(&b.input_sha256))
        });
    }
}

/// Configuration for [`CounterexampleShrinker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShrinkerConfig {
    /// Maximum oracle re-evaluations performed while shrinking one counterexample.
    pub max_oracle_evals: usize,
    /// When `true`, shrunk candidates must preserve the exact original verdict variant tag.
    pub preserve_exact_failure_kind: bool,
}

impl Default for ShrinkerConfig {
    fn default() -> Self {
        Self {
            max_oracle_evals: 256,
            preserve_exact_failure_kind: true,
        }
    }
}

/// Deterministic `ddmin` shrinker preserving seed exit 0 and candidate failure verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CounterexampleShrinker {
    config: ShrinkerConfig,
}

impl Default for CounterexampleShrinker {
    fn default() -> Self {
        Self::new(ShrinkerConfig::default())
    }
}

impl CounterexampleShrinker {
    /// Creates a shrinker from the supplied [`ShrinkerConfig`].
    #[must_use]
    pub fn new(config: ShrinkerConfig) -> Self {
        Self { config }
    }

    /// Returns the active shrinker configuration.
    #[must_use]
    pub fn config(&self) -> &ShrinkerConfig {
        &self.config
    }

    /// Minimizes `input` via line-block `ddmin` followed by whitespace-token numeric bisection toward 0/1.
    ///
    /// Returns `Ok(None)` when the original input does not reproduce a candidate counterexample.
    pub fn shrink(
        &self,
        verifier: &DualOracleVerifier,
        seed: &CommandTarget,
        candidate: &CommandTarget,
        input: &[u8],
    ) -> Result<Option<CounterexampleEntry>> {
        let initial_report = verifier.verify(seed, candidate, input)?;
        if !initial_report.is_counterexample() {
            return Ok(None);
        }

        let target_kind = initial_report.verdict.kind().to_owned();
        let mut state = ShrinkState {
            verifier,
            seed,
            candidate,
            target_kind: &target_kind,
            preserve_exact_kind: self.config.preserve_exact_failure_kind,
            evals_used: 0,
            max_evals: self.config.max_oracle_evals,
            best_input: input.to_vec(),
            best_report: initial_report,
        };

        state.ddmin_lines()?;
        state.bisect_numeric_tokens()?;

        let shrunk_bytes = state.best_input;
        let entry = CounterexampleEntry {
            input_sha256: sha256_hex(&shrunk_bytes),
            shrunk_len: shrunk_bytes.len(),
            input_bytes: shrunk_bytes,
            expected_seed_stdout: state.best_report.seed_stdout,
            verdict_kind: state.best_report.verdict.kind().to_owned(),
            complexity_regret: state.best_report.complexity_regret,
            original_len: input.len(),
        };
        Ok(Some(entry))
    }
}

struct ShrinkState<'a> {
    verifier: &'a DualOracleVerifier,
    seed: &'a CommandTarget,
    candidate: &'a CommandTarget,
    target_kind: &'a str,
    preserve_exact_kind: bool,
    evals_used: usize,
    max_evals: usize,
    best_input: Vec<u8>,
    best_report: CegisReport,
}

impl<'a> ShrinkState<'a> {
    fn try_candidate(&mut self, bytes: &[u8]) -> Result<bool> {
        if self.evals_used >= self.max_evals || bytes == self.best_input.as_slice() {
            return Ok(false);
        }
        self.evals_used += 1;
        let report = self.verifier.verify(self.seed, self.candidate, bytes)?;
        let matches = if self.preserve_exact_kind {
            report.verdict.kind() == self.target_kind
        } else {
            report.is_counterexample()
        };
        if matches {
            self.best_input = bytes.to_vec();
            self.best_report = report;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn has_budget(&self) -> bool {
        self.evals_used < self.max_evals
    }

    /// Classical Zeller line-block delta debugging (`ddmin`) preserving exact byte line endings.
    fn ddmin_lines(&mut self) -> Result<()> {
        let mut lines: Vec<Vec<u8>> = self
            .best_input
            .split_inclusive(|&b| b == b'\n')
            .map(<[u8]>::to_vec)
            .collect();
        if lines.len() <= 1 {
            return Ok(());
        }

        let mut granularity = 2usize;
        while lines.len() > 1 && self.has_budget() {
            let chunk_ranges = partition_ranges(lines.len(), granularity);
            let mut reduced = false;

            // Phase A: try each chunk alone (halves rapidly when few offending lines exist).
            for &(start, end) in &chunk_ranges {
                if !self.has_budget() {
                    break;
                }
                let subset = join_ranges(&lines[start..end]);
                if !subset.is_empty() && self.try_candidate(&subset)? {
                    lines = lines[start..end].to_vec();
                    granularity = 2;
                    reduced = true;
                    break;
                }
            }
            if reduced {
                continue;
            }

            // Phase B: try each complement (removes irrelevant blocks).
            if chunk_ranges.len() > 2 || lines.len() == 2 {
                for &(start, end) in &chunk_ranges {
                    if !self.has_budget() {
                        break;
                    }
                    let mut next_lines = Vec::with_capacity(lines.len() - (end - start));
                    next_lines.extend_from_slice(&lines[..start]);
                    next_lines.extend_from_slice(&lines[end..]);
                    if next_lines.is_empty() {
                        continue;
                    }
                    let complement = join_ranges(&next_lines);
                    if self.try_candidate(&complement)? {
                        lines = next_lines;
                        granularity = granularity.saturating_sub(1).max(2);
                        reduced = true;
                        break;
                    }
                }
                if reduced {
                    continue;
                }
            }

            if granularity >= lines.len() {
                break;
            }
            granularity = (granularity.saturating_mul(2)).min(lines.len());
        }
        Ok(())
    }

    /// Deterministically bisects signed integer whitespace tokens toward `0` or `1`.
    fn bisect_numeric_tokens(&mut self) -> Result<()> {
        let Ok(initial_text) = String::from_utf8(self.best_input.clone()) else {
            return Ok(());
        };
        let token_count = numeric_token_spans(&initial_text).len();
        for token_idx in 0..token_count {
            if !self.has_budget() {
                break;
            }
            let Ok(current_text) = String::from_utf8(self.best_input.clone()) else {
                break;
            };
            let spans = numeric_token_spans(&current_text);
            let Some(&(start, end, orig_val)) = spans.get(token_idx) else {
                continue;
            };
            if orig_val == 0 {
                continue;
            }

            // First probe 0, then 1 (for values other than 1).
            let replaced_zero = replace_span(&current_text, start, end, "0");
            if self.try_candidate(replaced_zero.as_bytes())? {
                continue;
            }
            if orig_val != 1 && self.has_budget() {
                let replaced_one = replace_span(&current_text, start, end, "1");
                if self.try_candidate(replaced_one.as_bytes())? {
                    continue;
                }
            }

            // Binary search between non-failing bound (`0` or `1`) and failing `orig_val`.
            let mut non_failing = if orig_val > 1 { 1_i128 } else { 0_i128 };
            let mut failing = orig_val;
            while (failing - non_failing).abs() > 1 && self.has_budget() {
                let mid = non_failing + (failing - non_failing) / 2;
                if mid == failing || mid == non_failing {
                    break;
                }
                let candidate_text = replace_span(&current_text, start, end, &mid.to_string());
                if self.try_candidate(candidate_text.as_bytes())? {
                    failing = mid;
                } else {
                    non_failing = mid;
                }
            }
        }
        Ok(())
    }
}

fn partition_ranges(len: usize, granularity: usize) -> Vec<(usize, usize)> {
    let parts = granularity.clamp(1, len);
    let base = len / parts;
    let rem = len % parts;
    let mut ranges = Vec::with_capacity(parts);
    let mut offset = 0usize;
    for i in 0..parts {
        let size = base + usize::from(i < rem);
        if size > 0 {
            ranges.push((offset, offset + size));
            offset += size;
        }
    }
    ranges
}

fn join_ranges(chunks: &[Vec<u8>]) -> Vec<u8> {
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for chunk in chunks {
        out.extend_from_slice(chunk);
    }
    out
}

fn numeric_token_spans(text: &str) -> Vec<(usize, usize, i128)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut idx = 0usize;
    while idx < bytes.len() {
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let start = idx;
        while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let end = idx;
        if end > start
            && let Ok(val) = text[start..end].parse::<i128>()
            && is_plain_integer(&text[start..end])
        {
            spans.push((start, end, val));
        }
    }
    spans
}

fn is_plain_integer(token: &str) -> bool {
    let digits = token.strip_prefix('-').unwrap_or(token);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn replace_span(text: &str, start: usize, end: usize, replacement: &str) -> String {
    let mut out = String::with_capacity(text.len() - (end - start) + replacement.len());
    out.push_str(&text[..start]);
    out.push_str(replacement);
    out.push_str(&text[end..]);
    out
}

fn is_stronger_entry(candidate: &CounterexampleEntry, existing: &CounterexampleEntry) -> bool {
    candidate.complexity_regret > existing.complexity_regret + EPS
        || ((candidate.complexity_regret - existing.complexity_regret).abs() <= EPS
            && candidate.input_bytes.len() < existing.input_bytes.len())
}

fn cmp_f64_desc(a: f64, b: f64) -> Ordering {
    b.total_cmp(&a)
}
