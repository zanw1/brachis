//! Adversarial input mutation engine hunting both correctness bugs and complexity tail-regret
//! (`t_cand / t_ref > 2.0`) within `< 50` oracle evaluations, plus JSONL auto-latching of shrunk
//! counterexamples for `EvalTier::Smoke` regression gates (`BRACHIS_CEGIS_CASES_FILE`).

use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::cegis::oracle::{CegisVerdict, CommandTarget, DualOracleVerifier, sha256_hex};
use crate::cegis::shrinking::CounterexampleEntry;
use crate::error::{BrachisError, Result};

/// Canonical filename storing auto-latched shrunk counterexamples under `.brachis/runs/<run_id>/`.
pub const CEGIS_SMOKE_CASES_FILENAME: &str = "cegis_smoke_cases.jsonl";

/// Environment variable exported to evaluators (`python_bridge` / `eval_plan`) pointing to the
/// run's latched CEGIS smoke counterexamples JSONL file.
pub const BRACHIS_CEGIS_CASES_ENV: &str = "BRACHIS_CEGIS_CASES_FILE";

/// Default maximum adversarial mutation evaluations per hunt (strictly `< 50`).
pub const DEFAULT_MAX_MUTATION_EVALS: usize = 36;

/// Hard upper bound enforcing `< 50` evaluations per mutation hunt.
pub const MAX_MUTATION_EVALS_CAP: usize = 49;

/// Default tail-regret multiplier threshold (`t_cand / t_ref > 2.0`).
pub const DEFAULT_REGRET_THRESHOLD: f64 = 2.0;

/// Returns the canonical path `.brachis/runs/<run_id>/cegis_smoke_cases.jsonl` (relative to `state_dir`).
#[must_use]
pub fn cegis_smoke_cases_path(state_dir: &Path, run_id: &str) -> PathBuf {
    state_dir
        .join("runs")
        .join(run_id)
        .join(CEGIS_SMOKE_CASES_FILENAME)
}

/// One JSONL record latched to `cegis_smoke_cases.jsonl` for automatic smoke-tier regression replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatchedSmokeCase {
    pub input_sha256: String,
    pub input_utf8: String,
    pub expected_stdout_utf8: String,
    pub verdict_kind: String,
    pub complexity_regret: f64,
    pub shrunk_len: usize,
}

impl From<&CounterexampleEntry> for LatchedSmokeCase {
    fn from(entry: &CounterexampleEntry) -> Self {
        Self {
            input_sha256: entry.input_sha256.clone(),
            input_utf8: entry.input_utf8_lossy(),
            expected_stdout_utf8: String::from_utf8_lossy(&entry.expected_seed_stdout).into_owned(),
            verdict_kind: entry.verdict_kind.clone(),
            complexity_regret: entry.complexity_regret,
            shrunk_len: entry.shrunk_len,
        }
    }
}

/// Deduplicates by `input_sha256` and appends new shrunk counterexamples to `path` in JSONL format.
/// Returns the number of newly latched entries written.
pub fn latch_counterexamples_jsonl(path: &Path, entries: &[CounterexampleEntry]) -> Result<usize> {
    if entries.is_empty() {
        return Ok(0);
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
    }
    let mut existing_shas: BTreeSet<String> = load_latched_counterexamples_jsonl(path)?
        .into_iter()
        .map(|c| c.input_sha256)
        .collect();
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| BrachisError::io_path(path, e))?;
    let mut written = 0usize;
    for entry in entries {
        let sha = if entry.input_sha256.is_empty() {
            sha256_hex(&entry.input_bytes)
        } else {
            entry.input_sha256.clone()
        };
        if !existing_shas.insert(sha) {
            continue;
        }
        let rec = LatchedSmokeCase::from(entry);
        let line = serde_json::to_string(&rec)?;
        writeln!(file, "{line}").map_err(|e| BrachisError::io_path(path, e))?;
        written += 1;
    }
    Ok(written)
}

/// Reads all latched smoke counterexamples from `path` (returning an empty vector if missing).
pub fn load_latched_counterexamples_jsonl(path: &Path) -> Result<Vec<LatchedSmokeCase>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(path).map_err(|e| BrachisError::io_path(path, e))?;
    let mut out = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(item) = serde_json::from_str::<LatchedSmokeCase>(t) {
            out.push(item);
        }
    }
    Ok(out)
}

/// Mutation strategy tags emitted by [`AdversarialInputMutator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MutationKind {
    BoundaryEmpty,
    BoundarySingle,
    BoundaryMaxScale,
    DuplicateLines,
    ExtremeWeights,
    BitDigitFlip,
    LineShuffle,
}

/// One deterministically mutated test input generated from a seed corpus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MutatedInput {
    pub kind: MutationKind,
    pub bytes: Vec<u8>,
}

/// Configuration for [`AdversarialInputMutator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MutatorConfig {
    /// Deterministic PRNG seed for shuffles and digit/bit flips.
    pub seed: u64,
    /// Maximum number of oracle evaluations during a hunt (strictly capped to `< 50`).
    pub max_evals: usize,
    /// Ratio threshold `t_cand / t_ref > regret_threshold` flagging tail-complexity regret.
    pub regret_threshold: f64,
    /// Minimum candidate wall-clock milliseconds before flagging a complexity regret ratio
    /// (filters sub-millisecond OS scheduling noise).
    pub min_regret_wall_ms: f64,
    /// Maximum byte length allowed for scaled-up adversarial inputs.
    pub max_mutated_bytes: usize,
}

impl Default for MutatorConfig {
    fn default() -> Self {
        Self {
            seed: 0xC361_5A07,
            max_evals: DEFAULT_MAX_MUTATION_EVALS,
            regret_threshold: DEFAULT_REGRET_THRESHOLD,
            min_regret_wall_ms: 2.0,
            max_mutated_bytes: 64 * 1024,
        }
    }
}

/// Summary returned by [`AdversarialInputMutator::hunt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdversarialHuntReport {
    pub evals_used: usize,
    pub correctness_failures: usize,
    pub regret_violations: usize,
    pub peak_regret: f64,
    pub worst_correctness_input: Option<Vec<u8>>,
    pub worst_correctness_verdict: Option<CegisVerdict>,
    pub worst_regret_entry: Option<CounterexampleEntry>,
    pub triggered_strategies: Vec<MutationKind>,
}

/// Deterministic adversarial input mutator targeting both wrong outputs and complexity regret.
#[derive(Debug, Clone)]
pub struct AdversarialInputMutator {
    config: MutatorConfig,
}

impl Default for AdversarialInputMutator {
    fn default() -> Self {
        Self::new(MutatorConfig::default())
    }
}

impl AdversarialInputMutator {
    /// Creates an adversarial mutator with `max_evals` strictly clamped to `1..=49` (`< 50`).
    #[must_use]
    pub fn new(mut config: MutatorConfig) -> Self {
        config.max_evals = config.max_evals.clamp(1, MAX_MUTATION_EVALS_CAP);
        if !config.regret_threshold.is_finite() || config.regret_threshold <= 1.0 {
            config.regret_threshold = DEFAULT_REGRET_THRESHOLD;
        }
        if !config.min_regret_wall_ms.is_finite() || config.min_regret_wall_ms < 0.0 {
            config.min_regret_wall_ms = 0.0;
        }
        config.max_mutated_bytes = config.max_mutated_bytes.clamp(256, 512 * 1024);
        Self { config }
    }

    /// Returns the effective clamped mutator configuration.
    #[must_use]
    pub const fn config(&self) -> &MutatorConfig {
        &self.config
    }

    /// Generates deduplicated adversarial mutations covering boundary sizes (`0`, `1`, `max`),
    /// duplicate lines, extreme weights (`1` and `1_000_000`), bit/digit flips, and shuffles.
    #[must_use]
    pub fn generate_mutations(&self, seed_inputs: &[Vec<u8>]) -> Vec<MutatedInput> {
        let mut rng = ChaCha8Rng::seed_from_u64(self.config.seed);
        let mut seen: BTreeSet<String> = seed_inputs.iter().map(|b| sha256_hex(b)).collect();
        let mut out: Vec<MutatedInput> = Vec::new();
        let cap = self.config.max_evals;

        let max_bytes = self.config.max_mutated_bytes;
        let mut push_unique =
            |out: &mut Vec<MutatedInput>, kind: MutationKind, mut bytes: Vec<u8>| {
                if out.len() >= cap {
                    return;
                }
                if bytes.len() > max_bytes {
                    bytes.truncate(max_bytes);
                }
                let sha = sha256_hex(&bytes);
                if seen.insert(sha) {
                    out.push(MutatedInput { kind, bytes });
                }
            };

        // 1. Boundary empty input (`0`).
        push_unique(&mut out, MutationKind::BoundaryEmpty, Vec::new());
        push_unique(&mut out, MutationKind::BoundaryEmpty, b"0\n".to_vec());

        for seed in seed_inputs {
            if out.len() >= cap {
                break;
            }
            let text = String::from_utf8_lossy(seed);
            let lines: Vec<&str> = text.lines().collect();

            // 2. Boundary size 1 (single line / single element).
            if let Some(first) = lines.iter().find(|l| !l.trim().is_empty()) {
                push_unique(
                    &mut out,
                    MutationKind::BoundarySingle,
                    format!("{first}\n").into_bytes(),
                );
            }
            if lines.len() >= 2 && is_single_int_line(lines[0]) {
                push_unique(
                    &mut out,
                    MutationKind::BoundarySingle,
                    format!("1\n{}\n", lines[1]).into_bytes(),
                );
            }

            // 3. Duplicate lines (2x and 4x repetition).
            if !lines.is_empty() {
                push_unique(
                    &mut out,
                    MutationKind::DuplicateLines,
                    build_duplicated_lines(&lines, 2, max_bytes),
                );
                push_unique(
                    &mut out,
                    MutationKind::DuplicateLines,
                    build_duplicated_lines(&lines, 4, max_bytes),
                );
            }

            // 4. Extreme weights (`1`, `1_000_000`, and alternating `1`/`1_000_000`).
            push_unique(
                &mut out,
                MutationKind::ExtremeWeights,
                rewrite_numeric_tokens(&text, |_, _| 1),
            );
            push_unique(
                &mut out,
                MutationKind::ExtremeWeights,
                rewrite_numeric_tokens(&text, |_, _| 1_000_000),
            );
            push_unique(
                &mut out,
                MutationKind::ExtremeWeights,
                rewrite_numeric_tokens(&text, |idx, _| if idx % 2 == 0 { 1 } else { 1_000_000 }),
            );

            // 5. Bit / digit flips on integer tokens.
            push_unique(
                &mut out,
                MutationKind::BitDigitFlip,
                rewrite_numeric_tokens(&text, |idx, val| {
                    let bit = (idx % 12) as u32;
                    let flipped = val ^ (1_i64 << bit);
                    if flipped < 0 && val >= 0 {
                        val.saturating_add(1)
                    } else {
                        flipped
                    }
                }),
            );
            push_unique(
                &mut out,
                MutationKind::BitDigitFlip,
                flip_random_digit(&text, &mut rng),
            );

            // 6. Deterministic reverse and random shuffles.
            if lines.len() >= 2 {
                push_unique(
                    &mut out,
                    MutationKind::LineShuffle,
                    shuffle_lines(&lines, None),
                );
                push_unique(
                    &mut out,
                    MutationKind::LineShuffle,
                    shuffle_lines(&lines, Some(&mut rng)),
                );
            }

            // 7. Boundary max-scale expansion (triggers quadratic/tail complexity blowups).
            if !lines.is_empty() {
                push_unique(
                    &mut out,
                    MutationKind::BoundaryMaxScale,
                    build_duplicated_lines(&lines, 16, max_bytes),
                );
                push_unique(
                    &mut out,
                    MutationKind::BoundaryMaxScale,
                    build_duplicated_lines(&lines, 48, max_bytes),
                );
            }
        }

        out.truncate(cap);
        out
    }

    /// Executes generated mutations against `verifier`, hunting BOTH correctness failures and
    /// complexity tail-regret (`t_cand / t_ref > regret_threshold`) within `< 50` evals.
    pub fn hunt(
        &self,
        verifier: &DualOracleVerifier,
        reference: &CommandTarget,
        candidate: &CommandTarget,
        seed_inputs: &[Vec<u8>],
    ) -> Result<AdversarialHuntReport> {
        let mutations = self.generate_mutations(seed_inputs);
        let mut evals_used = 0usize;
        let mut correctness_failures = 0usize;
        let mut regret_violations = 0usize;
        let mut peak_regret = 0.0_f64;
        let mut worst_correctness_input: Option<Vec<u8>> = None;
        let mut worst_correctness_verdict: Option<CegisVerdict> = None;
        let mut worst_regret_entry: Option<CounterexampleEntry> = None;
        let mut triggered_set: BTreeSet<MutationKind> = BTreeSet::new();

        for mut_in in mutations {
            if evals_used >= self.config.max_evals {
                break;
            }
            evals_used += 1;
            let report = verifier.verify(reference, candidate, &mut_in.bytes)?;
            let ref_ms = report.seed_wall_ms.max(0.5);
            let wall_ratio =
                if report.candidate_wall_ms.is_finite() && report.candidate_wall_ms > 0.0 {
                    report.candidate_wall_ms / ref_ms
                } else {
                    0.0
                };
            let eff_regret = report.complexity_regret.max(wall_ratio);
            if eff_regret.is_finite() && eff_regret > peak_regret {
                peak_regret = eff_regret;
            }

            if report.is_counterexample() {
                correctness_failures += 1;
                triggered_set.insert(mut_in.kind);
                let replace = worst_correctness_input
                    .as_ref()
                    .is_none_or(|prev| mut_in.bytes.len() < prev.len());
                if replace {
                    worst_correctness_input = Some(mut_in.bytes.clone());
                    worst_correctness_verdict = Some(report.verdict.clone());
                }
            } else if report.is_verified()
                && report.candidate_wall_ms >= self.config.min_regret_wall_ms
                && eff_regret > self.config.regret_threshold
            {
                regret_violations += 1;
                triggered_set.insert(mut_in.kind);
                let replace = worst_regret_entry
                    .as_ref()
                    .is_none_or(|prev| eff_regret > prev.complexity_regret);
                if replace {
                    let sha = sha256_hex(&mut_in.bytes);
                    let len = mut_in.bytes.len();
                    worst_regret_entry = Some(CounterexampleEntry {
                        input_sha256: sha,
                        input_bytes: mut_in.bytes,
                        expected_seed_stdout: report.seed_stdout,
                        verdict_kind: "complexity_regret".to_owned(),
                        complexity_regret: eff_regret,
                        original_len: len,
                        shrunk_len: len,
                    });
                }
            }
        }

        Ok(AdversarialHuntReport {
            evals_used,
            correctness_failures,
            regret_violations,
            peak_regret,
            worst_correctness_input,
            worst_correctness_verdict,
            worst_regret_entry,
            triggered_strategies: triggered_set.into_iter().collect(),
        })
    }
}

fn is_single_int_line(line: &str) -> bool {
    let t = line.trim();
    !t.is_empty() && t.parse::<usize>().is_ok()
}

fn build_duplicated_lines(lines: &[&str], factor: usize, max_bytes: usize) -> Vec<u8> {
    let has_count_hdr = lines.len() >= 2
        && is_single_int_line(lines[0])
        && lines[0].trim().parse::<usize>().ok() == Some(lines.len() - 1);
    let body = if has_count_hdr { &lines[1..] } else { lines };
    let mut repeated: Vec<&str> = Vec::with_capacity(body.len().saturating_mul(factor));
    let mut est_bytes = 16usize;
    'outer: for _ in 0..factor {
        for &l in body {
            if est_bytes + l.len() + 1 > max_bytes {
                break 'outer;
            }
            repeated.push(l);
            est_bytes += l.len() + 1;
        }
    }
    let mut out = String::with_capacity(est_bytes);
    if has_count_hdr {
        out.push_str(&format!("{}\n", repeated.len()));
    }
    for l in repeated {
        out.push_str(l);
        out.push('\n');
    }
    out.into_bytes()
}

fn rewrite_numeric_tokens<F>(text: &str, mut map_val: F) -> Vec<u8>
where
    F: FnMut(usize, i64) -> i64,
{
    let mut out = String::with_capacity(text.len() + 32);
    let mut idx = 0usize;
    let lines: Vec<&str> = text.lines().collect();
    let skip_first_header = lines.len() >= 2
        && is_single_int_line(lines[0])
        && lines[0].trim().parse::<usize>().ok() == Some(lines.len() - 1);

    for (line_i, line) in lines.iter().enumerate() {
        if line_i == 0 && skip_first_header {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        let bytes = line.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            if bytes[pos].is_ascii_digit()
                || (bytes[pos] == b'-'
                    && bytes.get(pos + 1).is_some_and(u8::is_ascii_digit)
                    && (pos == 0 || bytes[pos - 1].is_ascii_whitespace()))
            {
                let start = pos;
                if bytes[pos] == b'-' {
                    pos += 1;
                }
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                let tok = &line[start..pos];
                if let Ok(v) = tok.parse::<i64>() {
                    let mapped = map_val(idx, v);
                    idx += 1;
                    out.push_str(&mapped.to_string());
                } else {
                    out.push_str(tok);
                }
            } else {
                let ch = line[pos..].chars().next().unwrap_or(' ');
                out.push(ch);
                pos += ch.len_utf8();
            }
        }
        out.push('\n');
    }
    out.into_bytes()
}

fn flip_random_digit(text: &str, rng: &mut ChaCha8Rng) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    let digit_positions: Vec<usize> = bytes
        .iter()
        .enumerate()
        .filter_map(|(i, b)| b.is_ascii_digit().then_some(i))
        .collect();
    if digit_positions.is_empty() {
        if let Some(first) = bytes.first_mut() {
            *first ^= 0x01;
        }
        return bytes;
    }
    let flips = digit_positions.len().min(3);
    for _ in 0..flips {
        let pos = digit_positions[rng.random_range(0..digit_positions.len())];
        let cur = bytes[pos] - b'0';
        let next = (cur + rng.random_range(1..=9)) % 10;
        bytes[pos] = b'0' + next;
    }
    bytes
}

fn shuffle_lines(lines: &[&str], rng: Option<&mut ChaCha8Rng>) -> Vec<u8> {
    let has_count_hdr = lines.len() >= 2
        && is_single_int_line(lines[0])
        && lines[0].trim().parse::<usize>().ok() == Some(lines.len() - 1);
    let mut body: Vec<&str> = if has_count_hdr {
        lines[1..].to_vec()
    } else {
        lines.to_vec()
    };
    match rng {
        Some(r) => body.shuffle(r),
        None => body.reverse(),
    }
    let mut out = String::new();
    if has_count_hdr {
        out.push_str(lines[0]);
        out.push('\n');
    }
    for l in body {
        out.push_str(l);
        out.push('\n');
    }
    out.into_bytes()
}
