//! Structured PreGate diagnostics, soft-vs-hard separation, parent bytecode audit caching,
//! and Python source collection helpers.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use similar::TextDiff;

use crate::code::novelty::is_literal_only_diff;
use crate::model::{CandidateId, PreGateVerdict, Program, Proposal};

use super::bytecode_audit::{BytecodeAuditReport, audit_python_sources};

const MAX_PARENT_BYTECODE_CACHE_ENTRIES: usize = 256;
const PROXY_MIRAGE_RECENT_WINDOW: usize = 10;

/// SQLite `bandit_states` key storing persisted [`ProxyMirageState`] across restarts.
pub const PROXY_MIRAGE_STATE_KEY: &str = "proxy_mirage_state";
/// SQLite `bandit_states` key storing persisted per-gate diagnostic counters across restarts.
pub const GATE_COUNTS_STATE_KEY: &str = "gate_attribution_counts";

/// Aggregated per-gate diagnostic counters tracked across commits and pre-gate rejections.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GateCountSummary {
    pub hard_rejects: u64,
    pub defers: u64,
    pub warnings: u64,
}

impl GateCountSummary {
    /// Increments the counter bucket matching `severity`.
    pub fn record(&mut self, severity: GateSeverity) {
        match severity {
            GateSeverity::HardReject => self.hard_rejects = self.hard_rejects.saturating_add(1),
            GateSeverity::Defer => self.defers = self.defers.saturating_add(1),
            GateSeverity::Warning => self.warnings = self.warnings.saturating_add(1),
        }
    }

    /// Total diagnostics observed for this gate across all severity tiers.
    #[must_use]
    pub const fn total(self) -> u64 {
        self.hard_rejects
            .saturating_add(self.defers)
            .saturating_add(self.warnings)
    }
}

/// Accumulates structured diagnostics into a per-gate [`GateCountSummary`] map.
pub fn accumulate_gate_counts(
    counts: &mut BTreeMap<String, GateCountSummary>,
    diagnostics: &[GateDiagnosticEntry],
) {
    for diag in diagnostics {
        counts
            .entry(diag.gate.clone())
            .or_default()
            .record(diag.severity);
    }
}

/// Measured runtime speedup of the current champion relative to the seed baseline.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeedupVsSeed {
    pub speedup: f64,
    pub seed_ms: f64,
    pub best_ms: f64,
}

/// SkyDiscover-inspired Proxy Mirage Guard tracking whether proxy/fast-tier wins
/// systematically regress under confirm/full-tier paired ABBA verification.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProxyMirageState {
    pub mirage_events: u64,
    pub consecutive_mirages: u64,
    pub total_proxy_wins_confirmed: u64,
    /// Bounded sliding window of recent confirm outcomes (`true` = confirm regressed after proxy win).
    pub recent_outcomes: VecDeque<bool>,
    pub mirage_detected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_mirage_candidate_id: Option<String>,
}

impl ProxyMirageState {
    /// Returns the count of mirage regressions within `recent_outcomes`.
    #[must_use]
    pub fn recent_mirage_count(&self) -> usize {
        self.recent_outcomes.iter().filter(|&&m| m).count()
    }

    /// Recomputes `mirage_detected` from consecutive streak (`>= 2`) or recent rate (`>= 40%`, `n >= 3`).
    #[must_use]
    pub fn compute_detected(&self) -> bool {
        if self.consecutive_mirages >= 2 {
            return true;
        }
        let n = self.recent_outcomes.len();
        n >= 3 && self.recent_mirage_count().saturating_mul(5) >= n.saturating_mul(2)
    }

    /// Records a confirm/full-tier paired verification outcome for a candidate whose proxy/fast
    /// evaluation showed an improvement. Returns `true` when proxy mirage is currently detected.
    pub fn record_confirm_outcome(
        &mut self,
        candidate_id: CandidateId,
        proxy_improved: bool,
        confirm_regressed: bool,
    ) -> bool {
        if !proxy_improved {
            return self.mirage_detected;
        }
        self.total_proxy_wins_confirmed = self.total_proxy_wins_confirmed.saturating_add(1);
        if confirm_regressed {
            self.mirage_events = self.mirage_events.saturating_add(1);
            self.consecutive_mirages = self.consecutive_mirages.saturating_add(1);
            self.last_mirage_candidate_id = Some(candidate_id.to_string());
        } else {
            self.consecutive_mirages = 0;
        }
        self.recent_outcomes.push_back(confirm_regressed);
        while self.recent_outcomes.len() > PROXY_MIRAGE_RECENT_WINDOW {
            self.recent_outcomes.pop_front();
        }
        self.mirage_detected = self.compute_detected();
        self.mirage_detected
    }

    /// Emits a structured warning diagnostic when proxy mirage has been detected.
    #[must_use]
    pub fn to_diagnostic(&self) -> Option<GateDiagnosticEntry> {
        if !self.mirage_detected {
            return None;
        }
        let n = self.recent_outcomes.len();
        let recent_m = self.recent_mirage_count();
        let pct = if n > 0 {
            (recent_m as f64 / n as f64) * 100.0
        } else {
            0.0
        };
        Some(GateDiagnosticEntry {
            gate: "proxy_mirage".to_owned(),
            severity: GateSeverity::Warning,
            metric: "confirm_regression_after_proxy_win".to_owned(),
            observed: format!(
                "mirage_events={}, consecutive={}, recent_rate={pct:.0}% ({recent_m}/{n})",
                self.mirage_events, self.consecutive_mirages
            ),
            threshold: "consecutive < 2 and recent_rate < 40% (n >= 3)".to_owned(),
            parent_baseline: self.last_mirage_candidate_id.clone(),
            remediation_hint: "proxy/fast tier is misranking candidates relative to confirm/full paired ABBA; tighten proxy fidelity or run direct full-tier ABBA verification".to_owned(),
            config_key: "evaluator.cascade_evaluation".to_owned(),
            required_delta_to_pass: None,
        })
    }
}

/// Severity level for a structured PreGate or evaluation-gate diagnostic entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateSeverity {
    /// Blocking gate failure that prevents candidate evaluation or promotion.
    HardReject,
    /// Non-blocking deferral requiring additional evidence or a higher evaluation tier.
    Defer,
    /// Soft advisory finding that permits evaluation while documenting actionable remediation.
    Warning,
}

impl GateSeverity {
    /// Returns the canonical snake_case severity label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HardReject => "hard_reject",
            Self::Defer => "defer",
            Self::Warning => "warning",
        }
    }
}

/// Machine-readable diagnostic emitted for every PreGate rejection, deferral, or soft warning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateDiagnosticEntry {
    /// Gate subsystem identifier (e.g., `"bytecode"`, `"novelty"`, `"concept_discovery"`, `"compliance"`).
    pub gate: String,
    /// Severity tier distinguishing blocking rejections from soft warnings.
    pub severity: GateSeverity,
    /// Specific metric or check name that triggered the finding.
    pub metric: String,
    /// Observed value formatted for human and machine attribution.
    pub observed: String,
    /// Active threshold or rule boundary that was compared against `observed`.
    pub threshold: String,
    /// Optional parent or incumbent baseline value when parent-relative gating applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_baseline: Option<String>,
    /// Concrete remediation guidance explaining how to resolve or tune the finding.
    pub remediation_hint: String,
    /// Exact TOML/MCP configuration key controlling this gate (e.g. `"metrology.enforce_bytecode_quotas"`).
    pub config_key: String,
    /// Quantitative margin shortfall needed to satisfy this gate, when measurable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_delta_to_pass: Option<f64>,
}

impl GateDiagnosticEntry {
    /// Formats a concise single-line summary containing observed, threshold, parent baseline,
    /// remediation hint, and exact config key.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let parent_part = self
            .parent_baseline
            .as_deref()
            .map_or_else(String::new, |p| format!(", parent={p}"));
        let delta_part = self
            .required_delta_to_pass
            .filter(|d| d.is_finite())
            .map_or_else(String::new, |d| format!(", need_delta={d:.4}"));
        format!(
            "[{}|{}] {}={} (threshold={}{}{}): {} [config: {}]",
            self.gate,
            self.severity.as_str(),
            self.metric,
            self.observed,
            self.threshold,
            parent_part,
            delta_part,
            self.remediation_hint,
            self.config_key
        )
    }
}

/// Complete structured PreGate output preserving [`PreGateVerdict`] compatibility while surfacing
/// soft warnings, structured [`GateDiagnosticEntry`] items, and measured-gain requirements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreGateReport {
    /// Legacy verdict enum (`Pass`, `Warn { warnings }`, or `Reject { reasons }`).
    pub verdict: PreGateVerdict,
    /// Non-blocking soft warning messages emitted during pre-gate inspection.
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Structured attribution records for every rejection, deferral, and warning.
    #[serde(default)]
    pub diagnostics: Vec<GateDiagnosticEntry>,
    /// Set to `true` when hot-loop local pressure entered the measured-gain band above parent.
    #[serde(default)]
    pub require_measured_gain: bool,
    /// Continuous signed physical margins emitted for soft PreGate constraints.
    #[serde(default)]
    pub soft_margins: Vec<crate::eval::SignedMargin>,
}

impl PreGateReport {
    /// Builds a [`PreGateReport`] from accumulated hard reasons, soft warnings, and diagnostics.
    #[must_use]
    pub fn from_parts(
        reasons: Vec<String>,
        warnings: Vec<String>,
        diagnostics: Vec<GateDiagnosticEntry>,
        require_measured_gain: bool,
    ) -> Self {
        Self::from_parts_with_margins(
            reasons,
            warnings,
            diagnostics,
            require_measured_gain,
            Vec::new(),
        )
    }

    /// Builds a [`PreGateReport`] preserving signed physical soft-constraint margins.
    #[must_use]
    pub fn from_parts_with_margins(
        reasons: Vec<String>,
        warnings: Vec<String>,
        diagnostics: Vec<GateDiagnosticEntry>,
        require_measured_gain: bool,
        soft_margins: Vec<crate::eval::SignedMargin>,
    ) -> Self {
        let verdict = if !reasons.is_empty() {
            PreGateVerdict::Reject { reasons }
        } else if !warnings.is_empty() {
            PreGateVerdict::Warn {
                warnings: warnings.clone(),
            }
        } else {
            PreGateVerdict::Pass
        };
        Self {
            verdict,
            warnings,
            diagnostics,
            require_measured_gain,
            soft_margins,
        }
    }

    /// Returns `true` when no hard rejection blocked the candidate (both `Pass` and `Warn`).
    #[must_use]
    pub fn passed(&self) -> bool {
        !matches!(self.verdict, PreGateVerdict::Reject { .. })
    }

    /// Returns hard rejection reason strings, or an empty slice when the candidate passed/warned.
    #[must_use]
    pub fn hard_rejections(&self) -> &[String] {
        match &self.verdict {
            PreGateVerdict::Reject { reasons } => reasons.as_slice(),
            PreGateVerdict::Pass | PreGateVerdict::Warn { .. } => &[],
        }
    }

    /// Returns all structured diagnostics emitted by a specific `gate` identifier.
    #[must_use]
    pub fn diagnostics_for_gate(&self, gate: &str) -> Vec<&GateDiagnosticEntry> {
        self.diagnostics.iter().filter(|d| d.gate == gate).collect()
    }

    /// Returns all structured diagnostics matching `severity`.
    #[must_use]
    pub fn diagnostics_with_severity(&self, severity: GateSeverity) -> Vec<&GateDiagnosticEntry> {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == severity)
            .collect()
    }
}

impl From<PreGateVerdict> for PreGateReport {
    fn from(verdict: PreGateVerdict) -> Self {
        let warnings = match &verdict {
            PreGateVerdict::Warn { warnings } => warnings.clone(),
            PreGateVerdict::Pass | PreGateVerdict::Reject { .. } => Vec::new(),
        };
        Self {
            verdict,
            warnings,
            diagnostics: Vec::new(),
            require_measured_gain: false,
            soft_margins: Vec::new(),
        }
    }
}

/// Internal accumulator used by `pregate.rs` to keep structured diagnostics synchronized with
/// legacy reason/warning vectors.
#[derive(Debug, Default)]
pub(crate) struct PreGateAccumulator {
    pub(crate) reasons: Vec<String>,
    pub(crate) warnings: Vec<String>,
    pub(crate) diagnostics: Vec<GateDiagnosticEntry>,
    pub(crate) require_measured_gain: bool,
    pub(crate) soft_margins: Vec<crate::eval::SignedMargin>,
}

impl PreGateAccumulator {
    /// Records a hard rejection with its matching structured diagnostic entry.
    pub(crate) fn push_reject(&mut self, reason: String, mut entry: GateDiagnosticEntry) {
        entry.severity = GateSeverity::HardReject;
        self.reasons.push(reason);
        self.diagnostics.push(entry);
    }

    /// Records a non-blocking soft warning with its matching structured diagnostic entry.
    pub(crate) fn push_warn(&mut self, warning: String, mut entry: GateDiagnosticEntry) {
        entry.severity = GateSeverity::Warning;
        self.warnings.push(warning);
        self.diagnostics.push(entry);
    }

    /// Finalizes the accumulated findings into a [`PreGateReport`].
    #[must_use]
    pub(crate) fn finish(self) -> PreGateReport {
        PreGateReport::from_parts_with_margins(
            self.reasons,
            self.warnings,
            self.diagnostics,
            self.require_measured_gain,
            self.soft_margins,
        )
    }
}

/// Collects `.py` files from a candidate [`Proposal`] for bytecode auditing.
#[must_use]
pub(crate) fn collect_python_files_from_proposal(proposal: &Proposal) -> BTreeMap<String, String> {
    let mut py_files = BTreeMap::new();
    for (k, v) in &proposal.candidate_files {
        if k.ends_with(".py") {
            py_files.insert(k.clone(), v.clone());
        }
    }
    if py_files.is_empty()
        && proposal
            .effective_target_file()
            .is_some_and(|f| f.ends_with(".py"))
        && !proposal.proposed_code.is_empty()
    {
        let name = proposal
            .effective_target_file()
            .unwrap_or("main.py")
            .to_owned();
        py_files.insert(name, proposal.proposed_code.clone());
    }
    py_files
}

/// Collects `.py` files from an archived parent [`Program`] for parent-relative bytecode auditing.
#[must_use]
pub(crate) fn collect_python_files_from_program(program: &Program) -> BTreeMap<String, String> {
    let mut py_files = BTreeMap::new();
    for (k, v) in &program.candidate_files {
        if k.ends_with(".py") {
            py_files.insert(k.clone(), v.clone());
        }
    }
    if py_files.is_empty()
        && !program.code.is_empty()
        && (program
            .entrypoint_path
            .as_deref()
            .is_some_and(|f| f.ends_with(".py"))
            || program.language.to_ascii_lowercase().contains("py"))
    {
        let name = program
            .entrypoint_path
            .as_deref()
            .filter(|f| f.ends_with(".py"))
            .unwrap_or("main.py")
            .to_owned();
        py_files.insert(name, program.code.clone());
    }
    py_files
}

type ParentCacheKey = (CandidateId, [u8; 32], String);

#[derive(Default)]
struct ParentBytecodeCache {
    entries: HashMap<ParentCacheKey, BytecodeAuditReport>,
    order: VecDeque<ParentCacheKey>,
}

fn parent_bytecode_cache() -> &'static Mutex<ParentBytecodeCache> {
    static CACHE: OnceLock<Mutex<ParentBytecodeCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ParentBytecodeCache::default()))
}

fn hash_python_files(py_files: &BTreeMap<String, String>) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for (path, content) in py_files {
        hasher.update(path.as_bytes());
        hasher.update([0u8]);
        hasher.update(content.as_bytes());
        hasher.update([0xffu8]);
    }
    hasher.finalize().into()
}

/// Returns a cached [`BytecodeAuditReport`] for `parent_id`, invoking `audit_python_sources`
/// only on cache misses so parent bytecode baselines are never re-audited per child.
#[must_use]
pub(crate) fn cached_parent_bytecode_audit(
    parent_id: CandidateId,
    py_files: &BTreeMap<String, String>,
    python_bin: &str,
    timeout: Duration,
) -> BytecodeAuditReport {
    let key: ParentCacheKey = (
        parent_id,
        hash_python_files(py_files),
        python_bin.to_owned(),
    );
    {
        let guard = parent_bytecode_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.entries.get(&key) {
            return hit.clone();
        }
    }
    let fresh = audit_python_sources(py_files, python_bin, timeout);
    if !fresh.skipped {
        let mut guard = parent_bytecode_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.entries.contains_key(&key) {
            if guard.order.len() >= MAX_PARENT_BYTECODE_CACHE_ENTRIES
                && let Some(oldest) = guard.order.pop_front()
            {
                guard.entries.remove(&oldest);
            }
            guard.order.push_back(key.clone());
            guard.entries.insert(key, fresh.clone());
        }
    }
    fresh
}

/// Returns the number of cached parent bytecode audit entries (diagnostic/test helper).
#[must_use]
pub fn parent_bytecode_cache_len() -> usize {
    parent_bytecode_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entries
        .len()
}

/// Counts total changed lines and baseline lines across single-file or multi-file proposals,
/// falling back to the entrypoint source when only one side populates `candidate_files`.
#[must_use]
pub(crate) fn measure_proposal_diff_lines(parent: &Program, proposal: &Proposal) -> (usize, usize) {
    let diff_pair = |a: &str, b: &str| -> (usize, usize) {
        let mut changed = 0usize;
        for ch in TextDiff::from_lines(a, b).iter_all_changes() {
            if !matches!(ch.tag(), similar::ChangeTag::Equal) {
                changed += 1;
            }
        }
        (changed, a.lines().count())
    };
    if !parent.candidate_files.is_empty() || !proposal.candidate_files.is_empty() {
        let mut keys = std::collections::BTreeSet::new();
        keys.extend(parent.candidate_files.keys().cloned());
        keys.extend(proposal.candidate_files.keys().cloned());
        let fallback_parent_ep = parent
            .candidate_files
            .is_empty()
            .then(|| {
                parent
                    .entrypoint_path
                    .as_deref()
                    .or(proposal.entrypoint_path.as_deref())
            })
            .flatten();
        let fallback_prop_ep = proposal
            .candidate_files
            .is_empty()
            .then(|| {
                proposal
                    .entrypoint_path
                    .as_deref()
                    .or(parent.entrypoint_path.as_deref())
            })
            .flatten();
        let (mut total_changed, mut total_base) = (0usize, 0usize);
        for key in keys {
            let a = parent
                .candidate_files
                .get(&key)
                .map(String::as_str)
                .or_else(|| {
                    (fallback_parent_ep == Some(key.as_str())).then_some(parent.code.as_str())
                })
                .unwrap_or("");
            let b = proposal
                .candidate_files
                .get(&key)
                .map(String::as_str)
                .or_else(|| {
                    (fallback_prop_ep == Some(key.as_str()))
                        .then_some(proposal.proposed_code.as_str())
                })
                .unwrap_or("");
            let (c, bl) = diff_pair(a, b);
            total_changed += c;
            total_base += bl;
        }
        (total_changed, total_base)
    } else {
        diff_pair(&parent.code, &proposal.proposed_code)
    }
}

/// Returns `true` when `proposal` differs from `parent` only by comments/whitespace/literals.
#[must_use]
pub(crate) fn proposal_is_literal_only(parent: &Program, proposal: &Proposal) -> bool {
    if !parent.candidate_files.is_empty() && !proposal.candidate_files.is_empty() {
        if parent.candidate_files.len() != proposal.candidate_files.len() {
            return false;
        }
        for (path, child_src) in &proposal.candidate_files {
            let Some(parent_src) = parent.candidate_files.get(path) else {
                return false;
            };
            if parent_src != child_src
                && !is_literal_only_diff(parent_src, child_src, &parent.language)
            {
                return false;
            }
        }
        true
    } else {
        !proposal.proposed_code.is_empty()
            && is_literal_only_diff(&parent.code, &proposal.proposed_code, &parent.language)
    }
}

/// Returns `true` when archived `child` differs from `parent` only by comments/whitespace/literals.
#[must_use]
pub(crate) fn programs_differ_only_by_literals(parent: &Program, child: &Program) -> bool {
    if !parent.candidate_files.is_empty() && !child.candidate_files.is_empty() {
        if parent.candidate_files.len() != child.candidate_files.len() {
            return false;
        }
        for (path, child_src) in &child.candidate_files {
            let Some(parent_src) = parent.candidate_files.get(path) else {
                return false;
            };
            if parent_src != child_src
                && !is_literal_only_diff(parent_src, child_src, &parent.language)
            {
                return false;
            }
        }
        true
    } else {
        !child.code.is_empty() && is_literal_only_diff(&parent.code, &child.code, &parent.language)
    }
}

/// Returns a canonical token skeleton `(skeleton, token_count)` with comments and standalone
/// Python docstrings stripped and non-keyword identifiers mapped to `$id0`, `$id1`, ... in
/// first-appearance order while keeping value literals and operators verbatim.
#[must_use]
pub(crate) fn alpha_normalize_skeleton_with_count(src: &str, language: &str) -> (String, usize) {
    let lower_lang = language.to_ascii_lowercase();
    let is_python_like = lower_lang.contains("py")
        || lower_lang.contains("sh")
        || lower_lang.contains("toml")
        || lower_lang.contains("yaml");
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut tokens: Vec<String> = Vec::new();
    let mut ident_map: HashMap<String, usize> = HashMap::new();
    let mut next_id = 0usize;
    let mut at_stmt_start = true;
    let mut delim_depth = 0usize;
    let mut saw_suite_header_kw = false;
    let mut last_non_ws_was_backslash = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            if is_python_like && b == b'\n' && delim_depth == 0 && !last_non_ws_was_backslash {
                at_stmt_start = true;
                saw_suite_header_kw = false;
            }
            if b == b'\n' {
                last_non_ws_was_backslash = false;
            }
            i += 1;
            continue;
        }
        if is_python_like && b == b'#' {
            last_non_ws_was_backslash = false;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if !is_python_like && b == b'/' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'/' {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if bytes[i + 1] == b'*' {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
                continue;
            }
        }
        if b == b'"' || b == b'\'' {
            let start = i;
            let quote = b;
            let triple = is_python_like
                && i + 2 < bytes.len()
                && bytes[i + 1] == quote
                && bytes[i + 2] == quote;
            if triple {
                i += 3;
                while i + 2 < bytes.len()
                    && !(bytes[i] == quote && bytes[i + 1] == quote && bytes[i + 2] == quote)
                {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                    } else {
                        i += 1;
                    }
                }
                i = (i + 3).min(bytes.len());
            } else {
                i += 1;
                while i < bytes.len() && bytes[i] != quote && bytes[i] != b'\n' {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                    } else {
                        i += 1;
                    }
                }
                if i < bytes.len() && bytes[i] == quote {
                    i += 1;
                }
            }
            let is_standalone_docstring = is_python_like && at_stmt_start && {
                let mut j = i;
                while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\r') {
                    j += 1;
                }
                j == bytes.len() || matches!(bytes[j], b'\n' | b'#' | b';')
            };
            last_non_ws_was_backslash = false;
            if !is_standalone_docstring {
                tokens.push(String::from_utf8_lossy(&bytes[start..i]).into_owned());
                at_stmt_start = false;
            }
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
            {
                i += 1;
            }
            tokens.push(String::from_utf8_lossy(&bytes[start..i]).into_owned());
            at_stmt_start = false;
            last_non_ws_was_backslash = false;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = String::from_utf8_lossy(&bytes[start..i]);
            if is_python_like && delim_depth == 0 && is_python_suite_header_keyword(word.as_ref()) {
                saw_suite_header_kw = true;
            }
            if is_reserved_keyword(word.as_ref(), is_python_like) {
                tokens.push(word.into_owned());
            } else {
                let id = *ident_map.entry(word.into_owned()).or_insert_with(|| {
                    let cur = next_id;
                    next_id += 1;
                    cur
                });
                tokens.push(format!("$id{id}"));
            }
            at_stmt_start = false;
            last_non_ws_was_backslash = false;
            continue;
        }
        let ch = src[i..].chars().next().unwrap_or(' ');
        match ch {
            '(' | '[' | '{' => {
                delim_depth += 1;
                at_stmt_start = false;
            }
            ')' | ']' | '}' => {
                delim_depth = delim_depth.saturating_sub(1);
                at_stmt_start = false;
            }
            ';' if is_python_like && delim_depth == 0 => {
                at_stmt_start = true;
                saw_suite_header_kw = false;
            }
            ':' if is_python_like && delim_depth == 0 && saw_suite_header_kw => {
                at_stmt_start = true;
                saw_suite_header_kw = false;
            }
            _ => {
                at_stmt_start = false;
            }
        }
        last_non_ws_was_backslash = is_python_like && ch == '\\';
        tokens.push(ch.to_string());
        i += ch.len_utf8();
    }
    let count = tokens.len();
    (tokens.join(" "), count)
}

fn is_python_suite_header_keyword(word: &str) -> bool {
    matches!(
        word,
        "async"
            | "case"
            | "class"
            | "def"
            | "elif"
            | "else"
            | "except"
            | "finally"
            | "for"
            | "if"
            | "match"
            | "try"
            | "while"
            | "with"
    )
}

fn is_reserved_keyword(word: &str, is_python_like: bool) -> bool {
    if is_python_like {
        matches!(
            word,
            "False"
                | "None"
                | "True"
                | "and"
                | "as"
                | "assert"
                | "async"
                | "await"
                | "break"
                | "class"
                | "continue"
                | "def"
                | "del"
                | "elif"
                | "else"
                | "except"
                | "finally"
                | "for"
                | "from"
                | "global"
                | "if"
                | "import"
                | "in"
                | "is"
                | "lambda"
                | "nonlocal"
                | "not"
                | "or"
                | "pass"
                | "raise"
                | "return"
                | "try"
                | "while"
                | "with"
                | "yield"
                | "match"
                | "case"
        )
    } else {
        matches!(
            word,
            "as" | "async"
                | "await"
                | "break"
                | "const"
                | "continue"
                | "crate"
                | "else"
                | "enum"
                | "extern"
                | "false"
                | "fn"
                | "for"
                | "if"
                | "impl"
                | "in"
                | "let"
                | "loop"
                | "match"
                | "mod"
                | "move"
                | "mut"
                | "pub"
                | "ref"
                | "return"
                | "self"
                | "Self"
                | "static"
                | "struct"
                | "super"
                | "trait"
                | "true"
                | "type"
                | "unsafe"
                | "use"
                | "where"
                | "while"
                | "var"
                | "function"
                | "class"
                | "switch"
                | "case"
                | "default"
                | "do"
                | "void"
                | "int"
                | "long"
                | "double"
                | "float"
                | "bool"
        )
    }
}
