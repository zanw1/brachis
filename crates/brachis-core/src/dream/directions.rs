//! 9-state [`DirectionCatalog`], 4 branch origins, outcome classification, saturation detection,
//! recoverable-failure repair queue, and structured mechanism-proposal validation.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};

/// Schema version tag stored on serialized direction catalogs.
pub const CATALOG_SCHEMA_VERSION: u32 = 1;

/// Nine lifecycle states for an algorithmic optimization direction (ported from Dream-RSI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DirectionStatus {
    Unexplored,
    Underexplored,
    Promising,
    PromisingButFragile,
    PromisingButUnderexplored,
    WellExplored,
    Saturated,
    FailedButRecoverable,
    Unpromising,
}

impl DirectionStatus {
    /// Returns the canonical snake_case identifier for this direction state.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unexplored => "unexplored",
            Self::Underexplored => "underexplored",
            Self::Promising => "promising",
            Self::PromisingButFragile => "promising_but_fragile",
            Self::PromisingButUnderexplored => "promising_but_underexplored",
            Self::WellExplored => "well_explored",
            Self::Saturated => "saturated",
            Self::FailedButRecoverable => "failed_but_recoverable",
            Self::Unpromising => "unpromising",
        }
    }

    /// Returns `true` when this direction should not receive additional isolated refinement branches.
    #[must_use]
    pub const fn is_exhausted(self) -> bool {
        matches!(self, Self::Saturated | Self::Unpromising)
    }
}

/// Origin category for opening a new exploration branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchOrigin {
    #[default]
    New,
    Underexplored,
    Combination,
    Repair,
}

impl BranchOrigin {
    /// Returns the canonical snake_case identifier for this origin.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Underexplored => "underexplored",
            Self::Combination => "combination",
            Self::Repair => "repair",
        }
    }
}

/// Outcome taxonomy separating conceptual dead-ends, untuned implementations,
/// micro-architecture/compile-tax regressions, static pre-gate rejections, and bugs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeClass {
    Success,
    ConceptualFailure,
    UntunedImplementation,
    MicroArchBottleneck,
    CompileTaxRegression,
    ImplementationFailure,
    CompileFailure,
    RuntimeFailure,
    PreGateRejected,
    #[default]
    Unknown,
}

impl OutcomeClass {
    /// Returns `true` when the failure is likely fixable via a [`BranchOrigin::Repair`] branch.
    #[must_use]
    pub const fn is_recoverable(self) -> bool {
        matches!(
            self,
            Self::ImplementationFailure
                | Self::CompileFailure
                | Self::RuntimeFailure
                | Self::UntunedImplementation
                | Self::MicroArchBottleneck
                | Self::CompileTaxRegression
        )
    }

    /// Classifies an evaluation outcome with optional compile-tax and bytecode bottleneck signals.
    #[must_use]
    pub fn classify_with_diagnostics(
        passed: bool,
        error_message: Option<&str>,
        improved: bool,
        compile_tax_regressed: bool,
        bytecode_bottleneck: bool,
        rel_gap_to_parent: Option<f64>,
    ) -> Self {
        if passed && !improved {
            if compile_tax_regressed {
                return Self::CompileTaxRegression;
            }
            if bytecode_bottleneck {
                return Self::MicroArchBottleneck;
            }
            if rel_gap_to_parent.is_some_and(|g| g >= -0.15) {
                return Self::UntunedImplementation;
            }
            return Self::ConceptualFailure;
        }
        Self::classify(passed, error_message, improved)
    }

    /// Classifies an evaluation failure from status, score, and error text.
    #[must_use]
    pub fn classify(passed: bool, error_message: Option<&str>, improved: bool) -> Self {
        if passed {
            return if improved {
                Self::Success
            } else {
                Self::ConceptualFailure
            };
        }
        let msg = error_message.unwrap_or("").to_ascii_lowercase();
        if msg.contains("syntaxerror")
            || msg.contains("indentationerror")
            || msg.contains("importerror")
            || msg.contains("modulenotfounderror")
            || msg.contains("compile")
            || msg.contains("cannot find value")
            || msg.contains("type mismatch")
        {
            Self::CompileFailure
        } else if msg.contains("nameerror")
            || msg.contains("attributeerror")
            || msg.contains("typeerror")
            || msg.contains("indexerror")
            || msg.contains("keyerror")
            || msg.contains("zerodivisionerror")
            || msg.contains("assertionerror")
            || msg.contains("valueerror")
            || msg.contains("traceback")
            || msg.contains("panic")
        {
            Self::ImplementationFailure
        } else if msg.contains("timeout")
            || msg.contains("timed out")
            || msg.contains("memory")
            || msg.contains("oom")
            || msg.contains("segfault")
            || msg.contains("runtime")
        {
            Self::RuntimeFailure
        } else if msg.is_empty() {
            Self::Unknown
        } else {
            Self::ImplementationFailure
        }
    }
}

/// Structured attempt record extracted from one candidate evaluation for catalog updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectionAttempt {
    pub attempt_id: String,
    pub direction_id: String,
    pub mechanism: String,
    pub branch: usize,
    pub step: usize,
    pub outcome_class: OutcomeClass,
    pub score: Option<f64>,
    pub improved_over_parent: bool,
    pub improved_over_best: bool,
    #[serde(default)]
    pub evidence: String,
}

/// Aggregated statistics and lifecycle status for one optimization direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectionRecord {
    pub id: String,
    pub title: String,
    pub description: String,
    pub status: DirectionStatus,
    #[serde(default)]
    pub target_bottleneck: String,
    pub branches_opened: usize,
    pub total_attempts: usize,
    pub valid_attempts: usize,
    pub improvements: usize,
    pub recoverable_failures: usize,
    pub conceptual_failures: usize,
    pub stall_streak: usize,
    pub best_score: Option<f64>,
    pub last_score: Option<f64>,
    #[serde(default)]
    pub evidence_attempts: Vec<String>,
    #[serde(default)]
    pub repair_queue: Vec<String>,
}

/// Ranked candidate branch directive emitted by [`DirectionCatalog`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectionCandidate {
    pub id: String,
    pub title: String,
    pub instruction: String,
    pub priority: f64,
    pub reason: String,
    pub origin: BranchOrigin,
    #[serde(default)]
    pub target_bottleneck: String,
    #[serde(default)]
    pub related_direction_ids: Vec<String>,
    #[serde(default)]
    pub avoid_repeating: Vec<String>,
}

/// Structured mechanism proposal validated before opening a new architectural branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MechanismProposal {
    pub direction_id: String,
    pub title: String,
    pub hypothesis: String,
    pub target_bottleneck: String,
    pub origin: BranchOrigin,
    #[serde(default)]
    pub combine_with: Vec<String>,
}

/// Saturation thresholds governing [`DirectionCatalog`] state transitions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CatalogThresholds {
    /// Consecutive non-improving attempts before a direction is declared [`DirectionStatus::Saturated`].
    pub saturation_stall_streak: usize,
    /// Minimum relative gain counted as meaningful improvement within a direction.
    pub min_relative_gain: f64,
    /// Attempt count below which a promising direction stays [`DirectionStatus::PromisingButUnderexplored`].
    pub underexplored_attempts: usize,
}

impl Default for CatalogThresholds {
    fn default() -> Self {
        Self {
            saturation_stall_streak: 3,
            min_relative_gain: 0.005,
            underexplored_attempts: 2,
        }
    }
}

/// Catalog of explored directions, repair queues, and next-branch recommendations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectionCatalog {
    schema_version: u32,
    task: String,
    thresholds: CatalogThresholds,
    #[serde(default)]
    baseline_score: Option<f64>,
    directions: BTreeMap<String, DirectionRecord>,
    #[serde(default)]
    branch_assignments: BTreeMap<usize, String>,
}

impl Default for DirectionCatalog {
    fn default() -> Self {
        Self::new("default")
    }
}

impl DirectionCatalog {
    /// Creates an empty direction catalog for `task`.
    #[must_use]
    pub fn new(task: impl Into<String>) -> Self {
        Self {
            schema_version: CATALOG_SCHEMA_VERSION,
            task: task.into(),
            thresholds: CatalogThresholds::default(),
            baseline_score: None,
            directions: BTreeMap::new(),
            branch_assignments: BTreeMap::new(),
        }
    }

    /// Returns the schema version of this catalog.
    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Returns the task label associated with this catalog.
    #[must_use]
    pub fn task(&self) -> &str {
        &self.task
    }

    /// Returns the saturation/underexploration thresholds.
    #[must_use]
    pub const fn thresholds(&self) -> CatalogThresholds {
        self.thresholds
    }

    /// Returns the recorded baseline score, if set.
    #[must_use]
    pub const fn baseline_score(&self) -> Option<f64> {
        self.baseline_score
    }

    /// Returns all tracked direction records keyed by normalized direction ID.
    #[must_use]
    pub fn directions(&self) -> &BTreeMap<String, DirectionRecord> {
        &self.directions
    }

    /// Looks up a direction record by ID (normalizing automatically).
    #[must_use]
    pub fn direction(&self, id: &str) -> Option<&DirectionRecord> {
        let key = normalize_direction_id(id);
        self.directions.get(&key)
    }

    /// Returns branch-to-direction assignments.
    #[must_use]
    pub fn branch_assignments(&self) -> &BTreeMap<usize, String> {
        &self.branch_assignments
    }

    /// Sets the run baseline score used to evaluate whether a direction's first attempt improved.
    pub fn set_baseline_score(&mut self, baseline: f64) {
        if baseline.is_finite() {
            self.baseline_score = Some(baseline);
        }
    }

    /// Registers an unexplored direction if not already tracked.
    pub fn register_direction(
        &mut self,
        id: impl Into<String>,
        title: impl Into<String>,
        description: impl Into<String>,
        target_bottleneck: impl Into<String>,
    ) {
        let key = normalize_direction_id(&id.into());
        self.directions
            .entry(key.clone())
            .or_insert_with(|| DirectionRecord {
                id: key,
                title: title.into(),
                description: description.into(),
                status: DirectionStatus::Unexplored,
                target_bottleneck: target_bottleneck.into(),
                branches_opened: 0,
                total_attempts: 0,
                valid_attempts: 0,
                improvements: 0,
                recoverable_failures: 0,
                conceptual_failures: 0,
                stall_streak: 0,
                best_score: None,
                last_score: None,
                evidence_attempts: Vec::new(),
                repair_queue: Vec::new(),
            });
    }

    /// Records an attempt outcome and updates the owning direction's 9-state classification.
    ///
    /// Static [`OutcomeClass::PreGateRejected`] entries never executed an evaluation and are
    /// ignored so they cannot pollute attempt counts, conceptual failures, or stall streaks.
    pub fn record_attempt(&mut self, attempt: &DirectionAttempt) {
        if attempt.outcome_class == OutcomeClass::PreGateRejected {
            return;
        }
        let dir_id = normalize_direction_id(&attempt.direction_id);
        let opened_new_branch = self
            .branch_assignments
            .get(&attempt.branch)
            .map(String::as_str)
            != Some(dir_id.as_str());
        self.branch_assignments
            .insert(attempt.branch, dir_id.clone());

        let thresholds = self.thresholds;
        let rec = self
            .directions
            .entry(dir_id.clone())
            .or_insert_with(|| DirectionRecord {
                id: dir_id.clone(),
                title: attempt.mechanism.clone(),
                description: attempt.mechanism.clone(),
                status: DirectionStatus::Unexplored,
                target_bottleneck: String::new(),
                branches_opened: 0,
                total_attempts: 0,
                valid_attempts: 0,
                improvements: 0,
                recoverable_failures: 0,
                conceptual_failures: 0,
                stall_streak: 0,
                best_score: None,
                last_score: None,
                evidence_attempts: Vec::new(),
                repair_queue: Vec::new(),
            });

        if opened_new_branch {
            rec.branches_opened = rec.branches_opened.saturating_add(1);
        }
        rec.total_attempts = rec.total_attempts.saturating_add(1);
        rec.evidence_attempts.push(attempt.attempt_id.clone());

        let is_success = attempt.outcome_class == OutcomeClass::Success;
        let is_valid_eval = matches!(
            attempt.outcome_class,
            OutcomeClass::Success | OutcomeClass::ConceptualFailure
        );
        let score = is_valid_eval
            .then(|| attempt.score.filter(|s| s.is_finite()))
            .flatten();
        let meaningful_dir_gain = match (rec.best_score, score) {
            (None, Some(cur)) => self.baseline_score.is_none_or(|base| {
                cur > base && (cur - base) / base.abs().max(1e-9) >= thresholds.min_relative_gain
            }),
            (Some(prev), Some(cur)) => {
                cur > prev && (cur - prev) / prev.abs().max(1e-9) >= thresholds.min_relative_gain
            }
            _ => false,
        };

        if let Some(s) = score {
            rec.valid_attempts = rec.valid_attempts.saturating_add(1);
            rec.last_score = Some(s);
            if rec.best_score.is_none_or(|b| s > b) {
                rec.best_score = Some(s);
            }
        }

        let improved_direction = is_success
            && (attempt.improved_over_best || meaningful_dir_gain || attempt.improved_over_parent);
        if improved_direction {
            rec.improvements = rec.improvements.saturating_add(1);
            rec.stall_streak = 0;
            rec.repair_queue.clear();
        } else if attempt.outcome_class.is_recoverable() {
            rec.recoverable_failures = rec.recoverable_failures.saturating_add(1);
            rec.stall_streak = rec.stall_streak.saturating_add(1);
            if !attempt.evidence.is_empty() {
                rec.repair_queue.push(attempt.evidence.clone());
            } else {
                rec.repair_queue.push(format!(
                    "recoverable {:?} on {}",
                    attempt.outcome_class, attempt.attempt_id
                ));
            }
        } else {
            if !is_success {
                rec.conceptual_failures = rec.conceptual_failures.saturating_add(1);
            }
            rec.stall_streak = rec.stall_streak.saturating_add(1);
        }

        rec.status = classify_direction(rec, thresholds);
    }

    /// Returns `true` if `direction_id` has reached [`DirectionStatus::Saturated`].
    #[must_use]
    pub fn is_saturated(&self, direction_id: &str) -> bool {
        let key = normalize_direction_id(direction_id);
        self.directions
            .get(&key)
            .is_some_and(|d| d.status == DirectionStatus::Saturated)
    }

    /// Recommends the next [`BranchOrigin`] and ranked [`DirectionCandidate`] list.
    ///
    /// When the active direction is [`DirectionStatus::Saturated`], forces a switch to
    /// [`BranchOrigin::Combination`] (if >= 2 promising/well-explored directions exist) or
    /// [`BranchOrigin::New`]. Recoverable failures enqueue [`BranchOrigin::Repair`].
    #[must_use]
    pub fn recommend_candidates(&self) -> Vec<DirectionCandidate> {
        let mut out = Vec::new();
        let avoid: Vec<String> = self
            .directions
            .values()
            .filter(|d| d.status.is_exhausted())
            .map(|d| d.id.clone())
            .collect();

        // 1. Repair queue for FailedButRecoverable directions.
        for rec in self.directions.values() {
            if rec.status == DirectionStatus::FailedButRecoverable {
                let reason = rec
                    .repair_queue
                    .last()
                    .cloned()
                    .unwrap_or_else(|| "recoverable implementation error".to_owned());
                out.push(DirectionCandidate {
                    id: format!("repair_{}", rec.id),
                    title: format!("Repair {}", rec.title),
                    instruction: format!(
                        "Fix the implementation/compile error in direction '{}' without abandoning its core mechanism.",
                        rec.id
                    ),
                    priority: 0.90,
                    reason,
                    origin: BranchOrigin::Repair,
                    target_bottleneck: rec.target_bottleneck.clone(),
                    related_direction_ids: vec![rec.id.clone()],
                    avoid_repeating: avoid.clone(),
                });
            }
        }

        // 2. Combination candidates when >= 2 promising/well-explored/saturated directions exist.
        let combinable: Vec<&DirectionRecord> = self
            .directions
            .values()
            .filter(|d| {
                matches!(
                    d.status,
                    DirectionStatus::Promising
                        | DirectionStatus::PromisingButUnderexplored
                        | DirectionStatus::WellExplored
                        | DirectionStatus::Saturated
                ) && d.best_score.is_some()
            })
            .collect();
        let any_saturated = self
            .directions
            .values()
            .any(|d| d.status == DirectionStatus::Saturated);
        if combinable.len() >= 2 {
            let mut sorted = combinable;
            sorted.sort_by(|a, b| {
                b.best_score
                    .unwrap_or(f64::NEG_INFINITY)
                    .total_cmp(&a.best_score.unwrap_or(f64::NEG_INFINITY))
                    .then_with(|| a.id.cmp(&b.id))
            });
            let (first, second) = (sorted[0], sorted[1]);
            out.push(DirectionCandidate {
                id: format!("combo_{}_{}", first.id, second.id),
                title: format!("Combine {} + {}", first.title, second.title),
                instruction: format!(
                    "Synthesize a hybrid algorithm combining '{}' and '{}' to escape single-direction saturation.",
                    first.id, second.id
                ),
                priority: if any_saturated { 0.95 } else { 0.78 },
                reason: if any_saturated {
                    "active direction saturated; combining top distinct mechanisms".to_owned()
                } else {
                    "two strong mechanisms available for hybrid synthesis".to_owned()
                },
                origin: BranchOrigin::Combination,
                target_bottleneck: first.target_bottleneck.clone(),
                related_direction_ids: vec![first.id.clone(), second.id.clone()],
                avoid_repeating: avoid.clone(),
            });
        }

        // 3. Underexplored or PromisingButUnderexplored directions.
        for rec in self.directions.values() {
            if matches!(
                rec.status,
                DirectionStatus::Unexplored
                    | DirectionStatus::Underexplored
                    | DirectionStatus::PromisingButUnderexplored
            ) {
                let priority = match rec.status {
                    DirectionStatus::PromisingButUnderexplored => 0.85,
                    DirectionStatus::Underexplored => 0.72,
                    _ => 0.68,
                };
                out.push(DirectionCandidate {
                    id: rec.id.clone(),
                    title: rec.title.clone(),
                    instruction: format!(
                        "Incubate underexplored direction '{}' across multiple refinement steps.",
                        rec.id
                    ),
                    priority,
                    reason: format!("direction status is {}", rec.status.as_str()),
                    origin: BranchOrigin::Underexplored,
                    target_bottleneck: rec.target_bottleneck.clone(),
                    related_direction_ids: vec![rec.id.clone()],
                    avoid_repeating: avoid.clone(),
                });
            }
        }

        // 4. Always provide a New-paradigm escape option (highest priority when saturated with < 2 combinable).
        out.push(DirectionCandidate {
            id: "new_mechanism".to_owned(),
            title: "Propose a genuinely new algorithmic mechanism".to_owned(),
            instruction:
                "Design a structurally distinct paradigm avoiding saturated or refuted directions."
                    .to_owned(),
            priority: if any_saturated && out.iter().all(|c| c.origin != BranchOrigin::Combination)
            {
                0.96
            } else {
                0.65
            },
            reason: if any_saturated {
                "current direction saturated; pivot to a brand-new mechanism".to_owned()
            } else {
                "broaden branch diversity with an untested mechanism".to_owned()
            },
            origin: BranchOrigin::New,
            target_bottleneck: String::new(),
            related_direction_ids: Vec::new(),
            avoid_repeating: avoid,
        });

        out.sort_by(|a, b| {
            b.priority
                .total_cmp(&a.priority)
                .then_with(|| a.id.cmp(&b.id))
        });
        out
    }

    /// Validates a structured [`MechanismProposal`] against catalog saturation and naming rules.
    pub fn validate_mechanism_proposal(&self, proposal: &MechanismProposal) -> Result<()> {
        let dir_id = normalize_direction_id(&proposal.direction_id);
        if dir_id.is_empty() {
            return Err(BrachisError::Validation(
                "mechanism proposal requires non-empty direction_id".to_owned(),
            ));
        }
        if proposal.title.trim().is_empty() {
            return Err(BrachisError::Validation(
                "mechanism proposal requires non-empty title".to_owned(),
            ));
        }
        if proposal.hypothesis.trim().len() < 8 {
            return Err(BrachisError::Validation(
                "mechanism proposal hypothesis must explain the concrete algorithmic change"
                    .to_owned(),
            ));
        }
        if contains_versioned_identifier(&proposal.direction_id)
            || contains_versioned_identifier(&proposal.title)
        {
            return Err(BrachisError::Validation(
                "mechanism proposal must use semantic names without version suffixes (_v1, _v2, v2)"
                    .to_owned(),
            ));
        }
        if proposal.origin == BranchOrigin::Combination && proposal.combine_with.len() < 2 {
            return Err(BrachisError::Validation(
                "combination branch origin requires at least two direction IDs in combine_with"
                    .to_owned(),
            ));
        }
        if proposal.origin != BranchOrigin::Combination
            && proposal.origin != BranchOrigin::Repair
            && self.is_saturated(&dir_id)
        {
            return Err(BrachisError::Validation(format!(
                "direction '{dir_id}' is saturated; switch to BranchOrigin::Combination or BranchOrigin::New"
            )));
        }
        if proposal.origin == BranchOrigin::New
            && self
                .directions
                .get(&dir_id)
                .is_some_and(|d| d.status == DirectionStatus::Unpromising)
        {
            return Err(BrachisError::Validation(format!(
                "direction '{dir_id}' is marked unpromising; propose a distinct mechanism"
            )));
        }
        Ok(())
    }

    /// Computes root-level mechanism diversity stats (count, unique, duplicate rate).
    #[must_use]
    pub fn diversity_summary(&self) -> (usize, usize, f64) {
        let total = self.branch_assignments.len();
        if total == 0 {
            return (0, 0, 0.0);
        }
        let unique: BTreeSet<&str> = self
            .branch_assignments
            .values()
            .map(String::as_str)
            .collect();
        let dup_rate = total.saturating_sub(unique.len()) as f64 / total as f64;
        (total, unique.len(), dup_rate)
    }
}

fn classify_direction(rec: &DirectionRecord, thresholds: CatalogThresholds) -> DirectionStatus {
    if rec.total_attempts == 0 {
        return DirectionStatus::Unexplored;
    }
    if rec.valid_attempts == 0 {
        return if rec.recoverable_failures > 0 {
            DirectionStatus::FailedButRecoverable
        } else {
            DirectionStatus::Unpromising
        };
    }
    if rec.stall_streak >= thresholds.saturation_stall_streak {
        return if rec.improvements > 0 {
            DirectionStatus::Saturated
        } else {
            DirectionStatus::Unpromising
        };
    }
    if rec.improvements > 0 {
        if rec.recoverable_failures >= rec.valid_attempts {
            return DirectionStatus::PromisingButFragile;
        }
        if rec.total_attempts <= thresholds.underexplored_attempts {
            return DirectionStatus::PromisingButUnderexplored;
        }
        if rec.branches_opened >= 2 && rec.total_attempts >= thresholds.underexplored_attempts + 2 {
            return DirectionStatus::WellExplored;
        }
        return DirectionStatus::Promising;
    }
    if rec.total_attempts <= thresholds.underexplored_attempts {
        DirectionStatus::Underexplored
    } else {
        DirectionStatus::Unpromising
    }
}

/// Normalizes a direction identifier into canonical snake_case.
#[must_use]
pub fn normalize_direction_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_sep = true;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep {
            out.push('_');
            prev_sep = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

/// Detects versioned symbol suffixes such as `_v1`, `_v2`, `-v2`, or `V16` in identifiers.
#[must_use]
pub fn contains_versioned_identifier(text: &str) -> bool {
    for token in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-') {
        if token.is_empty() {
            continue;
        }
        let lower = token.to_ascii_lowercase();
        // Match standalone `v1`, `v2`, `v16` or suffix `_v2` / `-v1`.
        if let Some(rest) = lower.strip_prefix('v')
            && !rest.is_empty()
            && rest.chars().all(|c| c.is_ascii_digit())
        {
            return true;
        }
        for sep in ["_v", "-v"] {
            if let Some((_, tail)) = lower.rsplit_once(sep)
                && !tail.is_empty()
                && tail.chars().all(|c| c.is_ascii_digit())
            {
                return true;
            }
        }
        // Match CamelCase trailing `V2`, `V16` (uppercase V followed solely by digits).
        if let Some(pos) = token.rfind('V')
            && pos > 0
            && pos + 1 < token.len()
            && token[pos + 1..].chars().all(|c| c.is_ascii_digit())
            && token.as_bytes()[pos - 1].is_ascii_lowercase()
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_tracks_nine_states_saturation_and_repair_queue() {
        let mut catalog = DirectionCatalog::new("two_peak");
        catalog.register_direction(
            "simd_radix",
            "SIMD Radix",
            "vectorized radix sort",
            "sort_ms",
        );
        assert_eq!(
            catalog.directions["simd_radix"].status,
            DirectionStatus::Unexplored
        );

        // Recoverable failure enters FailedButRecoverable and schedules Repair.
        catalog.record_attempt(&DirectionAttempt {
            attempt_id: "a1".into(),
            direction_id: "broken_trie".into(),
            mechanism: "compressed trie".into(),
            branch: 0,
            step: 0,
            outcome_class: OutcomeClass::CompileFailure,
            score: None,
            improved_over_parent: false,
            improved_over_best: false,
            evidence: "SyntaxError on line 12".into(),
        });
        assert_eq!(
            catalog.directions["broken_trie"].status,
            DirectionStatus::FailedButRecoverable
        );
        let recs = catalog.recommend_candidates();
        assert!(recs.iter().any(|c| c.origin == BranchOrigin::Repair));

        // Promising -> stall 3 times -> Saturated -> rejects isolated reuse, recommends Combination/New.
        catalog.record_attempt(&DirectionAttempt {
            attempt_id: "b1".into(),
            direction_id: "simd_radix".into(),
            mechanism: "SIMD Radix".into(),
            branch: 1,
            step: 0,
            outcome_class: OutcomeClass::Success,
            score: Some(10.0),
            improved_over_parent: true,
            improved_over_best: true,
            evidence: "initial gain".into(),
        });
        assert_eq!(
            catalog.directions["simd_radix"].status,
            DirectionStatus::PromisingButUnderexplored
        );
        for s in 1..=3 {
            catalog.record_attempt(&DirectionAttempt {
                attempt_id: format!("b{}", s + 1),
                direction_id: "simd_radix".into(),
                mechanism: "SIMD Radix".into(),
                branch: 1,
                step: s,
                outcome_class: OutcomeClass::ConceptualFailure,
                score: Some(10.0),
                improved_over_parent: false,
                improved_over_best: false,
                evidence: "plateau".into(),
            });
        }
        assert!(catalog.is_saturated("simd_radix"));
        let blocked = MechanismProposal {
            direction_id: "simd_radix".into(),
            title: "Retry SIMD Radix".into(),
            hypothesis: "tweak same radix bucket size again".into(),
            target_bottleneck: "sort_ms".into(),
            origin: BranchOrigin::Underexplored,
            combine_with: Vec::new(),
        };
        assert!(catalog.validate_mechanism_proposal(&blocked).is_err());

        // Versioned identifiers rejected.
        let versioned = MechanismProposal {
            direction_id: "cache_v2".into(),
            title: "Cache V2".into(),
            hypothesis: "add a faster hash cache".into(),
            target_bottleneck: "lookup_ms".into(),
            origin: BranchOrigin::New,
            combine_with: Vec::new(),
        };
        assert!(catalog.validate_mechanism_proposal(&versioned).is_err());
    }

    #[test]
    fn first_valid_conceptual_failure_is_underexplored_not_unpromising() {
        let mut catalog = DirectionCatalog::new("two_peak");
        catalog.set_baseline_score(10.0);
        catalog.register_direction(
            "cache_tiling",
            "Cache Tiling",
            "tile inner loops for L1 cache locality",
            "solve_ms",
        );
        let outcome = OutcomeClass::classify(true, None, false);
        assert_eq!(outcome, OutcomeClass::ConceptualFailure);

        catalog.record_attempt(&DirectionAttempt {
            attempt_id: "t1".into(),
            direction_id: "cache_tiling".into(),
            mechanism: "tile inner loops".into(),
            branch: 0,
            step: 0,
            outcome_class: outcome,
            score: Some(9.5),
            improved_over_parent: false,
            improved_over_best: false,
            evidence: "valid eval, below baseline".into(),
        });
        let rec = catalog.direction("cache_tiling").expect("direction exists");
        assert_eq!(rec.valid_attempts, 1);
        assert_eq!(rec.improvements, 0);
        assert_eq!(rec.last_score, Some(9.5));
        assert_eq!(rec.best_score, Some(9.5));
        assert_eq!(rec.status, DirectionStatus::Underexplored);
        assert!(
            !rec.status.is_exhausted(),
            "first valid non-improving attempt must stay underexplored"
        );
    }
}
