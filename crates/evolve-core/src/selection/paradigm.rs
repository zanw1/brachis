//! Paradigm-level search scheduler, Amdahl bottleneck attribution, and disjoint Pareto
//! specialist pair detection to prevent local parameter-tuning collapse.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::model::{CandidateId, EvalStatus, Program, SearchMode};

const DIAGNOSE_JUMP_THRESHOLD: f64 = 0.15;
/// Minimum relative margin (2%) for declaring a specialist win on a benchmark bucket.
pub const DEFAULT_SPECIALIST_MARGIN_REL: f64 = 0.02;
/// Maximum consecutive unimproved `LocalTune` evaluations before resetting `accepted_structural_wins`.
const LOCAL_TUNE_BUDGET: u64 = 3;
/// Maximum failed `MergeSpecialists` attempts per specialist pair before retiring that pair.
const MAX_PAIR_MERGE_ATTEMPTS: u32 = 2;
/// Maximum consecutive unimproved `MergeSpecialists` steps before yielding priority to `ArchitecturalPivot`.
const MAX_CONSECUTIVE_MERGE_SPECIALISTS: u32 = 2;

/// Single phase entry in an Amdahl bottleneck attribution table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BottleneckItem {
    pub name: String,
    pub ms: f64,
    pub pct: f64,
    pub is_compile_tax: bool,
}

/// Complementary Pareto frontier pair where each candidate strictly beats the other on >= 1 bucket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecialistPair {
    pub primary_id: CandidateId,
    pub secondary_id: CandidateId,
    pub primary_wins: Vec<String>,
    pub secondary_wins: Vec<String>,
}

/// Actionable directive emitted by [`ParadigmScheduler::select_mode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchModeDirective {
    pub mode: SearchMode,
    pub reason: String,
    pub target_bottleneck: Option<String>,
    pub specialist_pair: Option<SpecialistPair>,
    pub evals_since_pivot: u64,
    pub evals_since_meaningful_gain: u64,
}

/// Monotonic-cadence scheduler balancing diagnosis, specialist merging, architectural pivots,
/// structural refactors, and post-architecture local tuning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParadigmScheduler {
    min_meaningful_delta: f64,
    pivot_cadence: u64,
    stagnation_window: usize,
    meaningful_gain_rate_floor: f64,
    evals_since_pivot: u64,
    evals_since_meaningful_gain: u64,
    #[serde(default)]
    recent_meaningful_gains: VecDeque<bool>,
    #[serde(default)]
    last_diagnosed_best_score: Option<f64>,
    #[serde(default)]
    accepted_structural_wins: u64,
    #[serde(default)]
    consecutive_local_tunes: u64,
    #[serde(default)]
    consecutive_merge_specialists: u32,
    #[serde(default)]
    merged_pair_keys: BTreeSet<String>,
    #[serde(default)]
    attempted_pair_counts: BTreeMap<String, u32>,
}

impl Default for ParadigmScheduler {
    fn default() -> Self {
        Self {
            min_meaningful_delta: 0.005,
            pivot_cadence: 6,
            stagnation_window: 6,
            meaningful_gain_rate_floor: 0.05,
            evals_since_pivot: 0,
            evals_since_meaningful_gain: 0,
            recent_meaningful_gains: VecDeque::new(),
            last_diagnosed_best_score: None,
            accepted_structural_wins: 0,
            consecutive_local_tunes: 0,
            consecutive_merge_specialists: 0,
            merged_pair_keys: BTreeSet::new(),
            attempted_pair_counts: BTreeMap::new(),
        }
    }
}

impl ParadigmScheduler {
    /// Creates a scheduler with default anti-tuning-collapse thresholds.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures the monotonic architectural-pivot cadence.
    #[must_use]
    pub const fn with_pivot_cadence(mut self, cadence: u64) -> Self {
        self.pivot_cadence = cadence;
        self
    }

    /// Configures the stagnation evaluation window length.
    #[must_use]
    pub fn with_stagnation_window(mut self, window: usize) -> Self {
        self.stagnation_window = window.max(1);
        self
    }

    /// Configures the minimum relative delta counted as a meaningful improvement.
    #[must_use]
    pub const fn with_min_meaningful_delta(mut self, delta: f64) -> Self {
        self.min_meaningful_delta = delta;
        self
    }

    /// Returns the configured monotonic architectural-pivot cadence.
    #[must_use]
    pub const fn pivot_cadence(&self) -> u64 {
        self.pivot_cadence
    }

    /// Updates the monotonic architectural-pivot cadence.
    pub fn set_pivot_cadence(&mut self, cadence: u64) {
        self.pivot_cadence = cadence;
    }

    /// Updates the stagnation window size.
    pub fn set_stagnation_window(&mut self, window: usize) {
        self.stagnation_window = window.max(1);
    }

    /// Returns evaluations elapsed since the last executed `ArchitecturalPivot`.
    #[must_use]
    pub const fn evals_since_pivot(&self) -> u64 {
        self.evals_since_pivot
    }

    /// Sets the evaluations-since-pivot counter (used for deterministic testing/replay).
    pub fn set_evals_since_pivot(&mut self, evals: u64) {
        self.evals_since_pivot = evals;
    }

    /// Returns consecutive unimproved `MergeSpecialists` evaluations.
    #[must_use]
    pub const fn consecutive_merge_specialists(&self) -> u32 {
        self.consecutive_merge_specialists
    }

    /// Returns evaluations elapsed since the last meaningful improvement.
    #[must_use]
    pub const fn evals_since_meaningful_gain(&self) -> u64 {
        self.evals_since_meaningful_gain
    }

    /// Returns accepted structural wins accumulated since the last pivot.
    #[must_use]
    pub const fn accepted_structural_wins(&self) -> u64 {
        self.accepted_structural_wins
    }

    /// Returns the best score recorded at the last bottleneck diagnosis.
    #[must_use]
    pub const fn last_diagnosed_best_score(&self) -> Option<f64> {
        self.last_diagnosed_best_score
    }

    fn canonical_pair_key(primary: CandidateId, secondary: CandidateId) -> String {
        if primary <= secondary {
            format!("{primary}:{secondary}")
        } else {
            format!("{secondary}:{primary}")
        }
    }

    /// Marks a specialist pair as already merged so it is not proposed repeatedly.
    pub fn mark_pair_merged(&mut self, primary: CandidateId, secondary: CandidateId) {
        self.merged_pair_keys
            .insert(Self::canonical_pair_key(primary, secondary));
    }

    /// Records an attempted specialist merge so unmergeable pairs cannot starve pivots forever.
    pub fn mark_pair_attempted(&mut self, primary: CandidateId, secondary: CandidateId) {
        let key = Self::canonical_pair_key(primary, secondary);
        let count = self.attempted_pair_counts.entry(key).or_insert(0);
        *count = count.saturating_add(1);
    }

    /// Returns `true` if the pair has already been merged or exhausted its retry cap.
    #[must_use]
    pub fn is_pair_merged(&self, primary: CandidateId, secondary: CandidateId) -> bool {
        let key = Self::canonical_pair_key(primary, secondary);
        self.merged_pair_keys.contains(&key)
            || self.attempted_pair_counts.get(&key).copied().unwrap_or(0) >= MAX_PAIR_MERGE_ATTEMPTS
    }

    /// Records that bottleneck diagnosis was completed at `best_score`.
    pub fn mark_diagnosed(&mut self, best_score: Option<f64>) {
        if let Some(score) = best_score.filter(|s| s.is_finite()) {
            self.last_diagnosed_best_score = Some(score);
        }
    }

    /// Computes the fraction of recent sliding-window evaluations with meaningful gains.
    #[must_use]
    pub fn meaningful_gain_rate(&self) -> f64 {
        if self.recent_meaningful_gains.is_empty() {
            return 1.0;
        }
        let wins = self.recent_meaningful_gains.iter().filter(|&&b| b).count();
        wins as f64 / self.recent_meaningful_gains.len() as f64
    }

    /// Returns `true` when both the stagnation window and gain-rate floor indicate collapse.
    #[must_use]
    pub fn is_dual_stagnated(&self) -> bool {
        let win = self.stagnation_window.max(1);
        self.recent_meaningful_gains.len() >= win
            && self.evals_since_meaningful_gain >= win as u64
            && self.meaningful_gain_rate() < self.meaningful_gain_rate_floor
    }

    /// Records one evaluated candidate without letting micro-tweaks reset `evals_since_pivot`.
    pub fn observe_eval(
        &mut self,
        mode: Option<SearchMode>,
        score_before: Option<f64>,
        score_after: Option<f64>,
        accepted: bool,
        has_phase_breakdown: bool,
    ) {
        let meaningful = match (score_before, score_after) {
            (Some(b), Some(a)) if b.is_finite() && a.is_finite() => {
                accepted && relative_gain(b, a) >= self.min_meaningful_delta
            }
            (None, Some(a)) if a.is_finite() => accepted,
            _ => false,
        };

        let win = self.stagnation_window.max(1);
        self.recent_meaningful_gains.push_back(meaningful);
        while self.recent_meaningful_gains.len() > win {
            self.recent_meaningful_gains.pop_front();
        }

        if meaningful {
            self.evals_since_meaningful_gain = 0;
        } else {
            self.evals_since_meaningful_gain = self.evals_since_meaningful_gain.saturating_add(1);
        }

        // Only ArchitecturalPivot resets the monotonic pivot counter; tweaks never reset it.
        // Also reset accepted_structural_wins across pivots so StructuralRefactor never becomes unreachable.
        if mode == Some(SearchMode::ArchitecturalPivot) {
            self.evals_since_pivot = 0;
            self.accepted_structural_wins = 0;
            self.consecutive_local_tunes = 0;
            self.consecutive_merge_specialists = 0;
        } else {
            self.evals_since_pivot = self.evals_since_pivot.saturating_add(1);
        }

        if mode == Some(SearchMode::MergeSpecialists) {
            if meaningful {
                self.consecutive_merge_specialists = 0;
            } else {
                self.consecutive_merge_specialists =
                    self.consecutive_merge_specialists.saturating_add(1);
            }
        } else if mode != Some(SearchMode::Diagnose) {
            self.consecutive_merge_specialists = 0;
        }

        if mode == Some(SearchMode::LocalTune) {
            if meaningful {
                self.consecutive_local_tunes = 0;
            } else {
                self.consecutive_local_tunes = self.consecutive_local_tunes.saturating_add(1);
                if self.consecutive_local_tunes >= LOCAL_TUNE_BUDGET {
                    self.accepted_structural_wins = 0;
                    self.consecutive_local_tunes = 0;
                }
            }
        } else {
            self.consecutive_local_tunes = 0;
        }

        if accepted
            && meaningful
            && matches!(
                mode,
                Some(
                    SearchMode::ArchitecturalPivot
                        | SearchMode::StructuralRefactor
                        | SearchMode::MergeSpecialists
                )
            )
        {
            self.accepted_structural_wins = self.accepted_structural_wins.saturating_add(1);
        }

        if accepted
            && has_phase_breakdown
            && let Some(score) = score_after.filter(|s| s.is_finite())
            && (mode == Some(SearchMode::Diagnose) || self.last_diagnosed_best_score.is_none())
        {
            self.last_diagnosed_best_score = Some(score);
        }
    }

    /// Selects the next [`SearchModeDirective`] using strict anti-collapse priority ordering.
    pub fn select_mode(
        &self,
        best_score: Option<f64>,
        has_phase_breakdown: bool,
        phase_breakdown_ms: &BTreeMap<String, f64>,
        specialist_pair: Option<SpecialistPair>,
        explicit_mode: Option<SearchMode>,
    ) -> SearchModeDirective {
        let target_bottleneck = compute_amdahl_attribution(phase_breakdown_ms, None)
            .0
            .into_iter()
            .next()
            .map(|b| b.name);
        let unmerged_pair =
            specialist_pair.filter(|p| !self.is_pair_merged(p.primary_id, p.secondary_id));

        let make = |mode, reason: String, pair: Option<SpecialistPair>| SearchModeDirective {
            mode,
            reason,
            target_bottleneck: target_bottleneck.clone(),
            specialist_pair: pair,
            evals_since_pivot: self.evals_since_pivot,
            evals_since_meaningful_gain: self.evals_since_meaningful_gain,
        };

        if let Some(mode) = explicit_mode {
            return make(
                mode,
                "explicit search_mode override".to_owned(),
                unmerged_pair,
            );
        }

        if !has_phase_breakdown {
            return make(
                SearchMode::Diagnose,
                "missing phase_breakdown_ms on best candidate".to_owned(),
                None,
            );
        }
        if let (Some(prev), Some(cur)) = (self.last_diagnosed_best_score, best_score)
            && prev.is_finite()
            && cur.is_finite()
            && relative_gain(prev, cur) >= DIAGNOSE_JUMP_THRESHOLD
        {
            let pct = relative_gain(prev, cur) * 100.0;
            return make(
                SearchMode::Diagnose,
                format!("best score jumped {pct:.1}% since last bottleneck diagnosis"),
                None,
            );
        }

        if self.consecutive_merge_specialists < MAX_CONSECUTIVE_MERGE_SPECIALISTS
            && let Some(pair) = unmerged_pair
        {
            return make(
                SearchMode::MergeSpecialists,
                format!(
                    "disjoint Pareto specialists {} ({} wins) and {} ({} wins) are unmerged",
                    pair.primary_id,
                    pair.primary_wins.len(),
                    pair.secondary_id,
                    pair.secondary_wins.len()
                ),
                Some(pair),
            );
        }

        if self.is_dual_stagnated() {
            return make(
                SearchMode::ArchitecturalPivot,
                format!(
                    "dual stagnation: {} evals without >={:.1}% gain (rate={:.3} < {:.3})",
                    self.evals_since_meaningful_gain,
                    self.min_meaningful_delta * 100.0,
                    self.meaningful_gain_rate(),
                    self.meaningful_gain_rate_floor,
                ),
                None,
            );
        }
        if self.pivot_cadence > 0 && self.evals_since_pivot >= self.pivot_cadence {
            return make(
                SearchMode::ArchitecturalPivot,
                format!(
                    "monotonic pivot cadence reached ({}/{})",
                    self.evals_since_pivot, self.pivot_cadence
                ),
                None,
            );
        }

        if self.accepted_structural_wins >= 2
            && (self.pivot_cadence == 0 || self.evals_since_meaningful_gain < self.pivot_cadence)
        {
            return make(
                SearchMode::LocalTune,
                format!(
                    "post-architecture polish after {} accepted structural wins",
                    self.accepted_structural_wins
                ),
                None,
            );
        }

        let reason = match target_bottleneck.as_deref() {
            Some(name) => format!("refactor top Amdahl bottleneck '{name}'"),
            None => "refactor core algorithm structure".to_owned(),
        };
        make(SearchMode::StructuralRefactor, reason, None)
    }
}

/// Computes sorted Amdahl phase shares (`ms` descending) and optional `compile_tax_pct`.
///
/// Automatically converts cumulative nested decompose keys (`null_entry_ms`, `imports_only_ms`,
/// `compile_load_ms`, `full_solve_ms`) into mutually exclusive phase deltas so Amdahl shares
/// never double-count nested totals.
#[must_use]
pub fn compute_amdahl_attribution(
    phase_breakdown_ms: &BTreeMap<String, f64>,
    compile_tax_ms: Option<f64>,
) -> (Vec<BottleneckItem>, Option<f64>) {
    let normalized_map;
    let source = if phase_breakdown_ms.contains_key("full_solve_ms")
        && (phase_breakdown_ms.contains_key("compile_load_ms")
            || phase_breakdown_ms.contains_key("imports_only_ms"))
        && !phase_breakdown_ms.contains_key("solve_net_ms")
    {
        let null_ms = phase_breakdown_ms
            .get("null_entry_ms")
            .copied()
            .unwrap_or(0.0)
            .max(0.0);
        let imports_ms = phase_breakdown_ms
            .get("imports_only_ms")
            .copied()
            .unwrap_or(0.0)
            .max(0.0);
        let compile_ms = phase_breakdown_ms
            .get("compile_load_ms")
            .copied()
            .unwrap_or(imports_ms)
            .max(0.0);
        let full_ms = phase_breakdown_ms
            .get("full_solve_ms")
            .copied()
            .unwrap_or(compile_ms)
            .max(0.0);
        let mut disjoint = BTreeMap::new();
        for (k, &v) in phase_breakdown_ms {
            if !matches!(
                k.as_str(),
                "null_entry_ms" | "imports_only_ms" | "compile_load_ms" | "full_solve_ms"
            ) {
                disjoint.insert(k.clone(), v);
            }
        }
        if null_ms > 0.0 || phase_breakdown_ms.contains_key("null_entry_ms") {
            disjoint.insert("null_entry_ms".to_owned(), null_ms);
        }
        if phase_breakdown_ms.contains_key("imports_only_ms") {
            disjoint.insert("imports_delta_ms".to_owned(), imports_ms);
        }
        if phase_breakdown_ms.contains_key("compile_load_ms") {
            disjoint.insert(
                "compile_delta_ms".to_owned(),
                (compile_ms - imports_ms).max(0.0),
            );
        }
        disjoint.insert(
            "solve_net_ms".to_owned(),
            (full_ms - compile_ms.max(imports_ms)).max(0.0),
        );
        normalized_map = disjoint;
        &normalized_map
    } else {
        phase_breakdown_ms
    };

    let has_inproc_split =
        source.contains_key("inproc_p1_ms") && source.contains_key("inproc_p2_ms");
    let has_dev_split = source.contains_key("dev_p1_ms") || source.contains_key("dev_p2_ms");
    let has_solve_net = source.contains_key("solve_net_ms");
    let has_compile_delta = source.contains_key("compile_delta_ms");
    let has_imports_delta = source.contains_key("imports_delta_ms");
    let has_fine_solve_phases = source.iter().any(|(k, ms)| {
        ms.is_finite()
            && *ms >= 0.0
            && k.as_str() != "null_entry_ms"
            && !k.starts_with("imports_")
            && !k.starts_with("compile_")
            && k.as_str() != "solve_net_ms"
            && k.as_str() != "full_solve_ms"
            && k.as_str() != "synth_total_ms"
            && !k.starts_with("inproc_")
            && !k.starts_with("dev_")
    });
    let mut entries: Vec<(String, f64)> = source
        .iter()
        .filter(|(k, ms)| {
            if !ms.is_finite() || **ms < 0.0 {
                return false;
            }
            if k.as_str() == "synth_total_ms" {
                return false;
            }
            if has_fine_solve_phases && matches!(k.as_str(), "solve_net_ms" | "full_solve_ms") {
                return false;
            }
            if has_inproc_split && k.as_str() == "inproc_p12_ms" {
                return false;
            }
            if has_dev_split && k.as_str() == "dev_arm64_ms" {
                return false;
            }
            if has_solve_net && k.as_str() == "full_solve_ms" {
                return false;
            }
            if has_compile_delta && k.as_str() == "compile_load_ms" {
                return false;
            }
            if has_imports_delta && k.as_str() == "imports_only_ms" {
                return false;
            }
            true
        })
        .map(|(k, v)| (k.clone(), *v))
        .collect();
    let total: f64 = entries.iter().map(|(_, ms)| *ms).sum();
    entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let items: Vec<BottleneckItem> = entries
        .into_iter()
        .map(|(name, ms)| {
            let lower = name.to_ascii_lowercase();
            let is_compile_tax = lower.contains("compile")
                || lower.contains("load")
                || lower.contains("import")
                || lower.contains("startup");
            let pct = if total > 0.0 {
                (100.0 * ms / total).clamp(0.0, 100.0)
            } else {
                0.0
            };
            BottleneckItem {
                name,
                ms,
                pct,
                is_compile_tax,
            }
        })
        .collect();

    let effective_compile_ms = compile_tax_ms
        .filter(|c| c.is_finite() && *c >= 0.0)
        .or_else(|| {
            let inferred: f64 = items
                .iter()
                .filter(|item| item.is_compile_tax)
                .map(|item| item.ms)
                .sum();
            (inferred > 0.0).then_some(inferred)
        });
    let compile_tax_pct = effective_compile_ms.and_then(|c| {
        let denom = total.max(c);
        (denom > 0.0).then(|| (100.0 * c / denom).clamp(0.0, 100.0))
    });

    (items, compile_tax_pct)
}

/// Finds two passing programs with `per_task_scores` where each strictly beats the other by a
/// statistically meaningful margin (`DEFAULT_SPECIALIST_MARGIN_REL`) on >= 1 bucket.
#[must_use]
pub fn find_disjoint_specialist_pair(programs: &[Program]) -> Option<SpecialistPair> {
    find_disjoint_specialist_pair_with_margin(programs, DEFAULT_SPECIALIST_MARGIN_REL)
}

/// Finds two passing programs with `per_task_scores` where each beats the other by at least
/// `min_rel_margin` (relative to the larger score, floor `1e-6`) on >= 1 bucket.
#[must_use]
pub fn find_disjoint_specialist_pair_with_margin(
    programs: &[Program],
    min_rel_margin: f64,
) -> Option<SpecialistPair> {
    let rel = if min_rel_margin.is_finite() && min_rel_margin >= 0.0 {
        min_rel_margin
    } else {
        DEFAULT_SPECIALIST_MARGIN_REL
    };
    let eligible: Vec<(&Program, f64, &BTreeMap<String, f64>)> = programs
        .iter()
        .filter_map(|p| {
            let rep = p.eval_report.as_ref()?;
            if rep.status != EvalStatus::Passed || rep.measurements.per_task_scores.is_empty() {
                return None;
            }
            let score = rep
                .primary_score
                .or_else(|| p.metrics.get("combined_score").copied())
                .filter(|s| s.is_finite())
                .unwrap_or(f64::NEG_INFINITY);
            Some((p, score, &rep.measurements.per_task_scores))
        })
        .collect();

    let mut best: Option<((usize, f64), SpecialistPair)> = None;
    for i in 0..eligible.len() {
        let (pa, sa, ma) = eligible[i];
        for (pb, sb, mb) in eligible.iter().skip(i + 1) {
            let mut a_wins = Vec::new();
            let mut b_wins = Vec::new();
            for (bucket, &va) in ma {
                if !va.is_finite() {
                    continue;
                }
                let Some(&vb) = mb.get(bucket).filter(|v| v.is_finite()) else {
                    continue;
                };
                let margin = (rel * va.abs().max(vb.abs())).max(1e-6);
                if va > vb + margin {
                    a_wins.push(bucket.clone());
                } else if vb > va + margin {
                    b_wins.push(bucket.clone());
                }
            }
            if a_wins.is_empty() || b_wins.is_empty() {
                continue;
            }
            let (primary_id, secondary_id, primary_wins, secondary_wins) =
                if sa > *sb || (sa == *sb && pa.id <= pb.id) {
                    (pa.id, pb.id, a_wins, b_wins)
                } else {
                    (pb.id, pa.id, b_wins, a_wins)
                };
            let rank = (
                primary_wins.len() + secondary_wins.len(),
                if sa.is_finite() && sb.is_finite() {
                    sa + sb
                } else {
                    f64::NEG_INFINITY
                },
            );
            let pair = SpecialistPair {
                primary_id,
                secondary_id,
                primary_wins,
                secondary_wins,
            };
            let take = match &best {
                None => true,
                Some((br, bp)) => {
                    rank.0 > br.0
                        || (rank.0 == br.0 && rank.1.total_cmp(&br.1).is_gt())
                        || (rank.0 == br.0
                            && rank.1.total_cmp(&br.1).is_eq()
                            && (pair.primary_id, pair.secondary_id)
                                < (bp.primary_id, bp.secondary_id))
                }
            };
            if take {
                best = Some((rank, pair));
            }
        }
    }
    best.map(|(_, pair)| pair)
}

#[inline]
fn relative_gain(before: f64, after: f64) -> f64 {
    if !before.is_finite() || !after.is_finite() || after <= before {
        return 0.0;
    }
    (after - before) / before.abs().max(1e-9)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        EvalEvidence, EvalReport, EvalTier, IntegrityChecks, MeasurementTensor, RunId,
    };
    use chrono::Utc;

    fn mk_specialist(score: f64, tasks: &[(&str, f64)]) -> Program {
        let id = CandidateId::new();
        let per_task_scores = tasks.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect();
        Program {
            id,
            run_id: RunId::from_slug("spec"),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: crate::model::IslandId::new(0),
            generation: 1,
            iteration_found: 1,
            code: "def f(): return 1\n".to_owned(),
            language: "python".to_owned(),
            code_hash: "h".to_owned(),
            git_oid: None,
            metrics: BTreeMap::from([("combined_score".to_owned(), score)]),
            features: BTreeMap::new(),
            eval_report: Some(EvalReport {
                candidate_id: id,
                status: EvalStatus::Passed,
                tier: EvalTier::Full,
                primary_score: Some(score),
                measurements: MeasurementTensor {
                    per_task_scores,
                    ..MeasurementTensor::default()
                },
                evidence: EvalEvidence::default(),
                integrity: IntegrityChecks::default(),
                duration_ms: 5,
                evaluated_at: Utc::now(),
                error_message: None,
            }),
            variation_op: None,
            migrant: false,
            offspring_count: 0,
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
            paradigm: None,
            search_mode: None,
            branch_index: None,
            acceptance: crate::model::AcceptanceState::Pending,
            tokens_used: None,
            changes_description: None,
            tpe_params: None,
            migrated_from_island: None,
            migration_reason: None,
            metadata: BTreeMap::new(),
            created_at: Utc::now(),
        }
    }

    #[test]
    fn micro_tweaks_never_reset_pivot_cadence_and_priority_order_holds() {
        let mut sched = ParadigmScheduler::new();
        let phases = BTreeMap::from([
            ("compile_load_ms".to_owned(), 25.0),
            ("solve_ms".to_owned(), 75.0),
        ]);
        let (items, tax_pct) = compute_amdahl_attribution(&phases, Some(25.0));
        assert_eq!(items[0].name, "solve_ms");
        assert!((items[0].pct - 75.0).abs() < 1e-9);
        assert!(items[1].is_compile_tax);
        assert!((tax_pct.unwrap() - 25.0).abs() < 1e-9);

        // Cumulative nested totals alongside disjoint deltas must never double-count the denominator.
        let nested_with_deltas = BTreeMap::from([
            ("full_solve_ms".to_owned(), 100.0),
            ("compile_load_ms".to_owned(), 20.0),
            ("imports_only_ms".to_owned(), 5.0),
            ("imports_delta_ms".to_owned(), 5.0),
            ("compile_delta_ms".to_owned(), 15.0),
            ("solve_net_ms".to_owned(), 80.0),
        ]);
        let (deduped, _) = compute_amdahl_attribution(&nested_with_deltas, None);
        assert_eq!(deduped.len(), 3);
        assert_eq!(deduped[0].name, "solve_net_ms");
        assert!((deduped[0].pct - 80.0).abs() < 1e-9);
        let sum_pct: f64 = deduped.iter().map(|i| i.pct).sum();
        assert!((sum_pct - 100.0).abs() < 1e-9);

        // Coarse solve totals must be excluded when fine-grained user solve phases are present.
        let fine_with_coarse = BTreeMap::from([
            ("full_solve_ms".to_owned(), 100.0),
            ("solve_net_ms".to_owned(), 80.0),
            ("compile_load_ms".to_owned(), 20.0),
            ("dp_build_ms".to_owned(), 50.0),
            ("dp_query_ms".to_owned(), 30.0),
        ]);
        let (fine_items, _) = compute_amdahl_attribution(&fine_with_coarse, None);
        assert!(
            fine_items
                .iter()
                .all(|i| i.name != "solve_net_ms" && i.name != "full_solve_ms")
        );
        let fine_sum: f64 = fine_items.iter().map(|i| i.ms).sum();
        assert!((fine_sum - 100.0).abs() < 1e-9);

        // Missing breakdown triggers Diagnose first.
        let d0 = sched.select_mode(Some(1.0), false, &phases, None, None);
        assert_eq!(d0.mode, SearchMode::Diagnose);

        sched.observe_eval(Some(SearchMode::Diagnose), None, Some(1.0), true, true);
        let mut cur = 1.0;
        for _ in 0..5 {
            let next = cur * 1.002; // +0.2% micro-tweak
            sched.observe_eval(
                Some(SearchMode::LocalTune),
                Some(cur),
                Some(next),
                true,
                true,
            );
            cur = next;
        }
        assert_eq!(sched.evals_since_pivot, 6);
        assert_eq!(sched.evals_since_meaningful_gain, 5);
        assert_eq!(
            sched.select_mode(Some(cur), true, &phases, None, None).mode,
            SearchMode::ArchitecturalPivot
        );

        // Pivot resets evals_since_pivot.
        sched.observe_eval(
            Some(SearchMode::ArchitecturalPivot),
            Some(cur),
            Some(cur * 1.2),
            true,
            true,
        );
        assert_eq!(sched.evals_since_pivot, 0);
        // >=15% jump since last diagnosed best re-triggers Diagnose.
        assert_eq!(
            sched
                .select_mode(Some(cur * 1.2), true, &phases, None, None)
                .mode,
            SearchMode::Diagnose
        );

        // Disjoint specialists trigger MergeSpecialists.
        let a = mk_specialist(1.5, &[("t1", 10.0), ("t2", 1.0)]);
        let b = mk_specialist(1.2, &[("t1", 2.0), ("t2", 9.0)]);
        let pair = find_disjoint_specialist_pair(&[a, b]).expect("pair");
        let dm = sched.select_mode(Some(1.05), true, &phases, Some(pair.clone()), None);
        assert_eq!(dm.mode, SearchMode::MergeSpecialists);
        sched.mark_pair_merged(pair.primary_id, pair.secondary_id);
        let after_merge = sched.select_mode(Some(1.05), true, &phases, Some(pair), None);
        assert_ne!(after_merge.mode, SearchMode::MergeSpecialists);
    }
}
