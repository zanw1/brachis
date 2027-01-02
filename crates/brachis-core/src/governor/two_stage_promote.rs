//! Two-stage Fast/Screen -> Confirm promotion queue, stepping-stone parent selection,
//! recombination recommendations, and stagnation-progress helpers.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::eval::is_champion_eligible_tier;
use crate::model::{
    AcceptanceState, CandidateId, EvalReport, EvalStatus, EvalTier, IslandId, Program,
};
use crate::selection::{OperatorBandit, OperatorBanditPolicy};
use crate::traits::ArchiveIndex;

use super::Governor;
use super::handle::EngineHandle;
use super::recovery::program_primary_score;

/// Default maximum size of the bounded Fast/Screen -> Confirm priority queue (`K = 5`).
pub const DEFAULT_CONFIRM_QUEUE_CAPACITY: usize = 5;

/// Default relative score threshold (`0.95` of incumbent `best_score`) to enqueue Fast/Screen stepping stones.
pub const DEFAULT_CONFIRM_APPROACH_RATIO: f64 = 0.95;

/// SQLite `bandit_states` key storing the persisted [`ConfirmPromotionQueue`].
pub const CONFIRM_QUEUE_STATE_KEY: &str = "confirm_candidates_queue";

/// Queued Fast/Screen stepping stone awaiting Full/Confirm verification for champion promotion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfirmCandidateEntry {
    pub candidate_id: CandidateId,
    pub score: f64,
    pub tier: EvalTier,
    pub generation: u64,
    pub island_id: IslandId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paradigm: Option<String>,
    pub iteration_found: u64,
    pub reason: String,
}

/// Bounded top-K priority queue of Fast/Screen candidates outperforming or approaching `best_score`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConfirmPromotionQueue {
    capacity: usize,
    approach_ratio: f64,
    entries: Vec<ConfirmCandidateEntry>,
    confirmed_ids: BTreeSet<CandidateId>,
}

impl Default for ConfirmPromotionQueue {
    fn default() -> Self {
        Self::new(
            DEFAULT_CONFIRM_QUEUE_CAPACITY,
            DEFAULT_CONFIRM_APPROACH_RATIO,
        )
    }
}

impl ConfirmPromotionQueue {
    /// Creates an empty bounded queue holding at most `capacity` entries (`>= 1`).
    #[must_use]
    pub fn new(capacity: usize, approach_ratio: f64) -> Self {
        Self {
            capacity: capacity.max(1),
            approach_ratio: if approach_ratio.is_finite() {
                approach_ratio.clamp(0.5, 1.0)
            } else {
                DEFAULT_CONFIRM_APPROACH_RATIO
            },
            entries: Vec::new(),
            confirmed_ids: BTreeSet::new(),
        }
    }

    /// Returns maximum queue capacity `K`.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns currently queued candidates sorted by descending priority score.
    #[must_use]
    pub fn pending(&self) -> &[ConfirmCandidateEntry] {
        &self.entries
    }

    /// Returns pending candidate IDs in descending priority order.
    #[must_use]
    pub fn pending_ids(&self) -> Vec<CandidateId> {
        self.entries.iter().map(|e| e.candidate_id).collect()
    }

    /// Returns pending candidate IDs formatted as strings in descending priority order.
    #[must_use]
    pub fn pending_id_strings(&self) -> Vec<String> {
        self.entries
            .iter()
            .map(|e| e.candidate_id.to_string())
            .collect()
    }

    /// Returns the number of queued candidates awaiting confirmation.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no candidates are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Pops and returns the highest-priority pending confirm candidate, if any.
    pub fn pop_next(&mut self) -> Option<ConfirmCandidateEntry> {
        if self.entries.is_empty() {
            None
        } else {
            Some(self.entries.remove(0))
        }
    }

    /// Marks `candidate_id` as already confirmed at a champion-eligible tier and removes it from queue.
    pub fn mark_confirmed(&mut self, candidate_id: CandidateId) {
        self.confirmed_ids.insert(candidate_id);
        self.entries.retain(|e| e.candidate_id != candidate_id);
    }

    /// Records a new promoted champion score, removing confirmed/stale entries below the new floor.
    pub fn mark_promoted_champion(&mut self, candidate_id: CandidateId, new_best: f64) {
        self.mark_confirmed(candidate_id);
        if new_best.is_finite() {
            let floor = approach_floor(new_best, self.approach_ratio);
            self.entries.retain(|e| e.score >= floor);
        }
    }

    /// Evaluates whether a valid Fast/Screen candidate qualifies for the confirm queue and inserts it.
    pub fn consider_fast_candidate(
        &mut self,
        program: &Program,
        report: &EvalReport,
        best_score: Option<f64>,
    ) -> bool {
        if program.migrant || report.status != EvalStatus::Passed {
            return false;
        }
        let eff_tier = report.effective_eval_tier();
        if is_champion_eligible_tier(eff_tier) {
            return false;
        }
        let Some(score) = report.primary_score.filter(|s| s.is_finite()) else {
            return false;
        };
        if self.confirmed_ids.contains(&program.id) {
            return false;
        }

        let reason = match best_score.filter(|b| b.is_finite()) {
            None => "no_champion_yet".to_owned(),
            Some(best) if score > best => {
                format!("fast_tier_outperforms_champion ({score:.4} > {best:.4})")
            }
            Some(best) if score >= approach_floor(best, self.approach_ratio) => format!(
                "fast_tier_approaches_champion ({score:.4} >= {:.4})",
                approach_floor(best, self.approach_ratio)
            ),
            Some(_) => return false,
        };

        self.entries.retain(|e| e.candidate_id != program.id);
        self.entries.push(ConfirmCandidateEntry {
            candidate_id: program.id,
            score,
            tier: eff_tier,
            generation: program.generation,
            island_id: program.island_id,
            paradigm: program.paradigm.clone(),
            iteration_found: program.iteration_found,
            reason,
        });
        self.entries.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.iteration_found.cmp(&a.iteration_found))
                .then_with(|| a.candidate_id.cmp(&b.candidate_id))
        });
        self.entries.truncate(self.capacity);
        self.entries.iter().any(|e| e.candidate_id == program.id)
    }

    /// Reconstructs a confirm queue cleanly from archived non-migrant Fast/Screen stepping stones.
    #[must_use]
    pub fn reconstruct_from_archive<'a>(
        programs: impl Iterator<Item = &'a Program>,
        best_score: Option<f64>,
        capacity: usize,
    ) -> Self {
        let mut queue = Self::new(capacity, DEFAULT_CONFIRM_APPROACH_RATIO);
        for prog in programs {
            if prog.migrant || !prog.is_accepted() {
                continue;
            }
            let Some(ref rep) = prog.eval_report else {
                continue;
            };
            if is_champion_eligible_tier(rep.effective_eval_tier()) {
                queue.confirmed_ids.insert(prog.id);
            } else {
                let _queued = queue.consider_fast_candidate(prog, rep, best_score);
            }
        }
        queue
    }
}

fn approach_floor(best: f64, ratio: f64) -> f64 {
    if best > 0.0 {
        best * ratio
    } else {
        best - best.abs().max(1.0) * (1.0 - ratio)
    }
}

/// Checks whether a candidate introduces a brand-new normalized paradigm family not yet in `archive`.
pub(super) fn is_new_paradigm_family(
    program: &Program,
    archive: &crate::archive::CompositeArchiveIndex,
) -> bool {
    let Some(raw) = program.paradigm.as_deref().map(str::trim) else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    let norm = raw.to_ascii_lowercase();
    !archive.all_programs().any(|p| {
        p.id != program.id
            && !p.migrant
            && p.is_accepted()
            && p.paradigm
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .is_some_and(|existing| existing == norm)
    })
}

/// Typed inputs for [`Governor::classify_stepping_stone_progress`].
pub(super) struct SteppingStoneProgressInput<'a> {
    pub(super) program: &'a Program,
    pub(super) report: &'a EvalReport,
    pub(super) admit_detail: Option<&'a crate::archive::DetailedAdmitOutcome>,
    pub(super) prev_observed_best: Option<f64>,
    pub(super) valid_measurement: bool,
    pub(super) accepted: bool,
    pub(super) champion_promoted: bool,
    pub(super) is_pregate_rejected: bool,
    pub(super) is_artifact_retest: bool,
    pub(super) new_paradigm: bool,
}

impl Governor {
    /// Returns the bounded two-stage Fast/Screen -> Confirm promotion queue.
    #[must_use]
    pub fn confirm_queue(&self) -> &ConfirmPromotionQueue {
        &self.confirm_queue
    }

    /// Returns a snapshot of pending confirm candidates ordered by descending score.
    #[must_use]
    pub fn pending_confirm_candidates(&self) -> Vec<ConfirmCandidateEntry> {
        self.confirm_queue.pending().to_vec()
    }

    /// Pops the highest-priority pending confirm candidate from the queue.
    pub fn pop_next_confirm_candidate(&mut self) -> Option<ConfirmCandidateEntry> {
        self.confirm_queue.pop_next()
    }

    /// Returns `true` when a valid admitted stepping stone achieved meaningful progress
    /// (beating `prev_observed_best` by `> convergence_threshold`, occupying a new MAP-Elites cell,
    /// or introducing a new paradigm family).
    #[must_use]
    pub(super) fn classify_stepping_stone_progress(
        &self,
        input: &SteppingStoneProgressInput<'_>,
    ) -> bool {
        if input.champion_promoted
            || input.is_pregate_rejected
            || input.is_artifact_retest
            || input.program.migrant
            || !input.valid_measurement
            || !input.accepted
        {
            return false;
        }
        let new_map_elites_cell = input
            .admit_detail
            .is_some_and(|d| d.map_elites_accepted && d.outcome.replaced_id.is_none())
            && self.archive.len() > 1;
        let beats_observed = input
            .report
            .primary_score
            .filter(|s| s.is_finite())
            .is_some_and(|s| {
                input
                    .prev_observed_best
                    .is_some_and(|b| s - b > self.config.convergence_threshold)
            });
        beats_observed || new_map_elites_cell || input.new_paradigm
    }

    /// Updates [`OperatorBandit`] and island non-migrant eval counts after a settled evaluation.
    pub(super) fn record_operator_and_island_credit(
        &mut self,
        program: &Program,
        report: &EvalReport,
        island_role: super::IslandRole,
        variation_op: crate::model::VariationOpKind,
        parent_score: Option<f64>,
        valid_measurement: bool,
    ) {
        if program.migrant {
            return;
        }
        self.archive
            .islands_mut()
            .record_evaluation(program.island_id, program.migrant);
        if valid_measurement && let Some(score) = report.primary_score.filter(|s| s.is_finite()) {
            let _rel = self.operator_bandit.policy_record_valid(
                island_role,
                variation_op,
                score,
                parent_score,
            );
        } else {
            self.operator_bandit
                .policy_record_failure_or_repeat(island_role, variation_op);
        }
    }

    /// Updates [`ConfirmPromotionQueue`] after an evaluation settles.
    pub(super) fn update_confirm_queue_on_eval(
        &mut self,
        program: &Program,
        report: &EvalReport,
        valid_measurement: bool,
        champion_promoted: bool,
    ) -> bool {
        if !valid_measurement || program.migrant {
            return false;
        }
        let eff_tier = report.effective_eval_tier();
        if is_champion_eligible_tier(eff_tier) {
            if champion_promoted && let Some(score) = report.primary_score.filter(|s| s.is_finite())
            {
                self.confirm_queue.mark_promoted_champion(program.id, score);
            } else {
                self.confirm_queue.mark_confirmed(program.id);
            }
            if let Some(pid) = program.parent_id {
                // If an identical code hash was re-evaluated on Full tier, clear the fast entry too.
                let matching_ids: Vec<CandidateId> = self
                    .confirm_queue
                    .pending()
                    .iter()
                    .filter(|e| {
                        e.candidate_id == pid
                            && self
                                .archive
                                .get(e.candidate_id)
                                .is_some_and(|p| p.code_hash == program.code_hash)
                    })
                    .map(|e| e.candidate_id)
                    .collect();
                for id in matching_ids {
                    self.confirm_queue.mark_confirmed(id);
                }
            }
            false
        } else {
            self.confirm_queue
                .consider_fast_candidate(program, report, self.progress.best_score)
        }
    }

    /// Returns up to `limit` distinct top stepping-stone parent programs (non-migrant
    /// `AcceptanceState::SteppingStone` plus superseded `generation >= 1` former champions),
    /// ordered by descending primary score.
    #[must_use]
    pub fn top_stepping_stone_programs(&self, limit: usize) -> Vec<Program> {
        if limit == 0 {
            return Vec::new();
        }
        let champ_id = self.progress.best_candidate_id;
        let mut pool: Vec<(&Program, f64)> = self
            .archive
            .all_programs()
            .filter(|p| {
                !p.migrant
                    && p.is_accepted()
                    && (p.acceptance == AcceptanceState::SteppingStone
                        || (p.acceptance == AcceptanceState::Champion
                            && p.generation >= 1
                            && Some(p.id) != champ_id))
            })
            .filter_map(|p| program_primary_score(p).map(|s| (p, s)))
            .collect();
        pool.sort_by(|(pa, sa), (pb, sb)| {
            sb.total_cmp(sa)
                .then_with(|| pb.generation.cmp(&pa.generation))
                .then_with(|| pa.id.cmp(&pb.id))
        });
        let mut seen_hashes = BTreeSet::new();
        let mut out = Vec::with_capacity(limit);
        for (prog, _) in pool {
            if seen_hashes.insert(prog.code_hash.clone()) {
                out.push(prog.clone());
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    /// Builds an actionable recombination prompt when `>= 2` distinct stepping stones exist.
    #[must_use]
    pub fn build_recombination_recommendation(&self, stones: &[Program]) -> Option<String> {
        if stones.len() < 2 {
            return None;
        }
        let a = &stones[0];
        let b = &stones[1];
        let target_gen = a.generation.max(b.generation).saturating_add(1).max(2);
        let para_a = a.paradigm.as_deref().unwrap_or("branch_a");
        let para_b = b.paradigm.as_deref().unwrap_or("branch_b");
        Some(format!(
            "recombine gen>={target_gen} crossover/gepa_merge from stepping stones {} ({para_a}) + {} ({para_b}) via parent_id + secondary_parent_ids",
            a.id, b.id
        ))
    }
}

impl EngineHandle {
    /// Returns pending Fast/Screen -> Confirm promotion candidates ordered by descending score.
    pub async fn pending_confirm_candidates(&self) -> Vec<ConfirmCandidateEntry> {
        self.inner.lock().await.pending_confirm_candidates()
    }

    /// Pops the highest-priority pending confirm candidate and persists the updated queue.
    pub async fn pop_next_confirm_candidate(&self) -> Result<Option<ConfirmCandidateEntry>> {
        let (popped, queue_json) = {
            let mut gov = self.inner.lock().await;
            let entry = gov.pop_next_confirm_candidate();
            let json = entry
                .as_ref()
                .map(|_| serde_json::to_value(&gov.confirm_queue))
                .transpose()?;
            (entry, json)
        };
        if let Some(val) = queue_json {
            let _ev = self
                .persistence
                .upsert_bandit_state(self.run_id.clone(), CONFIRM_QUEUE_STATE_KEY.to_owned(), val)
                .await?;
            self.refresh_loaded_db_stamp().await;
        }
        Ok(popped)
    }

    /// Returns up to `limit` distinct top stepping-stone parents for recombination guidance.
    pub async fn top_stepping_stones(&self, limit: usize) -> Vec<Program> {
        self.inner.lock().await.top_stepping_stone_programs(limit)
    }

    /// Returns a `gen >= 2` crossover/merge recommendation when `>= 2` distinct stepping stones exist.
    pub async fn recommended_recombination(&self) -> Option<String> {
        let gov = self.inner.lock().await;
        let stones = gov.top_stepping_stone_programs(3);
        gov.build_recombination_recommendation(&stones)
    }

    /// Returns a read-only snapshot of the online [`OperatorBandit`].
    pub async fn operator_bandit_snapshot(&self) -> OperatorBandit {
        self.inner.lock().await.operator_bandit().clone()
    }
}
