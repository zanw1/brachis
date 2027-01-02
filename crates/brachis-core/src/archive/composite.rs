//! `CompositeArchiveIndex` unifying MAP-Elites, Pareto frontier, and bounded elite views
//! over one canonical [`CandidateStore`]. Authoritative `MctsTree` lives in `UnifiedParentSelector`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::archive::pareto::{FrontierKey, FrontierType};
use crate::archive::{
    CandidateStore, IslandManager, MapElitesArchive, MigrationTopology, ParetoArchive,
    cmp_rank_key, has_code_duplicate, program_fitness, program_rank_key,
};
use crate::config::DatabaseConfig;
use crate::error::Result;
use crate::model::{
    AcceptanceState, AdmitOutcome, CandidateId, IslandId, IslandScope, MigrationMove,
    PopulationDescriptor, Program, RunId,
};
use crate::storage::sqlite::ParetoRow;
use crate::traits::ArchiveIndex;

/// Non-mutating preview of how admitting a program would interact with archive views.
#[derive(Debug, Clone, Copy, Default)]
pub struct AdmissionPreview {
    pub map_elites_accepted: bool,
    pub pareto_entered: bool,
    pub pareto_instance_entered: bool,
    pub is_island_best: bool,
    pub latency_regression_bin: bool,
}

/// Detailed outcome of admitting a program into all active views of [`CompositeArchiveIndex`].
#[derive(Debug, Clone)]
pub struct DetailedAdmitOutcome {
    pub outcome: AdmitOutcome,
    pub map_elites_accepted: bool,
    pub pareto_entered: bool,
    pub pareto_bucket_count: usize,
}

/// Deterministic per-island Quality-Diversity container kind (one primary container per island).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QdContainerKind {
    /// Structured behavioral-grid MAP-Elites archive.
    #[default]
    MapElites,
    /// Grid-free Dominated Novelty Search paired with Pareto frontier buckets.
    DnsPareto,
}

/// Declarative toggles for active views inside [`CompositeArchiveIndex`].
#[derive(Debug, Clone)]
pub struct ArchiveViewConfig {
    pub enable_map_elites: bool,
    pub enable_pareto: bool,
    pub frontier_type: FrontierType,
    pub enable_elite_archive: bool,
    pub elite_capacity: usize,
    pub migration_topology: MigrationTopology,
    pub seed: u64,
    /// Primary deterministic QD container assigned to each island (`MapElites` or `DnsPareto`).
    pub qd_container_kind: QdContainerKind,
}

impl Default for ArchiveViewConfig {
    fn default() -> Self {
        Self {
            enable_map_elites: true,
            enable_pareto: true,
            frontier_type: FrontierType::Hybrid,
            enable_elite_archive: true,
            elite_capacity: 100,
            migration_topology: MigrationTopology::OpenEvolveRing,
            seed: 42,
            qd_container_kind: QdContainerKind::MapElites,
        }
    }
}

/// Multi-view archive storing every [`Program`] exactly once in `store`.
#[derive(Debug)]
pub struct CompositeArchiveIndex {
    store: CandidateStore,
    feature_dimensions: Vec<String>,
    islands: IslandManager,
    map_elites: Option<MapElitesArchive>,
    pareto: Option<ParetoArchive>,
    elite_ids: BTreeSet<CandidateId>,
    elite_capacity: usize,
    enable_elite_archive: bool,
    best_program_id: Option<CandidateId>,
    island_best: Vec<Option<CandidateId>>,
    last_planned_iteration: AtomicU64,
    qd_container_kind: QdContainerKind,
}

impl CompositeArchiveIndex {
    /// Builds a composite archive from [`DatabaseConfig`] and [`ArchiveViewConfig`].
    #[must_use]
    pub fn new(db_cfg: &DatabaseConfig, view_cfg: ArchiveViewConfig) -> Self {
        let n = db_cfg.num_islands.max(1);
        Self {
            store: CandidateStore::new(),
            feature_dimensions: db_cfg.feature_dimensions.clone(),
            islands: IslandManager::new(
                n,
                view_cfg.migration_topology,
                db_cfg.migration_interval,
                db_cfg.migration_rate,
                view_cfg.seed,
            ),
            map_elites: view_cfg
                .enable_map_elites
                .then(|| MapElitesArchive::from_config(db_cfg)),
            pareto: view_cfg
                .enable_pareto
                .then(|| ParetoArchive::new(view_cfg.frontier_type)),
            elite_ids: BTreeSet::new(),
            elite_capacity: view_cfg.elite_capacity.max(1),
            enable_elite_archive: view_cfg.enable_elite_archive,
            best_program_id: None,
            island_best: vec![None; n],
            last_planned_iteration: AtomicU64::new(0),
            qd_container_kind: view_cfg.qd_container_kind,
        }
    }

    /// Returns the deterministic primary [`QdContainerKind`] governing islands in this archive.
    #[must_use]
    pub const fn qd_container_kind(&self) -> QdContainerKind {
        self.qd_container_kind
    }

    /// Returns the deterministic [`QdContainerKind`] assigned to `island_id`.
    #[must_use]
    pub const fn island_qd_container(&self, _island_id: IslandId) -> QdContainerKind {
        self.qd_container_kind
    }

    // --- Encapsulated accessors (C-STRUCT-PRIVATE) ---

    /// Returns the canonical program store.
    #[must_use]
    pub fn store(&self) -> &CandidateStore {
        &self.store
    }
    /// Returns the number of stored programs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.store.len()
    }
    /// Returns `true` when no programs are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }
    /// Returns the configured behavioral feature dimensions.
    #[must_use]
    pub fn feature_dimensions(&self) -> &[String] {
        &self.feature_dimensions
    }
    /// Returns the island manager.
    #[must_use]
    pub fn islands(&self) -> &IslandManager {
        &self.islands
    }
    /// Mutably borrows the island manager.
    pub fn islands_mut(&mut self) -> &mut IslandManager {
        &mut self.islands
    }
    /// Updates live migration fraction across both island manager and MAP-Elites view.
    pub fn set_migration_rate(&mut self, rate: f64) {
        self.islands.set_migration_rate(rate);
        if let Some(me) = self.map_elites.as_mut() {
            me.set_migration_rate(rate);
        }
    }
    /// Returns the number of active islands.
    #[must_use]
    pub fn num_islands(&self) -> usize {
        self.islands.num_islands()
    }
    /// Returns the MAP-Elites view when enabled.
    #[must_use]
    pub fn map_elites(&self) -> Option<&MapElitesArchive> {
        self.map_elites.as_ref()
    }
    /// Mutably borrows the MAP-Elites view when enabled.
    pub fn map_elites_mut(&mut self) -> Option<&mut MapElitesArchive> {
        self.map_elites.as_mut()
    }
    /// Returns the Pareto frontier view when enabled.
    #[must_use]
    pub fn pareto(&self) -> Option<&ParetoArchive> {
        self.pareto.as_ref()
    }
    /// Mutably borrows the Pareto frontier view when enabled.
    pub fn pareto_mut(&mut self) -> Option<&mut ParetoArchive> {
        self.pareto.as_mut()
    }
    /// Returns the tracked global champion / archive best candidate ID.
    #[must_use]
    pub const fn best_program_id(&self) -> Option<CandidateId> {
        self.best_program_id
    }
    /// Synchronizes `best_program_id` with an authoritative champion ID (e.g. on run reopen).
    pub fn set_best_program_id(&mut self, id: Option<CandidateId>) {
        self.best_program_id = id;
        if let Some(me) = &mut self.map_elites {
            me.set_best_program_id(id);
        }
    }
    /// Returns per-island best candidate IDs.
    #[must_use]
    pub fn island_best(&self) -> &[Option<CandidateId>] {
        &self.island_best
    }

    /// Returns IDs belonging to the bounded elite view (derived lazily from the canonical store
    /// when a primary MAP-Elites grid is active to avoid duplicate state maintenance).
    #[must_use]
    pub fn elite_member_ids(&self) -> Vec<CandidateId> {
        if !self.elite_ids.is_empty() || self.map_elites.is_none() {
            return self.elite_ids.iter().copied().collect();
        }
        let mut ranked: Vec<(CandidateId, (u8, f64))> = self
            .store
            .iter()
            .map(|(id, p)| (*id, program_rank_key(p, &self.feature_dimensions)))
            .collect();
        ranked.sort_by(|a, b| cmp_rank_key(b.1, a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(self.elite_capacity);
        let mut ids: Vec<CandidateId> = ranked.into_iter().map(|(id, _)| id).collect();
        ids.sort();
        ids
    }
    /// Returns Pareto-frequency map $f[\Phi]$ when enabled.
    #[must_use]
    pub fn pareto_frequencies(&self) -> BTreeMap<CandidateId, usize> {
        self.pareto
            .as_ref()
            .map(ParetoArchive::frequencies)
            .unwrap_or_default()
    }
    /// Returns deduplicated sorted Pareto-frontier candidate IDs.
    #[must_use]
    pub fn pareto_frontier_ids(&self) -> Vec<CandidateId> {
        self.pareto
            .as_ref()
            .map(ParetoArchive::dominators)
            .unwrap_or_default()
    }

    /// Finds `(p1, p2, common_ancestor)` triplets among Pareto-frontier programs via `parent_id` chains.
    pub fn pareto_merge_candidates(&self) -> Vec<(CandidateId, CandidateId, CandidateId)> {
        let mut frontier = self.pareto_frontier_ids();
        let rank_of = |id: &CandidateId| {
            self.store.get(id).map_or((0, f64::NEG_INFINITY), |p| {
                program_rank_key(p, &self.feature_dimensions)
            })
        };
        frontier.sort_by(|a, b| cmp_rank_key(rank_of(b), rank_of(a)).then_with(|| a.cmp(b)));
        let chains: Vec<(CandidateId, Vec<CandidateId>)> = frontier
            .into_iter()
            .map(|id| {
                let (mut chain, mut seen, mut cur) = (
                    Vec::new(),
                    HashSet::new(),
                    self.store.get(&id).and_then(|p| p.parent_id),
                );
                while let Some(pid) = cur
                    && chain.len() < 64
                    && seen.insert(pid)
                {
                    chain.push(pid);
                    cur = self.store.get(&pid).and_then(|p| p.parent_id);
                }
                (id, chain)
            })
            .collect();
        let mut out = Vec::new();
        for (i, (p1, c1)) in chains.iter().enumerate() {
            if c1.is_empty() {
                continue;
            }
            let s1: HashSet<CandidateId> = c1.iter().copied().collect();
            for (p2, c2) in chains.iter().skip(i + 1) {
                if let Some(&anc) = c2
                    .iter()
                    .find(|&&a| a != *p1 && a != *p2 && s1.contains(&a))
                {
                    out.push((*p1, *p2, anc));
                }
            }
        }
        out
    }

    /// Returns member IDs for one island.
    #[must_use]
    pub fn island_member_ids(&self, id: IslandId) -> Vec<CandidateId> {
        self.islands
            .island_members(id.index())
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default()
    }
    /// Iterates over all canonically stored programs.
    pub fn all_programs(&self) -> impl Iterator<Item = &Program> {
        self.store.values()
    }

    /// Increments `offspring_count` on `parent_id` across canonical store and MAP-Elites views.
    pub fn increment_offspring_count(&mut self, parent_id: CandidateId) -> bool {
        let mut updated = false;
        if let Some(parent) = self.store.get_mut(&parent_id) {
            parent.offspring_count = parent.offspring_count.saturating_add(1);
            updated = true;
        }
        if let Some(me) = &mut self.map_elites {
            me.increment_offspring_count(parent_id);
        }
        updated
    }

    /// Clears cached `sample_stats` and `paired_baseline_samples` on `id` after an anchor drift
    /// recalibration so future unpaired checks cannot mix post-drift runs with stale baselines.
    pub fn clear_program_sample_stats(&mut self, id: CandidateId) -> bool {
        let Some(prog) = self.store.get_mut(&id) else {
            return false;
        };
        let Some(report) = prog.eval_report.as_mut() else {
            return false;
        };
        let had_data = !report.measurements.sample_stats.is_empty()
            || !report.measurements.paired_baseline_samples.is_empty();
        report.measurements.sample_stats.clear();
        report.measurements.paired_baseline_samples.clear();
        had_data
    }

    /// Snapshots the active Pareto frontier as persisted [`ParetoRow`] entries for `run_id`.
    #[must_use]
    pub fn pareto_frontier_rows(&self, run_id: &RunId) -> Option<(String, Vec<ParetoRow>)> {
        let pareto = self.pareto.as_ref()?;
        let frontier_type = match pareto.frontier_type() {
            FrontierType::Instance => "instance",
            FrontierType::Objective => "objective",
            FrontierType::Hybrid => "hybrid",
            FrontierType::Cartesian => "cartesian",
        }
        .to_owned();
        let now = chrono::Utc::now();
        let mut rows = Vec::new();
        for (fkey, ids) in pareto.frontier_mapping() {
            let key_str = match fkey {
                FrontierKey::Instance(k) => format!("instance:{k}"),
                FrontierKey::Objective(k) => format!("objective:{k}"),
                FrontierKey::Cartesian(i, o) => format!("cartesian:{i}:{o}"),
            };
            for cid in ids {
                let Some(prog) = self.store.get(&cid) else {
                    continue;
                };
                let score = prog
                    .eval_report
                    .as_ref()
                    .and_then(|r| r.primary_score)
                    .or_else(|| prog.metrics.get("combined_score").copied())
                    .filter(|s| s.is_finite());
                let mut obj_vals: BTreeMap<String, f64> = prog
                    .metrics
                    .iter()
                    .filter(|(_, v)| v.is_finite())
                    .map(|(k, &v)| (k.clone(), v))
                    .collect();
                if let Some(rep) = &prog.eval_report {
                    for (k, &v) in &rep.measurements.per_task_scores {
                        if v.is_finite() {
                            obj_vals.insert(format!("task:{k}"), v);
                        }
                    }
                }
                rows.push(ParetoRow {
                    run_id: run_id.clone(),
                    frontier_type: frontier_type.clone(),
                    frontier_key: key_str.clone(),
                    candidate_id: cid,
                    score,
                    objective_values: obj_vals,
                    updated_at: now,
                });
            }
        }
        Some((frontier_type, rows))
    }

    /// Non-mutating preview checking whether `program` would win a MAP-Elites cell, enter the
    /// Pareto frontier, or establish a new island best without mutating any archive view.
    pub fn preview_admission(&self, program: &Program) -> Result<AdmissionPreview> {
        self.preview_admission_with_options(program, None, None)
    }

    /// Non-mutating admission preview checking instance Pareto gains against `pareto_rel_margin`
    /// and blocking MAP-Elites bins created solely by slower minimize-objective features.
    pub fn preview_admission_with_options(
        &self,
        program: &Program,
        reference: Option<&Program>,
        pareto_rel_margin: Option<f64>,
    ) -> Result<AdmissionPreview> {
        let idx = program.island_id.index() % self.islands.num_islands().max(1);
        let rank = program_rank_key(program, &self.feature_dimensions);
        let map_elites_accepted = match &self.map_elites {
            Some(me) => me.would_accept(program)?,
            None => false,
        };
        let latency_regression_bin = match (&self.map_elites, reference) {
            (Some(me), Some(ref_prog)) => me.is_solely_slower_minimize_bin(program, ref_prog),
            _ => false,
        };
        let per_task = program
            .eval_report
            .as_ref()
            .map(|r| r.measurements.per_task_scores.clone())
            .unwrap_or_default();
        let objs = program
            .eval_report
            .as_ref()
            .map(|r| r.measurements.scalar_scores.clone())
            .unwrap_or_else(|| program.metrics.clone());
        let (pareto_entered, pareto_instance_entered) = match &self.pareto {
            Some(p) => {
                let margin = pareto_rel_margin.unwrap_or_else(|| p.rel_margin());
                (
                    p.would_enter_with_margin(&per_task, &objs, margin),
                    p.would_enter_instance(&per_task, margin),
                )
            }
            None => (false, false),
        };
        let is_island_best = self
            .island_best
            .get(idx)
            .copied()
            .flatten()
            .and_then(|bid| self.store.get(&bid))
            .is_none_or(|inc| {
                cmp_rank_key(rank, program_rank_key(inc, &self.feature_dimensions)).is_gt()
            });
        Ok(AdmissionPreview {
            map_elites_accepted,
            pareto_entered,
            pareto_instance_entered,
            is_island_best,
            latency_regression_bin,
        })
    }

    /// Admits `program` and returns separate MAP-Elites and Pareto admission signals.
    pub fn admit_detailed(&mut self, mut program: Program) -> Result<DetailedAdmitOutcome> {
        let idx = program.island_id.index() % self.islands.num_islands().max(1);
        program.island_id = IslandId::new(idx);
        let (id, generation) = (program.id, program.generation);
        let agg = program_fitness(&program, &self.feature_dimensions);
        let rank = program_rank_key(&program, &self.feature_dimensions);
        let per_task = program
            .eval_report
            .as_ref()
            .map(|r| r.measurements.per_task_scores.clone())
            .unwrap_or_default();
        let objs = program
            .eval_report
            .as_ref()
            .map(|r| r.measurements.scalar_scores.clone())
            .unwrap_or_else(|| program.metrics.clone());
        let (me_out, cell_key) = if let Some(me) = &mut self.map_elites {
            let out = me.admit(program.clone())?;
            let ck = out.cell_key.clone();
            (Some(out), ck)
        } else {
            (None, None)
        };

        let acceptance_state = program.acceptance;
        self.store.insert(id, program);
        self.islands.insert(IslandId::new(idx), id, generation);
        // Avoid double-maintaining a separate elite_ids store when a primary QD grid is active.
        if self.enable_elite_archive && self.map_elites.is_none() {
            self.update_elite_view(id, rank);
        }
        let pareto_entered = self
            .pareto
            .as_mut()
            .is_some_and(|p| p.update_candidate(id, agg, &per_task, &objs, None));
        let pareto_bucket_count = self
            .pareto
            .as_ref()
            .map_or(0, |p| p.frontier_mapping().len());
        if self.island_best.len() <= idx {
            self.island_best.resize(idx + 1, None);
        }
        // Keep `best_program_id` aligned with Champion promotion so non-Full stepping stones
        // never split-brain `archive.best_program_id()` vs `progress.best_candidate_id`.
        let is_global_best = match acceptance_state {
            AcceptanceState::Champion => update_best(
                &self.store,
                &self.feature_dimensions,
                &mut self.best_program_id,
                id,
                rank,
            ),
            AcceptanceState::Pending => {
                let incumbent_is_champion = self
                    .best_program_id
                    .and_then(|bid| self.store.get(&bid))
                    .is_some_and(|p| p.acceptance.is_champion());
                if incumbent_is_champion {
                    false
                } else {
                    update_best(
                        &self.store,
                        &self.feature_dimensions,
                        &mut self.best_program_id,
                        id,
                        rank,
                    )
                }
            }
            AcceptanceState::SteppingStone | AcceptanceState::Rejected => false,
        };
        let is_island_best = update_best(
            &self.store,
            &self.feature_dimensions,
            &mut self.island_best[idx],
            id,
            rank,
        );
        let map_elites_accepted = me_out.as_ref().is_some_and(|o| o.accepted);
        let accepted =
            me_out.as_ref().is_none_or(|o| o.accepted) || pareto_entered || is_global_best;
        let outcome = AdmitOutcome {
            accepted,
            replaced_id: me_out.and_then(|o| o.replaced_id),
            cell_key,
            island_id: IslandId::new(idx),
            is_island_best,
            is_global_best,
            reason: if accepted {
                format!("admitted (score={agg:.4}, pareto={pareto_entered})")
            } else {
                format!("retained existing view elites (score={agg:.4})")
            },
        };
        Ok(DetailedAdmitOutcome {
            outcome,
            map_elites_accepted,
            pareto_entered,
            pareto_bucket_count,
        })
    }

    /// Applies planned migrations and returns every newly cloned migrant program for atomic persistence.
    pub fn apply_migrations_returning(
        &mut self,
        moves: &[MigrationMove],
    ) -> Result<Vec<(Program, Option<String>, MigrationMove)>> {
        let mut created = Vec::new();
        for mv in moves {
            let Some(src) = self.store.get(&mv.candidate_id).cloned() else {
                continue;
            };
            let dst = mv.to_island.index();
            let Some(dst_members) = self.islands.island_members(dst) else {
                continue;
            };
            if src.migrant || has_code_duplicate(&self.store, dst_members, &src.code) {
                continue;
            }
            let mut copy = src;
            copy.id = CandidateId::new();
            copy.parent_id = Some(mv.candidate_id);
            copy.island_id = mv.to_island;
            copy.migrant = true;
            copy.offspring_count = 0;
            copy.migrated_from_island = Some(mv.from_island);
            copy.migration_reason = Some(mv.reason.clone());
            let detail = self.admit_detailed(copy.clone())?;
            created.push((copy, detail.outcome.cell_key, mv.clone()));
        }
        let planned = self.last_planned_iteration.load(Ordering::Relaxed);
        let cur_last = self.islands.last_migration_iteration();
        self.islands
            .set_last_migration_iteration(cur_last.max(planned));
        Ok(created)
    }

    /// Plans an urgency/divergence migration wave bypassing the periodic interval timer.
    pub fn plan_migrations_urgent(&self, iteration: u64, reason: &str) -> Vec<MigrationMove> {
        self.last_planned_iteration
            .store(iteration, Ordering::Relaxed);
        let mut mgr = self.islands.clone();
        mgr.plan_migrations_forced(&self.store, &self.feature_dimensions, reason)
            .moves
    }

    /// Spawns a new island keeping `islands`, `island_best`, and `map_elites` in sync.
    pub fn spawn_island(&mut self, iteration: u64) -> IslandId {
        self.spawn_island_seeded(iteration, &[])
    }

    /// Spawns a new island seeded with high-novelty DNS stepping stones.
    pub fn spawn_island_seeded(&mut self, iteration: u64, seeds: &[CandidateId]) -> IslandId {
        let id = self.islands.spawn_island_seeded(iteration, seeds);
        let n = self.islands.num_islands();
        if self.island_best.len() < n {
            self.island_best.resize(n, None);
        }
        if let Some(me) = &mut self.map_elites {
            while me.num_islands() < n {
                let _new_island = me.add_island();
            }
        }
        id
    }

    fn update_elite_view(&mut self, id: CandidateId, rank_new: (u8, f64)) {
        if self.elite_ids.contains(&id) {
            return;
        }
        if self.elite_ids.len() < self.elite_capacity {
            self.elite_ids.insert(id);
            return;
        }
        let worst = self
            .elite_ids
            .iter()
            .filter_map(|eid| {
                self.store
                    .get(eid)
                    .map(|p| (*eid, program_rank_key(p, &self.feature_dimensions)))
            })
            .min_by(|a, b| cmp_rank_key(a.1, b.1));
        if let Some((wid, wr)) = worst
            && cmp_rank_key(rank_new, wr).is_gt()
        {
            self.elite_ids.remove(&wid);
            self.elite_ids.insert(id);
        }
    }
}

fn update_best(
    store: &CandidateStore,
    dims: &[String],
    slot: &mut Option<CandidateId>,
    id: CandidateId,
    rank: (u8, f64),
) -> bool {
    let beats = slot
        .and_then(|bid| store.get(&bid))
        .is_none_or(|p| cmp_rank_key(rank, program_rank_key(p, dims)).is_gt());
    if beats {
        *slot = Some(id);
    }
    beats
}

impl ArchiveIndex for CompositeArchiveIndex {
    fn admit(&mut self, program: Program) -> Result<AdmitOutcome> {
        Ok(self.admit_detailed(program)?.outcome)
    }

    fn get(&self, id: CandidateId) -> Option<&Program> {
        self.store.get(&id)
    }

    fn top_k(&self, scope: &IslandScope, k: usize) -> Vec<&Program> {
        if k == 0 {
            return Vec::new();
        }
        let mut progs: Vec<&Program> = match scope {
            IslandScope::Global => self.store.values().collect(),
            IslandScope::Single(i) => self
                .islands
                .island_members(i.index())
                .into_iter()
                .flatten()
                .filter_map(|id| self.store.get(id))
                .collect(),
            IslandScope::Subset(ids) => {
                let mut seen = BTreeSet::new();
                ids.iter()
                    .filter_map(|i| self.islands.island_members(i.index()))
                    .flatten()
                    .filter(|id| seen.insert(**id))
                    .filter_map(|id| self.store.get(id))
                    .collect()
            }
        };
        progs.sort_by(|a, b| {
            cmp_rank_key(
                program_rank_key(b, &self.feature_dimensions),
                program_rank_key(a, &self.feature_dimensions),
            )
        });
        progs.truncate(k);
        progs
    }

    fn populations(&self) -> Vec<PopulationDescriptor> {
        if let Some(me) = &self.map_elites {
            return me.populations();
        }
        (0..self.islands.num_islands())
            .map(|i| {
                let mem: Vec<&Program> = self
                    .islands
                    .island_members(i)
                    .into_iter()
                    .flatten()
                    .filter_map(|id| self.store.get(id))
                    .collect();
                let sc: Vec<f64> = mem
                    .iter()
                    .map(|p| program_fitness(p, &self.feature_dimensions))
                    .filter(|s| s.is_finite())
                    .collect();
                PopulationDescriptor {
                    island_id: IslandId::new(i),
                    size: mem.len(),
                    generation: self
                        .islands
                        .island_generations()
                        .get(i)
                        .copied()
                        .unwrap_or(0),
                    best_score: sc.iter().copied().reduce(f64::max),
                    mean_score: (!sc.is_empty()).then(|| sc.iter().sum::<f64>() / sc.len() as f64),
                    diversity: None,
                    stagnation_steps: 0,
                    archive_fill_ratio: 0.0,
                }
            })
            .collect()
    }

    fn plan_migrations(&self, iteration: u64) -> Vec<MigrationMove> {
        self.last_planned_iteration
            .store(iteration, Ordering::Relaxed);
        let mut mgr = self.islands.clone();
        mgr.plan_migrations(&self.store, &self.feature_dimensions, iteration)
            .moves
    }

    fn apply_migrations(&mut self, moves: &[MigrationMove]) -> Result<()> {
        let _applied = self.apply_migrations_returning(moves)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RunId;
    use chrono::Utc;

    fn mk_prog(
        island: usize,
        parent_id: Option<CandidateId>,
        code: &str,
        m: BTreeMap<String, f64>,
    ) -> Program {
        Program {
            id: CandidateId::new(),
            run_id: RunId::from_slug("r"),
            parent_id,
            secondary_parent_ids: vec![],
            island_id: IslandId::new(island),
            generation: 0,
            iteration_found: 0,
            code: code.to_owned(),
            language: "rust".to_owned(),
            code_hash: crate::code::code_sha256(code),
            git_oid: None,
            metrics: m,
            features: BTreeMap::new(),
            eval_report: None,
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
    fn composite_maintains_map_elites_pareto_merge_and_island_sync() {
        let mut comp = CompositeArchiveIndex::new(
            &DatabaseConfig {
                num_islands: 2,
                ..DatabaseConfig::default()
            },
            ArchiveViewConfig::default(),
        );
        let root = mk_prog(
            0,
            None,
            "fn r() {}",
            BTreeMap::from([("combined_score".into(), 1.0)]),
        );
        let root_id = root.id;
        comp.admit(root).unwrap();
        let a = mk_prog(
            0,
            Some(root_id),
            "fn a() {}",
            BTreeMap::from([
                ("combined_score".into(), 2.0),
                ("acc".into(), 1.0),
                ("spd".into(), 0.2),
            ]),
        );
        let b = mk_prog(
            1,
            Some(root_id),
            "fn b() {}",
            BTreeMap::from([
                ("combined_score".into(), 2.0),
                ("acc".into(), 0.2),
                ("spd".into(), 1.0),
            ]),
        );
        let (aid, bid) = (a.id, b.id);
        comp.admit(a).unwrap();
        comp.admit(b).unwrap();
        assert_eq!(comp.store.len(), 3);
        assert_eq!(comp.elite_member_ids().len(), 3);
        assert!(!comp.pareto_frequencies().is_empty());
        assert_eq!(comp.pareto_frontier_ids().len(), 2);
        let triplets = comp.pareto_merge_candidates();
        assert_eq!(triplets.len(), 1);
        assert_eq!(triplets[0].2, root_id);
        assert!(
            (triplets[0].0 == aid && triplets[0].1 == bid)
                || (triplets[0].0 == bid && triplets[0].1 == aid)
        );
        assert_eq!(comp.spawn_island(5).index(), 2);
        assert_eq!(comp.islands().num_islands(), comp.island_best().len());
        assert_eq!(comp.map_elites().unwrap().num_islands(), 3);
    }
}
