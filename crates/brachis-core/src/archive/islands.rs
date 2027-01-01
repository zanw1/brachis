//! Cross-island population management unifying OpenEvolve bidirectional ring,
//! AdaEvolve unidirectional ring (no target UCB credit), Shinka elitist migration,
//! and dynamic island spawning.

use std::collections::{BTreeMap, BTreeSet};

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::archive::{CandidateStore, cmp_rank_key, has_code_duplicate, program_rank_key};
use crate::model::{CandidateId, IslandId, MigrationMove, Program};

/// Cross-island migration strategy matching upstream semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigrationTopology {
    OpenEvolveRing,
    AdaEvolveRing,
    ShinkaElitist { protect_island_best: bool },
}

/// Planned migration batch annotated with whether destination UCB stats should ignore credit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrationPlan {
    pub moves: Vec<MigrationMove>,
    pub suppress_target_ucb_credit: bool,
}

/// Manages island memberships, migration planning, and dynamic island spawning.
#[derive(Debug, Clone)]
pub struct IslandManager {
    topology: MigrationTopology,
    islands: Vec<BTreeSet<CandidateId>>,
    island_generations: Vec<u64>,
    island_eval_counts: Vec<u64>,
    migration_interval: u64,
    migration_rate: f64,
    max_islands: usize,
    spawn_threshold_g: f64,
    spawn_cooldown: u64,
    last_spawn_iteration: u64,
    last_migration_iteration: u64,
    rng: ChaCha8Rng,
}

impl IslandManager {
    /// Creates an island manager with `num_islands` empty islands and deterministic seed.
    #[must_use]
    pub fn new(
        num_islands: usize,
        topology: MigrationTopology,
        migration_interval: u64,
        migration_rate: f64,
        seed: u64,
    ) -> Self {
        let count = num_islands.max(1);
        Self {
            topology,
            islands: vec![BTreeSet::new(); count],
            island_generations: vec![0; count],
            island_eval_counts: vec![0; count],
            migration_interval,
            migration_rate,
            max_islands: count.max(8),
            spawn_threshold_g: 1e-4,
            spawn_cooldown: 50,
            last_spawn_iteration: 0,
            last_migration_iteration: 0,
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    // --- Encapsulated accessors & mutators (C-STRUCT-PRIVATE) ---

    /// Returns the active cross-island migration topology.
    #[must_use]
    pub const fn topology(&self) -> MigrationTopology {
        self.topology
    }
    /// Returns member sets for all active islands.
    #[must_use]
    pub fn islands(&self) -> &[BTreeSet<CandidateId>] {
        &self.islands
    }
    /// Returns member IDs for one island index, if in bounds.
    #[must_use]
    pub fn island_members(&self, index: usize) -> Option<&BTreeSet<CandidateId>> {
        self.islands.get(index)
    }
    /// Returns per-island maximum generation numbers.
    #[must_use]
    pub fn island_generations(&self) -> &[u64] {
        &self.island_generations
    }
    /// Returns the configured migration interval.
    #[must_use]
    pub const fn migration_interval(&self) -> u64 {
        self.migration_interval
    }
    /// Returns the configured migration fraction.
    #[must_use]
    pub const fn migration_rate(&self) -> f64 {
        self.migration_rate
    }
    /// Updates the live migration fraction clamped to `[0.0, 1.0]`.
    pub fn set_migration_rate(&mut self, rate: f64) {
        if rate.is_finite() {
            self.migration_rate = rate.clamp(0.0, 1.0);
        }
    }
    /// Returns the maximum permitted island count.
    #[must_use]
    pub const fn max_islands(&self) -> usize {
        self.max_islands
    }
    /// Updates the maximum permitted island count.
    pub fn set_max_islands(&mut self, max_islands: usize) {
        self.max_islands = max_islands.max(self.islands.len());
    }
    /// Returns the iteration when the most recent migration ran.
    #[must_use]
    pub const fn last_migration_iteration(&self) -> u64 {
        self.last_migration_iteration
    }
    /// Records the iteration of the most recently applied migration.
    pub fn set_last_migration_iteration(&mut self, iteration: u64) {
        self.last_migration_iteration = iteration;
    }
    /// Configures the `G_t` signal threshold used by [`Self::should_spawn_island`].
    pub fn set_spawn_threshold_g(&mut self, threshold: f64) {
        self.spawn_threshold_g = threshold;
    }
    /// Configures the spawn cooldown interval in iterations.
    pub fn set_spawn_cooldown(&mut self, cooldown: u64) {
        self.spawn_cooldown = cooldown;
    }

    /// Registers `candidate_id` on `island_id`, growing island slots if needed.
    pub fn insert(&mut self, island_id: IslandId, cid: CandidateId, generation: u64) {
        self.insert_program(island_id, cid, generation, false);
    }

    /// Registers `candidate_id` on `island_id` while excluding migrated clones (`is_migrant == true`)
    /// from local generation and evaluation counters.
    pub fn insert_program(
        &mut self,
        island_id: IslandId,
        cid: CandidateId,
        generation: u64,
        is_migrant: bool,
    ) {
        let idx = island_id.index();
        while self.islands.len() <= idx {
            self.islands.push(BTreeSet::new());
            self.island_generations.push(0);
            self.island_eval_counts.push(0);
        }
        let _inserted = self.islands[idx].insert(cid);
        if !is_migrant {
            self.island_generations[idx] = self.island_generations[idx].max(generation);
        }
    }

    /// Records a local evaluation on `island_id`, ignoring migrated clones (`is_migrant == true`).
    pub fn record_evaluation(&mut self, island_id: IslandId, is_migrant: bool) {
        if is_migrant {
            return;
        }
        let idx = island_id.index();
        while self.island_eval_counts.len() <= idx {
            self.island_eval_counts.push(0);
        }
        self.island_eval_counts[idx] = self.island_eval_counts[idx].saturating_add(1);
    }

    /// Returns non-migrant local evaluation counts per island.
    #[must_use]
    pub fn island_eval_counts(&self) -> &[u64] {
        &self.island_eval_counts
    }

    /// Returns total non-migrant local evaluations across all islands.
    #[must_use]
    pub fn total_non_migrant_evaluations(&self) -> u64 {
        self.island_eval_counts.iter().copied().sum()
    }

    /// Returns per-island member counts excluding migrated clones (`program.migrant == true`).
    #[must_use]
    pub fn non_migrant_sizes(&self, store: &CandidateStore) -> BTreeMap<IslandId, usize> {
        self.islands
            .iter()
            .enumerate()
            .map(|(i, members)| {
                let count = members
                    .iter()
                    .filter_map(|id| store.get(id))
                    .filter(|p| !p.migrant)
                    .count();
                (IslandId::new(i), count)
            })
            .collect()
    }

    /// Removes `candidate_id` from all islands.
    pub fn remove(&mut self, cid: CandidateId) {
        for island in &mut self.islands {
            island.remove(&cid);
        }
    }

    /// Returns the number of active islands.
    #[inline]
    #[must_use]
    pub fn num_islands(&self) -> usize {
        self.islands.len()
    }

    /// Returns true if all `G_t^(k) <= spawn_threshold_g` past cooldown.
    #[must_use]
    pub fn should_spawn_island(&self, signals_g: &[f64], iteration: u64) -> bool {
        if self.islands.len() >= self.max_islands || signals_g.is_empty() {
            return false;
        }
        if self.last_spawn_iteration > 0
            && iteration.saturating_sub(self.last_spawn_iteration) < self.spawn_cooldown
        {
            return false;
        }
        signals_g
            .iter()
            .all(|&g| g.is_finite() && g <= self.spawn_threshold_g)
    }

    /// Spawns a new island and records `iteration`.
    pub fn spawn_island(&mut self, iteration: u64) -> IslandId {
        let id = IslandId::new(self.islands.len());
        self.islands.push(BTreeSet::new());
        self.island_generations.push(0);
        self.island_eval_counts.push(0);
        self.last_spawn_iteration = iteration;
        id
    }

    /// Spawns a new island pre-seeded with diverse high-novelty DNS stepping stones.
    pub fn spawn_island_seeded(&mut self, iteration: u64, seeds: &[CandidateId]) -> IslandId {
        let id = self.spawn_island(iteration);
        if let Some(bucket) = self.islands.get_mut(id.index()) {
            for &cid in seeds {
                bucket.insert(cid);
            }
        }
        id
    }

    /// Plans a snapshot migration batch without mutating island state mid-scan.
    pub fn plan_migrations(
        &mut self,
        store: &CandidateStore,
        dims: &[String],
        iteration: u64,
    ) -> MigrationPlan {
        let n = self.islands.len();
        let suppress = matches!(self.topology, MigrationTopology::AdaEvolveRing);
        let due = iteration == 0
            || iteration.saturating_sub(self.last_migration_iteration) >= self.migration_interval;
        if n < 2 || self.migration_rate <= 0.0 || self.migration_interval == 0 || !due {
            return MigrationPlan {
                moves: Vec::new(),
                suppress_target_ucb_credit: suppress,
            };
        }
        self.plan_migrations_inner(store, dims, suppress, None)
    }

    /// Plans an immediate urgency/divergence cross-island migration bypassing the fixed interval
    /// timer while still deduplicating against destination island members.
    pub fn plan_migrations_forced(
        &mut self,
        store: &CandidateStore,
        dims: &[String],
        reason_tag: &str,
    ) -> MigrationPlan {
        let n = self.islands.len();
        let suppress = matches!(self.topology, MigrationTopology::AdaEvolveRing);
        if n < 2 || self.migration_rate <= 0.0 {
            return MigrationPlan {
                moves: Vec::new(),
                suppress_target_ucb_credit: suppress,
            };
        }
        self.plan_migrations_inner(store, dims, suppress, Some(reason_tag))
    }

    fn plan_migrations_inner(
        &mut self,
        store: &CandidateStore,
        dims: &[String],
        suppress: bool,
        forced_reason: Option<&str>,
    ) -> MigrationPlan {
        let n = self.islands.len();
        let (mut moves, mut chosen) = (Vec::new(), BTreeSet::new());
        let is_shinka = matches!(self.topology, MigrationTopology::ShinkaElitist { .. });
        for i in 0..n {
            let mut eligible: Vec<&Program> = self.islands[i]
                .iter()
                .filter_map(|id| store.get(id))
                .filter(|p| {
                    !p.migrant && (forced_reason.is_some() || !is_shinka || p.generation > 0)
                })
                .collect();
            if eligible.is_empty() {
                continue;
            }
            eligible
                .sort_by(|a, b| cmp_rank_key(program_rank_key(b, dims), program_rank_key(a, dims)));
            let k = ((eligible.len() as f64 * self.migration_rate) as usize).max(1);
            let push = |out: &mut Vec<MigrationMove>, p: &Program, dst: usize, reason: &str| {
                if dst != i && !has_code_duplicate(store, &self.islands[dst], &p.code) {
                    out.push(MigrationMove {
                        candidate_id: p.id,
                        from_island: IslandId::new(i),
                        to_island: IslandId::new(dst),
                        reason: forced_reason.unwrap_or(reason).to_owned(),
                    });
                }
            };
            if forced_reason.is_some() {
                // Route each island's top elite into the fusion island (last) and next ring neighbor.
                let fusion_dst = n - 1;
                let ring_dst = (i + 1) % n;
                for p in eligible.into_iter().take(k) {
                    if i != fusion_dst {
                        push(&mut moves, p, fusion_dst, "adaptive_fusion");
                    }
                    if ring_dst != fusion_dst {
                        push(&mut moves, p, ring_dst, "adaptive_ring");
                    }
                }
                continue;
            }
            match self.topology {
                MigrationTopology::OpenEvolveRing => {
                    for p in eligible.into_iter().take(k) {
                        for dst in [(i + 1) % n, (i + n - 1) % n] {
                            push(&mut moves, p, dst, "openevolve_ring");
                        }
                    }
                }
                MigrationTopology::AdaEvolveRing => {
                    for p in eligible.into_iter().take(k) {
                        push(&mut moves, p, (i + 1) % n, "adaevolve_ring_no_ucb_credit");
                    }
                }
                MigrationTopology::ShinkaElitist {
                    protect_island_best,
                } => {
                    if eligible.len() <= 1 && protect_island_best {
                        continue;
                    }
                    let pool = &eligible[usize::from(protect_island_best)..];
                    if pool.is_empty() {
                        continue;
                    }
                    let mut idx: Vec<usize> = (0..pool.len()).collect();
                    for pos in 0..idx.len() {
                        let sw = pos + self.rng.random_range(0..(idx.len() - pos));
                        idx.swap(pos, sw);
                    }
                    let dests: Vec<usize> = (0..n).filter(|&d| d != i).collect();
                    for j in idx.into_iter().take(k.min(pool.len())) {
                        if chosen.insert(pool[j].id) {
                            push(
                                &mut moves,
                                pool[j],
                                dests[self.rng.random_range(0..dests.len())],
                                "shinka_elitist",
                            );
                        }
                    }
                }
            }
        }
        MigrationPlan {
            moves,
            suppress_target_ucb_credit: suppress,
        }
    }

    /// Returns per-island population sizes as a map.
    pub fn sizes(&self) -> BTreeMap<IslandId, usize> {
        self.islands
            .iter()
            .enumerate()
            .map(|(i, s)| (IslandId::new(i), s.len()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RunId;
    use chrono::Utc;

    fn mk_prog(island: usize, code: &str, score: f64, generation: u64, migrant: bool) -> Program {
        Program {
            id: CandidateId::new(),
            run_id: RunId::from_slug("test"),
            parent_id: None,
            secondary_parent_ids: vec![],
            island_id: IslandId::new(island),
            generation,
            iteration_found: generation,
            code: code.to_owned(),
            language: "python".to_owned(),
            code_hash: crate::code::code_sha256(code),
            git_oid: None,
            metrics: BTreeMap::from([("combined_score".to_owned(), score)]),
            features: BTreeMap::new(),
            eval_report: None,
            variation_op: None,
            migrant,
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
    fn shinka_protects_island_best_and_skips_gen0() {
        let mut mgr = IslandManager::new(
            2,
            MigrationTopology::ShinkaElitist {
                protect_island_best: true,
            },
            1,
            0.5,
            99,
        );
        let mut store = CandidateStore::new();
        let best = mk_prog(0, "best", 10.0, 2, false);
        let gen0 = mk_prog(0, "seed", 1.0, 0, false);
        let other = mk_prog(0, "other", 5.0, 2, false);
        let (best_id, gen0_id) = (best.id, gen0.id);
        for p in [best, gen0, other] {
            mgr.insert(p.island_id, p.id, p.generation);
            store.insert(p.id, p);
        }
        let plan = mgr.plan_migrations(&store, &[], 5);
        assert!(!plan.moves.is_empty());
        assert!(
            plan.moves
                .iter()
                .all(|m| m.candidate_id != best_id && m.candidate_id != gen0_id)
        );
    }

    #[test]
    fn adaevolve_ring_and_spawn_threshold() {
        let mut mgr = IslandManager::new(3, MigrationTopology::AdaEvolveRing, 1, 1.0, 1);
        let mut store = CandidateStore::new();
        let p = mk_prog(0, "alpha", 3.0, 1, false);
        mgr.insert(p.island_id, p.id, 1);
        store.insert(p.id, p);

        let plan = mgr.plan_migrations(&store, &[], 1);
        assert!(plan.suppress_target_ucb_credit);
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(plan.moves[0].to_island, IslandId::new(1));

        mgr.spawn_threshold_g = 0.01;
        assert!(mgr.should_spawn_island(&[0.001, 0.0, 0.009], 10));
        assert!(!mgr.should_spawn_island(&[0.001, 0.05, 0.0], 10));
    }
}
