//! `CompositeArchiveIndex` unifying MAP-Elites, Pareto frontier, and bounded elite views
//! over one canonical [`CandidateStore`]. Authoritative `MctsTree` lives in `UnifiedParentSelector`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::archive::pareto::FrontierType;
use crate::archive::{
    CandidateStore, IslandManager, MapElitesArchive, MigrationTopology, ParetoArchive,
    cmp_rank_key, has_code_duplicate, program_fitness, program_rank_key,
};
use crate::config::DatabaseConfig;
use crate::error::Result;
use crate::model::{
    AdmitOutcome, CandidateId, IslandId, IslandScope, MigrationMove, PopulationDescriptor, Program,
};
use crate::traits::ArchiveIndex;

/// Declarative toggles for active views inside [`CompositeArchiveIndex`].
/// `enable_mcts` / `mcts_*` are retained for profile construction; the tree lives in `UnifiedParentSelector`.
#[derive(Debug, Clone)]
pub struct ArchiveViewConfig {
    pub enable_map_elites: bool, pub enable_pareto: bool, pub frontier_type: FrontierType,
    pub enable_elite_archive: bool, pub elite_capacity: usize,
    pub enable_mcts: bool, pub mcts_alpha: f64, pub mcts_lambda_0: f64, pub mcts_max_depth: usize,
    pub migration_topology: MigrationTopology, pub seed: u64,
}

impl Default for ArchiveViewConfig {
    fn default() -> Self {
        Self {
            enable_map_elites: true, enable_pareto: true, frontier_type: FrontierType::Hybrid,
            enable_elite_archive: true, elite_capacity: 100, enable_mcts: false,
            mcts_alpha: 0.5, mcts_lambda_0: 1.0, mcts_max_depth: 10,
            migration_topology: MigrationTopology::OpenEvolveRing, seed: 42,
        }
    }
}

/// Multi-view archive storing every [`Program`] exactly once in `store`.
#[derive(Debug)]
pub struct CompositeArchiveIndex {
    pub store: CandidateStore, pub feature_dimensions: Vec<String>,
    pub islands: IslandManager, pub map_elites: Option<MapElitesArchive>,
    pub pareto: Option<ParetoArchive>, pub elite_ids: BTreeSet<CandidateId>,
    pub elite_capacity: usize, pub enable_elite_archive: bool,
    pub best_program_id: Option<CandidateId>, pub island_best: Vec<Option<CandidateId>>,
    last_planned_iteration: AtomicU64,
}

impl CompositeArchiveIndex {
    /// Builds a composite archive from [`DatabaseConfig`] and [`ArchiveViewConfig`].
    pub fn new(db_cfg: &DatabaseConfig, view_cfg: ArchiveViewConfig) -> Self {
        let n = db_cfg.num_islands.max(1);
        Self {
            store: CandidateStore::new(), feature_dimensions: db_cfg.feature_dimensions.clone(),
            islands: IslandManager::new(n, view_cfg.migration_topology, db_cfg.migration_interval, db_cfg.migration_rate, view_cfg.seed),
            map_elites: view_cfg.enable_map_elites.then(|| MapElitesArchive::from_config(db_cfg)),
            pareto: view_cfg.enable_pareto.then(|| ParetoArchive::new(view_cfg.frontier_type)),
            elite_ids: BTreeSet::new(), elite_capacity: view_cfg.elite_capacity.max(1),
            enable_elite_archive: view_cfg.enable_elite_archive, best_program_id: None,
            island_best: vec![None; n], last_planned_iteration: AtomicU64::new(0),
        }
    }

    /// Returns IDs stored in the bounded elite archive view.
    pub fn elite_member_ids(&self) -> Vec<CandidateId> { self.elite_ids.iter().copied().collect() }
    /// Returns Pareto-frequency map $f[\Phi]$ when enabled.
    pub fn pareto_frequencies(&self) -> BTreeMap<CandidateId, usize> { self.pareto.as_ref().map(ParetoArchive::frequencies).unwrap_or_default() }
    /// Returns deduplicated sorted Pareto-frontier candidate IDs.
    pub fn pareto_frontier_ids(&self) -> Vec<CandidateId> { self.pareto.as_ref().map(ParetoArchive::dominators).unwrap_or_default() }

    /// Finds `(p1, p2, common_ancestor)` triplets among Pareto-frontier programs via `parent_id` chains.
    pub fn pareto_merge_candidates(&self) -> Vec<(CandidateId, CandidateId, CandidateId)> {
        let mut frontier = self.pareto_frontier_ids();
        let rank_of = |id: &CandidateId| self.store.get(id).map_or((0, f64::NEG_INFINITY), |p| program_rank_key(p, &self.feature_dimensions));
        frontier.sort_by(|a, b| cmp_rank_key(rank_of(b), rank_of(a)).then_with(|| a.cmp(b)));
        let chains: Vec<(CandidateId, Vec<CandidateId>)> = frontier.into_iter().map(|id| {
            let (mut chain, mut seen, mut cur) = (Vec::new(), HashSet::new(), self.store.get(&id).and_then(|p| p.parent_id));
            while let Some(pid) = cur && chain.len() < 64 && seen.insert(pid) {
                chain.push(pid); cur = self.store.get(&pid).and_then(|p| p.parent_id);
            }
            (id, chain)
        }).collect();
        let mut out = Vec::new();
        for (i, (p1, c1)) in chains.iter().enumerate() {
            if c1.is_empty() { continue; }
            let s1: HashSet<CandidateId> = c1.iter().copied().collect();
            for (p2, c2) in chains.iter().skip(i + 1) {
                if let Some(&anc) = c2.iter().find(|&&a| a != *p1 && a != *p2 && s1.contains(&a)) { out.push((*p1, *p2, anc)); }
            }
        }
        out
    }

    /// Returns member IDs for one island.
    pub fn island_member_ids(&self, id: IslandId) -> Vec<CandidateId> {
        self.islands.islands.get(id.index()).map(|s| s.iter().copied().collect()).unwrap_or_default()
    }
    /// Iterates over all canonically stored programs.
    pub fn all_programs(&self) -> impl Iterator<Item = &Program> { self.store.values() }

    /// Spawns a new island keeping `islands`, `island_best`, and `map_elites` in sync.
    pub fn spawn_island(&mut self, iteration: u64) -> IslandId {
        let id = self.islands.spawn_island(iteration);
        let n = self.islands.islands.len();
        if self.island_best.len() < n { self.island_best.resize(n, None); }
        if let Some(me) = &mut self.map_elites { while me.num_islands() < n { let _ = me.add_island(); } }
        id
    }

    fn update_elite_view(&mut self, id: CandidateId, rank_new: (u8, f64)) {
        if self.elite_ids.contains(&id) { return; }
        if self.elite_ids.len() < self.elite_capacity { self.elite_ids.insert(id); return; }
        let worst = self.elite_ids.iter()
            .filter_map(|eid| self.store.get(eid).map(|p| (*eid, program_rank_key(p, &self.feature_dimensions))))
            .min_by(|a, b| cmp_rank_key(a.1, b.1));
        if let Some((wid, wr)) = worst && cmp_rank_key(rank_new, wr).is_gt() { self.elite_ids.remove(&wid); self.elite_ids.insert(id); }
    }
}

fn update_best(store: &CandidateStore, dims: &[String], slot: &mut Option<CandidateId>, id: CandidateId, rank: (u8, f64)) -> bool {
    let beats = slot.and_then(|bid| store.get(&bid)).is_none_or(|p| cmp_rank_key(rank, program_rank_key(p, dims)).is_gt());
    if beats { *slot = Some(id); }
    beats
}

impl ArchiveIndex for CompositeArchiveIndex {
    fn admit(&mut self, mut program: Program) -> Result<AdmitOutcome> {
        let idx = program.island_id.index() % self.islands.num_islands().max(1);
        program.island_id = IslandId::new(idx);
        let (id, generation) = (program.id, program.generation);
        let agg = program_fitness(&program, &self.feature_dimensions);
        let rank = program_rank_key(&program, &self.feature_dimensions);
        let per_task = program.eval_report.as_ref().map(|r| r.measurements.per_task_scores.clone()).unwrap_or_default();
        let objs = program.eval_report.as_ref().map(|r| r.measurements.scalar_scores.clone()).unwrap_or_else(|| program.metrics.clone());
        let (me_out, cell_key) = if let Some(me) = &mut self.map_elites {
            let out = me.admit(program.clone())?; let ck = out.cell_key.clone(); (Some(out), ck)
        } else { (None, None) };

        self.store.insert(id, program);
        self.islands.insert(IslandId::new(idx), id, generation);
        if self.enable_elite_archive { self.update_elite_view(id, rank); }
        let pareto_entered = self.pareto.as_mut().is_some_and(|p| p.update_candidate(id, agg, &per_task, &objs, None));
        if self.island_best.len() <= idx { self.island_best.resize(idx + 1, None); }
        let is_global_best = update_best(&self.store, &self.feature_dimensions, &mut self.best_program_id, id, rank);
        let is_island_best = update_best(&self.store, &self.feature_dimensions, &mut self.island_best[idx], id, rank);
        let accepted = me_out.as_ref().is_none_or(|o| o.accepted) || pareto_entered || is_global_best;
        Ok(AdmitOutcome {
            accepted, replaced_id: me_out.and_then(|o| o.replaced_id), cell_key, island_id: IslandId::new(idx),
            is_island_best, is_global_best,
            reason: if accepted { format!("admitted (score={agg:.4}, pareto={pareto_entered})") } else { format!("retained existing view elites (score={agg:.4})") },
        })
    }

    fn get(&self, id: CandidateId) -> Option<&Program> { self.store.get(&id) }

    fn top_k(&self, scope: &IslandScope, k: usize) -> Vec<&Program> {
        if k == 0 { return Vec::new(); }
        let mut progs: Vec<&Program> = match scope {
            IslandScope::Global => self.store.values().collect(),
            IslandScope::Single(i) => self.islands.islands.get(i.index()).into_iter().flatten().filter_map(|id| self.store.get(id)).collect(),
            IslandScope::Subset(ids) => {
                let mut seen = BTreeSet::new();
                ids.iter().filter_map(|i| self.islands.islands.get(i.index())).flatten().filter(|id| seen.insert(**id)).filter_map(|id| self.store.get(id)).collect()
            }
        };
        progs.sort_by(|a, b| cmp_rank_key(program_rank_key(b, &self.feature_dimensions), program_rank_key(a, &self.feature_dimensions)));
        progs.truncate(k);
        progs
    }

    fn populations(&self) -> Vec<PopulationDescriptor> {
        if let Some(me) = &self.map_elites { return me.populations(); }
        (0..self.islands.num_islands()).map(|i| {
            let mem: Vec<&Program> = self.islands.islands[i].iter().filter_map(|id| self.store.get(id)).collect();
            let sc: Vec<f64> = mem.iter().map(|p| program_fitness(p, &self.feature_dimensions)).filter(|s| s.is_finite()).collect();
            PopulationDescriptor {
                island_id: IslandId::new(i), size: mem.len(), generation: self.islands.island_generations[i],
                best_score: sc.iter().copied().reduce(f64::max),
                mean_score: (!sc.is_empty()).then(|| sc.iter().sum::<f64>() / sc.len() as f64),
                diversity: None, stagnation_steps: 0, archive_fill_ratio: 0.0,
            }
        }).collect()
    }

    fn plan_migrations(&self, iteration: u64) -> Vec<MigrationMove> {
        self.last_planned_iteration.store(iteration, Ordering::Relaxed);
        let mut mgr = self.islands.clone();
        mgr.plan_migrations(&self.store, &self.feature_dimensions, iteration).moves
    }

    fn apply_migrations(&mut self, moves: &[MigrationMove]) -> Result<()> {
        for mv in moves {
            let Some(src) = self.store.get(&mv.candidate_id).cloned() else { continue };
            let dst = mv.to_island.index();
            if src.migrant || dst >= self.islands.num_islands() || has_code_duplicate(&self.store, &self.islands.islands[dst], &src.code) { continue; }
            let mut copy = src;
            copy.id = CandidateId::new(); copy.parent_id = Some(mv.candidate_id); copy.island_id = mv.to_island; copy.migrant = true;
            let _ = self.admit(copy)?;
        }
        let planned = self.last_planned_iteration.load(Ordering::Relaxed);
        self.islands.last_migration_iteration = self.islands.last_migration_iteration.max(planned);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RunId;
    use chrono::Utc;

    fn mk_prog(island: usize, parent_id: Option<CandidateId>, code: &str, m: BTreeMap<String, f64>) -> Program {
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
            metadata: BTreeMap::new(),
            created_at: Utc::now(),
        }
    }

    #[test]
    fn composite_maintains_map_elites_pareto_merge_and_island_sync() {
        let mut comp = CompositeArchiveIndex::new(&DatabaseConfig { num_islands: 2, ..DatabaseConfig::default() }, ArchiveViewConfig::default());
        let root = mk_prog(0, None, "fn r() {}", BTreeMap::from([("combined_score".into(), 1.0)]));
        let root_id = root.id;
        comp.admit(root).unwrap();
        let a = mk_prog(0, Some(root_id), "fn a() {}", BTreeMap::from([("combined_score".into(), 2.0), ("acc".into(), 1.0), ("spd".into(), 0.2)]));
        let b = mk_prog(1, Some(root_id), "fn b() {}", BTreeMap::from([("combined_score".into(), 2.0), ("acc".into(), 0.2), ("spd".into(), 1.0)]));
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
        assert!((triplets[0].0 == aid && triplets[0].1 == bid) || (triplets[0].0 == bid && triplets[0].1 == aid));
        assert_eq!(comp.spawn_island(5).index(), 2);
        assert_eq!(comp.islands.islands.len(), comp.island_best.len());
        assert_eq!(comp.map_elites.as_ref().unwrap().num_islands(), 3);
    }
}
