//! Per-island MAP-Elites grid with dense row-major `Vec<Option<usize>>` indexing
//! (sparse `HashMap` fallback above `1_048_576` cells), O(log N) ranked eviction and `top_k`,
//! and online `MinMax` / `ZScore` / `Percentile` feature scaling.
//!
//! Ported from OpenEvolve `openevolve/database.py`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::archive::{CandidateStore, FastMap, f64_ord_key, program_fitness, program_rank_key};
use crate::config::{DatabaseConfig, FeatureScaling};
use crate::error::{BrachisError, Result};
use crate::model::{
    AdmitOutcome, CandidateId, IslandId, IslandScope, MigrationMove, PopulationDescriptor, Program,
};
use crate::traits::ArchiveIndex;

const MAX_DENSE_CELLS: usize = 1_048_576;

/// Online per-dimension feature scaler ignoring non-finite observations (OpenEvolve #673).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureScaler {
    pub min: f64,
    pub max: f64,
    pub count: u64,
    #[serde(default)]
    pub mean: f64,
    #[serde(default)]
    pub m2: f64,
    pub values: VecDeque<f64>,
    pub window_cap: usize,
}

impl Default for FeatureScaler {
    fn default() -> Self {
        Self::new(1000)
    }
}

impl FeatureScaler {
    /// Creates an empty scaler retaining up to `window_cap` recent finite samples.
    pub fn new(window_cap: usize) -> Self {
        Self {
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            count: 0,
            mean: 0.0,
            m2: 0.0,
            values: VecDeque::new(),
            window_cap: window_cap.max(1),
        }
    }

    /// Incorporates a finite observation; ignores `NaN` and `±inf`.
    pub fn observe(&mut self, v: f64) {
        if !v.is_finite() {
            return;
        }
        self.min = self.min.min(v);
        self.max = self.max.max(v);
        self.count += 1;
        let d = v - self.mean;
        self.mean += d / self.count as f64;
        self.m2 += d * (v - self.mean);
        self.values.push_back(v);
        while self.values.len() > self.window_cap {
            self.values.pop_front();
        }
    }

    /// Scales `value` into `[0.0, 1.0]` (`+inf -> 1.0`, `-inf/NaN -> 0.0`).
    pub fn scale(&self, v: f64, method: FeatureScaling) -> f64 {
        if !v.is_finite() {
            return if v == f64::INFINITY { 1.0 } else { 0.0 };
        }
        if self.count == 0 {
            return v.clamp(0.0, 1.0);
        }
        match method {
            FeatureScaling::MinMax => {
                let span = self.max - self.min;
                if span == 0.0 {
                    0.5
                } else if v <= self.min {
                    0.0
                } else if v >= self.max {
                    1.0
                } else if !span.is_finite() {
                    let half_span = self.max * 0.5 - self.min * 0.5;
                    if half_span <= 0.0 || !half_span.is_finite() {
                        0.5
                    } else {
                        ((v * 0.5 - self.min * 0.5) / half_span).clamp(0.0, 1.0)
                    }
                } else {
                    ((v - self.min) / span).clamp(0.0, 1.0)
                }
            }
            FeatureScaling::ZScore => {
                let std = (self.m2 / self.count as f64).max(0.0).sqrt();
                let z = if !std.is_finite() || std <= 1e-12 {
                    0.5
                } else {
                    (((v - self.mean) / std) + 3.0) / 6.0
                };
                if z.is_finite() {
                    z.clamp(0.0, 1.0)
                } else {
                    0.5
                }
            }
            FeatureScaling::Percentile => {
                if self.values.is_empty() {
                    0.5
                } else {
                    (self.values.iter().filter(|&&x| x <= v).count() as f64
                        / self.values.len() as f64)
                        .clamp(0.0, 1.0)
                }
            }
        }
    }

    /// Converts `value` into a clamped discrete bin index in `0..num_bins`.
    #[inline]
    pub fn bin_index(&self, v: f64, num_bins: usize, method: FeatureScaling) -> usize {
        let bins = num_bins.max(1);
        ((self.scale(v, method) * bins as f64) as isize).clamp(0, (bins - 1) as isize) as usize
    }
}

/// Fast code diversity heuristic matching OpenEvolve `_fast_code_diversity`.
pub fn fast_code_diversity(c1: &str, c2: &str) -> f64 {
    if c1 == c2 {
        return 0.0;
    }
    let ((l1, n1, a1, u1), (l2, n2, a2, u2)) = (char_stats(c1), char_stats(c2));
    let sym = (a1 ^ a2).count_ones() as usize
        + match (u1, u2) {
            (Some(s1), Some(s2)) => s1.symmetric_difference(&s2).count(),
            (Some(s), None) | (None, Some(s)) => s.len(),
            (None, None) => 0,
        };
    (l1 as f64 - l2 as f64).abs() * 0.1 + (n1 as f64 - n2 as f64).abs() * 10.0 + sym as f64 * 0.5
}

fn char_stats(code: &str) -> (usize, usize, u128, Option<BTreeSet<char>>) {
    let (mut len, mut lines, mut mask, mut non_ascii) =
        (0usize, 0usize, 0u128, None::<BTreeSet<char>>);
    for ch in code.chars() {
        len += 1;
        lines += usize::from(ch == '\n');
        if ch.is_ascii() {
            mask |= 1u128 << (ch as u32);
        } else {
            non_ascii.get_or_insert_with(BTreeSet::new).insert(ch);
        }
    }
    (len, lines, mask, non_ascii)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RankedId {
    valid: u8,
    bits: u64,
    id: CandidateId,
}

impl RankedId {
    fn from_rank(id: CandidateId, r: (u8, f64)) -> Self {
        Self {
            valid: r.0,
            bits: f64_ord_key(r.1),
            id,
        }
    }
    #[inline]
    fn score_gt(self, o: Self) -> bool {
        (self.valid, self.bits) > (o.valid, o.bits)
    }
}
impl Ord for RankedId {
    fn cmp(&self, o: &Self) -> Ordering {
        o.valid
            .cmp(&self.valid)
            .then_with(|| o.bits.cmp(&self.bits))
            .then_with(|| o.id.cmp(&self.id))
    }
}
impl PartialOrd for RankedId {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

#[derive(Debug, Clone)]
enum GridKey {
    Dense(usize),
    Sparse(String),
}

#[derive(Debug, Clone)]
enum Grid {
    Dense {
        cells: Vec<Option<usize>>,
        occupied: usize,
    },
    Sparse(FastMap<String, usize>),
}

impl Grid {
    fn new(dense: Option<usize>) -> Self {
        dense.map_or_else(
            || Self::Sparse(FastMap::default()),
            |n| Self::Dense {
                cells: vec![None; n],
                occupied: 0,
            },
        )
    }
    fn get(&self, k: &GridKey) -> Option<usize> {
        match (self, k) {
            (Self::Dense { cells, .. }, GridKey::Dense(i)) => cells.get(*i).copied().flatten(),
            (Self::Sparse(m), GridKey::Sparse(s)) => m.get(s).copied(),
            _ => None,
        }
    }
    fn set(&mut self, k: GridKey, slot: usize) {
        match (self, k) {
            (Self::Dense { cells, occupied }, GridKey::Dense(i)) => {
                if cells[i].is_none() {
                    *occupied += 1;
                }
                cells[i] = Some(slot);
            }
            (Self::Sparse(m), GridKey::Sparse(s)) => {
                m.insert(s, slot);
            }
            _ => {}
        }
    }
    fn remove(&mut self, k: &GridKey) {
        match (self, k) {
            (Self::Dense { cells, occupied }, GridKey::Dense(i)) => {
                if cells.get_mut(*i).and_then(Option::take).is_some() {
                    *occupied = occupied.saturating_sub(1);
                }
            }
            (Self::Sparse(m), GridKey::Sparse(s)) => {
                m.remove(s);
            }
            _ => {}
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Dense { occupied, .. } => *occupied,
            Self::Sparse(m) => m.len(),
        }
    }
    fn clear(&mut self) {
        match self {
            Self::Dense { cells, occupied } => {
                cells.fill(None);
                *occupied = 0;
            }
            Self::Sparse(m) => m.clear(),
        }
    }
}

#[derive(Debug, Clone)]
struct Entry {
    id: CandidateId,
    rank: RankedId,
    island: usize,
    cell: Option<GridKey>,
    has_metrics: bool,
    created_at: DateTime<Utc>,
    elite: bool,
}

impl Entry {
    #[inline]
    fn beats(&self, o: &Self) -> bool {
        match (self.has_metrics, o.has_metrics) {
            (false, false) => self.created_at > o.created_at,
            (true, false) => true,
            (false, true) => false,
            (true, true) => self.rank.score_gt(o.rank),
        }
    }
}

/// Per-island MAP-Elites archive supporting OpenEvolve snapshot ring migration.
#[derive(Debug, Clone)]
pub struct MapElitesArchive {
    store: CandidateStore,
    feature_dimensions: Vec<String>,
    default_bins: usize,
    bins_per_dim: BTreeMap<String, usize>,
    scaling: FeatureScaling,
    island_generations: Vec<u64>,
    island_best: Vec<Option<CandidateId>>,
    archive_limit: usize,
    population_limit: usize,
    best_program_id: Option<CandidateId>,
    migration_interval: u64,
    migration_rate: f64,
    last_migration_gen: u64,
    dim_bins: Vec<usize>,
    dim_strides: Vec<usize>,
    dim_scalers: Vec<FeatureScaler>,
    dense_cells: Option<usize>,
    grids: Vec<Grid>,
    entries: Vec<Option<Entry>>,
    free_slots: Vec<usize>,
    id_to_slot: FastMap<CandidateId, usize>,
    global_ranked: BTreeSet<RankedId>,
    island_ranked: Vec<BTreeSet<RankedId>>,
    non_elite_ranked: BTreeSet<RankedId>,
    elite_ranked: BTreeSet<RankedId>,
    archive_ranked: BTreeSet<RankedId>,
    diversity_refs: Vec<String>,
}

impl MapElitesArchive {
    /// Constructs a new MAP-Elites archive from [`DatabaseConfig`].
    #[must_use]
    pub fn from_config(cfg: &DatabaseConfig) -> Self {
        let n = cfg.num_islands.max(1);
        let default_bins = if !cfg.feature_dimensions.is_empty() {
            cfg.feature_bins
                .max(
                    ((cfg.archive_size as f64).powf(1.0 / cfg.feature_dimensions.len() as f64)
                        + 0.99) as usize,
                )
                .max(1)
        } else {
            cfg.feature_bins.max(1)
        };
        let mut bins_per_dim: BTreeMap<String, usize> = cfg
            .feature_dimensions
            .iter()
            .map(|d| (d.clone(), default_bins))
            .collect();
        for (dim, &bins) in &cfg.feature_bins_per_dim {
            bins_per_dim.insert(dim.clone(), bins.max(1));
        }
        let (dim_bins, dim_strides, dense_cells) =
            compute_layout(&cfg.feature_dimensions, &bins_per_dim, default_bins);
        Self {
            store: CandidateStore::new(),
            feature_dimensions: cfg.feature_dimensions.clone(),
            default_bins,
            bins_per_dim,
            scaling: cfg.feature_scaling,
            island_generations: vec![0; n],
            island_best: vec![None; n],
            archive_limit: cfg.archive_size.max(1),
            population_limit: cfg.population_size.max(1),
            best_program_id: None,
            migration_interval: cfg.migration_interval,
            migration_rate: cfg.migration_rate,
            last_migration_gen: 0,
            dim_scalers: vec![FeatureScaler::default(); dim_bins.len()],
            dim_bins,
            dim_strides,
            dense_cells,
            grids: (0..n).map(|_| Grid::new(dense_cells)).collect(),
            entries: Vec::new(),
            free_slots: Vec::new(),
            id_to_slot: FastMap::default(),
            global_ranked: BTreeSet::new(),
            island_ranked: vec![BTreeSet::new(); n],
            non_elite_ranked: BTreeSet::new(),
            elite_ranked: BTreeSet::new(),
            archive_ranked: BTreeSet::new(),
            diversity_refs: Vec::new(),
        }
    }

    // --- Encapsulated accessors (C-STRUCT-PRIVATE) ---

    /// Returns the stored program map.
    #[must_use]
    pub fn store(&self) -> &CandidateStore {
        &self.store
    }
    /// Returns the configured MAP-Elites feature dimension names.
    #[must_use]
    pub fn feature_dimensions(&self) -> &[String] {
        &self.feature_dimensions
    }
    /// Returns the default bin count per feature dimension.
    #[must_use]
    pub const fn default_bins(&self) -> usize {
        self.default_bins
    }
    /// Returns per-dimension bin counts.
    #[must_use]
    pub fn bins_per_dim(&self) -> &BTreeMap<String, usize> {
        &self.bins_per_dim
    }
    /// Returns the configured feature scaling method.
    #[must_use]
    pub const fn scaling(&self) -> FeatureScaling {
        self.scaling
    }
    /// Returns per-island maximum generation numbers.
    #[must_use]
    pub fn island_generations(&self) -> &[u64] {
        &self.island_generations
    }
    /// Updates live migration fraction clamped to `[0.0, 1.0]`.
    pub fn set_migration_rate(&mut self, rate: f64) {
        if rate.is_finite() {
            self.migration_rate = rate.clamp(0.0, 1.0);
        }
    }
    /// Returns per-island best candidate IDs.
    #[must_use]
    pub fn island_best(&self) -> &[Option<CandidateId>] {
        &self.island_best
    }
    /// Returns the elite archive capacity limit.
    #[must_use]
    pub const fn archive_limit(&self) -> usize {
        self.archive_limit
    }
    /// Returns the global population limit.
    #[must_use]
    pub const fn population_limit(&self) -> usize {
        self.population_limit
    }
    /// Returns the tracked global best candidate ID in this MAP-Elites archive.
    #[must_use]
    pub const fn best_program_id(&self) -> Option<CandidateId> {
        self.best_program_id
    }
    /// Synchronizes `best_program_id` with an authoritative champion ID.
    pub fn set_best_program_id(&mut self, id: Option<CandidateId>) {
        self.best_program_id = id;
    }
    /// Increments `offspring_count` for `parent_id` if present in this archive.
    pub fn increment_offspring_count(&mut self, parent_id: CandidateId) -> bool {
        if let Some(parent) = self.store.get_mut(&parent_id) {
            parent.offspring_count = parent.offspring_count.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Overrides the bin count for one feature dimension and updates grid layout.
    pub fn set_dimension_bins(&mut self, dim: impl Into<String>, bins: usize) {
        self.bins_per_dim.insert(dim.into(), bins.max(1));
        let (db, ds, dc) = compute_layout(
            &self.feature_dimensions,
            &self.bins_per_dim,
            self.default_bins,
        );
        self.dim_bins = db;
        self.dim_strides = ds;
        self.dense_cells = dc;
        self.grids = (0..self.island_ranked.len())
            .map(|_| Grid::new(dc))
            .collect();
        self.rebin_all();
    }

    /// Resolves finite raw feature values for every configured MAP-Elites dimension on `program`.
    pub fn resolve_features(&self, program: &Program) -> BTreeMap<String, f64> {
        let mut out = program.features.clone();
        for dim in &self.feature_dimensions {
            if let Ok(val) = raw_feature_value(
                &self.store,
                &self.diversity_refs,
                &self.feature_dimensions,
                program,
                dim,
            ) && val.is_finite()
            {
                out.insert(dim.clone(), val);
            }
        }
        out
    }

    /// Returns the number of active islands.
    #[inline]
    pub fn num_islands(&self) -> usize {
        self.island_ranked.len()
    }

    /// Returns the total cell capacity of a single island grid.
    pub fn total_cells_per_island(&self) -> usize {
        if self.dim_bins.is_empty() {
            1
        } else {
            self.dim_bins
                .iter()
                .copied()
                .fold(1usize, usize::saturating_mul)
        }
    }

    /// Returns program IDs belonging to `island_id`.
    pub fn island_member_ids(&self, id: IslandId) -> Vec<CandidateId> {
        self.island_ranked
            .get(id.index())
            .map(|s| s.iter().map(|r| r.id).collect())
            .unwrap_or_default()
    }

    /// Returns elite archive member IDs.
    pub fn archive_member_ids(&self) -> Vec<CandidateId> {
        self.archive_ranked.iter().map(|r| r.id).collect()
    }

    /// Returns all programs currently tracked in the archive store.
    pub fn all_programs(&self) -> impl Iterator<Item = &Program> {
        self.store.values()
    }

    /// Adds a new empty island dynamically.
    pub fn add_island(&mut self) -> IslandId {
        let id = IslandId::new(self.island_ranked.len());
        self.grids.push(Grid::new(self.dense_cells));
        self.island_generations.push(0);
        self.island_best.push(None);
        self.island_ranked.push(BTreeSet::new());
        id
    }

    fn set_elite(&mut self, slot: usize, elite: bool, cell: Option<GridKey>) {
        if let Some(e) = self.entries[slot].as_mut() {
            if e.elite && !elite {
                self.elite_ranked.remove(&e.rank);
                self.non_elite_ranked.insert(e.rank);
            } else if !e.elite && elite {
                self.non_elite_ranked.remove(&e.rank);
                self.elite_ranked.insert(e.rank);
            }
            e.elite = elite;
            e.cell = cell;
        }
    }

    /// Re-bins every active member of `island_id` against current scaler statistics.
    pub fn rebin_island(&mut self, island_id: IslandId) -> Result<()> {
        let idx = island_id.index();
        if idx >= self.island_ranked.len() {
            return Err(BrachisError::Archive(format!("invalid island index {idx}")));
        }
        let ids: Vec<CandidateId> = self.island_ranked[idx].iter().map(|r| r.id).collect();
        self.grids[idx].clear();
        for &id in &ids {
            if let Some(&s) = self.id_to_slot.get(&id) {
                self.set_elite(s, false, None);
            }
        }
        for id in ids {
            let Some(&slot) = self.id_to_slot.get(&id) else {
                continue;
            };
            let Some(prog) = self.store.get(&id).cloned() else {
                continue;
            };
            let (key, _) = self.locate_cell(&prog, false, false)?;
            let old = self.grids[idx].get(&key);
            if old
                .and_then(|s| self.entries[s].as_ref())
                .is_some_and(|inc| {
                    self.entries[slot]
                        .as_ref()
                        .is_none_or(|e| !e.rank.score_gt(inc.rank))
                })
            {
                continue;
            }
            if let Some(os) = old
                && os != slot
            {
                self.set_elite(os, false, None);
            }
            self.grids[idx].set(key.clone(), slot);
            self.set_elite(slot, true, Some(key));
        }
        Ok(())
    }

    /// Re-bins all islands against current scaler statistics.
    pub fn rebin_all(&mut self) {
        for idx in 0..self.island_ranked.len() {
            if let Err(err) = self.rebin_island(IslandId::new(idx)) {
                tracing::warn!(island = idx, error = %err, "failed re-binning MAP-Elites island");
            }
        }
    }

    /// Checks whether `program` would enter a cell solely because one or more minimize-objective
    /// feature dimensions (e.g. latency/runtime/cost) regressed relative to `reference` without
    /// improving primary fitness.
    #[must_use]
    pub fn is_solely_slower_minimize_bin(&self, program: &Program, reference: &Program) -> bool {
        let mut saw_minimize_regression = false;
        let mut saw_other_bin_change = false;
        let cand_score = program_fitness(program, &self.feature_dimensions);
        let ref_score = program_fitness(reference, &self.feature_dimensions);
        if cand_score > ref_score + 1e-9 {
            return false;
        }
        for (i, dim) in self.feature_dimensions.iter().enumerate() {
            let (Ok(cv), Ok(rv)) = (
                raw_feature_value(
                    &self.store,
                    &self.diversity_refs,
                    &self.feature_dimensions,
                    program,
                    dim,
                ),
                raw_feature_value(
                    &self.store,
                    &self.diversity_refs,
                    &self.feature_dimensions,
                    reference,
                    dim,
                ),
            ) else {
                continue;
            };
            let mut scaler = self.dim_scalers[i].clone();
            scaler.observe(rv);
            scaler.observe(cv);
            let cb = scaler.bin_index(cv, self.dim_bins[i], self.scaling);
            let rb = scaler.bin_index(rv, self.dim_bins[i], self.scaling);
            if cb != rb {
                if crate::archive::pareto::is_minimize_objective(dim) && cv > rv + 1e-9 {
                    saw_minimize_regression = true;
                } else {
                    saw_other_bin_change = true;
                }
            }
        }
        saw_minimize_regression && !saw_other_bin_change
    }

    /// Checks whether `program` would occupy an empty cell or beat its cell incumbent without mutating state.
    pub fn would_accept(&self, program: &Program) -> Result<bool> {
        let idx = program.island_id.index() % self.island_ranked.len().max(1);
        let rank = RankedId::from_rank(
            program.id,
            program_rank_key(program, &self.feature_dimensions),
        );
        let probe_entry = Entry {
            id: program.id,
            rank,
            island: idx,
            cell: None,
            has_metrics: !program.metrics.is_empty(),
            created_at: program.created_at,
            elite: false,
        };
        let mut flat = 0usize;
        let mut ks = self
            .dense_cells
            .is_none()
            .then(|| String::with_capacity(self.feature_dimensions.len() * 3));
        for (i, dim) in self.feature_dimensions.iter().enumerate() {
            let v = raw_feature_value(
                &self.store,
                &self.diversity_refs,
                &self.feature_dimensions,
                program,
                dim,
            )?;
            let mut scaler = self.dim_scalers[i].clone();
            scaler.observe(v);
            let bin = scaler.bin_index(v, self.dim_bins[i], self.scaling);
            if let Some(s) = &mut ks {
                if i > 0 {
                    s.push('-');
                }
                write!(s, "{bin}").expect("infallible String fmt");
            }
            if self.dense_cells.is_some() {
                flat += bin * self.dim_strides[i];
            }
        }
        let loc = if self.dense_cells.is_some() {
            GridKey::Dense(flat)
        } else {
            GridKey::Sparse(ks.unwrap_or_default())
        };
        let inc = self.grids[idx].get(&loc);
        Ok(inc
            .and_then(|s| self.entries[s].as_ref())
            .is_none_or(|i| probe_entry.beats(i)))
    }

    fn locate_cell(
        &mut self,
        prog: &Program,
        update: bool,
        want_key: bool,
    ) -> Result<(GridKey, Option<String>)> {
        let mut flat = 0usize;
        let mut ks = (want_key || self.dense_cells.is_none())
            .then(|| String::with_capacity(self.feature_dimensions.len() * 3));
        for (i, dim) in self.feature_dimensions.iter().enumerate() {
            let v = raw_feature_value(
                &self.store,
                &self.diversity_refs,
                &self.feature_dimensions,
                prog,
                dim,
            )?;
            if update {
                self.dim_scalers[i].observe(v);
            }
            let bin = self.dim_scalers[i].bin_index(v, self.dim_bins[i], self.scaling);
            if let Some(s) = &mut ks {
                if i > 0 {
                    s.push('-');
                }
                write!(s, "{bin}").expect("infallible String fmt");
            }
            if self.dense_cells.is_some() {
                flat += bin * self.dim_strides[i];
            }
        }
        Ok((
            if self.dense_cells.is_some() {
                GridKey::Dense(flat)
            } else {
                GridKey::Sparse(ks.clone().unwrap_or_default())
            },
            ks,
        ))
    }

    fn alloc_entry(&mut self, ent: Entry) -> usize {
        if let Some(&s) = self.id_to_slot.get(&ent.id) {
            if let Some(old) = self.entries[s].take() {
                self.remove_indexes(&old);
            }
            self.entries[s] = Some(ent);
            return s;
        }
        let id = ent.id;
        let s = if let Some(s) = self.free_slots.pop() {
            self.entries[s] = Some(ent);
            s
        } else {
            self.entries.push(Some(ent));
            self.entries.len() - 1
        };
        self.id_to_slot.insert(id, s);
        s
    }

    fn remove_indexes(&mut self, e: &Entry) {
        self.global_ranked.remove(&e.rank);
        self.island_ranked[e.island].remove(&e.rank);
        if e.elite {
            self.elite_ranked.remove(&e.rank);
            if let Some(c) = &e.cell {
                self.grids[e.island].remove(c);
            }
        } else {
            self.non_elite_ranked.remove(&e.rank);
        }
        self.archive_ranked.remove(&e.rank);
    }

    fn evict_slot(&mut self, slot: usize) {
        let Some(e) = self.entries[slot].take() else {
            return;
        };
        self.id_to_slot.remove(&e.id);
        self.store.remove(&e.id);
        self.remove_indexes(&e);
        if self.island_best[e.island] == Some(e.id) {
            self.island_best[e.island] = self.island_ranked[e.island].first().map(|r| r.id);
        }
        self.free_slots.push(slot);
    }

    fn slot_beats(&self, cand: usize, other: Option<CandidateId>) -> bool {
        other
            .and_then(|bid| self.id_to_slot.get(&bid))
            .and_then(|&s| self.entries[s].as_ref())
            .is_none_or(|cur| self.entries[cand].as_ref().is_some_and(|c| c.beats(cur)))
    }

    fn enforce_population_limit(&mut self, exclude: CandidateId) {
        let orphan_best = self
            .best_program_id
            .and_then(|b| self.id_to_slot.get(&b))
            .and_then(|&s| self.entries[s].as_ref())
            .is_some_and(|e| !e.elite && !self.island_ranked[e.island].contains(&e.rank));
        let pop = self.store.len().saturating_sub(usize::from(orphan_best));
        if pop <= self.population_limit {
            return;
        }
        let (need, mut victims, best) = (
            pop - self.population_limit,
            Vec::new(),
            self.best_program_id,
        );
        for set in [&self.non_elite_ranked, &self.elite_ranked] {
            for r in set.iter().rev() {
                if victims.len() >= need {
                    break;
                }
                if r.id != exclude && best != Some(r.id) {
                    victims.push(r.id);
                }
            }
        }
        for vid in victims {
            if let Some(&s) = self.id_to_slot.get(&vid) {
                self.evict_slot(s);
            }
        }
    }

    fn has_dup(&self, island: usize, code: &str) -> bool {
        self.island_ranked[island]
            .iter()
            .filter_map(|r| self.store.get(&r.id))
            .any(|p| p.code == code)
    }
}

fn compute_layout(
    dims: &[String],
    bins: &BTreeMap<String, usize>,
    def: usize,
) -> (Vec<usize>, Vec<usize>, Option<usize>) {
    let db: Vec<usize> = dims
        .iter()
        .map(|d| bins.get(d).copied().unwrap_or(def).max(1))
        .collect();
    let (mut ds, mut total) = (vec![1usize; db.len()], Some(1usize));
    for i in (0..db.len()).rev() {
        if i + 1 < db.len() {
            ds[i] = ds[i + 1].saturating_mul(db[i + 1]);
        }
        total = total
            .and_then(|t| t.checked_mul(db[i]))
            .filter(|&t| t <= MAX_DENSE_CELLS);
    }
    (db, ds, total)
}

/// Computes AST-like structural control-flow and modular complexity ignoring comments,
/// whitespace, and literal lengths: branching keywords + `2 * function_defs` + distinct operators.
#[must_use]
pub fn structural_complexity_score(code: &str) -> f64 {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut branches = 0usize;
    let mut fn_defs = 0usize;
    let mut operators = BTreeSet::<&str>::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Skip line comments (`#` or `//`) and block comments (`/* ... */`).
        if b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        // Skip string/char literals.
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &code[start..i];
            match word {
                "if" | "elif" | "else" | "for" | "while" | "match" | "loop" | "try" | "except" => {
                    branches += 1;
                }
                "def" | "fn" | "func" | "function" => {
                    fn_defs += 1;
                }
                "and" | "or" | "not" | "in" | "is" => {
                    operators.insert(word);
                }
                _ => {}
            }
            continue;
        }
        if let Some(op) = match code.get(i..i.saturating_add(2).min(len)) {
            Some(
                s @ ("==" | "!=" | "<=" | ">=" | "&&" | "||" | "<<" | ">>" | "+=" | "-=" | "*="
                | "/=" | "//" | "**" | "->" | "=>"),
            ) => {
                i += 2;
                Some(s)
            }
            _ => match code.get(i..i + 1) {
                Some(
                    s @ ("+" | "-" | "*" | "/" | "%" | "<" | ">" | "&" | "|" | "^" | "=" | "?"),
                ) => {
                    i += 1;
                    Some(s)
                }
                _ => {
                    i += code[i..].chars().next().map_or(1, char::len_utf8);
                    None
                }
            },
        } {
            operators.insert(op);
        }
    }
    (branches + 2 * fn_defs + operators.len()) as f64
}

/// Computes built-in candidate size metrics `(code_bytes, code_kb, main_kb, file_count)`.
pub fn compute_code_size_metrics(
    code: &str,
    candidate_files: &BTreeMap<String, String>,
    entrypoint_path: Option<&str>,
) -> (f64, f64, f64, f64) {
    if !candidate_files.is_empty() {
        let code_bytes = candidate_files.values().map(String::len).sum::<usize>() as f64;
        let main_bytes = entrypoint_path
            .and_then(|ep| candidate_files.get(ep))
            .or_else(|| candidate_files.get("main.py"))
            .or_else(|| candidate_files.get("solution.py"))
            .map(String::len)
            .unwrap_or_else(|| {
                if !code.is_empty() {
                    code.len()
                } else {
                    candidate_files.values().next().map_or(0, String::len)
                }
            }) as f64;
        let file_count = candidate_files.len() as f64;
        (
            code_bytes,
            code_bytes / 1024.0,
            main_bytes / 1024.0,
            file_count,
        )
    } else {
        let code_bytes = code.len() as f64;
        (code_bytes, code_bytes / 1024.0, code_bytes / 1024.0, 1.0)
    }
}

fn raw_feature_value(
    store: &CandidateStore,
    refs: &[String],
    dims: &[String],
    p: &Program,
    dim: &str,
) -> Result<f64> {
    if let Some(&v) = p.features.get(dim).or_else(|| p.metrics.get(dim)) {
        return Ok(v);
    }
    match dim {
        "complexity" => Ok(structural_complexity_score(&p.code)),
        "code_bytes" => Ok(compute_code_size_metrics(
            &p.code,
            &p.candidate_files,
            p.entrypoint_path.as_deref(),
        )
        .0),
        "code_kb" => Ok(compute_code_size_metrics(
            &p.code,
            &p.candidate_files,
            p.entrypoint_path.as_deref(),
        )
        .1),
        "main_kb" => Ok(compute_code_size_metrics(
            &p.code,
            &p.candidate_files,
            p.entrypoint_path.as_deref(),
        )
        .2),
        "file_count" => Ok(compute_code_size_metrics(
            &p.code,
            &p.candidate_files,
            p.entrypoint_path.as_deref(),
        )
        .3),
        "diversity" => {
            if store.len() < 2 {
                return Ok(0.0);
            }
            let (mut tot, mut cnt) = (0.0, 0usize);
            for r in refs {
                if r != &p.code {
                    tot += fast_code_diversity(&p.code, r);
                    cnt += 1;
                }
            }
            Ok(if cnt > 0 { tot / cnt as f64 } else { 0.0 })
        }
        "score" => Ok(program_fitness(p, dims)),
        other => Err(BrachisError::Archive(format!(
            "feature dimension '{other}' missing from program metrics/features and not built-in"
        ))),
    }
}

impl ArchiveIndex for MapElitesArchive {
    fn admit(&mut self, mut program: Program) -> Result<AdmitOutcome> {
        let idx = program.island_id.index() % self.island_ranked.len().max(1);
        program.island_id = IslandId::new(idx);
        let (id, generation, has_m, ts) = (
            program.id,
            program.generation,
            !program.metrics.is_empty(),
            program.created_at,
        );
        let score = program_fitness(&program, &self.feature_dimensions);
        let rank = RankedId::from_rank(id, program_rank_key(&program, &self.feature_dimensions));
        let (loc, cell_key) = self.locate_cell(&program, true, true)?;
        if self.diversity_refs.len() < 20 && !self.diversity_refs.iter().any(|c| c == &program.code)
        {
            self.diversity_refs.push(program.code.clone());
        }
        self.store.insert(id, program);
        let slot = self.alloc_entry(Entry {
            id,
            rank,
            island: idx,
            cell: None,
            has_metrics: has_m,
            created_at: ts,
            elite: false,
        });
        let inc = self.grids[idx].get(&loc);
        let accept = inc
            .and_then(|s| self.entries[s].as_ref())
            .is_none_or(|i| self.entries[slot].as_ref().is_some_and(|c| c.beats(i)));
        let mut replaced = None;
        if accept {
            if let Some(es) = inc
                && es != slot
                && let Some(old) = self.entries[es].as_ref().map(|e| (e.id, e.rank))
            {
                if self.archive_ranked.remove(&old.1) {
                    self.archive_ranked.insert(rank);
                }
                self.set_elite(es, false, None);
                self.island_ranked[idx].remove(&old.1);
                replaced = Some((es, old.0));
            }
            self.grids[idx].set(loc.clone(), slot);
            if let Some(e) = self.entries[slot].as_mut() {
                e.elite = true;
                e.cell = Some(loc);
            }
            self.elite_ranked.insert(rank);
        } else {
            self.non_elite_ranked.insert(rank);
        }

        self.global_ranked.insert(rank);
        self.island_ranked[idx].insert(rank);
        self.island_generations[idx] = self.island_generations[idx].max(generation);
        if !self.archive_ranked.contains(&rank) {
            if self.archive_ranked.len() < self.archive_limit {
                self.archive_ranked.insert(rank);
            } else if let Some(&worst) = self.archive_ranked.last()
                && self.slot_beats(slot, Some(worst.id))
            {
                self.archive_ranked.remove(&worst);
                self.archive_ranked.insert(rank);
            }
        }
        let inc_is_champ = self
            .best_program_id
            .and_then(|bid| self.store.get(&bid))
            .is_some_and(|p| p.acceptance.is_champion());
        let incoming_acceptance = self.store.get(&id).map(|p| p.acceptance);
        let is_global_best = if inc_is_champ
            && matches!(
                incoming_acceptance,
                Some(
                    crate::model::AcceptanceState::SteppingStone
                        | crate::model::AcceptanceState::Rejected
                )
            ) {
            false
        } else {
            self.slot_beats(slot, self.best_program_id)
        };
        if is_global_best {
            self.best_program_id = Some(id);
        }
        let is_island_best = self.slot_beats(slot, self.island_best[idx]);
        if is_island_best {
            self.island_best[idx] = Some(id);
        }
        let replaced_id = replaced.map(|(es, oid)| {
            if self.best_program_id != Some(oid) {
                self.evict_slot(es);
            }
            oid
        });
        self.enforce_population_limit(id);
        Ok(AdmitOutcome {
            accepted: accept,
            replaced_id,
            cell_key,
            island_id: IslandId::new(idx),
            is_island_best,
            is_global_best,
            reason: format!(
                "{} (score={score:.4})",
                if accept {
                    "placed in cell"
                } else {
                    "kept incumbent in cell"
                }
            ),
        })
    }

    fn get(&self, id: CandidateId) -> Option<&Program> {
        self.store.get(&id)
    }

    fn top_k(&self, scope: &IslandScope, k: usize) -> Vec<&Program> {
        if k == 0 {
            return Vec::new();
        }
        match scope {
            IslandScope::Global => self
                .global_ranked
                .iter()
                .take(k)
                .filter_map(|r| self.store.get(&r.id))
                .collect(),
            IslandScope::Single(i) => self
                .island_ranked
                .get(i.index())
                .into_iter()
                .flat_map(|s| s.iter().take(k))
                .filter_map(|r| self.store.get(&r.id))
                .collect(),
            IslandScope::Subset(ids) => {
                let mut m = BTreeSet::new();
                for i in ids {
                    if let Some(s) = self.island_ranked.get(i.index()) {
                        m.extend(s.iter().take(k).copied());
                    }
                }
                m.into_iter()
                    .take(k)
                    .filter_map(|r| self.store.get(&r.id))
                    .collect()
            }
        }
    }

    fn populations(&self) -> Vec<PopulationDescriptor> {
        let cells = self.total_cells_per_island().max(1) as f64;
        (0..self.island_ranked.len())
            .map(|i| {
                let mem: Vec<&Program> = self.island_ranked[i]
                    .iter()
                    .filter_map(|r| self.store.get(&r.id))
                    .collect();
                let sc: Vec<f64> = mem
                    .iter()
                    .map(|p| program_fitness(p, &self.feature_dimensions))
                    .filter(|s| s.is_finite())
                    .collect();
                let diversity = if mem.len() < 2 {
                    Some(0.0)
                } else {
                    let mut s = mem.clone();
                    s.sort_by_key(|p| p.id);
                    s.truncate(5);
                    let (mut tot, mut cnt) = (0.0, 0usize);
                    for a in 0..s.len() {
                        for b in (a + 1)..s.len() {
                            if cnt < 6 {
                                tot += fast_code_diversity(&s[a].code, &s[b].code);
                                cnt += 1;
                            }
                        }
                    }
                    Some(if cnt > 0 { tot / cnt as f64 } else { 0.0 })
                };
                PopulationDescriptor {
                    island_id: IslandId::new(i),
                    size: mem.len(),
                    generation: self.island_generations[i],
                    best_score: sc.iter().copied().reduce(f64::max),
                    mean_score: (!sc.is_empty()).then(|| sc.iter().sum::<f64>() / sc.len() as f64),
                    diversity,
                    stagnation_steps: 0,
                    archive_fill_ratio: (self.grids[i].len() as f64 / cells).clamp(0.0, 1.0),
                }
            })
            .collect()
    }

    fn plan_migrations(&self, _iteration: u64) -> Vec<MigrationMove> {
        let n = self.island_ranked.len();
        let max_gen = self.island_generations.iter().copied().max().unwrap_or(0);
        if n < 2
            || self.migration_rate <= 0.0
            || max_gen.saturating_sub(self.last_migration_gen) < self.migration_interval
        {
            return Vec::new();
        }
        let mut moves = Vec::new();
        for i in 0..n {
            let elig: Vec<&Program> = self.island_ranked[i]
                .iter()
                .filter_map(|r| self.store.get(&r.id))
                .filter(|p| !p.migrant)
                .collect();
            let k = ((elig.len() as f64 * self.migration_rate) as usize).max(1);
            for m in elig.into_iter().take(k) {
                for dst in [(i + 1) % n, (i + n - 1) % n] {
                    if dst != i && !self.has_dup(dst, &m.code) {
                        moves.push(MigrationMove {
                            candidate_id: m.id,
                            from_island: IslandId::new(i),
                            to_island: IslandId::new(dst),
                            reason: "openevolve_snapshot_ring".to_owned(),
                        });
                    }
                }
            }
        }
        moves
    }

    fn apply_migrations(&mut self, moves: &[MigrationMove]) -> Result<()> {
        for mv in moves {
            let Some(src) = self.store.get(&mv.candidate_id).cloned() else {
                continue;
            };
            let dst = mv.to_island.index();
            if src.migrant || dst >= self.island_ranked.len() || self.has_dup(dst, &src.code) {
                continue;
            }
            let mut copy = src;
            copy.id = CandidateId::new();
            copy.parent_id = Some(mv.candidate_id);
            copy.island_id = mv.to_island;
            copy.migrant = true;
            let _outcome = self.admit(copy)?;
        }
        self.last_migration_gen = self.island_generations.iter().copied().max().unwrap_or(0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RunId;

    fn mk_prog(island: usize, code: &str, score: f64, generation: u64) -> Program {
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
    fn scaler_ignores_non_finite_values() {
        let mut s = FeatureScaler::default();
        s.observe(f64::NAN);
        s.observe(f64::INFINITY);
        s.observe(10.0);
        s.observe(20.0);
        assert!((s.scale(15.0, FeatureScaling::MinMax) - 0.5).abs() < 1e-12);
        assert!((s.scale(f64::INFINITY, FeatureScaling::MinMax) - 1.0).abs() < 1e-12);
        assert!((s.scale(f64::NAN, FeatureScaling::MinMax) - 0.0).abs() < 1e-12);
        assert!((s.scale(10.0, FeatureScaling::Percentile) - 0.5).abs() < 1e-12);
        assert!(s.scale(20.0, FeatureScaling::ZScore) > s.scale(10.0, FeatureScaling::ZScore));
    }

    #[test]
    fn snapshot_migration_skips_migrants_and_duplicates() {
        let cfg = DatabaseConfig {
            num_islands: 3,
            migration_interval: 1,
            migration_rate: 1.0,
            ..DatabaseConfig::default()
        };
        let mut arch = MapElitesArchive::from_config(&cfg);
        arch.admit(mk_prog(0, "def a(): return 1", 1.0, 2)).unwrap();
        arch.admit(mk_prog(1, "def b(): return 2", 2.0, 2)).unwrap();
        let moves = arch.plan_migrations(2);
        assert!(!moves.is_empty());
        arch.apply_migrations(&moves).unwrap();
        assert!(arch.store.values().filter(|p| p.migrant).count() >= 2);
    }
}
