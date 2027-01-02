//! Population archives, islands, MAP-Elites grids, GEPA Pareto frontiers, MCTS-AHD trees,
//! and OpenEvolve epsilon-lexicase selection.

pub mod composite;
pub mod dns;
pub mod islands;
pub mod lexicase;
pub mod map_elites;
pub mod mcts;
pub mod pareto;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasher, Hasher};

use crate::model::{CandidateId, EvalStatus, Program};

pub use composite::{
    AdmissionPreview, ArchiveViewConfig, CompositeArchiveIndex, DetailedAdmitOutcome,
    QdContainerKind,
};
pub use dns::{
    BehaviorVector, DEFAULT_DNS_CAPACITY, DEFAULT_DNS_K_NEIGHBORS, DnsEntry, DnsScore,
    DominatedNoveltyArchive,
};
pub use islands::{IslandManager, MigrationPlan, MigrationTopology};
pub use lexicase::{
    EpsilonLexicaseSelector, EpsilonMode, LexicaseCase, LexicaseState, MetricDirection, MetricValue,
};
pub use map_elites::{FeatureScaler, MapElitesArchive, compute_code_size_metrics};
pub use mcts::{MctsNode, MctsTree};
pub use pareto::{
    FrontierKey, FrontierType, ParetoArchive, compute_pareto_frequencies, find_dominator_programs,
    is_minimize_objective, orient_objective_score, remove_dominated_programs,
};

/// Canonical single-source-of-truth storage for candidate programs.
pub type CandidateStore = BTreeMap<CandidateId, Program>;
pub(crate) type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FastBuildHasher;

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;
    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0)
    }
}

pub(crate) struct FastHasher(u64);

impl FastHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, mut b: &[u8]) {
        while let Some((&c, r)) = b.split_first_chunk::<8>() {
            self.add(u64::from_ne_bytes(c));
            b = r;
        }
        if let Some((&c, r)) = b.split_first_chunk::<4>() {
            self.add(u32::from_ne_bytes(c) as u64);
            b = r;
        }
        if let Some((&c, r)) = b.split_first_chunk::<2>() {
            self.add(u16::from_ne_bytes(c) as u64);
            b = r;
        }
        if let Some(&x) = b.first() {
            self.add(x as u64);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.add(i as u64);
        self.add((i >> 64) as u64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
}

/// Monotonic IEEE-754 `total_cmp` bijection onto `u64` (excluding `NaN`).
#[inline]
pub(crate) fn f64_ord_key(v: f64) -> u64 {
    let bits = v.to_bits();
    bits ^ (((bits as i64) >> 63) as u64 | (1u64 << 63))
}

/// Returns true if a program represents a failed, timed-out, rejected, or error evaluation.
pub fn is_failed_program(p: &Program) -> bool {
    p.eval_report.as_ref().is_some_and(|r| {
        matches!(
            r.status,
            EvalStatus::Failed | EvalStatus::TimedOut | EvalStatus::Rejected | EvalStatus::Error
        )
    }) || p.metrics.contains_key("error")
        || p.metadata
            .get("error")
            .is_some_and(|v| !v.is_null() && v.as_bool() != Some(false))
}

/// Extracts scalar fitness excluding MAP-Elites feature dimensions (OpenEvolve `get_fitness_score`).
pub fn program_fitness(p: &Program, feature_dims: &[String]) -> f64 {
    if let Some(&cs) = p.metrics.get("combined_score") {
        return if cs.is_finite() {
            cs
        } else {
            f64::NEG_INFINITY
        };
    }
    if let Some(primary) = p.eval_report.as_ref().and_then(|r| r.primary_score) {
        return if primary.is_finite() {
            primary
        } else {
            f64::NEG_INFINITY
        };
    }
    let (mut sum, mut n) = (0.0, 0usize);
    for (k, &v) in &p.metrics {
        if v.is_finite() && !feature_dims.iter().any(|d| d == k) {
            sum += v;
            n += 1;
        }
    }
    if n > 0 {
        sum / n as f64
    } else {
        f64::NEG_INFINITY
    }
}

/// Transitive ranking key `(is_valid_finite, fitness)` so valid negative scores beat failures.
pub fn program_rank_key(p: &Program, feature_dims: &[String]) -> (u8, f64) {
    let fit = program_fitness(p, feature_dims);
    let has_score = !p.metrics.is_empty()
        || p.eval_report
            .as_ref()
            .and_then(|r| r.primary_score)
            .is_some();
    if !has_score || is_failed_program(p) || !fit.is_finite() {
        (0, if fit.is_nan() { f64::NEG_INFINITY } else { fit })
    } else {
        (1, fit)
    }
}

/// Compares two rank keys total-order safely (treating `-inf` below any finite number).
#[inline]
pub fn cmp_rank_key(a: (u8, f64), b: (u8, f64)) -> Ordering {
    a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1))
}

pub(crate) fn has_code_duplicate(
    store: &CandidateStore,
    members: &BTreeSet<CandidateId>,
    code: &str,
) -> bool {
    members
        .iter()
        .filter_map(|id| store.get(id))
        .any(|p| p.code == code)
}
