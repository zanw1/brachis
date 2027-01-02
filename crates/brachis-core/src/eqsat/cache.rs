//! `PreservedAnalyses`-style lazy invalidation cache for `aegraph` / `egglog` results.
//!
//! Computes deterministic SHA-256 keys over lifted source content, target language, and
//! [`ElaborationConfig`], reusing cached [`AegraphReport`]s and individual analysis flags
//! until an AST or configuration hash change invalidates dependent entries.

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use super::aegraph::{AegraphFunc, AegraphReport, ElaborationConfig, elaborate_aegraph};

/// Named analysis passes tracked in a [`PreservedAnalysesCache`] entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnalysisPass {
    /// Lossless CST lift & statement skeleton.
    CstLift,
    /// Inferred variable domain facts (`non_negative`, `positive`, `power_of_two`).
    DomainFacts,
    /// Hotness-ranked pure expressions extracted for `egglog`.
    RankedExprs,
    /// Equality-saturation rewrite splicing and cost accounting.
    EqSatRewrites,
}

/// Content-addressed lookup key capturing function identity, AST/source hash, and config hash.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AnalysisCacheKey {
    /// SHA-256 digest of the canonical lifted function body/headers.
    pub ast_hash: [u8; 32],
    /// SHA-256 digest of the active [`ElaborationConfig`].
    pub config_hash: [u8; 32],
}

impl AnalysisCacheKey {
    /// Builds a deterministic cache key for `(func, cfg)`.
    #[must_use]
    pub fn compute(func: &AegraphFunc, cfg: &ElaborationConfig) -> Self {
        Self {
            ast_hash: compute_func_ast_hash(func),
            config_hash: compute_config_hash(cfg),
        }
    }
}

/// Stored cache entry carrying the report and the set of currently preserved analysis passes.
#[derive(Debug, Clone)]
struct CacheEntry {
    report: AegraphReport,
    preserved: BTreeSet<AnalysisPass>,
}

/// Bounded lazy-invalidation cache inspired by LLVM's `PreservedAnalyses`.
#[derive(Debug, Clone)]
pub struct PreservedAnalysesCache {
    max_entries: usize,
    entries: BTreeMap<AnalysisCacheKey, CacheEntry>,
    insertion_order: Vec<AnalysisCacheKey>,
    hits: u64,
    misses: u64,
    invalidations: u64,
}

impl Default for PreservedAnalysesCache {
    fn default() -> Self {
        Self::new(64)
    }
}

impl PreservedAnalysesCache {
    /// Creates a cache storing up to `max_entries` reports (minimum 1).
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: BTreeMap::new(),
            insertion_order: Vec::new(),
            hits: 0,
            misses: 0,
            invalidations: 0,
        }
    }

    /// Returns total cache hits recorded since creation.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Returns total cache misses recorded since creation.
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Returns total explicit invalidations performed.
    #[must_use]
    pub const fn invalidations(&self) -> u64 {
        self.invalidations
    }

    /// Returns the number of cached entries currently retained.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Checks whether `pass` is currently preserved for `key`.
    #[must_use]
    pub fn is_preserved(&self, key: &AnalysisCacheKey, pass: AnalysisPass) -> bool {
        self.entries
            .get(key)
            .is_some_and(|e| e.preserved.contains(&pass))
    }

    /// Lazily invalidates passes NOT present in `preserved_mask` for `key`.
    /// Passing an empty set drops the entry completely.
    pub fn invalidate_except(&mut self, key: &AnalysisCacheKey, preserved_mask: &[AnalysisPass]) {
        let keep: BTreeSet<AnalysisPass> = preserved_mask.iter().copied().collect();
        if keep.is_empty() {
            if self.entries.remove(key).is_some() {
                self.insertion_order.retain(|k| k != key);
                self.invalidations += 1;
            }
            return;
        }
        if let Some(entry) = self.entries.get_mut(key) {
            let before = entry.preserved.len();
            entry.preserved.retain(|p| keep.contains(p));
            if entry.preserved.len() < before {
                self.invalidations += 1;
            }
        }
    }

    /// Returns a cloned cached [`AegraphReport`] when all four analysis passes remain preserved,
    /// otherwise runs [`elaborate_aegraph`], stores the result, and returns it.
    pub fn get_or_elaborate(
        &mut self,
        func: &AegraphFunc,
        cfg: &ElaborationConfig,
    ) -> (AegraphReport, bool) {
        let key = AnalysisCacheKey::compute(func, cfg);
        let all_valid = self.entries.get(&key).is_some_and(|entry| {
            entry.preserved.contains(&AnalysisPass::CstLift)
                && entry.preserved.contains(&AnalysisPass::DomainFacts)
                && entry.preserved.contains(&AnalysisPass::RankedExprs)
                && entry.preserved.contains(&AnalysisPass::EqSatRewrites)
        });
        if all_valid && let Some(entry) = self.entries.get(&key) {
            self.hits += 1;
            return (entry.report.clone(), true);
        }
        self.misses += 1;
        let report = elaborate_aegraph(func, cfg);
        let preserved = BTreeSet::from([
            AnalysisPass::CstLift,
            AnalysisPass::DomainFacts,
            AnalysisPass::RankedExprs,
            AnalysisPass::EqSatRewrites,
        ]);
        if !self.entries.contains_key(&key) {
            while self.entries.len() >= self.max_entries {
                let oldest = self.insertion_order.remove(0);
                self.entries.remove(&oldest);
            }
            self.insertion_order.push(key.clone());
        }
        self.entries.insert(
            key,
            CacheEntry {
                report: report.clone(),
                preserved,
            },
        );
        (report, false)
    }
}

/// Computes a stable SHA-256 digest over the lifted function structure and language.
#[must_use]
pub fn compute_func_ast_hash(func: &AegraphFunc) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(func.language.as_str().as_bytes());
    h.update([0]);
    h.update(func.name.as_bytes());
    h.update([0]);
    for line in &func.header_lines {
        h.update(line.as_bytes());
        h.update(*b"\n");
    }
    h.update([0]);
    for stmt in func.preheader.iter().chain(&func.loop_body) {
        h.update(stmt.target.as_deref().unwrap_or("").as_bytes());
        h.update([1]);
        h.update(stmt.assign_op.as_deref().unwrap_or("").as_bytes());
        h.update([1]);
        h.update(stmt.text.as_bytes());
        h.update(*b"\n");
    }
    h.update([0]);
    if let Some(ref lh) = func.loop_header {
        h.update(lh.as_bytes());
    }
    h.update([0]);
    for line in &func.footer_lines {
        h.update(line.as_bytes());
        h.update(*b"\n");
    }
    h.finalize().into()
}

fn compute_config_hash(cfg: &ElaborationConfig) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(cfg.max_hot_locals.to_le_bytes());
    h.update([u8::from(cfg.penalize_minor_page_faults)]);
    h.update([u8::from(cfg.enable_licm)]);
    h.update([u8::from(cfg.enable_gvn)]);
    h.update([u8::from(cfg.enable_remat)]);
    h.finalize().into()
}
