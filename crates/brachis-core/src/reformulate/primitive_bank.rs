//! Top-down MDL anti-unification primitive extraction across high-scoring archive programs.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Programming language of a candidate source artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceLang {
    Python,
    Rust,
}

impl SourceLang {
    /// Returns the canonical snake_case identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Rust => "rust",
        }
    }
}

/// High-scoring archive candidate submitted for primitive discovery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateSource {
    pub candidate_id: String,
    pub score: f64,
    pub code: String,
    pub language: SourceLang,
}

/// Default upper bound on normalized S-expression nodes per extracted primitive.
pub const DEFAULT_MAX_PRIMITIVE_BODY_SIZE: usize = 240;
/// Maximum non-empty lines allowed inside a candidate helper before rejecting it as a monolith.
const MAX_HELPER_BODY_LINES: usize = 45;

/// Diagnostic counters recorded during [`VerifiedPrimitiveBank::extract_from_candidates`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrimitiveExtractionStats {
    pub helpers_seen: usize,
    pub helpers_kept: usize,
    pub rejected_impure: usize,
    pub rejected_too_long: usize,
    pub rejected_parse: usize,
    pub rejected_size_bounds: usize,
    pub verified_count: usize,
    pub verification_rejected: usize,
}

fn default_max_body_size() -> usize {
    DEFAULT_MAX_PRIMITIVE_BODY_SIZE
}

fn default_weight_one() -> f64 {
    1.0
}

/// Reusable stateless primitive extracted by MDL anti-unification (SQLite-serializable).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedPrimitive {
    pub id: String,
    pub name: String,
    pub language: SourceLang,
    pub arity: usize,
    pub param_types: Vec<String>,
    pub return_type: String,
    pub body_sexpr: String,
    pub body_size: usize,
    pub occurrence_count: usize,
    pub source_candidate_ids: Vec<String>,
    pub mdl_utility: i64,
    pub verified: bool,
    pub verification_note: Option<String>,
    /// Compact original helper definition retained for static AST and differential verification.
    #[serde(default)]
    pub raw_source_snippet: Option<String>,
    /// Peer candidate snippet used for bounded differential equivalence checks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peer_source_snippet: Option<String>,
    /// Loop/call-site hotness multiplier applied to MDL utility (`>= 1.0`).
    #[serde(default = "default_weight_one")]
    pub hotness_factor: f64,
    /// Average candidate relative speedup multiplier applied to MDL utility (`>= 0.5`).
    #[serde(default = "default_weight_one")]
    pub relative_speedup_weight: f64,
}

/// Configuration thresholds for [`VerifiedPrimitiveBank`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrimitiveBankConfig {
    pub min_candidates: usize,
    pub min_body_size: usize,
    #[serde(default = "default_max_body_size")]
    pub max_body_size: usize,
    pub min_utility: i64,
    pub max_primitives: usize,
    pub top_archive_limit: usize,
}

impl Default for PrimitiveBankConfig {
    fn default() -> Self {
        Self {
            min_candidates: 2,
            min_body_size: 4,
            max_body_size: DEFAULT_MAX_PRIMITIVE_BODY_SIZE,
            min_utility: 1,
            max_primitives: 32,
            top_archive_limit: 24,
        }
    }
}

/// Bank of MDL-extracted, optionally verified algorithmic primitives persisted across generations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedPrimitiveBank {
    config: PrimitiveBankConfig,
    primitives: Vec<ExtractedPrimitive>,
    #[serde(default)]
    last_stats: PrimitiveExtractionStats,
    #[serde(default)]
    candidates_checked_for_adoption: u64,
    #[serde(default)]
    candidates_adopting_any: u64,
    #[serde(default)]
    per_primitive_adoptions: BTreeMap<String, u64>,
}

impl Default for VerifiedPrimitiveBank {
    fn default() -> Self {
        Self::new(PrimitiveBankConfig::default())
    }
}

impl VerifiedPrimitiveBank {
    /// Creates an empty primitive bank using `config`.
    #[must_use]
    pub fn new(config: PrimitiveBankConfig) -> Self {
        Self {
            config,
            primitives: Vec::new(),
            last_stats: PrimitiveExtractionStats::default(),
            candidates_checked_for_adoption: 0,
            candidates_adopting_any: 0,
            per_primitive_adoptions: BTreeMap::new(),
        }
    }

    /// Returns the active extraction configuration.
    #[must_use]
    pub const fn config(&self) -> &PrimitiveBankConfig {
        &self.config
    }

    /// Updates `max_body_size` within safe bounds `[max(8, min_body_size), 1024]`.
    pub fn set_max_body_size(&mut self, max_body_size: usize) {
        let lower = self.config.min_body_size.max(8);
        self.config.max_body_size = max_body_size.clamp(lower, 1024);
    }

    /// Returns extraction and verification diagnostic counters from the latest extraction run.
    #[must_use]
    pub const fn last_stats(&self) -> &PrimitiveExtractionStats {
        &self.last_stats
    }

    /// Records verification pass/reject counts produced by `verify_primitives`.
    pub fn record_verification_counts(&mut self, verified: usize, rejected: usize) {
        self.last_stats.verified_count = verified;
        self.last_stats.verification_rejected = rejected;
    }

    /// Returns all currently stored primitives ordered by descending MDL utility.
    #[must_use]
    pub fn primitives(&self) -> &[ExtractedPrimitive] {
        &self.primitives
    }

    /// Returns only primitives marked `verified == true`.
    #[must_use]
    pub fn verified_primitives(&self) -> Vec<&ExtractedPrimitive> {
        self.primitives.iter().filter(|p| p.verified).collect()
    }

    /// Marks the primitive matching `id` as verified or unverified.
    pub fn mark_verified(&mut self, id: &str, verified: bool, note: Option<String>) -> bool {
        if let Some(item) = self.primitives.iter_mut().find(|p| p.id == id) {
            item.verified = verified;
            item.verification_note = note;
            return true;
        }
        false
    }

    /// Retains only primitives satisfying `predicate` (used to prune unverified syntax debris).
    pub fn retain_primitives<F>(&mut self, predicate: F)
    where
        F: FnMut(&ExtractedPrimitive) -> bool,
    {
        self.primitives.retain(predicate);
    }

    /// Parses helper functions and hot loop blocks from the highest-scoring candidates and
    /// extracts MDL primitives weighted by `hotness_factor * candidate_relative_speedup`.
    pub fn extract_from_candidates(
        &mut self,
        candidates: &[CandidateSource],
    ) -> Vec<ExtractedPrimitive> {
        let mut sorted: Vec<&CandidateSource> = candidates.iter().collect();
        sorted.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.candidate_id.cmp(&b.candidate_id))
        });
        sorted.truncate(self.config.top_archive_limit);

        let baseline_score = sorted
            .iter()
            .map(|c| c.score)
            .filter(|s| s.is_finite())
            .fold(f64::INFINITY, f64::min);

        let mut stats = PrimitiveExtractionStats::default();
        let mut parsed_fns = Vec::new();
        for cand in sorted {
            let rel_speedup = compute_candidate_relative_speedup(cand.score, baseline_score);
            let helpers = match cand.language {
                SourceLang::Python => parse_python_helpers_with_stats(&cand.code, &mut stats),
                SourceLang::Rust => parse_rust_helpers_with_stats(&cand.code, &mut stats),
            };
            for helper in helpers {
                let normalized =
                    normalize_sexpr_tree(&helper.body_expr, &helper.params).or_else(|| {
                        (cand.language == SourceLang::Python)
                            .then(|| {
                                super::procedural_norm::normalize_procedural_sexpr(
                                    &helper.body_lines,
                                    &helper.params,
                                )
                            })
                            .flatten()
                    });
                let Some(normalized) = normalized else {
                    stats.rejected_parse += 1;
                    continue;
                };
                let size = normalized.size();
                if size >= self.config.min_body_size && size <= self.config.max_body_size {
                    stats.helpers_kept += 1;
                    parsed_fns.push(ParsedHelper {
                        candidate_id: cand.candidate_id.clone(),
                        language: cand.language,
                        name: helper.name,
                        param_types: helper.param_types,
                        return_type: helper.return_type,
                        raw_source_snippet: helper.raw_source_snippet,
                        hotness_factor: helper.hotness_factor,
                        relative_speedup: rel_speedup,
                        tree: normalized,
                    });
                } else {
                    stats.rejected_size_bounds += 1;
                }
            }
        }
        self.last_stats = stats;

        let mut discovered: BTreeMap<String, ExtractedPrimitive> = BTreeMap::new();

        // 1. Exact structural matches shared across distinct candidates.
        // Keep the hottest representative per `(candidate_id, sexpr)` so a hot loop extracted
        // from `solve()` is never diluted or shadowed by an identical outer wrapper.
        let mut exact_groups: BTreeMap<(SourceLang, String), BTreeMap<&str, &ParsedHelper>> =
            BTreeMap::new();
        for helper in &parsed_fns {
            let entry = exact_groups
                .entry((helper.language, helper.tree.to_sexpr()))
                .or_default();
            let cid = helper.candidate_id.as_str();
            let replace = entry.get(cid).is_none_or(|prev| {
                helper.hotness_factor > prev.hotness_factor
                    || ((helper.hotness_factor - prev.hotness_factor).abs() < 1e-9
                        && helper.name.contains("_hot_loop_")
                        && !prev.name.contains("_hot_loop_"))
            });
            if replace {
                entry.insert(cid, helper);
            }
        }
        for ((lang, sexpr), by_cand) in exact_groups {
            if by_cand.len() < self.config.min_candidates {
                continue;
            }
            let group: Vec<&ParsedHelper> = by_cand.values().copied().collect();
            let cands: BTreeSet<String> = group.iter().map(|h| h.candidate_id.clone()).collect();
            let first = group
                .iter()
                .copied()
                .max_by(|a, b| a.hotness_factor.total_cmp(&b.hotness_factor))
                .unwrap_or(group[0]);
            let peer_snippet = group
                .iter()
                .find(|h| h.candidate_id != first.candidate_id)
                .map(|h| h.raw_source_snippet.clone());
            let body_size = first.tree.size();
            let arity = first.param_types.len();
            let raw_utility = mdl_compression_utility(body_size, arity, cands.len());
            // Penalize tiny Python `def` wrappers inside hot loops to favor zero-frame inline kernels.
            let call_frame_penalty = if lang == SourceLang::Python && body_size < 10 {
                4
            } else {
                0
            };
            let avg_hotness = mean_f64(group.iter().map(|h| h.hotness_factor));
            let avg_speedup = mean_f64(group.iter().map(|h| h.relative_speedup));
            let base_util = raw_utility - call_frame_penalty;
            let utility = if base_util > 0 {
                ((base_util as f64) * avg_hotness * avg_speedup).round() as i64
            } else {
                base_util
            };
            if utility < self.config.min_utility {
                continue;
            }
            let id = primitive_id(lang, &sexpr, &first.param_types, &first.return_type);
            let name = sanitize_primitive_name(&first.name, &id);
            discovered.insert(
                id.clone(),
                ExtractedPrimitive {
                    id,
                    name,
                    language: lang,
                    arity,
                    param_types: first.param_types.clone(),
                    return_type: first.return_type.clone(),
                    body_sexpr: sexpr,
                    body_size,
                    occurrence_count: cands.len(),
                    source_candidate_ids: cands.into_iter().collect(),
                    mdl_utility: utility,
                    verified: false,
                    verification_note: None,
                    raw_source_snippet: Some(first.raw_source_snippet.clone()),
                    peer_source_snippet: peer_snippet,
                    hotness_factor: avg_hotness,
                    relative_speedup_weight: avg_speedup,
                },
            );
        }

        // 2. Pairwise top-down anti-unification across distinct candidates of the same language.
        let mut patterns: BTreeMap<(SourceLang, String), AntiUnifiedPattern> = BTreeMap::new();
        for i in 0..parsed_fns.len() {
            for j in (i + 1)..parsed_fns.len() {
                let a = &parsed_fns[i];
                let b = &parsed_fns[j];
                if a.language != b.language || a.candidate_id == b.candidate_id {
                    continue;
                }
                let mut hole_map = BTreeMap::new();
                let mut next_hole = 0usize;
                let au = anti_unify(&a.tree, &b.tree, &mut hole_map, &mut next_hole);
                let size = au.size();
                // Skip degenerate single-hole templates or tiny fragments.
                if size < self.config.min_body_size
                    || size > self.config.max_body_size
                    || matches!(au, SExpr::Hole(_))
                {
                    continue;
                }
                let sexpr = au.to_sexpr();
                let ptypes = if next_hole > 0 {
                    vec!["any".to_owned(); next_hole]
                } else {
                    a.param_types.clone()
                };
                patterns
                    .entry((a.language, sexpr))
                    .or_insert_with(|| AntiUnifiedPattern {
                        tree: au,
                        hole_count: next_hole,
                        sample_name: a.name.clone(),
                        param_types: ptypes,
                        return_type: a.return_type.clone(),
                        raw_source_snippet: a.raw_source_snippet.clone(),
                        peer_source_snippet: (next_hole == 0).then(|| b.raw_source_snippet.clone()),
                    });
            }
        }

        for ((lang, sexpr), pat_info) in patterns {
            let mut matching_cands = BTreeSet::new();
            let mut matched_hotness = Vec::new();
            let mut matched_speedup = Vec::new();
            for helper in &parsed_fns {
                if helper.language != lang {
                    continue;
                }
                let mut bindings = BTreeMap::new();
                if matches_pattern(&pat_info.tree, &helper.tree, &mut bindings) {
                    matching_cands.insert(helper.candidate_id.clone());
                    matched_hotness.push(helper.hotness_factor);
                    matched_speedup.push(helper.relative_speedup);
                }
            }
            if matching_cands.len() < self.config.min_candidates {
                continue;
            }
            let body_size = pat_info.tree.size();
            let arity = if pat_info.hole_count > 0 {
                pat_info.hole_count
            } else {
                pat_info.param_types.len()
            };
            let raw_utility = mdl_compression_utility(body_size, arity, matching_cands.len());
            let avg_hotness = mean_f64(matched_hotness.into_iter());
            let avg_speedup = mean_f64(matched_speedup.into_iter());
            let utility = if raw_utility > 0 {
                ((raw_utility as f64) * avg_hotness * avg_speedup).round() as i64
            } else {
                raw_utility
            };
            if utility < self.config.min_utility {
                continue;
            }
            let id = primitive_id(lang, &sexpr, &pat_info.param_types, &pat_info.return_type);
            let candidate = ExtractedPrimitive {
                id: id.clone(),
                name: sanitize_primitive_name(&pat_info.sample_name, &id),
                language: lang,
                arity,
                param_types: pat_info.param_types,
                return_type: pat_info.return_type,
                body_sexpr: sexpr,
                body_size,
                occurrence_count: matching_cands.len(),
                source_candidate_ids: matching_cands.into_iter().collect(),
                mdl_utility: utility,
                verified: false,
                verification_note: None,
                raw_source_snippet: Some(pat_info.raw_source_snippet),
                peer_source_snippet: pat_info.peer_source_snippet,
                hotness_factor: avg_hotness,
                relative_speedup_weight: avg_speedup,
            };
            discovered
                .entry(id)
                .and_modify(|existing| {
                    if candidate.mdl_utility > existing.mdl_utility {
                        *existing = candidate.clone();
                    }
                })
                .or_insert(candidate);
        }

        let mut merged: BTreeMap<String, ExtractedPrimitive> = self
            .primitives
            .drain(..)
            .map(|p| (p.id.clone(), p))
            .collect();
        for (id, item) in discovered {
            merged
                .entry(id)
                .and_modify(|prev| {
                    let was_verified = prev.verified;
                    let prev_note = prev.verification_note.clone();
                    if item.mdl_utility >= prev.mdl_utility {
                        *prev = item.clone();
                        prev.verified = was_verified;
                        prev.verification_note = prev_note;
                    }
                })
                .or_insert(item);
        }

        let mut out: Vec<ExtractedPrimitive> = merged.into_values().collect();
        out.sort_by(|a, b| {
            b.mdl_utility
                .cmp(&a.mdl_utility)
                .then_with(|| b.occurrence_count.cmp(&a.occurrence_count))
                .then_with(|| a.id.cmp(&b.id))
        });
        out.truncate(self.config.max_primitives);
        self.primitives = out.clone();
        out
    }

    /// Records whether a subsequent candidate `source` adopts any stored primitive (by function
    /// name/stem or normalized structural S-expression match) and returns matched primitive IDs.
    pub fn record_candidate_adoption(&mut self, source: &str) -> Vec<String> {
        self.candidates_checked_for_adoption =
            self.candidates_checked_for_adoption.saturating_add(1);
        if self.primitives.is_empty() || source.trim().is_empty() {
            return Vec::new();
        }
        let mut scratch = PrimitiveExtractionStats::default();
        let py_helpers = parse_python_helpers_with_stats(source, &mut scratch);
        let rs_helpers = parse_rust_helpers_with_stats(source, &mut scratch);
        let mut candidate_sexprs: BTreeSet<String> = BTreeSet::new();
        for (lang, h) in py_helpers
            .into_iter()
            .map(|h| (SourceLang::Python, h))
            .chain(rs_helpers.into_iter().map(|h| (SourceLang::Rust, h)))
        {
            let norm = normalize_sexpr_tree(&h.body_expr, &h.params).or_else(|| {
                (lang == SourceLang::Python)
                    .then(|| {
                        super::procedural_norm::normalize_procedural_sexpr(&h.body_lines, &h.params)
                    })
                    .flatten()
            });
            if let Some(tree) = norm {
                candidate_sexprs.insert(tree.to_sexpr());
            }
        }
        let mut adopted = Vec::new();
        for prim in &self.primitives {
            let suffix = prim.id.strip_prefix("prim_").unwrap_or(&prim.id);
            let stem = prim
                .name
                .strip_suffix(&format!("_{suffix}"))
                .unwrap_or(&prim.name);
            let name_hit = source.contains(&format!("{}(", prim.name))
                || (!stem.is_empty()
                    && stem.len() >= 3
                    && !stem.starts_with("solve_hot_loop")
                    && (source.contains(&format!("def {stem}("))
                        || source.contains(&format!("fn {stem}("))
                        || source.contains(&format!("{stem}("))));
            let sexpr_hit = candidate_sexprs.contains(&prim.body_sexpr);
            if name_hit || sexpr_hit {
                adopted.push(prim.id.clone());
                let cnt = self
                    .per_primitive_adoptions
                    .entry(prim.id.clone())
                    .or_insert(0);
                *cnt = cnt.saturating_add(1);
            }
        }
        if !adopted.is_empty() {
            self.candidates_adopting_any = self.candidates_adopting_any.saturating_add(1);
        }
        adopted
    }

    /// Returns realized adoption rate (`candidates_adopting_any / candidates_checked_for_adoption`).
    #[must_use]
    pub fn adoption_rate(&self) -> f64 {
        if self.candidates_checked_for_adoption == 0 {
            0.0
        } else {
            ((self.candidates_adopting_any as f64) / (self.candidates_checked_for_adoption as f64))
                .clamp(0.0, 1.0)
        }
    }

    /// Returns `(candidates_adopting_any, candidates_checked_for_adoption)`.
    #[must_use]
    pub const fn adoption_counts(&self) -> (u64, u64) {
        (
            self.candidates_adopting_any,
            self.candidates_checked_for_adoption,
        )
    }

    /// Returns per-primitive adoption counts keyed by primitive ID.
    #[must_use]
    pub const fn per_primitive_adoptions(&self) -> &BTreeMap<String, u64> {
        &self.per_primitive_adoptions
    }

    /// Formats a concise textual digest of top primitives for prompt injection.
    #[must_use]
    pub fn format_library_digest(&self, max_items: usize) -> String {
        self.primitives
            .iter()
            .take(max_items)
            .map(|p| {
                format!(
                    "{}({}) -> {} [util={}, occ={}, verified={}] {}",
                    p.name,
                    p.param_types.join(", "),
                    p.return_type,
                    p.mdl_utility,
                    p.occurrence_count,
                    p.verified,
                    p.body_sexpr
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Computes top-down MDL compression utility `U(A; C) = (size(B) - arity(A) - 1) * |occ| - size(B)`.
#[must_use]
pub const fn mdl_compression_utility(body_size: usize, arity: usize, occurrences: usize) -> i64 {
    let b = body_size as i64;
    let a = arity as i64;
    let occ = occurrences as i64;
    (b - a - 1) * occ - b
}

#[derive(Debug, Clone)]
struct RawHelper {
    name: String,
    params: Vec<String>,
    param_types: Vec<String>,
    return_type: String,
    body_expr: String,
    body_lines: Vec<String>,
    raw_source_snippet: String,
    hotness_factor: f64,
}

#[derive(Debug, Clone)]
struct AntiUnifiedPattern {
    tree: SExpr,
    hole_count: usize,
    sample_name: String,
    param_types: Vec<String>,
    return_type: String,
    raw_source_snippet: String,
    peer_source_snippet: Option<String>,
}

#[derive(Debug, Clone)]
struct ParsedHelper {
    candidate_id: String,
    language: SourceLang,
    name: String,
    param_types: Vec<String>,
    return_type: String,
    raw_source_snippet: String,
    hotness_factor: f64,
    relative_speedup: f64,
    tree: SExpr,
}

fn compute_candidate_relative_speedup(score: f64, baseline_score: f64) -> f64 {
    if !score.is_finite() || !baseline_score.is_finite() {
        return 1.0;
    }
    if baseline_score > 1e-9 && score > 0.0 {
        (score / baseline_score).clamp(0.5, 10.0)
    } else {
        (1.0 + (score - baseline_score).max(0.0)).clamp(0.5, 10.0)
    }
}

fn mean_f64(iter: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for v in iter {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count == 0 {
        1.0
    } else {
        sum / (count as f64)
    }
}

fn estimate_helper_hotness(full_source: &str, helper_name: &str, body_lines: &[String]) -> f64 {
    let loop_lines = body_lines
        .iter()
        .filter(|l| {
            let t = l.trim_start();
            t.starts_with("for ") || t.starts_with("while ") || t.starts_with("loop ")
        })
        .count();
    let call_pat = format!("{helper_name}(");
    let mut in_loop_calls = 0usize;
    let mut in_loop = false;
    for line in full_source.lines() {
        let t = line.trim_start();
        if t.starts_with("def ") || t.starts_with("fn ") {
            in_loop = false;
        } else if t.starts_with("for ") || t.starts_with("while ") || t.starts_with("loop ") {
            in_loop = true;
        }
        if in_loop && t.contains(&call_pat) && !t.starts_with("def ") && !t.starts_with("fn ") {
            in_loop_calls += 1;
        }
    }
    (1.0 + 0.5 * (loop_lines as f64) + 0.5 * (in_loop_calls as f64)).clamp(1.0, 5.0)
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum SExpr {
    Atom(String),
    Hole(usize),
    List(String, Vec<SExpr>),
}

impl SExpr {
    fn size(&self) -> usize {
        match self {
            Self::Atom(_) | Self::Hole(_) => 1,
            Self::List(_, children) => 1 + children.iter().map(Self::size).sum::<usize>(),
        }
    }

    fn to_sexpr(&self) -> String {
        match self {
            Self::Atom(s) => s.clone(),
            Self::Hole(i) => format!("?h{i}"),
            Self::List(head, children) => {
                if children.is_empty() {
                    format!("({head})")
                } else {
                    let args = children
                        .iter()
                        .map(Self::to_sexpr)
                        .collect::<Vec<_>>()
                        .join(" ");
                    format!("({head} {args})")
                }
            }
        }
    }
}

fn anti_unify(
    lhs: &SExpr,
    rhs: &SExpr,
    hole_map: &mut BTreeMap<(SExpr, SExpr), usize>,
    next_hole: &mut usize,
) -> SExpr {
    if lhs == rhs {
        return lhs.clone();
    }
    if let (SExpr::List(hl, cl), SExpr::List(hr, cr)) = (lhs, rhs)
        && hl == hr
        && cl.len() == cr.len()
    {
        let merged = cl
            .iter()
            .zip(cr.iter())
            .map(|(x, y)| anti_unify(x, y, hole_map, next_hole))
            .collect();
        return SExpr::List(hl.clone(), merged);
    }
    let key = (lhs.clone(), rhs.clone());
    if let Some(&hole_idx) = hole_map.get(&key) {
        return SExpr::Hole(hole_idx);
    }
    let hole_idx = *next_hole;
    *next_hole += 1;
    hole_map.insert(key, hole_idx);
    SExpr::Hole(hole_idx)
}

fn matches_pattern(pat: &SExpr, target: &SExpr, bindings: &mut BTreeMap<usize, SExpr>) -> bool {
    match pat {
        SExpr::Hole(i) => {
            if let Some(prev) = bindings.get(i) {
                prev == target
            } else {
                bindings.insert(*i, target.clone());
                true
            }
        }
        SExpr::Atom(a) => matches!(target, SExpr::Atom(b) if a == b),
        SExpr::List(hp, cp) => match target {
            SExpr::List(ht, ct) if hp == ht && cp.len() == ct.len() => cp
                .iter()
                .zip(ct.iter())
                .all(|(p, t)| matches_pattern(p, t, bindings)),
            _ => false,
        },
    }
}

fn is_excluded_entrypoint_name(name: &str) -> bool {
    matches!(
        name,
        "main" | "_run_cli" | "run_cli" | "evaluate" | "solve_all" | "cli"
    )
}

fn parse_python_helpers_with_stats(
    code: &str,
    stats: &mut PrimitiveExtractionStats,
) -> Vec<RawHelper> {
    let lines: Vec<&str> = code.lines().collect();
    let mut helpers = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let raw_line = lines[i];
        let trimmed = raw_line.trim_start();
        let base_indent = raw_line.len() - trimmed.len();
        if let Some(after_def) = trimmed.strip_prefix("def ")
            && let Some(open) = after_def.find('(')
            && let Some(close) = after_def[open..].find(')')
        {
            stats.helpers_seen += 1;
            let name = after_def[..open].trim().to_owned();
            let params_raw = &after_def[open + 1..open + close];
            let tail = &after_def[open + close + 1..];
            let return_type = tail
                .split_once("->")
                .map(|(_, r)| r.trim_end_matches(':').trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "any".to_owned());
            let (params, param_types) = parse_param_list(params_raw, SourceLang::Python);

            let mut indented_body: Vec<(usize, &str)> = Vec::new();
            let mut j = i + 1;
            while j < lines.len() {
                let bl = lines[j];
                let bt = bl.trim();
                if bt.is_empty() || bt.starts_with('#') {
                    j += 1;
                    continue;
                }
                let indent = bl.len() - bl.trim_start().len();
                if indent <= base_indent {
                    break;
                }
                indented_body.push((indent, bl));
                j += 1;
            }
            if !name.is_empty() && !indented_body.is_empty() {
                if is_excluded_entrypoint_name(&name) || params.is_empty() {
                    stats.rejected_impure += 1;
                } else if indented_body.len() > MAX_HELPER_BODY_LINES {
                    stats.rejected_too_long += 1;
                    extract_monolithic_py_hot_loops(&name, &indented_body, &mut helpers, stats);
                } else {
                    let min_body_indent = indented_body
                        .iter()
                        .map(|(ind, _)| *ind)
                        .min()
                        .unwrap_or(base_indent + 4);
                    let mut snippet_lines = Vec::with_capacity(indented_body.len() + 1);
                    snippet_lines.push(trimmed.to_owned());
                    let mut trimmed_body_lines = Vec::with_capacity(indented_body.len());
                    for &(ind, bl) in &indented_body {
                        let rel = ind.saturating_sub(min_body_indent);
                        snippet_lines.push(format!("    {}{}", " ".repeat(rel), bl.trim_start()));
                        trimmed_body_lines.push(bl.trim().to_owned());
                    }
                    let body_expr = trimmed_body_lines.join(" ; ");
                    if is_impure_or_unsupported_helper(&body_expr, SourceLang::Python) {
                        stats.rejected_impure += 1;
                        if name == "solve" {
                            extract_monolithic_py_hot_loops(
                                &name,
                                &indented_body,
                                &mut helpers,
                                stats,
                            );
                        }
                    } else {
                        let hotness_factor =
                            estimate_helper_hotness(code, &name, &trimmed_body_lines);
                        helpers.push(RawHelper {
                            name: name.clone(),
                            params,
                            param_types,
                            return_type,
                            body_expr,
                            body_lines: trimmed_body_lines,
                            raw_source_snippet: snippet_lines.join("\n"),
                            hotness_factor,
                        });
                        if name == "solve" {
                            extract_monolithic_py_hot_loops(
                                &name,
                                &indented_body,
                                &mut helpers,
                                stats,
                            );
                        }
                    }
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }
    helpers
}

fn parse_rust_helpers_with_stats(
    code: &str,
    stats: &mut PrimitiveExtractionStats,
) -> Vec<RawHelper> {
    let mut helpers = Vec::new();
    let bytes = code.as_bytes();
    let mut pos = 0;
    while let Some(rel) = code[pos..].find("fn ") {
        let abs = pos + rel;
        let prev_ok = abs == 0 || {
            let b = bytes[abs - 1];
            !b.is_ascii_alphanumeric() && b != b'_'
        };
        if !prev_ok {
            pos = abs + 3;
            continue;
        }
        let after = &code[abs + 3..];
        let Some(open) = after.find('(') else {
            break;
        };
        let name = after[..open].trim().to_owned();
        if !is_ident(&name) {
            pos = abs + 3;
            continue;
        }
        let Some(close) = find_matching_delim(&after[open..], '(', ')') else {
            break;
        };
        let params_raw = &after[open + 1..open + close];
        let sig_tail = &after[open + close + 1..];
        let Some(brace_rel) = sig_tail.find('{') else {
            pos = abs + 3;
            continue;
        };
        let ret_part = sig_tail[..brace_rel].trim();
        let return_type = ret_part
            .split_once("->")
            .map(|(_, r)| r.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "()".to_owned());
        let brace_slice = &sig_tail[brace_rel..];
        let Some(brace_end) = find_matching_delim(brace_slice, '{', '}') else {
            break;
        };
        stats.helpers_seen += 1;
        let body_raw = brace_slice[1..brace_end].trim();
        let (params, param_types) = parse_param_list(params_raw, SourceLang::Rust);
        if !body_raw.is_empty() {
            let body_lines: Vec<String> = body_raw
                .lines()
                .map(|l| strip_rust_comment(l).trim().to_owned())
                .filter(|l| !l.is_empty())
                .collect();
            if is_excluded_entrypoint_name(&name) || params.is_empty() {
                stats.rejected_impure += 1;
            } else if body_lines.len() > MAX_HELPER_BODY_LINES {
                stats.rejected_too_long += 1;
            } else if !body_lines.is_empty() {
                let compact = body_lines.join(" ");
                if is_impure_or_unsupported_helper(&compact, SourceLang::Rust) {
                    stats.rejected_impure += 1;
                } else {
                    let raw_source_snippet = format!(
                        "fn {name}({params_raw}) -> {return_type} {{\n    {}\n}}",
                        body_lines.join("\n    ")
                    );
                    let hotness_factor = estimate_helper_hotness(code, &name, &body_lines);
                    helpers.push(RawHelper {
                        name,
                        params,
                        param_types,
                        return_type,
                        body_expr: compact,
                        body_lines,
                        raw_source_snippet,
                        hotness_factor,
                    });
                }
            }
        }
        pos = abs + 3 + open + close + 1 + brace_rel + brace_end + 1;
    }
    helpers
}

fn extract_monolithic_py_hot_loops(
    parent_name: &str,
    indented_body: &[(usize, &str)],
    helpers: &mut Vec<RawHelper>,
    stats: &mut PrimitiveExtractionStats,
) {
    let mut idx = 0usize;
    let mut block_seq = 0usize;
    while idx < indented_body.len() {
        let (loop_ind, raw_line) = indented_body[idx];
        let trimmed = raw_line.trim();
        let is_loop = (trimmed.starts_with("for ") || trimmed.starts_with("while "))
            && trimmed.ends_with(':');
        if !is_loop {
            idx += 1;
            continue;
        }
        let mut end = idx + 1;
        while end < indented_body.len() && indented_body[end].0 > loop_ind {
            end += 1;
        }
        let block = &indented_body[idx..end];
        if block.len() >= 2 && block.len() <= MAX_HELPER_BODY_LINES {
            let trimmed_lines: Vec<String> =
                block.iter().map(|(_, l)| l.trim().to_owned()).collect();
            let joined = trimmed_lines.join(" ; ");
            if !is_impure_or_unsupported_helper(&joined, SourceLang::Python) {
                let (params, out_var) = infer_py_loop_block_io(&trimmed_lines);
                if !params.is_empty()
                    && let Some(ret_var) = out_var
                {
                    let helper_name = format!("{parent_name}_hot_loop_{block_seq}");
                    block_seq += 1;
                    stats.helpers_seen += 1;
                    let mut snippet_lines = Vec::with_capacity(block.len() + 3);
                    snippet_lines.push(format!("def {helper_name}({}):", params.join(", ")));
                    let mut norm_body_lines = Vec::with_capacity(block.len() + 2);
                    // Include an immediate preceding scalar accumulator init if present (`acc = 0`).
                    let mut init_line_opt = None;
                    if idx > 0 {
                        let prev = indented_body[idx - 1].1.trim();
                        if let Some((lhs, rhs)) = prev.split_once('=')
                            && !rhs.starts_with('=')
                            && lhs.trim() == ret_var
                            && !rhs.contains('(')
                        {
                            init_line_opt = Some(prev.to_owned());
                        }
                    }
                    let mut effective_params = params.clone();
                    if let Some(init_line) = init_line_opt {
                        effective_params.retain(|p| p != &ret_var);
                        if !effective_params.is_empty() {
                            snippet_lines[0] =
                                format!("def {helper_name}({}):", effective_params.join(", "));
                            snippet_lines.push(format!("    {init_line}"));
                            norm_body_lines.push(init_line);
                        }
                    }
                    let final_params = if effective_params.is_empty() {
                        params
                    } else {
                        effective_params
                    };
                    let mut nested_loops = 0usize;
                    for &(ind, bl) in block {
                        let rel = ind.saturating_sub(loop_ind);
                        let t = bl.trim();
                        if t.starts_with("for ") || t.starts_with("while ") {
                            nested_loops += 1;
                        }
                        snippet_lines.push(format!("    {}{}", " ".repeat(rel), t));
                        norm_body_lines.push(t.to_owned());
                    }
                    snippet_lines.push(format!("    return {ret_var}"));
                    norm_body_lines.push(format!("return {ret_var}"));
                    let param_types = vec!["any".to_owned(); final_params.len()];
                    let hotness = (1.5 + 0.75 * (nested_loops.max(1) as f64)).clamp(1.5, 5.0);
                    helpers.push(RawHelper {
                        name: helper_name,
                        params: final_params,
                        param_types,
                        return_type: "any".to_owned(),
                        body_expr: norm_body_lines.join(" ; "),
                        body_lines: norm_body_lines,
                        raw_source_snippet: snippet_lines.join("\n"),
                        hotness_factor: hotness,
                    });
                }
            }
        }
        idx = end;
    }
}

fn infer_py_loop_block_io(lines: &[String]) -> (Vec<String>, Option<String>) {
    let mut local_bound: BTreeSet<String> = BTreeSet::new();
    let mut free_inputs: Vec<String> = Vec::new();
    let mut out_var: Option<String> = None;

    for line in lines {
        let trimmed = line.trim();
        let toks = tokenize_code(trimmed);
        if let Some(after_for) = trimmed.strip_prefix("for ")
            && let Some((lhs, rhs)) = after_for.split_once(" in ")
        {
            for t in tokenize_code(rhs.trim_end_matches(':')) {
                if is_ident(&t)
                    && !is_reserved_or_builtin(&t)
                    && !local_bound.contains(&t)
                    && !free_inputs.contains(&t)
                {
                    free_inputs.push(t);
                }
            }
            for t in tokenize_code(lhs) {
                if is_ident(&t) && !is_reserved_or_builtin(&t) {
                    local_bound.insert(t);
                }
            }
            continue;
        }
        // Detect augmented update `acc += ...` or `acc |= ...` as natural loop output.
        for op in ["+=", "-=", "*=", "|=", "&=", "^="] {
            if let Some((lhs, rhs)) = trimmed.split_once(op) {
                let target = lhs.trim();
                if is_ident(target) {
                    if !local_bound.contains(target) && !free_inputs.contains(&target.to_owned()) {
                        free_inputs.push(target.to_owned());
                    }
                    out_var = Some(target.to_owned());
                    for t in tokenize_code(rhs) {
                        if is_ident(&t)
                            && !is_reserved_or_builtin(&t)
                            && !local_bound.contains(&t)
                            && !free_inputs.contains(&t)
                        {
                            free_inputs.push(t);
                        }
                    }
                    break;
                }
            }
        }
        if let Some((lhs, rhs)) = trimmed.split_once('=')
            && !rhs.starts_with('=')
            && !lhs.ends_with(['=', '!', '<', '>', '+', '-', '*', '|', '&', '^'])
        {
            let target = lhs.trim();
            for t in tokenize_code(rhs) {
                if is_ident(&t)
                    && !is_reserved_or_builtin(&t)
                    && !local_bound.contains(&t)
                    && !free_inputs.contains(&t)
                {
                    free_inputs.push(t);
                }
            }
            if is_ident(target) {
                local_bound.insert(target.to_owned());
                if out_var.is_none() {
                    out_var = Some(target.to_owned());
                }
            }
            continue;
        }
        for (i, tok) in toks.iter().enumerate() {
            let is_attr = i > 0 && toks[i - 1] == ".";
            if !is_attr
                && is_ident(tok)
                && !is_reserved_or_builtin(tok)
                && !local_bound.contains(tok)
                && !free_inputs.contains(tok)
            {
                free_inputs.push(tok.clone());
            }
        }
    }
    (free_inputs, out_var)
}

fn parse_param_list(raw: &str, lang: SourceLang) -> (Vec<String>, Vec<String>) {
    let mut names = Vec::new();
    let mut types = Vec::new();
    for piece in raw.split(',') {
        let p = piece.trim();
        if p.is_empty() || p == "self" || p == "&self" || p == "&mut self" {
            continue;
        }
        let p = p.strip_prefix("mut ").unwrap_or(p);
        if let Some((n, t)) = p.split_once(':') {
            let clean_name = n.trim();
            let clean_type = t.split('=').next().unwrap_or("any").trim();
            if is_ident(clean_name) {
                names.push(clean_name.to_owned());
                types.push(if clean_type.is_empty() {
                    "any".to_owned()
                } else {
                    clean_type.to_owned()
                });
            }
        } else {
            let clean_name = p.split('=').next().unwrap_or("").trim();
            if is_ident(clean_name) {
                names.push(clean_name.to_owned());
                types.push(match lang {
                    SourceLang::Python => "any".to_owned(),
                    SourceLang::Rust => "unknown".to_owned(),
                });
            }
        }
    }
    (names, types)
}

fn is_impure_or_unsupported_helper(body: &str, lang: SourceLang) -> bool {
    let common_impure = [
        "sys.stdin",
        "sys.stdout",
        "sys.stderr",
        "os._exit",
        "posix._exit",
        "subprocess",
        "open(",
        "print(",
        "eval(",
        "exec(",
        "compile(",
        "import ",
        "from ",
        "std::io",
        "std::fs",
        "std::process",
        "Command::new",
    ];
    if common_impure.iter().any(|needle| body.contains(needle)) {
        return true;
    }
    if lang == SourceLang::Rust
        && (body.contains('"') || body.contains('\'') || body.contains('[') || body.contains(']'))
    {
        return true;
    }
    let tokens = tokenize_code(body);
    let mut paren_depth = 0i32;
    let mut bracket_depth = 0i32;
    let mut brace_depth = 0i32;
    for tok in &tokens {
        match tok.as_str() {
            "(" => paren_depth += 1,
            ")" => {
                paren_depth -= 1;
                if paren_depth < 0 {
                    return true;
                }
            }
            "[" => bracket_depth += 1,
            "]" => {
                bracket_depth -= 1;
                if bracket_depth < 0 {
                    return true;
                }
            }
            "{" => brace_depth += 1,
            "}" => {
                brace_depth -= 1;
                if brace_depth < 0 {
                    return true;
                }
            }
            "try" | "except" | "with" | "class" | "def" | "yield" | "raise" | "async" | "await"
            | "unsafe" => {
                return true;
            }
            "if" | "elif" | "else" | "for" | "while" | "match" | "loop" | "lambda"
                if lang == SourceLang::Rust =>
            {
                return true;
            }
            _ => {}
        }
    }
    paren_depth != 0 || bracket_depth != 0 || brace_depth != 0
}

fn normalize_sexpr_tree(body: &str, params: &[String]) -> Option<SExpr> {
    let tokens = tokenize_code(body);
    let mut locals: BTreeMap<String, String> = BTreeMap::new();
    let mut next_var = 0usize;
    for p in params {
        if !locals.contains_key(p) {
            locals.insert(p.clone(), format!("v{next_var}"));
            next_var += 1;
        }
    }
    let stmts = split_statements(&tokens);
    let mut nodes = Vec::new();
    for stmt in stmts {
        if !stmt.is_empty() {
            nodes.push(parse_stmt_tokens(stmt, &mut locals, &mut next_var)?);
        }
    }
    match nodes.len() {
        0 => None,
        1 => Some(nodes.remove(0)),
        _ => Some(SExpr::List("seq".to_owned(), nodes)),
    }
}

fn parse_stmt_tokens(
    tokens: &[String],
    locals: &mut BTreeMap<String, String>,
    next_var: &mut usize,
) -> Option<SExpr> {
    if tokens.first().map(String::as_str) == Some("return") {
        let rest = &tokens[1..];
        let inner = parse_expr_tokens(rest, locals, next_var)?;
        return Some(SExpr::List("return".to_owned(), vec![inner]));
    }
    if tokens.first().map(String::as_str) == Some("let") {
        let offset = if tokens.get(1).map(String::as_str) == Some("mut") {
            2
        } else {
            1
        };
        if let Some(eq_pos) = tokens.iter().position(|t| t == "=")
            && eq_pos > offset
            && is_ident(&tokens[offset])
        {
            let name = &tokens[offset];
            let slot = assign_local(name, locals, next_var);
            let rhs = parse_expr_tokens(&tokens[eq_pos + 1..], locals, next_var)?;
            return Some(SExpr::List("bind".to_owned(), vec![SExpr::Atom(slot), rhs]));
        }
        return None;
    }
    if let Some(eq_pos) = tokens.iter().position(|t| t == "=") {
        if eq_pos == 1 && is_ident(&tokens[0]) {
            let slot = assign_local(&tokens[0], locals, next_var);
            let rhs = parse_expr_tokens(&tokens[2..], locals, next_var)?;
            return Some(SExpr::List("bind".to_owned(), vec![SExpr::Atom(slot), rhs]));
        }
        return None;
    }
    parse_expr_tokens(tokens, locals, next_var)
}

fn parse_expr_tokens(
    tokens: &[String],
    locals: &mut BTreeMap<String, String>,
    next_var: &mut usize,
) -> Option<SExpr> {
    if tokens.is_empty() {
        return None;
    }
    let mut parser = ExprParser {
        tokens,
        pos: 0,
        locals,
        next_var,
        invalid: false,
    };
    let expr = parser.parse_bin(0);
    if parser.invalid || parser.pos != tokens.len() {
        return None;
    }
    Some(expr)
}

struct ExprParser<'a> {
    tokens: &'a [String],
    pos: usize,
    locals: &'a mut BTreeMap<String, String>,
    next_var: &'a mut usize,
    invalid: bool,
}

impl ExprParser<'_> {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.pos).map(String::as_str)
    }

    fn parse_bin(&mut self, min_prec: u8) -> SExpr {
        let mut lhs = self.parse_unary();
        while let Some(op) = self.peek() {
            let Some(prec) = bin_precedence(op) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            let op_name = op.to_owned();
            self.pos += 1;
            let rhs = self.parse_bin(prec + 1);
            lhs = SExpr::List(op_name, vec![lhs, rhs]);
        }
        lhs
    }

    fn parse_unary(&mut self) -> SExpr {
        if let Some(tok) = self.peek()
            && matches!(tok, "~" | "-" | "!" | "not")
        {
            let op = tok.to_owned();
            self.pos += 1;
            let inner = self.parse_unary();
            return SExpr::List(format!("u_{op}"), vec![inner]);
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> SExpr {
        let mut node = self.parse_primary();
        loop {
            if self.peek() == Some("(") {
                self.pos += 1;
                let mut args = vec![node];
                while let Some(tok) = self.peek() {
                    if tok == ")" {
                        self.pos += 1;
                        break;
                    }
                    args.push(self.parse_bin(0));
                    if self.peek() == Some(",") {
                        self.pos += 1;
                    }
                }
                node = SExpr::List("call".to_owned(), args);
            } else if self.peek() == Some(".") {
                self.pos += 1;
                let method = self.peek().unwrap_or("field").to_owned();
                if self.pos < self.tokens.len() {
                    self.pos += 1;
                }
                if self.peek() == Some("(") {
                    self.pos += 1;
                    let mut args = vec![node];
                    while let Some(tok) = self.peek() {
                        if tok == ")" {
                            self.pos += 1;
                            break;
                        }
                        args.push(self.parse_bin(0));
                        if self.peek() == Some(",") {
                            self.pos += 1;
                        }
                    }
                    node = SExpr::List(format!("method_{method}"), args);
                } else {
                    node = SExpr::List(format!("attr_{method}"), vec![node]);
                }
            } else {
                break;
            }
        }
        node
    }

    fn parse_primary(&mut self) -> SExpr {
        let Some(tok) = self.peek().map(str::to_owned) else {
            self.invalid = true;
            return SExpr::Atom("empty".to_owned());
        };
        self.pos += 1;
        if tok == "(" {
            let inner = self.parse_bin(0);
            if self.peek() == Some(")") {
                self.pos += 1;
            } else {
                self.invalid = true;
            }
            return inner;
        }
        if is_numeric_literal(&tok) {
            return SExpr::Atom(tok);
        }
        if is_reserved_or_builtin(&tok) {
            return SExpr::Atom(tok);
        }
        if is_ident(&tok) {
            let slot = assign_local(&tok, self.locals, self.next_var);
            return SExpr::Atom(slot);
        }
        self.invalid = true;
        SExpr::Atom(tok)
    }
}

pub(super) fn assign_local(
    name: &str,
    locals: &mut BTreeMap<String, String>,
    next_var: &mut usize,
) -> String {
    if let Some(existing) = locals.get(name) {
        return existing.clone();
    }
    let slot = format!("v{}", *next_var);
    *next_var += 1;
    locals.insert(name.to_owned(), slot.clone());
    slot
}

fn bin_precedence(op: &str) -> Option<u8> {
    match op {
        "or" | "||" => Some(1),
        "and" | "&&" => Some(2),
        "==" | "!=" | "<" | "<=" | ">" | ">=" => Some(3),
        "|" => Some(4),
        "^" => Some(5),
        "&" => Some(6),
        "<<" | ">>" => Some(7),
        "+" | "-" => Some(8),
        "*" | "/" | "//" | "%" => Some(9),
        _ => None,
    }
}

fn tokenize_code(code: &str) -> Vec<String> {
    let chars: Vec<char> = code.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
            continue;
        }
        if ch.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.')
            {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
            continue;
        }
        if i + 1 < chars.len() {
            let pair: String = [ch, chars[i + 1]].iter().collect();
            if matches!(
                pair.as_str(),
                "==" | "!=" | "<=" | ">=" | "<<" | ">>" | "//" | "&&" | "||"
            ) {
                tokens.push(pair);
                i += 2;
                continue;
            }
        }
        tokens.push(ch.to_string());
        i += 1;
    }
    tokens
}

fn split_statements(tokens: &[String]) -> Vec<&[String]> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, tok) in tokens.iter().enumerate() {
        if tok == ";" {
            if i > start {
                out.push(&tokens[start..i]);
            }
            start = i + 1;
        }
    }
    if start < tokens.len() {
        out.push(&tokens[start..]);
    }
    out
}

fn find_matching_delim(s: &str, open: char, close: char) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, ch) in s.char_indices() {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn strip_rust_comment(line: &str) -> &str {
    line.split_once("//").map_or(line, |(head, _)| head)
}

pub(super) fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(super) fn is_numeric_literal(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_digit())
}

pub(super) fn is_reserved_or_builtin(tok: &str) -> bool {
    matches!(
        tok,
        "return"
            | "if"
            | "else"
            | "elif"
            | "for"
            | "while"
            | "in"
            | "and"
            | "or"
            | "not"
            | "let"
            | "mut"
            | "True"
            | "False"
            | "true"
            | "false"
            | "None"
            | "min"
            | "max"
            | "abs"
            | "len"
            | "sum"
            | "range"
    )
}

fn primitive_id(lang: SourceLang, sexpr: &str, param_types: &[String], ret_type: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(lang.as_str().as_bytes());
    hasher.update(b"|");
    hasher.update(sexpr.as_bytes());
    hasher.update(b"|");
    hasher.update(param_types.join(",").as_bytes());
    hasher.update(b"|");
    hasher.update(ret_type.as_bytes());
    let digest = hasher.finalize();
    let hex: String = digest.iter().take(6).map(|b| format!("{b:02x}")).collect();
    format!("prim_{hex}")
}

fn sanitize_primitive_name(raw: &str, id: &str) -> String {
    let cleaned: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let compact = cleaned
        .split('_')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    let suffix = id.strip_prefix("prim_").unwrap_or(id);
    if compact.is_empty() {
        format!("helper_{suffix}")
    } else {
        // Drop any accidental trailing version marker like `_v2` from imported user helper names.
        let stem = strip_trailing_version_marker(&compact);
        format!("{stem}_{suffix}")
    }
}

fn strip_trailing_version_marker(s: &str) -> &str {
    if let Some((head, tail)) = s.rsplit_once('_')
        && tail.starts_with('v')
        && tail.len() > 1
        && tail[1..].chars().all(|c| c.is_ascii_digit())
    {
        return head;
    }
    s
}
