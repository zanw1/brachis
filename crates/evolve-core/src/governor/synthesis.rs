//! Synthesis pillar integration (`HydraPortfolio`, `ResidualCartAnalyzer`,
//! `CounterexampleArchive`, `EvaluatorInspector`, `ReformulationCatalog`,
//! `VerifiedPrimitiveBank`) and verified champion export for [`Governor`] and [`EngineHandle`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::cegis::{CounterexampleArchive, CounterexampleEntry};
use crate::error::{EvolveError, Result};
use crate::eval::python_bridge::validate_candidate_rel_path;
use crate::eval::{check_guard_metrics, is_champion_eligible_tier};
use crate::model::{AcceptanceState, CandidateId, EvalReport, EvalStatus, Program};
use crate::portfolio::{
    AdmissionOutcome, HydraConfig, HydraPortfolio, InstanceObservation, PortfolioMember,
    ResidualCartAnalyzer, ResidualCluster, costs_from_task_scores,
};
use crate::reformulate::{
    CandidateSource, EvaluatorContractDigest, EvaluatorInspector, MorphismQuery, RankedBlueprint,
    ReformulationCatalog, ReformulationMorphismKind, ResidualClusterStat, SourceLang,
    VerifiedPrimitiveBank,
};
use crate::selection::BottleneckItem;
use crate::storage::sqlite_synthesis::SynthesisItemRow;

use super::Governor;
use super::handle::EngineHandle;

/// Reserved row key in `portfolio_specialists` holding portfolio config and baseline costs.
pub(super) const PORTFOLIO_META_KEY: &str = "__portfolio_meta__";
/// Reserved row key in `verified_primitives` holding primitive-bank config thresholds.
pub(super) const PRIMITIVE_BANK_META_KEY: &str = "__primitive_bank_meta__";
/// Default maximum deduplicated counterexamples kept per run.
pub(super) const DEFAULT_COUNTEREXAMPLE_CAPACITY: usize = 64;
/// Default cost scale (ms) when converting unitless per-task scores into runtime costs.
const DEFAULT_SCORE_COST_SCALE_MS: f64 = 1_000.0;
/// Maximum distinct sibling tabu tags attached to one task ticket.
const MAX_SIBLING_TABU: usize = 12;
/// Maximum slowest representative instances surfaced inline on task tickets.
const MAX_SLOWEST_INSTANCES: usize = 3;
/// Maximum accepted elite candidates scanned during automatic primitive extraction.
const AUTO_EXTRACT_LIMIT: usize = 24;

/// Request payload for [`EngineHandle::export_champion`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExportChampionRequest {
    /// Destination directory (defaults to the run's `workspace_dir`).
    pub target_dir: Option<PathBuf>,
    /// When `true`, deletes unlisted files matching `clean_extensions` in touched directories.
    pub clean_unlisted_modules: bool,
    /// File extensions eligible for stale-module cleanup (defaults to `["py", "rs"]`).
    pub clean_extensions: Vec<String>,
    /// Relative paths or basenames explicitly protected from stale-module cleanup.
    pub preserve_files: Vec<String>,
}

/// SHA-256 verification summary for one exported champion file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedFileEntry {
    pub relative_path: String,
    pub bytes: usize,
    pub sha256: String,
}

/// Verified disk export summary returned by [`EngineHandle::export_champion`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportChampionOutput {
    pub candidate_id: CandidateId,
    pub target_dir: PathBuf,
    pub files: Vec<ExportedFileEntry>,
    pub removed_files: Vec<String>,
    pub manifest_sha256: String,
}

/// Combined digest, ranked reformulation blueprints, and MDL primitive extraction output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractPrimitivesBundle {
    pub evaluator_digest: Option<EvaluatorContractDigest>,
    pub ranked_blueprints: Vec<RankedBlueprint>,
    pub extracted_primitives: Vec<crate::reformulate::ExtractedPrimitive>,
    pub total_primitives: usize,
    pub candidates_scanned: usize,
    pub sibling_tabu: Vec<String>,
    #[serde(default)]
    pub diagnostics: crate::reformulate::PrimitiveExtractionStats,
}

/// Restores a [`HydraPortfolio`] losslessly from SQLite `portfolio_specialists` rows.
#[must_use]
pub(super) fn restore_portfolio(rows: &[SynthesisItemRow]) -> HydraPortfolio {
    let mut cfg = HydraConfig::default();
    let mut members = Vec::new();
    for row in rows {
        if row.item_id == PORTFOLIO_META_KEY {
            if let Ok(parsed) = serde_json::from_value::<HydraConfig>(row.payload.clone()) {
                cfg = parsed;
            }
            continue;
        }
        if let Ok(member) = serde_json::from_value::<PortfolioMember>(row.payload.clone()) {
            members.push(member);
        }
    }
    let assembled = serde_json::json!({
        "max_size": cfg.max_size.clamp(1, crate::portfolio::MAX_PORTFOLIO_SIZE),
        "min_vbs_gain_ratio": cfg.min_vbs_gain_ratio,
        "min_instances": cfg.min_instances.max(1),
        "baseline_costs_ms": cfg.baseline_costs_ms,
        "members": members,
    });
    serde_json::from_value(assembled).unwrap_or_else(|_| HydraPortfolio::with_config(cfg))
}

/// Serializes a [`HydraPortfolio`] into per-member rows plus config metadata row.
pub(super) fn serialize_portfolio_rows(
    portfolio: &HydraPortfolio,
) -> Vec<(String, serde_json::Value)> {
    let meta = HydraConfig {
        max_size: portfolio.max_size(),
        min_vbs_gain_ratio: portfolio.min_vbs_gain_ratio(),
        min_instances: portfolio.min_instances(),
        baseline_costs_ms: portfolio.baseline_costs_ms().clone(),
    };
    let mut rows = Vec::with_capacity(portfolio.len() + 1);
    if let Ok(val) = serde_json::to_value(meta) {
        rows.push((PORTFOLIO_META_KEY.to_owned(), val));
    }
    for member in portfolio.members() {
        if let Ok(val) = serde_json::to_value(member) {
            rows.push((member.candidate_id.clone(), val));
        }
    }
    rows
}

/// Restores a bounded [`CounterexampleArchive`] from SQLite rows.
#[must_use]
pub(super) fn restore_counterexamples(rows: &[SynthesisItemRow]) -> CounterexampleArchive {
    let mut archive = CounterexampleArchive::new(DEFAULT_COUNTEREXAMPLE_CAPACITY);
    for row in rows {
        if let Ok(entry) = serde_json::from_value::<CounterexampleEntry>(row.payload.clone()) {
            let _inserted = archive.insert(entry);
        }
    }
    archive
}

/// Restores a [`VerifiedPrimitiveBank`] losslessly from SQLite rows.
#[must_use]
pub(super) fn restore_primitive_bank(rows: &[SynthesisItemRow]) -> VerifiedPrimitiveBank {
    let mut config = crate::reformulate::PrimitiveBankConfig::default();
    let mut primitives = Vec::new();
    for row in rows {
        if row.item_id == PRIMITIVE_BANK_META_KEY {
            if let Ok(parsed) = serde_json::from_value(row.payload.clone()) {
                config = parsed;
            }
            continue;
        }
        if let Ok(prim) =
            serde_json::from_value::<crate::reformulate::ExtractedPrimitive>(row.payload.clone())
        {
            primitives.push(prim);
        }
    }
    let assembled = serde_json::json!({
        "config": config,
        "primitives": primitives,
    });
    serde_json::from_value(assembled).unwrap_or_else(|_| VerifiedPrimitiveBank::new(config))
}

/// Serializes a [`VerifiedPrimitiveBank`] into per-primitive rows plus config metadata row.
pub(super) fn serialize_primitive_rows(
    bank: &VerifiedPrimitiveBank,
) -> Vec<(String, serde_json::Value)> {
    let mut rows = Vec::with_capacity(bank.primitives().len() + 1);
    if let Ok(val) = serde_json::to_value(bank.config()) {
        rows.push((PRIMITIVE_BANK_META_KEY.to_owned(), val));
    }
    for prim in bank.primitives() {
        if let Ok(val) = serde_json::to_value(prim) {
            rows.push((prim.id.clone(), val));
        }
    }
    rows
}

/// Extracts strictly positive finite per-instance runtime costs from an [`EvalReport`],
/// falling back to `costs_from_task_scores` when only higher-is-better task scores exist.
#[must_use]
pub fn collect_instance_costs(report: &EvalReport) -> Option<BTreeMap<String, f64>> {
    let direct: BTreeMap<String, f64> = report
        .measurements
        .per_instance_cost_ms
        .iter()
        .filter(|(_, c)| c.is_finite() && **c > 0.0)
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    if !direct.is_empty() {
        return Some(direct);
    }
    if !report.measurements.per_task_scores.is_empty() {
        let converted = costs_from_task_scores(
            &report.measurements.per_task_scores,
            DEFAULT_SCORE_COST_SCALE_MS,
        );
        if !converted.is_empty() {
            return Some(converted);
        }
    }
    None
}

/// Extracts named per-instance numeric feature vectors from an [`EvalReport`].
#[must_use]
pub fn extract_instance_features(report: &EvalReport) -> BTreeMap<String, BTreeMap<String, f64>> {
    let names = &report.measurements.instance_feature_names;
    let mut out = BTreeMap::new();
    for (instance_id, vals) in &report.measurements.instance_features {
        let mut fmap = BTreeMap::new();
        for (idx, &v) in vals.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let key = names
                .get(idx)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| format!("f{idx}"));
            fmap.insert(key, v);
        }
        if !fmap.is_empty() {
            out.insert(instance_id.clone(), fmap);
        }
    }
    out
}

/// Inspects `evaluator_file` when configured and present on disk.
#[must_use]
pub(super) fn inspect_evaluator_file(
    evaluator_file: Option<&Path>,
) -> Option<EvaluatorContractDigest> {
    let path = evaluator_file?;
    if !path.is_file() {
        return None;
    }
    match EvaluatorInspector::inspect_path(path) {
        Ok(digest) => Some(digest),
        Err(err) => {
            tracing::debug!(path = %path.display(), error = %err, "evaluator contract inspection skipped");
            None
        }
    }
}

fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

fn parse_source_lang(lang: &str) -> SourceLang {
    if lang.trim().eq_ignore_ascii_case("rust") {
        SourceLang::Rust
    } else {
        SourceLang::Python
    }
}

fn candidate_label(program: &Program) -> String {
    program
        .paradigm
        .as_deref()
        .or_else(|| program.effective_changes_description())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.chars().take(64).collect())
        .unwrap_or_else(|| format!("cand_{}", program.iteration_found))
}

fn collect_source_text(program: &Program) -> String {
    if !program.candidate_files.is_empty() {
        program
            .candidate_files
            .values()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n")
    } else {
        program.code.clone()
    }
}

impl Governor {
    /// Returns the active Hydra specialist portfolio.
    #[must_use]
    pub fn portfolio(&self) -> &HydraPortfolio {
        &self.portfolio
    }

    /// Returns the persisted CEGIS counterexample archive.
    #[must_use]
    pub fn counterexamples(&self) -> &CounterexampleArchive {
        &self.counterexamples
    }

    /// Returns the persisted MDL verified primitive bank.
    #[must_use]
    pub fn primitive_bank(&self) -> &VerifiedPrimitiveBank {
        &self.primitive_bank
    }

    /// Returns the static contract digest of `config.evaluator_file`, if available.
    #[must_use]
    pub fn evaluator_digest(&self) -> Option<&EvaluatorContractDigest> {
        self.evaluator_digest.as_ref()
    }

    /// Non-mutating check testing whether `program` yields a genuine marginal VBS gain over
    /// the current non-empty [`HydraPortfolio`].
    #[must_use]
    pub(super) fn check_hydra_vbs_gain(
        &self,
        program: &Program,
        report: &EvalReport,
    ) -> Option<AdmissionOutcome> {
        if self.portfolio.is_empty() {
            return None;
        }
        let costs = collect_instance_costs(report)?;
        let member = PortfolioMember::new(program.id.to_string(), candidate_label(program), costs);
        let mut scratch = self.portfolio.clone();
        let outcome = scratch.try_admit(member);
        (outcome.admitted && outcome.won_instances > 0 && outcome.vbs_rel_gain_ratio > 0.0)
            .then_some(outcome)
    }

    /// Admits `program` into `self.portfolio` when it seeds the portfolio, is promoted as global
    /// champion, or strictly improves VBS, returning full-table SQLite sync rows when updated.
    pub(super) fn record_portfolio_member_if_gained(
        &mut self,
        program: &Program,
        report: &EvalReport,
        champion_promoted: bool,
    ) -> Option<Vec<(String, serde_json::Value)>> {
        let costs = collect_instance_costs(report)?;
        let member = PortfolioMember::new(program.id.to_string(), candidate_label(program), costs);
        if champion_promoted {
            let outcome = self.portfolio.upsert_champion(member);
            return outcome
                .admitted
                .then(|| serialize_portfolio_rows(&self.portfolio));
        }
        let should_try = self.portfolio.is_empty() || program.is_accepted();
        if !should_try {
            return None;
        }
        let outcome = self.portfolio.try_admit(member);
        outcome
            .admitted
            .then(|| serialize_portfolio_rows(&self.portfolio))
    }

    /// Aggregates named per-instance feature vectors across archived candidates.
    #[must_use]
    pub(super) fn collect_archive_instance_features(
        &self,
    ) -> BTreeMap<String, BTreeMap<String, f64>> {
        let mut features = BTreeMap::new();
        for prog in self.archive.all_programs() {
            if let Some(ref rep) = prog.eval_report {
                for (inst, fmap) in extract_instance_features(rep) {
                    features.insert(inst, fmap);
                }
            }
        }
        features
    }

    /// Computes distinct paradigms / short hypothesis tags already tried by children of `parent_id`.
    #[must_use]
    pub(super) fn compute_sibling_tabu(&self, parent_id: Option<CandidateId>) -> Vec<String> {
        let Some(pid) = parent_id else {
            return Vec::new();
        };
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        let mut push_tag = |raw: &str| {
            let trimmed = raw.trim();
            if trimmed.is_empty() || out.len() >= MAX_SIBLING_TABU {
                return;
            }
            let key = trimmed.to_ascii_lowercase();
            if seen.insert(key) {
                out.push(trimmed.chars().take(64).collect());
            }
        };
        for prog in self.archive.all_programs().chain(self.trace_history.iter()) {
            if prog.parent_id != Some(pid) {
                continue;
            }
            if let Some(ref par) = prog.paradigm {
                push_tag(par);
            } else if let Some(desc) = prog.effective_changes_description()
                && desc.chars().count() <= 48
            {
                push_tag(desc);
            }
        }
        out
    }

    /// Computes the highest-impact residual instance cluster using depth-bounded weighted CART.
    #[must_use]
    pub(super) fn compute_top_residual_cluster(&self) -> Option<ResidualCluster> {
        let feats = self.collect_archive_instance_features();
        let eval = self.portfolio.evaluate();
        let mut obs = Vec::new();
        if !eval.per_instance_vbs_ms.is_empty() {
            for (inst, &cost) in &eval.per_instance_vbs_ms {
                let share = eval
                    .per_instance_residual_share
                    .get(inst)
                    .copied()
                    .unwrap_or(0.0);
                obs.push(InstanceObservation {
                    instance_id: inst.clone(),
                    features: feats.get(inst).cloned().unwrap_or_default(),
                    residual_time_share: share,
                    cost_ms: cost,
                });
            }
        } else if let Some(best_rep) = self.best_program().and_then(|p| p.eval_report.as_ref())
            && let Some(costs) = collect_instance_costs(best_rep)
        {
            let total: f64 = costs.values().sum();
            for (inst, cost) in costs {
                obs.push(InstanceObservation {
                    instance_id: inst.clone(),
                    features: feats.get(&inst).cloned().unwrap_or_default(),
                    residual_time_share: if total > 1e-12 { cost / total } else { 0.0 },
                    cost_ms: cost,
                });
            }
        }
        if obs.is_empty() {
            return None;
        }
        ResidualCartAnalyzer::new().analyze(&obs).into_iter().next()
    }

    /// Extracts up to 3 slowest `(instance_id, cost_ms)` pairs from the top residual cluster,
    /// portfolio VBS, or champion instance timings.
    #[must_use]
    pub(super) fn compute_slowest_instances(
        &self,
        top_cluster: Option<&ResidualCluster>,
    ) -> Vec<(String, f64)> {
        if let Some(cluster) = top_cluster
            && !cluster.slowest_instances.is_empty()
        {
            return cluster
                .slowest_instances
                .iter()
                .take(MAX_SLOWEST_INSTANCES)
                .cloned()
                .collect();
        }
        let mut pairs: Vec<(String, f64)> = {
            let eval = self.portfolio.evaluate();
            if !eval.per_instance_vbs_ms.is_empty() {
                eval.per_instance_vbs_ms.into_iter().collect()
            } else if let Some(rep) = self.best_program().and_then(|p| p.eval_report.as_ref())
                && let Some(costs) = collect_instance_costs(rep)
            {
                costs.into_iter().collect()
            } else {
                Vec::new()
            }
        };
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs.truncate(MAX_SLOWEST_INSTANCES);
        pairs
    }

    /// Ranks untried reformulation blueprints avoiding `dead_ends` and `sibling_tabu`.
    #[must_use]
    pub(super) fn rank_reformulation_blueprints(
        &self,
        bottlenecks: &[BottleneckItem],
        compile_tax_pct: Option<f64>,
        top_cluster: Option<&ResidualCluster>,
        sibling_tabu: &[String],
        extra_keywords: &[String],
    ) -> Vec<RankedBlueprint> {
        let dead_ends: Vec<String> = self.dead_ends.iter().map(|d| d.paradigm.clone()).collect();
        let residual_stats: Vec<ResidualClusterStat> = top_cluster
            .into_iter()
            .map(|c| ResidualClusterStat {
                label: c.predicate.clone(),
                residual_time_share_pct: c.residual_time_share_pct,
                mean_cost_ms: c.mean_cost_ms,
                instance_count: c.instance_count,
                predicate: c.predicate.clone(),
            })
            .collect();
        let mut tried_morphisms = Vec::new();
        for kind in ReformulationMorphismKind::all() {
            let k_str = kind.as_str();
            let dir_id = ReformulationCatalog::new()
                .blueprint(*kind)
                .direction_id
                .to_ascii_lowercase();
            let was_tried = self.trace_history.iter().any(|p| {
                p.paradigm.as_deref().is_some_and(|par| {
                    let low = par.to_ascii_lowercase();
                    low.contains(k_str) || low.contains(&dir_id)
                }) || p.effective_changes_description().is_some_and(|desc| {
                    let low = desc.to_ascii_lowercase();
                    low.contains(k_str) || low.contains(&dir_id)
                })
            }) || self.dead_ends.iter().any(|d| {
                let low = d.paradigm.to_ascii_lowercase();
                low.contains(k_str) || low.contains(&dir_id)
            });
            if was_tried {
                tried_morphisms.push(*kind);
            }
        }
        let mut keywords = extra_keywords.to_vec();
        if let Some(ref digest) = self.evaluator_digest {
            for p in &digest.penalty_constants {
                keywords.push(p.name.clone());
            }
            for s in &digest.cascade_stages {
                keywords.push(s.clone());
            }
        }
        ReformulationCatalog::new().rank(&MorphismQuery {
            bottlenecks,
            compile_tax_pct: compile_tax_pct.unwrap_or(0.0),
            residual_clusters: &residual_stats,
            dead_ends: &dead_ends,
            sibling_tabu,
            tried_morphisms: &tried_morphisms,
            problem_keywords: &keywords,
        })
    }

    /// Periodically runs MDL primitive extraction and static AST verification across accepted
    /// archive elites on commit, returning full-table sync rows when updated.
    pub(super) fn maybe_extract_primitives_on_commit(
        &mut self,
        accepted: bool,
    ) -> Option<Vec<(String, serde_json::Value)>> {
        if !accepted {
            return None;
        }
        let accepted_count = self.progress.accepted_count;
        if accepted_count < 2
            || (!accepted_count.is_multiple_of(4) && !self.primitive_bank.primitives().is_empty())
        {
            return None;
        }
        let sources = self.collect_elite_candidate_sources(AUTO_EXTRACT_LIMIT);
        if sources.len() < 2 {
            return None;
        }
        let discovered = self.primitive_bank.extract_from_candidates(&sources);
        if discovered.is_empty() && self.primitive_bank.primitives().is_empty() {
            return None;
        }
        let py_bin = self
            .config
            .evaluator
            .python_bin
            .as_deref()
            .unwrap_or("python3")
            .to_owned();
        let summary = crate::reformulate::verify_primitives(&mut self.primitive_bank, &py_bin);
        self.primitive_bank
            .record_verification_counts(summary.verified, summary.rejected);
        Some(serialize_primitive_rows(&self.primitive_bank))
    }

    /// Collects accepted archive elites ordered by descending score for primitive extraction.
    #[must_use]
    pub(super) fn collect_elite_candidate_sources(&self, limit: usize) -> Vec<CandidateSource> {
        let mut cands: Vec<CandidateSource> = self
            .archive
            .all_programs()
            .filter(|p| p.is_accepted())
            .filter_map(|p| {
                let score = p
                    .eval_report
                    .as_ref()
                    .and_then(|r| r.primary_score)
                    .or_else(|| p.metrics.get("combined_score").copied())
                    .filter(|s| s.is_finite())?;
                Some(CandidateSource {
                    candidate_id: p.id.to_string(),
                    score,
                    code: collect_source_text(p),
                    language: parse_source_lang(&p.language),
                })
            })
            .collect();
        cands.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.candidate_id.cmp(&b.candidate_id))
        });
        cands.truncate(limit.max(1));
        cands
    }
}

impl EngineHandle {
    /// Returns the static contract digest for `config.evaluator_file`, if present.
    pub async fn evaluator_digest(&self) -> Option<EvaluatorContractDigest> {
        self.inner.lock().await.evaluator_digest.clone()
    }

    /// Returns a snapshot of the run's persisted [`HydraPortfolio`].
    pub async fn portfolio_snapshot(&self) -> HydraPortfolio {
        self.inner.lock().await.portfolio.clone()
    }

    /// Returns a snapshot of the run's persisted [`CounterexampleArchive`].
    pub async fn counterexample_archive(&self) -> CounterexampleArchive {
        self.inner.lock().await.counterexamples.clone()
    }

    /// Returns a snapshot of the run's persisted [`VerifiedPrimitiveBank`].
    pub async fn primitive_bank(&self) -> VerifiedPrimitiveBank {
        self.inner.lock().await.primitive_bank.clone()
    }

    /// Replaces the live [`HydraPortfolio`] snapshot and atomically syncs all rows in SQLite.
    pub async fn persist_portfolio_state(&self, portfolio: HydraPortfolio) -> Result<()> {
        let rows = serialize_portfolio_rows(&portfolio);
        self.inner.lock().await.portfolio = portfolio;
        let _ev = self
            .persistence
            .sync_portfolio_specialists(self.run_id.clone(), rows)
            .await?;
        Ok(())
    }

    /// Inserts shrunk counterexamples into the live archive and atomically syncs SQLite rows.
    pub async fn persist_counterexamples(
        &self,
        entries: Vec<CounterexampleEntry>,
    ) -> Result<usize> {
        if entries.is_empty() {
            return Ok(0);
        }
        let (touched, all_rows) = {
            let mut gov = self.inner.lock().await;
            let mut touched = 0usize;
            for entry in entries {
                let inserted = gov.counterexamples.insert(entry.clone());
                if inserted || gov.counterexamples.contains_sha256(&entry.input_sha256) {
                    touched += 1;
                }
            }
            let rows: Result<Vec<(String, serde_json::Value)>> = gov
                .counterexamples
                .entries()
                .iter()
                .map(|e| Ok((e.input_sha256.clone(), serde_json::to_value(e)?)))
                .collect();
            (touched, rows?)
        };
        let _ev = self
            .persistence
            .sync_counterexamples(self.run_id.clone(), all_rows)
            .await?;
        Ok(touched)
    }

    /// Runs MDL primitive extraction, static AST verification, refreshes evaluator contract digest,
    /// ranks untried reformulation blueprints, and atomically syncs primitives in SQLite.
    pub async fn extract_primitives_and_morphisms(
        &self,
        extra_candidates: Vec<CandidateSource>,
        extra_keywords: Vec<String>,
        max_body_size: Option<usize>,
    ) -> Result<ExtractPrimitivesBundle> {
        let (bundle, rows_to_save) = {
            let mut gov = self.inner.lock().await;
            if gov.evaluator_digest.is_none() {
                gov.evaluator_digest = inspect_evaluator_file(gov.config.evaluator_file.as_deref());
            }
            if let Some(limit) = max_body_size {
                gov.primitive_bank.set_max_body_size(limit);
            }
            let mut sources = gov.collect_elite_candidate_sources(AUTO_EXTRACT_LIMIT);
            sources.extend(extra_candidates);
            let candidates_scanned = sources.len();
            if sources.len() >= gov.primitive_bank.config().min_candidates {
                let _raw = gov.primitive_bank.extract_from_candidates(&sources);
            }
            let py_bin = gov
                .config
                .evaluator
                .python_bin
                .as_deref()
                .unwrap_or("python3")
                .to_owned();
            let summary = crate::reformulate::verify_primitives(&mut gov.primitive_bank, &py_bin);
            gov.primitive_bank
                .record_verification_counts(summary.verified, summary.rejected);
            let extracted = gov.primitive_bank.primitives().to_vec();
            let diagnostics = gov.primitive_bank.last_stats().clone();
            let rows = serialize_primitive_rows(&gov.primitive_bank);
            let (bottlenecks, compile_tax_pct) = crate::selection::compute_amdahl_attribution(
                &gov.active_phase_breakdown_ms,
                gov.active_compile_tax_ms,
            );
            let top_cluster = gov.compute_top_residual_cluster();
            let sibling_tabu = gov.compute_sibling_tabu(gov.progress.best_candidate_id);
            let ranked_blueprints = gov.rank_reformulation_blueprints(
                &bottlenecks,
                compile_tax_pct,
                top_cluster.as_ref(),
                &sibling_tabu,
                &extra_keywords,
            );
            let total_primitives = gov.primitive_bank.primitives().len();
            (
                ExtractPrimitivesBundle {
                    evaluator_digest: gov.evaluator_digest.clone(),
                    ranked_blueprints,
                    extracted_primitives: extracted,
                    total_primitives,
                    candidates_scanned,
                    sibling_tabu,
                    diagnostics,
                },
                rows,
            )
        };
        let _ev = self
            .persistence
            .sync_verified_primitives(self.run_id.clone(), rows_to_save)
            .await?;
        Ok(bundle)
    }

    /// Exports the verified global champion to disk atomically with SHA-256 verification and
    /// optional stale-module cleanup.
    pub async fn export_champion(
        &self,
        req: ExportChampionRequest,
    ) -> Result<ExportChampionOutput> {
        let (best_id, workspace_dir, guard_metrics, eval_basename, default_ext) = {
            let gov = self.inner.lock().await;
            let bid = gov.progress.best_candidate_id.ok_or_else(|| {
                EvolveError::NotFound("no promoted champion exists for this run".to_owned())
            })?;
            let eval_base = gov
                .config
                .evaluator_file
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned());
            let ext = gov
                .config
                .file_suffix
                .as_deref()
                .map(|s| s.trim_start_matches('.').to_owned())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    gov.config
                        .initial_program
                        .as_ref()
                        .and_then(|p| p.extension())
                        .and_then(|e| e.to_str())
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| "py".to_owned());
            (
                bid,
                gov.config.workspace_dir.clone(),
                gov.config.evaluator.guard_metrics.clone(),
                eval_base,
                ext,
            )
        };
        let prog = self
            .inspect_program(best_id)
            .await?
            .ok_or_else(|| EvolveError::NotFound(format!("champion {best_id} not found")))?;
        if prog.acceptance != AcceptanceState::Champion {
            return Err(EvolveError::InvalidState(format!(
                "candidate {best_id} has acceptance {:?}; only promoted Champion candidates may be exported",
                prog.acceptance
            )));
        }
        let report = prog.eval_report.as_ref().ok_or_else(|| {
            EvolveError::InvalidState(format!("champion {best_id} is missing its EvalReport"))
        })?;
        if report.status != EvalStatus::Passed || !is_champion_eligible_tier(report.tier) {
            return Err(EvolveError::InvalidState(format!(
                "champion {best_id} requires Passed Full-tier verification (got status={:?}, tier={:?})",
                report.status, report.tier
            )));
        }
        if !guard_metrics.is_empty()
            && let Some(parent_id) = prog.parent_id
            && let Some(parent_prog) = self.inspect_program(parent_id).await?
            && let Some(parent_rep) = parent_prog.eval_report.as_ref()
        {
            check_guard_metrics(
                &report.measurements.scalar_scores,
                &parent_rep.measurements.scalar_scores,
                &guard_metrics,
            )
            .map_err(EvolveError::InvalidState)?;
        }

        let target_dir = req.target_dir.unwrap_or(workspace_dir);
        fs::create_dir_all(&target_dir).map_err(|e| EvolveError::io_path(&target_dir, e))?;

        let mut export_map: BTreeMap<String, String> = BTreeMap::new();
        if !prog.candidate_files.is_empty() {
            for (rel, content) in &prog.candidate_files {
                let safe = validate_candidate_rel_path(rel)?;
                export_map.insert(safe, content.clone());
            }
        } else {
            let rel = prog
                .entrypoint_path
                .clone()
                .unwrap_or_else(|| format!("best_program.{default_ext}"));
            let safe = validate_candidate_rel_path(&rel)?;
            export_map.insert(safe, prog.code.clone());
        }

        let mut written_entries = Vec::with_capacity(export_map.len());
        let mut manifest_buf = String::new();
        let mut touched_dirs = BTreeSet::new();
        touched_dirs.insert(target_dir.clone());

        for (rel, content) in &export_map {
            let dest = target_dir.join(rel);
            let parent = dest.parent().unwrap_or(&target_dir);
            fs::create_dir_all(parent).map_err(|e| EvolveError::io_path(parent, e))?;
            touched_dirs.insert(parent.to_path_buf());
            let tmp = parent.join(format!(
                ".{}.evolve_tmp_{}",
                dest.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
                Uuid::now_v7().simple()
            ));
            fs::write(&tmp, content).map_err(|e| EvolveError::io_path(&tmp, e))?;
            fs::rename(&tmp, &dest).map_err(|e| EvolveError::io_path(&dest, e))?;

            let on_disk = fs::read(&dest).map_err(|e| EvolveError::io_path(&dest, e))?;
            let expected_sha = sha256_bytes_hex(content.as_bytes());
            let disk_sha = sha256_bytes_hex(&on_disk);
            if disk_sha != expected_sha {
                return Err(EvolveError::Internal(format!(
                    "SHA-256 verification failed for exported file {rel}: expected {expected_sha}, got {disk_sha}"
                )));
            }
            manifest_buf.push_str(rel);
            manifest_buf.push('\0');
            manifest_buf.push_str(&on_disk.len().to_string());
            manifest_buf.push('\0');
            manifest_buf.push_str(&disk_sha);
            manifest_buf.push('\n');
            written_entries.push(ExportedFileEntry {
                relative_path: rel.clone(),
                bytes: on_disk.len(),
                sha256: disk_sha,
            });
        }

        let mut removed_files = Vec::new();
        if req.clean_unlisted_modules {
            let clean_exts: BTreeSet<String> = if req.clean_extensions.is_empty() {
                ["py", "rs"].into_iter().map(str::to_owned).collect()
            } else {
                req.clean_extensions
                    .iter()
                    .map(|e| e.trim().trim_start_matches('.').to_ascii_lowercase())
                    .filter(|e| !e.is_empty())
                    .collect()
            };
            let preserve: BTreeSet<String> = req
                .preserve_files
                .iter()
                .map(|p| p.replace('\\', "/").trim_start_matches("./").to_owned())
                .collect();
            let listed: BTreeSet<String> = export_map.keys().cloned().collect();
            for dir in touched_dirs {
                let Ok(read_dir) = fs::read_dir(&dir) else {
                    continue;
                };
                for entry in read_dir.flatten() {
                    let path = entry.path();
                    if !path.is_file() {
                        continue;
                    }
                    let Ok(rel_path) = path.strip_prefix(&target_dir) else {
                        continue;
                    };
                    let rel_str = rel_path.to_string_lossy().replace('\\', "/");
                    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if file_name.starts_with('.')
                        || listed.contains(&rel_str)
                        || preserve.contains(&rel_str)
                        || preserve.contains(file_name)
                        || eval_basename.as_deref() == Some(file_name)
                    {
                        continue;
                    }
                    let ext_match = path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| clean_exts.contains(&e.to_ascii_lowercase()));
                    if ext_match {
                        fs::remove_file(&path).map_err(|e| EvolveError::io_path(&path, e))?;
                        removed_files.push(rel_str);
                    }
                }
            }
            removed_files.sort();
        }

        let manifest_sha256 = sha256_bytes_hex(manifest_buf.as_bytes());
        Ok(ExportChampionOutput {
            candidate_id: best_id,
            target_dir,
            files: written_entries,
            removed_files,
            manifest_sha256,
        })
    }
}
