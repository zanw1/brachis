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
use crate::error::{BrachisError, Result};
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

/// Export mode separating verified deployment artifacts from arbitrary research snapshots
/// (`Section 3.2`, `Section 7.6`, `E12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExportKind {
    /// Strict production release requiring verified Full-tier Champion, passing required/guard
    /// metrics, non-suspect trust status, and complete runtime manifest verification.
    #[default]
    VerifiedDeployment,
    /// Research source snapshot for a specific candidate; never marked as verified deployment.
    ResearchSnapshot,
}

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
    /// Export mode (`VerifiedDeployment` vs `ResearchSnapshot`).
    #[serde(default)]
    pub export_kind: ExportKind,
    /// Deliverable format: `"verified_files"` (default), `"cleanroom_spec"`, or `"both"`.
    #[serde(default = "default_export_mode")]
    pub export_mode: String,
    /// Optional explicit candidate ID (allowed ONLY for `ExportKind::ResearchSnapshot`).
    #[serde(default)]
    pub candidate_id: Option<CandidateId>,
    /// Optional directory holding built external runtime artifacts (e.g. `pdb.txt`) to bundle
    /// and verify against the champion's expected runtime execution manifest (`E12`).
    #[serde(default)]
    pub external_artifact_dir: Option<PathBuf>,
    /// Required external runtime relative files (e.g. `["pdb.txt"]`) that must exist and verify
    /// before a `VerifiedDeployment` export succeeds (`E12`).
    #[serde(default)]
    pub required_runtime_files: Vec<String>,
    /// Require `target_dir` to be a newly created or empty isolated directory so failed exports
    /// can never overwrite an existing deployment (`Section 7.6`).
    #[serde(default)]
    pub require_isolated_target_dir: bool,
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
    #[serde(default)]
    pub export_kind: ExportKind,
    #[serde(default)]
    pub deployment_verified: bool,
    #[serde(default)]
    pub export_receipt_id: Option<String>,
    #[serde(default)]
    pub receipt_status: Option<String>,
    #[serde(default)]
    pub cleanroom_spec_markdown: Option<String>,
    #[serde(default)]
    pub cleanroom_spec_sha256: Option<String>,
    #[serde(default)]
    pub cleanroom_zero_source_leak: Option<bool>,
}

fn default_export_mode() -> String {
    "verified_files".to_owned()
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
    #[serde(default)]
    pub global_kb_cards: Vec<crate::reformulate::MicroKernelCard>,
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

/// Extracts strictly positive finite per-instance runtime costs from an [`EvalReport`]
/// using only independent `per_instance_cost_ms` or `per_task_scores` measurements.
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
        const MIN_HYDRA_VBS_REL_GAIN: f64 = 0.015;
        if self.portfolio.is_empty() {
            return None;
        }
        let costs = collect_instance_costs(report)?;
        if costs.len() < 2 {
            return None;
        }
        let member = PortfolioMember::new(program.id.to_string(), candidate_label(program), costs);
        let mut scratch = self.portfolio.clone();
        let outcome = scratch.try_admit(member);
        (outcome.admitted
            && outcome.won_instances > 0
            && outcome.vbs_rel_gain_ratio >= MIN_HYDRA_VBS_REL_GAIN)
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
            let global_kb_cards = match crate::reformulate::GlobalPrimitiveStore::open_default() {
                Ok(store) => {
                    if let Err(err) = store.seed_builtin_cards() {
                        tracing::debug!(error = %err, "global KB seed skipped");
                    }
                    let lang = gov.config.language.as_deref().unwrap_or("python");
                    store
                        .query_matching(&extra_keywords, lang, 6)
                        .unwrap_or_default()
                }
                Err(err) => {
                    tracing::debug!(error = %err, "global KB unavailable");
                    Vec::new()
                }
            };
            (
                ExtractPrimitivesBundle {
                    evaluator_digest: gov.evaluator_digest.clone(),
                    ranked_blueprints,
                    extracted_primitives: extracted,
                    total_primitives,
                    candidates_scanned,
                    sibling_tabu,
                    diagnostics,
                    global_kb_cards,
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
        let is_research = req.export_kind == ExportKind::ResearchSnapshot;
        if !is_research && req.candidate_id.is_some() {
            return Err(BrachisError::Validation(
                "explicit candidate_id export is only allowed for ExportKind::ResearchSnapshot; cannot bypass VerifiedDeployment champion gate"
                    .to_owned(),
            ));
        }
        let (
            target_cid,
            workspace_dir,
            state_dir,
            guard_metrics,
            required_metrics,
            eval_basename,
            default_ext,
            is_untrusted,
        ) = {
            let gov = self.inner.lock().await;
            let cid = match req.candidate_id {
                Some(explicit) if is_research => explicit,
                _ => gov.progress.best_candidate_id.ok_or_else(|| {
                    BrachisError::NotFound("no promoted champion exists for this run".to_owned())
                })?,
            };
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
            let untrusted = gov.is_candidate_untrusted(cid);
            (
                cid,
                gov.config.workspace_dir.clone(),
                gov.config.state_dir.clone(),
                gov.config.evaluator.guard_metrics.clone(),
                gov.config.evaluator.required_metrics.clone(),
                eval_base,
                ext,
                untrusted,
            )
        };
        if !is_research && is_untrusted {
            return Err(BrachisError::InvalidState(format!(
                "candidate {target_cid} is marked suspect or invalidated; verified deployment export blocked"
            )));
        }
        let prog = self
            .inspect_program(target_cid)
            .await?
            .ok_or_else(|| BrachisError::NotFound(format!("candidate {target_cid} not found")))?;
        if !is_research {
            if prog.acceptance != AcceptanceState::Champion {
                return Err(BrachisError::InvalidState(format!(
                    "candidate {target_cid} has acceptance {:?}; only promoted Champion candidates may be exported",
                    prog.acceptance
                )));
            }
            let report = prog.eval_report.as_ref().ok_or_else(|| {
                BrachisError::InvalidState(format!(
                    "champion {target_cid} is missing its EvalReport"
                ))
            })?;
            let eff_tier = report.effective_eval_tier();
            if report.status != EvalStatus::Passed || !is_champion_eligible_tier(eff_tier) {
                return Err(BrachisError::InvalidState(format!(
                    "champion {target_cid} requires Passed Full effective-tier verification (got status={:?}, effective_tier={:?}, stage_reached={:?})",
                    report.status,
                    eff_tier,
                    report.stage_reached()
                )));
            }
            crate::eval::paired_gates::check_required_metrics(
                &report.measurements.scalar_scores,
                &required_metrics,
            )
            .map_err(BrachisError::InvalidState)?;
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
                .map_err(BrachisError::InvalidState)?;
            }
        }

        let managed_roots = [workspace_dir.clone(), state_dir.clone()];
        let target_dir = req.target_dir.unwrap_or(workspace_dir.clone());
        let is_managed_target = is_path_within_any(&managed_roots, &target_dir);
        if req.clean_unlisted_modules {
            let marker = target_dir.join(EXPORT_MANIFEST_MARKER);
            let has_valid_marker = marker
                .symlink_metadata()
                .is_ok_and(|m| m.file_type().is_file())
                && target_dir
                    .canonicalize()
                    .ok()
                    .is_some_and(|c| verify_contained_or_safe_path(&c, &marker).is_ok());
            if !is_managed_target && !has_valid_marker {
                return Err(BrachisError::InvalidState(format!(
                    "clean_unlisted_modules refused for unmanaged target_dir '{}': must be within workspace_dir/state_dir or contain {EXPORT_MANIFEST_MARKER}",
                    target_dir.display()
                )));
            }
        }
        if req.require_isolated_target_dir
            && target_dir.exists()
            && fs::read_dir(&target_dir)
                .map(|mut rd| rd.next().is_some())
                .unwrap_or(false)
        {
            return Err(BrachisError::InvalidState(format!(
                "target_dir '{}' already exists and is non-empty; require_isolated_target_dir mandates a clean isolated directory",
                target_dir.display()
            )));
        }

        // Pre-validate required external runtime files (e.g. built `pdb.txt`) BEFORE writing anything to `target_dir` (`E12`, `Section 7.6`).
        let expected_runtime_entries: Option<Vec<crate::eval::manifest::ManifestEntry>> = prog
            .metadata
            .get("expected_execution_manifest")
            .and_then(|v| {
                serde_json::from_value::<crate::eval::manifest::ArtifactManifest>(v.clone()).ok()
            })
            .map(|m| m.entries)
            .or_else(|| {
                prog.eval_report
                    .as_ref()
                    .and_then(|r| r.evidence.raw_json.as_ref())
                    .and_then(|v| {
                        v.get("actual_execution_entries")
                            .or_else(|| v.get("runtime_entries"))
                    })
                    .and_then(|v| {
                        serde_json::from_value::<Vec<crate::eval::manifest::ManifestEntry>>(
                            v.clone(),
                        )
                        .ok()
                    })
                    .filter(|e| !e.is_empty())
            });
        let ext_root_raw = req
            .external_artifact_dir
            .clone()
            .unwrap_or_else(|| workspace_dir.clone());
        let ext_root = verify_contained_in_any(&managed_roots, &ext_root_raw).map_err(|_| {
            BrachisError::Validation(format!(
                "external_artifact_dir '{}' escapes managed workspace_dir/state_dir roots",
                ext_root_raw.display()
            ))
        })?;
        let mut staged_external_bytes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        if !is_research {
            let mut needed_externals: BTreeSet<String> = req
                .required_runtime_files
                .iter()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect();
            if let Some(ref entries) = expected_runtime_entries {
                for ent in entries {
                    if !prog.candidate_files.contains_key(&ent.relative_path)
                        && prog.entrypoint_path.as_deref() != Some(ent.relative_path.as_str())
                    {
                        needed_externals.insert(ent.relative_path.clone());
                    }
                }
            }
            for ext_rel in needed_externals {
                let safe_rel = validate_candidate_rel_path(&ext_rel)?;
                let candidate_src = ext_root.join(&safe_rel);
                let src_path = verify_contained_or_safe_path(&ext_root, &candidate_src)?;
                if !src_path.is_file() {
                    return Err(BrachisError::InvalidState(format!(
                        "missing required runtime artifact '{safe_rel}' in '{}'; release blocked",
                        ext_root.display()
                    )));
                }
                let raw = fs::read(&src_path).map_err(|e| BrachisError::io_path(&src_path, e))?;
                if let Some(exp_ent) = expected_runtime_entries
                    .as_ref()
                    .and_then(|es| es.iter().find(|e| e.relative_path == safe_rel))
                {
                    let got_sha = sha256_bytes_hex(&raw);
                    if got_sha != exp_ent.sha256 {
                        return Err(BrachisError::InvalidState(format!(
                            "runtime artifact '{safe_rel}' SHA-256 mismatch against verified execution manifest: expected {}, got {got_sha}",
                            exp_ent.sha256
                        )));
                    }
                }
                staged_external_bytes.insert(safe_rel, raw);
            }
        }

        fs::create_dir_all(&target_dir).map_err(|e| BrachisError::io_path(&target_dir, e))?;
        let target_dir_canon =
            fs::canonicalize(&target_dir).map_err(|e| BrachisError::io_path(&target_dir, e))?;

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

        let mode = req.export_mode.trim().to_ascii_lowercase();
        let write_files = mode != "cleanroom_spec";
        let emit_cleanroom = mode == "cleanroom_spec" || mode == "both";
        let mut written_entries =
            Vec::with_capacity(export_map.len() + usize::from(emit_cleanroom));
        let mut manifest_buf = String::new();
        let mut touched_dirs = BTreeSet::new();
        touched_dirs.insert(target_dir.clone());

        if write_files {
            for (rel, content) in &export_map {
                let dest = target_dir_canon.join(rel);
                let parent = dest.parent().unwrap_or(&target_dir_canon);
                verify_contained_or_safe_path(&target_dir_canon, parent)?;
                fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
                let safe_dest = verify_write_path_within_target(&target_dir_canon, &dest)?;
                touched_dirs.insert(parent.to_path_buf());
                let tmp = parent.join(format!(
                    ".{}.evolve_tmp_{}",
                    safe_dest
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("file"),
                    Uuid::now_v7().simple()
                ));
                let safe_tmp = verify_write_path_within_target(&target_dir_canon, &tmp)?;
                fs::write(&safe_tmp, content).map_err(|e| BrachisError::io_path(&safe_tmp, e))?;
                fs::rename(&safe_tmp, &safe_dest)
                    .map_err(|e| BrachisError::io_path(&safe_dest, e))?;

                let on_disk =
                    fs::read(&safe_dest).map_err(|e| BrachisError::io_path(&safe_dest, e))?;
                let expected_sha = sha256_bytes_hex(content.as_bytes());
                let disk_sha = sha256_bytes_hex(&on_disk);
                if disk_sha != expected_sha {
                    return Err(BrachisError::Internal(format!(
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
        }

        let (cleanroom_spec_markdown, cleanroom_spec_sha256, cleanroom_zero_source_leak) =
            if emit_cleanroom {
                let py_bin = {
                    let gov = self.inner.lock().await;
                    gov.config
                        .evaluator
                        .python_bin
                        .clone()
                        .unwrap_or_else(|| "python3".to_owned())
                };
                let py_files: BTreeMap<String, String> = export_map
                    .iter()
                    .filter(|(k, _)| k.ends_with(".py"))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let mut function_quotas = Vec::new();
                let mut bytecode_summary = None;
                let mut total_ast_nodes = 0usize;
                if !py_files.is_empty() {
                    let audit = super::bytecode_audit::audit_python_sources(
                        &py_files,
                        &py_bin,
                        std::time::Duration::from_secs(5),
                    );
                    total_ast_nodes = audit.total_ast_nodes;
                    let total_lfc: usize = audit
                        .functions
                        .iter()
                        .map(|f| f.load_fast_check_count)
                        .sum();
                    bytecode_summary = Some(format!(
                        "files={} bytes={} ast={} load_fast_check={} raw_split={}",
                        py_files.len(),
                        audit.total_source_bytes,
                        audit.total_ast_nodes,
                        total_lfc,
                        audit.raw_split_sites.len()
                    ));
                    for f in audit.functions.iter().take(12) {
                        function_quotas.push(super::cleanroom::CleanroomFunctionQuota {
                            name: f.name.clone(),
                            max_locals: f.co_nlocals.min(16),
                            max_load_fast_check: 0,
                            role_summary: if f.is_hot_candidate {
                                "hot_loop_kernel".to_owned()
                            } else {
                                "helper".to_owned()
                            },
                        });
                    }
                }
                let total_bytes: usize = export_map.values().map(String::len).sum();
                let spec_input = super::cleanroom::CleanroomSpecInput {
                    run_id: self.run_id.to_string(),
                    champion_id: target_cid.to_string(),
                    language: prog.language.clone(),
                    problem_summary: prog
                        .paradigm
                        .clone()
                        .or_else(|| prog.effective_changes_description().map(str::to_owned))
                        .unwrap_or_else(|| "Verified algorithmic evolution champion".to_owned()),
                    algebraic_recurrences: Vec::new(),
                    domain_invariants: vec![
                        "Preserve exact output equivalence across reference and edge inputs."
                            .to_owned(),
                    ],
                    allowed_layouts: vec![
                        "Flat primitive arrays, integer bitmasks, and bounded-slot inner loops."
                            .to_owned(),
                    ],
                    forbidden_layouts: vec![
                        "Avoid heap-heavy raw.split() token arrays and co_nlocals > 16 hot kernels."
                            .to_owned(),
                    ],
                    function_quotas,
                    max_total_bytes: total_bytes.max(1),
                    max_total_ast_nodes: total_ast_nodes.max(1),
                    oracle_command: None,
                    bytecode_audit_summary: bytecode_summary,
                };
                let src_lines: Vec<&str> = export_map.values().flat_map(|s| s.lines()).collect();
                let artifact = super::cleanroom::compile_cleanroom_spec(&spec_input, &src_lines);
                let spec_rel = "CLEANROOM_SPEC.md".to_owned();
                let dest = verify_write_path_within_target(
                    &target_dir_canon,
                    &target_dir_canon.join(&spec_rel),
                )?;
                fs::write(&dest, &artifact.markdown)
                    .map_err(|e| BrachisError::io_path(&dest, e))?;
                let bytes = artifact.markdown.len();
                manifest_buf.push_str(&spec_rel);
                manifest_buf.push('\0');
                manifest_buf.push_str(&bytes.to_string());
                manifest_buf.push('\0');
                manifest_buf.push_str(&artifact.sha256);
                manifest_buf.push('\n');
                written_entries.push(ExportedFileEntry {
                    relative_path: spec_rel,
                    bytes,
                    sha256: artifact.sha256.clone(),
                });
                (
                    Some(artifact.markdown),
                    Some(artifact.sha256),
                    Some(!artifact.contains_source_literals),
                )
            } else {
                (None, None, None)
            };

        for (ext_rel, raw_bytes) in &staged_external_bytes {
            let dest = target_dir_canon.join(ext_rel);
            let parent = dest.parent().unwrap_or(&target_dir_canon);
            verify_contained_or_safe_path(&target_dir_canon, parent)?;
            fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            let safe_dest = verify_write_path_within_target(&target_dir_canon, &dest)?;
            touched_dirs.insert(parent.to_path_buf());
            let tmp = parent.join(format!(
                ".{}.evolve_tmp_{}",
                safe_dest
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("blob"),
                Uuid::now_v7().simple()
            ));
            let safe_tmp = verify_write_path_within_target(&target_dir_canon, &tmp)?;
            fs::write(&safe_tmp, raw_bytes).map_err(|e| BrachisError::io_path(&safe_tmp, e))?;
            fs::rename(&safe_tmp, &safe_dest).map_err(|e| BrachisError::io_path(&safe_dest, e))?;
            let on_disk = fs::read(&safe_dest).map_err(|e| BrachisError::io_path(&safe_dest, e))?;
            let disk_sha = sha256_bytes_hex(&on_disk);
            manifest_buf.push_str(ext_rel);
            manifest_buf.push('\0');
            manifest_buf.push_str(&on_disk.len().to_string());
            manifest_buf.push('\0');
            manifest_buf.push_str(&disk_sha);
            manifest_buf.push('\n');
            written_entries.push(ExportedFileEntry {
                relative_path: ext_rel.clone(),
                bytes: on_disk.len(),
                sha256: disk_sha,
            });
        }
        written_entries.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));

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
            let mut listed: BTreeSet<String> = export_map.keys().cloned().collect();
            listed.extend(staged_external_bytes.keys().cloned());
            for dir in touched_dirs {
                let Ok(read_dir) = fs::read_dir(&dir) else {
                    continue;
                };
                for entry in read_dir.flatten() {
                    let path = entry.path();
                    let Ok(meta) = fs::symlink_metadata(&path) else {
                        continue;
                    };
                    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                        continue;
                    }
                    let Ok(rel_path) = path
                        .strip_prefix(&target_dir_canon)
                        .or_else(|_| path.strip_prefix(&target_dir))
                    else {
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
                        let safe_rm = verify_contained_or_safe_path(&target_dir_canon, &path)?;
                        fs::remove_file(&safe_rm)
                            .map_err(|e| BrachisError::io_path(&safe_rm, e))?;
                        removed_files.push(rel_str);
                    }
                }
            }
            removed_files.sort();
        }

        let deployment_verified = !is_research
            && write_files
            && (!staged_external_bytes.is_empty()
                || expected_runtime_entries.is_some()
                || req.required_runtime_files.is_empty());
        if !is_research && write_files {
            let rid_chk = self.run_id.clone();
            let is_ext_run = self
                .persistence
                .query_store(move |s, _| {
                    Ok(crate::storage::sqlite_external::get_run_external_binding(
                        s.connection(),
                        &rid_chk,
                    )?
                    .execution_mode
                    .is_external())
                })
                .await?;
            if is_ext_run {
                let has_verified_mf = prog.metadata.contains_key("verified_execution_hash")
                    || expected_runtime_entries.is_some();
                if !has_verified_mf {
                    return Err(BrachisError::InvalidState(format!(
                        "champion {target_cid} lacks a verified runtime manifest; external deployment export blocked"
                    )));
                }
                let scanned = crate::eval::manifest::ArtifactManifest::scan_runtime_directory(
                    &target_dir,
                    prog.entrypoint_path.as_deref(),
                )?;
                if let Some(exp_mf) =
                    prog.metadata
                        .get("expected_execution_manifest")
                        .and_then(|v| {
                            serde_json::from_value::<crate::eval::manifest::ArtifactManifest>(
                                v.clone(),
                            )
                            .ok()
                        })
                    && scanned.entries != exp_mf.entries
                {
                    return Err(BrachisError::InvalidState(format!(
                        "exported directory '{}' failed post-write runtime manifest verification against expected_execution_manifest",
                        target_dir.display()
                    )));
                }
            }
        }

        let manifest_sha256 = sha256_bytes_hex(manifest_buf.as_bytes());
        if write_files && (req.clean_unlisted_modules || is_managed_target) {
            let marker_path = verify_write_path_within_target(
                &target_dir_canon,
                &target_dir_canon.join(EXPORT_MANIFEST_MARKER),
            )?;
            let marker_json = serde_json::json!({
                "run_id": self.run_id.as_str(),
                "candidate_id": target_cid.to_string(),
                "manifest_sha256": manifest_sha256,
                "files": written_entries.iter().map(|e| &e.relative_path).collect::<Vec<_>>(),
            });
            fs::write(&marker_path, serde_json::to_vec_pretty(&marker_json)?)
                .map_err(|e| BrachisError::io_path(&marker_path, e))?;
        }
        let export_receipt_id = format!("exprec_{}", Uuid::now_v7().simple());
        let export_kind_str = match req.export_kind {
            ExportKind::VerifiedDeployment => "verified_deployment",
            ExportKind::ResearchSnapshot => "research_snapshot",
        }
        .to_owned();
        let rid_rec = self.run_id.clone();
        let rec_id_cl = export_receipt_id.clone();
        let tdir_str = target_dir.to_string_lossy().into_owned();
        let mf_sha_cl = manifest_sha256.clone();
        self.persistence
            .execute_tx(move |store, _| {
                let conn = store.connection();
                let ctrl = crate::storage::sqlite_ledger::ensure_run_control(conn, &rid_rec)?;
                let now = chrono::Utc::now();
                crate::storage::sqlite_external::insert_export_receipt(
                    conn,
                    &crate::storage::sqlite_external::ExportReceiptRow {
                        export_receipt_id: rec_id_cl,
                        run_id: rid_rec,
                        candidate_id: target_cid,
                        export_kind: export_kind_str,
                        target_dir: tdir_str,
                        manifest_sha256: mf_sha_cl,
                        exported_at_revision: ctrl.revision,
                        status: "valid".to_owned(),
                        invalidated_by_review_id: None,
                        invalidated_reason: None,
                        created_at: now,
                        updated_at: now,
                    },
                )
            })
            .await?;

        Ok(ExportChampionOutput {
            candidate_id: target_cid,
            target_dir,
            files: written_entries,
            removed_files,
            manifest_sha256,
            export_kind: req.export_kind,
            deployment_verified,
            export_receipt_id: Some(export_receipt_id),
            receipt_status: Some("valid".to_owned()),
            cleanroom_spec_markdown,
            cleanroom_spec_sha256,
            cleanroom_zero_source_leak,
        })
    }
}

const EXPORT_MANIFEST_MARKER: &str = ".evolve_export_manifest.json";

/// Verifies that `target` resolves strictly inside `root` without `..` traversal or escaping
/// symlinks, canonicalizing the deepest existing ancestor of `target` and rejoining remaining
/// normal path components.
pub fn verify_contained_or_safe_path(root: &Path, target: &Path) -> Result<PathBuf> {
    use std::path::Component;
    if target
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(BrachisError::Validation(format!(
            "path '{}' contains parent directory traversal ('..')",
            target.display()
        )));
    }
    let canon_root = fs::canonicalize(root).map_err(|e| {
        BrachisError::Validation(format!(
            "failed canonicalizing containment root '{}': {e}",
            root.display()
        ))
    })?;
    let candidate = if target.is_absolute() {
        target.to_path_buf()
    } else {
        canon_root.join(target)
    };
    let mut remainder: Vec<std::ffi::OsString> = Vec::new();
    let mut cur: &Path = candidate.as_path();
    let canon_anc = loop {
        if cur.symlink_metadata().is_ok() {
            break fs::canonicalize(cur).map_err(|e| {
                BrachisError::Validation(format!(
                    "failed canonicalizing path ancestor '{}' (possibly dangling symlink): {e}",
                    cur.display()
                ))
            })?;
        }
        let Some(name) = cur.file_name() else {
            return Err(BrachisError::Validation(format!(
                "no existing ancestor found for '{}'",
                target.display()
            )));
        };
        remainder.push(name.to_os_string());
        cur = cur.parent().ok_or_else(|| {
            BrachisError::Validation(format!(
                "path '{}' escaped filesystem root",
                target.display()
            ))
        })?;
    };
    if !canon_anc.starts_with(&canon_root) {
        return Err(BrachisError::Validation(format!(
            "path '{}' resolves to '{}' outside allowed root '{}'",
            target.display(),
            canon_anc.display(),
            canon_root.display()
        )));
    }
    let mut resolved = canon_anc;
    for comp in remainder.into_iter().rev() {
        resolved.push(comp);
    }
    Ok(resolved)
}

fn verify_contained_in_any(roots: &[PathBuf], target: &Path) -> Result<PathBuf> {
    let mut last_err = None;
    for root in roots {
        if !root.exists() {
            continue;
        }
        match verify_contained_or_safe_path(root, target) {
            Ok(p) => return Ok(p),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        BrachisError::Validation(format!(
            "path '{}' is outside all managed roots",
            target.display()
        ))
    }))
}

fn is_path_within_any(roots: &[PathBuf], target: &Path) -> bool {
    verify_contained_in_any(roots, target).is_ok()
}

fn verify_write_path_within_target(target_dir_canon: &Path, path: &Path) -> Result<PathBuf> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(BrachisError::Validation(format!(
            "refusing to write through symlink '{}'",
            path.display()
        )));
    }
    verify_contained_or_safe_path(target_dir_canon, path)
}
