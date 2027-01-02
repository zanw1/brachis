//! Typed DTOs for the 5 breakthrough synthesis and verified export MCP tools, plus
//! compact synthesis summaries embedded in `brachis_evolve(action="ask_ticket")` and `brachis_evaluate(action="probe_env")`.

use std::collections::BTreeMap;

use brachis_core::cegis::OutputToleranceMode;
use brachis_core::eqsat::{AegraphLang, CostTarget};
use brachis_core::portfolio::DispatchTargetLang;
use brachis_core::reformulate::SourceLang;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}
fn default_max_shrink_evals() -> usize {
    128
}
fn default_anytime_mult() -> f64 {
    4.0
}
fn default_hard_timeout_secs() -> u64 {
    5
}
fn default_max_primitives() -> usize {
    16
}
fn default_max_blueprints() -> usize {
    5
}

/// Probe subprocess I/O protocol (`argv` positional input vs isolated `makefun_dir` env directories).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProbeIoProtocolArg {
    #[default]
    Argv,
    MakefunDir,
}

/// Target language for zero-dependency dispatcher code emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DispatchTargetLangArg {
    #[default]
    Python,
    Rust,
}

impl DispatchTargetLangArg {
    /// Converts this schema enum into `brachis_core::portfolio::DispatchTargetLang`.
    #[must_use]
    pub const fn into_core(self) -> DispatchTargetLang {
        match self {
            Self::Python => DispatchTargetLang::Python,
            Self::Rust => DispatchTargetLang::Rust,
        }
    }
}

/// Cost model target for bounded equality-saturation kernel optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CostTargetArg {
    NativeWord64,
    #[default]
    CpythonBigint,
}

impl CostTargetArg {
    /// Converts this schema enum into `brachis_core::eqsat::CostTarget`.
    #[must_use]
    pub const fn into_core(self) -> CostTarget {
        match self {
            Self::NativeWord64 => CostTarget::NativeWord64,
            Self::CpythonBigint => CostTarget::CPythonBigInt,
        }
    }
}

/// Source language selector for multi-language `aegraph` + `eqsat` lifting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AegraphLangArg {
    #[default]
    Python,
    Rust,
    C,
    Cpp,
    Cuda,
    Go,
}

impl AegraphLangArg {
    /// Converts this schema enum into `brachis_core::eqsat::AegraphLang`.
    #[must_use]
    pub const fn into_core(self) -> AegraphLang {
        match self {
            Self::Python => AegraphLang::Python,
            Self::Rust => AegraphLang::Rust,
            Self::C => AegraphLang::C,
            Self::Cpp => AegraphLang::Cpp,
            Self::Cuda => AegraphLang::Cuda,
            Self::Go => AegraphLang::Go,
        }
    }
}

/// Output comparison tolerance mode for `brachis_synthesize(action="cegis_verify")`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutputToleranceModeArg {
    #[default]
    Exact,
    FloatRtol,
    WhitespaceNormalized,
}

impl OutputToleranceModeArg {
    /// Converts this schema enum into `brachis_core::cegis::OutputToleranceMode`.
    #[must_use]
    pub const fn into_core(self) -> OutputToleranceMode {
        match self {
            Self::Exact => OutputToleranceMode::Exact,
            Self::FloatRtol => OutputToleranceMode::FloatRtol,
            Self::WhitespaceNormalized => OutputToleranceMode::WhitespaceNormalized,
        }
    }
}

/// Source language tag for extra primitive extraction candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SourceLangArg {
    #[default]
    Python,
    Rust,
}

impl SourceLangArg {
    /// Converts this schema enum into `brachis_core::reformulate::SourceLang`.
    #[must_use]
    pub const fn into_core(self) -> SourceLang {
        match self {
            Self::Python => SourceLang::Python,
            Self::Rust => SourceLang::Rust,
        }
    }
}

/// Compact static evaluator contract digest surfaced in `brachis_evolve(action="ask_ticket")` and primitive extraction.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EvaluatorDigestSummary {
    pub detected_kind: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cascade_stages: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub banned_patterns: Vec<String>,
    pub summary: String,
}

/// Compact summary of the highest-impact residual CART bottleneck cluster.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ResidualClusterSummary {
    pub predicate: String,
    pub residual_time_share_pct: f64,
    pub mean_cost_ms: f64,
    pub instance_count: usize,
}

/// Compact summary of a ranked untried reformulation morphism recommendation.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MorphismRecommendationSummary {
    pub kind: String,
    pub direction_id: String,
    pub title: String,
    pub score: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matched_triggers: Vec<String>,
}

/// Compact slowest `(instance_id, cost_ms)` pair surfaced inside `brachis_evolve(action="ask_ticket")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SlowInstanceSummary {
    pub instance_id: String,
    pub cost_ms: f64,
}

/// Per-platform Docker interleaved `A-B-B-A` benchmark summary emitted by `brachis_evaluate(action="probe_env")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PlatformAbResult {
    pub platform: String,
    pub target_mean_ms: f64,
    pub compare_mean_ms: f64,
    pub speedup: f64,
    pub output_parity_ok: bool,
    pub repeats: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// Optional specialist timing input supplied directly to `brachis_synthesize(action="portfolio_dispatch")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PortfolioMemberInput {
    pub candidate_id: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub per_instance_cost_ms: BTreeMap<String, f64>,
    #[serde(default)]
    pub per_task_scores: BTreeMap<String, f64>,
}

/// Input parameters for `brachis_synthesize(action="portfolio_dispatch")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PortfolioDispatchParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub members: Vec<PortfolioMemberInput>,
    #[serde(default)]
    pub instance_features: BTreeMap<String, BTreeMap<String, f64>>,
    #[serde(default)]
    pub feature_cost_ms: BTreeMap<String, f64>,
    #[serde(default)]
    pub compile_tax_per_extra_member_ms: Option<f64>,
    #[serde(default)]
    pub max_depth: Option<usize>,
    #[serde(default)]
    pub lambda_leaf: Option<f64>,
    #[serde(default)]
    pub min_leaf_support: Option<usize>,
    #[serde(default)]
    pub target_lang: DispatchTargetLangArg,
    #[serde(default)]
    pub emit_to_branch: Option<usize>,
    #[serde(default)]
    pub emit_filename: Option<String>,
    #[serde(default = "default_true")]
    pub include_archive_members: bool,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
}

/// Leave-One-Out cross-validation metrics returned when AutoFolio pairwise regret evaluation runs.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AutoFolioLoocvSummaryDto {
    pub fold_count: usize,
    pub member_count: usize,
    pub vbs_cost_ms: f64,
    pub single_best_cost_ms: f64,
    pub raw_loocv_runtime_ms: f64,
    pub total_feature_cost_ms: f64,
    pub compile_tax_ms: f64,
    pub loocv_cost_ms: f64,
    pub beats_single_best: bool,
    #[serde(default)]
    pub used_specialists: Vec<String>,
    pub selected_as_emitter: bool,
}

/// Portfolio VBS, Shapley, residual CART, CV verdict, and synthesized dispatcher output.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PortfolioDispatchOutput {
    pub run_id: String,
    pub member_count: usize,
    pub vbs_total_cost_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub single_best_member_id: Option<String>,
    pub single_best_total_cost_ms: f64,
    pub vbs_gap_ms: f64,
    pub vbs_gap_ratio: f64,
    pub submodular_utility: f64,
    #[serde(default)]
    pub shapley_values: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_residual_cluster: Option<ResidualClusterSummary>,
    #[serde(default)]
    pub used_features: Vec<String>,
    pub training_dispatched_cost_ms: f64,
    pub cv_folds: usize,
    pub cv_dispatched_cost_ms: f64,
    pub passes_anti_overfit_cv: bool,
    pub target_lang: DispatchTargetLangArg,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emitted_path: Option<String>,
    pub emitted_code: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub needs_tail_micro_specialist: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inlined_single_file_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub autofolio_loocv: Option<AutoFolioLoocvSummaryDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compile_tax_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatch_notice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub small_sample_cv_warning: Option<String>,
    pub persisted: bool,
}

/// Input parameters for `brachis_synthesize(action="cegis_verify")`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AdversarialCegisParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(default)]
    pub branch_index: Option<usize>,
    #[serde(default, alias = "source_path")]
    pub target_path: Option<String>,
    #[serde(default)]
    pub seed_candidate_id: Option<String>,
    #[serde(default)]
    pub seed_path: Option<String>,
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub input_files: Vec<String>,
    #[serde(default)]
    pub generator_path: Option<String>,
    #[serde(default)]
    pub generator_args: Vec<String>,
    #[serde(default = "default_hard_timeout_secs")]
    pub hard_timeout_secs: u64,
    #[serde(default = "default_anytime_mult")]
    pub anytime_mult: f64,
    #[serde(default = "default_max_shrink_evals")]
    pub max_shrink_evals: usize,
    #[serde(default = "default_true")]
    pub preserve_exact_failure_kind: bool,
    #[serde(default)]
    pub io_protocol: Option<ProbeIoProtocolArg>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub python_bin: Option<String>,
    #[serde(default)]
    pub complexity_fuzz: bool,
    #[serde(default)]
    pub tolerance_mode: OutputToleranceModeArg,
    #[serde(default)]
    pub float_rtol: Option<f64>,
    #[serde(default)]
    pub enable_mutation_hunt: bool,
    #[serde(default)]
    pub max_mutation_evals: Option<usize>,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
}

/// Shrunk counterexample entry persisted in `counterexample_archive`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CegisCounterexampleDto {
    pub input_sha256: String,
    pub input_preview: String,
    pub verdict_kind: String,
    pub complexity_regret: f64,
    pub original_len: usize,
    pub shrunk_len: usize,
}

/// Differential verification, regret peak, and shrunk counterexample output from `brachis_synthesize(action="cegis_verify")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AdversarialCegisOutput {
    pub run_id: String,
    pub inputs_tested: usize,
    pub verified_count: usize,
    pub counterexample_count: usize,
    pub verdict_kind: String,
    pub verdict_detail: String,
    pub peak_complexity_regret: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shrunk_counterexample: Option<CegisCounterexampleDto>,
    pub archive_size: usize,
    pub persisted_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_back_edge_hits: Option<u64>,
    #[serde(default)]
    pub regret_violations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latched_cases_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_target_kind: Option<String>,
}

/// Optional extra candidate source submitted to `brachis_synthesize(action="extract_primitives")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ExtraCandidateSourceInput {
    pub candidate_id: String,
    pub score: f64,
    pub code: String,
    #[serde(default)]
    pub language: SourceLangArg,
}

/// Input parameters for `brachis_synthesize(action="extract_primitives")`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ExtractPrimitivesParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub extra_candidates: Vec<ExtraCandidateSourceInput>,
    #[serde(default)]
    pub problem_keywords: Vec<String>,
    #[serde(default = "default_max_primitives")]
    pub max_primitives: usize,
    #[serde(default = "default_max_blueprints")]
    pub max_blueprints: usize,
    #[serde(default)]
    pub max_body_size: Option<usize>,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
}

/// Diagnostic filter counts explaining how archive helpers were accepted or pruned during extraction.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PrimitiveExtractionStatsDto {
    pub helpers_seen: usize,
    pub helpers_kept: usize,
    pub rejected_impure: usize,
    pub rejected_too_long: usize,
    pub rejected_parse: usize,
    pub rejected_size_bounds: usize,
    pub verified_count: usize,
    pub verification_rejected: usize,
}

/// Compact representation of an MDL-extracted algorithmic primitive.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ExtractedPrimitiveDto {
    pub id: String,
    pub name: String,
    pub language: String,
    pub arity: usize,
    pub body_sexpr: String,
    pub occurrence_count: usize,
    pub mdl_utility: i64,
    pub verified: bool,
}

/// Evaluator contract digest, ranked reformulation blueprints, and MDL primitives output.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ExtractPrimitivesOutput {
    pub run_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evaluator_digest: Option<EvaluatorDigestSummary>,
    #[serde(default)]
    pub ranked_blueprints: Vec<MorphismRecommendationSummary>,
    #[serde(default)]
    pub extracted_primitives: Vec<ExtractedPrimitiveDto>,
    pub total_primitives: usize,
    pub candidates_scanned: usize,
    #[serde(default)]
    pub sibling_tabu: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<PrimitiveExtractionStatsDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub global_kb_cards: Vec<crate::types::supernet::MicroKernelCardDto>,
    #[serde(default)]
    pub adoption_rate: f64,
    #[serde(default)]
    pub adopted_candidates: u64,
    pub persisted: bool,
}

/// User- or agent-proposed custom rewrite rule falsified before equality saturation.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CustomRewriteRuleInput {
    pub name: String,
    pub lhs: String,
    pub rhs: String,
    #[serde(default)]
    pub require_positive: bool,
}

/// Counterexample explaining why a custom rewrite rule was rejected by the falsifier.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RuleFalsificationDto {
    pub rule_name: String,
    pub bindings: BTreeMap<String, i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lhs_val: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rhs_val: Option<String>,
    pub reason: String,
}

/// Input parameters for `brachis_synthesize(action="eqsat_fuse")`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct EqSatOptimizeParams {
    #[serde(default, alias = "session_id")]
    pub run_id: Option<String>,
    #[serde(default)]
    pub expr: String,
    #[serde(default)]
    pub source_path: Option<String>,
    #[serde(default)]
    pub function_name: Option<String>,
    #[serde(default)]
    pub language: Option<AegraphLangArg>,
    #[serde(default)]
    pub target: CostTargetArg,
    #[serde(default)]
    pub non_negative_inputs: bool,
    #[serde(default)]
    pub positive_vars: Vec<String>,
    #[serde(default)]
    pub custom_rules: Vec<CustomRewriteRuleInput>,
    #[serde(default)]
    pub node_limit: Option<usize>,
    #[serde(default)]
    pub iter_limit: Option<usize>,
    #[serde(default)]
    pub time_limit_ms: Option<u64>,
    #[serde(default)]
    pub verify_python: Option<bool>,
}

/// One improved expression discovered during multi-expression `aegraph` + `eqsat` optimization.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EqSatExprImprovementDto {
    pub input_sexpr: String,
    pub optimized_sexpr: String,
    pub python_code: String,
    pub rust_code: String,
    pub input_cost: f64,
    pub optimized_cost: f64,
    pub cost_delta: f64,
    pub cse_cost_delta: f64,
    pub rewrite_cost_delta: f64,
    pub hotness_score: usize,
}

/// Optimal S-expression, rendered Python/Rust kernels, and falsification counterexamples.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EqSatOptimizeOutput {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    pub target: CostTargetArg,
    pub input_sexpr: String,
    pub optimized_sexpr: String,
    pub python_code: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_cse_code: Option<String>,
    pub rust_code: String,
    pub input_cost: f64,
    pub optimized_cost: f64,
    pub cost_delta: f64,
    #[serde(default)]
    pub cse_cost_delta: f64,
    #[serde(default)]
    pub rewrite_cost_delta: f64,
    pub iterations: usize,
    pub egraph_nodes: usize,
    pub egraph_classes: usize,
    pub stop_reason: String,
    #[serde(default)]
    pub accepted_custom_rules: Vec<String>,
    #[serde(default)]
    pub rejected_custom_rules: Vec<RuleFalsificationDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aegraph_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimized_function_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_peak_locals: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub page_fault_warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub improved_expressions: Vec<EqSatExprImprovementDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detected_language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_equiv: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_speedup_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empirical_verdict: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verification_warnings: Vec<String>,
}

/// Input parameters for `brachis_workspace(action="export_champion")`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ExportChampionParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub target_dir: Option<String>,
    #[serde(default)]
    pub clean_unlisted_modules: bool,
    #[serde(default)]
    pub clean_extensions: Vec<String>,
    #[serde(default)]
    pub preserve_files: Vec<String>,
    #[serde(default)]
    pub export_kind: Option<crate::types::recovery::ExportKindArg>,
    #[serde(default)]
    pub export_mode: Option<String>,
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(default)]
    pub external_artifact_dir: Option<String>,
    #[serde(default)]
    pub required_runtime_files: Vec<String>,
    #[serde(default)]
    pub require_isolated_target_dir: bool,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
}

/// SHA-256 checksum entry for one exported champion file.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ExportChampionFileDto {
    pub relative_path: String,
    pub bytes: usize,
    pub sha256: String,
}

/// Verified champion export summary returned by `brachis_workspace(action="export_champion")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ExportChampionOutput {
    pub run_id: String,
    pub candidate_id: String,
    pub target_dir: String,
    pub files: Vec<ExportChampionFileDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_files: Vec<String>,
    pub manifest_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deployment_verified: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_receipt_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanroom_spec_markdown: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanroom_spec_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanroom_zero_source_leak: Option<bool>,
}
