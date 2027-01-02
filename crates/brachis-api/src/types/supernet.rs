//! Typed MCP DTOs for `Brachis` supernet profiling, zero-budget precheck,
//! two-stage `PlanSearch` observation submission, `brachis_workspace(action="list_runs")`, `ChangeManifest`,
//! and Final-regime / ROI telemetry.

use std::collections::BTreeMap;

use brachis_core::eval::FinalSimulationReport;
use brachis_core::governor::{
    AttributionOutcome, AttributionVerdict, BytecodeAuditReport, ChangeManifest,
    FirstOrderObservation, PredictedDirection, SemanticDelta, TaskProfile,
};
use brachis_core::supernet::{SupernetActionKind, SupernetActionReceipt};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Summary of one live or persisted SQLite run returned inside `ListRunsOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RunSummaryDto {
    pub run_id: String,
    pub session_id: String,
    pub name: String,
    pub iteration: u64,
    pub num_programs: usize,
    pub num_islands: usize,
    pub feature_dimensions: Vec<String>,
    pub output_dir: String,
}

/// Output returned by `brachis_workspace(action="list_runs")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ListRunsOutput {
    pub runs: Vec<RunSummaryDto>,
}

/// Compact Final-regime simulation DTO embedded in `ProfileTaskOutput` and `EvaluateOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FinalSimMcpDto {
    pub local_dev_total_ms: f64,
    pub local_final_total_ms: f64,
    pub est_cloud_dev_ms: f64,
    pub est_cloud_final_ms: f64,
    pub dev_compile_tax_pct: f64,
    pub final_compile_tax_pct: f64,
    pub dev_k100_trigger_prob: f64,
    pub rival_submitted_earlier: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_win_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_win_prob_low: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_win_prob_high: Option<f64>,
    pub compile_ms_estimated: bool,
    pub meets_confidence_gate: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl From<&FinalSimulationReport> for FinalSimMcpDto {
    fn from(r: &FinalSimulationReport) -> Self {
        let round2 = |v: f64| (v * 100.0).round() / 100.0;
        let round3 = |v: f64| (v * 1000.0).round() / 1000.0;
        Self {
            local_dev_total_ms: round2(r.local_dev_total_ms),
            local_final_total_ms: round2(r.local_final_total_ms),
            est_cloud_dev_ms: round2(r.est_cloud_dev_ms),
            est_cloud_final_ms: round2(r.est_cloud_final_ms),
            dev_compile_tax_pct: round2(r.dev_compile_tax_pct),
            final_compile_tax_pct: round2(r.final_compile_tax_pct),
            dev_k100_trigger_prob: round3(r.dev_k100_trigger_prob),
            rival_submitted_earlier: r.rival_submitted_earlier,
            final_win_prob: r.final_win_prob.map(round3),
            final_win_prob_low: r.final_win_prob_low.map(round3),
            final_win_prob_high: r.final_win_prob_high.map(round3),
            compile_ms_estimated: r.compile_ms_estimated,
            meets_confidence_gate: r.meets_confidence_gate,
            warnings: r.warnings.clone(),
        }
    }
}

/// Structured machine-readable gate attribution record returned by `brachis_evaluate(action="precheck")` and `brachis_evaluate`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GateDiagnosticDto {
    pub gate: String,
    pub severity: String,
    pub metric: String,
    pub observed: String,
    pub threshold: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_baseline: Option<String>,
    pub remediation_hint: String,
    pub config_key: String,
}

impl From<&brachis_core::governor::GateDiagnosticEntry> for GateDiagnosticDto {
    fn from(d: &brachis_core::governor::GateDiagnosticEntry) -> Self {
        Self {
            gate: d.gate.clone(),
            severity: d.severity.as_str().to_owned(),
            metric: d.metric.clone(),
            observed: d.observed.clone(),
            threshold: d.threshold.clone(),
            parent_baseline: d.parent_baseline.clone(),
            remediation_hint: d.remediation_hint.clone(),
            config_key: d.config_key.clone(),
        }
    }
}

/// Compact AHE 2-Bit prediction manifest input accepted on `brachis_evaluate` and `brachis_evolve(action="freeze_proposal")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ChangeManifestInput {
    pub target_phase_or_cluster: String,
    pub predicted_metric: String,
    #[serde(default)]
    pub predicted_direction: Option<String>,
    #[serde(default)]
    pub min_expected_delta_pct: f64,
    pub causal_mechanism: String,
}

impl ChangeManifestInput {
    /// Converts to core [`ChangeManifest`] using `higher_is_better=true` for unspecified polarity.
    pub fn into_core(self) -> Result<ChangeManifest, String> {
        self.into_core_with_polarity(true)
    }

    /// Converts to core [`ChangeManifest`], validating non-empty target/metric/mechanism and
    /// resolving omitted or generic directions from metric semantics and `higher_is_better`.
    pub fn into_core_with_polarity(self, higher_is_better: bool) -> Result<ChangeManifest, String> {
        let metric_lower = self.predicted_metric.trim().to_ascii_lowercase();
        let looks_cost_metric = metric_lower.ends_with("_ms")
            || metric_lower.ends_with("_us")
            || metric_lower.ends_with("_sec")
            || metric_lower.ends_with("_bytes")
            || metric_lower.contains("minflt")
            || metric_lower.contains("cost")
            || metric_lower.contains("latency")
            || metric_lower.contains("tax");
        let raw_dir = self
            .predicted_direction
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase);
        let dir = match raw_dir.as_deref() {
            Some("increase" | "up" | "higher" | "maximize" | "max") => PredictedDirection::Increase,
            Some("decrease" | "down" | "lower" | "minimize" | "min") => {
                PredictedDirection::Decrease
            }
            None | Some("" | "improve" | "better" | "gain" | "positive") => {
                if looks_cost_metric || !higher_is_better {
                    PredictedDirection::Decrease
                } else {
                    PredictedDirection::Increase
                }
            }
            Some(other) => {
                return Err(format!(
                    "invalid predicted_direction {other:?}; expected increase/up/higher/maximize/max, decrease/down/lower/minimize/min, or improve/better/gain/positive"
                ));
            }
        };
        let manifest = ChangeManifest {
            target_phase_or_cluster: self.target_phase_or_cluster,
            predicted_metric: self.predicted_metric,
            predicted_direction: dir,
            min_expected_delta_pct: self.min_expected_delta_pct,
            causal_mechanism: self.causal_mechanism,
        };
        manifest.validate()?;
        Ok(manifest)
    }
}

/// Compact AHE 2-Bit attribution verdict returned on `EvaluateOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AttributionMcpDto {
    pub outcome: String,
    pub score_improved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_hit: Option<bool>,
    pub observed_metric: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_delta_pct: Option<f64>,
    pub reason: String,
}

impl From<&AttributionVerdict> for AttributionMcpDto {
    fn from(v: &AttributionVerdict) -> Self {
        let outcome = match v.outcome {
            AttributionOutcome::ConfirmedWin => "confirmed_win",
            AttributionOutcome::AccidentalNoiseWin => "accidental_noise_win",
            AttributionOutcome::TradeoffRegression => "tradeoff_regression",
            AttributionOutcome::RefutedHypothesis => "refuted_hypothesis",
            AttributionOutcome::UnobservablePrediction => "unobservable_prediction",
        }
        .to_owned();
        Self {
            outcome,
            score_improved: v.score_improved,
            prediction_hit: v.prediction_hit,
            observed_metric: v.observed_metric.clone(),
            baseline_value: v.baseline_value,
            candidate_value: v.candidate_value,
            observed_delta_pct: v.observed_delta_pct,
            reason: v.reason.clone(),
        }
    }
}

/// Structured `DeltaEvolve` semantic momentum input accepted on `brachis_evaluate` and `precheck`.
///
/// Accepts either a structured JSON object (`{from_mechanism, to_mechanism, algebraic_invariant, sketch_id?}`)
/// or a plain descriptive string (e.g. `"naive_loop -> bitmask_dp: preserves exact sum"`).
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct SemanticDeltaInput {
    pub from_mechanism: String,
    pub to_mechanism: String,
    pub algebraic_invariant: String,
    #[serde(default)]
    pub sketch_id: Option<String>,
}

impl<'de> Deserialize<'de> for SemanticDeltaInput {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Wire {
            Text(String),
            Structured {
                from_mechanism: String,
                to_mechanism: String,
                algebraic_invariant: String,
                #[serde(default)]
                sketch_id: Option<String>,
            },
        }
        match Wire::deserialize(deserializer)? {
            Wire::Text(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(serde::de::Error::custom(
                        "semantic_delta string must not be empty",
                    ));
                }
                if let Some((lhs, rhs)) = trimmed.split_once("->") {
                    let from_m = lhs.trim();
                    let (to_m, inv) = match rhs.split_once(':') {
                        Some((t, i)) if !t.trim().is_empty() && !i.trim().is_empty() => {
                            (t.trim(), i.trim())
                        }
                        _ => (rhs.trim(), trimmed),
                    };
                    Ok(Self {
                        from_mechanism: if from_m.is_empty() {
                            "incumbent".to_owned()
                        } else {
                            from_m.to_owned()
                        },
                        to_mechanism: if to_m.is_empty() {
                            trimmed.to_owned()
                        } else {
                            to_m.to_owned()
                        },
                        algebraic_invariant: inv.to_owned(),
                        sketch_id: None,
                    })
                } else {
                    Ok(Self {
                        from_mechanism: "incumbent".to_owned(),
                        to_mechanism: trimmed.to_owned(),
                        algebraic_invariant: trimmed.to_owned(),
                        sketch_id: None,
                    })
                }
            }
            Wire::Structured {
                from_mechanism,
                to_mechanism,
                algebraic_invariant,
                sketch_id,
            } => Ok(Self {
                from_mechanism,
                to_mechanism,
                algebraic_invariant,
                sketch_id,
            }),
        }
    }
}

impl SemanticDeltaInput {
    /// Converts to core [`SemanticDelta`].
    #[must_use]
    pub fn into_core(self) -> SemanticDelta {
        SemanticDelta {
            from_mechanism: self.from_mechanism,
            to_mechanism: self.to_mechanism,
            algebraic_invariant: self.algebraic_invariant,
            sketch_id: self.sketch_id,
        }
    }
}

/// Compact summary of the persisted [`TaskProfile`] surfaced in `brachis_evaluate(action="profile_task")` & `brachis_evolve(action="ask_ticket")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TaskProfileDto {
    pub supernet_tier: String,
    pub recommended_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_ratio_eta: Option<f64>,
    pub compile_tax_pct: f64,
    pub is_grid_or_gf2: bool,
    pub is_sparse_graph: bool,
    pub max_integer_bits: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matched_card_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

impl From<&TaskProfile> for TaskProfileDto {
    fn from(tp: &TaskProfile) -> Self {
        Self {
            supernet_tier: tp.supernet_tier.as_str().to_owned(),
            recommended_mode: tp.recommended_mode.clone(),
            gap_ratio_eta: tp.gap_ratio_eta.map(|e| (e * 1000.0).round() / 1000.0),
            compile_tax_pct: (tp.compile_tax_pct * 10.0).round() / 10.0,
            is_grid_or_gf2: tp.is_grid_or_gf2,
            is_sparse_graph: tp.is_sparse_graph,
            max_integer_bits: tp.max_integer_bits,
            matched_card_ids: tp.matched_card_ids.clone(),
            notes: tp.notes.clone(),
        }
    }
}

/// Input parameters for `brachis_evaluate(action="profile_task")`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ProfileTaskParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    #[serde(default)]
    pub problem_keywords: Vec<String>,
    #[serde(default)]
    pub candidate_paths: Vec<String>,
    #[serde(default)]
    pub incumbent_steady_ms: Option<f64>,
    #[serde(default)]
    pub target_steady_ms: Option<f64>,
    #[serde(default)]
    pub rival_final_cloud_ms: Option<f64>,
    #[serde(default)]
    pub compile_load_ms_per_proc: Option<f64>,
    #[serde(default)]
    pub solve_ms_per_instance: Option<f64>,
    #[serde(default)]
    pub max_integer_bits: Option<usize>,
    #[serde(default)]
    pub rival_submitted_earlier: Option<bool>,
    #[serde(default)]
    pub gvisor_multiplier: Option<f64>,
    #[serde(default)]
    pub dev_invocations: Option<usize>,
    #[serde(default)]
    pub dev_instances_per_file: Option<usize>,
    #[serde(default)]
    pub final_invocations: Option<usize>,
    #[serde(default)]
    pub final_instances_per_file: Option<usize>,
    #[serde(default)]
    pub relative_cv: Option<f64>,
    #[serde(default)]
    pub session_drift_ms: Option<f64>,
    #[serde(default)]
    pub machine_interaction_cv: Option<f64>,
    #[serde(default)]
    pub gvisor_tick_ms: Option<f64>,
    #[serde(default)]
    pub final_rounds: Option<usize>,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
}

/// Compact summary of CPython 3.13 bytecode audit diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct BytecodeAuditSummaryDto {
    pub python_version: String,
    pub total_source_bytes: usize,
    pub total_ast_nodes: usize,
    pub total_load_fast_check: usize,
    pub hot_overflow_functions: Vec<String>,
    pub raw_split_sites: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub syntax_error: Option<String>,
    pub skipped: bool,
}

impl From<&BytecodeAuditReport> for BytecodeAuditSummaryDto {
    fn from(r: &BytecodeAuditReport) -> Self {
        let total_load_fast_check = r.functions.iter().map(|f| f.load_fast_check_count).sum();
        let hot_overflow_functions = r
            .functions
            .iter()
            .filter(|f| f.is_hot_candidate && f.co_nlocals > 16)
            .map(|f| format!("{}:{} locals", f.name, f.co_nlocals))
            .collect();
        Self {
            python_version: r.python_version.clone(),
            total_source_bytes: r.total_source_bytes,
            total_ast_nodes: r.total_ast_nodes,
            total_load_fast_check,
            hot_overflow_functions,
            raw_split_sites: r.raw_split_sites.clone(),
            syntax_error: r.syntax_error.clone(),
            skipped: r.skipped,
        }
    }
}

/// Output returned by `brachis_evaluate(action="profile_task")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ProfileTaskOutput {
    pub run_id: String,
    pub task_profile: TaskProfileDto,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytecode_audit: Option<BytecodeAuditSummaryDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bytecode_warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_sim: Option<FinalSimMcpDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matched_cards: Vec<String>,
}

/// Input parameters for zero-budget `brachis_evaluate(action="precheck")`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PrecheckParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    pub candidate_paths: Vec<String>,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub branch_index: Option<usize>,
    #[serde(default)]
    pub entrypoint_path: Option<String>,
    #[serde(default)]
    pub ticket_id: Option<String>,
    #[serde(default)]
    pub search_mode: Option<String>,
    #[serde(default)]
    pub require_structural_change: Option<bool>,
    #[serde(default)]
    pub semantic_delta: Option<SemanticDeltaInput>,
    #[serde(default)]
    pub change_manifest: Option<ChangeManifestInput>,
}

/// Output returned by zero-budget `brachis_evaluate(action="precheck")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PrecheckOutput {
    pub run_id: String,
    pub ok: bool,
    pub budget_burned: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hard_rejections: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gate_diagnostics: Vec<GateDiagnosticDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytecode_audit: Option<BytecodeAuditSummaryDto>,
}

/// One first-order mathematical/VM observation passed to `brachis_evolve(action="submit_observations")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ObservationInput {
    #[serde(default)]
    pub id: String,
    pub statement: String,
    #[serde(default)]
    pub algebraic_basis: String,
}

impl ObservationInput {
    /// Converts to core [`FirstOrderObservation`].
    #[must_use]
    pub fn into_core(self) -> FirstOrderObservation {
        FirstOrderObservation {
            id: self.id,
            statement: self.statement,
            algebraic_basis: self.algebraic_basis,
        }
    }
}

/// Input parameters for `brachis_evolve(action="submit_observations")`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SubmitObservationsParams {
    #[serde(alias = "session_id")]
    pub run_id: String,
    pub observations: Vec<ObservationInput>,
    #[serde(default = "default_max_sketches")]
    pub max_sketches: usize,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
}

const fn default_max_sketches() -> usize {
    6
}

/// Summary of one generated second-order composite sketch.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CompositeSketchDto {
    pub sketch_id: String,
    pub observation_ids: Vec<String>,
    pub combined_plan: String,
    pub dispatched_count: u32,
}

/// Output returned by `brachis_evolve(action="submit_observations")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SubmitObservationsOutput {
    pub run_id: String,
    pub observations_accepted: usize,
    pub sketches: Vec<CompositeSketchDto>,
    pub next_phase: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Summary of a cross-project zero-frame inline micro-kernel card returned by `brachis_synthesize(action="extract_primitives")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MicroKernelCardDto {
    pub card_id: String,
    pub title: String,
    pub language: String,
    pub max_local_slots: usize,
    pub speedup_hint: String,
    pub avoids_overhead: String,
    pub inline_invariant_spec: String,
}

/// Control action accepted by the unified `brachis_evolve(action="supernet_op")` MCP tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SupernetActionArg {
    /// Trigger a GEPA Pareto frontier merge attempt.
    GepaMerge,
    /// Align active MCTS thought trajectories with feedback.
    MctsThoughtAlign,
    /// Validate and activate an evolved search strategy policy.
    EvolveStrategy,
    /// Reset the EvoX sliding-window stagnation monitor.
    ResetWindowMonitor,
    /// Commit a macro paradigm attempt outcome.
    CommitParadigm,
    /// Release an active scheduling ticket.
    ReleaseTicket,
    /// Read-only inspection of current supernet state.
    Inspect,
    /// Deterministic zero-LLM candidate variation (`gepa_merge`, `perturb_params`, `aegraph_simplify`).
    VaryCandidate,
}

impl SupernetActionArg {
    /// Converts this schema enum into `brachis_core::supernet::SupernetActionKind`.
    #[must_use]
    pub const fn into_core(self) -> SupernetActionKind {
        match self {
            Self::GepaMerge => SupernetActionKind::GepaMerge,
            Self::MctsThoughtAlign => SupernetActionKind::MctsThoughtAlign,
            Self::EvolveStrategy => SupernetActionKind::EvolveStrategy,
            Self::ResetWindowMonitor => SupernetActionKind::ResetWindowMonitor,
            Self::CommitParadigm => SupernetActionKind::CommitParadigm,
            Self::ReleaseTicket => SupernetActionKind::ReleaseTicket,
            Self::Inspect => SupernetActionKind::Inspect,
            Self::VaryCandidate => SupernetActionKind::VaryCandidate,
        }
    }

    /// Converts from `brachis_core::supernet::SupernetActionKind`.
    #[must_use]
    pub const fn from_core(kind: SupernetActionKind) -> Self {
        match kind {
            SupernetActionKind::GepaMerge => Self::GepaMerge,
            SupernetActionKind::MctsThoughtAlign => Self::MctsThoughtAlign,
            SupernetActionKind::EvolveStrategy => Self::EvolveStrategy,
            SupernetActionKind::ResetWindowMonitor => Self::ResetWindowMonitor,
            SupernetActionKind::CommitParadigm => Self::CommitParadigm,
            SupernetActionKind::ReleaseTicket => Self::ReleaseTicket,
            SupernetActionKind::Inspect => Self::Inspect,
            SupernetActionKind::VaryCandidate => Self::VaryCandidate,
        }
    }
}

/// Input parameters for `brachis_evolve(action="supernet_op")`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SupernetToolParams {
    /// Active run identifier (alias: `session_id`).
    #[serde(alias = "session_id")]
    pub run_id: String,
    /// Supernet control action to execute.
    pub action: SupernetActionArg,
    /// Optional trajectory or branch slot index associated with the action.
    #[serde(default)]
    pub slot: Option<usize>,
    /// Action-specific JSON object payload:
    /// - `inspect`: `{}` (read-only)
    /// - `gepa_merge`: `{}` (attempts complementary Pareto merge)
    /// - `reset_window_monitor`: `{}` (resets EvoX stagnation window)
    /// - `mcts_thought_align`: `{"candidate_id": "<uuid>", "thought": "<aligned rationale>"}`
    /// - `evolve_strategy`: `{"policy": {id, name, exploration_coeff, operator_weights, parameters, rhai_script?}, "use_dream_replay"?: bool, "include_shared_pool"?: bool, "force"?: bool}`
    /// - `commit_paradigm`: `{"paradigm": "<name>", "hypothesis": "<desc>", "status": "proposed"|"won"|"refuted"|"abandoned", "id"?: "<attempt_id>", "created_at"?: "<rfc3339>", "run_id"?: "<run_id>", "search_mode"?: "...", "baseline_score"?: f64, "achieved_score"?: f64, "failure_reason"?: "...", "evidence_summary"?: "..."}` (`id` and `created_at` default automatically if omitted)
    /// - `release_ticket`: `{"ticket_id": "<id>", "record_failure"?: bool}`
    #[serde(default)]
    pub payload: serde_json::Value,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub lease_epoch: Option<u64>,
    #[serde(default)]
    pub request_id: Option<String>,
}

/// Output returned by `brachis_evolve(action="supernet_op")`, wrapping `run_id` and receipt fields.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SupernetToolOutput {
    pub run_id: String,
    pub action: SupernetActionArg,
    pub ok: bool,
    pub summary: String,
    #[serde(default)]
    pub detail: serde_json::Value,
}

impl SupernetToolOutput {
    /// Builds a schema-compatible output from a core [`SupernetActionReceipt`].
    #[must_use]
    pub fn from_receipt(run_id: String, receipt: SupernetActionReceipt) -> Self {
        Self {
            run_id,
            action: SupernetActionArg::from_core(receipt.action),
            ok: receipt.ok,
            summary: receipt.summary,
            detail: receipt.detail,
        }
    }
}
