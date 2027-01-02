//! Adaptive architecture, config echo, compliance policy, and PES cognitive digest DTOs for `brachis-mcp`.

use std::collections::BTreeMap;

use brachis_core::config::ComplianceMode;
use brachis_core::governor::{PesSummaryDto, SaturationStatus};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Behavior when `brachis_workspace(action="init")` encounters an already-populated `run_id` in SQLite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IfExistsPolicyArg {
    /// Mint a fresh collision-free run slug (e.g. `<slug>-run2`) so historical candidates never mix.
    #[default]
    FreshSlug,
    /// Resume the existing persisted run in place without re-seeding or overwriting its candidates.
    Resume,
    /// Purge existing SQLite rows and branch worktrees for this `run_id` and start cleanly.
    Reset,
    /// Fail with an invalid-input error rather than reusing or renaming.
    Error,
}

/// Authorship and packed-blob pre-gate enforcement mode exposed via `brachis_workspace(action="init")`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ComplianceModeArg {
    #[default]
    Auto,
    MakefunStrict,
    Off,
}

impl ComplianceModeArg {
    /// Converts this schema enum into `brachis_core::config::ComplianceMode`.
    #[must_use]
    pub const fn into_core(self) -> ComplianceMode {
        match self {
            Self::Auto => ComplianceMode::Auto,
            Self::MakefunStrict => ComplianceMode::MakefunStrict,
            Self::Off => ComplianceMode::Off,
        }
    }
}

/// Echo of effective runtime configuration resolved after merging preset, `brachis.toml`, and MCP args.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EffectiveRunConfigSummary {
    pub preset: String,
    pub num_islands: usize,
    pub max_iterations: u64,
    pub migration_interval: u64,
    pub migration_rate: f64,
    pub paired_interleaved_eval: bool,
    pub paired_abba_repeats: usize,
    pub cascade_evaluation: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cascade_thresholds: Vec<f64>,
    pub timing_repeats: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub early_stopping_patience: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub novelty_threshold: Option<f64>,
    pub disable_novelty_gate: bool,
    pub compliance_mode: String,
    pub adaptive_arch_enabled: bool,
    #[serde(default)]
    pub enforce_change_manifest: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub guard_metrics: BTreeMap<String, f64>,
    pub branch_width: usize,
    pub refine_steps: usize,
}

/// Compact PES (`Plan-Execute-Evaluate-Summarize`) digest echoed on `EvaluateOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PesSummaryMcpDto {
    pub outcome_nature: String,
    pub causal_factor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sibling_rank: Option<usize>,
    pub lineage_weight: f64,
    pub recommended_next_action: String,
}

impl From<&PesSummaryDto> for PesSummaryMcpDto {
    fn from(s: &PesSummaryDto) -> Self {
        Self {
            outcome_nature: s.outcome_nature.clone(),
            causal_factor: s.causal_factor.clone(),
            sibling_rank: s.sibling_rank,
            lineage_weight: s.lineage_weight,
            recommended_next_action: s.recommended_next_action.clone(),
        }
    }
}

/// Compact saturation diagnostic echoed on `EvaluateOutput` and `StatusOutput`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SaturationStatusMcpDto {
    pub valid_evals_since_champion: u64,
    pub pregate_rejected_streak: u64,
    pub valid_evaluations: u64,
    pub effective_eval_ratio: f64,
    #[serde(default)]
    pub recent_best_rel_gain: f64,
    pub advice: String,
    pub reason: String,
}

impl From<&SaturationStatus> for SaturationStatusMcpDto {
    fn from(s: &SaturationStatus) -> Self {
        let reason = if s.reason.chars().count() > 88 {
            let mut truncated: String = s.reason.chars().take(85).collect();
            truncated.push_str("...");
            truncated
        } else {
            s.reason.clone()
        };
        Self {
            valid_evals_since_champion: s.valid_evals_since_champion,
            pregate_rejected_streak: s.pregate_rejected_streak,
            valid_evaluations: s.valid_evaluations,
            effective_eval_ratio: (s.effective_eval_ratio * 1000.0).round() / 1000.0,
            recent_best_rel_gain: (s.recent_best_rel_gain * 10000.0).round() / 10000.0,
            advice: s.advice.as_str().to_owned(),
            reason,
        }
    }
}
