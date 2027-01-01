//! Shared supernet DTOs and declarative strategy policy validation contract
//! spanning core, MCP, CLI, and LLM orchestration layers.

use super::operator_dag::{OperatorNode, SupernetCreditStats};
use super::trace_automaton::HierIbCluster;
use crate::model::{AdaptiveSignal, StrategyPolicy, WindowMetrics};
use crate::selection::evox::{RhaiPolicySandbox, StrategyPolicyIr, validate_policy_ir};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Supernet telemetry extension attached to issued scheduling tickets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupernetTicketExt {
    /// Primary sampled operator node for the attempt.
    pub active_operator: OperatorNode,
    /// Ordered sequence of operator nodes in the sampled DAG.
    pub sampled_dag_nodes: Vec<OperatorNode>,
    /// AgentConductor-bounded directed edge density of the sampled DAG.
    pub edge_density: f64,
    /// Scalar EBR energy `E(z)` at ticket issuance.
    pub ebr_energy: f64,
    /// Riemannian gradient norm on the unit-RMS latent sphere.
    pub ebr_grad_norm: f64,
    /// Whether calibrated EBR criteria flagged convergence.
    pub ebr_converged: bool,
    /// Current ASG right-congruence automaton state.
    pub asg_state: String,
    /// Recent trace cycle repetition rate.
    pub asg_cycle_rate: f64,
    /// Whether the trace automaton raised a cycle/entropy anomaly alert.
    pub asg_anomaly_alert: bool,
    /// Compact ASG-minimal prompt digest (strictly `<= 240` bytes).
    pub asg_minimal: String,
    /// Recommended compute tier (`"fast"` or `"deep"`).
    pub recommended_compute_tier: String,
    /// Active strategy-space cluster identifier, if assigned.
    pub strategy_cluster: Option<String>,
    /// Whether early exit is eligible under calibrated EBR criteria.
    pub early_exit_eligible: bool,
}

/// Control actions accepted by the unified supernet command protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupernetActionKind {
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
    /// Deterministic zero-LLM candidate variation (`gepa_merge`, `perturb_params`, `aegraph_simplify`)
    /// with optional direct staging into a branch worktree.
    VaryCandidate,
}

/// Typed request envelope for invoking a supernet action across MCP/CLI/LLM surfaces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupernetActionRequest {
    /// Action kind to execute.
    pub action: SupernetActionKind,
    /// Optional run identifier scoped to the action.
    #[serde(default)]
    pub run_id: Option<String>,
    /// Optional slot index associated with the action.
    #[serde(default)]
    pub slot: Option<usize>,
    /// Optional structured payload specific to `action`.
    #[serde(default)]
    pub payload: serde_json::Value,
}

/// Typed acknowledgement returned after executing a [`SupernetActionRequest`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupernetActionReceipt {
    /// Action kind that was executed.
    pub action: SupernetActionKind,
    /// Whether the action completed successfully.
    pub ok: bool,
    /// Concise human-readable status summary.
    pub summary: String,
    /// Optional structured response payload.
    #[serde(default)]
    pub detail: serde_json::Value,
}

/// Read-only inspection snapshot exposing EBR, automaton, DAG policy, and strategy metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupernetInspectionDto {
    /// Active supernet execution mode (`lightweight_bandit` default vs `full_telemetry`).
    #[serde(default)]
    pub mode: super::TrueSupernetMode,
    /// Number of online EBR updates applied.
    pub ebr_updates: u64,
    /// Current convergence residual threshold `delta_conv`.
    pub ebr_delta_conv: f64,
    /// Current convergence sigmoid temperature `kappa`.
    pub ebr_kappa: f64,
    /// Active trajectory slot count tracked by EBR.
    pub ebr_active_slots: usize,
    /// Number of SXM niches currently marked assigned.
    pub sxm_assigned_count: usize,
    /// Total known niches for SXM quota tracking.
    pub sxm_total_niches: usize,
    /// Number of quotient states in the ASG automaton.
    pub asg_state_count: usize,
    /// Top JSD choke-point states `(state, jsd)`.
    pub asg_choke_points: Vec<(String, f64)>,
    /// Two-level hierarchical Information Bottleneck clusters.
    pub asg_hier_ib_clusters: Vec<HierIbCluster>,
    /// Number of MaAS REINFORCE updates applied.
    pub dag_policy_updates: u64,
    /// Running baseline reward used by REINFORCE.
    pub dag_running_baseline: f64,
    /// Most recent sampled operator node, if any.
    pub last_active_operator: Option<OperatorNode>,
    /// Number of registered strategy-space candidates.
    pub strategy_candidate_count: usize,
    /// Counts of candidates per strategy cluster.
    pub strategy_cluster_counts: BTreeMap<String, u64>,
    /// Ticket-scoped supernet execution rate and per-operator win rates.
    #[serde(default)]
    pub supernet_credit_stats: SupernetCreditStats,
}

/// Validates a [`StrategyPolicy`] via [`validate_policy_ir`] and, when present,
/// the zero-IO [`RhaiPolicySandbox`].
pub fn validate_strategy_policy_ir(
    policy: &StrategyPolicy,
    signal: &AdaptiveSignal,
    window: &WindowMetrics,
) -> Result<(), String> {
    if policy.name.trim().is_empty() {
        return Err("strategy policy name must not be empty".to_owned());
    }
    for (k, &v) in &policy.parameters {
        if !v.is_finite() {
            return Err(format!("strategy parameter '{k}' must be finite"));
        }
    }
    let ir = StrategyPolicyIr {
        parent_strategy: None,
        exploration_ratio: policy
            .parameters
            .get("exploration_ratio")
            .copied()
            .unwrap_or(0.2),
        exploitation_ratio: policy
            .parameters
            .get("exploitation_ratio")
            .copied()
            .unwrap_or(0.7),
        migration_rate: policy
            .parameters
            .get("migration_rate")
            .copied()
            .unwrap_or(0.1),
        exploration_coeff: policy.exploration_coeff,
        operator_weights: policy.operator_weights.clone(),
        max_depth: None,
        rationale: policy.name.clone(),
    };
    validate_policy_ir(&ir).map_err(|e| e.to_string())?;
    if let Some(script) = &policy.rhai_script {
        RhaiPolicySandbox::default()
            .evaluate_policy(script, signal, window)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_policy_ir_and_rejects_invalid_ratios() {
        let mut policy = StrategyPolicy {
            id: "p0".to_owned(),
            name: "balanced".to_owned(),
            version: 1,
            prompt_template: None,
            operator_weights: BTreeMap::new(),
            exploration_coeff: 1.2,
            rhai_script: Some("#{ exploration_coeff: 1.1, migration_urgency: 0.2 }".to_owned()),
            parameters: BTreeMap::new(),
            score: None,
        };
        let sig = AdaptiveSignal::default();
        let win = WindowMetrics::default();
        assert!(validate_strategy_policy_ir(&policy, &sig, &win).is_ok());

        policy
            .parameters
            .insert("exploration_ratio".to_owned(), 0.8);
        policy
            .parameters
            .insert("exploitation_ratio".to_owned(), 0.5);
        assert!(validate_strategy_policy_ir(&policy, &sig, &win).is_err());

        policy.name = "   ".to_owned();
        assert!(validate_strategy_policy_ir(&policy, &sig, &win).is_err());
    }
}
