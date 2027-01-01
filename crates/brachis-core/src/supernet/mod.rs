//! Unified supernet state combining Energy-Based Reasoner (EBR), deterministic
//! trace automaton (`ASG` / `FSM-D`), MaAS operator-DAG policy with AgentConductor
//! density gating, SeaEvo/DGM strategy space, and shared control protocol DTOs.

pub mod energy_ebr;
pub mod operator_dag;
pub mod protocol;
pub mod strategy_space;
pub mod trace_automaton;

pub use energy_ebr::{
    CalibrationSample, DecisionLatentInput, ENERGY_DIM, EbrEnergyState, EnergyActivation,
    HISTORY_CAP, LatentState, TrajectorySlot, build_decision_latent_vector, project_rms_sphere,
};
pub use operator_dag::{
    ALL_OPERATORS, MaasDagPolicy, OPERATOR_COUNT, OperatorCreditStats, OperatorNode,
    SampledOperatorDag, SupernetContext, SupernetCreditStats,
};
pub use protocol::{
    SupernetActionKind, SupernetActionReceipt, SupernetActionRequest, SupernetInspectionDto,
    SupernetTicketExt, validate_strategy_policy_ir,
};
pub use strategy_space::{
    EvolvabilityStats, StrategyDescriptor, StrategyOutcome, StrategySpaceState,
};
pub use trace_automaton::{
    AsgAutomaton, AutomatonMonitorVerdict, CANONICAL_ALPHABET, HierIbCluster, INIT_STATE,
    MINIMAL_PROMPT_MAX_LEN, classify_activity,
};

use crate::error::Result;
use rusqlite::{Connection, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// SQLite filename storing cross-run supernet priors inside a state directory.
const GLOBAL_PRIOR_DB: &str = "supernet_priors.db";
/// Damping factor applied when loading cross-run policy priors so old runs softly guide new ones.
const PRIOR_LOAD_DECAY: f64 = 0.5;
/// Maximum active ticket-scoped operator/context bindings retained in memory and SQLite state.
const MAX_TICKET_BINDINGS: usize = 64;

/// Execution mode for [`TrueSupernetState`], trading off lightweight online bandit updates
/// against full EBR Riemannian sphere calibration and reverse SXM niche assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrueSupernetMode {
    /// Default lightweight fast-path: updates ASG `tabu_operators` and `fsm_prefix_priors`,
    /// ticket-bound MaAS `dag_policy` REINFORCE, and `strategy_space`, while skipping
    /// decorative `assign_reverse_sxm` and per-commit EBR sphere gradient calibration.
    #[default]
    LightweightBandit,
    /// Full telemetry mode running per-commit EBR sphere calibration and reverse SXM tracking.
    FullTelemetry,
}

impl TrueSupernetMode {
    /// Returns the canonical `snake_case` mode identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LightweightBandit => "lightweight_bandit",
            Self::FullTelemetry => "full_telemetry",
        }
    }
}

/// Aggregated serializable supernet state persisted across run checkpoints and restarts.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrueSupernetState {
    /// Runtime fast-path vs full-telemetry mode (defaults to [`TrueSupernetMode::LightweightBandit`]).
    #[serde(default)]
    pub mode: TrueSupernetMode,
    /// Energy-Based Reasoner parameters, trajectories, and SXM niche pool.
    pub ebr: EbrEnergyState,
    /// Deterministic trace automaton and discriminative transition statistics.
    pub automaton: AsgAutomaton,
    /// Online-trained MaAS operator-DAG policy.
    pub dag_policy: MaasDagPolicy,
    /// Strategy-space descriptors, cluster stagnation, and offspring evolvability.
    pub strategy_space: StrategySpaceState,
    /// Most recent context used for operator-DAG sampling (telemetry only; never used for REINFORCE credit).
    #[serde(default)]
    pub last_context: Option<SupernetContext>,
    /// Most recent sampled operator DAG (telemetry only; never used for REINFORCE credit).
    #[serde(default)]
    pub last_sampled: Option<SampledOperatorDag>,
    /// Per-ticket `(OperatorNode, SupernetContext)` bindings persisted atomically inside SQLite
    /// so concurrent or out-of-order commits always credit the exact operator sampled for that ticket.
    #[serde(default)]
    pub active_ticket_bindings: BTreeMap<String, (OperatorNode, SupernetContext)>,
}

impl TrueSupernetState {
    /// Constructs a new default supernet state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds `ticket_id` to its exact sampled `(operator, ctx)` and increments sampled telemetry.
    pub fn bind_ticket(
        &mut self,
        ticket_id: impl Into<String>,
        operator: OperatorNode,
        ctx: SupernetContext,
    ) {
        let tid = ticket_id.into();
        if tid.is_empty() {
            return;
        }
        self.active_ticket_bindings.insert(tid, (operator, ctx));
        while self.active_ticket_bindings.len() > MAX_TICKET_BINDINGS {
            if let Some(oldest) = self.active_ticket_bindings.keys().next().cloned() {
                self.active_ticket_bindings.remove(&oldest);
            } else {
                break;
            }
        }
        self.dag_policy.record_sampled(operator);
    }

    /// Inspects an active ticket binding without removing it.
    #[must_use]
    pub fn get_ticket_binding(&self, ticket_id: &str) -> Option<&(OperatorNode, SupernetContext)> {
        self.active_ticket_bindings.get(ticket_id)
    }

    /// Consumes and returns the exact `(OperatorNode, SupernetContext)` bound to `ticket_id`.
    pub fn take_ticket_binding(
        &mut self,
        ticket_id: &str,
    ) -> Option<(OperatorNode, SupernetContext)> {
        self.active_ticket_bindings.remove(ticket_id)
    }

    /// Releases an unbound or abandoned ticket without crediting REINFORCE.
    pub fn release_ticket_binding(&mut self, ticket_id: &str) -> bool {
        self.active_ticket_bindings.remove(ticket_id).is_some()
    }

    /// Credits the exact `(operator, context)` bound to `ticket_id` via REINFORCE.
    /// Never falls back to global `last_sampled` or `last_context`.
    pub fn credit_ticket(
        &mut self,
        ticket_id: &str,
        reward: f64,
        cost: f64,
        won: bool,
        stepping_stone: bool,
    ) -> Option<OperatorNode> {
        let Some((op, ctx)) = self.take_ticket_binding(ticket_id) else {
            self.dag_policy.record_unmatched_commit();
            return None;
        };
        self.dag_policy
            .reinforce_update(&ctx, op, reward, cost, 0.05, 0.02);
        self.dag_policy
            .record_credit(op, won, stepping_stone, reward);
        Some(op)
    }

    /// Loads and merges cross-run supernet priors (ASG automaton, decayed MaAS DAG policy, and
    /// strategy cluster statistics) from `state_dir/supernet_priors.db`.
    pub fn load_global_priors(&mut self, state_dir: &Path) -> Result<usize> {
        let db_path = state_dir.join(GLOBAL_PRIOR_DB);
        let mut merged = self.automaton.load_and_merge_global_prior(&db_path)?;
        if !db_path.exists() {
            return Ok(merged);
        }
        let conn = Connection::open(&db_path)?;
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA busy_timeout = 5000;")?;
        merged += load_dag_policy_prior(&conn, &mut self.dag_policy)?;
        merged += load_strategy_prior(&conn, &mut self.strategy_space)?;
        Ok(merged)
    }

    /// Persists cross-run supernet priors (ASG automaton, MaAS DAG policy, and strategy cluster
    /// statistics) into `state_dir/supernet_priors.db` with WAL and `busy_timeout = 5000`.
    pub fn save_global_priors(&self, state_dir: &Path) -> Result<()> {
        let db_path = state_dir.join(GLOBAL_PRIOR_DB);
        self.automaton.save_global_prior(&db_path)?;
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut conn = Connection::open(&db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA busy_timeout = 5000; \
             CREATE TABLE IF NOT EXISTS supernet_dag_policy_prior (\
                 id INTEGER PRIMARY KEY CHECK (id = 1), \
                 payload_json TEXT NOT NULL, \
                 updates_applied INTEGER NOT NULL\
             ); \
             CREATE TABLE IF NOT EXISTS supernet_strategy_prior (\
                 cluster_id TEXT PRIMARY KEY, \
                 count REAL NOT NULL, \
                 stagnation REAL NOT NULL\
             );",
        )?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        save_dag_policy_prior(&tx, &self.dag_policy)?;
        save_strategy_prior(&tx, &self.strategy_space)?;
        tx.commit()?;
        Ok(())
    }

    /// Builds a read-only inspection summary of the current supernet state.
    /// Expensive automaton summaries (`jsd_choke_points`, `compute_hier_ib_clusters`) are
    /// computed lazily here and never on hot commit/ticket paths.
    #[must_use]
    pub fn inspect(&self) -> SupernetInspectionDto {
        SupernetInspectionDto {
            mode: self.mode,
            ebr_updates: self.ebr.updates_applied,
            ebr_delta_conv: self.ebr.delta_conv,
            ebr_kappa: self.ebr.kappa,
            ebr_active_slots: self.ebr.trajectories.len(),
            sxm_assigned_count: self.ebr.sxm_assigned_niches.len(),
            sxm_total_niches: self.ebr.sxm_total_niches,
            asg_state_count: self.automaton.states.len(),
            asg_choke_points: self.automaton.jsd_choke_points(5),
            asg_hier_ib_clusters: self.automaton.compute_hier_ib_clusters(4, 2.0),
            dag_policy_updates: self.dag_policy.updates_applied,
            dag_running_baseline: self.dag_policy.running_baseline,
            last_active_operator: self.last_sampled.as_ref().map(|s| s.active_operator),
            strategy_candidate_count: self.strategy_space.descriptors.len(),
            strategy_cluster_counts: self.strategy_space.cluster_counts.clone(),
            supernet_credit_stats: self.dag_policy.credit_stats(),
        }
    }

    /// Assembles a [`SupernetTicketExt`] from a sampled DAG, automaton verdict, and EBR slot.
    #[must_use]
    pub fn build_ticket_ext(
        &self,
        sampled: &SampledOperatorDag,
        verdict: &AutomatonMonitorVerdict,
        slot: usize,
        strategy_cluster: Option<String>,
    ) -> SupernetTicketExt {
        let slot_state = self.ebr.trajectories.get(&slot);
        SupernetTicketExt {
            active_operator: sampled.active_operator,
            sampled_dag_nodes: sampled.ordered_nodes.clone(),
            edge_density: sampled.edge_density,
            ebr_energy: slot_state.map_or(0.0, |t| t.energy),
            ebr_grad_norm: slot_state.map_or(0.0, |t| t.grad_norm),
            ebr_converged: slot_state.is_some_and(|t| t.converged),
            asg_state: verdict.current_state.clone(),
            asg_cycle_rate: verdict.cycle_rate,
            asg_anomaly_alert: verdict.anomaly_alert,
            asg_minimal: verdict.minimal_prompt.clone(),
            recommended_compute_tier: sampled.recommended_compute_tier.clone(),
            strategy_cluster,
            early_exit_eligible: sampled.early_exit_eligible,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct DagPolicyPriorPayload {
    theta: [[f64; ENERGY_DIM]; OPERATOR_COUNT],
    bias: [f64; OPERATOR_COUNT],
    running_baseline: f64,
    updates_applied: u64,
}

fn save_dag_policy_prior(conn: &Connection, policy: &MaasDagPolicy) -> Result<()> {
    let payload = DagPolicyPriorPayload {
        theta: policy.theta,
        bias: policy.bias,
        running_baseline: if policy.running_baseline.is_finite() {
            policy.running_baseline
        } else {
            0.0
        },
        updates_applied: policy.updates_applied,
    };
    let json = serde_json::to_string(&payload)?;
    conn.execute(
        "INSERT INTO supernet_dag_policy_prior (id, payload_json, updates_applied) VALUES (1, ?1, ?2) \
         ON CONFLICT(id) DO UPDATE SET \
         payload_json = CASE WHEN excluded.updates_applied >= supernet_dag_policy_prior.updates_applied \
                             THEN excluded.payload_json ELSE supernet_dag_policy_prior.payload_json END, \
         updates_applied = MAX(supernet_dag_policy_prior.updates_applied, excluded.updates_applied)",
        params![json, policy.updates_applied as i64],
    )?;
    Ok(())
}

fn load_dag_policy_prior(conn: &Connection, policy: &mut MaasDagPolicy) -> Result<usize> {
    let has_table: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='supernet_dag_policy_prior'",
        [],
        |r| r.get(0),
    )?;
    if has_table == 0 {
        return Ok(0);
    }
    let row: Option<(String, i64)> = conn
        .query_row(
            "SELECT payload_json, updates_applied FROM supernet_dag_policy_prior WHERE id = 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .ok();
    let Some((json, updates)) = row else {
        return Ok(0);
    };
    let payload: DagPolicyPriorPayload = serde_json::from_str(&json)?;
    if updates <= 0 {
        return Ok(0);
    }
    let decay = PRIOR_LOAD_DECAY;
    for r in 0..OPERATOR_COUNT {
        if payload.bias[r].is_finite() {
            policy.bias[r] =
                ((1.0 - decay) * policy.bias[r] + decay * payload.bias[r]).clamp(-8.0, 8.0);
        }
        for c in 0..ENERGY_DIM {
            if payload.theta[r][c].is_finite() {
                policy.theta[r][c] = ((1.0 - decay) * policy.theta[r][c]
                    + decay * payload.theta[r][c])
                    .clamp(-8.0, 8.0);
            }
        }
    }
    if payload.running_baseline.is_finite() {
        policy.running_baseline =
            (1.0 - decay) * policy.running_baseline + decay * payload.running_baseline;
    }
    Ok(1)
}

fn save_strategy_prior(conn: &Connection, strategy: &StrategySpaceState) -> Result<()> {
    for (cluster_id, &count) in &strategy.cluster_counts {
        let stag = strategy
            .cluster_stagnation
            .get(cluster_id)
            .copied()
            .unwrap_or(0);
        conn.execute(
            "INSERT INTO supernet_strategy_prior (cluster_id, count, stagnation) VALUES (?1, ?2, ?3) \
             ON CONFLICT(cluster_id) DO UPDATE SET \
             count = MAX(supernet_strategy_prior.count, excluded.count), \
             stagnation = MAX(supernet_strategy_prior.stagnation, excluded.stagnation)",
            params![cluster_id, count as f64, stag as f64],
        )?;
    }
    Ok(())
}

fn load_strategy_prior(conn: &Connection, strategy: &mut StrategySpaceState) -> Result<usize> {
    let has_table: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='supernet_strategy_prior'",
        [],
        |r| r.get(0),
    )?;
    if has_table == 0 {
        return Ok(0);
    }
    let mut stmt =
        conn.prepare("SELECT cluster_id, count, stagnation FROM supernet_strategy_prior")?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, f64>(1)?,
            r.get::<_, f64>(2)?,
        ))
    })?;
    let mut merged = 0usize;
    for row in rows {
        let (cluster_id, count, stag) = row?;
        let damped_count = if count.is_finite() && count > 0.0 {
            (count * PRIOR_LOAD_DECAY).round() as u64
        } else {
            0
        };
        let damped_stag = if stag.is_finite() && stag > 0.0 {
            (stag * PRIOR_LOAD_DECAY).round() as u64
        } else {
            0
        };
        if damped_count > 0 {
            let entry = strategy
                .cluster_counts
                .entry(cluster_id.clone())
                .or_insert(0);
            *entry = (*entry).max(damped_count);
            let stag_entry = strategy.cluster_stagnation.entry(cluster_id).or_insert(0);
            *stag_entry = (*stag_entry).max(damped_stag);
            merged += 1;
        }
    }
    Ok(merged)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supernet_priors_persist_dag_policy_and_strategy_with_decay() {
        let dir = std::env::temp_dir().join(format!("evolve-priors-{}", uuid::Uuid::now_v7()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut src = TrueSupernetState::new();
        src.automaton.observe_and_monitor("refine:win", true);
        src.dag_policy.theta[0][0] = 2.0;
        src.dag_policy.bias[1] = 1.4;
        src.dag_policy.running_baseline = 0.8;
        src.dag_policy.updates_applied = 5;
        src.strategy_space
            .cluster_counts
            .insert("dp::pivot::concept".to_owned(), 6);
        src.strategy_space
            .cluster_stagnation
            .insert("dp::pivot::concept".to_owned(), 2);
        src.save_global_priors(&dir).unwrap();

        let mut loaded = TrueSupernetState::new();
        let merged = loaded.load_global_priors(&dir).unwrap();
        assert!(
            merged >= 3,
            "expected automaton + dag + strategy priors, got {merged}"
        );
        assert!((loaded.dag_policy.theta[0][0] - 1.0).abs() < 1e-9);
        assert!((loaded.dag_policy.bias[1] - 0.7).abs() < 1e-9);
        assert!((loaded.dag_policy.running_baseline - 0.4).abs() < 1e-9);
        assert_eq!(
            loaded
                .strategy_space
                .cluster_counts
                .get("dp::pivot::concept"),
            Some(&3)
        );
        std::fs::remove_dir_all(&dir).expect("cleanup temp prior dir");
    }
}
