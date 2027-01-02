//! Shared public DTOs, circuit-breaker state, persistence keys, and internal contexts
//! for the evolutionary [`Governor`](super::Governor).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::cegis::CounterexampleArchive;
use crate::config::{BaselineMode, EvolutionConfig};
use crate::dream::{BranchOrigin, BranchStatus, DirectionCandidate};
use crate::error::{BrachisError, Result};
use crate::model::{
    AcceptanceLayers, AdaptiveSignal, AdmitOutcome, CandidateId, EvalReport, EvalStatus, EvalTier,
    GateDecision, GitOid, GlobalProgress, InsightSnapshot, IslandId, MigrationMove,
    ParadigmAttempt, PreGateVerdict, Program, RunId, SearchMode, SelectionPlan, StrategyPolicy,
    TpeTrial, VariationOpKind,
};
use crate::portfolio::{HydraPortfolio, ResidualCluster};
use crate::reformulate::{EvaluatorContractDigest, RankedBlueprint, VerifiedPrimitiveBank};
use crate::selection::{BottleneckItem, SearchModeDirective, SpecialistPair};
use crate::storage::actor::PersistenceHandle;

use super::adaptive_arch::{IslandRole, PesSummaryDto, ProblemRegime, SaturationStatus};
use super::attribution::{AttributionVerdict, ChangeManifest};
use super::supernet::{CompositeSketch, ProgressiveDisclosureContext, TaskProfile, TicketPhase};
use crate::eval::final_sim::FinalSimulationReport;

/// Default filename storing persistent circuit-breaker state per run.
pub const HARD_STOP_FILENAME: &str = ".evolution_state.json";
/// Maximum byte length emitted by [`EngineHandle::handoff_brief`](super::EngineHandle::handoff_brief).
pub const MAX_HANDOFF_BRIEF_BYTES: usize = 2560;

pub(super) const EPROCESS_STATE_KEY: &str = "eprocess_state";
pub(super) const SCHEDULER_STATE_KEY: &str = "island_scheduler";
pub(super) const PARADIGM_SCHEDULER_KEY: &str = "paradigm_scheduler_state";
pub(super) const PHASE_BREAKDOWN_KEY: &str = "phase_breakdown_state";
pub(super) const ADAEVOLVE_STATE_KEY: &str = "adaevolve_state";
pub(super) const WINDOW_MONITOR_KEY: &str = "window_monitor_state";
pub(super) const MCTS_TREE_KEY: &str = "mcts_tree_state";
pub(super) const MERGE_TRACKER_KEY: &str = "merge_tracker_state";
pub(super) const DREAM_ENGINE_KEY: &str = "dream_engine_state";
pub(super) const YARDSTICK_STATE_KEY: &str = "yardstick_state";
pub(super) const LEXICASE_STATE_KEY: &str = "lexicase_state";
pub(super) const ADAPTIVE_BOLTZMANN_KEY: &str = "adaptive_boltzmann";
pub(super) const ADAPTIVE_ARCH_KEY: &str = "adaptive_arch";
pub(super) const ACTIVE_TICKETS_KEY: &str = "active_tickets_state";
pub(super) const PLAN_SEARCH_KEY: &str = "plan_search_state";
pub(super) const DNS_ARCHIVE_KEY: &str = "dns_archive_state";
pub(super) const TASK_PROFILE_KEY: &str = "task_profile_state";
pub(super) const TRUE_SUPERNET_KEY: &str = "true_supernet_state";
pub(super) const ONLINE_FDR_KEY: &str = "online_fdr_state";
pub(super) const E_DETECTOR_KEY: &str = "e_detector_state";
pub(super) const FINAL_SIM_KEY: &str = "final_sim_state";
pub(super) const ADA_PARADIGM_POOL_KEY: &str = "ada_paradigm_pool_state";
pub(super) const HARD_STOP_STATE_KEY: &str = "hard_stop_state";
pub(super) const SOFT_GATE_STATE_KEY: &str = "soft_gate_state";
pub(super) const GATE_RECEIPTS_STATE_KEY: &str = "gate_receipts_state";
pub(super) const FAST_PROXY_YARDSTICK: &str = "fast-proxy";
pub(super) const MAX_ACTIVE_TICKETS: usize = 64;
pub(super) const MAX_RECENT_FAILURES: usize = 32;
pub(super) const MAX_TRACE_HISTORY: usize = 512;

mod exact_opt_f64 {
    use serde::{Deserialize, Deserializer, Serializer, de};

    pub fn serialize<S: Serializer>(
        val: &Option<f64>,
        ser: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match val {
            Some(v) => ser.serialize_str(&v.to_string()),
            None => ser.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        de: D,
    ) -> std::result::Result<Option<f64>, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Repr {
            Str(String),
            Num(f64),
        }
        match Option::<Repr>::deserialize(de)? {
            None => Ok(None),
            Some(Repr::Str(s)) => s.parse::<f64>().map(Some).map_err(de::Error::custom),
            Some(Repr::Num(n)) => Ok(Some(n)),
        }
    }
}

/// Persistent circuit-breaker state matching `evolution-kernel/hard_stops.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct HardStopState {
    pub iterations: u64,
    pub consecutive_failures: u64,
    #[serde(default, with = "exact_opt_f64")]
    pub plateau_best: Option<f64>,
    #[serde(default)]
    pub stagnation_steps: u64,
    pub total_usd: f64,
    pub total_tokens: u64,
    pub halted: bool,
    pub halt_reason: Option<String>,
}

impl HardStopState {
    /// Attempts to load hard-stop state from `<run_dir>/.evolution_state.json`.
    #[must_use]
    pub fn try_load(run_dir: &Path) -> Option<Self> {
        fs::read_to_string(run_dir.join(HARD_STOP_FILENAME))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
    }

    /// Loads hard-stop state from `<run_dir>/.evolution_state.json`, returning defaults if absent.
    #[must_use]
    pub fn load(run_dir: &Path) -> Self {
        Self::try_load(run_dir).unwrap_or_default()
    }

    /// Atomically persists hard-stop state via temporary file + rename.
    pub fn save(&self, run_dir: &Path) -> Result<()> {
        fs::create_dir_all(run_dir).map_err(|e| BrachisError::io_path(run_dir, e))?;
        let target = run_dir.join(HARD_STOP_FILENAME);
        let tmp = run_dir.join(format!("{HARD_STOP_FILENAME}.tmp"));
        fs::write(&tmp, format!("{}\n", serde_json::to_string_pretty(self)?))
            .map_err(|e| BrachisError::io_path(&tmp, e))?;
        fs::rename(&tmp, &target).map_err(|e| BrachisError::io_path(&target, e))
    }

    fn check_limits(
        &self,
        max_iter: u64,
        max_cf: Option<u64>,
        max_usd: Option<f64>,
    ) -> Option<String> {
        if self.iterations >= max_iter {
            Some(format!("max_iterations reached ({max_iter})"))
        } else if let Some(cf) = max_cf
            && cf > 0
            && self.consecutive_failures >= cf
        {
            Some(format!("max_consecutive_failures reached ({cf})"))
        } else if let Some(b) = max_usd
            && b > 0.0
            && self.total_usd >= b
        {
            Some(format!("max_cost_usd reached ({b:.4})"))
        } else {
            None
        }
    }

    /// Checks whether another iteration is permitted under configured caps (including optional token cap).
    pub fn precheck_with_tokens(
        &self,
        max_iterations: u64,
        max_consecutive_failures: Option<u64>,
        max_total_usd: Option<f64>,
        max_total_tokens: Option<u64>,
    ) -> std::result::Result<(), String> {
        self.precheck(max_iterations, max_consecutive_failures, max_total_usd)?;
        if let Some(cap) = max_total_tokens
            && cap > 0
            && self.total_tokens >= cap
        {
            return Err(format!("max_total_tokens reached ({cap})"));
        }
        Ok(())
    }

    /// Checks whether another iteration is permitted under configured caps.
    pub fn precheck(
        &self,
        max_iterations: u64,
        max_consecutive_failures: Option<u64>,
        max_total_usd: Option<f64>,
    ) -> std::result::Result<(), String> {
        if self.halted {
            return Err(match self.halt_reason.as_deref() {
                Some(reason) if reason.starts_with("run halted:") => reason.to_owned(),
                Some(reason) => format!("run halted: {reason}"),
                None => "run halted".to_owned(),
            });
        }
        match self.check_limits(max_iterations, max_consecutive_failures, max_total_usd) {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    /// Trips `halted` if cumulative `total_tokens` reached `max_total_tokens`.
    pub fn check_token_limit(&mut self, max_total_tokens: Option<u64>) {
        if !self.halted
            && let Some(cap) = max_total_tokens
            && cap > 0
            && self.total_tokens >= cap
        {
            self.halted = true;
            self.halt_reason = Some(format!("max_total_tokens reached ({cap})"));
        }
    }

    /// Records the result of one iteration and trips `halted` if any hard limit is reached.
    pub fn record_outcome(
        &mut self,
        accepted: bool,
        cost_usd: f64,
        tokens_used: u64,
        max_iterations: u64,
        max_consecutive_failures: Option<u64>,
        max_total_usd: Option<f64>,
    ) {
        self.iterations += 1;
        if cost_usd.is_finite() && cost_usd > 0.0 {
            self.total_usd += cost_usd;
        }
        self.total_tokens += tokens_used;
        self.consecutive_failures = if accepted {
            0
        } else {
            self.consecutive_failures + 1
        };
        if let Some(reason) =
            self.check_limits(max_iterations, max_consecutive_failures, max_total_usd)
            && !self.halted
        {
            self.halted = true;
            self.halt_reason = Some(reason);
        }
    }
}

/// Compact summary of a recent failed or rejected attempt injected into subsequent prompts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FailedAttemptSummary {
    pub candidate_id: CandidateId,
    pub iteration: u64,
    pub status: EvalStatus,
    pub score: Option<f64>,
    pub score_delta: Option<f64>,
    pub paradigm: Option<String>,
    pub rationale: Option<String>,
    pub error_excerpt: Option<String>,
}

/// Server-tracked binding for a task ticket issued by
/// [`Governor::next_task_for_island`](super::Governor::next_task_for_island).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IssuedTicket {
    pub ticket_id: String,
    pub island_id: IslandId,
    pub parent_id: Option<CandidateId>,
    pub branch_index: Option<usize>,
    pub variation_op: VariationOpKind,
    pub search_mode: SearchMode,
    pub mcts_node_id: Option<usize>,
    pub recommended_tier: EvalTier,
    pub issued_at_iter: u64,
    #[serde(default)]
    pub pregate_retries: u32,
    #[serde(default)]
    pub phase: TicketPhase,
    #[serde(default)]
    pub bound_sketch: Option<CompositeSketch>,
    #[serde(default)]
    pub supernet_operator: Option<crate::supernet::OperatorNode>,
    #[serde(default)]
    pub supernet_slot: Option<usize>,
    #[serde(default)]
    pub supernet_context: Option<crate::supernet::SupernetContext>,
}

/// Request to materialize or switch a physical exploration branch (`b0..b{W-1}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchCheckoutRequest {
    pub branch_index: usize,
    #[serde(default)]
    pub island_id: Option<IslandId>,
    #[serde(default)]
    pub origin: BranchOrigin,
    #[serde(default)]
    pub direction_id: Option<String>,
    #[serde(default)]
    pub baseline_mode: Option<BaselineMode>,
    #[serde(default)]
    pub parent_candidate_id: Option<CandidateId>,
    #[serde(default)]
    pub reset_to_base: bool,
}

/// Result returned by [`EngineHandle::checkout_branch`](super::EngineHandle::checkout_branch).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchCheckoutResult {
    pub branch_index: usize,
    pub island_id: IslandId,
    pub origin: BranchOrigin,
    pub direction_id: Option<String>,
    pub baseline_mode: BaselineMode,
    pub base_candidate_id: Option<CandidateId>,
    pub worktree_path: PathBuf,
    pub refine_step: usize,
    pub max_refine_steps: usize,
    pub status: BranchStatus,
}

/// Assignment emitted by Steps 1–2 (`Schedule -> Select`) of the governor state machine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskTicket {
    pub ticket_id: String,
    pub run_id: RunId,
    pub iteration: u64,
    pub island_id: IslandId,
    pub branch_index: Option<usize>,
    pub selection: SelectionPlan,
    pub parent: Option<Program>,
    pub inspirations: Vec<Program>,
    pub adaptive_signal: AdaptiveSignal,
    pub insights: Option<InsightSnapshot>,
    pub recommended_tier: EvalTier,
    pub strategy_policy: Option<StrategyPolicy>,
    pub search_mode_directive: SearchModeDirective,
    pub bottleneck_attribution: Vec<BottleneckItem>,
    pub compile_tax_pct: Option<f64>,
    pub dead_ends: Vec<ParadigmAttempt>,
    pub recent_failures: Vec<FailedAttemptSummary>,
    pub specialist_pair: Option<SpecialistPair>,
    pub dream_candidates: Vec<DirectionCandidate>,
    #[serde(default)]
    pub evaluator_contract_digest: Option<EvaluatorContractDigest>,
    #[serde(default)]
    pub top_residual_cluster: Option<ResidualCluster>,
    #[serde(default)]
    pub recommended_morphism: Option<RankedBlueprint>,
    #[serde(default)]
    pub sibling_tabu: Vec<String>,
    #[serde(default)]
    pub slowest_instances: Vec<(String, f64)>,
    pub evox_needs_strategy_evolution: bool,
    pub ada_needs_meta_guidance: bool,
    pub ada_exploration_intensity: f64,
    #[serde(default)]
    pub active_regime: ProblemRegime,
    #[serde(default)]
    pub regime_reason: Option<String>,
    #[serde(default)]
    pub island_role: IslandRole,
    #[serde(default)]
    pub saturation_status: SaturationStatus,
    #[serde(default)]
    pub phase: TicketPhase,
    #[serde(default)]
    pub bound_sketch: Option<CompositeSketch>,
    #[serde(default)]
    pub task_profile: Option<TaskProfile>,
    #[serde(default)]
    pub progressive_disclosure: Option<ProgressiveDisclosureContext>,
    #[serde(default)]
    pub bytecode_quotas_active: bool,
    #[serde(default)]
    pub supernet_ext: Option<crate::supernet::SupernetTicketExt>,
}

/// Complete outcome emitted by Steps 4–8 (`PreGate -> Evaluate -> AcceptGate -> Commit -> MetaHooks`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitResult {
    pub candidate_id: CandidateId,
    pub pre_gate: PreGateVerdict,
    pub report: EvalReport,
    pub decision: GateDecision,
    pub acceptance: AcceptanceLayers,
    pub admit: Option<AdmitOutcome>,
    pub git_oid: Option<GitOid>,
    pub promoted: bool,
    pub migrations: Vec<MigrationMove>,
    pub progress: GlobalProgress,
    #[serde(default)]
    pub active_regime: ProblemRegime,
    #[serde(default)]
    pub island_role: IslandRole,
    #[serde(default)]
    pub saturation_status: SaturationStatus,
    #[serde(default)]
    pub pes_summary: Option<PesSummaryDto>,
    #[serde(default)]
    pub attribution: Option<AttributionVerdict>,
    #[serde(default)]
    pub final_sim: Option<FinalSimulationReport>,
    #[serde(default)]
    pub roi_ms_per_usd: Option<f64>,
    #[serde(default)]
    pub pregate_retries_remaining: Option<u32>,
    #[serde(default)]
    pub gate_diagnostics: Vec<super::gate_diagnostics::GateDiagnosticEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_receipt: Option<super::gate_receipt::GateReceipt>,
}

#[derive(Default)]
pub(super) struct WindowAccum {
    pub(super) start_iter: u64,
    pub(super) evals: u64,
    pub(super) accepted: u64,
    pub(super) rejected: u64,
    pub(super) reward_sum: f64,
    pub(super) cost_usd: f64,
}

pub(super) struct GovernorAssembly {
    pub(super) config: EvolutionConfig,
    pub(super) run_id: RunId,
    pub(super) persistence: PersistenceHandle,
    pub(super) candidates: Vec<Program>,
    pub(super) persisted_island_count: usize,
    pub(super) bandit_states: BTreeMap<String, serde_json::Value>,
    pub(super) dead_ends: Vec<ParadigmAttempt>,
    pub(super) latest_insight: Option<InsightSnapshot>,
    pub(super) strategy: Option<StrategyPolicy>,
    pub(super) hard_stops: HardStopState,
    pub(super) progress_override: Option<GlobalProgress>,
    pub(super) created_at: DateTime<Utc>,
    pub(super) git_accepted_oid: Option<GitOid>,
    pub(super) portfolio: HydraPortfolio,
    pub(super) counterexamples: CounterexampleArchive,
    pub(super) primitive_bank: VerifiedPrimitiveBank,
}

pub(super) struct ProposalCommitMeta {
    pub(super) rationale: Option<String>,
    pub(super) thought: Option<String>,
    pub(super) cost_usd: Option<f64>,
    pub(super) tokens_used: u64,
    pub(super) tpe_trial: Option<TpeTrial>,
    pub(super) auto_tpe_id: Option<u64>,
    pub(super) mcts_node_id: Option<usize>,
    pub(super) variation_op: VariationOpKind,
    pub(super) search_mode: Option<SearchMode>,
    pub(super) change_manifest: Option<ChangeManifest>,
}

pub(super) struct GitCommitContext<'a> {
    pub(super) next_iter: u64,
    pub(super) rationale: Option<&'a str>,
    pub(super) accepted: bool,
    pub(super) champion_promoted: bool,
}

pub(super) struct ProgressUpdateContext {
    pub(super) valid_measurement: bool,
    pub(super) accepted: bool,
    pub(super) champion_promoted: bool,
    pub(super) stepping_stone_progress: bool,
    pub(super) hard_stop_reason: Option<String>,
    pub(super) cost: f64,
    pub(super) tokens_used: u64,
    pub(super) next_iter: u64,
}
