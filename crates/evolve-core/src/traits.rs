//! Frozen composable trait contracts implemented across `evolve-rs` crates.

use async_trait::async_trait;

use crate::error::Result;
use crate::model::{
    AdaptiveSignal, AdmitOutcome, ArmOutcome, CandidateId, CommitMeta, DiffReport, EvalReport,
    EvalTier, EventSeq, FidelityReport, GateDecision, GlobalProgress, InsightSnapshot, IslandId,
    IslandScope, LedgerEvent, MigrationMove, PopulationDescriptor, Program, Proposal, RunId,
    SandboxHandle, ScopePolicy, SelectionPlan, StrategyPolicy, WindowMetrics,
};

/// Persistent workspace backing store for candidate sandboxes, diffs, and commits.
#[async_trait]
pub trait WorkspaceStore: Send + Sync {
    /// Creates an isolated sandbox workspace rooted at `base_oid`.
    async fn create_sandbox(
        &self,
        candidate_id: CandidateId,
        base_oid: &GitOidRef,
    ) -> Result<SandboxHandle>;

    /// Applies a proposal's edits inside the given sandbox and returns a structural diff report.
    async fn apply_and_diff(
        &self,
        handle: &SandboxHandle,
        proposal: &Proposal,
        policy: &ScopePolicy,
    ) -> Result<DiffReport>;

    /// Commits the current sandbox state with run metadata and returns its commit OID.
    async fn commit(
        &self,
        handle: &SandboxHandle,
        meta: &CommitMeta,
    ) -> Result<crate::model::GitOid>;

    /// Rolls back a sandbox or branch to the given commit OID.
    async fn rollback(&self, handle: &SandboxHandle, oid: &crate::model::GitOid) -> Result<()>;

    /// Releases and cleans up the sandbox workspace handle.
    async fn cleanup(&self, handle: &SandboxHandle) -> Result<()>;
}

/// Optional base OID selector passed when creating a sandbox workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GitOidRef {
    Head,
    Oid(crate::model::GitOid),
}

/// Append-only, tamper-evident forensic event log for a run.
#[async_trait]
pub trait ForensicLedger: Send + Sync {
    /// Appends a new event payload and returns the persisted hash-chained [`LedgerEvent`].
    async fn append(
        &self,
        run_id: &RunId,
        kind: &str,
        candidate_id: Option<CandidateId>,
        island_id: Option<IslandId>,
        payload: serde_json::Value,
    ) -> Result<LedgerEvent>;

    /// Reads ledger events strictly after `after_seq`, bounded by `limit`.
    async fn read_since(
        &self,
        run_id: &RunId,
        after_seq: Option<EventSeq>,
        limit: usize,
    ) -> Result<Vec<LedgerEvent>>;

    /// Verifies hash-chain continuity across the entire run ledger.
    async fn verify_chain(&self, run_id: &RunId) -> Result<bool>;
}

/// Population archive storing candidates, elites, and cross-island migration state.
pub trait ArchiveIndex: Send + Sync {
    /// Attempts to admit an evaluated program into the archive.
    fn admit(&mut self, program: Program) -> Result<AdmitOutcome>;

    /// Looks up a candidate by identifier.
    fn get(&self, id: CandidateId) -> Option<&Program>;

    /// Returns up to `k` top-scoring programs within `scope`.
    fn top_k(&self, scope: &IslandScope, k: usize) -> Vec<&Program>;

    /// Returns summary statistics for every island population.
    fn populations(&self) -> Vec<PopulationDescriptor>;

    /// Plans snapshot-based migration moves between islands.
    fn plan_migrations(&self, iteration: u64) -> Vec<MigrationMove>;

    /// Applies planned migration moves into destination islands.
    fn apply_migrations(&mut self, moves: &[MigrationMove]) -> Result<()>;
}

/// Strategy selecting parents, inspirations, and variation operator for the next step.
pub trait ParentSelector: Send + Sync {
    /// Produces a [`SelectionPlan`] given the current archive and adaptive signal.
    fn select(
        &mut self,
        archive: &dyn ArchiveIndex,
        island_id: IslandId,
        signal: &AdaptiveSignal,
    ) -> Result<SelectionPlan>;

    /// Notifies the selector of an observed evaluation outcome for adaptive updates.
    fn observe(&mut self, plan: &SelectionPlan, report: &EvalReport);
}

/// Generic multi-armed bandit / prioritization scheduler over arms of type `ArmId`.
pub trait ArmScheduler<ArmId>: Send + Sync
where
    ArmId: Clone + Eq + Send + Sync,
{
    /// Selects the next arm from the provided candidate slice.
    fn select_arm(&mut self, available: &[ArmId], signal: &AdaptiveSignal) -> Result<ArmId>;

    /// Records the observed reward, cost, and success status for `arm`.
    fn update(&mut self, arm: &ArmId, outcome: &ArmOutcome);

    /// Sets the baseline reference score used for relative reward normalization.
    fn set_baseline(&mut self, _baseline: f64) {}

    /// Dynamically registers a new arm without wiping existing arm statistics.
    fn add_arm(&mut self, _arm: ArmId, _name: String) {}

    /// Exports scheduler state as strict JSON (handling non-finite floats safely).
    fn export_state(&self) -> Result<serde_json::Value>;

    /// Restores scheduler state from a previously exported JSON payload.
    fn import_state(&mut self, state: &serde_json::Value) -> Result<()>;
}

/// Operator transforming a [`SelectionPlan`] and parent program into a candidate [`Proposal`].
#[async_trait]
pub trait VariationOperator: Send + Sync {
    /// Generates a new candidate proposal from the selection plan and parent context.
    async fn propose(
        &self,
        plan: &SelectionPlan,
        parent: Option<&Program>,
        inspirations: &[&Program],
        insights: Option<&InsightSnapshot>,
    ) -> Result<Proposal>;
}

/// Evaluation harness executing candidates across cascade fidelity tiers.
#[async_trait]
pub trait EvalPipeline: Send + Sync {
    /// Evaluates `proposal` inside `sandbox` at the requested [`EvalTier`].
    async fn evaluate(
        &self,
        proposal: &Proposal,
        sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> Result<EvalReport>;

    /// Returns `true` when this pipeline executes real host/container CPU benchmarks that must
    /// serialize across OS processes via `GlobalBenchmarkLease` (`flock`) when `exclusive_benchmark` is enabled.
    fn requires_global_benchmark_lease(&self) -> bool {
        false
    }

    /// Optionally reports calibration fidelity between low- and high-tier evaluations.
    async fn calibrate_fidelity(
        &self,
        _low: EvalTier,
        _high: EvalTier,
    ) -> Result<Option<FidelityReport>> {
        Ok(None)
    }
}

/// Gate deciding whether an evaluated candidate is accepted, deferred, rejected, or rolled back.
pub trait AcceptanceGate: Send + Sync {
    /// Produces a [`GateDecision`] using the evaluation report and current run progress.
    fn decide(
        &self,
        program: &Program,
        report: &EvalReport,
        progress: &GlobalProgress,
    ) -> GateDecision;
}

/// Periodic reflector distilling successes, failures, and trajectories into insights.
#[async_trait]
pub trait MetaReflector: Send + Sync {
    /// Updates and returns the latest [`InsightSnapshot`] from recent evaluations.
    async fn reflect(
        &self,
        progress: &GlobalProgress,
        recent_programs: &[Program],
        previous: Option<&InsightSnapshot>,
    ) -> Result<InsightSnapshot>;
}

/// Meta-level strategy evolver adapting prompts, operator weights, or Rhai policies.
#[async_trait]
pub trait StrategyEvolver: Send + Sync {
    /// Evaluates window metrics and optionally returns an updated [`StrategyPolicy`].
    async fn evolve_strategy(
        &self,
        current: &StrategyPolicy,
        window: &WindowMetrics,
        insights: Option<&InsightSnapshot>,
    ) -> Result<StrategyPolicy>;
}
