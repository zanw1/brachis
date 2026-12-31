//! Shared test fixture builders for `brachis-core` remediation regression suites.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use brachis_core::model::{
    AcceptanceState, CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks,
    IslandId, MeasurementTensor, Program, Proposal, RunId, VariationOpKind,
};
use chrono::Utc;
use uuid::Uuid;

/// Creates a unique temporary directory under `std::env::temp_dir()`.
pub fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("evolve-rem-{tag}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Builds a minimal [`Proposal`] for regression testing.
pub fn make_proposal(code: &str, op: VariationOpKind, parent: Option<CandidateId>) -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id: parent,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: op,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: Some("test proposal".to_owned()),
        thought: None,
        model: None,
        cost_usd: Some(0.0),
        latency_ms: Some(1),
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    }
}

/// Builds a synthetic [`EvalReport`] for `cid` at the specified `status`, `tier`, and `score`.
pub fn make_report(
    cid: CandidateId,
    status: EvalStatus,
    tier: EvalTier,
    score: Option<f64>,
) -> EvalReport {
    let mut scalar_scores = BTreeMap::new();
    if let Some(s) = score {
        scalar_scores.insert("combined_score".to_owned(), s);
    }
    EvalReport {
        candidate_id: cid,
        status,
        tier,
        primary_score: score,
        measurements: MeasurementTensor {
            scalar_scores,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 2,
        evaluated_at: Utc::now(),
        error_message: (status != EvalStatus::Passed).then(|| "simulated eval failure".to_owned()),
    }
}

/// Builds a synthetic [`Program`] snapshot with an attached full-tier report.
pub fn make_program(
    run_id: &RunId,
    code: &str,
    status: EvalStatus,
    acceptance: AcceptanceState,
    score: Option<f64>,
) -> Program {
    let id = CandidateId::new();
    let mut metrics = BTreeMap::new();
    if let Some(s) = score {
        metrics.insert("combined_score".to_owned(), s);
    }
    Program {
        id,
        run_id: run_id.clone(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 1,
        iteration_found: 1,
        code: code.to_owned(),
        language: "python".to_owned(),
        code_hash: brachis_core::code::code_sha256(code),
        git_oid: None,
        metrics,
        features: BTreeMap::new(),
        eval_report: Some(make_report(id, status, EvalTier::Full, score)),
        variation_op: Some(VariationOpKind::Diff),
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    }
}
