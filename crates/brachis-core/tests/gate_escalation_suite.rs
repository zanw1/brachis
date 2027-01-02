//! Integration test verifying Fast->Full escalation novelty exemption and small-score rel_pct.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use brachis_core::config::{EvolutionConfig, Preset};
use brachis_core::eval::manifest::{ArtifactManifest, ManifestEntry, ManifestFileKind};
use brachis_core::governor::{GateSeverity, Governor};
use brachis_core::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, IslandId,
    MeasurementTensor, Proposal, VariationOpKind,
};
use chrono::Utc;
use uuid::Uuid;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(error = %err, dir = %self.0.display(), "temp dir cleanup skipped");
        }
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("evolve-gate-{tag}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn make_cfg(dir: &std::path::Path) -> EvolutionConfig {
    EvolutionConfig {
        state_dir: dir.to_path_buf(),
        workspace_dir: dir.to_path_buf(),
        language: Some("python".to_owned()),
        ..EvolutionConfig::default()
    }
}

fn make_proposal(code: &str, op: VariationOpKind, parent: Option<CandidateId>) -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id: parent,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: op,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: Some("gate escalation test".to_owned()),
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

fn make_report(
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

#[tokio::test]
async fn fast_to_full_tier_escalation_exempts_novelty_promotes_and_fixes_small_rel_pct() {
    let dir = temp_dir("tier-escalate");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = make_cfg(&dir);
    cfg.apply_preset(Preset::Adaptive);
    cfg.database.disable_novelty_gate = false;
    cfg.database.soft_novelty_gate = false;
    let mut gov = Governor::init_run(cfg).await.expect("init tier gov");

    let seed_prop = make_proposal("def solve(x): return x\n", VariationOpKind::Seed, None);
    let seed_rep = make_report(
        seed_prop.id,
        EvalStatus::Passed,
        EvalTier::Full,
        Some(0.074),
    );
    let seed_out = gov
        .evaluate_and_commit_with_tier(seed_prop, Some(seed_rep), Some(EvalTier::Full))
        .await
        .expect("seed passed");

    let cand_code = "def solve(x):\n    acc = 0\n    for i in range(x):\n        acc += i * 3\n    return acc\n";
    let entry = ManifestEntry {
        relative_path: "solve.py".to_owned(),
        file_kind: ManifestFileKind::Regular,
        executable: false,
        byte_len: cand_code.len() as u64,
        sha256: "1111111111111111111111111111111111111111111111111111111111111111".to_owned(),
    };
    let manifest = ArtifactManifest::from_entries(vec![entry.clone()], Some("solve.py".to_owned()))
        .expect("mf");
    let attach_mf = |p: &mut Proposal, r: &mut EvalReport| {
        p.metadata.insert(
            "expected_execution_manifest".to_owned(),
            serde_json::to_value(&manifest).expect("json"),
        );
        r.evidence.raw_json =
            Some(serde_json::json!({ "actual_execution_entries": [entry.clone()] }));
    };

    let mut p_fast = make_proposal(
        cand_code,
        VariationOpKind::FullRewrite,
        Some(seed_out.candidate_id),
    );
    let mut r_fast = make_report(p_fast.id, EvalStatus::Passed, EvalTier::Fast, Some(1.608));
    attach_mf(&mut p_fast, &mut r_fast);
    let fast_out = gov
        .evaluate_and_commit_with_tier(p_fast, Some(r_fast), Some(EvalTier::Fast))
        .await
        .expect("fast");
    assert!(fast_out.acceptance.stepping_stone_admitted && !fast_out.acceptance.champion_promoted);
    let causal = fast_out
        .pes_summary
        .as_ref()
        .expect("pes")
        .causal_factor
        .as_str();
    assert!(
        causal.contains("+2072.97%"),
        "expected accurate small-score rel_pct +2072.97%, got: {causal}"
    );

    let mut p_full = make_proposal(
        cand_code,
        VariationOpKind::FullRewrite,
        Some(seed_out.candidate_id),
    );
    let mut r_full = make_report(p_full.id, EvalStatus::Passed, EvalTier::Full, Some(1.608));
    attach_mf(&mut p_full, &mut r_full);
    let full_out = gov
        .evaluate_and_commit_with_tier(p_full, Some(r_full), Some(EvalTier::Full))
        .await
        .expect("full");
    assert!(
        full_out.acceptance.champion_promoted,
        "Full escalation must promote: {:?}",
        full_out.gate_diagnostics
    );
    assert!(full_out.gate_diagnostics.iter().any(|d| d.gate == "novelty"
        && d.metric == "confirm_tier_escalation"
        && d.severity == GateSeverity::Warning));
    assert!(
        !full_out
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "artifact_retest")
    );

    let p_dup = make_proposal(
        cand_code,
        VariationOpKind::FullRewrite,
        Some(seed_out.candidate_id),
    );
    let r_dup = make_report(p_dup.id, EvalStatus::Passed, EvalTier::Full, Some(1.608));
    let dup_out = gov
        .evaluate_and_commit_with_tier(p_dup, Some(r_dup), Some(EvalTier::Full))
        .await
        .expect("dup");
    assert!(!dup_out.acceptance.champion_promoted);
    assert!(
        dup_out
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "novelty" && d.metric == "exact_sha256_duplicate")
    );

    let mut p_ret = make_proposal(
        cand_code,
        VariationOpKind::FullRewrite,
        Some(seed_out.candidate_id),
    );
    p_ret
        .metadata
        .insert("is_artifact_retest".to_owned(), serde_json::json!(true));
    let mut r_ret = make_report(p_ret.id, EvalStatus::Passed, EvalTier::Full, Some(1.7));
    attach_mf(&mut p_ret, &mut r_ret);
    let ret_out = gov
        .evaluate_and_commit_with_tier(p_ret, Some(r_ret), Some(EvalTier::Full))
        .await
        .expect("retest");
    assert!(!ret_out.acceptance.champion_promoted);
    assert!(
        ret_out
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "artifact_retest" && d.severity == GateSeverity::HardReject)
    );
}
