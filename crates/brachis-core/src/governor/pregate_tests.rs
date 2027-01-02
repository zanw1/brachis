//! Unit tests for PreGate static, structural, manifest, novelty, and alpha-skeleton checks.

use std::collections::BTreeMap;

use chrono::Utc;

use crate::model::{
    AcceptanceState, CandidateId, IslandId, Program, Proposal, RunId, VariationOpKind,
};
use crate::traits::ArchiveIndex;

use super::gate_diagnostics::{alpha_normalize_skeleton_with_count, measure_proposal_diff_lines};

fn alpha_normalize_skeleton(src: &str, language: &str) -> String {
    alpha_normalize_skeleton_with_count(src, language).0
}

fn sample_program(code: &str, entrypoint: Option<&str>) -> Program {
    Program {
        id: CandidateId::new(),
        run_id: RunId::from_slug("pregate-unit"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: 0,
        code: code.to_owned(),
        language: "python".to_owned(),
        code_hash: String::new(),
        git_oid: None,
        metrics: BTreeMap::new(),
        features: BTreeMap::new(),
        eval_report: None,
        variation_op: None,
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: entrypoint.map(str::to_owned),
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: AcceptanceState::Champion,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    }
}

#[test]
fn measure_proposal_diff_lines_matches_entrypoint_when_only_child_has_candidate_files() {
    let parent_code = "def solve(x):\n    a = x + 1\n    b = a * 2\n    return b\n";
    let child_code = "def solve(x):\n    a = x + 1\n    b = a * 3\n    return b\n";
    let parent = sample_program(parent_code, Some("solve.py"));
    let proposal = Proposal {
        id: CandidateId::new(),
        parent_id: Some(parent.id),
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Diff,
        proposed_code: child_code.to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::from([("solve.py".to_owned(), child_code.to_owned())]),
        entrypoint_path: Some("solve.py".to_owned()),
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let (changed, base_lines) = measure_proposal_diff_lines(&parent, &proposal);
    assert_eq!(base_lines, 4);
    assert_eq!(
        changed, 2,
        "single modified line yields 1 delete + 1 insert"
    );
}

struct TempDirGuard(std::path::PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.0) {
            tracing::debug!(error = %err, dir = %self.0.display(), "temp dir cleanup skipped");
        }
    }
}

#[tokio::test]
async fn pregate_enforces_change_manifest_when_enabled() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-pregate-manifest-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = crate::config::EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir,
        ..crate::config::EvolutionConfig::default()
    };
    cfg.metrology.enforce_change_manifest = true;
    cfg.database.disable_novelty_gate = true;
    let gov = crate::governor::Governor::init_run(cfg)
        .await
        .expect("init_run");

    let mut proposal = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Diff,
        proposed_code: "def solve(x):\n    return x + 1\n".to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("solve.py".to_owned()),
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };

    let missing = gov.run_pre_gate(&proposal, None);
    assert!(
        matches!(missing, crate::model::PreGateVerdict::Reject { ref reasons } if reasons.iter().any(|r| r.contains("missing change_manifest")))
    );

    proposal.metadata.insert(
        "change_manifest".to_owned(),
        serde_json::json!({
            "target_phase_or_cluster": "phase:hot_loop",
            "predicted_metric": "runtime_ms",
            "causal_mechanism": "hoist invariant computation outside loop"
        }),
    );
    let valid = gov.run_pre_gate(&proposal, None);
    assert!(
        matches!(valid, crate::model::PreGateVerdict::Pass),
        "expected Pass with valid change_manifest, got {valid:?}"
    );
}

#[tokio::test]
async fn pregate_blocks_concept_discovery_without_ticket_and_checks_champion_novelty() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-pregate-round2-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = crate::config::EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir,
        ..crate::config::EvolutionConfig::default()
    };
    cfg.metrology.enforce_change_manifest = true;
    let mut gov = crate::governor::Governor::init_run(cfg)
        .await
        .expect("init_run");

    let base_body: String = (0..30)
        .map(|i| format!("def helper_{i}(x):\n    return (x + {i}) * 3\n"))
        .collect();
    let v3_code = format!("{base_body}def solve(x):\n    return x + 1\n");
    let v5_code = format!("{base_body}def solve(x):\n    acc = x * 2\n    return acc + 3\n");
    let mk_prop = |code: &str, op: VariationOpKind, parent_id: Option<CandidateId>| Proposal {
        id: CandidateId::new(),
        parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: op,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("solve.py".to_owned()),
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let mk_rep = |cid: CandidateId, score: f64| crate::model::EvalReport {
        candidate_id: cid,
        status: crate::model::EvalStatus::Passed,
        tier: crate::model::EvalTier::Full,
        primary_score: Some(score),
        measurements: crate::model::MeasurementTensor {
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
            runtime_ms: Some(10.0),
            ..crate::model::MeasurementTensor::default()
        },
        evidence: crate::model::EvalEvidence::default(),
        integrity: crate::model::IntegrityChecks::default(),
        duration_ms: 10,
        evaluated_at: Utc::now(),
        error_message: None,
    };

    let p3 = mk_prop(&v3_code, VariationOpKind::Seed, None);
    let c3 = gov
        .evaluate_and_commit(p3.clone(), Some(mk_rep(p3.id, 1.0)))
        .await
        .expect("commit v3");
    assert!(c3.acceptance.champion_promoted);

    // UnobservablePrediction must block champion promotion when enforce_change_manifest is enabled.
    let mut p5 = mk_prop(&v5_code, VariationOpKind::Diff, Some(c3.candidate_id));
    p5.metadata.insert(
        "change_manifest".to_owned(),
        serde_json::json!({
            "target_phase_or_cluster": "phase:missing",
            "predicted_metric": "nonexistent_metric",
            "causal_mechanism": "predict an unemitted metric to test fail-closed block"
        }),
    );
    let c5_unobs = gov
        .evaluate_and_commit(p5.clone(), Some(mk_rep(p5.id, 5.0)))
        .await
        .expect("commit unobservable");
    assert!(!c5_unobs.acceptance.champion_promoted);
    assert_eq!(
        c5_unobs.attribution.as_ref().map(|a| a.outcome),
        Some(crate::governor::AttributionOutcome::UnobservablePrediction)
    );
    assert!(matches!(
        c5_unobs.decision,
        crate::model::GateDecision::Defer { .. }
    ));

    // Promote a real champion v5 with observable metric `runtime_ms`.
    let v5_real = format!("{base_body}def solve(x):\n    y = x * 3\n    return y + 7\n");
    let mut p5r = mk_prop(&v5_real, VariationOpKind::Diff, Some(c3.candidate_id));
    p5r.metadata.insert(
        "change_manifest".to_owned(),
        serde_json::json!({
            "target_phase_or_cluster": "phase:solve",
            "predicted_metric": "runtime_ms",
            "min_expected_delta_pct": 1.0,
            "causal_mechanism": "reduce operations in solve entrypoint for measurable win"
        }),
    );
    let mut r5r = mk_rep(p5r.id, 5.0);
    r5r.measurements.runtime_ms = Some(8.0);
    let c5 = gov
        .evaluate_and_commit(p5r, Some(r5r))
        .await
        .expect("commit v5");
    assert!(c5.acceptance.champion_promoted);

    // Near-duplicate comment/whitespace variant of Champion v5 bound to OLD parent v3:
    // emits soft Warning by default (`soft_novelty_gate = true`) and hard Reject when disabled.
    let mut v6 = mk_prop(
        &format!("{v5_real}# noise noop comment\n\n"),
        VariationOpKind::Diff,
        Some(c3.candidate_id),
    );
    v6.metadata.insert(
        "change_manifest".to_owned(),
        serde_json::json!({
            "target_phase_or_cluster": "phase:solve",
            "predicted_metric": "runtime_ms",
            "causal_mechanism": "test novelty warning/rejection against champion despite stale parent"
        }),
    );
    let v3_ref = gov.archive.get(c3.candidate_id);
    let v6_soft = gov.pre_gate_report_with_audit(&v6, v3_ref, None);
    assert!(
        matches!(v6_soft.verdict, crate::model::PreGateVerdict::Warn { ref warnings } if warnings.iter().any(|w| w.contains("novelty gate warning"))),
        "expected soft novelty warning vs champion by default, got {v6_soft:?}"
    );
    assert!(
        v6_soft
            .diagnostics
            .iter()
            .any(|d| d.gate == "novelty" && d.config_key == "database.soft_novelty_gate")
    );
    gov.config.database.soft_novelty_gate = false;
    let v6_hard = gov.pre_gate_check_with_audit(&v6, v3_ref, None);
    assert!(
        matches!(v6_hard, crate::model::PreGateVerdict::Reject { ref reasons } if reasons.iter().any(|r| r.contains("novelty gate rejected"))),
        "expected hard novelty rejection vs champion when soft_novelty_gate=false, got {v6_hard:?}"
    );
    gov.config.database.soft_novelty_gate = true;

    // Exact artifact retest explicitly flagged must pass novelty gate.
    let mut retest = mk_prop(&v5_real, VariationOpKind::Diff, Some(c5.candidate_id));
    retest
        .metadata
        .insert("is_artifact_retest".to_owned(), serde_json::json!(true));
    retest.metadata.insert(
        "change_manifest".to_owned(),
        serde_json::json!({
            "target_phase_or_cluster": "phase:solve",
            "predicted_metric": "runtime_ms",
            "causal_mechanism": "explicit replicate noise retest of identical artifact"
        }),
    );
    assert!(matches!(
        gov.pre_gate_check_with_audit(&retest, gov.archive.get(c5.candidate_id), None),
        crate::model::PreGateVerdict::Pass
    ));

    // ConceptDiscovery with NO ticket_id and NO sketches must block non-Seed non-TPE proposal.
    gov.task_profile = Some(crate::governor::build_task_profile(
        crate::governor::TaskProfileInput {
            problem_keywords: &[],
            compile_tax_pct: 0.0,
            instance_count: 1,
            instance_cost_cv: 0.0,
            max_integer_bits: 0,
            incumbent_steady_ms: Some(200.0),
            target_steady_ms: Some(100.0),
            stagnation_steps: 0,
            matched_card_ids: &[],
        },
    ));
    let mut cd_prop = mk_prop(
        &format!("{base_body}def solve(x):\n    return sum(range(x))\n"),
        VariationOpKind::Diff,
        Some(c5.candidate_id),
    );
    cd_prop.metadata.insert(
        "change_manifest".to_owned(),
        serde_json::json!({
            "target_phase_or_cluster": "phase:solve",
            "predicted_metric": "runtime_ms",
            "causal_mechanism": "switch linear arithmetic to range sum pivot"
        }),
    );
    cd_prop.metadata.insert(
        "semantic_delta".to_owned(),
        serde_json::json!({
            "from_mechanism": "linear formula",
            "to_mechanism": "loop summation"
        }),
    );
    let precomputed = crate::governor::BytecodeAuditReport {
        python_version: "3.13.0".to_owned(),
        syntax_error: Some("synthetic precomputed syntax error".to_owned()),
        total_source_bytes: 0,
        total_ast_nodes: 0,
        functions: Vec::new(),
        raw_split_sites: Vec::new(),
        audit_elapsed_ms: 0.0,
        skipped: false,
        skip_reason: None,
    };
    let cd_verdict = gov.pre_gate_check_with_audit(
        &cd_prop,
        gov.archive.get(c5.candidate_id),
        Some(&precomputed),
    );
    assert!(
        matches!(cd_verdict, crate::model::PreGateVerdict::Reject { ref reasons } if reasons.iter().any(|r| r.contains("concept_discovery ideation gate")) && reasons.iter().any(|r| r.contains("synthetic precomputed syntax error"))),
        "expected empty-ticket ConceptDiscovery block and reused precomputed audit, got {cd_verdict:?}"
    );
}

#[test]
fn alpha_normalize_rejects_renamed_comment_clone_but_keeps_literal_sweeps_distinct() {
    let a = "def solve(n):\n    # first comment\n    back = [0] * n\n    for i in range(n):\n        back[i] = i + 2\n    return back\n";
    let renamed = "def solve(m):\n    # completely rewritten comment\n    tbl_back = [0] * m\n    for j in range(m):\n        tbl_back[j] = j + 2\n    return tbl_back\n";
    let with_docs = "\"\"\"Module doc.\"\"\"\ndef solve(m): \"\"\"Inline doc.\"\"\"\n    '''Body\n    docstring'''  # trailing note\n    tbl_back = [0] * m\n    for j in range(m):\n        tbl_back[j] = j + 2\n    return tbl_back\n";
    let literal_sweep = "def solve(n):\n    back = [0] * n\n    for i in range(n):\n        back[i] = i + 3\n    return back\n";
    assert_eq!(
        alpha_normalize_skeleton(a, "python"),
        alpha_normalize_skeleton(renamed, "python")
    );
    assert_eq!(
        alpha_normalize_skeleton(a, "python"),
        alpha_normalize_skeleton(with_docs, "python")
    );
    assert_ne!(
        alpha_normalize_skeleton(a, "python"),
        alpha_normalize_skeleton(literal_sweep, "python")
    );
    // Value strings, dict entries, lambdas, method receivers, and line continuations stay verbatim.
    let val_a = "def f(x):\n    d = {\"k\": \"v1\"}\n    g = lambda y: \"a\"\n    \"lead\".strip()\n    s = \"p\" \\\n\"q\"\n    return \"alpha\"\n";
    let val_b = "def f(x):\n    d = {\"k\": \"v2\"}\n    g = lambda y: \"b\"\n    \"tail\".strip()\n    s = \"p\" \\\n\"r\"\n    return \"beta\"\n";
    assert_ne!(
        alpha_normalize_skeleton(val_a, "python"),
        alpha_normalize_skeleton(val_b, "python")
    );
    assert!(alpha_normalize_skeleton(val_a, "python").contains("\"v1\""));
    assert!(alpha_normalize_skeleton(val_a, "python").contains("\"a\""));
    assert!(alpha_normalize_skeleton(val_a, "python").contains("\"lead\""));
    assert!(alpha_normalize_skeleton(val_a, "python").contains("\"q\""));
    assert!(alpha_normalize_skeleton(val_a, "python").contains("\"alpha\""));
}

#[tokio::test]
async fn pregate_rejects_alpha_docstring_clone_even_when_minhash_passes() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-pregate-alpha-doc-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempDirGuard(dir.clone());
    let cfg = crate::config::EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir,
        ..crate::config::EvolutionConfig::default()
    };
    let mut gov = crate::governor::Governor::init_run(cfg)
        .await
        .expect("init_run");

    let seed_code = "def solve(n):\n    acc = 0\n    for i in range(n):\n        acc += i * 2\n    return acc\n";
    let mk_prop = |code: &str, op: VariationOpKind, parent_id: Option<CandidateId>| Proposal {
        id: CandidateId::new(),
        parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: op,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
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
    };
    let mk_rep = |cid: CandidateId, score: f64| crate::model::EvalReport {
        candidate_id: cid,
        status: crate::model::EvalStatus::Passed,
        tier: crate::model::EvalTier::Full,
        primary_score: Some(score),
        measurements: crate::model::MeasurementTensor {
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
            runtime_ms: Some(5.0),
            ..crate::model::MeasurementTensor::default()
        },
        evidence: crate::model::EvalEvidence::default(),
        integrity: crate::model::IntegrityChecks::default(),
        duration_ms: 5,
        evaluated_at: Utc::now(),
        error_message: None,
    };
    let seed = mk_prop(seed_code, VariationOpKind::Seed, None);
    let seed_out = gov
        .evaluate_and_commit(seed.clone(), Some(mk_rep(seed.id, 1.0)))
        .await
        .expect("commit seed");
    // Commit a distinct champion so `seed` is neither parent nor champion in the next check.
    let champ_code = "def solve(n):\n    return n * (n - 1)\n";
    let champ = mk_prop(
        champ_code,
        VariationOpKind::FullRewrite,
        Some(seed_out.candidate_id),
    );
    let champ_out = gov
        .evaluate_and_commit(champ.clone(), Some(mk_rep(champ.id, 2.0)))
        .await
        .expect("commit champ");

    // Rename every identifier and inject a massive docstring so raw MinHash treats it as novel.
    let pad_doc: String = (0..80)
        .map(|k| format!("narrative padding clause number {k} describing unrelated words"))
        .collect::<Vec<_>>()
        .join("\n");
    let clone_code = format!(
        "\"\"\"\n{pad_doc}\n\"\"\"\ndef compute(limit):\n    \"\"\"inner summary\"\"\"\n    total = 0\n    for idx in range(limit):\n        total += idx * 2\n    return total\n"
    );
    assert!(
        gov.novelty_index
            .check(&clone_code, VariationOpKind::FullRewrite)
            .is_novel,
        "expected large docstring to make raw MinHash report novel"
    );
    let clone_prop = mk_prop(
        &clone_code,
        VariationOpKind::FullRewrite,
        Some(champ_out.candidate_id),
    );
    // Under default soft_novelty_gate = true, emits a structured Warning instead of HardReject.
    let soft_report = gov.pre_gate_report(&clone_prop, gov.archive.get(champ_out.candidate_id));
    assert!(
        matches!(soft_report.verdict, crate::model::PreGateVerdict::Warn { ref warnings } if warnings.iter().any(|w| w.contains("alpha-renamed/comment/docstring clone"))),
        "expected soft alpha-skeleton warning by default, got {soft_report:?}"
    );
    // Under soft_novelty_gate = false, hard-rejects the alpha-renamed clone.
    gov.config.database.soft_novelty_gate = false;
    let verdict = gov.run_pre_gate(&clone_prop, gov.archive.get(champ_out.candidate_id));
    assert!(
        matches!(verdict, crate::model::PreGateVerdict::Reject { ref reasons } if reasons.iter().any(|r| r.contains("alpha-renamed/comment/docstring clone"))),
        "expected alpha-skeleton rejection against archived seed when soft_novelty_gate=false, got {verdict:?}"
    );

    // Changing a value string keeps the candidate distinct.
    let val_seed = mk_prop(
        "def label(x):\n    if x > 0:\n        return \"positive_label\"\n    return \"negative_label\"\n",
        VariationOpKind::FullRewrite,
        Some(champ_out.candidate_id),
    );
    let val_out = gov
        .evaluate_and_commit(val_seed.clone(), Some(mk_rep(val_seed.id, 1.5)))
        .await
        .expect("commit val seed");
    let val_changed = mk_prop(
        "def label(x):\n    if x > 0:\n        return \"plus_label\"\n    return \"minus_label\"\n",
        VariationOpKind::FullRewrite,
        Some(val_out.candidate_id),
    );
    let val_verdict = gov.run_pre_gate(&val_changed, gov.archive.get(val_out.candidate_id));
    assert!(
        matches!(val_verdict, crate::model::PreGateVerdict::Pass),
        "expected value string change to pass alpha gate, got {val_verdict:?}"
    );
}

#[tokio::test]
async fn tpe_trial_cannot_bypass_manifest_syntax_or_exact_duplicate() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-tpe-no-bypass-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = crate::config::EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir,
        ..crate::config::EvolutionConfig::default()
    };
    cfg.metrology.enforce_change_manifest = true;
    cfg.metrology.enforce_bytecode_quotas = true;
    let mut gov = crate::governor::Governor::init_run(cfg)
        .await
        .expect("init_run");

    let seed_code = "def solve(x):\n    return x + 1\n";
    let seed = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Seed,
        proposed_code: seed_code.to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("solve.py".to_owned()),
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let seed_rep = crate::model::EvalReport {
        candidate_id: seed.id,
        status: crate::model::EvalStatus::Passed,
        tier: crate::model::EvalTier::Full,
        primary_score: Some(1.0),
        measurements: crate::model::MeasurementTensor {
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), 1.0)]),
            ..crate::model::MeasurementTensor::default()
        },
        evidence: crate::model::EvalEvidence::default(),
        integrity: crate::model::IntegrityChecks::default(),
        duration_ms: 1,
        evaluated_at: Utc::now(),
        error_message: None,
    };
    let sc = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");

    let mut tpe_dup = Proposal {
        id: CandidateId::new(),
        parent_id: Some(sc.candidate_id),
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::TpeSample,
        proposed_code: seed_code.to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("solve.py".to_owned()),
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: Some(7),
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let dup_rep = gov.pre_gate_report(&tpe_dup, gov.archive.get(sc.candidate_id));
    assert!(!dup_rep.passed());
    let hard_joined = dup_rep.hard_rejections().join(" | ");
    assert!(
        hard_joined.contains("missing change_manifest"),
        "TPE trial must not bypass change_manifest: {hard_joined}"
    );
    assert!(
        hard_joined.contains("exact SHA-256 duplicate"),
        "TPE trial must not bypass exact duplicate check: {hard_joined}"
    );

    tpe_dup.proposed_code = "def solve(x):\n    return (x + 2\n".to_owned();
    let syntax_audit = crate::governor::BytecodeAuditReport {
        python_version: "3.13.0".to_owned(),
        syntax_error: Some("solve.py:2:18: invalid syntax".to_owned()),
        total_source_bytes: 32,
        total_ast_nodes: 0,
        functions: Vec::new(),
        raw_split_sites: Vec::new(),
        audit_elapsed_ms: 0.0,
        skipped: false,
        skip_reason: None,
    };
    let syn_rep = gov.pre_gate_report_with_audit(
        &tpe_dup,
        gov.archive.get(sc.candidate_id),
        Some(&syntax_audit),
    );
    assert!(
        syn_rep
            .hard_rejections()
            .iter()
            .any(|r| r.contains("invalid syntax")),
        "TPE trial must not bypass syntax check: {syn_rep:?}"
    );
}

#[tokio::test]
async fn unevaluated_pending_seed_never_blocks_exact_sha_after_reopen() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-uneval-seed-reopen-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let _guard = TempDirGuard(dir.clone());
    let cfg = crate::config::EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..crate::config::EvolutionConfig::default()
    };
    let mut gov = crate::governor::Governor::init_run(cfg)
        .await
        .expect("init_run");
    let run_id = gov.run_id.clone();

    let seed_code = "pub fn solve(x: i64) -> i64 { x + 1 }\n";
    let seed = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Seed,
        proposed_code: seed_code.to_owned(),
        diff_patch: None,
        rationale: Some("unevaluated seed".to_owned()),
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("src/lib.rs".to_owned()),
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let seed_rep = crate::model::EvalReport {
        candidate_id: seed.id,
        status: crate::model::EvalStatus::Pending,
        tier: crate::model::EvalTier::Full,
        primary_score: None,
        measurements: crate::model::MeasurementTensor::default(),
        evidence: crate::model::EvalEvidence::default(),
        integrity: crate::model::IntegrityChecks::default(),
        duration_ms: 0,
        evaluated_at: chrono::Utc::now(),
        error_message: None,
    };
    let _ = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("commit unevaluated seed");

    let reopened = crate::governor::Governor::open_run(&dir, run_id)
        .await
        .expect("reopen");
    assert!(reopened.recent_failures.is_empty());
    let candidate = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Diff,
        proposed_code: seed_code.to_owned(),
        diff_patch: None,
        rationale: Some("eval unmodified seed".to_owned()),
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("src/lib.rs".to_owned()),
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let pre = reopened.pre_gate_report(&candidate, None);
    assert!(
        pre.passed(),
        "unevaluated pending seed must never block exact-SHA evaluation after reopen: {pre:?}"
    );
}

#[tokio::test]
async fn disable_novelty_gate_skips_exact_sha_duplicate_rejection() {
    let dir = std::env::temp_dir().join(format!(
        "evolve-disable-novelty-exact-{}",
        uuid::Uuid::now_v7().simple()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = crate::config::EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir,
        ..crate::config::EvolutionConfig::default()
    };
    cfg.database.disable_novelty_gate = true;
    cfg.database.soft_novelty_gate = false;
    let mut gov = crate::governor::Governor::init_run(cfg)
        .await
        .expect("init_run");

    let seed_code = "pub fn solve(x: i64) -> i64 { x * 2 }\n";
    let seed = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Seed,
        proposed_code: seed_code.to_owned(),
        diff_patch: None,
        rationale: Some("seed".to_owned()),
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("src/lib.rs".to_owned()),
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let seed_rep = crate::model::EvalReport {
        candidate_id: seed.id,
        status: crate::model::EvalStatus::Passed,
        tier: crate::model::EvalTier::Full,
        primary_score: Some(1.0),
        measurements: crate::model::MeasurementTensor::default(),
        evidence: crate::model::EvalEvidence::default(),
        integrity: crate::model::IntegrityChecks::default(),
        duration_ms: 1,
        evaluated_at: chrono::Utc::now(),
        error_message: None,
    };
    let sc = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("commit seed");
    let dup = Proposal {
        id: CandidateId::new(),
        parent_id: Some(sc.candidate_id),
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Diff,
        proposed_code: seed_code.to_owned(),
        diff_patch: None,
        rationale: Some("explicit re-eval".to_owned()),
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("src/lib.rs".to_owned()),
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    let pre = gov.pre_gate_report(&dup, gov.archive.get(sc.candidate_id));
    assert!(
        pre.passed(),
        "disable_novelty_gate=true must skip exact SHA-256 duplicate rejection: {pre:?}"
    );
}
