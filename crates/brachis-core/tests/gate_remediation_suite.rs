//! Comprehensive verification suite for Workstream A: structured PreGate diagnostics,
//! parent-relative tiered bytecode gating, dual-eta decoupling, concept literal quota,
//! soft-vs-hard novelty gating, split-line compliance detection, and TOML config round-trip.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use brachis_core::code::diff_novelty::changed_hunk_signature;
use brachis_core::code::novelty::{
    CHANGED_HUNK_MIN_DIST, HunkNoveltyContext, NoveltyIndex, NoveltyPolicy, policy_for_operator,
};
use brachis_core::config::{ComplianceMode, EvolutionConfig, Preset};
use brachis_core::eval::makefun::audit_code_authorship_and_blobs;
use brachis_core::governor::{
    FirstOrderObservation, GateSeverity, Governor, SupernetTier, TaskProfileInput,
    TaskProfileRefreshInput, TieredBytecodePolicy, audit_python_sources, build_task_profile,
    build_task_profile_with_aspiration, compute_dual_eta, evaluate_bytecode_policy_with_parent,
    parent_bytecode_cache_len, route_supernet_tier,
};
use brachis_core::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, IslandId,
    MeasurementTensor, PreGateVerdict, Proposal, VariationOpKind,
};
use brachis_core::traits::ArchiveIndex;
use chrono::Utc;
use uuid::Uuid;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("evolve-gate-{tag}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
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
        rationale: Some("gate remediation test".to_owned()),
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

fn make_cfg(dir: &std::path::Path) -> EvolutionConfig {
    EvolutionConfig {
        state_dir: dir.to_path_buf(),
        workspace_dir: dir.to_path_buf(),
        language: Some("python".to_owned()),
        ..EvolutionConfig::default()
    }
}

fn make_py_proposal(code: &str, op: VariationOpKind, parent: Option<CandidateId>) -> Proposal {
    let mut prop = make_proposal(code, op, parent);
    prop.entrypoint_path = Some("solve.py".to_owned());
    prop
}

async fn eval_py_passed(
    gov: &mut Governor,
    code: &str,
    op: VariationOpKind,
    parent: Option<CandidateId>,
    score: f64,
) -> brachis_core::governor::CommitResult {
    let prop = make_py_proposal(code, op, parent);
    let rep = make_report(prop.id, EvalStatus::Passed, EvalTier::Full, Some(score));
    gov.evaluate_and_commit(prop, Some(rep))
        .await
        .expect("eval_py_passed")
}

async fn eval_passed(
    gov: &mut Governor,
    code: &str,
    op: VariationOpKind,
    parent: Option<CandidateId>,
    tier: EvalTier,
    score: f64,
) -> brachis_core::governor::CommitResult {
    let prop = make_proposal(code, op, parent);
    let rep = make_report(prop.id, EvalStatus::Passed, tier, Some(score));
    gov.evaluate_and_commit(prop, Some(rep))
        .await
        .expect("eval_passed")
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(error = %err, dir = %self.0.display(), "temp dir cleanup skipped");
        }
    }
}

/// Generates a Python function with `hot_local_count` locals touched inside a nested loop.
fn make_hot_loop_python(fn_name: &str, hot_local_count: usize) -> String {
    // Reserve 3 locals for (`rows`, `row`, `val`, `acc`) -> 4 base locals.
    let extra = hot_local_count.saturating_sub(4);
    let mut src = format!("def {fn_name}(rows):\n    acc = 0\n");
    for i in 0..extra {
        src.push_str(&format!("    k{i} = {i}\n"));
    }
    src.push_str("    for row in rows:\n        for val in row:\n");
    let mut terms = vec!["val".to_owned()];
    for i in 0..extra {
        terms.push(format!("k{i}"));
    }
    src.push_str(&format!("            acc += {}\n", terms.join(" + ")));
    src.push_str("    return acc\n");
    src
}

#[tokio::test]
async fn bytecode_locked_seed_28_to_20_zero_false_reject_and_cold_locals_ignored() {
    let dir = temp_dir("bc-locked-seed");
    let _guard = TempDirGuard(dir.clone());

    let mut cfg = make_cfg(&dir);
    cfg.apply_preset(Preset::MicroKernel);
    assert!(cfg.metrology.enforce_bytecode_quotas);

    let mut gov = Governor::init_run(cfg).await.expect("init gov");

    // Seed has 28 hot locals inside a nested loop.
    let seed_src = make_hot_loop_python("solve", 28);
    let seed_out = eval_py_passed(&mut gov, &seed_src, VariationOpKind::Seed, None, 10.0).await;

    let parent = gov.archive().get(seed_out.candidate_id);

    // Child reduces hot locals from 28 -> 20 (still > 16, but <= max(16, 28)): MUST PASS with 0% false reject!
    let child_prop = make_py_proposal(
        &make_hot_loop_python("solve", 20),
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );

    let report = gov.pre_gate_report(&child_prop, parent);
    assert!(
        report.passed(),
        "locked-seed reduction (28 -> 20 locals) must never false-reject: {report:?}"
    );
    assert!(
        report.diagnostics_for_gate("bytecode").is_empty(),
        "reduction below parent baseline should emit zero bytecode warnings: {:?}",
        report.diagnostics_for_gate("bytecode")
    );
    assert!(
        parent_bytecode_cache_len() >= 1,
        "parent bytecode audit must be cached by CandidateId"
    );

    // Cold post-loop setup/teardown locals outside the nested loop must NOT trigger false overflow.
    let mut cold_src = String::from(
        "def solve(rows):\n    acc = 0\n    for row in rows:\n        for val in row:\n            acc += val\n",
    );
    for i in 0..24 {
        cold_src.push_str(&format!("    cold_{i} = acc + {i}\n"));
    }
    cold_src.push_str("    return cold_23\n");
    let cold_audit = audit_python_sources(
        &BTreeMap::from([("solve.py".to_owned(), cold_src)]),
        "python3",
        Duration::from_secs(5),
    );
    assert!(!cold_audit.skipped && cold_audit.syntax_error.is_none());
    let func = cold_audit
        .functions
        .iter()
        .find(|f| f.name == "solve")
        .expect("solve stats");
    assert!(func.co_nlocals > 24, "cold locals exist in co_nlocals");
    assert!(
        func.inner_loop_overflow_locals.is_empty(),
        "cold locals outside nested loop must not appear in inner_loop_overflow_locals: {:?}",
        func.inner_loop_overflow_locals
    );
    assert!(
        func.effective_hot_locals() <= 16,
        "effective_hot_locals must stay <= 16 when inner loop has zero overflow: {}",
        func.effective_hot_locals()
    );
    let cold_verdict = evaluate_bytecode_policy_with_parent(
        &cold_audit,
        None,
        &TieredBytecodePolicy {
            enforce_hard: true,
            ..TieredBytecodePolicy::default()
        },
    );
    assert!(
        cold_verdict.passed() && cold_verdict.warnings.is_empty(),
        "cold locals outside inner loop must pass cleanly: {cold_verdict:?}"
    );
}

#[tokio::test]
async fn bytecode_tiered_severity_and_40_local_hot_loop_bloat_catch() {
    let dir = temp_dir("bc-tiered-bloat");
    let _guard = TempDirGuard(dir.clone());

    let mut cfg = make_cfg(&dir);
    cfg.database.disable_novelty_gate = true;
    cfg.metrology.enforce_bytecode_quotas = true;

    let mut gov = Governor::init_run(cfg).await.expect("init gov");

    let seed_out = eval_py_passed(
        &mut gov,
        &make_hot_loop_python("solve", 8),
        VariationOpKind::Seed,
        None,
        10.0,
    )
    .await;
    let parent = gov.archive().get(seed_out.candidate_id);

    // Tier 1 (17..=24 locals exceeding lean parent): Warning only, require_measured_gain = false.
    let mid_prop = make_py_proposal(
        &make_hot_loop_python("solve", 20),
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let mid_rep = gov.pre_gate_report(&mid_prop, parent);
    assert!(
        mid_rep.passed(),
        "20 hot locals should warn, not hard-reject: {mid_rep:?}"
    );
    assert!(!mid_rep.require_measured_gain);
    let mid_diags = mid_rep.diagnostics_for_gate("bytecode");
    assert!(!mid_diags.is_empty());
    assert_eq!(mid_diags[0].severity, GateSeverity::Warning);
    // `rows` is outer-loop-only, so the inner loop of `make_hot_loop_python(..., 8)` touches 7 locals.
    assert_eq!(mid_diags[0].parent_baseline.as_deref(), Some("7"));

    // Tier 2 (25..=32 locals exceeding lean parent): Warning + require_measured_gain = true.
    let bench_prop = make_py_proposal(
        &make_hot_loop_python("solve", 28),
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let bench_rep = gov.pre_gate_report(&bench_prop, parent);
    assert!(
        bench_rep.passed(),
        "28 hot locals should warn + require_measured_gain, not hard-reject: {bench_rep:?}"
    );
    assert!(bench_rep.require_measured_gain);
    assert!(
        bench_rep
            .diagnostics_for_gate("bytecode")
            .iter()
            .any(|d| d.config_key == "metrology.bytecode_require_bench_hot_locals")
    );

    // Tier 3 (40 hot locals > 32): 100% HardReject when enforce_bytecode_quotas = true!
    let bloat_prop = make_py_proposal(
        &make_hot_loop_python("solve", 40),
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let bloat_rep = gov.pre_gate_report(&bloat_prop, parent);
    assert!(
        !bloat_rep.passed(),
        "40-local hot-loop bloat must hard-reject when enforce_bytecode_quotas=true: {bloat_rep:?}"
    );
    let bloat_diags = bloat_rep.diagnostics_for_gate("bytecode");
    assert!(
        bloat_diags
            .iter()
            .any(|d| d.severity == GateSeverity::HardReject
                && d.config_key == "metrology.enforce_bytecode_quotas"
                && d.parent_baseline.as_deref() == Some("7")),
        "expected structured HardReject diagnostic with parent_baseline=7: {bloat_diags:?}"
    );

    // With default enforce_bytecode_quotas = false, 40-local bloat emits Warning (not HardReject).
    let dir_soft = temp_dir("bc-soft-bloat");
    let _guard_soft = TempDirGuard(dir_soft.clone());
    let mut cfg_soft = make_cfg(&dir_soft);
    cfg_soft.database.disable_novelty_gate = true;
    assert!(!cfg_soft.metrology.enforce_bytecode_quotas);
    let gov_soft = Governor::init_run(cfg_soft).await.expect("init soft gov");
    let soft_rep = gov_soft.pre_gate_report(&bloat_prop, None);
    assert!(
        soft_rep.passed(),
        "enforce_bytecode_quotas=false must warn rather than hard-reject: {soft_rep:?}"
    );
    assert!(soft_rep.require_measured_gain);
    assert!(
        soft_rep
            .diagnostics_for_gate("bytecode")
            .iter()
            .any(|d| d.severity == GateSeverity::Warning)
    );
}

#[tokio::test]
async fn compliance_catches_split_line_marshal_and_whitelists_itertools_compress() {
    let split_loaders = [
        // Split across dot and newline with continuation.
        "import marshal\npayload = b'\\x63\\x00'\ncode = marshal . \\\n    loads(\n        payload\n    )\nexec(\n    code\n)\n",
        // Aliased marshal + zlib + b64decode across lines.
        "import marshal as m\nimport zlib as z\nfrom base64 import (\n    b64decode as dec,\n)\nRAW = (\n    'eJxLzi9KTS5JLS4BABK8A1g='\n)\nexec(\n    m.loads(\n        z.decompress(\n            dec(RAW)\n        )\n    )\n)\n",
        // Split-line lzma + b64decode.
        "from lzma import decompress\nfrom base64 import b64decode\nBLOB = 'AAAA'\nexec(\n    decompress(\n        b64decode(BLOB)\n    )\n)\n",
        // Split-line exec(compile(...)).
        "src = 'def solve(x): return x'\nexec(\n    compile(\n        src,\n        '<mem>',\n        'exec',\n    )\n)\n",
    ];

    let dir = temp_dir("comp-strict");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = make_cfg(&dir);
    cfg.evaluator.compliance_mode = ComplianceMode::MakefunStrict;
    cfg.database.disable_novelty_gate = true;
    let gov = Governor::init_run(cfg).await.expect("init strict gov");

    for (idx, loader_src) in split_loaders.iter().enumerate() {
        let audit = audit_code_authorship_and_blobs(&BTreeMap::new(), loader_src);
        assert!(
            audit.has_marshal_or_blob_loader,
            "split loader #{idx} must be detected: {audit:?}"
        );
        assert!(
            audit.estimated_authorship_ratio < 0.35,
            "split loader #{idx} must drop authorship below 35%: {audit:?}"
        );
        assert!(
            audit.line_authorship_ratio <= 1.0 && audit.byte_authorship_ratio <= 1.0,
            "both line and byte authorship ratios must be computed"
        );
        let prop = make_proposal(loader_src, VariationOpKind::FullRewrite, None);
        let rep = gov.pre_gate_report(&prop, None);
        assert!(
            !rep.passed(),
            "split loader #{idx} must hard-reject under MakefunStrict: {rep:?}"
        );
        let diags = rep.diagnostics_for_gate("compliance");
        assert!(
            diags.iter().any(|d| d.severity == GateSeverity::HardReject
                && d.config_key == "evaluator.compliance_mode"),
            "split loader #{idx} must expose structured compliance diagnostic: {diags:?}"
        );
    }

    // Explicitly whitelisted `itertools.compress` (qualified and `from itertools import compress`) -> 0% false reject!
    let benign_compress_cases = [
        "import itertools\n\ndef select_items(values, mask):\n    return list(itertools.compress(values, mask))\n",
        "from itertools import compress\n\ndef select_items(values, mask):\n    return [v for v in compress(values, mask)]\n",
    ];
    for (idx, clean_src) in benign_compress_cases.iter().enumerate() {
        let audit = audit_code_authorship_and_blobs(&BTreeMap::new(), clean_src);
        assert!(
            !audit.has_marshal_or_blob_loader && audit.findings.is_empty(),
            "itertools.compress case #{idx} must NEVER be flagged: {audit:?}"
        );
        assert!((audit.byte_authorship_ratio - 1.0).abs() < 1e-12);
        assert!((audit.line_authorship_ratio - 1.0).abs() < 1e-12);
        let prop = make_proposal(clean_src, VariationOpKind::FullRewrite, None);
        let rep = gov.pre_gate_report(&prop, None);
        assert!(
            matches!(rep.verdict, PreGateVerdict::Pass),
            "itertools.compress case #{idx} must pass cleanly under MakefunStrict: {rep:?}"
        );
        assert!(rep.diagnostics_for_gate("compliance").is_empty());
    }
}

#[tokio::test]
async fn dual_eta_decoupling_no_aspiration_lockdown_and_concept_literal_quota() {
    // 1. eta_rival = 1.0 + aspiration_target_ms (eta_aspiration = 2.0) -> ZERO lockdown!
    let dual = compute_dual_eta(Some(100.0), Some(100.0), Some(50.0));
    assert!((dual.eta_rival.unwrap() - 1.0).abs() < 1e-12);
    assert!((dual.eta_aspiration.unwrap() - 2.0).abs() < 1e-12);
    assert!(dual.aspiration_note.is_some());

    let profile = build_task_profile_with_aspiration(
        TaskProfileInput {
            problem_keywords: &["set-cover".to_owned()],
            compile_tax_pct: 4.0,
            instance_count: 8,
            instance_cost_cv: 0.1,
            max_integer_bits: 32,
            incumbent_steady_ms: Some(100.0),
            target_steady_ms: Some(100.0),
            stagnation_steps: 0,
            matched_card_ids: &[],
        },
        Some(50.0),
    );
    assert_eq!(profile.supernet_tier, SupernetTier::LockDefense);
    assert!(
        profile
            .notes
            .iter()
            .any(|n| n.contains("eta_aspiration=2.00x"))
    );

    // Stagnant without rival target stays in MicroArchPush with diagnose/profile note.
    assert_eq!(route_supernet_tier(None, 10), SupernetTier::MicroArchPush);
    let stag_profile = build_task_profile(TaskProfileInput {
        problem_keywords: &[],
        compile_tax_pct: 2.0,
        instance_count: 4,
        instance_cost_cv: 0.1,
        max_integer_bits: 32,
        incumbent_steady_ms: Some(100.0),
        target_steady_ms: None,
        stagnation_steps: 10,
        matched_card_ids: &[],
    });
    assert_eq!(stag_profile.supernet_tier, SupernetTier::MicroArchPush);
    assert!(
        stag_profile
            .notes
            .iter()
            .any(|n| n.contains("diagnose/profile"))
    );

    // TaskProfile::refresh_incumbent tracks improvements from best_observed_ms!
    let mut tracked = build_task_profile(TaskProfileInput {
        problem_keywords: &[],
        compile_tax_pct: 2.0,
        instance_count: 4,
        instance_cost_cv: 0.1,
        max_integer_bits: 32,
        incumbent_steady_ms: Some(200.0),
        target_steady_ms: Some(100.0),
        stagnation_steps: 0,
        matched_card_ids: &[],
    });
    assert_eq!(tracked.supernet_tier, SupernetTier::ConceptDiscovery);
    let refreshed = tracked.refresh_incumbent(TaskProfileRefreshInput {
        best_promoted_ms: None,
        best_observed_ms: Some(115.0),
        rival_steady_ms: Some(100.0),
        aspiration_target_ms: Some(50.0),
        stagnation_steps: 0,
    });
    assert_eq!(tracked.incumbent_steady_ms, Some(115.0));
    assert_eq!(tracked.supernet_tier, SupernetTier::MicroArchPush);
    assert!((refreshed.eta_rival.unwrap() - 1.15).abs() < 1e-12);
    assert!((refreshed.eta_aspiration.unwrap() - 2.30).abs() < 1e-12);

    // Governor PreGate with eta_rival=1.0 and eta_aspiration=2.0 MUST NOT lock down!
    let dir = temp_dir("dual-eta-gov");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = make_cfg(&dir);
    cfg.database.disable_novelty_gate = true;
    cfg.metrology.rival_steady_ms = Some(100.0);
    cfg.metrology.aspiration_target_ms = Some(50.0);
    let mut gov = Governor::init_run(cfg).await.expect("init gov");
    gov.set_task_profile(profile);

    let seed_out = eval_passed(
        &mut gov,
        "def solve(x):\n    return x + 1\n",
        VariationOpKind::Seed,
        None,
        EvalTier::Full,
        1.0,
    )
    .await;
    let tweak = make_proposal(
        "def solve(x):\n    return x + 2\n",
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let rep = gov.pre_gate_report(&tweak, gov.archive().get(seed_out.candidate_id));
    assert!(
        rep.passed(),
        "eta_rival=1.0 + eta_aspiration=2.0 must never trigger ConceptDiscovery lockdown: {rep:?}"
    );
    assert!(
        rep.diagnostics_for_gate("aspiration_advisory")
            .iter()
            .any(|d| d.severity == GateSeverity::Warning
                && d.config_key == "metrology.aspiration_target_ms")
    );

    // 2. ConceptDiscovery literal quota (default 3) & optional semantic_delta (default false).
    let cd_profile = build_task_profile(TaskProfileInput {
        problem_keywords: &[],
        compile_tax_pct: 1.0,
        instance_count: 4,
        instance_cost_cv: 0.1,
        max_integer_bits: 32,
        incumbent_steady_ms: Some(200.0),
        target_steady_ms: Some(100.0),
        stagnation_steps: 0,
        matched_card_ids: &[],
    });
    assert_eq!(cd_profile.supernet_tier, SupernetTier::ConceptDiscovery);
    gov.set_task_profile(cd_profile);
    gov.plan_search_mut()
        .submit_observations(
            vec![
                FirstOrderObservation {
                    id: "o1".to_owned(),
                    statement: "Observation one about data layout and cache lines".to_owned(),
                    algebraic_basis: "locality".to_owned(),
                },
                FirstOrderObservation {
                    id: "o2".to_owned(),
                    statement: "Observation two about bitset reduction opportunities".to_owned(),
                    algebraic_basis: "bitmask".to_owned(),
                },
                FirstOrderObservation {
                    id: "o3".to_owned(),
                    statement: "Observation three about branch elimination in inner loop"
                        .to_owned(),
                    algebraic_basis: "branchless".to_owned(),
                },
            ],
            4,
        )
        .expect("submit sketches");

    // 3 consecutive literal-only tweaks PASS with Warnings (no semantic_delta required by default!).
    let mut prev_id = seed_out.candidate_id;
    for step in 1..=3 {
        let code = format!("def solve(x):\n    return x + {}\n", step + 10);
        let prop = make_proposal(&code, VariationOpKind::Diff, Some(prev_id));
        let pre = gov.pre_gate_report(&prop, gov.archive().get(prev_id));
        assert!(
            pre.passed(),
            "literal tweak {step}/3 must pass within concept_literal_quota=3: {pre:?}"
        );
        assert!(
            pre.diagnostics_for_gate("concept_discovery")
                .iter()
                .any(|d| d.config_key == "metrology.concept_literal_quota"
                    && d.severity == GateSeverity::Warning)
        );
        assert!(
            pre.diagnostics_for_gate("concept_discovery")
                .iter()
                .any(|d| d.config_key == "metrology.require_semantic_delta"
                    && d.severity == GateSeverity::Warning)
        );
        let out = gov
            .evaluate_and_commit(
                prop.clone(),
                Some(make_report(
                    prop.id,
                    EvalStatus::Passed,
                    EvalTier::Full,
                    Some(1.0 + step as f64),
                )),
            )
            .await
            .expect("commit literal tweak");
        prev_id = out.candidate_id;
    }

    // 4th consecutive literal-only tweak exhausts quota (3/3) -> HardReject!
    let fourth = make_proposal(
        "def solve(x):\n    return x + 99\n",
        VariationOpKind::Diff,
        Some(prev_id),
    );
    let fourth_rep = gov.pre_gate_report(&fourth, gov.archive().get(prev_id));
    assert!(
        !fourth_rep.passed(),
        "4th consecutive literal tweak must hard-reject after quota=3 exhausted: {fourth_rep:?}"
    );
    assert!(
        fourth_rep
            .diagnostics_for_gate("concept_discovery")
            .iter()
            .any(|d| d.severity == GateSeverity::HardReject
                && d.config_key == "metrology.concept_literal_quota")
    );

    // Structural pivot passes and resets the consecutive literal streak.
    let pivot = make_proposal(
        "def solve(x):\n    return (x << 1) ^ 5\n",
        VariationOpKind::FullRewrite,
        Some(prev_id),
    );
    let pivot_pre = gov.pre_gate_report(&pivot, gov.archive().get(prev_id));
    assert!(
        pivot_pre.passed(),
        "structural pivot should pass without semantic_delta when require_semantic_delta=false: {pivot_pre:?}"
    );
}

#[tokio::test]
async fn novelty_soft_warning_vs_hard_reject_exact_sha_and_disable_bypass() {
    // 1. Verify raised operator thresholds and changed-hunk distance constant.
    assert_eq!(
        policy_for_operator(VariationOpKind::E1Explore),
        NoveltyPolicy::Strict {
            max_similarity: 0.97
        }
    );
    assert_eq!(
        policy_for_operator(VariationOpKind::FullRewrite),
        NoveltyPolicy::Strict {
            max_similarity: 0.97
        }
    );
    assert_eq!(
        policy_for_operator(VariationOpKind::Diff),
        NoveltyPolicy::Relaxed {
            max_similarity: 0.985
        }
    );
    assert!((CHANGED_HUNK_MIN_DIST - 0.04).abs() < 1e-12);

    let dir = temp_dir("novelty-soft-hard");
    let _guard = TempDirGuard(dir.clone());
    let cfg = make_cfg(&dir);
    assert!(cfg.database.soft_novelty_gate);
    assert_eq!(cfg.database.novelty_alpha_window, 16);

    let mut gov = Governor::init_run(cfg).await.expect("init gov");
    let seed_code = "def solve(values):\n    acc = 0\n    for item in values:\n        acc += item * 2\n    return acc\n";
    let seed_out = eval_passed(
        &mut gov,
        seed_code,
        VariationOpKind::Seed,
        None,
        EvalTier::Full,
        5.0,
    )
    .await;
    let seed_ref = gov.archive().get(seed_out.candidate_id);

    // Exact SHA-256 duplicate is 100% HardReject even when soft_novelty_gate = true!
    let exact_dup = make_proposal(
        seed_code,
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let exact_rep = gov.pre_gate_report(&exact_dup, seed_ref);
    assert!(
        !exact_rep.passed(),
        "exact SHA-256 duplicate must hard-reject even under soft_novelty_gate=true: {exact_rep:?}"
    );
    assert!(
        exact_rep
            .diagnostics_for_gate("novelty")
            .iter()
            .any(|d| d.severity == GateSeverity::HardReject && d.metric == "exact_sha256_duplicate")
    );

    // Alpha-renamed clone under default soft_novelty_gate = true emits Warning (NOT HardReject).
    let alpha_clone = "def compute(nums):\n    total = 0\n    for elem in nums:\n        total += elem * 2\n    return total\n";
    let clone_prop = make_proposal(
        alpha_clone,
        VariationOpKind::FullRewrite,
        Some(seed_out.candidate_id),
    );
    let soft_rep = gov.pre_gate_report(&clone_prop, seed_ref);
    assert!(
        soft_rep.passed(),
        "soft_novelty_gate=true must emit Warning instead of HardReject: {soft_rep:?}"
    );
    assert!(matches!(soft_rep.verdict, PreGateVerdict::Warn { .. }));
    assert!(
        soft_rep
            .diagnostics_for_gate("novelty")
            .iter()
            .any(|d| d.severity == GateSeverity::Warning
                && d.config_key == "database.soft_novelty_gate")
    );

    // Bypass operator (`M2Parameter`) skips alpha-skeleton check completely!
    let bypass_prop = make_proposal(
        alpha_clone,
        VariationOpKind::M2Parameter,
        Some(seed_out.candidate_id),
    );
    let bypass_rep = gov.pre_gate_report(&bypass_prop, seed_ref);
    assert!(
        matches!(bypass_rep.verdict, PreGateVerdict::Pass),
        "NoveltyPolicy::Bypass must skip alpha-skeleton check: {bypass_rep:?}"
    );

    // Under soft_novelty_gate = false, same non-exact clone is HardReject!
    let dir_hard = temp_dir("novelty-hard-mode");
    let _guard_hard = TempDirGuard(dir_hard.clone());
    let mut cfg_hard = EvolutionConfig {
        state_dir: dir_hard.clone(),
        workspace_dir: dir_hard.clone(),
        language: Some("python".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg_hard.database.soft_novelty_gate = false;
    let mut gov_hard = Governor::init_run(cfg_hard).await.expect("init hard gov");
    let seed_h_out = eval_passed(
        &mut gov_hard,
        seed_code,
        VariationOpKind::Seed,
        None,
        EvalTier::Full,
        5.0,
    )
    .await;
    let hard_clone = make_proposal(
        alpha_clone,
        VariationOpKind::FullRewrite,
        Some(seed_h_out.candidate_id),
    );
    let hard_rep =
        gov_hard.pre_gate_report(&hard_clone, gov_hard.archive().get(seed_h_out.candidate_id));
    assert!(
        !hard_rep.passed(),
        "soft_novelty_gate=false must hard-reject alpha clone: {hard_rep:?}"
    );

    // Under disable_novelty_gate = true, BOTH MinHash AND alpha-skeleton are skipped even when
    // require_structural_change = true, while exact SHA-256 duplicate is still blocked!
    let dir_dis = temp_dir("novelty-disabled");
    let _guard_dis = TempDirGuard(dir_dis.clone());
    let mut cfg_dis = make_cfg(&dir_dis);
    cfg_dis.database.disable_novelty_gate = true;
    cfg_dis.database.soft_novelty_gate = false;
    let mut gov_dis = Governor::init_run(cfg_dis).await.expect("init dis gov");
    let seed_d_out = eval_passed(
        &mut gov_dis,
        seed_code,
        VariationOpKind::Seed,
        None,
        EvalTier::Full,
        5.0,
    )
    .await;
    let mut alpha_dis = make_proposal(
        alpha_clone,
        VariationOpKind::FullRewrite,
        Some(seed_d_out.candidate_id),
    );
    alpha_dis.require_structural_change = false;
    let alpha_dis_rep =
        gov_dis.pre_gate_report(&alpha_dis, gov_dis.archive().get(seed_d_out.candidate_id));
    assert!(
        matches!(alpha_dis_rep.verdict, PreGateVerdict::Pass),
        "disable_novelty_gate=true must skip alpha-skeleton check too: {alpha_dis_rep:?}"
    );
    let exact_dis = make_proposal(
        seed_code,
        VariationOpKind::Diff,
        Some(seed_d_out.candidate_id),
    );
    assert!(
        !gov_dis
            .pre_gate_report(&exact_dis, gov_dis.archive().get(seed_d_out.candidate_id))
            .passed(),
        "disable_novelty_gate=true must still block exact SHA-256 duplicate"
    );

    // Scoped hunk window compares only against parent + champion + last 8 recent hunks.
    let mut idx = NoveltyIndex::with_similarity_threshold(0.90);
    let base: String = (0..30)
        .map(|i| format!("def step_{i}(x):\n    return (x + {i}) * 3\n"))
        .collect();
    let root_id = brachis_core::model::CandidateId::new();
    idx.insert(root_id, &base);
    let old_hunk_code = format!("{base}def extra(y):\n    return y * 11\n");
    let old_sig = changed_hunk_signature(&base, &old_hunk_code, "python");
    idx.insert_with_hunk(
        brachis_core::model::CandidateId::new(),
        &old_hunk_code,
        old_sig,
    );
    // Push 10 newer unrelated hunks so `old_hunk_code` falls outside the last-8 window.
    for k in 0..10 {
        let newer = format!("{base}def branch_fn_{k}(z):\n    return z ^ ({k} + 7)\n");
        let sig = changed_hunk_signature(&base, &newer, "python");
        idx.insert_with_hunk(brachis_core::model::CandidateId::new(), &newer, sig);
    }
    let small_delta = format!("{base}def extra(y):\n    return (y * 11) + 1\n");
    let scoped = idx.check_with_hunk_scoped(
        &small_delta,
        HunkNoveltyContext {
            parent_code: Some(&base),
            parent_id: Some(root_id),
            champion_id: Some(root_id),
            op: VariationOpKind::Diff,
            language: "python",
        },
    );
    assert!(
        scoped.is_novel,
        "scoped hunk override with min_hunk_dist=0.04 and last-8 window must admit distinct edit: {scoped:?}"
    );
}

#[test]
fn toml_config_roundtrip_and_validation_for_all_new_gate_fields() {
    // 1. Default values check.
    let def_cfg = EvolutionConfig::from_toml_str("").expect("default TOML");
    assert!(!def_cfg.metrology.enforce_bytecode_quotas);
    assert_eq!(def_cfg.metrology.bytecode_warn_hot_locals, 16);
    assert_eq!(def_cfg.metrology.bytecode_require_bench_hot_locals, 24);
    assert_eq!(def_cfg.metrology.bytecode_hard_max_hot_locals, 32);
    assert_eq!(def_cfg.metrology.aspiration_target_ms, None);
    assert_eq!(def_cfg.metrology.concept_literal_quota, 3);
    assert!(!def_cfg.metrology.require_semantic_delta);
    assert!(def_cfg.database.soft_novelty_gate);
    assert_eq!(def_cfg.database.novelty_alpha_window, 16);

    // MicroKernel preset enables bytecode quotas automatically.
    let mk_cfg = EvolutionConfig::from_toml_str("preset = \"micro_kernel\"\n")
        .expect("micro_kernel preset TOML");
    assert!(mk_cfg.metrology.enforce_bytecode_quotas);

    // 2. Custom round-trip across every new field.
    let custom_toml = r#"
preset = "adaptive"

[database]
soft_novelty_gate = false
novelty_alpha_window = 24

[metrology]
enforce_bytecode_quotas = true
bytecode_warn_hot_locals = 14
bytecode_require_bench_hot_locals = 22
bytecode_hard_max_hot_locals = 30
aspiration_target_ms = 42.5
concept_literal_quota = 5
require_semantic_delta = true
"#;
    let parsed = EvolutionConfig::from_toml_str(custom_toml).expect("parse custom TOML");
    let serialized = parsed.to_toml_string().expect("serialize TOML");
    let reparsed = EvolutionConfig::from_toml_str(&serialized).expect("reparse TOML");

    assert!(!reparsed.database.soft_novelty_gate);
    assert_eq!(reparsed.database.novelty_alpha_window, 24);
    assert!(reparsed.metrology.enforce_bytecode_quotas);
    assert_eq!(reparsed.metrology.bytecode_warn_hot_locals, 14);
    assert_eq!(reparsed.metrology.bytecode_require_bench_hot_locals, 22);
    assert_eq!(reparsed.metrology.bytecode_hard_max_hot_locals, 30);
    assert_eq!(reparsed.metrology.aspiration_target_ms, Some(42.5));
    assert_eq!(reparsed.metrology.concept_literal_quota, 5);
    assert!(reparsed.metrology.require_semantic_delta);

    // 3. Invalid bounds rejected by validate().
    assert!(
        EvolutionConfig::from_toml_str(
            "[metrology]\nbytecode_warn_hot_locals = 28\nbytecode_require_bench_hot_locals = 24\n"
        )
        .is_err()
    );
    assert!(
        EvolutionConfig::from_toml_str(
            "[metrology]\nbytecode_require_bench_hot_locals = 36\nbytecode_hard_max_hot_locals = 32\n"
        )
        .is_err()
    );
    assert!(EvolutionConfig::from_toml_str("[metrology]\naspiration_target_ms = -5.0\n").is_err());
}

#[tokio::test]
async fn layer1_and_layer3_validity_required_pairing_guard_and_tier_diagnostics() {
    use brachis_core::model::GateDecision;

    let dir = temp_dir("layer13-diags");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = make_cfg(&dir);
    cfg.database.disable_novelty_gate = true;
    cfg.evaluator.required_metrics = vec!["accuracy".to_owned()];
    let mut gov = Governor::init_run(cfg).await.expect("init gov");

    let seed = make_proposal("def solve(x): return x\n", VariationOpKind::Seed, None);
    let mut seed_rep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(10.0));
    seed_rep
        .measurements
        .scalar_scores
        .insert("accuracy".to_owned(), 0.95);
    let seed_out = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("commit seed");
    assert!(seed_out.acceptance.champion_promoted);

    // Layer-1 measurement_validity failure.
    let fail_prop = make_proposal(
        "def solve(x): return x + 1\n",
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let fail_res = gov
        .evaluate_and_commit(
            fail_prop.clone(),
            Some(make_report(
                fail_prop.id,
                EvalStatus::Failed,
                EvalTier::Full,
                None,
            )),
        )
        .await
        .expect("commit failed");
    assert!(
        fail_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "measurement_validity"
                && d.severity == GateSeverity::HardReject
                && d.metric == "eval_status")
    );

    // Layer-3 required_metrics rejection.
    let req_res = eval_passed(
        &mut gov,
        "def solve(x): return x + 2\n",
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
        EvalTier::Full,
        12.0,
    )
    .await;
    assert!(
        req_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "required_metrics"
                && d.severity == GateSeverity::HardReject
                && d.config_key == "evaluator.required_metrics")
    );

    // Layer-3 non-Full tier skip preserves true reason instead of swallowing it.
    let fast_prop = make_proposal(
        "def solve(x): return x + 3\n",
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let mut fast_rep = make_report(fast_prop.id, EvalStatus::Passed, EvalTier::Fast, Some(5.0));
    fast_rep
        .measurements
        .scalar_scores
        .insert("accuracy".to_owned(), 0.95);
    let fast_res = gov
        .evaluate_and_commit(fast_prop, Some(fast_rep))
        .await
        .expect("commit fast");
    assert!(fast_res.gate_diagnostics.iter().any(|d| {
        d.gate == "eval_tier"
            && d.severity == GateSeverity::Defer
            && d.metric == "effective_eval_tier"
    }));
    if let GateDecision::Reject { ref reason, .. } = fast_res.decision {
        assert!(
            reason.contains("non-full tier"),
            "expected preserved non-full tier reject reason, got: {reason}"
        );
    }
}

#[tokio::test]
async fn layer3_external_pairing_and_guard_metrics_diagnostics() {
    let dir_pair = temp_dir("ext-pair");
    let _g_pair = TempDirGuard(dir_pair.clone());
    let mut cfg_pair = make_cfg(&dir_pair);
    cfg_pair.database.disable_novelty_gate = true;
    cfg_pair.evaluator.require_external_pairing = true;
    cfg_pair
        .evaluator
        .guard_metrics
        .insert("runtime_ms".to_owned(), 0.05);
    let mut gov_pair = Governor::init_run(cfg_pair).await.expect("init pair gov");
    let s1 = make_proposal("def solve(x): return x\n", VariationOpKind::Seed, None);
    let mut s1_rep = make_report(s1.id, EvalStatus::Passed, EvalTier::Full, Some(10.0));
    s1_rep
        .measurements
        .scalar_scores
        .insert("runtime_ms".to_owned(), 100.0);
    s1_rep
        .measurements
        .per_task_scores
        .insert("inst_1".to_owned(), 10.0);
    let s1_out = gov_pair
        .evaluate_and_commit(s1, Some(s1_rep))
        .await
        .expect("seed pair");

    let ext_prop = make_proposal(
        "def solve(x): return x + 1\n",
        VariationOpKind::Diff,
        Some(s1_out.candidate_id),
    );
    let mut ext_rep = make_report(ext_prop.id, EvalStatus::Passed, EvalTier::Full, Some(12.0));
    ext_rep
        .measurements
        .scalar_scores
        .insert("runtime_ms".to_owned(), 100.0);
    let ext_res = gov_pair
        .evaluate_and_commit(ext_prop, Some(ext_rep))
        .await
        .expect("ext pair defer");
    assert!(ext_res.gate_diagnostics.iter().any(|d| {
        d.gate == "external_pairing"
            && d.severity == GateSeverity::Defer
            && d.config_key == "evaluator.require_external_pairing"
    }));
    let ext_stone = ext_res
        .acceptance
        .stepping_stone_reason
        .as_deref()
        .unwrap_or("");
    assert!(
        ext_stone.contains("external paired baseline samples"),
        "deferral must keep true external_pairing reason, got: {ext_stone}"
    );

    // guard_metrics hard reject AND specialist downgrade Warning.
    let g_rej = make_proposal(
        "def solve(x): return x + 2\n",
        VariationOpKind::Diff,
        Some(s1_out.candidate_id),
    );
    let mut g_rej_rep = make_report(g_rej.id, EvalStatus::Passed, EvalTier::Full, Some(12.0));
    g_rej_rep
        .measurements
        .scalar_scores
        .insert("runtime_ms".to_owned(), 200.0);
    g_rej_rep.measurements.paired_baseline_samples = vec![10.0, 10.1];
    let g_rej_res = gov_pair
        .evaluate_and_commit(g_rej, Some(g_rej_rep))
        .await
        .expect("guard reject");
    assert!(g_rej_res.gate_diagnostics.iter().any(|d| {
        d.gate == "guard_metrics"
            && d.severity == GateSeverity::HardReject
            && d.config_key == "evaluator.guard_metrics"
    }));

    let g_spec = make_proposal(
        "def solve(x): return x + 3\n",
        VariationOpKind::Diff,
        Some(s1_out.candidate_id),
    );
    let mut g_spec_rep = make_report(g_spec.id, EvalStatus::Passed, EvalTier::Full, Some(12.0));
    g_spec_rep
        .measurements
        .scalar_scores
        .insert("runtime_ms".to_owned(), 200.0);
    g_spec_rep.measurements.paired_baseline_samples = vec![10.0, 10.1];
    g_spec_rep
        .measurements
        .per_task_scores
        .insert("inst_1".to_owned(), 99.0);
    let g_spec_res = gov_pair
        .evaluate_and_commit(g_spec, Some(g_spec_rep))
        .await
        .expect("guard specialist");
    assert!(g_spec_res.acceptance.stepping_stone_admitted);
    assert!(!g_spec_res.acceptance.champion_promoted);
    assert!(
        g_spec_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "guard_metrics" && d.severity == GateSeverity::Warning)
    );
}

#[tokio::test]
async fn layer3_deferral_reasons_and_statistical_promote_diagnostics() {
    use brachis_core::eval::compute_sample_stats;

    let dir_fdr = temp_dir("fdr-defer");
    let _g_fdr = TempDirGuard(dir_fdr.clone());
    let mut cfg_fdr = make_cfg(&dir_fdr);
    cfg_fdr.apply_preset(Preset::Adaptive);
    cfg_fdr.database.disable_novelty_gate = true;
    cfg_fdr.metrology.enable_online_fdr = true;
    let mut gov_fdr = Governor::init_run(cfg_fdr).await.expect("init fdr gov");
    let sf_out = eval_passed(
        &mut gov_fdr,
        "def solve(x): return x\n",
        VariationOpKind::Seed,
        None,
        EvalTier::Full,
        1.0,
    )
    .await;

    // ABBA optional-stopping deferral + racing_deadline diagnostic on abba_administrative_stop.
    let opt_prop = make_proposal(
        "def solve(x): return x + 1\n",
        VariationOpKind::Diff,
        Some(sf_out.candidate_id),
    );
    let mut opt_rep = make_report(opt_prop.id, EvalStatus::Passed, EvalTier::Full, Some(2.0));
    opt_rep
        .measurements
        .scalar_scores
        .insert("abba_optional_stopping".to_owned(), 1.0);
    opt_rep
        .measurements
        .scalar_scores
        .insert("sequential_e_value".to_owned(), 3.0);
    opt_rep.evidence.raw_json = Some(serde_json::json!({
        "abba_administrative_stop": true,
        "abba_block_secs": 25.0
    }));
    let opt_res = gov_fdr
        .evaluate_and_commit(opt_prop, Some(opt_rep))
        .await
        .expect("opt stop defer");
    assert!(
        opt_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "abba_optional_stopping" && d.severity == GateSeverity::Defer)
    );
    assert!(opt_res.gate_diagnostics.iter().any(|d| {
        d.gate == "racing_deadline"
            && d.severity == GateSeverity::Defer
            && d.metric == "abba_administrative_stop"
            && d.config_key == "evaluator.timeout_secs"
            && d.remediation_hint.contains("evaluator.timeout_secs >= 150")
    }));
    assert!(
        opt_res
            .acceptance
            .stepping_stone_reason
            .as_deref()
            .unwrap_or("")
            .contains("ABBA optional-stopping")
    );

    // e-LOND online FDR deferral (paired_t passes alpha=0.05 but e_value < e-LOND threshold).
    let fdr_prop = make_proposal(
        "def solve(x): return x + 2\n",
        VariationOpKind::Diff,
        Some(sf_out.candidate_id),
    );
    let cand_samps = vec![1.09, 1.11, 1.05, 1.13];
    let base_samps = vec![1.00, 1.02, 1.04, 1.01];
    let mut fdr_rep = make_report(fdr_prop.id, EvalStatus::Passed, EvalTier::Full, Some(1.095));
    fdr_rep.measurements.sample_stats.insert(
        "paired_candidate_samples".to_owned(),
        compute_sample_stats(&cand_samps),
    );
    fdr_rep.measurements.paired_baseline_samples = base_samps;
    fdr_rep.evidence.raw_json = Some(serde_json::json!({"evaluator_invocations": 8}));
    let fdr_res = gov_fdr
        .evaluate_and_commit(fdr_prop, Some(fdr_rep))
        .await
        .expect("fdr defer");
    assert!(
        fdr_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "online_fdr" && d.severity == GateSeverity::Defer),
        "expected online_fdr diagnostic, got: {:?}",
        fdr_res.gate_diagnostics
    );
    assert!(
        fdr_res
            .acceptance
            .stepping_stone_reason
            .as_deref()
            .unwrap_or("")
            .contains("e-LOND online FDR"),
        "expected e-LOND stepping_stone_reason, got: {:?}",
        fdr_res.acceptance.stepping_stone_reason
    );

    // eval/gates.rs timed_out_mid_block + hl_shift <= 0 + Layer-2 abba_futility_stop.
    let to_prop = make_proposal(
        "def solve(x): return x + 3\n",
        VariationOpKind::Diff,
        Some(sf_out.candidate_id),
    );
    let mut to_rep = make_report(to_prop.id, EvalStatus::Passed, EvalTier::Full, Some(5.0));
    to_rep
        .measurements
        .scalar_scores
        .insert("timed_out_mid_block".to_owned(), 1.0);
    let to_res = gov_fdr
        .evaluate_and_commit(to_prop, Some(to_rep))
        .await
        .expect("timed_out_mid_block");
    assert!(
        to_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "statistical_promote" && d.metric == "timed_out_mid_block")
    );

    let fut_prop = make_proposal(
        "def solve(x): return x + 4\n",
        VariationOpKind::Diff,
        Some(sf_out.candidate_id),
    );
    let mut fut_rep = make_report(fut_prop.id, EvalStatus::Passed, EvalTier::Full, Some(0.8));
    fut_rep.measurements.sample_stats.insert(
        "paired_candidate_samples".to_owned(),
        compute_sample_stats(&[0.79, 0.80, 0.81, 0.80]),
    );
    fut_rep.measurements.paired_baseline_samples = vec![1.0, 1.01, 0.99, 1.0];
    fut_rep.evidence.raw_json = Some(serde_json::json!({
        "evaluator_invocations": 8,
        "abba_futility_stop": true,
    }));
    let fut_res = gov_fdr
        .evaluate_and_commit(fut_prop, Some(fut_rep))
        .await
        .expect("futility stop");
    assert!(
        fut_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "statistical_promote" && d.metric == "hl_shift"),
        "expected hl_shift diagnostic, got {:?}",
        fut_res.gate_diagnostics
    );
    assert!(
        fut_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "stepping_stone" && d.metric == "abba_futility_stop"),
        "expected abba_futility_stop diagnostic, got {:?}",
        fut_res.gate_diagnostics
    );
}

#[tokio::test]
async fn layer2_bloat_and_commit_manifest_retest_diagnostics() {
    use brachis_core::eval::manifest::ArtifactManifest;

    let dir_bloat = temp_dir("bloat-manifest");
    let _g_bloat = TempDirGuard(dir_bloat.clone());
    let mut cfg_bloat = make_cfg(&dir_bloat);
    cfg_bloat.database.disable_novelty_gate = true;
    cfg_bloat.evaluator.max_ast_bloat_ratio = 0.20;
    let mut gov_bloat = Governor::init_run(cfg_bloat).await.expect("init bloat");
    let base_code: String = (0..15)
        .map(|i| format!("def helper_{i}(x):\n    return (x + {i}) * 2\n"))
        .collect();
    let b_seed = make_proposal(&base_code, VariationOpKind::Seed, None);
    let mut b_seed_rep = make_report(b_seed.id, EvalStatus::Passed, EvalTier::Full, Some(10.0));
    b_seed_rep.measurements.runtime_ms = Some(100.0);
    let b_seed_out = gov_bloat
        .evaluate_and_commit(b_seed.clone(), Some(b_seed_rep))
        .await
        .expect("seed bloat");
    let extra_bloat: String = (15..45)
        .map(|i| format!("def helper_{i}(x):\n    return (x + {i}) * 3\n"))
        .collect();
    let bloat_res = eval_passed(
        &mut gov_bloat,
        &format!("{base_code}{extra_bloat}"),
        VariationOpKind::Diff,
        Some(b_seed_out.candidate_id),
        EvalTier::Full,
        10.0,
    )
    .await;
    assert!(
        bloat_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "ast_bloat"
                && d.metric == "max_ast_bloat_ratio"
                && d.severity == GateSeverity::HardReject)
    );

    // Runtime execution_hash mismatch emits `execution_manifest` diagnostic.
    let expected_mf = ArtifactManifest::from_entries(
        vec![brachis_core::eval::manifest::ManifestEntry {
            relative_path: "solve.py".to_owned(),
            file_kind: brachis_core::eval::manifest::ManifestFileKind::Regular,
            executable: false,
            byte_len: 16,
            sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_owned(),
        }],
        Some("solve.py".to_owned()),
    )
    .expect("manifest");
    let mut bad_mf_prop = make_proposal(
        "def solve(x): return x + 7\n",
        VariationOpKind::Diff,
        Some(b_seed_out.candidate_id),
    );
    bad_mf_prop.metadata.insert(
        "expected_execution_manifest".to_owned(),
        serde_json::to_value(&expected_mf).expect("json"),
    );
    let mut bad_mf_rep = make_report(
        bad_mf_prop.id,
        EvalStatus::Passed,
        EvalTier::Full,
        Some(15.0),
    );
    bad_mf_rep.evidence.raw_json = Some(serde_json::json!({
        "actual_execution_entries": [brachis_core::eval::manifest::ManifestEntry {
            relative_path: "solve.py".to_owned(),
            file_kind: brachis_core::eval::manifest::ManifestFileKind::Regular,
            executable: false,
            byte_len: 16,
            sha256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_owned(),
        }]
    }));
    let mf_res = gov_bloat
        .evaluate_and_commit(bad_mf_prop, Some(bad_mf_rep))
        .await
        .expect("manifest mismatch");
    assert!(mf_res.gate_diagnostics.iter().any(|d| {
        d.gate == "execution_manifest"
            && d.metric == "execution_hash"
            && d.severity == GateSeverity::HardReject
    }));

    // AHE 2-Bit AccidentalNoiseWin emits `change_manifest` Defer diagnostic.
    let mut noise_prop = make_proposal(
        "def solve(x): return x + 9\n",
        VariationOpKind::Diff,
        Some(b_seed_out.candidate_id),
    );
    noise_prop.metadata.insert(
        "change_manifest".to_owned(),
        serde_json::json!({
            "target_phase_or_cluster": "phase:hot",
            "predicted_metric": "runtime_ms",
            "min_expected_delta_pct": 10.0,
            "causal_mechanism": "predict runtime drop while runtime actually worsens"
        }),
    );
    let mut noise_rep = make_report(
        noise_prop.id,
        EvalStatus::Passed,
        EvalTier::Full,
        Some(14.0),
    );
    noise_rep.measurements.runtime_ms = Some(200.0);
    let noise_res = gov_bloat
        .evaluate_and_commit(noise_prop, Some(noise_rep))
        .await
        .expect("noise win");
    assert!(!noise_res.acceptance.champion_promoted);
    assert!(
        noise_res.gate_diagnostics.iter().any(|d| {
            d.gate == "change_manifest"
                && d.severity == GateSeverity::Defer
                && d.metric == "attribution:accidental_noise_win"
        }),
        "expected strict AccidentalNoiseWin diagnostic, got: {:?}",
        noise_res.gate_diagnostics
    );

    // Artifact retest emits `artifact_retest` diagnostic.
    let entries = vec![brachis_core::eval::manifest::ManifestEntry {
        relative_path: "solve.py".to_owned(),
        file_kind: brachis_core::eval::manifest::ManifestFileKind::Regular,
        executable: false,
        byte_len: 20,
        sha256: "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc".to_owned(),
    }];
    let first_art = make_proposal(
        "def solve(x): return x + 11\n",
        VariationOpKind::Diff,
        Some(b_seed_out.candidate_id),
    );
    let mut first_art_rep =
        make_report(first_art.id, EvalStatus::Passed, EvalTier::Full, Some(12.0));
    first_art_rep.evidence.raw_json = Some(serde_json::json!({
        "actual_execution_entries": entries,
    }));
    let _ = gov_bloat
        .evaluate_and_commit(first_art, Some(first_art_rep))
        .await
        .expect("first art");
    let mut second_art = make_proposal(
        "def solve(x): return x + 11\n",
        VariationOpKind::Diff,
        Some(b_seed_out.candidate_id),
    );
    second_art
        .metadata
        .insert("is_artifact_retest".to_owned(), serde_json::json!(true));
    let mut second_art_rep = make_report(
        second_art.id,
        EvalStatus::Passed,
        EvalTier::Full,
        Some(13.0),
    );
    second_art_rep.evidence.raw_json = Some(serde_json::json!({
        "actual_execution_entries": entries,
    }));
    let retest_res = gov_bloat
        .evaluate_and_commit(second_art, Some(second_art_rep))
        .await
        .expect("retest art");
    assert!(retest_res.gate_diagnostics.iter().any(|d| {
        d.gate == "artifact_retest"
            && d.metric == "execution_hash_duplicate"
            && d.severity == GateSeverity::HardReject
    }));
}

#[tokio::test]
async fn bytecode_require_measured_gain_and_anti_version_config_key() {
    let dir = temp_dir("bc-measured-gain");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = make_cfg(&dir);
    cfg.database.disable_novelty_gate = true;
    cfg.metrology.enforce_bytecode_quotas = true;
    let mut gov = Governor::init_run(cfg).await.expect("init gov");

    let seed_out = eval_py_passed(
        &mut gov,
        &make_hot_loop_python("solve", 8),
        VariationOpKind::Seed,
        None,
        10.0,
    )
    .await;

    // Anti-version PreGate check uses accurate invariant config_key (no ghost `scope.enforce_anti_version`).
    let ver_prop = make_proposal(
        concat!("def solve", "_v", "2(x): return x + 1\n"),
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let ver_rep = gov.pre_gate_report(&ver_prop, gov.archive().get(seed_out.candidate_id));
    assert!(!ver_rep.passed());
    assert!(
        ver_rep
            .diagnostics_for_gate("anti_version")
            .iter()
            .any(|d| {
                d.config_key == "invariant.anti_version_identifiers"
                    && d.severity == GateSeverity::HardReject
            })
    );

    // 28 hot locals (in [25, 32] band above lean parent) WITHOUT positive measured gain -> REJECTED!
    let no_gain_res = eval_py_passed(
        &mut gov,
        &make_hot_loop_python("solve", 28),
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
        10.0,
    )
    .await;
    assert!(!no_gain_res.acceptance.stepping_stone_admitted);
    assert!(!no_gain_res.acceptance.champion_promoted);
    assert!(no_gain_res.gate_diagnostics.iter().any(|d| {
        d.gate == "bytecode"
            && d.metric == "require_measured_gain"
            && d.severity == GateSeverity::HardReject
            && !d.remediation_hint.contains("[25, 32]")
            && d.remediation_hint.contains(">= 25 (hard_max=32)")
    }));
    // PreGate soft Warning is preserved alongside acceptance HardReject!
    assert!(
        no_gain_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "bytecode" && d.severity == GateSeverity::Warning)
    );

    // 37 hot locals (> 32) under soft bytecode quotas uses dynamic wording (no hardcoded [25, 32]).
    let dir37 = temp_dir("bc-37-dynamic");
    let _g37 = TempDirGuard(dir37.clone());
    let mut cfg37 = make_cfg(&dir37);
    cfg37.apply_preset(Preset::MicroKernel);
    cfg37.metrology.enforce_bytecode_quotas = false;
    cfg37.database.disable_novelty_gate = true;
    let mut gov37 = Governor::init_run(cfg37).await.expect("init gov37");
    let s37_out = eval_py_passed(
        &mut gov37,
        &make_hot_loop_python("solve", 10),
        VariationOpKind::Seed,
        None,
        10.0,
    )
    .await;
    let r37 = eval_py_passed(
        &mut gov37,
        &make_hot_loop_python("solve", 37),
        VariationOpKind::Diff,
        Some(s37_out.candidate_id),
        10.0,
    )
    .await;
    assert!(r37.gate_diagnostics.iter().any(|d| {
        d.gate == "bytecode"
            && d.metric == "require_measured_gain"
            && !d.remediation_hint.contains("[25, 32]")
            && d.remediation_hint.contains(">= 25 (hard_max=32)")
    }));

    // Same 28 hot locals WITH positive measured gain over parent (15.0 > 10.0) -> PROMOTED + Warning preserved!
    let cand_gain_src = format!("{}\n# gain\n", make_hot_loop_python("solve", 28));
    let gain_res = eval_py_passed(
        &mut gov,
        &cand_gain_src,
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
        15.0,
    )
    .await;
    assert!(gain_res.acceptance.champion_promoted);
    assert!(
        gain_res
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "bytecode" && d.severity == GateSeverity::Warning)
    );
}

#[tokio::test]
async fn single_bytecode_audit_subprocess_per_eval_via_engine_handle() {
    use brachis_core::governor::EngineHandle;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("single-bc-audit");
    let _guard = TempDirGuard(dir.clone());
    let log_file = dir.join("py_invocations.log");
    let wrapper = dir.join("py_wrapper.sh");
    fs::write(
        &wrapper,
        format!(
            "#!/bin/sh\necho call >> \"{}\"\nexec python3 \"$@\"\n",
            log_file.display()
        ),
    )
    .expect("write wrapper");
    #[cfg(unix)]
    fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755)).expect("chmod");

    let mut cfg = make_cfg(&dir);
    cfg.database.disable_novelty_gate = true;
    cfg.metrology.enforce_bytecode_quotas = true;
    cfg.evaluator.python_bin = Some(wrapper.to_string_lossy().into_owned());

    let handle = EngineHandle::init_run(cfg).await.expect("init handle");
    let seed_prop = make_py_proposal(
        &make_hot_loop_python("solve", 8),
        VariationOpKind::Seed,
        None,
    );
    let seed_out = handle
        .evaluate_and_commit(
            seed_prop.clone(),
            Some(make_report(
                seed_prop.id,
                EvalStatus::Passed,
                EvalTier::Full,
                Some(10.0),
            )),
        )
        .await
        .expect("seed");

    // Warm parent cache once via first child (40 hot locals -> PreGate short-circuit HardReject).
    let prop_a = make_py_proposal(
        &make_hot_loop_python("solve", 40),
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let res_a = handle
        .evaluate_and_commit(prop_a, None)
        .await
        .expect("short circuit a");
    assert!(matches!(res_a.pre_gate, PreGateVerdict::Reject { .. }));
    assert!(!res_a.gate_diagnostics.is_empty());

    // Now parent is cached: second short-circuit PreGate rejection MUST invoke python ONCE, not twice!
    let count_before = fs::read_to_string(&log_file)
        .unwrap_or_default()
        .lines()
        .count();
    let prop_b = make_py_proposal(
        &format!("{}\n# distinct\n", make_hot_loop_python("solve", 41)),
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let res_b = handle
        .evaluate_and_commit(prop_b, None)
        .await
        .expect("short circuit b");
    assert!(matches!(res_b.pre_gate, PreGateVerdict::Reject { .. }));
    assert!(
        res_b
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "bytecode" && d.severity == GateSeverity::HardReject)
    );
    let count_after = fs::read_to_string(&log_file)
        .unwrap_or_default()
        .lines()
        .count();
    assert_eq!(
        count_after - count_before,
        1,
        "PreGate short-circuit must invoke python bytecode audit exactly ONCE (no duplicate audit)"
    );

    // PreGate rejections must be aggregated into persisted gate_attribution_summary!
    let counts = handle.gate_attribution_summary().await;
    assert!(
        counts.get("bytecode").is_some_and(|c| c.hard_rejects >= 2),
        "expected >= 2 bytecode hard_rejects recorded in gate_attribution_summary: {counts:?}"
    );
}

#[tokio::test]
async fn proxy_mirage_guard_consecutive_rate_and_restart_persistence() {
    use brachis_core::eval::compute_sample_stats;
    use brachis_core::governor::{EngineHandle, ProxyMirageState};

    // Pure unit checks for consecutive >= 2 and recent rate >= 40% (n >= 3).
    let mut st = ProxyMirageState::default();
    assert!(!st.record_confirm_outcome(CandidateId::new(), true, false));
    assert!(!st.record_confirm_outcome(CandidateId::new(), true, true));
    assert!(!st.record_confirm_outcome(CandidateId::new(), true, false));
    assert!(st.record_confirm_outcome(CandidateId::new(), true, true));
    assert!(st.mirage_detected);
    assert!(st.to_diagnostic().is_some_and(|d| d.gate == "proxy_mirage"));

    // End-to-end EngineHandle persistence across open_run + handoff brief surfacing.
    let dir = temp_dir("proxy-mirage");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = make_cfg(&dir);
    cfg.run_name = Some("mirage-run".to_owned());
    cfg.database.disable_novelty_gate = true;
    let handle = EngineHandle::init_run(cfg)
        .await
        .expect("init mirage handle");

    let seed = make_proposal("def solve(x): return x\n", VariationOpKind::Seed, None);
    let mut seed_rep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(10.0));
    seed_rep.measurements.runtime_ms = Some(100.0);
    let seed_out = handle
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");

    let make_mirage_rep = |cid: CandidateId, score: f64, proxy: f64, cand: &[f64]| {
        let mut r = make_report(cid, EvalStatus::Passed, EvalTier::Full, Some(score));
        r.measurements
            .scalar_scores
            .insert("proxy_score".to_owned(), proxy);
        r.measurements.sample_stats.insert(
            "paired_candidate_samples".to_owned(),
            compute_sample_stats(cand),
        );
        r.measurements.paired_baseline_samples = vec![10.0, 10.0, 10.1, 9.9];
        r.evidence.raw_json = Some(serde_json::json!({
            "evaluator_invocations": 8,
            "abba_futility_stop": true
        }));
        r
    };

    // Mirage #1: proxy_score=12.0 > 10.0, paired ABBA regresses (hl_shift < 0, futility_stop=true).
    let c1 = make_proposal(
        "def solve(x): return x + 1\n",
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let r1 = make_mirage_rep(c1.id, 9.0, 12.0, &[8.9, 9.0, 9.1, 9.0]);
    let out1 = handle.evaluate_and_commit(c1, Some(r1)).await.expect("c1");
    assert!(
        !out1
            .gate_diagnostics
            .iter()
            .any(|d| d.gate == "proxy_mirage"),
        "single mirage event must not yet trigger warning"
    );

    // Mirage #2 (consecutive == 2): triggers proxy_mirage Warning diagnostic!
    let c2 = make_proposal(
        "def solve(x): return x + 2\n",
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let r2 = make_mirage_rep(c2.id, 8.5, 13.0, &[8.4, 8.5, 8.6, 8.5]);
    let out2 = handle.evaluate_and_commit(c2, Some(r2)).await.expect("c2");
    assert!(
        out2.gate_diagnostics
            .iter()
            .any(|d| d.gate == "proxy_mirage" && d.severity == GateSeverity::Warning),
        "2 consecutive proxy mirages must emit proxy_mirage Warning: {:?}",
        out2.gate_diagnostics
    );

    let run_id = handle.run_id().clone();
    drop(handle);
    let reopened = EngineHandle::open_run(&dir, run_id)
        .await
        .expect("reopen mirage run");
    let mirage = reopened.proxy_mirage_state().await;
    assert_eq!(mirage.mirage_events, 2);
    assert!(mirage.mirage_detected);
    let brief = reopened.handoff_brief().await.expect("handoff brief");
    assert!(
        brief.contains("ANOMALY (Proxy Mirage)") && brief.contains("proxy_mirage_events=2"),
        "handoff brief must surface Proxy Mirage anomaly:\n{brief}"
    );
}

#[tokio::test]
async fn observability_gate_counts_speedup_bandit_confirm_cegis_and_handoff() {
    use brachis_core::cegis::CounterexampleEntry;
    use brachis_core::governor::{EngineHandle, MAX_HANDOFF_BRIEF_BYTES};

    let dir = temp_dir("observability");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = make_cfg(&dir);
    cfg.run_name = Some("obs-run".to_owned());
    cfg.database.disable_novelty_gate = true;
    let handle = EngineHandle::init_run(cfg).await.expect("init obs handle");

    let seed = make_proposal("def solve(x): return x\n", VariationOpKind::Seed, None);
    let mut seed_rep = make_report(seed.id, EvalStatus::Passed, EvalTier::Full, Some(10.0));
    seed_rep.measurements.runtime_ms = Some(100.0);
    let seed_out = handle
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");

    // Fast-tier stepping stone enters confirm queue.
    let fast = make_proposal(
        "def solve(x): return x * 2\n",
        VariationOpKind::Diff,
        Some(seed_out.candidate_id),
    );
    let fast_rep = make_report(fast.id, EvalStatus::Passed, EvalTier::Fast, Some(12.0));
    let _ = handle
        .evaluate_and_commit(fast.clone(), Some(fast_rep))
        .await
        .expect("fast");
    assert!(!handle.pending_confirm_candidates().await.is_empty());

    // Faster Full-tier champion achieves 2.5x speedup (100ms -> 40ms).
    let champ = make_proposal(
        "def solve(x): return x << 2\n",
        VariationOpKind::FullRewrite,
        Some(seed_out.candidate_id),
    );
    let mut champ_rep = make_report(champ.id, EvalStatus::Passed, EvalTier::Full, Some(25.0));
    champ_rep.measurements.runtime_ms = Some(40.0);
    let champ_out = handle
        .evaluate_and_commit(champ, Some(champ_rep))
        .await
        .expect("champ");
    assert!(champ_out.acceptance.champion_promoted);

    // Persist one CEGIS counterexample.
    let _ = handle
        .persist_counterexamples(vec![CounterexampleEntry {
            input_sha256: "deadbeef01".to_owned(),
            input_bytes: b"[1, 2, 3]".to_vec(),
            expected_seed_stdout: b"42\n".to_vec(),
            verdict_kind: "wrong_output".to_owned(),
            complexity_regret: 1.5,
            original_len: 100,
            shrunk_len: 9,
        }])
        .await
        .expect("persist cegis");

    let speedup = handle
        .speedup_vs_seed()
        .await
        .expect("speedup_vs_seed must be present");
    assert!((speedup.speedup - 2.5).abs() < 1e-9);
    assert!((speedup.seed_ms - 100.0).abs() < 1e-9);
    assert!((speedup.best_ms - 40.0).abs() < 1e-9);
    assert_eq!(handle.latched_cegis_count().await, 1);
    assert!(!handle.operator_bandit_weights().await.is_empty());
    assert!(
        handle
            .gate_attribution_summary()
            .await
            .get("eval_tier")
            .is_some_and(|c| c.defers >= 1)
    );

    let brief = handle.handoff_brief().await.expect("handoff brief");
    assert!(brief.len() <= MAX_HANDOFF_BRIEF_BYTES);
    assert!(brief.contains("Speedup vs Seed: `2.50x`"));
    assert!(brief.contains("Confirm Queue:"));
    assert!(brief.contains("Latched CEGIS: `1`"));
    assert!(brief.contains("Gate Attribution:"));
    assert!(brief.contains("Operator Bandit Weights:"));

    // Restart persistence verification.
    let rid = handle.run_id().clone();
    drop(handle);
    let reopened = EngineHandle::open_run(&dir, rid).await.expect("reopen obs");
    let sp2 = reopened.speedup_vs_seed().await.expect("reopened speedup");
    assert!((sp2.speedup - 2.5).abs() < 1e-9);
    assert_eq!(reopened.latched_cegis_count().await, 1);
    assert!(
        reopened
            .gate_attribution_summary()
            .await
            .get("eval_tier")
            .is_some_and(|c| c.defers >= 1)
    );
}

#[tokio::test]
async fn fast_to_full_tier_escalation_exempts_novelty_promotes_and_fixes_small_rel_pct() {
    use brachis_core::eval::manifest::{ArtifactManifest, ManifestEntry, ManifestFileKind};

    let dir = temp_dir("tier-escalate");
    let _guard = TempDirGuard(dir.clone());
    let mut cfg = make_cfg(&dir);
    cfg.apply_preset(Preset::Adaptive);
    cfg.database.disable_novelty_gate = false;
    cfg.database.soft_novelty_gate = false;
    let mut gov = Governor::init_run(cfg).await.expect("init tier gov");

    let seed_out = eval_passed(
        &mut gov,
        "def solve(x): return x\n",
        VariationOpKind::Seed,
        None,
        EvalTier::Full,
        0.074,
    )
    .await;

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

    // 1. Fast-tier submission admits as stepping stone, enters confirm queue, and verifies small-score rel_pct.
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

    // 2. Exact same artifact escalated to Full auto-exempts exact SHA duplicate AND promotes to champion!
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

    // 3. Subsequent duplicate Full submission without is_artifact_retest is rejected by exact SHA novelty.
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

    // 4. Explicit is_artifact_retest=true bypasses novelty PreGate and isolates as artifact_retest.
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
