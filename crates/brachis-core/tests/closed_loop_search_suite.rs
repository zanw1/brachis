//! Closed-loop search integration suite covering Workstream C invariants:
//! 1. `best_observed` vs `best_score` decoupling, stagnation resets, AdaEvolve local gradient
//!    anchoring, and migrant counter exclusion.
//! 2. Bounded two-stage `Fast/Screen -> Confirm` promotion queue with SQLite persistence.
//! 3. Unified 6-arm [`SearchSpine`] causal bandit (discounted Asymmetric-UCB + `>= 0.05`
//!    recovery floor) and `Breakthrough` multi-operator rotation with SQLite persistence.
//! 4. Deterministic zero-LLM `local_variation` (`gepa_three_way_merge`, `perturb_parameters`,
//!    `apply_aegraph_simplify`).
//! 5. Cohesive 4-axis `PresetProfile` defaults and `recommended_islands` budget matching.

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

use brachis_core::code::local_variation::{LineageCandidate, select_gepa_merge_triplet};
use brachis_core::code::{
    apply_aegraph_simplify, gepa_three_way_merge, gepa_three_way_merge_scored, perturb_parameters,
};
use brachis_core::config::{EvolutionConfig, Preset};
use brachis_core::dream::BranchOrigin;
use brachis_core::governor::{
    BREAKTHROUGH_OPERATORS, BranchCheckoutRequest, CONFIRM_QUEUE_STATE_KEY,
    DEFAULT_CONFIRM_QUEUE_CAPACITY, EngineHandle, Governor, SEARCH_SPINE_STATE_KEY, SearchSpine,
    SearchSpineAction, preset_profile, recommended_islands,
};
use brachis_core::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, IslandId,
    MeasurementTensor, Proposal, RunId, VariationOpKind,
};
use brachis_core::supernet::{SupernetActionKind, SupernetActionRequest, TrueSupernetMode};
use chrono::Utc;
use uuid::Uuid;

struct TempDirGuard(std::path::PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> (std::path::PathBuf, TempDirGuard) {
    let dir =
        std::env::temp_dir().join(format!("brachis-search-{tag}-{}", Uuid::now_v7().simple()));
    std::fs::create_dir_all(&dir).expect("mkdir temp dir");
    (dir.clone(), TempDirGuard(dir))
}

fn mk_proposal(
    code: &str,
    op: VariationOpKind,
    parent_id: Option<CandidateId>,
    island: usize,
    paradigm: Option<&str>,
) -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(island),
        variation_op: op,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: Some(format!("test proposal {op:?}")),
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("solve.py".to_owned()),
        paradigm: paradigm.map(str::to_owned),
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

fn mk_report(candidate_id: CandidateId, tier: EvalTier, score: f64) -> EvalReport {
    EvalReport {
        candidate_id,
        status: EvalStatus::Passed,
        tier,
        primary_score: Some(score),
        measurements: MeasurementTensor {
            scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 5,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

#[tokio::test]
async fn best_observed_decoupling_stagnation_reset_and_adaevolve_anchoring() {
    let (dir, _guard) = temp_dir("best-observed");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("obs-decouple".to_owned()),
        convergence_threshold: 0.05,
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    cfg.database.disable_novelty_gate = true;
    cfg.database.feature_dimensions = vec!["complexity".to_owned()];
    let mut gov = Governor::init_run(cfg).await.expect("init");

    // 1. Seed promotes to Champion on Full tier (score 1.0).
    let seed = mk_proposal(
        "def solve(x):\n    return x\n",
        VariationOpKind::Seed,
        None,
        0,
        Some("baseline"),
    );
    let seed_rep = mk_report(seed.id, EvalTier::Full, 1.0);
    let sc = gov
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");
    assert!(sc.acceptance.champion_promoted);
    assert_eq!(gov.progress().best_score, Some(1.0));
    assert_eq!(gov.progress().best_observed_score, Some(1.0));
    assert_eq!(
        gov.progress().best_observed_candidate_id,
        Some(sc.candidate_id)
    );
    assert_eq!(gov.progress().stagnation_steps, 0);

    // 2. Non-improving Fast eval in the SAME MAP-Elites cell advances stagnation & saturation.
    let flat = mk_proposal(
        "def solve(val):\n    return val\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
        0,
        Some("baseline"),
    );
    let flat_rep = mk_report(flat.id, EvalTier::Fast, 0.99);
    let _flat_res = gov
        .evaluate_and_commit(flat, Some(flat_rep))
        .await
        .expect("flat");
    assert_eq!(gov.progress().stagnation_steps, 1);
    assert_eq!(gov.adaptive_arch().saturation.valid_evals_since_champion, 1);

    // 2b. Stepping stone discovering a NEW MAP-Elites cell resets stagnation to 0.
    let new_cell = mk_proposal(
        "def solve(x):\n    if x > 0:\n        return x + 1\n    return x\n",
        VariationOpKind::E1Explore,
        Some(sc.candidate_id),
        0,
        Some("baseline"),
    );
    let new_cell_rep = mk_report(new_cell.id, EvalTier::Fast, 0.99);
    let nc_res = gov
        .evaluate_and_commit(new_cell, Some(new_cell_rep))
        .await
        .expect("new_cell");
    assert!(nc_res.acceptance.stepping_stone_admitted);
    assert_eq!(gov.progress().stagnation_steps, 0);
    assert_eq!(gov.adaptive_arch().saturation.valid_evals_since_champion, 0);

    // Increment stagnation again with a non-improving regression before testing best_observed breakthrough.
    let flat_again = mk_proposal(
        "def solve(item):\n    return item - 1\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
        0,
        Some("baseline"),
    );
    let flat_again_rep = mk_report(flat_again.id, EvalTier::Fast, 0.80);
    let _ = gov
        .evaluate_and_commit(flat_again, Some(flat_again_rep))
        .await
        .expect("flat_again");
    assert_eq!(gov.progress().stagnation_steps, 1);

    // 3. Fast-tier stepping stone beats best_observed_score by +0.6 (> convergence_threshold):
    //    - best_score stays anchored to verified Champion (1.0)
    //    - best_observed_score advances to 1.6
    //    - stagnation_steps AND valid_evals_since_champion reset to 0
    //    - AdaEvolve receives uncapped score 1.6 for local island G_t while global_best_score stays 1.0
    let stone = mk_proposal(
        "def solve(x):\n    return x * 2\n",
        VariationOpKind::M1Modify,
        Some(sc.candidate_id),
        0,
        Some("baseline"),
    );
    let stone_rep = mk_report(stone.id, EvalTier::Fast, 1.6);
    let st_res = gov
        .evaluate_and_commit(stone, Some(stone_rep))
        .await
        .expect("stone");
    assert!(!st_res.acceptance.champion_promoted);
    assert!(st_res.acceptance.stepping_stone_admitted);
    assert_eq!(gov.progress().best_score, Some(1.0));
    assert_eq!(gov.progress().best_candidate_id, Some(sc.candidate_id));
    assert_eq!(gov.progress().best_observed_score, Some(1.6));
    assert_eq!(
        gov.progress().best_observed_candidate_id,
        Some(st_res.candidate_id)
    );
    assert_eq!(gov.progress().stagnation_steps, 0);
    assert_eq!(gov.adaptive_arch().saturation.valid_evals_since_champion, 0);
    let isl0 = gov.adaevolve().state(IslandId::new(0)).expect("island 0");
    assert!(
        (isl0.best_score - 1.6).abs() < 1e-9,
        "local island AdaEvolve best_score must track uncapped stepping stone (1.6), got {}",
        isl0.best_score
    );
    assert!(isl0.accumulated_signal > 0.0);
    assert!(
        (gov.adaevolve().global_best_score() - 1.0).abs() < 1e-9,
        "AdaEvolve global_best_score must remain anchored to verified champion 1.0, got {}",
        gov.adaevolve().global_best_score()
    );

    // 4. Another non-improving regression increments stagnation to 1, then a brand-new paradigm family resets it to 0.
    let flat2 = mk_proposal(
        "def solve(arg):\n    return arg - 2\n",
        VariationOpKind::Diff,
        Some(sc.candidate_id),
        0,
        Some("baseline"),
    );
    let flat2_rep = mk_report(flat2.id, EvalTier::Fast, 0.80);
    let _ = gov
        .evaluate_and_commit(flat2, Some(flat2_rep))
        .await
        .expect("flat2");
    assert_eq!(gov.progress().stagnation_steps, 1);

    let new_para = mk_proposal(
        "def solve(z):\n    return z * 3\n",
        VariationOpKind::E1Explore,
        Some(sc.candidate_id),
        0,
        Some("bitboard_decomposition"),
    );
    let new_para_rep = mk_report(new_para.id, EvalTier::Fast, 1.1);
    let np_res = gov
        .evaluate_and_commit(new_para, Some(new_para_rep))
        .await
        .expect("new_para");
    assert!(np_res.acceptance.stepping_stone_admitted);
    assert_eq!(gov.progress().stagnation_steps, 0);
    assert_eq!(gov.adaptive_arch().saturation.valid_evals_since_champion, 0);

    // 5. Reopen run from SQLite and verify best_observed_score/id round-trip cleanly.
    let reopened = Governor::open_run(&dir, RunId::from_slug("obs-decouple"))
        .await
        .expect("open_run");
    assert_eq!(reopened.progress().best_score, Some(1.0));
    assert_eq!(reopened.progress().best_observed_score, Some(1.6));
    assert_eq!(
        reopened.progress().best_observed_candidate_id,
        Some(st_res.candidate_id)
    );
}

#[tokio::test]
async fn migrant_clones_do_not_increment_evaluations_or_iterations() {
    let (dir, _guard) = temp_dir("migrants");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("migrant-accounting".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    cfg.database.num_islands = 3;
    cfg.database.migration_interval = 1;
    cfg.database.migration_rate = 1.0;
    cfg.database.disable_novelty_gate = true;
    let mut gov = Governor::init_run(cfg).await.expect("init");

    let p0 = mk_proposal(
        "def solve(x):\n    return x + 1\n",
        VariationOpKind::Seed,
        None,
        0,
        None,
    );
    let r0 = mk_report(p0.id, EvalTier::Full, 1.0);
    let c0 = gov.evaluate_and_commit(p0, Some(r0)).await.expect("c0");
    assert_eq!(gov.progress().total_evaluations, 1);
    assert_eq!(gov.progress().iteration, 1);

    let p1 = mk_proposal(
        "def solve(x):\n    return x * 3\n",
        VariationOpKind::E1Explore,
        Some(c0.candidate_id),
        0,
        None,
    );
    let r1 = mk_report(p1.id, EvalTier::Full, 2.0);
    let c1 = gov.evaluate_and_commit(p1, Some(r1)).await.expect("c1");
    assert!(
        !c1.migrations.is_empty(),
        "expected cross-island migrations to execute on iter 2"
    );
    assert_eq!(
        gov.progress().total_evaluations,
        2,
        "migrant clones must NEVER inflate total_evaluations"
    );
    assert_eq!(
        gov.progress().iteration,
        2,
        "migrant clones must NEVER inflate iteration"
    );
    assert_eq!(
        gov.archive().islands().total_non_migrant_evaluations(),
        2,
        "IslandManager non-migrant eval count must exclude migrated clones"
    );
    let migrant_count = gov.archive().all_programs().filter(|p| p.migrant).count();
    assert!(migrant_count >= 1);
    let non_migrant_sizes = gov
        .archive()
        .islands()
        .non_migrant_sizes(gov.archive().store());
    assert_eq!(non_migrant_sizes.get(&IslandId::new(1)).copied(), Some(0));
}

#[tokio::test]
async fn two_stage_confirm_queue_bounds_top_k_persists_and_clears_on_promote() {
    let (dir, _guard) = temp_dir("confirm-queue");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("confirm-q".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    cfg.database.disable_novelty_gate = true;
    let handle = EngineHandle::init_run(cfg).await.expect("init");

    // Seed champion at score 10.0 on Full tier.
    let seed = mk_proposal(
        "def solve(x):\n    return x\n",
        VariationOpKind::Seed,
        None,
        0,
        None,
    );
    let seed_rep = mk_report(seed.id, EvalTier::Full, 10.0);
    let sc = handle
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");
    assert!(handle.pending_confirm_candidates().await.is_empty());

    // Submit 7 Fast-tier candidates: 1 weak (7.0, below 0.95*10), 6 qualifying (9.6..15.0).
    let scores = [7.0, 9.6, 10.5, 11.2, 12.8, 14.0, 15.0];
    let mut ids_by_score = BTreeMap::new();
    for (idx, &score) in scores.iter().enumerate() {
        let prop = mk_proposal(
            &format!("def solve(x):\n    return x + {}\n", idx + 1),
            VariationOpKind::Diff,
            Some(sc.candidate_id),
            0,
            Some(&format!("variant_{idx}")),
        );
        let rep = mk_report(prop.id, EvalTier::Fast, score);
        let res = handle
            .evaluate_and_commit(prop, Some(rep))
            .await
            .expect("fast eval");
        ids_by_score.insert((score * 10.0) as i64, res.candidate_id);
    }

    let pending = handle.pending_confirm_candidates().await;
    assert_eq!(
        pending.len(),
        DEFAULT_CONFIRM_QUEUE_CAPACITY,
        "queue must be bounded to K=5: {pending:?}"
    );
    // Highest-score candidates (15.0, 14.0, 12.8, 11.2, 10.5) must be retained in descending order.
    let expected_top = ids_by_score[&150];
    assert_eq!(pending[0].candidate_id, expected_top);
    assert!((pending[0].score - 15.0).abs() < 1e-9);
    assert!(pending.iter().all(|e| e.score >= 10.5 - 1e-9));

    // Reopen run from SQLite and verify queue persists in bandit_states.
    let reopened = EngineHandle::open_run(&dir, RunId::from_slug("confirm-q"))
        .await
        .expect("reopen");
    let bandit_rows = reopened.list_bandit_states().await.expect("bandit_states");
    assert!(
        bandit_rows
            .iter()
            .any(|r| r.name == CONFIRM_QUEUE_STATE_KEY),
        "confirm queue must persist in bandit_states"
    );
    let reopened_pending = reopened.pending_confirm_candidates().await;
    assert_eq!(reopened_pending.len(), DEFAULT_CONFIRM_QUEUE_CAPACITY);
    assert_eq!(reopened_pending[0].candidate_id, expected_top);

    // Pop top confirm candidate and verify persistence across reopen.
    let popped = reopened
        .pop_next_confirm_candidate()
        .await
        .expect("pop")
        .expect("non-empty");
    assert_eq!(popped.candidate_id, expected_top);
    assert_eq!(reopened.pending_confirm_candidates().await.len(), 4);

    // Promoting a Full-tier champion at 20.0 prunes lower fast candidates (< 19.0).
    let champ = mk_proposal(
        "def solve(x):\n    return x * 100\n",
        VariationOpKind::M1Modify,
        Some(sc.candidate_id),
        0,
        Some("confirmed_winner"),
    );
    let champ_rep = mk_report(champ.id, EvalTier::Full, 20.0);
    let promoted = reopened
        .evaluate_and_commit(champ, Some(champ_rep))
        .await
        .expect("promote");
    assert!(promoted.acceptance.champion_promoted);
    assert!(
        reopened.pending_confirm_candidates().await.is_empty(),
        "promoting 20.0 champion must prune outdated lower fast entries"
    );
}

#[tokio::test]
async fn search_spine_persists_enforces_floor_and_rotates_breakthrough_ops() {
    // 1. Unit check: SearchSpine normalized arm weights enforce >= 0.05 floor even after 30 failures.
    let mut spine = SearchSpine::new();
    for iter in 1..=30u64 {
        spine.record_outcome(SearchSpineAction::FocusedMicroDiff, -0.5, false, iter);
        spine.record_outcome(
            SearchSpineAction::StructuralPivotOrCrossover,
            2.0,
            true,
            iter,
        );
    }
    let weights = spine.normalized_arm_weights();
    assert_eq!(weights.len(), 6);
    for (name, &w) in &weights {
        assert!(
            w >= 0.05 - 1e-12,
            "spine arm {name} dropped below recovery probe floor 0.05: {w}"
        );
    }
    assert!(
        weights[SearchSpineAction::StructuralPivotOrCrossover.as_str()]
            > weights[SearchSpineAction::FocusedMicroDiff.as_str()]
    );

    // 2. End-to-end Breakthrough Governor: rotates across real code-edit operators,
    //    updates SearchSpine on commit, and restores from SQLite `search_spine_state`.
    let (dir, _guard) = temp_dir("breakthrough-bandit");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        run_name: Some("bt-bandit".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Breakthrough);
    cfg.database.disable_novelty_gate = true;
    let handle = EngineHandle::init_run(cfg).await.expect("init");

    let seed = mk_proposal(
        "def solve(x):\n    return x\n",
        VariationOpKind::Seed,
        None,
        0,
        None,
    );
    let seed_rep = mk_report(seed.id, EvalTier::Full, 1.0);
    let sc = handle
        .evaluate_and_commit(seed, Some(seed_rep))
        .await
        .expect("seed");

    let mut seen_ops = BTreeSet::new();
    for step in 0..18 {
        let ticket = handle
            .next_task_for_island(Some(IslandId::new(0)))
            .await
            .expect("next_task");
        let op = ticket.selection.variation_op;
        let supernet_op = ticket
            .supernet_ext
            .as_ref()
            .expect("StrategySupernet must emit supernet_ext")
            .active_operator;
        // Single authoritative operator router: selection.variation_op MUST match StrategySupernet.
        assert_eq!(
            op,
            supernet_op.to_variation_op(),
            "dual-head operator conflict detected: selection={op:?}, supernet={supernet_op:?}"
        );
        seen_ops.insert(op);

        let mut prop = mk_proposal(
            &format!("def solve(x):\n    return x + {}\n", step + 2),
            op,
            Some(sc.candidate_id),
            0,
            None,
        );
        prop.ticket_id = Some(ticket.ticket_id);
        let score = if op == VariationOpKind::Crossover {
            1.5 + step as f64 * 0.05
        } else {
            1.02
        };
        let rep = mk_report(prop.id, EvalTier::Fast, score);
        let _ = handle
            .evaluate_and_commit(prop, Some(rep))
            .await
            .expect("commit");
    }
    assert!(
        seen_ops.len() >= 4,
        "Breakthrough must rotate across multiple operators, only saw: {seen_ops:?}"
    );

    let reopened = EngineHandle::open_run(&dir, RunId::from_slug("bt-bandit"))
        .await
        .expect("reopen");
    let rows = reopened.list_bandit_states().await.expect("bandit states");
    assert!(
        rows.iter().any(|r| r.name == SEARCH_SPINE_STATE_KEY),
        "SearchSpine must persist under key '{SEARCH_SPINE_STATE_KEY}'"
    );
    let snap = reopened.search_spine_summary().await;
    assert!(snap.total_decisions >= 18);
    let total_pulls: u64 = snap.arm_pulls.values().copied().sum();
    assert!(total_pulls >= 18);
    assert!(!reopened.operator_bandit_weights().await.is_empty());
}

#[test]
fn local_variation_three_way_merge_perturb_and_aegraph_simplify_run_end_to_end() {
    // 1. GEPA 3-way structural merge across disjoint functions + additive imports.
    let ancestor = "\
import math

def score_a(n):
    return n + 1

def score_b(n):
    return n + 2

def solve(n):
    return score_a(n) + score_b(n)
";
    let parent_a = "\
import math
import heapq

def score_a(n):
    return n * 10

def score_b(n):
    return n + 2

def solve(n):
    return score_a(n) + score_b(n)
";
    let parent_b = "\
import math
import bisect

def score_a(n):
    return n + 1

def score_b(n):
    return n * 20

def solve(n):
    return score_a(n) + score_b(n)
";
    let merged = gepa_three_way_merge(ancestor, parent_a, parent_b, "python");
    assert!(
        merged.conflicts.is_empty(),
        "expected clean merge: {merged:?}"
    );
    assert!(merged.changed_from_a && merged.changed_from_b);
    assert!(merged.merged_code.contains("import heapq"));
    assert!(merged.merged_code.contains("import bisect"));
    assert!(merged.merged_code.contains("return n * 10"));
    assert!(merged.merged_code.contains("return n * 20"));

    // Score-aware conflict resolution picks higher-scoring branch cleanly.
    let conflict_b = parent_b.replace("return n + 1", "return n * 99");
    let scored = gepa_three_way_merge_scored(ancestor, parent_a, 1.0, &conflict_b, 5.0, "python");
    assert_eq!(scored.conflicts.len(), 1);
    assert_eq!(scored.conflicts[0].unit_key, "py_def:score_a");
    assert!(scored.merged_code.contains("return n * 99"));

    // 2. Parameter perturbation rebinds EVOLVE-PARAM and plain constants.
    let param_src = "\
STEP = 2  # EVOLVE-PARAM(step, low=1, high=16, type=int)
BONUS = 5

def compute(n):
    return n * STEP + BONUS
";
    let perturbed = perturb_parameters(
        param_src,
        &BTreeMap::from([
            ("step".to_owned(), serde_json::json!(4)),
            ("BONUS".to_owned(), serde_json::json!(11)),
        ]),
    )
    .expect("perturb_parameters");
    assert_eq!(perturbed.rebound_annotated, vec!["step"]);
    assert_eq!(perturbed.rebound_constants, vec!["BONUS"]);
    assert!(perturbed.unmatched_keys.is_empty());
    assert!(perturbed.source.contains("STEP = 4"));
    assert!(perturbed.source.contains("BONUS = 11"));

    // 3. Aegraph simplify produces runnable simplified Python source with identical semantics.
    let hot_src = "\
def compute(items, scale):
    total = 0
    for x in items:
        factor = scale * 4 + 1
        total += x * factor
    return total
";
    let simplified = apply_aegraph_simplify(hot_src, "compute", "python");
    assert!(
        simplified.simplified,
        "expected aegraph simplify: {simplified:?}"
    );
    assert!(simplified.estimated_cost_delta > 0.0);

    // Execute both original and simplified Python snippets via python3 to prove runnable parity.
    let check_script = format!(
        "{orig}\norig_res = compute([1, 2, 3, 4], 7)\n\n{opt}\nopt_res = compute([1, 2, 3, 4], 7)\nassert orig_res == opt_res, (orig_res, opt_res)\nprint(opt_res)\n",
        orig = hot_src,
        opt = simplified.source
    );
    let out = Command::new("python3")
        .args(["-c", &check_script])
        .output()
        .expect("run python3");
    assert!(
        out.status.success(),
        "simplified python failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "290");
}

#[test]
fn cohesive_presets_coordinate_all_four_axes_and_island_budget() {
    let mut cfg = EvolutionConfig {
        max_iterations: 25,
        ..EvolutionConfig::default()
    };
    cfg.database.num_islands = 5;

    let mk = preset_profile(Preset::MicroKernel, &cfg);
    assert!(mk.bytecode_defaults.enforce_parent_relative_quotas);
    assert_eq!(mk.racing_defaults.paired_abba_repeats, 3);
    assert_eq!(mk.racing_defaults.max_abba_pairs, 12);
    assert!(mk.island_budget.clamped);
    assert_eq!(mk.island_budget.recommended_islands, 2);
    assert!(mk.island_budget.warning.is_some());

    for preset in [Preset::Adaptive, Preset::Breakthrough, Preset::Portfolio] {
        let prof = preset_profile(preset, &cfg);
        assert!(
            !prof.bytecode_defaults.enforce_parent_relative_quotas,
            "{preset:?} should soft-warn bytecode quotas by default"
        );
        assert!(prof.racing_defaults.paired_abba_repeats >= 2);
        assert!(prof.racing_defaults.max_abba_pairs >= 10);
    }

    let bt = preset_profile(Preset::Breakthrough, &cfg);
    assert_eq!(bt.operator_pool.as_slice(), &BREAKTHROUGH_OPERATORS);

    // Budget matching: 40 iters across 4 islands -> 10 iters/island -> not clamped.
    let ok_budget = recommended_islands(40, 4);
    assert!(!ok_budget.clamped);
    assert_eq!(ok_budget.recommended_islands, 4);
    assert!(ok_budget.warning.is_none());

    // Budget mismatch: 18 iters across 4 islands -> 4 iters/island -> clamped to 1 with warning.
    let tight = recommended_islands(18, 4);
    assert!(tight.clamped);
    assert_eq!(tight.recommended_islands, 1);
    assert!(
        tight
            .warning
            .as_deref()
            .is_some_and(|w| w.contains("budget_island_mismatch"))
    );
}

#[test]
fn gepa_scored_merge_preserves_caller_parent_attribution_when_b_wins() {
    let anc = "def f(x):\n    return x\n";
    let pa = "def f(x):\n    return x + 1\n";
    let pb = "def f(x):\n    return x * 2\n";
    let out = gepa_three_way_merge_scored(anc, pa, 1.0, pb, 5.0, "python");
    assert!(out.merged_code.contains("x * 2"));
    assert_eq!(out.conflicts.len(), 1);
    assert_eq!(out.conflicts[0].chosen_branch, "parent_b");
    assert!(out.conflicts[0].branch_a_snippet.contains("x + 1"));
    assert!(out.conflicts[0].branch_b_snippet.contains("x * 2"));
    assert!(out.grafted_from_b.iter().any(|u| u.contains("f")));
    assert!(out.grafted_from_a.is_empty());
    assert!(out.provenance.iter().any(|p| p.source == "parent_b"));
}

#[test]
fn gepa_filter_ancestors_rejects_ancestor_pairs_and_selects_disjoint_pareto_triplet() {
    let empty_files = BTreeMap::new();
    let seed = "def alpha(x):\n    return x + 1\n\ndef beta(x):\n    return x + 2\n";
    let branch_a = "def alpha(x):\n    return x * 10\n\ndef beta(x):\n    return x + 2\n";
    let branch_a_child = "def alpha(x):\n    return x * 20\n\ndef beta(x):\n    return x + 2\n";
    let branch_b = "def alpha(x):\n    return x + 1\n\ndef beta(x):\n    return x * 30\n";

    let cands = vec![
        LineageCandidate {
            id: "seed".to_owned(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            score: 1.0,
            code: seed,
            candidate_files: &empty_files,
            language: "python",
            is_pareto: false,
        },
        LineageCandidate {
            id: "a".to_owned(),
            parent_id: Some("seed".to_owned()),
            secondary_parent_ids: Vec::new(),
            score: 5.0,
            code: branch_a,
            candidate_files: &empty_files,
            language: "python",
            is_pareto: false,
        },
        LineageCandidate {
            id: "a_child".to_owned(),
            parent_id: Some("a".to_owned()),
            secondary_parent_ids: Vec::new(),
            score: 9.0,
            code: branch_a_child,
            candidate_files: &empty_files,
            language: "python",
            is_pareto: true,
        },
        LineageCandidate {
            id: "b".to_owned(),
            parent_id: Some("seed".to_owned()),
            secondary_parent_ids: Vec::new(),
            score: 8.0,
            code: branch_b,
            candidate_files: &empty_files,
            language: "python",
            is_pareto: true,
        },
    ];

    let triplet = select_gepa_merge_triplet(&cands).expect("must find non-ancestor Pareto triplet");
    assert_eq!(
        triplet.ancestor_idx, 0,
        "common strictly weaker ancestor is seed"
    );
    assert_eq!(triplet.parent_a_idx, 2, "parent_a must be Pareto a_child");
    assert_eq!(triplet.parent_b_idx, 3, "parent_b must be Pareto b");
    assert!(triplet.both_pareto);
    assert!(triplet.is_true_common_ancestor);
    assert_eq!(triplet.conflict_count, 0);
    assert!(triplet.disjoint_units >= 2);
}

#[tokio::test]
async fn supernet_lightweight_fast_path_and_vary_candidate_branch_staging() {
    let (dir, _guard) = temp_dir("vary-candidate");
    let entry_path = dir.join("solve.py");
    let seed_code = "\
SCALE = 2  # EVOLVE-PARAM(scale, low=1, high=16, type=int)

def alpha(x):
    return x + 1

def beta(items, k):
    total = 0
    for v in items:
        factor = k * 4 + 1
        total += v * factor
    return total * SCALE
";
    std::fs::write(&entry_path, seed_code).expect("write seed");

    let mut cfg = EvolutionConfig {
        state_dir: dir.join(".state"),
        workspace_dir: dir.clone(),
        initial_program: Some(entry_path.clone()),
        run_name: Some("vary-stage".to_owned()),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    cfg.database.disable_novelty_gate = true;
    let handle = EngineHandle::init_run(cfg).await.expect("init");

    // 1. Default Supernet mode is LightweightBandit: skips EBR gradient calibration + SXM,
    //    while updating automaton, ticket-bound dag_policy, and strategy_space.
    let seed = mk_proposal(seed_code, VariationOpKind::Seed, None, 0, Some("base"));
    let sc = handle
        .evaluate_and_commit(seed.clone(), Some(mk_report(seed.id, EvalTier::Full, 1.0)))
        .await
        .expect("commit seed");
    let t1 = handle.next_task().await.expect("ticket 1");
    let mut pa = mk_proposal(
        &seed_code.replace("return x + 1", "return x * 5"),
        VariationOpKind::Diff,
        Some(sc.candidate_id),
        0,
        Some("alpha_opt"),
    );
    pa.ticket_id = Some(t1.ticket_id);
    let ca = handle
        .evaluate_and_commit(pa.clone(), Some(mk_report(pa.id, EvalTier::Fast, 4.0)))
        .await
        .expect("commit pa");
    let t2 = handle.next_task().await.expect("ticket 2");
    let mut pb = mk_proposal(
        &seed_code.replace("return total * SCALE", "return (total + 3) * SCALE"),
        VariationOpKind::Diff,
        Some(sc.candidate_id),
        0,
        Some("beta_opt"),
    );
    pb.ticket_id = Some(t2.ticket_id);
    let cb = handle
        .evaluate_and_commit(pb.clone(), Some(mk_report(pb.id, EvalTier::Fast, 3.5)))
        .await
        .expect("commit pb");

    let insp = handle.supernet_inspection().await;
    assert_eq!(insp.mode, TrueSupernetMode::LightweightBandit);
    assert_eq!(insp.ebr_updates, 0);
    assert_eq!(insp.sxm_assigned_count, 0);
    assert!(insp.dag_policy_updates >= 2);
    assert!(insp.asg_state_count >= 2);
    assert!(insp.strategy_candidate_count >= 3);

    // 2. Materialize branch 0 and test VaryCandidate staging for all 3 modes!
    let co = handle
        .checkout_branch(BranchCheckoutRequest {
            branch_index: 0,
            island_id: Some(IslandId::new(0)),
            origin: BranchOrigin::New,
            direction_id: None,
            baseline_mode: None,
            parent_candidate_id: Some(ca.candidate_id),
            reset_to_base: true,
        })
        .await
        .expect("checkout branch 0");
    let wt = co.worktree_path;

    // 2a. `gepa_merge` mode stages disjoint merge directly into branch 0 with exact lineage!
    let gepa_rec = handle
        .execute_supernet_action(SupernetActionRequest {
            action: SupernetActionKind::VaryCandidate,
            run_id: None,
            slot: None,
            payload: serde_json::json!({
                "mode": "gepa_merge",
                "write_to_branch": 0
            }),
        })
        .await
        .expect("vary gepa_merge");
    assert!(gepa_rec.ok, "gepa_merge should succeed: {gepa_rec:?}");
    assert_eq!(
        gepa_rec.detail["parent_a_id"].as_str(),
        Some(ca.candidate_id.to_string().as_str())
    );
    assert_eq!(
        gepa_rec.detail["parent_b_id"].as_str(),
        Some(cb.candidate_id.to_string().as_str())
    );
    assert_eq!(
        gepa_rec.detail["ancestor_id"].as_str(),
        Some(sc.candidate_id.to_string().as_str())
    );
    assert!(
        gepa_rec.detail["conflicts"]
            .as_array()
            .is_some_and(Vec::is_empty)
    );
    let staged_gepa = std::fs::read_to_string(wt.join("solve.py")).expect("read staged gepa");
    assert!(
        staged_gepa.contains("return x * 5") && staged_gepa.contains("return (total + 3) * SCALE")
    );

    // 2b. `perturb_params` mode rebinds EVOLVE-PARAM and stages into branch 0!
    let pert_rec = handle
        .execute_supernet_action(SupernetActionRequest {
            action: SupernetActionKind::VaryCandidate,
            run_id: None,
            slot: None,
            payload: serde_json::json!({
                "mode": "perturb_params",
                "candidate_id": sc.candidate_id.to_string(),
                "params": { "scale": 9 },
                "write_to_branch": 0
            }),
        })
        .await
        .expect("vary perturb_params");
    assert!(pert_rec.ok, "perturb_params should succeed: {pert_rec:?}");
    let staged_pert = std::fs::read_to_string(wt.join("solve.py")).expect("read staged perturb");
    assert!(staged_pert.contains("SCALE = 9"));

    // 2c. `aegraph_simplify` mode hoists loop-invariant factor and stages into branch 0!
    let ae_rec = handle
        .execute_supernet_action(SupernetActionRequest {
            action: SupernetActionKind::VaryCandidate,
            run_id: None,
            slot: None,
            payload: serde_json::json!({
                "mode": "aegraph_simplify",
                "candidate_id": sc.candidate_id.to_string(),
                "function_name": "beta",
                "write_to_branch": 0
            }),
        })
        .await
        .expect("vary aegraph_simplify");
    assert!(ae_rec.ok, "aegraph_simplify should succeed: {ae_rec:?}");
    let staged_ae = std::fs::read_to_string(wt.join("solve.py")).expect("read staged aegraph");
    assert!(
        staged_ae.find("factor = ").unwrap_or(usize::MAX)
            < staged_ae.find("for v in items:").unwrap_or(0),
        "aegraph_simplify must hoist factor before loop:\n{staged_ae}"
    );
}
