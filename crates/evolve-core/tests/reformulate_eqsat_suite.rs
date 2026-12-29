//! Integration tests for `evolve_core::reformulate` and `evolve_core::eqsat`.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use evolve_core::eqsat::{
    CandidateRewriteRule, CostTarget, EqSatConfig, EqSatOptimizer, IntervalBound, MAX_ITER_LIMIT,
    MAX_NODE_LIMIT, MAX_TIME_LIMIT_MS, builtin_rules, dag_cost, verify_and_compile_rule,
};
use evolve_core::reformulate::{
    CandidateSource, EvaluatorInspector, EvaluatorSourceKind, MAX_DIGEST_SUMMARY_CHARS,
    MorphismQuery, ReformulationCatalog, ReformulationMorphismKind, ResidualClusterStat,
    SourceLang, VerifiedPrimitiveBank, mdl_compression_utility,
};
use evolve_core::selection::BottleneckItem;

#[test]
fn evaluator_inspector_parses_set_cover_python_contract() {
    let src = r#"#!/usr/bin/env python3
FAULT_PROXY_MS = 0.015
CODE_KB_PENALTY = 0.25
TIMEOUT_SECS = 45
BAN_PAT = r"(import\s+socket|subprocess\.Popen)"
BANNED_TOKENS = ["ctypes", "os.system"]

def evaluate_stage1(path):
    return {"stage1": 1.0}

def evaluate_stage2(path):
    return {"minflt": 120, "code_kb": 14.2}

def evaluate_stage3(path):
    # docker run --platform=linux/amd64 image
    weighted_speed = 0.70 * speed_score
    weighted_mem = 0.30 * mem_score
    combined_score = (
        0.65 * throughput_score
        + 0.25 * quality_score
        + 0.10 * fault_score
    )
    return {"combined_score": combined_score}

def evaluate(path):
    return evaluate_stage3(path)
"#;
    let digest = EvaluatorInspector::inspect_source(src);
    assert_eq!(digest.detected_kind, EvaluatorSourceKind::Python);
    assert_eq!(
        digest.cascade_stages,
        vec![
            "evaluate",
            "evaluate_stage1",
            "evaluate_stage2",
            "evaluate_stage3"
        ]
    );
    assert!(
        digest
            .weight_terms
            .iter()
            .any(|t| t.name == "throughput_score" && t.weight == Some(0.65))
    );
    assert!(
        digest
            .weight_terms
            .iter()
            .any(|t| t.name == "speed_score" && t.weight == Some(0.70))
    );
    assert!(
        digest
            .weight_terms
            .iter()
            .any(|t| t.name == "mem_score" && t.weight == Some(0.30))
    );
    assert!(
        digest
            .penalty_constants
            .iter()
            .any(|p| p.name.eq_ignore_ascii_case("fault_proxy_ms") && p.value == Some(0.015))
    );
    assert!(digest.penalty_constants.iter().any(|p| p.name == "minflt"));
    assert!(digest.penalty_constants.iter().any(|p| p.name == "code_kb"));
    assert!(digest.banned_patterns.iter().any(|b| b.contains("socket")));
    assert!(digest.banned_patterns.iter().any(|b| b == "ctypes"));
    assert!(digest.timeout_literals_secs.contains(&45.0));
    assert!(digest.platform_flags.iter().any(|p| p == "linux/amd64"));
    assert!(digest.summary.chars().count() < MAX_DIGEST_SUMMARY_CHARS);
}

#[test]
fn evaluator_inspector_parses_subset_sum_shell_contract() {
    let src = r#"#!/usr/bin/env bash
set -euo pipefail
export BANNED_CMDS="curl|wget"
timeout -k 5s 30s docker run --rm --platform=linux/arm64 subset-sum-eval
# track minflt and FAULT_PROXY_MS=0.02
evaluate_stage1() {
  echo "smoke"
}
evaluate_stage2() {
  echo "full"
}
"#;
    let digest = EvaluatorInspector::inspect_source(src);
    assert_eq!(digest.detected_kind, EvaluatorSourceKind::Shell);
    assert_eq!(
        digest.cascade_stages,
        vec!["evaluate_stage1", "evaluate_stage2"]
    );
    assert!(digest.timeout_literals_secs.contains(&30.0));
    assert!(digest.platform_flags.iter().any(|p| p == "linux/arm64"));
    assert!(digest.banned_patterns.iter().any(|b| b.contains("curl")));
    assert!(
        digest
            .penalty_constants
            .iter()
            .any(|p| p.name == "fault_proxy_ms")
    );
    assert!(digest.penalty_constants.iter().any(|p| p.name == "minflt"));
    assert!(digest.summary.chars().count() < MAX_DIGEST_SUMMARY_CHARS);
}

#[test]
fn reformulation_catalog_triggers_and_sibling_tabu() {
    let catalog = ReformulationCatalog::new();
    assert_eq!(catalog.all_blueprints().len(), 8);

    let bottlenecks = vec![BottleneckItem {
        name: "python_compile_startup".to_owned(),
        ms: 85.0,
        pct: 42.0,
        is_compile_tax: true,
    }];
    let clusters = vec![ResidualClusterStat {
        label: "large_subset_sum_target".to_owned(),
        residual_time_share_pct: 55.0,
        mean_cost_ms: 420.0,
        instance_count: 14,
        predicate: "target > 1000000 and n >= 32".to_owned(),
    }];
    let keywords = vec!["subset-sum".to_owned()];

    let full_query = MorphismQuery {
        bottlenecks: &bottlenecks,
        compile_tax_pct: 42.0,
        residual_clusters: &clusters,
        dead_ends: &[],
        sibling_tabu: &[],
        tried_morphisms: &[],
        problem_keywords: &keywords,
    };
    let ranked = catalog.rank(&full_query);
    assert_eq!(ranked.len(), 8);
    let top_two: BTreeSet<ReformulationMorphismKind> =
        ranked.iter().take(2).map(|r| r.blueprint.kind).collect();
    assert!(top_two.contains(&ReformulationMorphismKind::TieredFastPathShortCircuit));
    assert!(top_two.contains(&ReformulationMorphismKind::MeetInTheMiddleSchroeppelShamir));

    let compile_only_query = MorphismQuery {
        residual_clusters: &[],
        problem_keywords: &[],
        ..full_query
    };
    let compile_ranked = catalog.rank(&compile_only_query);
    assert_eq!(
        compile_ranked[0].blueprint.kind,
        ReformulationMorphismKind::TieredFastPathShortCircuit
    );
    // Every blueprint carries all 4 non-empty typed skeleton slots.
    for entry in &ranked {
        let sk = &entry.blueprint.skeleton;
        assert!(!sk.representation_and_kernelize.is_empty());
        assert!(!sk.fast_short_circuit_and_bound.is_empty());
        assert!(!sk.search_or_dp_core.is_empty());
        assert!(!sk.branching_priority_kernel.is_empty());
    }

    // Sibling Tabu + dead_ends exclude matching directions cleanly.
    let dead_ends = vec!["tiered_fast_path_short_circuit".to_owned()];
    let sibling_tabu = vec!["meet-in-the-middle-schroeppel-shamir".to_owned()];
    let filtered_query = MorphismQuery {
        dead_ends: &dead_ends,
        sibling_tabu: &sibling_tabu,
        ..full_query
    };
    let filtered = catalog.rank(&filtered_query);
    assert_eq!(filtered.len(), 6);
    assert!(
        !filtered
            .iter()
            .any(|r| r.blueprint.kind == ReformulationMorphismKind::TieredFastPathShortCircuit)
    );
    assert!(!filtered
        .iter()
        .any(|r| r.blueprint.kind == ReformulationMorphismKind::MeetInTheMiddleSchroeppelShamir));
}

#[test]
fn primitive_bank_extracts_mdl_abstractions_across_candidates() {
    assert_eq!(mdl_compression_utility(10, 2, 3), 11);
    let candidates = vec![
        CandidateSource {
            candidate_id: "cand-alpha".to_owned(),
            score: 120.0,
            language: SourceLang::Python,
            code: r#"
def clear_covered_bits(mask, drop):
    reduced = (mask | drop) ^ drop
    return ((reduced ^ (reduced - 1)).bit_length() + reduced.bit_count())
"#
            .to_owned(),
        },
        CandidateSource {
            candidate_id: "cand-beta".to_owned(),
            score: 115.0,
            language: SourceLang::Python,
            code: r#"
def strip_active_mask(cur, rem):
    out = (cur | rem) ^ rem
    return ((out ^ (out - 1)).bit_length() + out.bit_count())
"#
            .to_owned(),
        },
        CandidateSource {
            candidate_id: "cand-rust-alpha".to_owned(),
            score: 130.0,
            language: SourceLang::Rust,
            code: r#"
fn mask_delta(left: u64, right: u64) -> u32 {
    let diff = (left | right) ^ right;
    return diff.count_ones() + diff.trailing_zeros();
}
"#
            .to_owned(),
        },
        CandidateSource {
            candidate_id: "cand-rust-beta".to_owned(),
            score: 128.0,
            language: SourceLang::Rust,
            code: r#"
fn drop_bits(state: u64, kill: u64) -> u32 {
    let rem = (state | kill) ^ kill;
    return rem.count_ones() + rem.trailing_zeros();
}
"#
            .to_owned(),
        },
    ];

    let mut bank = VerifiedPrimitiveBank::default();
    let extracted = bank.extract_from_candidates(&candidates);
    assert!(
        extracted.len() >= 2,
        "expected >=2 extracted primitives (Python + Rust), got: {extracted:?}"
    );
    for prim in &extracted {
        assert!(prim.source_candidate_ids.len() >= 2);
        assert!(prim.mdl_utility > 0);
        assert!(prim.body_sexpr.contains("v0"));
    }
    let first_id = extracted[0].id.clone();
    assert!(bank.mark_verified(&first_id, true, Some("unit_ok".to_owned())));
    assert_eq!(bank.verified_primitives().len(), 1);

    // Round-trip SQLite JSON serialization.
    let json = serde_json::to_string(&bank).expect("serialize bank");
    let restored: VerifiedPrimitiveBank = serde_json::from_str(&json).expect("deserialize bank");
    assert_eq!(restored, bank);
}

#[test]
fn eqsat_cpython_rewrites_and_not_and_lsb_bit_len() {
    let mut positive_vars = BTreeSet::new();
    positive_vars.insert("x".to_owned());
    let mut var_bounds = BTreeMap::new();
    var_bounds.insert("x".to_owned(), IntervalBound { lo: 1, hi: 1 << 60 });

    let optimizer = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: true,
        positive_vars,
        var_bounds,
        node_limit: MAX_NODE_LIMIT,
        iter_limit: MAX_ITER_LIMIT,
        time_limit_ms: MAX_TIME_LIMIT_MS,
    });

    let and_not_report = optimizer
        .optimize("(and a (not b))")
        .expect("optimize and-not");
    assert_eq!(and_not_report.optimized_sexpr, "(xor (or a b) b)");
    assert_eq!(and_not_report.python_code, "((a | b) ^ b)");
    assert!((and_not_report.input_cost - 22.0).abs() < 1e-6);
    assert!((and_not_report.optimized_cost - 3.2).abs() < 1e-6);

    let lsb_report = optimizer
        .optimize("(bit_len (and x (sub 0 x)))")
        .expect("optimize lsb bit_len");
    assert_eq!(lsb_report.optimized_sexpr, "(bit_len (xor x (sub x 1)))");
    assert_eq!(lsb_report.python_code, "(x ^ (x - 1)).bit_length()");
    assert!((lsb_report.optimized_cost - 3.0).abs() < 1e-6);
    assert!(lsb_report.optimized_cost < lsb_report.input_cost);

    // Without x > 0 proof, `(bit_len (and x (sub 0 x)))` MUST NOT unsoundly rewrite to xor(x, x-1)!
    let unguarded = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: true,
        positive_vars: BTreeSet::new(),
        var_bounds: BTreeMap::new(),
        node_limit: MAX_NODE_LIMIT,
        iter_limit: MAX_ITER_LIMIT,
        time_limit_ms: MAX_TIME_LIMIT_MS,
    });
    let safe_report = unguarded
        .optimize("(bit_len (and x (sub 0 x)))")
        .expect("optimize unguarded lsb");
    assert_ne!(safe_report.optimized_sexpr, "(bit_len (xor x (sub x 1)))");

    // Verify multiplication strength reduction under CPythonBigInt.
    let mul_report = optimizer.optimize("(mul a 2)").expect("optimize mul 2");
    assert_eq!(mul_report.optimized_sexpr, "(shl a 1)");
    assert!((mul_report.input_cost - 40.0).abs() < 1e-6);
    assert!((mul_report.optimized_cost - 2.0).abs() < 1e-6);

    // Shared-subexpression DAG cost charges identical subexpressions once.
    let shared_expr = "(add (xor a b) (xor a b))".parse().expect("parse expr");
    let cost = dag_cost(&shared_expr, CostTarget::CPythonBigInt);
    assert!((cost - (1.6 + 1.2)).abs() < 1e-6);
}

#[test]
fn eqsat_falsifier_rejects_unsound_rule_quickly_and_accepts_sound_rule() {
    let unsound = CandidateRewriteRule {
        name: "bad-and-or".to_owned(),
        lhs: "(and ?a ?b)".to_owned(),
        rhs: "(or ?a ?b)".to_owned(),
        require_positive: false,
    };
    let start = Instant::now();
    let err = verify_and_compile_rule(&unsound, true).expect_err("must reject unsound rule");
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(err.rule_name, "bad-and-or");
    assert_ne!(err.lhs_val, err.rhs_val);
    assert!(
        elapsed_ms < 20.0,
        "falsifier took {elapsed_ms:.2}ms (expected sub-ms / <20ms debug)"
    );

    let mut opt = EqSatOptimizer::default();
    let report = opt
        .optimize_with_rules("(and a (not b))", std::slice::from_ref(&unsound))
        .expect("optimize with rejected custom rule");
    assert_eq!(report.rejected_custom_rules.len(), 1);
    assert!(report.accepted_custom_rules.is_empty());

    let sound = CandidateRewriteRule {
        name: "double-xor-zero".to_owned(),
        lhs: "(xor ?a (xor ?a ?b))".to_owned(),
        rhs: "?b".to_owned(),
        require_positive: false,
    };
    opt.add_custom_rule(sound)
        .expect("sound rule must pass 4096-valuation falsifier");
    let sound_report = opt
        .optimize("(xor a (xor a b))")
        .expect("optimize double xor");
    assert_eq!(sound_report.optimized_sexpr, "b");
    assert_eq!(sound_report.accepted_custom_rules, vec!["double-xor-zero"]);
    assert!(builtin_rules().len() >= 45);
}

#[test]
fn eqsat_native_word64_lowering_and_rust_codegen() {
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::NativeWord64,
        ..EqSatConfig::default()
    });
    let mul_rep = opt.optimize("(mul x 8)").expect("optimize mul 8");
    assert_eq!(mul_rep.optimized_sexpr, "(shl x 3)");
    assert_eq!(mul_rep.rust_code, "(x << 3)");

    let clear_rep = opt
        .optimize("(and mask (sub mask 1))")
        .expect("optimize clear_lsb");
    assert_eq!(clear_rep.optimized_sexpr, "(clear_lsb mask)");
    assert_eq!(clear_rep.rust_code, "(mask & mask.wrapping_sub(1))");
    assert!(clear_rep.optimized_cost < clear_rep.input_cost);
}

#[test]
fn eqsat_builtin_rule_count_and_custom_positive_rule() {
    assert!(
        builtin_rules().len() >= 60,
        "expected >= 60 verified rules, got {}",
        builtin_rules().len()
    );
    let pos_rule = CandidateRewriteRule {
        name: "pos-lsb-popcnt".to_owned(),
        lhs: "(popcnt (and ?x (sub 0 ?x)))".to_owned(),
        rhs: "1".to_owned(),
        require_positive: true,
    };
    verify_and_compile_rule(&pos_rule, true).expect("positive-guarded rule must pass falsifier");

    let mut pos_vars = BTreeSet::new();
    pos_vars.insert("m".to_owned());
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        positive_vars: pos_vars,
        ..EqSatConfig::default()
    });
    let rep = opt
        .optimize("(popcnt (and m (sub 0 m)))")
        .expect("optimize popcnt isolate_lsb");
    assert_eq!(rep.optimized_sexpr, "1");
    assert_eq!(rep.python_code, "1");
}

#[test]
fn eqsat_preserves_semantics_on_sample_valuations() {
    use evolve_core::eqsat::{KernelLang, eval_expr};

    let mut pos_vars = BTreeSet::new();
    pos_vars.insert("x".to_owned());
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: true,
        positive_vars: pos_vars,
        ..EqSatConfig::default()
    });
    for expr_str in [
        "(and a (not b))",
        "(bit_len (and x (sub 0 x)))",
        "(mul a 8)",
        "(abs_diff a b)",
    ] {
        let rep = opt.optimize(expr_str).expect("optimize");
        let lhs: egg::RecExpr<KernelLang> = rep.input_sexpr.parse().expect("parse lhs");
        let rhs: egg::RecExpr<KernelLang> = rep.optimized_sexpr.parse().expect("parse rhs");
        for a in [0_i128, 1, 5, 12, 255, 1024] {
            for b in [0_i128, 1, 3, 7, 15, 511] {
                for x in [1_i128, 2, 4, 12, 48, 1024] {
                    let mut env = BTreeMap::new();
                    env.insert("a".to_owned(), a);
                    env.insert("b".to_owned(), b);
                    env.insert("x".to_owned(), x);
                    assert_eq!(
                        eval_expr(&lhs, &env),
                        eval_expr(&rhs, &env),
                        "semantic mismatch for {expr_str} -> {} at a={a}, b={b}, x={x}",
                        rep.optimized_sexpr
                    );
                }
            }
        }
    }
}
