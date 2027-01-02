//! Integration tests for `brachis_core::reformulate` and `brachis_core::eqsat`.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use brachis_core::eqsat::{
    CandidateRewriteRule, CostTarget, EqSatConfig, EqSatOptimizer, IntervalBound, MAX_ITER_LIMIT,
    MAX_NODE_LIMIT, MAX_TIME_LIMIT_MS, builtin_rules, dag_cost, verify_and_compile_rule,
};
use brachis_core::reformulate::{
    CandidateSource, EvaluatorInspector, EvaluatorSourceKind, MAX_DIGEST_SUMMARY_CHARS,
    MorphismQuery, ReformulationCatalog, ReformulationMorphismKind, ResidualClusterStat,
    SourceLang, VerifiedPrimitiveBank, mdl_compression_utility,
};
use brachis_core::selection::BottleneckItem;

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

    let xor_or_report = optimizer
        .optimize("(xor (or a b) b)")
        .expect("keep xor-or free of bitwise NOT");
    assert_eq!(xor_or_report.optimized_sexpr, "(xor (or a b) b)");
    assert_eq!(xor_or_report.python_code, "((a | b) ^ b)");
    assert!((xor_or_report.input_cost - 3.2).abs() < 1e-6);
    assert!((xor_or_report.optimized_cost - 3.2).abs() < 1e-6);
    assert!(xor_or_report.cost_delta.abs() < 1e-9);

    let and_not_report = optimizer
        .optimize("(and a (not b))")
        .expect("rewrite and-not to xor-or under CPythonBigInt");
    assert_eq!(and_not_report.optimized_sexpr, "(xor (or a b) b)");
    assert_eq!(and_not_report.python_code, "((a | b) ^ b)");
    assert!((and_not_report.input_cost - 3.8).abs() < 1e-6);
    assert!((and_not_report.optimized_cost - 3.2).abs() < 1e-6);
    assert!((and_not_report.cost_delta - 0.6).abs() < 1e-6);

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
    assert!((mul_report.input_cost - 7.2).abs() < 1e-6);
    assert!((mul_report.optimized_cost - 1.7).abs() < 1e-6);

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
    assert_eq!(
        clear_rep.rust_code,
        "{ let _v: i64 = mask; (_v & _v.wrapping_sub(1)) }"
    );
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
    use brachis_core::eqsat::{KernelExpr, eval_expr};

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
        let lhs: KernelExpr = rep.input_sexpr.parse().expect("parse lhs");
        let rhs: KernelExpr = rep.optimized_sexpr.parse().expect("parse rhs");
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

fn assert_py_oracle(orig: &str, opt: &str, call_expr: &str) {
    let driver = "import sys\n\
orig_src, opt_src, expr = sys.argv[1], sys.argv[2], sys.argv[3]\n\
ns_orig, ns_opt = {}, {}\n\
exec(compile(orig_src, '<orig>', 'exec'), ns_orig)\n\
exec(compile(opt_src, '<opt>', 'exec'), ns_opt)\n\
r_orig = eval(expr, ns_orig)\n\
r_opt = eval(expr, ns_opt)\n\
assert r_orig == r_opt, f'{expr}: orig={r_orig!r} opt={r_opt!r}\\n---OPT---\\n{opt_src}'\n";
    let out = std::process::Command::new("python3")
        .args(["-c", driver, orig, opt, call_expr])
        .output()
        .expect("spawn python3");
    assert!(
        out.status.success(),
        "python3 oracle failed for {call_expr}:\nstdout: {}\nstderr: {}\n---OPT---\n{opt}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

fn assert_py_exec(code: &str, result_expr: &str, expected_repr: &str) {
    let driver = "import sys\n\
code, expr, expected = sys.argv[1], sys.argv[2], sys.argv[3]\n\
ns = {}\n\
exec(compile(code, '<gen>', 'exec'), ns)\n\
got = repr(eval(expr, ns))\n\
assert got == expected, f'{expr}: got={got} expected={expected}\\n---CODE---\\n{code}'\n";
    let out = std::process::Command::new("python3")
        .args(["-c", driver, code, result_expr, expected_repr])
        .output()
        .expect("spawn python3");
    assert!(
        out.status.success(),
        "python3 exec failed for {result_expr}:\nstdout: {}\nstderr: {}\n---CODE---\n{code}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

struct TempBinDir(std::path::PathBuf);
impl TempBinDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "evolve_eqsat_oracle_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}
impl Drop for TempBinDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_rustc_oracle(tag: &str, src: &str, expected_stdout: &str) {
    let tmp = TempBinDir::new(tag);
    let rs_path = tmp.0.join("main.rs");
    let bin_path = tmp.0.join("main_bin");
    std::fs::write(&rs_path, src).expect("write rs oracle");
    let compile = std::process::Command::new("rustc")
        .args([
            "--edition=2021",
            "-D",
            "warnings",
            "-A",
            "unused_parens",
            rs_path.to_str().expect("rs path"),
            "-o",
            bin_path.to_str().expect("bin path"),
        ])
        .output()
        .expect("spawn rustc");
    assert!(
        compile.status.success(),
        "rustc failed for {tag}:\nstderr:\n{}\n---SRC---\n{src}",
        String::from_utf8_lossy(&compile.stderr),
    );
    let run = std::process::Command::new(&bin_path)
        .output()
        .expect("run compiled oracle");
    assert!(
        run.status.success(),
        "compiled binary {tag} failed:\nstderr:\n{}",
        String::from_utf8_lossy(&run.stderr),
    );
    let got = String::from_utf8_lossy(&run.stdout);
    assert_eq!(
        got.trim(),
        expected_stdout.trim(),
        "oracle stdout mismatch for {tag}"
    );
}

#[test]
fn p0_licm_never_hoists_loop_carried_accumulator_python_oracle() {
    use brachis_core::eqsat::{
        AegraphLang, ElaborationConfig, elaborate_aegraph, lift_function_from_source,
    };

    let orig = "\
def sum_scaled(n: int, k: int) -> int:
    acc = 0
    for i in range(n):
        t = k * 4
        acc = acc + t
    return acc
";
    let rep = elaborate_aegraph(
        &lift_function_from_source(orig, "sum_scaled", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    let o = &rep.optimized_source;
    let lp = o.find("for i in range(n):").expect("loop");
    assert!(
        !o[..lp].contains("acc + t"),
        "must not hoist accumulator:\n{o}"
    );
    assert_py_oracle(orig, o, "sum_scaled(5, 3)");
    assert_py_oracle(orig, o, "sum_scaled(0, 3)");
    assert_py_oracle(orig, o, "sum_scaled(1, -2)");
    assert_py_oracle(orig, o, "sum_scaled(10, 0)");

    // Mutual loop-carried cycle and read-before-write must also stay in-loop.
    let cycle_orig = "\
def mutual(n: int) -> int:
    a = 1
    b = 2
    for i in range(n):
        a = b + 1
        b = a + 1
    return a + b
";
    let cycle_rep = elaborate_aegraph(
        &lift_function_from_source(cycle_orig, "mutual", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    let co = &cycle_rep.optimized_source;
    let clp = co.find("for i in range(n):").expect("cycle loop");
    assert!(
        !co[..clp].contains("b + 1") && !co[..clp].contains("a + 1"),
        "cycle hoisted:\n{co}"
    );
    assert_py_oracle(cycle_orig, co, "mutual(4)");
    assert_py_oracle(cycle_orig, co, "mutual(0)");

    // Overwriting a pre-initialized variable read in footer must not clobber empty-loop result.
    let empty_orig = "\
def empty_loop(arr, k):
    t = 0
    for x in arr:
        t = k * 4
    return t
";
    let empty_rep = elaborate_aegraph(
        &lift_function_from_source(empty_orig, "empty_loop", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert_py_oracle(empty_orig, &empty_rep.optimized_source, "empty_loop([], 3)");
    assert_py_oracle(
        empty_orig,
        &empty_rep.optimized_source,
        "empty_loop([1, 2], 3)",
    );
}

#[test]
fn p0_gvn_scopes_python_if_elif_else_and_kills_branch_mutations_oracle() {
    use brachis_core::eqsat::{
        AegraphLang, ElaborationConfig, elaborate_aegraph, lift_function_from_source,
    };

    let leak = "\
def gvn_leak(arr, x, k, flag):
    a = 0
    out = []
    for i in arr:
        if flag:
            a = x + k
        b = x + k
        out.append(b)
    return out
";
    let rep = elaborate_aegraph(
        &lift_function_from_source(leak, "gvn_leak", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert_py_oracle(leak, &rep.optimized_source, "gvn_leak([1], 10, 5, False)");
    assert_py_oracle(leak, &rep.optimized_source, "gvn_leak([1], 10, 5, True)");

    let elif_else = "\
def gvn_arms(x, k, mode):
    a = 0
    b = 0
    if mode == 1:
        a = x + k
    elif mode == 2:
        b = x + k
    else:
        a = 7
    c = x + k
    return (a, b, c)
";
    let rep2 = elaborate_aegraph(
        &lift_function_from_source(elif_else, "gvn_arms", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    for m in [0, 1, 2] {
        assert_py_oracle(
            elif_else,
            &rep2.optimized_source,
            &format!("gvn_arms(10, 5, {m})"),
        );
    }

    let kill_in_branch = "\
def gvn_kill(x, k, flag):
    a = x + k
    if flag:
        x = 99
    b = x + k
    return (a, b)
";
    let rep3 = elaborate_aegraph(
        &lift_function_from_source(kill_in_branch, "gvn_kill", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert_py_oracle(
        kill_in_branch,
        &rep3.optimized_source,
        "gvn_kill(10, 5, True)",
    );
    assert_py_oracle(
        kill_in_branch,
        &rep3.optimized_source,
        "gvn_kill(10, 5, False)",
    );

    let pre_leak = "\
def pre_if_leak(arr, x, k, flag):
    a = 0
    if flag:
        a = x + k
    out = []
    for i in arr:
        b = x + k
        out.append(b)
    return out
";
    let rep4 = elaborate_aegraph(
        &lift_function_from_source(pre_leak, "pre_if_leak", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert_py_oracle(
        pre_leak,
        &rep4.optimized_source,
        "pre_if_leak([1, 2], 10, 5, False)",
    );
    assert_py_oracle(
        pre_leak,
        &rep4.optimized_source,
        "pre_if_leak([1, 2], 10, 5, True)",
    );

    let loop_mut = "\
def pre_loop_kill(arr, x, k):
    a = x + k
    out = []
    for y in arr:
        b = x + k
        out.append(b)
        x = y
    return (a, out)
";
    let rep5 = elaborate_aegraph(
        &lift_function_from_source(loop_mut, "pre_loop_kill", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert_py_oracle(
        loop_mut,
        &rep5.optimized_source,
        "pre_loop_kill([1, 2, 3], 10, 5)",
    );
}

#[test]
fn p0_licm_forbids_speculative_trapping_expressions_oracle() {
    use brachis_core::eqsat::{
        AegraphLang, ElaborationConfig, elaborate_aegraph, lift_function_from_source,
    };

    let div_cond = "\
def safe_div(arr, d):
    out = []
    for x in arr:
        if d != 0:
            t = 100 // d
            out.append(x + t)
    return out
";
    let rep = elaborate_aegraph(
        &lift_function_from_source(div_cond, "safe_div", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    let lp = rep.optimized_source.find("for x in arr:").expect("loop");
    assert!(
        !rep.optimized_source[..lp].contains("100 // d"),
        "div hoisted:\n{}",
        rep.optimized_source
    );
    assert_py_oracle(div_cond, &rep.optimized_source, "safe_div([1, 2], 0)");
    assert_py_oracle(div_cond, &rep.optimized_source, "safe_div([], 0)");
    assert_py_oracle(div_cond, &rep.optimized_source, "safe_div([1, 2], 4)");

    let inline_div = "\
def safe_div_inline(arr, d):
    out = []
    for x in arr:
        if d != 0:
            out.append(x + (100 // d))
    return out
";
    let rep_in = elaborate_aegraph(
        &lift_function_from_source(inline_div, "safe_div_inline", AegraphLang::Python)
            .expect("lift"),
        &ElaborationConfig::default(),
    );
    assert_py_oracle(
        inline_div,
        &rep_in.optimized_source,
        "safe_div_inline([], 0)",
    );
    assert_py_oracle(
        inline_div,
        &rep_in.optimized_source,
        "safe_div_inline([1, 2], 0)",
    );
    assert_py_oracle(
        inline_div,
        &rep_in.optimized_source,
        "safe_div_inline([1, 2], 5)",
    );

    let var_shift = "\
def safe_shift(arr, k):
    out = []
    for x in arr:
        m = (1 << k) - 1
        out.append(x & m)
    return out
";
    let rep_sh = elaborate_aegraph(
        &lift_function_from_source(var_shift, "safe_shift", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert_py_oracle(var_shift, &rep_sh.optimized_source, "safe_shift([], -1)");
    assert_py_oracle(
        var_shift,
        &rep_sh.optimized_source,
        "safe_shift([7, 15], 3)",
    );

    let trap_misc = "\
def safe_misc(arr, tbl, k, flag):
    out = []
    for x in arr:
        a = tbl[0]
        b = len(tbl)
        if flag:
            out.append(x + a + b + k)
    return out
";
    let rep_misc = elaborate_aegraph(
        &lift_function_from_source(trap_misc, "safe_misc", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert_py_oracle(
        trap_misc,
        &rep_misc.optimized_source,
        "safe_misc([], None, 1, False)",
    );
    assert_py_oracle(
        trap_misc,
        &rep_misc.optimized_source,
        "safe_misc([1, 2], [5], 3, True)",
    );

    let cond_alias = "\
def safe_alias(arr, out, d):
    for x in arr:
        if d != 0:
            out.append(x)
    return out
";
    let rep_al = elaborate_aegraph(
        &lift_function_from_source(cond_alias, "safe_alias", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert_py_oracle(
        cond_alias,
        &rep_al.optimized_source,
        "safe_alias([], None, 0)",
    );
    assert_py_oracle(
        cond_alias,
        &rep_al.optimized_source,
        "safe_alias([1, 2], None, 0)",
    );
    assert_py_oracle(
        cond_alias,
        &rep_al.optimized_source,
        "safe_alias([1, 2], [], 1)",
    );
}

#[test]
fn p0_rust_reassignment_and_cond_scope_rustc_oracle() {
    use brachis_core::eqsat::{
        AegraphLang, ElaborationConfig, elaborate_aegraph, lift_function_from_source,
    };

    let rs_best = "\
fn find_best(arr: &[i64]) -> i64 {
    let mut best: i64 = 0;
    for &x in arr {
        best = x + 1;
    }
    best
}";
    let rep_best = elaborate_aegraph(
        &lift_function_from_source(rs_best, "find_best", AegraphLang::Rust).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        rep_best.optimized_source.contains("let mut best: i64 = 0;")
            && !rep_best.optimized_source.contains("let best = x + 1;"),
        "unexpected rust rewrite:\n{}",
        rep_best.optimized_source
    );

    let rs_if = "\
fn branch_gvn(x: i64, k: i64, flag: bool) -> i64 {
    let mut out: i64 = 0;
    if flag {
        let a = x + k;
        out += a;
    } else {
        let b = x + k;
        out += b;
    }
    let c = x + k;
    out + c
}";
    let rep_if = elaborate_aegraph(
        &lift_function_from_source(rs_if, "branch_gvn", AegraphLang::Rust).expect("lift"),
        &ElaborationConfig::default(),
    );

    let rs_div = "\
fn guard_div(arr: &[i64], d: i64) -> i64 {
    let mut out: i64 = 0;
    for &x in arr {
        if d != 0 {
            let t = 100 / d;
            out += x + t;
        }
    }
    out
}";
    let rep_div = elaborate_aegraph(
        &lift_function_from_source(rs_div, "guard_div", AegraphLang::Rust).expect("lift"),
        &ElaborationConfig::default(),
    );

    let rs_outer = "\
fn outer_write(arr: &[i64], k: i64) -> i64 {
    let mut t: i64 = 0;
    for &_x in arr {
        t = k * 4;
    }
    t
}";
    let rep_outer = elaborate_aegraph(
        &lift_function_from_source(rs_outer, "outer_write", AegraphLang::Rust).expect("lift"),
        &ElaborationConfig::default(),
    );

    let harness = format!(
        "{}\n{}\n{}\n{}\nfn main() {{\n    println!(\"{{}},{{}},{{}},{{}},{{}},{{}},{{}},{{}}\",\n        find_best(&[3, 7, 2]), find_best(&[]),\n        branch_gvn(10, 5, true), branch_gvn(10, 5, false),\n        guard_div(&[1, 2], 0), guard_div(&[1, 2], 4),\n        outer_write(&[], 3), outer_write(&[1], 3));\n}}\n",
        rep_best.optimized_source,
        rep_if.optimized_source,
        rep_div.optimized_source,
        rep_outer.optimized_source,
    );
    run_rustc_oracle("rust_aegraph", &harness, "3,0,30,30,0,53,0,12");
}

#[test]
fn p0_repl_body_respects_token_boundaries_python_oracle() {
    use brachis_core::eqsat::{
        AegraphLang, ElaborationConfig, elaborate_aegraph, lift_function_from_source,
    };

    let orig = "\
def alias_collision(arr):
    out = []
    my_out = []
    for x in arr:
        out.append(x)
        my_out.append(x + 1)
    return (out, my_out)
";
    let rep = elaborate_aegraph(
        &lift_function_from_source(orig, "alias_collision", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    let o = &rep.optimized_source;
    assert!(
        o.contains("_out_append(x)"),
        "expected alias for out.append:\n{o}"
    );
    assert!(
        (o.contains("my_out.append(x + 1)") || o.contains("_my_out_append(x + 1)"))
            && !o.contains("my__out_append"),
        "corrupted my_out:\n{o}"
    );
    assert_py_oracle(orig, o, "alias_collision([1, 2, 3])");
}

#[test]
fn p2_pure_return_extraction_eqsat_writeback_and_no_neg_zero() {
    use brachis_core::eqsat::{
        AegraphLang, ElaborationConfig, elaborate_aegraph, lift_function_from_source,
    };

    let div_fn = "def pure_signed_div_shift(a):\n    return (a * 2) // 2\n";
    let div_rep = elaborate_aegraph(
        &lift_function_from_source(div_fn, "pure_signed_div_shift", AegraphLang::Python)
            .expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        div_rep.extracted_exprs.iter().any(|e| e == "(a * 2) // 2"),
        "expected pure return expr extracted: {:?}",
        div_rep.extracted_exprs
    );
    assert!(
        !(div_rep.estimated_cost_delta == 0.0 && div_rep.estimated_cost_delta.is_sign_negative())
    );

    let mix_fn = "def mix_bit_kernel(a, b):\n    return (a & ~b)\n";
    let mix_rep = elaborate_aegraph(
        &lift_function_from_source(mix_fn, "mix_bit_kernel", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(mix_rep.extracted_exprs.iter().any(|e| e == "(a & ~b)"));
    assert!(
        mix_rep.optimized_source.contains("((a | b) ^ b)"),
        "expected writeback in optimized_source:\n{}",
        mix_rep.optimized_source
    );
    for (a, b) in [(-5, 3), (12, -7), (0, 0), (255, 170)] {
        assert_py_oracle(
            mix_fn,
            &mix_rep.optimized_source,
            &format!("mix_bit_kernel({a}, {b})"),
        );
    }

    let shift_fn = "def nested_multi_shift(x):\n    return (x << 2) << 3\n";
    let shift_rep = elaborate_aegraph(
        &lift_function_from_source(shift_fn, "nested_multi_shift", AegraphLang::Python)
            .expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        shift_rep
            .extracted_exprs
            .iter()
            .any(|e| e == "(x << 2) << 3")
    );
    assert!(
        shift_rep.optimized_source.contains("(x << 5)"),
        "expected shift coalesce writeback:\n{}",
        shift_rep.optimized_source
    );
    for x in [-3, 0, 7, 1024] {
        assert_py_oracle(
            shift_fn,
            &shift_rep.optimized_source,
            &format!("nested_multi_shift({x})"),
        );
    }

    let rs_shift = "fn nested_multi_shift(x: i64) -> i64 {\n    (x << 2) << 3\n}\n";
    let rs_rep = elaborate_aegraph(
        &lift_function_from_source(rs_shift, "nested_multi_shift", AegraphLang::Rust)
            .expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(rs_rep.extracted_exprs.iter().any(|e| e == "(x << 2) << 3"));
    assert!(
        rs_rep.optimized_source.contains("(x << 5)"),
        "expected rust shift coalesce writeback:\n{}",
        rs_rep.optimized_source
    );
    let harness = format!(
        "{}\nfn main() {{ println!(\"{{}},{{}}\", nested_multi_shift(-3), nested_multi_shift(7)); }}\n",
        rs_rep.optimized_source
    );
    run_rustc_oracle("rust_shift_writeback", &harness, "-96,224");
}

#[test]
fn p0_eqsat_licm_respects_let_binders_python_oracle() {
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });
    let esc_rep = opt
        .optimize("(loop 0 n (let y (add _acc 1) (mul y 3)))")
        .expect("optimize loop with let");
    assert_eq!(
        esc_rep.licm_hoisted_count, 0,
        "must not hoist let-bound y: {esc_rep:?}"
    );
    assert!(
        !esc_rep.python_code.contains("_inv_0"),
        "unexpected hoist: {}",
        esc_rep.python_code
    );

    let mixed_rep = opt
        .optimize("(loop 0 (sub n _acc) (let y (add _acc 1) (add (mul y 3) (mul k 4))))")
        .expect("optimize mixed let loop");
    assert_eq!(
        mixed_rep.licm_hoisted_count, 1,
        "expected only (mul k 4) hoisted: {mixed_rep:?}"
    );
    assert!(!mixed_rep.optimized_sexpr.contains("let _inv_0 (mul y"));
    let wrapped = format!(
        "def run(n, k):\n{}\n    return _acc\n",
        mixed_rep
            .python_code
            .lines()
            .map(|l| format!("    {l}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_py_exec(&wrapped, "run(0, 5)", "0");
    assert_py_exec(&wrapped, "run(23, 5)", "23");
    assert_py_exec(&wrapped, "run(92, 5)", "92");
}

#[test]
fn p0_eqsat_symvar_require_positive_guard() {
    let sym_rule = CandidateRewriteRule {
        name: "pos_div".to_owned(),
        lhs: "(div a 4)".to_owned(),
        rhs: "(shr a 2)".to_owned(),
        require_positive: true,
    };
    let compiled = verify_and_compile_rule(&sym_rule, true).expect("compile sym rule");
    assert!(
        compiled.egglog_source.contains("(IsPos (Var \"a\"))")
            && !compiled.egglog_source.contains("(IsPos pv_a)"),
        "bad egglog guard for SymVar: {}",
        compiled.egglog_source
    );

    let mut opt_signed = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });
    opt_signed
        .add_custom_rule(sym_rule.clone())
        .expect("add rule");
    let unguarded = opt_signed
        .optimize("(div a 4)")
        .expect("optimize unguarded");
    assert_ne!(
        unguarded.optimized_sexpr, "(shr a 2)",
        "SymVar rule must NOT fire when a is not proven positive: {unguarded:?}"
    );

    let mut opt_pos = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        positive_vars: BTreeSet::from(["a".to_owned()]),
        ..EqSatConfig::default()
    });
    opt_pos.add_custom_rule(sym_rule).expect("add rule");
    let guarded = opt_pos.optimize("(div a 4)").expect("optimize guarded");
    assert_eq!(guarded.optimized_sexpr, "(shr a 2)");

    let pat_rule = CandidateRewriteRule {
        name: "pat_pos_div".to_owned(),
        lhs: "(div ?a 4)".to_owned(),
        rhs: "(shr ?a 2)".to_owned(),
        require_positive: true,
    };
    let pat_compiled = verify_and_compile_rule(&pat_rule, true).expect("compile pat rule");
    assert!(pat_compiled.egglog_source.contains("(IsPos pv_a)"));
}

#[test]
fn p0_codegen_rust_types_python_loop_lift_trunc_div_and_zero_norm() {
    use brachis_core::eqsat::{
        KernelExpr, eval_expr, render_python, render_python_cse_with_quota, render_rust,
    };

    // 1. Rust bit ops match signed i64 types with zero E0308/E0689 warnings and right negative semantics.
    let e_pop: KernelExpr = "(add x (popcnt x))".parse().expect("popcnt");
    let e_bl: KernelExpr = "(add x (bit_len x))".parse().expect("bit_len");
    let e_tz: KernelExpr = "(add x (tzcnt x))".parse().expect("tzcnt");
    let e_lsb: KernelExpr = "(add x (lsb_index_plus1 x))".parse().expect("lsb");
    let e_ad: KernelExpr = "(add x (abs_diff x 5))".parse().expect("abs_diff");
    let e_lit: KernelExpr = "(bit_len 5)".parse().expect("bit_len lit");
    let harness = format!(
        "fn f_pop(x: i64) -> i64 {{ {} }}\n\
fn f_bl(x: i64) -> i64 {{ {} }}\n\
fn f_tz(x: i64) -> i64 {{ {} }}\n\
fn f_lsb(x: i64) -> i64 {{ {} }}\n\
fn f_ad(x: i64) -> i64 {{ {} }}\n\
fn f_lit() -> i64 {{ {} }}\n\
fn main() {{ println!(\"{{}},{{}},{{}},{{}},{{}},{{}},{{}},{{}}\", f_pop(-5), f_bl(-5), f_bl(0), f_tz(12), f_tz(0), f_lsb(12), f_ad(-2), f_lit()); }}\n",
        render_rust(&e_pop),
        render_rust(&e_bl),
        render_rust(&e_tz),
        render_rust(&e_lsb),
        render_rust(&e_ad),
        render_rust(&e_lit),
    );
    run_rustc_oracle("rust_bit_ops", &harness, "-3,-2,0,14,64,15,5,3");

    // 2. Non-top-level Loops in render_python and render_python_cse execute with zero SyntaxError.
    for (sexpr, expected) in [
        ("(add 1 (loop 0 0 2))", "1"),
        ("(let x 5 (add x (loop x 0 (add _acc 1))))", "10"),
        ("(gamma 0 (loop 0 1 2) 42)", "42"),
        ("(loop (loop 0 0 5) 0 1)", "0"),
        ("(loop (loop 5 0 2) 0 1)", "5"),
        ("(add (add a b) (add (add a b) (loop 0 0 1)))", "14"),
    ] {
        let expr: KernelExpr = sexpr.parse().expect("parse loop expr");
        let py_code = render_python(&expr);
        let res_expr = if py_code.contains("_acc = ")
            && !py_code.lines().last().unwrap_or("").starts_with('(')
        {
            "_acc"
        } else {
            py_code.lines().last().unwrap_or("0")
        };
        let setup = if res_expr == "_acc" {
            py_code.clone()
        } else {
            let mut lines: Vec<&str> = py_code.lines().collect();
            let last = lines.pop().unwrap_or("0");
            format!("{}\n_res = {last}", lines.join("\n"))
        };
        let target = if res_expr == "_acc" { "_acc" } else { "_res" };
        assert_py_exec(&format!("a = 3\nb = 4\n{setup}"), target, expected);

        let sched = render_python_cse_with_quota(&expr, 16);
        if let Some(cse) = sched.code {
            assert!(
                !cse.contains("while ") || !cse.contains("(while "),
                "invalid inline while: {cse}"
            );
            let mut lines: Vec<&str> = cse.lines().collect();
            let last = lines.pop().unwrap_or("0");
            let cse_exec = if last.starts_with("    ") || last.starts_with("_acc = ") {
                format!("a = 3\nb = 4\n{cse}\n_res = _acc")
            } else {
                format!("a = 3\nb = 4\n{}\n_res = {last}", lines.join("\n"))
            };
            assert_py_exec(&cse_exec, "_res", expected);
        }
    }

    // 3. Truncating Div / Rem match across eval_op_i128, const_fold, render_python, and render_rust.
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });
    let div_e: KernelExpr = "(div a b)".parse().expect("div");
    let rem_e: KernelExpr = "(rem a b)".parse().expect("rem");
    let py_div = render_python(&div_e);
    let py_rem = render_python(&rem_e);
    let mut rs_checks = Vec::new();
    for a in [-100_i128, -7, -6, -1, 0, 1, 6, 7, 100] {
        for b in [-3_i128, -2, -1, 1, 2, 3] {
            let env = BTreeMap::from([("a".to_owned(), a), ("b".to_owned(), b)]);
            let ed = eval_expr(&div_e, &env).expect("eval div");
            let er = eval_expr(&rem_e, &env).expect("eval rem");
            let fd = opt.optimize(&format!("(div {a} {b})")).expect("fold div");
            let fr = opt.optimize(&format!("(rem {a} {b})")).expect("fold rem");
            assert_eq!(
                fd.optimized_sexpr,
                ed.to_string(),
                "const_fold div mismatch at ({a},{b})"
            );
            assert_eq!(
                fr.optimized_sexpr,
                er.to_string(),
                "const_fold rem mismatch at ({a},{b})"
            );
            assert_py_exec(
                &format!("a = {a}\nb = {b}\n_r = {py_div}"),
                "_r",
                &ed.to_string(),
            );
            assert_py_exec(
                &format!("a = {a}\nb = {b}\n_r = {py_rem}"),
                "_r",
                &er.to_string(),
            );
            rs_checks.push(format!(
                "assert_eq!(f_d({a}, {b}), {ed}); assert_eq!(f_r({a}, {b}), {er});"
            ));
        }
    }
    let big_div = format!("a = -(10**30) - 1\nb = 2\n_r = {py_div}");
    assert_py_exec(&big_div, "_r", &format!("-5{}", "0".repeat(29)));
    let rs_div_harness = format!(
        "fn f_d(a: i64, b: i64) -> i64 {{ {} }}\nfn f_r(a: i64, b: i64) -> i64 {{ {} }}\nfn main() {{ {} println!(\"ok\"); }}\n",
        render_rust(&div_e),
        render_rust(&rem_e),
        rs_checks.join("\n"),
    );
    run_rustc_oracle("rust_div_rem", &rs_div_harness, "ok");

    // 4. Zero normalization prevents -0.0 in EqSatReport cost fields.
    let zero_rep = opt.optimize("x").expect("optimize atom");
    for v in [
        zero_rep.input_cost,
        zero_rep.optimized_cost,
        zero_rep.cost_delta,
    ] {
        assert!(
            !(v == 0.0 && v.is_sign_negative()),
            "negative zero detected: {zero_rep:?}"
        );
    }
}

#[test]
fn round3_let_alpha_renaming_top_down_bounds_and_walrus_scope() {
    use brachis_core::eqsat::{KernelExpr, render_python, render_python_cse, render_rust};

    for non_neg in [true, false] {
        let opt = EqSatOptimizer::new(EqSatConfig {
            target: CostTarget::CPythonBigInt,
            non_negative_inputs: non_neg,
            ..EqSatConfig::default()
        });
        let rep = opt
            .optimize("(let x -3 (div x 2))")
            .expect("optimize let neg div");
        assert!(
            !rep.optimized_sexpr.contains("shr "),
            "must not rewrite negative let-bound div to shr (non_neg={non_neg}): {rep:?}"
        );
        let py_stmt = format!("x = 99\n_res = {}", rep.python_code);
        assert_py_exec(&py_stmt, "(_res, x)", "(-1, 99)");
        let rs_harness = format!(
            "fn f(_x: i64) -> i64 {{ {} }}\nfn main() {{ println!(\"{{}}\", f(99)); }}\n",
            rep.rust_code
        );
        run_rustc_oracle(&format!("let_neg_div_{non_neg}"), &rs_harness, "-1");
    }

    let walrus_sexpr = "(add (let x 5 (mul x 2)) (select x 100 200))";
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });
    let rep = opt.optimize(walrus_sexpr).expect("optimize walrus scope");
    assert_py_exec(
        &format!("x = 0\n_res = {}", rep.python_code),
        "(_res, x)",
        "(210, 0)",
    );
    let raw_expr: KernelExpr = walrus_sexpr.parse().expect("parse walrus");
    assert_py_exec(
        &format!("x = 0\n_res = {}", render_python(&raw_expr)),
        "(_res, x)",
        "(210, 0)",
    );
    if let Some(cse) = render_python_cse(&raw_expr) {
        assert_py_exec(&format!("x = 0\n_res = {cse}"), "(_res, x)", "(210, 0)");
    }
    let rs_walrus = format!(
        "fn f(x: i64) -> i64 {{ {} }}\nfn main() {{ println!(\"{{}}\", f(0)); }}\n",
        render_rust(&raw_expr)
    );
    run_rustc_oracle("let_walrus_scope", &rs_walrus, "210");

    let nested_sexpr = "(let x 5 (add x (let x (add x 1) x)))";
    let nested_rep = opt.optimize(nested_sexpr).expect("optimize nested let");
    assert_py_exec(
        &format!("x = 0\n_res = {}", nested_rep.python_code),
        "(_res, x)",
        "(11, 0)",
    );
    let rs_nested = format!(
        "fn f(_x: i64) -> i64 {{ {} }}\nfn main() {{ println!(\"{{}}\", f(0)); }}\n",
        nested_rep.rust_code
    );
    run_rustc_oracle("let_nested_shadow", &rs_nested, "11");

    let sibling_sexpr = "(add (let x 5 (mul x 2)) (let x 7 (mul x 2)))";
    let sibling_expr: KernelExpr = sibling_sexpr.parse().expect("parse sibling");
    assert_py_exec(
        &format!("x = 99\n_res = {}", render_python(&sibling_expr)),
        "(_res, x)",
        "(24, 99)",
    );
    if let Some(cse) = render_python_cse(&sibling_expr) {
        assert_py_exec(&format!("x = 99\n_res = {cse}"), "(_res, x)", "(24, 99)");
    }
}

#[test]
fn round3_datalog_licm_forbids_guarded_and_zero_trip_trapping_hoists() {
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });
    for expr in [
        "(loop 1 _acc (gamma (and _acc y) (div x y) 0))",
        "(loop 1 _acc (gamma (and _acc y) (floordiv x y) 0))",
        "(loop 1 _acc (gamma (and _acc y) (floormod x y) 0))",
        "(loop 1 _acc (gamma (and _acc y) (rem x y) 0))",
        "(loop 1 _acc (gamma (and _acc y) (shl x k) 0))",
    ] {
        let rep = opt.optimize(expr).expect("optimize guarded loop");
        assert_eq!(
            rep.licm_hoisted_count, 0,
            "must not hoist potentially trapping op out of guard in {expr}: {rep:?}"
        );
        let wrapped = format!(
            "def run(x, y, k):\n{}\n    return _acc\n",
            rep.python_code
                .lines()
                .map(|l| format!("    {l}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
        assert_py_exec(&wrapped, "run(10, 0, 1)", "0");
    }
    let zero_trip = opt
        .optimize("(loop 0 n (div x y))")
        .expect("optimize zero trip div");
    assert_eq!(zero_trip.licm_hoisted_count, 0, "{zero_trip:?}");
    let z_wrap = format!(
        "def run(n, x, y):\n{}\n    return _acc\n",
        zero_trip
            .python_code
            .lines()
            .map(|l| format!("    {l}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_py_exec(&z_wrap, "run(0, 10, 0)", "0");

    let rs_guarded = opt
        .optimize("(loop 1 _acc (gamma (and _acc y) (div x y) 0))")
        .expect("optimize rs guarded");
    let rs_harness = format!(
        "fn run(x: i64, y: i64) -> i64 {{ {} }}\nfn main() {{ println!(\"{{}}\", run(10, 0)); }}\n",
        rs_guarded.rust_code
    );
    run_rustc_oracle("guarded_div_zero", &rs_harness, "0");

    // Trap-free subchild inside a guarded trapping op may still be hoisted safely.
    let subchild_rep = opt
        .optimize("(loop 1 _acc (gamma (and _acc y) (div (add a b) y) 0))")
        .expect("optimize guarded subchild");
    assert_eq!(subchild_rep.licm_hoisted_count, 1, "{subchild_rep:?}");
    assert!(subchild_rep.optimized_sexpr.contains("add a b"));
    let sc_wrap = format!(
        "def run(a, b, y):\n{}\n    return _acc\n",
        subchild_rep
            .python_code
            .lines()
            .map(|l| format!("    {l}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_py_exec(&sc_wrap, "run(3, 7, 0)", "0");
}

#[test]
fn round3_aegraph_preinit_multiline_header_and_rust_shadowing() {
    use brachis_core::eqsat::{
        AegraphLang, ElaborationConfig, elaborate_aegraph, lift_function_from_source,
    };

    // 1. Preheader branch zero-init must sit before `pre` and after leading docstring.
    let pre_src = "def preheader_branch(arr, flag):\n    \"\"\"Branch docstring.\"\"\"\n    if flag:\n        acc = 20\n    else:\n        acc = 10\n    for x in arr:\n        acc += x\n    return acc\n";
    let pre_rep = elaborate_aegraph(
        &lift_function_from_source(pre_src, "preheader_branch", AegraphLang::Python)
            .expect("lift preheader_branch"),
        &ElaborationConfig::default(),
    );
    assert_py_oracle(
        pre_src,
        &pre_rep.optimized_source,
        "preheader_branch([1, 2], True)",
    );
    assert_py_oracle(
        pre_src,
        &pre_rep.optimized_source,
        "preheader_branch([1, 2], False)",
    );
    assert_py_exec(
        &pre_rep.optimized_source,
        "(preheader_branch([1, 2], True), preheader_branch.__doc__)",
        "(23, 'Branch docstring.')",
    );

    // 2. Multi-line typed Python header must keep parameter annotations and return type intact.
    let typed_src = "def typed_multiline(\n    arr: list[int],\n    sep: str = '):',\n) -> int:  # typed sum\n    total = 0\n    for x in arr:\n        total += x\n    return total\n";
    let typed_lifted = lift_function_from_source(typed_src, "typed_multiline", AegraphLang::Python)
        .expect("lift typed_multiline");
    assert_eq!(typed_lifted.header_lines.len(), 4);
    let typed_rep = elaborate_aegraph(&typed_lifted, &ElaborationConfig::default());
    assert_py_oracle(
        typed_src,
        &typed_rep.optimized_source,
        "typed_multiline([1, 2, 3])",
    );

    // 3. Rust safe_direct_hoist must not shadow outer `let t = 42;` used in footer.
    let rs_shadow = "fn shadow_hoist(arr: &[i64], a: i64, b: i64) -> i64 {\n    let t = 42;\n    let mut sum = 0;\n    for &x in arr {\n        let t = a + b;\n        sum += x + t;\n    }\n    t + sum\n}\n";
    let rs_rep = elaborate_aegraph(
        &lift_function_from_source(rs_shadow, "shadow_hoist", AegraphLang::Rust)
            .expect("lift shadow_hoist"),
        &ElaborationConfig::default(),
    );
    assert!(
        rs_rep.optimized_source.contains("let _licm_0 = a + b;"),
        "expected fallback _licm_0 hoist:\n{}",
        rs_rep.optimized_source
    );
    let rs_harness = format!(
        "{}\nfn main() {{ println!(\"{{}},{{}}\", shadow_hoist(&[1], 10, 20), shadow_hoist(&[], 10, 20)); }}\n",
        rs_rep.optimized_source
    );
    run_rustc_oracle("rust_shadow_hoist", &rs_harness, "73,42");
}

#[test]
fn round3_floordiv_floormod_counted_loops_i64_min_and_parser_unary() {
    use brachis_core::eqsat::{
        AegraphLang, ElaborationConfig, KernelExpr, elaborate_aegraph, eval_expr,
        lift_function_from_source, normalize_kernel_expr_input, render_python, render_rust,
    };

    // 1. aegraph extracts `a // 3` cleanly and preserves exact Python floor semantics.
    let py_neg_div = "def neg_div3(a):\n    return a // 3\n";
    let py_neg_rep = elaborate_aegraph(
        &lift_function_from_source(py_neg_div, "neg_div3", AegraphLang::Python)
            .expect("lift neg_div3"),
        &ElaborationConfig::default(),
    );
    assert!(py_neg_rep.extracted_exprs.iter().any(|e| e == "a // 3"));
    assert_py_exec(&py_neg_rep.optimized_source, "neg_div3(-1)", "-1");

    // 2. FloorDiv & FloorMod match across parser, eval_expr, const_fold, Python, and Rust.
    let opt_signed = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });
    let fdiv_rep = opt_signed.optimize("a // 3").expect("opt a // 3");
    let fmod_rep = opt_signed.optimize("x % 2").expect("opt x % 2");
    assert_eq!(fdiv_rep.python_code, "(a // 3)");
    assert_eq!(fmod_rep.python_code, "(x % 2)");
    assert_py_exec(
        &format!("a = -1\n_r = {}", fdiv_rep.python_code),
        "_r",
        "-1",
    );
    assert_py_exec(&format!("x = -3\n_r = {}", fmod_rep.python_code), "_r", "1");

    let fdiv_e: KernelExpr = normalize_kernel_expr_input("a // b")
        .expect("norm fdiv")
        .parse()
        .expect("parse fdiv");
    let fmod_e: KernelExpr = normalize_kernel_expr_input("(mod a b)")
        .expect("norm mod")
        .parse()
        .expect("parse mod");
    let mut rs_checks = Vec::new();
    for a in [-100_i128, -7, -6, -3, -1, 0, 1, 3, 6, 7, 100] {
        for b in [-3_i128, -2, -1, 1, 2, 3] {
            let env = BTreeMap::from([("a".to_owned(), a), ("b".to_owned(), b)]);
            let q = eval_expr(&fdiv_e, &env).expect("eval fdiv");
            let r = eval_expr(&fmod_e, &env).expect("eval fmod");
            let fq = opt_signed
                .optimize(&format!("(floordiv {a} {b})"))
                .expect("fold fdiv");
            let fr = opt_signed
                .optimize(&format!("(floormod {a} {b})"))
                .expect("fold fmod");
            assert_eq!(fq.optimized_sexpr, q.to_string());
            assert_eq!(fr.optimized_sexpr, r.to_string());
            assert_py_exec(
                &format!("a = {a}\nb = {b}\n_r = {}", render_python(&fdiv_e)),
                "_r",
                &q.to_string(),
            );
            assert_py_exec(
                &format!("a = {a}\nb = {b}\n_r = {}", render_python(&fmod_e)),
                "_r",
                &r.to_string(),
            );
            rs_checks.push(format!(
                "assert_eq!(fd({a}, {b}), {q}); assert_eq!(fm({a}, {b}), {r});"
            ));
        }
    }
    let rs_floor = format!(
        "fn fd(a: i64, b: i64) -> i64 {{ {} }}\nfn fm(a: i64, b: i64) -> i64 {{ {} }}\nfn main() {{ {} println!(\"ok\"); }}\n",
        render_rust(&fdiv_e),
        render_rust(&fmod_e),
        rs_checks.join("\n"),
    );
    run_rustc_oracle("rust_floordiv_floormod", &rs_floor, "ok");

    // Non-negative bridging enables power-of-two shift/mask for FloorDiv/FloorMod.
    let opt_nonneg = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: true,
        ..EqSatConfig::default()
    });
    assert_eq!(
        opt_nonneg
            .optimize("a // 2")
            .expect("opt nn fdiv")
            .optimized_sexpr,
        "(shr a 1)"
    );
    let fmod_nn = opt_nonneg
        .optimize("x % 2")
        .expect("opt nn fmod")
        .optimized_sexpr;
    assert!(
        fmod_nn == "(and x 1)" || fmod_nn == "(and 1 x)",
        "unexpected fmod_nn: {fmod_nn}"
    );
    assert_eq!(
        opt_signed
            .optimize("a // 2")
            .expect("opt s fdiv")
            .optimized_sexpr,
        "(floordiv a 2)"
    );
    assert_eq!(
        opt_signed
            .optimize("x % 2")
            .expect("opt s fmod")
            .optimized_sexpr,
        "(floormod x 2)"
    );

    // 3. Counted loop lowering terminates for trip counts without `_acc` in `cond`.
    let counted: KernelExpr = "(loop 0 n (add _acc 1))".parse().expect("parse counted");
    let py_counted = render_python(&counted);
    assert!(
        py_counted.contains("for _ in range(max(0, int(n))):"),
        "{py_counted}"
    );
    assert_py_exec(&format!("n = 5\n{py_counted}"), "_acc", "5");
    assert_py_exec(&format!("n = 0\n{py_counted}"), "_acc", "0");
    assert_py_exec(&format!("n = -3\n{py_counted}"), "_acc", "0");
    let rs_counted = format!(
        "fn run(n: i64) -> i64 {{ {} }}\nfn main() {{ println!(\"{{}},{{}},{{}}\", run(5), run(0), run(-3)); }}\n",
        render_rust(&counted)
    );
    run_rustc_oracle("rust_counted_loop", &rs_counted, "5,0,0");

    // 4. Rust i64::MIN, ClearLsb, IsolateLsb compile and evaluate cleanly.
    let c_clear: KernelExpr = "(clear_lsb -9223372036854775808)".parse().expect("clear");
    let c_iso: KernelExpr = "(isolate_lsb -9223372036854775808)".parse().expect("iso");
    let c_neg: KernelExpr = "(neg -9223372036854775808)".parse().expect("neg");
    let rs_min_harness = format!(
        "fn main() {{ let a: i64 = {}; let b: i64 = {}; let c: i64 = {}; println!(\"{{}},{{}},{{}}\", a, b, c); }}\n",
        render_rust(&c_clear),
        render_rust(&c_iso),
        render_rust(&c_neg),
    );
    run_rustc_oracle(
        "rust_i64_min_lsb",
        &rs_min_harness,
        &format!("0,{},{}", i64::MIN, i64::MIN),
    );

    // 5. Parser applies postfix `.method()` before unary prefix `-`.
    assert_eq!(
        normalize_kernel_expr_input("-8.bit_length()").expect("norm unary postfix"),
        "(neg (bit_len 8))"
    );
    assert_eq!(
        normalize_kernel_expr_input("-9223372036854775808").expect("norm i64 min"),
        "-9223372036854775808"
    );
    let neg_bl = opt_signed
        .optimize("-8.bit_length()")
        .expect("opt -8.bit_length()");
    assert_py_exec(&format!("_r = {}", neg_bl.python_code), "_r", "-4");
    let rs_neg_bl = format!(
        "fn main() {{ println!(\"{{}}\", {}); }}\n",
        neg_bl.rust_code
    );
    run_rustc_oracle("rust_neg_bitlen", &rs_neg_bl, "-4");
}

#[test]
fn round4_gvn_purity_negative_trip_preinit_i64_min_word_bits_and_params() {
    use brachis_core::eqsat::{
        AegraphLang, CostTarget, ElaborationConfig, EqSatConfig, EqSatOptimizer, KernelExpr,
        elaborate_aegraph, lift_function_from_source, render_python, render_rust,
    };

    // 1. Container literals and impure calls must never be CSE'd by GVN.
    let list_src = "\
def alias_lists(items):
    a = [0, 0]
    b = [0, 0]
    b[0] = 99
    for x in items:
        a[1] += x
    return (a[0], b[0])
";
    let list_rep = elaborate_aegraph(
        &lift_function_from_source(list_src, "alias_lists", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        !list_rep.optimized_source.contains("b = a"),
        "list literals must not be CSE'd:\n{}",
        list_rep.optimized_source
    );
    assert_py_oracle(list_src, &list_rep.optimized_source, "alias_lists([1, 2])");

    let heap_src = "\
def pop_twice(pq):
    u = heappop(pq)
    v = heappop(pq)
    for _ in range(1):
        pass
    return (u, v, len(pq))
";
    let heap_rep = elaborate_aegraph(
        &lift_function_from_source(heap_src, "pop_twice", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        !heap_rep.optimized_source.contains("v = u"),
        "impure heappop must not be CSE'd:\n{}",
        heap_rep.optimized_source
    );
    let heap_driver = format!(
        "from heapq import heappop\n{}\n_res = pop_twice([10, 20, 30])\n",
        heap_rep.optimized_source
    );
    assert_py_exec(&heap_driver, "_res", "(10, 20, 1)");

    // 2. Counted loop with negative trip count must guard trapping invariants.
    let opt_py = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });
    let neg_trip = opt_py
        .optimize("(loop 0 -5 (floordiv 100 y))")
        .expect("opt neg trip");
    let loop_pos = neg_trip
        .python_code
        .find("for _ in range(")
        .expect("counted loop");
    assert!(
        !neg_trip.python_code[..loop_pos].contains("100 // y"),
        "must not hoist floordiv before negative-trip loop:\n{}",
        neg_trip.python_code
    );
    assert_py_exec(&format!("y = 0\n{}", neg_trip.python_code), "_acc", "0");

    // 3. Pre-initialized conditional container must not hoist method alias.
    let preinit_src = "\
def cond_out(items):
    if items:
        out = []
    for x in items:
        out.append(x)
    return out if items else None
";
    let preinit_rep = elaborate_aegraph(
        &lift_function_from_source(preinit_src, "cond_out", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        !preinit_rep.optimized_source.contains("_out_append"),
        "must not hoist method alias for preinit var:\n{}",
        preinit_rep.optimized_source
    );
    assert_py_oracle(preinit_src, &preinit_rep.optimized_source, "cond_out([])");
    assert_py_oracle(
        preinit_src,
        &preinit_rep.optimized_source,
        "cond_out([4, 5])",
    );

    // 4. Python codegen must never emit Rust `i64::MIN`.
    let min_expr: KernelExpr = "(add x -9223372036854775808)".parse().expect("parse min");
    let min_py = render_python(&min_expr);
    assert!(!min_py.contains("i64::MIN"), "leaked i64::MIN: {min_py}");
    assert_py_exec(
        &format!("x = 1\n_r = {min_py}"),
        "_r",
        "-9223372036854775807",
    );

    // 5. Balanced-paren parameter extraction & skipping i64 rewrites on non-i64 Rust functions.
    let py_tup_lifted = lift_function_from_source(
        "def f(x, d=(1, 2)):\n    for i in x:\n        pass\n    return d\n",
        "f",
        AegraphLang::Python,
    )
    .expect("lift py tuple default");
    assert_eq!(py_tup_lifted.params, vec!["x", "d"]);

    let rs_u64_src = "\
pub fn f(x: u64) -> (u64, u64) {
    let mut acc: u64 = 0;
    for i in 0..4u64 {
        let mask: u64 = (x & x.wrapping_sub(1)) + i;
        acc = acc.wrapping_add(mask);
    }
    (acc, x)
}
";
    let rs_u64_lifted =
        lift_function_from_source(rs_u64_src, "f", AegraphLang::Rust).expect("lift rust u64");
    assert_eq!(rs_u64_lifted.params, vec!["x"]);
    let rs_u64_rep = elaborate_aegraph(&rs_u64_lifted, &ElaborationConfig::default());
    assert!(
        !rs_u64_rep.optimized_source.contains(": i64")
            && !rs_u64_rep.optimized_source.contains("as i64"),
        "must skip i64 rewrites on u64 fn:\n{}",
        rs_u64_rep.optimized_source
    );
    let rs_lib_check = format!(
        "{}\nfn main() {{ println!(\"{{:?}}\", f(6)); }}\n",
        rs_u64_rep.optimized_source
    );
    run_rustc_oracle("rust_u64_skip_rewrites", &rs_lib_check, "(22, 6)");

    // 6. Two's-complement word_popcnt / word_tzcnt vs magnitude popcnt / tzcnt.
    let w_pop_rep = opt_py
        .optimize("(-1_i64 & -1_i64).count_ones()")
        .expect("opt word popcnt");
    assert_py_exec(&format!("_r = {}", w_pop_rep.python_code), "_r", "64");
    let w_tz_zero = opt_py
        .optimize("(0_i64).trailing_zeros()")
        .expect("opt word tzcnt 0");
    assert_py_exec(&format!("_r = {}", w_tz_zero.python_code), "_r", "64");
    let w_tz_neg = opt_py
        .optimize("(-1_i64).trailing_zeros()")
        .expect("opt word tzcnt -1");
    assert_py_exec(&format!("_r = {}", w_tz_neg.python_code), "_r", "0");
    let w_pop_expr: KernelExpr = "(word_popcnt (and -1 -1))".parse().expect("wp");
    let w_tz_expr: KernelExpr = "(word_tzcnt x)".parse().expect("wtz");
    assert_py_exec(&format!("_r = {}", render_python(&w_pop_expr)), "_r", "64");
    assert_py_exec(
        &format!("x = -1\n_r = {}", render_python(&w_tz_expr)),
        "_r",
        "0",
    );
    assert_py_exec(
        &format!("x = 0\n_r = {}", render_python(&w_tz_expr)),
        "_r",
        "64",
    );
    let mag_pop = opt_py.optimize("(-1).bit_count()").expect("opt mag popcnt");
    assert_py_exec(&format!("_r = {}", mag_pop.python_code), "_r", "1");
    let rs_word_bits = format!(
        "fn w_tz(x: i64) -> i64 {{ {} }}\nfn main() {{ println!(\"{{}},{{}},{{}}\", {}, w_tz(-1), w_tz(0)); }}\n",
        render_rust(&w_tz_expr),
        render_rust(&w_pop_expr),
    );
    run_rustc_oracle("rust_word_bits", &rs_word_bits, "64,0,64");

    // 7. `inv_subexprs` hoists `len(arr)` when `arr` is sized, invariant, and unmutated.
    let len_src = "\
def sum_with_len(xs):
    arr = [10, 20, 30]
    total = 0
    for x in xs:
        total += x + len(arr)
    return total
";
    let len_rep = elaborate_aegraph(
        &lift_function_from_source(len_src, "sum_with_len", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    let len_lp = len_rep.optimized_source.find("for x in xs:").expect("loop");
    assert!(
        len_rep.optimized_source[..len_lp].contains("len(arr)"),
        "expected hoisted len(arr):\n{}",
        len_rep.optimized_source
    );
    assert_py_oracle(
        len_src,
        &len_rep.optimized_source,
        "sum_with_len([1, 2, 3])",
    );
    assert_py_oracle(len_src, &len_rep.optimized_source, "sum_with_len([])");
}
