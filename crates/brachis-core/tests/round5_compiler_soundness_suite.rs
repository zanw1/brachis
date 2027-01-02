//! Regression suite covering compiler soundness invariants for `eqsat` and `aegraph`:
//! loop-header/zero-trip LICM safety, receiver-typed method-alias hoisting with collision
//! avoidance, `_i` loop-index codegen, nested inner-loop LICM preservation, scoped
//! `positive_vars` / `let`-binder falsification, Rust alpha-renaming, and overflow-safe
//! `abs_diff`.

use std::collections::BTreeSet;
use std::process::Command;

use brachis_core::eqsat::{
    AegraphLang, CandidateRewriteRule, CostTarget, ElaborationConfig, EqSatConfig, EqSatOptimizer,
    KernelExpr, builtin_rules_for_target, elaborate_aegraph, lift_function_from_source,
    normalize_kernel_expr_input, render_python, render_python_cse_with_quota, render_rust,
    verify_and_compile_rule, verify_and_compile_rule_with_positive_vars,
};

fn run_python(script: &str) -> String {
    let out = Command::new("python3")
        .arg("-c")
        .arg(script)
        .output()
        .expect("spawn python3");
    assert!(
        out.status.success(),
        "python3 failed (status={:?}):\nstdout: {}\nstderr: {}\nscript:\n{script}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

fn run_rustc(tag: &str, source: &str) -> String {
    let dir = std::env::temp_dir().join(format!("evolve_r5_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let src_path = dir.join("main.rs");
    let bin_path = dir.join("main_bin");
    std::fs::write(&src_path, source).expect("write temp rust source");
    let comp = Command::new("rustc")
        .args(["--edition", "2024", "-C", "overflow-checks=yes"])
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("spawn rustc");
    assert!(
        comp.status.success(),
        "rustc failed:\nstdout: {}\nstderr: {}\nsource:\n{source}",
        String::from_utf8_lossy(&comp.stdout),
        String::from_utf8_lossy(&comp.stderr)
    );
    let exec = Command::new(&bin_path)
        .output()
        .expect("run compiled binary");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        exec.status.success(),
        "binary failed (status={:?}):\nstdout: {}\nstderr: {}\nsource:\n{source}",
        exec.status,
        String::from_utf8_lossy(&exec.stdout),
        String::from_utf8_lossy(&exec.stderr)
    );
    String::from_utf8_lossy(&exec.stdout).trim().to_owned()
}

#[test]
fn p0_1_safe_direct_hoist_protects_loop_header_and_zero_trip() {
    let header_src = "\
def header_clobber(n):
    out = []
    for i in range(n):
        n = 10 + 4
        out.append(n + i)
    return out
";
    let header_rep = elaborate_aegraph(
        &lift_function_from_source(header_src, "header_clobber", AegraphLang::Python)
            .expect("lift header_clobber"),
        &ElaborationConfig::default(),
    );
    let header_opt = &header_rep.optimized_source;
    let header_prefix = header_opt
        .split("for i in range(n):")
        .next()
        .expect("loop header present");
    assert!(
        !header_prefix
            .lines()
            .any(|l| l.trim_start().starts_with("n = ")),
        "must not hoist `n` above loop header reading `n`:\n{header_opt}"
    );
    assert_eq!(
        run_python(&format!("{header_opt}\nprint(header_clobber(4))")),
        "[14, 15, 16, 17]"
    );
    assert_eq!(
        run_python(&format!("{header_opt}\nprint(header_clobber(3))")),
        "[14, 15, 16]"
    );

    // Zero-trip UnboundLocalError must not be suppressed by direct preheader hoisting.
    let zero_trip_src = "\
def z(items, k):
    for x in items:
        y = k + 1
    return y
";
    let zero_trip_rep = elaborate_aegraph(
        &lift_function_from_source(zero_trip_src, "z", AegraphLang::Python).expect("lift z"),
        &ElaborationConfig::default(),
    );
    let zero_trip_opt = &zero_trip_rep.optimized_source;
    let zero_trip_check = format!(
        "{zero_trip_opt}\ntry:\n    print(z([], 5))\nexcept UnboundLocalError:\n    print('ULE')\nprint(z([9], 5))\n"
    );
    assert_eq!(run_python(&zero_trip_check), "ULE\n6");

    // Pre-loop value visible after zero trips must remain intact in both Python and Rust.
    let pre_visible_src = "\
def pre_vis(items, k):
    y = 99
    for x in items:
        y = k + 1
    return y
";
    let pre_visible_rep = elaborate_aegraph(
        &lift_function_from_source(pre_visible_src, "pre_vis", AegraphLang::Python)
            .expect("lift pre_vis"),
        &ElaborationConfig::default(),
    );
    assert_eq!(
        run_python(&format!(
            "{}\nprint(pre_vis([], 5), pre_vis([1], 5))",
            pre_visible_rep.optimized_source
        )),
        "99 6"
    );
}

#[test]
fn p0_2_method_alias_hoist_known_receivers_and_collision_safety() {
    // Unvalidated parameter receiver must never hoist `sink.append`.
    let param_src = "\
def collect(items, sink):
    for x in items:
        sink.append(x)
    return sink
";
    let param_rep = elaborate_aegraph(
        &lift_function_from_source(param_src, "collect", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        !param_rep.optimized_source.contains("_sink_append"),
        "must not hoist method alias on parameter:\n{}",
        param_rep.optimized_source
    );
    assert_eq!(
        run_python(&format!(
            "{}\nprint(collect([], None), collect([1, 2], []))",
            param_rep.optimized_source
        )),
        "None [1, 2]"
    );

    // Conditional or unconditional reassignment in preheader invalidates known receiver type.
    let cond_reassign_src = "\
def cond_reassign(items, flag):
    out = []
    if flag:
        out = None
    for x in items:
        out.append(x)
    return out
";
    let cond_reassign_rep = elaborate_aegraph(
        &lift_function_from_source(cond_reassign_src, "cond_reassign", AegraphLang::Python)
            .expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        !cond_reassign_rep.optimized_source.contains("_out_append"),
        "must not hoist after conditional reassignment:\n{}",
        cond_reassign_rep.optimized_source
    );
    assert_eq!(
        run_python(&format!(
            "{}\nprint(cond_reassign([], True), cond_reassign([3], False))",
            cond_reassign_rep.optimized_source
        )),
        "None [3]"
    );

    let uncond_reassign_src = "\
def uncond_reassign(items, sink):
    out = []
    out = sink
    for x in items:
        out.append(x)
    return out
";
    let uncond_reassign_rep = elaborate_aegraph(
        &lift_function_from_source(uncond_reassign_src, "uncond_reassign", AegraphLang::Python)
            .expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        !uncond_reassign_rep.optimized_source.contains("_out_append"),
        "must not hoist after unconditional reassignment:\n{}",
        uncond_reassign_rep.optimized_source
    );
    assert_eq!(
        run_python(&format!(
            "{}\nprint(uncond_reassign([], None))",
            uncond_reassign_rep.optimized_source
        )),
        "None"
    );

    // Known list/dict/set literals and constructors hoist safely, including `{ "a:b" }` as set.
    let containers_src = "\
def fill_set(items):
    s = {\"a:b\"}
    for x in items:
        s.add(x)
    return sorted(s)
";
    let containers_rep = elaborate_aegraph(
        &lift_function_from_source(containers_src, "fill_set", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        containers_rep.optimized_source.contains("_s_add = s.add"),
        "set with colon in string literal should still hoist add:\n{}",
        containers_rep.optimized_source
    );
    assert_eq!(
        run_python(&format!(
            "{}\nprint(fill_set(['c', 'd']))",
            containers_rep.optimized_source
        )),
        "['a:b', 'c', 'd']"
    );

    let dict_src = "\
def lookup_all(items):
    d = {\"a\": 1, \"b\": 2}
    total = 0
    for x in items:
        total += d.get(x, 0)
    return total
";
    let dict_rep = elaborate_aegraph(
        &lift_function_from_source(dict_src, "lookup_all", AegraphLang::Python).expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        dict_rep.optimized_source.contains("_d_get = d.get"),
        "dict literal should hoist get:\n{}",
        dict_rep.optimized_source
    );
    assert_eq!(
        run_python(&format!(
            "{}\nprint(lookup_all(['a', 'z', 'b']))",
            dict_rep.optimized_source
        )),
        "3"
    );

    // Existing local and global `_out_append` must never be clobbered.
    let local_collide_src = "\
def collide_local(items):
    out = []
    _out_append = 777
    for x in items:
        out.append(x)
    return (out, _out_append)
";
    let local_collide_rep = elaborate_aegraph(
        &lift_function_from_source(local_collide_src, "collide_local", AegraphLang::Python)
            .expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        local_collide_rep
            .optimized_source
            .contains("_out_append_0 = out.append"),
        "expected non-colliding alias name:\n{}",
        local_collide_rep.optimized_source
    );
    assert_eq!(
        run_python(&format!(
            "{}\nprint(collide_local([1, 2, 3]))",
            local_collide_rep.optimized_source
        )),
        "([1, 2, 3], 777)"
    );

    let global_collide_src = "\
def collide_global(items):
    out = []
    for x in items:
        out.append(x)
    return (out, _out_append)
";
    let global_collide_rep = elaborate_aegraph(
        &lift_function_from_source(global_collide_src, "collide_global", AegraphLang::Python)
            .expect("lift"),
        &ElaborationConfig::default(),
    );
    assert!(
        global_collide_rep
            .optimized_source
            .contains("_out_append_0 = out.append"),
        "expected non-colliding alias for global read:\n{}",
        global_collide_rep.optimized_source
    );
    assert_eq!(
        run_python(&format!(
            "_out_append = 42\n{}\nprint(collide_global([1, 2]))",
            global_collide_rep.optimized_source
        )),
        "([1, 2], 42)"
    );
}

fn run_python_lifted_expr(py_code: &str) -> String {
    let lines: Vec<&str> = py_code.lines().collect();
    let (expr, defs) = lines.split_last().expect("non-empty python code");
    let script = if defs.is_empty() {
        format!("print({expr})")
    } else {
        format!("{}\nprint({expr})", defs.join("\n"))
    };
    run_python(&script)
}

#[test]
fn p0_3_loop_index_binding_and_nested_licm_preservation() {
    let counted: KernelExpr = "(loop 0 5 (add _acc _i))".parse().expect("parse counted");
    let counted_lifted: KernelExpr = "(add 1 (loop 0 5 (add _acc _i)))"
        .parse()
        .expect("parse counted_lifted");
    let while_loop: KernelExpr = "(loop 0 (sub 10 _acc) (add _acc (add _i 1)))"
        .parse()
        .expect("parse while_loop");
    let while_lifted: KernelExpr = "(add 1 (loop 0 (sub 10 _acc) (add _acc (add _i 1))))"
        .parse()
        .expect("parse while_lifted");
    let cse_loop: KernelExpr = "(loop 0 5 (add _acc (add (mul _i 2) (mul _i 2))))"
        .parse()
        .expect("parse cse_loop");

    assert_eq!(
        run_python(&format!("{}\nprint(_acc)", render_python(&counted))),
        "10"
    );
    assert_eq!(
        run_python_lifted_expr(&render_python(&counted_lifted)),
        "11"
    );
    assert_eq!(
        run_python(&format!("{}\nprint(_acc)", render_python(&while_loop))),
        "10"
    );
    assert_eq!(run_python_lifted_expr(&render_python(&while_lifted)), "11");
    assert_eq!(
        run_python(&format!("{}\nprint(_acc)", render_python(&cse_loop))),
        "40"
    );
    if let Some(cse_py) = render_python_cse_with_quota(&cse_loop, 16).code {
        assert_eq!(run_python(&format!("{cse_py}\nprint(_acc)")), "40");
    }

    // Nested 2-level loop must preserve both outer and inner LICM `let _inv_*` hoists.
    let nested_src = "(loop 0 4 (add _acc (add (loop 0 3 (add _acc (add k 1))) (mul m 2))))";
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });
    let nested_rep = opt.optimize(nested_src).expect("optimize nested");
    assert!(
        nested_rep.licm_hoisted_count >= 2,
        "expected >= 2 hoists (outer + inner), got {}: {}",
        nested_rep.licm_hoisted_count,
        nested_rep.optimized_sexpr
    );
    assert!(
        nested_rep.optimized_sexpr.matches("(let _inv_").count() >= 2,
        "inner LICM hoist dropped in optimized sexpr: {}",
        nested_rep.optimized_sexpr
    );
    assert_eq!(
        run_python(&format!(
            "k = 5\nm = 7\n{}\nprint(_acc)",
            nested_rep.python_code
        )),
        "128"
    );

    let rs_src = format!(
        "fn main() {{
    let c: i64 = {};
    let cl: i64 = {};
    let w: i64 = {};
    let wl: i64 = {};
    let cs: i64 = {};
    let k: i64 = 5;
    let m: i64 = 7;
    let nested: i64 = {};
    println!(\"{{c}},{{cl}},{{w}},{{wl}},{{cs}},{{nested}}\");
}}",
        render_rust(&counted),
        render_rust(&counted_lifted),
        render_rust(&while_loop),
        render_rust(&while_lifted),
        render_rust(&cse_loop),
        nested_rep.rust_code
    );
    assert_eq!(run_rustc("p0_3", &rs_src), "10,11,10,11,40,128");
}

#[test]
fn p1_12_positive_vars_let_scope_rust_alpha_rename_and_abs_diff() {
    let pos_x = BTreeSet::from(["x".to_owned()]);

    // Rule referencing only `x` passes and emits `(IsPos pv_x)`.
    let rule_x = CandidateRewriteRule {
        name: "pos_x_div".to_owned(),
        lhs: "(div ?x 4)".to_owned(),
        rhs: "(shr ?x 2)".to_owned(),
        require_positive: true,
    };
    let compiled_x = verify_and_compile_rule_with_positive_vars(&rule_x, false, &pos_x)
        .expect("rule on positive x must pass");
    assert!(
        compiled_x.egglog_source.contains("(IsPos pv_x)"),
        "expected (IsPos pv_x): {}",
        compiled_x.egglog_source
    );

    // Concrete symbol `y` (not in `positive_vars`) stays unconstrained and fails falsification.
    let rule_y = CandidateRewriteRule {
        name: "unsound_y_div".to_owned(),
        lhs: "(div y 4)".to_owned(),
        rhs: "(shr y 2)".to_owned(),
        require_positive: true,
    };
    assert!(
        verify_and_compile_rule_with_positive_vars(&rule_y, false, &pos_x).is_err(),
        "unconstrained negative concrete y must falsify rule_y"
    );

    // Generic wildcard `?y` when no variable matches `positive_vars` stays guarded with `(IsPos pv_y)`.
    let rule_generic_y = CandidateRewriteRule {
        name: "generic_y_div".to_owned(),
        lhs: "(div ?y 4)".to_owned(),
        rhs: "(shr ?y 2)".to_owned(),
        require_positive: true,
    };
    let compiled_generic_y =
        verify_and_compile_rule_with_positive_vars(&rule_generic_y, false, &pos_x)
            .expect("generic wildcard ?y must remain positive-guarded");
    assert!(
        compiled_generic_y.egglog_source.contains("(IsPos pv_y)"),
        "expected (IsPos pv_y): {}",
        compiled_generic_y.egglog_source
    );

    // Mixed rule referencing both `x` (positive) and `y` (unconstrained) must only guard `x`.
    let rule_xy = CandidateRewriteRule {
        name: "mixed_xy_div".to_owned(),
        lhs: "(div (add ?x (mul ?y 0)) 4)".to_owned(),
        rhs: "(shr ?x 2)".to_owned(),
        require_positive: true,
    };
    let compiled_xy = verify_and_compile_rule_with_positive_vars(&rule_xy, false, &pos_x)
        .expect("mixed rule where only x needs positivity must pass");
    assert!(
        compiled_xy.egglog_source.contains("(IsPos pv_x)")
            && !compiled_xy.egglog_source.contains("(IsPos pv_y)"),
        "must guard only pv_x, not pv_y: {}",
        compiled_xy.egglog_source
    );

    // Optimizer forwards `config.positive_vars` to `add_custom_rule`.
    let mut opt_pos = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        positive_vars: pos_x.clone(),
        ..EqSatConfig::default()
    });
    assert!(opt_pos.add_custom_rule(rule_y).is_err());
    opt_pos.add_custom_rule(rule_x).expect("accept rule_x");

    // `let`-bound variable `t` must never produce `(IsPos (Var "t"))` or `(IsPos pv_t)`.
    let let_rule = CandidateRewriteRule {
        name: "let_bound_pos".to_owned(),
        lhs: "(let t (add ?x 1) (popcnt (isolate_lsb t)))".to_owned(),
        rhs: "1".to_owned(),
        require_positive: true,
    };
    let compiled_let = verify_and_compile_rule_with_positive_vars(&let_rule, false, &pos_x)
        .expect("let-bound rule must pass");
    assert!(
        compiled_let.egglog_source.contains("(IsPos pv_x)")
            && !compiled_let.egglog_source.contains("(IsPos (Var \"t\"))")
            && !compiled_let.egglog_source.contains("(IsPos pv_t)"),
        "must not emit unbound guard for let binder t: {}",
        compiled_let.egglog_source
    );

    // Escaping a let binder into RHS must be rejected as unbound.
    let escape_rule = CandidateRewriteRule {
        name: "escape_let".to_owned(),
        lhs: "(let t ?x (add ?x 1))".to_owned(),
        rhs: "(add t 1)".to_owned(),
        require_positive: false,
    };
    assert!(
        verify_and_compile_rule_with_positive_vars(&escape_rule, false, &pos_x).is_err(),
        "escaped let binder in rhs must be rejected"
    );

    // Signed `abs_diff` must never rewrite to overflowing `(sub (max ...) (min ...))`.
    let opt_signed_rs = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::NativeWord64,
        non_negative_inputs: false,
        ..EqSatConfig::default()
    });
    let ad_sym = opt_signed_rs
        .optimize("(abs_diff a b)")
        .expect("opt abs_diff");
    assert!(
        !ad_sym.optimized_sexpr.contains("(sub (max"),
        "signed abs_diff must not rewrite to overflowing max-min: {}",
        ad_sym.optimized_sexpr
    );
    let ad_ext = opt_signed_rs
        .optimize("(abs_diff 9223372036854775807 -1)")
        .expect("opt abs_diff extreme");
    assert!(
        !ad_ext.optimized_sexpr.contains("(sub (max"),
        "extreme abs_diff must not rewrite to overflowing max-min: {}",
        ad_ext.optimized_sexpr
    );

    // Rust `render_rust` must alpha-rename shadowed `let` and `_acc` bindings safely.
    let shadowed: KernelExpr = "(let x 10 (add x (let x (add x 5) (mul x 2))))"
        .parse()
        .expect("parse shadowed");
    let acc_shadow: KernelExpr = "(let _acc 5 (add _acc (loop 1 3 (add _acc _i))))"
        .parse()
        .expect("parse acc_shadow");
    let rs_src = format!(
        "fn f_abs(a: i64, b: i64) -> i64 {{ {} }}
fn main() {{
    let s1: i64 = {};
    let s2: i64 = {};
    let _no_panic = f_abs(i64::MAX, -1);
    let ok = f_abs(10, -5);
    println!(\"{{s1}},{{s2}},{{ok}}\");
}}",
        ad_sym.rust_code,
        render_rust(&shadowed),
        render_rust(&acc_shadow)
    );
    assert_eq!(run_rustc("p1_12", &rs_src), "40,9,15");
}

#[test]
fn round6_eqsat_nonneg_guards_64bit_falsifier_target_rules_and_parser() {
    // 1. Custom rule under `non_negative_inputs: true` must carry `(IsNonNeg pv_x)` guard so it
    //    cannot fire on signed subexpressions like `(sub a b)`.
    let abs_rule = CandidateRewriteRule {
        name: "abs_diff_zero".to_owned(),
        lhs: "(abs_diff ?x 0)".to_owned(),
        rhs: "?x".to_owned(),
        require_positive: false,
    };
    let compiled_abs = verify_and_compile_rule(&abs_rule, true).expect("compile abs_diff_zero");
    assert!(
        compiled_abs.egglog_source.contains("(IsNonNeg pv_x)"),
        "expected (IsNonNeg pv_x) guard: {}",
        compiled_abs.egglog_source
    );
    let mut opt_nonneg = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: true,
        ..EqSatConfig::default()
    });
    opt_nonneg.add_custom_rule(abs_rule).expect("add abs_rule");
    let abs_rep = opt_nonneg
        .optimize("(abs_diff (sub a b) 0)")
        .expect("optimize abs_diff(sub a b, 0)");
    assert_ne!(
        abs_rep.optimized_sexpr, "(sub a b)",
        "must not drop abs_diff around potentially negative (sub a b): {}",
        abs_rep.optimized_sexpr
    );
    assert_eq!(
        run_python(&format!("a = 3\nb = 10\nprint({})", abs_rep.python_code)),
        "7"
    );

    // 2. `require_positive: true` with `positive_vars = {"x"}` accepts generic `(tzcnt ?a)` rule
    //    and fires on `x`, while rejecting an unsound concrete-var rule on non-positive `y`.
    let pos_x = BTreeSet::from(["x".to_owned()]);
    let generic_tz = CandidateRewriteRule {
        name: "generic_tzcnt_xor".to_owned(),
        lhs: "(tzcnt ?a)".to_owned(),
        rhs: "(sub (bit_len (xor ?a (sub ?a 1))) 1)".to_owned(),
        require_positive: true,
    };
    let compiled_tz = verify_and_compile_rule_with_positive_vars(&generic_tz, false, &pos_x)
        .expect("generic tzcnt rule must pass");
    assert!(
        compiled_tz.egglog_source.contains("(IsPos pv_a)"),
        "expected (IsPos pv_a): {}",
        compiled_tz.egglog_source
    );
    let concrete_y_tz = CandidateRewriteRule {
        name: "unsound_concrete_y_tzcnt".to_owned(),
        lhs: "(tzcnt y)".to_owned(),
        rhs: "(sub (bit_len (xor y (sub y 1))) 1)".to_owned(),
        require_positive: true,
    };
    assert!(
        verify_and_compile_rule_with_positive_vars(&concrete_y_tz, false, &pos_x).is_err(),
        "unsound concrete-var rule referencing non-positive y must fail"
    );
    let mut opt_pos = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: false,
        positive_vars: pos_x,
        ..EqSatConfig::default()
    });
    opt_pos.add_custom_rule(generic_tz).expect("add generic_tz");
    let tz_x = opt_pos.optimize("(tzcnt x)").expect("opt tzcnt x");
    assert!(
        tz_x.accepted_custom_rules
            .contains(&"generic_tzcnt_xor".to_owned()),
        "expected generic_tzcnt_xor accepted: {:?}",
        tz_x.accepted_custom_rules
    );
    assert_eq!(
        run_python(&format!("x = 24\nprint({})", tz_x.python_code)),
        "3"
    );
    let tz_y = opt_pos.optimize("(tzcnt y)").expect("opt tzcnt y");
    assert!(
        !tz_y.optimized_sexpr.contains("xor"),
        "guarded generic rule must not fire on non-positive y: {}",
        tz_y.optimized_sexpr
    );

    // 3. 64-bit falsifier rejects rules that only break past 2^20.
    let bad_shr = CandidateRewriteRule {
        name: "bad_shr_20".to_owned(),
        lhs: "(shr ?x 20)".to_owned(),
        rhs: "0".to_owned(),
        require_positive: false,
    };
    let bad_mask = CandidateRewriteRule {
        name: "bad_mask_20".to_owned(),
        lhs: "(and ?x 1048575)".to_owned(),
        rhs: "?x".to_owned(),
        require_positive: false,
    };
    assert!(
        verify_and_compile_rule(&bad_shr, true).is_err(),
        "falsifier must reject (shr ?x 20) -> 0"
    );
    assert!(
        verify_and_compile_rule(&bad_mask, true).is_err(),
        "falsifier must reject (and ?x 1048575) -> ?x"
    );

    // 4. `CostTarget::CPythonBigInt` omits the 4 word<->bigint bridge rules so `(word_popcnt x)`
    //    and `(word_tzcnt x)` retain 64-bit masking semantics above 2^64.
    let py_rules = builtin_rules_for_target(CostTarget::CPythonBigInt);
    let rs_rules = builtin_rules_for_target(CostTarget::NativeWord64);
    for bridge in [
        "word-popcnt-to-popcnt-nonneg",
        "popcnt-to-word-popcnt-nonneg",
        "word-tzcnt-to-tzcnt-pos",
        "tzcnt-to-word-tzcnt-pos",
    ] {
        assert!(
            !py_rules.iter().any(|r| r.name == bridge),
            "CPythonBigInt must omit bridge rule {bridge}"
        );
        assert!(
            rs_rules.iter().any(|r| r.name == bridge),
            "NativeWord64 must retain bridge rule {bridge}"
        );
    }
    let opt_py = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        non_negative_inputs: true,
        positive_vars: BTreeSet::from(["x".to_owned()]),
        ..EqSatConfig::default()
    });
    let wp_rep = opt_py.optimize("(word_popcnt x)").expect("opt word_popcnt");
    assert_eq!(wp_rep.optimized_sexpr, "(word_popcnt x)");
    assert_eq!(
        run_python(&format!("x = 1 << 64\nprint({})", wp_rep.python_code)),
        "0"
    );
    let wt_rep = opt_py.optimize("(word_tzcnt x)").expect("opt word_tzcnt");
    assert_eq!(wt_rep.optimized_sexpr, "(word_tzcnt x)");
    assert_eq!(
        run_python(&format!("x = 1 << 70\nprint({})", wt_rep.python_code)),
        "64"
    );

    // 5. Ambiguous parenthesized infix expressions and free-function calls normalize cleanly.
    for (raw, expected) in [
        ("(max - min)", "(sub max min)"),
        ("(max - 1)", "(sub max 1)"),
        ("(min(a, b) + c)", "(add (min a b) c)"),
        ("(bit_length(x) + 1)", "(add (bit_len x) 1)"),
        ("(min(a, b)) + c", "(add (min a b) c)"),
        ("(max - 1) * 2", "(mul (sub max 1) 2)"),
        ("bit_length(x)", "(bit_len x)"),
        ("bit_count(x)", "(popcnt x)"),
        ("popcnt(x)", "(popcnt x)"),
        ("tzcnt(x)", "(tzcnt x)"),
        ("word_popcnt(x)", "(word_popcnt x)"),
        ("word_tzcnt(x)", "(word_tzcnt x)"),
        ("abs_diff(a, b)", "(abs_diff a b)"),
    ] {
        assert_eq!(
            normalize_kernel_expr_input(raw).unwrap_or_else(|e| panic!("failed on {raw:?}: {e}")),
            expected,
            "unexpected normalization for {raw:?}"
        );
    }
}

#[test]
fn wave4_egglog_to_aegraph_cst_splice_and_preserved_analyses_cache() {
    use brachis_core::eqsat::{
        AnalysisCacheKey, AnalysisPass, PreservedAnalysesCache, RegionMarkerKind,
        elaborate_aegraph_cached,
    };

    // 1. Nested Python expression inside `return` and call arg splices egglog output losslessly
    //    while keeping comments and string literals verbatim, avoiding negative `~` on CPythonBigInt.
    let py_src = "\
def update_masks(once, twice, items):
    label = \"(once & (~twice))\"  # keep literal
    out = []
    for x in items:
        out.append((x << 2) << 3)  # keep shift comment
    return 1 + (once & (~twice))
";
    let lifted = lift_function_from_source(py_src, "update_masks", AegraphLang::Python)
        .expect("lift update_masks");
    let mut cache = PreservedAnalysesCache::new(8);
    let cfg = ElaborationConfig::default();
    let (rep, hit1) = elaborate_aegraph_cached(&lifted, &cfg, &mut cache);
    assert!(!hit1);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 0);
    assert!(
        rep.optimized_source.contains("((once | twice) ^ twice)"),
        "expected egglog rewrite spliced into nested return expr:\n{}",
        rep.optimized_source
    );
    assert!(
        rep.optimized_source.contains("(x << 5)"),
        "expected egglog shift coalesce spliced into call arg:\n{}",
        rep.optimized_source
    );
    assert!(
        rep.optimized_source
            .contains("label = \"(once & (~twice))\""),
        "string literal must remain untouched:\n{}",
        rep.optimized_source
    );
    assert!(rep.optimized_source.contains("# keep shift comment"));
    // Verify lossless CST splicing directly preserves inline comments on assignment lines too.
    let (direct_spliced, direct_hits) = brachis_core::eqsat::cst_splice_expressions(
        py_src,
        &[(
            "(once & (~twice))".to_owned(),
            "((once | twice) ^ twice)".to_owned(),
        )],
        AegraphLang::Python,
    );
    assert_eq!(direct_hits, 1);
    assert!(direct_spliced.contains("# keep literal"));
    assert!(direct_spliced.contains("# keep shift comment"));
    assert!(direct_spliced.contains("return 1 + ((once | twice) ^ twice)"));
    assert_eq!(
        run_python(&format!(
            "{}\nprint(update_masks(0b1101, 0b0101, [1, 3]))",
            rep.optimized_source
        )),
        "9"
    );

    // 2. Second lookup reuses cached result; partial invalidation forces recompute.
    let (rep2, hit2) = elaborate_aegraph_cached(&lifted, &cfg, &mut cache);
    assert!(hit2);
    assert_eq!(cache.hits(), 1);
    assert_eq!(rep2.optimized_source, rep.optimized_source);
    let key = AnalysisCacheKey::compute(&lifted, &cfg);
    cache.invalidate_except(&key, &[AnalysisPass::DomainFacts]);
    assert!(cache.is_preserved(&key, AnalysisPass::DomainFacts));
    assert!(!cache.is_preserved(&key, AnalysisPass::EqSatRewrites));
    let (_rep3, hit3) = elaborate_aegraph_cached(&lifted, &cfg, &mut cache);
    assert!(!hit3);
    assert_eq!(cache.misses(), 2);

    // 3. Rust nested expression writeback compiles cleanly under rustc.
    //    (On NativeWord64, `((a | b) ^ b)` and `(a & (~b))` tie at 2.0, while shift coalescing
    //    strictly drops cost 2.0 -> 1.0.)
    let rs_src = "fn mix_nested(a: i64, b: i64) -> i64 {\n    b + ((a << 2) << 3)\n}\n";
    let rs_rep = elaborate_aegraph(
        &lift_function_from_source(rs_src, "mix_nested", AegraphLang::Rust).expect("lift rs"),
        &cfg,
    );
    assert!(
        rs_rep.optimized_source.contains("(a << 5)"),
        "expected rust CST splice:\n{}",
        rs_rep.optimized_source
    );
    assert_eq!(
        run_rustc(
            "wave4_cst_splice",
            &format!(
                "{}\nfn main() {{ println!(\"{{}}\", mix_nested(3, 5)); }}",
                rs_rep.optimized_source
            )
        ),
        "101"
    );

    // 4. Luminal-style typed region markers remain explicit inside egglog e-graph.
    let opt = EqSatOptimizer::new(EqSatConfig {
        target: CostTarget::CPythonBigInt,
        ..EqSatConfig::default()
    });
    let (fused_rep, fused_markers) = opt
        .optimize_with_region_markers("(and a (not b))", "mask_fusion", false)
        .expect("fusion region");
    assert_eq!(fused_rep.optimized_sexpr, "(xor (or a b) b)");
    assert_eq!(
        fused_markers,
        vec![RegionMarkerKind::FusionStart, RegionMarkerKind::FusionEnd]
    );
    let (loop_rep, loop_markers) = opt
        .optimize_with_region_markers("(mul x 8)", "hot_loop", true)
        .expect("loop region");
    assert_eq!(loop_rep.optimized_sexpr, "(shl x 3)");
    assert_eq!(
        loop_markers,
        vec![
            RegionMarkerKind::LoopStart,
            RegionMarkerKind::LoopInput,
            RegionMarkerKind::LoopOutput,
            RegionMarkerKind::LoopEnd,
        ]
    );
}

#[test]
fn wave4_oxiz_smt_and_sketch_ir_templates() {
    use brachis_core::cegis::{
        BvDomainAssumptions, SmtCheckOutcome, verify_bv_equiv, verify_fusion_mask_disjoint,
    };
    use brachis_core::reformulate::{
        SketchQuery, SketchTemplateKind, expand_sketches, instantiate_sketch,
    };
    use brachis_core::selection::BottleneckItem;

    assert_eq!(
        verify_bv_equiv(
            "(xor (or a b) b)",
            "(and a (not b))",
            16,
            BvDomainAssumptions::default()
        ),
        SmtCheckOutcome::Proved
    );
    assert!(matches!(
        verify_bv_equiv(
            "(and a (not b))",
            "(xor a b)",
            16,
            BvDomainAssumptions::default()
        ),
        SmtCheckOutcome::Counterexample { .. }
    ));
    assert_eq!(
        verify_fusion_mask_disjoint("(and x (not m))", "(and x m)", 16),
        SmtCheckOutcome::Proved
    );

    let sketches = expand_sketches(&SketchQuery {
        language: AegraphLang::Rust,
        bottlenecks: vec![BottleneckItem {
            name: "io_parse".to_owned(),
            ms: 11.0,
            pct: 21.0,
            is_compile_tax: false,
        }],
        signals: vec!["set-cover".to_owned(), "bitmask".to_owned()],
        max_input_scale: 761,
        excluded_kinds: BTreeSet::new(),
    });
    assert_eq!(sketches.len(), 6);
    assert!(
        sketches
            .iter()
            .any(|s| s.kind == SketchTemplateKind::MultiVersionDispatch)
    );
    let dispatch = sketches
        .iter()
        .find(|s| s.kind == SketchTemplateKind::MultiVersionDispatch)
        .expect("dispatch sketch");
    let code = instantiate_sketch(
        dispatch,
        &[
            ("SMALL_N_CUTOFF".to_owned(), "64".to_owned()),
            ("MEDIUM_N_CUTOFF".to_owned(), "512".to_owned()),
        ],
    );
    assert!(code.contains("n <= 64") && code.contains("n <= 512"));
}

#[test]
fn cycle2_rust_block_expr_typed_literals_trunc_rem_and_dead_preinit() {
    use brachis_core::eqsat::normalize_kernel_expr_input_for_lang;

    // 1. Rust multi-line `if` block initializer & typed `0u32` literals must never emit `{;`
    //    or alias `let mut twice = 0u32;` to `once`; verify via `rustc --edition 2024 --crate-type lib`.
    let rs_src = "\
pub fn solve_case(n: usize, measure_phases: bool, words: &[u32]) -> u32 {
    let tp = if measure_phases {
        1u32
    } else {
        0u32
    };
    let full = if n == 32 {
        0xffff_ffff_u32
    } else {
        (1u32 << n) - 1u32
    };
    let mut once = 0u32;
    let mut twice = 0u32;
    for &w in words {
        let m = w & full;
        twice |= once & m;
        once ^= m;
    }
    once ^ twice ^ tp
}
";
    let rs_rep = elaborate_aegraph(
        &lift_function_from_source(rs_src, "solve_case", AegraphLang::Rust).expect("lift rs"),
        &ElaborationConfig::default(),
    );
    assert!(
        !rs_rep.optimized_source.contains("{;"),
        "must never append ';' after block open '{{':\n{}",
        rs_rep.optimized_source
    );
    assert!(
        !rs_rep.optimized_source.contains("let mut twice = once;"),
        "must never alias typed literal 0u32 to once:\n{}",
        rs_rep.optimized_source
    );
    let lib_dir = std::env::temp_dir().join(format!("brachis_c2_rs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&lib_dir);
    std::fs::create_dir_all(&lib_dir).expect("mkdir");
    let lib_rs = lib_dir.join("lib.rs");
    let lib_out = lib_dir.join("libcheck.rlib");
    std::fs::write(&lib_rs, &rs_rep.optimized_source).expect("write lib.rs");
    let comp = Command::new("rustc")
        .args(["--edition", "2024", "--crate-type", "lib"])
        .arg(&lib_rs)
        .arg("-o")
        .arg(&lib_out)
        .output()
        .expect("spawn rustc");
    let _ = std::fs::remove_dir_all(&lib_dir);
    assert!(
        comp.status.success(),
        "spliced Rust failed rustc:\nstderr: {}\nsource:\n{}",
        String::from_utf8_lossy(&comp.stderr),
        rs_rep.optimized_source
    );

    // 2. Rust `%` maps to truncating `rem` (never `floormod`) and `gcd(u64, u64)` never emits `i64` floormod.
    assert_eq!(
        normalize_kernel_expr_input_for_lang("a % b", AegraphLang::Rust).expect("rs %"),
        "(rem a b)"
    );
    assert_eq!(
        normalize_kernel_expr_input_for_lang("a % b", AegraphLang::Python).expect("py %"),
        "(floormod a b)"
    );
    let gcd_src = "\
pub fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
";
    let gcd_rep = elaborate_aegraph(
        &lift_function_from_source(gcd_src, "gcd", AegraphLang::Rust).expect("lift gcd"),
        &ElaborationConfig::default(),
    );
    assert!(
        !gcd_rep.optimized_source.contains("let _fa: i64"),
        "unsigned gcd must not lower % to i64 floormod block:\n{}",
        gcd_rep.optimized_source
    );

    // 3. Python dead pre-init: strictly branch-local `old` must NOT emit `old = None`.
    let peel_src = "\
def _peel_unique(items, d):
    total = 0
    for k in items:
        if k in d:
            old = d[k]
            total += old
    return total
";
    let peel_rep = elaborate_aegraph(
        &lift_function_from_source(peel_src, "_peel_unique", AegraphLang::Python)
            .expect("lift peel"),
        &ElaborationConfig::default(),
    );
    assert!(
        !peel_rep.optimized_source.contains("old = None")
            && !peel_rep.optimized_source.contains("old = 0"),
        "must not emit dead pre-init for strictly branch-local `old`:\n{}",
        peel_rep.optimized_source
    );
    assert_eq!(
        run_python(&format!(
            "{}\nprint(_peel_unique(['a', 'z', 'b'], {{'a': 3, 'b': 4}}))",
            peel_rep.optimized_source
        )),
        "7"
    );

    // 4. `cpython_bigint` keeps `((a | b) ^ b) + (a * 1)` free of `~` and rewrites `a & ~b`.
    let g_src = "def g(a, b):\n    return ((a | b) ^ b) + (a * 1)\n";
    let g_rep = elaborate_aegraph(
        &lift_function_from_source(g_src, "g", AegraphLang::Python).expect("lift g"),
        &ElaborationConfig::default(),
    );
    assert!(
        !g_rep.optimized_source.contains('~'),
        "cpython_bigint must not introduce `~` into g(a, b):\n{}",
        g_rep.optimized_source
    );
    assert_eq!(
        run_python(&format!("{}\nprint(g(13, 5))", g_rep.optimized_source)),
        "21"
    );
}

#[test]
fn cycle2_real_peel_unique_no_dead_old_and_rust_destructured_for_binders() {
    // 1. Exact `_peel_unique` structure from Track A `main_w4.py`: `old = ng(m2)` followed by
    //    nested `if old is None: ... elif c < old:` inside `if m2:` must NOT emit dead `old = None`.
    let real_peel = "\
def _peel_unique(rem, items, base_c, once, twice):
    \"\"\"Iteratively force subsets uniquely covering an element.\"\"\"
    uniq = once & ~twice
    while uniq and rem:
        nxt = []
        for mk, c in items:
            if mk & uniq:
                base_c += c
                rem &= ~mk
            else:
                nxt.append((mk, c))
        if not rem:
            return 0, items, base_c, 0, 0
        nd = {}
        ng = nd.get
        once = twice = 0
        for mk, c in nxt:
            m2 = mk & rem
            if m2:
                old = ng(m2)
                if old is None:
                    nd[m2] = c
                    twice |= once & m2
                    once |= m2
                elif c < old:
                    nd[m2] = c
        if once != rem:
            return -1, items, base_c, once, twice
        items = list(nd.items())
        uniq = once & ~twice
    return rem, items, base_c, once, twice
";
    let peel_rep = elaborate_aegraph(
        &lift_function_from_source(real_peel, "_peel_unique", AegraphLang::Python)
            .expect("lift real _peel_unique"),
        &ElaborationConfig::default(),
    );
    assert!(
        !peel_rep.optimized_source.contains("old = None")
            && !peel_rep.optimized_source.contains("old = 0"),
        "must not inject dead `old = None` into _peel_unique:\n{}",
        peel_rep.optimized_source
    );
    assert_eq!(
        run_python(&format!(
            "{}\nprint(_peel_unique(0b111, [(0b001, 2), (0b110, 5), (0b110, 3)], 0, 0b111, 0b110))",
            peel_rep.optimized_source
        )),
        "(0, [(6, 3)], 5, 0, 0)"
    );

    // 2. Rust destructured reference-tuple `for &(mk, _c) in items` must keep `mk` loop-bound
    //    and never hoist `let mut x = mk * 1;` outside the loop.
    let rs_destructured = "\
pub fn scan_masks(items: &[(i64, i64)]) -> i64 {
    let mut acc = 0_i64;
    for &(mk, _c) in items {
        let mut x = mk * 1;
        x += 1;
        acc ^= x;
    }
    acc
}
";
    let rs_rep = elaborate_aegraph(
        &lift_function_from_source(rs_destructured, "scan_masks", AegraphLang::Rust)
            .expect("lift scan_masks"),
        &ElaborationConfig::default(),
    );
    let loop_pos = rs_rep
        .optimized_source
        .find("for &(mk, _c) in items")
        .expect("for header retained");
    assert!(
        !rs_rep.optimized_source[..loop_pos].contains("mk"),
        "must not hoist destructured loop binder `mk` out of loop:\n{}",
        rs_rep.optimized_source
    );
    assert_eq!(
        run_rustc(
            "cycle2_destructured_for",
            &format!(
                "{}\nfn main() {{ println!(\"{{}}\", scan_masks(&[(2, 10), (5, 20)])); }}",
                rs_rep.optimized_source
            )
        ),
        "5"
    );
}
