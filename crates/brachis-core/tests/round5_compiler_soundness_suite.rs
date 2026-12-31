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
