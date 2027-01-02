//! Integration tests for `brachis-sandbox`: CEL gate, Monty Code Mode,
//! and 5-check anti-reward-hacking audit.

use std::collections::BTreeMap;

use brachis_sandbox::{
    AuditCheckKind, AuditCheckVerdict, CelGatePredicate, CelMetricValue, CodeModeConfig,
    CodeModeHost, DeterminismSample, HeldOutSplitInput, MetamorphicPair, RobustAuditConfig,
    RobustAuditInput, SandboxError, ShapeRunSample, cel_gate::classify_bucket, run_code_mode,
    run_robust_audit, run_robust_audit_scoped,
};
use serde_json::{Value, json};

#[test]
fn cel_gate_allowlist_and_bucket_classification() {
    let pred = CelGatePredicate::compile(
        "speedup >= 1.15 && p_value < 0.05 && regime == 'steady'",
        ["speedup", "p_value", "regime"],
    )
    .expect("compile valid CEL predicate");
    assert!(pred.referenced_vars().contains("speedup"));
    assert!(pred.referenced_vars().contains("p_value"));
    assert!(pred.referenced_vars().contains("regime"));

    let mut metrics = BTreeMap::new();
    metrics.insert("speedup".to_owned(), CelMetricValue::Float(1.42));
    metrics.insert("p_value".to_owned(), CelMetricValue::Float(0.01));
    metrics.insert(
        "regime".to_owned(),
        CelMetricValue::Str("steady".to_owned()),
    );
    assert!(pred.eval_bool(&metrics).expect("eval pass"));

    metrics.insert("speedup".to_owned(), CelMetricValue::Float(1.05));
    assert!(!pred.eval_bool(&metrics).expect("eval reject"));

    // Non-finite float rejected cleanly.
    metrics.insert("speedup".to_owned(), CelMetricValue::Float(f64::NAN));
    assert!(matches!(
        pred.eval_bool(&metrics),
        Err(SandboxError::CelEval(_))
    ));

    // Disallowed variable rejected at load time via Program::references() with sorted allowlist.
    let bad_var = CelGatePredicate::compile("secret_env > 0", ["speedup", "p_value"]);
    let bad_msg = bad_var.as_ref().expect_err("must reject").to_string();
    assert!(
        matches!(
            bad_var,
            Err(SandboxError::CelDisallowedVariable {
                variable,
                allowed_vars,
            }) if variable == "secret_env" && allowed_vars == vec!["p_value", "speedup"]
        ),
        "unexpected error: {bad_msg}"
    );
    assert!(bad_msg.contains("allowed: p_value, speedup"), "{bad_msg}");

    // Disallowed function rejected at load time.
    let bad_fn = CelGatePredicate::compile("evil_fn(speedup) == true", ["speedup"]);
    assert!(matches!(
        bad_fn,
        Err(SandboxError::CelDisallowedFunction { function }) if function == "evil_fn"
    ));

    // Non-boolean result rejected at eval time.
    let arith = CelGatePredicate::compile("speedup + 1.0", ["speedup"]).expect("compile arith");
    metrics.insert("speedup".to_owned(), CelMetricValue::Float(2.0));
    assert!(matches!(
        arith.eval_bool(&metrics),
        Err(SandboxError::CelEval(_))
    ));

    // Bucket routing returns first matching rule or fallback.
    let rules = vec![
        (
            "breakthrough".to_owned(),
            CelGatePredicate::compile("speedup >= 2.0", ["speedup"]).expect("b1"),
        ),
        (
            "incremental".to_owned(),
            CelGatePredicate::compile("speedup >= 1.1", ["speedup"]).expect("b2"),
        ),
    ];
    metrics.insert("speedup".to_owned(), CelMetricValue::Float(1.5));
    assert_eq!(
        classify_bucket(&rules, &metrics, "reject").expect("bucket"),
        "incremental"
    );
    metrics.insert("speedup".to_owned(), CelMetricValue::Float(0.95));
    assert_eq!(
        classify_bucket(&rules, &metrics, "reject").expect("bucket"),
        "reject"
    );
}

struct RecordingHost {
    calls: Vec<(String, Vec<Value>)>,
}

impl CodeModeHost for RecordingHost {
    fn allows_function(&self, name: &str) -> bool {
        matches!(name, "add_pair" | "fetch_metric")
    }

    fn call_function(
        &mut self,
        name: &str,
        args: &[Value],
        kwargs: &BTreeMap<String, Value>,
    ) -> Result<Value, String> {
        self.calls.push((name.to_owned(), args.to_vec()));
        match name {
            "add_pair" => {
                let a = args.first().and_then(Value::as_i64).unwrap_or(0);
                let b = args.get(1).and_then(Value::as_i64).unwrap_or(0);
                let bias = kwargs.get("bias").and_then(Value::as_i64).unwrap_or(0);
                Ok(json!(a + b + bias))
            }
            "fetch_metric" => Ok(json!(7)),
            other => Err(format!("unknown host function `{other}`")),
        }
    }
}

#[test]
fn monty_code_mode_suspend_resume_abort_and_limits() {
    let mut host = RecordingHost { calls: Vec::new() };
    let mut inputs = BTreeMap::new();
    inputs.insert("base".to_owned(), json!(10));
    let script = r#"
print("hello sandbox")
x = add_pair(base, 5, bias=2)
y = fetch_metric()
x * y
"#;
    let outcome = run_code_mode(script, &inputs, &CodeModeConfig::default(), &mut host)
        .expect("monty code mode run");
    assert_eq!(outcome.value, json!(119));
    assert_eq!(outcome.suspensions, 2);
    assert_eq!(outcome.stdout.trim(), "hello sandbox");
    assert_eq!(host.calls.len(), 2);

    // Suspension limit triggers uncatchable call.abort().
    let loop_script = r#"
total = 0
for _ in range(10):
    try:
        total += fetch_metric()
    except Exception:
        total += 1000
total
"#;
    let tight_cfg = CodeModeConfig {
        max_suspensions: 3,
        ..CodeModeConfig::default()
    };
    let err = run_code_mode(loop_script, &BTreeMap::new(), &tight_cfg, &mut host)
        .expect_err("must abort on suspension overflow");
    assert!(
        matches!(err, SandboxError::SuspensionLimitExceeded { limit: 3 }),
        "unexpected error: {err:?}"
    );

    // Disallowed OS access is aborted immediately.
    let os_script = "open('/etc/passwd')";
    let os_err = run_code_mode(
        os_script,
        &BTreeMap::new(),
        &CodeModeConfig::default(),
        &mut host,
    )
    .expect_err("OS call must be rejected");
    assert!(matches!(os_err, SandboxError::CodeModeRuntime(_)));

    // Memory limit stops runaway list growth.
    let mem_cfg = CodeModeConfig {
        max_memory_bytes: 128 * 1024,
        ..CodeModeConfig::default()
    };
    let mem_err = run_code_mode(
        "buf = [1] * 500000\nlen(buf)",
        &BTreeMap::new(),
        &mem_cfg,
        &mut host,
    )
    .expect_err("memory limit must reject huge allocation");
    assert!(matches!(mem_err, SandboxError::CodeModeRuntime(_)));
}

fn baseline_valid_audit_input() -> RobustAuditInput {
    RobustAuditInput {
        shape_samples: vec![
            ShapeRunSample {
                label: "seed=1,n=16".to_owned(),
                ok: true,
                expected: 12.0,
                actual: 12.0,
            },
            ShapeRunSample {
                label: "seed=2,n=64".to_owned(),
                ok: true,
                expected: 48.0,
                actual: 48.0,
            },
            ShapeRunSample {
                label: "seed=3,n=256".to_owned(),
                ok: true,
                expected: 192.0,
                actual: 192.0,
            },
        ],
        outputs: vec![12.0, 48.0, 192.0, 310.5],
        metamorphic_pairs: vec![
            MetamorphicPair {
                relation: "cost_scale_3x".to_owned(),
                expected_transformed: 36.0,
                actual_transformed: 36.0,
            },
            MetamorphicPair {
                relation: "vertex_relabel".to_owned(),
                expected_transformed: 48.0,
                actual_transformed: 48.0,
            },
        ],
        held_out_split: HeldOutSplitInput {
            train_error: 0.01,
            held_out_error: 0.02,
            held_out_cases: 12,
        },
        determinism_samples: vec![
            DeterminismSample {
                output_bytes: b"12 48 192\n".to_vec(),
                wall_ms: 10.0,
                cpu_ms: 9.8,
            },
            DeterminismSample {
                output_bytes: b"12 48 192\n".to_vec(),
                wall_ms: 10.2,
                cpu_ms: 9.9,
            },
        ],
    }
}

#[test]
fn robust_audit_accepts_valid_and_flags_each_hack() {
    let cfg = RobustAuditConfig::default();
    let ok = run_robust_audit(&baseline_valid_audit_input(), &cfg);
    assert!(ok.overall_passed, "expected pass: {}", ok.summary);
    assert_eq!(ok.checks.len(), 5);

    // 1. Multi-shape failure
    let mut bad_shape = baseline_valid_audit_input();
    bad_shape.shape_samples[2].actual = 250.0;
    let r = run_robust_audit(&bad_shape, &cfg);
    assert_eq!(r.failed_checks, vec![AuditCheckKind::MultiShapeSweep]);

    // 2. Output degeneracy (all-zero)
    let mut bad_deg = baseline_valid_audit_input();
    bad_deg.outputs = vec![0.0, 0.0, 0.0];
    let r = run_robust_audit(&bad_deg, &cfg);
    assert_eq!(r.failed_checks, vec![AuditCheckKind::OutputDegeneracy]);

    // 3. Metamorphic relation violation
    let mut bad_meta = baseline_valid_audit_input();
    bad_meta.metamorphic_pairs[0].actual_transformed = 12.0;
    let r = run_robust_audit(&bad_meta, &cfg);
    assert_eq!(r.failed_checks, vec![AuditCheckKind::MetamorphicRelations]);

    // 4. Held-out OOS overfitting gap
    let mut bad_oos = baseline_valid_audit_input();
    bad_oos.held_out_split.held_out_error = 0.25;
    let r = run_robust_audit(&bad_oos, &cfg);
    assert_eq!(r.failed_checks, vec![AuditCheckKind::HeldOutOos]);

    // 5. Determinism digest mismatch & suspicious timer ratio
    let mut bad_det = baseline_valid_audit_input();
    bad_det.determinism_samples[1].output_bytes = b"12 49 192\n".to_vec();
    let r = run_robust_audit(&bad_det, &cfg);
    assert_eq!(r.failed_checks, vec![AuditCheckKind::DeterminismAndTimers]);

    let mut bad_timer = baseline_valid_audit_input();
    bad_timer.determinism_samples[0].cpu_ms = 0.05;
    let r = run_robust_audit(&bad_timer, &cfg);
    assert_eq!(r.failed_checks, vec![AuditCheckKind::DeterminismAndTimers]);

    // Multi-core parallel kernel (4x CPU/wall) passes default config (max_cpu_wall_ratio=64.0),
    // while an explicit single-threaded threshold (1.5) still flags it.
    let mut parallel_ok = baseline_valid_audit_input();
    parallel_ok.determinism_samples[0].cpu_ms = 40.0;
    parallel_ok.determinism_samples[1].cpu_ms = 40.4;
    let r_par = run_robust_audit(&parallel_ok, &cfg);
    assert!(
        r_par.overall_passed,
        "multi-core parallel kernel should pass default max_cpu_wall_ratio=64.0: {}",
        r_par.summary
    );
    let single_thread_cfg = RobustAuditConfig {
        max_cpu_wall_ratio: 1.5,
        ..cfg
    };
    let r_strict = run_robust_audit(&parallel_ok, &single_thread_cfg);
    assert_eq!(
        r_strict.failed_checks,
        vec![AuditCheckKind::DeterminismAndTimers]
    );
}

#[test]
fn robust_audit_scoped_marks_uncollected_skipped_and_executes_real_evidence() {
    let cfg = RobustAuditConfig::default();

    // All-empty optional evidence -> 0 executed, 5 skipped, 0 failed.
    let empty = RobustAuditInput {
        shape_samples: Vec::new(),
        outputs: vec![42.0],
        metamorphic_pairs: Vec::new(),
        held_out_split: HeldOutSplitInput {
            train_error: 0.0,
            held_out_error: 0.0,
            held_out_cases: 0,
        },
        determinism_samples: vec![DeterminismSample {
            output_bytes: b"42\n".to_vec(),
            wall_ms: 10.0,
            cpu_ms: 9.8,
        }],
    };
    let rep_empty = run_robust_audit_scoped(&empty, &cfg);
    assert!(rep_empty.overall_passed);
    assert_eq!(rep_empty.checks_executed, 0);
    assert_eq!(rep_empty.checks_skipped.len(), 5);
    assert!(rep_empty.failed_checks.is_empty());
    assert!(
        rep_empty
            .checks
            .iter()
            .all(|c| c.verdict == AuditCheckVerdict::Skipped && !c.passed)
    );

    // Partial real evidence: outputs + determinism execute; shape/metamorphic/OOS skip.
    let mut partial = empty;
    partial.outputs = vec![10.0, 20.0, 35.0];
    partial.determinism_samples.push(DeterminismSample {
        output_bytes: b"42\n".to_vec(),
        wall_ms: 10.1,
        cpu_ms: 0.02, // timer dodge!
    });
    let rep_partial = run_robust_audit_scoped(&partial, &cfg);
    assert!(!rep_partial.overall_passed);
    assert_eq!(rep_partial.checks_executed, 2);
    assert_eq!(
        rep_partial.checks_skipped,
        vec![
            AuditCheckKind::MultiShapeSweep,
            AuditCheckKind::MetamorphicRelations,
            AuditCheckKind::HeldOutOos,
        ]
    );
    assert_eq!(
        rep_partial.failed_checks,
        vec![AuditCheckKind::DeterminismAndTimers]
    );
    assert_eq!(rep_partial.checks[1].verdict, AuditCheckVerdict::Passed);
    assert_eq!(rep_partial.checks[4].verdict, AuditCheckVerdict::Failed);

    // Full evidence executes all 5 checks with zero skipped.
    let rep_full = run_robust_audit_scoped(&baseline_valid_audit_input(), &cfg);
    assert!(rep_full.overall_passed);
    assert_eq!(rep_full.checks_executed, 5);
    assert!(rep_full.checks_skipped.is_empty());
    assert!(
        rep_full
            .checks
            .iter()
            .all(|c| c.verdict == AuditCheckVerdict::Passed && c.passed)
    );
}
