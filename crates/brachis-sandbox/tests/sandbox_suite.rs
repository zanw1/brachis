//! Integration tests for `brachis-sandbox`: CEL gate, Monty Code Mode,
//! Wasmtime Cranelift sandbox, and 5-check anti-reward-hacking audit.

use std::collections::BTreeMap;
use std::time::Duration;

use brachis_sandbox::{
    AuditCheckKind, CelGatePredicate, CelMetricValue, CodeModeConfig, CodeModeHost,
    DeterminismSample, HeldOutSplitInput, MetamorphicPair, RobustAuditConfig, RobustAuditInput,
    SandboxError, ShapeRunSample, WasmSandbox, WasmSandboxConfig, WasmTrapReason,
    cel_gate::classify_bucket, run_code_mode, run_robust_audit,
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

#[test]
fn wasm_sandbox_fuel_epoch_store_isolation_and_nan_canonicalization() {
    let add_wat = r#"
(module
  (func (export "add_scaled") (param i64 i64) (result i64)
    local.get 0
    local.get 1
    i64.const 3
    i64.mul
    i64.add))
"#;
    let wasm = wat::parse_str(add_wat).expect("parse WAT");
    let sandbox = WasmSandbox::new(WasmSandboxConfig {
        max_fuel: 1_000,
        ..WasmSandboxConfig::default()
    })
    .expect("create sandbox");
    let module = sandbox.compile_module(&wasm).expect("compile module");
    let out = sandbox
        .invoke_i64_binary(&module, "add_scaled", 10, 4)
        .expect("invoke add_scaled");
    assert_eq!(out.result_i64, 22);
    assert!(out.fuel_consumed > 0);
    assert_eq!(out.fuel_consumed + out.fuel_remaining, 1_000);

    // Out-of-fuel trap on infinite loop, followed by clean execution on a fresh Store.
    let spin_wat = r#"
(module
  (global $dirty (mut i64) (i64.const 0))
  (func (export "spin") (result i64)
    (loop $l
      global.get $dirty
      i64.const 1
      i64.add
      global.set $dirty
      br $l)
    global.get $dirty)
  (func (export "get_global") (result i64)
    global.get $dirty))
"#;
    let spin_wasm = wat::parse_str(spin_wat).expect("parse spin WAT");
    let spin_mod = sandbox.compile_module(&spin_wasm).expect("compile spin");
    let trap_err = sandbox
        .invoke_i64_nullary(&spin_mod, "spin")
        .expect_err("spin must exhaust fuel");
    match trap_err {
        SandboxError::WasmTrap {
            reason,
            fuel_consumed,
            ..
        } => {
            assert_eq!(reason, WasmTrapReason::OutOfFuel);
            assert!(fuel_consumed > 0);
        }
        other => panic!("expected OutOfFuel trap, got {other:?}"),
    }
    // Fresh Store guarantees zero leaked state after trap.
    let clean = sandbox
        .invoke_i64_nullary(&spin_mod, "get_global")
        .expect("fresh store after trap");
    assert_eq!(clean.result_i64, 0);

    // Epoch interruption halts an infinite loop even with huge fuel budget.
    let epoch_sandbox = WasmSandbox::new(WasmSandboxConfig {
        max_fuel: u64::MAX / 2,
        epoch_deadline_ticks: 1,
        ..WasmSandboxConfig::default()
    })
    .expect("create epoch sandbox");
    let epoch_mod = epoch_sandbox
        .compile_module(&spin_wasm)
        .expect("compile epoch mod");
    let epoch_err = epoch_sandbox
        .invoke_i64_with_timeout(&epoch_mod, "spin", Duration::from_millis(25))
        .expect_err("epoch watchdog must interrupt loop");
    assert!(
        matches!(
            epoch_err,
            SandboxError::WasmTrap {
                reason: WasmTrapReason::EpochInterrupt,
                ..
            }
        ),
        "expected EpochInterrupt, got {epoch_err:?}"
    );

    // Concurrent cloned WasmSandbox timed calls must not cross-interrupt each other.
    let work_wat = r#"
(module
  (func (export "bounded_sum") (result i64)
    (local $i i64)
    (local $acc i64)
    (loop $l
      local.get $acc
      local.get $i
      i64.add
      local.set $acc
      local.get $i
      i64.const 1
      i64.add
      local.tee $i
      i64.const 200000
      i64.lt_s
      br_if $l)
    local.get $acc))
"#;
    let work_mod = epoch_sandbox
        .compile_module(&wat::parse_str(work_wat).expect("parse work"))
        .expect("compile work");
    let sb_spin = epoch_sandbox.clone();
    let spin_handle = std::thread::spawn(move || {
        sb_spin.invoke_i64_with_timeout(&epoch_mod, "spin", Duration::from_millis(10))
    });
    let sb_work = epoch_sandbox.clone();
    let work_res = sb_work
        .invoke_i64_with_timeout(&work_mod, "bounded_sum", Duration::from_secs(5))
        .expect("sibling call must not be cross-interrupted");
    assert_eq!(work_res.result_i64, 199_999 * 200_000 / 2);
    assert!(matches!(
        spin_handle.join().expect("join spin"),
        Err(SandboxError::WasmTrap {
            reason: WasmTrapReason::EpochInterrupt,
            ..
        })
    ));

    // StoreLimits rejects memory.grow beyond configured cap.
    let grow_wat = r#"
(module
  (memory 1)
  (func (export "blow_mem") (result i64)
    i32.const 512
    memory.grow
    i64.extend_i32_s))
"#;
    let grow_mod = sandbox
        .compile_module(&wat::parse_str(grow_wat).expect("parse grow"))
        .expect("compile grow");
    let grow_res = sandbox.invoke_i64_nullary(&grow_mod, "blow_mem");
    // trap_on_grow_failure(true) turns oversized grow into a MemoryLimit trap.
    assert!(
        matches!(
            grow_res,
            Err(SandboxError::WasmTrap {
                reason: WasmTrapReason::MemoryLimit,
                ..
            })
        ),
        "expected MemoryLimit trap, got {grow_res:?}"
    );

    // Cranelift NaN canonicalization returns identical bit patterns for distinct NaN payloads.
    let nan_wat = r#"
(module
  (func (export "canon_nan") (param f64) (result i64)
    local.get 0
    f64.const 0.0
    f64.add
    i64.reinterpret_f64))
"#;
    let nan_mod = sandbox
        .compile_module(&wat::parse_str(nan_wat).expect("parse nan"))
        .expect("compile nan");
    let n1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let n2 = f64::from_bits(0x7ff8_0000_0000_1234);
    let r1 = sandbox
        .invoke_f64_bits(&nan_mod, "canon_nan", n1)
        .expect("nan1");
    let r2 = sandbox
        .invoke_f64_bits(&nan_mod, "canon_nan", n2)
        .expect("nan2");
    assert_eq!(r1.result_i64, r2.result_i64);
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
}
