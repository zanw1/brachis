//! Sandboxed active CEGIS fuzzing & pure-Rust `oxiz` `QF_BV` equivalence verification
//! invoked when `OperatorNode::AdversarialCegisFuzz` is selected by `AutonomousRunner`.

use std::path::Path;
use std::time::Duration;

use brachis_core::cegis::{
    BvDomainAssumptions, CommandTarget, CounterexampleEntry, CounterexampleShrinker,
    DualOracleVerifier, OracleConfig, ShrinkerConfig, SmtCheckOutcome, verify_bv_equiv,
};
use brachis_core::eval::{RlimitConfig, SandboxProfile};
use brachis_core::{EngineHandle, TaskTicket};
use tracing::warn;

use super::synthesis::find_aegraph_target;

/// Actively drives sandboxed `DualOracleVerifier` + `CounterexampleShrinker` and `oxiz` `QF_BV`
/// checks when `AdversarialCegisFuzz` is selected, persisting discovered counterexamples before
/// LLM repair.
pub(super) async fn run_active_cegis_fuzz(
    engine: &EngineHandle,
    ticket: &mut TaskTicket,
    lang: &str,
) -> bool {
    let mut ran_active_check = false;
    let mut discovered: Vec<CounterexampleEntry> = Vec::new();
    let archive_before = engine.counterexample_archive().await;

    // 1. Differential dual-oracle check + ddmin shrinking under SandboxProfile + rlimits.
    if lang.eq_ignore_ascii_case("python")
        && let Some(parent) = ticket.parent.as_ref()
    {
        let mut progs = engine
            .search_archive(brachis_core::storage::sqlite::CandidateQuery {
                limit: 32,
                ..Default::default()
            })
            .await
            .unwrap_or_default();
        progs.sort_by_key(|p| (p.iteration_found, p.created_at));
        if let Some(seed) = progs
            .into_iter()
            .find(|p| p.id != parent.id && p.code.trim() != parent.code.trim())
        {
            let (seed_code, cand_code) = (seed.code, parent.code.clone());
            let mut probe_inputs: Vec<Vec<u8>> = archive_before
                .entries()
                .iter()
                .take(4)
                .map(|e| e.input_bytes.clone())
                .collect();
            if probe_inputs.is_empty() {
                probe_inputs = vec![b"0\n".to_vec(), b"1\n".to_vec(), b"4\n1 2 3 4\n".to_vec()];
            }
            let cegis_out = tokio::task::spawn_blocking(move || -> Vec<CounterexampleEntry> {
                let stage = std::env::temp_dir().join(format!(
                    "brachis-cegis-auto-{}",
                    uuid::Uuid::now_v7().simple()
                ));
                if std::fs::create_dir_all(&stage).is_err() {
                    return Vec::new();
                }
                let (seed_p, cand_p) = (stage.join("seed.py"), stage.join("cand.py"));
                let mut found = Vec::new();
                if std::fs::write(&seed_p, &seed_code).is_ok()
                    && std::fs::write(&cand_p, &cand_code).is_ok()
                {
                    let sandbox = SandboxProfile::restricted(vec![stage.clone()]);
                    let rlimits = RlimitConfig {
                        cpu_secs: Some(4),
                        nofile: Some(256),
                        nproc: Some(16),
                        address_space_bytes: None,
                    };
                    let mk = |p: &Path| CommandTarget {
                        program: "python3".to_owned(),
                        args: vec![p.to_string_lossy().into_owned()],
                        cwd: Some(stage.clone()),
                        env: Vec::new(),
                        sandbox: Some(sandbox.clone()),
                        rlimits: Some(rlimits.clone()),
                    };
                    let (st, ct) = (mk(&seed_p), mk(&cand_p));
                    let verifier = DualOracleVerifier::new(OracleConfig {
                        hard_timeout: Duration::from_secs(2),
                        ..OracleConfig::default()
                    });
                    let shrinker = CounterexampleShrinker::new(ShrinkerConfig {
                        max_oracle_evals: 16,
                        preserve_exact_failure_kind: false,
                    });
                    for inp in &probe_inputs {
                        if let Ok(rep) = verifier.verify(&st, &ct, inp)
                            && rep.is_counterexample()
                            && let Ok(Some(shrunk)) = shrinker.shrink(&verifier, &st, &ct, inp)
                        {
                            found.push(shrunk);
                            break;
                        }
                    }
                }
                if let Err(err) = std::fs::remove_dir_all(&stage) {
                    tracing::debug!(error = %err, "cleanup auto cegis stage dir");
                }
                found
            })
            .await;
            ran_active_check = true;
            if let Ok(entries) = cegis_out {
                discovered.extend(entries);
            }
        }
    }

    // 2. Pure-Rust `oxiz` QF_BV equivalence spot-check on extracted parent/eqsat expressions.
    if let Some(parent) = ticket.parent.as_ref()
        && let Some((_, target_code, ae_lang, fn_name)) =
            find_aegraph_target(parent, lang, &ticket.bottleneck_attribution)
        && let Ok((_ae_rep, eqsat_reps)) = engine
            .optimize_function_aegraph(target_code, &fn_name, ae_lang, None)
            .await
    {
        for rep in eqsat_reps
            .iter()
            .take(4)
            .filter(|r| r.input_sexpr != r.optimized_sexpr)
        {
            ran_active_check = true;
            if let SmtCheckOutcome::Counterexample { model_text } = verify_bv_equiv(
                &rep.input_sexpr,
                &rep.optimized_sexpr,
                64,
                BvDomainAssumptions::default(),
            ) {
                let bytes = model_text.into_bytes();
                discovered.push(CounterexampleEntry {
                    input_sha256: brachis_core::code::code_sha256(&String::from_utf8_lossy(&bytes)),
                    shrunk_len: bytes.len(),
                    original_len: bytes.len(),
                    input_bytes: bytes,
                    expected_seed_stdout: rep.input_sexpr.as_bytes().to_vec(),
                    verdict_kind: "smt_bv_counterexample".to_owned(),
                    complexity_regret: 1.0,
                });
            }
        }
    }

    if !discovered.is_empty()
        && let Err(err) = engine.persist_counterexamples(discovered).await
    {
        warn!(error = %err, "failed persisting active CEGIS counterexamples");
    }
    let archive = engine.counterexample_archive().await;
    let count = archive.len();
    if count > 0 {
        let samples: Vec<String> = archive
            .entries()
            .iter()
            .take(3)
            .map(|e| {
                format!(
                    "{}(len={}, regret={:.3})",
                    e.verdict_kind, e.shrunk_len, e.complexity_regret
                )
            })
            .collect();
        ticket.selection.prompt_context.insert(
            "counterexample_summary".to_owned(),
            serde_json::Value::String(format!(
                "counterexamples={count}; samples=[{}]",
                samples.join(", ")
            )),
        );
        true
    } else {
        ticket.selection.prompt_context.insert(
            "counterexample_summary".to_owned(),
            serde_json::Value::String(if ran_active_check {
                "counterexamples=0 (active CEGIS verification passed on probe inputs)".to_owned()
            } else {
                "counterexamples=0 (no minimized adversarial failures archived yet)".to_owned()
            }),
        );
        ran_active_check
    }
}
