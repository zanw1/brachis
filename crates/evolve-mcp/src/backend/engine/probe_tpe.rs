//! Non-polluting diagnostic probes (`evolve_probe`: decompose, interleaved A/B bench,
//! record-only evidence) and hyperparameter search (`evolve_tpe_suggest`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::Utc;
use evolve_core::config::SandboxMode;
use evolve_core::eval::{
    DecomposeOptions, ProcessSpec, SandboxProfile, decompose_python_script_with_options,
    mann_whitney_u, measure_null_entry_us, run_timed_process_blocking, welch_ttest,
};
use evolve_core::model::{ParadigmAttempt, ParadigmStatus, TpeParamSpec, TpeSpace};
use evolve_core::tuner::TunerAlgorithm;
use uuid::Uuid;

use super::{EngineMcpBackend, ManagedRun, round_dp};
use crate::backend::BackendError;
use crate::types::*;

struct ProbeExecContext {
    sandbox: Option<SandboxProfile>,
    isolated: bool,
    env: Vec<(String, String)>,
    py_bin: String,
    ws: PathBuf,
    timeout: Duration,
}

fn median(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) * 0.5
    } else {
        sorted[mid]
    }
}

fn build_sandbox_for_run(run: &ManagedRun) -> Option<SandboxProfile> {
    if run.sandbox_mode == SandboxMode::TrustedHost {
        return None;
    }
    let mut writable = vec![run.workspace_dir.clone()];
    writable.extend(run.sandbox_writable_dirs.iter().cloned());
    Some(
        SandboxProfile::restricted(writable)
            .with_unix_sockets(run.allow_unix_sockets.iter().cloned()),
    )
}

fn probe_exec_context(run: &ManagedRun, timeout_override: Option<u64>) -> ProbeExecContext {
    let sandbox = build_sandbox_for_run(run);
    let isolated = run
        .base_config
        .evaluator
        .python_isolated_flags
        .unwrap_or_else(|| sandbox.is_some() && run.python_bin == "python3");
    let env: Vec<(String, String)> = run
        .base_config
        .evaluator
        .docker_env
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    ProbeExecContext {
        sandbox,
        isolated,
        env,
        py_bin: run.python_bin.clone(),
        ws: run.workspace_dir.clone(),
        timeout: Duration::from_secs(timeout_override.unwrap_or(run.timeout_secs).max(1)),
    }
}

fn validate_tpe_space(items: Vec<TpeParamInput>) -> Result<TpeSpace, BackendError> {
    let mut params = Vec::with_capacity(items.len());
    for p in items {
        if p.name.trim().is_empty() {
            return Err(BackendError::InvalidInput(
                "TPE parameter name must not be empty".to_owned(),
            ));
        }
        match p.kind.to_ascii_lowercase().as_str() {
            "int" => {
                let low_f = p.low.unwrap_or(0.0);
                let high_f = p.high.unwrap_or(10.0);
                if !low_f.is_finite() || !high_f.is_finite() {
                    return Err(BackendError::InvalidInput(format!(
                        "TPE int parameter {:?} bounds must be finite",
                        p.name
                    )));
                }
                let (low, high) = (low_f as i64, high_f as i64);
                if low > high {
                    return Err(BackendError::InvalidInput(format!(
                        "TPE int parameter {:?} has low ({low}) > high ({high})",
                        p.name
                    )));
                }
                params.push(TpeParamSpec::Int {
                    name: p.name,
                    low,
                    high,
                    step: None,
                });
            }
            "categorical" => {
                if p.choices.is_empty() {
                    return Err(BackendError::InvalidInput(format!(
                        "TPE categorical parameter {:?} must provide non-empty choices",
                        p.name
                    )));
                }
                params.push(TpeParamSpec::Categorical {
                    name: p.name,
                    choices: p.choices,
                });
            }
            _ => {
                let low = p.low.unwrap_or(0.0);
                let high = p.high.unwrap_or(1.0);
                if !low.is_finite() || !high.is_finite() || low > high {
                    return Err(BackendError::InvalidInput(format!(
                        "TPE float parameter {:?} has invalid bounds [{low}, {high}]",
                        p.name
                    )));
                }
                if p.log_scale && low <= 0.0 {
                    return Err(BackendError::InvalidInput(format!(
                        "TPE log_scale parameter {:?} requires low > 0 (got {low})",
                        p.name
                    )));
                }
                params.push(TpeParamSpec::Float {
                    name: p.name,
                    low,
                    high,
                    log_scale: p.log_scale,
                });
            }
        }
    }
    Ok(TpeSpace { params })
}

impl EngineMcpBackend {
    pub(super) async fn probe_impl(
        &self,
        params: ProbeParams,
    ) -> Result<ProbeOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        match params.mode {
            ProbeModeArg::RecordOnly => self.probe_record_only(&run, params).await,
            ProbeModeArg::Decompose => self.probe_decompose(&run, params).await,
            ProbeModeArg::AbBench => self.probe_ab_bench(&run, params).await,
        }
    }

    async fn probe_record_only(
        &self,
        run: &ManagedRun,
        params: ProbeParams,
    ) -> Result<ProbeOutput, BackendError> {
        let pname = params
            .paradigm
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                BackendError::InvalidInput(
                    "mode=record_only requires non-empty paradigm".to_owned(),
                )
            })?;
        let id = format!("par_{}", Uuid::now_v7().simple());
        let hypothesis = params
            .hypothesis
            .or_else(|| params.evidence_summary.clone())
            .unwrap_or_else(|| pname.to_owned());
        run.handle
            .record_paradigm_attempt(ParadigmAttempt {
                id: id.clone(),
                run_id: params.run_id.clone(),
                paradigm: pname.to_owned(),
                search_mode: None,
                hypothesis,
                candidate_id: None,
                status: params
                    .status
                    .map(ParadigmStatusArg::into_core)
                    .unwrap_or(ParadigmStatus::Proposed),
                baseline_score: params.baseline_score,
                achieved_score: params.achieved_score,
                bottleneck_delta: None,
                failure_reason: params.failure_reason,
                evidence_summary: params.evidence_summary,
                created_at: Utc::now(),
            })
            .await?;
        Ok(ProbeOutput {
            run_id: params.run_id,
            mode: ProbeModeArg::RecordOnly,
            archive_modified: false,
            decompose: None,
            breakdown_persisted: None,
            ab_bench: None,
            paradigm_attempt_id: Some(id),
            notes: Vec::new(),
        })
    }

    async fn probe_decompose(
        &self,
        run: &ManagedRun,
        params: ProbeParams,
    ) -> Result<ProbeOutput, BackendError> {
        let raw_target = params.target_path.as_deref().ok_or_else(|| {
            BackendError::InvalidInput("mode=decompose requires target_path".to_owned())
        })?;
        let rel = sanitize_relative_path(raw_target).map_err(BackendError::InvalidInput)?;
        let target_abs = run.workspace_dir.join(&rel);
        if !target_abs.is_file() {
            return Err(BackendError::InvalidInput(format!(
                "target_path not found: {}",
                target_abs.display()
            )));
        }
        let _guard = if run.exclusive_benchmark {
            Some(run.exclusive_eval_lock.lock().await)
        } else {
            None
        };
        let exec = probe_exec_context(run, params.timeout_secs);
        let repeats = params.repeats.unwrap_or(3).clamp(1, 20);
        let rep = tokio::task::spawn_blocking(move || {
            decompose_python_script_with_options(&DecomposeOptions {
                python_bin: &exec.py_bin,
                script_path: &target_abs,
                cwd: Some(&exec.ws),
                timeout: exec.timeout,
                repeats,
                sandbox: exec.sandbox.as_ref(),
                isolated_flags: exec.isolated,
                env: &exec.env,
            })
        })
        .await
        .map_err(|e| BackendError::Internal(format!("decompose join error: {e}")))??;
        let mut probe_notes = Vec::new();
        let persisted = if params.persist_breakdown.unwrap_or(false) {
            if rep.valid {
                let breakdown = rep.mutually_exclusive_phases();
                run.handle
                    .record_phase_breakdown(breakdown, Some(rep.compile_load_ms))
                    .await?;
                true
            } else {
                probe_notes.push(
                    "decompose subprocess exited non-zero; refused to persist invalid breakdown"
                        .to_owned(),
                );
                false
            }
        } else {
            false
        };
        Ok(ProbeOutput {
            run_id: params.run_id,
            mode: ProbeModeArg::Decompose,
            archive_modified: false,
            decompose: Some(DecomposeReportDto {
                null_entry_ms: round_dp(rep.null_entry_ms, 3),
                imports_only_ms: round_dp(rep.imports_only_ms, 3),
                compile_load_ms: round_dp(rep.compile_load_ms, 3),
                full_solve_ms: round_dp(rep.full_solve_ms, 3),
                imports_delta_ms: round_dp(rep.imports_delta_ms, 3),
                compile_delta_ms: round_dp(rep.compile_delta_ms, 3),
                solve_net_ms: round_dp(rep.solve_net_ms, 3),
                compile_tax_pct: round_dp(rep.compile_tax_pct, 1),
                valid: rep.valid,
                notes: rep.notes,
            }),
            breakdown_persisted: Some(persisted),
            ab_bench: None,
            paradigm_attempt_id: None,
            notes: probe_notes,
        })
    }

    async fn probe_ab_bench(
        &self,
        run: &ManagedRun,
        params: ProbeParams,
    ) -> Result<ProbeOutput, BackendError> {
        let raw_t = params.target_path.as_deref().ok_or_else(|| {
            BackendError::InvalidInput("mode=ab_bench requires target_path".to_owned())
        })?;
        let raw_c = params.compare_path.as_deref().ok_or_else(|| {
            BackendError::InvalidInput("mode=ab_bench requires compare_path".to_owned())
        })?;
        let target_abs = run
            .workspace_dir
            .join(sanitize_relative_path(raw_t).map_err(BackendError::InvalidInput)?);
        let compare_abs = run
            .workspace_dir
            .join(sanitize_relative_path(raw_c).map_err(BackendError::InvalidInput)?);
        if !target_abs.is_file() {
            return Err(BackendError::InvalidInput(format!(
                "target_path not found: {}",
                target_abs.display()
            )));
        }
        if !compare_abs.is_file() {
            return Err(BackendError::InvalidInput(format!(
                "compare_path not found: {}",
                compare_abs.display()
            )));
        }
        let input_abs = match params.input_path.as_deref() {
            Some(raw_i) => {
                let p = run
                    .workspace_dir
                    .join(sanitize_relative_path(raw_i).map_err(BackendError::InvalidInput)?);
                if !p.is_file() {
                    return Err(BackendError::InvalidInput(format!(
                        "input_path not found: {}",
                        p.display()
                    )));
                }
                Some(p)
            }
            None => None,
        };
        let _guard = if run.exclusive_benchmark {
            Some(run.exclusive_eval_lock.lock().await)
        } else {
            None
        };
        let exec = probe_exec_context(run, params.timeout_secs);
        let warmup = params.warmup.unwrap_or(1).min(10);
        let repeats = params.repeats.unwrap_or(5).clamp(2, 50);
        let null_repeats = params.null_repeats.unwrap_or(3).min(20);
        let alpha = params.alpha.unwrap_or(0.05).clamp(1e-6, 0.5);

        let (stats, notes) = tokio::task::spawn_blocking(
            move || -> Result<(AbBenchStats, Vec<String>), BackendError> {
                let prefix = |tail: Vec<String>| -> Vec<String> {
                    let mut a = if exec.isolated {
                        vec!["-P".into(), "-s".into()]
                    } else {
                        Vec::new()
                    };
                    a.extend(tail);
                    a
                };
                let mk_spec = |args: Vec<String>| {
                    let mut s = ProcessSpec::new(&exec.py_bin, prefix(args));
                    s.cwd = Some(exec.ws.clone());
                    s.timeout = exec.timeout;
                    s.sandbox = exec.sandbox.clone();
                    s.env = exec.env.clone();
                    s
                };
                let null_us = if null_repeats > 0 {
                    measure_null_entry_us(&mk_spec(vec!["-c".into(), "pass".into()]), null_repeats)?
                } else {
                    0
                };
                let run_script = |script: &Path| {
                    let mut args = vec![script.to_string_lossy().into_owned()];
                    if let Some(ref inp) = input_abs {
                        args.push(inp.to_string_lossy().into_owned());
                    }
                    run_timed_process_blocking(&mk_spec(args))
                };
                let mut notes = Vec::new();
                for w in 0..warmup {
                    let wt = run_script(&target_abs)?;
                    if !wt.succeeded() {
                        return Err(BackendError::InvalidInput(format!(
                            "ab_bench target failed during warmup {w} (exit={:?}, timed_out={}): {}",
                            wt.exit_code,
                            wt.timed_out,
                            compact_excerpt(&String::from_utf8_lossy(&wt.stderr), 200)
                        )));
                    }
                    let wc = run_script(&compare_abs)?;
                    if !wc.succeeded() {
                        return Err(BackendError::InvalidInput(format!(
                            "ab_bench compare failed during warmup {w} (exit={:?}, timed_out={}): {}",
                            wc.exit_code,
                            wc.timed_out,
                            compact_excerpt(&String::from_utf8_lossy(&wc.stderr), 200)
                        )));
                    }
                }
                let mut target_ms = Vec::with_capacity(repeats);
                let mut compare_ms = Vec::with_capacity(repeats);
                let mut raw_target_ms = Vec::with_capacity(repeats);
                let mut raw_compare_ms = Vec::with_capacity(repeats);
                for r in 0..repeats {
                    let (t_out, c_out) = if r.is_multiple_of(2) {
                        (run_script(&target_abs)?, run_script(&compare_abs)?)
                    } else {
                        let c = run_script(&compare_abs)?;
                        let t = run_script(&target_abs)?;
                        (t, c)
                    };
                    if !t_out.succeeded() {
                        return Err(BackendError::InvalidInput(format!(
                            "ab_bench target exited non-zero on repeat {r} (exit={:?}, timed_out={}): {}",
                            t_out.exit_code,
                            t_out.timed_out,
                            compact_excerpt(&String::from_utf8_lossy(&t_out.stderr), 200)
                        )));
                    }
                    if !c_out.succeeded() {
                        return Err(BackendError::InvalidInput(format!(
                            "ab_bench compare exited non-zero on repeat {r} (exit={:?}, timed_out={}): {}",
                            c_out.exit_code,
                            c_out.timed_out,
                            compact_excerpt(&String::from_utf8_lossy(&c_out.stderr), 200)
                        )));
                    }
                    target_ms.push(round_dp(t_out.net_cpu_us(null_us) as f64 / 1000.0, 3));
                    compare_ms.push(round_dp(c_out.net_cpu_us(null_us) as f64 / 1000.0, 3));
                    raw_target_ms.push(t_out.total_cpu_us as f64 / 1000.0);
                    raw_compare_ms.push(c_out.total_cpu_us as f64 / 1000.0);
                }
                let net_t_mean = target_ms.iter().sum::<f64>() / repeats as f64;
                let net_c_mean = compare_ms.iter().sum::<f64>() / repeats as f64;
                let raw_t_mean = raw_target_ms.iter().sum::<f64>() / repeats as f64;
                let raw_c_mean = raw_compare_ms.iter().sum::<f64>() / repeats as f64;
                let speedup = if net_t_mean > 0.05 && net_c_mean > 0.0 {
                    net_c_mean / net_t_mean
                } else if raw_t_mean > 0.0 && raw_c_mean > 0.0 {
                    notes.push(
                        "net CPU time saturated near null_entry baseline; speedup falls back to raw CPU ratio"
                            .to_owned(),
                    );
                    raw_c_mean / raw_t_mean
                } else {
                    1.0
                };
                let welch = welch_ttest(&target_ms, &compare_ms, alpha, false, false);
                let mw = mann_whitney_u(&target_ms, &compare_ms, alpha, false, false);
                let significant = match (&welch, &mw) {
                    (Some(w), Some(m)) if repeats * 2 >= 8 => w.significant && m.significant,
                    (Some(w), _) => w.significant,
                    _ => false,
                };
                Ok((
                    AbBenchStats {
                        target_mean_ms: round_dp(net_t_mean, 3),
                        compare_mean_ms: round_dp(net_c_mean, 3),
                        target_median_ms: round_dp(median(&target_ms), 3),
                        compare_median_ms: round_dp(median(&compare_ms), 3),
                        speedup: round_dp(speedup, 4),
                        p_value: welch.map(|w| round_dp(w.p_value, 6)),
                        mann_whitney_p_value: mw.map(|m| round_dp(m.p_value, 6)),
                        significant,
                        null_entry_ms: round_dp(null_us as f64 / 1000.0, 3),
                        repeats,
                        target_samples_ms: target_ms,
                        compare_samples_ms: compare_ms,
                    },
                    notes,
                ))
            },
        )
        .await
        .map_err(|e| BackendError::Internal(format!("ab_bench join error: {e}")))??;

        Ok(ProbeOutput {
            run_id: params.run_id,
            mode: ProbeModeArg::AbBench,
            archive_modified: false,
            decompose: None,
            breakdown_persisted: None,
            ab_bench: Some(stats),
            paradigm_attempt_id: None,
            notes,
        })
    }

    pub(super) async fn tpe_suggest_impl(
        &self,
        params: TpeSuggestParams,
    ) -> Result<TpeSuggestOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let src = params
            .source_path
            .as_deref()
            .map(|rel| {
                let safe = sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?;
                fs::read_to_string(run.workspace_dir.join(safe)).map_err(|e| {
                    BackendError::InvalidInput(format!("failed to read source_path: {e}"))
                })
            })
            .transpose()?;
        let space = params.params.map(validate_tpe_space).transpose()?;
        let algo = match params
            .algorithm
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("sobol") => TunerAlgorithm::Sobol,
            Some("cmaes" | "cma_es") => TunerAlgorithm::CmaEs,
            Some("nsga2") => TunerAlgorithm::Nsga2,
            #[cfg(feature = "gp-ego")]
            Some("gp_ego" | "gpego" | "ego") => TunerAlgorithm::GpEgo,
            #[cfg(not(feature = "gp-ego"))]
            Some("gp_ego" | "gpego" | "ego") => {
                return Err(BackendError::InvalidInput(
                    "algorithm 'gp_ego' requires building evolve-mcp/evolve-core with --features gp-ego"
                        .to_owned(),
                ));
            }
            _ => TunerAlgorithm::MultivariateTpe,
        };
        let (trial, _) = run.handle.tpe_suggest(src.as_deref(), space, algo).await?;
        Ok(TpeSuggestOutput {
            run_id: params.run_id,
            trial_id: trial.trial_id,
            algorithm: format!("{algo:?}").to_ascii_lowercase(),
            params: trial.params,
            note:
                "apply values natively and pass tpe_trial_id to evolve_evaluate to close the loop"
                    .to_owned(),
        })
    }
}
