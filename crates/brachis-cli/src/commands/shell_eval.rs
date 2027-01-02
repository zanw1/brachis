//! Sandboxed shell evaluator and JSON status/telemetry parsing for `brachis run`.

use super::{extract_json_score, last_json_object};
use async_trait::async_trait;
use brachis_core::eval::{
    sandbox::SandboxProfile,
    timing::{ProcessSpec, TimedOutput, run_timed_process_blocking},
};
use brachis_core::{
    BrachisError, EvalEvidence, EvalPipeline, EvalReport, EvalStatus, EvalTier, EvaluatorConfig,
    IntegrityChecks, MeasurementTensor, Proposal, SampleStats, SandboxHandle, SandboxMode,
};
use chrono::Utc;
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::PathBuf, time::Duration};

/// Sandboxed `sh -c` evaluator staging single-file or multi-file candidates and parsing trailing JSON telemetry.
pub(super) struct ShellEvaluator {
    command: String,
    program_suffix: String,
    python_bin: Option<String>,
    timeout: Duration,
    enable_artifacts: bool,
    sandbox_mode: SandboxMode,
    allow_unix_sockets: Vec<PathBuf>,
    sandbox_writable_dirs: Vec<PathBuf>,
    memory_limit_mb: Option<u64>,
    max_processes: Option<u32>,
    extra_env: BTreeMap<String, String>,
}

impl ShellEvaluator {
    /// Builds a [`ShellEvaluator`] from `EvaluatorConfig` and normalized candidate filename suffix.
    #[must_use]
    pub(super) fn from_config_with_suffix(
        command: String,
        cfg: &EvaluatorConfig,
        program_suffix: String,
    ) -> Self {
        let normalized_suffix = if program_suffix.trim().is_empty() {
            ".src".to_owned()
        } else if program_suffix.starts_with('.') {
            program_suffix
        } else {
            format!(".{program_suffix}")
        };
        Self {
            command,
            program_suffix: normalized_suffix,
            python_bin: cfg.python_bin.clone(),
            timeout: Duration::from_secs(cfg.timeout_secs.max(1)),
            enable_artifacts: cfg.enable_artifacts,
            sandbox_mode: cfg.sandbox_mode,
            allow_unix_sockets: cfg.allow_unix_sockets.clone(),
            sandbox_writable_dirs: cfg.sandbox_writable_dirs.clone(),
            memory_limit_mb: cfg.memory_limit_mb,
            max_processes: cfg.max_processes,
            extra_env: cfg.docker_env.clone(),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(super) fn from_config(command: String, cfg: &EvaluatorConfig) -> Self {
        Self::from_config_with_suffix(command, cfg, ".src".to_owned())
    }
}

#[async_trait]
impl EvalPipeline for ShellEvaluator {
    fn requires_global_benchmark_lease(&self) -> bool {
        true
    }

    async fn evaluate(
        &self,
        proposal: &Proposal,
        sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> brachis_core::Result<EvalReport> {
        let wt = sandbox.worktree_path.clone();
        let stage_dir = wt.join(format!("candidate_stage_{}", proposal.id));
        let mut cand_file = wt.join(format!("candidate_{}{}", proposal.id, self.program_suffix));
        if !proposal.candidate_files.is_empty() {
            fs::create_dir_all(&stage_dir).map_err(|e| BrachisError::io_path(&stage_dir, e))?;
            for (rel, content) in &proposal.candidate_files {
                let safe_rel = brachis_core::eval::python_bridge::validate_candidate_rel_path(rel)?;
                let dest = stage_dir.join(&safe_rel);
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
                }
                fs::write(&dest, content).map_err(|e| BrachisError::io_path(&dest, e))?;
            }
            if let Some(ep) = proposal
                .entrypoint_path
                .as_deref()
                .or_else(|| proposal.candidate_files.keys().next().map(String::as_str))
            {
                let safe_ep = brachis_core::eval::python_bridge::validate_candidate_rel_path(ep)?;
                cand_file = stage_dir.join(safe_ep);
            }
        } else {
            if let Some(parent) = cand_file.parent() {
                fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            }
            fs::write(&cand_file, &proposal.proposed_code)
                .map_err(|e| BrachisError::io_path(&cand_file, e))?;
        }
        let mut spec = ProcessSpec::new("sh", vec!["-c".to_owned(), self.command.clone()]);
        spec.cwd = Some(wt.clone());
        spec.timeout = self.timeout;
        spec.env
            .push(("BRACHIS_WORKSPACE_DIR".to_owned(), wt.display().to_string()));
        spec.env
            .push(("EVOLVE_WORKSPACE_DIR".to_owned(), wt.display().to_string()));
        spec.env.push((
            "EVOLVE_CANDIDATE_PATH".to_owned(),
            cand_file.display().to_string(),
        ));
        if !proposal.candidate_files.is_empty() {
            spec.env.push((
                "BRACHIS_CANDIDATE_DIR".to_owned(),
                stage_dir.display().to_string(),
            ));
            spec.env.push((
                "EVOLVE_CANDIDATE_DIR".to_owned(),
                stage_dir.display().to_string(),
            ));
        }
        if let Some(ref py) = self.python_bin {
            spec.env.push(("EVOLVE_PYTHON_BIN".to_owned(), py.clone()));
        }
        if std::env::var_os("BRACHIS_BIN").is_none()
            && std::env::var_os("EVOLVE_BIN").is_none()
            && let Ok(exe) = std::env::current_exe()
            && matches!(
                exe.file_stem().and_then(|s| s.to_str()),
                Some("brachis") | Some("evolve")
            )
        {
            spec.env
                .push(("BRACHIS_BIN".to_owned(), exe.display().to_string()));
            spec.env
                .push(("EVOLVE_BIN".to_owned(), exe.display().to_string()));
        }
        for (k, v) in &self.extra_env {
            spec.env.push((k.clone(), v.clone()));
        }
        spec.max_memory_bytes = self
            .memory_limit_mb
            .map(|mb| mb.saturating_mul(1024 * 1024));
        spec.rlimits.address_space_bytes = spec.max_memory_bytes;
        spec.rlimits.nproc = self.max_processes.map(u64::from);
        spec.sandbox = if self.sandbox_mode == SandboxMode::TrustedHost {
            None
        } else {
            spec.env
                .push(("EVOLVE_BENCH_SANDBOX".to_owned(), "trusted-host".to_owned()));
            let mut writable = vec![wt];
            writable.extend(self.sandbox_writable_dirs.iter().cloned());
            Some(
                SandboxProfile::restricted(writable)
                    .with_unix_sockets(self.allow_unix_sockets.iter().cloned()),
            )
        };
        let res = tokio::task::spawn_blocking(move || run_timed_process_blocking(&spec)).await;
        if !proposal.candidate_files.is_empty() {
            if let Err(err) = fs::remove_dir_all(&stage_dir) {
                tracing::debug!(path = %stage_dir.display(), error = %err, "failed removing shell candidate stage dir");
            }
        } else if let Err(err) = fs::remove_file(&cand_file) {
            tracing::debug!(path = %cand_file.display(), error = %err, "failed removing shell candidate temp file");
        }
        let timed =
            res.map_err(|e| BrachisError::Internal(format!("evaluator join error: {e}")))??;
        let (stdout, stderr) = (
            String::from_utf8_lossy(&timed.stdout).into_owned(),
            String::from_utf8_lossy(&timed.stderr).into_owned(),
        );
        let raw_json = last_json_object(&stdout);
        let status = parse_eval_status(raw_json.as_ref(), &timed);
        let trusted_json = timed.succeeded().then_some(raw_json.as_ref()).flatten();
        let primary_score = trusted_json.and_then(extract_json_score);
        let mut scalar_scores: BTreeMap<String, f64> = trusted_json
            .and_then(Value::as_object)
            .map(|m| {
                m.iter()
                    .filter_map(|(k, v)| {
                        v.as_f64().filter(|f| f.is_finite()).map(|f| (k.clone(), f))
                    })
                    .collect()
            })
            .unwrap_or_default();
        if trusted_json.is_some() {
            scalar_scores
                .entry("minor_page_faults".to_owned())
                .or_insert(timed.minor_page_faults as f64);
            scalar_scores
                .entry("major_page_faults".to_owned())
                .or_insert(timed.major_page_faults as f64);
            if let Some(ref perf) = timed.hardware_perf {
                if let Some(inst) = perf.instructions {
                    scalar_scores
                        .entry("hw_instructions".to_owned())
                        .or_insert(inst as f64);
                }
                if let Some(cyc) = perf.cycles {
                    scalar_scores
                        .entry("hw_cycles".to_owned())
                        .or_insert(cyc as f64);
                }
            }
        }
        let per_task_scores = extract_f64_map(trusted_json, "per_task_scores");
        let phase_breakdown_ms = extract_f64_map(trusted_json, "phase_breakdown_ms");
        let compile_tax_ms = trusted_json.and_then(|v| {
            v.get("compile_tax_ms")
                .or_else(|| v.get("compile_load_ms"))
                .and_then(Value::as_f64)
                .filter(|f| f.is_finite())
        });
        let sample_stats = extract_sample_stats(trusted_json);
        let cost_usd = trusted_json.and_then(|v| {
            v.get("cost_usd")
                .and_then(Value::as_f64)
                .filter(|f| f.is_finite())
        });
        let null_model_delta = trusted_json.and_then(|v| {
            v.get("null_model_delta")
                .and_then(Value::as_f64)
                .filter(|f| f.is_finite())
        });
        let trace_summary = raw_json.as_ref().and_then(|v| {
            v.get("trace_summary")
                .and_then(Value::as_str)
                .map(str::to_owned)
        });
        let runtime_ms = trusted_json
            .and_then(|v| v.get("runtime_ms").and_then(Value::as_f64))
            .filter(|f| f.is_finite())
            .or(Some(timed.total_cpu_us as f64 / 1000.0));
        let artifacts = if self.enable_artifacts {
            extract_json_artifacts(raw_json.as_ref())
        } else {
            BTreeMap::new()
        };
        let error_message = if timed.timed_out {
            Some(format!(
                "evaluator timed out after {}ms",
                self.timeout.as_millis()
            ))
        } else if timed.memory_exceeded {
            Some("evaluator exceeded memory limit".to_owned())
        } else if timed.process_limit_exceeded {
            Some("evaluator exceeded process limit".to_owned())
        } else if timed.cancelled {
            Some("evaluator cancelled".to_owned())
        } else if !timed.succeeded() {
            Some(format!(
                "evaluator exited with {:?} (signal {:?})",
                timed.exit_code, timed.signal
            ))
        } else if raw_json.is_none() {
            Some("evaluator exited 0 without emitting a JSON object".to_owned())
        } else if let Some(msg) = raw_json.as_ref().and_then(|v| {
            v.get("error_message")
                .or_else(|| v.get("error"))
                .and_then(Value::as_str)
        }) {
            Some(msg.to_owned())
        } else {
            (status != EvalStatus::Passed).then(|| format!("evaluator reported status {status:?}"))
        };
        Ok(EvalReport {
            candidate_id: proposal.id,
            status,
            tier,
            primary_score,
            measurements: MeasurementTensor {
                scalar_scores,
                per_task_scores,
                phase_breakdown_ms,
                compile_tax_ms,
                sample_stats,
                runtime_ms,
                cost_usd,
                artifacts: artifacts.clone(),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence {
                stdout,
                stderr,
                trace_summary,
                artifacts,
                raw_json,
            },
            integrity: IntegrityChecks {
                null_model_delta,
                ..IntegrityChecks::default()
            },
            duration_ms: timed.wall_time_us / 1000,
            evaluated_at: Utc::now(),
            error_message,
        })
    }
}

fn extract_f64_map(raw: Option<&Value>, key: &str) -> BTreeMap<String, f64> {
    raw.and_then(|v| v.get(key))
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| v.as_f64().filter(|f| f.is_finite()).map(|f| (k.clone(), f)))
                .collect()
        })
        .unwrap_or_default()
}

fn extract_sample_stats(raw: Option<&Value>) -> BTreeMap<String, SampleStats> {
    let Some(obj) = raw
        .and_then(|v| v.get("sample_stats"))
        .and_then(Value::as_object)
    else {
        return BTreeMap::new();
    };
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        if let Ok(stats) = serde_json::from_value::<SampleStats>(v.clone()) {
            out.insert(k.clone(), stats);
        } else if let Some(arr) = v.as_array() {
            let vals: Vec<f64> = arr
                .iter()
                .filter_map(Value::as_f64)
                .filter(|f| f.is_finite())
                .collect();
            if !vals.is_empty() {
                out.insert(
                    k.clone(),
                    brachis_core::eval::makefun::compute_sample_stats(&vals),
                );
            }
        }
    }
    out
}

fn extract_json_artifacts(raw: Option<&Value>) -> BTreeMap<String, String> {
    raw.and_then(|v| v.get("artifacts"))
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .map(|(k, v)| {
                    let s = match v {
                        Value::String(st) => st.clone(),
                        other => other.to_string(),
                    };
                    (k.clone(), s)
                })
                .collect()
        })
        .unwrap_or_default()
}

fn parse_eval_status(raw: Option<&Value>, timed: &TimedOutput) -> EvalStatus {
    if timed.timed_out {
        return EvalStatus::TimedOut;
    }
    if timed.memory_exceeded || timed.process_limit_exceeded || timed.cancelled {
        return EvalStatus::Failed;
    }
    let json_status = raw
        .and_then(|v| v.get("status"))
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase);
    if !timed.succeeded() {
        return match json_status.as_deref() {
            Some("rejected") => EvalStatus::Rejected,
            Some("timed_out") => EvalStatus::TimedOut,
            Some("error") => EvalStatus::Error,
            _ => EvalStatus::Failed,
        };
    }
    if raw.is_none() {
        return EvalStatus::Failed;
    }
    match json_status.as_deref() {
        Some("passed") | None => EvalStatus::Passed,
        Some("failed") => EvalStatus::Failed,
        Some("rejected") => EvalStatus::Rejected,
        Some("timed_out") => EvalStatus::TimedOut,
        Some("error") => EvalStatus::Error,
        Some("skipped") => EvalStatus::Skipped,
        Some(_) => EvalStatus::Failed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brachis_core::{CandidateId, IslandId, VariationOpKind};

    fn test_proposal() -> Proposal {
        Proposal {
            id: CandidateId::new(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Seed,
            proposed_code: "print(1)\n".to_owned(),
            diff_patch: None,
            rationale: None,
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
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

    #[tokio::test]
    async fn shell_evaluator_extracts_artifacts_into_evidence_and_measurements() {
        let dir = std::env::temp_dir().join(format!("evolve-shell-art-{}", uuid::Uuid::now_v7()));
        fs::create_dir_all(&dir).unwrap();
        let ev = ShellEvaluator::from_config(
            r#"echo '{"combined_score":0.75,"artifacts":{"reasoning":"fast","steps":3}}'"#
                .to_owned(),
            &EvaluatorConfig {
                timeout_secs: 5,
                enable_artifacts: true,
                ..EvaluatorConfig::default()
            },
        );
        let prop = test_proposal();
        let sb = SandboxHandle {
            id: "sb".to_owned(),
            worktree_path: dir.clone(),
            branch: None,
            base_oid: brachis_core::GitOid::new("HEAD"),
            created_at: Utc::now(),
        };
        let report = ev.evaluate(&prop, &sb, EvalTier::Full).await.unwrap();
        assert_eq!(report.primary_score, Some(0.75));
        assert_eq!(
            report
                .evidence
                .artifacts
                .get("reasoning")
                .map(String::as_str),
            Some("fast")
        );
        assert_eq!(
            report.evidence.artifacts.get("steps").map(String::as_str),
            Some("3")
        );
        assert_eq!(
            report
                .measurements
                .artifacts
                .get("reasoning")
                .map(String::as_str),
            Some("fast")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn final_signoff_medium7_shell_evaluator_rejects_crashed_and_nproc_exceeded() {
        let dir = std::env::temp_dir().join(format!(
            "brachis-cli-med7-bypass-{}",
            uuid::Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&dir).unwrap();
        let prop = test_proposal();
        let sb = SandboxHandle {
            id: "sb".into(),
            worktree_path: dir.clone(),
            branch: None,
            base_oid: brachis_core::GitOid::new("HEAD"),
            created_at: Utc::now(),
        };

        // 1. Subprocess prints {"status":"passed","combined_score":999,"per_task_scores":{"t1":999}} then exits non-zero.
        let ev_crash = ShellEvaluator::from_config_with_suffix(
            r#"echo '{"status":"passed","combined_score":999,"per_task_scores":{"t1":999}}'; exit 1"#
                .to_owned(),
            &EvaluatorConfig {
                timeout_secs: 5,
                sandbox_mode: SandboxMode::TrustedHost,
                ..EvaluatorConfig::default()
            },
            ".py".to_owned(),
        );
        let rep = ev_crash
            .evaluate(&prop, &sb, EvalTier::Full)
            .await
            .expect("eval crash");
        assert_eq!(
            rep.status,
            EvalStatus::Failed,
            "crashed process must NEVER be accepted as Passed even with forged stdout JSON"
        );
        assert_eq!(rep.primary_score, None);
        assert!(
            rep.measurements.scalar_scores.is_empty()
                && rep.measurements.per_task_scores.is_empty(),
            "crashed process must NOT leak forged metrics: {:?}",
            rep.measurements
        );
        assert!(
            rep.error_message
                .as_deref()
                .is_some_and(|m| m.contains("exited with")),
            "unexpected error_message: {:?}",
            rep.error_message
        );

        // 2. Exit 0 with unrecognized status or empty non-JSON stdout must fail closed.
        let ev_bogus = ShellEvaluator::from_config_with_suffix(
            r#"echo '{"status":"bogus_crash","combined_score":999}'"#.to_owned(),
            &EvaluatorConfig {
                timeout_secs: 5,
                sandbox_mode: SandboxMode::TrustedHost,
                ..EvaluatorConfig::default()
            },
            ".py".to_owned(),
        );
        let rep_bogus = ev_bogus
            .evaluate(&prop, &sb, EvalTier::Full)
            .await
            .expect("eval bogus");
        assert_eq!(rep_bogus.status, EvalStatus::Failed);

        let ev_empty = ShellEvaluator::from_config_with_suffix(
            "echo 'plain text without json'".to_owned(),
            &EvaluatorConfig {
                timeout_secs: 5,
                sandbox_mode: SandboxMode::TrustedHost,
                ..EvaluatorConfig::default()
            },
            ".py".to_owned(),
        );
        let rep_empty = ev_empty
            .evaluate(&prop, &sb, EvalTier::Full)
            .await
            .expect("eval empty");
        assert_eq!(rep_empty.status, EvalStatus::Failed);
        assert!(
            rep_empty
                .error_message
                .as_deref()
                .is_some_and(|m| m.contains("without emitting a JSON object")),
            "unexpected empty-json error: {:?}",
            rep_empty.error_message
        );

        // 3. process_limit_exceeded must force EvalStatus::Failed even if exit_code=0 & stdout says passed.
        let forged_json = serde_json::json!({"status": "passed", "combined_score": 999});
        let nproc_timed = TimedOutput {
            exit_code: Some(0),
            signal: None,
            timed_out: false,
            memory_exceeded: false,
            process_limit_exceeded: true,
            cancelled: false,
            wall_time_us: 1000,
            user_cpu_us: 100,
            sys_cpu_us: 100,
            total_cpu_us: 200,
            max_rss_bytes: 1024,
            minor_page_faults: 0,
            major_page_faults: 0,
            hardware_perf: None,
            stdout: Vec::new(),
            stderr: Vec::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            sandbox_warning: None,
        };
        assert_eq!(
            parse_eval_status(Some(&forged_json), &nproc_timed),
            EvalStatus::Failed,
            "process_limit_exceeded must never produce EvalStatus::Passed"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
