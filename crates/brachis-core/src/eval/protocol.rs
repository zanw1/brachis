//! Universal stdin/stdout JSON evaluation protocol for language-agnostic CLI evaluators.
use crate::error::{BrachisError, Result};
use crate::eval::sandbox::SandboxProfile;
use crate::eval::timing::{BoundedTimingRunner, ProcessSpec, TimedOutput};
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks,
    MeasurementTensor, Proposal, SampleStats, SandboxHandle,
};
use crate::traits::EvalPipeline;
use async_trait::async_trait;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

/// Request payload written to the evaluator subprocess's `stdin` as JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProtocolRequest {
    pub candidate_id: String,
    pub tier: EvalTier,
    pub code: String,
    pub worktree_path: PathBuf,
    #[serde(default)]
    pub candidate_files: BTreeMap<String, String>,
    #[serde(default)]
    pub entrypoint_path: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// Response payload expected from the evaluator subprocess's `stdout` as JSON.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProtocolResponse {
    pub status: Option<EvalStatus>,
    pub primary_score: Option<f64>,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
    #[serde(default)]
    pub per_task_scores: BTreeMap<String, f64>,
    #[serde(default)]
    pub sample_stats: BTreeMap<String, SampleStats>,
    #[serde(default)]
    pub phase_breakdown_ms: BTreeMap<String, f64>,
    #[serde(default)]
    pub compile_tax_ms: Option<f64>,
    #[serde(default)]
    pub per_instance_cost_ms: BTreeMap<String, f64>,
    #[serde(default)]
    pub instance_features: Option<serde_json::Value>,
    #[serde(default)]
    pub instance_feature_names: Vec<String>,
    #[serde(default)]
    pub paired_baseline_samples: Vec<f64>,
    #[serde(default)]
    pub artifacts: BTreeMap<String, String>,
    pub runtime_ms: Option<f64>,
    pub cost_usd: Option<f64>,
    pub error_message: Option<String>,
    pub trace_summary: Option<String>,
}

/// Evaluates candidates via any external command speaking the JSON stdin/stdout protocol.
#[derive(Clone)]
pub struct JsonProtocolEvaluator {
    pub command: String,
    pub args: Vec<String>,
    pub timeout: Duration,
    pub max_memory_bytes: Option<u64>,
    pub max_processes: Option<u32>,
    pub sandbox: Option<SandboxProfile>,
    runner: BoundedTimingRunner,
}

impl JsonProtocolEvaluator {
    /// Creates an evaluator executing `command args...` with JSON stdin/stdout.
    #[must_use]
    pub fn new(
        command: impl Into<String>,
        args: Vec<String>,
        timeout: Duration,
        max_parallel: usize,
    ) -> Self {
        Self {
            command: command.into(),
            args,
            timeout,
            max_memory_bytes: None,
            max_processes: None,
            sandbox: None,
            runner: BoundedTimingRunner::new(max_parallel),
        }
    }
    /// Attaches a sandbox profile applied to evaluator subprocesses.
    #[must_use]
    pub fn with_sandbox(mut self, profile: SandboxProfile) -> Self {
        self.sandbox = Some(profile);
        self
    }
    /// Sets an upper memory footprint limit enforced by the parent watchdog.
    #[must_use]
    pub fn with_memory_limit(mut self, max_bytes: u64) -> Self {
        self.max_memory_bytes = Some(max_bytes);
        self
    }
    /// Sets an optional per-process `RLIMIT_NPROC` cap for evaluator subprocesses.
    #[must_use]
    pub fn with_max_processes(mut self, max_processes: Option<u32>) -> Self {
        self.max_processes = max_processes;
        self
    }
}

#[async_trait]
impl EvalPipeline for JsonProtocolEvaluator {
    fn requires_global_benchmark_lease(&self) -> bool {
        true
    }

    async fn evaluate(
        &self,
        proposal: &Proposal,
        sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> Result<EvalReport> {
        let req = ProtocolRequest {
            candidate_id: proposal.id.to_string(),
            tier,
            code: proposal.proposed_code.clone(),
            worktree_path: sandbox.worktree_path.clone(),
            candidate_files: proposal.candidate_files.clone(),
            entrypoint_path: proposal.effective_target_file().map(str::to_owned),
            metadata: proposal.metadata.clone(),
        };
        let mut spec = ProcessSpec::new(self.command.clone(), self.args.clone());
        spec.cwd = Some(sandbox.worktree_path.clone());
        spec.stdin_bytes = Some(serde_json::to_vec(&req)?);
        spec.timeout = self.timeout;
        spec.max_memory_bytes = self.max_memory_bytes;
        spec.rlimits.nproc = self.max_processes.map(u64::from);
        spec.sandbox = self
            .sandbox
            .as_ref()
            .map(|p| p.with_writable_dirs(std::slice::from_ref(&sandbox.worktree_path)));
        let timed = self.runner.run(spec).await?;
        let (stdout_s, stderr_s) = (
            String::from_utf8_lossy(&timed.stdout).into_owned(),
            String::from_utf8_lossy(&timed.stderr).into_owned(),
        );
        if let Some(rep) = timed_failure_report(
            proposal.id,
            tier,
            &timed,
            &stdout_s,
            &stderr_s,
            self.timeout,
            "evaluator",
        ) {
            return Ok(rep);
        }
        let resp: ProtocolResponse = parse_json_tail(&stdout_s).map_err(|e| {
            BrachisError::Evaluation(format!(
                "invalid JSON response from protocol evaluator (exit {:?}): {e}; stderr={}",
                timed.exit_code,
                stderr_s.trim()
            ))
        })?;
        Ok(build_protocol_report(
            proposal.id,
            tier,
            resp,
            &timed,
            stdout_s,
            stderr_s,
            false,
        ))
    }
}

/// Builds a standardized failure report when a timed subprocess hits timeout or memory limit.
pub(crate) fn timed_failure_report(
    candidate_id: CandidateId,
    tier: EvalTier,
    timed: &TimedOutput,
    stdout: &str,
    stderr: &str,
    timeout: Duration,
    label: &str,
) -> Option<EvalReport> {
    let (status, runtime_ms, error_message) = if timed.timed_out {
        (
            EvalStatus::TimedOut,
            Some(timed.total_cpu_us as f64 / 1000.0),
            format!("{label} timed out after {}ms", timeout.as_millis()),
        )
    } else if timed.memory_exceeded {
        (
            EvalStatus::Failed,
            None,
            format!("{label} exceeded memory limit"),
        )
    } else if timed.process_limit_exceeded {
        (
            EvalStatus::Failed,
            None,
            format!("{label} exceeded process limit"),
        )
    } else {
        return None;
    };
    Some(EvalReport {
        candidate_id,
        status,
        tier,
        primary_score: None,
        measurements: MeasurementTensor {
            runtime_ms,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence {
            stdout: stdout.to_owned(),
            stderr: stderr.to_owned(),
            ..EvalEvidence::default()
        },
        integrity: IntegrityChecks::default(),
        duration_ms: timed.wall_time_us / 1000,
        evaluated_at: Utc::now(),
        error_message: Some(error_message),
    })
}

/// Converts a [`ProtocolResponse`] and kernel timing metrics into an [`EvalReport`].
pub(crate) fn build_protocol_report(
    candidate_id: CandidateId,
    tier: EvalTier,
    resp: ProtocolResponse,
    timed: &TimedOutput,
    stdout: String,
    stderr: String,
    use_wall_time: bool,
) -> EvalReport {
    let primary_score = resp
        .primary_score
        .or_else(|| resp.metrics.get("combined_score").copied())
        .or_else(|| resp.metrics.get("score").copied());
    let ok = timed.succeeded() && (use_wall_time || resp.error_message.is_none());
    let status = resp.status.unwrap_or(if ok {
        EvalStatus::Passed
    } else {
        EvalStatus::Failed
    });
    let mut raw_json = serde_json::to_value(&resp).ok();
    if !use_wall_time && let Some(serde_json::Value::Object(ref mut map)) = raw_json {
        map.insert("total_cpu_us".into(), serde_json::json!(timed.total_cpu_us));
        map.insert(
            "max_rss_bytes".into(),
            serde_json::json!(timed.max_rss_bytes),
        );
    }
    let elapsed_us = if use_wall_time {
        timed.wall_time_us
    } else {
        timed.total_cpu_us
    };
    let per_instance_cost_ms: BTreeMap<String, f64> = resp
        .per_instance_cost_ms
        .into_iter()
        .filter(|(_, c)| c.is_finite() && *c > 0.0)
        .collect();
    let explicit_names =
        (!resp.instance_feature_names.is_empty()).then_some(resp.instance_feature_names.as_slice());
    let (instance_feature_names, instance_features) = resp
        .instance_features
        .as_ref()
        .map(|val| {
            crate::eval::bridge_telemetry::parse_flexible_instance_features(val, explicit_names)
        })
        .unwrap_or_else(|| (resp.instance_feature_names, BTreeMap::new()));
    let paired_baseline_samples: Vec<f64> = resp
        .paired_baseline_samples
        .into_iter()
        .filter(|x| x.is_finite())
        .collect();

    EvalReport {
        candidate_id,
        status,
        tier,
        primary_score,
        measurements: MeasurementTensor {
            scalar_scores: resp.metrics,
            per_task_scores: resp.per_task_scores,
            sample_stats: resp.sample_stats,
            runtime_ms: resp.runtime_ms.or(Some(elapsed_us as f64 / 1000.0)),
            cost_usd: resp.cost_usd,
            artifacts: resp.artifacts.clone(),
            phase_breakdown_ms: resp.phase_breakdown_ms,
            compile_tax_ms: resp.compile_tax_ms,
            paired_baseline_samples,
            per_instance_cost_ms,
            instance_features,
            instance_feature_names,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence {
            stdout,
            stderr,
            trace_summary: resp.trace_summary,
            artifacts: resp.artifacts,
            raw_json,
        },
        integrity: IntegrityChecks::default(),
        duration_ms: timed.wall_time_us / 1000,
        evaluated_at: Utc::now(),
        error_message: resp.error_message,
    }
}

/// Parses either the entire stdout as JSON or the last non-empty JSON line (tolerating stray prints).
pub(crate) fn parse_json_tail<T: for<'de> Deserialize<'de>>(stdout: &str) -> Result<T> {
    let trimmed = stdout.trim();
    if let Ok(parsed) = serde_json::from_str::<T>(trimmed) {
        return Ok(parsed);
    }
    for line in trimmed.lines().rev() {
        let l = line.trim();
        if l.starts_with('{')
            && let Ok(parsed) = serde_json::from_str::<T>(l)
        {
            return Ok(parsed);
        }
    }
    Err(BrachisError::Evaluation(format!(
        "could not parse JSON object from stdout: {:?}",
        trimmed.chars().take(200).collect::<String>()
    )))
}
