//! Optional Docker container evaluator (`--network=none`, CPU & memory caps).
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;
use async_trait::async_trait;
use crate::error::{EvolveError, Result};
use crate::eval::protocol::{ProtocolRequest, ProtocolResponse, build_protocol_report, parse_json_tail, timed_failure_report};
use crate::eval::timing::{BoundedTimingRunner, ProcessSpec};
use crate::model::{EvalReport, EvalTier, Proposal, SandboxHandle};
use crate::traits::EvalPipeline;

/// Configuration for running an evaluator inside a locked-down Docker container.
#[derive(Debug, Clone)]
pub struct DockerEvalConfig {
    pub image: String, pub command: Vec<String>, pub cpus: f64, pub memory_mb: u64,
    pub timeout: Duration, pub max_parallel: usize, pub workdir_in_container: String,
}
impl DockerEvalConfig {
    /// Creates a restricted Docker config with `--network=none` and 1 CPU / 512 MB defaults.
    pub fn new(image: impl Into<String>, command: Vec<String>) -> Self {
        Self { image: image.into(), command, cpus: 1.0, memory_mb: 512, timeout: Duration::from_secs(60), max_parallel: 1, workdir_in_container: "/workspace".to_owned() }
    }
}

/// Checks whether the `docker` CLI is installed and its daemon is reachable.
pub fn docker_available() -> bool {
    Command::new("docker").args(["info", "--format", "{{.ServerVersion}}"]).output().map(|o| o.status.success()).unwrap_or(false)
}

/// Runs candidate evaluations inside ephemeral Docker containers with zero network access.
#[derive(Clone)]
pub struct DockerEvaluator { config: DockerEvalConfig, runner: BoundedTimingRunner }
impl DockerEvaluator {
    /// Constructs a [`DockerEvaluator`] without blocking on daemon probing.
    pub fn new(config: DockerEvalConfig) -> Self {
        Self { runner: BoundedTimingRunner::new(config.max_parallel), config }
    }
    /// Builds the `docker run` CLI argument list for mounting `worktree_path`.
    pub fn build_docker_args(&self, worktree_path: &Path) -> Vec<String> {
        let mut args = vec![
            "run".into(), "--rm".into(), "-i".into(), "--network=none".into(),
            format!("--cpus={:.2}", self.config.cpus.max(0.1)),
            format!("--memory={}m", self.config.memory_mb.max(64)),
            "-v".into(), format!("{}:{}", worktree_path.display(), self.config.workdir_in_container),
            "-w".into(), self.config.workdir_in_container.clone(), self.config.image.clone(),
        ];
        args.extend(self.config.command.iter().cloned());
        args
    }
}

#[async_trait]
impl EvalPipeline for DockerEvaluator {
    async fn evaluate(&self, proposal: &Proposal, sandbox: &SandboxHandle, tier: EvalTier) -> Result<EvalReport> {
        if !docker_available() {
            return Err(EvolveError::Sandbox("Docker CLI or daemon is unavailable; cannot run DockerEvaluator".to_owned()));
        }
        let req = ProtocolRequest {
            candidate_id: proposal.id.to_string(), tier, code: proposal.proposed_code.clone(),
            worktree_path: PathBuf::from(&self.config.workdir_in_container), metadata: proposal.metadata.clone(),
        };
        let mut spec = ProcessSpec::new("docker", self.build_docker_args(&sandbox.worktree_path));
        spec.stdin_bytes = Some(serde_json::to_vec(&req)?);
        spec.timeout = self.config.timeout;
        let timed = self.runner.run(spec).await?;
        let (stdout_s, stderr_s) = (String::from_utf8_lossy(&timed.stdout).into_owned(), String::from_utf8_lossy(&timed.stderr).into_owned());
        if let Some(rep) = timed_failure_report(proposal.id, tier, &timed, &stdout_s, &stderr_s, self.config.timeout, "docker evaluation") {
            return Ok(rep);
        }
        let resp: ProtocolResponse = parse_json_tail(&stdout_s)?;
        Ok(build_protocol_report(proposal.id, tier, resp, &timed, stdout_s, stderr_s, true))
    }
}
