//! Optional hardened Docker container evaluator (`--network=none`, `--cap-drop=ALL`, CPU/memory/PID caps).
use crate::error::{EvolveError, Result};
use crate::eval::protocol::{
    ProtocolRequest, ProtocolResponse, build_protocol_report, parse_json_tail, timed_failure_report,
};
use crate::eval::python_bridge::{
    BridgeReportOptions, BridgeRequest, BridgeResponse, PYTHON_BRIDGE_SCRIPT, build_bridge_report,
    cancelled_report, stage_candidate_files,
};
use crate::eval::timing::{BoundedTimingRunner, ProcessSpec};
use crate::model::{EvalReport, EvalTier, Proposal, SandboxHandle};
use crate::traits::EvalPipeline;
use async_trait::async_trait;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;
use tokio::sync::OnceCell;

static DOCKER_AVAILABLE_CACHE: OnceCell<bool> = OnceCell::const_new();

fn probe_docker_daemon() -> bool {
    Command::new("docker")
        .args(["info", "--format", "{{.ServerVersion}}"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Configuration for running an evaluator inside a locked-down Docker container.
#[derive(Debug, Clone)]
pub struct DockerEvalConfig {
    pub image: String,
    pub command: Vec<String>,
    pub cpus: f64,
    pub memory_mb: u64,
    pub timeout: Duration,
    pub max_parallel: usize,
    pub workdir_in_container: String,
    pub platform: Option<String>,
    pub extra_mounts: Vec<String>,
    pub env_vars: BTreeMap<String, String>,
    pub read_only_root: bool,
    pub drop_caps: bool,
    pub pids_limit: Option<u32>,
    pub tmpfs_tmp: bool,
    pub user: Option<String>,
    pub python_bridge: bool,
    pub evaluator_file: Option<PathBuf>,
    pub entrypoint_path: Option<String>,
    pub cascade: bool,
    pub cascade_thresholds: Vec<f64>,
    pub feature_dimensions: Vec<String>,
    pub evaluator_args: BTreeMap<String, serde_json::Value>,
    pub enable_artifacts: bool,
    pub program_suffix: String,
    pub python_bin: String,
    pub baseline_score: Option<f64>,
    pub paired_baseline_dir: Option<PathBuf>,
    pub paired_abba_repeats: usize,
    pub paired_baseline_entrypoint: Option<String>,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

impl DockerEvalConfig {
    /// Creates a restricted Docker config with `--network=none`, `--cap-drop=ALL`, `--read-only`,
    /// `--pids-limit=128`, `--tmpfs /tmp`, and 1 CPU / 512 MB defaults.
    pub fn new(image: impl Into<String>, command: Vec<String>) -> Self {
        Self {
            image: image.into(),
            command,
            cpus: 1.0,
            memory_mb: 512,
            timeout: Duration::from_secs(60),
            max_parallel: 1,
            workdir_in_container: "/workspace".to_owned(),
            platform: None,
            extra_mounts: Vec::new(),
            env_vars: BTreeMap::new(),
            read_only_root: true,
            drop_caps: true,
            pids_limit: Some(128),
            tmpfs_tmp: true,
            user: None,
            python_bridge: false,
            evaluator_file: None,
            entrypoint_path: None,
            cascade: true,
            cascade_thresholds: vec![0.5, 0.75, 0.9],
            feature_dimensions: Vec::new(),
            evaluator_args: BTreeMap::new(),
            enable_artifacts: true,
            program_suffix: ".py".to_owned(),
            python_bin: "python3".to_owned(),
            baseline_score: None,
            paired_baseline_dir: None,
            paired_abba_repeats: 0,
            paired_baseline_entrypoint: None,
            cancel_flag: None,
        }
    }
}

/// Checks (with process-wide caching via `tokio::sync::OnceCell`) whether the `docker` daemon is reachable.
pub fn docker_available() -> bool {
    if let Some(&cached) = DOCKER_AVAILABLE_CACHE.get() {
        return cached;
    }
    let ok = probe_docker_daemon();
    if DOCKER_AVAILABLE_CACHE.set(ok).is_err() {
        tracing::debug!("docker availability cache initialized concurrently");
    }
    ok
}

/// Async non-blocking variant of [`docker_available`] backed by `tokio::sync::OnceCell`.
pub async fn docker_available_async() -> bool {
    *DOCKER_AVAILABLE_CACHE
        .get_or_init(|| async {
            tokio::task::spawn_blocking(probe_docker_daemon)
                .await
                .unwrap_or(false)
        })
        .await
}

struct StageDirGuard(PathBuf);
impl Drop for StageDirGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(path = %self.0.display(), error = %err, "failed to remove docker stage directory");
        }
    }
}

struct ContainerReaperGuard {
    name: String,
    armed: bool,
}

impl ContainerReaperGuard {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ContainerReaperGuard {
    fn drop(&mut self) {
        if self.armed {
            force_remove_container(&self.name);
        }
    }
}

fn force_remove_container(name: &str) {
    if let Err(err) = Command::new("docker").args(["rm", "-f", name]).output() {
        tracing::debug!(container = %name, error = %err, "failed to invoke docker rm -f during cleanup");
    }
}

/// Runs candidate evaluations inside ephemeral hardened Docker containers with zero network access.
#[derive(Clone)]
pub struct DockerEvaluator {
    config: DockerEvalConfig,
    runner: BoundedTimingRunner,
}

impl DockerEvaluator {
    /// Constructs a [`DockerEvaluator`] without blocking on daemon probing.
    pub fn new(config: DockerEvalConfig) -> Self {
        Self {
            runner: BoundedTimingRunner::new(config.max_parallel),
            config,
        }
    }

    /// Builds the hardened `docker run` CLI argument list for mounting `worktree_path`.
    pub fn build_docker_args(&self, worktree_path: &Path) -> Vec<String> {
        let name = format!("evolve-eval-{}", uuid::Uuid::now_v7().simple());
        self.build_docker_args_inner(worktree_path, &name, false, &[], None)
    }

    /// Builds hardened `docker run` arguments with an explicit container name and optional `:ro` mounts.
    pub fn build_docker_args_with_name(
        &self,
        worktree_path: &Path,
        container_name: &str,
        extra_ro_mounts: &[(PathBuf, String)],
        command_override: Option<&[String]>,
    ) -> Vec<String> {
        self.build_docker_args_inner(
            worktree_path,
            container_name,
            self.config.python_bridge,
            extra_ro_mounts,
            command_override,
        )
    }

    fn build_docker_args_inner(
        &self,
        worktree_path: &Path,
        container_name: &str,
        mount_workdir_ro: bool,
        extra_ro_mounts: &[(PathBuf, String)],
        command_override: Option<&[String]>,
    ) -> Vec<String> {
        let mem = self.config.memory_mb.max(64);
        let mut args = vec![
            "run".into(),
            "--rm".into(),
            "--init".into(),
            "-i".into(),
            "--name".into(),
            container_name.to_owned(),
            "--network=none".into(),
        ];
        if self.config.drop_caps {
            args.push("--cap-drop=ALL".into());
            args.push("--security-opt=no-new-privileges:true".into());
        }
        if let Some(pids) = self.config.pids_limit {
            args.push(format!("--pids-limit={}", pids.max(1)));
        }
        args.push(format!("--cpus={:.2}", self.config.cpus.max(0.1)));
        args.push(format!("--memory={mem}m"));
        args.push(format!("--memory-swap={mem}m"));
        if self.config.read_only_root {
            args.push("--read-only".into());
        }
        if self.config.tmpfs_tmp {
            args.push("--tmpfs".into());
            args.push("/tmp:rw,nosuid,size=256m".into());
        }
        if let Some(ref platform) = self.config.platform {
            args.push("--platform".into());
            args.push(platform.clone());
        }
        if let Some(ref user) = self.config.user {
            args.push("--user".into());
            args.push(user.clone());
        }
        for (k, v) in &self.config.env_vars {
            args.push("-e".into());
            args.push(format!("{k}={v}"));
        }
        for mount in &self.config.extra_mounts {
            args.push("-v".into());
            args.push(mount.clone());
        }
        let work_mount = if mount_workdir_ro {
            format!(
                "{}:{}:ro",
                worktree_path.display(),
                self.config.workdir_in_container
            )
        } else {
            format!(
                "{}:{}",
                worktree_path.display(),
                self.config.workdir_in_container
            )
        };
        args.push("-v".into());
        args.push(work_mount);
        args.push("-e".into());
        args.push(format!(
            "EVOLVE_WORKSPACE_DIR={}",
            self.config.workdir_in_container
        ));
        for (host_path, container_path) in extra_ro_mounts {
            args.push("-v".into());
            args.push(format!("{}:{}:ro", host_path.display(), container_path));
            if container_path == "/candidate" {
                args.push("-e".into());
                args.push("EVOLVE_CANDIDATE_DIR=/candidate".into());
            } else if container_path == "/baseline" {
                args.push("-e".into());
                args.push("EVOLVE_BASELINE_DIR=/baseline".into());
            }
        }
        args.push("-w".into());
        args.push(self.config.workdir_in_container.clone());
        args.push(self.config.image.clone());
        if let Some(cmd) = command_override {
            args.extend(cmd.iter().cloned());
        } else {
            args.extend(self.config.command.iter().cloned());
        }
        args
    }
}

#[async_trait]
impl EvalPipeline for DockerEvaluator {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> Result<EvalReport> {
        if !docker_available_async().await {
            return Err(EvolveError::Sandbox(
                "Docker CLI or daemon is unavailable; cannot run DockerEvaluator".to_owned(),
            ));
        }
        let container_name = format!("evolve-eval-{}", uuid::Uuid::now_v7().simple());

        if self.config.python_bridge
            && let Some(ref eval_path) = self.config.evaluator_file
        {
            let eval_abs = fs::canonicalize(eval_path).unwrap_or_else(|_| eval_path.clone());
            let eval_fname = eval_abs
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "evaluator.py".to_owned());
            let container_eval_path = format!("/eval/{eval_fname}");
            let ep = proposal
                .effective_target_file()
                .or(self.config.entrypoint_path.as_deref());
            let (stage_dir, staged_files, chosen_ep) = stage_candidate_files(
                &proposal.candidate_files,
                &proposal.proposed_code,
                &self.config.program_suffix,
                ep,
            )?;
            let _stage_guard = StageDirGuard(stage_dir.clone());
            // Mount the real workspace at `/workspace:ro`, candidate staging dir at `/candidate:ro`,
            // evaluator script at `/eval/<name>:ro`, and optional baseline champion at `/baseline:ro`.
            let mut extra_ro = vec![
                (stage_dir.clone(), "/candidate".to_owned()),
                (eval_abs, container_eval_path.clone()),
            ];
            let container_baseline_dir = if let Some(ref bdir) = self.config.paired_baseline_dir
                && bdir.is_dir()
            {
                let babs = fs::canonicalize(bdir).unwrap_or_else(|_| bdir.clone());
                extra_ro.push((babs, "/baseline".to_owned()));
                Some("/baseline")
            } else {
                None
            };
            let cmd = vec![
                self.config.python_bin.clone(),
                "-c".into(),
                PYTHON_BRIDGE_SCRIPT.into(),
            ];
            let docker_args = self.build_docker_args_inner(
                &sandbox.worktree_path,
                &container_name,
                true,
                &extra_ro,
                Some(&cmd),
            );
            let fast_tier = matches!(tier, EvalTier::Smoke | EvalTier::Fast);
            let max_stages = match tier {
                EvalTier::Smoke | EvalTier::Fast => 1,
                EvalTier::Full | EvalTier::Holdout | EvalTier::Final => 99,
            };
            let req = BridgeRequest {
                evaluator_file: &container_eval_path,
                code: &proposal.proposed_code,
                suffix: &self.config.program_suffix,
                cascade: self.config.cascade
                    && matches!(tier, EvalTier::Smoke | EvalTier::Fast | EvalTier::Full),
                fast_tier,
                max_stages,
                cascade_thresholds: &self.config.cascade_thresholds,
                baseline_score: self.config.baseline_score,
                paired_baseline_dir: container_baseline_dir,
                paired_abba_repeats: self.config.paired_abba_repeats,
                paired_baseline_entrypoint: self.config.paired_baseline_entrypoint.as_deref(),
                feature_dimensions: &self.config.feature_dimensions,
                worktree_path: Some(&self.config.workdir_in_container),
                workspace_dir: Some(&self.config.workdir_in_container),
                candidate_files: &proposal.candidate_files,
                candidate_dir: Some("/candidate"),
                staged_files: &staged_files,
                entrypoint_path: Some(&chosen_ep),
                evaluator_args: &self.config.evaluator_args,
                enable_artifacts: self.config.enable_artifacts,
            };
            let mut spec = ProcessSpec::new("docker", docker_args);
            spec.stdin_bytes = Some(serde_json::to_vec(&req)?);
            spec.timeout = self.config.timeout;
            spec.cancel_flag = self.config.cancel_flag.clone();
            let mut reaper = ContainerReaperGuard::new(&container_name);
            let timed = self.runner.run(spec).await?;
            let (stdout_s, stderr_s) = (
                String::from_utf8_lossy(&timed.stdout).into_owned(),
                String::from_utf8_lossy(&timed.stderr).into_owned(),
            );
            if timed.timed_out || timed.cancelled {
                let cname = container_name.clone();
                if let Err(err) =
                    tokio::task::spawn_blocking(move || force_remove_container(&cname)).await
                {
                    tracing::warn!(error = %err, "docker container cleanup task panicked or was cancelled");
                }
                reaper.disarm();
            } else {
                reaper.disarm();
            }
            if timed.cancelled {
                return Ok(cancelled_report(
                    proposal.id,
                    tier,
                    &timed,
                    &stdout_s,
                    &stderr_s,
                    "docker python bridge",
                ));
            }
            if let Some(rep) = timed_failure_report(
                proposal.id,
                tier,
                &timed,
                &stdout_s,
                &stderr_s,
                self.config.timeout,
                "docker evaluation",
            ) {
                return Ok(rep);
            }
            let resp: BridgeResponse = parse_json_tail(&stdout_s).map_err(|e| {
                EvolveError::Evaluation(format!(
                    "docker python bridge produced invalid JSON (exit {:?}): {e}; stderr={}",
                    timed.exit_code,
                    stderr_s.trim()
                ))
            })?;
            return Ok(build_bridge_report(
                proposal.id,
                tier,
                resp,
                &timed,
                stderr_s,
                BridgeReportOptions {
                    enable_artifacts: self.config.enable_artifacts,
                    sandbox_mode_label: "docker",
                    use_container_rusage: true,
                },
            ));
        }

        let (extra_ro, _stage_guard) = if !proposal.candidate_files.is_empty() {
            let ep = proposal
                .effective_target_file()
                .or(self.config.entrypoint_path.as_deref());
            let (stage_dir, _, _) = stage_candidate_files(
                &proposal.candidate_files,
                &proposal.proposed_code,
                &self.config.program_suffix,
                ep,
            )?;
            let mounts = vec![(stage_dir.clone(), "/candidate".to_owned())];
            (mounts, Some(StageDirGuard(stage_dir)))
        } else {
            (Vec::new(), None)
        };
        let req = ProtocolRequest {
            candidate_id: proposal.id.to_string(),
            tier,
            code: proposal.proposed_code.clone(),
            worktree_path: PathBuf::from(&self.config.workdir_in_container),
            candidate_files: proposal.candidate_files.clone(),
            entrypoint_path: proposal.effective_target_file().map(str::to_owned),
            metadata: proposal.metadata.clone(),
        };
        let mut spec = ProcessSpec::new(
            "docker",
            self.build_docker_args_inner(
                &sandbox.worktree_path,
                &container_name,
                false,
                &extra_ro,
                None,
            ),
        );
        spec.stdin_bytes = Some(serde_json::to_vec(&req)?);
        spec.timeout = self.config.timeout;
        spec.cancel_flag = self.config.cancel_flag.clone();
        let mut reaper = ContainerReaperGuard::new(&container_name);
        let timed = self.runner.run(spec).await?;
        let (stdout_s, stderr_s) = (
            String::from_utf8_lossy(&timed.stdout).into_owned(),
            String::from_utf8_lossy(&timed.stderr).into_owned(),
        );
        if timed.timed_out || timed.cancelled {
            let cname = container_name.clone();
            if let Err(err) =
                tokio::task::spawn_blocking(move || force_remove_container(&cname)).await
            {
                tracing::warn!(error = %err, "docker container cleanup task panicked or was cancelled");
            }
            reaper.disarm();
        } else {
            reaper.disarm();
        }
        if timed.cancelled {
            return Ok(cancelled_report(
                proposal.id,
                tier,
                &timed,
                &stdout_s,
                &stderr_s,
                "docker evaluation",
            ));
        }
        if let Some(rep) = timed_failure_report(
            proposal.id,
            tier,
            &timed,
            &stdout_s,
            &stderr_s,
            self.config.timeout,
            "docker evaluation",
        ) {
            return Ok(rep);
        }
        let resp: ProtocolResponse = parse_json_tail(&stdout_s)?;
        Ok(build_protocol_report(
            proposal.id,
            tier,
            resp,
            &timed,
            stdout_s,
            stderr_s,
            true,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn docker_args_include_hardening_flags_and_ro_bridge_mounts() {
        let mut cfg =
            DockerEvalConfig::new("python:3.12-slim", vec!["python3".into(), "eval.py".into()]);
        cfg.platform = Some("linux/amd64".into());
        cfg.extra_mounts.push("/data:/data:ro".into());
        cfg.env_vars.insert("OMP_NUM_THREADS".into(), "1".into());
        cfg.user = Some("1000:1000".into());
        cfg.python_bridge = true;
        let ev = DockerEvaluator::new(cfg);
        let args = ev.build_docker_args_with_name(
            Path::new("/tmp/cand"),
            "evolve-eval-test-123",
            &[(PathBuf::from("/tmp/eval.py"), "/eval/eval.py".into())],
            Some(&["python3".into(), "-c".into(), "pass".into()]),
        );
        for flag in [
            "--rm",
            "--init",
            "--name",
            "evolve-eval-test-123",
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--pids-limit=128",
            "--cpus=1.00",
            "--memory=512m",
            "--memory-swap=512m",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,size=256m",
            "--platform",
            "linux/amd64",
            "--user",
            "1000:1000",
            "OMP_NUM_THREADS=1",
            "/data:/data:ro",
            "/tmp/cand:/workspace:ro",
            "/tmp/eval.py:/eval/eval.py:ro",
        ] {
            assert!(
                args.iter().any(|a| a == flag),
                "missing docker flag {flag:?} in {args:?}"
            );
        }
    }
}
