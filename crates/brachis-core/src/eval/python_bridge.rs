//! Bundled Python bridge executing upstream OpenEvolve/Shinka `evaluator.py` files directly.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use async_trait::async_trait;

use crate::error::{BrachisError, Result};
use crate::eval::isolation::IsolationConfig;
use crate::eval::protocol::{parse_json_tail, timed_failure_report};
use crate::eval::sandbox::SandboxProfile;
use crate::eval::timing::{BoundedTimingRunner, ProcessSpec};
use crate::model::{CandidateId, EvalReport, EvalTier, Proposal, SandboxHandle};
use crate::traits::EvalPipeline;

pub use super::python_bridge_report::validate_candidate_rel_path;
pub(crate) use super::python_bridge_report::{
    BridgeReportOptions, BridgeRequest, BridgeResponse, ExtendedBridgeRequest, build_bridge_report,
    cancelled_report, stage_candidate_files,
};

/// Embedded Python bridge script adapting OpenEvolve/Shinka `evaluator.py` modules to JSON stdio.
pub const PYTHON_BRIDGE_SCRIPT: &str = include_str!("python_bridge_script.py");

/// Evaluates candidate programs using an upstream OpenEvolve/Shinka Python `evaluator.py`.
#[derive(Clone)]
pub struct PythonBridgeEvaluator {
    pub python_bin: String,
    pub evaluator_file: PathBuf,
    pub program_suffix: String,
    pub cascade: bool,
    pub cascade_thresholds: Vec<f64>,
    pub feature_dimensions: Vec<String>,
    pub timeout: Duration,
    pub max_retries: u32,
    pub parallel_evaluations: usize,
    pub memory_limit_mb: Option<u64>,
    pub max_processes: Option<u32>,
    pub evaluator_args: BTreeMap<String, serde_json::Value>,
    pub enable_artifacts: bool,
    pub sandbox: Option<SandboxProfile>,
    pub python_isolated_flags: Option<bool>,
    pub sandbox_mode_label: String,
    pub baseline_score: Option<f64>,
    pub paired_baseline_dir: Option<PathBuf>,
    pub paired_abba_repeats: usize,
    pub max_abba_pairs: Option<usize>,
    pub hedged_eb_alpha: f64,
    pub min_paired_samples: usize,
    pub required_e_threshold: Option<f64>,
    pub paired_baseline_entrypoint: Option<String>,
    pub tiered_racing: crate::eval::tiered_racing::TieredRacingConfig,
    pub abba_seed: Option<u64>,
    pub cegis_cases_file: Option<PathBuf>,
    pub cancel_flag: Option<Arc<AtomicBool>>,
    /// Attach Linux `perf_event_open` child counters when running on Linux.
    pub enable_linux_perf: bool,
    runner: BoundedTimingRunner,
}

/// Returns `true` when `bin` refers to a standard Python interpreter (`python`, `python3`,
/// or `python3.<digits>`, ignoring directory prefixes and an optional `.exe` suffix).
#[must_use]
pub fn is_python_interpreter_bin(bin: &str) -> bool {
    let Some(file_name) = Path::new(bin).file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = file_name.to_ascii_lowercase();
    let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
    if stem == "python" || stem == "python3" {
        return true;
    }
    stem.strip_prefix("python3.")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

impl PythonBridgeEvaluator {
    /// Creates a new Python bridge evaluator pointing at `evaluator_file`.
    pub fn new(evaluator_file: impl Into<PathBuf>, timeout: Duration) -> Self {
        Self {
            python_bin: "python3".into(),
            evaluator_file: evaluator_file.into(),
            program_suffix: ".py".into(),
            cascade: true,
            cascade_thresholds: vec![0.5, 0.75, 0.9],
            feature_dimensions: Vec::new(),
            timeout,
            max_retries: 0,
            parallel_evaluations: 2,
            memory_limit_mb: None,
            max_processes: None,
            evaluator_args: BTreeMap::new(),
            enable_artifacts: true,
            sandbox: None,
            python_isolated_flags: None,
            sandbox_mode_label: "trusted_host".into(),
            baseline_score: None,
            paired_baseline_dir: None,
            paired_abba_repeats: 0,
            max_abba_pairs: None,
            hedged_eb_alpha: 0.05,
            min_paired_samples: 2,
            required_e_threshold: None,
            paired_baseline_entrypoint: None,
            tiered_racing: crate::eval::tiered_racing::TieredRacingConfig::default(),
            abba_seed: None,
            cegis_cases_file: None,
            cancel_flag: None,
            enable_linux_perf: false,
            runner: BoundedTimingRunner::new(2),
        }
    }

    /// Overrides the Python executable (e.g., `python3.13` or a virtualenv interpreter).
    pub fn with_python_bin(mut self, bin: impl Into<String>) -> Self {
        self.python_bin = bin.into();
        self
    }

    /// Sets the temp-file suffix written for candidate source code (default `.py`).
    pub fn with_suffix(mut self, suffix: impl Into<String>) -> Self {
        self.program_suffix = suffix.into();
        self
    }

    /// Configures cascade stage execution and threshold progression.
    pub fn with_cascade(mut self, enabled: bool, thresholds: Vec<f64>) -> Self {
        self.cascade = enabled;
        self.cascade_thresholds = thresholds;
        self
    }

    /// Sets feature dimension names excluded from fallback average scores.
    pub fn with_feature_dimensions(mut self, dims: Vec<String>) -> Self {
        self.feature_dimensions = dims;
        self
    }

    /// Configures the maximum concurrent Python bridge subprocesses.
    pub fn with_parallel_evaluations(mut self, n: usize) -> Self {
        let cap = n.max(1);
        self.parallel_evaluations = cap;
        self.runner = BoundedTimingRunner::new(cap);
        self
    }

    /// Sets the memory watchdog limit in MiB enforced on bridge subprocesses.
    #[must_use]
    pub fn with_memory_limit_mb(mut self, mb: Option<u64>) -> Self {
        self.memory_limit_mb = mb;
        self
    }

    /// Sets an optional per-process `RLIMIT_NPROC` cap for bridge subprocesses.
    #[must_use]
    pub fn with_max_processes(mut self, max_processes: Option<u32>) -> Self {
        self.max_processes = max_processes;
        self
    }

    /// Sets extra keyword arguments forwarded to Python evaluators (filtered via `inspect.signature`).
    pub fn with_evaluator_args(mut self, args: BTreeMap<String, serde_json::Value>) -> Self {
        self.evaluator_args = args;
        self
    }

    /// Sets retry count for transient non-timeout Python exceptions.
    pub fn with_max_retries(mut self, retries: u32) -> Self {
        self.max_retries = retries;
        self
    }

    /// Enables or disables artifact collection (`ENABLE_ARTIFACTS`).
    pub fn with_enable_artifacts(mut self, enabled: bool) -> Self {
        self.enable_artifacts = enabled;
        self
    }

    /// Attaches a sandbox profile applied to the bridge subprocess.
    pub fn with_sandbox(mut self, profile: SandboxProfile) -> Self {
        self.sandbox = Some(profile);
        if self.sandbox_mode_label == "trusted_host" {
            self.sandbox_mode_label = "local".into();
        }
        self
    }

    /// Explicitly controls whether Python `-P -s` isolated flags are passed (defaults to `true` when sandboxed, `false` when unsandboxed).
    pub fn with_python_isolated_flags(mut self, isolated: Option<bool>) -> Self {
        self.python_isolated_flags = isolated;
        self
    }

    /// Overrides the `sandbox_mode` telemetry string recorded in `evidence.raw_json`.
    pub fn with_sandbox_mode_label(mut self, label: impl Into<String>) -> Self {
        self.sandbox_mode_label = label.into();
        self
    }

    /// Attaches a cooperative cancellation flag polled during subprocess execution.
    pub fn with_cancel_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.cancel_flag = Some(flag);
        self
    }

    /// Sets an optional baseline score enabling relative cascade threshold scaling when `baseline_score > 1.5`.
    #[must_use]
    pub fn with_baseline_score(mut self, baseline_score: Option<f64>) -> Self {
        self.baseline_score = baseline_score.filter(|s| s.is_finite());
        self
    }

    /// Exposes an optional paired baseline directory via `BRACHIS_BASELINE_DIR`.
    #[must_use]
    pub fn with_paired_baseline_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.paired_baseline_dir = dir;
        self
    }

    /// Sets the number of engine-managed ABBA paired interleaving blocks (`0` = disabled).
    #[must_use]
    pub fn with_paired_abba_repeats(mut self, blocks: usize) -> Self {
        self.paired_abba_repeats = blocks;
        self
    }

    /// Configures adaptive sequential ABBA block escalation and hedged-EB stopping parameters.
    #[must_use]
    pub fn with_sequential_abba_config(
        mut self,
        max_abba_pairs: usize,
        hedged_eb_alpha: f64,
        min_paired_samples: usize,
    ) -> Self {
        self.max_abba_pairs = Some(max_abba_pairs);
        self.hedged_eb_alpha = if hedged_eb_alpha.is_finite() {
            hedged_eb_alpha.clamp(1e-6, 0.5)
        } else {
            0.05
        };
        self.min_paired_samples = min_paired_samples.max(2);
        self
    }

    /// Sets the target sequential e-value threshold required by online FDR (`e-LOND`).
    #[must_use]
    pub fn with_required_e_threshold(mut self, threshold: Option<f64>) -> Self {
        self.required_e_threshold = threshold.filter(|v| v.is_finite() && *v > 0.0);
        self
    }

    /// Sets the relative entrypoint file name inside `paired_baseline_dir`.
    #[must_use]
    pub fn with_paired_baseline_entrypoint(mut self, ep: Option<String>) -> Self {
        self.paired_baseline_entrypoint = ep;
        self
    }

    /// Overrides tiered ABBA racing parameters (futility alpha, deadline reserve, log-ratio, polarity).
    #[must_use]
    pub fn with_tiered_racing(
        mut self,
        cfg: crate::eval::tiered_racing::TieredRacingConfig,
    ) -> Self {
        self.tiered_racing = cfg.sanitized();
        self
    }

    /// Sets an optional deterministic RNG seed for randomized ABBA/BAAB polarity flips.
    #[must_use]
    pub fn with_abba_seed(mut self, seed: Option<u64>) -> Self {
        self.abba_seed = seed;
        self
    }

    /// Exports an optional latched CEGIS counterexamples JSONL file via `BRACHIS_CEGIS_CASES_FILE`.
    #[must_use]
    pub fn with_cegis_cases_file(mut self, path: Option<PathBuf>) -> Self {
        self.cegis_cases_file = path;
        self
    }

    /// Enables or disables Linux `perf_event_open` child counters on bridge subprocesses.
    #[must_use]
    pub fn with_enable_linux_perf(mut self, enabled: bool) -> Self {
        self.enable_linux_perf = enabled;
        self
    }

    /// Applies host [`IsolationConfig`] metrology flags (such as `enable_linux_perf`) onto this evaluator.
    #[must_use]
    pub fn with_isolation_config(mut self, cfg: &IsolationConfig) -> Self {
        self.enable_linux_perf = cfg.enable_linux_perf;
        self
    }

    fn python_args(&self) -> Vec<String> {
        let use_isolated = match self.python_isolated_flags {
            Some(flag) => flag,
            None => self.sandbox.is_some() && is_python_interpreter_bin(&self.python_bin),
        };
        if use_isolated {
            vec![
                "-P".into(),
                "-s".into(),
                "-c".into(),
                PYTHON_BRIDGE_SCRIPT.into(),
            ]
        } else {
            vec!["-c".into(), PYTHON_BRIDGE_SCRIPT.into()]
        }
    }

    /// Evaluates raw candidate code directly without constructing a full [`Proposal`].
    pub async fn evaluate_code(
        &self,
        candidate_id: CandidateId,
        code: &str,
        worktree_path: Option<&Path>,
        tier: EvalTier,
    ) -> Result<EvalReport> {
        self.evaluate_files(
            candidate_id,
            code,
            &BTreeMap::new(),
            None,
            worktree_path,
            tier,
        )
        .await
    }

    /// Evaluates a single-file or multi-file candidate payload via the Python bridge.
    pub async fn evaluate_files(
        &self,
        candidate_id: CandidateId,
        code: &str,
        candidate_files: &BTreeMap<String, String>,
        entrypoint_path: Option<&str>,
        worktree_path: Option<&Path>,
        tier: EvalTier,
    ) -> Result<EvalReport> {
        let eval_abs = std::fs::canonicalize(&self.evaluator_file)
            .unwrap_or_else(|_| self.evaluator_file.clone());
        let (eval_str, wt_str) = (
            eval_abs.to_string_lossy().into_owned(),
            worktree_path.map(|p| p.to_string_lossy().into_owned()),
        );
        let fast_tier = matches!(tier, EvalTier::Smoke | EvalTier::Fast);
        let max_stages = match tier {
            EvalTier::Smoke | EvalTier::Fast => 1,
            EvalTier::Full | EvalTier::Holdout | EvalTier::Final => 99,
        };
        let baseline_dir_str = self
            .paired_baseline_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        let req = BridgeRequest {
            evaluator_file: &eval_str,
            code,
            suffix: &self.program_suffix,
            cascade: self.cascade
                && matches!(tier, EvalTier::Smoke | EvalTier::Fast | EvalTier::Full),
            fast_tier,
            max_stages,
            cascade_thresholds: &self.cascade_thresholds,
            baseline_score: self.baseline_score,
            paired_baseline_dir: baseline_dir_str.as_deref(),
            paired_abba_repeats: self.paired_abba_repeats,
            paired_baseline_entrypoint: self.paired_baseline_entrypoint.as_deref(),
            feature_dimensions: &self.feature_dimensions,
            worktree_path: wt_str.as_deref(),
            workspace_dir: wt_str.as_deref(),
            candidate_files,
            candidate_dir: None,
            staged_files: &[],
            entrypoint_path,
            evaluator_args: &self.evaluator_args,
            enable_artifacts: self.enable_artifacts,
        };
        let paired_active =
            !fast_tier && self.paired_abba_repeats > 0 && self.paired_baseline_dir.is_some();
        let salvage_guard =
            paired_active.then(crate::eval::tiered_racing::SalvageFileGuard::new_temp);
        let salvage_str = salvage_guard
            .as_ref()
            .map(|g| g.path().to_string_lossy().into_owned());
        let effective_max_abba_pairs = match self.max_abba_pairs {
            Some(n) => n,
            None if paired_active => crate::eval::tiered_racing::DEFAULT_MAX_ABBA_PAIRS,
            None => 0,
        };
        let ext_req = ExtendedBridgeRequest {
            base: req,
            max_abba_pairs: effective_max_abba_pairs,
            hedged_eb_alpha: self.hedged_eb_alpha,
            min_paired_samples: self.min_paired_samples,
            required_e_threshold: self.required_e_threshold,
        };
        let tiered_req = crate::eval::tiered_racing::TieredBridgeRequest::from_racing(
            ext_req,
            self.tiered_racing,
            self.timeout,
            salvage_str.as_deref(),
            self.abba_seed,
        );
        let py_args = self.python_args();
        let stdin_bytes = serde_json::to_vec(&tiered_req)?;
        let enable_art_env = if self.enable_artifacts {
            "true"
        } else {
            "false"
        };

        let scratch_dir = std::env::temp_dir().join(format!(
            "brachis-eval-scratch-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&scratch_dir)
            .map_err(|e| BrachisError::io_path(&scratch_dir, e))?;
        struct EvalScratchDirGuard(PathBuf);
        impl Drop for EvalScratchDirGuard {
            fn drop(&mut self) {
                if let Err(err) = std::fs::remove_dir_all(&self.0) {
                    tracing::debug!(path = %self.0.display(), error = %err, "failed removing eval scratch dir");
                }
            }
        }
        let _scratch_guard = EvalScratchDirGuard(scratch_dir.clone());
        let scratch_str = scratch_dir.to_string_lossy().into_owned();

        for attempt in 0..=self.max_retries {
            let mut spec = ProcessSpec::new(self.python_bin.clone(), py_args.clone());
            spec.cwd = worktree_path
                .map(Path::to_path_buf)
                .or_else(|| eval_abs.parent().map(Path::to_path_buf));
            spec.env
                .push(("ENABLE_ARTIFACTS".into(), enable_art_env.into()));
            spec.env.push(("TMPDIR".into(), scratch_str.clone()));
            spec.env.push(("TEMP".into(), scratch_str.clone()));
            spec.env.push(("TMP".into(), scratch_str.clone()));
            if let Some(ref cegis_path) = self.cegis_cases_file
                && cegis_path.is_file()
            {
                spec.env.push((
                    crate::cegis::BRACHIS_CEGIS_CASES_ENV.into(),
                    cegis_path.to_string_lossy().into_owned(),
                ));
            }
            spec.stdin_bytes = Some(stdin_bytes.clone());
            spec.timeout = self.timeout;
            spec.max_memory_bytes = self.memory_limit_mb.map(|m| m.saturating_mul(1024 * 1024));
            spec.rlimits.nproc = self.max_processes.map(u64::from);
            spec.cancel_flag = self.cancel_flag.clone();
            spec.enable_linux_perf = self.enable_linux_perf;
            spec.sandbox = self.sandbox.as_ref().map(|p| {
                let mut writable = vec![scratch_dir.clone()];
                if let Some(wt) = worktree_path {
                    writable.push(wt.to_path_buf());
                }
                if let Some(ref sg) = salvage_guard {
                    #[cfg(target_os = "linux")]
                    if !sg.path().exists()
                        && let Err(err) = std::fs::File::create(sg.path())
                    {
                        tracing::debug!(path = %sg.path().display(), error = %err, "pre-touch salvage file failed");
                    }
                    writable.push(sg.path().to_path_buf());
                }
                let mut read_only = Vec::new();
                if let Some(eval_dir) = eval_abs.parent() {
                    read_only.push(eval_dir.to_path_buf());
                }
                if let Some(ref base_dir) = self.paired_baseline_dir {
                    read_only.push(base_dir.clone());
                }
                if let Some(cegis_dir) = self.cegis_cases_file.as_deref().and_then(Path::parent) {
                    read_only.push(cegis_dir.to_path_buf());
                }
                p.with_writable_dirs(&writable)
                    .with_read_only_dirs(read_only)
            });
            let timed = self.runner.run(spec).await?;
            let (raw_stdout, raw_stderr) = (
                String::from_utf8_lossy(&timed.stdout).into_owned(),
                String::from_utf8_lossy(&timed.stderr).into_owned(),
            );
            if timed.cancelled {
                return Ok(cancelled_report(
                    candidate_id,
                    tier,
                    &timed,
                    &raw_stdout,
                    &raw_stderr,
                    "python bridge",
                ));
            }
            if timed.timed_out {
                return Ok(crate::eval::tiered_racing::build_timed_out_salvaged_report(
                    candidate_id,
                    tier,
                    &timed,
                    &raw_stdout,
                    &raw_stderr,
                    self.timeout,
                    salvage_guard.as_ref().map(|g| g.path()),
                ));
            }
            if let Some(rep) = timed_failure_report(
                candidate_id,
                tier,
                &timed,
                &raw_stdout,
                &raw_stderr,
                self.timeout,
                "python bridge",
            ) {
                return Ok(rep);
            }
            let resp: BridgeResponse = parse_json_tail(&raw_stdout).map_err(|e| {
                BrachisError::Evaluation(format!(
                    "python bridge produced invalid JSON (exit {:?}): {e}; stderr={}",
                    timed.exit_code,
                    raw_stderr.trim()
                ))
            })?;
            if resp.exception_raised && attempt < self.max_retries {
                tracing::debug!(
                    "retrying python bridge evaluation attempt {} after exception: {:?}",
                    attempt + 1,
                    resp.error_message
                );
                continue;
            }
            return Ok(build_bridge_report(
                candidate_id,
                tier,
                resp,
                &timed,
                raw_stderr,
                BridgeReportOptions {
                    enable_artifacts: self.enable_artifacts,
                    sandbox_mode_label: &self.sandbox_mode_label,
                    use_container_rusage: false,
                },
            ));
        }
        unreachable!("loop always returns on attempt == self.max_retries")
    }
}

#[async_trait]
impl EvalPipeline for PythonBridgeEvaluator {
    fn requires_global_benchmark_lease(&self) -> bool {
        true
    }

    async fn evaluate(
        &self,
        proposal: &Proposal,
        sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> Result<EvalReport> {
        let ep = proposal.effective_target_file();
        self.evaluate_files(
            proposal.id,
            &proposal.proposed_code,
            &proposal.candidate_files,
            ep,
            Some(&sandbox.worktree_path),
            tier,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use crate::model::EvalStatus;

    use super::*;

    #[tokio::test]
    async fn python_bridge_multifile_telemetry_and_exact_error() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-pybridge-multifile-{}",
            uuid::Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let eval_py = dir.join("eval.py");
        fs::write(
            &eval_py,
            r#"import json, os, stat
def evaluate(path):
    cdir = os.environ["BRACHIS_CANDIDATE_DIR"]
    files = json.loads(os.environ["BRACHIS_CANDIDATE_FILES"])
    assert "pkg/helper.py" in files and "main.py" in files
    assert (os.stat(path).st_mode & 0o777) == 0o644
    text = open(path).read()
    if "EXACT_ERR" in text:
        return {"combined_score": 0.0, "error": "ZeroDivisionError: boom"}
    if "ART_ERR" in text:
        return {"stage1_passed": 0, "combined_score": 0.0, "artifacts": {"error": "bad input shape"}}
    return {
        "combined_score": 2.0,
        "case_scores": {"c1": 0.9},
        "phase_breakdown_ms": {"parse": 10.0, "solve": 30.0},
        "compile_load_ms": 5.0,
        "null_model_delta": 0.02,
        "artifacts": {
            "dev_per_file": {"a.py": 20.0, "b.py": 5.0},
            "syn_per_file": {"s.py": 10.0},
            "dev_passes": [10.0, 12.0, 14.0],
        },
    }
"#,
        )
        .expect("write eval.py");
        let bridge = PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(10))
            .with_cascade(false, Vec::new());
        assert_eq!(bridge.python_args(), vec!["-c", PYTHON_BRIDGE_SCRIPT]);

        let files = BTreeMap::from([
            ("main.py".to_owned(), "x = 1\n".to_owned()),
            ("pkg/helper.py".to_owned(), "y = 2\n".to_owned()),
        ]);
        let rep = bridge
            .evaluate_files(
                CandidateId::new(),
                "",
                &files,
                Some("main.py"),
                Some(&dir),
                EvalTier::Full,
            )
            .await
            .expect("eval ok");
        assert_eq!(
            rep.status,
            EvalStatus::Passed,
            "err={:?} stderr={}",
            rep.error_message,
            rep.evidence.stderr
        );
        assert_eq!(rep.measurements.per_task_scores.get("c1"), Some(&0.9));
        assert!((rep.measurements.per_task_scores["dev:a.py"] - 50.0).abs() < 1e-6);
        assert!((rep.measurements.per_task_scores["syn:s.py"] - 100.0).abs() < 1e-6);
        assert_eq!(
            rep.measurements.phase_breakdown_ms.get("solve"),
            Some(&30.0)
        );
        assert_eq!(rep.measurements.compile_tax_ms, Some(5.0));
        assert_eq!(rep.integrity.null_model_delta, Some(0.02));
        assert_eq!(rep.measurements.sample_stats["dev_passes"].count, 3);
        let raw = rep.evidence.raw_json.as_ref().expect("raw_json");
        assert_eq!(raw["sandbox_mode"], "trusted_host");
        assert_eq!(raw["hotspots"][0]["function"], "solve");
        assert!(rep.evidence.artifacts["dev_per_file"].contains("\"a.py\""));

        for (src, expected_err) in [
            ("# EXACT_ERR\n", "ZeroDivisionError: boom"),
            ("# ART_ERR\n", "bad input shape"),
        ] {
            let f = BTreeMap::from([
                ("main.py".to_owned(), src.to_owned()),
                ("pkg/helper.py".to_owned(), "y = 2\n".to_owned()),
            ]);
            let r = bridge
                .evaluate_files(
                    CandidateId::new(),
                    "",
                    &f,
                    Some("main.py"),
                    Some(&dir),
                    EvalTier::Full,
                )
                .await
                .expect("err eval");
            assert_eq!(r.status, EvalStatus::Failed);
            assert_eq!(r.error_message.as_deref(), Some(expected_err));
        }

        assert!(validate_candidate_rel_path("../escape.py").is_err());
        assert!(validate_candidate_rel_path("/etc/passwd").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn mixture_abba_breaks_high_elond_thresholds_and_stops_null_early() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-pybridge-abba-mix-{}",
            uuid::Uuid::now_v7().simple()
        ));
        let base_dir = dir.join("base");
        fs::create_dir_all(&base_dir).expect("mkdir");
        fs::write(base_dir.join("main.py"), "SPEED = 1.0\n").expect("write base");
        let eval_py = dir.join("eval.py");
        fs::write(
            &eval_py,
            r#"def evaluate(path):
    txt = open(path).read()
    if "FAST" in txt:
        return {"combined_score": 7.8}
    if "SLOW" in txt:
        return {"combined_score": 0.5}
    return {"combined_score": 1.0}
"#,
        )
        .expect("write eval.py");
        let bridge = PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(15))
            .with_cascade(false, Vec::new())
            .with_paired_baseline_dir(Some(base_dir))
            .with_paired_abba_repeats(2)
            .with_sequential_abba_config(12, 0.05, 2)
            .with_required_e_threshold(Some(514.34));

        let fast_rep = bridge
            .evaluate_files(
                CandidateId::new(),
                "SPEED = 7.8 # FAST\n",
                &BTreeMap::new(),
                Some("main.py"),
                Some(&dir),
                EvalTier::Full,
            )
            .await
            .expect("fast eval");
        assert_eq!(fast_rep.status, EvalStatus::Passed);
        let seq_e = fast_rep.measurements.scalar_scores["sequential_e_value"];
        let pairs = fast_rep.measurements.paired_baseline_samples.len();
        assert!(
            seq_e >= 20.0,
            "expected 4-branch mixture to clear alpha=0.05 threshold (>=20), got e={seq_e} pairs={pairs}"
        );
        assert!(
            pairs <= 12,
            "strict max_abba_pairs=12 cap must never expand past 6 blocks (12 pairs), got {pairs}"
        );
        assert_eq!(
            fast_rep.measurements.scalar_scores["abba_optional_stopping"],
            1.0
        );

        let slow_rep = bridge
            .evaluate_files(
                CandidateId::new(),
                "SPEED = 0.5 # SLOW\n",
                &BTreeMap::new(),
                Some("main.py"),
                Some(&dir),
                EvalTier::Full,
            )
            .await
            .expect("slow eval");
        let slow_pairs = slow_rep.measurements.paired_baseline_samples.len();
        assert!(
            slow_pairs <= 4,
            "expected futility early-stop within 2 ABBA blocks (<=4 pairs / <=8 evals), got {slow_pairs}"
        );
        assert!(
            slow_rep.measurements.scalar_scores["sequential_e_value"] < 0.30,
            "expected 2-block regression sequential_e_value < 0.30 (25% aKelly cash floor + collapsed fixed branches), got {}",
            slow_rep.measurements.scalar_scores["sequential_e_value"]
        );
        let raw_slow = slow_rep.evidence.raw_json.as_ref().expect("slow raw");
        assert_eq!(raw_slow["abba_futility_stop"], true);

        let fixed_bridge = bridge.with_sequential_abba_config(0, 0.05, 2);
        let fixed_rep = fixed_bridge
            .evaluate_files(
                CandidateId::new(),
                "SPEED = 7.8 # FAST\n",
                &BTreeMap::new(),
                Some("main.py"),
                Some(&dir),
                EvalTier::Full,
            )
            .await
            .expect("fixed eval");
        assert_eq!(fixed_rep.measurements.paired_baseline_samples.len(), 4);
        assert_eq!(
            fixed_rep.measurements.scalar_scores["abba_optional_stopping"],
            0.0
        );

        // Heavy-tailed exchangeable log-normal null check via `AbbaRacingSession` obeys Ville bound.
        let mut rng = 0xBEEF_CAFE_1234_5678u64;
        let mut next_norm = || -> f64 {
            let mut next_u = || -> f64 {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((rng >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
            };
            let (u1, u2) = (next_u(), next_u());
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let trials = 600usize;
        let cfg = crate::eval::tiered_racing::TieredRacingConfig::default();
        let false_hits = (0..trials)
            .filter(|&t| {
                let mut s =
                    crate::eval::tiered_racing::AbbaRacingSession::new(cfg, true, None, t as u64);
                (0..s.max_blocks()).any(|_| {
                    let (b1, c1, c2, b2) = (
                        (2.2 * next_norm()).exp(),
                        (2.2 * next_norm()).exp(),
                        (2.2 * next_norm()).exp(),
                        (2.2 * next_norm()).exp(),
                    );
                    matches!(
                        s.observe_block(c1, b1, c2, b2, 0.01),
                        crate::eval::tiered_racing::AbbaRacingVerdict::PromoteEarly
                    )
                })
            })
            .count();
        let fpr = false_hits as f64 / trials as f64;
        assert!(
            fpr <= 0.055,
            "heavy-tailed null FPR exceeded Ville bound: {fpr:.4}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn python_bridge_script_has_no_uncalibrated_median_early_stop() {
        assert!(
            !PYTHON_BRIDGE_SCRIPT.contains("_py_median(block_diffs) <= 0.0"),
            "uncalibrated median early-stop must not remain in PYTHON_BRIDGE_SCRIPT"
        );
        assert!(
            PYTHON_BRIDGE_SCRIPT.contains("if m_minus >= reject_thresh or se_futile or tie_stop:"),
            "calibrated futility early-stop guard must remain active"
        );
        assert!(
            PYTHON_BRIDGE_SCRIPT.contains("if blk + 1 >= min_blocks and m_plus >= promote_thresh:"),
            "calibrated promotion early-stop guard must remain active"
        );
    }

    #[tokio::test]
    async fn python_bridge_propagates_rusage_page_faults_and_uses_dedicated_scratch_dir() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-pybridge-metrology-{}",
            uuid::Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let eval_py = dir.join("eval.py");
        fs::write(
            &eval_py,
            r#"import os
def evaluate(path):
    buf = bytearray(1024 * 1024)
    tmp = os.environ.get("TMPDIR", "")
    return {
        "combined_score": float(len(buf) > 0),
        "artifacts": {"tmpdir": tmp},
    }
"#,
        )
        .expect("write eval.py");
        let iso = IsolationConfig {
            enable_linux_perf: true,
            ..IsolationConfig::default()
        };
        let bridge = PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(10))
            .with_cascade(false, Vec::new())
            .with_isolation_config(&iso);
        assert!(bridge.enable_linux_perf);
        let rep = bridge
            .evaluate_code(CandidateId::new(), "x = 1\n", Some(&dir), EvalTier::Full)
            .await
            .expect("eval ok");
        assert_eq!(rep.status, EvalStatus::Passed);
        let minflt = rep
            .measurements
            .scalar_scores
            .get("minor_page_faults")
            .copied()
            .expect("minor_page_faults propagated");
        assert!(minflt > 0.0, "expected >0 minor_page_faults, got {minflt}");
        assert!(
            rep.measurements
                .scalar_scores
                .contains_key("major_page_faults")
        );
        let tmpdir = rep
            .evidence
            .artifacts
            .get("tmpdir")
            .map(String::as_str)
            .unwrap_or("");
        assert!(
            tmpdir.contains("brachis-eval-scratch-"),
            "expected dedicated scratch TMPDIR, got {tmpdir:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
