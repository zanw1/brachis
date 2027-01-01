//! Dual-oracle differential verification executing reference seeds and candidate programs
//! under process-group isolated anytime timeouts via `brachis_core::eval::timing`.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::error::{BrachisError, Result};
use crate::eval::sandbox::SandboxProfile;
use crate::eval::timing::{ProcessSpec, RlimitConfig, TimedOutput, run_timed_process_blocking};

/// Minimum anytime timeout floor mandated by the CEGIS oracle contract (50 ms).
const ANYTIME_FLOOR_MS: u64 = 50;

/// Maximum bytes included in a diagnostic stderr excerpt.
const STDERR_EXCERPT_BYTES: usize = 240;

/// Serializable specification for launching a seed, candidate, or certificate verifier process.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandTarget {
    /// Executable program path or name resolved via `PATH`.
    pub program: String,
    /// Arguments passed to the executable.
    pub args: Vec<String>,
    /// Optional working directory for the child process.
    pub cwd: Option<PathBuf>,
    /// Extra environment variable pairs appended to the child process environment.
    pub env: Vec<(String, String)>,
    /// Optional OS sandbox profile enforced when executing this command.
    #[serde(skip)]
    pub sandbox: Option<SandboxProfile>,
    /// Optional POSIX resource limits enforced in child `pre_exec`.
    #[serde(skip)]
    pub rlimits: Option<RlimitConfig>,
}

fn sandbox_eq(a: &Option<SandboxProfile>, b: &Option<SandboxProfile>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            x.enabled == y.enabled
                && x.writable_dirs == y.writable_dirs
                && x.allow_network == y.allow_network
                && x.strict == y.strict
                && x.allow_unix_sockets == y.allow_unix_sockets
        }
        _ => false,
    }
}

fn rlimits_eq(a: &Option<RlimitConfig>, b: &Option<RlimitConfig>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            x.cpu_secs == y.cpu_secs
                && x.nofile == y.nofile
                && x.nproc == y.nproc
                && x.address_space_bytes == y.address_space_bytes
        }
        _ => false,
    }
}

impl PartialEq for CommandTarget {
    fn eq(&self, other: &Self) -> bool {
        self.program == other.program
            && self.args == other.args
            && self.cwd == other.cwd
            && self.env == other.env
            && sandbox_eq(&self.sandbox, &other.sandbox)
            && rlimits_eq(&self.rlimits, &other.rlimits)
    }
}

impl Eq for CommandTarget {}

impl CommandTarget {
    /// Creates a minimal command specification with default cwd and empty extra environment.
    #[must_use]
    pub fn new(program: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            args,
            cwd: None,
            env: Vec::new(),
            sandbox: None,
            rlimits: None,
        }
    }

    /// Converts this target into a [`ProcessSpec`] with stdin payload, timeout, and kill grace period.
    #[must_use]
    pub fn to_process_spec(
        &self,
        stdin_bytes: &[u8],
        timeout: Duration,
        grace_period: Duration,
        max_capture_bytes: usize,
    ) -> ProcessSpec {
        let mut spec = ProcessSpec::new(self.program.clone(), self.args.clone());
        spec.cwd = self.cwd.clone();
        spec.env = self.env.clone();
        spec.stdin_bytes = Some(stdin_bytes.to_vec());
        spec.timeout = timeout;
        spec.grace_period = grace_period;
        spec.max_capture_bytes = max_capture_bytes;
        spec.sandbox = self.sandbox.clone();
        if let Some(ref rl) = self.rlimits {
            spec.rlimits = rl.clone();
        }
        spec
    }
}

/// Output comparison policy used by [`DualOracleVerifier`] when no custom certificate verifier
/// is configured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputToleranceMode {
    /// Exact byte-for-byte stdout equality (default).
    #[default]
    Exact,
    /// Token-wise comparison allowing floating-point tokens within `atol + rtol * max(|a|, |b|)`.
    FloatRtol,
    /// Token-wise UTF-8 comparison ignoring runs of ASCII whitespace and trailing newlines.
    WhitespaceNormalized,
}

impl OutputToleranceMode {
    /// Returns the canonical `snake_case` mode identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::FloatRtol => "float_rtol",
            Self::WhitespaceNormalized => "whitespace_normalized",
        }
    }
}

const fn default_float_rtol() -> f64 {
    1e-6
}

const fn default_float_atol() -> f64 {
    1e-9
}

/// Compares `expected` and `actual` outputs under `mode`.
#[must_use]
pub fn outputs_match(
    expected: &[u8],
    actual: &[u8],
    mode: OutputToleranceMode,
    rtol: f64,
    atol: f64,
) -> bool {
    match mode {
        OutputToleranceMode::Exact => expected == actual,
        OutputToleranceMode::WhitespaceNormalized => {
            match (std::str::from_utf8(expected), std::str::from_utf8(actual)) {
                (Ok(e), Ok(a)) => e.split_whitespace().eq(a.split_whitespace()),
                _ => expected.trim_ascii() == actual.trim_ascii(),
            }
        }
        OutputToleranceMode::FloatRtol => {
            let (Ok(e), Ok(a)) = (std::str::from_utf8(expected), std::str::from_utf8(actual))
            else {
                return expected == actual;
            };
            let etoks: Vec<&str> = e.split_whitespace().collect();
            let atoks: Vec<&str> = a.split_whitespace().collect();
            if etoks.len() != atoks.len() {
                return false;
            }
            let eff_rtol = if rtol.is_finite() && rtol >= 0.0 {
                rtol
            } else {
                default_float_rtol()
            };
            let eff_atol = if atol.is_finite() && atol >= 0.0 {
                atol
            } else {
                default_float_atol()
            };
            etoks.iter().zip(atoks.iter()).all(|(et, at)| {
                if et == at {
                    return true;
                }
                match (et.parse::<f64>(), at.parse::<f64>()) {
                    (Ok(ev), Ok(av)) if ev.is_finite() && av.is_finite() => {
                        (ev - av).abs() <= eff_atol + eff_rtol * ev.abs().max(av.abs())
                    }
                    _ => false,
                }
            })
        }
    }
}

/// Configuration knobs governing [`DualOracleVerifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleConfig {
    /// Absolute wall-clock timeout ceiling for both seed and candidate executions.
    pub hard_timeout: Duration,
    /// Anytime multiplier applied to `t_seed` (`T_cap = min(hard_timeout, max(mult * t_seed, 50ms))`).
    pub anytime_mult: f64,
    /// Grace window between `SIGTERM` and `SIGKILL` when reaping timed-out process groups.
    pub grace_period: Duration,
    /// Maximum stdout/stderr bytes captured per process execution.
    pub max_capture_bytes: usize,
    /// Optional external certificate verifier invoked when exact stdout equality is replaced by proof checking.
    pub certificate_verifier: Option<CommandTarget>,
    /// Output comparison tolerance mode (`exact`, `float_rtol`, `whitespace_normalized`).
    #[serde(default)]
    pub tolerance_mode: OutputToleranceMode,
    /// Relative tolerance applied when `tolerance_mode == OutputToleranceMode::FloatRtol`.
    #[serde(default = "default_float_rtol")]
    pub float_rtol: f64,
    /// Absolute tolerance applied when `tolerance_mode == OutputToleranceMode::FloatRtol`.
    #[serde(default = "default_float_atol")]
    pub float_atol: f64,
}

impl Default for OracleConfig {
    fn default() -> Self {
        Self {
            hard_timeout: Duration::from_secs(5),
            anytime_mult: 4.0,
            grace_period: Duration::from_millis(30),
            max_capture_bytes: 512 * 1024,
            certificate_verifier: None,
            tolerance_mode: OutputToleranceMode::Exact,
            float_rtol: default_float_rtol(),
            float_atol: default_float_atol(),
        }
    }
}

/// Typed differential verdict emitted by [`DualOracleVerifier`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CegisVerdict {
    /// Candidate succeeded within `T_cap` and matched the seed output (or passed certificate checking).
    Verified,
    /// Candidate exited 0 within `T_cap` but stdout differed from the reference seed output.
    WrongOutput {
        /// SHA-256 hex digest of reference seed stdout.
        expected_sha256: String,
        /// SHA-256 hex digest of candidate stdout.
        actual_sha256: String,
    },
    /// Candidate exited 0 within `T_cap`, but the configured certificate verifier rejected its output.
    CertificateRejected {
        /// Exit code returned by the certificate verifier, if exited normally.
        exit_code: Option<i32>,
        /// Short diagnostic message explaining rejection.
        reason: String,
    },
    /// Candidate failed via non-zero exit code, signal, OOM, or process-limit kill.
    Crash {
        /// Process exit code if exited normally.
        exit_code: Option<i32>,
        /// Terminating signal number if signaled.
        signal: Option<i32>,
        /// Truncated stderr excerpt.
        stderr_excerpt: String,
    },
    /// Candidate exceeded the anytime timeout cap `T_cap` and its process group was killed.
    TimeoutBlowup {
        /// Observed wall-clock duration in milliseconds.
        elapsed_ms: u64,
        /// Enforced anytime timeout cap in milliseconds.
        timeout_cap_ms: u64,
    },
    /// Reference seed itself failed or timed out on the input, preventing oracle verification.
    SeedFailed {
        /// Seed exit code if exited normally.
        exit_code: Option<i32>,
        /// Diagnostic failure description.
        reason: String,
    },
}

impl CegisVerdict {
    /// Returns `true` when the candidate passed differential verification.
    #[must_use]
    pub fn is_verified(&self) -> bool {
        matches!(self, Self::Verified)
    }

    /// Returns `true` when the verdict identifies a reproducible candidate failure.
    #[must_use]
    pub fn is_counterexample(&self) -> bool {
        matches!(
            self,
            Self::WrongOutput { .. }
                | Self::CertificateRejected { .. }
                | Self::Crash { .. }
                | Self::TimeoutBlowup { .. }
        )
    }

    /// Returns a stable snake_case tag describing the verdict variant.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::WrongOutput { .. } => "wrong_output",
            Self::CertificateRejected { .. } => "certificate_rejected",
            Self::Crash { .. } => "crash",
            Self::TimeoutBlowup { .. } => "timeout_blowup",
            Self::SeedFailed { .. } => "seed_failed",
        }
    }
}

/// Complete differential verification report for one `(seed, candidate, input)` triple.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CegisReport {
    /// Content-addressed SHA-256 hex digest of the evaluated input bytes.
    pub input_sha256: String,
    /// Structured differential verdict.
    pub verdict: CegisVerdict,
    /// Reference seed wall-clock time in milliseconds.
    pub seed_wall_ms: f64,
    /// Reference seed kernel CPU time (`user + sys`) in milliseconds.
    pub seed_cpu_ms: f64,
    /// Candidate wall-clock time in milliseconds.
    pub candidate_wall_ms: f64,
    /// Candidate kernel CPU time (`user + sys`) in milliseconds.
    pub candidate_cpu_ms: f64,
    /// Enforced anytime timeout cap `T_cap` in milliseconds.
    pub timeout_cap_ms: u64,
    /// Normalized complexity regret `S_adv = t(cand, x) / max(min_p t(p, x), 1.0)`.
    pub complexity_regret: f64,
    /// Captured stdout bytes from the reference seed.
    pub seed_stdout: Vec<u8>,
    /// Captured stdout bytes from the candidate.
    pub candidate_stdout: Vec<u8>,
    /// Captured stderr bytes from the candidate.
    pub candidate_stderr: Vec<u8>,
}

impl CegisReport {
    /// Returns `true` when verification passed cleanly.
    #[must_use]
    pub fn is_verified(&self) -> bool {
        self.verdict.is_verified()
    }

    /// Returns `true` when the report captures a reproducible candidate counterexample.
    #[must_use]
    pub fn is_counterexample(&self) -> bool {
        self.verdict.is_counterexample()
    }
}

/// Computes normalized complexity regret `S_adv = candidate_ms / max(min_p portfolio_ms[p], 1.0)`.
#[must_use]
pub fn complexity_regret(candidate_ms: f64, peer_costs_ms: &[f64]) -> f64 {
    let best_peer = peer_costs_ms
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .fold(f64::INFINITY, f64::min);
    let denom = if best_peer.is_finite() {
        best_peer.max(1.0)
    } else {
        1.0
    };
    let numer = if candidate_ms.is_finite() && candidate_ms >= 0.0 {
        candidate_ms
    } else {
        0.0
    };
    numer / denom
}

/// Dual-oracle differential runner enforcing anytime process-group timeouts and regret tracking.
#[derive(Debug, Clone)]
pub struct DualOracleVerifier {
    config: OracleConfig,
}

impl Default for DualOracleVerifier {
    fn default() -> Self {
        Self::new(OracleConfig::default())
    }
}

impl DualOracleVerifier {
    /// Creates a verifier with the provided [`OracleConfig`].
    #[must_use]
    pub fn new(config: OracleConfig) -> Self {
        Self { config }
    }

    /// Returns the active oracle configuration.
    #[must_use]
    pub fn config(&self) -> &OracleConfig {
        &self.config
    }

    /// Computes anytime cap `T_cap = min(hard_timeout, max(anytime_mult * seed_wall_ms, 50ms))`.
    #[must_use]
    pub fn anytime_timeout(&self, seed_wall_ms: f64) -> Duration {
        let mult = if self.config.anytime_mult.is_finite() && self.config.anytime_mult > 0.0 {
            self.config.anytime_mult
        } else {
            1.0
        };
        let seed_ms = if seed_wall_ms.is_finite() && seed_wall_ms > 0.0 {
            seed_wall_ms
        } else {
            0.0
        };
        let scaled_ms = (mult * seed_ms).max(ANYTIME_FLOOR_MS as f64);
        let scaled = Duration::from_secs_f64((scaled_ms / 1_000.0).min(86_400.0));
        self.config.hard_timeout.min(scaled)
    }

    /// Verifies `candidate` against `seed` on `input`, using `seed_wall_ms` as the regret baseline.
    pub fn verify(
        &self,
        seed: &CommandTarget,
        candidate: &CommandTarget,
        input: &[u8],
    ) -> Result<CegisReport> {
        self.verify_with_peers(seed, candidate, input, &[])
    }

    /// Verifies `candidate` against `seed` on `input`, computing `S_adv` against `seed` and `peer_costs_ms`.
    pub fn verify_with_peers(
        &self,
        seed: &CommandTarget,
        candidate: &CommandTarget,
        input: &[u8],
        peer_costs_ms: &[f64],
    ) -> Result<CegisReport> {
        let input_sha256 = sha256_hex(input);
        let seed_spec = seed.to_process_spec(
            input,
            self.config.hard_timeout,
            self.config.grace_period,
            self.config.max_capture_bytes,
        );
        let seed_out = run_timed_process_blocking(&seed_spec)?;
        let seed_wall_ms = us_to_ms(seed_out.wall_time_us);
        let seed_cpu_ms = us_to_ms(seed_out.total_cpu_us);
        let timeout_cap = self.anytime_timeout(seed_wall_ms);
        let timeout_cap_ms = timeout_cap.as_millis() as u64;

        if !seed_out.succeeded() || seed_out.stdout_truncated {
            let reason = if seed_out.timed_out {
                format!("seed timed out after {:.2}ms", seed_wall_ms)
            } else if seed_out.stdout_truncated {
                "seed stdout truncated".to_owned()
            } else {
                format!(
                    "seed failed (exit={:?}, signal={:?}): {}",
                    seed_out.exit_code,
                    seed_out.signal,
                    excerpt_utf8(&seed_out.stderr)
                )
            };
            return Ok(CegisReport {
                input_sha256,
                verdict: CegisVerdict::SeedFailed {
                    exit_code: seed_out.exit_code,
                    reason,
                },
                seed_wall_ms,
                seed_cpu_ms,
                candidate_wall_ms: 0.0,
                candidate_cpu_ms: 0.0,
                timeout_cap_ms,
                complexity_regret: 0.0,
                seed_stdout: seed_out.stdout,
                candidate_stdout: Vec::new(),
                candidate_stderr: Vec::new(),
            });
        }

        let cand_spec = candidate.to_process_spec(
            input,
            timeout_cap,
            self.config.grace_period,
            self.config.max_capture_bytes,
        );
        let cand_out = run_timed_process_blocking(&cand_spec)?;
        let candidate_wall_ms = us_to_ms(cand_out.wall_time_us);
        let candidate_cpu_ms = us_to_ms(cand_out.total_cpu_us);

        let mut all_peers = Vec::with_capacity(peer_costs_ms.len() + 1);
        all_peers.push(seed_wall_ms);
        all_peers.extend_from_slice(peer_costs_ms);
        let regret = complexity_regret(candidate_wall_ms, &all_peers);

        let verdict = self.classify_candidate(&seed_out, &cand_out, input, timeout_cap_ms)?;
        Ok(CegisReport {
            input_sha256,
            verdict,
            seed_wall_ms,
            seed_cpu_ms,
            candidate_wall_ms,
            candidate_cpu_ms,
            timeout_cap_ms,
            complexity_regret: regret,
            seed_stdout: seed_out.stdout,
            candidate_stdout: cand_out.stdout,
            candidate_stderr: cand_out.stderr,
        })
    }

    fn classify_candidate(
        &self,
        seed_out: &TimedOutput,
        cand_out: &TimedOutput,
        input: &[u8],
        timeout_cap_ms: u64,
    ) -> Result<CegisVerdict> {
        if cand_out.timed_out {
            return Ok(CegisVerdict::TimeoutBlowup {
                elapsed_ms: cand_out.wall_time_us / 1_000,
                timeout_cap_ms,
            });
        }
        if !cand_out.succeeded() {
            return Ok(CegisVerdict::Crash {
                exit_code: cand_out.exit_code,
                signal: cand_out.signal,
                stderr_excerpt: excerpt_utf8(&cand_out.stderr),
            });
        }
        if cand_out.stdout_truncated {
            return Ok(CegisVerdict::CertificateRejected {
                exit_code: None,
                reason: "candidate stdout truncated before comparison".to_owned(),
            });
        }

        if let Some(ref cert_cmd) = self.config.certificate_verifier {
            return self.run_certificate_verifier(
                cert_cmd,
                input,
                &seed_out.stdout,
                &cand_out.stdout,
            );
        }

        if outputs_match(
            &seed_out.stdout,
            &cand_out.stdout,
            self.config.tolerance_mode,
            self.config.float_rtol,
            self.config.float_atol,
        ) {
            Ok(CegisVerdict::Verified)
        } else {
            Ok(CegisVerdict::WrongOutput {
                expected_sha256: sha256_hex(&seed_out.stdout),
                actual_sha256: sha256_hex(&cand_out.stdout),
            })
        }
    }

    fn run_certificate_verifier(
        &self,
        verifier: &CommandTarget,
        input: &[u8],
        seed_stdout: &[u8],
        cand_stdout: &[u8],
    ) -> Result<CegisVerdict> {
        let _temp = TempCertFiles::create(input, seed_stdout, cand_stdout)?;
        let mut spec = verifier.to_process_spec(
            cand_stdout,
            self.config.hard_timeout,
            self.config.grace_period,
            self.config.max_capture_bytes,
        );
        spec.env.push((
            "CEGIS_INPUT_PATH".to_owned(),
            _temp.input_path.to_string_lossy().into_owned(),
        ));
        spec.env.push((
            "CEGIS_SEED_OUTPUT_PATH".to_owned(),
            _temp.seed_output_path.to_string_lossy().into_owned(),
        ));
        spec.env.push((
            "CEGIS_CANDIDATE_OUTPUT_PATH".to_owned(),
            _temp.candidate_output_path.to_string_lossy().into_owned(),
        ));
        let out = run_timed_process_blocking(&spec)?;
        if out.succeeded() {
            Ok(CegisVerdict::Verified)
        } else {
            Ok(CegisVerdict::CertificateRejected {
                exit_code: out.exit_code,
                reason: if out.timed_out {
                    "certificate verifier timed out".to_owned()
                } else {
                    excerpt_utf8(&out.stderr)
                },
            })
        }
    }

    /// Runs an isolated CPython 3.12+ PEP 669 `sys.monitoring` complexity profiling pass
    /// (`ComplexityCounts`) for PerfFuzz-style adversarial back-edge/branch maximization.
    #[must_use]
    pub fn profile_python_complexity(
        &self,
        script_path: &std::path::Path,
        input_path: Option<&std::path::Path>,
        python_bin: &str,
    ) -> crate::eval::Pep669ProfileReport {
        crate::eval::run_pep669_profile(&crate::eval::Pep669ProfileRequest {
            script_path: script_path.to_path_buf(),
            input_path: input_path.map(std::path::Path::to_path_buf),
            args: Vec::new(),
            python_bin: python_bin.to_owned(),
            timeout: self.config.hard_timeout,
            mode: crate::eval::Pep669Mode::ComplexityCounts,
            max_hot_edges: 64,
            env: Vec::new(),
            sandbox: None,
            rlimits: None,
        })
    }
}

struct TempCertFiles {
    dir: PathBuf,
    input_path: PathBuf,
    seed_output_path: PathBuf,
    candidate_output_path: PathBuf,
}

impl TempCertFiles {
    fn create(input: &[u8], seed_stdout: &[u8], cand_stdout: &[u8]) -> Result<Self> {
        let dir =
            std::env::temp_dir().join(format!("evolve-cegis-cert-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&dir).map_err(|e| BrachisError::io_path(&dir, e))?;
        let input_path = dir.join("input.bin");
        let seed_output_path = dir.join("seed.out");
        let candidate_output_path = dir.join("candidate.out");
        fs::write(&input_path, input).map_err(|e| BrachisError::io_path(&input_path, e))?;
        fs::write(&seed_output_path, seed_stdout)
            .map_err(|e| BrachisError::io_path(&seed_output_path, e))?;
        fs::write(&candidate_output_path, cand_stdout)
            .map_err(|e| BrachisError::io_path(&candidate_output_path, e))?;
        Ok(Self {
            dir,
            input_path,
            seed_output_path,
            candidate_output_path,
        })
    }
}

impl Drop for TempCertFiles {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.dir) {
            tracing::debug!(
                path = %self.dir.display(),
                error = %err,
                "failed to clean temporary CEGIS certificate directory"
            );
        }
    }
}

/// Computes lowercase hex SHA-256 digest of `bytes`.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        if write!(out, "{byte:02x}").is_err() {
            break;
        }
    }
    out
}

fn us_to_ms(us: u64) -> f64 {
    (us as f64) / 1_000.0
}

fn excerpt_utf8(bytes: &[u8]) -> String {
    let limit = bytes.len().min(STDERR_EXCERPT_BYTES);
    String::from_utf8_lossy(&bytes[..limit]).trim().to_owned()
}
