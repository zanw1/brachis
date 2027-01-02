//! Evaluation planning, sandbox execution, `Fast -> Full` tier escalation checks,
//! and default [`EvalPipeline`] construction from [`EvolutionConfig`].

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use chrono::Utc;

use crate::config::{EvolutionConfig, SandboxMode};
use crate::error::{BrachisError, Result};
use crate::eval::{
    DockerEvalConfig, DockerEvaluator, JsonProtocolEvaluator, MakefunConfig, MakefunRunner,
    PythonBridgeEvaluator, SandboxProfile,
};
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, GitOid, IntegrityChecks,
    MeasurementTensor, PreGateVerdict, Proposal, SandboxHandle, ScopePolicy,
};
use crate::traits::{ArchiveIndex, EvalPipeline, GitOidRef, WorkspaceStore};
use crate::workspace::GitWorktreeStore;

use uuid::Uuid;

use super::Governor;
use super::branches::write_program_files_to_dir;
use super::gate_diagnostics::PreGateReport;
use super::presets::PresetRacingDefaults;
use super::types::FAST_PROXY_YARDSTICK;

pub(super) struct PairedBaselineGuard(PathBuf);
impl Drop for PairedBaselineGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(
                path = %self.0.display(),
                error = %err,
                "failed cleaning paired baseline staging directory"
            );
        }
    }
}

pub(super) struct RunEvalPlan {
    pub(super) evaluator: Arc<dyn EvalPipeline>,
    pub(super) workspace: Option<GitWorktreeStore>,
    pub(super) workspace_dir: PathBuf,
    pub(super) base_oid: GitOidRef,
    pub(super) scope: ScopePolicy,
    pub(super) tier: EvalTier,
    pub(super) paired_baseline_guard: Option<PairedBaselineGuard>,
}

/// Optional per-evaluation overrides (custom pipeline or cooperative cancellation flag).
#[derive(Clone, Default)]
pub(super) struct EvalPlanOverrides {
    pub(super) evaluator_override: Option<Arc<dyn EvalPipeline>>,
    pub(super) cancel_flag: Option<Arc<AtomicBool>>,
}

struct PairedBridgeOptions {
    paired_baseline_dir: Option<PathBuf>,
    paired_baseline_entrypoint: Option<String>,
    baseline_score: Option<f64>,
    required_e_threshold: Option<f64>,
    cegis_cases_file: Option<PathBuf>,
    cancel_flag: Option<Arc<AtomicBool>>,
    racing_defaults: Option<PresetRacingDefaults>,
}

pub(super) enum EvalPlan {
    Immediate(Box<EvalReport>),
    Run(Box<RunEvalPlan>),
}

impl Governor {
    pub(super) fn recommended_tier(&self) -> EvalTier {
        if self.config.evaluator.paired_interleaved_eval {
            return EvalTier::Full;
        }
        if self.profile.enable_yardstick
            && self.yardstick.is_active(FAST_PROXY_YARDSTICK)
            && self.config.evaluator.cascade_evaluation
        {
            EvalTier::Fast
        } else {
            EvalTier::Full
        }
    }

    pub(super) fn build_run_eval_plan(
        &self,
        proposal: &Proposal,
        tier: EvalTier,
        overrides: EvalPlanOverrides,
    ) -> Result<EvalPlan> {
        let EvalPlanOverrides {
            evaluator_override,
            cancel_flag,
        } = overrides;
        let used_override = evaluator_override.is_some();
        let Some(mut eval) = evaluator_override.or_else(|| self.evaluator.clone()) else {
            return Err(BrachisError::Config(
                "no evaluator configured and no pre-evaluated report supplied".to_owned(),
            ));
        };
        let mut paired_baseline_guard = None;
        let is_py_eval = self
            .config
            .evaluator_file
            .as_ref()
            .is_some_and(|f| f.extension().and_then(|e| e.to_str()) == Some("py"));
        if !used_override && self.uses_default_evaluator && is_py_eval {
            let mut staged_dir = None;
            let mut staged_ep = None;
            if self.config.evaluator.paired_interleaved_eval
                && let Some(champ_id) = self.progress.best_candidate_id
                && champ_id != proposal.id
                && let Some(champ) = self.archive.get(champ_id)
            {
                let stage_dir =
                    std::env::temp_dir().join(format!("evolve-paired-{}", Uuid::now_v7().simple()));
                if fs::create_dir_all(&stage_dir).is_ok()
                    && write_program_files_to_dir(
                        &stage_dir,
                        champ,
                        self.config.initial_program.as_deref(),
                    )
                    .is_ok()
                {
                    staged_ep = champ.entrypoint_path.clone().or_else(|| {
                        self.config
                            .initial_program
                            .as_ref()
                            .and_then(|p| p.file_name())
                            .map(|n| n.to_string_lossy().into_owned())
                    });
                    staged_dir = Some(stage_dir.clone());
                    paired_baseline_guard = Some(PairedBaselineGuard(stage_dir));
                }
            }
            let cegis_path =
                crate::cegis::cegis_smoke_cases_path(&self.config.state_dir, self.run_id.as_str());
            let cegis_cases_file = cegis_path.is_file().then_some(cegis_path);
            let racing = self.effective_racing_defaults();
            let racing_differs = racing.paired_abba_repeats
                != self.config.evaluator.paired_abba_repeats
                || racing.max_abba_pairs != self.config.metrology.max_abba_pairs;
            if (staged_dir.is_some()
                || cancel_flag.is_some()
                || self.progress.best_score.is_some()
                || cegis_cases_file.is_some()
                || racing_differs)
                && let Some(built) = build_py_or_docker_evaluator(
                    &self.config,
                    PairedBridgeOptions {
                        paired_baseline_dir: staged_dir,
                        paired_baseline_entrypoint: staged_ep,
                        baseline_score: self.progress.best_score.or(self.progress.baseline_score),
                        // Let the bridge racer stop at base 1/alpha; Tier 3 `e-LOND` runs once
                        // afterward on positive-direction champion attempts (zero double-gating).
                        required_e_threshold: None,
                        cegis_cases_file,
                        cancel_flag,
                        racing_defaults: Some(racing),
                    },
                )
            {
                eval = built;
            }
        }
        let branch_slot = proposal
            .branch_index
            .and_then(|idx| self.dream_engine.branch_grid().get(idx));
        let branch_dir = branch_slot
            .and_then(|slot| slot.worktree_path.clone())
            .filter(|p| p.is_dir());
        let base_oid = branch_slot
            .and_then(|slot| slot.git_oid.clone())
            .or_else(|| {
                proposal
                    .parent_id
                    .and_then(|pid| self.archive.get(pid))
                    .and_then(|p| p.git_oid.clone())
            })
            .map_or(GitOidRef::Head, GitOidRef::Oid);
        Ok(EvalPlan::Run(Box::new(RunEvalPlan {
            evaluator: eval,
            workspace: self.workspace.clone(),
            workspace_dir: branch_dir.unwrap_or_else(|| self.config.workspace_dir.clone()),
            base_oid,
            scope: self.config.scope.clone(),
            tier,
            paired_baseline_guard,
        })))
    }

    pub(super) fn prepare_evaluation(
        &self,
        proposal: &Proposal,
        pre_evaluated: Option<EvalReport>,
        tier_override: Option<EvalTier>,
        overrides: EvalPlanOverrides,
    ) -> Result<(PreGateReport, EvalPlan)> {
        if self.hard_stops.halted {
            return Err(self
                .precheck_hard_stops()
                .err()
                .unwrap_or_else(|| BrachisError::InvalidState("run halted".to_owned())));
        }
        let pre_gate_report = self.pre_gate_report(
            proposal,
            proposal.parent_id.and_then(|id| self.archive.get(id)),
        );
        let plan = if let PreGateVerdict::Reject { ref reasons } = pre_gate_report.verdict {
            EvalPlan::Immediate(Box::new(reject_report(
                proposal.id,
                reasons.join("; "),
                IntegrityChecks {
                    blocks_preserved: !reasons.iter().any(|r| r.contains("EVOLVE-BLOCK")),
                    scope_ok: !reasons.iter().any(|r| r.contains("scope")),
                    notes: reasons.clone(),
                    ..IntegrityChecks::default()
                },
            )))
        } else if let Some(rep) = pre_evaluated {
            EvalPlan::Immediate(Box::new(rep))
        } else {
            self.build_run_eval_plan(
                proposal,
                tier_override.unwrap_or_else(|| self.recommended_tier()),
                overrides,
            )?
        };
        Ok((pre_gate_report, plan))
    }

    pub(super) fn should_escalate_fast_to_full(&self, report: &EvalReport) -> bool {
        if report.tier != EvalTier::Fast || report.status != EvalStatus::Passed {
            return false;
        }
        let Some(fast_score) = report.primary_score.filter(|s| s.is_finite()) else {
            return false;
        };
        let beats_incumbent = self.progress.best_score.is_none_or(|b| fast_score > b);
        let calibration_check = self.profile.enable_yardstick
            && self.progress.total_evaluations > 0
            && self.progress.total_evaluations.is_multiple_of(5);
        beats_incumbent || calibration_check
    }
}

/// Executes an [`EvalPlan`] without holding the [`Governor`] mutex, managing worktree sandbox
/// creation, scope diff checking, and cleanup on failure.
pub(super) async fn execute_eval_plan(
    proposal: &Proposal,
    plan: EvalPlan,
) -> Result<(Option<SandboxHandle>, EvalReport)> {
    let EvalPlan::Run(run) = plan else {
        let EvalPlan::Immediate(rep) = plan else {
            unreachable!()
        };
        return Ok((None, *rep));
    };
    let RunEvalPlan {
        evaluator,
        workspace,
        workspace_dir,
        base_oid,
        scope,
        tier,
        paired_baseline_guard: _paired_guard,
    } = *run;
    let sandbox = match &workspace {
        Some(ws) => match ws.create_sandbox(proposal.id, &base_oid).await {
            Ok(sb) => Some(sb),
            Err(err) => {
                tracing::warn!(error = %err, candidate = %proposal.id, "failed creating git worktree sandbox; falling back to workspace_dir");
                None
            }
        },
        None => None,
    };
    let handle = sandbox.clone().unwrap_or_else(|| SandboxHandle {
        id: proposal.id.to_string(),
        worktree_path: workspace_dir,
        branch: None,
        base_oid: GitOid::new("HEAD"),
        created_at: Utc::now(),
    });
    if let (Some(ws), Some(sb)) = (&workspace, &sandbox) {
        let diff = match ws.apply_and_diff(sb, proposal, &scope).await {
            Ok(d) => d,
            Err(err) => {
                if let Err(clean_err) = ws.cleanup(sb).await {
                    tracing::warn!(error = %clean_err, sandbox = %sb.id, "cleanup failed after apply_and_diff error");
                }
                return Err(err);
            }
        };
        if !diff.outside_scope_paths.is_empty() {
            let rep = reject_report(
                proposal.id,
                "scope violation inside worktree".to_owned(),
                IntegrityChecks {
                    scope_ok: false,
                    notes: diff.outside_scope_paths,
                    ..IntegrityChecks::default()
                },
            );
            return Ok((sandbox, rep));
        }
    }
    match evaluator.evaluate(proposal, &handle, tier).await {
        Ok(rep) => Ok((sandbox, rep)),
        Err(err) => {
            if let (Some(ws), Some(sb)) = (&workspace, &sandbox)
                && let Err(clean_err) = ws.cleanup(sb).await
            {
                tracing::warn!(error = %clean_err, sandbox = %sb.id, "cleanup failed after evaluation error");
            }
            Err(err)
        }
    }
}

/// Constructs a synthetic `Rejected` [`EvalReport`] for pre-gate or worktree scope failures.
pub(super) fn reject_report(
    candidate_id: CandidateId,
    msg: String,
    integrity: IntegrityChecks,
) -> EvalReport {
    EvalReport {
        candidate_id,
        status: EvalStatus::Rejected,
        tier: EvalTier::Smoke,
        primary_score: None,
        measurements: MeasurementTensor::default(),
        evidence: EvalEvidence::default(),
        integrity,
        duration_ms: 0,
        evaluated_at: Utc::now(),
        error_message: Some(msg),
    }
}

/// Builds the default [`EvalPipeline`] configured by `config` (Makefun, Docker, Python bridge,
/// or JSON protocol subprocess), honoring sandbox mode, sockets, mounts, env vars, and rlimits.
#[must_use]
pub fn build_default_evaluator(config: &EvolutionConfig) -> Option<Arc<dyn EvalPipeline>> {
    default_evaluator_from_config(config)
}

/// Applies `[isolation]` Docker resource limits while honoring explicit `[evaluator]` overrides.
fn apply_docker_isolation_config(dcfg: &mut DockerEvalConfig, config: &EvolutionConfig) {
    dcfg.cpus = config.isolation.docker_cpus;
    dcfg.memory_mb = config
        .evaluator
        .memory_limit_mb
        .unwrap_or(config.isolation.docker_memory_mb);
    let default_iso_pids = crate::eval::isolation::IsolationConfig::default().docker_pids_limit;
    dcfg.pids_limit = config.evaluator.max_processes.or_else(|| {
        if config.isolation.docker_pids_limit != default_iso_pids {
            Some(config.isolation.docker_pids_limit)
        } else {
            config
                .evaluator
                .docker_pids_limit
                .or(Some(config.isolation.docker_pids_limit))
        }
    });
    dcfg.cpuset_cpus = config.isolation.cpuset_cpus.clone();
}

fn build_py_or_docker_evaluator(
    config: &EvolutionConfig,
    opts: PairedBridgeOptions,
) -> Option<Arc<dyn EvalPipeline>> {
    if config.evaluator.sandbox_mode == SandboxMode::Docker {
        let eval_file = config.evaluator_file.as_ref()?;
        if config.evaluator.command.is_some()
            || eval_file.extension().and_then(|e| e.to_str()) != Some("py")
        {
            return None;
        }
        let image = config
            .evaluator
            .docker_image
            .clone()
            .unwrap_or_else(|| "python:3.12-slim".to_owned());
        let mut dcfg = DockerEvalConfig::new(
            image,
            vec!["python3".into(), eval_file.to_string_lossy().into_owned()],
        );
        dcfg.timeout = Duration::from_secs(config.evaluator.timeout_secs);
        dcfg.max_parallel = config.evaluator.parallel_evaluations.max(1);
        apply_docker_isolation_config(&mut dcfg, config);
        dcfg.platform = config.evaluator.docker_platform.clone();
        dcfg.extra_mounts = config.evaluator.docker_extra_mounts.clone();
        dcfg.env_vars = config.evaluator.docker_env.clone();
        dcfg.read_only_root = config.evaluator.docker_read_only;
        dcfg.python_bridge = true;
        dcfg.evaluator_file = Some(eval_file.clone());
        dcfg.cascade = config.evaluator.cascade_evaluation;
        dcfg.cascade_thresholds = config.evaluator.cascade_thresholds.clone();
        dcfg.feature_dimensions = config.database.feature_dimensions.clone();
        dcfg.evaluator_args = config.evaluator.evaluator_args.clone();
        dcfg.enable_artifacts = config.evaluator.enable_artifacts;
        dcfg.baseline_score = opts.baseline_score;
        dcfg.paired_baseline_dir = opts.paired_baseline_dir;
        let eff_abba_repeats = opts
            .racing_defaults
            .map_or(config.evaluator.paired_abba_repeats, |r| {
                r.paired_abba_repeats
            });
        let eff_max_abba_pairs = opts
            .racing_defaults
            .map_or(config.metrology.max_abba_pairs, |r| r.max_abba_pairs);
        dcfg.paired_abba_repeats = if config.evaluator.paired_interleaved_eval {
            eff_abba_repeats
        } else {
            0
        };
        dcfg.max_abba_pairs = Some(eff_max_abba_pairs);
        dcfg.hedged_eb_alpha = config.metrology.hedged_eb_alpha;
        dcfg.min_paired_samples = config.evaluator.min_paired_samples;
        dcfg.required_e_threshold = opts.required_e_threshold;
        dcfg.paired_baseline_entrypoint = opts.paired_baseline_entrypoint;
        dcfg.cancel_flag = opts.cancel_flag;
        if let Some(ref py) = config.evaluator.python_bin {
            dcfg.python_bin = py.clone();
        }
        if let Some(ext) = config.file_suffix.as_deref() {
            dcfg.program_suffix = if ext.starts_with('.') {
                ext.to_owned()
            } else {
                format!(".{ext}")
            };
        } else if let Some(ext) = config
            .initial_program
            .as_ref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
        {
            dcfg.program_suffix = format!(".{ext}");
        }
        return Some(Arc::new(DockerEvaluator::new(dcfg)));
    }
    build_python_bridge_from_config(config, opts)
}

fn build_python_bridge_from_config(
    config: &EvolutionConfig,
    opts: PairedBridgeOptions,
) -> Option<Arc<dyn EvalPipeline>> {
    let eval_file = config.evaluator_file.as_ref()?;
    if eval_file.extension().and_then(|e| e.to_str()) != Some("py") {
        return None;
    }
    let is_trusted = config.evaluator.sandbox_mode == SandboxMode::TrustedHost;
    let mut writable_dirs = vec![config.workspace_dir.clone()];
    writable_dirs.extend(config.evaluator.sandbox_writable_dirs.iter().cloned());
    let local_sandbox = SandboxProfile::restricted(writable_dirs)
        .with_unix_sockets(config.evaluator.allow_unix_sockets.iter().cloned());
    let eff_abba_repeats = opts
        .racing_defaults
        .map_or(config.evaluator.paired_abba_repeats, |r| {
            r.paired_abba_repeats
        });
    let eff_max_abba_pairs = opts
        .racing_defaults
        .map_or(config.metrology.max_abba_pairs, |r| r.max_abba_pairs);
    let abba_blocks = if config.evaluator.paired_interleaved_eval {
        eff_abba_repeats
    } else {
        0
    };
    let mut bridge = PythonBridgeEvaluator::new(
        eval_file,
        Duration::from_secs(config.evaluator.timeout_secs),
    )
    .with_cascade(
        config.evaluator.cascade_evaluation,
        config.evaluator.cascade_thresholds.clone(),
    )
    .with_feature_dimensions(config.database.feature_dimensions.clone())
    .with_parallel_evaluations(config.evaluator.parallel_evaluations)
    .with_memory_limit_mb(config.evaluator.memory_limit_mb)
    .with_max_processes(config.evaluator.max_processes)
    .with_evaluator_args(config.evaluator.evaluator_args.clone())
    .with_max_retries(config.evaluator.max_retries)
    .with_enable_artifacts(config.evaluator.enable_artifacts)
    .with_sandbox_mode_label(config.evaluator.sandbox_mode.as_str())
    .with_baseline_score(opts.baseline_score)
    .with_paired_baseline_dir(opts.paired_baseline_dir)
    .with_paired_abba_repeats(abba_blocks)
    .with_paired_baseline_entrypoint(opts.paired_baseline_entrypoint)
    .with_python_isolated_flags(if is_trusted {
        config.evaluator.python_isolated_flags.or(Some(false))
    } else {
        config.evaluator.python_isolated_flags
    });
    bridge = bridge
        .with_sequential_abba_config(
            eff_max_abba_pairs,
            config.metrology.hedged_eb_alpha,
            config.evaluator.min_paired_samples,
        )
        .with_tiered_racing(crate::eval::tiered_racing::TieredRacingConfig {
            max_abba_pairs: eff_max_abba_pairs,
            alpha: config.metrology.hedged_eb_alpha,
            futility_alpha: config.metrology.futility_alpha,
            deadline_reserve_ratio: config.metrology.abba_deadline_reserve_ratio,
            ..crate::eval::tiered_racing::TieredRacingConfig::default()
        })
        .with_cegis_cases_file(opts.cegis_cases_file)
        .with_required_e_threshold(opts.required_e_threshold)
        .with_isolation_config(&config.isolation);
    if !is_trusted {
        bridge = bridge.with_sandbox(local_sandbox);
    }
    if let Some(flag) = opts.cancel_flag {
        bridge = bridge.with_cancel_flag(flag);
    }
    if let Some(ref py) = config.evaluator.python_bin {
        bridge = bridge.with_python_bin(py.clone());
    }
    if let Some(ext) = config.file_suffix.as_deref() {
        bridge = bridge.with_suffix(if ext.starts_with('.') {
            ext.to_owned()
        } else {
            format!(".{ext}")
        });
    } else if let Some(ext) = config
        .initial_program
        .as_ref()
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
    {
        bridge = bridge.with_suffix(format!(".{ext}"));
    }
    Some(Arc::new(bridge))
}

pub(super) fn default_evaluator_from_config(
    config: &EvolutionConfig,
) -> Option<Arc<dyn EvalPipeline>> {
    let mut writable_dirs = vec![config.workspace_dir.clone()];
    writable_dirs.extend(config.evaluator.sandbox_writable_dirs.iter().cloned());
    let local_sandbox = SandboxProfile::restricted(writable_dirs)
        .with_unix_sockets(config.evaluator.allow_unix_sockets.iter().cloned());
    let makefun_sandbox = match config.evaluator.sandbox_mode {
        SandboxMode::TrustedHost => None,
        SandboxMode::Local | SandboxMode::Docker => Some(local_sandbox.clone()),
    };
    if let Some(ref manifest_path) = config.evaluator.makefun_manifest {
        let mut mf = MakefunConfig {
            python_bin: config
                .evaluator
                .python_bin
                .clone()
                .unwrap_or_else(|| MakefunConfig::default().python_bin),
            timeout: Duration::from_secs(config.evaluator.timeout_secs),
            warmup_runs: config.evaluator.warmup_runs,
            timing_repeats: config.evaluator.timing_repeats,
            max_memory_bytes: config
                .evaluator
                .memory_limit_mb
                .map(|mb| mb.saturating_mul(1024 * 1024)),
            max_processes: config.evaluator.max_processes,
            sandbox: makefun_sandbox,
            ..MakefunConfig::default()
        };
        if let Ok(raw) = fs::read_to_string(manifest_path)
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            if let Some(s) = v.get("entry_file").and_then(serde_json::Value::as_str) {
                mf.entry_file = PathBuf::from(s);
            }
            if let Some(s) = v.get("python_bin").and_then(serde_json::Value::as_str) {
                mf.python_bin = s.to_owned();
            }
            if let Some(arr) = v.get("sample_inputs").and_then(serde_json::Value::as_array) {
                mf.sample_inputs = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect();
            }
            if let Some(arr) = v.get("oracle_cmd").and_then(serde_json::Value::as_array) {
                let cmd: Vec<String> = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect();
                if !cmd.is_empty() {
                    mf.oracle_cmd = Some(cmd);
                }
            }
        }
        return Some(Arc::new(MakefunRunner::new(mf)));
    }
    match config.evaluator.sandbox_mode {
        SandboxMode::Docker => {
            let image = config
                .evaluator
                .docker_image
                .clone()
                .unwrap_or_else(|| "python:3.12-slim".to_owned());
            let is_py_eval = config.evaluator.command.is_none()
                && config
                    .evaluator_file
                    .as_ref()
                    .is_some_and(|f| f.extension().and_then(|e| e.to_str()) == Some("py"));
            let cmd = match (&config.evaluator.command, &config.evaluator_file) {
                (Some(c), _) => c.split_whitespace().map(str::to_owned).collect(),
                (None, Some(f)) => vec!["python3".to_owned(), f.to_string_lossy().into_owned()],
                (None, None) => return None,
            };
            let mut dcfg = DockerEvalConfig::new(image, cmd);
            dcfg.timeout = Duration::from_secs(config.evaluator.timeout_secs);
            dcfg.max_parallel = config.evaluator.parallel_evaluations.max(1);
            apply_docker_isolation_config(&mut dcfg, config);
            dcfg.platform = config.evaluator.docker_platform.clone();
            dcfg.extra_mounts = config.evaluator.docker_extra_mounts.clone();
            dcfg.env_vars = config.evaluator.docker_env.clone();
            dcfg.read_only_root = config.evaluator.docker_read_only;
            if is_py_eval && let Some(ref eval_file) = config.evaluator_file {
                dcfg.python_bridge = true;
                dcfg.evaluator_file = Some(eval_file.clone());
                dcfg.cascade = config.evaluator.cascade_evaluation;
                dcfg.cascade_thresholds = config.evaluator.cascade_thresholds.clone();
                dcfg.feature_dimensions = config.database.feature_dimensions.clone();
                dcfg.evaluator_args = config.evaluator.evaluator_args.clone();
                dcfg.enable_artifacts = config.evaluator.enable_artifacts;
                dcfg.max_abba_pairs = Some(config.metrology.max_abba_pairs);
                dcfg.hedged_eb_alpha = config.metrology.hedged_eb_alpha;
                dcfg.min_paired_samples = config.evaluator.min_paired_samples;
                if let Some(ref py) = config.evaluator.python_bin {
                    dcfg.python_bin = py.clone();
                }
                if let Some(ext) = config.file_suffix.as_deref() {
                    dcfg.program_suffix = if ext.starts_with('.') {
                        ext.to_owned()
                    } else {
                        format!(".{ext}")
                    };
                } else if let Some(ext) = config
                    .initial_program
                    .as_ref()
                    .and_then(|p| p.extension())
                    .and_then(|e| e.to_str())
                {
                    dcfg.program_suffix = format!(".{ext}");
                }
            }
            Some(Arc::new(DockerEvaluator::new(dcfg)))
        }
        SandboxMode::Local | SandboxMode::TrustedHost => {
            let is_trusted = config.evaluator.sandbox_mode == SandboxMode::TrustedHost;
            if let Some(bridge) = build_python_bridge_from_config(
                config,
                PairedBridgeOptions {
                    paired_baseline_dir: None,
                    paired_baseline_entrypoint: None,
                    baseline_score: None,
                    required_e_threshold: None,
                    cegis_cases_file: None,
                    cancel_flag: None,
                    racing_defaults: None,
                },
            ) {
                return Some(bridge);
            }
            if let Some(ref cmd_str) = config.evaluator.command {
                let mut parts = cmd_str.split_whitespace();
                if let Some(prog) = parts.next() {
                    let args: Vec<String> = parts.map(str::to_owned).collect();
                    let mut ev = JsonProtocolEvaluator::new(
                        prog,
                        args,
                        Duration::from_secs(config.evaluator.timeout_secs),
                        config.evaluator.parallel_evaluations.max(1),
                    );
                    if !is_trusted {
                        ev = ev.with_sandbox(local_sandbox);
                    }
                    if let Some(mb) = config.evaluator.memory_limit_mb {
                        ev = ev.with_memory_limit(mb.saturating_mul(1024 * 1024));
                    }
                    ev = ev.with_max_processes(config.evaluator.max_processes);
                    return Some(Arc::new(ev));
                }
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_docker_isolation_config_wires_limits_and_honors_overrides() {
        let mut cfg = EvolutionConfig::default();
        cfg.isolation.docker_cpus = 2.5;
        cfg.isolation.docker_memory_mb = 1024;
        cfg.isolation.docker_pids_limit = 64;
        cfg.isolation.cpuset_cpus = Some("0-1".to_owned());

        let mut dcfg = DockerEvalConfig::new("python:3.12-slim", vec!["python3".into()]);
        apply_docker_isolation_config(&mut dcfg, &cfg);
        assert!((dcfg.cpus - 2.5).abs() < 1e-12);
        assert_eq!(dcfg.memory_mb, 1024);
        assert_eq!(dcfg.pids_limit, Some(64));
        assert_eq!(dcfg.cpuset_cpus.as_deref(), Some("0-1"));

        cfg.evaluator.memory_limit_mb = Some(2048);
        cfg.evaluator.max_processes = Some(32);
        apply_docker_isolation_config(&mut dcfg, &cfg);
        assert_eq!(dcfg.memory_mb, 2048);
        assert_eq!(dcfg.pids_limit, Some(32));
    }
}
