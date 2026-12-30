//! Backend implementations for the 5 breakthrough synthesis and verified export MCP tools:
//! `evolve_portfolio_dispatch`, `evolve_adversarial_cegis`, `evolve_extract_primitives`,
//! `evolve_eqsat_optimize`, and `evolve_export_champion`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use evolve_core::cegis::{
    CegisVerdict, CommandTarget, CounterexampleEntry, CounterexampleShrinker, DualOracleVerifier,
    OracleConfig, ShrinkerConfig,
};
use evolve_core::eqsat::{CandidateRewriteRule, EqSatConfig, EqSatOptimizer};
use evolve_core::eval::{ProcessSpec, run_timed_process_blocking};
use evolve_core::governor::{
    ExportChampionRequest, collect_instance_costs, extract_instance_features,
};
use evolve_core::model::Program;
use evolve_core::portfolio::{
    DispatchTargetLang, DispatcherConfig, DispatcherSynthesizer, InstanceObservation,
    PortfolioMember, ResidualCartAnalyzer, costs_from_task_scores,
};
use evolve_core::reformulate::{CandidateSource, SourceLang};
use evolve_core::storage::WriteAccessCategory;
use evolve_core::storage::sqlite::CandidateQuery;
use uuid::Uuid;

use super::{EngineMcpBackend, ManagedRun, round_dp};
use crate::backend::BackendError;
use crate::types::*;

struct TempStageGuard(PathBuf);
impl Drop for TempStageGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(path = %self.0.display(), error = %err, "failed removing CEGIS temp dir");
        }
    }
}

struct StagedCommand {
    target: CommandTarget,
    _guard: Option<TempStageGuard>,
}

const MAKEFUN_STDIN_WRAPPER: &str = r#"
import os, subprocess, sys, tempfile
script = sys.argv[1]
data = sys.stdin.buffer.read()
with tempfile.TemporaryDirectory() as td:
    in_d = os.path.join(td, "in")
    out_d = os.path.join(td, "out")
    os.makedirs(in_d, exist_ok=True)
    os.makedirs(out_d, exist_ok=True)
    with open(os.path.join(in_d, "case_0.in"), "wb") as f:
        f.write(data)
    env = os.environ.copy()
    env["MAKEFUN_INPUT_DIR"] = in_d
    env["MAKEFUN_OUTPUT_DIR"] = out_d
    proc = subprocess.run([sys.executable, script], env=env, cwd=os.path.dirname(os.path.abspath(script)) or None)
    if proc.returncode != 0:
        sys.exit(proc.returncode)
    outs = sorted(f for f in os.listdir(out_d) if os.path.isfile(os.path.join(out_d, f)))
    if outs:
        with open(os.path.join(out_d, outs[0]), "rb") as f:
            sys.stdout.buffer.write(f.read())
"#;

fn stage_program_script(
    program: &Program,
    py_bin: &str,
    makefun_mode: bool,
    extra_env: &[(String, String)],
    label: &str,
) -> Result<StagedCommand, BackendError> {
    let dir =
        std::env::temp_dir().join(format!("evolve-cegis-{label}-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir)
        .map_err(|e| BackendError::Internal(format!("failed creating CEGIS stage dir: {e}")))?;
    let entry_rel = if !program.candidate_files.is_empty() {
        for (rel, content) in &program.candidate_files {
            let safe = sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?;
            let dest = dir.join(&safe);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| BackendError::Internal(format!("failed creating subdir: {e}")))?;
            }
            fs::write(&dest, content)
                .map_err(|e| BackendError::Internal(format!("failed writing {safe}: {e}")))?;
        }
        program
            .entrypoint_path
            .clone()
            .filter(|ep| program.candidate_files.contains_key(ep))
            .or_else(|| program.candidate_files.keys().next().cloned())
            .ok_or_else(|| BackendError::InvalidInput("candidate has no files".to_owned()))?
    } else {
        let ep = program
            .entrypoint_path
            .clone()
            .unwrap_or_else(|| "candidate.py".to_owned());
        let safe = sanitize_relative_path(&ep).map_err(BackendError::InvalidInput)?;
        let dest = dir.join(&safe);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| BackendError::Internal(format!("failed creating subdir: {e}")))?;
        }
        fs::write(&dest, &program.code)
            .map_err(|e| BackendError::Internal(format!("failed writing {safe}: {e}")))?;
        safe
    };
    let abs = dir.join(&entry_rel);
    let source = fs::read_to_string(&abs).unwrap_or_default();
    let target = build_python_command(py_bin, &abs, &dir, &source, makefun_mode, extra_env);
    Ok(StagedCommand {
        target,
        _guard: Some(TempStageGuard(dir)),
    })
}

fn build_python_command(
    py_bin: &str,
    script: &Path,
    cwd: &Path,
    source: &str,
    requested_makefun: bool,
    extra_env: &[(String, String)],
) -> CommandTarget {
    let use_makefun = requested_makefun
        || source.contains("MAKEFUN_INPUT_DIR")
        || source.contains("MAKEFUN_OUTPUT_DIR");
    let args = if use_makefun {
        vec![
            "-c".to_owned(),
            MAKEFUN_STDIN_WRAPPER.to_owned(),
            script.to_string_lossy().into_owned(),
        ]
    } else {
        vec![script.to_string_lossy().into_owned()]
    };
    let mut target = CommandTarget::new(py_bin, args);
    target.cwd = Some(cwd.to_path_buf());
    target.env = extra_env.to_vec();
    target
}

fn is_auxiliary_py_script(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "build_datasets",
        "evaluator",
        "eval_",
        "verify_",
        "gen_",
        "test_",
        "seed_baseline",
        "bench",
    ]
    .iter()
    .any(|prefix| lower.starts_with(prefix))
}

fn find_default_py(run: &ManagedRun, dir: &Path) -> Result<PathBuf, BackendError> {
    for raw in &run.base_config.candidate_paths {
        let p = Path::new(raw);
        let rel = p
            .strip_prefix(&run.workspace_dir)
            .unwrap_or(p)
            .to_string_lossy();
        let trimmed = rel.trim_start_matches("./");
        if !trimmed.is_empty() {
            let candidate = dir.join(trimmed);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    if let Some(ref init_prog) = run.base_config.initial_program {
        let rel = init_prog
            .strip_prefix(&run.workspace_dir)
            .ok()
            .or_else(|| init_prog.file_name().map(Path::new));
        if let Some(r) = rel {
            let candidate = dir.join(r);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    for name in [
        "solver.py",
        "solve.py",
        "solution.py",
        "main.py",
        "program.py",
        "entry/main.py",
    ] {
        let p = dir.join(name);
        if p.is_file() {
            return Ok(p);
        }
    }
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| BackendError::InvalidInput(format!("failed reading {}: {e}", dir.display())))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("py"))
        .collect();
    found.sort();
    found
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_none_or(|name| !is_auxiliary_py_script(name))
        })
        .cloned()
        .or_else(|| found.into_iter().next())
        .ok_or_else(|| {
            BackendError::InvalidInput(format!("no Python script found in {}", dir.display()))
        })
}

struct CegisCommandRequest<'a> {
    candidate_id: Option<&'a str>,
    branch_index: Option<usize>,
    target_path: Option<&'a str>,
    py_bin: &'a str,
    makefun_mode: bool,
    extra_env: &'a [(String, String)],
    label: &'a str,
}

async fn resolve_cegis_command(
    run: &ManagedRun,
    req: CegisCommandRequest<'_>,
) -> Result<StagedCommand, BackendError> {
    let CegisCommandRequest {
        candidate_id,
        branch_index,
        target_path,
        py_bin,
        makefun_mode,
        extra_env,
        label,
    } = req;
    if let Some(cid_raw) = candidate_id {
        let cid = EngineMcpBackend::parse_cid(cid_raw)?;
        let prog = run.handle.inspect_program(cid).await?.ok_or_else(|| {
            BackendError::NotFound(format!("{label} candidate {cid_raw} not found"))
        })?;
        return stage_program_script(&prog, py_bin, makefun_mode, extra_env, label);
    }
    if let Some(bidx) = branch_index {
        let grid = run.handle.branch_grid_state().await;
        let slot = grid.get(bidx).ok_or_else(|| {
            BackendError::InvalidInput(format!("branch_index {bidx} not initialized"))
        })?;
        let wt = slot
            .worktree_path
            .clone()
            .ok_or_else(|| BackendError::InvalidInput(format!("branch {bidx} has no worktree")))?;
        let script = match target_path {
            Some(rel) => wt.join(sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?),
            None => find_default_py(run, &wt)?,
        };
        if !script.is_file() {
            return Err(BackendError::InvalidInput(format!(
                "{label} script missing in branch {bidx}: {}",
                script.display()
            )));
        }
        let source = fs::read_to_string(&script).unwrap_or_default();
        return Ok(StagedCommand {
            target: build_python_command(py_bin, &script, &wt, &source, makefun_mode, extra_env),
            _guard: None,
        });
    }
    let raw = target_path.ok_or_else(|| {
        BackendError::InvalidInput(format!(
            "CEGIS {label} requires {label}_candidate_id, branch_index, or {label}_path"
        ))
    })?;
    if raw.contains('\0') {
        return Err(BackendError::InvalidInput(format!(
            "NUL byte rejected in {label}_path"
        )));
    }
    let p = PathBuf::from(raw);
    let (script, script_cwd) = if p.is_absolute() {
        let cwd = p
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| run.workspace_dir.clone());
        (p, cwd)
    } else {
        let rel = sanitize_relative_path(raw).map_err(BackendError::InvalidInput)?;
        (run.workspace_dir.join(&rel), run.workspace_dir.clone())
    };
    if !script.is_file() {
        return Err(BackendError::InvalidInput(format!(
            "{label}_path not found: {}",
            script.display()
        )));
    }
    let source = fs::read_to_string(&script).unwrap_or_default();
    Ok(StagedCommand {
        target: build_python_command(
            py_bin,
            &script,
            &script_cwd,
            &source,
            makefun_mode,
            extra_env,
        ),
        _guard: None,
    })
}

fn cegis_verdict_detail(verdict: &CegisVerdict) -> String {
    match verdict {
        CegisVerdict::Verified => "all inputs verified within anytime cap".to_owned(),
        CegisVerdict::WrongOutput {
            expected_sha256,
            actual_sha256,
        } => format!(
            "stdout mismatch (expected {}.., actual {}..)",
            &expected_sha256[..expected_sha256.len().min(12)],
            &actual_sha256[..actual_sha256.len().min(12)]
        ),
        CegisVerdict::CertificateRejected { exit_code, reason } => {
            format!("certificate rejected (exit={exit_code:?}): {reason}")
        }
        CegisVerdict::Crash {
            exit_code,
            signal,
            stderr_excerpt,
        } => format!(
            "crash (exit={exit_code:?}, signal={signal:?}): {}",
            compact_excerpt(stderr_excerpt, 160)
        ),
        CegisVerdict::TimeoutBlowup {
            elapsed_ms,
            timeout_cap_ms,
        } => format!("timeout blowup ({elapsed_ms}ms > cap {timeout_cap_ms}ms)"),
        CegisVerdict::SeedFailed { exit_code, reason } => {
            format!("seed failed (exit={exit_code:?}): {reason}")
        }
    }
}

impl EngineMcpBackend {
    pub(super) async fn portfolio_dispatch_impl(
        &self,
        params: PortfolioDispatchParams,
    ) -> Result<PortfolioDispatchOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let mut portfolio = if params.include_archive_members {
            run.handle.portfolio_snapshot().await
        } else {
            evolve_core::portfolio::HydraPortfolio::with_config(
                evolve_core::portfolio::HydraConfig {
                    max_size: evolve_core::portfolio::MAX_PORTFOLIO_SIZE,
                    min_vbs_gain_ratio: 0.0,
                    min_instances: 1,
                    baseline_costs_ms: std::collections::BTreeMap::new(),
                },
            )
        };
        let mut instance_features = params.instance_features.clone();

        if params.include_archive_members {
            let candidates = run
                .handle
                .search_archive(CandidateQuery {
                    limit: 64,
                    ..Default::default()
                })
                .await?;
            for prog in &candidates {
                if let Some(ref rep) = prog.eval_report {
                    for (inst, fmap) in extract_instance_features(rep) {
                        instance_features.entry(inst).or_insert(fmap);
                    }
                    if prog.is_accepted()
                        && let Some(costs) = collect_instance_costs(rep)
                    {
                        let label = prog
                            .paradigm
                            .clone()
                            .unwrap_or_else(|| format!("cand_{}", prog.iteration_found));
                        let member = PortfolioMember::new(prog.id.to_string(), label, costs);
                        let _outcome = portfolio.try_admit(member);
                    }
                }
            }
        }

        let mut resolved_members: Vec<(String, String, std::collections::BTreeMap<String, f64>)> =
            Vec::new();
        for m in params.members {
            let costs = if !m.per_instance_cost_ms.is_empty() {
                m.per_instance_cost_ms
            } else if !m.per_task_scores.is_empty() {
                costs_from_task_scores(&m.per_task_scores, 1_000.0)
            } else {
                continue;
            };
            let label = m.label.unwrap_or_else(|| m.candidate_id.clone());
            resolved_members.push((m.candidate_id, label, costs));
        }

        // Seed an order-invariant worst-case reference envelope for isolated multi-member calls
        // so the first admitted specialist receives its true symmetric Shapley attribution.
        if portfolio.baseline_costs_ms().is_empty() && resolved_members.len() >= 2 {
            let mut baseline_env: std::collections::BTreeMap<String, f64> =
                std::collections::BTreeMap::new();
            for (_, _, costs) in &resolved_members {
                for (inst, &cost) in costs {
                    if cost.is_finite() && cost > 0.0 {
                        baseline_env
                            .entry(inst.clone())
                            .and_modify(|prev| *prev = prev.max(cost))
                            .or_insert(cost);
                    }
                }
            }
            if !baseline_env.is_empty() {
                portfolio = evolve_core::portfolio::HydraPortfolio::with_config(
                    evolve_core::portfolio::HydraConfig {
                        max_size: evolve_core::portfolio::MAX_PORTFOLIO_SIZE,
                        min_vbs_gain_ratio: 0.0,
                        min_instances: 1,
                        baseline_costs_ms: baseline_env,
                    },
                );
            }
        }

        for (candidate_id, label, costs) in resolved_members {
            let member = PortfolioMember::new(candidate_id, label, costs);
            let _outcome = portfolio.admit_explicit(member);
        }

        if portfolio.is_empty() {
            return Err(BackendError::InvalidInput(
                "portfolio has no specialists with per-instance costs or per-task scores"
                    .to_owned(),
            ));
        }

        let eval = portfolio.evaluate();
        let obs: Vec<InstanceObservation> = eval
            .per_instance_vbs_ms
            .iter()
            .map(|(inst, &cost)| InstanceObservation {
                instance_id: inst.clone(),
                features: instance_features.get(inst).cloned().unwrap_or_default(),
                residual_time_share: eval
                    .per_instance_residual_share
                    .get(inst)
                    .copied()
                    .unwrap_or(0.0),
                cost_ms: cost,
            })
            .collect();
        let top_residual_cluster = ResidualCartAnalyzer::new()
            .analyze(&obs)
            .into_iter()
            .next()
            .map(|c| ResidualClusterSummary {
                predicate: c.predicate,
                residual_time_share_pct: round_dp(c.residual_time_share_pct, 1),
                mean_cost_ms: round_dp(c.mean_cost_ms, 2),
                instance_count: c.instance_count,
            });

        let auto_lambda =
            if eval.single_best_total_cost_ms.is_finite() && eval.single_best_total_cost_ms > 0.0 {
                (eval.single_best_total_cost_ms * 0.005).clamp(1e-4, 1.0)
            } else {
                1.0
            };
        let synth = DispatcherSynthesizer::new(DispatcherConfig {
            max_depth: params.max_depth.unwrap_or(3),
            lambda_leaf: params.lambda_leaf.unwrap_or(auto_lambda),
            feature_cost_ms: params.feature_cost_ms,
            min_leaf_support_override: params.min_leaf_support,
        });
        let dispatched = synth.synthesize(
            portfolio.members(),
            &instance_features,
            params.target_lang.into_core(),
        )?;

        let emitted_path = if let Some(bidx) = params.emit_to_branch {
            let grid = run.handle.branch_grid_state().await;
            let wt = grid
                .get(bidx)
                .and_then(|s| s.worktree_path.clone())
                .ok_or_else(|| {
                    BackendError::InvalidInput(format!(
                        "branch {bidx} has no materialized worktree"
                    ))
                })?;
            let default_name = match params.target_lang.into_core() {
                DispatchTargetLang::Python => "dispatcher.py",
                DispatchTargetLang::Rust => "dispatcher.rs",
            };
            let rel =
                sanitize_relative_path(params.emit_filename.as_deref().unwrap_or(default_name))
                    .map_err(BackendError::InvalidInput)?;
            let dest = wt.join(&rel);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| BackendError::Internal(format!("failed creating dir: {e}")))?;
            }
            fs::write(&dest, &dispatched.emitted_code)
                .map_err(|e| BackendError::Internal(format!("failed writing dispatcher: {e}")))?;
            Some(dest.to_string_lossy().into_owned())
        } else {
            None
        };

        let persisted =
            if params.include_archive_members || run.handle.portfolio_snapshot().await.is_empty() {
                run.handle
                    .persist_portfolio_state(portfolio.clone())
                    .await?;
                true
            } else {
                false
            };

        Ok(PortfolioDispatchOutput {
            run_id: params.run_id,
            member_count: portfolio.len(),
            vbs_total_cost_ms: round_dp(eval.vbs_total_cost_ms, 3),
            single_best_member_id: eval.single_best_member_id,
            single_best_total_cost_ms: round_dp(eval.single_best_total_cost_ms, 3),
            vbs_gap_ms: round_dp(eval.vbs_gap_ms, 3),
            vbs_gap_ratio: round_dp(eval.vbs_gap_ratio, 4),
            submodular_utility: round_dp(eval.submodular_utility, 4),
            shapley_values: eval
                .shapley_values
                .into_iter()
                .map(|(k, v)| (k, round_dp(v, 4)))
                .collect(),
            top_residual_cluster,
            used_features: dispatched.used_features,
            training_dispatched_cost_ms: round_dp(dispatched.training_dispatched_cost_ms, 3),
            cv_folds: dispatched.cv_folds,
            cv_dispatched_cost_ms: round_dp(dispatched.cv_dispatched_cost_ms, 3),
            passes_anti_overfit_cv: dispatched.passes_anti_overfit_cv,
            target_lang: params.target_lang,
            emitted_path,
            emitted_code: dispatched.emitted_code,
            persisted,
        })
    }

    pub(super) async fn adversarial_cegis_impl(
        &self,
        params: AdversarialCegisParams,
    ) -> Result<AdversarialCegisOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        Self::ensure_not_strict_external(&run, "evolve_adversarial_cegis").await?;
        let py_bin = params.python_bin.unwrap_or_else(|| run.python_bin.clone());
        let makefun_mode = params.io_protocol == Some(ProbeIoProtocolArg::MakefunDir);
        let extra_env: Vec<(String, String)> = params.env.into_iter().collect();

        let cand_cmd = resolve_cegis_command(
            &run,
            CegisCommandRequest {
                candidate_id: params.candidate_id.as_deref(),
                branch_index: params.branch_index,
                target_path: params.target_path.as_deref(),
                py_bin: &py_bin,
                makefun_mode,
                extra_env: &extra_env,
                label: "target",
            },
        )
        .await?;

        let seed_cid_fallback = if params.seed_candidate_id.is_none() && params.seed_path.is_none()
        {
            let mut progs = run
                .handle
                .search_archive(CandidateQuery {
                    limit: 64,
                    ..Default::default()
                })
                .await?;
            progs.sort_by_key(|p| (p.iteration_found, p.created_at));
            progs.first().map(|p| p.id.to_string())
        } else {
            None
        };
        let seed_cmd = resolve_cegis_command(
            &run,
            CegisCommandRequest {
                candidate_id: params
                    .seed_candidate_id
                    .as_deref()
                    .or(seed_cid_fallback.as_deref()),
                branch_index: None,
                target_path: params.seed_path.as_deref(),
                py_bin: &py_bin,
                makefun_mode,
                extra_env: &extra_env,
                label: "seed",
            },
        )
        .await?;

        let mut test_inputs: Vec<Vec<u8>> =
            params.inputs.into_iter().map(String::into_bytes).collect();
        for raw_file in params.input_files {
            let p = PathBuf::from(&raw_file);
            let abs = if p.is_absolute() {
                p
            } else {
                run.workspace_dir.join(&p)
            };
            let bytes = fs::read(&abs).map_err(|e| {
                BackendError::InvalidInput(format!(
                    "failed reading CEGIS input file {}: {e}",
                    abs.display()
                ))
            })?;
            test_inputs.push(bytes);
        }
        if let Some(ref gen_raw) = params.generator_path {
            let gp = PathBuf::from(gen_raw);
            let gen_abs = if gp.is_absolute() {
                gp
            } else {
                run.workspace_dir.join(&gp)
            };
            if !gen_abs.is_file() {
                return Err(BackendError::InvalidInput(format!(
                    "generator_path not found: {}",
                    gen_abs.display()
                )));
            }
            let mut gargs = vec![gen_abs.to_string_lossy().into_owned()];
            gargs.extend(params.generator_args);
            let mut gspec = ProcessSpec::new(py_bin.clone(), gargs);
            gspec.cwd = Some(run.workspace_dir.clone());
            gspec.timeout = Duration::from_secs(params.hard_timeout_secs.clamp(1, 30));
            let gen_out = tokio::task::spawn_blocking(move || run_timed_process_blocking(&gspec))
                .await
                .map_err(|e| BackendError::Internal(format!("generator join error: {e}")))??;
            if !gen_out.succeeded() {
                return Err(BackendError::InvalidInput(format!(
                    "CEGIS generator exited non-zero (exit={:?}): {}",
                    gen_out.exit_code,
                    compact_excerpt(&String::from_utf8_lossy(&gen_out.stderr), 200)
                )));
            }
            if !gen_out.stdout.is_empty() {
                let raw_text = String::from_utf8_lossy(&gen_out.stdout);
                let trimmed = raw_text.trim();
                if trimmed.starts_with('[')
                    && let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed)
                    && !arr.is_empty()
                {
                    for item in arr {
                        if !item.is_empty() {
                            test_inputs.push(item.into_bytes());
                        }
                    }
                } else if raw_text.contains("\n---CEGIS-CASE---\n") {
                    for chunk in raw_text.split("\n---CEGIS-CASE---\n") {
                        if !chunk.trim().is_empty() {
                            test_inputs.push(chunk.as_bytes().to_vec());
                        }
                    }
                } else {
                    test_inputs.push(gen_out.stdout);
                }
            }
        }
        if test_inputs.is_empty() {
            return Err(BackendError::InvalidInput(
                "evolve_adversarial_cegis requires inputs, input_files, or a non-empty generator_path output"
                    .to_owned(),
            ));
        }

        let oracle_cfg = OracleConfig {
            hard_timeout: Duration::from_secs(params.hard_timeout_secs.clamp(1, 60)),
            anytime_mult: params.anytime_mult.max(1.0),
            ..OracleConfig::default()
        };
        let shrink_cfg = ShrinkerConfig {
            max_oracle_evals: params.max_shrink_evals.clamp(1, 512),
            preserve_exact_failure_kind: params.preserve_exact_failure_kind,
        };
        let seed_target = seed_cmd.target.clone();
        let cand_target = cand_cmd.target.clone();

        let (verified_count, counterexample_count, peak_regret, first_verdict, shrunk_opt) =
            tokio::task::spawn_blocking(
                move || -> Result<(usize, usize, f64, CegisVerdict, Option<CounterexampleEntry>), BackendError> {
                    let verifier = DualOracleVerifier::new(oracle_cfg);
                    let shrinker = CounterexampleShrinker::new(shrink_cfg);
                    let mut verified = 0usize;
                    let mut failures = 0usize;
                    let mut peak = 0.0f64;
                    let mut worst_input: Option<Vec<u8>> = None;
                    let mut first_verdict = CegisVerdict::Verified;

                    for inp in &test_inputs {
                        let rep = verifier.verify(&seed_target, &cand_target, inp)?;
                        if rep.complexity_regret.is_finite() && rep.complexity_regret > peak {
                            peak = rep.complexity_regret;
                        }
                        if rep.is_verified() {
                            verified += 1;
                        } else if rep.is_counterexample() {
                            failures += 1;
                            if worst_input.is_none() {
                                first_verdict = rep.verdict.clone();
                                worst_input = Some(inp.clone());
                            }
                        } else if failures == 0 {
                            first_verdict = rep.verdict.clone();
                        }
                    }
                    let shrunk = match worst_input {
                        Some(inp) => shrinker.shrink(&verifier, &seed_target, &cand_target, &inp)?,
                        None => None,
                    };
                    Ok((verified, failures, peak, first_verdict, shrunk))
                },
            )
            .await
            .map_err(|e| BackendError::Internal(format!("cegis join error: {e}")))??;

        let mut persisted_count = 0usize;
        let shrunk_dto = if let Some(entry) = shrunk_opt {
            let dto = CegisCounterexampleDto {
                input_sha256: entry.input_sha256.clone(),
                input_preview: compact_excerpt(&entry.input_utf8_lossy(), 200),
                verdict_kind: entry.verdict_kind.clone(),
                complexity_regret: round_dp(entry.complexity_regret, 3),
                original_len: entry.original_len,
                shrunk_len: entry.shrunk_len,
            };
            persisted_count = run.handle.persist_counterexamples(vec![entry]).await?;
            Some(dto)
        } else {
            None
        };
        let archive_size = run.handle.counterexample_archive().await.len();

        Ok(AdversarialCegisOutput {
            run_id: params.run_id,
            inputs_tested: verified_count + counterexample_count,
            verified_count,
            counterexample_count,
            verdict_kind: first_verdict.kind().to_owned(),
            verdict_detail: cegis_verdict_detail(&first_verdict),
            peak_complexity_regret: round_dp(peak_regret, 3),
            shrunk_counterexample: shrunk_dto,
            archive_size,
            persisted_count,
        })
    }

    pub(super) async fn extract_primitives_impl(
        &self,
        params: ExtractPrimitivesParams,
    ) -> Result<ExtractPrimitivesOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let extra: Vec<CandidateSource> = params
            .extra_candidates
            .into_iter()
            .map(|c| CandidateSource {
                candidate_id: c.candidate_id,
                score: c.score,
                code: c.code,
                language: c.language.into_core(),
            })
            .collect();
        let bundle = run
            .handle
            .extract_primitives_and_morphisms(extra, params.problem_keywords, params.max_body_size)
            .await?;
        let max_prims = params.max_primitives.clamp(1, 64);
        let max_bps = params.max_blueprints.clamp(1, 8);
        let evaluator_digest = bundle.evaluator_digest.map(|d| EvaluatorDigestSummary {
            detected_kind: d.detected_kind.as_str().to_owned(),
            cascade_stages: d.cascade_stages,
            banned_patterns: d.banned_patterns,
            summary: d.summary,
        });
        let ranked_blueprints = bundle
            .ranked_blueprints
            .into_iter()
            .take(max_bps)
            .map(|rb| MorphismRecommendationSummary {
                kind: rb.blueprint.kind.as_str().to_owned(),
                direction_id: rb.blueprint.direction_id,
                title: rb.blueprint.title,
                score: round_dp(rb.score, 2),
                matched_triggers: rb.matched_triggers,
            })
            .collect();
        let extracted_primitives: Vec<ExtractedPrimitiveDto> = bundle
            .extracted_primitives
            .into_iter()
            .take(max_prims)
            .map(|p| ExtractedPrimitiveDto {
                id: p.id,
                name: p.name,
                language: match p.language {
                    SourceLang::Python => "python".to_owned(),
                    SourceLang::Rust => "rust".to_owned(),
                },
                arity: p.arity,
                body_sexpr: p.body_sexpr,
                occurrence_count: p.occurrence_count,
                mdl_utility: p.mdl_utility,
                verified: p.verified,
            })
            .collect();
        let persisted = bundle.total_primitives > 0;
        let diagnostics = Some(PrimitiveExtractionStatsDto {
            helpers_seen: bundle.diagnostics.helpers_seen,
            helpers_kept: bundle.diagnostics.helpers_kept,
            rejected_impure: bundle.diagnostics.rejected_impure,
            rejected_too_long: bundle.diagnostics.rejected_too_long,
            rejected_parse: bundle.diagnostics.rejected_parse,
            rejected_size_bounds: bundle.diagnostics.rejected_size_bounds,
            verified_count: bundle.diagnostics.verified_count,
            verification_rejected: bundle.diagnostics.verification_rejected,
        });
        Ok(ExtractPrimitivesOutput {
            run_id: params.run_id,
            evaluator_digest,
            ranked_blueprints,
            extracted_primitives,
            total_primitives: bundle.total_primitives,
            candidates_scanned: bundle.candidates_scanned,
            sibling_tabu: bundle.sibling_tabu,
            diagnostics,
            persisted,
        })
    }

    pub(super) async fn eqsat_optimize_impl(
        &self,
        params: EqSatOptimizeParams,
    ) -> Result<EqSatOptimizeOutput, BackendError> {
        Self::reject_ser(&params)?;
        let positive_vars: BTreeSet<String> = params.positive_vars.into_iter().collect();
        let mut cfg = EqSatConfig {
            target: params.target.into_core(),
            non_negative_inputs: params.non_negative_inputs,
            positive_vars,
            ..EqSatConfig::default()
        };
        if let Some(n) = params.node_limit {
            cfg.node_limit = n;
        }
        if let Some(i) = params.iter_limit {
            cfg.iter_limit = i;
        }
        if let Some(ms) = params.time_limit_ms {
            cfg.time_limit_ms = ms;
        }
        let custom_rules: Vec<CandidateRewriteRule> = params
            .custom_rules
            .into_iter()
            .map(|r| CandidateRewriteRule {
                name: r.name,
                lhs: r.lhs,
                rhs: r.rhs,
                require_positive: r.require_positive,
            })
            .collect();
        let optimizer = EqSatOptimizer::new(cfg);
        let report = optimizer.optimize_with_rules(&params.expr, &custom_rules)?;
        Ok(EqSatOptimizeOutput {
            run_id: params.run_id,
            target: params.target,
            input_sexpr: report.input_sexpr,
            optimized_sexpr: report.optimized_sexpr,
            python_code: report.python_code,
            python_cse_code: report.python_cse_code,
            rust_code: report.rust_code,
            input_cost: round_dp(report.input_cost, 3),
            optimized_cost: round_dp(report.optimized_cost, 3),
            cost_delta: round_dp(report.cost_delta, 3),
            iterations: report.iterations,
            egraph_nodes: report.egraph_nodes,
            egraph_classes: report.egraph_classes,
            stop_reason: report.stop_reason,
            accepted_custom_rules: report.accepted_custom_rules,
            rejected_custom_rules: report
                .rejected_custom_rules
                .into_iter()
                .map(|f| RuleFalsificationDto {
                    rule_name: f.rule_name,
                    bindings: f.bindings,
                    lhs_val: f.lhs_val.map(|v| v.to_string()),
                    rhs_val: f.rhs_val.map(|v| v.to_string()),
                    reason: f.reason,
                })
                .collect(),
        })
    }

    pub(super) async fn export_champion_impl(
        &self,
        params: ExportChampionParams,
    ) -> Result<ExportChampionOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::FactReconciliation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        let export_kind = params.export_kind.unwrap_or_default().into_core();
        let candidate_id = params
            .candidate_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let out = run
            .handle
            .export_champion(ExportChampionRequest {
                target_dir: params.target_dir.map(PathBuf::from),
                clean_unlisted_modules: params.clean_unlisted_modules,
                clean_extensions: params.clean_extensions,
                preserve_files: params.preserve_files,
                export_kind,
                candidate_id,
                external_artifact_dir: params.external_artifact_dir.map(PathBuf::from),
                required_runtime_files: params.required_runtime_files,
                require_isolated_target_dir: params.require_isolated_target_dir,
            })
            .await?;
        Ok(ExportChampionOutput {
            run_id: params.run_id,
            candidate_id: out.candidate_id.to_string(),
            target_dir: out.target_dir.to_string_lossy().into_owned(),
            files: out
                .files
                .into_iter()
                .map(|f| ExportChampionFileDto {
                    relative_path: f.relative_path,
                    bytes: f.bytes,
                    sha256: f.sha256,
                })
                .collect(),
            removed_files: out.removed_files,
            manifest_sha256: out.manifest_sha256,
            export_kind: Some(format!("{:?}", out.export_kind).to_ascii_lowercase()),
            deployment_verified: Some(out.deployment_verified),
            export_receipt_id: out.export_receipt_id,
            receipt_status: out.receipt_status,
        })
    }
}
