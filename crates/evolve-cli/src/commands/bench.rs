//! `evolve bench`: process-group isolated `wait4` net-CPU benchmark, Docker evaluation,
//! `make.fun` manifest runner, compliance verification, oracle check, and A/B statistics.

use super::{SandboxArg, print_json};
use anyhow::{Context, Result};
use chrono::Utc;
use clap::Args;
use evolve_core::eval::{
    DecomposeReport, decompose_python_script,
    docker::{DockerEvalConfig, DockerEvaluator},
    gates::{MannWhitneyResult, WelchResult, mann_whitney_u, welch_ttest},
    makefun::{MakefunConfig, MakefunRunner, compute_sample_stats, verify_compliance},
    sandbox::SandboxProfile,
    timing::{ProcessSpec, measure_null_entry_us, run_timed_process_blocking},
};
use evolve_core::{
    CandidateId, EvalPipeline, EvalReport, EvalTier, GitOid, IslandId, Proposal, SampleStats,
    SandboxHandle, VariationOpKind,
};
use serde::Serialize;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

/// Arguments for `evolve bench`.
#[derive(Debug, Args)]
pub struct BenchArgs {
    /// Candidate script/binary path (or repo directory with `--makefun-manifest` / `--verify-compliance`).
    #[arg(long)]
    pub entry: PathBuf,
    /// Optional second version to compare against `--entry` (A/B statistical comparison).
    #[arg(long)]
    pub compare: Option<PathBuf>,
    /// Optional input file piped to stdin.
    #[arg(long)]
    pub input: Option<PathBuf>,
    /// Interpreter executable (auto-detected from extension when omitted).
    #[arg(long)]
    pub interpreter: Option<String>,
    /// Warmup runs discarded before timing.
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,
    /// Measured timing repetitions.
    #[arg(long, default_value_t = 5)]
    pub repeats: usize,
    /// Number of null-entry calibration runs subtracted for net CPU microseconds.
    #[arg(long, default_value_t = 3)]
    pub null_repeats: usize,
    /// Per-execution timeout in seconds.
    #[arg(long, default_value_t = 30)]
    pub timeout_secs: u64,
    /// Optional exact-oracle command verifying candidate output (`EVOLVE_OUTPUT_PATH` env var).
    #[arg(long)]
    pub oracle: Option<String>,
    /// Significance level alpha for Welch's t-test and Mann-Whitney U.
    #[arg(long, default_value_t = 0.05)]
    pub alpha: f64,
    /// Sandbox backend (`local` uses `SandboxProfile::restricted`, `docker` dispatches `DockerEvaluator`).
    #[arg(long, value_enum, default_value_t = SandboxArg::Local)]
    pub sandbox: SandboxArg,
    /// Docker image used with `--sandbox docker` (defaults to `python:3.12-slim`).
    #[arg(long)]
    pub docker_image: Option<String>,
    /// Path to a `make.fun` JSON manifest executed via `MakefunRunner::benchmark_dir`.
    #[arg(long)]
    pub makefun_manifest: Option<PathBuf>,
    /// Run `evolve_core::eval::makefun::verify_compliance` on the entry directory and fail on violations.
    #[arg(long)]
    pub verify_compliance: bool,
    /// Measure 4-phase Python compile/load-tax decomposition (`null_entry`, `imports_only`, `compile_load`, `full_solve`).
    #[arg(long)]
    pub decompose: bool,
    /// Emit machine-readable JSON report.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
struct BenchSummary {
    status: &'static str,
    combined_score: f64,
    primary_score: f64,
    runtime_ms: f64,
    entry: PathBuf,
    null_entry_us: u64,
    raw_cpu_us: Vec<u64>,
    net_cpu_us: Vec<u64>,
    min_net_cpu_us: u64,
    median_net_cpu_us: u64,
    mean_net_cpu_us: f64,
    stats: SampleStats,
    max_rss_bytes: u64,
    oracle_ok: Option<bool>,
}

#[derive(Debug, Serialize)]
struct ComparisonReport {
    baseline: BenchSummary,
    candidate: BenchSummary,
    speedup_median: Option<f64>,
    speedup_min: Option<f64>,
    speedup_note: Option<String>,
    welch: Option<WelchResult>,
    mann_whitney: Option<MannWhitneyResult>,
    significant_improvement: bool,
}

/// Executes `evolve bench`.
pub async fn exec(args: BenchArgs) -> Result<()> {
    let dir = entry_dir(&args.entry);
    let compliance = args.verify_compliance.then(|| verify_compliance(dir));
    let stdin_bytes = match &args.input {
        Some(p) => fs::read(p).with_context(|| format!("reading input {}", p.display()))?,
        None => Vec::new(),
    };
    let mut json_out = None;
    if let Some(manifest_path) = &args.makefun_manifest {
        let mut report = MakefunRunner::new(load_makefun_config(manifest_path, dir, &args)?)
            .benchmark_dir(dir)?;
        if let Some(c) = &compliance {
            report.compliance = c.clone();
        }
        if args.json {
            let mut val = serde_json::to_value(&report)?;
            let ok = report.compliance.ok
                && report.deterministic.unwrap_or(true)
                && report.oracle_failures == 0
                && report.execution_failures == 0;
            let net_ms = report.min_net_cpu_us as f64 / 1000.0;
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "status".into(),
                    serde_json::json!(if ok { "passed" } else { "rejected" }),
                );
                obj.insert("runtime_ms".into(), serde_json::json!(net_ms));
                if ok {
                    obj.insert("combined_score".into(), serde_json::json!(-net_ms));
                    obj.insert("primary_score".into(), serde_json::json!(-net_ms));
                }
            }
            json_out = Some(val);
        } else {
            println!(
                "Makefun: {} | ok={} | det={:?} | null={}us | net median={}us min={}us | max_rss={}B | oracle_fail={} | exec_fail={}",
                dir.display(),
                report.compliance.ok,
                report.deterministic,
                report.null_entry_us,
                report.median_net_cpu_us,
                report.min_net_cpu_us,
                report.max_rss_bytes,
                report.oracle_failures,
                report.execution_failures
            );
        }
    } else if args.entry.is_dir()
        && let Some(c) = &compliance
    {
        if args.json {
            json_out = Some(serde_json::to_value(c)?);
        }
    } else if args.decompose {
        let report = run_decompose(&args)?;
        if args.json {
            json_out = Some(serde_json::to_value(&report)?);
        } else {
            print!("{}", format_decompose_table(&args.entry, &report));
        }
    } else if args.sandbox == SandboxArg::Docker {
        let base = measure_docker(&args.entry, &stdin_bytes, &args).await?;
        let cand = match &args.compare {
            Some(p) => Some(measure_docker(p, &stdin_bytes, &args).await?),
            None => None,
        };
        if args.json {
            json_out = Some(match &cand {
                Some(c) => serde_json::json!({ "baseline": base, "candidate": c }),
                None => serde_json::to_value(&base)?,
            });
        } else {
            println!(
                "Docker: {} | status={:?} | runtime_ms={:?} | scores={:?}",
                args.entry.display(),
                base.status,
                base.measurements.runtime_ms,
                base.measurements.scalar_scores
            );
            if let (Some(p), Some(c)) = (&args.compare, &cand) {
                println!(
                    "Docker candidate: {} | status={:?} | runtime_ms={:?} | scores={:?}",
                    p.display(),
                    c.status,
                    c.measurements.runtime_ms,
                    c.measurements.scalar_scores
                );
            }
        }
    } else {
        let baseline = measure_entry(&args.entry, &stdin_bytes, &args)?;
        if let Some(cand_path) = &args.compare {
            let candidate = measure_entry(cand_path, &stdin_bytes, &args)?;
            let (bf, cf): (Vec<f64>, Vec<f64>) = (
                baseline.net_cpu_us.iter().map(|&v| v as f64).collect(),
                candidate.net_cpu_us.iter().map(|&v| v as f64).collect(),
            );
            let (welch, mann_whitney) = (
                welch_ttest(&cf, &bf, args.alpha, true, false),
                mann_whitney_u(&cf, &bf, args.alpha, true, false),
            );
            let (speedup_median, speedup_note) = if candidate.median_net_cpu_us > 0 {
                (
                    Some(baseline.median_net_cpu_us as f64 / candidate.median_net_cpu_us as f64),
                    None,
                )
            } else {
                (
                    None,
                    Some(
                        "candidate median net CPU is 0 us (within null-entry calibration noise)"
                            .to_owned(),
                    ),
                )
            };
            let speedup_min = (candidate.min_net_cpu_us > 0)
                .then(|| baseline.min_net_cpu_us as f64 / candidate.min_net_cpu_us as f64);
            let significant_improvement = (welch.as_ref().is_some_and(|w| w.significant)
                || mann_whitney.as_ref().is_some_and(|m| m.significant))
                && candidate.median_net_cpu_us < baseline.median_net_cpu_us;
            let r = ComparisonReport {
                baseline,
                candidate,
                speedup_median,
                speedup_min,
                speedup_note,
                welch,
                mann_whitney,
                significant_improvement,
            };
            if args.json {
                json_out = Some(serde_json::to_value(&r)?);
            } else {
                let sp = r
                    .speedup_median
                    .map_or_else(|| "n/a (0 us net)".to_owned(), |v| format!("{v:.3}x"));
                let (wp, mp) = (
                    r.welch
                        .as_ref()
                        .map_or_else(|| "n/a".to_owned(), |w| format!("{:.4}", w.p_value)),
                    r.mann_whitney
                        .as_ref()
                        .map_or_else(|| "n/a".to_owned(), |m| format!("{:.4}", m.p_value)),
                );
                println!(
                    "Baseline:  median={}us min={}us (null={}us)\nCandidate: median={}us min={}us (null={}us)\nSpeedup:   median={sp} | welch_p={wp} mwu_p={mp} sig={significant_improvement}",
                    r.baseline.median_net_cpu_us,
                    r.baseline.min_net_cpu_us,
                    r.baseline.null_entry_us,
                    r.candidate.median_net_cpu_us,
                    r.candidate.min_net_cpu_us,
                    r.candidate.null_entry_us
                );
            }
        } else if args.json {
            json_out = Some(serde_json::to_value(&baseline)?);
        } else {
            println!(
                "Entry: {} | null={}us | net median={}us min={}us mean={:.1}us | max_rss={}B | oracle={:?}",
                baseline.entry.display(),
                baseline.null_entry_us,
                baseline.median_net_cpu_us,
                baseline.min_net_cpu_us,
                baseline.mean_net_cpu_us,
                baseline.max_rss_bytes,
                baseline.oracle_ok
            );
        }
    }
    if let Some(mut v) = json_out {
        if let Some(c) = &compliance
            && args.makefun_manifest.is_none()
            && !args.entry.is_dir()
        {
            v["compliance"] = serde_json::to_value(c)?;
        }
        print_json(&v)?;
    } else if let Some(c) = &compliance {
        println!(
            "Compliance: ok={} bytes={} violations={:?} warnings={:?}",
            c.ok, c.repo_bytes, c.violations, c.warnings
        );
    }
    if let Some(c) = compliance
        && !c.ok
    {
        anyhow::bail!(
            "compliance verification failed: {}",
            c.violations.join("; ")
        );
    }
    Ok(())
}

fn entry_dir(path: &Path) -> &Path {
    if path.is_dir() {
        path
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    }
}

fn load_makefun_config(
    manifest_path: &Path,
    dir: &Path,
    args: &BenchArgs,
) -> Result<MakefunConfig> {
    let raw = fs::read_to_string(manifest_path)
        .with_context(|| format!("reading manifest {}", manifest_path.display()))?;
    let v: Value = serde_json::from_str(&raw)
        .with_context(|| format!("parsing manifest {}", manifest_path.display()))?;
    let mut mf = MakefunConfig {
        warmup_runs: args.warmup,
        timing_repeats: args.repeats,
        timeout: Duration::from_secs(args.timeout_secs.max(1)),
        sandbox: match args.sandbox {
            SandboxArg::TrustedHost => None,
            SandboxArg::Local | SandboxArg::Docker => {
                Some(SandboxProfile::restricted(vec![dir.to_path_buf()]))
            }
        },
        ..MakefunConfig::default()
    };
    if let Some(s) = v.get("entry_file").and_then(Value::as_str) {
        mf.entry_file = PathBuf::from(s);
    }
    if let Some(s) = v.get("python_bin").and_then(Value::as_str) {
        mf.python_bin = s.to_owned();
    }
    if let Some(arr) = v.get("sample_inputs").and_then(Value::as_array) {
        mf.sample_inputs = arr
            .iter()
            .filter_map(|x| x.as_str().map(str::to_owned))
            .collect();
    }
    if let Some(arr) = v.get("oracle_cmd").and_then(Value::as_array) {
        let cmd: Vec<String> = arr
            .iter()
            .filter_map(|x| x.as_str().map(str::to_owned))
            .collect();
        if !cmd.is_empty() {
            mf.oracle_cmd = Some(cmd);
        }
    }
    if let Some(n) = v.get("warmup_runs").and_then(Value::as_u64) {
        mf.warmup_runs = n as usize;
    }
    if let Some(n) = v.get("timing_repeats").and_then(Value::as_u64) {
        mf.timing_repeats = n as usize;
    }
    if let Some(n) = v.get("timeout_secs").and_then(Value::as_u64) {
        mf.timeout = Duration::from_secs(n.max(1));
    }
    if let Some(mm) = v.get("max_memory_bytes") {
        mf.max_memory_bytes = mm.as_u64();
    }
    if v.get("sandbox").and_then(Value::as_bool) == Some(false) {
        mf.sandbox = None;
    }
    Ok(mf)
}

async fn measure_docker(path: &Path, stdin_bytes: &[u8], args: &BenchArgs) -> Result<EvalReport> {
    let wt = entry_dir(path)
        .canonicalize()
        .unwrap_or_else(|_| entry_dir(path).to_path_buf());
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let cmd_args = match args
        .interpreter
        .clone()
        .or_else(|| detect_interpreter(path))
    {
        Some(b) if b.contains("python") => vec![b, "-P".into(), "-s".into(), name],
        Some(b) => vec![b, name],
        None => vec![format!("./{name}")],
    };
    let py = "import json,resource,subprocess,sys\nreq=json.load(sys.stdin);m=req['metadata'];cmd=m['cmd'];inp=m['stdin'].encode()\ndef ru(): r=resource.getrusage(resource.RUSAGE_CHILDREN);return int((r.ru_utime+r.ru_stime)*1e6),int(r.ru_maxrss)\ndef one(c): t0,_=ru();p=subprocess.run(c,input=inp,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE);t1,rss=ru();return t1-t0,rss,p.returncode,p.stderr.decode(errors='replace')\nnu=min((one([cmd[0],'-P','-s','-c','pass'])[0] for _ in range(m['null_repeats'])),default=0) if 'python' in cmd[0] else 0\n[one(cmd) for _ in range(m['warmup'])];nets=[];rss=0\nfor _ in range(m['repeats']):\n dt,r,rc,e=one(cmd);rss=max(rss,r)\n if rc!=0: print(json.dumps({'status':'failed','error_message':e.strip() or f'exit {rc}'}));sys.exit(0)\n nets.append(max(0,dt-nu))\nnets.sort();med=nets[len(nets)//2];rb=rss if sys.platform=='darwin' else rss*1024;print(json.dumps({'status':'passed','primary_score':-med/1000.0,'runtime_ms':med/1000.0,'metrics':{'min_net_cpu_us':float(nets[0]),'median_net_cpu_us':float(med),'null_entry_us':float(nu),'max_rss_bytes':float(rb)}}))";
    let mut dcfg = DockerEvalConfig::new(
        args.docker_image
            .clone()
            .unwrap_or_else(|| "python:3.12-slim".to_owned()),
        vec!["python3".into(), "-c".into(), py.into()],
    );
    dcfg.timeout = Duration::from_secs(args.timeout_secs.max(1));
    let metadata = BTreeMap::from([
        ("cmd".into(), serde_json::json!(cmd_args)),
        (
            "stdin".into(),
            serde_json::json!(String::from_utf8_lossy(stdin_bytes)),
        ),
        ("warmup".into(), serde_json::json!(args.warmup)),
        ("repeats".into(), serde_json::json!(args.repeats.max(1))),
        (
            "null_repeats".into(),
            serde_json::json!(args.null_repeats.max(1)),
        ),
    ]);
    let proposal = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Seed,
        proposed_code: fs::read_to_string(path).unwrap_or_default(),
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
        metadata,
    };
    let sandbox = SandboxHandle {
        id: "bench-docker".into(),
        worktree_path: wt,
        branch: None,
        base_oid: GitOid::new("HEAD"),
        created_at: Utc::now(),
    };
    DockerEvaluator::new(dcfg)
        .evaluate(&proposal, &sandbox, EvalTier::Full)
        .await
        .map_err(Into::into)
}

fn measure_entry(path: &Path, stdin_bytes: &[u8], args: &BenchArgs) -> Result<BenchSummary> {
    let (interp, timeout, sandbox) = (
        args.interpreter
            .clone()
            .or_else(|| detect_interpreter(path)),
        Duration::from_secs(args.timeout_secs.max(1)),
        match args.sandbox {
            SandboxArg::TrustedHost => None,
            SandboxArg::Local | SandboxArg::Docker => Some(SandboxProfile::restricted(vec![
                entry_dir(path).to_path_buf(),
            ])),
        },
    );
    let null_entry_us = match &interp {
        Some(bin) if bin.contains("python") => {
            let mut probe = ProcessSpec::new(
                bin.clone(),
                ["-P", "-s", "-c", "pass"]
                    .into_iter()
                    .map(Into::into)
                    .collect(),
            );
            probe.timeout = Duration::from_secs(10);
            probe.sandbox = sandbox.clone();
            measure_null_entry_us(&probe, args.null_repeats.max(1)).unwrap_or(0)
        }
        _ => 0,
    };
    let build_spec = || {
        let mut s = match &interp {
            Some(b) if b.contains("python") => ProcessSpec::new(
                b.clone(),
                vec!["-P".into(), "-s".into(), path.display().to_string()],
            ),
            Some(b) => ProcessSpec::new(b.clone(), vec![path.display().to_string()]),
            None => ProcessSpec::new(path.display().to_string(), Vec::new()),
        };
        if !stdin_bytes.is_empty() {
            s.stdin_bytes = Some(stdin_bytes.to_vec());
        }
        s.timeout = timeout;
        s.sandbox = sandbox.clone();
        s
    };
    for _ in 0..args.warmup {
        let _warmup_out = run_timed_process_blocking(&build_spec())?;
    }
    let (mut raw_cpu, mut net_cpu, mut max_rss, mut last_stdout) = (
        Vec::with_capacity(args.repeats.max(1)),
        Vec::with_capacity(args.repeats.max(1)),
        0u64,
        Vec::new(),
    );
    for _ in 0..args.repeats.max(1) {
        let out = run_timed_process_blocking(&build_spec())?;
        if !out.succeeded() {
            anyhow::bail!(
                "benchmark execution failed for {} (exit={:?}, timed_out={}, stderr={})",
                path.display(),
                out.exit_code,
                out.timed_out,
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        raw_cpu.push(out.total_cpu_us);
        net_cpu.push(out.net_cpu_us(null_entry_us));
        max_rss = max_rss.max(out.max_rss_bytes);
        last_stdout = out.stdout;
    }
    let oracle_ok = if let Some(cmd) = &args.oracle {
        let tmp =
            std::env::temp_dir().join(format!("evolve-bench-out-{}.txt", uuid::Uuid::now_v7()));
        fs::write(&tmp, &last_stdout)?;
        let mut ospec = ProcessSpec::new("sh", vec!["-c".into(), cmd.clone()]);
        ospec
            .env
            .push(("EVOLVE_OUTPUT_PATH".into(), tmp.display().to_string()));
        ospec.timeout = timeout;
        let res = run_timed_process_blocking(&ospec);
        if let Err(err) = fs::remove_file(&tmp) {
            tracing::debug!(path = %tmp.display(), error = %err, "failed removing bench oracle temp output");
        }
        Some(res?.succeeded())
    } else {
        None
    };
    let stats = compute_sample_stats(&net_cpu.iter().map(|&v| v as f64).collect::<Vec<_>>());
    let median_net_cpu_us = stats.median.round() as u64;
    let runtime_ms = median_net_cpu_us as f64 / 1000.0;
    let score = -runtime_ms;
    let status = if oracle_ok == Some(false) {
        "failed"
    } else {
        "passed"
    };
    Ok(BenchSummary {
        status,
        combined_score: score,
        primary_score: score,
        runtime_ms,
        entry: path.to_path_buf(),
        null_entry_us,
        raw_cpu_us: raw_cpu,
        net_cpu_us: net_cpu,
        min_net_cpu_us: stats.min.round() as u64,
        median_net_cpu_us,
        mean_net_cpu_us: stats.mean,
        stats,
        max_rss_bytes: max_rss,
        oracle_ok,
    })
}

fn detect_interpreter(path: &Path) -> Option<String> {
    match path.extension().and_then(|e| e.to_str()) {
        Some("py") => Some("python3".to_owned()),
        Some("sh") => Some("sh".to_owned()),
        Some("js" | "mjs") => Some("node".to_owned()),
        _ => None,
    }
}

/// Runs 4-phase Python compile/load-tax decomposition under the sandbox selected by `--sandbox`.
fn run_decompose(args: &BenchArgs) -> Result<DecomposeReport> {
    let script_path = args
        .entry
        .canonicalize()
        .unwrap_or_else(|_| args.entry.clone());
    let script_dir = entry_dir(&script_path);
    let sandbox = match args.sandbox {
        SandboxArg::Local => Some(SandboxProfile::restricted(vec![script_dir.to_path_buf()])),
        SandboxArg::TrustedHost => None,
        SandboxArg::Docker => anyhow::bail!(
            "--decompose requires --sandbox local or --sandbox trusted-host (Docker decomposition is not supported)"
        ),
    };
    let python_bin = args.interpreter.as_deref().unwrap_or("python3");
    // Keep isolated_flags=false so Python resolves sibling imports relative to script_dir under SandboxProfile.
    decompose_python_script(
        python_bin,
        &script_path,
        Some(script_dir),
        Duration::from_secs(args.timeout_secs.max(1)),
        args.repeats.max(1),
        sandbox.as_ref(),
        false,
    )
    .map_err(Into::into)
}

/// Formats a 4-phase compile/load-tax decomposition report as an aligned table.
fn format_decompose_table(entry: &Path, report: &DecomposeReport) -> String {
    let mut out = format!(
        "Decompose: {}\n\
         {:<18} {:>12}\n\
         {:-<18} {:-<12}\n\
         {:<18} {:>9.3} ms\n\
         {:<18} {:>9.3} ms\n\
         {:<18} {:>9.3} ms\n\
         {:<18} {:>9.3} ms\n\
         {:<18} {:>10.1} %\n",
        entry.display(),
        "phase",
        "value",
        "",
        "",
        "null_entry_ms",
        report.null_entry_ms,
        "imports_only_ms",
        report.imports_only_ms,
        "compile_load_ms",
        report.compile_load_ms,
        "full_solve_ms",
        report.full_solve_ms,
        "compile_tax_pct",
        report.compile_tax_pct,
    );
    if report.notes.is_empty() {
        out.push_str("notes: none\n");
    } else {
        out.push_str("notes:\n");
        for note in &report.notes {
            out.push_str(&format!("  - {note}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Debug, Parser)]
    struct TestBenchCli {
        #[command(flatten)]
        bench: BenchArgs,
    }

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[test]
    fn decompose_flag_defaults_false_and_parses_options() {
        let default_cli =
            TestBenchCli::try_parse_from(["bench", "--entry", "solve.py"]).expect("parse default");
        assert!(!default_cli.bench.decompose);

        let cli = TestBenchCli::try_parse_from([
            "bench",
            "--entry",
            "solve.py",
            "--decompose",
            "--interpreter",
            "python3",
            "--repeats",
            "2",
            "--timeout-secs",
            "15",
            "--sandbox",
            "local",
            "--json",
        ])
        .expect("parse decompose");
        assert!(cli.bench.decompose);
        assert_eq!(cli.bench.interpreter.as_deref(), Some("python3"));
        assert_eq!(cli.bench.repeats, 2);
        assert_eq!(cli.bench.timeout_secs, 15);
        assert_eq!(cli.bench.sandbox, SandboxArg::Local);
        assert!(cli.bench.json);
    }

    #[test]
    fn run_decompose_rejects_docker_sandbox() {
        let cli = TestBenchCli::try_parse_from([
            "bench",
            "--entry",
            "solve.py",
            "--decompose",
            "--sandbox",
            "docker",
        ])
        .expect("parse docker decompose");
        let err = run_decompose(&cli.bench).expect_err("docker decompose should fail");
        assert!(
            err.to_string().contains("--sandbox local"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn run_decompose_measures_temp_python_script_and_formats_outputs() {
        let script = std::env::temp_dir().join(format!(
            "evolve-cli-bench-decomp-{}.py",
            uuid::Uuid::now_v7().simple()
        ));
        fs::write(
            &script,
            "import math\n\ndef compute():\n    return sum(math.sqrt(i) for i in range(10000))\n\ncompute()\n",
        )
        .expect("write temp script");
        let _guard = TempFileGuard(script.clone());

        let cli = TestBenchCli::try_parse_from([
            "bench",
            "--entry",
            &script.to_string_lossy(),
            "--decompose",
            "--repeats",
            "2",
            "--timeout-secs",
            "10",
            "--json",
        ])
        .expect("parse args");
        let report = run_decompose(&cli.bench).expect("decompose temp script");
        assert!(report.null_entry_ms >= 0.0 && report.null_entry_ms.is_finite());
        assert!(report.imports_only_ms >= 0.0 && report.imports_only_ms.is_finite());
        assert!(report.compile_load_ms >= 0.0 && report.compile_load_ms.is_finite());
        assert!(report.full_solve_ms >= 0.0 && report.full_solve_ms.is_finite());
        assert!((0.0..=100.0).contains(&report.compile_tax_pct));

        let json = serde_json::to_value(&report).expect("serialize report");
        for key in [
            "null_entry_ms",
            "imports_only_ms",
            "compile_load_ms",
            "full_solve_ms",
            "compile_tax_pct",
            "notes",
        ] {
            assert!(json.get(key).is_some(), "missing json key {key}: {json}");
        }

        let table = format_decompose_table(&script, &report);
        for label in [
            "null_entry_ms",
            "imports_only_ms",
            "compile_load_ms",
            "full_solve_ms",
            "compile_tax_pct",
            "notes",
        ] {
            assert!(
                table.contains(label),
                "missing label {label} in table:\n{table}"
            );
        }
    }
}
