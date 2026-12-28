//! Bundled Python bridge executing upstream OpenEvolve/Shinka `evaluator.py` files directly.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;
use async_trait::async_trait;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use crate::error::{EvolveError, Result};
use crate::eval::protocol::{parse_json_tail, timed_failure_report};
use crate::eval::sandbox::SandboxProfile;
use crate::eval::timing::{BoundedTimingRunner, ProcessSpec};
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks,
    MeasurementTensor, Proposal, SandboxHandle,
};
use crate::traits::EvalPipeline;

/// Embedded Python bridge script adapting OpenEvolve/Shinka `evaluator.py` modules to JSON stdio.
pub const PYTHON_BRIDGE_SCRIPT: &str = r#"import contextlib, dataclasses, importlib.util, inspect, io, json, math, os, sys, tempfile, traceback, types
def _install_openevolve_shim():
    if "openevolve.evaluation_result" in sys.modules: return
    try: import openevolve.evaluation_result; return
    except Exception: pass
    pkg = types.ModuleType("openevolve"); pkg.__path__ = []
    ev_mod = types.ModuleType("openevolve.evaluation_result")
    @dataclasses.dataclass
    class EvaluationResult:
        metrics: dict
        artifacts: dict = dataclasses.field(default_factory=dict)
        @classmethod
        def from_dict(cls, metrics): return cls(metrics=dict(metrics))
        def to_dict(self): return dict(self.metrics)
        def has_artifacts(self): return bool(self.artifacts)
        def get_artifact_keys(self): return list(self.artifacts.keys())
        def get_artifact_size(self, key):
            if key not in self.artifacts: return 0
            v = self.artifacts[key]
            return len(v) if isinstance(v, (bytes, bytearray)) else len(str(v).encode("utf-8"))
        def get_total_artifact_size(self): return sum(self.get_artifact_size(k) for k in self.artifacts.keys())
    ev_mod.EvaluationResult = EvaluationResult; pkg.evaluation_result = ev_mod
    sys.modules["openevolve"] = pkg; sys.modules["openevolve.evaluation_result"] = ev_mod
def _normalize(v):
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)): return float(v) if math.isfinite(v) else None
    if hasattr(v, "item"):
        try: return _normalize(v.item())
        except Exception: pass
    if isinstance(v, dict): return {str(k): _normalize(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [_normalize(x) for x in v]
    return str(v)
def _is_finite_num(v): return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
def _is_failed_evaluation(rm):
    if not isinstance(rm, dict) or not rm: return True
    if rm.get("timeout") is True: return True
    for sf in ("stage1_passed", "stage2_passed", "stage3_passed"):
        if sf in rm:
            fv = rm[sf]
            if fv is False or (isinstance(fv, (int, float)) and not isinstance(fv, bool) and fv == 0): return True
    if "error" in rm and rm["error"] is not None:
        ev = rm["error"]
        if isinstance(ev, bool):
            if ev: return True
        elif not isinstance(ev, (int, float)):
            return True
        else:
            try: fe = float(ev)
            except (ValueError, TypeError, OverflowError): return True
            if not math.isfinite(fe) or fe != 0.0: return True
            has_other = any(k != "error" and isinstance(v, (int, float)) and not isinstance(v, bool) and v == v for k, v in rm.items())
            if not has_other: return True
    return False
def _failure_combined_score(pm, rm=None, fdims=None):
    rm = rm if isinstance(rm, dict) else {}
    p = rm.get("combined_score", pm.get("combined_score"))
    if _is_finite_num(p): return float("-inf") if float(p) < 0.0 else 0.0
    ex = set(fdims or ()) | {"error"}
    nums = [float(v) for k, v in pm.items() if k not in ex and _is_finite_num(v)]
    if nums and (sum(nums) / len(nums)) < 0.0: return float("-inf")
    return 0.0
def _resolve_kwargs(fn, eargs):
    if not isinstance(eargs, dict) or not eargs: return {}
    try: sig = inspect.signature(fn)
    except (TypeError, ValueError): return {}
    params = list(sig.parameters.values())
    first_pos = params[0].name if params and params[0].kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) else None
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return {k: v for k, v in eargs.items() if k != first_pos}
    allowed = {p.name for p in params if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY) and p.name != first_pos}
    return {k: v for k, v in eargs.items() if k in allowed}
def _unpack_result(res):
    if hasattr(res, "metrics") and hasattr(res, "artifacts"): rm, ra = res.metrics or {}, res.artifacts or {}
    elif isinstance(res, dict): rm, ra = {k: v for k, v in res.items() if k != "artifacts"}, res.get("artifacts") if isinstance(res.get("artifacts"), dict) else {}
    else: return {}, {}, {}
    return ({str(k): nv for k, v in rm.items() if not isinstance(v, bool) and isinstance((nv := _normalize(v)), float)}, {str(k): v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else str(v) for k, v in ra.items()}, dict(rm))
def _merge_stage_metrics(prior_m, prior_rm, sm, r0, fdims):
    m = dict(prior_m); rm = dict(prior_rm)
    for k, v in sm.items():
        if k != "error": m[k] = v
    for k, v in r0.items():
        if k != "error": rm[k] = v
    if _is_failed_evaluation(r0):
        if "error" in r0 and r0["error"] is not None:
            rm["error"] = r0["error"]
            if _is_finite_num(r0["error"]): m["error"] = float(r0["error"])
        else:
            rm.setdefault("error", 0.0)
        sc = r0.get("combined_score")
        has_valid_sc = "combined_score" in r0 and _is_finite_num(sc)
        if not has_valid_sc:
            fc = _failure_combined_score(prior_m, prior_rm, fdims)
            if math.isfinite(fc): m["combined_score"] = rm["combined_score"] = fc
            else: m.pop("combined_score", None); rm["combined_score"] = float("-inf")
        return m, rm, True
    return m, rm, False
def _passes_threshold(m, rm, thr, fdims):
    if _is_failed_evaluation(rm): return False
    for key in ("combined_score", "score"):
        if key in rm: return _is_finite_num(rm[key]) and float(rm[key]) >= thr
    ex = set(fdims or ()) | {"error"}; nums = [v for k, v in m.items() if k not in ex and _is_finite_num(v)]
    return bool(nums) and (sum(nums) / len(nums)) >= thr
def _main():
    req = json.loads(sys.stdin.read())
    ef, code, suffix, wt = req["evaluator_file"], req["code"], req.get("suffix", ".py"), req.get("worktree_path")
    cascade, thrs, fdims = bool(req.get("cascade", True)), req.get("cascade_thresholds", []), req.get("feature_dimensions", [])
    fast_tier = bool(req.get("fast_tier", False))
    eargs = req.get("evaluator_args") or {}
    enable_artifacts = bool(req.get("enable_artifacts", os.environ.get("ENABLE_ARTIFACTS", "true").lower() == "true"))
    so, se, m, rm, art = io.StringIO(), io.StringIO(), {}, {}, {}
    err = tb = tmp = None; stg = 0; failed = False; exc_raised = False
    try:
        fd, tmp = tempfile.mkstemp(suffix=suffix, dir=wt if (wt and os.path.isdir(wt)) else None)
        with os.fdopen(fd, "w", encoding="utf-8") as f: f.write(code)
        ed = os.path.dirname(os.path.abspath(ef))
        if ed not in sys.path: sys.path.insert(0, ed)
        _install_openevolve_shim()
        spec = importlib.util.spec_from_file_location("evolve_user_evaluator", ef)
        if spec is None or spec.loader is None: raise ImportError(f"cannot load evaluator module from {ef}")
        mod = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            spec.loader.exec_module(mod)
            if cascade and callable(getattr(mod, "evaluate_stage1", None)):
                stages = [n for n in ("evaluate_stage1", "evaluate_stage2", "evaluate_stage3") if callable(getattr(mod, n, None))]
                max_stages = 1 if fast_tier else len(stages)
                for i, name in enumerate(stages[:max_stages]):
                    stg = i + 1
                    fn = getattr(mod, name)
                    kw = _resolve_kwargs(fn, eargs)
                    try: res = fn(tmp, **kw)
                    except Exception:
                        failed = True; exc_raised = True; art["cascade_failed_stage"] = name
                        rm[f"stage{i+1}_passed"] = 0.0; m[f"stage{i+1}_passed"] = 0.0
                        fc = _failure_combined_score(m, rm, fdims)
                        if math.isfinite(fc): m["combined_score"] = rm["combined_score"] = fc
                        else: m.pop("combined_score", None); rm["combined_score"] = float("-inf")
                        raise
                    sm, sa, r0 = _unpack_result(res)
                    if i == 0:
                        m.update(sm); rm.update(r0); stg_failed = _is_failed_evaluation(r0)
                    else:
                        m, rm, stg_failed = _merge_stage_metrics(m, rm, sm, r0, fdims)
                    if stg_failed: failed = True
                    art.update(sa)
                    if i < len(stages) - 1:
                        if i + 1 >= max_stages or stg_failed or i >= len(thrs) or not _passes_threshold(m, rm, float(thrs[i]), fdims):
                            art["cascade_stopped_at"] = name; break
                    elif stg_failed:
                        art["cascade_stopped_at"] = name; break
            elif callable(getattr(mod, "evaluate", None)):
                stg = 1; fn = mod.evaluate; kw = _resolve_kwargs(fn, eargs)
                sm, sa, r0 = _unpack_result(fn(tmp, **kw)); m.update(sm); rm.update(r0); art.update(sa)
            else: raise AttributeError("evaluator module defines neither evaluate() nor evaluate_stage1()")
    except Exception as exc:
        exc_raised = True; err, tb = f"{type(exc).__name__}: {exc}", traceback.format_exc()
    finally:
        if tmp and os.path.exists(tmp):
            try: os.unlink(tmp)
            except OSError: pass
    if not enable_artifacts: art = {}
    primary, bad_cs = None, False
    if "combined_score" in rm:
        if _is_finite_num(rm["combined_score"]): primary = float(rm["combined_score"])
        else: bad_cs = True
    elif not failed:
        if "score" in rm:
            if _is_finite_num(rm["score"]): primary = float(rm["score"])
            else: bad_cs = True
        elif m:
            ex = set(fdims or ()) | {"error"}; nums = [v for k, v in m.items() if k not in ex and _is_finite_num(v)]
            if nums: primary = sum(nums) / len(nums)
    efail = _is_failed_evaluation(rm)
    sys.stdout.write(json.dumps({
        "ok": err is None and not bad_cs and not efail and not failed, "primary_score": primary, "metrics": m, "artifacts": art,
        "captured_stdout": so.getvalue(), "captured_stderr": se.getvalue(), "traceback": tb, "stage_reached": stg,
        "exception_raised": exc_raised,
        "error_message": err or ("non-finite primary score" if bad_cs else ("evaluation reported failure flag" if efail else None)),
    }))
if __name__ == "__main__": _main()"#;

#[derive(Debug, Serialize)]
struct BridgeRequest<'a> {
    evaluator_file: &'a str, code: &'a str, suffix: &'a str, cascade: bool,
    fast_tier: bool,
    cascade_thresholds: &'a [f64], feature_dimensions: &'a [String], worktree_path: Option<&'a str>,
    evaluator_args: &'a BTreeMap<String, serde_json::Value>,
    enable_artifacts: bool,
}
#[derive(Debug, Deserialize)]
struct BridgeResponse {
    ok: bool, primary_score: Option<f64>,
    #[serde(default)] metrics: BTreeMap<String, f64>,
    #[serde(default)] artifacts: BTreeMap<String, String>,
    #[serde(default)] captured_stdout: String, #[serde(default)] captured_stderr: String,
    traceback: Option<String>, error_message: Option<String>, #[serde(default)] stage_reached: usize,
    #[serde(default)] exception_raised: bool,
}

/// Evaluates candidate programs using an upstream OpenEvolve/Shinka Python `evaluator.py`.
#[derive(Clone)]
pub struct PythonBridgeEvaluator {
    pub python_bin: String, pub evaluator_file: PathBuf, pub program_suffix: String,
    pub cascade: bool, pub cascade_thresholds: Vec<f64>, pub feature_dimensions: Vec<String>,
    pub timeout: Duration, pub max_retries: u32, pub parallel_evaluations: usize,
    pub memory_limit_mb: Option<u64>, pub evaluator_args: BTreeMap<String, serde_json::Value>,
    pub enable_artifacts: bool, pub sandbox: Option<SandboxProfile>, runner: BoundedTimingRunner,
}

impl PythonBridgeEvaluator {
    /// Creates a new Python bridge evaluator pointing at `evaluator_file`.
    pub fn new(evaluator_file: impl Into<PathBuf>, timeout: Duration) -> Self {
        Self {
            python_bin: "python3".into(), evaluator_file: evaluator_file.into(), program_suffix: ".py".into(),
            cascade: true, cascade_thresholds: vec![0.5, 0.75, 0.9], feature_dimensions: Vec::new(),
            timeout, max_retries: 0, parallel_evaluations: 2, memory_limit_mb: None,
            evaluator_args: BTreeMap::new(), enable_artifacts: true, sandbox: None,
            runner: BoundedTimingRunner::new(2),
        }
    }
    /// Overrides the Python executable (e.g., `python3.13` or a virtualenv interpreter).
    pub fn with_python_bin(mut self, bin: impl Into<String>) -> Self { self.python_bin = bin.into(); self }
    /// Sets the temp-file suffix written for candidate source code (default `.py`).
    pub fn with_suffix(mut self, suffix: impl Into<String>) -> Self { self.program_suffix = suffix.into(); self }
    /// Configures cascade stage execution and threshold progression.
    pub fn with_cascade(mut self, enabled: bool, thresholds: Vec<f64>) -> Self { self.cascade = enabled; self.cascade_thresholds = thresholds; self }
    /// Sets feature dimension names excluded from fallback average scores.
    pub fn with_feature_dimensions(mut self, dims: Vec<String>) -> Self { self.feature_dimensions = dims; self }
    /// Configures the maximum concurrent Python bridge subprocesses.
    pub fn with_parallel_evaluations(mut self, n: usize) -> Self {
        let cap = n.max(1);
        self.parallel_evaluations = cap;
        self.runner = BoundedTimingRunner::new(cap);
        self
    }
    /// Sets the memory watchdog limit in MiB enforced on bridge subprocesses.
    pub fn with_memory_limit_mb(mut self, mb: Option<u64>) -> Self { self.memory_limit_mb = mb; self }
    /// Sets extra keyword arguments forwarded to Python evaluators (filtered via `inspect.signature`).
    pub fn with_evaluator_args(mut self, args: BTreeMap<String, serde_json::Value>) -> Self { self.evaluator_args = args; self }
    /// Sets retry count for transient non-timeout Python exceptions.
    pub fn with_max_retries(mut self, retries: u32) -> Self { self.max_retries = retries; self }
    /// Enables or disables artifact collection (`ENABLE_ARTIFACTS`).
    pub fn with_enable_artifacts(mut self, enabled: bool) -> Self { self.enable_artifacts = enabled; self }
    /// Attaches a sandbox profile applied to the bridge subprocess.
    pub fn with_sandbox(mut self, profile: SandboxProfile) -> Self { self.sandbox = Some(profile); self }

    /// Evaluates raw candidate code directly without constructing a full [`Proposal`].
    pub async fn evaluate_code(&self, candidate_id: CandidateId, code: &str, worktree_path: Option<&Path>, tier: EvalTier) -> Result<EvalReport> {
        let eval_abs = std::fs::canonicalize(&self.evaluator_file).unwrap_or_else(|_| self.evaluator_file.clone());
        let (eval_str, wt_str) = (eval_abs.to_string_lossy().into_owned(), worktree_path.map(|p| p.to_string_lossy().into_owned()));
        let fast_tier = matches!(tier, EvalTier::Smoke | EvalTier::Fast);
        let req = BridgeRequest {
            evaluator_file: &eval_str, code, suffix: &self.program_suffix,
            cascade: self.cascade && matches!(tier, EvalTier::Smoke | EvalTier::Fast | EvalTier::Full),
            fast_tier,
            cascade_thresholds: &self.cascade_thresholds, feature_dimensions: &self.feature_dimensions,
            worktree_path: wt_str.as_deref(), evaluator_args: &self.evaluator_args,
            enable_artifacts: self.enable_artifacts,
        };
        let py_args = if self.python_bin == "python3" {
            vec!["-P".into(), "-s".into(), "-c".into(), PYTHON_BRIDGE_SCRIPT.into()]
        } else {
            // Preserve virtualenv site-packages when a custom python_bin is configured.
            vec!["-c".into(), PYTHON_BRIDGE_SCRIPT.into()]
        };
        let stdin_bytes = serde_json::to_vec(&req)?;
        let enable_art_env = if self.enable_artifacts { "true" } else { "false" };

        for attempt in 0..=self.max_retries {
            let mut spec = ProcessSpec::new(self.python_bin.clone(), py_args.clone());
            spec.cwd = worktree_path.map(Path::to_path_buf).or_else(|| eval_abs.parent().map(Path::to_path_buf));
            spec.env.push(("ENABLE_ARTIFACTS".into(), enable_art_env.into()));
            spec.stdin_bytes = Some(stdin_bytes.clone());
            spec.timeout = self.timeout;
            spec.max_memory_bytes = self.memory_limit_mb.map(|m| m.saturating_mul(1024 * 1024));
            spec.sandbox = self.sandbox.as_ref().map(|p| {
                let mut dirs = vec![std::env::temp_dir()];
                if let Some(wt) = worktree_path { dirs.push(wt.to_path_buf()); }
                p.with_writable_dirs(&dirs)
            });
            let timed = self.runner.run(spec).await?;
            let (raw_stdout, raw_stderr) = (String::from_utf8_lossy(&timed.stdout).into_owned(), String::from_utf8_lossy(&timed.stderr).into_owned());
            if let Some(rep) = timed_failure_report(candidate_id, tier, &timed, &raw_stdout, &raw_stderr, self.timeout, "python bridge") {
                return Ok(rep);
            }
            let resp: BridgeResponse = parse_json_tail(&raw_stdout).map_err(|e| {
                EvolveError::Evaluation(format!("python bridge produced invalid JSON (exit {:?}): {e}; stderr={}", timed.exit_code, raw_stderr.trim()))
            })?;
            if resp.exception_raised && attempt < self.max_retries {
                tracing::debug!("retrying python bridge evaluation attempt {} after exception: {:?}", attempt + 1, resp.error_message);
                continue;
            }
            let status = if resp.ok && timed.succeeded() && resp.primary_score.is_some() { EvalStatus::Passed } else { EvalStatus::Failed };
            let combined_stderr = match (&resp.traceback, resp.captured_stderr.is_empty(), raw_stderr.is_empty()) {
                (Some(tb), true, true) => tb.clone(),
                (Some(tb), _, _) => format!("{}\n{}\n{tb}", resp.captured_stderr, raw_stderr).trim().to_owned(),
                (None, false, false) => format!("{}\n{}", resp.captured_stderr, raw_stderr),
                (None, false, true) => resp.captured_stderr,
                (None, true, _) => raw_stderr,
            };
            let artifacts = if self.enable_artifacts { resp.artifacts } else { BTreeMap::new() };
            return Ok(EvalReport {
                candidate_id, status, tier, primary_score: resp.primary_score,
                measurements: MeasurementTensor { scalar_scores: resp.metrics, runtime_ms: Some(timed.total_cpu_us as f64 / 1000.0), artifacts: artifacts.clone(), ..MeasurementTensor::default() },
                evidence: EvalEvidence {
                    stdout: resp.captured_stdout, stderr: combined_stderr,
                    trace_summary: resp.traceback.as_ref().map(|_| resp.error_message.clone().unwrap_or_else(|| "python evaluation exception".into())),
                    artifacts,
                    raw_json: Some(serde_json::json!({ "stage_reached": resp.stage_reached, "total_cpu_us": timed.total_cpu_us, "max_rss_bytes": timed.max_rss_bytes, "sandbox_warning": timed.sandbox_warning })),
                },
                integrity: IntegrityChecks::default(), duration_ms: timed.wall_time_us / 1000, evaluated_at: Utc::now(), error_message: resp.error_message,
            });
        }
        unreachable!("loop always returns on attempt == self.max_retries")
    }
}

#[async_trait]
impl EvalPipeline for PythonBridgeEvaluator {
    async fn evaluate(&self, proposal: &Proposal, sandbox: &SandboxHandle, tier: EvalTier) -> Result<EvalReport> {
        self.evaluate_code(proposal.id, &proposal.proposed_code, Some(&sandbox.worktree_path), tier).await
    }
}
