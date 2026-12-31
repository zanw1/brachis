//! Bundled Python bridge executing upstream OpenEvolve/Shinka `evaluator.py` files directly.
use crate::error::{BrachisError, Result};
use crate::eval::makefun::compute_sample_stats;
use crate::eval::protocol::{parse_json_tail, timed_failure_report};
use crate::eval::sandbox::SandboxProfile;
use crate::eval::timing::{BoundedTimingRunner, ProcessSpec, TimedOutput};
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks,
    MeasurementTensor, Proposal, SandboxHandle,
};
use crate::traits::EvalPipeline;
use async_trait::async_trait;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

/// Embedded Python bridge script adapting OpenEvolve/Shinka `evaluator.py` modules to JSON stdio.
pub const PYTHON_BRIDGE_SCRIPT: &str = r#"import contextlib, dataclasses, importlib.util, inspect, io, json, math, os, shutil, sys, tempfile, time, traceback, types
try: import resource
except Exception: resource = None
_TELEMETRY_KEYS = (
    "per_task_scores", "case_scores", "bucket_scores", "timing_ms", "phase_breakdown_ms",
    "compile_load_ms", "compile_tax_ms", "null_entry_ms", "imports_only_ms", "full_solve_ms",
    "hotspots", "samples", "null_model_delta", "slowest_synth", "dev_per_file", "syn_per_file",
    "dev_passes", "proxy_score", "paired_baseline_samples", "baseline_samples",
    "paired_candidate_samples", "per_instance_cost_ms", "instance_features",
    "instance_feature_names", "authored_code_ratio", "paired_round_ids",
    "paired_baseline_round_ids", "actual_execution_hash", "actual_execution_entries",
    "sequential_e_value", "abba_optional_stopping",
)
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
def _extract_error_msg(rm, art):
    for src in (rm, art):
        if isinstance(src, dict) and src.get("error") is not None:
            ev = src["error"]
            if isinstance(ev, str) and ev.strip(): return ev.strip()
            if isinstance(ev, bool) and ev: return "evaluation reported error=True"
    return None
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
def _encode_artifact(v):
    if isinstance(v, (bytes, bytearray)): return v.decode("utf-8", errors="replace")
    if isinstance(v, (dict, list, tuple)):
        try: return json.dumps(_normalize(v))
        except Exception: return str(v)
    return str(v)
def _unpack_result(res):
    if hasattr(res, "metrics") and hasattr(res, "artifacts"): rm, ra = res.metrics or {}, res.artifacts or {}
    elif isinstance(res, dict): rm, ra = {k: v for k, v in res.items() if k != "artifacts"}, res.get("artifacts") if isinstance(res.get("artifacts"), dict) else {}
    else: return {}, {}, {}
    return ({str(k): nv for k, v in rm.items() if not isinstance(v, bool) and isinstance((nv := _normalize(v)), float)}, {str(k): _encode_artifact(v) for k, v in ra.items()}, dict(rm))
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
def _passes_threshold(m, rm, thr, fdims, baseline_score=None):
    if _is_failed_evaluation(rm): return False
    eff_thr = float(thr)
    if _is_finite_num(baseline_score) and float(baseline_score) > 1.5 and 0.0 < eff_thr < 1.0:
        eff_thr = float(baseline_score) * eff_thr
    for key in ("combined_score", "score"):
        if key in rm: return _is_finite_num(rm[key]) and float(rm[key]) >= eff_thr
    ex = set(fdims or ()) | {"error"}; nums = [v for k, v in m.items() if k not in ex and _is_finite_num(v)]
    return bool(nums) and (sum(nums) / len(nums)) >= eff_thr
def _validate_rel_path(rel):
    if not isinstance(rel, str) or not rel or "\x00" in rel: raise ValueError(f"invalid candidate file path: {rel!r}")
    norm = rel.replace("\\", "/")
    if norm.startswith("/") or os.path.isabs(norm): raise ValueError(f"absolute candidate file path rejected: {rel!r}")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or ":" in parts[0]: raise ValueError(f"candidate file path escapes staging dir: {rel!r}")
    return "/".join(parts)
def _pick_entrypoint(staged_rels, requested):
    if requested:
        norm = _validate_rel_path(requested)
        return norm
    for preferred in ("main.py", "solution.py"):
        if preferred in staged_rels: return preferred
    return sorted(staged_rels)[0] if staged_rels else ""
def _child_rusage():
    if resource is None: return (0.0, 0)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    rss = int(ru.ru_maxrss)
    if sys.platform != "darwin": rss *= 1024
    return ((ru.ru_utime + ru.ru_stime) * 1_000_000.0, rss)
def _extract_primary_score(m, rm, fdims, failed):
    if "combined_score" in rm:
        return (float(rm["combined_score"]), False) if _is_finite_num(rm["combined_score"]) else (None, True)
    if not failed:
        if "score" in rm:
            return (float(rm["score"]), False) if _is_finite_num(rm["score"]) else (None, True)
        if m:
            ex = set(fdims or ()) | {"error"}; nums = [v for k, v in m.items() if k not in ex and _is_finite_num(v)]
            if nums: return (sum(nums) / len(nums), False)
    return (None, False)
def _resolve_baseline_target(base_dir, preferred_ep, suffix):
    if preferred_ep:
        cand = os.path.join(base_dir, preferred_ep)
        if os.path.isfile(cand): return cand
    for name in ("main.py", "solution.py", f"candidate{suffix}"):
        cand = os.path.join(base_dir, name)
        if os.path.isfile(cand): return cand
    found = []
    for root, _, files in os.walk(base_dir):
        for fn in sorted(files):
            if fn.endswith(suffix) or fn.endswith(".py"):
                found.append(os.path.join(root, fn))
    return sorted(found)[0] if found else None
def _eval_once_for_abba(mod, target_p, target_dir, cascade, thrs, fdims, eargs, baseline_score):
    prev_dir = os.environ.get("BRACHIS_CANDIDATE_DIR")
    prev_legacy = os.environ.get("EVOLVE_CANDIDATE_DIR")
    os.environ["BRACHIS_CANDIDATE_DIR"] = os.environ["EVOLVE_CANDIDATE_DIR"] = target_dir
    try:
        lm, lrm, lfailed = {}, {}, False
        if cascade and callable(getattr(mod, "evaluate_stage1", None)):
            stages = [n for n in ("evaluate_stage1", "evaluate_stage2", "evaluate_stage3") if callable(getattr(mod, n, None))]
            for i, name in enumerate(stages):
                fn = getattr(mod, name); kw = _resolve_kwargs(fn, eargs)
                sm, _, r0 = _unpack_result(fn(target_p, **kw))
                if i == 0: lm.update(sm); lrm.update(r0); sf = _is_failed_evaluation(r0)
                else: lm, lrm, sf = _merge_stage_metrics(lm, lrm, sm, r0, fdims)
                if sf: lfailed = True; break
                if i < len(stages) - 1 and (i >= len(thrs) or not _passes_threshold(lm, lrm, float(thrs[i]), fdims, baseline_score)):
                    break
        elif callable(getattr(mod, "evaluate", None)):
            fn = mod.evaluate; kw = _resolve_kwargs(fn, eargs)
            sm, _, r0 = _unpack_result(fn(target_p, **kw)); lm.update(sm); lrm.update(r0)
            lfailed = _is_failed_evaluation(r0)
        sc, bad = _extract_primary_score(lm, lrm, fdims, lfailed)
        return sc if (not lfailed and not bad and not _is_failed_evaluation(lrm) and sc is not None) else None
    except Exception:
        return None
    finally:
        if prev_dir is None: os.environ.pop("BRACHIS_CANDIDATE_DIR", None)
        else: os.environ["BRACHIS_CANDIDATE_DIR"] = prev_dir
        if prev_legacy is None: os.environ.pop("EVOLVE_CANDIDATE_DIR", None)
        else: os.environ["EVOLVE_CANDIDATE_DIR"] = prev_legacy
def _main():
    req = json.loads(sys.stdin.read())
    ef, code, suffix, wt = req["evaluator_file"], req.get("code", ""), req.get("suffix", ".py"), req.get("worktree_path")
    ws_dir = req.get("workspace_dir") or wt or os.getcwd()
    cfiles = req.get("candidate_files") or {}
    cdir_in = req.get("candidate_dir")
    ep_req = req.get("entrypoint_path")
    cascade, thrs, fdims = bool(req.get("cascade", True)), req.get("cascade_thresholds", []), req.get("feature_dimensions", [])
    fast_tier = bool(req.get("fast_tier", False))
    req_max_stages = req.get("max_stages")
    baseline_score = req.get("baseline_score")
    paired_baseline_dir = req.get("paired_baseline_dir")
    paired_abba_repeats = int(req.get("paired_abba_repeats") or 0)
    raw_max_abba = req.get("max_abba_pairs")
    max_abba_pairs = 15 if raw_max_abba is None else max(0, int(raw_max_abba or 0))
    raw_eb_alpha = req.get("hedged_eb_alpha")
    hedged_eb_alpha = float(raw_eb_alpha) if _is_finite_num(raw_eb_alpha) and 0.0 < float(raw_eb_alpha) < 1.0 else 0.05
    raw_min_paired = req.get("min_paired_samples")
    min_paired_samples = max(2, int(raw_min_paired)) if _is_finite_num(raw_min_paired) else 2
    raw_req_e = req.get("required_e_threshold")
    req_e_thresh = min(1e6, float(raw_req_e)) if _is_finite_num(raw_req_e) and float(raw_req_e) > 0.0 else 0.0
    paired_baseline_ep = req.get("paired_baseline_entrypoint")
    eargs = req.get("evaluator_args") or {}
    enable_artifacts = bool(req.get("enable_artifacts", os.environ.get("ENABLE_ARTIFACTS", "true").lower() == "true"))
    so, se, m, rm, art = io.StringIO(), io.StringIO(), {}, {}, {}
    err = tb = tmp = stage_dir = None; stg = 0; total_stages = 1; cascade_stopped = False; stop_reason = None
    failed = False; exc_raised = False; eval_invocations = 0; runtime_entries = []
    saved_env = {k: os.environ.get(k) for k in ("BRACHIS_CANDIDATE_DIR", "BRACHIS_CANDIDATE_FILES", "BRACHIS_WORKSPACE_DIR", "BRACHIS_BASELINE_DIR", "EVOLVE_CANDIDATE_DIR", "EVOLVE_CANDIDATE_FILES", "EVOLVE_WORKSPACE_DIR", "EVOLVE_BASELINE_DIR")}
    if paired_baseline_dir:
        os.environ["BRACHIS_BASELINE_DIR"] = os.environ["EVOLVE_BASELINE_DIR"] = str(paired_baseline_dir)
    t0 = time.perf_counter(); ru0, rss0 = _child_rusage()
    try:
        if cdir_in and os.path.isdir(cdir_in):
            staged_rels = [_validate_rel_path(p) for p in (req.get("staged_files") or [])]
            ep = _pick_entrypoint(staged_rels, ep_req)
            target_path = os.path.join(cdir_in, ep) if ep else cdir_in
            real_base = os.path.realpath(cdir_in); real_t = os.path.realpath(target_path)
            if os.path.commonpath([real_base, real_t]) != real_base: raise ValueError("entrypoint escapes candidate_dir")
            os.environ["BRACHIS_CANDIDATE_DIR"] = os.environ["EVOLVE_CANDIDATE_DIR"] = cdir_in
            os.environ["BRACHIS_CANDIDATE_FILES"] = os.environ["EVOLVE_CANDIDATE_FILES"] = json.dumps(sorted(staged_rels))
            os.environ["BRACHIS_WORKSPACE_DIR"] = os.environ["EVOLVE_WORKSPACE_DIR"] = ws_dir
        elif isinstance(cfiles, dict) and cfiles:
            stage_dir = tempfile.mkdtemp(prefix="evolve_cand_", dir=wt if (wt and os.path.isdir(wt)) else None)
            real_stage = os.path.realpath(stage_dir)
            staged_rels = []
            for rel_k, content in cfiles.items():
                norm_rel = _validate_rel_path(rel_k)
                dest = os.path.join(stage_dir, norm_rel)
                real_dest = os.path.realpath(dest)
                if os.path.commonpath([real_stage, real_dest]) != real_stage: raise ValueError(f"candidate file escapes stage_dir: {rel_k!r}")
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "w", encoding="utf-8") as f: f.write(content)
                os.chmod(dest, 0o644)
                staged_rels.append(norm_rel)
            ep = _pick_entrypoint(staged_rels, ep_req)
            target_path = os.path.join(stage_dir, ep)
            os.environ["BRACHIS_CANDIDATE_DIR"] = os.environ["EVOLVE_CANDIDATE_DIR"] = stage_dir
            os.environ["BRACHIS_CANDIDATE_FILES"] = os.environ["EVOLVE_CANDIDATE_FILES"] = json.dumps(sorted(staged_rels))
            os.environ["BRACHIS_WORKSPACE_DIR"] = os.environ["EVOLVE_WORKSPACE_DIR"] = ws_dir
        else:
            fd, tmp = tempfile.mkstemp(suffix=suffix, dir=wt if (wt and os.path.isdir(wt)) else None)
            with os.fdopen(fd, "w", encoding="utf-8") as f: f.write(code)
            os.chmod(tmp, 0o644)
            target_path = tmp
            os.environ["BRACHIS_CANDIDATE_DIR"] = os.environ["EVOLVE_CANDIDATE_DIR"] = os.path.dirname(tmp)
            os.environ["BRACHIS_CANDIDATE_FILES"] = os.environ["EVOLVE_CANDIDATE_FILES"] = json.dumps([os.path.basename(tmp)])
            os.environ["BRACHIS_WORKSPACE_DIR"] = os.environ["EVOLVE_WORKSPACE_DIR"] = ws_dir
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
                total_stages = len(stages)
                max_stages = int(req_max_stages) if _is_finite_num(req_max_stages) and int(req_max_stages) > 0 else (1 if fast_tier else len(stages))
                max_stages = min(max_stages, len(stages))
                for i, name in enumerate(stages[:max_stages]):
                    stg = i + 1; eval_invocations += 1
                    fn = getattr(mod, name)
                    kw = _resolve_kwargs(fn, eargs)
                    try: res = fn(target_path, **kw)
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
                        s1_score = r0.get("combined_score", sm.get("combined_score", r0.get("score")))
                        if _is_finite_num(s1_score):
                            rm.setdefault("proxy_score", float(s1_score))
                            m.setdefault("proxy_score", float(s1_score))
                    else:
                        m, rm, stg_failed = _merge_stage_metrics(m, rm, sm, r0, fdims)
                    if stg_failed: failed = True
                    art.update(sa)
                    if i < len(stages) - 1:
                        if i + 1 >= max_stages or stg_failed or i >= len(thrs) or not _passes_threshold(m, rm, float(thrs[i]), fdims, baseline_score):
                            art["cascade_stopped_at"] = name
                            cascade_stopped = True
                            stop_reason = f"cascade_stopped_at_{name}"
                            break
                    elif stg_failed:
                        art["cascade_stopped_at"] = name
                        stop_reason = f"stage_failed_at_{name}"
                        break
            elif callable(getattr(mod, "evaluate", None)):
                stg = 1; total_stages = 1; eval_invocations += 1; fn = mod.evaluate; kw = _resolve_kwargs(fn, eargs)
                sm, sa, r0 = _unpack_result(fn(target_path, **kw)); m.update(sm); rm.update(r0); art.update(sa)
            else: raise AttributeError("evaluator module defines neither evaluate() nor evaluate_stage1()")
            # Engine-managed interleaved ABBA pairing on Full tier against live incumbent baseline.
            # Never skip via a noisy single-shot -4% cutoff; survive transient block failures cleanly.
            cand_dir_active = os.environ.get("BRACHIS_CANDIDATE_DIR") or os.path.dirname(target_path)
            if (not fast_tier and paired_abba_repeats > 0 and paired_baseline_dir and os.path.isdir(paired_baseline_dir)
                and not failed and not _is_failed_evaluation(rm)):
                init_primary, init_bad = _extract_primary_score(m, rm, fdims, failed)
                if not init_bad and init_primary is not None:
                    base_target = _resolve_baseline_target(paired_baseline_dir, paired_baseline_ep or ep_req, suffix)
                    if base_target:
                        c_samps, b_samps = [], []
                        abba_sign = -1.0 if (
                            "combined_score" not in rm and "score" not in rm
                            and any(k in rm or k in m for k in ("net_cpu_us", "cpu_us", "runtime_ms"))
                        ) else 1.0
                        min_blocks = max(paired_abba_repeats, (min_paired_samples + 1) // 2)
                        reject_thresh = 1.0 / max(hedged_eb_alpha, 1e-6)
                        promote_thresh = max(reject_thresh, req_e_thresh if req_e_thresh > 0.0 else 200.0)
                        if max_abba_pairs <= 0:
                            max_blocks = min_blocks
                        else:
                            # Align max_abba_pairs (pairs, 2 per ABBA block) with block count,
                            # expanding up to 32 blocks when online FDR requires a higher e-value.
                            base_max_blocks = max(min_blocks, (max_abba_pairs + 1) // 2)
                            if req_e_thresh > 0.0:
                                step_rate = math.log(1.0 + 0.9 * math.tanh(1.0))
                                needed_blocks = int(math.ceil(math.log(max(3.0 * promote_thresh, 3.0)) / step_rate)) + 2
                                max_blocks = min(32, max(base_max_blocks, needed_blocks))
                            else:
                                max_blocks = base_max_blocks
                        # Equal-weight 3-branch convex mixture betting martingale preserves exact
                        # E_0[M_t] = 1 and Ville's inequality while accelerating strong-effect stopping.
                        bet_lambdas = (0.4, 0.7, 0.9)
                        m_plus_b = [1.0, 1.0, 1.0]
                        m_minus_b = [1.0, 1.0, 1.0]
                        m_plus, m_minus = 1.0, 1.0
                        block_diffs, abs_diffs = [], []
                        def _py_median(vals):
                            sv = sorted(vals); nv = len(sv)
                            return sv[nv // 2] if nv % 2 == 1 else 0.5 * (sv[nv // 2 - 1] + sv[nv // 2])
                        for blk in range(max_blocks):
                            # One ABBA block yields 2 paired (cand, base) measurements: (B1, C1) and (C2, B2).
                            b1 = _eval_once_for_abba(mod, base_target, paired_baseline_dir, cascade, thrs, fdims, eargs, baseline_score)
                            c1 = _eval_once_for_abba(mod, target_path, cand_dir_active, cascade, thrs, fdims, eargs, baseline_score)
                            c2 = _eval_once_for_abba(mod, target_path, cand_dir_active, cascade, thrs, fdims, eargs, baseline_score)
                            b2 = _eval_once_for_abba(mod, base_target, paired_baseline_dir, cascade, thrs, fdims, eargs, baseline_score)
                            if None in (b1, c1, c2, b2):
                                break
                            c_samps.extend([c1, c2]); b_samps.extend([b1, b2])
                            eval_invocations += 4
                            d_b = abba_sign * ((c1 + c2) - (b1 + b2))
                            prior_med = _py_median(abs_diffs) if abs_diffs else 0.0
                            if len(block_diffs) >= 2:
                                d_med = _py_median(block_diffs)
                                prior_mad = _py_median([abs(v - d_med) for v in block_diffs])
                                s_b = max(prior_mad, 0.5 * prior_med)
                            else:
                                s_b = prior_med
                            if s_b <= 1e-9:
                                s_b = max(abs(d_b), 1e-9)
                            x_b = math.tanh(d_b / s_b)
                            for j, lam in enumerate(bet_lambdas):
                                m_plus_b[j] = min(1e100, max(1e-300, m_plus_b[j] * (1.0 + lam * x_b)))
                                m_minus_b[j] = min(1e100, max(1e-300, m_minus_b[j] * (1.0 - lam * x_b)))
                            m_plus = sum(m_plus_b) / len(bet_lambdas)
                            m_minus = sum(m_minus_b) / len(bet_lambdas)
                            block_diffs.append(d_b); abs_diffs.append(abs(d_b))
                            if blk + 1 >= min_blocks:
                                if m_minus >= reject_thresh or m_plus >= promote_thresh:
                                    break
                        if len(c_samps) >= 2 and len(c_samps) == len(b_samps):
                            rm["paired_candidate_samples"] = c_samps
                            rm["paired_baseline_samples"] = b_samps
                            rm["sequential_e_value"] = float(m_plus)
                            m["sequential_e_value"] = float(m_plus)
                            opt_stop = 1.0 if max_blocks > min_blocks else 0.0
                            rm["abba_optional_stopping"] = opt_stop
                            m["abba_optional_stopping"] = opt_stop
                            art["engine_paired_abba"] = f"blocks={len(c_samps)//2},pairs={len(c_samps)},e={m_plus:.3f}"
            import hashlib
            if tmp and os.path.isfile(tmp):
                try:
                    with open(tmp, "rb") as rf: r_raw = rf.read()
                    r_exec = bool(os.stat(tmp).st_mode & 0o111)
                    runtime_entries.append({
                        "relative_path": os.path.basename(tmp),
                        "file_kind": "executable" if r_exec else "regular",
                        "executable": r_exec,
                        "byte_len": len(r_raw),
                        "sha256": hashlib.sha256(r_raw).hexdigest(),
                    })
                except OSError:
                    pass
            elif (cdir_in or stage_dir) and cand_dir_active and os.path.isdir(cand_dir_active):
                for r_dp, r_dirs, r_fns in os.walk(cand_dir_active):
                    r_dirs[:] = [d for d in r_dirs if d not in (".git", "__pycache__", ".brachis")]
                    for r_fn in sorted(r_fns):
                        if r_fn.endswith(".pyc") or r_fn.startswith(".evolve_tmp_"): continue
                        r_fp = os.path.join(r_dp, r_fn)
                        if os.path.islink(r_fp) or not os.path.isfile(r_fp): continue
                        r_rel = os.path.relpath(r_fp, cand_dir_active).replace("\\", "/")
                        try:
                            with open(r_fp, "rb") as rf: r_raw = rf.read()
                            r_exec = bool(os.stat(r_fp).st_mode & 0o111)
                        except OSError:
                            continue
                        runtime_entries.append({
                            "relative_path": r_rel,
                            "file_kind": "executable" if r_exec else "regular",
                            "executable": r_exec,
                            "byte_len": len(r_raw),
                            "sha256": hashlib.sha256(r_raw).hexdigest(),
                        })
                runtime_entries.sort(key=lambda x: x["relative_path"])
    except Exception as exc:
        exc_raised = True; err, tb = f"{type(exc).__name__}: {exc}", traceback.format_exc()
    finally:
        for k, prev in saved_env.items():
            if prev is None: os.environ.pop(k, None)
            else: os.environ[k] = prev
        if tmp and os.path.exists(tmp):
            try: os.unlink(tmp)
            except OSError: pass
        if stage_dir and os.path.exists(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)
    wall_time_us = max(0, int((time.perf_counter() - t0) * 1_000_000.0))
    ru1, rss1 = _child_rusage()
    child_cpu_us = max(0, int(ru1 - ru0))
    child_max_rss_bytes = max(rss0, rss1)
    extra = {k: _normalize(rm[k]) for k in _TELEMETRY_KEYS if k in rm}
    raw_err_msg = _extract_error_msg(rm, art)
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
        "extra_telemetry": extra, "wall_time_us": wall_time_us, "child_cpu_us": child_cpu_us, "child_max_rss_bytes": child_max_rss_bytes,
        "captured_stdout": so.getvalue(), "captured_stderr": se.getvalue(), "traceback": tb, "stage_reached": stg,
        "total_stages": total_stages, "cascade_stopped": cascade_stopped, "stop_reason": stop_reason,
        "evaluator_invocations": eval_invocations, "runtime_entries": runtime_entries,
        "exception_raised": exc_raised,
        "error_message": err or ("non-finite primary score" if bad_cs else ((raw_err_msg or "evaluation reported failure flag") if efail else None)),
    }))
if __name__ == "__main__": _main()"#;

#[derive(Debug, Serialize)]
pub(crate) struct BridgeRequest<'a> {
    pub evaluator_file: &'a str,
    pub code: &'a str,
    pub suffix: &'a str,
    pub cascade: bool,
    pub fast_tier: bool,
    pub max_stages: usize,
    pub cascade_thresholds: &'a [f64],
    pub baseline_score: Option<f64>,
    pub paired_baseline_dir: Option<&'a str>,
    pub paired_abba_repeats: usize,
    pub paired_baseline_entrypoint: Option<&'a str>,
    pub feature_dimensions: &'a [String],
    pub worktree_path: Option<&'a str>,
    pub workspace_dir: Option<&'a str>,
    pub candidate_files: &'a BTreeMap<String, String>,
    pub candidate_dir: Option<&'a str>,
    pub staged_files: &'a [String],
    pub entrypoint_path: Option<&'a str>,
    pub evaluator_args: &'a BTreeMap<String, serde_json::Value>,
    pub enable_artifacts: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct ExtendedBridgeRequest<'a> {
    #[serde(flatten)]
    pub base: BridgeRequest<'a>,
    pub max_abba_pairs: usize,
    pub hedged_eb_alpha: f64,
    pub min_paired_samples: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_e_threshold: Option<f64>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct BridgeResponse {
    pub ok: bool,
    pub primary_score: Option<f64>,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
    #[serde(default)]
    pub artifacts: BTreeMap<String, String>,
    #[serde(default)]
    pub extra_telemetry: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub wall_time_us: Option<u64>,
    #[serde(default)]
    pub child_cpu_us: Option<u64>,
    #[serde(default)]
    pub child_max_rss_bytes: Option<u64>,
    #[serde(default)]
    pub captured_stdout: String,
    #[serde(default)]
    pub captured_stderr: String,
    pub traceback: Option<String>,
    pub error_message: Option<String>,
    #[serde(default)]
    pub stage_reached: usize,
    #[serde(default)]
    pub total_stages: usize,
    #[serde(default)]
    pub cascade_stopped: bool,
    #[serde(default)]
    pub stop_reason: Option<String>,
    #[serde(default)]
    pub evaluator_invocations: usize,
    #[serde(default)]
    pub runtime_entries: Vec<crate::eval::manifest::ManifestEntry>,
    #[serde(default)]
    pub exception_raised: bool,
}

/// Validates a candidate relative path so it cannot escape its staging directory.
pub fn validate_candidate_rel_path(rel_path: &str) -> Result<String> {
    if rel_path.is_empty() || rel_path.contains('\0') {
        return Err(BrachisError::Validation(format!(
            "invalid candidate file path: {rel_path:?}"
        )));
    }
    let normalized = rel_path.replace('\\', "/");
    if normalized.starts_with('/') || Path::new(&normalized).is_absolute() {
        return Err(BrachisError::Validation(format!(
            "absolute candidate file path rejected: {rel_path:?}"
        )));
    }
    let mut parts = Vec::new();
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                if parts.is_empty() && s.contains(':') {
                    return Err(BrachisError::Validation(format!(
                        "drive prefix rejected in candidate path: {rel_path:?}"
                    )));
                }
                parts.push(s.into_owned());
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(BrachisError::Validation(format!(
                    "candidate file path escapes staging dir: {rel_path:?}"
                )));
            }
        }
    }
    if parts.is_empty() {
        return Err(BrachisError::Validation(format!(
            "empty candidate file path: {rel_path:?}"
        )));
    }
    Ok(parts.join("/"))
}

/// Stages candidate files into a fresh temp directory with `0o644` permissions (used by Docker `:ro` mounts).
pub(crate) fn stage_candidate_files(
    candidate_files: &BTreeMap<String, String>,
    code: &str,
    suffix: &str,
    entrypoint_path: Option<&str>,
) -> Result<(PathBuf, Vec<String>, String)> {
    let dir = std::env::temp_dir().join(format!("evolve-stage-{}", uuid::Uuid::now_v7().simple()));
    fs::create_dir_all(&dir).map_err(|e| BrachisError::io_path(&dir, e))?;
    let mut staged = Vec::new();
    let result = (|| -> Result<String> {
        if candidate_files.is_empty() {
            let ext = if suffix.starts_with('.') {
                suffix.to_owned()
            } else {
                format!(".{suffix}")
            };
            let name = match entrypoint_path {
                Some(ep) if !ep.is_empty() => validate_candidate_rel_path(ep)?,
                _ => format!("candidate{ext}"),
            };
            let dest = dir.join(&name);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            }
            fs::write(&dest, code).map_err(|e| BrachisError::io_path(&dest, e))?;
            set_world_readable_mode(&dest);
            staged.push(name.clone());
            return Ok(name);
        }
        for (rel, content) in candidate_files {
            let norm = validate_candidate_rel_path(rel)?;
            let dest = dir.join(&norm);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            }
            fs::write(&dest, content).map_err(|e| BrachisError::io_path(&dest, e))?;
            set_world_readable_mode(&dest);
            staged.push(norm);
        }
        staged.sort();
        let ep = if let Some(req_ep) = entrypoint_path.filter(|s| !s.is_empty()) {
            validate_candidate_rel_path(req_ep)?
        } else if staged.iter().any(|p| p == "main.py") {
            "main.py".to_owned()
        } else if staged.iter().any(|p| p == "solution.py") {
            "solution.py".to_owned()
        } else {
            staged[0].clone()
        };
        Ok(ep)
    })();
    match result {
        Ok(ep) => Ok((dir, staged, ep)),
        Err(e) => {
            if let Err(rm_err) = fs::remove_dir_all(&dir) {
                tracing::debug!(path = %dir.display(), error = %rm_err, "failed to clean up staged candidate directory");
            }
            Err(e)
        }
    }
}

#[cfg(unix)]
fn set_world_readable_mode(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    if let Err(err) = fs::set_permissions(path, fs::Permissions::from_mode(0o644)) {
        tracing::debug!(path = %path.display(), error = %err, "failed to set 0644 permissions on staged file");
    }
}

#[cfg(not(unix))]
fn set_world_readable_mode(_path: &Path) {}

fn value_as_f64_map(v: &serde_json::Value) -> Option<BTreeMap<String, f64>> {
    let obj = v.as_object()?;
    let mut out = BTreeMap::new();
    for (k, val) in obj {
        if let Some(f) = val.as_f64().filter(|x| x.is_finite()) {
            out.insert(k.clone(), f);
        }
    }
    (!out.is_empty()).then_some(out)
}

fn value_as_f64_vec(v: &serde_json::Value) -> Option<Vec<f64>> {
    let arr = v.as_array()?;
    let out: Vec<f64> = arr
        .iter()
        .filter_map(|x| x.as_f64().filter(|f| f.is_finite()))
        .collect();
    (!out.is_empty()).then_some(out)
}

fn parse_artifact_json(
    artifacts: &BTreeMap<String, String>,
    key: &str,
) -> Option<serde_json::Value> {
    artifacts
        .get(key)
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
}

fn lookup_telemetry_value(
    extra: &BTreeMap<String, serde_json::Value>,
    artifacts: &BTreeMap<String, String>,
    key: &str,
) -> Option<serde_json::Value> {
    extra
        .get(key)
        .cloned()
        .or_else(|| parse_artifact_json(artifacts, key))
}

fn synthesize_hotspots(
    phase_breakdown_ms: &BTreeMap<String, f64>,
    extra: &BTreeMap<String, serde_json::Value>,
    artifacts: &BTreeMap<String, String>,
) -> Option<Vec<serde_json::Value>> {
    if let Some(val) = lookup_telemetry_value(extra, artifacts, "hotspots")
        && let Some(arr) = val.as_array()
        && !arr.is_empty()
    {
        return Some(
            arr.iter()
                .map(|item| {
                    let mut cloned = item.clone();
                    if let Some(obj) = cloned.as_object_mut() {
                        obj.entry("kind".to_owned())
                            .or_insert_with(|| serde_json::json!("code_function"));
                    }
                    cloned
                })
                .collect(),
        );
    }
    let ranked_from_map =
        |map: &BTreeMap<String, f64>, location: &str| -> Option<Vec<serde_json::Value>> {
            let mut rows: Vec<(&String, f64)> = map
                .iter()
                .filter(|(_, v)| v.is_finite() && **v >= 0.0)
                .map(|(k, v)| (k, *v))
                .collect();
            if rows.is_empty() {
                return None;
            }
            let total: f64 = rows.iter().map(|(_, ms)| *ms).sum();
            let denom = if total > 0.0 { total } else { 1.0 };
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            rows.truncate(5);
            Some(
                rows.into_iter()
                    .map(|(func, ms)| {
                        serde_json::json!({
                            "function": func,
                            "location": location,
                            "kind": "benchmark_bucket",
                            "pct_time": 100.0 * ms / denom,
                        })
                    })
                    .collect(),
            )
        };
    if let Some(h) = ranked_from_map(phase_breakdown_ms, "phase") {
        return Some(h);
    }
    if let Some(val) = lookup_telemetry_value(extra, artifacts, "slowest_synth") {
        if let Some(map) = value_as_f64_map(&val)
            && let Some(h) = ranked_from_map(&map, "slowest_synth")
        {
            return Some(h);
        }
        if let Some(arr) = val.as_array() {
            let mut rows = Vec::new();
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let name = obj
                        .get("name")
                        .or_else(|| obj.get("file"))
                        .or_else(|| obj.get("function"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("synth");
                    let ms = obj
                        .get("ms")
                        .or_else(|| obj.get("time_ms"))
                        .or_else(|| obj.get("latency_ms"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    if ms.is_finite() && ms >= 0.0 {
                        rows.push((name.to_owned(), ms));
                    }
                }
            }
            if !rows.is_empty() {
                let total: f64 = rows.iter().map(|(_, ms)| *ms).sum();
                let denom = if total > 0.0 { total } else { 1.0 };
                rows.sort_by(|a, b| b.1.total_cmp(&a.1));
                rows.truncate(5);
                return Some(
                    rows.into_iter()
                        .map(|(func, ms)| {
                            serde_json::json!({
                                "function": func,
                                "location": "slowest_synth",
                                "kind": "benchmark_bucket",
                                "pct_time": 100.0 * ms / denom,
                            })
                        })
                        .collect(),
                );
            }
        }
    }
    if let Some(val) = lookup_telemetry_value(extra, artifacts, "dev_per_file")
        && let Some(map) = value_as_f64_map(&val)
    {
        return ranked_from_map(&map, "dev_per_file");
    }
    None
}

/// Optional context controlling artifact inclusion and timing source when building an [`EvalReport`].
pub(crate) struct BridgeReportOptions<'a> {
    pub(crate) enable_artifacts: bool,
    pub(crate) sandbox_mode_label: &'a str,
    pub(crate) use_container_rusage: bool,
}

/// Converts a [`BridgeResponse`] and kernel timing metrics into an enriched [`EvalReport`].
pub(crate) fn build_bridge_report(
    candidate_id: CandidateId,
    tier: EvalTier,
    resp: BridgeResponse,
    timed: &TimedOutput,
    raw_stderr: String,
    opts: BridgeReportOptions<'_>,
) -> EvalReport {
    let BridgeReportOptions {
        enable_artifacts,
        sandbox_mode_label,
        use_container_rusage,
    } = opts;
    let status = if resp.ok && timed.succeeded() && resp.primary_score.is_some() {
        EvalStatus::Passed
    } else {
        EvalStatus::Failed
    };
    let combined_stderr = match (
        &resp.traceback,
        resp.captured_stderr.is_empty(),
        raw_stderr.is_empty(),
    ) {
        (Some(tb), true, true) => tb.clone(),
        (Some(tb), _, _) => format!("{}\n{}\n{tb}", resp.captured_stderr, raw_stderr)
            .trim()
            .to_owned(),
        (None, false, false) => format!("{}\n{}", resp.captured_stderr, raw_stderr),
        (None, false, true) => resp.captured_stderr,
        (None, true, _) => raw_stderr,
    };
    let artifacts = if enable_artifacts {
        resp.artifacts
    } else {
        BTreeMap::new()
    };
    let extra = &resp.extra_telemetry;

    let mut per_task_scores = BTreeMap::new();
    for key in ["per_task_scores", "case_scores", "bucket_scores"] {
        if let Some(val) = extra.get(key)
            && let Some(map) = value_as_f64_map(val)
        {
            for (k, v) in map {
                let canonical = k
                    .strip_prefix("synth:")
                    .map(|rest| format!("syn:{rest}"))
                    .unwrap_or(k);
                per_task_scores.entry(canonical).or_insert(v);
            }
        }
    }
    for (prefix, key) in [("dev:", "dev_per_file"), ("syn:", "syn_per_file")] {
        if let Some(val) = lookup_telemetry_value(extra, &artifacts, key)
            && let Some(map) = value_as_f64_map(&val)
        {
            for (name, ms) in map {
                if ms >= 0.0 {
                    let clean_name = name
                        .strip_prefix(prefix)
                        .or_else(|| {
                            (prefix == "syn:")
                                .then(|| name.strip_prefix("synth:"))
                                .flatten()
                        })
                        .unwrap_or(&name);
                    let prefixed = format!("{prefix}{clean_name}");
                    if !per_task_scores.contains_key(clean_name)
                        && !per_task_scores.contains_key(&prefixed)
                    {
                        per_task_scores.insert(prefixed, 1000.0 / ms.max(0.01));
                    }
                }
            }
        }
    }

    let mut phase_breakdown_ms = BTreeMap::new();
    for key in ["timing_ms", "phase_breakdown_ms"] {
        if let Some(val) = lookup_telemetry_value(extra, &artifacts, key)
            && let Some(map) = value_as_f64_map(&val)
        {
            for (name, ms) in map {
                if ms >= 0.0 {
                    phase_breakdown_ms.insert(name, ms);
                }
            }
        }
    }
    for key in [
        "null_entry_ms",
        "imports_only_ms",
        "compile_load_ms",
        "full_solve_ms",
    ] {
        let v = extra
            .get(key)
            .and_then(|x| x.as_f64())
            .or_else(|| resp.metrics.get(key).copied());
        if let Some(ms) = v.filter(|x| x.is_finite() && *x >= 0.0) {
            phase_breakdown_ms.entry(key.to_owned()).or_insert(ms);
        }
    }

    let compile_tax_ms = extra
        .get("compile_tax_ms")
        .and_then(|x| x.as_f64())
        .or_else(|| resp.metrics.get("compile_tax_ms").copied())
        .or_else(|| parse_artifact_json(&artifacts, "compile_tax_ms").and_then(|x| x.as_f64()))
        .or_else(|| phase_breakdown_ms.get("compile_load_ms").copied())
        .filter(|x| x.is_finite() && *x >= 0.0);

    let mut sample_stats = BTreeMap::new();
    for key in ["samples", "dev_passes", "paired_candidate_samples"] {
        if let Some(val) = lookup_telemetry_value(extra, &artifacts, key)
            && let Some(nums) = value_as_f64_vec(&val)
        {
            sample_stats.insert(key.to_owned(), compute_sample_stats(&nums));
        }
    }
    if !sample_stats.contains_key("samples")
        && let Some(paired_cand) = sample_stats.get("paired_candidate_samples").cloned()
    {
        sample_stats.insert("samples".to_owned(), paired_cand);
    }

    let null_model_delta = extra
        .get("null_model_delta")
        .and_then(|x| x.as_f64())
        .or_else(|| resp.metrics.get("null_model_delta").copied())
        .or_else(|| parse_artifact_json(&artifacts, "null_model_delta").and_then(|x| x.as_f64()))
        .filter(|x| x.is_finite());

    let effective_cpu_us = if use_container_rusage {
        resp.child_cpu_us
            .filter(|&u| u > 0)
            .or(resp.wall_time_us)
            .unwrap_or(timed.wall_time_us)
    } else {
        timed.total_cpu_us
    };
    let effective_rss_bytes = if use_container_rusage {
        resp.child_max_rss_bytes
            .filter(|&b| b > 0)
            .unwrap_or(timed.max_rss_bytes)
    } else {
        timed.max_rss_bytes
    };

    let effective_tier = if resp.cascade_stopped
        || (resp.total_stages > 1
            && resp.stage_reached > 0
            && resp.stage_reached < resp.total_stages)
    {
        if resp.stage_reached <= 1 {
            EvalTier::Smoke
        } else {
            EvalTier::Fast
        }
    } else {
        tier
    };

    let mut raw_json = serde_json::json!({
        "requested_tier": tier,
        "effective_tier": effective_tier,
        "stage_reached": resp.stage_reached,
        "total_stages": resp.total_stages,
        "cascade_stopped": resp.cascade_stopped,
        "stop_reason": resp.stop_reason,
        "evaluator_invocations": resp.evaluator_invocations,
        "runtime_entries": resp.runtime_entries,
        "total_cpu_us": effective_cpu_us,
        "max_rss_bytes": effective_rss_bytes,
        "sandbox_warning": timed.sandbox_warning,
        "sandbox_mode": sandbox_mode_label,
    });
    if let Some(rids) = extra.get("paired_round_ids")
        && let serde_json::Value::Object(ref mut map) = raw_json
    {
        map.insert("paired_round_ids".to_owned(), rids.clone());
    }
    if let Some(brids) = extra.get("paired_baseline_round_ids")
        && let serde_json::Value::Object(ref mut map) = raw_json
    {
        map.insert("paired_baseline_round_ids".to_owned(), brids.clone());
    }
    if let Some(aeh) = extra.get("actual_execution_hash")
        && let serde_json::Value::Object(ref mut map) = raw_json
    {
        map.insert("actual_execution_hash".to_owned(), aeh.clone());
    }
    if let Some(aee) = extra.get("actual_execution_entries")
        && let serde_json::Value::Object(ref mut map) = raw_json
    {
        map.insert("actual_execution_entries".to_owned(), aee.clone());
    }
    if let Some(hotspots) = synthesize_hotspots(&phase_breakdown_ms, extra, &artifacts)
        && let serde_json::Value::Object(ref mut map) = raw_json
    {
        map.insert("hotspots".to_owned(), serde_json::Value::Array(hotspots));
    }
    if use_container_rusage && let serde_json::Value::Object(ref mut map) = raw_json {
        map.insert(
            "container_wall_time_us".to_owned(),
            serde_json::json!(resp.wall_time_us),
        );
        map.insert(
            "container_child_cpu_us".to_owned(),
            serde_json::json!(resp.child_cpu_us),
        );
    }

    let mut integrity = IntegrityChecks::default();
    if let Some(delta) = null_model_delta {
        integrity.null_model_delta = Some(delta);
    }

    let runtime_ms = Some(effective_cpu_us as f64 / 1000.0);
    let duration_ms = if use_container_rusage {
        resp.wall_time_us.unwrap_or(timed.wall_time_us) / 1000
    } else {
        timed.wall_time_us / 1000
    };

    let proxy_stage_score = extra
        .get("proxy_score")
        .and_then(|x| x.as_f64())
        .or_else(|| resp.metrics.get("proxy_score").copied())
        .filter(|x| x.is_finite());

    let paired_baseline_samples =
        lookup_telemetry_value(extra, &artifacts, "paired_baseline_samples")
            .or_else(|| lookup_telemetry_value(extra, &artifacts, "baseline_samples"))
            .and_then(|v| value_as_f64_vec(&v))
            .unwrap_or_default();

    let inst_telemetry =
        crate::eval::bridge_telemetry::extract_instance_telemetry(extra, &artifacts);

    EvalReport {
        candidate_id,
        status,
        tier: effective_tier,
        primary_score: resp.primary_score,
        measurements: MeasurementTensor {
            scalar_scores: resp.metrics,
            per_task_scores,
            sample_stats,
            runtime_ms,
            cost_usd: None,
            artifacts: artifacts.clone(),
            phase_breakdown_ms,
            compile_tax_ms,
            proxy_stage_score,
            paired_baseline_samples,
            per_instance_cost_ms: inst_telemetry.per_instance_cost_ms,
            instance_features: inst_telemetry.instance_features,
            instance_feature_names: inst_telemetry.instance_feature_names,
        },
        evidence: EvalEvidence {
            stdout: resp.captured_stdout,
            stderr: combined_stderr,
            trace_summary: resp.traceback.as_ref().map(|_| {
                resp.error_message
                    .clone()
                    .unwrap_or_else(|| "python evaluation exception".into())
            }),
            artifacts,
            raw_json: Some(raw_json),
        },
        integrity,
        duration_ms,
        evaluated_at: Utc::now(),
        error_message: resp.error_message,
    }
}

pub(crate) fn cancelled_report(
    candidate_id: CandidateId,
    tier: EvalTier,
    timed: &TimedOutput,
    stdout: &str,
    stderr: &str,
    label: &str,
) -> EvalReport {
    EvalReport {
        candidate_id,
        status: EvalStatus::Failed,
        tier,
        primary_score: None,
        measurements: MeasurementTensor::default(),
        evidence: EvalEvidence {
            stdout: stdout.to_owned(),
            stderr: stderr.to_owned(),
            ..EvalEvidence::default()
        },
        integrity: IntegrityChecks::default(),
        duration_ms: timed.wall_time_us / 1000,
        evaluated_at: Utc::now(),
        error_message: Some(format!("{label} cancelled")),
    }
}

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
    pub cancel_flag: Option<Arc<AtomicBool>>,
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
            cancel_flag: None,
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
        let ext_req = ExtendedBridgeRequest {
            base: req,
            max_abba_pairs: self.max_abba_pairs.unwrap_or(0),
            hedged_eb_alpha: self.hedged_eb_alpha,
            min_paired_samples: self.min_paired_samples,
            required_e_threshold: self.required_e_threshold,
        };
        let py_args = self.python_args();
        let stdin_bytes = serde_json::to_vec(&ext_req)?;
        let enable_art_env = if self.enable_artifacts {
            "true"
        } else {
            "false"
        };

        for attempt in 0..=self.max_retries {
            let mut spec = ProcessSpec::new(self.python_bin.clone(), py_args.clone());
            spec.cwd = worktree_path
                .map(Path::to_path_buf)
                .or_else(|| eval_abs.parent().map(Path::to_path_buf));
            spec.env
                .push(("ENABLE_ARTIFACTS".into(), enable_art_env.into()));
            spec.stdin_bytes = Some(stdin_bytes.clone());
            spec.timeout = self.timeout;
            spec.max_memory_bytes = self.memory_limit_mb.map(|m| m.saturating_mul(1024 * 1024));
            spec.rlimits.nproc = self.max_processes.map(u64::from);
            spec.cancel_flag = self.cancel_flag.clone();
            spec.sandbox = self.sandbox.as_ref().map(|p| {
                let mut dirs = vec![std::env::temp_dir()];
                if let Some(wt) = worktree_path {
                    dirs.push(wt.to_path_buf());
                }
                p.with_writable_dirs(&dirs)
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

        let err_files = BTreeMap::from([
            ("main.py".to_owned(), "# EXACT_ERR\n".to_owned()),
            ("pkg/helper.py".to_owned(), "y = 2\n".to_owned()),
        ]);
        let er = bridge
            .evaluate_files(
                CandidateId::new(),
                "",
                &err_files,
                Some("main.py"),
                Some(&dir),
                EvalTier::Full,
            )
            .await
            .expect("err eval");
        assert_eq!(er.status, EvalStatus::Failed);
        assert_eq!(er.error_message.as_deref(), Some("ZeroDivisionError: boom"));

        let art_err_files = BTreeMap::from([
            ("main.py".to_owned(), "# ART_ERR\n".to_owned()),
            ("pkg/helper.py".to_owned(), "y = 2\n".to_owned()),
        ]);
        let aer = bridge
            .evaluate_files(
                CandidateId::new(),
                "",
                &art_err_files,
                Some("main.py"),
                Some(&dir),
                EvalTier::Full,
            )
            .await
            .expect("art err eval");
        assert_eq!(aer.status, EvalStatus::Failed);
        assert_eq!(aer.error_message.as_deref(), Some("bad input shape"));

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
            .with_sequential_abba_config(15, 0.05, 2)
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
            seq_e >= 514.34,
            "expected 3-branch mixture to clear e-LOND 514.34 threshold, got e={seq_e} pairs={pairs}"
        );
        assert!(
            pairs <= 24,
            "expected low-variance 7.8x speedup to stop early in <=12 blocks (24 pairs), got {pairs}"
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
            (4..=16).contains(&slow_pairs),
            "expected calibrated futility stop in 2-8 ABBA blocks (4-16 pairs), got {slow_pairs}"
        );
        assert!(
            slow_rep.measurements.scalar_scores["sequential_e_value"] < 0.05,
            "expected regression sequential_e_value < 0.05, got {}",
            slow_rep.measurements.scalar_scores["sequential_e_value"]
        );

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

        // Monte Carlo null check: heavy-tailed exchangeable log-normal null must obey Ville bound.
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
        let median = |vals: &[f64]| -> f64 {
            let mut sv = vals.to_vec();
            sv.sort_by(f64::total_cmp);
            let n = sv.len();
            if n % 2 == 1 {
                sv[n / 2]
            } else {
                0.5 * (sv[n / 2 - 1] + sv[n / 2])
            }
        };
        let trials = 600usize;
        let false_hits = (0..trials)
            .filter(|_| {
                let lambdas = [0.4, 0.7, 0.9];
                let mut m_plus_b = [1.0f64; 3];
                let (mut diffs, mut abs_d) = (Vec::new(), Vec::new());
                for _ in 0..24 {
                    let b1 = (2.2 * next_norm()).exp();
                    let c1 = (2.2 * next_norm()).exp();
                    let c2 = (2.2 * next_norm()).exp();
                    let b2 = (2.2 * next_norm()).exp();
                    let d = (c1 + c2) - (b1 + b2);
                    let prior_med = if abs_d.is_empty() {
                        0.0
                    } else {
                        median(&abs_d)
                    };
                    let mut s_b = if diffs.len() >= 2 {
                        let d_med = median(&diffs);
                        let mad: Vec<f64> = diffs.iter().map(|v| (v - d_med).abs()).collect();
                        median(&mad).max(0.5 * prior_med)
                    } else {
                        prior_med
                    };
                    if s_b <= 1e-9 {
                        s_b = d.abs().max(1e-9);
                    }
                    let x = (d / s_b).tanh();
                    for j in 0..3 {
                        m_plus_b[j] = (m_plus_b[j] * (1.0 + lambdas[j] * x)).clamp(1e-300, 1e100);
                    }
                    let m_plus = (m_plus_b[0] + m_plus_b[1] + m_plus_b[2]) / 3.0;
                    diffs.push(d);
                    abs_d.push(d.abs());
                    if m_plus >= 20.0 {
                        return true;
                    }
                }
                false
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
            PYTHON_BRIDGE_SCRIPT
                .contains("if m_minus >= reject_thresh or m_plus >= promote_thresh:"),
            "calibrated futility and promotion early-stop guards must remain active"
        );
    }
}
