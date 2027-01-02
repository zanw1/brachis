import contextlib
import dataclasses
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
import types

try:
    import resource
except Exception:
    resource = None

_TELEMETRY_KEYS = (
    "per_task_scores",
    "case_scores",
    "bucket_scores",
    "timing_ms",
    "phase_breakdown_ms",
    "compile_load_ms",
    "compile_tax_ms",
    "null_entry_ms",
    "imports_only_ms",
    "full_solve_ms",
    "hotspots",
    "samples",
    "null_model_delta",
    "slowest_synth",
    "dev_per_file",
    "syn_per_file",
    "dev_passes",
    "proxy_score",
    "paired_baseline_samples",
    "baseline_samples",
    "paired_candidate_samples",
    "per_instance_cost_ms",
    "instance_features",
    "instance_feature_names",
    "authored_code_ratio",
    "paired_round_ids",
    "paired_baseline_round_ids",
    "actual_execution_hash",
    "actual_execution_entries",
    "sequential_e_value",
    "futility_e_value",
    "abba_optional_stopping",
    "abba_administrative_stop",
    "abba_block_secs",
    "abba_futility_stop",
    "abba_polarities",
    "timed_out_mid_block",
    "output_digest",
    "answer_sha256",
    "deterministic_outputs",
    "shape_samples",
    "metamorphic_pairs",
    "held_out_split",
    "determinism_samples",
    "repeat_runs",
    "expected_per_task_scores",
    "reference_scores",
)

_MINIMIZE_ABBA_KEYS = (
    "net_cpu_us",
    "cpu_us",
    "runtime_ms",
    "solve_ms",
    "total_ms",
    "elapsed_ms",
    "wall_ms",
    "median_ms",
    "latency_ms",
)

_AKELLY_MAX_LAMBDA = 0.90
_AKELLY_VARIANCE_EPS = 1e-4


def _install_openevolve_shim():
    if "openevolve.evaluation_result" in sys.modules:
        return
    try:
        import openevolve.evaluation_result  # noqa: F401
        return
    except Exception:
        pass
    pkg = types.ModuleType("openevolve")
    pkg.__path__ = []
    ev_mod = types.ModuleType("openevolve.evaluation_result")

    @dataclasses.dataclass
    class EvaluationResult:
        metrics: dict
        artifacts: dict = dataclasses.field(default_factory=dict)

        @classmethod
        def from_dict(cls, metrics):
            return cls(metrics=dict(metrics))

        def to_dict(self):
            return dict(self.metrics)

        def has_artifacts(self):
            return bool(self.artifacts)

        def get_artifact_keys(self):
            return list(self.artifacts.keys())

        def get_artifact_size(self, key):
            if key not in self.artifacts:
                return 0
            val = self.artifacts[key]
            if isinstance(val, (bytes, bytearray)):
                return len(val)
            return len(str(val).encode("utf-8"))

        def get_total_artifact_size(self):
            return sum(self.get_artifact_size(k) for k in self.artifacts.keys())

    ev_mod.EvaluationResult = EvaluationResult
    pkg.evaluation_result = ev_mod
    sys.modules["openevolve"] = pkg
    sys.modules["openevolve.evaluation_result"] = ev_mod


def _normalize(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    if hasattr(v, "item"):
        try:
            return _normalize(v.item())
        except Exception:
            pass
    if isinstance(v, dict):
        return {str(k): _normalize(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_normalize(x) for x in v]
    return str(v)


def _is_finite_num(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _is_failed_evaluation(rm):
    if not isinstance(rm, dict) or not rm:
        return True
    if rm.get("timeout") is True:
        return True
    for sf in ("stage1_passed", "stage2_passed", "stage3_passed"):
        if sf in rm:
            fv = rm[sf]
            if fv is False or (
                isinstance(fv, (int, float)) and not isinstance(fv, bool) and fv == 0
            ):
                return True
    if "error" in rm and rm["error"] is not None:
        ev = rm["error"]
        if isinstance(ev, bool):
            if ev:
                return True
        elif not isinstance(ev, (int, float)):
            return True
        else:
            try:
                fe = float(ev)
            except (ValueError, TypeError, OverflowError):
                return True
            if not math.isfinite(fe) or fe != 0.0:
                return True
            has_other = any(
                k != "error"
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
                and v == v
                for k, v in rm.items()
            )
            if not has_other:
                return True
    return False


def _extract_error_msg(rm, art):
    for src in (rm, art):
        if isinstance(src, dict) and src.get("error") is not None:
            ev = src["error"]
            if isinstance(ev, str) and ev.strip():
                return ev.strip()
            if isinstance(ev, bool) and ev:
                return "evaluation reported error=True"
    return None


def _failure_combined_score(pm, rm=None, fdims=None):
    rm = rm if isinstance(rm, dict) else {}
    p = rm.get("combined_score", pm.get("combined_score"))
    if _is_finite_num(p):
        return float("-inf") if float(p) < 0.0 else 0.0
    ex = set(fdims or ()) | {"error"}
    nums = [float(v) for k, v in pm.items() if k not in ex and _is_finite_num(v)]
    if nums and (sum(nums) / len(nums)) < 0.0:
        return float("-inf")
    return 0.0


def _resolve_kwargs(fn, eargs):
    if not isinstance(eargs, dict) or not eargs:
        return {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    params = list(sig.parameters.values())
    first_pos = (
        params[0].name
        if params
        and params[0].kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        else None
    )
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return {k: v for k, v in eargs.items() if k != first_pos}
    allowed = {
        p.name
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        and p.name != first_pos
    }
    return {k: v for k, v in eargs.items() if k in allowed}


def _encode_artifact(v):
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, (dict, list, tuple)):
        try:
            return json.dumps(_normalize(v))
        except Exception:
            return str(v)
    return str(v)


def _unpack_result(res):
    if hasattr(res, "metrics") and hasattr(res, "artifacts"):
        rm, ra = res.metrics or {}, res.artifacts or {}
    elif isinstance(res, dict):
        rm = {k: v for k, v in res.items() if k != "artifacts"}
        ra = res.get("artifacts") if isinstance(res.get("artifacts"), dict) else {}
    else:
        return {}, {}, {}
    metrics = {}
    for k, v in rm.items():
        if not isinstance(v, bool):
            nv = _normalize(v)
            if isinstance(nv, float):
                metrics[str(k)] = nv
    arts = {str(k): _encode_artifact(v) for k, v in ra.items()}
    return metrics, arts, dict(rm)


def _merge_stage_metrics(prior_m, prior_rm, sm, r0, fdims):
    m = dict(prior_m)
    rm = dict(prior_rm)
    for k, v in sm.items():
        if k != "error":
            m[k] = v
    for k, v in r0.items():
        if k != "error":
            rm[k] = v
    if _is_failed_evaluation(r0):
        if "error" in r0 and r0["error"] is not None:
            rm["error"] = r0["error"]
            if _is_finite_num(r0["error"]):
                m["error"] = float(r0["error"])
        else:
            rm.setdefault("error", 0.0)
        sc = r0.get("combined_score")
        has_valid_sc = "combined_score" in r0 and _is_finite_num(sc)
        if not has_valid_sc:
            fc = _failure_combined_score(prior_m, prior_rm, fdims)
            if math.isfinite(fc):
                m["combined_score"] = rm["combined_score"] = fc
            else:
                m.pop("combined_score", None)
                rm["combined_score"] = float("-inf")
        return m, rm, True
    return m, rm, False


def _passes_threshold(m, rm, thr, fdims, baseline_score=None):
    if _is_failed_evaluation(rm):
        return False
    eff_thr = float(thr)
    if _is_finite_num(baseline_score) and float(baseline_score) > 1.5 and 0.0 < eff_thr < 1.0:
        eff_thr = float(baseline_score) * eff_thr
    for key in ("combined_score", "score"):
        if key in rm:
            return _is_finite_num(rm[key]) and float(rm[key]) >= eff_thr
    ex = set(fdims or ()) | {"error"}
    nums = [v for k, v in m.items() if k not in ex and _is_finite_num(v)]
    return bool(nums) and (sum(nums) / len(nums)) >= eff_thr


def _validate_rel_path(rel):
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise ValueError(f"invalid candidate file path: {rel!r}")
    norm = rel.replace("\\", "/")
    if norm.startswith("/") or os.path.isabs(norm):
        raise ValueError(f"absolute candidate file path rejected: {rel!r}")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or ":" in parts[0]:
        raise ValueError(f"candidate file path escapes staging dir: {rel!r}")
    return "/".join(parts)


def _pick_entrypoint(staged_rels, requested):
    if requested:
        return _validate_rel_path(requested)
    for preferred in ("main.py", "solution.py"):
        if preferred in staged_rels:
            return preferred
    return sorted(staged_rels)[0] if staged_rels else ""


def _child_rusage():
    if resource is None:
        return (0.0, 0)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    rss = int(ru.ru_maxrss)
    if sys.platform != "darwin":
        rss *= 1024
    return ((ru.ru_utime + ru.ru_stime) * 1_000_000.0, rss)


def _extract_primary_score(m, rm, fdims, failed):
    if "combined_score" in rm:
        if _is_finite_num(rm["combined_score"]):
            return (float(rm["combined_score"]), False)
        return (None, True)
    if not failed:
        if "score" in rm:
            if _is_finite_num(rm["score"]):
                return (float(rm["score"]), False)
            return (None, True)
        if m:
            ex = set(fdims or ()) | {"error"}
            nums = [v for k, v in m.items() if k not in ex and _is_finite_num(v)]
            if nums:
                return (sum(nums) / len(nums), False)
    return (None, False)


def _resolve_baseline_target(base_dir, preferred_ep, suffix):
    if preferred_ep:
        cand = os.path.join(base_dir, preferred_ep)
        if os.path.isfile(cand):
            return cand
    for name in ("main.py", "solution.py", f"candidate{suffix}"):
        cand = os.path.join(base_dir, name)
        if os.path.isfile(cand):
            return cand
    found = []
    for root, _, files in os.walk(base_dir):
        for fn in sorted(files):
            if fn.endswith(suffix) or fn.endswith(".py"):
                found.append(os.path.join(root, fn))
    return sorted(found)[0] if found else None


def _py_median(vals):
    sv = sorted(vals)
    nv = len(sv)
    return sv[nv // 2] if nv % 2 == 1 else 0.5 * (sv[nv // 2 - 1] + sv[nv // 2])


def _eval_once_for_abba(mod, target_p, target_dir, cascade, thrs, fdims, eargs, baseline_score):
    prev_dir = os.environ.get("BRACHIS_CANDIDATE_DIR")
    prev_legacy = os.environ.get("EVOLVE_CANDIDATE_DIR")
    prev_timing = os.environ.get("BRACHIS_ABBA_TIMING_ONLY")
    os.environ["BRACHIS_CANDIDATE_DIR"] = os.environ["EVOLVE_CANDIDATE_DIR"] = target_dir
    os.environ["BRACHIS_ABBA_TIMING_ONLY"] = "1"
    try:
        lm, lrm, lfailed = {}, {}, False
        if cascade and callable(getattr(mod, "evaluate_stage1", None)):
            stages = [
                n
                for n in ("evaluate_stage1", "evaluate_stage2", "evaluate_stage3")
                if callable(getattr(mod, n, None))
            ]
            for i, name in enumerate(stages):
                fn = getattr(mod, name)
                kw = _resolve_kwargs(fn, eargs)
                sm, _, r0 = _unpack_result(fn(target_p, **kw))
                if i == 0:
                    lm.update(sm)
                    lrm.update(r0)
                    sf = _is_failed_evaluation(r0)
                else:
                    lm, lrm, sf = _merge_stage_metrics(lm, lrm, sm, r0, fdims)
                if sf:
                    lfailed = True
                    break
                if i < len(stages) - 1 and (
                    i >= len(thrs)
                    or not _passes_threshold(lm, lrm, float(thrs[i]), fdims, baseline_score)
                ):
                    break
        elif callable(getattr(mod, "evaluate", None)):
            fn = mod.evaluate
            kw = _resolve_kwargs(fn, eargs)
            sm, _, r0 = _unpack_result(fn(target_p, **kw))
            lm.update(sm)
            lrm.update(r0)
            lfailed = _is_failed_evaluation(r0)
        sc, bad = _extract_primary_score(lm, lrm, fdims, lfailed)
        if not lfailed and not bad and not _is_failed_evaluation(lrm) and sc is not None:
            return sc
        return None
    except Exception:
        return None
    finally:
        if prev_dir is None:
            os.environ.pop("BRACHIS_CANDIDATE_DIR", None)
        else:
            os.environ["BRACHIS_CANDIDATE_DIR"] = prev_dir
        if prev_legacy is None:
            os.environ.pop("EVOLVE_CANDIDATE_DIR", None)
        else:
            os.environ["EVOLVE_CANDIDATE_DIR"] = prev_legacy
        if prev_timing is None:
            os.environ.pop("BRACHIS_ABBA_TIMING_ONLY", None)
        else:
            os.environ["BRACHIS_ABBA_TIMING_ONLY"] = prev_timing


def _collect_runtime_entries(tmp, cdir_in, stage_dir, cand_dir_active):
    runtime_entries = []
    if tmp and os.path.isfile(tmp):
        try:
            with open(tmp, "rb") as rf:
                r_raw = rf.read()
            r_exec = bool(os.stat(tmp).st_mode & 0o111)
            runtime_entries.append(
                {
                    "relative_path": os.path.basename(tmp),
                    "file_kind": "executable" if r_exec else "regular",
                    "executable": r_exec,
                    "byte_len": len(r_raw),
                    "sha256": hashlib.sha256(r_raw).hexdigest(),
                }
            )
        except OSError:
            pass
    elif (cdir_in or stage_dir) and cand_dir_active and os.path.isdir(cand_dir_active):
        for r_dp, r_dirs, r_fns in os.walk(cand_dir_active):
            r_dirs[:] = [d for d in r_dirs if d not in (".git", "__pycache__", ".brachis")]
            for r_fn in sorted(r_fns):
                if r_fn.endswith(".pyc") or r_fn.startswith(".evolve_tmp_"):
                    continue
                r_fp = os.path.join(r_dp, r_fn)
                if os.path.islink(r_fp) or not os.path.isfile(r_fp):
                    continue
                r_rel = os.path.relpath(r_fp, cand_dir_active).replace("\\", "/")
                try:
                    with open(r_fp, "rb") as rf:
                        r_raw = rf.read()
                    r_exec = bool(os.stat(r_fp).st_mode & 0o111)
                except OSError:
                    continue
                runtime_entries.append(
                    {
                        "relative_path": r_rel,
                        "file_kind": "executable" if r_exec else "regular",
                        "executable": r_exec,
                        "byte_len": len(r_raw),
                        "sha256": hashlib.sha256(r_raw).hexdigest(),
                    }
                )
        runtime_entries.sort(key=lambda x: x["relative_path"])
    return runtime_entries


def _main():
    req = json.loads(sys.stdin.read())
    ef = req["evaluator_file"]
    code = req.get("code", "")
    suffix = req.get("suffix", ".py")
    wt = req.get("worktree_path")
    ws_dir = req.get("workspace_dir") or wt or os.getcwd()
    cfiles = req.get("candidate_files") or {}
    cdir_in = req.get("candidate_dir")
    ep_req = req.get("entrypoint_path")
    cascade = bool(req.get("cascade", True))
    thrs = req.get("cascade_thresholds", [])
    fdims = req.get("feature_dimensions", [])
    fast_tier = bool(req.get("fast_tier", False))
    req_max_stages = req.get("max_stages")
    baseline_score = req.get("baseline_score")
    paired_baseline_dir = req.get("paired_baseline_dir")
    paired_abba_repeats = int(req.get("paired_abba_repeats") or 0)
    raw_max_abba = req.get("max_abba_pairs")
    max_abba_pairs = 12 if raw_max_abba is None else max(0, int(raw_max_abba or 0))
    raw_eb_alpha = req.get("hedged_eb_alpha")
    hedged_eb_alpha = (
        float(raw_eb_alpha)
        if _is_finite_num(raw_eb_alpha) and 0.0 < float(raw_eb_alpha) < 1.0
        else 0.05
    )
    raw_min_paired = req.get("min_paired_samples")
    min_paired_samples = max(2, int(raw_min_paired)) if _is_finite_num(raw_min_paired) else 2
    raw_req_e = req.get("required_e_threshold")
    req_e_thresh = (
        min(1e6, float(raw_req_e))
        if _is_finite_num(raw_req_e) and float(raw_req_e) > 0.0
        else 0.0
    )
    raw_fut_a = req.get("futility_alpha")
    raw_fut_z = req.get("futility_se_z")
    raw_res = req.get("deadline_reserve_ratio")
    raw_dl = req.get("total_deadline_secs")
    raw_ps = req.get("prior_scale")
    futility_alpha = (
        float(raw_fut_a)
        if _is_finite_num(raw_fut_a) and 0.0 < float(raw_fut_a) < 1.0
        else 0.05
    )
    futility_se_z = (
        float(raw_fut_z) if _is_finite_num(raw_fut_z) and float(raw_fut_z) > 0.0 else 2.5
    )
    deadline_reserve_ratio = (
        float(raw_res) if _is_finite_num(raw_res) and float(raw_res) >= 1.0 else 2.2
    )
    total_deadline_secs = (
        float(raw_dl) if _is_finite_num(raw_dl) and float(raw_dl) > 0.0 else None
    )
    prior_scale = float(raw_ps) if _is_finite_num(raw_ps) and float(raw_ps) > 1e-9 else None
    salvage_path = req.get("salvage_path")
    use_log_ratio = bool(req.get("use_log_ratio", True))
    randomize_polarity = bool(req.get("randomize_polarity", True))
    use_akelly_betting = bool(req.get("use_akelly_betting", True))
    abba_seed = req.get("abba_seed")
    paired_baseline_ep = req.get("paired_baseline_entrypoint")
    eargs = req.get("evaluator_args") or {}
    enable_artifacts = bool(
        req.get("enable_artifacts", os.environ.get("ENABLE_ARTIFACTS", "true").lower() == "true")
    )

    so, se, m, rm, art = io.StringIO(), io.StringIO(), {}, {}, {}
    err = tb = tmp = stage_dir = None
    stg = 0
    total_stages = 1
    cascade_stopped = False
    stop_reason = None
    failed = False
    exc_raised = False
    eval_invocations = 0
    runtime_entries = []
    saved_env = {
        k: os.environ.get(k)
        for k in (
            "BRACHIS_CANDIDATE_DIR",
            "BRACHIS_CANDIDATE_FILES",
            "BRACHIS_WORKSPACE_DIR",
            "BRACHIS_BASELINE_DIR",
            "EVOLVE_CANDIDATE_DIR",
            "EVOLVE_CANDIDATE_FILES",
            "EVOLVE_WORKSPACE_DIR",
            "EVOLVE_BASELINE_DIR",
        )
    }
    if paired_baseline_dir:
        os.environ["BRACHIS_BASELINE_DIR"] = os.environ["EVOLVE_BASELINE_DIR"] = str(
            paired_baseline_dir
        )
    t0 = time.perf_counter()
    ru0, rss0 = _child_rusage()
    try:
        if cdir_in and os.path.isdir(cdir_in):
            staged_rels = [_validate_rel_path(p) for p in (req.get("staged_files") or [])]
            ep = _pick_entrypoint(staged_rels, ep_req)
            target_path = os.path.join(cdir_in, ep) if ep else cdir_in
            real_base = os.path.realpath(cdir_in)
            real_t = os.path.realpath(target_path)
            if os.path.commonpath([real_base, real_t]) != real_base:
                raise ValueError("entrypoint escapes candidate_dir")
            os.environ["BRACHIS_CANDIDATE_DIR"] = os.environ["EVOLVE_CANDIDATE_DIR"] = cdir_in
            os.environ["BRACHIS_CANDIDATE_FILES"] = os.environ["EVOLVE_CANDIDATE_FILES"] = (
                json.dumps(sorted(staged_rels))
            )
            os.environ["BRACHIS_WORKSPACE_DIR"] = os.environ["EVOLVE_WORKSPACE_DIR"] = ws_dir
        elif isinstance(cfiles, dict) and cfiles:
            stage_dir = tempfile.mkdtemp(
                prefix="evolve_cand_", dir=wt if (wt and os.path.isdir(wt)) else None
            )
            real_stage = os.path.realpath(stage_dir)
            staged_rels = []
            for rel_k, content in cfiles.items():
                norm_rel = _validate_rel_path(rel_k)
                dest = os.path.join(stage_dir, norm_rel)
                real_dest = os.path.realpath(dest)
                if os.path.commonpath([real_stage, real_dest]) != real_stage:
                    raise ValueError(f"candidate file escapes stage_dir: {rel_k!r}")
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "w", encoding="utf-8") as f:
                    f.write(content)
                os.chmod(dest, 0o644)
                staged_rels.append(norm_rel)
            ep = _pick_entrypoint(staged_rels, ep_req)
            target_path = os.path.join(stage_dir, ep)
            os.environ["BRACHIS_CANDIDATE_DIR"] = os.environ["EVOLVE_CANDIDATE_DIR"] = stage_dir
            os.environ["BRACHIS_CANDIDATE_FILES"] = os.environ["EVOLVE_CANDIDATE_FILES"] = (
                json.dumps(sorted(staged_rels))
            )
            os.environ["BRACHIS_WORKSPACE_DIR"] = os.environ["EVOLVE_WORKSPACE_DIR"] = ws_dir
        else:
            fd, tmp = tempfile.mkstemp(
                suffix=suffix, dir=wt if (wt and os.path.isdir(wt)) else None
            )
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(code)
            os.chmod(tmp, 0o644)
            target_path = tmp
            os.environ["BRACHIS_CANDIDATE_DIR"] = os.environ["EVOLVE_CANDIDATE_DIR"] = (
                os.path.dirname(tmp)
            )
            os.environ["BRACHIS_CANDIDATE_FILES"] = os.environ["EVOLVE_CANDIDATE_FILES"] = (
                json.dumps([os.path.basename(tmp)])
            )
            os.environ["BRACHIS_WORKSPACE_DIR"] = os.environ["EVOLVE_WORKSPACE_DIR"] = ws_dir

        ed = os.path.dirname(os.path.abspath(ef))
        if ed not in sys.path:
            sys.path.insert(0, ed)
        _install_openevolve_shim()
        spec = importlib.util.spec_from_file_location("evolve_user_evaluator", ef)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load evaluator module from {ef}")
        mod = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            spec.loader.exec_module(mod)
            if cascade and callable(getattr(mod, "evaluate_stage1", None)):
                stages = [
                    n
                    for n in ("evaluate_stage1", "evaluate_stage2", "evaluate_stage3")
                    if callable(getattr(mod, n, None))
                ]
                total_stages = len(stages)
                max_stages = (
                    int(req_max_stages)
                    if _is_finite_num(req_max_stages) and int(req_max_stages) > 0
                    else (1 if fast_tier else len(stages))
                )
                max_stages = min(max_stages, len(stages))
                for i, name in enumerate(stages[:max_stages]):
                    stg = i + 1
                    eval_invocations += 1
                    fn = getattr(mod, name)
                    kw = _resolve_kwargs(fn, eargs)
                    try:
                        res = fn(target_path, **kw)
                    except Exception:
                        failed = True
                        exc_raised = True
                        art["cascade_failed_stage"] = name
                        rm[f"stage{i+1}_passed"] = 0.0
                        m[f"stage{i+1}_passed"] = 0.0
                        fc = _failure_combined_score(m, rm, fdims)
                        if math.isfinite(fc):
                            m["combined_score"] = rm["combined_score"] = fc
                        else:
                            m.pop("combined_score", None)
                            rm["combined_score"] = float("-inf")
                        raise
                    sm, sa, r0 = _unpack_result(res)
                    if i == 0:
                        m.update(sm)
                        rm.update(r0)
                        stg_failed = _is_failed_evaluation(r0)
                        s1_score = r0.get("combined_score", sm.get("combined_score", r0.get("score")))
                        if _is_finite_num(s1_score):
                            rm.setdefault("proxy_score", float(s1_score))
                            m.setdefault("proxy_score", float(s1_score))
                    else:
                        m, rm, stg_failed = _merge_stage_metrics(m, rm, sm, r0, fdims)
                    if stg_failed:
                        failed = True
                    art.update(sa)
                    if i < len(stages) - 1:
                        if (
                            i + 1 >= max_stages
                            or stg_failed
                            or i >= len(thrs)
                            or not _passes_threshold(m, rm, float(thrs[i]), fdims, baseline_score)
                        ):
                            art["cascade_stopped_at"] = name
                            cascade_stopped = True
                            stop_reason = f"cascade_stopped_at_{name}"
                            break
                    elif stg_failed:
                        art["cascade_stopped_at"] = name
                        stop_reason = f"stage_failed_at_{name}"
                        break
            elif callable(getattr(mod, "evaluate", None)):
                stg = 1
                total_stages = 1
                eval_invocations += 1
                fn = mod.evaluate
                kw = _resolve_kwargs(fn, eargs)
                sm, sa, r0 = _unpack_result(fn(target_path, **kw))
                m.update(sm)
                rm.update(r0)
                art.update(sa)
            else:
                raise AttributeError("evaluator module defines neither evaluate() nor evaluate_stage1()")

            # Engine-managed interleaved ABBA pairing on Full tier against live incumbent baseline.
            cand_dir_active = os.environ.get("BRACHIS_CANDIDATE_DIR") or os.path.dirname(target_path)
            if (
                not fast_tier
                and paired_abba_repeats > 0
                and paired_baseline_dir
                and os.path.isdir(paired_baseline_dir)
                and not failed
                and not _is_failed_evaluation(rm)
            ):
                init_primary, init_bad = _extract_primary_score(m, rm, fdims, failed)
                if not init_bad and init_primary is not None:
                    base_target = _resolve_baseline_target(
                        paired_baseline_dir, paired_baseline_ep or ep_req, suffix
                    )
                    if base_target:
                        c_samps, b_samps = [], []
                        abba_sign = (
                            -1.0
                            if (
                                "combined_score" not in rm
                                and "score" not in rm
                                and any(k in rm or k in m for k in _MINIMIZE_ABBA_KEYS)
                            )
                            else 1.0
                        )
                        min_blocks = max(paired_abba_repeats, (min_paired_samples + 1) // 2)
                        reject_thresh = 1.0 / max(futility_alpha, 1e-6)
                        promote_thresh = max(
                            1.0 / max(hedged_eb_alpha, 1e-6),
                            req_e_thresh if req_e_thresh > 0.0 else 20.0,
                        )
                        if max_abba_pairs <= 0:
                            max_blocks = min_blocks
                        else:
                            # Strictly enforce max_abba_pairs hard budget cap.
                            max_blocks = max(1, (max_abba_pairs + 1) // 2)
                            min_blocks = min(min_blocks, max_blocks)
                        bet_lambdas = (0.5, 0.75, 0.92)
                        m_plus_b, m_minus_b = [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]
                        ak_p, ak_m = 1.0, 1.0
                        ak_n, ak_mean, ak_m2 = 0, 0.0, 0.0
                        m_plus, m_minus = 1.0, 1.0
                        block_diffs, abs_diffs, polarities = [], [], []
                        abba_rng = (
                            random.Random(int(abba_seed))
                            if abba_seed is not None
                            else random.Random()
                        )
                        admin_stop = False
                        mid_block_interrupted = False
                        futility_stopped = False
                        last_blk_secs = 0.0
                        total_blk_secs = 0.0

                        def _step_martingale(x_val):
                            nonlocal ak_p, ak_m, ak_n, ak_mean, ak_m2, m_plus, m_minus
                            for j, lam in enumerate(bet_lambdas):
                                m_plus_b[j] = min(1e100, max(1e-300, m_plus_b[j] * (1.0 + lam * x_val)))
                                m_minus_b[j] = min(1e100, max(1e-300, m_minus_b[j] * (1.0 - lam * x_val)))
                            # Strictly predictable (past-only) aKelly fraction matching Rust AbbaRacingSession.
                            if ak_n >= 1:
                                v_prev = max(0.0, ak_m2 / ak_n)
                                denom = v_prev + ak_mean * ak_mean + _AKELLY_VARIANCE_EPS
                                lam_p = max(0.0, min(_AKELLY_MAX_LAMBDA, ak_mean / denom))
                                lam_m = max(0.0, min(_AKELLY_MAX_LAMBDA, (-ak_mean) / denom))
                            else:
                                lam_p = 0.0
                                lam_m = 0.0
                            ak_p = min(1e100, max(1e-300, ak_p * (1.0 + lam_p * x_val)))
                            ak_m = min(1e100, max(1e-300, ak_m * (1.0 - lam_m * x_val)))
                            ak_n += 1
                            delta = x_val - ak_mean
                            ak_mean += delta / ak_n
                            ak_m2 += delta * (x_val - ak_mean)
                            if use_akelly_betting:
                                inv_n = 1.0 / (len(bet_lambdas) + 1)
                                m_plus = min(1e100, max(1e-300, (sum(m_plus_b) + ak_p) * inv_n))
                                m_minus = min(1e100, max(1e-300, (sum(m_minus_b) + ak_m) * inv_n))
                            else:
                                inv_n = 1.0 / len(bet_lambdas)
                                m_plus = min(1e100, max(1e-300, sum(m_plus_b) * inv_n))
                                m_minus = min(1e100, max(1e-300, sum(m_minus_b) * inv_n))

                        for blk in range(max_blocks):
                            if blk > 0 and total_deadline_secs is not None:
                                rem = total_deadline_secs - (time.perf_counter() - t0)
                                est_blk = total_blk_secs / blk
                                if rem < deadline_reserve_ratio * max(last_blk_secs, est_blk):
                                    admin_stop = True
                                    break
                            blk_t0 = time.perf_counter()
                            c_blk, b_blk, blk_pols = [], [], []
                            if randomize_polarity:
                                p_ord = [
                                    (True, False) if abba_rng.getrandbits(1) else (False, True)
                                    for _ in range(2)
                                ]
                                seq_ord = p_ord[0] + p_ord[1]
                                blk_pols = ["CB" if p[0] else "BC" for p in p_ord]
                            else:
                                seq_ord = (False, True, True, False)
                                blk_pols = ["ABBA"]
                            for is_c in seq_ord:
                                try:
                                    val = _eval_once_for_abba(
                                        mod,
                                        target_path if is_c else base_target,
                                        cand_dir_active if is_c else paired_baseline_dir,
                                        cascade,
                                        thrs,
                                        fdims,
                                        eargs,
                                        baseline_score,
                                    )
                                except Exception:
                                    val = None
                                if val is None:
                                    c_blk = []
                                    mid_block_interrupted = True
                                    admin_stop = True
                                    break
                                (c_blk if is_c else b_blk).append(val)
                            last_blk_secs = max(0.0, time.perf_counter() - blk_t0)
                            total_blk_secs += last_blk_secs
                            if len(c_blk) != 2 or len(b_blk) != 2:
                                mid_block_interrupted = True
                                admin_stop = True
                                break
                            c1, c2 = c_blk
                            b1, b2 = b_blk
                            c_samps.extend([c1, c2])
                            b_samps.extend([b1, b2])
                            eval_invocations += 4
                            pol = "+".join(blk_pols)
                            polarities.extend(blk_pols)
                            if randomize_polarity:
                                for cp, bp in ((c1, b1), (c2, b2)):
                                    plog = use_log_ratio and min(cp, bp) > 0.0
                                    dp = (
                                        abba_sign * (math.log(cp) - math.log(bp))
                                        if plog
                                        else abba_sign * (cp - bp)
                                    )
                                    eps = prior_scale if prior_scale is not None else (0.025 if plog else None)
                                    if len(block_diffs) >= 2:
                                        dm = _py_median(block_diffs)
                                        pmad = 1.4826 * _py_median([abs(v - dm) for v in block_diffs])
                                        sb = max(
                                            pmad,
                                            (0.25 * eps) if eps is not None else (0.5 * _py_median(abs_diffs)),
                                        )
                                    elif eps is not None:
                                        sb = eps
                                    else:
                                        sb = _py_median(abs_diffs) if abs_diffs else 0.0
                                    if sb <= 1e-9:
                                        sb = max(abs(dp), 1e-9)
                                    _step_martingale(math.tanh(dp / sb))
                                    block_diffs.append(dp)
                                    abs_diffs.append(abs(dp))
                            else:
                                blk_log = use_log_ratio and min(c1, c2, b1, b2) > 0.0
                                d_b = (
                                    abba_sign * ((math.log(c1) + math.log(c2)) - (math.log(b1) + math.log(b2)))
                                    if blk_log
                                    else abba_sign * ((c1 + c2) - (b1 + b2))
                                )
                                eff_ps = prior_scale if prior_scale is not None else (0.04 if blk_log else None)
                                if len(block_diffs) >= 2:
                                    d_med = _py_median(block_diffs)
                                    prior_mad = 1.4826 * _py_median([abs(v - d_med) for v in block_diffs])
                                    s_b = max(
                                        prior_mad,
                                        (0.25 * eff_ps)
                                        if eff_ps is not None
                                        else (0.5 * _py_median(abs_diffs)),
                                    )
                                elif eff_ps is not None:
                                    s_b = eff_ps
                                else:
                                    s_b = _py_median(abs_diffs) if abs_diffs else 0.0
                                if s_b <= 1e-9:
                                    s_b = max(abs(d_b), 1e-9)
                                _step_martingale(math.tanh(d_b / s_b))
                                block_diffs.append(d_b)
                                abs_diffs.append(abs(d_b))
                            if salvage_path:
                                try:
                                    with open(salvage_path, "a", encoding="utf-8") as sf:
                                        sf.write(
                                            json.dumps(
                                                {
                                                    "block": blk,
                                                    "polarity": pol,
                                                    "c": [c1, c2],
                                                    "b": [b1, b2],
                                                    "m_plus": m_plus,
                                                    "m_minus": m_minus,
                                                    "block_secs": last_blk_secs,
                                                }
                                            )
                                            + "\n"
                                        )
                                        sf.flush()
                                except OSError:
                                    pass
                            if max_abba_pairs > 0 and blk + 1 >= 2:
                                p_diffs = [abba_sign * (cv - bv) for cv, bv in zip(c_samps, b_samps)]
                                npd = len(p_diffs)
                                mu_d = sum(p_diffs) / npd
                                var_d = sum((dv - mu_d) ** 2 for dv in p_diffs) / max(1, npd - 1)
                                se_d = math.sqrt(var_d / npd)
                                se_futile = mu_d < 0.0 and (se_d == 0.0 or (-mu_d) > futility_se_z * se_d)
                                tie_stop = npd >= 8 and m_plus < 1.0 and mu_d <= 0.0
                                if m_minus >= reject_thresh or se_futile or tie_stop:
                                    futility_stopped = True
                                    break
                                if blk + 1 >= min_blocks and m_plus >= promote_thresh:
                                    break
                        effective_admin_stop = bool(admin_stop or mid_block_interrupted)
                        if mid_block_interrupted:
                            rm["timed_out_mid_block"] = True
                            m["timed_out_mid_block"] = 1.0
                        if effective_admin_stop:
                            rm["abba_administrative_stop"] = True
                            m["abba_administrative_stop"] = 1.0
                            rm["abba_block_secs"] = m["abba_block_secs"] = float(last_blk_secs)
                        if len(c_samps) >= 2 and len(c_samps) == len(b_samps):
                            rm["paired_candidate_samples"] = c_samps
                            rm["paired_baseline_samples"] = b_samps
                            rm["sequential_e_value"] = m["sequential_e_value"] = float(m_plus)
                            rm["futility_e_value"] = m["futility_e_value"] = float(m_minus)
                            opt_stop = 1.0 if max_abba_pairs > 0 else 0.0
                            rm["abba_optional_stopping"] = m["abba_optional_stopping"] = opt_stop
                            rm["abba_administrative_stop"] = effective_admin_stop
                            rm["abba_futility_stop"] = bool(futility_stopped)
                            rm["abba_polarities"] = polarities
                            if effective_admin_stop:
                                m["abba_administrative_stop"] = 1.0
                                rm["abba_block_secs"] = m["abba_block_secs"] = float(last_blk_secs)
                            art["engine_paired_abba"] = (
                                f"blocks={len(c_samps)//2},pairs={len(c_samps)},"
                                f"e={m_plus:.3f},futile={m_minus:.3f},admin_stop={effective_admin_stop}"
                            )
            runtime_entries = _collect_runtime_entries(tmp, cdir_in, stage_dir, cand_dir_active)
    except Exception as exc:
        exc_raised = True
        err = f"{type(exc).__name__}: {exc}"
        tb = traceback.format_exc()
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        if tmp and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        if stage_dir and os.path.exists(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)

    wall_time_us = max(0, int((time.perf_counter() - t0) * 1_000_000.0))
    ru1, rss1 = _child_rusage()
    child_cpu_us = max(0, int(ru1 - ru0))
    child_max_rss_bytes = max(rss0, rss1)
    extra = {k: _normalize(rm[k]) for k in _TELEMETRY_KEYS if k in rm}
    raw_err_msg = _extract_error_msg(rm, art)
    if not enable_artifacts:
        art = {}
    primary, bad_cs = None, False
    if "combined_score" in rm:
        if _is_finite_num(rm["combined_score"]):
            primary = float(rm["combined_score"])
        else:
            bad_cs = True
    elif not failed:
        if "score" in rm:
            if _is_finite_num(rm["score"]):
                primary = float(rm["score"])
            else:
                bad_cs = True
        elif m:
            ex = set(fdims or ()) | {"error"}
            nums = [v for k, v in m.items() if k not in ex and _is_finite_num(v)]
            if nums:
                primary = sum(nums) / len(nums)
    efail = _is_failed_evaluation(rm)
    sys.stdout.write(
        json.dumps(
            {
                "ok": err is None and not bad_cs and not efail and not failed,
                "primary_score": primary,
                "metrics": m,
                "artifacts": art,
                "extra_telemetry": extra,
                "wall_time_us": wall_time_us,
                "child_cpu_us": child_cpu_us,
                "child_max_rss_bytes": child_max_rss_bytes,
                "captured_stdout": so.getvalue(),
                "captured_stderr": se.getvalue(),
                "traceback": tb,
                "stage_reached": stg,
                "total_stages": total_stages,
                "cascade_stopped": cascade_stopped,
                "stop_reason": stop_reason,
                "evaluator_invocations": eval_invocations,
                "runtime_entries": runtime_entries,
                "exception_raised": exc_raised,
                "error_message": err
                or (
                    "non-finite primary score"
                    if bad_cs
                    else (
                        (raw_err_msg or "evaluation reported failure flag")
                        if efail
                        else None
                    )
                ),
            }
        )
    )


if __name__ == "__main__":
    _main()
