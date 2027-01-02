//! Python bridge wire DTOs, candidate staging helpers, and [`EvalReport`] assembly.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};
use crate::eval::makefun::compute_sample_stats;
use crate::eval::timing::TimedOutput;
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, MeasurementTensor,
};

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
        "minor_page_faults": timed.minor_page_faults,
        "major_page_faults": timed.major_page_faults,
        "hardware_perf": timed.hardware_perf,
        "sandbox_warning": timed.sandbox_warning,
        "sandbox_mode": sandbox_mode_label,
    });
    for key in [
        "paired_round_ids",
        "paired_baseline_round_ids",
        "actual_execution_hash",
        "actual_execution_entries",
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
    ] {
        if let Some(val) = extra.get(key)
            && let serde_json::Value::Object(ref mut map) = raw_json
        {
            map.insert(key.to_owned(), val.clone());
        }
    }
    crate::eval::tiered_racing::copy_racing_telemetry_to_raw_json(extra, &mut raw_json);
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

    let mut scalar_scores = resp.metrics;
    if timed.succeeded() {
        scalar_scores
            .entry("minor_page_faults".to_owned())
            .or_insert(timed.minor_page_faults as f64);
        scalar_scores
            .entry("major_page_faults".to_owned())
            .or_insert(timed.major_page_faults as f64);
        if let Some(ref perf) = timed.hardware_perf {
            if let Some(inst) = perf.instructions {
                scalar_scores
                    .entry("hw_instructions".to_owned())
                    .or_insert(inst as f64);
            }
            if let Some(cyc) = perf.cycles {
                scalar_scores
                    .entry("hw_cycles".to_owned())
                    .or_insert(cyc as f64);
            }
        }
    }

    EvalReport {
        candidate_id,
        status,
        tier: effective_tier,
        primary_score: resp.primary_score,
        measurements: MeasurementTensor {
            scalar_scores,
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

/// Builds a synthetic `Failed` [`EvalReport`] when a bridge subprocess is cooperatively cancelled.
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
