//! Lightweight profiling helpers: optional `py-spy`, `cProfile` fallback, and staged JSON timing parser.
use crate::error::Result;
use crate::eval::protocol::parse_json_tail;
use crate::eval::timing::{ProcessSpec, run_timed_process_blocking};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

/// Single hotspot entry extracted from a profile report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotspotEntry {
    pub function: String,
    pub location: String,
    pub pct_time: f64,
    pub self_time_ms: Option<f64>,
}

/// Top-K hotspot summary produced by [`profile_python_script`] or [`parse_staged_json_hotspots`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileSummary {
    pub backend: String,
    pub total_time_ms: f64,
    pub hotspots: Vec<HotspotEntry>,
}
impl ProfileSummary {
    /// Formats hotspots as compact text suitable for prompt injection.
    pub fn to_prompt_summary(&self) -> String {
        let mut lines = vec![format!(
            "Profiler ({}, total {:.2} ms):",
            self.backend, self.total_time_ms
        )];
        for (i, h) in self.hotspots.iter().enumerate() {
            lines.push(format!(
                "  {}. {} ({}) — {:.1}%",
                i + 1,
                h.function,
                h.location,
                h.pct_time
            ));
        }
        lines.join("\n")
    }
}

/// Returns `true` if `py-spy` is installed on `PATH`.
pub fn py_spy_available() -> bool {
    Command::new("py-spy")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

const CPROFILE_SCRIPT: &str = r#"import cProfile, json, pstats, runpy, sys
sys.argv = sys.argv[1:]
pr = cProfile.Profile(); pr.enable()
try: runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit: pass
pr.disable(); ps = pstats.Stats(pr)
total = sum(v[2] for v in ps.stats.values()) or 1e-9
rows = sorted(({"function": f, "location": f"{fn}:{ln}", "pct_time": 100.0 * tt / total, "self_time_ms": tt * 1000.0} for (fn, ln, f), (_, _, tt, _, _) in ps.stats.items()), key=lambda r: r["pct_time"], reverse=True)
sys.stdout.write(json.dumps({"backend": "cProfile", "total_time_ms": total * 1000.0, "hotspots": rows[:5]}))"#;

/// Profiles a Python script using `cProfile` (or optional `py-spy` when available and requested).
pub fn profile_python_script(
    python_bin: &str,
    script: &Path,
    cwd: Option<&Path>,
    timeout: Duration,
    prefer_py_spy: bool,
) -> Result<ProfileSummary> {
    let script_s = script.to_string_lossy().into_owned();
    if prefer_py_spy && py_spy_available() {
        let mut spec = ProcessSpec::new(
            "py-spy",
            [
                "record",
                "--format",
                "speedscope",
                "-o",
                "-",
                "--",
                python_bin,
                &script_s,
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        );
        spec.cwd = cwd.map(Path::to_path_buf);
        spec.timeout = timeout;
        if let Ok(out) = run_timed_process_blocking(&spec)
            && out.succeeded()
            && let Ok(s) = parse_speedscope_top5(&String::from_utf8_lossy(&out.stdout))
        {
            return Ok(s);
        }
    }
    let mut spec = ProcessSpec::new(
        python_bin,
        vec![
            "-P".into(),
            "-s".into(),
            "-c".into(),
            CPROFILE_SCRIPT.into(),
            script_s,
        ],
    );
    spec.cwd = cwd.map(Path::to_path_buf);
    spec.timeout = timeout;
    let out = run_timed_process_blocking(&spec)?;
    let mut summary: ProfileSummary = parse_json_tail(&String::from_utf8_lossy(&out.stdout))?;
    summary.hotspots.truncate(5);
    Ok(summary)
}

/// Parses a staged JSON timing object (`{"stages": {"name": ms, ...}}` or flat `{"name": ms}`).
pub fn parse_staged_json_hotspots(json_str: &str) -> Result<ProfileSummary> {
    let val: serde_json::Value = serde_json::from_str(json_str)?;
    let map = val
        .get("stages")
        .and_then(|v| v.as_object())
        .or_else(|| val.as_object())
        .cloned()
        .unwrap_or_default();
    let mut entries: Vec<(String, f64)> = map
        .into_iter()
        .filter_map(|(k, v)| {
            v.as_f64()
                .filter(|x| x.is_finite() && *x >= 0.0)
                .map(|x| (k, x))
        })
        .collect();
    let total: f64 = entries.iter().map(|(_, ms)| *ms).sum();
    let denom = if total > 0.0 { total } else { 1.0 };
    entries.sort_by(|a, b| b.1.total_cmp(&a.1));
    entries.truncate(5);
    let hotspots = entries
        .into_iter()
        .map(|(function, ms)| HotspotEntry {
            function,
            location: "stage".into(),
            pct_time: 100.0 * ms / denom,
            self_time_ms: Some(ms),
        })
        .collect();
    Ok(ProfileSummary {
        backend: "staged_json".into(),
        total_time_ms: total,
        hotspots,
    })
}

fn parse_speedscope_top5(json_str: &str) -> Result<ProfileSummary> {
    let val: serde_json::Value = serde_json::from_str(json_str)?;
    let frames = val
        .pointer("/shared/frames")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let samples = val
        .pointer("/profiles/0/samples")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for s in samples {
        if let Some(top_idx) = s.as_array().and_then(|a| a.last()).and_then(|v| v.as_u64()) {
            *counts.entry(top_idx as usize).or_default() += 1;
        }
    }
    let mut ranked: Vec<(usize, usize)> = counts.into_iter().collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.1));
    ranked.truncate(5);
    let total = samples.len().max(1) as f64;
    let hotspots = ranked
        .into_iter()
        .map(|(idx, c)| {
            let f = frames.get(idx);
            let name = f
                .and_then(|v| v.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("<unknown>")
                .to_owned();
            let file = f
                .and_then(|v| v.get("file"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let line = f
                .and_then(|v| v.get("line"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            HotspotEntry {
                function: name,
                location: format!("{file}:{line}"),
                pct_time: 100.0 * c as f64 / total,
                self_time_ms: None,
            }
        })
        .collect();
    Ok(ProfileSummary {
        backend: "py-spy".into(),
        total_time_ms: val
            .pointer("/profiles/0/endValue")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            * 1000.0,
        hotspots,
    })
}
