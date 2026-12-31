//! OpenEvolve-compatible LLM-as-Judge feedback parsing, aggregation, comment stripping,
//! report blending, and [`LlmFeedbackEvaluator`] pipeline wrapper.
//!
//! Ported from `references/openevolve/openevolve/evaluator.py` and `utils/metrics_utils.py`.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::Result;
use crate::model::{EvalReport, EvalStatus, EvalTier, Proposal, SandboxHandle};
use crate::traits::EvalPipeline;

/// Default score range asked for by OpenEvolve's built-in evaluation judge template.
pub const BUILTIN_LLM_SCORE_BOUNDS: (f64, f64) = (0.0, 1.0);

/// Parsed and aggregated output returned by an [`LlmFeedbackJudge`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LlmJudgeOutput {
    pub metrics: BTreeMap<String, f64>,
    pub artifacts: BTreeMap<String, String>,
}

/// Evaluates candidate source code qualitatively using one or more LLM judges.
#[async_trait]
pub trait LlmFeedbackJudge: Send + Sync {
    async fn evaluate_code(
        &self,
        code: &str,
        program_suffix: &str,
        feature_dimensions: &[String],
    ) -> Result<LlmJudgeOutput>;
}

/// Returns `true` when `metrics` represents a failed or timed-out evaluation
/// (matching OpenEvolve `is_failed_evaluation`).
pub fn is_failed_evaluation_map(metrics: &BTreeMap<String, f64>) -> bool {
    if metrics.is_empty() {
        return true;
    }
    if metrics
        .get("timeout")
        .is_some_and(|&v| !v.is_finite() || v != 0.0)
    {
        return true;
    }
    for stage_flag in ["stage1_passed", "stage2_passed", "stage3_passed"] {
        if metrics.get(stage_flag).is_some_and(|&v| v == 0.0) {
            return true;
        }
    }
    if let Some(&err) = metrics.get("error") {
        if !err.is_finite() || err != 0.0 {
            return true;
        }
        let has_other_valid_finite = metrics.iter().any(|(k, &v)| k != "error" && v.is_finite());
        if !has_other_valid_finite {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Copy)]
enum PyTok {
    Comment(usize, usize),
    Str(usize, usize),
    Newline,
    Semicolon,
    Other,
}

fn is_valid_str_prefix(raw: &[u8]) -> (bool, bool) {
    match raw.len() {
        1 => match raw[0].to_ascii_lowercase() {
            b'f' | b't' => (true, true),
            b'r' | b'u' | b'b' => (true, false),
            _ => (false, false),
        },
        2 => {
            let a = raw[0].to_ascii_lowercase();
            let b = raw[1].to_ascii_lowercase();
            match (a, b) {
                (b'r', b'b') | (b'b', b'r') => (true, false),
                (b'r', b'f') | (b'f', b'r') | (b'r', b't') | (b't', b'r') => (true, true),
                _ => (false, false),
            }
        }
        _ => (false, false),
    }
}

fn scan_fstring_expr(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    let mut p = start;
    let mut depth = 1usize;
    while p < n {
        match bytes[p] {
            b'{' => {
                depth += 1;
                p += 1;
            }
            b'}' => {
                depth -= 1;
                p += 1;
                if depth == 0 {
                    return Some(p);
                }
            }
            b'#' => {
                while p < n && bytes[p] != b'\n' && bytes[p] != b'\r' {
                    p += 1;
                }
            }
            b'"' | b'\'' => {
                p = scan_py_string(bytes, p, false)?;
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let id_start = p;
                while p < n && (bytes[p].is_ascii_alphanumeric() || bytes[p] == b'_') {
                    p += 1;
                }
                if p < n && matches!(bytes[p], b'"' | b'\'') {
                    let (is_prefix, is_interp) = is_valid_str_prefix(&bytes[id_start..p]);
                    if is_prefix {
                        p = scan_py_string(bytes, p, is_interp)?;
                    }
                }
            }
            _ => p += 1,
        }
    }
    None
}

fn scan_py_string(bytes: &[u8], quote_start: usize, is_interp: bool) -> Option<usize> {
    let n = bytes.len();
    let q = bytes[quote_start];
    let triple = quote_start + 2 < n && bytes[quote_start + 1] == q && bytes[quote_start + 2] == q;
    let mut p = quote_start + if triple { 3 } else { 1 };
    while p < n {
        let b = bytes[p];
        if b == b'\\' {
            if p + 1 >= n {
                return None;
            }
            p += if p + 2 < n && bytes[p + 1] == b'\r' && bytes[p + 2] == b'\n' {
                3
            } else {
                2
            };
            continue;
        }
        if is_interp && b == b'{' {
            if p + 1 < n && bytes[p + 1] == b'{' {
                p += 2;
                continue;
            }
            p = scan_fstring_expr(bytes, p + 1)?;
            continue;
        }
        if b == q {
            if !triple {
                return Some(p + 1);
            }
            if p + 2 < n && bytes[p + 1] == q && bytes[p + 2] == q {
                return Some(p + 3);
            }
        }
        if !triple && (b == b'\n' || b == b'\r') {
            return None;
        }
        p += 1;
    }
    None
}

fn tokenize_python(code: &str) -> Option<Vec<PyTok>> {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    let mut paren_depth = 0usize;

    while i < n {
        match bytes[i] {
            b' ' | b'\t' | b'\x0c' => i += 1,
            b'\\' => {
                if i + 1 < n && bytes[i + 1] == b'\n' {
                    i += 2;
                } else if i + 2 < n && bytes[i + 1] == b'\r' && bytes[i + 2] == b'\n' {
                    i += 3;
                } else {
                    tokens.push(PyTok::Other);
                    i += 1;
                }
            }
            b'\n' => {
                i += 1;
                if paren_depth == 0 {
                    tokens.push(PyTok::Newline);
                }
            }
            b'\r' => {
                i += if i + 1 < n && bytes[i + 1] == b'\n' {
                    2
                } else {
                    1
                };
                if paren_depth == 0 {
                    tokens.push(PyTok::Newline);
                }
            }
            b'#' => {
                let start = i;
                while i < n && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
                tokens.push(PyTok::Comment(start, i));
            }
            b';' => {
                tokens.push(PyTok::Semicolon);
                i += 1;
            }
            b'(' | b'[' | b'{' => {
                paren_depth += 1;
                tokens.push(PyTok::Other);
                i += 1;
            }
            b')' | b']' | b'}' => {
                paren_depth = paren_depth.saturating_sub(1);
                tokens.push(PyTok::Other);
                i += 1;
            }
            b'"' | b'\'' => {
                let end = scan_py_string(bytes, i, false)?;
                tokens.push(PyTok::Str(i, end));
                i = end;
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let id_start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                if i < n && matches!(bytes[i], b'"' | b'\'') {
                    let (is_prefix, is_interp) = is_valid_str_prefix(&bytes[id_start..i]);
                    if is_prefix {
                        let end = scan_py_string(bytes, i, is_interp)?;
                        tokens.push(PyTok::Str(id_start, end));
                        i = end;
                        continue;
                    }
                }
                tokens.push(PyTok::Other);
            }
            b if !b.is_ascii() => {
                // Consume contiguous non-ASCII/identifier chars so trailing ASCII letters
                // inside a Unicode identifier are not mistaken for string prefixes.
                while i < n
                    && (!bytes[i].is_ascii()
                        || bytes[i].is_ascii_alphanumeric()
                        || bytes[i] == b'_')
                {
                    i += 1;
                }
                tokens.push(PyTok::Other);
            }
            _ => {
                tokens.push(PyTok::Other);
                i += 1;
            }
        }
    }
    Some(tokens)
}

/// Strips `#` comments (along with immediately preceding spaces/tabs on the same line)
/// and statement-level docstrings/standalone string literals from Python source.
///
/// Standalone string statements are replaced with `""` so indented docstring-only blocks
/// remain valid Python, while expression strings and strings containing `#` are preserved.
/// If the source cannot be tokenized cleanly (e.g., unterminated string), returns `code` unchanged.
pub fn strip_python_comments(code: &str) -> String {
    let Some(tokens) = tokenize_python(code) else {
        return code.to_owned();
    };
    let bytes = code.as_bytes();
    let mut edits: Vec<(usize, usize, &'static str)> = Vec::new();
    let mut statement_start = true;
    let mut idx = 0usize;

    while idx < tokens.len() {
        match tokens[idx] {
            PyTok::Comment(start, end) => {
                let mut adj = start;
                while adj > 0 && matches!(bytes[adj - 1], b' ' | b'\t') {
                    adj -= 1;
                }
                edits.push((adj, end, ""));
                idx += 1;
            }
            PyTok::Str(start, end) if statement_start => {
                let mut last = idx;
                let mut last_end = end;
                while let Some(PyTok::Str(_, next_end)) = tokens.get(last + 1).copied() {
                    last += 1;
                    last_end = next_end;
                }
                let following = tokens.get(last + 1).copied();
                if matches!(
                    following,
                    None | Some(PyTok::Newline | PyTok::Semicolon | PyTok::Comment(..))
                ) {
                    edits.push((start, last_end, "\"\""));
                }
                statement_start = false;
                idx = last + 1;
            }
            PyTok::Newline | PyTok::Semicolon => {
                statement_start = true;
                idx += 1;
            }
            _ => {
                statement_start = false;
                idx += 1;
            }
        }
    }

    let mut out = code.to_owned();
    for (start, end, repl) in edits.into_iter().rev() {
        out.replace_range(start..end, repl);
    }
    out
}

fn extract_json_slice(raw: &str) -> Option<&str> {
    if let Some(open) = raw.find("```json") {
        let after_marker = &raw[open + "```json".len()..];
        let body = after_marker
            .strip_prefix('\n')
            .or_else(|| after_marker.strip_prefix("\r\n"))?;
        if let Some(close) = body.find("\n```") {
            return Some(&body[..close]);
        }
        return body.find("\r\n```").map(|close| &body[..close]);
    }
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    (end >= start).then_some(&raw[start..=end])
}

/// Parses one LLM judge JSON response into `(metrics, artifacts)`.
///
/// Extracts the first fenced ```` ```json ... ``` ```` block or falls back to the first `{`
/// through last `}`. Booleans and non-numeric values are stored in `artifacts` as strings;
/// finite in-bounds numbers are stored in `metrics`; out-of-bounds or non-finite numbers are
/// skipped. Returns `None` on unparseable input or non-object JSON.
pub fn parse_judge_json_response(
    raw: &str,
    bounds: Option<(f64, f64)>,
) -> Option<(BTreeMap<String, f64>, BTreeMap<String, String>)> {
    let slice = extract_json_slice(raw)?;
    let parsed: Value = serde_json::from_str(slice).ok()?;
    let Value::Object(map) = parsed else {
        return None;
    };

    let mut metrics = BTreeMap::new();
    let mut artifacts = BTreeMap::new();
    for (name, value) in map {
        match value {
            Value::Number(num) => {
                let Some(score) = num.as_f64() else {
                    continue;
                };
                if !score.is_finite() {
                    continue;
                }
                if let Some((lo, hi)) = bounds
                    && !(lo <= score && score <= hi)
                {
                    continue;
                }
                metrics.insert(name, score);
            }
            Value::String(s) => {
                artifacts.insert(name, s);
            }
            other => {
                artifacts.insert(name, other.to_string());
            }
        }
    }
    Some((metrics, artifacts))
}

/// Aggregates weighted judge responses into a single [`LlmJudgeOutput`].
///
/// Judges with non-positive/non-finite weights or invalid responses are skipped. Each metric
/// is normalized solely over the total weight of judges that validly reported that metric;
/// colliding artifact keys are overwritten by later valid judges.
pub fn aggregate_judge_responses(
    responses: &[(f64, Option<&str>)],
    bounds: Option<(f64, f64)>,
) -> LlmJudgeOutput {
    let mut weighted_metrics: BTreeMap<String, f64> = BTreeMap::new();
    let mut metric_weights: BTreeMap<String, f64> = BTreeMap::new();
    let mut artifacts: BTreeMap<String, String> = BTreeMap::new();

    for &(weight, raw_opt) in responses {
        if !weight.is_finite() || weight <= 0.0 {
            continue;
        }
        let Some(raw) = raw_opt else {
            continue;
        };
        let Some((metrics, art)) = parse_judge_json_response(raw, bounds) else {
            continue;
        };
        for (k, v) in art {
            artifacts.insert(k, v);
        }
        for (k, score) in metrics {
            *weighted_metrics.entry(k.clone()).or_insert(0.0) += score * weight;
            *metric_weights.entry(k).or_insert(0.0) += weight;
        }
    }

    let metrics = weighted_metrics
        .into_iter()
        .filter_map(|(k, sum)| {
            let w = metric_weights.get(&k).copied().unwrap_or(0.0);
            (w > 0.0).then_some((k, sum / w))
        })
        .collect();
    LlmJudgeOutput { metrics, artifacts }
}

/// Blends LLM-as-Judge scores and artifacts into a passed programmatic [`EvalReport`].
///
/// Mirrors `references/openevolve/openevolve/evaluator.py:631-666`:
/// - Skips blending if `report.status != EvalStatus::Passed` or `is_failed_evaluation_map` is true.
/// - Records `llm_{name} = value * llm_feedback_weight` and `llm_average = mean(unweighted) * llm_feedback_weight`.
/// - When `"combined_score"` is present and finite, updates it to `accuracy * 0.7 + llm_average * 0.3`
///   and sets `report.primary_score = Some(blended)`.
/// - When `"combined_score"` is absent, leaves it absent and recomputes `report.primary_score`
///   as the mean of non-feature finite numeric scores (including `llm_*` and `llm_average`).
/// - Merges `judge_out.artifacts` into both `report.evidence.artifacts` and `report.measurements.artifacts`.
pub fn blend_llm_feedback(
    report: &mut EvalReport,
    judge_out: &LlmJudgeOutput,
    llm_feedback_weight: f64,
    feature_dims: &[String],
) {
    if report.status != EvalStatus::Passed
        || is_failed_evaluation_map(&report.measurements.scalar_scores)
    {
        return;
    }

    let mut llm_scores = Vec::with_capacity(judge_out.metrics.len());
    for (name, &value) in &judge_out.metrics {
        if !value.is_finite() {
            continue;
        }
        report
            .measurements
            .scalar_scores
            .insert(format!("llm_{name}"), value * llm_feedback_weight);
        llm_scores.push(value);
    }

    if !llm_scores.is_empty() {
        let llm_average = llm_scores.iter().sum::<f64>() / llm_scores.len() as f64;
        report
            .measurements
            .scalar_scores
            .insert("llm_average".to_owned(), llm_average * llm_feedback_weight);

        if let Some(&accuracy) = report.measurements.scalar_scores.get("combined_score") {
            if accuracy.is_finite() {
                let blended = accuracy * 0.7 + llm_average * 0.3;
                report
                    .measurements
                    .scalar_scores
                    .insert("combined_score".to_owned(), blended);
                report.primary_score = Some(blended);
            }
        } else {
            let (mut sum, mut count) = (0.0, 0usize);
            for (k, &v) in &report.measurements.scalar_scores {
                if v.is_finite() && !feature_dims.iter().any(|d| d == k) {
                    sum += v;
                    count += 1;
                }
            }
            if count == 0 {
                for &v in report.measurements.scalar_scores.values() {
                    if v.is_finite() {
                        sum += v;
                        count += 1;
                    }
                }
            }
            if count > 0 {
                report.primary_score = Some(sum / count as f64);
            }
        }
    }

    for (k, v) in &judge_out.artifacts {
        report.evidence.artifacts.insert(k.clone(), v.clone());
        report.measurements.artifacts.insert(k.clone(), v.clone());
    }
}

/// [`EvalPipeline`] wrapper that executes programmatic evaluation first, then optionally
/// enriches passed non-failed reports with qualitative feedback from an [`LlmFeedbackJudge`].
pub struct LlmFeedbackEvaluator {
    pub inner: Arc<dyn EvalPipeline>,
    pub judge: Arc<dyn LlmFeedbackJudge>,
    pub weight: f64,
    pub feature_dims: Vec<String>,
    pub program_suffix: String,
    pub enable_artifacts: bool,
}

impl LlmFeedbackEvaluator {
    /// Constructs a new [`LlmFeedbackEvaluator`] wrapping `inner` with `judge`.
    pub fn new(
        inner: Arc<dyn EvalPipeline>,
        judge: Arc<dyn LlmFeedbackJudge>,
        weight: f64,
        feature_dims: Vec<String>,
        program_suffix: impl Into<String>,
        enable_artifacts: bool,
    ) -> Self {
        Self {
            inner,
            judge,
            weight,
            feature_dims,
            program_suffix: program_suffix.into(),
            enable_artifacts,
        }
    }
}

#[async_trait]
impl EvalPipeline for LlmFeedbackEvaluator {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> Result<EvalReport> {
        let mut report = self.inner.evaluate(proposal, sandbox, tier).await?;
        if report.status == EvalStatus::Passed
            && !is_failed_evaluation_map(&report.measurements.scalar_scores)
        {
            match self
                .judge
                .evaluate_code(
                    &proposal.proposed_code,
                    &self.program_suffix,
                    &self.feature_dims,
                )
                .await
            {
                Ok(mut judge_out) => {
                    if !self.enable_artifacts {
                        judge_out.artifacts.clear();
                    }
                    blend_llm_feedback(&mut report, &judge_out, self.weight, &self.feature_dims);
                }
                Err(err) => {
                    tracing::warn!("LLM feedback judge failed; keeping programmatic report: {err}");
                }
            }
        }
        Ok(report)
    }
}
