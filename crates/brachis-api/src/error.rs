//! Structured API errors and tolerant typo-recovery guidance (`valid_values` + `did_you_mean`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Machine-readable recovery hint attached to invalid command/action errors.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryHint {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub valid_values: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub did_you_mean: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_command: Option<String>,
}

/// Errors produced by [`crate::BrachisService`] and backend implementations.
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("{0}")]
    InvalidInput(String),
    #[error("{message}")]
    InvalidInputWithHint { message: String, hint: RecoveryHint },
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Core(#[from] brachis_core::BrachisError),
    #[error("{0}")]
    Internal(String),
}

impl ApiError {
    /// Constructs an invalid-input error enriched with `valid_values` and `did_you_mean`.
    #[must_use]
    pub fn unknown_value(kind: &str, got: &str, valid: &[&str]) -> Self {
        let suggestion = did_you_mean(got, valid).map(str::to_owned);
        let hint = RecoveryHint {
            valid_values: valid.iter().map(|s| (*s).to_owned()).collect(),
            did_you_mean: suggestion.clone(),
            next_command: None,
        };
        let suffix = suggestion
            .as_deref()
            .map_or_else(String::new, |s| format!("; did you mean '{s}'?"));
        Self::InvalidInputWithHint {
            message: format!(
                "unknown {kind} '{got}'{suffix} (valid values: {})",
                valid.join(", ")
            ),
            hint,
        }
    }

    /// Returns any structured recovery hint associated with this error.
    #[must_use]
    pub fn recovery_hint(&self) -> Option<&RecoveryHint> {
        match self {
            Self::InvalidInputWithHint { hint, .. } => Some(hint),
            _ => None,
        }
    }

    /// Renders this error into a consistent structured JSON payload for MCP/CLI/API callers.
    #[must_use]
    pub fn to_structured_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("error".to_owned(), Value::String(self.to_string()));
        if let Some(hint) = self.recovery_hint() {
            if !hint.valid_values.is_empty() {
                map.insert(
                    "valid_values".to_owned(),
                    Value::Array(
                        hint.valid_values
                            .iter()
                            .map(|v| Value::String(v.clone()))
                            .collect(),
                    ),
                );
            }
            if let Some(ref dym) = hint.did_you_mean {
                map.insert("did_you_mean".to_owned(), Value::String(dym.clone()));
            }
            if let Some(ref next) = hint.next_command {
                map.insert("next_command".to_owned(), Value::String(next.clone()));
            }
        }
        Value::Object(map)
    }
}

/// Computes Levenshtein edit distance between two ASCII/UTF-8 strings.
#[must_use]
pub fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    if a_chars.is_empty() {
        return b_chars.len();
    }
    if b_chars.is_empty() {
        return a_chars.len();
    }
    let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
    let mut curr = vec![0usize; b_chars.len() + 1];
    for (i, &ac) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b_chars.len()]
}

/// Suggests the closest valid identifier for a mistyped user input, if reasonably close.
#[must_use]
pub fn did_you_mean<'a>(input: &str, candidates: &[&'a str]) -> Option<&'a str> {
    let norm = input.trim().to_ascii_lowercase().replace('-', "_");
    if norm.is_empty() {
        return None;
    }
    let mut best: Option<(&'a str, usize)> = None;
    for &cand in candidates {
        let cand_norm = cand.to_ascii_lowercase().replace('-', "_");
        if cand_norm == norm {
            return Some(cand);
        }
        let dist = levenshtein_distance(&norm, &cand_norm);
        let threshold = (cand_norm.chars().count() / 2).clamp(2, 5);
        if dist <= threshold && best.is_none_or(|(_, d)| dist < d) {
            best = Some((cand, dist));
        }
    }
    best.map(|(cand, _)| cand)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn did_you_mean_matches_close_typos_and_rejects_unrelated_strings() {
        let valid = ["capabilities", "init", "status", "list_runs", "snapshot"];
        assert_eq!(did_you_mean("stauts", &valid), Some("status"));
        assert_eq!(did_you_mean("list-runs", &valid), Some("list_runs"));
        assert_eq!(did_you_mean("capabilties", &valid), Some("capabilities"));
        assert_eq!(did_you_mean("zzzzzzzzzz", &valid), None);
    }

    #[test]
    fn unknown_value_produces_structured_hint_json() {
        let err = ApiError::unknown_value("action", "evlaute", &["evaluate", "precheck"]);
        let json = err.to_structured_json();
        assert_eq!(
            json.get("did_you_mean").and_then(Value::as_str),
            Some("evaluate")
        );
        assert!(json.get("valid_values").and_then(Value::as_array).is_some());
    }
}
