//! Log-space numerical helpers and strict JSON v2 bandit state codec.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use crate::error::{EvolveError, Result};

/// Wire format discriminator for Shinka-compatible bandit state envelopes.
pub const SHINKA_STATE_FORMAT: &str = "shinka-bandit-state";
/// Current schema version integer for Shinka-compatible bandit state envelopes.
pub const SHINKA_STATE_VERSION: u64 = 2;

/// Numerically stable `log(exp(x_log) + exp(y_log))`.
#[must_use]
pub fn logadd(x_log: f64, y_log: f64) -> f64 {
    if x_log == f64::NEG_INFINITY {
        return y_log;
    }
    if y_log == f64::NEG_INFINITY {
        return x_log;
    }
    let m = x_log.max(y_log);
    if !m.is_finite() {
        m
    } else {
        m + ((x_log - m).exp() + (y_log - m).exp()).ln()
    }
}

/// Numerically stable `log(exp(a_log) - exp(b_log))` (returns `-inf` when `a < b`).
#[must_use]
pub fn logdiffexp(a_log: f64, b_log: f64) -> f64 {
    let d = a_log - b_log;
    if d < 0.0 || d.is_nan() {
        f64::NEG_INFINITY
    } else {
        a_log + (-(-d).exp()).ln_1p()
    }
}

/// Numerically stable `log(exp(z) - 1)` matching Shinka `_logexpm1`.
#[must_use]
pub fn logexpm1(z: f64) -> f64 {
    if z > 50.0 {
        z
    } else if z <= 0.0 {
        f64::NEG_INFINITY
    } else {
        z.exp_m1().ln()
    }
}

/// Strict JSON v2 non-finite float encoder/decoder matching `shinka/llm/bandit_state.py`.
pub struct BanditStateCodec;

impl BanditStateCodec {
    /// Wraps fields into strict JSON v2 with `format`, `version`, `non_finite_fields`, `state`.
    #[must_use]
    pub fn encode_document(
        raw_fields: Vec<(&str, Value)>,
        non_finite_values: &[(&str, &Vec<f64>)],
        non_finite_scalars: &[(&str, f64)],
    ) -> Value {
        let (mut state_map, mut nf_fields, mut seen) = (Map::new(), Vec::new(), BTreeSet::new());
        for (k, v) in raw_fields {
            state_map.insert(k.to_owned(), v);
        }
        for &(k, vals) in non_finite_values {
            let nf = vals.iter().any(|x| !x.is_finite());
            if nf && seen.insert(k) {
                nf_fields.push(k.to_owned());
            }
            state_map.insert(
                k.to_owned(),
                Value::Array(
                    vals.iter()
                        .map(|&x| {
                            if nf {
                                encode_f64_tagged(x)
                            } else {
                                Value::from(x)
                            }
                        })
                        .collect(),
                ),
            );
        }
        for &(k, val) in non_finite_scalars {
            let nf = !val.is_finite();
            if nf && seen.insert(k) {
                nf_fields.push(k.to_owned());
            }
            state_map.insert(
                k.to_owned(),
                if nf {
                    encode_f64_tagged(val)
                } else {
                    Value::from(val)
                },
            );
        }
        serde_json::json!({ "format": SHINKA_STATE_FORMAT, "version": SHINKA_STATE_VERSION, "non_finite_fields": nf_fields, "state": state_map })
    }

    /// Validates and extracts `(state_map, non_finite_field_set)` from strict JSON v1/v2.
    pub fn decode_document(doc: &Value) -> Result<(&Map<String, Value>, BTreeSet<String>)> {
        let obj = doc
            .as_object()
            .ok_or_else(|| EvolveError::Validation("bandit state must be a JSON object".into()))?;
        if obj.get("format").and_then(Value::as_str) != Some(SHINKA_STATE_FORMAT) {
            return Err(EvolveError::Validation(format!(
                "unknown bandit state format: {:?}",
                obj.get("format")
            )));
        }
        if !matches!(obj.get("version").and_then(Value::as_u64), Some(1 | 2)) {
            return Err(EvolveError::Validation(format!(
                "unsupported bandit state version: {:?}",
                obj.get("version")
            )));
        }
        let state = obj
            .get("state")
            .and_then(Value::as_object)
            .ok_or_else(|| EvolveError::Validation("bandit state missing 'state' object".into()))?;
        let mut nf = BTreeSet::new();
        if let Some(arr) = obj.get("non_finite_fields") {
            for item in arr.as_array().ok_or_else(|| {
                EvolveError::Validation("non_finite_fields must be an array".into())
            })? {
                nf.insert(
                    item.as_str()
                        .ok_or_else(|| {
                            EvolveError::Validation(
                                "non_finite_fields entries must be strings".into(),
                            )
                        })?
                        .to_owned(),
                );
            }
        }
        Ok((state, nf))
    }
}

/// Encodes non-finite floats as strict JSON strings (`"NaN"`, `"Infinity"`, `"-Infinity"`).
pub(crate) fn encode_f64_tagged(v: f64) -> Value {
    if v.is_nan() {
        Value::String("NaN".into())
    } else if v == f64::INFINITY {
        Value::String("Infinity".into())
    } else if v == f64::NEG_INFINITY {
        Value::String("-Infinity".into())
    } else {
        Value::from(v)
    }
}

pub(super) fn decode_f64(val: &Value, allow_tagged: bool) -> Result<f64> {
    if let Some(f) = val.as_f64() {
        return Ok(f);
    }
    if allow_tagged && let Some(s) = val.as_str() {
        return match s {
            "Infinity" => Ok(f64::INFINITY),
            "-Infinity" => Ok(f64::NEG_INFINITY),
            "NaN" => Ok(f64::NAN),
            other => Err(EvolveError::Validation(format!(
                "invalid non-finite float string '{other}'"
            ))),
        };
    }
    Err(EvolveError::Validation(format!(
        "expected float value, got {val}"
    )))
}

pub(super) fn decode_f64_vec(
    state: &Map<String, Value>,
    key: &str,
    nf: &BTreeSet<String>,
    len: usize,
) -> Result<Vec<f64>> {
    let Some(val) = state.get(key) else {
        return Ok(vec![0.0; len]);
    };
    let arr = val
        .as_array()
        .ok_or_else(|| EvolveError::Validation(format!("bandit field '{key}' must be an array")))?;
    let tagged = nf.contains(key);
    arr.iter().map(|v| decode_f64(v, tagged)).collect()
}
