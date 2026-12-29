//! Normalized `[0, 1]^d` parameter space encoding/decoding over float, log-float, int, categorical, and conditional params.

use crate::code::params::ParamCondition;
use crate::error::{EvolveError, Result};
use crate::model::{TpeParamSpec, TpeSpace};
use serde_json::{Number, Value};
use std::collections::BTreeMap;

/// Normalized parameter space mapping between [`TpeParamSpec`] values and unit cube `[0, 1]^d`.
#[derive(Debug, Clone)]
pub struct SearchSpace {
    pub raw: TpeSpace,
    pub conditions: Vec<ParamCondition>,
}

impl SearchSpace {
    /// Validates and wraps a [`TpeSpace`] with optional conditional activation guards.
    pub fn from_tpe_space(raw: TpeSpace, conditions: Vec<ParamCondition>) -> Result<Self> {
        for spec in &raw.params {
            match spec {
                TpeParamSpec::Float {
                    name,
                    low,
                    high,
                    log_scale,
                } => {
                    if !low.is_finite() || !high.is_finite() || low >= high {
                        return Err(EvolveError::Validation(format!(
                            "invalid float range [{low}, {high}] for '{name}'"
                        )));
                    }
                    if *log_scale && *low <= 0.0 {
                        return Err(EvolveError::Validation(format!(
                            "log-scale float '{name}' requires low > 0"
                        )));
                    }
                }
                TpeParamSpec::Int {
                    name,
                    low,
                    high,
                    step,
                } => {
                    if low >= high {
                        return Err(EvolveError::Validation(format!(
                            "invalid int range [{low}, {high}] for '{name}'"
                        )));
                    }
                    if step.is_some_and(|s| s <= 0) {
                        return Err(EvolveError::Validation(format!(
                            "int step must be > 0 for '{name}'"
                        )));
                    }
                }
                TpeParamSpec::Categorical { name, choices } if choices.is_empty() => {
                    return Err(EvolveError::Validation(format!(
                        "categorical '{name}' requires at least one choice"
                    )));
                }
                _ => {}
            }
        }
        Ok(Self { raw, conditions })
    }

    /// Number of search dimensions.
    pub fn dim(&self) -> usize {
        self.raw.params.len()
    }
    /// Returns whether dimension `idx` is categorical.
    pub fn is_categorical(&self, idx: usize) -> bool {
        matches!(
            self.raw.params.get(idx),
            Some(TpeParamSpec::Categorical { .. })
        )
    }
    /// Number of choices for a categorical dimension (or `0` if continuous/int).
    pub fn num_choices(&self, idx: usize) -> usize {
        match self.raw.params.get(idx) {
            Some(TpeParamSpec::Categorical { choices, .. }) => choices.len(),
            _ => 0,
        }
    }
    /// Returns whether `param_name` is active given already-assigned values.
    pub fn is_active(&self, param_name: &str, values: &BTreeMap<String, Value>) -> bool {
        self.conditions
            .iter()
            .filter(|c| c.param_name == param_name)
            .all(|c| {
                values
                    .get(&c.depends_on)
                    .is_some_and(|a| c.expected_values.iter().any(|e| e == a))
            })
    }

    /// Encodes `params` into `out` without allocating (missing/inactive dims become `NaN`).
    pub fn encode_into(&self, params: &BTreeMap<String, Value>, out: &mut Vec<f64>) {
        out.clear();
        let has_conds = !self.conditions.is_empty();
        for spec in &self.raw.params {
            let name = spec_name(spec);
            let Some(val) = params.get(name) else {
                out.push(f64::NAN);
                continue;
            };
            if has_conds && !self.is_active(name, params) {
                out.push(f64::NAN);
                continue;
            }
            out.push(match spec {
                TpeParamSpec::Float {
                    low,
                    high,
                    log_scale,
                    ..
                } => val.as_f64().map_or(f64::NAN, |v| {
                    if *log_scale {
                        let (lo, hi) = (low.ln(), high.ln());
                        ((v.max(*low).ln() - lo) / (hi - lo)).clamp(0.0, 1.0)
                    } else {
                        ((v - low) / (high - low)).clamp(0.0, 1.0)
                    }
                }),
                TpeParamSpec::Int { low, high, .. } => val.as_f64().map_or(f64::NAN, |v| {
                    ((v - *low as f64) / (*high - *low) as f64).clamp(0.0, 1.0)
                }),
                TpeParamSpec::Categorical { choices, .. } => val.as_str().map_or(f64::NAN, |s| {
                    choices.iter().position(|c| c == s).unwrap_or(0) as f64
                }),
            });
        }
    }

    /// Encodes a concrete parameter map into normalized coordinates in `[0, 1]^d`.
    pub fn encode(&self, params: &BTreeMap<String, Value>) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.raw.params.len());
        self.encode_into(params, &mut out);
        out
    }

    /// Decodes a normalized vector `u` into concrete JSON parameter values.
    pub fn decode(&self, u: &[f64]) -> BTreeMap<String, Value> {
        let mut map = BTreeMap::new();
        for (i, spec) in self.raw.params.iter().enumerate() {
            let x = u.get(i).copied().unwrap_or(0.5);
            let xc = if x.is_finite() {
                x.clamp(0.0, 1.0)
            } else {
                0.5
            };
            let val = match spec {
                TpeParamSpec::Float {
                    low,
                    high,
                    log_scale,
                    ..
                } => {
                    let raw = if *log_scale {
                        let (lo, hi) = (low.ln(), high.ln());
                        (lo + xc * (hi - lo)).exp().clamp(*low, *high)
                    } else {
                        (low + xc * (high - low)).clamp(*low, *high)
                    };
                    Value::Number(Number::from_f64(raw).unwrap_or_else(|| Number::from(0)))
                }
                TpeParamSpec::Int {
                    low, high, step, ..
                } => {
                    let raw = *low as f64 + xc * (*high - *low) as f64;
                    let snapped = match step {
                        Some(s) => {
                            *low + (((raw - *low as f64) / *s as f64).round() as i64)
                                .clamp(0, (*high - *low) / *s)
                                * *s
                        }
                        None => (raw.round() as i64).clamp(*low, *high),
                    };
                    Value::Number(Number::from(snapped))
                }
                TpeParamSpec::Categorical { choices, .. } => {
                    let n = choices.len();
                    let idx = if n <= 1 {
                        0
                    } else if (0.0..=1.0).contains(&x) {
                        ((x * n as f64).floor() as usize).min(n - 1)
                    } else {
                        (x.round().max(0.0) as usize).min(n - 1)
                    };
                    Value::String(choices[idx].clone())
                }
            };
            map.insert(spec_name(spec).to_owned(), val);
        }
        map
    }

    /// Encodes a categorical choice index into its `[0, 1]` bin center.
    pub fn categorical_to_unit(&self, dim_idx: usize, choice_idx: usize) -> f64 {
        let n = self.num_choices(dim_idx).max(1);
        (choice_idx.min(n - 1) as f64 + 0.5) / n as f64
    }
}

/// Returns the parameter name of a [`TpeParamSpec`].
pub fn spec_name(spec: &TpeParamSpec) -> &str {
    match spec {
        TpeParamSpec::Float { name, .. }
        | TpeParamSpec::Int { name, .. }
        | TpeParamSpec::Categorical { name, .. } => name,
    }
}
