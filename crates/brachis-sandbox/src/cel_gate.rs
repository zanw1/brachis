//! Pure-Rust CEL predicate gate for routing, admission, and bucket classification.
//!
//! Compiles CEL expressions once via [`cel::Program::compile`], validates every referenced
//! variable and function through [`cel::Program::references`] at load time, and evaluates
//! statelessly against finite typed metrics.

use std::collections::{BTreeMap, BTreeSet};

use cel::{Context, Program, Value};
use serde::{Deserialize, Serialize};

use crate::{SandboxError, SandboxResult};

/// Default allowlist of pure built-in CEL operators and conversion functions.
pub const DEFAULT_SAFE_CEL_FUNCTIONS: &[&str] = &[
    "_==_",
    "_!=_",
    "_<_",
    "_<=_",
    "_>_",
    "_>=_",
    "_&&_",
    "_||_",
    "!_",
    "_+_",
    "_-_",
    "_*_",
    "_/_",
    "_%_",
    "-_",
    "_?_:_",
    "@in",
    "in",
    "size",
    "has",
    "int",
    "uint",
    "double",
    "bool",
    "string",
    "contains",
    "startsWith",
    "endsWith",
    "matches",
];

/// Typed metric value supplied to stateless CEL gate evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CelMetricValue {
    /// Signed 64-bit integer metric.
    Int(i64),
    /// Unsigned 64-bit integer metric.
    UInt(u64),
    /// Finite IEEE-754 floating-point metric.
    Float(f64),
    /// Boolean flag metric.
    Bool(bool),
    /// String label metric.
    Str(String),
}

impl CelMetricValue {
    fn to_cel_value(&self) -> SandboxResult<Value> {
        match self {
            Self::Int(v) => Ok(Value::Int(*v)),
            Self::UInt(v) => Ok(Value::UInt(*v)),
            Self::Float(v) => {
                if !v.is_finite() {
                    return Err(SandboxError::CelEval(format!(
                        "non-finite float metric `{v}` is disallowed"
                    )));
                }
                Ok(Value::Float(*v))
            }
            Self::Bool(v) => Ok(Value::Bool(*v)),
            Self::Str(v) => Ok(Value::String(v.clone().into())),
        }
    }
}

/// Precompiled, whitelist-validated CEL boolean predicate.
pub struct CelGatePredicate {
    source: String,
    program: Program,
    allowed_vars: BTreeSet<String>,
    referenced_vars: BTreeSet<String>,
    referenced_fns: BTreeSet<String>,
}

impl std::fmt::Debug for CelGatePredicate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CelGatePredicate")
            .field("source", &self.source)
            .field("allowed_vars", &self.allowed_vars)
            .field("referenced_vars", &self.referenced_vars)
            .field("referenced_fns", &self.referenced_fns)
            .finish()
    }
}

impl CelGatePredicate {
    /// Compiles `source` and validates that all referenced variables lie in `allowed_vars`
    /// and all referenced functions lie in [`DEFAULT_SAFE_CEL_FUNCTIONS`].
    pub fn compile<I, S>(source: &str, allowed_vars: I) -> SandboxResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::compile_with_functions(
            source,
            allowed_vars,
            DEFAULT_SAFE_CEL_FUNCTIONS.iter().copied(),
        )
    }

    /// Compiles `source` using explicit variable and function allowlists.
    pub fn compile_with_functions<IV, SV, IF, SF>(
        source: &str,
        allowed_vars: IV,
        allowed_fns: IF,
    ) -> SandboxResult<Self>
    where
        IV: IntoIterator<Item = SV>,
        SV: Into<String>,
        IF: IntoIterator<Item = SF>,
        SF: Into<String>,
    {
        let trimmed = source.trim();
        if trimmed.is_empty() {
            return Err(SandboxError::CelInvalid(
                "predicate source must not be empty".to_owned(),
            ));
        }
        let program = Program::compile(trimmed)
            .map_err(|e| SandboxError::CelInvalid(format!("failed to compile `{trimmed}`: {e}")))?;
        let allowed_var_set: BTreeSet<String> = allowed_vars.into_iter().map(Into::into).collect();
        let allowed_fn_set: BTreeSet<String> = allowed_fns.into_iter().map(Into::into).collect();
        let refs = program.references();
        let mut referenced_vars = BTreeSet::new();
        for var in refs.variables() {
            if !allowed_var_set.contains(var) {
                return Err(SandboxError::CelDisallowedVariable {
                    variable: var.to_owned(),
                    allowed_vars: allowed_var_set.iter().cloned().collect(),
                });
            }
            referenced_vars.insert(var.to_owned());
        }
        let mut referenced_fns = BTreeSet::new();
        for func in refs.functions() {
            if !allowed_fn_set.contains(func) {
                return Err(SandboxError::CelDisallowedFunction {
                    function: func.to_owned(),
                });
            }
            referenced_fns.insert(func.to_owned());
        }
        Ok(Self {
            source: trimmed.to_owned(),
            program,
            allowed_vars: allowed_var_set,
            referenced_vars,
            referenced_fns,
        })
    }

    /// Returns the trimmed original CEL expression.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Returns the validated variable names referenced by this predicate.
    #[must_use]
    pub fn referenced_vars(&self) -> &BTreeSet<String> {
        &self.referenced_vars
    }

    /// Returns the validated function/operator names referenced by this predicate.
    #[must_use]
    pub fn referenced_fns(&self) -> &BTreeSet<String> {
        &self.referenced_fns
    }

    /// Evaluates the predicate statelessly against `metrics`, requiring a boolean result.
    pub fn eval_bool(&self, metrics: &BTreeMap<String, CelMetricValue>) -> SandboxResult<bool> {
        let mut ctx = Context::default();
        for var in &self.referenced_vars {
            let val = metrics.get(var).ok_or_else(|| {
                SandboxError::CelEval(format!("missing required metric variable `{var}`"))
            })?;
            let cel_val = val.to_cel_value()?;
            ctx.add_variable_from_value(var.clone(), cel_val);
        }
        match self.program.execute(&ctx) {
            Ok(Value::Bool(flag)) => Ok(flag),
            Ok(other) => Err(SandboxError::CelEval(format!(
                "predicate `{}` returned non-boolean value `{other:?}`",
                self.source
            ))),
            Err(err) => Err(SandboxError::CelEval(format!(
                "predicate `{}` failed: {err}",
                self.source
            ))),
        }
    }

    /// Evaluates the predicate and returns a string bucket label if `true`, else `None`.
    pub fn eval_bucket<'a>(
        &self,
        metrics: &BTreeMap<String, CelMetricValue>,
        label: &'a str,
    ) -> SandboxResult<Option<&'a str>> {
        self.eval_bool(metrics)
            .map(|matched| matched.then_some(label))
    }
}

/// Evaluates an ordered list of `(bucket_label, predicate)` rules, returning the first match.
pub fn classify_bucket<'a>(
    rules: &'a [(String, CelGatePredicate)],
    metrics: &BTreeMap<String, CelMetricValue>,
    fallback: &'a str,
) -> SandboxResult<&'a str> {
    for (label, pred) in rules {
        if pred.eval_bool(metrics)? {
            return Ok(label.as_str());
        }
    }
    Ok(fallback)
}
