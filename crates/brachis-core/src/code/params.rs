//! Parsing and lossless in-place substitution for `EVOLVE-PARAM(...)` annotations.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};

use crate::error::{BrachisError, Result};
use crate::model::{TpeParamSpec, TpeSpace};

const PARAM_MARKERS: [&str; 2] = ["BRACHIS-PARAM(", "EVOLVE-PARAM("];

fn find_param_marker(haystack: &str) -> Option<(usize, &'static str)> {
    PARAM_MARKERS
        .iter()
        .filter_map(|m| haystack.find(m).map(|idx| (idx, *m)))
        .min_by_key(|(idx, _)| *idx)
}

/// Byte-exact location and formatting metadata for one tunable literal in source code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamBinding {
    pub name: String,
    pub spec: TpeParamSpec,
    pub value_start: usize,
    pub value_end: usize,
    pub original_literal: String,
    pub initial_value: Value,
}

/// Optional activation guard (`when=parent==value`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamCondition {
    pub param_name: String,
    pub depends_on: String,
    pub expected_values: Vec<Value>,
}

/// Parsed tunable parameter schema bound to a specific source template.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ParamSchema {
    pub space: TpeSpace,
    pub bindings: Vec<ParamBinding>,
    pub conditions: Vec<ParamCondition>,
}

impl ParamSchema {
    pub fn binding(&self, name: &str) -> Option<&ParamBinding> {
        self.bindings.iter().find(|b| b.name == name)
    }
    pub fn is_active(&self, param_name: &str, values: &BTreeMap<String, Value>) -> bool {
        self.conditions
            .iter()
            .filter(|c| c.param_name == param_name)
            .all(|c| {
                values
                    .get(&c.depends_on)
                    .is_some_and(|v| c.expected_values.iter().any(|e| e == v))
            })
    }
}

#[inline]
fn step_quote(b: u8, quote: &mut Option<u8>, esc: &mut bool) -> bool {
    if let Some(q) = *quote {
        if *esc {
            *esc = false;
        } else if b == b'\\' {
            *esc = true;
        } else if b == q {
            *quote = None;
        }
        true
    } else if matches!(b, b'"' | b'\'') {
        *quote = Some(b);
        true
    } else {
        false
    }
}

/// Returns `true` when `name` is a valid ASCII identifier (`[A-Za-z_][A-Za-z0-9_]*`).
#[must_use]
pub fn is_valid_param_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Computes a parameter-value-invariant skeleton SHA-256 digest over `code` by substituting
/// canonical zero/first-choice placeholders for all `EVOLVE-PARAM(...)` bindings (`Section 6.2`).
#[must_use]
pub fn compute_param_skeleton_hash(code: &str) -> String {
    if let Ok(schema) = parse_evolve_params(code) {
        let mut canonical_vals = std::collections::BTreeMap::new();
        for spec in &schema.space.params {
            match spec {
                TpeParamSpec::Int { name, low, .. } => {
                    canonical_vals.insert(name.clone(), serde_json::json!(*low));
                }
                TpeParamSpec::Float { name, low, .. } => {
                    canonical_vals.insert(name.clone(), serde_json::json!(*low));
                }
                TpeParamSpec::Categorical { name, choices } => {
                    if let Some(first) = choices.first() {
                        canonical_vals
                            .insert(name.clone(), serde_json::Value::String(first.clone()));
                    }
                }
            }
        }
        if let Ok(norm) = substitute_evolve_params(code, &canonical_vals) {
            return crate::eval::manifest::sha256_hex(norm.as_bytes());
        }
    }
    crate::eval::manifest::sha256_hex(code.as_bytes())
}

/// Parses all `EVOLVE-PARAM(...)` annotations from `code`, jumping straight between markers.
pub fn parse_evolve_params(code: &str) -> Result<ParamSchema> {
    let (mut specs, mut bindings, mut conditions) = (Vec::new(), Vec::new(), Vec::new());
    let (mut pending, mut pos) = (None::<(&str, Vec<ParamCondition>)>, 0usize);

    while let Some((rel, _marker)) = find_param_marker(&code[pos..]) {
        let abs = pos + rel;
        let line_start = code[..abs].rfind('\n').map_or(0, |i| i + 1);
        let line_end = code[abs..].find('\n').map_or(code.len(), |i| abs + i + 1);
        let line = code[line_start..line_end].trim_end_matches(['\r', '\n']);

        if let Some((cs, args)) = extract_annotation_args(line) {
            let code_part = &line[..cs];
            let inferred_name = if !code_part.trim().is_empty() {
                infer_lhs_identifier(code_part)
            } else {
                peek_next_assignment_line(&code[line_end..]).and_then(infer_lhs_identifier)
            };
            let (spec, conds) = parse_param_spec_with_inferred_name(args, inferred_name)?;
            if code_part.trim().is_empty() {
                pending = Some((args, conds));
                let mut cur = line_end;
                while cur < code.len() {
                    let nl = code[cur..].find('\n').map_or(code.len(), |i| cur + i + 1);
                    let next = code[cur..nl].trim_end_matches(['\r', '\n']);
                    let t = next.trim();
                    if find_param_marker(next).is_some() && extract_annotation_args(next).is_some()
                    {
                        break;
                    }
                    if !t.is_empty()
                        && !(t.starts_with('#')
                            || t.starts_with("//")
                            || t.starts_with("--")
                            || t.starts_with("/*"))
                    {
                        if let Some((_, pc)) = pending.take() {
                            register(
                                bind_assignment(next, cur, spec)?,
                                pc,
                                &mut specs,
                                &mut bindings,
                                &mut conditions,
                            )?;
                        }
                        pos = nl;
                        break;
                    }
                    cur = nl;
                }
                if pending.is_some() {
                    pos = cur;
                    if cur >= code.len() {
                        break;
                    }
                }
                continue;
            }
            register(
                bind_assignment(code_part, line_start, spec)?,
                conds,
                &mut specs,
                &mut bindings,
                &mut conditions,
            )?;
        }
        pos = line_end;
    }

    if let Some((args, _)) = pending {
        return Err(BrachisError::Validation(format!(
            "dangling EVOLVE-PARAM({args}) annotation with no following assignment line"
        )));
    }
    Ok(ParamSchema {
        space: TpeSpace { params: specs },
        bindings,
        conditions,
    })
}

fn register(
    b: ParamBinding,
    conds: Vec<ParamCondition>,
    specs: &mut Vec<TpeParamSpec>,
    bindings: &mut Vec<ParamBinding>,
    conditions: &mut Vec<ParamCondition>,
) -> Result<()> {
    if bindings.iter().any(|x| x.name == b.name) {
        return Err(BrachisError::Validation(format!(
            "duplicate EVOLVE-PARAM name: {}",
            b.name
        )));
    }
    specs.push(b.spec.clone());
    bindings.push(b);
    conditions.extend(conds);
    Ok(())
}

fn extract_annotation_args(line: &str) -> Option<(usize, &str)> {
    let bytes = line.as_bytes();
    let (mut quote, mut esc, mut i, mut cs) = (None, false, 0usize, None);
    while i < bytes.len() {
        let b = bytes[i];
        if !step_quote(b, &mut quote, &mut esc)
            && (b == b'#'
                || (i + 1 < bytes.len()
                    && ((b == b'/' && matches!(bytes[i + 1], b'/' | b'*'))
                        || (b == b'-' && bytes[i + 1] == b'-'))))
        {
            cs = Some(i);
            break;
        }
        i += 1;
    }
    let cs = cs?;
    let (idx, marker) = find_param_marker(&line[cs..])?;
    let rest = &line[cs..][idx + marker.len()..];
    let (mut depth, mut quote, mut esc) = (1usize, None, false);
    for (idx, &b) in rest.as_bytes().iter().enumerate() {
        if !step_quote(b, &mut quote, &mut esc) {
            if b == b'(' {
                depth += 1;
            } else if b == b')' {
                depth -= 1;
                if depth == 0 {
                    return Some((cs, &rest[..idx]));
                }
            }
        }
    }
    None
}

fn split_top_level(input: &str) -> Vec<&str> {
    let (mut parts, mut start, mut depth, mut quote, mut esc) =
        (Vec::with_capacity(8), 0usize, 0usize, None, false);
    for (idx, &b) in input.as_bytes().iter().enumerate() {
        if !step_quote(b, &mut quote, &mut esc) {
            match b {
                b'[' | b'(' => depth += 1,
                b']' | b')' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => {
                    parts.push(input[start..idx].trim());
                    start = idx + 1;
                }
                _ => {}
            }
        }
    }
    let tail = input[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn infer_lhs_identifier(code_part: &str) -> Option<&str> {
    let lhs = code_part.split('=').next()?.split(':').next()?.trim();
    let ident = lhs.split_whitespace().last()?;
    is_valid_param_identifier(ident).then_some(ident)
}

fn peek_next_assignment_line(rest: &str) -> Option<&str> {
    for line in rest.lines() {
        let t = line.trim();
        if t.is_empty()
            || t.starts_with('#')
            || t.starts_with("//")
            || t.starts_with("--")
            || t.starts_with("/*")
        {
            continue;
        }
        return Some(line);
    }
    None
}

fn parse_param_spec_with_inferred_name(
    args: &str,
    inferred_name: Option<&str>,
) -> Result<(TpeParamSpec, Vec<ParamCondition>)> {
    let parts = split_top_level(args);
    let raw_first = parts
        .first()
        .ok_or_else(|| BrachisError::Validation("empty EVOLVE-PARAM()".to_owned()))?
        .trim();
    let first_kind = raw_first.trim_matches(['"', '\'']);
    // Support positional shorthand `# EVOLVE-PARAM(int, 6, 13[, step])` or `(float, 0.1, 1.0)`
    // by inferring the parameter name from the LHS identifier of the annotated assignment.
    if parts.len() >= 3
        && !parts[1].contains('=')
        && !parts[2].contains('=')
        && matches!(
            first_kind.to_ascii_lowercase().as_str(),
            "int" | "integer" | "float" | "real"
        )
        && let Some(lhs_name) = inferred_name
    {
        let mut rewritten = format!(
            "{lhs_name}, type={first_kind}, low={}, high={}",
            parts[1], parts[2]
        );
        if let Some(step_tok) = parts.get(3) {
            if step_tok.contains('=') {
                rewritten.push_str(&format!(", {step_tok}"));
            } else {
                rewritten.push_str(&format!(", step={step_tok}"));
            }
        }
        for extra in parts.iter().skip(4) {
            rewritten.push_str(&format!(", {extra}"));
        }
        return parse_param_spec(&rewritten);
    }
    parse_param_spec(args)
}

fn parse_param_spec(args: &str) -> Result<(TpeParamSpec, Vec<ParamCondition>)> {
    let parts = split_top_level(args);
    let raw_first = parts
        .first()
        .ok_or_else(|| BrachisError::Validation("empty EVOLVE-PARAM()".to_owned()))?
        .trim();
    let unwrapped_first = if let Some((k, v)) = raw_first.split_once('=') {
        if k.trim() != "name" {
            return Err(BrachisError::Validation(format!(
                "first EVOLVE-PARAM argument must be parameter name or name=..., got '{raw_first}'"
            )));
        }
        v.trim()
    } else {
        raw_first
    };
    let name = unwrapped_first.trim_matches(['"', '\'']).trim();
    if !is_valid_param_identifier(name) {
        return Err(BrachisError::Validation(format!(
            "EVOLVE-PARAM requires a valid identifier name, got '{raw_first}'"
        )));
    }
    let (mut kind, mut low, mut high, mut step, mut log_scale, mut choices, mut conds) =
        (None, None, None, None, false, None, Vec::new());

    for part in &parts[1..] {
        let (k, v) = part.split_once('=').ok_or_else(|| {
            BrachisError::Validation(format!("invalid EVOLVE-PARAM field '{part}' for '{name}'"))
        })?;
        let (key, val) = (k.trim(), v.trim());
        match key {
            "type" => kind = Some(val.trim_matches(['"', '\''])),
            "low" => low = Some(val),
            "high" => high = Some(val),
            "step" => {
                let p: i64 = val.parse().map_err(|_| {
                    BrachisError::Validation(format!("invalid step '{val}' for '{name}'"))
                })?;
                if p <= 0 {
                    return Err(BrachisError::Validation(format!(
                        "step must be positive for '{name}'"
                    )));
                }
                step = Some(p);
            }
            "log" => {
                log_scale = if val.eq_ignore_ascii_case("true")
                    || val == "1"
                    || val.eq_ignore_ascii_case("yes")
                {
                    true
                } else if val.eq_ignore_ascii_case("false")
                    || val == "0"
                    || val.eq_ignore_ascii_case("no")
                {
                    false
                } else {
                    return Err(BrachisError::Validation(format!(
                        "invalid log flag '{val}' for '{name}'"
                    )));
                }
            }
            "choices" => {
                let inner = val
                    .strip_prefix('[')
                    .and_then(|s| s.strip_suffix(']'))
                    .ok_or_else(|| {
                        BrachisError::Validation(format!(
                            "choices must be bracketed list for '{name}'"
                        ))
                    })?;
                let items: Vec<String> = split_top_level(inner)
                    .into_iter()
                    .map(|s| s.trim_matches(['"', '\'']).to_owned())
                    .collect();
                if items.is_empty() {
                    return Err(BrachisError::Validation(format!(
                        "choices must not be empty for '{name}'"
                    )));
                }
                choices = Some(items);
            }
            "when" => {
                let (dep, exp) = val.split_once("==").ok_or_else(|| {
                    BrachisError::Validation(format!(
                        "unsupported when clause '{val}' for '{name}'"
                    ))
                })?;
                let raw = exp.trim();
                let ev = raw
                    .parse::<i64>()
                    .map(|i| Value::Number(Number::from(i)))
                    .or_else(|_| {
                        raw.parse::<f64>()
                            .ok()
                            .and_then(Number::from_f64)
                            .map(Value::Number)
                            .ok_or(())
                    })
                    .unwrap_or_else(|_| match raw {
                        "true" | "True" => Value::Bool(true),
                        "false" | "False" => Value::Bool(false),
                        _ => Value::String(raw.trim_matches(['"', '\'']).to_owned()),
                    });
                conds.push(ParamCondition {
                    param_name: name.to_owned(),
                    depends_on: dep.trim().to_owned(),
                    expected_values: vec![ev],
                });
            }
            other => {
                return Err(BrachisError::Validation(format!(
                    "unknown EVOLVE-PARAM option '{other}' for '{name}'"
                )));
            }
        }
    }

    let kind = kind.unwrap_or(if choices.is_some() { "cat" } else { "float" });
    let name = name.to_owned();
    fn req<'a>(o: Option<&'a str>, k: &str, kind: &str, name: &str) -> Result<&'a str> {
        o.ok_or_else(|| BrachisError::Validation(format!("missing {k} for {kind} '{name}'")))
    }
    let spec = if kind.eq_ignore_ascii_case("float") || kind.eq_ignore_ascii_case("real") {
        let lo: f64 = req(low, "low", kind, &name)?
            .parse()
            .map_err(|_| BrachisError::Validation(format!("invalid low for '{name}'")))?;
        let hi: f64 = req(high, "high", kind, &name)?
            .parse()
            .map_err(|_| BrachisError::Validation(format!("invalid high for '{name}'")))?;
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(BrachisError::Validation(format!(
                "float bounds must satisfy finite low < high for '{name}'"
            )));
        }
        if log_scale && lo <= 0.0 {
            return Err(BrachisError::Validation(format!(
                "log-scale float '{name}' requires low > 0"
            )));
        }
        TpeParamSpec::Float {
            name,
            low: lo,
            high: hi,
            log_scale,
        }
    } else if kind.eq_ignore_ascii_case("int") || kind.eq_ignore_ascii_case("integer") {
        let lo: i64 = req(low, "low", kind, &name)?
            .parse()
            .map_err(|_| BrachisError::Validation(format!("invalid low for '{name}'")))?;
        let hi: i64 = req(high, "high", kind, &name)?
            .parse()
            .map_err(|_| BrachisError::Validation(format!("invalid high for '{name}'")))?;
        if lo >= hi {
            return Err(BrachisError::Validation(format!(
                "int bounds must satisfy low < high for '{name}'"
            )));
        }
        TpeParamSpec::Int {
            name,
            low: lo,
            high: hi,
            step,
        }
    } else if kind.eq_ignore_ascii_case("cat") || kind.eq_ignore_ascii_case("categorical") {
        let choices = choices.ok_or_else(|| {
            BrachisError::Validation(format!("missing choices for categorical '{name}'"))
        })?;
        TpeParamSpec::Categorical { name, choices }
    } else {
        return Err(BrachisError::Validation(format!(
            "unknown EVOLVE-PARAM type '{kind}' for '{name}'"
        )));
    };
    Ok((spec, conds))
}

fn spec_name(spec: &TpeParamSpec) -> &str {
    match spec {
        TpeParamSpec::Float { name, .. }
        | TpeParamSpec::Int { name, .. }
        | TpeParamSpec::Categorical { name, .. } => name,
    }
}

fn bind_assignment(
    code_part: &str,
    line_offset: usize,
    spec: TpeParamSpec,
) -> Result<ParamBinding> {
    let sep = code_part
        .find('=')
        .or_else(|| code_part.rfind(':'))
        .ok_or_else(|| {
            BrachisError::Validation(format!(
                "EVOLVE-PARAM '{}' must annotate an assignment line",
                spec_name(&spec)
            ))
        })?;
    let after = &code_part[sep + 1..];
    let lead = after.len() - after.trim_start().len();
    let lit = after[lead..]
        .trim_end()
        .trim_end_matches([';', ','])
        .trim_end();
    if lit.is_empty() {
        return Err(BrachisError::Validation(format!(
            "missing literal value for EVOLVE-PARAM '{}'",
            spec_name(&spec)
        )));
    }
    let initial_value = match &spec {
        TpeParamSpec::Float { name, .. } => {
            let v: f64 = if lit.contains('_') {
                lit.replace('_', "").parse()
            } else {
                lit.parse()
            }
            .map_err(|_| {
                BrachisError::Validation(format!(
                    "expected float literal for '{name}', got '{lit}'"
                ))
            })?;
            Number::from_f64(v).map(Value::Number).ok_or_else(|| {
                BrachisError::Validation(format!("non-finite float literal for '{name}'"))
            })?
        }
        TpeParamSpec::Int { name, .. } => {
            let v: i64 = if lit.contains('_') {
                lit.replace('_', "").parse()
            } else {
                lit.parse()
            }
            .map_err(|_| {
                BrachisError::Validation(format!("expected int literal for '{name}', got '{lit}'"))
            })?;
            Value::Number(Number::from(v))
        }
        TpeParamSpec::Categorical { name, choices } => {
            let s = lit.trim_matches(['"', '\'']);
            if !choices.iter().any(|c| c == s) {
                return Err(BrachisError::Validation(format!(
                    "initial value '{s}' for '{name}' not in choices {choices:?}"
                )));
            }
            Value::String(s.to_owned())
        }
    };
    let start = line_offset + sep + 1 + lead;
    Ok(ParamBinding {
        name: spec_name(&spec).to_owned(),
        spec,
        value_start: start,
        value_end: start + lit.len(),
        original_literal: lit.to_owned(),
        initial_value,
    })
}

/// Extracts the current parameter values declared in `code`.
pub fn extract_current_param_values(code: &str) -> Result<BTreeMap<String, Value>> {
    Ok(parse_evolve_params(code)?
        .bindings
        .into_iter()
        .map(|b| (b.name, b.initial_value))
        .collect())
}

/// Losslessly substitutes `EVOLVE-PARAM` values into `code` in a single forward pass.
pub fn substitute_evolve_params(code: &str, values: &BTreeMap<String, Value>) -> Result<String> {
    let schema = parse_evolve_params(code)?;
    let (mut out, mut tmp, mut cursor) = (
        String::with_capacity(code.len() + 64),
        String::with_capacity(32),
        0usize,
    );
    for b in &schema.bindings {
        if let Some(val) = values.get(&b.name) {
            out.push_str(&code[cursor..b.value_start]);
            write_formatted(val, b, &mut out, &mut tmp)?;
            cursor = b.value_end;
        }
    }
    out.push_str(&code[cursor..]);
    Ok(out)
}

fn write_formatted(
    val: &Value,
    b: &ParamBinding,
    out: &mut String,
    tmp: &mut String,
) -> Result<()> {
    match &b.spec {
        TpeParamSpec::Float {
            name, low, high, ..
        } => {
            let f = val.as_f64().ok_or_else(|| {
                BrachisError::Validation(format!("expected numeric value for float '{name}'"))
            })?;
            if !f.is_finite() {
                return Err(BrachisError::Validation(format!(
                    "non-finite value for float '{name}'"
                )));
            }
            if f < *low - 1e-12 || f > *high + 1e-12 {
                return Err(BrachisError::Validation(format!(
                    "value {f} out of bounds [{low}, {high}] for '{name}'"
                )));
            }
            if b.original_literal.contains(['e', 'E'])
                || (f.abs() > 0.0 && !(1e-4..1e6).contains(&f.abs()))
            {
                write!(out, "{f:.8e}").expect("infallible String fmt");
            } else {
                tmp.clear();
                write!(tmp, "{f:.10}").expect("infallible String fmt");
                let trimmed = if tmp.contains('.') {
                    tmp.trim_end_matches('0')
                } else {
                    tmp.as_str()
                };
                out.push_str(trimmed);
                if trimmed.ends_with('.') {
                    out.push('0');
                }
            }
        }
        TpeParamSpec::Int {
            name,
            low,
            high,
            step,
        } => {
            let i = val
                .as_i64()
                .map(Ok)
                .or_else(|| {
                    val.as_f64().map(|f| {
                        if f.is_finite() {
                            Ok(f.round() as i64)
                        } else {
                            Err("non-finite value")
                        }
                    })
                })
                .unwrap_or(Err("expected integer value"))
                .map_err(|m| BrachisError::Validation(format!("{m} for int '{name}'")))?;
            if i < *low || i > *high {
                return Err(BrachisError::Validation(format!(
                    "value {i} out of bounds [{low}, {high}] for '{name}'"
                )));
            }
            if let Some(s) = step
                && (i - *low).rem_euclid(*s) != 0
            {
                return Err(BrachisError::Validation(format!(
                    "value {i} does not align with step={s} from low={low} for '{name}'"
                )));
            }
            write!(out, "{i}").expect("infallible String fmt");
        }
        TpeParamSpec::Categorical { name, choices } => {
            let s = val.as_str().ok_or_else(|| {
                BrachisError::Validation(format!("expected string value for categorical '{name}'"))
            })?;
            if !choices.iter().any(|c| c == s) {
                return Err(BrachisError::Validation(format!(
                    "value '{s}' not in choices {choices:?} for '{name}'"
                )));
            }
            let q = if b.original_literal.starts_with('\'') {
                '\''
            } else {
                '"'
            };
            out.push(q);
            out.push_str(s);
            out.push(q);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_roundtrips_python_and_rust_params() {
        let src = "\
HEADER = 'keep'\n\
LR = 1e-3  # EVOLVE-PARAM(lr, low=1e-5, high=0.1, type=float, log=true)\n\
# EVOLVE-PARAM(depth, low=2, high=16, type=int, step=2)\n\
DEPTH = 4\n\
MODE = 'fast'  # EVOLVE-PARAM(mode, type=cat, choices=[\"fast\", \"exact\"])\n\
ALPHA = 0.25  # EVOLVE-PARAM(alpha, low=0.0, high=1.0, type=float, when=mode==\"exact\")\n";
        let schema = parse_evolve_params(src).unwrap();
        assert_eq!((schema.space.params.len(), schema.conditions.len()), (4, 1));
        let cur = extract_current_param_values(src).unwrap();
        assert!(
            cur["mode"] == Value::String("fast".to_owned()) && !schema.is_active("alpha", &cur)
        );

        let next = BTreeMap::from([
            ("lr".to_owned(), serde_json::json!(0.005)),
            ("depth".to_owned(), serde_json::json!(8)),
            ("mode".to_owned(), serde_json::json!("exact")),
            ("alpha".to_owned(), serde_json::json!(0.75)),
        ]);
        assert!(schema.is_active("alpha", &next));
        let replaced = substitute_evolve_params(src, &next).unwrap();
        assert!(
            replaced.starts_with("HEADER = 'keep'\n")
                && replaced.contains("DEPTH = 8\n")
                && replaced.contains("MODE = 'exact'")
                && replaced.contains("ALPHA = 0.75")
        );
        assert!(
            (extract_current_param_values(&replaced).unwrap()["lr"]
                .as_f64()
                .unwrap()
                - 0.005)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn parses_slash_comment_rust_style() {
        let src =
            "const THRESH: usize = 16; // EVOLVE-PARAM(thresh, low=4, high=64, type=int, step=4)\n";
        let vals = BTreeMap::from([("thresh".to_owned(), serde_json::json!(32))]);
        assert_eq!(
            substitute_evolve_params(src, &vals).unwrap(),
            "const THRESH: usize = 32; // EVOLVE-PARAM(thresh, low=4, high=64, type=int, step=4)\n"
        );
    }
}
