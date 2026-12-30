//! Per-instance cost and feature telemetry extraction for [`crate::model::MeasurementTensor`].
//!
//! Normalizes both nested named feature maps (`dict[instance, dict[feature, float]]`) and
//! indexed feature arrays (`instance_feature_names` + `dict[instance, list[float]]`) into
//! finite, JSON-safe `MeasurementTensor` fields.

use std::collections::{BTreeMap, BTreeSet};

/// Parsed per-instance runtime cost and feature vectors extracted from evaluator output.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ExtractedInstanceTelemetry {
    pub(crate) per_instance_cost_ms: BTreeMap<String, f64>,
    pub(crate) instance_features: BTreeMap<String, Vec<f64>>,
    pub(crate) instance_feature_names: Vec<String>,
}

/// Extracts `per_instance_cost_ms`, `instance_features`, and `instance_feature_names`
/// from bridge `extra_telemetry` or JSON-encoded `artifacts`.
#[must_use]
pub(crate) fn extract_instance_telemetry(
    extra: &BTreeMap<String, serde_json::Value>,
    artifacts: &BTreeMap<String, String>,
) -> ExtractedInstanceTelemetry {
    let mut out = ExtractedInstanceTelemetry::default();

    if let Some(val) = lookup_json_value(extra, artifacts, "per_instance_cost_ms")
        && let Some(obj) = val.as_object()
    {
        for (inst_id, cost_val) in obj {
            if let Some(cost) = cost_val.as_f64().filter(|c| c.is_finite() && *c > 0.0) {
                out.per_instance_cost_ms.insert(inst_id.clone(), cost);
            }
        }
    }

    let explicit_names = lookup_json_value(extra, artifacts, "instance_feature_names")
        .and_then(|v| value_as_string_vec(&v));

    if let Some(val) = lookup_json_value(extra, artifacts, "instance_features") {
        let (names, features) = parse_flexible_instance_features(&val, explicit_names.as_deref());
        out.instance_feature_names = names;
        out.instance_features = features;
    } else if let Some(names) = explicit_names {
        out.instance_feature_names = names;
    }

    out
}

/// Parses `instance_features` in either nested map form (`{inst: {feat: f64}}`) or
/// aligned list form (`{inst: [f64, ...]}`) with optional explicit `feature_names`.
#[must_use]
pub(crate) fn parse_flexible_instance_features(
    val: &serde_json::Value,
    explicit_names: Option<&[String]>,
) -> (Vec<String>, BTreeMap<String, Vec<f64>>) {
    let Some(outer) = val.as_object() else {
        return (Vec::new(), BTreeMap::new());
    };
    if outer.is_empty() {
        return (Vec::new(), BTreeMap::new());
    }

    let has_object_entries = outer.values().any(serde_json::Value::is_object);
    if has_object_entries {
        return parse_nested_named_features(outer, explicit_names);
    }

    parse_indexed_array_features(outer, explicit_names)
}

fn parse_nested_named_features(
    outer: &serde_json::Map<String, serde_json::Value>,
    explicit_names: Option<&[String]>,
) -> (Vec<String>, BTreeMap<String, Vec<f64>>) {
    let mut name_set = BTreeSet::new();
    let mut raw_maps: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for (inst_id, entry) in outer {
        let Some(fobj) = entry.as_object() else {
            continue;
        };
        let mut fmap = BTreeMap::new();
        for (fname, fval) in fobj {
            if let Some(num) = fval.as_f64().filter(|n| n.is_finite()) {
                name_set.insert(fname.clone());
                fmap.insert(fname.clone(), num);
            }
        }
        if !fmap.is_empty() {
            raw_maps.insert(inst_id.clone(), fmap);
        }
    }
    if raw_maps.is_empty() || name_set.is_empty() {
        return (Vec::new(), BTreeMap::new());
    }

    // Prefer explicit name ordering when provided, appending any extra discovered keys deterministically.
    let mut names = Vec::with_capacity(name_set.len());
    if let Some(explicit) = explicit_names {
        for name in explicit {
            if name_set.remove(name) {
                names.push(name.clone());
            }
        }
    }
    names.extend(name_set);

    let mut features = BTreeMap::new();
    for (inst_id, fmap) in raw_maps {
        let vec: Vec<f64> = names
            .iter()
            .map(|fname| fmap.get(fname).copied().unwrap_or(0.0))
            .collect();
        features.insert(inst_id, vec);
    }
    (names, features)
}

fn parse_indexed_array_features(
    outer: &serde_json::Map<String, serde_json::Value>,
    explicit_names: Option<&[String]>,
) -> (Vec<String>, BTreeMap<String, Vec<f64>>) {
    let mut features = BTreeMap::new();
    let mut max_len = 0usize;
    for (inst_id, entry) in outer {
        let Some(arr) = entry.as_array() else {
            continue;
        };
        let mut vec = Vec::with_capacity(arr.len());
        let mut all_valid = true;
        for elem in arr {
            if let Some(num) = elem.as_f64().filter(|n| n.is_finite()) {
                vec.push(num);
            } else {
                all_valid = false;
                break;
            }
        }
        if all_valid && !vec.is_empty() {
            max_len = max_len.max(vec.len());
            features.insert(inst_id.clone(), vec);
        }
    }
    if features.is_empty() {
        return (Vec::new(), BTreeMap::new());
    }

    let mut names = Vec::with_capacity(max_len);
    for idx in 0..max_len {
        let name = explicit_names
            .and_then(|list| list.get(idx))
            .filter(|s| !s.trim().is_empty())
            .cloned()
            .unwrap_or_else(|| format!("f{idx}"));
        names.push(name);
    }
    (names, features)
}

fn lookup_json_value(
    extra: &BTreeMap<String, serde_json::Value>,
    artifacts: &BTreeMap<String, String>,
    key: &str,
) -> Option<serde_json::Value> {
    extra.get(key).cloned().or_else(|| {
        artifacts
            .get(key)
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
    })
}

fn value_as_string_vec(v: &serde_json::Value) -> Option<Vec<String>> {
    let arr = v.as_array()?;
    let out: Vec<String> = arr
        .iter()
        .filter_map(|x| x.as_str().map(str::trim).filter(|s| !s.is_empty()))
        .map(str::to_owned)
        .collect();
    (!out.is_empty()).then_some(out)
}
