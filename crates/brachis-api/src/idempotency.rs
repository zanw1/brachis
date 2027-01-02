//! Deterministic idempotency keys (`uuid::Uuid::new_v5` + pure `blake3` content hashing).

use std::collections::BTreeMap;

use serde_json::Value;
use uuid::Uuid;

/// Fixed DNS-independent UUID namespace for all Brachis deterministic idempotency keys.
///
/// Derived once from `blake3("brachis.api.idempotency.namespace")` truncated to 16 bytes.
pub const BRACHIS_NS: Uuid = Uuid::from_bytes([
    0x6b, 0x72, 0x61, 0x63, 0x68, 0x69, 0x73, 0x2d, 0x61, 0x70, 0x69, 0x2d, 0x6b, 0x65, 0x79, 0x73,
]);

/// Computes a pure-Rust BLAKE3 hex digest over raw bytes.
#[must_use]
pub fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// Canonicalizes JSON by sorting all object keys recursively so hashing is order-independent.
#[must_use]
pub fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, Value> = map
                .iter()
                .map(|(k, v)| (k.as_str(), canonicalize_json(v)))
                .collect();
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.to_owned(), v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// Computes a deterministic BLAKE3 hex hash of a canonicalized JSON value.
#[must_use]
pub fn canonical_json_blake3(value: &Value) -> String {
    let canonical = canonicalize_json(value);
    let bytes = serde_json::to_vec(&canonical).unwrap_or_else(|_| b"{}".to_vec());
    blake3_hex(&bytes)
}

/// Derives a deterministic UUID for `(domain, action, payload)` using `BRACHIS_NS` + BLAKE3.
#[must_use]
pub fn deterministic_idempotency_key(domain: &str, action: &str, payload: &Value) -> Uuid {
    let digest = canonical_json_blake3(&serde_json::json!({
        "domain": domain,
        "action": action,
        "payload": payload,
    }));
    Uuid::new_v5(&BRACHIS_NS, digest.as_bytes())
}

/// Returns a caller-supplied `request_id` if non-empty, otherwise generates a deterministic key.
#[must_use]
pub fn resolve_request_id(
    explicit: Option<&str>,
    domain: &str,
    action: &str,
    payload: &Value,
) -> String {
    if let Some(id) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return id.to_owned();
    }
    format!(
        "idem_{}",
        deterministic_idempotency_key(domain, action, payload).simple()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_blake3_and_uuid_are_order_independent_and_sensitive_to_changes() {
        let a = serde_json::json!({"b": 2, "a": {"y": true, "x": 1}});
        let b = serde_json::json!({"a": {"x": 1, "y": true}, "b": 2});
        let c = serde_json::json!({"a": {"x": 2, "y": true}, "b": 2});

        assert_eq!(canonical_json_blake3(&a), canonical_json_blake3(&b));
        assert_ne!(canonical_json_blake3(&a), canonical_json_blake3(&c));

        let ka = deterministic_idempotency_key("evolve", "submit_ticket", &a);
        let kb = deterministic_idempotency_key("evolve", "submit_ticket", &b);
        let kc = deterministic_idempotency_key("evolve", "submit_ticket", &c);
        assert_eq!(ka, kb);
        assert_ne!(ka, kc);
        assert_eq!(resolve_request_id(Some(" req-1 "), "e", "a", &a), "req-1");
        assert!(resolve_request_id(None, "e", "a", &a).starts_with("idem_"));
    }
}
