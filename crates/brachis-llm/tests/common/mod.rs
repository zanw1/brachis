//! Shared mock HTTP server, temp directory, and scoring evaluator helpers for `brachis-llm` tests.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::post;
use axum::{Json, Router};
use brachis_core::{
    EvalEvidence, EvalPipeline, EvalReport, EvalStatus, EvalTier, IntegrityChecks,
    MeasurementTensor, Proposal, Result, SandboxHandle,
};
use chrono::Utc;
use serde_json::{Value, json};
use tokio::net::TcpListener;

/// Call counters shared across the in-process Axum mock LLM server endpoints.
pub struct MockServerState {
    pub chat_calls: AtomicUsize,
    pub responses_calls: AtomicUsize,
    pub anthropic_calls: AtomicUsize,
}

/// Spawns an ephemeral in-process mock server exposing OpenAI and Anthropic routes.
pub async fn spawn_mock_server() -> (String, Arc<MockServerState>) {
    let state = Arc::new(MockServerState {
        chat_calls: AtomicUsize::new(0),
        responses_calls: AtomicUsize::new(0),
        anthropic_calls: AtomicUsize::new(0),
    });
    let app = Router::new()
        .route("/v1/chat/completions", post(handle_openai_chat))
        .route("/v1/responses", post(handle_openai_responses))
        .route("/v1/embeddings", post(handle_openai_embeddings))
        .route("/v1/messages", post(handle_anthropic_messages))
        .with_state(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), state)
}

async fn handle_openai_chat(
    State(state): State<Arc<MockServerState>>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let n = state.chat_calls.fetch_add(1, Ordering::SeqCst);
    // Simulate a single transient 429 on the very first call when header/prompt asks for it.
    let prompt_str = body.to_string();
    if prompt_str.contains("TRIGGER_429_ONCE") && n == 0 {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": {"message": "rate limited"}})),
        );
    }
    if prompt_str.contains("You are EvoX") {
        return (
            StatusCode::OK,
            Json(json!({
                "model": "gpt-4.1-mini",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": "```json\n{\"id\":\"strat-2\",\"name\":\"boosted\",\"version\":1,\"prompt_template\":null,\"operator_weights\":{\"diff\":2.0},\"exploration_coeff\":1.5,\"rhai_script\":null,\"parameters\":{},\"score\":0.9}\n```"
                    }
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40}
            })),
        );
    }
    if prompt_str
        .to_ascii_lowercase()
        .contains("breakthrough paradigm")
    {
        return (
            StatusCode::OK,
            Json(json!({
                "model": "gpt-4.1-mini",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": "```json\n{\"idea\":\"bitset dp\",\"description\":\"use bitmasks\",\"what_to_optimize\":\"score\",\"cautions\":\"overflow\",\"approach_type\":\"dp\"}\n```"
                    }
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40}
            })),
        );
    }
    if prompt_str.contains("NOVEL or NOT_NOVEL") {
        return (
            StatusCode::OK,
            Json(json!({
                "model": "gpt-4.1-mini",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": "NOVEL: distinct loop order"}
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            })),
        );
    }

    let score_val = n + 1;
    let body_py = match score_val % 3 {
        1 => format!(
            "def step_{score_val}():\n    return {score_val}\n\ndef solve():\n    return step_{score_val}()"
        ),
        2 => format!(
            "def solve():\n    acc = 0\n    for i in range({score_val}):\n        acc += 1\n    return acc"
        ),
        _ => format!(
            "def solve():\n    vals = [1] * {score_val}\n    return sum(vals) if vals else 0"
        ),
    };
    let code = format!(
        "Changes Description\n1. Structural variant {score_val}.\n\n```python\n{body_py}\n```"
    );
    (
        StatusCode::OK,
        Json(json!({
            "model": body.get("model").and_then(Value::as_str).unwrap_or("gpt-4.1-mini"),
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": code}
            }],
            "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80}
        })),
    )
}

async fn handle_openai_responses(
    State(state): State<Arc<MockServerState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let n = state.responses_calls.fetch_add(1, Ordering::SeqCst);
    Json(json!({
        "model": body.get("model").and_then(Value::as_str).unwrap_or("gpt-5.3-codex"),
        "status": "completed",
        "output_text": format!("responses-ok-{n}"),
        "output": [{
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "checked invariants"}]
        }],
        "usage": {
            "input_tokens": 40,
            "output_tokens": 20,
            "total_tokens": 60,
            "output_tokens_details": {"reasoning_tokens": 8}
        }
    }))
}

async fn handle_openai_embeddings(Json(body): Json<Value>) -> Json<Value> {
    let inputs = body
        .get("input")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let data: Vec<Value> = inputs
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let len = v.as_str().map_or(1.0, |s| s.len() as f64);
            json!({
                "index": i,
                "embedding": [len / 100.0, (i as f64 + 1.0) / 10.0, 0.5]
            })
        })
        .collect();
    Json(json!({
        "data": data,
        "usage": {"prompt_tokens": 12, "total_tokens": 12}
    }))
}

async fn handle_anthropic_messages(
    State(state): State<Arc<MockServerState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    state.anthropic_calls.fetch_add(1, Ordering::SeqCst);
    let has_cache = body
        .get("system")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|b| b.get("cache_control"))
        .is_some();
    let has_thinking = body.get("thinking").is_some();
    Json(json!({
        "model": body.get("model").and_then(Value::as_str).unwrap_or("claude-sonnet-4-6"),
        "stop_reason": "end_turn",
        "content": [
            {"type": "thinking", "thinking": format!("cache={has_cache},think={has_thinking}")},
            {"type": "text", "text": "anthropic-ok"}
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_input_tokens": 40,
            "cache_creation_input_tokens": 10
        }
    }))
}

/// Creates a unique temporary directory for an integration test.
pub fn temp_test_dir(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("brachis-llm-test-{label}-{}", uuid::Uuid::now_v7()));
    fs::create_dir_all(&dir).expect("mkdir temp");
    dir
}

/// Minimal deterministic evaluator scoring Python `return <float>` literals.
pub struct ScoringEvaluator;

#[async_trait]
impl EvalPipeline for ScoringEvaluator {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        _sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> Result<EvalReport> {
        let score = proposal
            .proposed_code
            .split("return ")
            .nth(1)
            .and_then(|s| s.lines().next())
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.0);
        let mut scalar_scores = BTreeMap::new();
        scalar_scores.insert("combined_score".to_owned(), score);
        Ok(EvalReport {
            candidate_id: proposal.id,
            status: EvalStatus::Passed,
            tier,
            primary_score: Some(score),
            measurements: MeasurementTensor {
                scalar_scores,
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        })
    }
}
