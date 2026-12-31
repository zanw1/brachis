//! OpenEvolve-compatible `manual_mode` file-queue backend.

use crate::providers::http::{chat_messages_json, resolve_model};
use crate::traits::{LlmProvider, LlmRequest, LlmResponse, LlmUsage};
use async_trait::async_trait;
use brachis_core::{BrachisError, Result};
use chrono::Utc;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use uuid::Uuid;

/// Configuration for [`ManualQueueProvider`].
#[derive(Debug, Clone)]
pub struct ManualQueueConfig {
    pub queue_dir: PathBuf,
    pub default_model: String,
    pub poll_interval_ms: u64,
    pub timeout_secs: Option<u64>,
}

impl ManualQueueConfig {
    /// Creates a manual-mode queue config pointing at `queue_dir`.
    #[must_use]
    pub fn new(queue_dir: impl Into<PathBuf>) -> Self {
        Self {
            queue_dir: queue_dir.into(),
            default_model: "manual".to_owned(),
            poll_interval_ms: 200,
            timeout_secs: None,
        }
    }
}

/// File-queue backend enabling human-in-the-loop or external agent evolution loops.
pub struct ManualQueueProvider {
    config: ManualQueueConfig,
}

impl ManualQueueProvider {
    /// Creates a new [`ManualQueueProvider`] and ensures the queue directory exists.
    pub fn new(config: ManualQueueConfig) -> Result<Self> {
        fs::create_dir_all(&config.queue_dir)
            .map_err(|e| BrachisError::io_path(&config.queue_dir, e))?;
        Ok(Self { config })
    }

    /// Returns the configured queue directory path.
    #[must_use]
    pub fn queue_dir(&self) -> &Path {
        &self.config.queue_dir
    }
}

#[async_trait]
impl LlmProvider for ManualQueueProvider {
    fn provider_name(&self) -> &str {
        "manual"
    }
    fn default_model(&self) -> &str {
        &self.config.default_model
    }

    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let (task_id, model) = (
            Uuid::now_v7().to_string(),
            resolve_model(request, &self.config.default_model),
        );
        let payload = json!({
            "id": task_id, "created_at": Utc::now().to_rfc3339(), "model": model,
            "display_prompt": request.flattened_prompt(), "messages": chat_messages_json(request, true),
            "meta": { "max_tokens": request.max_tokens, "temperature": request.temperature, "top_p": request.top_p, "reasoning_effort": request.reasoning_effort },
        });
        let (task_path, answer_path) = (
            self.config.queue_dir.join(format!("{task_id}.json")),
            self.config.queue_dir.join(format!("{task_id}.answer.json")),
        );
        atomic_write_json(&task_path, &payload)?;
        let (started, poll) = (
            Instant::now(),
            Duration::from_millis(self.config.poll_interval_ms.max(10)),
        );
        let timeout = request
            .timeout_secs
            .or(self.config.timeout_secs)
            .map(Duration::from_secs);
        loop {
            if answer_path.exists()
                && let Ok(raw) = fs::read_to_string(&answer_path)
                && let Ok(val) = serde_json::from_str::<Value>(&raw)
            {
                let answer = val
                    .get("answer")
                    .or_else(|| val.get("response"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let usage = LlmUsage::new(
                    request.estimated_input_tokens(),
                    (answer.len() as u64).div_ceil(4),
                    0,
                );
                return Ok(LlmResponse {
                    text: answer,
                    usage,
                    cost_usd: Some(0.0),
                    model,
                    finish_reason: Some("stop".to_owned()),
                    latency_ms: started.elapsed().as_millis() as u64,
                    thought: None,
                    raw_metadata: BTreeMap::from([
                        ("task_id".to_owned(), Value::String(task_id)),
                        (
                            "task_path".to_owned(),
                            Value::String(task_path.display().to_string()),
                        ),
                        (
                            "cost_basis".to_owned(),
                            Value::String(
                                brachis_core::storage::CostBasis::Zero.as_str().to_owned(),
                            ),
                        ),
                    ]),
                });
            }
            if let Some(limit) = timeout
                && started.elapsed() > limit
            {
                return Err(BrachisError::Timeout(limit.as_millis() as u64));
            }
            tokio::time::sleep(poll).await;
        }
    }
}

fn atomic_write_json(path: &Path, payload: &Value) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| BrachisError::Config("manual queue task path has no parent".to_owned()))?;
    fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
    let tmp = parent.join(format!(
        ".{}.tmp",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("task.json")
    ));
    fs::write(&tmp, serde_json::to_string_pretty(payload)?)
        .map_err(|e| BrachisError::io_path(&tmp, e))?;
    fs::rename(&tmp, path).map_err(|e| BrachisError::io_path(path, e))
}
