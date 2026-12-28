//! Async evaluation job management combining `rmcp` SEP-2663 [`TaskManager`] with
//! a fallback `job_id` + `evolve_eval_poll` registry for non-Tasks clients.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex};

use rmcp::ErrorData as McpError;
use rmcp::model::{CallToolResult, CreateTaskResult, GetTaskResult, InputResponses};
use rmcp::task_manager::{TaskExit, TaskManager, TaskOptions};
use tokio::sync::watch;
use uuid::Uuid;

use crate::types::{EvalPollOutput, EvaluateOutput, MAX_ERROR_EXCERPT_CHARS, compact_excerpt};

#[derive(Debug, Clone)]
enum FallbackState { Running(Option<String>), Completed(Box<EvaluateOutput>), Failed(String), Cancelled }

struct FallbackEntry { state: FallbackState, cancel_tx: watch::Sender<bool> }

/// Coordinates both SEP-2663 MCP Tasks and fallback polling jobs.
#[derive(Clone, Default)]
pub struct EvalTaskCoordinator {
    tasks: Arc<TaskManager>,
    fallback_jobs: Arc<Mutex<HashMap<String, FallbackEntry>>>,
}

impl EvalTaskCoordinator {
    pub fn new() -> Self { Self::default() }

    /// Spawns a SEP-2663 MCP task for clients advertising the tasks capability.
    pub fn spawn_mcp_task<F>(&self, label: String, work: F) -> CreateTaskResult
    where
        F: Future<Output = Result<CallToolResult, String>> + Send + 'static,
    {
        let opts = TaskOptions::new().with_poll_interval_ms(250).with_status_message(label);
        CreateTaskResult::new(self.tasks.spawn(opts, move |ctx| {
            Box::pin(async move {
                tokio::select! {
                    _ = ctx.cancelled() => Err(TaskExit::Cancelled),
                    res = work => res.map_err(|e| TaskExit::Error(McpError::internal_error(compact_excerpt(&e, MAX_ERROR_EXCERPT_CHARS), None))),
                }
            })
        }))
    }

    /// Spawns a fallback polling job returning a compact `job_id` for non-Tasks clients.
    pub fn spawn_fallback_job<F>(&self, label: String, work: F) -> String
    where
        F: Future<Output = Result<EvaluateOutput, String>> + Send + 'static,
    {
        let job_id = format!("job_{}", Uuid::now_v7().simple());
        let (cancel_tx, mut cancel_rx) = watch::channel(false);
        self.fallback_jobs.lock().expect("fallback mutex poisoned").insert(job_id.clone(), FallbackEntry { state: FallbackState::Running(Some(label)), cancel_tx });
        let (jobs, id) = (Arc::clone(&self.fallback_jobs), job_id.clone());
        tokio::spawn(async move {
            let outcome = tokio::select! {
                _ = cancel_rx.changed() => FallbackState::Cancelled,
                res = work => match res {
                    Ok(out) => FallbackState::Completed(Box::new(out)),
                    Err(err) => FallbackState::Failed(compact_excerpt(&err, MAX_ERROR_EXCERPT_CHARS)),
                },
            };
            if let Some(e) = jobs.lock().expect("fallback mutex poisoned").get_mut(&id) && !matches!(e.state, FallbackState::Cancelled) {
                e.state = outcome;
            }
        });
        job_id
    }

    /// Polls (or cooperatively cancels) a fallback job or inspects a SEP-2663 task by ID.
    pub fn poll_or_cancel(&self, job_id: &str, cancel: bool) -> Result<EvalPollOutput, String> {
        if let Some(entry) = self.fallback_jobs.lock().expect("fallback mutex poisoned").get_mut(job_id) {
            if cancel && matches!(entry.state, FallbackState::Running(_)) {
                entry.state = FallbackState::Cancelled;
                let _ = entry.cancel_tx.send(true);
            }
            let (status, message, result, error_excerpt) = match &entry.state {
                FallbackState::Running(m) => ("working", m.clone(), None, None),
                FallbackState::Completed(o) => ("completed", Some("evaluation completed".to_owned()), Some((**o).clone()), None),
                FallbackState::Failed(err) => ("failed", None, None, Some(err.clone())),
                FallbackState::Cancelled => ("cancelled", Some("cancelled cooperatively".to_owned()), None, None),
            };
            return Ok(EvalPollOutput { job_id: job_id.to_owned(), status: status.to_owned(), message, result, error_excerpt });
        }
        if cancel { let _ = self.tasks.cancel_task(job_id); }
        let d = self.tasks.get_task(job_id).map_err(|_| format!("unknown job_id or task_id {job_id:?}"))?;
        Ok(EvalPollOutput { job_id: job_id.to_owned(), status: format!("{:?}", d.task.status).to_ascii_lowercase(), message: d.task.status_message, result: None, error_excerpt: None })
    }

    pub fn get_task(&self, task_id: &str) -> Result<GetTaskResult, McpError> { Ok(GetTaskResult::new(self.tasks.get_task(task_id)?)) }
    pub fn update_task(&self, task_id: &str, responses: InputResponses) -> Result<(), McpError> { self.tasks.update_task(task_id, responses) }
    pub fn cancel_task(&self, task_id: &str) -> Result<(), McpError> { self.tasks.cancel_task(task_id) }
}
