//! Async evaluation job management combining `rmcp` SEP-2663 [`TaskManager`] with
//! cooperative cancellation and bounded child-reap waiting for fallback polling jobs.

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rmcp::ErrorData as McpError;
use rmcp::model::{CallToolResult, CreateTaskResult, GetTaskResult, InputResponses};
use rmcp::task_manager::{TaskExit, TaskManager, TaskOptions};
use tokio::sync::watch;
use uuid::Uuid;

use crate::types::{EvalPollOutput, EvaluateOutput, MAX_ERROR_EXCERPT_CHARS, compact_excerpt};

/// Bounded grace period waiting for cancelled child/container tasks to exit and reap.
pub const CANCEL_REAP_GRACE: Duration = Duration::from_secs(2);

#[derive(Debug, Clone)]
enum FallbackState {
    Running(Option<String>),
    Completed(Box<EvaluateOutput>),
    Failed(String),
    Cancelled(String),
}

struct FallbackEntry {
    state: FallbackState,
    cancel_flag: Arc<AtomicBool>,
    done_rx: watch::Receiver<bool>,
}

/// Coordinates both SEP-2663 MCP Tasks and fallback polling jobs with cooperative cancel flags.
#[derive(Clone, Default)]
pub struct EvalTaskCoordinator {
    tasks: Arc<TaskManager>,
    fallback_jobs: Arc<Mutex<HashMap<String, FallbackEntry>>>,
}

async fn await_done_bounded(mut done_rx: watch::Receiver<bool>, grace: Duration) -> bool {
    if *done_rx.borrow() {
        return true;
    }
    tokio::time::timeout(grace, async {
        while !*done_rx.borrow() {
            if done_rx.changed().await.is_err() {
                break;
            }
        }
    })
    .await
    .is_ok()
}

impl EvalTaskCoordinator {
    /// Creates an empty coordinator for SEP-2663 tasks and fallback polling jobs.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawns a SEP-2663 MCP task with a cooperative cancel flag and bounded reap grace.
    pub fn spawn_mcp_task_cancellable<F, Fut>(&self, label: String, work: F) -> CreateTaskResult
    where
        F: FnOnce(Arc<AtomicBool>) -> Fut + Send + 'static,
        Fut: Future<Output = Result<CallToolResult, String>> + Send + 'static,
    {
        let opts = TaskOptions::new()
            .with_poll_interval_ms(250)
            .with_status_message(label);
        CreateTaskResult::new(self.tasks.spawn(opts, move |ctx| {
            Box::pin(async move {
                let flag = Arc::new(AtomicBool::new(false));
                let (done_tx, done_rx) = watch::channel(false);
                let flag_worker = Arc::clone(&flag);
                let mut handle = tokio::spawn(async move {
                    let res = work(flag_worker).await;
                    if done_tx.send(true).is_err() {
                        tracing::debug!("MCP task completion receiver already dropped");
                    }
                    res
                });
                tokio::select! {
                    _ = ctx.cancelled() => {
                        flag.store(true, Ordering::SeqCst);
                        let _reaped = await_done_bounded(done_rx, CANCEL_REAP_GRACE).await;
                        Err(TaskExit::Cancelled)
                    }
                    join = &mut handle => match join {
                        Ok(Ok(out)) => Ok(out),
                        Ok(Err(e)) => Err(TaskExit::Error(McpError::internal_error(compact_excerpt(&e, MAX_ERROR_EXCERPT_CHARS), None))),
                        Err(e) => Err(TaskExit::Error(McpError::internal_error(compact_excerpt(&e.to_string(), MAX_ERROR_EXCERPT_CHARS), None))),
                    }
                }
            })
        }))
    }

    /// Spawns a fallback polling job with a cooperative cancel flag and returns a compact `job_id`.
    pub fn spawn_fallback_job_cancellable<F, Fut>(&self, label: String, work: F) -> String
    where
        F: FnOnce(Arc<AtomicBool>) -> Fut + Send + 'static,
        Fut: Future<Output = Result<EvaluateOutput, String>> + Send + 'static,
    {
        let job_id = format!("job_{}", Uuid::now_v7().simple());
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (done_tx, done_rx) = watch::channel(false);
        self.fallback_jobs
            .lock()
            .expect("fallback mutex poisoned")
            .insert(
                job_id.clone(),
                FallbackEntry {
                    state: FallbackState::Running(Some(label)),
                    cancel_flag: Arc::clone(&cancel_flag),
                    done_rx,
                },
            );
        let (jobs, id) = (Arc::clone(&self.fallback_jobs), job_id.clone());
        tokio::spawn(async move {
            let outcome = match work(Arc::clone(&cancel_flag)).await {
                _ if cancel_flag.load(Ordering::SeqCst) => FallbackState::Cancelled(
                    "cancelled cooperatively after worker exited and reaped".to_owned(),
                ),
                Ok(out) => FallbackState::Completed(Box::new(out)),
                Err(err) => FallbackState::Failed(compact_excerpt(&err, MAX_ERROR_EXCERPT_CHARS)),
            };
            if let Some(e) = jobs.lock().expect("fallback mutex poisoned").get_mut(&id)
                && !matches!(e.state, FallbackState::Cancelled(_))
            {
                e.state = outcome;
            }
            if done_tx.send(true).is_err() {
                tracing::debug!(job_id = %id, "fallback job completion receiver already dropped");
            }
        });
        job_id
    }

    /// Polls (or cooperatively cancels and waits boundedly for reap) a fallback job or SEP-2663 task.
    pub async fn poll_or_cancel_async(
        &self,
        job_id: &str,
        cancel: bool,
    ) -> Result<EvalPollOutput, String> {
        let cancel_wait = {
            let jobs = self.fallback_jobs.lock().expect("fallback mutex poisoned");
            if let Some(entry) = jobs.get(job_id) {
                if cancel && matches!(entry.state, FallbackState::Running(_)) {
                    entry.cancel_flag.store(true, Ordering::SeqCst);
                    Some(entry.done_rx.clone())
                } else {
                    None
                }
            } else {
                drop(jobs);
                if cancel && let Err(err) = self.tasks.cancel_task(job_id) {
                    tracing::debug!(job_id, error = ?err, "SEP-2663 cancel_task returned non-ok");
                }
                let d = self
                    .tasks
                    .get_task(job_id)
                    .map_err(|_| format!("unknown job_id or task_id {job_id:?}"))?;
                return Ok(EvalPollOutput {
                    job_id: job_id.to_owned(),
                    status: format!("{:?}", d.task.status).to_ascii_lowercase(),
                    message: d.task.status_message,
                    result: None,
                    error_excerpt: None,
                    attempt_id: None,
                    reconcile_required: false,
                });
            }
        };

        let reaped = match cancel_wait {
            Some(rx) => Some(await_done_bounded(rx, CANCEL_REAP_GRACE).await),
            None => None,
        };

        let mut jobs = self.fallback_jobs.lock().expect("fallback mutex poisoned");
        let entry = jobs
            .get_mut(job_id)
            .ok_or_else(|| format!("unknown job_id or task_id {job_id:?}"))?;
        if let Some(did_reap) = reaped
            && matches!(entry.state, FallbackState::Running(_))
        {
            let msg = if did_reap {
                "cancelled cooperatively after worker exited and reaped"
            } else {
                "cancellation requested; reap grace elapsed"
            };
            entry.state = FallbackState::Cancelled(msg.to_owned());
        }
        let (status, message, result, error_excerpt) = match &entry.state {
            FallbackState::Running(m) => ("working", m.clone(), None, None),
            FallbackState::Completed(o) => (
                "completed",
                Some("evaluation completed".to_owned()),
                Some((**o).clone()),
                None,
            ),
            FallbackState::Failed(err) => ("failed", None, None, Some(err.clone())),
            FallbackState::Cancelled(msg) => ("cancelled", Some(msg.clone()), None, None),
        };
        Ok(EvalPollOutput {
            job_id: job_id.to_owned(),
            status: status.to_owned(),
            message,
            result,
            error_excerpt,
            attempt_id: None,
            reconcile_required: false,
        })
    }

    /// Retrieves current status and result of a SEP-2663 MCP task.
    pub fn get_task(&self, task_id: &str) -> Result<GetTaskResult, McpError> {
        Ok(GetTaskResult::new(self.tasks.get_task(task_id)?))
    }
    /// Delivers follow-up input responses to a waiting SEP-2663 MCP task.
    pub fn update_task(&self, task_id: &str, responses: InputResponses) -> Result<(), McpError> {
        self.tasks.update_task(task_id, responses)
    }
    /// Requests cancellation of a running SEP-2663 MCP task.
    pub fn cancel_task(&self, task_id: &str) -> Result<(), McpError> {
        self.tasks.cancel_task(task_id)
    }
}
