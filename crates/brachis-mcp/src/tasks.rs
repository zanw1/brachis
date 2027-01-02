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

use brachis_api::types::{
    EvalPollOutput, EvaluateOutput, MAX_ERROR_EXCERPT_CHARS, compact_excerpt,
};

/// Bounded grace period waiting for cancelled child/container tasks to exit and reap.
pub const CANCEL_REAP_GRACE: Duration = Duration::from_secs(2);

/// Maximum number of terminal (`completed`, `failed`, `cancelled`) fallback jobs retained.
pub const MAX_TERMINAL_FALLBACK_JOBS: usize = 256;

#[derive(Debug, Clone)]
enum FallbackState {
    Running(Option<String>),
    Completed(Box<EvaluateOutput>),
    Failed(String),
    Cancelled(String),
}

impl FallbackState {
    const fn is_terminal(&self) -> bool {
        !matches!(self, Self::Running(_))
    }
}

struct FallbackEntry {
    state: FallbackState,
    terminal_seq: Option<u64>,
    cancel_flag: Arc<AtomicBool>,
    done_rx: watch::Receiver<bool>,
}

#[derive(Default)]
struct FallbackRegistry {
    next_terminal_seq: u64,
    jobs: HashMap<String, FallbackEntry>,
}

impl FallbackRegistry {
    fn mark_terminal(&mut self, job_id: &str, state: FallbackState) {
        if let Some(entry) = self.jobs.get_mut(job_id)
            && !matches!(entry.state, FallbackState::Cancelled(_))
        {
            entry.state = state;
            if entry.terminal_seq.is_none() && entry.state.is_terminal() {
                let seq = self.next_terminal_seq;
                self.next_terminal_seq = self.next_terminal_seq.saturating_add(1);
                entry.terminal_seq = Some(seq);
            }
        }
        self.prune_terminal();
    }

    fn prune_terminal(&mut self) {
        let mut terminal: Vec<(u64, String)> = self
            .jobs
            .iter()
            .filter_map(|(id, entry)| {
                entry
                    .state
                    .is_terminal()
                    .then_some((entry.terminal_seq.unwrap_or(0), id.clone()))
            })
            .collect();
        if terminal.len() <= MAX_TERMINAL_FALLBACK_JOBS {
            return;
        }
        terminal.sort_by_key(|(seq, _)| *seq);
        let remove_count = terminal.len() - MAX_TERMINAL_FALLBACK_JOBS;
        for (_, id) in terminal.into_iter().take(remove_count) {
            self.jobs.remove(&id);
        }
    }
}

/// Coordinates both SEP-2663 MCP Tasks and fallback polling jobs with cooperative cancel flags.
#[derive(Clone, Default)]
pub struct EvalTaskCoordinator {
    tasks: Arc<TaskManager>,
    fallback_jobs: Arc<Mutex<FallbackRegistry>>,
    mcp_entries: Arc<Mutex<FallbackRegistry>>,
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
            .jobs
            .insert(
                job_id.clone(),
                FallbackEntry {
                    state: FallbackState::Running(Some(label)),
                    terminal_seq: None,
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
            jobs.lock()
                .expect("fallback mutex poisoned")
                .mark_terminal(&id, outcome);
            if done_tx.send(true).is_err() {
                tracing::debug!(job_id = %id, "fallback job completion receiver already dropped");
            }
        });
        job_id
    }

    /// Spawns a SEP-2663 MCP task that also records structured `EvaluateOutput`, error excerpt,
    /// cooperative cancel flag, and bounded reap handle for `brachis_evaluate(poll_job=...)`.
    pub fn spawn_eval_mcp_task<F, Fut, M>(
        &self,
        label: String,
        work: F,
        to_mcp_result: M,
    ) -> CreateTaskResult
    where
        F: FnOnce(Arc<AtomicBool>) -> Fut + Send + 'static,
        Fut: Future<Output = Result<EvaluateOutput, String>> + Send + 'static,
        M: FnOnce(&Result<EvaluateOutput, String>) -> Result<CallToolResult, String>
            + Send
            + 'static,
    {
        let opts = TaskOptions::new()
            .with_poll_interval_ms(250)
            .with_status_message(label.clone());
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (done_tx, done_rx) = watch::channel(false);
        let (id_tx, mut id_rx) = tokio::sync::oneshot::channel::<String>();
        let entries = Arc::clone(&self.mcp_entries);
        let flag_select = Arc::clone(&cancel_flag);
        let done_rx_select = done_rx.clone();
        let created = CreateTaskResult::new(self.tasks.spawn(opts, move |ctx| {
            Box::pin(async move {
                let flag_worker = Arc::clone(&flag_select);
                let mut handle = tokio::spawn(async move {
                    let res = work(flag_worker).await;
                    if done_tx.send(true).is_err() {
                        tracing::debug!("SEP-2663 eval completion receiver already dropped");
                    }
                    res
                });
                let task_id = (&mut id_rx).await.ok();
                tokio::select! {
                    _ = ctx.cancelled() => {
                        flag_select.store(true, Ordering::SeqCst);
                        let reaped = await_done_bounded(done_rx_select, CANCEL_REAP_GRACE).await;
                        if let Some(ref tid) = task_id {
                            let msg = if reaped {
                                "cancelled cooperatively after worker exited and reaped"
                            } else {
                                "cancellation requested; reap grace elapsed"
                            };
                            entries
                                .lock()
                                .expect("mcp task registry poisoned")
                                .mark_terminal(tid, FallbackState::Cancelled(msg.to_owned()));
                        }
                        Err(TaskExit::Cancelled)
                    }
                    join = &mut handle => match join {
                        Ok(res) => {
                            let outcome = match &res {
                                _ if flag_select.load(Ordering::SeqCst) => {
                                    FallbackState::Cancelled(
                                        "cancelled cooperatively after worker exited and reaped"
                                            .to_owned(),
                                    )
                                }
                                Ok(out) => FallbackState::Completed(Box::new(out.clone())),
                                Err(err) => FallbackState::Failed(compact_excerpt(
                                    err,
                                    MAX_ERROR_EXCERPT_CHARS,
                                )),
                            };
                            if let Some(ref tid) = task_id {
                                entries
                                    .lock()
                                    .expect("mcp task registry poisoned")
                                    .mark_terminal(tid, outcome);
                            }
                            if flag_select.load(Ordering::SeqCst) {
                                return Err(TaskExit::Cancelled);
                            }
                            to_mcp_result(&res).map_err(|e| {
                                TaskExit::Error(McpError::internal_error(
                                    compact_excerpt(&e, MAX_ERROR_EXCERPT_CHARS),
                                    None,
                                ))
                            })
                        }
                        Err(e) => {
                            let excerpt =
                                compact_excerpt(&e.to_string(), MAX_ERROR_EXCERPT_CHARS);
                            if let Some(ref tid) = task_id {
                                entries
                                    .lock()
                                    .expect("mcp task registry poisoned")
                                    .mark_terminal(tid, FallbackState::Failed(excerpt.clone()));
                            }
                            Err(TaskExit::Error(McpError::internal_error(excerpt, None)))
                        }
                    }
                }
            })
        }));
        let task_id = created.task.task_id.clone();
        self.mcp_entries
            .lock()
            .expect("mcp task registry poisoned")
            .jobs
            .insert(
                task_id.clone(),
                FallbackEntry {
                    state: FallbackState::Running(Some(label)),
                    terminal_seq: None,
                    cancel_flag,
                    done_rx,
                },
            );
        if id_tx.send(task_id).is_err() {
            tracing::debug!("SEP-2663 task_id receiver dropped before registration");
        }
        created
    }

    /// Polls (or cooperatively cancels and waits boundedly for reap) a fallback job or SEP-2663 task.
    pub async fn poll_or_cancel_async(
        &self,
        job_id: &str,
        cancel: bool,
    ) -> Result<EvalPollOutput, String> {
        let (registry, cancel_wait) = {
            let reg = self.fallback_jobs.lock().expect("fallback mutex poisoned");
            if let Some(entry) = reg.jobs.get(job_id) {
                let wait =
                    (cancel && matches!(entry.state, FallbackState::Running(_))).then(|| {
                        entry.cancel_flag.store(true, Ordering::SeqCst);
                        entry.done_rx.clone()
                    });
                drop(reg);
                (Arc::clone(&self.fallback_jobs), wait)
            } else {
                drop(reg);
                let mreg = self.mcp_entries.lock().expect("mcp task registry poisoned");
                if let Some(entry) = mreg.jobs.get(job_id) {
                    let wait =
                        (cancel && matches!(entry.state, FallbackState::Running(_))).then(|| {
                            entry.cancel_flag.store(true, Ordering::SeqCst);
                            entry.done_rx.clone()
                        });
                    drop(mreg);
                    if wait.is_some()
                        && let Err(err) = self.tasks.cancel_task(job_id)
                    {
                        tracing::debug!(
                            job_id,
                            error = ?err,
                            "SEP-2663 cancel_task returned non-ok"
                        );
                    }
                    (Arc::clone(&self.mcp_entries), wait)
                } else {
                    drop(mreg);
                    if cancel && let Err(err) = self.tasks.cancel_task(job_id) {
                        tracing::debug!(
                            job_id,
                            error = ?err,
                            "SEP-2663 cancel_task returned non-ok"
                        );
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
            }
        };

        let reaped = match cancel_wait {
            Some(rx) => Some(await_done_bounded(rx, CANCEL_REAP_GRACE).await),
            None => None,
        };

        let mut reg = registry.lock().expect("task registry poisoned");
        let should_cancel = reaped.is_some()
            && reg
                .jobs
                .get(job_id)
                .is_some_and(|e| matches!(e.state, FallbackState::Running(_)));
        if let Some(did_reap) = reaped
            && should_cancel
        {
            let msg = if did_reap {
                "cancelled cooperatively after worker exited and reaped"
            } else {
                "cancellation requested; reap grace elapsed"
            };
            reg.mark_terminal(job_id, FallbackState::Cancelled(msg.to_owned()));
        }
        let entry = reg
            .jobs
            .get(job_id)
            .ok_or_else(|| format!("unknown job_id or task_id {job_id:?}"))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_registry_evicts_oldest_terminal_entries_above_cap() {
        let mut reg = FallbackRegistry::default();
        let (_tx0, rx0) = watch::channel(false);
        reg.jobs.insert(
            "running".to_owned(),
            FallbackEntry {
                state: FallbackState::Running(Some("busy".to_owned())),
                terminal_seq: None,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                done_rx: rx0,
            },
        );
        for i in 0..(MAX_TERMINAL_FALLBACK_JOBS + 10) {
            let id = format!("job-{i}");
            let (_tx, rx) = watch::channel(true);
            reg.jobs.insert(
                id.clone(),
                FallbackEntry {
                    state: FallbackState::Running(None),
                    terminal_seq: None,
                    cancel_flag: Arc::new(AtomicBool::new(false)),
                    done_rx: rx,
                },
            );
            reg.mark_terminal(&id, FallbackState::Failed("err".to_owned()));
        }
        assert!(reg.jobs.contains_key("running"));
        assert!(!reg.jobs.contains_key("job-0"));
        assert!(!reg.jobs.contains_key("job-9"));
        assert!(reg.jobs.contains_key("job-10"));
        assert_eq!(reg.jobs.len(), MAX_TERMINAL_FALLBACK_JOBS + 1);
    }
}
