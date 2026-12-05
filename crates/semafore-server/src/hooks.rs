//! The seam between the session driver and agent code (Rust or a language binding).

use semafore_core::context::{Dep, Key, Version};
use semafore_core::reducer::{Event, TaskOutcome, TaskSpec};
use semafore_core::task::TaskId;
use semafore_models::{BoxFuture, ToolCall, ToolSpec};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// A committed context change, as delivered to `on_change` handlers.
#[derive(Clone, Debug, PartialEq)]
pub struct Change {
    pub key: Key,
    pub version: Version,
    pub context_version: u64,
    pub value: Value,
}

/// One task run requested by the reducer.
#[derive(Clone, Debug)]
pub struct TaskRun {
    pub id: TaskId,
    /// The wire ID (`task_N`) clients see in `task.status`.
    pub wire_id: String,
    pub name: String,
    pub args: Value,
    pub deps: Vec<Dep>,
    /// Fires when the task is cancelled, expires or becomes obsolete.
    pub cancel: CancellationToken,
}

/// Agent behaviour. Every method has a default so agents implement only what they use.
///
/// Futures returned here run on the runtime's tokio workers and must not block. They may run
/// concurrently with each other; ordering and correctness come from the reducer's fences.
pub trait AgentHooks: Send + Sync + 'static {
    /// Instructions placed at the top of every responsive model prompt.
    fn system_prompt(&self) -> String {
        String::new()
    }

    /// Tools offered to the responsive model.
    fn tools(&self) -> Vec<ToolSpec> {
        Vec::new()
    }

    /// Key patterns whose changes call [`AgentHooks::on_change`]: an exact key, a prefix
    /// ending in `*`, or `*` for every key.
    fn watched(&self) -> Vec<String> {
        Vec::new()
    }

    /// Runs a tool the model asked for. The `Ok` value is returned to the model; an `Err`
    /// is returned to it as `{"error": ...}`.
    fn call_tool(
        &self,
        call: ToolCall,
        session: SessionHandle,
    ) -> BoxFuture<Result<Value, String>> {
        let _ = session;
        Box::pin(async move { Err(format!("unknown tool `{}`", call.name)) })
    }

    fn on_change(&self, change: Change, session: SessionHandle) -> BoxFuture<()> {
        let _ = (change, session);
        Box::pin(async {})
    }

    /// Turns a detected utterance into user text. `Ok(Some(text))` starts a user turn;
    /// `Ok(None)` ignores the utterance. Without an override, speech is detected and reported
    /// (`input.speech`, barge-in) but never becomes a turn.
    fn transcribe(
        &self,
        utterance: crate::audio::Utterance,
        session: SessionHandle,
    ) -> BoxFuture<Result<Option<String>, String>> {
        let _ = (utterance, session);
        Box::pin(async { Ok(None) })
    }

    /// Runs a spawned task. The outcome is fenced by the reducer on the task's dependencies.
    fn run_task(&self, task: TaskRun, session: SessionHandle) -> BoxFuture<TaskOutcome> {
        let _ = session;
        Box::pin(async move {
            TaskOutcome::Failed {
                reason: format!("no runner for task `{}`", task.name),
            }
        })
    }
}

/// Agent code with no behaviour beyond the model.
pub struct NoHooks;

impl AgentHooks for NoHooks {}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SessionError {
    #[error("the session has ended")]
    Closed,
    #[error("the session inbox is full")]
    Busy,
}

/// A cheap handle that agent code uses to act on its session.
#[derive(Clone)]
pub struct SessionHandle {
    session_id: Arc<str>,
    events: mpsc::Sender<Event>,
    context: Arc<RwLock<BTreeMap<Key, Value>>>,
}

impl SessionHandle {
    pub(crate) fn new(
        session_id: &str,
        events: mpsc::Sender<Event>,
        context: Arc<RwLock<BTreeMap<Key, Value>>>,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            events,
            context,
        }
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Requests a task. Its status reaches the client as `task.status`.
    pub fn spawn(&self, spec: TaskSpec) -> Result<(), SessionError> {
        self.push(Event::SpawnTask { spec })
    }

    /// Writes a context key unconditionally (perception and agent state).
    pub fn commit(&self, key: impl Into<Key>, value: Value) -> Result<(), SessionError> {
        self.push(Event::Commit {
            key: key.into(),
            value,
        })
    }

    /// Latest committed value of `key`, as last applied by the driver.
    pub fn get(&self, key: &str) -> Option<Value> {
        self.read().get(key).cloned()
    }

    /// Every committed key and value.
    pub fn snapshot(&self) -> BTreeMap<Key, Value> {
        self.read().clone()
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, BTreeMap<Key, Value>> {
        self.context.read().unwrap_or_else(|e| e.into_inner())
    }

    fn push(&self, event: Event) -> Result<(), SessionError> {
        self.events.try_send(event).map_err(|e| match e {
            mpsc::error::TrySendError::Full(_) => SessionError::Busy,
            mpsc::error::TrySendError::Closed(_) => SessionError::Closed,
        })
    }
}

/// Whether `key` matches a watch `pattern` (exact, `prefix*`, or `*`).
pub fn key_matches(pattern: &str, key: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => key.starts_with(prefix),
        None => pattern == key,
    }
}
