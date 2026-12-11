//! The seam between the session driver and agent code (Rust or a language binding).

use crate::images::{Image, ImageStore};
use semafore_core::context::{Dep, Key, Version};
use semafore_core::reducer::{Event, TaskOutcome, TaskSpec};
use semafore_core::task::TaskId;
use semafore_models::{BoxFuture, ProviderContext, ToolCall, ToolSpec};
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

    /// Durable actions the model may propose (Plan 29 D4). They are offered to the model as
    /// tools, but calling one only writes a proposal; it runs through [`AgentHooks::execute_action`]
    /// once authorized. Used only when the runtime has an action store
    /// ([`crate::Runtime::with_actions`]).
    fn actions(&self) -> Vec<crate::actions::ActionSpec> {
        Vec::new()
    }

    /// Performs an authorized action's external effect. The request is immutable and carries
    /// the durable effect key to pass to providers that deduplicate. Return
    /// [`EffectError`](semafore_actions::EffectError) when the outcome is not known (reply
    /// lost, timeout): the runtime then reads back or records `unknown`, never guesses.
    fn execute_action(
        &self,
        request: semafore_actions::EffectRequest,
        session: SessionHandle,
    ) -> BoxFuture<Result<semafore_actions::EffectOutcome, semafore_actions::EffectError>> {
        let _ = session;
        Box::pin(async move {
            Ok(semafore_actions::EffectOutcome::Rejected {
                reason: format!("no executor for action `{}`", request.name),
            })
        })
    }

    /// Reads the provider's own record of an effect, by effect key, to settle a lost reply.
    fn readback_action(
        &self,
        name: String,
        effect_key: String,
        session: SessionHandle,
    ) -> BoxFuture<semafore_actions::Readback> {
        let _ = (name, effect_key, session);
        Box::pin(async { semafore_actions::Readback::Unavailable })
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
    #[error("app.events was not negotiated")]
    FeatureUnavailable,
    #[error("invalid application event topic or payload size")]
    InvalidPublication,
}

/// A cheap handle that agent code uses to act on its session.
#[derive(Clone)]
pub struct SessionHandle {
    session_id: Arc<str>,
    events: mpsc::Sender<Event>,
    context: Arc<RwLock<BTreeMap<Key, Value>>>,
    images: Arc<RwLock<ImageStore>>,
    app_events: bool,
    max_control_bytes: usize,
    version: Arc<str>,
    generation: Option<u64>,
    output_id: Option<Arc<str>>,
}

impl SessionHandle {
    pub(crate) fn new(
        session_id: &str,
        events: mpsc::Sender<Event>,
        context: Arc<RwLock<BTreeMap<Key, Value>>>,
        images: Arc<RwLock<ImageStore>>,
        config: &semafore_core::reducer::SessionConfig,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            events,
            context,
            images,
            app_events: config
                .features
                .iter()
                .any(|f| f == semafore_core::protocol::FEATURE_APP_EVENTS),
            max_control_bytes: config.limits.max_control_frame_bytes as usize,
            version: config.version.clone().into(),
            generation: None,
            output_id: None,
        }
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn request_context(&self) -> ProviderContext {
        ProviderContext {
            session_id: self.session_id().to_owned(),
            generation: self.generation,
            output_id: self.output_id.as_deref().map(str::to_owned),
        }
    }

    pub(crate) fn for_output(&self, output_id: &str, generation: u64) -> Self {
        Self {
            generation: Some(generation),
            output_id: Some(output_id.into()),
            ..self.clone()
        }
    }

    /// Enqueues an explicit publication. Delivery is still fenced by the reducer.
    pub fn publish(
        &self,
        topic: String,
        data: Value,
        task_id: Option<TaskId>,
    ) -> Result<(), SessionError> {
        use semafore_core::protocol::{AppEvent, ServerFrame, ServerMessage, valid_app_event};
        if !self.app_events {
            return Err(SessionError::FeatureUnavailable);
        }
        if !valid_app_event(&topic, &data) {
            return Err(SessionError::InvalidPublication);
        }
        // Conservative envelope bound before enqueue: actual sequence/context counters are
        // no larger than these, so a successfully queued event cannot exceed the wire cap.
        let frame = ServerFrame {
            v: self.version.to_string(),
            session_id: self.session_id.to_string(),
            attachment_epoch: u64::MAX,
            server_seq: u64::MAX,
            reply_to: None,
            body: ServerMessage::AppEvent(AppEvent {
                topic: topic.clone(),
                data: data.clone(),
                context_version: u64::MAX,
                generation: self.generation,
            }),
        };
        if serde_json::to_vec(&frame).map_or(true, |f| f.len() > self.max_control_bytes) {
            return Err(SessionError::InvalidPublication);
        }
        self.push(Event::Publish {
            topic,
            data,
            task_id,
            generation: self.generation,
        })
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

    /// The camera still recorded as `obs.<track_id>` (`video.input`), while it is still kept.
    /// `None` when the track has no accepted still or it was evicted by newer ones.
    pub fn image(&self, track_id: &str) -> Option<Image> {
        let seq = self
            .get(&format!("obs.{track_id}"))?
            .get("track_seq")?
            .as_u64()?;
        self.image_at(track_id, seq)
    }

    /// A specific still of a camera track, while it is still kept.
    pub fn image_at(&self, track_id: &str, seq: u64) -> Option<Image> {
        self.images
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(track_id, seq)
            .cloned()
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

#[cfg(test)]
mod publication_tests {
    use super::*;
    #[test]
    fn inbox_backpressure_and_closed_session_refuse_publications() {
        let (tx, rx) = mpsc::channel(1);
        let mut cfg = semafore_core::reducer::SessionConfig::new("s");
        cfg.features
            .push(semafore_core::protocol::FEATURE_APP_EVENTS.into());
        let handle = SessionHandle::new(
            "s",
            tx,
            Arc::new(RwLock::new(BTreeMap::new())),
            Arc::new(RwLock::new(ImageStore::default())),
            &cfg,
        );
        assert_eq!(handle.publish("a".into(), Value::Null, None), Ok(()));
        assert_eq!(
            handle.publish("a".into(), Value::Null, None),
            Err(SessionError::Busy)
        );
        drop(rx);
        assert_eq!(
            handle.publish("a".into(), Value::Null, None),
            Err(SessionError::Closed)
        );
    }
}
