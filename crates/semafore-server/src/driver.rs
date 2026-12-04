//! The session driver: runs one [`SessionReducer`] and executes its effects.
//!
//! The driver is the only place that awaits on behalf of the reducer. It owns the reducer, a
//! bounded inbox of [`Event`]s, and the cancellation tokens of in-flight generations and tasks.
//! Model streams, tool calls, task runners and change handlers run as separate tokio tasks and
//! report back through the inbox, so a slow handler never delays an interrupt.

use crate::hooks::{AgentHooks, Change, SessionHandle, TaskRun, key_matches};
use semafore_core::context::Key;
use semafore_core::protocol::{ServerFrame, ServerMessage};
use semafore_core::reducer::{Effect, Event, SessionConfig, SessionReducer};
use semafore_core::task::{TaskId, task_wire_id};
use semafore_models::{
    ChatMessage, ChatModel, ChatRequest, ModelError, ModelEvent, Role, ToolSpec,
};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

/// Tunables for one session.
#[derive(Clone, Debug)]
pub struct SessionOptions {
    pub config: SessionConfig,
    /// How often deadlines are checked.
    pub tick: Duration,
    /// Inbox capacity for client frames and worker results.
    pub inbox_capacity: usize,
    /// Reliable frames buffered for a slow client before it is disconnected.
    pub outbound_capacity: usize,
    /// Model ↔ tool rounds allowed in one output.
    pub max_tool_rounds: usize,
    /// Conversation messages kept in the prompt.
    pub max_history: usize,
    /// Longest rendering of one context value in the prompt, in characters.
    pub max_context_chars: usize,
}

impl SessionOptions {
    pub fn new(config: SessionConfig) -> Self {
        Self {
            config,
            tick: Duration::from_millis(50),
            inbox_capacity: 1024,
            outbound_capacity: 1024,
            max_tool_rounds: 4,
            max_history: 40,
            max_context_chars: 2000,
        }
    }
}

/// Why a session ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionExit {
    /// The client side closed (inbox dropped) or the outbound receiver was dropped.
    Closed,
    /// The client did not read reliable frames fast enough (`control_overflow`).
    ControlOverflow,
}

/// A running session.
pub struct Session {
    /// Client frames and other events go in here.
    pub events: mpsc::Sender<Event>,
    /// Reliable frames for the client come out here, starting with `runtime.welcome`.
    pub frames: mpsc::Receiver<ServerFrame>,
    pub handle: SessionHandle,
    pub task: JoinHandle<SessionExit>,
    shutdown: CancellationToken,
}

impl Session {
    /// Ends the session: cancels every generation, task and handler.
    pub fn close(&self) {
        self.shutdown.cancel();
    }

    /// A token that fires when the session ends.
    pub fn closed(&self) -> CancellationToken {
        self.shutdown.clone()
    }
}

/// Starts a session on the current tokio runtime.
pub fn start_session(
    opts: SessionOptions,
    model: Arc<dyn ChatModel>,
    hooks: Arc<dyn AgentHooks>,
) -> Session {
    let (events_tx, events_rx) = mpsc::channel(opts.inbox_capacity);
    let (frames_tx, frames_rx) = mpsc::channel(opts.outbound_capacity);
    let context = Arc::new(RwLock::new(BTreeMap::new()));
    let handle = SessionHandle::new(&opts.config.session_id, events_tx.clone(), context.clone());
    let started = Instant::now();
    let reducer = SessionReducer::new(opts.config.clone(), 0);
    let root = CancellationToken::new();
    let driver = Driver {
        tools: hooks.tools(),
        watched: hooks.watched(),
        system_prompt: hooks.system_prompt(),
        reducer,
        model,
        hooks,
        handle: handle.clone(),
        inbox: events_tx.clone(),
        frames: frames_tx,
        context,
        started,
        root: root.clone(),
        generations: HashMap::new(),
        tasks: HashMap::new(),
        history: Vec::new(),
        partial: HashMap::new(),
        opts,
    };
    let task = tokio::spawn(driver.run(events_rx));
    Session {
        events: events_tx,
        frames: frames_rx,
        handle,
        task,
        shutdown: root,
    }
}

struct Driver {
    reducer: SessionReducer,
    model: Arc<dyn ChatModel>,
    hooks: Arc<dyn AgentHooks>,
    handle: SessionHandle,
    inbox: mpsc::Sender<Event>,
    frames: mpsc::Sender<ServerFrame>,
    context: Arc<RwLock<BTreeMap<Key, Value>>>,
    started: Instant,
    root: CancellationToken,
    generations: HashMap<u64, CancellationToken>,
    tasks: HashMap<TaskId, CancellationToken>,
    history: Vec<ChatMessage>,
    /// Text streamed so far per open generation.
    partial: HashMap<u64, String>,
    tools: Vec<ToolSpec>,
    watched: Vec<String>,
    system_prompt: String,
    opts: SessionOptions,
}

impl Driver {
    async fn run(mut self, mut events: mpsc::Receiver<Event>) -> SessionExit {
        let welcome = self.reducer.welcome(self.now_ms());
        let mut exit = self.apply(welcome);
        let mut tick = tokio::time::interval(self.opts.tick);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        while exit.is_none() {
            let event = tokio::select! {
                biased;
                _ = self.root.cancelled() => break,
                e = events.recv() => match e {
                    Some(e) => e,
                    None => break,
                },
                _ = tick.tick() => Event::Tick,
            };
            self.observe(&event);
            let effects = self.reducer.handle(self.now_ms(), event);
            exit = self.apply(effects);
        }
        self.root.cancel();
        exit.unwrap_or(SessionExit::Closed)
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Bookkeeping for worker results before the reducer sees them.
    fn observe(&mut self, event: &Event) {
        if let Event::TaskFinished { task_id, .. } = event {
            self.tasks.remove(task_id);
        }
    }

    fn apply(&mut self, effects: Vec<Effect>) -> Option<SessionExit> {
        for effect in effects {
            match effect {
                Effect::Send(frame) => {
                    self.track_output(&frame);
                    match self.frames.try_send(frame) {
                        Ok(()) => {}
                        Err(mpsc::error::TrySendError::Full(_)) => {
                            return Some(SessionExit::ControlOverflow);
                        }
                        Err(mpsc::error::TrySendError::Closed(_)) => {
                            return Some(SessionExit::Closed);
                        }
                    }
                }
                Effect::CancelGeneration { generation } => {
                    if let Some(token) = self.generations.remove(&generation) {
                        token.cancel();
                    }
                    self.partial.remove(&generation);
                }
                Effect::Respond {
                    output_id,
                    generation,
                    ..
                } => self.respond(output_id, generation),
                Effect::StartTask {
                    task_id,
                    name,
                    deps,
                    args,
                    ..
                } => self.start_task(task_id, name, deps, args),
                Effect::CancelTask { task_id } => {
                    if let Some(token) = self.tasks.remove(&task_id) {
                        token.cancel();
                    }
                }
                Effect::ContextChanged {
                    key,
                    version,
                    context_version,
                } => self.context_changed(key, version, context_version),
            }
        }
        None
    }

    /// Keeps the conversation history in step with what the client was sent.
    fn track_output(&mut self, frame: &ServerFrame) {
        match &frame.body {
            ServerMessage::OutputDelta(d) => {
                self.partial
                    .entry(d.generation)
                    .or_default()
                    .push_str(&d.text);
            }
            ServerMessage::OutputCompleted(c) => {
                let text = self.partial.remove(&c.generation).unwrap_or_default();
                self.push_history(ChatMessage::new(Role::Assistant, text));
            }
            ServerMessage::OutputInvalidated(i) => {
                // S1 keeps what was sent; S2 trims to the played prefix from the playback ledger.
                if let Some(text) = self.partial.remove(&i.generation)
                    && !text.is_empty()
                {
                    self.push_history(ChatMessage::new(Role::Assistant, format!("{text}…")));
                }
            }
            _ => {}
        }
    }

    fn push_history(&mut self, message: ChatMessage) {
        self.history.push(message);
        let excess = self.history.len().saturating_sub(self.opts.max_history);
        self.history.drain(..excess);
    }

    fn context_changed(&mut self, key: Key, version: u64, context_version: u64) {
        let value = self
            .reducer
            .context()
            .get(&key)
            .map(|e| e.value.clone())
            .unwrap_or(Value::Null);
        self.context
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key.clone(), value.clone());
        if let Some(text) = user_text(&key, &value) {
            self.push_history(ChatMessage::new(Role::User, text));
        }
        if self.watched.iter().any(|p| key_matches(p, &key)) {
            let change = Change {
                key,
                version,
                context_version,
                value,
            };
            let fut = self.hooks.on_change(change, self.handle.clone());
            let token = self.root.clone();
            tokio::spawn(async move {
                tokio::select! {
                    _ = token.cancelled() => {}
                    _ = fut => {}
                }
            });
        }
    }

    fn start_task(
        &mut self,
        id: TaskId,
        name: String,
        deps: Vec<semafore_core::context::Dep>,
        args: Value,
    ) {
        let token = self.root.child_token();
        self.tasks.insert(id, token.clone());
        let run = TaskRun {
            id,
            wire_id: task_wire_id(id),
            name,
            args,
            deps,
            cancel: token.clone(),
        };
        let fut = self.hooks.run_task(run, self.handle.clone());
        let inbox = self.inbox.clone();
        tokio::spawn(async move {
            let outcome = tokio::select! {
                _ = token.cancelled() => return,
                outcome = fut => outcome,
            };
            let _ = inbox
                .send(Event::TaskFinished {
                    task_id: id,
                    outcome,
                })
                .await;
        });
    }

    fn respond(&mut self, output_id: String, generation: u64) {
        let token = self.root.child_token();
        self.generations.insert(generation, token.clone());
        let mut messages = Vec::with_capacity(self.history.len() + 1);
        messages.push(ChatMessage::new(Role::System, self.render_system()));
        messages.extend(self.history.iter().cloned());
        let turn = Turn {
            model: self.model.clone(),
            hooks: self.hooks.clone(),
            handle: self.handle.clone(),
            inbox: self.inbox.clone(),
            tools: self.tools.clone(),
            max_rounds: self.opts.max_tool_rounds,
            output_id,
            generation,
            token,
        };
        tokio::spawn(turn.run(messages));
    }

    /// The system prompt plus every context key that is not a conversation turn.
    fn render_system(&self) -> String {
        let mut out = self.system_prompt.clone();
        let context = self.context.read().unwrap_or_else(|e| e.into_inner());
        let mut lines = Vec::new();
        for (key, value) in context.iter() {
            if user_text(key, value).is_some() {
                continue;
            }
            let mut rendered = value.to_string();
            if rendered.chars().count() > self.opts.max_context_chars {
                rendered = rendered.chars().take(self.opts.max_context_chars).collect();
                rendered.push('…');
            }
            lines.push(format!("- {key}: {rendered}"));
        }
        if !lines.is_empty() {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str("Current context:\n");
            out.push_str(&lines.join("\n"));
        }
        out
    }
}

/// The text of a user turn, if `key` holds a text observation.
fn user_text(key: &str, value: &Value) -> Option<String> {
    if !key.starts_with("obs.") {
        return None;
    }
    let data = value.get("data")?;
    if data.get("kind")?.as_str()? != "text" {
        return None;
    }
    Some(data.get("text")?.as_str()?.to_owned())
}

/// One responsive output: model rounds with tool calls in between.
struct Turn {
    model: Arc<dyn ChatModel>,
    hooks: Arc<dyn AgentHooks>,
    handle: SessionHandle,
    inbox: mpsc::Sender<Event>,
    tools: Vec<ToolSpec>,
    max_rounds: usize,
    output_id: String,
    generation: u64,
    token: CancellationToken,
}

impl Turn {
    async fn run(self, mut messages: Vec<ChatMessage>) {
        for _ in 0..self.max_rounds {
            let (tx, mut rx) = mpsc::channel(64);
            let request = ChatRequest {
                messages: messages.clone(),
                tools: self.tools.clone(),
                ..Default::default()
            };
            let stream = tokio::spawn(self.model.stream(request, tx, self.token.clone()));
            let mut text = String::new();
            let mut calls = Vec::new();
            while let Some(event) = rx.recv().await {
                match event {
                    ModelEvent::Text(t) => {
                        text.push_str(&t);
                        let chunk = Event::OutputChunk {
                            output_id: self.output_id.clone(),
                            generation: self.generation,
                            text: t,
                        };
                        if self.inbox.send(chunk).await.is_err() {
                            return;
                        }
                    }
                    ModelEvent::ToolCall(c) => calls.push(c),
                }
            }
            let result = match stream.await {
                Ok(r) => r,
                Err(e) => Err(ModelError::Protocol(format!("model task ended: {e}"))),
            };
            if self.token.is_cancelled() {
                return;
            }
            if let Err(e) = result {
                return self.fail(model_failure(&e)).await;
            }
            if calls.is_empty() {
                let done = Event::OutputDone {
                    output_id: self.output_id.clone(),
                    generation: self.generation,
                };
                let _ = self.inbox.send(done).await;
                return;
            }
            messages.push(ChatMessage {
                role: Role::Assistant,
                content: text,
                tool_calls: calls.clone(),
                tool_call_id: None,
            });
            for call in calls {
                let id = call.id.clone();
                let fut = self.hooks.call_tool(call, self.handle.clone());
                let result = tokio::select! {
                    _ = self.token.cancelled() => return,
                    r = fut => r,
                };
                let content = match result {
                    Ok(Value::String(s)) => s,
                    Ok(v) => v.to_string(),
                    Err(e) => serde_json::json!({ "error": e }).to_string(),
                };
                messages.push(ChatMessage::tool_result(id, content));
            }
        }
        self.fail(format!("exceeded {} tool rounds", self.max_rounds))
            .await;
    }

    async fn fail(&self, reason: String) {
        let failed = Event::OutputFailed {
            output_id: self.output_id.clone(),
            generation: self.generation,
            reason,
        };
        let _ = self.inbox.send(failed).await;
    }
}

/// A client-safe failure reason. Provider response bodies are logged, never sent.
fn model_failure(e: &ModelError) -> String {
    match e {
        ModelError::Status { status, body } => {
            tracing::warn!(status, body = %body, "model request failed");
            format!("model returned HTTP {status}")
        }
        other => {
            tracing::warn!(error = %other, "model request failed");
            let s = other.to_string();
            s.chars().take(200).collect()
        }
    }
}
