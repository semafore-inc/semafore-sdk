//! The session driver: runs one [`SessionReducer`] and executes its effects.
//!
//! The driver is the only place that awaits on behalf of the reducer. It owns the reducer, a
//! bounded inbox of [`Event`]s, and the cancellation tokens of in-flight generations and tasks.
//! Model streams, tool calls, task runners and change handlers run as separate tokio tasks and
//! report back through the inbox, so a slow handler never delays an interrupt.

use crate::audio::{AudioOptions, EchoTap, MediaPacket, TrackTask};
use crate::hooks::{AgentHooks, Change, SessionHandle, TaskRun, key_matches};
use crate::speech::{OutputPlan, Playout, SpeakJob, Speaker, SpeechOptions};
use semafore_core::context::Key;
use semafore_core::protocol::ErrorCode;
use semafore_core::protocol::{
    FEATURE_AUDIO_INPUT, FEATURE_PLAYBACK_ACK, ServerFrame, ServerMessage,
};
use semafore_core::reducer::{AudioTrack, Effect, Event, SessionConfig, SessionReducer};
use semafore_core::task::{TaskId, task_wire_id};
use semafore_media::segment::{SegmentConfig, Segmenter};
use semafore_models::{
    ChatMessage, ChatModel, ChatRequest, ModelError, ModelEvent, Role, SpeechModel, ToolSpec,
};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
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
    /// Input audio processing (with `audio.input`).
    pub audio: AudioOptions,
    /// Spoken output (with `audio.output` and a speech model).
    pub speech: SpeechOptions,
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
            audio: AudioOptions::default(),
            speech: SpeechOptions::default(),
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
    /// Binary media frames go in here. Use `try_send`: a full queue means drop the frame.
    pub media: mpsc::Sender<MediaPacket>,
    /// Binary output audio frames for the client come out here (with `audio.output`). They are
    /// not ordered with respect to `frames`; each frame's header names its generation and chunk.
    pub media_out: mpsc::Receiver<Vec<u8>>,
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
    start_session_with_speech(opts, model, None, hooks)
}

/// Starts a session that can speak its replies. Speech is used when `opts.config` negotiated
/// `audio.output` and carries an `audio_output` format matching the model's.
pub fn start_session_with_speech(
    opts: SessionOptions,
    model: Arc<dyn ChatModel>,
    speech: Option<Arc<dyn SpeechModel>>,
    hooks: Arc<dyn AgentHooks>,
) -> Session {
    let (events_tx, events_rx) = mpsc::channel(opts.inbox_capacity);
    let (media_out_tx, media_out_rx) = mpsc::channel(opts.speech.queue.max(1));
    let (frames_tx, frames_rx) = mpsc::channel(opts.outbound_capacity);
    let (media_tx, media_rx) = mpsc::channel(opts.audio.queue.max(1));
    let context = Arc::new(RwLock::new(BTreeMap::new()));
    let handle = SessionHandle::new(&opts.config.session_id, events_tx.clone(), context.clone());
    let started = Instant::now();
    let reducer = SessionReducer::new(opts.config.clone(), 0);
    // Speak only with both a model and a negotiated format.
    let speech = speech.filter(|_| reducer.audio_output().is_some());
    let max_frame = opts.config.limits.max_control_frame_bytes as usize;
    let speech_plan = match (reducer.audio_output(), &speech) {
        (Some(format), Some(model)) => Some(OutputPlan::new(
            &opts.speech,
            model.format().sample_rate,
            format,
            max_frame,
        )),
        _ => None,
    };
    let playback = opts
        .config
        .features
        .iter()
        .any(|f| f == FEATURE_PLAYBACK_ACK);
    let root = CancellationToken::new();
    // Echo cancellation needs both directions of audio and a speech model.
    let hears = opts
        .config
        .features
        .iter()
        .any(|f| f == FEATURE_AUDIO_INPUT);
    let playout = match (reducer.audio_output(), &speech, &opts.audio.echo) {
        (Some(format), Some(_), Some(_)) if hears => {
            Some(Playout::new(EchoTap::new(started), format))
        }
        _ => None,
    };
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
        playing: None,
        playback,
        live: Arc::new(AtomicBool::new(false)),
        tracks: HashMap::new(),
        speech,
        speech_plan,
        speakers: HashMap::new(),
        media_out: media_out_tx,
        playout,
        opts,
    };
    let task = tokio::spawn(driver.run(events_rx, media_rx));
    Session {
        events: events_tx,
        frames: frames_rx,
        media: media_tx,
        media_out: media_out_rx,
        handle,
        task,
        shutdown: root,
    }
}

/// A conversation message and the output generation it belongs to.
///
/// User turns carry the generation they start; replies carry the one that produced them.
/// Ordering by generation puts an interrupted reply before the turn that superseded it.
#[derive(Clone, Debug)]
struct HistoryEntry {
    generation: u64,
    message: ChatMessage,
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
    history: Vec<HistoryEntry>,
    /// Chunks streamed so far per open generation, indexed by `chunk_seq - 1`.
    partial: HashMap<u64, Vec<String>>,
    /// The last completed output's chunks, kept while it may still be playing.
    playing: Option<(u64, Vec<String>)>,
    /// `playback.ack` was negotiated: history keeps only what the client played.
    playback: bool,
    /// Mirrors [`SessionReducer::output_live`] for the audio tasks' barge-in decisions.
    live: Arc<AtomicBool>,
    /// Open audio tracks by `binary_id`: the track ID and its task's queue.
    tracks: HashMap<u16, (String, mpsc::Sender<MediaPacket>)>,
    /// Speech model, present when replies are spoken.
    speech: Option<Arc<dyn SpeechModel>>,
    /// How spoken output is framed and encoded; set when the session speaks.
    speech_plan: Option<OutputPlan>,
    /// Speaker queues by generation.
    speakers: HashMap<u64, mpsc::UnboundedSender<SpeakJob>>,
    media_out: mpsc::Sender<Vec<u8>>,
    /// Where sent output audio is expected to play, for echo cancellation.
    playout: Option<Playout>,
    tools: Vec<ToolSpec>,
    watched: Vec<String>,
    system_prompt: String,
    opts: SessionOptions,
}

impl Driver {
    async fn run(
        mut self,
        mut events: mpsc::Receiver<Event>,
        mut media: mpsc::Receiver<MediaPacket>,
    ) -> SessionExit {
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
                Some(packet) = media.recv() => match self.route(packet) {
                    Some(reject) => reject,
                    None => continue,
                },
                _ = tick.tick() => Event::Tick,
            };
            self.observe(&event);
            let effects = self.reducer.handle(self.now_ms(), event);
            exit = self.apply(effects);
            self.live
                .store(self.reducer.output_live(), Ordering::Release);
        }
        self.root.cancel();
        exit.unwrap_or(SessionExit::Closed)
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Hands a binary frame to its track's task. Returns a rejection for an unknown track.
    /// A full track queue drops the frame; the jitter window reports it as a gap.
    fn route(&mut self, packet: MediaPacket) -> Option<Event> {
        let Some((track_id, queue)) = self.tracks.get(&packet.binary_id) else {
            return Some(Event::Reject {
                code: ErrorCode::InvalidTrack,
                message: format!("no open track has binary_id {}", packet.binary_id),
            });
        };
        if queue.try_send(packet).is_err() {
            tracing::debug!(track_id, "audio queue full; frame dropped");
        }
        None
    }

    fn open_track(&mut self, track: AudioTrack) {
        let (tx, rx) = mpsc::channel(self.opts.audio.queue.max(1));
        self.tracks
            .insert(track.binary_id, (track.track_id.clone(), tx));
        let task = TrackTask {
            track,
            opts: self.opts.audio.clone(),
            inbox: self.inbox.clone(),
            live: self.live.clone(),
            hooks: self.hooks.clone(),
            handle: self.handle.clone(),
            cancel: self.root.clone(),
            echo: self.playout.as_ref().map(|p| p.tap.clone()),
        };
        tokio::spawn(task.run(rx));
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
                    self.speakers.remove(&generation);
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
                Effect::OpenAudioTrack(track) => self.open_track(track),
                Effect::CloseAudioTrack { track_id } => {
                    self.tracks.retain(|_, (id, _)| *id != track_id);
                }
                Effect::SendMedia(bytes) => match self.media_out.try_send(bytes.clone()) {
                    Ok(()) => {
                        if let Some(p) = self.playout.as_mut() {
                            p.sent(&bytes);
                        }
                    }
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        tracing::debug!("output audio queue full; frame dropped");
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => {}
                },
            }
        }
        None
    }

    /// Keeps the conversation history in step with what the client was sent and played.
    fn track_output(&mut self, frame: &ServerFrame) {
        match &frame.body {
            ServerMessage::OutputDelta(d) => {
                self.partial
                    .entry(d.generation)
                    .or_default()
                    .push(d.text.clone());
                if let Some(speaker) = self.speakers.get(&d.generation) {
                    let job = SpeakJob {
                        chunk_seq: d.chunk_seq,
                        text: d.text.clone(),
                    };
                    let _ = speaker.send(job);
                }
            }
            ServerMessage::OutputCompleted(c) => {
                let chunks = self.partial.remove(&c.generation).unwrap_or_default();
                let text = chunks.concat();
                self.push_history(c.generation, ChatMessage::new(Role::Assistant, text));
                self.playing = self.playback.then_some((c.generation, chunks));
            }
            ServerMessage::OutputInvalidated(i) => {
                // The client stops playing what it was told is invalid.
                if let Some(p) = self.playout.as_mut() {
                    p.interrupted();
                }
                let heard = i.last_played_chunk_seq;
                if let Some(chunks) = self.partial.remove(&i.generation) {
                    let text = heard_text(&chunks, heard);
                    if !text.is_empty() {
                        let message = ChatMessage::new(Role::Assistant, format!("{text}…"));
                        self.push_history(i.generation, message);
                    }
                } else if let Some((generation, chunks)) = self.playing.take()
                    && generation == i.generation
                    && let Some(played) = heard
                {
                    self.trim_completed(generation, &chunks, played);
                }
            }
            _ => {}
        }
    }

    /// Cuts a completed reply that was interrupted while playing down to its played prefix.
    fn trim_completed(&mut self, generation: u64, chunks: &[String], played: u64) {
        let Some(pos) = self
            .history
            .iter()
            .rposition(|e| e.generation == generation && e.message.role == Role::Assistant)
        else {
            return;
        };
        if played as usize >= chunks.len() {
            return;
        }
        let text = heard_text(chunks, Some(played));
        if text.is_empty() {
            self.history.remove(pos);
        } else {
            self.history[pos].message.content = format!("{text}…");
        }
    }

    fn push_history(&mut self, generation: u64, message: ChatMessage) {
        let at = self
            .history
            .iter()
            .rposition(|e| e.generation <= generation)
            .map_or(0, |i| i + 1);
        self.history.insert(
            at,
            HistoryEntry {
                generation,
                message,
            },
        );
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
            let generation = self.reducer.generation();
            self.push_history(generation, ChatMessage::new(Role::User, text));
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
        let speaking = self.speech.clone().zip(self.speech_plan.clone());
        let segment = speaking.map(|(speech, plan)| {
            let (tx, rx) = mpsc::unbounded_channel();
            self.speakers.insert(generation, tx);
            let speaker = Speaker {
                speech,
                inbox: self.inbox.clone(),
                output_id: output_id.clone(),
                generation,
                plan,
                voice: self.opts.speech.voice.clone(),
                cancel: token.clone(),
            };
            tokio::spawn(speaker.run(rx));
            self.opts.speech.segment.clone()
        });
        let mut messages = Vec::with_capacity(self.history.len() + 1);
        messages.push(ChatMessage::new(Role::System, self.render_system()));
        messages.extend(self.history.iter().map(|e| e.message.clone()));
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
            segment,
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

/// The text the client heard: every chunk, or the first `played` when playout is known.
fn heard_text(chunks: &[String], played: Option<u64>) -> String {
    let n = played.map_or(chunks.len(), |p| (p as usize).min(chunks.len()));
    chunks[..n].concat()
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
    /// With spoken output, text is sent in speakable segments instead of model-sized pieces.
    segment: Option<SegmentConfig>,
}

impl Turn {
    async fn run(self, mut messages: Vec<ChatMessage>) {
        let mut segmenter = self.segment.clone().map(Segmenter::new);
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
                        let pieces = match segmenter.as_mut() {
                            Some(s) => s.push(&t),
                            None => vec![t],
                        };
                        if !self.chunks(pieces).await {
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
            // A round's text is complete: speak its tail before tools run or the output ends.
            let tail = segmenter.as_mut().and_then(Segmenter::finish);
            if !self.chunks(tail.into_iter().collect()).await {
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

    /// Sends text chunks. Returns false once the session is gone.
    async fn chunks(&self, pieces: Vec<String>) -> bool {
        for text in pieces {
            let chunk = Event::OutputChunk {
                output_id: self.output_id.clone(),
                generation: self.generation,
                text,
            };
            if self.inbox.send(chunk).await.is_err() {
                return false;
            }
        }
        true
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
