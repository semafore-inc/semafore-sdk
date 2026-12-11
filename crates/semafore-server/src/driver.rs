//! The session driver: runs one [`SessionReducer`] and executes its effects.
//!
//! The driver is the only place that awaits on behalf of the reducer. It owns the reducer, a
//! bounded inbox of [`Event`]s, and the cancellation tokens of in-flight generations and tasks.
//! Model streams, tool calls, task runners and change handlers run as separate tokio tasks and
//! report back through the inbox, so a slow handler never delays an interrupt.

use crate::actions::{ActionHooks, Actions, SessionActions};
use crate::audio::{AudioOptions, EchoTap, MediaPacket, RealtimeSink, TrackTask};
use crate::duplex::{self, DuplexOptions, DuplexOutput};
use crate::hooks::{AgentHooks, Change, SessionHandle, TaskRun, key_matches};
use crate::images::{Image, ImagePacket, ImageStore, Pending};
use crate::speech::{OutputPlan, Playout, SpeakJob, Speaker, SpeechOptions};
use semafore_core::context::Key;
use semafore_core::protocol::{ErrorCode, ImageCodec};
use semafore_core::protocol::{
    FEATURE_AUDIO_INPUT, FEATURE_PLAYBACK_ACK, ServerFrame, ServerMessage,
};
use semafore_core::reducer::{AudioTrack, Effect, Event, SessionConfig, SessionReducer};
use semafore_core::task::{TaskId, task_wire_id};
use semafore_media::segment::{SegmentConfig, Segmenter};
use semafore_models::{
    ChatMessage, ChatModel, ChatRequest, ModelError, ModelEvent, RealtimeCapabilities,
    RealtimeCommand, RealtimeEvent, RealtimeModel, RealtimeSetup, Role, SpeechModel, ToolSpec,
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
    /// Replies from a realtime model.
    pub duplex: DuplexOptions,
    /// Durable actions (with `action.proposal`); set by [`crate::Runtime::with_actions`].
    pub actions: Option<Arc<Actions>>,
    /// How the world model's first episode starts (with `world.stream`).
    pub world_setup: semafore_models::world::WorldSetup,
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
            duplex: DuplexOptions::default(),
            actions: None,
            world_setup: semafore_models::world::WorldSetup::default(),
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
    /// Camera stills go in here (with `video.input`). Use `try_send`: a full queue means drop
    /// the still; the next accepted one reports the gap.
    pub images: mpsc::Sender<ImagePacket>,
    /// Binary output audio frames for the client come out here (with `audio.output`). They are
    /// not ordered with respect to `frames`; each frame's header names its generation and chunk.
    pub media_out: mpsc::Receiver<Vec<u8>>,
    /// Binary world frames for the client come out here (with `world.stream`). The producer
    /// never waits: read promptly or frames are dropped.
    pub world_out: mpsc::Receiver<Vec<u8>>,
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
    let models = SessionModels {
        chat: model,
        speech,
        realtime: None,
        world: None,
    };
    start_session_with_models(opts, models, hooks)
}

/// The models one session uses.
#[derive(Clone)]
pub struct SessionModels {
    /// Answers turns unless a realtime model does.
    pub chat: Arc<dyn ChatModel>,
    /// Speaks chat replies when `audio.output` is negotiated.
    pub speech: Option<Arc<dyn SpeechModel>>,
    /// Hears utterances and speaks replies itself; when set it answers every turn, and the
    /// transcriber and speech model are not used.
    pub realtime: Option<Arc<dyn RealtimeModel>>,
    /// Streams frames to the client when `world.stream` is negotiated.
    pub world: Option<Arc<dyn semafore_models::world::WorldModel>>,
}

/// Starts a session with the given models.
pub fn start_session_with_models(
    opts: SessionOptions,
    models: SessionModels,
    hooks: Arc<dyn AgentHooks>,
) -> Session {
    let SessionModels {
        chat: model,
        speech,
        realtime,
        world,
    } = models;
    let speech = speech.filter(|_| realtime.is_none());
    let (events_tx, events_rx) = mpsc::channel(opts.inbox_capacity);
    let (media_out_tx, media_out_rx) = mpsc::channel(opts.speech.queue.max(1));
    let (frames_tx, frames_rx) = mpsc::channel(opts.outbound_capacity);
    let (media_tx, media_rx) = mpsc::channel(opts.audio.queue.max(1));
    let (images_tx, images_rx) = mpsc::channel(IMAGE_QUEUE);
    let (world_out_tx, world_out_rx) = mpsc::channel(crate::world::WORLD_OUT_QUEUE);
    let context = Arc::new(RwLock::new(BTreeMap::new()));
    let depth = opts.config.limits.max_pending_visual_samples as usize;
    let images = Arc::new(RwLock::new(ImageStore::new(depth)));
    let handle = SessionHandle::new(
        &opts.config.session_id,
        events_tx.clone(),
        context.clone(),
        images.clone(),
        &opts.config,
    );
    // Actions are offered as tools through a wrapper, so every model path sees them.
    let actions = opts
        .actions
        .clone()
        .and_then(|a| SessionActions::new(a, hooks.clone(), handle.clone(), events_tx.clone()));
    let hooks: Arc<dyn AgentHooks> = match &actions {
        Some(a) => Arc::new(ActionHooks {
            inner: hooks,
            actions: a.clone(),
        }),
        None => hooks,
    };
    let started = Instant::now();
    let reducer = SessionReducer::new(opts.config.clone(), 0);
    // Speak only with both a model and a negotiated format.
    let speech = speech.filter(|_| reducer.audio_output().is_some());
    let max_frame = opts.config.limits.max_control_frame_bytes as usize;
    let source_rate = match (&speech, &realtime) {
        (_, Some(rt)) => Some(rt.format().output_rate),
        (Some(model), None) => Some(model.format().sample_rate),
        (None, None) => None,
    };
    let speech_plan = match (reducer.audio_output(), source_rate) {
        (Some(format), Some(rate)) => Some(OutputPlan::new(&opts.speech, rate, format, max_frame)),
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
    let speaks = speech.is_some() || realtime.is_some();
    let playout = match (reducer.audio_output(), &opts.audio.echo) {
        (Some(format), Some(_)) if hears && speaks => {
            Some(Playout::new(EchoTap::new(started), format))
        }
        _ => None,
    };
    let (duplex, rt_events) = match realtime {
        Some(rt) => {
            let instructions = render_system(&hooks.system_prompt(), &context, &opts);
            let setup = RealtimeSetup {
                instructions: instructions.clone(),
                tools: hooks.tools(),
                voice: opts.speech.voice.clone(),
                audio_output: speech_plan.is_some(),
            };
            let (commands, events) =
                duplex::open(rt.clone(), setup, opts.duplex.queue, root.clone());
            let d = Duplex {
                commands,
                caps: rt.capabilities(),
                input_rate: rt.format().input_rate,
                outputs: HashMap::new(),
                instructions,
                down: None,
            };
            (Some(d), Some(events))
        }
        None => (None, None),
    };
    // The world runs only when the reducer has a stream (negotiated, with a format).
    let world = match world {
        Some(w) if reducer.world_state().is_some() => Some(crate::world::spawn(
            w,
            opts.world_setup.clone(),
            world_out_tx,
            events_tx.clone(),
            root.clone(),
        )),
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
        image_tracks: HashMap::new(),
        images,
        pending_images: Pending::default(),
        speech,
        speech_plan,
        speakers: HashMap::new(),
        media_out: media_out_tx,
        playout,
        duplex,
        actions,
        world,
        opts,
    };
    let task = tokio::spawn(driver.run(events_rx, media_rx, images_rx, rt_events));
    Session {
        events: events_tx,
        frames: frames_rx,
        media: media_tx,
        images: images_tx,
        media_out: media_out_rx,
        world_out: world_out_rx,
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

/// A session's realtime model connection and its replies.
struct Duplex {
    commands: mpsc::Sender<RealtimeCommand>,
    caps: RealtimeCapabilities,
    input_rate: u32,
    /// Replies by generation, kept after they end while they may still be playing.
    outputs: HashMap<u64, DuplexOutput>,
    /// Instructions the model has.
    instructions: String,
    /// Set once the connection is gone; later turns fail with it.
    down: Option<String>,
}

/// Camera stills queued between the transport and the driver. Stills are sampled at about one
/// per second, so a short queue only absorbs bursts.
const IMAGE_QUEUE: usize = 4;

/// Replies kept for truncation after they end.
const KEPT_REPLIES: u64 = 4;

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
    /// Open camera tracks by `binary_id`: the track ID and codec.
    image_tracks: HashMap<u16, (String, ImageCodec)>,
    /// Accepted stills, shared with [`SessionHandle`].
    images: Arc<RwLock<ImageStore>>,
    /// Stills waiting for the reducer's verdict on the current event.
    pending_images: Pending,
    /// Speech model, present when replies are spoken.
    speech: Option<Arc<dyn SpeechModel>>,
    /// How spoken output is framed and encoded; set when the session speaks.
    speech_plan: Option<OutputPlan>,
    /// Speaker queues by generation.
    speakers: HashMap<u64, mpsc::UnboundedSender<SpeakJob>>,
    media_out: mpsc::Sender<Vec<u8>>,
    /// Where sent output audio is expected to play, for echo cancellation.
    playout: Option<Playout>,
    /// The realtime model, when it answers turns.
    duplex: Option<Duplex>,
    /// Durable actions, when the runtime has a store and the agent declares actions.
    actions: Option<Arc<SessionActions>>,
    /// The world stream (with `world.stream`).
    world: Option<crate::world::WorldLink>,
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
        mut images: mpsc::Receiver<ImagePacket>,
        mut realtime: Option<mpsc::Receiver<RealtimeEvent>>,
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
                Some(packet) = images.recv() => self.route_image(packet),
                Some(ev) = recv_realtime(&mut realtime) => {
                    for event in self.on_realtime(ev) {
                        if exit.is_none() {
                            exit = self.feed(event);
                        }
                    }
                    continue;
                }
                _ = tick.tick() => Event::Tick,
            };
            exit = self.feed(event);
        }
        self.root.cancel();
        if let Some(a) = &self.actions {
            a.end();
        }
        exit.unwrap_or(SessionExit::Closed)
    }

    /// Runs one event through the reducer and executes its effects.
    fn feed(&mut self, event: Event) -> Option<SessionExit> {
        self.observe(&event);
        let effects = self.reducer.handle(self.now_ms(), event);
        let exit = self.apply(effects);
        self.pending_images.clear();
        self.live
            .store(self.reducer.output_live(), Ordering::Release);
        if let Some(a) = &self.actions {
            a.set_generation(self.reducer.generation());
        }
        exit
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

    /// Holds a still for the reducer, which decides whether it is accepted. Refuses a still for
    /// no open camera track, or one that is plainly not in the track's codec.
    fn route_image(&mut self, packet: ImagePacket) -> Event {
        let Some((track_id, codec)) = self.image_tracks.get(&packet.binary_id).cloned() else {
            return Event::Reject {
                code: ErrorCode::InvalidTrack,
                message: format!("no open camera track has binary_id {}", packet.binary_id),
            };
        };
        if !codec.matches(&packet.payload) {
            return Event::Reject {
                code: ErrorCode::InvalidTrack,
                message: format!(
                    "still {} of `{track_id}` is not {}",
                    packet.seq,
                    codec.as_str()
                ),
            };
        }
        let bytes = packet.payload.len() as u64;
        let seq = u64::from(packet.seq);
        self.pending_images.hold(Image {
            track_id: track_id.clone(),
            seq,
            captured_at_ms: packet.captured_at_ms,
            codec,
            data: Arc::from(packet.payload),
            received_at: Instant::now(),
        });
        Event::Image {
            track_id,
            seq,
            captured_at_ms: packet.captured_at_ms,
            bytes,
        }
    }

    fn images(&self) -> std::sync::RwLockWriteGuard<'_, ImageStore> {
        self.images.write().unwrap_or_else(|e| e.into_inner())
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
            realtime: self.duplex.as_ref().map(|d| RealtimeSink {
                commands: d.commands.clone(),
                rate: d.input_rate,
            }),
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
                    if let Some(d) = self.duplex.as_mut()
                        && let Some(o) = d.outputs.get_mut(&generation)
                        && !o.cancelled
                    {
                        o.cancelled = true;
                        d.command(RealtimeCommand::Cancel { tag: generation });
                    }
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
                Effect::OpenImageTrack(track) => {
                    self.images().open(&track.track_id);
                    self.image_tracks
                        .insert(track.binary_id, (track.track_id, track.codec));
                }
                Effect::CloseImageTrack { track_id } => {
                    self.image_tracks.retain(|_, (id, _)| *id != track_id);
                    self.images().close(&track_id);
                }
                Effect::KeepImage { track_id, seq } => {
                    if let Some(image) = self.pending_images.take(&track_id, seq) {
                        self.stream_to_duplex(&image);
                        self.images().keep(image);
                    }
                }
                Effect::WorldAction { seq, value } => {
                    if let Some(w) = &self.world {
                        w.action(seq, value);
                    }
                }
                Effect::WorldReset {
                    episode,
                    prompt,
                    seed,
                } => {
                    if let Some(w) = &self.world {
                        let _ = w.commands.send(crate::world::WorldCommand::Reset {
                            episode,
                            prompt,
                            seed,
                        });
                    }
                }
                Effect::WorldPause { paused } => {
                    if let Some(w) = &self.world {
                        let _ = w.commands.send(crate::world::WorldCommand::Pause(paused));
                    }
                }
                Effect::Decide { token } => match &self.actions {
                    Some(a) => a.decide(token),
                    None => tracing::warn!("action.decide without an action store"),
                },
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
                self.truncate_duplex(i.generation, heard);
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
        if let Some(a) = &self.actions {
            a.context_changed(&key, version);
        }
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
            if let Some(d) = self.duplex.as_ref() {
                d.command(RealtimeCommand::UserText(text.clone()));
            }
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
        if self.duplex.is_some() {
            return self.respond_duplex(output_id, generation);
        }
        let speaking = self.speech.clone().zip(self.speech_plan.clone());
        let segment = speaking.map(|(speech, plan)| {
            let (tx, rx) = mpsc::unbounded_channel();
            self.speakers.insert(generation, tx);
            let speaker = Speaker {
                session_id: self.handle.session_id().to_owned(),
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
        if self.model.capabilities().vision {
            self.attach_stills(&mut messages);
        }
        let turn = Turn {
            model: self.model.clone(),
            hooks: self.hooks.clone(),
            handle: self.handle.for_output(&output_id, generation),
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

    /// Shows a vision model the newest still of every camera track that is younger than
    /// `visual_max_age_ms`, on the last user message (or a new one when there is none). Stills
    /// stay out of the history: each turn sees the camera as it is now.
    fn attach_stills(&self, messages: &mut Vec<ChatMessage>) {
        let max_age = Duration::from_millis(u64::from(self.opts.config.limits.visual_max_age_ms));
        let stills: Vec<_> = self
            .images
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .latest_all()
            .filter(|i| i.received_at.elapsed() <= max_age)
            .map(Image::input)
            .collect();
        if stills.is_empty() {
            return;
        }
        match messages.iter_mut().rev().find(|m| m.role == Role::User) {
            Some(user) => user.images.extend(stills),
            None => {
                let mut user = ChatMessage::new(Role::User, "(camera)");
                user.images = stills;
                messages.push(user);
            }
        }
    }

    /// The system prompt plus every context key that is not a conversation turn.
    fn render_system(&self) -> String {
        render_system(&self.system_prompt, &self.context, &self.opts)
    }

    /// Asks the realtime model for the reply of `generation`.
    fn respond_duplex(&mut self, output_id: String, generation: u64) {
        let instructions = self.render_system();
        let plan = self.speech_plan.clone();
        let chunk_ms = self.opts.duplex.chunk_ms;
        let Some(d) = self.duplex.as_mut() else {
            return;
        };
        d.outputs
            .retain(|g, _| g.saturating_add(KEPT_REPLIES) > generation);
        d.outputs.insert(
            generation,
            DuplexOutput::new(output_id.clone(), generation, plan.as_ref(), chunk_ms),
        );
        if let Some(reason) = d.down.clone() {
            let failed = Event::OutputFailed {
                output_id,
                generation,
                reason,
            };
            let _ = self.inbox.try_send(failed);
            return;
        }
        if instructions != d.instructions {
            d.command(RealtimeCommand::Instructions(instructions.clone()));
            d.instructions = instructions;
        }
        d.command(RealtimeCommand::Respond { tag: generation });
    }

    /// Sends an accepted camera still to a realtime model that sees video, as it arrives.
    fn stream_to_duplex(&self, image: &Image) {
        if let Some(d) = self
            .duplex
            .as_ref()
            .filter(|d| d.caps.video_input && d.down.is_none())
        {
            d.command(RealtimeCommand::Image(image.input()));
        }
    }

    /// Cuts the model's record of an interrupted reply to what the user heard.
    fn truncate_duplex(&mut self, generation: u64, played: Option<u64>) {
        let Some(d) = self.duplex.as_ref() else {
            return;
        };
        if !d.caps.truncate {
            return;
        }
        let Some(ms) = d
            .outputs
            .get(&generation)
            .and_then(|o| o.heard_ms(played, Instant::now()))
        else {
            return;
        };
        d.command(RealtimeCommand::Truncate {
            tag: generation,
            played_ms: ms,
        });
    }

    /// Turns a realtime model event into reducer events.
    fn on_realtime(&mut self, event: RealtimeEvent) -> Vec<Event> {
        let mut out = Vec::new();
        let Some(d) = self.duplex.as_mut() else {
            return out;
        };
        let now = Instant::now();
        match event {
            RealtimeEvent::InputTranscript(text) => {
                let generation = self.reducer.generation();
                self.push_history(generation, ChatMessage::new(Role::User, text));
            }
            RealtimeEvent::Text { tag, text } => {
                if let Some(o) = d.reply(tag) {
                    o.text(text, &mut out);
                }
            }
            RealtimeEvent::Audio { tag, samples } => {
                if let Some(o) = d.reply(tag) {
                    o.audio(&samples, now, &mut out);
                }
            }
            RealtimeEvent::ToolCall { tag, call } => {
                if let Some(o) = d.reply(tag) {
                    o.calls.push(call);
                }
            }
            RealtimeEvent::Done { tag } => {
                let max_rounds = self.opts.max_tool_rounds;
                let Some(o) = d.reply(tag) else {
                    return out;
                };
                if o.calls.is_empty() {
                    o.round_done(true, &mut out);
                    out.push(Event::OutputDone {
                        output_id: o.output_id.clone(),
                        generation: tag,
                    });
                    return out;
                }
                o.rounds += 1;
                if o.rounds >= max_rounds {
                    o.round_done(true, &mut out);
                    out.push(Event::OutputFailed {
                        output_id: o.output_id.clone(),
                        generation: tag,
                        reason: format!("exceeded {max_rounds} tool rounds"),
                    });
                    return out;
                }
                o.round_done(false, &mut out);
                let calls = std::mem::take(&mut o.calls);
                let commands = d.commands.clone();
                let token = self.generations.get(&tag).cloned();
                self.run_tools(tag, calls, commands, token);
            }
            RealtimeEvent::Failed { tag, reason } => {
                if let Some(o) = d.reply(tag) {
                    o.round_done(true, &mut out);
                    out.push(Event::OutputFailed {
                        output_id: o.output_id.clone(),
                        generation: tag,
                        reason,
                    });
                }
            }
            RealtimeEvent::Closed { reason } => {
                tracing::warn!(reason, "realtime model connection closed");
                let reason = format!("realtime model unavailable: {reason}");
                for o in d.outputs.values_mut().filter(|o| !o.cancelled) {
                    o.cancelled = true;
                    o.round_done(true, &mut out);
                    out.push(Event::OutputFailed {
                        output_id: o.output_id.clone(),
                        generation: o.generation,
                        reason: reason.clone(),
                    });
                }
                d.down = Some(reason);
            }
        }
        out
    }

    /// Runs one round's tool calls, returns their results and asks for the rest of the reply.
    fn run_tools(
        &self,
        tag: u64,
        calls: Vec<semafore_models::ToolCall>,
        commands: mpsc::Sender<RealtimeCommand>,
        token: Option<CancellationToken>,
    ) {
        let Some(token) = token else {
            return;
        };
        let hooks = self.hooks.clone();
        let handle = self.handle.clone();
        tokio::spawn(async move {
            for call in calls {
                let id = call.id.clone();
                let fut = hooks.call_tool(call, handle.clone());
                let result = tokio::select! {
                    _ = token.cancelled() => return,
                    r = fut => r,
                };
                let output = match result {
                    Ok(Value::String(s)) => s,
                    Ok(v) => v.to_string(),
                    Err(e) => serde_json::json!({ "error": e }).to_string(),
                };
                let result = RealtimeCommand::ToolResult {
                    call_id: id,
                    output,
                };
                if token.is_cancelled() || commands.send(result).await.is_err() {
                    return;
                }
            }
            if !token.is_cancelled() {
                let _ = commands.send(RealtimeCommand::Respond { tag }).await;
            }
        });
    }
}

impl Duplex {
    /// The reply of `tag`, unless it was cancelled.
    fn reply(&mut self, tag: u64) -> Option<&mut DuplexOutput> {
        self.outputs.get_mut(&tag).filter(|o| !o.cancelled)
    }

    /// Queues a command for the model. A full queue drops it, which fails the reply it was for
    /// only through the model's own error.
    fn command(&self, command: RealtimeCommand) {
        if let Err(e) = self.commands.try_send(command) {
            tracing::warn!(error = %e, "realtime command queue full or closed; command dropped");
        }
    }
}

async fn recv_realtime(rx: &mut Option<mpsc::Receiver<RealtimeEvent>>) -> Option<RealtimeEvent> {
    match rx.as_mut() {
        Some(rx) => rx.recv().await,
        None => std::future::pending().await,
    }
}

/// The system prompt plus every context key that is not a conversation turn.
fn render_system(
    system_prompt: &str,
    context: &RwLock<BTreeMap<Key, Value>>,
    opts: &SessionOptions,
) -> String {
    let mut out = system_prompt.to_owned();
    let context = context.read().unwrap_or_else(|e| e.into_inner());
    let mut lines = Vec::new();
    for (key, value) in context.iter() {
        if user_text(key, value).is_some() || is_audio_turn(value) {
            continue;
        }
        let mut rendered = value.to_string();
        if rendered.chars().count() > opts.max_context_chars {
            rendered = rendered.chars().take(opts.max_context_chars).collect();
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

/// An audio-only user turn (`{"data": {"kind": "audio"}}`), which a realtime model heard.
fn is_audio_turn(value: &Value) -> bool {
    value
        .get("data")
        .and_then(|d| d.get("kind"))
        .and_then(Value::as_str)
        == Some("audio")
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
                context: Some(self.handle.request_context()),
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
                images: Vec::new(),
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
