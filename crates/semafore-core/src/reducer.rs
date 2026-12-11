//! The session reducer: the control plane's single writer.
//!
//! `SessionReducer::handle(now_ms, Event) -> Vec<Effect>` is deterministic and never awaits.
//! It alone advances the output generation, writes the context store, moves tasks through the
//! D3 state machine and applies the command ledger. Model calls, Python handlers and media
//! nodes run elsewhere; their results come back as [`Event`]s.
//!
//! Correctness rests on two fences, both enforced here:
//! - **Egress fence:** output chunks from a closed generation never become `output.delta`.
//! - **Commit fence:** a task result is committed only if every dependency is still current.
//!
//! Cancellation ([`Effect::CancelGeneration`], [`Effect::CancelTask`]) only saves compute.

mod actions;
mod app_events;
mod media;
mod playback;
mod resident;
mod speech;
mod types;
mod world;

use media::ImageRate;
pub use media::{AudioTrack, ImageTrack, SpeechSignal};
use playback::Playback;
use speech::Speaking;
pub use types::{Effect, Event, TaskOutcome, TaskSpec};

use crate::context::{ContextStore, Key, Version};
use crate::ledger::{AttachmentGate, CommandLedger, LedgerOutcome};
use crate::task::{Lane, Survives, TaskId, TaskRecord, parse_task_id, task_wire_id};
use semafore_protocol::{
    AudioOutputFormat, ClientFrame, ClientMessage, CommandAck, ErrorCode, FEATURE_AUDIO_OUTPUT,
    FEATURE_PLAYBACK_ACK, GapReason, InvalidationReason, Limits, ObservationData, ObservationGap,
    ObservationSubmit, OutputCompleted, OutputDelta, OutputInvalidated, PROTOCOL_VERSION,
    RetryScope, RuntimeError, ServerFrame, ServerMessage, TaskState,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

/// Static configuration of one logical session.
#[derive(Clone, Debug)]
pub struct SessionConfig {
    pub session_id: String,
    pub attachment_epoch: u64,
    pub version: String,
    pub features: Vec<String>,
    pub revision: Option<String>,
    pub limits: Limits,
    pub command_window_ttl_ms: u64,
    pub max_commands: usize,
    /// Format of spoken output. Speech is enabled when this is set and `audio.output` was
    /// negotiated; the runtime sets it from its speech model.
    pub audio_output: Option<AudioOutputFormat>,
    /// How many reliable events are kept for `runtime.replay` (0 keeps none).
    pub replay_events: usize,
    /// The world stream. Enabled when this is set and `world.stream` was negotiated; the
    /// runtime sets it from its world model.
    pub world: Option<semafore_protocol::WorldOutputFormat>,
}

impl SessionConfig {
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            attachment_epoch: 1,
            version: PROTOCOL_VERSION.to_owned(),
            features: vec!["text.control".into(), "task.status".into()],
            revision: None,
            limits: Limits::default(),
            command_window_ttl_ms: 10 * 60 * 1000,
            max_commands: 256,
            audio_output: None,
            replay_events: 256,
            world: None,
        }
    }
}

/// Counters for drops and fences, reported through metrics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub fenced_chunks: u64,
    pub fenced_results: u64,
    pub gaps_reported: u64,
    pub duplicate_commands: u64,
    /// Output audio frames dropped by the egress fence or out of chunk order.
    pub fenced_audio: u64,
    /// Camera stills dropped under the visual sampling budget.
    pub dropped_images: u64,
}

#[derive(Clone, Debug)]
struct ActiveOutput {
    output_id: String,
    generation: u64,
    context_version: u64,
    chunk_seq: u64,
}

pub struct SessionReducer {
    cfg: SessionConfig,
    audio_tracks: BTreeMap<String, AudioTrack>,
    image_tracks: BTreeMap<String, ImageTrack>,
    image_rate: HashMap<String, ImageRate>,
    playback_enabled: bool,
    actions_enabled: bool,
    actions: BTreeMap<String, semafore_protocol::ActionStatus>,
    playback: Option<Playback>,
    audio_output: Option<AudioOutputFormat>,
    speaking: Option<Speaking>,
    audio_seq: u32,
    gate: AttachmentGate,
    ledger: CommandLedger,
    context: ContextStore,
    generation: u64,
    server_seq: u64,
    active_output: Option<ActiveOutput>,
    next_output: u64,
    tasks: BTreeMap<TaskId, TaskRecord>,
    task_args: HashMap<TaskId, Value>,
    next_task: TaskId,
    track_last_seq: HashMap<String, u64>,
    reply_to: Option<String>,
    counters: Counters,
    out: Vec<Effect>,
    /// Reliable events kept for replay, oldest first (never `runtime.welcome`).
    retained: std::collections::VecDeque<ServerFrame>,
    /// Highest `server_seq` dropped from `retained`: replay must start after it.
    evicted_through: u64,
    /// The transport is detached (resident grace); output is fenced until reattach.
    detached: bool,
    /// The world stream, when negotiated.
    world: Option<world::World>,
}

impl SessionReducer {
    pub fn new(cfg: SessionConfig, now_ms: u64) -> Self {
        let ledger =
            CommandLedger::new("cw_1", now_ms, cfg.command_window_ttl_ms, cfg.max_commands);
        Self {
            playback_enabled: cfg.features.iter().any(|f| f == FEATURE_PLAYBACK_ACK),
            actions_enabled: cfg
                .features
                .iter()
                .any(|f| f == semafore_protocol::FEATURE_ACTION_PROPOSAL),
            actions: BTreeMap::new(),
            audio_tracks: BTreeMap::new(),
            image_tracks: BTreeMap::new(),
            image_rate: HashMap::new(),
            playback: None,
            audio_output: cfg
                .audio_output
                .clone()
                .filter(|_| cfg.features.iter().any(|f| f == FEATURE_AUDIO_OUTPUT)),
            speaking: None,
            audio_seq: 0,
            gate: AttachmentGate::new(cfg.attachment_epoch),
            ledger,
            context: ContextStore::new(),
            generation: 0,
            server_seq: 0,
            active_output: None,
            next_output: 1,
            tasks: BTreeMap::new(),
            task_args: HashMap::new(),
            next_task: 1,
            track_last_seq: HashMap::new(),
            reply_to: None,
            counters: Counters::default(),
            out: Vec::new(),
            retained: std::collections::VecDeque::new(),
            evicted_through: 0,
            detached: false,
            world: cfg
                .world
                .as_ref()
                .filter(|_| {
                    cfg.features
                        .iter()
                        .any(|f| f == semafore_protocol::FEATURE_WORLD_STREAM)
                })
                .map(|_| world::World::new()),
            cfg,
        }
    }

    /// True while output is streaming, its audio is still being sent or, with `playback.ack`,
    /// it is still unplayed. Barge-in applies only then.
    pub fn output_live(&self) -> bool {
        self.active_output.is_some()
            || self.playback.as_ref().is_some_and(Playback::unplayed)
            || self.speaking.as_ref().is_some_and(Speaking::pending)
    }

    /// The negotiated spoken-output format, when replies are spoken.
    pub fn audio_output(&self) -> Option<&AudioOutputFormat> {
        self.audio_output.as_ref()
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn context(&self) -> &ContextStore {
        &self.context
    }

    pub fn counters(&self) -> &Counters {
        &self.counters
    }

    pub fn task(&self, id: TaskId) -> Option<&TaskRecord> {
        self.tasks.get(&id)
    }

    pub fn tasks(&self) -> impl Iterator<Item = &TaskRecord> {
        self.tasks.values()
    }

    /// The `runtime.welcome` frame for the current attachment.
    pub fn welcome(&mut self, now_ms: u64) -> Vec<Effect> {
        self.send_welcome(now_ms);
        if self.world.is_some() {
            self.world_started();
        }
        std::mem::take(&mut self.out)
    }

    /// Applies one event and returns the effects to execute, in order.
    pub fn handle(&mut self, now_ms: u64, event: Event) -> Vec<Effect> {
        match event {
            Event::Client { frame } => self.on_client(now_ms, frame),
            Event::OutputChunk {
                output_id,
                generation,
                text,
            } => self.on_chunk(&output_id, generation, text),
            Event::OutputDone {
                output_id,
                generation,
            } => self.on_done(&output_id, generation),
            Event::SpawnTask { spec } => self.on_spawn(now_ms, spec),
            Event::TaskFinished { task_id, outcome } => self.on_finished(now_ms, task_id, outcome),
            Event::Commit { key, value } => self.commit(key, value),
            Event::Publish {
                topic,
                data,
                task_id,
                generation,
            } => self.on_publish(now_ms, topic, data, task_id, generation),
            Event::Tick => self.on_tick(now_ms),
            Event::OutputFailed {
                output_id,
                generation,
                reason,
            } => self.on_output_failed(&output_id, generation, &reason),
            Event::Reject { code, message } => self.error(code, &message, RetryScope::None),
            Event::ActionProposed(p) => self.on_action_proposed(p),
            Event::ActionStatus(s) => self.on_action_status(s),
            Event::Detach => self.on_detach(),
            Event::Attach { epoch } => self.on_attach(now_ms, epoch),
            Event::WorldFailed { episode, reason } => self.on_world_failed(episode, reason),
            Event::WorldClosed { reason } => self.on_world_closed(reason),
            Event::Speech { track_id, signal } => self.on_speech(&track_id, signal),
            Event::Utterance {
                track_id,
                text,
                start_us,
                end_us,
            } => self.on_utterance(&track_id, text, start_us, end_us),
            Event::AudioTurn {
                track_id,
                start_us,
                end_us,
            } => self.on_audio_turn(&track_id, start_us, end_us),
            Event::MediaGap {
                track_id,
                from_seq,
                to_seq,
                reason,
            } => self.on_media_gap(track_id, from_seq, to_seq, reason),
            Event::Image {
                track_id,
                seq,
                captured_at_ms,
                bytes,
            } => self.on_image(now_ms, &track_id, seq, captured_at_ms, bytes),
            Event::OutputAudio {
                output_id,
                generation,
                chunk_seq,
                last,
                payload,
            } => self.on_output_audio(&output_id, generation, chunk_seq, last, &payload),
        }
        std::mem::take(&mut self.out)
    }

    // ---- client commands -------------------------------------------------------------

    fn on_client(&mut self, now_ms: u64, frame: ClientFrame) {
        if frame.session_id != self.cfg.session_id {
            return self.error(
                ErrorCode::WrongSession,
                "frame names another session",
                RetryScope::None,
            );
        }
        // The attachment check precedes dedupe so a stale attachment cannot read an outcome.
        // While detached no attachment is current: frames still queued from the lost
        // transport are refused, and the client learns so on replay.
        if self.detached {
            return self.error(
                ErrorCode::StaleAttachment,
                "the session is detached",
                RetryScope::AfterReattach,
            );
        }
        if let Err(code) = self.gate.check(frame.attachment_epoch) {
            return self.error(
                code,
                "attachment epoch is not current",
                RetryScope::AfterReattach,
            );
        }
        let command_id = frame.command_id.clone();
        if let Some(id) = &command_id {
            let Some(window) = frame.command_window.as_deref() else {
                return self.error(
                    ErrorCode::CommandWindowRequired,
                    "command_id requires command_window",
                    RetryScope::None,
                );
            };
            let body = serde_json::to_value(&frame.body).unwrap_or(Value::Null);
            match self.ledger.begin(window, id, &body, now_ms) {
                LedgerOutcome::New => {}
                LedgerOutcome::Duplicate(result) => {
                    self.counters.duplicate_commands += 1;
                    self.reply_to = Some(id.clone());
                    self.send(ServerMessage::CommandAck(CommandAck {
                        command_id: id.clone(),
                        duplicate: true,
                        result,
                    }));
                    self.reply_to = None;
                    return;
                }
                LedgerOutcome::Refused(code) => {
                    let retry = match code {
                        ErrorCode::CommandExpired => RetryScope::ReadStatus,
                        _ => RetryScope::None,
                    };
                    self.reply_to = Some(id.clone());
                    self.error(code, "command refused by the command window", retry);
                    self.reply_to = None;
                    return;
                }
            }
        }

        self.reply_to = command_id.clone();
        let result = match frame.body {
            ClientMessage::ObservationSubmit(obs) => self.on_observation(obs),
            ClientMessage::InteractionInterrupt(i) => self.on_interrupt(i.generation),
            ClientMessage::TaskCancel(c) => self.on_task_cancel(&c.task_id),
            ClientMessage::RuntimeReplay(r) => self.on_replay(r.after_server_seq),
            ClientMessage::PlaybackAck(ack) => self.on_playback_ack(&ack),
            ClientMessage::TrackOpen(open) => self.on_track_open(open),
            ClientMessage::TrackClose(close) => self.on_track_close(&close.track_id),
            ClientMessage::ActionDecide(d) => self.on_decide(d.token),
            ClientMessage::WorldAction(a) => self.on_world_action(a),
            ClientMessage::WorldControl(c) => self.on_world_control(c),
        };
        if let Some(id) = command_id {
            self.ledger.complete(&id, result.clone());
            self.send(ServerMessage::CommandAck(CommandAck {
                command_id: id,
                duplicate: false,
                result,
            }));
        }
        self.reply_to = None;
    }

    fn on_observation(&mut self, obs: ObservationSubmit) -> Value {
        let last = self.track_last_seq.get(&obs.track_id).copied().unwrap_or(0);
        if obs.track_seq <= last {
            return json!({"status": "duplicate_observation"});
        }
        if obs.track_seq > last + 1 {
            self.counters.gaps_reported += 1;
            self.send(ServerMessage::ObservationGap(ObservationGap {
                track_id: obs.track_id.clone(),
                from_seq: last + 1,
                to_seq: obs.track_seq - 1,
                reason: GapReason::Missing,
            }));
        }
        self.track_last_seq
            .insert(obs.track_id.clone(), obs.track_seq);

        let key = format!("obs.{}", obs.track_id);
        let is_turn = matches!(obs.data, ObservationData::Text { .. });
        let value = json!({
            "track_seq": obs.track_seq,
            "captured_at": obs.captured_at,
            "data": obs.data,
        });
        self.commit(key, value);
        if is_turn {
            self.new_turn();
        }
        json!({"status": "applied", "context_version": self.context.seq()})
    }

    fn on_interrupt(&mut self, generation: u64) -> Value {
        if generation != self.generation {
            return json!({"status": "noop", "generation": self.generation});
        }
        self.advance_generation(Some(InvalidationReason::UserInterrupt));
        json!({"status": "applied", "generation": self.generation})
    }

    fn on_task_cancel(&mut self, wire_id: &str) -> Value {
        let Some(id) = parse_task_id(wire_id).filter(|id| self.tasks.contains_key(id)) else {
            self.error(ErrorCode::UnknownTask, "no such task", RetryScope::None);
            return json!({"status": "unknown_task"});
        };
        if self.cancel_task(id, "client_cancel") {
            json!({"status": "cancelled"})
        } else {
            json!({"status": "noop"})
        }
    }

    // ---- turns and output -------------------------------------------------------------

    fn new_turn(&mut self) {
        let still_playing = self.playback.as_ref().is_some_and(Playback::unplayed);
        let reason = (self.active_output.is_some() || still_playing)
            .then_some(InvalidationReason::Superseded);
        self.advance_generation(reason);
        let output_id = format!("out_{}", self.next_output);
        self.next_output += 1;
        let context_version = self.context.seq();
        self.active_output = Some(ActiveOutput {
            output_id: output_id.clone(),
            generation: self.generation,
            context_version,
            chunk_seq: 0,
        });
        if self.audio_output.is_some() {
            self.speaking = Some(Speaking {
                output_id: output_id.clone(),
                generation: self.generation,
                text_through: 0,
                audio_through: 0,
                text_done: false,
            });
        }
        if self.playback_enabled {
            self.playback = Some(Playback {
                output_id: output_id.clone(),
                generation: self.generation,
                sent_through: 0,
                played_through: 0,
            });
        }
        self.out.push(Effect::Respond {
            output_id,
            generation: self.generation,
            context_version,
        });
    }

    /// Closes the current generation. Emits `output.invalidated` when `reason` is given.
    fn advance_generation(&mut self, reason: Option<InvalidationReason>) {
        let closed = self.generation;
        self.generation += 1;
        let active = self.active_output.take();
        let playback = self.playback.take();
        let speaking = self.speaking.take().filter(Speaking::pending);
        // A completed output that is still playing, or still being spoken, reports its sent
        // prefix too.
        let last_sent = active
            .map(|o| o.chunk_seq)
            .or_else(|| playback.as_ref().map(|p| p.sent_through))
            .or_else(|| speaking.map(|s| s.text_through));
        if let Some(reason) = reason {
            self.send(ServerMessage::OutputInvalidated(OutputInvalidated {
                generation: closed,
                next_generation: self.generation,
                reason,
                last_sent_chunk_seq: last_sent,
                last_played_chunk_seq: playback.map(|p| p.played_through),
            }));
        }
        self.out
            .push(Effect::CancelGeneration { generation: closed });
        let turn_tasks: Vec<TaskId> = self
            .tasks
            .values()
            .filter(|t| t.survives == Survives::Turn && t.origin_generation <= closed)
            .filter(|t| matches!(t.state, TaskState::Queued | TaskState::Running))
            .map(|t| t.id)
            .collect();
        for id in turn_tasks {
            self.cancel_task(id, "turn_closed");
        }
    }

    fn on_chunk(&mut self, output_id: &str, generation: u64, text: String) {
        let current = self.generation;
        let Some(o) = self.active_output.as_mut().filter(|o| {
            o.output_id == output_id && o.generation == generation && generation == current
        }) else {
            self.counters.fenced_chunks += 1;
            return;
        };
        o.chunk_seq += 1;
        if let Some(p) = self.playback.as_mut() {
            p.sent_through = o.chunk_seq;
        }
        if let Some(s) = self.speaking.as_mut() {
            s.text_through = o.chunk_seq;
        }
        let delta = OutputDelta {
            output_id: o.output_id.clone(),
            generation: o.generation,
            context_version: o.context_version,
            chunk_seq: o.chunk_seq,
            text,
        };
        self.send(ServerMessage::OutputDelta(delta));
    }

    fn on_done(&mut self, output_id: &str, generation: u64) {
        let matches = self.active_output.as_ref().is_some_and(|o| {
            o.output_id == output_id && o.generation == generation && generation == self.generation
        });
        if !matches {
            self.counters.fenced_chunks += 1;
            return;
        }
        let Some(o) = self.active_output.take() else {
            return;
        };
        if let Some(s) = self.speaking.as_mut() {
            s.text_done = true;
        }
        self.send(ServerMessage::OutputCompleted(OutputCompleted {
            output_id: o.output_id,
            generation: o.generation,
            context_version: o.context_version,
            last_chunk_seq: o.chunk_seq,
        }));
    }

    fn on_output_failed(&mut self, output_id: &str, generation: u64, reason: &str) {
        let matches = self.active_output.as_ref().is_some_and(|o| {
            o.output_id == output_id && o.generation == generation && generation == self.generation
        });
        if !matches {
            self.counters.fenced_chunks += 1;
            return;
        }
        self.active_output = None;
        // Audio already owed for sent chunks still plays out; no more text will come.
        if let Some(s) = self.speaking.as_mut() {
            s.text_done = true;
        }
        self.error(
            ErrorCode::ModelFailed,
            &format!("{output_id}: {reason}"),
            RetryScope::SameCommand,
        );
    }

    // ---- tasks ------------------------------------------------------------------------

    fn on_spawn(&mut self, now_ms: u64, spec: TaskSpec) {
        let id = self.next_task;
        self.next_task += 1;
        let record = TaskRecord {
            id,
            name: spec.name,
            deps: self.context.read(spec.reads),
            origin_generation: self.generation,
            deadline_ms: spec.deadline_ms.map(|d| now_ms.saturating_add(d)),
            lane: spec.lane,
            survives: spec.survives,
            state: TaskState::Queued,
            reason: None,
        };
        if !spec.args.is_null() {
            self.task_args.insert(id, spec.args);
        }
        self.tasks.insert(id, record);
        self.emit_task(id);
        self.schedule();
    }

    /// Starts queued tasks while lane permits allow. Background is bounded by the limits.
    fn schedule(&mut self) {
        let limit = self.cfg.limits.max_background_tasks as usize;
        let mut running_bg = self
            .tasks
            .values()
            .filter(|t| t.lane == Lane::Background && t.state == TaskState::Running)
            .count();
        let queued: Vec<TaskId> = self
            .tasks
            .values()
            .filter(|t| t.state == TaskState::Queued)
            .map(|t| t.id)
            .collect();
        for id in queued {
            let Some(t) = self.tasks.get_mut(&id) else {
                continue;
            };
            if t.lane == Lane::Background {
                if running_bg >= limit {
                    continue;
                }
                running_bg += 1;
            }
            if t.transition(TaskState::Running).is_err() {
                continue;
            }
            let effect = Effect::StartTask {
                task_id: id,
                name: t.name.clone(),
                deps: t.deps.clone(),
                lane: t.lane,
                args: self.task_args.remove(&id).unwrap_or(Value::Null),
            };
            self.out.push(effect);
            self.emit_task(id);
        }
    }

    fn on_finished(&mut self, now_ms: u64, id: TaskId, outcome: TaskOutcome) {
        let generation = self.generation;
        let Some(t) = self
            .tasks
            .get_mut(&id)
            .filter(|t| t.state == TaskState::Running)
        else {
            // Late result from a cancelled, expired or obsolete task: fenced.
            self.counters.fenced_results += 1;
            return;
        };
        if let TaskOutcome::Failed { reason } = outcome {
            let _ = t.transition(TaskState::Failed);
            t.reason = Some(reason);
            self.emit_task(id);
            self.schedule();
            return;
        }
        let _ = t.transition(TaskState::Completed);
        let expired = t.deadline_ms.is_some_and(|d| now_ms > d);
        let turn_closed = t.survives == Survives::Turn && t.origin_generation < generation;
        let deps = t.deps.clone();

        let (state, reason, committed) = if expired {
            (TaskState::Expired, Some("deadline".to_owned()), None)
        } else if turn_closed {
            (TaskState::Obsolete, Some("turn_closed".to_owned()), None)
        } else {
            match outcome {
                TaskOutcome::Commit { key, value } => {
                    match self.context.commit_if_current(key.clone(), value, &deps) {
                        Ok(version) => (TaskState::Accepted, None, Some((key, version))),
                        Err(stale) => {
                            self.counters.fenced_results += 1;
                            (
                                TaskState::Obsolete,
                                Some(format!("dependency_changed:{}", stale.key)),
                                None,
                            )
                        }
                    }
                }
                _ => (TaskState::Accepted, None, None),
            }
        };
        if let Some(t) = self.tasks.get_mut(&id) {
            let _ = t.transition(state);
            t.reason = reason;
        }
        self.emit_task(id);
        if let Some((key, version)) = committed {
            self.after_commit(key, version);
        }
        self.schedule();
    }

    fn on_tick(&mut self, now_ms: u64) {
        let due: Vec<TaskId> = self
            .tasks
            .values()
            .filter(|t| matches!(t.state, TaskState::Queued | TaskState::Running))
            .filter(|t| t.deadline_ms.is_some_and(|d| now_ms > d))
            .map(|t| t.id)
            .collect();
        for id in due {
            let Some(t) = self.tasks.get_mut(&id) else {
                continue;
            };
            if t.state == TaskState::Running {
                let _ = t.transition(TaskState::Expired);
                t.reason = Some("deadline".into());
                self.out.push(Effect::CancelTask { task_id: id });
                self.emit_task(id);
            } else {
                self.cancel_task(id, "deadline");
            }
        }
        self.schedule();
    }

    /// Cancels a queued or running task. Returns false if it was already terminal.
    fn cancel_task(&mut self, id: TaskId, reason: &str) -> bool {
        let Some(t) = self.tasks.get_mut(&id) else {
            return false;
        };
        if t.transition(TaskState::Cancelling).is_err() {
            return false;
        }
        let _ = t.transition(TaskState::Cancelled);
        t.reason = Some(reason.to_owned());
        self.task_args.remove(&id);
        self.out.push(Effect::CancelTask { task_id: id });
        self.emit_task(id);
        self.schedule();
        true
    }

    // ---- context ----------------------------------------------------------------------

    fn commit(&mut self, key: Key, value: Value) {
        let version = self.context.commit(key.clone(), value);
        self.after_commit(key, version);
    }

    /// Announces a change and drops in-flight work that read an older version of the key.
    fn after_commit(&mut self, key: Key, version: Version) {
        self.out.push(Effect::ContextChanged {
            key: key.clone(),
            version,
            context_version: self.context.seq(),
        });
        let stale: Vec<(TaskId, TaskState)> = self
            .tasks
            .values()
            .filter(|t| matches!(t.state, TaskState::Queued | TaskState::Running))
            .filter(|t| t.deps.iter().any(|d| d.key == key && d.version != version))
            .map(|t| (t.id, t.state))
            .collect();
        let reason = format!("dependency_changed:{key}");
        for (id, state) in stale {
            if state == TaskState::Running {
                if let Some(t) = self.tasks.get_mut(&id) {
                    let _ = t.transition(TaskState::Obsolete);
                    t.reason = Some(reason.clone());
                }
                self.out.push(Effect::CancelTask { task_id: id });
                self.emit_task(id);
            } else {
                self.cancel_task(id, &reason);
            }
        }
    }

    // ---- emission ---------------------------------------------------------------------

    fn emit_task(&mut self, id: TaskId) {
        if let Some(t) = self.tasks.get(&id) {
            let status = t.status();
            self.send(ServerMessage::TaskStatus(status));
        }
    }

    fn error(&mut self, code: ErrorCode, message: &str, retry: RetryScope) {
        self.send(ServerMessage::RuntimeError(RuntimeError {
            code,
            message: message.to_owned(),
            retry,
        }));
    }

    fn send(&mut self, body: ServerMessage) {
        self.server_seq += 1;
        self.out.push(Effect::Send(ServerFrame {
            v: self.cfg.version.clone(),
            session_id: self.cfg.session_id.clone(),
            attachment_epoch: self.gate.epoch(),
            server_seq: self.server_seq,
            reply_to: self.reply_to.clone(),
            body,
        }));
        if let Some(Effect::Send(frame)) = self.out.last() {
            let frame = frame.clone();
            self.retain(frame);
        }
    }
}

/// Wire ID for a task, re-exported for runtimes.
pub fn wire_task_id(id: TaskId) -> String {
    task_wire_id(id)
}
