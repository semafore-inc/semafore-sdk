//! Reducer inputs ([`Event`]) and outputs ([`Effect`]), and the task request shapes.

use super::{AudioTrack, ImageTrack, SpeechSignal};
use crate::context::{Dep, Key, Version};
use crate::task::{Lane, Survives, TaskId};
use semafore_protocol::{
    ActionProposed, ActionStatus, ClientFrame, ErrorCode, GapReason, ServerFrame,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A task requested by agent code (a handler's `ctx.spawn`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TaskSpec {
    pub name: String,
    /// Context keys the task reads. Their current versions become its dependencies.
    #[serde(default)]
    pub reads: Vec<Key>,
    #[serde(default = "default_lane")]
    pub lane: Lane,
    /// Deadline relative to spawn time.
    #[serde(default)]
    pub deadline_ms: Option<u64>,
    #[serde(default)]
    pub survives: Survives,
    /// Opaque arguments handed back to the runtime in [`Effect::StartTask`].
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub args: Value,
}

fn default_lane() -> Lane {
    Lane::Background
}

/// What a finished task produced.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskOutcome {
    /// Commit `value` under `key`, fenced on the task's dependencies.
    Commit {
        key: Key,
        value: Value,
    },
    /// Finished with nothing to commit.
    Done,
    Failed {
        reason: String,
    },
}

/// Inputs to the reducer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    /// Explicit publication from trusted application code, with optional native fences.
    Publish {
        topic: String,
        data: Value,
        task_id: Option<TaskId>,
        generation: Option<u64>,
    },
    /// A frame from the attached client.
    Client {
        frame: ClientFrame,
    },
    /// A chunk from the responsive model for `output_id`.
    OutputChunk {
        output_id: String,
        generation: u64,
        text: String,
    },
    /// The responsive model finished `output_id`.
    OutputDone {
        output_id: String,
        generation: u64,
    },
    SpawnTask {
        spec: TaskSpec,
    },
    TaskFinished {
        task_id: TaskId,
        outcome: TaskOutcome,
    },
    /// Unconditional write from perception or agent code.
    Commit {
        key: Key,
        value: Value,
    },
    /// Time advanced; checks deadlines.
    Tick,
    /// The responsive model failed while producing `output_id`.
    OutputFailed {
        output_id: String,
        generation: u64,
        reason: String,
    },
    /// The transport refused something from the client before it reached the reducer
    /// (malformed frame, oversized frame). Reported as `runtime.error`.
    Reject {
        code: ErrorCode,
        message: String,
    },
    /// Speech detection on an input audio track.
    Speech {
        track_id: String,
        signal: SpeechSignal,
    },
    /// A transcribed utterance from an input audio track. Starts a user turn.
    Utterance {
        track_id: String,
        text: String,
        start_us: u64,
        end_us: u64,
    },
    /// A complete utterance from an input audio track that a realtime model hears directly.
    /// Starts a user turn without text; the observation records only the speech times.
    AudioTurn {
        track_id: String,
        start_us: u64,
        end_us: u64,
    },
    /// Synthesized audio for chunk `chunk_seq` of `output_id` (`audio.output`), encoded in the
    /// negotiated output format: `s16le` bytes, or one Opus packet. `last` marks the chunk's
    /// final frame, which may be empty.
    OutputAudio {
        output_id: String,
        generation: u64,
        chunk_seq: u64,
        #[serde(default)]
        last: bool,
        #[serde(default)]
        payload: Vec<u8>,
    },
    /// A camera still arrived on an image track (`video.input`). The runtime holds its bytes
    /// until the reducer answers with [`Effect::KeepImage`] or drops it.
    Image {
        track_id: String,
        seq: u64,
        captured_at_ms: u64,
        /// Image size in bytes.
        bytes: u64,
    },
    /// The resident transport detached: fence output and cancel tasks that do not survive
    /// detach. Reliable events keep accumulating for replay.
    Detach,
    /// A newer attachment of the same session took over (resident reattach): fences older
    /// epochs and sends `runtime.welcome` for it.
    Attach {
        epoch: u64,
    },
    /// The model proposed a durable action and the store recorded it (`action.proposal`).
    ActionProposed(ActionProposed),
    /// A durable action changed state.
    ActionStatus(ActionStatus),
    /// The world model reported that `episode` failed (`world.stream`).
    WorldFailed {
        episode: u64,
        reason: String,
    },
    /// The world model closed for the rest of the session.
    WorldClosed {
        reason: String,
    },
    /// Media frames `from_seq..=to_seq` of a track never reached processing.
    MediaGap {
        track_id: String,
        from_seq: u64,
        to_seq: u64,
        reason: GapReason,
    },
}

/// Outputs of the reducer, executed by the runtime.
#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    /// Deliver a reliable event to the client.
    Send(ServerFrame),
    /// Best-effort: stop producing output for a closed generation.
    CancelGeneration { generation: u64 },
    /// Ask the responsive model for a new output in the current generation.
    Respond {
        output_id: String,
        generation: u64,
        context_version: u64,
    },
    /// Run a task. Its result returns as [`Event::TaskFinished`].
    StartTask {
        task_id: TaskId,
        name: String,
        deps: Vec<Dep>,
        lane: Lane,
        args: Value,
    },
    /// Best-effort: stop a task's execution.
    CancelTask { task_id: TaskId },
    /// A key changed; runs `on(key)` handlers.
    ContextChanged {
        key: Key,
        version: Version,
        context_version: u64,
    },
    /// Start processing an input audio track.
    OpenAudioTrack(AudioTrack),
    /// Stop processing an input audio track.
    CloseAudioTrack { track_id: String },
    /// Start accepting stills on a camera track.
    OpenImageTrack(ImageTrack),
    /// Stop accepting stills on a camera track and forget its kept stills.
    CloseImageTrack { track_id: String },
    /// Keep the bytes of the still `seq` of `track_id`: it is now `obs.<track_id>`.
    KeepImage { track_id: String, seq: u64 },
    /// Deliver a binary media frame to the client, best effort (output audio).
    SendMedia(Vec<u8>),
    /// Verify a relayed backend decision and apply it to the action store
    /// (`action.decide`). Its outcome returns as [`Event::ActionStatus`] or `runtime.error`.
    Decide { token: String },
    /// Hand the newest control input to the world model (latest wins).
    WorldAction { seq: u64, value: Value },
    /// Start world episode `episode`; frames of older episodes are no longer sent.
    WorldReset {
        episode: u64,
        prompt: Option<String>,
        seed: Option<u64>,
    },
    /// Pause or resume the world stream.
    WorldPause { paused: bool },
}
