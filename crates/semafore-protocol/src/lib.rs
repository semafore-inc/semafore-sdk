//! Wire types for the Semafore Runtime protocol.
//!
//! These serde types are the source of truth for the runtime wire contract drafted in
//! Plan 29 D2 (`docs/plan/29-agent-runtime-contract.md`). The JSON Schemas committed under
//! `protocol/v1/` are generated from them (see [`schemas`]) and checked for drift in CI.
//!
//! One JSON frame carries one object. `runtime.hello` is sent before the runtime envelope
//! exists; every later frame carries the identity supplied by `runtime.welcome`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

mod app_event;
pub mod binary;
mod negotiate;
pub use app_event::{
    AppEvent, FEATURE_APP_EVENTS, MAX_APP_EVENT_BYTES, MAX_APP_EVENT_TOPIC_BYTES, valid_app_event,
};
mod world;

pub use negotiate::{Supported, negotiate};
pub use world::{
    FEATURE_WORLD_STREAM, WorldAction, WorldCapabilities, WorldCodec, WorldControl,
    WorldOutputFormat, WorldState, WorldStatus,
};

/// Protocol version spoken by this crate.
pub const PROTOCOL_VERSION: &str = "1.0";

/// Optional feature: the client reports playout with `playback.ack`, and interrupted output
/// is trimmed to the played prefix. Without it, playout is reported as unknown.
pub const FEATURE_PLAYBACK_ACK: &str = "playback.ack";

/// Optional feature: the client streams microphone audio on binary frames after `track.open`.
/// The runtime detects speech, reports `input.speech`, interrupts output on barge-in and turns
/// each transcribed utterance into a user turn.
pub const FEATURE_AUDIO_INPUT: &str = "audio.input";

/// Optional feature: the runtime speaks its replies. Each `output.delta` chunk is followed by
/// that chunk's synthesized audio on binary frames (see [`binary::OutputAudioFrame`]), in the
/// format announced as `audio_output` in `runtime.welcome`. With `playback.ack`, the client
/// acknowledges a chunk once its audio finished playing.
pub const FEATURE_AUDIO_OUTPUT: &str = "audio.output";

/// Optional feature: Opus audio. The client may open input tracks with codec `opus` (one Opus
/// packet per binary frame, at a rate in [`OPUS_SAMPLE_RATES`]), and spoken output is sent as
/// Opus packets instead of PCM.
pub const FEATURE_AUDIO_OPUS: &str = "audio.opus";

/// Optional feature: the client streams camera stills (JPEG, PNG or WebP) on binary frames
/// after a `track.open` with an image codec (see [`binary::ImageFrame`]). Each accepted still
/// is recorded as `obs.<track_id>`; the runtime keeps its bytes for agent code and for vision
/// models. Image frames may be up to `max_image_bytes`, larger than control frames.
pub const FEATURE_VIDEO_INPUT: &str = "video.input";
/// Behind the Semafore gateway the session survives transport loss for a grace period and
/// a reattached client resumes with `runtime.replay` (ADR-077).
pub const FEATURE_RESIDENT_REATTACH: &str = "resident.reattach";

/// Optional feature: durable actions (Plan 29 D4). The runtime announces each action the
/// model proposes with `action.proposed` and every change of its state with `action.status`.
/// An action that needs confirmation runs only after the client relays a decision signed by
/// the customer backend with `action.decide`; the transport grant authorizes no effect.
pub const FEATURE_ACTION_PROPOSAL: &str = "action.proposal";

/// Sample rates an Opus track may declare.
pub const OPUS_SAMPLE_RATES: [u32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];

/// Client handshake, sent over an admitted transport before any runtime envelope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HelloFrame {
    /// Protocol version of the frame format itself.
    pub v: String,
    #[serde(flatten)]
    pub body: HelloMessage,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", content = "payload")]
pub enum HelloMessage {
    #[serde(rename = "runtime.hello")]
    RuntimeHello(RuntimeHello),
}

/// Versions and features the client can speak.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeHello {
    /// Supported protocol versions, for example `["1.0"]`.
    pub versions: Vec<String>,
    /// Features the client cannot work without. Any unsupported one refuses the session.
    #[serde(default)]
    pub required: Vec<String>,
    /// Features the client can use when available.
    #[serde(default)]
    pub optional: Vec<String>,
    /// Media profiles the client offers, such as `text.control` or `audio.input`.
    #[serde(default)]
    pub media_profiles: Vec<String>,
}

/// Frame sent from a client to the runtime after `runtime.welcome`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClientFrame {
    pub v: String,
    pub session_id: String,
    /// Fences writes from older transport attachments.
    pub attachment_epoch: u64,
    /// Command window the `command_id` belongs to. Required with `command_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_window: Option<String>,
    /// Stable ID for a retryable command. A repeat with the same body returns the original outcome.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_id: Option<String>,
    #[serde(flatten)]
    pub body: ClientMessage,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", content = "payload")]
pub enum ClientMessage {
    #[serde(rename = "observation.submit")]
    ObservationSubmit(ObservationSubmit),
    #[serde(rename = "interaction.interrupt")]
    InteractionInterrupt(InteractionInterrupt),
    #[serde(rename = "task.cancel")]
    TaskCancel(TaskCancel),
    #[serde(rename = "runtime.replay")]
    RuntimeReplay(RuntimeReplay),
    #[serde(rename = "playback.ack")]
    PlaybackAck(PlaybackAck),
    #[serde(rename = "track.open")]
    TrackOpen(TrackOpen),
    #[serde(rename = "track.close")]
    TrackClose(TrackClose),
    #[serde(rename = "action.decide")]
    ActionDecide(ActionDecide),
    #[serde(rename = "world.action")]
    WorldAction(WorldAction),
    #[serde(rename = "world.control")]
    WorldControl(WorldControl),
}

/// Relays a decision the customer backend signed for a proposed action (see
/// `semafore_actions::decision` for the token format). The client cannot make or change one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActionDecide {
    pub token: String,
}

/// Opens an input media track. Its frames then arrive as binary frames tagged `binary_id`
/// (see [`binary`]), with a sequence number starting at 1.
///
/// An audio codec opens an audio track (`audio.input`) and needs `sample_rate` and `channels`.
/// An image codec opens a camera track (`video.input`); `sample_rate` and `channels` are then
/// omitted or zero.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrackOpen {
    pub track_id: String,
    pub binary_id: u16,
    pub codec: TrackCodec,
    #[serde(default)]
    pub sample_rate: u32,
    #[serde(default)]
    pub channels: u16,
}

/// Codec of an input track: audio or still images.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum TrackCodec {
    Audio(AudioCodec),
    Image(ImageCodec),
}

impl From<AudioCodec> for TrackCodec {
    fn from(codec: AudioCodec) -> Self {
        Self::Audio(codec)
    }
}

impl From<ImageCodec> for TrackCodec {
    fn from(codec: ImageCodec) -> Self {
        Self::Image(codec)
    }
}

/// Still image formats a camera track may carry, one complete image per binary frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImageCodec {
    Jpeg,
    Png,
    Webp,
}

impl ImageCodec {
    /// IANA media type, as used in data URLs.
    pub fn media_type(self) -> &'static str {
        match self {
            Self::Jpeg => "image/jpeg",
            Self::Png => "image/png",
            Self::Webp => "image/webp",
        }
    }

    /// Wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Jpeg => "jpeg",
            Self::Png => "png",
            Self::Webp => "webp",
        }
    }

    /// Whether `bytes` start with this format's signature. The runtime does not decode images;
    /// this only refuses frames that are plainly something else.
    pub fn matches(self, bytes: &[u8]) -> bool {
        match self {
            Self::Jpeg => bytes.starts_with(&[0xFF, 0xD8, 0xFF]),
            Self::Png => bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            Self::Webp => bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AudioCodec {
    /// Interleaved signed 16-bit little-endian PCM.
    PcmS16le,
    /// Opus (RFC 6716), one packet per binary frame. Requires `audio.opus`.
    Opus,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrackClose {
    pub track_id: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationSubmit {
    pub track_id: String,
    /// Monotonic per track and attachment. Gaps are reported with `observation.gap`.
    pub track_seq: u64,
    /// Capture time in the track's ticks.
    pub captured_at: u64,
    pub data: ObservationData,
}

/// Observation payload. S1 carries text and structured (synthetic visual) samples.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObservationData {
    /// User text. Starts a new turn.
    Text { text: String },
    /// Structured sample, such as a synthetic scene description.
    Json { value: serde_json::Value },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InteractionInterrupt {
    /// The output generation the client wants to interrupt.
    pub generation: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TaskCancel {
    pub task_id: String,
}

/// Client attestation that output chunks finished playing (ADR-011 range semantics).
///
/// Ranges are inclusive and must advance the played prefix contiguously: `chunk_start_seq`
/// is one past the last acknowledged chunk and `chunk_end_seq` is at most the last chunk sent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlaybackAck {
    pub output_id: String,
    pub generation: u64,
    pub chunk_start_seq: u64,
    pub chunk_end_seq: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeReplay {
    pub after_server_seq: u64,
}

/// Frame sent from the runtime to a client.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ServerFrame {
    pub v: String,
    pub session_id: String,
    pub attachment_epoch: u64,
    /// Increases for every reliable server event in the logical session.
    pub server_seq: u64,
    /// The `command_id` this event answers, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_to: Option<String>,
    #[serde(flatten)]
    pub body: ServerMessage,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", content = "payload")]
pub enum ServerMessage {
    #[serde(rename = "app.event")]
    AppEvent(AppEvent),
    #[serde(rename = "runtime.welcome")]
    RuntimeWelcome(RuntimeWelcome),
    #[serde(rename = "command.ack")]
    CommandAck(CommandAck),
    #[serde(rename = "observation.gap")]
    ObservationGap(ObservationGap),
    #[serde(rename = "task.status")]
    TaskStatus(TaskStatus),
    #[serde(rename = "output.delta")]
    OutputDelta(OutputDelta),
    #[serde(rename = "output.completed")]
    OutputCompleted(OutputCompleted),
    #[serde(rename = "output.invalidated")]
    OutputInvalidated(OutputInvalidated),
    #[serde(rename = "runtime.snapshot")]
    RuntimeSnapshot(RuntimeSnapshot),
    #[serde(rename = "runtime.error")]
    RuntimeError(RuntimeError),
    #[serde(rename = "input.speech")]
    InputSpeech(InputSpeech),
    #[serde(rename = "action.proposed")]
    ActionProposed(ActionProposed),
    #[serde(rename = "action.status")]
    ActionStatus(ActionStatus),
    #[serde(rename = "world.status")]
    WorldStatus(WorldStatus),
}

impl ServerMessage {
    /// Wire `type` string of this message.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::AppEvent(_) => "app.event",
            Self::RuntimeWelcome(_) => "runtime.welcome",
            Self::CommandAck(_) => "command.ack",
            Self::ObservationGap(_) => "observation.gap",
            Self::TaskStatus(_) => "task.status",
            Self::OutputDelta(_) => "output.delta",
            Self::OutputCompleted(_) => "output.completed",
            Self::OutputInvalidated(_) => "output.invalidated",
            Self::RuntimeSnapshot(_) => "runtime.snapshot",
            Self::RuntimeError(_) => "runtime.error",
            Self::InputSpeech(_) => "input.speech",
            Self::ActionProposed(_) => "action.proposed",
            Self::ActionStatus(_) => "action.status",
            Self::WorldStatus(_) => "world.status",
        }
    }
}

/// Speech detected on an input audio track. Times are microseconds of that track's audio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputSpeech {
    pub track_id: String,
    pub state: SpeechState,
    pub start_us: u64,
    /// End of the last speech frame, on `ended`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_us: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpeechState {
    Started,
    Ended,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeWelcome {
    pub version: String,
    /// Negotiated features: every required one plus the supported optional ones.
    pub features: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    pub limits: Limits,
    pub command_window: CommandWindow,
    /// Format of spoken output, present when `audio.output` was negotiated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_output: Option<AudioOutputFormat>,
    /// The world stream, present when `world.stream` was negotiated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world: Option<Box<WorldOutputFormat>>,
}

/// Format of the runtime's output audio frames.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AudioOutputFormat {
    /// `binary_id` in the header of every output audio frame.
    pub binary_id: u16,
    pub codec: AudioCodec,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Bounds the runtime enforces. Defaults are the Plan 29 D2 prototype CPU limits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Limits {
    pub max_control_frame_bytes: u32,
    pub max_queued_control_frames: u32,
    pub max_queued_control_bytes: u32,
    pub max_pending_visual_samples: u32,
    pub visual_samples_per_second: u32,
    pub visual_max_age_ms: u32,
    pub max_background_tasks: u32,
    /// Input audio tracks open at once (with `audio.input`).
    #[serde(default = "default_audio_tracks")]
    pub max_audio_tracks: u32,
    /// Camera tracks open at once (with `video.input`).
    #[serde(default = "default_image_tracks")]
    pub max_image_tracks: u32,
    /// Largest image frame, header included (with `video.input`). Control frames keep
    /// `max_control_frame_bytes`.
    #[serde(default = "default_image_bytes")]
    pub max_image_bytes: u32,
}

fn default_audio_tracks() -> u32 {
    1
}

fn default_image_tracks() -> u32 {
    1
}

fn default_image_bytes() -> u32 {
    256 * 1024
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_control_frame_bytes: 16 * 1024,
            max_queued_control_frames: 64,
            max_queued_control_bytes: 512 * 1024,
            max_pending_visual_samples: 2,
            visual_samples_per_second: 1,
            visual_max_age_ms: 2_000,
            max_background_tasks: 1,
            max_audio_tracks: default_audio_tracks(),
            max_image_tracks: default_image_tracks(),
            max_image_bytes: default_image_bytes(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CommandWindow {
    pub id: String,
    pub expires_in_ms: u64,
    pub max_commands: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CommandAck {
    pub command_id: String,
    /// True when this repeats the outcome of an earlier identical command.
    pub duplicate: bool,
    /// The original outcome, for example `{"status": "applied"}`.
    pub result: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationGap {
    pub track_id: String,
    pub from_seq: u64,
    pub to_seq: u64,
    pub reason: GapReason,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GapReason {
    /// Sequence numbers never arrived.
    Missing,
    /// The runtime dropped samples under its budget.
    Overload,
    /// The consuming node was removed with samples still queued.
    NodeRemoved,
}

/// Task states from Plan 29 D3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TaskState {
    Queued,
    Running,
    Completed,
    Accepted,
    Obsolete,
    Expired,
    Failed,
    Cancelling,
    Cancelled,
}

impl TaskState {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Accepted | Self::Obsolete | Self::Expired | Self::Failed | Self::Cancelled
        )
    }
}

/// A context key and the version a task read.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct DepRef {
    pub key: String,
    pub version: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TaskStatus {
    pub task_id: String,
    pub name: String,
    pub state: TaskState,
    pub origin_generation: u64,
    pub deps: Vec<DepRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// An action the model proposed, as written to the durable store. The backend recomputes
/// `argument_digest` from `arguments` before signing a decision for it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActionProposed {
    pub proposal_id: String,
    pub action_id: String,
    pub name: String,
    pub schema_version: u32,
    /// Canonical arguments (keys sorted at every level).
    pub arguments: serde_json::Value,
    /// `sha256:<hex>` of the canonical arguments.
    pub argument_digest: String,
    /// `confirm` (waits for a signed decision) or `permit` (authorized by a scoped policy).
    pub policy: String,
    pub generation: u64,
    pub expires_at_ms: u64,
}

/// The state of an action changed. States follow D4: `awaiting_confirmation`, `authorized`,
/// `executing`, `succeeded`, `failed`, `unknown`, `cancelled`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActionStatus {
    pub action_id: String,
    pub proposal_id: String,
    pub state: String,
    /// Why it was cancelled or failed, or why its outcome is unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The executor's safe result, on success.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    /// A revocation arrived after the claim, so the effect may still have happened.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub revoke_requested: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OutputDelta {
    pub output_id: String,
    pub generation: u64,
    pub context_version: u64,
    pub chunk_seq: u64,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OutputCompleted {
    pub output_id: String,
    pub generation: u64,
    pub context_version: u64,
    /// Last chunk covered by this output. Zero when no chunk was sent.
    pub last_chunk_seq: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OutputInvalidated {
    /// The closed generation.
    pub generation: u64,
    /// The generation that replaces it.
    pub next_generation: u64,
    pub reason: InvalidationReason,
    /// Last chunk of the closed output that was sent, if an output was active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_sent_chunk_seq: Option<u64>,
    /// Last chunk the client acknowledged as played, when `playback.ack` was negotiated.
    /// Absent means playout is unknown. The runtime keeps only this prefix in history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_played_chunk_seq: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InvalidationReason {
    UserInterrupt,
    /// A new user turn arrived while the previous output was active.
    Superseded,
    /// The user spoke over live output on an audio track.
    BargeIn,
    /// The client's transport was lost (resident detach); nobody was listening.
    Detached,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeSnapshot {
    pub through_server_seq: u64,
    pub context_version: u64,
    pub output_generation: u64,
    pub tasks: Vec<TaskStatus>,
    /// Latest status of each action this session proposed (with `action.proposal`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<ActionStatus>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeError {
    pub code: ErrorCode,
    pub message: String,
    pub retry: RetryScope,
}

/// Stable error codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    UnsupportedVersion,
    UnsupportedRequiredFeature,
    InvalidFrame,
    FrameTooLarge,
    WrongSession,
    StaleAttachment,
    CommandWindowRequired,
    CommandExpired,
    CommandConflict,
    CommandWindowFull,
    UnknownTask,
    ReplayUnavailable,
    ControlOverflow,
    /// The responsive model failed while producing an output.
    ModelFailed,
    /// A `playback.ack` was not negotiated, skipped chunks, or covered chunks never sent.
    InvalidPlaybackAck,
    /// A `track.open` or binary media frame was refused (feature, codec, format or ID).
    InvalidTrack,
    /// An `action.decide` was not negotiated, or its decision was malformed, unsigned by a
    /// known key, expired, or does not bind to a pending proposal.
    InvalidDecision,
    /// A `world.action` or `world.control` was not negotiated, not supported by the model,
    /// or an action did not increase `action_seq`.
    InvalidWorldCommand,
    Internal,
}

/// Suggested scope for a retry after an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RetryScope {
    SameCommand,
    AfterReattach,
    NewSession,
    ReadStatus,
    None,
}

/// JSON Schemas for every top-level frame, keyed by file name.
pub fn schemas() -> Vec<(&'static str, serde_json::Value)> {
    fn value(schema: schemars::Schema) -> serde_json::Value {
        serde_json::to_value(schema).expect("schema serializes")
    }
    vec![
        (
            "hello.schema.json",
            value(schemars::schema_for!(HelloFrame)),
        ),
        (
            "client.schema.json",
            value(schemars::schema_for!(ClientFrame)),
        ),
        (
            "server.schema.json",
            value(schemars::schema_for!(ServerFrame)),
        ),
    ]
}
