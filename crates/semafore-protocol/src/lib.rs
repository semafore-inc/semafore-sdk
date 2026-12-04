//! Wire types for the Semafore Runtime protocol.
//!
//! These serde types are the source of truth for the runtime wire contract drafted in
//! Plan 29 D2 (`docs/plan/29-agent-runtime-contract.md`). The JSON Schemas committed under
//! `protocol/runtime/v1/` are generated from them (see [`schemas`]) and checked for drift in CI.
//!
//! One JSON frame carries one object. `runtime.hello` is sent before the runtime envelope
//! exists; every later frame carries the identity supplied by `runtime.welcome`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

mod negotiate;

pub use negotiate::{Supported, negotiate};

/// Protocol version spoken by this crate.
pub const PROTOCOL_VERSION: &str = "1.0";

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
}

impl ServerMessage {
    /// Wire `type` string of this message.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::RuntimeWelcome(_) => "runtime.welcome",
            Self::CommandAck(_) => "command.ack",
            Self::ObservationGap(_) => "observation.gap",
            Self::TaskStatus(_) => "task.status",
            Self::OutputDelta(_) => "output.delta",
            Self::OutputCompleted(_) => "output.completed",
            Self::OutputInvalidated(_) => "output.invalidated",
            Self::RuntimeSnapshot(_) => "runtime.snapshot",
            Self::RuntimeError(_) => "runtime.error",
        }
    }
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InvalidationReason {
    UserInterrupt,
    /// A new user turn arrived while the previous output was active.
    Superseded,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeSnapshot {
    pub through_server_seq: u64,
    pub context_version: u64,
    pub output_generation: u64,
    pub tasks: Vec<TaskStatus>,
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
