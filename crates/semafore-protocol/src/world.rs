//! World models on the wire (`world.stream`): frames out, control inputs in.
//!
//! A world model generates frames at its own rate. The runtime announces their format as
//! `world` in `runtime.welcome` and sends each one as a binary world frame
//! ([`crate::binary::WorldFrame`]); a frame the transport cannot take at once is dropped, never
//! queued, so frame `seq` gaps show drops. The client steers with `world.action` (latest wins:
//! the model samples the newest action at each tick) and `world.control` (reset, pause,
//! resume); `world.status` reports each change of the stream's state.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Optional feature: the session streams a world model (see the module docs).
pub const FEATURE_WORLD_STREAM: &str = "world.stream";

/// How world frames are encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorldCodec {
    Jpeg,
    Png,
    Webp,
    /// Uncompressed 8-bit RGB, row-major, `width * height * 3` bytes.
    Rgb24,
}

/// What the world model accepts, as it declares it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorldCapabilities {
    /// `world.control` `reset` is accepted.
    pub reset: bool,
    /// The model can pause generation; otherwise `pause` only stops delivery.
    pub pause: bool,
    /// `reset` may carry a text `prompt`.
    pub text_prompt: bool,
    /// JSON Schema of `world.action` `value`, as the model documents it (`{}` if none).
    #[serde(default)]
    pub action_schema: Value,
}

/// The world stream of a session, announced in `runtime.welcome`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorldOutputFormat {
    /// `binary_id` in the header of every world frame.
    pub binary_id: u16,
    pub model: String,
    pub codec: WorldCodec,
    pub width: u32,
    pub height: u32,
    /// Frames per second the model aims for.
    pub fps: u32,
    pub capabilities: WorldCapabilities,
}

/// A control input for the world model. `action_seq` must increase with every action on the
/// session; the frames that reflect it carry it in their header, so the client can measure
/// input-to-frame latency.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorldAction {
    pub action_seq: u64,
    pub value: Value,
}

/// Changes the world stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorldControl {
    /// Starts a new episode. No frame of an older episode is sent after this is accepted.
    Reset {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seed: Option<u64>,
    },
    Pause,
    Resume,
}

/// State of the world stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorldState {
    Running,
    Paused,
    /// The episode failed; a `reset` may start another.
    Failed,
    /// The model is gone for the rest of the session.
    Closed,
}

/// Reports a change of the world stream: an episode started, paused, resumed, failed or the
/// model closed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorldStatus {
    pub episode: u64,
    pub state: WorldState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}
