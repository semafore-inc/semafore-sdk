//! Model providers for the Semafore Runtime.
//!
//! Every provider implements [`ChatModel`]: it streams [`ModelEvent`]s for one request and stops
//! promptly when its cancellation token fires. Providers declare what they can do through
//! [`Capabilities`], following the capability-first rule of the platform adapters
//! (`adapters/src/semaphore_adapters/model_profile.py`): the runtime never branches on model names.
//!
//! S1 ships an OpenAI-compatible streaming chat provider (it also serves vLLM on Semafore) and a
//! scripted [`FakeModel`] for deterministic tests. S2 adds speech synthesis: the [`SpeechModel`]
//! trait, an OpenAI-compatible provider ([`OpenAiSpeech`]) and [`FakeSpeech`], and realtime duplex
//! models ([`RealtimeModel`]): [`OpenAiRealtime`], [`GeminiLive`] and [`FakeRealtime`].

use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

mod fake;
mod gemini_live;
mod openai;
mod openai_realtime;
pub mod realtime;
mod speech;
mod vllm_omni;
pub mod world;

pub use fake::{FakeModel, FakeStep};
pub use gemini_live::{GEMINI_INPUT_RATE, GEMINI_LIVE_URL, GEMINI_OUTPUT_RATE, GeminiLive};
pub use openai::{OpenAiCompatible, SseParser};
pub use openai_realtime::{OPENAI_REALTIME_RATE, OpenAiRealtime};
pub use realtime::{
    FakeRealtime, FakeReply, RealtimeCapabilities, RealtimeCommand, RealtimeConnection,
    RealtimeEvent, RealtimeFormat, RealtimeModel, RealtimeSetup,
};
pub use speech::{FakeSpeech, OpenAiSpeech, PcmDecoder, SpeechFormat, SpeechModel, SpeechRequest};
pub use vllm_omni::{VLLM_OMNI_INPUT_RATE, VLLM_OMNI_OUTPUT_RATE, VllmOmni};
pub use world::{
    FakeWorld, FrameCodec, WorldAction, WorldCapabilities, WorldConnection, WorldControl,
    WorldEvent, WorldFormat, WorldFrame, WorldModel, WorldSetup,
};

pub type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send + 'static>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// An image attached to a user message, for models with [`Capabilities::vision`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageInput {
    /// IANA media type, such as `image/jpeg`.
    pub media_type: String,
    pub data: std::sync::Arc<[u8]>,
}

impl ImageInput {
    /// A `data:` URL with the image in base64, as OpenAI-compatible APIs accept it.
    pub fn data_url(&self) -> String {
        use base64::Engine as _;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&self.data);
        format!("data:{};base64,{b64}", self.media_type)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    #[serde(default)]
    pub content: String,
    /// Images shown with a user message. Sent only to models with vision; never serialized.
    #[serde(skip)]
    pub images: Vec<ImageInput>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn tool_result(call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id.into()),
        }
    }
}

/// A tool the model may call. `parameters` is a JSON Schema object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub parameters: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON-encoded arguments, exactly as the model produced them.
    pub arguments: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Vec<ToolSpec>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Native attribution only. Never automatically sent in a remote model request body.
    #[serde(default, skip_serializing)]
    pub context: Option<ProviderContext>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderContext {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ModelEvent {
    Text(String),
    ToolCall(ToolCall),
}

/// What a provider can do. The runtime adapts to these, never to model names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capabilities {
    pub streaming: bool,
    pub tool_calls: bool,
    /// Stops generating soon after cancellation (as opposed to only being ignored).
    pub cancel: bool,
    /// Accepts images on user messages ([`ChatMessage::images`]).
    #[serde(default)]
    pub vision: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("model request failed: {0}")]
    Request(String),
    #[error("model returned HTTP {status}: {body}")]
    Status { status: u16, body: String },
    #[error("model stream was malformed: {0}")]
    Protocol(String),
    #[error("model configuration: {0}")]
    Config(String),
}

/// A streaming chat model.
pub trait ChatModel: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn capabilities(&self) -> Capabilities;
    /// Streams events for `request` into `events` until done, failed or `cancel` fires.
    /// Returning early on cancellation is success, not an error.
    fn stream(
        &self,
        request: ChatRequest,
        events: mpsc::Sender<ModelEvent>,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<(), ModelError>>;
}
