//! WebSocket transport: `runtime.hello` negotiation, then JSON text frames both ways.
//!
//! Every path except `/health` accepts a WebSocket upgrade, so the runtime works behind the
//! Semafore gateway whatever path the client used. When deployed on Semafore the gateway sends
//! `X-Semaphore-Resident-Session` and `X-Semaphore-Resident-Attachment`; the session ID and
//! attachment epoch come from them. Without them (local `semafore dev`), the runtime makes its
//! own session ID and uses epoch 1.

use crate::driver::SessionOptions;
use crate::hooks::AgentHooks;
use crate::link::{Inbound, LinkRx, LinkTx, run_link};
use crate::resident::{RESIDENT_CONTROL_PATH, RESIDENT_GRACE, ResidentCommand, Residents};
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{CloseFrame, Message, Utf8Bytes, WebSocket, WebSocketUpgrade};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::{get, post};
use futures_util::stream::{SplitSink, SplitStream};
use futures_util::{SinkExt, StreamExt};
use semafore_core::protocol::{
    AudioCodec, AudioOutputFormat, FEATURE_ACTION_PROPOSAL, FEATURE_AUDIO_INPUT,
    FEATURE_AUDIO_OPUS, FEATURE_AUDIO_OUTPUT, FEATURE_PLAYBACK_ACK, FEATURE_RESIDENT_REATTACH,
    FEATURE_VIDEO_INPUT, FEATURE_WORLD_STREAM, OPUS_SAMPLE_RATES, PROTOCOL_VERSION, Supported,
    WorldOutputFormat,
};
use semafore_core::reducer::SessionConfig;
use semafore_models::world::WorldModel;
use semafore_models::{ChatModel, RealtimeModel, SpeechModel};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

pub const RESIDENT_SESSION_HEADER: &str = "x-semaphore-resident-session";
pub const RESIDENT_EPOCH_HEADER: &str = "x-semaphore-resident-attachment";

/// `binary_id` of the runtime's output audio frames.
pub const OUTPUT_AUDIO_BINARY_ID: u16 = 1;

/// Everything needed to run sessions for one agent.
pub struct Runtime {
    pub model: Arc<dyn ChatModel>,
    pub hooks: Arc<dyn AgentHooks>,
    /// Speaks replies when a client negotiates `audio.output`. Set with [`Runtime::with_speech`].
    pub speech: Option<Arc<dyn SpeechModel>>,
    /// Answers every turn when set (realtime duplex). Set with [`Runtime::with_realtime`].
    pub realtime: Option<Arc<dyn RealtimeModel>>,
    /// Streams frames when a client negotiates `world.stream`. Set with [`Runtime::with_world`].
    pub world: Option<Arc<dyn WorldModel>>,
    pub supported: Supported,
    /// Deployed revision, reported in `runtime.welcome`.
    pub revision: Option<String>,
    pub hello_timeout: Duration,
    /// Applied to every session; `config` fields set by the transport are overwritten.
    pub options: SessionOptions,
    pub(crate) residents: Arc<Residents>,
    /// The WebRTC transport, when configured ([`Runtime::with_webrtc`]).
    #[cfg(feature = "webrtc")]
    pub(crate) webrtc: Option<crate::webrtc::WebRtc>,
}

impl Runtime {
    pub fn new(model: Arc<dyn ChatModel>, hooks: Arc<dyn AgentHooks>) -> Self {
        let options = SessionOptions::new(SessionConfig::new(""));
        Self {
            model,
            hooks,
            speech: None,
            realtime: None,
            world: None,
            supported: Supported {
                versions: vec![PROTOCOL_VERSION.to_owned()],
                features: options
                    .config
                    .features
                    .iter()
                    .cloned()
                    .chain([
                        FEATURE_PLAYBACK_ACK.to_owned(),
                        FEATURE_AUDIO_INPUT.to_owned(),
                        FEATURE_AUDIO_OPUS.to_owned(),
                        FEATURE_VIDEO_INPUT.to_owned(),
                        FEATURE_RESIDENT_REATTACH.to_owned(),
                        semafore_core::protocol::FEATURE_APP_EVENTS.to_owned(),
                    ])
                    .collect(),
            },
            revision: None,
            hello_timeout: Duration::from_secs(5),
            options,
            residents: Residents::new(RESIDENT_GRACE),
            #[cfg(feature = "webrtc")]
            webrtc: None,
        }
    }

    /// How long a resident session whose transport was lost is held for reattach
    /// (default [`RESIDENT_GRACE`], 30 s, the gateway's bound).
    pub fn with_resident_grace(mut self, grace: Duration) -> Self {
        self.residents = Residents::new(grace);
        self
    }

    /// Serves WebRTC attachments through `webrtc` on [`crate::webrtc::SIGNAL_PATH`].
    #[cfg(feature = "webrtc")]
    pub fn with_webrtc(mut self, webrtc: crate::webrtc::WebRtc) -> Self {
        self.webrtc = Some(webrtc);
        self
    }

    /// Speaks replies with `speech` and offers `audio.output`.
    pub fn with_speech(mut self, speech: Arc<dyn SpeechModel>) -> Self {
        self.speech = Some(speech);
        self.offer_audio_output()
    }

    /// Answers turns with a realtime duplex model (it hears utterances and speaks the reply) and
    /// offers `audio.output`. Typed turns still work; the chat and speech models are not used.
    pub fn with_realtime(mut self, realtime: Arc<dyn RealtimeModel>) -> Self {
        self.realtime = Some(realtime);
        self.offer_audio_output()
    }

    /// Streams `world` to clients that negotiate `world.stream`, which it offers. Its first
    /// episode starts from `options.world_setup`.
    pub fn with_world(mut self, world: Arc<dyn WorldModel>) -> Self {
        self.world = Some(world);
        if !self
            .supported
            .features
            .iter()
            .any(|f| f == FEATURE_WORLD_STREAM)
        {
            self.supported
                .features
                .push(FEATURE_WORLD_STREAM.to_owned());
        }
        self
    }

    /// The world stream a session announces when it negotiated `world.stream`.
    pub(crate) fn world_output(&self, features: &[String]) -> Option<WorldOutputFormat> {
        let world = self.world.as_ref()?;
        features
            .iter()
            .any(|f| f == FEATURE_WORLD_STREAM)
            .then(|| crate::world::output_format(world.as_ref()))
    }

    /// Lets the agent's declared actions ([`AgentHooks::actions`]) be proposed, confirmed and
    /// executed durably, and offers `action.proposal`.
    pub fn with_actions(mut self, actions: crate::Actions) -> Self {
        self.options.actions = Some(Arc::new(actions));
        if !self
            .supported
            .features
            .iter()
            .any(|f| f == FEATURE_ACTION_PROPOSAL)
        {
            self.supported
                .features
                .push(FEATURE_ACTION_PROPOSAL.to_owned());
        }
        self
    }

    fn offer_audio_output(mut self) -> Self {
        if !self
            .supported
            .features
            .iter()
            .any(|f| f == FEATURE_AUDIO_OUTPUT)
        {
            self.supported
                .features
                .push(FEATURE_AUDIO_OUTPUT.to_owned());
        }
        self
    }

    /// The output format a session announces when it negotiated `audio.output`: Opus when the
    /// client also negotiated `audio.opus` (at the model's rate, or 48 kHz when Opus cannot run
    /// at it), PCM at the model's rate otherwise.
    pub(crate) fn audio_output(&self, features: &[String]) -> Option<AudioOutputFormat> {
        let rate = match (&self.realtime, &self.speech) {
            (Some(rt), _) => rt.format().output_rate,
            (None, Some(speech)) => speech.format().sample_rate,
            (None, None) => return None,
        };
        let has = |name: &str| features.iter().any(|f| f == name);
        if !has(FEATURE_AUDIO_OUTPUT) {
            return None;
        }
        let (codec, sample_rate) = if has(FEATURE_AUDIO_OPUS) {
            let rate = if OPUS_SAMPLE_RATES.contains(&rate) {
                rate
            } else {
                48_000
            };
            (AudioCodec::Opus, rate)
        } else {
            (AudioCodec::PcmS16le, rate)
        };
        Some(AudioOutputFormat {
            binary_id: OUTPUT_AUDIO_BINARY_ID,
            codec,
            sample_rate,
            channels: 1,
        })
    }
}

/// The HTTP router: `/health` and a WebSocket upgrade on every other path.
pub fn router(runtime: Arc<Runtime>) -> Router {
    let router = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route(RESIDENT_CONTROL_PATH, post(resident_control));
    #[cfg(feature = "webrtc")]
    let router = if runtime.webrtc.is_some() {
        router.route(crate::webrtc::SIGNAL_PATH, get(crate::webrtc::signal))
    } else {
        router
    };
    router.fallback(upgrade).with_state(runtime)
}

/// Serves until `shutdown` fires.
pub async fn serve(
    listener: TcpListener,
    runtime: Arc<Runtime>,
    shutdown: CancellationToken,
) -> std::io::Result<()> {
    axum::serve(listener, router(runtime))
        .with_graceful_shutdown(async move { shutdown.cancelled().await })
        .await
}

/// `POST /_semaphore/resident/v1`: applies a lifecycle command and echoes it (ADR-077).
/// Reachable only through worker ingress on Semafore; a local runtime binds loopback.
async fn resident_control(State(rt): State<Arc<Runtime>>, body: axum::body::Bytes) -> Response {
    use axum::response::IntoResponse;
    if body.len() > 1024 {
        return (
            axum::http::StatusCode::PAYLOAD_TOO_LARGE,
            "command too large",
        )
            .into_response();
    }
    let Ok(cmd) = serde_json::from_slice::<ResidentCommand>(&body) else {
        return (axum::http::StatusCode::BAD_REQUEST, "invalid command").into_response();
    };
    match rt.residents.control(&cmd).await {
        Ok(()) => {
            tracing::info!(session_id = %cmd.session_id, epoch = cmd.attachment_epoch, action = %cmd.action, "resident command applied");
            axum::Json(cmd).into_response()
        }
        Err((status, reason)) => {
            tracing::info!(session_id = %cmd.session_id, action = %cmd.action, reason, "resident command refused");
            (status, reason).into_response()
        }
    }
}

async fn upgrade(
    State(rt): State<Arc<Runtime>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    let named = headers
        .get(RESIDENT_SESSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|s| valid_session_id(s));
    let given_epoch = headers
        .get(RESIDENT_EPOCH_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|e| *e >= 1);
    // Both headers name a gateway attachment, which may be a resident session.
    let resident = named.is_some() && given_epoch.is_some();
    let session_id = named.map_or_else(new_session_id, str::to_owned);
    let epoch = given_epoch.unwrap_or(1);
    // Allow somewhat more than the advertised limits so an oversized frame gets a typed error
    // instead of a protocol-level close.
    let limits = &rt.options.config.limits;
    let largest = (limits.max_control_frame_bytes as usize * 4)
        .max(limits.max_image_bytes as usize + limits.max_image_bytes as usize / 4);
    ws.max_message_size(largest)
        .max_frame_size(largest)
        .on_upgrade(move |socket| run_socket(rt, socket, session_id, epoch, resident))
}

pub(crate) fn valid_session_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub(crate) fn new_session_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("sess_{:x}{:04x}", nanos & 0xffff_ffff_ffff, n & 0xffff)
}

async fn run_socket(
    rt: Arc<Runtime>,
    socket: WebSocket,
    session_id: String,
    epoch: u64,
    resident: bool,
) {
    let (sink, stream) = socket.split();
    let (mut rx, mut tx) = (WsRx(stream), WsTx(sink));
    let timeout = rt.hello_timeout;
    run_link(&rt, &mut rx, &mut tx, session_id, epoch, resident, timeout).await;
}

struct WsRx(SplitStream<WebSocket>);
struct WsTx(SplitSink<WebSocket, Message>);

impl LinkRx for WsRx {
    async fn recv(&mut self) -> Inbound {
        match self.0.next().await {
            Some(Ok(Message::Text(text))) => Inbound::Text(text.as_str().to_owned()),
            Some(Ok(Message::Binary(bytes))) => Inbound::Binary(bytes.to_vec()),
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => Inbound::Skip,
            Some(Ok(Message::Close(_)) | Err(_)) | None => Inbound::Closed,
        }
    }
}

impl LinkTx for WsTx {
    async fn send_text(&mut self, text: String) -> bool {
        self.0.send(Message::Text(text.into())).await.is_ok()
    }

    async fn send_audio(&mut self, frame: Vec<u8>) -> bool {
        self.0.send(Message::Binary(frame.into())).await.is_ok()
    }

    async fn send_binary(&mut self, frame: Vec<u8>) -> bool {
        self.0.send(Message::Binary(frame.into())).await.is_ok()
    }

    async fn close(&mut self, code: u16, reason: &'static str) {
        let _ = self.0.send(close(code, reason)).await;
    }
}

fn close(code: u16, reason: &'static str) -> Message {
    Message::Close(Some(CloseFrame {
        code,
        reason: Utf8Bytes::from_static(reason),
    }))
}
