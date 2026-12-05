//! WebSocket transport: `runtime.hello` negotiation, then JSON text frames both ways.
//!
//! Every path except `/health` accepts a WebSocket upgrade, so the runtime works behind the
//! Semafore gateway whatever path the client used. When deployed on Semafore the gateway sends
//! `X-Semaphore-Resident-Session` and `X-Semaphore-Resident-Attachment`; the session ID and
//! attachment epoch come from them. Without them (local `semafore dev`), the runtime makes its
//! own session ID and uses epoch 1.

use crate::audio::MediaPacket;
use crate::driver::{SessionExit, SessionModels, SessionOptions, start_session_with_models};
use crate::hooks::AgentHooks;
use crate::images::ImagePacket;
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{CloseFrame, Message, Utf8Bytes, WebSocket, WebSocketUpgrade};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::get;
use futures_util::{SinkExt, StreamExt};
use semafore_core::protocol::binary;
use semafore_core::protocol::{
    AudioCodec, AudioOutputFormat, ClientFrame, ErrorCode, FEATURE_AUDIO_INPUT, FEATURE_AUDIO_OPUS,
    FEATURE_AUDIO_OUTPUT, FEATURE_PLAYBACK_ACK, FEATURE_VIDEO_INPUT, HelloFrame, HelloMessage,
    OPUS_SAMPLE_RATES, PROTOCOL_VERSION, RetryScope, RuntimeError, ServerFrame, ServerMessage,
    Supported, negotiate,
};
use semafore_core::reducer::{Event, SessionConfig};
use semafore_models::{ChatModel, RealtimeModel, SpeechModel};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

pub const RESIDENT_SESSION_HEADER: &str = "x-semaphore-resident-session";
pub const RESIDENT_EPOCH_HEADER: &str = "x-semaphore-resident-attachment";

/// WebSocket close code for policy violations (RFC 6455).
const CLOSE_POLICY: u16 = 1008;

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
    pub supported: Supported,
    /// Deployed revision, reported in `runtime.welcome`.
    pub revision: Option<String>,
    pub hello_timeout: Duration,
    /// Applied to every session; `config` fields set by the transport are overwritten.
    pub options: SessionOptions,
}

impl Runtime {
    pub fn new(model: Arc<dyn ChatModel>, hooks: Arc<dyn AgentHooks>) -> Self {
        let options = SessionOptions::new(SessionConfig::new(""));
        Self {
            model,
            hooks,
            speech: None,
            realtime: None,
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
                    ])
                    .collect(),
            },
            revision: None,
            hello_timeout: Duration::from_secs(5),
            options,
        }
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
    fn audio_output(&self, features: &[String]) -> Option<AudioOutputFormat> {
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
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .fallback(upgrade)
        .with_state(runtime)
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

async fn upgrade(
    State(rt): State<Arc<Runtime>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    let session_id = headers
        .get(RESIDENT_SESSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|s| valid_session_id(s))
        .map_or_else(new_session_id, str::to_owned);
    let epoch = headers
        .get(RESIDENT_EPOCH_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|e| *e >= 1)
        .unwrap_or(1);
    // Allow somewhat more than the advertised limits so an oversized frame gets a typed error
    // instead of a protocol-level close.
    let limits = &rt.options.config.limits;
    let largest = (limits.max_control_frame_bytes as usize * 4)
        .max(limits.max_image_bytes as usize + limits.max_image_bytes as usize / 4);
    ws.max_message_size(largest)
        .max_frame_size(largest)
        .on_upgrade(move |socket| run_socket(rt, socket, session_id, epoch))
}

fn valid_session_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn new_session_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("sess_{:x}{:04x}", nanos & 0xffff_ffff_ffff, n & 0xffff)
}

async fn run_socket(rt: Arc<Runtime>, socket: WebSocket, session_id: String, epoch: u64) {
    let (mut sink, mut stream) = socket.split();
    let refuse = |err: RuntimeError| {
        let frame = ServerFrame {
            v: PROTOCOL_VERSION.to_owned(),
            session_id: session_id.clone(),
            attachment_epoch: epoch,
            server_seq: 1,
            reply_to: None,
            body: ServerMessage::RuntimeError(err),
        };
        serde_json::to_string(&frame).unwrap_or_default()
    };

    let first = tokio::time::timeout(rt.hello_timeout, stream.next()).await;
    let hello = match first {
        Ok(Some(Ok(Message::Text(text)))) => serde_json::from_str::<HelloFrame>(text.as_str()).ok(),
        _ => None,
    };
    let Some(HelloFrame {
        body: HelloMessage::RuntimeHello(hello),
        ..
    }) = hello
    else {
        let msg = refuse(RuntimeError {
            code: ErrorCode::InvalidFrame,
            message: "the first frame must be runtime.hello".into(),
            retry: RetryScope::NewSession,
        });
        let _ = sink.send(Message::Text(msg.into())).await;
        let _ = sink.send(close(CLOSE_POLICY, "hello_required")).await;
        return;
    };
    let negotiated = match negotiate(&hello, &rt.supported) {
        Ok(n) => n,
        Err(err) => {
            let _ = sink.send(Message::Text(refuse(err).into())).await;
            let _ = sink.send(close(CLOSE_POLICY, "negotiation_refused")).await;
            return;
        }
    };

    let mut opts = rt.options.clone();
    opts.config.session_id = session_id.clone();
    opts.config.attachment_epoch = epoch;
    opts.config.version = negotiated.version;
    opts.config.audio_output = rt.audio_output(&negotiated.features);
    opts.config.features = negotiated.features;
    opts.config.revision = rt.revision.clone();
    let limit = opts.config.limits.max_control_frame_bytes as usize;
    let has = |name: &str| opts.config.features.iter().any(|f| f == name);
    let audio = has(FEATURE_AUDIO_INPUT);
    let video = has(FEATURE_VIDEO_INPUT);
    let image_limit = opts.config.limits.max_image_bytes as usize;
    let models = SessionModels {
        chat: rt.model.clone(),
        speech: rt.speech.clone(),
        realtime: rt.realtime.clone(),
    };
    let mut session = start_session_with_models(opts, models, rt.hooks.clone());
    tracing::info!(session_id, epoch, "session attached");

    loop {
        tokio::select! {
            msg = stream.next() => {
                let event = match msg {
                    Some(Ok(Message::Text(text))) if text.len() > limit => Event::Reject {
                        code: ErrorCode::FrameTooLarge,
                        message: format!("control frames are limited to {limit} bytes"),
                    },
                    Some(Ok(Message::Text(text))) => match serde_json::from_str::<ClientFrame>(text.as_str()) {
                        Ok(frame) => Event::Client { frame },
                        Err(e) => Event::Reject {
                            code: ErrorCode::InvalidFrame,
                            message: format!("invalid frame: {e}"),
                        },
                    },
                    Some(Ok(Message::Binary(bytes)))
                        if video && binary::kind(&bytes) == Some(binary::KIND_IMAGE) =>
                    {
                        match image_frame(&bytes, image_limit) {
                            Ok(packet) => {
                                // A full queue drops the still; the next one reports the gap.
                                let _ = session.images.try_send(packet);
                                continue;
                            }
                            Err((code, message)) => Event::Reject { code, message },
                        }
                    }
                    Some(Ok(Message::Binary(bytes))) if audio => {
                        match media_frame(&bytes, limit) {
                            Ok(packet) => {
                                // A full queue drops the frame; the track reports the gap.
                                let _ = session.media.try_send(packet);
                                continue;
                            }
                            Err((code, message)) => Event::Reject { code, message },
                        }
                    }
                    Some(Ok(Message::Binary(_))) => Event::Reject {
                        code: ErrorCode::InvalidFrame,
                        message: "binary frames need the audio.input or video.input feature".into(),
                    },
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
                    Some(Ok(Message::Close(_)) | Err(_)) | None => break,
                };
                if session.events.send(event).await.is_err() {
                    break;
                }
            }
            frame = session.frames.recv() => {
                let Some(frame) = frame else { break };
                let Ok(text) = serde_json::to_string(&frame) else { continue };
                if sink.send(Message::Text(text.into())).await.is_err() {
                    break;
                }
            }
            Some(audio) = session.media_out.recv() => {
                if sink.send(Message::Binary(audio.into())).await.is_err() {
                    break;
                }
            }
        }
    }
    session.close();
    let exit = (&mut session.task).await.unwrap_or(SessionExit::Closed);
    if exit == SessionExit::ControlOverflow {
        let _ = sink.send(close(CLOSE_POLICY, "control_overflow")).await;
    }
    tracing::info!(session_id, ?exit, "session ended");
}

/// Parses a binary media frame within the frame size limit.
fn media_frame(bytes: &[u8], limit: usize) -> Result<MediaPacket, (ErrorCode, String)> {
    if bytes.len() > limit {
        return Err((
            ErrorCode::FrameTooLarge,
            format!("binary frames are limited to {limit} bytes"),
        ));
    }
    let frame = binary::decode(bytes)
        .map_err(|e| (ErrorCode::InvalidTrack, format!("binary frame: {e}")))?;
    Ok(MediaPacket {
        binary_id: frame.binary_id,
        seq: frame.seq,
        payload: frame.payload.to_vec(),
    })
}

/// Parses a camera still within the image size limit.
fn image_frame(bytes: &[u8], limit: usize) -> Result<ImagePacket, (ErrorCode, String)> {
    if bytes.len() > limit {
        return Err((
            ErrorCode::FrameTooLarge,
            format!("image frames are limited to {limit} bytes"),
        ));
    }
    let frame = binary::decode_image(bytes)
        .map_err(|e| (ErrorCode::InvalidTrack, format!("image frame: {e}")))?;
    Ok(ImagePacket {
        binary_id: frame.binary_id,
        seq: frame.seq,
        captured_at_ms: frame.captured_at_ms,
        payload: frame.payload.to_vec(),
    })
}

fn close(code: u16, reason: &'static str) -> Message {
    Message::Close(Some(CloseFrame {
        code,
        reason: Utf8Bytes::from_static(reason),
    }))
}
