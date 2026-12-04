//! WebSocket transport: `runtime.hello` negotiation, then JSON text frames both ways.
//!
//! Every path except `/health` accepts a WebSocket upgrade, so the runtime works behind the
//! Semafore gateway whatever path the client used. When deployed on Semafore the gateway sends
//! `X-Semaphore-Resident-Session` and `X-Semaphore-Resident-Attachment`; the session ID and
//! attachment epoch come from them. Without them (local `semafore dev`), the runtime makes its
//! own session ID and uses epoch 1.

use crate::driver::{SessionExit, SessionOptions, start_session};
use crate::hooks::AgentHooks;
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{CloseFrame, Message, Utf8Bytes, WebSocket, WebSocketUpgrade};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::get;
use futures_util::{SinkExt, StreamExt};
use semafore_core::protocol::{
    ClientFrame, ErrorCode, HelloFrame, HelloMessage, PROTOCOL_VERSION, RetryScope, RuntimeError,
    ServerFrame, ServerMessage, Supported, negotiate,
};
use semafore_core::reducer::{Event, SessionConfig};
use semafore_models::ChatModel;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

pub const RESIDENT_SESSION_HEADER: &str = "x-semaphore-resident-session";
pub const RESIDENT_EPOCH_HEADER: &str = "x-semaphore-resident-attachment";

/// WebSocket close code for policy violations (RFC 6455).
const CLOSE_POLICY: u16 = 1008;

/// Everything needed to run sessions for one agent.
pub struct Runtime {
    pub model: Arc<dyn ChatModel>,
    pub hooks: Arc<dyn AgentHooks>,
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
            supported: Supported {
                versions: vec![PROTOCOL_VERSION.to_owned()],
                features: options.config.features.clone(),
            },
            revision: None,
            hello_timeout: Duration::from_secs(5),
            options,
        }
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
    // Allow somewhat more than the advertised limit so an oversized frame gets a typed error
    // instead of a protocol-level close.
    let limit = rt.options.config.limits.max_control_frame_bytes as usize;
    ws.max_message_size(limit * 4)
        .max_frame_size(limit * 4)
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
    opts.config.features = negotiated.features;
    opts.config.revision = rt.revision.clone();
    let limit = opts.config.limits.max_control_frame_bytes as usize;
    let mut session = start_session(opts, rt.model.clone(), rt.hooks.clone());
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
                    Some(Ok(Message::Binary(_))) => Event::Reject {
                        code: ErrorCode::InvalidFrame,
                        message: "binary frames are not part of the text.control profile".into(),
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
        }
    }
    session.close();
    let exit = (&mut session.task).await.unwrap_or(SessionExit::Closed);
    if exit == SessionExit::ControlOverflow {
        let _ = sink.send(close(CLOSE_POLICY, "control_overflow")).await;
    }
    tracing::info!(session_id, ?exit, "session ended");
}

fn close(code: u16, reason: &'static str) -> Message {
    Message::Close(Some(CloseFrame {
        code,
        reason: Utf8Bytes::from_static(reason),
    }))
}
