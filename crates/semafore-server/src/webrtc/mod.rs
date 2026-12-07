//! WebRTC transport (feature `webrtc`), the platform's app-owned WebRTC contract:
//!
//! - **Signaling** is a WebSocket on [`SIGNAL_PATH`]. The client sends
//!   `{"type":"offer","sdp":...}`; the runtime answers `{"type":"answer","sdp":...}` (or
//!   `{"type":"error","message":...}` and closes). The attachment lasts as long as this socket:
//!   when it closes the transport is lost, and a resident session parks for reattach exactly as
//!   on WebSocket (ADR-078). Resident headers go on the signaling upgrade.
//! - **ICE lite** on the one UDP port the platform assigns (`SEMA_WEBRTC_ICE_UDP_PORT`),
//!   advertising only `SEMA_WEBRTC_ADVERTISED_ADDRESS`:`SEMA_WEBRTC_ADVERTISED_PORT`.
//! - **The `control` data channel** (opened by the client, reliable and ordered) carries the
//!   runtime protocol unchanged: `runtime.hello` first, then the same text and binary frames as
//!   on WebSocket.
//! - **Audio** (optional): when the offer has an audio section, microphone Opus arrives as RTP
//!   and is delivered to the client's open Opus audio track (`track.open`, codec `opus`), and
//!   spoken output is sent as Opus RTP, paced in real time, instead of binary frames. Output
//!   audio of an invalidated generation that is still queued is dropped.

mod hub;

pub use hub::CONTROL_CHANNEL;

use crate::audio::MediaPacket;
use crate::link::{Inbound, LinkRx, LinkTx, run_link};
use crate::ws::{RESIDENT_EPOCH_HEADER, RESIDENT_SESSION_HEADER, Runtime, valid_session_id};
use axum::extract::State;
use axum::extract::ws::{CloseFrame, Message, Utf8Bytes, WebSocket, WebSocketUpgrade};
use axum::http::HeaderMap;
use axum::response::Response;
use futures_util::stream::{SplitSink, SplitStream};
use futures_util::{SinkExt, StreamExt};
use hub::{Command, Opened, PeerEvent};
use semafore_core::protocol::{AudioCodec, ClientFrame, ClientMessage, TrackCodec, binary};
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::UdpSocket;
use tokio::sync::{mpsc, oneshot};

/// Path of the signaling WebSocket.
pub const SIGNAL_PATH: &str = "/signal";
/// Time from the answer to `runtime.hello` on the control channel (ICE, DTLS and SCTP first).
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Where WebRTC listens and what it advertises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WebRtcConfig {
    /// Local UDP address for ICE.
    pub bind: SocketAddr,
    /// The only candidate offered to clients (the platform's forwarder, or the local address).
    pub advertised: SocketAddr,
}

impl WebRtcConfig {
    /// From `SEMA_WEBRTC_ICE_UDP_PORT` (required), `SEMA_WEBRTC_ADVERTISED_ADDRESS` (default
    /// 127.0.0.1) and `SEMA_WEBRTC_ADVERTISED_PORT` (default the ICE port). `Ok(None)` when
    /// WebRTC is not configured.
    pub fn from_env() -> Result<Option<Self>, String> {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        let Some(port) = var("SEMA_WEBRTC_ICE_UDP_PORT") else {
            return Ok(None);
        };
        let port: u16 = port
            .parse()
            .map_err(|e| format!("SEMA_WEBRTC_ICE_UDP_PORT={port}: {e}"))?;
        let address: IpAddr = match var("SEMA_WEBRTC_ADVERTISED_ADDRESS") {
            Some(a) => a
                .parse()
                .map_err(|e| format!("SEMA_WEBRTC_ADVERTISED_ADDRESS={a}: {e}"))?,
            None => IpAddr::V4(Ipv4Addr::LOCALHOST),
        };
        let advertised_port: u16 = match var("SEMA_WEBRTC_ADVERTISED_PORT") {
            Some(p) => p
                .parse()
                .map_err(|e| format!("SEMA_WEBRTC_ADVERTISED_PORT={p}: {e}"))?,
            None => port,
        };
        let bind_ip = if address.is_loopback() {
            address
        } else {
            IpAddr::V4(Ipv4Addr::UNSPECIFIED)
        };
        Ok(Some(Self {
            bind: SocketAddr::new(bind_ip, port),
            advertised: SocketAddr::new(address, advertised_port),
        }))
    }
}

/// A running WebRTC hub. Cloning shares it.
#[derive(Clone)]
pub struct WebRtc {
    commands: mpsc::Sender<Command>,
    local: SocketAddr,
}

impl WebRtc {
    /// Binds the ICE socket and starts the hub. With port 0 in `bind`, the advertised port 0 is
    /// replaced by the bound one (tests and local runs).
    pub async fn bind(mut config: WebRtcConfig) -> std::io::Result<Self> {
        let socket = UdpSocket::bind(config.bind).await?;
        let local = socket.local_addr()?;
        if config.advertised.port() == 0 {
            config.advertised.set_port(local.port());
        }
        let (commands, rx) = mpsc::channel(1024);
        tokio::spawn(hub::run(socket, config.advertised, rx));
        Ok(Self { commands, local })
    }

    /// The bound ICE address.
    pub fn local_addr(&self) -> SocketAddr {
        self.local
    }

    async fn open(&self, offer: String) -> Result<Opened, String> {
        let (reply, answer) = oneshot::channel();
        self.commands
            .send(Command::Open { offer, reply })
            .await
            .map_err(|_| "webrtc is stopped".to_owned())?;
        answer.await.map_err(|_| "webrtc is stopped".to_owned())?
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Signal {
    Offer { sdp: String },
    Answer { sdp: String },
    Error { message: String },
}

/// `GET /signal`: one offer per WebSocket; the attachment lasts as long as the socket.
pub(crate) async fn signal(
    State(rt): State<Arc<Runtime>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    let named = headers
        .get(RESIDENT_SESSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|s| valid_session_id(s))
        .map(str::to_owned);
    let epoch = headers
        .get(RESIDENT_EPOCH_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|e| *e >= 1);
    ws.max_message_size(256 * 1024)
        .on_upgrade(move |socket| run_signal(rt, socket, named, epoch))
}

async fn run_signal(
    rt: Arc<Runtime>,
    socket: WebSocket,
    named: Option<String>,
    epoch: Option<u64>,
) {
    let Some(webrtc) = rt.webrtc.clone() else {
        return;
    };
    let (mut sink, mut stream) = socket.split();
    let offer = match tokio::time::timeout(rt.hello_timeout, stream.next()).await {
        Ok(Some(Ok(Message::Text(text)))) => serde_json::from_str::<Signal>(text.as_str()).ok(),
        _ => None,
    };
    let Some(Signal::Offer { sdp }) = offer else {
        refuse(&mut sink, "the first message must be an offer").await;
        return;
    };
    let opened = match webrtc.open(sdp).await {
        Ok(o) => o,
        Err(message) => {
            refuse(&mut sink, &message).await;
            return;
        }
    };
    let answer = Signal::Answer {
        sdp: opened.answer.clone(),
    };
    let Ok(answer) = serde_json::to_string(&answer) else {
        return;
    };
    if sink.send(Message::Text(answer.into())).await.is_err() {
        let _ = webrtc
            .commands
            .send(Command::Close { peer: opened.peer })
            .await;
        return;
    }
    let resident = named.is_some() && epoch.is_some();
    let session_id = named.unwrap_or_else(crate::ws::new_session_id);
    let epoch = epoch.unwrap_or(1);
    tracing::info!(
        session_id,
        peer = opened.peer,
        rtp_audio = opened.rtp_audio,
        "webrtc peer answered"
    );
    let mut rx = PeerRx {
        events: opened.events,
        signal: stream,
        mic: None,
    };
    let mut tx = PeerTx {
        commands: webrtc.commands.clone(),
        peer: opened.peer,
        rtp_audio: opened.rtp_audio,
        sink,
    };
    run_link(
        &rt,
        &mut rx,
        &mut tx,
        session_id,
        epoch,
        resident,
        CONNECT_TIMEOUT.max(rt.hello_timeout),
    )
    .await;
    // However the attachment ended, the peer goes with it.
    let _ = tx.commands.send(Command::Close { peer: tx.peer }).await;
}

async fn refuse(sink: &mut SplitSink<WebSocket, Message>, message: &str) {
    let error = Signal::Error {
        message: message.to_owned(),
    };
    if let Ok(text) = serde_json::to_string(&error) {
        let _ = sink.send(Message::Text(text.into())).await;
    }
    let _ = sink.send(close(1008, "offer_refused")).await;
}

fn close(code: u16, reason: &'static str) -> Message {
    Message::Close(Some(CloseFrame {
        code,
        reason: Utf8Bytes::from_static(reason),
    }))
}

/// The client's open Opus audio track that RTP audio feeds.
struct Mic {
    track_id: String,
    binary_id: u16,
    /// RTP sequence number that maps to track sequence 1.
    first: Option<u64>,
}

struct PeerRx {
    events: mpsc::Receiver<PeerEvent>,
    signal: SplitStream<WebSocket>,
    mic: Option<Mic>,
}

impl PeerRx {
    fn audio(&mut self, seq: u64, payload: Vec<u8>) -> Inbound {
        let Some(mic) = &mut self.mic else {
            return Inbound::Skip;
        };
        let first = *mic.first.get_or_insert(seq);
        // Packets reordered before the first one are late: drop them.
        let Some(Ok(seq)) = seq.checked_sub(first).map(|d| u32::try_from(d + 1)) else {
            return Inbound::Skip;
        };
        Inbound::Audio(MediaPacket {
            binary_id: mic.binary_id,
            seq,
            payload,
        })
    }
}

impl LinkRx for PeerRx {
    async fn recv(&mut self) -> Inbound {
        tokio::select! {
            event = self.events.recv() => match event {
                Some(PeerEvent::Text(text)) => Inbound::Text(text),
                Some(PeerEvent::Binary(bytes)) => Inbound::Binary(bytes),
                Some(PeerEvent::Audio { seq, payload }) => self.audio(seq, payload),
                None => Inbound::Closed,
            },
            msg = self.signal.next() => match msg {
                Some(Ok(Message::Close(_)) | Err(_)) | None => Inbound::Closed,
                // Nothing else is expected after the offer; trickle candidates are not needed
                // with ICE lite and one advertised candidate.
                Some(Ok(_)) => Inbound::Skip,
            },
        }
    }

    fn observe(&mut self, frame: &ClientFrame) {
        match &frame.body {
            ClientMessage::TrackOpen(open) if open.codec == TrackCodec::Audio(AudioCodec::Opus) => {
                self.mic = Some(Mic {
                    track_id: open.track_id.clone(),
                    binary_id: open.binary_id,
                    first: None,
                });
            }
            ClientMessage::TrackClose(close)
                if self
                    .mic
                    .as_ref()
                    .is_some_and(|m| m.track_id == close.track_id) =>
            {
                self.mic = None;
            }
            _ => {}
        }
    }
}

struct PeerTx {
    commands: mpsc::Sender<Command>,
    peer: u64,
    rtp_audio: bool,
    sink: SplitSink<WebSocket, Message>,
}

impl LinkTx for PeerTx {
    async fn send_text(&mut self, text: String) -> bool {
        // Queued output audio of an invalidated generation must not be played.
        if self.rtp_audio
            && text.contains("\"output.invalidated\"")
            && let Some(generation) = invalidated_generation(&text)
        {
            let _ = self
                .commands
                .send(Command::Flush {
                    peer: self.peer,
                    generation,
                })
                .await;
        }
        let cmd = Command::Data {
            peer: self.peer,
            binary: false,
            data: text.into_bytes(),
        };
        self.commands.send(cmd).await.is_ok()
    }

    async fn send_audio(&mut self, frame: Vec<u8>) -> bool {
        let cmd = if self.rtp_audio {
            let Ok(out) = binary::decode_output(&frame) else {
                return true;
            };
            // Empty end-of-chunk markers have no sound.
            if out.payload.is_empty() {
                return true;
            }
            Command::Audio {
                peer: self.peer,
                generation: out.generation,
                opus: out.payload.to_vec(),
            }
        } else {
            Command::Data {
                peer: self.peer,
                binary: true,
                data: frame,
            }
        };
        self.commands.send(cmd).await.is_ok()
    }

    async fn send_binary(&mut self, frame: Vec<u8>) -> bool {
        let cmd = Command::Data {
            peer: self.peer,
            binary: true,
            data: frame,
        };
        self.commands.send(cmd).await.is_ok()
    }

    async fn close(&mut self, code: u16, reason: &'static str) {
        let _ = self.commands.send(Command::Close { peer: self.peer }).await;
        let _ = self.sink.send(close(code, reason)).await;
    }
}

/// The generation an `output.invalidated` frame closes.
fn invalidated_generation(text: &str) -> Option<u64> {
    let v: serde_json::Value = serde_json::from_str(text).ok()?;
    if v.get("type")?.as_str()? != "output.invalidated" {
        return None;
    }
    v.get("payload")?.get("generation")?.as_u64()
}
