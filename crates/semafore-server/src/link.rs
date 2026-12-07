//! One attachment's life on any transport: `runtime.hello` negotiation, resident claim, then
//! frames both ways until the transport or the session ends.
//!
//! A transport supplies a [`LinkRx`] (what the client sent) and a [`LinkTx`] (what goes back).
//! WebSocket carries text and binary frames directly; WebRTC carries the same frames on its
//! `control` data channel and may also deliver microphone audio as RTP ([`Inbound::Audio`]).

use crate::audio::MediaPacket;
use crate::driver::{Session, SessionExit, SessionModels, start_session_with_models};
use crate::images::ImagePacket;
use crate::resident::{Claim, Shape};
use crate::ws::Runtime;
use semafore_core::protocol::binary;
use semafore_core::protocol::{
    ClientFrame, ErrorCode, FEATURE_AUDIO_INPUT, FEATURE_VIDEO_INPUT, HelloFrame, HelloMessage,
    PROTOCOL_VERSION, RetryScope, RuntimeError, ServerFrame, ServerMessage, negotiate,
};
use semafore_core::reducer::Event;
use std::future::Future;
use std::time::Duration;

/// Close code for policy violations (RFC 6455; reused as a reason code on WebRTC).
pub(crate) const CLOSE_POLICY: u16 = 1008;
/// Close code for a normal end (RFC 6455).
pub(crate) const CLOSE_NORMAL: u16 = 1000;

/// Something the client sent.
pub(crate) enum Inbound {
    Text(String),
    Binary(Vec<u8>),
    /// Microphone audio that arrived outside the control frames (WebRTC RTP), already mapped to
    /// an open audio track.
    #[cfg(feature = "webrtc")]
    Audio(MediaPacket),
    /// Nothing to act on (keepalives).
    Skip,
    /// The transport is gone.
    Closed,
}

/// The client → runtime half of a transport. `recv` must be cancel-safe.
pub(crate) trait LinkRx: Send {
    fn recv(&mut self) -> impl Future<Output = Inbound> + Send;
    /// Sees every accepted client frame before the session does (WebRTC learns which track its
    /// RTP audio belongs to).
    fn observe(&mut self, _frame: &ClientFrame) {}
}

/// The runtime → client half of a transport. Each send returns `false` once the transport is
/// gone.
pub(crate) trait LinkTx: Send {
    fn send_text(&mut self, text: String) -> impl Future<Output = bool> + Send;
    /// An output audio frame ([`binary::OutputAudioFrame`]).
    fn send_audio(&mut self, frame: Vec<u8>) -> impl Future<Output = bool> + Send;
    /// Any other binary frame for the client (world frames), sent as is.
    fn send_binary(&mut self, frame: Vec<u8>) -> impl Future<Output = bool> + Send;
    fn close(&mut self, code: u16, reason: &'static str) -> impl Future<Output = ()> + Send;
}

/// Runs one attachment: negotiation within `hello_timeout`, then the session.
pub(crate) async fn run_link(
    rt: &Runtime,
    rx: &mut impl LinkRx,
    tx: &mut impl LinkTx,
    session_id: String,
    epoch: u64,
    resident: bool,
    hello_timeout: Duration,
) {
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

    let hello = match tokio::time::timeout(hello_timeout, first_message(rx)).await {
        Ok(Inbound::Text(text)) => serde_json::from_str::<HelloFrame>(&text).ok(),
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
        tx.send_text(msg).await;
        tx.close(CLOSE_POLICY, "hello_required").await;
        return;
    };
    let negotiated = match negotiate(&hello, &rt.supported) {
        Ok(n) => n,
        Err(err) => {
            tx.send_text(refuse(err)).await;
            tx.close(CLOSE_POLICY, "negotiation_refused").await;
            return;
        }
    };

    let claim = if resident {
        rt.residents.claim(&session_id, epoch).await
    } else {
        Claim::Plain
    };
    let (mut session, shape) = match claim {
        Claim::Refused => {
            let msg = refuse(RuntimeError {
                code: ErrorCode::StaleAttachment,
                message: "this attachment is not current".into(),
                retry: RetryScope::AfterReattach,
            });
            tx.send_text(msg).await;
            tx.close(CLOSE_POLICY, "stale_attachment").await;
            return;
        }
        Claim::Resumed(session, shape) => {
            // The session keeps the features it was started with; the reducer fences the
            // older epoch and welcomes this one.
            if session.events.send(Event::Attach { epoch }).await.is_err() {
                rt.residents.release(&session_id, epoch, session, true);
                tx.close(CLOSE_POLICY, "session_ended").await;
                return;
            }
            tracing::info!(session_id, epoch, "session reattached");
            (session, shape)
        }
        Claim::Plain | Claim::Fresh => {
            let (session, shape) = start(
                rt,
                &session_id,
                epoch,
                negotiated.version,
                negotiated.features,
            );
            if resident {
                rt.residents.started(&session_id, &session, shape);
            }
            tracing::info!(session_id, epoch, resident, "session attached");
            (session, shape)
        }
    };

    let over = pump(rx, tx, &mut session, shape).await;
    if resident && !over {
        rt.residents.release(&session_id, epoch, session, false);
        return;
    }
    session.close();
    let exit = (&mut session.task).await.unwrap_or(SessionExit::Closed);
    if resident {
        rt.residents.release(&session_id, epoch, session, true);
    }
    if exit == SessionExit::ControlOverflow {
        tx.close(CLOSE_POLICY, "control_overflow").await;
    } else if over {
        tx.close(CLOSE_NORMAL, "session_ended").await;
    }
    tracing::info!(session_id, ?exit, "session ended");
}

/// The first message that is not a keepalive.
async fn first_message(rx: &mut impl LinkRx) -> Inbound {
    loop {
        match rx.recv().await {
            Inbound::Skip => {}
            other => return other,
        }
    }
}

/// Starts a session for a newly negotiated attachment.
fn start(
    rt: &Runtime,
    session_id: &str,
    epoch: u64,
    version: String,
    features: Vec<String>,
) -> (Session, Shape) {
    let mut opts = rt.options.clone();
    opts.config.session_id = session_id.to_owned();
    opts.config.attachment_epoch = epoch;
    opts.config.version = version;
    opts.config.audio_output = rt.audio_output(&features);
    opts.config.world = rt.world_output(&features);
    opts.config.features = features;
    opts.config.revision = rt.revision.clone();
    let has = |name: &str| opts.config.features.iter().any(|f| f == name);
    let shape = Shape {
        control_limit: opts.config.limits.max_control_frame_bytes as usize,
        image_limit: opts.config.limits.max_image_bytes as usize,
        audio: has(FEATURE_AUDIO_INPUT),
        video: has(FEATURE_VIDEO_INPUT),
    };
    let models = SessionModels {
        chat: rt.model.clone(),
        speech: rt.speech.clone(),
        realtime: rt.realtime.clone(),
        world: rt.world.clone(),
    };
    (
        start_session_with_models(opts, models, rt.hooks.clone()),
        shape,
    )
}

/// Moves frames between the transport and the session until either side ends. Returns whether
/// the session itself ended (rather than the transport).
async fn pump(
    rx: &mut impl LinkRx,
    tx: &mut impl LinkTx,
    session: &mut Session,
    shape: Shape,
) -> bool {
    loop {
        tokio::select! {
            msg = rx.recv() => {
                let Some(event) = inbound_event(rx, msg, session, shape) else { continue };
                let Ok(event) = event else { return false };
                if session.events.send(event).await.is_err() {
                    return true;
                }
            }
            frame = session.frames.recv() => {
                let Some(frame) = frame else { return true };
                let Ok(text) = serde_json::to_string(&frame) else { continue };
                if !tx.send_text(text).await {
                    return false;
                }
            }
            Some(audio) = session.media_out.recv() => {
                if !tx.send_audio(audio).await {
                    return false;
                }
            }
            Some(frame) = session.world_out.recv() => {
                if !tx.send_binary(frame).await {
                    return false;
                }
            }
        }
    }
}

/// What a client message means for the session: `None` when it was handled here (media) or
/// needs nothing, `Some(Err(()))` when the transport is gone.
fn inbound_event(
    rx: &mut impl LinkRx,
    msg: Inbound,
    session: &Session,
    shape: Shape,
) -> Option<Result<Event, ()>> {
    let limit = shape.control_limit;
    let event = match msg {
        Inbound::Text(text) if text.len() > limit => Event::Reject {
            code: ErrorCode::FrameTooLarge,
            message: format!("control frames are limited to {limit} bytes"),
        },
        Inbound::Text(text) => match serde_json::from_str::<ClientFrame>(&text) {
            Ok(frame) => {
                rx.observe(&frame);
                Event::Client { frame }
            }
            Err(e) => Event::Reject {
                code: ErrorCode::InvalidFrame,
                message: format!("invalid frame: {e}"),
            },
        },
        Inbound::Binary(bytes)
            if shape.video && binary::kind(&bytes) == Some(binary::KIND_IMAGE) =>
        {
            match image_frame(&bytes, shape.image_limit) {
                Ok(packet) => {
                    // A full queue drops the still; the next one reports the gap.
                    let _ = session.images.try_send(packet);
                    return None;
                }
                Err((code, message)) => Event::Reject { code, message },
            }
        }
        Inbound::Binary(bytes) if shape.audio => match media_frame(&bytes, limit) {
            Ok(packet) => {
                // A full queue drops the frame; the track reports the gap.
                let _ = session.media.try_send(packet);
                return None;
            }
            Err((code, message)) => Event::Reject { code, message },
        },
        Inbound::Binary(_) => Event::Reject {
            code: ErrorCode::InvalidFrame,
            message: "binary frames need the audio.input or video.input feature".into(),
        },
        #[cfg(feature = "webrtc")]
        Inbound::Audio(packet) => {
            if shape.audio {
                let _ = session.media.try_send(packet);
            }
            return None;
        }
        Inbound::Skip => return None,
        Inbound::Closed => return Some(Err(())),
    };
    Some(Ok(event))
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
