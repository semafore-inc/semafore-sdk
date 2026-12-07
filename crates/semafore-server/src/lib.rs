//! Session driver and WebSocket transport for the Semafore Runtime.
//!
//! [`start_session`] runs one session's reducer and executes its effects: model streams, tool
//! calls, tasks and change handlers. [`serve`] exposes sessions over WebSocket with
//! `runtime.hello` negotiation, and over WebRTC with the `webrtc` feature ([`webrtc`]). Agent behaviour plugs in through [`AgentHooks`], which the
//! Python binding implements.

mod actions;
mod audio;
mod driver;
mod duplex;
mod hooks;
mod images;
mod link;
mod resident;
mod speech;
#[cfg(feature = "webrtc")]
pub mod webrtc;
mod world;
mod ws;

pub use actions::{ActionSpec, Actions, status_of};
pub use audio::{AudioOptions, MediaPacket, Utterance, VadChoice};
pub use driver::{
    Session, SessionExit, SessionModels, SessionOptions, start_session, start_session_with_models,
    start_session_with_speech,
};
pub use duplex::DuplexOptions;
pub use hooks::{AgentHooks, Change, NoHooks, SessionError, SessionHandle, TaskRun, key_matches};
pub use images::{Image, ImagePacket, ImageStore};
pub use resident::{RESIDENT_CONTROL_PATH, RESIDENT_GRACE, ResidentCommand};
pub use speech::SpeechOptions;
pub use world::WORLD_BINARY_ID;
pub use ws::{
    OUTPUT_AUDIO_BINARY_ID, RESIDENT_EPOCH_HEADER, RESIDENT_SESSION_HEADER, Runtime, router, serve,
};

use std::net::{IpAddr, Ipv4Addr, SocketAddr};

/// Port used when `PORT` is unset.
pub const DEFAULT_PORT: u16 = 8765;

/// Listen address from the environment: `SEMAFORE_HOST` (default `127.0.0.1`, so a local run
/// is never exposed by accident; containers set `0.0.0.0`) and `PORT` (default 8765).
pub fn bind_addr_from_env() -> Result<SocketAddr, String> {
    let host = match std::env::var("SEMAFORE_HOST") {
        Ok(h) if !h.is_empty() => h
            .parse::<IpAddr>()
            .map_err(|e| format!("SEMAFORE_HOST={h}: {e}"))?,
        _ => IpAddr::V4(Ipv4Addr::LOCALHOST),
    };
    let port = match std::env::var("PORT") {
        Ok(p) if !p.is_empty() => p.parse::<u16>().map_err(|e| format!("PORT={p}: {e}"))?,
        _ => DEFAULT_PORT,
    };
    Ok(SocketAddr::new(host, port))
}
