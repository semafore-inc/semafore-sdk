//! The WebRTC hub: one task owns the ICE UDP socket and every peer connection.
//!
//! The platform gives a runtime one UDP port, so every peer shares it; str0m's `accepts`
//! routes each datagram to its peer. The runtime is ICE lite: it answers connectivity checks
//! and never starts its own (it sits behind an egress-isolated forwarder), and it offers only
//! the platform-advertised candidate.
//!
//! str0m is Sans-I/O: every mutation of a peer is followed by draining `poll_output` until it
//! returns a timeout, sending each transmit on the socket and each event to the peer's link.

use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use str0m::change::SdpOffer;
use str0m::channel::ChannelId;
use str0m::format::Codec;
use str0m::media::{Frequency, MediaKind, MediaTime, Mid};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, IceConnectionState, Input, Output, Rtc, RtcConfig};
use tokio::net::UdpSocket;
use tokio::sync::{mpsc, oneshot};

/// Label of the data channel that carries runtime protocol frames.
pub const CONTROL_CHANNEL: &str = "control";
/// Events queued per peer before the link is considered stuck.
const PEER_EVENTS: usize = 1024;
/// Bytes queued for a data channel before the peer is considered stuck.
const MAX_PENDING_BYTES: usize = 8 << 20;
/// Audio sent ahead of real time, absorbing scheduling jitter.
const AUDIO_LEAD: Duration = Duration::from_millis(60);
/// How long a closing peer may take to flush what it was sent.
const CLOSE_FLUSH: Duration = Duration::from_secs(2);
/// Longest wait between hub ticks.
const MAX_TICK: Duration = Duration::from_millis(100);

/// What a peer's link hears from the hub. The receiver ends when the peer is gone.
#[derive(Debug)]
pub(crate) enum PeerEvent {
    Text(String),
    Binary(Vec<u8>),
    /// One Opus packet of microphone audio and its RTP sequence number (extended to 64 bits).
    Audio {
        seq: u64,
        payload: Vec<u8>,
    },
}

/// A peer the hub accepted.
pub(crate) struct Opened {
    pub peer: u64,
    pub answer: String,
    /// The offer had an audio section: microphone audio arrives as RTP and output audio is
    /// sent as RTP.
    pub rtp_audio: bool,
    pub events: mpsc::Receiver<PeerEvent>,
}

pub(crate) enum Command {
    Open {
        offer: String,
        reply: oneshot::Sender<Result<Opened, String>>,
    },
    /// A data channel message on the control channel.
    Data {
        peer: u64,
        binary: bool,
        data: Vec<u8>,
    },
    /// One Opus packet of output audio for `generation`.
    Audio {
        peer: u64,
        generation: u64,
        opus: Vec<u8>,
    },
    /// Drops queued output audio of `generation` and older (the output was invalidated).
    Flush { peer: u64, generation: u64 },
    /// Sends what is queued, then disconnects.
    Close { peer: u64 },
}

struct QueuedAudio {
    generation: u64,
    samples: u64,
    opus: Vec<u8>,
}

struct Peer {
    rtc: Rtc,
    events: mpsc::Sender<PeerEvent>,
    control: Option<ChannelId>,
    pending: VecDeque<(bool, Vec<u8>)>,
    pending_bytes: usize,
    audio_mid: Option<Mid>,
    audio: VecDeque<QueuedAudio>,
    /// When the next output packet is due on the wire.
    audio_due: Option<Instant>,
    /// RTP time of the next output packet, 48 kHz.
    rtp_time: u64,
    closing: Option<Instant>,
    timeout: Instant,
}

/// Runs the hub until every command sender is dropped.
pub(crate) async fn run(
    socket: UdpSocket,
    advertised: SocketAddr,
    mut commands: mpsc::Receiver<Command>,
) {
    let local = socket.local_addr().unwrap_or(advertised);
    let mut peers: HashMap<u64, Peer> = HashMap::new();
    let mut next_id = 0u64;
    let mut buf = vec![0u8; 2000];
    loop {
        let now = Instant::now();
        let wake = peers
            .values()
            .map(Peer::next_wake)
            .min()
            .unwrap_or(now + MAX_TICK)
            .min(now + MAX_TICK);
        tokio::select! {
            got = socket.recv_from(&mut buf) => {
                let Ok((n, source)) = got else { continue };
                let now = Instant::now();
                let Ok(contents) = buf[..n].try_into() else { continue };
                let input = Input::Receive(now, Receive {
                    proto: Protocol::Udp,
                    source,
                    destination: local,
                    contents,
                });
                if let Some((_, peer)) = peers.iter_mut().find(|(_, p)| p.rtc.accepts(&input)) {
                    if let Err(e) = peer.rtc.handle_input(input) {
                        tracing::info!(error = %e, "webrtc peer input failed");
                        peer.rtc.disconnect();
                    }
                    peer.drain(&socket);
                }
            }
            cmd = commands.recv() => {
                let Some(cmd) = cmd else { return };
                apply(cmd, &mut peers, &mut next_id, advertised, &socket);
            }
            () = tokio::time::sleep_until(wake.into()) => {}
        }
        let now = Instant::now();
        for peer in peers.values_mut() {
            peer.tick(now, &socket);
        }
        peers.retain(|id, p| {
            let alive = p.rtc.is_alive();
            if !alive {
                tracing::info!(peer = id, "webrtc peer gone");
            }
            alive
        });
    }
}

fn apply(
    cmd: Command,
    peers: &mut HashMap<u64, Peer>,
    next_id: &mut u64,
    advertised: SocketAddr,
    socket: &UdpSocket,
) {
    match cmd {
        Command::Open { offer, reply } => {
            *next_id += 1;
            let opened = open(*next_id, &offer, advertised).map(|(mut peer, opened)| {
                peer.drain(socket);
                peers.insert(*next_id, peer);
                opened
            });
            let _ = reply.send(opened);
        }
        Command::Data { peer, binary, data } => {
            if let Some(p) = peers.get_mut(&peer) {
                p.pending_bytes += data.len();
                p.pending.push_back((binary, data));
                if p.pending_bytes > MAX_PENDING_BYTES {
                    tracing::info!(peer, "webrtc control channel stuck; disconnecting");
                    p.rtc.disconnect();
                    return;
                }
                p.flush();
                p.drain(socket);
            }
        }
        Command::Audio {
            peer,
            generation,
            opus,
        } => {
            if let Some(p) = peers.get_mut(&peer)
                && let Some(samples) = opus_samples_48k(&opus)
            {
                p.audio.push_back(QueuedAudio {
                    generation,
                    samples: u64::from(samples),
                    opus,
                });
            }
        }
        Command::Flush { peer, generation } => {
            if let Some(p) = peers.get_mut(&peer) {
                p.audio.retain(|a| a.generation > generation);
            }
        }
        Command::Close { peer } => {
            if let Some(p) = peers.get_mut(&peer) {
                p.closing.get_or_insert(Instant::now() + CLOSE_FLUSH);
            }
        }
    }
}

/// Builds an ICE-lite peer for `offer` that advertises only `advertised`.
fn open(id: u64, offer: &str, advertised: SocketAddr) -> Result<(Peer, Opened), String> {
    let offer = SdpOffer::from_sdp_string(offer).map_err(|e| format!("invalid offer: {e}"))?;
    let now = Instant::now();
    let mut rtc = RtcConfig::new()
        .set_ice_lite(true)
        .clear_codecs()
        .enable_opus(true, false)
        .build(now);
    let candidate =
        Candidate::host(advertised, "udp").map_err(|e| format!("advertised address: {e}"))?;
    rtc.add_local_candidate(candidate);
    let answer = rtc
        .sdp_api()
        .accept_offer(offer)
        .map_err(|e| format!("offer refused: {e}"))?;
    let answer = answer.to_sdp_string();
    let rtp_audio = answer.contains("m=audio ");
    let (events, rx) = mpsc::channel(PEER_EVENTS);
    let peer = Peer {
        rtc,
        events,
        control: None,
        pending: VecDeque::new(),
        pending_bytes: 0,
        audio_mid: None,
        audio: VecDeque::new(),
        audio_due: None,
        rtp_time: 0,
        closing: None,
        timeout: now,
    };
    Ok((
        peer,
        Opened {
            peer: id,
            answer,
            rtp_audio,
            events: rx,
        },
    ))
}

impl Peer {
    fn next_wake(&self) -> Instant {
        let audio = match (self.audio.is_empty(), self.audio_due) {
            (false, Some(due)) => due.checked_sub(AUDIO_LEAD).unwrap_or(due),
            (false, None) => Instant::now(),
            (true, _) => self.timeout,
        };
        self.timeout.min(audio)
    }

    /// Advances time: str0m's timers, paced audio and a pending close.
    fn tick(&mut self, now: Instant, socket: &UdpSocket) {
        if !self.rtc.is_alive() {
            return;
        }
        if now >= self.timeout {
            if let Err(e) = self.rtc.handle_input(Input::Timeout(now)) {
                tracing::info!(error = %e, "webrtc peer timer failed");
                self.rtc.disconnect();
                return;
            }
            self.drain(socket);
        }
        while self.write_due_audio(now) {
            self.drain(socket);
        }
        if let Some(deadline) = self.closing {
            let flushed = self.pending.is_empty()
                && self
                    .control
                    .and_then(|id| self.rtc.channel(id))
                    .is_none_or(|mut c| c.buffered_amount() == 0);
            if flushed || now >= deadline {
                self.rtc.disconnect();
            }
        }
    }

    /// Writes the next output packet if it is due. Returns whether one was written.
    fn write_due_audio(&mut self, now: Instant) -> bool {
        let Some(mid) = self.audio_mid else {
            self.audio.clear();
            return false;
        };
        let Some(next) = self.audio.front() else {
            return false;
        };
        let due = match self.audio_due {
            // After a pause, the stream restarts now; RTP time skips the silence.
            Some(due) if due + AUDIO_LEAD >= now => due,
            Some(due) => {
                let idle = now.saturating_duration_since(due);
                self.rtp_time += u64::try_from(idle.as_micros() * 48 / 1000).unwrap_or(0);
                now
            }
            None => now,
        };
        if due > now + AUDIO_LEAD {
            return false;
        }
        let samples = next.samples;
        let Some(item) = self.audio.pop_front() else {
            return false;
        };
        let Some(writer) = self.rtc.writer(mid) else {
            return false;
        };
        let Some(pt) = writer
            .payload_params()
            .find(|p| p.spec().codec == Codec::Opus)
            .map(|p| p.pt())
        else {
            return false;
        };
        let time = MediaTime::new(self.rtp_time, Frequency::FORTY_EIGHT_KHZ);
        if let Err(e) = writer.write(pt, due, time, Arc::<[u8]>::from(item.opus)) {
            tracing::debug!(error = %e, "webrtc audio write failed");
        }
        self.rtp_time += samples;
        self.audio_due = Some(due + Duration::from_micros(samples * 1000 / 48));
        true
    }

    /// Moves queued control messages into the data channel while it has room.
    fn flush(&mut self) {
        let Some(id) = self.control else { return };
        while let Some((binary, data)) = self.pending.front() {
            let Some(mut channel) = self.rtc.channel(id) else {
                return;
            };
            match channel.write(*binary, data) {
                Ok(true) => {
                    self.pending_bytes -= data.len();
                    self.pending.pop_front();
                }
                Ok(false) => return,
                Err(e) => {
                    tracing::info!(error = %e, "webrtc channel write failed");
                    self.rtc.disconnect();
                    return;
                }
            }
        }
    }

    /// Drains str0m's output until its next timeout.
    fn drain(&mut self, socket: &UdpSocket) {
        while self.rtc.is_alive() {
            match self.rtc.poll_output() {
                Ok(Output::Timeout(t)) => {
                    self.timeout = t;
                    return;
                }
                Ok(Output::Transmit(t)) => {
                    // UDP is lossy anyway: a full socket buffer drops the datagram.
                    let _ = socket.try_send_to(&t.contents, t.destination);
                }
                Ok(Output::Event(e)) => self.on_event(e),
                Err(e) => {
                    tracing::info!(error = %e, "webrtc peer failed");
                    self.rtc.disconnect();
                }
            }
        }
    }

    fn on_event(&mut self, event: Event) {
        match event {
            Event::ChannelOpen(id, label) if label == CONTROL_CHANNEL => {
                self.control = Some(id);
                self.flush();
            }
            Event::ChannelBufferedAmountLow(_) => self.flush(),
            Event::ChannelData(d) if Some(d.id) == self.control => {
                let event = if d.binary {
                    PeerEvent::Binary(d.data)
                } else {
                    match String::from_utf8(d.data) {
                        Ok(text) => PeerEvent::Text(text),
                        Err(_) => PeerEvent::Binary(Vec::new()),
                    }
                };
                // Control frames are reliable: a link that cannot keep up ends the peer.
                if self.events.try_send(event).is_err() {
                    self.rtc.disconnect();
                }
            }
            Event::MediaAdded(m) if m.kind == MediaKind::Audio => self.audio_mid = Some(m.mid),
            Event::MediaData(m) if m.params.spec().codec == Codec::Opus => {
                // Audio is lossy: a full queue drops the packet and the track reports a gap.
                let _ = self.events.try_send(PeerEvent::Audio {
                    seq: **m.seq_range.end(),
                    payload: m.data.to_vec(),
                });
            }
            Event::IceConnectionStateChange(IceConnectionState::Disconnected) => {
                self.rtc.disconnect();
            }
            _ => {}
        }
    }
}

/// Samples at 48 kHz in an Opus packet, from its TOC byte (RFC 6716 §3.1).
pub(crate) fn opus_samples_48k(packet: &[u8]) -> Option<u32> {
    let toc = *packet.first()?;
    let config = toc >> 3;
    let per_frame = match config {
        0..=11 => [480, 960, 1920, 2880][usize::from(config % 4)],
        12..=15 => [480, 960][usize::from(config % 2)],
        _ => [120, 240, 480, 960][usize::from(config % 4)],
    };
    let frames = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => u32::from(*packet.get(1)? & 0x3f),
    };
    (frames > 0).then_some(per_frame * frames)
}

#[cfg(test)]
mod tests {
    use super::opus_samples_48k;

    #[test]
    fn opus_packet_durations_follow_the_toc_byte() {
        // config 1 (SILK 20 ms), one frame.
        assert_eq!(opus_samples_48k(&[1 << 3]), Some(960));
        // config 15 (hybrid 20 ms), two frames.
        assert_eq!(opus_samples_48k(&[(15 << 3) | 1]), Some(1920));
        // config 31 (CELT 20 ms), code 3 with three frames.
        assert_eq!(opus_samples_48k(&[(31 << 3) | 3, 3]), Some(2880));
        // config 16 (CELT 2.5 ms).
        assert_eq!(opus_samples_48k(&[16 << 3]), Some(120));
        // config 3 (SILK 60 ms).
        assert_eq!(opus_samples_48k(&[3 << 3]), Some(2880));
        assert_eq!(opus_samples_48k(&[]), None);
        assert_eq!(opus_samples_48k(&[3]), None);
        assert_eq!(opus_samples_48k(&[3, 0]), None);
    }
}
